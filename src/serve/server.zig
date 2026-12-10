const std = @import("std");
const Io = std.Io;
const http = std.http;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const scheduler_mod = @import("../scheduler/mod.zig");
const vision = @import("../vision/mod.zig");
const template = @import("template.zig");
const tool_parser = @import("tool_parser.zig");
const json_mask = @import("json_mask.zig");
const prefix_cache_mod = @import("prefix_cache.zig");

pub const DEFAULT_HOST = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_MAX_TOKENS: usize = 256;
pub const MAX_ALLOWED_MAX_TOKENS: usize = 8192;

pub const ServerConfig = struct {
    host: []const u8 = DEFAULT_HOST,
    port: u16 = DEFAULT_PORT,
    model_id: []const u8 = "refract-local",
    max_concurrency: usize = 8,
    max_context_tokens: usize = 4096,
    max_body_bytes: usize = DEFAULT_MAX_BODY_BYTES,
    kv_precision: metal.KvPrecision = .i8,
    sparse_recall_top_k_override: ?u32 = null,
    /// Keeps lower encoders resident in server mode so continuous prefill & multi-turn
    /// tool loops work indefinitely without reloading weights (default: true).
    retain_encoder_for_multiturn: bool = true,
    prefix_cache: prefix_cache_mod.PrefixCacheConfig = .{},
    /// Optional borrowed `Int8KernelLib` shared with the scheduler.
    borrowed_int8_kernels: ?*const metal.int8_kernels.Int8KernelLib = null,
};

pub const HealthSnapshot = struct {
    active_requests: usize = 0,
    queued_requests: usize = 0,
    prefix_cache_entries: usize = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    cached_prompt_tokens: u64 = 0,
    total_requests_served: u64 = 0,
};

const JobTokenEvent = struct {
    token: u32,
};

const GenerationJob = struct {
    allocator: std.mem.Allocator,
    io: Io,
    job_id: u64,
    prompt: []u32,
    max_new_tokens: usize,
    session_config: generation.SessionConfig,
    mask: ?json_mask.ConstrainedJsonMask = null,

    // Optional decoded multimodal image tensors + segments owned by this job.
    image_tensors: []core.HostTensor = &.{},
    multimodal_segments: []vision.PromptSegment = &.{},

    // Synchronization between HTTP connection handler (consumer) and GPU worker (producer).
    mutex: Io.Mutex = .init,
    cond: Io.Condition = .init,
    tokens: std.ArrayList(JobTokenEvent) = .empty,
    read_cursor: usize = 0,

    // Worker-side tracking fields (owned by GPU worker thread while active).
    sched_id: ?u64 = null,
    emitted_pushed: usize = 0,
    captured_snapshot: ?metal.MetalPrefixSnapshot = null,

    // Shared completion / error / cancellation state.
    cancel_requested: std.atomic.Value(bool) = .init(false),
    done: bool = false,
    failed: bool = false,
    error_message: []const u8 = "",
    stop_reason: generation.StopReason = .max_tokens,
    cached_prompt_tokens: usize = 0,
    prompt_tokens: usize = 0,
    completion_tokens: usize = 0,

    fn deinit(self: *GenerationJob) void {
        if (self.mask) |*m| m.deinit();
        if (self.captured_snapshot) |*snap| snap.deinit();
        if (self.multimodal_segments.len > 0) self.allocator.free(self.multimodal_segments);
        for (self.image_tensors) |*t| t.deinit();
        if (self.image_tensors.len > 0) self.allocator.free(self.image_tensors);
        if (self.prompt.len > 0) self.allocator.free(self.prompt);
        self.tokens.deinit(self.allocator);
    }

    fn pushToken(self: *GenerationJob, tok: u32) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.tokens.append(self.allocator, .{ .token = tok });
        self.completion_tokens += 1;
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
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.failed = true;
        self.error_message = msg;
        self.done = true;
        self.cond.broadcast(self.io);
    }

    /// Blocks until the next token arrives or the job completes.
    fn nextToken(self: *GenerationJob) ?u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.read_cursor >= self.tokens.items.len and !self.done) {
            self.cond.waitUncancelable(self.io, &self.mutex);
        }
        if (self.read_cursor < self.tokens.items.len) {
            const tok = self.tokens.items[self.read_cursor].token;
            self.read_cursor += 1;
            return tok;
        }
        return null;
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

/// Pure-Zig OpenAI-compatible HTTP/1.1 serving engine running a dedicated single GPU
/// continuous-batching worker (`ConcurrentScheduler` in `.batched_nax` mode) with
/// coarse prefix caching, constrained JSON tool calling, and multimodal vision support.
pub const RefractServer = struct {
    allocator: std.mem.Allocator,
    io: Io,
    config: ServerConfig,
    device: *metal.Device,
    kernels: *const metal.PhotonKernelLib,
    weights: *const metal.MetalPhotonWeights,
    tokenizer: *const model.Tokenizer,
    vocab_table: json_mask.VocabByteTable,
    specials: template.SpecialTokenIds,
    meta_stride: usize,
    created_ts: i64,

    // Bound TCP listener (valid after `start()`).
    net_server: ?Io.net.Server = null,
    bound_port: u16 = 0,
    listening: std.atomic.Value(bool) = .init(false),
    stopping: std.atomic.Value(bool) = .init(false),

    // Dedicated GPU worker queue & synchronization.
    worker_mutex: Io.Mutex = .init,
    worker_cond: Io.Condition = .init,
    inbox: std.ArrayList(*GenerationJob) = .empty,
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

        var vocab_table = try json_mask.VocabByteTable.init(allocator, tokenizer);
        errdefer vocab_table.deinit();

        const now_ts = Io.Timestamp.now(io, .real);
        const created_sec: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = config,
            .device = device,
            .kernels = kernels,
            .weights = weights,
            .tokenizer = tokenizer,
            .vocab_table = vocab_table,
            .specials = template.SpecialTokenIds.detect(tokenizer),
            .meta_stride = meta_stride,
            .created_ts = created_sec,
        };
        return self;
    }

    pub fn deinit(self: *RefractServer) void {
        self.stop();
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
    /// Does not block; call `runAcceptLoop()` (blocking) or `startBackground()` (non-blocking).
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
            // Wake blocking `accept()` cleanly via a local loopback poke on macOS.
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

        // Wake the GPU worker so it exits cleanly and cancels any remaining jobs.
        self.worker_mutex.lockUncancelable(self.io);
        self.worker_cond.broadcast(self.io);
        self.worker_mutex.unlock(self.io);

        if (self.worker_thread) |t| {
            t.join();
            self.worker_thread = null;
        }

        // Wait for all active detached HTTP connection handler threads to exit cleanly.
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

            const ctx = self.allocator.create(ConnCtx) catch {
                stream.close(self.io);
                continue;
            };
            ctx.* = .{ .server = self, .stream = stream };
            self.conn_mutex.lockUncancelable(self.io);
            self.active_conns += 1;
            self.conn_mutex.unlock(self.io);

            const t = std.Thread.spawn(.{}, handleConnectionThread, .{ctx}) catch {
                self.conn_mutex.lockUncancelable(self.io);
                self.active_conns -= 1;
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
        defer {
            stream.close(self.io);
            self.conn_mutex.lockUncancelable(self.io);
            self.active_conns -= 1;
            if (self.active_conns == 0) self.conn_cond.broadcast(self.io);
            self.conn_mutex.unlock(self.io);
        }

        var read_buf: [16384]u8 = undefined;
        var write_buf: [16384]u8 = undefined;
        var stream_reader = stream.reader(self.io, &read_buf);
        var stream_writer = stream.writer(self.io, &write_buf);

        var http_server = http.Server.init(&stream_reader.interface, &stream_writer.interface);

        while (!self.stopping.load(.acquire)) {
            var request = http_server.receiveHead() catch |err| switch (err) {
                error.HttpConnectionClosing => break,
                error.HttpHeadersOversize => {
                    writeRawHttpError(&stream_writer.interface, .request_header_fields_too_large, "HTTP headers too large") catch {};
                    break;
                },
                error.HttpHeadersInvalid, error.HttpRequestTruncated => {
                    writeRawHttpError(&stream_writer.interface, .bad_request, "Malformed HTTP request") catch {};
                    break;
                },
                else => break,
            };

            const keep_alive = self.handleHttpRequest(&request) catch false;
            if (!keep_alive) break;
        }
    }

    fn writeRawHttpError(out: *Io.Writer, status: http.Status, msg: []const u8) !void {
        var body_buf: [256]u8 = undefined;
        const body = std.fmt.bufPrint(
            &body_buf,
            "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\",\"code\":null}}}}",
            .{msg},
        ) catch "{\"error\":{\"message\":\"Bad request\",\"type\":\"invalid_request_error\",\"code\":null}}";
        const phrase = status.phrase() orelse "Error";
        try out.print(
            "HTTP/1.1 {d} {s}\r\ncontent-type: application/json\r\ncontent-length: {d}\r\nconnection: close\r\n\r\n{s}",
            .{ @backingInt(status), phrase, body.len, body },
        );
        try out.flush();
    }

    fn sendJsonResponse(
        request: *http.Server.Request,
        status: http.Status,
        body: []const u8,
        keep_alive: bool,
    ) bool {
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "application/json" },
            .{ .name = "access-control-allow-origin", .value = "*" },
            .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
            .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization" },
        };
        request.respond(body, .{
            .status = status,
            .keep_alive = keep_alive,
            .extra_headers = &headers,
        }) catch return false;
        return keep_alive and request.head.keep_alive;
    }

    fn sendErrorJson(
        self: *RefractServer,
        request: *http.Server.Request,
        status: http.Status,
        err_type: []const u8,
        message: []const u8,
    ) bool {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        out.appendSlice(self.allocator, "{\"error\":{\"message\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, message) catch return false;
        out.appendSlice(self.allocator, ",\"type\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, err_type) catch return false;
        out.appendSlice(self.allocator, ",\"code\":null}}") catch return false;
        return sendJsonResponse(request, status, out.items, status != .payload_too_large);
    }

    fn readRequestBodyBounded(self: *RefractServer, request: *http.Server.Request) ![]u8 {
        if (request.head.content_length) |cl| {
            if (cl > self.config.max_body_bytes) return error.PayloadTooLarge;
        }
        var transfer_buf: [8192]u8 = undefined;
        const body_reader = request.readerExpectContinue(&transfer_buf) catch return error.ReadBodyFailed;

        var body: std.ArrayList(u8) = .empty;
        errdefer body.deinit(self.allocator);

        var chunk: [8192]u8 = undefined;
        while (true) {
            const n = body_reader.readSliceShort(&chunk) catch return error.ReadBodyFailed;
            if (n == 0) break;
            if (body.items.len + n > self.config.max_body_bytes) {
                return error.PayloadTooLarge;
            }
            try body.appendSlice(self.allocator, chunk[0..n]);
            if (n < chunk.len) {
                // Continue until EOF (`readSliceShort` returns 0 on EOF).
                continue;
            }
        }
        return body.toOwnedSlice(self.allocator);
    }

    fn handleHttpRequest(self: *RefractServer, request: *http.Server.Request) !bool {
        const method = request.head.method;
        const raw_target = request.head.target;
        const path = std.mem.sliceTo(raw_target, '?');

        if (method == .OPTIONS) {
            const headers = [_]http.Header{
                .{ .name = "access-control-allow-origin", .value = "*" },
                .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
                .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization" },
            };
            request.respond("", .{
                .status = .no_content,
                .keep_alive = true,
                .extra_headers = &headers,
            }) catch return false;
            return request.head.keep_alive;
        }

        if (std.mem.eql(u8, path, "/health")) {
            if (method != .GET) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use GET /health");
            }
            return self.handleHealth(request);
        }

        if (std.mem.eql(u8, path, "/v1/models")) {
            if (method != .GET) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use GET /v1/models");
            }
            return self.handleModels(request);
        }

        if (std.mem.eql(u8, path, "/v1/completions")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/completions");
            }
            return self.handleCompletions(request);
        }

        if (std.mem.eql(u8, path, "/v1/chat/completions")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/chat/completions");
            }
            return self.handleChatCompletions(request);
        }

        return self.sendErrorJson(request, .not_found, "invalid_request_error", "Unknown endpoint");
    }

    fn handleHealth(self: *RefractServer, request: *http.Server.Request) bool {
        const snap = self.healthSnapshot();
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);

        out.appendSlice(self.allocator, "{\"status\":\"ok\",\"model\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.config.model_id) catch return false;
        out.appendSlice(self.allocator, ",\"quant\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.weights.precision.name()) catch return false;
        out.appendSlice(self.allocator, ",\"kv_quant\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.config.kv_precision.name()) catch return false;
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
        return sendJsonResponse(request, .ok, out.items, true);
    }

    fn handleModels(self: *RefractServer, request: *http.Server.Request) bool {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);

        out.appendSlice(self.allocator, "{\"object\":\"list\",\"data\":[{\"id\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.config.model_id) catch return false;
        var num_buf: [96]u8 = undefined;
        const tail = std.fmt.bufPrint(&num_buf, ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"refract\"}}]}}", .{self.created_ts}) catch return false;
        out.appendSlice(self.allocator, tail) catch return false;
        return sendJsonResponse(request, .ok, out.items, true);
    }

    fn parseSamplingParams(
        obj: std.json.ObjectMap,
    ) !struct { sampling: generation.SamplingConfig, max_tokens: usize, stream: bool } {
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
                    if (n <= 0) return error.InvalidSamplingParam;
                    top_k = std.math.cast(usize, n) orelse return error.InvalidSamplingParam;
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

        var stream = false;
        if (obj.get("stream")) |stv| {
            switch (stv) {
                .null => {},
                .bool => |b| stream = b,
                else => return error.InvalidSamplingParam,
            }
        }

        const use_stochastic = (temp_set and temp > 0.0) or (top_k != null) or (top_p != null and top_p.? < 1.0);
        const sampling: generation.SamplingConfig = if (!use_stochastic) .{
            .mode = .greedy,
            .seed = seed,
        } else .{
            .mode = .stochastic,
            .seed = seed,
            .temperature = if (temp > 0.0) temp else 1.0,
            .top_k = top_k,
            .top_p = top_p orelse 1.0,
        };
        sampling.validate() catch return error.InvalidSamplingParam;

        return .{
            .sampling = sampling,
            .max_tokens = max_tokens,
            .stream = stream,
        };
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
        job.job_id = self.next_job_id;
        self.next_job_id += 1;
        try self.inbox.append(self.allocator, job);
        self.worker_cond.signal(self.io);
    }

    fn notifyCancel(self: *RefractServer, job: *GenerationJob) void {
        job.cancel_requested.store(true, .release);
        self.worker_mutex.lockUncancelable(self.io);
        self.worker_cond.signal(self.io);
        self.worker_mutex.unlock(self.io);
    }

    fn handleCompletions(self: *RefractServer, request: *http.Server.Request) bool {
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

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

        const params = parseSamplingParams(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid sampling or generation parameters");
        };
        const user_stops = parseStopSequences(self.allocator, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stop' parameter");
        };
        defer if (user_stops.len > 0) self.allocator.free(user_stops);

        const prompt_ids = self.tokenizer.encode(self.allocator, prompt_text) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize prompt");
        };
        if (prompt_ids.len > self.config.max_context_tokens) {
            self.allocator.free(prompt_ids);
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Prompt exceeds server max_context_tokens");
        }

        const req_ctx = @max(prompt_ids.len + params.max_tokens + 16, self.config.max_context_tokens);
        const mode: generation.GenerationMode = if (self.weights.config.num_levels == 1 and self.weights.config.d_0_enc != self.weights.config.d0Dec())
            .hier_gen
        else
            .rec_gen;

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
            .session_config = .{
                .mode = mode,
                .max_context_tokens = req_ctx,
                .eos_token_id = self.tokenizer.eosId(),
                .ignore_eos = false,
                .retain_encoder_for_multiturn = self.config.retain_encoder_for_multiturn,
                .sparse_recall_top_k_override = self.config.sparse_recall_top_k_override,
                .sampling = params.sampling,
            },
        };
        var submitted = false;
        defer {
            if (submitted) {
                self.notifyCancel(job);
                job.waitUntilDone();
            }
            job.deinit();
            self.allocator.destroy(job);
        }

        self.submitJob(job) catch {
            return self.sendErrorJson(request, .service_unavailable, "server_error", "Server is shutting down");
        };
        submitted = true;

        var parser = tool_parser.StreamParser.init(self.allocator, user_stops, false, false) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        defer parser.deinit();

        const resp_num = self.next_resp_id.fetchAdd(1, .acq_rel);
        var id_buf: [48]u8 = undefined;
        const resp_id = std.fmt.bufPrint(&id_buf, "cmpl-refract-{d}", .{resp_num}) catch "cmpl-refract";

        if (params.stream) {
            return self.streamCompletionSse(request, job, &parser, resp_id);
        }

        var full_text: std.ArrayList(u8) = .empty;
        defer full_text.deinit(self.allocator);

        var hit_stop_token = false;
        while (job.nextToken()) |tok| {
            if (self.tokenizer.eosId()) |eos| {
                if (tok == eos) {
                    hit_stop_token = true;
                    self.notifyCancel(job);
                    break;
                }
            }
            const raw = self.tokenizer.decodeWithOptions(self.allocator, &.{tok}, .{ .skip_special_tokens = true }) catch continue;
            defer self.allocator.free(raw);

            var delta = parser.pushBytes(raw) catch break;
            defer delta.deinit(self.allocator);
            if (delta.content.len > 0) {
                full_text.appendSlice(self.allocator, delta.content) catch break;
            }
            if (delta.stopped) {
                self.notifyCancel(job);
                break;
            }
        }
        job.waitUntilDone();

        if (job.failed) {
            return self.sendErrorJson(request, .internal_server_error, "server_error", job.error_message);
        }

        var final_delta = parser.finish() catch return false;
        defer final_delta.deinit(self.allocator);
        if (final_delta.content.len > 0) {
            full_text.appendSlice(self.allocator, final_delta.content) catch return false;
        }

        const finish_reason: []const u8 = if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos) "stop" else "length";
        const resp_json = self.buildCompletionJson(
            resp_id,
            full_text.items,
            finish_reason,
            job.prompt_tokens,
            job.completion_tokens,
            job.cached_prompt_tokens,
        ) catch return false;
        defer self.allocator.free(resp_json);
        return sendJsonResponse(request, .ok, resp_json, true);
    }

    fn streamCompletionSse(
        self: *RefractServer,
        request: *http.Server.Request,
        job: *GenerationJob,
        parser: *tool_parser.StreamParser,
        resp_id: []const u8,
    ) bool {
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "connection", .value = "keep-alive" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        var body_buf: [4096]u8 = undefined;
        var bw = request.respondStreaming(&body_buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = false,
                .extra_headers = &headers,
            },
        }) catch {
            self.notifyCancel(job);
            return false;
        };

        var chunk_buf: std.ArrayList(u8) = .empty;
        defer chunk_buf.deinit(self.allocator);

        var hit_stop_token = false;
        while (job.nextToken()) |tok| {
            if (self.tokenizer.eosId()) |eos| {
                if (tok == eos) {
                    hit_stop_token = true;
                    self.notifyCancel(job);
                    break;
                }
            }
            const raw = self.tokenizer.decodeWithOptions(self.allocator, &.{tok}, .{ .skip_special_tokens = true }) catch continue;
            defer self.allocator.free(raw);

            var delta = parser.pushBytes(raw) catch break;
            defer delta.deinit(self.allocator);
            if (delta.content.len > 0) {
                chunk_buf.clearRetainingCapacity();
                self.appendCompletionSseChunk(&chunk_buf, resp_id, delta.content, null, null) catch break;
                bw.writer.writeAll(chunk_buf.items) catch {
                    self.notifyCancel(job);
                    return false;
                };
                bw.flush() catch {
                    self.notifyCancel(job);
                    return false;
                };
            }
            if (delta.stopped) {
                self.notifyCancel(job);
                break;
            }
        }
        job.waitUntilDone();

        var final_delta = parser.finish() catch return false;
        defer final_delta.deinit(self.allocator);
        if (final_delta.content.len > 0) {
            chunk_buf.clearRetainingCapacity();
            self.appendCompletionSseChunk(&chunk_buf, resp_id, final_delta.content, null, null) catch return false;
            bw.writer.writeAll(chunk_buf.items) catch return false;
            bw.flush() catch return false;
        }

        const finish_reason: []const u8 = if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos) "stop" else "length";
        chunk_buf.clearRetainingCapacity();
        self.appendCompletionSseChunk(&chunk_buf, resp_id, "", finish_reason, .{
            .prompt = job.prompt_tokens,
            .completion = job.completion_tokens,
            .cached = job.cached_prompt_tokens,
        }) catch return false;
        bw.writer.writeAll(chunk_buf.items) catch return false;
        bw.writer.writeAll("data: [DONE]\n\n") catch return false;
        bw.end() catch return false;
        return false;
    }

    const UsageInfo = struct {
        prompt: usize,
        completion: usize,
        cached: usize,
    };

    fn appendUsageJson(out: *std.ArrayList(u8), allocator: std.mem.Allocator, u: UsageInfo) !void {
        var buf: [256]u8 = undefined;
        const s = std.fmt.bufPrint(
            &buf,
            "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}",
            .{ u.prompt, u.completion, u.prompt + u.completion, u.cached },
        ) catch unreachable;
        try out.appendSlice(allocator, s);
    }

    fn buildCompletionJson(
        self: *RefractServer,
        resp_id: []const u8,
        text: []const u8,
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
        try out.appendSlice(self.allocator, ",\"logprobs\":null,\"finish_reason\":");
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

    fn appendCompletionSseChunk(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        resp_id: []const u8,
        text: []const u8,
        finish_reason: ?[]const u8,
        usage: ?UsageInfo,
    ) !void {
        try out.appendSlice(self.allocator, "data: {\"id\":");
        try template.appendJsonQuotedString(out, self.allocator, resp_id);
        var hdr: [96]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{self.created_ts}) catch unreachable;
        try out.appendSlice(self.allocator, h);
        try template.appendJsonQuotedString(out, self.allocator, self.config.model_id);
        try out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"text\":");
        try template.appendJsonQuotedString(out, self.allocator, text);
        try out.appendSlice(self.allocator, ",\"logprobs\":null,\"finish_reason\":");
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

    fn handleChatCompletions(self: *RefractServer, request: *http.Server.Request) bool {
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const req_arena = arena_state.allocator();

        const messages = parseChatMessages(req_arena, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Missing or invalid 'messages' array");
        };
        if (messages.len == 0) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "'messages' must contain at least one message");
        }

        const tools = parseTools(req_arena, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'tools' definition");
        };
        const tool_choice = parseToolChoice(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'tool_choice' parameter");
        };
        const response_format = parseResponseFormat(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'response_format' parameter");
        };
        const params = parseSamplingParams(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid sampling or generation parameters");
        };
        const user_stops = parseStopSequences(req_arena, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stop' parameter");
        };

        var formatted = template.formatChatPrompt(self.allocator, messages, tools, tool_choice, true) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to format chat prompt");
        };
        defer formatted.deinit(self.allocator);

        const prompt_ids = self.tokenizer.encode(self.allocator, formatted.text) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize formatted chat prompt");
        };
        var prompt_transferred = false;
        defer if (!prompt_transferred) self.allocator.free(prompt_ids);

        // Optional multimodal image decoding via native Apple ImageIO.
        var img_tensors: std.ArrayList(core.HostTensor) = .empty;
        defer {
            for (img_tensors.items) |*t| t.deinit();
            img_tensors.deinit(self.allocator);
        }
        var segments: std.ArrayList(vision.PromptSegment) = .empty;
        defer segments.deinit(self.allocator);
        var extra_visual_ctx: usize = 0;

        if (formatted.image_data_uris.len > 0) {
            const vw = if (self.weights.vision_tower_group) |*vg| vg else {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model does not support multimodal image inputs");
            };
            const vh = &vw.config;
            const vtok_per_img: usize = @intCast(vh.numVisualTokens() catch {
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Invalid vision config");
            });
            const inj_lvl: usize = @intCast(vh.injection_level.resolve(@intCast(self.weights.config.num_levels)) catch {
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Invalid vision injection level");
            });
            var inj_stride: usize = 1;
            for (0..inj_lvl) |lvl| inj_stride *= self.weights.config.chunk_sizes[lvl];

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
        }

        const total_prompt_len = prompt_ids.len + extra_visual_ctx;
        if (total_prompt_len > self.config.max_context_tokens) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Prompt exceeds server max_context_tokens");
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

        // Configure optional constrained JSON / tool-call logit mask.
        const parse_tools_enabled = tools.len > 0 and tool_choice != .none;
        var maybe_mask: ?json_mask.ConstrainedJsonMask = null;
        var mask_transferred = false;
        defer if (!mask_transferred) {
            if (maybe_mask) |*m| m.deinit();
        };

        if (response_format == .json_object) {
            maybe_mask = json_mask.ConstrainedJsonMask.init(
                self.allocator,
                &self.vocab_table,
                .json_object,
                &.{},
                params.max_tokens,
            ) catch {
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
            };
        } else if (parse_tools_enabled) {
            switch (tool_choice) {
                .required => {
                    var names = req_arena.alloc([]const u8, tools.len) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                    };
                    for (tools, 0..) |t, i| names[i] = t.name;
                    maybe_mask = json_mask.ConstrainedJsonMask.init(
                        self.allocator,
                        &self.vocab_table,
                        .tool_call_required,
                        names,
                        params.max_tokens,
                    ) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                    };
                },
                .function => |fn_name| {
                    maybe_mask = json_mask.ConstrainedJsonMask.init(
                        self.allocator,
                        &self.vocab_table,
                        .tool_call_required,
                        &.{fn_name},
                        params.max_tokens,
                    ) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                    };
                },
                .auto => {
                    var names = req_arena.alloc([]const u8, tools.len) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                    };
                    for (tools, 0..) |t, i| names[i] = t.name;
                    maybe_mask = json_mask.ConstrainedJsonMask.init(
                        self.allocator,
                        &self.vocab_table,
                        .tool_call_auto,
                        names,
                        params.max_tokens,
                    ) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                    };
                },
                .none => {},
            }
        }

        const req_ctx = @max(total_prompt_len + params.max_tokens + 16, self.config.max_context_tokens);
        const mode: generation.GenerationMode = if (self.weights.config.num_levels == 1 and self.weights.config.d_0_enc != self.weights.config.d0Dec())
            .hier_gen
        else
            .rec_gen;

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
            .image_tensors = owned_img_tensors,
            .multimodal_segments = owned_segments,
            .session_config = .{
                .mode = mode,
                .max_context_tokens = req_ctx,
                .eos_token_id = self.specials.primaryStopTokenId(),
                .ignore_eos = false,
                .retain_encoder_for_multiturn = self.config.retain_encoder_for_multiturn,
                .sparse_recall_top_k_override = self.config.sparse_recall_top_k_override,
                .sampling = params.sampling,
            },
        };
        prompt_transferred = true;
        imgs_transferred = true;
        segs_transferred = true;
        mask_transferred = true;

        var submitted = false;
        defer {
            if (submitted) {
                self.notifyCancel(job);
                job.waitUntilDone();
            }
            job.deinit();
            self.allocator.destroy(job);
        }

        self.submitJob(job) catch {
            return self.sendErrorJson(request, .service_unavailable, "server_error", "Server is shutting down");
        };
        submitted = true;

        var parser = tool_parser.StreamParser.init(self.allocator, user_stops, true, parse_tools_enabled) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        defer parser.deinit();

        const resp_num = self.next_resp_id.fetchAdd(1, .acq_rel);
        var id_buf: [48]u8 = undefined;
        const resp_id = std.fmt.bufPrint(&id_buf, "chatcmpl-refract-{d}", .{resp_num}) catch "chatcmpl-refract";

        if (params.stream) {
            return self.streamChatSse(request, job, &parser, resp_id);
        }

        var full_content: std.ArrayList(u8) = .empty;
        defer full_content.deinit(self.allocator);
        var all_calls: std.ArrayList(tool_parser.ParsedToolCall) = .empty;
        defer {
            for (all_calls.items) |*tc| tc.deinit(self.allocator);
            all_calls.deinit(self.allocator);
        }

        var hit_stop_token = false;
        while (job.nextToken()) |tok| {
            if (self.specials.isStopTokenId(tok)) {
                hit_stop_token = true;
                self.notifyCancel(job);
                break;
            }
            const raw = self.tokenizer.decodeWithOptions(self.allocator, &.{tok}, .{ .skip_special_tokens = false }) catch continue;
            defer self.allocator.free(raw);

            var delta = parser.pushBytes(raw) catch break;
            defer delta.deinit(self.allocator);
            if (delta.content.len > 0) {
                full_content.appendSlice(self.allocator, delta.content) catch break;
            }
            for (delta.tool_calls) |tc| {
                const dup_tc = dupParsedToolCall(self.allocator, tc) catch break;
                all_calls.append(self.allocator, dup_tc) catch break;
            }
            if (delta.stopped) {
                self.notifyCancel(job);
                break;
            }
        }
        job.waitUntilDone();

        if (job.failed) {
            return self.sendErrorJson(request, .internal_server_error, "server_error", job.error_message);
        }

        var final_delta = parser.finish() catch return false;
        defer final_delta.deinit(self.allocator);
        if (final_delta.content.len > 0) {
            full_content.appendSlice(self.allocator, final_delta.content) catch return false;
        }
        for (final_delta.tool_calls) |tc| {
            const dup_tc = dupParsedToolCall(self.allocator, tc) catch return false;
            all_calls.append(self.allocator, dup_tc) catch return false;
        }

        const finish_reason: []const u8 = if (all_calls.items.len > 0)
            "tool_calls"
        else if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos)
            "stop"
        else
            "length";

        const resp_json = self.buildChatCompletionJson(
            resp_id,
            full_content.items,
            all_calls.items,
            finish_reason,
            .{
                .prompt = job.prompt_tokens,
                .completion = job.completion_tokens,
                .cached = job.cached_prompt_tokens,
            },
        ) catch return false;
        defer self.allocator.free(resp_json);
        return sendJsonResponse(request, .ok, resp_json, true);
    }

    fn streamChatSse(
        self: *RefractServer,
        request: *http.Server.Request,
        job: *GenerationJob,
        parser: *tool_parser.StreamParser,
        resp_id: []const u8,
    ) bool {
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "connection", .value = "keep-alive" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        var body_buf: [4096]u8 = undefined;
        var bw = request.respondStreaming(&body_buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = false,
                .extra_headers = &headers,
            },
        }) catch {
            self.notifyCancel(job);
            return false;
        };

        var chunk_buf: std.ArrayList(u8) = .empty;
        defer chunk_buf.deinit(self.allocator);

        // Initial assistant role delta chunk.
        self.appendChatSseRoleChunk(&chunk_buf, resp_id) catch return false;
        bw.writer.writeAll(chunk_buf.items) catch {
            self.notifyCancel(job);
            return false;
        };
        bw.flush() catch {
            self.notifyCancel(job);
            return false;
        };

        var emitted_tool_idx: usize = 0;
        var hit_stop_token = false;

        while (job.nextToken()) |tok| {
            if (self.specials.isStopTokenId(tok)) {
                hit_stop_token = true;
                self.notifyCancel(job);
                break;
            }
            const raw = self.tokenizer.decodeWithOptions(self.allocator, &.{tok}, .{ .skip_special_tokens = false }) catch continue;
            defer self.allocator.free(raw);

            var delta = parser.pushBytes(raw) catch break;
            defer delta.deinit(self.allocator);

            if (delta.content.len > 0) {
                chunk_buf.clearRetainingCapacity();
                self.appendChatSseContentChunk(&chunk_buf, resp_id, delta.content) catch break;
                bw.writer.writeAll(chunk_buf.items) catch {
                    self.notifyCancel(job);
                    return false;
                };
                bw.flush() catch {
                    self.notifyCancel(job);
                    return false;
                };
            }
            for (delta.tool_calls) |tc| {
                chunk_buf.clearRetainingCapacity();
                self.appendChatSseToolCallChunk(&chunk_buf, resp_id, emitted_tool_idx, tc) catch break;
                emitted_tool_idx += 1;
                bw.writer.writeAll(chunk_buf.items) catch {
                    self.notifyCancel(job);
                    return false;
                };
                bw.flush() catch {
                    self.notifyCancel(job);
                    return false;
                };
            }
            if (delta.stopped) {
                self.notifyCancel(job);
                break;
            }
        }
        job.waitUntilDone();

        var final_delta = parser.finish() catch return false;
        defer final_delta.deinit(self.allocator);
        if (final_delta.content.len > 0) {
            chunk_buf.clearRetainingCapacity();
            self.appendChatSseContentChunk(&chunk_buf, resp_id, final_delta.content) catch return false;
            bw.writer.writeAll(chunk_buf.items) catch return false;
            bw.flush() catch return false;
        }
        for (final_delta.tool_calls) |tc| {
            chunk_buf.clearRetainingCapacity();
            self.appendChatSseToolCallChunk(&chunk_buf, resp_id, emitted_tool_idx, tc) catch return false;
            emitted_tool_idx += 1;
            bw.writer.writeAll(chunk_buf.items) catch return false;
            bw.flush() catch return false;
        }

        const finish_reason: []const u8 = if (emitted_tool_idx > 0 or parser.hasEmittedToolCalls())
            "tool_calls"
        else if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos)
            "stop"
        else
            "length";

        chunk_buf.clearRetainingCapacity();
        self.appendChatSseFinishChunk(&chunk_buf, resp_id, finish_reason, .{
            .prompt = job.prompt_tokens,
            .completion = job.completion_tokens,
            .cached = job.cached_prompt_tokens,
        }) catch return false;
        bw.writer.writeAll(chunk_buf.items) catch return false;
        bw.writer.writeAll("data: [DONE]\n\n") catch return false;
        bw.end() catch return false;
        return false;
    }

    fn buildChatCompletionJson(
        self: *RefractServer,
        resp_id: []const u8,
        content: []const u8,
        tool_calls: []const tool_parser.ParsedToolCall,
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
        try out.appendSlice(self.allocator, "},\"finish_reason\":");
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

    fn appendChatSseRoleChunk(self: *RefractServer, out: *std.ArrayList(u8), resp_id: []const u8) !void {
        try self.appendChatSsePrefix(out, resp_id);
        try out.appendSlice(self.allocator, "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
    }

    fn appendChatSseContentChunk(self: *RefractServer, out: *std.ArrayList(u8), resp_id: []const u8, delta: []const u8) !void {
        try self.appendChatSsePrefix(out, resp_id);
        try out.appendSlice(self.allocator, "{\"content\":");
        try template.appendJsonQuotedString(out, self.allocator, delta);
        try out.appendSlice(self.allocator, "},\"finish_reason\":null}]}\n\n");
    }

    fn appendChatSseToolCallChunk(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        resp_id: []const u8,
        idx: usize,
        tc: tool_parser.ParsedToolCall,
    ) !void {
        try self.appendChatSsePrefix(out, resp_id);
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

    fn appendChatSseFinishChunk(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        resp_id: []const u8,
        finish_reason: []const u8,
        usage: UsageInfo,
    ) !void {
        try self.appendChatSsePrefix(out, resp_id);
        try out.appendSlice(self.allocator, "{},\"finish_reason\":");
        try template.appendJsonQuotedString(out, self.allocator, finish_reason);
        try out.appendSlice(self.allocator, "}],\"usage\":");
        try appendUsageJson(out, self.allocator, usage);
        try out.appendSlice(self.allocator, "}\n\n");
    }

    /// Dedicated single GPU worker thread running continuous batching over
    /// `ConcurrentScheduler` (`ExecutionMode.batched_nax`) + `CoarsePrefixCache`.
    fn gpuWorkerMain(self: *RefractServer) void {
        const exec_mode: scheduler_mod.ExecutionMode = if (self.weights.config.num_levels == 1 and
            self.weights.config.d_0_enc != self.weights.config.d0Dec())
            .batched_command_buffer
        else
            .batched_nax;

        var sched = scheduler_mod.ConcurrentScheduler.init(
            self.allocator,
            self.device,
            self.kernels,
            self.weights,
            .{
                .max_concurrency = self.config.max_concurrency,
                .execution_mode = exec_mode,
                .queue_on_backpressure = false,
                .kv_precision = self.config.kv_precision,
                .borrowed_int8_kernels = self.config.borrowed_int8_kernels,
                .fused_greedy_steps = 1,
            },
        ) catch {
            // Drain and fail any waiting jobs if scheduler failed to initialize.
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
            // 1. Pull newly submitted jobs from inbox (or wait when idle).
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
            }
            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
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

            // 2. Admit pending jobs one-by-one while concurrency headroom allows,
            //    performing coarse prefix cache lookup -> prefill -> snapshot insert
            //    atomically so borrowed prefix pointers never alias an eviction.
            while (pending.items.len > 0) {
                if (sched.activeCount() >= self.config.max_concurrency) break;
                const job = pending.items[0];
                if (job.cancel_requested.load(.acquire)) {
                    _ = pending.orderedRemove(0);
                    job.markDone(.cancelled, 0);
                    continue;
                }

                const is_multimodal = job.multimodal_segments.len > 0;
                const need_idx_k = blk: {
                    const k = job.session_config.sparse_recall_top_k_override orelse self.weights.config.sparse_recall_top_k;
                    break :blk k > 0;
                };
                const match_opt = if (!is_multimodal)
                    prefix_cache.matchLongestAligned(job.prompt, self.meta_stride, self.config.kv_precision, need_idx_k)
                else
                    null;

                const should_capture = !is_multimodal and job.prompt.len >= self.meta_stride and
                    (match_opt == null or (job.prompt.len / self.meta_stride) * self.meta_stride > match_opt.?.matched_tokens);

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

                const sid = sched.submit(spec) catch |err| {
                    if (err == error.MemoryBudgetExceeded and active.items.len > 0) {
                        // Wait for an active request to finish and release unified memory.
                        break;
                    }
                    _ = pending.orderedRemove(0);
                    job.markFailed("GPU memory budget or session admission failed");
                    continue;
                };

                // Only remove from pending once submitted; immediately run prefill so
                // `match_opt.snapshot` is consumed before any subsequent cache insertion.
                _ = pending.orderedRemove(0);
                job.sched_id = sid;
                _ = sched.prefillAdmitted() catch {
                    sched.cancel(sid) catch {};
                    sched.removeFinished(sid);
                    job.markFailed("GPU prefill failed");
                    continue;
                };
                job.cached_prompt_tokens = sched.requestCachedTokens(sid) catch 0;

                if (job.captured_snapshot) |snap| {
                    job.captured_snapshot = null;
                    prefix_cache.insert(snap) catch {};
                }

                // Check if max_new_tokens == 0 completed immediately during prefill.
                const st = sched.requestStatus(sid) catch .completed;
                if (st == .completed or st == .cancelled) {
                    const reason = (sched.requestStopReason(sid) catch null) orelse .max_tokens;
                    sched.removeFinished(sid);
                    total_served += 1;
                    job.markDone(reason, job.cached_prompt_tokens);
                } else {
                    active.append(self.allocator, job) catch {
                        sched.cancel(sid) catch {};
                        sched.removeFinished(sid);
                        job.markFailed("Out of memory tracking active job");
                    };
                }
            }

            // 3. Cancel any active jobs whose HTTP clients disconnected or hit a stop sequence.
            var a_idx: usize = 0;
            while (a_idx < active.items.len) {
                const job = active.items[a_idx];
                if (job.cancel_requested.load(.acquire)) {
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

            // 4. Advance all active decoding jobs by ONE batched NAX tick!
            if (active.items.len > 0) {
                _ = sched.stepTick() catch {
                    for (active.items) |job| {
                        if (job.sched_id) |sid| {
                            sched.cancel(sid) catch {};
                            sched.removeFinished(sid);
                        }
                        job.markFailed("GPU decode step failed");
                    }
                    active.clearRetainingCapacity();
                };

                // Stream newly generated tokens to each client channel & retire finished jobs.
                var j_idx: usize = 0;
                while (j_idx < active.items.len) {
                    const job = active.items[j_idx];
                    const sid = job.sched_id.?;
                    const toks = sched.requestTokens(sid) catch &.{};
                    while (job.emitted_pushed < toks.len) : (job.emitted_pushed += 1) {
                        job.pushToken(toks[job.emitted_pushed]) catch {};
                    }

                    const st = sched.requestStatus(sid) catch .completed;
                    if (st == .completed or st == .cancelled) {
                        const reason = (sched.requestStopReason(sid) catch null) orelse .max_tokens;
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
            .cached_prompt_tokens = cs.cached_prompt_tokens,
            .total_requests_served = total_served,
        };
    }
};

fn dupParsedToolCall(allocator: std.mem.Allocator, tc: tool_parser.ParsedToolCall) !tool_parser.ParsedToolCall {
    const id = try allocator.dupe(u8, tc.id);
    errdefer allocator.free(id);
    const name = try allocator.dupe(u8, tc.name);
    errdefer allocator.free(name);
    const args = try allocator.dupe(u8, tc.arguments);
    return .{ .id = id, .name = name, .arguments = args };
}

fn parseChatMessages(arena: std.mem.Allocator, obj: std.json.ObjectMap) ![]template.ChatMessage {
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
                        const pobj = switch (part_v) {
                            .object => |o| o,
                            else => return error.InvalidMessages,
                        };
                        const ptype = switch (pobj.get("type") orelse return error.InvalidMessages) {
                            .string => |s| s,
                            else => return error.InvalidMessages,
                        };
                        if (std.mem.eql(u8, ptype, "text")) {
                            const tv = pobj.get("text") orelse return error.InvalidMessages;
                            if (tv != .string) return error.InvalidMessages;
                            try plist.append(arena, .{ .text = tv.string });
                        } else if (std.mem.eql(u8, ptype, "image_url")) {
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

        out[i] = .{
            .role = role,
            .content = content,
            .parts = parts,
            .tool_calls = tcalls,
            .tool_call_id = tc_id,
            .name = msg_name,
        };
    }
    return out;
}

fn parseTools(arena: std.mem.Allocator, obj: std.json.ObjectMap) ![]template.ToolDefinition {
    const tv = obj.get("tools") orelse return &.{};
    if (tv == .null) return &.{};
    const arr = switch (tv) {
        .array => |a| a,
        else => return error.InvalidTools,
    };
    var list: std.ArrayList(template.ToolDefinition) = .empty;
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
        var params_json: []const u8 = "{}";
        if (fn_obj.get("parameters")) |pv| {
            var pbuf: std.ArrayList(u8) = .empty;
            try tool_parser.serializeJsonValue(&pbuf, arena, pv);
            params_json = try pbuf.toOwnedSlice(arena);
        }
        try list.append(arena, .{
            .name = name,
            .description = desc,
            .parameters_json = params_json,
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

fn parseResponseFormat(obj: std.json.ObjectMap) !template.ResponseFormat {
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
            return error.InvalidResponseFormat;
        },
        else => return error.InvalidResponseFormat,
    }
}
