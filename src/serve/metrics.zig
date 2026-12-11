const std = @import("std");

/// Latency histogram upper bounds in milliseconds (15 buckets: 10ms .. 10min).
pub const LATENCY_BUCKET_BOUNDS_MS = [_]u64{
    10,
    25,
    50,
    100,
    250,
    500,
    1_000,
    2_500,
    5_000,
    10_000,
    30_000,
    60_000,
    120_000,
    300_000,
    600_000,
};

/// Completion token count histogram upper bounds (8 buckets).
pub const TOKEN_BUCKET_BOUNDS = [_]u64{
    16,
    64,
    128,
    256,
    512,
    1_024,
    2_048,
    4_096,
};

/// Live point-in-time gauges passed into Prometheus rendering by the serving host.
/// Keeps `metrics.zig` strictly platform-independent (zero Metal/GPU imports).
pub const RuntimeSnapshot = struct {
    active_requests: usize = 0,
    queued_requests: usize = 0,
    prefix_cache_entries: usize = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    prefix_cache_evictions: u64 = 0,
    prefix_cache_gpu_bytes: u64 = 0,
    spec_proposed: u64 = 0,
    spec_accepted: u64 = 0,
    guest_requests: u64 = 0,
    gpu_driver_allocated_bytes: u64 = 0,
    gpu_tracked_allocated_bytes: u64 = 0,
    gpu_live_buffers: usize = 0,
};

pub const AtomicU64 = std.atomic.Value(u64);

/// Lock-free `.monotonic` atomic metrics registry for serving observability.
/// Updated on request completion (never per decode token) and rendered as
/// Prometheus text exposition format (`text/plain; version=0.0.4`) on `GET /metrics`.
pub const MetricsRegistry = struct {
    enabled: bool = true,

    // HTTP status counters
    requests_2xx: AtomicU64 = .init(0),
    requests_4xx: AtomicU64 = .init(0),
    requests_401: AtomicU64 = .init(0),
    requests_503: AtomicU64 = .init(0),
    requests_5xx: AtomicU64 = .init(0),

    // Generation lifecycle counters
    requests_cancelled: AtomicU64 = .init(0),
    requests_timed_out: AtomicU64 = .init(0),
    requests_repetition_stopped: AtomicU64 = .init(0),
    sse_keepalives_total: AtomicU64 = .init(0),

    // Token counters: `prompt_tokens_total` is billed prompt length; `prefill_tokens_total`
    // is computed uncached prefill tokens (`prompt - cached`) so prefix-cache hits never
    // inflate prefill throughput metrics.
    prompt_tokens_total: AtomicU64 = .init(0),
    prefill_tokens_total: AtomicU64 = .init(0),
    cached_tokens_total: AtomicU64 = .init(0),
    completion_tokens_total: AtomicU64 = .init(0),
    reasoning_tokens_total: AtomicU64 = .init(0),
    tool_calls_total: AtomicU64 = .init(0),

    // Request duration histogram (non-cumulative per-bucket counts; cumulated on scrape).
    latency_buckets: [LATENCY_BUCKET_BOUNDS_MS.len + 1]AtomicU64 = @splat(.init(0)),
    latency_sum_ms: AtomicU64 = .init(0),
    latency_count: AtomicU64 = .init(0),

    // Completion token count histogram (non-cumulative per-bucket counts; cumulated on scrape).
    token_buckets: [TOKEN_BUCKET_BOUNDS.len + 1]AtomicU64 = @splat(.init(0)),
    token_sum: AtomicU64 = .init(0),
    token_count: AtomicU64 = .init(0),

    pub fn init(enabled: bool) MetricsRegistry {
        return .{ .enabled = enabled };
    }

    pub fn recordHttpStatus(self: *MetricsRegistry, status_code: u16) void {
        if (!self.enabled) return;
        // Keep status labels mutually exclusive so `sum(refract_requests_total)` never double-counts 401/503.
        if (status_code >= 200 and status_code < 300) {
            _ = self.requests_2xx.fetchAdd(1, .monotonic);
        } else if (status_code == 401) {
            _ = self.requests_401.fetchAdd(1, .monotonic);
        } else if (status_code >= 400 and status_code < 500) {
            _ = self.requests_4xx.fetchAdd(1, .monotonic);
        } else if (status_code == 503) {
            _ = self.requests_503.fetchAdd(1, .monotonic);
        } else if (status_code >= 500) {
            _ = self.requests_5xx.fetchAdd(1, .monotonic);
        }
    }

    pub fn recordCancelled(self: *MetricsRegistry) void {
        if (!self.enabled) return;
        _ = self.requests_cancelled.fetchAdd(1, .monotonic);
    }

    pub fn recordTimedOut(self: *MetricsRegistry) void {
        if (!self.enabled) return;
        _ = self.requests_timed_out.fetchAdd(1, .monotonic);
    }

    pub fn recordRepetitionStopped(self: *MetricsRegistry) void {
        if (!self.enabled) return;
        _ = self.requests_repetition_stopped.fetchAdd(1, .monotonic);
    }

    pub fn recordSseKeepalive(self: *MetricsRegistry) void {
        if (!self.enabled) return;
        _ = self.sse_keepalives_total.fetchAdd(1, .monotonic);
    }

    /// Updates token totals and latency/token histograms atomically on request completion.
    pub fn recordGenerationComplete(
        self: *MetricsRegistry,
        latency_ms: u64,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        reasoning_tokens: u64,
        tool_calls: u64,
    ) void {
        if (!self.enabled) return;

        const computed_prefill = prompt_tokens -| cached_tokens;
        _ = self.prompt_tokens_total.fetchAdd(prompt_tokens, .monotonic);
        _ = self.prefill_tokens_total.fetchAdd(computed_prefill, .monotonic);
        _ = self.cached_tokens_total.fetchAdd(cached_tokens, .monotonic);
        _ = self.completion_tokens_total.fetchAdd(completion_tokens, .monotonic);
        _ = self.reasoning_tokens_total.fetchAdd(reasoning_tokens, .monotonic);
        if (tool_calls > 0) {
            _ = self.tool_calls_total.fetchAdd(tool_calls, .monotonic);
        }

        // Latency histogram bucket
        var l_idx: usize = LATENCY_BUCKET_BOUNDS_MS.len;
        for (LATENCY_BUCKET_BOUNDS_MS, 0..) |bound, i| {
            if (latency_ms <= bound) {
                l_idx = i;
                break;
            }
        }
        _ = self.latency_buckets[l_idx].fetchAdd(1, .monotonic);
        _ = self.latency_sum_ms.fetchAdd(latency_ms, .monotonic);
        _ = self.latency_count.fetchAdd(1, .monotonic);

        // Completion tokens histogram bucket
        var t_idx: usize = TOKEN_BUCKET_BOUNDS.len;
        for (TOKEN_BUCKET_BOUNDS, 0..) |bound, i| {
            if (completion_tokens <= bound) {
                t_idx = i;
                break;
            }
        }
        _ = self.token_buckets[t_idx].fetchAdd(1, .monotonic);
        _ = self.token_sum.fetchAdd(completion_tokens, .monotonic);
        _ = self.token_count.fetchAdd(1, .monotonic);
    }

    /// Renders all counters, histograms, and live gauges in Prometheus text exposition format
    /// (`text/plain; version=0.0.4`).
    pub fn renderPrometheus(
        self: *const MetricsRegistry,
        allocator: std.mem.Allocator,
        model_id: []const u8,
        snap: RuntimeSnapshot,
    ) std.mem.Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);

        var escaped_model: std.ArrayList(u8) = .empty;
        defer escaped_model.deinit(allocator);
        try appendPromLabelEscaped(&escaped_model, allocator, model_id);
        const m = escaped_model.items;

        const r2xx = self.requests_2xx.load(.monotonic);
        const r4xx = self.requests_4xx.load(.monotonic);
        const r401 = self.requests_401.load(.monotonic);
        const r503 = self.requests_503.load(.monotonic);
        const r5xx = self.requests_5xx.load(.monotonic);

        try appendFmt(&out, allocator,
            \\# HELP refract_requests_total Total HTTP requests served by mutually exclusive status class (4xx excludes 401; 5xx excludes 503).
            \\# TYPE refract_requests_total counter
            \\refract_requests_total{{model="{s}",status="2xx"}} {d}
            \\refract_requests_total{{model="{s}",status="4xx"}} {d}
            \\refract_requests_total{{model="{s}",status="401"}} {d}
            \\refract_requests_total{{model="{s}",status="503"}} {d}
            \\refract_requests_total{{model="{s}",status="5xx"}} {d}
            \\# HELP refract_requests_cancelled_total Requests cancelled by disconnect or shutdown.
            \\# TYPE refract_requests_cancelled_total counter
            \\refract_requests_cancelled_total{{model="{s}"}} {d}
            \\# HELP refract_requests_timed_out_total Requests terminated by stall timeout.
            \\# TYPE refract_requests_timed_out_total counter
            \\refract_requests_timed_out_total{{model="{s}"}} {d}
            \\# HELP refract_requests_repetition_stopped_total Requests terminated by repetition-loop guard.
            \\# TYPE refract_requests_repetition_stopped_total counter
            \\refract_requests_repetition_stopped_total{{model="{s}"}} {d}
            \\# HELP refract_sse_keepalives_total SSE keepalive comments emitted during silent intervals.
            \\# TYPE refract_sse_keepalives_total counter
            \\refract_sse_keepalives_total{{model="{s}"}} {d}
            \\
        , .{
            m, r2xx,
            m, r4xx,
            m, r401,
            m, r503,
            m, r5xx,
            m, self.requests_cancelled.load(.monotonic),
            m, self.requests_timed_out.load(.monotonic),
            m, self.requests_repetition_stopped.load(.monotonic),
            m, self.sse_keepalives_total.load(.monotonic),
        });

        try appendFmt(&out, allocator,
            \\# HELP refract_prompt_tokens_total Total billed prompt tokens across completed requests.
            \\# TYPE refract_prompt_tokens_total counter
            \\refract_prompt_tokens_total{{model="{s}"}} {d}
            \\# HELP refract_prefill_tokens_total Total computed uncached prefill tokens (excludes prefix-cache hits).
            \\# TYPE refract_prefill_tokens_total counter
            \\refract_prefill_tokens_total{{model="{s}"}} {d}
            \\# HELP refract_cached_tokens_total Total prompt tokens served from coarse prefix cache.
            \\# TYPE refract_cached_tokens_total counter
            \\refract_cached_tokens_total{{model="{s}"}} {d}
            \\# HELP refract_completion_tokens_total Total generated completion tokens.
            \\# TYPE refract_completion_tokens_total counter
            \\refract_completion_tokens_total{{model="{s}"}} {d}
            \\# HELP refract_reasoning_tokens_total Total generated reasoning tokens inside think blocks.
            \\# TYPE refract_reasoning_tokens_total counter
            \\refract_reasoning_tokens_total{{model="{s}"}} {d}
            \\# HELP refract_tool_calls_total Total parsed tool calls emitted.
            \\# TYPE refract_tool_calls_total counter
            \\refract_tool_calls_total{{model="{s}"}} {d}
            \\
        , .{
            m, self.prompt_tokens_total.load(.monotonic),
            m, self.prefill_tokens_total.load(.monotonic),
            m, self.cached_tokens_total.load(.monotonic),
            m, self.completion_tokens_total.load(.monotonic),
            m, self.reasoning_tokens_total.load(.monotonic),
            m, self.tool_calls_total.load(.monotonic),
        });

        // Latency histogram (seconds)
        try out.appendSlice(allocator,
            \\# HELP refract_request_duration_seconds End-to-end generation request latency in seconds.
            \\# TYPE refract_request_duration_seconds histogram
            \\
        );
        var lat_cum: u64 = 0;
        for (LATENCY_BUCKET_BOUNDS_MS, 0..) |bound_ms, i| {
            lat_cum += self.latency_buckets[i].load(.monotonic);
            const sec: f64 = @as(f64, @floatFromInt(bound_ms)) / 1000.0;
            try appendFmt(&out, allocator, "refract_request_duration_seconds_bucket{{model=\"{s}\",le=\"{d:.3}\"}} {d}\n", .{ m, sec, lat_cum });
        }
        lat_cum += self.latency_buckets[LATENCY_BUCKET_BOUNDS_MS.len].load(.monotonic);
        const lat_sum_sec: f64 = @as(f64, @floatFromInt(self.latency_sum_ms.load(.monotonic))) / 1000.0;
        try appendFmt(&out, allocator, "refract_request_duration_seconds_bucket{{model=\"{s}\",le=\"+Inf\"}} {d}\n", .{ m, lat_cum });
        try appendFmt(&out, allocator, "refract_request_duration_seconds_sum{{model=\"{s}\"}} {d:.6}\n", .{ m, lat_sum_sec });
        try appendFmt(&out, allocator, "refract_request_duration_seconds_count{{model=\"{s}\"}} {d}\n", .{ m, self.latency_count.load(.monotonic) });

        // Completion token histogram
        try out.appendSlice(allocator,
            \\# HELP refract_completion_tokens_per_request Distribution of generated completion tokens per request.
            \\# TYPE refract_completion_tokens_per_request histogram
            \\
        );
        var tok_cum: u64 = 0;
        for (TOKEN_BUCKET_BOUNDS, 0..) |bound, i| {
            tok_cum += self.token_buckets[i].load(.monotonic);
            try appendFmt(&out, allocator, "refract_completion_tokens_per_request_bucket{{model=\"{s}\",le=\"{d}\"}} {d}\n", .{ m, bound, tok_cum });
        }
        tok_cum += self.token_buckets[TOKEN_BUCKET_BOUNDS.len].load(.monotonic);
        try appendFmt(&out, allocator, "refract_completion_tokens_per_request_bucket{{model=\"{s}\",le=\"+Inf\"}} {d}\n", .{ m, tok_cum });
        try appendFmt(&out, allocator, "refract_completion_tokens_per_request_sum{{model=\"{s}\"}} {d}\n", .{ m, self.token_sum.load(.monotonic) });
        try appendFmt(&out, allocator, "refract_completion_tokens_per_request_count{{model=\"{s}\"}} {d}\n", .{ m, self.token_count.load(.monotonic) });

        // Live runtime gauges
        try appendFmt(&out, allocator,
            \\# HELP refract_active_requests Currently executing GPU inference requests.
            \\# TYPE refract_active_requests gauge
            \\refract_active_requests{{model="{s}"}} {d}
            \\# HELP refract_queued_requests Requests waiting in bounded admission queue.
            \\# TYPE refract_queued_requests gauge
            \\refract_queued_requests{{model="{s}"}} {d}
            \\# HELP refract_prefix_cache_entries Number of cached coarse prefix snapshots.
            \\# TYPE refract_prefix_cache_entries gauge
            \\refract_prefix_cache_entries{{model="{s}"}} {d}
            \\# HELP refract_prefix_cache_hits_total Coarse prefix cache hits.
            \\# TYPE refract_prefix_cache_hits_total counter
            \\refract_prefix_cache_hits_total{{model="{s}"}} {d}
            \\# HELP refract_prefix_cache_misses_total Coarse prefix cache misses.
            \\# TYPE refract_prefix_cache_misses_total counter
            \\refract_prefix_cache_misses_total{{model="{s}"}} {d}
            \\# HELP refract_prefix_cache_evictions_total Coarse prefix cache LRU evictions.
            \\# TYPE refract_prefix_cache_evictions_total counter
            \\refract_prefix_cache_evictions_total{{model="{s}"}} {d}
            \\# HELP refract_prefix_cache_gpu_bytes GPU bytes retained in coarse prefix cache.
            \\# TYPE refract_prefix_cache_gpu_bytes gauge
            \\refract_prefix_cache_gpu_bytes{{model="{s}"}} {d}
            \\# HELP refract_spec_proposed_total Speculative draft tokens proposed.
            \\# TYPE refract_spec_proposed_total counter
            \\refract_spec_proposed_total{{model="{s}"}} {d}
            \\# HELP refract_spec_accepted_total Speculative draft tokens accepted.
            \\# TYPE refract_spec_accepted_total counter
            \\refract_spec_accepted_total{{model="{s}"}} {d}
            \\# HELP refract_guest_requests_total Disjoint requests served in isolated GuestScope without evicting main cache.
            \\# TYPE refract_guest_requests_total counter
            \\refract_guest_requests_total{{model="{s}"}} {d}
            \\# HELP refract_gpu_driver_allocated_bytes Live GPU driver-reported allocated bytes.
            \\# TYPE refract_gpu_driver_allocated_bytes gauge
            \\refract_gpu_driver_allocated_bytes{{model="{s}"}} {d}
            \\# HELP refract_gpu_tracked_allocated_bytes Live engine-tracked GPU buffer allocated bytes.
            \\# TYPE refract_gpu_tracked_allocated_bytes gauge
            \\refract_gpu_tracked_allocated_bytes{{model="{s}"}} {d}
            \\# HELP refract_gpu_live_buffers Live engine-tracked GPU buffer count.
            \\# TYPE refract_gpu_live_buffers gauge
            \\refract_gpu_live_buffers{{model="{s}"}} {d}
            \\
        , .{
            m, snap.active_requests,
            m, snap.queued_requests,
            m, snap.prefix_cache_entries,
            m, snap.prefix_cache_hits,
            m, snap.prefix_cache_misses,
            m, snap.prefix_cache_evictions,
            m, snap.prefix_cache_gpu_bytes,
            m, snap.spec_proposed,
            m, snap.spec_accepted,
            m, snap.guest_requests,
            m, snap.gpu_driver_allocated_bytes,
            m, snap.gpu_tracked_allocated_bytes,
            m, snap.gpu_live_buffers,
        });

        return out.toOwnedSlice(allocator);
    }
};

fn appendPromLabelEscaped(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    s: []const u8,
) std.mem.Allocator.Error!void {
    for (s) |c| {
        switch (c) {
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '"' => try out.appendSlice(allocator, "\\\""),
            '\n' => try out.appendSlice(allocator, "\\n"),
            else => try out.append(allocator, c),
        }
    }
}

fn appendFmt(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    comptime fmt: []const u8,
    args: anytype,
) std.mem.Allocator.Error!void {
    const formatted = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(formatted);
    try out.appendSlice(allocator, formatted);
}
