const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const metal = @import("../metal/mod.zig");
const budget_mod = @import("budget.zig");

pub const SchedulerError = budget_mod.SchedulerError;
pub const MemoryBudget = budget_mod.MemoryBudget;
pub const SessionMemoryEstimate = budget_mod.SessionMemoryEstimate;
pub const BudgetSnapshot = budget_mod.BudgetSnapshot;

pub const Error = SchedulerError || metal.RuntimeError;

/// Multi-session GPU execution strategy.
pub const ExecutionMode = enum(u8) {
    /// Batches all active decoding sessions for a tick into ONE shared Metal `CommandBuffer`
    /// using a concurrent compute encoder (`MTLDispatchTypeConcurrent`), amortizing host-submit
    /// overhead across all concurrent sessions while preserving 0.0 bit-identical outputs.
    batched_command_buffer = 0,
    /// G4 baseline: submits one Metal `CommandBuffer` per active session per tick (for exact
    /// before-vs-after profiling and invariance comparison).
    serial_per_session = 1,
    /// G6 multi-queue parallel execution: submits one async `CommandBuffer` per active session
    /// across independent `MTLCommandQueue`s (non-blocking `commit` for all sessions, then `wait`),
    /// enabling true simultaneous hardware execution across Apple Silicon GPU cores while
    /// sharing read-only weights in L2/SLC cache.
    concurrent_queues = 2,
};

pub const SchedulerConfig = struct {
    /// Maximum simultaneously active GPU sessions.
    max_concurrency: usize = 8,
    /// Optional explicit session memory budget in bytes (`null` -> 80% of `recommendedMaxWorkingSetSize`).
    max_budget_bytes: ?u64 = null,
    /// Batched multi-session command buffer (default) vs serial per-session submission.
    execution_mode: ExecutionMode = .batched_command_buffer,
    /// When `true` (default), requests that exceed current headroom or `max_concurrency` wait in
    /// a FIFO backpressure queue until active sessions complete or are cancelled.
    /// Single requests larger than `max_budget_bytes` ALWAYS fail immediately with `error.MemoryBudgetExceeded`.
    queue_on_backpressure: bool = true,
};

pub const RequestSpec = struct {
    prompt: []const u32,
    max_new_tokens: usize,
    session_config: generation.SessionConfig = .{},
    capture_pre_sample_logits: bool = false,
};

pub const RequestStatus = enum(u8) {
    queued = 0,
    prefilling = 1,
    decoding = 2,
    completed = 3,
    cancelled = 4,
};

pub const RequestMetrics = struct {
    request_id: u64,
    status: RequestStatus,
    mode: generation.GenerationMode,
    stop_reason: ?generation.StopReason,
    tokens_prefilled: u64,
    tokens_emitted: u64,
    queue_wait_ns: u64,
    prefill_ns: u64,
    ttft_ns: u64,
    decode_ns: u64,
    total_ns: u64,
    itl_p50_ns: u64,
    itl_p95_ns: u64,
    itl_mean_ns: u64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    counters: generation.GenerationCounters,
    gpu_stats: metal.MetalGpuStats,
};

pub const SchedulerMetrics = struct {
    execution_mode: ExecutionMode,
    total_requests_submitted: u64,
    total_requests_completed: u64,
    total_requests_cancelled: u64,
    peak_concurrency: usize,
    peak_queued: usize,
    total_wall_ns: u64,
    total_prefill_tokens: u64,
    total_decode_tokens: u64,
    /// Aggregate prefill tokens/sec across all completed/cancelled requests over total prefill wall time.
    aggregate_prefill_tok_s: f64,
    /// Aggregate decode tokens/sec (`total_decode_tokens / decode_phase_wall_s`).
    /// Never conflated with `mean_per_request_decode_tok_s` (Mandate §2 & §13).
    aggregate_decode_tok_s: f64,
    /// Mean single-request decode rate across completed requests.
    mean_per_request_decode_tok_s: f64,
    mean_ttft_ns: u64,
    p50_itl_ns: u64,
    p95_itl_ns: u64,
    command_buffers_submitted: u64,
    total_dispatches: u64,
    total_gpu_ns: u64,
    total_host_encode_ns: u64,
    total_host_submit_to_complete_ns: u64,
    peak_tracked_allocated_bytes: u64,
    peak_driver_allocated_bytes: u64,
};

fn computePercentileNs(allocator: std.mem.Allocator, samples: []const u64, pct_num: usize, pct_den: usize) !u64 {
    if (samples.len == 0) return 0;
    const sorted = try allocator.dupe(u64, samples);
    defer allocator.free(sorted);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    const idx = ((sorted.len - 1) * pct_num) / pct_den;
    return sorted[idx];
}

const RequestEntry = struct {
    id: u64,
    status: RequestStatus,
    prompt: []u32,
    max_new_tokens: usize,
    session_config: generation.SessionConfig,
    capture_pre_sample_logits: bool,
    estimate: SessionMemoryEstimate,
    reserved_bytes: u64 = 0,

    session: ?metal.MetalSession = null,
    emitted_tokens: std.ArrayList(u32) = .empty,
    captured_logits: std.ArrayList(f32) = .empty,
    itl_samples_ns: std.ArrayList(u64) = .empty,

    stop_reason: ?generation.StopReason = null,
    counters_snapshot: generation.GenerationCounters = .{},
    gpu_stats_snapshot: metal.MetalGpuStats = .{},

    submitted_ns: u64 = 0,
    admitted_ns: u64 = 0,
    prefill_start_ns: u64 = 0,
    prefill_end_ns: u64 = 0,
    first_token_ns: u64 = 0,
    last_token_ns: u64 = 0,
    finished_ns: u64 = 0,

    fn deinit(self: *RequestEntry, allocator: std.mem.Allocator) void {
        if (self.session) |*s| {
            s.deinit();
            self.session = null;
        }
        allocator.free(self.prompt);
        self.emitted_tokens.deinit(allocator);
        self.captured_logits.deinit(allocator);
        self.itl_samples_ns.deinit(allocator);
    }

    fn activeCounters(self: *const RequestEntry) generation.GenerationCounters {
        return if (self.session) |*s| s.counters else self.counters_snapshot;
    }

    fn activeGpuStats(self: *const RequestEntry) metal.MetalGpuStats {
        return if (self.session) |*s| s.gpu_stats else self.gpu_stats_snapshot;
    }

    fn releaseActiveSession(self: *RequestEntry, budget: *MemoryBudget) void {
        if (self.session) |*s| {
            self.counters_snapshot = s.counters;
            self.gpu_stats_snapshot = s.gpu_stats;
            s.deinit();
            self.session = null;
        }
        if (self.reserved_bytes > 0) {
            budget.release(self.reserved_bytes);
            self.reserved_bytes = 0;
        }
    }
};

/// Multi-session concurrent Apple Silicon Metal scheduler sharing read-only `MetalPhotonWeights`.
/// Provides explicit unified-memory admission control, FIFO backpressure queueing, fair interleaved
/// multi-session ticks (with single-command-buffer batching across concurrent sessions), immediate
/// mid-flight cancellation with GPU buffer reclamation, and full per-request & aggregate telemetry.
pub const ConcurrentScheduler = struct {
    allocator: std.mem.Allocator,
    device: *metal.Device,
    kernels: *const metal.PhotonKernelLib,
    weights: *const metal.MetalPhotonWeights,
    config: SchedulerConfig,
    budget: MemoryBudget,
    profiler: metal.Profiler,
    queue_pool: []metal.CommandQueue,

    requests: std.ArrayList(*RequestEntry) = .empty,
    next_request_id: u64 = 1,

    peak_concurrency: usize = 0,
    peak_queued: usize = 0,
    command_buffers_submitted: u64 = 0,
    total_dispatches: u64 = 0,
    total_gpu_ns: u64 = 0,
    total_host_encode_ns: u64 = 0,
    total_host_submit_to_complete_ns: u64 = 0,
    peak_tracked_allocated_bytes: u64 = 0,
    peak_driver_allocated_bytes: u64 = 0,
    first_activity_ns: u64 = 0,
    last_activity_ns: u64 = 0,
    total_prefill_wall_ns: u64 = 0,
    total_decode_wall_ns: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *metal.Device,
        kernels: *const metal.PhotonKernelLib,
        weights: *const metal.MetalPhotonWeights,
        config: SchedulerConfig,
    ) Error!ConcurrentScheduler {
        if (config.max_concurrency == 0) return error.InvalidSchedulerConfig;
        const budget = try MemoryBudget.initForDevice(device, weights, config.max_budget_bytes);
        const pool_len: usize = if (config.execution_mode == .concurrent_queues)
            @min(config.max_concurrency, 8)
        else
            0;
        const queue_pool: []metal.CommandQueue = if (pool_len > 0) blk: {
            const pool = try allocator.alloc(metal.CommandQueue, pool_len);
            var q_init: usize = 0;
            errdefer {
                for (pool[0..q_init]) |*q| q.deinit();
                allocator.free(pool);
            }
            for (pool) |*q| {
                q.* = try device.createCommandQueue();
                q_init += 1;
            }
            break :blk pool;
        } else &.{};
        errdefer if (queue_pool.len > 0) {
            for (queue_pool) |*q| q.deinit();
            allocator.free(queue_pool);
        };

        var sched = ConcurrentScheduler{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .weights = weights,
            .config = config,
            .budget = budget,
            .profiler = metal.Profiler.init(true),
            .queue_pool = queue_pool,
        };
        sched.sampleMemoryPeaks();
        return sched;
    }

    pub fn deinit(self: *ConcurrentScheduler) void {
        for (self.requests.items) |req| {
            req.releaseActiveSession(&self.budget);
            req.deinit(self.allocator);
            self.allocator.destroy(req);
        }
        self.requests.deinit(self.allocator);
        if (self.queue_pool.len > 0) {
            for (self.queue_pool) |*q| q.deinit();
            self.allocator.free(self.queue_pool);
        }
    }

    fn sampleMemoryPeaks(self: *ConcurrentScheduler) void {
        const tracked = self.device.accounting.totalAllocatedBytes();
        if (tracked > self.peak_tracked_allocated_bytes) {
            self.peak_tracked_allocated_bytes = tracked;
        }
        const driver = self.device.driverCurrentAllocatedBytes();
        if (driver > self.peak_driver_allocated_bytes) {
            self.peak_driver_allocated_bytes = driver;
        }
    }

    fn findRequest(self: *const ConcurrentScheduler, request_id: u64) SchedulerError!*RequestEntry {
        for (self.requests.items) |req| {
            if (req.id == request_id) return req;
        }
        return error.RequestNotFound;
    }

    pub fn activeCount(self: *const ConcurrentScheduler) usize {
        var count: usize = 0;
        for (self.requests.items) |req| {
            if (req.status == .prefilling or req.status == .decoding) count += 1;
        }
        return count;
    }

    pub fn queuedCount(self: *const ConcurrentScheduler) usize {
        var count: usize = 0;
        for (self.requests.items) |req| {
            if (req.status == .queued) count += 1;
        }
        return count;
    }

    pub fn remainingWorkCount(self: *const ConcurrentScheduler) usize {
        var count: usize = 0;
        for (self.requests.items) |req| {
            if (req.status == .queued or req.status == .prefilling or req.status == .decoding) {
                count += 1;
            }
        }
        return count;
    }

    fn tryAdmitRequest(self: *ConcurrentScheduler, req: *RequestEntry) Error!bool {
        if (self.activeCount() >= self.config.max_concurrency) return false;
        if (!self.budget.canAdmit(req.estimate.admission_peak_bytes)) return false;

        try self.budget.reserve(req.estimate.admission_peak_bytes);
        errdefer self.budget.release(req.estimate.admission_peak_bytes);

        req.session = try metal.MetalSession.init(
            self.allocator,
            self.device,
            self.kernels,
            self.weights,
            req.session_config,
        );
        req.reserved_bytes = req.estimate.admission_peak_bytes;
        req.status = .prefilling;
        req.admitted_ns = metal.profiler.hostTimeNs();

        const act = self.activeCount();
        if (act > self.peak_concurrency) self.peak_concurrency = act;
        self.sampleMemoryPeaks();
        return true;
    }

    fn admitQueued(self: *ConcurrentScheduler) Error!void {
        for (self.requests.items) |req| {
            if (req.status != .queued) continue;
            if (self.activeCount() >= self.config.max_concurrency) break;
            if (self.budget.canAdmit(req.estimate.admission_peak_bytes)) {
                _ = try self.tryAdmitRequest(req);
            }
        }
    }

    /// Submits a new generation request under memory-budget admission control.
    /// - If `estimate.admission_peak_bytes > max_budget_bytes`: fails immediately with `error.MemoryBudgetExceeded`.
    /// - If headroom & concurrency slots allow: admits immediately and allocates its `MetalSession`.
    /// - Otherwise: queues in FIFO backpressure queue if `queue_on_backpressure == true`, else fails with `error.MemoryBudgetExceeded`.
    pub fn submit(self: *ConcurrentScheduler, spec: RequestSpec) Error!u64 {
        const cfg = &self.weights.config;
        if (spec.prompt.len > spec.session_config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }
        for (spec.prompt) |tok| {
            if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
        }
        if (spec.session_config.mode == .rec_gen and cfg.num_levels == 1 and cfg.d_0_enc != cfg.d0Dec()) {
            return error.RecGenUnsupportedForDimMismatch;
        }
        if (spec.session_config.eos_token_id) |eos| {
            if (eos >= cfg.vocab_size) return error.InvalidSessionConfig;
        }
        _ = try generation.Sampler.init(spec.session_config.sampling);

        const est = try SessionMemoryEstimate.estimate(cfg, spec.session_config, .f32);
        if (!self.budget.canEverFit(est.admission_peak_bytes)) {
            self.budget.rejected_total += 1;
            return error.MemoryBudgetExceeded;
        }
        if (!self.config.queue_on_backpressure) {
            if (self.activeCount() >= self.config.max_concurrency or !self.budget.canAdmit(est.admission_peak_bytes)) {
                self.budget.rejected_total += 1;
                return error.MemoryBudgetExceeded;
            }
        }

        const prompt_copy = try self.allocator.dupe(u32, spec.prompt);
        errdefer self.allocator.free(prompt_copy);

        const req = try self.allocator.create(RequestEntry);
        errdefer self.allocator.destroy(req);

        const now = metal.profiler.hostTimeNs();
        if (self.first_activity_ns == 0) self.first_activity_ns = now;
        self.last_activity_ns = now;

        const id = self.next_request_id;
        self.next_request_id += 1;

        req.* = .{
            .id = id,
            .status = .queued,
            .prompt = prompt_copy,
            .max_new_tokens = spec.max_new_tokens,
            .session_config = spec.session_config,
            .capture_pre_sample_logits = spec.capture_pre_sample_logits,
            .estimate = est,
            .submitted_ns = now,
        };
        try req.emitted_tokens.ensureTotalCapacity(self.allocator, spec.max_new_tokens);
        if (spec.capture_pre_sample_logits) {
            try req.captured_logits.ensureTotalCapacity(self.allocator, spec.max_new_tokens * cfg.vocab_size);
        }

        try self.requests.append(self.allocator, req);

        if (!(try self.tryAdmitRequest(req))) {
            const q = self.queuedCount();
            if (q > self.peak_queued) self.peak_queued = q;
        }
        return id;
    }

    /// Cancels a queued or active request immediately, reclaiming its GPU buffers and budget
    /// reservation without affecting sibling sessions, and admitting newly unblocked queued work.
    pub fn cancel(self: *ConcurrentScheduler, request_id: u64) Error!void {
        const req = try self.findRequest(request_id);
        if (req.status == .completed or req.status == .cancelled) return;

        if (req.session) |*s| {
            s.cancel();
        }
        req.releaseActiveSession(&self.budget);
        req.status = .cancelled;
        req.stop_reason = .cancelled;
        req.finished_ns = metal.profiler.hostTimeNs();
        self.last_activity_ns = req.finished_ns;

        try self.admitQueued();
    }

    fn completeRequest(self: *ConcurrentScheduler, req: *RequestEntry, reason: generation.StopReason, now: u64) void {
        req.status = .completed;
        req.stop_reason = reason;
        req.finished_ns = now;
        self.last_activity_ns = now;
        req.releaseActiveSession(&self.budget);
    }

    /// Advances all admitted requests by one fair scheduling tick:
    /// 1. Admits any queued requests that fit within `max_concurrency` and `MemoryBudget`.
    /// 2. Runs GPU prefill for admitted `.prefilling` requests (shrinking `.rec_gen` budget
    ///    immediately upon lower-encoder KV release so additional queued requests can admit).
    /// 3. Advances all `.decoding` requests by 1 token (using ONE shared Metal `CommandBuffer`
    ///    in `.batched_command_buffer` mode or individual command buffers in `.serial_per_session`).
    /// Returns the number of requests still queued or active.
    pub fn stepTick(self: *ConcurrentScheduler) Error!usize {
        try self.admitQueued();

        // Phase 1: Prefill any newly admitted `.prefilling` requests.
        var any_prefilled = false;
        for (self.requests.items) |req| {
            if (req.status != .prefilling) continue;
            const sess = &req.session.?;
            const prev_cmds = sess.gpu_stats.prefill_command_buffers;
            const prev_disp = sess.gpu_stats.total_dispatches;
            const prev_gpu = sess.gpu_stats.total_gpu_ns;
            const prev_enc = sess.gpu_stats.total_host_encode_ns;
            const prev_sub = sess.gpu_stats.total_host_submit_to_complete_ns;

            req.prefill_start_ns = metal.profiler.hostTimeNs();
            try sess.prefill(req.prompt);
            req.prefill_end_ns = metal.profiler.hostTimeNs();
            self.total_prefill_wall_ns += req.prefill_end_ns -| req.prefill_start_ns;
            self.last_activity_ns = req.prefill_end_ns;
            any_prefilled = true;

            self.command_buffers_submitted += sess.gpu_stats.prefill_command_buffers - prev_cmds;
            self.total_dispatches += sess.gpu_stats.total_dispatches - prev_disp;
            self.total_gpu_ns += sess.gpu_stats.total_gpu_ns - prev_gpu;
            self.total_host_encode_ns += sess.gpu_stats.total_host_encode_ns - prev_enc;
            self.total_host_submit_to_complete_ns += sess.gpu_stats.total_host_submit_to_complete_ns - prev_sub;
            self.sampleMemoryPeaks();

            // Reclaim lower-encoder KV reservation immediately after RecGen post-prefill release!
            if (req.session_config.mode == .rec_gen and !req.session_config.retain_encoder_for_multiturn) {
                const new_res = req.estimate.steady_state_total_bytes;
                self.budget.shrinkReservation(req.reserved_bytes, new_res);
                req.reserved_bytes = new_res;
            }

            if (req.max_new_tokens == 0) {
                req.first_token_ns = req.prefill_end_ns;
                self.completeRequest(req, .max_tokens, req.prefill_end_ns);
            } else {
                req.status = .decoding;
            }
        }

        if (any_prefilled) {
            try self.admitQueued();
        }

        // Phase 2: Collect active `.decoding` requests for this tick.
        var active_reqs: std.ArrayList(*RequestEntry) = .empty;
        defer active_reqs.deinit(self.allocator);
        for (self.requests.items) |req| {
            if (req.status == .decoding) {
                try active_reqs.append(self.allocator, req);
            }
        }
        if (active_reqs.items.len == 0) {
            return self.remainingWorkCount();
        }

        const decode_tick_start = metal.profiler.hostTimeNs();

        switch (self.config.execution_mode) {
            .serial_per_session => {
                for (active_reqs.items) |req| {
                    const sess = &req.session.?;
                    if (req.emitted_tokens.items.len >= req.max_new_tokens) {
                        self.completeRequest(req, .max_tokens, metal.profiler.hostTimeNs());
                        continue;
                    }
                    if (sess.counters.tokens_ingested >= sess.config.max_context_tokens) {
                        self.completeRequest(req, .context_limit, metal.profiler.hostTimeNs());
                        continue;
                    }
                    if (req.capture_pre_sample_logits) {
                        try req.captured_logits.appendSlice(self.allocator, sess.last_logits);
                    }

                    const prev_cmds = sess.gpu_stats.decode_command_buffers;
                    const prev_disp = sess.gpu_stats.total_dispatches;
                    const prev_gpu = sess.gpu_stats.total_gpu_ns;
                    const prev_enc = sess.gpu_stats.total_host_encode_ns;
                    const prev_sub = sess.gpu_stats.total_host_submit_to_complete_ns;

                    const step = try sess.stepToken();
                    const now = metal.profiler.hostTimeNs();
                    self.last_activity_ns = now;

                    self.command_buffers_submitted += sess.gpu_stats.decode_command_buffers - prev_cmds;
                    self.total_dispatches += sess.gpu_stats.total_dispatches - prev_disp;
                    self.total_gpu_ns += sess.gpu_stats.total_gpu_ns - prev_gpu;
                    self.total_host_encode_ns += sess.gpu_stats.total_host_encode_ns - prev_enc;
                    self.total_host_submit_to_complete_ns += sess.gpu_stats.total_host_submit_to_complete_ns - prev_sub;

                    try req.emitted_tokens.append(self.allocator, step.token);
                    if (req.emitted_tokens.items.len == 1) {
                        req.first_token_ns = now;
                    } else {
                        try req.itl_samples_ns.append(self.allocator, now -| req.last_token_ns);
                    }
                    req.last_token_ns = now;

                    if (step.is_eos) {
                        self.completeRequest(req, .eos, now);
                    } else if (req.emitted_tokens.items.len >= req.max_new_tokens) {
                        self.completeRequest(req, .max_tokens, now);
                    } else if (sess.counters.tokens_ingested >= sess.config.max_context_tokens) {
                        self.completeRequest(req, .context_limit, now);
                    }
                }
            },
            .batched_command_buffer => {
                const PreparedItem = struct {
                    req: *RequestEntry,
                    step: metal.PreparedDecodeStep,
                    dispatches: u32 = 0,
                };
                var prepared: std.ArrayList(PreparedItem) = .empty;
                defer prepared.deinit(self.allocator);
                try prepared.ensureTotalCapacity(self.allocator, active_reqs.items.len);

                var gpu_batch_count: usize = 0;

                // 1. Host sampling & EOS check for every active session (zero GPU work on EOS).
                for (active_reqs.items) |req| {
                    const sess = &req.session.?;
                    if (req.emitted_tokens.items.len >= req.max_new_tokens) {
                        self.completeRequest(req, .max_tokens, metal.profiler.hostTimeNs());
                        continue;
                    }
                    if (sess.counters.tokens_ingested >= sess.config.max_context_tokens) {
                        self.completeRequest(req, .context_limit, metal.profiler.hostTimeNs());
                        continue;
                    }
                    if (req.capture_pre_sample_logits) {
                        try req.captured_logits.appendSlice(self.allocator, sess.last_logits);
                    }

                    const prep = try sess.beginDecodeStep();
                    try prepared.append(self.allocator, .{ .req = req, .step = prep });
                    if (prep.needs_gpu) gpu_batch_count += 1;
                }

                // 2. Encode ALL active non-EOS sessions into ONE shared Metal CommandBuffer & Concurrent ComputeEncoder!
                var shared_sample: ?metal.TimingSample = null;
                if (gpu_batch_count > 0) {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    {
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        errdefer enc.end();
                        for (prepared.items) |*item| {
                            if (!item.step.needs_gpu) continue;
                            const sess = &item.req.session.?;
                            const enc_res = try sess.encodePreparedDecodeStep(&cmd, &enc, item.step);
                            item.dispatches = enc_res.dispatches;
                        }
                        enc.end();
                    }

                    const sample = try metal.PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "scheduler_batch_tick");
                    shared_sample = sample;
                    self.command_buffers_submitted += 1;
                    self.total_dispatches += sample.dispatch_count;
                    self.total_gpu_ns += sample.gpu_duration_ns;
                    self.total_host_encode_ns += sample.host_encode_ns;
                    self.total_host_submit_to_complete_ns += sample.host_submit_to_complete_ns;
                }

                // 3. Finalize emitted tokens, per-request ITL latency, and release completed sessions.
                const now = metal.profiler.hostTimeNs();
                self.last_activity_ns = now;
                for (prepared.items) |item| {
                    const req = item.req;
                    const sess = &req.session.?;
                    if (item.step.needs_gpu) {
                        if (shared_sample) |s| {
                            sess.recordBatchedDecodeTiming(item.dispatches, s, gpu_batch_count);
                        }
                    }

                    try req.emitted_tokens.append(self.allocator, item.step.result.token);
                    if (req.emitted_tokens.items.len == 1) {
                        req.first_token_ns = now;
                    } else {
                        try req.itl_samples_ns.append(self.allocator, now -| req.last_token_ns);
                    }
                    req.last_token_ns = now;

                    if (item.step.result.is_eos) {
                        self.completeRequest(req, .eos, now);
                    } else if (req.emitted_tokens.items.len >= req.max_new_tokens) {
                        self.completeRequest(req, .max_tokens, now);
                    } else if (sess.counters.tokens_ingested >= sess.config.max_context_tokens) {
                        self.completeRequest(req, .context_limit, now);
                    }
                }
            },
            .concurrent_queues => {
                const AsyncItem = struct {
                    req: *RequestEntry,
                    step: metal.PreparedDecodeStep,
                    cmd: ?metal.CommandBuffer = null,
                    label: []const u8 = "eos",
                    dispatches: u32 = 0,
                };
                var items: std.ArrayList(AsyncItem) = .empty;
                defer {
                    for (items.items) |*it| {
                        if (it.cmd) |*cb| cb.deinit();
                    }
                    items.deinit(self.allocator);
                }
                try items.ensureTotalCapacity(self.allocator, active_reqs.items.len);

                // 1. Sample next token for each session and launch async on independent CommandQueues!
                var q_idx: usize = 0;
                for (active_reqs.items) |req| {
                    const sess = &req.session.?;
                    if (req.emitted_tokens.items.len >= req.max_new_tokens) {
                        self.completeRequest(req, .max_tokens, metal.profiler.hostTimeNs());
                        continue;
                    }
                    if (sess.counters.tokens_ingested >= sess.config.max_context_tokens) {
                        self.completeRequest(req, .context_limit, metal.profiler.hostTimeNs());
                        continue;
                    }
                    if (req.capture_pre_sample_logits) {
                        try req.captured_logits.appendSlice(self.allocator, sess.last_logits);
                    }

                    const prep = try sess.beginDecodeStep();
                    var item = AsyncItem{ .req = req, .step = prep };

                    if (prep.needs_gpu) {
                        const q = &self.queue_pool[q_idx % self.queue_pool.len];
                        q_idx += 1;
                        var cb = try q.beginCommandBuffer();
                        errdefer cb.deinit();
                        {
                            var enc = try cb.beginComputeEncoderConcurrent();
                            errdefer enc.end();
                            const enc_res = try sess.encodePreparedDecodeStep(&cb, &enc, prep);
                            item.label = enc_res.label;
                            item.dispatches = enc_res.dispatches;
                            enc.end();
                        }
                        try cb.commit();
                        item.cmd = cb;
                    }

                    try items.append(self.allocator, item);
                }

                // 2. Wait for all concurrently executing command buffers and record metrics.
                var max_gpu_ns: u64 = 0;
                var max_submit_ns: u64 = 0;
                var sum_encode_ns: u64 = 0;
                var sum_dispatches: u64 = 0;
                var submitted_here: u64 = 0;

                for (items.items) |*item| {
                    const req = item.req;
                    const sess = &req.session.?;
                    if (item.cmd) |*cb| {
                        const sample = try cb.wait(&self.profiler, item.label);
                        cb.deinit();
                        item.cmd = null;

                        submitted_here += 1;
                        sum_dispatches += sample.dispatch_count;
                        sum_encode_ns += sample.host_encode_ns;
                        if (sample.gpu_duration_ns > max_gpu_ns) max_gpu_ns = sample.gpu_duration_ns;
                        if (sample.host_submit_to_complete_ns > max_submit_ns) max_submit_ns = sample.host_submit_to_complete_ns;

                        sess.recordBatchedDecodeTiming(item.dispatches, sample, 1);
                    }

                    const now = metal.profiler.hostTimeNs();
                    self.last_activity_ns = now;

                    try req.emitted_tokens.append(self.allocator, item.step.result.token);
                    if (req.emitted_tokens.items.len == 1) {
                        req.first_token_ns = now;
                    } else {
                        try req.itl_samples_ns.append(self.allocator, now -| req.last_token_ns);
                    }
                    req.last_token_ns = now;

                    if (item.step.result.is_eos) {
                        self.completeRequest(req, .eos, now);
                    } else if (req.emitted_tokens.items.len >= req.max_new_tokens) {
                        self.completeRequest(req, .max_tokens, now);
                    } else if (sess.counters.tokens_ingested >= sess.config.max_context_tokens) {
                        self.completeRequest(req, .context_limit, now);
                    }
                }

                self.command_buffers_submitted += submitted_here;
                self.total_dispatches += sum_dispatches;
                self.total_gpu_ns += max_gpu_ns;
                self.total_host_encode_ns += sum_encode_ns;
                self.total_host_submit_to_complete_ns += max_submit_ns;
            },
        }

        const decode_tick_end = metal.profiler.hostTimeNs();
        self.total_decode_wall_ns += decode_tick_end -| decode_tick_start;
        self.sampleMemoryPeaks();

        // Immediately admit queued requests freed by completions in this tick.
        try self.admitQueued();
        return self.remainingWorkCount();
    }

    /// Runs fair interleaved scheduling ticks until all submitted requests complete or are cancelled.
    pub fn runAll(self: *ConcurrentScheduler) Error!SchedulerMetrics {
        while ((try self.stepTick()) > 0) {}
        return self.metrics();
    }

    pub fn requestStatus(self: *const ConcurrentScheduler, request_id: u64) SchedulerError!RequestStatus {
        return (try self.findRequest(request_id)).status;
    }

    pub fn requestTokens(self: *const ConcurrentScheduler, request_id: u64) SchedulerError![]const u32 {
        return (try self.findRequest(request_id)).emitted_tokens.items;
    }

    pub fn requestCapturedLogits(self: *const ConcurrentScheduler, request_id: u64) SchedulerError!?[]const f32 {
        const req = try self.findRequest(request_id);
        return if (req.capture_pre_sample_logits) req.captured_logits.items else null;
    }

    pub fn requestMetrics(self: *const ConcurrentScheduler, request_id: u64) Error!RequestMetrics {
        const req = try self.findRequest(request_id);
        const counters = req.activeCounters();
        const gpu_stats = req.activeGpuStats();

        const queue_wait_ns = if (req.admitted_ns >= req.submitted_ns) req.admitted_ns - req.submitted_ns else 0;
        const prefill_ns = if (req.prefill_end_ns >= req.prefill_start_ns) req.prefill_end_ns - req.prefill_start_ns else 0;
        const ttft_ns = if (req.first_token_ns >= req.admitted_ns) req.first_token_ns - req.admitted_ns else 0;
        const decode_ns = if (req.last_token_ns >= req.prefill_end_ns) req.last_token_ns - req.prefill_end_ns else 0;
        const end_ns = if (req.finished_ns > 0) req.finished_ns else self.last_activity_ns;
        const total_ns = if (end_ns >= req.submitted_ns) end_ns - req.submitted_ns else 0;

        const p50 = try computePercentileNs(self.allocator, req.itl_samples_ns.items, 50, 100);
        const p95 = try computePercentileNs(self.allocator, req.itl_samples_ns.items, 95, 100);
        var sum_itl: u64 = 0;
        for (req.itl_samples_ns.items) |x| sum_itl += x;
        const mean_itl: u64 = if (req.itl_samples_ns.items.len > 0) sum_itl / req.itl_samples_ns.items.len else 0;

        const prefill_tok_s: f64 = if (prefill_ns > 0)
            @as(f64, @floatFromInt(counters.tokens_prefilled)) / (@as(f64, @floatFromInt(prefill_ns)) * 1e-9)
        else
            0.0;
        const decode_tok_s: f64 = if (decode_ns > 0)
            @as(f64, @floatFromInt(counters.tokens_emitted)) / (@as(f64, @floatFromInt(decode_ns)) * 1e-9)
        else
            0.0;

        return .{
            .request_id = req.id,
            .status = req.status,
            .mode = req.session_config.mode,
            .stop_reason = req.stop_reason,
            .tokens_prefilled = counters.tokens_prefilled,
            .tokens_emitted = counters.tokens_emitted,
            .queue_wait_ns = queue_wait_ns,
            .prefill_ns = prefill_ns,
            .ttft_ns = ttft_ns,
            .decode_ns = decode_ns,
            .total_ns = total_ns,
            .itl_p50_ns = p50,
            .itl_p95_ns = p95,
            .itl_mean_ns = mean_itl,
            .prefill_tok_s = prefill_tok_s,
            .decode_tok_s = decode_tok_s,
            .counters = counters,
            .gpu_stats = gpu_stats,
        };
    }

    pub fn metrics(self: *const ConcurrentScheduler) Error!SchedulerMetrics {
        var completed: u64 = 0;
        var cancelled: u64 = 0;
        var total_prefill_toks: u64 = 0;
        var total_decode_toks: u64 = 0;
        var sum_per_req_decode_tok_s: f64 = 0.0;
        var sum_ttft_ns: u64 = 0;

        var all_itls: std.ArrayList(u64) = .empty;
        defer all_itls.deinit(self.allocator);

        for (self.requests.items) |req| {
            const rm = try self.requestMetrics(req.id);
            total_prefill_toks += rm.tokens_prefilled;
            total_decode_toks += rm.tokens_emitted;
            if (req.status == .completed) {
                completed += 1;
                sum_per_req_decode_tok_s += rm.decode_tok_s;
                sum_ttft_ns += rm.ttft_ns;
            } else if (req.status == .cancelled) {
                cancelled += 1;
            }
            try all_itls.appendSlice(self.allocator, req.itl_samples_ns.items);
        }

        const wall_ns = self.last_activity_ns -| self.first_activity_ns;
        const agg_prefill = if (self.total_prefill_wall_ns > 0)
            @as(f64, @floatFromInt(total_prefill_toks)) / (@as(f64, @floatFromInt(self.total_prefill_wall_ns)) * 1e-9)
        else
            0.0;
        const agg_decode = if (self.total_decode_wall_ns > 0)
            @as(f64, @floatFromInt(total_decode_toks)) / (@as(f64, @floatFromInt(self.total_decode_wall_ns)) * 1e-9)
        else
            0.0;
        const mean_per_req = if (completed > 0)
            sum_per_req_decode_tok_s / @as(f64, @floatFromInt(completed))
        else
            0.0;
        const mean_ttft = if (completed > 0) sum_ttft_ns / completed else 0;

        return .{
            .execution_mode = self.config.execution_mode,
            .total_requests_submitted = @intCast(self.requests.items.len),
            .total_requests_completed = completed,
            .total_requests_cancelled = cancelled,
            .peak_concurrency = self.peak_concurrency,
            .peak_queued = self.peak_queued,
            .total_wall_ns = wall_ns,
            .total_prefill_tokens = total_prefill_toks,
            .total_decode_tokens = total_decode_toks,
            .aggregate_prefill_tok_s = agg_prefill,
            .aggregate_decode_tok_s = agg_decode,
            .mean_per_request_decode_tok_s = mean_per_req,
            .mean_ttft_ns = mean_ttft,
            .p50_itl_ns = try computePercentileNs(self.allocator, all_itls.items, 50, 100),
            .p95_itl_ns = try computePercentileNs(self.allocator, all_itls.items, 95, 100),
            .command_buffers_submitted = self.command_buffers_submitted,
            .total_dispatches = self.total_dispatches,
            .total_gpu_ns = self.total_gpu_ns,
            .total_host_encode_ns = self.total_host_encode_ns,
            .total_host_submit_to_complete_ns = self.total_host_submit_to_complete_ns,
            .peak_tracked_allocated_bytes = self.peak_tracked_allocated_bytes,
            .peak_driver_allocated_bytes = self.peak_driver_allocated_bytes,
        };
    }
};
