const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const refract = @import("refract");

const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;
const metal = refract.metal;
const sched = refract.scheduler;

const PhotonConfig = photon.PhotonConfig;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const BufferSlice = metal.BufferSlice;
const ConcurrentScheduler = sched.ConcurrentScheduler;

const WEIGHT_SEED: u64 = 20260601;
const PROMPT_SEED: u64 = 20260602;

fn makeBenchmarkConfig() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 4096,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 768,
        .n_heads = 8,
        .n_kv_heads = 8,
        .head_dim = 32,
        .n_layers = 4,
    }) catch unreachable;
}

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-6;
}

fn nsToUs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-3;
}

fn computePercentile(allocator: std.mem.Allocator, values: []const u64, num: usize, den: usize) !u64 {
    if (values.len == 0) return 0;
    const sorted = try allocator.dupe(u64, values);
    defer allocator.free(sorted);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    return sorted[((sorted.len - 1) * num) / den];
}

const KernelProfileEntry = struct {
    name: []const u8,
    shape: []const u8,
    iters: usize,
    mean_gpu_us: f64,
    mean_host_submit_us: f64,
    mean_host_encode_us: f64,
};

fn profilePerKernelAttribution(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    kernels: *const PhotonKernelLib,
    cfg: *const PhotonConfig,
) ![]KernelProfileEntry {
    const iters: usize = 32;
    const d = cfg.d_model;
    const ff = cfg.d_ff;
    const v = cfg.vocab_size;
    const flat_l2 = cfg.chunk_sizes[1] * d;
    const conv_out = cfg.prefix_lens[0] * d;

    var buf_x = try device.allocPrivate(16 * flat_l2 * @sizeOf(f32));
    defer buf_x.deinit();
    var buf_w = try device.allocPrivate(@max(v * d, ff * d) * @sizeOf(f32));
    defer buf_w.deinit();
    var buf_b = try device.allocPrivate(@max(v, conv_out) * @sizeOf(f32));
    defer buf_b.deinit();
    var buf_out = try device.allocPrivate(16 * @max(v, flat_l2) * @sizeOf(f32));
    defer buf_out.deinit();
    var buf_k = try device.allocPrivate(512 * d * @sizeOf(f32));
    defer buf_k.deinit();
    var buf_v = try device.allocPrivate(512 * d * @sizeOf(f32));
    defer buf_v.deinit();
    var buf_tok = try device.allocShared(64 * @sizeOf(u32));
    defer buf_tok.deinit();
    try buf_tok.writeSlice(u32, &.{ 1, 2, 3, 4 });

    var entries: std.ArrayList(KernelProfileEntry) = .empty;
    errdefer entries.deinit(allocator);

    const BenchSpec = struct {
        name: []const u8,
        shape: []const u8,
        kind: enum {
            rmsnorm_1,
            rope_1,
            silu_mul_1,
            residual_add_1,
            embed_1,
            matvec_d_d,
            matvec_d_ff,
            matvec_d_vocab,
            matmul_32_d_d,
            sdpa_local_5,
            sdpa_coarse_512,
            chunk_concat_1,
            converter_1,
            kv_append_1,
        },
    };

    const specs = [_]BenchSpec{
        .{ .name = "rmsnorm_f32", .shape = "[1, 256]", .kind = .rmsnorm_1 },
        .{ .name = "rope_f32", .shape = "[1, 8, 32]", .kind = .rope_1 },
        .{ .name = "silu_mul_f32", .shape = "[768]", .kind = .silu_mul_1 },
        .{ .name = "residual_add_f32", .shape = "[256]", .kind = .residual_add_1 },
        .{ .name = "embed_lookup_f32", .shape = "[1, 256]", .kind = .embed_1 },
        .{ .name = "matvec_f32", .shape = "[1, 256]x[256, 256]", .kind = .matvec_d_d },
        .{ .name = "matvec_f32", .shape = "[1, 256]x[768, 256]", .kind = .matvec_d_ff },
        .{ .name = "matvec_f32 (lm_head)", .shape = "[1, 256]x[4096, 256]", .kind = .matvec_d_vocab },
        .{ .name = "matmul_f32 (prefill)", .shape = "[32, 256]x[256, 256]", .kind = .matmul_32_d_d },
        .{ .name = "causal_sdpa_f32 (local)", .shape = "q=1 kv=5 h=8 hd=32", .kind = .sdpa_local_5 },
        .{ .name = "causal_sdpa_f32 (coarse)", .shape = "q=1 kv=512 h=8 hd=32", .kind = .sdpa_coarse_512 },
        .{ .name = "chunk_concat_f32", .shape = "[1, 4, 64]", .kind = .chunk_concat_1 },
        .{ .name = "converter_proj_f32", .shape = "[1, 256]->[2, 256]", .kind = .converter_1 },
        .{ .name = "kv_cache_append_f32", .shape = "[1, 8, 32]", .kind = .kv_append_1 },
    };

    for (specs) |sp| {
        var gpu_sum: u64 = 0;
        var submit_sum: u64 = 0;
        var encode_sum: u64 = 0;

        // 2 warmup iterations + `iters` measured iterations
        for (0..iters + 2) |it| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            switch (sp.kind) {
                .rmsnorm_1 => try kernels.encodeRmsNorm(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), BufferSlice.whole(&buf_out), 1, d, cfg.norm_eps),
                .rope_1 => try kernels.encodeRopeInPlace(&enc, BufferSlice.whole(&buf_x), 1, cfg.n_heads, cfg.head_dim, 4, cfg.rope_theta),
                .silu_mul_1 => try kernels.encodeSiluMul(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), BufferSlice.whole(&buf_out), ff),
                .residual_add_1 => try kernels.encodeResidualAdd(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), BufferSlice.whole(&buf_out), d),
                .embed_1 => try kernels.encodeEmbedLookup(&enc, BufferSlice.whole(&buf_tok), BufferSlice.whole(&buf_w), BufferSlice.whole(&buf_out), 1, v, d),
                .matvec_d_d => try kernels.encodeMatvec(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), null, BufferSlice.whole(&buf_out), 1, d, d),
                .matvec_d_ff => try kernels.encodeMatvec(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), null, BufferSlice.whole(&buf_out), 1, ff, d),
                .matvec_d_vocab => try kernels.encodeMatvec(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), null, BufferSlice.whole(&buf_out), 1, v, d),
                .matmul_32_d_d => try kernels.encodeMatmul(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), null, BufferSlice.whole(&buf_out), 32, d, d),
                .sdpa_local_5 => try kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_k), BufferSlice.whole(&buf_v), BufferSlice.whole(&buf_out), 1, 5, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 4),
                .sdpa_coarse_512 => try kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_k), BufferSlice.whole(&buf_v), BufferSlice.whole(&buf_out), 1, 512, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 511),
                .chunk_concat_1 => try kernels.encodeChunkConcat(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_out), 1, 4, cfg.d_0_enc, 0),
                .converter_1 => try kernels.encodeConverterProj(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), BufferSlice.whole(&buf_b), BufferSlice.whole(&buf_out), 1, d, cfg.prefix_lens[0], d),
                .kv_append_1 => try kernels.encodeKvCacheAppend(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_w), BufferSlice.whole(&buf_k), BufferSlice.whole(&buf_v), 1, cfg.n_kv_heads, cfg.head_dim, 0, 512),
            }
            enc.end();
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, null, sp.name);
            if (it >= 2) {
                gpu_sum += sample.gpu_duration_ns;
                submit_sum += sample.host_submit_to_complete_ns;
                encode_sum += sample.host_encode_ns;
            }
        }

        const n_f: f64 = @floatFromInt(iters);
        try entries.append(allocator, .{
            .name = sp.name,
            .shape = sp.shape,
            .iters = iters,
            .mean_gpu_us = nsToUs(gpu_sum) / n_f,
            .mean_host_submit_us = nsToUs(submit_sum) / n_f,
            .mean_host_encode_us = nsToUs(encode_sum) / n_f,
        });
    }

    return entries.toOwnedSlice(allocator);
}

const ContextSweepRow = struct {
    mode: []const u8,
    prompt_len: usize,
    output_len: usize,
    cold: bool,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    ttft_ms: f64,
    itl_p50_ms: f64,
    itl_p95_ms: f64,
    prefill_gpu_ms: f64,
    decode_gpu_ms: f64,
    decode_submit_ms: f64,
    total_dispatches: u64,
    enc_kv_logical_bytes: u64,
    enc_kv_allocated_bytes: u64,
    lower_enc_kv_allocated_bytes: u64,
    dec_kv_logical_bytes: u64,
    dec_kv_allocated_bytes: u64,
    driver_allocated_bytes: u64,
};

fn runSingleSessionBench(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    kernels: *const PhotonKernelLib,
    weights: *const MetalPhotonWeights,
    mode: gen.GenerationMode,
    prompt: []const u32,
    output_len: usize,
    cold: bool,
) !ContextSweepRow {
    const max_ctx = prompt.len + output_len + 32;
    var sess = try MetalSession.init(allocator, device, kernels, weights, .{
        .mode = mode,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
    });
    defer sess.deinit();

    const t0 = metal.profiler.hostTimeNs();
    try sess.prefill(prompt);
    const t_prefill_end = metal.profiler.hostTimeNs();
    const prefill_gpu_ns = sess.gpu_stats.total_gpu_ns;
    const prefill_submit_ns = sess.gpu_stats.total_host_submit_to_complete_ns;

    var itls = try allocator.alloc(u64, if (output_len > 1) output_len - 1 else 0);
    defer allocator.free(itls);

    var first_tok_ns: u64 = t_prefill_end;
    var last_tok_ns: u64 = t_prefill_end;
    for (0..output_len) |i| {
        _ = try sess.stepToken();
        const now = metal.profiler.hostTimeNs();
        if (i == 0) {
            first_tok_ns = now;
        } else {
            itls[i - 1] = now -| last_tok_ns;
        }
        last_tok_ns = now;
    }

    const prefill_ns = t_prefill_end -| t0;
    const ttft_ns = first_tok_ns -| t0;
    const decode_ns = last_tok_ns -| t_prefill_end;
    const decode_gpu_ns = sess.gpu_stats.total_gpu_ns -| prefill_gpu_ns;
    const decode_submit_ns = sess.gpu_stats.total_host_submit_to_complete_ns -| prefill_submit_ns;
    const mem = sess.memoryReport();

    return .{
        .mode = @tagName(mode),
        .prompt_len = prompt.len,
        .output_len = output_len,
        .cold = cold,
        .prefill_ms = nsToMs(prefill_ns),
        .prefill_tok_s = @as(f64, @floatFromInt(prompt.len)) / (@as(f64, @floatFromInt(@max(prefill_ns, 1))) * 1e-9),
        .decode_ms = nsToMs(decode_ns),
        .decode_tok_s = @as(f64, @floatFromInt(output_len)) / (@as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9),
        .ttft_ms = nsToMs(ttft_ns),
        .itl_p50_ms = nsToMs(try computePercentile(allocator, itls, 50, 100)),
        .itl_p95_ms = nsToMs(try computePercentile(allocator, itls, 95, 100)),
        .prefill_gpu_ms = nsToMs(prefill_gpu_ns),
        .decode_gpu_ms = nsToMs(decode_gpu_ns),
        .decode_submit_ms = nsToMs(decode_submit_ns),
        .total_dispatches = sess.gpu_stats.total_dispatches,
        .enc_kv_logical_bytes = mem.enc_kv_logical_bytes,
        .enc_kv_allocated_bytes = mem.enc_kv_allocated_bytes,
        .lower_enc_kv_allocated_bytes = mem.lower_enc_kv_allocated_bytes,
        .dec_kv_logical_bytes = mem.dec_kv_logical_bytes,
        .dec_kv_allocated_bytes = mem.dec_kv_allocated_bytes,
        .driver_allocated_bytes = mem.driver_current_allocated_bytes,
    };
}

const ConcurrencyRow = struct {
    mode: []const u8,
    execution_mode: []const u8,
    concurrency: usize,
    prompt_len: usize,
    output_len: usize,
    aggregate_prefill_tok_s: f64,
    aggregate_decode_tok_s: f64,
    mean_per_request_decode_tok_s: f64,
    mean_ttft_ms: f64,
    itl_p50_ms: f64,
    itl_p95_ms: f64,
    command_buffers: u64,
    total_dispatches: u64,
    total_gpu_ms: f64,
    total_host_encode_ms: f64,
    total_host_submit_ms: f64,
    peak_tracked_allocated_bytes: u64,
    peak_driver_allocated_bytes: u64,
};

fn runConcurrencyBench(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    kernels: *const PhotonKernelLib,
    weights: *const MetalPhotonWeights,
    mode: gen.GenerationMode,
    exec_mode: sched.ExecutionMode,
    concurrency: usize,
    prompt_pool: []const u32,
    prompt_len: usize,
    output_len: usize,
) !ConcurrencyRow {
    var scheduler = try ConcurrentScheduler.init(allocator, device, kernels, weights, .{
        .max_concurrency = concurrency,
        .execution_mode = exec_mode,
    });
    defer scheduler.deinit();

    const max_ctx = prompt_len + output_len + 32;
    for (0..concurrency) |i| {
        const start = (i * 7) % (prompt_pool.len - prompt_len);
        _ = try scheduler.submit(.{
            .prompt = prompt_pool[start .. start + prompt_len],
            .max_new_tokens = output_len,
            .session_config = .{
                .mode = mode,
                .max_context_tokens = max_ctx,
                .sampling = .{ .mode = .greedy },
            },
        });
    }

    const m = try scheduler.runAll();
    return .{
        .mode = @tagName(mode),
        .execution_mode = @tagName(exec_mode),
        .concurrency = concurrency,
        .prompt_len = prompt_len,
        .output_len = output_len,
        .aggregate_prefill_tok_s = m.aggregate_prefill_tok_s,
        .aggregate_decode_tok_s = m.aggregate_decode_tok_s,
        .mean_per_request_decode_tok_s = m.mean_per_request_decode_tok_s,
        .mean_ttft_ms = nsToMs(m.mean_ttft_ns),
        .itl_p50_ms = nsToMs(m.p50_itl_ns),
        .itl_p95_ms = nsToMs(m.p95_itl_ns),
        .command_buffers = m.command_buffers_submitted,
        .total_dispatches = m.total_dispatches,
        .total_gpu_ms = nsToMs(m.total_gpu_ns),
        .total_host_encode_ms = nsToMs(m.total_host_encode_ns),
        .total_host_submit_ms = nsToMs(m.total_host_submit_to_complete_ns),
        .peak_tracked_allocated_bytes = m.peak_tracked_allocated_bytes,
        .peak_driver_allocated_bytes = m.peak_driver_allocated_bytes,
    };
}

const ReleaseBenchResult = struct {
    context_len: usize,
    tracked_before_bytes: u64,
    tracked_after_bytes: u64,
    released_total_tracked_bytes: u64,
    released_weight_allocated_bytes: u64,
    released_weight_tensor_bytes: u64,
    released_kv_allocated_bytes: u64,
    released_open_state_allocated_bytes: u64,
    driver_before_bytes: u64,
    driver_after_bytes: u64,
    driver_delta_bytes: i64,
    post_release_decode_tokens: usize,
    post_release_decode_tok_s: f64,
    post_release_lower_encoder_dispatches: u64,
};

fn runReleaseBench(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    kernels: *const PhotonKernelLib,
    cpu_weights: *const photon.PhotonWeights,
    prompt: []const u32,
    decode_tokens: usize,
) !ReleaseBenchResult {
    var weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, device, cpu_weights, .{});
    defer weights.deinit();

    var sess = try MetalSession.init(allocator, device, kernels, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = prompt.len + decode_tokens + 32,
        .retain_encoder_for_multiturn = true,
        .sampling = .{ .mode = .greedy },
    });
    defer sess.deinit();

    try sess.prefill(prompt);

    const tracked_before = device.accounting.totalAllocatedBytes();
    const driver_before = device.driverCurrentAllocatedBytes();
    const rep = sess.releaseLowerEncodersAndWeights(&weights);
    const tracked_after = device.accounting.totalAllocatedBytes();
    const driver_after = device.driverCurrentAllocatedBytes();

    const t0 = metal.profiler.hostTimeNs();
    for (0..decode_tokens) |_| {
        _ = try sess.stepToken();
    }
    const t1 = metal.profiler.hostTimeNs();
    const dt_ns = t1 -| t0;

    return .{
        .context_len = prompt.len,
        .tracked_before_bytes = tracked_before,
        .tracked_after_bytes = tracked_after,
        .released_total_tracked_bytes = tracked_before -| tracked_after,
        .released_weight_allocated_bytes = rep.weights.allocated_bytes_released,
        .released_weight_tensor_bytes = rep.weights.tensor_bytes_released,
        .released_kv_allocated_bytes = rep.session.kv_allocated_bytes_released,
        .released_open_state_allocated_bytes = rep.session.open_state_allocated_bytes_released,
        .driver_before_bytes = driver_before,
        .driver_after_bytes = driver_after,
        .driver_delta_bytes = @as(i64, @intCast(driver_after)) - @as(i64, @intCast(driver_before)),
        .post_release_decode_tokens = decode_tokens,
        .post_release_decode_tok_s = @as(f64, @floatFromInt(decode_tokens)) / (@as(f64, @floatFromInt(@max(dt_ns, 1))) * 1e-9),
        .post_release_lower_encoder_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
    };
}

const MoeScaleRow = struct {
    arm_name: []const u8,
    total_params: u64,
    active_per_coarse_step: u64,
    active_recgen_per_coarse_step: u64,
    amortized_active_per_token: f64,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    itl_p50_ms: f64,
    moe_router_prefill: u64,
    moe_router_decode: u64,
    moe_expert_decode: u64,
    lower_enc_decode_dispatches: u64,
    driver_before_release_mb: f64,
    driver_after_release_mb: f64,
    weight_alloc_after_release_mb: f64,
};

fn runMoeScaleArm(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    kernels: *const PhotonKernelLib,
    int8_kernels: *const metal.int8_kernels.Int8KernelLib,
    arm_name: []const u8,
    cfg: PhotonConfig,
    seed: u64,
    prompt_len: usize,
    output_len: usize,
) !MoeScaleRow {
    const pc = try photon.param_count.compute(&cfg);
    const prompt = try reference.generateTokens(allocator, cfg.vocab_size, prompt_len, PROMPT_SEED);
    defer allocator.free(prompt);

    var gpu_w = try MetalPhotonWeights.uploadSyntheticBenchWeights(allocator, device, cfg, seed, .{
        .precision = .i8_row_f16,
    });
    defer gpu_w.deinit();

    const max_ctx = prompt_len + output_len + 64;

    // Short warmup session to lock GPU P-state before measured run (no lower release on warmup)
    {
        var warm_sess = try MetalSession.initWithKvPrecision(allocator, device, kernels, int8_kernels, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .sampling = .{ .mode = .greedy },
        }, .i8);
        defer warm_sess.deinit();
        try warm_sess.prefill(prompt[0..@min(prompt.len, 128)]);
        for (0..32) |_| {
            _ = try warm_sess.stepToken();
        }
    }

    var sess = try MetalSession.initWithKvPrecision(allocator, device, kernels, int8_kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
    }, .i8);
    defer sess.deinit();

    const t0 = metal.profiler.hostTimeNs();
    try sess.prefill(prompt);
    const t_prefill_end = metal.profiler.hostTimeNs();

    const driver_before = device.driverCurrentAllocatedBytes();
    _ = sess.releaseLowerEncodersAndWeights(&gpu_w);
    const driver_after = device.driverCurrentAllocatedBytes();
    const weight_alloc_after = gpu_w.allocatedBytes();

    var itls = try allocator.alloc(u64, if (output_len > 1) output_len - 1 else 0);
    defer allocator.free(itls);

    const t_dec_start = metal.profiler.hostTimeNs();
    var prev_ns = t_dec_start;
    for (0..output_len) |i| {
        _ = try sess.stepToken();
        const now = metal.profiler.hostTimeNs();
        if (i > 0) itls[i - 1] = now -| prev_ns;
        prev_ns = now;
    }
    const t_dec_end = metal.profiler.hostTimeNs();

    const prefill_ms = nsToMs(t_prefill_end -| t0);
    const decode_ms = nsToMs(t_dec_end -| t_dec_start);
    const itl_p50_ms = nsToMs(try computePercentile(allocator, itls, 50, 100));

    return .{
        .arm_name = arm_name,
        .total_params = pc.total,
        .active_per_coarse_step = pc.active_per_coarse_step,
        .active_recgen_per_coarse_step = pc.active_recgen_per_coarse_step,
        .amortized_active_per_token = pc.amortized_active_per_token,
        .prefill_ms = prefill_ms,
        .prefill_tok_s = @as(f64, @floatFromInt(prompt_len)) / (prefill_ms * 1e-3),
        .decode_ms = decode_ms,
        .decode_tok_s = @as(f64, @floatFromInt(output_len)) / (decode_ms * 1e-3),
        .itl_p50_ms = itl_p50_ms,
        .moe_router_prefill = sess.counters.moe_router_prefill_dispatches,
        .moe_router_decode = sess.counters.moe_router_decode_dispatches,
        .moe_expert_decode = sess.counters.moe_expert_decode_dispatches,
        .lower_enc_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
        .driver_before_release_mb = @as(f64, @floatFromInt(driver_before)) / (1024.0 * 1024.0),
        .driver_after_release_mb = @as(f64, @floatFromInt(driver_after)) / (1024.0 * 1024.0),
        .weight_alloc_after_release_mb = @as(f64, @floatFromInt(weight_alloc_after)) / (1024.0 * 1024.0),
    };
}

fn runMoeScaleBenchmark(allocator: std.mem.Allocator) !void {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_kernels.deinit();

        const prompt_len: usize = 1024;
        const output_len: usize = 128; // 8 full C_1*C_2 = 16 macro-chunks

        std.debug.print("=== Refract Rung 8 Multi-Billion Asymmetric Coarse-MoE Amortization Benchmark ===\n", .{});
        std.debug.print("SYNTHETIC WEIGHTS (is_synthetic_fixture=true) — HARDWARE THROUGHPUT/MEMORY BENCHMARK ONLY\n", .{});
        std.debug.print("device={s} apple_family=Apple{d} metal4={any} working_set={d} MiB\n", .{
            device.info.name(),
            device.info.highest_apple_family,
            device.info.supports_metal4,
            device.info.recommended_max_working_set_size / (1024 * 1024),
        });
        std.debug.print("optimize={s} metal_std={s} quant=i8-nax16 kv_quant=i8 mode=recgen --release-lower-encoders prompt={d} gen={d}\n\n", .{
            @tagName(builtin.mode),
            build_options.metal_std,
            prompt_len,
            output_len,
        });

        const ArmSpec = struct { name: []const u8, cfg: PhotonConfig, seed: u64 };
        const arms = [_]ArmSpec{
            .{
                .name = "Dense-1.52B (matched-active)",
                .cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
                    .vocab_size = 32000,
                    .d_0_enc = 512,
                    .d_model = 2048,
                    .d_ff = 5120,
                    .n_heads = 16,
                    .n_kv_heads = 4,
                    .head_dim = 128,
                    .n_layers = 8,
                    .local_swa_window = 128,
                }),
                .seed = 8801,
            },
            .{
                .name = "CoarseMoE-4.59B (E32/K2/S1)",
                .cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
                    .vocab_size = 32000,
                    .d_0_enc = 512,
                    .d_model = 2048,
                    .d_ff = 5120,
                    .n_heads = 16,
                    .n_kv_heads = 4,
                    .head_dim = 128,
                    .n_layers = 8,
                    .local_swa_window = 128,
                    .moe_num_experts = 32,
                    .moe_top_k = 2,
                    .moe_num_shared_experts = 1,
                    .moe_intermediate_size = 2048,
                    .moe_norm_topk_prob = true,
                }),
                .seed = 8802,
            },
            .{
                .name = "CoarseMoE-7.82B (E64/K2/S1)",
                .cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
                    .vocab_size = 32000,
                    .d_0_enc = 512,
                    .d_model = 2048,
                    .d_ff = 5120,
                    .n_heads = 16,
                    .n_kv_heads = 4,
                    .head_dim = 128,
                    .n_layers = 8,
                    .local_swa_window = 128,
                    .moe_num_experts = 64,
                    .moe_top_k = 2,
                    .moe_num_shared_experts = 1,
                    .moe_intermediate_size = 2048,
                    .moe_norm_topk_prob = true,
                }),
                .seed = 8803,
            },
            .{
                .name = "Dense-4.54B (matched-total)",
                .cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
                    .vocab_size = 32000,
                    .d_0_enc = 512,
                    .d_model = 2048,
                    .d_ff = 5120,
                    .n_heads = 16,
                    .n_kv_heads = 4,
                    .head_dim = 128,
                    .n_layers = 26,
                    .local_swa_window = 128,
                }),
                .seed = 8804,
            },
        };

        for (arms) |arm| {
            const row = try runMoeScaleArm(allocator, &device, &kernels, &int8_kernels, arm.name, arm.cfg, arm.seed, prompt_len, output_len);
            std.debug.print(
                "  {s:30} | total={d:5.2}B active_rec={d:4.2}B amort/tok={d:4.2}B | prefill={d:7.1} tok/s ({d:6.1}ms) | decode={d:6.1} tok/s (p50={d:.2}ms) | moe_r={d}/{d} moe_e={d} lower={d} | driver={d:6.1}->{d:6.1} MB (wt={d:6.1} MB)\n",
                .{
                    row.arm_name,
                    @as(f64, @floatFromInt(row.total_params)) / 1e9,
                    @as(f64, @floatFromInt(row.active_recgen_per_coarse_step)) / 1e9,
                    row.amortized_active_per_token / 1e9,
                    row.prefill_tok_s,
                    row.prefill_ms,
                    row.decode_tok_s,
                    row.itl_p50_ms,
                    row.moe_router_prefill,
                    row.moe_router_decode,
                    row.moe_expert_decode,
                    row.lower_enc_decode_dispatches,
                    row.driver_before_release_mb,
                    row.driver_after_release_mb,
                    row.weight_alloc_after_release_mb,
                },
            );
        }
    }
    std.debug.print("\nMetal teardown accounting: live_buffer_count={d} peak_allocated={d} MiB\n", .{
        device.accounting.live_buffer_count,
        device.accounting.peak_allocated_bytes / (1024 * 1024),
    });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var json_out_path: ?[]const u8 = null;
    var quick = false;
    var moe_scale = false;

    var args_it = try init.minimal.args.iterateAllocator(allocator);
    defer args_it.deinit();
    _ = args_it.next(); // program name
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            json_out_path = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--quick")) {
            quick = true;
        } else if (std.mem.eql(u8, arg, "--moe-scale")) {
            moe_scale = true;
        }
    }

    if (moe_scale) {
        try runMoeScaleBenchmark(allocator);
        return;
    }

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const cfg = makeBenchmarkConfig();
    var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, WEIGHT_SEED);
    defer cpu_weights.deinit();
    var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
    defer gpu_weights.deinit();

    const max_prompt_len: usize = if (quick) 8192 else 32768;
    const prompt_pool = try reference.generateTokens(allocator, cfg.vocab_size, max_prompt_len + 256, PROMPT_SEED);
    defer allocator.free(prompt_pool);

    std.debug.print("=== Refract G6 Apple Silicon Metal PHOTON Benchmark (Synthetic Fixture) ===\n", .{});
    std.debug.print("device={s} apple_family=Apple{d} metal4={any} mtl4_queue={any} working_set={d} MiB\n", .{
        device.info.name(),
        device.info.highest_apple_family,
        device.info.supports_metal4,
        device.info.supports_mtl4_command_queue,
        device.info.recommended_max_working_set_size / (1024 * 1024),
    });
    std.debug.print("optimize={s} metal_std={s} zig={s} params={d} lower_wt_bytes={d} core_wt_bytes={d}\n\n", .{
        @tagName(builtin.mode),
        build_options.metal_std,
        builtin.zig_version_string,
        cpu_weights.totalParams(),
        gpu_weights.lowerEncoderAllocatedBytes(),
        gpu_weights.coreDecodeAllocatedBytes(),
    });

    // 1. Cold vs Warm check (prompt=128, output=128)
    // Measure true cold first-run latency before warming GPU P-state, then run one sustained warm-up pass.
    const cold_hier = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, .hier_gen, prompt_pool[0..128], 128, true);
    const cold_rec = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, .rec_gen, prompt_pool[0..128], 128, true);
    _ = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, .hier_gen, prompt_pool[0..2048], 64, false);
    const warm_hier = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, .hier_gen, prompt_pool[0..128], 128, false);
    const warm_rec = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, .rec_gen, prompt_pool[0..128], 128, false);

    std.debug.print("--- Cold vs Warm (prompt=128, out=128) ---\n", .{});
    for ([_]ContextSweepRow{ cold_hier, warm_hier, cold_rec, warm_rec }) |r| {
        std.debug.print("  {s:8} ({s:4}): prefill={d:.2}ms ({d:.0} tok/s) decode={d:.2}ms ({d:.1} tok/s) ttft={d:.2}ms itl_p50={d:.3}ms itl_p95={d:.3}ms gpu={d:.2}ms submit={d:.2}ms\n", .{
            r.mode,
            if (r.cold) "cold" else "warm",
            r.prefill_ms,
            r.prefill_tok_s,
            r.decode_ms,
            r.decode_tok_s,
            r.ttft_ms,
            r.itl_p50_ms,
            r.itl_p95_ms,
            r.decode_gpu_ms,
            r.decode_submit_ms,
        });
    }

    // 2. Long-context scaling sweep (128, 512, 2048, 8192, [32768])
    const ctx_lens_full = [_]usize{ 128, 512, 2048, 8192, 32768 };
    const ctx_lens_quick = [_]usize{ 128, 512, 2048, 8192 };
    const ctx_lens: []const usize = if (quick) &ctx_lens_quick else &ctx_lens_full;

    var ctx_rows: std.ArrayList(ContextSweepRow) = .empty;
    defer ctx_rows.deinit(allocator);

    std.debug.print("\n--- Long-Context Scaling Sweep (HierGen vs RecGen, out=128; plus out=512 at 128 & 2048) ---\n", .{});
    for (ctx_lens) |ctx| {
        for ([_]gen.GenerationMode{ .hier_gen, .rec_gen }) |mode| {
            const r = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, mode, prompt_pool[0..ctx], 128, false);
            try ctx_rows.append(allocator, r);
            std.debug.print("  ctx={d:5} out=128 {s:8}: prefill={d:7.2}ms ({d:7.0} tok/s) decode={d:6.1} tok/s itl_p50={d:.3}ms enc_kv_log={d:8} enc_kv_alloc={d:8} lower_alloc={d:8} dec_kv_alloc={d:6}\n", .{
                r.prompt_len,
                r.mode,
                r.prefill_ms,
                r.prefill_tok_s,
                r.decode_tok_s,
                r.itl_p50_ms,
                r.enc_kv_logical_bytes,
                r.enc_kv_allocated_bytes,
                r.lower_enc_kv_allocated_bytes,
                r.dec_kv_allocated_bytes,
            });
        }
    }
    if (!quick) {
        for ([_]usize{ 128, 2048 }) |ctx| {
            for ([_]gen.GenerationMode{ .hier_gen, .rec_gen }) |mode| {
                const r = try runSingleSessionBench(allocator, &device, &kernels, &gpu_weights, mode, prompt_pool[0..ctx], 512, false);
                try ctx_rows.append(allocator, r);
                std.debug.print("  ctx={d:5} out=512 {s:8}: prefill={d:7.2}ms ({d:7.0} tok/s) decode={d:6.1} tok/s itl_p50={d:.3}ms enc_kv_log={d:8} lower_alloc={d:8}\n", .{
                    r.prompt_len,
                    r.mode,
                    r.prefill_ms,
                    r.prefill_tok_s,
                    r.decode_tok_s,
                    r.itl_p50_ms,
                    r.enc_kv_logical_bytes,
                    r.lower_enc_kv_allocated_bytes,
                });
            }
        }
    }

    // 3. Concurrency sweep (1, 2, 4, 8): Serial Baseline vs Batched CB vs Concurrent Queues
    const concs = [_]usize{ 1, 2, 4, 8 };
    const conc_out: usize = if (quick) 64 else 128;
    var conc_rows: std.ArrayList(ConcurrencyRow) = .empty;
    defer conc_rows.deinit(allocator);

    std.debug.print("\n--- Concurrency Sweep (prompt=128, out={d}): Serial Baseline vs Batched CB vs Concurrent Queues ---\n", .{conc_out});
    for (concs) |c| {
        for ([_]gen.GenerationMode{ .hier_gen, .rec_gen }) |mode| {
            for ([_]sched.ExecutionMode{ .serial_per_session, .batched_command_buffer, .concurrent_queues }) |exec_mode| {
                const r = try runConcurrencyBench(allocator, &device, &kernels, &gpu_weights, mode, exec_mode, c, prompt_pool, 128, conc_out);
                try conc_rows.append(allocator, r);
                std.debug.print("  c={d} {s:8} {s:22}: agg_dec={d:7.1} tok/s per_req={d:6.1} tok/s ttft={d:6.2}ms itl_p50={d:.3}ms itl_p95={d:.3}ms cmds={d:4} gpu={d:6.2}ms submit={d:6.2}ms peak_tracked={d}\n", .{
                    r.concurrency,
                    r.mode,
                    r.execution_mode,
                    r.aggregate_decode_tok_s,
                    r.mean_per_request_decode_tok_s,
                    r.mean_ttft_ms,
                    r.itl_p50_ms,
                    r.itl_p95_ms,
                    r.command_buffers,
                    r.total_gpu_ms,
                    r.total_host_submit_ms,
                    r.peak_tracked_allocated_bytes,
                });
            }
        }
    }

    // 4. Observable RecGen lower-encoder GPU weight + KV release at ctx=8192
    const rel_res = try runReleaseBench(allocator, &device, &kernels, &cpu_weights, prompt_pool[0..8192], 128);
    std.debug.print("\n--- Observable RecGen Lower-Encoder Release (ctx=8192) ---\n", .{});
    std.debug.print("  tracked: {d} -> {d} (-{d} B: weights={d}, kv={d}, open={d})\n", .{
        rel_res.tracked_before_bytes,
        rel_res.tracked_after_bytes,
        rel_res.released_total_tracked_bytes,
        rel_res.released_weight_allocated_bytes,
        rel_res.released_kv_allocated_bytes,
        rel_res.released_open_state_allocated_bytes,
    });
    std.debug.print("  driver [MTLDevice currentAllocatedSize]: {d} -> {d} (delta={d} B) post_release_dec={d:.1} tok/s lower_dispatches={d}\n", .{
        rel_res.driver_before_bytes,
        rel_res.driver_after_bytes,
        rel_res.driver_delta_bytes,
        rel_res.post_release_decode_tok_s,
        rel_res.post_release_lower_encoder_dispatches,
    });

    // 5. Per-kernel serialized attribution profile (run last so low-duty-cycle 1-dispatch pauses
    //    do not downclock GPU P-state ahead of throughput sweeps).
    const kernel_profile = try profilePerKernelAttribution(allocator, &device, &kernels, &cfg);
    defer allocator.free(kernel_profile);
    std.debug.print("\n--- Per-Kernel Serialized Attribution (isolated 1-dispatch CBs; NOT batched throughput) ---\n", .{});
    for (kernel_profile) |kp| {
        std.debug.print("  {s:26} {s:24} gpu={d:6.2}us host_submit={d:6.2}us host_encode={d:5.2}us\n", .{
            kp.name,
            kp.shape,
            kp.mean_gpu_us,
            kp.mean_host_submit_us,
            kp.mean_host_encode_us,
        });
    }

    // Optional JSON output
    if (json_out_path) |path| {
        const JsonPayload = struct {
            benchmark_kind: []const u8,
            is_synthetic_fixture: bool,
            refract_version: []const u8,
            metal_std: []const u8,
            optimize_mode: []const u8,
            zig_version: []const u8,
            device_name: []const u8,
            highest_apple_family: u32,
            has_unified_memory: bool,
            recommended_max_working_set_bytes: u64,
            timestamp_frequency_hz: u64,
            supports_metal3: bool,
            supports_metal4: bool,
            supports_mtl4_command_queue: bool,
            supports_mtl4_tensor: bool,
            supports_bfloat16: bool,
            weight_seed: u64,
            prompt_seed: u64,
            fixture_name: []const u8,
            total_params: u64,
            lower_weight_allocated_bytes: u64,
            core_weight_allocated_bytes: u64,
            cold_warm: [4]ContextSweepRow,
            kernel_attribution: []const KernelProfileEntry,
            context_scaling: []const ContextSweepRow,
            concurrency_sweep: []const ConcurrencyRow,
            recgen_release: ReleaseBenchResult,
        };

        const payload = JsonPayload{
            .benchmark_kind = "g6_apple_silicon_metal_photon",
            .is_synthetic_fixture = true,
            .refract_version = build_options.refract_version,
            .metal_std = build_options.metal_std,
            .optimize_mode = @tagName(builtin.mode),
            .zig_version = builtin.zig_version_string,
            .device_name = device.info.name(),
            .highest_apple_family = device.info.highest_apple_family,
            .has_unified_memory = device.info.has_unified_memory,
            .recommended_max_working_set_bytes = device.info.recommended_max_working_set_size,
            .timestamp_frequency_hz = device.info.timestamp_frequency_hz,
            .supports_metal3 = device.info.supports_metal3,
            .supports_metal4 = device.info.supports_metal4,
            .supports_mtl4_command_queue = device.info.supports_mtl4_command_queue,
            .supports_mtl4_tensor = device.info.supports_mtl4_tensor,
            .supports_bfloat16 = device.info.supports_bfloat16,
            .weight_seed = WEIGHT_SEED,
            .prompt_seed = PROMPT_SEED,
            .fixture_name = "synthetic-L2-d256-C4x4-R2x2-V4096-N4",
            .total_params = cpu_weights.totalParams(),
            .lower_weight_allocated_bytes = gpu_weights.lowerEncoderAllocatedBytes(),
            .core_weight_allocated_bytes = gpu_weights.coreDecodeAllocatedBytes(),
            .cold_warm = .{ cold_hier, warm_hier, cold_rec, warm_rec },
            .kernel_attribution = kernel_profile,
            .context_scaling = ctx_rows.items,
            .concurrency_sweep = conc_rows.items,
            .recgen_release = rel_res,
        };

        const json_bytes = try std.json.Stringify.valueAlloc(allocator, payload, .{ .whitespace = .indent_2 });
        defer allocator.free(json_bytes);

        if (std.fs.path.dirname(path)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json_bytes });
        std.debug.print("\nWrote JSON results to {s} ({d} bytes).\n", .{ path, json_bytes.len });
    }
}
