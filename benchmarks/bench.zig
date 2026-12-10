const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const refract = @import("refract");
const vs_vanilla = @import("vs_vanilla.zig");
const vanilla_metal = @import("vanilla_metal.zig");
const longctx_eval = @import("longctx_eval.zig");
const perf_pass = @import("perf_pass.zig");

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

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var json_out_path: ?[]const u8 = null;
    var quick = false;
    var run_vs_vanilla = false;
    var run_longctx = false;
    var run_longctx_eval = false;
    var run_perf_pass = false;
    var run_perf_batch = false;
    var vanilla_parity_dir: ?[]const u8 = null;
    var perf_tag: []const u8 = "run";
    var perf_skip_vlm = false;
    var perf_skip_kernels = false;
    var perf_precision: metal.photon_weights.WeightPrecision = .i8_row_f16;
    var vs_scale: []const u8 = "all";
    var vs_parity_only = false;
    var vs_skip_quality = false;
    var longctx_max_ctx: usize = 65472;
    var longctx_skip_concurrency = false;
    var eval_photon_ckpt: ?[]const u8 = null;
    var eval_label: ?[]const u8 = null;
    var eval_skip_vanilla = false;
    var eval_skip_photon = false;
    var eval_skip_niah = false;
    var eval_skip_multi = false;
    var eval_skip_ppl = false;
    var eval_include_16k = false;
    var eval_trials_per_cell: usize = 4;
    var eval_multi_trials: usize = 16;
    var merge_json_inputs: std.ArrayList([]const u8) = .empty;
    defer merge_json_inputs.deinit(allocator);

    var args_it = try init.minimal.args.iterateAllocator(allocator);
    defer args_it.deinit();
    _ = args_it.next(); // program name
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            json_out_path = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--merge-json")) {
            const p = args_it.next() orelse return error.InvalidArgument;
            try merge_json_inputs.append(allocator, p);
        } else if (std.mem.eql(u8, arg, "--quick")) {
            quick = true;
        } else if (std.mem.eql(u8, arg, "--vs-vanilla")) {
            run_vs_vanilla = true;
        } else if (std.mem.eql(u8, arg, "--longctx")) {
            run_longctx = true;
        } else if (std.mem.eql(u8, arg, "--longctx-eval")) {
            run_longctx_eval = true;
        } else if (std.mem.eql(u8, arg, "--perf-pass")) {
            run_perf_pass = true;
        } else if (std.mem.eql(u8, arg, "--perf-batch")) {
            run_perf_batch = true;
        } else if (std.mem.eql(u8, arg, "--vanilla-parity")) {
            vanilla_parity_dir = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--tag")) {
            perf_tag = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--skip-vlm")) {
            perf_skip_vlm = true;
        } else if (std.mem.eql(u8, arg, "--skip-kernels")) {
            perf_skip_kernels = true;
        } else if (std.mem.eql(u8, arg, "--quant")) {
            const q_str = args_it.next() orelse return error.InvalidArgument;
            if (std.mem.eql(u8, q_str, "f32")) {
                perf_precision = .f32;
            } else if (std.mem.eql(u8, q_str, "i8")) {
                perf_precision = .i8_row;
            } else if (std.mem.eql(u8, q_str, "i8-nax16")) {
                perf_precision = .i8_row_f16;
            } else {
                return error.InvalidArgument;
            }
        } else if (std.mem.eql(u8, arg, "--photon-ckpt")) {
            eval_photon_ckpt = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--label")) {
            eval_label = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--skip-vanilla")) {
            eval_skip_vanilla = true;
        } else if (std.mem.eql(u8, arg, "--skip-photon")) {
            eval_skip_photon = true;
        } else if (std.mem.eql(u8, arg, "--skip-niah")) {
            eval_skip_niah = true;
        } else if (std.mem.eql(u8, arg, "--skip-multi")) {
            eval_skip_multi = true;
        } else if (std.mem.eql(u8, arg, "--skip-ppl")) {
            eval_skip_ppl = true;
        } else if (std.mem.eql(u8, arg, "--include-16k")) {
            eval_include_16k = true;
        } else if (std.mem.eql(u8, arg, "--trials-per-cell")) {
            const raw = args_it.next() orelse return error.InvalidArgument;
            eval_trials_per_cell = try std.fmt.parseInt(usize, raw, 10);
        } else if (std.mem.eql(u8, arg, "--multi-trials")) {
            const raw = args_it.next() orelse return error.InvalidArgument;
            eval_multi_trials = try std.fmt.parseInt(usize, raw, 10);
        } else if (std.mem.eql(u8, arg, "--scale")) {
            vs_scale = args_it.next() orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--parity-only")) {
            vs_parity_only = true;
        } else if (std.mem.eql(u8, arg, "--skip-quality")) {
            vs_skip_quality = true;
        } else if (std.mem.eql(u8, arg, "--max-ctx")) {
            const raw = args_it.next() orelse return error.InvalidArgument;
            longctx_max_ctx = try std.fmt.parseInt(usize, raw, 10);
        } else if (std.mem.eql(u8, arg, "--skip-concurrency")) {
            longctx_skip_concurrency = true;
        }
    }

    if (vanilla_parity_dir) |hf_dir| {
        var device = try metal.Device.initDefault();
        defer device.deinit();
        var kernels = try PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const tok_path = try std.fs.path.join(allocator, &.{ hf_dir, "tokenizer.json" });
        defer allocator.free(tok_path);
        var tok = try refract.model.Tokenizer.bpeFromFile(allocator, std.Io.Dir.cwd(), io, tok_path);
        defer tok.deinit();
        const prompt_ids = try tok.encode(allocator, "The history of science is");
        defer allocator.free(prompt_ids);

        const res = try vanilla_metal.verifyCpuVsMetalParity(
            allocator,
            io,
            &device,
            &kernels,
            hf_dir,
            hf_dir,
            prompt_ids,
            16,
            1e-4,
        );
        std.debug.print(
            "vanilla_metal parity ({s}): prompt_toks={d} decode_steps={d} prefill_max_abs={e:.3} decode_max_abs={e:.3} overall={e:.3} matched={d}/{d} live_buffers_leaked={d} status={s}\n",
            .{
                res.model_name,
                res.prompt_tokens,
                res.decode_tokens,
                res.prefill_max_abs_diff,
                res.decode_max_abs_diff,
                res.overall_max_abs_diff,
                res.tokens_matched,
                res.decode_tokens,
                res.live_buffers_after_teardown,
                if (res.passed) "PASS" else "FAIL",
            },
        );
        if (!res.passed) return error.ParityMismatch;
        return;
    }

    if (run_perf_pass) {
        return perf_pass.run(allocator, io, .{
            .json_out_path = json_out_path,
            .scale_filter = vs_scale,
            .tag = perf_tag,
            .precision = perf_precision,
            .skip_vlm = perf_skip_vlm,
            .skip_kernels = perf_skip_kernels,
        });
    }

    if (run_perf_batch) {
        return perf_pass.runBatch(allocator, io, .{
            .json_out_path = json_out_path,
            .scale_filter = vs_scale,
            .tag = perf_tag,
            .precision = perf_precision,
            .skip_kernels = perf_skip_kernels,
            .skip_vanilla = eval_skip_vanilla,
        });
    }

    if (run_longctx_eval) {
        if (merge_json_inputs.items.len > 0) {
            const out_p = json_out_path orelse return error.InvalidArgument;
            return longctx_eval.mergeJsonReports(allocator, io, out_p, merge_json_inputs.items);
        }
        return longctx_eval.run(allocator, io, .{
            .json_out_path = json_out_path,
            .scale_filter = vs_scale,
            .photon_ckpt_override = eval_photon_ckpt,
            .label_override = eval_label,
            .skip_vanilla = eval_skip_vanilla,
            .skip_photon = eval_skip_photon,
            .skip_niah = eval_skip_niah,
            .skip_multi = eval_skip_multi,
            .skip_ppl = eval_skip_ppl,
            .include_16k = eval_include_16k,
            .trials_per_cell = eval_trials_per_cell,
            .multi_trials = eval_multi_trials,
        });
    }

    if (run_longctx) {
        return vs_vanilla.runLongCtx(allocator, io, .{
            .json_out_path = json_out_path,
            .scale_filter = vs_scale,
            .parity_only = vs_parity_only,
            .max_ctx = longctx_max_ctx,
            .skip_concurrency = longctx_skip_concurrency,
        });
    }

    if (run_vs_vanilla) {
        return vs_vanilla.run(allocator, io, .{
            .json_out_path = json_out_path,
            .scale_filter = vs_scale,
            .parity_only = vs_parity_only,
            .skip_quality = vs_skip_quality,
        });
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
