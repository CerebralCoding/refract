const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const metal = refract.metal;
const photon = refract.photon;
const vision = refract.vision;
const conversion = refract.conversion;

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const BufferSlice = metal.BufferSlice;
const WeightPrecision = metal.photon_weights.WeightPrecision;

const M5_MAX_PEAK_BW_GB_S: f64 = 614.0;
const MAX_SEQ: usize = 8192;
const GEN_TOKENS: usize = 64;
const VAL_CORPUS_DIR = "zig-out/hf-cache/wikitext2";
const PROMPT_LENGTHS = [_]usize{ 64, 2048, 7936 };

const ScaleSpec = struct {
    id: []const u8,
    label: []const u8,
    model_name: []const u8,
    ckpt_path: []const u8,
};

const ALL_SCALES = [_]ScaleSpec{
    .{
        .id = "135m",
        .label = "135M",
        .model_name = "SmolPHOTON-135M",
        .ckpt_path = "zig-out/models/smolphoton-135m.rfrt",
    },
    .{
        .id = "360m",
        .label = "360M",
        .model_name = "SmolPHOTON-360M",
        .ckpt_path = "zig-out/models/smolphoton-360m.rfrt",
    },
    .{
        .id = "1.7b",
        .label = "1.7B",
        .model_name = "SmolPHOTON-1.7B",
        .ckpt_path = "zig-out/models/smolphoton-1.7b.rfrt",
    },
};

pub const Options = struct {
    json_out_path: ?[]const u8 = null,
    scale_filter: []const u8 = "all",
    tag: []const u8 = "run",
    precision: WeightPrecision = .i8_row_f16,
    skip_vlm: bool = false,
    skip_kernels: bool = false,
};

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-6;
}

fn nsToUs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-3;
}

fn bytesToMb(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0);
}

fn scaleSelected(filter: []const u8, id: []const u8) bool {
    if (std.mem.eql(u8, filter, "all")) return true;
    return std.ascii.eqlIgnoreCase(filter, id);
}

/// Computes exact amortized active weight bytes read per decode token (K=0) in `RecGen` mode.
fn amortizedWeightBytesPerTok(cfg: *const photon.PhotonConfig, precision: WeightPrecision) f64 {
    const d: f64 = @floatFromInt(cfg.d_model);
    const q_dim: f64 = @floatFromInt(cfg.n_heads * cfg.head_dim);
    const kv_dim: f64 = @floatFromInt(cfg.n_kv_heads * cfg.head_dim);
    const ff: f64 = @floatFromInt(cfg.d_ff);
    const n_layers: f64 = @floatFromInt(cfg.n_layers);
    const v: f64 = @floatFromInt(cfg.vocab_size);
    const c1: f64 = @floatFromInt(cfg.chunk_sizes[0]);
    const c2: f64 = if (cfg.num_levels >= 2) @floatFromInt(cfg.chunk_sizes[1]) else 1.0;
    const r1: f64 = @floatFromInt(cfg.prefix_lens[0]);
    const r2: f64 = if (cfg.num_levels >= 2) @floatFromInt(cfg.prefix_lens[1]) else 1.0;
    const meta: f64 = c1 * c2;

    const bytes_per_weight: f64 = switch (precision) {
        .f32 => 4.0,
        .i8_row, .i8_row_f16 => 1.0,
    };

    const layer_params = (q_dim * d) + 2.0 * (kv_dim * d) + (d * q_dim) + 3.0 * (ff * d);
    const stack_bytes = n_layers * layer_params * bytes_per_weight;
    const lm_head_bytes = v * d * bytes_per_weight;
    const conv1_bytes = (r1 * d) * d * bytes_per_weight;
    const conv2_bytes = (r2 * d) * d * bytes_per_weight;
    const chunker2_bytes = (c2 * d) * d * bytes_per_weight;

    // Every token: dec[1] (1 step) + lm_head
    // Every C_1 tokens: conv[1] + dec[1] prefix (R_1 rows read weights once via small_m)
    // (C_2 - 1)/meta tokens: dec[2] (1 step)
    // 1/meta tokens: chunker[2] + enc[2] (1 step) + conv[2] + dec[2] prefix (R_2 rows)
    const per_tok_base = stack_bytes + lm_head_bytes;
    const per_c1 = (conv1_bytes + stack_bytes) / c1;
    const per_dec2_step = if (cfg.num_levels >= 2) ((c2 - 1.0) * stack_bytes) / meta else 0.0;
    const per_meta = if (cfg.num_levels >= 2)
        (chunker2_bytes + stack_bytes + conv2_bytes + stack_bytes) / meta
    else
        0.0;

    return per_tok_base + per_c1 + per_dec2_step + per_meta;
}

pub const KernelBwRow = struct {
    name: []const u8,
    shape: []const u8,
    bytes_transferred: u64,
    burst_dispatches: usize,
    mean_gpu_us: f64,
    achieved_gb_s: f64,
    pct_m5_max_peak: f64,
};

pub const ModelProfileRow = struct {
    tag: []const u8,
    scale: []const u8,
    model_name: []const u8,
    quant: []const u8,
    kv_quant: []const u8,
    sparse_recall_k: u32,
    prompt_len: usize,
    output_len: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    prefill_gpu_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    decode_gpu_ms: f64,
    decode_host_encode_ms: f64,
    decode_host_submit_ms: f64,
    decode_sync_wait_ms: f64,
    decode_cpu_sample_ms: f64,
    decode_cbs: u64,
    decode_dispatches: u64,
    recall_materializations: u64,
    recall_blocks_materialized: u64,
    recall_blocks_reused: u64,
    recall_refreshes_skipped: u64,
    lower_encoder_decode_dispatches: u64,
    amortized_weight_mb_per_tok: f64,
    wall_bw_gb_s: f64,
    gpu_bw_gb_s: f64,
    pct_m5_max_peak_wall: f64,
    pct_m5_max_peak_gpu: f64,
    driver_allocated_mb: f64,
    live_buffers_after: usize,
};

pub const VlmProfileRow = struct {
    tag: []const u8,
    model_name: []const u8,
    quant: []const u8,
    sparse_recall_k: u32,
    output_len: usize,
    vision_gpu_ms: f64,
    prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    decode_gpu_ms: f64,
    decode_cbs: u64,
    vision_decode_dispatches: u64,
    lower_encoder_decode_dispatches: u64,
    driver_before_release_mb: f64,
    driver_after_release_mb: f64,
    live_buffers_after: usize,
};

fn benchmarkIsolatedKernels(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
) ![]KernelBwRow {
    var rows: std.ArrayList(KernelBwRow) = .empty;
    errdefer rows.deinit(allocator);

    const max_n: usize = 49152;
    const max_k: usize = 8192;

    var buf_x = try device.allocPrivate(max_k * @sizeOf(f32));
    defer buf_x.deinit();
    var buf_w_i8 = try device.allocPrivate(max_n * 2048);
    defer buf_w_i8.deinit();
    var buf_scales = try device.allocPrivate(max_n * @sizeOf(f32));
    defer buf_scales.deinit();
    var buf_out = try device.allocPrivate(max_n * @sizeOf(f32));
    defer buf_out.deinit();
    var buf_aux = try device.allocPrivate(max_k * @sizeOf(f32));
    defer buf_aux.deinit();

    const MatvecCase = struct {
        name: []const u8,
        shape: []const u8,
        n: usize,
        k: usize,
        burst: usize,
    };
    const cases = [_]MatvecCase{
        .{ .name = "matvec_i8_per_row_f32", .shape = "[1,576]x[1536,576] (135M FFN)", .n = 1536, .k = 576, .burst = 32 },
        .{ .name = "matvec_i8_per_row_f32", .shape = "[1,960]x[2560,960] (360M FFN)", .n = 2560, .k = 960, .burst = 32 },
        .{ .name = "matvec_i8_per_row_f32", .shape = "[1,2048]x[2048,2048] (1.7B Attn)", .n = 2048, .k = 2048, .burst = 32 },
        .{ .name = "matvec_i8_per_row_f32", .shape = "[1,2048]x[8192,2048] (1.7B FFN)", .n = 8192, .k = 2048, .burst = 16 },
        .{ .name = "matvec_i8_per_row_f32", .shape = "[1,8192]x[2048,8192] (1.7B Down)", .n = 2048, .k = 8192, .burst = 16 },
        .{ .name = "matvec_i8_per_row_f32", .shape = "[1,2048]x[49152,2048] (1.7B LMHead)", .n = 49152, .k = 2048, .burst = 8 },
    };

    const reps: usize = 8;
    for (cases) |c| {
        const bytes: u64 = @intCast(c.n * c.k + c.n * @sizeOf(f32) + c.k * @sizeOf(f32) + c.n * @sizeOf(f32));
        var gpu_sum: u64 = 0;
        for (0..reps + 2) |it| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..c.burst) |_| {
                try int8.encodeMatvecPerRow(
                    &enc,
                    BufferSlice.whole(&buf_x),
                    BufferSlice.whole(&buf_w_i8),
                    BufferSlice.whole(&buf_scales),
                    null,
                    BufferSlice.whole(&buf_out),
                    1,
                    c.n,
                    c.k,
                );
            }
            enc.end();
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, null, c.name);
            if (it >= 2) gpu_sum += sample.gpu_duration_ns;
        }
        const mean_gpu_ns = @as(f64, @floatFromInt(gpu_sum)) / @as(f64, @floatFromInt(reps * c.burst));
        const gb_s = (@as(f64, @floatFromInt(bytes)) / mean_gpu_ns);
        try rows.append(allocator, .{
            .name = c.name,
            .shape = c.shape,
            .bytes_transferred = bytes,
            .burst_dispatches = c.burst,
            .mean_gpu_us = mean_gpu_ns * 1e-3,
            .achieved_gb_s = gb_s,
            .pct_m5_max_peak = (gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
        });
    }

    // Fused INT8 kernels on 1.7B dims (D=2048, d_ff=8192)
    {
        const bytes_qkv: u64 = 3 * 2048 * 2048 + 3 * 2048 * 4 + 2048 * 4 + 3 * 2048 * 4;
        var gpu_sum: u64 = 0;
        const burst: usize = 16;
        for (0..reps + 2) |it| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..burst) |_| {
                try int8.encodeMatvecQkv(
                    &enc,
                    BufferSlice.whole(&buf_x),
                    BufferSlice.whole(&buf_w_i8),
                    BufferSlice.whole(&buf_scales),
                    BufferSlice.at(&buf_w_i8, 2048 * 2048),
                    BufferSlice.whole(&buf_scales),
                    BufferSlice.at(&buf_w_i8, 2 * 2048 * 2048),
                    BufferSlice.whole(&buf_scales),
                    BufferSlice.whole(&buf_out),
                    BufferSlice.at(&buf_out, 2048 * 4),
                    BufferSlice.at(&buf_out, 2 * 2048 * 4),
                    1,
                    2048,
                    2048,
                    2048,
                );
            }
            enc.end();
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, null, "matvec_i8_qkv_f32");
            if (it >= 2) gpu_sum += sample.gpu_duration_ns;
        }
        const mean_gpu_ns = @as(f64, @floatFromInt(gpu_sum)) / @as(f64, @floatFromInt(reps * burst));
        const gb_s = @as(f64, @floatFromInt(bytes_qkv)) / mean_gpu_ns;
        try rows.append(allocator, .{
            .name = "matvec_i8_qkv_f32",
            .shape = "[1,2048]->3x2048 (1.7B QKV)",
            .bytes_transferred = bytes_qkv,
            .burst_dispatches = burst,
            .mean_gpu_us = mean_gpu_ns * 1e-3,
            .achieved_gb_s = gb_s,
            .pct_m5_max_peak = (gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
        });
    }
    {
        const bytes_swiglu: u64 = 2 * 8192 * 2048 + 2 * 8192 * 4 + 2048 * 4 + 8192 * 4;
        var gpu_sum: u64 = 0;
        const burst: usize = 16;
        for (0..reps + 2) |it| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..burst) |_| {
                try int8.encodeMatvecSwiGlu(
                    &enc,
                    BufferSlice.whole(&buf_x),
                    BufferSlice.whole(&buf_w_i8),
                    BufferSlice.whole(&buf_scales),
                    BufferSlice.at(&buf_w_i8, 8192 * 2048),
                    BufferSlice.whole(&buf_scales),
                    BufferSlice.whole(&buf_out),
                    1,
                    8192,
                    2048,
                );
            }
            enc.end();
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, null, "matvec_i8_swiglu_f32");
            if (it >= 2) gpu_sum += sample.gpu_duration_ns;
        }
        const mean_gpu_ns = @as(f64, @floatFromInt(gpu_sum)) / @as(f64, @floatFromInt(reps * burst));
        const gb_s = @as(f64, @floatFromInt(bytes_swiglu)) / mean_gpu_ns;
        try rows.append(allocator, .{
            .name = "matvec_i8_swiglu_f32",
            .shape = "[1,2048]->8192 (1.7B Gate+Up)",
            .bytes_transferred = bytes_swiglu,
            .burst_dispatches = burst,
            .mean_gpu_us = mean_gpu_ns * 1e-3,
            .achieved_gb_s = gb_s,
            .pct_m5_max_peak = (gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
        });
    }
    {
        const bytes_down_res: u64 = 2048 * 8192 + 2048 * 4 + 8192 * 4 + 2 * 2048 * 4;
        var gpu_sum: u64 = 0;
        const burst: usize = 16;
        for (0..reps + 2) |it| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..burst) |_| {
                try int8.encodeMatvecPerRowAddResidual(
                    &enc,
                    BufferSlice.whole(&buf_x),
                    BufferSlice.whole(&buf_w_i8),
                    BufferSlice.whole(&buf_scales),
                    null,
                    BufferSlice.whole(&buf_aux),
                    BufferSlice.whole(&buf_out),
                    1,
                    2048,
                    8192,
                );
            }
            enc.end();
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, null, "matvec_i8_add_residual");
            if (it >= 2) gpu_sum += sample.gpu_duration_ns;
        }
        const mean_gpu_ns = @as(f64, @floatFromInt(gpu_sum)) / @as(f64, @floatFromInt(reps * burst));
        const gb_s = @as(f64, @floatFromInt(bytes_down_res)) / mean_gpu_ns;
        try rows.append(allocator, .{
            .name = "matvec_i8_add_residual",
            .shape = "[1,8192]->2048 (1.7B Down+Res)",
            .bytes_transferred = bytes_down_res,
            .burst_dispatches = burst,
            .mean_gpu_us = mean_gpu_ns * 1e-3,
            .achieved_gb_s = gb_s,
            .pct_m5_max_peak = (gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
        });
    }

    // Elementwise / RMSNorm bursts on 1.7B dims (D=2048, d_ff=8192)
    const ElemCase = enum { rmsnorm_2048, residual_2048, silu_mul_8192 };
    for ([_]struct { name: []const u8, shape: []const u8, kind: ElemCase, bytes: u64, burst: usize }{
        .{ .name = "rmsnorm_f32", .shape = "[1,2048]", .kind = .rmsnorm_2048, .bytes = 3 * 2048 * 4, .burst = 64 },
        .{ .name = "residual_add_f32", .shape = "[2048]", .kind = .residual_2048, .bytes = 3 * 2048 * 4, .burst = 64 },
        .{ .name = "silu_mul_f32", .shape = "[8192]", .kind = .silu_mul_8192, .bytes = 3 * 8192 * 4, .burst = 64 },
    }) |ec| {
        var gpu_sum: u64 = 0;
        for (0..reps + 2) |it| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            for (0..ec.burst) |_| {
                switch (ec.kind) {
                    .rmsnorm_2048 => try kernels.encodeRmsNorm(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_aux), BufferSlice.whole(&buf_out), 1, 2048, 1e-5),
                    .residual_2048 => try kernels.encodeResidualAdd(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_aux), BufferSlice.whole(&buf_out), 2048),
                    .silu_mul_8192 => try kernels.encodeSiluMul(&enc, BufferSlice.whole(&buf_x), BufferSlice.whole(&buf_aux), BufferSlice.whole(&buf_out), 8192),
                }
            }
            enc.end();
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, null, ec.name);
            if (it >= 2) gpu_sum += sample.gpu_duration_ns;
        }
        const mean_gpu_ns = @as(f64, @floatFromInt(gpu_sum)) / @as(f64, @floatFromInt(reps * ec.burst));
        const gb_s = @as(f64, @floatFromInt(ec.bytes)) / mean_gpu_ns;
        try rows.append(allocator, .{
            .name = ec.name,
            .shape = ec.shape,
            .bytes_transferred = ec.bytes,
            .burst_dispatches = ec.burst,
            .mean_gpu_us = mean_gpu_ns * 1e-3,
            .achieved_gb_s = gb_s,
            .pct_m5_max_peak = (gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
        });
    }

    return rows.toOwnedSlice(allocator);
}

fn runModelProfileRow(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    reader: *const model.CheckpointReader,
    spec: ScaleSpec,
    tag: []const u8,
    precision: WeightPrecision,
    sparse_k: u32,
    prompt: []const u32,
) !ModelProfileRow {
    const live_before = device.accounting.live_buffer_count;
    var row: ModelProfileRow = undefined;

    {
        var weights = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, reader, .{
            .precision = precision,
        });
        defer weights.deinit();

        var sess = try MetalSession.initWithKvPrecision(
            allocator,
            device,
            kernels,
            int8,
            &weights,
            .{
                .mode = .rec_gen,
                .max_context_tokens = MAX_SEQ,
                .ignore_eos = true,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = sparse_k,
                .sampling = .{ .mode = .greedy },
            },
            .i8,
        );
        defer sess.deinit();

        const t0 = metal.profiler.hostTimeNs();
        try sess.prefill(prompt);
        const t_prefill_end = metal.profiler.hostTimeNs();

        const prefill_gpu_ns = sess.gpu_stats.total_gpu_ns;
        const prefill_encode_ns = sess.gpu_stats.total_host_encode_ns;
        const prefill_submit_ns = sess.gpu_stats.total_host_submit_to_complete_ns;
        const prefill_dispatches = sess.gpu_stats.total_dispatches;

        _ = sess.releaseLowerEncodersAndWeights(&weights);

        const t_dec_start = metal.profiler.hostTimeNs();
        var gen_res = try sess.generate(allocator, .{ .max_new_tokens = GEN_TOKENS });
        defer gen_res.deinit();
        const t_dec_end = metal.profiler.hostTimeNs();

        const prefill_ns = t_prefill_end -| t0;
        const decode_ns = t_dec_end -| t_dec_start;
        const decode_gpu_ns = sess.gpu_stats.total_gpu_ns -| prefill_gpu_ns;
        const decode_encode_ns = sess.gpu_stats.total_host_encode_ns -| prefill_encode_ns;
        const decode_submit_ns = sess.gpu_stats.total_host_submit_to_complete_ns -| prefill_submit_ns;
        const decode_sync_wait_ns = decode_submit_ns -| decode_gpu_ns;
        const decode_cpu_sample_ns = decode_ns -| (decode_encode_ns + decode_submit_ns);

        const decode_s = @as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9;
        const decode_gpu_s = @as(f64, @floatFromInt(@max(decode_gpu_ns, 1))) * 1e-9;
        const decode_tok_s = @as(f64, @floatFromInt(gen_res.tokens.len)) / decode_s;

        const amort_bytes = amortizedWeightBytesPerTok(&weights.config, precision);
        const total_weight_bytes = amort_bytes * @as(f64, @floatFromInt(gen_res.tokens.len));
        const wall_bw_gb_s = (total_weight_bytes / decode_s) * 1e-9;
        const gpu_bw_gb_s = (total_weight_bytes / decode_gpu_s) * 1e-9;

        const driver_bytes = device.driverCurrentAllocatedBytes();

        row = .{
            .tag = tag,
            .scale = spec.label,
            .model_name = spec.model_name,
            .quant = precision.name(),
            .kv_quant = "i8",
            .sparse_recall_k = sparse_k,
            .prompt_len = prompt.len,
            .output_len = gen_res.tokens.len,
            .prefill_ms = nsToMs(prefill_ns),
            .prefill_tok_s = @as(f64, @floatFromInt(prompt.len)) / (@as(f64, @floatFromInt(@max(prefill_ns, 1))) * 1e-9),
            .prefill_gpu_ms = nsToMs(prefill_gpu_ns),
            .decode_ms = nsToMs(decode_ns),
            .decode_tok_s = decode_tok_s,
            .decode_gpu_ms = nsToMs(decode_gpu_ns),
            .decode_host_encode_ms = nsToMs(decode_encode_ns),
            .decode_host_submit_ms = nsToMs(decode_submit_ns),
            .decode_sync_wait_ms = nsToMs(decode_sync_wait_ns),
            .decode_cpu_sample_ms = nsToMs(decode_cpu_sample_ns),
            .decode_cbs = sess.gpu_stats.decode_command_buffers,
            .decode_dispatches = sess.gpu_stats.total_dispatches -| prefill_dispatches,
            .recall_materializations = sess.counters.recall_materializations,
            .recall_blocks_materialized = sess.gpu_stats.recall_blocks_materialized,
            .recall_blocks_reused = sess.gpu_stats.recall_blocks_reused,
            .recall_refreshes_skipped = sess.gpu_stats.recall_refreshes_skipped,
            .lower_encoder_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
            .amortized_weight_mb_per_tok = amort_bytes / (1024.0 * 1024.0),
            .wall_bw_gb_s = wall_bw_gb_s,
            .gpu_bw_gb_s = gpu_bw_gb_s,
            .pct_m5_max_peak_wall = (wall_bw_gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
            .pct_m5_max_peak_gpu = (gpu_bw_gb_s / M5_MAX_PEAK_BW_GB_S) * 100.0,
            .driver_allocated_mb = bytesToMb(driver_bytes),
            .live_buffers_after = 0,
        };
    }

    row.live_buffers_after = device.accounting.live_buffer_count -| live_before;
    if (device.accounting.live_buffer_count != live_before) return error.BufferLeakDetected;
    return row;
}

fn runVlmProfileRow(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    reader: *const model.CheckpointReader,
    tag: []const u8,
    precision: WeightPrecision,
    sparse_k: u32,
) !VlmProfileRow {
    const live_before = device.accounting.live_buffer_count;
    var row: VlmProfileRow = undefined;

    var img_tensor = try core.HostTensor.allocZeroed(allocator, .f32, &.{ 1, 3, 512, 512 });
    defer img_tensor.deinit();
    const img_vals = try img_tensor.asSliceMut(f32);
    for (img_vals, 0..) |*v, idx| {
        v.* = @as(f32, @floatFromInt(idx % 251)) * (1.0 / 251.0) - 0.5;
    }

    const prefix_toks = [_]u32{ 1, 504, 2497, 281, 3280, 314, 1116, 42 };
    const suffix_toks = [_]u32{ 198, 2512, 260, 2246, 30, 198, 198, 504 };
    const segments = [_]vision.PromptSegment{
        .{ .text = &prefix_toks },
        .{ .image = .{ .tiles_nchw = &img_tensor } },
        .{ .text = &suffix_toks },
    };

    {
        var weights = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, reader, .{
            .precision = precision,
        });
        defer weights.deinit();

        var sess = try MetalSession.initWithKvPrecision(
            allocator,
            device,
            kernels,
            int8,
            &weights,
            .{
                .mode = .rec_gen,
                .max_context_tokens = 2048,
                .ignore_eos = true,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = sparse_k,
                .sampling = .{ .mode = .greedy },
            },
            .i8,
        );
        defer sess.deinit();

        const t0 = metal.profiler.hostTimeNs();
        const prep = try sess.prefillMultimodal(&segments, .{ .pad_token_id = 0 });
        const t_prefill_end = metal.profiler.hostTimeNs();
        const prefill_gpu_ns = sess.gpu_stats.total_gpu_ns;

        const driver_before = device.driverCurrentAllocatedBytes();
        _ = sess.releaseVisionAndLowerEncoders(&weights);
        const driver_after = device.driverCurrentAllocatedBytes();

        const t_dec_start = metal.profiler.hostTimeNs();
        var gen_res = try sess.generate(allocator, .{ .max_new_tokens = GEN_TOKENS });
        defer gen_res.deinit();
        const t_dec_end = metal.profiler.hostTimeNs();

        const decode_ns = t_dec_end -| t_dec_start;
        const decode_gpu_ns = sess.gpu_stats.total_gpu_ns -| prefill_gpu_ns;

        row = .{
            .tag = tag,
            .model_name = "SmolVLM-PHOTON-500M",
            .quant = precision.name(),
            .sparse_recall_k = sparse_k,
            .output_len = gen_res.tokens.len,
            .vision_gpu_ms = nsToMs(prep.vision_encode_gpu_ns),
            .prefill_ms = nsToMs(t_prefill_end -| t0),
            .decode_ms = nsToMs(decode_ns),
            .decode_tok_s = @as(f64, @floatFromInt(gen_res.tokens.len)) / (@as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9),
            .decode_gpu_ms = nsToMs(decode_gpu_ns),
            .decode_cbs = sess.gpu_stats.decode_command_buffers,
            .vision_decode_dispatches = sess.gpu_stats.vision_decode_dispatches,
            .lower_encoder_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
            .driver_before_release_mb = bytesToMb(driver_before),
            .driver_after_release_mb = bytesToMb(driver_after),
            .live_buffers_after = 0,
        };
    }

    row.live_buffers_after = device.accounting.live_buffer_count -| live_before;
    if (device.accounting.live_buffer_count != live_before) return error.BufferLeakDetected;
    return row;
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options) !void {
    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    std.debug.print("=== Refract Apple M5 Max Performance Profile ({s}) ===\n", .{opts.tag});
    std.debug.print("device={s} apple_family=Apple{d} metal4={any} peak_bw={d:.0} GB/s quant={s}\n\n", .{
        device.info.name(),
        device.info.highest_apple_family,
        device.info.supports_metal4,
        M5_MAX_PEAK_BW_GB_S,
        opts.precision.name(),
    });

    // Load held-out WikiText-2 tokens
    const num_threads = conversion.teacher.defaultThreadCount(16);
    var hf_dir = try std.Io.Dir.cwd().openDir(io, "zig-out/hf-cache/SmolLM2-135M", .{});
    defer hf_dir.close(io);
    var tok = try model.BpeTokenizer.openFile(allocator, hf_dir, io, "tokenizer.json");
    defer tok.deinit();

    const val_tokens = try conversion.loadWikiTextSplitParallel(allocator, io, VAL_CORPUS_DIR, "val_", &tok, num_threads);
    defer allocator.free(val_tokens);

    var kernel_rows: []KernelBwRow = &.{};
    defer if (kernel_rows.len > 0) allocator.free(kernel_rows);

    if (!opts.skip_kernels) {
        std.debug.print("--- 1. Isolated Kernel Bandwidth (burst in 1 CB, M5 Max 614 GB/s peak) ---\n", .{});
        kernel_rows = try benchmarkIsolatedKernels(allocator, &device, &kernels, &int8);
        for (kernel_rows) |kr| {
            std.debug.print("  {s:24} {s:36} gpu={d:7.2}us bw={d:6.1} GB/s ({d:4.1}% peak)\n", .{
                kr.name,
                kr.shape,
                kr.mean_gpu_us,
                kr.achieved_gb_s,
                kr.pct_m5_max_peak,
            });
        }
        std.debug.print("\n", .{});
    }

    var model_rows: std.ArrayList(ModelProfileRow) = .empty;
    defer model_rows.deinit(allocator);

    std.debug.print("--- 2. Serialized Warm End-to-End Profile (RecGen + kv-i8 + lower release, gen=64) ---\n", .{});
    for (ALL_SCALES) |spec| {
        if (!scaleSelected(opts.scale_filter, spec.id)) continue;

        var reader = try model.CheckpointReader.openFile(allocator, std.Io.Dir.cwd(), io, spec.ckpt_path);
        defer reader.deinit();

        // Warmup run (not recorded)
        {
            const warm = try runModelProfileRow(allocator, &device, &kernels, &int8, &reader, spec, opts.tag, opts.precision, 0, val_tokens[0..64]);
            _ = warm;
        }

        for ([_]u32{ 0, 4 }) |k_val| {
            for (PROMPT_LENGTHS) |plen| {
                const row = try runModelProfileRow(allocator, &device, &kernels, &int8, &reader, spec, opts.tag, opts.precision, k_val, val_tokens[0..plen]);
                try model_rows.append(allocator, row);
                std.debug.print("  {s:15} K={d} ctx={d:4}: pre={d:7.0} tok/s ({d:6.2}ms) | dec={d:6.1} tok/s ({d:6.2}ms) [gpu={d:5.2}ms enc={d:4.2}ms sync={d:5.2}ms cpu={d:5.2}ms cbs={d:2} disp={d:5} mat={d:2} blk={d}/{d}] | bw={d:5.1}/{d:5.1} GB/s ({d:4.1}%/{d:4.1}%)\n", .{
                    row.model_name,
                    row.sparse_recall_k,
                    row.prompt_len,
                    row.prefill_tok_s,
                    row.prefill_ms,
                    row.decode_tok_s,
                    row.decode_ms,
                    row.decode_gpu_ms,
                    row.decode_host_encode_ms,
                    row.decode_sync_wait_ms,
                    row.decode_cpu_sample_ms,
                    row.decode_cbs,
                    row.decode_dispatches,
                    row.recall_materializations,
                    row.recall_blocks_materialized,
                    row.recall_blocks_materialized + row.recall_blocks_reused,
                    row.wall_bw_gb_s,
                    row.gpu_bw_gb_s,
                    row.pct_m5_max_peak_wall,
                    row.pct_m5_max_peak_gpu,
                });
            }
        }
    }

    var vlm_rows: std.ArrayList(VlmProfileRow) = .empty;
    defer vlm_rows.deinit(allocator);

    if (!opts.skip_vlm and std.mem.eql(u8, opts.scale_filter, "all")) {
        std.debug.print("\n--- 3. SmolVLM-PHOTON-500M Warm Multimodal Profile (512x512 + dual release, gen=64) ---\n", .{});
        var vlm_reader = try model.CheckpointReader.openFile(allocator, std.Io.Dir.cwd(), io, "zig-out/models/smolvlm-photon-500m.rfrt");
        defer vlm_reader.deinit();

        // Warmup
        _ = try runVlmProfileRow(allocator, &device, &kernels, &int8, &vlm_reader, opts.tag, opts.precision, 0);
        for ([_]u32{ 0, 4 }) |k_val| {
            const vr = try runVlmProfileRow(allocator, &device, &kernels, &int8, &vlm_reader, opts.tag, opts.precision, k_val);
            try vlm_rows.append(allocator, vr);
            std.debug.print("  {s} K={d}: vis_gpu={d:5.2}ms pre={d:6.2}ms | dec={d:6.1} tok/s ({d:6.2}ms, gpu={d:5.2}ms, cbs={d:2}) | driver={d:.1}->{d:.1}MB\n", .{
                vr.model_name,
                vr.sparse_recall_k,
                vr.vision_gpu_ms,
                vr.prefill_ms,
                vr.decode_tok_s,
                vr.decode_ms,
                vr.decode_gpu_ms,
                vr.decode_cbs,
                vr.driver_before_release_mb,
                vr.driver_after_release_mb,
            });
        }
    }

    if (opts.json_out_path) |path| {
        const Payload = struct {
            tag: []const u8,
            refract_version: []const u8,
            metal_std: []const u8,
            optimize_mode: []const u8,
            zig_version: []const u8,
            device_name: []const u8,
            highest_apple_family: u32,
            peak_bw_gb_s: f64,
            kernels: []const KernelBwRow,
            models: []const ModelProfileRow,
            vlm: []const VlmProfileRow,
        };
        const payload = Payload{
            .tag = opts.tag,
            .refract_version = build_options.refract_version,
            .metal_std = build_options.metal_std,
            .optimize_mode = @tagName(builtin.mode),
            .zig_version = builtin.zig_version_string,
            .device_name = device.info.name(),
            .highest_apple_family = device.info.highest_apple_family,
            .peak_bw_gb_s = M5_MAX_PEAK_BW_GB_S,
            .kernels = kernel_rows,
            .models = model_rows.items,
            .vlm = vlm_rows.items,
        };
        const json_bytes = try std.json.Stringify.valueAlloc(allocator, payload, .{ .whitespace = .indent_2 });
        defer allocator.free(json_bytes);
        if (std.fs.path.dirname(path)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json_bytes });
        std.debug.print("\nWrote profile JSON to {s} ({d} bytes).\n", .{ path, json_bytes.len });
    }
}
