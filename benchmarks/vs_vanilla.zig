const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const refract = @import("refract");
const vanilla_metal = @import("vanilla_metal.zig");

const model = refract.model;
const metal = refract.metal;
const generation = refract.generation;
const conversion = refract.conversion;

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const KvPrecision = metal.KvPrecision;
const VanillaMetalWeights = vanilla_metal.VanillaMetalWeights;
const VanillaMetalSession = vanilla_metal.VanillaMetalSession;
const ParityGateResult = vanilla_metal.ParityGateResult;

const MAX_SEQ: usize = 8192;
const GEN_TOKENS: usize = 64;
const SAMPLE_GEN_TOKENS: usize = 48;
const PARITY_DECODE_TOKENS: usize = 16;
const PARITY_TOL: f64 = 1e-4;
const NEEDLE_EVAL_SEED: u64 = 0x52554E47_35000001;
const NEEDLE_TRIALS: usize = 64;
const NEEDLE_SEQ_LEN: usize = 512;
const VAL_CORPUS_DIR = "zig-out/hf-cache/wikitext2";

const PROMPT_LENGTHS = [_]usize{ 64, 2048, 7936 };

const TEXT_PROMPTS = [_][]const u8{
    "The history of science is",
    "In the early twentieth century,",
};

const ScaleSpec = struct {
    id: []const u8,
    label: []const u8,
    vanilla_name: []const u8,
    photon_name: []const u8,
    hf_dir: []const u8,
    photon_ckpt: []const u8,
};

const ALL_SCALES = [_]ScaleSpec{
    .{
        .id = "135m",
        .label = "135M",
        .vanilla_name = "SmolLM2-135M",
        .photon_name = "SmolPHOTON-135M",
        .hf_dir = "zig-out/hf-cache/SmolLM2-135M",
        .photon_ckpt = "zig-out/models/smolphoton-135m.rfrt",
    },
    .{
        .id = "360m",
        .label = "360M",
        .vanilla_name = "SmolLM2-360M",
        .photon_name = "SmolPHOTON-360M",
        .hf_dir = "zig-out/hf-cache/SmolLM2-360M",
        .photon_ckpt = "zig-out/models/smolphoton-360m.rfrt",
    },
    .{
        .id = "1.7b",
        .label = "1.7B",
        .vanilla_name = "SmolLM2-1.7B",
        .photon_name = "SmolPHOTON-1.7B",
        .hf_dir = "zig-out/hf-cache/SmolLM2-1.7B",
        .photon_ckpt = "zig-out/models/smolphoton-1.7b.rfrt",
    },
    .{
        .id = "3b",
        .label = "3B",
        .vanilla_name = "SmolLM3-3B",
        .photon_name = "SmolPHOTON-3B",
        .hf_dir = "zig-out/hf-cache/SmolLM3-3B",
        .photon_ckpt = "zig-out/models/smolphoton-3b.rfrt",
    },
};

pub const Options = struct {
    json_out_path: ?[]const u8 = null,
    scale_filter: []const u8 = "all",
    parity_only: bool = false,
    skip_quality: bool = false,
};

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-6;
}

fn bytesToMb(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0);
}

fn computePercentile(allocator: std.mem.Allocator, values: []const u64, num: usize, den: usize) !u64 {
    if (values.len == 0) return 0;
    const sorted = try allocator.dupe(u64, values);
    defer allocator.free(sorted);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    return sorted[((sorted.len - 1) * num) / den];
}

pub const SpeedMemoryRow = struct {
    scale: []const u8,
    arm: []const u8,
    model_name: []const u8,
    quant: []const u8,
    kv_quant: []const u8,
    sparse_recall_k: u32,
    max_seq: usize,
    prompt_len: usize,
    output_len: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    release_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    itl_p50_ms: f64,
    itl_p95_ms: f64,
    prefill_gpu_ms: f64,
    decode_gpu_ms: f64,
    total_dispatches: u64,
    nax_w8a16_dispatches: u64,
    splitk_sdpa_dispatches: u64,
    lower_encoder_decode_dispatches: u64,
    recall_materializations: u64,
    kv_logical_bytes: u64,
    kv_allocated_bytes: u64,
    enc_kv_allocated_bytes: u64,
    dec_kv_allocated_bytes: u64,
    swa_ring_allocated_bytes: u64,
    recall_kv_allocated_bytes: u64,
    indexer_kv_allocated_bytes: u64,
    weights_allocated_bytes: u64,
    lower_release_freed_bytes: u64,
    driver_before_release_bytes: u64,
    driver_allocated_bytes: u64,
    driver_allocated_mb: f64,
    live_buffers_after_teardown: usize,
};

pub const VanillaQualityRow = struct {
    scale: []const u8,
    model_name: []const u8,
    total_params: u64,
    val_nll_64: f64,
    val_ppl_64: f64,
    val_targets_64: usize,
    val_nll_512: f64,
    val_ppl_512: f64,
    val_targets_512: usize,
    needle_trials: usize,
    needle_answer_tokens: usize,
    needle_min_dist: usize,
    needle_max_dist: usize,
    needle_mean_dist: f64,
    needle_nll: f64,
    needle_ppl: f64,
    needle_tok_exact: f64,
    needle_full_exact: f64,
};

pub const TextSampleRow = struct {
    scale: []const u8,
    prompt_index: usize,
    prompt: []const u8,
    decoding: []const u8,
    vanilla_completion: []u8,
    photon_k4_completion: []u8,
    photon_k0_completion: []u8,
};

fn scaleSelected(filter: []const u8, spec: ScaleSpec) bool {
    if (std.mem.eql(u8, filter, "all")) return true;
    return std.ascii.eqlIgnoreCase(filter, spec.id);
}

fn runVanillaSpeedRow(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    weights: *const VanillaMetalWeights,
    spec: ScaleSpec,
    kv_prec: KvPrecision,
    max_seq: usize,
    prompt: []const u32,
) !SpeedMemoryRow {
    var sess = try VanillaMetalSession.init(
        allocator,
        device,
        kernels,
        int8,
        weights,
        max_seq,
        kv_prec,
        .{ .mode = .greedy },
    );
    defer sess.deinit();

    const t0 = metal.profiler.hostTimeNs();
    try sess.prefill(prompt);
    const t_prefill_end = metal.profiler.hostTimeNs();

    var itls = try allocator.alloc(u64, GEN_TOKENS - 1);
    defer allocator.free(itls);

    var first_tok_ns: u64 = t_prefill_end;
    var last_tok_ns: u64 = t_prefill_end;
    for (0..GEN_TOKENS) |i| {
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
    const driver_bytes = device.driverCurrentAllocatedBytes();
    const kv_log = sess.kv_cache.logicalBytes();
    const kv_alloc = sess.kv_cache.allocatedBytes();

    return .{
        .scale = spec.label,
        .arm = if (kv_prec == .i8) "vanilla_kv_i8" else "vanilla_kv_f32",
        .model_name = spec.vanilla_name,
        .quant = "i8-nax16",
        .kv_quant = kv_prec.name(),
        .sparse_recall_k = 0,
        .max_seq = max_seq,
        .prompt_len = prompt.len,
        .output_len = GEN_TOKENS,
        .prefill_ms = nsToMs(prefill_ns),
        .prefill_tok_s = @as(f64, @floatFromInt(prompt.len)) / (@as(f64, @floatFromInt(@max(prefill_ns, 1))) * 1e-9),
        .release_ms = 0.0,
        .ttft_ms = nsToMs(ttft_ns),
        .decode_ms = nsToMs(decode_ns),
        .decode_tok_s = @as(f64, @floatFromInt(GEN_TOKENS)) / (@as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9),
        .itl_p50_ms = nsToMs(try computePercentile(allocator, itls, 50, 100)),
        .itl_p95_ms = nsToMs(try computePercentile(allocator, itls, 95, 100)),
        .prefill_gpu_ms = nsToMs(sess.gpu_stats.prefill_gpu_ns),
        .decode_gpu_ms = nsToMs(sess.gpu_stats.decode_gpu_ns),
        .total_dispatches = sess.gpu_stats.total_dispatches,
        .nax_w8a16_dispatches = sess.gpu_stats.int8_nax_f16_dispatches,
        .splitk_sdpa_dispatches = sess.gpu_stats.splitk_sdpa_dispatches,
        .lower_encoder_decode_dispatches = 0,
        .recall_materializations = 0,
        .kv_logical_bytes = kv_log,
        .kv_allocated_bytes = kv_alloc,
        .enc_kv_allocated_bytes = kv_alloc,
        .dec_kv_allocated_bytes = 0,
        .swa_ring_allocated_bytes = 0,
        .recall_kv_allocated_bytes = 0,
        .indexer_kv_allocated_bytes = 0,
        .weights_allocated_bytes = weights.buf.allocated_bytes,
        .lower_release_freed_bytes = 0,
        .driver_before_release_bytes = driver_bytes,
        .driver_allocated_bytes = driver_bytes,
        .driver_allocated_mb = bytesToMb(driver_bytes),
        .live_buffers_after_teardown = 0,
    };
}

fn runPhotonSpeedRow(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    reader: *const model.CheckpointReader,
    spec: ScaleSpec,
    sparse_k: u32,
    max_seq: usize,
    prompt: []const u32,
) !SpeedMemoryRow {
    const live_before = device.accounting.live_buffer_count;
    var row: SpeedMemoryRow = undefined;

    {
        var weights = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, reader, .{
            .precision = .i8_row_f16,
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
                .max_context_tokens = max_seq,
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

        const driver_before = device.driverCurrentAllocatedBytes();
        const rel = sess.releaseLowerEncodersAndWeights(&weights);
        const t_decode_start = metal.profiler.hostTimeNs();

        var itls = try allocator.alloc(u64, GEN_TOKENS - 1);
        defer allocator.free(itls);

        var first_tok_ns: u64 = t_decode_start;
        var last_tok_ns: u64 = t_decode_start;
        for (0..GEN_TOKENS) |i| {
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
        const release_ns = t_decode_start -| t_prefill_end;
        const ttft_ns = first_tok_ns -| t0;
        const decode_ns = last_tok_ns -| t_decode_start;
        const decode_gpu_ns = sess.gpu_stats.total_gpu_ns -| prefill_gpu_ns;
        const mem = sess.memoryReport();

        const swa_alloc = sess.swaKvAllocatedBytes();
        const recall_alloc = sess.recallKvAllocatedBytes();
        const idx_alloc = sess.indexerKvAllocatedBytes();
        const idx_logical = sess.indexerKvLogicalBytes();
        // `mem.dec_kv_allocated_bytes` already includes `dec_kv + swa_ring + recall_kv`.
        const total_kv_alloc = mem.enc_kv_allocated_bytes + mem.dec_kv_allocated_bytes + idx_alloc;
        const total_kv_logical = mem.enc_kv_logical_bytes + mem.dec_kv_logical_bytes + idx_logical;

        if (sess.gpu_stats.lower_encoder_decode_dispatches != 0) {
            return error.UnexpectedLowerEncoderDispatch;
        }

        row = .{
            .scale = spec.label,
            .arm = if (sparse_k == 0) "photon_recgen_k0" else "photon_recgen_k4",
            .model_name = spec.photon_name,
            .quant = "i8-nax16",
            .kv_quant = "i8",
            .sparse_recall_k = sparse_k,
            .max_seq = max_seq,
            .prompt_len = prompt.len,
            .output_len = GEN_TOKENS,
            .prefill_ms = nsToMs(prefill_ns),
            .prefill_tok_s = @as(f64, @floatFromInt(prompt.len)) / (@as(f64, @floatFromInt(@max(prefill_ns, 1))) * 1e-9),
            .release_ms = nsToMs(release_ns),
            .ttft_ms = nsToMs(ttft_ns),
            .decode_ms = nsToMs(decode_ns),
            .decode_tok_s = @as(f64, @floatFromInt(GEN_TOKENS)) / (@as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9),
            .itl_p50_ms = nsToMs(try computePercentile(allocator, itls, 50, 100)),
            .itl_p95_ms = nsToMs(try computePercentile(allocator, itls, 95, 100)),
            .prefill_gpu_ms = nsToMs(prefill_gpu_ns),
            .decode_gpu_ms = nsToMs(decode_gpu_ns),
            .total_dispatches = sess.gpu_stats.total_dispatches,
            .nax_w8a16_dispatches = sess.gpu_stats.int8_nax_f16_dispatches,
            .splitk_sdpa_dispatches = sess.gpu_stats.splitk_sdpa_dispatches,
            .lower_encoder_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
            .recall_materializations = sess.counters.recall_materializations,
            .kv_logical_bytes = total_kv_logical,
            .kv_allocated_bytes = total_kv_alloc,
            .enc_kv_allocated_bytes = mem.enc_kv_allocated_bytes,
            .dec_kv_allocated_bytes = mem.dec_kv_allocated_bytes,
            .swa_ring_allocated_bytes = swa_alloc,
            .recall_kv_allocated_bytes = recall_alloc,
            .indexer_kv_allocated_bytes = idx_alloc,
            .weights_allocated_bytes = mem.weights_allocated_bytes,
            .lower_release_freed_bytes = rel.totalAllocatedBytesReleased(),
            .driver_before_release_bytes = driver_before,
            .driver_allocated_bytes = mem.driver_current_allocated_bytes,
            .driver_allocated_mb = bytesToMb(mem.driver_current_allocated_bytes),
            .live_buffers_after_teardown = 0,
        };
    }

    row.live_buffers_after_teardown = device.accounting.live_buffer_count -| live_before;
    if (row.live_buffers_after_teardown != 0) return error.BufferLeakDetected;
    return row;
}

fn generateVanillaText(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    weights: *const VanillaMetalWeights,
    tok: *const model.BpeTokenizer,
    prompt_ids: []const u32,
    sampling: generation.SamplingConfig,
    max_new: usize,
) ![]u8 {
    var sess = try VanillaMetalSession.init(allocator, device, kernels, int8, weights, 512, .i8, sampling);
    defer sess.deinit();

    try sess.prefill(prompt_ids);
    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(allocator);
    const eos_opt = tok.eosId();
    for (0..max_new) |_| {
        const next_tok = try sess.stepToken();
        if (eos_opt) |eos| {
            if (next_tok == eos) break;
        }
        try out_ids.append(allocator, next_tok);
    }
    return tok.decode(allocator, out_ids.items);
}

fn generatePhotonText(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    reader: *const model.CheckpointReader,
    tok: *const model.BpeTokenizer,
    prompt_ids: []const u32,
    sparse_k: u32,
    sampling: generation.SamplingConfig,
    max_new: usize,
) ![]u8 {
    var weights = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, reader, .{
        .precision = .i8_row_f16,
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
            .max_context_tokens = 512,
            .eos_token_id = tok.eosId(),
            .ignore_eos = false,
            .retain_encoder_for_multiturn = true,
            .sparse_recall_top_k_override = sparse_k,
            .sampling = sampling,
        },
        .i8,
    );
    defer sess.deinit();

    try sess.prefill(prompt_ids);
    _ = sess.releaseLowerEncodersAndWeights(&weights);
    var res = try sess.generate(allocator, .{
        .max_new_tokens = max_new,
        .capture_pre_sample_logits = false,
    });
    defer res.deinit();
    return tok.decode(allocator, res.tokens);
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options) !void {
    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    std.debug.print("=== Refract vs Vanilla SmolLM2 Apples-to-Apples Apple Silicon Metal Benchmark ===\n", .{});
    std.debug.print("device={s} apple_family=Apple{d} metal4={} nax_w8a16={} working_set={d} MiB\n", .{
        device.info.name(),
        device.info.highest_apple_family,
        device.info.supports_metal4,
        int8.hasNaxF16(),
        device.info.recommended_max_working_set_size / (1024 * 1024),
    });
    std.debug.print("optimize={s} metal_std={s} zig={s} max_seq={d} gen={d} scale_filter={s}\n\n", .{
        @tagName(builtin.mode),
        build_options.metal_std,
        builtin.zig_version_string,
        MAX_SEQ,
        GEN_TOKENS,
        opts.scale_filter,
    });

    var parity_rows: std.ArrayList(ParityGateResult) = .empty;
    defer parity_rows.deinit(allocator);
    var speed_rows: std.ArrayList(SpeedMemoryRow) = .empty;
    defer speed_rows.deinit(allocator);
    var quality_rows: std.ArrayList(VanillaQualityRow) = .empty;
    defer quality_rows.deinit(allocator);
    var sample_rows: std.ArrayList(TextSampleRow) = .empty;
    defer {
        for (sample_rows.items) |*sr| {
            allocator.free(sr.vanilla_completion);
            allocator.free(sr.photon_k4_completion);
            allocator.free(sr.photon_k0_completion);
        }
        sample_rows.deinit(allocator);
    }

    // -----------------------------------------------------------------------
    // Step 1: MANDATORY CPU (LlamaTeacher) vs Metal FP32 Parity Gate
    // -----------------------------------------------------------------------
    std.debug.print("--- [1/4] Mandatory Vanilla FP32 CPU vs Metal Parity Gate (tol <= {e:.1}, {d} greedy tokens) ---\n", .{
        PARITY_TOL,
        PARITY_DECODE_TOKENS,
    });
    const parity_prompt = "The history of science is a long and fascinating story of human curiosity and";
    for (ALL_SCALES) |spec| {
        if (!scaleSelected(opts.scale_filter, spec)) continue;
        var hf_dir = try std.Io.Dir.cwd().openDir(io, spec.hf_dir, .{});
        defer hf_dir.close(io);
        var tok = try model.BpeTokenizer.openFile(allocator, hf_dir, io, "tokenizer.json");
        defer tok.deinit();

        const p_ids = try tok.encode(allocator, parity_prompt);
        defer allocator.free(p_ids);

        const res = try vanilla_metal.verifyCpuVsMetalParity(
            allocator,
            io,
            &device,
            &kernels,
            spec.vanilla_name,
            spec.hf_dir,
            p_ids,
            PARITY_DECODE_TOKENS,
            PARITY_TOL,
        );
        try parity_rows.append(allocator, res);
        std.debug.print("  {s:14}: prompt={d} prefill_err={e:.3} decode_err={e:.3} overall={e:.3} tokens={d}/{d} leaks={d} => {s}\n", .{
            res.model_name,
            res.prompt_tokens,
            res.prefill_max_abs_diff,
            res.decode_max_abs_diff,
            res.overall_max_abs_diff,
            res.tokens_matched,
            res.decode_tokens,
            res.live_buffers_after_teardown,
            if (res.passed) "PASS" else "FAIL",
        });
        if (!res.passed) {
            std.debug.print("FATAL: Vanilla CPU-vs-Metal FP32 parity gate FAILED on {s}!\n", .{res.model_name});
            return error.ParityGateFailed;
        }
    }

    if (opts.parity_only) {
        std.debug.print("\nParity gate PASSED for all selected scales (live_buffers={d}).\n", .{device.accounting.live_buffer_count});
        return;
    }

    const num_threads = conversion.teacher.defaultThreadCount(16);

    // -----------------------------------------------------------------------
    // Step 2: Serialized Warm Speed & Memory Matrix + Text Samples per Scale
    // -----------------------------------------------------------------------
    for (ALL_SCALES) |spec| {
        if (!scaleSelected(opts.scale_filter, spec)) continue;
        std.debug.print("\n================ Scale {s}: {s} vs {s} ================\n", .{
            spec.label,
            spec.vanilla_name,
            spec.photon_name,
        });

        var hf_dir = try std.Io.Dir.cwd().openDir(io, spec.hf_dir, .{});
        defer hf_dir.close(io);
        var tok = try model.BpeTokenizer.openFile(allocator, hf_dir, io, "tokenizer.json");
        defer tok.deinit();

        const val_tokens = try conversion.loadWikiTextSplitParallel(allocator, io, VAL_CORPUS_DIR, "val_", &tok, num_threads);
        defer allocator.free(val_tokens);
        const val_win_64 = try conversion.buildPackedWindows(allocator, val_tokens, 64, 64, 32);
        defer allocator.free(val_win_64);
        const val_win_512 = try conversion.buildPackedWindows(allocator, val_tokens, 512, 512, 0);
        defer allocator.free(val_win_512);
        const unified_tok = model.Tokenizer{ .bpe = tok };
        var needle_set = try conversion.metal_distill.buildNeedleTrials(
            allocator,
            &unified_tok,
            val_tokens,
            NEEDLE_TRIALS,
            NEEDLE_SEQ_LEN,
            NEEDLE_EVAL_SEED,
            true,
        );
        defer needle_set.deinit();
        std.debug.print("  Loaded held-out WikiText-2 val split ({s}, vocab={d}): {d} tokens\n", .{ VAL_CORPUS_DIR, tok.vocabSize(), val_tokens.len });

        // 2a. Exact FP32 Quality & 64-Trial Needle on Vanilla SmolLM2 (GPU-accelerated exact FP32)
        if (!opts.skip_quality) {
            const live_q_before = device.accounting.live_buffer_count;
            {
                var w_f32 = try VanillaMetalWeights.uploadFromDir(allocator, io, &device, spec.hf_dir, .f32);
                defer w_f32.deinit();

                var q_sess = try VanillaMetalSession.init(allocator, &device, &kernels, null, &w_f32, 512, .f32, .{ .mode = .greedy });
                defer q_sess.deinit();

                const e64 = try q_sess.evalWindowsPplMetal(val_win_64);
                const e512 = try q_sess.evalWindowsPplMetal(val_win_512);
                const nm = try q_sess.evalNeedleMetal(needle_set.trials);

                const qrow = VanillaQualityRow{
                    .scale = spec.label,
                    .model_name = spec.vanilla_name,
                    .total_params = w_f32.config.totalParams(),
                    .val_nll_64 = e64.token_nll,
                    .val_ppl_64 = e64.perplexity,
                    .val_targets_64 = e64.total_targets,
                    .val_nll_512 = e512.token_nll,
                    .val_ppl_512 = e512.perplexity,
                    .val_targets_512 = e512.total_targets,
                    .needle_trials = nm.num_trials,
                    .needle_answer_tokens = nm.total_answer_tokens,
                    .needle_min_dist = nm.min_distance,
                    .needle_max_dist = nm.max_distance,
                    .needle_mean_dist = nm.mean_distance,
                    .needle_nll = nm.needle_nll,
                    .needle_ppl = nm.needle_ppl,
                    .needle_tok_exact = nm.token_exact_acc,
                    .needle_full_exact = nm.full_exact_acc,
                };
                try quality_rows.append(allocator, qrow);
                std.debug.print("  [Quality FP32 {s}] val_ppl_64={d:.3} ({d} tgt) val_ppl_512={d:.3} ({d} tgt) | 64-Needle (dist {d}..{d}): nll={d:.4} ppl={d:.3} tok_exact={d:.2}% full_exact={d:.2}%\n", .{
                    qrow.model_name,
                    qrow.val_ppl_64,
                    qrow.val_targets_64,
                    qrow.val_ppl_512,
                    qrow.val_targets_512,
                    qrow.needle_min_dist,
                    qrow.needle_max_dist,
                    qrow.needle_nll,
                    qrow.needle_ppl,
                    qrow.needle_tok_exact * 100.0,
                    qrow.needle_full_exact * 100.0,
                });
            }
            if (device.accounting.live_buffer_count != live_q_before) return error.BufferLeakDetected;
        }

        // 2b. Vanilla SmolLM2 (i8-nax16) Speed + Memory (`kv-i8` & `kv-f32`) + Verbatim Text Samples
        var vanilla_greedy_samples: [TEXT_PROMPTS.len][]u8 = undefined;
        var vanilla_sampled_samples: [TEXT_PROMPTS.len][]u8 = undefined;
        var v_samples_init: usize = 0;
        errdefer {
            for (0..v_samples_init) |si| {
                allocator.free(vanilla_greedy_samples[si]);
                allocator.free(vanilla_sampled_samples[si]);
            }
        }

        const live_v_before = device.accounting.live_buffer_count;
        {
            var vw = try VanillaMetalWeights.uploadFromDir(allocator, io, &device, spec.hf_dir, .i8_row_f16);
            defer vw.deinit();

            // Warmup GPU clocks & shaders
            {
                var ws = try VanillaMetalSession.init(allocator, &device, &kernels, &int8, &vw, 256, .i8, .{ .mode = .greedy });
                defer ws.deinit();
                try ws.prefill(val_tokens[0..64]);
                for (0..16) |_| _ = try ws.stepToken();
            }

            // Measured serialized runs: kv-i8 then kv-f32 across 64, 2048, 7936
            for ([_]KvPrecision{ .i8, .f32 }) |kv_p| {
                for (PROMPT_LENGTHS) |plen| {
                    const row = try runVanillaSpeedRow(allocator, &device, &kernels, &int8, &vw, spec, kv_p, MAX_SEQ, val_tokens[0..plen]);
                    try speed_rows.append(allocator, row);
                    std.debug.print("  {s:16} ctx={d:4} kv={s:3}: pre={d:7.1} tok/s ({d:7.2}ms) ttft={d:7.2}ms dec={d:6.1} tok/s itl={d:.2}/{d:.2}ms kv_alloc={d:6.2}MB driver={d:7.1}MB nax={d}\n", .{
                        row.arm,
                        row.prompt_len,
                        row.kv_quant,
                        row.prefill_tok_s,
                        row.prefill_ms,
                        row.ttft_ms,
                        row.decode_tok_s,
                        row.itl_p50_ms,
                        row.itl_p95_ms,
                        bytesToMb(row.kv_allocated_bytes),
                        row.driver_allocated_mb,
                        row.nax_w8a16_dispatches,
                    });
                }
            }

            // Capture Vanilla verbatim text samples (greedy + sampled)
            for (TEXT_PROMPTS, 0..) |ptext, pi| {
                const pids = try tok.encode(allocator, ptext);
                defer allocator.free(pids);
                vanilla_greedy_samples[pi] = try generateVanillaText(
                    allocator,
                    &device,
                    &kernels,
                    &int8,
                    &vw,
                    &tok,
                    pids,
                    .{ .mode = .greedy },
                    SAMPLE_GEN_TOKENS,
                );
                vanilla_sampled_samples[pi] = try generateVanillaText(
                    allocator,
                    &device,
                    &kernels,
                    &int8,
                    &vw,
                    &tok,
                    pids,
                    .{ .mode = .stochastic, .seed = 42, .temperature = 0.6, .top_k = 40, .top_p = 0.9 },
                    SAMPLE_GEN_TOKENS,
                );
                v_samples_init += 1;
            }
        }
        if (device.accounting.live_buffer_count != live_v_before) return error.BufferLeakDetected;

        // 2c. SmolPHOTON (i8-nax16 + kv-i8, RecGen, --release-lower-encoders) K=0 & K=4 + Text Samples
        var reader = try model.CheckpointReader.openFile(allocator, std.Io.Dir.cwd(), io, spec.photon_ckpt);
        defer reader.deinit();

        // Warmup GPU clocks & shaders for PHOTON
        {
            var pw = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
                .precision = .i8_row_f16,
            });
            defer pw.deinit();
            var ps = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &pw, .{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .ignore_eos = true,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = 0,
                .sampling = .{ .mode = .greedy },
            }, .i8);
            defer ps.deinit();
            try ps.prefill(val_tokens[0..64]);
            _ = ps.releaseLowerEncodersAndWeights(&pw);
            for (0..16) |_| _ = try ps.stepToken();
        }

        for ([_]u32{ 0, 4 }) |k_val| {
            for (PROMPT_LENGTHS) |plen| {
                const row = try runPhotonSpeedRow(allocator, &device, &kernels, &int8, &reader, spec, k_val, MAX_SEQ, val_tokens[0..plen]);
                try speed_rows.append(allocator, row);
                std.debug.print("  {s:16} ctx={d:4} kv={s:3}: pre={d:7.1} tok/s ({d:7.2}ms) ttft={d:7.2}ms dec={d:6.1} tok/s itl={d:.2}/{d:.2}ms kv_alloc={d:6.2}MB driver={d:7.1}MB (rel -{d:.1}MB) nax={d} mat={d}\n", .{
                    row.arm,
                    row.prompt_len,
                    row.kv_quant,
                    row.prefill_tok_s,
                    row.prefill_ms,
                    row.ttft_ms,
                    row.decode_tok_s,
                    row.itl_p50_ms,
                    row.itl_p95_ms,
                    bytesToMb(row.kv_allocated_bytes),
                    row.driver_allocated_mb,
                    bytesToMb(row.lower_release_freed_bytes),
                    row.nax_w8a16_dispatches,
                    row.recall_materializations,
                });
            }
        }

        // Capture SmolPHOTON verbatim text samples (greedy + sampled, K=4 and K=0)
        for (TEXT_PROMPTS, 0..) |ptext, pi| {
            const pids = try tok.encode(allocator, ptext);
            defer allocator.free(pids);

            const pk4_greedy = try generatePhotonText(allocator, &device, &kernels, &int8, &reader, &tok, pids, 4, .{ .mode = .greedy }, SAMPLE_GEN_TOKENS);
            errdefer allocator.free(pk4_greedy);
            const pk0_greedy = try generatePhotonText(allocator, &device, &kernels, &int8, &reader, &tok, pids, 0, .{ .mode = .greedy }, SAMPLE_GEN_TOKENS);
            errdefer allocator.free(pk0_greedy);
            try sample_rows.append(allocator, .{
                .scale = spec.label,
                .prompt_index = pi,
                .prompt = ptext,
                .decoding = "greedy",
                .vanilla_completion = vanilla_greedy_samples[pi],
                .photon_k4_completion = pk4_greedy,
                .photon_k0_completion = pk0_greedy,
            });

            const samp_cfg = generation.SamplingConfig{ .mode = .stochastic, .seed = 42, .temperature = 0.6, .top_k = 40, .top_p = 0.9 };
            const pk4_samp = try generatePhotonText(allocator, &device, &kernels, &int8, &reader, &tok, pids, 4, samp_cfg, SAMPLE_GEN_TOKENS);
            errdefer allocator.free(pk4_samp);
            const pk0_samp = try generatePhotonText(allocator, &device, &kernels, &int8, &reader, &tok, pids, 0, samp_cfg, SAMPLE_GEN_TOKENS);
            errdefer allocator.free(pk0_samp);
            try sample_rows.append(allocator, .{
                .scale = spec.label,
                .prompt_index = pi,
                .prompt = ptext,
                .decoding = "sampled_t0.6_k40_p0.9_s42",
                .vanilla_completion = vanilla_sampled_samples[pi],
                .photon_k4_completion = pk4_samp,
                .photon_k0_completion = pk0_samp,
            });
        }
        v_samples_init = 0; // Ownership transferred to sample_rows
    }

    if (device.accounting.live_buffer_count != 0) {
        std.debug.print("FATAL: live_buffer_count = {d} != 0 at teardown!\n", .{device.accounting.live_buffer_count});
        return error.BufferLeakDetected;
    }
    std.debug.print("\nTeardown verified: live_buffer_count = {d}\n", .{device.accounting.live_buffer_count});

    if (opts.json_out_path) |path| {
        const JsonPayload = struct {
            benchmark_kind: []const u8,
            is_synthetic_fixture: bool,
            refract_version: []const u8,
            metal_std: []const u8,
            optimize_mode: []const u8,
            zig_version: []const u8,
            device_name: []const u8,
            highest_apple_family: u32,
            recommended_max_working_set_bytes: u64,
            supports_metal4: bool,
            supports_nax_w8a16: bool,
            max_seq: usize,
            gen_tokens: usize,
            parity_tolerance: f64,
            parity_gate: []const ParityGateResult,
            speed_memory_matrix: []const SpeedMemoryRow,
            vanilla_quality: []const VanillaQualityRow,
            text_samples: []const TextSampleRow,
            live_buffers_at_teardown: usize,
        };

        const payload = JsonPayload{
            .benchmark_kind = "m5_max_vs_vanilla_smollm2",
            .is_synthetic_fixture = false,
            .refract_version = build_options.refract_version,
            .metal_std = build_options.metal_std,
            .optimize_mode = @tagName(builtin.mode),
            .zig_version = builtin.zig_version_string,
            .device_name = device.info.name(),
            .highest_apple_family = device.info.highest_apple_family,
            .recommended_max_working_set_bytes = device.info.recommended_max_working_set_size,
            .supports_metal4 = device.info.supports_metal4,
            .supports_nax_w8a16 = int8.hasNaxF16(),
            .max_seq = MAX_SEQ,
            .gen_tokens = GEN_TOKENS,
            .parity_tolerance = PARITY_TOL,
            .parity_gate = parity_rows.items,
            .speed_memory_matrix = speed_rows.items,
            .vanilla_quality = quality_rows.items,
            .text_samples = sample_rows.items,
            .live_buffers_at_teardown = device.accounting.live_buffer_count,
        };

        const json_bytes = try std.json.Stringify.valueAlloc(allocator, payload, .{ .whitespace = .indent_2 });
        defer allocator.free(json_bytes);

        if (std.fs.path.dirname(path)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json_bytes });
        std.debug.print("Wrote JSON results to {s} ({d} bytes).\n", .{ path, json_bytes.len });
    }
}

// ===========================================================================
// Tier 1: Shared Split-K FlashDecoding + Fair 8K -> 64K Long-Context Suite
// ===========================================================================

const LONGCTX_PROMPT_LENGTHS = [_]usize{ 64, 2048, 7936, 16320, 32704, 65472 };
const LONGCTX_PARITY_PROMPT_LEN: usize = 520;
const LONGCTX_CONC_MAX_SEQ: usize = 8192;
const LONGCTX_CONC_PROMPT_LEN: usize = 8192 - GEN_TOKENS;
const LONGCTX_CONC_LEVELS = [_]usize{ 1, 2, 4, 8 };

pub const LongCtxOptions = struct {
    json_out_path: ?[]const u8 = null,
    scale_filter: []const u8 = "all",
    parity_only: bool = false,
    max_ctx: usize = 65472,
    skip_concurrency: bool = false,
};

pub const LongCtxConcurrencyRow = struct {
    scale: []const u8,
    arm: []const u8,
    model_name: []const u8,
    quant: []const u8,
    kv_quant: []const u8,
    sparse_recall_k: u32,
    concurrency: usize,
    max_seq: usize,
    prompt_len: usize,
    output_len: usize,
    prefill_wall_ms: f64,
    decode_wall_ms: f64,
    aggregate_decode_tok_s: f64,
    per_request_decode_tok_s: f64,
    itl_p50_ms: f64,
    itl_p95_ms: f64,
    splitk_sdpa_dispatches: u64,
    lower_encoder_decode_dispatches: u64,
    total_kv_logical_bytes: u64,
    total_kv_allocated_bytes: u64,
    weights_allocated_bytes: u64,
    lower_release_freed_bytes: u64,
    driver_allocated_bytes: u64,
    driver_allocated_gib: f64,
    live_buffers_after_teardown: usize,
};

fn longCtxMaxSeqFor(prompt_len: usize) usize {
    const needed = prompt_len + GEN_TOKENS;
    const pow2 = std.math.ceilPowerOfTwoAssert(usize, needed);
    return @max(@as(usize, 8192), pow2);
}

fn buildTiledPromptPool(allocator: std.mem.Allocator, val_tokens: []const u32, target_len: usize) ![]u32 {
    const pool = try allocator.alloc(u32, target_len);
    for (0..target_len) |i| {
        pool[i] = val_tokens[i % val_tokens.len];
    }
    return pool;
}

fn runLongCtxVanillaConcurrency(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    weights: *const VanillaMetalWeights,
    spec: ScaleSpec,
    concurrency: usize,
    prompt_pool: []const u32,
) !LongCtxConcurrencyRow {
    const live_before = device.accounting.live_buffer_count;
    var row: LongCtxConcurrencyRow = undefined;

    {
        const queues = try allocator.alloc(metal.CommandQueue, concurrency);
        var q_init: usize = 0;
        defer {
            for (queues[0..q_init]) |*q| q.deinit();
            allocator.free(queues);
        }
        for (queues) |*q| {
            q.* = try device.createCommandQueue();
            q_init += 1;
        }

        const sessions = try allocator.alloc(VanillaMetalSession, concurrency);
        var s_init: usize = 0;
        defer {
            for (sessions[0..s_init]) |*s| s.deinit();
            allocator.free(sessions);
        }
        for (sessions) |*s| {
            s.* = try VanillaMetalSession.init(
                allocator,
                device,
                kernels,
                int8,
                weights,
                LONGCTX_CONC_MAX_SEQ,
                .i8,
                .{ .mode = .greedy },
            );
            s_init += 1;
        }

        const t_pre_start = metal.profiler.hostTimeNs();
        for (sessions, 0..) |*s, i| {
            const off = (i * 512) % (prompt_pool.len - LONGCTX_CONC_PROMPT_LEN);
            try s.prefill(prompt_pool[off .. off + LONGCTX_CONC_PROMPT_LEN]);
        }
        const t_pre_end = metal.profiler.hostTimeNs();

        var total_kv_log: u64 = 0;
        var total_kv_alloc: u64 = 0;
        for (sessions) |*s| {
            total_kv_log += s.kv_cache.logicalBytes();
            total_kv_alloc += s.kv_cache.allocatedBytes();
        }
        const driver_bytes = device.driverCurrentAllocatedBytes();

        const itls = try allocator.alloc(u64, GEN_TOKENS - 1);
        defer allocator.free(itls);
        const cmds = try allocator.alloc(?metal.CommandBuffer, concurrency);
        defer {
            for (cmds) |*maybe_cb| {
                if (maybe_cb.*) |*cb| cb.deinit();
            }
            allocator.free(cmds);
        }
        @memset(cmds, null);

        const t_dec_start = metal.profiler.hostTimeNs();
        var prev_step_ns = t_dec_start;
        for (0..GEN_TOKENS) |step_idx| {
            for (sessions, 0..) |*s, i| {
                const logits = try s.lastLogits();
                const tok = try s.sampler.sample(allocator, logits);
                var cb = try queues[i].beginCommandBuffer();
                errdefer cb.deinit();
                {
                    var enc = try cb.beginComputeEncoderConcurrent();
                    errdefer enc.end();
                    try s.encodeIngestSingleToken(&enc, tok);
                    enc.end();
                }
                try cb.commit();
                cmds[i] = cb;
            }
            for (sessions, 0..) |*s, i| {
                if (cmds[i]) |*cb| {
                    const sample = try cb.wait(null, "vanilla_conc_decode");
                    cb.deinit();
                    cmds[i] = null;
                    s.gpu_stats.decode_command_buffers += 1;
                    s.gpu_stats.total_dispatches += sample.dispatch_count;
                    s.gpu_stats.decode_gpu_ns += sample.gpu_duration_ns;
                    s.gpu_stats.total_host_submit_ns += sample.host_submit_to_complete_ns;
                }
            }
            const now = metal.profiler.hostTimeNs();
            if (step_idx > 0) {
                itls[step_idx - 1] = now -| prev_step_ns;
            }
            prev_step_ns = now;
        }
        const t_dec_end = metal.profiler.hostTimeNs();

        var total_splitk: u64 = 0;
        for (sessions) |*s| {
            total_splitk += s.gpu_stats.splitk_sdpa_dispatches;
        }

        const prefill_ns = t_pre_end -| t_pre_start;
        const decode_ns = t_dec_end -| t_dec_start;
        const decode_s = @as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9;
        const total_emitted = @as(f64, @floatFromInt(concurrency * GEN_TOKENS));
        const agg_tok_s = total_emitted / decode_s;

        row = .{
            .scale = spec.label,
            .arm = "vanilla_splitk_kv_i8",
            .model_name = spec.vanilla_name,
            .quant = "i8-nax16",
            .kv_quant = "i8",
            .sparse_recall_k = 0,
            .concurrency = concurrency,
            .max_seq = LONGCTX_CONC_MAX_SEQ,
            .prompt_len = LONGCTX_CONC_PROMPT_LEN,
            .output_len = GEN_TOKENS,
            .prefill_wall_ms = nsToMs(prefill_ns),
            .decode_wall_ms = nsToMs(decode_ns),
            .aggregate_decode_tok_s = agg_tok_s,
            .per_request_decode_tok_s = agg_tok_s / @as(f64, @floatFromInt(concurrency)),
            .itl_p50_ms = nsToMs(try computePercentile(allocator, itls, 50, 100)),
            .itl_p95_ms = nsToMs(try computePercentile(allocator, itls, 95, 100)),
            .splitk_sdpa_dispatches = total_splitk,
            .lower_encoder_decode_dispatches = 0,
            .total_kv_logical_bytes = total_kv_log,
            .total_kv_allocated_bytes = total_kv_alloc,
            .weights_allocated_bytes = weights.buf.allocated_bytes,
            .lower_release_freed_bytes = 0,
            .driver_allocated_bytes = driver_bytes,
            .driver_allocated_gib = @as(f64, @floatFromInt(driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
            .live_buffers_after_teardown = 0,
        };
    }

    row.live_buffers_after_teardown = device.accounting.live_buffer_count -| live_before;
    if (row.live_buffers_after_teardown != 0) return error.BufferLeakDetected;
    return row;
}

fn runLongCtxPhotonConcurrency(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: *const Int8KernelLib,
    reader: *const model.CheckpointReader,
    spec: ScaleSpec,
    sparse_k: u32,
    concurrency: usize,
    prompt_pool: []const u32,
) !LongCtxConcurrencyRow {
    const live_before = device.accounting.live_buffer_count;
    var row: LongCtxConcurrencyRow = undefined;

    {
        var weights = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, reader, .{
            .precision = .i8_row_f16,
        });
        defer weights.deinit();

        const queues = try allocator.alloc(metal.CommandQueue, concurrency);
        var q_init: usize = 0;
        defer {
            for (queues[0..q_init]) |*q| q.deinit();
            allocator.free(queues);
        }
        for (queues) |*q| {
            q.* = try device.createCommandQueue();
            q_init += 1;
        }

        const sessions = try allocator.alloc(MetalSession, concurrency);
        var s_init: usize = 0;
        defer {
            for (sessions[0..s_init]) |*s| s.deinit();
            allocator.free(sessions);
        }
        for (sessions) |*s| {
            s.* = try MetalSession.initWithKvPrecision(
                allocator,
                device,
                kernels,
                int8,
                &weights,
                .{
                    .mode = .rec_gen,
                    .max_context_tokens = LONGCTX_CONC_MAX_SEQ,
                    .ignore_eos = true,
                    .retain_encoder_for_multiturn = true,
                    .sparse_recall_top_k_override = sparse_k,
                    .sampling = .{ .mode = .greedy },
                },
                .i8,
            );
            s_init += 1;
        }

        const t_pre_start = metal.profiler.hostTimeNs();
        for (sessions, 0..) |*s, i| {
            const off = (i * 512) % (prompt_pool.len - LONGCTX_CONC_PROMPT_LEN);
            try s.prefill(prompt_pool[off .. off + LONGCTX_CONC_PROMPT_LEN]);
        }
        const t_pre_end = metal.profiler.hostTimeNs();

        // Release lower encoders across all c sessions + shared lower weights once all prefills finish.
        var freed_total: u64 = 0;
        for (sessions, 0..) |*s, i| {
            if (i + 1 < concurrency) {
                const r = s.releaseLowerEncoders();
                freed_total += r.totalAllocatedBytesReleased();
            } else {
                const r = s.releaseLowerEncodersAndWeights(&weights);
                freed_total += r.totalAllocatedBytesReleased();
            }
        }

        var total_kv_log: u64 = 0;
        var total_kv_alloc: u64 = 0;
        for (sessions) |*s| {
            const mem = s.memoryReport();
            total_kv_log += mem.enc_kv_logical_bytes + mem.dec_kv_logical_bytes + s.indexerKvLogicalBytes();
            total_kv_alloc += mem.enc_kv_allocated_bytes + mem.dec_kv_allocated_bytes + s.indexerKvAllocatedBytes();
        }
        const driver_bytes = device.driverCurrentAllocatedBytes();
        const weights_alloc = sessions[0].memoryReport().weights_allocated_bytes;

        const itls = try allocator.alloc(u64, GEN_TOKENS - 1);
        defer allocator.free(itls);
        const AsyncSlot = struct {
            cmd: ?metal.CommandBuffer = null,
            label: []const u8 = "decode",
            dispatches: u32 = 0,
        };
        const slots = try allocator.alloc(AsyncSlot, concurrency);
        defer {
            for (slots) |*sl| {
                if (sl.cmd) |*cb| cb.deinit();
            }
            allocator.free(slots);
        }
        for (slots) |*sl| sl.* = .{};

        const t_dec_start = metal.profiler.hostTimeNs();
        var prev_step_ns = t_dec_start;
        for (0..GEN_TOKENS) |step_idx| {
            for (sessions, 0..) |*s, i| {
                const prep = try s.beginDecodeStep();
                if (prep.needs_gpu) {
                    var cb = try queues[i].beginCommandBuffer();
                    errdefer cb.deinit();
                    {
                        var enc = try cb.beginComputeEncoderConcurrent();
                        errdefer enc.end();
                        const enc_res = try s.encodePreparedDecodeStep(&cb, &enc, prep);
                        slots[i].label = enc_res.label;
                        slots[i].dispatches = enc_res.dispatches;
                        enc.end();
                    }
                    try cb.commit();
                    slots[i].cmd = cb;
                }
            }
            for (sessions, 0..) |*s, i| {
                if (slots[i].cmd) |*cb| {
                    const sample = try cb.wait(null, slots[i].label);
                    cb.deinit();
                    slots[i].cmd = null;
                    s.recordBatchedDecodeTiming(slots[i].dispatches, sample, 1);
                }
            }
            const now = metal.profiler.hostTimeNs();
            if (step_idx > 0) {
                itls[step_idx - 1] = now -| prev_step_ns;
            }
            prev_step_ns = now;
        }
        const t_dec_end = metal.profiler.hostTimeNs();

        var total_splitk: u64 = 0;
        var total_lower: u64 = 0;
        for (sessions) |*s| {
            total_splitk += s.gpu_stats.splitk_sdpa_dispatches;
            total_lower += s.gpu_stats.lower_encoder_decode_dispatches;
        }
        if (total_lower != 0) return error.UnexpectedLowerEncoderDispatch;

        const prefill_ns = t_pre_end -| t_pre_start;
        const decode_ns = t_dec_end -| t_dec_start;
        const decode_s = @as(f64, @floatFromInt(@max(decode_ns, 1))) * 1e-9;
        const total_emitted = @as(f64, @floatFromInt(concurrency * GEN_TOKENS));
        const agg_tok_s = total_emitted / decode_s;

        row = .{
            .scale = spec.label,
            .arm = if (sparse_k == 0) "photon_recgen_k0" else "photon_recgen_k4",
            .model_name = spec.photon_name,
            .quant = "i8-nax16",
            .kv_quant = "i8",
            .sparse_recall_k = sparse_k,
            .concurrency = concurrency,
            .max_seq = LONGCTX_CONC_MAX_SEQ,
            .prompt_len = LONGCTX_CONC_PROMPT_LEN,
            .output_len = GEN_TOKENS,
            .prefill_wall_ms = nsToMs(prefill_ns),
            .decode_wall_ms = nsToMs(decode_ns),
            .aggregate_decode_tok_s = agg_tok_s,
            .per_request_decode_tok_s = agg_tok_s / @as(f64, @floatFromInt(concurrency)),
            .itl_p50_ms = nsToMs(try computePercentile(allocator, itls, 50, 100)),
            .itl_p95_ms = nsToMs(try computePercentile(allocator, itls, 95, 100)),
            .splitk_sdpa_dispatches = total_splitk,
            .lower_encoder_decode_dispatches = total_lower,
            .total_kv_logical_bytes = total_kv_log,
            .total_kv_allocated_bytes = total_kv_alloc,
            .weights_allocated_bytes = weights_alloc,
            .lower_release_freed_bytes = freed_total,
            .driver_allocated_bytes = driver_bytes,
            .driver_allocated_gib = @as(f64, @floatFromInt(driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
            .live_buffers_after_teardown = 0,
        };
    }

    row.live_buffers_after_teardown = device.accounting.live_buffer_count -| live_before;
    if (row.live_buffers_after_teardown != 0) return error.BufferLeakDetected;
    return row;
}

pub fn runLongCtx(allocator: std.mem.Allocator, io: std.Io, opts: LongCtxOptions) !void {
    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    std.debug.print("=== Refract Tier 1: Shared Split-K FlashDecoding + Fair 8K -> 64K Long-Context Suite ===\n", .{});
    std.debug.print("device={s} apple_family=Apple{d} metal4={} nax_w8a16={} working_set={d} MiB max_buf={d} MiB\n", .{
        device.info.name(),
        device.info.highest_apple_family,
        device.info.supports_metal4,
        int8.hasNaxF16(),
        device.info.recommended_max_working_set_size / (1024 * 1024),
        device.info.max_buffer_length / (1024 * 1024),
    });
    std.debug.print("optimize={s} metal_std={s} zig={s} splitk_min_kv={d} splitk_max_splits={d} gen={d} max_ctx={d} scale_filter={s}\n\n", .{
        @tagName(builtin.mode),
        build_options.metal_std,
        builtin.zig_version_string,
        metal.SPLITK_MIN_KV_LEN,
        metal.SPLITK_MAX_SPLITS,
        GEN_TOKENS,
        opts.max_ctx,
        opts.scale_filter,
    });

    const num_threads = conversion.teacher.defaultThreadCount(16);
    const pool_len = @max(opts.max_ctx + 4096, 70000);

    var parity_rows: std.ArrayList(ParityGateResult) = .empty;
    defer parity_rows.deinit(allocator);
    var speed_rows: std.ArrayList(SpeedMemoryRow) = .empty;
    defer speed_rows.deinit(allocator);
    var conc_rows: std.ArrayList(LongCtxConcurrencyRow) = .empty;
    defer conc_rows.deinit(allocator);

    // -----------------------------------------------------------------------
    // Step 1: Split-K-Active Vanilla FP32 CPU vs Metal Parity Gate (prompt=520 >= 512)
    // -----------------------------------------------------------------------
    std.debug.print("--- [1/3] Mandatory Split-K-Active Vanilla FP32 CPU vs Metal Parity Gate (prompt={d}, tol <= {e:.1}, {d} tokens) ---\n", .{
        LONGCTX_PARITY_PROMPT_LEN,
        PARITY_TOL,
        PARITY_DECODE_TOKENS,
    });
    for (ALL_SCALES) |spec| {
        if (!scaleSelected(opts.scale_filter, spec)) continue;
        var p_hf_dir = try std.Io.Dir.cwd().openDir(io, spec.hf_dir, .{});
        defer p_hf_dir.close(io);
        var p_tok = try model.BpeTokenizer.openFile(allocator, p_hf_dir, io, "tokenizer.json");
        defer p_tok.deinit();
        const p_val = try conversion.loadWikiTextSplitParallel(allocator, io, VAL_CORPUS_DIR, "val_", &p_tok, num_threads);
        defer allocator.free(p_val);
        const p_pool = try buildTiledPromptPool(allocator, p_val, LONGCTX_PARITY_PROMPT_LEN + 64);
        defer allocator.free(p_pool);

        const res = try vanilla_metal.verifyCpuVsMetalParity(
            allocator,
            io,
            &device,
            &kernels,
            spec.vanilla_name,
            spec.hf_dir,
            p_pool[0..LONGCTX_PARITY_PROMPT_LEN],
            PARITY_DECODE_TOKENS,
            PARITY_TOL,
        );
        try parity_rows.append(allocator, res);
        std.debug.print("  {s:14}: prompt={d} prefill_err={e:.3} decode_err={e:.3} overall={e:.3} tokens={d}/{d} splitk={d} leaks={d} => {s}\n", .{
            res.model_name,
            res.prompt_tokens,
            res.prefill_max_abs_diff,
            res.decode_max_abs_diff,
            res.overall_max_abs_diff,
            res.tokens_matched,
            res.decode_tokens,
            res.splitk_sdpa_dispatches,
            res.live_buffers_after_teardown,
            if (res.passed and res.splitk_sdpa_dispatches > 0) "PASS" else "FAIL",
        });
        if (!res.passed or res.splitk_sdpa_dispatches == 0) {
            std.debug.print("FATAL: Split-K-active Vanilla FP32 parity gate FAILED on {s}!\n", .{res.model_name});
            return error.ParityGateFailed;
        }
    }

    if (opts.parity_only) {
        std.debug.print("\nSplit-K parity gate PASSED for all selected scales (live_buffers={d}).\n", .{device.accounting.live_buffer_count});
        return;
    }

    // -----------------------------------------------------------------------
    // Step 2: Fair 64 -> 64K Hardware Speed & Memory Scaling Sweep (i8-nax16 + kv-i8)
    // -----------------------------------------------------------------------
    std.debug.print("\n--- [2/3] Fair 64 -> {d} Long-Context Speed & Memory Sweep (Split-K FlashDecoding, i8-nax16 + kv-i8, gen={d}) ---\n", .{
        opts.max_ctx,
        GEN_TOKENS,
    });
    std.debug.print("Note: >8K exceeds SmolLM2's native 8K RoPE window (SmolLM3-3B is native 64K); sweep measures hardware speed & memory scaling.\n", .{});

    for (ALL_SCALES) |spec| {
        if (!scaleSelected(opts.scale_filter, spec)) continue;
        std.debug.print("\n================ Scale {s}: {s} (Split-K) vs {s} ================\n", .{
            spec.label,
            spec.vanilla_name,
            spec.photon_name,
        });

        var s_hf_dir = try std.Io.Dir.cwd().openDir(io, spec.hf_dir, .{});
        defer s_hf_dir.close(io);
        var s_tok = try model.BpeTokenizer.openFile(allocator, s_hf_dir, io, "tokenizer.json");
        defer s_tok.deinit();
        const s_val = try conversion.loadWikiTextSplitParallel(allocator, io, VAL_CORPUS_DIR, "val_", &s_tok, num_threads);
        defer allocator.free(s_val);
        const prompt_pool = try buildTiledPromptPool(allocator, s_val, pool_len);
        defer allocator.free(prompt_pool);

        // 2a. Vanilla SmolLM2 (i8-nax16 + kv-i8 + Split-K FlashDecoding)
        const live_v_before = device.accounting.live_buffer_count;
        {
            var vw = try VanillaMetalWeights.uploadFromDir(allocator, io, &device, spec.hf_dir, .i8_row_f16);
            defer vw.deinit();

            // Warmup GPU clocks & Split-K pipelines
            {
                var ws = try VanillaMetalSession.init(allocator, &device, &kernels, &int8, &vw, 1024, .i8, .{ .mode = .greedy });
                defer ws.deinit();
                try ws.prefill(prompt_pool[0..520]);
                for (0..8) |_| _ = try ws.stepToken();
            }

            for (LONGCTX_PROMPT_LENGTHS) |plen| {
                if (plen > opts.max_ctx) continue;
                const mseq = longCtxMaxSeqFor(plen);
                var row = try runVanillaSpeedRow(allocator, &device, &kernels, &int8, &vw, spec, .i8, mseq, prompt_pool[0..plen]);
                row.arm = "vanilla_splitk_kv_i8";
                try speed_rows.append(allocator, row);
                std.debug.print("  {s:16} ctx={d:5} (max={d:5}): pre={d:7.1} tok/s ({d:8.2}ms) ttft={d:8.2}ms dec={d:6.1} tok/s itl={d:.2}/{d:.2}ms kv={d:7.2}MB drv={d:7.1}MB splitk={d}\n", .{
                    "vanilla_splitk",
                    row.prompt_len,
                    row.max_seq,
                    row.prefill_tok_s,
                    row.prefill_ms,
                    row.ttft_ms,
                    row.decode_tok_s,
                    row.itl_p50_ms,
                    row.itl_p95_ms,
                    bytesToMb(row.kv_allocated_bytes),
                    row.driver_allocated_mb,
                    row.splitk_sdpa_dispatches,
                });
            }
        }
        if (device.accounting.live_buffer_count != live_v_before) return error.BufferLeakDetected;

        // 2b. SmolPHOTON (RecGen, --release-lower-encoders, i8-nax16 + kv-i8, K=0 & K=4)
        var reader = try model.CheckpointReader.openFile(allocator, std.Io.Dir.cwd(), io, spec.photon_ckpt);
        defer reader.deinit();

        // Warmup GPU clocks & shaders for PHOTON
        {
            var pw = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
                .precision = .i8_row_f16,
            });
            defer pw.deinit();
            var ps = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &pw, .{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .ignore_eos = true,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = 0,
                .sampling = .{ .mode = .greedy },
            }, .i8);
            defer ps.deinit();
            try ps.prefill(prompt_pool[0..64]);
            _ = ps.releaseLowerEncodersAndWeights(&pw);
            for (0..8) |_| _ = try ps.stepToken();
        }

        for ([_]u32{ 0, 4 }) |k_val| {
            for (LONGCTX_PROMPT_LENGTHS) |plen| {
                if (plen > opts.max_ctx) continue;
                const mseq = longCtxMaxSeqFor(plen);
                const row = try runPhotonSpeedRow(allocator, &device, &kernels, &int8, &reader, spec, k_val, mseq, prompt_pool[0..plen]);
                try speed_rows.append(allocator, row);
                std.debug.print("  {s:16} ctx={d:5} (max={d:5}): pre={d:7.1} tok/s ({d:8.2}ms) ttft={d:8.2}ms dec={d:6.1} tok/s itl={d:.2}/{d:.2}ms kv={d:7.2}MB drv={d:7.1}MB splitk={d} mat={d}\n", .{
                    row.arm,
                    row.prompt_len,
                    row.max_seq,
                    row.prefill_tok_s,
                    row.prefill_ms,
                    row.ttft_ms,
                    row.decode_tok_s,
                    row.itl_p50_ms,
                    row.itl_p95_ms,
                    bytesToMb(row.kv_allocated_bytes),
                    row.driver_allocated_mb,
                    row.splitk_sdpa_dispatches,
                    row.recall_materializations,
                });
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 3: Long-Context Multi-Session Concurrency (c = 1, 2, 4, 8 at ctx = 8,192)
    // -----------------------------------------------------------------------
    if (!opts.skip_concurrency) {
        std.debug.print("\n--- [3/3] Long-Context Multi-Session Concurrency (c = 1, 2, 4, 8 at ctx={d}, prompt={d}, gen={d}, i8-nax16 + kv-i8) ---\n", .{
            LONGCTX_CONC_MAX_SEQ,
            LONGCTX_CONC_PROMPT_LEN,
            GEN_TOKENS,
        });
        for (ALL_SCALES) |spec| {
            if (!scaleSelected(opts.scale_filter, spec)) continue;
            // When running --scale all, run concurrency on 360M and 1.7B (primary memory/throughput targets).
            if (std.mem.eql(u8, opts.scale_filter, "all") and std.mem.eql(u8, spec.id, "135m")) continue;

            std.debug.print("\n================ Concurrency Scale {s} (ctx=8,192) ================\n", .{spec.label});

            var c_hf_dir = try std.Io.Dir.cwd().openDir(io, spec.hf_dir, .{});
            defer c_hf_dir.close(io);
            var c_tok = try model.BpeTokenizer.openFile(allocator, c_hf_dir, io, "tokenizer.json");
            defer c_tok.deinit();
            const c_val = try conversion.loadWikiTextSplitParallel(allocator, io, VAL_CORPUS_DIR, "val_", &c_tok, num_threads);
            defer allocator.free(c_val);
            const prompt_pool = try buildTiledPromptPool(allocator, c_val, LONGCTX_CONC_MAX_SEQ + 4096);
            defer allocator.free(prompt_pool);

            // Vanilla concurrency
            const live_vc_before = device.accounting.live_buffer_count;
            {
                var vw = try VanillaMetalWeights.uploadFromDir(allocator, io, &device, spec.hf_dir, .i8_row_f16);
                defer vw.deinit();

                for (LONGCTX_CONC_LEVELS) |c| {
                    const row = try runLongCtxVanillaConcurrency(allocator, &device, &kernels, &int8, &vw, spec, c, prompt_pool);
                    try conc_rows.append(allocator, row);
                    std.debug.print("  {s:20} c={d}: agg={d:7.1} tok/s per_req={d:6.1} tok/s itl={d:.2}/{d:.2}ms kv={d:7.2}MB drv={d:5.2}GiB splitk={d}\n", .{
                        row.arm,
                        row.concurrency,
                        row.aggregate_decode_tok_s,
                        row.per_request_decode_tok_s,
                        row.itl_p50_ms,
                        row.itl_p95_ms,
                        bytesToMb(row.total_kv_allocated_bytes),
                        row.driver_allocated_gib,
                        row.splitk_sdpa_dispatches,
                    });
                }
            }
            if (device.accounting.live_buffer_count != live_vc_before) return error.BufferLeakDetected;

            // PHOTON concurrency (K=0 and K=4)
            var reader = try model.CheckpointReader.openFile(allocator, std.Io.Dir.cwd(), io, spec.photon_ckpt);
            defer reader.deinit();

            for ([_]u32{ 0, 4 }) |k_val| {
                for (LONGCTX_CONC_LEVELS) |c| {
                    const row = try runLongCtxPhotonConcurrency(allocator, &device, &kernels, &int8, &reader, spec, k_val, c, prompt_pool);
                    try conc_rows.append(allocator, row);
                    std.debug.print("  {s:20} c={d}: agg={d:7.1} tok/s per_req={d:6.1} tok/s itl={d:.2}/{d:.2}ms kv={d:7.2}MB drv={d:5.2}GiB splitk={d} lower={d}\n", .{
                        row.arm,
                        row.concurrency,
                        row.aggregate_decode_tok_s,
                        row.per_request_decode_tok_s,
                        row.itl_p50_ms,
                        row.itl_p95_ms,
                        bytesToMb(row.total_kv_allocated_bytes),
                        row.driver_allocated_gib,
                        row.splitk_sdpa_dispatches,
                        row.lower_encoder_decode_dispatches,
                    });
                }
            }
        }
    }

    if (device.accounting.live_buffer_count != 0) {
        std.debug.print("FATAL: live_buffer_count = {d} != 0 at teardown!\n", .{device.accounting.live_buffer_count});
        return error.BufferLeakDetected;
    }
    std.debug.print("\nTeardown verified: live_buffer_count = {d}\n", .{device.accounting.live_buffer_count});

    if (opts.json_out_path) |path| {
        const JsonPayload = struct {
            benchmark_kind: []const u8,
            is_synthetic_fixture: bool,
            refract_version: []const u8,
            metal_std: []const u8,
            optimize_mode: []const u8,
            zig_version: []const u8,
            device_name: []const u8,
            highest_apple_family: u32,
            recommended_max_working_set_bytes: u64,
            max_buffer_length_bytes: u64,
            supports_metal4: bool,
            supports_nax_w8a16: bool,
            splitk_min_kv_len: usize,
            splitk_max_splits: usize,
            gen_tokens: usize,
            parity_tolerance: f64,
            parity_gate: []const ParityGateResult,
            context_sweep: []const SpeedMemoryRow,
            concurrency_sweep: []const LongCtxConcurrencyRow,
            live_buffers_at_teardown: usize,
        };

        const payload = JsonPayload{
            .benchmark_kind = "m5_max_longctx_splitk",
            .is_synthetic_fixture = false,
            .refract_version = build_options.refract_version,
            .metal_std = build_options.metal_std,
            .optimize_mode = @tagName(builtin.mode),
            .zig_version = builtin.zig_version_string,
            .device_name = device.info.name(),
            .highest_apple_family = device.info.highest_apple_family,
            .recommended_max_working_set_bytes = device.info.recommended_max_working_set_size,
            .max_buffer_length_bytes = device.info.max_buffer_length,
            .supports_metal4 = device.info.supports_metal4,
            .supports_nax_w8a16 = int8.hasNaxF16(),
            .splitk_min_kv_len = metal.SPLITK_MIN_KV_LEN,
            .splitk_max_splits = metal.SPLITK_MAX_SPLITS,
            .gen_tokens = GEN_TOKENS,
            .parity_tolerance = PARITY_TOL,
            .parity_gate = parity_rows.items,
            .context_sweep = speed_rows.items,
            .concurrency_sweep = conc_rows.items,
            .live_buffers_at_teardown = device.accounting.live_buffer_count,
        };

        const json_bytes = try std.json.Stringify.valueAlloc(allocator, payload, .{ .whitespace = .indent_2 });
        defer allocator.free(json_bytes);

        if (std.fs.path.dirname(path)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json_bytes });
        std.debug.print("Wrote JSON results to {s} ({d} bytes).\n", .{ path, json_bytes.len });
    }
}
