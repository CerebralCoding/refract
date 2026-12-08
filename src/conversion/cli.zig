const std = @import("std");
const Io = std.Io;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const calibrate = conversion.calibrate;
const metal_distill = conversion.metal_distill;

const Backend = enum {
    metal,
    cpu,

    fn parse(text: []const u8) ?Backend {
        if (std.mem.eql(u8, text, "metal")) return .metal;
        if (std.mem.eql(u8, text, "cpu")) return .cpu;
        return null;
    }

    fn name(self: Backend) []const u8 {
        return switch (self) {
            .metal => "metal",
            .cpu => "cpu",
        };
    }
};

const CliOptions = struct {
    backend: Backend = .metal,
    train_precision: metal_distill.TrainPrecision = .bf16_nax,
    resume_path: ?[]const u8 = null,
    hf_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M",
    corpus_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2",
    val_corpus_dir: ?[]const u8 = null,
    out_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/models",
    out_name: ?[]const u8 = null,
    preset: conv_init.ConversionPreset = .auto,
    seq_len: usize = 128,
    eval_seq_len: usize = 64,
    batch_size: usize = 16,
    train_windows_cap: usize = 0, // 0 = unlimited on metal, defaults to 256 on cpu
    eval_windows_cap: usize = 32,
    phase1_steps: usize = 200,
    phase1_steps_explicit: bool = false,
    phase2_steps: usize = 800,
    phase2_full: bool = true,
    unfreeze_vocab: bool = false,
    run_alpha0: bool = false,
    adapter_lr: f32 = 3e-3,
    phase2_lr: f32 = 6e-4,
    backbone_lr_scale: f32 = 0.2,
    vocab_lr_scale: f32 = 0.15,
    lambda_ce: f32 = 0.5,
    lambda_kl: f32 = 0.5,
    distill_temp: f32 = 2.0,
    alpha: f32 = 0.25,
    log_every: usize = 0,
    eval_every: usize = 0,
    gen_tokens: usize = 48,
    drift_tokens: usize = 32,
    threads: usize = 0,
    seed: u64 = 42,
    prompt: []const u8 = "The history of science is",
    bench_speedup: bool = false,
    bench_only: bool = false,
    fetch_wikitext_pages: usize = 0,
    fetch_fineweb_pages: usize = 0,
    fetch_only: bool = false,
};

fn parseArgs(args: []const []const u8) !?CliOptions {
    var opts = CliOptions{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return null;
        } else if (std.mem.eql(u8, arg, "--backend")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.backend = Backend.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--train-precision")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.train_precision = metal_distill.TrainPrecision.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--resume")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.resume_path = args[i];
        } else if (std.mem.eql(u8, arg, "--hf-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.hf_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--corpus-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.corpus_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--val-corpus-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.val_corpus_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--out-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--out-name")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.out_name = args[i];
        } else if (std.mem.eql(u8, arg, "--preset")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.preset = conv_init.ConversionPreset.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--eval-seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.eval_seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--batch") or std.mem.eql(u8, arg, "--batch-size")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.batch_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--train-windows")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.train_windows_cap = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--eval-windows")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.eval_windows_cap = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--phase1-steps") or std.mem.eql(u8, arg, "--arm-b-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase1_steps = try std.fmt.parseInt(usize, args[i], 10);
            opts.phase1_steps_explicit = true;
        } else if (std.mem.eql(u8, arg, "--phase2-steps") or std.mem.eql(u8, arg, "--arm-c-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--phase2-selective")) {
            opts.phase2_full = false;
        } else if (std.mem.eql(u8, arg, "--phase2-full")) {
            opts.phase2_full = true;
        } else if (std.mem.eql(u8, arg, "--unfreeze-vocab")) {
            opts.unfreeze_vocab = true;
        } else if (std.mem.eql(u8, arg, "--run-alpha0")) {
            opts.run_alpha0 = true;
        } else if (std.mem.eql(u8, arg, "--adapter-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.adapter_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--phase2-lr") or std.mem.eql(u8, arg, "--arm-c-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--backbone-lr-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.backbone_lr_scale = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--vocab-lr-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.vocab_lr_scale = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--lambda-ce")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lambda_ce = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--lambda-kl")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lambda_kl = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--temp")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.distill_temp = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--alpha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.alpha = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.log_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.eval_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--gen-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.gen_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--drift-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.drift_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.prompt = args[i];
        } else if (std.mem.eql(u8, arg, "--bench-speedup")) {
            opts.bench_speedup = true;
        } else if (std.mem.eql(u8, arg, "--bench-only")) {
            opts.bench_speedup = true;
            opts.bench_only = true;
        } else if (std.mem.eql(u8, arg, "--fetch-wikitext-pages")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.fetch_wikitext_pages = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--fetch-fineweb-pages")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.fetch_fineweb_pages = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--fetch-only")) {
            opts.fetch_only = true;
        } else {
            return error.InvalidArguments;
        }
    }
    if (opts.seq_len < 16 or opts.seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.eval_seq_len < 16 or opts.eval_seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.batch_size == 0) return error.InvalidArguments;
    if (opts.resume_path != null and !opts.phase1_steps_explicit) {
        opts.phase1_steps = 0;
    }
    return opts;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const rc = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (rc != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn formatSec(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-9;
}

fn printEscaped(out: *Io.Writer, text: []const u8) !void {
    for (text) |b| {
        if (b == '\n') {
            try out.writeAll("\\n");
        } else if (b == '\r') {
            try out.writeAll("\\r");
        } else if (b == '\t') {
            try out.writeAll("\\t");
        } else if (b >= 0x20 and b <= 0x7e) {
            try out.writeByte(b);
        } else {
            try out.print("\\x{x:0>2}", .{b});
        }
    }
}

/// Computes max absolute difference across all frozen Arm B / Phase 1 weights (`dec_embed`, `lm_head`, and all Transformer layers).
fn maxFrozenDelta(before: *const photon.PhotonWeights, after: *const photon.PhotonWeights) !f32 {
    var max_diff: f32 = 0.0;
    const sliceDiff = struct {
        fn run(a: []const f32, b: []const f32) f32 {
            var m: f32 = 0.0;
            for (a, b) |x, y| {
                const d = @abs(x - y);
                if (d > m) m = d;
            }
            return m;
        }
    }.run;

    max_diff = @max(max_diff, sliceDiff(try before.dec_embed.asSliceConst(f32), try after.dec_embed.asSliceConst(f32)));
    max_diff = @max(max_diff, sliceDiff(try before.lm_head.asSliceConst(f32), try after.lm_head.asSliceConst(f32)));

    for (before.levels, after.levels) |*bl, *al| {
        for (bl.encoder.layers, al.encoder.layers) |*b_lay, *a_lay| {
            max_diff = @max(max_diff, sliceDiff(try b_lay.attn_norm.asSliceConst(f32), try a_lay.attn_norm.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_q.asSliceConst(f32), try a_lay.w_q.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_k.asSliceConst(f32), try a_lay.w_k.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_v.asSliceConst(f32), try a_lay.w_v.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_o.asSliceConst(f32), try a_lay.w_o.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.ffn_norm.asSliceConst(f32), try a_lay.ffn_norm.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_gate.asSliceConst(f32), try a_lay.w_gate.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_up.asSliceConst(f32), try a_lay.w_up.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_down.asSliceConst(f32), try a_lay.w_down.asSliceConst(f32)));
        }
        for (bl.decoder.layers, al.decoder.layers) |*b_lay, *a_lay| {
            max_diff = @max(max_diff, sliceDiff(try b_lay.attn_norm.asSliceConst(f32), try a_lay.attn_norm.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_q.asSliceConst(f32), try a_lay.w_q.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_k.asSliceConst(f32), try a_lay.w_k.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_v.asSliceConst(f32), try a_lay.w_v.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_o.asSliceConst(f32), try a_lay.w_o.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.ffn_norm.asSliceConst(f32), try a_lay.ffn_norm.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_gate.asSliceConst(f32), try a_lay.w_gate.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_up.asSliceConst(f32), try a_lay.w_up.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_down.asSliceConst(f32), try a_lay.w_down.asSliceConst(f32)));
        }
    }
    return max_diff;
}

fn configsCompatible(a: photon.PhotonConfig, b: photon.PhotonConfig) bool {
    if (a.vocab_size != b.vocab_size or
        a.d_0_enc != b.d_0_enc or
        a.d_model != b.d_model or
        a.d0Dec() != b.d0Dec() or
        a.d_ff != b.d_ff or
        a.n_heads != b.n_heads or
        a.n_kv_heads != b.n_kv_heads or
        a.head_dim != b.head_dim or
        a.n_layers != b.n_layers or
        a.num_levels != b.num_levels or
        a.start_latent_mode != b.start_latent_mode)
    {
        return false;
    }
    for (0..a.num_levels) |lvl| {
        if (a.chunk_sizes[lvl] != b.chunk_sizes[lvl] or
            a.prefix_lens[lvl] != b.prefix_lens[lvl] or
            a.chunkerTypeAt(lvl) != b.chunkerTypeAt(lvl))
        {
            return false;
        }
    }
    return true;
}

/// Benchmarks exact 1-step CPU vs Metal FP32 GPU vs Metal BF16-NAX GPU forward+backward throughput on the loaded student & teacher.
fn runGpuVsCpuSpeedupBench(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    train_kernels: *const metal.TrainKernelLib,
    photon_kernels: *const metal.PhotonKernelLib,
    t_weights: *const teacher.TeacherWeights,
    weights: *const photon.PhotonWeights,
    mask: *const calibrate.TrainableMask,
    batch_windows: []const []const u32,
    distill_cfg: calibrate.DistillLossConfig,
    num_threads: usize,
    out: *Io.Writer,
) !void {
    const batch_size = batch_windows.len;
    const seq_len = batch_windows[0].len;
    const targets_per_step = batch_size * (seq_len - 1);
    const inv_b: f32 = 1.0 / @as(f32, @floatFromInt(batch_size));

    try out.print("\n[Speedup Benchmark] Measuring exact 1-step CPU ({d} threads) vs Metal FP32 vs Metal BF16-NAX ({s}) on {d} params (B={d}, T={d}, {d} targets/step, trainable={d})...\n", .{
        num_threads,
        device.info.name(),
        weights.totalParams(),
        batch_size,
        seq_len,
        targets_per_step,
        mask.countTrainableParams(weights),
    });
    try out.flush();

    // 1. Metal FP32 GPU 1-step (1 warmup + 2 timed steps averaged)
    var fp32_ce_ms: f64 = 0.0;
    var fp32_full_ms: f64 = 0.0;
    var fp32_ce_nll: f64 = 0.0;
    var fp32_full_nll: f64 = 0.0;
    var fp32_full_kl: f64 = 0.0;
    {
        var t_f32 = try metal_distill.MetalTeacherRunner.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, t_weights, .f32);
        defer t_f32.deinit();
        var eng_f32 = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, .f32);
        defer eng_f32.deinit();
        try eng_f32.uploadWeights(weights);
        eng_f32.params.zeroAllGrads();

        // Warmup
        _ = try eng_f32.forwardBackwardBatchDistill(batch_windows, mask, .none, distill_cfg, inv_b, true);
        const tw_warm = try t_f32.forwardBatchLogits(batch_windows);
        _ = try eng_f32.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_logits = tw_warm.slice }, distill_cfg, inv_b, true);

        const n_reps: usize = 2;
        var ce_ns_total: u64 = 0;
        for (0..n_reps) |_| {
            eng_f32.params.zeroAllGrads();
            const t0 = nowNs();
            const r = try eng_f32.forwardBackwardBatchDistill(batch_windows, mask, .none, distill_cfg, inv_b, true);
            ce_ns_total += nowNs() -| t0;
            fp32_ce_nll = r.token_nll;
        }
        fp32_ce_ms = (@as(f64, @floatFromInt(ce_ns_total)) / @as(f64, @floatFromInt(n_reps))) * 1e-6;

        var full_ns_total: u64 = 0;
        for (0..n_reps) |_| {
            eng_f32.params.zeroAllGrads();
            const t0 = nowNs();
            const tl = try t_f32.forwardBatchLogits(batch_windows);
            const r = try eng_f32.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_logits = tl.slice }, distill_cfg, inv_b, true);
            full_ns_total += nowNs() -| t0;
            fp32_full_nll = r.token_nll;
            fp32_full_kl = r.kl_loss;
        }
        fp32_full_ms = (@as(f64, @floatFromInt(full_ns_total)) / @as(f64, @floatFromInt(n_reps))) * 1e-6;
    }

    // 2. Metal BF16-NAX GPU 1-step (when Apple10 + Metal4 + BF16 available)
    var has_nax_bench = false;
    var nax_ce_ms: f64 = 0.0;
    var nax_full_ms: f64 = 0.0;
    var nax_ce_nll: f64 = 0.0;
    var nax_full_nll: f64 = 0.0;
    var nax_full_kl: f64 = 0.0;
    if (train_kernels.hasBf16Nax()) {
        has_nax_bench = true;
        var t_bf16 = try metal_distill.MetalTeacherRunner.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, t_weights, .bf16_nax);
        defer t_bf16.deinit();
        var eng_bf16 = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, .bf16_nax);
        defer eng_bf16.deinit();
        try eng_bf16.uploadWeights(weights);
        eng_bf16.params.zeroAllGrads();

        // Warmup
        _ = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .none, distill_cfg, inv_b, true);
        const tw_warm = try t_bf16.forwardBatchLogits(batch_windows);
        _ = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_logits = tw_warm.slice }, distill_cfg, inv_b, true);

        const n_reps: usize = 3;
        var ce_ns_total: u64 = 0;
        for (0..n_reps) |_| {
            eng_bf16.params.zeroAllGrads();
            const t0 = nowNs();
            const r = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .none, distill_cfg, inv_b, true);
            ce_ns_total += nowNs() -| t0;
            nax_ce_nll = r.token_nll;
        }
        nax_ce_ms = (@as(f64, @floatFromInt(ce_ns_total)) / @as(f64, @floatFromInt(n_reps))) * 1e-6;

        var full_ns_total: u64 = 0;
        for (0..n_reps) |_| {
            eng_bf16.params.zeroAllGrads();
            const t0 = nowNs();
            const tl = try t_bf16.forwardBatchLogits(batch_windows);
            const r = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_logits = tl.slice }, distill_cfg, inv_b, true);
            full_ns_total += nowNs() -| t0;
            nax_full_nll = r.token_nll;
            nax_full_kl = r.kl_loss;
        }
        nax_full_ms = (@as(f64, @floatFromInt(full_ns_total)) / @as(f64, @floatFromInt(n_reps))) * 1e-6;
    }

    // 3. Pure-CPU 1-step (multi-threaded across `batch_size` windows, identical to CPU `calibratePhoton`)
    const n_workers = @max(1, @min(num_threads, @min(16, batch_size)));
    const worker_grads = try allocator.alloc(calibrate.MaskedGrads, n_workers);
    var wg_init: usize = 0;
    defer {
        for (worker_grads[0..wg_init]) |*g| g.deinit();
        allocator.free(worker_grads);
    }
    for (0..n_workers) |t| {
        worker_grads[t] = try calibrate.MaskedGrads.allocZeroed(allocator, &weights.config, mask);
        wg_init += 1;
    }

    const CpuWorker = struct {
        allocator: std.mem.Allocator,
        weights: *const photon.PhotonWeights,
        grads: *calibrate.MaskedGrads,
        windows: []const []const u32,
        start: usize,
        end: usize,
        cfg_loss: calibrate.DistillLossConfig,
        inv_b: f32,
        nll_sum: *f64,
        err_out: *?calibrate.Error,

        fn run(ctx: @This()) void {
            var acc: f64 = 0.0;
            for (ctx.start..ctx.end) |bi| {
                const r = calibrate.photonForwardBackwardDistill(
                    ctx.allocator,
                    ctx.weights,
                    ctx.grads,
                    ctx.windows[bi],
                    null,
                    null,
                    0,
                    ctx.cfg_loss,
                    ctx.inv_b,
                ) catch |e| {
                    ctx.err_out.* = e;
                    return;
                };
                acc += r.token_nll;
            }
            ctx.nll_sum.* = acc;
        }
    };

    var w_nll: [16]f64 = @splat(0.0);
    var w_err: [16]?calibrate.Error = @splat(null);
    var handles: [16]?std.Thread = @splat(null);
    const chunk = (batch_size + n_workers - 1) / n_workers;

    const t_cpu_start = nowNs();
    for (1..n_workers) |t| {
        const start = t * chunk;
        if (start >= batch_size) break;
        const end = @min(start + chunk, batch_size);
        handles[t] = std.Thread.spawn(.{}, CpuWorker.run, .{CpuWorker{
            .allocator = allocator,
            .weights = weights,
            .grads = &worker_grads[t],
            .windows = batch_windows,
            .start = start,
            .end = end,
            .cfg_loss = distill_cfg,
            .inv_b = inv_b,
            .nll_sum = &w_nll[t],
            .err_out = &w_err[t],
        }}) catch null;
        if (handles[t] == null) {
            CpuWorker.run(.{
                .allocator = allocator,
                .weights = weights,
                .grads = &worker_grads[t],
                .windows = batch_windows,
                .start = start,
                .end = end,
                .cfg_loss = distill_cfg,
                .inv_b = inv_b,
                .nll_sum = &w_nll[t],
                .err_out = &w_err[t],
            });
        }
    }
    CpuWorker.run(.{
        .allocator = allocator,
        .weights = weights,
        .grads = &worker_grads[0],
        .windows = batch_windows,
        .start = 0,
        .end = @min(chunk, batch_size),
        .cfg_loss = distill_cfg,
        .inv_b = inv_b,
        .nll_sum = &w_nll[0],
        .err_out = &w_err[0],
    });
    for (1..n_workers) |t| {
        if (handles[t]) |h| h.join();
    }
    for (0..n_workers) |t| {
        if (w_err[t]) |e| return e;
    }
    for (1..n_workers) |t| {
        if (t * chunk < batch_size) worker_grads[0].addFrom(&worker_grads[t]);
    }
    const cpu_ns = nowNs() -| t_cpu_start;

    var cpu_nll_sum: f64 = 0.0;
    for (0..n_workers) |t| cpu_nll_sum += w_nll[t];
    const cpu_nll = cpu_nll_sum / @as(f64, @floatFromInt(batch_size));

    const cpu_ms = @as(f64, @floatFromInt(cpu_ns)) * 1e-6;
    const cpu_tps = @as(f64, @floatFromInt(targets_per_step)) / (cpu_ms * 1e-3);
    const fp32_ce_tps = @as(f64, @floatFromInt(targets_per_step)) / (fp32_ce_ms * 1e-3);
    const fp32_full_tps = @as(f64, @floatFromInt(targets_per_step)) / (fp32_full_ms * 1e-3);

    try out.print("  CPU ({d} threads, student fwd+bwd)            : {d:9.2} ms/step | {d:9.1} tok/s | nll={d:.5}\n", .{
        n_workers,
        cpu_ms,
        cpu_tps,
        cpu_nll,
    });
    try out.print("  Metal FP32 (student fwd+bwd, CE+L_rec)       : {d:9.2} ms/step | {d:9.1} tok/s | nll={d:.5} | vs_cpu={d:5.2}x | nll_diff={e:.2}\n", .{
        fp32_ce_ms,
        fp32_ce_tps,
        fp32_ce_nll,
        cpu_ms / @max(fp32_ce_ms, 1e-6),
        @abs(cpu_nll - fp32_ce_nll),
    });
    try out.print("  Metal FP32 (online teacher + full-KL + bwd)  : {d:9.2} ms/step | {d:9.1} tok/s | nll={d:.5} kl={d:.4} | vs_cpu={d:5.2}x\n", .{
        fp32_full_ms,
        fp32_full_tps,
        fp32_full_nll,
        fp32_full_kl,
        cpu_ms / @max(fp32_full_ms, 1e-6),
    });
    if (has_nax_bench) {
        const nax_ce_tps = @as(f64, @floatFromInt(targets_per_step)) / (nax_ce_ms * 1e-3);
        const nax_full_tps = @as(f64, @floatFromInt(targets_per_step)) / (nax_full_ms * 1e-3);
        try out.print("  Metal BF16-NAX (student fwd+bwd, CE+L_rec)   : {d:9.2} ms/step | {d:9.1} tok/s | nll={d:.5} | vs_fp32={d:5.2}x | vs_cpu={d:6.2}x | nll_diff={e:.2}\n", .{
            nax_ce_ms,
            nax_ce_tps,
            nax_ce_nll,
            fp32_ce_ms / @max(nax_ce_ms, 1e-6),
            cpu_ms / @max(nax_ce_ms, 1e-6),
            @abs(fp32_ce_nll - nax_ce_nll),
        });
        try out.print("  Metal BF16-NAX (online teacher + full-KL+bwd): {d:9.2} ms/step | {d:9.1} tok/s | nll={d:.5} kl={d:.4} | vs_fp32={d:5.2}x | vs_cpu={d:6.2}x\n", .{
            nax_full_ms,
            nax_full_tps,
            nax_full_nll,
            nax_full_kl,
            fp32_full_ms / @max(nax_full_ms, 1e-6),
            cpu_ms / @max(nax_full_ms, 1e-6),
        });
    }
    try out.writeAll("\n");
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    const opts = parseArgs(args) catch {
        try out.writeAll("Usage: refract-convert [--backend <metal|cpu>] [--preset <auto|smol135m|smol360m>] [--hf-dir <dir>] [--corpus-dir <dir>] [--val-corpus-dir <dir>] [--out-dir <dir>] [--out-name <file>] [--seq-len <T>] [--batch-size <B>] [--phase1-steps <N>] [--phase2-steps <N>]\n");
        try out.flush();
        std.process.exit(2);
    } orelse {
        try out.writeAll(
            \\Refract Pure-Zig & Metal GPU Dense LlamaForCausalLM -> PHOTON Conversion & Distillation Pipeline
            \\
            \\Usage:
            \\  zig build convert -Doptimize=ReleaseFast -- [options]
            \\
            \\Options:
            \\  --backend <metal|cpu>          Execution backend (default: metal)
            \\  --train-precision <bf16-nax|f32>  Metal training precision (default: bf16-nax, auto-fallback to f32)
            \\  --resume <checkpoint.rfrt>     Resume distillation from an existing validated RFRT v1 checkpoint
            \\  --preset <auto|smol135m|smol360m>  Target PHOTON preset (default: auto)
            \\  --hf-dir <dir>                 HF teacher directory (config.json, tokenizer.json, model.safetensors)
            \\  --corpus-dir <dir>             Training corpus directory (train_*.json)
            \\  --val-corpus-dir <dir>         Held-out validation directory (val_*.json; default: --corpus-dir)
            \\  --out-dir <dir>                Output directory for validated RFRT v1 .rfrt checkpoints
            \\  --out-name <file>              Explicit final distilled checkpoint filename
            \\  --seq-len <T>                  Training sequence length divisible by 16 (default: 128)
            \\  --eval-seq-len <T>             Held-out validation window length divisible by 16 (default: 64)
            \\  --batch-size <B> / --batch <B> Sequences per optimizer step (default: 16)
            \\  --train-windows <N>            Max training windows (0 = unlimited on metal; default: 0)
            \\  --eval-windows <N>             Held-out validation windows (default: 32)
            \\  --phase1-steps <N>             Phase 1 frozen-backbone adapter warmup steps (default: 200; 0 if --resume)
            \\  --phase2-steps <N>             Phase 2 unfrozen distillation steps (0 to skip; default: 800)
            \\  --phase2-full / --phase2-selective  Unfreeze all 28/32 layers vs 10 interface layers (default: full)
            \\  --unfreeze-vocab               Also unfreeze dec_embed & lm_head in Phase 2 (default: frozen)
            \\  --adapter-lr <F>               Phase 1 peak adapter LR (default: 0.003)
            \\  --phase2-lr <F>                Phase 2 peak adapter LR (default: 0.0006)
            \\  --backbone-lr-scale <F>        Differential LR multiplier for pretrained layers (default: 0.2)
            \\  --vocab-lr-scale <F>           Differential LR multiplier for unfrozen dec_embed/lm_head (default: 0.15)
            \\  --lambda-ce <F>                Hard-label CE weight (default: 0.5)
            \\  --lambda-kl <F>                Teacher KL distillation weight (default: 0.5)
            \\  --temp <F>                     Distillation temperature (default: 2.0)
            \\  --alpha <F>                    Recursive consistency L_rec weight (default: 0.25)
            \\  --log-every <N>                Log interval in steps (0 = auto)
            \\  --eval-every <N>               Mid-training held-out validation PPL eval interval (0 = end only)
            \\  --bench-speedup                Measure exact 1-step CPU vs Metal FP32 vs BF16-NAX speedup before training
            \\  --bench-only                   Exit after running --bench-speedup benchmark
            \\  --fetch-wikitext-pages <N>     Fetch N train pages (100 rows/page) of WikiText-2 into --corpus-dir
            \\  --fetch-fineweb-pages <N>      Fetch N train pages (100 rows/page) of FineWeb-Edu into --corpus-dir
            \\  --fetch-only                   Exit after fetching corpus pages
            \\  --gen-tokens <K>               Generated tokens per prompt (default: 48)
            \\  --drift-tokens <K>             Rollout steps for HierGen vs RecGen drift (default: 32)
            \\  --threads <K>                  CPU worker threads (default: auto up to 16)
            \\  --seed <S>                     Deterministic RNG seed (default: 42)
            \\  --prompt <text>                Primary evaluation prompt (default: "The history of science is")
            \\
        );
        try out.flush();
        return;
    };

    // Optional pure-Zig HF Datasets Server corpus download into gitignored --corpus-dir
    if (opts.fetch_wikitext_pages > 0 or opts.fetch_fineweb_pages > 0) {
        try out.print("=== Pure-Zig HF Datasets Server Corpus Fetch -> {s} ===\n", .{opts.corpus_dir});
        try out.flush();
        if (opts.fetch_wikitext_pages > 0) {
            const n = try calibrate.fetchHfDatasetPages(
                gpa,
                io,
                opts.corpus_dir,
                "Salesforce%2Fwikitext",
                "wikitext-2-raw-v1",
                "train",
                "train_wt_",
                opts.fetch_wikitext_pages,
                0,
                out,
            );
            try out.print("  WikiText-2 train: {d} newly downloaded pages.\n", .{n});
        }
        if (opts.fetch_fineweb_pages > 0) {
            const n = try calibrate.fetchHfDatasetPages(
                gpa,
                io,
                opts.corpus_dir,
                "HuggingFaceFW%2Ffineweb-edu",
                "sample-10BT",
                "train",
                "train_fw_",
                opts.fetch_fineweb_pages,
                0,
                out,
            );
            try out.print("  FineWeb-Edu (sample-10BT, ODC-By): {d} newly downloaded pages.\n", .{n});
        }
        try out.flush();
        if (opts.fetch_only) return;
    }

    const num_threads = if (opts.threads > 0) opts.threads else teacher.defaultThreadCount(16);
    const val_corpus_dir = opts.val_corpus_dir orelse opts.corpus_dir;
    const t_pipeline_start = nowNs();

    // 1. Load BPE Tokenizer & Dense LlamaForCausalLM Teacher
    const t_load_start = nowNs();
    var hf_dir = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
    defer hf_dir.close(io);
    var tok = try model.BpeTokenizer.openFile(gpa, hf_dir, io, "tokenizer.json");
    defer tok.deinit();

    var t_weights = try teacher.TeacherWeights.loadFromDir(gpa, io, opts.hf_dir);
    defer t_weights.deinit();

    const spec = try conv_init.resolveTargetSpec(t_weights.config, opts.preset);
    const target_cfg = spec.target_cfg;
    const max_seq_len_u32: u32 = @intCast(t_weights.config.max_position_embeddings);

    // Initialize Metal Device & Kernels when backend == .metal
    var metal_dev: ?metal.Device = null;
    var train_kernels: ?metal.TrainKernelLib = null;
    var photon_kernels: ?metal.PhotonKernelLib = null;
    var teacher_runner: ?metal_distill.MetalTeacherRunner = null;
    defer {
        if (teacher_runner) |*tr| tr.deinit();
        if (photon_kernels) |*pk| pk.deinit();
        if (train_kernels) |*tk| tk.deinit();
        if (metal_dev) |*d| d.deinit();
    }

    var effective_precision: metal_distill.TrainPrecision = .f32;
    if (opts.backend == .metal) {
        metal_dev = try metal.Device.initDefault();
        train_kernels = try metal.TrainKernelLib.init(&metal_dev.?);
        photon_kernels = try metal.PhotonKernelLib.init(&metal_dev.?);
        effective_precision = metal_distill.TrainPrecision.resolve(opts.train_precision, &train_kernels.?);
        teacher_runner = try metal_distill.MetalTeacherRunner.initWithPrecision(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            null,
            &t_weights,
            effective_precision,
        );
    }

    try out.print("=== Refract Pure-Zig/Metal {s} -> {s} Distillation (backend={s}, precision={s}, preset={s}) ===\n", .{
        spec.teacher_label,
        spec.target_label,
        opts.backend.name(),
        effective_precision.name(),
        spec.resolved_preset.name(),
    });
    if (metal_dev) |*d| {
        try out.print("gpu={s} (apple_family={d}, unified_mem={}, metal4={}, bf16={}, nax_bf16_active={})\n", .{
            d.info.name(),
            d.info.highest_apple_family,
            d.info.has_unified_memory,
            d.info.supports_metal4,
            d.info.supports_bfloat16,
            effective_precision == .bf16_nax,
        });
        if (opts.train_precision == .bf16_nax and effective_precision == .f32) {
            try out.writeAll("NOTE: --train-precision bf16-nax auto-fell back to f32 (requires Apple10 + Metal 4 + BF16).\n");
        }
    }
    if (opts.resume_path) |rp| {
        try out.print("resume_checkpoint={s}\n", .{rp});
    }
    try out.print("hf_dir={s}\ncorpus_dir={s}\nval_corpus_dir={s}\nout_dir={s}\n", .{
        opts.hf_dir,
        opts.corpus_dir,
        val_corpus_dir,
        opts.out_dir,
    });
    try out.print("seq_len={d} eval_seq_len={d} batch={d} phase1_steps={d} phase2_steps={d} phase2_full={} unfreeze_vocab={} vocab_lr_scale={d:.2} alpha={d:.2} ce={d:.2} kl={d:.2} tau={d:.1} seed={d}\n", .{
        opts.seq_len,
        opts.eval_seq_len,
        opts.batch_size,
        opts.phase1_steps,
        opts.phase2_steps,
        opts.phase2_full,
        opts.unfreeze_vocab,
        opts.vocab_lr_scale,
        opts.alpha,
        opts.lambda_ce,
        opts.lambda_kl,
        opts.distill_temp,
        opts.seed,
    });
    try out.print("partition: L=2 C=[4,4] R=[2,2] D_0_enc={d} D={d} d_ff={d} n_layers={d}/stack enc1={d}..{d} enc2={d}..{d} dec2={d}..{d} dec1={d}..{d} dropped={d}\n\n", .{
        target_cfg.d_0_enc,
        target_cfg.d_model,
        target_cfg.d_ff,
        target_cfg.n_layers,
        spec.mapping.enc1_start,
        spec.mapping.enc1_start + spec.mapping.layers_per_stack - 1,
        spec.mapping.enc2_start,
        spec.mapping.enc2_start + spec.mapping.layers_per_stack - 1,
        spec.mapping.dec2_start,
        spec.mapping.dec2_start + spec.mapping.layers_per_stack - 1,
        spec.mapping.dec1_start,
        spec.mapping.dec1_start + spec.mapping.layers_per_stack - 1,
        spec.dropped_layers,
    });
    try out.print("[1/5] Loaded {s} teacher ({d} params, {d} layers, D={d}, d_ff={d}, GQA={d}/{d}, V={d}) + BPE tokenizer ({d} vocab) in {d:.2}s\n", .{
        spec.teacher_label,
        t_weights.totalParams(),
        t_weights.config.n_layers,
        t_weights.config.d_model,
        t_weights.config.d_ff,
        t_weights.config.n_heads,
        t_weights.config.n_kv_heads,
        t_weights.config.vocab_size,
        tok.vocabSize(),
        formatSec(nowNs() -| t_load_start),
    });
    try out.flush();

    // 2. Load & Tokenize Train and Held-Out Validation Splits in Parallel
    const t_corp_start = nowNs();
    const train_tokens = try calibrate.loadWikiTextSplitParallel(gpa, io, opts.corpus_dir, "train_", &tok, num_threads);
    defer gpa.free(train_tokens);
    const val_tokens = try calibrate.loadWikiTextSplitParallel(gpa, io, val_corpus_dir, "val_", &tok, num_threads);
    defer gpa.free(val_tokens);

    const effective_train_cap: usize = if (opts.train_windows_cap > 0)
        opts.train_windows_cap
    else if (opts.backend == .cpu)
        256
    else
        0;

    const train_windows = try calibrate.buildPackedWindows(gpa, train_tokens, opts.seq_len, opts.seq_len, effective_train_cap);
    defer gpa.free(train_windows);
    const val_windows = try calibrate.buildPackedWindows(gpa, val_tokens, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap);
    defer gpa.free(val_windows);

    try out.print("[2/5] Tokenized corpus ({d} threads): train_tokens={d} ({d} windows x {d}), held-out val_tokens={d} ({d} windows x {d} = {d} targets) in {d:.2}s\n", .{
        num_threads,
        train_tokens.len,
        train_windows.len,
        opts.seq_len,
        val_tokens.len,
        val_windows.len,
        opts.eval_seq_len,
        val_windows.len * (opts.eval_seq_len - 1),
        formatSec(nowNs() -| t_corp_start),
    });
    try out.flush();

    // 3. Arm 0: Exact Dense Teacher Evaluation & Verbatim English Completion
    const t_arm0_start = nowNs();
    const arm0_eval = if (teacher_runner) |*tr|
        try tr.evalTeacherTokenNllMetal(val_windows, 8)
    else
        try teacher.evalTeacherTokenNll(gpa, &t_weights, val_windows, num_threads);

    const prompt_ids = try tok.encode(gpa, opts.prompt);
    defer gpa.free(prompt_ids);
    const arm0_gen_ids = try teacher.generateGreedy(gpa, &t_weights, prompt_ids, opts.gen_tokens, tok.eosId(), num_threads);
    defer gpa.free(arm0_gen_ids);
    const arm0_gen_text = try tok.decode(gpa, arm0_gen_ids);
    defer gpa.free(arm0_gen_text);

    const prompt2 = "In the early twentieth century,";
    const prompt2_ids = try tok.encode(gpa, prompt2);
    defer gpa.free(prompt2_ids);
    const arm0_p2_ids = try teacher.generateGreedy(gpa, &t_weights, prompt2_ids, opts.gen_tokens, tok.eosId(), num_threads);
    defer gpa.free(arm0_p2_ids);
    const arm0_p2_text = try tok.decode(gpa, arm0_p2_ids);
    defer gpa.free(arm0_p2_text);

    try out.print("[3/5] Arm 0 (Teacher {s}): val_nll={d:.4} val_ppl={d:.3} (targets={d}) in {d:.2}s\n", .{
        spec.teacher_label,
        arm0_eval.token_nll,
        arm0_eval.perplexity,
        arm0_eval.total_targets,
        formatSec(nowNs() -| t_arm0_start),
    });
    try out.writeAll("      Teacher [p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm0_gen_text);
    try out.writeAll("\"\n      Teacher [p2]: \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, arm0_p2_text);
    try out.writeAll("\"\n");
    try out.flush();

    // 4. Starting Student Weights: either --resume <checkpoint.rfrt> OR fresh Zero-Init from Teacher
    const t_arma_start = nowNs();
    var arm_a_w: photon.PhotonWeights = undefined;
    if (opts.resume_path) |rp| {
        var loaded = try generation.loadWeightsFromFile(gpa, Io.Dir.cwd(), io, rp);
        errdefer loaded.deinit();
        if (!configsCompatible(loaded.weights.config, target_cfg)) {
            return error.IncompatibleHierarchyConfig;
        }
        arm_a_w = loaded.weights;
        var hex_buf: [64]u8 = undefined;
        const hex_chars = "0123456789abcdef";
        for (loaded.sha256, 0..) |b, bi| {
            hex_buf[bi * 2] = hex_chars[b >> 4];
            hex_buf[bi * 2 + 1] = hex_chars[b & 0x0f];
        }
        try out.print("[4/5] Resumed {s} from {s} (params={d}, is_synthetic_fixture={}, sha256={s})\n", .{
            spec.target_label,
            rp,
            arm_a_w.totalParams(),
            arm_a_w.is_synthetic_fixture,
            hex_buf[0..64],
        });
    } else {
        // Empirical mean hidden state of top encoder teacher layer for `start_latent`
        const mean_wins = train_windows[0..@min(train_windows.len, 8)];
        const start_latent_mean = if (teacher_runner) |*tr|
            try tr.computeEmpiricalLayerMeanMetal(mean_wins, spec.top_enc_teacher_layer)
        else
            try teacher.computeEmpiricalLayerMean(gpa, &t_weights, mean_wins, spec.top_enc_teacher_layer, num_threads);
        defer gpa.free(start_latent_mean);

        arm_a_w = try conv_init.initPhotonFromTeacher(gpa, &t_weights, target_cfg, .{
            .seed = opts.seed,
            .use_svd_enc_embed = true,
            .start_latent_mean = start_latent_mean,
            .num_threads = num_threads,
        });
    }
    defer arm_a_w.deinit();

    // Always evaluate starting checkpoint in exact FP32 for strict apples-to-apples WikiText-2 PPL comparison!
    const arm_a_eval = if (opts.backend == .metal) blk: {
        var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev.?, &train_kernels.?, &photon_kernels.?, null, target_cfg, .f32);
        defer eval_eng.deinit();
        try eval_eng.uploadWeights(&arm_a_w);
        break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
    } else try calibrate.evalPhotonFast(gpa, &arm_a_w, val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, num_threads);

    try out.print("[4/5] Initial {s} (FP32 held-out eval): params={d} val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} ({d:.2}s)\n", .{
        spec.target_label,
        arm_a_w.totalParams(),
        arm_a_eval.token_nll,
        arm_a_eval.perplexity,
        arm_a_eval.rec_loss,
        formatSec(nowNs() -| t_arma_start),
    });
    try out.flush();

    const phase1_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
    const phase2_mask = if (opts.phase2_full)
        calibrate.TrainableMask.phase2FullBackbone(&target_cfg, opts.unfreeze_vocab)
    else
        calibrate.TrainableMask.armCSelectiveUnfreeze(&target_cfg);

    const distill_loss_cfg = calibrate.DistillLossConfig{
        .lambda_ce = opts.lambda_ce,
        .lambda_kl = opts.lambda_kl,
        .temperature = opts.distill_temp,
        .loss_cfg = .{ .alpha = opts.alpha, .stop_grad_target = true },
    };

    // Optional GPU-vs-CPU 1-step speedup benchmark (CPU vs Metal FP32 vs Metal BF16-NAX)
    if (opts.bench_speedup and opts.backend == .metal) {
        const b_count = @min(opts.batch_size, train_windows.len);
        try runGpuVsCpuSpeedupBench(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            &t_weights,
            &arm_a_w,
            &phase2_mask,
            train_windows[0..b_count],
            distill_loss_cfg,
            num_threads,
            out,
        );
        if (opts.bench_only) {
            if (metal_dev) |*d| {
                try out.print("Metal device accounting before teardown: live_buffers={d} peak_allocated={d} B\n", .{
                    d.accounting.live_buffer_count,
                    d.accounting.peak_allocated_bytes,
                });
            }
            try out.flush();
            return;
        }
    }

    // Precompute teacher top-K cache ONLY on CPU backend (Metal uses exact full-vocab online GPU teacher!)
    var cpu_distill_cache: ?calibrate.TeacherDistillCache = null;
    defer if (cpu_distill_cache) |*dc| dc.deinit();
    if (opts.backend == .cpu and opts.lambda_kl > 0.0) {
        const t_dc = nowNs();
        try out.print("\n[Precompute CPU] Caching teacher top-{d} targets for {d} train windows...\n", .{
            calibrate.DISTILL_TOP_K,
            train_windows.len,
        });
        try out.flush();
        cpu_distill_cache = try calibrate.precomputeTeacherDistillCache(
            gpa,
            &t_weights,
            train_windows,
            opts.distill_temp,
            calibrate.DISTILL_TOP_K,
            num_threads,
        );
        try out.print("  Done in {d:.2}s.\n\n", .{formatSec(nowNs() -| t_dc)});
        try out.flush();
    }

    // 5a. Phase 1: Frozen-Backbone Adapter Warmup
    var phase1_w = try arm_a_w.clone(gpa);
    defer phase1_w.deinit();

    const p1_log_every = if (opts.log_every > 0) opts.log_every else @max(opts.phase1_steps / 8, 1);
    const p1_eval_every = if (opts.eval_every > 0) opts.eval_every else @max(opts.phase1_steps / 2, 1);

    try out.print("\n[5a/5] Phase 1 (Frozen-Backbone Adapter Warmup: trainable={d} / {d}, steps={d}, batch={d}, seq_len={d}, lr={d:.5})...\n", .{
        phase1_mask.countTrainableParams(&phase1_w),
        phase1_w.totalParams(),
        opts.phase1_steps,
        opts.batch_size,
        opts.seq_len,
        opts.adapter_lr,
    });
    try out.flush();

    const phase1_summary = if (opts.phase1_steps == 0) calibrate.CalibrateSummary{
        .steps_run = 0,
        .trainable_params = phase1_mask.countTrainableParams(&phase1_w),
        .total_params = phase1_w.totalParams(),
        .tokens_processed = 0,
        .elapsed_ns = 0,
        .initial_step_nll = arm_a_eval.token_nll,
        .final_step_nll = arm_a_eval.token_nll,
        .initial_step_kl = 0.0,
        .final_step_kl = 0.0,
        .initial_step_rec = arm_a_eval.rec_loss,
        .final_step_rec = arm_a_eval.rec_loss,
        .val_eval = arm_a_eval,
    } else if (opts.backend == .metal) try metal_distill.calibratePhotonMetal(
        gpa,
        &metal_dev.?,
        &train_kernels.?,
        &photon_kernels.?,
        null,
        &phase1_w,
        phase1_mask,
        train_windows,
        if (opts.lambda_kl > 0.0) &teacher_runner.? else null,
        null,
        val_windows,
        .{
            .steps = opts.phase1_steps,
            .batch_size = opts.batch_size,
            .seed = opts.seed + 100,
            .adapter_lr = opts.adapter_lr,
            .min_lr = opts.adapter_lr * 0.1,
            .backbone_lr_scale = 0.0,
            .vocab_lr_scale = 0.0,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.phase1_steps / 10, 1),
            .distill = distill_loss_cfg,
            .log_every = p1_log_every,
            .eval_every = p1_eval_every,
            .eval_batch_size = 8,
            .precision = effective_precision,
        },
        out,
    ) else try calibrate.calibratePhoton(
        gpa,
        &phase1_w,
        phase1_mask,
        train_windows,
        if (cpu_distill_cache) |*dc| dc else null,
        val_windows,
        .{
            .steps = opts.phase1_steps,
            .batch_size = opts.batch_size,
            .seed = opts.seed + 100,
            .num_threads = num_threads,
            .adapter_lr = opts.adapter_lr,
            .min_lr = opts.adapter_lr * 0.1,
            .backbone_lr_scale = 0.0,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.phase1_steps / 10, 1),
            .distill = distill_loss_cfg,
            .log_every = p1_log_every,
        },
        out,
    );

    const frozen_delta = try maxFrozenDelta(&arm_a_w, &phase1_w);
    const p1_tps = if (phase1_summary.elapsed_ns > 0)
        @as(f64, @floatFromInt(phase1_summary.tokens_processed)) / formatSec(phase1_summary.elapsed_ns)
    else
        0.0;
    try out.print("  Phase 1 Done: tokens={d} val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} frozen_max_delta={e:.2} ({d:.2}s, {d:.0} tok/s)\n", .{
        phase1_summary.tokens_processed,
        phase1_summary.val_eval.token_nll,
        phase1_summary.val_eval.perplexity,
        phase1_summary.val_eval.rec_loss,
        frozen_delta,
        formatSec(phase1_summary.elapsed_ns),
        p1_tps,
    });
    try out.flush();

    // 5b. Phase 2: Unfrozen Continued Pretraining + Online Teacher Distillation
    var final_w = try phase1_w.clone(gpa);
    defer final_w.deinit();

    var phase2_summary: ?calibrate.CalibrateSummary = null;
    if (opts.phase2_steps > 0) {
        const p2_log_every = if (opts.log_every > 0) opts.log_every else @max(opts.phase2_steps / 16, 1);
        const p2_eval_every = if (opts.eval_every > 0) opts.eval_every else @max(opts.phase2_steps / 6, 1);

        try out.print("\n[5b/5] Phase 2 (Unfrozen Distillation [{s}]: trainable={d} / {d}, steps={d}, batch={d}, seq_len={d}, adapter_lr={d:.5}, backbone_lr={d:.5}, vocab_lr={d:.5})...\n", .{
            effective_precision.name(),
            phase2_mask.countTrainableParams(&final_w),
            final_w.totalParams(),
            opts.phase2_steps,
            opts.batch_size,
            opts.seq_len,
            opts.phase2_lr,
            opts.phase2_lr * opts.backbone_lr_scale,
            if (opts.unfreeze_vocab) opts.phase2_lr * opts.vocab_lr_scale else @as(f32, 0.0),
        });
        try out.flush();

        phase2_summary = if (opts.backend == .metal) try metal_distill.calibratePhotonMetal(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            null,
            &final_w,
            phase2_mask,
            train_windows,
            if (opts.lambda_kl > 0.0) &teacher_runner.? else null,
            null,
            val_windows,
            .{
                .steps = opts.phase2_steps,
                .batch_size = opts.batch_size,
                .seed = opts.seed + 200,
                .adapter_lr = opts.phase2_lr,
                .min_lr = opts.phase2_lr * 0.05,
                .backbone_lr_scale = opts.backbone_lr_scale,
                .vocab_lr_scale = opts.vocab_lr_scale,
                .weight_decay = 0.01,
                .grad_clip_norm = 1.0,
                .warmup_steps = @max(opts.phase2_steps / 15, 1),
                .distill = distill_loss_cfg,
                .log_every = p2_log_every,
                .eval_every = p2_eval_every,
                .eval_batch_size = 8,
                .precision = effective_precision,
            },
            out,
        ) else try calibrate.calibratePhoton(
            gpa,
            &final_w,
            phase2_mask,
            train_windows,
            if (cpu_distill_cache) |*dc| dc else null,
            val_windows,
            .{
                .steps = opts.phase2_steps,
                .batch_size = opts.batch_size,
                .seed = opts.seed + 200,
                .num_threads = num_threads,
                .adapter_lr = opts.phase2_lr,
                .min_lr = opts.phase2_lr * 0.05,
                .backbone_lr_scale = opts.backbone_lr_scale,
                .vocab_lr_scale = opts.vocab_lr_scale,
                .weight_decay = 0.01,
                .grad_clip_norm = 1.0,
                .warmup_steps = @max(opts.phase2_steps / 15, 1),
                .distill = distill_loss_cfg,
                .log_every = p2_log_every,
            },
            out,
        );

        const p2 = phase2_summary.?;
        const p2_tps = if (p2.elapsed_ns > 0)
            @as(f64, @floatFromInt(p2.tokens_processed)) / formatSec(p2.elapsed_ns)
        else
            0.0;
        try out.print("  Phase 2 Done: tokens={d} val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} ({d:.2}s, {d:.0} tok/s)\n", .{
            p2.tokens_processed,
            p2.val_eval.token_nll,
            p2.val_eval.perplexity,
            p2.val_eval.rec_loss,
            formatSec(p2.elapsed_ns),
            p2_tps,
        });
        try out.flush();
    }

    // Export final validated RFRT v1 checkpoint (`is_synthetic_fixture = false`)
    var fname_buf: [160]u8 = undefined;
    const out_fname = opts.out_name orelse (std.fmt.bufPrint(&fname_buf, "{s}-gpu-distilled.rfrt", .{spec.file_prefix}) catch unreachable);
    const final_export = try conv_init.exportConvertedCheckpointFile(
        gpa,
        io,
        &final_w,
        opts.out_dir,
        out_fname,
        opts.seed + 201,
        max_seq_len_u32,
    );

    // Rollout drift & verbatim BPE completions on final distilled model
    const final_drift = try calibrate.evalBpeRolloutDrift(gpa, &final_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens);
    const final_meta_drift = try calibrate.evalBpeRolloutDrift(gpa, &final_w, &tok, opts.prompt, .hier_gen_meta, .rec_gen, opts.drift_tokens);
    const final_hier_p1 = try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(final_hier_p1);
    const final_rec_p1 = try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(final_rec_p1);
    const final_hier_p2 = try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .hier_gen, prompt2, opts.gen_tokens);
    defer gpa.free(final_hier_p2);
    const final_rec_p2 = try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .rec_gen, prompt2, opts.gen_tokens);
    defer gpa.free(final_rec_p2);

    // Always evaluate final checkpoint in exact FP32 for apples-to-apples WikiText-2 PPL reporting!
    const final_eval = if (opts.backend == .metal) blk: {
        var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev.?, &train_kernels.?, &photon_kernels.?, null, target_cfg, .f32);
        defer eval_eng.deinit();
        try eval_eng.uploadWeights(&final_w);
        break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
    } else if (phase2_summary) |p2| p2.val_eval else phase1_summary.val_eval;
    const total_toks = phase1_summary.tokens_processed + (if (phase2_summary) |p2| p2.tokens_processed else 0);

    try out.print("\n=== Exported Final Checkpoint ===\n", .{});
    try out.print("file={s}/{s}\nbytes={d} params={d} is_synthetic_fixture={} sha256={s}\n", .{
        opts.out_dir,
        out_fname,
        final_export.byte_size,
        final_export.total_params,
        final_export.is_synthetic_fixture,
        final_export.formatHex(),
    });
    try out.print("total_distill_tokens={d} final_val_nll={d:.4} final_val_ppl={d:.3} final_val_lrec={d:.4}\n", .{
        total_toks,
        final_eval.token_nll,
        final_eval.perplexity,
        final_eval.rec_loss,
    });
    try out.print("drift (HierGen vs RecGen)     : mean_kl={d:.4} max_logit={d:.4} cos_dist={d:.4} agree={d:.1}%\n", .{
        final_drift.mean_kl_divergence,
        final_drift.max_logit_abs_diff,
        final_drift.mean_rec_cosine_distance,
        final_drift.token_agreement_rate * 100.0,
    });
    try out.print("drift (HierGenMeta vs RecGen) : mean_kl={d:.4} max_logit={d:.4} cos_dist={d:.4} agree={d:.1}%\n", .{
        final_meta_drift.mean_kl_divergence,
        final_meta_drift.max_logit_abs_diff,
        final_meta_drift.mean_rec_cosine_distance,
        final_meta_drift.token_agreement_rate * 100.0,
    });
    try out.writeAll("\n=== Verbatim BPE Completions ===\n");
    try out.writeAll("  Teacher [p1]       : \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm0_gen_text);
    try out.writeAll("\"\n  Student HierGen[p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, final_hier_p1);
    try out.writeAll("\"\n  Student RecGen [p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, final_rec_p1);
    try out.writeAll("\"\n  Teacher [p2]       : \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, arm0_p2_text);
    try out.writeAll("\"\n  Student HierGen[p2]: \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, final_hier_p2);
    try out.writeAll("\"\n  Student RecGen [p2]: \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, final_rec_p2);
    try out.writeAll("\"\n\n");

    if (metal_dev) |*d| {
        try out.print("Metal device accounting before teardown: live_buffers={d} peak_allocated={d} B\n", .{
            d.accounting.live_buffer_count,
            d.accounting.peak_allocated_bytes,
        });
    }
    try out.print("Total pipeline wall-clock: {d:.2}s\n", .{formatSec(nowNs() -| t_pipeline_start)});
    try out.flush();
}
