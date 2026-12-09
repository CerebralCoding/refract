const std = @import("std");
const Io = std.Io;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const model = refract.model;
const generation = refract.generation;
const training = refract.training;
const corpus = training.corpus;

const SCALE_PROMPTS = [_][]const u8{
    "The history of ",
    "In the early twentieth century, ",
    "The city was founded in ",
    "During the Second World War, ",
};

const CliOptions = struct {
    scale_mode: bool = false,
    fetch_only: bool = false,
    bench_only: bool = false,
    corpus_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2-full",
    out_dir: ?[]const u8 = null,
    train_pages: usize = 80,
    val_pages: usize = 10,
    n_layers: usize = 3,
    steps: ?usize = null,
    batch_size: ?usize = null,
    seq_len: ?usize = null,
    seed: u64 = 202605,
    gen_tokens: ?usize = null,
    lr: ?f32 = null,
    min_lr: ?f32 = null,
    warmup_steps: ?usize = null,
    weight_decay: ?f32 = null,
    log_every: usize = 100,
};

fn parseArgs(args: []const []const u8) !?CliOptions {
    var opts = CliOptions{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return null;
        } else if (std.mem.eql(u8, arg, "--scale")) {
            opts.scale_mode = true;
        } else if (std.mem.eql(u8, arg, "--fetch-only")) {
            opts.fetch_only = true;
        } else if (std.mem.eql(u8, arg, "--bench-only")) {
            opts.bench_only = true;
        } else if (std.mem.eql(u8, arg, "--corpus-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.corpus_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--train-pages")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.train_pages = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--val-pages")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.val_pages = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.n_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--batch")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.batch_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--gen-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.gen_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--min-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.min_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.warmup_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.weight_decay = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.log_every = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            return error.InvalidArguments;
        }
    }
    const seq_len = opts.seq_len orelse (if (opts.scale_mode) @as(usize, 256) else @as(usize, 64));
    const batch_size = opts.batch_size orelse (if (opts.scale_mode) @as(usize, 32) else @as(usize, 8));
    const steps = opts.steps orelse (if (opts.scale_mode) @as(usize, 800) else @as(usize, 900));
    if (opts.scale_mode) {
        if (seq_len < 16 or seq_len % 16 != 0) return error.InvalidArguments;
    } else {
        if (seq_len < 8 or seq_len % 4 != 0) return error.InvalidArguments;
    }
    if (batch_size == 0 or steps == 0 or opts.n_layers == 0) return error.InvalidArguments;
    return opts;
}

fn formatHexDigest(digest: [model.SHA256_SIZE]u8) [64]u8 {
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0f];
    }
    return out;
}

fn printEscapedText(out: *Io.Writer, text: []const u8) !void {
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

fn writeCheckpointIfRequested(
    io: Io,
    out_dir: ?[]const u8,
    filename: []const u8,
    bytes: []const u8,
) !void {
    const dir_path = out_dir orelse return;
    try Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = filename, .data = bytes });
}

fn formatSec(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const rc = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (rc != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn scaleLogCallback(
    ctx: ?*anyopaque,
    step: usize,
    total_steps: usize,
    step_nll: f64,
    step_rec: f64,
    lr: f32,
    elapsed_s: f64,
    tok_per_s: f64,
) void {
    const out: *Io.Writer = @ptrCast(@alignCast(ctx.?));
    const bpb = step_nll / std.math.ln2;
    out.print(
        "  step {d:4}/{d} | nll={d:.4} ppl={d:.3} bpb={d:.4} lrec={d:.4} | lr={e:.2} | {d:.1}s ({d:.0} tok/s)\n",
        .{ step, total_steps, step_nll, @exp(step_nll), bpb, step_rec, lr, elapsed_s, tok_per_s },
    ) catch {};
    out.flush() catch {};
}

fn runScaleMode(gpa: std.mem.Allocator, io: Io, out: *Io.Writer, opts: CliOptions) !void {
    const out_dir = opts.out_dir orelse "/Users/sebastian/Developer/refract/zig-out/models";
    const steps = opts.steps orelse 800;
    const batch_size = opts.batch_size orelse 32;
    const seq_len = opts.seq_len orelse 256;
    const gen_tokens = opts.gen_tokens orelse 128;
    const lr = opts.lr orelse 1.5e-3;
    const min_lr = opts.min_lr orelse 1.5e-4;
    const warmup_steps = opts.warmup_steps orelse @min(@as(usize, 80), steps / 8);
    const weight_decay = opts.weight_decay orelse 0.05;
    const vocab_size: usize = model.ByteTokenizer.VOCAB_SIZE;

    try out.print("=== Refract SCALE-NATIVE-GPU: Metal-Accelerated Scaled Native PHOTON Training ===\n", .{});
    try out.print("corpus_dir={s}\nout_dir={s}\n", .{ opts.corpus_dir, out_dir });
    try out.flush();

    // 1. Fetch & load WikiText-2 (Salesforce/wikitext wikitext-2-raw-v1, CC-BY-SA-3.0)
    try out.print("Fetching/checking WikiText-2 raw-v1 ({d} train pages, {d} val pages)...\n", .{
        opts.train_pages,
        opts.val_pages,
    });
    try out.flush();
    const fetched_train = try training.fetchWikiText2Split(gpa, io, opts.corpus_dir, "train", "train", opts.train_pages);
    const fetched_val = try training.fetchWikiText2Split(gpa, io, opts.corpus_dir, "validation", "val", opts.val_pages);
    try out.print("Fetched new pages: train={d} val={d}\n", .{ fetched_train, fetched_val });

    const train_tokens = try training.loadWikiText2ByteSplit(gpa, io, opts.corpus_dir, "train");
    defer gpa.free(train_tokens);
    const val_tokens = try training.loadWikiText2ByteSplit(gpa, io, opts.corpus_dir, "val");
    defer gpa.free(val_tokens);

    const train_eval_all = try corpus.buildEvalWindows(gpa, train_tokens, seq_len, seq_len);
    defer gpa.free(train_eval_all);
    const val_eval_all = try corpus.buildEvalWindows(gpa, val_tokens, seq_len, seq_len);
    defer gpa.free(val_eval_all);

    const train_eval_windows = train_eval_all[0..@min(train_eval_all.len, 128)];
    const val_eval_windows = val_eval_all[0..@min(val_eval_all.len, 256)];

    try out.print(
        "WikiText-2 loaded: train_bytes={d} ({d:.2} MB) val_bytes={d} ({d:.2} KB) train_eval_wins={d} val_eval_wins={d}\n",
        .{
            train_tokens.len,
            @as(f64, @floatFromInt(train_tokens.len)) / (1024.0 * 1024.0),
            val_tokens.len,
            @as(f64, @floatFromInt(val_tokens.len)) / 1024.0,
            train_eval_windows.len,
            val_eval_windows.len,
        },
    );
    try out.flush();

    if (opts.fetch_only) return;

    // 2. Scaled L=2, C=[4,4], R=[2,2] byte-level PHOTON configuration
    const photon_cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = vocab_size,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 768,
        .n_heads = 8,
        .n_kv_heads = 4,
        .head_dim = 32,
        .n_layers = opts.n_layers,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = @intCast(seq_len),
    });

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var profiler = metal.Profiler.init(true);

    try out.print(
        "Device: {s} (unified_mem={} apple_family={d})\n",
        .{ device.info.name(), device.info.has_unified_memory, device.info.highest_apple_family },
    );

    // 3. Measure real Metal GPU vs pure-CPU autograd 1-step speedup on exact scaled model & batch
    {
        var bench_w = try training.initTrainablePhotonWeights(gpa, photon_cfg, opts.seed);
        defer bench_w.deinit();
        try out.print(
            "Model: L=2 C=[4,4] R=[2,2] V={d} D_0_enc=64 D=256 d_ff=768 n_h=8 n_kv=4 d_h=32 n_layers={d} -> exact_params={d}\n",
            .{ vocab_size, opts.n_layers, bench_w.totalParams() },
        );
        try out.print(
            "Train config: steps={d} batch={d} seq_len={d} targets/step={d} total_targets={d} lr={e:.2} min_lr={e:.2} wd={d:.3}\n\n",
            .{ steps, batch_size, seq_len, batch_size * (seq_len - 1), steps * batch_size * (seq_len - 1), lr, min_lr, weight_decay },
        );
        try out.flush();

        var bench_rng = refract.reference.DeterministicRng.init(opts.seed + 999);
        const bench_batch = try gpa.alloc([]const u32, batch_size);
        defer gpa.free(bench_batch);
        for (0..batch_size) |b| {
            bench_batch[b] = corpus.sampleWindow(train_tokens, seq_len, &bench_rng);
        }
        const inv_b: f32 = 1.0 / @as(f32, @floatFromInt(batch_size));
        const bench_loss_cfg = photon.LossConfig{ .alpha = 0.25, .stop_grad_target = true };

        // Metal warmup + timed step
        var mt_bench = try training.MetalPhotonTrainer.init(gpa, &device, &train_kernels, &photon_kernels, &profiler, photon_cfg);
        defer mt_bench.deinit();
        try mt_bench.params.uploadWeights(&bench_w);
        mt_bench.params.zeroGrads();
        _ = try mt_bench.forwardBackwardBatch(bench_batch, null, bench_loss_cfg, inv_b, true); // warmup

        mt_bench.params.zeroGrads();
        const t_gpu_0 = nowNs();
        const gpu_res = try mt_bench.forwardBackwardBatch(bench_batch, null, bench_loss_cfg, inv_b, true);
        const gpu_ns = nowNs() -| t_gpu_0;

        // Pure-CPU autograd timed step on the exact same batch
        var cpu_grads = try photon.PhotonWeights.allocZeroed(gpa, photon_cfg);
        defer cpu_grads.deinit();
        const t_cpu_0 = nowNs();
        var cpu_nll_sum: f64 = 0.0;
        for (bench_batch) |win| {
            const r = try training.photonForwardBackward(gpa, &bench_w, &cpu_grads, win, null, bench_loss_cfg, inv_b);
            cpu_nll_sum += @as(f64, @floatCast(r.token_nll));
        }
        const cpu_ns = nowNs() -| t_cpu_0;
        const cpu_nll = cpu_nll_sum / @as(f64, @floatFromInt(batch_size));
        const gpu_ms = @as(f64, @floatFromInt(gpu_ns)) * 1e-6;
        const cpu_ms = @as(f64, @floatFromInt(cpu_ns)) * 1e-6;
        const speedup = if (gpu_ns > 0) @as(f64, @floatFromInt(cpu_ns)) / @as(f64, @floatFromInt(gpu_ns)) else 0.0;
        const targets_per_step: f64 = @floatFromInt(batch_size * (seq_len - 1));

        try out.print("--- Measured 1-Step Forward+Backward Speedup (Exact Scaled Model, B={d}, T={d}) ---\n", .{ batch_size, seq_len });
        try out.print("  Pure CPU autograd : {d:.2} ms/step ({d:.0} tok/s) | nll={d:.5}\n", .{ cpu_ms, targets_per_step / (cpu_ms * 1e-3), cpu_nll });
        try out.print("  Metal GPU trainer : {d:.2} ms/step ({d:.0} tok/s) | nll={d:.5}\n", .{ gpu_ms, targets_per_step / (gpu_ms * 1e-3), gpu_res.token_nll });
        try out.print("  Speedup (GPU/CPU) : {d:.2}x | nll_abs_diff={e:.3}\n\n", .{ speedup, @abs(cpu_nll - @as(f64, @floatCast(gpu_res.token_nll))) });
        try out.flush();
    }

    if (opts.bench_only) {
        try out.print("live_buffer_count={d}\n", .{device.accounting.live_buffer_count});
        try out.flush();
        return;
    }

    const adamw_cfg = training.AdamWConfig{
        .lr = lr,
        .min_lr = min_lr,
        .beta1 = 0.9,
        .beta2 = 0.95,
        .eps = 1e-8,
        .weight_decay = weight_decay,
        .grad_clip_norm = 1.0,
        .warmup_steps = warmup_steps,
        .total_steps = steps,
    };

    // 4. Train Model A: alpha = 0.0
    try out.print("--- Training Scaled PHOTON L=2 C=[4,4] (alpha = 0.00) ---\n", .{});
    try out.flush();
    var w_a0 = try training.initTrainablePhotonWeights(gpa, photon_cfg, opts.seed + 10);
    defer w_a0.deinit();
    const sum_a0 = try training.trainPhotonMetal(
        gpa,
        &device,
        &train_kernels,
        &photon_kernels,
        &profiler,
        &w_a0,
        train_tokens,
        train_eval_windows,
        val_eval_windows,
        .{
            .train_cfg = .{
                .steps = steps,
                .batch_size = batch_size,
                .seq_len = seq_len,
                .seed = opts.seed + 100,
                .adamw = adamw_cfg,
                .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
            },
            .log_every = opts.log_every,
            .log_fn = scaleLogCallback,
            .log_ctx = @ptrCast(out),
        },
    );
    var ckpt_a0 = try training.exportLearnedCheckpointBytes(gpa, &w_a0, opts.seed + 10, @intCast(seq_len * 4));
    defer ckpt_a0.deinit();
    try writeCheckpointIfRequested(io, out_dir, "refract-native-photon-l2-a0.rfrt", ckpt_a0.bytes);

    // 5. Train Model B: alpha = 0.25 (stop_grad_target = true)
    try out.print("\n--- Training Scaled PHOTON L=2 C=[4,4] (alpha = 0.25, stop_grad_target = true) ---\n", .{});
    try out.flush();
    var w_a25 = try training.initTrainablePhotonWeights(gpa, photon_cfg, opts.seed + 10);
    defer w_a25.deinit();
    const sum_a25 = try training.trainPhotonMetal(
        gpa,
        &device,
        &train_kernels,
        &photon_kernels,
        &profiler,
        &w_a25,
        train_tokens,
        train_eval_windows,
        val_eval_windows,
        .{
            .train_cfg = .{
                .steps = steps,
                .batch_size = batch_size,
                .seq_len = seq_len,
                .seed = opts.seed + 100,
                .adamw = adamw_cfg,
                .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
            },
            .log_every = opts.log_every,
            .log_fn = scaleLogCallback,
            .log_ctx = @ptrCast(out),
        },
    );
    var ckpt_a25 = try training.exportLearnedCheckpointBytes(gpa, &w_a25, opts.seed + 11, @intCast(seq_len * 4));
    defer ckpt_a25.deinit();
    try writeCheckpointIfRequested(io, out_dir, "refract-native-photon-l2-a025.rfrt", ckpt_a25.bytes);

    // Cross-check 4 held-out windows against canonical CPU photon.loss.computeLoss
    const ref_check_wins = val_eval_windows[0..@min(val_eval_windows.len, 4)];
    const cpu_ref_a25 = try training.evalPhotonTokenNll(gpa, &w_a25, ref_check_wins, .{ .alpha = 0.25, .stop_grad_target = true });
    var mt_eval = try training.MetalPhotonTrainer.init(gpa, &device, &train_kernels, &photon_kernels, null, photon_cfg);
    defer mt_eval.deinit();
    try mt_eval.params.uploadWeights(&w_a25);
    const gpu_ref_a25 = try mt_eval.evalWindowsMetal(ref_check_wins, .{ .alpha = 0.25, .stop_grad_target = true }, 4);

    // 6. Print Summary Metrics Table (Token-Only NLL, PPL, BPB)
    const a0_val_bpb = sum_a0.val_eval.token_nll / std.math.ln2;
    const a25_val_bpb = sum_a25.val_eval.token_nll / std.math.ln2;
    const a0_tps = @as(f64, @floatFromInt(sum_a0.tokens_processed)) / formatSec(sum_a0.elapsed_ns);
    const a25_tps = @as(f64, @floatFromInt(sum_a25.tokens_processed)) / formatSec(sum_a25.elapsed_ns);

    try out.print("\n--- Scaled Native PHOTON Quality Summary (Held-Out WikiText-2, Token-Only NLL/PPL/BPB) ---\n", .{});
    try out.print("model                    | params     | tokens    | train_nll | val_nll | val_ppl | val_bpb | val_lrec | time_s | tok/s\n", .{});
    try out.print("-------------------------+------------+-----------+-----------+---------+---------+---------+----------+--------+--------\n", .{});
    try out.print("photon_L2_C4x4_alpha0.00 | {d:10} | {d:9} | {d:9.4} | {d:7.4} | {d:7.3} | {d:7.4} | {d:8.4} | {d:6.2} | {d:7.0}\n", .{
        w_a0.totalParams(),
        sum_a0.tokens_processed,
        sum_a0.train_eval.token_nll,
        sum_a0.val_eval.token_nll,
        sum_a0.val_eval.perplexity,
        a0_val_bpb,
        sum_a0.val_eval.rec_loss,
        formatSec(sum_a0.elapsed_ns),
        a0_tps,
    });
    try out.print("photon_L2_C4x4_alpha0.25 | {d:10} | {d:9} | {d:9.4} | {d:7.4} | {d:7.3} | {d:7.4} | {d:8.4} | {d:6.2} | {d:7.0}\n", .{
        w_a25.totalParams(),
        sum_a25.tokens_processed,
        sum_a25.train_eval.token_nll,
        sum_a25.val_eval.token_nll,
        sum_a25.val_eval.perplexity,
        a25_val_bpb,
        sum_a25.val_eval.rec_loss,
        formatSec(sum_a25.elapsed_ns),
        a25_tps,
    });
    try out.print("Eval CPU-vs-GPU cross-check (4 val wins, a=0.25): cpu_nll={d:.6} gpu_nll={d:.6} diff={e:.3}\n", .{
        cpu_ref_a25.token_nll,
        gpu_ref_a25.token_nll,
        @abs(cpu_ref_a25.token_nll - gpu_ref_a25.token_nll),
    });

    const a0_hex = formatHexDigest(ckpt_a0.sha256);
    const a25_hex = formatHexDigest(ckpt_a25.sha256);
    try out.print("\n--- Verified Learned RFRT Checkpoints (is_synthetic_fixture=false) ---\n", .{});
    try out.print("{s}/refract-native-photon-l2-a0.rfrt   : bytes={d} params={d} sha256={s}\n", .{ out_dir, ckpt_a0.bytes.len, ckpt_a0.total_params, a0_hex });
    try out.print("{s}/refract-native-photon-l2-a025.rfrt : bytes={d} params={d} sha256={s}\n", .{ out_dir, ckpt_a25.bytes.len, ckpt_a25.total_params, a25_hex });
    try out.flush();

    // 7. Independent HierGen vs RecGen Drift Evaluation
    const drift_steps: usize = @min(gen_tokens, 64);
    const drift_a0 = try training.evalMultiPromptDrift(gpa, &w_a0, &SCALE_PROMPTS, .hier_gen, .rec_gen, drift_steps);
    const drift_a25 = try training.evalMultiPromptDrift(gpa, &w_a25, &SCALE_PROMPTS, .hier_gen, .rec_gen, drift_steps);
    const drift_a0_meta = try training.evalMultiPromptDrift(gpa, &w_a0, &SCALE_PROMPTS, .hier_gen_meta, .rec_gen, drift_steps);
    const drift_a25_meta = try training.evalMultiPromptDrift(gpa, &w_a25, &SCALE_PROMPTS, .hier_gen_meta, .rec_gen, drift_steps);

    try out.print("\n--- Independent HierGen vs RecGen Drift ({d} prompts x {d} greedy tokens = {d} steps) ---\n", .{
        SCALE_PROMPTS.len,
        drift_steps,
        drift_a0.steps,
    });
    try out.print("comparison                    | mean_cos_dist | mean_kl  | max_kl   | max_logit_diff | tok_agree | first_div\n", .{});
    try out.print("------------------------------+---------------+----------+----------+----------------+-----------+----------\n", .{});
    try out.print("L2 alpha=0.00 (hier vs rec)   | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a0.mean_rec_cosine_distance,
        drift_a0.mean_kl_divergence,
        drift_a0.max_kl_divergence,
        drift_a0.max_logit_abs_diff,
        drift_a0.token_agreement_rate * 100.0,
        drift_a0.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.25 (hier vs rec)   | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a25.mean_rec_cosine_distance,
        drift_a25.mean_kl_divergence,
        drift_a25.max_kl_divergence,
        drift_a25.max_logit_abs_diff,
        drift_a25.token_agreement_rate * 100.0,
        drift_a25.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.00 (meta vs rec)   | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a0_meta.mean_rec_cosine_distance,
        drift_a0_meta.mean_kl_divergence,
        drift_a0_meta.max_kl_divergence,
        drift_a0_meta.max_logit_abs_diff,
        drift_a0_meta.token_agreement_rate * 100.0,
        drift_a0_meta.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.25 (meta vs rec)   | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a25_meta.mean_rec_cosine_distance,
        drift_a25_meta.mean_kl_divergence,
        drift_a25_meta.max_kl_divergence,
        drift_a25_meta.max_logit_abs_diff,
        drift_a25_meta.token_agreement_rate * 100.0,
        drift_a25_meta.first_token_divergence_step,
    });
    try out.flush();

    // 8. Verbatim English Completions (Greedy & Sampled, HierGen & RecGen)
    const greedy = generation.SamplingConfig{ .mode = .greedy };
    try out.print("\n--- Verbatim Greedy English Completions ({d} tokens) ---\n", .{gen_tokens});
    for (SCALE_PROMPTS, 0..) |prompt_txt, idx| {
        try out.print("\n[Prompt {d}] \"", .{idx + 1});
        try printEscapedText(out, prompt_txt);
        try out.writeAll("\"\n");

        const a0_h = try training.generateTextPhoton(gpa, &w_a0, .hier_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(a0_h);
        try out.writeAll("  a=0.00 HierGen : ");
        try printEscapedText(out, a0_h);
        try out.writeByte('\n');

        const a0_r = try training.generateTextPhoton(gpa, &w_a0, .rec_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(a0_r);
        try out.writeAll("  a=0.00 RecGen  : ");
        try printEscapedText(out, a0_r);
        try out.writeByte('\n');

        const a25_h = try training.generateTextPhoton(gpa, &w_a25, .hier_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(a25_h);
        try out.writeAll("  a=0.25 HierGen : ");
        try printEscapedText(out, a25_h);
        try out.writeByte('\n');

        const a25_r = try training.generateTextPhoton(gpa, &w_a25, .rec_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(a25_r);
        try out.writeAll("  a=0.25 RecGen  : ");
        try printEscapedText(out, a25_r);
        try out.writeByte('\n');
    }

    try out.print("\n--- Verbatim Seeded Sampled English Completions ({d} tokens, temp=0.70, top_k=16, top_p=0.92, seed={d}) ---\n", .{
        gen_tokens,
        opts.seed + 777,
    });
    for (SCALE_PROMPTS, 0..) |prompt_txt, idx| {
        const sampled = generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 0.70,
            .top_k = 16,
            .top_p = 0.92,
            .seed = opts.seed + 777 + idx,
        };
        try out.print("\n[Prompt {d}] \"", .{idx + 1});
        try printEscapedText(out, prompt_txt);
        try out.writeAll("\"\n");

        const a0_h = try training.generateTextPhoton(gpa, &w_a0, .hier_gen, prompt_txt, gen_tokens, sampled);
        defer gpa.free(a0_h);
        try out.writeAll("  a=0.00 HierGen : ");
        try printEscapedText(out, a0_h);
        try out.writeByte('\n');

        const a0_r = try training.generateTextPhoton(gpa, &w_a0, .rec_gen, prompt_txt, gen_tokens, sampled);
        defer gpa.free(a0_r);
        try out.writeAll("  a=0.00 RecGen  : ");
        try printEscapedText(out, a0_r);
        try out.writeByte('\n');

        const a25_h = try training.generateTextPhoton(gpa, &w_a25, .hier_gen, prompt_txt, gen_tokens, sampled);
        defer gpa.free(a25_h);
        try out.writeAll("  a=0.25 HierGen : ");
        try printEscapedText(out, a25_h);
        try out.writeByte('\n');

        const a25_r = try training.generateTextPhoton(gpa, &w_a25, .rec_gen, prompt_txt, gen_tokens, sampled);
        defer gpa.free(a25_r);
        try out.writeAll("  a=0.25 RecGen  : ");
        try printEscapedText(out, a25_r);
        try out.writeByte('\n');
    }

    const prof_sum = profiler.summary();
    try out.print("\nMetal Profiler: cmd_buffers={d} total_dispatches={d} total_gpu_s={d:.2} peak_metal_mb={d:.1}\n", .{
        prof_sum.sample_count,
        prof_sum.total_dispatches,
        @as(f64, @floatFromInt(prof_sum.total_gpu_duration_ns)) * 1e-9,
        @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0),
    });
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
        try out.writeAll("Usage: refract-train [--scale] [--corpus-dir <dir>] [--out <dir>] [--steps <N>] [--batch <B>] [--seq-len <T>] [--layers <L>] [--seed <S>] [--gen-tokens <K>] [--lr <F>]\n");
        try out.flush();
        std.process.exit(2);
    } orelse {
        try out.writeAll(
            \\Refract Pure-Zig PHOTON Training CLI (Gate G5 CPU & Scaled Metal GPU Modes)
            \\
            \\Usage:
            \\  zig build train -Doptimize=ReleaseFast -- [options]
            \\  zig build train-scale -Doptimize=ReleaseFast -- [options]
            \\
            \\Options:
            \\  --scale             Run Metal GPU-accelerated scaled L=2 C=[4,4] training on WikiText-2
            \\  --corpus-dir <dir>  WikiText-2 HF JSON cache dir (--scale default: zig-out/hf-cache/wikitext2-full)
            \\  --out <dir>         Directory to export trained RFRT .rfrt checkpoints
            \\  --train-pages <N>   WikiText-2 train pages (100 rows/page, --scale default: 80)
            \\  --val-pages <N>     WikiText-2 validation pages (100 rows/page, --scale default: 10)
            \\  --layers <N>        Transformer layers per stack (--scale default: 3)
            \\  --steps <N>         Optimizer steps per model (G5 default: 900, --scale default: 800)
            \\  --batch <B>         Sequences per step (G5 default: 8, --scale default: 32)
            \\  --seq-len <T>       Sequence window length (G5 default: 64, --scale default: 256)
            \\  --seed <S>          Deterministic base seed (default: 202605)
            \\  --gen-tokens <K>    Generated completion tokens per prompt (G5: 64, --scale: 128)
            \\  --lr <F>            Peak AdamW learning rate (G5: 0.005, --scale: 0.0015)
            \\  --min-lr <F>        Minimum cosine decay LR
            \\  --warmup <W>        Linear warmup steps
            \\  --wd <F>            Decoupled weight decay
            \\  --log-every <N>     Log interval in steps (--scale default: 100)
            \\  --fetch-only        Fetch/verify WikiText-2 cache and exit (--scale)
            \\  --bench-only        Run Metal-vs-CPU 1-step speedup benchmark and exit (--scale)
            \\  --help, -h          Show this help message
            \\
        );
        try out.flush();
        return;
    };

    if (opts.scale_mode) {
        try runScaleMode(gpa, io, out, opts);
        return;
    }

    const steps = opts.steps orelse 900;
    const batch_size = opts.batch_size orelse 8;
    const seq_len = opts.seq_len orelse 64;
    const gen_tokens = opts.gen_tokens orelse 64;
    const lr = opts.lr orelse 5e-3;
    const min_lr = opts.min_lr orelse 2e-4;
    const warmup_steps = opts.warmup_steps orelse 70;
    const weight_decay = opts.weight_decay orelse 0.01;

    const vocab_size: usize = model.ByteTokenizer.VOCAB_SIZE;
    const train_tokens = try corpus.encodeText(gpa, corpus.TRAIN_CORPUS);
    defer gpa.free(train_tokens);
    const val_tokens = try corpus.encodeText(gpa, corpus.VAL_CORPUS);
    defer gpa.free(val_tokens);

    const train_eval_windows = try corpus.buildEvalWindows(gpa, train_tokens, seq_len, seq_len);
    defer gpa.free(train_eval_windows);
    const val_eval_windows = try corpus.buildEvalWindows(gpa, val_tokens, seq_len, seq_len / 2);
    defer gpa.free(val_eval_windows);

    // Matched-parameter (~138K params, 4 total Transformer layers, D=48, 4 heads, head_dim=12, ByteTokenizer V=259) configs.
    const vanilla_cfg = training.VanillaConfig{
        .vocab_size = vocab_size,
        .d_model = 48,
        .d_ff = 132,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 12,
        .n_layers = 4,
    };

    const photon_l1_cfg = try photon.PhotonConfig.initLevels(&.{2}, &.{2}, .{
        .vocab_size = vocab_size,
        .d_0_enc = 24,
        .d_model = 48,
        .d_ff = 112,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 12,
        .n_layers = 2,
    });

    const photon_l2_cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = vocab_size,
        .d_0_enc = 24,
        .d_model = 48,
        .d_ff = 96,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 12,
        .n_layers = 1,
    });

    const adamw_cfg = training.AdamWConfig{
        .lr = lr,
        .min_lr = min_lr,
        .beta1 = 0.9,
        .beta2 = 0.999,
        .eps = 1e-8,
        .weight_decay = weight_decay,
        .grad_clip_norm = 1.0,
        .warmup_steps = @min(warmup_steps, steps / 4),
        .total_steps = steps,
    };

    try out.print("=== Refract Gate G5 Pure-Zig Training & Consistency Benchmark ===\n", .{});
    try out.print("vocab_size={d} (ByteTokenizer) train_bytes={d} val_bytes={d} train_eval_windows={d} val_eval_windows={d}\n", .{
        vocab_size,
        train_tokens.len,
        val_tokens.len,
        train_eval_windows.len,
        val_eval_windows.len,
    });
    try out.print("steps={d} batch={d} seq_len={d} tokens_per_model={d} seed={d} lr={d:.5} min_lr={d:.5} wd={d:.4}\n\n", .{
        steps,
        batch_size,
        seq_len,
        steps * batch_size * (seq_len - 1),
        opts.seed,
        adamw_cfg.lr,
        adamw_cfg.min_lr,
        adamw_cfg.weight_decay,
    });
    try out.flush();

    // 1. Matched Vanilla Transformer Baseline
    var vanilla_w = try training.initTrainableVanillaWeights(gpa, vanilla_cfg, opts.seed + 1);
    defer vanilla_w.deinit();
    const vanilla_summary = try training.trainVanilla(gpa, &vanilla_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = steps,
        .batch_size = batch_size,
        .seq_len = seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
    });

    // 2. L=1 PHOTON (Block Transformer equivalent, C=[2], R=[2])
    var l1_w = try training.initTrainablePhotonWeights(gpa, photon_l1_cfg, opts.seed + 2);
    defer l1_w.deinit();
    const l1_summary = try training.trainPhoton(gpa, &l1_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = steps,
        .batch_size = batch_size,
        .seq_len = seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
    });
    var l1_ckpt = try training.exportLearnedCheckpointBytes(gpa, &l1_w, opts.seed + 2, @intCast(seq_len * 4));
    defer l1_ckpt.deinit();
    try writeCheckpointIfRequested(io, opts.out_dir, "photon_l1.rfrt", l1_ckpt.bytes);

    // 3. L=2 PHOTON (C=[2,2], R=[2,2], alpha=0.0)
    var l2_a0_w = try training.initTrainablePhotonWeights(gpa, photon_l2_cfg, opts.seed + 3);
    defer l2_a0_w.deinit();
    const l2_a0_summary = try training.trainPhoton(gpa, &l2_a0_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = steps,
        .batch_size = batch_size,
        .seq_len = seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
    });
    var l2_a0_ckpt = try training.exportLearnedCheckpointBytes(gpa, &l2_a0_w, opts.seed + 3, @intCast(seq_len * 4));
    defer l2_a0_ckpt.deinit();
    try writeCheckpointIfRequested(io, opts.out_dir, "photon_l2_alpha0.rfrt", l2_a0_ckpt.bytes);

    // 4. L=2 PHOTON (C=[2,2], R=[2,2], alpha=0.25, stop_grad_target=true per LossConfig default)
    var l2_a25_w = try training.initTrainablePhotonWeights(gpa, photon_l2_cfg, opts.seed + 3);
    defer l2_a25_w.deinit();
    const l2_a25_summary = try training.trainPhoton(gpa, &l2_a25_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = steps,
        .batch_size = batch_size,
        .seq_len = seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
    });
    var l2_a25_ckpt = try training.exportLearnedCheckpointBytes(gpa, &l2_a25_w, opts.seed + 4, @intCast(seq_len * 4));
    defer l2_a25_ckpt.deinit();
    try writeCheckpointIfRequested(io, opts.out_dir, "photon_l2_alpha025.rfrt", l2_a25_ckpt.bytes);

    // 5. L=2 PHOTON (C=[2,2], R=[2,2], alpha=0.25, stop_grad_target=false joint-grad ablation)
    var l2_a25_joint_w = try training.initTrainablePhotonWeights(gpa, photon_l2_cfg, opts.seed + 3);
    defer l2_a25_joint_w.deinit();
    const l2_a25_joint_summary = try training.trainPhoton(gpa, &l2_a25_joint_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = steps,
        .batch_size = batch_size,
        .seq_len = seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = false },
    });

    // Print Summary Metrics Table
    try out.print("--- Model Quality Table (Token-Only NLL & PPL = exp(token_nll)) ---\n", .{});
    try out.print("model                          | params  | train_nll | train_ppl | val_nll | val_ppl | val_lrec | time_s\n", .{});
    try out.print("-------------------------------+---------+-----------+-----------+---------+---------+----------+-------\n", .{});
    try out.print("vanilla_transformer            | {d:7} | {d:9.4} | {d:9.3} | {d:7.4} | {d:7.3} | {d:8.4} | {d:6.2}\n", .{
        vanilla_w.totalParams(),
        vanilla_summary.train_eval.token_nll,
        vanilla_summary.train_eval.perplexity,
        vanilla_summary.val_eval.token_nll,
        vanilla_summary.val_eval.perplexity,
        vanilla_summary.val_eval.rec_loss,
        formatSec(vanilla_summary.elapsed_ns),
    });
    try out.print("photon_L1_C2                   | {d:7} | {d:9.4} | {d:9.3} | {d:7.4} | {d:7.3} | {d:8.4} | {d:6.2}\n", .{
        l1_w.totalParams(),
        l1_summary.train_eval.token_nll,
        l1_summary.train_eval.perplexity,
        l1_summary.val_eval.token_nll,
        l1_summary.val_eval.perplexity,
        l1_summary.val_eval.rec_loss,
        formatSec(l1_summary.elapsed_ns),
    });
    try out.print("photon_L2_C2x2_alpha0.00       | {d:7} | {d:9.4} | {d:9.3} | {d:7.4} | {d:7.3} | {d:8.4} | {d:6.2}\n", .{
        l2_a0_w.totalParams(),
        l2_a0_summary.train_eval.token_nll,
        l2_a0_summary.train_eval.perplexity,
        l2_a0_summary.val_eval.token_nll,
        l2_a0_summary.val_eval.perplexity,
        l2_a0_summary.val_eval.rec_loss,
        formatSec(l2_a0_summary.elapsed_ns),
    });
    try out.print("photon_L2_C2x2_alpha0.25_sg    | {d:7} | {d:9.4} | {d:9.3} | {d:7.4} | {d:7.3} | {d:8.4} | {d:6.2}\n", .{
        l2_a25_w.totalParams(),
        l2_a25_summary.train_eval.token_nll,
        l2_a25_summary.train_eval.perplexity,
        l2_a25_summary.val_eval.token_nll,
        l2_a25_summary.val_eval.perplexity,
        l2_a25_summary.val_eval.rec_loss,
        formatSec(l2_a25_summary.elapsed_ns),
    });
    try out.print("photon_L2_C2x2_alpha0.25_joint | {d:7} | {d:9.4} | {d:9.3} | {d:7.4} | {d:7.3} | {d:8.4} | {d:6.2}\n", .{
        l2_a25_joint_w.totalParams(),
        l2_a25_joint_summary.train_eval.token_nll,
        l2_a25_joint_summary.train_eval.perplexity,
        l2_a25_joint_summary.val_eval.token_nll,
        l2_a25_joint_summary.val_eval.perplexity,
        l2_a25_joint_summary.val_eval.rec_loss,
        formatSec(l2_a25_joint_summary.elapsed_ns),
    });

    // Checkpoint Provenance & SHA-256 Digests
    const l1_hex = formatHexDigest(l1_ckpt.sha256);
    const l2_a0_hex = formatHexDigest(l2_a0_ckpt.sha256);
    const l2_a25_hex = formatHexDigest(l2_a25_ckpt.sha256);
    try out.print("\n--- Verified Learned RFRT Checkpoints (is_synthetic_fixture=false) ---\n", .{});
    try out.print("photon_l1.rfrt          : bytes={d} params={d} sha256={s}\n", .{ l1_ckpt.bytes.len, l1_ckpt.total_params, l1_hex });
    try out.print("photon_l2_alpha0.rfrt   : bytes={d} params={d} sha256={s}\n", .{ l2_a0_ckpt.bytes.len, l2_a0_ckpt.total_params, l2_a0_hex });
    try out.print("photon_l2_alpha025.rfrt : bytes={d} params={d} sha256={s}\n", .{ l2_a25_ckpt.bytes.len, l2_a25_ckpt.total_params, l2_a25_hex });

    // Independent HierGen vs RecGen Drift Evaluation (L=2 alpha=0.0 vs alpha=0.25 sg & joint)
    const drift_a0_eager = try training.evalMultiPromptDrift(gpa, &l2_a0_w, &corpus.EVAL_PROMPTS, .hier_gen, .rec_gen, gen_tokens);
    const drift_a25_eager = try training.evalMultiPromptDrift(gpa, &l2_a25_w, &corpus.EVAL_PROMPTS, .hier_gen, .rec_gen, gen_tokens);
    const drift_a25j_eager = try training.evalMultiPromptDrift(gpa, &l2_a25_joint_w, &corpus.EVAL_PROMPTS, .hier_gen, .rec_gen, gen_tokens);
    const drift_a0_meta = try training.evalMultiPromptDrift(gpa, &l2_a0_w, &corpus.EVAL_PROMPTS, .hier_gen_meta, .rec_gen, gen_tokens);
    const drift_a25_meta = try training.evalMultiPromptDrift(gpa, &l2_a25_w, &corpus.EVAL_PROMPTS, .hier_gen_meta, .rec_gen, gen_tokens);
    const drift_a25j_meta = try training.evalMultiPromptDrift(gpa, &l2_a25_joint_w, &corpus.EVAL_PROMPTS, .hier_gen_meta, .rec_gen, gen_tokens);

    try out.print("\n--- Independent HierGen vs RecGen Drift ({d} prompts x {d} greedy tokens = {d} steps) ---\n", .{
        corpus.EVAL_PROMPTS.len,
        gen_tokens,
        drift_a0_eager.steps,
    });
    try out.print("comparison                         | mean_cos_dist | mean_kl  | max_kl   | max_logit_diff | tok_agree | first_div\n", .{});
    try out.print("-----------------------------------+---------------+----------+----------+----------------+-----------+----------\n", .{});
    try out.print("L2 alpha=0.00 (hier vs rec)        | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a0_eager.mean_rec_cosine_distance,
        drift_a0_eager.mean_kl_divergence,
        drift_a0_eager.max_kl_divergence,
        drift_a0_eager.max_logit_abs_diff,
        drift_a0_eager.token_agreement_rate * 100.0,
        drift_a0_eager.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.25 sg (hier vs rec)     | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a25_eager.mean_rec_cosine_distance,
        drift_a25_eager.mean_kl_divergence,
        drift_a25_eager.max_kl_divergence,
        drift_a25_eager.max_logit_abs_diff,
        drift_a25_eager.token_agreement_rate * 100.0,
        drift_a25_eager.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.25 joint (hier vs rec)  | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a25j_eager.mean_rec_cosine_distance,
        drift_a25j_eager.mean_kl_divergence,
        drift_a25j_eager.max_kl_divergence,
        drift_a25j_eager.max_logit_abs_diff,
        drift_a25j_eager.token_agreement_rate * 100.0,
        drift_a25j_eager.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.00 (meta vs rec)        | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a0_meta.mean_rec_cosine_distance,
        drift_a0_meta.mean_kl_divergence,
        drift_a0_meta.max_kl_divergence,
        drift_a0_meta.max_logit_abs_diff,
        drift_a0_meta.token_agreement_rate * 100.0,
        drift_a0_meta.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.25 sg (meta vs rec)     | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a25_meta.mean_rec_cosine_distance,
        drift_a25_meta.mean_kl_divergence,
        drift_a25_meta.max_kl_divergence,
        drift_a25_meta.max_logit_abs_diff,
        drift_a25_meta.token_agreement_rate * 100.0,
        drift_a25_meta.first_token_divergence_step,
    });
    try out.print("L2 alpha=0.25 joint (meta vs rec)  | {d:13.5} | {d:8.4} | {d:8.4} | {d:14.4} | {d:8.2}% | {?}\n", .{
        drift_a25j_meta.mean_rec_cosine_distance,
        drift_a25j_meta.mean_kl_divergence,
        drift_a25j_meta.max_kl_divergence,
        drift_a25j_meta.max_logit_abs_diff,
        drift_a25j_meta.token_agreement_rate * 100.0,
        drift_a25j_meta.first_token_divergence_step,
    });

    // Verbatim Greedy Completions
    const greedy = generation.SamplingConfig{ .mode = .greedy };
    try out.print("\n--- Verbatim Greedy Completions ({d} tokens) ---\n", .{gen_tokens});
    for (corpus.EVAL_PROMPTS, 0..) |prompt_txt, idx| {
        try out.print("\n[Prompt {d}] \"", .{idx + 1});
        try printEscapedText(out, prompt_txt);
        try out.writeAll("\"\n");

        const v_out = try training.generateTextVanilla(gpa, &vanilla_w, prompt_txt, gen_tokens, greedy);
        defer gpa.free(v_out);
        try out.writeAll("  Vanilla              : ");
        try printEscapedText(out, v_out);
        try out.writeByte('\n');

        const l1_out = try training.generateTextPhoton(gpa, &l1_w, .hier_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(l1_out);
        try out.writeAll("  PHOTON L1 (HierGen)  : ");
        try printEscapedText(out, l1_out);
        try out.writeByte('\n');

        const l2_a0_hier = try training.generateTextPhoton(gpa, &l2_a0_w, .hier_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(l2_a0_hier);
        try out.writeAll("  PHOTON L2 a0 HierGen : ");
        try printEscapedText(out, l2_a0_hier);
        try out.writeByte('\n');

        const l2_a0_rec = try training.generateTextPhoton(gpa, &l2_a0_w, .rec_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(l2_a0_rec);
        try out.writeAll("  PHOTON L2 a0 RecGen  : ");
        try printEscapedText(out, l2_a0_rec);
        try out.writeByte('\n');

        const l2_a25_hier = try training.generateTextPhoton(gpa, &l2_a25_w, .hier_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(l2_a25_hier);
        try out.writeAll("  PHOTON L2 a25 HierGen: ");
        try printEscapedText(out, l2_a25_hier);
        try out.writeByte('\n');

        const l2_a25_rec = try training.generateTextPhoton(gpa, &l2_a25_w, .rec_gen, prompt_txt, gen_tokens, greedy);
        defer gpa.free(l2_a25_rec);
        try out.writeAll("  PHOTON L2 a25 RecGen : ");
        try printEscapedText(out, l2_a25_rec);
        try out.writeByte('\n');
    }

    // Verbatim Seeded Temperature-Sampled Completions (temp=0.7, top_k=12)
    try out.print("\n--- Verbatim Seeded Sampled Completions ({d} tokens, temp=0.70, top_k=12, seed={d}) ---\n", .{
        gen_tokens,
        opts.seed + 777,
    });
    for (corpus.EVAL_PROMPTS, 0..) |prompt_txt, idx| {
        const sampled_cfg = generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 0.7,
            .top_k = 12,
            .top_p = 0.95,
            .seed = opts.seed + 777 + idx,
        };
        try out.print("\n[Prompt {d}] \"", .{idx + 1});
        try printEscapedText(out, prompt_txt);
        try out.writeAll("\"\n");

        const v_out = try training.generateTextVanilla(gpa, &vanilla_w, prompt_txt, gen_tokens, sampled_cfg);
        defer gpa.free(v_out);
        try out.writeAll("  Vanilla              : ");
        try printEscapedText(out, v_out);
        try out.writeByte('\n');

        const l1_out = try training.generateTextPhoton(gpa, &l1_w, .hier_gen, prompt_txt, gen_tokens, sampled_cfg);
        defer gpa.free(l1_out);
        try out.writeAll("  PHOTON L1 (HierGen)  : ");
        try printEscapedText(out, l1_out);
        try out.writeByte('\n');

        const l2_a0_hier = try training.generateTextPhoton(gpa, &l2_a0_w, .hier_gen, prompt_txt, gen_tokens, sampled_cfg);
        defer gpa.free(l2_a0_hier);
        try out.writeAll("  PHOTON L2 a0 HierGen : ");
        try printEscapedText(out, l2_a0_hier);
        try out.writeByte('\n');

        const l2_a0_rec = try training.generateTextPhoton(gpa, &l2_a0_w, .rec_gen, prompt_txt, gen_tokens, sampled_cfg);
        defer gpa.free(l2_a0_rec);
        try out.writeAll("  PHOTON L2 a0 RecGen  : ");
        try printEscapedText(out, l2_a0_rec);
        try out.writeByte('\n');

        const l2_a25_hier = try training.generateTextPhoton(gpa, &l2_a25_w, .hier_gen, prompt_txt, gen_tokens, sampled_cfg);
        defer gpa.free(l2_a25_hier);
        try out.writeAll("  PHOTON L2 a25 HierGen: ");
        try printEscapedText(out, l2_a25_hier);
        try out.writeByte('\n');

        const l2_a25_rec = try training.generateTextPhoton(gpa, &l2_a25_w, .rec_gen, prompt_txt, gen_tokens, sampled_cfg);
        defer gpa.free(l2_a25_rec);
        try out.writeAll("  PHOTON L2 a25 RecGen : ");
        try printEscapedText(out, l2_a25_rec);
        try out.writeByte('\n');
    }

    try out.flush();
}
