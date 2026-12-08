const std = @import("std");
const Io = std.Io;
const refract = @import("refract");

const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const calibrate = conversion.calibrate;

const CliOptions = struct {
    hf_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M",
    corpus_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2",
    out_dir: []const u8 = "/Users/sebastian/Developer/refract/zig-out/models",
    preset: conv_init.ConversionPreset = .auto,
    seq_len: usize = 64,
    batch_size: usize = 8,
    train_windows_cap: usize = 256,
    eval_windows_cap: usize = 24,
    arm_b_steps: usize = 120,
    arm_c_steps: usize = 120,
    adapter_lr: f32 = 1e-3,
    arm_c_lr: f32 = 5e-4,
    backbone_lr_scale: f32 = 0.1,
    distill_temp: f32 = 2.0,
    alpha: f32 = 0.25,
    gen_tokens: usize = 32,
    drift_tokens: usize = 32,
    threads: usize = 0,
    seed: u64 = 42,
    prompt: []const u8 = "The history of science ",
};

fn parseArgs(args: []const []const u8) !?CliOptions {
    var opts = CliOptions{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return null;
        } else if (std.mem.eql(u8, arg, "--hf-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.hf_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--corpus-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.corpus_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--out-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--preset")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.preset = conv_init.ConversionPreset.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--batch")) {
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
        } else if (std.mem.eql(u8, arg, "--arm-b-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.arm_b_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--arm-c-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.arm_c_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--adapter-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.adapter_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--arm-c-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.arm_c_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--alpha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.alpha = try std.fmt.parseFloat(f32, args[i]);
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
        } else {
            return error.InvalidArguments;
        }
    }
    if (opts.seq_len < 16 or opts.seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.batch_size == 0) return error.InvalidArguments;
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

/// Computes max absolute difference across all frozen Arm B weights (`dec_embed`, `lm_head`, and all Transformer layers).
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    const opts = parseArgs(args) catch {
        try out.writeAll("Usage: refract-convert [--preset <auto|smol135m|smol360m>] [--hf-dir <dir>] [--corpus-dir <dir>] [--out-dir <dir>] [--seq-len <T>] [--batch <B>] [--arm-b-steps <N>] [--arm-c-steps <N>] [--threads <K>]\n");
        try out.flush();
        std.process.exit(2);
    } orelse {
        try out.writeAll(
            \\Refract Pure-Zig Dense LlamaForCausalLM -> PHOTON Conversion & Distillation Pipeline
            \\
            \\Usage:
            \\  zig build convert -Doptimize=ReleaseFast -- [options]
            \\
            \\Options:
            \\  --preset <auto|smol135m|smol360m>  Target PHOTON preset (default: auto from config.json)
            \\  --hf-dir <dir>         HF teacher directory (config.json, tokenizer.json, model.safetensors)
            \\  --corpus-dir <dir>     WikiText-2 HF Datasets Server JSON directory (train_*.json, val_*.json)
            \\  --out-dir <dir>        Output directory for validated RFRT v1 .rfrt checkpoints
            \\  --seq-len <T>          Sequence length divisible by 16 (default: 64)
            \\  --batch <B>            Sequences per optimizer step (default: 8)
            \\  --train-windows <N>    Max training windows for distillation cache (default: 256)
            \\  --eval-windows <N>     Held-out validation windows (default: 24)
            \\  --arm-b-steps <N>      Arm B frozen-backbone adapter steps (default: 120)
            \\  --arm-c-steps <N>      Arm C selective-unfreeze steps per alpha (0 to skip; default: 120)
            \\  --adapter-lr <F>       Arm B peak adapter LR (default: 0.001)
            \\  --arm-c-lr <F>         Arm C peak adapter LR (default: 0.0005)
            \\  --alpha <F>            Primary L_rec weight (default: 0.25)
            \\  --gen-tokens <K>       Generated tokens per prompt (default: 32)
            \\  --drift-tokens <K>     Rollout steps for HierGen vs RecGen drift (default: 32)
            \\  --threads <K>          CPU worker threads (default: auto up to 16)
            \\  --seed <S>             Deterministic RNG seed (default: 42)
            \\  --prompt <text>        Primary evaluation prompt (default: "The history of science ")
            \\
        );
        try out.flush();
        return;
    };

    const num_threads = if (opts.threads > 0) opts.threads else teacher.defaultThreadCount(16);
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
    const total_steps_label: usize = if (opts.arm_c_steps > 0) 6 else 5;

    try out.print("=== Refract Pure-Zig {s} -> {s} Conversion (preset={s}, resolved={s}) ===\n", .{
        spec.teacher_label,
        spec.target_label,
        opts.preset.name(),
        spec.resolved_preset.name(),
    });
    try out.print("hf_dir={s}\ncorpus_dir={s}\nout_dir={s}\n", .{ opts.hf_dir, opts.corpus_dir, opts.out_dir });
    try out.print("threads={d} seq_len={d} batch={d} arm_b_steps={d} arm_c_steps={d} alpha={d:.2} tau={d:.1} seed={d}\n", .{
        num_threads,
        opts.seq_len,
        opts.batch_size,
        opts.arm_b_steps,
        opts.arm_c_steps,
        opts.alpha,
        opts.distill_temp,
        opts.seed,
    });
    try out.print("partition: L=2 C=[4,4] R=[2,2] D_0_enc={d} D={d} d_ff={d} n_layers={d}/stack enc1={d}..{d} enc2={d}..{d} dec2={d}..{d} dec1={d}..{d} dropped_layers={d}\n\n", .{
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
    try out.print("[1/{d}] Loaded {s} teacher ({d} params, {d} layers, D={d}, d_ff={d}, GQA={d}/{d}, head_dim={d}, V={d}, tied={}) + BPE tokenizer ({d} vocab, {d} merges) in {d:.2}s\n", .{
        total_steps_label,
        spec.teacher_label,
        t_weights.totalParams(),
        t_weights.config.n_layers,
        t_weights.config.d_model,
        t_weights.config.d_ff,
        t_weights.config.n_heads,
        t_weights.config.n_kv_heads,
        t_weights.config.head_dim,
        t_weights.config.vocab_size,
        t_weights.config.tie_word_embeddings,
        tok.vocabSize(),
        tok.mergeCount(),
        formatSec(nowNs() -| t_load_start),
    });
    try out.flush();

    // 2. Load & Tokenize WikiText-2 Train and Held-Out Validation Splits
    const t_corp_start = nowNs();
    const train_tokens = try calibrate.loadWikiTextSplit(gpa, io, opts.corpus_dir, "train_", &tok);
    defer gpa.free(train_tokens);
    const val_tokens = try calibrate.loadWikiTextSplit(gpa, io, opts.corpus_dir, "val_", &tok);
    defer gpa.free(val_tokens);

    const train_windows = try calibrate.buildPackedWindows(gpa, train_tokens, opts.seq_len, opts.seq_len, opts.train_windows_cap);
    defer gpa.free(train_windows);
    const val_windows = try calibrate.buildPackedWindows(gpa, val_tokens, opts.seq_len, opts.seq_len, opts.eval_windows_cap);
    defer gpa.free(val_windows);

    try out.print("[2/{d}] Tokenized WikiText-2 (Salesforce/wikitext wikitext-2-raw-v1): train_tokens={d} ({d} windows x {d}), val_tokens={d} ({d} held-out windows x {d}) in {d:.2}s\n", .{
        total_steps_label,
        train_tokens.len,
        train_windows.len,
        opts.seq_len,
        val_tokens.len,
        val_windows.len,
        opts.seq_len,
        formatSec(nowNs() -| t_corp_start),
    });
    try out.flush();

    // 3. Arm 0: Exact Dense Teacher Evaluation & Verbatim English Completion
    const t_arm0_start = nowNs();
    const arm0_eval = try teacher.evalTeacherTokenNll(gpa, &t_weights, val_windows, num_threads);

    const prompt_ids = try tok.encode(gpa, opts.prompt);
    defer gpa.free(prompt_ids);
    const arm0_gen_ids = try teacher.generateGreedy(gpa, &t_weights, prompt_ids, opts.gen_tokens, tok.eosId(), num_threads);
    defer gpa.free(arm0_gen_ids);
    const arm0_gen_text = try tok.decode(gpa, arm0_gen_ids);
    defer gpa.free(arm0_gen_text);

    const prose_prompt = "The history of science is";
    const prose_ids = try tok.encode(gpa, prose_prompt);
    defer gpa.free(prose_ids);
    const arm0_prose_ids = try teacher.generateGreedy(gpa, &t_weights, prose_ids, opts.gen_tokens, tok.eosId(), num_threads);
    defer gpa.free(arm0_prose_ids);
    const arm0_prose_text = try tok.decode(gpa, arm0_prose_ids);
    defer gpa.free(arm0_prose_text);

    try out.print("[3/{d}] Arm 0 (Teacher {s}): val_nll={d:.4} val_ppl={d:.3} (targets={d}) in {d:.2}s\n", .{
        total_steps_label,
        spec.teacher_label,
        arm0_eval.token_nll,
        arm0_eval.perplexity,
        arm0_eval.total_targets,
        formatSec(nowNs() -| t_arm0_start),
    });
    try out.writeAll("      Arm 0 greedy [prompt 1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm0_gen_text);
    try out.writeAll("\"\n      Arm 0 greedy [prompt 2]: \"");
    try printEscaped(out, prose_prompt);
    try printEscaped(out, arm0_prose_text);
    try out.writeAll("\"\n");
    try out.flush();

    // Compute empirical mean hidden state of top encoder teacher layer for `start_latent` initialization
    const calib_count = @min(val_windows.len, 4);
    const start_latent_mean = try teacher.computeEmpiricalLayerMean(
        gpa,
        &t_weights,
        train_windows[0..@min(train_windows.len, @max(calib_count, 4))],
        spec.top_enc_teacher_layer,
        num_threads,
    );
    defer gpa.free(start_latent_mean);

    // 4. Arm A: Zero-Init Control (0 gradient steps)
    const t_arma_start = nowNs();
    var arm_a_w = try conv_init.initPhotonFromTeacher(gpa, &t_weights, target_cfg, .{
        .seed = opts.seed,
        .use_svd_enc_embed = true,
        .start_latent_mean = start_latent_mean,
        .num_threads = num_threads,
    });
    defer arm_a_w.deinit();

    var fname_buf: [160]u8 = undefined;
    const arm_a_fname = std.fmt.bufPrint(&fname_buf, "{s}-zero-init.rfrt", .{spec.file_prefix}) catch unreachable;
    const arm_a_export = try conv_init.exportConvertedCheckpointFile(
        gpa,
        io,
        &arm_a_w,
        opts.out_dir,
        arm_a_fname,
        opts.seed,
        max_seq_len_u32,
    );
    const arm_a_eval = try calibrate.evalPhotonFast(gpa, &arm_a_w, val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, num_threads);
    const arm_a_drift = try calibrate.evalBpeRolloutDrift(gpa, &arm_a_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens);
    const arm_a_hier_text = try calibrate.generatePhotonBpeText(gpa, &arm_a_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_a_hier_text);
    const arm_a_rec_text = try calibrate.generatePhotonBpeText(gpa, &arm_a_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_a_rec_text);

    try out.print("[4/{d}] Arm A (Zero-Init {s}): params={d} bytes={d} val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} drift_kl={d:.4} agree={d:.1}% sha256={s} ({d:.2}s)\n", .{
        total_steps_label,
        spec.target_label,
        arm_a_export.total_params,
        arm_a_export.byte_size,
        arm_a_eval.token_nll,
        arm_a_eval.perplexity,
        arm_a_eval.rec_loss,
        arm_a_drift.mean_kl_divergence,
        arm_a_drift.token_agreement_rate * 100.0,
        arm_a_export.formatHex(),
        formatSec(nowNs() -| t_arma_start),
    });
    try out.writeAll("      Arm A HierGen: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_a_hier_text);
    try out.writeAll("\"\n      Arm A RecGen : \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_a_rec_text);
    try out.writeAll("\"\n");
    try out.flush();

    // Precompute teacher top-K soft targets once for Arm B (& optional Arm C) distillation
    const t_distill_start = nowNs();
    try out.print("\n[Precompute] Caching teacher top-{d} soft targets (tau={d:.1}) for {d} train windows...\n", .{
        calibrate.DISTILL_TOP_K,
        opts.distill_temp,
        train_windows.len,
    });
    try out.flush();
    var distill_cache = try calibrate.precomputeTeacherDistillCache(
        gpa,
        &t_weights,
        train_windows,
        opts.distill_temp,
        calibrate.DISTILL_TOP_K,
        num_threads,
    );
    defer distill_cache.deinit();
    try out.print("  Done in {d:.2}s.\n\n", .{formatSec(nowNs() -| t_distill_start)});
    try out.flush();

    // 5. Arm B: Frozen-Backbone Adapter Calibration
    var arm_b_w = try arm_a_w.clone(gpa);
    defer arm_b_w.deinit();

    const arm_b_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
    try out.print("[5/{d}] Arm B (Frozen-Backbone Adapter Calibration: trainable={d} / {d}, alpha={d:.2}, steps={d})...\n", .{
        total_steps_label,
        arm_b_mask.countTrainableParams(&arm_b_w),
        arm_b_w.totalParams(),
        opts.alpha,
        opts.arm_b_steps,
    });
    try out.flush();

    const arm_b_summary = try calibrate.calibratePhoton(
        gpa,
        &arm_b_w,
        arm_b_mask,
        train_windows,
        &distill_cache,
        val_windows,
        .{
            .steps = opts.arm_b_steps,
            .batch_size = opts.batch_size,
            .seed = opts.seed + 100,
            .num_threads = num_threads,
            .adapter_lr = opts.adapter_lr,
            .min_lr = opts.adapter_lr * 0.1,
            .backbone_lr_scale = 0.0,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.arm_b_steps / 8, 1),
            .distill = .{
                .lambda_ce = 0.5,
                .lambda_kl = 0.5,
                .temperature = opts.distill_temp,
                .loss_cfg = .{ .alpha = opts.alpha, .stop_grad_target = true },
            },
            .log_every = @max(opts.arm_b_steps / 6, 1),
        },
        out,
    );

    const frozen_delta = try maxFrozenDelta(&arm_a_w, &arm_b_w);
    const arm_b_fname = std.fmt.bufPrint(&fname_buf, "{s}-arm-b.rfrt", .{spec.file_prefix}) catch unreachable;
    const arm_b_export = try conv_init.exportConvertedCheckpointFile(
        gpa,
        io,
        &arm_b_w,
        opts.out_dir,
        arm_b_fname,
        opts.seed + 100,
        max_seq_len_u32,
    );
    const arm_b_drift = try calibrate.evalBpeRolloutDrift(gpa, &arm_b_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens);
    const arm_b_meta_drift = try calibrate.evalBpeRolloutDrift(gpa, &arm_b_w, &tok, opts.prompt, .hier_gen_meta, .rec_gen, opts.drift_tokens);
    const arm_b_hier_text = try calibrate.generatePhotonBpeText(gpa, &arm_b_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_b_hier_text);
    const arm_b_rec_text = try calibrate.generatePhotonBpeText(gpa, &arm_b_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_b_rec_text);
    const arm_b_prose_hier = try calibrate.generatePhotonBpeText(gpa, &arm_b_w, &tok, .hier_gen, prose_prompt, opts.gen_tokens);
    defer gpa.free(arm_b_prose_hier);
    const arm_b_prose_rec = try calibrate.generatePhotonBpeText(gpa, &arm_b_w, &tok, .rec_gen, prose_prompt, opts.gen_tokens);
    defer gpa.free(arm_b_prose_rec);

    try out.print("  Arm B Done: bytes={d} val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} frozen_max_delta={e:.2} drift_kl={d:.4} agree={d:.1}% sha256={s} ({d:.2}s)\n", .{
        arm_b_export.byte_size,
        arm_b_summary.val_eval.token_nll,
        arm_b_summary.val_eval.perplexity,
        arm_b_summary.val_eval.rec_loss,
        frozen_delta,
        arm_b_drift.mean_kl_divergence,
        arm_b_drift.token_agreement_rate * 100.0,
        arm_b_export.formatHex(),
        formatSec(arm_b_summary.elapsed_ns),
    });
    try out.writeAll("      Arm B HierGen [p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_b_hier_text);
    try out.writeAll("\"\n      Arm B RecGen  [p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_b_rec_text);
    try out.writeAll("\"\n      Arm B HierGen [p2]: \"");
    try printEscaped(out, prose_prompt);
    try printEscaped(out, arm_b_prose_hier);
    try out.writeAll("\"\n      Arm B RecGen  [p2]: \"");
    try printEscaped(out, prose_prompt);
    try printEscaped(out, arm_b_prose_rec);
    try out.writeAll("\"\n\n");
    try out.flush();

    if (opts.arm_c_steps == 0) {
        try out.print("=== Final {s} -> {s} Summary Table (Held-Out WikiText-2, {d} targets) ===\n", .{
            spec.teacher_label,
            spec.target_label,
            arm0_eval.total_targets,
        });
        try out.print("arm                       | params      | trainable  | val_nll | val_ppl  | val_lrec | hier_rec_kl | max_logit | cos_dist | agree\n", .{});
        try out.print("--------------------------+-------------+------------+---------+----------+----------+-------------+-----------+----------+------\n", .{});
        try out.print("Arm 0 (Teacher)           | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} |           - |         - |        - |     -\n", .{
            t_weights.totalParams(),
            @as(u64, 0),
            arm0_eval.token_nll,
            arm0_eval.perplexity,
            arm0_eval.rec_loss,
        });
        try out.print("Arm A (Zero-Init)         | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
            arm_a_export.total_params,
            @as(u64, 0),
            arm_a_eval.token_nll,
            arm_a_eval.perplexity,
            arm_a_eval.rec_loss,
            arm_a_drift.mean_kl_divergence,
            arm_a_drift.max_logit_abs_diff,
            arm_a_drift.mean_rec_cosine_distance,
            arm_a_drift.token_agreement_rate * 100.0,
        });
        try out.print("Arm B (Adapters Frozen)   | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
            arm_b_export.total_params,
            arm_b_summary.trainable_params,
            arm_b_summary.val_eval.token_nll,
            arm_b_summary.val_eval.perplexity,
            arm_b_summary.val_eval.rec_loss,
            arm_b_drift.mean_kl_divergence,
            arm_b_drift.max_logit_abs_diff,
            arm_b_drift.mean_rec_cosine_distance,
            arm_b_drift.token_agreement_rate * 100.0,
        });
        try out.print("Arm B (meta vs rec a={d:.2}) |           - |          - |       - |        - |        - | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
            opts.alpha,
            arm_b_meta_drift.mean_kl_divergence,
            arm_b_meta_drift.max_logit_abs_diff,
            arm_b_meta_drift.mean_rec_cosine_distance,
            arm_b_meta_drift.token_agreement_rate * 100.0,
        });
        try out.print("\nTotal conversion wall-clock: {d:.2}s\n", .{formatSec(nowNs() -| t_pipeline_start)});
        try out.flush();
        return;
    }

    // 6a. Arm C (alpha = 0.0 ablation — Selective Unfreeze starting from Arm B)
    const arm_c_mask = calibrate.TrainableMask.armCSelectiveUnfreeze(&target_cfg);

    var arm_c_a0_w = try arm_b_w.clone(gpa);
    defer arm_c_a0_w.deinit();

    try out.print("[6a/6] Arm C (Selective Unfreeze, alpha=0.00 ablation: trainable={d} / {d}, steps={d})...\n", .{
        arm_c_mask.countTrainableParams(&arm_c_a0_w),
        arm_c_a0_w.totalParams(),
        opts.arm_c_steps,
    });
    try out.flush();

    const arm_c_a0_summary = try calibrate.calibratePhoton(
        gpa,
        &arm_c_a0_w,
        arm_c_mask,
        train_windows,
        &distill_cache,
        val_windows,
        .{
            .steps = opts.arm_c_steps,
            .batch_size = opts.batch_size,
            .seed = opts.seed + 200,
            .num_threads = num_threads,
            .adapter_lr = opts.arm_c_lr,
            .min_lr = opts.arm_c_lr * 0.1,
            .backbone_lr_scale = opts.backbone_lr_scale,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.arm_c_steps / 8, 1),
            .distill = .{
                .lambda_ce = 0.5,
                .lambda_kl = 0.5,
                .temperature = opts.distill_temp,
                .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true },
            },
            .log_every = @max(opts.arm_c_steps / 6, 1),
        },
        out,
    );
    const arm_c_a0_fname = std.fmt.bufPrint(&fname_buf, "{s}-arm-c-alpha0.rfrt", .{spec.file_prefix}) catch unreachable;
    const arm_c_a0_export = try conv_init.exportConvertedCheckpointFile(
        gpa,
        io,
        &arm_c_a0_w,
        opts.out_dir,
        arm_c_a0_fname,
        opts.seed + 200,
        max_seq_len_u32,
    );
    const arm_c_a0_drift = try calibrate.evalBpeRolloutDrift(gpa, &arm_c_a0_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens);
    const arm_c_a0_hier_text = try calibrate.generatePhotonBpeText(gpa, &arm_c_a0_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_c_a0_hier_text);
    const arm_c_a0_rec_text = try calibrate.generatePhotonBpeText(gpa, &arm_c_a0_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_c_a0_rec_text);

    try out.print("  Arm C (a=0.00) Done: val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} drift_kl={d:.4} agree={d:.1}% sha256={s} ({d:.2}s)\n", .{
        arm_c_a0_summary.val_eval.token_nll,
        arm_c_a0_summary.val_eval.perplexity,
        arm_c_a0_summary.val_eval.rec_loss,
        arm_c_a0_drift.mean_kl_divergence,
        arm_c_a0_drift.token_agreement_rate * 100.0,
        arm_c_a0_export.formatHex(),
        formatSec(arm_c_a0_summary.elapsed_ns),
    });
    try out.writeAll("      Arm C(a=0) HierGen: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_c_a0_hier_text);
    try out.writeAll("\"\n      Arm C(a=0) RecGen : \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_c_a0_rec_text);
    try out.writeAll("\"\n\n");
    try out.flush();

    // 6b. Arm C (alpha = opts.alpha primary — Selective Unfreeze starting from Arm B)
    var arm_c_w = try arm_b_w.clone(gpa);
    defer arm_c_w.deinit();

    try out.print("[6b/6] Arm C (Selective Unfreeze, alpha={d:.2} primary: trainable={d} / {d}, steps={d})...\n", .{
        opts.alpha,
        arm_c_mask.countTrainableParams(&arm_c_w),
        arm_c_w.totalParams(),
        opts.arm_c_steps,
    });
    try out.flush();

    const arm_c_summary = try calibrate.calibratePhoton(
        gpa,
        &arm_c_w,
        arm_c_mask,
        train_windows,
        &distill_cache,
        val_windows,
        .{
            .steps = opts.arm_c_steps,
            .batch_size = opts.batch_size,
            .seed = opts.seed + 200,
            .num_threads = num_threads,
            .adapter_lr = opts.arm_c_lr,
            .min_lr = opts.arm_c_lr * 0.1,
            .backbone_lr_scale = opts.backbone_lr_scale,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.arm_c_steps / 8, 1),
            .distill = .{
                .lambda_ce = 0.5,
                .lambda_kl = 0.5,
                .temperature = opts.distill_temp,
                .loss_cfg = .{ .alpha = opts.alpha, .stop_grad_target = true },
            },
            .log_every = @max(opts.arm_c_steps / 6, 1),
        },
        out,
    );
    const arm_c_fname = std.fmt.bufPrint(&fname_buf, "{s}-arm-c.rfrt", .{spec.file_prefix}) catch unreachable;
    const arm_c_export = try conv_init.exportConvertedCheckpointFile(
        gpa,
        io,
        &arm_c_w,
        opts.out_dir,
        arm_c_fname,
        opts.seed + 201,
        max_seq_len_u32,
    );
    const arm_c_drift = try calibrate.evalBpeRolloutDrift(gpa, &arm_c_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens);
    const arm_c_meta_drift = try calibrate.evalBpeRolloutDrift(gpa, &arm_c_w, &tok, opts.prompt, .hier_gen_meta, .rec_gen, opts.drift_tokens);
    const arm_c_hier_text = try calibrate.generatePhotonBpeText(gpa, &arm_c_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_c_hier_text);
    const arm_c_rec_text = try calibrate.generatePhotonBpeText(gpa, &arm_c_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(arm_c_rec_text);
    const arm_c_prose_hier = try calibrate.generatePhotonBpeText(gpa, &arm_c_w, &tok, .hier_gen, prose_prompt, opts.gen_tokens);
    defer gpa.free(arm_c_prose_hier);
    const arm_c_prose_rec = try calibrate.generatePhotonBpeText(gpa, &arm_c_w, &tok, .rec_gen, prose_prompt, opts.gen_tokens);
    defer gpa.free(arm_c_prose_rec);

    try out.print("  Arm C (a={d:.2}) Done: val_nll={d:.4} val_ppl={d:.3} val_lrec={d:.4} drift_kl={d:.4} agree={d:.1}% sha256={s} ({d:.2}s)\n", .{
        opts.alpha,
        arm_c_summary.val_eval.token_nll,
        arm_c_summary.val_eval.perplexity,
        arm_c_summary.val_eval.rec_loss,
        arm_c_drift.mean_kl_divergence,
        arm_c_drift.token_agreement_rate * 100.0,
        arm_c_export.formatHex(),
        formatSec(arm_c_summary.elapsed_ns),
    });
    try out.writeAll("      Arm C(a=0.25) HierGen [p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_c_hier_text);
    try out.writeAll("\"\n      Arm C(a=0.25) RecGen  [p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm_c_rec_text);
    try out.writeAll("\"\n      Arm C(a=0.25) HierGen [p2]: \"");
    try printEscaped(out, prose_prompt);
    try printEscaped(out, arm_c_prose_hier);
    try out.writeAll("\"\n      Arm C(a=0.25) RecGen  [p2]: \"");
    try printEscaped(out, prose_prompt);
    try printEscaped(out, arm_c_prose_rec);
    try out.writeAll("\"\n\n");

    // Final Summary Table
    try out.print("=== Final {s} -> {s} Summary Table (Held-Out WikiText-2, {d} targets) ===\n", .{
        spec.teacher_label,
        spec.target_label,
        arm0_eval.total_targets,
    });
    try out.print("arm                       | params      | trainable  | val_nll | val_ppl  | val_lrec | hier_rec_kl | max_logit | cos_dist | agree\n", .{});
    try out.print("--------------------------+-------------+------------+---------+----------+----------+-------------+-----------+----------+------\n", .{});
    try out.print("Arm 0 (Teacher)           | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} |           - |         - |        - |     -\n", .{
        t_weights.totalParams(),
        @as(u64, 0),
        arm0_eval.token_nll,
        arm0_eval.perplexity,
        arm0_eval.rec_loss,
    });
    try out.print("Arm A (Zero-Init)         | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
        arm_a_export.total_params,
        @as(u64, 0),
        arm_a_eval.token_nll,
        arm_a_eval.perplexity,
        arm_a_eval.rec_loss,
        arm_a_drift.mean_kl_divergence,
        arm_a_drift.max_logit_abs_diff,
        arm_a_drift.mean_rec_cosine_distance,
        arm_a_drift.token_agreement_rate * 100.0,
    });
    try out.print("Arm B (Adapters Frozen)   | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
        arm_b_export.total_params,
        arm_b_summary.trainable_params,
        arm_b_summary.val_eval.token_nll,
        arm_b_summary.val_eval.perplexity,
        arm_b_summary.val_eval.rec_loss,
        arm_b_drift.mean_kl_divergence,
        arm_b_drift.max_logit_abs_diff,
        arm_b_drift.mean_rec_cosine_distance,
        arm_b_drift.token_agreement_rate * 100.0,
    });
    try out.print("Arm C (Unfreeze a=0.00)   | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
        arm_c_a0_export.total_params,
        arm_c_a0_summary.trainable_params,
        arm_c_a0_summary.val_eval.token_nll,
        arm_c_a0_summary.val_eval.perplexity,
        arm_c_a0_summary.val_eval.rec_loss,
        arm_c_a0_drift.mean_kl_divergence,
        arm_c_a0_drift.max_logit_abs_diff,
        arm_c_a0_drift.mean_rec_cosine_distance,
        arm_c_a0_drift.token_agreement_rate * 100.0,
    });
    try out.print("Arm C (Unfreeze a={d:.2})   | {d:11} | {d:10} | {d:7.4} | {d:8.3} | {d:8.4} | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
        opts.alpha,
        arm_c_export.total_params,
        arm_c_summary.trainable_params,
        arm_c_summary.val_eval.token_nll,
        arm_c_summary.val_eval.perplexity,
        arm_c_summary.val_eval.rec_loss,
        arm_c_drift.mean_kl_divergence,
        arm_c_drift.max_logit_abs_diff,
        arm_c_drift.mean_rec_cosine_distance,
        arm_c_drift.token_agreement_rate * 100.0,
    });
    try out.print("Arm C (meta vs rec a={d:.2}) |           - |          - |       - |        - |        - | {d:11.4} | {d:9.4} | {d:8.4} | {d:4.1}%\n", .{
        opts.alpha,
        arm_c_meta_drift.mean_kl_divergence,
        arm_c_meta_drift.max_logit_abs_diff,
        arm_c_meta_drift.mean_rec_cosine_distance,
        arm_c_meta_drift.token_agreement_rate * 100.0,
    });
    try out.print("\nTotal conversion wall-clock: {d:.2}s\n", .{formatSec(nowNs() -| t_pipeline_start)});
    try out.flush();
}
