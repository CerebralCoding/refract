const std = @import("std");
const Io = std.Io;
const refract = @import("refract");

const photon = refract.photon;
const model = refract.model;
const generation = refract.generation;
const training = refract.training;
const corpus = training.corpus;

const CliOptions = struct {
    out_dir: ?[]const u8 = null,
    steps: usize = 900,
    batch_size: usize = 8,
    seq_len: usize = 64,
    seed: u64 = 202605,
    gen_tokens: usize = 64,
    lr: f32 = 5e-3,
    min_lr: f32 = 2e-4,
    warmup_steps: usize = 70,
    weight_decay: f32 = 0.01,
};

fn parseArgs(args: []const []const u8) !?CliOptions {
    var opts = CliOptions{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return null;
        } else if (std.mem.eql(u8, arg, "--out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.out_dir = args[i];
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
        } else {
            return error.InvalidArguments;
        }
    }
    if (opts.seq_len < 8 or opts.seq_len % 4 != 0) return error.InvalidArguments;
    if (opts.batch_size == 0 or opts.steps == 0) return error.InvalidArguments;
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    const opts = parseArgs(args) catch {
        try out.writeAll("Usage: refract-train [--out <dir>] [--steps <N>] [--batch <B>] [--seq-len <T>] [--seed <S>] [--gen-tokens <K>] [--lr <F>]\n");
        try out.flush();
        std.process.exit(2);
    } orelse {
        try out.writeAll(
            \\Refract Gate G5 Pure-Zig Training & Consistency Benchmark
            \\
            \\Usage:
            \\  zig build train -Doptimize=ReleaseFast -- [options]
            \\
            \\Options:
            \\  --out <dir>         Optional directory to export trained RFRT v1 .rfrt checkpoints
            \\  --steps <N>         Optimizer steps per model (default: 900)
            \\  --batch <B>         Sequences per step (default: 8)
            \\  --seq-len <T>       Sequence window length divisible by 4 (default: 64)
            \\  --seed <S>          Deterministic base seed (default: 202605)
            \\  --gen-tokens <K>    Generated completion tokens per prompt (default: 64)
            \\  --lr <F>            Peak AdamW learning rate (default: 0.005)
            \\  --help, -h          Show this help message
            \\
        );
        try out.flush();
        return;
    };

    const vocab_size: usize = model.ByteTokenizer.VOCAB_SIZE;
    const train_tokens = try corpus.encodeText(gpa, corpus.TRAIN_CORPUS);
    defer gpa.free(train_tokens);
    const val_tokens = try corpus.encodeText(gpa, corpus.VAL_CORPUS);
    defer gpa.free(val_tokens);

    const train_eval_windows = try corpus.buildEvalWindows(gpa, train_tokens, opts.seq_len, opts.seq_len);
    defer gpa.free(train_eval_windows);
    const val_eval_windows = try corpus.buildEvalWindows(gpa, val_tokens, opts.seq_len, opts.seq_len / 2);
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
        .lr = opts.lr,
        .min_lr = opts.min_lr,
        .beta1 = 0.9,
        .beta2 = 0.999,
        .eps = 1e-8,
        .weight_decay = opts.weight_decay,
        .grad_clip_norm = 1.0,
        .warmup_steps = @min(opts.warmup_steps, opts.steps / 4),
        .total_steps = opts.steps,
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
        opts.steps,
        opts.batch_size,
        opts.seq_len,
        opts.steps * opts.batch_size * (opts.seq_len - 1),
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
        .steps = opts.steps,
        .batch_size = opts.batch_size,
        .seq_len = opts.seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
    });

    // 2. L=1 PHOTON (Block Transformer equivalent, C=[2], R=[2])
    var l1_w = try training.initTrainablePhotonWeights(gpa, photon_l1_cfg, opts.seed + 2);
    defer l1_w.deinit();
    const l1_summary = try training.trainPhoton(gpa, &l1_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = opts.steps,
        .batch_size = opts.batch_size,
        .seq_len = opts.seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
    });
    var l1_ckpt = try training.exportLearnedCheckpointBytes(gpa, &l1_w, opts.seed + 2, @intCast(opts.seq_len * 4));
    defer l1_ckpt.deinit();
    try writeCheckpointIfRequested(io, opts.out_dir, "photon_l1.rfrt", l1_ckpt.bytes);

    // 3. L=2 PHOTON (C=[2,2], R=[2,2], alpha=0.0)
    var l2_a0_w = try training.initTrainablePhotonWeights(gpa, photon_l2_cfg, opts.seed + 3);
    defer l2_a0_w.deinit();
    const l2_a0_summary = try training.trainPhoton(gpa, &l2_a0_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = opts.steps,
        .batch_size = opts.batch_size,
        .seq_len = opts.seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
    });
    var l2_a0_ckpt = try training.exportLearnedCheckpointBytes(gpa, &l2_a0_w, opts.seed + 3, @intCast(opts.seq_len * 4));
    defer l2_a0_ckpt.deinit();
    try writeCheckpointIfRequested(io, opts.out_dir, "photon_l2_alpha0.rfrt", l2_a0_ckpt.bytes);

    // 4. L=2 PHOTON (C=[2,2], R=[2,2], alpha=0.25, stop_grad_target=true per LossConfig default)
    var l2_a25_w = try training.initTrainablePhotonWeights(gpa, photon_l2_cfg, opts.seed + 3);
    defer l2_a25_w.deinit();
    const l2_a25_summary = try training.trainPhoton(gpa, &l2_a25_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = opts.steps,
        .batch_size = opts.batch_size,
        .seq_len = opts.seq_len,
        .seed = opts.seed + 100,
        .adamw = adamw_cfg,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
    });
    var l2_a25_ckpt = try training.exportLearnedCheckpointBytes(gpa, &l2_a25_w, opts.seed + 4, @intCast(opts.seq_len * 4));
    defer l2_a25_ckpt.deinit();
    try writeCheckpointIfRequested(io, opts.out_dir, "photon_l2_alpha025.rfrt", l2_a25_ckpt.bytes);

    // 5. L=2 PHOTON (C=[2,2], R=[2,2], alpha=0.25, stop_grad_target=false joint-grad ablation)
    var l2_a25_joint_w = try training.initTrainablePhotonWeights(gpa, photon_l2_cfg, opts.seed + 3);
    defer l2_a25_joint_w.deinit();
    const l2_a25_joint_summary = try training.trainPhoton(gpa, &l2_a25_joint_w, train_tokens, train_eval_windows, val_eval_windows, .{
        .steps = opts.steps,
        .batch_size = opts.batch_size,
        .seq_len = opts.seq_len,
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
    try out.print("\n--- Verified Learned RFRT v1 Checkpoints (is_synthetic_fixture=false) ---\n", .{});
    try out.print("photon_l1.rfrt          : bytes={d} params={d} sha256={s}\n", .{ l1_ckpt.bytes.len, l1_ckpt.total_params, l1_hex });
    try out.print("photon_l2_alpha0.rfrt   : bytes={d} params={d} sha256={s}\n", .{ l2_a0_ckpt.bytes.len, l2_a0_ckpt.total_params, l2_a0_hex });
    try out.print("photon_l2_alpha025.rfrt : bytes={d} params={d} sha256={s}\n", .{ l2_a25_ckpt.bytes.len, l2_a25_ckpt.total_params, l2_a25_hex });

    // Independent HierGen vs RecGen Drift Evaluation (L=2 alpha=0.0 vs alpha=0.25 sg & joint)
    const drift_a0_eager = try training.evalMultiPromptDrift(gpa, &l2_a0_w, &corpus.EVAL_PROMPTS, .hier_gen, .rec_gen, opts.gen_tokens);
    const drift_a25_eager = try training.evalMultiPromptDrift(gpa, &l2_a25_w, &corpus.EVAL_PROMPTS, .hier_gen, .rec_gen, opts.gen_tokens);
    const drift_a25j_eager = try training.evalMultiPromptDrift(gpa, &l2_a25_joint_w, &corpus.EVAL_PROMPTS, .hier_gen, .rec_gen, opts.gen_tokens);
    const drift_a0_meta = try training.evalMultiPromptDrift(gpa, &l2_a0_w, &corpus.EVAL_PROMPTS, .hier_gen_meta, .rec_gen, opts.gen_tokens);
    const drift_a25_meta = try training.evalMultiPromptDrift(gpa, &l2_a25_w, &corpus.EVAL_PROMPTS, .hier_gen_meta, .rec_gen, opts.gen_tokens);
    const drift_a25j_meta = try training.evalMultiPromptDrift(gpa, &l2_a25_joint_w, &corpus.EVAL_PROMPTS, .hier_gen_meta, .rec_gen, opts.gen_tokens);

    try out.print("\n--- Independent HierGen vs RecGen Drift ({d} prompts x {d} greedy tokens = {d} steps) ---\n", .{
        corpus.EVAL_PROMPTS.len,
        opts.gen_tokens,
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
    try out.print("\n--- Verbatim Greedy Completions ({d} tokens) ---\n", .{opts.gen_tokens});
    for (corpus.EVAL_PROMPTS, 0..) |prompt_txt, idx| {
        try out.print("\n[Prompt {d}] \"", .{idx + 1});
        try printEscapedText(out, prompt_txt);
        try out.writeAll("\"\n");

        const v_out = try training.generateTextVanilla(gpa, &vanilla_w, prompt_txt, opts.gen_tokens, greedy);
        defer gpa.free(v_out);
        try out.writeAll("  Vanilla              : ");
        try printEscapedText(out, v_out);
        try out.writeByte('\n');

        const l1_out = try training.generateTextPhoton(gpa, &l1_w, .hier_gen, prompt_txt, opts.gen_tokens, greedy);
        defer gpa.free(l1_out);
        try out.writeAll("  PHOTON L1 (HierGen)  : ");
        try printEscapedText(out, l1_out);
        try out.writeByte('\n');

        const l2_a0_hier = try training.generateTextPhoton(gpa, &l2_a0_w, .hier_gen, prompt_txt, opts.gen_tokens, greedy);
        defer gpa.free(l2_a0_hier);
        try out.writeAll("  PHOTON L2 a0 HierGen : ");
        try printEscapedText(out, l2_a0_hier);
        try out.writeByte('\n');

        const l2_a0_rec = try training.generateTextPhoton(gpa, &l2_a0_w, .rec_gen, prompt_txt, opts.gen_tokens, greedy);
        defer gpa.free(l2_a0_rec);
        try out.writeAll("  PHOTON L2 a0 RecGen  : ");
        try printEscapedText(out, l2_a0_rec);
        try out.writeByte('\n');

        const l2_a25_hier = try training.generateTextPhoton(gpa, &l2_a25_w, .hier_gen, prompt_txt, opts.gen_tokens, greedy);
        defer gpa.free(l2_a25_hier);
        try out.writeAll("  PHOTON L2 a25 HierGen: ");
        try printEscapedText(out, l2_a25_hier);
        try out.writeByte('\n');

        const l2_a25_rec = try training.generateTextPhoton(gpa, &l2_a25_w, .rec_gen, prompt_txt, opts.gen_tokens, greedy);
        defer gpa.free(l2_a25_rec);
        try out.writeAll("  PHOTON L2 a25 RecGen : ");
        try printEscapedText(out, l2_a25_rec);
        try out.writeByte('\n');
    }

    // Verbatim Seeded Temperature-Sampled Completions (temp=0.7, top_k=12)
    try out.print("\n--- Verbatim Seeded Sampled Completions ({d} tokens, temp=0.70, top_k=12, seed={d}) ---\n", .{
        opts.gen_tokens,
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

        const v_out = try training.generateTextVanilla(gpa, &vanilla_w, prompt_txt, opts.gen_tokens, sampled_cfg);
        defer gpa.free(v_out);
        try out.writeAll("  Vanilla              : ");
        try printEscapedText(out, v_out);
        try out.writeByte('\n');

        const l1_out = try training.generateTextPhoton(gpa, &l1_w, .hier_gen, prompt_txt, opts.gen_tokens, sampled_cfg);
        defer gpa.free(l1_out);
        try out.writeAll("  PHOTON L1 (HierGen)  : ");
        try printEscapedText(out, l1_out);
        try out.writeByte('\n');

        const l2_a0_hier = try training.generateTextPhoton(gpa, &l2_a0_w, .hier_gen, prompt_txt, opts.gen_tokens, sampled_cfg);
        defer gpa.free(l2_a0_hier);
        try out.writeAll("  PHOTON L2 a0 HierGen : ");
        try printEscapedText(out, l2_a0_hier);
        try out.writeByte('\n');

        const l2_a0_rec = try training.generateTextPhoton(gpa, &l2_a0_w, .rec_gen, prompt_txt, opts.gen_tokens, sampled_cfg);
        defer gpa.free(l2_a0_rec);
        try out.writeAll("  PHOTON L2 a0 RecGen  : ");
        try printEscapedText(out, l2_a0_rec);
        try out.writeByte('\n');

        const l2_a25_hier = try training.generateTextPhoton(gpa, &l2_a25_w, .hier_gen, prompt_txt, opts.gen_tokens, sampled_cfg);
        defer gpa.free(l2_a25_hier);
        try out.writeAll("  PHOTON L2 a25 HierGen: ");
        try printEscapedText(out, l2_a25_hier);
        try out.writeByte('\n');

        const l2_a25_rec = try training.generateTextPhoton(gpa, &l2_a25_w, .rec_gen, prompt_txt, opts.gen_tokens, sampled_cfg);
        defer gpa.free(l2_a25_rec);
        try out.writeAll("  PHOTON L2 a25 RecGen : ");
        try printEscapedText(out, l2_a25_rec);
        try out.writeByte('\n');
    }

    try out.flush();
}
