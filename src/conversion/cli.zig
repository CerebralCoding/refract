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
    layer_map: conv_init.LayerMapMode = .sequential,
    swa_window: u32 = 0,
    sparse_recall_k: u32 = 0,
    sparse_recall_k_explicit: bool = false,
    indexer_dim: u32 = 0,
    indexer_heads: u32 = 0,
    indexer_explicit: bool = false,
    indexer_loss_weight: f32 = 0.5,
    indexer_prose_loss_weight: f32 = 0.25,
    indexer_lr_scale: f32 = 5.0,
    upcycle_moe: bool = false,
    moe_experts: u32 = 8,
    moe_top_k: u32 = 2,
    moe_shared: u32 = 1,
    moe_intermediate: u32 = 512,
    moe_norm_topk_prob: bool = true,
    moe_alpha_lb: f32 = 0.01,
    moe_lr_scale: f32 = 1.0,
    needle_eval: bool = false,
    needle_eval_trials: usize = 64,
    needle_mix_ratio: f32 = 0.0,
    top_loops: u32 = 1,
    top_loops_explicit: bool = false,
    loop_lr_scale: f32 = 10.0,
    train_mtp_heads: u32 = 0,
    mtp_steps: usize = 1200,
    mtp_lr: f32 = 3e-3,
    mtp_lambda_ce: f32 = 0.2,
    mtp_lambda_kl: f32 = 0.8,
    ridge_init: bool = false,
    ridge_windows: usize = 64,
    ridge_lambda: f64 = 0.01,
    stage0_steps: usize = 0,
    stage0_lr: f32 = 1.5e-3,
    stage0_aux_weight: f32 = 0.05,
    kl_mode: metal_distill.KlMode = .topk64,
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
    rec_loss_mode: photon.RecLossMode = .cosine,
    rec_ema_decay: f32 = 0.996,
    rec_scheduled_p: f32 = 0.0,
    long_eval: bool = false,
    long_eval_seq_len: usize = 512,
    long_drift_tokens: usize = 192,
    eval_only: bool = false,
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
        } else if (std.mem.eql(u8, arg, "--layer-map")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.layer_map = conv_init.LayerMapMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--swa-window")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.swa_window = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--top-loops")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.top_loops = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.top_loops == 0) return error.InvalidArguments;
            opts.top_loops_explicit = true;
        } else if (std.mem.eql(u8, arg, "--loop-lr-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.loop_lr_scale = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.loop_lr_scale) or opts.loop_lr_scale < 0.0) {
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, arg, "--train-mtp-heads")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.train_mtp_heads = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.train_mtp_heads == 0 or opts.train_mtp_heads > photon.MAX_MTP_HEADS) {
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, arg, "--mtp-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.mtp_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--mtp-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.mtp_lr = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.mtp_lr) or opts.mtp_lr <= 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--mtp-lambda-ce")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.mtp_lambda_ce = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.mtp_lambda_ce) or opts.mtp_lambda_ce < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--mtp-lambda-kl")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.mtp_lambda_kl = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.mtp_lambda_kl) or opts.mtp_lambda_kl < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--sparse-recall-k")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.sparse_recall_k = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.sparse_recall_k > photon.MAX_SPARSE_RECALL_K) return error.InvalidArguments;
            opts.sparse_recall_k_explicit = true;
        } else if (std.mem.eql(u8, arg, "--indexer-dim")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.indexer_dim = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.indexer_dim > photon.MAX_LIGHTNING_INDEXER_DIM) return error.InvalidArguments;
            opts.indexer_explicit = true;
        } else if (std.mem.eql(u8, arg, "--indexer-heads")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.indexer_heads = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.indexer_heads > photon.MAX_LIGHTNING_INDEXER_HEADS) return error.InvalidArguments;
            opts.indexer_explicit = true;
        } else if (std.mem.eql(u8, arg, "--indexer-loss-weight")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.indexer_loss_weight = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.indexer_loss_weight) or opts.indexer_loss_weight < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--indexer-prose-loss-weight")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.indexer_prose_loss_weight = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.indexer_prose_loss_weight) or opts.indexer_prose_loss_weight < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--indexer-lr-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.indexer_lr_scale = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.indexer_lr_scale) or opts.indexer_lr_scale < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--upcycle-moe")) {
            opts.upcycle_moe = true;
        } else if (std.mem.eql(u8, arg, "--moe-experts")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.moe_experts = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.moe_experts == 0 or opts.moe_experts > photon.MAX_MOE_EXPERTS) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--moe-top-k")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.moe_top_k = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.moe_top_k == 0 or opts.moe_top_k > photon.MAX_MOE_TOP_K) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--moe-shared")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.moe_shared = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.moe_shared > photon.MAX_MOE_SHARED_EXPERTS) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--moe-intermediate")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.moe_intermediate = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.moe_intermediate == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--moe-no-norm-topk")) {
            opts.moe_norm_topk_prob = false;
        } else if (std.mem.eql(u8, arg, "--moe-alpha-lb")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.moe_alpha_lb = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.moe_alpha_lb) or opts.moe_alpha_lb < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--moe-lr-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.moe_lr_scale = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.moe_lr_scale) or opts.moe_lr_scale < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--needle-eval")) {
            opts.needle_eval = true;
        } else if (std.mem.eql(u8, arg, "--needle-eval-trials")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.needle_eval_trials = try std.fmt.parseInt(usize, args[i], 10);
            if (opts.needle_eval_trials == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--needle-mix-ratio")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.needle_mix_ratio = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.needle_mix_ratio) or opts.needle_mix_ratio < 0.0 or opts.needle_mix_ratio >= 1.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--ridge-init")) {
            opts.ridge_init = true;
        } else if (std.mem.eql(u8, arg, "--ridge-windows")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.ridge_windows = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--ridge-lambda")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.ridge_lambda = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, arg, "--stage0-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.stage0_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--stage0-lr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.stage0_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--stage0-aux-weight")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.stage0_aux_weight = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--kl-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.kl_mode = metal_distill.KlMode.parse(args[i]) orelse return error.InvalidArguments;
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
        } else if (std.mem.eql(u8, arg, "--phase2-steps") or std.mem.eql(u8, arg, "--arm-c-steps") or std.mem.eql(u8, arg, "--stage1-steps")) {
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
        } else if (std.mem.eql(u8, arg, "--phase2-lr") or std.mem.eql(u8, arg, "--arm-c-lr") or std.mem.eql(u8, arg, "--stage1-lr")) {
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
        } else if (std.mem.eql(u8, arg, "--rec-loss-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.rec_loss_mode = photon.RecLossMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--rec-ema-decay")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.rec_ema_decay = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.rec_ema_decay) or opts.rec_ema_decay < 0.0 or opts.rec_ema_decay >= 1.0) {
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, arg, "--rec-scheduled-p")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.rec_scheduled_p = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.rec_scheduled_p) or opts.rec_scheduled_p < 0.0 or opts.rec_scheduled_p > 1.0) {
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, arg, "--long-eval")) {
            opts.long_eval = true;
        } else if (std.mem.eql(u8, arg, "--long-eval-seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.long_eval_seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--long-drift-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.long_drift_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--eval-only")) {
            opts.eval_only = true;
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
    if (opts.long_eval_seq_len < 16 or opts.long_eval_seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.batch_size == 0) return error.InvalidArguments;
    if ((opts.resume_path != null or opts.stage0_steps > 0) and !opts.phase1_steps_explicit) {
        opts.phase1_steps = 0;
    }
    if (opts.train_mtp_heads > 0 and opts.resume_path == null) {
        return error.InvalidArguments;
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
            if (b_lay.moe != null and a_lay.moe != null) {
                const bm = &(b_lay.moe.?);
                const am = &(a_lay.moe.?);
                max_diff = @max(max_diff, sliceDiff(try bm.router.asSliceConst(f32), try am.router.asSliceConst(f32)));
                for (bm.experts, am.experts) |*be, *ae| {
                    max_diff = @max(max_diff, sliceDiff(try be.w_gate.asSliceConst(f32), try ae.w_gate.asSliceConst(f32)));
                    max_diff = @max(max_diff, sliceDiff(try be.w_up.asSliceConst(f32), try ae.w_up.asSliceConst(f32)));
                    max_diff = @max(max_diff, sliceDiff(try be.w_down.asSliceConst(f32), try ae.w_down.asSliceConst(f32)));
                }
                for (bm.shared_experts, am.shared_experts) |*bs, *as_| {
                    max_diff = @max(max_diff, sliceDiff(try bs.w_gate.asSliceConst(f32), try as_.w_gate.asSliceConst(f32)));
                    max_diff = @max(max_diff, sliceDiff(try bs.w_up.asSliceConst(f32), try as_.w_up.asSliceConst(f32)));
                    max_diff = @max(max_diff, sliceDiff(try bs.w_down.asSliceConst(f32), try as_.w_down.asSliceConst(f32)));
                }
            } else {
                max_diff = @max(max_diff, sliceDiff(try b_lay.w_gate.asSliceConst(f32), try a_lay.w_gate.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try b_lay.w_up.asSliceConst(f32), try a_lay.w_up.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try b_lay.w_down.asSliceConst(f32), try a_lay.w_down.asSliceConst(f32)));
            }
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

/// Computes max absolute difference across 100% of base PHOTON weights (everything except `mtp.head.{i}.proj`).
fn maxAllBaseWeightsDelta(before: *const photon.PhotonWeights, after: *const photon.PhotonWeights) !f32 {
    var max_diff = try maxFrozenDelta(before, after);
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

    max_diff = @max(max_diff, sliceDiff(try before.enc_embed.asSliceConst(f32), try after.enc_embed.asSliceConst(f32)));
    if (before.start_latent != null and after.start_latent != null) {
        max_diff = @max(max_diff, sliceDiff(try before.start_latent.?.asSliceConst(f32), try after.start_latent.?.asSliceConst(f32)));
    }
    if (before.top_enc_loop_in_alpha != null and after.top_enc_loop_in_alpha != null) {
        max_diff = @max(max_diff, sliceDiff(try before.top_enc_loop_in_alpha.?.asSliceConst(f32), try after.top_enc_loop_in_alpha.?.asSliceConst(f32)));
    }
    if (before.top_enc_loop_out_alpha != null and after.top_enc_loop_out_alpha != null) {
        max_diff = @max(max_diff, sliceDiff(try before.top_enc_loop_out_alpha.?.asSliceConst(f32), try after.top_enc_loop_out_alpha.?.asSliceConst(f32)));
    }
    if (before.indexer_w_q != null and after.indexer_w_q != null) {
        max_diff = @max(max_diff, sliceDiff(try before.indexer_w_q.?.asSliceConst(f32), try after.indexer_w_q.?.asSliceConst(f32)));
    }
    if (before.indexer_w_k != null and after.indexer_w_k != null) {
        max_diff = @max(max_diff, sliceDiff(try before.indexer_w_k.?.asSliceConst(f32), try after.indexer_w_k.?.asSliceConst(f32)));
    }
    if (before.indexer_w_head != null and after.indexer_w_head != null) {
        max_diff = @max(max_diff, sliceDiff(try before.indexer_w_head.?.asSliceConst(f32), try after.indexer_w_head.?.asSliceConst(f32)));
    }
    for (before.levels, after.levels) |*bl, *al| {
        max_diff = @max(max_diff, sliceDiff(try bl.encoder.final_norm.asSliceConst(f32), try al.encoder.final_norm.asSliceConst(f32)));
        max_diff = @max(max_diff, sliceDiff(try bl.decoder.final_norm.asSliceConst(f32), try al.decoder.final_norm.asSliceConst(f32)));
        max_diff = @max(max_diff, sliceDiff(try bl.converter.weight.asSliceConst(f32), try al.converter.weight.asSliceConst(f32)));
        max_diff = @max(max_diff, sliceDiff(try bl.converter.bias.asSliceConst(f32), try al.converter.bias.asSliceConst(f32)));
        switch (bl.chunker) {
            .concat => {},
            .rmsnorm_linear => |bc| {
                const ac = al.chunker.rmsnorm_linear;
                max_diff = @max(max_diff, sliceDiff(try bc.norm_weight.asSliceConst(f32), try ac.norm_weight.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try bc.proj_weight.asSliceConst(f32), try ac.proj_weight.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try bc.proj_bias.asSliceConst(f32), try ac.proj_bias.asSliceConst(f32)));
            },
            .pos_linear => |bc| {
                const ac = al.chunker.pos_linear;
                max_diff = @max(max_diff, sliceDiff(try bc.pos_emb.asSliceConst(f32), try ac.pos_emb.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try bc.proj_weight.asSliceConst(f32), try ac.proj_weight.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try bc.proj_bias.asSliceConst(f32), try ac.proj_bias.asSliceConst(f32)));
            },
            .linear => |bc| {
                const ac = al.chunker.linear;
                max_diff = @max(max_diff, sliceDiff(try bc.proj_weight.asSliceConst(f32), try ac.proj_weight.asSliceConst(f32)));
                max_diff = @max(max_diff, sliceDiff(try bc.proj_bias.asSliceConst(f32), try ac.proj_bias.asSliceConst(f32)));
            },
        }
    }
    return max_diff;
}

fn configsCompatible(loaded: photon.PhotonConfig, target: photon.PhotonConfig) bool {
    if (loaded.vocab_size != target.vocab_size or
        loaded.d_0_enc != target.d_0_enc or
        loaded.d_model != target.d_model or
        loaded.d0Dec() != target.d0Dec() or
        loaded.d_ff != target.d_ff or
        loaded.n_heads != target.n_heads or
        loaded.n_kv_heads != target.n_kv_heads or
        loaded.head_dim != target.head_dim or
        loaded.n_layers != target.n_layers or
        loaded.num_levels != target.num_levels or
        loaded.start_latent_mode != target.start_latent_mode or
        loaded.local_swa_window != target.local_swa_window)
    {
        return false;
    }
    if (loaded.top_encoder_loops != target.top_encoder_loops and
        !(loaded.top_encoder_loops == 1 and target.top_encoder_loops > 1))
    {
        return false;
    }
    if ((loaded.lightning_indexer_dim != target.lightning_indexer_dim or loaded.lightning_indexer_heads != target.lightning_indexer_heads) and
        !(loaded.lightning_indexer_dim == 0 and target.lightning_indexer_dim > 0))
    {
        return false;
    }
    const moe_same = loaded.moe_num_experts == target.moe_num_experts and
        loaded.moe_top_k == target.moe_top_k and
        loaded.moe_num_shared_experts == target.moe_num_shared_experts and
        loaded.moe_intermediate_size == target.moe_intermediate_size and
        loaded.moe_norm_topk_prob == target.moe_norm_topk_prob;
    if (!moe_same and !(loaded.moe_num_experts == 0 and target.moe_num_experts > 0)) {
        return false;
    }
    for (0..loaded.num_levels) |lvl| {
        if (loaded.chunk_sizes[lvl] != target.chunk_sizes[lvl] or
            loaded.prefix_lens[lvl] != target.prefix_lens[lvl] or
            loaded.chunkerTypeAt(lvl) != target.chunkerTypeAt(lvl))
        {
            return false;
        }
    }
    return true;
}

fn printLoopGates(out: *Io.Writer, weights: *const photon.PhotonWeights) !void {
    if (weights.config.top_encoder_loops <= 1) return;
    const in_a = (try weights.top_enc_loop_in_alpha.?.asSliceConst(f32))[0];
    const out_a = (try weights.top_enc_loop_out_alpha.?.asSliceConst(f32))[0];
    const g_in = photon.ops.sigmoid(in_a);
    const g_out = std.math.tanh(out_a);
    try out.print("top_enc_loop (R={d}): in_alpha={d:.5} (g_in={d:.5}) out_alpha={d:.5} (g_out={d:.5})\n", .{
        weights.config.top_encoder_loops,
        in_a,
        g_in,
        out_a,
        g_out,
    });
}

/// Benchmarks exact 1-step CPU vs Metal FP32 GPU vs Metal BF16-NAX GPU (CE, Full-KL, Top-64 KL, Stage-0 Hidden) throughput.
fn runGpuVsCpuSpeedupBench(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    train_kernels: *const metal.TrainKernelLib,
    photon_kernels: *const metal.PhotonKernelLib,
    t_weights: *const teacher.TeacherWeights,
    weights: *const photon.PhotonWeights,
    mask: *const calibrate.TrainableMask,
    mapping: conv_init.LayerMapping,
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
    var nax_topk_ms: f64 = 0.0;
    var nax_s0_ms: f64 = 0.0;
    var nax_ce_nll: f64 = 0.0;
    var nax_full_nll: f64 = 0.0;
    var nax_full_kl: f64 = 0.0;
    var nax_topk_nll: f64 = 0.0;
    var nax_topk_kl: f64 = 0.0;
    var nax_s0_mse: f64 = 0.0;
    var nax_s0_cos: f64 = 0.0;
    if (train_kernels.hasBf16Nax()) {
        has_nax_bench = true;
        var t_bf16 = try metal_distill.MetalTeacherRunner.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, t_weights, .bf16_nax);
        defer t_bf16.deinit();
        var eng_bf16 = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, .bf16_nax);
        defer eng_bf16.deinit();
        try eng_bf16.uploadWeights(weights);
        eng_bf16.params.zeroAllGrads();

        const tap_spec = metal_distill.TeacherTapSpec{
            .tap_e1 = mapping.enc1LastTeacherLayer(),
            .tap_e2 = if (weights.config.num_levels >= 2) mapping.enc2LastTeacherLayer() else null,
            .tap_d2 = if (weights.config.num_levels >= 2) mapping.dec2LastTeacherLayer() else null,
            .norm_intermediate_taps = true,
        };
        const s0_loss_cfg = calibrate.HiddenAlignLossConfig{
            .loss_cfg = distill_cfg.loss_cfg,
        };

        // Warmup
        _ = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .none, distill_cfg, inv_b, true);
        const tw_warm = try t_bf16.forwardBatchLogits(batch_windows);
        _ = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_logits = tw_warm.slice }, distill_cfg, inv_b, true);
        const tk_warm = try t_bf16.forwardBatchTopK(batch_windows, calibrate.DISTILL_TOP_K, distill_cfg.temperature);
        _ = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_topk = .{ .ids = tk_warm.ids.slice, .probs = tk_warm.probs.slice, .top_k = tk_warm.top_k } }, distill_cfg, inv_b, true);
        const th_warm = try t_bf16.forwardBatchHiddenStates(batch_windows, tap_spec);
        _ = try eng_bf16.forwardBackwardBatchHiddenAlign(batch_windows, mask, th_warm, s0_loss_cfg, inv_b, true);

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

        var topk_ns_total: u64 = 0;
        for (0..n_reps) |_| {
            eng_bf16.params.zeroAllGrads();
            const t0 = nowNs();
            const tk = try t_bf16.forwardBatchTopK(batch_windows, calibrate.DISTILL_TOP_K, distill_cfg.temperature);
            const r = try eng_bf16.forwardBackwardBatchDistill(batch_windows, mask, .{ .online_teacher_topk = .{ .ids = tk.ids.slice, .probs = tk.probs.slice, .top_k = tk.top_k } }, distill_cfg, inv_b, true);
            topk_ns_total += nowNs() -| t0;
            nax_topk_nll = r.token_nll;
            nax_topk_kl = r.kl_loss;
        }
        nax_topk_ms = (@as(f64, @floatFromInt(topk_ns_total)) / @as(f64, @floatFromInt(n_reps))) * 1e-6;

        var s0_ns_total: u64 = 0;
        for (0..n_reps) |_| {
            eng_bf16.params.zeroAllGrads();
            const t0 = nowNs();
            const th = try t_bf16.forwardBatchHiddenStates(batch_windows, tap_spec);
            const r = try eng_bf16.forwardBackwardBatchHiddenAlign(batch_windows, mask, th, s0_loss_cfg, inv_b, true);
            s0_ns_total += nowNs() -| t0;
            nax_s0_mse = r.final_mse;
            nax_s0_cos = r.final_cos_dist;
        }
        nax_s0_ms = (@as(f64, @floatFromInt(s0_ns_total)) / @as(f64, @floatFromInt(n_reps))) * 1e-6;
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
        const nax_topk_tps = @as(f64, @floatFromInt(targets_per_step)) / (nax_topk_ms * 1e-3);
        const nax_s0_tps = @as(f64, @floatFromInt(targets_per_step)) / (nax_s0_ms * 1e-3);
        try out.print("  Metal BF16-NAX (online teacher + Top64-KL)   : {d:9.2} ms/step | {d:9.1} tok/s | nll={d:.5} kl={d:.4} | vs_full={d:5.2}x | vs_cpu={d:6.2}x\n", .{
            nax_topk_ms,
            nax_topk_tps,
            nax_topk_nll,
            nax_topk_kl,
            nax_full_ms / @max(nax_topk_ms, 1e-6),
            cpu_ms / @max(nax_topk_ms, 1e-6),
        });
        try out.print("  Metal BF16-NAX (Stage-0 Hidden, NO lm_head)  : {d:9.2} ms/step | {d:9.1} tok/s | mse={d:.4} cos={d:.4} | vs_full={d:5.2}x | vs_cpu={d:6.2}x\n", .{
            nax_s0_ms,
            nax_s0_tps,
            nax_s0_mse,
            nax_s0_cos,
            nax_full_ms / @max(nax_s0_ms, 1e-6),
            cpu_ms / @max(nax_s0_ms, 1e-6),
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
            \\  --preset <auto|smol135m|smol135m-l1|smol360m>  Target PHOTON preset (default: auto)
            \\  --layer-map <sequential|unet>  L=2 teacher layer map (default: sequential)
            \\  --swa-window <W>               dec[1] split-region SWA window (0 = canonical PHOTON; default: 0)
            \\  --sparse-recall-k <K>          enc[L]-indexed sparse fine-block recall top-K (0 = off, 1..64; SWA only; +0 params)
            \\  --needle-eval                  Run 64-trial held-out Exact Verbatim Needle-in-a-Haystack eval (distance 256..400 >> W=128)
            \\  --needle-eval-trials <N>       Number of held-out needle trials (default: 64)
            \\  --needle-mix-ratio <F>         Mix fraction F in [0, 1) of synthetic long-range verbatim copy windows into training (default: 0.0)
            \\  --ridge-init                   Run closed-form FP64 Cholesky Ridge Regression adapter init before SGD
            \\  --ridge-windows <N>            Calibration windows for --ridge-init (default: 64)
            \\  --ridge-lambda <F>             Relative ridge regularization for --ridge-init (default: 0.01)
            \\  --stage0-steps <N>             Stage-0 direct teacher hidden-state alignment steps (NO lm_head; default: 0)
            \\  --stage0-lr <F>                Stage-0 peak adapter LR (default: 0.0015)
            \\  --stage0-aux-weight <F>        Stage-0 intermediate stack tap alignment weight (default: 0.05)
            \\  --stage1-steps <M>             Stage-1 end-to-end CE + KL steps (alias for --phase2-steps)
            \\  --stage1-lr <F>                Stage-1 peak adapter LR (alias for --phase2-lr)
            \\  --kl-mode <topk64|full>        Online GPU KL mode (default: topk64)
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
            \\  --top-loops <R>                Looped top coarse encoder count R >= 1 (default: 1; R > 1 enables LPT shared-KV)
            \\  --loop-lr-scale <F>            Differential LR multiplier for top_enc_loop.{in,out}_alpha scalars (default: 10.0)
            \\  --indexer-dim <D>              Lightning Indexer projection dim D_idx (0=off, e.g. 128; ADR-0007)
            \\  --indexer-heads <H>            Lightning Indexer head count H_idx (divides D_idx, e.g. 4)
            \\  --indexer-loss-weight <F>      Lightning Indexer exact needle CE supervision weight (default: 0.5)
            \\  --indexer-prose-loss-weight <F> Lightning Indexer dense teacher block-attention KL weight (default: 0.25)
            \\  --indexer-lr-scale <F>         Differential LR multiplier for indexer.{w_q,w_k,w_head} (default: 5.0)
            \\  --train-mtp-heads <K>          Frozen-backbone MTP head training mode (requires --resume; K in 1..16, e.g. 3)
            \\  --mtp-steps <N>                Optimizer steps for --train-mtp-heads (default: 1200)
            \\  --mtp-lr <F>                   Peak AdamW LR for --train-mtp-heads (default: 0.003)
            \\  --mtp-lambda-ce <F>            Hard-label CE weight for --train-mtp-heads (default: 0.2)
            \\  --mtp-lambda-kl <F>            Base-model self-distillation Top-64 KL weight for --train-mtp-heads (default: 0.8)
            \\  --lambda-ce <F>                Hard-label CE weight (default: 0.5)
            \\  --lambda-kl <F>                Teacher KL distillation weight (default: 0.5)
            \\  --temp <F>                     Distillation temperature (default: 2.0)
            \\  --alpha <F>                    Recursive consistency L_rec weight (default: 0.25)
            \\  --rec-loss-mode <cosine|jepa-smooth-l1>  L_rec formulation (default: cosine)
            \\  --rec-ema-decay <F>            EMA momentum for JEPA lower encoder target in [0, 1) (default: 0.996)
            \\  --rec-scheduled-p <F>          1-step RecGen scheduled latent rollout probability in [0, 1] (default: 0.0)
            \\  --long-eval                    Run T=512 (> 4xW) WikiText-2 eval, conv[1] zeroing ablation & 192-tok RecGen drift
            \\  --long-eval-seq-len <T>        Long-context eval window length divisible by 16 (default: 512)
            \\  --long-drift-tokens <K>        Rollout steps for long RecGen drift audit (default: 192)
            \\  --eval-only                    Evaluate --resume checkpoint (including --long-eval) without training or exporting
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

    // Fast path: Frozen-Backbone MTP Head Trainer (`--train-mtp-heads <K> --resume <ckpt.rfrt>`)
    if (opts.train_mtp_heads > 0) {
        try runTrainMtpHeads(gpa, io, opts, val_corpus_dir, num_threads, t_pipeline_start, out);
        return;
    }

    // 1. Load BPE Tokenizer & Dense LlamaForCausalLM Teacher
    const t_load_start = nowNs();
    var hf_dir = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
    defer hf_dir.close(io);
    var tok = try model.BpeTokenizer.openFile(gpa, hf_dir, io, "tokenizer.json");
    defer tok.deinit();

    var t_weights = try teacher.TeacherWeights.loadFromDir(gpa, io, opts.hf_dir);
    defer t_weights.deinit();

    const spec = try conv_init.resolveTargetSpecWithLayerMap(t_weights.config, opts.preset, opts.layer_map);
    var target_cfg = spec.target_cfg;
    target_cfg.local_swa_window = opts.swa_window;
    target_cfg.top_encoder_loops = opts.top_loops;
    target_cfg.sparse_recall_top_k = opts.sparse_recall_k;
    target_cfg.lightning_indexer_dim = opts.indexer_dim;
    target_cfg.lightning_indexer_heads = opts.indexer_heads;
    try target_cfg.validate();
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
    try out.print("seq_len={d} eval_seq_len={d} batch={d} layer_map={s} swa_window={d} sparse_recall_k={d} indexer={d}/{d}(w_n={d:.2},w_p={d:.2},lr={d:.1}x) needle_mix={d:.2} top_loops={d} loop_lr_scale={d:.1} ridge_init={} stage0_steps={d} phase1_steps={d} stage1_steps={d} kl_mode={s} rec_mode={s} rec_ema={d:.4} rec_sched_p={d:.2} unfreeze_vocab={} alpha={d:.2} ce={d:.2} kl={d:.2} tau={d:.1} seed={d}\n", .{
        opts.seq_len,
        opts.eval_seq_len,
        opts.batch_size,
        spec.mapping.mode.name(),
        opts.swa_window,
        opts.sparse_recall_k,
        opts.indexer_dim,
        opts.indexer_heads,
        opts.indexer_loss_weight,
        opts.indexer_prose_loss_weight,
        opts.indexer_lr_scale,
        opts.needle_mix_ratio,
        opts.top_loops,
        opts.loop_lr_scale,
        opts.ridge_init,
        opts.stage0_steps,
        opts.phase1_steps,
        opts.phase2_steps,
        opts.kl_mode.name(),
        opts.rec_loss_mode.name(),
        opts.rec_ema_decay,
        opts.rec_scheduled_p,
        opts.unfreeze_vocab,
        opts.alpha,
        opts.lambda_ce,
        opts.lambda_kl,
        opts.distill_temp,
        opts.seed,
    });
    if (target_cfg.num_levels == 1) {
        try out.print("partition: L=1 C=[{d}] R=[{d}] D_0_enc={d} D={d} d_ff={d} n_layers={d}/stack enc1={d}..{d} dec1={d}..{d} dropped={d}\n\n", .{
            target_cfg.chunk_sizes[0],
            target_cfg.prefix_lens[0],
            target_cfg.d_0_enc,
            target_cfg.d_model,
            target_cfg.d_ff,
            target_cfg.n_layers,
            spec.mapping.enc1_layers[0],
            spec.mapping.enc1LastTeacherLayer(),
            spec.mapping.dec1_layers[0],
            spec.mapping.dec1_layers[spec.mapping.layers_per_stack - 1],
            spec.dropped_layers,
        });
    } else {
        try out.print("partition: L=2 C=[{d},{d}] R=[{d},{d}] map={s} D_0_enc={d} D={d} d_ff={d} n_layers={d}/stack enc1={d}..{d} enc2={d}..{d} dec2={d}..{d} dec1=[", .{
            target_cfg.chunk_sizes[0],
            target_cfg.chunk_sizes[1],
            target_cfg.prefix_lens[0],
            target_cfg.prefix_lens[1],
            spec.mapping.mode.name(),
            target_cfg.d_0_enc,
            target_cfg.d_model,
            target_cfg.d_ff,
            target_cfg.n_layers,
            spec.mapping.enc1_layers[0],
            spec.mapping.enc1LastTeacherLayer(),
            spec.mapping.enc2_layers[0],
            spec.mapping.enc2LastTeacherLayer(),
            spec.mapping.dec2_layers[0],
            spec.mapping.dec2LastTeacherLayer(),
        });
        for (spec.mapping.dec1Slice(), 0..) |li, idx| {
            if (idx > 0) try out.writeByte(',');
            try out.print("{d}", .{li});
        }
        try out.print("] dropped={d}\n\n", .{spec.dropped_layers});
    }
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
    const train_tokens: []u32 = if (opts.eval_only and opts.resume_path != null)
        try gpa.alloc(u32, 0)
    else
        try calibrate.loadWikiTextSplitParallel(gpa, io, opts.corpus_dir, "train_", &tok, num_threads);
    defer gpa.free(train_tokens);
    const val_tokens = try calibrate.loadWikiTextSplitParallel(gpa, io, val_corpus_dir, "val_", &tok, num_threads);
    defer gpa.free(val_tokens);

    const effective_train_cap: usize = if (opts.train_windows_cap > 0)
        opts.train_windows_cap
    else if (opts.backend == .cpu)
        256
    else
        0;

    const base_train_windows = try calibrate.buildPackedWindows(gpa, train_tokens, opts.seq_len, opts.seq_len, effective_train_cap);
    defer gpa.free(base_train_windows);

    const unified_tok = model.Tokenizer{ .bpe = tok };
    var needle_train_set: ?metal_distill.NeedleTrialSet = null;
    defer if (needle_train_set) |*ns| ns.deinit();
    var mixed_train_windows: ?[][]const u32 = null;
    defer if (mixed_train_windows) |mw| gpa.free(mw);
    var train_needle_targets_owned: ?[]?metal_distill.NeedleSupervisionTarget = null;
    defer if (train_needle_targets_owned) |nt| gpa.free(nt);

    const train_windows: []const []const u32 = if (!opts.eval_only and opts.needle_mix_ratio > 0.0 and base_train_windows.len > 0) blk_mix: {
        const ratio_f64: f64 = @floatCast(opts.needle_mix_ratio);
        const raw_n: usize = @max(1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(base_train_windows.len)) * ratio_f64 / (1.0 - ratio_f64)))));
        const n_needle = @min(raw_n, 16384);
        needle_train_set = try metal_distill.buildNeedleTrials(
            gpa,
            &unified_tok,
            train_tokens,
            n_needle,
            opts.seq_len,
            0x74726169_6E000001 ^ opts.seed,
            false,
        );
        const combined = try gpa.alloc([]const u32, base_train_windows.len + n_needle);
        @memcpy(combined[0..base_train_windows.len], base_train_windows);
        const targets = try gpa.alloc(?metal_distill.NeedleSupervisionTarget, base_train_windows.len + n_needle);
        @memset(targets[0..base_train_windows.len], null);
        const meta_stride_train = try target_cfg.cumStride(target_cfg.num_levels);
        for (needle_train_set.?.trials, 0..) |tr, ni| {
            combined[base_train_windows.len + ni] = tr.tokens;
            targets[base_train_windows.len + ni] = .{
                .answer_meta_start = tr.answer_start / meta_stride_train,
                .answer_meta_end = (tr.answer_start + tr.answer_len - 1) / meta_stride_train,
                .needle_block_start = tr.needle_code_start / meta_stride_train,
                .needle_block_end = (tr.needle_code_start + tr.needle_code_len - 1) / meta_stride_train,
            };
        }
        mixed_train_windows = combined;
        train_needle_targets_owned = targets;
        break :blk_mix combined;
    } else base_train_windows;
    const val_windows = try calibrate.buildPackedWindows(gpa, val_tokens, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap);
    defer gpa.free(val_windows);

    if (needle_train_set) |ns| {
        try out.print("  [Needle Mix] Added {d} synthetic long-range verbatim copy windows ({d:.1}% of {d} total train windows; disjoint train tags)\n", .{
            ns.trials.len,
            100.0 * @as(f64, @floatFromInt(ns.trials.len)) / @as(f64, @floatFromInt(train_windows.len)),
            train_windows.len,
        });
    }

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
        if (!opts.top_loops_explicit and loaded.weights.config.top_encoder_loops > 1) {
            target_cfg.top_encoder_loops = loaded.weights.config.top_encoder_loops;
            try target_cfg.validate();
        }
        if (!opts.sparse_recall_k_explicit and loaded.weights.config.sparse_recall_top_k > 0) {
            target_cfg.sparse_recall_top_k = loaded.weights.config.sparse_recall_top_k;
            try target_cfg.validate();
        }
        if (!opts.indexer_explicit and loaded.weights.config.lightning_indexer_dim > 0) {
            target_cfg.lightning_indexer_dim = loaded.weights.config.lightning_indexer_dim;
            target_cfg.lightning_indexer_heads = loaded.weights.config.lightning_indexer_heads;
            try target_cfg.validate();
        }
        if (opts.upcycle_moe) {
            target_cfg.moe_num_experts = opts.moe_experts;
            target_cfg.moe_top_k = opts.moe_top_k;
            target_cfg.moe_num_shared_experts = opts.moe_shared;
            target_cfg.moe_intermediate_size = opts.moe_intermediate;
            target_cfg.moe_norm_topk_prob = opts.moe_norm_topk_prob;
            try target_cfg.validate();
        } else if (loaded.weights.config.hasCoarseMoE()) {
            target_cfg.moe_num_experts = loaded.weights.config.moe_num_experts;
            target_cfg.moe_top_k = loaded.weights.config.moe_top_k;
            target_cfg.moe_num_shared_experts = loaded.weights.config.moe_num_shared_experts;
            target_cfg.moe_intermediate_size = loaded.weights.config.moe_intermediate_size;
            target_cfg.moe_norm_topk_prob = loaded.weights.config.moe_norm_topk_prob;
            try target_cfg.validate();
        }
        if (!configsCompatible(loaded.weights.config, target_cfg)) {
            return error.IncompatibleHierarchyConfig;
        }
        arm_a_w = loaded.weights;
        if (!arm_a_w.config.hasCoarseMoE() and target_cfg.hasCoarseMoE()) {
            const upcycled = try conv_init.upcycleDenseToCoarseMoE(gpa, &arm_a_w, .{
                .num_experts = target_cfg.moe_num_experts,
                .top_k = target_cfg.moe_top_k,
                .num_shared_experts = target_cfg.moe_num_shared_experts,
                .moe_intermediate_size = target_cfg.moe_intermediate_size,
                .norm_topk_prob = target_cfg.moe_norm_topk_prob,
                .seed = opts.seed,
            });
            const old_params = arm_a_w.totalParams();
            arm_a_w.deinit();
            arm_a_w = upcycled;
            const pc = try photon.param_count.compute(&arm_a_w.config);
            try out.print("[4/5] Sparse-Upcycled enc[{d}] FFN -> Coarse MoE (E={d}, K={d}, shared={d}, D_exp={d}, norm_topk={}): total_params {d} -> {d}, active_per_coarse={d}, amortized_per_tok={d:.1}\n", .{
                arm_a_w.config.num_levels,
                target_cfg.moe_num_experts,
                target_cfg.moe_top_k,
                target_cfg.moe_num_shared_experts,
                target_cfg.moe_intermediate_size,
                target_cfg.moe_norm_topk_prob,
                old_params,
                pc.total,
                pc.active_per_coarse_step,
                pc.amortized_active_per_token,
            });
        }
        if (arm_a_w.config.sparse_recall_top_k != target_cfg.sparse_recall_top_k) {
            const old_k = arm_a_w.config.sparse_recall_top_k;
            arm_a_w.config.sparse_recall_top_k = target_cfg.sparse_recall_top_k;
            try out.print("[4/5] Updated resumed checkpoint sparse_recall_top_k {d} -> {d} (+0 weight params)\n", .{
                old_k,
                target_cfg.sparse_recall_top_k,
            });
        }
        if (arm_a_w.config.lightning_indexer_dim == 0 and target_cfg.lightning_indexer_dim > 0) {
            const d_idx: usize = @intCast(target_cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(target_cfg.lightning_indexer_heads);
            const d_top = arm_a_w.config.d_model;
            var wq = try refract.core.HostTensor.allocZeroed(gpa, .f32, &.{ d_idx, d_top });
            errdefer wq.deinit();
            var wk = try refract.core.HostTensor.allocZeroed(gpa, .f32, &.{ d_idx, d_top });
            errdefer wk.deinit();
            var wh = try refract.core.HostTensor.allocZeroed(gpa, .f32, &.{h_idx});
            errdefer wh.deinit();

            var idx_rng = refract.reference.DeterministicRng.init(opts.seed ^ 0x4944585F_52554E47);
            const std_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_top)));
            for (try wq.asSliceMut(f32)) |*v| v.* = idx_rng.nextNormal(std_idx);
            for (try wk.asSliceMut(f32)) |*v| v.* = idx_rng.nextNormal(std_idx);
            const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(h_idx));
            @memset(try wh.asSliceMut(f32), inv_h);

            arm_a_w.indexer_w_q = wq;
            arm_a_w.indexer_w_k = wk;
            arm_a_w.indexer_w_head = wh;
            arm_a_w.config.lightning_indexer_dim = target_cfg.lightning_indexer_dim;
            arm_a_w.config.lightning_indexer_heads = target_cfg.lightning_indexer_heads;
            const added_params: u64 = 2 * @as(u64, d_idx) * @as(u64, d_top) + @as(u64, h_idx);
            try out.print("[4/5] Upgraded resumed checkpoint lightning_indexer 0 -> dim={d} heads={d} (+{d} FP32 params)\n", .{
                d_idx,
                h_idx,
                added_params,
            });
        }
        if (arm_a_w.config.top_encoder_loops == 1 and target_cfg.top_encoder_loops > 1) {
            arm_a_w.top_enc_loop_in_alpha = try refract.core.HostTensor.allocZeroed(gpa, .f32, &.{1});
            errdefer if (arm_a_w.top_enc_loop_in_alpha) |*t| {
                t.deinit();
                arm_a_w.top_enc_loop_in_alpha = null;
            };
            arm_a_w.top_enc_loop_out_alpha = try refract.core.HostTensor.allocZeroed(gpa, .f32, &.{1});
            arm_a_w.config.top_encoder_loops = target_cfg.top_encoder_loops;
            try out.print("[4/5] Upgraded resumed checkpoint top_encoder_loops 1 -> {d} (zero-shock init: in_alpha=0.0, out_alpha=0.0)\n", .{
                target_cfg.top_encoder_loops,
            });
        }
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
            .layer_map_mode = opts.layer_map,
        });
    }
    defer arm_a_w.deinit();

    // Always evaluate starting checkpoint in exact FP32 for strict apples-to-apples WikiText-2 PPL comparison!
    var arm_a_eval = if (opts.backend == .metal) blk: {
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
    try printLoopGates(out, &arm_a_w);
    try out.flush();

    if (opts.eval_only) {
        if (opts.long_eval and opts.backend == .metal) {
            try runLongContextAudit(
                gpa,
                &metal_dev.?,
                &train_kernels.?,
                &photon_kernels.?,
                &teacher_runner.?,
                &arm_a_w,
                val_tokens,
                prompt_ids,
                opts,
                out,
            );
        }
        if (opts.needle_eval and opts.backend == .metal) {
            try runNeedleAudit(
                gpa,
                &metal_dev.?,
                &train_kernels.?,
                &photon_kernels.?,
                &arm_a_w,
                &unified_tok,
                val_tokens,
                opts,
                out,
            );
        }
        if (metal_dev) |*d| {
            try out.print("Metal device accounting before teardown: live_buffers={d} peak_allocated={d} B\n", .{
                d.accounting.live_buffer_count,
                d.accounting.peak_allocated_bytes,
            });
        }
        try out.print("Total pipeline wall-clock: {d:.2}s\n", .{formatSec(nowNs() -| t_pipeline_start)});
        try out.flush();
        return;
    }

    // Optional Closed-Form FP64 Cholesky Ridge Regression Adapter Init before Step 1 of SGD!
    if (opts.ridge_init and opts.resume_path == null and opts.backend == .metal) {
        const ridge_n = @min(train_windows.len, @max(opts.ridge_windows, 1));
        _ = try metal_distill.ridgeInitAdaptersMetal(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            &teacher_runner.?,
            &arm_a_w,
            spec.mapping,
            train_windows[0..ridge_n],
            opts.ridge_lambda,
            effective_precision,
            out,
        );
        const ridge_eval = blk: {
            var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev.?, &train_kernels.?, &photon_kernels.?, null, target_cfg, .f32);
            defer eval_eng.deinit();
            try eval_eng.uploadWeights(&arm_a_w);
            break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
        };
        try out.print("[4b/5] Post-Ridge-Init {s} (FP32 held-out eval): val_nll={d:.4} val_ppl={d:.3} (was {d:.3}, {d:.2}x lower!) val_lrec={d:.4}\n", .{
            spec.target_label,
            ridge_eval.token_nll,
            ridge_eval.perplexity,
            arm_a_eval.perplexity,
            arm_a_eval.perplexity / @max(ridge_eval.perplexity, 1e-6),
            ridge_eval.rec_loss,
        });
        try out.flush();
        arm_a_eval = ridge_eval;
    }

    const phase1_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
    const phase2_mask = if (opts.phase2_full)
        calibrate.TrainableMask.phase2FullBackbone(&target_cfg, opts.unfreeze_vocab)
    else
        calibrate.TrainableMask.armCSelectiveUnfreeze(&target_cfg);

    const distill_loss_cfg = calibrate.DistillLossConfig{
        .lambda_ce = opts.lambda_ce,
        .lambda_kl = opts.lambda_kl,
        .temperature = opts.distill_temp,
        .loss_cfg = .{
            .alpha = opts.alpha,
            .stop_grad_target = true,
            .rec_loss_mode = opts.rec_loss_mode,
            .rec_ema_decay = opts.rec_ema_decay,
        },
        .moe_alpha_lb = opts.moe_alpha_lb,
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
            spec.mapping,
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

    // 5.0 Optional Stage-0 Direct Teacher Hidden-State Alignment (NO lm_head / NO 49K softmax!)
    var stage0_w = try arm_a_w.clone(gpa);
    defer stage0_w.deinit();

    var stage0_tokens: u64 = 0;
    if (opts.stage0_steps > 0 and opts.backend == .metal) {
        const s0_mask = calibrate.TrainableMask.phase2FullBackbone(&target_cfg, false);
        const s0_log_every = if (opts.log_every > 0) opts.log_every else @max(opts.stage0_steps / 8, 1);
        const s0_eval_every = if (opts.eval_every > 0) opts.eval_every else @max(opts.stage0_steps / 4, 1);
        const tap_spec = metal_distill.TeacherTapSpec{
            .tap_e1 = spec.mapping.enc1LastTeacherLayer(),
            .tap_e2 = if (target_cfg.num_levels >= 2) spec.mapping.enc2LastTeacherLayer() else null,
            .tap_d2 = if (target_cfg.num_levels >= 2) spec.mapping.dec2LastTeacherLayer() else null,
            .norm_intermediate_taps = true,
        };

        try out.print("\n[5.0/5] Stage 0 (Direct Teacher Hidden-State Alignment [{s}, NO lm_head]: trainable={d} / {d}, steps={d}, batch={d}, seq_len={d}, lr={d:.5}, aux={d:.3})...\n", .{
            effective_precision.name(),
            s0_mask.countTrainableParams(&stage0_w),
            stage0_w.totalParams(),
            opts.stage0_steps,
            opts.batch_size,
            opts.seq_len,
            opts.stage0_lr,
            opts.stage0_aux_weight,
        });
        try out.flush();

        const s0_sum = try metal_distill.calibrateStage0HiddenMetal(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            null,
            &stage0_w,
            s0_mask,
            train_windows,
            &teacher_runner.?,
            val_windows,
            .{
                .steps = opts.stage0_steps,
                .batch_size = opts.batch_size,
                .seed = opts.seed + 50,
                .adapter_lr = opts.stage0_lr,
                .min_lr = opts.stage0_lr * 0.1,
                .backbone_lr_scale = opts.backbone_lr_scale,
                .loop_lr_scale = opts.loop_lr_scale,
                .weight_decay = 0.01,
                .grad_clip_norm = 1.0,
                .warmup_steps = @max(opts.stage0_steps / 10, 1),
                .loss = .{
                    .w_mse = 1.0,
                    .w_cos = 1.0,
                    .aux_enc1_weight = opts.stage0_aux_weight,
                    .aux_enc2_weight = opts.stage0_aux_weight,
                    .aux_dec2_weight = opts.stage0_aux_weight,
                    .loss_cfg = .{
                        .alpha = opts.alpha,
                        .stop_grad_target = true,
                        .rec_loss_mode = opts.rec_loss_mode,
                        .rec_ema_decay = opts.rec_ema_decay,
                    },
                },
                .tap_spec = tap_spec,
                .log_every = s0_log_every,
                .eval_every = s0_eval_every,
                .eval_batch_size = 8,
                .precision = effective_precision,
            },
            out,
        );
        stage0_tokens = s0_sum.tokens_processed;

        const s0_fp32_eval = blk: {
            var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev.?, &train_kernels.?, &photon_kernels.?, null, target_cfg, .f32);
            defer eval_eng.deinit();
            try eval_eng.uploadWeights(&stage0_w);
            break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
        };
        const s0_tps = if (s0_sum.elapsed_ns > 0)
            @as(f64, @floatFromInt(s0_sum.tokens_processed)) / formatSec(s0_sum.elapsed_ns)
        else
            0.0;
        try out.print("  Stage 0 Done: tokens={d} mse={d:.4}->{d:.4} cos_d={d:.4}->{d:.4} | FP32 VAL_NLL={d:.4} VAL_PPL={d:.3} VAL_LREC={d:.4} ({d:.2}s, {d:.0} tok/s)\n", .{
            s0_sum.tokens_processed,
            s0_sum.initial_mse,
            s0_sum.final_mse,
            s0_sum.initial_cos_dist,
            s0_sum.final_cos_dist,
            s0_fp32_eval.token_nll,
            s0_fp32_eval.perplexity,
            s0_fp32_eval.rec_loss,
            formatSec(s0_sum.elapsed_ns),
            s0_tps,
        });
        try out.flush();
    }

    // 5a. Phase 1: Frozen-Backbone Adapter Warmup
    var phase1_w = try stage0_w.clone(gpa);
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
            .loop_lr_scale = opts.loop_lr_scale,
            .indexer_lr_scale = opts.indexer_lr_scale,
            .indexer_loss_weight = if (target_cfg.lightning_indexer_dim > 0) opts.indexer_loss_weight else 0.0,
            .indexer_prose_loss_weight = if (target_cfg.lightning_indexer_dim > 0) opts.indexer_prose_loss_weight else 0.0,
            .needle_targets = train_needle_targets_owned,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.phase1_steps / 10, 1),
            .distill = distill_loss_cfg,
            .log_every = p1_log_every,
            .eval_every = p1_eval_every,
            .eval_batch_size = 8,
            .precision = effective_precision,
            .kl_mode = opts.kl_mode,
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

        try out.print("\n[5b/5] Stage 1 / Phase 2 (Unfrozen Distillation [{s}, kl={s}]: trainable={d} / {d}, steps={d}, batch={d}, seq_len={d}, adapter_lr={d:.5}, backbone_lr={d:.5}, vocab_lr={d:.5})...\n", .{
            effective_precision.name(),
            opts.kl_mode.name(),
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
                .loop_lr_scale = opts.loop_lr_scale,
                .indexer_lr_scale = opts.indexer_lr_scale,
                .moe_lr_scale = opts.moe_lr_scale,
                .indexer_loss_weight = if (target_cfg.lightning_indexer_dim > 0) opts.indexer_loss_weight else 0.0,
                .indexer_prose_loss_weight = if (target_cfg.lightning_indexer_dim > 0) opts.indexer_prose_loss_weight else 0.0,
                .needle_targets = train_needle_targets_owned,
                .weight_decay = 0.01,
                .grad_clip_norm = 1.0,
                .warmup_steps = @max(opts.phase2_steps / 15, 1),
                .distill = distill_loss_cfg,
                .log_every = p2_log_every,
                .eval_every = p2_eval_every,
                .eval_batch_size = 8,
                .precision = effective_precision,
                .kl_mode = opts.kl_mode,
                .rec_scheduled_p = opts.rec_scheduled_p,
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
                .loop_lr_scale = opts.loop_lr_scale,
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
        try printLoopGates(out, &final_w);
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
    const supports_recgen = !(target_cfg.num_levels == 1 and target_cfg.d_0_enc != target_cfg.d0Dec());
    const final_drift = if (supports_recgen)
        try calibrate.evalBpeRolloutDrift(gpa, &final_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens)
    else
        try calibrate.evalBpeRolloutDrift(gpa, &final_w, &tok, opts.prompt, .hier_gen, .hier_gen_meta, opts.drift_tokens);
    const final_meta_drift: ?generation.DriftMetrics = if (supports_recgen)
        try calibrate.evalBpeRolloutDrift(gpa, &final_w, &tok, opts.prompt, .hier_gen_meta, .rec_gen, opts.drift_tokens)
    else
        null;

    const final_hier_p1 = try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens);
    defer gpa.free(final_hier_p1);
    const final_rec_p1: ?[]u8 = if (supports_recgen)
        try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens)
    else
        null;
    defer if (final_rec_p1) |s| gpa.free(s);
    const final_hier_p2 = try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .hier_gen, prompt2, opts.gen_tokens);
    defer gpa.free(final_hier_p2);
    const final_rec_p2: ?[]u8 = if (supports_recgen)
        try calibrate.generatePhotonBpeText(gpa, &final_w, &tok, .rec_gen, prompt2, opts.gen_tokens)
    else
        null;
    defer if (final_rec_p2) |s| gpa.free(s);

    // Always evaluate final checkpoint in exact FP32 for apples-to-apples WikiText-2 PPL reporting!
    const final_eval = if (opts.backend == .metal) blk: {
        var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev.?, &train_kernels.?, &photon_kernels.?, null, target_cfg, .f32);
        defer eval_eng.deinit();
        try eval_eng.uploadWeights(&final_w);
        break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
    } else if (phase2_summary) |p2| p2.val_eval else phase1_summary.val_eval;
    const total_toks = stage0_tokens + phase1_summary.tokens_processed + (if (phase2_summary) |p2| p2.tokens_processed else 0);

    try out.print("\n=== Exported Final Checkpoint ===\n", .{});
    try out.print("file={s}/{s}\nbytes={d} params={d} is_synthetic_fixture={} sha256={s}\n", .{
        opts.out_dir,
        out_fname,
        final_export.byte_size,
        final_export.total_params,
        final_export.is_synthetic_fixture,
        final_export.formatHex(),
    });
    try out.print("total_distill_tokens={d} (stage0={d}, stage1={d}) final_val_nll={d:.4} final_val_ppl={d:.3} final_val_lrec={d:.4}\n", .{
        total_toks,
        stage0_tokens,
        phase1_summary.tokens_processed + (if (phase2_summary) |p2| p2.tokens_processed else 0),
        final_eval.token_nll,
        final_eval.perplexity,
        final_eval.rec_loss,
    });
    try printLoopGates(out, &final_w);
    if (supports_recgen) {
        try out.print("drift (HierGen vs RecGen)     : mean_kl={d:.4} max_logit={d:.4} cos_dist={d:.4} agree={d:.1}%\n", .{
            final_drift.mean_kl_divergence,
            final_drift.max_logit_abs_diff,
            final_drift.mean_rec_cosine_distance,
            final_drift.token_agreement_rate * 100.0,
        });
        if (final_meta_drift) |md| {
            try out.print("drift (HierGenMeta vs RecGen) : mean_kl={d:.4} max_logit={d:.4} cos_dist={d:.4} agree={d:.1}%\n", .{
                md.mean_kl_divergence,
                md.max_logit_abs_diff,
                md.mean_rec_cosine_distance,
                md.token_agreement_rate * 100.0,
            });
        }
    } else {
        try out.print("drift (HierGen vs HierGenMeta): mean_kl={d:.4} max_logit={d:.4} agree={d:.1}% (RecGen N/A for L=1 D_0_enc!=D)\n", .{
            final_drift.mean_kl_divergence,
            final_drift.max_logit_abs_diff,
            final_drift.token_agreement_rate * 100.0,
        });
    }
    try out.writeAll("\n=== Verbatim BPE Completions ===\n");
    try out.writeAll("  Teacher [p1]       : \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, arm0_gen_text);
    try out.writeAll("\"\n  Student HierGen[p1]: \"");
    try printEscaped(out, opts.prompt);
    try printEscaped(out, final_hier_p1);
    if (final_rec_p1) |rp1| {
        try out.writeAll("\"\n  Student RecGen [p1]: \"");
        try printEscaped(out, opts.prompt);
        try printEscaped(out, rp1);
    }
    try out.writeAll("\"\n  Teacher [p2]       : \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, arm0_p2_text);
    try out.writeAll("\"\n  Student HierGen[p2]: \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, final_hier_p2);
    if (final_rec_p2) |rp2| {
        try out.writeAll("\"\n  Student RecGen [p2]: \"");
        try printEscaped(out, prompt2);
        try printEscaped(out, rp2);
    }
    try out.writeAll("\"\n\n");

    if (opts.long_eval and opts.backend == .metal) {
        try runLongContextAudit(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            &teacher_runner.?,
            &final_w,
            val_tokens,
            prompt_ids,
            opts,
            out,
        );
    }
    if (opts.needle_eval and opts.backend == .metal) {
        try runNeedleAudit(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            &final_w,
            &unified_tok,
            val_tokens,
            opts,
            out,
        );
    }

    if (metal_dev) |*d| {
        try out.print("Metal device accounting before teardown: live_buffers={d} peak_allocated={d} B\n", .{
            d.accounting.live_buffer_count,
            d.accounting.peak_allocated_bytes,
        });
    }
    try out.print("Total pipeline wall-clock: {d:.2}s\n", .{formatSec(nowNs() -| t_pipeline_start)});
    try out.flush();
}

/// Runs the T=512 (> 4xW) held-out WikiText-2 evaluation, conv[1] coarse-prefix zeroing ablation,
/// and 192-token long-horizon RecGen drift audit on Apple Silicon Metal (exact FP32).
fn runLongContextAudit(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    train_kernels: *const metal.TrainKernelLib,
    photon_kernels: *const metal.PhotonKernelLib,
    teacher_runner: *metal_distill.MetalTeacherRunner,
    weights: *const photon.PhotonWeights,
    val_tokens: []const u32,
    prompt_ids: []const u32,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const t0 = nowNs();
    const long_T = opts.long_eval_seq_len;
    const long_windows = try calibrate.buildPackedWindows(allocator, val_tokens, long_T, long_T, 64);
    defer allocator.free(long_windows);

    try out.print("\n=== Long-Context (T={d} > 4xW) & Coarse-Prefix Ablation Audit (Exact FP32) ===\n", .{long_T});
    if (long_windows.len == 0) {
        try out.print("  skipped: val_tokens ({d}) < long_eval_seq_len ({d})\n", .{ val_tokens.len, long_T });
        try out.flush();
        return;
    }

    const teacher_long = try teacher_runner.evalTeacherTokenNllMetal(long_windows, 4);

    var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        null,
        weights.config,
        .f32,
    );
    defer eval_eng.deinit();
    try eval_eng.uploadWeights(weights);

    const cos_cfg = photon.LossConfig{ .alpha = opts.alpha, .stop_grad_target = true, .rec_loss_mode = .cosine };
    const jepa_cfg = photon.LossConfig{ .alpha = opts.alpha, .stop_grad_target = true, .rec_loss_mode = .jepa_smooth_l1 };

    const long_on = try eval_eng.evalWindowsMetalWithOptions(long_windows, cos_cfg, 4, false);
    const long_moe_lb = eval_eng.last_moe_lb_loss;
    const long_moe_ent = eval_eng.last_moe_entropy;
    const long_k0: ?refract.training.EvalMetrics = if (weights.config.sparse_recall_top_k > 0)
        try eval_eng.evalWindowsMetalWithRecall(long_windows, cos_cfg, 4, false, 0)
    else
        null;
    const long_jepa = try eval_eng.evalWindowsMetalWithOptions(long_windows, jepa_cfg, 4, false);
    const long_no_coarse = try eval_eng.evalWindowsMetalWithOptions(long_windows, cos_cfg, 4, true);

    const delta_nll = long_no_coarse.token_nll - long_on.token_nll;
    const delta_ppl = long_no_coarse.perplexity - long_on.perplexity;
    const rel_pct = if (long_on.perplexity > 0.0) (delta_ppl / long_on.perplexity) * 100.0 else 0.0;

    try out.print("  long_windows ({d} x {d} = {d} targets, W={d})\n", .{
        long_windows.len,
        long_T,
        long_on.total_targets,
        weights.config.local_swa_window,
    });
    try out.print("  teacher_val_nll_{d}         : {d:.4}  teacher_val_ppl_{d} = {d:.3}\n", .{
        long_T,
        teacher_long.token_nll,
        long_T,
        teacher_long.perplexity,
    });
    try out.print("  val_nll_{d} (conv[1] ON)    : {d:.4}  val_ppl_{d}         = {d:.3}  (lrec_cos={d:.4}, lrec_jepa={d:.4})\n", .{
        long_T,
        long_on.token_nll,
        long_T,
        long_on.perplexity,
        long_on.rec_loss,
        long_jepa.rec_loss,
    });
    if (long_k0) |k0| {
        try out.print("  val_nll_{d} (recall K=0)    : {d:.4}  val_ppl_{d}_k0      = {d:.3}\n", .{
            long_T,
            k0.token_nll,
            long_T,
            k0.perplexity,
        });
    }
    if (weights.config.hasCoarseMoE()) {
        const max_ent = @log(@as(f64, @floatFromInt(weights.config.moe_num_experts)));
        try out.print("  enc[{d}] MoE routing stats   : moe_lb={d:.4}  entropy={d:.4}/{d:.4} ({d:.1}% of uniform)\n", .{
            weights.config.num_levels,
            long_moe_lb,
            long_moe_ent,
            max_ent,
            if (max_ent > 0.0) (long_moe_ent / max_ent) * 100.0 else 0.0,
        });
    }
    try out.print("  val_nll_{d} (conv[1] ZEROED): {d:.4}  val_ppl_{d}_no_coarse = {d:.3}  (delta_nll={s}{d:.4}, delta_ppl={s}{d:.3} / {s}{d:.2}%)\n", .{
        long_T,
        long_no_coarse.token_nll,
        long_T,
        long_no_coarse.perplexity,
        if (delta_nll >= 0.0) "+" else "",
        delta_nll,
        if (delta_ppl >= 0.0) "+" else "",
        delta_ppl,
        if (rel_pct >= 0.0) "+" else "",
        rel_pct,
    });

    const supports_recgen = !(weights.config.num_levels == 1 and weights.config.d_0_enc != weights.config.d0Dec());
    if (supports_recgen and opts.long_drift_tokens > 0) {
        const d_short = try metal_distill.measureRolloutDriftMetal(
            allocator,
            device,
            photon_kernels,
            weights,
            prompt_ids,
            .hier_gen,
            .rec_gen,
            opts.long_drift_tokens,
            .{ .mode = .greedy },
        );
        try out.print("  long_recgen_drift ({d} tok, prompt={d} tok)  : mean_kl={d:.4} max_kl={d:.4} max_logit={d:.4} cos_dist={d:.4} agree={d:.1}% first_div={any}\n", .{
            opts.long_drift_tokens,
            prompt_ids.len,
            d_short.mean_kl_divergence,
            d_short.max_kl_divergence,
            d_short.max_logit_abs_diff,
            d_short.mean_rec_cosine_distance,
            d_short.token_agreement_rate * 100.0,
            d_short.first_token_divergence_step,
        });

        const long_prompt_len = @min(@as(usize, 160), val_tokens.len);
        if (long_prompt_len >= 32) {
            const d_long = try metal_distill.measureRolloutDriftMetal(
                allocator,
                device,
                photon_kernels,
                weights,
                val_tokens[0..long_prompt_len],
                .hier_gen,
                .rec_gen,
                opts.long_drift_tokens,
                .{ .mode = .greedy },
            );
            try out.print("  long_recgen_drift ({d} tok, val_prompt={d} tok): mean_kl={d:.4} max_kl={d:.4} max_logit={d:.4} cos_dist={d:.4} agree={d:.1}% first_div={any}\n", .{
                opts.long_drift_tokens,
                long_prompt_len,
                d_long.mean_kl_divergence,
                d_long.max_kl_divergence,
                d_long.max_logit_abs_diff,
                d_long.mean_rec_cosine_distance,
                d_long.token_agreement_rate * 100.0,
                d_long.first_token_divergence_step,
            });
        }
    }
    try out.print("  long_eval_elapsed_s          : {d:.2}s\n\n", .{formatSec(nowNs() -| t0)});
    try out.flush();
}

/// Runs the deterministic 64-trial held-out Exact Verbatim Needle-in-a-Haystack / Key-Value Copy Benchmark
/// strictly beyond `W = 128` (`distance = 256..400` tokens, exact FP32 on Apple Silicon Metal).
fn runNeedleAudit(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    train_kernels: *const metal.TrainKernelLib,
    photon_kernels: *const metal.PhotonKernelLib,
    weights: *const photon.PhotonWeights,
    tok: *const model.Tokenizer,
    val_tokens: []const u32,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const t0 = nowNs();
    const seq_len = opts.long_eval_seq_len;
    var trial_set = try metal_distill.buildNeedleTrials(
        allocator,
        tok,
        val_tokens,
        opts.needle_eval_trials,
        seq_len,
        0x52554E47_35000001,
        true,
    );
    defer trial_set.deinit();

    var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        null,
        weights.config,
        .f32,
    );
    defer eval_eng.deinit();
    try eval_eng.uploadWeights(weights);

    const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else weights.config.sparse_recall_top_k;
    const m = try metal_distill.evalNeedleTrialsMetal(&eval_eng, trial_set.trials, 4, eff_k);
    const router_mode: []const u8 = if (weights.config.lightning_indexer_dim > 0) "lightning" else "enc_attn";

    try out.print("\n=== Exact Verbatim Needle-in-a-Haystack / Copy Probe (T={d}, W={d}, sparse_k={d}, router={s}, Exact FP32) ===\n", .{
        seq_len,
        weights.config.local_swa_window,
        eff_k,
        router_mode,
    });
    try out.print("  trials={d} answer_tokens={d} distance_tokens=[{d}..{d}] (mean={d:.1} >> W={d})\n", .{
        m.num_trials,
        m.total_answer_tokens,
        m.min_distance,
        m.max_distance,
        m.mean_distance,
        weights.config.local_swa_window,
    });
    try out.print("  needle_nll={d:.4}  needle_ppl={d:.3}  tok_exact_acc={d:.2}%  full_exact_acc={d:.2}%  routing_hit_rate={d:.2}%\n", .{
        m.needle_nll,
        m.needle_ppl,
        m.token_exact_acc * 100.0,
        m.full_exact_acc * 100.0,
        m.routing_hit_rate * 100.0,
    });
    try out.print("  needle_eval_elapsed_s        : {d:.2}s\n\n", .{formatSec(nowNs() -| t0)});
    try out.flush();
}

/// Frozen-Backbone Parallel MTP Head Training pipeline (`--train-mtp-heads <K> --resume <ckpt.rfrt>`):
/// - Loads resumed RFRT checkpoint without needing HF teacher weights.
/// - Freezes 100% of base PHOTON weights (`frozen_max_delta == 0.0`).
/// - Trains ONLY `mtp.head.{0..K-1}.proj` (`[D, 2*D]`) on Apple Silicon Metal GPU.
/// - Verifies exact `0.000` base `val_ppl` change and exports validated `RFRT` v2 checkpoint.
fn runTrainMtpHeads(
    gpa: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    val_corpus_dir: []const u8,
    num_threads: usize,
    t_pipeline_start: u64,
    out: *Io.Writer,
) !void {
    if (opts.backend != .metal) {
        try out.writeAll("error: --train-mtp-heads requires --backend metal\n");
        try out.flush();
        return error.InvalidArguments;
    }
    const resume_path = opts.resume_path orelse return error.InvalidArguments;

    var hf_dir = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
    defer hf_dir.close(io);
    var tok = try model.BpeTokenizer.openFile(gpa, hf_dir, io, "tokenizer.json");
    defer tok.deinit();

    var loaded = try generation.loadWeightsFromFile(gpa, Io.Dir.cwd(), io, resume_path);
    defer loaded.deinit();

    const k_heads = opts.train_mtp_heads;
    const d_0_dec = loaded.weights.config.d0Dec();

    var base_snapshot = try loaded.weights.clone(gpa);
    defer base_snapshot.deinit();

    if (loaded.weights.config.mtp_num_heads == 0) {
        const projs = try gpa.alloc(refract.core.HostTensor, k_heads);
        var init_cnt: usize = 0;
        errdefer {
            for (projs[0..init_cnt]) |*p| p.deinit();
            gpa.free(projs);
        }
        for (0..k_heads) |h| {
            projs[h] = try refract.core.HostTensor.allocZeroed(gpa, .f32, &.{ d_0_dec, 2 * d_0_dec });
            init_cnt += 1;
        }
        loaded.weights.mtp_head_projs = projs;
        loaded.weights.config.mtp_num_heads = k_heads;
        try loaded.weights.config.validate();
    } else if (loaded.weights.config.mtp_num_heads != k_heads) {
        try out.print("error: resumed checkpoint already has mtp_num_heads={d}, cannot change to {d}\n", .{
            loaded.weights.config.mtp_num_heads,
            k_heads,
        });
        try out.flush();
        return error.InvalidArguments;
    }

    var metal_dev = try metal.Device.initDefault();
    defer metal_dev.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&metal_dev);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&metal_dev);
    defer photon_kernels.deinit();

    const effective_precision = metal_distill.TrainPrecision.resolve(opts.train_precision, &train_kernels);
    const mtp_params: u64 = @as(u64, k_heads) * @as(u64, d_0_dec) * 2 * @as(u64, d_0_dec);

    try out.print("=== Refract Frozen-Backbone MTP Head Trainer (K={d}, +{d} params, precision={s}) ===\n", .{
        k_heads,
        mtp_params,
        effective_precision.name(),
    });
    try out.print("gpu={s} resume={s}\ncorpus_dir={s}\nval_corpus_dir={s}\n", .{
        metal_dev.info.name(),
        resume_path,
        opts.corpus_dir,
        val_corpus_dir,
    });
    try out.print("seq_len={d} eval_seq_len={d} batch={d} mtp_steps={d} mtp_lr={d:.5} lambda_ce={d:.2} lambda_kl={d:.2} seed={d}\n", .{
        opts.seq_len,
        opts.eval_seq_len,
        opts.batch_size,
        opts.mtp_steps,
        opts.mtp_lr,
        opts.mtp_lambda_ce,
        opts.mtp_lambda_kl,
        opts.seed,
    });
    try out.flush();

    const t_corp = nowNs();
    const train_tokens = try calibrate.loadWikiTextSplitParallel(gpa, io, opts.corpus_dir, "train_", &tok, num_threads);
    defer gpa.free(train_tokens);
    const val_tokens = try calibrate.loadWikiTextSplitParallel(gpa, io, val_corpus_dir, "val_", &tok, num_threads);
    defer gpa.free(val_tokens);

    const train_windows = try calibrate.buildPackedWindows(gpa, train_tokens, opts.seq_len, opts.seq_len, opts.train_windows_cap);
    defer gpa.free(train_windows);
    const val_windows = try calibrate.buildPackedWindows(gpa, val_tokens, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap);
    defer gpa.free(val_windows);
    const long_windows = if (opts.long_eval)
        try calibrate.buildPackedWindows(gpa, val_tokens, opts.long_eval_seq_len, opts.long_eval_seq_len, 64)
    else
        try gpa.alloc([]const u32, 0);
    defer gpa.free(long_windows);

    try out.print("[1/4] Tokenized corpus: train={d} ({d}x{d}), val={d} ({d}x{d}) in {d:.2}s\n", .{
        train_tokens.len,
        train_windows.len,
        opts.seq_len,
        val_tokens.len,
        val_windows.len,
        opts.eval_seq_len,
        formatSec(nowNs() -| t_corp),
    });
    try out.flush();

    // Base FP32 PPL BEFORE MTP training
    const base_eval_64 = blk: {
        var eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev, &train_kernels, &photon_kernels, null, loaded.weights.config, .f32);
        defer eng.deinit();
        try eng.uploadWeights(&loaded.weights);
        break :blk try eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
    };
    const base_eval_long: ?@TypeOf(base_eval_64) = if (long_windows.len > 0) blk: {
        var eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev, &train_kernels, &photon_kernels, null, loaded.weights.config, .f32);
        defer eng.deinit();
        try eng.uploadWeights(&loaded.weights);
        break :blk try eng.evalWindowsMetal(long_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 4);
    } else null;

    try out.print("[2/4] Base FP32 before MTP: val_ppl_{d}={d:.3}", .{ opts.eval_seq_len, base_eval_64.perplexity });
    if (base_eval_long) |bl| {
        try out.print(" val_ppl_{d}={d:.3}", .{ opts.long_eval_seq_len, bl.perplexity });
    }
    try out.writeAll("\n");
    try out.flush();

    // Train ONLY the K lightweight MTP head projections
    const eval_wins_for_mtp = if (long_windows.len > 0) long_windows[0..@min(long_windows.len, 16)] else val_windows;
    const mtp_sum = try metal_distill.trainMtpHeadsMetal(
        gpa,
        &metal_dev,
        &train_kernels,
        &photon_kernels,
        null,
        &loaded.weights,
        train_windows,
        eval_wins_for_mtp,
        .{
            .steps = opts.mtp_steps,
            .batch_size = opts.batch_size,
            .eval_batch_size = if (long_windows.len > 0) 4 else 8,
            .seed = opts.seed,
            .lr = opts.mtp_lr,
            .min_lr = @min(opts.mtp_lr * 0.05, 1e-4),
            .warmup_steps = @min(@max(opts.mtp_steps / 20, 1), 100),
            .lambda_ce = opts.mtp_lambda_ce,
            .lambda_kl = opts.mtp_lambda_kl,
            .log_every = if (opts.log_every > 0) opts.log_every else @max(opts.mtp_steps / 10, 1),
            .eval_every = if (opts.eval_every > 0) opts.eval_every else @max(opts.mtp_steps / 3, 1),
            .precision = opts.train_precision,
        },
        out,
    );

    const frozen_delta = try maxAllBaseWeightsDelta(&base_snapshot, &loaded.weights);
    try out.print("[3/4] MTP Training Done ({d:.2}s, {d} tokens): frozen_max_delta={e:.2} (MUST BE 0.0!)\n", .{
        formatSec(mtp_sum.elapsed_ns),
        mtp_sum.tokens_processed,
        frozen_delta,
    });
    if (frozen_delta != 0.0) {
        try out.writeAll("FATAL: base weights mutated during frozen-backbone MTP training!\n");
        try out.flush();
        return error.FrozenWeightsMutated;
    }

    // Re-verify Base FP32 PPL AFTER MTP training (must be 0.000 unchanged!)
    const after_eval_64 = blk: {
        var eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev, &train_kernels, &photon_kernels, null, loaded.weights.config, .f32);
        defer eng.deinit();
        try eng.uploadWeights(&loaded.weights);
        break :blk try eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
    };
    const after_eval_long: ?@TypeOf(after_eval_64) = if (long_windows.len > 0) blk: {
        var eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev, &train_kernels, &photon_kernels, null, loaded.weights.config, .f32);
        defer eng.deinit();
        try eng.uploadWeights(&loaded.weights);
        break :blk try eng.evalWindowsMetal(long_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 4);
    } else null;

    try out.print("      Base FP32 after MTP : val_ppl_{d}={d:.3} (delta={d:.6})", .{
        opts.eval_seq_len,
        after_eval_64.perplexity,
        @abs(after_eval_64.perplexity - base_eval_64.perplexity),
    });
    if (after_eval_long) |al| {
        try out.print(" val_ppl_{d}={d:.3} (delta={d:.6})", .{
            opts.long_eval_seq_len,
            al.perplexity,
            @abs(al.perplexity - base_eval_long.?.perplexity),
        });
    }
    try out.writeAll("\n");

    const out_fname = opts.out_name orelse "smolphoton-135m-rung4-mtp.rfrt";
    const exported = try conv_init.exportConvertedCheckpointFile(
        gpa,
        io,
        &loaded.weights,
        opts.out_dir,
        out_fname,
        opts.seed + 401,
        loaded.max_seq_len,
    );
    try out.print("[4/4] Exported RFRT v2 MTP Checkpoint: {s}/{s}\n", .{ opts.out_dir, out_fname });
    try out.print("      bytes={d} params={d} mtp_num_heads={d} is_synthetic_fixture={} sha256={s}\n", .{
        exported.byte_size,
        exported.total_params,
        loaded.weights.config.mtp_num_heads,
        exported.is_synthetic_fixture,
        exported.formatHex(),
    });
    try out.print("      Metal device accounting: live_buffers={d} peak_allocated={d} B\n", .{
        metal_dev.accounting.live_buffer_count,
        metal_dev.accounting.peak_allocated_bytes,
    });
    try out.print("Total pipeline wall-clock: {d:.2}s\n", .{formatSec(nowNs() -| t_pipeline_start)});
    try out.flush();
}
