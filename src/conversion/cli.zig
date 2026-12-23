const std = @import("std");
const Io = std.Io;
const refract = @import("refract");

const core = refract.core;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const qwen38 = refract.qwen38;
const training = refract.training;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const calibrate = conversion.calibrate;
const metal_distill = conversion.metal_distill;
const wsp = conversion.wsp;
const lora = conversion.lora;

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
    hf_dir: []const u8 = "zig-out/hf-cache/SmolLM2-135M",
    corpus_dir: []const u8 = "zig-out/hf-cache/wikitext2",
    val_corpus_dir: ?[]const u8 = null,
    out_dir: []const u8 = "zig-out/models",
    out_name: ?[]const u8 = null,
    preset: conv_init.ConversionPreset = .auto,
    layer_map: conv_init.LayerMapMode = .sequential,
    swa_window: u32 = photon.DEFAULT_LOCAL_SWA_WINDOW,
    swa_window_explicit: bool = false,
    sparse_recall_k: u32 = photon.DEFAULT_SPARSE_RECALL_TOP_K,
    sparse_recall_k_explicit: bool = false,
    indexer_dim: u32 = photon.DEFAULT_LIGHTNING_INDEXER_DIM,
    indexer_heads: u32 = photon.DEFAULT_LIGHTNING_INDEXER_HEADS,
    indexer_explicit: bool = false,
    indexer_loss_weight: f32 = 0.5,
    indexer_prose_loss_weight: f32 = 0.25,
    indexer_lr_scale: f32 = 5.0,
    needle_eval: bool = false,
    needle_eval_trials: usize = 64,
    needle_mix_ratio: f32 = 0.0,
    needle_answer_weight: f32 = 1.0,
    chat_mix_ratio: f32 = 0.0,
    ridge_init: bool = false,
    ridge_windows: usize = 64,
    ridge_lambda: f64 = 0.01,
    stage0_steps: usize = 0,
    stage0_lr: f32 = 1.5e-3,
    stage0_aux_weight: f32 = 0.05,
    kl_mode: metal_distill.KlMode = .topk64,
    kl_topk: usize = calibrate.DISTILL_TOP_K,
    seq_len: usize = 128,
    eval_seq_len: usize = 64,
    batch_size: usize = 16,
    train_windows_cap: usize = 0, // 0 = unlimited on metal, defaults to 256 on cpu
    eval_windows_cap: usize = 32,
    phase1_steps: usize = 200,
    phase1_steps_explicit: bool = false,
    phase2_steps: usize = 800,
    steps_override: ?usize = null,
    freeze_backbone: bool = false,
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
    rec_loss_mode: photon.RecLossMode = .jepa_smooth_l1,
    rec_ema_decay: f32 = 0.996,
    rec_scheduled_p: f32 = 0.30,
    long_eval: bool = false,
    long_eval_seq_len: usize = 512,
    long_drift_tokens: usize = 192,
    eval_only: bool = false,
    no_export: bool = false,
    verify_teacher_parity: bool = false,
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
    // Track F: Streaming WSP Stage A + Offline Teacher Top-K Cache + Frozen-Backbone LoRA
    wsp_init: bool = false,
    wsp_cal_tokens: usize = 4096,
    dec1_layers: ?usize = null,
    enc2_layers: ?usize = null,
    enc1_layers: ?usize = null,
    dec2_layers: ?usize = null,
    stride_rope: bool = false,
    l1_chunker: photon.ChunkerType = .concat,
    bos_sink_conv1: bool = true,
    bos_token_id: ?u32 = null,
    offline_teacher_cache: ?[]const u8 = null,
    offline_cache_windows: usize = 0,
    lora_rank: usize = 0,
    lora_alpha: f32 = 16.0,
    lora_lr_scale: f32 = 1.0,
    // Scale-ready training: gradient accumulation, mmap binary shards, atomic RFTS checkpointing, HINT8 export
    grad_accum_steps: usize = 1,
    lr_total_steps: usize = 0,
    save_every: usize = 0,
    checkpoint_path: ?[]const u8 = null,
    save_best_path: ?[]const u8 = null,
    resume_state_path: ?[]const u8 = null,
    token_shards_path: ?[]const u8 = null,
    val_token_shards_path: ?[]const u8 = null,
    pack_shards_in: ?[]const u8 = null,
    pack_shards_out: ?[]const u8 = null,
    export_hint8: bool = false,
    export_hint8_pc: bool = false,
    streaming_27b: bool = false,
    grad_checkpoint: bool = true,
    detach_recall_kv: bool = true,
    // Experimental strictly gradient-free analytical WSP pipeline (`exp/wsp`, does not alter `--wsp-init`)
    analytical_wsp: bool = false,
    chunk_sizes: [2]usize = .{ 4, 4 },
    run_gates: conversion.analytical_pipeline.GateSelection = .all,
    compile_recgen: bool = false,
    export_rfrt_path: ?[]const u8 = null,
    ledger_out_path: ?[]const u8 = null,
    // Experimental Phase II strictly gradient-free pipeline (`exp/wsp`)
    phase2_mode: ?conversion.phase2_pipeline.Phase2Mode = null,
    phase2_rfrt_path: ?[]const u8 = null,
    native_hint8_rfrt_path: ?[]const u8 = null,
    phase2_run_id: []const u8 = "p2_default",
    phase2_max_context: usize = 4096,
    phase2_use_test_split: bool = false,
    phase2_profile_layers: bool = false,
    phase2_prune_count: usize = 0,
    phase2_prune_layers_csv: ?[]const u8 = null,
    phase2_prune_gdn_only: bool = false,
    phase2_compile_mode: conversion.block_compile.CompileMode = .absorb_and_heal_cascade,
    phase2_no_build_photon: bool = false,
    phase2_recgen_horizons_csv: []const u8 = "64,256,1024",
    phase2_no_capabilities: bool = false,
    phase2_one_softmax_bg: generation.OneSoftmaxBgMode = .none,
    // Experimental Phase III strictly gradient-free pipeline (`exp/wsp`)
    phase3_mode: ?conversion.phase3_pipeline.Phase3Mode = null,
    phase3_wt2_dir: []const u8 = "zig-out/hf-cache/wikitext2-full",
    phase3_manifest_out: []const u8 = "docs/experiments/wsp/phase3_manifest.json",
    phase3_partition: conversion.phase3_eval.CorpusPartitionKind = .fw_dev,
    phase3_allow_confirmation: bool = false,
    phase3_prompt_len: usize = 64,
    phase3_cont_len: usize = 1024,
    phase3_router_mode: generation.SparseRouterMode = .quest_hybrid,
    phase3_router_refresh: u32 = 1,
    phase3_router_inv_temp: f32 = 1.0,
    phase3_router_hybrid_alpha: f32 = 0.5,
    phase3_router_min_layer_frac: f32 = 0.5,
    phase3_bg_log_w_bias: f32 = 0.0,
    phase3_fused_hint8: bool = false,
    phase3_needle_trials: usize = 20,
    phase3_needle_filler_sents: usize = 32,
    phase3_needle_max_new: usize = 24,
    phase3_bench_repeats: usize = 5,
    phase3_run_capabilities: bool = false,
    phase3_model_label: []const u8 = "photon_cand",
    // Experimental Phase IV strictly gradient-free multi-domain compiler & strict manifest eval (`exp/wsp`)
    phase4_mode: ?conversion.phase4_pipeline.Phase4Mode = null,
    phase4_base_dir: []const u8 = "zig-out/hf-cache/refract-phase4",
    phase4_manifest_path: ?[]const u8 = null,
    phase4_suite_name: []const u8 = "1k",
    phase4_suite_name_explicit: bool = false,
    phase4_fit_tier: []const u8 = "diverse_32768",
    phase4_val_tier: []const u8 = "dev_act_val_4096",
    phase4_solver_backend: conversion.phase4_solver.SolverBackend = .primal_exact,
    phase4_subspace_rank: usize = 1024,
    phase4_uniform_lambda: bool = false,
    phase4_domain_balanced_weights: bool = false,
    phase4_memory_budget_gib: u64 = 90,
    phase4_eval_limit: usize = 0,
    phase4_per_domain_limit: usize = 0,
    phase4_expected_manifest_sha: ?[]const u8 = null,
    phase4_recall_repr: generation.RecallRepresentationMode = .stateless_halo,
    phase4_halo_blocks: u32 = 1,
    phase4_kv_cap_mib: u32 = 256,
    phase4_bg_top_m: u32 = 32,
    phase4_native_kv_i8: bool = false,
    phase4_native_prefill_chunk: usize = 0,
    phase4_needle_skip_dense_e: bool = false,
    phase4_needle_skip_halo_sweep: bool = false,
    // Experimental Phase V P5-G1 2x2 factorial diagnostic oracle & P5-G0.4b chat sanity (`exp/wsp`)
    phase5_mode: ?CliPhase5Mode = null,
    phase5_gen_mode: conversion.phase5_oracle.Phase5GenModeSelection = .rec_gen,
    phase5_state_fidelity_windows: usize = 1,
    phase5_probe_layers_csv: ?[]const u8 = null,
    phase5_bootstrap_resamples: usize = 2000,
    phase5_bootstrap_resamples_explicit: bool = false,
    phase5_chat_out_dir: []const u8 = conversion.phase5_chat_eval.DEFAULT_CHAT_SANITY_OUT_DIR,
    phase5_oasst_jsonl_path: ?[]const u8 = null,
    phase5_prior_p4_docs_path: ?[]const u8 = null,
    phase5_include_assistant_eos: bool = false,
    phase5_chat_max_window_tokens: usize = 1024,
    // P5-G3.3 (g3_needles) & P5-G6 (g6_recgen) options
    phase5_promotion_lock_path: ?[]const u8 = null,
    phase5_needle_trials: usize = conversion.phase5_retrieval.DEFAULT_DEV_TRIALS,
    phase5_needle_prompt_len: usize = 2048,
    phase5_needle_max_new: usize = 24,
    phase5_needle_repr_ablation: conversion.phase5_retrieval.ReprAblationSuite = .single_op,
    phase5_needle_controlled_trace: bool = true,
    phase5_recgen_horizons_csv: []const u8 = "64,256,512,1024,2048",
    phase5_recgen_horizons_explicit: bool = false,
    phase5_free_greedy_max_new: usize = 256,
    phase5_free_greedy_windows: usize = 4,
    phase6_recgen_diagnose_router: bool = false,
    // Phase V G2/G3 causal prefill, extrema router & bounded cache retention CLI controls
    p5_prefill_mode: generation.session.Phase5PrefillMode = .legacy_swa,
    p5_group_q: u32 = 32,
    p5_swa_w: ?u32 = null,
    p5_pin_sink_blocks: u32 = 1,
    p5_include_g2: bool = false,
    p5_router_mode: generation.session.Phase5RouterMode = .legacy,
    p5_cache_policy: generation.session.Phase5CachePolicy = .recency_ring,
    p5_cache_policy_explicit: bool = false,
    p5_miss_policy: ?generation.session.CompressedKvMissPolicy = null,
    p5_max_visits: u32 = 256,
    p5_adaptive_k_min: u32 = 0,
    p5_adaptive_k_max: u32 = 0,
    p5_adaptive_mass_thresh: f32 = 0.0,
    p5_query_pool_len: u32 = 8,
    p5_max_bg_nodes: u32 = 64,
    p5_profile_prefill: bool = false,
    // P5-G7 Fresh Sealed Confirmation Corpus Builder & Capability Suite options
    p5_confirm_out_dir: []const u8 = conversion.phase5_confirm_builder.DEFAULT_CONFIRM_OUT_DIR,
    p5_confirm_fresh_acq_dir: ?[]const u8 = null,
    p5_confirm_acquire_fresh: bool = false,
    p5_confirm_inventory_only: bool = false,
    p5_confirm_no_seal: bool = false,
    p5_confirm_max_docs_per_dom: usize = 2500,
    p5_confirm_max_dolma_lines: usize = 0,
    p5_release_lower_enc_weights: bool = false,
    // P5-G7 Promotion Lock generator & confirmation metadata flags
    p5_lock_out_path: ?[]const u8 = null,
    p5_binary_path: ?[]const u8 = null,
    p5_build_git_sha: []const u8 = "",
    p5_build_flags: []const u8 = "",
    p5_dev_criterion: []const u8 = "",
    p5_source_manifest_path: ?[]const u8 = null,
    tokenizer_json_path: ?[]const u8 = null,
    p5_chat_template_path: ?[]const u8 = null,
    p5_required_suites_csv: ?[]const u8 = null,
    p5_measurement_mode: []const u8 = "direct_monotonic",
    // Phase VI CLI options (`--phase6-mode`)
    phase6_mode: ?CliPhase6Mode = null,
    p6_cells_csv: []const u8 = "dd,fd,bd,fm,fo_shared_lag1,fo_shared_lag0,fo_perlayer_lag0,f0,f_rand,fc_closed_loop,fi_exact,fi_int8_allhit,fc_open_loop,fbg_none,fbg_hier_adaptive",
    p6_analyze_final_step: bool = true,
    p6_out_dir: []const u8 = conversion.phase6_corpus.DEFAULT_PHASE6_OUT_DIR,
    p6_acq_dir: []const u8 = conversion.phase6_corpus.DEFAULT_PHASE6_ACQ_DIR,
    p6_p4_base_dir: []const u8 = conversion.phase6_corpus.DEFAULT_P4_BASE_DIR,
    p6_p5_confirm_dir: []const u8 = conversion.phase6_corpus.DEFAULT_P5_CONFIRM_DIR,
    p6_acquire_fresh: bool = false,
    p6_acq_pages_per_block: usize = 2,
    p6_no_seal: bool = false,
    p6_enforce_128k_domains: bool = true,
    p6_partition: conversion.phase6_corpus.Phase6Partition = .dev,
    p6_needle_trials: usize = conversion.phase6_needles.MIN_TRIALS_SHORT_MID,
    p6_needle_prompt_len: usize = 15360,
    p6_needle_queries_per_prefix: usize = 2,
    p6_needle_max_new: usize = 32,
    p6_needle_cells_csv: []const u8 = "fm,f0",
    p6_thinking_mode: conversion.phase6_capability.ThinkingMode = .thinking_low,
    p6_cap_tasks: usize = conversion.phase6_capability.TASKS_PER_CATEGORY,
    p6_cap_long_qa_tokens: usize = 4608,
    p6_presence_penalty_milli: u32 = 0,
    p6_lock_path: ?[]const u8 = null,
    p6_strict_v3: bool = false,
    p6_router_subblock_count: u32 = 1,
    p6_router_shortlist_alpha: u32 = 4,
    p6_router_submodular_tau: f32 = 0.75,
    p6_router_adaptive_cov_thresh: f32 = 0.0,
    p6_router_k_min: u32 = 16,
    p6_router_evicted_slack_bias: f32 = 0.0,
    p6_turn_trigger: bool = false,
    p6_router_sticky_gamma: f32 = 0.85,
    p6_router_sticky_beta: f32 = 0.0,
    p6_router_xlayer_alpha: f32 = 0.0,
    p6_prefill_route_q: u32 = 0,
    native_hybrid_exact: bool = false,
    p6_ablation: generation.session.P6AblationArm = .r00,
    p6_sticky_resident_only: bool = false,
    p6_retention_policy: ?generation.session.P6RetentionPolicy = null,
    p7_sdpa_opt_stage: u8 = 0,
    p7_profile_prefill_stages: bool = false,
    p7_fast_prefill: bool = false,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
    p7_cap_budget_mult: u32 = 1,
    p7_needle_seed: ?u64 = null,
    min_free_disk_gib: u64 = conversion.phase6_corpus.DEFAULT_MIN_FREE_DISK_GIB,
    keep_acq_cache: bool = false,
};

const CliPhase6Mode = enum {
    g1_oracle,
    g0_corpus_build,
    g0_needles,
    g4_stream_profile,
    g5_capability,
    lock_v3_verify,
    lock_v3_generate,
    phase7_lock_verify,

    fn parse(s: []const u8) ?CliPhase6Mode {
        if (std.mem.eql(u8, s, "g1_oracle")) return .g1_oracle;
        if (std.mem.eql(u8, s, "g0_corpus_build")) return .g0_corpus_build;
        if (std.mem.eql(u8, s, "g0_needles")) return .g0_needles;
        if (std.mem.eql(u8, s, "g4_stream_profile")) return .g4_stream_profile;
        if (std.mem.eql(u8, s, "g5_capability")) return .g5_capability;
        if (std.mem.eql(u8, s, "lock_v3_verify")) return .lock_v3_verify;
        if (std.mem.eql(u8, s, "lock_v3_generate") or std.mem.eql(u8, s, "lock_v3_write")) return .lock_v3_generate;
        if (std.mem.eql(u8, s, "phase7_lock_verify") or std.mem.eql(u8, s, "phase7-lock-verify")) return .phase7_lock_verify;
        return null;
    }
};

const CliPhase5Mode = enum {
    g1_oracle,
    g2_oracle,
    build_chat_sanity,
    chat_sanity_eval,
    g3_needles,
    g6_recgen,
    build_confirm_corpus,
    generate_promotion_lock,
    g7_capability,

    fn parse(s: []const u8) ?CliPhase5Mode {
        if (conversion.phase5_oracle.Phase5Mode.parse(s)) |om| {
            return switch (om) {
                .g1_oracle => .g1_oracle,
                .g2_oracle => .g2_oracle,
            };
        }
        if (std.mem.eql(u8, s, "build_chat_sanity")) return .build_chat_sanity;
        if (std.mem.eql(u8, s, "chat_sanity_eval")) return .chat_sanity_eval;
        if (std.mem.eql(u8, s, "g3_needles")) return .g3_needles;
        if (std.mem.eql(u8, s, "g6_recgen")) return .g6_recgen;
        if (std.mem.eql(u8, s, "build_confirm_corpus")) return .build_confirm_corpus;
        if (std.mem.eql(u8, s, "generate_promotion_lock")) return .generate_promotion_lock;
        if (std.mem.eql(u8, s, "g7_capability")) return .g7_capability;
        return null;
    }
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
            if (opts.swa_window == 0) return error.InvalidArguments;
            opts.swa_window_explicit = true;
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
            if (opts.indexer_dim == 0 or opts.indexer_dim > photon.MAX_LIGHTNING_INDEXER_DIM) return error.InvalidArguments;
            opts.indexer_explicit = true;
        } else if (std.mem.eql(u8, arg, "--indexer-heads")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.indexer_heads = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.indexer_heads == 0 or opts.indexer_heads > photon.MAX_LIGHTNING_INDEXER_HEADS) return error.InvalidArguments;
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
        } else if (std.mem.eql(u8, arg, "--needle-answer-weight")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.needle_answer_weight = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.needle_answer_weight) or opts.needle_answer_weight < 1.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--chat-mix-ratio")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.chat_mix_ratio = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.chat_mix_ratio) or opts.chat_mix_ratio < 0.0 or opts.chat_mix_ratio >= 1.0) return error.InvalidArguments;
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
        } else if (std.mem.eql(u8, arg, "--topk")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.kl_topk = try std.fmt.parseInt(usize, args[i], 10);
            if (opts.kl_topk == 0 or opts.kl_topk > 64) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--eval-seq-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.eval_seq_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--batch-size")) {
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
        } else if (std.mem.eql(u8, arg, "--phase1-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase1_steps = try std.fmt.parseInt(usize, args[i], 10);
            opts.phase1_steps_explicit = true;
        } else if (std.mem.eql(u8, arg, "--phase2-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.steps_override = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--freeze-backbone")) {
            opts.freeze_backbone = true;
            opts.phase2_full = false;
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
        } else if (std.mem.eql(u8, arg, "--phase2-lr")) {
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
        } else if (std.mem.eql(u8, arg, "--no-export")) {
            opts.no_export = true;
        } else if (std.mem.eql(u8, arg, "--verify-teacher-parity")) {
            opts.verify_teacher_parity = true;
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
        } else if (std.mem.eql(u8, arg, "--wsp-init")) {
            opts.wsp_init = true;
        } else if (std.mem.eql(u8, arg, "--wsp-cal-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.wsp_cal_tokens = try std.fmt.parseInt(usize, args[i], 10);
            if (opts.wsp_cal_tokens < 64) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--dec1-layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.dec1_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--enc2-layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.enc2_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--enc1-layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.enc1_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--dec2-layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.dec2_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--stride-rope")) {
            opts.stride_rope = true;
        } else if (std.mem.eql(u8, arg, "--l1-chunker")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            if (std.mem.eql(u8, args[i], "concat")) {
                opts.l1_chunker = .concat;
            } else if (std.mem.eql(u8, args[i], "rmsnorm_linear") or std.mem.eql(u8, args[i], "rmsnorm-linear")) {
                opts.l1_chunker = .rmsnorm_linear;
            } else if (std.mem.eql(u8, args[i], "linear")) {
                opts.l1_chunker = .linear;
            } else {
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, arg, "--bos-sink-conv1")) {
            opts.bos_sink_conv1 = true;
        } else if (std.mem.eql(u8, arg, "--no-bos-sink-conv1")) {
            opts.bos_sink_conv1 = false;
        } else if (std.mem.eql(u8, arg, "--bos-token-id")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.bos_token_id = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--offline-teacher-cache")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.offline_teacher_cache = args[i];
        } else if (std.mem.eql(u8, arg, "--offline-cache-windows")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.offline_cache_windows = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lora-rank")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lora_rank = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lora-alpha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lora_alpha = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--lora-lr-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lora_lr_scale = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--grad-accum")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.grad_accum_steps = try std.fmt.parseInt(usize, args[i], 10);
            if (opts.grad_accum_steps == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--lr-total-steps")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.lr_total_steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--save-every")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.save_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--checkpoint")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.checkpoint_path = args[i];
        } else if (std.mem.eql(u8, arg, "--save-best")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.save_best_path = args[i];
        } else if (std.mem.eql(u8, arg, "--resume-state")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.resume_state_path = args[i];
        } else if (std.mem.eql(u8, arg, "--token-shards")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.token_shards_path = args[i];
        } else if (std.mem.eql(u8, arg, "--val-token-shards")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.val_token_shards_path = args[i];
        } else if (std.mem.eql(u8, arg, "--pack-shards-in")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.pack_shards_in = args[i];
        } else if (std.mem.eql(u8, arg, "--pack-shards-out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.pack_shards_out = args[i];
        } else if (std.mem.eql(u8, arg, "--export-hint8")) {
            opts.export_hint8 = true;
        } else if (std.mem.eql(u8, arg, "--export-hint8-pc")) {
            opts.export_hint8 = true;
            opts.export_hint8_pc = true;
        } else if (std.mem.eql(u8, arg, "--streaming-27b")) {
            opts.streaming_27b = true;
        } else if (std.mem.eql(u8, arg, "--grad-checkpoint")) {
            opts.grad_checkpoint = true;
        } else if (std.mem.eql(u8, arg, "--no-grad-checkpoint")) {
            opts.grad_checkpoint = false;
        } else if (std.mem.eql(u8, arg, "--detach-recall-kv")) {
            opts.detach_recall_kv = true;
        } else if (std.mem.eql(u8, arg, "--no-detach-recall-kv")) {
            opts.detach_recall_kv = false;
        } else if (std.mem.eql(u8, arg, "--analytical-wsp")) {
            opts.analytical_wsp = true;
        } else if (std.mem.eql(u8, arg, "--chunk-sizes")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            const comma = std.mem.indexOfScalar(u8, args[i], ',') orelse return error.InvalidArguments;
            opts.chunk_sizes[0] = try std.fmt.parseInt(usize, args[i][0..comma], 10);
            opts.chunk_sizes[1] = try std.fmt.parseInt(usize, args[i][comma + 1 ..], 10);
            if (opts.chunk_sizes[0] == 0 or opts.chunk_sizes[1] == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--run-gates")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.run_gates = conversion.analytical_pipeline.GateSelection.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--compile-recgen")) {
            opts.compile_recgen = true;
        } else if (std.mem.eql(u8, arg, "--export-rfrt")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.export_rfrt_path = args[i];
        } else if (std.mem.eql(u8, arg, "--ledger-out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.ledger_out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--phase2-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_mode = conversion.phase2_pipeline.Phase2Mode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--phase2-rfrt")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_rfrt_path = args[i];
        } else if (std.mem.eql(u8, arg, "--native-hint8-rfrt")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.native_hint8_rfrt_path = args[i];
        } else if (std.mem.eql(u8, arg, "--run-id")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_run_id = args[i];
        } else if (std.mem.eql(u8, arg, "--max-context")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_max_context = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--use-test-split")) {
            opts.phase2_use_test_split = true;
        } else if (std.mem.eql(u8, arg, "--profile-layers")) {
            opts.phase2_profile_layers = true;
        } else if (std.mem.eql(u8, arg, "--prune-count")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_prune_count = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--prune-layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_prune_layers_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--prune-gdn-only")) {
            opts.phase2_prune_gdn_only = true;
        } else if (std.mem.eql(u8, arg, "--compile-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_compile_mode = conversion.block_compile.CompileMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--no-build-photon")) {
            opts.phase2_no_build_photon = true;
        } else if (std.mem.eql(u8, arg, "--recgen-horizons")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_recgen_horizons_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--no-capabilities")) {
            opts.phase2_no_capabilities = true;
        } else if (std.mem.eql(u8, arg, "--one-softmax-bg")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase2_one_softmax_bg = generation.OneSoftmaxBgMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--phase3-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_mode = conversion.phase3_pipeline.Phase3Mode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--wt2-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_wt2_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--manifest-out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_manifest_out = args[i];
        } else if (std.mem.eql(u8, arg, "--partition")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_partition = conversion.phase3_eval.CorpusPartitionKind.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--allow-confirmation")) {
            opts.phase3_allow_confirmation = true;
        } else if (std.mem.eql(u8, arg, "--prompt-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_prompt_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--cont-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_cont_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--router-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_router_mode = generation.SparseRouterMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--router-refresh")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_router_refresh = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--router-inv-temp")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_router_inv_temp = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--router-hybrid-alpha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_router_hybrid_alpha = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--router-min-layer-frac")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_router_min_layer_frac = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--bg-log-w-bias")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_bg_log_w_bias = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--fused-hint8")) {
            opts.phase3_fused_hint8 = true;
        } else if (std.mem.eql(u8, arg, "--p3-needle-trials")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_needle_trials = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p3-needle-filler")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_needle_filler_sents = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--bench-repeats")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_bench_repeats = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--run-capabilities")) {
            opts.phase3_run_capabilities = true;
        } else if (std.mem.eql(u8, arg, "--model-label")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase3_model_label = args[i];
        } else if (std.mem.eql(u8, arg, "--phase4-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_mode = conversion.phase4_pipeline.Phase4Mode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p4-base-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_base_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p4-manifest")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_manifest_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p4-suite")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_suite_name = args[i];
            opts.phase4_suite_name_explicit = true;
        } else if (std.mem.eql(u8, arg, "--p4-fit-tier")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_fit_tier = args[i];
        } else if (std.mem.eql(u8, arg, "--p4-val-tier")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_val_tier = args[i];
        } else if (std.mem.eql(u8, arg, "--p4-solver")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_solver_backend = conversion.phase4_solver.SolverBackend.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p4-subspace-rank")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_subspace_rank = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-uniform-lambda")) {
            opts.phase4_uniform_lambda = true;
        } else if (std.mem.eql(u8, arg, "--p4-domain-weights")) {
            opts.phase4_domain_balanced_weights = true;
        } else if (std.mem.eql(u8, arg, "--p4-mem-budget-gib")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_memory_budget_gib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-eval-limit")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_eval_limit = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-per-domain-limit")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_per_domain_limit = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-expected-manifest-sha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_expected_manifest_sha = args[i];
        } else if (std.mem.eql(u8, arg, "--p4-recall-repr")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_recall_repr = generation.RecallRepresentationMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p4-halo-blocks")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_halo_blocks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-kv-cap-mib") or std.mem.eql(u8, arg, "--p6-cap-mib")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_kv_cap_mib = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--native-hybrid-exact")) {
            opts.native_hybrid_exact = true;
        } else if (std.mem.eql(u8, arg, "--p4-bg-top-m")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_bg_top_m = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-native-kv-i8")) {
            opts.phase4_native_kv_i8 = true;
        } else if (std.mem.eql(u8, arg, "--p4-native-prefill-chunk")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase4_native_prefill_chunk = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p4-skip-dense-e")) {
            opts.phase4_needle_skip_dense_e = true;
        } else if (std.mem.eql(u8, arg, "--p4-skip-halo-sweep")) {
            opts.phase4_needle_skip_halo_sweep = true;
        } else if (std.mem.eql(u8, arg, "--phase5-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_mode = CliPhase5Mode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-gen-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_gen_mode = conversion.phase5_oracle.Phase5GenModeSelection.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-state-fidelity-windows")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_state_fidelity_windows = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-probe-layers")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_probe_layers_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-bootstrap-resamples")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_bootstrap_resamples = try std.fmt.parseInt(usize, args[i], 10);
            opts.phase5_bootstrap_resamples_explicit = true;
        } else if (std.mem.eql(u8, arg, "--p5-chat-out-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_chat_out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-oasst-jsonl")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_oasst_jsonl_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-prior-p4-docs")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_prior_p4_docs_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-include-assistant-eos")) {
            opts.phase5_include_assistant_eos = true;
        } else if (std.mem.eql(u8, arg, "--p5-chat-max-window-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_chat_max_window_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-promotion-lock")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_promotion_lock_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-needle-trials")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_needle_trials = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-needle-prompt-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_needle_prompt_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-needle-max-new")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_needle_max_new = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-repr-ablation")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_needle_repr_ablation = conversion.phase5_retrieval.ReprAblationSuite.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-no-controlled-trace")) {
            opts.phase5_needle_controlled_trace = false;
        } else if (std.mem.eql(u8, arg, "--p5-recgen-horizons")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_recgen_horizons_csv = args[i];
            opts.phase5_recgen_horizons_explicit = true;
        } else if (std.mem.eql(u8, arg, "--p5-free-greedy-max-new")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_free_greedy_max_new = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-free-greedy-windows")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase5_free_greedy_windows = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-recgen-diagnose-router")) {
            opts.phase6_recgen_diagnose_router = true;
        } else if (std.mem.eql(u8, arg, "--p5-prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_prefill_mode = generation.session.Phase5PrefillMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--profile-prefill")) {
            opts.p5_profile_prefill = true;
        } else if (std.mem.eql(u8, arg, "--p5-group-q")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            const q_val = try std.fmt.parseInt(u32, args[i], 10);
            if (!generation.session.Phase5PrefillMode.isValidGroupQ(q_val)) return error.InvalidArguments;
            opts.p5_group_q = q_val;
        } else if (std.mem.eql(u8, arg, "--p5-swa-w")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            const w_val = try std.fmt.parseInt(u32, args[i], 10);
            if (w_val == 0) return error.InvalidArguments;
            opts.p5_swa_w = w_val;
        } else if (std.mem.eql(u8, arg, "--p5-pin-sink-blocks")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_pin_sink_blocks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-include-g2")) {
            opts.p5_include_g2 = true;
        } else if (std.mem.eql(u8, arg, "--p5-router-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_router_mode = generation.session.Phase5RouterMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-cache-policy")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_cache_policy = generation.session.Phase5CachePolicy.parse(args[i]) orelse return error.InvalidArguments;
            opts.p5_cache_policy_explicit = true;
        } else if (std.mem.eql(u8, arg, "--p5-miss-policy")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_miss_policy = generation.session.CompressedKvMissPolicy.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-max-visits")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_max_visits = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p5_max_visits == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-adaptive-k-min")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_adaptive_k_min = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-adaptive-k-max")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_adaptive_k_max = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-adaptive-mass-thresh")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_adaptive_mass_thresh = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--p5-query-pool-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_query_pool_len = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p5_query_pool_len == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-max-bg-nodes")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_max_bg_nodes = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p5_max_bg_nodes == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p5-confirm-out-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_confirm_out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-confirm-fresh-acq-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_confirm_fresh_acq_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-confirm-acquire-fresh")) {
            opts.p5_confirm_acquire_fresh = true;
        } else if (std.mem.eql(u8, arg, "--p5-confirm-inventory-only")) {
            opts.p5_confirm_inventory_only = true;
        } else if (std.mem.eql(u8, arg, "--p5-confirm-no-seal")) {
            opts.p5_confirm_no_seal = true;
        } else if (std.mem.eql(u8, arg, "--p5-confirm-max-docs-per-dom")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_confirm_max_docs_per_dom = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-confirm-max-dolma-lines")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_confirm_max_dolma_lines = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p5-release-lower-enc-weights")) {
            opts.p5_release_lower_enc_weights = true;
        } else if (std.mem.eql(u8, arg, "--p5-lock-out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_lock_out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-binary-path")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_binary_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-build-git-sha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_build_git_sha = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-build-flags")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_build_flags = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-dev-criterion")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_dev_criterion = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-source-manifest")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_source_manifest_path = args[i];
        } else if (std.mem.eql(u8, arg, "--tokenizer-json")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.tokenizer_json_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-chat-template")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_chat_template_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-required-suites")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_required_suites_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--p5-measurement-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p5_measurement_mode = args[i];
        } else if (std.mem.eql(u8, arg, "--phase6-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.phase6_mode = CliPhase6Mode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-cells")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_cells_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-no-analyze-final-step")) {
            opts.p6_analyze_final_step = false;
        } else if (std.mem.eql(u8, arg, "--p6-out-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-acq-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_acq_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-p4-base-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_p4_base_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-p5-confirm-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_p5_confirm_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-acquire-fresh")) {
            opts.p6_acquire_fresh = true;
        } else if (std.mem.eql(u8, arg, "--p6-acq-pages")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_acq_pages_per_block = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-no-seal")) {
            opts.p6_no_seal = true;
        } else if (std.mem.eql(u8, arg, "--p6-no-enforce-128k-domains")) {
            opts.p6_enforce_128k_domains = false;
        } else if (std.mem.eql(u8, arg, "--p6-partition")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_partition = conversion.phase6_corpus.Phase6Partition.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-needle-trials")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_needle_trials = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-needle-prompt-len") or std.mem.eql(u8, arg, "--needle-prompt-len")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_needle_prompt_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-needle-queries-per-prefix")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_needle_queries_per_prefix = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-needle-max-new")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_needle_max_new = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-needle-cells")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_needle_cells_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-thinking-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_thinking_mode = conversion.phase6_capability.ThinkingMode.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-cap-tasks")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_cap_tasks = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-cap-long-qa-tokens")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_cap_long_qa_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-presence-penalty-milli")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_presence_penalty_milli = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-lock")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_lock_path = args[i];
        } else if (std.mem.eql(u8, arg, "--p6-strict-v3")) {
            opts.p6_strict_v3 = true;
        } else if (std.mem.eql(u8, arg, "--p6-subblock-count")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_subblock_count = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p6_router_subblock_count != 1 and opts.p6_router_subblock_count != 2) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-shortlist-alpha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_shortlist_alpha = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p6_router_shortlist_alpha == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-submodular-tau")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_submodular_tau = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.p6_router_submodular_tau) or opts.p6_router_submodular_tau <= 0.0 or opts.p6_router_submodular_tau > 1.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-adaptive-cov")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_adaptive_cov_thresh = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.p6_router_adaptive_cov_thresh) or opts.p6_router_adaptive_cov_thresh < 0.0 or opts.p6_router_adaptive_cov_thresh > 1.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-k-min")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_k_min = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p6_router_k_min == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-evicted-slack-bias")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_evicted_slack_bias = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.p6_router_evicted_slack_bias) or opts.p6_router_evicted_slack_bias < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-turn-trigger")) {
            opts.p6_turn_trigger = true;
        } else if (std.mem.eql(u8, arg, "--p6-sticky-gamma")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_sticky_gamma = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.p6_router_sticky_gamma) or opts.p6_router_sticky_gamma < 0.0 or opts.p6_router_sticky_gamma > 1.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-sticky-beta")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_sticky_beta = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.p6_router_sticky_beta) or opts.p6_router_sticky_beta < 0.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-xlayer-alpha")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_router_xlayer_alpha = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(opts.p6_router_xlayer_alpha) or opts.p6_router_xlayer_alpha < 0.0 or opts.p6_router_xlayer_alpha > 1.0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-prefill-route-q")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_prefill_route_q = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-ablation")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_ablation = generation.session.P6AblationArm.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p6-sticky-resident-only")) {
            opts.p6_sticky_resident_only = true;
        } else if (std.mem.eql(u8, arg, "--p6-retention")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_retention_policy = generation.session.P6RetentionPolicy.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p7-sdpa-opt")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p7_sdpa_opt_stage = try std.fmt.parseInt(u8, args[i], 10);
            if (opts.p7_sdpa_opt_stage > 3) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p7-profile-prefill-stages")) {
            opts.p7_profile_prefill_stages = true;
        } else if (std.mem.eql(u8, arg, "--p7-fast-prefill")) {
            opts.p7_fast_prefill = true;
        } else if (std.mem.eql(u8, arg, "--p6-bg-expand-budget")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_bg_expand_budget = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--p6-decode-router-refresh")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p6_decode_router_refresh = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p6_decode_router_refresh == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p7-cap-budget-mult")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p7_cap_budget_mult = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.p7_cap_budget_mult == 0) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--p7-needle-seed")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.p7_needle_seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "phase7-lock-verify") or std.mem.eql(u8, arg, "--phase7-lock-verify")) {
            opts.phase6_mode = .phase7_lock_verify;
        } else if (std.mem.eql(u8, arg, "--min-free-disk-gib")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            opts.min_free_disk_gib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--keep-acq-cache")) {
            opts.keep_acq_cache = true;
        } else {
            return error.InvalidArguments;
        }
    }
    if (opts.seq_len < 16 or opts.seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.eval_seq_len < 16 or opts.eval_seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.long_eval_seq_len < 16 or opts.long_eval_seq_len % 16 != 0) return error.InvalidArguments;
    if (opts.batch_size == 0) return error.InvalidArguments;
    if (opts.p6_prefill_route_q != 0 and (opts.p5_group_q == 0 or opts.p5_group_q % opts.p6_prefill_route_q != 0)) {
        return error.InvalidArguments;
    }
    if (opts.needle_mix_ratio + opts.chat_mix_ratio >= 1.0) return error.InvalidArguments;
    if (opts.steps_override) |n| {
        if (opts.freeze_backbone) {
            opts.phase1_steps = n;
            opts.phase1_steps_explicit = true;
            opts.phase2_steps = 0;
        } else {
            opts.phase1_steps = 0;
            opts.phase1_steps_explicit = true;
            opts.phase2_steps = n;
        }
    } else if (opts.freeze_backbone) {
        opts.phase2_steps = 0;
    }
    if ((opts.resume_path != null or opts.stage0_steps > 0) and !opts.phase1_steps_explicit) {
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
            if (b_lay.q_bias) |*bb| max_diff = @max(max_diff, sliceDiff(try bb.asSliceConst(f32), try a_lay.q_bias.?.asSliceConst(f32)));
            if (b_lay.k_bias) |*bb| max_diff = @max(max_diff, sliceDiff(try bb.asSliceConst(f32), try a_lay.k_bias.?.asSliceConst(f32)));
            if (b_lay.v_bias) |*bb| max_diff = @max(max_diff, sliceDiff(try bb.asSliceConst(f32), try a_lay.v_bias.?.asSliceConst(f32)));
            if (b_lay.q_norm) |*bn| max_diff = @max(max_diff, sliceDiff(try bn.asSliceConst(f32), try a_lay.q_norm.?.asSliceConst(f32)));
            if (b_lay.k_norm) |*bn| max_diff = @max(max_diff, sliceDiff(try bn.asSliceConst(f32), try a_lay.k_norm.?.asSliceConst(f32)));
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
            if (b_lay.q_bias) |*bb| max_diff = @max(max_diff, sliceDiff(try bb.asSliceConst(f32), try a_lay.q_bias.?.asSliceConst(f32)));
            if (b_lay.k_bias) |*bb| max_diff = @max(max_diff, sliceDiff(try bb.asSliceConst(f32), try a_lay.k_bias.?.asSliceConst(f32)));
            if (b_lay.v_bias) |*bb| max_diff = @max(max_diff, sliceDiff(try bb.asSliceConst(f32), try a_lay.v_bias.?.asSliceConst(f32)));
            if (b_lay.q_norm) |*bn| max_diff = @max(max_diff, sliceDiff(try bn.asSliceConst(f32), try a_lay.q_norm.?.asSliceConst(f32)));
            if (b_lay.k_norm) |*bn| max_diff = @max(max_diff, sliceDiff(try bn.asSliceConst(f32), try a_lay.k_norm.?.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.ffn_norm.asSliceConst(f32), try a_lay.ffn_norm.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_gate.asSliceConst(f32), try a_lay.w_gate.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_up.asSliceConst(f32), try a_lay.w_up.asSliceConst(f32)));
            max_diff = @max(max_diff, sliceDiff(try b_lay.w_down.asSliceConst(f32), try a_lay.w_down.asSliceConst(f32)));
        }
    }
    return max_diff;
}

fn configsCompatible(loaded: photon.PhotonConfig, target: photon.PhotonConfig) bool {
    return conversion.configsCompatible(loaded, target);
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
    const n_workers: usize = @max(1, @min(num_threads, @min(16, batch_size)));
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

    if (args.len > 1 and std.mem.eql(u8, args[1], "--p8-mode")) {
        try conversion.phase8.execute(arena, io, args, out);
        try out.flush();
        return;
    }
    for (args) |arg| if (std.mem.startsWith(u8, arg, "--p8-")) return error.ConflictingPhase8Flags;
    const opts = parseArgs(args) catch {
        try out.writeAll("Usage: refract-convert [--backend <metal|cpu>] [--preset <auto|smol135m|smol360m|smol1.7b|smol3b|qwen38-27b>] [--hf-dir <dir>] [--corpus-dir <dir>] [--val-corpus-dir <dir>] [--out-dir <dir>] [--out-name <file>] [--seq-len <T>] [--batch-size <B>] [--phase1-steps <N>] [--phase2-steps <N>]\n");
        try out.flush();
        std.process.exit(2);
    } orelse {
        try out.writeAll(
            \\Refract Pure-Zig & Metal GPU Dense LlamaForCausalLM / Qwen3.8 -> PHOTON Conversion & Distillation Pipeline
            \\
            \\Usage:
            \\  zig build convert -Doptimize=ReleaseFast -- [options]
            \\  --p8-mode validate|eval|trace|fit|verify --p8-job <job.json>
            \\    validate prints the resolved job and payload estimates without inference.
            \\    Phase VIII uses exclusive-create local outputs. Confirmation is sealed.
            \\
            \\Options:
            \\  --backend <metal|cpu>          Execution backend (default: metal)
            \\  --train-precision <bf16-nax|f32>  Metal training precision (default: bf16-nax, auto-fallback to f32)
            \\  --resume <checkpoint.rfrt>     Resume distillation from an existing validated RFRT checkpoint
            \\  --resume-state <ckpt.rfrt.state>  Restore full RFTS v1 training state (AdamW moments, step, RNG, EMA, cursor)
            \\  --checkpoint <path.rfrt>       Periodic/final atomic checkpoint target (+ <path>.state sidecar)
            \\  --save-every <N>               Save atomic checkpoint + RFTS state every N optimizer steps (0 = final only)
            \\  --save-best <path.rfrt>        Save atomic checkpoint + RFTS state whenever --eval-every beats best val NLL
            \\  --grad-accum <N>               Gradient accumulation microbatches per optimizer step (default: 1)
            \\  --lr-total-steps <N>           Optional cosine LR decay horizon across resumed runs (default: steps)
            \\  --token-shards <file|dir>      Zero-copy mmap binary token shard(s) (.rftd RFDS v1 or raw u32 .bin)
            \\  --val-token-shards <file|dir>  Zero-copy mmap binary validation token shard(s)
            \\  --pack-shards-in <file|dir>    Pure-Zig BPE tokenizer input to pack into --pack-shards-out <out.rftd>
            \\  --pack-shards-out <out.rftd>   Output RFDS v1 binary token shard path (exits after packing)
            \\  --export-hint8                 Pack eligible 2D projections (K % 256 == 0) as on-disk hint8_b256 on export
            \\  --export-hint8-pc              Pack eligible 2D projections (K % 256 == 0) as on-disk hint8_pc (per-channel) on export
            \\  --streaming-27b                Force adapters-only streaming WSP Stage A path (< 4 GiB GPU UMA; auto for Qwen3.8 or >10B)
            \\  --grad-checkpoint / --no-grad-checkpoint  Per-layer activation checkpointing (default: ON; exact gradients)
            \\  --detach-recall-kv / --no-detach-recall-kv  Stop-grad sparse-recall KV materialization (default: ON)
            \\  --preset <auto|smol135m|smol135m-l1|smol360m|smol1.7b|smol3b|qwen38-27b>  Target PHOTON preset (default: auto)
            \\  --layer-map <sequential|unet|asymmetric|full-dec1>  L=2 teacher layer map (default: sequential)
            \\  --wsp-init                     Run Streaming 1-Layer-at-a-Time WSP Stage A compiler (BI + Retrieval + Dual Ridge + BOS-sink)
            \\  --wsp-cal-tokens <N>           Calibration tokens for --wsp-init (default: 4096)
            \\  --dec1-layers / --enc2-layers / --enc1-layers / --dec2-layers <N>  Explicit asymmetric stack layer counts
            \\  --stride-rope                  Enable Nyquist-clamped cumulative-stride RoPE on enc[l]
            \\  --l1-chunker <concat|rmsnorm_linear|linear>  Level-1 chunker type (default: concat)
            \\  --bos-sink-conv1 / --no-bos-sink-conv1  Zero-shock BOS-sink conv[1] init (default: ON in --wsp-init)
            \\  --offline-teacher-cache <path> Compact RFTK v1 top-K teacher cache (streams 1 layer at a time, then frees teacher!)
            \\  --lora-rank <R> / --lora-alpha <F> / --lora-lr-scale <S>  Frozen-backbone FP32 LoRA folded cleanly into RFRT v1 at export
            \\  --swa-window <W>               dec[1] split-region SWA window (required > 0; default: 128)
            \\  --sparse-recall-k <K>          Lightning-Indexer-routed sparse fine-block recall top-K (1..64; default: 4; 0 allowed for eval ablation)
            \\  --needle-eval                  Run 64-trial held-out Exact Verbatim Needle-in-a-Haystack eval (distance 256..400 >> W=128)
            \\  --needle-eval-trials <N>       Number of held-out needle trials (default: 64)
            \\  --needle-mix-ratio <F>         Mix fraction F in [0, 1) of synthetic long-range verbatim copy windows into training (default: 0.0)
            \\  --needle-answer-weight <F>     Per-token CE/KL loss multiplier on verbatim needle answer spans (default: 1.0)
            \\  --chat-mix-ratio <F>           Mix fraction F in [0, 1) of multi-turn ChatML + XML tool-calling windows into training (default: 0.0)
            \\  --ridge-init                   Run closed-form FP64 Cholesky Ridge Regression adapter init before SGD
            \\  --ridge-windows <N>            Calibration windows for --ridge-init (default: 64)
            \\  --ridge-lambda <F>             Relative ridge regularization for --ridge-init (default: 0.01)
            \\  --stage0-steps <N>             Stage-0 direct teacher hidden-state alignment steps (NO lm_head; default: 0)
            \\  --stage0-lr <F>                Stage-0 peak adapter LR (default: 0.0015)
            \\  --stage0-aux-weight <F>        Stage-0 intermediate stack tap alignment weight (default: 0.05)
            \\  --kl-mode <topk|topk64|full>   Online GPU KL mode (default: topk64)
            \\  --topk <K>                     Top-K count in 1..64 for --kl-mode topk/topk64 (default: 64)
            \\  --hf-dir <dir>                 HF teacher directory (config.json, tokenizer.json, model.safetensors)
            \\  --corpus-dir <dir>             Training corpus directory (train_*.json)
            \\  --val-corpus-dir <dir>         Held-out validation directory (val_*.json; default: --corpus-dir)
            \\  --out-dir <dir>                Output directory for validated RFRT .rfrt checkpoints
            \\  --out-name <file>              Explicit final distilled checkpoint filename
            \\  --seq-len <T>                  Training sequence length divisible by 16 (default: 128)
            \\  --eval-seq-len <T>             Held-out validation window length divisible by 16 (default: 64)
            \\  --batch-size <B>               Sequences per optimizer step (default: 16)
            \\  --train-windows <N>            Max training windows (0 = unlimited on metal; default: 0)
            \\  --eval-windows <N>             Held-out validation windows (default: 32)
            \\  --phase1-steps <N>             Phase 1 frozen-backbone adapter warmup steps (default: 200; 0 if --resume)
            \\  --phase2-steps <N>             Phase 2 unfrozen distillation steps (0 to skip; default: 800)
            \\  --phase2-full / --phase2-selective  Unfreeze all 24/28/32 layers vs 10 interface layers (default: full)
            \\  --unfreeze-vocab               Also unfreeze dec_embed & lm_head in Phase 2 (default: frozen)
            \\  --adapter-lr <F>               Phase 1 peak adapter LR (default: 0.003)
            \\  --phase2-lr <F>                Phase 2 peak adapter LR (default: 0.0006)
            \\  --backbone-lr-scale <F>        Differential LR multiplier for pretrained layers (default: 0.2)
            \\  --vocab-lr-scale <F>           Differential LR multiplier for unfrozen dec_embed/lm_head (default: 0.15)
            \\  --indexer-dim <D>              Lightning Indexer projection dim D_idx (required > 0; default: 128)
            \\  --indexer-heads <H>            Lightning Indexer head count H_idx (divides D_idx; default: 4)
            \\  --indexer-loss-weight <F>      Lightning Indexer exact needle CE supervision weight (default: 0.5)
            \\  --indexer-prose-loss-weight <F> Lightning Indexer dense teacher block-attention KL weight (default: 0.25)
            \\  --indexer-lr-scale <F>         Differential LR multiplier for indexer.{w_q,w_k,w_head} (default: 5.0)
            \\  --lambda-ce <F>                Hard-label CE weight (default: 0.5)
            \\  --lambda-kl <F>                Teacher KL distillation weight (default: 0.5)
            \\  --temp <F>                     Distillation temperature (default: 2.0)
            \\  --alpha <F>                    Recursive consistency L_rec weight (default: 0.25)
            \\  --rec-loss-mode <cosine|jepa-smooth-l1>  L_rec formulation (default: jepa-smooth-l1)
            \\  --rec-ema-decay <F>            EMA momentum for JEPA lower encoder target in [0, 1) (default: 0.996)
            \\  --rec-scheduled-p <F>          1-step RecGen scheduled latent rollout probability in [0, 1] (default: 0.30)
            \\  --long-eval                    Run T=512 (> 4xW) WikiText-2 eval, conv[1] zeroing ablation & 192-tok RecGen drift
            \\  --long-eval-seq-len <T>        Long-context eval window length divisible by 16 (default: 512)
            \\  --long-drift-tokens <K>        Rollout steps for long RecGen drift audit (default: 192)
            \\  --eval-only                    Evaluate --resume checkpoint (including --long-eval) without training or exporting
            \\  --no-export                    Skip writing final RFRT checkpoint to disk (smoke/benchmark runs)
            \\  --verify-teacher-parity        Run exact FP32 CPU vs Metal teacher parity check (logits <= 1e-4, 16/16 greedy tokens) and exit
            \\  --freeze-backbone              Freeze all transferred backbone layers (train only chunker/converters/enc_embed/indexer/final_norms; prunes GPU grads & FP32 2D masters for 7B+ teachers)
            \\  --steps <N>                    Shorthand total distillation steps (sets phase1_steps=N with --freeze-backbone, else phase2_steps=N)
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
            \\  --phase5-mode <g1_oracle|build_chat_sanity|chat_sanity_eval|g3_needles|g6_recgen|build_confirm_corpus|generate_promotion_lock|g7_capability>  Phase V evaluation harness modes
            \\  --p5-confirm-out-dir <dir>     P5-G7 fresh sealed confirmation store output dir (default: zig-out/phase5-confirm)
            \\  --p5-confirm-fresh-acq-dir <d> P5-G7 fresh acquisition dir (e.g. zig-out/hf-cache/refract-phase5/acquisition)
            \\  --p5-confirm-acquire-fresh     P5-G7 verify HF revisions & fetch fresh high-offset pages into fresh-acq-dir
            \\  --p5-confirm-inventory-only    P5-G7 read-only local unused acquisition inventory without writing store
            \\  --p5-promotion-lock <path>     Sealed phase5_promotion_lock.json required for confirmation runs
            \\  --p5-lock-out <path>           Output path for --phase5-mode generate_promotion_lock
            \\  --p5-binary-path <path>        Frozen executable path hashed into/verified against promotion lock
            \\  --p5-build-git-sha <sha>       Git commit SHA bound in promotion lock
            \\  --p5-build-flags <flags>       Build flags string bound in promotion lock
            \\  --p5-dev-criterion <text>      Predeclared dev selection criterion bound in promotion lock
            \\  --p5-source-manifest <path>    Frozen sources.json path hashed into/verified against promotion lock
            \\  --tokenizer-json <path>        Optional explicit tokenizer.json path for lock/confirmation verification
            \\  --p5-chat-template <path>      Optional explicit chat_template.jinja path for lock/confirmation verification
            \\  --p5-required-suites <csv>     Optional CSV of confirmation suite names to bind in promotion lock (default: all)
            \\  --p5-measurement-mode <mode>   Measurement mode tag bound in promotion lock (default: direct_monotonic)
            \\  --p5-needle-trials <N>         P5-G3.3 needle trials per context (20-40 dev; >=100 confirmation)
            \\  --p5-needle-prompt-len <T>     P5-G3.3 target needle prompt length in tokens (default: 2048)
            \\  --p5-repr-ablation <single_op|all_controlled|exact_kv|int8_cached|summary_only>  P5-G3.3 controlled representation ablation
            \\  --p5-recgen-horizons <csv>     P5-G6 nested horizons CSV (default: 64,256,512,1024,2048)
            \\  --p6-recgen-diagnose-router    Dev-only router-isolation diagnostic for g6_recgen (rejected in confirmation/locked mode)
            \\  --p5-free-greedy-max-new <N>   P5-G6 closed-loop free-greedy max new tokens (default: 256)
            \\  --p5-free-greedy-windows <N>   P5-G6 number of free-greedy windows (default: 4)
            \\  --p5-release-lower-enc-weights Release lower-encoder GPU weight buffer (enc_embed) after final RecGen prefill
            \\  --p5-miss-policy <demote_to_bg|stateless_halo>  compressed_kv_int8 cache-miss policy (default: demote_to_bg for P5 modes)
            \\  --p6-subblock-count <1|2>      P6-G2 Option G2-B certified INT8 extrema sub-blocks per B=16 block (default: 1)
            \\  --p6-shortlist-alpha <N>       P6-G2 Stage-1 shortlist multiplier L = alpha*K (default: 4)
            \\  --p6-submodular-tau <f32>      P6-G2 capped-submodular coverage cap tau in (0,1] (default: 0.75)
            \\  --p6-adaptive-cov <f32>        P6-G2 adaptive-K coverage threshold in [0,1] (0.0 = fixed K)
            \\  --p6-k-min <N>                 P6-G2 adaptive-K minimum blocks when adaptive-cov > 0 (default: 16)
            \\  --p6-evicted-slack-bias <f32>  P6-G2 Stage-1 fallback bias for evicted blocks (default: 0.0)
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

    // Optional pure-Zig BPE shard packer (writes atomic checksummed RFDS v1 .rftd shard and exits)
    if (opts.pack_shards_in != null or opts.pack_shards_out != null) {
        const in_path = opts.pack_shards_in orelse return error.InvalidArguments;
        const out_path = opts.pack_shards_out orelse return error.InvalidArguments;
        var hf_dir_p = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
        defer hf_dir_p.close(io);
        var tok_p = try model.BpeTokenizer.openFile(gpa, hf_dir_p, io, "tokenizer.json");
        defer tok_p.deinit();
        const eos_id: u32 = tok_p.eosId() orelse tok_p.bosId() orelse 0;
        const t0 = nowNs();
        const hdr = try training.packInputToTokenShard(gpa, io, in_path, &tok_p, out_path, eos_id);
        const hex = "0123456789abcdef";
        var sha_hex: [64]u8 = undefined;
        for (hdr.sha256, 0..) |b, si| {
            sha_hex[si * 2] = hex[b >> 4];
            sha_hex[si * 2 + 1] = hex[b & 0x0f];
        }
        try out.print("Packed RFDS v1 shard: {s} ({d} tokens, vocab={d}, eos={d}, sha256={s}) in {d:.2}s\n", .{
            out_path,
            hdr.token_count,
            hdr.vocab_size,
            hdr.eos_token_id,
            sha_hex[0..64],
            formatSec(nowNs() -| t0),
        });
        try out.flush();
        return;
    }

    // Fail-closed disk-space floor before any large conversion/RFRT export output.
    const min_free_disk_bytes = conversion.phase6_corpus.gibToBytesSat(opts.min_free_disk_gib);
    if (opts.export_rfrt_path) |epath| {
        _ = try conversion.phase6_corpus.checkAvailableDiskSpaceBytes(epath, min_free_disk_bytes);
    }

    // Experimental Phase VI modes (`g1_oracle`, `g0_corpus_build`, `g0_needles`, `g5_capability`, `lock_v3_verify`)
    if (opts.phase6_mode) |p6_mode| {
        try runPhase6Cli(gpa, io, opts, p6_mode, out);
        return;
    }

    // Experimental Phase V modes (`g1_oracle`, `build_chat_sanity`, `chat_sanity_eval`) (`exp/wsp`)
    if (opts.phase5_mode) |p5_mode| {
        switch (p5_mode) {
            .g1_oracle, .g2_oracle => {
                try conversion.phase5_oracle.runPhase5OraclePipeline(gpa, io, .{
                    .mode = if (p5_mode == .g2_oracle) .g2_oracle else .g1_oracle,
                    .hf_dir = opts.hf_dir,
                    .p4_base_dir = opts.phase4_base_dir,
                    .manifest_path = opts.phase4_manifest_path,
                    .suite_name = opts.phase4_suite_name,
                    .photon_rfrt_path = opts.phase2_rfrt_path,
                    .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
                    .ledger_out_path = opts.ledger_out_path orelse conversion.phase5_oracle.DEFAULT_PHASE5_LEDGER_PATH,
                    .run_id = opts.phase2_run_id,
                    .model_label = opts.phase3_model_label,
                    .gen_mode = opts.phase5_gen_mode,
                    .max_context_tokens = opts.phase2_max_context,
                    .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
                    .bg_mode = opts.phase2_one_softmax_bg,
                    .bg_log_w_bias = opts.phase3_bg_log_w_bias,
                    .bg_adaptive_top_m = opts.phase4_bg_top_m,
                    .router_mode = opts.phase3_router_mode,
                    .router_refresh_interval = opts.phase3_router_refresh,
                    .router_inv_temp = opts.phase3_router_inv_temp,
                    .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                    .use_fused_hint8_decode = opts.phase3_fused_hint8,
                    .recall_repr_mode = opts.phase4_recall_repr,
                    .recall_halo_blocks = opts.phase4_halo_blocks,
                    .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
                    .native_kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
                    .native_prefill_chunk = opts.phase4_native_prefill_chunk,
                    .eval_windows_limit = opts.phase4_eval_limit,
                    .per_domain_limit = opts.phase4_per_domain_limit,
                    .bootstrap_resamples = opts.phase5_bootstrap_resamples,
                    .run_state_fidelity = opts.phase5_state_fidelity_windows > 0,
                    .state_fidelity_windows = opts.phase5_state_fidelity_windows,
                    .probe_layers_csv = opts.phase5_probe_layers_csv,
                    .seed = opts.seed,
                    .load_drafter = false,
                    .prefill_mode = opts.p5_prefill_mode,
                    .prefill_group_q = opts.p5_group_q,
                    .local_swa_window_override = opts.p5_swa_w,
                    .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
                    .include_g2_cells = opts.p5_include_g2,
                    .p5_router_mode = opts.p5_router_mode,
                    .p5_cache_policy = opts.p5_cache_policy,
                    .p5_miss_policy = opts.p5_miss_policy,
                    .p5_max_visited_nodes = opts.p5_max_visits,
                    .p5_adaptive_k_min = opts.p5_adaptive_k_min,
                    .p5_adaptive_k_max = opts.p5_adaptive_k_max,
                    .p5_adaptive_mass_thresh = opts.p5_adaptive_mass_thresh,
                    .p5_query_pool_len = opts.p5_query_pool_len,
                    .p5_max_bg_nodes = opts.p5_max_bg_nodes,
                }, out);
            },
            .build_chat_sanity => {
                const default_oasst = try std.fmt.allocPrint(gpa, "{s}/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl", .{opts.phase4_base_dir});
                defer gpa.free(default_oasst);
                const default_p4_docs = try std.fmt.allocPrint(gpa, "{s}/manifests/documents.jsonl", .{opts.phase4_base_dir});
                defer gpa.free(default_p4_docs);
                try conversion.phase5_chat_eval.runBuildChatSanityCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .oasst_jsonl_path = opts.phase5_oasst_jsonl_path orelse default_oasst,
                    .prior_p4_docs_jsonl_path = opts.phase5_prior_p4_docs_path orelse default_p4_docs,
                    .out_dir = opts.phase5_chat_out_dir,
                    .suite_name_v2 = if (opts.phase4_suite_name_explicit) opts.phase4_suite_name else conversion.phase5_chat_eval.DEFAULT_CHAT_SANITY_SUITE_V2,
                    .max_conversations = if (opts.phase4_eval_limit > 0) opts.phase4_eval_limit else 32,
                    .max_window_tokens = opts.phase5_chat_max_window_tokens,
                    .include_assistant_eos = opts.phase5_include_assistant_eos,
                }, out);
            },
            .chat_sanity_eval => {
                const default_man = try std.fmt.allocPrint(gpa, "{s}/dev_chat_sanity_v2_manifest.json", .{opts.phase5_chat_out_dir});
                defer gpa.free(default_man);
                const eval_gm: generation.GenerationMode = switch (opts.phase5_gen_mode) {
                    .hier_gen => .hier_gen,
                    .rec_gen, .both => .rec_gen,
                };
                try conversion.phase5_chat_eval.runChatSanityEvalCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .manifest_path = opts.phase4_manifest_path orelse default_man,
                    .suite_name = if (opts.phase4_suite_name_explicit) opts.phase4_suite_name else conversion.phase5_chat_eval.DEFAULT_CHAT_SANITY_SUITE_V2,
                    .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
                    .photon_rfrt_path = opts.phase2_rfrt_path,
                    .ledger_out_path = opts.ledger_out_path orelse conversion.phase5_chat_eval.DEFAULT_PHASE5_LEDGER_PATH,
                    .run_id = opts.phase2_run_id,
                    .model_label = opts.phase3_model_label,
                    .include_assistant_eos = opts.phase5_include_assistant_eos,
                    .eval_windows_limit = opts.phase4_eval_limit,
                    .native_kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
                    .native_prefill_chunk = opts.phase4_native_prefill_chunk,
                    .gen_mode = eval_gm,
                    .max_context_tokens = opts.phase2_max_context,
                    .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
                    .bg_mode = opts.phase2_one_softmax_bg,
                    .bg_log_w_bias = opts.phase3_bg_log_w_bias,
                    .bg_adaptive_top_m = opts.phase4_bg_top_m,
                    .router_mode = opts.phase3_router_mode,
                    .router_refresh_interval = opts.phase3_router_refresh,
                    .router_inv_temp = opts.phase3_router_inv_temp,
                    .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                    .use_fused_hint8_decode = opts.phase3_fused_hint8,
                    .recall_repr_mode = opts.phase4_recall_repr,
                    .recall_halo_blocks = opts.phase4_halo_blocks,
                    .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
                    .bootstrap_replicates = if (opts.phase5_bootstrap_resamples_explicit)
                        opts.phase5_bootstrap_resamples
                    else
                        conversion.phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
                    .seed = opts.seed,
                    .load_drafter = false,
                }, out);
            },
            // --- P5-G3.3 (g3_needles) & P5-G6 (g6_recgen) dispatch block ---
            .g3_needles => {
                const turn_trig = try resolveP6TurnTriggerTokensFromOpts(gpa, io, opts);
                try conversion.phase5_retrieval.runG3NeedlesCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
                    .photon_rfrt_path = opts.phase2_rfrt_path,
                    .ledger_out_path = opts.ledger_out_path orelse conversion.phase5_retrieval.DEFAULT_PHASE5_LEDGER_PATH,
                    .run_id = opts.phase2_run_id,
                    .model_label = opts.phase3_model_label,
                    .partition = if (opts.phase3_allow_confirmation) .confirmation else .development,
                    .promotion_lock_path = opts.phase5_promotion_lock_path,
                    .haystack_manifest_path = opts.phase4_manifest_path,
                    .haystack_suite_name = opts.phase4_suite_name,
                    .n_trials = opts.phase5_needle_trials,
                    .target_prompt_tokens = opts.phase5_needle_prompt_len,
                    .max_new_tokens = opts.phase5_needle_max_new,
                    .max_context_tokens = opts.phase2_max_context,
                    .swa_window = opts.swa_window,
                    .swa_window_explicit = opts.swa_window_explicit,
                    .block_size = 16,
                    .block_size_explicit = false,
                    .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
                    .bg_mode = opts.phase2_one_softmax_bg,
                    .bg_log_w_bias = opts.phase3_bg_log_w_bias,
                    .bg_adaptive_top_m = opts.phase4_bg_top_m,
                    .router_mode = opts.phase3_router_mode,
                    .router_refresh_interval = opts.phase3_router_refresh,
                    .router_inv_temp = opts.phase3_router_inv_temp,
                    .router_hybrid_alpha = opts.phase3_router_hybrid_alpha,
                    .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                    .use_fused_hint8_decode = opts.phase3_fused_hint8,
                    .recall_repr_mode = opts.phase4_recall_repr,
                    .recall_halo_blocks = opts.phase4_halo_blocks,
                    .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
                    .native_kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
                    .native_prefill_chunk = opts.phase4_native_prefill_chunk,
                    .repr_ablation = opts.phase5_needle_repr_ablation,
                    .controlled_route_trace = opts.phase5_needle_controlled_trace,
                    .bootstrap_replicates = if (opts.phase5_bootstrap_resamples_explicit)
                        opts.phase5_bootstrap_resamples
                    else
                        conversion.phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
                    .seed = opts.seed,
                    .load_drafter = false,
                    .p5_prefill_mode = opts.p5_prefill_mode,
                    .p5_group_q = opts.p5_group_q,
                    .p5_swa_w = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else null),
                    .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
                    .p5_router_mode = opts.p5_router_mode,
                    .p5_cache_policy = opts.p5_cache_policy,
                    .p5_miss_policy = opts.p5_miss_policy,
                    .p5_max_visits = opts.p5_max_visits,
                    .p5_adaptive_k_min = opts.p5_adaptive_k_min,
                    .p5_adaptive_k_max = opts.p5_adaptive_k_max,
                    .p5_adaptive_mass_thresh = opts.p5_adaptive_mass_thresh,
                    .p5_query_pool_len = opts.p5_query_pool_len,
                    .p5_max_bg_nodes = opts.p5_max_bg_nodes,
                    .p6_router_subblock_count = opts.p6_router_subblock_count,
                    .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
                    .p6_router_submodular_tau = opts.p6_router_submodular_tau,
                    .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
                    .p6_router_k_min = opts.p6_router_k_min,
                    .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
                    .p6_causal_turn_trigger_tokens = turn_trig.slice(),
                    .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
                    .p6_router_sticky_beta = opts.p6_router_sticky_beta,
                    .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
                    .p6_prefill_route_q = opts.p6_prefill_route_q,
                    .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
                    .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
                    .p6_sticky_resident_only = opts.p6_sticky_resident_only,
                    .p6_retention_policy = opts.p6_retention_policy,
                    .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                    .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
                    .p7_fast_prefill = opts.p7_fast_prefill,
                    .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                    .p6_decode_router_refresh = opts.p6_decode_router_refresh,
                    .include_assistant_eos = opts.phase5_include_assistant_eos,
                    .measurement_mode = opts.p5_measurement_mode,
                    .build_git_sha = if (opts.p5_build_git_sha.len > 0) opts.p5_build_git_sha else null,
                    .build_flags = if (opts.p5_build_flags.len > 0) opts.p5_build_flags else null,
                    .binary_path = opts.p5_binary_path,
                    .release_lower_enc_weights = opts.p5_release_lower_enc_weights,
                }, out);
            },
            .g6_recgen => {
                const turn_trig = try resolveP6TurnTriggerTokensFromOpts(gpa, io, opts);
                try conversion.phase5_recgen.runG6RecGenCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .manifest_path = opts.phase4_manifest_path,
                    .p4_base_dir = opts.phase4_base_dir,
                    .suite_name = opts.phase4_suite_name,
                    .partition = if (opts.phase3_allow_confirmation) .confirmation else .development,
                    .promotion_lock_path = opts.phase5_promotion_lock_path orelse opts.p6_lock_path,
                    .photon_rfrt_path = opts.phase2_rfrt_path,
                    .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
                    .ledger_out_path = opts.ledger_out_path orelse if (opts.p6_lock_path != null)
                        "docs/experiments/wsp/phase6_ledger.jsonl"
                    else
                        conversion.phase5_recgen.DEFAULT_PHASE5_LEDGER_PATH,
                    .run_id = opts.phase2_run_id,
                    .model_label = opts.phase3_model_label,
                    .horizons_csv = opts.phase5_recgen_horizons_csv,
                    .horizons_explicit = opts.phase5_recgen_horizons_explicit,
                    .free_greedy_max_new = opts.phase5_free_greedy_max_new,
                    .free_greedy_windows = opts.phase5_free_greedy_windows,
                    .eval_windows_limit = opts.phase4_eval_limit,
                    .max_context_tokens = opts.phase2_max_context,
                    .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
                    .bg_mode = opts.phase2_one_softmax_bg,
                    .bg_log_w_bias = opts.phase3_bg_log_w_bias,
                    .bg_adaptive_top_m = opts.phase4_bg_top_m,
                    .router_mode = opts.phase3_router_mode,
                    .router_refresh_interval = opts.phase3_router_refresh,
                    .router_inv_temp = opts.phase3_router_inv_temp,
                    .router_hybrid_alpha = opts.phase3_router_hybrid_alpha,
                    .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                    .use_fused_hint8_decode = opts.phase3_fused_hint8,
                    .recall_repr_mode = opts.phase4_recall_repr,
                    .recall_halo_blocks = opts.phase4_halo_blocks,
                    .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
                    .native_kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
                    .native_prefill_chunk = opts.phase4_native_prefill_chunk,
                    .bootstrap_replicates = if (opts.phase5_bootstrap_resamples_explicit)
                        opts.phase5_bootstrap_resamples
                    else
                        conversion.phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
                    .seed = opts.seed,
                    .load_drafter = false,
                    .p5_prefill_mode = opts.p5_prefill_mode,
                    .p5_group_q = opts.p5_group_q,
                    .p5_swa_w = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else null),
                    .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
                    .p5_router_mode = opts.p5_router_mode,
                    .p5_cache_policy = opts.p5_cache_policy,
                    .p5_miss_policy = opts.p5_miss_policy,
                    .p5_max_visits = opts.p5_max_visits,
                    .p5_adaptive_k_min = opts.p5_adaptive_k_min,
                    .p5_adaptive_k_max = opts.p5_adaptive_k_max,
                    .p5_adaptive_mass_thresh = opts.p5_adaptive_mass_thresh,
                    .p5_query_pool_len = opts.p5_query_pool_len,
                    .p5_max_bg_nodes = opts.p5_max_bg_nodes,
                    .p6_router_subblock_count = opts.p6_router_subblock_count,
                    .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
                    .p6_router_submodular_tau = opts.p6_router_submodular_tau,
                    .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
                    .p6_router_k_min = opts.p6_router_k_min,
                    .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
                    .p6_causal_turn_trigger_tokens = turn_trig.slice(),
                    .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
                    .p6_router_sticky_beta = opts.p6_router_sticky_beta,
                    .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
                    .p6_prefill_route_q = opts.p6_prefill_route_q,
                    .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
                    .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
                    .p6_sticky_resident_only = opts.p6_sticky_resident_only,
                    .p6_retention_policy = opts.p6_retention_policy,
                    .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                    .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
                    .p7_fast_prefill = opts.p7_fast_prefill,
                    .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                    .p6_decode_router_refresh = opts.p6_decode_router_refresh,
                    .include_assistant_eos = opts.phase5_include_assistant_eos,
                    .measurement_mode = opts.p5_measurement_mode,
                    .build_git_sha = if (opts.p5_build_git_sha.len > 0) opts.p5_build_git_sha else null,
                    .build_flags = if (opts.p5_build_flags.len > 0) opts.p5_build_flags else null,
                    .binary_path = opts.p5_binary_path,
                    .source_manifest_path = opts.p5_source_manifest_path,
                    .dev_selection_criterion = opts.p5_dev_criterion,
                    .release_lower_enc_weights = opts.p5_release_lower_enc_weights,
                    .diagnose_router_isolation = opts.phase6_recgen_diagnose_router,
                }, out);
            },
            // --- P5-G7 (build_confirm_corpus & g7_capability) dispatch block ---
            .build_confirm_corpus => {
                _ = try conversion.phase6_corpus.checkAvailableDiskSpaceBytes(opts.p5_confirm_out_dir, min_free_disk_bytes);
                try conversion.phase5_confirm_builder.runBuildConfirmCorpusCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .p4_base_dir = opts.phase4_base_dir,
                    .p5_acq_dir = opts.p5_confirm_fresh_acq_dir,
                    .acquire_fresh = opts.p5_confirm_acquire_fresh,
                    .out_dir = opts.p5_confirm_out_dir,
                    .include_assistant_eos = opts.phase5_include_assistant_eos,
                    .seal_readonly = !opts.p5_confirm_no_seal,
                    .max_docs_per_domain = opts.p5_confirm_max_docs_per_dom,
                    .max_lines_per_dolma_gz = opts.p5_confirm_max_dolma_lines,
                    .prior_docs_jsonl_path = opts.phase5_prior_p4_docs_path,
                    .inventory_only = opts.p5_confirm_inventory_only,
                }, out);
            },
            .generate_promotion_lock => {
                const eff_swa: u32 = opts.p5_swa_w orelse opts.swa_window;
                const eff_miss = conversion.phase5_lock.resolveEffectiveMissPolicyName(
                    opts.p5_prefill_mode,
                    opts.p5_router_mode,
                    opts.p5_cache_policy,
                    opts.p5_miss_policy,
                );
                const eff_mass_milli = try conversion.phase5_lock.encodeAdaptiveMassThresholdMilli(opts.p5_adaptive_mass_thresh);
                const eff_adaptive_policy = try conversion.phase5_lock.resolveAdaptivePolicyName(
                    @tagName(opts.p5_router_mode),
                    opts.p5_adaptive_k_min,
                    opts.p5_adaptive_k_max,
                    eff_mass_milli,
                );
                _ = try conversion.phase5_confirm_builder.runGeneratePromotionLockCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .confirm_manifest_path = opts.phase4_manifest_path,
                    .sources_manifest_path = opts.p5_source_manifest_path,
                    .out_lock_path = opts.p5_lock_out_path,
                    .required_suites_csv = opts.p5_required_suites_csv,
                    .binary_path = opts.p5_binary_path,
                    .build_git_sha = opts.p5_build_git_sha,
                    .build_flags = opts.p5_build_flags,
                    .native_rfrt_path = opts.native_hint8_rfrt_path,
                    .candidate_rfrt_path = opts.phase2_rfrt_path,
                    .tokenizer_json_path = opts.tokenizer_json_path,
                    .chat_template_path = opts.p5_chat_template_path,
                    .dev_selection_criterion = opts.p5_dev_criterion,
                    .op = .{
                        .prefill_mode = @tagName(opts.p5_prefill_mode),
                        .decode_mode = "rec_gen",
                        .swa_window = eff_swa,
                        .block_size = 16,
                        .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
                        .adaptive_policy = eff_adaptive_policy,
                        .adaptive_k_min = opts.p5_adaptive_k_min,
                        .adaptive_k_max = opts.p5_adaptive_k_max,
                        .adaptive_mass_threshold_milli = eff_mass_milli,
                        .router_mode = @tagName(opts.phase3_router_mode),
                        .router_refresh_interval = opts.phase3_router_refresh,
                        .router_inv_temp_milli = try conversion.phase5_lock.roundMilliChecked(opts.phase3_router_inv_temp),
                        .router_hybrid_alpha_milli = try conversion.phase5_lock.roundMilliChecked(opts.phase3_router_hybrid_alpha),
                        .router_min_layer_frac_milli = try conversion.phase5_lock.roundMilliChecked(opts.phase3_router_min_layer_frac),
                        .bg_mode = @tagName(opts.phase2_one_softmax_bg),
                        .bg_adaptive_top_m = opts.phase4_bg_top_m,
                        .bg_log_w_bias_milli = try conversion.phase5_lock.roundMilliChecked(opts.phase3_bg_log_w_bias),
                        .recall_repr_mode = @tagName(opts.phase4_recall_repr),
                        .recall_halo_blocks = opts.phase4_halo_blocks,
                        .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
                        .native_kv_precision = if (opts.phase4_native_kv_i8) "i8" else "f32",
                        .native_prefill_chunk = std.math.cast(u32, opts.phase4_native_prefill_chunk) orelse return error.InvalidArguments,
                        .weight_quantization = "hint8_pc",
                        .use_fused_hint8_decode = opts.phase3_fused_hint8,
                        .recgen_cadence = 4,
                        .seed = opts.seed,
                        .measurement_mode = opts.p5_measurement_mode,
                        .load_drafter = false,
                        .p5_group_q = opts.p5_group_q,
                        .p5_router_mode = @tagName(opts.p5_router_mode),
                        .p5_cache_policy = @tagName(opts.p5_cache_policy),
                        .p5_miss_policy = eff_miss,
                        .pinned_sink_blocks = opts.p5_pin_sink_blocks,
                        .max_visited_nodes = opts.p5_max_visits,
                        .max_bg_nodes = opts.p5_max_bg_nodes,
                        .query_pool_len = opts.p5_query_pool_len,
                        .phase5_oracle_mode = "none",
                        .include_assistant_eos = opts.phase5_include_assistant_eos,
                        .release_lower_enc_weights = opts.p5_release_lower_enc_weights,
                    },
                    .expected_run_id = opts.phase2_run_id,
                    .expected_ledger_path = opts.ledger_out_path orelse conversion.phase5_capability.DEFAULT_PHASE5_LEDGER_PATH,
                }, out);
            },
            .g7_capability => {
                try conversion.phase5_capability.runG7CapabilityCli(gpa, io, .{
                    .hf_dir = opts.hf_dir,
                    .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
                    .photon_rfrt_path = opts.phase2_rfrt_path,
                    .ledger_out_path = opts.ledger_out_path orelse conversion.phase5_capability.DEFAULT_PHASE5_LEDGER_PATH,
                    .run_id = opts.phase2_run_id,
                    .model_label = opts.phase3_model_label,
                    .partition = if (opts.phase3_allow_confirmation) .confirmation else .development,
                    .promotion_lock_path = opts.phase5_promotion_lock_path,
                    .eval_limit = opts.phase4_eval_limit,
                    .max_context_tokens = opts.phase2_max_context,
                    .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
                    .bg_mode = opts.phase2_one_softmax_bg,
                    .bg_log_w_bias = opts.phase3_bg_log_w_bias,
                    .bg_adaptive_top_m = opts.phase4_bg_top_m,
                    .router_mode = opts.phase3_router_mode,
                    .router_refresh_interval = opts.phase3_router_refresh,
                    .router_inv_temp = opts.phase3_router_inv_temp,
                    .router_hybrid_alpha = opts.phase3_router_hybrid_alpha,
                    .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                    .use_fused_hint8_decode = opts.phase3_fused_hint8,
                    .recall_repr_mode = opts.phase4_recall_repr,
                    .recall_halo_blocks = opts.phase4_halo_blocks,
                    .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
                    .native_kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
                    .native_prefill_chunk = opts.phase4_native_prefill_chunk,
                    .p5_prefill_mode = opts.p5_prefill_mode,
                    .p5_group_q = opts.p5_group_q,
                    .p5_swa_w = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else null),
                    .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
                    .p5_router_mode = opts.p5_router_mode,
                    .p5_cache_policy = opts.p5_cache_policy,
                    .p5_miss_policy = opts.p5_miss_policy,
                    .p5_max_visits = opts.p5_max_visits,
                    .p5_adaptive_k_min = opts.p5_adaptive_k_min,
                    .p5_adaptive_k_max = opts.p5_adaptive_k_max,
                    .p5_adaptive_mass_thresh = opts.p5_adaptive_mass_thresh,
                    .p5_query_pool_len = opts.p5_query_pool_len,
                    .p5_max_bg_nodes = opts.p5_max_bg_nodes,
                    .include_assistant_eos = opts.phase5_include_assistant_eos,
                    .measurement_mode = opts.p5_measurement_mode,
                    .build_git_sha = if (opts.p5_build_git_sha.len > 0) opts.p5_build_git_sha else null,
                    .build_flags = if (opts.p5_build_flags.len > 0) opts.p5_build_flags else null,
                    .binary_path = opts.p5_binary_path,
                    .release_lower_enc_weights = opts.p5_release_lower_enc_weights,
                    .bootstrap_replicates = if (opts.phase5_bootstrap_resamples_explicit)
                        opts.phase5_bootstrap_resamples
                    else
                        conversion.phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
                    .seed = opts.seed,
                    .load_drafter = false,
                }, out);
            },
        }
        return;
    }

    // Experimental Phase IV strictly gradient-free multi-domain compiler & strict manifest eval (`exp/wsp`)
    if (opts.phase4_mode) |p4_mode| {
        const turn_trig = try resolveP6TurnTriggerTokensFromOpts(gpa, io, opts);
        try conversion.phase4_pipeline.runPhase4Pipeline(gpa, io, .{
            .mode = p4_mode,
            .hf_dir = opts.hf_dir,
            .p4_base_dir = opts.phase4_base_dir,
            .p3_fw_dir = opts.corpus_dir,
            .p3_wt2_dir = opts.phase3_wt2_dir,
            .manifest_path = opts.phase4_manifest_path,
            .suite_name = opts.phase4_suite_name,
            .fit_tier = opts.phase4_fit_tier,
            .val_tier = opts.phase4_val_tier,
            .prune_layers_csv = opts.phase2_prune_layers_csv,
            .compile_mode = opts.phase2_compile_mode,
            .solver_backend = opts.phase4_solver_backend,
            .subspace_rank = opts.phase4_subspace_rank,
            .per_channel_lambda = !opts.phase4_uniform_lambda,
            .domain_balanced_weights = opts.phase4_domain_balanced_weights,
            .memory_budget_gib = opts.phase4_memory_budget_gib,
            .compile_recgen = opts.compile_recgen,
            .export_rfrt_path = opts.export_rfrt_path,
            .photon_rfrt_path = opts.phase2_rfrt_path,
            .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
            .ledger_out_path = opts.ledger_out_path orelse if (opts.p6_lock_path != null)
                "docs/experiments/wsp/phase6_ledger.jsonl"
            else if (opts.phase5_promotion_lock_path != null)
                conversion.phase5_capability.DEFAULT_PHASE5_LEDGER_PATH
            else
                "docs/experiments/wsp/phase4_ledger.jsonl",
            .run_id = opts.phase2_run_id,
            .model_label = opts.phase3_model_label,
            .max_context_tokens = opts.phase2_max_context,
            .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 16,
            .bg_mode = opts.phase2_one_softmax_bg,
            .bg_log_w_bias = opts.phase3_bg_log_w_bias,
            .router_mode = opts.phase3_router_mode,
            .router_refresh_interval = opts.phase3_router_refresh,
            .router_inv_temp = opts.phase3_router_inv_temp,
            .router_hybrid_alpha = opts.phase3_router_hybrid_alpha,
            .router_min_layer_frac = opts.phase3_router_min_layer_frac,
            .use_fused_hint8_decode = opts.phase3_fused_hint8,
            .recall_repr_mode = opts.phase4_recall_repr,
            .recall_halo_blocks = opts.phase4_halo_blocks,
            .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
            .bg_adaptive_top_m = opts.phase4_bg_top_m,
            .native_kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
            .native_hybrid_exact = opts.native_hybrid_exact,
            .native_prefill_chunk = opts.phase4_native_prefill_chunk,
            .needle_prompt_len = opts.phase3_prompt_len,
            .needle_trials = opts.phase3_needle_trials,
            .needle_skip_dense_e = opts.phase4_needle_skip_dense_e,
            .needle_skip_halo_sweep = opts.phase4_needle_skip_halo_sweep,
            .eval_windows_limit = opts.phase4_eval_limit,
            .per_domain_limit = opts.phase4_per_domain_limit,
            .allow_confirmation = opts.phase3_allow_confirmation,
            .expected_manifest_sha256 = opts.phase4_expected_manifest_sha,
            .promotion_lock_path = opts.phase5_promotion_lock_path orelse opts.p6_lock_path,
            .build_git_sha = opts.p5_build_git_sha,
            .build_flags = opts.p5_build_flags,
            .binary_path = opts.p5_binary_path,
            .dev_selection_criterion = opts.p5_dev_criterion,
            .source_manifest_path = opts.p5_source_manifest_path,
            .measurement_mode = opts.p5_measurement_mode,
            .load_drafter = false,
            .seed = opts.seed,
            .p5_prefill_mode = opts.p5_prefill_mode,
            .p5_group_q = opts.p5_group_q,
            .p5_swa_w_override = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else null),
            .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
            .p5_router_mode = opts.p5_router_mode,
            .p5_cache_policy = opts.p5_cache_policy,
            .p5_miss_policy = opts.p5_miss_policy,
            .p5_max_visited_nodes = opts.p5_max_visits,
            .p5_adaptive_k_min = opts.p5_adaptive_k_min,
            .p5_adaptive_k_max = opts.p5_adaptive_k_max,
            .p5_adaptive_mass_thresh = opts.p5_adaptive_mass_thresh,
            .p5_query_pool_len = opts.p5_query_pool_len,
            .p5_max_bg_nodes = opts.p5_max_bg_nodes,
            .p6_router_subblock_count = opts.p6_router_subblock_count,
            .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
            .p6_router_submodular_tau = opts.p6_router_submodular_tau,
            .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
            .p6_router_k_min = opts.p6_router_k_min,
            .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
            .p6_causal_turn_trigger_tokens = turn_trig.slice(),
            .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
            .p6_router_sticky_beta = opts.p6_router_sticky_beta,
            .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
            .p6_prefill_route_q = opts.p6_prefill_route_q,
            .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
            .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
            .p6_sticky_resident_only = opts.p6_sticky_resident_only,
            .p6_retention_policy = opts.p6_retention_policy,
            .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
            .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
            .p7_fast_prefill = opts.p7_fast_prefill,
            .p6_bg_expand_budget = opts.p6_bg_expand_budget,
            .p6_decode_router_refresh = opts.p6_decode_router_refresh,
            .release_lower_enc_weights = opts.p5_release_lower_enc_weights,
            .include_assistant_eos = opts.phase5_include_assistant_eos,
            .profile_prefill = opts.p5_profile_prefill,
            .tokenizer_json_path = opts.tokenizer_json_path,
            .chat_template_path = opts.p5_chat_template_path,
        }, out);
        return;
    }

    // Experimental Phase III strictly gradient-free analytical PHOTON pipeline (`exp/wsp`)
    if (opts.phase3_mode) |p3_mode| {
        try conversion.phase3_pipeline.runPhase3Pipeline(gpa, io, .{
            .mode = p3_mode,
            .hf_dir = opts.hf_dir,
            .corpus_dir = opts.corpus_dir,
            .wt2_dir = opts.phase3_wt2_dir,
            .photon_rfrt_path = opts.phase2_rfrt_path,
            .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
            .ledger_out_path = opts.ledger_out_path orelse "docs/experiments/wsp/phase3_ledger.jsonl",
            .manifest_out_path = opts.phase3_manifest_out,
            .run_id = opts.phase2_run_id,
            .partition = opts.phase3_partition,
            .allow_confirmation = opts.phase3_allow_confirmation,
            .prompt_len = opts.phase3_prompt_len,
            .cont_len = opts.phase3_cont_len,
            .eval_windows = opts.eval_windows_cap,
            .max_context_tokens = opts.phase2_max_context,
            .recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 4,
            .bg_mode = opts.phase2_one_softmax_bg,
            .bg_log_w_bias = opts.phase3_bg_log_w_bias,
            .router_mode = opts.phase3_router_mode,
            .router_refresh_interval = opts.phase3_router_refresh,
            .router_inv_temp = opts.phase3_router_inv_temp,
            .router_hybrid_alpha = opts.phase3_router_hybrid_alpha,
            .router_min_layer_frac = opts.phase3_router_min_layer_frac,
            .use_fused_hint8_decode = opts.phase3_fused_hint8,
            .needle_trials = opts.phase3_needle_trials,
            .needle_filler_sents = opts.phase3_needle_filler_sents,
            .needle_max_new = opts.phase3_needle_max_new,
            .bench_repeats = opts.phase3_bench_repeats,
            .run_capabilities = opts.phase3_run_capabilities,
            .seed = opts.seed,
            .model_label = opts.phase3_model_label,
        });
        return;
    }

    // Experimental Phase II strictly gradient-free analytical PHOTON pipeline (`exp/wsp`)
    if (opts.phase2_mode) |p2_mode| {
        try conversion.phase2_pipeline.runPhase2Pipeline(gpa, io, .{
            .mode = p2_mode,
            .hf_dir = opts.hf_dir,
            .corpus_dir = opts.corpus_dir,
            .phase2_rfrt_path = opts.phase2_rfrt_path,
            .native_hint8_rfrt_path = opts.native_hint8_rfrt_path,
            .export_rfrt_path = opts.export_rfrt_path,
            .ledger_out_path = opts.ledger_out_path orelse "docs/experiments/wsp/phase2_ledger.jsonl",
            .run_id = opts.phase2_run_id,
            .chunk_sizes = opts.chunk_sizes,
            .enc1_layers = opts.enc1_layers,
            .enc2_layers = opts.enc2_layers,
            .dec2_layers = opts.dec2_layers,
            .swa_window = opts.swa_window,
            .sparse_recall_k = opts.sparse_recall_k,
            .indexer_dim = opts.indexer_dim,
            .indexer_heads = opts.indexer_heads,
            .bos_sink_conv1 = opts.bos_sink_conv1,
            .lambda_rel = opts.ridge_lambda,
            .cal_tokens = opts.wsp_cal_tokens,
            .seq_len = opts.seq_len,
            .eval_windows = opts.eval_windows_cap,
            .max_context = opts.phase2_max_context,
            .seed = opts.seed,
            .use_test_split = opts.phase2_use_test_split,
            .compile_recgen = opts.compile_recgen,
            .profile_layers = opts.phase2_profile_layers,
            .prune_count = opts.phase2_prune_count,
            .prune_layers_csv = opts.phase2_prune_layers_csv,
            .prune_gdn_only = opts.phase2_prune_gdn_only,
            .compile_mode = opts.phase2_compile_mode,
            .build_photon = !opts.phase2_no_build_photon,
            .recgen_horizons_csv = opts.phase2_recgen_horizons_csv,
            .run_capabilities = !opts.phase2_no_capabilities,
            .one_softmax_bg_mode = opts.phase2_one_softmax_bg,
        }, out);
        return;
    }

    // Experimental strictly gradient-free analytical PHOTON compiler & gate benchmark (`exp/wsp`)
    if (opts.analytical_wsp) {
        try conversion.analytical_pipeline.runAnalyticalWspPipeline(gpa, io, .{
            .hf_dir = opts.hf_dir,
            .corpus_dir = opts.corpus_dir,
            .chunk_sizes = opts.chunk_sizes,
            .layer_map = opts.layer_map,
            .enc1_layers = opts.enc1_layers,
            .enc2_layers = opts.enc2_layers,
            .dec2_layers = opts.dec2_layers,
            .dec1_layers = opts.dec1_layers,
            .swa_window = opts.swa_window,
            .sparse_recall_k = opts.sparse_recall_k,
            .indexer_dim = opts.indexer_dim,
            .indexer_heads = opts.indexer_heads,
            .stride_rope = opts.stride_rope,
            .l1_chunker = opts.l1_chunker,
            .bos_sink_conv1 = opts.bos_sink_conv1,
            .lambda_rel = opts.ridge_lambda,
            .cal_tokens = opts.wsp_cal_tokens,
            .seq_len = opts.seq_len,
            .eval_windows = @min(opts.eval_windows_cap, 8),
            .seed = opts.seed,
            .run_gates = opts.run_gates,
            .compile_recgen = opts.compile_recgen,
            .export_rfrt_path = opts.export_rfrt_path,
            .ledger_out_path = opts.ledger_out_path,
            .gen_tokens = opts.gen_tokens,
            .prompt = opts.prompt,
        }, out);
        return;
    }

    // Fail-closed disk-space check before main/WSP conversion writes model checkpoints into `opts.out_dir`.
    _ = try conversion.phase6_corpus.checkAvailableDiskSpaceBytes(opts.out_dir, min_free_disk_bytes);

    // Track F Streaming WSP / Offline-Teacher / Frozen-Backbone LoRA fast path (O(1 layer) teacher UMA!)
    if (opts.wsp_init or opts.offline_teacher_cache != null or opts.lora_rank > 0) {
        try runWspPipeline(gpa, io, opts, out);
        return;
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

    var t_weights_opt: ?teacher.TeacherWeights = try teacher.TeacherWeights.loadFromDir(gpa, io, opts.hf_dir);
    defer if (t_weights_opt) |*tw| tw.deinit();
    const t_cfg = t_weights_opt.?.config;
    const t_total_params = t_weights_opt.?.totalParams();

    const spec = try conv_init.resolveTargetSpecWithLayerMap(t_cfg, opts.preset, opts.layer_map);
    var target_cfg = spec.target_cfg;
    target_cfg.local_swa_window = opts.swa_window;
    target_cfg.lightning_indexer_dim = opts.indexer_dim;
    target_cfg.lightning_indexer_heads = opts.indexer_heads;
    if (opts.sparse_recall_k > 0) {
        target_cfg.sparse_recall_top_k = opts.sparse_recall_k;
    }
    try target_cfg.validate();
    const max_seq_len_u32: u32 = @intCast(t_cfg.max_position_embeddings);

    if (opts.verify_teacher_parity) {
        if (opts.backend != .metal) return error.InvalidArguments;
        var dev_p = try metal.Device.initDefault();
        defer dev_p.deinit();
        var tk_p = try metal.TrainKernelLib.init(&dev_p);
        defer tk_p.deinit();
        var pk_p = try metal.PhotonKernelLib.init(&dev_p);
        defer pk_p.deinit();

        const p_ids = try tok.encode(gpa, opts.prompt);
        defer gpa.free(p_ids);
        const v_size = t_cfg.vocab_size;
        const n_steps: usize = 16;

        var max_diff: f32 = 0.0;
        var max_diff_tok: usize = 0;
        var max_diff_ref: f32 = 0.0;
        var max_step_diff: f32 = 0.0;
        var match_count: usize = 0;
        var gpu_gen = try gpa.alloc(u32, n_steps);
        defer gpa.free(gpu_gen);

        {
            var tr_f32 = try metal_distill.MetalTeacherRunner.initWithPrecision(
                gpa,
                &dev_p,
                &tk_p,
                &pk_p,
                null,
                &t_weights_opt.?,
                .f32,
            );
            defer tr_f32.deinit();

            const cpu_logits = try gpa.alloc(f32, p_ids.len * v_size);
            defer gpa.free(cpu_logits);
            try teacher.forwardLogits(gpa, &t_weights_opt.?, p_ids, cpu_logits, num_threads);

            const gpu_logits_view = try tr_f32.forwardBatchLogits(&.{p_ids});
            for (cpu_logits, gpu_logits_view.data, 0..) |c, g, idx| {
                const d = @abs(c - g);
                if (d > max_diff) {
                    max_diff = d;
                    max_diff_tok = idx / v_size;
                    max_diff_ref = c;
                }
            }

            const cpu_gen = try teacher.generateGreedy(gpa, &t_weights_opt.?, p_ids, n_steps, null, num_threads);
            defer gpa.free(cpu_gen);

            var cur_seq: std.ArrayList(u32) = .empty;
            defer cur_seq.deinit(gpa);
            try cur_seq.appendSlice(gpa, p_ids);
            max_step_diff = max_diff;
            for (0..n_steps) |si| {
                const lv = try tr_f32.forwardBatchLogits(&.{cur_seq.items});
                const last_row = lv.data[(cur_seq.items.len - 1) * v_size ..][0..v_size];
                var best_idx: usize = 0;
                var best_val: f32 = -std.math.inf(f32);
                for (last_row, 0..) |val, vi| {
                    if (val > best_val) {
                        best_val = val;
                        best_idx = vi;
                    }
                }
                gpu_gen[si] = @intCast(best_idx);
                try cur_seq.append(gpa, gpu_gen[si]);
            }
            const final_cpu = try gpa.alloc(f32, cur_seq.items.len * v_size);
            defer gpa.free(final_cpu);
            try teacher.forwardLogits(gpa, &t_weights_opt.?, cur_seq.items, final_cpu, num_threads);
            const final_gpu = try tr_f32.forwardBatchLogits(&.{cur_seq.items});
            for (final_cpu, final_gpu.data) |c, g| {
                const d = @abs(c - g);
                if (d > max_step_diff) max_step_diff = d;
            }

            for (cpu_gen, gpu_gen) |ct, gt| {
                if (ct == gt) match_count += 1;
            }
        }
        const gen_text = try tok.decode(gpa, gpu_gen);
        defer gpa.free(gen_text);

        try out.print("=== Real FP32 CPU-vs-Metal Teacher Parity ({s}) ===\n", .{spec.teacher_label});
        try out.print("  params={d} layers={d} no_rope_layers={} qkv_bias={} qk_norm={} head_dim={d} gqa={d}:{d} vocab={d} rope_theta={d:.0} norm_eps={e:.1}\n", .{
            t_total_params,
            t_cfg.n_layers,
            t_cfg.hasNoRopeLayers(),
            t_cfg.has_qkv_bias,
            t_cfg.has_qk_norm,
            t_cfg.head_dim,
            t_cfg.n_heads,
            t_cfg.n_kv_heads,
            t_cfg.vocab_size,
            t_cfg.rope_theta,
            t_cfg.norm_eps,
        });
        try out.print("  prompt_tokens={d} prompt_max_abs_diff={e:.3} (tok={d}, ref={d:.3}) rollout_max_abs_diff={e:.3} greedy_match={d}/{d}\n", .{
            p_ids.len,
            max_diff,
            max_diff_tok,
            max_diff_ref,
            max_step_diff,
            match_count,
            n_steps,
        });
        try out.writeAll("  greedy_16_text: \"");
        try printEscaped(out, opts.prompt);
        try printEscaped(out, gen_text);
        try out.writeAll("\"\n");
        try out.print("  metal_accounting: live_buffers={d} peak_allocated={d} B ({d:.2} GiB)\n", .{
            dev_p.accounting.live_buffer_count,
            dev_p.accounting.peak_allocated_bytes,
            @as(f64, @floatFromInt(dev_p.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        try out.flush();
        if (max_step_diff > 1e-4 or match_count != n_steps) {
            return error.ParityMismatch;
        }
        return;
    }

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
            &t_weights_opt.?,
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
    try out.print("seq_len={d} eval_seq_len={d} batch={d} layer_map={s} swa_window={d} sparse_recall_k={d} indexer={d}/{d}(w_n={d:.2},w_p={d:.2},lr={d:.1}x) needle_mix={d:.2}(ans_w={d:.1}x) chat_mix={d:.2} ridge_init={} stage0_steps={d} phase1_steps={d} stage1_steps={d} kl_mode={s}(topk={d}) rec_mode={s} rec_ema={d:.4} rec_sched_p={d:.2} unfreeze_vocab={} alpha={d:.2} ce={d:.2} kl={d:.2} tau={d:.1} seed={d}\n", .{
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
        opts.needle_answer_weight,
        opts.chat_mix_ratio,
        opts.ridge_init,
        opts.stage0_steps,
        opts.phase1_steps,
        opts.phase2_steps,
        opts.kl_mode.name(),
        opts.kl_topk,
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
        t_total_params,
        t_cfg.n_layers,
        t_cfg.d_model,
        t_cfg.d_ff,
        t_cfg.n_heads,
        t_cfg.n_kv_heads,
        t_cfg.vocab_size,
        tok.vocabSize(),
        formatSec(nowNs() -| t_load_start),
    });
    try out.flush();

    // 2. Load & Tokenize Train and Held-Out Validation Splits (or open zero-copy mmap binary shards)
    const t_corp_start = nowNs();
    var train_shard_ds: ?training.TokenShardDataset = if (opts.token_shards_path) |tsp|
        try training.TokenShardDataset.openPath(gpa, io, tsp, @intCast(t_cfg.vocab_size), false)
    else
        null;
    defer if (train_shard_ds) |*ds| ds.deinit();

    var val_shard_ds: ?training.TokenShardDataset = if (opts.val_token_shards_path) |vsp|
        try training.TokenShardDataset.openPath(gpa, io, vsp, @intCast(t_cfg.vocab_size), false)
    else
        null;
    defer if (val_shard_ds) |*ds| ds.deinit();

    const train_tokens: []u32 = if ((opts.eval_only and opts.resume_path != null) or train_shard_ds != null)
        try gpa.alloc(u32, 0)
    else
        try calibrate.loadWikiTextSplitParallel(gpa, io, opts.corpus_dir, "train_", &tok, num_threads);
    defer gpa.free(train_tokens);
    const val_tokens: []u32 = if (val_shard_ds != null)
        try gpa.alloc(u32, 0)
    else
        try calibrate.loadWikiTextSplitParallel(gpa, io, val_corpus_dir, "val_", &tok, num_threads);
    defer gpa.free(val_tokens);

    const effective_train_cap: usize = if (opts.train_windows_cap > 0)
        opts.train_windows_cap
    else if (opts.backend == .cpu)
        256
    else
        0;

    const base_train_windows: []const []const u32 = if (train_shard_ds) |*ds|
        if (opts.backend == .cpu or opts.ridge_init or opts.stage0_steps > 0)
            try ds.collectWindowSlices(gpa, opts.seq_len, opts.seq_len, if (effective_train_cap > 0) effective_train_cap else @max(opts.ridge_windows, 1024))
        else
            try gpa.alloc([]const u32, 0)
    else
        try calibrate.buildPackedWindows(gpa, train_tokens, opts.seq_len, opts.seq_len, effective_train_cap);
    defer gpa.free(base_train_windows);

    const unified_tok = model.Tokenizer{ .bpe = tok };
    var needle_train_set: ?metal_distill.NeedleTrialSet = null;
    defer if (needle_train_set) |*ns| ns.deinit();
    var long_niah_sets: [5]?metal_distill.NiahTrialSet = @splat(null);
    defer for (&long_niah_sets) |*opt_s| {
        if (opt_s.*) |*s| s.deinit();
    };
    var long_multi_set: ?metal_distill.MultiNeedleTrialSet = null;
    defer if (long_multi_set) |*ms| ms.deinit();
    var chat_train_set: ?metal_distill.ChatDistillWindowSet = null;
    defer if (chat_train_set) |*cs| cs.deinit();
    var total_needle_added: usize = 0;
    var total_multi_added: usize = 0;
    var total_chat_added: usize = 0;
    var mixed_train_windows: ?[][]const u32 = null;
    defer if (mixed_train_windows) |mw| gpa.free(mw);
    var train_needle_targets_owned: ?[]?metal_distill.NeedleSupervisionTarget = null;
    defer if (train_needle_targets_owned) |nt| gpa.free(nt);

    const train_windows: []const []const u32 = if (!opts.eval_only and (opts.needle_mix_ratio > 0.0 or opts.chat_mix_ratio > 0.0) and base_train_windows.len > 0) blk_mix: {
        const r_needle: f64 = @floatCast(opts.needle_mix_ratio);
        const r_chat: f64 = @floatCast(opts.chat_mix_ratio);
        const total_est: f64 = @as(f64, @floatFromInt(base_train_windows.len)) / (1.0 - r_needle - r_chat);
        const n_needle: usize = if (opts.needle_mix_ratio > 0.0)
            @min(@max(1, @as(usize, @intFromFloat(@round(total_est * r_needle)))), 16384)
        else
            0;
        const n_chat: usize = if (opts.chat_mix_ratio > 0.0)
            @min(@max(1, @as(usize, @intFromFloat(@round(total_est * r_chat)))), 16384)
        else
            0;
        const meta_stride_train = try target_cfg.cumStride(target_cfg.num_levels);

        if (n_needle > 0) {
            if (opts.seq_len >= 1024) {
                // Long-context Tier 2B mix: ~70% multi-depth single-needle (10/30/50/70/90%) + ~30% 2-fact Multi-Needle
                const n_multi = (n_needle * 3) / 10;
                const n_single = n_needle - n_multi;
                const depths = [_]usize{ 10, 30, 50, 70, 90 };
                const base_per_depth = n_single / depths.len;
                const rem_depth = n_single % depths.len;
                const swa_w = target_cfg.local_swa_window;

                for (depths, 0..) |d_pct, di| {
                    const cnt = base_per_depth + @as(usize, if (di < rem_depth) 1 else 0);
                    if (cnt == 0) continue;
                    long_niah_sets[di] = try metal_distill.buildNiahDepthTrials(
                        gpa,
                        &unified_tok,
                        train_tokens,
                        opts.seq_len,
                        d_pct,
                        cnt,
                        swa_w,
                        meta_stride_train,
                        (0x74726169_6E200001 ^ opts.seed) + @as(u64, @intCast(d_pct)) * 97,
                        false,
                    );
                    total_needle_added += cnt;
                }
                if (n_multi > 0) {
                    long_multi_set = try metal_distill.buildMultiNeedleTrials(
                        gpa,
                        &unified_tok,
                        train_tokens,
                        opts.seq_len,
                        n_multi,
                        swa_w,
                        meta_stride_train,
                        0x74726169_6E300001 ^ opts.seed,
                        false,
                    );
                    total_needle_added += n_multi;
                    total_multi_added = n_multi;
                }
            } else {
                needle_train_set = try metal_distill.buildNeedleTrials(
                    gpa,
                    &unified_tok,
                    train_tokens,
                    n_needle,
                    opts.seq_len,
                    0x74726169_6E000001 ^ opts.seed,
                    false,
                );
                total_needle_added = needle_train_set.?.trials.len;
            }
        }

        if (n_chat > 0) {
            chat_train_set = try metal_distill.buildChatToolWindows(
                gpa,
                &unified_tok,
                n_chat,
                opts.seq_len,
                0x63686174_746F6F6C ^ opts.seed,
            );
            total_chat_added = chat_train_set.?.windows.len;
        }

        const total_combined = base_train_windows.len + total_needle_added + total_chat_added;
        const combined = try gpa.alloc([]const u32, total_combined);
        @memcpy(combined[0..base_train_windows.len], base_train_windows);
        const targets: ?[]?metal_distill.NeedleSupervisionTarget = if (total_needle_added > 0) blk_t: {
            const t = try gpa.alloc(?metal_distill.NeedleSupervisionTarget, total_combined);
            @memset(t, null);
            break :blk_t t;
        } else null;

        var cursor: usize = base_train_windows.len;
        if (total_needle_added > 0) {
            if (opts.seq_len >= 1024) {
                for (long_niah_sets) |opt_s| {
                    if (opt_s) |ns| {
                        for (ns.trials) |tr| {
                            combined[cursor] = tr.tokens;
                            targets.?[cursor] = .{
                                .answer_meta_start = (tr.answer_start - 1) / meta_stride_train,
                                .answer_meta_end = (tr.answer_start + tr.answer_len - 1) / meta_stride_train,
                                .needle_block_start = tr.needle_code_start / meta_stride_train,
                                .needle_block_end = (tr.needle_code_start + tr.needle_code_len - 1) / meta_stride_train,
                                .answer_tok_start = tr.answer_start,
                                .answer_tok_end = tr.answer_start + tr.answer_len,
                            };
                            cursor += 1;
                        }
                    }
                }
                if (long_multi_set) |ms| {
                    for (ms.trials) |tr| {
                        combined[cursor] = tr.tokens;
                        targets.?[cursor] = .{
                            .answer_meta_start = (tr.answer1_start - 1) / meta_stride_train,
                            .answer_meta_end = (tr.answer1_start + tr.answer1_len - 1) / meta_stride_train,
                            .needle_block_start = tr.needle1_code_start / meta_stride_train,
                            .needle_block_end = (tr.needle1_code_start + tr.needle1_code_len - 1) / meta_stride_train,
                            .answer_tok_start = tr.answer1_start,
                            .answer_tok_end = tr.answer1_start + tr.answer1_len,
                            .has_second_span = true,
                            .second_span = .{
                                .answer_meta_start = (tr.answer2_start - 1) / meta_stride_train,
                                .answer_meta_end = (tr.answer2_start + tr.answer2_len - 1) / meta_stride_train,
                                .needle_block_start = tr.needle2_code_start / meta_stride_train,
                                .needle_block_end = (tr.needle2_code_start + tr.needle2_code_len - 1) / meta_stride_train,
                                .answer_tok_start = tr.answer2_start,
                                .answer_tok_end = tr.answer2_start + tr.answer2_len,
                            },
                        };
                        cursor += 1;
                    }
                }
            } else if (needle_train_set) |ns| {
                for (ns.trials) |tr| {
                    combined[cursor] = tr.tokens;
                    targets.?[cursor] = .{
                        .answer_meta_start = (tr.answer_start - 1) / meta_stride_train,
                        .answer_meta_end = (tr.answer_start + tr.answer_len - 1) / meta_stride_train,
                        .needle_block_start = tr.needle_code_start / meta_stride_train,
                        .needle_block_end = (tr.needle_code_start + tr.needle_code_len - 1) / meta_stride_train,
                        .answer_tok_start = tr.answer_start,
                        .answer_tok_end = tr.answer_start + tr.answer_len,
                    };
                    cursor += 1;
                }
            }
        }
        if (chat_train_set) |cs| {
            for (cs.windows) |cw| {
                combined[cursor] = cw;
                cursor += 1;
            }
        }
        mixed_train_windows = combined;
        train_needle_targets_owned = targets;
        break :blk_mix combined;
    } else base_train_windows;
    const val_windows: []const []const u32 = if (val_shard_ds) |*ds|
        try ds.collectWindowSlices(gpa, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap)
    else
        try calibrate.buildPackedWindows(gpa, val_tokens, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap);
    defer gpa.free(val_windows);

    if (total_needle_added > 0) {
        try out.print("  [Needle Mix] Added {d} synthetic long-range verbatim copy windows ({d} multi-needle, {d:.1}% of {d} total train windows; ans_w={d:.1}x; disjoint train tags)\n", .{
            total_needle_added,
            total_multi_added,
            100.0 * @as(f64, @floatFromInt(total_needle_added)) / @as(f64, @floatFromInt(train_windows.len)),
            train_windows.len,
            opts.needle_answer_weight,
        });
    }
    if (total_chat_added > 0) {
        try out.print("  [ChatML+Tool Mix] Added {d} multi-turn ChatML/XML tool-calling windows ({d:.1}% of {d} total train windows; disjoint train tools)\n", .{
            total_chat_added,
            100.0 * @as(f64, @floatFromInt(total_chat_added)) / @as(f64, @floatFromInt(train_windows.len)),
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
        try teacher.evalTeacherTokenNll(gpa, &t_weights_opt.?, val_windows, num_threads);

    const prompt_ids = try tok.encode(gpa, opts.prompt);
    defer gpa.free(prompt_ids);
    const arm0_gen_ids: []u32 = if (opts.gen_tokens > 0)
        try teacher.generateGreedy(gpa, &t_weights_opt.?, prompt_ids, opts.gen_tokens, tok.eosId(), num_threads)
    else
        try gpa.alloc(u32, 0);
    defer gpa.free(arm0_gen_ids);
    const arm0_gen_text = try tok.decode(gpa, arm0_gen_ids);
    defer gpa.free(arm0_gen_text);

    const prompt2 = "In the early twentieth century,";
    const prompt2_ids = try tok.encode(gpa, prompt2);
    defer gpa.free(prompt2_ids);
    const arm0_p2_ids: []u32 = if (opts.gen_tokens > 0)
        try teacher.generateGreedy(gpa, &t_weights_opt.?, prompt2_ids, opts.gen_tokens, tok.eosId(), num_threads)
    else
        try gpa.alloc(u32, 0);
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
        if (!opts.indexer_explicit) {
            target_cfg.lightning_indexer_dim = loaded.weights.config.lightning_indexer_dim;
            target_cfg.lightning_indexer_heads = loaded.weights.config.lightning_indexer_heads;
        }
        if (opts.sparse_recall_k_explicit and opts.sparse_recall_k > 0) {
            target_cfg.sparse_recall_top_k = opts.sparse_recall_k;
        } else {
            target_cfg.sparse_recall_top_k = loaded.weights.config.sparse_recall_top_k;
        }
        try target_cfg.validate();
        if (!configsCompatible(loaded.weights.config, target_cfg)) {
            return error.IncompatibleHierarchyConfig;
        }
        arm_a_w = loaded.weights;
        if (arm_a_w.config.sparse_recall_top_k != target_cfg.sparse_recall_top_k) {
            const old_k = arm_a_w.config.sparse_recall_top_k;
            arm_a_w.config.sparse_recall_top_k = target_cfg.sparse_recall_top_k;
            try out.print("[4/5] Updated resumed checkpoint sparse_recall_top_k {d} -> {d} (+0 weight params)\n", .{
                old_k,
                target_cfg.sparse_recall_top_k,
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
            try teacher.computeEmpiricalLayerMean(gpa, &t_weights_opt.?, mean_wins, spec.top_enc_teacher_layer, num_threads);
        defer gpa.free(start_latent_mean);

        arm_a_w = try conv_init.initPhotonFromTeacher(gpa, &t_weights_opt.?, target_cfg, .{
            .seed = opts.seed,
            .use_svd_enc_embed = true,
            .start_latent_mean = start_latent_mean,
            .num_threads = num_threads,
            .layer_map_mode = opts.layer_map,
        });
    }
    defer arm_a_w.deinit();

    // Reclaim host CPU FP32 teacher weights (12.3 GB on SmolLM3-3B) once uploaded to MetalTeacherRunner
    // and copied into student weights, unless needed by CPU backend or --bench-speedup.
    if (opts.backend == .metal and !opts.bench_speedup) {
        if (t_weights_opt) |*tw| {
            tw.deinit();
            t_weights_opt = null;
        }
    }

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
    };

    // Optional GPU-vs-CPU 1-step speedup benchmark (CPU vs Metal FP32 vs Metal BF16-NAX)
    if (opts.bench_speedup and opts.backend == .metal) {
        const b_count = @min(opts.batch_size, train_windows.len);
        try runGpuVsCpuSpeedupBench(
            gpa,
            &metal_dev.?,
            &train_kernels.?,
            &photon_kernels.?,
            &t_weights_opt.?,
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
        if (t_weights_opt) |*tw| {
            tw.deinit();
            t_weights_opt = null;
        }
    }

    // Precompute teacher top-K cache ONLY on CPU backend (Metal uses exact full-vocab online GPU teacher!)
    var cpu_distill_cache: ?calibrate.TeacherDistillCache = null;
    defer if (cpu_distill_cache) |*dc| dc.deinit();
    if (opts.backend == .cpu and opts.lambda_kl > 0.0) {
        const t_dc = nowNs();
        try out.print("\n[Precompute CPU] Caching teacher top-{d} targets for {d} train windows...\n", .{
            opts.kl_topk,
            train_windows.len,
        });
        try out.flush();
        cpu_distill_cache = try calibrate.precomputeTeacherDistillCache(
            gpa,
            &t_weights_opt.?,
            train_windows,
            opts.distill_temp,
            opts.kl_topk,
            num_threads,
        );
        try out.print("  Done in {d:.2}s.\n\n", .{formatSec(nowNs() -| t_dc)});
        try out.flush();
    }

    // 5.0 Optional Stage-0 Direct Teacher Hidden-State Alignment (NO lm_head / NO 49K softmax!)
    // Train `arm_a_w` in-place to avoid holding 3-4 redundant 7.5 GB host copies on 1.7B+ models.
    var stage0_tokens: u64 = 0;
    if (opts.stage0_steps > 0 and opts.backend == .metal) {
        const s0_mask = if (opts.freeze_backbone)
            phase1_mask
        else
            calibrate.TrainableMask.phase2FullBackbone(&target_cfg, false);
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
            s0_mask.countTrainableParams(&arm_a_w),
            arm_a_w.totalParams(),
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
            &arm_a_w,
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
            try eval_eng.uploadWeights(&arm_a_w);
            break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
        };
        const s0_tps = if (s0_sum.elapsed_ns > 0)
            @as(f64, @floatFromInt(s0_sum.tokens_processed)) / formatSec(s0_sum.elapsed_ns)
        else
            0.0;
        try out.print("  Stage 0 Done: tokens={d} mse={d:.4}->{d:.4} cos_d={d:.4}->{d:.4} | FP32 VAL_NLL={d:.4} VAL_PPL={d:.3} VAL_LREC={d:.4} ({d:.2}s, {d:.0} tok/s, peak_metal={d} B)\n", .{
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
            metal_dev.?.accounting.peak_allocated_bytes,
        });
        try out.flush();
    }

    // 5a. Phase 1: Frozen-Backbone Adapter Warmup
    var phase1_ref_opt: ?photon.PhotonWeights = if (opts.phase1_steps > 0) try arm_a_w.clone(gpa) else null;
    defer if (phase1_ref_opt) |*r| r.deinit();

    const p1_log_every = if (opts.log_every > 0) opts.log_every else @max(opts.phase1_steps / 8, 1);
    const p1_eval_every = if (opts.eval_every > 0) opts.eval_every else @max(opts.phase1_steps / 2, 1);

    try out.print("\n[5a/5] Phase 1 (Frozen-Backbone Adapter Warmup: trainable={d} / {d}, steps={d}, batch={d}, seq_len={d}, lr={d:.5})...\n", .{
        phase1_mask.countTrainableParams(&arm_a_w),
        arm_a_w.totalParams(),
        opts.phase1_steps,
        opts.batch_size,
        opts.seq_len,
        opts.adapter_lr,
    });
    try out.flush();

    const phase1_summary = if (opts.phase1_steps == 0) calibrate.CalibrateSummary{
        .steps_run = 0,
        .trainable_params = phase1_mask.countTrainableParams(&arm_a_w),
        .total_params = arm_a_w.totalParams(),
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
        &arm_a_w,
        phase1_mask,
        train_windows,
        if (opts.lambda_kl > 0.0) &teacher_runner.? else null,
        null,
        val_windows,
        .{
            .steps = opts.phase1_steps,
            .batch_size = opts.batch_size,
            .grad_accum_steps = opts.grad_accum_steps,
            .seed = opts.seed + 100,
            .adapter_lr = opts.adapter_lr,
            .min_lr = opts.adapter_lr * 0.1,
            .backbone_lr_scale = 0.0,
            .vocab_lr_scale = 0.0,
            .indexer_lr_scale = opts.indexer_lr_scale,
            .indexer_loss_weight = opts.indexer_loss_weight,
            .indexer_prose_loss_weight = opts.indexer_prose_loss_weight,
            .needle_targets = train_needle_targets_owned,
            .needle_answer_weight = opts.needle_answer_weight,
            .weight_decay = 0.01,
            .grad_clip_norm = 1.0,
            .warmup_steps = @max(opts.phase1_steps / 10, 1),
            .lr_total_steps = if (opts.phase2_steps == 0) opts.lr_total_steps else 0,
            .distill = distill_loss_cfg,
            .log_every = p1_log_every,
            .eval_every = p1_eval_every,
            .eval_batch_size = 8,
            .precision = effective_precision,
            .kl_mode = opts.kl_mode,
            .kl_topk = opts.kl_topk,
            .train_dataset = if (train_shard_ds) |*ds| ds else null,
            .dataset_seq_len = opts.seq_len,
            .save_every = if (opts.phase2_steps == 0) opts.save_every else 0,
            .checkpoint_path = if (opts.phase2_steps == 0) opts.checkpoint_path else null,
            .save_best_path = if (opts.phase2_steps == 0) opts.save_best_path else null,
            .resume_state_path = if (opts.phase2_steps == 0) opts.resume_state_path else null,
            .io = io,
            .provenance_seed = opts.seed + 101,
            .checkpoint_max_seq_len = max_seq_len_u32,
            .grad_checkpoint = opts.grad_checkpoint,
            .detach_recall_kv = opts.detach_recall_kv,
        },
        out,
    ) else try calibrate.calibratePhoton(
        gpa,
        &arm_a_w,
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

    const frozen_delta: f32 = if (phase1_ref_opt) |*ref| try maxFrozenDelta(ref, &arm_a_w) else 0.0;
    if (phase1_ref_opt) |*ref| {
        ref.deinit();
        phase1_ref_opt = null;
    }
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

    // 5b. Phase 2: Unfrozen Continued Pretraining + Online Teacher Distillation (in-place on `arm_a_w`)
    const final_w = &arm_a_w;

    var phase2_summary: ?calibrate.CalibrateSummary = null;
    if (opts.phase2_steps > 0) {
        const p2_log_every = if (opts.log_every > 0) opts.log_every else @max(opts.phase2_steps / 16, 1);
        const p2_eval_every = if (opts.eval_every > 0) opts.eval_every else @max(opts.phase2_steps / 6, 1);

        try out.print("\n[5b/5] Stage 1 / Phase 2 (Unfrozen Distillation [{s}, kl={s}]: trainable={d} / {d}, steps={d}, batch={d}, seq_len={d}, adapter_lr={d:.5}, backbone_lr={d:.5}, vocab_lr={d:.5})...\n", .{
            effective_precision.name(),
            opts.kl_mode.name(),
            phase2_mask.countTrainableParams(final_w),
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
            final_w,
            phase2_mask,
            train_windows,
            if (opts.lambda_kl > 0.0) &teacher_runner.? else null,
            null,
            val_windows,
            .{
                .steps = opts.phase2_steps,
                .batch_size = opts.batch_size,
                .grad_accum_steps = opts.grad_accum_steps,
                .seed = opts.seed + 200,
                .adapter_lr = opts.phase2_lr,
                .min_lr = opts.phase2_lr * 0.05,
                .backbone_lr_scale = opts.backbone_lr_scale,
                .vocab_lr_scale = opts.vocab_lr_scale,
                .indexer_lr_scale = opts.indexer_lr_scale,
                .indexer_loss_weight = if (target_cfg.lightning_indexer_dim > 0) opts.indexer_loss_weight else 0.0,
                .indexer_prose_loss_weight = if (target_cfg.lightning_indexer_dim > 0) opts.indexer_prose_loss_weight else 0.0,
                .needle_targets = train_needle_targets_owned,
                .needle_answer_weight = opts.needle_answer_weight,
                .weight_decay = 0.01,
                .grad_clip_norm = 1.0,
                .warmup_steps = @max(opts.phase2_steps / 15, 1),
                .lr_total_steps = opts.lr_total_steps,
                .distill = distill_loss_cfg,
                .log_every = p2_log_every,
                .eval_every = p2_eval_every,
                .eval_batch_size = 8,
                .precision = effective_precision,
                .kl_mode = opts.kl_mode,
                .kl_topk = opts.kl_topk,
                .rec_scheduled_p = opts.rec_scheduled_p,
                .train_dataset = if (train_shard_ds) |*ds| ds else null,
                .dataset_seq_len = opts.seq_len,
                .save_every = opts.save_every,
                .checkpoint_path = opts.checkpoint_path,
                .save_best_path = opts.save_best_path,
                .resume_state_path = opts.resume_state_path,
                .io = io,
                .provenance_seed = opts.seed + 201,
                .checkpoint_max_seq_len = max_seq_len_u32,
                .grad_checkpoint = opts.grad_checkpoint,
                .detach_recall_kv = opts.detach_recall_kv,
            },
            out,
        ) else try calibrate.calibratePhoton(
            gpa,
            final_w,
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

    // Export final validated RFRT checkpoint (`is_synthetic_fixture = false`)
    var fname_buf: [160]u8 = undefined;
    const out_fname = opts.out_name orelse (std.fmt.bufPrint(&fname_buf, "{s}-gpu-distilled.rfrt", .{spec.file_prefix}) catch unreachable);
    const hint8_fmt: generation.weights_io.Hint8Format = if (opts.export_hint8_pc) .pc else .b256;
    const final_export_opt: ?conv_init.ExportSummary = if (!opts.no_export)
        try conv_init.exportConvertedCheckpointFileWithFormat(
            gpa,
            io,
            final_w,
            opts.out_dir,
            out_fname,
            opts.seed + 201,
            max_seq_len_u32,
            opts.export_hint8,
            hint8_fmt,
        )
    else
        null;

    // Rollout drift & verbatim BPE completions on final distilled model (Metal GPU when available!)
    const supports_recgen = !(target_cfg.num_levels == 1 and target_cfg.d_0_enc != target_cfg.d0Dec());
    const final_drift = if (opts.backend == .metal)
        try metal_distill.measureRolloutDriftMetal(
            gpa,
            &metal_dev.?,
            &photon_kernels.?,
            final_w,
            prompt_ids,
            .hier_gen,
            if (supports_recgen) .rec_gen else .hier_gen_meta,
            opts.drift_tokens,
            .{ .mode = .greedy },
        )
    else if (supports_recgen)
        try calibrate.evalBpeRolloutDrift(gpa, final_w, &tok, opts.prompt, .hier_gen, .rec_gen, opts.drift_tokens)
    else
        try calibrate.evalBpeRolloutDrift(gpa, final_w, &tok, opts.prompt, .hier_gen, .hier_gen_meta, opts.drift_tokens);
    const final_meta_drift: ?generation.DriftMetrics = if (supports_recgen) (if (opts.backend == .metal)
        try metal_distill.measureRolloutDriftMetal(
            gpa,
            &metal_dev.?,
            &photon_kernels.?,
            final_w,
            prompt_ids,
            .hier_gen_meta,
            .rec_gen,
            opts.drift_tokens,
            .{ .mode = .greedy },
        )
    else
        try calibrate.evalBpeRolloutDrift(gpa, final_w, &tok, opts.prompt, .hier_gen_meta, .rec_gen, opts.drift_tokens)) else null;

    const final_hier_p1: ?[]u8 = if (opts.gen_tokens > 0)
        try calibrate.generatePhotonBpeText(gpa, final_w, &tok, .hier_gen, opts.prompt, opts.gen_tokens)
    else
        null;
    defer if (final_hier_p1) |s| gpa.free(s);
    const final_rec_p1: ?[]u8 = if (opts.gen_tokens > 0 and supports_recgen)
        try calibrate.generatePhotonBpeText(gpa, final_w, &tok, .rec_gen, opts.prompt, opts.gen_tokens)
    else
        null;
    defer if (final_rec_p1) |s| gpa.free(s);
    const final_hier_p2: ?[]u8 = if (opts.gen_tokens > 0)
        try calibrate.generatePhotonBpeText(gpa, final_w, &tok, .hier_gen, prompt2, opts.gen_tokens)
    else
        null;
    defer if (final_hier_p2) |s| gpa.free(s);
    const final_rec_p2: ?[]u8 = if (opts.gen_tokens > 0 and supports_recgen)
        try calibrate.generatePhotonBpeText(gpa, final_w, &tok, .rec_gen, prompt2, opts.gen_tokens)
    else
        null;
    defer if (final_rec_p2) |s| gpa.free(s);

    // Always evaluate final checkpoint in exact FP32 for apples-to-apples WikiText-2 PPL reporting!
    const final_eval = if (opts.backend == .metal) blk: {
        var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(gpa, &metal_dev.?, &train_kernels.?, &photon_kernels.?, null, target_cfg, .f32);
        defer eval_eng.deinit();
        try eval_eng.uploadWeights(final_w);
        break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 8);
    } else if (phase2_summary) |p2| p2.val_eval else phase1_summary.val_eval;
    const total_toks = stage0_tokens + phase1_summary.tokens_processed + (if (phase2_summary) |p2| p2.tokens_processed else 0);

    if (final_export_opt) |final_export| {
        try out.print("\n=== Exported Final Checkpoint ===\n", .{});
        try out.print("file={s}/{s}\nbytes={d} params={d} is_synthetic_fixture={} sha256={s}\n", .{
            opts.out_dir,
            out_fname,
            final_export.byte_size,
            final_export.total_params,
            final_export.is_synthetic_fixture,
            final_export.formatHex(),
        });
    } else {
        try out.print("\n=== Smoke Run Complete (--no-export) ===\n", .{});
    }
    try out.print("total_distill_tokens={d} (stage0={d}, stage1={d}) final_val_nll={d:.4} final_val_ppl={d:.3} final_val_lrec={d:.4}\n", .{
        total_toks,
        stage0_tokens,
        phase1_summary.tokens_processed + (if (phase2_summary) |p2| p2.tokens_processed else 0),
        final_eval.token_nll,
        final_eval.perplexity,
        final_eval.rec_loss,
    });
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
    if (final_hier_p1) |hp1| {
        try out.writeAll("\"\n  Student HierGen[p1]: \"");
        try printEscaped(out, opts.prompt);
        try printEscaped(out, hp1);
    }
    if (final_rec_p1) |rp1| {
        try out.writeAll("\"\n  Student RecGen [p1]: \"");
        try printEscaped(out, opts.prompt);
        try printEscaped(out, rp1);
    }
    try out.writeAll("\"\n  Teacher [p2]       : \"");
    try printEscaped(out, prompt2);
    try printEscaped(out, arm0_p2_text);
    if (final_hier_p2) |hp2| {
        try out.writeAll("\"\n  Student HierGen[p2]: \"");
        try printEscaped(out, prompt2);
        try printEscaped(out, hp2);
    }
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
            final_w,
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
            final_w,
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
    const long_k0 = try eval_eng.evalWindowsMetalWithRecall(long_windows, cos_cfg, 4, false, 0);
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
    try out.print("  val_nll_{d} (recall K=0)    : {d:.4}  val_ppl_{d}_k0      = {d:.3}\n", .{
        long_T,
        long_k0.token_nll,
        long_T,
        long_k0.perplexity,
    });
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

        const long_prompt_len: usize = @min(@as(usize, 160), val_tokens.len);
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

    const frozen_mask = calibrate.TrainableMask{};
    const eval_prec: metal_distill.TrainPrecision = if (weights.totalParams() > 2_000_000_000 and train_kernels.hasBf16Nax()) .bf16_nax else .f32;
    var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        null,
        weights.config,
        eval_prec,
        &frozen_mask,
    );
    defer eval_eng.deinit();
    try eval_eng.uploadWeights(weights);

    const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else weights.config.sparse_recall_top_k;
    const m = try metal_distill.evalNeedleTrialsMetal(&eval_eng, trial_set.trials, 4, eff_k);
    const router_mode: []const u8 = if (eff_k > 0) "lightning" else "none";

    try out.print("\n=== Exact Verbatim Needle-in-a-Haystack / Copy Probe (T={d}, W={d}, sparse_k={d}, router={s}, {s}) ===\n", .{
        seq_len,
        weights.config.local_swa_window,
        eff_k,
        router_mode,
        eval_prec.name(),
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

/// Dedicated Streaming WSP Stage A + Offline-Teacher Top-K Cache + Frozen-Backbone LoRA Stage B
/// pipeline. Never loads a full multi-GiB dense teacher into RAM simultaneously!
fn runWspPipeline(
    gpa: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const t_pipeline_start = nowNs();
    const num_threads = if (opts.threads > 0) opts.threads else teacher.defaultThreadCount(16);
    const val_corpus_dir = opts.val_corpus_dir orelse opts.corpus_dir;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    const effective_precision = metal_distill.TrainPrecision.resolve(opts.train_precision, &train_kernels);

    // 1. Open tokenizer & read ONLY `config.json` (< 2 KB)
    const cfg_and_tok = blk: {
        var hf_dir = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
        defer hf_dir.close(io);
        const cfg_bytes = try hf_dir.readFileAlloc(io, "config.json", gpa, .unlimited);
        defer gpa.free(cfg_bytes);
        const parsed_cfg = try teacher.TeacherConfig.parseConfigJson(gpa, cfg_bytes);
        const loaded_tok = try model.BpeTokenizer.openFile(gpa, hf_dir, io, "tokenizer.json");
        break :blk .{ .t_cfg = parsed_cfg, .tok = loaded_tok };
    };
    const t_cfg = cfg_and_tok.t_cfg;
    var tok = cfg_and_tok.tok;
    defer tok.deinit();
    const unified_tok = model.Tokenizer{ .bpe = tok };
    const bos_id: u32 = opts.bos_token_id orelse
        (if (t_cfg.bos_token_id != 0) t_cfg.bos_token_id else null) orelse
        tok.bosId() orelse
        (if (t_cfg.eos_token_id != 0) t_cfg.eos_token_id else null) orelse
        tok.eosId() orelse
        0;
    const max_seq_len_u32: u32 = @intCast(t_cfg.max_position_embeddings);

    try out.print("=== Refract WSP Compiler Pipeline (Metal {s}, {s}) ===\n", .{
        effective_precision.name(),
        device.info.name(),
    });
    try out.print("hf_dir={s} | layer_map={s} | stride_rope={} | l1_chunker={s} | bos_sink={} (bos_id={d}) | lora_r={d}\n", .{
        opts.hf_dir,
        opts.layer_map.name(),
        opts.stride_rope,
        @tagName(opts.l1_chunker),
        opts.bos_sink_conv1,
        bos_id,
        opts.lora_rank,
    });
    try out.flush();

    // 2. Load & tokenize train and held-out validation splits (or open zero-copy mmap binary shards)
    var wsp_train_ds: ?training.TokenShardDataset = if (opts.token_shards_path) |tsp| blk_tds: {
        var ds = try training.TokenShardDataset.openPath(gpa, io, tsp, null, false);
        if (ds.vocab_size > t_cfg.vocab_size) {
            ds.deinit();
            return error.VocabMismatch;
        }
        break :blk_tds ds;
    } else null;
    defer if (wsp_train_ds) |*ds| ds.deinit();

    var wsp_val_ds: ?training.TokenShardDataset = if (opts.val_token_shards_path) |vsp| blk_vds: {
        var ds = try training.TokenShardDataset.openPath(gpa, io, vsp, null, false);
        if (ds.vocab_size > t_cfg.vocab_size) {
            ds.deinit();
            return error.VocabMismatch;
        }
        break :blk_vds ds;
    } else null;
    defer if (wsp_val_ds) |*ds| ds.deinit();

    const train_tokens: []u32 = if ((opts.eval_only and opts.resume_path != null) or wsp_train_ds != null)
        try gpa.alloc(u32, 0)
    else
        try calibrate.loadWikiTextSplitParallel(gpa, io, opts.corpus_dir, "train_", &tok, num_threads);
    defer gpa.free(train_tokens);
    const val_tokens: []u32 = if (wsp_val_ds != null)
        try gpa.alloc(u32, 0)
    else
        try calibrate.loadWikiTextSplitParallel(gpa, io, val_corpus_dir, "val_", &tok, num_threads);
    defer gpa.free(val_tokens);

    const train_windows: []const []const u32 = if (wsp_train_ds) |*ds| blk_wsp_tw: {
        const cal_need: usize = @max((opts.wsp_cal_tokens + opts.seq_len - 1) / opts.seq_len, opts.offline_cache_windows);
        if (opts.resume_path == null or opts.offline_teacher_cache != null) {
            break :blk_wsp_tw try ds.collectWindowSlices(gpa, opts.seq_len, opts.seq_len, @max(cal_need, 64));
        }
        break :blk_wsp_tw try gpa.alloc([]const u32, 0);
    } else try calibrate.buildPackedWindows(gpa, train_tokens, opts.seq_len, opts.seq_len, opts.train_windows_cap);
    defer gpa.free(train_windows);
    const val_windows: []const []const u32 = if (wsp_val_ds) |*ds|
        try ds.collectWindowSlices(gpa, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap)
    else
        try calibrate.buildPackedWindows(gpa, val_tokens, opts.eval_seq_len, opts.eval_seq_len, opts.eval_windows_cap);
    defer gpa.free(val_windows);

    const train_tok_report: u64 = if (wsp_train_ds) |*ds| ds.total_tokens else @intCast(train_tokens.len);
    const train_win_report: u64 = if (wsp_train_ds) |*ds| ds.totalWindows(opts.seq_len, opts.seq_len) else @intCast(train_windows.len);
    const val_tok_report: u64 = if (wsp_val_ds) |*ds| ds.total_tokens else @intCast(val_tokens.len);
    try out.print("[1/4] Corpus ready: train={d} tok ({d} win x {d}) | val={d} tok ({d} win x {d})\n", .{
        train_tok_report,
        train_win_report,
        opts.seq_len,
        val_tok_report,
        val_windows.len,
        opts.eval_seq_len,
    });
    try out.flush();

    // 3. Stage A: Streaming 1-Layer-at-a-Time WSP Init OR --resume
    //    For heterogeneous Qwen3.8 teachers or >10B models (or explicit `--streaming-27b`),
    //    run the adapters-only streaming Stage A path (< 4 GiB GPU UMA, ~2 GiB host adapters
    //    instead of 110 GiB host FP32 `PhotonWeights`)!
    const wsp_overrides = conv_init.AsymmetricOverrides{
        .enc1_layers = opts.enc1_layers,
        .enc2_layers = opts.enc2_layers,
        .dec2_layers = opts.dec2_layers,
        .dec1_layers = opts.dec1_layers,
        .level1_chunker_type = opts.l1_chunker,
        .use_stride_rope = opts.stride_rope,
    };
    const preview_spec = try conv_init.resolveTargetSpecEx(t_cfg, opts.preset, opts.layer_map, wsp_overrides);
    const est_total_params = (try photon.param_count.compute(&preview_spec.target_cfg)).total;
    const use_streaming_adapters_only = opts.streaming_27b or t_cfg.is_qwen38_hybrid or (est_total_params > 10_000_000_000);

    if (use_streaming_adapters_only and opts.resume_path == null) {
        var gdn_kernels_opt: ?metal.GdnKernelLib = if (t_cfg.is_qwen38_hybrid or t_cfg.hasGdnLayers())
            try metal.GdnKernelLib.init(&device)
        else
            null;
        defer if (gdn_kernels_opt) |*g| g.deinit();

        const cal_source = if (train_windows.len > 0) train_windows else val_windows;
        var adapter_rep = try wsp.runStreamingWspAdaptersOnly(
            gpa,
            io,
            &device,
            &train_kernels,
            &photon_kernels,
            if (gdn_kernels_opt) |*g| g else null,
            opts.hf_dir,
            cal_source,
            .{
                .preset = opts.preset,
                .layer_map_mode = opts.layer_map,
                .overrides = wsp_overrides,
                .swa_window = opts.swa_window,
                .sparse_recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else photon.DEFAULT_SPARSE_RECALL_TOP_K,
                .indexer_dim = opts.indexer_dim,
                .indexer_heads = opts.indexer_heads,
                .lambda_rel = opts.ridge_lambda,
                .bos_sink_conv1 = opts.bos_sink_conv1,
                .bos_token_id = bos_id,
                .seed = opts.seed,
                .num_threads = num_threads,
                .precision = effective_precision,
                .max_cal_tokens = opts.wsp_cal_tokens,
            },
            out,
        );
        defer adapter_rep.deinit();

        const target_params = (try photon.param_count.compute(&adapter_rep.target_cfg)).total;
        const enc2_l: usize = if (adapter_rep.target_cfg.num_levels >= 2) adapter_rep.target_cfg.encLayersAt(1) else 0;
        const dec2_l: usize = if (adapter_rep.target_cfg.num_levels >= 2) adapter_rep.target_cfg.decLayersAt(1) else 0;
        try out.print(
            "[2/4] Streaming Stage A Adapters-Only Ready: target={s} params={d} enc=[{d},{d}] dec=[{d},{d}] dropped={d} prefix={s} fold_p1={} | stageA_peak_gpu={d:.2} GiB\n",
            .{
                preview_spec.target_label,
                target_params,
                adapter_rep.target_cfg.encLayersAt(0),
                enc2_l,
                adapter_rep.target_cfg.decLayersAt(0),
                dec2_l,
                adapter_rep.mapping.droppedLayers(t_cfg.n_layers),
                adapter_rep.layer_prefix,
                adapter_rep.fold_plus_one_norms,
                @as(f64, @floatFromInt(adapter_rep.peak_gpu_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        // Build StreamingAdapterWeights slices borrowing from `adapter_rep` before freeing it after upload.
        const level_adapters = try gpa.alloc(metal_distill.StreamingLevelAdapters, adapter_rep.levels.len);
        defer gpa.free(level_adapters);
        for (adapter_rep.levels, 0..) |*lv, li| {
            var ch_norm: ?[]const f32 = null;
            var ch_pos: ?[]const f32 = null;
            var ch_proj: ?[]const f32 = null;
            var ch_bias: ?[]const f32 = null;
            switch (lv.chunker) {
                .concat => {},
                .rmsnorm_linear => |*c| {
                    ch_norm = try c.norm_weight.asSliceConst(f32);
                    ch_proj = try c.proj_weight.asSliceConst(f32);
                    ch_bias = try c.proj_bias.asSliceConst(f32);
                },
                .pos_linear => |*c| {
                    ch_pos = try c.pos_emb.asSliceConst(f32);
                    ch_proj = try c.proj_weight.asSliceConst(f32);
                    ch_bias = try c.proj_bias.asSliceConst(f32);
                },
                .linear => |*c| {
                    ch_proj = try c.proj_weight.asSliceConst(f32);
                    ch_bias = try c.proj_bias.asSliceConst(f32);
                },
            }
            level_adapters[li] = .{
                .chunker_norm_weight = ch_norm,
                .chunker_pos_emb = ch_pos,
                .chunker_proj_weight = ch_proj,
                .chunker_proj_bias = ch_bias,
                .converter_weight = try lv.converter.weight.asSliceConst(f32),
                .converter_bias = try lv.converter.bias.asSliceConst(f32),
                .enc_final_norm = try lv.enc_final_norm.asSliceConst(f32),
                .dec_final_norm = try lv.dec_final_norm.asSliceConst(f32),
            };
        }
        const stream_adapters = metal_distill.StreamingAdapterWeights{
            .enc_embed = try adapter_rep.enc_embed.asSliceConst(f32),
            .start_latent = if (adapter_rep.start_latent) |*sl| try sl.asSliceConst(f32) else null,
            .indexer_w_q = try adapter_rep.indexer_w_q.asSliceConst(f32),
            .indexer_w_k = try adapter_rep.indexer_w_k.asSliceConst(f32),
            .indexer_w_head = try adapter_rep.indexer_w_head.asSliceConst(f32),
            .levels = level_adapters,
        };
        var enc_teacher_layers: [photon.MAX_LEVELS][]const usize = @splat(&.{});
        var dec_teacher_layers: [photon.MAX_LEVELS][]const usize = @splat(&.{});
        enc_teacher_layers[0] = adapter_rep.mapping.enc1Slice();
        dec_teacher_layers[0] = adapter_rep.mapping.dec1Slice();
        if (adapter_rep.target_cfg.num_levels >= 2) {
            enc_teacher_layers[1] = adapter_rep.mapping.enc2Slice();
            dec_teacher_layers[1] = adapter_rep.mapping.dec2Slice();
        }
        const backbone_spec = metal_distill.StreamingBackboneSpec{
            .hf_dir = opts.hf_dir,
            .layer_prefix = adapter_rep.layer_prefix,
            .fold_plus_one_norms = adapter_rep.fold_plus_one_norms,
            .enc_teacher_layers = enc_teacher_layers,
            .dec_teacher_layers = dec_teacher_layers,
        };

        // Generate/open offline top-K teacher cache BEFORE allocating the 27B student GPU engine
        // so the teacher (< 4 GiB) is completely freed before the 50 GiB student BF16 arena!
        const stage_b_steps: usize = if (opts.eval_only)
            0
        else if (opts.steps_override) |n|
            n
        else if (opts.phase1_steps_explicit)
            opts.phase1_steps
        else
            opts.phase2_steps;

        var offline_reader_opt: ?lora.OfflineTopKCacheReader = null;
        defer if (offline_reader_opt) |*r| r.deinit();

        const cache_wins: []const []const u32 = if (opts.offline_cache_windows > 0 and opts.offline_cache_windows < train_windows.len)
            train_windows[0..opts.offline_cache_windows]
        else
            train_windows;

        if (!opts.eval_only and stage_b_steps > 0) {
            if (opts.offline_teacher_cache) |cache_path| {
                offline_reader_opt = lora.OfflineTopKCacheReader.open(
                    gpa,
                    io,
                    cache_path,
                    adapter_rep.target_cfg.vocab_size,
                    opts.seq_len,
                    opts.kl_topk,
                ) catch |err| blk_gen: {
                    try out.print("[3/4] Generating Qwen3.8/streaming offline top-K cache ({s}) due to {s}...\n", .{ cache_path, @errorName(err) });
                    try out.flush();
                    if (t_cfg.is_qwen38_hybrid or t_cfg.hasGdnLayers()) {
                        try lora.generateOfflineTopKCacheQwen38Streaming(
                            gpa,
                            io,
                            &device,
                            &train_kernels,
                            &photon_kernels,
                            if (gdn_kernels_opt) |*g| g else null,
                            opts.hf_dir,
                            cache_wins,
                            opts.kl_topk,
                            opts.distill_temp,
                            effective_precision,
                            cache_path,
                            out,
                        );
                    } else {
                        try lora.generateOfflineTopKCacheStreaming(
                            gpa,
                            io,
                            &device,
                            &train_kernels,
                            &photon_kernels,
                            opts.hf_dir,
                            cache_wins,
                            opts.kl_topk,
                            opts.distill_temp,
                            effective_precision,
                            cache_path,
                            out,
                        );
                    }
                    break :blk_gen try lora.OfflineTopKCacheReader.open(
                        gpa,
                        io,
                        cache_path,
                        adapter_rep.target_cfg.vocab_size,
                        opts.seq_len,
                        opts.kl_topk,
                    );
                };
            }
        }

        // Release GdnKernelLib before allocating 27B training engine.
        if (gdn_kernels_opt) |*g| {
            g.deinit();
            gdn_kernels_opt = null;
        }

        const train_mask = calibrate.TrainableMask.armBAdaptersOnly(&adapter_rep.target_cfg);
        const target_cfg_copy = adapter_rep.target_cfg;
        {
        var engine = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(
            gpa,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            target_cfg_copy,
            effective_precision,
            &train_mask,
        );
        defer engine.deinit();

        var lora_state_opt: ?lora.MetalLoRAState = if (opts.lora_rank > 0)
            try lora.MetalLoRAState.init(gpa, &device, target_cfg_copy, .{
                .rank = opts.lora_rank,
                .alpha = opts.lora_alpha,
                .lr_scale = opts.lora_lr_scale,
                .seed = opts.seed + 777,
            })
        else
            null;
        defer if (lora_state_opt) |*ls| ls.deinit();
        if (lora_state_opt) |*ls| engine.lora_state = ls;

        try engine.uploadStreamingFromSafetensors(io, backbone_spec, stream_adapters);

        if (val_windows.len > 0) {
            const step0_eval = try engine.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, @min(val_windows.len, 2));
            try out.print(
                "[2/4] Step-0 Streaming Held-Out Eval ({s}): val_nll_{d}={d:.4} val_ppl_{d}={d:.3} val_lrec={d:.4} | acct_peak={d:.2} GiB\n",
                .{
                    effective_precision.name(),
                    opts.eval_seq_len,
                    step0_eval.token_nll,
                    opts.eval_seq_len,
                    step0_eval.perplexity,
                    step0_eval.rec_loss,
                    @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
                },
            );
            try out.flush();
        }

        if (!opts.eval_only and stage_b_steps > 0) {
            const distill_loss_cfg = calibrate.DistillLossConfig{
                .lambda_ce = opts.lambda_ce,
                .lambda_kl = if (offline_reader_opt != null) opts.lambda_kl else 0.0,
                .temperature = opts.distill_temp,
                .loss_cfg = .{
                    .alpha = opts.alpha,
                    .stop_grad_target = true,
                    .rec_loss_mode = opts.rec_loss_mode,
                    .rec_ema_decay = opts.rec_ema_decay,
                },
            };
            const log_ev = if (opts.log_every > 0) opts.log_every else @max(stage_b_steps / 10, 1);
            const eval_ev = if (opts.eval_every > 0) opts.eval_every else @max(stage_b_steps / 4, 1);
            const use_streaming_ds_b = (wsp_train_ds != null and offline_reader_opt == null);

            try out.print(
                "[3/4] Streaming Stage B Polish ({s}, offline_cache={}, lora_r={d}, grad_accum={d}): steps={d} batch={d} seq={d} lr={d:.5} lambda_ce={d:.2} lambda_kl={d:.2}\n",
                .{
                    effective_precision.name(),
                    offline_reader_opt != null,
                    opts.lora_rank,
                    opts.grad_accum_steps,
                    stage_b_steps,
                    opts.batch_size,
                    opts.seq_len,
                    opts.adapter_lr,
                    distill_loss_cfg.lambda_ce,
                    distill_loss_cfg.lambda_kl,
                },
            );
            try out.flush();

            const b_sum = try metal_distill.calibratePhotonMetalStreaming(
                gpa,
                &engine,
                train_mask,
                cache_wins,
                val_windows,
                .{
                    .steps = stage_b_steps,
                    .batch_size = opts.batch_size,
                    .grad_accum_steps = opts.grad_accum_steps,
                    .seed = opts.seed + 300,
                    .adapter_lr = opts.adapter_lr,
                    .min_lr = opts.adapter_lr * 0.05,
                    .backbone_lr_scale = 0.0,
                    .vocab_lr_scale = 0.0,
                    .indexer_lr_scale = opts.indexer_lr_scale,
                    .weight_decay = 0.01,
                    .grad_clip_norm = 1.0,
                    .warmup_steps = @max(stage_b_steps / 10, 1),
                    .lr_total_steps = opts.lr_total_steps,
                    .distill = distill_loss_cfg,
                    .log_every = log_ev,
                    .eval_every = eval_ev,
                    .eval_batch_size = @min(@max(val_windows.len, 1), 2),
                    .precision = effective_precision,
                    .kl_mode = .topk64,
                    .kl_topk = opts.kl_topk,
                    .rec_scheduled_p = opts.rec_scheduled_p,
                    .lora_cfg = .{
                        .rank = opts.lora_rank,
                        .alpha = opts.lora_alpha,
                        .lr_scale = opts.lora_lr_scale,
                        .seed = opts.seed + 777,
                    },
                    .offline_topk_cache = if (offline_reader_opt) |*r| r else null,
                    .train_dataset = if (use_streaming_ds_b) &wsp_train_ds.? else null,
                    .dataset_seq_len = opts.seq_len,
                    .save_every = opts.save_every,
                    .checkpoint_path = opts.checkpoint_path,
                    .save_best_path = opts.save_best_path,
                    .resume_state_path = opts.resume_state_path,
                    .io = io,
                    .provenance_seed = opts.seed + 401,
                    .checkpoint_max_seq_len = max_seq_len_u32,
                    .grad_checkpoint = opts.grad_checkpoint,
                    .detach_recall_kv = opts.detach_recall_kv,
                },
                out,
            );
            const b_tps = if (b_sum.elapsed_ns > 0) @as(f64, @floatFromInt(b_sum.tokens_processed)) / formatSec(b_sum.elapsed_ns) else 0.0;
            try out.print(
                "[3/4] Streaming Stage B Done: tokens={d} val_nll_{d}={d:.4} val_ppl_{d}={d:.3} val_lrec={d:.4} ({d:.2}s, {d:.0} tok/s)\n",
                .{ b_sum.tokens_processed, opts.eval_seq_len, b_sum.val_eval.token_nll, opts.eval_seq_len, b_sum.val_eval.perplexity, b_sum.val_eval.rec_loss, formatSec(b_sum.elapsed_ns), b_tps },
            );
            try out.flush();
        }

        if (!opts.no_export) {
            const out_fname = opts.out_name orelse "photon-qwen38-hint8pc.rfrt";
            const out_full_path = try std.fs.path.join(gpa, &.{ opts.out_dir, out_fname });
            defer gpa.free(out_full_path);
            const exp = try engine.exportHint8PcStreaming(
                gpa,
                io,
                out_full_path,
                opts.seed + 401,
                max_seq_len_u32,
                core.quant.HINT8_DEFAULT_SEED,
            );
            var hex: [64]u8 = undefined;
            const digits = "0123456789abcdef";
            for (exp.sha256, 0..) |b, bi| {
                hex[bi * 2] = digits[b >> 4];
                hex[bi * 2 + 1] = digits[b & 0x0f];
            }
            try out.print(
                "[4/4] Exported Streaming RFRT v1 (hint8_pc): {s} ({d} bytes, {d} params, {d} hint8_pc tensors, sha256={s})\n",
                .{ out_full_path, exp.byte_size, exp.total_params, exp.hint8_pc_tensors, hex[0..64] },
            );
            try out.flush();
        }
        }

        try out.print(
            "WSP Streaming Pipeline Complete: total_wall={d:.2}s | peak_device_alloc={d:.2} GiB | live_buffers={d}\n",
            .{
                formatSec(nowNs() -| t_pipeline_start),
                @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
                device.accounting.live_buffer_count,
            },
        );
        try out.flush();
        return;
    }

    var weights: photon.PhotonWeights = undefined;
    var peak_stage_a_gpu: u64 = 0;
    if (opts.resume_path) |rp| {
        var loaded = try generation.loadWeightsFromFile(gpa, Io.Dir.cwd(), io, rp);
        errdefer loaded.deinit();
        weights = loaded.weights;
        if (opts.sparse_recall_k_explicit) {
            weights.config.sparse_recall_top_k = opts.sparse_recall_k;
        }
        try out.print("[2/4] Resumed {s} (params={d})\n", .{ rp, weights.totalParams() });
        try out.flush();
    } else {
        const cal_source = if (train_windows.len > 0) train_windows else val_windows;
        var wsp_rep = try wsp.runStreamingWspInit(
            gpa,
            io,
            &device,
            &train_kernels,
            &photon_kernels,
            opts.hf_dir,
            cal_source,
            .{
                .preset = opts.preset,
                .layer_map_mode = opts.layer_map,
                .overrides = wsp_overrides,
                .swa_window = opts.swa_window,
                .sparse_recall_k = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else photon.DEFAULT_SPARSE_RECALL_TOP_K,
                .indexer_dim = opts.indexer_dim,
                .indexer_heads = opts.indexer_heads,
                .lambda_rel = opts.ridge_lambda,
                .bos_sink_conv1 = opts.bos_sink_conv1,
                .bos_token_id = bos_id,
                .seed = opts.seed,
                .num_threads = num_threads,
                .precision = effective_precision,
                .max_cal_tokens = opts.wsp_cal_tokens,
            },
            out,
        );
        peak_stage_a_gpu = wsp_rep.peak_gpu_allocated_bytes;
        weights = wsp_rep.weights;
        wsp_rep.deinitMeta(gpa);
    }
    defer weights.deinit();

    // Step-0 held-out validation eval (masked frozen precision so 8B fits in < 18 GiB!)
    const frozen_mask = calibrate.TrainableMask{};
    const eval_prec: metal_distill.TrainPrecision = if (weights.totalParams() > 2_000_000_000 and train_kernels.hasBf16Nax()) .bf16_nax else .f32;
    const step0_eval = blk: {
        var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(
            gpa,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            weights.config,
            eval_prec,
            &frozen_mask,
        );
        defer eval_eng.deinit();
        try eval_eng.uploadWeights(&weights);
        break :blk try eval_eng.evalWindowsMetal(val_windows, .{ .alpha = opts.alpha, .stop_grad_target = true }, 4);
    };
    try out.print(
        "[2/4] Step-0 WSP Held-Out Eval ({s}): params={d} val_nll_{d}={d:.4} val_ppl_{d}={d:.3} val_lrec={d:.4} | stageA_peak_gpu={d:.2} GiB | acct_peak={d:.2} GiB\n",
        .{
            eval_prec.name(),
            weights.totalParams(),
            opts.eval_seq_len,
            step0_eval.token_nll,
            opts.eval_seq_len,
            step0_eval.perplexity,
            step0_eval.rec_loss,
            @as(f64, @floatFromInt(peak_stage_a_gpu)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
        },
    );
    try out.flush();

    // 4. Optional Stage B: Offline Teacher Top-K Cache + Full-Unfrozen / Selective / LoRA Polish
    const stage_b_steps: usize = if (opts.eval_only)
        0
    else if (opts.steps_override) |n|
        n
    else if (!opts.freeze_backbone and opts.lora_rank == 0 and !opts.phase1_steps_explicit and opts.phase2_steps > 0)
        opts.phase2_steps
    else
        opts.phase1_steps;
    if (!opts.eval_only and stage_b_steps > 0) {
        var offline_reader_opt: ?lora.OfflineTopKCacheReader = null;
        defer if (offline_reader_opt) |*r| r.deinit();

        const cache_wins: []const []const u32 = if (opts.offline_cache_windows > 0 and opts.offline_cache_windows < train_windows.len)
            train_windows[0..opts.offline_cache_windows]
        else
            train_windows;

        if (opts.offline_teacher_cache) |cache_path| {
            // Try opening existing cache first; if missing or mismatched, stream teacher once to generate it!
            offline_reader_opt = lora.OfflineTopKCacheReader.open(
                gpa,
                io,
                cache_path,
                weights.config.vocab_size,
                opts.seq_len,
                opts.kl_topk,
            ) catch |err| blk_gen: {
                try out.print("[3/4] Generating offline top-K cache ({s}) due to {s}...\n", .{ cache_path, @errorName(err) });
                try out.flush();
                try lora.generateOfflineTopKCacheStreaming(
                    gpa,
                    io,
                    &device,
                    &train_kernels,
                    &photon_kernels,
                    opts.hf_dir,
                    cache_wins,
                    opts.kl_topk,
                    opts.distill_temp,
                    effective_precision,
                    cache_path,
                    out,
                );
                break :blk_gen try lora.OfflineTopKCacheReader.open(
                    gpa,
                    io,
                    cache_path,
                    weights.config.vocab_size,
                    opts.seq_len,
                    opts.kl_topk,
                );
            };
        }

        const is_frozen_backbone = opts.freeze_backbone or opts.lora_rank > 0;
        const train_mask = if (is_frozen_backbone)
            calibrate.TrainableMask.armBAdaptersOnly(&weights.config)
        else if (opts.phase2_full)
            calibrate.TrainableMask.phase2FullBackbone(&weights.config, opts.unfreeze_vocab)
        else
            calibrate.TrainableMask.armCSelectiveUnfreeze(&weights.config);
        const stage_b_lr: f32 = if (is_frozen_backbone) opts.adapter_lr else opts.phase2_lr;
        const stage_b_backbone_scale: f32 = if (is_frozen_backbone) 0.0 else opts.backbone_lr_scale;
        const stage_b_vocab_scale: f32 = if (!is_frozen_backbone and opts.unfreeze_vocab) opts.vocab_lr_scale else 0.0;

        const distill_loss_cfg = calibrate.DistillLossConfig{
            .lambda_ce = opts.lambda_ce,
            .lambda_kl = if (offline_reader_opt != null) opts.lambda_kl else 0.0,
            .temperature = opts.distill_temp,
            .loss_cfg = .{
                .alpha = opts.alpha,
                .stop_grad_target = true,
                .rec_loss_mode = opts.rec_loss_mode,
                .rec_ema_decay = opts.rec_ema_decay,
            },
        };
        const log_ev = if (opts.log_every > 0) opts.log_every else @max(stage_b_steps / 10, 1);
        const eval_ev = if (opts.eval_every > 0) opts.eval_every else @max(stage_b_steps / 4, 1);

        try out.print(
            "[3/4] Stage B Polish ({s}, offline_cache={}, lora_r={d}, unfrozen={}, grad_accum={d}): steps={d} batch={d} seq={d} lr={d:.5} backbone_scale={d:.2} lambda_ce={d:.2} lambda_kl={d:.2}\n",
            .{
                effective_precision.name(),
                offline_reader_opt != null,
                opts.lora_rank,
                !is_frozen_backbone,
                opts.grad_accum_steps,
                stage_b_steps,
                opts.batch_size,
                opts.seq_len,
                stage_b_lr,
                stage_b_backbone_scale,
                distill_loss_cfg.lambda_ce,
                distill_loss_cfg.lambda_kl,
            },
        );
        try out.flush();

        const use_streaming_ds_b = (wsp_train_ds != null and offline_reader_opt == null);
        const b_sum = try metal_distill.calibratePhotonMetal(
            gpa,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &weights,
            train_mask,
            cache_wins,
            null, // ZERO co-resident teacher!
            null,
            val_windows,
            .{
                .steps = stage_b_steps,
                .batch_size = opts.batch_size,
                .grad_accum_steps = opts.grad_accum_steps,
                .seed = opts.seed + 300,
                .adapter_lr = stage_b_lr,
                .min_lr = stage_b_lr * 0.05,
                .backbone_lr_scale = stage_b_backbone_scale,
                .vocab_lr_scale = stage_b_vocab_scale,
                .indexer_lr_scale = opts.indexer_lr_scale,
                .indexer_loss_weight = 0.0,
                .indexer_prose_loss_weight = 0.0,
                .weight_decay = 0.01,
                .grad_clip_norm = 1.0,
                .warmup_steps = @max(stage_b_steps / 10, 1),
                .lr_total_steps = opts.lr_total_steps,
                .distill = distill_loss_cfg,
                .log_every = log_ev,
                .eval_every = eval_ev,
                .eval_batch_size = 4,
                .precision = effective_precision,
                .kl_mode = .topk64,
                .kl_topk = opts.kl_topk,
                .rec_scheduled_p = opts.rec_scheduled_p,
                .lora_cfg = .{
                    .rank = opts.lora_rank,
                    .alpha = opts.lora_alpha,
                    .lr_scale = opts.lora_lr_scale,
                    .seed = opts.seed + 777,
                },
                .offline_topk_cache = if (offline_reader_opt) |*r| r else null,
                .train_dataset = if (use_streaming_ds_b) &wsp_train_ds.? else null,
                .dataset_seq_len = opts.seq_len,
                .save_every = opts.save_every,
                .checkpoint_path = opts.checkpoint_path,
                .save_best_path = opts.save_best_path,
                .resume_state_path = opts.resume_state_path,
                .io = io,
                .provenance_seed = opts.seed + 401,
                .checkpoint_max_seq_len = max_seq_len_u32,
                .grad_checkpoint = opts.grad_checkpoint,
                .detach_recall_kv = opts.detach_recall_kv,
            },
            out,
        );
        const b_tps = if (b_sum.elapsed_ns > 0) @as(f64, @floatFromInt(b_sum.tokens_processed)) / formatSec(b_sum.elapsed_ns) else 0.0;
        try out.print(
            "[3/4] Stage B Done: tokens={d} val_nll_{d}={d:.4} val_ppl_{d}={d:.3} val_lrec={d:.4} ({d:.2}s, {d:.0} tok/s)\n",
            .{ b_sum.tokens_processed, opts.eval_seq_len, b_sum.val_eval.token_nll, opts.eval_seq_len, b_sum.val_eval.perplexity, b_sum.val_eval.rec_loss, formatSec(b_sum.elapsed_ns), b_tps },
        );
        try out.flush();
    }

    // 5. Export validated RFRT v1 checkpoint (with folded LoRA weights — zero runtime overhead!)
    if (!opts.no_export) {
        const out_fname = opts.out_name orelse "photon-wsp.rfrt";
        const wsp_hint8_fmt: generation.weights_io.Hint8Format = if (opts.export_hint8_pc) .pc else .b256;
        const exp = try conv_init.exportConvertedCheckpointFileWithFormat(
            gpa,
            io,
            &weights,
            opts.out_dir,
            out_fname,
            opts.seed + 401,
            max_seq_len_u32,
            opts.export_hint8,
            wsp_hint8_fmt,
        );
        const hex = exp.formatHex();
        const fmt_label: []const u8 = if (opts.export_hint8_pc)
            "hint8_pc"
        else if (opts.export_hint8)
            "hint8_b256"
        else
            "f32";
        try out.print(
            "[4/4] Exported RFRT v1 ({s}): {s}/{s} ({d} bytes, {d} params, sha256={s})\n",
            .{ fmt_label, opts.out_dir, out_fname, exp.byte_size, exp.total_params, hex[0..64] },
        );
        try out.flush();
    }

    // 6. Optional long-context eval (val_ppl_512 + 192-tok RecGen agree) & NIAH (no teacher required!)
    if (opts.long_eval) {
        const long_wins = try calibrate.buildPackedWindows(gpa, val_tokens, opts.long_eval_seq_len, opts.long_eval_seq_len, 16);
        defer gpa.free(long_wins);
        if (long_wins.len > 0) {
            var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(
                gpa,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                weights.config,
                eval_prec,
                &frozen_mask,
            );
            defer eval_eng.deinit();
            try eval_eng.uploadWeights(&weights);
            const le = try eval_eng.evalWindowsMetal(long_wins, .{ .alpha = opts.alpha, .stop_grad_target = true }, 2);
            try out.print(
                "[Long-Eval] T={d} ({d} win): val_nll_{d}={d:.4} val_ppl_{d}={d:.3} val_lrec={d:.4}\n",
                .{ opts.long_eval_seq_len, long_wins.len, opts.long_eval_seq_len, le.token_nll, opts.long_eval_seq_len, le.perplexity, le.rec_loss },
            );
        }
        const prompt_ids = try tok.encode(gpa, opts.prompt);
        defer gpa.free(prompt_ids);
        const drift = try metal_distill.measureRolloutDriftMetal(
            gpa,
            &device,
            &photon_kernels,
            &weights,
            prompt_ids,
            .hier_gen,
            .rec_gen,
            opts.long_drift_tokens,
            .{ .mode = .greedy },
        );
        try out.print(
            "[Long-Eval] RecGen drift ({d} tok): agree={d:.1}% mean_kl={d:.4} first_div={any}\n",
            .{ opts.long_drift_tokens, drift.token_agreement_rate * 100.0, drift.mean_kl_divergence, drift.first_token_divergence_step },
        );
        try out.flush();
    }

    if (opts.needle_eval) {
        try runNeedleAudit(gpa, &device, &train_kernels, &photon_kernels, &weights, &unified_tok, val_tokens, opts, out);
    }

    try out.print(
        "WSP Pipeline Complete: total_wall={d:.2}s | peak_device_alloc={d:.2} GiB | live_buffers={d}\n",
        .{
            formatSec(nowNs() -| t_pipeline_start),
            @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
            device.accounting.live_buffer_count,
        },
    );
    try out.flush();
}

// ============================================================================
// Phase VI CLI Entrypoints (`--phase6-mode`)
// ============================================================================

fn parseP6CellKind(raw: []const u8) ?conversion.phase6_oracle.G1CellKind {
    return conversion.phase6_oracle.parseG1CellKind(raw);
}

fn loadPhotonWeightsP6(
    allocator: std.mem.Allocator,
    io: Io,
    device: *metal.Device,
    rfrt_path: []const u8,
) !metal.MetalPhotonWeights {
    var file = try Io.Dir.cwd().openFile(io, rfrt_path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const map_len: usize = @intCast(stat.size);
    const raw_map = try std.posix.mmap(
        null,
        map_len,
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        file.handle,
        0,
    );
    defer std.posix.munmap(raw_map);
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
    defer reader.deinit();
    return try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{
        .storage_mode = .shared,
    });
}

fn loadBpeP6(allocator: std.mem.Allocator, io: Io, hf_dir: []const u8) !model.BpeTokenizer {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    return try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
}

fn findAddedTokP6(bpe: *const model.BpeTokenizer, content: []const u8) ?u32 {
    for (bpe.added_tokens) |at| {
        if (std.mem.eql(u8, at.content, content)) return at.id;
    }
    return null;
}

const ResolvedTurnTriggerTokens = struct {
    buf: [4]u32 = .{ 0, 0, 0, 0 },
    len: usize = 0,

    fn slice(self: *const ResolvedTurnTriggerTokens) []const u32 {
        return self.buf[0..self.len];
    }
};

fn resolveP6TurnTriggerTokens(bpe: *const model.BpeTokenizer, enabled: bool) !ResolvedTurnTriggerTokens {
    var resolved: ResolvedTurnTriggerTokens = .{};
    if (!enabled) return resolved;
    const names = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    for (names) |tok_str| {
        const tid = findAddedTokP6(bpe, tok_str) orelse continue;
        var dup = false;
        for (resolved.buf[0..resolved.len]) |prev| {
            if (prev == tid) {
                dup = true;
                break;
            }
        }
        if (!dup and resolved.len < resolved.buf.len) {
            resolved.buf[resolved.len] = tid;
            resolved.len += 1;
        }
    }
    if (resolved.len == 0) return error.InvalidArguments;
    std.mem.sort(u32, resolved.buf[0..resolved.len], {}, std.sort.asc(u32));
    return resolved;
}

fn resolveP6TurnTriggerTokensFromOpts(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
) !ResolvedTurnTriggerTokens {
    if (!opts.p6_turn_trigger) return .{};
    if (opts.tokenizer_json_path) |tpath| {
        const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tpath, allocator, .unlimited);
        defer allocator.free(tok_bytes);
        var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
        defer bpe.deinit();
        return try resolveP6TurnTriggerTokens(&bpe, true);
    }
    var bpe = try loadBpeP6(allocator, io, opts.hf_dir);
    defer bpe.deinit();
    return try resolveP6TurnTriggerTokens(&bpe, true);
}

fn loadDevWindowsTokensP6(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    allow_holdout: bool,
) !struct {
    tokens_owned: [][]u32,
    prompt_len: usize,
    cont_len: usize,
} {
    const man_path = opts.phase4_manifest_path orelse
        try std.fmt.allocPrint(allocator, "{s}/phase6_dev_manifest.json", .{opts.p6_out_dir});
    defer if (opts.phase4_manifest_path == null) allocator.free(man_path);

    const man_bytes = try Io.Dir.cwd().readFileAlloc(io, man_path, allocator, .unlimited);
    defer allocator.free(man_bytes);

    var schema_ver: i64 = 0;
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, man_bytes, .{});
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("schema_version")) |sv| {
                if (sv == .integer) schema_ver = sv.integer;
            }
        }
    }

    var list: std.ArrayList([]u32) = .empty;
    errdefer {
        for (list.items) |w| allocator.free(w);
        list.deinit(allocator);
    }
    var prompt_len: usize = 0;
    var cont_len: usize = 0;

    if (schema_ver == conversion.phase6_corpus.PHASE6_SCHEMA_VERSION) {
        const suite_filter: ?[]const u8 = if (opts.phase4_suite_name_explicit) opts.phase4_suite_name else null;
        const loaded = try conversion.phase6_corpus.loadPhase6ManifestSuite(allocator, io, man_path, suite_filter, allow_holdout);
        defer {
            for (loaded) |*w| w.deinit(allocator);
            allocator.free(loaded);
        }
        const limit = if (opts.phase4_eval_limit > 0) @min(opts.phase4_eval_limit, loaded.len) else loaded.len;
        if (limit == 0) return error.InvalidArguments;
        prompt_len = loaded[0].prompt_len;
        cont_len = loaded[0].cont_len;
        for (loaded[0..limit]) |w| {
            if (w.prompt_len != prompt_len or w.cont_len != cont_len) continue;
            const copy = try allocator.alloc(u32, w.tokens.len);
            @memcpy(copy, w.tokens);
            try list.append(allocator, copy);
        }
    } else if (schema_ver == conversion.phase5_corpus.PHASE5_SCHEMA_VERSION) {
        if (allow_holdout) return error.InvalidArguments;
        const assets = try conversion.phase5_corpus.hashQwen38TokenizerAssets(allocator, io, opts.hf_dir);
        var suite = try conversion.phase5_corpus.loadPhase5EvalSuite(
            allocator,
            io,
            man_path,
            opts.phase4_suite_name,
            assets,
            .dev_tuning,
            null,
        );
        defer suite.deinit();
        const limit = if (opts.phase4_eval_limit > 0) @min(opts.phase4_eval_limit, suite.windows.len) else suite.windows.len;
        if (limit == 0) return error.InvalidArguments;
        prompt_len = suite.windows[0].prompt_len;
        cont_len = suite.windows[0].cont_len;
        for (suite.windows[0..limit]) |w| {
            const copy = try allocator.alloc(u32, w.tokens.len);
            @memcpy(copy, w.tokens);
            try list.append(allocator, copy);
        }
    } else {
        if (allow_holdout) return error.InvalidArguments;
        const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{opts.hf_dir});
        defer allocator.free(tok_path);
        const tok_sha = try conversion.phase3_eval.hashFileHex(allocator, io, tok_path);
        var suite = try conversion.phase4_corpus.loadFrozenEvalSuite(
            allocator,
            io,
            man_path,
            opts.phase4_suite_name,
            &tok_sha,
            .{ .allow_confirmation = false },
        );
        defer suite.deinit();
        const limit = if (opts.phase4_eval_limit > 0) @min(opts.phase4_eval_limit, suite.windows.len) else suite.windows.len;
        if (limit == 0) return error.InvalidArguments;
        prompt_len = suite.windows[0].prompt_len;
        cont_len = suite.windows[0].cont_len;
        for (suite.windows[0..limit]) |w| {
            const copy = try allocator.alloc(u32, w.tokens.len);
            @memcpy(copy, w.tokens);
            try list.append(allocator, copy);
        }
    }

    if (list.items.len == 0) return error.InvalidArguments;
    return .{
        .tokens_owned = try list.toOwnedSlice(allocator),
        .prompt_len = prompt_len,
        .cont_len = cont_len,
    };
}

fn runPhase6Cli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    mode: CliPhase6Mode,
    out: *Io.Writer,
) !void {
    switch (mode) {
        .g1_oracle => try runPhase6G1OracleCli(allocator, io, opts, out),
        .g0_corpus_build => try runPhase6CorpusBuildCli(allocator, io, opts, out),
        .g0_needles => try runPhase6NeedlesCli(allocator, io, opts, out),
        .g4_stream_profile => try runPhase6G4StreamProfileCli(allocator, io, opts, out),
        .g5_capability => try runPhase6CapabilityCli(allocator, io, opts, out),
        .lock_v3_verify => try runPhase6LockVerifyCli(allocator, io, opts, out),
        .lock_v3_generate => try runPhase6LockGenerateCli(allocator, io, opts, out),
        .phase7_lock_verify => try runPhase7LockVerifyCli(allocator, io, opts, out),
    }
    try out.flush();
}

fn runPhase6G1OracleCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6 = conversion.phase6_oracle;
    const ledger_path = opts.ledger_out_path orelse p6.DEFAULT_PHASE6_LEDGER_PATH;
    try p6.validatePhase6LedgerPath(ledger_path);
    const rfrt_path = opts.phase2_rfrt_path orelse return error.InvalidArguments;

    // G1 oracle is strictly development-only (never allowed on holdout/confirmation!).
    const loaded = try loadDevWindowsTokensP6(allocator, io, opts, false);
    defer {
        for (loaded.tokens_owned) |w| allocator.free(w);
        allocator.free(loaded.tokens_owned);
    }

    const win_slices = try allocator.alloc([]const u32, loaded.tokens_owned.len);
    defer allocator.free(win_slices);
    for (loaded.tokens_owned, 0..) |w, i| win_slices[i] = w;

    var cells: std.ArrayList(p6.G1CellKind) = .empty;
    defer cells.deinit(allocator);
    var it = std.mem.splitScalar(u8, opts.p6_cells_csv, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t\r\n");
        if (trimmed.len == 0) continue;
        const ck = parseP6CellKind(trimmed) orelse return error.InvalidArguments;
        try cells.append(allocator, ck);
    }
    if (cells.items.len == 0) return error.InvalidArguments;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var weights = try loadPhotonWeightsP6(allocator, io, &device, rfrt_path);
    defer weights.deinit();

    const eff_swa: u32 = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else 512);
    const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 32;
    const alloc_scope = try conversion.phase3_eval.AllocationScope.resolve(
        loaded.prompt_len,
        loaded.cont_len,
        opts.phase2_max_context,
        64,
        @as(usize, weights.checkpoint_max_seq_len),
        false,
    );
    const eff_max_ctx: usize = alloc_scope.session_capacity;
    const turn_trig = try resolveP6TurnTriggerTokensFromOpts(allocator, io, opts);

    try out.print(
        "[P6-G1] Evaluating {d} cell(s) on {d} dev window(s) (prompt={d}, cont={d}, scored={d}, last_pos={d}, req_ctx={d}, session_cap={d}, rfrt_limit={d}, pad={d}, W={d}, K={d}, Q={d}, route_q={d}, cap={d} MiB)\n",
        .{ cells.items.len, win_slices.len, alloc_scope.prompt_len, alloc_scope.cont_len, alloc_scope.scored_len, alloc_scope.last_pos_consumed, alloc_scope.requested_max_context, alloc_scope.session_capacity, alloc_scope.rfrt_limit, alloc_scope.alloc_padding, eff_swa, eff_k, opts.p5_group_q, opts.p6_prefill_route_q, opts.phase4_kv_cap_mib },
    );

    var recorded_layer_traces: ?[]metal.photon_runtime.RecordedLayerBlockTrace = null;
    defer if (recorded_layer_traces) |rt| {
        for (rt) |*t| t.deinit();
        allocator.free(rt);
    };

    var nll_dd: ?f64 = null;
    var nll_fd: ?f64 = null;
    var nll_bd: ?f64 = null;
    var nll_fm: ?f64 = null;
    var nll_fo: ?f64 = null;
    var nll_fc_closed: ?f64 = null;
    var nll_fi_exact: ?f64 = null;
    var nll_fi_int8: ?f64 = null;
    var nll_fc_open: ?f64 = null;
    var nll_fbg_none: ?f64 = null;
    var nll_fbg_hier: ?f64 = null;

    for (cells.items) |ck| {
        const is_open = ck.trajectoryMode() == .open_loop_trace_replay;
        if (is_open and recorded_layer_traces == null) {
            // Live compressed layer-aware recorder: record from `FC_closed_loop` under `p6_g2b_ckv_i8`
            // (eliminates `FM` vs `compressed_kv_int8` conflict) or `FM` on non-G2-B routers.
            const rec_cell: p6.G1CellKind = if (opts.phase3_router_mode == .p6_g2b_ckv_i8) .fc_closed_loop else .fm;
            const rec_buf = try allocator.alloc(metal.photon_runtime.RecordedLayerBlockTrace, win_slices.len);
            errdefer allocator.free(rec_buf);
            var rec_res = try p6.evalG1CellOnWindowsWithLayerTraces(
                allocator,
                &device,
                &kernels,
                &int8_kernels,
                &weights,
                .{
                    .cell = rec_cell,
                    .max_context_tokens = eff_max_ctx,
                    .swa_window = eff_swa,
                    .sparse_recall_k = eff_k,
                    .frontier_group_q = opts.p5_group_q,
                    .pin_sink_blocks = opts.p5_pin_sink_blocks,
                    .bg_adaptive_top_m = opts.phase4_bg_top_m,
                    .router_refresh_interval = opts.phase3_router_refresh,
                    .router_inv_temp = opts.phase3_router_inv_temp,
                    .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                    .router_seed = opts.seed,
                    .use_fused_hint8_decode = opts.phase3_fused_hint8,
                    .cache_cap_mib = opts.phase4_kv_cap_mib,
                    .live_router_mode = opts.phase3_router_mode,
                    .live_p5_router_mode = opts.p5_router_mode,
                    .live_cache_policy = if (opts.p5_cache_policy_explicit) opts.p5_cache_policy else .stratified_coverage,
                    .p6_router_subblock_count = opts.p6_router_subblock_count,
                    .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
                    .p6_router_submodular_tau = opts.p6_router_submodular_tau,
                    .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
                    .p6_router_k_min = opts.p6_router_k_min,
                    .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
                    .p6_causal_turn_trigger_tokens = turn_trig.slice(),
                    .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
                    .p6_router_sticky_beta = opts.p6_router_sticky_beta,
                    .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
                    .p6_prefill_route_q = opts.p6_prefill_route_q,
                    .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
                    .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
                    .p6_sticky_resident_only = opts.p6_sticky_resident_only,
                    .p6_retention_policy = opts.p6_retention_policy,
                    .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                    .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
                    .p7_fast_prefill = opts.p7_fast_prefill,
                    .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                    .p6_decode_router_refresh = opts.p6_decode_router_refresh,
                    .capture_exact_kv = false,
                },
                win_slices,
                loaded.prompt_len,
                loaded.cont_len,
                false,
                null,
                rec_buf,
            );
            rec_res.deinit();
            recorded_layer_traces = rec_buf;
        }

        const want_record = (!is_open and recorded_layer_traces == null and
            (ck == .fc_closed_loop or ck == .bc_closed_loop or ck == .bb or ck == .fm or ck == .bm));
        const out_trace_buf: ?[]metal.photon_runtime.RecordedLayerBlockTrace = if (want_record)
            try allocator.alloc(metal.photon_runtime.RecordedLayerBlockTrace, win_slices.len)
        else
            null;
        errdefer if (out_trace_buf) |ot| allocator.free(ot);

        const want_analyze = opts.p6_analyze_final_step and (ck == .dd or ck == .fm or ck == .bm or ck == .fo_perlayer_lag0 or ck == .bo_perlayer_lag0);
        const need_exact_kv_cap = want_analyze or ck == .dd or ck == .fd or ck == .bd or ck == .fo_shared_lag1 or ck == .bo_shared_lag1 or ck == .fo_shared_lag0 or ck == .bo_shared_lag0 or ck == .fo_perlayer_lag0 or ck == .bo_perlayer_lag0 or ck == .fi_exact or ck == .bi_exact or ck == .fbg_none or ck == .fbg_mean or ck == .fbg_hier_adaptive or ck == .fbg_hier_l2;
        var res = try p6.evalG1CellOnWindowsWithLayerTraces(
            allocator,
            &device,
            &kernels,
            &int8_kernels,
            &weights,
            .{
                .cell = ck,
                .max_context_tokens = eff_max_ctx,
                .swa_window = eff_swa,
                .sparse_recall_k = eff_k,
                .frontier_group_q = opts.p5_group_q,
                .pin_sink_blocks = opts.p5_pin_sink_blocks,
                .bg_adaptive_top_m = opts.phase4_bg_top_m,
                .router_refresh_interval = opts.phase3_router_refresh,
                .router_inv_temp = opts.phase3_router_inv_temp,
                .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                .router_seed = opts.seed,
                .use_fused_hint8_decode = opts.phase3_fused_hint8,
                .cache_cap_mib = opts.phase4_kv_cap_mib,
                .live_router_mode = opts.phase3_router_mode,
                .live_p5_router_mode = opts.p5_router_mode,
                .live_cache_policy = if (opts.p5_cache_policy_explicit) opts.p5_cache_policy else .stratified_coverage,
                .p6_router_subblock_count = opts.p6_router_subblock_count,
                .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
                .p6_router_submodular_tau = opts.p6_router_submodular_tau,
                .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
                .p6_router_k_min = opts.p6_router_k_min,
                .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
                .p6_causal_turn_trigger_tokens = turn_trig.slice(),
                .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
                .p6_router_sticky_beta = opts.p6_router_sticky_beta,
                .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
                .p6_prefill_route_q = opts.p6_prefill_route_q,
                .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
                .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
                .p6_sticky_resident_only = opts.p6_sticky_resident_only,
                .p6_retention_policy = opts.p6_retention_policy,
                .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
                .p7_fast_prefill = opts.p7_fast_prefill,
                .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                .p6_decode_router_refresh = opts.p6_decode_router_refresh,
                .capture_exact_kv = need_exact_kv_cap,
            },
            win_slices,
            loaded.prompt_len,
            loaded.cont_len,
            want_analyze,
            if (is_open) recorded_layer_traces else null,
            out_trace_buf,
        );
        defer res.deinit();
        if (out_trace_buf) |ot| recorded_layer_traces = ot;

        switch (ck) {
            .dd => nll_dd = res.pooled_nll,
            .fd => nll_fd = res.pooled_nll,
            .bd => nll_bd = res.pooled_nll,
            .fm => nll_fm = res.pooled_nll,
            .fo_perlayer_lag0, .fo_shared_lag0, .fo_shared_lag1 => {
                if (nll_fo == null or ck == .fo_perlayer_lag0) nll_fo = res.pooled_nll;
            },
            .fc_closed_loop => nll_fc_closed = res.pooled_nll,
            .fi_exact => nll_fi_exact = res.pooled_nll,
            .fi_int8_allhit => nll_fi_int8 = res.pooled_nll,
            .fc_open_loop => nll_fc_open = res.pooled_nll,
            .fbg_none => nll_fbg_none = res.pooled_nll,
            .fbg_hier_adaptive => nll_fbg_hier = res.pooled_nll,
            else => {},
        }

        const line = try p6.formatG1CellLedgerJson(allocator, opts.phase2_run_id, loaded.prompt_len, &res, res.windows[0].audit_state);
        defer allocator.free(line);
        try p6.appendPhase6LedgerLine(allocator, io, ledger_path, line);

        if (res.windows[0].has_step_analysis) {
            try out.print(
                "  {s: <18} [{s: <22}] nll={d:.6} ppl={d:.3} hits={d} misses={d} demote={d} mass@K={d:.4} real={d:.4} ratio={d:.4} o_rel_l2={d:.6} ({d:.1}ms)\n",
                .{
                    ck.name(),
                    ck.trajectoryMode().name(),
                    res.pooled_nll,
                    res.pooled_ppl,
                    res.total_cache_hits,
                    res.total_cache_misses,
                    res.total_cache_demotions,
                    res.windows[0].final_mass_at_k_cond,
                    res.windows[0].final_realized_mass_cond,
                    res.windows[0].final_recall_mass_ratio,
                    res.windows[0].final_output_rel_l2_err,
                    res.elapsed_ms,
                },
            );
        } else {
            try out.print(
                "  {s: <18} [{s: <22}] nll={d:.6} ppl={d:.3} hits={d} misses={d} demote={d} sl={d}/{d} sel={d}/{d}(ev={d}) deliv_ex={d} deliv_bg={d} ovf={d} ({d:.1}ms)\n",
                .{
                    ck.name(),
                    ck.trajectoryMode().name(),
                    res.pooled_nll,
                    res.pooled_ppl,
                    res.total_cache_hits,
                    res.total_cache_misses,
                    res.total_cache_demotions,
                    res.total_p6_shortlist_resident,
                    res.total_p6_shortlist_total,
                    res.total_p6_selected_resident,
                    res.total_p6_selected_total,
                    res.total_p6_selected_evicted,
                    res.total_p6_delivered_exact_blocks,
                    res.total_p6_delivered_bg_nodes,
                    res.total_p6_bg_overflow_drops,
                    res.elapsed_ms,
                },
            );
        }
        try out.flush();
    }

    if (nll_dd != null and nll_fd != null and nll_fo != null and nll_fm != null) {
        var rep = try p6.G1DecompositionReport.compute(
            nll_dd.?,
            nll_dd.?,
            nll_fd.?,
            nll_bd orelse nll_fd.?,
            nll_fo.?,
            nll_fm.?,
            nll_fc_closed orelse nll_fm.?,
        );
        try rep.attachOpenLoopDeltas(nll_fi_exact, nll_fi_int8, nll_fc_open, nll_fbg_none, nll_fbg_hier);
        try out.print(
            "[P6-G1] Decomposition (nats): d_prefill={d:.6} d_prefill_bd={d:.6} d_oracle_gap={d:.6} d_router_sel={d:.6} d_closed_cr={d:.6} residual={e:.3}\n",
            .{ rep.delta_prefill_strict, rep.delta_prefill_boundary_exact, rep.delta_oracle_gap, rep.delta_router_selection, rep.delta_closed_cache_repr, rep.closed_identity_residual },
        );
    }
}

fn runPhase6CorpusBuildCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6c = conversion.phase6_corpus;
    try p6c.validatePhase6OutputPath(opts.p6_out_dir);
    const min_free_disk_bytes = p6c.gibToBytesSat(opts.min_free_disk_gib);
    _ = try p6c.checkAvailableDiskSpaceBytes(opts.p6_out_dir, min_free_disk_bytes);

    if (opts.p6_acquire_fresh) {
        const fetched = try p6c.acquirePhase6FreshHfPagesBounded(
            allocator,
            io,
            opts.p6_acq_dir,
            opts.p6_acq_pages_per_block,
            min_free_disk_bytes,
            p6c.MAX_ACQUISITION_CACHE_BYTES,
            out,
        );
        try out.print("[P6-CORPUS] Acquired {d} fresh HF page(s) into {s}\n", .{ fetched, opts.p6_acq_dir });
    }

    var bpe = try loadBpeP6(allocator, io, opts.hf_dir);
    defer bpe.deinit();

    var prior = p6c.Phase6PriorExclusionIndex.init(allocator);
    defer prior.deinit();
    const prep = try prior.loadAllP1ToP5(io, opts.p6_p4_base_dir, opts.p6_p5_confirm_dir);
    try out.print(
        "[P6-CORPUS] Loaded P1-P5 exclusion index: doc_ids={d} groups={d} p4_toks={d} p5_toks={d} winnow_fps={d}\n",
        .{
            prior.excluded_doc_ids.count(),
            prior.excluded_group_keys.count(),
            prep.p4_tokens_indexed,
            prep.p5_tokens_indexed,
            prep.total_winnow_fps,
        },
    );

    // Scan JSON/JSONL documents from acquisition directory (subdirectories named after domains or flat JSONL).
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var cands: std.ArrayList(p6c.CandidateDocument) = .empty;
    defer cands.deinit(aa);

    const subdirs = [_]struct { sub: []const u8, dom: p6c.Phase6Domain, repo: []const u8, rev: []const u8, lic: []const u8 }{
        .{ .sub = "fineweb_edu", .dom = .fineweb_edu, .repo = "HuggingFaceFW/fineweb-edu", .rev = p6c.REV_FINEWEB_EDU, .lic = "ODC-By-1.0" },
        .{ .sub = "dolma_books", .dom = .dolma_books, .repo = "allenai/dolma", .rev = p6c.REV_DOLMA, .lic = "ODC-By-1.0" },
        .{ .sub = "scientific_papers", .dom = .scientific_papers, .repo = "allenai/dolma", .rev = p6c.REV_DOLMA, .lic = "ODC-By-1.0" },
        .{ .sub = "code", .dom = .code, .repo = "allenai/dolma-stack-v4", .rev = p6c.REV_DOLMA, .lic = "ODC-By-1.0" },
        .{ .sub = "finemath_4plus", .dom = .math, .repo = "HuggingFaceTB/finemath", .rev = p6c.REV_FINEMATH, .lic = "ODC-By-1.0" },
        .{ .sub = "chat", .dom = .chat, .repo = "OpenAssistant/oasst1", .rev = p6c.REV_OASST1, .lic = "Apache-2.0" },
        .{ .sub = "fineweb2", .dom = .multilingual, .repo = "HuggingFaceFW/fineweb-2", .rev = p6c.REV_FINEWEB2, .lic = "ODC-By-1.0" },
    };

    var doc_counter: usize = 0;
    for (subdirs) |sd| {
        var reservoir: p6c.DomainTierReservoir = .{};
        const dir_path = try std.fmt.allocPrint(aa, "{s}/{s}", .{ opts.p6_acq_dir, sd.sub });
        var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch continue;
        defer dir.close(io);

        // Collect sorted filenames for 100% deterministic ingestion order.
        var fnames: std.ArrayList([]u8) = .empty;
        defer fnames.deinit(aa);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".json") or
                std.mem.endsWith(u8, entry.name, ".jsonl") or
                std.mem.endsWith(u8, entry.name, ".json.gz"))
            {
                try fnames.append(aa, try aa.dupe(u8, entry.name));
            }
        }
        std.mem.sort([]u8, fnames.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);

        const before_cnt = cands.items.len;
        for (fnames.items) |fname| {
            if (reservoir.allFull()) break;
            const fp = try std.fmt.allocPrint(aa, "{s}/{s}", .{ dir_path, fname });

            if (std.mem.endsWith(u8, fname, ".json.gz")) {
                const max_lines: usize = if (sd.dom == .code) 400_000 else 250_000;
                _ = try p6c.streamDolmaGzipShardToCandidates(
                    aa,
                    allocator,
                    io,
                    fp,
                    sd.dom,
                    sd.repo,
                    sd.rev,
                    sd.lic,
                    &prior,
                    &reservoir,
                    &cands,
                    max_lines,
                );
                continue;
            }

            const raw_bytes = Io.Dir.cwd().readFileAlloc(io, fp, allocator, .unlimited) catch continue;
            defer allocator.free(raw_bytes);

            if (std.mem.endsWith(u8, fname, ".jsonl")) {
                var lines = std.mem.splitScalar(u8, raw_bytes, '\n');
                while (lines.next()) |ln| {
                    if (reservoir.allFull()) break;
                    const tln = std.mem.trim(u8, ln, " \t\r\n");
                    if (tln.len < 5_500) continue;
                    var parsed = std.json.parseFromSlice(std.json.Value, allocator, tln, .{}) catch continue;
                    defer parsed.deinit();
                    if (parsed.value != .object) continue;
                    const obj = parsed.value.object;
                    const text_s = switch (obj.get("text") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const tier = reservoir.wants(text_s.len) orelse continue;
                    const clipped = p6c.utf8ClipPrefix(text_s, p6c.MAX_DOC_CHAR_PREFIX_128K);
                    if (!p6c.passesTextOnlyDegeneracyPrecheck(sd.dom, clipped, p6c.FROZEN_DEGENERACY_CONFIG)) continue;
                    doc_counter += 1;
                    const did = if (obj.get("id")) |iv| switch (iv) {
                        .string => |s| try aa.dupe(u8, s),
                        else => try std.fmt.allocPrint(aa, "{s}_{d}", .{ sd.sub, doc_counter }),
                    } else try std.fmt.allocPrint(aa, "{s}_{d}", .{ sd.sub, doc_counter });
                    const url_opt: ?[]const u8 = if (obj.get("url")) |uv| switch (uv) {
                        .string => |s| if (s.len > 0) try aa.dupe(u8, s) else null,
                        else => null,
                    } else null;
                    try cands.append(aa, .{
                        .doc_id = did,
                        .group_kind = if (url_opt != null) .canonical_url else .document_id,
                        .raw_group_key = url_opt orelse did,
                        .domain = sd.dom,
                        .source_repo = sd.repo,
                        .source_revision = sd.rev,
                        .license = sd.lic,
                        .url = url_opt,
                        .raw_text = try aa.dupe(u8, clipped),
                    });
                    reservoir.counts[tier] += 1;
                }
            } else {
                var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_bytes, .{}) catch continue;
                defer parsed.deinit();
                if (parsed.value != .object) continue;
                const rows_v = parsed.value.object.get("rows") orelse continue;
                if (rows_v != .array) continue;
                for (rows_v.array.items) |row_wrap| {
                    if (reservoir.allFull()) break;
                    if (row_wrap != .object) continue;
                    const row_v = row_wrap.object.get("row") orelse continue;
                    if (row_v != .object) continue;
                    const obj = row_v.object;
                    const text_s = switch (obj.get("text") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const tier = reservoir.wants(text_s.len) orelse continue;
                    const clipped = p6c.utf8ClipPrefix(text_s, p6c.MAX_DOC_CHAR_PREFIX_128K);
                    if (!p6c.passesTextOnlyDegeneracyPrecheck(sd.dom, clipped, p6c.FROZEN_DEGENERACY_CONFIG)) continue;
                    doc_counter += 1;
                    const did = if (obj.get("id")) |iv| switch (iv) {
                        .string => |s| try aa.dupe(u8, s),
                        else => try std.fmt.allocPrint(aa, "{s}_{d}", .{ sd.sub, doc_counter }),
                    } else try std.fmt.allocPrint(aa, "{s}_{d}", .{ sd.sub, doc_counter });
                    const url_opt: ?[]const u8 = if (obj.get("url")) |uv| switch (uv) {
                        .string => |s| if (s.len > 0) try aa.dupe(u8, s) else null,
                        else => null,
                    } else null;
                    try cands.append(aa, .{
                        .doc_id = did,
                        .group_kind = if (url_opt != null) .canonical_url else .document_id,
                        .raw_group_key = url_opt orelse did,
                        .domain = sd.dom,
                        .source_repo = sd.repo,
                        .source_revision = sd.rev,
                        .license = sd.lic,
                        .url = url_opt,
                        .raw_text = try aa.dupe(u8, clipped),
                    });
                    reservoir.counts[tier] += 1;
                }
            }
        }
        try out.print("[P6-CORPUS] Domain {s}: loaded {d} candidates (tiers 1k..128k = {d},{d},{d},{d},{d},{d})\n", .{
            sd.sub,
            cands.items.len - before_cnt,
            reservoir.counts[0],
            reservoir.counts[1],
            reservoir.counts[2],
            reservoir.counts[3],
            reservoir.counts[4],
            reservoir.counts[5],
        });
        out.flush() catch {};
    }

    // Ingest fresh unused OASST1 chat trees (Qwen3.8 formatted with exact ChatTokenRole masks).
    {
        const oasst_path = try std.fmt.allocPrint(aa, "{s}/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl", .{opts.p6_p4_base_dir});
        const chat_kept = try p6c.loadOasst1ChatCandidates(aa, allocator, io, oasst_path, &bpe, &prior, &cands, 120);
        try out.print("[P6-CORPUS] Domain chat (OASST1 fresh): loaded {d} candidates\n", .{chat_kept});
        out.flush() catch {};
    }

    if (cands.items.len == 0) {
        try out.print("[P6-CORPUS] No candidate documents found under {s}; pass --p6-acquire-fresh or populate acquisition files.\n", .{opts.p6_acq_dir});
        return error.InvalidArguments;
    }

    _ = try p6c.checkAvailableDiskSpaceBytes(opts.p6_out_dir, min_free_disk_bytes);
    var summary = try p6c.buildPhase6CorpusFromCandidates(allocator, io, .{
        .out_dir = opts.p6_out_dir,
        .enforce_min_128k_domains = opts.p6_enforce_128k_domains,
        .seal_holdout_readonly = !opts.p6_no_seal,
    }, &prior, &bpe, cands.items);
    defer summary.deinit(allocator);

    try out.print(
        "[P6-CORPUS] Built {s}: total_tokens={d} accepted(fit={d},dev={d},holdout={d}) 128k_domains(fit={d},dev={d},holdout={d}) zero_leak={} dev_sha={s} holdout_sha={s}\n",
        .{
            summary.out_dir,
            summary.total_tokens_stored,
            summary.accepted_by_partition[p6c.Phase6Partition.fit.idx()],
            summary.accepted_by_partition[p6c.Phase6Partition.dev.idx()],
            summary.accepted_by_partition[p6c.Phase6Partition.holdout.idx()],
            summary.disjointness.long_context_128k_domains[p6c.Phase6Partition.fit.idx()],
            summary.disjointness.long_context_128k_domains[p6c.Phase6Partition.dev.idx()],
            summary.disjointness.long_context_128k_domains[p6c.Phase6Partition.holdout.idx()],
            summary.disjointness.isZeroLeak(),
            summary.dev_manifest_sha256[0..16],
            summary.holdout_manifest_sha256[0..16],
        },
    );

    if (summary.disjointness.isZeroLeak() and !opts.keep_acq_cache) {
        if (p6c.isSafePhase6AcquisitionCleanupPath(opts.p6_acq_dir)) {
            try p6c.cleanupSafePhase6AcquisitionCache(io, opts.p6_acq_dir);
            try out.print("[P6-CORPUS] Auto-cleaned raw acquisition cache: {s}\n", .{opts.p6_acq_dir});
        } else {
            try out.print("[P6-CORPUS] Skipped auto-cleanup for non-dedicated acquisition path: {s}\n", .{opts.p6_acq_dir});
        }
    }
}

fn verifyHoldoutOperatingPointBinding(
    op: *const conversion.phase6_lock.OperatingPointLockV3,
    sess: *const metal.MetalSession,
) !void {
    try conversion.phase6_oracle.enforceLockedModeFromSession(sess);
    if (sess.effectiveSwaWindow() != op.swa_window) return error.LockBindingMismatch;
    if (sess.effectiveSparseRecallK() != op.recall_k) return error.LockBindingMismatch;
    if (sess.config.p5_pin_sink_blocks != op.p5_pin_sink_blocks) return error.LockBindingMismatch;
    if (sess.effectivePrefillGroupQ() != op.p5_group_q) return error.LockBindingMismatch;
    if (sess.config.recall_kv_cache_cap_mib != op.recall_kv_cache_cap_mib) return error.LockBindingMismatch;
    if (!std.mem.eql(u8, @tagName(sess.effectivePrefillMode()), op.prefill_mode)) return error.LockBindingMismatch;
    if (!std.mem.eql(u8, @tagName(sess.config.recall_repr_mode), op.recall_repr_mode)) return error.LockBindingMismatch;
    if (!std.mem.eql(u8, @tagName(sess.config.sparse_router_mode), op.router_mode)) return error.LockBindingMismatch;
    if (!std.mem.eql(u8, @tagName(sess.config.p5_router_mode), op.p5_router_mode)) return error.LockBindingMismatch;
    if (!std.mem.eql(u8, @tagName(sess.config.p5_cache_policy), op.p5_cache_policy)) return error.LockBindingMismatch;
    if (!std.mem.eql(u8, @tagName(sess.config.effectiveCompressedKvMissPolicy()), op.p5_miss_policy)) return error.LockBindingMismatch;
    if (op.strict_causal_invariance and sess.effectivePrefillMode() != .causal_group_frontier) {
        return error.StrictCausalInvarianceViolation;
    }
    const trig_enabled = sess.config.p6_causal_turn_trigger_tokens.len > 0;
    if (trig_enabled != op.p6_causal_turn_trigger_enabled) return error.LockBindingMismatch;
    if (!conversion.phase6_lock.tokenIdsMatchCanonicalCsv(
        sess.config.p6_causal_turn_trigger_tokens,
        op.p6_causal_turn_trigger_tokens_csv,
    )) {
        return error.LockBindingMismatch;
    }
    const gamma_milli = conversion.phase6_lock.roundMilliStrict(sess.config.p6_router_sticky_gamma) catch return error.LockBindingMismatch;
    const beta_milli = conversion.phase6_lock.roundMilliStrict(sess.config.p6_router_sticky_beta) catch return error.LockBindingMismatch;
    const xlayer_milli = conversion.phase6_lock.roundMilliStrict(sess.config.p6_router_xlayer_alpha) catch return error.LockBindingMismatch;
    if (gamma_milli != op.p6_router_sticky_gamma_milli) return error.LockBindingMismatch;
    if (beta_milli != op.p6_router_sticky_beta_milli) return error.LockBindingMismatch;
    if (xlayer_milli != op.p6_router_xlayer_alpha_milli) return error.LockBindingMismatch;
    if (sess.config.p6_prefill_route_q != op.p6_prefill_route_q) return error.LockBindingMismatch;
}

fn printPhase6NeedleSummary(
    out: *Io.Writer,
    label: []const u8,
    sum: conversion.phase6_needles.SuiteEvalSummary,
    has_paired: bool,
    budget_infeasible: usize,
    mean_prefill_ms: f64,
    mean_decode_ms: f64,
) !void {
    const p6n = conversion.phase6_needles;
    const p6s = conversion.phase6_stats;
    const cp = try p6s.clopperPearson95Ci(sum.candidate_correct, sum.num_trials);
    try out.print(
        "  {s: <16} acc={d}/{d} ({d:.1}% CP95=[{d:.1}%,{d:.1}%]) timely_all={d:.3}(all={d:.3}) timely_fin={d:.3}(all={d:.3}) pref_rec={d:.3} (k={d:.3} v={d:.3}) dec_union={d:.3} (k={d:.3} v={d:.3}) dec_min={d:.3} straddle={d}/{d} non_straddle={d}/{d} budget_infeas={d} pref_ms={d:.1} dec_ms={d:.1}\n",
        .{
            label,
            sum.candidate_correct,
            sum.num_trials,
            cp.rate * 100.0,
            cp.ci_lo * 100.0,
            cp.ci_hi * 100.0,
            sum.timely_all_layers_rec_blk_mean,
            sum.timely_all_layers_all_req_rate,
            sum.timely_final_layer_rec_blk_mean,
            sum.timely_final_layer_all_req_rate,
            sum.prefill_rec_blk_mean,
            sum.prefill_key_rec_mean,
            sum.prefill_val_rec_mean,
            sum.decode_union_rec_blk_mean,
            sum.decode_union_key_rec_mean,
            sum.decode_union_val_rec_mean,
            sum.decode_min_step_rec_mean,
            sum.straddle_correct,
            sum.straddle_total,
            sum.non_straddle_correct,
            sum.non_straddle_total,
            budget_infeasible,
            mean_prefill_ms,
            mean_decode_ms,
        },
    );
    if (has_paired and sum.num_trials > 0) {
        const mc = p6s.exactMcNemarTest(sum.paired.n01, sum.paired.n10);
        const nc = try p6s.newcombePairedDiff95Ci(sum.paired.n11, sum.paired.n01, sum.paired.n10, sum.paired.n00);
        try out.print(
            "    paired(n11={d},n10={d},n01={d},n00={d}) diff={d:.2}pp NC95=[{d:.2},{d:.2}]pp 1s95_lo={d:.2}pp McNemar_p={d:.4}\n",
            .{
                sum.paired.n11,
                sum.paired.n10,
                sum.paired.n01,
                sum.paired.n00,
                nc.diff_pp,
                nc.ci95_lo_pp,
                nc.ci95_hi_pp,
                nc.one_sided_95_lo_pp,
                mc.p_value_two_sided,
            },
        );
    }
    try out.print("    strata:", .{});
    for (p6n.DistanceStratum.ALL, 0..) |st, si| {
        try out.print(" {s}={d}/{d}", .{
            @tagName(st),
            sum.per_stratum_correct[si],
            sum.per_stratum_total[si],
        });
    }
    try out.print("\n    cats:", .{});
    for (p6n.NeedleCategory.ALL, 0..) |cat, ci| {
        try out.print(" {s}={d}/{d}", .{
            @tagName(cat),
            sum.per_category_correct[ci],
            sum.per_category_total[ci],
        });
    }
    try out.print("\n", .{});
    out.flush() catch {};
}

fn runPhase6NeedlesCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6n = conversion.phase6_needles;
    const p6o = conversion.phase6_oracle;
    if (opts.native_hint8_rfrt_path == null and opts.phase2_rfrt_path == null) {
        return error.InvalidArguments;
    }
    if (opts.ledger_out_path) |ledger_path| {
        try p6o.validatePhase6LedgerPath(ledger_path);
    }

    const is_holdout = (opts.p6_partition == .holdout);
    var holdout_lock: ?conversion.phase6_lock.LoadedPhase6Lock = null;
    defer if (holdout_lock) |*lk| lk.deinit();
    if (is_holdout) {
        if (!opts.phase3_allow_confirmation) return error.InvalidArguments;
        if (opts.p7_cap_budget_mult != 1) return error.InvalidArguments;
        const lpath = opts.p6_lock_path orelse opts.phase5_promotion_lock_path orelse return error.InvalidArguments;
        holdout_lock = try conversion.phase6_lock.loadAndVerifyPhase6LockFile(allocator, io, lpath);
    }

    var bpe = try loadBpeP6(allocator, io, opts.hf_dir);
    defer bpe.deinit();
    const turn_trig = try resolveP6TurnTriggerTokens(&bpe, opts.p6_turn_trigger);

    const loaded = try loadDevWindowsTokensP6(allocator, io, opts, is_holdout);
    defer {
        for (loaded.tokens_owned) |w| allocator.free(w);
        allocator.free(loaded.tokens_owned);
    }

    const haystacks = try allocator.alloc(p6n.HaystackSourceDoc, loaded.tokens_owned.len);
    defer {
        for (haystacks) |h| allocator.free(h.source_group_id);
        allocator.free(haystacks);
    }
    for (loaded.tokens_owned, 0..) |w, i| {
        haystacks[i] = .{
            .source_group_id = try std.fmt.allocPrint(allocator, "haystack_doc_{d}", .{i}),
            .domain = .fineweb_edu,
            .tokens = w,
        };
    }

    const eff_swa: u32 = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else 512);
    const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 32;
    if (is_holdout and opts.p7_needle_seed != null) return error.InvalidArguments;
    const eff_seed: u64 = if (is_holdout) p6n.DEFAULT_HOLDOUT_SEED else (opts.p7_needle_seed orelse opts.seed);

    var suite = try p6n.generateHardNeedleSuite(allocator, .{ .bpe = &bpe }, haystacks, .{
        .partition = opts.p6_partition,
        .seed = eff_seed,
        .prompt_len = opts.p6_needle_prompt_len,
        .num_trials = opts.p6_needle_trials,
        .swa_window = eff_swa,
        .block_size = 16,
        .pinned_sink_blocks = opts.p5_pin_sink_blocks,
        .queries_per_prefix = opts.p6_needle_queries_per_prefix,
        .enforce_min_trials = is_holdout,
    });
    defer suite.deinit(allocator);

    if (holdout_lock) |*lk| {
        if (!std.mem.eql(u8, p6n.PHASE6_NEEDLE_GENERATOR_VERSION, lk.spec.needle.generator_version)) {
            return error.LockBindingMismatch;
        }
        if (!std.mem.eql(u8, &suite.suite_sha256, &lk.spec.needle.suite_sha256)) {
            return error.LockBindingMismatch;
        }
        if (suite.trials.len < lk.spec.needle.min_trials_per_context) {
            return error.LockBindingMismatch;
        }
    }

    try out.print(
        "[P6-NEEDLES] Suite partition={s} trials={d} prompt_len={d} groups={d} straddle={d}/{d} sha={s}\n",
        .{
            @tagName(opts.p6_partition),
            suite.trials.len,
            opts.p6_needle_prompt_len,
            suite.unique_source_groups,
            suite.straddling_trial_count,
            suite.trials.len,
            suite.suite_sha256[0..16],
        },
    );
    out.flush() catch {};

    var max_prompt_len: usize = opts.p6_needle_prompt_len;
    for (suite.trials) |tr| {
        if (tr.prompt_tokens.len > max_prompt_len) max_prompt_len = tr.prompt_tokens.len;
    }
    const eff_max_ctx: usize = @max(opts.phase2_max_context, max_prompt_len + opts.p6_needle_max_new + 128);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    var native_pass: ?[]bool = null;
    defer if (native_pass) |np| allocator.free(np);

    // 1. Paired Native evaluation (scoped so Native 27B weights are freed before loading Candidate weights)
    if (opts.native_hint8_rfrt_path) |npath| {
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var nat_loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, npath, .{
            .verify_checksum = false,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = false,
        });
        defer nat_loaded.deinit();

        const pref_chunk: usize = if (opts.phase4_native_prefill_chunk > 0) opts.phase4_native_prefill_chunk else 256;
        if (holdout_lock) |*lk| {
            const expected_comp = if (opts.phase4_native_kv_i8) lk.spec.native_i8 else lk.spec.native_f32;
            if (opts.phase4_native_prefill_chunk == 0 or pref_chunk != expected_comp.prefill_chunk) {
                return error.LockBindingMismatch;
            }
        }
        var nsess = try qwen38.Qwen38MetalSession.init(allocator, &device, &kernels, &q38_kernels, &int8_kernels, &nat_loaded.weights, .{
            .max_seq = eff_max_ctx,
            .max_prefill_chunk = pref_chunk,
            .kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
            .use_wy_prefill = true,
            .max_verify_tokens = 1,
        });
        defer nsess.deinit();

        const nat_oc = try p6n.evalNativeHardNeedles(allocator, &nsess, &bpe, suite.trials, opts.p6_needle_max_new);
        defer allocator.free(nat_oc);

        const np = try allocator.alloc(bool, suite.trials.len);
        native_pass = np;
        var nat_pref_ms: f64 = 0.0;
        var nat_dec_ms: f64 = 0.0;
        for (nat_oc, 0..) |oc, i| {
            np[i] = oc.correct;
            nat_pref_ms += oc.prefill_ms;
            nat_dec_ms += oc.decode_ms;
        }

        const nat_inv: f64 = if (nat_oc.len > 0) 1.0 / @as(f64, @floatFromInt(nat_oc.len)) else 0.0;
        const nat_sum = p6n.summarizeNativeOutcomes(suite.trials, nat_oc);
        const nat_label: []const u8 = if (opts.phase4_native_kv_i8) "native_i8" else "native_f32";
        const nat_kv: []const u8 = if (opts.phase4_native_kv_i8) "i8" else "f32";

        try printPhase6NeedleSummary(out, nat_label, nat_sum, false, 0, nat_pref_ms * nat_inv, nat_dec_ms * nat_inv);

        if (opts.ledger_out_path) |ledger_path| {
            const nat_line = try p6n.formatNeedleLedgerLineJson(allocator, .{
                .partition = @tagName(opts.p6_partition),
                .suite_sha256 = &suite.suite_sha256,
                .prompt_len = opts.p6_needle_prompt_len,
                .cell = nat_label,
                .is_native = true,
                .router_mode = "native",
                .cache_policy = "native",
                .kv_precision = nat_kv,
                .swa_window = 0,
                .recall_k = 0,
                .group_q = 0,
                .subblock_count = 0,
                .shortlist_alpha = 0,
                .seed = eff_seed,
                .budget_infeasible = 0,
                .mean_prefill_ms = nat_pref_ms * nat_inv,
                .mean_decode_ms = nat_dec_ms * nat_inv,
            }, nat_sum, np, null);
            defer allocator.free(nat_line);
            try p6o.appendPhase6LedgerLine(allocator, io, ledger_path, nat_line);
        }
    }

    // 2. Candidate PHOTON evaluation (when `--phase2-rfrt` is provided)
    if (opts.phase2_rfrt_path) |rfrt_path| {
        var weights = try loadPhotonWeightsP6(allocator, io, &device, rfrt_path);
        defer weights.deinit();

        var it = std.mem.splitScalar(u8, opts.p6_needle_cells_csv, ',');
        while (it.next()) |raw_cell| {
            const trimmed = std.mem.trim(u8, raw_cell, " \t\r\n");
            if (trimmed.len == 0) continue;
            if (std.ascii.eqlIgnoreCase(trimmed, "native")) {
                if (opts.native_hint8_rfrt_path == null) return error.InvalidArguments;
                continue;
            }

            const is_g2b = std.ascii.eqlIgnoreCase(trimmed, "g2b");
            const is_g2b_bexact = std.ascii.eqlIgnoreCase(trimmed, "g2b_bexact");
            const ck: p6o.G1CellKind = if (is_g2b)
                .fc_closed_loop
            else if (is_g2b_bexact)
                .bc_closed_loop
            else
                parseP6CellKind(trimmed) orelse return error.InvalidArguments;

            const eff_router_mode: generation.SparseRouterMode = if (is_g2b or is_g2b_bexact)
                .p6_g2b_ckv_i8
            else
                opts.phase3_router_mode;
            const eff_p5_router_mode: generation.session.Phase5RouterMode = if (is_g2b or is_g2b_bexact)
                .legacy
            else
                opts.p5_router_mode;
            const cell_label: []const u8 = if (is_g2b)
                "g2b"
            else if (is_g2b_bexact)
                "g2b_bexact"
            else
                ck.name();

            const sess_cfg = try (p6o.G1CellConfig{
                .cell = ck,
                .max_context_tokens = eff_max_ctx,
                .swa_window = eff_swa,
                .sparse_recall_k = eff_k,
                .frontier_group_q = opts.p5_group_q,
                .pin_sink_blocks = opts.p5_pin_sink_blocks,
                .bg_adaptive_top_m = opts.phase4_bg_top_m,
                .router_refresh_interval = opts.phase3_router_refresh,
                .router_inv_temp = opts.phase3_router_inv_temp,
                .router_min_layer_frac = opts.phase3_router_min_layer_frac,
                .router_seed = eff_seed,
                .use_fused_hint8_decode = opts.phase3_fused_hint8,
                .cache_cap_mib = opts.phase4_kv_cap_mib,
                .live_router_mode = eff_router_mode,
                .live_p5_router_mode = eff_p5_router_mode,
                .live_cache_policy = if (opts.p5_cache_policy_explicit) opts.p5_cache_policy else .stratified_coverage,
                .p6_router_subblock_count = opts.p6_router_subblock_count,
                .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
                .p6_router_submodular_tau = opts.p6_router_submodular_tau,
                .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
                .p6_router_k_min = opts.p6_router_k_min,
                .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
                .p6_causal_turn_trigger_tokens = turn_trig.slice(),
                .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
                .p6_router_sticky_beta = opts.p6_router_sticky_beta,
                .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
                .p6_prefill_route_q = opts.p6_prefill_route_q,
                .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
                .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
                .p6_sticky_resident_only = opts.p6_sticky_resident_only,
                .p6_retention_policy = opts.p6_retention_policy,
                .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
                .p7_fast_prefill = opts.p7_fast_prefill,
                .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                .p6_decode_router_refresh = opts.p6_decode_router_refresh,
                .capture_exact_kv = !is_holdout and !(is_g2b or is_g2b_bexact or ck == .fc_closed_loop or ck == .bc_closed_loop or ck == .f0),
            }).buildSessionConfig();

            var sess = try metal.MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_kernels, &weights, sess_cfg);
            defer sess.deinit();

            if (holdout_lock) |*lk| {
                if (ck == .f0) return error.OracleModeForbiddenInLock;
                try verifyHoldoutOperatingPointBinding(&lk.spec.op, &sess);
            }

            const outcomes = try allocator.alloc(p6n.CandidateNeedleOutcome, suite.trials.len);
            defer allocator.free(outcomes);
            var budget_infeasible_cnt: usize = 0;

            if (ck == .ff or ck == .bf) {
                for (suite.trials, 0..) |tr, ti| {
                    sess.config.oracle_required_blocks = tr.required_blocks;
                    defer sess.config.oracle_required_blocks = &.{};
                    const one = try p6n.evalCandidateHardNeedles(allocator, &sess, &bpe, suite.trials[ti .. ti + 1], opts.p6_needle_max_new, false, 1.0);
                    defer allocator.free(one);
                    outcomes[ti] = one[0];
                    if (sess.lastInterventionResult().budget_infeasible) budget_infeasible_cnt += 1;
                }
            } else {
                const all_oc = try p6n.evalCandidateHardNeedles(
                    allocator,
                    &sess,
                    &bpe,
                    suite.trials,
                    opts.p6_needle_max_new,
                    ck == .f0,
                    if (ck == .f0) 0.05 else 1.0,
                );
                defer allocator.free(all_oc);
                @memcpy(outcomes, all_oc);
            }

            const cand_pass = try allocator.alloc(bool, suite.trials.len);
            defer allocator.free(cand_pass);
            var cand_pref_ms: f64 = 0.0;
            var cand_dec_ms: f64 = 0.0;
            for (outcomes, 0..) |oc, i| {
                cand_pass[i] = oc.correct;
                cand_pref_ms += oc.prefill_ms;
                cand_dec_ms += oc.decode_ms;
            }
            const cand_inv: f64 = if (outcomes.len > 0) 1.0 / @as(f64, @floatFromInt(outcomes.len)) else 0.0;

            const sum = p6n.summarizeNeedleOutcomes(suite.trials, outcomes, native_pass);
            try printPhase6NeedleSummary(
                out,
                cell_label,
                sum,
                native_pass != null,
                budget_infeasible_cnt,
                cand_pref_ms * cand_inv,
                cand_dec_ms * cand_inv,
            );

            if (opts.ledger_out_path) |ledger_path| {
                const cand_line = try p6n.formatNeedleLedgerLineJson(allocator, .{
                    .partition = @tagName(opts.p6_partition),
                    .suite_sha256 = &suite.suite_sha256,
                    .prompt_len = opts.p6_needle_prompt_len,
                    .cell = cell_label,
                    .is_native = false,
                    .router_mode = @tagName(sess.config.sparse_router_mode),
                    .cache_policy = @tagName(sess.config.p5_cache_policy),
                    .kv_precision = @tagName(sess.config.recall_repr_mode),
                    .swa_window = sess.effectiveSwaWindow(),
                    .recall_k = if (ck == .f0) 0 else sess.effectiveSparseRecallK(),
                    .group_q = sess.effectivePrefillGroupQ(),
                    .subblock_count = sess.config.p6_router_subblock_count,
                    .shortlist_alpha = sess.config.p6_router_shortlist_alpha,
                    .turn_trigger_enabled = sess.config.p6_causal_turn_trigger_tokens.len > 0,
                    .sticky_gamma = sess.config.p6_router_sticky_gamma,
                    .sticky_beta = sess.config.p6_router_sticky_beta,
                    .xlayer_alpha = sess.config.p6_router_xlayer_alpha,
                    .prefill_route_q = sess.config.p6_prefill_route_q,
                    .seed = eff_seed,
                    .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                    .p7_fast_prefill = opts.p7_fast_prefill,
                    .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                    .p6_decode_router_refresh = opts.p6_decode_router_refresh,
                    .budget_infeasible = budget_infeasible_cnt,
                    .mean_prefill_ms = cand_pref_ms * cand_inv,
                    .mean_decode_ms = cand_dec_ms * cand_inv,
                }, sum, cand_pass, native_pass);
                defer allocator.free(cand_line);
                try p6o.appendPhase6LedgerLine(allocator, io, ledger_path, cand_line);
            }
        }
    }
}

fn verifyP6CapabilityTask(
    task: *const conversion.phase6_capability.Phase6CapabilityTask,
    raw_output: []const u8,
    expect_thinking: bool,
) conversion.phase6_capability.VerifyResult {
    const p6cap = conversion.phase6_capability;
    return switch (task.category) {
        .math => if (task.expected_rational) |rat|
            p6cap.verifyMathResponse(raw_output, rat, task.allow_fraction, expect_thinking)
        else
            p6cap.verifyCodeResponse(raw_output, task.expected_answer, expect_thinking),
        .code_reasoning => p6cap.verifyCodeResponse(raw_output, task.expected_answer, expect_thinking),
        .instruction_following => if (task.if_constraints) |spec|
            p6cap.verifyInstructionFollowingResponse(raw_output, spec, expect_thinking)
        else
            p6cap.verifyCodeResponse(raw_output, task.expected_answer, expect_thinking),
        .long_grounded_qa => if (task.expected_rational) |rat|
            p6cap.verifyMathResponse(raw_output, rat, task.allow_fraction, expect_thinking)
        else
            p6cap.verifyGroundedQaResponse(raw_output, task.expected_answer, expect_thinking),
    };
}

fn runPhase6CapabilityCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6cap = conversion.phase6_capability;
    const p6o = conversion.phase6_oracle;
    const p6s = conversion.phase6_stats;
    if (opts.native_hint8_rfrt_path == null and opts.phase2_rfrt_path == null) {
        return error.InvalidArguments;
    }
    if (opts.ledger_out_path) |ledger_path| {
        try p6o.validatePhase6LedgerPath(ledger_path);
    }

    const is_holdout = (opts.p6_partition == .holdout);
    var holdout_lock: ?conversion.phase6_lock.LoadedPhase6Lock = null;
    defer if (holdout_lock) |*lk| lk.deinit();
    if (is_holdout) {
        if (!opts.phase3_allow_confirmation) return error.InvalidArguments;
        if (opts.p7_cap_budget_mult != 1) return error.InvalidArguments;
        const lpath = opts.p6_lock_path orelse opts.phase5_promotion_lock_path orelse return error.InvalidArguments;
        holdout_lock = try conversion.phase6_lock.loadAndVerifyPhase6LockFile(allocator, io, lpath);
    }
    const budget_mult: usize = opts.p7_cap_budget_mult;

    var bpe = try loadBpeP6(allocator, io, opts.hf_dir);
    defer bpe.deinit();
    const turn_trig = try resolveP6TurnTriggerTokens(&bpe, opts.p6_turn_trigger);
    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokP6(&bpe, "<|im_end|>");
    const eff_swa: u32 = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else 512);
    const eff_seed: u64 = if (is_holdout) p6cap.DEFAULT_HOLDOUT_CAP_SEED else opts.seed;

    var suite = try p6cap.generatePhase6CapabilitySuite(allocator, .{ .bpe = &bpe }, .{
        .partition = opts.p6_partition,
        .seed = eff_seed,
        .thinking_mode = opts.p6_thinking_mode,
        .presence_penalty_milli = opts.p6_presence_penalty_milli,
        .tasks_per_category = opts.p6_cap_tasks,
        .long_qa_prompt_tokens = opts.p6_cap_long_qa_tokens,
        .swa_window = eff_swa,
        .block_size = 16,
        .pinned_sink_blocks = opts.p5_pin_sink_blocks,
    });
    defer suite.deinit(allocator);

    if (holdout_lock) |*lk| {
        const cb = &lk.spec.capability;
        const lm = &suite.lock_meta;
        if (!std.mem.eql(u8, lm.verifier_version, cb.verifier_version)) return error.LockBindingMismatch;
        if (!std.mem.eql(u8, @tagName(lm.thinking_mode), cb.thinking_mode)) return error.LockBindingMismatch;
        if (lm.presence_penalty_milli != cb.presence_penalty_milli) return error.LockBindingMismatch;
        if (!std.mem.eql(u8, &lm.task_set_sha256, &cb.task_set_sha256)) return error.LockBindingMismatch;
        if (lm.per_category_max_new_tokens[p6cap.CapabilityCategory.math.idx()] != cb.max_new_tokens_math) return error.LockBindingMismatch;
        if (lm.per_category_max_new_tokens[p6cap.CapabilityCategory.code_reasoning.idx()] != cb.max_new_tokens_code) return error.LockBindingMismatch;
        if (lm.per_category_max_new_tokens[p6cap.CapabilityCategory.instruction_following.idx()] != cb.max_new_tokens_if) return error.LockBindingMismatch;
        if (lm.per_category_max_new_tokens[p6cap.CapabilityCategory.long_grounded_qa.idx()] != cb.max_new_tokens_qa) return error.LockBindingMismatch;
    }

    const n_tasks = suite.tasks.len;
    const prompt_toks_all = try allocator.alloc([]u32, n_tasks);
    var pt_built: usize = 0;
    defer {
        for (prompt_toks_all[0..pt_built]) |pt| allocator.free(pt);
        allocator.free(prompt_toks_all);
    }
    var max_seq_need: usize = 0;
    for (suite.tasks, 0..) |t, ti| {
        var rendered = try p6cap.formatCapabilityPromptQwen38(allocator, t.prompt, opts.p6_thinking_mode);
        defer rendered.deinit(allocator);
        prompt_toks_all[ti] = try bpe.encodeWithSpans(allocator, rendered.text, rendered.prompt_spans, .{
            .add_bos = false,
            .add_eos = false,
        });
        pt_built += 1;
        max_seq_need = @max(max_seq_need, prompt_toks_all[ti].len + t.max_new_tokens * budget_mult + 64);
    }

    try out.print(
        "[P6-CAP] Suite partition={s} thinking={s} tasks={d} presence_pen_milli={d} budget_mult={d} sha={s}\n",
        .{ @tagName(opts.p6_partition), @tagName(opts.p6_thinking_mode), n_tasks, opts.p6_presence_penalty_milli, budget_mult, suite.lock_meta.task_set_sha256[0..16] },
    );

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const expect_thinking = opts.p6_thinking_mode.enableThinkingFlag();
    var nat_telem: ?[]p6cap.TaskRunTelemetry = null;
    defer if (nat_telem) |nt| allocator.free(nt);
    var cand_telem: ?[]p6cap.TaskRunTelemetry = null;
    defer if (cand_telem) |ct| allocator.free(ct);

    // 1. Native evaluation (when `--native-hint8-rfrt` is provided)
    if (opts.native_hint8_rfrt_path) |npath| {
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, npath, .{
            .verify_checksum = false,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = false,
        });
        defer loaded.deinit();

        const pref_chunk: usize = if (opts.phase4_native_prefill_chunk > 0) opts.phase4_native_prefill_chunk else 256;
        if (holdout_lock) |*lk| {
            const expected_comp = if (opts.phase4_native_kv_i8) lk.spec.native_i8 else lk.spec.native_f32;
            if (opts.phase4_native_prefill_chunk == 0 or pref_chunk != expected_comp.prefill_chunk) {
                return error.LockBindingMismatch;
            }
        }
        var nsess = try qwen38.Qwen38MetalSession.init(allocator, &device, &kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
            .max_seq = @max(opts.phase2_max_context, max_seq_need),
            .max_prefill_chunk = pref_chunk,
            .kv_precision = if (opts.phase4_native_kv_i8) .i8 else .f32,
            .use_wy_prefill = true,
            .max_verify_tokens = 1,
        });
        defer nsess.deinit();

        const outcomes = try allocator.alloc(p6cap.TaskRunTelemetry, n_tasks);
        nat_telem = outcomes;
        for (suite.tasks, prompt_toks_all, 0..) |t, pt, ti| {
            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
            const eff_max_new = t.max_new_tokens * budget_mult;
            const gen = try allocator.alloc(u32, eff_max_new);
            defer allocator.free(gen);

            nsess.reset();
            var lg = try nsess.prefill(pt);
            var n_gen: usize = 0;
            var hit_eos = false;
            var hit_im_end = false;
            for (0..eff_max_new) |s| {
                const tok = try p6cap.greedyArgmaxWithPresencePenalty(lg, gen[0..n_gen], opts.p6_presence_penalty_milli);
                const is_im_end = (im_end_opt != null and tok == im_end_opt.?);
                const is_eos = (eos_opt != null and tok == eos_opt.?);
                if (is_im_end or is_eos) {
                    hit_im_end = is_im_end;
                    hit_eos = is_eos;
                    break;
                }
                gen[s] = tok;
                n_gen = s + 1;
                if (s + 1 < eff_max_new) lg = try nsess.decodeStep(tok);
            }
            const hit_stop = hit_im_end or hit_eos;
            const trunc_at_budget = (!hit_stop and n_gen >= eff_max_new);
            const decoded = try bpe.decode(allocator, gen[0..n_gen]);
            defer allocator.free(decoded);
            const vr = verifyP6CapabilityTask(&t, decoded, expect_thinking);
            outcomes[ti] = .{
                .task_id = t.task_id,
                .category = t.category,
                .passed = vr.passed,
                .status = vr.status,
                .thinking_tokens = vr.thinking_chars / 4,
                .answer_tokens = vr.answer_chars / 4,
                .total_emitted_tokens = n_gen,
                .hit_stop_token = hit_stop,
                .truncated_at_budget = trunc_at_budget,
                .stop_reason = p6cap.classifyStopReason(hit_im_end, hit_eos, trunc_at_budget, vr.status),
            };
        }
        const band = p6cap.evaluateNativeCalibrationBand(outcomes, .{});
        try out.print("  [Native] all_in_band={}\n", .{band.all_categories_in_band});
        for (band.per_category) |cb| {
            try out.print(
                "    {s: <22} {d}/{d} ({d:.1}%) trunc={d:.1}% in_band={}\n",
                .{ @tagName(cb.category), cb.passed, cb.total, cb.accuracy * 100.0, cb.truncation_rate * 100.0, cb.in_band },
            );
        }
        out.flush() catch {};

        if (opts.ledger_out_path) |ledger_path| {
            const nat_line = try p6cap.formatCapabilityLedgerLineJson(allocator, .{
                .partition = @tagName(opts.p6_partition),
                .thinking_mode = @tagName(opts.p6_thinking_mode),
                .task_set_sha256 = &suite.lock_meta.task_set_sha256,
                .presence_penalty_milli = opts.p6_presence_penalty_milli,
                .long_qa_prompt_tokens = opts.p6_cap_long_qa_tokens,
                .model_role = if (opts.phase4_native_kv_i8) "native_i8" else "native_f32",
                .is_native = true,
                .router_mode = "native",
                .cache_policy = "native",
                .kv_precision = if (opts.phase4_native_kv_i8) "i8" else "f32",
                .swa_window = 0,
                .recall_k = 0,
                .group_q = 0,
                .prefill_route_q = 0,
                .sticky_beta = 0.0,
                .xlayer_alpha = 0.0,
                .native_prefill_chunk = pref_chunk,
                .budget_multiplier = opts.p7_cap_budget_mult,
            }, outcomes, null);
            defer allocator.free(nat_line);
            try p6o.appendPhase6LedgerLine(allocator, io, ledger_path, nat_line);
        }
    }

    // 2. Candidate PHOTON evaluation (when `--phase2-rfrt` is provided)
    if (opts.phase2_rfrt_path) |ppath| {
        var weights = try loadPhotonWeightsP6(allocator, io, &device, ppath);
        defer weights.deinit();

        const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 32;
        var sess = try metal.MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_kernels, &weights, .{
            .mode = .rec_gen,
            .max_context_tokens = @max(opts.phase2_max_context, max_seq_need),
            .local_swa_window_override = eff_swa,
            .sparse_recall_top_k_override = eff_k,
            .sparse_router_mode = opts.phase3_router_mode,
            .router_refresh_interval = opts.phase3_router_refresh,
            .router_seed = eff_seed,
            .one_softmax_bg_mode = opts.phase2_one_softmax_bg,
            .bg_adaptive_top_m = opts.phase4_bg_top_m,
            .recall_repr_mode = opts.phase4_recall_repr,
            .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
            .compressed_kv_miss_policy = opts.p5_miss_policy,
            .phase5_prefill_mode = opts.p5_prefill_mode,
            .prefill_group_q = opts.p5_group_q,
            .p5_router_mode = opts.p5_router_mode,
            .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
            .p5_cache_policy = opts.p5_cache_policy,
            .p6_router_subblock_count = opts.p6_router_subblock_count,
            .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
            .p6_router_submodular_tau = opts.p6_router_submodular_tau,
            .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
            .p6_router_k_min = opts.p6_router_k_min,
            .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
            .p6_causal_turn_trigger_tokens = turn_trig.slice(),
            .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
            .p6_router_sticky_beta = opts.p6_router_sticky_beta,
            .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
            .p6_prefill_route_q = opts.p6_prefill_route_q,
            .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
            .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
            .p6_sticky_resident_only = opts.p6_sticky_resident_only,
            .p6_retention_policy = opts.p6_retention_policy,
            .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
            .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
            .p7_fast_prefill = opts.p7_fast_prefill,
            .p6_bg_expand_budget = opts.p6_bg_expand_budget,
            .p6_decode_router_refresh = opts.p6_decode_router_refresh,
            .use_fused_hint8_decode = opts.phase3_fused_hint8,
            .ignore_eos = true,
        });
        defer sess.deinit();

        if (holdout_lock) |*lk| {
            try verifyHoldoutOperatingPointBinding(&lk.spec.op, &sess);
        }

        const outcomes = try allocator.alloc(p6cap.TaskRunTelemetry, n_tasks);
        cand_telem = outcomes;
        for (suite.tasks, prompt_toks_all, 0..) |t, pt, ti| {
            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
            const eff_max_new = t.max_new_tokens * budget_mult;
            const gen = try allocator.alloc(u32, eff_max_new);
            defer allocator.free(gen);

            try sess.reset();
            try sess.prefill(pt);
            _ = sess.releaseLowerEncoders();
            const lower_enc_before = sess.gpu_stats.lower_encoder_decode_dispatches;
            var n_gen: usize = 0;
            var hit_eos = false;
            var hit_im_end = false;
            for (0..eff_max_new) |s| {
                const tok = try p6cap.greedyArgmaxWithPresencePenalty(try sess.nextLogits(), gen[0..n_gen], opts.p6_presence_penalty_milli);
                const is_im_end = (im_end_opt != null and tok == im_end_opt.?);
                const is_eos = (eos_opt != null and tok == eos_opt.?);
                if (is_im_end or is_eos) {
                    hit_im_end = is_im_end;
                    hit_eos = is_eos;
                    break;
                }
                gen[s] = tok;
                n_gen = s + 1;
                if (s + 1 < eff_max_new) _ = try sess.stepForcedToken(tok);
            }
            if (sess.gpu_stats.lower_encoder_decode_dispatches != lower_enc_before) {
                return error.LowerEncoderDispatchedInDecode;
            }
            const hit_stop = hit_im_end or hit_eos;
            const trunc_at_budget = (!hit_stop and n_gen >= eff_max_new);
            const decoded = try bpe.decode(allocator, gen[0..n_gen]);
            defer allocator.free(decoded);
            const vr = verifyP6CapabilityTask(&t, decoded, expect_thinking);
            outcomes[ti] = .{
                .task_id = t.task_id,
                .category = t.category,
                .passed = vr.passed,
                .status = vr.status,
                .thinking_tokens = vr.thinking_chars / 4,
                .answer_tokens = vr.answer_chars / 4,
                .total_emitted_tokens = n_gen,
                .hit_stop_token = hit_stop,
                .truncated_at_budget = trunc_at_budget,
                .stop_reason = p6cap.classifyStopReason(hit_im_end, hit_eos, trunc_at_budget, vr.status),
            };
        }
        var c_pass: usize = 0;
        for (outcomes) |oc| {
            if (oc.passed) c_pass += 1;
        }
        const cp = try p6s.clopperPearson95Ci(c_pass, n_tasks);
        const c_band = p6cap.evaluateNativeCalibrationBand(outcomes, .{});
        try out.print("  [Candidate] overall={d}/{d} ({d:.1}% CP95=[{d:.1}%,{d:.1}%])\n", .{ c_pass, n_tasks, cp.rate * 100.0, cp.ci_lo * 100.0, cp.ci_hi * 100.0 });
        for (c_band.per_category) |cb| {
            try out.print(
                "    {s: <22} {d}/{d} ({d:.1}%) trunc={d:.1}%\n",
                .{ @tagName(cb.category), cb.passed, cb.total, cb.accuracy * 100.0, cb.truncation_rate * 100.0 },
            );
        }
        out.flush() catch {};

        if (opts.ledger_out_path) |ledger_path| {
            const cand_line = try p6cap.formatCapabilityLedgerLineJson(allocator, .{
                .partition = @tagName(opts.p6_partition),
                .thinking_mode = @tagName(opts.p6_thinking_mode),
                .task_set_sha256 = &suite.lock_meta.task_set_sha256,
                .presence_penalty_milli = opts.p6_presence_penalty_milli,
                .long_qa_prompt_tokens = opts.p6_cap_long_qa_tokens,
                .model_role = "candidate",
                .is_native = false,
                .router_mode = @tagName(sess.config.sparse_router_mode),
                .cache_policy = @tagName(sess.config.p5_cache_policy),
                .kv_precision = @tagName(sess.config.recall_repr_mode),
                .swa_window = sess.effectiveSwaWindow(),
                .recall_k = sess.effectiveSparseRecallK(),
                .group_q = sess.effectivePrefillGroupQ(),
                .prefill_route_q = sess.config.p6_prefill_route_q,
                .sticky_beta = sess.config.p6_router_sticky_beta,
                .xlayer_alpha = sess.config.p6_router_xlayer_alpha,
                .native_prefill_chunk = 0,
                .budget_multiplier = opts.p7_cap_budget_mult,
                .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
                .p7_fast_prefill = opts.p7_fast_prefill,
                .p6_bg_expand_budget = opts.p6_bg_expand_budget,
                .p6_decode_router_refresh = opts.p6_decode_router_refresh,
            }, outcomes, nat_telem);
            defer allocator.free(cand_line);
            try p6o.appendPhase6LedgerLine(allocator, io, ledger_path, cand_line);
        }
    }

    if (nat_telem != null and cand_telem != null) {
        var n11: usize = 0;
        var n10: usize = 0;
        var n01: usize = 0;
        var n00: usize = 0;
        for (nat_telem.?, cand_telem.?) |nt, ct| {
            if (nt.passed and ct.passed) {
                n11 += 1;
            } else if (nt.passed and !ct.passed) {
                n10 += 1;
            } else if (!nt.passed and ct.passed) {
                n01 += 1;
            } else {
                n00 += 1;
            }
        }
        const mc = p6s.exactMcNemarTest(n01, n10);
        const nw = try p6s.newcombePairedDiff95Ci(n11, n01, n10, n00);
        try out.print(
            "  [Paired] (both={d}, cand_only={d}, nat_only={d}, fail={d}) diff={d:.2}pp Newcombe95=[{d:.2},{d:.2}]pp McNemar_p2={d:.4}\n",
            .{ n11, n01, n10, n00, nw.diff_pp, nw.ci95_lo_pp, nw.ci95_hi_pp, mc.p_value_two_sided },
        );
    }
}

fn runPhase6G4StreamProfileCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6o = conversion.phase6_oracle;
    const ledger_path = opts.ledger_out_path orelse p6o.DEFAULT_PHASE6_LEDGER_PATH;
    try p6o.validatePhase6LedgerPath(ledger_path);
    const rfrt_path = opts.phase2_rfrt_path orelse return error.InvalidArguments;

    // Strictly development-only (holdout forbidden).
    const loaded = try loadDevWindowsTokensP6(allocator, io, opts, false);
    defer {
        for (loaded.tokens_owned) |w| allocator.free(w);
        allocator.free(loaded.tokens_owned);
    }

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var weights = try loadPhotonWeightsP6(allocator, io, &device, rfrt_path);
    defer weights.deinit();

    const eff_swa: u32 = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else 512);
    const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 32;
    const eff_max_ctx: usize = @max(opts.phase2_max_context, loaded.prompt_len + 128);
    const turn_trig = try resolveP6TurnTriggerTokensFromOpts(allocator, io, opts);

    const sess_cfg = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = eff_max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = eff_k,
        .local_swa_window_override = eff_swa,
        .one_softmax_bg_mode = opts.phase2_one_softmax_bg,
        .bg_log_w_bias = opts.phase3_bg_log_w_bias,
        .bg_adaptive_top_m = opts.phase4_bg_top_m,
        .sparse_router_mode = opts.phase3_router_mode,
        .router_refresh_interval = opts.phase3_router_refresh,
        .router_inv_temp = opts.phase3_router_inv_temp,
        .router_hybrid_alpha = opts.phase3_router_hybrid_alpha,
        .router_min_layer_frac = opts.phase3_router_min_layer_frac,
        .use_fused_hint8_decode = opts.phase3_fused_hint8,
        .recall_repr_mode = opts.phase4_recall_repr,
        .recall_halo_blocks = opts.phase4_halo_blocks,
        .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
        .phase5_prefill_mode = opts.p5_prefill_mode,
        .prefill_group_q = opts.p5_group_q,
        .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
        .p5_router_mode = opts.p5_router_mode,
        .p5_cache_policy = opts.p5_cache_policy,
        .compressed_kv_miss_policy = opts.p5_miss_policy,
        .p6_router_subblock_count = opts.p6_router_subblock_count,
        .p6_router_shortlist_alpha = opts.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = opts.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = opts.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = opts.p6_router_k_min,
        .p6_router_evicted_slack_bias = opts.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = turn_trig.slice(),
        .p6_router_sticky_gamma = opts.p6_router_sticky_gamma,
        .p6_router_sticky_beta = opts.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = opts.p6_router_xlayer_alpha,
        .p6_prefill_route_q = opts.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = opts.p6_ablation.shortlistResidentBackfill(),
        .p6_norm_resident_only = opts.p6_ablation.normResidentOnly(),
        .p6_sticky_resident_only = opts.p6_sticky_resident_only,
        .p6_retention_policy = opts.p6_retention_policy,
        .p7_sdpa_opt_stage = opts.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = opts.p7_profile_prefill_stages,
        .p7_fast_prefill = opts.p7_fast_prefill,
        .p6_bg_expand_budget = opts.p6_bg_expand_budget,
        .p6_decode_router_refresh = opts.p6_decode_router_refresh,
    };

    var sess = try metal.MetalSession.initWithInt8Kernels(allocator, &device, &kernels, &int8_kernels, &weights, sess_cfg);
    defer sess.deinit();

    try out.print(
        "[P6-G4-STREAM] Profiling {d} dev window(s) (suite={s}, prompt={d}, Q={d}, route_q={d}, W={d}, K={d}, cap={d} MiB)\n",
        .{ loaded.tokens_owned.len, opts.phase4_suite_name, loaded.prompt_len, opts.p5_group_q, opts.p6_prefill_route_q, eff_swa, eff_k, opts.phase4_kv_cap_mib },
    );

    const StreamMode = enum { monolithic, chunk_512, chunk_1024, append_4turn };
    const modes = [_]StreamMode{ .monolithic, .chunk_512, .chunk_1024, .append_4turn };

    for (loaded.tokens_owned, 0..) |w_toks, wi| {
        const prompt = w_toks[0..loaded.prompt_len];
        var ref_logits: ?[]f32 = null;
        defer if (ref_logits) |rl| allocator.free(rl);

        for (modes) |sm| {
            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            try sess.reset();
            sess.prefill_profile.reset();

            var rec = try metal.memory_telemetry.MemoryTelemetryRecorder.init(allocator, &device, 25);
            defer rec.deinit();
            rec.bindPhotonObjects(&weights, &sess);
            rec.setWindowIndex(@intCast(wi));
            rec.markRuntimeScopeStart();
            sess.attachMemoryHook(rec.asPhaseHook());
            defer sess.attachMemoryHook(null);

            const t0 = metal.profiler.hostTimeNs();
            switch (sm) {
                .monolithic => try sess.prefill(prompt),
                .chunk_512 => {
                    try sess.beginChunkedPrefill(prompt, null, 0, null);
                    while (!(try sess.stepPrefillChunk(512))) {}
                },
                .chunk_1024 => {
                    try sess.beginChunkedPrefill(prompt, null, 0, null);
                    while (!(try sess.stepPrefillChunk(1024))) {}
                },
                .append_4turn => {
                    // Non-aligned 4-turn cuts exercising mid-tile & mid-subgroup continuations at 27B.
                    const q1 = @min(prompt.len, (prompt.len / 4) + 13);
                    const q2 = @min(prompt.len, (prompt.len / 2) + 7);
                    const q3 = @min(prompt.len, ((3 * prompt.len) / 4) + 19);
                    try sess.prefill(prompt[0..q1]);
                    if (q2 > q1) try sess.appendTokens(prompt[q1..q2]);
                    if (q3 > q2) try sess.appendTokens(prompt[q2..q3]);
                    if (prompt.len > q3) try sess.appendTokens(prompt[q3..prompt.len]);
                },
            }
            const wall_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;
            const cur_logits = try sess.nextLogits();

            var max_abs_diff: f64 = 0.0;
            var kl_vs_mono: f64 = 0.0;
            var top1_match: bool = true;
            if (sm == .monolithic) {
                ref_logits = try allocator.dupe(f32, cur_logits);
            } else if (ref_logits) |rl| {
                const dm = try conversion.phase5_recgen.computeExactStableKlAndNll(rl, cur_logits, 0);
                max_abs_diff = dm.max_abs_logit_diff;
                kl_vs_mono = dm.kl_hier_rec;
                top1_match = dm.top1_agree;
            }

            const prof = sess.prefillProfile();
            const msum = try rec.finishAndSummarize();
            const gib: f64 = 1024.0 * 1024.0 * 1024.0;
            try out.print(
                "  w{d} {s: <12} wall={d:.1}ms cbs={d} waits={d} roll_sync={d} rt_sync={d} max_logit_diff={e:.3} kl={e:.3} top1={} peak_phys={d:.2}GiB peak_drv={d:.2}GiB\n",
                .{
                    wi,
                    @tagName(sm),
                    wall_ms,
                    prof.command_buffers_submitted,
                    prof.gpu_sync_waits,
                    prof.encoder_rollover_syncs,
                    prof.routing_readback_syncs,
                    max_abs_diff,
                    kl_vs_mono,
                    top1_match,
                    @as(f64, @floatFromInt(msum.m_peak_runtime_phys_bytes)) / gib,
                    @as(f64, @floatFromInt(msum.m_driver_runtime_peak_bytes)) / gib,
                },
            );

            var line_buf: std.ArrayList(u8) = .empty;
            defer line_buf.deinit(allocator);
            try line_buf.print(
                allocator,
                "{{\"record_type\":\"p6_g4_stream_profile\",\"run_id\":\"{s}\",\"suite\":\"{s}\",\"window_idx\":{d},\"prompt_len\":{d},\"mode\":\"{s}\",\"group_q\":{d},\"prefill_route_q\":{d}",
                .{ opts.phase2_run_id, opts.phase4_suite_name, wi, loaded.prompt_len, @tagName(sm), opts.p5_group_q, opts.p6_prefill_route_q },
            );
            try line_buf.print(
                allocator,
                ",\"wall_ms\":{d:.2},\"command_buffers\":{d},\"gpu_sync_waits\":{d},\"encoder_rollover_syncs\":{d},\"routing_readback_syncs\":{d},\"max_abs_logit_diff\":{e:.6},\"kl_vs_mono\":{e:.6},\"top1_match\":{}",
                .{ wall_ms, prof.command_buffers_submitted, prof.gpu_sync_waits, prof.encoder_rollover_syncs, prof.routing_readback_syncs, max_abs_diff, kl_vs_mono, top1_match },
            );
            try line_buf.print(
                allocator,
                ",\"m_peak_runtime_phys_bytes\":{d},\"m_driver_runtime_peak_bytes\":{d},\"m_tracked_runtime_peak_allocated_bytes\":{d},\"mem_summary\":",
                .{ msum.m_peak_runtime_phys_bytes, msum.m_driver_runtime_peak_bytes, msum.m_tracked_runtime_peak_allocated_bytes },
            );
            try msum.appendJson(&line_buf, allocator);
            try line_buf.append(allocator, '}');
            try p6o.appendPhase6LedgerLine(allocator, io, ledger_path, line_buf.items);
        }
    }
}

fn runPhase6LockVerifyCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6l = conversion.phase6_lock;
    const lpath = opts.p6_lock_path orelse opts.phase5_promotion_lock_path orelse return error.InvalidArguments;
    if (opts.p6_strict_v3) {
        var lock = try p6l.loadAndVerifyPhase6LockFile(allocator, io, lpath);
        defer lock.deinit();
        try out.print(
            "[P6-LOCK-V3] VERIFIED v{d}: path={s} canonical_sha256={s} strict_causal={} suites={d}\n",
            .{ lock.schema_version, lpath, lock.canonical_sha256[0..64], lock.spec.op.strict_causal_invariance, lock.spec.required_suites.len },
        );
    } else {
        var audited = try p6l.loadHistoricalLockFileForAudit(allocator, io, lpath);
        defer audited.deinit();
        switch (audited) {
            .current_v3 => |lock| {
                try out.print(
                    "[P6-LOCK-AUDIT] VERIFIED v{d}: path={s} canonical_sha256={s} strict_causal={} suites={d}\n",
                    .{ lock.schema_version, lpath, lock.canonical_sha256[0..64], lock.spec.op.strict_causal_invariance, lock.spec.required_suites.len },
                );
            },
            .historical_v1_or_v2 => |hist| {
                const hist_ver: u32 = if (hist.is_historical_v1) 1 else 2;
                try out.print(
                    "[P6-LOCK-AUDIT] VERIFIED historical v{d} (read-only; rejected for Phase VI confirmation): path={s} canonical_sha256={s}\n",
                    .{ hist_ver, lpath, hist.canonical_sha256[0..64] },
                );
            },
        }
    }
}

/// Phase VII G6 fail-closed lock & ledger verifier (`phase7-lock-verify` / `--phase6-mode phase7_lock_verify`).
fn runPhase7LockVerifyCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p7l = conversion.phase7_lock;
    const lpath = opts.p6_lock_path orelse opts.phase5_promotion_lock_path orelse return error.InvalidArguments;
    var loaded = try p7l.loadAndVerifyPhase7LockFile(allocator, io, lpath);
    defer loaded.deinit();
    try out.print(
        "[P7-LOCK-VERIFY] VERIFIED {s} (v{d}): path={s} op={s} canonical_sha256={s} suites={d} run_id={s}\n",
        .{
            p7l.PHASE7_LOCK_SCHEMA,
            loaded.schema_version,
            lpath,
            loaded.spec.operating_point_name,
            loaded.canonical_sha256[0..64],
            loaded.spec.required_suites.len,
            loaded.spec.stopping_rules.expected_run_id,
        },
    );
    if (opts.ledger_out_path) |ledger_path| {
        const ledger_bytes = try Io.Dir.cwd().readFileAlloc(io, ledger_path, allocator, .unlimited);
        defer allocator.free(ledger_bytes);
        const sum = try p7l.verifyPhase7LedgerAgainstLock(allocator, &loaded, ledger_bytes);
        try out.print(
            "[P7-LEDGER-VERIFY] VERIFIED append-only chain: path={s} rows={d} chain_sha256={s}\n",
            .{ ledger_path, sum.row_count, sum.final_chain_sha256[0..64] },
        );
    }
}

/// Pure metadata/hash seal entrypoint (`--phase6-mode lock_v3_generate`):
/// emits canonical SHA-256-sealed Phase VI Lock v3 (`phase6_promotion_lock.json`) and immediately
/// re-verifies round-trip via `loadAndVerifyPhase6LockFile`. NEVER evaluates or prints holdout text!
fn runPhase6LockGenerateCli(
    allocator: std.mem.Allocator,
    io: Io,
    opts: CliOptions,
    out: *Io.Writer,
) !void {
    const p6l = conversion.phase6_lock;
    const p6n = conversion.phase6_needles;
    const p6cap = conversion.phase6_capability;
    const p5l = conversion.phase5_lock;

    const out_lock_path = opts.p5_lock_out_path orelse opts.p6_lock_path orelse return error.InvalidArguments;
    try p6l.validatePhase6LedgerPath(out_lock_path);
    const holdout_man_path = opts.phase4_manifest_path orelse return error.InvalidArguments;
    const sources_man_path = opts.p5_source_manifest_path orelse return error.InvalidArguments;
    const bin_path = opts.p5_binary_path orelse return error.InvalidArguments;
    const nat_rfrt_path = opts.native_hint8_rfrt_path orelse return error.InvalidArguments;
    const cand_rfrt_path = opts.phase2_rfrt_path orelse return error.InvalidArguments;
    const expected_ledger_path = opts.ledger_out_path orelse return error.InvalidArguments;
    try p6l.validatePhase6LedgerPath(expected_ledger_path);
    if (opts.phase4_native_prefill_chunk == 0) return error.InvalidArguments;
    if (opts.phase4_eval_limit != 0 or opts.phase4_per_domain_limit != 0) {
        return error.ConfirmationSubsetForbidden;
    }

    const bin_sha = try conversion.phase3_eval.hashFileHex(allocator, io, bin_path);
    const source_sha = try conversion.phase3_eval.hashFileHex(allocator, io, sources_man_path);
    const nat_id = try p5l.computeRfrtIdentity(allocator, io, nat_rfrt_path);
    const cand_id = try p5l.computeRfrtIdentity(allocator, io, cand_rfrt_path);

    const tok_path = if (opts.tokenizer_json_path) |tp|
        try allocator.dupe(u8, tp)
    else
        try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{opts.hf_dir});
    defer allocator.free(tok_path);
    const tok_cfg_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{opts.hf_dir});
    defer allocator.free(tok_cfg_path);
    const chat_tpl_path = if (opts.p5_chat_template_path) |cp|
        try allocator.dupe(u8, cp)
    else
        try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{opts.hf_dir});
    defer allocator.free(chat_tpl_path);

    const tok_sha = try conversion.phase3_eval.hashFileHex(allocator, io, tok_path);
    const tok_cfg_sha = try conversion.phase3_eval.hashFileHex(allocator, io, tok_cfg_path);
    const chat_tpl_sha = try conversion.phase3_eval.hashFileHex(allocator, io, chat_tpl_path);

    // 1. Parse required suites CSV and compute verified Schema v4 holdout suite lock entries.
    const suites_csv = opts.p5_required_suites_csv orelse "1k,4k,16k,32k,64k,128k";
    var suite_names: std.ArrayList([]const u8) = .empty;
    defer suite_names.deinit(allocator);
    var sit = std.mem.splitScalar(u8, suites_csv, ',');
    while (sit.next()) |raw_s| {
        const trimmed = std.mem.trim(u8, raw_s, " \t\r\n");
        if (trimmed.len > 0) try suite_names.append(allocator, trimmed);
    }
    if (suite_names.items.len == 0) return error.EmptySuiteBinding;

    var holdout_data = try p6l.computePhase6HoldoutSuiteLockEntries(
        allocator,
        io,
        holdout_man_path,
        suite_names.items,
        opts.phase5_include_assistant_eos,
        p6l.DEFAULT_NATIVE_F32_MAX_PROMPT_LEN,
    );
    defer holdout_data.deinit(allocator);

    // 2. Load tokenizer and compute holdout capability & hard-needle bindings purely in-memory.
    var bpe = try loadBpeP6(allocator, io, opts.hf_dir);
    defer bpe.deinit();
    const turn_trig = try resolveP6TurnTriggerTokens(&bpe, opts.p6_turn_trigger);
    const turn_trig_csv = try p6l.formatCanonicalTokenIdsCsv(allocator, turn_trig.slice());
    defer allocator.free(turn_trig_csv);

    const eff_swa: u32 = opts.p5_swa_w orelse (if (opts.swa_window_explicit) opts.swa_window else 512);
    const eff_k: u32 = if (opts.sparse_recall_k_explicit) opts.sparse_recall_k else 32;

    const cap_tasks_per_cat: usize = if (opts.p6_cap_tasks > 0)
        opts.p6_cap_tasks
    else
        p6cap.TASKS_PER_CATEGORY;
    var cap_suite = try p6cap.generatePhase6CapabilitySuite(allocator, .{ .bpe = &bpe }, .{
        .partition = .holdout,
        .seed = p6cap.DEFAULT_HOLDOUT_CAP_SEED,
        .thinking_mode = opts.p6_thinking_mode,
        .presence_penalty_milli = opts.p6_presence_penalty_milli,
        .tasks_per_category = cap_tasks_per_cat,
        .long_qa_prompt_tokens = opts.p6_cap_long_qa_tokens,
        .swa_window = eff_swa,
        .block_size = 16,
        .pinned_sink_blocks = opts.p5_pin_sink_blocks,
    });
    defer cap_suite.deinit(allocator);
    const cap_lm = cap_suite.lock_meta;

    var needle_opts = opts;
    if (!opts.phase4_suite_name_explicit) {
        needle_opts.phase4_suite_name = if (opts.p6_needle_prompt_len <= 16384)
            "16k"
        else if (opts.p6_needle_prompt_len <= 32768)
            "32k"
        else if (opts.p6_needle_prompt_len <= 65536)
            "64k"
        else
            "128k";
        needle_opts.phase4_suite_name_explicit = true;
    }
    const needle_loaded = try loadDevWindowsTokensP6(allocator, io, needle_opts, true);
    defer {
        for (needle_loaded.tokens_owned) |w| allocator.free(w);
        allocator.free(needle_loaded.tokens_owned);
    }
    const haystacks = try allocator.alloc(p6n.HaystackSourceDoc, needle_loaded.tokens_owned.len);
    defer {
        for (haystacks) |h| allocator.free(h.source_group_id);
        allocator.free(haystacks);
    }
    for (needle_loaded.tokens_owned, 0..) |w, i| {
        haystacks[i] = .{
            .source_group_id = try std.fmt.allocPrint(allocator, "haystack_doc_{d}", .{i}),
            .domain = .fineweb_edu,
            .tokens = w,
        };
    }
    var needle_suite = try p6n.generateHardNeedleSuite(allocator, .{ .bpe = &bpe }, haystacks, .{
        .partition = .holdout,
        .seed = p6n.DEFAULT_HOLDOUT_SEED,
        .prompt_len = opts.p6_needle_prompt_len,
        .num_trials = opts.p6_needle_trials,
        .swa_window = eff_swa,
        .block_size = 16,
        .pinned_sink_blocks = opts.p5_pin_sink_blocks,
        .queries_per_prefix = opts.p6_needle_queries_per_prefix,
        .enforce_min_trials = true,
    });
    defer needle_suite.deinit(allocator);

    // 3. Assemble 49-field OperatingPointLockV3 & both Native comparator bindings.
    const eff_miss = p5l.resolveEffectiveMissPolicyName(
        opts.p5_prefill_mode,
        opts.p5_router_mode,
        opts.p5_cache_policy,
        opts.p5_miss_policy,
    );
    const eff_mass_milli = try p5l.encodeAdaptiveMassThresholdMilli(opts.p5_adaptive_mass_thresh);
    const eff_adaptive_policy = if (opts.p5_adaptive_k_max == 0 and opts.p5_adaptive_k_min == 0 and eff_mass_milli == 0)
        p5l.ADAPTIVE_POLICY_FIXED
    else
        try p5l.resolveAdaptivePolicyName(@tagName(opts.p5_router_mode), opts.p5_adaptive_k_min, opts.p5_adaptive_k_max, eff_mass_milli);

    const sketch_cfg = if (opts.phase3_router_mode == .p6_g2b_ckv_i8)
        try std.fmt.allocPrint(
            allocator,
            "sb={d},alpha={d},tau={d},kmin={d},acov={d},slack={d}",
            .{
                opts.p6_router_subblock_count,
                opts.p6_router_shortlist_alpha,
                try p6l.roundMilliStrict(opts.p6_router_submodular_tau),
                opts.p6_router_k_min,
                try p6l.roundMilliStrict(opts.p6_router_adaptive_cov_thresh),
                try p6l.roundMilliStrict(opts.p6_router_evicted_slack_bias),
            },
        )
    else
        try allocator.dupe(u8, "none");
    defer allocator.free(sketch_cfg);
    const sketch_ver: []const u8 = if (opts.phase3_router_mode == .p6_g2b_ckv_i8) "p6_g2b_ckv_i8_v1" else "none";

    const nat_chunk_u32 = std.math.cast(u32, opts.phase4_native_prefill_chunk) orelse return error.InvalidArguments;
    const eff_meas_mode: []const u8 = if (std.mem.eql(u8, opts.p5_measurement_mode, "direct_monotonic"))
        "isolated_gpu_lock"
    else
        opts.p5_measurement_mode;
    const spec = p6l.Phase6PromotionLockSpec{
        .build_git_sha = opts.p5_build_git_sha,
        .build_flags = if (opts.p5_build_flags.len > 0) opts.p5_build_flags else "-Doptimize=ReleaseFast",
        .binary_sha256 = bin_sha,
        .native_rfrt_full_sha256 = nat_id.full_sha256,
        .native_rfrt_manifest_sha256 = nat_id.manifest_sha256,
        .candidate_rfrt_full_sha256 = cand_id.full_sha256,
        .candidate_rfrt_manifest_sha256 = cand_id.manifest_sha256,
        .tokenizer_sha256 = tok_sha,
        .tokenizer_config_sha256 = tok_cfg_sha,
        .chat_template_sha256 = chat_tpl_sha,
        .chat_format_version = conversion.phase5_corpus.QWEN38_CHAT_FORMAT_VERSION,
        .include_assistant_eos = opts.phase5_include_assistant_eos,
        .dev_selection_criterion = if (opts.p5_dev_criterion.len > 0) opts.p5_dev_criterion else "phase6_dev_op_p6_bal",
        .source_manifest_sha256 = source_sha,
        .holdout_manifest_sha256 = holdout_data.holdout_manifest_sha256,
        .tokens_bin_sha256 = holdout_data.tokens_bin_sha256,
        .role_masks_bin_sha256 = holdout_data.role_masks_bin_sha256,
        .native_f32 = .{ .kv_precision = "f32", .prefill_chunk = nat_chunk_u32 },
        .native_i8 = .{ .kv_precision = "i8", .prefill_chunk = nat_chunk_u32 },
        .capability = .{
            .verifier_version = cap_lm.verifier_version,
            .thinking_mode = @tagName(cap_lm.thinking_mode),
            .presence_penalty_milli = cap_lm.presence_penalty_milli,
            .max_new_tokens_math = @intCast(cap_lm.per_category_max_new_tokens[p6cap.CapabilityCategory.math.idx()]),
            .max_new_tokens_code = @intCast(cap_lm.per_category_max_new_tokens[p6cap.CapabilityCategory.code_reasoning.idx()]),
            .max_new_tokens_if = @intCast(cap_lm.per_category_max_new_tokens[p6cap.CapabilityCategory.instruction_following.idx()]),
            .max_new_tokens_qa = @intCast(cap_lm.per_category_max_new_tokens[p6cap.CapabilityCategory.long_grounded_qa.idx()]),
            .stop_tokens_csv = "<|im_end|>,<|endoftext|>",
            .task_set_sha256 = cap_lm.task_set_sha256,
        },
        .needle = .{
            .generator_version = p6n.PHASE6_NEEDLE_GENERATOR_VERSION,
            .corpus_manifest_sha256 = holdout_data.holdout_manifest_sha256,
            .suite_sha256 = needle_suite.suite_sha256,
            .min_trials_per_context = @intCast(needle_suite.trials.len),
        },
        .required_suites = holdout_data.entries,
        .op = .{
            .adaptive_k_max = opts.p5_adaptive_k_max,
            .adaptive_k_min = opts.p5_adaptive_k_min,
            .adaptive_mass_thresh_milli = eff_mass_milli,
            .adaptive_policy = eff_adaptive_policy,
            .batch_size = 1,
            .bg_adaptive_top_m = opts.phase4_bg_top_m,
            .bg_log_w_bias_milli = try p6l.roundMilliStrict(opts.phase3_bg_log_w_bias),
            .bg_mode = @tagName(opts.phase2_one_softmax_bg),
            .block_size = 16,
            .decode_mode = "rec_gen_single_token",
            .load_drafter = false,
            .load_mtp = false,
            .max_context = @intCast(opts.phase2_max_context),
            .max_verify_tokens = 1,
            .measurement_mode = eff_meas_mode,
            .p5_cache_policy = @tagName(opts.p5_cache_policy),
            .p5_group_q = opts.p5_group_q,
            .p5_max_bg_nodes = opts.p5_max_bg_nodes,
            .p5_max_visits = opts.p5_max_visits,
            .p5_miss_policy = eff_miss,
            .p5_pin_sink_blocks = opts.p5_pin_sink_blocks,
            .p5_query_pool_len = opts.p5_query_pool_len,
            .p5_router_mode = @tagName(opts.p5_router_mode),
            .p6_causal_turn_trigger_enabled = turn_trig.slice().len > 0,
            .p6_causal_turn_trigger_tokens_csv = turn_trig_csv,
            .p6_prefill_route_q = opts.p6_prefill_route_q,
            .p6_router_sticky_beta_milli = try p6l.roundMilliStrict(opts.p6_router_sticky_beta),
            .p6_router_sticky_gamma_milli = try p6l.roundMilliStrict(opts.p6_router_sticky_gamma),
            .p6_router_xlayer_alpha_milli = try p6l.roundMilliStrict(opts.p6_router_xlayer_alpha),
            .prefill_mode = @tagName(opts.p5_prefill_mode),
            .recall_halo_blocks = opts.phase4_halo_blocks,
            .recall_k = eff_k,
            .recall_kv_cache_cap_mib = opts.phase4_kv_cap_mib,
            .recall_repr_mode = @tagName(opts.phase4_recall_repr),
            .recgen_cadence = 4,
            .release_lower_enc_weights = opts.p5_release_lower_enc_weights,
            .retain_encoder_for_multiturn = false,
            .router_artifact_sha256 = "none",
            .router_inv_temp_milli = try p6l.roundMilliStrict(opts.phase3_router_inv_temp),
            .router_min_layer_frac_milli = try p6l.roundMilliStrict(opts.phase3_router_min_layer_frac),
            .router_mode = @tagName(opts.phase3_router_mode),
            .router_refresh_interval = opts.phase3_router_refresh,
            .router_sketch_config = sketch_cfg,
            .router_sketch_version = sketch_ver,
            .seed = opts.seed,
            .strict_causal_invariance = true,
            .swa_window = eff_swa,
            .use_fused_hint8_decode = opts.phase3_fused_hint8,
            .weight_quantization = "hint8_pc",
        },
        .expected_run_id = opts.phase2_run_id,
        .expected_ledger_path = expected_ledger_path,
    };

    const written = try p6l.writePromotionLockV3File(allocator, io, out_lock_path, &spec);
    var verified = try p6l.loadAndVerifyPhase6LockFile(allocator, io, out_lock_path);
    defer verified.deinit();
    if (!std.mem.eql(u8, &written.canonical_sha256, &verified.canonical_sha256)) {
        return error.CanonicalHashMismatch;
    }

    try out.print(
        "[P6-LOCK-V3] GENERATED & VERIFIED v{d}:\n  path={s}\n  canonical_sha256={s}\n  file_sha256={s}\n  binary_sha256={s}\n  suites={d} cap_sha={s} needle_sha={s} (trials={d})\n",
        .{
            verified.schema_version,
            out_lock_path,
            written.canonical_sha256[0..64],
            written.file_sha256[0..64],
            bin_sha[0..64],
            verified.spec.required_suites.len,
            cap_lm.task_set_sha256[0..16],
            needle_suite.suite_sha256[0..16],
            needle_suite.trials.len,
        },
    );
}
