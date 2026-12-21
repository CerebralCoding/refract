const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const teacher = @import("teacher.zig");
const conv_init = @import("init.zig");
const calibrate = @import("calibrate.zig");
const metal_distill = @import("metal_distill.zig");
const wsp = @import("wsp.zig");
const block_compile = @import("block_compile.zig");
const phase2_pipeline = @import("phase2_pipeline.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase4_solver = @import("phase4_solver.zig");
const phase5_lock = @import("phase5_lock.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase6_corpus = @import("phase6_corpus.zig");
const phase6_lock = @import("phase6_lock.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const GdnKernelLib = metal.GdnKernelLib;
const TeacherConfig = teacher.TeacherConfig;
const StreamingSafetensors = wsp.StreamingSafetensors;

comptime {
    std.debug.assert(phase3_eval.ROLE_ORDINARY_CONTENT == @intFromEnum(phase5_corpus.ChatTokenRole.ordinary_content));
    std.debug.assert(phase3_eval.ROLE_TEMPLATE_CONTROL == @intFromEnum(phase5_corpus.ChatTokenRole.template_control));
    std.debug.assert(phase3_eval.ROLE_SYSTEM_CONTENT == @intFromEnum(phase5_corpus.ChatTokenRole.system_content));
    std.debug.assert(phase3_eval.ROLE_USER_CONTENT == @intFromEnum(phase5_corpus.ChatTokenRole.user_content));
    std.debug.assert(phase3_eval.ROLE_ASSISTANT_THINKING == @intFromEnum(phase5_corpus.ChatTokenRole.assistant_thinking));
    std.debug.assert(phase3_eval.ROLE_ASSISTANT_CONTENT == @intFromEnum(phase5_corpus.ChatTokenRole.assistant_content));
    std.debug.assert(phase3_eval.ROLE_ASSISTANT_EOS == @intFromEnum(phase5_corpus.ChatTokenRole.assistant_eos));
    std.debug.assert(phase3_eval.ROLE_SEPARATOR == @intFromEnum(phase5_corpus.ChatTokenRole.separator));
    std.debug.assert(phase3_eval.ROLE_PADDING == @intFromEnum(phase5_corpus.ChatTokenRole.padding));
}

pub const Phase4Mode = enum {
    g0_acquire_freeze,
    g1_compile,
    g2_eval,
    g3_recall_oracle,
    g5_nested_recgen,
    g6_capabilities,

    pub fn parse(s: []const u8) ?Phase4Mode {
        if (std.mem.eql(u8, s, "g0_acquire_freeze")) return .g0_acquire_freeze;
        if (std.mem.eql(u8, s, "g1_compile")) return .g1_compile;
        if (std.mem.eql(u8, s, "g2_eval")) return .g2_eval;
        if (std.mem.eql(u8, s, "g3_recall_oracle")) return .g3_recall_oracle;
        if (std.mem.eql(u8, s, "g5_nested_recgen")) return .g5_nested_recgen;
        if (std.mem.eql(u8, s, "g6_capabilities")) return .g6_capabilities;
        return null;
    }
};

pub const Phase4Config = struct {
    mode: Phase4Mode = .g2_eval,
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    p4_base_dir: []const u8 = "zig-out/hf-cache/refract-phase4",
    p3_fw_dir: []const u8 = "zig-out/hf-cache/fineweb-edu-qwen38",
    p3_wt2_dir: []const u8 = "zig-out/hf-cache/wikitext2-full",
    manifest_path: ?[]const u8 = null,
    suite_name: []const u8 = "1k",
    fit_tier: []const u8 = "diverse_32768",
    val_tier: []const u8 = "dev_act_val_4096",
    prune_layers_csv: ?[]const u8 = null,
    compile_mode: block_compile.CompileMode = .absorb_prev_wdown,
    solver_backend: phase4_solver.SolverBackend = .primal_exact,
    subspace_rank: usize = 1024,
    per_channel_lambda: bool = true,
    domain_balanced_weights: bool = false,
    memory_budget_gib: u64 = 90,
    compile_recgen: bool = true,
    export_rfrt_path: ?[]const u8 = null,
    photon_rfrt_path: ?[]const u8 = null,
    native_hint8_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = "docs/experiments/wsp/phase4_ledger.jsonl",
    run_id: []const u8 = "p4_run",
    model_label: []const u8 = "p4_cand",
    // Eval / runtime knobs
    max_context_tokens: usize = 4096,
    alloc_padding: usize = 64,
    strict_context_limit: bool = false,
    recall_k: u32 = 16,
    bg_mode: generation.OneSoftmaxBgMode = .none,
    bg_log_w_bias: f32 = 0.0,
    router_mode: generation.SparseRouterMode = .lightning_indexer,
    router_refresh_interval: u32 = 16,
    router_inv_temp: f32 = 4.0,
    router_hybrid_alpha: f32 = 0.5,
    router_min_layer_frac: f32 = 0.35,
    use_fused_hint8_decode: bool = true,
    recall_repr_mode: generation.RecallRepresentationMode = .stateless_halo,
    recall_halo_blocks: u32 = 1,
    recall_kv_cache_cap_mib: u32 = 256,
    bg_adaptive_top_m: u32 = 32,
    native_kv_precision: metal.KvPrecision = .f32,
    native_prefill_chunk: usize = 0,
    native_hybrid_exact: bool = false,
    needle_prompt_len: usize = 1024,
    needle_trials: usize = 20,
    needle_skip_dense_e: bool = false,
    needle_skip_halo_sweep: bool = false,
    eval_windows_limit: usize = 0, // 0 = all frozen windows in suite (REQUIRED for confirmation!)
    per_domain_limit: usize = 0, // dev-only balanced subset (e.g. 2 per domain = 12 windows); forbidden on confirmation!
    // Strict confirmation guard (Phase IV + Phase V promotion lock opt-in)
    allow_confirmation: bool = false,
    expected_manifest_sha256: ?[]const u8 = null,
    expected_checkpoint_sha256: ?[]const u8 = null,
    expected_checkpoint_manifest_sha256: ?[]const u8 = null,
    promotion_lock_path: ?[]const u8 = null,
    build_git_sha: []const u8 = "",
    build_flags: []const u8 = "",
    binary_path: ?[]const u8 = null,
    dev_selection_criterion: []const u8 = "",
    source_manifest_path: ?[]const u8 = null,
    measurement_mode: []const u8 = "direct_monotonic",
    load_drafter: bool = false,
    seed: u64 = 2026_0401,
    // Phase V G2/G3 opt-in runtime ablation knobs (defaults preserve exact Phase IV behavior)
    p5_prefill_mode: generation.session.Phase5PrefillMode = .legacy_swa,
    p5_group_q: u32 = 32,
    p5_swa_w_override: ?u32 = null,
    p5_pin_sink_blocks: u32 = 1,
    p5_router_mode: generation.session.Phase5RouterMode = .legacy,
    p5_cache_policy: generation.session.Phase5CachePolicy = .recency_ring,
    p5_miss_policy: ?generation.session.CompressedKvMissPolicy = null,
    p5_max_visited_nodes: u32 = 256,
    p5_adaptive_k_min: u32 = 0,
    p5_adaptive_k_max: u32 = 0,
    p5_adaptive_mass_thresh: f32 = 0.0,
    p5_query_pool_len: u32 = 8,
    p5_max_bg_nodes: u32 = 64,
    p6_router_subblock_count: u32 = 1,
    p6_router_shortlist_alpha: u32 = 4,
    p6_router_submodular_tau: f32 = 0.75,
    p6_router_adaptive_cov_thresh: f32 = 0.0,
    p6_router_k_min: u32 = 16,
    p6_router_evicted_slack_bias: f32 = 0.0,
    p6_causal_turn_trigger_tokens: []const u32 = &.{},
    p6_router_sticky_gamma: f32 = 0.85,
    p6_router_sticky_beta: f32 = 0.0,
    p6_router_xlayer_alpha: f32 = 0.0,
    p6_prefill_route_q: u32 = 0,
    p6_shortlist_resident_backfill: bool = false,
    p6_norm_resident_only: bool = false,
    p6_sticky_resident_only: bool = false,
    p6_retention_policy: ?generation.session.P6RetentionPolicy = null,
    p7_sdpa_opt_stage: u8 = 0,
    p7_profile_prefill_stages: bool = false,
    p7_fast_prefill: bool = false,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
    release_lower_enc_weights: bool = false,
    include_assistant_eos: bool = false,
    profile_prefill: bool = false,
    tokenizer_json_path: ?[]const u8 = null,
    chat_template_path: ?[]const u8 = null,
};

fn utcNowIso8601(buf: *[32]u8) []const u8 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
    const secs: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const epoch = std.time.epoch.EpochSeconds{ .secs = secs };
    const day = epoch.getEpochDay();
    const yd = day.calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = epoch.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,
        md.month.numeric(),
        md.day_index + 1,
        ds.getHoursIntoDay(),
        ds.getMinutesIntoHour(),
        ds.getSecondsIntoMinute(),
    }) catch "1970-01-01T00:00:00Z";
}

fn appendLedgerLine(allocator: std.mem.Allocator, io: Io, path: []const u8, line: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    const existing = Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => try allocator.alloc(u8, 0),
        else => return err,
    };
    defer allocator.free(existing);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, existing);
    if (existing.len > 0 and existing[existing.len - 1] != '\n') try out.append(allocator, '\n');
    try out.appendSlice(allocator, line);
    try out.append(allocator, '\n');
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.append.tmp", .{path});
    defer allocator.free(tmp_path);
    {
        var f = try Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, out.items, 0);
        try f.sync(io);
    }
    try Io.Dir.cwd().rename(tmp_path, Io.Dir.cwd(), path, io);
}

fn parseUsizeCsv(allocator: std.mem.Allocator, csv: []const u8) ![]usize {
    var list: std.ArrayList(usize) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        try list.append(allocator, try std.fmt.parseInt(usize, trimmed, 10));
    }
    return list.toOwnedSlice(allocator);
}

fn loadPhotonWeights(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    rfrt_path: []const u8,
) !struct { weights: metal.MetalPhotonWeights, manifest_sha: [64]u8 } {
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
    var msha: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (reader.validated.sha256, 0..) |b, i| {
        msha[i * 2] = digits[b >> 4];
        msha[i * 2 + 1] = digits[b & 0x0f];
    }
    const w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{
        .storage_mode = .shared,
    });
    return .{ .weights = w, .manifest_sha = msha };
}

pub fn runPhase4Pipeline(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase4Config,
    out: *Io.Writer,
) !void {
    var ts_buf: [32]u8 = undefined;
    const ts_str = utcNowIso8601(&ts_buf);

    std.debug.print("\n=== REFRACT Phase IV Pipeline | mode={s} | run_id={s} ===\n", .{ @tagName(cfg.mode), cfg.run_id });

    switch (cfg.mode) {
        .g0_acquire_freeze => {
            try phase4_corpus.acquirePhase4RawSources(allocator, io, cfg.p4_base_dir);
            const rep = try phase4_corpus.buildAndFreezePhase4Corpus(
                allocator,
                io,
                cfg.hf_dir,
                cfg.p4_base_dir,
                cfg.p3_fw_dir,
                cfg.p3_wt2_dir,
            );
            const rec = try std.fmt.allocPrint(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"P4-G0\",\"utc\":\"{s}\",\"tokenizer_sha\":\"{s}\",\"tokens_bin_sha\":\"{s}\",\"fit_manifest_sha\":\"{s}\",\"dev_manifest_sha\":\"{s}\",\"confirm_manifest_sha\":\"{s}\",\"p3_excluded\":{d},\"docs_accepted\":{d},\"dups_rejected\":{d},\"total_tokens\":{d},\"status\":\"PASS\"}}",
                .{ cfg.run_id, ts_str, rep.tokenizer_sha256, rep.tokens_bin_sha256, rep.fit_manifest_sha256, rep.dev_manifest_sha256, rep.confirm_manifest_sha256, rep.p3_excluded_docs, rep.total_docs_accepted, rep.total_dups_rejected, rep.total_tokens },
            );
            defer allocator.free(rec);
            try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
        },
        .g1_compile => try runG1Compile(allocator, io, ts_str, cfg, out),
        .g2_eval => try runG2Eval(allocator, io, ts_str, cfg),
        .g3_recall_oracle => try runG3RecallOracle(allocator, io, ts_str, cfg),
        .g5_nested_recgen => try runG5NestedRecGen(allocator, io, ts_str, cfg),
        .g6_capabilities => try runG6Capabilities(allocator, io, ts_str, cfg),
    }
}

fn runG1Compile(
    allocator: std.mem.Allocator,
    io: Io,
    ts_str: []const u8,
    cfg: Phase4Config,
    out: *Io.Writer,
) !void {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    const tok_sha = phase3_eval.hashBytesHex(tok_bytes);

    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{cfg.hf_dir});
    defer allocator.free(cfg_path);
    const cfg_bytes = try Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .unlimited);
    defer allocator.free(cfg_bytes);
    var t_cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

    var stream = try StreamingSafetensors.openDirPath(allocator, io, cfg.hf_dir);
    defer stream.deinit();
    const prefix = stream.detectModelPrefix();
    t_cfg.resolveOptionalAttentionFromStore(&stream);

    const fit_man_path = cfg.manifest_path orelse try std.fmt.allocPrint(allocator, "{s}/manifests/fit_manifest.json", .{cfg.p4_base_dir});
    defer if (cfg.manifest_path == null) allocator.free(fit_man_path);

    var fit_tier = try phase4_corpus.loadFrozenFitTier(allocator, io, fit_man_path, cfg.fit_tier, &tok_sha);
    defer fit_tier.deinit();
    var val_tier = try phase4_corpus.loadFrozenFitTier(allocator, io, fit_man_path, cfg.val_tier, &tok_sha);
    defer val_tier.deinit();

    std.debug.print("  [P4-G1] Loaded fit tier '{s}': {d}w ({d} fit rows, {d} fwd toks) | val tier '{s}': {d}w ({d} rows)\n", .{
        fit_tier.tier_name, fit_tier.windows.len, fit_tier.total_fit_rows, fit_tier.total_forward_tokens,
        val_tier.tier_name, val_tier.windows.len, val_tier.total_fit_rows,
    });

    var remove_mask = try allocator.alloc(bool, t_cfg.n_layers);
    defer allocator.free(remove_mask);
    @memset(remove_mask, false);
    var n_removed: usize = 0;
    if (cfg.prune_layers_csv) |csv| {
        const list = try parseUsizeCsv(allocator, csv);
        defer allocator.free(list);
        for (list) |li| {
            if (li >= 1 and li < t_cfg.n_layers and !remove_mask[li]) {
                remove_mask[li] = true;
                n_removed += 1;
            }
        }
    }

    var device = try Device.initDefault();
    defer device.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var gdn_kernels = try GdnKernelLib.init(&device);
    defer gdn_kernels.deinit();
    const prec = metal_distill.TrainPrecision.resolve(.bf16_nax, &train_kernels);

    // Optional backbone compilation when pruning layers > 0
    var compiled_opt: ?phase4_solver.StreamingCompiledResult = null;
    defer if (compiled_opt) |*c| c.deinit();
    if (n_removed > 0) {
        compiled_opt = try phase4_solver.compileReducedBackboneStreaming(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &gdn_kernels,
            &stream,
            t_cfg,
            prefix,
            fit_tier.windows,
            val_tier.windows,
            remove_mask,
            .{
                .mode = cfg.compile_mode,
                .backend = cfg.solver_backend,
                .subspace_rank = cfg.subspace_rank,
                .per_channel_lambda = cfg.per_channel_lambda,
                .domain_balanced_weights = cfg.domain_balanced_weights,
                .memory_budget_bytes = cfg.memory_budget_gib * 1024 * 1024 * 1024,
                .precision = prec,
                .seed = cfg.seed,
            },
        );
        const c = &compiled_opt.?;
        std.debug.print("  [P4-G1 Compiled] dec1={d}/{d} | mode={s} | backend={s} | final_val_comm={d:.5} cos={d:.5} | peak_phys={d:.2} GiB | wall={d:.1}s\n", .{
            c.kept_layers.len,
            t_cfg.n_layers,
            c.mode.name(),
            @tagName(c.backend),
            c.final_val_comm_err,
            c.final_val_cos,
            @as(f64, @floatFromInt(c.peak_phys_bytes)) / (1024.0 * 1024.0 * 1024.0),
            c.wall_ms / 1000.0,
        });
    }

    // Build PHOTON adapters on the calibration windows (first 8 windows of 512 tokens for adapter ridge init;
    // note adapters are linear chunkers/converters and fit cleanly on diverse multi-domain windows!)
    const n_ad_w: usize = @min(fit_tier.windows.len, 8);
    const ad_wins = try allocator.alloc([]const u32, n_ad_w);
    defer allocator.free(ad_wins);
    for (0..n_ad_w) |i| {
        const w = fit_tier.windows[i];
        ad_wins[i] = w.tokens[w.fit_row_start .. w.fit_row_start + @min(w.fit_row_count, 512)];
    }

    const n_val_w: usize = @min(val_tier.windows.len, 4);
    const val_slices = try allocator.alloc([]const u32, n_val_w);
    defer allocator.free(val_slices);
    for (0..n_val_w) |i| {
        const w = val_tier.windows[i];
        val_slices[i] = w.tokens[w.fit_row_start .. w.fit_row_start + @min(w.fit_row_count, 512)];
    }

    const overrides: conv_init.AsymmetricOverrides = if (compiled_opt) |*c| .{
        .dec1_layers = c.kept_layers.len,
        .chunk_sizes = .{ 4, 4 },
        .prefix_lens = .{ 2, 2 },
        .custom_dec1_layers = c.kept_layers,
    } else .{
        .chunk_sizes = .{ 4, 4 },
        .prefix_lens = .{ 2, 2 },
    };

    var adapters = try wsp.runStreamingWspAdaptersOnly(allocator, io, &device, &train_kernels, &photon_kernels, &gdn_kernels, cfg.hf_dir, ad_wins, .{
        .preset = .auto,
        .layer_map_mode = if (n_removed > 0) .asymmetric else .full_dec1,
        .overrides = overrides,
        .swa_window = 128,
        .sparse_recall_k = 16,
        .indexer_dim = 128,
        .indexer_heads = 4,
        .lambda_rel = 0.01,
        .bos_sink_conv1 = false,
        .bos_token_id = t_cfg.bos_token_id,
        .seed = cfg.seed,
        .num_threads = 8,
        .precision = prec,
        .max_cal_tokens = n_ad_w * 512,
    }, out);
    defer adapters.deinit();

    const zero_mask = calibrate.TrainableMask{};
    var engine = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_kernels, &photon_kernels, null, adapters.target_cfg, prec, &zero_mask);
    defer engine.deinit();
    try phase2_pipeline.uploadWspToEngine(allocator, io, &engine, &adapters, cfg.hf_dir);

    if (compiled_opt) |*c| {
        for (c.w_down_overrides, 0..) |w_opt, ki| {
            if (w_opt) |w_new| {
                try engine.updateDec1LayerWDown(ki, w_new);
            }
        }
    }

    var rec_applied = false;
    var post_rec_ppl: f64 = 0.0;
    if (cfg.compile_recgen) {
        const val_base = try engine.evalWindowsMetalDetailed(val_slices, .{ .alpha = 0.25, .stop_grad_target = true }, @min(val_slices.len, 2), false, 16, null, null);
        const rg = try phase2_pipeline.compileRecGenOnDisjointVal(allocator, &engine, &adapters, ad_wins, val_slices, 512, val_base.perplexity);
        rec_applied = rg.applied;
        post_rec_ppl = rg.post_val_ppl;
        std.debug.print("  [P4-G1 RecGen] E_rec={e:.3} -> closed_loop={e:.3} | applied={} | dev_val_ppl={d:.3}\n", .{
            rg.e_rec_before, rg.e_rec_after_closed_loop, rg.applied, rg.post_val_ppl,
        });
    }

    var exp_sha: [64]u8 = @splat('0');
    var exp_bytes: u64 = 0;
    if (cfg.export_rfrt_path) |rfrt_path| {
        if (std.fs.path.dirname(rfrt_path)) |dname| try Io.Dir.cwd().createDirPath(io, dname);
        const export_max_seq_len: u32 = @intCast(t_cfg.max_position_embeddings);
        const exp = try engine.exportHint8PcStreaming(allocator, io, rfrt_path, cfg.seed, export_max_seq_len, core.quant.HINT8_DEFAULT_SEED);
        exp_sha = phase4_corpus.digestToHex(exp.sha256);
        exp_bytes = exp.byte_size;
        std.debug.print("  [P4-G1 Export] {s} ({d:.2} GiB, max_seq_len={d}, manifest_sha={s})\n", .{
            rfrt_path,
            @as(f64, @floatFromInt(exp.byte_size)) / (1024.0 * 1024.0 * 1024.0),
            export_max_seq_len,
            exp_sha[0..16],
        });
    }

    const fin_comm = if (compiled_opt) |*c| c.final_val_comm_err else 0.0;
    const pk_phys = if (compiled_opt) |*c| c.peak_phys_bytes else Device.hostPhysFootprintBytes();
    const rec = try std.fmt.allocPrint(
        allocator,
        "{{\"run_id\":\"{s}\",\"gate\":\"P4-G1\",\"utc\":\"{s}\",\"model\":\"{s}\",\"fit_tier\":\"{s}\",\"fit_rows\":{d},\"fwd_tokens\":{d},\"compile_mode\":\"{s}\",\"backend\":\"{s}\",\"subspace_rank\":{d},\"dec1\":{d},\"final_val_comm\":{d:.6},\"recgen_applied\":{},\"dev_val_ppl\":{d:.4},\"export_path\":\"{s}\",\"manifest_sha\":\"{s}\",\"export_bytes\":{d},\"peak_phys_bytes\":{d},\"status\":\"PASS\"}}",
        .{
            cfg.run_id,
            ts_str,
            cfg.model_label,
            fit_tier.tier_name,
            fit_tier.total_fit_rows,
            fit_tier.total_forward_tokens,
            cfg.compile_mode.name(),
            @tagName(cfg.solver_backend),
            cfg.subspace_rank,
            t_cfg.n_layers - n_removed,
            fin_comm,
            rec_applied,
            post_rec_ppl,
            cfg.export_rfrt_path orelse "",
            exp_sha,
            exp_bytes,
            pk_phys,
        },
    );
    defer allocator.free(rec);
    try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
}

pub const VerifiedG2Suite = struct {
    allocator: std.mem.Allocator,
    eval_suite: phase4_corpus.LoadedEvalSuite,
    phase5_suite: ?phase5_corpus.LoadedPhase5EvalSuite = null,
    phase6_windows: ?[]phase6_corpus.LoadedPhase6Window = null,
    lock_verified: bool = false,
    lock_canonical_sha256: ?[64]u8 = null,
    binary_sha256: ?[64]u8 = null,
    role_masks_bin_sha256: ?[64]u8 = null,

    pub fn deinit(self: *VerifiedG2Suite) void {
        self.eval_suite.deinit();
        if (self.phase5_suite) |*s| s.deinit();
        if (self.phase6_windows) |wins| {
            for (wins) |*w| w.deinit(self.allocator);
            self.allocator.free(wins);
        }
    }
};

fn phase6DomainToP4(d: phase6_corpus.Phase6Domain) phase4_corpus.DomainKind {
    return switch (d) {
        .fineweb_edu => .fineweb_edu,
        .dolma_books, .scientific_papers => .dolma_prose,
        .code => .code,
        .math => .math,
        .chat => .chat,
        .multilingual => .multilingual,
    };
}

fn resolveG2TokenizerAssets(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase4Config,
) !phase5_corpus.ChatAssetHashes {
    if (cfg.tokenizer_json_path == null and cfg.chat_template_path == null) {
        return phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
    }
    const tok_path = if (cfg.tokenizer_json_path) |p|
        try allocator.dupe(u8, p)
    else
        try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);

    const tmpl_path = if (cfg.chat_template_path) |p|
        try allocator.dupe(u8, p)
    else
        try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{cfg.hf_dir});
    defer allocator.free(tmpl_path);

    const primary_cfg = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{cfg.hf_dir});
    defer allocator.free(primary_cfg);
    const cfg_sha = phase3_eval.hashFileHex(allocator, io, primary_cfg) catch blk: {
        if (std.fs.path.dirname(tok_path)) |dir| {
            const alt_cfg = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{dir});
            defer allocator.free(alt_cfg);
            break :blk try phase3_eval.hashFileHex(allocator, io, alt_cfg);
        }
        return error.FileNotFound;
    };

    return .{
        .tokenizer_sha256 = try phase3_eval.hashFileHex(allocator, io, tok_path),
        .tokenizer_config_sha256 = cfg_sha,
        .chat_template_sha256 = try phase3_eval.hashFileHex(allocator, io, tmpl_path),
    };
}

fn peekManifestSchemaVersion(allocator: std.mem.Allocator, io: Io, man_path: []const u8) !u32 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, man_path, allocator, .unlimited);
    defer allocator.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const sv = parsed.value.object.get("schema_version") orelse return 2;
    return switch (sv) {
        .integer => |iv| std.math.cast(u32, iv) orelse return error.InvalidManifest,
        else => return error.InvalidManifest,
    };
}

fn peekLockSchemaVersion(allocator: std.mem.Allocator, io: Io, lock_path: []const u8) !u32 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, lock_path, allocator, .unlimited);
    defer allocator.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidPromotionLock;
    const sv = parsed.value.object.get("schema_version") orelse return 1;
    return switch (sv) {
        .integer => |iv| std.math.cast(u32, iv) orelse return error.InvalidPromotionLock,
        else => return error.InvalidPromotionLock,
    };
}

/// Loads and verifies an evaluation suite for `runG2Eval`:
/// - Phase V locked confirmation (`cfg.promotion_lock_path != null`): loads `phase5_promotion_lock.json`,
///   computes native & candidate RFRT identities ONCE each (no duplicate 37 GiB reads), loads Schema v3
///   manifest + real `role_masks.bin`, and verifies EVERY bound lock field via `verifyConfirmationRuntime`.
/// - Schema v3 dev manifests (`schema_version == 3`, `promotion_lock_path == null`): loads real role masks
///   while unconditionally rejecting `.confirmation` without a promotion lock.
/// - Legacy Phase IV Schema v2 manifests (`promotion_lock_path == null`): preserves Phase IV behavior
///   with single-pass checkpoint hash comparison when predeclared.
pub fn verifyAndLoadG2EvalSuite(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase4Config,
) !VerifiedG2Suite {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;

    const man_path = cfg.manifest_path orelse try std.fmt.allocPrint(allocator, "{s}/manifests/dev_manifest.json", .{cfg.p4_base_dir});
    defer if (cfg.manifest_path == null) allocator.free(man_path);

    if (cfg.promotion_lock_path) |lock_path| {
        const lock_schema_ver = try peekLockSchemaVersion(allocator, io, lock_path);
        if (lock_schema_ver == phase6_lock.PROMOTION_LOCK_SCHEMA_VERSION_V3) {
            try phase6_lock.validatePhase6LedgerPath(cfg.ledger_out_path);
            if (!cfg.allow_confirmation) return error.ConfirmationPartitionAccessForbidden;
            if (cfg.eval_windows_limit != 0 or cfg.per_domain_limit != 0) {
                return error.ConfirmationSubsetForbidden;
            }
            var loaded_v3 = try phase6_lock.loadAndVerifyPhase6LockFile(allocator, io, lock_path);
            defer loaded_v3.deinit();

            if (cfg.native_hint8_rfrt_path == null and cfg.photon_rfrt_path == null) {
                return error.CheckpointIdentityMismatch;
            }
            const bin_path = cfg.binary_path orelse return error.MissingBuildIdentity;
            const src_path = cfg.source_manifest_path orelse return error.CorpusIdentityMismatch;

            // Compute each active RFRT identity strictly ONCE (avoids double-hashing 37 GiB checkpoints).
            var nat_full_sha = loaded_v3.spec.native_rfrt_full_sha256;
            var nat_man_sha = loaded_v3.spec.native_rfrt_manifest_sha256;
            if (cfg.native_hint8_rfrt_path) |nat_path| {
                const nat_id = try phase5_lock.computeRfrtIdentity(allocator, io, nat_path);
                nat_full_sha = nat_id.full_sha256;
                nat_man_sha = nat_id.manifest_sha256;
            }

            var cand_full_sha = loaded_v3.spec.candidate_rfrt_full_sha256;
            var cand_man_sha = loaded_v3.spec.candidate_rfrt_manifest_sha256;
            if (cfg.photon_rfrt_path) |cand_path| {
                const cand_id = try phase5_lock.computeRfrtIdentity(allocator, io, cand_path);
                cand_full_sha = cand_id.full_sha256;
                cand_man_sha = cand_id.manifest_sha256;
            }

            const assets = try resolveG2TokenizerAssets(allocator, io, cfg);
            const bin_sha = try phase3_eval.hashFileHex(allocator, io, bin_path);
            const src_sha = try phase3_eval.hashFileHex(allocator, io, src_path);

            var holdout_data = try phase6_lock.computePhase6HoldoutSuiteLockEntries(
                allocator,
                io,
                man_path,
                &.{cfg.suite_name},
                cfg.include_assistant_eos,
                phase6_lock.DEFAULT_NATIVE_F32_MAX_PROMPT_LEN,
            );
            defer holdout_data.deinit(allocator);
            const su_actual = holdout_data.entries[0];

            var bound_suite_opt: ?phase6_lock.SuiteLockEntryV3 = null;
            for (loaded_v3.spec.required_suites) |su| {
                if (std.mem.eql(u8, su.suite_name, cfg.suite_name)) {
                    bound_suite_opt = su;
                    break;
                }
            }
            const bound_su = bound_suite_opt orelse return error.SuiteNotBoundInLock;

            const is_native_only = (cfg.native_hint8_rfrt_path != null and cfg.photon_rfrt_path == null);
            const is_candidate_only = (cfg.native_hint8_rfrt_path == null and cfg.photon_rfrt_path != null);
            const primary_comp = if (std.mem.eql(u8, bound_su.primary_native_kv_precision, "f32"))
                loaded_v3.spec.native_f32
            else
                loaded_v3.spec.native_i8;

            const active_nat_comp: phase6_lock.NativeComparatorLock = if (is_candidate_only)
                primary_comp
            else blk_comp: {
                const nat_chunk_u32 = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.NativeComparatorMismatch;
                const actual_comp = phase6_lock.NativeComparatorLock{
                    .kv_precision = cfg.native_kv_precision.name(),
                    .prefill_chunk = nat_chunk_u32,
                    .batch_size = 1,
                    .load_drafter = cfg.load_drafter,
                    .load_mtp = false,
                    .max_verify_tokens = 1,
                    .weight_quantization = "hint8",
                };
                // On <=32k primary-f32 suites, a standalone Native i8 efficiency control run is permitted
                // ONLY when it matches every field of the lock's bound `native_i8` comparator.
                if (is_native_only and cfg.native_kv_precision == .i8 and std.mem.eql(u8, bound_su.primary_native_kv_precision, "f32")) {
                    if (!actual_comp.eql(loaded_v3.spec.native_i8)) return error.NativeComparatorMismatch;
                    break :blk_comp primary_comp;
                }
                break :blk_comp actual_comp;
            };

            if (cfg.max_context_tokens > loaded_v3.spec.op.max_context) {
                return error.OperatingPointMismatch;
            }
            const eff_meas_mode: []const u8 = if (std.mem.eql(u8, cfg.measurement_mode, "direct_monotonic"))
                "isolated_gpu_lock"
            else
                cfg.measurement_mode;

            const turn_trig_csv = try phase6_lock.formatCanonicalTokenIdsCsv(allocator, cfg.p6_causal_turn_trigger_tokens);
            defer allocator.free(turn_trig_csv);
            const sketch_cfg = if (cfg.router_mode == .p6_g2b_ckv_i8)
                try std.fmt.allocPrint(
                    allocator,
                    "sb={d},alpha={d},tau={d},kmin={d},acov={d},slack={d}",
                    .{
                        cfg.p6_router_subblock_count,
                        cfg.p6_router_shortlist_alpha,
                        try phase6_lock.roundMilliStrict(cfg.p6_router_submodular_tau),
                        cfg.p6_router_k_min,
                        try phase6_lock.roundMilliStrict(cfg.p6_router_adaptive_cov_thresh),
                        try phase6_lock.roundMilliStrict(cfg.p6_router_evicted_slack_bias),
                    },
                )
            else
                try allocator.dupe(u8, "none");
            defer allocator.free(sketch_cfg);
            const sketch_ver: []const u8 = if (cfg.router_mode == .p6_g2b_ckv_i8) "p6_g2b_ckv_i8_v1" else "none";

            const rt_op: phase6_lock.OperatingPointLockV3 = if (is_native_only) blk_nat: {
                var nat_op = loaded_v3.spec.op;
                nat_op.load_drafter = cfg.load_drafter;
                nat_op.seed = cfg.seed;
                nat_op.measurement_mode = eff_meas_mode;
                break :blk_nat nat_op;
            } else blk_cand: {
                const eff_swa: u32 = cfg.p5_swa_w_override orelse 512;
                const eff_miss = phase5_lock.resolveEffectiveMissPolicyName(
                    cfg.p5_prefill_mode,
                    cfg.p5_router_mode,
                    cfg.p5_cache_policy,
                    cfg.p5_miss_policy,
                );
                const eff_mass_milli = try phase5_lock.encodeAdaptiveMassThresholdMilli(cfg.p5_adaptive_mass_thresh);
                const eff_adaptive_policy = if (cfg.p5_adaptive_k_max == 0 and cfg.p5_adaptive_k_min == 0 and eff_mass_milli == 0)
                    phase5_lock.ADAPTIVE_POLICY_FIXED
                else
                    try phase5_lock.resolveAdaptivePolicyName(
                        @tagName(cfg.p5_router_mode),
                        cfg.p5_adaptive_k_min,
                        cfg.p5_adaptive_k_max,
                        eff_mass_milli,
                    );
                break :blk_cand .{
                    .adaptive_k_max = cfg.p5_adaptive_k_max,
                    .adaptive_k_min = cfg.p5_adaptive_k_min,
                    .adaptive_mass_thresh_milli = eff_mass_milli,
                    .adaptive_policy = eff_adaptive_policy,
                    .batch_size = 1,
                    .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
                    .bg_log_w_bias_milli = try phase6_lock.roundMilliStrict(cfg.bg_log_w_bias),
                    .bg_mode = @tagName(cfg.bg_mode),
                    .block_size = 16,
                    .decode_mode = "rec_gen_single_token",
                    .load_drafter = cfg.load_drafter,
                    .load_mtp = false,
                    .max_context = loaded_v3.spec.op.max_context,
                    .max_verify_tokens = 1,
                    .measurement_mode = eff_meas_mode,
                    .p5_cache_policy = @tagName(cfg.p5_cache_policy),
                    .p5_group_q = cfg.p5_group_q,
                    .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
                    .p5_max_visits = cfg.p5_max_visited_nodes,
                    .p5_miss_policy = eff_miss,
                    .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
                    .p5_query_pool_len = cfg.p5_query_pool_len,
                    .p5_router_mode = @tagName(cfg.p5_router_mode),
                    .p6_causal_turn_trigger_enabled = cfg.p6_causal_turn_trigger_tokens.len > 0,
                    .p6_causal_turn_trigger_tokens_csv = turn_trig_csv,
                    .p6_prefill_route_q = cfg.p6_prefill_route_q,
                    .p6_router_sticky_beta_milli = try phase6_lock.roundMilliStrict(cfg.p6_router_sticky_beta),
                    .p6_router_sticky_gamma_milli = try phase6_lock.roundMilliStrict(cfg.p6_router_sticky_gamma),
                    .p6_router_xlayer_alpha_milli = try phase6_lock.roundMilliStrict(cfg.p6_router_xlayer_alpha),
                    .prefill_mode = @tagName(cfg.p5_prefill_mode),
                    .recall_halo_blocks = cfg.recall_halo_blocks,
                    .recall_k = cfg.recall_k,
                    .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
                    .recall_repr_mode = @tagName(cfg.recall_repr_mode),
                    .recgen_cadence = 4,
                    .release_lower_enc_weights = cfg.release_lower_enc_weights,
                    .retain_encoder_for_multiturn = false,
                    .router_artifact_sha256 = "none",
                    .router_inv_temp_milli = try phase6_lock.roundMilliStrict(cfg.router_inv_temp),
                    .router_min_layer_frac_milli = try phase6_lock.roundMilliStrict(cfg.router_min_layer_frac),
                    .router_mode = @tagName(cfg.router_mode),
                    .router_refresh_interval = cfg.router_refresh_interval,
                    .router_sketch_config = sketch_cfg,
                    .router_sketch_version = sketch_ver,
                    .seed = cfg.seed,
                    .strict_causal_invariance = true,
                    .swa_window = eff_swa,
                    .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
                    .weight_quantization = "hint8_pc",
                };
            };

            const oracle_audit = generation.session.OracleAuditState{
                .sparse_router_mode = if (is_native_only) .p6_g2b_ckv_i8 else cfg.router_mode,
                .recall_repr_mode = if (is_native_only) .compressed_kv_int8 else cfg.recall_repr_mode,
            };
            const eff_dev_crit = if (cfg.dev_selection_criterion.len > 0)
                cfg.dev_selection_criterion
            else
                loaded_v3.spec.dev_selection_criterion;

            const ticket = try phase6_lock.verifyPhase6ConfirmationRuntime(&loaded_v3, &.{
                .phase = .confirmation,
                .partition = .holdout,
                .oracle_audit = oracle_audit,
                .build_git_sha = cfg.build_git_sha,
                .build_flags = cfg.build_flags,
                .binary_sha256 = bin_sha,
                .native_rfrt_full_sha256 = nat_full_sha,
                .native_rfrt_manifest_sha256 = nat_man_sha,
                .candidate_rfrt_full_sha256 = cand_full_sha,
                .candidate_rfrt_manifest_sha256 = cand_man_sha,
                .tokenizer_sha256 = assets.tokenizer_sha256,
                .tokenizer_config_sha256 = assets.tokenizer_config_sha256,
                .chat_template_sha256 = assets.chat_template_sha256,
                .chat_format_version = phase5_corpus.QWEN38_CHAT_FORMAT_VERSION,
                .include_assistant_eos = cfg.include_assistant_eos,
                .dev_selection_criterion = eff_dev_crit,
                .source_manifest_sha256 = src_sha,
                .holdout_manifest_sha256 = holdout_data.holdout_manifest_sha256,
                .tokens_bin_sha256 = holdout_data.tokens_bin_sha256,
                .role_masks_bin_sha256 = holdout_data.role_masks_bin_sha256,
                .active_native_comparator = active_nat_comp,
                .capability = loaded_v3.spec.capability,
                .needle = loaded_v3.spec.needle,
                .op = rt_op,
                .suite_name = cfg.suite_name,
                .actual_window_count = su_actual.window_count,
                .actual_prompt_len = su_actual.prompt_len,
                .actual_cont_len = su_actual.cont_len,
                .actual_suite_include_assistant_eos = su_actual.include_assistant_eos,
                .actual_role_mask_sha256 = su_actual.role_mask_sha256,
                .actual_combined_window_sha256 = su_actual.combined_window_sha256,
                .actual_combined_prompt_sha256 = su_actual.combined_prompt_sha256,
                .actual_combined_target_sha256 = su_actual.combined_target_sha256,
                .eval_windows_limit = cfg.eval_windows_limit,
                .per_domain_limit = cfg.per_domain_limit,
                .run_id = cfg.run_id,
                .ledger_path = cfg.ledger_out_path,
            });

            if (try phase5_lock.ledgerContainsRunId(allocator, io, cfg.ledger_out_path, cfg.run_id)) {
                return error.DuplicateLedgerRunId;
            }
            if (cfg.native_hint8_rfrt_path != null and cfg.photon_rfrt_path != null) {
                const nat_run_id = try std.fmt.allocPrint(allocator, "{s}:native", .{cfg.run_id});
                defer allocator.free(nat_run_id);
                if (try phase5_lock.ledgerContainsRunId(allocator, io, cfg.ledger_out_path, nat_run_id)) {
                    return error.DuplicateLedgerRunId;
                }
            }

            const p6_wins = try phase6_corpus.loadPhase6ManifestSuite(allocator, io, man_path, cfg.suite_name, true);
            errdefer {
                for (p6_wins) |*w| w.deinit(allocator);
                allocator.free(p6_wins);
            }
            if (p6_wins.len == 0) return error.EmptyWindowSet;

            var out_wins = try allocator.alloc(phase4_corpus.LoadedEvalWindow, p6_wins.len);
            var init_n: usize = 0;
            errdefer {
                for (out_wins[0..init_n]) |*w| w.deinit(allocator);
                allocator.free(out_wins);
            }
            for (p6_wins, 0..) |w, i| {
                out_wins[i] = .{
                    .window_id = try allocator.dupe(u8, w.window_id),
                    .domain = phase6DomainToP4(w.domain),
                    .is_packed = w.packing == .packed_multi_doc,
                    .tokens = try allocator.dupe(u32, w.tokens),
                    .prompt_len = w.prompt_len,
                    .cont_len = w.cont_len,
                    .prompt_sha256 = w.prompt_sha256,
                    .target_sha256 = w.target_sha256,
                    .window_sha256 = w.window_sha256,
                };
                init_n += 1;
            }
            const suite_dup = try allocator.dupe(u8, cfg.suite_name);
            errdefer allocator.free(suite_dup);

            return .{
                .allocator = allocator,
                .eval_suite = .{
                    .allocator = allocator,
                    .partition = .confirmation,
                    .suite_name = suite_dup,
                    .manifest_sha256 = holdout_data.holdout_manifest_sha256,
                    .tokenizer_sha256 = assets.tokenizer_sha256,
                    .windows = out_wins,
                    .combined_target_sha256 = su_actual.combined_target_sha256,
                },
                .phase5_suite = null,
                .phase6_windows = p6_wins,
                .lock_verified = true,
                .lock_canonical_sha256 = ticket.lock_canonical_sha256,
                .binary_sha256 = bin_sha,
                .role_masks_bin_sha256 = holdout_data.role_masks_bin_sha256,
            };
        }

        try phase5_lock.validatePhase5LedgerPath(cfg.ledger_out_path);
        if (!cfg.allow_confirmation) return error.ConfirmationPartitionAccessForbidden;
        var loaded_lock = try phase5_lock.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
        defer loaded_lock.deinit();

        if (cfg.native_hint8_rfrt_path == null and cfg.photon_rfrt_path == null) {
            return error.CandidateCheckpointFullShaMismatch;
        }
        const bin_path = cfg.binary_path orelse return error.BuildIdentityMismatch;
        const src_path = cfg.source_manifest_path orelse return error.SourceManifestHashMismatch;

        // Compute each active RFRT identity strictly ONCE (avoids double-hashing 37 GiB checkpoints).
        // Supports Native-only (`f32`/`i8` controls), Candidate-only, and Paired runs cleanly.
        var nat_full_sha = loaded_lock.spec.native_rfrt_full_sha256;
        var nat_man_sha = loaded_lock.spec.native_rfrt_manifest_sha256;
        if (cfg.native_hint8_rfrt_path) |nat_path| {
            const nat_id = try phase5_lock.computeRfrtIdentity(allocator, io, nat_path);
            nat_full_sha = nat_id.full_sha256;
            nat_man_sha = nat_id.manifest_sha256;
        }

        var cand_full_sha = loaded_lock.spec.candidate_rfrt_full_sha256;
        var cand_man_sha = loaded_lock.spec.candidate_rfrt_manifest_sha256;
        if (cfg.photon_rfrt_path) |cand_path| {
            const cand_id = try phase5_lock.computeRfrtIdentity(allocator, io, cand_path);
            cand_full_sha = cand_id.full_sha256;
            cand_man_sha = cand_id.manifest_sha256;
        }

        const assets = try resolveG2TokenizerAssets(allocator, io, cfg);
        const bin_sha = try phase3_eval.hashFileHex(allocator, io, bin_path);
        const src_sha = try phase3_eval.hashFileHex(allocator, io, src_path);

        const is_native_only = (cfg.native_hint8_rfrt_path != null and cfg.photon_rfrt_path == null);
        const rt_op: phase5_lock.OperatingPointLock = if (is_native_only) blk_nat: {
            var nat_op = loaded_lock.spec.op;
            nat_op.load_drafter = cfg.load_drafter;
            nat_op.seed = cfg.seed;
            nat_op.measurement_mode = cfg.measurement_mode;
            nat_op.native_prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.InvalidPromotionLock;
            nat_op.include_assistant_eos = cfg.include_assistant_eos;
            break :blk_nat nat_op;
        } else blk_cand: {
            const eff_swa: u32 = cfg.p5_swa_w_override orelse 128;
            const eff_miss = phase5_lock.resolveEffectiveMissPolicyName(
                cfg.p5_prefill_mode,
                cfg.p5_router_mode,
                cfg.p5_cache_policy,
                cfg.p5_miss_policy,
            );
            const eff_mass_milli = try phase5_lock.encodeAdaptiveMassThresholdMilli(cfg.p5_adaptive_mass_thresh);
            const eff_adaptive_policy = try phase5_lock.resolveAdaptivePolicyName(
                @tagName(cfg.p5_router_mode),
                cfg.p5_adaptive_k_min,
                cfg.p5_adaptive_k_max,
                eff_mass_milli,
            );
            break :blk_cand .{
                .prefill_mode = @tagName(cfg.p5_prefill_mode),
                .decode_mode = "rec_gen",
                .swa_window = eff_swa,
                .block_size = 16,
                .recall_k = cfg.recall_k,
                .adaptive_policy = eff_adaptive_policy,
                .adaptive_k_min = cfg.p5_adaptive_k_min,
                .adaptive_k_max = cfg.p5_adaptive_k_max,
                .adaptive_mass_threshold_milli = eff_mass_milli,
                .router_mode = @tagName(cfg.router_mode),
                .router_refresh_interval = cfg.router_refresh_interval,
                .router_inv_temp_milli = try phase5_lock.roundMilliChecked(cfg.router_inv_temp),
                .router_hybrid_alpha_milli = try phase5_lock.roundMilliChecked(cfg.router_hybrid_alpha),
                .router_min_layer_frac_milli = try phase5_lock.roundMilliChecked(cfg.router_min_layer_frac),
                .bg_mode = @tagName(cfg.bg_mode),
                .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
                .bg_log_w_bias_milli = try phase5_lock.roundMilliChecked(cfg.bg_log_w_bias),
                .recall_repr_mode = @tagName(cfg.recall_repr_mode),
                .recall_halo_blocks = cfg.recall_halo_blocks,
                .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
                .native_kv_precision = cfg.native_kv_precision.name(),
                .native_prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.InvalidPromotionLock,
                .weight_quantization = "hint8_pc",
                .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
                .recgen_cadence = 4,
                .seed = cfg.seed,
                .measurement_mode = cfg.measurement_mode,
                .load_drafter = cfg.load_drafter,
                .p5_group_q = cfg.p5_group_q,
                .p5_router_mode = @tagName(cfg.p5_router_mode),
                .p5_cache_policy = @tagName(cfg.p5_cache_policy),
                .p5_miss_policy = eff_miss,
                .pinned_sink_blocks = cfg.p5_pin_sink_blocks,
                .max_visited_nodes = cfg.p5_max_visited_nodes,
                .max_bg_nodes = cfg.p5_max_bg_nodes,
                .query_pool_len = cfg.p5_query_pool_len,
                .phase5_oracle_mode = "none",
                .include_assistant_eos = cfg.include_assistant_eos,
                .release_lower_enc_weights = cfg.release_lower_enc_weights,
            };
        };

        var locked = try phase5_corpus.loadAndVerifyPhase5ConfirmationSuite(
            allocator,
            io,
            man_path,
            cfg.suite_name,
            assets,
            &loaded_lock,
            &.{
                .build_git_sha = cfg.build_git_sha,
                .build_flags = cfg.build_flags,
                .binary_sha256 = bin_sha,
                .native_rfrt_full_sha256 = nat_full_sha,
                .native_rfrt_manifest_sha256 = nat_man_sha,
                .candidate_rfrt_full_sha256 = cand_full_sha,
                .candidate_rfrt_manifest_sha256 = cand_man_sha,
                .dev_selection_criterion = cfg.dev_selection_criterion,
                .source_manifest_sha256 = src_sha,
                .eval_windows_limit = cfg.eval_windows_limit,
                .per_domain_limit = cfg.per_domain_limit,
                .op = rt_op,
                .run_id = cfg.run_id,
                .ledger_path = cfg.ledger_out_path,
            },
        );
        errdefer locked.deinit();

        if (cfg.native_hint8_rfrt_path != null and cfg.photon_rfrt_path != null) {
            const nat_run_id = try std.fmt.allocPrint(allocator, "{s}:native", .{cfg.run_id});
            defer allocator.free(nat_run_id);
            if (try phase5_lock.ledgerContainsRunId(allocator, io, cfg.ledger_out_path, nat_run_id)) {
                return error.DuplicateLedgerRunId;
            }
        }

        const p4_view = try locked.suite.toPhase4EvalSuite(allocator);
        return .{
            .allocator = allocator,
            .eval_suite = p4_view,
            .phase5_suite = locked.suite,
            .lock_verified = true,
            .lock_canonical_sha256 = locked.ticket.lock_canonical_sha256,
            .binary_sha256 = bin_sha,
        };
    }

    const schema_ver = try peekManifestSchemaVersion(allocator, io, man_path);
    if (schema_ver == phase6_corpus.PHASE6_SCHEMA_VERSION) {
        // Phase VI Schema v4 manifest loader (strictly fail-closed on `.holdout` without a verified lock).
        const p6_wins = try phase6_corpus.loadPhase6ManifestSuite(allocator, io, man_path, cfg.suite_name, false);
        errdefer {
            for (p6_wins) |*w| w.deinit(allocator);
            allocator.free(p6_wins);
        }
        if (p6_wins.len == 0) return error.EmptyWindowSet;

        const assets = try resolveG2TokenizerAssets(allocator, io, cfg);
        const man_sha = try phase3_eval.hashFileHex(allocator, io, man_path);

        var out_wins = try allocator.alloc(phase4_corpus.LoadedEvalWindow, p6_wins.len);
        var init_n: usize = 0;
        errdefer {
            for (out_wins[0..init_n]) |*w| w.deinit(allocator);
            allocator.free(out_wins);
        }
        var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (p6_wins, 0..) |w, i| {
            tgt_hasher.update(&w.target_sha256);
            out_wins[i] = .{
                .window_id = try allocator.dupe(u8, w.window_id),
                .domain = phase6DomainToP4(w.domain),
                .is_packed = w.packing == .packed_multi_doc,
                .tokens = try allocator.dupe(u32, w.tokens),
                .prompt_len = w.prompt_len,
                .cont_len = w.cont_len,
                .prompt_sha256 = w.prompt_sha256,
                .target_sha256 = w.target_sha256,
                .window_sha256 = w.window_sha256,
            };
            init_n += 1;
        }
        var tgt_dig: [32]u8 = undefined;
        tgt_hasher.final(&tgt_dig);
        const suite_dup = try allocator.dupe(u8, cfg.suite_name);
        errdefer allocator.free(suite_dup);

        return .{
            .allocator = allocator,
            .eval_suite = .{
                .allocator = allocator,
                .partition = .development,
                .suite_name = suite_dup,
                .manifest_sha256 = man_sha,
                .tokenizer_sha256 = assets.tokenizer_sha256,
                .windows = out_wins,
                .combined_target_sha256 = phase4_corpus.digestToHex(tgt_dig),
            },
            .phase5_suite = null,
            .phase6_windows = p6_wins,
            .lock_verified = false,
            .lock_canonical_sha256 = null,
        };
    }

    if (schema_ver == phase5_corpus.PHASE5_SCHEMA_VERSION) {
        const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
        const phase: phase5_lock.ExecutionPhase = if (cfg.allow_confirmation) .confirmation_eval else .dev_tuning;
        // Without a promotion lock, Schema v3 confirmation manifests fail closed inside loadPhase5EvalSuite!
        var p5_suite = try phase5_corpus.loadPhase5EvalSuite(allocator, io, man_path, cfg.suite_name, assets, phase, null);
        errdefer p5_suite.deinit();
        const p4_view = try p5_suite.toPhase4EvalSuite(allocator);
        return .{
            .allocator = allocator,
            .eval_suite = p4_view,
            .phase5_suite = p5_suite,
            .lock_verified = false,
            .lock_canonical_sha256 = null,
        };
    }

    // Legacy Phase IV Schema v2 path (100% backwards-compatible)
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    const tok_sha = phase3_eval.hashBytesHex(tok_bytes);

    var ckpt_sha_buf: [64]u8 = @splat('0');
    var ckpt_sha_opt: ?[]const u8 = null;
    var ckpt_msha_buf: [64]u8 = @splat('0');
    var ckpt_msha_opt: ?[]const u8 = null;
    if (cfg.allow_confirmation) {
        if (cfg.photon_rfrt_path) |pp| {
            const id = try phase5_lock.computeRfrtIdentity(allocator, io, pp);
            ckpt_sha_buf = id.full_sha256;
            ckpt_sha_opt = &ckpt_sha_buf;
            ckpt_msha_buf = id.manifest_sha256;
            ckpt_msha_opt = &ckpt_msha_buf;
        } else if (cfg.native_hint8_rfrt_path) |np| {
            const id = try phase5_lock.computeRfrtIdentity(allocator, io, np);
            ckpt_sha_buf = id.full_sha256;
            ckpt_sha_opt = &ckpt_sha_buf;
            ckpt_msha_buf = id.manifest_sha256;
            ckpt_msha_opt = &ckpt_msha_buf;
        }
    }

    var suite = try phase4_corpus.loadFrozenEvalSuite(allocator, io, man_path, cfg.suite_name, &tok_sha, .{
        .allow_confirmation = cfg.allow_confirmation,
        .expected_manifest_sha256 = cfg.expected_manifest_sha256,
        .readonly_checkpoint_sha256 = ckpt_sha_opt,
        .expected_checkpoint_sha256 = cfg.expected_checkpoint_sha256,
        .readonly_checkpoint_manifest_sha256 = ckpt_msha_opt,
        .expected_checkpoint_manifest_sha256 = cfg.expected_checkpoint_manifest_sha256,
    });
    errdefer suite.deinit();

    if (suite.partition == .confirmation and ((cfg.eval_windows_limit != 0 and cfg.eval_windows_limit < suite.windows.len) or cfg.per_domain_limit != 0)) {
        return error.IncompleteConfirmationSubsetForbidden;
    }

    return .{
        .allocator = allocator,
        .eval_suite = suite,
        .phase5_suite = null,
        .lock_verified = false,
        .lock_canonical_sha256 = null,
    };
}

pub fn buildG2EvalPhotonConfig(
    cfg: Phase4Config,
    prompt_len: usize,
    cont_len: usize,
    weights_mut: *metal.MetalPhotonWeights,
) phase3_eval.PhotonEvalConfig {
    return .{
        .mode = .rec_gen,
        .recall_k = cfg.recall_k,
        .bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .router_mode = cfg.router_mode,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_hybrid_alpha = cfg.router_hybrid_alpha,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .max_context_tokens = if (cfg.strict_context_limit) cfg.max_context_tokens else @max(cfg.max_context_tokens, prompt_len + cont_len + cfg.alloc_padding),
        .alloc_padding = cfg.alloc_padding,
        .strict_context_limit = cfg.strict_context_limit,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
        .phase5_prefill_mode = cfg.p5_prefill_mode,
        .prefill_group_q = cfg.p5_group_q,
        .local_swa_window_override = cfg.p5_swa_w_override,
        .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
        .p5_router_mode = cfg.p5_router_mode,
        .p5_cache_policy = cfg.p5_cache_policy,
        .p5_miss_policy = cfg.p5_miss_policy,
        .p5_max_visited_nodes = cfg.p5_max_visited_nodes,
        .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = cfg.p5_query_pool_len,
        .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = cfg.p6_sticky_resident_only,
        .p6_retention_policy = cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = cfg.p7_fast_prefill,
        .p6_bg_expand_budget = cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = cfg.p6_decode_router_refresh,
        .release_lower_enc_weights = cfg.release_lower_enc_weights,
        .weights_mut = if (cfg.release_lower_enc_weights) weights_mut else null,
        .include_assistant_eos = cfg.include_assistant_eos,
        .profile_prefill = cfg.profile_prefill,
    };
}

fn appendG2Phase5LedgerExtras(
    buf: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    cfg: Phase4Config,
    verified: *const VerifiedG2Suite,
    res: *const phase3_eval.MultiWindowEvalResult,
) !void {
    if (verified.lock_verified) {
        const lock_sha = verified.lock_canonical_sha256 orelse @as([64]u8, @splat('0'));
        const bin_sha = verified.binary_sha256 orelse @as([64]u8, @splat('0'));
        const rmask_sha = verified.role_masks_bin_sha256 orelse
            (if (verified.phase5_suite) |p5s| p5s.role_masks_bin_sha256 else @as([64]u8, @splat('0')));
        try buf.print(
            allocator,
            ",\"promotion_lock_sha256\":\"{s}\",\"role_masks_bin_sha256\":\"{s}\",\"build_git_sha\":\"{s}\",\"binary_sha256\":\"{s}\"",
            .{ lock_sha, rmask_sha, cfg.build_git_sha, bin_sha },
        );
    }
    if (verified.phase5_suite != null or verified.phase6_windows != null) {
        try buf.print(
            allocator,
            ",\"chat_assistant_only_nll\":{d:.6},\"chat_assistant_only_ppl\":{d:.6},\"chat_assistant_only_tokens\":{d},\"chat_full_transcript_nll\":{d:.6},\"chat_full_transcript_ppl\":{d:.6},\"chat_full_transcript_tokens\":{d},\"excluded_sep_pad_tokens\":{d}",
            .{
                res.chat_assistant_only_nll,
                res.chat_assistant_only_ppl,
                res.chat_assistant_only_tokens,
                res.chat_full_transcript_nll,
                res.chat_full_transcript_ppl,
                res.chat_full_transcript_tokens,
                res.excluded_sep_pad_tokens,
            },
        );
    }
    const wm = res.memory_watermarks;
    const ret_name: []const u8 = if (cfg.p6_retention_policy) |rp| rp.name() else @tagName(cfg.p5_cache_policy);
    try buf.print(
        allocator,
        ",\"wall_ms\":{d:.3},\"m_init_bytes\":{d},\"m_prefill_bytes\":{d},\"m_post_release_bytes\":{d},\"m_decode_bytes\":{d},\"m_peak_bytes\":{d},\"m_final_bytes\":{d},\"peak_bound_kind\":\"{s}\",\"scored_len\":{d},\"last_pos_consumed\":{d},\"session_capacity\":{d},\"rfrt_limit\":{d},\"alloc_padding\":{d},\"auto_padded\":{},\"p6_shortlist_resident_backfill\":{},\"p6_norm_resident_only\":{},\"p6_sticky_resident_only\":{},\"p6_retention_policy\":\"{s}\",\"p6_eligible_blocks_sum\":{d},\"p6_shortlist_total\":{d},\"p6_shortlist_resident\":{d},\"p6_selected_total\":{d},\"p6_selected_resident\":{d},\"p6_selected_evicted\":{d},\"p6_delivered_exact_blocks\":{d},\"p6_delivered_bg_nodes\":{d},\"p6_bg_overflow_drops\":{d}",
        .{
            res.wall_ms,
            wm.m_init_bytes,
            wm.m_prefill_bytes,
            wm.m_post_release_bytes,
            wm.m_decode_bytes,
            wm.m_peak_bytes,
            wm.m_final_bytes,
            wm.peak_bound_kind.name(),
            res.allocation_scope.scored_len,
            res.allocation_scope.last_pos_consumed,
            res.allocation_scope.session_capacity,
            res.allocation_scope.rfrt_limit,
            res.allocation_scope.alloc_padding,
            res.allocation_scope.auto_padded,
            cfg.p6_shortlist_resident_backfill,
            cfg.p6_norm_resident_only,
            cfg.p6_sticky_resident_only,
            ret_name,
            res.p6_eligible_blocks_sum,
            res.p6_shortlist_total,
            res.p6_shortlist_resident,
            res.p6_selected_total,
            res.p6_selected_resident,
            res.p6_selected_evicted,
            res.p6_delivered_exact_blocks,
            res.p6_delivered_bg_nodes,
            res.p6_bg_overflow_drops,
        },
    );
    const pp = res.prefill_profile;
    try buf.print(
        allocator,
        ",\"p7_sdpa_opt_stage\":{d},\"p7_fast_prefill\":{},\"prefill_group_q\":{d},\"p6_bg_expand_budget\":{d},\"p6_decode_router_refresh\":{d},\"p7_profile_prefill_stages\":{},\"prefill_gpu_kernel_ms\":{d:.3},\"prefill_gpu_wait_ms\":{d:.3},\"prefill_sync_waits\":{d},\"stage_lower_enc_proj_ms\":{d:.3},\"stage_gdn_layers_ms\":{d:.3},\"stage_p6_stage1_extrema_shortlist_ms\":{d:.3},\"stage_p6_stage2_score_ms\":{d:.3},\"stage_p6_submod_select_bg_emit_ms\":{d:.3},\"stage_p6_sdpa_frontier_ms\":{d:.3},\"stage_block_commit_summary_quant_ms\":{d:.3},\"stage_cache_dir_blits_sync_ms\":{d:.3}",
        .{
            cfg.p7_sdpa_opt_stage,
            cfg.p7_fast_prefill,
            cfg.p5_group_q,
            cfg.p6_bg_expand_budget,
            cfg.p6_decode_router_refresh,
            cfg.p7_profile_prefill_stages,
            @as(f64, @floatFromInt(pp.gpu_kernel_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.gpu_wait_ns)) / 1_000_000.0,
            pp.gpu_sync_waits,
            @as(f64, @floatFromInt(pp.stage_lower_enc_proj_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_gdn_layers_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_stage1_extrema_shortlist_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_stage2_score_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_submod_select_bg_emit_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_sdpa_frontier_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_block_commit_summary_quant_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_cache_dir_blits_sync_ns)) / 1_000_000.0,
        },
    );
}

fn writeG2LedgerLine(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase4Config,
    lock_verified: bool,
    line: []const u8,
) !void {
    if (lock_verified) {
        try phase5_lock.validatePhase5LedgerPath(cfg.ledger_out_path);
        try phase5_lock.appendLedgerLineAtomic(allocator, io, cfg.ledger_out_path, line, true);
    } else {
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, line);
    }
}

/// Strict Fail-Closed Frozen-Manifest Evaluation with Per-Domain Breakdown & Paired 95% Bootstrap CI!
fn runG2Eval(
    allocator: std.mem.Allocator,
    io: Io,
    ts_str: []const u8,
    cfg: Phase4Config,
) !void {
    var verified = try verifyAndLoadG2EvalSuite(allocator, io, cfg);
    defer verified.deinit();
    const suite = &verified.eval_suite;

    // Build filtered indices (either full suite, per-domain balanced dev subset, or prefix limit)
    var sel_indices: std.ArrayList(usize) = .empty;
    defer sel_indices.deinit(allocator);
    if (cfg.per_domain_limit > 0) {
        var dom_taken: [phase4_corpus.DomainKind.ALL.len]usize = @splat(0);
        for (suite.windows, 0..) |w, wi| {
            const di = w.domain.idx();
            if (dom_taken[di] < cfg.per_domain_limit) {
                try sel_indices.append(allocator, wi);
                dom_taken[di] += 1;
            }
        }
    } else {
        const n_lim = if (cfg.eval_windows_limit > 0 and cfg.eval_windows_limit < suite.windows.len)
            cfg.eval_windows_limit
        else
            suite.windows.len;
        for (0..n_lim) |wi| try sel_indices.append(allocator, wi);
    }
    const n_eval = sel_indices.items.len;

    // Build DocumentWindowSet view over the exact verified frozen windows
    var full_ws = try suite.toDocumentWindowSet(allocator);
    defer full_ws.deinit();
    const sel_doc_wins = try allocator.alloc(phase3_eval.DocumentWindow, n_eval);
    defer allocator.free(sel_doc_wins);
    const sel_eval_wins = try allocator.alloc(phase4_corpus.LoadedEvalWindow, n_eval);
    defer allocator.free(sel_eval_wins);
    for (sel_indices.items, 0..) |src_i, dst_i| {
        sel_doc_wins[dst_i] = full_ws.windows[src_i];
        sel_eval_wins[dst_i] = suite.windows[src_i];
    }
    const sub_ws = phase3_eval.DocumentWindowSet{
        .allocator = allocator,
        .partition = full_ws.partition,
        .corpus_dir = full_ws.corpus_dir,
        .windows = sel_doc_wins,
        .combined_sha256 = full_ws.combined_sha256,
        .files_scanned = 1,
    };

    const prompt_len = suite.windows[0].prompt_len;
    const cont_len = suite.windows[0].cont_len;
    const gate_tag: []const u8 = if (verified.lock_verified) "P5-G7" else "P4-G2";

    var sel_role_masks_buf: ?[][]const u8 = null;
    defer if (sel_role_masks_buf) |rm| allocator.free(rm);
    if (verified.phase5_suite) |*p5s| {
        const rm = try allocator.alloc([]const u8, n_eval);
        for (sel_indices.items, 0..) |src_i, dst_i| {
            rm[dst_i] = std.mem.sliceAsBytes(p5s.windows[src_i].roles);
        }
        sel_role_masks_buf = rm;
    } else if (verified.phase6_windows) |p6w| {
        const rm = try allocator.alloc([]const u8, n_eval);
        for (sel_indices.items, 0..) |src_i, dst_i| {
            rm[dst_i] = std.mem.sliceAsBytes(p6w[src_i].roles);
        }
        sel_role_masks_buf = rm;
    }
    const sel_role_masks: ?[]const []const u8 = sel_role_masks_buf;

    std.debug.print("  [{s} Frozen Eval] partition={s} suite={s} ({d}/{d} wins, {d} targets, masked={}) | manifest_sha={s} | tgt_sha={s}\n", .{
        gate_tag, @tagName(suite.partition), suite.suite_name, n_eval, suite.windows.len, n_eval * cont_len, sel_role_masks != null, suite.manifest_sha256[0..16], suite.combined_target_sha256[0..16],
    });

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const printPerDomain = struct {
        fn run(wins: []const phase4_corpus.LoadedEvalWindow, per_nll: []const f64, tag: []const u8) void {
            var sums: [phase4_corpus.DomainKind.ALL.len]f64 = @splat(0.0);
            var cnts: [phase4_corpus.DomainKind.ALL.len]usize = @splat(0);
            for (wins, per_nll) |w, nll| {
                sums[w.domain.idx()] += nll;
                cnts[w.domain.idx()] += 1;
            }
            std.debug.print("    [{s} per-domain PPL]", .{tag});
            for (phase4_corpus.DomainKind.ALL) |dom| {
                if (cnts[dom.idx()] > 0) {
                    const m = sums[dom.idx()] / @as(f64, @floatFromInt(cnts[dom.idx()]));
                    std.debug.print(" {s}={d:.3}(n={d})", .{ @tagName(dom), @exp(m), cnts[dom.idx()] });
                }
            }
            std.debug.print("\n", .{});
        }
    }.run;

    const printMaskedChat = struct {
        fn run(res: *const phase3_eval.MultiWindowEvalResult, tag: []const u8) void {
            if (res.excluded_sep_pad_tokens > 0 or res.chat_assistant_only_tokens > 0 or res.chat_full_transcript_tokens > 0) {
                std.debug.print(
                    "    [{s} masked chat] full_nll={d:.5} full_ppl={d:.4} (n={d}) | asst_nll={d:.5} asst_ppl={d:.4} (n={d}) | excl_sep_pad={d}\n",
                    .{
                        tag,
                        res.chat_full_transcript_nll,
                        res.chat_full_transcript_ppl,
                        res.chat_full_transcript_tokens,
                        res.chat_assistant_only_nll,
                        res.chat_assistant_only_ppl,
                        res.chat_assistant_only_tokens,
                        res.excluded_sep_pad_tokens,
                    },
                );
            }
        }
    }.run;

    var native_res: ?phase3_eval.MultiWindowEvalResult = null;
    defer if (native_res) |*nr| nr.deinit();

    if (cfg.native_hint8_rfrt_path) |npath| {
        native_res = if (cfg.native_hybrid_exact)
            try phase3_eval.evalMultiWindowNativeHybridExactWithRoleMasks(
                allocator,
                io,
                &device,
                &photon_kernels,
                npath,
                &sub_ws,
                prompt_len,
                cont_len,
                cfg.native_kv_precision,
                cfg.native_prefill_chunk,
                sel_role_masks,
                cfg.include_assistant_eos,
            )
        else
            try phase3_eval.evalMultiWindowNativeWithRoleMasks(
                allocator,
                io,
                &device,
                &photon_kernels,
                npath,
                &sub_ws,
                prompt_len,
                cont_len,
                cfg.native_kv_precision,
                cfg.native_prefill_chunk,
                sel_role_masks,
                cfg.include_assistant_eos,
            );
        const nr = &native_res.?;
        const nat_model_tag: []const u8 = if (cfg.native_hybrid_exact) "native_hybrid_exact" else "native_hint8";
        std.debug.print("  [Native {s} kv={s} chunk={d}] PPL={d:.4} (worst={d:.4}) | prefill={d:.1}ms | dec={d:.2} tok/s | wall={d:.1}ms | peak={d:.2} GiB ({s}) phys={d:.2} GiB drv={d:.2} GiB\n", .{
            nat_model_tag, cfg.native_kv_precision.name(), cfg.native_prefill_chunk, nr.ppl, nr.worst_window_ppl, nr.prefill_ms_median, nr.decode_tok_s, nr.wall_ms,
            @as(f64, @floatFromInt(nr.memory_watermarks.m_peak_bytes)) / (1024.0 * 1024.0 * 1024.0),
            nr.memory_watermarks.peak_bound_kind.name(),
            @as(f64, @floatFromInt(nr.host_phys_footprint_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(nr.metal_driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        printPerDomain(sel_eval_wins, nr.per_window_nll, nat_model_tag);
        printMaskedChat(nr, nat_model_tag);

        var per_w_json: std.ArrayList(u8) = .empty;
        defer per_w_json.deinit(allocator);
        try per_w_json.append(allocator, '[');
        for (nr.per_window_nll, 0..) |wn, wi| {
            try per_w_json.print(allocator, "{s}{d:.6}", .{ if (wi > 0) "," else "", wn });
        }
        try per_w_json.append(allocator, ']');

        const nat_run_id_owned: ?[]u8 = if (verified.lock_verified and cfg.photon_rfrt_path != null)
            try std.fmt.allocPrint(allocator, "{s}:native", .{cfg.run_id})
        else
            null;
        defer if (nat_run_id_owned) |s| allocator.free(s);
        const nat_run_id: []const u8 = nat_run_id_owned orelse cfg.run_id;

        var rec_buf: std.ArrayList(u8) = .empty;
        defer rec_buf.deinit(allocator);
        try rec_buf.print(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"{s}\",\"utc\":\"{s}\",\"model\":\"{s}\",\"kv_prec\":\"{s}\",\"pref_chunk\":{d},\"partition\":\"{s}\",\"suite\":\"{s}\",\"manifest_sha\":\"{s}\",\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"ppl\":{d:.6},\"worst_ppl\":{d:.6},\"per_win_nll\":{s},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"ord_p50_ms\":{d:.3},\"ord_p95_ms\":{d:.3},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d}",
            .{ nat_run_id, gate_tag, ts_str, nat_model_tag, cfg.native_kv_precision.name(), cfg.native_prefill_chunk, @tagName(suite.partition), suite.suite_name, suite.manifest_sha256, n_eval, prompt_len, cont_len, nr.total_targets, nr.target_hash, nr.ppl, nr.worst_window_ppl, per_w_json.items, nr.prefill_ms_median, nr.decode_tok_s, nr.ordinary_p50_ms, nr.ordinary_p95_ms, nr.host_phys_footprint_bytes, nr.metal_tracked_bytes, nr.metal_driver_bytes },
        );
        try appendG2Phase5LedgerExtras(&rec_buf, allocator, cfg, &verified, nr);
        try rec_buf.append(allocator, '}');
        try writeG2LedgerLine(allocator, io, cfg, verified.lock_verified, rec_buf.items);
    }

    if (cfg.photon_rfrt_path) |ppath| {
        var loaded = try loadPhotonWeights(allocator, io, &device, ppath);
        defer loaded.weights.deinit();

        var eval_cfg = buildG2EvalPhotonConfig(cfg, prompt_len, cont_len, &loaded.weights);
        eval_cfg.role_masks = sel_role_masks;
        var cand = try phase3_eval.evalMultiWindowPhoton(
            allocator,
            &device,
            &photon_kernels,
            &loaded.weights,
            &sub_ws,
            prompt_len,
            cont_len,
            eval_cfg,
            cfg.model_label,
        );
        defer cand.deinit();

        var per_w_json: std.ArrayList(u8) = .empty;
        defer per_w_json.deinit(allocator);
        try per_w_json.append(allocator, '[');
        for (cand.per_window_nll, 0..) |wn, wi| {
            try per_w_json.print(allocator, "{s}{d:.6}", .{ if (wi > 0) "," else "", wn });
        }
        try per_w_json.append(allocator, ']');

        const avg_bg_nodes: f64 = if (cand.one_softmax_bg_dispatches > 0)
            @as(f64, @floatFromInt(cand.one_softmax_bg_chunks_attended)) / @as(f64, @floatFromInt(cand.one_softmax_bg_dispatches))
        else
            0.0;

        if (native_res) |*nr| {
            if (nr.total_targets != cand.total_targets or !std.mem.eql(u8, &nr.target_hash, &cand.target_hash)) {
                return error.TargetSequenceMismatch;
            }
            const ci = try phase3_eval.computePairedBootstrapCi(allocator, nr.per_window_nll, cand.per_window_nll, 2000, cfg.seed);
            std.debug.print("  [PHOTON {s} repr={s} bg={s}(avg_nodes={d:.1})] PPL={d:.4} (delta={d:.2}% 95%CI [{d:.2}%, {d:.2}%]) | prefill={d:.1}ms | dec={d:.2} tok/s (p50={d:.1}ms p95={d:.1}ms) | ckv={d}/{d} (demote={d} fb={d}) | low_enc={d} | phys={d:.2} GiB drv={d:.2} GiB\n", .{
                cfg.model_label, @tagName(cfg.recall_repr_mode), @tagName(cfg.bg_mode), avg_bg_nodes, cand.ppl, ci.rel_ppl_delta * 100.0, ci.rel_ppl_delta_ci_lo * 100.0, ci.rel_ppl_delta_ci_hi * 100.0,
                cand.prefill_ms_median, cand.decode_tok_s, cand.ordinary_p50_ms, cand.ordinary_p95_ms, cand.compressed_kv_hits, cand.compressed_kv_hits + cand.compressed_kv_misses, cand.compressed_kv_bg_demoted_misses, cand.compressed_kv_fallback_blocks, cand.lower_enc_decode_dispatches,
                @as(f64, @floatFromInt(cand.host_phys_footprint_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(cand.metal_driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
            printPerDomain(sel_eval_wins, cand.per_window_nll, cfg.model_label);
            printMaskedChat(&cand, cfg.model_label);

            var rec_buf: std.ArrayList(u8) = .empty;
            defer rec_buf.deinit(allocator);
            try rec_buf.print(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"{s}\",\"utc\":\"{s}\",\"model\":\"{s}\",\"ckpt_manifest_sha\":\"{s}\",\"partition\":\"{s}\",\"suite\":\"{s}\",\"manifest_sha\":\"{s}\",\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"repr\":\"{s}\",\"halo_blks\":{d},\"kv_cap_mib\":{d},\"avg_bg_nodes\":{d:.2},\"ckv_hits\":{d},\"ckv_misses\":{d},\"ckv_bg_demoted_misses\":{d},\"ckv_fallback_blocks\":{d}",
                .{ cfg.run_id, gate_tag, ts_str, cfg.model_label, loaded.manifest_sha, @tagName(suite.partition), suite.suite_name, suite.manifest_sha256, @tagName(cfg.router_mode), cfg.recall_k, @tagName(cfg.bg_mode), @tagName(cfg.recall_repr_mode), cfg.recall_halo_blocks, cfg.recall_kv_cache_cap_mib, avg_bg_nodes, cand.compressed_kv_hits, cand.compressed_kv_misses, cand.compressed_kv_bg_demoted_misses, cand.compressed_kv_fallback_blocks },
            );
            try rec_buf.print(
                allocator,
                ",\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"ppl\":{d:.6},\"worst_ppl\":{d:.6},\"rel_ppl_delta\":{d:.6},\"rel_ppl_ci_lo\":{d:.6},\"rel_ppl_ci_hi\":{d:.6},\"per_win_nll\":{s},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"ord_p50_ms\":{d:.3},\"ord_p95_ms\":{d:.3},\"bnd_p50_ms\":{d:.3},\"lower_enc_disp\":{d},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d}",
                .{ n_eval, prompt_len, cont_len, cand.total_targets, cand.target_hash, cand.ppl, cand.worst_window_ppl, ci.rel_ppl_delta, ci.rel_ppl_delta_ci_lo, ci.rel_ppl_delta_ci_hi, per_w_json.items, cand.prefill_ms_median, cand.decode_tok_s, cand.ordinary_p50_ms, cand.ordinary_p95_ms, cand.boundary_p50_ms, cand.lower_enc_decode_dispatches, cand.host_phys_footprint_bytes, cand.metal_tracked_bytes, cand.metal_driver_bytes },
            );
            try appendG2Phase5LedgerExtras(&rec_buf, allocator, cfg, &verified, &cand);
            try rec_buf.append(allocator, '}');
            try writeG2LedgerLine(allocator, io, cfg, verified.lock_verified, rec_buf.items);
        } else {
            std.debug.print("  [PHOTON {s} repr={s} bg={s}(avg_nodes={d:.1})] PPL={d:.4} (worst={d:.4}) | prefill={d:.1}ms | dec={d:.2} tok/s (p50={d:.1}ms p95={d:.1}ms) | ckv={d}/{d} (demote={d} fb={d}) | low_enc={d} | phys={d:.2} GiB drv={d:.2} GiB\n", .{
                cfg.model_label, @tagName(cfg.recall_repr_mode), @tagName(cfg.bg_mode), avg_bg_nodes, cand.ppl, cand.worst_window_ppl, cand.prefill_ms_median, cand.decode_tok_s, cand.ordinary_p50_ms, cand.ordinary_p95_ms, cand.compressed_kv_hits, cand.compressed_kv_hits + cand.compressed_kv_misses, cand.compressed_kv_bg_demoted_misses, cand.compressed_kv_fallback_blocks, cand.lower_enc_decode_dispatches,
                @as(f64, @floatFromInt(cand.host_phys_footprint_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(cand.metal_driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
            printPerDomain(sel_eval_wins, cand.per_window_nll, cfg.model_label);
            printMaskedChat(&cand, cfg.model_label);

            var rec_buf: std.ArrayList(u8) = .empty;
            defer rec_buf.deinit(allocator);
            try rec_buf.print(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"{s}\",\"utc\":\"{s}\",\"model\":\"{s}\",\"ckpt_manifest_sha\":\"{s}\",\"partition\":\"{s}\",\"suite\":\"{s}\",\"manifest_sha\":\"{s}\",\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"repr\":\"{s}\",\"halo_blks\":{d},\"kv_cap_mib\":{d},\"avg_bg_nodes\":{d:.2},\"ckv_hits\":{d},\"ckv_misses\":{d},\"ckv_bg_demoted_misses\":{d},\"ckv_fallback_blocks\":{d}",
                .{ cfg.run_id, gate_tag, ts_str, cfg.model_label, loaded.manifest_sha, @tagName(suite.partition), suite.suite_name, suite.manifest_sha256, @tagName(cfg.router_mode), cfg.recall_k, @tagName(cfg.bg_mode), @tagName(cfg.recall_repr_mode), cfg.recall_halo_blocks, cfg.recall_kv_cache_cap_mib, avg_bg_nodes, cand.compressed_kv_hits, cand.compressed_kv_misses, cand.compressed_kv_bg_demoted_misses, cand.compressed_kv_fallback_blocks },
            );
            try rec_buf.print(
                allocator,
                ",\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"ppl\":{d:.6},\"worst_ppl\":{d:.6},\"per_win_nll\":{s},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"ord_p50_ms\":{d:.3},\"ord_p95_ms\":{d:.3},\"bnd_p50_ms\":{d:.3},\"lower_enc_disp\":{d},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d}",
                .{ n_eval, prompt_len, cont_len, cand.total_targets, cand.target_hash, cand.ppl, cand.worst_window_ppl, per_w_json.items, cand.prefill_ms_median, cand.decode_tok_s, cand.ordinary_p50_ms, cand.ordinary_p95_ms, cand.boundary_p50_ms, cand.lower_enc_decode_dispatches, cand.host_phys_footprint_bytes, cand.metal_tracked_bytes, cand.metal_driver_bytes },
            );
            try appendG2Phase5LedgerExtras(&rec_buf, allocator, cfg, &verified, &cand);
            try rec_buf.append(allocator, '}');
            try writeG2LedgerLine(allocator, io, cfg, verified.lock_verified, rec_buf.items);
        }
    }
}

/// Phase IV (P4-G3): Matched A–F Exact Candidate K/V Oracle, Halo Sweep, and Bounded-Memory INT8 KV Evaluation!
/// Isolates block selection vs historical representation on identical needle trials and fixed Mode-A selection traces.
fn runG3RecallOracle(
    allocator: std.mem.Allocator,
    io: Io,
    ts_str: []const u8,
    cfg: Phase4Config,
) !void {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);

    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    const min_filler_sents: usize = if (cfg.needle_prompt_len >= 12288)
        640
    else if (cfg.needle_prompt_len >= 3072)
        145
    else
        32;
    const needle_seed: u64 = if (cfg.allow_confirmation) cfg.seed +% 0xC0FF_EE00 else cfg.seed;
    const part_tag: []const u8 = if (cfg.allow_confirmation) "confirmation" else "development";

    const trials = try phase3_eval.buildNeedleTrials(
        allocator,
        &bpe,
        cfg.needle_trials,
        min_filler_sents,
        128,
        16,
        needle_seed,
        true,
    );
    defer {
        for (trials) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    std.debug.print("  [P4-G3 Recall Oracle] partition={s} trials={d} target_prompt_len={d} (filler_sents={d}) K={d} bg={s}\n", .{
        part_tag, trials.len, cfg.needle_prompt_len, min_filler_sents, cfg.recall_k, @tagName(cfg.bg_mode),
    });

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // Mode F: Native HINT8 reference (when provided)
    if (cfg.native_hint8_rfrt_path) |npath| {
        var nat = try phase3_eval.runNeedleSuiteNative(allocator, io, &device, &photon_kernels, npath, &bpe, trials, 24);
        defer nat.deinit();
        std.debug.print("  [Mode F: Native HINT8] ans={d}/{d} ({d:.1}%) | pref={d:.1}ms | dec={d:.2} tok/s\n", .{
            nat.answer_pass, nat.n_trials, nat.answer_acc * 100.0, nat.mean_prefill_ms, nat.mean_decode_tok_s,
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P4-G3\",\"utc\":\"{s}\",\"mode\":\"F_native\",\"model\":\"native_hint8\",\"partition\":\"{s}\",\"prompt_len\":{d},\"n_trials\":{d},\"ans_pass\":{d},\"ans_acc\":{d:.4},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3}}}",
            .{ cfg.run_id, ts_str, part_tag, cfg.needle_prompt_len, nat.n_trials, nat.answer_pass, nat.answer_acc, nat.mean_prefill_ms, nat.mean_decode_tok_s },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }

    const ppath = cfg.photon_rfrt_path orelse return;
    var loaded = try loadPhotonWeights(allocator, io, &device, ppath);
    defer loaded.weights.deinit();

    // Record exact selected blocks per trial from Mode A so Mode C replays the IDENTICAL fixed trace!
    const mode_a_sel = try allocator.alloc([photon.MAX_SPARSE_RECALL_K]u32, trials.len);
    defer allocator.free(mode_a_sel);
    const mode_a_cnt = try allocator.alloc(usize, trials.len);
    defer allocator.free(mode_a_cnt);
    for (mode_a_sel) |*arr| arr.* = @splat(0);
    @memset(mode_a_cnt, 0);

    const ModeSpec = struct {
        tag: []const u8,
        router: generation.SparseRouterMode,
        repr: generation.RecallRepresentationMode,
        bg: generation.OneSoftmaxBgMode,
        halo_blks: u32,
        kv_cap_mib: u32,
        measure_kv_fid: bool,
        record_sel_trace: bool,
        use_mode_a_trace: bool,
    };

    const specs = [_]ModeSpec{
        .{ .tag = "A_mean_key_q_stateless_H16", .router = .mean_key_q, .repr = .stateless_halo, .bg = cfg.bg_mode, .halo_blks = 1, .kv_cap_mib = 0, .measure_kv_fid = true, .record_sel_trace = true, .use_mode_a_trace = false },
        .{ .tag = "B_needle_oracle_stateless_H16", .router = .needle_oracle, .repr = .stateless_halo, .bg = cfg.bg_mode, .halo_blks = 1, .kv_cap_mib = 0, .measure_kv_fid = false, .record_sel_trace = false, .use_mode_a_trace = false },
        .{ .tag = "C_fixedA_exact_kv_oracle", .router = .fixed_trace, .repr = .exact_kv_oracle, .bg = cfg.bg_mode, .halo_blks = 1, .kv_cap_mib = 0, .measure_kv_fid = false, .record_sel_trace = false, .use_mode_a_trace = true },
        .{ .tag = "D_needle_oracle_exact_kv_oracle", .router = .needle_oracle, .repr = .exact_kv_oracle, .bg = cfg.bg_mode, .halo_blks = 1, .kv_cap_mib = 0, .measure_kv_fid = false, .record_sel_trace = false, .use_mode_a_trace = false },
        .{ .tag = "E_dense_exact_kv_oracle", .router = .mean_key_q, .repr = .dense_exact_kv_oracle, .bg = .none, .halo_blks = 1, .kv_cap_mib = 0, .measure_kv_fid = false, .record_sel_trace = false, .use_mode_a_trace = false },
        .{ .tag = "H_halo_H64_stateless", .router = .mean_key_q, .repr = .stateless_halo, .bg = cfg.bg_mode, .halo_blks = 4, .kv_cap_mib = 0, .measure_kv_fid = true, .record_sel_trace = false, .use_mode_a_trace = false },
        .{ .tag = "H_halo_H128_stateless", .router = .mean_key_q, .repr = .stateless_halo, .bg = cfg.bg_mode, .halo_blks = 8, .kv_cap_mib = 0, .measure_kv_fid = false, .record_sel_trace = false, .use_mode_a_trace = false },
        .{ .tag = "S_compressed_kv_i8_256MiB", .router = .mean_key_q, .repr = .compressed_kv_int8, .bg = cfg.bg_mode, .halo_blks = 1, .kv_cap_mib = 256, .measure_kv_fid = true, .record_sel_trace = false, .use_mode_a_trace = false },
        .{ .tag = "S_compressed_kv_i8_512MiB", .router = .mean_key_q, .repr = .compressed_kv_int8, .bg = cfg.bg_mode, .halo_blks = 1, .kv_cap_mib = 512, .measure_kv_fid = false, .record_sel_trace = false, .use_mode_a_trace = false },
    };

    var max_p: usize = 0;
    for (trials) |t| if (t.prompt_tokens.len > max_p) {
        max_p = t.prompt_tokens.len;
    };
    const max_ctx = @max(cfg.max_context_tokens, max_p + 96);

    for (specs) |sp| {
        if (sp.repr == .dense_exact_kv_oracle and cfg.needle_skip_dense_e) continue;
        if (cfg.needle_skip_halo_sweep and sp.halo_blks > 1) continue;
        // On confirmation partition, run only deployable production modes (A baseline + S compressed INT8 KV) — never oracles!
        if (cfg.allow_confirmation and (sp.repr.isDiagnosticOracle() or sp.router == .needle_oracle or sp.router == .fixed_trace or sp.halo_blks > 1)) continue;
        // Skip duplicate 512 MiB cap when 256 MiB already fits 100% of context (<= 4K)!
        if (sp.kv_cap_mib == 512 and cfg.needle_prompt_len <= 4096) continue;
        // Avoid allocating full 16K exact oracle buffer during fidelity probe if huge; only probe on <= 4K or explicit oracle modes
        const do_fid = sp.measure_kv_fid and (cfg.needle_prompt_len <= 4096);

        var sess = try metal.MetalSession.init(allocator, &device, &photon_kernels, &loaded.weights, .{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = cfg.recall_k,
            .one_softmax_bg_mode = sp.bg,
            .bg_log_w_bias = cfg.bg_log_w_bias,
            .sparse_router_mode = sp.router,
            .router_refresh_interval = cfg.router_refresh_interval,
            .router_inv_temp = cfg.router_inv_temp,
            .router_min_layer_frac = cfg.router_min_layer_frac,
            .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
            .recall_repr_mode = sp.repr,
            .recall_halo_blocks = sp.halo_blks,
            .recall_kv_cache_cap_mib = sp.kv_cap_mib,
            .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
            .capture_exact_kv_diagnostic = do_fid,
        });
        defer sess.deinit();

        var pass_cnt: usize = 0;
        var sum_rec: f64 = 0.0;
        var hit_cnt: usize = 0;
        var all_hit_cnt: usize = 0;
        var sum_pref: f64 = 0.0;
        var sum_tps: f64 = 0.0;
        var sum_kcos: f64 = 0.0;
        var sum_vcos: f64 = 0.0;
        var sum_kl2: f64 = 0.0;
        var sum_vl2: f64 = 0.0;
        var fid_cnt: usize = 0;
        var total_low: u64 = 0;
        var total_hits: u64 = 0;
        var total_misses: u64 = 0;

        for (trials, 0..) |*tr, ti| {
            const trial_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(trial_pool);

            if (sp.router == .needle_oracle) {
                sess.config.oracle_target_blocks = tr.target_blocks[0..tr.num_target_blocks];
            } else {
                sess.config.oracle_target_blocks = &.{};
            }
            if (sp.use_mode_a_trace) {
                sess.config.fixed_recall_blocks = mode_a_sel[ti][0..mode_a_cnt[ti]];
            } else {
                sess.config.fixed_recall_blocks = &.{};
            }

            var ts0: std.c.timespec = undefined;
            sess.gpu_stats.reset();
            const gs_before = sess.gpu_stats;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const t_p0 = @as(i128, ts0.sec) * std.time.ns_per_s + @as(i128, ts0.nsec);
            try sess.prefill(tr.prompt_tokens);
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const t_p1 = @as(i128, ts0.sec) * std.time.ns_per_s + @as(i128, ts0.nsec);
            sum_pref += @as(f64, @floatFromInt(t_p1 -| t_p0)) / 1_000_000.0;
            _ = sess.releaseLowerEncoders();

            const sel_blks = sess.activeRecallBlocks();
            if (sp.record_sel_trace) {
                const n_copy = @min(sel_blks.len, photon.MAX_SPARSE_RECALL_K);
                @memcpy(mode_a_sel[ti][0..n_copy], sel_blks[0..n_copy]);
                mode_a_cnt[ti] = n_copy;
            }
            if (do_fid and ti < 4 and sel_blks.len > 0) {
                const fid = try sess.measureRecallKvFidelityVsExactOracle(allocator);
                if (fid.n_layers_measured > 0) {
                    sum_kcos += fid.mean_k_cos;
                    sum_vcos += fid.mean_v_cos;
                    sum_kl2 += fid.mean_k_rel_l2;
                    sum_vl2 += fid.mean_v_rel_l2;
                    fid_cnt += 1;
                }
            }

            var hits: usize = 0;
            if (sp.repr == .dense_exact_kv_oracle) {
                hits = tr.num_target_blocks;
            } else {
                for (tr.target_blocks[0..tr.num_target_blocks]) |tb| {
                    for (sel_blks) |sb| {
                        if (sb == tb) {
                            hits += 1;
                            break;
                        }
                    }
                }
            }
            const rec_ratio = if (tr.num_target_blocks > 0) @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(tr.num_target_blocks)) else 0.0;
            sum_rec += rec_ratio;
            if (hits > 0) hit_cnt += 1;
            if (hits == tr.num_target_blocks and tr.num_target_blocks > 0) all_hit_cnt += 1;

            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const t_d0 = @as(i128, ts0.sec) * std.time.ns_per_s + @as(i128, ts0.nsec);
            var gen = try sess.generate(allocator, .{ .max_new_tokens = 24 });
            defer gen.deinit();
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
            const t_d1 = @as(i128, ts0.sec) * std.time.ns_per_s + @as(i128, ts0.nsec);
            const d_ms = @as(f64, @floatFromInt(t_d1 -| t_d0)) / 1_000_000.0;
            if (d_ms > 0.0) sum_tps += (@as(f64, @floatFromInt(gen.tokens.len)) * 1000.0) / d_ms;

            const text = try bpe.decode(allocator, gen.tokens);
            defer allocator.free(text);
            if (phase3_eval.checkNeedleAnswer(text, tr)) pass_cnt += 1;

            const gs_trial = try metal.photon_runtime.MetalGpuStats.diffChecked(sess.gpu_stats, gs_before);
            total_low += gs_trial.lower_encoder_decode_dispatches;
            total_hits += gs_trial.compressed_kv_hits;
            total_misses += gs_trial.compressed_kv_misses;
        }

        const nf: f64 = @floatFromInt(@max(trials.len, 1));
        const mrep = sess.memoryReport();
        const kcos = if (fid_cnt > 0) sum_kcos / @as(f64, @floatFromInt(fid_cnt)) else -1.0;
        const vcos = if (fid_cnt > 0) sum_vcos / @as(f64, @floatFromInt(fid_cnt)) else -1.0;
        const kl2 = if (fid_cnt > 0) sum_kl2 / @as(f64, @floatFromInt(fid_cnt)) else -1.0;
        const vl2 = if (fid_cnt > 0) sum_vl2 / @as(f64, @floatFromInt(fid_cnt)) else -1.0;

        std.debug.print("  [{s: <32}] ans={d: >2}/{d} ({d: >5.1}%) | RecBlk={d: >5.1}% AllReq={d: >5.1}% | Kcos={d:.4} Vcos={d:.4} | dec={d: >5.2} tok/s | ckv={d}/{d} ({d:.1} MiB) | low={d}\n", .{
            sp.tag, pass_cnt, trials.len, (@as(f64, @floatFromInt(pass_cnt)) / nf) * 100.0,
            (sum_rec / nf) * 100.0, (@as(f64, @floatFromInt(all_hit_cnt)) / nf) * 100.0,
            kcos, vcos, sum_tps / nf, total_hits, total_hits + total_misses,
            @as(f64, @floatFromInt(mrep.compressed_kv_allocated_bytes)) / (1024.0 * 1024.0), total_low,
        });

        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P4-G3\",\"utc\":\"{s}\",\"mode\":\"{s}\",\"model\":\"{s}\",\"partition\":\"{s}\",\"prompt_len\":{d},\"k\":{d},\"bg\":\"{s}\",\"halo_blks\":{d},\"kv_cap_mib\":{d},\"n_trials\":{d},\"ans_pass\":{d},\"ans_acc\":{d:.4},\"rec_blk\":{d:.4},\"hit_any\":{d:.4},\"all_req\":{d:.4},\"k_cos\":{d:.5},\"v_cos\":{d:.5},\"k_rel_l2\":{d:.5},\"v_rel_l2\":{d:.5},\"ckv_hits\":{d},\"ckv_misses\":{d},\"ckv_bytes\":{d},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"lower_enc_disp\":{d},\"phys_bytes\":{d}}}",
            .{
                cfg.run_id, ts_str, sp.tag, cfg.model_label, part_tag, cfg.needle_prompt_len, cfg.recall_k, @tagName(sp.bg), sp.halo_blks, sp.kv_cap_mib,
                trials.len, pass_cnt, @as(f64, @floatFromInt(pass_cnt)) / nf, sum_rec / nf, @as(f64, @floatFromInt(hit_cnt)) / nf, @as(f64, @floatFromInt(all_hit_cnt)) / nf,
                kcos, vcos, kl2, vl2, total_hits, total_misses, mrep.compressed_kv_allocated_bytes, sum_pref / nf, sum_tps / nf, total_low, Device.hostPhysFootprintBytes(),
            },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }
}

/// P4-G5: Nested-horizon closed-loop RecGen vs HierGen stability across multiple independent frozen windows!
/// Evaluates nested prefixes H=64, 256, 512, 1024 (from the EXACT SAME continuation trajectory per window!)
/// so horizon changes never confound with window selection!
fn runG5NestedRecGen(
    allocator: std.mem.Allocator,
    io: Io,
    ts_str: []const u8,
    cfg: Phase4Config,
) !void {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;
    const ppath = cfg.photon_rfrt_path orelse return error.InvalidArguments;
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    const tok_sha = phase3_eval.hashBytesHex(tok_bytes);

    const man_path = cfg.manifest_path orelse try std.fmt.allocPrint(allocator, "{s}/manifests/dev_manifest.json", .{cfg.p4_base_dir});
    defer if (cfg.manifest_path == null) allocator.free(man_path);

    var ckpt_sha_buf: [64]u8 = @splat('0');
    var ckpt_msha_buf: [64]u8 = @splat('0');
    var ckpt_sha_opt: ?[]const u8 = null;
    var ckpt_msha_opt: ?[]const u8 = null;
    if (cfg.allow_confirmation) {
        const id = try phase5_lock.computeRfrtIdentity(allocator, io, ppath);
        ckpt_sha_buf = id.full_sha256;
        ckpt_msha_buf = id.manifest_sha256;
        ckpt_sha_opt = &ckpt_sha_buf;
        ckpt_msha_opt = &ckpt_msha_buf;
    }

    var suite = try phase4_corpus.loadFrozenEvalSuite(allocator, io, man_path, cfg.suite_name, &tok_sha, .{
        .allow_confirmation = cfg.allow_confirmation,
        .expected_manifest_sha256 = cfg.expected_manifest_sha256,
        .readonly_checkpoint_sha256 = ckpt_sha_opt,
        .expected_checkpoint_sha256 = cfg.expected_checkpoint_sha256,
        .readonly_checkpoint_manifest_sha256 = ckpt_msha_opt,
        .expected_checkpoint_manifest_sha256 = cfg.expected_checkpoint_manifest_sha256,
    });
    defer suite.deinit();

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var loaded = try loadPhotonWeights(allocator, io, &device, ppath);
    defer loaded.weights.deinit();

    const n_wins = if (cfg.eval_windows_limit > 0 and cfg.eval_windows_limit < suite.windows.len)
        cfg.eval_windows_limit
    else
        @min(suite.windows.len, 4);

    const max_h = suite.windows[0].cont_len;
    const p_len = suite.windows[0].prompt_len;
    const max_ctx = @max(cfg.max_context_tokens, p_len + max_h + 64);

    const horizons_all = [_]usize{ 64, 256, 512, 1024, 2048, 4096 };
    var hier_nll_sum: [horizons_all.len]f64 = @splat(0.0);
    var rec_nll_sum: [horizons_all.len]f64 = @splat(0.0);
    var kl_sum: [horizons_all.len]f64 = @splat(0.0);
    var max_kl_h: [horizons_all.len]f64 = @splat(0.0);
    var top1_hits: [horizons_all.len]usize = @splat(0);
    var total_toks: [horizons_all.len]usize = @splat(0);
    var worst_win_rel_delta: [horizons_all.len]f64 = @splat(-1.0);
    var total_low_enc: u64 = 0;

    var sess_hier = try metal.MetalSession.init(allocator, &device, &photon_kernels, &loaded.weights, .{
        .mode = .hier_gen,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = cfg.recall_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .sparse_router_mode = cfg.router_mode,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
    });
    defer sess_hier.deinit();

    var sess_rec = try metal.MetalSession.init(allocator, &device, &photon_kernels, &loaded.weights, .{
        .mode = .rec_gen,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = cfg.recall_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .sparse_router_mode = cfg.router_mode,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
    });
    defer sess_rec.deinit();

    const stepKlAndNll = struct {
        fn f(p_lg: []const f32, q_lg: []const f32, target: u32) struct { p_nll: f64, q_nll: f64, kl: f64, top1_eq: bool } {
            var mp: f64 = -std.math.inf(f64);
            var mq: f64 = -std.math.inf(f64);
            var ap: usize = 0;
            var aq: usize = 0;
            for (p_lg, q_lg, 0..) |pv, qv, i| {
                if (@as(f64, pv) > mp) {
                    mp = pv;
                    ap = i;
                }
                if (@as(f64, qv) > mq) {
                    mq = qv;
                    aq = i;
                }
            }
            var sep: f64 = 0.0;
            var seq: f64 = 0.0;
            for (p_lg) |pv| sep += @exp(@as(f64, pv) - mp);
            for (q_lg) |qv| seq += @exp(@as(f64, qv) - mq);
            const lsep = mp + @log(sep);
            const lseq = mq + @log(seq);
            var kl: f64 = 0.0;
            for (p_lg, q_lg) |pv, qv| {
                const lp = @as(f64, pv) - lsep;
                const lq = @as(f64, qv) - lseq;
                const pr = @exp(lp);
                kl += pr * (lp - lq);
            }
            return .{
                .p_nll = -(@as(f64, p_lg[@intCast(target)]) - lsep),
                .q_nll = -(@as(f64, q_lg[@intCast(target)]) - lseq),
                .kl = @max(0.0, kl),
                .top1_eq = (ap == aq),
            };
        }
    }.f;

    for (suite.windows[0..n_wins]) |w| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);

        const prompt = w.tokens[0..w.prompt_len];
        const cont = w.tokens[w.prompt_len .. w.prompt_len + w.cont_len];
        sess_rec.gpu_stats.reset();
        try sess_hier.prefill(prompt);
        try sess_rec.prefill(prompt);
        _ = sess_rec.releaseLowerEncoders();
        const gs_post_pref = sess_rec.gpu_stats;

        var w_hnll: f64 = 0.0;
        var w_rnll: f64 = 0.0;
        var w_kl: f64 = 0.0;
        var w_max_kl: f64 = 0.0;
        var w_top1: usize = 0;

        for (0..cont.len) |step| {
            const hl = try sess_hier.nextLogits();
            const rl = try sess_rec.nextLogits();
            const m = stepKlAndNll(hl, rl, cont[step]);
            if (!std.math.isFinite(m.p_nll) or !std.math.isFinite(m.q_nll)) return error.NonFiniteLogits;
            w_hnll += m.p_nll;
            w_rnll += m.q_nll;
            w_kl += m.kl;
            if (m.kl > w_max_kl) w_max_kl = m.kl;
            if (m.top1_eq) w_top1 += 1;

            const h_cur = step + 1;
            for (horizons_all, 0..) |h_val, hi| {
                if (h_cur == h_val) {
                    hier_nll_sum[hi] += w_hnll;
                    rec_nll_sum[hi] += w_rnll;
                    kl_sum[hi] += w_kl;
                    if (w_max_kl > max_kl_h[hi]) max_kl_h[hi] = w_max_kl;
                    top1_hits[hi] += w_top1;
                    total_toks[hi] += h_cur;
                    const w_rel = @exp((w_rnll - w_hnll) / @as(f64, @floatFromInt(h_cur))) - 1.0;
                    if (w_rel > worst_win_rel_delta[hi]) worst_win_rel_delta[hi] = w_rel;
                }
            }
            if (step + 1 < cont.len) {
                _ = try sess_hier.stepForcedToken(cont[step]);
                _ = try sess_rec.stepForcedToken(cont[step]);
            }
        }
        const gs_dec = try metal.photon_runtime.MetalGpuStats.diffChecked(sess_rec.gpu_stats, gs_post_pref);
        total_low_enc += gs_dec.lower_encoder_decode_dispatches;
    }

    for (horizons_all, 0..) |h_val, hi| {
        if (total_toks[hi] == 0) continue;
        const nf: f64 = @floatFromInt(total_toks[hi]);
        const hppl = @exp(hier_nll_sum[hi] / nf);
        const rppl = @exp(rec_nll_sum[hi] / nf);
        const rel = (rppl / hppl) - 1.0;
        const mkl = kl_sum[hi] / nf;
        const t1 = @as(f64, @floatFromInt(top1_hits[hi])) / nf;
        const pass = (total_low_enc == 0) and (rel <= 0.01);
        std.debug.print("  [P4-G5 Nested H={d: >4} ({d}w, p={d})] HierPPL={d:.4} RecPPL={d:.4} (delta={d:.3}%, worst_w={d:.3}%) | KL={d:.5} max={d:.4} | top1={d:.2}% | low_enc={d} | {s}\n", .{
            h_val, n_wins, p_len, hppl, rppl, rel * 100.0, worst_win_rel_delta[hi] * 100.0, mkl, max_kl_h[hi], t1 * 100.0, total_low_enc, if (pass) "PASS" else "FAIL",
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P4-G5\",\"utc\":\"{s}\",\"model\":\"{s}\",\"suite\":\"{s}\",\"n_windows\":{d},\"prompt_len\":{d},\"horizon\":{d},\"k\":{d},\"router\":\"{s}\",\"bg\":\"{s}\",\"hier_ppl\":{d:.6},\"rec_ppl\":{d:.6},\"rel_delta\":{d:.6},\"worst_win_rel_delta\":{d:.6},\"mean_kl\":{d:.6},\"max_kl\":{d:.6},\"top1\":{d:.4},\"lower_enc_disp\":{d},\"status\":\"{s}\"}}",
            .{ cfg.run_id, ts_str, cfg.model_label, suite.suite_name, n_wins, p_len, h_val, cfg.recall_k, @tagName(cfg.router_mode), @tagName(cfg.bg_mode), hppl, rppl, rel, worst_win_rel_delta[hi], mkl, max_kl_h[hi], t1, total_low_enc, if (pass) "PASS" else "FAIL" },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }
}

/// P4-G6: Run the 42-task native capability suite (math, IFEval, code, factual) on Native HINT8 and/or Phase IV PHOTON checkpoints.
fn runG6Capabilities(
    allocator: std.mem.Allocator,
    io: Io,
    ts_str: []const u8,
    cfg: Phase4Config,
) !void {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    if (cfg.native_hint8_rfrt_path) |npath| {
        const cap = try phase3_eval.runCapabilitySuiteNative(allocator, io, &device, &photon_kernels, npath, &bpe);
        std.debug.print("  [P4-G6 Cap Native HINT8] total={d}/{d} | math={d}/{d} ifeval={d}/{d} code={d}/{d} factual={d}/{d}\n", .{
            cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.math_total, cap.ifeval_pass, cap.ifeval_total, cap.code_pass, cap.code_total, cap.factual_pass, cap.factual_total,
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P4-G6\",\"kind\":\"capability\",\"utc\":\"{s}\",\"model\":\"native_hint8\",\"total_pass\":{d},\"total_tasks\":{d},\"math\":{d},\"ifeval\":{d},\"code\":{d},\"factual\":{d}}}",
            .{ cfg.run_id, ts_str, cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.ifeval_pass, cap.code_pass, cap.factual_pass },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }

    if (cfg.photon_rfrt_path) |ppath| {
        var loaded = try loadPhotonWeights(allocator, io, &device, ppath);
        defer loaded.weights.deinit();
        const cap = try phase3_eval.runCapabilitySuitePhoton(allocator, &device, &photon_kernels, &loaded.weights, &bpe, .{
            .mode = .rec_gen,
            .recall_k = cfg.recall_k,
            .bg_mode = cfg.bg_mode,
            .bg_log_w_bias = cfg.bg_log_w_bias,
            .router_mode = cfg.router_mode,
            .router_refresh_interval = cfg.router_refresh_interval,
            .router_inv_temp = cfg.router_inv_temp,
            .router_hybrid_alpha = cfg.router_hybrid_alpha,
            .router_min_layer_frac = cfg.router_min_layer_frac,
            .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
            .max_context_tokens = @max(cfg.max_context_tokens, 2048),
            .recall_repr_mode = cfg.recall_repr_mode,
            .recall_halo_blocks = cfg.recall_halo_blocks,
            .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
            .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
            .phase5_prefill_mode = cfg.p5_prefill_mode,
            .prefill_group_q = cfg.p5_group_q,
            .local_swa_window_override = cfg.p5_swa_w_override,
            .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
            .p5_router_mode = cfg.p5_router_mode,
            .p5_cache_policy = cfg.p5_cache_policy,
        .p5_miss_policy = cfg.p5_miss_policy,
            .p5_max_visited_nodes = cfg.p5_max_visited_nodes,
            .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
            .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
            .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
            .p5_query_pool_len = cfg.p5_query_pool_len,
            .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
            .p6_router_subblock_count = cfg.p6_router_subblock_count,
            .p6_router_shortlist_alpha = cfg.p6_router_shortlist_alpha,
            .p6_router_submodular_tau = cfg.p6_router_submodular_tau,
            .p6_router_adaptive_cov_thresh = cfg.p6_router_adaptive_cov_thresh,
            .p6_router_k_min = cfg.p6_router_k_min,
            .p6_router_evicted_slack_bias = cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = cfg.p6_prefill_route_q,
        }, cfg.model_label);
        std.debug.print("  [P4-G6 Cap PHOTON {s}] total={d}/{d} | math={d}/{d} ifeval={d}/{d} code={d}/{d} factual={d}/{d} | low_enc={d}\n", .{
            cfg.model_label, cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.math_total, cap.ifeval_pass, cap.ifeval_total, cap.code_pass, cap.code_total, cap.factual_pass, cap.factual_total, cap.total_lower_enc_dispatches,
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P4-G6\",\"kind\":\"capability\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"repr\":\"{s}\",\"bg\":\"{s}\",\"k\":{d},\"total_pass\":{d},\"total_tasks\":{d},\"math\":{d},\"ifeval\":{d},\"code\":{d},\"factual\":{d},\"lower_enc_disp\":{d}}}",
            .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, @tagName(cfg.recall_repr_mode), @tagName(cfg.bg_mode), cfg.recall_k, cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.ifeval_pass, cap.code_pass, cap.factual_pass, cap.total_lower_enc_dispatches },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }
}
