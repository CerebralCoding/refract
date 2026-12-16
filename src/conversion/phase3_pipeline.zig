const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const phase2_eval = @import("phase2_eval.zig");
const phase3_eval = @import("phase3_eval.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;

pub const Phase3Mode = enum {
    g0_manifest,
    g0_eval,
    g1_oracle,
    g2_router,
    g3_bg,
    g4_bench,
    g5_recgen,
    g7_confirm,

    pub fn parse(s: []const u8) ?Phase3Mode {
        if (std.mem.eql(u8, s, "g0_manifest")) return .g0_manifest;
        if (std.mem.eql(u8, s, "g0_eval")) return .g0_eval;
        if (std.mem.eql(u8, s, "g1_oracle")) return .g1_oracle;
        if (std.mem.eql(u8, s, "g2_router")) return .g2_router;
        if (std.mem.eql(u8, s, "g3_bg")) return .g3_bg;
        if (std.mem.eql(u8, s, "g4_bench")) return .g4_bench;
        if (std.mem.eql(u8, s, "g5_recgen")) return .g5_recgen;
        if (std.mem.eql(u8, s, "g7_confirm")) return .g7_confirm;
        return null;
    }
};

pub const Phase3Config = struct {
    mode: Phase3Mode = .g0_eval,
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    corpus_dir: []const u8 = "zig-out/hf-cache/fineweb-edu-qwen38",
    wt2_dir: []const u8 = "zig-out/hf-cache/wikitext2-full",
    photon_rfrt_path: ?[]const u8 = null,
    native_hint8_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = "docs/experiments/wsp/phase3_ledger.jsonl",
    manifest_out_path: []const u8 = "docs/experiments/wsp/phase3_manifest.json",
    run_id: []const u8 = "p3_run",
    partition: phase3_eval.CorpusPartitionKind = .fw_dev,
    allow_confirmation: bool = false,
    prompt_len: usize = 64,
    cont_len: usize = 1024,
    eval_windows: usize = 8,
    max_context_tokens: usize = 4096,
    recall_k: u32 = 4,
    bg_mode: generation.OneSoftmaxBgMode = .none,
    bg_log_w_bias: f32 = 0.0,
    router_mode: generation.SparseRouterMode = .quest_hybrid,
    router_refresh_interval: u32 = 1,
    router_inv_temp: f32 = 1.0,
    router_hybrid_alpha: f32 = 0.5,
    router_min_layer_frac: f32 = 0.5,
    use_fused_hint8_decode: bool = false,
    needle_trials: usize = 20,
    needle_filler_sents: usize = 32,
    needle_max_new: usize = 24,
    include_multi_needle: bool = true,
    bench_repeats: usize = 5,
    run_capabilities: bool = false,
    seed: u64 = 2026_0301,
    model_label: []const u8 = "photon_cand",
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
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out.items });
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
    // UMA zero-copy .shared eliminates the 2x 34 GiB staging+private allocation peak!
    const w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{
        .storage_mode = .shared,
    });
    return .{ .weights = w, .manifest_sha = msha };
}

pub fn runPhase3Pipeline(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase3Config,
) !void {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    const tok_sha = phase3_eval.hashBytesHex(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    var ts_buf: [32]u8 = undefined;
    const ts_str = utcNowIso8601(&ts_buf);

    std.debug.print("\n=== REFRACT Phase III Pipeline | mode={s} | run_id={s} ===\n", .{ @tagName(cfg.mode), cfg.run_id });
    std.debug.print("  tokenizer_sha256: {s}\n", .{tok_sha[0..16]});

    if (cfg.mode == .g0_manifest) {
        try runG0Manifest(allocator, io, &bpe, &tok_sha, ts_str, cfg);
        return;
    }

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    switch (cfg.mode) {
        .g0_manifest => unreachable,
        .g0_eval => try runG0Eval(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
        .g1_oracle => try runG1Oracle(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
        .g2_router => try runG2Router(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
        .g3_bg => try runG3Bg(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
        .g4_bench => try runG4Bench(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
        .g5_recgen => try runG5RecGen(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
        .g7_confirm => try runG7Confirm(allocator, io, &device, &photon_kernels, &bpe, ts_str, cfg),
    }
}

fn runG0Manifest(
    allocator: std.mem.Allocator,
    io: Io,
    bpe: *const model.BpeTokenizer,
    tok_sha: *const [64]u8,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const win_len_1k: usize = 64 + 1024;
    const win_len_4k: usize = 3072 + 1024;

    var fw_dev_1k = try phase3_eval.loadDocumentWindowSet(allocator, io, cfg.corpus_dir, .fw_dev, bpe, win_len_1k, 32, cfg.seed, false);
    defer fw_dev_1k.deinit();
    var fw_dev_4k = try phase3_eval.loadDocumentWindowSet(allocator, io, cfg.corpus_dir, .fw_dev, bpe, win_len_4k, 8, cfg.seed + 1, false);
    defer fw_dev_4k.deinit();
    // Freeze untouched confirmation manifest metadata (NO model evaluation here!)
    var fw_conf_1k = try phase3_eval.loadDocumentWindowSet(allocator, io, cfg.corpus_dir, .fw_confirm, bpe, win_len_1k, 32, cfg.seed + 99, true);
    defer fw_conf_1k.deinit();
    var fw_conf_4k = try phase3_eval.loadDocumentWindowSet(allocator, io, cfg.corpus_dir, .fw_confirm, bpe, win_len_4k, 8, cfg.seed + 100, true);
    defer fw_conf_4k.deinit();
    var wt2_reg = try phase3_eval.loadDocumentWindowSet(allocator, io, cfg.wt2_dir, .wt2_dev_reg, bpe, win_len_1k, 16, cfg.seed, false);
    defer wt2_reg.deinit();

    // Assert zero slice-hash overlap between fw_dev and fw_confirm!
    for (fw_dev_1k.windows) |dw| {
        for (fw_conf_1k.windows) |cw| {
            if (std.mem.eql(u8, &dw.slice_sha256, &cw.slice_sha256)) return error.PartitionOverlapDetected;
        }
    }

    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(allocator);
    try json.print(allocator,
        \\{{
        \\  "schema_version": 1,
        \\  "created_utc": "{s}",
        \\  "tokenizer_sha256": "{s}",
        \\  "seed": {d},
        \\  "partitions": {{
        \\    "wt2_dev_reg_1k": {{
        \\      "role": "development_regression_only",
        \\      "corpus_dir": "{s}",
        \\      "files": "val_0500..0900",
        \\      "n_windows": {d},
        \\      "window_len": {d},
        \\      "scored_targets": {d},
        \\      "combined_sha256": "{s}"
        \\    }},
        \\    "fw_dev_1k": {{
        \\      "role": "development_validation",
        \\      "corpus_dir": "{s}",
        \\      "files": "train_fw_00000..09900",
        \\      "n_windows": {d},
        \\      "window_len": {d},
        \\      "scored_targets": {d},
        \\      "combined_sha256": "{s}"
        \\    }},
        \\    "fw_dev_4k": {{
        \\      "role": "development_validation_long",
        \\      "corpus_dir": "{s}",
        \\      "files": "train_fw_00000..09900",
        \\      "n_windows": {d},
        \\      "window_len": {d},
        \\      "scored_targets": {d},
        \\      "combined_sha256": "{s}"
        \\    }},
        \\    "fw_confirm_1k": {{
        \\      "role": "untouched_final_confirmation",
        \\      "corpus_dir": "{s}",
        \\      "files": "train_fw_12000..14900",
        \\      "n_windows": {d},
        \\      "window_len": {d},
        \\      "scored_targets": {d},
        \\      "combined_sha256": "{s}"
        \\    }},
        \\    "fw_confirm_4k": {{
        \\      "role": "untouched_final_confirmation_long",
        \\      "corpus_dir": "{s}",
        \\      "files": "train_fw_12000..14900",
        \\      "n_windows": {d},
        \\      "window_len": {d},
        \\      "scored_targets": {d},
        \\      "combined_sha256": "{s}"
        \\    }}
        \\  }}
        \\}}
        \\
    , .{
        ts_str,
        tok_sha.*,
        cfg.seed,
        cfg.wt2_dir,
        wt2_reg.windows.len,
        win_len_1k,
        wt2_reg.windows.len * 1024,
        wt2_reg.combined_sha256,
        cfg.corpus_dir,
        fw_dev_1k.windows.len,
        win_len_1k,
        fw_dev_1k.windows.len * 1024,
        fw_dev_1k.combined_sha256,
        cfg.corpus_dir,
        fw_dev_4k.windows.len,
        win_len_4k,
        fw_dev_4k.windows.len * 1024,
        fw_dev_4k.combined_sha256,
        cfg.corpus_dir,
        fw_conf_1k.windows.len,
        win_len_1k,
        fw_conf_1k.windows.len * 1024,
        fw_conf_1k.combined_sha256,
        cfg.corpus_dir,
        fw_conf_4k.windows.len,
        win_len_4k,
        fw_conf_4k.windows.len * 1024,
        fw_conf_4k.combined_sha256,
    });

    if (std.fs.path.dirname(cfg.manifest_out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg.manifest_out_path, .data = json.items });
    std.debug.print("  [P3-G0] Froze disjoint manifest -> {s}\n", .{cfg.manifest_out_path});
    std.debug.print("    wt2_dev_reg_1k: {d} wins ({d} targets) sha={s}\n", .{ wt2_reg.windows.len, wt2_reg.windows.len * 1024, wt2_reg.combined_sha256[0..16] });
    std.debug.print("    fw_dev_1k:      {d} wins ({d} targets) sha={s}\n", .{ fw_dev_1k.windows.len, fw_dev_1k.windows.len * 1024, fw_dev_1k.combined_sha256[0..16] });
    std.debug.print("    fw_dev_4k:      {d} wins ({d} targets) sha={s}\n", .{ fw_dev_4k.windows.len, fw_dev_4k.windows.len * 1024, fw_dev_4k.combined_sha256[0..16] });
    std.debug.print("    fw_confirm_1k:  {d} wins ({d} targets) sha={s} (UNTOUCHED)\n", .{ fw_conf_1k.windows.len, fw_conf_1k.windows.len * 1024, fw_conf_1k.combined_sha256[0..16] });
    std.debug.print("    fw_confirm_4k:  {d} wins ({d} targets) sha={s} (UNTOUCHED)\n", .{ fw_conf_4k.windows.len, fw_conf_4k.windows.len * 1024, fw_conf_4k.combined_sha256[0..16] });

    const rec = try std.fmt.allocPrint(
        allocator,
        "{{\"run_id\":\"{s}\",\"gate\":\"P3-G0\",\"utc\":\"{s}\",\"action\":\"freeze_manifest\",\"manifest_path\":\"{s}\",\"tokenizer_sha\":\"{s}\",\"fw_dev_1k_sha\":\"{s}\",\"fw_confirm_1k_sha\":\"{s}\",\"status\":\"PASS\"}}",
        .{ cfg.run_id, ts_str, cfg.manifest_out_path, tok_sha.*, fw_dev_1k.combined_sha256, fw_conf_1k.combined_sha256 },
    );
    defer allocator.free(rec);
    try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
}

fn runG0Eval(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const c_dir = if (cfg.partition == .wt2_dev_reg) cfg.wt2_dir else cfg.corpus_dir;
    var win_set = try phase3_eval.loadDocumentWindowSet(
        allocator,
        io,
        c_dir,
        cfg.partition,
        bpe,
        cfg.prompt_len + cfg.cont_len,
        cfg.eval_windows,
        cfg.seed,
        cfg.allow_confirmation,
    );
    defer win_set.deinit();

    std.debug.print("  [P3-G0] Loaded {d} windows ({d} targets) from {s} | sha={s}\n", .{
        win_set.windows.len,
        win_set.windows.len * cfg.cont_len,
        @tagName(cfg.partition),
        win_set.combined_sha256[0..16],
    });

    var native_res: ?phase3_eval.MultiWindowEvalResult = null;
    defer if (native_res) |*nr| nr.deinit();
    if (cfg.native_hint8_rfrt_path) |npath| {
        native_res = try phase3_eval.evalMultiWindowNative(allocator, io, device, photon_kernels, npath, &win_set, cfg.prompt_len, cfg.cont_len);
        const nr = &native_res.?;
        std.debug.print("  [Native HINT8] PPL={d:.4} (worst={d:.4}) | prefill={d:.1}ms | dec={d:.2} tok/s (ord p50={d:.2}ms p95={d:.2}ms) | phys={d:.2} GiB drv={d:.2} GiB\n", .{
            nr.ppl,
            nr.worst_window_ppl,
            nr.prefill_ms_median,
            nr.decode_tok_s,
            nr.ordinary_p50_ms,
            nr.ordinary_p95_ms,
            @as(f64, @floatFromInt(nr.host_phys_footprint_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(nr.metal_driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P3-G0\",\"utc\":\"{s}\",\"model\":\"native_hint8\",\"partition\":\"{s}\",\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"ppl\":{d:.6},\"worst_ppl\":{d:.6},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"ord_p50_ms\":{d:.3},\"ord_p95_ms\":{d:.3},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d},\"status\":\"PASS\"}}",
            .{ cfg.run_id, ts_str, @tagName(cfg.partition), nr.n_windows, nr.prompt_len, nr.cont_len, nr.total_targets, nr.target_hash, nr.ppl, nr.worst_window_ppl, nr.prefill_ms_median, nr.decode_tok_s, nr.ordinary_p50_ms, nr.ordinary_p95_ms, nr.host_phys_footprint_bytes, nr.metal_tracked_bytes, nr.metal_driver_bytes },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }

    if (cfg.photon_rfrt_path) |ppath| {
        var loaded = try loadPhotonWeights(allocator, io, device, ppath);
        defer loaded.weights.deinit();

        var cand = try phase3_eval.evalMultiWindowPhoton(allocator, device, photon_kernels, &loaded.weights, &win_set, cfg.prompt_len, cfg.cont_len, .{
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
            .max_context_tokens = cfg.max_context_tokens,
        }, cfg.model_label);
        defer cand.deinit();

        if (native_res) |*nr| {
            // Assert 100% identical target token sequence & count!
            if (nr.total_targets != cand.total_targets or !std.mem.eql(u8, &nr.target_hash, &cand.target_hash)) {
                return error.TargetSequenceMismatch;
            }
            const ci = try phase3_eval.computePairedBootstrapCi(allocator, nr.per_window_nll, cand.per_window_nll, 2000, cfg.seed);
            std.debug.print("  [PHOTON {s}] PPL={d:.4} (delta={d:.2}% 95%CI [{d:.2}%, {d:.2}%]) | prefill={d:.1}ms | dec={d:.2} tok/s (ord p50={d:.2}ms bnd p50={d:.2}ms) | lower_enc={d} | phys={d:.2} GiB drv={d:.2} GiB\n", .{
                cfg.model_label,
                cand.ppl,
                ci.rel_ppl_delta * 100.0,
                ci.rel_ppl_delta_ci_lo * 100.0,
                ci.rel_ppl_delta_ci_hi * 100.0,
                cand.prefill_ms_median,
                cand.decode_tok_s,
                cand.ordinary_p50_ms,
                cand.boundary_p50_ms,
                cand.lower_enc_decode_dispatches,
                @as(f64, @floatFromInt(cand.host_phys_footprint_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(cand.metal_driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
            const rec = try std.fmt.allocPrint(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"P3-G0\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"partition\":\"{s}\",\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"bg_bias\":{d:.3},\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"ppl\":{d:.6},\"worst_ppl\":{d:.6},\"rel_ppl_delta\":{d:.6},\"rel_ppl_ci_lo\":{d:.6},\"rel_ppl_ci_hi\":{d:.6},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"ord_p50_ms\":{d:.3},\"ord_p95_ms\":{d:.3},\"bnd_p50_ms\":{d:.3},\"bnd_p95_ms\":{d:.3},\"lower_enc_disp\":{d},\"router_refreshes\":{d},\"recall_mat\":{d},\"recall_reuse\":{d},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d},\"status\":\"PASS\"}}",
                .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, @tagName(cfg.partition), @tagName(cfg.router_mode), cfg.recall_k, @tagName(cfg.bg_mode), cfg.bg_log_w_bias, cand.n_windows, cand.prompt_len, cand.cont_len, cand.total_targets, cand.target_hash, cand.ppl, cand.worst_window_ppl, ci.rel_ppl_delta, ci.rel_ppl_delta_ci_lo, ci.rel_ppl_delta_ci_hi, cand.prefill_ms_median, cand.decode_tok_s, cand.ordinary_p50_ms, cand.ordinary_p95_ms, cand.boundary_p50_ms, cand.boundary_p95_ms, cand.lower_enc_decode_dispatches, cand.router_refresh_events, cand.recall_blocks_materialized, cand.recall_blocks_reused, cand.host_phys_footprint_bytes, cand.metal_tracked_bytes, cand.metal_driver_bytes },
            );
            defer allocator.free(rec);
            try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
        } else {
            std.debug.print("  [PHOTON {s}] PPL={d:.4} (worst={d:.4}) | prefill={d:.1}ms | dec={d:.2} tok/s (ord p50={d:.2}ms bnd p50={d:.2}ms) | lower_enc={d} | phys={d:.2} GiB drv={d:.2} GiB\n", .{
                cfg.model_label,
                cand.ppl,
                cand.worst_window_ppl,
                cand.prefill_ms_median,
                cand.decode_tok_s,
                cand.ordinary_p50_ms,
                cand.boundary_p50_ms,
                cand.lower_enc_decode_dispatches,
                @as(f64, @floatFromInt(cand.host_phys_footprint_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(cand.metal_driver_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
            const rec = try std.fmt.allocPrint(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"P3-G0\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"partition\":\"{s}\",\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"bg_bias\":{d:.3},\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"ppl\":{d:.6},\"worst_ppl\":{d:.6},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"ord_p50_ms\":{d:.3},\"bnd_p50_ms\":{d:.3},\"lower_enc_disp\":{d},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d},\"status\":\"PASS\"}}",
                .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, @tagName(cfg.partition), @tagName(cfg.router_mode), cfg.recall_k, @tagName(cfg.bg_mode), cfg.bg_log_w_bias, cand.n_windows, cand.prompt_len, cand.cont_len, cand.total_targets, cand.target_hash, cand.ppl, cand.worst_window_ppl, cand.prefill_ms_median, cand.decode_tok_s, cand.ordinary_p50_ms, cand.boundary_p50_ms, cand.lower_enc_decode_dispatches, cand.host_phys_footprint_bytes, cand.metal_tracked_bytes, cand.metal_driver_bytes },
            );
            defer allocator.free(rec);
            try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
        }
    }
}

fn logNeedleSummary(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase3Config,
    ts_str: []const u8,
    gate: []const u8,
    manifest_sha: []const u8,
    s: *const phase3_eval.NeedleSuiteSummary,
    k: u32,
) !void {
    std.debug.print("  [{s: <26}] ans={d}/{d} ({d:5.1}%) | RecBlk@K={d:5.1}% | Hit@K={d:5.1}% | AllReq={d:5.1}% | MRR={d:.3} | elig={d:.1} | pref={d:.1}ms | dec={d:.1} tok/s | low_enc={d}\n", .{
        s.control_name,
        s.answer_pass,
        s.n_trials,
        s.answer_acc * 100.0,
        s.mean_recall_block * 100.0,
        s.hit_at_k_rate * 100.0,
        s.all_required_hit_rate * 100.0,
        s.mean_mrr,
        s.mean_eligible_blocks,
        s.mean_prefill_ms,
        s.mean_decode_tok_s,
        s.total_lower_enc_dispatches,
    });
    const rec = try std.fmt.allocPrint(
        allocator,
        "{{\"run_id\":\"{s}\",\"gate\":\"{s}\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"control\":\"{s}\",\"k\":{d},\"n_trials\":{d},\"answer_pass\":{d},\"answer_acc\":{d:.4},\"recall_block_at_k\":{d:.4},\"hit_at_k\":{d:.4},\"all_required_hit\":{d:.4},\"mrr\":{d:.4},\"mean_elig\":{d:.2},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.2},\"lower_enc_disp\":{d}}}",
        .{ cfg.run_id, gate, ts_str, cfg.model_label, manifest_sha, s.control_name, k, s.n_trials, s.answer_pass, s.answer_acc, s.mean_recall_block, s.hit_at_k_rate, s.all_required_hit_rate, s.mean_mrr, s.mean_eligible_blocks, s.mean_prefill_ms, s.mean_decode_tok_s, s.total_lower_enc_dispatches },
    );
    defer allocator.free(rec);
    try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
}

/// P3-G1: Full 7-Control Oracle Routing Diagnosis + Query-Aware Causal Routers!
fn runG1Oracle(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const trials = try phase3_eval.buildNeedleTrials(
        allocator,
        bpe,
        cfg.needle_trials,
        cfg.needle_filler_sents,
        128,
        16,
        cfg.seed,
        cfg.include_multi_needle,
    );
    defer {
        for (trials) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    var min_elig: usize = std.math.maxInt(usize);
    var max_p: usize = 0;
    for (trials) |t| {
        if (t.eligible_blocks < min_elig) min_elig = t.eligible_blocks;
        if (t.prompt_tokens.len > max_p) max_p = t.prompt_tokens.len;
    }
    std.debug.print("  [P3-G1] Built {d} RULER-style needle trials (max_prompt={d} toks, min_elig={d} blks, K={d})\n", .{
        trials.len, max_p, min_elig, cfg.recall_k,
    });

    if (cfg.native_hint8_rfrt_path) |npath| {
        var ns = try phase3_eval.runNeedleSuiteNative(allocator, io, device, photon_kernels, npath, bpe, trials, cfg.needle_max_new);
        defer ns.deinit();
        try logNeedleSummary(allocator, io, cfg, ts_str, "P3-G1", "native_hint8", &ns, 0);
    }

    const ppath = cfg.photon_rfrt_path orelse return;
    var loaded = try loadPhotonWeights(allocator, io, device, ppath);
    defer loaded.weights.deinit();

    const ControlSpec = struct {
        name: []const u8,
        k: u32,
        bg: generation.OneSoftmaxBgMode,
        rmode: generation.SparseRouterMode,
        min_frac: f32 = 0.5,
    };
    const controls = [_]ControlSpec{
        .{ .name = "no_recall_k0", .k = 0, .bg = .none, .rmode = .lightning_indexer },
        .{ .name = "bg_only_mean_k0", .k = 0, .bg = .mean, .rmode = .lightning_indexer },
        .{ .name = "legacy_lightning", .k = cfg.recall_k, .bg = .none, .rmode = .lightning_indexer },
        .{ .name = "recent_eligible", .k = cfg.recall_k, .bg = .none, .rmode = .recent_eligible },
        .{ .name = "random_eligible", .k = cfg.recall_k, .bg = .none, .rmode = .random_eligible },
        .{ .name = "needle_oracle_diag", .k = cfg.recall_k, .bg = .none, .rmode = .needle_oracle },
        .{ .name = "cand_exact_mass_oracle", .k = cfg.recall_k, .bg = .none, .rmode = .candidate_exact_mass_oracle, .min_frac = cfg.router_min_layer_frac },
        .{ .name = "causal_mean_key_q", .k = cfg.recall_k, .bg = .none, .rmode = .mean_key_q, .min_frac = cfg.router_min_layer_frac },
        .{ .name = "causal_quest_minmax", .k = cfg.recall_k, .bg = .none, .rmode = .quest_minmax, .min_frac = cfg.router_min_layer_frac },
        .{ .name = "causal_quest_hybrid", .k = cfg.recall_k, .bg = .none, .rmode = .quest_hybrid, .min_frac = cfg.router_min_layer_frac },
    };

    for (controls) |c| {
        var s = try phase3_eval.runNeedleSuitePhoton(allocator, device, photon_kernels, &loaded.weights, bpe, trials, cfg.needle_max_new, .{
            .mode = .rec_gen,
            .recall_k = c.k,
            .bg_mode = c.bg,
            .router_mode = c.rmode,
            .router_seed = cfg.seed,
            .router_refresh_interval = cfg.router_refresh_interval,
            .router_inv_temp = cfg.router_inv_temp,
            .router_hybrid_alpha = cfg.router_hybrid_alpha,
            .router_min_layer_frac = c.min_frac,
            .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
            .max_context_tokens = cfg.max_context_tokens,
        }, c.name);
        defer s.deinit();
        try logNeedleSummary(allocator, io, cfg, ts_str, "P3-G1", &loaded.manifest_sha, &s, c.k);
    }
}

/// P3-G2: Sweep causal query-aware router families, layer fractions, temperatures, and refresh intervals.
fn runG2Router(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const ppath = cfg.photon_rfrt_path orelse return error.InvalidArguments;
    var loaded = try loadPhotonWeights(allocator, io, device, ppath);
    defer loaded.weights.deinit();

    const trials = try phase3_eval.buildNeedleTrials(allocator, bpe, cfg.needle_trials, cfg.needle_filler_sents, 128, 16, cfg.seed, cfg.include_multi_needle);
    defer {
        for (trials) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    const Sweep = struct { name: []const u8, mode: generation.SparseRouterMode, min_frac: f32, inv_temp: f32, alpha: f32, refresh: u32 };
    const grid = [_]Sweep{
        .{ .name = "mean_key_top35_t4_r16", .mode = .mean_key_q, .min_frac = 0.35, .inv_temp = 4.0, .alpha = 0.5, .refresh = 16 },
        .{ .name = "mean_key_top35_t4_r32", .mode = .mean_key_q, .min_frac = 0.35, .inv_temp = 4.0, .alpha = 0.5, .refresh = 32 },
    };

    for (grid) |g| {
        var s = try phase3_eval.runNeedleSuitePhoton(allocator, device, photon_kernels, &loaded.weights, bpe, trials, cfg.needle_max_new, .{
            .mode = .rec_gen,
            .recall_k = cfg.recall_k,
            .bg_mode = cfg.bg_mode,
            .router_mode = g.mode,
            .router_refresh_interval = g.refresh,
            .router_inv_temp = g.inv_temp,
            .router_hybrid_alpha = g.alpha,
            .router_min_layer_frac = g.min_frac,
            .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
            .max_context_tokens = cfg.max_context_tokens,
        }, g.name);
        defer s.deinit();
        try logNeedleSummary(allocator, io, cfg, ts_str, "P3-G2", &loaded.manifest_sha, &s, cfg.recall_k);
    }
}

/// P3-G3: Evaluate calibrated one-softmax coarse background (`bg_log_w_bias`) vs no-background at equal K.
fn runG3Bg(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const ppath = cfg.photon_rfrt_path orelse return error.InvalidArguments;
    var loaded = try loadPhotonWeights(allocator, io, device, ppath);
    defer loaded.weights.deinit();

    var win_set = try phase3_eval.loadDocumentWindowSet(allocator, io, cfg.corpus_dir, .fw_dev, bpe, cfg.prompt_len + cfg.cont_len, cfg.eval_windows, cfg.seed, false);
    defer win_set.deinit();

    const BgPoint = struct { name: []const u8, bg: generation.OneSoftmaxBgMode, bias: f32 };
    const points = [_]BgPoint{
        .{ .name = "bg_none", .bg = .none, .bias = 0.0 },
        .{ .name = "bg_mean_bias0", .bg = .mean, .bias = 0.0 },
        .{ .name = "bg_mean_bias_m1", .bg = .mean, .bias = -1.0 },
        .{ .name = "bg_mean_bias_m2", .bg = .mean, .bias = -2.0 },
        .{ .name = "bg_mean_bias_m4", .bg = .mean, .bias = -4.0 },
    };

    for (points) |pt| {
        var r = try phase3_eval.evalMultiWindowPhoton(allocator, device, photon_kernels, &loaded.weights, &win_set, cfg.prompt_len, cfg.cont_len, .{
            .mode = .rec_gen,
            .recall_k = cfg.recall_k,
            .bg_mode = pt.bg,
            .bg_log_w_bias = pt.bias,
            .router_mode = cfg.router_mode,
            .router_refresh_interval = cfg.router_refresh_interval,
            .router_inv_temp = cfg.router_inv_temp,
            .router_hybrid_alpha = cfg.router_hybrid_alpha,
            .router_min_layer_frac = cfg.router_min_layer_frac,
            .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
            .max_context_tokens = cfg.max_context_tokens,
        }, pt.name);
        defer r.deinit();

        std.debug.print("  [P3-G3 {s: <18}] K={d} PPL={d:.4} | dec={d:.2} tok/s | bg_disp={d}\n", .{
            pt.name, cfg.recall_k, r.ppl, r.decode_tok_s, r.one_softmax_bg_dispatches,
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P3-G3\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"point\":\"{s}\",\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"bg_bias\":{d:.2},\"prompt_len\":{d},\"cont_len\":{d},\"ppl\":{d:.6},\"decode_tok_s\":{d:.3},\"bg_disp\":{d}}}",
            .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, pt.name, @tagName(cfg.router_mode), cfg.recall_k, @tagName(pt.bg), pt.bias, cfg.prompt_len, cfg.cont_len, r.ppl, r.decode_tok_s, r.one_softmax_bg_dispatches },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }
}

/// P3-G4: Repeated isolated warm timing & physical memory accounting benchmark (median + min/max across `bench_repeats`).
fn runG4Bench(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const c_dir = if (cfg.partition == .wt2_dev_reg) cfg.wt2_dir else cfg.corpus_dir;
    var win_set = try phase3_eval.loadDocumentWindowSet(allocator, io, c_dir, cfg.partition, bpe, cfg.prompt_len + cfg.cont_len, 1, cfg.seed, cfg.allow_confirmation);
    defer win_set.deinit();

    const reps = @max(cfg.bench_repeats, 1);

    if (cfg.native_hint8_rfrt_path) |npath| {
        const qwen38 = @import("../qwen38/mod.zig");
        const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
        var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
        defer q38_kernels.deinit();
        var int8_kernels = try Int8KernelLib.init(device);
        defer int8_kernels.deinit();
        var loaded_nat = try qwen38.loadQ38pToMetal(allocator, io, device, npath, .{
            .verify_checksum = false,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = false,
        });
        defer loaded_nat.deinit();

        const tps_arr = try allocator.alloc(f64, reps);
        defer allocator.free(tps_arr);
        const pref_arr = try allocator.alloc(f64, reps);
        defer allocator.free(pref_arr);
        var last_ppl: f64 = 0.0;
        var last_phys: u64 = 0;
        var last_drv: u64 = 0;
        var last_ord50: f64 = 0.0;
        var last_ord95: f64 = 0.0;

        for (0..reps) |ri| {
            const rep_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(rep_pool);
            var r = try phase3_eval.evalMultiWindowNativeLoaded(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded_nat.weights, &win_set, cfg.prompt_len, cfg.cont_len);
            defer r.deinit();
            tps_arr[ri] = r.decode_tok_s;
            pref_arr[ri] = r.prefill_ms_median;
            last_ppl = r.ppl;
            last_phys = r.host_phys_footprint_bytes;
            last_drv = r.metal_driver_bytes;
            last_ord50 = r.ordinary_p50_ms;
            last_ord95 = r.ordinary_p95_ms;
        }
        std.mem.sort(f64, tps_arr, {}, std.sort.asc(f64));
        std.mem.sort(f64, pref_arr, {}, std.sort.asc(f64));
        const med_tps = tps_arr[reps / 2];
        const med_pref = pref_arr[reps / 2];
        std.debug.print("  [P3-G4 Native HINT8] ({d}x) PPL={d:.4} | dec_med={d:.2} tok/s [min={d:.2}, max={d:.2}] | pref_med={d:.1}ms | ord p50={d:.2}ms p95={d:.2}ms | phys={d:.2} GiB drv={d:.2} GiB\n", .{
            reps, last_ppl, med_tps, tps_arr[0], tps_arr[reps - 1], med_pref, last_ord50, last_ord95,
            @as(f64, @floatFromInt(last_phys)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(last_drv)) / (1024.0 * 1024.0 * 1024.0),
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P3-G4\",\"utc\":\"{s}\",\"model\":\"native_hint8\",\"repeats\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"ppl\":{d:.6},\"decode_tok_s_med\":{d:.3},\"decode_tok_s_min\":{d:.3},\"decode_tok_s_max\":{d:.3},\"prefill_ms_med\":{d:.2},\"ord_p50_ms\":{d:.3},\"ord_p95_ms\":{d:.3},\"phys_bytes\":{d},\"driver_bytes\":{d}}}",
            .{ cfg.run_id, ts_str, reps, cfg.prompt_len, cfg.cont_len, last_ppl, med_tps, tps_arr[0], tps_arr[reps - 1], med_pref, last_ord50, last_ord95, last_phys, last_drv },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }

    if (cfg.photon_rfrt_path) |ppath| {
        var loaded = try loadPhotonWeights(allocator, io, device, ppath);
        defer loaded.weights.deinit();

        const tps_arr = try allocator.alloc(f64, reps);
        defer allocator.free(tps_arr);
        const pref_arr = try allocator.alloc(f64, reps);
        defer allocator.free(pref_arr);
        var last_ppl: f64 = 0.0;
        var last_phys: u64 = 0;
        var last_trk: u64 = 0;
        var last_drv: u64 = 0;
        var last_ord50: f64 = 0.0;
        var last_bnd50: f64 = 0.0;
        var last_low: u64 = 0;

        for (0..reps) |ri| {
            const rep_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(rep_pool);
            var r = try phase3_eval.evalMultiWindowPhoton(allocator, device, photon_kernels, &loaded.weights, &win_set, cfg.prompt_len, cfg.cont_len, .{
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
                .max_context_tokens = cfg.max_context_tokens,
            }, cfg.model_label);
            defer r.deinit();
            tps_arr[ri] = r.decode_tok_s;
            pref_arr[ri] = r.prefill_ms_median;
            last_ppl = r.ppl;
            last_phys = r.host_phys_footprint_bytes;
            last_trk = r.metal_tracked_bytes;
            last_drv = r.metal_driver_bytes;
            last_ord50 = r.ordinary_p50_ms;
            last_bnd50 = r.boundary_p50_ms;
            last_low = r.lower_enc_decode_dispatches;
        }
        std.mem.sort(f64, tps_arr, {}, std.sort.asc(f64));
        std.mem.sort(f64, pref_arr, {}, std.sort.asc(f64));
        const med_tps = tps_arr[reps / 2];
        const med_pref = pref_arr[reps / 2];
        std.debug.print("  [P3-G4 PHOTON {s}] ({d}x, fused={}) PPL={d:.4} | dec_med={d:.2} tok/s [min={d:.2}, max={d:.2}] | pref_med={d:.1}ms | ord p50={d:.2}ms bnd p50={d:.2}ms | low_enc={d} | phys={d:.2} GiB trk={d:.2} GiB drv={d:.2} GiB\n", .{
            cfg.model_label, reps, cfg.use_fused_hint8_decode, last_ppl, med_tps, tps_arr[0], tps_arr[reps - 1], med_pref, last_ord50, last_bnd50, last_low,
            @as(f64, @floatFromInt(last_phys)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(last_trk)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(last_drv)) / (1024.0 * 1024.0 * 1024.0),
        });
        const rec = try std.fmt.allocPrint(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P3-G4\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"fused_hint8\":{},\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"repeats\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"ppl\":{d:.6},\"decode_tok_s_med\":{d:.3},\"decode_tok_s_min\":{d:.3},\"decode_tok_s_max\":{d:.3},\"prefill_ms_med\":{d:.2},\"ord_p50_ms\":{d:.3},\"bnd_p50_ms\":{d:.3},\"lower_enc_disp\":{d},\"phys_bytes\":{d},\"tracked_bytes\":{d},\"driver_bytes\":{d}}}",
            .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, cfg.use_fused_hint8_decode, @tagName(cfg.router_mode), cfg.recall_k, @tagName(cfg.bg_mode), reps, cfg.prompt_len, cfg.cont_len, last_ppl, med_tps, tps_arr[0], tps_arr[reps - 1], med_pref, last_ord50, last_bnd50, last_low, last_phys, last_trk, last_drv },
        );
        defer allocator.free(rec);
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
    }
}

/// P3-G5: Matched-history HierGen vs RecGen stability evaluation.
fn runG5RecGen(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    const ppath = cfg.photon_rfrt_path orelse return error.InvalidArguments;
    var loaded = try loadPhotonWeights(allocator, io, device, ppath);
    defer loaded.weights.deinit();

    const c_dir = if (cfg.partition == .wt2_dev_reg) cfg.wt2_dir else cfg.corpus_dir;
    var win_set = try phase3_eval.loadDocumentWindowSet(allocator, io, c_dir, cfg.partition, bpe, cfg.prompt_len + cfg.cont_len, 1, cfg.seed, cfg.allow_confirmation);
    defer win_set.deinit();

    const prompt = win_set.windows[0].tokens[0..cfg.prompt_len];
    const cont = win_set.windows[0].tokens[cfg.prompt_len .. cfg.prompt_len + cfg.cont_len];
    const max_ctx = @max(cfg.max_context_tokens, cfg.prompt_len + cfg.cont_len + 64);

    var rep = try phase2_eval.runForcedRecGenEval(
        allocator,
        device,
        photon_kernels,
        &loaded.weights,
        prompt,
        cont,
        cfg.recall_k,
        max_ctx,
        64,
        cfg.bg_mode,
    );
    defer rep.deinit();

    std.debug.print("  [P3-G5 {s}] H={d} K={d} | HierPPL={d:.4} RecPPL={d:.4} (delta={d:.3}%) | KL={d:.5} (max={d:.4}) | top1={d:.2}% | free={d}/{d} | low_enc={d}\n", .{
        cfg.model_label,
        cfg.cont_len,
        cfg.recall_k,
        rep.hier_ppl,
        rep.rec_ppl,
        rep.rel_ppl_delta_rec_vs_hier * 100.0,
        rep.mean_kl,
        rep.max_kl,
        rep.top1_overlap * 100.0,
        rep.free_matches,
        rep.free_gen_tokens,
        rep.rec_lower_enc_decode_dispatches,
    });
    const pass = (rep.rec_lower_enc_decode_dispatches == 0) and (rep.rel_ppl_delta_rec_vs_hier <= 0.01);
    const rec = try std.fmt.allocPrint(
        allocator,
        "{{\"run_id\":\"{s}\",\"gate\":\"P3-G5\",\"utc\":\"{s}\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"prompt_len\":{d},\"horizon\":{d},\"k\":{d},\"hier_ppl\":{d:.6},\"rec_ppl\":{d:.6},\"rel_delta\":{d:.6},\"mean_kl\":{d:.6},\"max_kl\":{d:.6},\"top1\":{d:.4},\"free_matches\":{d},\"free_total\":{d},\"lower_enc_disp\":{d},\"status\":\"{s}\"}}",
        .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, cfg.prompt_len, cfg.cont_len, cfg.recall_k, rep.hier_ppl, rep.rec_ppl, rep.rel_ppl_delta_rec_vs_hier, rep.mean_kl, rep.max_kl, rep.top1_overlap, rep.free_matches, rep.free_gen_tokens, rep.rec_lower_enc_decode_dispatches, if (pass) "PASS" else "FAIL" },
    );
    defer allocator.free(rec);
    try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
}

/// P3-G7: Fresh Untouched Confirmation (requires explicit `--allow-confirmation`).
fn runG7Confirm(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    bpe: *const model.BpeTokenizer,
    ts_str: []const u8,
    cfg: Phase3Config,
) !void {
    if (!cfg.allow_confirmation) return error.ConfirmationPartitionBlocked;

    var conf_cfg = cfg;
    conf_cfg.partition = .fw_confirm;
    conf_cfg.seed = cfg.seed + 99;

    // 1. Multi-window paired confirmation PPL + 95% bootstrap CI
    try runG0Eval(allocator, io, device, photon_kernels, bpe, ts_str, conf_cfg);

    // 2. Fresh confirmation needles (unseen seed!)
    const trials = try phase3_eval.buildNeedleTrials(allocator, bpe, cfg.needle_trials, cfg.needle_filler_sents, 128, 16, cfg.seed + 99, cfg.include_multi_needle);
    defer {
        for (trials) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    if (cfg.native_hint8_rfrt_path) |npath| {
        var ns = try phase3_eval.runNeedleSuiteNative(allocator, io, device, photon_kernels, npath, bpe, trials, cfg.needle_max_new);
        defer ns.deinit();
        try logNeedleSummary(allocator, io, conf_cfg, ts_str, "P3-G7", "native_hint8", &ns, 0);

        if (cfg.run_capabilities) {
            const cap = try phase3_eval.runCapabilitySuiteNative(allocator, io, device, photon_kernels, npath, bpe);
            std.debug.print("  [P3-G7 Cap Native HINT8] total={d}/{d} | math={d}/{d} ifeval={d}/{d} code={d}/{d} factual={d}/{d}\n", .{
                cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.math_total, cap.ifeval_pass, cap.ifeval_total, cap.code_pass, cap.code_total, cap.factual_pass, cap.factual_total,
            });
            const rec = try std.fmt.allocPrint(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"P3-G7\",\"utc\":\"{s}\",\"kind\":\"capability\",\"model\":\"native_hint8\",\"total_pass\":{d},\"total_tasks\":{d},\"math\":{d},\"ifeval\":{d},\"code\":{d},\"factual\":{d}}}",
                .{ cfg.run_id, ts_str, cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.ifeval_pass, cap.code_pass, cap.factual_pass },
            );
            defer allocator.free(rec);
            try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
        }
    }

    if (cfg.photon_rfrt_path) |ppath| {
        var loaded = try loadPhotonWeights(allocator, io, device, ppath);
        defer loaded.weights.deinit();

        const ecfg = phase3_eval.PhotonEvalConfig{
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
            .max_context_tokens = cfg.max_context_tokens,
        };

        var ps = try phase3_eval.runNeedleSuitePhoton(allocator, device, photon_kernels, &loaded.weights, bpe, trials, cfg.needle_max_new, ecfg, @tagName(cfg.router_mode));
        defer ps.deinit();
        try logNeedleSummary(allocator, io, conf_cfg, ts_str, "P3-G7", &loaded.manifest_sha, &ps, cfg.recall_k);

        if (cfg.run_capabilities) {
            const cap = try phase3_eval.runCapabilitySuitePhoton(allocator, device, photon_kernels, &loaded.weights, bpe, ecfg, cfg.model_label);
            std.debug.print("  [P3-G7 Cap PHOTON {s}] total={d}/{d} | math={d}/{d} ifeval={d}/{d} code={d}/{d} factual={d}/{d} | low_enc={d}\n", .{
                cfg.model_label, cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.math_total, cap.ifeval_pass, cap.ifeval_total, cap.code_pass, cap.code_total, cap.factual_pass, cap.factual_total, cap.total_lower_enc_dispatches,
            });
            const rec = try std.fmt.allocPrint(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"P3-G7\",\"utc\":\"{s}\",\"kind\":\"capability\",\"model\":\"{s}\",\"manifest_sha\":\"{s}\",\"total_pass\":{d},\"total_tasks\":{d},\"math\":{d},\"ifeval\":{d},\"code\":{d},\"factual\":{d},\"lower_enc_disp\":{d}}}",
                .{ cfg.run_id, ts_str, cfg.model_label, loaded.manifest_sha, cap.totalPass(), cap.totalTasks(), cap.math_pass, cap.ifeval_pass, cap.code_pass, cap.factual_pass, cap.total_lower_enc_dispatches },
            );
            defer allocator.free(rec);
            try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec);
        }
    }
}
