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
const gdn_lift = @import("gdn_lift.zig");
const awsp = @import("analytical_wsp.zig");
const phase2_eval = @import("phase2_eval.zig");
const block_compile = @import("block_compile.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const GdnKernelLib = metal.GdnKernelLib;
const PhotonConfig = photon.PhotonConfig;
const TeacherConfig = teacher.TeacherConfig;
const StreamingSafetensors = wsp.StreamingSafetensors;
const StreamingQwen38LayerGpu = wsp.StreamingQwen38LayerGpu;

pub const Phase2Mode = enum {
    g0_g1,
    g2,
    g3_g5,
    g4,
    g6,

    pub fn parse(s: []const u8) ?Phase2Mode {
        if (std.mem.eql(u8, s, "g0_g1")) return .g0_g1;
        if (std.mem.eql(u8, s, "g2")) return .g2;
        if (std.mem.eql(u8, s, "g3_g5")) return .g3_g5;
        if (std.mem.eql(u8, s, "g4")) return .g4;
        if (std.mem.eql(u8, s, "g6")) return .g6;
        return null;
    }
};

pub const Phase2Options = struct {
    mode: Phase2Mode,
    hf_dir: []const u8,
    corpus_dir: []const u8 = "zig-out/hf-cache/wikitext2-full",
    phase2_rfrt_path: ?[]const u8 = null,
    native_hint8_rfrt_path: ?[]const u8 = null,
    export_rfrt_path: ?[]const u8 = null,
    ledger_out_path: ?[]const u8 = "docs/experiments/wsp/phase2_ledger.jsonl",
    run_id: []const u8 = "p2_default",
    chunk_sizes: [2]usize = .{ 4, 4 },
    prefix_lens: [2]usize = .{ 2, 2 },
    enc1_layers: ?usize = null,
    enc2_layers: ?usize = null,
    dec2_layers: ?usize = null,
    swa_window: u32 = 128,
    sparse_recall_k: u32 = 16,
    indexer_dim: u32 = 128,
    indexer_heads: u32 = 4,
    bos_sink_conv1: bool = false,
    lambda_rel: f64 = 0.01,
    cal_tokens: usize = 2048,
    seq_len: usize = 512,
    eval_windows: usize = 24,
    max_context: usize = 4096,
    seed: u64 = 42,
    use_test_split: bool = false,
    compile_recgen: bool = true,
    // P2-G3/G5 options
    profile_layers: bool = false,
    prune_count: usize = 0,
    prune_layers_csv: ?[]const u8 = null,
    prune_gdn_only: bool = false,
    compile_mode: block_compile.CompileMode = .absorb_and_heal_cascade,
    build_photon: bool = true,
    // P2-G2 / P2-G6 options
    recgen_horizons_csv: []const u8 = "64,256,1024",
    run_capabilities: bool = true,
    one_softmax_bg_mode: generation.OneSoftmaxBgMode = .none,
};

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

fn appendLedgerLine(allocator: std.mem.Allocator, io: Io, path_opt: ?[]const u8, line: []const u8) !void {
    const path = path_opt orelse return;
    if (std.fs.path.dirname(path)) |dir_name| {
        try Io.Dir.cwd().createDirPath(io, dir_name);
    }
    const existing: []u8 = Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => try allocator.alloc(u8, 0),
        else => return err,
    };
    defer allocator.free(existing);

    const combined = try allocator.alloc(u8, existing.len + line.len + 1);
    defer allocator.free(combined);
    @memcpy(combined[0..existing.len], existing);
    @memcpy(combined[existing.len .. existing.len + line.len], line);
    combined[existing.len + line.len] = '\n';

    const dir_name = std.fs.path.dirname(path) orelse ".";
    const base_name = std.fs.path.basename(path);
    var dir = try Io.Dir.cwd().openDir(io, dir_name, .{});
    defer dir.close(io);
    try model.writeFileChunked(dir, io, base_name, combined);
}

const NativeDetailedRef = struct {
    allocator: std.mem.Allocator,
    mean_nll: f64,
    ppl: f64,
    total_targets: usize,
    per_window_nll: []f64,
    h_norm: []f32, // [total_targets, d_model]
    targets: []u32, // [total_targets]
    lm_name: []u8,
    wall_ms: f64,
    peak_gpu_bytes: u64,

    fn deinit(self: *NativeDetailedRef) void {
        self.allocator.free(self.per_window_nll);
        self.allocator.free(self.h_norm);
        self.allocator.free(self.targets);
        self.allocator.free(self.lm_name);
    }
};

fn runNativeStreamingDetailed(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const GdnKernelLib,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    windows: []const []const u32,
    precision: metal_distill.TrainPrecision,
) !NativeDetailedRef {
    const t0 = nowNs();
    const d = t_cfg.d_model;
    const v = t_cfg.vocab_size;
    const n_wins = windows.len;
    const seq_len = windows[0].len;
    const n_rows = n_wins * (seq_len - 1);

    var nb_emb: [192]u8 = undefined;
    const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;

    const h_cur = try allocator.alloc(f32, n_wins * seq_len * d);
    defer allocator.free(h_cur);
    {
        var emb_t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ v, d });
        defer emb_t.deinit();
        try stream.readCheckedHostTensor(emb_name, &emb_t);
        const emb_s = try emb_t.asSliceConst(f32);
        for (windows, 0..) |win, wi| {
            try photon.ops.embedLookup(win, emb_s, v, d, h_cur[wi * seq_len * d ..][0 .. seq_len * d]);
        }
    }

    var gpu_layer = try StreamingQwen38LayerGpu.init(allocator, device, train_kernels, photon_kernels, gdn_kernels, t_cfg, precision);
    defer gpu_layer.deinit();

    var peak_gpu = device.driverCurrentAllocatedBytes();
    const micro_batch: usize = if (d >= 4096) @min(n_wins, 2) else @min(n_wins, 8);

    for (0..t_cfg.n_layers) |li| {
        try gpu_layer.loadLayerFromStream(stream, prefix, li);
        const cg = device.driverCurrentAllocatedBytes();
        if (cg > peak_gpu) peak_gpu = cg;

        var w_off: usize = 0;
        while (w_off < n_wins) {
            const w_end = @min(w_off + micro_batch, n_wins);
            const mb = w_end - w_off;
            const h_mb = h_cur[w_off * seq_len * d .. w_end * seq_len * d];
            const out_mb = try gpu_layer.forwardLayerBatch(li, h_mb, mb, seq_len);
            @memcpy(h_mb, out_mb.h_out);
            w_off = w_end;
        }
    }

    const final_norm = try allocator.alloc(f32, d);
    defer allocator.free(final_norm);
    var nb_norm: [192]u8 = undefined;
    const norm_name = std.fmt.bufPrint(&nb_norm, "{s}norm.weight", .{prefix}) catch return error.InvalidDimensions;
    try stream.readTensorAsF32FoldPlusOne(norm_name, final_norm, t_cfg.fold_plus_one_norms);

    const h_norm = try allocator.alloc(f32, n_rows * d);
    errdefer allocator.free(h_norm);
    const targets = try allocator.alloc(u32, n_rows);
    errdefer allocator.free(targets);

    var r_idx: usize = 0;
    for (windows, 0..) |win, wi| {
        const hw = h_cur[wi * seq_len * d ..][0 .. seq_len * d];
        for (0..seq_len - 1) |p| {
            photon.ops.rmsNormVec(hw[p * d ..][0..d], final_norm, t_cfg.norm_eps, h_norm[r_idx * d ..][0..d]);
            targets[r_idx] = win[p + 1];
            r_idx += 1;
        }
    }

    var nb_lm: [192]u8 = undefined;
    const lm_name_slice: []const u8 = if (stream.findTensor("lm_head.weight") != null)
        "lm_head.weight"
    else blk: {
        const alt = std.fmt.bufPrint(&nb_lm, "{s}lm_head.weight", .{prefix}) catch return error.InvalidDimensions;
        if (stream.findTensor(alt) != null) break :blk alt;
        break :blk emb_name;
    };
    const lm_name_owned = try allocator.dupe(u8, lm_name_slice);
    errdefer allocator.free(lm_name_owned);

    const v_chunk: usize = 4096;
    const w_chunk = try allocator.alloc(f32, v_chunk * d);
    defer allocator.free(w_chunk);
    const logits_c = try allocator.alloc(f32, n_rows * v_chunk);
    defer allocator.free(logits_c);
    const row_max = try allocator.alloc(f64, n_rows);
    defer allocator.free(row_max);
    @memset(row_max, -std.math.inf(f64));
    const row_se = try allocator.alloc(f64, n_rows);
    defer allocator.free(row_se);
    @memset(row_se, 0.0);
    const row_tgt = try allocator.alloc(f64, n_rows);
    defer allocator.free(row_tgt);
    @memset(row_tgt, 0.0);

    var v_off: usize = 0;
    while (v_off < v) {
        const v_take = @min(v_chunk, v - v_off);
        try stream.readTensorSliceAsF32(lm_name_owned, v_off * d, w_chunk[0 .. v_take * d]);
        teacher.linearForwardParallel(h_norm, w_chunk[0 .. v_take * d], null, n_rows, d, v_take, logits_c[0 .. n_rows * v_take], 8);
        for (0..n_rows) |r| {
            const lr = logits_c[r * v_take ..][0..v_take];
            var cm: f64 = -std.math.inf(f64);
            for (lr) |lv| {
                if (@as(f64, lv) > cm) cm = lv;
            }
            var cse: f64 = 0.0;
            for (lr) |lv| cse += @exp(@as(f64, lv) - cm);
            const mn = @max(row_max[r], cm);
            const old_s = if (row_se[r] > 0.0) row_se[r] * @exp(row_max[r] - mn) else 0.0;
            row_se[r] = old_s + cse * @exp(cm - mn);
            row_max[r] = mn;
            const tgt: usize = @intCast(targets[r]);
            if (tgt >= v_off and tgt < v_off + v_take) row_tgt[r] = lr[tgt - v_off];
        }
        v_off += v_take;
    }

    const per_win = try allocator.alloc(f64, n_wins);
    errdefer allocator.free(per_win);
    const t_per_w = seq_len - 1;
    var nll_sum: f64 = 0.0;
    for (0..n_wins) |wi| {
        var wn: f64 = 0.0;
        for (0..t_per_w) |p| {
            const r = wi * t_per_w + p;
            const lse = row_max[r] + @log(row_se[r]);
            const v_nll = -(row_tgt[r] - lse);
            wn += v_nll;
            nll_sum += v_nll;
        }
        per_win[wi] = wn / @as(f64, @floatFromInt(t_per_w));
    }
    const mean_nll = nll_sum / @as(f64, @floatFromInt(n_rows));
    return .{
        .allocator = allocator,
        .mean_nll = mean_nll,
        .ppl = @exp(mean_nll),
        .total_targets = n_rows,
        .per_window_nll = per_win,
        .h_norm = h_norm,
        .targets = targets,
        .lm_name = lm_name_owned,
        .wall_ms = elapsedMs(t0),
        .peak_gpu_bytes = peak_gpu,
    };
}

pub fn uploadWspToEngine(
    allocator: std.mem.Allocator,
    io: Io,
    engine: *metal_distill.MetalDistillEngine,
    adapters: *const wsp.WspAdapterInitReport,
    hf_dir: []const u8,
) !void {
    const level_adapters = try allocator.alloc(metal_distill.StreamingLevelAdapters, adapters.levels.len);
    defer allocator.free(level_adapters);
    for (adapters.levels, 0..) |*lv, li| {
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
        .enc_embed = try adapters.enc_embed.asSliceConst(f32),
        .start_latent = if (adapters.start_latent) |*sl| try sl.asSliceConst(f32) else null,
        .indexer_w_q = try adapters.indexer_w_q.asSliceConst(f32),
        .indexer_w_k = try adapters.indexer_w_k.asSliceConst(f32),
        .indexer_w_head = try adapters.indexer_w_head.asSliceConst(f32),
        .levels = level_adapters,
    };
    var enc_teacher_layers: [photon.MAX_LEVELS][]const usize = @splat(&.{});
    var dec_teacher_layers: [photon.MAX_LEVELS][]const usize = @splat(&.{});
    enc_teacher_layers[0] = adapters.mapping.enc1Slice();
    dec_teacher_layers[0] = adapters.mapping.dec1Slice();
    if (adapters.target_cfg.num_levels >= 2) {
        enc_teacher_layers[1] = adapters.mapping.enc2Slice();
        dec_teacher_layers[1] = adapters.mapping.dec2Slice();
    }
    const backbone_spec = metal_distill.StreamingBackboneSpec{
        .hf_dir = hf_dir,
        .layer_prefix = adapters.layer_prefix,
        .fold_plus_one_norms = adapters.fold_plus_one_norms,
        .enc_teacher_layers = enc_teacher_layers,
        .dec_teacher_layers = dec_teacher_layers,
    };
    try engine.uploadStreamingFromSafetensors(io, backbone_spec, stream_adapters);
}

pub fn compileRecGenOnDisjointVal(
    allocator: std.mem.Allocator,
    engine: *metal_distill.MetalDistillEngine,
    adapters: *const wsp.WspAdapterInitReport,
    cal_windows: []const []const u32,
    val_windows: []const []const u32,
    seq_len: usize,
    pre_val_ppl: f64,
) !struct {
    e_rec_before: f64,
    e_rec_after_offline: f64,
    e_rec_after_closed_loop: f64,
    best_lam: f64,
    kept_prior: bool,
    applied: bool,
    post_val_ppl: f64,
} {
    const cfg_rg = &adapters.target_cfg;
    const c1 = cfg_rg.chunk_sizes[0];
    const c2 = cfg_rg.chunk_sizes[1];
    const q1 = seq_len / c1;
    const q2 = q1 / c2;
    const d_m = cfg_rg.d_model;
    const flat_in = c2 * d_m;
    if (q2 == 0 or cfg_rg.num_levels < 2) {
        return .{
            .e_rec_before = 0,
            .e_rec_after_offline = 0,
            .e_rec_after_closed_loop = 0,
            .best_lam = 0,
            .kept_prior = true,
            .applied = false,
            .post_val_ppl = pre_val_ppl,
        };
    }

    const collectFlat = struct {
        fn run(
            alloc: std.mem.Allocator,
            eng: *metal_distill.MetalDistillEngine,
            wins: []const []const u32,
            q1_l: usize,
            q2_l: usize,
            c2_l: usize,
            dm: usize,
            ch_norm_w: ?[]const f32,
            ch_w: []const f32,
            ch_b: []const f32,
            eps: f32,
        ) !struct { x_hat_flat: []f32, a_true: []f32, n_chunks: usize } {
            const fin = c2_l * dm;
            const total_c = wins.len * q2_l;
            const x_hat_f = try alloc.alloc(f32, total_c * fin);
            errdefer alloc.free(x_hat_f);
            const a_true_f = try alloc.alloc(f32, total_c * dm);
            errdefer alloc.free(a_true_f);
            const pair_buf = try alloc.alloc(f32, 2 * q1_l * dm);
            defer alloc.free(pair_buf);
            const x_enc_norm = try alloc.alloc(f32, fin);
            defer alloc.free(x_enc_norm);

            var cur_c: usize = 0;
            for (wins) |w| {
                const one_w = [_][]const u32{w};
                try eng.collectBatchAdapterInputs(&one_w, .recgen_l1_pair, pair_buf, null, null);
                const x_enc = pair_buf[0 .. q1_l * dm];
                const x_dec = pair_buf[q1_l * dm .. 2 * q1_l * dm];
                for (0..q2_l) |g| {
                    const src_enc = x_enc[g * c2_l * dm ..][0..fin];
                    const src_dec = x_dec[g * c2_l * dm ..][0..fin];
                    const dst_hat = x_hat_f[cur_c * fin ..][0..fin];
                    if (ch_norm_w) |nw| {
                        photon.ops.rmsNormVec(src_dec, nw, eps, dst_hat);
                        photon.ops.rmsNormVec(src_enc, nw, eps, x_enc_norm);
                        photon.ops.linear(x_enc_norm, ch_w, ch_b, 1, fin, dm, a_true_f[cur_c * dm ..][0..dm]);
                    } else {
                        @memcpy(dst_hat, src_dec);
                        photon.ops.linear(src_enc, ch_w, ch_b, 1, fin, dm, a_true_f[cur_c * dm ..][0..dm]);
                    }
                    cur_c += 1;
                }
            }
            return .{ .x_hat_flat = x_hat_f, .a_true = a_true_f, .n_chunks = total_c };
        }
    };

    const top_lv = &adapters.levels[1];
    const ch_norm_w: ?[]const f32 = switch (top_lv.chunker) {
        .rmsnorm_linear => |*c| try c.norm_weight.asSliceConst(f32),
        else => null,
    };
    const w0_ch: []const f32 = switch (top_lv.chunker) {
        .rmsnorm_linear => |*c| try c.proj_weight.asSliceConst(f32),
        .pos_linear => |*c| try c.proj_weight.asSliceConst(f32),
        .linear => |*c| try c.proj_weight.asSliceConst(f32),
        .concat => return .{
            .e_rec_before = 0,
            .e_rec_after_offline = 0,
            .e_rec_after_closed_loop = 0,
            .best_lam = 0,
            .kept_prior = true,
            .applied = false,
            .post_val_ppl = pre_val_ppl,
        },
    };
    const b0_ch: []const f32 = switch (top_lv.chunker) {
        .rmsnorm_linear => |*c| try c.proj_bias.asSliceConst(f32),
        .pos_linear => |*c| try c.proj_bias.asSliceConst(f32),
        .linear => |*c| try c.proj_bias.asSliceConst(f32),
        .concat => unreachable,
    };

    const val_rg_wins = val_windows[0..@min(val_windows.len, 8)];
    const tr_rg = try collectFlat.run(allocator, engine, cal_windows, q1, q2, c2, d_m, ch_norm_w, w0_ch, b0_ch, cfg_rg.norm_eps);
    defer {
        allocator.free(tr_rg.x_hat_flat);
        allocator.free(tr_rg.a_true);
    }
    const va_rg = try collectFlat.run(allocator, engine, val_rg_wins, q1, q2, c2, d_m, ch_norm_w, w0_ch, b0_ch, cfg_rg.norm_eps);
    defer {
        allocator.free(va_rg.x_hat_flat);
        allocator.free(va_rg.a_true);
    }

    const w_new = try allocator.alloc(f32, d_m * flat_in);
    defer allocator.free(w_new);
    const b_new = try allocator.alloc(f32, d_m);
    defer allocator.free(b_new);
    const lam_grid = [_]f64{ 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0 };
    const rep = try awsp.selectLambdaAndFitPriorCenteredRidge(
        allocator,
        tr_rg.x_hat_flat,
        tr_rg.a_true,
        va_rg.x_hat_flat,
        va_rg.a_true,
        null,
        w0_ch,
        b0_ch,
        tr_rg.n_chunks,
        va_rg.n_chunks,
        flat_in,
        d_m,
        &lam_grid,
        w_new,
        b_new,
    );

    const e_before = rep.prior_val_mse * @as(f64, @floatFromInt(d_m));
    const e_after_offline = rep.best_val_mse * @as(f64, @floatFromInt(d_m));
    var e_after_closed = e_before;
    var post_ppl = pre_val_ppl;
    var applied = false;

    if (!rep.kept_prior) {
        try engine.updateTopChunkerWeights(w_new, b_new);
        const post_eval = try engine.evalWindowsMetal(val_windows, .{ .alpha = 0.25, .stop_grad_target = true }, @min(val_windows.len, 2));
        post_ppl = post_eval.perplexity;
        // Re-evaluate CLOSED-LOOP alignment with the NEW shared chunker weights (moving target check!)
        const va_cl = try collectFlat.run(allocator, engine, val_rg_wins, q1, q2, c2, d_m, ch_norm_w, w_new, b_new, cfg_rg.norm_eps);
        defer {
            allocator.free(va_cl.x_hat_flat);
            allocator.free(va_cl.a_true);
        }
        e_after_closed = awsp.evalLinearMse(va_cl.x_hat_flat, va_cl.a_true, w_new, b_new, va_cl.n_chunks, flat_in, d_m) * @as(f64, @floatFromInt(d_m));

        if (post_ppl <= pre_val_ppl * 1.015 and e_after_closed < e_before) {
            applied = true;
        } else {
            try engine.updateTopChunkerWeights(w0_ch, b0_ch);
            post_ppl = pre_val_ppl;
        }
    }

    return .{
        .e_rec_before = e_before,
        .e_rec_after_offline = e_after_offline,
        .e_rec_after_closed_loop = e_after_closed,
        .best_lam = rep.chosen_lambda_rel,
        .kept_prior = rep.kept_prior,
        .applied = applied,
        .post_val_ppl = post_ppl,
    };
}

// ---------------------------------------------------------------------------
// P2-G4: Fixed Multi-Layer, Matched-Head GDN Lifting & Richer Feature Sweep
// ---------------------------------------------------------------------------

fn runPhase2GdnSuite(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const GdnKernelLib,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    cal_windows: []const []const u32,
    val_windows: []const []const u32,
    opts: Phase2Options,
    model_tag: []const u8,
    out: *Io.Writer,
) !void {
    const d = t_cfg.d_model;
    const seq_len = cal_windows[0].len;
    const probe_len: usize = @min(seq_len, 256);
    const n_cal_w: usize = @min(cal_windows.len, 8);
    const n_val_w: usize = @min(val_windows.len, 2);
    const n_tot_w = n_cal_w + n_val_w;

    // Pick 3 GDN layers across depth: early (L0), mid (~N/2 GDN), late (last GDN)
    var probe_layers: [3]usize = .{ 0, 0, 0 };
    var n_pl: usize = 0;
    var mid_gdn: ?usize = null;
    var last_gdn: ?usize = null;
    for (0..t_cfg.n_layers) |li| {
        if (t_cfg.layerIsGdn(li)) {
            if (n_pl == 0) {
                probe_layers[0] = li;
                n_pl = 1;
            }
            if (li >= t_cfg.n_layers / 2 and mid_gdn == null) mid_gdn = li;
            last_gdn = li;
        }
    }
    if (mid_gdn) |li| {
        if (probe_layers[n_pl - 1] != li) {
            probe_layers[n_pl] = li;
            n_pl += 1;
        }
    }
    if (last_gdn) |li| {
        if (probe_layers[n_pl - 1] != li) {
            probe_layers[n_pl] = li;
            n_pl += 1;
        }
    }

    // Stream forward once to collect pre-layer activations for all 3 GDN probe layers
    const h_cur = try allocator.alloc(f32, n_tot_w * seq_len * d);
    defer allocator.free(h_cur);
    {
        var nb_emb: [192]u8 = undefined;
        const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;
        var emb_t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d });
        defer emb_t.deinit();
        try stream.readCheckedHostTensor(emb_name, &emb_t);
        const emb_s = try emb_t.asSliceConst(f32);
        for (cal_windows[0..n_cal_w], 0..) |win, wi| {
            try photon.ops.embedLookup(win, emb_s, t_cfg.vocab_size, d, h_cur[wi * seq_len * d ..][0 .. seq_len * d]);
        }
        for (val_windows[0..n_val_w], 0..) |win, vi| {
            try photon.ops.embedLookup(win, emb_s, t_cfg.vocab_size, d, h_cur[(n_cal_w + vi) * seq_len * d ..][0 .. seq_len * d]);
        }
    }

    var captured: [3][]f32 = .{ &.{}, &.{}, &.{} };
    var cap_init: usize = 0;
    defer for (0..cap_init) |i| allocator.free(captured[i]);
    for (0..n_pl) |i| {
        captured[i] = try allocator.alloc(f32, n_tot_w * probe_len * d);
        cap_init += 1;
    }

    const prec = metal_distill.TrainPrecision.resolve(.bf16_nax, train_kernels);
    var gpu_layer = try StreamingQwen38LayerGpu.init(allocator, device, train_kernels, photon_kernels, gdn_kernels, t_cfg, prec);
    defer gpu_layer.deinit();

    const micro_batch: usize = if (d >= 4096) @min(n_tot_w, 2) else @min(n_tot_w, 8);
    const max_pl = probe_layers[n_pl - 1];
    for (0..max_pl + 1) |li| {
        for (0..n_pl) |pi| {
            if (probe_layers[pi] == li) {
                for (0..n_tot_w) |wi| {
                    @memcpy(
                        captured[pi][wi * probe_len * d ..][0 .. probe_len * d],
                        h_cur[wi * seq_len * d ..][0 .. probe_len * d],
                    );
                }
            }
        }
        if (li == max_pl) break;
        try gpu_layer.loadLayerFromStream(stream, prefix, li);
        var w_off: usize = 0;
        while (w_off < n_tot_w) {
            const w_end = @min(w_off + micro_batch, n_tot_w);
            const mb = w_end - w_off;
            const h_mb = h_cur[w_off * seq_len * d .. w_end * seq_len * d];
            const out_mb = try gpu_layer.forwardLayerBatch(li, h_mb, mb, seq_len);
            @memcpy(h_mb, out_mb.h_out);
            w_off = w_end;
        }
    }

    const tmp_cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = d / 4,
        .d_model = d,
        .d_ff = t_cfg.d_ff,
        .n_heads = t_cfg.n_heads,
        .n_kv_heads = t_cfg.n_kv_heads,
        .head_dim = t_cfg.head_dim,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ 1, 1 },
        .norm_eps = t_cfg.norm_eps,
        .has_qk_norm = t_cfg.has_qk_norm,
        .has_attn_output_gate = t_cfg.attn_output_gate,
        .partial_rotary_factor = t_cfg.partial_rotary_factor,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ 1, 1 },
        .dec_gdn_mask = &.{ 1, 1 },
        .linear_num_key_heads = t_cfg.linear_num_key_heads,
        .linear_num_value_heads = t_cfg.linear_num_value_heads,
        .linear_key_head_dim = t_cfg.linear_key_head_dim,
        .linear_value_head_dim = t_cfg.linear_value_head_dim,
        .linear_conv_kernel_dim = t_cfg.linear_conv_kernel_dim,
    });

    const dk = t_cfg.linear_key_head_dim;
    const dv = t_cfg.linear_value_head_dim;
    const hv_count = t_cfg.linear_num_value_heads;
    const hk_count = t_cfg.linear_num_key_heads;
    const gva = hv_count / hk_count;
    const ck = t_cfg.linear_conv_kernel_dim;
    const cd = tmp_cfg.gdnConvDim();
    const kd = tmp_cfg.gdnKeyDim();
    const chunk_m: usize = 4;
    const chunks_per_win = probe_len / chunk_m;

    try out.print("\n=== P2-G4: Fixed Multi-Layer Matched-Head GDN Lifting & Feature Sweep ({s}, T={d}, {d} cal + {d} val wins) ===\n", .{ model_tag, probe_len, n_cal_w, n_val_w });
    try out.flush();

    for (0..n_pl) |pi| {
        const li = probe_layers[pi];
        var layer_w = try photon.TransformerLayerWeights.allocZeroedWithKind(allocator, &tmp_cfg, .linear_attention);
        defer layer_w.deinit();
        try stream.readGdnLayerInto(prefix, li, t_cfg.fold_plus_one_norms, &layer_w);
        const gdn_w = &layer_w.gdn.?;
        const anorm = try layer_w.attn_norm.asSliceConst(f32);

        // 1. CPU Exact WY vs Metal WY Prefill Parity & Timing on Val Window 0
        const val_h0 = captured[pi][n_cal_w * probe_len * d ..][0 .. probe_len * d];
        const normed_v0 = try allocator.alloc(f32, probe_len * d);
        defer allocator.free(normed_v0);
        photon.ops.rmsNormRows(val_h0, anorm, t_cfg.norm_eps, probe_len, d, normed_v0);

        var st_seq = try photon.ops.GdnLayerState.init(allocator, &tmp_cfg);
        defer st_seq.deinit(allocator);
        var st_wy = try photon.ops.GdnLayerState.init(allocator, &tmp_cfg);
        defer st_wy.deinit(allocator);
        const out_seq = try allocator.alloc(f32, probe_len * d);
        defer allocator.free(out_seq);
        const out_wy = try allocator.alloc(f32, probe_len * d);
        defer allocator.free(out_wy);

        try photon.ops.gdnLayerForwardSequence(allocator, &tmp_cfg, gdn_w, &st_seq, normed_v0, probe_len, out_seq);
        const chunk_lens = try allocator.alloc(usize, chunks_per_win);
        defer allocator.free(chunk_lens);
        @memset(chunk_lens, chunk_m);
        try gdn_lift.gdnLayerForwardChunkedWy(allocator, &tmp_cfg, gdn_w, &st_wy, normed_v0, probe_len, chunk_lens, out_wy);
        const wy_out_err = awsp.computeTensorErrorsF32(out_seq, out_wy);
        const wy_ssm_err = awsp.computeTensorErrorsF32(st_seq.ssm_state, st_wy.ssm_state);

        // 2. Compute MATCHED per-head naive 4x mean-pooling baseline across ALL heads!
        const coarse_len = chunks_per_win;
        const coarse_h = try allocator.alloc(f32, coarse_len * d);
        defer allocator.free(coarse_h);
        for (0..coarse_len) |g| {
            const dst = coarse_h[g * d ..][0..d];
            @memset(dst, 0.0);
            for (0..chunk_m) |s| {
                const src = val_h0[(g * chunk_m + s) * d ..][0..d];
                for (0..d) |j| dst[j] += 0.25 * src[j];
            }
        }
        const coarse_norm = try allocator.alloc(f32, coarse_len * d);
        defer allocator.free(coarse_norm);
        photon.ops.rmsNormRows(coarse_h, anorm, t_cfg.norm_eps, coarse_len, d, coarse_norm);
        var st_naive = try photon.ops.GdnLayerState.init(allocator, &tmp_cfg);
        defer st_naive.deinit(allocator);
        const out_naive = try allocator.alloc(f32, coarse_len * d);
        defer allocator.free(out_naive);
        try photon.ops.gdnLayerForwardSequence(allocator, &tmp_cfg, gdn_w, &st_naive, coarse_norm, coarse_len, out_naive);

        // Pick 3 representative heads by actual decay: slowest decay (longest memory), median, fastest decay!
        const a_log = try gdn_w.a_log.asSliceConst(f32);
        const dt_bias = try gdn_w.dt_bias.asSliceConst(f32);
        var head_order = try allocator.alloc(usize, hv_count);
        defer allocator.free(head_order);
        var head_decay = try allocator.alloc(f64, hv_count);
        defer allocator.free(head_decay);
        for (0..hv_count) |h| {
            head_order[h] = h;
            const sp_in: f64 = dt_bias[h];
            const sp = if (sp_in > 20.0) sp_in else @log(1.0 + @exp(sp_in));
            head_decay[h] = @exp(-@exp(@as(f64, a_log[h])) * sp);
        }
        // Sort descending by approximate decay alpha (index 0 = longest memory, index hv-1 = fastest decay)
        for (1..hv_count) |i| {
            const key = head_order[i];
            var j = i;
            while (j > 0 and head_decay[head_order[j - 1]] < head_decay[key]) : (j -= 1) {
                head_order[j] = head_order[j - 1];
            }
            head_order[j] = key;
        }
        const sel_heads = [_]usize{ head_order[0], head_order[hv_count / 2], head_order[hv_count - 1] };

        const w_qkv = try gdn_w.in_proj_qkv.asSliceConst(f32);
        const w_a = try gdn_w.in_proj_a.asSliceConst(f32);
        const w_b = try gdn_w.in_proj_b.asSliceConst(f32);
        const conv_w = try gdn_w.conv1d_weight.asSliceConst(f32);

        // Precompute conv1d-filtered QKV, a, b for all cal + val windows ONCE per layer!
        const all_norm = try allocator.alloc(f32, n_tot_w * probe_len * d);
        defer allocator.free(all_norm);
        const all_qkv_c = try allocator.alloc(f32, n_tot_w * probe_len * cd);
        defer allocator.free(all_qkv_c);
        const all_a = try allocator.alloc(f32, n_tot_w * probe_len * hv_count);
        defer allocator.free(all_a);
        const all_b = try allocator.alloc(f32, n_tot_w * probe_len * hv_count);
        defer allocator.free(all_b);
        const qkv_tmp = try allocator.alloc(f32, probe_len * cd);
        defer allocator.free(qkv_tmp);
        const conv_st = try allocator.alloc(f32, cd * ck);
        defer allocator.free(conv_st);
        const hist_len = ck - 1;

        for (0..n_tot_w) |wi| {
            const hw = captured[pi][wi * probe_len * d ..][0 .. probe_len * d];
            const nw = all_norm[wi * probe_len * d ..][0 .. probe_len * d];
            photon.ops.rmsNormRows(hw, anorm, t_cfg.norm_eps, probe_len, d, nw);
            teacher.linearForwardParallel(nw, w_qkv, null, probe_len, d, cd, qkv_tmp, 8);
            teacher.linearForwardParallel(nw, w_a, null, probe_len, d, hv_count, all_a[wi * probe_len * hv_count ..][0 .. probe_len * hv_count], 8);
            teacher.linearForwardParallel(nw, w_b, null, probe_len, d, hv_count, all_b[wi * probe_len * hv_count ..][0 .. probe_len * hv_count], 8);
            @memset(conv_st, 0.0);
            const dst_c = all_qkv_c[wi * probe_len * cd ..][0 .. probe_len * cd];
            for (0..probe_len) |t| {
                for (0..cd) |c| {
                    const base = c * ck;
                    var acc: f64 = 0.0;
                    for (0..hist_len) |j| acc += @as(f64, conv_w[base + j]) * @as(f64, conv_st[base + j]);
                    const xc = qkv_tmp[t * cd + c];
                    acc += @as(f64, conv_w[base + hist_len]) * @as(f64, xc);
                    dst_c[t * cd + c] = @floatCast(acc / (1.0 + @exp(-acc)));
                    if (hist_len > 0) {
                        for (0..hist_len - 1) |j| conv_st[base + j] = conv_st[base + j + 1];
                        conv_st[base + hist_len - 1] = xc;
                    }
                }
            }
        }

        try out.print(
            "[P2-G4 L{d}] Exact WY Parity: out_rel_l2={e:.3} ssm_rel_l2={e:.3} | Selected heads: long=H{d}(a0={d:.3}) mid=H{d}(a0={d:.3}) fast=H{d}(a0={d:.3})\n",
            .{ li, wy_out_err.rel_l2_err, wy_ssm_err.rel_l2_err, sel_heads[0], head_decay[sel_heads[0]], sel_heads[1], head_decay[sel_heads[1]], sel_heads[2], head_decay[sel_heads[2]] },
        );

        const n_cal_chunks = n_cal_w * chunks_per_win;
        const n_val_chunks = chunks_per_win; // val window 0 (`64` chunks at probe_len=256!)

        const k_f64 = try allocator.alloc(f64, probe_len * dk);
        defer allocator.free(k_f64);
        const q_f64 = try allocator.alloc(f64, probe_len * dk);
        defer allocator.free(q_f64);
        const v_f64 = try allocator.alloc(f64, probe_len * dv);
        defer allocator.free(v_f64);
        const steps = try allocator.alloc(gdn_lift.GdnHeadStep, probe_len);
        defer allocator.free(steps);
        const q_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dk)));

        for (sel_heads) |hv| {
            const hk = hv / gva;
            // Matched per-head naive 4x mean-pooling baseline error on Val Window 0!
            const s_seq_h = st_seq.ssm_state[hv * dk * dv ..][0 .. dk * dv];
            const s_nai_h = st_naive.ssm_state[hv * dk * dv ..][0 .. dk * dv];
            const matched_naive_err = awsp.computeTensorErrorsF32(s_seq_h, s_nai_h);

            // Build exact Compact-WY chunks for all cal + val windows for head `hv`
            const tr_wy = try allocator.alloc(gdn_lift.CompactWyChunk, n_cal_chunks);
            var tr_built: usize = 0;
            defer {
                for (tr_wy[0..tr_built]) |*w| w.deinit();
                allocator.free(tr_wy);
            }
            const ev_wy = try allocator.alloc(gdn_lift.CompactWyChunk, n_val_chunks);
            var ev_built: usize = 0;
            defer {
                for (ev_wy[0..ev_built]) |*w| w.deinit();
                allocator.free(ev_wy);
            }

            for (0..n_cal_w + 1) |wi| {
                const qc = all_qkv_c[wi * probe_len * cd ..][0 .. probe_len * cd];
                const aa = all_a[wi * probe_len * hv_count ..][0 .. probe_len * hv_count];
                const bb = all_b[wi * probe_len * hv_count ..][0 .. probe_len * hv_count];
                for (0..probe_len) |t| {
                    const q_src = qc[t * cd + hk * dk ..][0..dk];
                    const k_src = qc[t * cd + kd + hk * dk ..][0..dk];
                    const v_src = qc[t * cd + 2 * kd + hv * dv ..][0..dv];
                    var q_sq: f64 = 0.0;
                    var k_sq: f64 = 0.0;
                    for (0..dk) |j| {
                        q_sq += @as(f64, q_src[j]) * @as(f64, q_src[j]);
                        k_sq += @as(f64, k_src[j]) * @as(f64, k_src[j]);
                    }
                    const q_inv = q_scale / @sqrt(q_sq + 1e-6);
                    const k_inv = 1.0 / @sqrt(k_sq + 1e-6);
                    for (0..dk) |j| {
                        q_f64[t * dk + j] = @as(f64, q_src[j]) * q_inv;
                        k_f64[t * dk + j] = @as(f64, k_src[j]) * k_inv;
                    }
                    for (0..dv) |j| v_f64[t * dv + j] = @floatCast(v_src[j]);
                    const sp_in: f64 = @as(f64, aa[t * hv_count + hv]) + @as(f64, dt_bias[hv]);
                    const sp = if (sp_in > 20.0) sp_in else @log(1.0 + @exp(sp_in));
                    steps[t] = .{
                        .q = q_f64[t * dk ..][0..dk],
                        .k = k_f64[t * dk ..][0..dk],
                        .v = v_f64[t * dv ..][0..dv],
                        .alpha = @exp(-@exp(@as(f64, a_log[hv])) * sp),
                        .beta = 1.0 / (1.0 + @exp(-@as(f64, bb[t * hv_count + hv]))),
                    };
                }
                for (0..chunks_per_win) |g| {
                    const wy = try gdn_lift.CompactWyChunk.fromSteps(allocator, steps[g * chunk_m .. (g + 1) * chunk_m], dk, dv);
                    if (wi < n_cal_w) {
                        tr_wy[wi * chunks_per_win + g] = wy;
                        tr_built += 1;
                    } else {
                        ev_wy[g] = wy;
                        ev_built += 1;
                    }
                }
            }

            // Sweep causal feature dimensions `d_z in {8, 32, 64, 128}` and feature families
            // (`mean_proj` vs `pos_concat_proj`) with FIXED window-boundary SSM reset!
            const dz_grid = [_]usize{ 8, 32, 64, 128 };
            const s_true_ev = try allocator.alloc(f64, dk * dv);
            defer allocator.free(s_true_ev);
            const s_pred_ev = try allocator.alloc(f64, dk * dv);
            defer allocator.free(s_pred_ev);
            const s_step_true = try allocator.alloc(f64, dk * dv);
            defer allocator.free(s_step_true);
            const s_step_pred = try allocator.alloc(f64, dk * dv);
            defer allocator.free(s_step_pred);
            const s_nxt = try allocator.alloc(f64, dk * dv);
            defer allocator.free(s_nxt);

            for ([_]enum { mean_proj, pos_concat_proj }{ .mean_proj, .pos_concat_proj }) |feat_kind| {
                for (dz_grid) |dz| {
                    const z_tr = try allocator.alloc(f32, n_cal_chunks * dz);
                    defer allocator.free(z_tr);
                    const z_ev = try allocator.alloc(f32, n_val_chunks * dz);
                    defer allocator.free(z_ev);
                    @memset(z_tr, 0.0);
                    @memset(z_ev, 0.0);

                    const fillFeat = struct {
                        fn run(norm_w: []const f32, z_out: []f32, p_len: usize, dm: usize, cm: usize, dz_l: usize, fk: @TypeOf(feat_kind)) void {
                            const nc = p_len / cm;
                            const inv_s = 1.0 / @sqrt(@as(f32, @floatFromInt(dm)));
                            for (0..nc) |g| {
                                const dst = z_out[g * dz_l ..][0..dz_l];
                                for (0..cm) |s| {
                                    const h_t = norm_w[(g * cm + s) * dm ..][0..dm];
                                    if (fk == .mean_proj) {
                                        for (0..dm) |j| {
                                            const bucket = j % dz_l;
                                            const sign: f32 = if (((j / dz_l) & 1) == 0) 1.0 else -1.0;
                                            dst[bucket] += 0.25 * sign * h_t[j] * inv_s;
                                        }
                                    } else {
                                        // Position-preserving partitioned projection: each intra-chunk slot s gets dz/4 dedicated coords!
                                        const sub = @max(dz_l / cm, 1);
                                        const off = (s * sub) % dz_l;
                                        for (0..dm) |j| {
                                            const bucket = off + (j % sub);
                                            const sign: f32 = if (((j / sub) & 1) == 0) 1.0 else -1.0;
                                            dst[bucket] += sign * h_t[j] * inv_s;
                                        }
                                    }
                                }
                            }
                        }
                    };
                    for (0..n_cal_w) |wi| {
                        fillFeat.run(all_norm[wi * probe_len * d ..][0 .. probe_len * d], z_tr[wi * chunks_per_win * dz ..][0 .. chunks_per_win * dz], probe_len, d, chunk_m, dz, feat_kind);
                    }
                    fillFeat.run(all_norm[n_cal_w * probe_len * d ..][0 .. probe_len * d], z_ev, probe_len, d, chunk_m, dz, feat_kind);

                    var pred = try gdn_lift.fitCoarseGdnPredictor(allocator, .compact_wy_factors, z_tr, tr_wy, null, 0, dz, 0.1);
                    defer pred.deinit();

                    @memset(s_true_ev, 0.0);
                    @memset(s_pred_ev, 0.0);
                    var step_num: f64 = 0.0;
                    var step_den: f64 = 0.0;
                    var max_spec: f64 = 0.0;
                    for (0..n_val_chunks) |c| {
                        var tr_hat = try pred.predictDense(allocator, z_ev[c * dz ..][0..dz], true);
                        defer tr_hat.deinit();
                        const sn = gdn_lift.estimateSpectralNorm(tr_hat.a, dk);
                        if (sn > max_spec) max_spec = sn;
                        try ev_wy[c].applyToState(allocator, s_true_ev, s_step_true);
                        tr_hat.applyToState(s_true_ev, s_step_pred);
                        for (0..dk * dv) |idx| {
                            const diff = s_step_pred[idx] - s_step_true[idx];
                            step_num += diff * diff;
                            step_den += s_step_true[idx] * s_step_true[idx];
                        }
                        tr_hat.applyToState(s_pred_ev, s_nxt);
                        @memcpy(s_pred_ev, s_nxt);
                        @memcpy(s_true_ev, s_step_true);
                    }
                    const step_rel = @sqrt(step_num) / @max(@sqrt(step_den), 1e-12);
                    const roll_err = awsp.computeTensorErrorsF64(s_true_ev, s_pred_ev);

                    try out.print(
                        "  L{d} H{d} ({s: <15} dz={d: >3}): matched_naive={d:.4} | 1step={d:.4} rollout_{d}ch={d:.4} cos={d:.4} spec={d:.3} params={d}\n",
                        .{ li, hv, @tagName(feat_kind), dz, matched_naive_err.rel_l2_err, step_rel, n_val_chunks, roll_err.rel_l2_err, roll_err.cosine_sim, max_spec, pred.paramCount() },
                    );
                    const gline = try std.fmt.allocPrint(
                        allocator,
                        "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G4\",\"model\":\"{s}\",\"layer\":{d},\"head\":{d},\"head_alpha0\":{d:.4},\"feature\":\"{s}\",\"d_z\":{d},\"matched_naive_rel_l2\":{d:.6},\"matched_naive_cos\":{d:.6},\"unseen_1step_rel_l2\":{d:.6},\"rollout_chunks\":{d},\"rollout_rel_l2\":{d:.6},\"rollout_cos\":{d:.6},\"max_spec\":{d:.4},\"params\":{d},\"wy_exact_out_rel_l2\":{e:.6},\"wy_exact_ssm_rel_l2\":{e:.6}}}",
                        .{ opts.run_id, model_tag, li, hv, head_decay[hv], @tagName(feat_kind), dz, matched_naive_err.rel_l2_err, matched_naive_err.cosine_sim, step_rel, n_val_chunks, roll_err.rel_l2_err, roll_err.cosine_sim, max_spec, pred.paramCount(), wy_out_err.rel_l2_err, wy_ssm_err.rel_l2_err },
                    );
                    defer allocator.free(gline);
                    try appendLedgerLine(allocator, io, opts.ledger_out_path, gline);
                }
            }
        }
        try out.flush();
    }
}

fn parseUsizeCsv(allocator: std.mem.Allocator, csv: []const u8) ![]usize {
    var list: std.ArrayList(usize) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        const val = try std.fmt.parseInt(usize, trimmed, 10);
        try list.append(allocator, val);
    }
    return list.toOwnedSlice(allocator);
}

/// Main Phase II orchestrator (`refract-convert --phase2-mode <g0_g1|g2|g3_g5|g4> ...`).
pub fn runPhase2Pipeline(
    allocator: std.mem.Allocator,
    io: Io,
    opts: Phase2Options,
    out: *Io.Writer,
) !void {
    const t_all = nowNs();

    const cfg_bytes = blk: {
        var dir = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
        defer dir.close(io);
        break :blk try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
    };
    defer allocator.free(cfg_bytes);
    var t_cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

    var stream = try StreamingSafetensors.openDirPath(allocator, io, opts.hf_dir);
    defer stream.deinit();
    const prefix = stream.detectModelPrefix();
    t_cfg.resolveOptionalAttentionFromStore(&stream);
    const model_tag = std.fs.path.basename(opts.hf_dir);

    var hf_dir_handle = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
    defer hf_dir_handle.close(io);
    var bpe = try model.BpeTokenizer.openFile(allocator, hf_dir_handle, io, "tokenizer.json");
    defer bpe.deinit();

    const max_cal_w = @max(@as(usize, 1), opts.cal_tokens / opts.seq_len);
    var parts = try phase2_eval.loadDisjointPartitions(
        allocator,
        io,
        opts.corpus_dir,
        &bpe,
        opts.seq_len,
        max_cal_w,
        opts.eval_windows,
        opts.eval_windows,
    );
    defer parts.deinit();

    const eval_split_name: []const u8 = if (opts.use_test_split) "val_test" else "val_dev";
    const eval_wins = if (opts.use_test_split) parts.test_windows else parts.val_windows;
    const eval_hash = if (opts.use_test_split) parts.test_hash else parts.val_hash;

    try out.print(
        "\n=== REFRACT Phase II Analytical PHOTON Pipeline (mode={s}, run_id={s}) ===\n" ++
            "  source={s} ({d}L D={d} d_ff={d} V={d}) | corpus={s}\n" ++
            "  partitions: cal={d}f/{d}w ({d} tok, sha={s}) | val={d}f/{d}w ({d} tok, sha={s}) | test={d}f/{d}w ({d} tok, sha={s})\n" ++
            "  active_eval_split={s} ({d}x{d} = {d} pred targets)\n",
        .{
            @tagName(opts.mode), opts.run_id,
            opts.hf_dir, t_cfg.n_layers, t_cfg.d_model, t_cfg.d_ff, t_cfg.vocab_size, opts.corpus_dir,
            parts.cal_file_count, parts.cal_windows.len, parts.cal_tokens.len, parts.cal_hash[0..12],
            parts.val_file_count, parts.val_windows.len, parts.val_tokens.len, parts.val_hash[0..12],
            parts.test_file_count, parts.test_windows.len, parts.test_tokens.len, parts.test_hash[0..12],
            eval_split_name, eval_wins.len, opts.seq_len, eval_wins.len * (opts.seq_len - 1),
        },
    );
    try out.flush();

    var device = try Device.initDefault();
    defer device.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var gdn_kernels = try GdnKernelLib.init(&device);
    defer gdn_kernels.deinit();
    const prec = metal_distill.TrainPrecision.resolve(.bf16_nax, &train_kernels);

    switch (opts.mode) {
        .g4 => {
            try runPhase2GdnSuite(allocator, io, &device, &train_kernels, &photon_kernels, &gdn_kernels, &stream, t_cfg, prefix, parts.cal_windows, parts.val_windows, opts, model_tag, out);
        },
        .g6 => {
            const rfrt_path = opts.phase2_rfrt_path orelse return error.MissingArgument;
            const eval_stream = if (opts.use_test_split) parts.test_tokens else parts.val_tokens;
            const horizons = try parseUsizeCsv(allocator, opts.recgen_horizons_csv);
            defer allocator.free(horizons);
            const prompt_len: usize = 64;

            for (horizons) |h_len| {
                if (prompt_len + h_len > eval_stream.len) continue;
                const p_toks = eval_stream[0..prompt_len];
                const c_toks = eval_stream[prompt_len .. prompt_len + h_len];

                var nat_ppl: f64 = -1.0;
                var nat_tps: f64 = -1.0;
                if (opts.native_hint8_rfrt_path) |nh_path| {
                    const nat = try phase2_eval.evalNativeHint8ForcedStream(allocator, io, &device, &photon_kernels, nh_path, p_toks, c_toks);
                    nat_ppl = nat.ppl;
                    nat_tps = nat.decode_tok_s;
                    try out.print(
                        "[P2-G6/G7 Native HINT8 H={d} ({s})] ppl={d:.3} nll={d:.4} prefill={d:.1}ms decode={d:.2} tok/s driver_uma={d:.2} GiB\n",
                        .{ h_len, eval_split_name, nat.ppl, nat.mean_nll, nat.prefill_ms, nat.decode_tok_s, @as(f64, @floatFromInt(nat.driver_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0) },
                    );
                    try out.flush();
                    const nl = try std.fmt.allocPrint(
                        allocator,
                        "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G7_NATIVE\",\"model\":\"{s}\",\"rfrt\":\"{s}\",\"split\":\"{s}\",\"split_hash\":\"{s}\",\"prompt_len\":{d},\"horizon\":{d},\"nll\":{d:.6},\"ppl\":{d:.4},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"driver_uma_bytes\":{d}}}",
                        .{ opts.run_id, model_tag, nh_path, eval_split_name, eval_hash[0..16], prompt_len, h_len, nat.mean_nll, nat.ppl, nat.prefill_ms, nat.decode_tok_s, nat.driver_allocated_bytes },
                    );
                    defer allocator.free(nl);
                    try appendLedgerLine(allocator, io, opts.ledger_out_path, nl);
                }

                const dir_name = std.fs.path.dirname(rfrt_path) orelse ".";
                const base_name = std.fs.path.basename(rfrt_path);
                var rdir = try Io.Dir.cwd().openDir(io, dir_name, .{});
                defer rdir.close(io);
                var reader = try model.CheckpointReader.openFile(allocator, rdir, io, base_name);
                defer reader.deinit();
                var gpu_w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
                defer gpu_w.deinit();

                const k_grid = [_]u32{ 0, 1, 4, 16 };
                const bg_modes = [_]generation.OneSoftmaxBgMode{ .none, .mean };
                for (k_grid) |kv| {
                    for (bg_modes) |bgm| {
                        const r = try phase2_eval.evalPhotonRecGenForcedStream(allocator, &device, &photon_kernels, &gpu_w, p_toks, c_toks, kv, opts.max_context, bgm);
                        const rel_nat = if (nat_ppl > 0.0) ((r.ppl / nat_ppl) - 1.0) * 100.0 else 0.0;
                        const mb: f64 = 1024.0 * 1024.0;
                        try out.print(
                            "[P2-G6/G7 RecGen H={d} K={d: >2} bg={s: <4}] ppl={d:.3} (vs_nat={d:.2}%) prefill={d:.1}ms decode={d:.2} tok/s | lower_disp={d} bg_disp={d} bg_chunks={d} cov={d:.3} | UMA: w={d:.0}MB swa={d:.1}MB rec={d:.1}MB bg={d:.1}MB idx={d:.2}MB gdn={d:.1}MB enc={d:.1}MB drv={d:.2}GiB\n",
                            .{
                                h_len, kv, @tagName(bgm), r.ppl, rel_nat, r.prefill_ms, r.decode_tok_s,
                                r.lower_enc_decode_dispatches, r.one_softmax_bg_dispatches, r.one_softmax_bg_chunks_attended, r.mean_true_coverage,
                                @as(f64, @floatFromInt(r.mem_report.weights_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.swa_kv_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.recall_kv_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.bg_summary_kv_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.indexer_k_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.swa_gdn_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.enc_kv_allocated_bytes)) / mb,
                                @as(f64, @floatFromInt(r.mem_report.driver_current_allocated_bytes)) / (1024.0 * mb),
                            },
                        );
                        try out.flush();
                        const line = try std.fmt.allocPrint(
                            allocator,
                            "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G6\",\"model\":\"{s}\",\"rfrt\":\"{s}\",\"split\":\"{s}\",\"split_hash\":\"{s}\",\"prompt_len\":{d},\"horizon\":{d},\"recall_k\":{d},\"bg_mode\":\"{s}\",\"nll\":{d:.6},\"ppl\":{d:.4},\"native_ppl\":{d:.4},\"native_tok_s\":{d:.3},\"prefill_ms\":{d:.2},\"decode_tok_s\":{d:.3},\"lower_disp\":{d},\"rec_updates\":{d},\"bg_dispatches\":{d},\"bg_chunks_attended\":{d},\"mean_true_coverage\":{d:.4},\"weights_bytes\":{d},\"swa_kv_bytes\":{d},\"recall_kv_bytes\":{d},\"bg_kv_bytes\":{d},\"indexer_k_bytes\":{d},\"gdn_bytes\":{d},\"enc_kv_bytes\":{d},\"history_bytes\":{d},\"driver_uma_bytes\":{d}}}",
                            .{
                                opts.run_id, model_tag, rfrt_path, eval_split_name, eval_hash[0..16],
                                prompt_len, h_len, kv, @tagName(bgm),
                                r.mean_nll, r.ppl, nat_ppl, nat_tps, r.prefill_ms, r.decode_tok_s,
                                r.lower_enc_decode_dispatches, r.rec_updates, r.one_softmax_bg_dispatches, r.one_softmax_bg_chunks_attended, r.mean_true_coverage,
                                r.mem_report.weights_allocated_bytes, r.mem_report.swa_kv_allocated_bytes, r.mem_report.recall_kv_allocated_bytes,
                                r.mem_report.bg_summary_kv_allocated_bytes, r.mem_report.indexer_k_allocated_bytes, r.mem_report.swa_gdn_allocated_bytes,
                                r.mem_report.enc_kv_allocated_bytes, r.mem_report.history_tokens_bytes, r.mem_report.driver_current_allocated_bytes,
                            },
                        );
                        defer allocator.free(line);
                        try appendLedgerLine(allocator, io, opts.ledger_out_path, line);
                    }
                }
            }
        },
        .g2 => {
            const rfrt_path = opts.phase2_rfrt_path orelse return error.MissingArgument;
            const dir_name = std.fs.path.dirname(rfrt_path) orelse ".";
            const base_name = std.fs.path.basename(rfrt_path);
            var rdir = try Io.Dir.cwd().openDir(io, dir_name, .{});
            defer rdir.close(io);
            var reader = try model.CheckpointReader.openFile(allocator, rdir, io, base_name);
            defer reader.deinit();
            var gpu_w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
            defer gpu_w.deinit();

            const eval_stream = if (opts.use_test_split) parts.test_tokens else parts.val_tokens;
            const horizons = try parseUsizeCsv(allocator, opts.recgen_horizons_csv);
            defer allocator.free(horizons);

            const prompt_len: usize = 64;
            for (horizons) |h_len| {
                if (prompt_len + h_len > eval_stream.len) continue;
                var rep = try phase2_eval.runForcedRecGenEval(
                    allocator,
                    &device,
                    &photon_kernels,
                    &gpu_w,
                    eval_stream[0..prompt_len],
                    eval_stream[prompt_len .. prompt_len + h_len],
                    opts.sparse_recall_k,
                    opts.max_context,
                    @min(h_len, 128),
                    opts.one_softmax_bg_mode,
                );
                defer rep.deinit();

                try out.print(
                    "[P2-G2 Forced RecGen H={d} K={d} bg={s} ({s})] hier_ppl={d:.3} rec_ppl={d:.3} (delta={d:.2}%) mean_kl={d:.5} max_kl={d:.4} top1={d:.3} top5={d:.3} | lower_disp={d} bg_disp={d} rec_upd={d} cov={d:.3} rec_tps={d:.2} | free={d}/{d} first_div={d} ({d:.0}ms)\n",
                    .{
                        h_len, opts.sparse_recall_k, @tagName(opts.one_softmax_bg_mode), eval_split_name,
                        rep.hier_ppl, rep.rec_ppl, rep.rel_ppl_delta_rec_vs_hier * 100.0,
                        rep.mean_kl, rep.max_kl, rep.top1_overlap, rep.top5_overlap,
                        rep.rec_lower_enc_decode_dispatches, rep.one_softmax_bg_dispatches, rep.rec_updates, rep.mean_true_coverage, rep.rec_decode_tok_s,
                        rep.free_matches, rep.free_gen_tokens, rep.free_first_div, rep.wall_ms,
                    },
                );
                try out.flush();

                const line = try std.fmt.allocPrint(
                    allocator,
                    "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G2\",\"model\":\"{s}\",\"rfrt\":\"{s}\",\"split\":\"{s}\",\"split_hash\":\"{s}\",\"prompt_len\":{d},\"horizon\":{d},\"recall_k\":{d},\"hier_nll\":{d:.6},\"hier_ppl\":{d:.4},\"rec_nll\":{d:.6},\"rec_ppl\":{d:.4},\"rel_ppl_delta\":{d:.6},\"mean_kl\":{d:.6},\"max_kl\":{d:.6},\"top1\":{d:.4},\"top5\":{d:.4},\"first_forced_div\":{d},\"hier_lower_disp\":{d},\"rec_lower_disp\":{d},\"rec_updates\":{d},\"mean_recalled_blocks\":{d:.3},\"mean_true_coverage\":{d:.4},\"free_matches\":{d},\"free_total\":{d},\"free_first_div\":{d},\"wall_ms\":{d:.1}}}",
                    .{
                        opts.run_id, model_tag, rfrt_path, eval_split_name, eval_hash[0..16],
                        prompt_len, h_len, opts.sparse_recall_k,
                        rep.hier_nll, rep.hier_ppl, rep.rec_nll, rep.rec_ppl, rep.rel_ppl_delta_rec_vs_hier,
                        rep.mean_kl, rep.max_kl, rep.top1_overlap, rep.top5_overlap, rep.first_greedy_div_forced,
                        rep.hier_lower_enc_decode_dispatches, rep.rec_lower_enc_decode_dispatches, rep.rec_updates,
                        rep.mean_recalled_blocks, rep.mean_true_coverage,
                        rep.free_matches, rep.free_gen_tokens, rep.free_first_div, rep.wall_ms,
                    },
                );
                defer allocator.free(line);
                try appendLedgerLine(allocator, io, opts.ledger_out_path, line);
            }

            if (opts.run_capabilities) {
                var cap = try phase2_eval.runCapabilityAndNeedleSuite(allocator, &device, &photon_kernels, &gpu_w, &bpe, opts.sparse_recall_k, 4);
                defer cap.deinit();
                try out.print(
                    "[P2-G1/G8 Capability Suite ({s})] total={d}/{d} | multi_needle(K=4)={d}/{d} math={d}/{d} ifeval={d}/{d} code={d}/{d} factual={d}/{d}\n",
                    .{
                        rfrt_path, cap.totalPass(), cap.totalCount(),
                        cap.needle_pass, cap.needle_total,
                        cap.math_pass, cap.math_total,
                        cap.ifeval_pass, cap.ifeval_total,
                        cap.code_pass, cap.code_total,
                        cap.factual_pass, cap.factual_total,
                    },
                );
                for (cap.results) |cr| {
                    try out.print(
                        "  [{s: <12}] {s: <28}: pass={} prompt={d} elig={d} rec={d} lower_disp={d} tps={d:.1}\n",
                        .{ cr.category, cr.name, cr.passed, cr.prompt_tokens, cr.eligible_blocks, cr.recalled_blocks, cr.lower_enc_decode_disp, cr.decode_tps },
                    );
                }
                try out.flush();
                const cline = try std.fmt.allocPrint(
                    allocator,
                    "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-CAP\",\"model\":\"{s}\",\"rfrt\":\"{s}\",\"recall_k\":{d},\"needle_k\":4,\"total_pass\":{d},\"total_count\":{d},\"needle_pass\":{d},\"needle_total\":{d},\"math_pass\":{d},\"math_total\":{d},\"ifeval_pass\":{d},\"ifeval_total\":{d},\"code_pass\":{d},\"code_total\":{d},\"factual_pass\":{d},\"factual_total\":{d}}}",
                    .{
                        opts.run_id, model_tag, rfrt_path, opts.sparse_recall_k,
                        cap.totalPass(), cap.totalCount(),
                        cap.needle_pass, cap.needle_total,
                        cap.math_pass, cap.math_total,
                        cap.ifeval_pass, cap.ifeval_total,
                        cap.code_pass, cap.code_total,
                        cap.factual_pass, cap.factual_total,
                    },
                );
                defer allocator.free(cline);
                try appendLedgerLine(allocator, io, opts.ledger_out_path, cline);
            }
        },
        .g0_g1 => {
            // 1. Native BF16 reference on active eval split (strictly disjoint from cal!)
            var native_ref = try runNativeStreamingDetailed(allocator, &device, &train_kernels, &photon_kernels, &gdn_kernels, &stream, t_cfg, prefix, eval_wins, prec);
            defer native_ref.deinit();

            try out.print(
                "[P2-G0 Native BF16 ({s}, {s})] nll={d:.4} ppl={d:.3} targets={d} ({d:.0}ms, peak_gpu={d:.2} GiB)\n",
                .{ model_tag, eval_split_name, native_ref.mean_nll, native_ref.ppl, native_ref.total_targets, native_ref.wall_ms, @as(f64, @floatFromInt(native_ref.peak_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0) },
            );
            try out.flush();
            {
                const l = try std.fmt.allocPrint(
                    allocator,
                    "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G0\",\"model\":\"{s}\",\"precision\":\"bf16\",\"split\":\"{s}\",\"split_hash\":\"{s}\",\"windows\":{d},\"seq_len\":{d},\"targets\":{d},\"nll\":{d:.6},\"ppl\":{d:.4},\"wall_ms\":{d:.1}}}",
                    .{ opts.run_id, model_tag, eval_split_name, eval_hash[0..16], eval_wins.len, opts.seq_len, native_ref.total_targets, native_ref.mean_nll, native_ref.ppl, native_ref.wall_ms },
                );
                defer allocator.free(l);
                try appendLedgerLine(allocator, io, opts.ledger_out_path, l);
            }

            // 2. Optional Native HINT8-PC control on identical windows (separates BF16 vs HINT8 quant loss!)
            if (opts.native_hint8_rfrt_path) |nh_path| {
                var nh = try phase2_eval.evalNativeHint8Windows(allocator, io, &device, &photon_kernels, nh_path, eval_wins);
                defer nh.deinit();
                std.debug.assert(nh.total_targets == native_ref.total_targets);
                const boot = try phase2_eval.computePairedBootstrapDelta(allocator, native_ref.per_window_nll, nh.per_window_nll, 20261214, 1000);
                try out.print(
                    "[P2-G0 Native HINT8 ({s}, {s})] nll={d:.4} ppl={d:.3} delta_vs_bf16={d:.2}% (95% CI [{d:.2}%, {d:.2}%]) targets={d} ({d:.0}ms)\n",
                    .{ nh_path, eval_split_name, nh.mean_nll, nh.ppl, boot.rel_ppl_delta * 100.0, boot.rel_ppl_ci95_low * 100.0, boot.rel_ppl_ci95_high * 100.0, nh.total_targets, nh.wall_ms },
                );
                try out.flush();
                const l = try std.fmt.allocPrint(
                    allocator,
                    "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G0_HINT8\",\"model\":\"{s}\",\"rfrt\":\"{s}\",\"split\":\"{s}\",\"targets\":{d},\"nll\":{d:.6},\"ppl\":{d:.4},\"rel_ppl_delta_vs_bf16\":{d:.6},\"ci95_lo\":{d:.6},\"ci95_hi\":{d:.6},\"wall_ms\":{d:.1}}}",
                    .{ opts.run_id, model_tag, nh_path, eval_split_name, nh.total_targets, nh.mean_nll, nh.ppl, boot.rel_ppl_delta, boot.rel_ppl_ci95_low, boot.rel_ppl_ci95_high, nh.wall_ms },
                );
                defer allocator.free(l);
                try appendLedgerLine(allocator, io, opts.ledger_out_path, l);
            }

            // 3. Build full-dec1 PHOTON (strictly calibrated on `cal_windows`) & run full Hierarchy + K Ablation Matrix!
            const overrides = conv_init.AsymmetricOverrides{
                .enc1_layers = opts.enc1_layers,
                .enc2_layers = opts.enc2_layers,
                .dec2_layers = opts.dec2_layers,
                .chunk_sizes = opts.chunk_sizes,
                .prefix_lens = opts.prefix_lens,
            };
            var adapters = try wsp.runStreamingWspAdaptersOnly(allocator, io, &device, &train_kernels, &photon_kernels, &gdn_kernels, opts.hf_dir, parts.cal_windows, .{
                .preset = .auto,
                .layer_map_mode = .full_dec1,
                .overrides = overrides,
                .swa_window = opts.swa_window,
                .sparse_recall_k = opts.sparse_recall_k,
                .indexer_dim = opts.indexer_dim,
                .indexer_heads = opts.indexer_heads,
                .lambda_rel = opts.lambda_rel,
                .bos_sink_conv1 = opts.bos_sink_conv1,
                .bos_token_id = t_cfg.bos_token_id,
                .seed = opts.seed,
                .num_threads = 8,
                .precision = prec,
                .max_cal_tokens = opts.cal_tokens,
            }, out);
            defer adapters.deinit();

            const zero_mask = calibrate.TrainableMask{};
            var engine = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_kernels, &photon_kernels, null, adapters.target_cfg, prec, &zero_mask);
            defer engine.deinit();
            try uploadWspToEngine(allocator, io, &engine, &adapters, opts.hf_dir);

            const per_win = try allocator.alloc(f64, eval_wins.len);
            defer allocator.free(per_win);
            const cand_h = try allocator.alloc(f32, native_ref.total_targets * t_cfg.d_model);
            defer allocator.free(cand_h);

            const k_sweep = [_]u32{ 0, 1, 4, 16 };
            for (k_sweep) |kv| {
                for ([_]bool{ false, true }) |zero_pref| {
                    const want_kl = (!zero_pref and (kv == 0 or kv == 4 or kv == 16));
                    const det = try engine.evalWindowsMetalDetailed(
                        eval_wins,
                        .{ .alpha = 0.25, .stop_grad_target = true },
                        @min(eval_wins.len, 2),
                        zero_pref,
                        kv,
                        per_win,
                        if (want_kl) cand_h else null,
                    );
                    std.debug.assert(det.total_targets == native_ref.total_targets);
                    const boot = try phase2_eval.computePairedBootstrapDelta(allocator, native_ref.per_window_nll, per_win, 20261214, 1000);

                    var kl_mean: f64 = -1.0;
                    var top1: f64 = -1.0;
                    var top5: f64 = -1.0;
                    if (want_kl) {
                        const klm = try phase2_eval.computeStreamedKlAndOverlap(allocator, &stream, native_ref.lm_name, native_ref.h_norm, cand_h, native_ref.targets, t_cfg.d_model, t_cfg.vocab_size, 1024);
                        kl_mean = klm.mean_kl;
                        top1 = klm.top1_overlap;
                        top5 = klm.top5_overlap;
                    }

                    // Theoretical max fine coverage at T=seq_len for W, K, B=16
                    const b_stride = opts.chunk_sizes[0] * opts.chunk_sizes[1];
                    const max_fine = @min(opts.seq_len, @as(usize, opts.swa_window) + @as(usize, kv) * b_stride);
                    const max_cov_end = @as(f64, @floatFromInt(max_fine)) / @as(f64, @floatFromInt(opts.seq_len));

                    try out.print(
                        "[P2-G1 Ablation K={d: >2} zero_pref={s: <5} bos_sink={}] ppl={d:.3} (delta={d:.2}%, CI=[{d:.2}%, {d:.2}%]) kl={d:.4} top1={d:.3} max_cov={d:.2}\n",
                        .{ kv, if (zero_pref) "true" else "false", opts.bos_sink_conv1, det.perplexity, boot.rel_ppl_delta * 100.0, boot.rel_ppl_ci95_low * 100.0, boot.rel_ppl_ci95_high * 100.0, kl_mean, top1, max_cov_end },
                    );
                    try out.flush();

                    const l = try std.fmt.allocPrint(
                        allocator,
                        "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G1\",\"model\":\"{s}\",\"split\":\"{s}\",\"split_hash\":\"{s}\",\"seq_len\":{d},\"windows\":{d},\"targets\":{d},\"swa_w\":{d},\"recall_k\":{d},\"zero_coarse_prefix\":{},\"bos_sink\":{},\"native_ppl\":{d:.4},\"photon_nll\":{d:.6},\"photon_ppl\":{d:.4},\"rel_ppl_delta\":{d:.6},\"ci95_lo\":{d:.6},\"ci95_hi\":{d:.6},\"mean_kl\":{d:.6},\"top1\":{d:.4},\"top5\":{d:.4},\"max_end_coverage\":{d:.4}}}",
                        .{ opts.run_id, model_tag, eval_split_name, eval_hash[0..16], opts.seq_len, eval_wins.len, det.total_targets, opts.swa_window, kv, zero_pref, opts.bos_sink_conv1, native_ref.ppl, det.token_nll, det.perplexity, boot.rel_ppl_delta, boot.rel_ppl_ci95_low, boot.rel_ppl_ci95_high, kl_mean, top1, top5, max_cov_end },
                    );
                    defer allocator.free(l);
                    try appendLedgerLine(allocator, io, opts.ledger_out_path, l);
                }
            }
        },
        .g3_g5 => {
            if (opts.use_test_split) {
                return error.ConfirmationLeakageForbidden;
            }
            // 1. Optional per-layer compilability profile on Calibration -> Validation (never Test!)
            const prof_cal = parts.cal_windows[0..@min(parts.cal_windows.len, 4)];
            const prof_val = parts.val_windows[0..@min(parts.val_windows.len, 2)];

            var remove_mask = try allocator.alloc(bool, t_cfg.n_layers);
            defer allocator.free(remove_mask);
            @memset(remove_mask, false);

            if (opts.profile_layers or (opts.prune_count > 0 and opts.prune_layers_csv == null)) {
                const prof = try block_compile.profileLayerCompilability(allocator, &device, &train_kernels, &photon_kernels, &gdn_kernels, &stream, t_cfg, prefix, prof_cal, prof_val, prec);
                defer allocator.free(prof);

                try out.print("\n[P2-G3 Layer Compilability Profile ({s}, {d}L)]:\n", .{ model_tag, t_cfg.n_layers });
                for (prof) |e| {
                    try out.print(
                        "  L{d: >2} ({s: <4}): BI={d:.4} raw_comm={d:.4} compiled_comm={d:.4} ({d:.2}x lower, lam={e:.1})\n",
                        .{ e.layer_idx, if (e.is_gdn) "GDN" else "FULL", e.block_influence, e.raw_del_comm_val, e.compiled_comm_val, e.reduction_ratio, e.compiled_lambda_rel },
                    );
                }
                try out.flush();

                if (opts.prune_count > 0 and opts.prune_layers_csv == null) {
                    // Greedily pick `prune_count` interior layers with LOWEST `compiled_comm_val`
                    // (protecting L0, L1, and last 2 layers; optionally restricting to GDN layers only;
                    // and avoiding consecutive removals initially when possible so each removed layer has an unedited predecessor!)
                    var picked: usize = 0;
                    while (picked < opts.prune_count) {
                        var best_li: ?usize = null;
                        var best_score: f64 = std.math.inf(f64);
                        for (2..t_cfg.n_layers - 2) |li| {
                            if (remove_mask[li]) continue;
                            if (opts.prune_gdn_only and !t_cfg.layerIsGdn(li)) continue;
                            // Prefer non-adjacent removals first so every removed layer compiles into its own dedicated predecessor SwiGLU!
                            const adj = remove_mask[li - 1] or remove_mask[li + 1];
                            const pen: f64 = if (adj) 1.5 else 1.0;
                            const sc = prof[li].compiled_comm_val * pen;
                            if (sc < best_score) {
                                best_score = sc;
                                best_li = li;
                            }
                        }
                        if (best_li) |li| {
                            remove_mask[li] = true;
                            picked += 1;
                        } else break;
                    }
                }
            }

            if (opts.prune_layers_csv) |csv| {
                const explicit = try parseUsizeCsv(allocator, csv);
                defer allocator.free(explicit);
                for (explicit) |li| {
                    if (li >= 1 and li < t_cfg.n_layers) remove_mask[li] = true;
                }
            }

            var n_removed: usize = 0;
            for (remove_mask) |r| if (r) {
                n_removed += 1;
            };
            if (n_removed == 0) {
                try out.print("[P2-G3] Profile complete (0 layers marked for removal).\n", .{});
                try out.flush();
                return;
            }

            // 2. Compile reduced backbone on Calibration -> Validation!
            const comp_cal = parts.cal_windows[0..@min(parts.cal_windows.len, 4)];
            const comp_val = parts.val_windows[0..@min(parts.val_windows.len, 4)];
            var compiled = try block_compile.compileReducedBackbone(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                &gdn_kernels,
                &stream,
                t_cfg,
                prefix,
                comp_cal,
                comp_val,
                remove_mask,
                opts.compile_mode,
                prec,
            );
            defer compiled.deinit();

            var n_applied_edits: usize = 0;
            for (compiled.edits) |ed| if (!ed.kept_prior) {
                n_applied_edits += 1;
            };

            try out.print(
                "\n[P2-G3 Compiled Backbone ({s}, mode={s})] dec1={d}/{d} (removed {d}: {d} GDN + {d} FULL) | applied_edits={d}/{d}\n" ++
                    "  final_val_comm={d:.4} rel_l2={d:.4} cos={d:.5} | standalone_val_ppl={d:.3} vs native={d:.3} (delta={d:.2}%) | wall={d:.0}ms\n",
                .{
                    model_tag, opts.compile_mode.name(),
                    compiled.kept_layers.len, t_cfg.n_layers, compiled.removed_layers.len,
                    compiled.removed_gdn_layers, compiled.removed_full_layers,
                    n_applied_edits, compiled.edits.len,
                    compiled.final_val_comm_err, compiled.final_val_rel_l2, compiled.final_val_cos,
                    compiled.standalone_val_ppl, compiled.native_val_ppl, compiled.standalone_rel_ppl_delta * 100.0,
                    compiled.wall_ms,
                },
            );
            for (compiled.edits) |ed| {
                try out.print(
                    "  edit L{d: >2} ({s: <6}, {s: <4}): val_comm {d:.4} -> {d:.4} lam={e:.1} kept_prior={} ({d:.0}ms)\n",
                    .{ ed.teacher_layer, @tagName(ed.role), if (ed.is_gdn) "GDN" else "FULL", ed.comm_val_before, ed.comm_val_after, ed.chosen_lambda_rel, ed.kept_prior, ed.wall_ms },
                );
            }
            try out.flush();

            {
                const l = try std.fmt.allocPrint(
                    allocator,
                    "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G3\",\"model\":\"{s}\",\"compile_mode\":\"{s}\",\"kept_layers\":{d},\"total_layers\":{d},\"removed_gdn\":{d},\"removed_full\":{d},\"applied_edits\":{d},\"final_val_comm\":{d:.6},\"final_val_rel_l2\":{d:.6},\"final_val_cos\":{d:.6},\"native_val_ppl\":{d:.4},\"standalone_val_ppl\":{d:.4},\"standalone_rel_ppl_delta\":{d:.6},\"wall_ms\":{d:.1}}}",
                    .{ opts.run_id, model_tag, opts.compile_mode.name(), compiled.kept_layers.len, t_cfg.n_layers, compiled.removed_gdn_layers, compiled.removed_full_layers, n_applied_edits, compiled.final_val_comm_err, compiled.final_val_rel_l2, compiled.final_val_cos, compiled.native_val_ppl, compiled.standalone_val_ppl, compiled.standalone_rel_ppl_delta, compiled.wall_ms },
                );
                defer allocator.free(l);
                try appendLedgerLine(allocator, io, opts.ledger_out_path, l);
            }

            if (!opts.build_photon) return;

            // 3. P2-G5: Compile genuine PHOTON with reduced `dec[1] = compiled.kept_layers`, upload compiled `w_down`
            //    overrides directly into GPU `MetalDistillEngine`, evaluate end-to-end PPL/KL/CI, compile RecGen, & export RFRT!
            var native_ref = try runNativeStreamingDetailed(allocator, &device, &train_kernels, &photon_kernels, &gdn_kernels, &stream, t_cfg, prefix, eval_wins, prec);
            defer native_ref.deinit();

            const overrides = conv_init.AsymmetricOverrides{
                .enc1_layers = opts.enc1_layers,
                .enc2_layers = opts.enc2_layers,
                .dec2_layers = opts.dec2_layers,
                .dec1_layers = compiled.kept_layers.len,
                .chunk_sizes = opts.chunk_sizes,
                .prefix_lens = opts.prefix_lens,
                .custom_dec1_layers = compiled.kept_layers,
            };
            var adapters = try wsp.runStreamingWspAdaptersOnly(allocator, io, &device, &train_kernels, &photon_kernels, &gdn_kernels, opts.hf_dir, parts.cal_windows, .{
                .preset = .auto,
                .layer_map_mode = .asymmetric,
                .overrides = overrides,
                .swa_window = opts.swa_window,
                .sparse_recall_k = opts.sparse_recall_k,
                .indexer_dim = opts.indexer_dim,
                .indexer_heads = opts.indexer_heads,
                .lambda_rel = opts.lambda_rel,
                .bos_sink_conv1 = opts.bos_sink_conv1,
                .bos_token_id = t_cfg.bos_token_id,
                .seed = opts.seed,
                .num_threads = 8,
                .precision = prec,
                .max_cal_tokens = opts.cal_tokens,
            }, out);
            defer adapters.deinit();

            {
                const zero_mask = calibrate.TrainableMask{};
                var engine = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_kernels, &photon_kernels, null, adapters.target_cfg, prec, &zero_mask);
                defer engine.deinit();
                try uploadWspToEngine(allocator, io, &engine, &adapters, opts.hf_dir);

                // Apply EVERY compiled `w_down` override directly to `dec[1]` on GPU!
                for (compiled.w_down_overrides, 0..) |w_opt, ki| {
                    if (w_opt) |w_new| {
                        try engine.updateDec1LayerWDown(ki, w_new);
                    }
                }

                const per_win = try allocator.alloc(f64, eval_wins.len);
                defer allocator.free(per_win);
                const cand_h = try allocator.alloc(f32, native_ref.total_targets * t_cfg.d_model);
                defer allocator.free(cand_h);

                const det = try engine.evalWindowsMetalDetailed(eval_wins, .{ .alpha = 0.25, .stop_grad_target = true }, @min(eval_wins.len, 2), false, opts.sparse_recall_k, per_win, cand_h);
                std.debug.assert(det.total_targets == native_ref.total_targets);
                const boot = try phase2_eval.computePairedBootstrapDelta(allocator, native_ref.per_window_nll, per_win, 20261214, 1000);
                const klm = try phase2_eval.computeStreamedKlAndOverlap(allocator, &stream, native_ref.lm_name, native_ref.h_norm, cand_h, native_ref.targets, t_cfg.d_model, t_cfg.vocab_size, 1024);

                try out.print(
                    "[P2-G5 Reduced PHOTON ({s}, dec1={d}/{d}, mode={s}, {s})] ppl={d:.3} vs native={d:.3} (delta={d:.2}%, CI=[{d:.2}%, {d:.2}%]) kl={d:.4} top1={d:.3} top5={d:.3}\n",
                    .{ model_tag, compiled.kept_layers.len, t_cfg.n_layers, opts.compile_mode.name(), eval_split_name, det.perplexity, native_ref.ppl, boot.rel_ppl_delta * 100.0, boot.rel_ppl_ci95_low * 100.0, boot.rel_ppl_ci95_high * 100.0, klm.mean_kl, klm.top1_overlap, klm.top5_overlap },
                );
                try out.flush();

                // Compile RecGen strictly on Calibration + Validation (NEVER Test!)
                // Compute baseline PPL on `parts.val_windows` at the exact same recall setting!
                var post_rec_ppl = det.perplexity;
                var rec_applied = false;
                if (opts.compile_recgen) {
                    const val_base = try engine.evalWindowsMetalDetailed(parts.val_windows, .{ .alpha = 0.25, .stop_grad_target = true }, @min(parts.val_windows.len, 2), false, opts.sparse_recall_k, null, null);
                    const rg = try compileRecGenOnDisjointVal(allocator, &engine, &adapters, parts.cal_windows, parts.val_windows, opts.seq_len, val_base.perplexity);
                    post_rec_ppl = rg.post_val_ppl;
                    rec_applied = rg.applied;
                    try out.print(
                        "[P2-G5 RecGen Closed-Loop Compile] E_rec={e:.3} -> offline={e:.3} closed_loop={e:.3} lam={e:.1} applied={} post_val_ppl={d:.3}\n",
                        .{ rg.e_rec_before, rg.e_rec_after_offline, rg.e_rec_after_closed_loop, rg.best_lam, rg.applied, rg.post_val_ppl },
                    );
                    try out.flush();
                }

                {
                    const l = try std.fmt.allocPrint(
                        allocator,
                        "{{\"schema_version\":2,\"run_id\":\"{s}\",\"gate\":\"P2-G5\",\"model\":\"{s}\",\"compile_mode\":\"{s}\",\"split\":\"{s}\",\"split_hash\":\"{s}\",\"dec1\":{d},\"total_layers\":{d},\"enc1\":{d},\"enc2\":{d},\"dec2\":{d},\"recall_k\":{d},\"native_ppl\":{d:.4},\"photon_nll\":{d:.6},\"photon_ppl\":{d:.4},\"rel_ppl_delta\":{d:.6},\"ci95_lo\":{d:.6},\"ci95_hi\":{d:.6},\"mean_kl\":{d:.6},\"top1\":{d:.4},\"top5\":{d:.4},\"recgen_applied\":{},\"post_recgen_ppl\":{d:.4}}}",
                        .{ opts.run_id, model_tag, opts.compile_mode.name(), eval_split_name, eval_hash[0..16], compiled.kept_layers.len, t_cfg.n_layers, adapters.target_cfg.encLayersAt(0), adapters.target_cfg.encLayersAt(1), adapters.target_cfg.decLayersAt(1), opts.sparse_recall_k, native_ref.ppl, det.token_nll, det.perplexity, boot.rel_ppl_delta, boot.rel_ppl_ci95_low, boot.rel_ppl_ci95_high, klm.mean_kl, klm.top1_overlap, klm.top5_overlap, rec_applied, post_rec_ppl },
                    );
                    defer allocator.free(l);
                    try appendLedgerLine(allocator, io, opts.ledger_out_path, l);
                }

                if (opts.export_rfrt_path) |rfrt_path| {
                    if (std.fs.path.dirname(rfrt_path)) |dname| try Io.Dir.cwd().createDirPath(io, dname);
                    const t_exp = nowNs();
                    // Export checkpoint capacity from the source model's validated `max_position_embeddings`
                    // (e.g. 262144 for Qwen3.8-27B / Qwen3.5-0.8B), decoupled from eval `opts.max_context`.
                    const export_max_seq_len: u32 = @intCast(t_cfg.max_position_embeddings);
                    const exp = try engine.exportHint8PcStreaming(allocator, io, rfrt_path, opts.seed, export_max_seq_len, core.quant.HINT8_DEFAULT_SEED);
                    var hex: [64]u8 = undefined;
                    const digits = "0123456789abcdef";
                    for (exp.sha256, 0..) |b, bi| {
                        hex[bi * 2] = digits[b >> 4];
                        hex[bi * 2 + 1] = digits[b & 0x0f];
                    }
                    try out.print(
                        "[P2-G7 RFRT Export] {s} ({d:.2} GiB, {d} params, max_seq_len={d}, sha256={s}, {d:.0}ms)\n",
                        .{ rfrt_path, @as(f64, @floatFromInt(exp.byte_size)) / (1024.0 * 1024.0 * 1024.0), exp.total_params, export_max_seq_len, hex[0..16], elapsedMs(t_exp) },
                    );
                    try out.flush();
                }
            }
        },
    }

    try out.print("=== Phase II Pipeline Complete in {d:.1} ms ===\n", .{elapsedMs(t_all)});
    try out.flush();
}
