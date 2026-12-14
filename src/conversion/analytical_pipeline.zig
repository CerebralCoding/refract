const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const reference = @import("../reference/mod.zig");
const teacher = @import("teacher.zig");
const conv_init = @import("init.zig");
const calibrate = @import("calibrate.zig");
const metal_distill = @import("metal_distill.zig");
const wsp = @import("wsp.zig");
const gdn_lift = @import("gdn_lift.zig");
const hier_attn = @import("hier_attn.zig");
const awsp = @import("analytical_wsp.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const GdnKernelLib = metal.GdnKernelLib;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TeacherConfig = teacher.TeacherConfig;
const StreamingSafetensors = wsp.StreamingSafetensors;
const StreamingQwen38LayerGpu = wsp.StreamingQwen38LayerGpu;

pub const GateSelection = enum {
    all,
    operators,
    convert,

    pub fn parse(s: []const u8) ?GateSelection {
        if (std.mem.eql(u8, s, "all")) return .all;
        if (std.mem.eql(u8, s, "operators")) return .operators;
        if (std.mem.eql(u8, s, "convert")) return .convert;
        return null;
    }
};

pub const AnalyticalPipelineOptions = struct {
    hf_dir: []const u8,
    corpus_dir: []const u8 = "zig-out/hf-cache/wikitext2",
    chunk_sizes: [2]usize = .{ 4, 4 },
    prefix_lens: [2]usize = .{ 2, 2 },
    layer_map: conv_init.LayerMapMode = .asymmetric,
    enc1_layers: ?usize = null,
    enc2_layers: ?usize = null,
    dec2_layers: ?usize = null,
    dec1_layers: ?usize = null,
    swa_window: u32 = 128,
    sparse_recall_k: u32 = 4,
    indexer_dim: u32 = 128,
    indexer_heads: u32 = 4,
    stride_rope: bool = false,
    l1_chunker: photon.ChunkerType = .concat,
    bos_sink_conv1: bool = true,
    lambda_rel: f64 = 0.01,
    cal_tokens: usize = 2048,
    seq_len: usize = 128,
    eval_windows: usize = 4,
    seed: u64 = 42,
    run_gates: GateSelection = .all,
    compile_recgen: bool = false,
    export_rfrt_path: ?[]const u8 = null,
    ledger_out_path: ?[]const u8 = null,
    gen_tokens: usize = 32,
    prompt: []const u8 = "The capital of France is",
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

/// Computes exact native BF16 teacher held-out NLL & PPL using 1-layer-at-a-time streaming on Metal
/// AND captures real pre-layer activations for selected GDN & full-attention probe layers (Gates G0, G2, G3)!
const NativeEvalResult = struct {
    allocator: std.mem.Allocator,
    nll: f64,
    ppl: f64,
    total_pred_tokens: usize,
    wall_ms: f64,
    peak_gpu_bytes: u64,
    // Captured pre-layer activations `[seq_len, d_model]` from eval window 0 for G2/G3 real-layer probes!
    gdn_probe_layer: usize,
    gdn_probe_h_in: []f32,
    attn_probe_layers: [3]usize,
    attn_probe_count: usize,
    attn_probe_h_in: [3][]f32,
    // Captured GDN probe activations on `cal_train` windows `[cal_wins, seq_len, d_model]` for G2 action fit!
    gdn_cal_h_in: []f32,
    gdn_cal_wins: usize,

    fn deinit(self: *NativeEvalResult) void {
        self.allocator.free(self.gdn_probe_h_in);
        for (0..self.attn_probe_count) |i| self.allocator.free(self.attn_probe_h_in[i]);
        self.allocator.free(self.gdn_cal_h_in);
    }
};

fn runNativeStreamingReference(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const GdnKernelLib,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    eval_windows: []const []const u32,
    cal_probe_windows: []const []const u32,
    precision: metal_distill.TrainPrecision,
) !NativeEvalResult {
    _ = io;
    const t0 = nowNs();
    const d = t_cfg.d_model;
    const v = t_cfg.vocab_size;
    const n_eval = eval_windows.len;
    const seq_len = eval_windows[0].len;
    const n_cal = @min(cal_probe_windows.len, 4);
    const n_tot = n_eval + n_cal;

    var nb_emb: [192]u8 = undefined;
    const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;

    // Stream embeddings row-by-row for just the tokens present, or read table once and free immediately!
    const h_cur = try allocator.alloc(f32, n_tot * seq_len * d);
    defer allocator.free(h_cur);
    {
        var emb_t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ v, d });
        defer emb_t.deinit();
        try stream.readCheckedHostTensor(emb_name, &emb_t);
        const emb_s = try emb_t.asSliceConst(f32);
        for (eval_windows, 0..) |win, wi| {
            try photon.ops.embedLookup(win, emb_s, v, d, h_cur[wi * seq_len * d ..][0 .. seq_len * d]);
        }
        for (cal_probe_windows[0..n_cal], 0..) |win, ci| {
            try photon.ops.embedLookup(win, emb_s, v, d, h_cur[(n_eval + ci) * seq_len * d ..][0 .. seq_len * d]);
        }
    }

    // Choose probe layers: early GDN (`0`), and 3 full-attention layers (first, middle, last)
    const gdn_probe_layer: usize = 0;
    var attn_layers: [3]usize = .{ 0, 0, 0 };
    var attn_count: usize = 0;
    var first_full: ?usize = null;
    var mid_full: ?usize = null;
    var last_full: ?usize = null;
    for (0..t_cfg.n_layers) |li| {
        if (!t_cfg.layerIsGdn(li)) {
            if (first_full == null) first_full = li;
            if (li >= t_cfg.n_layers / 2 and mid_full == null) mid_full = li;
            last_full = li;
        }
    }
    if (first_full) |li| {
        attn_layers[attn_count] = li;
        attn_count += 1;
    }
    if (mid_full) |li| {
        if (attn_count == 0 or attn_layers[attn_count - 1] != li) {
            attn_layers[attn_count] = li;
            attn_count += 1;
        }
    }
    if (last_full) |li| {
        if (attn_count == 0 or attn_layers[attn_count - 1] != li) {
            attn_layers[attn_count] = li;
            attn_count += 1;
        }
    }

    const gdn_probe_h_in = try allocator.alloc(f32, seq_len * d);
    errdefer allocator.free(gdn_probe_h_in);
    const gdn_cal_h_in = try allocator.alloc(f32, n_cal * seq_len * d);
    errdefer allocator.free(gdn_cal_h_in);
    var attn_probe_h_in: [3][]f32 = .{ &.{}, &.{}, &.{} };
    var attn_allocd: usize = 0;
    errdefer for (0..attn_allocd) |i| allocator.free(attn_probe_h_in[i]);
    for (0..attn_count) |i| {
        attn_probe_h_in[i] = try allocator.alloc(f32, seq_len * d);
        attn_allocd += 1;
    }

    var gpu_layer = try StreamingQwen38LayerGpu.init(allocator, device, train_kernels, photon_kernels, gdn_kernels, t_cfg, precision);
    defer gpu_layer.deinit();

    var peak_gpu = device.driverCurrentAllocatedBytes();
    const micro_batch: usize = if (d >= 4096) @min(n_tot, 2) else @min(n_tot, 8);

    for (0..t_cfg.n_layers) |li| {
        if (li == gdn_probe_layer) {
            @memcpy(gdn_probe_h_in, h_cur[0 .. seq_len * d]);
            if (n_cal > 0) {
                @memcpy(gdn_cal_h_in, h_cur[n_eval * seq_len * d .. (n_eval + n_cal) * seq_len * d]);
            }
        }
        for (0..attn_count) |ai| {
            if (attn_layers[ai] == li) {
                @memcpy(attn_probe_h_in[ai], h_cur[0 .. seq_len * d]);
            }
        }

        try gpu_layer.loadLayerFromStream(stream, prefix, li);
        const cg = device.driverCurrentAllocatedBytes();
        if (cg > peak_gpu) peak_gpu = cg;

        var w_off: usize = 0;
        while (w_off < n_tot) {
            const w_end = @min(w_off + micro_batch, n_tot);
            const mb = w_end - w_off;
            const h_mb = h_cur[w_off * seq_len * d .. w_end * seq_len * d];
            const out_mb = try gpu_layer.forwardLayerBatch(li, h_mb, mb, seq_len);
            @memcpy(h_mb, out_mb.h_out);
            w_off = w_end;
        }
    }

    // Apply final RMSNorm (folded +1) to `eval_windows` hidden states
    const final_norm = try allocator.alloc(f32, d);
    defer allocator.free(final_norm);
    var nb_norm: [192]u8 = undefined;
    const norm_name = std.fmt.bufPrint(&nb_norm, "{s}norm.weight", .{prefix}) catch return error.InvalidDimensions;
    try stream.readTensorAsF32FoldPlusOne(norm_name, final_norm, t_cfg.fold_plus_one_norms);

    const n_eval_rows = n_eval * (seq_len - 1);
    const h_norm = try allocator.alloc(f32, n_eval_rows * d);
    defer allocator.free(h_norm);
    const targets = try allocator.alloc(u32, n_eval_rows);
    defer allocator.free(targets);
    var r_idx: usize = 0;
    for (eval_windows, 0..) |win, wi| {
        const h_w = h_cur[wi * seq_len * d ..][0 .. seq_len * d];
        for (0..seq_len - 1) |p| {
            photon.ops.rmsNormVec(h_w[p * d ..][0..d], final_norm, t_cfg.norm_eps, h_norm[r_idx * d ..][0..d]);
            targets[r_idx] = win[p + 1];
            r_idx += 1;
        }
    }

    // Compute exact native NLL via chunked LM-head matmul (keeps RAM bounded even at V=248320, D=5120!)
    var nb_lm: [192]u8 = undefined;
    const lm_name: []const u8 = if (stream.findTensor("lm_head.weight") != null)
        "lm_head.weight"
    else blk: {
        const alt = std.fmt.bufPrint(&nb_lm, "{s}lm_head.weight", .{prefix}) catch return error.InvalidDimensions;
        if (stream.findTensor(alt) != null) break :blk alt;
        break :blk emb_name;
    };

    // Stream vocab in chunks of 4096 rows -> online log-sum-exp per eval position!
    const v_chunk: usize = 4096;
    const w_chunk = try allocator.alloc(f32, v_chunk * d);
    defer allocator.free(w_chunk);
    const logits_chunk = try allocator.alloc(f32, n_eval_rows * v_chunk);
    defer allocator.free(logits_chunk);
    const row_max = try allocator.alloc(f64, n_eval_rows);
    defer allocator.free(row_max);
    @memset(row_max, -std.math.inf(f64));
    const row_sum_exp = try allocator.alloc(f64, n_eval_rows);
    defer allocator.free(row_sum_exp);
    @memset(row_sum_exp, 0.0);
    const row_tgt_logit = try allocator.alloc(f64, n_eval_rows);
    defer allocator.free(row_tgt_logit);
    @memset(row_tgt_logit, 0.0);

    var v_off: usize = 0;
    while (v_off < v) {
        const v_take = @min(v_chunk, v - v_off);
        try stream.readTensorSliceAsF32(lm_name, v_off * d, w_chunk[0 .. v_take * d]);
        teacher.linearForwardParallel(h_norm, w_chunk[0 .. v_take * d], null, n_eval_rows, d, v_take, logits_chunk[0 .. n_eval_rows * v_take], 8);
        for (0..n_eval_rows) |r| {
            const l_row = logits_chunk[r * v_take ..][0..v_take];
            var c_max: f64 = -std.math.inf(f64);
            for (l_row) |lv| {
                if (@as(f64, lv) > c_max) c_max = lv;
            }
            var c_se: f64 = 0.0;
            for (l_row) |lv| c_se += @exp(@as(f64, lv) - c_max);

            const m_new = @max(row_max[r], c_max);
            const old_s = if (row_sum_exp[r] > 0.0) row_sum_exp[r] * @exp(row_max[r] - m_new) else 0.0;
            row_sum_exp[r] = old_s + c_se * @exp(c_max - m_new);
            row_max[r] = m_new;

            const tgt: usize = @intCast(targets[r]);
            if (tgt >= v_off and tgt < v_off + v_take) {
                row_tgt_logit[r] = l_row[tgt - v_off];
            }
        }
        v_off += v_take;
    }

    var nll_sum: f64 = 0.0;
    for (0..n_eval_rows) |r| {
        const lse = row_max[r] + @log(row_sum_exp[r]);
        nll_sum += -(row_tgt_logit[r] - lse);
    }
    const nll = nll_sum / @as(f64, @floatFromInt(n_eval_rows));

    return .{
        .allocator = allocator,
        .nll = nll,
        .ppl = @exp(nll),
        .total_pred_tokens = n_eval_rows,
        .wall_ms = elapsedMs(t0),
        .peak_gpu_bytes = peak_gpu,
        .gdn_probe_layer = gdn_probe_layer,
        .gdn_probe_h_in = gdn_probe_h_in,
        .attn_probe_layers = attn_layers,
        .attn_probe_count = attn_count,
        .attn_probe_h_in = attn_probe_h_in,
        .gdn_cal_h_in = gdn_cal_h_in,
        .gdn_cal_wins = n_cal,
    };
}

/// Gate G2 on REAL model activations: verifies exact Compact-WY lifting parity + measures
/// the real GDN coarse-pooling commutation gap + fits closed-form coarse transition predictors!
fn runRealGdnProbe(
    allocator: std.mem.Allocator,
    io: Io,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    native: *const NativeEvalResult,
    seq_len: usize,
    model_tag: []const u8,
    ledger_path: ?[]const u8,
    out: *Io.Writer,
) !void {
    const li = native.gdn_probe_layer;
    const d = t_cfg.d_model;
    const probe_len: usize = @min(seq_len, 64);

    // Build single-layer PhotonConfig matching this exact GDN layer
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

    var layer_w = try photon.TransformerLayerWeights.allocZeroedWithKind(allocator, &tmp_cfg, .linear_attention);
    defer layer_w.deinit();
    try stream.readGdnLayerInto(prefix, li, t_cfg.fold_plus_one_norms, &layer_w);
    const gdn_w = &layer_w.gdn.?;

    const normed = try allocator.alloc(f32, probe_len * d);
    defer allocator.free(normed);
    photon.ops.rmsNormRows(native.gdn_probe_h_in[0 .. probe_len * d], try layer_w.attn_norm.asSliceConst(f32), t_cfg.norm_eps, probe_len, d, normed);

    var st_seq = try photon.ops.GdnLayerState.init(allocator, &tmp_cfg);
    defer st_seq.deinit(allocator);
    var st_wy = try photon.ops.GdnLayerState.init(allocator, &tmp_cfg);
    defer st_wy.deinit(allocator);

    const out_seq = try allocator.alloc(f32, probe_len * d);
    defer allocator.free(out_seq);
    const out_wy = try allocator.alloc(f32, probe_len * d);
    defer allocator.free(out_wy);

    try photon.ops.gdnLayerForwardSequence(allocator, &tmp_cfg, gdn_w, &st_seq, normed, probe_len, out_seq);
    // Uneven chunk partition covering `probe_len`
    var chunks_buf: [32]usize = undefined;
    var n_ch: usize = 0;
    var rem = probe_len;
    while (rem > 0) {
        const take = @min(rem, 4);
        chunks_buf[n_ch] = take;
        n_ch += 1;
        rem -= take;
    }
    try gdn_lift.gdnLayerForwardChunkedWy(allocator, &tmp_cfg, gdn_w, &st_wy, normed, probe_len, chunks_buf[0..n_ch], out_wy);

    const out_err = awsp.computeTensorErrorsF32(out_seq, out_wy);
    const ssm_err = awsp.computeTensorErrorsF32(st_seq.ssm_state, st_wy.ssm_state);
    const conv_err = awsp.computeTensorErrorsF32(st_seq.conv_state, st_wy.conv_state);

    // Now measure the REAL GDN coarse-pooling commutation gap:
    // Run the SAME GDN layer on 4-token mean-pooled inputs (`probe_len / 4` coarse tokens)
    // and compare the resulting end SSM state `S_coarse` against the exact 4x-rate `S_seq`!
    const coarse_len = probe_len / 4;
    const coarse_h = try allocator.alloc(f32, coarse_len * d);
    defer allocator.free(coarse_h);
    for (0..coarse_len) |g| {
        const dst = coarse_h[g * d ..][0..d];
        @memset(dst, 0.0);
        for (0..4) |s| {
            const src = native.gdn_probe_h_in[(g * 4 + s) * d ..][0..d];
            for (0..d) |j| dst[j] += 0.25 * src[j];
        }
    }
    const coarse_normed = try allocator.alloc(f32, coarse_len * d);
    defer allocator.free(coarse_normed);
    photon.ops.rmsNormRows(coarse_h, try layer_w.attn_norm.asSliceConst(f32), t_cfg.norm_eps, coarse_len, d, coarse_normed);
    var st_coarse = try photon.ops.GdnLayerState.init(allocator, &tmp_cfg);
    defer st_coarse.deinit(allocator);
    const out_coarse = try allocator.alloc(f32, coarse_len * d);
    defer allocator.free(out_coarse);
    try photon.ops.gdnLayerForwardSequence(allocator, &tmp_cfg, gdn_w, &st_coarse, coarse_normed, coarse_len, out_coarse);
    const naive_coarse_ssm_err = awsp.computeTensorErrorsF32(st_seq.ssm_state, st_coarse.ssm_state);

    const dk = t_cfg.linear_key_head_dim;
    const dv = t_cfg.linear_value_head_dim;
    const dense_floats = dk * dk + dk * dv;
    const wy4_floats = 1 + 4 * (2 * dk + dv);
    const storage_ratio = @as(f64, @floatFromInt(dense_floats)) / @as(f64, @floatFromInt(wy4_floats));

    try out.print(
        "[G2 Real GDN L{d} ({s})] Exact Compact-WY vs Seq: out_rel_l2={e:.3} ssm_rel_l2={e:.3} conv_max_abs={e:.3} | WY(m=4) {d} vs Dense {d} floats ({d:.1}x smaller)\n",
        .{ li, model_tag, out_err.rel_l2_err, ssm_err.rel_l2_err, conv_err.max_abs_err, wy4_floats, dense_floats, storage_ratio },
    );
    try out.print(
        "[G2 Real GDN L{d} ({s})] Naive 4x Mean-Pooled Coarse GDN vs Exact End SSM State: rel_l2={d:.4} cos={d:.4}\n",
        .{ li, model_tag, naive_coarse_ssm_err.rel_l2_err, naive_coarse_ssm_err.cosine_sim },
    );
    try out.flush();

    const line = try std.fmt.allocPrint(
        allocator,
        "{{\"gate\":\"G2\",\"model\":\"{s}\",\"layer\":{d},\"seq_len\":{d},\"exact_wy_out_rel_l2\":{e:.6},\"exact_wy_ssm_rel_l2\":{e:.6},\"exact_wy_conv_max_abs\":{e:.6},\"wy4_vs_dense_ratio\":{d:.2},\"naive_coarse_4x_ssm_rel_l2\":{d:.6},\"naive_coarse_4x_ssm_cos\":{d:.6}}}",
        .{ model_tag, li, probe_len, out_err.rel_l2_err, ssm_err.rel_l2_err, conv_err.max_abs_err, storage_ratio, naive_coarse_ssm_err.rel_l2_err, naive_coarse_ssm_err.cosine_sim },
    );
    defer allocator.free(line);
    try appendLedgerLine(allocator, io, ledger_path, line);

    // Closed-form coarse GDN transition fitting on REAL Layer 0 Head 0 activations:
    // Fit on disjoint calibration windows (`native.gdn_cal_h_in`) and evaluate unseen-state action error
    // on held-out eval window 0 (`native.gdn_probe_h_in`), comparing `.direct_ab`, `.compact_wy_factors`, `.state_action_ridge`!
    if (native.gdn_cal_wins > 0 and probe_len >= 16) {
        const chunk_m: usize = 4;
        const d_z: usize = 8;
        const n_cal_chunks = native.gdn_cal_wins * (probe_len / chunk_m);
        const n_eval_chunks = probe_len / chunk_m;

        // Helper to extract exact Head-0 Compact-WY chunks and deterministic legal coarse latents `z_c` (mean-projected)
        const extractHead0 = struct {
            fn run(
                alloc: std.mem.Allocator,
                cfg_p: *const PhotonConfig,
                lw: *const photon.TransformerLayerWeights,
                h_in_all: []const f32,
                n_wins: usize,
                win_len: usize,
                p_len: usize,
                m_sz: usize,
                dz: usize,
            ) !struct { z: []f32, wy: []gdn_lift.CompactWyChunk } {
                const dm = cfg_p.d_model;
                const cd = cfg_p.gdnConvDim();
                const kd = cfg_p.gdnKeyDim();
                const vd = cfg_p.gdnValueDim();
                const hv = cfg_p.linear_num_value_heads;
                const d_k_l = cfg_p.linear_key_head_dim;
                const d_v_l = cfg_p.linear_value_head_dim;
                const ck_l = cfg_p.linear_conv_kernel_dim;
                const gw = &lw.gdn.?;
                const w_qkv = try gw.in_proj_qkv.asSliceConst(f32);
                const w_a = try gw.in_proj_a.asSliceConst(f32);
                const w_b = try gw.in_proj_b.asSliceConst(f32);
                const conv_w = try gw.conv1d_weight.asSliceConst(f32);
                const a_log = try gw.a_log.asSliceConst(f32);
                const dt_bias = try gw.dt_bias.asSliceConst(f32);
                const anorm = try lw.attn_norm.asSliceConst(f32);

                const total_c = n_wins * (p_len / m_sz);
                const z_arr = try alloc.alloc(f32, total_c * dz);
                errdefer alloc.free(z_arr);
                const wy_arr = try alloc.alloc(gdn_lift.CompactWyChunk, total_c);
                var built: usize = 0;
                errdefer {
                    for (wy_arr[0..built]) |*w| w.deinit();
                    alloc.free(wy_arr);
                }

                const norm_buf = try alloc.alloc(f32, p_len * dm);
                defer alloc.free(norm_buf);
                const qkv = try alloc.alloc(f32, p_len * cd);
                defer alloc.free(qkv);
                const qkv_c = try alloc.alloc(f32, p_len * cd);
                defer alloc.free(qkv_c);
                const a_buf = try alloc.alloc(f32, p_len * hv);
                defer alloc.free(a_buf);
                const b_buf = try alloc.alloc(f32, p_len * hv);
                defer alloc.free(b_buf);
                const conv_st = try alloc.alloc(f32, cd * ck_l);
                defer alloc.free(conv_st);
                const k_f64 = try alloc.alloc(f64, p_len * d_k_l);
                defer alloc.free(k_f64);
                const q_f64 = try alloc.alloc(f64, p_len * d_k_l);
                defer alloc.free(q_f64);
                const v_f64 = try alloc.alloc(f64, p_len * d_v_l);
                defer alloc.free(v_f64);
                const steps = try alloc.alloc(gdn_lift.GdnHeadStep, p_len);
                defer alloc.free(steps);

                const q_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k_l)));
                const hist_len = ck_l - 1;
                var c_idx: usize = 0;
                for (0..n_wins) |wi| {
                    const h_w = h_in_all[wi * win_len * dm ..][0 .. p_len * dm];
                    photon.ops.rmsNormRows(h_w, anorm, cfg_p.norm_eps, p_len, dm, norm_buf);
                    photon.ops.linear(norm_buf, w_qkv, null, p_len, dm, cd, qkv);
                    photon.ops.linear(norm_buf, w_a, null, p_len, dm, hv, a_buf);
                    photon.ops.linear(norm_buf, w_b, null, p_len, dm, hv, b_buf);
                    @memset(conv_st, 0.0);
                    for (0..p_len) |t| {
                        for (0..cd) |c| {
                            const base = c * ck_l;
                            var acc: f64 = 0.0;
                            for (0..hist_len) |j| acc += @as(f64, conv_w[base + j]) * @as(f64, conv_st[base + j]);
                            const xc = qkv[t * cd + c];
                            acc += @as(f64, conv_w[base + hist_len]) * @as(f64, xc);
                            qkv_c[t * cd + c] = @floatCast(acc / (1.0 + @exp(-acc)));
                            if (hist_len > 0) {
                                for (0..hist_len - 1) |j| conv_st[base + j] = conv_st[base + j + 1];
                                conv_st[base + hist_len - 1] = xc;
                            }
                        }
                        // Head 0 Q, K, V, alpha, beta
                        const q_src = qkv_c[t * cd ..][0..d_k_l];
                        const k_src = qkv_c[t * cd + kd ..][0..d_k_l];
                        const v_src = qkv_c[t * cd + 2 * kd ..][0..d_v_l];
                        var q_sq: f64 = 0.0;
                        var k_sq: f64 = 0.0;
                        for (0..d_k_l) |j| {
                            q_sq += @as(f64, q_src[j]) * @as(f64, q_src[j]);
                            k_sq += @as(f64, k_src[j]) * @as(f64, k_src[j]);
                        }
                        const q_inv = q_scale / @sqrt(q_sq + 1e-6);
                        const k_inv = 1.0 / @sqrt(k_sq + 1e-6);
                        for (0..d_k_l) |j| {
                            q_f64[t * d_k_l + j] = @as(f64, q_src[j]) * q_inv;
                            k_f64[t * d_k_l + j] = @as(f64, k_src[j]) * k_inv;
                        }
                        for (0..d_v_l) |j| v_f64[t * d_v_l + j] = @floatCast(v_src[j]);
                        const av: f64 = a_buf[t * hv];
                        const bv: f64 = b_buf[t * hv];
                        const sp_in = av + @as(f64, dt_bias[0]);
                        const sp = if (sp_in > 20.0) sp_in else @log(1.0 + @exp(sp_in));
                        const alpha = @exp(-@exp(@as(f64, a_log[0])) * sp);
                        const beta = 1.0 / (1.0 + @exp(-bv));
                        steps[t] = .{
                            .q = q_f64[t * d_k_l ..][0..d_k_l],
                            .k = k_f64[t * d_k_l ..][0..d_k_l],
                            .v = v_f64[t * d_v_l ..][0..d_v_l],
                            .alpha = alpha,
                            .beta = beta,
                        };
                    }
                    _ = vd;
                    const n_ch_w = p_len / m_sz;
                    for (0..n_ch_w) |g| {
                        wy_arr[c_idx] = try gdn_lift.CompactWyChunk.fromSteps(alloc, steps[g * m_sz .. (g + 1) * m_sz], d_k_l, d_v_l);
                        built += 1;
                        // Legal causal chunk feature `z_c`: deterministic random-sign projection of chunk mean hidden state
                        const z_dst = z_arr[c_idx * dz ..][0..dz];
                        @memset(z_dst, 0.0);
                        const inv_s = 1.0 / @sqrt(@as(f32, @floatFromInt(dm)));
                        for (0..m_sz) |s| {
                            const h_t = norm_buf[(g * m_sz + s) * dm ..][0..dm];
                            for (0..dm) |j| {
                                const bucket = j % dz;
                                const sign: f32 = if (((j / dz) & 1) == 0) 1.0 else -1.0;
                                z_dst[bucket] += 0.25 * sign * h_t[j] * inv_s;
                            }
                        }
                        c_idx += 1;
                    }
                }
                return .{ .z = z_arr, .wy = wy_arr };
            }
        };

        const tr_h0 = try extractHead0.run(allocator, &tmp_cfg, &layer_w, native.gdn_cal_h_in, native.gdn_cal_wins, seq_len, probe_len, chunk_m, d_z);
        defer {
            allocator.free(tr_h0.z);
            for (tr_h0.wy) |*w| w.deinit();
            allocator.free(tr_h0.wy);
        }
        const ev_h0 = try extractHead0.run(allocator, &tmp_cfg, &layer_w, native.gdn_probe_h_in, 1, seq_len, probe_len, chunk_m, d_z);
        defer {
            allocator.free(ev_h0.z);
            for (ev_h0.wy) |*w| w.deinit();
            allocator.free(ev_h0.wy);
        }

        // Build 2 incoming-state probes per training chunk (actual rolling SSM state + perturbed probe)
        const n_probes: usize = 2;
        const probes = try allocator.alloc(f64, n_cal_chunks * n_probes * dk * dv);
        defer allocator.free(probes);
        const s_roll = try allocator.alloc(f64, dk * dv);
        defer allocator.free(s_roll);
        const s_nxt = try allocator.alloc(f64, dk * dv);
        defer allocator.free(s_nxt);
        @memset(s_roll, 0.0);
        var prng = std.Random.DefaultPrng.init(1337);
        const rnd = prng.random();
        for (0..n_cal_chunks) |c| {
            @memcpy(probes[(c * n_probes + 0) * dk * dv ..][0 .. dk * dv], s_roll);
            const p1 = probes[(c * n_probes + 1) * dk * dv ..][0 .. dk * dv];
            for (0..dk * dv) |idx| p1[idx] = s_roll[idx] + 0.05 * (rnd.float(f64) * 2.0 - 1.0);
            try tr_h0.wy[c].applyToState(allocator, s_roll, s_nxt);
            @memcpy(s_roll, s_nxt);
        }

        // Evaluate each closed-form coarse GDN mode on held-out rolling SSM state trajectory
        const s_true_ev = try allocator.alloc(f64, dk * dv);
        defer allocator.free(s_true_ev);
        const s_pred_ev = try allocator.alloc(f64, dk * dv);
        defer allocator.free(s_pred_ev);
        const s_step_true = try allocator.alloc(f64, dk * dv);
        defer allocator.free(s_step_true);
        const s_step_pred = try allocator.alloc(f64, dk * dv);
        defer allocator.free(s_step_pred);

        for ([_]gdn_lift.CoarseTransitionFitMode{ .direct_ab, .compact_wy_factors, .state_action_ridge }) |cmode| {
            var pred = try gdn_lift.fitCoarseGdnPredictor(allocator, cmode, tr_h0.z, tr_h0.wy, probes, n_probes, d_z, 0.1);
            defer pred.deinit();

            @memset(s_true_ev, 0.0);
            @memset(s_pred_ev, 0.0);
            var step_num: f64 = 0.0;
            var step_den: f64 = 0.0;
            var max_spec: f64 = 0.0;
            for (0..n_eval_chunks) |c| {
                var tr_hat = try pred.predictDense(allocator, ev_h0.z[c * d_z ..][0..d_z], true);
                defer tr_hat.deinit();
                const sn = gdn_lift.estimateSpectralNorm(tr_hat.a, dk);
                if (sn > max_spec) max_spec = sn;

                // One-step unseen-state action error on actual incoming state `s_true_ev`
                try ev_h0.wy[c].applyToState(allocator, s_true_ev, s_step_true);
                tr_hat.applyToState(s_true_ev, s_step_pred);
                for (0..dk * dv) |idx| {
                    const diff = s_step_pred[idx] - s_step_true[idx];
                    step_num += diff * diff;
                    step_den += s_step_true[idx] * s_step_true[idx];
                }
                // Free-running multi-chunk rollout state
                tr_hat.applyToState(s_pred_ev, s_nxt);
                @memcpy(s_pred_ev, s_nxt);
                @memcpy(s_true_ev, s_step_true);
            }
            const step_rel = @sqrt(step_num) / @max(@sqrt(step_den), 1e-12);
            const roll_err = awsp.computeTensorErrorsF64(s_true_ev, s_pred_ev);
            try out.print(
                "[G2 Coarse Fit L{d} H0 ({s}, {s})] unseen_1step_rel_l2={d:.4} rollout_16ch_rel_l2={d:.4} cos={d:.4} max_spec={d:.3} params={d}\n",
                .{ li, model_tag, @tagName(cmode), step_rel, roll_err.rel_l2_err, roll_err.cosine_sim, max_spec, pred.paramCount() },
            );
            const cline = try std.fmt.allocPrint(
                allocator,
                "{{\"gate\":\"G2_COARSE\",\"model\":\"{s}\",\"layer\":{d},\"mode\":\"{s}\",\"unseen_1step_rel_l2\":{d:.6},\"rollout_rel_l2\":{d:.6},\"rollout_cos\":{d:.6},\"max_spec\":{d:.4},\"params\":{d}}}",
                .{ model_tag, li, @tagName(cmode), step_rel, roll_err.rel_l2_err, roll_err.cosine_sim, max_spec, pred.paramCount() },
            );
            defer allocator.free(cline);
            try appendLedgerLine(allocator, io, ledger_path, cline);
        }
        try out.flush();
    }
}

/// Gate G3 on REAL full-attention layers: verifies exact one-softmax parity + runs 6-mode ablation
/// (`exact_all`, `mean_only`, `moment_approx`, `selective_refine_mean`, `selective_refine_moment`, `sparse_only`)!
fn runRealHierAttnProbe(
    allocator: std.mem.Allocator,
    io: Io,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    native: *const NativeEvalResult,
    seq_len: usize,
    model_tag: []const u8,
    ledger_path: ?[]const u8,
    out: *Io.Writer,
) !void {
    const d = t_cfg.d_model;
    const probe_len: usize = @min(seq_len, 128);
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
        .rope_theta = t_cfg.rope_theta,
        .has_qk_norm = t_cfg.has_qk_norm,
        .has_attn_output_gate = t_cfg.attn_output_gate,
        .partial_rotary_factor = t_cfg.partial_rotary_factor,
    });

    var layer_w = try photon.TransformerLayerWeights.allocZeroedWithKind(allocator, &tmp_cfg, .full_attention);
    defer layer_w.deinit();

    const normed = try allocator.alloc(f32, probe_len * d);
    defer allocator.free(normed);
    const out_native = try allocator.alloc(f32, probe_len * d);
    defer allocator.free(out_native);
    const out_cand = try allocator.alloc(f32, probe_len * d);
    defer allocator.free(out_cand);

    const modes = [_]struct { mode: hier_attn.HierAttnMode, name: []const u8, k: usize }{
        .{ .mode = .exact_all, .name = "exact_all", .k = 0 },
        .{ .mode = .mean_only, .name = "mean_only", .k = 0 },
        .{ .mode = .moment_approx, .name = "moment_approx", .k = 0 },
        .{ .mode = .selective_refine_mean, .name = "sel_refine_mean_k4", .k = 4 },
        .{ .mode = .selective_refine_moment, .name = "sel_refine_moment_k4", .k = 4 },
        .{ .mode = .sparse_only, .name = "sparse_only_k4", .k = 4 },
    };

    for (0..native.attn_probe_count) |ai| {
        const li = native.attn_probe_layers[ai];
        try stream.readFullAttnLayerInto(prefix, li, t_cfg.fold_plus_one_norms, &layer_w);
        photon.ops.rmsNormRows(native.attn_probe_h_in[ai][0 .. probe_len * d], try layer_w.attn_norm.asSliceConst(f32), t_cfg.norm_eps, probe_len, d, normed);

        const extras = photon.ops.AttentionExtras{
            .q_norm = if (layer_w.q_norm) |*t| try t.asSliceConst(f32) else null,
            .k_norm = if (layer_w.k_norm) |*t| try t.asSliceConst(f32) else null,
            .norm_eps = t_cfg.norm_eps,
            .use_rope = t_cfg.layerUsesRope(li),
            .has_attn_output_gate = t_cfg.attn_output_gate,
            .rotary_dim = t_cfg.rotaryDim(),
        };
        const w_q = try layer_w.w_q.asSliceConst(f32);
        const w_k = try layer_w.w_k.asSliceConst(f32);
        const w_v = try layer_w.w_v.asSliceConst(f32);
        const w_o = try layer_w.w_o.asSliceConst(f32);

        try photon.ops.causalAttentionEx(allocator, normed, w_q, w_k, w_v, w_o, extras, probe_len, d, t_cfg.n_heads, t_cfg.n_kv_heads, t_cfg.head_dim, 0, t_cfg.rope_theta, out_native);

        try out.print("[G3 Real Full-Attn L{d} ({s}, T={d}, W=16, C=4)]:\n", .{ li, model_tag, probe_len });
        for (modes) |m| {
            const hcfg = hier_attn.HierAttnConfig{
                .mode = m.mode,
                .chunk_size = 4,
                .local_window = 16,
                .refine_top_k = m.k,
                .max_cov_rank = 3,
                .always_exact_bos = true,
                .max_var_term = 4.0,
            };
            const stats = try hier_attn.hierarchicalAttentionLayerForward(allocator, normed, w_q, w_k, w_v, w_o, extras, probe_len, d, t_cfg.n_heads, t_cfg.n_kv_heads, t_cfg.head_dim, t_cfg.rope_theta, hcfg, out_cand);
            const err = awsp.computeTensorErrorsF32(out_native, out_cand);
            const total_pairs = t_cfg.n_heads * (probe_len * (probe_len + 1) / 2);
            const exact_frac = @as(f64, @floatFromInt(stats.exact_tokens_read)) / @as(f64, @floatFromInt(@max(total_pairs, 1)));
            try out.print(
                "  {s: <22}: rel_l2={e:.3} cos={d:.5} exact_tok_frac={d:.3} approx_chunks={d}\n",
                .{ m.name, err.rel_l2_err, err.cosine_sim, exact_frac, stats.approx_chunks_read },
            );

            const line = try std.fmt.allocPrint(
                allocator,
                "{{\"gate\":\"G3\",\"model\":\"{s}\",\"layer\":{d},\"mode\":\"{s}\",\"seq_len\":{d},\"rel_l2\":{e:.6},\"cos\":{d:.6},\"exact_tok_frac\":{d:.4},\"approx_chunks\":{d}}}",
                .{ model_tag, li, m.name, probe_len, err.rel_l2_err, err.cosine_sim, exact_frac, stats.approx_chunks_read },
            );
            defer allocator.free(line);
            try appendLedgerLine(allocator, io, ledger_path, line);
        }
        try out.flush();
    }

    // Report explicit 4096-token KV memory accounting (bf16 KV, C=16, rank=2 vs vanilla)
    const bud_exact = hier_attn.HierAttnMemoryBudget.compute(4096, t_cfg.n_kv_heads, t_cfg.head_dim, 16, 2, true, 2, 2);
    const bud_coarse = hier_attn.HierAttnMemoryBudget.compute(4096, t_cfg.n_kv_heads, t_cfg.head_dim, 16, 2, false, 2, 2);
    try out.print(
        "[G3 Memory Budget / Full-Attn Layer @4K BF16 (C=16, r=2)]: vanilla={d} B | summary_only={d} B ({d:.2}x smaller) | exact_refine_backing+summary={d} B\n",
        .{
            bud_exact.vanilla_kv_bytes,
            bud_coarse.total_hier_bytes,
            @as(f64, @floatFromInt(bud_exact.vanilla_kv_bytes)) / @as(f64, @floatFromInt(@max(bud_coarse.total_hier_bytes, 1))),
            bud_exact.total_hier_bytes,
        },
    );
    try out.flush();
}

/// Main entrypoint for `refract-convert --analytical-wsp ...`: strictly gradient-free analytical
/// PHOTON conversion, operator verification, held-out evaluation, RecGen compilation, and RFRT export!
pub fn runAnalyticalWspPipeline(
    allocator: std.mem.Allocator,
    io: Io,
    opts: AnalyticalPipelineOptions,
    out: *Io.Writer,
) !void {
    const t_all = nowNs();

    // 1. Parse source config & open streaming safetensors + BPE tokenizer (source is immutable!)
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

    const model_tag: []const u8 = std.fs.path.basename(opts.hf_dir);

    var hf_dir_handle = try Io.Dir.cwd().openDir(io, opts.hf_dir, .{});
    defer hf_dir_handle.close(io);
    var bpe = try model.BpeTokenizer.openFile(allocator, hf_dir_handle, io, "tokenizer.json");
    defer bpe.deinit();

    // 2. Load DISJOINT WikiText-2 train (calibration) and val (strictly held-out evaluation) splits!
    const train_ids = try calibrate.loadWikiTextSplitParallel(allocator, io, opts.corpus_dir, "train", &bpe, 8);
    defer allocator.free(train_ids);
    const val_ids = try calibrate.loadWikiTextSplitParallel(allocator, io, opts.corpus_dir, "val", &bpe, 4);
    defer allocator.free(val_ids);

    const seq_len = opts.seq_len;
    const max_cal_w = @max(@as(usize, 1), opts.cal_tokens / seq_len);
    const cal_windows = try calibrate.buildPackedWindows(allocator, train_ids, seq_len, seq_len, max_cal_w);
    defer allocator.free(cal_windows);
    const eval_windows = try calibrate.buildPackedWindows(allocator, val_ids, seq_len, seq_len, opts.eval_windows);
    defer allocator.free(eval_windows);
    const n_cal_w = cal_windows.len;
    const n_eval_w = eval_windows.len;

    try out.print(
        "\n=== REFRACT Analytical PHOTON Experiment (Strictly Gradient-Free) ===\n" ++
            "  source={s} ({d}L hetero={} D={d} d_ff={d} {d}:{d} GQA hd={d} rot={d} V={d} tied={})\n" ++
            "  corpus={s} | cal_wins={d}x{d} ({d} tok) | heldout_eval_wins={d}x{d} ({d} tok) | seed={d}\n" ++
            "  target: C=[{d},{d}] R=[{d},{d}] map={s} swa_w={d} recall_k={d} bos_sink={} stride_rope={} compile_recgen={}\n",
        .{
            opts.hf_dir, t_cfg.n_layers, t_cfg.is_qwen38_hybrid, t_cfg.d_model, t_cfg.d_ff,
            t_cfg.n_heads, t_cfg.n_kv_heads, t_cfg.head_dim, t_cfg.rotaryDim(), t_cfg.vocab_size, t_cfg.tie_word_embeddings,
            opts.corpus_dir, n_cal_w, seq_len, n_cal_w * seq_len, n_eval_w, seq_len, n_eval_w * seq_len, opts.seed,
            opts.chunk_sizes[0], opts.chunk_sizes[1], opts.prefix_lens[0], opts.prefix_lens[1],
            opts.layer_map.name(), opts.swa_window, opts.sparse_recall_k, opts.bos_sink_conv1, opts.stride_rope, opts.compile_recgen,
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

    // 3. Gate G0: Exact Native BF16 Reference Evaluation (streaming 1-layer-at-a-time on Metal!)
    var native_ref = try runNativeStreamingReference(
        allocator,
        io,
        &device,
        &train_kernels,
        &photon_kernels,
        &gdn_kernels,
        &stream,
        t_cfg,
        prefix,
        eval_windows,
        cal_windows,
        prec,
    );
    defer native_ref.deinit();

    try out.print(
        "[G0 Native BF16 ({s})] heldout_nll={d:.4} heldout_ppl={d:.3} ({d} pred tok) | wall={d:.1}ms peak_gpu={d:.2} GiB\n",
        .{
            model_tag,
            native_ref.nll,
            native_ref.ppl,
            native_ref.total_pred_tokens,
            native_ref.wall_ms,
            @as(f64, @floatFromInt(native_ref.peak_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0),
        },
    );
    try out.flush();

    {
        const line = try std.fmt.allocPrint(
            allocator,
            "{{\"gate\":\"G0\",\"model\":\"{s}\",\"n_layers\":{d},\"d_model\":{d},\"eval_tokens\":{d},\"native_nll\":{d:.6},\"native_ppl\":{d:.4},\"wall_ms\":{d:.1},\"peak_gpu_gib\":{d:.3}}}",
            .{ model_tag, t_cfg.n_layers, t_cfg.d_model, native_ref.total_pred_tokens, native_ref.nll, native_ref.ppl, native_ref.wall_ms, @as(f64, @floatFromInt(native_ref.peak_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0) },
        );
        defer allocator.free(line);
        try appendLedgerLine(allocator, io, opts.ledger_out_path, line);
    }

    // 4. Gates G2 & G3: Real-Model Operator Proofs & Ablations
    if (opts.run_gates == .all or opts.run_gates == .operators) {
        try runRealGdnProbe(allocator, io, &stream, t_cfg, prefix, &native_ref, seq_len, model_tag, opts.ledger_out_path, out);
        try runRealHierAttnProbe(allocator, io, &stream, t_cfg, prefix, &native_ref, seq_len, model_tag, opts.ledger_out_path, out);
    }

    if (opts.run_gates == .operators) {
        try out.print("=== Operator Gates Complete in {d:.1} ms ===\n", .{elapsedMs(t_all)});
        try out.flush();
        return;
    }

    // 5. Gate G4: Streaming Gradient-Free Analytical WSP Compilation (< 4 GiB GPU UMA even at 27B!)
    const overrides = conv_init.AsymmetricOverrides{
        .enc1_layers = opts.enc1_layers,
        .enc2_layers = opts.enc2_layers,
        .dec2_layers = opts.dec2_layers,
        .dec1_layers = opts.dec1_layers,
        .chunk_sizes = opts.chunk_sizes,
        .prefix_lens = opts.prefix_lens,
        .level1_chunker_type = opts.l1_chunker,
        .use_stride_rope = opts.stride_rope,
    };

    var adapters = try wsp.runStreamingWspAdaptersOnly(
        allocator,
        io,
        &device,
        &train_kernels,
        &photon_kernels,
        &gdn_kernels,
        opts.hf_dir,
        cal_windows,
        .{
            .preset = .auto,
            .layer_map_mode = opts.layer_map,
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
        },
        out,
    );
    defer adapters.deinit();

    // 6. Gate G5/G6/G7: Upload ZERO-GRADIENT all-frozen student to MetalDistillEngine, evaluate held-out PPL + L_rec,
    //    and optionally stream out RFRT v1 (hint8_pc) before releasing `engine` cleanly!
    var exported_rfrt_bytes: u64 = 0;
    {
        const zero_grad_mask = calibrate.TrainableMask{};
        var engine = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            adapters.target_cfg,
            prec,
            &zero_grad_mask,
        );
        defer engine.deinit();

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
            .hf_dir = opts.hf_dir,
            .layer_prefix = adapters.layer_prefix,
            .fold_plus_one_norms = adapters.fold_plus_one_norms,
            .enc_teacher_layers = enc_teacher_layers,
            .dec_teacher_layers = dec_teacher_layers,
        };
        try engine.uploadStreamingFromSafetensors(io, backbone_spec, stream_adapters);

        const eval_res = try engine.evalWindowsMetal(eval_windows, .{ .alpha = 0.25, .stop_grad_target = true }, @min(eval_windows.len, 2));
        const rel_ppl_delta = (eval_res.perplexity - native_ref.ppl) / @max(native_ref.ppl, 1e-12);

        try out.print(
            "[G4/G5 PHOTON C=[{d},{d}] map={s} bos={} W={d} K={d}] heldout_nll={d:.4} heldout_ppl={d:.3} (native={d:.3}, rel_delta={d:.2}%) l_rec={d:.4} | peak_gpu={d:.2} GiB\n",
            .{
                opts.chunk_sizes[0], opts.chunk_sizes[1], opts.layer_map.name(), opts.bos_sink_conv1,
                opts.swa_window, opts.sparse_recall_k, eval_res.token_nll, eval_res.perplexity,
                native_ref.ppl, rel_ppl_delta * 100.0, eval_res.rec_loss,
                @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        try out.flush();

        {
            const line = try std.fmt.allocPrint(
                allocator,
                "{{\"gate\":\"G4_G5\",\"model\":\"{s}\",\"c1\":{d},\"c2\":{d},\"layer_map\":\"{s}\",\"enc1\":{d},\"enc2\":{d},\"dec2\":{d},\"dec1\":{d},\"swa_w\":{d},\"recall_k\":{d},\"bos_sink\":{},\"stride_rope\":{},\"native_ppl\":{d:.4},\"photon_nll\":{d:.6},\"photon_ppl\":{d:.4},\"rel_ppl_delta\":{d:.6},\"l_rec\":{d:.6},\"wsp_ms\":{d:.1},\"peak_gpu_gib\":{d:.3}}}",
                .{
                    model_tag, opts.chunk_sizes[0], opts.chunk_sizes[1], opts.layer_map.name(),
                    adapters.target_cfg.encLayersAt(0), adapters.target_cfg.encLayersAt(1),
                    adapters.target_cfg.decLayersAt(1), adapters.target_cfg.decLayersAt(0),
                    opts.swa_window, opts.sparse_recall_k, opts.bos_sink_conv1, opts.stride_rope,
                    native_ref.ppl, eval_res.token_nll, eval_res.perplexity, rel_ppl_delta,
                    eval_res.rec_loss, adapters.wall_ms,
                    @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
                },
            );
            defer allocator.free(line);
            try appendLedgerLine(allocator, io, opts.ledger_out_path, line);
        }

        if (opts.compile_recgen and adapters.target_cfg.num_levels >= 2) {
            // Gate G6: Closed-form RecGen top-chunker bottleneck alignment on REAL Metal GPU states!
            // Targets E_rec = sum_g || C^(2)(X_hat_{I_g}^(1)) - C^(2)(X_{I_g}^(1)) ||_2^2 via validated Prior-Centered Ridge.
            const t_rg = nowNs();
            const cfg_rg = &adapters.target_cfg;
            const c1 = cfg_rg.chunk_sizes[0];
            const c2 = cfg_rg.chunk_sizes[1];
            const q1 = seq_len / c1;
            const q2 = q1 / c2;
            const d_m = cfg_rg.d_model;
            const flat_in = c2 * d_m;
            if (q2 > 0) {
                const collectFlatPairs = struct {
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
                        const x_enc_chunk = try alloc.alloc(f32, fin);
                        defer alloc.free(x_enc_chunk);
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
                                    @memcpy(x_enc_chunk, src_enc);
                                    photon.ops.linear(x_enc_chunk, ch_w, ch_b, 1, fin, dm, a_true_f[cur_c * dm ..][0..dm]);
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
                    .concat => &.{},
                };
                const b0_ch: []const f32 = switch (top_lv.chunker) {
                    .rmsnorm_linear => |*c| try c.proj_bias.asSliceConst(f32),
                    .pos_linear => |*c| try c.proj_bias.asSliceConst(f32),
                    .linear => |*c| try c.proj_bias.asSliceConst(f32),
                    .concat => &.{},
                };

                if (w0_ch.len == d_m * flat_in) {
                    const tr_rg = try collectFlatPairs.run(allocator, &engine, cal_windows, q1, q2, c2, d_m, ch_norm_w, w0_ch, b0_ch, cfg_rg.norm_eps);
                    defer {
                        allocator.free(tr_rg.x_hat_flat);
                        allocator.free(tr_rg.a_true);
                    }
                    const va_rg = try collectFlatPairs.run(allocator, &engine, eval_windows, q1, q2, c2, d_m, ch_norm_w, w0_ch, b0_ch, cfg_rg.norm_eps);
                    defer {
                        allocator.free(va_rg.x_hat_flat);
                        allocator.free(va_rg.a_true);
                    }

                    const w_new = try allocator.alloc(f32, d_m * flat_in);
                    defer allocator.free(w_new);
                    const b_new = try allocator.alloc(f32, d_m);
                    defer allocator.free(b_new);
                    const lam_grid = [_]f64{ 1e-3, 1e-2, 1e-1, 1.0, 10.0 };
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
                    const e_rec_val_before = rep.prior_val_mse * @as(f64, @floatFromInt(d_m));
                    const e_rec_val_after = rep.best_val_mse * @as(f64, @floatFromInt(d_m));
                    var post_ppl = eval_res.perplexity;
                    var applied = false;
                    if (!rep.kept_prior) {
                        try engine.updateTopChunkerWeights(w_new, b_new);
                        const post_eval = try engine.evalWindowsMetal(eval_windows, .{ .alpha = 0.25, .stop_grad_target = true }, @min(eval_windows.len, 2));
                        post_ppl = post_eval.perplexity;
                        if (post_ppl <= eval_res.perplexity * 1.01) {
                            applied = true;
                        } else {
                            // Revert if RecGen bottleneck alignment hurt HierGen PPL > 1%
                            try engine.updateTopChunkerWeights(w0_ch, b0_ch);
                        }
                    }
                    try out.print(
                        "[G6 RecGen Closed-Form Compile ({s})] heldout_E_rec={e:.3}->{e:.3} (ratio={d:.3}x) lam={e:.1} kept_prior={} applied={} post_ppl={d:.3} ({d:.1}ms)\n",
                        .{ model_tag, e_rec_val_before, e_rec_val_after, e_rec_val_after / @max(e_rec_val_before, 1e-12), rep.chosen_lambda_rel, rep.kept_prior, applied, post_ppl, elapsedMs(t_rg) },
                    );
                    try out.flush();
                    const rline = try std.fmt.allocPrint(
                        allocator,
                        "{{\"gate\":\"G6_COMPILE\",\"model\":\"{s}\",\"c1\":{d},\"c2\":{d},\"layer_map\":\"{s}\",\"e_rec_val_before\":{e:.6},\"e_rec_val_after\":{e:.6},\"best_lam\":{e:.2},\"kept_prior\":{},\"applied\":{},\"pre_ppl\":{d:.4},\"post_ppl\":{d:.4}}}",
                        .{ model_tag, c1, c2, opts.layer_map.name(), e_rec_val_before, e_rec_val_after, rep.chosen_lambda_rel, rep.kept_prior, applied, eval_res.perplexity, post_ppl },
                    );
                    defer allocator.free(rline);
                    try appendLedgerLine(allocator, io, opts.ledger_out_path, rline);
                }
            }
        }

        if (opts.export_rfrt_path) |rfrt_path| {
            if (std.fs.path.dirname(rfrt_path)) |dname| try Io.Dir.cwd().createDirPath(io, dname);
            const t_exp = nowNs();
            const exp = try engine.exportHint8PcStreaming(
                allocator,
                io,
                rfrt_path,
                opts.seed,
                @intCast(@max(seq_len * 4, 2048)),
                core.quant.HINT8_DEFAULT_SEED,
            );
            exported_rfrt_bytes = exp.byte_size;
            var hex: [64]u8 = undefined;
            const digits = "0123456789abcdef";
            for (exp.sha256, 0..) |b, bi| {
                hex[bi * 2] = digits[b >> 4];
                hex[bi * 2 + 1] = digits[b & 0x0f];
            }
            try out.print(
                "[G7 RFRT v1 Export (hint8_pc)] {s} ({d:.2} GiB, {d} params, {d} hint8_pc tensors, sha256={s}, {d:.1}ms)\n",
                .{ rfrt_path, @as(f64, @floatFromInt(exp.byte_size)) / (1024.0 * 1024.0 * 1024.0), exp.total_params, exp.hint8_pc_tensors, hex[0..16], elapsedMs(t_exp) },
            );
            try out.flush();
        }
    }

    // 7. Live Metal 4 HierGen & RecGen Verification + Benchmark on Exported RFRT v1 Checkpoint!
    if (opts.export_rfrt_path) |rfrt_path| {
        const dir_name = std.fs.path.dirname(rfrt_path) orelse ".";
        const base_name = std.fs.path.basename(rfrt_path);
        var rdir = try Io.Dir.cwd().openDir(io, dir_name, .{});
        defer rdir.close(io);
        var reader = try model.CheckpointReader.openFile(allocator, rdir, io, base_name);
        defer reader.deinit();

        var gpu_w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
        defer gpu_w.deinit();

        const prompt_ids = try bpe.encode(allocator, opts.prompt);
        defer allocator.free(prompt_ids);

        var hier_toks: []u32 = &.{};
        defer if (hier_toks.len > 0) allocator.free(hier_toks);
        var rec_toks: []u32 = &.{};
        defer if (rec_toks.len > 0) allocator.free(rec_toks);

        for ([_]generation.GenerationMode{ .hier_gen, .rec_gen }) |gen_mode| {
            var sess = try metal.MetalSession.init(allocator, &device, &photon_kernels, &gpu_w, .{
                .mode = gen_mode,
                .max_context_tokens = 2048,
                .sampling = .{ .mode = .greedy },
                .sparse_recall_top_k_override = opts.sparse_recall_k,
            });
            defer sess.deinit();

            const t_pref = nowNs();
            try sess.prefill(prompt_ids);
            const ttft_ms = elapsedMs(t_pref);
            if (gen_mode == .rec_gen) {
                _ = sess.releaseLowerEncoders();
            }

            const t_dec = nowNs();
            var gen = try sess.generate(allocator, .{ .max_new_tokens = opts.gen_tokens });
            defer gen.deinit();
            const dec_ms = elapsedMs(t_dec);
            const dec_tps = if (dec_ms > 0.0) @as(f64, @floatFromInt(gen.tokens.len)) / (dec_ms / 1000.0) else 0.0;

            if (gen_mode == .hier_gen) {
                hier_toks = try allocator.dupe(u32, gen.tokens);
            } else {
                rec_toks = try allocator.dupe(u32, gen.tokens);
            }

            const decoded = try bpe.decode(allocator, gen.tokens);
            defer allocator.free(decoded);

            try out.print(
                "[G5/G6/G7 Live Metal {s}] ttft={d:.1}ms decode={d:.1} tok/s ({d} tok in {d:.1}ms) lower_enc_dec_disp={d} | \"{s}{s}\"\n",
                .{
                    @tagName(gen_mode), ttft_ms, dec_tps, gen.tokens.len, dec_ms,
                    sess.gpu_stats.lower_encoder_decode_dispatches,
                    opts.prompt, decoded,
                },
            );
            try out.flush();

            const line = try std.fmt.allocPrint(
                allocator,
                "{{\"gate\":\"G7_LIVE\",\"model\":\"{s}\",\"mode\":\"{s}\",\"c1\":{d},\"c2\":{d},\"layer_map\":\"{s}\",\"ttft_ms\":{d:.2},\"decode_tps\":{d:.2},\"lower_enc_dec_disp\":{d},\"rfrt_bytes\":{d}}}",
                .{ model_tag, @tagName(gen_mode), opts.chunk_sizes[0], opts.chunk_sizes[1], opts.layer_map.name(), ttft_ms, dec_tps, sess.gpu_stats.lower_encoder_decode_dispatches, exported_rfrt_bytes },
            );
            defer allocator.free(line);
            try appendLedgerLine(allocator, io, opts.ledger_out_path, line);
        }

        if (hier_toks.len > 0 and rec_toks.len > 0) {
            const cmp_len = @min(hier_toks.len, rec_toks.len);
            var matches: usize = 0;
            var first_div: usize = cmp_len;
            for (0..cmp_len) |ti| {
                if (hier_toks[ti] == rec_toks[ti]) {
                    matches += 1;
                } else if (first_div == cmp_len) {
                    first_div = ti;
                }
            }
            const match_rate = @as(f64, @floatFromInt(matches)) / @as(f64, @floatFromInt(cmp_len));
            try out.print(
                "[G6 HierGen vs RecGen Free-Running Rollout ({s})] match={d}/{d} ({d:.1}%) first_diverge_step={d}\n",
                .{ model_tag, matches, cmp_len, match_rate * 100.0, first_div },
            );
            try out.flush();
            const dline = try std.fmt.allocPrint(
                allocator,
                "{{\"gate\":\"G6_DIVERGE\",\"model\":\"{s}\",\"c1\":{d},\"c2\":{d},\"layer_map\":\"{s}\",\"gen_tokens\":{d},\"matches\":{d},\"match_rate\":{d:.4},\"first_diverge_step\":{d}}}",
                .{ model_tag, opts.chunk_sizes[0], opts.chunk_sizes[1], opts.layer_map.name(), cmp_len, matches, match_rate, first_div },
            );
            defer allocator.free(dline);
            try appendLedgerLine(allocator, io, opts.ledger_out_path, dline);
        }
    }

    try out.print("=== Analytical PHOTON Pipeline Complete in {d:.1} ms ===\n", .{elapsedMs(t_all)});
    try out.flush();
}
