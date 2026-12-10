const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const refract = @import("refract");
const vanilla_metal = @import("vanilla_metal.zig");

const model = refract.model;
const metal = refract.metal;
const photon = refract.photon;
const conversion = refract.conversion;

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const VanillaMetalWeights = vanilla_metal.VanillaMetalWeights;
const VanillaMetalSession = vanilla_metal.VanillaMetalSession;
const NiahTrial = conversion.metal_distill.NiahTrial;
const MultiNeedleTrial = conversion.metal_distill.MultiNeedleTrial;

const VAL_CORPUS_DIR = "zig-out/hf-cache/wikitext2-full";

pub const NIAH_LENGTHS = [_]usize{ 1024, 2048, 4096, 8192 };
pub const NIAH_LENGTHS_16K = [_]usize{ 1024, 2048, 4096, 8192, 16384 };
pub const NIAH_DEPTHS = [_]usize{ 10, 30, 50, 70, 90 };
pub const MULTI_LENGTHS = [_]usize{ 2048, 4096 };
pub const PPL_LENGTHS = [_]usize{ 1024, 2048, 4096 };
pub const PPL_LENGTHS_16K = [_]usize{ 1024, 2048, 4096, 8192 };
pub const PPL_TOTAL_TOKENS: usize = 16384;

pub const NIAH_SEED_BASE: u64 = 0x71E2_2A00_0000_0001;
pub const MULTI_SEED_BASE: u64 = 0x71E2_2B00_0000_0001;

const ScaleSpec = struct {
    id: []const u8,
    label: []const u8,
    vanilla_name: []const u8,
    photon_name: []const u8,
    hf_dir: []const u8,
    photon_ckpt: []const u8,
};

const ALL_SCALES = [_]ScaleSpec{
    .{
        .id = "135m",
        .label = "135M",
        .vanilla_name = "SmolLM2-135M",
        .photon_name = "SmolPHOTON-135M",
        .hf_dir = "zig-out/hf-cache/SmolLM2-135M",
        .photon_ckpt = "zig-out/models/smolphoton-135m.rfrt",
    },
    .{
        .id = "360m",
        .label = "360M",
        .vanilla_name = "SmolLM2-360M",
        .photon_name = "SmolPHOTON-360M",
        .hf_dir = "zig-out/hf-cache/SmolLM2-360M",
        .photon_ckpt = "zig-out/models/smolphoton-360m.rfrt",
    },
    .{
        .id = "1.7b",
        .label = "1.7B",
        .vanilla_name = "SmolLM2-1.7B",
        .photon_name = "SmolPHOTON-1.7B",
        .hf_dir = "zig-out/hf-cache/SmolLM2-1.7B",
        .photon_ckpt = "zig-out/models/smolphoton-1.7b.rfrt",
    },
    .{
        .id = "3b",
        .label = "3B",
        .vanilla_name = "SmolLM3-3B",
        .photon_name = "SmolPHOTON-3B",
        .hf_dir = "zig-out/hf-cache/SmolLM3-3B",
        .photon_ckpt = "zig-out/models/smolphoton-3b.rfrt",
    },
};

pub const Options = struct {
    json_out_path: ?[]const u8 = null,
    scale_filter: []const u8 = "all",
    photon_ckpt_override: ?[]const u8 = null,
    label_override: ?[]const u8 = null,
    skip_vanilla: bool = false,
    skip_photon: bool = false,
    skip_niah: bool = false,
    skip_multi: bool = false,
    skip_ppl: bool = false,
    include_16k: bool = false,
    trials_per_cell: usize = 4,
    multi_trials: usize = 16,
};

pub const NiahCellRow = struct {
    scale: []const u8,
    arm: []const u8,
    model_name: []const u8,
    sparse_recall_k: u32,
    seq_len: usize,
    target_depth_pct: usize,
    actual_depth_pct: f64,
    trials: usize,
    answer_tokens: usize,
    min_distance: usize,
    max_distance: usize,
    mean_distance: f64,
    routing_hit_rate: ?f64,
    needle_nll: f64,
    needle_ppl: f64,
    tok_exact_acc: f64,
    full_exact_acc: f64,
    lower_encoder_decode_dispatches: u64,
};

pub const NiahLengthSummaryRow = struct {
    scale: []const u8,
    arm: []const u8,
    model_name: []const u8,
    sparse_recall_k: u32,
    seq_len: usize,
    trials: usize,
    answer_tokens: usize,
    routing_hit_rate: ?f64,
    needle_nll: f64,
    needle_ppl: f64,
    tok_exact_acc: f64,
    full_exact_acc: f64,
    lower_encoder_decode_dispatches: u64,
};

pub const MultiNeedleRow = struct {
    scale: []const u8,
    arm: []const u8,
    model_name: []const u8,
    sparse_recall_k: u32,
    seq_len: usize,
    trials: usize,
    answer_tokens: usize,
    fact1_hit_rate: ?f64,
    fact2_hit_rate: ?f64,
    any_hit_rate: ?f64,
    both_hit_rate: ?f64,
    needle_nll: f64,
    needle_ppl: f64,
    tok_exact_acc: f64,
    fact1_full_exact_acc: f64,
    fact2_full_exact_acc: f64,
    full_exact_acc: f64,
    lower_encoder_decode_dispatches: u64,
};

pub const LongDocPplRow = struct {
    scale: []const u8,
    arm: []const u8,
    model_name: []const u8,
    sparse_recall_k: u32,
    seq_len: usize,
    num_windows: usize,
    total_targets: usize,
    token_nll: f64,
    perplexity: f64,
};

pub const JsonPayload = struct {
    benchmark_kind: []const u8,
    is_synthetic_fixture: bool,
    refract_version: []const u8,
    metal_std: []const u8,
    optimize_mode: []const u8,
    zig_version: []const u8,
    device_name: []const u8,
    highest_apple_family: u32,
    val_corpus_dir: []const u8,
    val_tokens_loaded: usize,
    niah_seed_base: u64,
    multi_seed_base: u64,
    trials_per_cell: usize,
    multi_trials: usize,
    niah_cells: []const NiahCellRow,
    niah_length_summary: []const NiahLengthSummaryRow,
    multi_needle: []const MultiNeedleRow,
    long_doc_ppl: []const LongDocPplRow,
    live_buffers_at_teardown: usize,
};

pub fn mergeJsonReports(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_path: []const u8,
    input_paths: []const []const u8,
) !void {
    if (input_paths.len == 0) return error.InvalidArgument;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var niah_cells: std.ArrayList(NiahCellRow) = .empty;
    var niah_summaries: std.ArrayList(NiahLengthSummaryRow) = .empty;
    var multi_rows: std.ArrayList(MultiNeedleRow) = .empty;
    var ppl_rows: std.ArrayList(LongDocPplRow) = .empty;
    var first_header: ?JsonPayload = null;

    for (input_paths) |in_path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, in_path, aa, .limited(64 * 1024 * 1024));
        const parsed = try std.json.parseFromSlice(JsonPayload, aa, bytes, .{});
        const p = parsed.value;
        if (p.live_buffers_at_teardown != 0) return error.BufferLeakDetected;
        if (first_header) |h| {
            if (!std.mem.eql(u8, h.benchmark_kind, p.benchmark_kind)) return error.InvalidArgument;
            if (h.is_synthetic_fixture != p.is_synthetic_fixture) return error.InvalidArgument;
            if (h.val_tokens_loaded != p.val_tokens_loaded) return error.InvalidArgument;
            if (h.niah_seed_base != p.niah_seed_base) return error.InvalidArgument;
            if (h.multi_seed_base != p.multi_seed_base) return error.InvalidArgument;
        } else {
            first_header = p;
        }
        try niah_cells.appendSlice(aa, p.niah_cells);
        try niah_summaries.appendSlice(aa, p.niah_length_summary);
        try multi_rows.appendSlice(aa, p.multi_needle);
        try ppl_rows.appendSlice(aa, p.long_doc_ppl);
    }

    var merged = first_header.?;
    merged.niah_cells = niah_cells.items;
    merged.niah_length_summary = niah_summaries.items;
    merged.multi_needle = multi_rows.items;
    merged.long_doc_ppl = ppl_rows.items;
    merged.live_buffers_at_teardown = 0;

    const json_bytes = try std.json.Stringify.valueAlloc(aa, merged, .{ .whitespace = .indent_2 });
    if (std.fs.path.dirname(out_path)) |parent| {
        try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = json_bytes });
    std.debug.print(
        "Merged {d} reports -> {s} ({d} bytes: cells={d}, summaries={d}, multi={d}, ppl={d})\n",
        .{ input_paths.len, out_path, json_bytes.len, niah_cells.items.len, niah_summaries.items.len, multi_rows.items.len, ppl_rows.items.len },
    );
}

fn scaleSelected(filter: []const u8, spec: ScaleSpec) bool {
    if (std.mem.eql(u8, filter, "all")) return true;
    return std.ascii.eqlIgnoreCase(filter, spec.id);
}

fn scoreLogits(row: []const f32, target: u32) struct { nll: f64, exact: bool } {
    var max_val: f32 = -std.math.inf(f32);
    var argmax_id: u32 = 0;
    for (row, 0..) |val, vi| {
        if (val > max_val) {
            max_val = val;
            argmax_id = @intCast(vi);
        }
    }
    var sum_exp: f64 = 0.0;
    for (row) |val| {
        sum_exp += @exp(@as(f64, @floatCast(val - max_val)));
    }
    const nll = @as(f64, @floatCast(max_val)) + @log(sum_exp) - @as(f64, @floatCast(row[target]));
    return .{ .nll = nll, .exact = (argmax_id == target) };
}

fn blocksHitRange(blocks: []const u32, blk_start: usize, blk_end: usize) bool {
    for (blocks) |m| {
        if (m >= blk_start and m <= blk_end) return true;
    }
    return false;
}

fn evalVanillaNiahCell(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    weights: *const VanillaMetalWeights,
    spec: ScaleSpec,
    seq_len: usize,
    depth_pct: usize,
    trials: []const NiahTrial,
) !NiahCellRow {
    var sess = try VanillaMetalSession.init(
        allocator,
        device,
        kernels,
        null,
        weights,
        seq_len + 16,
        .f32,
        .{ .mode = .greedy },
    );
    defer sess.deinit();

    var total_nll: f64 = 0.0;
    var total_ans: usize = 0;
    var tok_matches: usize = 0;
    var full_matches: usize = 0;
    var min_dist: usize = std.math.maxInt(usize);
    var max_dist: usize = 0;
    var sum_dist: usize = 0;
    var sum_depth: f64 = 0.0;

    for (trials) |tr| {
        if (tr.distance < min_dist) min_dist = tr.distance;
        if (tr.distance > max_dist) max_dist = tr.distance;
        sum_dist += tr.distance;
        sum_depth += tr.actual_depth_pct;

        try sess.prefill(tr.tokens[0..tr.answer_start]);
        var all_exact = true;
        for (0..tr.answer_len) |j| {
            const tgt = tr.tokens[tr.answer_start + j];
            const sc = scoreLogits(try sess.lastLogits(), tgt);
            total_nll += sc.nll;
            total_ans += 1;
            if (sc.exact) {
                tok_matches += 1;
            } else {
                all_exact = false;
            }
            if (j + 1 < tr.answer_len) {
                try sess.ingestSingleToken(tgt);
            }
        }
        if (all_exact and tr.answer_len > 0) full_matches += 1;
    }

    const mean_nll = if (total_ans > 0) total_nll / @as(f64, @floatFromInt(total_ans)) else 0.0;
    return .{
        .scale = spec.label,
        .arm = "vanilla_f32",
        .model_name = spec.vanilla_name,
        .sparse_recall_k = 0,
        .seq_len = seq_len,
        .target_depth_pct = depth_pct,
        .actual_depth_pct = sum_depth / @as(f64, @floatFromInt(trials.len)),
        .trials = trials.len,
        .answer_tokens = total_ans,
        .min_distance = min_dist,
        .max_distance = max_dist,
        .mean_distance = @as(f64, @floatFromInt(sum_dist)) / @as(f64, @floatFromInt(trials.len)),
        .routing_hit_rate = null,
        .needle_nll = mean_nll,
        .needle_ppl = @exp(mean_nll),
        .tok_exact_acc = if (total_ans > 0) @as(f64, @floatFromInt(tok_matches)) / @as(f64, @floatFromInt(total_ans)) else 0.0,
        .full_exact_acc = @as(f64, @floatFromInt(full_matches)) / @as(f64, @floatFromInt(trials.len)),
        .lower_encoder_decode_dispatches = 0,
    };
}

fn evalVanillaMultiNeedle(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    weights: *const VanillaMetalWeights,
    spec: ScaleSpec,
    seq_len: usize,
    trials: []const MultiNeedleTrial,
) !MultiNeedleRow {
    var sess = try VanillaMetalSession.init(
        allocator,
        device,
        kernels,
        null,
        weights,
        seq_len + 16,
        .f32,
        .{ .mode = .greedy },
    );
    defer sess.deinit();

    var total_nll: f64 = 0.0;
    var total_ans: usize = 0;
    var tok_matches: usize = 0;
    var f1_full: usize = 0;
    var f2_full: usize = 0;
    var both_full: usize = 0;

    for (trials) |tr| {
        try sess.prefill(tr.tokens[0..tr.answer1_start]);

        var f1_ok = true;
        for (0..tr.answer1_len) |j| {
            const tgt = tr.tokens[tr.answer1_start + j];
            const sc = scoreLogits(try sess.lastLogits(), tgt);
            total_nll += sc.nll;
            total_ans += 1;
            if (sc.exact) tok_matches += 1 else f1_ok = false;
            try sess.ingestSingleToken(tgt);
        }

        // Teacher-force bridge text between answer1 and answer2.
        const bridge_start = tr.answer1_start + tr.answer1_len;
        for (tr.tokens[bridge_start..tr.answer2_start]) |btok| {
            try sess.ingestSingleToken(btok);
        }

        var f2_ok = true;
        for (0..tr.answer2_len) |j| {
            const tgt = tr.tokens[tr.answer2_start + j];
            const sc = scoreLogits(try sess.lastLogits(), tgt);
            total_nll += sc.nll;
            total_ans += 1;
            if (sc.exact) tok_matches += 1 else f2_ok = false;
            if (j + 1 < tr.answer2_len) {
                try sess.ingestSingleToken(tgt);
            }
        }

        if (f1_ok) f1_full += 1;
        if (f2_ok) f2_full += 1;
        if (f1_ok and f2_ok) both_full += 1;
    }

    const mean_nll = if (total_ans > 0) total_nll / @as(f64, @floatFromInt(total_ans)) else 0.0;
    const nt_f: f64 = @floatFromInt(trials.len);
    return .{
        .scale = spec.label,
        .arm = "vanilla_f32",
        .model_name = spec.vanilla_name,
        .sparse_recall_k = 0,
        .seq_len = seq_len,
        .trials = trials.len,
        .answer_tokens = total_ans,
        .fact1_hit_rate = null,
        .fact2_hit_rate = null,
        .any_hit_rate = null,
        .both_hit_rate = null,
        .needle_nll = mean_nll,
        .needle_ppl = @exp(mean_nll),
        .tok_exact_acc = if (total_ans > 0) @as(f64, @floatFromInt(tok_matches)) / @as(f64, @floatFromInt(total_ans)) else 0.0,
        .fact1_full_exact_acc = @as(f64, @floatFromInt(f1_full)) / nt_f,
        .fact2_full_exact_acc = @as(f64, @floatFromInt(f2_full)) / nt_f,
        .full_exact_acc = @as(f64, @floatFromInt(both_full)) / nt_f,
        .lower_encoder_decode_dispatches = 0,
    };
}

fn evalPhotonNiahCell(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    weights: *const MetalPhotonWeights,
    scale_label: []const u8,
    model_name: []const u8,
    sparse_k: u32,
    seq_len: usize,
    depth_pct: usize,
    trials: []const NiahTrial,
) !NiahCellRow {
    const meta_stride = try weights.config.cumStride(weights.config.num_levels);

    var total_nll: f64 = 0.0;
    var total_ans: usize = 0;
    var tok_matches: usize = 0;
    var full_matches: usize = 0;
    var routing_hits: usize = 0;
    var min_dist: usize = std.math.maxInt(usize);
    var max_dist: usize = 0;
    var sum_dist: usize = 0;
    var sum_depth: f64 = 0.0;
    var total_lower_disp: u64 = 0;

    for (trials) |tr| {
        if (tr.distance < min_dist) min_dist = tr.distance;
        if (tr.distance > max_dist) max_dist = tr.distance;
        sum_dist += tr.distance;
        sum_depth += tr.actual_depth_pct;

        var sess = try MetalSession.initWithKvPrecision(
            allocator,
            device,
            kernels,
            null,
            weights,
            .{
                .mode = .rec_gen,
                .max_context_tokens = seq_len + 16,
                .ignore_eos = true,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = sparse_k,
                .sampling = .{ .mode = .greedy },
            },
            .f32,
        );
        defer sess.deinit();

        try sess.prefill(tr.tokens[0..tr.answer_start]);
        _ = sess.releaseLowerEncoders();

        const blk_s = tr.needle_code_start / meta_stride;
        const blk_e = (tr.needle_code_start + tr.needle_code_len - 1) / meta_stride;
        if (sparse_k > 0 and blocksHitRange(sess.activeRecallBlocks(), blk_s, blk_e)) {
            routing_hits += 1;
        }

        var all_exact = true;
        for (0..tr.answer_len) |j| {
            const tgt = tr.tokens[tr.answer_start + j];
            const sc = scoreLogits(try sess.nextLogits(), tgt);
            total_nll += sc.nll;
            total_ans += 1;
            if (sc.exact) {
                tok_matches += 1;
            } else {
                all_exact = false;
            }
            if (j + 1 < tr.answer_len) {
                _ = try sess.stepForcedToken(tgt);
            }
        }
        if (all_exact and tr.answer_len > 0) full_matches += 1;
        total_lower_disp += sess.gpu_stats.lower_encoder_decode_dispatches;
        if (sess.gpu_stats.lower_encoder_decode_dispatches != 0) return error.LowerEncodersNotReleased;
    }

    const mean_nll = if (total_ans > 0) total_nll / @as(f64, @floatFromInt(total_ans)) else 0.0;
    const nt_f: f64 = @floatFromInt(trials.len);
    return .{
        .scale = scale_label,
        .arm = if (sparse_k > 0) "photon_recgen_k4_f32" else "photon_recgen_k0_f32",
        .model_name = model_name,
        .sparse_recall_k = sparse_k,
        .seq_len = seq_len,
        .target_depth_pct = depth_pct,
        .actual_depth_pct = sum_depth / nt_f,
        .trials = trials.len,
        .answer_tokens = total_ans,
        .min_distance = min_dist,
        .max_distance = max_dist,
        .mean_distance = @as(f64, @floatFromInt(sum_dist)) / nt_f,
        .routing_hit_rate = if (sparse_k > 0) @as(f64, @floatFromInt(routing_hits)) / nt_f else 0.0,
        .needle_nll = mean_nll,
        .needle_ppl = @exp(mean_nll),
        .tok_exact_acc = if (total_ans > 0) @as(f64, @floatFromInt(tok_matches)) / @as(f64, @floatFromInt(total_ans)) else 0.0,
        .full_exact_acc = @as(f64, @floatFromInt(full_matches)) / nt_f,
        .lower_encoder_decode_dispatches = total_lower_disp,
    };
}

fn evalPhotonMultiNeedle(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    weights: *const MetalPhotonWeights,
    scale_label: []const u8,
    model_name: []const u8,
    sparse_k: u32,
    seq_len: usize,
    trials: []const MultiNeedleTrial,
) !MultiNeedleRow {
    const meta_stride = try weights.config.cumStride(weights.config.num_levels);

    var total_nll: f64 = 0.0;
    var total_ans: usize = 0;
    var tok_matches: usize = 0;
    var f1_hits: usize = 0;
    var f2_hits: usize = 0;
    var any_hits: usize = 0;
    var both_hits: usize = 0;
    var f1_full: usize = 0;
    var f2_full: usize = 0;
    var both_full: usize = 0;
    var total_lower_disp: u64 = 0;

    for (trials) |tr| {
        var sess = try MetalSession.initWithKvPrecision(
            allocator,
            device,
            kernels,
            null,
            weights,
            .{
                .mode = .rec_gen,
                .max_context_tokens = seq_len + 16,
                .ignore_eos = true,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = sparse_k,
                .sampling = .{ .mode = .greedy },
            },
            .f32,
        );
        defer sess.deinit();

        try sess.prefill(tr.tokens[0..tr.answer1_start]);
        _ = sess.releaseLowerEncoders();

        const b1_s = tr.needle1_code_start / meta_stride;
        const b1_e = (tr.needle1_code_start + tr.needle1_code_len - 1) / meta_stride;
        const b2_s = tr.needle2_code_start / meta_stride;
        const b2_e = (tr.needle2_code_start + tr.needle2_code_len - 1) / meta_stride;

        const h1 = (sparse_k > 0) and blocksHitRange(sess.activeRecallBlocks(), b1_s, b1_e);

        var f1_ok = true;
        for (0..tr.answer1_len) |j| {
            const tgt = tr.tokens[tr.answer1_start + j];
            const sc = scoreLogits(try sess.nextLogits(), tgt);
            total_nll += sc.nll;
            total_ans += 1;
            if (sc.exact) tok_matches += 1 else f1_ok = false;
            _ = try sess.stepForcedToken(tgt);
        }

        const bridge_start = tr.answer1_start + tr.answer1_len;
        for (tr.tokens[bridge_start..tr.answer2_start]) |btok| {
            _ = try sess.stepForcedToken(btok);
        }

        const h2 = (sparse_k > 0) and blocksHitRange(sess.activeRecallBlocks(), b2_s, b2_e);

        var f2_ok = true;
        for (0..tr.answer2_len) |j| {
            const tgt = tr.tokens[tr.answer2_start + j];
            const sc = scoreLogits(try sess.nextLogits(), tgt);
            total_nll += sc.nll;
            total_ans += 1;
            if (sc.exact) tok_matches += 1 else f2_ok = false;
            if (j + 1 < tr.answer2_len) {
                _ = try sess.stepForcedToken(tgt);
            }
        }

        if (h1) f1_hits += 1;
        if (h2) f2_hits += 1;
        if (h1 or h2) any_hits += 1;
        if (h1 and h2) both_hits += 1;
        if (f1_ok) f1_full += 1;
        if (f2_ok) f2_full += 1;
        if (f1_ok and f2_ok) both_full += 1;
        total_lower_disp += sess.gpu_stats.lower_encoder_decode_dispatches;
        if (sess.gpu_stats.lower_encoder_decode_dispatches != 0) return error.LowerEncodersNotReleased;
    }

    const mean_nll = if (total_ans > 0) total_nll / @as(f64, @floatFromInt(total_ans)) else 0.0;
    const nt_f: f64 = @floatFromInt(trials.len);
    return .{
        .scale = scale_label,
        .arm = if (sparse_k > 0) "photon_recgen_k4_f32" else "photon_recgen_k0_f32",
        .model_name = model_name,
        .sparse_recall_k = sparse_k,
        .seq_len = seq_len,
        .trials = trials.len,
        .answer_tokens = total_ans,
        .fact1_hit_rate = @as(f64, @floatFromInt(f1_hits)) / nt_f,
        .fact2_hit_rate = @as(f64, @floatFromInt(f2_hits)) / nt_f,
        .any_hit_rate = @as(f64, @floatFromInt(any_hits)) / nt_f,
        .both_hit_rate = @as(f64, @floatFromInt(both_hits)) / nt_f,
        .needle_nll = mean_nll,
        .needle_ppl = @exp(mean_nll),
        .tok_exact_acc = if (total_ans > 0) @as(f64, @floatFromInt(tok_matches)) / @as(f64, @floatFromInt(total_ans)) else 0.0,
        .fact1_full_exact_acc = @as(f64, @floatFromInt(f1_full)) / nt_f,
        .fact2_full_exact_acc = @as(f64, @floatFromInt(f2_full)) / nt_f,
        .full_exact_acc = @as(f64, @floatFromInt(both_full)) / nt_f,
        .lower_encoder_decode_dispatches = total_lower_disp,
    };
}

fn summarizeNiahLength(cells: []const NiahCellRow) NiahLengthSummaryRow {
    std.debug.assert(cells.len > 0);
    const first = cells[0];
    var total_trials: usize = 0;
    var total_ans: usize = 0;
    var sum_nll: f64 = 0.0;
    var sum_tok_ok: f64 = 0.0;
    var sum_full_ok: f64 = 0.0;
    var sum_hits: f64 = 0.0;
    var total_lower: u64 = 0;
    const has_routing = first.routing_hit_rate != null;

    for (cells) |c| {
        const tf: f64 = @floatFromInt(c.trials);
        const af: f64 = @floatFromInt(c.answer_tokens);
        total_trials += c.trials;
        total_ans += c.answer_tokens;
        sum_nll += c.needle_nll * af;
        sum_tok_ok += c.tok_exact_acc * af;
        sum_full_ok += c.full_exact_acc * tf;
        if (c.routing_hit_rate) |hr| sum_hits += hr * tf;
        total_lower += c.lower_encoder_decode_dispatches;
    }

    const mean_nll = if (total_ans > 0) sum_nll / @as(f64, @floatFromInt(total_ans)) else 0.0;
    return .{
        .scale = first.scale,
        .arm = first.arm,
        .model_name = first.model_name,
        .sparse_recall_k = first.sparse_recall_k,
        .seq_len = first.seq_len,
        .trials = total_trials,
        .answer_tokens = total_ans,
        .routing_hit_rate = if (has_routing) sum_hits / @as(f64, @floatFromInt(total_trials)) else null,
        .needle_nll = mean_nll,
        .needle_ppl = @exp(mean_nll),
        .tok_exact_acc = if (total_ans > 0) sum_tok_ok / @as(f64, @floatFromInt(total_ans)) else 0.0,
        .full_exact_acc = sum_full_ok / @as(f64, @floatFromInt(total_trials)),
        .lower_encoder_decode_dispatches = total_lower,
    };
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options) !void {
    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();

    std.debug.print("=== Refract Tier 2A: Real 1K-8K Long-Context NIAH, Multi-Needle & Long-Doc PPL (Exact FP32) ===\n", .{});
    std.debug.print("device={s} apple_family=Apple{d} metal4={any} working_set={d} MiB\n", .{
        device.info.name(),
        device.info.highest_apple_family,
        device.info.supports_metal4,
        device.info.recommended_max_working_set_size / (1024 * 1024),
    });
    std.debug.print("optimize={s} metal_std={s} zig={s} scale={s} trials_per_cell={d} multi_trials={d}\n", .{
        @tagName(builtin.mode),
        build_options.metal_std,
        builtin.zig_version_string,
        opts.scale_filter,
        opts.trials_per_cell,
        opts.multi_trials,
    });

    const num_threads = conversion.teacher.defaultThreadCount(16);
    const active_niah_lengths: []const usize = if (opts.include_16k) &NIAH_LENGTHS_16K else &NIAH_LENGTHS;
    const active_ppl_lengths: []const usize = if (opts.include_16k) &PPL_LENGTHS_16K else &PPL_LENGTHS;
    const max_ppl_len: usize = if (opts.include_16k) 16384 else 4096;

    var niah_cells: std.ArrayList(NiahCellRow) = .empty;
    defer niah_cells.deinit(allocator);
    var niah_summaries: std.ArrayList(NiahLengthSummaryRow) = .empty;
    defer niah_summaries.deinit(allocator);
    var multi_rows: std.ArrayList(MultiNeedleRow) = .empty;
    defer multi_rows.deinit(allocator);
    var ppl_rows: std.ArrayList(LongDocPplRow) = .empty;
    defer ppl_rows.deinit(allocator);
    var last_val_tokens_loaded: usize = 0;

    for (ALL_SCALES) |spec| {
        if (!scaleSelected(opts.scale_filter, spec)) continue;
        const photon_ckpt_path = opts.photon_ckpt_override orelse spec.photon_ckpt;
        const photon_label = opts.label_override orelse spec.photon_name;

        std.debug.print("================ Scale {s}: {s} vs {s} ================\n", .{
            spec.label,
            spec.vanilla_name,
            photon_label,
        });

        var scale_hf_dir = try std.Io.Dir.cwd().openDir(io, spec.hf_dir, .{});
        defer scale_hf_dir.close(io);
        var scale_tok = try model.BpeTokenizer.openFile(allocator, scale_hf_dir, io, "tokenizer.json");
        defer scale_tok.deinit();

        const val_tokens = try conversion.loadWikiTextSplitParallel(allocator, io, VAL_CORPUS_DIR, "val_", &scale_tok, num_threads);
        defer allocator.free(val_tokens);
        last_val_tokens_loaded = val_tokens.len;
        std.debug.print("Loaded held-out WikiText-2 validation split ({s}, vocab={d}): {d} tokens\n\n", .{
            VAL_CORPUS_DIR,
            scale_tok.vocabSize(),
            val_tokens.len,
        });

        const unified_tok = model.Tokenizer{ .bpe = scale_tok };

        // Build deterministic NIAH grid (lengths x 5 depths) so Vanilla and PHOTON see identical trials!
        const num_cells = active_niah_lengths.len * NIAH_DEPTHS.len;
        const niah_grid = try allocator.alloc(conversion.metal_distill.NiahTrialSet, num_cells);
        var niah_grid_init: usize = 0;
        defer {
            for (niah_grid[0..niah_grid_init]) |*ns| ns.deinit();
            allocator.free(niah_grid);
        }
        if (!opts.skip_niah) {
            for (active_niah_lengths, 0..) |seq_len, li| {
                for (NIAH_DEPTHS, 0..) |depth_pct, di| {
                    const cell_idx = li * NIAH_DEPTHS.len + di;
                    const cell_seed = NIAH_SEED_BASE + @as(u64, @intCast(seq_len)) * 1000 + @as(u64, @intCast(depth_pct));
                    niah_grid[cell_idx] = try conversion.metal_distill.buildNiahDepthTrials(
                        allocator,
                        &unified_tok,
                        val_tokens,
                        seq_len,
                        depth_pct,
                        opts.trials_per_cell,
                        128,
                        16,
                        cell_seed,
                        true,
                    );
                    niah_grid_init += 1;
                }
            }
        }

        // Build deterministic Multi-Needle sets (2K & 4K).
        var multi_sets: [MULTI_LENGTHS.len]conversion.metal_distill.MultiNeedleTrialSet = undefined;
        var multi_init: usize = 0;
        defer {
            for (multi_sets[0..multi_init]) |*ms| ms.deinit();
        }
        if (!opts.skip_multi) {
            for (MULTI_LENGTHS, 0..) |seq_len, mi| {
                const seed = MULTI_SEED_BASE + @as(u64, @intCast(seq_len));
                multi_sets[mi] = try conversion.metal_distill.buildMultiNeedleTrials(
                    allocator,
                    &unified_tok,
                    val_tokens,
                    seq_len,
                    opts.multi_trials,
                    128,
                    16,
                    seed,
                    true,
                );
                multi_init += 1;
            }
        }

        // Build contiguous Long-Doc PPL windows on the exact same 16,384-token held-out span.
        const ppl_span = val_tokens[0..@min(PPL_TOTAL_TOKENS, val_tokens.len)];
        const ppl_windows = try allocator.alloc([]const []const u32, active_ppl_lengths.len);
        var ppl_init: usize = 0;
        defer {
            for (ppl_windows[0..ppl_init]) |ws| allocator.free(ws);
            allocator.free(ppl_windows);
        }
        if (!opts.skip_ppl) {
            for (active_ppl_lengths, 0..) |seq_len, pi| {
                ppl_windows[pi] = try conversion.buildPackedWindows(allocator, ppl_span, seq_len, seq_len, 0);
                ppl_init += 1;
            }
        }

        // ---------------------------------------------------------------
        // 1. Vanilla Teacher (Exact FP32)
        // ---------------------------------------------------------------
        if (!opts.skip_vanilla) {
            const live_before = device.accounting.live_buffer_count;
            {
                var vw = try VanillaMetalWeights.uploadFromDir(allocator, io, &device, spec.hf_dir, .f32);
                defer vw.deinit();

                if (!opts.skip_niah) {
                    std.debug.print("  [Vanilla {s} NIAH Grid (Exact FP32)]\n", .{spec.vanilla_name});
                    for (active_niah_lengths, 0..) |seq_len, li| {
                        const start_idx = niah_cells.items.len;
                        for (NIAH_DEPTHS, 0..) |depth_pct, di| {
                            const cell_idx = li * NIAH_DEPTHS.len + di;
                            const row = try evalVanillaNiahCell(
                                allocator,
                                &device,
                                &kernels,
                                &vw,
                                spec,
                                seq_len,
                                depth_pct,
                                niah_grid[cell_idx].trials,
                            );
                            try niah_cells.append(allocator, row);
                        }
                        const sum_row = summarizeNiahLength(niah_cells.items[start_idx..]);
                        try niah_summaries.append(allocator, sum_row);
                        std.debug.print("    len={d:5}: ppl={d:7.3} tok_exact={d:5.1}% full_exact={d:5.1}% | depths(10/30/50/70/90 full%): {d:4.0}/{d:4.0}/{d:4.0}/{d:4.0}/{d:4.0}\n", .{
                            seq_len,
                            sum_row.needle_ppl,
                            sum_row.tok_exact_acc * 100.0,
                            sum_row.full_exact_acc * 100.0,
                            niah_cells.items[start_idx + 0].full_exact_acc * 100.0,
                            niah_cells.items[start_idx + 1].full_exact_acc * 100.0,
                            niah_cells.items[start_idx + 2].full_exact_acc * 100.0,
                            niah_cells.items[start_idx + 3].full_exact_acc * 100.0,
                            niah_cells.items[start_idx + 4].full_exact_acc * 100.0,
                        });
                    }
                }

                if (!opts.skip_multi) {
                    std.debug.print("  [Vanilla {s} 2-Fact Multi-Needle (Exact FP32)]\n", .{spec.vanilla_name});
                    for (MULTI_LENGTHS, 0..) |seq_len, mi| {
                        const row = try evalVanillaMultiNeedle(allocator, &device, &kernels, &vw, spec, seq_len, multi_sets[mi].trials);
                        try multi_rows.append(allocator, row);
                        std.debug.print("    len={d:4}: ppl={d:7.3} tok_exact={d:5.1}% f1_full={d:5.1}% f2_full={d:5.1}% both_full={d:5.1}%\n", .{
                            seq_len,
                            row.needle_ppl,
                            row.tok_exact_acc * 100.0,
                            row.fact1_full_exact_acc * 100.0,
                            row.fact2_full_exact_acc * 100.0,
                            row.full_exact_acc * 100.0,
                        });
                    }
                }

                if (!opts.skip_ppl) {
                    std.debug.print("  [Vanilla {s} Long-Doc PPL (Exact FP32, {d} tok span)]\n", .{ spec.vanilla_name, ppl_span.len });
                    var ppl_sess = try VanillaMetalSession.init(allocator, &device, &kernels, null, &vw, max_ppl_len, .f32, .{ .mode = .greedy });
                    defer ppl_sess.deinit();
                    for (active_ppl_lengths, 0..) |seq_len, pi| {
                        const res = try ppl_sess.evalWindowsPplMetal(ppl_windows[pi]);
                        const prow = LongDocPplRow{
                            .scale = spec.label,
                            .arm = "vanilla_f32",
                            .model_name = spec.vanilla_name,
                            .sparse_recall_k = 0,
                            .seq_len = seq_len,
                            .num_windows = ppl_windows[pi].len,
                            .total_targets = res.total_targets,
                            .token_nll = res.token_nll,
                            .perplexity = res.perplexity,
                        };
                        try ppl_rows.append(allocator, prow);
                        std.debug.print("    T={d:5} ({d:2} win, {d:5} tgt): nll={d:.4} ppl={d:.3}\n", .{
                            seq_len,
                            prow.num_windows,
                            prow.total_targets,
                            prow.token_nll,
                            prow.perplexity,
                        });
                    }
                }
            }
            if (device.accounting.live_buffer_count != live_before) return error.BufferLeakDetected;
        }

        // ---------------------------------------------------------------
        // 2. SmolPHOTON (K=4 & K=0, Exact FP32, RecGen + Lower Release)
        // ---------------------------------------------------------------
        if (!opts.skip_photon) {
            const live_before = device.accounting.live_buffer_count;
            {
                var reader = try model.CheckpointReader.openFile(allocator, std.Io.Dir.cwd(), io, photon_ckpt_path);
                defer reader.deinit();

                // 2a. NIAH + Multi-Needle via MetalSession FP32 RecGen + releaseLowerEncoders()
                if (!opts.skip_niah or !opts.skip_multi) {
                    var pw = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{ .precision = .f32 });
                    defer pw.deinit();

                    for ([_]u32{ 4, 0 }) |k_val| {
                        if (!opts.skip_niah) {
                            std.debug.print("  [{s} K={d} NIAH Grid (FP32 RecGen + lower release)]\n", .{ photon_label, k_val });
                            for (active_niah_lengths, 0..) |seq_len, li| {
                                const start_idx = niah_cells.items.len;
                                for (NIAH_DEPTHS, 0..) |depth_pct, di| {
                                    const cell_idx = li * NIAH_DEPTHS.len + di;
                                    const row = try evalPhotonNiahCell(
                                        allocator,
                                        &device,
                                        &kernels,
                                        &pw,
                                        spec.label,
                                        photon_label,
                                        k_val,
                                        seq_len,
                                        depth_pct,
                                        niah_grid[cell_idx].trials,
                                    );
                                    try niah_cells.append(allocator, row);
                                }
                                const sum_row = summarizeNiahLength(niah_cells.items[start_idx..]);
                                try niah_summaries.append(allocator, sum_row);
                                std.debug.print("    len={d:5}: hit={d:5.1}% ppl={d:7.3} tok_exact={d:5.1}% full_exact={d:5.1}% lower_disp={d} | depths(10/30/50/70/90 full%): {d:4.0}/{d:4.0}/{d:4.0}/{d:4.0}/{d:4.0}\n", .{
                                    seq_len,
                                    (sum_row.routing_hit_rate orelse 0.0) * 100.0,
                                    sum_row.needle_ppl,
                                    sum_row.tok_exact_acc * 100.0,
                                    sum_row.full_exact_acc * 100.0,
                                    sum_row.lower_encoder_decode_dispatches,
                                    niah_cells.items[start_idx + 0].full_exact_acc * 100.0,
                                    niah_cells.items[start_idx + 1].full_exact_acc * 100.0,
                                    niah_cells.items[start_idx + 2].full_exact_acc * 100.0,
                                    niah_cells.items[start_idx + 3].full_exact_acc * 100.0,
                                    niah_cells.items[start_idx + 4].full_exact_acc * 100.0,
                                });
                            }
                        }

                        if (!opts.skip_multi) {
                            std.debug.print("  [{s} K={d} 2-Fact Multi-Needle (FP32 RecGen + lower release)]\n", .{ photon_label, k_val });
                            for (MULTI_LENGTHS, 0..) |seq_len, mi| {
                                const row = try evalPhotonMultiNeedle(
                                    allocator,
                                    &device,
                                    &kernels,
                                    &pw,
                                    spec.label,
                                    photon_label,
                                    k_val,
                                    seq_len,
                                    multi_sets[mi].trials,
                                );
                                try multi_rows.append(allocator, row);
                                std.debug.print("    len={d:4}: f1_hit={d:5.1}% f2_hit={d:5.1}% both_hit={d:5.1}% ppl={d:7.3} tok_exact={d:5.1}% both_full={d:5.1}% lower_disp={d}\n", .{
                                    seq_len,
                                    (row.fact1_hit_rate orelse 0.0) * 100.0,
                                    (row.fact2_hit_rate orelse 0.0) * 100.0,
                                    (row.both_hit_rate orelse 0.0) * 100.0,
                                    row.needle_ppl,
                                    row.tok_exact_acc * 100.0,
                                    row.full_exact_acc * 100.0,
                                    row.lower_encoder_decode_dispatches,
                                });
                            }
                        }
                    }
                }

                // 2b. Long-Document Perplexity (T = 1024..4096 [..16384]) via exact FP32 MetalDistillEngine
                if (!opts.skip_ppl) {
                    var loaded_w = try refract.generation.weights_io.loadWeightsFromReader(allocator, &reader);
                    defer loaded_w.deinit();

                    var eval_eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
                        allocator,
                        &device,
                        &train_kernels,
                        &kernels,
                        null,
                        loaded_w.weights.config,
                        .f32,
                    );
                    defer eval_eng.deinit();
                    try eval_eng.uploadWeights(&loaded_w.weights);

                    const loss_cfg = photon.LossConfig{ .alpha = 0.25, .stop_grad_target = true };
                    for ([_]u32{ 4, 0 }) |k_val| {
                        std.debug.print("  [{s} K={d} Long-Doc PPL (Exact FP32, {d} tok span)]\n", .{ photon_label, k_val, ppl_span.len });
                        for (active_ppl_lengths, 0..) |seq_len, pi| {
                            const res = try eval_eng.evalWindowsMetalWithRecall(ppl_windows[pi], loss_cfg, 1, false, k_val);
                            const prow = LongDocPplRow{
                                .scale = spec.label,
                                .arm = if (k_val > 0) "photon_k4_f32" else "photon_k0_f32",
                                .model_name = photon_label,
                                .sparse_recall_k = k_val,
                                .seq_len = seq_len,
                                .num_windows = ppl_windows[pi].len,
                                .total_targets = res.total_targets,
                                .token_nll = res.token_nll,
                                .perplexity = res.perplexity,
                            };
                            try ppl_rows.append(allocator, prow);
                            std.debug.print("    T={d:5} ({d:2} win, {d:5} tgt): nll={d:.4} ppl={d:.3}\n", .{
                                seq_len,
                                prow.num_windows,
                                prow.total_targets,
                                prow.token_nll,
                                prow.perplexity,
                            });
                        }
                    }
                }
            }
            if (device.accounting.live_buffer_count != live_before) return error.BufferLeakDetected;
        }
    }

    if (device.accounting.live_buffer_count != 0) {
        std.debug.print("FATAL: live_buffer_count = {d} != 0 at teardown!\n", .{device.accounting.live_buffer_count});
        return error.BufferLeakDetected;
    }
    std.debug.print("\nTeardown verified: live_buffer_count = {d}\n", .{device.accounting.live_buffer_count});

    if (opts.json_out_path) |path| {
        const payload = JsonPayload{
            .benchmark_kind = "m5_max_longctx_niah_tier2",
            .is_synthetic_fixture = false,
            .refract_version = build_options.refract_version,
            .metal_std = build_options.metal_std,
            .optimize_mode = @tagName(builtin.mode),
            .zig_version = builtin.zig_version_string,
            .device_name = device.info.name(),
            .highest_apple_family = device.info.highest_apple_family,
            .val_corpus_dir = VAL_CORPUS_DIR,
            .val_tokens_loaded = last_val_tokens_loaded,
            .niah_seed_base = NIAH_SEED_BASE,
            .multi_seed_base = MULTI_SEED_BASE,
            .trials_per_cell = opts.trials_per_cell,
            .multi_trials = opts.multi_trials,
            .niah_cells = niah_cells.items,
            .niah_length_summary = niah_summaries.items,
            .multi_needle = multi_rows.items,
            .long_doc_ppl = ppl_rows.items,
            .live_buffers_at_teardown = device.accounting.live_buffer_count,
        };

        const json_bytes = try std.json.Stringify.valueAlloc(allocator, payload, .{ .whitespace = .indent_2 });
        defer allocator.free(json_bytes);

        if (std.fs.path.dirname(path)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json_bytes });
        std.debug.print("Wrote JSON results to {s} ({d} bytes).\n", .{ path, json_bytes.len });
    }
}
