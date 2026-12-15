const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const teacher = @import("teacher.zig");
const calibrate = @import("calibrate.zig");
const wsp = @import("wsp.zig");
const awsp = @import("analytical_wsp.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const StreamingSafetensors = wsp.StreamingSafetensors;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

pub fn hashTokenSliceHex(tokens: []const u32) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    const bytes = std.mem.sliceAsBytes(tokens);
    hasher.update(bytes);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    var hex: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        hex[i * 2] = digits[b >> 4];
        hex[i * 2 + 1] = digits[b & 0x0f];
    }
    return hex;
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn loadTokenFilesSubset(
    allocator: std.mem.Allocator,
    io: Io,
    corpus_dir: []const u8,
    filenames: []const []const u8,
    bpe: *const model.BpeTokenizer,
) ![]u32 {
    var dir = try Io.Dir.cwd().openDir(io, corpus_dir, .{});
    defer dir.close(io);

    var all_tokens: std.ArrayList(u32) = .empty;
    errdefer all_tokens.deinit(allocator);

    for (filenames) |fname| {
        const bytes = try dir.readFileAlloc(io, fname, allocator, .unlimited);
        defer allocator.free(bytes);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidCorpusJson,
        };
        const rows_val = root.get("rows") orelse return error.InvalidCorpusJson;
        const rows_arr = switch (rows_val) {
            .array => |a| a,
            else => return error.InvalidCorpusJson,
        };
        for (rows_arr.items) |item| {
            const item_obj = switch (item) {
                .object => |o| o,
                else => continue,
            };
            const row_val = item_obj.get("row") orelse continue;
            const row_obj = switch (row_val) {
                .object => |o| o,
                else => continue,
            };
            const text_val = row_obj.get("text") orelse continue;
            const text = switch (text_val) {
                .string => |s| s,
                else => continue,
            };
            const trimmed = std.mem.trim(u8, text, " \t\r\n");
            if (trimmed.len == 0) continue;
            const ids = try bpe.encode(allocator, text);
            defer allocator.free(ids);
            try all_tokens.appendSlice(allocator, ids);
        }
    }
    if (all_tokens.items.len < 2) return error.EmptyCorpus;
    return all_tokens.toOwnedSlice(allocator);
}

/// Strictly disjoint 3-way corpus partitions (Calibration / Validation / Untouched Test)
/// with exact SHA-256 content hashes and zero file overlap.
pub const DisjointCorpusPartitions = struct {
    allocator: std.mem.Allocator,
    cal_tokens: []u32,
    val_tokens: []u32,
    test_tokens: []u32,
    cal_windows: [][]const u32,
    val_windows: [][]const u32,
    test_windows: [][]const u32,
    cal_hash: [64]u8,
    val_hash: [64]u8,
    test_hash: [64]u8,
    cal_file_count: usize,
    val_file_count: usize,
    test_file_count: usize,

    pub fn deinit(self: *DisjointCorpusPartitions) void {
        self.allocator.free(self.cal_windows);
        self.allocator.free(self.val_windows);
        self.allocator.free(self.test_windows);
        self.allocator.free(self.cal_tokens);
        self.allocator.free(self.val_tokens);
        self.allocator.free(self.test_tokens);
    }
};

/// Loads strictly disjoint `train*.json` (calibration), first half of `val*.json` (validation),
/// and second half of `val*.json` (untouched test) from `corpus_dir`.
pub fn loadDisjointPartitions(
    allocator: std.mem.Allocator,
    io: Io,
    corpus_dir: []const u8,
    bpe: *const model.BpeTokenizer,
    seq_len: usize,
    max_cal_windows: usize,
    max_val_windows: usize,
    max_test_windows: usize,
) !DisjointCorpusPartitions {
    var dir = try Io.Dir.cwd().openDir(io, corpus_dir, .{ .iterate = true });
    defer dir.close(io);

    var train_files: std.ArrayList([]u8) = .empty;
    defer {
        for (train_files.items) |f| allocator.free(f);
        train_files.deinit(allocator);
    }
    var val_all_files: std.ArrayList([]u8) = .empty;
    defer {
        for (val_all_files.items) |f| allocator.free(f);
        val_all_files.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;
        if (std.mem.startsWith(u8, entry.name, "train")) {
            try train_files.append(allocator, try allocator.dupe(u8, entry.name));
        } else if (std.mem.startsWith(u8, entry.name, "val")) {
            try val_all_files.append(allocator, try allocator.dupe(u8, entry.name));
        }
    }
    if (train_files.items.len == 0 or val_all_files.items.len < 2) return error.EmptyCorpus;

    std.mem.sort([]u8, train_files.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return strLessThan({}, a, b);
        }
    }.cmp);
    std.mem.sort([]u8, val_all_files.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return strLessThan({}, a, b);
        }
    }.cmp);

    // Split `val*.json` strictly in half: first half = Validation, second half = Untouched Test.
    const val_split = val_all_files.items.len / 2;
    const val_names = val_all_files.items[0..val_split];
    const test_names = val_all_files.items[val_split..];

    // Assert zero overlap across all 3 file sets
    for (val_names) |vn| {
        for (test_names) |tn| std.debug.assert(!std.mem.eql(u8, vn, tn));
        for (train_files.items) |cn| std.debug.assert(!std.mem.eql(u8, vn, cn));
    }
    for (test_names) |tn| {
        for (train_files.items) |cn| std.debug.assert(!std.mem.eql(u8, tn, cn));
    }

    // Load calibration tokens (limit files read if we already have plenty of tokens for fast startup)
    const cal_tokens = try calibrate.loadWikiTextSplitParallel(allocator, io, corpus_dir, "train", bpe, 8);
    errdefer allocator.free(cal_tokens);
    const val_tokens = try loadTokenFilesSubset(allocator, io, corpus_dir, val_names, bpe);
    errdefer allocator.free(val_tokens);
    const test_tokens = try loadTokenFilesSubset(allocator, io, corpus_dir, test_names, bpe);
    errdefer allocator.free(test_tokens);

    const cal_windows = try calibrate.buildPackedWindows(allocator, cal_tokens, seq_len, seq_len, max_cal_windows);
    errdefer allocator.free(cal_windows);
    const val_windows = try calibrate.buildPackedWindows(allocator, val_tokens, seq_len, seq_len, max_val_windows);
    errdefer allocator.free(val_windows);
    const test_windows = try calibrate.buildPackedWindows(allocator, test_tokens, seq_len, seq_len, max_test_windows);
    errdefer allocator.free(test_windows);

    return .{
        .allocator = allocator,
        .cal_tokens = cal_tokens,
        .val_tokens = val_tokens,
        .test_tokens = test_tokens,
        .cal_windows = cal_windows,
        .val_windows = val_windows,
        .test_windows = test_windows,
        .cal_hash = hashTokenSliceHex(cal_tokens),
        .val_hash = hashTokenSliceHex(val_tokens),
        .test_hash = hashTokenSliceHex(test_tokens),
        .cal_file_count = train_files.items.len,
        .val_file_count = val_names.len,
        .test_file_count = test_names.len,
    };
}

/// Loads packed long-context windows from an arbitrary HF-JSON corpus directory (e.g. `fineweb-edu-qwen38`).
pub fn loadLongContextCorpusWindows(
    allocator: std.mem.Allocator,
    io: Io,
    corpus_dir: []const u8,
    file_prefix: []const u8,
    max_files: usize,
    bpe: *const model.BpeTokenizer,
    seq_len: usize,
    max_windows: usize,
) !struct { tokens: []u32, windows: [][]const u32, hash: [64]u8, files_used: usize } {
    var dir = try Io.Dir.cwd().openDir(io, corpus_dir, .{ .iterate = true });
    defer dir.close(io);

    var files: std.ArrayList([]u8) = .empty;
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.startsWith(u8, entry.name, file_prefix)) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;
        try files.append(allocator, try allocator.dupe(u8, entry.name));
    }
    if (files.items.len == 0) return error.EmptyCorpus;
    std.mem.sort([]u8, files.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return strLessThan({}, a, b);
        }
    }.cmp);

    const take = @min(files.items.len, max_files);
    const toks = try loadTokenFilesSubset(allocator, io, corpus_dir, files.items[0..take], bpe);
    errdefer allocator.free(toks);
    const wins = try calibrate.buildPackedWindows(allocator, toks, seq_len, seq_len, max_windows);
    return .{
        .tokens = toks,
        .windows = wins,
        .hash = hashTokenSliceHex(toks),
        .files_used = take,
    };
}

// ---------------------------------------------------------------------------
// Per-Window Variance & Deterministic Paired Bootstrap 95% CI (P2-G1)
// ---------------------------------------------------------------------------

pub const PairedBootstrapReport = struct {
    n_windows: usize,
    ref_mean_nll: f64,
    cand_mean_nll: f64,
    ref_ppl: f64,
    cand_ppl: f64,
    delta_nll_mean: f64,
    delta_nll_se: f64,
    rel_ppl_delta: f64,
    rel_ppl_ci95_low: f64,
    rel_ppl_ci95_high: f64,
};

pub fn computePairedBootstrapDelta(
    allocator: std.mem.Allocator,
    ref_win_nll: []const f64,
    cand_win_nll: []const f64,
    seed: u64,
    n_boot: usize,
) !PairedBootstrapReport {
    std.debug.assert(ref_win_nll.len == cand_win_nll.len and ref_win_nll.len > 0);
    const n = ref_win_nll.len;
    var ref_sum: f64 = 0.0;
    var cand_sum: f64 = 0.0;
    var diff_sum: f64 = 0.0;
    for (0..n) |i| {
        ref_sum += ref_win_nll[i];
        cand_sum += cand_win_nll[i];
        diff_sum += cand_win_nll[i] - ref_win_nll[i];
    }
    const nf: f64 = @floatFromInt(n);
    const ref_m = ref_sum / nf;
    const cand_m = cand_sum / nf;
    const diff_m = diff_sum / nf;
    var var_sum: f64 = 0.0;
    for (0..n) |i| {
        const d = (cand_win_nll[i] - ref_win_nll[i]) - diff_m;
        var_sum += d * d;
    }
    const se = if (n > 1) @sqrt(var_sum / (@as(f64, @floatFromInt(n - 1)) * nf)) else 0.0;

    const samples = try allocator.alloc(f64, @max(n_boot, 1));
    defer allocator.free(samples);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (0..samples.len) |bi| {
        var br: f64 = 0.0;
        var bc: f64 = 0.0;
        for (0..n) |_| {
            const idx = rnd.uintLessThan(usize, n);
            br += ref_win_nll[idx];
            bc += cand_win_nll[idx];
        }
        const rp = @exp(br / nf);
        const cp = @exp(bc / nf);
        samples[bi] = (cp / @max(rp, 1e-12)) - 1.0;
    }
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const lo_idx = (samples.len * 25) / 1000;
    const hi_idx = @min(samples.len - 1, (samples.len * 975) / 1000);
    const ref_ppl = @exp(ref_m);
    const cand_ppl = @exp(cand_m);
    return .{
        .n_windows = n,
        .ref_mean_nll = ref_m,
        .cand_mean_nll = cand_m,
        .ref_ppl = ref_ppl,
        .cand_ppl = cand_ppl,
        .delta_nll_mean = diff_m,
        .delta_nll_se = se,
        .rel_ppl_delta = (cand_ppl / @max(ref_ppl, 1e-12)) - 1.0,
        .rel_ppl_ci95_low = samples[lo_idx],
        .rel_ppl_ci95_high = samples[hi_idx],
    };
}

// ---------------------------------------------------------------------------
// Memory-Bounded Streamed Exact KL & Top-1/Top-5 Overlap (P2-G1, 0.8B & 27B)
// ---------------------------------------------------------------------------

pub const StreamedKlMetrics = struct {
    positions: usize,
    mean_kl: f64,
    max_kl: f64,
    top1_overlap: f64,
    top5_overlap: f64,
    ref_nll: f64,
    cand_nll: f64,
    ref_ppl: f64,
    cand_ppl: f64,
    rel_ppl_delta: f64,
};

/// Computes exact FP64 `D_KL(p_ref || p_cand)`, top-1/top-5 overlap, and matched NLL/PPL
/// via two vocab-chunked streaming passes over `lm_head`, avoiding `[N, 248320]` materialization!
/// When `max_positions > 0` and `targets.len > max_positions`, deterministically strides across
/// all windows so every window is represented while bounding CPU vocab-sweep time on V=248K.
pub fn computeStreamedKlAndOverlap(
    allocator: std.mem.Allocator,
    stream: *const StreamingSafetensors,
    lm_name: []const u8,
    ref_h_all: []const f32, // [n_all, d_model]
    cand_h_all: []const f32, // [n_all, d_model]
    targets_all: []const u32, // [n_all]
    d_model: usize,
    vocab_size: usize,
    max_positions: usize,
) !StreamedKlMetrics {
    const n_all = targets_all.len;
    std.debug.assert(ref_h_all.len == n_all * d_model and cand_h_all.len == n_all * d_model);
    if (n_all == 0) {
        return .{
            .positions = 0,
            .mean_kl = 0,
            .max_kl = 0,
            .top1_overlap = 1,
            .top5_overlap = 1,
            .ref_nll = 0,
            .cand_nll = 0,
            .ref_ppl = 1,
            .cand_ppl = 1,
            .rel_ppl_delta = 0,
        };
    }

    const stride: usize = if (max_positions > 0 and n_all > max_positions) (n_all + max_positions - 1) / max_positions else 1;
    const n_pos: usize = (n_all + stride - 1) / stride;
    const ref_h = try allocator.alloc(f32, n_pos * d_model);
    defer allocator.free(ref_h);
    const cand_h = try allocator.alloc(f32, n_pos * d_model);
    defer allocator.free(cand_h);
    const targets = try allocator.alloc(u32, n_pos);
    defer allocator.free(targets);
    for (0..n_pos) |r| {
        const src_r = r * stride;
        @memcpy(ref_h[r * d_model ..][0..d_model], ref_h_all[src_r * d_model ..][0..d_model]);
        @memcpy(cand_h[r * d_model ..][0..d_model], cand_h_all[src_r * d_model ..][0..d_model]);
        targets[r] = targets_all[src_r];
    }

    const v_chunk: usize = 4096;
    const w_chunk = try allocator.alloc(f32, v_chunk * d_model);
    defer allocator.free(w_chunk);
    const ref_logits_c = try allocator.alloc(f32, n_pos * v_chunk);
    defer allocator.free(ref_logits_c);
    const cand_logits_c = try allocator.alloc(f32, n_pos * v_chunk);
    defer allocator.free(cand_logits_c);

    const ref_max = try allocator.alloc(f64, n_pos);
    defer allocator.free(ref_max);
    @memset(ref_max, -std.math.inf(f64));
    const ref_se = try allocator.alloc(f64, n_pos);
    defer allocator.free(ref_se);
    @memset(ref_se, 0.0);
    const ref_tgt = try allocator.alloc(f64, n_pos);
    defer allocator.free(ref_tgt);
    @memset(ref_tgt, 0.0);

    const cand_max = try allocator.alloc(f64, n_pos);
    defer allocator.free(cand_max);
    @memset(cand_max, -std.math.inf(f64));
    const cand_se = try allocator.alloc(f64, n_pos);
    defer allocator.free(cand_se);
    @memset(cand_se, 0.0);
    const cand_tgt = try allocator.alloc(f64, n_pos);
    defer allocator.free(cand_tgt);
    @memset(cand_tgt, 0.0);

    const argmax_cand = try allocator.alloc(usize, n_pos);
    defer allocator.free(argmax_cand);
    @memset(argmax_cand, 0);
    const top5_ref_idx = try allocator.alloc([5]usize, n_pos);
    defer allocator.free(top5_ref_idx);
    const top5_ref_val = try allocator.alloc([5]f64, n_pos);
    defer allocator.free(top5_ref_val);
    for (0..n_pos) |r| {
        top5_ref_idx[r] = @splat(0);
        top5_ref_val[r] = @splat(-std.math.inf(f64));
    }

    // Pass 1: exact online LSE, target logits, candidate argmax, and reference top-5
    var v_off: usize = 0;
    while (v_off < vocab_size) {
        const v_take = @min(v_chunk, vocab_size - v_off);
        try stream.readTensorSliceAsF32(lm_name, v_off * d_model, w_chunk[0 .. v_take * d_model]);
        teacher.linearForwardParallel(ref_h, w_chunk[0 .. v_take * d_model], null, n_pos, d_model, v_take, ref_logits_c[0 .. n_pos * v_take], 8);
        teacher.linearForwardParallel(cand_h, w_chunk[0 .. v_take * d_model], null, n_pos, d_model, v_take, cand_logits_c[0 .. n_pos * v_take], 8);

        for (0..n_pos) |r| {
            const rl = ref_logits_c[r * v_take ..][0..v_take];
            const cl = cand_logits_c[r * v_take ..][0..v_take];
            var cm_r: f64 = -std.math.inf(f64);
            var cm_c: f64 = -std.math.inf(f64);
            var best_c_local: usize = 0;
            for (0..v_take) |vi| {
                const rv: f64 = rl[vi];
                const cv: f64 = cl[vi];
                if (rv > cm_r) cm_r = rv;
                if (cv > cm_c) {
                    cm_c = cv;
                    best_c_local = vi;
                }
                if (rv > top5_ref_val[r][4]) {
                    var k: usize = 4;
                    while (k > 0 and rv > top5_ref_val[r][k - 1]) : (k -= 1) {
                        top5_ref_val[r][k] = top5_ref_val[r][k - 1];
                        top5_ref_idx[r][k] = top5_ref_idx[r][k - 1];
                    }
                    top5_ref_val[r][k] = rv;
                    top5_ref_idx[r][k] = v_off + vi;
                }
            }
            if (cm_c > cand_max[r]) argmax_cand[r] = v_off + best_c_local;

            var cse_r: f64 = 0.0;
            var cse_c: f64 = 0.0;
            for (0..v_take) |vi| {
                cse_r += @exp(@as(f64, rl[vi]) - cm_r);
                cse_c += @exp(@as(f64, cl[vi]) - cm_c);
            }
            const mr_new = @max(ref_max[r], cm_r);
            const old_r = if (ref_se[r] > 0.0) ref_se[r] * @exp(ref_max[r] - mr_new) else 0.0;
            ref_se[r] = old_r + cse_r * @exp(cm_r - mr_new);
            ref_max[r] = mr_new;

            const mc_new = @max(cand_max[r], cm_c);
            const old_c = if (cand_se[r] > 0.0) cand_se[r] * @exp(cand_max[r] - mc_new) else 0.0;
            cand_se[r] = old_c + cse_c * @exp(cm_c - mc_new);
            cand_max[r] = mc_new;

            const tgt: usize = @intCast(targets[r]);
            if (tgt >= v_off and tgt < v_off + v_take) {
                ref_tgt[r] = rl[tgt - v_off];
                cand_tgt[r] = cl[tgt - v_off];
            }
        }
        v_off += v_take;
    }

    const ref_lse = try allocator.alloc(f64, n_pos);
    defer allocator.free(ref_lse);
    const cand_lse = try allocator.alloc(f64, n_pos);
    defer allocator.free(cand_lse);
    var ref_nll_sum: f64 = 0.0;
    var cand_nll_sum: f64 = 0.0;
    var top1_hits: usize = 0;
    var top5_hits: usize = 0;

    for (0..n_pos) |r| {
        ref_lse[r] = ref_max[r] + @log(ref_se[r]);
        cand_lse[r] = cand_max[r] + @log(cand_se[r]);
        ref_nll_sum += -(ref_tgt[r] - ref_lse[r]);
        cand_nll_sum += -(cand_tgt[r] - cand_lse[r]);
        if (argmax_cand[r] == top5_ref_idx[r][0]) top1_hits += 1;
        for (top5_ref_idx[r]) |ti| {
            if (ti == argmax_cand[r]) {
                top5_hits += 1;
                break;
            }
        }
    }

    // Pass 2: exact FP64 KL(p_ref || p_cand)
    const kl_rows = try allocator.alloc(f64, n_pos);
    defer allocator.free(kl_rows);
    @memset(kl_rows, 0.0);

    v_off = 0;
    while (v_off < vocab_size) {
        const v_take = @min(v_chunk, vocab_size - v_off);
        try stream.readTensorSliceAsF32(lm_name, v_off * d_model, w_chunk[0 .. v_take * d_model]);
        teacher.linearForwardParallel(ref_h, w_chunk[0 .. v_take * d_model], null, n_pos, d_model, v_take, ref_logits_c[0 .. n_pos * v_take], 8);
        teacher.linearForwardParallel(cand_h, w_chunk[0 .. v_take * d_model], null, n_pos, d_model, v_take, cand_logits_c[0 .. n_pos * v_take], 8);

        for (0..n_pos) |r| {
            const rl = ref_logits_c[r * v_take ..][0..v_take];
            const cl = cand_logits_c[r * v_take ..][0..v_take];
            const lr_base = ref_lse[r];
            const lc_base = cand_lse[r];
            var kl_acc: f64 = 0.0;
            for (0..v_take) |vi| {
                const log_p = @as(f64, rl[vi]) - lr_base;
                const log_q = @as(f64, cl[vi]) - lc_base;
                kl_acc += @exp(log_p) * (log_p - log_q);
            }
            kl_rows[r] += kl_acc;
        }
        v_off += v_take;
    }

    var sum_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;
    for (kl_rows) |kv| {
        const clamped = @max(kv, 0.0);
        sum_kl += clamped;
        if (clamped > max_kl) max_kl = clamped;
    }
    const nf: f64 = @floatFromInt(n_pos);
    const ref_nll = ref_nll_sum / nf;
    const cand_nll = cand_nll_sum / nf;
    const ref_ppl = @exp(ref_nll);
    const cand_ppl = @exp(cand_nll);
    return .{
        .positions = n_pos,
        .mean_kl = sum_kl / nf,
        .max_kl = max_kl,
        .top1_overlap = @as(f64, @floatFromInt(top1_hits)) / nf,
        .top5_overlap = @as(f64, @floatFromInt(top5_hits)) / nf,
        .ref_nll = ref_nll,
        .cand_nll = cand_nll,
        .ref_ppl = ref_ppl,
        .cand_ppl = cand_ppl,
        .rel_ppl_delta = (cand_ppl / @max(ref_ppl, 1e-12)) - 1.0,
    };
}

// ---------------------------------------------------------------------------
// Gate P2-G2: Actual Forced-Token MetalSession HierGen vs RecGen Evaluation
// ---------------------------------------------------------------------------

pub const BlockDriftPoint = struct {
    block_idx: usize,
    recgen_updates: u64,
    mean_kl: f64,
    hier_nll: f64,
    rec_nll: f64,
    top1_overlap: f64,
    mean_recalled_blocks: f64,
    mean_true_coverage: f64,
};

pub const ForcedRecGenReport = struct {
    allocator: std.mem.Allocator,
    prompt_len: usize,
    horizon_tokens: usize,
    recall_k: u32,
    hier_nll: f64,
    hier_ppl: f64,
    rec_nll: f64,
    rec_ppl: f64,
    rel_ppl_delta_rec_vs_hier: f64,
    mean_kl: f64,
    max_kl: f64,
    top1_overlap: f64,
    top5_overlap: f64,
    first_greedy_div_forced: usize,
    hier_lower_enc_decode_dispatches: u64,
    rec_lower_enc_decode_dispatches: u64,
    rec_updates: u64,
    mean_recalled_blocks: f64,
    mean_true_coverage: f64,
    // Separate free-running greedy comparison
    free_gen_tokens: usize,
    free_matches: usize,
    free_first_div: usize,
    // Per-block drift curve (every B = C1 * C2 tokens)
    block_drift: []BlockDriftPoint,
    // P2-G6 / P2-G7 runtime telemetry & UMA memory report
    one_softmax_bg_dispatches: u64 = 0,
    one_softmax_bg_chunks_attended: u64 = 0,
    rec_prefill_ms: f64 = 0,
    rec_decode_tok_s: f64 = 0,
    mem_report: metal.MetalMemoryReport = undefined,
    wall_ms: f64,

    pub fn deinit(self: *ForcedRecGenReport) void {
        self.allocator.free(self.block_drift);
    }
};

fn evalLogitsPairF64(
    logits_h: []const f32,
    logits_r: []const f32,
    target: u32,
) struct { nll_h: f64, nll_r: f64, kl: f64, top1_eq: bool, top5_eq: bool } {
    const v = logits_h.len;
    var max_h: f64 = -std.math.inf(f64);
    var max_r: f64 = -std.math.inf(f64);
    var arg_h: usize = 0;
    var arg_r: usize = 0;
    var top5_h_val: [5]f64 = @splat(-std.math.inf(f64));
    var top5_h_idx: [5]usize = @splat(0);

    for (0..v) |i| {
        const hv: f64 = logits_h[i];
        const rv: f64 = logits_r[i];
        if (hv > max_h) {
            max_h = hv;
            arg_h = i;
        }
        if (rv > max_r) {
            max_r = rv;
            arg_r = i;
        }
        if (hv > top5_h_val[4]) {
            var k: usize = 4;
            while (k > 0 and hv > top5_h_val[k - 1]) : (k -= 1) {
                top5_h_val[k] = top5_h_val[k - 1];
                top5_h_idx[k] = top5_h_idx[k - 1];
            }
            top5_h_val[k] = hv;
            top5_h_idx[k] = i;
        }
    }

    var se_h: f64 = 0.0;
    var se_r: f64 = 0.0;
    for (0..v) |i| {
        se_h += @exp(@as(f64, logits_h[i]) - max_h);
        se_r += @exp(@as(f64, logits_r[i]) - max_r);
    }
    const lse_h = max_h + @log(se_h);
    const lse_r = max_r + @log(se_r);

    var kl: f64 = 0.0;
    for (0..v) |i| {
        const lh = @as(f64, logits_h[i]) - lse_h;
        const lr = @as(f64, logits_r[i]) - lse_r;
        kl += @exp(lh) * (lh - lr);
    }
    var in_top5 = false;
    for (top5_h_idx) |ti| {
        if (ti == arg_r) {
            in_top5 = true;
            break;
        }
    }
    const tgt: usize = @intCast(target);
    return .{
        .nll_h = -(@as(f64, logits_h[tgt]) - lse_h),
        .nll_r = -(@as(f64, logits_r[tgt]) - lse_r),
        .kl = @max(kl, 0.0),
        .top1_eq = (arg_h == arg_r),
        .top5_eq = in_top5,
    };
}

/// Runs ACTUAL forced-token `HierGen` vs `RecGen` (with lower encoders released!) on identical
/// prompt + ground-truth continuation through `MetalSession.stepForcedToken`, measuring true
/// RecGen PPL, same-history KL per recursive update, true historical coverage, and free-running drift.
pub fn runForcedRecGenEval(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    prompt_tokens: []const u32,
    cont_tokens: []const u32,
    recall_k: u32,
    max_context_tokens: usize,
    free_gen_tokens: usize,
    one_softmax_bg_mode: generation.OneSoftmaxBgMode,
) !ForcedRecGenReport {
    const t0 = nowNs();
    const cfg = &gpu_w.config;
    const block_stride: usize = try cfg.cumStride(cfg.num_levels);
    const swa_w: usize = cfg.local_swa_window;
    const h_len = cont_tokens.len;
    const max_ctx = @max(max_context_tokens, prompt_tokens.len + h_len + free_gen_tokens + 64);

    var sess_h = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = recall_k,
        .one_softmax_bg_mode = one_softmax_bg_mode,
    });
    defer sess_h.deinit();

    var sess_r = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = recall_k,
        .one_softmax_bg_mode = one_softmax_bg_mode,
    });
    defer sess_r.deinit();

    try sess_h.prefill(prompt_tokens);
    const t_pref_r = nowNs();
    try sess_r.prefill(prompt_tokens);
    const rec_prefill_ms = elapsedMs(t_pref_r);
    _ = sess_r.releaseLowerEncoders();

    const n_blocks = (h_len + block_stride - 1) / block_stride;
    const drift = try allocator.alloc(BlockDriftPoint, n_blocks);
    errdefer allocator.free(drift);

    var sum_nll_h: f64 = 0.0;
    var sum_nll_r: f64 = 0.0;
    var sum_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;
    var top1_hits: usize = 0;
    var top5_hits: usize = 0;
    var first_div: usize = h_len;
    var sum_recalled: f64 = 0.0;
    var sum_cov: f64 = 0.0;

    var cur_blk: usize = 0;
    var blk_n: usize = 0;
    var blk_kl: f64 = 0.0;
    var blk_nh: f64 = 0.0;
    var blk_nr: f64 = 0.0;
    var blk_t1: usize = 0;
    var blk_rec: f64 = 0.0;
    var blk_cov: f64 = 0.0;

    var rec_step_ns: i128 = 0;
    for (0..h_len) |step| {
        const lg_h = try sess_h.nextLogits();
        const lg_r = try sess_r.nextLogits();
        const m = evalLogitsPairF64(lg_h, lg_r, cont_tokens[step]);

        sum_nll_h += m.nll_h;
        sum_nll_r += m.nll_r;
        sum_kl += m.kl;
        if (m.kl > max_kl) max_kl = m.kl;
        if (m.top1_eq) top1_hits += 1 else if (first_div == h_len) first_div = step;
        if (m.top5_eq) top5_hits += 1;

        const hist_len = prompt_tokens.len + step;
        const rec_blks = sess_r.activeRecallBlocks().len;
        const fine_local = @min(hist_len, swa_w + 1);
        const fine_attended = @min(hist_len, fine_local + rec_blks * block_stride);
        const cov = @as(f64, @floatFromInt(fine_attended)) / @as(f64, @floatFromInt(@max(hist_len, 1)));
        sum_recalled += @floatFromInt(rec_blks);
        sum_cov += cov;

        blk_n += 1;
        blk_kl += m.kl;
        blk_nh += m.nll_h;
        blk_nr += m.nll_r;
        if (m.top1_eq) blk_t1 += 1;
        blk_rec += @floatFromInt(rec_blks);
        blk_cov += cov;

        _ = try sess_h.stepForcedToken(cont_tokens[step]);
        const t_sr = nowNs();
        _ = try sess_r.stepForcedToken(cont_tokens[step]);
        rec_step_ns += nowNs() -| t_sr;

        if (blk_n == block_stride or step + 1 == h_len) {
            const bnf: f64 = @floatFromInt(blk_n);
            drift[cur_blk] = .{
                .block_idx = cur_blk,
                .recgen_updates = sess_r.counters.recgen_bottleneck_updates,
                .mean_kl = blk_kl / bnf,
                .hier_nll = blk_nh / bnf,
                .rec_nll = blk_nr / bnf,
                .top1_overlap = @as(f64, @floatFromInt(blk_t1)) / bnf,
                .mean_recalled_blocks = blk_rec / bnf,
                .mean_true_coverage = blk_cov / bnf,
            };
            cur_blk += 1;
            blk_n = 0;
            blk_kl = 0;
            blk_nh = 0;
            blk_nr = 0;
            blk_t1 = 0;
            blk_rec = 0;
            blk_cov = 0;
        }
    }

    const hier_disp = sess_h.gpu_stats.lower_encoder_decode_dispatches;
    const rec_disp = sess_r.gpu_stats.lower_encoder_decode_dispatches;
    const rec_updates = sess_r.counters.recgen_bottleneck_updates;
    const bg_disp = sess_r.gpu_stats.one_softmax_bg_dispatches;
    const bg_chunks = sess_r.gpu_stats.one_softmax_bg_chunks_attended;
    const mem_rep = sess_r.memoryReport();
    const rec_dec_s = @as(f64, @floatFromInt(rec_step_ns)) / 1_000_000_000.0;
    const rec_decode_tok_s = if (rec_dec_s > 0.0) @as(f64, @floatFromInt(h_len)) / rec_dec_s else 0.0;

    // Separate free-running greedy comparison from the same prompt
    var free_matches: usize = 0;
    var free_first_div: usize = free_gen_tokens;
    var free_done: usize = 0;
    if (free_gen_tokens > 0) {
        try sess_h.reset();
        try sess_r.reset();
        try sess_h.prefill(prompt_tokens);
        try sess_r.prefill(prompt_tokens);
        _ = sess_r.releaseLowerEncoders();

        var gh = try sess_h.generate(allocator, .{ .max_new_tokens = free_gen_tokens });
        defer gh.deinit();
        var gr = try sess_r.generate(allocator, .{ .max_new_tokens = free_gen_tokens });
        defer gr.deinit();
        free_done = @min(gh.tokens.len, gr.tokens.len);
        free_first_div = free_done;
        for (0..free_done) |ti| {
            if (gh.tokens[ti] == gr.tokens[ti]) {
                free_matches += 1;
            } else if (free_first_div == free_done) {
                free_first_div = ti;
            }
        }
    }

    const hf: f64 = @floatFromInt(@max(h_len, 1));
    const hier_nll = sum_nll_h / hf;
    const rec_nll = sum_nll_r / hf;
    const hier_ppl = @exp(hier_nll);
    const rec_ppl = @exp(rec_nll);
    return .{
        .allocator = allocator,
        .prompt_len = prompt_tokens.len,
        .horizon_tokens = h_len,
        .recall_k = recall_k,
        .hier_nll = hier_nll,
        .hier_ppl = hier_ppl,
        .rec_nll = rec_nll,
        .rec_ppl = rec_ppl,
        .rel_ppl_delta_rec_vs_hier = (rec_ppl / @max(hier_ppl, 1e-12)) - 1.0,
        .mean_kl = sum_kl / hf,
        .max_kl = max_kl,
        .top1_overlap = @as(f64, @floatFromInt(top1_hits)) / hf,
        .top5_overlap = @as(f64, @floatFromInt(top5_hits)) / hf,
        .first_greedy_div_forced = first_div,
        .hier_lower_enc_decode_dispatches = hier_disp,
        .rec_lower_enc_decode_dispatches = rec_disp,
        .rec_updates = rec_updates,
        .mean_recalled_blocks = sum_recalled / hf,
        .mean_true_coverage = sum_cov / hf,
        .free_gen_tokens = free_done,
        .free_matches = free_matches,
        .free_first_div = free_first_div,
        .block_drift = drift[0..cur_blk],
        .one_softmax_bg_dispatches = bg_disp,
        .one_softmax_bg_chunks_attended = bg_chunks,
        .rec_prefill_ms = rec_prefill_ms,
        .rec_decode_tok_s = rec_decode_tok_s,
        .mem_report = mem_rep,
        .wall_ms = elapsedMs(t0),
    };
}

// ---------------------------------------------------------------------------
// Gate P2-G1 / P2-G8: Multi-Needle Past W (eligible > K) & General Capabilities
// ---------------------------------------------------------------------------

pub const CapabilityTaskResult = struct {
    category: []const u8,
    name: []const u8,
    passed: bool,
    prompt_tokens: usize,
    eligible_blocks: usize,
    recalled_blocks: usize,
    lower_enc_decode_disp: u64,
    decode_tps: f64,
};

pub const CapabilitySuiteSummary = struct {
    allocator: std.mem.Allocator,
    results: []CapabilityTaskResult,
    needle_pass: usize,
    needle_total: usize,
    math_pass: usize,
    math_total: usize,
    ifeval_pass: usize,
    ifeval_total: usize,
    code_pass: usize,
    code_total: usize,
    factual_pass: usize,
    factual_total: usize,

    pub fn deinit(self: *CapabilitySuiteSummary) void {
        self.allocator.free(self.results);
    }

    pub fn totalPass(self: *const CapabilitySuiteSummary) usize {
        return self.needle_pass + self.math_pass + self.ifeval_pass + self.code_pass + self.factual_pass;
    }

    pub fn totalCount(self: *const CapabilitySuiteSummary) usize {
        return self.needle_total + self.math_total + self.ifeval_total + self.code_total + self.factual_total;
    }
};

fn runSingleRecGenPrompt(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    bpe: *const model.BpeTokenizer,
    prompt: []const u8,
    recall_k: u32,
    max_new_tokens: usize,
    max_ctx: usize,
) !struct { text: []u8, prompt_toks: usize, elig_blks: usize, rec_blks: usize, lower_disp: u64, decode_tps: f64 } {
    const p_ids = try bpe.encode(allocator, prompt);
    defer allocator.free(p_ids);

    var sess = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = @max(max_ctx, p_ids.len + max_new_tokens + 64),
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = recall_k,
    });
    defer sess.deinit();

    try sess.prefill(p_ids);
    _ = sess.releaseLowerEncoders();

    const t0 = nowNs();
    var gen = try sess.generate(allocator, .{ .max_new_tokens = max_new_tokens });
    defer gen.deinit();
    const ms = elapsedMs(t0);
    const tps = if (ms > 0.0) @as(f64, @floatFromInt(gen.tokens.len)) / (ms / 1000.0) else 0.0;
    const text = try bpe.decode(allocator, gen.tokens);

    const cfg = &gpu_w.config;
    const stride = try cfg.cumStride(cfg.num_levels);
    const meta_g = p_ids.len / stride;
    const elig = photon.ops.eligibleRecallBlockCount(meta_g, stride, cfg.local_swa_window);

    return .{
        .text = text,
        .prompt_toks = p_ids.len,
        .elig_blks = elig,
        .rec_blks = sess.activeRecallBlocks().len,
        .lower_disp = sess.gpu_stats.lower_encoder_decode_dispatches,
        .decode_tps = tps,
    };
}

/// Runs randomized multi-needle / distractor / phase-offset retrieval (with `eligible_blocks > K`)
/// plus deterministic math, IFEval, code, and factual capability probes in pure `RecGen` mode!
pub fn runCapabilityAndNeedleSuite(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    bpe: *const model.BpeTokenizer,
    recall_k: u32,
    needle_recall_k: u32,
) !CapabilitySuiteSummary {
    var list: std.ArrayList(CapabilityTaskResult) = .empty;
    errdefer list.deinit(allocator);

    var needle_pass: usize = 0;
    var needle_total: usize = 0;
    var math_pass: usize = 0;
    var math_total: usize = 0;
    var ifeval_pass: usize = 0;
    var ifeval_total: usize = 0;
    var code_pass: usize = 0;
    var code_total: usize = 0;
    var factual_pass: usize = 0;
    var factual_total: usize = 0;

    // 1. Multi-needle / distractor / phase-offset retrieval past W=128 (with eligible_blocks >> needle_recall_k!)
    const filler_para =
        "The regional meteorology office archived daily barometric pressure, sea-level temperature, " ++
        "and coastal wind velocity observations across seventeen monitoring stations throughout autumn. " ++
        "Technicians verified calibration logs and replaced worn anemometer bearings during scheduled maintenance. ";
    const needle_specs = [_]struct { name: []const u8, target_key: []const u8, target_val: []const u8, pad_prefix: []const u8, before_reps: usize, after_reps: usize }{
        .{ .name = "multi_needle_early_phase0", .target_key = "ALPHA", .target_val = "AMBER-4829-FLINT", .pad_prefix = "", .before_reps = 1, .after_reps = 11 },
        .{ .name = "multi_needle_mid_phase5", .target_key = "BETA", .target_val = "COPPER-7315-SHALE", .pad_prefix = "Note: ", .before_reps = 5, .after_reps = 8 },
        .{ .name = "multi_needle_deep_phase11", .target_key = "GAMMA", .target_val = "SILVER-9042-BASALT", .pad_prefix = "Log entry: ", .before_reps = 2, .after_reps = 12 },
        .{ .name = "multi_needle_far_phase3", .target_key = "DELTA", .target_val = "NICKEL-6183-QUARTZ", .pad_prefix = "Archive: ", .before_reps = 3, .after_reps = 10 },
    };

    for (needle_specs) |ns| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        try buf.appendSlice(allocator, ns.pad_prefix);
        for (0..ns.before_reps) |_| try buf.appendSlice(allocator, filler_para);
        // Distractor 1 + Target + Distractor 2
        try buf.appendSlice(allocator, "Vault code OMEGA is CRIMSON-1102-SLATE. ");
        try buf.appendSlice(allocator, "Vault code ");
        try buf.appendSlice(allocator, ns.target_key);
        try buf.appendSlice(allocator, " is ");
        try buf.appendSlice(allocator, ns.target_val);
        try buf.appendSlice(allocator, ". ");
        try buf.appendSlice(allocator, "Vault code SIGMA is VIOLET-8834-CHERT. ");
        for (0..ns.after_reps) |_| try buf.appendSlice(allocator, filler_para);
        try buf.appendSlice(allocator, "Question: Based strictly on the archive above, what is Vault code ");
        try buf.appendSlice(allocator, ns.target_key);
        try buf.appendSlice(allocator, "? Answer with the exact code: Vault code ");
        try buf.appendSlice(allocator, ns.target_key);
        try buf.appendSlice(allocator, " is");

        const r = try runSingleRecGenPrompt(allocator, device, photon_kernels, gpu_w, bpe, buf.items, needle_recall_k, 24, 2048);
        defer allocator.free(r.text);
        const passed = std.mem.indexOf(u8, r.text, ns.target_val) != null;
        needle_total += 1;
        if (passed) needle_pass += 1;
        try list.append(allocator, .{
            .category = "multi_needle",
            .name = ns.name,
            .passed = passed,
            .prompt_tokens = r.prompt_toks,
            .eligible_blocks = r.elig_blks,
            .recalled_blocks = r.rec_blks,
            .lower_enc_decode_disp = r.lower_disp,
            .decode_tps = r.decode_tps,
        });
    }

    // 2. Multi-step arithmetic (GSM8K-style)
    const math_probes = [_]struct { name: []const u8, prompt: []const u8, expected: []const u8 }{
        .{
            .name = "gsm_change",
            .prompt = "Solve step by step and end with Final Answer: <number>.\nMaria buys 3 notebooks at $7 each and 4 pens at $5 each. She pays with $50. How much change does she receive?\nSolution:",
            .expected = "9",
        },
        .{
            .name = "gsm_apples",
            .prompt = "Solve step by step and end with Final Answer: <number>.\nA farmer harvests 48 apples, sells half of them, and then picks 14 more. How many apples does the farmer have now?\nSolution:",
            .expected = "38",
        },
        .{
            .name = "gsm_train",
            .prompt = "Solve step by step and end with Final Answer: <number>.\nA train travels at 60 miles per hour for 2 hours and then 45 miles per hour for 2 hours. What is the total distance traveled in miles?\nSolution:",
            .expected = "210",
        },
        .{
            .name = "gsm_books",
            .prompt = "Solve step by step and end with Final Answer: <number>.\nLiam reads 15 pages per day for 6 days and 20 pages on the 7th day. How many pages did he read in total?\nSolution:",
            .expected = "110",
        },
    };
    for (math_probes) |mp| {
        const r = try runSingleRecGenPrompt(allocator, device, photon_kernels, gpu_w, bpe, mp.prompt, recall_k, 96, 1024);
        defer allocator.free(r.text);
        const passed = std.mem.indexOf(u8, r.text, mp.expected) != null;
        math_total += 1;
        if (passed) math_pass += 1;
        try list.append(allocator, .{
            .category = "math",
            .name = mp.name,
            .passed = passed,
            .prompt_tokens = r.prompt_toks,
            .eligible_blocks = r.elig_blks,
            .recalled_blocks = r.rec_blks,
            .lower_enc_decode_disp = r.lower_disp,
            .decode_tps = r.decode_tps,
        });
    }

    // 3. Instruction following (IFEval-style constraints)
    const if_probes = [_]struct { name: []const u8, prompt: []const u8, must_contain: []const u8, must_not: ?[]const u8 }{
        .{
            .name = "if_json_keys",
            .prompt = "Output a valid single-line JSON object with keys \"city\" and \"country\" for Tokyo, Japan.\nJSON: {",
            .must_contain = "\"Tokyo\"",
            .must_not = null,
        },
        .{
            .name = "if_numbered_list",
            .prompt = "List exactly 3 primary colors as a numbered list:\n1.",
            .must_contain = "3.",
            .must_not = null,
        },
        .{
            .name = "if_uppercase_tag",
            .prompt = "Reply with the exact word CONFIRMED in all capital letters.\nReply:",
            .must_contain = "CONFIRMED",
            .must_not = null,
        },
    };
    for (if_probes) |ip| {
        const r = try runSingleRecGenPrompt(allocator, device, photon_kernels, gpu_w, bpe, ip.prompt, recall_k, 48, 1024);
        defer allocator.free(r.text);
        var passed = std.mem.indexOf(u8, r.text, ip.must_contain) != null;
        if (ip.must_not) |mn| {
            if (std.mem.indexOf(u8, r.text, mn) != null) passed = false;
        }
        ifeval_total += 1;
        if (passed) ifeval_pass += 1;
        try list.append(allocator, .{
            .category = "ifeval",
            .name = ip.name,
            .passed = passed,
            .prompt_tokens = r.prompt_toks,
            .eligible_blocks = r.elig_blks,
            .recalled_blocks = r.rec_blks,
            .lower_enc_decode_disp = r.lower_disp,
            .decode_tps = r.decode_tps,
        });
    }

    // 4. Code completion
    const code_probes = [_]struct { name: []const u8, prompt: []const u8, must_contain: []const u8 }{
        .{
            .name = "code_zig_bsearch",
            .prompt = "pub fn binarySearch(items: []const i32, target: i32) ?usize {\n    var low: usize = 0;\n    var high: usize = items.len;\n    while (low < high) {\n",
            .must_contain = "mid",
        },
        .{
            .name = "code_py_gcd",
            .prompt = "def gcd(a: int, b: int) -> int:\n    \"\"\"Return greatest common divisor using Euclid's algorithm.\"\"\"\n    while b != 0:\n",
            .must_contain = "return",
        },
    };
    for (code_probes) |cp| {
        const r = try runSingleRecGenPrompt(allocator, device, photon_kernels, gpu_w, bpe, cp.prompt, recall_k, 64, 1024);
        defer allocator.free(r.text);
        const passed = std.mem.indexOf(u8, r.text, cp.must_contain) != null;
        code_total += 1;
        if (passed) code_pass += 1;
        try list.append(allocator, .{
            .category = "code",
            .name = cp.name,
            .passed = passed,
            .prompt_tokens = r.prompt_toks,
            .eligible_blocks = r.elig_blks,
            .recalled_blocks = r.rec_blks,
            .lower_enc_decode_disp = r.lower_disp,
            .decode_tps = r.decode_tps,
        });
    }

    // 5. Factual QA
    const fact_probes = [_]struct { name: []const u8, prompt: []const u8, expected: []const u8 }{
        .{ .name = "fact_france", .prompt = "The capital of France is", .expected = "Paris" },
        .{ .name = "fact_japan", .prompt = "The capital of Japan is", .expected = "Tokyo" },
        .{ .name = "fact_water", .prompt = "The chemical formula for water is", .expected = "H2O" },
        .{ .name = "fact_speed_light", .prompt = "In physics, the element with atomic number 6 is", .expected = "carbon" },
    };
    for (fact_probes) |fp| {
        const r = try runSingleRecGenPrompt(allocator, device, photon_kernels, gpu_w, bpe, fp.prompt, recall_k, 24, 1024);
        defer allocator.free(r.text);
        const passed = blk: {
            if (fp.expected.len == 0 or r.text.len < fp.expected.len) break :blk false;
            for (0..r.text.len - fp.expected.len + 1) |s| {
                if (std.ascii.eqlIgnoreCase(r.text[s .. s + fp.expected.len], fp.expected)) break :blk true;
            }
            break :blk false;
        };
        factual_total += 1;
        if (passed) factual_pass += 1;
        try list.append(allocator, .{
            .category = "factual",
            .name = fp.name,
            .passed = passed,
            .prompt_tokens = r.prompt_toks,
            .eligible_blocks = r.elig_blks,
            .recalled_blocks = r.rec_blks,
            .lower_enc_decode_disp = r.lower_disp,
            .decode_tps = r.decode_tps,
        });
    }

    return .{
        .allocator = allocator,
        .results = try list.toOwnedSlice(allocator),
        .needle_pass = needle_pass,
        .needle_total = needle_total,
        .math_pass = math_pass,
        .math_total = math_total,
        .ifeval_pass = ifeval_pass,
        .ifeval_total = ifeval_total,
        .code_pass = code_pass,
        .code_total = code_total,
        .factual_pass = factual_pass,
        .factual_total = factual_total,
    };
}

// ---------------------------------------------------------------------------
// Native HINT8-PC RFRT Control Evaluation (Separating BF16 vs HINT8 Quant Loss)
// ---------------------------------------------------------------------------

pub const NativeHint8EvalResult = struct {
    allocator: std.mem.Allocator,
    mean_nll: f64,
    ppl: f64,
    total_targets: usize,
    per_window_nll: []f64,
    wall_ms: f64,

    pub fn deinit(self: *NativeHint8EvalResult) void {
        self.allocator.free(self.per_window_nll);
    }
};

fn nllFromLogitsF64(logits: []const f32, target: u32) f64 {
    var m: f64 = -std.math.inf(f64);
    for (logits) |lv| {
        if (@as(f64, lv) > m) m = lv;
    }
    var se: f64 = 0.0;
    for (logits) |lv| se += @exp(@as(f64, lv) - m);
    const lse = m + @log(se);
    return -(@as(f64, logits[@intCast(target)]) - lse);
}

/// Evaluates a native `qwen38-hybrid-photon` HINT8-PC RFRT model in exact vanilla attention mode
/// on identical token windows (`p = 0..T-2` predicting `win[p+1]`), separating BF16 vs HINT8 loss!
pub fn evalNativeHint8Windows(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    windows: []const []const u32,
) !NativeHint8EvalResult {
    const t0 = nowNs();
    var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
    defer q38_kernels.deinit();
    var int8_kernels = try Int8KernelLib.init(device);
    defer int8_kernels.deinit();

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, device, rfrt_path, .{
        .verify_checksum = false,
        .load_hybrid_coarse = false,
        .load_mtp = false,
        .load_vision = false,
        .load_drafter = false,
    });
    defer loaded.deinit();

    const seq_len = windows[0].len;
    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = seq_len + 16,
        .max_prefill_chunk = 32,
        .kv_precision = .f32,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    const per_win = try allocator.alloc(f64, windows.len);
    errdefer allocator.free(per_win);
    var total_nll: f64 = 0.0;
    var total_targets: usize = 0;

    for (windows, 0..) |win, wi| {
        sess.reset();
        const n_t = win.len - 1;
        var w_nll: f64 = 0.0;
        const lg0 = try sess.prefill(win[0..1]);
        w_nll += nllFromLogitsF64(lg0, win[1]);
        for (1..n_t) |p| {
            const lg = try sess.decodeStep(win[p]);
            w_nll += nllFromLogitsF64(lg, win[p + 1]);
        }
        per_win[wi] = w_nll / @as(f64, @floatFromInt(n_t));
        total_nll += w_nll;
        total_targets += n_t;
    }

    const mean_nll = total_nll / @as(f64, @floatFromInt(@max(total_targets, 1)));
    return .{
        .allocator = allocator,
        .mean_nll = mean_nll,
        .ppl = @exp(mean_nll),
        .total_targets = total_targets,
        .per_window_nll = per_win,
        .wall_ms = elapsedMs(t0),
    };
}

pub const ForcedStreamBenchResult = struct {
    prompt_len: usize,
    horizon_tokens: usize,
    recall_k: u32,
    one_softmax_bg_mode: generation.OneSoftmaxBgMode,
    mean_nll: f64,
    ppl: f64,
    prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    lower_enc_decode_dispatches: u64,
    rec_updates: u64,
    one_softmax_bg_dispatches: u64,
    one_softmax_bg_chunks_attended: u64,
    mean_recalled_blocks: f64,
    mean_true_coverage: f64,
    mem_report: metal.MetalMemoryReport,
};

/// Runs a single forced-token `RecGen` stream (with lower encoders released) for P2-G6/G7
/// ablation of `K` and `one_softmax_bg_mode`, recording PPL, throughput, dispatches, and full UMA breakdown.
pub fn evalPhotonRecGenForcedStream(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    prompt_tokens: []const u32,
    cont_tokens: []const u32,
    recall_k: u32,
    max_context_tokens: usize,
    one_softmax_bg_mode: generation.OneSoftmaxBgMode,
) !ForcedStreamBenchResult {
    const cfg = &gpu_w.config;
    const block_stride: usize = try cfg.cumStride(cfg.num_levels);
    const swa_w: usize = cfg.local_swa_window;
    const h_len = cont_tokens.len;
    const max_ctx = @max(max_context_tokens, prompt_tokens.len + h_len + 64);

    var sess = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = recall_k,
        .one_softmax_bg_mode = one_softmax_bg_mode,
    });
    defer sess.deinit();

    const t_pref = nowNs();
    try sess.prefill(prompt_tokens);
    const prefill_ms = elapsedMs(t_pref);
    _ = sess.releaseLowerEncoders();

    var sum_nll: f64 = 0.0;
    var sum_rec: f64 = 0.0;
    var sum_cov: f64 = 0.0;
    var dec_ns: i128 = 0;

    for (0..h_len) |step| {
        const lg = try sess.nextLogits();
        sum_nll += nllFromLogitsF64(lg, cont_tokens[step]);

        const hist_len = prompt_tokens.len + step;
        const rec_blks = sess.activeRecallBlocks().len;
        const fine_local = @min(hist_len, swa_w + 1);
        const fine_attended = @min(hist_len, fine_local + rec_blks * block_stride);
        sum_rec += @floatFromInt(rec_blks);
        sum_cov += @as(f64, @floatFromInt(fine_attended)) / @as(f64, @floatFromInt(@max(hist_len, 1)));

        const t_s = nowNs();
        _ = try sess.stepForcedToken(cont_tokens[step]);
        dec_ns += nowNs() -| t_s;
    }

    const hf: f64 = @floatFromInt(@max(h_len, 1));
    const mean_nll = sum_nll / hf;
    const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1_000_000.0;
    return .{
        .prompt_len = prompt_tokens.len,
        .horizon_tokens = h_len,
        .recall_k = recall_k,
        .one_softmax_bg_mode = one_softmax_bg_mode,
        .mean_nll = mean_nll,
        .ppl = @exp(mean_nll),
        .prefill_ms = prefill_ms,
        .decode_ms = dec_ms,
        .decode_tok_s = if (dec_ms > 0.0) (hf * 1000.0) / dec_ms else 0.0,
        .lower_enc_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
        .rec_updates = sess.counters.recgen_bottleneck_updates,
        .one_softmax_bg_dispatches = sess.gpu_stats.one_softmax_bg_dispatches,
        .one_softmax_bg_chunks_attended = sess.gpu_stats.one_softmax_bg_chunks_attended,
        .mean_recalled_blocks = sum_rec / hf,
        .mean_true_coverage = sum_cov / hf,
        .mem_report = sess.memoryReport(),
    };
}

pub const NativeForcedStreamResult = struct {
    prompt_len: usize,
    horizon_tokens: usize,
    mean_nll: f64,
    ppl: f64,
    prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    driver_allocated_bytes: u64,
};

/// Evaluates native HINT8-PC `Qwen38MetalSession` on the EXACT same forced-token stream
/// (`prompt_tokens` -> `cont_tokens`) for direct quality/latency/memory comparison against PHOTON RecGen.
pub fn evalNativeHint8ForcedStream(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    prompt_tokens: []const u32,
    cont_tokens: []const u32,
) !NativeForcedStreamResult {
    var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
    defer q38_kernels.deinit();
    var int8_kernels = try Int8KernelLib.init(device);
    defer int8_kernels.deinit();

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, device, rfrt_path, .{
        .verify_checksum = false,
        .load_hybrid_coarse = false,
        .load_mtp = false,
        .load_vision = false,
        .load_drafter = false,
    });
    defer loaded.deinit();

    const max_seq = prompt_tokens.len + cont_tokens.len + 32;
    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = max_seq,
        .max_prefill_chunk = 64,
        .kv_precision = .f32,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    const t_pref = nowNs();
    var lg = try sess.prefill(prompt_tokens);
    const prefill_ms = elapsedMs(t_pref);

    var sum_nll: f64 = 0.0;
    var dec_ns: i128 = 0;
    for (0..cont_tokens.len) |step| {
        sum_nll += nllFromLogitsF64(lg, cont_tokens[step]);
        if (step + 1 < cont_tokens.len) {
            const t_s = nowNs();
            lg = try sess.decodeStep(cont_tokens[step]);
            dec_ns += nowNs() -| t_s;
        }
    }

    const hf: f64 = @floatFromInt(@max(cont_tokens.len, 1));
    const mean_nll = sum_nll / hf;
    const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1_000_000.0;
    const n_steps_f: f64 = @floatFromInt(@max(cont_tokens.len -| 1, 1));
    return .{
        .prompt_len = prompt_tokens.len,
        .horizon_tokens = cont_tokens.len,
        .mean_nll = mean_nll,
        .ppl = @exp(mean_nll),
        .prefill_ms = prefill_ms,
        .decode_ms = dec_ms,
        .decode_tok_s = if (dec_ms > 0.0) (n_steps_f * 1000.0) / dec_ms else 0.0,
        .driver_allocated_bytes = device.driverCurrentAllocatedBytes(),
    };
}
