const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const phase2_eval = @import("phase2_eval.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

pub fn hashBytesHex(bytes: []const u8) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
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

pub fn hashFileHex(allocator: std.mem.Allocator, io: Io, path: []const u8) ![64]u8 {
    _ = allocator;
    var file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const size: usize = @intCast(stat.size);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    if (size > 0) {
        const mapped = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
        defer std.posix.munmap(mapped);
        const chunk: usize = 64 * 1024 * 1024;
        var off: usize = 0;
        while (off < size) {
            const end = @min(off + chunk, size);
            hasher.update(mapped[off..end]);
            off = end;
        }
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const digits = "0123456789abcdef";
    var hex: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        hex[i * 2] = digits[b >> 4];
        hex[i * 2 + 1] = digits[b & 0x0f];
    }
    return hex;
}

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn strLessThan(_: void, a: []u8, b: []u8) bool {
    return std.mem.lessThan(u8, a, b);
}

// ============================================================================
// P3-G0: Disjoint Document-Aligned Partitions & Frozen Confirmation Manifest
// ============================================================================

pub const CorpusPartitionKind = enum {
    fw_dev,
    fw_confirm,
    wt2_dev_reg,

    pub fn parse(s: []const u8) ?CorpusPartitionKind {
        if (std.mem.eql(u8, s, "fw_dev")) return .fw_dev;
        if (std.mem.eql(u8, s, "fw_confirm")) return .fw_confirm;
        if (std.mem.eql(u8, s, "wt2_dev_reg")) return .wt2_dev_reg;
        return null;
    }
};

pub const DocumentWindow = struct {
    doc_id: []u8,
    source_file: []u8,
    tokens: []u32,
    slice_sha256: [64]u8,

    pub fn deinit(self: *DocumentWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.doc_id);
        allocator.free(self.source_file);
        allocator.free(self.tokens);
    }
};

pub const DocumentWindowSet = struct {
    allocator: std.mem.Allocator,
    partition: CorpusPartitionKind,
    corpus_dir: []u8,
    windows: []DocumentWindow,
    combined_sha256: [64]u8,
    files_scanned: usize,

    pub fn deinit(self: *DocumentWindowSet) void {
        for (self.windows) |*w| w.deinit(self.allocator);
        self.allocator.free(self.windows);
        self.allocator.free(self.corpus_dir);
    }

    pub fn totalTokens(self: *const DocumentWindowSet) usize {
        var total: usize = 0;
        for (self.windows) |w| total += w.tokens.len;
        return total;
    }
};

/// Loads strictly disjoint document-aligned windows from either `fineweb-edu-qwen38`
/// (`fw_dev`: `train_fw_00000..09900`, `fw_confirm`: `train_fw_12000..14900`) or
/// `wikitext2-full` (`wt2_dev_reg`: `val_0500..0900`, retired Phase II test split).
/// Enforces explicit `allow_confirmation` gate before reading `fw_confirm`.
pub fn loadDocumentWindowSet(
    allocator: std.mem.Allocator,
    io: Io,
    corpus_dir: []const u8,
    partition: CorpusPartitionKind,
    bpe: *const model.BpeTokenizer,
    window_len: usize,
    max_windows: usize,
    seed: u64,
    allow_confirmation: bool,
) !DocumentWindowSet {
    if (partition == .fw_confirm and !allow_confirmation) {
        return error.ConfirmationPartitionBlocked;
    }

    var dir = try Io.Dir.cwd().openDir(io, corpus_dir, .{ .iterate = true });
    defer dir.close(io);

    var files: std.ArrayList([]u8) = .empty;
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".json")) continue;
        switch (partition) {
            .fw_dev => {
                if (!std.mem.startsWith(u8, entry.name, "train_fw_")) continue;
                // Strictly files 00000..09900 (first 100 files, 0 overlap with 12000..14900)
                if (std.mem.lessThan(u8, entry.name, "train_fw_10000.json")) {
                    try files.append(allocator, try allocator.dupe(u8, entry.name));
                }
            },
            .fw_confirm => {
                if (!std.mem.startsWith(u8, entry.name, "train_fw_")) continue;
                // Strictly files 12000..14900 (last 30 files, completely untouched during dev)
                if (!std.mem.lessThan(u8, entry.name, "train_fw_12000.json")) {
                    try files.append(allocator, try allocator.dupe(u8, entry.name));
                }
            },
            .wt2_dev_reg => {
                if (!std.mem.startsWith(u8, entry.name, "val_")) continue;
                if (!std.mem.lessThan(u8, entry.name, "val_0500.json")) {
                    try files.append(allocator, try allocator.dupe(u8, entry.name));
                }
            },
        }
    }
    if (files.items.len == 0) return error.EmptyCorpus;
    std.mem.sort([]u8, files.items, {}, strLessThan);

    // Deterministic seeded file order for FineWeb partitions (keeps wt2_dev_reg chronological for historical parity).
    if (partition != .wt2_dev_reg and files.items.len > 1) {
        var rng = splitMix64(seed ^ @as(u64, @intFromEnum(partition)) *% 0x9e3779b97f4a7c15);
        var i: usize = files.items.len;
        while (i > 1) {
            i -= 1;
            rng = splitMix64(rng);
            const j: usize = @intCast(rng % @as(u64, @intCast(i + 1)));
            const tmp = files.items[i];
            files.items[i] = files.items[j];
            files.items[j] = tmp;
        }
    }

    var out_wins: std.ArrayList(DocumentWindow) = .empty;
    errdefer {
        for (out_wins.items) |*w| w.deinit(allocator);
        out_wins.deinit(allocator);
    }

    var seen_hashes = std.AutoHashMap([64]u8, void).init(allocator);
    defer seen_hashes.deinit();

    var files_scanned: usize = 0;

    if (partition == .wt2_dev_reg) {
        // WikiText-2 articles are short lines concatenated into a continuous stream
        var stream: std.ArrayList(u32) = .empty;
        defer stream.deinit(allocator);
        for (files.items) |fname| {
            files_scanned += 1;
            const bytes = try dir.readFileAlloc(io, fname, allocator, .unlimited);
            defer allocator.free(bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
            defer parsed.deinit();
            const rows_arr = parsed.value.object.get("rows").?.array;
            for (rows_arr.items) |item| {
                const text = item.object.get("row").?.object.get("text").?.string;
                const trimmed = std.mem.trim(u8, text, " \t\r\n");
                if (trimmed.len == 0) continue;
                const ids = try bpe.encode(allocator, text);
                defer allocator.free(ids);
                try stream.appendSlice(allocator, ids);
            }
        }
        var off: usize = 0;
        var wi: usize = 0;
        while (off + window_len <= stream.items.len and out_wins.items.len < max_windows) : (wi += 1) {
            const slice = try allocator.dupe(u32, stream.items[off .. off + window_len]);
            const h = phase2_eval.hashTokenSliceHex(slice);
            try out_wins.append(allocator, .{
                .doc_id = try std.fmt.allocPrint(allocator, "wt2_dev_reg_w{d}", .{wi}),
                .source_file = try allocator.dupe(u8, "val_0500..0900"),
                .tokens = slice,
                .slice_sha256 = h,
            });
            off += window_len;
        }
    } else {
        // Document-aligned extraction from FineWeb-Edu (preserves document boundaries;
        // for very long windows > single doc length, packs consecutive docs cleanly with explicit doc_id span).
        var pack_buf: std.ArrayList(u32) = .empty;
        defer pack_buf.deinit(allocator);
        var pack_first_id: ?[]u8 = null;
        defer if (pack_first_id) |pid| allocator.free(pid);

        outer: for (files.items) |fname| {
            files_scanned += 1;
            const bytes = try dir.readFileAlloc(io, fname, allocator, .unlimited);
            defer allocator.free(bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
            defer parsed.deinit();
            const rows_val = parsed.value.object.get("rows") orelse continue;
            const rows_arr = rows_val.array;

            for (rows_arr.items, 0..) |item, ri| {
                const row_obj = item.object.get("row").?.object;
                const text_val = row_obj.get("text") orelse continue;
                const text = switch (text_val) {
                    .string => |s| s,
                    else => continue,
                };
                if (text.len < 256) continue;
                const doc_id_raw: []const u8 = if (row_obj.get("id")) |idv|
                    switch (idv) {
                        .string => |s| s,
                        else => fname,
                    }
                else
                    fname;

                const ids = try bpe.encode(allocator, text);
                defer allocator.free(ids);

                if (ids.len >= window_len) {
                    const slice = try allocator.dupe(u32, ids[0..window_len]);
                    const h = phase2_eval.hashTokenSliceHex(slice);
                    if (seen_hashes.contains(h)) {
                        allocator.free(slice);
                        continue;
                    }
                    try seen_hashes.put(h, {});
                    try out_wins.append(allocator, .{
                        .doc_id = try std.fmt.allocPrint(allocator, "{s}#r{d}", .{ doc_id_raw, ri }),
                        .source_file = try allocator.dupe(u8, fname),
                        .tokens = slice,
                        .slice_sha256 = h,
                    });
                    if (out_wins.items.len >= max_windows) break :outer;
                } else if (window_len > 2048 and ids.len >= 512) {
                    // For 4K/16K/32K/128K long-context tests, pack distinct documents cleanly separated by double-newline
                    if (pack_first_id == null) {
                        pack_first_id = try std.fmt.allocPrint(allocator, "pack:{s}#r{d}", .{ doc_id_raw, ri });
                    } else {
                        const sep = try bpe.encode(allocator, "\n\n");
                        defer allocator.free(sep);
                        try pack_buf.appendSlice(allocator, sep);
                    }
                    try pack_buf.appendSlice(allocator, ids);
                    if (pack_buf.items.len >= window_len) {
                        const slice = try allocator.dupe(u32, pack_buf.items[0..window_len]);
                        const h = phase2_eval.hashTokenSliceHex(slice);
                        if (!seen_hashes.contains(h)) {
                            try seen_hashes.put(h, {});
                            try out_wins.append(allocator, .{
                                .doc_id = pack_first_id.?,
                                .source_file = try allocator.dupe(u8, fname),
                                .tokens = slice,
                                .slice_sha256 = h,
                            });
                            pack_first_id = null;
                        } else {
                            allocator.free(slice);
                            allocator.free(pack_first_id.?);
                            pack_first_id = null;
                        }
                        pack_buf.clearRetainingCapacity();
                        if (out_wins.items.len >= max_windows) break :outer;
                    }
                }
            }
        }
    }

    if (out_wins.items.len == 0) return error.EmptyCorpus;

    var combined = std.crypto.hash.sha2.Sha256.init(.{});
    for (out_wins.items) |w| combined.update(&w.slice_sha256);
    var dig: [32]u8 = undefined;
    combined.final(&dig);
    var comb_hex: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (dig, 0..) |b, idx| {
        comb_hex[idx * 2] = digits[b >> 4];
        comb_hex[idx * 2 + 1] = digits[b & 0x0f];
    }

    return .{
        .allocator = allocator,
        .partition = partition,
        .corpus_dir = try allocator.dupe(u8, corpus_dir),
        .windows = try out_wins.toOwnedSlice(allocator),
        .combined_sha256 = comb_hex,
        .files_scanned = files_scanned,
    };
}

// ============================================================================
// Paired Multi-Window Forced-Token Evaluation + Window Bootstrap 95% CI
// ============================================================================

pub const PairedBootstrapCi = struct {
    n_windows: usize,
    mean_nll_diff: f64,
    nll_diff_ci_lo: f64,
    nll_diff_ci_hi: f64,
    ppl_ratio: f64,
    ppl_ratio_ci_lo: f64,
    ppl_ratio_ci_hi: f64,
    rel_ppl_delta: f64,
    rel_ppl_delta_ci_lo: f64,
    rel_ppl_delta_ci_hi: f64,
};

pub fn computePairedBootstrapCi(
    allocator: std.mem.Allocator,
    native_win_nll: []const f64,
    cand_win_nll: []const f64,
    n_resamples: usize,
    seed: u64,
) !PairedBootstrapCi {
    std.debug.assert(native_win_nll.len == cand_win_nll.len and native_win_nll.len > 0);
    const n = native_win_nll.len;
    const diffs = try allocator.alloc(f64, n);
    defer allocator.free(diffs);
    var sum_d: f64 = 0.0;
    for (0..n) |i| {
        diffs[i] = cand_win_nll[i] - native_win_nll[i];
        sum_d += diffs[i];
    }
    const mean_d = sum_d / @as(f64, @floatFromInt(n));

    const boot = try allocator.alloc(f64, n_resamples);
    defer allocator.free(boot);
    var rng = splitMix64(seed);
    for (0..n_resamples) |r| {
        var acc: f64 = 0.0;
        for (0..n) |_| {
            rng = splitMix64(rng);
            const idx: usize = @intCast(rng % @as(u64, @intCast(n)));
            acc += diffs[idx];
        }
        boot[r] = acc / @as(f64, @floatFromInt(n));
    }
    std.mem.sort(f64, boot, {}, std.sort.asc(f64));
    const lo_idx = @min(n_resamples - 1, (n_resamples * 25) / 1000);
    const hi_idx = @min(n_resamples - 1, (n_resamples * 975) / 1000);
    const lo = boot[lo_idx];
    const hi = boot[hi_idx];
    return .{
        .n_windows = n,
        .mean_nll_diff = mean_d,
        .nll_diff_ci_lo = lo,
        .nll_diff_ci_hi = hi,
        .ppl_ratio = @exp(mean_d),
        .ppl_ratio_ci_lo = @exp(lo),
        .ppl_ratio_ci_hi = @exp(hi),
        .rel_ppl_delta = @exp(mean_d) - 1.0,
        .rel_ppl_delta_ci_lo = @exp(lo) - 1.0,
        .rel_ppl_delta_ci_hi = @exp(hi) - 1.0,
    };
}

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

fn quantileSorted(sorted: []const f64, q: f64) f64 {
    if (sorted.len == 0) return 0.0;
    const pos: usize = @min(sorted.len - 1, @as(usize, @intFromFloat(@floor(q * @as(f64, @floatFromInt(sorted.len - 1))))));
    return sorted[pos];
}

pub const ROLE_ORDINARY_CONTENT: u8 = 0;
pub const ROLE_TEMPLATE_CONTROL: u8 = 1;
pub const ROLE_SYSTEM_CONTENT: u8 = 2;
pub const ROLE_USER_CONTENT: u8 = 3;
pub const ROLE_ASSISTANT_THINKING: u8 = 4;
pub const ROLE_ASSISTANT_CONTENT: u8 = 5;
pub const ROLE_ASSISTANT_EOS: u8 = 6;
pub const ROLE_SEPARATOR: u8 = 7;
pub const ROLE_PADDING: u8 = 8;

pub const RoleMaskedWindowScore = struct {
    full_nll_sum: f64,
    scored_tokens: usize,
    mean_nll: f64,
    asst_nll_sum: f64,
    asst_tokens: usize,
    excluded_sep_pad_tokens: usize,
    is_chat_window: bool,
};

pub const RoleMaskedAggregateScore = struct {
    total_targets: usize,
    mean_nll: f64,
    ppl: f64,
    worst_window_ppl: f64,
    chat_assistant_only_nll: f64,
    chat_assistant_only_ppl: f64,
    chat_assistant_only_tokens: usize,
    chat_full_transcript_nll: f64,
    chat_full_transcript_ppl: f64,
    chat_full_transcript_tokens: usize,
    excluded_sep_pad_tokens: usize,
};

/// Scores a single continuation window's per-step NLLs with optional Schema v3 role masks:
/// - Never scores `.separator` (7) or `.padding` (8) tokens in primary NLL/PPL.
/// - Separately accumulates `assistant_content` (5) (and optionally `assistant_eos` (6)) tokens
///   and flags chat windows (any token in roles 1..6) for `chat_full_transcript_*` reporting.
pub fn scoreWindowStepNllsWithRoleMask(
    step_nlls: []const f64,
    window_roles_opt: ?[]const u8,
    prompt_len: usize,
    include_assistant_eos: bool,
) !RoleMaskedWindowScore {
    if (step_nlls.len == 0) return error.EmptyScoredTargetMask;

    var full_sum: f64 = 0.0;
    var scored_cnt: usize = 0;
    var asst_sum: f64 = 0.0;
    var asst_cnt: usize = 0;
    var excl_cnt: usize = 0;
    var is_chat_win = false;

    if (window_roles_opt) |roles| {
        if (roles.len < prompt_len + step_nlls.len) return error.RoleMaskLengthMismatch;
        for (roles[0 .. prompt_len + step_nlls.len]) |r| {
            if (r >= ROLE_TEMPLATE_CONTROL and r <= ROLE_ASSISTANT_EOS) {
                is_chat_win = true;
                break;
            }
        }
        for (step_nlls, 0..) |nll, step| {
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            const r = roles[prompt_len + step];
            if (r == ROLE_SEPARATOR or r == ROLE_PADDING) {
                excl_cnt += 1;
                continue;
            }
            full_sum += nll;
            scored_cnt += 1;
            if (r == ROLE_ASSISTANT_CONTENT or (include_assistant_eos and r == ROLE_ASSISTANT_EOS)) {
                asst_sum += nll;
                asst_cnt += 1;
            }
        }
        if (scored_cnt == 0) return error.EmptyScoredTargetMask;
    } else {
        for (step_nlls) |nll| {
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            full_sum += nll;
        }
        scored_cnt = step_nlls.len;
    }

    return .{
        .full_nll_sum = full_sum,
        .scored_tokens = scored_cnt,
        .mean_nll = full_sum / @as(f64, @floatFromInt(scored_cnt)),
        .asst_nll_sum = asst_sum,
        .asst_tokens = asst_cnt,
        .excluded_sep_pad_tokens = excl_cnt,
        .is_chat_window = is_chat_win,
    };
}

pub fn aggregateMaskedWindowScores(window_scores: []const RoleMaskedWindowScore) RoleMaskedAggregateScore {
    var total_nll: f64 = 0.0;
    var total_targets: usize = 0;
    var worst_nll: f64 = -std.math.inf(f64);
    var chat_asst_sum: f64 = 0.0;
    var chat_asst_toks: usize = 0;
    var chat_full_sum: f64 = 0.0;
    var chat_full_toks: usize = 0;
    var excl_sep_pad: usize = 0;

    for (window_scores) |ws| {
        total_nll += ws.full_nll_sum;
        total_targets += ws.scored_tokens;
        if (ws.mean_nll > worst_nll) worst_nll = ws.mean_nll;
        excl_sep_pad += ws.excluded_sep_pad_tokens;
        if (ws.asst_tokens > 0) {
            chat_asst_sum += ws.asst_nll_sum;
            chat_asst_toks += ws.asst_tokens;
        }
        if (ws.is_chat_window) {
            chat_full_sum += ws.full_nll_sum;
            chat_full_toks += ws.scored_tokens;
        }
    }

    const mean_nll = if (total_targets > 0) total_nll / @as(f64, @floatFromInt(total_targets)) else 0.0;
    const chat_asst_nll = if (chat_asst_toks > 0) chat_asst_sum / @as(f64, @floatFromInt(chat_asst_toks)) else 0.0;
    const chat_full_nll = if (chat_full_toks > 0) chat_full_sum / @as(f64, @floatFromInt(chat_full_toks)) else 0.0;
    return .{
        .total_targets = total_targets,
        .mean_nll = mean_nll,
        .ppl = if (total_targets > 0) @exp(mean_nll) else 0.0,
        .worst_window_ppl = if (window_scores.len > 0) @exp(worst_nll) else 0.0,
        .chat_assistant_only_nll = chat_asst_nll,
        .chat_assistant_only_ppl = if (chat_asst_toks > 0) @exp(chat_asst_nll) else 0.0,
        .chat_assistant_only_tokens = chat_asst_toks,
        .chat_full_transcript_nll = chat_full_nll,
        .chat_full_transcript_ppl = if (chat_full_toks > 0) @exp(chat_full_nll) else 0.0,
        .chat_full_transcript_tokens = chat_full_toks,
        .excluded_sep_pad_tokens = excl_sep_pad,
    };
}

pub const PrefillProfileCounters = metal.photon_runtime.PrefillProfileCounters;

/// Formats a single-line prefill synchronization & timing breakdown for diagnostic profiling.
pub fn formatPrefillProfileLine(
    allocator: std.mem.Allocator,
    label: []const u8,
    prompt_len: usize,
    window_idx: ?usize,
    p: PrefillProfileCounters,
) ![]u8 {
    const total_ms = @as(f64, @floatFromInt(p.total_prefill_ns)) / 1_000_000.0;
    const wait_ms = @as(f64, @floatFromInt(p.gpu_wait_ns)) / 1_000_000.0;
    const gpu_ms = @as(f64, @floatFromInt(p.gpu_kernel_ns)) / 1_000_000.0;
    const cpu_rt_ms = @as(f64, @floatFromInt(p.cpu_routing_ns)) / 1_000_000.0;
    const roll_ms = @as(f64, @floatFromInt(p.encoder_rollover_ns)) / 1_000_000.0;
    const util_pct = p.gpuUtilization() * 100.0;
    if (window_idx) |wi| {
        return std.fmt.allocPrint(
            allocator,
            "[PREFILL_PROFILE] label={s} win={d} T={d} cbs={d} syncs={d} (enc_roll={d} route_rb={d} other={d}) total_ms={d:.2} gpu_wait_ms={d:.2} gpu_kernel_ms={d:.2} gpu_util_pct={d:.1} cpu_route_ms={d:.2} enc_roll_ms={d:.2}",
            .{ label, wi, prompt_len, p.command_buffers_submitted, p.gpu_sync_waits, p.encoder_rollover_syncs, p.routing_readback_syncs, p.other_syncs, total_ms, wait_ms, gpu_ms, util_pct, cpu_rt_ms, roll_ms },
        );
    }
    return std.fmt.allocPrint(
        allocator,
        "[PREFILL_PROFILE] label={s} T={d} cbs={d} syncs={d} (enc_roll={d} route_rb={d} other={d}) total_ms={d:.2} gpu_wait_ms={d:.2} gpu_kernel_ms={d:.2} gpu_util_pct={d:.1} cpu_route_ms={d:.2} enc_roll_ms={d:.2}",
        .{ label, prompt_len, p.command_buffers_submitted, p.gpu_sync_waits, p.encoder_rollover_syncs, p.routing_readback_syncs, p.other_syncs, total_ms, wait_ms, gpu_ms, util_pct, cpu_rt_ms, roll_ms },
    );
}

/// Prints a single-line prefill synchronization & timing breakdown to stderr.
pub fn printPrefillProfile(
    label: []const u8,
    prompt_len: usize,
    window_idx: ?usize,
    p: PrefillProfileCounters,
) void {
    const total_ms = @as(f64, @floatFromInt(p.total_prefill_ns)) / 1_000_000.0;
    const wait_ms = @as(f64, @floatFromInt(p.gpu_wait_ns)) / 1_000_000.0;
    const gpu_ms = @as(f64, @floatFromInt(p.gpu_kernel_ns)) / 1_000_000.0;
    const cpu_rt_ms = @as(f64, @floatFromInt(p.cpu_routing_ns)) / 1_000_000.0;
    const roll_ms = @as(f64, @floatFromInt(p.encoder_rollover_ns)) / 1_000_000.0;
    const util_pct = p.gpuUtilization() * 100.0;
    if (window_idx) |wi| {
        std.debug.print(
            "[PREFILL_PROFILE] label={s} win={d} T={d} cbs={d} syncs={d} (enc_roll={d} route_rb={d} other={d}) total_ms={d:.2} gpu_wait_ms={d:.2} gpu_kernel_ms={d:.2} gpu_util_pct={d:.1} cpu_route_ms={d:.2} enc_roll_ms={d:.2}\n",
            .{ label, wi, prompt_len, p.command_buffers_submitted, p.gpu_sync_waits, p.encoder_rollover_syncs, p.routing_readback_syncs, p.other_syncs, total_ms, wait_ms, gpu_ms, util_pct, cpu_rt_ms, roll_ms },
        );
    } else {
        std.debug.print(
            "[PREFILL_PROFILE] label={s} T={d} cbs={d} syncs={d} (enc_roll={d} route_rb={d} other={d}) total_ms={d:.2} gpu_wait_ms={d:.2} gpu_kernel_ms={d:.2} gpu_util_pct={d:.1} cpu_route_ms={d:.2} enc_roll_ms={d:.2}\n",
            .{ label, prompt_len, p.command_buffers_submitted, p.gpu_sync_waits, p.encoder_rollover_syncs, p.routing_readback_syncs, p.other_syncs, total_ms, wait_ms, gpu_ms, util_pct, cpu_rt_ms, roll_ms },
        );
    }
    const stage_sum = p.stage_lower_enc_proj_ns + p.stage_gdn_layers_ns + p.stage_p6_stage1_extrema_shortlist_ns +
        p.stage_p6_stage2_score_ns + p.stage_p6_submod_select_bg_emit_ns + p.stage_p6_sdpa_frontier_ns +
        p.stage_block_commit_summary_quant_ns + p.stage_cache_dir_blits_sync_ns;
    if (stage_sum > 0) {
        std.debug.print(
            "  [PREFILL_STAGES] lower_enc_proj={d:.2}ms gdn={d:.2}ms s1_ext_sl={d:.2}ms s2_score={d:.2}ms submod_bg={d:.2}ms sdpa={d:.2}ms blk_commit={d:.2}ms dir_blit_sync={d:.2}ms\n",
            .{
                @as(f64, @floatFromInt(p.stage_lower_enc_proj_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_gdn_layers_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_p6_stage1_extrema_shortlist_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_p6_stage2_score_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_p6_submod_select_bg_emit_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_p6_sdpa_frontier_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_block_commit_summary_quant_ns)) / 1_000_000.0,
                @as(f64, @floatFromInt(p.stage_cache_dir_blits_sync_ns)) / 1_000_000.0,
            },
        );
    }
}

pub const AllocationScopeError = error{
    InvalidAllocationScope,
    ContextExceedsSessionCapacity,
    SessionCapacityExceedsRfrtLimit,
    AllocationScopeOverflow,
};

/// Explicit Phase VII allocation scope separating prompt length, scored span, last consumed
/// position, explicit allocation padding, session capacity, and checkpoint RFRT limit.
pub const AllocationScope = struct {
    prompt_len: usize = 0,
    cont_len: usize = 0,
    scored_len: usize = 0,
    last_pos_consumed: usize = 0,
    alloc_padding: usize = 0,
    requested_max_context: usize = 0,
    session_capacity: usize = 0,
    rfrt_limit: usize = 0,
    auto_padded: bool = false,

    pub fn resolve(
        prompt_len: usize,
        cont_len: usize,
        requested_max_context: usize,
        alloc_padding: usize,
        rfrt_limit: usize,
        strict_context_limit: bool,
    ) AllocationScopeError!AllocationScope {
        const scored_len = std.math.add(usize, prompt_len, cont_len) catch return error.AllocationScopeOverflow;
        if (prompt_len == 0 or scored_len == 0) return error.InvalidAllocationScope;
        const last_pos_consumed = scored_len - 1;

        var session_capacity: usize = undefined;
        var auto_padded = false;
        if (strict_context_limit) {
            if (requested_max_context < scored_len) return error.ContextExceedsSessionCapacity;
            session_capacity = requested_max_context;
        } else {
            const min_padded = std.math.add(usize, scored_len, alloc_padding) catch return error.AllocationScopeOverflow;
            session_capacity = @max(requested_max_context, min_padded);
            auto_padded = session_capacity > requested_max_context;
        }
        if (rfrt_limit > 0 and session_capacity > rfrt_limit) {
            return error.SessionCapacityExceedsRfrtLimit;
        }
        return .{
            .prompt_len = prompt_len,
            .cont_len = cont_len,
            .scored_len = scored_len,
            .last_pos_consumed = last_pos_consumed,
            .alloc_padding = alloc_padding,
            .requested_max_context = requested_max_context,
            .session_capacity = session_capacity,
            .rfrt_limit = rfrt_limit,
            .auto_padded = auto_padded,
        };
    }
};

pub const PhaseMemoryWatermarks = struct {
    m_init_bytes: u64 = 0,
    m_prefill_bytes: u64 = 0,
    m_post_release_bytes: u64 = 0,
    m_decode_bytes: u64 = 0,
    m_peak_bytes: u64 = 0,
    m_final_bytes: u64 = 0,
    peak_bound_kind: metal.PeakBoundKind = .sampled_lower_bound,

    pub fn fromRecorder(rec: *const metal.MemoryTelemetryRecorder, sum: *const metal.MemorySummary) PhaseMemoryWatermarks {
        var init_b: u64 = 0;
        var post_rel_b: u64 = 0;
        for (rec.phases.items) |pr| {
            if (pr.phase == .session_init and pr.os.proc_phys_footprint_bytes > init_b) {
                init_b = pr.os.proc_phys_footprint_bytes;
            }
            if (pr.phase == .post_lower_encoder_release and pr.os.proc_phys_footprint_bytes > post_rel_b) {
                post_rel_b = pr.os.proc_phys_footprint_bytes;
            }
        }
        const m_pref = if (sum.m_prefill_phys_bytes > 0) sum.m_prefill_phys_bytes else @max(init_b, sum.m_steady_phys_bytes);
        const m_peak = if (sum.cold_load_observed) sum.m_peak_cold_phys_bytes else @max(sum.m_peak_runtime_phys_bytes, sum.m_peak_cold_phys_bytes);
        const bound_kind = if (sum.cold_load_observed) sum.cold_peak_bound_kind else sum.runtime_peak_bound_kind;
        return .{
            .m_init_bytes = init_b,
            .m_prefill_bytes = m_pref,
            .m_post_release_bytes = post_rel_b,
            .m_decode_bytes = sum.m_steady_phys_bytes,
            .m_peak_bytes = m_peak,
            .m_final_bytes = sum.m_final_phys_bytes,
            .peak_bound_kind = bound_kind,
        };
    }
};

pub const MultiWindowEvalResult = struct {
    allocator: std.mem.Allocator,
    model_label: []const u8,
    n_windows: usize,
    prompt_len: usize,
    cont_len: usize,
    total_targets: usize,
    target_hash: [64]u8,
    mean_nll: f64,
    ppl: f64,
    worst_window_ppl: f64,
    per_window_nll: []f64,
    chat_assistant_only_nll: f64 = 0.0,
    chat_assistant_only_ppl: f64 = 0.0,
    chat_assistant_only_tokens: usize = 0,
    chat_full_transcript_nll: f64 = 0.0,
    chat_full_transcript_ppl: f64 = 0.0,
    chat_full_transcript_tokens: usize = 0,
    excluded_sep_pad_tokens: usize = 0,
    prefill_ms_median: f64,
    decode_tok_s: f64,
    ordinary_p50_ms: f64,
    ordinary_p95_ms: f64,
    boundary_p50_ms: f64,
    boundary_p95_ms: f64,
    lower_enc_decode_dispatches: u64 = 0,
    router_refresh_events: u64 = 0,
    recall_blocks_materialized: u64 = 0,
    recall_blocks_reused: u64 = 0,
    one_softmax_bg_dispatches: u64 = 0,
    one_softmax_bg_chunks_attended: u64 = 0,
    recall_replayed_tokens: u64 = 0,
    compressed_kv_hits: u64 = 0,
    compressed_kv_misses: u64 = 0,
    compressed_kv_bg_demoted_misses: u64 = 0,
    compressed_kv_fallback_blocks: u64 = 0,
    p6_eligible_blocks_sum: u64 = 0,
    p6_shortlist_total: u64 = 0,
    p6_shortlist_resident: u64 = 0,
    p6_selected_total: u64 = 0,
    p6_selected_resident: u64 = 0,
    p6_selected_evicted: u64 = 0,
    p6_delivered_exact_blocks: u64 = 0,
    p6_delivered_bg_nodes: u64 = 0,
    p6_bg_overflow_drops: u64 = 0,
    allocation_scope: AllocationScope = .{},
    memory_watermarks: PhaseMemoryWatermarks = .{},
    host_phys_footprint_bytes: u64 = 0,
    metal_tracked_bytes: u64 = 0,
    metal_driver_bytes: u64 = 0,
    memory_summary: metal.MemorySummary = .{},
    prefill_profile: PrefillProfileCounters = .{},
    wall_ms: f64 = 0,

    pub fn deinit(self: *MultiWindowEvalResult) void {
        self.allocator.free(self.per_window_nll);
    }
};

pub fn evalMultiWindowNative(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
) !MultiWindowEvalResult {
    return evalMultiWindowNativeWithOpts(allocator, io, device, photon_kernels, rfrt_path, win_set, prompt_len, cont_len, .f32, 0);
}

pub fn evalMultiWindowNativeWithOpts(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    kv_precision: metal.KvPrecision,
    max_prefill_chunk_override: usize,
) !MultiWindowEvalResult {
    return evalMultiWindowNativeWithRoleMasks(
        allocator,
        io,
        device,
        photon_kernels,
        rfrt_path,
        win_set,
        prompt_len,
        cont_len,
        kv_precision,
        max_prefill_chunk_override,
        null,
        false,
    );
}

pub fn evalMultiWindowNativeWithRoleMasks(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    kv_precision: metal.KvPrecision,
    max_prefill_chunk_override: usize,
    role_masks: ?[]const []const u8,
    include_assistant_eos: bool,
) !MultiWindowEvalResult {
    var mem_rec = try metal.MemoryTelemetryRecorder.init(
        allocator,
        device,
        metal.memory_telemetry.DEFAULT_POLL_CADENCE_MS,
    );
    defer mem_rec.deinit();
    try mem_rec.recordPhase(.baseline, 0, null);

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

    return evalMultiWindowNativeLoadedWithRecorder(
        allocator,
        device,
        photon_kernels,
        &q38_kernels,
        &int8_kernels,
        &loaded.weights,
        win_set,
        prompt_len,
        cont_len,
        kv_precision,
        max_prefill_chunk_override,
        role_masks,
        include_assistant_eos,
        &mem_rec,
    );
}

/// Verified fast-native comparator (`native_hybrid_exact`, Phase VII §3.1): constructs `main`'s
/// `Qwen38HybridPhotonSession` with `recall_mode = .exact`, `recall_top_k = 64` (dense exact NAX
/// prefill + GQA-6 Split-K INT8/FP32 decode), `load_drafter = false`, `load_mtp = false`,
/// `max_verify_tokens = 1`, batch 1, cold, over identical manifest windows and role masks.
pub fn evalMultiWindowNativeHybridExactWithRoleMasks(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    kv_precision: metal.KvPrecision,
    max_prefill_chunk_override: usize,
    role_masks: ?[]const []const u8,
    include_assistant_eos: bool,
) !MultiWindowEvalResult {
    const t0 = nowNs();
    const nw = win_set.windows.len;
    if (role_masks) |rm| {
        if (rm.len != nw) return error.RoleMaskLengthMismatch;
    }

    var mem_rec = try metal.MemoryTelemetryRecorder.init(
        allocator,
        device,
        metal.memory_telemetry.DEFAULT_POLL_CADENCE_MS,
    );
    defer mem_rec.deinit();
    try mem_rec.recordPhase(.baseline, 0, null);

    var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
    defer q38_kernels.deinit();
    var int8_kernels = try Int8KernelLib.init(device);
    defer int8_kernels.deinit();

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, device, rfrt_path, .{
        .verify_checksum = false,
        .load_hybrid_coarse = true,
        .load_mtp = false,
        .load_vision = false,
        .load_drafter = false,
    });
    defer loaded.deinit();
    const cw = &(loaded.coarse_weights orelse return error.InvalidArgument);
    try mem_rec.recordPhase(.post_load, 0, loaded.weights.memoryBreakdown(device));
    mem_rec.markRuntimeScopeStart();

    const alloc_scope = try AllocationScope.resolve(
        prompt_len,
        cont_len,
        prompt_len + cont_len,
        64,
        loaded.weights.config.max_position_embeddings,
        false,
    );
    const pref_chunk: usize = if (max_prefill_chunk_override > 0)
        max_prefill_chunk_override
    else if (prompt_len >= 512)
        512
    else
        64;

    var hcfg = loaded.hcfg;
    hcfg.recall_mode = .exact;
    hcfg.recall_top_k = qwen38.DEFAULT_RECALL_TOP_K;
    hcfg.exact_dense_max_tokens = @max(hcfg.exact_dense_max_tokens, alloc_scope.session_capacity);
    hcfg.fine_kv_format = if (kv_precision == .f32) .f32 else .i8;

    var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
        allocator,
        device,
        photon_kernels,
        &q38_kernels,
        &int8_kernels,
        &loaded.weights,
        cw,
        hcfg,
        alloc_scope.session_capacity,
        1,
        pref_chunk,
    );
    var sess_deinited = false;
    defer if (!sess_deinited) sess.deinit();
    std.debug.print(
        "  [alloc/native_hybrid_exact] prompt_len={d} scored_len={d} last_pos={d} session_cap={d} rfrt_limit={d} pad={d} kv={s} chunk={d} recall=exact top_k={d} max_verify=1\n",
        .{ alloc_scope.prompt_len, alloc_scope.scored_len, alloc_scope.last_pos_consumed, alloc_scope.session_capacity, alloc_scope.rfrt_limit, alloc_scope.alloc_padding, kv_precision.name(), pref_chunk, hcfg.recall_top_k },
    );
    try mem_rec.recordPhase(.session_init, 0, null);

    const per_win = try allocator.alloc(f64, nw);
    errdefer allocator.free(per_win);
    const win_scores = try allocator.alloc(RoleMaskedWindowScore, nw);
    defer allocator.free(win_scores);
    const step_nlls = try allocator.alloc(f64, cont_len);
    defer allocator.free(step_nlls);
    const pref_ms = try allocator.alloc(f64, nw);
    defer allocator.free(pref_ms);

    var ord_lat: std.ArrayList(f64) = .empty;
    defer ord_lat.deinit(allocator);
    var bnd_lat: std.ArrayList(f64) = .empty;
    defer bnd_lat.deinit(allocator);

    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var total_dec_ns: i128 = 0;
    var total_dec_steps: usize = 0;
    const decode_sample_stride: usize = 16;

    for (win_set.windows, 0..) |w, wi| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);
        if (w.tokens.len < prompt_len + cont_len) return error.WindowTooShort;
        const prompt = w.tokens[0..prompt_len];
        const cont = w.tokens[prompt_len .. prompt_len + cont_len];
        tgt_hasher.update(std.mem.sliceAsBytes(cont));

        mem_rec.setWindowIndex(@intCast(wi));
        try sess.reset();
        if (wi > 0) {
            try mem_rec.recordPhase(.post_reset, 0, null);
        }
        try mem_rec.recordPhase(.prefill_alloc, 0, null);
        const tp = nowNs();
        var lg = try sess.prefill(prompt);
        pref_ms[wi] = elapsedMs(tp);
        try mem_rec.recordPhase(.post_prefill_pre_release, 0, null);

        for (0..cont_len) |step| {
            const nll = nllFromLogitsF64(lg, cont[step]);
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            step_nlls[step] = nll;
            if (step + 1 < cont_len) {
                const ts = nowNs();
                lg = try sess.decodeStep(cont[step]);
                const dt = nowNs() -| ts;
                total_dec_ns += dt;
                total_dec_steps += 1;
                const ms = @as(f64, @floatFromInt(dt)) / 1_000_000.0;
                if ((prompt_len + step + 1) % 4 == 0) {
                    try bnd_lat.append(allocator, ms);
                } else {
                    try ord_lat.append(allocator, ms);
                }
            }
            if ((step % decode_sample_stride == 0) or (step + 1 == cont_len)) {
                try mem_rec.recordPhase(.decode_sample, @intCast(step), null);
            }
        }
        const ws = try scoreWindowStepNllsWithRoleMask(
            step_nlls,
            if (role_masks) |rm| rm[wi] else null,
            prompt_len,
            include_assistant_eos,
        );
        win_scores[wi] = ws;
        per_win[wi] = ws.mean_nll;
    }

    var dig: [32]u8 = undefined;
    tgt_hasher.final(&dig);
    var hex: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (dig, 0..) |b, i| {
        hex[i * 2] = digits[b >> 4];
        hex[i * 2 + 1] = digits[b & 0x0f];
    }

    std.mem.sort(f64, pref_ms, {}, std.sort.asc(f64));
    std.mem.sort(f64, ord_lat.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, bnd_lat.items, {}, std.sort.asc(f64));

    const agg = aggregateMaskedWindowScores(win_scores);
    const dec_ms = @as(f64, @floatFromInt(total_dec_ns)) / 1_000_000.0;

    try mem_rec.recordPhase(.post_drain, 0, null);
    const legacy_phys = Device.hostPhysFootprintBytes();
    const legacy_tracked = device.accounting.totalAllocatedBytes();
    const legacy_driver = device.driverCurrentAllocatedBytes();

    sess.deinit();
    sess_deinited = true;
    try mem_rec.recordPhase(.post_deinit, 0, loaded.weights.memoryBreakdown(device));
    const mem_summary = try mem_rec.finishAndSummarize();
    const mem_wm = PhaseMemoryWatermarks.fromRecorder(&mem_rec, &mem_summary);

    return .{
        .allocator = allocator,
        .model_label = "native_hybrid_exact",
        .n_windows = nw,
        .prompt_len = prompt_len,
        .cont_len = cont_len,
        .total_targets = agg.total_targets,
        .target_hash = hex,
        .mean_nll = agg.mean_nll,
        .ppl = agg.ppl,
        .worst_window_ppl = agg.worst_window_ppl,
        .per_window_nll = per_win,
        .chat_assistant_only_nll = agg.chat_assistant_only_nll,
        .chat_assistant_only_ppl = agg.chat_assistant_only_ppl,
        .chat_assistant_only_tokens = agg.chat_assistant_only_tokens,
        .chat_full_transcript_nll = agg.chat_full_transcript_nll,
        .chat_full_transcript_ppl = agg.chat_full_transcript_ppl,
        .chat_full_transcript_tokens = agg.chat_full_transcript_tokens,
        .excluded_sep_pad_tokens = agg.excluded_sep_pad_tokens,
        .prefill_ms_median = quantileSorted(pref_ms, 0.5),
        .decode_tok_s = if (dec_ms > 0.0) (@as(f64, @floatFromInt(total_dec_steps)) * 1000.0) / dec_ms else 0.0,
        .ordinary_p50_ms = quantileSorted(ord_lat.items, 0.5),
        .ordinary_p95_ms = quantileSorted(ord_lat.items, 0.95),
        .boundary_p50_ms = quantileSorted(bnd_lat.items, 0.5),
        .boundary_p95_ms = quantileSorted(bnd_lat.items, 0.95),
        .allocation_scope = alloc_scope,
        .memory_watermarks = mem_wm,
        .host_phys_footprint_bytes = legacy_phys,
        .metal_tracked_bytes = legacy_tracked,
        .metal_driver_bytes = legacy_driver,
        .memory_summary = mem_summary,
        .wall_ms = elapsedMs(t0),
    };
}

pub fn evalMultiWindowNativeLoaded(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    q38_kernels: *const qwen38.Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    weights: *const qwen38.Qwen38MetalWeights,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
) !MultiWindowEvalResult {
    return evalMultiWindowNativeLoadedWithRoleMasks(allocator, device, photon_kernels, q38_kernels, int8_kernels, weights, win_set, prompt_len, cont_len, .f32, 0, null, false);
}

pub fn evalMultiWindowNativeLoadedWithOpts(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    q38_kernels: *const qwen38.Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    weights: *const qwen38.Qwen38MetalWeights,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    kv_precision: metal.KvPrecision,
    max_prefill_chunk_override: usize,
) !MultiWindowEvalResult {
    return evalMultiWindowNativeLoadedWithRoleMasks(allocator, device, photon_kernels, q38_kernels, int8_kernels, weights, win_set, prompt_len, cont_len, kv_precision, max_prefill_chunk_override, null, false);
}

pub fn evalMultiWindowNativeLoadedWithRoleMasks(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    q38_kernels: *const qwen38.Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    weights: *const qwen38.Qwen38MetalWeights,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    kv_precision: metal.KvPrecision,
    max_prefill_chunk_override: usize,
    role_masks: ?[]const []const u8,
    include_assistant_eos: bool,
) !MultiWindowEvalResult {
    return evalMultiWindowNativeLoadedWithRecorder(
        allocator,
        device,
        photon_kernels,
        q38_kernels,
        int8_kernels,
        weights,
        win_set,
        prompt_len,
        cont_len,
        kv_precision,
        max_prefill_chunk_override,
        role_masks,
        include_assistant_eos,
        null,
    );
}

fn evalMultiWindowNativeLoadedWithRecorder(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    q38_kernels: *const qwen38.Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    weights: *const qwen38.Qwen38MetalWeights,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    kv_precision: metal.KvPrecision,
    max_prefill_chunk_override: usize,
    role_masks: ?[]const []const u8,
    include_assistant_eos: bool,
    external_mem_rec: ?*metal.MemoryTelemetryRecorder,
) !MultiWindowEvalResult {
    const t0 = nowNs();
    const nw = win_set.windows.len;
    if (role_masks) |rm| {
        if (rm.len != nw) return error.RoleMaskLengthMismatch;
    }

    var owned_mem_rec: ?metal.MemoryTelemetryRecorder = if (external_mem_rec == null)
        try metal.MemoryTelemetryRecorder.init(
            allocator,
            device,
            metal.memory_telemetry.DEFAULT_POLL_CADENCE_MS,
        )
    else
        null;
    defer if (owned_mem_rec) |*r| r.deinit();
    const mem_rec: *metal.MemoryTelemetryRecorder = external_mem_rec orelse &owned_mem_rec.?;
    try mem_rec.recordPhase(.post_load, 0, weights.memoryBreakdown(device));
    mem_rec.markRuntimeScopeStart();

    const alloc_scope = try AllocationScope.resolve(
        prompt_len,
        cont_len,
        prompt_len + cont_len,
        64,
        weights.config.max_position_embeddings,
        false,
    );
    const max_seq = alloc_scope.session_capacity;
    const pref_chunk: usize = if (max_prefill_chunk_override > 0)
        max_prefill_chunk_override
    else if (prompt_len >= 512)
        512
    else
        64;
    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, q38_kernels, int8_kernels, weights, .{
        .max_seq = max_seq,
        .max_prefill_chunk = pref_chunk,
        .kv_precision = kv_precision,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    var sess_deinited = false;
    defer if (!sess_deinited) sess.deinit();
    std.debug.print(
        "  [alloc/native] prompt_len={d} scored_len={d} last_pos={d} session_cap={d} rfrt_limit={d} pad={d} kv={s} chunk={d} max_verify=1\n",
        .{ alloc_scope.prompt_len, alloc_scope.scored_len, alloc_scope.last_pos_consumed, alloc_scope.session_capacity, alloc_scope.rfrt_limit, alloc_scope.alloc_padding, kv_precision.name(), pref_chunk },
    );
    try mem_rec.recordPhase(.session_init, 0, sess.memoryBreakdown());

    const per_win = try allocator.alloc(f64, nw);
    errdefer allocator.free(per_win);
    const win_scores = try allocator.alloc(RoleMaskedWindowScore, nw);
    defer allocator.free(win_scores);
    const step_nlls = try allocator.alloc(f64, cont_len);
    defer allocator.free(step_nlls);
    const pref_ms = try allocator.alloc(f64, nw);
    defer allocator.free(pref_ms);

    var ord_lat: std.ArrayList(f64) = .empty;
    defer ord_lat.deinit(allocator);
    var bnd_lat: std.ArrayList(f64) = .empty;
    defer bnd_lat.deinit(allocator);

    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var total_dec_ns: i128 = 0;
    var total_dec_steps: usize = 0;
    const decode_sample_stride: usize = 16;

    for (win_set.windows, 0..) |w, wi| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);
        if (w.tokens.len < prompt_len + cont_len) return error.WindowTooShort;
        const prompt = w.tokens[0..prompt_len];
        const cont = w.tokens[prompt_len .. prompt_len + cont_len];
        tgt_hasher.update(std.mem.sliceAsBytes(cont));

        mem_rec.setWindowIndex(@intCast(wi));
        sess.reset();
        if (wi > 0) {
            try mem_rec.recordPhase(.post_reset, 0, sess.memoryBreakdown());
        }
        try mem_rec.recordPhase(.prefill_alloc, 0, sess.memoryBreakdown());
        const tp = nowNs();
        var lg = try sess.prefill(prompt);
        pref_ms[wi] = elapsedMs(tp);
        try mem_rec.recordPhase(.post_prefill_pre_release, 0, sess.memoryBreakdown());

        for (0..cont_len) |step| {
            const nll = nllFromLogitsF64(lg, cont[step]);
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            step_nlls[step] = nll;
            if (step + 1 < cont_len) {
                const ts = nowNs();
                lg = try sess.decodeStep(cont[step]);
                const dt = nowNs() -| ts;
                total_dec_ns += dt;
                total_dec_steps += 1;
                const ms = @as(f64, @floatFromInt(dt)) / 1_000_000.0;
                if ((prompt_len + step + 1) % 4 == 0) {
                    try bnd_lat.append(allocator, ms);
                } else {
                    try ord_lat.append(allocator, ms);
                }
            }
            if ((step % decode_sample_stride == 0) or (step + 1 == cont_len)) {
                const bd: ?metal.SubsystemBreakdown = if (step + 1 == cont_len) sess.memoryBreakdown() else null;
                try mem_rec.recordPhase(.decode_sample, @intCast(step), bd);
            }
        }
        const ws = try scoreWindowStepNllsWithRoleMask(
            step_nlls,
            if (role_masks) |rm| rm[wi] else null,
            prompt_len,
            include_assistant_eos,
        );
        win_scores[wi] = ws;
        per_win[wi] = ws.mean_nll;
    }

    var dig: [32]u8 = undefined;
    tgt_hasher.final(&dig);
    var hex: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (dig, 0..) |b, i| {
        hex[i * 2] = digits[b >> 4];
        hex[i * 2 + 1] = digits[b & 0x0f];
    }

    std.mem.sort(f64, pref_ms, {}, std.sort.asc(f64));
    std.mem.sort(f64, ord_lat.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, bnd_lat.items, {}, std.sort.asc(f64));

    const agg = aggregateMaskedWindowScores(win_scores);
    const dec_ms = @as(f64, @floatFromInt(total_dec_ns)) / 1_000_000.0;

    try mem_rec.recordPhase(.post_drain, 0, sess.memoryBreakdown());
    const legacy_phys = Device.hostPhysFootprintBytes();
    const legacy_tracked = device.accounting.totalAllocatedBytes();
    const legacy_driver = device.driverCurrentAllocatedBytes();

    sess.deinit();
    sess_deinited = true;
    try mem_rec.recordPhase(.post_deinit, 0, weights.memoryBreakdown(device));
    const mem_summary = try mem_rec.finishAndSummarize();
    const mem_wm = PhaseMemoryWatermarks.fromRecorder(mem_rec, &mem_summary);

    return .{
        .allocator = allocator,
        .model_label = "native_hint8",
        .n_windows = nw,
        .prompt_len = prompt_len,
        .cont_len = cont_len,
        .total_targets = agg.total_targets,
        .target_hash = hex,
        .mean_nll = agg.mean_nll,
        .ppl = agg.ppl,
        .worst_window_ppl = agg.worst_window_ppl,
        .per_window_nll = per_win,
        .chat_assistant_only_nll = agg.chat_assistant_only_nll,
        .chat_assistant_only_ppl = agg.chat_assistant_only_ppl,
        .chat_assistant_only_tokens = agg.chat_assistant_only_tokens,
        .chat_full_transcript_nll = agg.chat_full_transcript_nll,
        .chat_full_transcript_ppl = agg.chat_full_transcript_ppl,
        .chat_full_transcript_tokens = agg.chat_full_transcript_tokens,
        .excluded_sep_pad_tokens = agg.excluded_sep_pad_tokens,
        .prefill_ms_median = quantileSorted(pref_ms, 0.5),
        .decode_tok_s = if (dec_ms > 0.0) (@as(f64, @floatFromInt(total_dec_steps)) * 1000.0) / dec_ms else 0.0,
        .ordinary_p50_ms = quantileSorted(ord_lat.items, 0.5),
        .ordinary_p95_ms = quantileSorted(ord_lat.items, 0.95),
        .boundary_p50_ms = quantileSorted(bnd_lat.items, 0.5),
        .boundary_p95_ms = quantileSorted(bnd_lat.items, 0.95),
        .allocation_scope = alloc_scope,
        .memory_watermarks = mem_wm,
        .host_phys_footprint_bytes = legacy_phys,
        .metal_tracked_bytes = legacy_tracked,
        .metal_driver_bytes = legacy_driver,
        .memory_summary = mem_summary,
        .wall_ms = elapsedMs(t0),
    };
}

pub const PhotonEvalConfig = struct {
    mode: generation.GenerationMode = .rec_gen,
    recall_k: u32 = 16,
    bg_mode: generation.OneSoftmaxBgMode = .none,
    bg_log_w_bias: f32 = 0.0,
    router_mode: generation.SparseRouterMode = .lightning_indexer,
    router_seed: u64 = 2026_0301,
    router_refresh_interval: u32 = 1,
    router_inv_temp: f32 = 1.0,
    router_hybrid_alpha: f32 = 0.5,
    router_min_layer_frac: f32 = 0.5,
    use_fused_hint8_decode: bool = false,
    max_context_tokens: usize = 4096,
    alloc_padding: usize = 64,
    strict_context_limit: bool = false,
    recall_repr_mode: generation.RecallRepresentationMode = .stateless_halo,
    recall_halo_blocks: u32 = 1,
    recall_kv_cache_cap_mib: u32 = 256,
    bg_adaptive_top_m: u32 = 32,
    capture_exact_kv_diagnostic: bool = false,
    phase5_prefill_mode: generation.session.Phase5PrefillMode = .legacy_swa,
    prefill_group_q: u32 = 32,
    local_swa_window_override: ?u32 = null,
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
    weights_mut: ?*metal.MetalPhotonWeights = null,
    /// Optional per-window Schema v3 role-mask byte slices (`ChatTokenRole` enum values).
    /// When set, excludes `.separator` (7) and `.padding` (8) from primary NLL/PPL and computes
    /// dual-masked chat assistant-only vs full-transcript NLL/PPL separately.
    role_masks: ?[]const []const u8 = null,
    include_assistant_eos: bool = false,
    profile_prefill: bool = false,
    memory_poll_cadence_ms: u32 = metal.memory_telemetry.DEFAULT_POLL_CADENCE_MS,
    memory_decode_sample_stride: u32 = 16,
    /// Optional pre-load external recorder (captures `.baseline` before RFRT load -> `cold_load_observed=true`).
    /// When `null`, creates a post-load recorder (`cold_load_observed=false`).
    external_mem_rec: ?*metal.MemoryTelemetryRecorder = null,
};

pub fn evalMultiWindowPhoton(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    win_set: *const DocumentWindowSet,
    prompt_len: usize,
    cont_len: usize,
    eval_cfg: PhotonEvalConfig,
    label: []const u8,
) !MultiWindowEvalResult {
    const t0 = nowNs();
    const alloc_scope = try AllocationScope.resolve(
        prompt_len,
        cont_len,
        eval_cfg.max_context_tokens,
        eval_cfg.alloc_padding,
        @as(usize, gpu_w.checkpoint_max_seq_len),
        eval_cfg.strict_context_limit,
    );
    const max_ctx = alloc_scope.session_capacity;

    var owned_mem_rec: ?metal.MemoryTelemetryRecorder = if (eval_cfg.external_mem_rec == null)
        try metal.MemoryTelemetryRecorder.init(
            allocator,
            device,
            eval_cfg.memory_poll_cadence_ms,
        )
    else
        null;
    defer if (owned_mem_rec) |*r| r.deinit();
    const mem_rec: *metal.MemoryTelemetryRecorder = eval_cfg.external_mem_rec orelse &owned_mem_rec.?;
    try mem_rec.recordPhotonPhase(.post_load, 0, gpu_w, null, &.{}, &.{});
    mem_rec.markRuntimeScopeStart();

    var sess = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = eval_cfg.mode,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = eval_cfg.recall_k,
        .one_softmax_bg_mode = eval_cfg.bg_mode,
        .bg_log_w_bias = eval_cfg.bg_log_w_bias,
        .sparse_router_mode = eval_cfg.router_mode,
        .router_seed = eval_cfg.router_seed,
        .router_refresh_interval = eval_cfg.router_refresh_interval,
        .router_inv_temp = eval_cfg.router_inv_temp,
        .router_hybrid_alpha = eval_cfg.router_hybrid_alpha,
        .router_min_layer_frac = eval_cfg.router_min_layer_frac,
        .use_fused_hint8_decode = eval_cfg.use_fused_hint8_decode,
        .recall_repr_mode = eval_cfg.recall_repr_mode,
        .recall_halo_blocks = eval_cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = eval_cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = eval_cfg.bg_adaptive_top_m,
        .capture_exact_kv_diagnostic = eval_cfg.capture_exact_kv_diagnostic,
        .phase5_prefill_mode = eval_cfg.phase5_prefill_mode,
        .prefill_group_q = eval_cfg.prefill_group_q,
        .local_swa_window_override = eval_cfg.local_swa_window_override,
        .p5_pin_sink_blocks = eval_cfg.p5_pin_sink_blocks,
        .p5_router_mode = eval_cfg.p5_router_mode,
        .p5_cache_policy = eval_cfg.p5_cache_policy,
        .compressed_kv_miss_policy = eval_cfg.p5_miss_policy,
        .p5_max_visited_nodes = eval_cfg.p5_max_visited_nodes,
        .p5_adaptive_k_min = eval_cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = eval_cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = eval_cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = eval_cfg.p5_query_pool_len,
        .p5_max_bg_nodes = eval_cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = eval_cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = eval_cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = eval_cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = eval_cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = eval_cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = eval_cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = eval_cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = eval_cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = eval_cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = eval_cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = eval_cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = eval_cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = eval_cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = eval_cfg.p6_sticky_resident_only,
        .p6_retention_policy = eval_cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = eval_cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = eval_cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = eval_cfg.p7_fast_prefill,
        .p6_bg_expand_budget = eval_cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = eval_cfg.p6_decode_router_refresh,
    });
    var sess_deinited = false;
    defer if (!sess_deinited) sess.deinit();
    mem_rec.bindPhotonObjects(gpu_w, &sess);
    defer if (!sess_deinited) mem_rec.bindPhotonObjects(gpu_w, null);
    sess.attachMemoryHook(mem_rec.asPhaseHook());
    defer if (!sess_deinited) sess.attachMemoryHook(null);
    try mem_rec.recordPhotonPhase(.session_init, 0, gpu_w, &sess, &.{}, &.{});

    const nw = win_set.windows.len;
    if (eval_cfg.role_masks) |rm| {
        if (rm.len != nw) return error.RoleMaskLengthMismatch;
    }
    const per_win = try allocator.alloc(f64, nw);
    errdefer allocator.free(per_win);
    const win_scores = try allocator.alloc(RoleMaskedWindowScore, nw);
    defer allocator.free(win_scores);
    const step_nlls = try allocator.alloc(f64, cont_len);
    defer allocator.free(step_nlls);
    const pref_ms = try allocator.alloc(f64, nw);
    defer allocator.free(pref_ms);

    var ord_lat: std.ArrayList(f64) = .empty;
    defer ord_lat.deinit(allocator);
    var bnd_lat: std.ArrayList(f64) = .empty;
    defer bnd_lat.deinit(allocator);

    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var total_dec_ns: i128 = 0;
    var total_dec_steps: usize = 0;
    var lower_disp: u64 = 0;
    var refresh_ev: u64 = 0;
    var mat_blks: u64 = 0;
    var reuse_blks: u64 = 0;
    var bg_disp: u64 = 0;
    var bg_chunks: u64 = 0;
    var rep_toks: u64 = 0;
    var ckv_hits: u64 = 0;
    var ckv_misses: u64 = 0;
    var ckv_bg_demoted: u64 = 0;
    var ckv_fb_blks: u64 = 0;
    var p6_elig_sum: u64 = 0;
    var p6_sl_tot: u64 = 0;
    var p6_sl_res: u64 = 0;
    var p6_sel_tot: u64 = 0;
    var p6_sel_res: u64 = 0;
    var p6_sel_ev: u64 = 0;
    var p6_deliv_ex: u64 = 0;
    var p6_deliv_bg: u64 = 0;
    var p6_bg_ovf: u64 = 0;
    var prefill_prof = PrefillProfileCounters{};

    std.debug.print(
        "  [alloc/{s}] prompt_len={d} scored_len={d} last_pos={d} req_max_ctx={d} session_cap={d} rfrt_limit={d} pad={d} auto_padded={} router={s} repr={s} cap_mib={d}\n",
        .{ label, alloc_scope.prompt_len, alloc_scope.scored_len, alloc_scope.last_pos_consumed, alloc_scope.requested_max_context, alloc_scope.session_capacity, alloc_scope.rfrt_limit, alloc_scope.alloc_padding, alloc_scope.auto_padded, @tagName(eval_cfg.router_mode), @tagName(eval_cfg.recall_repr_mode), eval_cfg.recall_kv_cache_cap_mib },
    );

    const decode_sample_stride: usize = @max(@as(usize, eval_cfg.memory_decode_sample_stride), 1);

    for (win_set.windows, 0..) |w, wi| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);
        if (w.tokens.len < prompt_len + cont_len) return error.WindowTooShort;
        const prompt = w.tokens[0..prompt_len];
        const cont = w.tokens[prompt_len .. prompt_len + cont_len];
        tgt_hasher.update(std.mem.sliceAsBytes(cont));

        mem_rec.setWindowIndex(@intCast(wi));
        sess.gpu_stats.reset();
        const gs_before = sess.gpu_stats;
        const tp = nowNs();
        try sess.prefill(prompt);
        pref_ms[wi] = elapsedMs(tp);
        try mem_rec.recordPhotonPhase(.post_prefill_pre_release, 0, gpu_w, &sess, &.{}, &.{});
        const win_prof = sess.prefillProfile();
        prefill_prof.addFrom(win_prof);
        if (eval_cfg.profile_prefill or eval_cfg.p7_profile_prefill_stages) {
            printPrefillProfile(label, prompt_len, wi, win_prof);
        }
        if (eval_cfg.mode == .rec_gen) {
            if ((eval_cfg.release_lower_enc_weights or nw == 1) and wi + 1 == nw) {
                if (eval_cfg.weights_mut) |w_mut| {
                    _ = sess.releaseLowerEncodersAndWeights(w_mut);
                } else {
                    _ = sess.releaseLowerEncoders();
                }
            } else {
                _ = sess.releaseLowerEncoders();
            }
            try mem_rec.recordPhotonPhase(.post_lower_encoder_release, 0, gpu_w, &sess, &.{}, &.{});
        }

        for (0..cont_len) |step| {
            const lg = try sess.nextLogits();
            const nll = nllFromLogitsF64(lg, cont[step]);
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            step_nlls[step] = nll;
            if (step + 1 < cont_len) {
                const ts = nowNs();
                _ = try sess.stepForcedToken(cont[step]);
                const dt = nowNs() -| ts;
                total_dec_ns += dt;
                total_dec_steps += 1;
                const ms = @as(f64, @floatFromInt(dt)) / 1_000_000.0;
                if ((prompt_len + step + 1) % 4 == 0) {
                    try bnd_lat.append(allocator, ms);
                } else {
                    try ord_lat.append(allocator, ms);
                }
            }
            if ((step % decode_sample_stride == 0) or (step + 1 == cont_len)) {
                const bd: ?metal.SubsystemBreakdown = if (step + 1 == cont_len)
                    metal.capturePhotonBreakdown(device, gpu_w, &sess, &.{}, &.{})
                else
                    null;
                try mem_rec.recordPhase(.decode_sample, @intCast(step), bd);
            }
        }
        const ws = try scoreWindowStepNllsWithRoleMask(
            step_nlls,
            if (eval_cfg.role_masks) |rm| rm[wi] else null,
            prompt_len,
            eval_cfg.include_assistant_eos,
        );
        win_scores[wi] = ws;
        per_win[wi] = ws.mean_nll;
        const gs_win = try metal.photon_runtime.MetalGpuStats.diffChecked(sess.gpu_stats, gs_before);
        lower_disp += gs_win.lower_encoder_decode_dispatches;
        refresh_ev += sess.routerRefreshEvents();
        mat_blks += gs_win.recall_blocks_materialized;
        reuse_blks += gs_win.recall_blocks_reused;
        bg_disp += gs_win.one_softmax_bg_dispatches;
        bg_chunks += gs_win.one_softmax_bg_chunks_attended;
        rep_toks += gs_win.recall_replayed_tokens;
        ckv_hits += gs_win.compressed_kv_hits;
        ckv_misses += gs_win.compressed_kv_misses;
        ckv_bg_demoted += gs_win.compressed_kv_bg_demoted_misses;
        ckv_fb_blks += gs_win.compressed_kv_fallback_blocks;
        p6_elig_sum += gs_win.p6_eligible_blocks_sum;
        p6_sl_tot += gs_win.p6_shortlist_total;
        p6_sl_res += gs_win.p6_shortlist_resident;
        p6_sel_tot += gs_win.p6_selected_total;
        p6_sel_res += gs_win.p6_selected_resident;
        p6_sel_ev += gs_win.p6_selected_evicted;
        p6_deliv_ex += gs_win.p6_delivered_exact_blocks;
        p6_deliv_bg += gs_win.p6_delivered_bg_nodes;
        p6_bg_ovf += gs_win.p6_bg_overflow_drops;
    }

    var dig: [32]u8 = undefined;
    tgt_hasher.final(&dig);
    var hex: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (dig, 0..) |b, i| {
        hex[i * 2] = digits[b >> 4];
        hex[i * 2 + 1] = digits[b & 0x0f];
    }

    std.mem.sort(f64, pref_ms, {}, std.sort.asc(f64));
    std.mem.sort(f64, ord_lat.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, bnd_lat.items, {}, std.sort.asc(f64));

    const agg = aggregateMaskedWindowScores(win_scores);
    const dec_ms = @as(f64, @floatFromInt(total_dec_ns)) / 1_000_000.0;

    try mem_rec.recordPhotonPhase(.post_drain, 0, gpu_w, &sess, &.{}, &.{});
    const legacy_phys = Device.hostPhysFootprintBytes();
    const legacy_tracked = device.accounting.totalAllocatedBytes();
    const legacy_driver = device.driverCurrentAllocatedBytes();

    mem_rec.bindPhotonObjects(gpu_w, null);
    sess.attachMemoryHook(null);
    sess.deinit();
    sess_deinited = true;
    try mem_rec.recordPhotonPhase(.post_deinit, 0, gpu_w, null, &.{}, &.{});
    const mem_summary = try mem_rec.finishAndSummarize();
    const mem_wm = PhaseMemoryWatermarks.fromRecorder(mem_rec, &mem_summary);

    return .{
        .allocator = allocator,
        .model_label = label,
        .n_windows = nw,
        .prompt_len = prompt_len,
        .cont_len = cont_len,
        .total_targets = agg.total_targets,
        .target_hash = hex,
        .mean_nll = agg.mean_nll,
        .ppl = agg.ppl,
        .worst_window_ppl = agg.worst_window_ppl,
        .per_window_nll = per_win,
        .chat_assistant_only_nll = agg.chat_assistant_only_nll,
        .chat_assistant_only_ppl = agg.chat_assistant_only_ppl,
        .chat_assistant_only_tokens = agg.chat_assistant_only_tokens,
        .chat_full_transcript_nll = agg.chat_full_transcript_nll,
        .chat_full_transcript_ppl = agg.chat_full_transcript_ppl,
        .chat_full_transcript_tokens = agg.chat_full_transcript_tokens,
        .excluded_sep_pad_tokens = agg.excluded_sep_pad_tokens,
        .prefill_ms_median = quantileSorted(pref_ms, 0.5),
        .decode_tok_s = if (dec_ms > 0.0) (@as(f64, @floatFromInt(total_dec_steps)) * 1000.0) / dec_ms else 0.0,
        .ordinary_p50_ms = quantileSorted(ord_lat.items, 0.5),
        .ordinary_p95_ms = quantileSorted(ord_lat.items, 0.95),
        .boundary_p50_ms = quantileSorted(bnd_lat.items, 0.5),
        .boundary_p95_ms = quantileSorted(bnd_lat.items, 0.95),
        .lower_enc_decode_dispatches = lower_disp,
        .router_refresh_events = refresh_ev,
        .recall_blocks_materialized = mat_blks,
        .recall_blocks_reused = reuse_blks,
        .one_softmax_bg_dispatches = bg_disp,
        .one_softmax_bg_chunks_attended = bg_chunks,
        .recall_replayed_tokens = rep_toks,
        .compressed_kv_hits = ckv_hits,
        .compressed_kv_misses = ckv_misses,
        .compressed_kv_bg_demoted_misses = ckv_bg_demoted,
        .compressed_kv_fallback_blocks = ckv_fb_blks,
        .p6_eligible_blocks_sum = p6_elig_sum,
        .p6_shortlist_total = p6_sl_tot,
        .p6_shortlist_resident = p6_sl_res,
        .p6_selected_total = p6_sel_tot,
        .p6_selected_resident = p6_sel_res,
        .p6_selected_evicted = p6_sel_ev,
        .p6_delivered_exact_blocks = p6_deliv_ex,
        .p6_delivered_bg_nodes = p6_deliv_bg,
        .p6_bg_overflow_drops = p6_bg_ovf,
        .allocation_scope = alloc_scope,
        .memory_watermarks = mem_wm,
        .host_phys_footprint_bytes = legacy_phys,
        .metal_tracked_bytes = legacy_tracked,
        .metal_driver_bytes = legacy_driver,
        .memory_summary = mem_summary,
        .prefill_profile = prefill_prof,
        .wall_ms = elapsedMs(t0),
    };
}

// ============================================================================
// P3-G1 & P3-G2: RULER-Style Multi-Needle & 7-Control Oracle Diagnostic Suite
// ============================================================================

pub const NeedleTrial = struct {
    trial_id: usize,
    is_multi: bool,
    prompt_tokens: []u32,
    expected_codes: [2][]u8,
    num_codes: usize,
    target_blocks: [4]u32,
    num_target_blocks: usize,
    eligible_blocks: usize,
    phase_offset: usize,

    pub fn deinit(self: *NeedleTrial, allocator: std.mem.Allocator) void {
        allocator.free(self.prompt_tokens);
        for (0..self.num_codes) |i| allocator.free(self.expected_codes[i]);
    }
};

pub const NeedleTrialOutcome = struct {
    trial_id: usize,
    answer_correct: bool,
    recall_block_at_k: f64,
    hit_at_k: bool,
    all_required_hit: bool,
    mrr: f64,
    eligible_blocks: usize,
    selected_count: usize,
    prefill_ms: f64,
    decode_tok_s: f64,
    lower_enc_decode_dispatches: u64,
};

pub const NeedleSuiteSummary = struct {
    allocator: std.mem.Allocator,
    control_name: []const u8,
    n_trials: usize,
    answer_pass: usize,
    answer_acc: f64,
    mean_recall_block: f64,
    hit_at_k_rate: f64,
    all_required_hit_rate: f64,
    mean_mrr: f64,
    mean_eligible_blocks: f64,
    mean_prefill_ms: f64,
    mean_decode_tok_s: f64,
    total_lower_enc_dispatches: u64,
    outcomes: []NeedleTrialOutcome,

    pub fn deinit(self: *NeedleSuiteSummary) void {
        self.allocator.free(self.outcomes);
    }
};

const FILLER_SENTENCES = [_][]const u8{
    "The archival survey catalogs seasonal barometer readings across northern coastal stations during winter storms. ",
    "Regional forestry reports note steady timber growth along granite ridges where meltwater feeds shallow basins. ",
    "Maritime shipping schedules adjust departure intervals whenever tidal currents shift near the outer breakwater. ",
    "Geologists inspecting stratified limestone beds record fossilized bivalves embedded between thin volcanic ash seams. ",
    "Municipal water engineers calibrate pressure valves before autumn maintenance begins across the older aqueduct network. ",
    "Astronomical almanacs tabulate lunar libration angles alongside transit timings for observers at mid-latitude domes. ",
    "Botanical glasshouses regulate daytime humidity using louvered vents and shaded glass panels during summer months. ",
    "Railway dispatch manuals standardize lantern signals for freight sidings operating through dense valley fog. ",
};

const KEY_TAGS = [_][]const u8{
    "AMBER-FOX",     "COBALT-OWL",   "CRIMSON-ELK",   "EMERALD-JAY",
    "GRANITE-RAM",   "INDIGO-YAK",   "JASPER-COD",    "MARBLE-BEE",
    "NICKEL-ANT",    "OCHRE-BAT",    "QUARTZ-EEL",    "SILVER-APE",
    "TOPAZ-HEN",     "UMBER-PUG",    "VIOLET-GNU",    "ZIRCON-KOI",
    "BASALT-FIN",    "CEDAR-WASP",   "FLINT-MOTH",    "IVORY-SEAL",
    "LAUREL-CRAB",   "MAPLE-NEWT",   "OPAL-IBIS",     "SLATE-WREN",
};

const DISTRACTOR_TAGS = [_][]const u8{
    "AMBER-DOG",     "COBALT-HEN",   "CRIMSON-YAK",   "EMERALD-COD",
    "GRANITE-FOX",   "INDIGO-OWL",   "JASPER-ELK",    "MARBLE-JAY",
    "NICKEL-RAM",    "OCHRE-ANT",    "QUARTZ-BAT",    "SILVER-EEL",
};

/// Builds `n_trials` deterministic, RULER-style distant needle tasks spanning all `B = 16` phase offsets,
/// plausible near-matching distractors, zero suffix/local repetition, and exact BPE-verified `target_blocks`.
pub fn buildNeedleTrials(
    allocator: std.mem.Allocator,
    bpe: *const model.BpeTokenizer,
    n_trials: usize,
    min_filler_sentences: usize,
    swa_window: usize,
    block_size: usize,
    seed: u64,
    include_multi_needle: bool,
) ![]NeedleTrial {
    var trials = try allocator.alloc(NeedleTrial, n_trials);
    var init_n: usize = 0;
    errdefer {
        for (trials[0..init_n]) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    var rng = splitMix64(seed);
    for (0..n_trials) |ti| {
        rng = splitMix64(rng);
        const is_multi = include_multi_needle and ((ti % 4) == 3);
        const phase_pad_words = ti % block_size; // systematically sweeps all B=16 phase offsets!

        const tag1 = KEY_TAGS[ti % KEY_TAGS.len];
        const tag2 = KEY_TAGS[(ti + 7) % KEY_TAGS.len];
        const dist_tag = DISTRACTOR_TAGS[ti % DISTRACTOR_TAGS.len];

        rng = splitMix64(rng);
        const code1_num: u32 = 100000 + @as(u32, @intCast(rng % 899999));
        rng = splitMix64(rng);
        const code2_num: u32 = 100000 + @as(u32, @intCast(rng % 899999));
        rng = splitMix64(rng);
        const dist_num: u32 = 100000 + @as(u32, @intCast(rng % 899999));

        const code1 = try std.fmt.allocPrint(allocator, "{d}", .{code1_num});
        errdefer allocator.free(code1);
        const code2 = if (is_multi) try std.fmt.allocPrint(allocator, "{d}", .{code2_num}) else try allocator.dupe(u8, "");
        errdefer allocator.free(code2);

        // Assemble prompt piece-by-piece in exact BPE token stream to record exact block spans!
        var toks: std.ArrayList(u32) = .empty;
        errdefer toks.deinit(allocator);

        // Phase-shifting prefix (wrapped in Qwen3 ChatML user turn for direct non-thinking answers)
        var pre_buf: std.ArrayList(u8) = .empty;
        defer pre_buf.deinit(allocator);
        try pre_buf.appendSlice(allocator, "<|im_start|>user\nArchive log record");
        for (0..phase_pad_words) |pi| {
            try pre_buf.appendSlice(allocator, if ((pi & 1) == 0) " alpha" else " beta");
        }
        try pre_buf.appendSlice(allocator, ". ");
        // Place needle 1 at varied early/mid depth (1..8 sentences into document)
        const pre_sents = 1 + (ti % 6);
        for (0..pre_sents) |si| {
            try pre_buf.appendSlice(allocator, FILLER_SENTENCES[(ti + si) % FILLER_SENTENCES.len]);
        }
        const pre_ids = try bpe.encode(allocator, pre_buf.items);
        defer allocator.free(pre_ids);
        try toks.appendSlice(allocator, pre_ids);

        // Needle 1 exact token span
        const n1_start = toks.items.len;
        const n1_str = try std.fmt.allocPrint(allocator, "CRITICAL ENTRY: The verified passkey for {s} is {s}. ", .{ tag1, code1 });
        defer allocator.free(n1_str);
        const n1_ids = try bpe.encode(allocator, n1_str);
        defer allocator.free(n1_ids);
        try toks.appendSlice(allocator, n1_ids);
        const n1_end = toks.items.len;

        // Mid filler + plausible near-matching distractor!
        var mid_buf: std.ArrayList(u8) = .empty;
        defer mid_buf.deinit(allocator);
        const mid_sents = @max(min_filler_sentences / 3, 6);
        for (0..mid_sents) |si| {
            try mid_buf.appendSlice(allocator, FILLER_SENTENCES[(ti + si + 3) % FILLER_SENTENCES.len]);
        }
        const dist_str = try std.fmt.allocPrint(allocator, "NOTE: The revoked passkey for {s} was {d}. ", .{ dist_tag, dist_num });
        defer allocator.free(dist_str);
        try mid_buf.appendSlice(allocator, dist_str);
        const mid_ids = try bpe.encode(allocator, mid_buf.items);
        defer allocator.free(mid_ids);
        try toks.appendSlice(allocator, mid_ids);

        var n2_start: usize = 0;
        var n2_end: usize = 0;
        if (is_multi) {
            n2_start = toks.items.len;
            const n2_str = try std.fmt.allocPrint(allocator, "CRITICAL ENTRY: The verified passkey for {s} is {s}. ", .{ tag2, code2 });
            defer allocator.free(n2_str);
            const n2_ids = try bpe.encode(allocator, n2_str);
            defer allocator.free(n2_ids);
            try toks.appendSlice(allocator, n2_ids);
            n2_end = toks.items.len;
        }

        // Trailing filler guaranteeing >= 28 eligible blocks and zero target tokens in local SWA!
        var tail_buf: std.ArrayList(u8) = .empty;
        defer tail_buf.deinit(allocator);
        const tail_sents = @max(min_filler_sentences, 28);
        for (0..tail_sents) |si| {
            try tail_buf.appendSlice(allocator, FILLER_SENTENCES[(ti + si + 5) % FILLER_SENTENCES.len]);
        }
        const q_str = if (is_multi)
            try std.fmt.allocPrint(allocator, "\nQuestion: What are the verified passkeys for {s} and {s}? Reply with both 6-digit numbers only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{s}:", .{ tag1, tag2, tag1 })
        else
            try std.fmt.allocPrint(allocator, "\nQuestion: What is the verified passkey for {s}? Reply with the 6-digit number only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", .{tag1});
        defer allocator.free(q_str);
        try tail_buf.appendSlice(allocator, q_str);

        const tail_ids = try bpe.encode(allocator, tail_buf.items);
        defer allocator.free(tail_ids);
        try toks.appendSlice(allocator, tail_ids);

        // Compute exact eligible blocks at final prompt token `T_p - 1`
        const elig = photon.ops.eligibleRecallBlockCount((toks.items.len - 1) / block_size, block_size, swa_window);

        var tgt_blks: [4]u32 = @splat(0);
        var n_tgt: usize = 0;
        const addSpan = struct {
            fn f(start: usize, end: usize, b_sz: usize, out_arr: *[4]u32, cnt: *usize) void {
                if (end <= start) return;
                const b0 = start / b_sz;
                const b1 = (end - 1) / b_sz;
                var b = b0;
                while (b <= b1) : (b += 1) {
                    if (cnt.* >= 4) break;
                    const bu: u32 = @intCast(b);
                    var dup = false;
                    for (out_arr[0..cnt.*]) |ex| {
                        if (ex == bu) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        out_arr[cnt.*] = bu;
                        cnt.* += 1;
                    }
                }
            }
        }.f;

        // Annotate the exact needle payload span (tag + 6-digit passkey)
        const n1_code_start = if (n1_end >= 9) n1_end - 9 else n1_start;
        addSpan(n1_code_start, n1_end, block_size, &tgt_blks, &n_tgt);
        if (is_multi) {
            const n2_code_start = if (n2_end >= 9) n2_end - 9 else n2_start;
            addSpan(n2_code_start, n2_end, block_size, &tgt_blks, &n_tgt);
        }
        // Assert strictly outside local SWA!
        for (tgt_blks[0..n_tgt]) |tb| {
            std.debug.assert(tb < elig);
        }

        trials[ti] = .{
            .trial_id = ti,
            .is_multi = is_multi,
            .prompt_tokens = try toks.toOwnedSlice(allocator),
            .expected_codes = .{ code1, code2 },
            .num_codes = if (is_multi) 2 else 1,
            .target_blocks = tgt_blks,
            .num_target_blocks = n_tgt,
            .eligible_blocks = elig,
            .phase_offset = n1_code_start % block_size,
        };
        init_n += 1;
    }
    return trials;
}

fn greedyArgmax(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

pub fn checkNeedleAnswer(text: []const u8, trial: *const NeedleTrial) bool {
    for (0..trial.num_codes) |ci| {
        if (std.mem.indexOf(u8, text, trial.expected_codes[ci]) == null) return false;
    }
    return true;
}

fn computeBlockMrr(scores: []const f32, target_blocks: []const u32) f64 {
    if (scores.len == 0 or target_blocks.len == 0) return 0.0;
    var mn: f32 = scores[0];
    var mx: f32 = scores[0];
    for (scores[1..]) |sc| {
        if (sc < mn) mn = sc;
        if (sc > mx) mx = sc;
    }
    if (mx <= mn) return 0.0;
    var best_rank: usize = scores.len + 1;
    for (target_blocks) |tb| {
        if (tb >= scores.len) continue;
        const ts = scores[tb];
        var rank: usize = 1;
        for (scores, 0..) |sc, bi| {
            if (bi == tb) continue;
            if (sc > ts) rank += 1;
        }
        if (rank < best_rank) best_rank = rank;
    }
    if (best_rank > scores.len) return 0.0;
    return 1.0 / @as(f64, @floatFromInt(best_rank));
}

pub fn runNeedleSuiteNative(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    bpe: *const model.BpeTokenizer,
    trials: []const NeedleTrial,
    max_new_tokens: usize,
) !NeedleSuiteSummary {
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

    var max_p: usize = 0;
    for (trials) |t| {
        if (t.prompt_tokens.len > max_p) max_p = t.prompt_tokens.len;
    }
    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = max_p + max_new_tokens + 64,
        .max_prefill_chunk = if (max_p >= 512) 512 else 64,
        .kv_precision = .f32,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    const outcomes = try allocator.alloc(NeedleTrialOutcome, trials.len);
    errdefer allocator.free(outcomes);

    var pass_cnt: usize = 0;
    var sum_elig: f64 = 0.0;
    var sum_pref: f64 = 0.0;
    var sum_tps: f64 = 0.0;

    var gen_toks = try allocator.alloc(u32, max_new_tokens);
    defer allocator.free(gen_toks);

    for (trials, 0..) |*tr, idx| {
        const trial_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(trial_pool);
        sess.reset();
        const tp = nowNs();
        var lg = try sess.prefill(tr.prompt_tokens);
        const pref_ms = elapsedMs(tp);

        const td = nowNs();
        var n_gen: usize = 0;
        for (0..max_new_tokens) |s| {
            const tok = greedyArgmax(lg);
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < max_new_tokens) {
                lg = try sess.decodeStep(tok);
            }
        }
        const dec_ms = elapsedMs(td);
        const tps = if (dec_ms > 0.0) (@as(f64, @floatFromInt(n_gen)) * 1000.0) / dec_ms else 0.0;
        const text = try bpe.decode(allocator, gen_toks[0..n_gen]);
        defer allocator.free(text);

        const ok = checkNeedleAnswer(text, tr);
        if (ok) pass_cnt += 1;
        sum_elig += @floatFromInt(tr.eligible_blocks);
        sum_pref += pref_ms;
        sum_tps += tps;

        outcomes[idx] = .{
            .trial_id = tr.trial_id,
            .answer_correct = ok,
            .recall_block_at_k = 1.0,
            .hit_at_k = true,
            .all_required_hit = true,
            .mrr = 1.0,
            .eligible_blocks = tr.eligible_blocks,
            .selected_count = tr.eligible_blocks,
            .prefill_ms = pref_ms,
            .decode_tok_s = tps,
            .lower_enc_decode_dispatches = 0,
        };
    }
    const nf: f64 = @floatFromInt(@max(trials.len, 1));
    return .{
        .allocator = allocator,
        .control_name = "native_hint8",
        .n_trials = trials.len,
        .answer_pass = pass_cnt,
        .answer_acc = @as(f64, @floatFromInt(pass_cnt)) / nf,
        .mean_recall_block = 1.0,
        .hit_at_k_rate = 1.0,
        .all_required_hit_rate = 1.0,
        .mean_mrr = 1.0,
        .mean_eligible_blocks = sum_elig / nf,
        .mean_prefill_ms = sum_pref / nf,
        .mean_decode_tok_s = sum_tps / nf,
        .total_lower_enc_dispatches = 0,
        .outcomes = outcomes,
    };
}

pub fn runNeedleSuitePhoton(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    bpe: *const model.BpeTokenizer,
    trials: []const NeedleTrial,
    max_new_tokens: usize,
    eval_cfg: PhotonEvalConfig,
    control_name: []const u8,
) !NeedleSuiteSummary {
    var max_p: usize = 0;
    for (trials) |t| {
        if (t.prompt_tokens.len > max_p) max_p = t.prompt_tokens.len;
    }
    const max_ctx = @max(eval_cfg.max_context_tokens, max_p + max_new_tokens + 64);

    var sess = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = eval_cfg.mode,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = eval_cfg.recall_k,
        .one_softmax_bg_mode = eval_cfg.bg_mode,
        .bg_log_w_bias = eval_cfg.bg_log_w_bias,
        .sparse_router_mode = eval_cfg.router_mode,
        .router_seed = eval_cfg.router_seed,
        .router_refresh_interval = eval_cfg.router_refresh_interval,
        .router_inv_temp = eval_cfg.router_inv_temp,
        .router_hybrid_alpha = eval_cfg.router_hybrid_alpha,
        .router_min_layer_frac = eval_cfg.router_min_layer_frac,
        .use_fused_hint8_decode = eval_cfg.use_fused_hint8_decode,
        .recall_repr_mode = eval_cfg.recall_repr_mode,
        .recall_halo_blocks = eval_cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = eval_cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = eval_cfg.bg_adaptive_top_m,
        .capture_exact_kv_diagnostic = eval_cfg.capture_exact_kv_diagnostic,
        .phase5_prefill_mode = eval_cfg.phase5_prefill_mode,
        .prefill_group_q = eval_cfg.prefill_group_q,
        .local_swa_window_override = eval_cfg.local_swa_window_override,
        .p5_pin_sink_blocks = eval_cfg.p5_pin_sink_blocks,
        .p5_router_mode = eval_cfg.p5_router_mode,
        .p5_cache_policy = eval_cfg.p5_cache_policy,
        .compressed_kv_miss_policy = eval_cfg.p5_miss_policy,
        .p5_max_visited_nodes = eval_cfg.p5_max_visited_nodes,
        .p5_adaptive_k_min = eval_cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = eval_cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = eval_cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = eval_cfg.p5_query_pool_len,
        .p5_max_bg_nodes = eval_cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = eval_cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = eval_cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = eval_cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = eval_cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = eval_cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = eval_cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = eval_cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = eval_cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = eval_cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = eval_cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = eval_cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = eval_cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = eval_cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = eval_cfg.p6_sticky_resident_only,
        .p6_retention_policy = eval_cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = eval_cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = eval_cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = eval_cfg.p7_fast_prefill,
        .p6_bg_expand_budget = eval_cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = eval_cfg.p6_decode_router_refresh,
    });
    defer sess.deinit();

    const outcomes = try allocator.alloc(NeedleTrialOutcome, trials.len);
    errdefer allocator.free(outcomes);

    var pass_cnt: usize = 0;
    var sum_rec: f64 = 0.0;
    var hit_cnt: usize = 0;
    var all_hit_cnt: usize = 0;
    var sum_mrr: f64 = 0.0;
    var sum_elig: f64 = 0.0;
    var sum_pref: f64 = 0.0;
    var sum_tps: f64 = 0.0;
    var total_lower: u64 = 0;

    for (trials, 0..) |*tr, idx| {
        const trial_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(trial_pool);
        // Only `.needle_oracle` diagnostic mode receives target block annotations!
        if (eval_cfg.router_mode == .needle_oracle) {
            sess.config.oracle_target_blocks = tr.target_blocks[0..tr.num_target_blocks];
        } else {
            sess.config.oracle_target_blocks = &.{};
        }

        const tp = nowNs();
        try sess.prefill(tr.prompt_tokens);
        const pref_ms = elapsedMs(tp);
        if (eval_cfg.profile_prefill) {
            printPrefillProfile(control_name, tr.prompt_tokens.len, idx, sess.prefillProfile());
        }
        if (eval_cfg.mode == .rec_gen) {
            if ((eval_cfg.release_lower_enc_weights or trials.len == 1) and idx + 1 == trials.len) {
                if (eval_cfg.weights_mut) |w_mut| {
                    _ = sess.releaseLowerEncodersAndWeights(w_mut);
                } else {
                    _ = sess.releaseLowerEncoders();
                }
            } else {
                _ = sess.releaseLowerEncoders();
            }
        }

        // Capture exact selected recall blocks & router scores at prefill end (first answer token)!
        const sel_blks = sess.activeRecallBlocks();
        var hits: usize = 0;
        for (tr.target_blocks[0..tr.num_target_blocks]) |tb| {
            for (sel_blks) |sb| {
                if (sb == tb) {
                    hits += 1;
                    break;
                }
            }
        }
        const rec_ratio = if (tr.num_target_blocks > 0)
            @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(tr.num_target_blocks))
        else
            0.0;
        const hit_any = (hits > 0);
        const all_hit = (hits == tr.num_target_blocks and tr.num_target_blocks > 0);
        const scores_slice = try sess.lastRouterBlockScores();
        const mrr = computeBlockMrr(scores_slice, tr.target_blocks[0..tr.num_target_blocks]);

        const td = nowNs();
        var gen = try sess.generate(allocator, .{ .max_new_tokens = max_new_tokens });
        defer gen.deinit();
        const dec_ms = elapsedMs(td);
        const tps = if (dec_ms > 0.0) (@as(f64, @floatFromInt(gen.tokens.len)) * 1000.0) / dec_ms else 0.0;

        const text = try bpe.decode(allocator, gen.tokens);
        defer allocator.free(text);

        const ok = checkNeedleAnswer(text, tr);
        if (ok) pass_cnt += 1;
        sum_rec += rec_ratio;
        if (hit_any) hit_cnt += 1;
        if (all_hit) all_hit_cnt += 1;
        sum_mrr += mrr;
        sum_elig += @floatFromInt(tr.eligible_blocks);
        sum_pref += pref_ms;
        sum_tps += tps;
        total_lower += sess.gpu_stats.lower_encoder_decode_dispatches;

        outcomes[idx] = .{
            .trial_id = tr.trial_id,
            .answer_correct = ok,
            .recall_block_at_k = rec_ratio,
            .hit_at_k = hit_any,
            .all_required_hit = all_hit,
            .mrr = mrr,
            .eligible_blocks = tr.eligible_blocks,
            .selected_count = sel_blks.len,
            .prefill_ms = pref_ms,
            .decode_tok_s = tps,
            .lower_enc_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches,
        };
    }

    const nf: f64 = @floatFromInt(@max(trials.len, 1));
    return .{
        .allocator = allocator,
        .control_name = control_name,
        .n_trials = trials.len,
        .answer_pass = pass_cnt,
        .answer_acc = @as(f64, @floatFromInt(pass_cnt)) / nf,
        .mean_recall_block = sum_rec / nf,
        .hit_at_k_rate = @as(f64, @floatFromInt(hit_cnt)) / nf,
        .all_required_hit_rate = @as(f64, @floatFromInt(all_hit_cnt)) / nf,
        .mean_mrr = sum_mrr / nf,
        .mean_eligible_blocks = sum_elig / nf,
        .mean_prefill_ms = sum_pref / nf,
        .mean_decode_tok_s = sum_tps / nf,
        .total_lower_enc_dispatches = total_lower,
        .outcomes = outcomes,
    };
}

// ============================================================================
// P3-G0 / P3-G7: Upgraded General Capability Suite (Native vs PHOTON Parity)
// ============================================================================

pub const CapabilitySummary = struct {
    model_label: []const u8,
    math_pass: usize,
    math_total: usize,
    ifeval_pass: usize,
    ifeval_total: usize,
    code_pass: usize,
    code_total: usize,
    factual_pass: usize,
    factual_total: usize,
    total_lower_enc_dispatches: u64,
    wall_ms: f64,

    pub fn totalPass(self: CapabilitySummary) usize {
        return self.math_pass + self.ifeval_pass + self.code_pass + self.factual_pass;
    }

    pub fn totalTasks(self: CapabilitySummary) usize {
        return self.math_total + self.ifeval_total + self.code_total + self.factual_total;
    }
};

const MathTask = struct { name: []const u8, prompt: []const u8, expected: i64 };
const MATH_TASKS = [_]MathTask{
    .{ .name = "gsm_01", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA bakery packs 14 boxes with 18 muffins each, then sells 73 muffins. How many muffins remain?\nSolution:", .expected = 179 },
    .{ .name = "gsm_02", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA train travels at 65 km/h for 4 hours and then 80 km/h for 3 hours. What is the total distance in km?\nSolution:", .expected = 500 },
    .{ .name = "gsm_03", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nIf 7 notebooks cost 28 dollars, how much do 19 notebooks cost in dollars?\nSolution:", .expected = 76 },
    .{ .name = "gsm_04", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA warehouse holds 420 crates. Monday 135 crates ship out and Tuesday 88 new crates arrive. How many crates are now in the warehouse?\nSolution:", .expected = 373 },
    .{ .name = "gsm_05", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nWhat is (27 * 14) - (19 * 8)?\nSolution:", .expected = 226 },
    .{ .name = "gsm_06", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA rectangular garden is 24 meters long and 15 meters wide. What is its perimeter in meters?\nSolution:", .expected = 78 },
    .{ .name = "gsm_07", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nThree friends split 195 marbles equally, and one friend then gives away 17 marbles. How many marbles does that friend have left?\nSolution:", .expected = 48 },
    .{ .name = "gsm_08", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA factory builds 12 widgets per hour for 9 hours each day. How many widgets does it build in 5 days?\nSolution:", .expected = 540 },
    .{ .name = "gsm_09", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nIf x + 19 = 53, what is 3 * x?\nSolution:", .expected = 102 },
    .{ .name = "gsm_10", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA jacket originally costs 160 dollars and is discounted by 25 percent. What is the sale price in dollars?\nSolution:", .expected = 120 },
    .{ .name = "gsm_11", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nHow many minutes are in 6 hours and 45 minutes?\nSolution:", .expected = 405 },
    .{ .name = "gsm_12", .prompt = "Solve step by step and end with 'FINAL: <integer>'.\nA book has 312 pages. Maya reads 26 pages per day for 8 days. How many pages are left to read?\nSolution:", .expected = 104 },
};

const IfTask = struct {
    name: []const u8,
    prompt: []const u8,
    must_contain_a: []const u8,
    must_contain_b: []const u8,
    must_not: ?[]const u8,
};
const IF_TASKS = [_]IfTask{
    .{ .name = "if_json", .prompt = "Output a valid single-line JSON object with keys \"city\" and \"country\" for Kyoto, Japan.\nJSON: {", .must_contain_a = "\"Kyoto\"", .must_contain_b = "\"Japan\"", .must_not = null },
    .{ .name = "if_list3", .prompt = "List exactly 3 primary colors as a numbered list:\n1.", .must_contain_a = "2.", .must_contain_b = "3.", .must_not = "4." },
    .{ .name = "if_upper", .prompt = "Reply with the exact word CONFIRMED in all capital letters and nothing else.\nReply:", .must_contain_a = "CONFIRMED", .must_contain_b = "CONFIRMED", .must_not = "confirmed" },
    .{ .name = "if_csv", .prompt = "Write the three planets Mercury, Venus, Mars separated by commas on one line.\nLine:", .must_contain_a = "Mercury", .must_contain_b = "Mars", .must_not = null },
    .{ .name = "if_no_digit", .prompt = "Write the number seven as an English word without using any digits.\nWord:", .must_contain_a = "seven", .must_contain_b = "seven", .must_not = "7" },
    .{ .name = "if_xml", .prompt = "Wrap the word hello inside <tag> and </tag> XML tags.\nOutput:", .must_contain_a = "<tag>", .must_contain_b = "</tag>", .must_not = null },
    .{ .name = "if_kv", .prompt = "Format status as OK and code as 200 using key=value pairs.\nOutput:", .must_contain_a = "status=OK", .must_contain_b = "code=200", .must_not = null },
    .{ .name = "if_bool", .prompt = "Answer strictly TRUE or FALSE: Is 17 a prime number?\nAnswer:", .must_contain_a = "TRUE", .must_contain_b = "TRUE", .must_not = "FALSE" },
};

const CodeTask = struct { name: []const u8, prompt: []const u8, req_a: []const u8, req_b: []const u8 };
const CODE_TASKS = [_]CodeTask{
    .{ .name = "code_zig_bsearch", .prompt = "pub fn binarySearch(items: []const i32, target: i32) ?usize {\n    var low: usize = 0;\n    var high: usize = items.len;\n    while (low < high) {\n", .req_a = "mid", .req_b = "return" },
    .{ .name = "code_py_gcd", .prompt = "def gcd(a: int, b: int) -> int:\n    \"\"\"Return greatest common divisor using Euclid's algorithm.\"\"\"\n    while b != 0:\n", .req_a = "%", .req_b = "return" },
    .{ .name = "code_py_fib", .prompt = "def fib(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number iteratively.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n", .req_a = "a + b", .req_b = "return" },
    .{ .name = "code_c_sum", .prompt = "int array_sum(const int *arr, int n) {\n    int total = 0;\n    for (int i = 0; i < n; i++) {\n", .req_a = "total", .req_b = "return" },
    .{ .name = "code_py_palin", .prompt = "def is_palindrome(s: str) -> bool:\n    \"\"\"Return True if string s reads the same forwards and backwards.\"\"\"\n    return ", .req_a = "[::-1]", .req_b = "s" },
    .{ .name = "code_zig_max", .prompt = "pub fn maxSlice(items: []const i32) i32 {\n    var best = items[0];\n    for (items[1..]) |x| {\n", .req_a = "if", .req_b = "return best" },
};

const FactTask = struct { name: []const u8, prompt: []const u8, expected: []const u8, alt: ?[]const u8 };
const FACT_TASKS = [_]FactTask{
    .{ .name = "mc_01_cap_fr", .prompt = "Question: What is the capital of France?\nA) Lyon\nB) Paris\nC) Nice\nD) Bordeaux\nAnswer: ", .expected = "B", .alt = "Paris" },
    .{ .name = "mc_02_cap_jp", .prompt = "Question: What is the capital of Japan?\nA) Osaka\nB) Kyoto\nC) Tokyo\nD) Sapporo\nAnswer: ", .expected = "C", .alt = "Tokyo" },
    .{ .name = "mc_03_water", .prompt = "The chemical formula for water is", .expected = "H2O", .alt = "H\xe2\x82\x82O" },
    .{ .name = "mc_04_carbon", .prompt = "In chemistry, the element with atomic number 6 is", .expected = "carbon", .alt = "Carbon" },
    .{ .name = "mc_05_planet", .prompt = "Question: Which planet is known as the Red Planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn\nAnswer: ", .expected = "B", .alt = "Mars" },
    .{ .name = "mc_06_mito", .prompt = "Question: Which organelle generates most of a eukaryotic cell's ATP?\nA) Ribosome\nB) Mitochondrion\nC) Golgi apparatus\nD) Lysosome\nAnswer: ", .expected = "B", .alt = "Mitochondr" },
    .{ .name = "mc_07_tcp", .prompt = "Question: Which transport-layer protocol provides reliable, ordered byte streams?\nA) UDP\nB) ICMP\nC) TCP\nD) ARP\nAnswer: ", .expected = "C", .alt = "TCP" },
    .{ .name = "mc_08_algo", .prompt = "Question: What is the worst-case time complexity of merge sort on n elements?\nA) O(n)\nB) O(n log n)\nC) O(n^2)\nD) O(log n)\nAnswer: ", .expected = "B", .alt = "O(n log n)" },
    .{ .name = "mc_09_gold", .prompt = "The chemical symbol for gold is", .expected = "Au", .alt = null },
    .{ .name = "mc_10_boiling", .prompt = "At standard atmospheric pressure, pure water boils at", .expected = "100", .alt = "212" },
    .{ .name = "mc_11_newton", .prompt = "Question: In SI units, force is measured in:\nA) Joules\nB) Watts\nC) Newtons\nD) Pascals\nAnswer: ", .expected = "C", .alt = "Newton" },
    .{ .name = "mc_12_dna", .prompt = "Question: Which nitrogenous base pairs with adenine in DNA?\nA) Cytosine\nB) Guanine\nC) Thymine\nD) Uracil\nAnswer: ", .expected = "C", .alt = "Thymine" },
    .{ .name = "mc_13_ocean", .prompt = "Question: Which is the largest ocean on Earth?\nA) Atlantic\nB) Indian\nC) Arctic\nD) Pacific\nAnswer: ", .expected = "D", .alt = "Pacific" },
    .{ .name = "mc_14_binary", .prompt = "In binary, the decimal number 13 is written as", .expected = "1101", .alt = null },
    .{ .name = "mc_15_shakespeare", .prompt = "Question: Who wrote the play Hamlet?\nA) Charles Dickens\nB) William Shakespeare\nC) Christopher Marlowe\nD) Jane Austen\nAnswer: ", .expected = "B", .alt = "Shakespeare" },
    .{ .name = "mc_16_light", .prompt = "Question: Sound waves cannot travel through:\nA) Steel\nB) Water\nC) Air\nD) Vacuum\nAnswer: ", .expected = "D", .alt = "Vacuum" },
};

/// Strict final-integer parser for math tasks: looks for `FINAL:` marker first, otherwise takes
/// the LAST complete signed integer in the response (rejects incidental substring matches!).
pub fn parseFinalInteger(text: []const u8) ?i64 {
    const search_slice = if (std.mem.indexOf(u8, text, "FINAL:")) |idx|
        text[idx + 6 ..]
    else
        text;

    var last_val: ?i64 = null;
    var i: usize = 0;
    while (i < search_slice.len) {
        const ch = search_slice[i];
        const is_neg = (ch == '-' and i + 1 < search_slice.len and std.ascii.isDigit(search_slice[i + 1]));
        if (std.ascii.isDigit(ch) or is_neg) {
            const start = i;
            if (is_neg) i += 1;
            while (i < search_slice.len and (std.ascii.isDigit(search_slice[i]) or search_slice[i] == ',')) : (i += 1) {}
            // Strip commas into tiny stack buffer
            var num_buf: [32]u8 = undefined;
            var nb: usize = 0;
            for (search_slice[start..i]) |c| {
                if (c != ',' and nb < num_buf.len) {
                    num_buf[nb] = c;
                    nb += 1;
                }
            }
            if (std.fmt.parseInt(i64, num_buf[0..nb], 10)) |v| {
                last_val = v;
                if (std.mem.indexOf(u8, text, "FINAL:") != null) return v;
            } else |_| {}
        } else {
            i += 1;
        }
    }
    return last_val;
}

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    for (0..haystack.len - needle.len + 1) |s| {
        if (std.ascii.eqlIgnoreCase(haystack[s .. s + needle.len], needle)) return true;
    }
    return false;
}

fn evalMathText(text: []const u8, expected: i64) bool {
    const parsed = parseFinalInteger(text) orelse return false;
    return parsed == expected;
}

fn evalIfText(text: []const u8, task: IfTask) bool {
    if (std.mem.indexOf(u8, text, task.must_contain_a) == null) return false;
    if (std.mem.indexOf(u8, text, task.must_contain_b) == null) return false;
    if (task.must_not) |mn| {
        if (std.mem.indexOf(u8, text, mn) != null) return false;
    }
    return true;
}

fn evalCodeText(text: []const u8, task: CodeTask) bool {
    return (std.mem.indexOf(u8, text, task.req_a) != null) and
        (std.mem.indexOf(u8, text, task.req_b) != null);
}

fn evalFactText(text: []const u8, task: FactTask) bool {
    const trimmed = std.mem.trimStart(u8, text, " \t\r\n");
    if (task.expected.len == 1 and trimmed.len > 0 and std.ascii.toUpper(trimmed[0]) == task.expected[0]) {
        return true;
    }
    if (containsCaseInsensitive(text, task.expected)) return true;
    if (task.alt) |alt| {
        if (containsCaseInsensitive(text, alt)) return true;
    }
    return false;
}

fn generateNativeText(
    allocator: std.mem.Allocator,
    sess: *qwen38.Qwen38MetalSession,
    bpe: *const model.BpeTokenizer,
    prompt: []const u8,
    max_new_tokens: usize,
) ![]u8 {
    const task_pool = metal.c_abi.refract_metal_autorelease_pool_push();
    defer metal.c_abi.refract_metal_autorelease_pool_pop(task_pool);
    const p_ids = try bpe.encode(allocator, prompt);
    defer allocator.free(p_ids);
    sess.reset();
    var lg = try sess.prefill(p_ids);
    const out_ids = try allocator.alloc(u32, max_new_tokens);
    defer allocator.free(out_ids);
    for (0..max_new_tokens) |s| {
        const tok = greedyArgmax(lg);
        out_ids[s] = tok;
        if (s + 1 < max_new_tokens) lg = try sess.decodeStep(tok);
    }
    return bpe.decode(allocator, out_ids);
}

fn generatePhotonText(
    allocator: std.mem.Allocator,
    sess: *metal.MetalSession,
    bpe: *const model.BpeTokenizer,
    prompt: []const u8,
    max_new_tokens: usize,
) !struct { text: []u8, lower_disp: u64 } {
    const task_pool = metal.c_abi.refract_metal_autorelease_pool_push();
    defer metal.c_abi.refract_metal_autorelease_pool_pop(task_pool);
    const p_ids = try bpe.encode(allocator, prompt);
    defer allocator.free(p_ids);
    try sess.prefill(p_ids);
    if (sess.config.mode == .rec_gen) {
        _ = sess.releaseLowerEncoders();
    }
    var gen = try sess.generate(allocator, .{ .max_new_tokens = max_new_tokens });
    defer gen.deinit();
    const txt = try bpe.decode(allocator, gen.tokens);
    return .{ .text = txt, .lower_disp = sess.gpu_stats.lower_encoder_decode_dispatches };
}

pub fn runCapabilitySuiteNative(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    bpe: *const model.BpeTokenizer,
) !CapabilitySummary {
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

    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = 1024,
        .max_prefill_chunk = 64,
        .kv_precision = .f32,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    var mp: usize = 0;
    for (MATH_TASKS) |t| {
        const txt = try generateNativeText(allocator, &sess, bpe, t.prompt, 192);
        defer allocator.free(txt);
        if (evalMathText(txt, t.expected)) mp += 1;
    }
    var ip: usize = 0;
    for (IF_TASKS) |t| {
        const txt = try generateNativeText(allocator, &sess, bpe, t.prompt, 64);
        defer allocator.free(txt);
        if (evalIfText(txt, t)) ip += 1;
    }
    var cp: usize = 0;
    for (CODE_TASKS) |t| {
        const txt = try generateNativeText(allocator, &sess, bpe, t.prompt, 96);
        defer allocator.free(txt);
        if (evalCodeText(txt, t)) cp += 1;
    }
    var fp: usize = 0;
    for (FACT_TASKS) |t| {
        const txt = try generateNativeText(allocator, &sess, bpe, t.prompt, 24);
        defer allocator.free(txt);
        if (evalFactText(txt, t)) fp += 1;
    }
    return .{
        .model_label = "native_hint8",
        .math_pass = mp,
        .math_total = MATH_TASKS.len,
        .ifeval_pass = ip,
        .ifeval_total = IF_TASKS.len,
        .code_pass = cp,
        .code_total = CODE_TASKS.len,
        .factual_pass = fp,
        .factual_total = FACT_TASKS.len,
        .total_lower_enc_dispatches = 0,
        .wall_ms = elapsedMs(t0),
    };
}

pub fn runCapabilitySuitePhoton(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const metal.MetalPhotonWeights,
    bpe: *const model.BpeTokenizer,
    eval_cfg: PhotonEvalConfig,
    label: []const u8,
) !CapabilitySummary {
    const t0 = nowNs();
    var sess = try metal.MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = eval_cfg.mode,
        .max_context_tokens = 1024,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = eval_cfg.recall_k,
        .one_softmax_bg_mode = eval_cfg.bg_mode,
        .bg_log_w_bias = eval_cfg.bg_log_w_bias,
        .sparse_router_mode = eval_cfg.router_mode,
        .router_seed = eval_cfg.router_seed,
        .router_refresh_interval = eval_cfg.router_refresh_interval,
        .router_inv_temp = eval_cfg.router_inv_temp,
        .router_hybrid_alpha = eval_cfg.router_hybrid_alpha,
        .router_min_layer_frac = eval_cfg.router_min_layer_frac,
        .use_fused_hint8_decode = eval_cfg.use_fused_hint8_decode,
        .recall_repr_mode = eval_cfg.recall_repr_mode,
        .recall_halo_blocks = eval_cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = eval_cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = eval_cfg.bg_adaptive_top_m,
        .capture_exact_kv_diagnostic = eval_cfg.capture_exact_kv_diagnostic,
        .phase5_prefill_mode = eval_cfg.phase5_prefill_mode,
        .prefill_group_q = eval_cfg.prefill_group_q,
        .local_swa_window_override = eval_cfg.local_swa_window_override,
        .p5_pin_sink_blocks = eval_cfg.p5_pin_sink_blocks,
        .p5_router_mode = eval_cfg.p5_router_mode,
        .p5_cache_policy = eval_cfg.p5_cache_policy,
        .compressed_kv_miss_policy = eval_cfg.p5_miss_policy,
        .p5_max_visited_nodes = eval_cfg.p5_max_visited_nodes,
        .p5_adaptive_k_min = eval_cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = eval_cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = eval_cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = eval_cfg.p5_query_pool_len,
        .p5_max_bg_nodes = eval_cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = eval_cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = eval_cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = eval_cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = eval_cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = eval_cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = eval_cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = eval_cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = eval_cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = eval_cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = eval_cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = eval_cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = eval_cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = eval_cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = eval_cfg.p6_sticky_resident_only,
        .p6_retention_policy = eval_cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = eval_cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = eval_cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = eval_cfg.p7_fast_prefill,
        .p6_bg_expand_budget = eval_cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = eval_cfg.p6_decode_router_refresh,
    });
    defer sess.deinit();

    var lower_disp: u64 = 0;
    var mp: usize = 0;
    for (MATH_TASKS) |t| {
        const r = try generatePhotonText(allocator, &sess, bpe, t.prompt, 192);
        defer allocator.free(r.text);
        lower_disp += r.lower_disp;
        if (evalMathText(r.text, t.expected)) mp += 1;
    }
    var ip: usize = 0;
    for (IF_TASKS) |t| {
        const r = try generatePhotonText(allocator, &sess, bpe, t.prompt, 64);
        defer allocator.free(r.text);
        lower_disp += r.lower_disp;
        if (evalIfText(r.text, t)) ip += 1;
    }
    var cp: usize = 0;
    for (CODE_TASKS) |t| {
        const r = try generatePhotonText(allocator, &sess, bpe, t.prompt, 96);
        defer allocator.free(r.text);
        lower_disp += r.lower_disp;
        if (evalCodeText(r.text, t)) cp += 1;
    }
    var fp: usize = 0;
    for (FACT_TASKS) |t| {
        const r = try generatePhotonText(allocator, &sess, bpe, t.prompt, 24);
        defer allocator.free(r.text);
        lower_disp += r.lower_disp;
        if (evalFactText(r.text, t)) fp += 1;
    }
    return .{
        .model_label = label,
        .math_pass = mp,
        .math_total = MATH_TASKS.len,
        .ifeval_pass = ip,
        .ifeval_total = IF_TASKS.len,
        .code_pass = cp,
        .code_total = CODE_TASKS.len,
        .factual_pass = fp,
        .factual_total = FACT_TASKS.len,
        .total_lower_enc_dispatches = lower_disp,
        .wall_ms = elapsedMs(t0),
    };
}
