const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const reference = @import("../reference/mod.zig");
const training = @import("../training/mod.zig");
const teacher = @import("teacher.zig");

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const ChunkerWeights = photon.ChunkerWeights;
const LossConfig = photon.LossConfig;
const MAX_LEVELS = photon.MAX_LEVELS;
const DeterministicRng = reference.DeterministicRng;
const TeacherWeights = teacher.TeacherWeights;

pub const Error = teacher.Error ||
    generation.Error ||
    model.TokenizerError ||
    error{
        EmptyCorpus,
        InvalidCorpusJson,
        InvalidDistillConfig,
        NoTrainableParameters,
        HttpFetchFailed,
    };

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const rc = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (rc != 0) return 0;
    const sec: u64 = @intCast(ts.sec);
    const nsec: u64 = @intCast(ts.nsec);
    return sec * 1_000_000_000 + nsec;
}

// ---------------------------------------------------------------------------
// WikiText-2 HF Datasets Server JSON Corpus Loader (Pure Zig)
// ---------------------------------------------------------------------------

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn fileExists(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) bool {
    var f = dir.openFile(io, sub_path, .{}) catch return false;
    f.close(io);
    return true;
}

/// Fetches `num_pages` (100 rows/page) of any HF Datasets Server dataset (e.g. `Salesforce/wikitext`
/// or `HuggingFaceFW/fineweb-edu`) into `cache_dir` using pure Zig `std.http.Client`.
/// Skips pages already cached on disk.
pub fn fetchHfDatasetPages(
    allocator: std.mem.Allocator,
    io: std.Io,
    cache_dir: []const u8,
    dataset_url_encoded: []const u8,
    config_url_encoded: []const u8,
    split_name: []const u8,
    file_prefix: []const u8,
    num_pages: usize,
    start_page: usize,
    log_writer: ?*std.Io.Writer,
) !usize {
    try std.Io.Dir.cwd().createDirPath(io, cache_dir);
    var dir = try std.Io.Dir.cwd().openDir(io, cache_dir, .{});
    defer dir.close(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var fetched: usize = 0;
    for (0..num_pages) |p_idx| {
        const page = start_page + p_idx;
        const offset = page * 100;
        const fname = try std.fmt.allocPrint(allocator, "{s}{d:0>5}.json", .{ file_prefix, offset });
        defer allocator.free(fname);

        if (fileExists(io, dir, fname)) continue;

        const url = try std.fmt.allocPrint(
            allocator,
            "https://datasets-server.huggingface.co/rows?dataset={s}&config={s}&split={s}&offset={d}&length=100",
            .{ dataset_url_encoded, config_url_encoded, split_name, offset },
        );
        defer allocator.free(url);

        var attempt: usize = 0;
        var ok_written = false;
        while (attempt < 8) : (attempt += 1) {
            var body: std.Io.Writer.Allocating = .init(allocator);
            defer body.deinit();

            const res = client.fetch(.{
                .location = .{ .url = url },
                .response_writer = &body.writer,
            }) catch {
                var ts = std.c.timespec{ .sec = @intCast(attempt + 1), .nsec = 0 };
                _ = std.c.nanosleep(&ts, null);
                continue;
            };

            if (res.status == .too_many_requests or @backingInt(res.status) >= 500) {
                var ts = std.c.timespec{ .sec = @intCast((attempt + 1) * 5), .nsec = 0 };
                _ = std.c.nanosleep(&ts, null);
                continue;
            }
            if (res.status != .ok) return error.HttpFetchFailed;
            const payload = body.written();
            if (payload.len < 16) return error.HttpFetchFailed;
            if (std.mem.indexOf(u8, payload, "\"rows\":[]") != null) {
                return fetched;
            }

            try dir.writeFile(io, .{ .sub_path = fname, .data = payload });
            fetched += 1;
            ok_written = true;
            // Polite pacing to stay under HF Datasets Server rate limits.
            var pace = std.c.timespec{ .sec = 0, .nsec = 250_000_000 };
            _ = std.c.nanosleep(&pace, null);
            break;
        }
        if (!ok_written) return error.HttpFetchFailed;

        if (log_writer) |lw| {
            if (fetched % 10 == 0 or p_idx + 1 == num_pages) {
                lw.print("  [fetch] {s}: {d}/{d} pages checked ({d} newly downloaded)\n", .{
                    file_prefix,
                    p_idx + 1,
                    num_pages,
                    fetched,
                }) catch {};
                lw.flush() catch {};
            }
        }
    }
    return fetched;
}

/// Loads all `<prefix>*.json` HF Datasets Server row slices from `corpus_dir` in deterministic
/// sorted file order, tokenizes in parallel across CPU threads with `tok`, and returns flat token IDs.
pub fn loadWikiTextSplitParallel(
    allocator: std.mem.Allocator,
    io: std.Io,
    corpus_dir: []const u8,
    file_prefix: []const u8,
    tok: *const model.BpeTokenizer,
    num_threads: usize,
) (Error || std.Io.Dir.OpenError || std.Io.Dir.ReadFileAllocError || std.Io.Dir.Iterator.Error)![]u32 {
    var dir = try std.Io.Dir.cwd().openDir(io, corpus_dir, .{ .iterate = true });
    defer dir.close(io);

    var filenames: std.ArrayList([]u8) = .empty;
    defer {
        for (filenames.items) |name| allocator.free(name);
        filenames.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.startsWith(u8, entry.name, file_prefix)) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;
        try filenames.append(allocator, try allocator.dupe(u8, entry.name));
    }

    if (filenames.items.len == 0) return error.EmptyCorpus;
    std.mem.sort([]u8, filenames.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return strLessThan({}, a, b);
        }
    }.cmp);

    const file_bytes = try allocator.alloc([]u8, filenames.items.len);
    var fb_init: usize = 0;
    defer {
        for (file_bytes[0..fb_init]) |b| allocator.free(b);
        allocator.free(file_bytes);
    }
    for (filenames.items, 0..) |fname, i| {
        file_bytes[i] = try dir.readFileAlloc(io, fname, allocator, .unlimited);
        fb_init += 1;
    }

    const per_file_tokens = try allocator.alloc([]u32, filenames.items.len);
    for (per_file_tokens) |*s| s.* = &.{};
    defer {
        for (per_file_tokens) |s| if (s.len > 0) allocator.free(s);
        allocator.free(per_file_tokens);
    }

    const n_threads: usize = @max(1, @min(num_threads, @min(16, filenames.items.len)));
    const Worker = struct {
        allocator: std.mem.Allocator,
        tok: *const model.BpeTokenizer,
        file_bytes: []const []u8,
        out_tokens: [][]u32,
        start: usize,
        end: usize,
        err_out: *?Error,

        fn run(ctx: @This()) void {
            for (ctx.start..ctx.end) |fi| {
                var parsed = std.json.parseFromSlice(std.json.Value, ctx.allocator, ctx.file_bytes[fi], .{}) catch |err| {
                    ctx.err_out.* = switch (err) {
                        error.OutOfMemory => error.OutOfMemory,
                        else => error.InvalidCorpusJson,
                    };
                    return;
                };
                defer parsed.deinit();

                const root = switch (parsed.value) {
                    .object => |o| o,
                    else => {
                        ctx.err_out.* = error.InvalidCorpusJson;
                        return;
                    },
                };
                const rows_val = root.get("rows") orelse {
                    ctx.err_out.* = error.InvalidCorpusJson;
                    return;
                };
                const rows_arr = switch (rows_val) {
                    .array => |a| a,
                    else => {
                        ctx.err_out.* = error.InvalidCorpusJson;
                        return;
                    },
                };

                var list: std.ArrayList(u32) = .empty;
                errdefer list.deinit(ctx.allocator);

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

                    const ids = ctx.tok.encode(ctx.allocator, text) catch |e| {
                        ctx.err_out.* = e;
                        return;
                    };
                    defer ctx.allocator.free(ids);
                    list.appendSlice(ctx.allocator, ids) catch |e| {
                        ctx.err_out.* = e;
                        return;
                    };
                }
                ctx.out_tokens[fi] = list.toOwnedSlice(ctx.allocator) catch |e| {
                    ctx.err_out.* = e;
                    return;
                };
            }
        }
    };

    var errs: [16]?Error = @splat(null);
    var handles: [16]?std.Thread = @splat(null);
    const chunk = (filenames.items.len + n_threads - 1) / n_threads;

    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= filenames.items.len) break;
        const end = @min(start + chunk, filenames.items.len);
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{Worker{
            .allocator = allocator,
            .tok = tok,
            .file_bytes = file_bytes,
            .out_tokens = per_file_tokens,
            .start = start,
            .end = end,
            .err_out = &errs[t],
        }}) catch null;
        if (handles[t] == null) {
            Worker.run(.{
                .allocator = allocator,
                .tok = tok,
                .file_bytes = file_bytes,
                .out_tokens = per_file_tokens,
                .start = start,
                .end = end,
                .err_out = &errs[t],
            });
        }
    }
    Worker.run(.{
        .allocator = allocator,
        .tok = tok,
        .file_bytes = file_bytes,
        .out_tokens = per_file_tokens,
        .start = 0,
        .end = @min(chunk, filenames.items.len),
        .err_out = &errs[0],
    });

    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }
    for (0..n_threads) |t| {
        if (errs[t]) |e| return e;
    }

    var total_len: usize = 0;
    for (per_file_tokens) |s| total_len += s.len;
    if (total_len < 2) return error.EmptyCorpus;

    const merged = try allocator.alloc(u32, total_len);
    var pos: usize = 0;
    for (per_file_tokens) |s| {
        if (s.len > 0) {
            @memcpy(merged[pos .. pos + s.len], s);
            pos += s.len;
        }
    }
    return merged;
}

/// Loads all `<prefix>*.json` HF Datasets Server row slices from `corpus_dir`, extracts non-empty
/// `rows[i].row.text` strings in deterministic sorted file order, and encodes them with `tok`.
pub fn loadWikiTextSplit(
    allocator: std.mem.Allocator,
    io: std.Io,
    corpus_dir: []const u8,
    file_prefix: []const u8,
    tok: *const model.BpeTokenizer,
) (Error || std.Io.Dir.OpenError || std.Io.Dir.ReadFileAllocError || std.Io.Dir.Iterator.Error)![]u32 {
    return loadWikiTextSplitParallel(allocator, io, corpus_dir, file_prefix, tok, 1);
}

/// Builds deterministic windows of length `seq_len` stepped by `stride` (capped at `max_windows` if > 0).
pub fn buildPackedWindows(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    seq_len: usize,
    stride: usize,
    max_windows: usize,
) std.mem.Allocator.Error![][]const u32 {
    if (tokens.len < seq_len or seq_len < 2 or stride == 0) {
        return allocator.alloc([]const u32, 0);
    }
    var list: std.ArrayList([]const u32) = .empty;
    errdefer list.deinit(allocator);

    var pos: usize = 0;
    while (pos + seq_len <= tokens.len) : (pos += stride) {
        try list.append(allocator, tokens[pos .. pos + seq_len]);
        if (max_windows > 0 and list.items.len >= max_windows) break;
    }
    return list.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Precomputed Teacher Top-K Distillation Targets (Exact Alignment with Convention P)
// ---------------------------------------------------------------------------

pub const DISTILL_TOP_K: usize = 64;

pub const TeacherDistillCache = struct {
    allocator: std.mem.Allocator,
    num_windows: usize,
    targets_per_window: usize, // seq_len - 1
    top_k: usize,
    temperature: f32,
    /// `[num_windows * targets_per_window * top_k]`
    ids: []u32,
    /// Renormalized teacher softmax probabilities at `temperature` over top-K `[num_windows * targets_per_window * top_k]`
    probs: []f32,

    pub fn deinit(self: *TeacherDistillCache) void {
        self.allocator.free(self.ids);
        self.allocator.free(self.probs);
    }

    pub fn windowIds(self: *const TeacherDistillCache, win_idx: usize) []const u32 {
        const stride = self.targets_per_window * self.top_k;
        return self.ids[win_idx * stride ..][0..stride];
    }

    pub fn windowProbs(self: *const TeacherDistillCache, win_idx: usize) []const f32 {
        const stride = self.targets_per_window * self.top_k;
        return self.probs[win_idx * stride ..][0..stride];
    }
};

fn extractTopKProbs(
    logits: []const f32,
    temperature: f32,
    top_k: usize,
    ids_out: []u32,
    probs_out: []f32,
) void {
    const k = @min(top_k, logits.len);
    std.debug.assert(ids_out.len == k and probs_out.len == k);

    var best_vals: [DISTILL_TOP_K]f32 = @splat(-std.math.inf(f32));
    var best_ids: [DISTILL_TOP_K]u32 = @splat(0);
    var min_slot: usize = 0;
    var min_val: f32 = -std.math.inf(f32);

    for (logits, 0..) |val, idx| {
        if (val > min_val) {
            best_vals[min_slot] = val;
            best_ids[min_slot] = @intCast(idx);

            // Recompute minimum among the k tracked slots.
            var new_min_idx: usize = 0;
            var new_min: f32 = best_vals[0];
            for (1..k) |j| {
                if (best_vals[j] < new_min) {
                    new_min = best_vals[j];
                    new_min_idx = j;
                }
            }
            min_slot = new_min_idx;
            min_val = new_min;
        }
    }

    var max_v: f32 = -std.math.inf(f32);
    for (0..k) |j| {
        if (best_vals[j] > max_v) max_v = best_vals[j];
    }

    const inv_tau: f32 = 1.0 / temperature;
    var sum_exp: f64 = 0.0;
    for (0..k) |j| {
        const e = @exp(@as(f64, @floatCast((best_vals[j] - max_v) * inv_tau)));
        probs_out[j] = @floatCast(e);
        ids_out[j] = best_ids[j];
        sum_exp += e;
    }
    const inv_sum: f32 = @floatCast(1.0 / @max(sum_exp, 1e-30));
    for (0..k) |j| {
        probs_out[j] *= inv_sum;
    }
}

/// Precomputes teacher top-K temperature-scaled soft targets for every training window in parallel.
/// Alignment: for window `win[0..T-1]` and target `p in 1..T-1`, stores `teacher_logits[p - 1]`
/// which predicts `win[p]` from strict prefix `win[0..p-1]` (matching PHOTON Convention P `student_logits[p]`).
pub fn precomputeTeacherDistillCache(
    allocator: std.mem.Allocator,
    t_weights: *const TeacherWeights,
    windows: []const []const u32,
    temperature: f32,
    top_k_req: usize,
    num_threads: usize,
) Error!TeacherDistillCache {
    if (windows.len == 0) return error.EmptyCorpus;
    if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidDistillConfig;

    const seq_len = windows[0].len;
    if (seq_len < 2) return error.InsufficientTokens;
    const targets_per_win = seq_len - 1;
    const top_k: usize = @min(top_k_req, @min(DISTILL_TOP_K, t_weights.config.vocab_size));

    const total = windows.len * targets_per_win * top_k;
    const ids = try allocator.alloc(u32, total);
    errdefer allocator.free(ids);
    const probs = try allocator.alloc(f32, total);
    errdefer allocator.free(probs);

    const n_threads: usize = @max(1, @min(num_threads, @min(16, windows.len)));

    const Worker = struct {
        allocator: std.mem.Allocator,
        t_weights: *const TeacherWeights,
        windows: []const []const u32,
        w_start: usize,
        w_end: usize,
        seq_len: usize,
        targets_per_win: usize,
        top_k: usize,
        temperature: f32,
        ids: []u32,
        probs: []f32,
        inner_threads: usize,
        err_out: *?Error,

        fn run(ctx: @This()) void {
            const v = ctx.t_weights.config.vocab_size;
            const logits = ctx.allocator.alloc(f32, ctx.seq_len * v) catch |e| {
                ctx.err_out.* = e;
                return;
            };
            defer ctx.allocator.free(logits);

            for (ctx.w_start..ctx.w_end) |wi| {
                const win = ctx.windows[wi];
                teacher.forwardLogits(ctx.allocator, ctx.t_weights, win, logits, ctx.inner_threads) catch |e| {
                    ctx.err_out.* = e;
                    return;
                };
                const win_base = wi * ctx.targets_per_win * ctx.top_k;
                for (1..ctx.seq_len) |p| {
                    const row = logits[(p - 1) * v ..][0..v];
                    const dst_off = win_base + (p - 1) * ctx.top_k;
                    extractTopKProbs(
                        row,
                        ctx.temperature,
                        ctx.top_k,
                        ctx.ids[dst_off .. dst_off + ctx.top_k],
                        ctx.probs[dst_off .. dst_off + ctx.top_k],
                    );
                }
            }
        }
    };

    var errs: [16]?Error = @splat(null);
    var handles: [16]?std.Thread = @splat(null);
    const chunk = (windows.len + n_threads - 1) / n_threads;

    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= windows.len) break;
        const end = @min(start + chunk, windows.len);
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{Worker{
            .allocator = allocator,
            .t_weights = t_weights,
            .windows = windows,
            .w_start = start,
            .w_end = end,
            .seq_len = seq_len,
            .targets_per_win = targets_per_win,
            .top_k = top_k,
            .temperature = temperature,
            .ids = ids,
            .probs = probs,
            .inner_threads = 1,
            .err_out = &errs[t],
        }}) catch null;
        if (handles[t] == null) {
            Worker.run(.{
                .allocator = allocator,
                .t_weights = t_weights,
                .windows = windows,
                .w_start = start,
                .w_end = end,
                .seq_len = seq_len,
                .targets_per_win = targets_per_win,
                .top_k = top_k,
                .temperature = temperature,
                .ids = ids,
                .probs = probs,
                .inner_threads = 1,
                .err_out = &errs[t],
            });
        }
    }

    Worker.run(.{
        .allocator = allocator,
        .t_weights = t_weights,
        .windows = windows,
        .w_start = 0,
        .w_end = @min(chunk, windows.len),
        .seq_len = seq_len,
        .targets_per_win = targets_per_win,
        .top_k = top_k,
        .temperature = temperature,
        .ids = ids,
        .probs = probs,
        .inner_threads = if (n_threads == 1) num_threads else 1,
        .err_out = &errs[0],
    });

    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }
    for (0..n_threads) |t| {
        if (errs[t]) |e| return e;
    }

    return .{
        .allocator = allocator,
        .num_windows = windows.len,
        .targets_per_window = targets_per_win,
        .top_k = top_k,
        .temperature = temperature,
        .ids = ids,
        .probs = probs,
    };
}

// ---------------------------------------------------------------------------
// Granular Trainable Mask & Sparse Masked Gradient Buffers
// ---------------------------------------------------------------------------

pub const TrainableMask = struct {
    enc_embed: bool = false,
    dec_embed: bool = false,
    lm_head: bool = false,
    start_latent: bool = false,
    lightning_indexer: bool = false,
    chunker: [MAX_LEVELS]bool = @splat(false),
    converter: [MAX_LEVELS]bool = @splat(false),
    enc_layer_mask: [MAX_LEVELS]u64 = @splat(0),
    enc_final_norm: [MAX_LEVELS]bool = @splat(false),
    dec_layer_mask: [MAX_LEVELS]u64 = @splat(0),
    dec_final_norm: [MAX_LEVELS]bool = @splat(false),

    pub fn isEncLayerTrainable(self: *const TrainableMask, lvl: usize, layer_idx: usize) bool {
        if (layer_idx >= 64) return false;
        return (self.enc_layer_mask[lvl] & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    pub fn isDecLayerTrainable(self: *const TrainableMask, lvl: usize, layer_idx: usize) bool {
        if (layer_idx >= 64) return false;
        return (self.dec_layer_mask[lvl] & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    /// Arm B (Frozen-Backbone Adapter Calibration):
    /// Freezes ALL 28 pretrained Transformer layers + `dec_embed` + `lm_head`.
    /// Unfreezes ONLY `enc_embed`, `chunker[2]`, `conv[1..2]`, `start_latent`, and stack `final_norm`s
    /// (`9,740,160` trainable params on `SmolPHOTON-L2-U7`).
    pub fn armBAdaptersOnly(cfg: *const PhotonConfig) TrainableMask {
        var mask = TrainableMask{
            .enc_embed = true,
            .dec_embed = false,
            .lm_head = false,
            .start_latent = (cfg.start_latent_mode == .learned),
            .lightning_indexer = true,
        };
        for (0..cfg.num_levels) |lvl| {
            mask.chunker[lvl] = (cfg.chunkerTypeAt(lvl) != .concat);
            mask.converter[lvl] = true;
            mask.enc_final_norm[lvl] = true;
            mask.dec_final_norm[lvl] = true;
        }
        return mask;
    }

    fn interfaceLayerBits(n_layers: usize, top_count: usize) u64 {
        if (n_layers == 0) return 0;
        var bits: u64 = 1; // Always include layer 0 (interface receiving chunker/converter input)
        const count = @min(top_count, n_layers);
        const start = n_layers - count;
        for (start..n_layers) |i| {
            if (i < 64) bits |= (@as(u64, 1) << @intCast(i));
        }
        return bits;
    }

    /// Arm C (Selective Unfreeze Staged Distillation):
    /// Unfreezes all adapters (`9.74M`) PLUS interface & top decoder/encoder Transformer layers
    /// (`dec[1]`: layer 0 + top 3 layers; `dec[2]`: layer 0 + top 1; `enc[2]`: layer 0 + top 1;
    /// `enc[1]`: layer 0 + top 1 -> 10 backbone layers = `35.40M`, total `45.14M` trainable params on L2-U7).
    /// Keeps `dec_embed` and `lm_head` frozen to preserve the pretrained 49,152-vocab subspace.
    pub fn armCSelectiveUnfreeze(cfg: *const PhotonConfig) TrainableMask {
        var mask = armBAdaptersOnly(cfg);
        for (0..cfg.num_levels) |lvl| {
            mask.enc_layer_mask[lvl] = interfaceLayerBits(cfg.encLayersAt(lvl), 1);
            mask.dec_layer_mask[lvl] = interfaceLayerBits(cfg.decLayersAt(lvl), if (lvl == 0) 3 else 1);
        }
        return mask;
    }

    /// Phase 2 (Full Backbone Unfreeze for Multi-Million-Token GPU Distillation):
    /// Unfreezes ALL adapters AND ALL Transformer layers across every encoder and decoder stack.
    /// Optionally unfreezes `dec_embed` and `lm_head` when `unfreeze_vocab == true`.
    pub fn phase2FullBackbone(cfg: *const PhotonConfig, unfreeze_vocab: bool) TrainableMask {
        var mask = armBAdaptersOnly(cfg);
        mask.dec_embed = unfreeze_vocab;
        mask.lm_head = unfreeze_vocab;
        for (0..cfg.num_levels) |lvl| {
            const el = cfg.encLayersAt(lvl);
            const dl = cfg.decLayersAt(lvl);
            mask.enc_layer_mask[lvl] = if (el >= 64) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(el)) - 1);
            mask.dec_layer_mask[lvl] = if (dl >= 64) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(dl)) - 1);
        }
        return mask;
    }

    /// Exact count of unfrozen (trainable) scalar parameters under this mask.
    pub fn countTrainableParams(self: *const TrainableMask, weights: *const PhotonWeights) u64 {
        var sum: u64 = 0;
        if (self.enc_embed) sum += @intCast(weights.enc_embed.desc.numel() catch unreachable);
        if (self.dec_embed) sum += @intCast(weights.dec_embed.desc.numel() catch unreachable);
        if (self.lm_head) sum += @intCast(weights.lm_head.desc.numel() catch unreachable);
        if (self.start_latent) {
            if (weights.start_latent) |*sl| sum += @intCast(sl.desc.numel() catch unreachable);
        }
        if (self.lightning_indexer) {
            sum += @intCast(weights.indexer_w_q.desc.numel() catch unreachable);
            sum += @intCast(weights.indexer_w_k.desc.numel() catch unreachable);
            sum += @intCast(weights.indexer_w_head.desc.numel() catch unreachable);
        }
        for (weights.levels, 0..) |*lw, lvl| {
            if (self.chunker[lvl]) sum += lw.chunker.totalParams();
            if (self.converter[lvl]) sum += lw.converter.totalParams();
            for (lw.encoder.layers, 0..) |*l, i| {
                if (self.isEncLayerTrainable(lvl, i)) sum += l.totalParams();
            }
            if (self.enc_final_norm[lvl]) sum += @intCast(lw.encoder.final_norm.desc.numel() catch unreachable);
            for (lw.decoder.layers, 0..) |*l, i| {
                if (self.isDecLayerTrainable(lvl, i)) sum += l.totalParams();
            }
            if (self.dec_final_norm[lvl]) sum += @intCast(lw.decoder.final_norm.desc.numel() catch unreachable);
        }
        return sum;
    }
};

const LayerGradBuf = struct {
    allocator: std.mem.Allocator,
    attn_norm: []f32,
    w_q: []f32,
    w_k: []f32,
    w_v: []f32,
    w_o: []f32,
    q_bias: ?[]f32 = null,
    k_bias: ?[]f32 = null,
    v_bias: ?[]f32 = null,
    q_norm: ?[]f32 = null,
    k_norm: ?[]f32 = null,
    ffn_norm: []f32,
    w_gate: []f32,
    w_up: []f32,
    w_down: []f32,

    fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) std.mem.Allocator.Error!LayerGradBuf {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        const attn_norm = try allocator.alloc(f32, d);
        errdefer allocator.free(attn_norm);
        const w_q = try allocator.alloc(f32, q_dim * d);
        errdefer allocator.free(w_q);
        const w_k = try allocator.alloc(f32, kv_dim * d);
        errdefer allocator.free(w_k);
        const w_v = try allocator.alloc(f32, kv_dim * d);
        errdefer allocator.free(w_v);
        const w_o = try allocator.alloc(f32, d * q_dim);
        errdefer allocator.free(w_o);
        const q_bias: ?[]f32 = if (cfg.has_qkv_bias) try allocator.alloc(f32, q_dim) else null;
        errdefer if (q_bias) |s| allocator.free(s);
        const k_bias: ?[]f32 = if (cfg.has_qkv_bias) try allocator.alloc(f32, kv_dim) else null;
        errdefer if (k_bias) |s| allocator.free(s);
        const v_bias: ?[]f32 = if (cfg.has_qkv_bias) try allocator.alloc(f32, kv_dim) else null;
        errdefer if (v_bias) |s| allocator.free(s);
        const q_norm: ?[]f32 = if (cfg.has_qk_norm) try allocator.alloc(f32, cfg.head_dim) else null;
        errdefer if (q_norm) |s| allocator.free(s);
        const k_norm: ?[]f32 = if (cfg.has_qk_norm) try allocator.alloc(f32, cfg.head_dim) else null;
        errdefer if (k_norm) |s| allocator.free(s);
        const ffn_norm = try allocator.alloc(f32, d);
        errdefer allocator.free(ffn_norm);
        const w_gate = try allocator.alloc(f32, ff * d);
        errdefer allocator.free(w_gate);
        const w_up = try allocator.alloc(f32, ff * d);
        errdefer allocator.free(w_up);
        const w_down = try allocator.alloc(f32, d * ff);
        errdefer allocator.free(w_down);

        @memset(attn_norm, 0.0);
        @memset(w_q, 0.0);
        @memset(w_k, 0.0);
        @memset(w_v, 0.0);
        @memset(w_o, 0.0);
        if (q_bias) |s| @memset(s, 0.0);
        if (k_bias) |s| @memset(s, 0.0);
        if (v_bias) |s| @memset(s, 0.0);
        if (q_norm) |s| @memset(s, 0.0);
        if (k_norm) |s| @memset(s, 0.0);
        @memset(ffn_norm, 0.0);
        @memset(w_gate, 0.0);
        @memset(w_up, 0.0);
        @memset(w_down, 0.0);

        return .{
            .allocator = allocator,
            .attn_norm = attn_norm,
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_o = w_o,
            .q_bias = q_bias,
            .k_bias = k_bias,
            .v_bias = v_bias,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .ffn_norm = ffn_norm,
            .w_gate = w_gate,
            .w_up = w_up,
            .w_down = w_down,
        };
    }

    fn deinit(self: *LayerGradBuf) void {
        self.allocator.free(self.attn_norm);
        self.allocator.free(self.w_q);
        self.allocator.free(self.w_k);
        self.allocator.free(self.w_v);
        self.allocator.free(self.w_o);
        if (self.q_bias) |s| self.allocator.free(s);
        if (self.k_bias) |s| self.allocator.free(s);
        if (self.v_bias) |s| self.allocator.free(s);
        if (self.q_norm) |s| self.allocator.free(s);
        if (self.k_norm) |s| self.allocator.free(s);
        self.allocator.free(self.ffn_norm);
        self.allocator.free(self.w_gate);
        self.allocator.free(self.w_up);
        self.allocator.free(self.w_down);
    }

    fn zero(self: *LayerGradBuf) void {
        @memset(self.attn_norm, 0.0);
        @memset(self.w_q, 0.0);
        @memset(self.w_k, 0.0);
        @memset(self.w_v, 0.0);
        @memset(self.w_o, 0.0);
        if (self.q_bias) |s| @memset(s, 0.0);
        if (self.k_bias) |s| @memset(s, 0.0);
        if (self.v_bias) |s| @memset(s, 0.0);
        if (self.q_norm) |s| @memset(s, 0.0);
        if (self.k_norm) |s| @memset(s, 0.0);
        @memset(self.ffn_norm, 0.0);
        @memset(self.w_gate, 0.0);
        @memset(self.w_up, 0.0);
        @memset(self.w_down, 0.0);
    }

    fn addFrom(self: *LayerGradBuf, other: *const LayerGradBuf) void {
        addSlice(self.attn_norm, other.attn_norm);
        addSlice(self.w_q, other.w_q);
        addSlice(self.w_k, other.w_k);
        addSlice(self.w_v, other.w_v);
        addSlice(self.w_o, other.w_o);
        if (self.q_bias) |s| addSlice(s, other.q_bias.?);
        if (self.k_bias) |s| addSlice(s, other.k_bias.?);
        if (self.v_bias) |s| addSlice(s, other.v_bias.?);
        if (self.q_norm) |s| addSlice(s, other.q_norm.?);
        if (self.k_norm) |s| addSlice(s, other.k_norm.?);
        addSlice(self.ffn_norm, other.ffn_norm);
        addSlice(self.w_gate, other.w_gate);
        addSlice(self.w_up, other.w_up);
        addSlice(self.w_down, other.w_down);
    }
};

fn addSlice(dst: []f32, src: []const f32) void {
    const VEC = 8;
    const Vec = @Vector(VEC, f32);
    const vec_end = dst.len - (dst.len % VEC);
    var i: usize = 0;
    while (i < vec_end) : (i += VEC) {
        const vd: Vec = dst[i..][0..VEC].*;
        const vs: Vec = src[i..][0..VEC].*;
        dst[i..][0..VEC].* = vd + vs;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

const LevelGradBuf = struct {
    allocator: std.mem.Allocator,
    chunker_norm: ?[]f32 = null,
    chunker_pos: ?[]f32 = null,
    chunker_proj_w: ?[]f32 = null,
    chunker_proj_b: ?[]f32 = null,
    enc_layers: []?LayerGradBuf,
    enc_final_norm: ?[]f32 = null,
    conv_w: ?[]f32 = null,
    conv_b: ?[]f32 = null,
    dec_layers: []?LayerGradBuf,
    dec_final_norm: ?[]f32 = null,

    fn allocZeroed(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        mask: *const TrainableMask,
        lvl: usize,
    ) std.mem.Allocator.Error!LevelGradBuf {
        const enc_n = cfg.encLayersAt(lvl);
        const dec_n = cfg.decLayersAt(lvl);
        var res = LevelGradBuf{
            .allocator = allocator,
            .enc_layers = try allocator.alloc(?LayerGradBuf, enc_n),
            .dec_layers = try allocator.alloc(?LayerGradBuf, dec_n),
        };
        @memset(res.enc_layers, null);
        @memset(res.dec_layers, null);
        errdefer res.deinit();

        if (mask.chunker[lvl]) {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const d_out = cfg.d_model;
            switch (cfg.chunkerTypeAt(lvl)) {
                .concat => {},
                .rmsnorm_linear => {
                    res.chunker_norm = try allocator.alloc(f32, flat_in);
                    @memset(res.chunker_norm.?, 0.0);
                    res.chunker_proj_w = try allocator.alloc(f32, d_out * flat_in);
                    @memset(res.chunker_proj_w.?, 0.0);
                    res.chunker_proj_b = try allocator.alloc(f32, d_out);
                    @memset(res.chunker_proj_b.?, 0.0);
                },
                .pos_linear => {
                    res.chunker_pos = try allocator.alloc(f32, flat_in);
                    @memset(res.chunker_pos.?, 0.0);
                    res.chunker_proj_w = try allocator.alloc(f32, d_out * flat_in);
                    @memset(res.chunker_proj_w.?, 0.0);
                    res.chunker_proj_b = try allocator.alloc(f32, d_out);
                    @memset(res.chunker_proj_b.?, 0.0);
                },
                .linear => {
                    res.chunker_proj_w = try allocator.alloc(f32, d_out * flat_in);
                    @memset(res.chunker_proj_w.?, 0.0);
                    res.chunker_proj_b = try allocator.alloc(f32, d_out);
                    @memset(res.chunker_proj_b.?, 0.0);
                },
            }
        }

        for (0..enc_n) |i| {
            if (mask.isEncLayerTrainable(lvl, i)) {
                res.enc_layers[i] = try LayerGradBuf.allocZeroed(allocator, cfg);
            }
        }
        for (0..dec_n) |i| {
            if (mask.isDecLayerTrainable(lvl, i)) {
                res.dec_layers[i] = try LayerGradBuf.allocZeroed(allocator, cfg);
            }
        }

        if (mask.enc_final_norm[lvl]) {
            res.enc_final_norm = try allocator.alloc(f32, cfg.d_model);
            @memset(res.enc_final_norm.?, 0.0);
        }
        if (mask.dec_final_norm[lvl]) {
            res.dec_final_norm = try allocator.alloc(f32, cfg.decoderDimAt(lvl));
            @memset(res.dec_final_norm.?, 0.0);
        }
        if (mask.converter[lvl]) {
            const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            res.conv_w = try allocator.alloc(f32, expanded * cfg.d_model);
            @memset(res.conv_w.?, 0.0);
            res.conv_b = try allocator.alloc(f32, expanded);
            @memset(res.conv_b.?, 0.0);
        }

        return res;
    }

    fn deinit(self: *LevelGradBuf) void {
        if (self.chunker_norm) |s| self.allocator.free(s);
        if (self.chunker_pos) |s| self.allocator.free(s);
        if (self.chunker_proj_w) |s| self.allocator.free(s);
        if (self.chunker_proj_b) |s| self.allocator.free(s);
        for (self.enc_layers) |*ml| {
            if (ml.*) |*l| l.deinit();
        }
        self.allocator.free(self.enc_layers);
        if (self.enc_final_norm) |s| self.allocator.free(s);
        if (self.conv_w) |s| self.allocator.free(s);
        if (self.conv_b) |s| self.allocator.free(s);
        for (self.dec_layers) |*ml| {
            if (ml.*) |*l| l.deinit();
        }
        self.allocator.free(self.dec_layers);
        if (self.dec_final_norm) |s| self.allocator.free(s);
    }

    fn zero(self: *LevelGradBuf) void {
        if (self.chunker_norm) |s| @memset(s, 0.0);
        if (self.chunker_pos) |s| @memset(s, 0.0);
        if (self.chunker_proj_w) |s| @memset(s, 0.0);
        if (self.chunker_proj_b) |s| @memset(s, 0.0);
        for (self.enc_layers) |*ml| {
            if (ml.*) |*l| l.zero();
        }
        if (self.enc_final_norm) |s| @memset(s, 0.0);
        if (self.conv_w) |s| @memset(s, 0.0);
        if (self.conv_b) |s| @memset(s, 0.0);
        for (self.dec_layers) |*ml| {
            if (ml.*) |*l| l.zero();
        }
        if (self.dec_final_norm) |s| @memset(s, 0.0);
    }

    fn addFrom(self: *LevelGradBuf, other: *const LevelGradBuf) void {
        if (self.chunker_norm) |s| addSlice(s, other.chunker_norm.?);
        if (self.chunker_pos) |s| addSlice(s, other.chunker_pos.?);
        if (self.chunker_proj_w) |s| addSlice(s, other.chunker_proj_w.?);
        if (self.chunker_proj_b) |s| addSlice(s, other.chunker_proj_b.?);
        for (self.enc_layers, other.enc_layers) |*ml, *ol| {
            if (ml.*) |*l| l.addFrom(&ol.*.?);
        }
        if (self.enc_final_norm) |s| addSlice(s, other.enc_final_norm.?);
        if (self.conv_w) |s| addSlice(s, other.conv_w.?);
        if (self.conv_b) |s| addSlice(s, other.conv_b.?);
        for (self.dec_layers, other.dec_layers) |*ml, *ol| {
            if (ml.*) |*l| l.addFrom(&ol.*.?);
        }
        if (self.dec_final_norm) |s| addSlice(s, other.dec_final_norm.?);
    }
};

/// Allocates gradient slices strictly for trainable (unfrozen) parameters under `TrainableMask`.
pub const MaskedGrads = struct {
    allocator: std.mem.Allocator,
    enc_embed: ?[]f32 = null,
    dec_embed: ?[]f32 = null,
    lm_head: ?[]f32 = null,
    start_latent: ?[]f32 = null,
    levels: []LevelGradBuf,

    pub fn allocZeroed(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        mask: *const TrainableMask,
    ) std.mem.Allocator.Error!MaskedGrads {
        const levels = try allocator.alloc(LevelGradBuf, cfg.num_levels);
        var l_init: usize = 0;
        errdefer {
            for (levels[0..l_init]) |*lg| lg.deinit();
            allocator.free(levels);
        }
        for (0..cfg.num_levels) |lvl| {
            levels[lvl] = try LevelGradBuf.allocZeroed(allocator, cfg, mask, lvl);
            l_init += 1;
        }

        var mg = MaskedGrads{
            .allocator = allocator,
            .levels = levels,
        };
        errdefer mg.deinit();

        if (mask.enc_embed) {
            mg.enc_embed = try allocator.alloc(f32, cfg.vocab_size * cfg.d_0_enc);
            @memset(mg.enc_embed.?, 0.0);
        }
        if (mask.dec_embed) {
            mg.dec_embed = try allocator.alloc(f32, cfg.vocab_size * cfg.d0Dec());
            @memset(mg.dec_embed.?, 0.0);
        }
        if (mask.lm_head) {
            mg.lm_head = try allocator.alloc(f32, cfg.vocab_size * cfg.d0Dec());
            @memset(mg.lm_head.?, 0.0);
        }
        if (mask.start_latent and cfg.start_latent_mode == .learned) {
            mg.start_latent = try allocator.alloc(f32, cfg.d_model);
            @memset(mg.start_latent.?, 0.0);
        }

        return mg;
    }

    pub fn deinit(self: *MaskedGrads) void {
        if (self.enc_embed) |s| self.allocator.free(s);
        if (self.dec_embed) |s| self.allocator.free(s);
        if (self.lm_head) |s| self.allocator.free(s);
        if (self.start_latent) |s| self.allocator.free(s);
        for (self.levels) |*lg| lg.deinit();
        self.allocator.free(self.levels);
    }

    pub fn zero(self: *MaskedGrads) void {
        if (self.enc_embed) |s| @memset(s, 0.0);
        if (self.dec_embed) |s| @memset(s, 0.0);
        if (self.lm_head) |s| @memset(s, 0.0);
        if (self.start_latent) |s| @memset(s, 0.0);
        for (self.levels) |*lg| lg.zero();
    }

    pub fn addFrom(self: *MaskedGrads, other: *const MaskedGrads) void {
        if (self.enc_embed) |s| addSlice(s, other.enc_embed.?);
        if (self.dec_embed) |s| addSlice(s, other.dec_embed.?);
        if (self.lm_head) |s| addSlice(s, other.lm_head.?);
        if (self.start_latent) |s| addSlice(s, other.start_latent.?);
        for (self.levels, other.levels) |*dst, *src| dst.addFrom(src);
    }
};

// ---------------------------------------------------------------------------
// Differential-LR AdamW Optimizer (Adapters vs Unfrozen Pretrained Layers)
// ---------------------------------------------------------------------------

pub const DiffParamGrad = struct {
    param: []f32,
    grad: []f32,
    decay: bool,
    lr_scale: f32,
};

fn collectDiffParamGrads(
    allocator: std.mem.Allocator,
    weights: *PhotonWeights,
    grads: *MaskedGrads,
    backbone_lr_scale: f32,
    vocab_lr_scale: f32,
) Error![]DiffParamGrad {
    var list: std.ArrayList(DiffParamGrad) = .empty;
    errdefer list.deinit(allocator);

    if (grads.enc_embed) |g| {
        try list.append(allocator, .{ .param = try weights.enc_embed.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = 1.0 });
    }
    if (grads.dec_embed) |g| {
        try list.append(allocator, .{ .param = try weights.dec_embed.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = vocab_lr_scale });
    }
    if (grads.lm_head) |g| {
        try list.append(allocator, .{ .param = try weights.lm_head.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = vocab_lr_scale });
    }
    if (grads.start_latent) |g| {
        if (weights.start_latent) |*sl| {
            try list.append(allocator, .{ .param = try sl.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
        }
    }

    for (weights.levels, grads.levels) |*wl, *gl| {
        switch (wl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*wc| {
                if (gl.chunker_norm) |g| try list.append(allocator, .{ .param = try wc.norm_weight.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
                if (gl.chunker_proj_w) |g| try list.append(allocator, .{ .param = try wc.proj_weight.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = 1.0 });
                if (gl.chunker_proj_b) |g| try list.append(allocator, .{ .param = try wc.proj_bias.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
            },
            .pos_linear => |*wc| {
                if (gl.chunker_pos) |g| try list.append(allocator, .{ .param = try wc.pos_emb.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
                if (gl.chunker_proj_w) |g| try list.append(allocator, .{ .param = try wc.proj_weight.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = 1.0 });
                if (gl.chunker_proj_b) |g| try list.append(allocator, .{ .param = try wc.proj_bias.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
            },
            .linear => |*wc| {
                if (gl.chunker_proj_w) |g| try list.append(allocator, .{ .param = try wc.proj_weight.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = 1.0 });
                if (gl.chunker_proj_b) |g| try list.append(allocator, .{ .param = try wc.proj_bias.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
            },
        }

        for (wl.encoder.layers, gl.enc_layers) |*w_layer, *maybe_g| {
            if (maybe_g.*) |*g_layer| {
                try appendLayerDiffSlices(allocator, &list, w_layer, g_layer, backbone_lr_scale);
            }
        }
        if (gl.enc_final_norm) |g| {
            try list.append(allocator, .{ .param = try wl.encoder.final_norm.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
        }

        if (gl.conv_w) |g| {
            try list.append(allocator, .{ .param = try wl.converter.weight.asSliceMut(f32), .grad = g, .decay = true, .lr_scale = 1.0 });
        }
        if (gl.conv_b) |g| {
            try list.append(allocator, .{ .param = try wl.converter.bias.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
        }

        for (wl.decoder.layers, gl.dec_layers) |*w_layer, *maybe_g| {
            if (maybe_g.*) |*g_layer| {
                try appendLayerDiffSlices(allocator, &list, w_layer, g_layer, backbone_lr_scale);
            }
        }
        if (gl.dec_final_norm) |g| {
            try list.append(allocator, .{ .param = try wl.decoder.final_norm.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = 1.0 });
        }
    }

    return list.toOwnedSlice(allocator);
}

fn appendLayerDiffSlices(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(DiffParamGrad),
    wl: *TransformerLayerWeights,
    gl: *LayerGradBuf,
    lr_scale: f32,
) Error!void {
    try list.append(allocator, .{ .param = try wl.attn_norm.asSliceMut(f32), .grad = gl.attn_norm, .decay = false, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_q.asSliceMut(f32), .grad = gl.w_q, .decay = true, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_k.asSliceMut(f32), .grad = gl.w_k, .decay = true, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_v.asSliceMut(f32), .grad = gl.w_v, .decay = true, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_o.asSliceMut(f32), .grad = gl.w_o, .decay = true, .lr_scale = lr_scale });
    if (gl.q_bias) |g| try list.append(allocator, .{ .param = try wl.q_bias.?.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = lr_scale });
    if (gl.k_bias) |g| try list.append(allocator, .{ .param = try wl.k_bias.?.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = lr_scale });
    if (gl.v_bias) |g| try list.append(allocator, .{ .param = try wl.v_bias.?.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = lr_scale });
    if (gl.q_norm) |g| try list.append(allocator, .{ .param = try wl.q_norm.?.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = lr_scale });
    if (gl.k_norm) |g| try list.append(allocator, .{ .param = try wl.k_norm.?.asSliceMut(f32), .grad = g, .decay = false, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.ffn_norm.asSliceMut(f32), .grad = gl.ffn_norm, .decay = false, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_gate.asSliceMut(f32), .grad = gl.w_gate, .decay = true, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_up.asSliceMut(f32), .grad = gl.w_up, .decay = true, .lr_scale = lr_scale });
    try list.append(allocator, .{ .param = try wl.w_down.asSliceMut(f32), .grad = gl.w_down, .decay = true, .lr_scale = lr_scale });
}

const DiffAdamW = struct {
    allocator: std.mem.Allocator,
    config: training.AdamWConfig,
    m: []f32,
    v: []f32,
    step_count: usize,

    fn init(allocator: std.mem.Allocator, pairs: []const DiffParamGrad, config: training.AdamWConfig) std.mem.Allocator.Error!DiffAdamW {
        var total: usize = 0;
        for (pairs) |p| total += p.param.len;
        const m = try allocator.alloc(f32, total);
        errdefer allocator.free(m);
        const v = try allocator.alloc(f32, total);
        errdefer allocator.free(v);
        @memset(m, 0.0);
        @memset(v, 0.0);
        return .{
            .allocator = allocator,
            .config = config,
            .m = m,
            .v = v,
            .step_count = 0,
        };
    }

    fn deinit(self: *DiffAdamW) void {
        self.allocator.free(self.m);
        self.allocator.free(self.v);
    }

    fn step(self: *DiffAdamW, pairs: []const DiffParamGrad) struct { lr: f32, grad_norm: f64 } {
        self.step_count += 1;

        var sum_sq: f64 = 0.0;
        for (pairs) |p| {
            for (p.grad) |g| sum_sq += @as(f64, @floatCast(g)) * @as(f64, @floatCast(g));
        }
        const grad_norm = @sqrt(sum_sq);
        const clip_scale: f32 = if (self.config.grad_clip_norm > 0.0 and grad_norm > @as(f64, @floatCast(self.config.grad_clip_norm)))
            @floatCast(@as(f64, @floatCast(self.config.grad_clip_norm)) / grad_norm)
        else
            1.0;

        const base_lr = self.config.lrAtStep(self.step_count);
        const b1 = self.config.beta1;
        const b2 = self.config.beta2;
        const one_minus_b1 = 1.0 - b1;
        const one_minus_b2 = 1.0 - b2;
        const t_f: f64 = @floatFromInt(self.step_count);
        const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @floatCast(b1), t_f)));
        const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @floatCast(b2), t_f)));
        const eps = self.config.eps;

        var offset: usize = 0;
        for (pairs) |p| {
            const m_slice = self.m[offset .. offset + p.param.len];
            const v_slice = self.v[offset .. offset + p.param.len];
            const lr = base_lr * p.lr_scale;
            const apply_wd = p.decay and self.config.weight_decay > 0.0;
            const decay_factor: f32 = 1.0 - lr * self.config.weight_decay;

            for (0..p.param.len) |i| {
                const g = p.grad[i] * clip_scale;
                const m_new = b1 * m_slice[i] + one_minus_b1 * g;
                const v_new = b2 * v_slice[i] + one_minus_b2 * g * g;
                m_slice[i] = m_new;
                v_slice[i] = v_new;

                const m_hat = m_new * inv_bc1;
                const v_hat = v_new * inv_bc2;
                var w = p.param[i];
                if (apply_wd) w *= decay_factor;
                p.param[i] = w - lr * m_hat / (@sqrt(v_hat) + eps);
            }
            offset += p.param.len;
        }

        return .{ .lr = base_lr, .grad_norm = grad_norm };
    }
};

// ---------------------------------------------------------------------------
// Fast SIMD Masked PHOTON Forward + Backward with Optional Teacher KL Distillation
// ---------------------------------------------------------------------------

fn rmsNormRowsBackwardOptionalWeight(
    x: []const f32,
    weight: []const f32,
    inv_rms_buf: []const f32,
    d_out: []const f32,
    rows: usize,
    dim: usize,
    dx_accum: []f32,
    d_weight_accum: ?[]f32,
) void {
    const inv_dim: f32 = 1.0 / @as(f32, @floatFromInt(dim));
    for (0..rows) |r| {
        const x_row = x[r * dim ..][0..dim];
        const dy_row = d_out[r * dim ..][0..dim];
        const dx_row = dx_accum[r * dim ..][0..dim];
        const inv_rms = inv_rms_buf[r];

        var dot_ux: f32 = 0.0;
        if (d_weight_accum) |dw| {
            for (0..dim) |i| {
                const u = dy_row[i] * weight[i];
                dot_ux += u * x_row[i];
                dw[i] += dy_row[i] * x_row[i] * inv_rms;
            }
        } else {
            for (0..dim) |i| {
                dot_ux += (dy_row[i] * weight[i]) * x_row[i];
            }
        }
        const coeff = (inv_rms * inv_rms * inv_rms) * dot_ux * inv_dim;
        for (0..dim) |i| {
            dx_row[i] += inv_rms * (dy_row[i] * weight[i]) - coeff * x_row[i];
        }
    }
}

fn stackForwardCachedSimd(
    allocator: std.mem.Allocator,
    cfg: training.StackConfig,
    layers: []const TransformerLayerWeights,
    final_norm_w: *const core.HostTensor,
    input: []const f32,
    seq_len: usize,
    out: []f32,
) Error!training.autograd.StackActivationCache {
    return stackForwardCachedSimdEx(allocator, cfg, layers, final_norm_w, input, seq_len, null, out);
}

fn stackForwardCachedSimdEx(
    allocator: std.mem.Allocator,
    cfg: training.StackConfig,
    layers: []const TransformerLayerWeights,
    final_norm_w: *const core.HostTensor,
    input: []const f32,
    seq_len: usize,
    swa_opt: ?training.autograd.SwaShape,
    out: []f32,
) Error!training.autograd.StackActivationCache {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;
    const probs_len = if (swa_opt) |sw| cfg.n_heads * seq_len * sw.maxKeys() else cfg.n_heads * tri_len;
    const scores_len = if (swa_opt) |sw| sw.maxKeys() else seq_len;

    const layer_caches = try allocator.alloc(training.autograd.LayerActivationCache, cfg.n_layers);
    var initialized: usize = 0;
    errdefer {
        for (layer_caches[0..initialized]) |*lc| lc.deinit();
        allocator.free(layer_caches);
    }

    const h = try allocator.alloc(f32, seq_len * d);
    errdefer allocator.free(h);
    const sub_out = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(sub_out);
    const scores = try allocator.alloc(f32, scores_len);
    defer allocator.free(scores);

    @memcpy(h, input);

    for (layers, 0..) |*layer, li| {
        const h_in = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(h_in);
        @memcpy(h_in, h);

        const attn_inv_rms = try allocator.alloc(f32, seq_len);
        errdefer allocator.free(attn_inv_rms);
        const attn_normed = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(attn_normed);
        const q_rot = try allocator.alloc(f32, seq_len * q_dim);
        errdefer allocator.free(q_rot);
        const k_rot = try allocator.alloc(f32, seq_len * kv_dim);
        errdefer allocator.free(k_rot);
        const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
        errdefer allocator.free(v_buf);
        const q_pre_norm: ?[]f32 = if (layer.q_norm != null) try allocator.alloc(f32, seq_len * q_dim) else null;
        errdefer if (q_pre_norm) |s| allocator.free(s);
        const q_inv_rms: ?[]f32 = if (layer.q_norm != null) try allocator.alloc(f32, seq_len * cfg.n_heads) else null;
        errdefer if (q_inv_rms) |s| allocator.free(s);
        const k_pre_norm: ?[]f32 = if (layer.k_norm != null) try allocator.alloc(f32, seq_len * kv_dim) else null;
        errdefer if (k_pre_norm) |s| allocator.free(s);
        const k_inv_rms: ?[]f32 = if (layer.k_norm != null) try allocator.alloc(f32, seq_len * cfg.n_kv_heads) else null;
        errdefer if (k_inv_rms) |s| allocator.free(s);
        const attn_probs = try allocator.alloc(f32, probs_len);
        errdefer allocator.free(attn_probs);
        const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
        errdefer allocator.free(ctx_buf);
        const h_mid = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(h_mid);
        const ffn_inv_rms = try allocator.alloc(f32, seq_len);
        errdefer allocator.free(ffn_inv_rms);
        const ffn_normed = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(ffn_normed);
        const gate = try allocator.alloc(f32, seq_len * cfg.d_ff);
        errdefer allocator.free(gate);
        const up = try allocator.alloc(f32, seq_len * cfg.d_ff);
        errdefer allocator.free(up);
        const ffn_hidden = try allocator.alloc(f32, seq_len * cfg.d_ff);
        errdefer allocator.free(ffn_hidden);

        const qb: ?[]const f32 = if (layer.q_bias) |*b| try b.asSliceConst(f32) else null;
        const kb: ?[]const f32 = if (layer.k_bias) |*b| try b.asSliceConst(f32) else null;
        const vb: ?[]const f32 = if (layer.v_bias) |*b| try b.asSliceConst(f32) else null;

        training.autograd.rmsNormRowsForward(h, try layer.attn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, attn_normed, attn_inv_rms);
        if (layer.q_norm) |*qn| {
            teacher.linearForwardSimd(attn_normed, try layer.w_q.asSliceConst(f32), qb, seq_len, d, q_dim, q_pre_norm.?);
            training.autograd.rmsNormRowsForward(q_pre_norm.?, try qn.asSliceConst(f32), cfg.norm_eps, seq_len * cfg.n_heads, cfg.head_dim, q_rot, q_inv_rms.?);
        } else {
            teacher.linearForwardSimd(attn_normed, try layer.w_q.asSliceConst(f32), qb, seq_len, d, q_dim, q_rot);
        }
        if (layer.k_norm) |*kn| {
            teacher.linearForwardSimd(attn_normed, try layer.w_k.asSliceConst(f32), kb, seq_len, d, kv_dim, k_pre_norm.?);
            training.autograd.rmsNormRowsForward(k_pre_norm.?, try kn.asSliceConst(f32), cfg.norm_eps, seq_len * cfg.n_kv_heads, cfg.head_dim, k_rot, k_inv_rms.?);
        } else {
            teacher.linearForwardSimd(attn_normed, try layer.w_k.asSliceConst(f32), kb, seq_len, d, kv_dim, k_rot);
        }
        teacher.linearForwardSimd(attn_normed, try layer.w_v.asSliceConst(f32), vb, seq_len, d, kv_dim, v_buf);

        if (swa_opt) |sw| {
            if (cfg.layerUsesRope(li)) {
                training.autograd.applySwaRopeForwardInPlace(q_rot, sw, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
                training.autograd.applySwaRopeForwardInPlace(k_rot, sw, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
            }
            training.autograd.swaAttentionForward(cfg, sw, q_rot, k_rot, v_buf, attn_probs, ctx_buf, scores);
        } else {
            if (cfg.layerUsesRope(li)) {
                training.autograd.applyRopeForwardInPlaceStride(q_rot, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_stride);
                training.autograd.applyRopeForwardInPlaceStride(k_rot, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_stride);
            }
            const k_src: []const f32 = k_rot;
            const v_src: []const f32 = v_buf;

            for (0..seq_len) |q_pos| {
                const row_off = q_pos * (q_pos + 1) / 2;
                for (0..cfg.n_heads) |head| {
                    const kv_h = head / group_size;
                    const q_vec = q_rot[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];

                    var max_score: f32 = -std.math.inf(f32);
                    for (0..q_pos + 1) |k_pos| {
                        const k_vec = k_src[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        var dot: f32 = 0.0;
                        for (0..cfg.head_dim) |j| dot += q_vec[j] * k_vec[j];
                        const s = dot * scale;
                        scores[k_pos] = s;
                        if (s > max_score) max_score = s;
                    }

                    var sum_exp: f32 = 0.0;
                    for (0..q_pos + 1) |k_pos| {
                        const e = @exp(scores[k_pos] - max_score);
                        scores[k_pos] = e;
                        sum_exp += e;
                    }
                    const inv_sum = 1.0 / sum_exp;
                    const probs_row = attn_probs[head * tri_len + row_off ..][0 .. q_pos + 1];
                    const out_head = ctx_buf[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    @memset(out_head, 0.0);

                    for (0..q_pos + 1) |k_pos| {
                        const prob = scores[k_pos] * inv_sum;
                        probs_row[k_pos] = prob;
                        const v_vec = v_src[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        for (0..cfg.head_dim) |j| out_head[j] += prob * v_vec[j];
                    }
                }
            }
        }

        teacher.linearForwardSimd(ctx_buf, try layer.w_o.asSliceConst(f32), null, seq_len, q_dim, d, sub_out);
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
            h_mid[i] = h[i];
        }

        training.autograd.rmsNormRowsForward(h, try layer.ffn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, ffn_normed, ffn_inv_rms);
        teacher.linearForwardSimd(ffn_normed, try layer.w_gate.asSliceConst(f32), null, seq_len, d, cfg.d_ff, gate);
        teacher.linearForwardSimd(ffn_normed, try layer.w_up.asSliceConst(f32), null, seq_len, d, cfg.d_ff, up);

        for (0..seq_len * cfg.d_ff) |i| {
            const g = gate[i];
            ffn_hidden[i] = (g / (1.0 + @exp(-g))) * up[i];
        }
        teacher.linearForwardSimd(ffn_hidden, try layer.w_down.asSliceConst(f32), null, seq_len, cfg.d_ff, d, sub_out);
        for (0..seq_len * d) |i| h[i] += sub_out[i];

        layer_caches[li] = .{
            .allocator = allocator,
            .h_in = h_in,
            .attn_inv_rms = attn_inv_rms,
            .attn_normed = attn_normed,
            .q_rot = q_rot,
            .k_rot = k_rot,
            .v_buf = v_buf,
            .q_pre_norm = q_pre_norm,
            .q_inv_rms = q_inv_rms,
            .k_pre_norm = k_pre_norm,
            .k_inv_rms = k_inv_rms,
            .attn_probs = attn_probs,
            .ctx_buf = ctx_buf,
            .h_mid = h_mid,
            .ffn_inv_rms = ffn_inv_rms,
            .ffn_normed = ffn_normed,
            .gate = gate,
            .up = up,
            .ffn_hidden = ffn_hidden,
        };
        initialized += 1;
    }

    const final_inv_rms = try allocator.alloc(f32, seq_len);
    errdefer allocator.free(final_inv_rms);
    training.autograd.rmsNormRowsForward(h, try final_norm_w.asSliceConst(f32), cfg.norm_eps, seq_len, d, out, final_inv_rms);

    return .{
        .allocator = allocator,
        .seq_len = seq_len,
        .pos_offset = 0,
        .swa = swa_opt,
        .layers = layer_caches,
        .h_final_in = h,
        .final_inv_rms = final_inv_rms,
    };
}

fn stackBackwardMaskedSimd(
    allocator: std.mem.Allocator,
    cfg: training.StackConfig,
    layers: []const TransformerLayerWeights,
    final_norm_w: *const core.HostTensor,
    grad_layers: []?LayerGradBuf,
    grad_final_norm: ?[]f32,
    cache: *const training.autograd.StackActivationCache,
    d_out: []const f32,
    d_input_accum: []f32,
) Error!void {
    const seq_len = cache.seq_len;
    if (seq_len == 0) return;

    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;

    const dh = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(dh);
    @memset(dh, 0.0);

    rmsNormRowsBackwardOptionalWeight(
        cache.h_final_in,
        try final_norm_w.asSliceConst(f32),
        cache.final_inv_rms,
        d_out,
        seq_len,
        d,
        dh,
        grad_final_norm,
    );

    const d_ffn_hidden = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(d_ffn_hidden);
    const d_gate = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(d_gate);
    const d_up = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(d_up);
    const d_normed = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(d_normed);
    const d_ctx = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(d_ctx);
    const dq = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(dq);
    const dk = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(dk);
    const dv = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(dv);
    const d_prob_len = if (cache.swa) |sw| sw.maxKeys() else seq_len;
    const d_prob = try allocator.alloc(f32, d_prob_len);
    defer allocator.free(d_prob);

    var li: usize = cfg.n_layers;
    while (li > 0) {
        li -= 1;
        const layer = &layers[li];
        const maybe_gl: ?*LayerGradBuf = if (grad_layers[li]) |*g| g else null;
        const lc = &cache.layers[li];

        // FFN sublayer backward
        @memset(d_ffn_hidden, 0.0);
        teacher.linearBackwardSimd(
            lc.ffn_hidden,
            try layer.w_down.asSliceConst(f32),
            dh,
            seq_len,
            cfg.d_ff,
            d,
            d_ffn_hidden,
            if (maybe_gl) |gl| gl.w_down else null,
            null,
        );

        for (0..seq_len * cfg.d_ff) |i| {
            const g = lc.gate[i];
            const sig = 1.0 / (1.0 + @exp(-g));
            const silu_g = g * sig;
            const dsilu_dg = sig * (1.0 + g * (1.0 - sig));
            const dfh = d_ffn_hidden[i];
            d_up[i] = dfh * silu_g;
            d_gate[i] = dfh * lc.up[i] * dsilu_dg;
        }

        @memset(d_normed, 0.0);
        teacher.linearBackwardSimd(
            lc.ffn_normed,
            try layer.w_gate.asSliceConst(f32),
            d_gate,
            seq_len,
            d,
            cfg.d_ff,
            d_normed,
            if (maybe_gl) |gl| gl.w_gate else null,
            null,
        );
        teacher.linearBackwardSimd(
            lc.ffn_normed,
            try layer.w_up.asSliceConst(f32),
            d_up,
            seq_len,
            d,
            cfg.d_ff,
            d_normed,
            if (maybe_gl) |gl| gl.w_up else null,
            null,
        );

        rmsNormRowsBackwardOptionalWeight(
            lc.h_mid,
            try layer.ffn_norm.asSliceConst(f32),
            lc.ffn_inv_rms,
            d_normed,
            seq_len,
            d,
            dh,
            if (maybe_gl) |gl| gl.ffn_norm else null,
        );

        // Attention sublayer backward
        @memset(d_ctx, 0.0);
        teacher.linearBackwardSimd(
            lc.ctx_buf,
            try layer.w_o.asSliceConst(f32),
            dh,
            seq_len,
            q_dim,
            d,
            d_ctx,
            if (maybe_gl) |gl| gl.w_o else null,
            null,
        );

        @memset(dq, 0.0);
        @memset(dk, 0.0);
        @memset(dv, 0.0);

        if (cache.swa) |sw| {
            training.autograd.swaAttentionBackward(cfg, sw, lc.q_rot, lc.k_rot, lc.v_buf, lc.attn_probs, d_ctx, dq, dk, dv, d_prob);
            if (cfg.layerUsesRope(li)) {
                training.autograd.applySwaRopeBackwardInPlace(dq, sw, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
                training.autograd.applySwaRopeBackwardInPlace(dk, sw, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
            }
        } else {
            const k_src: []const f32 = lc.k_rot;
            const v_src: []const f32 = lc.v_buf;

            for (0..seq_len) |q_pos| {
                const row_off = q_pos * (q_pos + 1) / 2;
                for (0..cfg.n_heads) |head| {
                    const kv_h = head / group_size;
                    const d_out_head = d_ctx[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    const probs_row = lc.attn_probs[head * tri_len + row_off ..][0 .. q_pos + 1];

                    var dot_pd: f32 = 0.0;
                    for (0..q_pos + 1) |k_pos| {
                        const prob = probs_row[k_pos];
                        const v_vec = v_src[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        const dv_vec = dv[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];

                        var dp: f32 = 0.0;
                        for (0..cfg.head_dim) |j| {
                            dp += d_out_head[j] * v_vec[j];
                            dv_vec[j] += prob * d_out_head[j];
                        }
                        d_prob[k_pos] = dp;
                        dot_pd += prob * dp;
                    }

                    const q_vec = lc.q_rot[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    const dq_vec = dq[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    for (0..q_pos + 1) |k_pos| {
                        const d_score = probs_row[k_pos] * (d_prob[k_pos] - dot_pd) * scale;
                        const k_vec = k_src[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        const dk_vec = dk[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        for (0..cfg.head_dim) |j| {
                            dq_vec[j] += d_score * k_vec[j];
                            dk_vec[j] += d_score * q_vec[j];
                        }
                    }
                }
            }

            if (cfg.layerUsesRope(li)) {
                training.autograd.applyRopeBackwardInPlaceStride(dq, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_stride);
                training.autograd.applyRopeBackwardInPlaceStride(dk, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_stride);
            }
        }

        const dq_pre: ?[]f32 = if (layer.q_norm != null) try allocator.alloc(f32, seq_len * q_dim) else null;
        defer if (dq_pre) |s| allocator.free(s);
        const dk_pre: ?[]f32 = if (layer.k_norm != null) try allocator.alloc(f32, seq_len * kv_dim) else null;
        defer if (dk_pre) |s| allocator.free(s);

        const dq_proj: []const f32 = if (layer.q_norm) |*qn| blk: {
            @memset(dq_pre.?, 0.0);
            rmsNormRowsBackwardOptionalWeight(
                lc.q_pre_norm.?,
                try qn.asSliceConst(f32),
                lc.q_inv_rms.?,
                dq,
                seq_len * cfg.n_heads,
                cfg.head_dim,
                dq_pre.?,
                if (maybe_gl) |gl| gl.q_norm else null,
            );
            break :blk dq_pre.?;
        } else dq;
        const dk_proj: []const f32 = if (layer.k_norm) |*kn| blk: {
            @memset(dk_pre.?, 0.0);
            rmsNormRowsBackwardOptionalWeight(
                lc.k_pre_norm.?,
                try kn.asSliceConst(f32),
                lc.k_inv_rms.?,
                dk,
                seq_len * cfg.n_kv_heads,
                cfg.head_dim,
                dk_pre.?,
                if (maybe_gl) |gl| gl.k_norm else null,
            );
            break :blk dk_pre.?;
        } else dk;

        @memset(d_normed, 0.0);
        teacher.linearBackwardSimd(
            lc.attn_normed,
            try layer.w_q.asSliceConst(f32),
            dq_proj,
            seq_len,
            d,
            q_dim,
            d_normed,
            if (maybe_gl) |gl| gl.w_q else null,
            if (maybe_gl) |gl| gl.q_bias else null,
        );

        teacher.linearBackwardSimd(
            lc.attn_normed,
            try layer.w_k.asSliceConst(f32),
            dk_proj,
            seq_len,
            d,
            kv_dim,
            d_normed,
            if (maybe_gl) |gl| gl.w_k else null,
            if (maybe_gl) |gl| gl.k_bias else null,
        );
        teacher.linearBackwardSimd(
            lc.attn_normed,
            try layer.w_v.asSliceConst(f32),
            dv,
            seq_len,
            d,
            kv_dim,
            d_normed,
            if (maybe_gl) |gl| gl.w_v else null,
            if (maybe_gl) |gl| gl.v_bias else null,
        );

        rmsNormRowsBackwardOptionalWeight(
            lc.h_in,
            try layer.attn_norm.asSliceConst(f32),
            lc.attn_inv_rms,
            d_normed,
            seq_len,
            d,
            dh,
            if (maybe_gl) |gl| gl.attn_norm else null,
        );
    }

    addSlice(d_input_accum, dh);
}

const ChunkerFwdCache = struct {
    allocator: std.mem.Allocator,
    num_chunks: usize,
    flat_in: usize,
    aux: ?[]f32 = null,
    inv_rms: ?[]f32 = null,

    fn deinit(self: *ChunkerFwdCache) void {
        if (self.aux) |a| self.allocator.free(a);
        if (self.inv_rms) |ir| self.allocator.free(ir);
    }
};

fn chunkerFwdSimd(
    allocator: std.mem.Allocator,
    chunker: *const ChunkerWeights,
    input: []const f32,
    num_chunks: usize,
    chunk_size: usize,
    d_in: usize,
    d_out: usize,
    norm_eps: f32,
    out: []f32,
) Error!ChunkerFwdCache {
    const flat_in = chunk_size * d_in;
    var cache = ChunkerFwdCache{ .allocator = allocator, .num_chunks = num_chunks, .flat_in = flat_in };
    if (num_chunks == 0) return cache;

    switch (chunker.*) {
        .concat => @memcpy(out, input[0 .. num_chunks * flat_in]),
        .rmsnorm_linear => |*w| {
            const normed = try allocator.alloc(f32, num_chunks * flat_in);
            errdefer allocator.free(normed);
            const inv_rms = try allocator.alloc(f32, num_chunks);
            errdefer allocator.free(inv_rms);

            training.autograd.rmsNormRowsForward(
                input[0 .. num_chunks * flat_in],
                try w.norm_weight.asSliceConst(f32),
                norm_eps,
                num_chunks,
                flat_in,
                normed,
                inv_rms,
            );
            teacher.linearForwardSimd(
                normed,
                try w.proj_weight.asSliceConst(f32),
                try w.proj_bias.asSliceConst(f32),
                num_chunks,
                flat_in,
                d_out,
                out,
            );
            cache.aux = normed;
            cache.inv_rms = inv_rms;
        },
        .pos_linear => |*w| {
            const pos_emb = try w.pos_emb.asSliceConst(f32);
            const shifted = try allocator.alloc(f32, num_chunks * flat_in);
            errdefer allocator.free(shifted);
            for (0..num_chunks) |g| {
                const base = g * flat_in;
                for (0..flat_in) |k| shifted[base + k] = input[base + k] + pos_emb[k];
            }
            teacher.linearForwardSimd(
                shifted,
                try w.proj_weight.asSliceConst(f32),
                try w.proj_bias.asSliceConst(f32),
                num_chunks,
                flat_in,
                d_out,
                out,
            );
            cache.aux = shifted;
        },
        .linear => |*w| {
            teacher.linearForwardSimd(
                input[0 .. num_chunks * flat_in],
                try w.proj_weight.asSliceConst(f32),
                try w.proj_bias.asSliceConst(f32),
                num_chunks,
                flat_in,
                d_out,
                out,
            );
        },
    }
    return cache;
}

fn chunkerBwdMaskedSimd(
    allocator: std.mem.Allocator,
    chunker: *const ChunkerWeights,
    gl: *LevelGradBuf,
    cache: *const ChunkerFwdCache,
    input: []const f32,
    d_out: []const f32,
    d_out_dim: usize,
    d_input_accum: []f32,
) Error!void {
    const num_chunks = cache.num_chunks;
    const flat_in = cache.flat_in;
    if (num_chunks == 0) return;

    switch (chunker.*) {
        .concat => addSlice(d_input_accum[0 .. num_chunks * flat_in], d_out[0 .. num_chunks * flat_in]),
        .rmsnorm_linear => |*w| {
            const d_normed = try allocator.alloc(f32, num_chunks * flat_in);
            defer allocator.free(d_normed);
            @memset(d_normed, 0.0);

            teacher.linearBackwardSimd(
                cache.aux.?,
                try w.proj_weight.asSliceConst(f32),
                d_out,
                num_chunks,
                flat_in,
                d_out_dim,
                d_normed,
                gl.chunker_proj_w,
                gl.chunker_proj_b,
            );
            rmsNormRowsBackwardOptionalWeight(
                input[0 .. num_chunks * flat_in],
                try w.norm_weight.asSliceConst(f32),
                cache.inv_rms.?,
                d_normed,
                num_chunks,
                flat_in,
                d_input_accum[0 .. num_chunks * flat_in],
                gl.chunker_norm,
            );
        },
        .pos_linear => |*w| {
            const d_shifted = try allocator.alloc(f32, num_chunks * flat_in);
            defer allocator.free(d_shifted);
            @memset(d_shifted, 0.0);

            teacher.linearBackwardSimd(
                cache.aux.?,
                try w.proj_weight.asSliceConst(f32),
                d_out,
                num_chunks,
                flat_in,
                d_out_dim,
                d_shifted,
                gl.chunker_proj_w,
                gl.chunker_proj_b,
            );
            for (0..num_chunks) |g| {
                const base = g * flat_in;
                addSlice(d_input_accum[base .. base + flat_in], d_shifted[base .. base + flat_in]);
                if (gl.chunker_pos) |gp| addSlice(gp, d_shifted[base .. base + flat_in]);
            }
        },
        .linear => |*w| {
            teacher.linearBackwardSimd(
                input[0 .. num_chunks * flat_in],
                try w.proj_weight.asSliceConst(f32),
                d_out,
                num_chunks,
                flat_in,
                d_out_dim,
                d_input_accum[0 .. num_chunks * flat_in],
                gl.chunker_proj_w,
                gl.chunker_proj_b,
            );
        },
    }
}

const LevelFwdCache = struct {
    allocator: std.mem.Allocator,
    agg_summaries: []f32,
    enc_states: []f32,
    chunker_cache: ChunkerFwdCache,
    enc_stack_cache: ?training.autograd.StackActivationCache,
    conv_prefixes: []f32,
    dec_reconstructions: []f32,
    dec_chunk_caches: []training.autograd.StackActivationCache,

    fn deinit(self: *LevelFwdCache) void {
        self.allocator.free(self.agg_summaries);
        self.allocator.free(self.enc_states);
        self.chunker_cache.deinit();
        if (self.enc_stack_cache) |*ec| ec.deinit();
        self.allocator.free(self.conv_prefixes);
        self.allocator.free(self.dec_reconstructions);
        for (self.dec_chunk_caches) |*dc| dc.deinit();
        self.allocator.free(self.dec_chunk_caches);
    }
};

pub const StepLossMetrics = struct {
    token_nll: f64,
    kl_loss: f64,
    rec_loss: f64,
    valid_targets: usize,
    indexer_needle_loss: f64 = 0.0,
    indexer_prose_loss: f64 = 0.0,
    indexer_needle_hit: f64 = 0.0,
    indexer_needle_count: usize = 0,
};

pub const DistillLossConfig = struct {
    lambda_ce: f32 = 0.5,
    lambda_kl: f32 = 0.5,
    temperature: f32 = 2.0,
    loss_cfg: LossConfig = .{ .alpha = 0.25, .stop_grad_target = true },
};

/// Single-sequence SIMD masked PHOTON forward + backward with combined CE + top-K KL distillation + `alpha * L_rec`.
/// Frozen weights have `null` gradient pointers in `grads`, so both `dW` MACs and weight updates are skipped.
pub fn photonForwardBackwardDistill(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    grads: *MaskedGrads,
    tokens: []const u32,
    distill_ids: ?[]const u32,
    distill_probs: ?[]const f32,
    distill_top_k: usize,
    cfg_loss: DistillLossConfig,
    loss_scale: f32,
) Error!StepLossMetrics {
    const cfg = &weights.config;
    const seq_len = tokens.len;
    if (seq_len < 2) return error.InsufficientTokens;

    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();
    const vocab_size = cfg.vocab_size;

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
    q_counts[0] = seq_len;
    n_counts[0] = seq_len;
    for (1..num_levels + 1) |l| {
        const stride = try cfg.cumStride(l);
        q_counts[l] = seq_len / stride;
        n_counts[l] = (seq_len + stride - 1) / stride;
    }

    const enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(enc_token_inputs);
    const dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(dec_token_inputs);

    try photon.ops.embedLookup(tokens, try weights.enc_embed.asSliceConst(f32), vocab_size, cfg.d_0_enc, enc_token_inputs);
    try photon.ops.embedLookup(tokens, try weights.dec_embed.asSliceConst(f32), vocab_size, d_0_dec, dec_token_inputs);

    const level_caches = try allocator.alloc(LevelFwdCache, num_levels);
    var lc_init: usize = 0;
    defer {
        for (level_caches[0..lc_init]) |*lc| lc.deinit();
        allocator.free(level_caches);
    }

    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const q_l = q_counts[l];
        const n_l = n_counts[l];
        const n_child = n_counts[l - 1];

        const agg = try allocator.alloc(f32, q_l * d_model);
        errdefer allocator.free(agg);
        const enc = try allocator.alloc(f32, q_l * d_model);
        errdefer allocator.free(enc);
        const conv = try allocator.alloc(f32, n_l * r_l * d_dec);
        errdefer allocator.free(conv);
        const dec_rec = try allocator.alloc(f32, n_child * d_dec);
        errdefer allocator.free(dec_rec);
        const dec_chunks = try allocator.alloc(training.autograd.StackActivationCache, n_l);
        errdefer allocator.free(dec_chunks);
        for (dec_chunks) |*dc| {
            dc.* = .{ .allocator = allocator, .seq_len = 0, .pos_offset = 0, .layers = &.{}, .h_final_in = &.{}, .final_inv_rms = &.{} };
        }

        level_caches[lvl] = .{
            .allocator = allocator,
            .agg_summaries = agg,
            .enc_states = enc,
            .chunker_cache = .{ .allocator = allocator, .num_chunks = 0, .flat_in = 0 },
            .enc_stack_cache = null,
            .conv_prefixes = conv,
            .dec_reconstructions = dec_rec,
            .dec_chunk_caches = dec_chunks,
        };
        lc_init += 1;
    }

    // Bottom-up encoding
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const prev_enc: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;
        level_caches[lvl].chunker_cache = try chunkerFwdSimd(
            allocator,
            &weights.levels[lvl].chunker,
            prev_enc,
            num_full,
            cfg.chunk_sizes[lvl],
            cfg.chunkerInputDim(lvl),
            d_model,
            cfg.norm_eps,
            level_caches[lvl].agg_summaries,
        );
        level_caches[lvl].enc_stack_cache = try stackForwardCachedSimd(
            allocator,
            training.StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            level_caches[lvl].agg_summaries,
            num_full,
            level_caches[lvl].enc_states,
        );
    }

    // Top-level causal shift
    const n_top = n_counts[num_levels];
    const top_shifted_latents = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(top_shifted_latents);
    if (weights.start_latent) |*sl| {
        @memcpy(top_shifted_latents[0..d_model], try sl.asSliceConst(f32));
    } else {
        @memset(top_shifted_latents[0..d_model], 0.0);
    }
    if (n_top > 1) {
        @memcpy(
            top_shifted_latents[d_model .. n_top * d_model],
            level_caches[top_lvl].enc_states[0 .. (n_top - 1) * d_model],
        );
    }

    // Top-down teacher-forced decoding
    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const cond_latents: []const f32 = if (lvl == top_lvl)
            top_shifted_latents
        else
            level_caches[lvl + 1].dec_reconstructions;

        teacher.linearForwardSimd(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            try weights.levels[lvl].converter.bias.asSliceConst(f32),
            n_curr,
            d_model,
            r_l * d_dec,
            level_caches[lvl].conv_prefixes,
        );

        if (lvl == 0) {
            const num_tokens = seq_len - 1;
            const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
            const sw = training.autograd.SwaShape{
                .num_chunks = num_active_chunks,
                .r_1 = r_l,
                .c_1 = c_l,
                .num_tokens = num_tokens,
                .swa_window = cfg.local_swa_window,
            };
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const swa_in = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_in);
            const swa_out = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_out);

            @memcpy(swa_in[0 .. pref_rows * d_dec], level_caches[0].conv_prefixes[0 .. pref_rows * d_dec]);
            @memcpy(swa_in[pref_rows * d_dec .. seq_rows * d_dec], dec_token_inputs[0 .. num_tokens * d_dec]);

            level_caches[0].dec_chunk_caches[0] = try stackForwardCachedSimdEx(
                allocator,
                training.StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                swa_in,
                seq_rows,
                sw,
                swa_out,
            );

            @memcpy(level_caches[0].dec_reconstructions[0..d_dec], swa_out[(r_l - 1) * d_dec .. r_l * d_dec]);
            @memcpy(level_caches[0].dec_reconstructions[d_dec .. seq_len * d_dec], swa_out[pref_rows * d_dec .. seq_rows * d_dec]);
        } else {
            const hist_stream: []const f32 = level_caches[lvl - 1].enc_states;
            const max_local_len = r_l + c_l - 1;
            const local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_in);
            const local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_out);

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;

                @memcpy(local_in[0 .. r_l * d_dec], level_caches[lvl].conv_prefixes[g0 * r_l * d_dec ..][0 .. r_l * d_dec]);
                if (m > 1) {
                    @memcpy(local_in[r_l * d_dec .. local_len * d_dec], hist_stream[base * d_dec .. (base + m - 1) * d_dec]);
                }

                level_caches[lvl].dec_chunk_caches[g0] = try stackForwardCachedSimd(
                    allocator,
                    training.StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    local_in[0 .. local_len * d_dec],
                    local_len,
                    local_out[0 .. local_len * d_dec],
                );

                const start_off = (r_l - 1) * d_dec;
                @memcpy(
                    level_caches[lvl].dec_reconstructions[base * d_dec .. (base + m) * d_dec],
                    local_out[start_off .. start_off + m * d_dec],
                );
            }
        }
    }

    // LM head logits `[T, V]` (only positions 1..T-1 are supervised; position 0 unused)
    const logits = try allocator.alloc(f32, seq_len * vocab_size);
    defer allocator.free(logits);
    @memset(logits[0..vocab_size], 0.0);
    teacher.linearForwardSimd(
        level_caches[0].dec_reconstructions[d_0_dec .. seq_len * d_0_dec],
        try weights.lm_head.asSliceConst(f32),
        null,
        seq_len - 1,
        d_0_dec,
        vocab_size,
        logits[vocab_size .. seq_len * vocab_size],
    );

    // Token NLL + Optional Teacher Top-K KL Distillation gradient
    const d_logits = try allocator.alloc(f32, seq_len * vocab_size);
    defer allocator.free(d_logits);
    @memset(d_logits, 0.0);

    const use_kl = (distill_ids != null and distill_probs != null and cfg_loss.lambda_kl > 0.0 and distill_top_k > 0);
    const eff_ce: f32 = if (use_kl) cfg_loss.lambda_ce else 1.0;
    const eff_kl: f32 = if (use_kl) cfg_loss.lambda_kl else 0.0;
    const tau: f32 = cfg_loss.temperature;
    const inv_tau: f32 = 1.0 / tau;

    const num_targets = seq_len - 1;
    const inv_num_targets: f32 = 1.0 / @as(f32, @floatFromInt(num_targets));
    const scale_ce: f32 = loss_scale * inv_num_targets * eff_ce;
    const scale_kl: f32 = loss_scale * inv_num_targets * eff_kl * tau;

    var nll_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;

    const tmp_tau_exp: []f32 = if (use_kl) try allocator.alloc(f32, vocab_size) else &.{};
    defer if (use_kl) allocator.free(tmp_tau_exp);

    for (1..seq_len) |p| {
        const target = tokens[p];
        const row = logits[p * vocab_size ..][0..vocab_size];
        const d_row = d_logits[p * vocab_size ..][0..vocab_size];

        var max_val: f32 = -std.math.inf(f32);
        for (row) |val| {
            if (val > max_val) max_val = val;
        }

        var sum_exp1: f64 = 0.0;
        var sum_expt: f64 = 0.0;
        if (use_kl) {
            for (0..vocab_size) |v| {
                const diff = row[v] - max_val;
                const e1 = @exp(diff);
                const et = @exp(diff * inv_tau);
                d_row[v] = e1;
                tmp_tau_exp[v] = et;
                sum_exp1 += @as(f64, @floatCast(e1));
                sum_expt += @as(f64, @floatCast(et));
            }
        } else {
            for (0..vocab_size) |v| {
                const e1 = @exp(row[v] - max_val);
                d_row[v] = e1;
                sum_exp1 += @as(f64, @floatCast(e1));
            }
        }

        const lse1 = @as(f64, @floatCast(max_val)) + @log(sum_exp1);
        nll_sum += lse1 - @as(f64, @floatCast(row[target]));

        const inv_sum1: f32 = @floatCast(1.0 / sum_exp1);
        if (use_kl) {
            const inv_sumt: f32 = @floatCast(1.0 / sum_expt);
            for (0..vocab_size) |v| {
                const p1 = d_row[v] * inv_sum1;
                const pt = tmp_tau_exp[v] * inv_sumt;
                d_row[v] = p1 * scale_ce + pt * scale_kl;
            }
            d_row[target] -= scale_ce;

            const lset = @as(f64, @floatCast(max_val)) * @as(f64, @floatCast(inv_tau)) + @log(sum_expt);
            const k_off = (p - 1) * distill_top_k;
            const k_ids = distill_ids.?[k_off .. k_off + distill_top_k];
            const k_probs = distill_probs.?[k_off .. k_off + distill_top_k];
            var row_kl: f64 = 0.0;
            for (0..distill_top_k) |ki| {
                const tid = k_ids[ki];
                const q = k_probs[ki];
                d_row[tid] -= q * scale_kl;
                if (q > 1e-12) {
                    const log_p_t = @as(f64, @floatCast(row[tid])) * @as(f64, @floatCast(inv_tau)) - lset;
                    row_kl += @as(f64, @floatCast(q)) * (@log(@as(f64, @floatCast(q))) - log_p_t);
                }
            }
            kl_sum += @max(0.0, row_kl);
        } else {
            for (0..vocab_size) |v| {
                d_row[v] = (d_row[v] * inv_sum1) * scale_ce;
            }
            d_row[target] -= scale_ce;
        }
    }

    // Recursive consistency loss `L_rec`
    var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
    var rec_loss: f64 = 0.0;
    const start_lvl: usize = if (cfg_loss.loss_cfg.rec_loss_include_token_level) 0 else 1;
    var active_levels: usize = 0;

    for (start_lvl..num_levels) |lvl| {
        const unit_stride = try cfg.cumStride(lvl);
        const num_valid_units = seq_len / unit_stride;
        per_level_chunks[lvl] = num_valid_units;
        if (num_valid_units == 0) continue;

        const d = cfg.decoderDimAt(lvl);
        const pred_all = level_caches[lvl].dec_reconstructions;
        const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;

        var dist_sum: f64 = 0.0;
        for (0..num_valid_units) |k| {
            dist_sum += @as(f64, @floatCast(photon.loss.recUnitLoss(
                pred_all[k * d ..][0..d],
                tgt_all[k * d ..][0..d],
                cfg_loss.loss_cfg,
            )));
        }
        rec_loss += dist_sum / @as(f64, @floatFromInt(num_valid_units));
        active_levels += 1;
    }
    if (active_levels > 0) rec_loss /= @as(f64, @floatFromInt(active_levels));

    // Reverse-mode backward pass
    const d_enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(d_enc_token_inputs);
    @memset(d_enc_token_inputs, 0.0);

    const d_dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(d_dec_token_inputs);
    @memset(d_dec_token_inputs, 0.0);

    const d_top_shifted_latents = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(d_top_shifted_latents);
    @memset(d_top_shifted_latents, 0.0);

    const d_dec_recs = try allocator.alloc([]f32, num_levels);
    var ddr_init: usize = 0;
    defer {
        for (d_dec_recs[0..ddr_init]) |s| allocator.free(s);
        allocator.free(d_dec_recs);
    }
    const d_enc_states = try allocator.alloc([]f32, num_levels);
    var des_init: usize = 0;
    defer {
        for (d_enc_states[0..des_init]) |s| allocator.free(s);
        allocator.free(d_enc_states);
    }
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const d_dec = cfg.decoderDimAt(lvl);
        const s_dec = try allocator.alloc(f32, n_counts[l - 1] * d_dec);
        @memset(s_dec, 0.0);
        d_dec_recs[lvl] = s_dec;
        ddr_init += 1;

        const s_enc = try allocator.alloc(f32, q_counts[l] * d_model);
        @memset(s_enc, 0.0);
        d_enc_states[lvl] = s_enc;
        des_init += 1;
    }

    // B1. LM head backward (positions 1..T-1)
    teacher.linearBackwardSimd(
        level_caches[0].dec_reconstructions[d_0_dec .. seq_len * d_0_dec],
        try weights.lm_head.asSliceConst(f32),
        d_logits[vocab_size .. seq_len * vocab_size],
        seq_len - 1,
        d_0_dec,
        vocab_size,
        d_dec_recs[0][d_0_dec .. seq_len * d_0_dec],
        grads.lm_head,
        null,
    );

    // B2. L_rec backward
    if (cfg_loss.loss_cfg.alpha > 0.0 and active_levels > 0) {
        const inv_active: f32 = 1.0 / @as(f32, @floatFromInt(active_levels));
        for (start_lvl..num_levels) |lvl| {
            const num_valid_units = per_level_chunks[lvl];
            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_all = level_caches[lvl].dec_reconstructions;
            const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;
            const d_tgt_all: ?[]f32 = if (cfg_loss.loss_cfg.stop_grad_target)
                null
            else if (lvl == 0)
                d_enc_token_inputs
            else
                d_enc_states[lvl - 1];

            const w_rec = loss_scale * cfg_loss.loss_cfg.alpha * inv_active / @as(f32, @floatFromInt(num_valid_units));
            for (0..num_valid_units) |k| {
                training.autograd.recUnitLossBackward(
                    pred_all[k * d ..][0..d],
                    tgt_all[k * d ..][0..d],
                    cfg_loss.loss_cfg,
                    w_rec,
                    d_dec_recs[lvl][k * d ..][0..d],
                    if (d_tgt_all) |dt| dt[k * d ..][0..d] else null,
                );
            }
        }
    }

    // B3. Top-down decoder backward (`lvl = 0 .. L - 1`)
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const d_u = try allocator.alloc(f32, n_curr * r_l * d_dec);
        defer allocator.free(d_u);
        @memset(d_u, 0.0);

        if (lvl == 0) {
            const cache_swa = &level_caches[0].dec_chunk_caches[0];
            const sw = cache_swa.swa.?;
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const d_lo = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(d_lo);
            const d_li = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(d_li);
            @memset(d_lo, 0.0);
            @memset(d_li, 0.0);

            @memcpy(d_lo[(r_l - 1) * d_dec .. r_l * d_dec], d_dec_recs[0][0..d_dec]);
            @memcpy(d_lo[pref_rows * d_dec .. seq_rows * d_dec], d_dec_recs[0][d_dec .. seq_len * d_dec]);

            try stackBackwardMaskedSimd(
                allocator,
                training.StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                grads.levels[0].dec_layers,
                grads.levels[0].dec_final_norm,
                cache_swa,
                d_lo,
                d_li,
            );

            @memcpy(d_u[0 .. pref_rows * d_dec], d_li[0 .. pref_rows * d_dec]);
            addSlice(d_dec_token_inputs[0 .. sw.num_tokens * d_dec], d_li[pref_rows * d_dec .. seq_rows * d_dec]);
        } else {
            const max_local_len = r_l + c_l - 1;
            const d_local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(d_local_out);
            const d_local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(d_local_in);

            const d_hist_stream: []f32 = d_enc_states[lvl - 1];

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;

                const d_lo = d_local_out[0 .. local_len * d_dec];
                const d_li = d_local_in[0 .. local_len * d_dec];
                @memset(d_lo, 0.0);
                @memset(d_li, 0.0);

                const start_off = (r_l - 1) * d_dec;
                @memcpy(d_lo[start_off .. start_off + m * d_dec], d_dec_recs[lvl][base * d_dec .. (base + m) * d_dec]);

                try stackBackwardMaskedSimd(
                    allocator,
                    training.StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    grads.levels[lvl].dec_layers,
                    grads.levels[lvl].dec_final_norm,
                    &level_caches[lvl].dec_chunk_caches[g0],
                    d_lo,
                    d_li,
                );

                @memcpy(d_u[g0 * r_l * d_dec ..][0 .. r_l * d_dec], d_li[0 .. r_l * d_dec]);
                if (m > 1) {
                    addSlice(d_hist_stream[base * d_dec .. (base + m - 1) * d_dec], d_li[r_l * d_dec .. local_len * d_dec]);
                }
            }
        }

        const cond_latents: []const f32 = if (lvl == top_lvl)
            top_shifted_latents
        else
            level_caches[lvl + 1].dec_reconstructions;
        const d_cond_accum: []f32 = if (lvl == top_lvl)
            d_top_shifted_latents
        else
            d_dec_recs[lvl + 1];

        teacher.linearBackwardSimd(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            d_u,
            n_curr,
            d_model,
            r_l * d_dec,
            d_cond_accum,
            grads.levels[lvl].conv_w,
            grads.levels[lvl].conv_b,
        );
    }

    // B4. Top-level shift backward
    if (grads.start_latent) |g_sl| {
        addSlice(g_sl, d_top_shifted_latents[0..d_model]);
    }
    if (n_top > 1) {
        addSlice(d_enc_states[top_lvl][0 .. (n_top - 1) * d_model], d_top_shifted_latents[d_model .. n_top * d_model]);
    }

    // B5. Bottom-up encoder backward (`lvl = L - 1 .. 0`)
    var enc_lvl_rev: usize = num_levels;
    while (enc_lvl_rev > 0) {
        enc_lvl_rev -= 1;
        const lvl = enc_lvl_rev;
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const d_agg = try allocator.alloc(f32, num_full * d_model);
        defer allocator.free(d_agg);
        @memset(d_agg, 0.0);

        try stackBackwardMaskedSimd(
            allocator,
            training.StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            grads.levels[lvl].enc_layers,
            grads.levels[lvl].enc_final_norm,
            &level_caches[lvl].enc_stack_cache.?,
            d_enc_states[lvl],
            d_agg,
        );

        const prev_enc: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;
        const d_prev_enc: []f32 = if (lvl == 0) d_enc_token_inputs else d_enc_states[lvl - 1];

        try chunkerBwdMaskedSimd(
            allocator,
            &weights.levels[lvl].chunker,
            &grads.levels[lvl],
            &level_caches[lvl].chunker_cache,
            prev_enc,
            d_agg,
            d_model,
            d_prev_enc,
        );
    }

    // B6. Embedding lookup backward (only for unfrozen embedding tables)
    if (grads.enc_embed) |g_enc| {
        for (tokens, 0..) |tok, p| {
            addSlice(
                g_enc[@as(usize, tok) * cfg.d_0_enc ..][0..cfg.d_0_enc],
                d_enc_token_inputs[p * cfg.d_0_enc ..][0..cfg.d_0_enc],
            );
        }
    }
    if (grads.dec_embed) |g_dec| {
        for (tokens, 0..) |tok, p| {
            addSlice(
                g_dec[@as(usize, tok) * d_0_dec ..][0..d_0_dec],
                d_dec_token_inputs[p * d_0_dec ..][0..d_0_dec],
            );
        }
    }

    const inv_t_f64: f64 = 1.0 / @as(f64, @floatFromInt(num_targets));
    return .{
        .token_nll = nll_sum * inv_t_f64,
        .kl_loss = kl_sum * inv_t_f64,
        .rec_loss = rec_loss,
        .valid_targets = num_targets,
    };
}

pub const HiddenAlignLossConfig = struct {
    w_mse: f32 = 1.0,
    w_cos: f32 = 1.0,
    aux_enc1_weight: f32 = 0.05,
    aux_enc2_weight: f32 = 0.05,
    aux_dec2_weight: f32 = 0.05,
    aux_w_mse: f32 = 0.5,
    aux_w_cos: f32 = 1.0,
    eps: f32 = 1e-8,
    loss_cfg: LossConfig = .{ .alpha = 0.25, .stop_grad_target = true },
};

pub const HiddenAlignMetrics = struct {
    final_mse: f64,
    final_cos_dist: f64,
    aux_loss: f64,
    rec_loss: f64,
    total_loss: f64,
    valid_targets: usize,
};

fn hiddenMseCosineRowCpu(
    s_row: []const f32,
    t_row: []const f32,
    w_mse: f32,
    w_cos: f32,
    grad_scale: f32,
    eps: f32,
    d_s_accum: ?[]f32,
) struct { mse: f64, cos_dist: f64 } {
    const dim = s_row.len;
    var sum_sq_diff: f64 = 0.0;
    var dot: f64 = 0.0;
    var ns_sq: f64 = 0.0;
    var nt_sq: f64 = 0.0;
    for (0..dim) |d| {
        const sv: f64 = @floatCast(s_row[d]);
        const tv: f64 = @floatCast(t_row[d]);
        const diff = sv - tv;
        sum_sq_diff += diff * diff;
        dot += sv * tv;
        ns_sq += sv * sv;
        nt_sq += tv * tv;
    }
    const inv_dim: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    const mse = sum_sq_diff * inv_dim;
    const prod = @sqrt(ns_sq) * @sqrt(nt_sq);
    const eps_f64: f64 = @floatCast(eps);
    const cos_dist = 1.0 - (dot / @max(prod, eps_f64));

    if (d_s_accum) |ds| {
        const mse_coeff: f32 = @floatCast(@as(f64, @floatCast(grad_scale * w_mse)) * 2.0 * inv_dim);
        for (0..dim) |d| {
            ds[d] += mse_coeff * (s_row[d] - t_row[d]);
        }
        if (w_cos != 0.0) {
            training.autograd.cosineDistanceBackward(
                s_row,
                t_row,
                eps,
                grad_scale * w_cos,
                ds,
                null,
            );
        }
    }
    return .{ .mse = mse, .cos_dist = cos_dist };
}

/// CPU reference for Stage-0 direct teacher hidden-state alignment + chunk-boundary taps + `alpha * L_rec`.
/// Skips `lm_head` forward/backward completely (used for strict CPU-vs-Metal Stage-0 gradient parity!).
pub fn photonForwardBackwardHiddenAlign(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    grads: *MaskedGrads,
    tokens: []const u32,
    teacher_h_final: []const f32, // [seq_len, D]
    teacher_h_e1: ?[]const f32, // optional [seq_len, D]
    teacher_h_e2: ?[]const f32, // optional [seq_len, D]
    teacher_h_d2: ?[]const f32, // optional [seq_len, D]
    cfg_loss: HiddenAlignLossConfig,
    loss_scale: f32,
) Error!HiddenAlignMetrics {
    const cfg = &weights.config;
    const seq_len = tokens.len;
    if (seq_len < 2) return error.InsufficientTokens;

    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();
    const vocab_size = cfg.vocab_size;

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
    q_counts[0] = seq_len;
    n_counts[0] = seq_len;
    for (1..num_levels + 1) |l| {
        const stride = try cfg.cumStride(l);
        q_counts[l] = seq_len / stride;
        n_counts[l] = (seq_len + stride - 1) / stride;
    }

    const enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(enc_token_inputs);
    const dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(dec_token_inputs);

    try photon.ops.embedLookup(tokens, try weights.enc_embed.asSliceConst(f32), vocab_size, cfg.d_0_enc, enc_token_inputs);
    try photon.ops.embedLookup(tokens, try weights.dec_embed.asSliceConst(f32), vocab_size, d_0_dec, dec_token_inputs);

    const level_caches = try allocator.alloc(LevelFwdCache, num_levels);
    var initialized_levels: usize = 0;
    defer {
        for (level_caches[0..initialized_levels]) |*lc| lc.deinit();
        allocator.free(level_caches);
    }

    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const q_l = q_counts[l];
        const n_l = n_counts[l];
        const n_child = n_counts[l - 1];

        const agg = try allocator.alloc(f32, q_l * d_model);
        errdefer allocator.free(agg);
        const enc_s = try allocator.alloc(f32, q_l * d_model);
        errdefer allocator.free(enc_s);
        const conv_p = try allocator.alloc(f32, n_l * r_l * d_dec);
        errdefer allocator.free(conv_p);
        const dec_r = try allocator.alloc(f32, n_child * d_dec);
        errdefer allocator.free(dec_r);

        level_caches[lvl] = .{
            .allocator = allocator,
            .agg_summaries = agg,
            .enc_states = enc_s,
            .chunker_cache = .{ .allocator = allocator, .num_chunks = 0, .flat_in = 0 },
            .enc_stack_cache = null,
            .conv_prefixes = conv_p,
            .dec_reconstructions = dec_r,
            .dec_chunk_caches = &.{},
        };
        initialized_levels += 1;
    }

    // Bottom-up encoding
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const c_l = cfg.chunk_sizes[lvl];
        const d_in = cfg.chunkerInputDim(lvl);
        const prev_enc: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;

        level_caches[lvl].chunker_cache = try chunkerFwdSimd(
            allocator,
            &weights.levels[lvl].chunker,
            prev_enc,
            num_full,
            c_l,
            d_in,
            d_model,
            cfg.norm_eps,
            level_caches[lvl].agg_summaries,
        );
        level_caches[lvl].enc_stack_cache = try stackForwardCachedSimd(
            allocator,
            training.StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            level_caches[lvl].agg_summaries,
            num_full,
            level_caches[lvl].enc_states,
        );
    }

    // Top-level shift
    const n_top = n_counts[num_levels];
    const top_shifted_latents = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(top_shifted_latents);
    if (weights.start_latent) |*sl| {
        @memcpy(top_shifted_latents[0..d_model], try sl.asSliceConst(f32));
    } else {
        @memset(top_shifted_latents[0..d_model], 0.0);
    }
    if (n_top > 1) {
        @memcpy(top_shifted_latents[d_model .. n_top * d_model], level_caches[top_lvl].enc_states[0 .. (n_top - 1) * d_model]);
    }

    // Top-down decoding
    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const cond_latents: []const f32 = if (lvl == top_lvl)
            top_shifted_latents
        else
            level_caches[lvl + 1].dec_reconstructions;

        teacher.linearForwardSimd(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            try weights.levels[lvl].converter.bias.asSliceConst(f32),
            n_curr,
            d_model,
            r_l * d_dec,
            level_caches[lvl].conv_prefixes,
        );

        if (lvl == 0) {
            const num_tokens = seq_len - 1;
            const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
            const sw = training.autograd.SwaShape{
                .num_chunks = num_active_chunks,
                .r_1 = r_l,
                .c_1 = c_l,
                .num_tokens = num_tokens,
                .swa_window = cfg.local_swa_window,
            };
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const chunk_caches = try allocator.alloc(training.autograd.StackActivationCache, 1);
            errdefer allocator.free(chunk_caches);
            const swa_in = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_in);
            const swa_out = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_out);

            @memcpy(swa_in[0 .. pref_rows * d_dec], level_caches[0].conv_prefixes[0 .. pref_rows * d_dec]);
            @memcpy(swa_in[pref_rows * d_dec .. seq_rows * d_dec], dec_token_inputs[0 .. num_tokens * d_dec]);

            chunk_caches[0] = try stackForwardCachedSimdEx(
                allocator,
                training.StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                swa_in,
                seq_rows,
                sw,
                swa_out,
            );
            @memcpy(level_caches[0].dec_reconstructions[0..d_dec], swa_out[(r_l - 1) * d_dec .. r_l * d_dec]);
            @memcpy(level_caches[0].dec_reconstructions[d_dec .. seq_len * d_dec], swa_out[pref_rows * d_dec .. seq_rows * d_dec]);
            level_caches[0].dec_chunk_caches = chunk_caches;
        } else {
            const hist_stream: []const f32 = level_caches[lvl - 1].enc_states;
            const chunk_caches = try allocator.alloc(training.autograd.StackActivationCache, n_curr);
            var cc_init: usize = 0;
            errdefer {
                for (chunk_caches[0..cc_init]) |*cc| cc.deinit();
                allocator.free(chunk_caches);
            }

            const max_local_len = r_l + c_l - 1;
            const local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_in);
            const local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_out);

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;

                const prefix_g = level_caches[lvl].conv_prefixes[g0 * r_l * d_dec ..][0 .. r_l * d_dec];
                @memcpy(local_in[0 .. r_l * d_dec], prefix_g);
                if (m > 1) {
                    @memcpy(local_in[r_l * d_dec .. local_len * d_dec], hist_stream[base * d_dec .. (base + m - 1) * d_dec]);
                }

                chunk_caches[g0] = try stackForwardCachedSimd(
                    allocator,
                    training.StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    local_in[0 .. local_len * d_dec],
                    local_len,
                    local_out[0 .. local_len * d_dec],
                );
                cc_init += 1;

                const start_off = (r_l - 1) * d_dec;
                @memcpy(
                    level_caches[lvl].dec_reconstructions[base * d_dec .. (base + m) * d_dec],
                    local_out[start_off .. start_off + m * d_dec],
                );
            }
            level_caches[lvl].dec_chunk_caches = chunk_caches;
        }
    }

    // Allocate backward accumulators
    const d_enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(d_enc_token_inputs);
    @memset(d_enc_token_inputs, 0.0);

    const d_dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(d_dec_token_inputs);
    @memset(d_dec_token_inputs, 0.0);

    const d_top_shifted_latents = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(d_top_shifted_latents);
    @memset(d_top_shifted_latents, 0.0);

    const d_dec_recs = try allocator.alloc([]f32, num_levels);
    var ddr_init: usize = 0;
    defer {
        for (d_dec_recs[0..ddr_init]) |s| allocator.free(s);
        allocator.free(d_dec_recs);
    }
    const d_enc_states = try allocator.alloc([]f32, num_levels);
    var des_init: usize = 0;
    defer {
        for (d_enc_states[0..des_init]) |s| allocator.free(s);
        allocator.free(d_enc_states);
    }
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const d_dec = cfg.decoderDimAt(lvl);
        const s_dec = try allocator.alloc(f32, n_counts[l - 1] * d_dec);
        @memset(s_dec, 0.0);
        d_dec_recs[lvl] = s_dec;
        ddr_init += 1;

        const s_enc = try allocator.alloc(f32, q_counts[l] * d_model);
        @memset(s_enc, 0.0);
        d_enc_states[lvl] = s_enc;
        des_init += 1;
    }

    // 1. Primary hidden-state alignment loss on dec[1] (Convention P: p in 1..T-1 vs teacher p-1)
    const num_targets = seq_len - 1;
    const primary_scale: f32 = loss_scale / @as(f32, @floatFromInt(num_targets));
    var mse_sum: f64 = 0.0;
    var cos_sum: f64 = 0.0;
    for (1..seq_len) |p| {
        const r = hiddenMseCosineRowCpu(
            level_caches[0].dec_reconstructions[p * d_0_dec ..][0..d_0_dec],
            teacher_h_final[(p - 1) * d_0_dec ..][0..d_0_dec],
            cfg_loss.w_mse,
            cfg_loss.w_cos,
            primary_scale,
            cfg_loss.eps,
            d_dec_recs[0][p * d_0_dec ..][0..d_0_dec],
        );
        mse_sum += r.mse;
        cos_sum += r.cos_dist;
    }
    const final_mse = mse_sum / @as(f64, @floatFromInt(num_targets));
    const final_cos_dist = cos_sum / @as(f64, @floatFromInt(num_targets));

    // 2. Optional intermediate stack chunk-boundary alignment losses
    var aux_loss: f64 = 0.0;
    if (teacher_h_e1) |h_e1| {
        const q1 = q_counts[1];
        if (cfg_loss.aux_enc1_weight > 0.0 and q1 > 0) {
            const c1 = cfg.chunk_sizes[0];
            const sc = loss_scale * cfg_loss.aux_enc1_weight / @as(f32, @floatFromInt(q1));
            var acc: f64 = 0.0;
            for (0..q1) |g| {
                const t_pos = (g + 1) * c1 - 1;
                const r = hiddenMseCosineRowCpu(
                    level_caches[0].enc_states[g * d_model ..][0..d_model],
                    h_e1[t_pos * d_model ..][0..d_model],
                    cfg_loss.aux_w_mse,
                    cfg_loss.aux_w_cos,
                    sc,
                    cfg_loss.eps,
                    d_enc_states[0][g * d_model ..][0..d_model],
                );
                acc += @as(f64, @floatCast(cfg_loss.aux_w_mse)) * r.mse + @as(f64, @floatCast(cfg_loss.aux_w_cos)) * r.cos_dist;
            }
            aux_loss += @as(f64, @floatCast(cfg_loss.aux_enc1_weight)) * (acc / @as(f64, @floatFromInt(q1)));
        }
    }
    if (num_levels >= 2) {
        if (teacher_h_e2) |h_e2| {
            const q2 = q_counts[2];
            if (cfg_loss.aux_enc2_weight > 0.0 and q2 > 0) {
                const stride2 = cfg.chunk_sizes[0] * cfg.chunk_sizes[1];
                const sc = loss_scale * cfg_loss.aux_enc2_weight / @as(f32, @floatFromInt(q2));
                var acc: f64 = 0.0;
                for (0..q2) |g| {
                    const t_pos = (g + 1) * stride2 - 1;
                    const r = hiddenMseCosineRowCpu(
                        level_caches[1].enc_states[g * d_model ..][0..d_model],
                        h_e2[t_pos * d_model ..][0..d_model],
                        cfg_loss.aux_w_mse,
                        cfg_loss.aux_w_cos,
                        sc,
                        cfg_loss.eps,
                        d_enc_states[1][g * d_model ..][0..d_model],
                    );
                    acc += @as(f64, @floatCast(cfg_loss.aux_w_mse)) * r.mse + @as(f64, @floatCast(cfg_loss.aux_w_cos)) * r.cos_dist;
                }
                aux_loss += @as(f64, @floatCast(cfg_loss.aux_enc2_weight)) * (acc / @as(f64, @floatFromInt(q2)));
            }
        }
        if (teacher_h_d2) |h_d2| {
            const n1 = n_counts[1];
            if (cfg_loss.aux_dec2_weight > 0.0 and n1 > 1) {
                const c1 = cfg.chunk_sizes[0];
                const sc = loss_scale * cfg_loss.aux_dec2_weight / @as(f32, @floatFromInt(n1 - 1));
                var acc: f64 = 0.0;
                for (1..n1) |g| {
                    const t_pos = g * c1 - 1;
                    const r = hiddenMseCosineRowCpu(
                        level_caches[1].dec_reconstructions[g * d_model ..][0..d_model],
                        h_d2[t_pos * d_model ..][0..d_model],
                        cfg_loss.aux_w_mse,
                        cfg_loss.aux_w_cos,
                        sc,
                        cfg_loss.eps,
                        d_dec_recs[1][g * d_model ..][0..d_model],
                    );
                    acc += @as(f64, @floatCast(cfg_loss.aux_w_mse)) * r.mse + @as(f64, @floatCast(cfg_loss.aux_w_cos)) * r.cos_dist;
                }
                aux_loss += @as(f64, @floatCast(cfg_loss.aux_dec2_weight)) * (acc / @as(f64, @floatFromInt(n1 - 1)));
            }
        }
    }

    // 3. Recursive consistency loss `L_rec` forward + backward
    var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
    var rec_loss: f64 = 0.0;
    const start_lvl: usize = if (cfg_loss.loss_cfg.rec_loss_include_token_level) 0 else 1;
    var active_levels: usize = 0;

    for (start_lvl..num_levels) |lvl| {
        const unit_stride = try cfg.cumStride(lvl);
        const num_valid_units = seq_len / unit_stride;
        per_level_chunks[lvl] = num_valid_units;
        if (num_valid_units == 0) continue;

        const d = cfg.decoderDimAt(lvl);
        const pred_all = level_caches[lvl].dec_reconstructions;
        const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;

        var dist_sum: f64 = 0.0;
        for (0..num_valid_units) |k| {
            dist_sum += @as(f64, @floatCast(photon.loss.recUnitLoss(
                pred_all[k * d ..][0..d],
                tgt_all[k * d ..][0..d],
                cfg_loss.loss_cfg,
            )));
        }
        rec_loss += dist_sum / @as(f64, @floatFromInt(num_valid_units));
        active_levels += 1;
    }
    if (active_levels > 0) rec_loss /= @as(f64, @floatFromInt(active_levels));

    if (cfg_loss.loss_cfg.alpha > 0.0 and active_levels > 0) {
        const inv_active: f32 = 1.0 / @as(f32, @floatFromInt(active_levels));
        for (start_lvl..num_levels) |lvl| {
            const num_valid_units = per_level_chunks[lvl];
            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_all = level_caches[lvl].dec_reconstructions;
            const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;
            const d_tgt_all: ?[]f32 = if (cfg_loss.loss_cfg.stop_grad_target)
                null
            else if (lvl == 0)
                d_enc_token_inputs
            else
                d_enc_states[lvl - 1];

            const w_rec = loss_scale * cfg_loss.loss_cfg.alpha * inv_active / @as(f32, @floatFromInt(num_valid_units));
            for (0..num_valid_units) |k| {
                training.autograd.recUnitLossBackward(
                    pred_all[k * d ..][0..d],
                    tgt_all[k * d ..][0..d],
                    cfg_loss.loss_cfg,
                    w_rec,
                    d_dec_recs[lvl][k * d ..][0..d],
                    if (d_tgt_all) |dt| dt[k * d ..][0..d] else null,
                );
            }
        }
    }

    // 4. Top-down decoder backward (`lvl = 0 .. L - 1`)
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const d_u = try allocator.alloc(f32, n_curr * r_l * d_dec);
        defer allocator.free(d_u);
        @memset(d_u, 0.0);

        if (lvl == 0) {
            const cache_swa = &level_caches[0].dec_chunk_caches[0];
            const sw = cache_swa.swa.?;
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const d_lo = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(d_lo);
            const d_li = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(d_li);
            @memset(d_lo, 0.0);
            @memset(d_li, 0.0);

            @memcpy(d_lo[(r_l - 1) * d_dec .. r_l * d_dec], d_dec_recs[0][0..d_dec]);
            @memcpy(d_lo[pref_rows * d_dec .. seq_rows * d_dec], d_dec_recs[0][d_dec .. seq_len * d_dec]);

            try stackBackwardMaskedSimd(
                allocator,
                training.StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                grads.levels[0].dec_layers,
                grads.levels[0].dec_final_norm,
                cache_swa,
                d_lo,
                d_li,
            );

            @memcpy(d_u[0 .. pref_rows * d_dec], d_li[0 .. pref_rows * d_dec]);
            addSlice(d_dec_token_inputs[0 .. sw.num_tokens * d_dec], d_li[pref_rows * d_dec .. seq_rows * d_dec]);
        } else {
            const max_local_len = r_l + c_l - 1;
            const d_local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(d_local_out);
            const d_local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(d_local_in);

            const d_hist_stream: []f32 = d_enc_states[lvl - 1];

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;

                const d_lo = d_local_out[0 .. local_len * d_dec];
                const d_li = d_local_in[0 .. local_len * d_dec];
                @memset(d_lo, 0.0);
                @memset(d_li, 0.0);

                const start_off = (r_l - 1) * d_dec;
                @memcpy(d_lo[start_off .. start_off + m * d_dec], d_dec_recs[lvl][base * d_dec .. (base + m) * d_dec]);

                try stackBackwardMaskedSimd(
                    allocator,
                    training.StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    grads.levels[lvl].dec_layers,
                    grads.levels[lvl].dec_final_norm,
                    &level_caches[lvl].dec_chunk_caches[g0],
                    d_lo,
                    d_li,
                );

                @memcpy(d_u[g0 * r_l * d_dec ..][0 .. r_l * d_dec], d_li[0 .. r_l * d_dec]);
                if (m > 1) {
                    addSlice(d_hist_stream[base * d_dec .. (base + m - 1) * d_dec], d_li[r_l * d_dec .. local_len * d_dec]);
                }
            }
        }

        const cond_latents: []const f32 = if (lvl == top_lvl)
            top_shifted_latents
        else
            level_caches[lvl + 1].dec_reconstructions;
        const d_cond_accum: []f32 = if (lvl == top_lvl)
            d_top_shifted_latents
        else
            d_dec_recs[lvl + 1];

        teacher.linearBackwardSimd(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            d_u,
            n_curr,
            d_model,
            r_l * d_dec,
            d_cond_accum,
            grads.levels[lvl].conv_w,
            grads.levels[lvl].conv_b,
        );
    }

    // 5. Top-level shift backward
    if (grads.start_latent) |g_sl| {
        addSlice(g_sl, d_top_shifted_latents[0..d_model]);
    }
    if (n_top > 1) {
        addSlice(d_enc_states[top_lvl][0 .. (n_top - 1) * d_model], d_top_shifted_latents[d_model .. n_top * d_model]);
    }

    // 6. Bottom-up encoder backward (`lvl = L - 1 .. 0`)
    var enc_lvl_rev: usize = num_levels;
    while (enc_lvl_rev > 0) {
        enc_lvl_rev -= 1;
        const lvl = enc_lvl_rev;
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const d_agg = try allocator.alloc(f32, num_full * d_model);
        defer allocator.free(d_agg);
        @memset(d_agg, 0.0);

        try stackBackwardMaskedSimd(
            allocator,
            training.StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            grads.levels[lvl].enc_layers,
            grads.levels[lvl].enc_final_norm,
            &level_caches[lvl].enc_stack_cache.?,
            d_enc_states[lvl],
            d_agg,
        );

        const prev_enc: []const f32 = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;
        const d_prev_enc: []f32 = if (lvl == 0) d_enc_token_inputs else d_enc_states[lvl - 1];

        try chunkerBwdMaskedSimd(
            allocator,
            &weights.levels[lvl].chunker,
            &grads.levels[lvl],
            &level_caches[lvl].chunker_cache,
            prev_enc,
            d_agg,
            d_model,
            d_prev_enc,
        );
    }

    // 7. Embedding lookup backward
    if (grads.enc_embed) |g_enc| {
        for (tokens, 0..) |tok, p| {
            addSlice(
                g_enc[@as(usize, tok) * cfg.d_0_enc ..][0..cfg.d_0_enc],
                d_enc_token_inputs[p * cfg.d_0_enc ..][0..cfg.d_0_enc],
            );
        }
    }
    if (grads.dec_embed) |g_dec| {
        for (tokens, 0..) |tok, p| {
            addSlice(
                g_dec[@as(usize, tok) * d_0_dec ..][0..d_0_dec],
                d_dec_token_inputs[p * d_0_dec ..][0..d_0_dec],
            );
        }
    }

    const total_loss = @as(f64, @floatCast(cfg_loss.w_mse)) * final_mse +
        @as(f64, @floatCast(cfg_loss.w_cos)) * final_cos_dist +
        aux_loss +
        @as(f64, @floatCast(cfg_loss.loss_cfg.alpha)) * rec_loss;

    return .{
        .final_mse = final_mse,
        .final_cos_dist = final_cos_dist,
        .aux_loss = aux_loss,
        .rec_loss = rec_loss,
        .total_loss = total_loss,
        .valid_targets = num_targets,
    };
}

// ---------------------------------------------------------------------------
// Fast Multi-Threaded PHOTON Calibration / Distillation Loop
// ---------------------------------------------------------------------------

pub const CalibrateConfig = struct {
    steps: usize = 120,
    batch_size: usize = 8,
    seed: u64 = 42,
    num_threads: usize = 8,
    adapter_lr: f32 = 1e-3,
    min_lr: f32 = 1e-4,
    backbone_lr_scale: f32 = 0.1,
    vocab_lr_scale: f32 = 0.15,
    weight_decay: f32 = 0.01,
    grad_clip_norm: f32 = 1.0,
    warmup_steps: usize = 15,
    distill: DistillLossConfig = .{},
    log_every: usize = 20,
};

pub const CalibrateSummary = struct {
    steps_run: usize,
    trainable_params: u64,
    total_params: u64,
    tokens_processed: u64,
    elapsed_ns: u64,
    initial_step_nll: f64,
    final_step_nll: f64,
    initial_step_kl: f64,
    final_step_kl: f64,
    initial_step_rec: f64,
    final_step_rec: f64,
    val_eval: training.EvalMetrics,
};

/// Multi-threaded pure-Zig calibration/distillation trainer over `train_windows` with optional
/// precomputed `distill_cache`, updating ONLY unfrozen parameters specified by `mask`.
pub fn calibratePhoton(
    allocator: std.mem.Allocator,
    weights: *PhotonWeights,
    mask: TrainableMask,
    train_windows: []const []const u32,
    distill_cache: ?*const TeacherDistillCache,
    val_windows: []const []const u32,
    cfg: CalibrateConfig,
    log_writer: ?*std.Io.Writer,
) Error!CalibrateSummary {
    if (train_windows.len == 0) return error.EmptyCorpus;

    const trainable_params = mask.countTrainableParams(weights);
    if (trainable_params == 0) return error.NoTrainableParameters;

    const n_workers: usize = @max(1, @min(cfg.num_threads, @min(16, cfg.batch_size)));
    const worker_grads = try allocator.alloc(MaskedGrads, n_workers);
    var wg_init: usize = 0;
    defer {
        for (worker_grads[0..wg_init]) |*g| g.deinit();
        allocator.free(worker_grads);
    }
    for (0..n_workers) |t| {
        worker_grads[t] = try MaskedGrads.allocZeroed(allocator, &weights.config, &mask);
        wg_init += 1;
    }

    const pairs = try collectDiffParamGrads(allocator, weights, &worker_grads[0], cfg.backbone_lr_scale, cfg.vocab_lr_scale);
    defer allocator.free(pairs);

    const adamw_cfg = training.AdamWConfig{
        .lr = cfg.adapter_lr,
        .min_lr = cfg.min_lr,
        .beta1 = 0.9,
        .beta2 = 0.95,
        .eps = 1e-8,
        .weight_decay = cfg.weight_decay,
        .grad_clip_norm = cfg.grad_clip_norm,
        .warmup_steps = @min(cfg.warmup_steps, @max(cfg.steps / 5, 1)),
        .total_steps = cfg.steps,
    };
    var opt = try DiffAdamW.init(allocator, pairs, adamw_cfg);
    defer opt.deinit();

    var rng = DeterministicRng.init(cfg.seed);
    const inv_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size));

    const batch_indices = try allocator.alloc(usize, cfg.batch_size);
    defer allocator.free(batch_indices);

    const start_ns = nowNs();
    var initial_nll: f64 = 0.0;
    var final_nll: f64 = 0.0;
    var initial_kl: f64 = 0.0;
    var final_kl: f64 = 0.0;
    var initial_rec: f64 = 0.0;
    var final_rec: f64 = 0.0;
    var tokens_processed: u64 = 0;

    const BatchWorker = struct {
        allocator: std.mem.Allocator,
        weights: *const PhotonWeights,
        grads: *MaskedGrads,
        train_windows: []const []const u32,
        distill_cache: ?*const TeacherDistillCache,
        batch_indices: []const usize,
        b_start: usize,
        b_end: usize,
        distill_cfg: DistillLossConfig,
        inv_batch: f32,
        nll_sum: *f64,
        kl_sum: *f64,
        rec_sum: *f64,
        tok_sum: *u64,
        err_out: *?Error,

        fn run(ctx: @This()) void {
            ctx.grads.zero();
            var local_nll: f64 = 0.0;
            var local_kl: f64 = 0.0;
            var local_rec: f64 = 0.0;
            var local_toks: u64 = 0;

            for (ctx.b_start..ctx.b_end) |bi| {
                const wi = ctx.batch_indices[bi];
                const win = ctx.train_windows[wi];
                const d_ids: ?[]const u32 = if (ctx.distill_cache) |dc| dc.windowIds(wi) else null;
                const d_probs: ?[]const f32 = if (ctx.distill_cache) |dc| dc.windowProbs(wi) else null;
                const d_k: usize = if (ctx.distill_cache) |dc| dc.top_k else 0;

                const res = photonForwardBackwardDistill(
                    ctx.allocator,
                    ctx.weights,
                    ctx.grads,
                    win,
                    d_ids,
                    d_probs,
                    d_k,
                    ctx.distill_cfg,
                    ctx.inv_batch,
                ) catch |e| {
                    ctx.err_out.* = e;
                    return;
                };
                local_nll += res.token_nll;
                local_kl += res.kl_loss;
                local_rec += res.rec_loss;
                local_toks += @intCast(res.valid_targets);
            }

            ctx.nll_sum.* = local_nll;
            ctx.kl_sum.* = local_kl;
            ctx.rec_sum.* = local_rec;
            ctx.tok_sum.* = local_toks;
        }
    };

    for (0..cfg.steps) |step_idx| {
        for (0..cfg.batch_size) |bi| {
            batch_indices[bi] = @intCast(rng.nextU64() % train_windows.len);
        }

        var w_nll: [16]f64 = @splat(0.0);
        var w_kl: [16]f64 = @splat(0.0);
        var w_rec: [16]f64 = @splat(0.0);
        var w_tok: [16]u64 = @splat(0);
        var w_err: [16]?Error = @splat(null);
        var handles: [16]?std.Thread = @splat(null);

        const chunk = (cfg.batch_size + n_workers - 1) / n_workers;

        for (1..n_workers) |t| {
            const start = t * chunk;
            if (start >= cfg.batch_size) break;
            const end = @min(start + chunk, cfg.batch_size);
            handles[t] = std.Thread.spawn(.{}, BatchWorker.run, .{BatchWorker{
                .allocator = allocator,
                .weights = weights,
                .grads = &worker_grads[t],
                .train_windows = train_windows,
                .distill_cache = distill_cache,
                .batch_indices = batch_indices,
                .b_start = start,
                .b_end = end,
                .distill_cfg = cfg.distill,
                .inv_batch = inv_batch,
                .nll_sum = &w_nll[t],
                .kl_sum = &w_kl[t],
                .rec_sum = &w_rec[t],
                .tok_sum = &w_tok[t],
                .err_out = &w_err[t],
            }}) catch null;
            if (handles[t] == null) {
                BatchWorker.run(.{
                    .allocator = allocator,
                    .weights = weights,
                    .grads = &worker_grads[t],
                    .train_windows = train_windows,
                    .distill_cache = distill_cache,
                    .batch_indices = batch_indices,
                    .b_start = start,
                    .b_end = end,
                    .distill_cfg = cfg.distill,
                    .inv_batch = inv_batch,
                    .nll_sum = &w_nll[t],
                    .kl_sum = &w_kl[t],
                    .rec_sum = &w_rec[t],
                    .tok_sum = &w_tok[t],
                    .err_out = &w_err[t],
                });
            }
        }

        BatchWorker.run(.{
            .allocator = allocator,
            .weights = weights,
            .grads = &worker_grads[0],
            .train_windows = train_windows,
            .distill_cache = distill_cache,
            .batch_indices = batch_indices,
            .b_start = 0,
            .b_end = @min(chunk, cfg.batch_size),
            .distill_cfg = cfg.distill,
            .inv_batch = inv_batch,
            .nll_sum = &w_nll[0],
            .kl_sum = &w_kl[0],
            .rec_sum = &w_rec[0],
            .tok_sum = &w_tok[0],
            .err_out = &w_err[0],
        });

        for (1..n_workers) |t| {
            if (handles[t]) |h| h.join();
        }
        for (0..n_workers) |t| {
            if (w_err[t]) |e| return e;
        }

        // Deterministic fixed-order gradient reduction into worker 0.
        for (1..n_workers) |t| {
            if (t * chunk < cfg.batch_size) {
                worker_grads[0].addFrom(&worker_grads[t]);
            }
        }

        const opt_res = opt.step(pairs);

        var step_nll_sum: f64 = 0.0;
        var step_kl_sum: f64 = 0.0;
        var step_rec_sum: f64 = 0.0;
        for (0..n_workers) |t| {
            step_nll_sum += w_nll[t];
            step_kl_sum += w_kl[t];
            step_rec_sum += w_rec[t];
            tokens_processed += w_tok[t];
        }
        const inv_b: f64 = 1.0 / @as(f64, @floatFromInt(cfg.batch_size));
        const s_nll = step_nll_sum * inv_b;
        const s_kl = step_kl_sum * inv_b;
        const s_rec = step_rec_sum * inv_b;

        if (step_idx == 0) {
            initial_nll = s_nll;
            initial_kl = s_kl;
            initial_rec = s_rec;
        }
        final_nll = s_nll;
        final_kl = s_kl;
        final_rec = s_rec;

        if (log_writer) |lw| {
            if (cfg.log_every > 0 and ((step_idx + 1) % cfg.log_every == 0 or step_idx == 0 or step_idx + 1 == cfg.steps)) {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                lw.print("  step {d:4}/{d} | nll={d:.4} ppl={d:.2} kl={d:.4} l_rec={d:.4} | lr={d:.5} gnorm={d:.3} | {d:.1}s\n", .{
                    step_idx + 1,
                    cfg.steps,
                    s_nll,
                    @exp(s_nll),
                    s_kl,
                    s_rec,
                    opt_res.lr,
                    opt_res.grad_norm,
                    elapsed_s,
                }) catch {};
                lw.flush() catch {};
            }
        }
    }

    if (cfg.steps > 0) {
        weights.is_synthetic_fixture = false;
    }
    const elapsed_ns = nowNs() -| start_ns;
    const val_eval = try evalPhotonFast(allocator, weights, val_windows, cfg.distill.loss_cfg, cfg.num_threads);

    return .{
        .steps_run = cfg.steps,
        .trainable_params = trainable_params,
        .total_params = weights.totalParams(),
        .tokens_processed = tokens_processed,
        .elapsed_ns = elapsed_ns,
        .initial_step_nll = initial_nll,
        .final_step_nll = final_nll,
        .initial_step_kl = initial_kl,
        .final_step_kl = final_kl,
        .initial_step_rec = initial_rec,
        .final_step_rec = final_rec,
        .val_eval = val_eval,
    };
}

// ---------------------------------------------------------------------------
// Fast Multi-Threaded SIMD PHOTON Token-Only NLL / PPL / L_rec Evaluation
// ---------------------------------------------------------------------------

fn evalSingleWindowSimd(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    tokens: []const u32,
    loss_cfg: LossConfig,
) Error!struct { nll_sum: f64, targets: usize, rec_loss: f64 } {
    const cfg = &weights.config;
    const seq_len = tokens.len;
    if (seq_len < 2) return error.InsufficientTokens;

    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();
    const vocab_size = cfg.vocab_size;

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
    q_counts[0] = seq_len;
    n_counts[0] = seq_len;
    for (1..num_levels + 1) |l| {
        const stride = try cfg.cumStride(l);
        q_counts[l] = seq_len / stride;
        n_counts[l] = (seq_len + stride - 1) / stride;
    }

    const enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(enc_token_inputs);
    const dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(dec_token_inputs);
    try photon.ops.embedLookup(tokens, try weights.enc_embed.asSliceConst(f32), vocab_size, cfg.d_0_enc, enc_token_inputs);
    try photon.ops.embedLookup(tokens, try weights.dec_embed.asSliceConst(f32), vocab_size, d_0_dec, dec_token_inputs);

    const enc_states = try allocator.alloc([]f32, num_levels);
    var es_init: usize = 0;
    defer {
        for (enc_states[0..es_init]) |s| allocator.free(s);
        allocator.free(enc_states);
    }
    const dec_recs = try allocator.alloc([]f32, num_levels);
    var dr_init: usize = 0;
    defer {
        for (dec_recs[0..dr_init]) |s| allocator.free(s);
        allocator.free(dec_recs);
    }

    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        enc_states[lvl] = try allocator.alloc(f32, q_counts[l] * d_model);
        es_init += 1;
        dec_recs[lvl] = try allocator.alloc(f32, n_counts[l - 1] * cfg.decoderDimAt(lvl));
        dr_init += 1;
    }

    // Bottom-up encoding
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const agg = try allocator.alloc(f32, num_full * d_model);
        defer allocator.free(agg);

        const prev_enc: []const f32 = if (lvl == 0) enc_token_inputs else enc_states[lvl - 1];
        var cc = try chunkerFwdSimd(
            allocator,
            &weights.levels[lvl].chunker,
            prev_enc,
            num_full,
            cfg.chunk_sizes[lvl],
            cfg.chunkerInputDim(lvl),
            d_model,
            cfg.norm_eps,
            agg,
        );
        cc.deinit();

        var ec = try stackForwardCachedSimd(
            allocator,
            training.StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            agg,
            num_full,
            enc_states[lvl],
        );
        ec.deinit();
    }

    const n_top = n_counts[num_levels];
    const top_shifted = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(top_shifted);
    if (weights.start_latent) |*sl| {
        @memcpy(top_shifted[0..d_model], try sl.asSliceConst(f32));
    } else {
        @memset(top_shifted[0..d_model], 0.0);
    }
    if (n_top > 1) {
        @memcpy(top_shifted[d_model .. n_top * d_model], enc_states[top_lvl][0 .. (n_top - 1) * d_model]);
    }

    // Top-down decoding
    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const cond_latents: []const f32 = if (lvl == top_lvl) top_shifted else dec_recs[lvl + 1];
        const conv_prefixes = try allocator.alloc(f32, n_curr * r_l * d_dec);
        defer allocator.free(conv_prefixes);
        teacher.linearForwardSimd(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            try weights.levels[lvl].converter.bias.asSliceConst(f32),
            n_curr,
            d_model,
            r_l * d_dec,
            conv_prefixes,
        );

        if (lvl == 0) {
            const num_tokens = seq_len - 1;
            const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
            const sw = training.autograd.SwaShape{
                .num_chunks = num_active_chunks,
                .r_1 = r_l,
                .c_1 = c_l,
                .num_tokens = num_tokens,
                .swa_window = cfg.local_swa_window,
            };
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const swa_in = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_in);
            const swa_out = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_out);

            @memcpy(swa_in[0 .. pref_rows * d_dec], conv_prefixes[0 .. pref_rows * d_dec]);
            @memcpy(swa_in[pref_rows * d_dec .. seq_rows * d_dec], dec_token_inputs[0 .. num_tokens * d_dec]);
            var dc = try stackForwardCachedSimdEx(
                allocator,
                training.StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                swa_in,
                seq_rows,
                sw,
                swa_out,
            );
            dc.deinit();

            @memcpy(dec_recs[0][0..d_dec], swa_out[(r_l - 1) * d_dec .. r_l * d_dec]);
            @memcpy(dec_recs[0][d_dec .. seq_len * d_dec], swa_out[pref_rows * d_dec .. seq_rows * d_dec]);
        } else {
            const hist_stream: []const f32 = enc_states[lvl - 1];
            const max_local_len = r_l + c_l - 1;
            const local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_in);
            const local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_out);

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;
                @memcpy(local_in[0 .. r_l * d_dec], conv_prefixes[g0 * r_l * d_dec ..][0 .. r_l * d_dec]);
                if (m > 1) {
                    @memcpy(local_in[r_l * d_dec .. local_len * d_dec], hist_stream[base * d_dec .. (base + m - 1) * d_dec]);
                }
                var dc = try stackForwardCachedSimd(
                    allocator,
                    training.StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    local_in[0 .. local_len * d_dec],
                    local_len,
                    local_out[0 .. local_len * d_dec],
                );
                dc.deinit();

                const start_off = (r_l - 1) * d_dec;
                @memcpy(dec_recs[lvl][base * d_dec .. (base + m) * d_dec], local_out[start_off .. start_off + m * d_dec]);
            }
        }
    }

    const logits = try allocator.alloc(f32, (seq_len - 1) * vocab_size);
    defer allocator.free(logits);
    teacher.linearForwardSimd(
        dec_recs[0][d_0_dec .. seq_len * d_0_dec],
        try weights.lm_head.asSliceConst(f32),
        null,
        seq_len - 1,
        d_0_dec,
        vocab_size,
        logits,
    );

    var nll_sum: f64 = 0.0;
    for (1..seq_len) |p| {
        const target = tokens[p];
        const row = logits[(p - 1) * vocab_size ..][0..vocab_size];
        var max_v: f32 = -std.math.inf(f32);
        for (row) |val| {
            if (val > max_v) max_v = val;
        }
        var sum_exp: f64 = 0.0;
        for (row) |val| sum_exp += @exp(@as(f64, @floatCast(val - max_v)));
        nll_sum += @as(f64, @floatCast(max_v)) + @log(sum_exp) - @as(f64, @floatCast(row[target]));
    }

    var rec_loss: f64 = 0.0;
    const start_lvl: usize = if (loss_cfg.rec_loss_include_token_level) 0 else 1;
    var active: usize = 0;
    for (start_lvl..num_levels) |lvl| {
        const unit_stride = try cfg.cumStride(lvl);
        const num_valid = seq_len / unit_stride;
        if (num_valid == 0) continue;
        const d = cfg.decoderDimAt(lvl);
        const pred_all = dec_recs[lvl];
        const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs else enc_states[lvl - 1];
        var dist_sum: f64 = 0.0;
        for (0..num_valid) |k| {
            dist_sum += @as(f64, @floatCast(photon.loss.recUnitLoss(
                pred_all[k * d ..][0..d],
                tgt_all[k * d ..][0..d],
                loss_cfg,
            )));
        }
        rec_loss += dist_sum / @as(f64, @floatFromInt(num_valid));
        active += 1;
    }
    if (active > 0) rec_loss /= @as(f64, @floatFromInt(active));

    return .{ .nll_sum = nll_sum, .targets = seq_len - 1, .rec_loss = rec_loss };
}

/// Multi-threaded SIMD token-only NLL, `PPL = exp(token_nll)`, and `L_rec` evaluation across `windows`.
pub fn evalPhotonFast(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    windows: []const []const u32,
    loss_cfg: LossConfig,
    num_threads: usize,
) Error!training.EvalMetrics {
    if (windows.len == 0) {
        return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
    }

    const n_threads: usize = @max(1, @min(num_threads, @min(16, windows.len)));
    const Worker = struct {
        allocator: std.mem.Allocator,
        weights: *const PhotonWeights,
        windows: []const []const u32,
        w_start: usize,
        w_end: usize,
        loss_cfg: LossConfig,
        nll_sum: *f64,
        rec_sum: *f64,
        targets: *usize,
        err_out: *?Error,

        fn run(ctx: @This()) void {
            var lnll: f64 = 0.0;
            var lrec: f64 = 0.0;
            var ltok: usize = 0;
            for (ctx.w_start..ctx.w_end) |wi| {
                const res = evalSingleWindowSimd(ctx.allocator, ctx.weights, ctx.windows[wi], ctx.loss_cfg) catch |e| {
                    ctx.err_out.* = e;
                    return;
                };
                lnll += res.nll_sum;
                lrec += res.rec_loss;
                ltok += res.targets;
            }
            ctx.nll_sum.* = lnll;
            ctx.rec_sum.* = lrec;
            ctx.targets.* = ltok;
        }
    };

    var w_nll: [16]f64 = @splat(0.0);
    var w_rec: [16]f64 = @splat(0.0);
    var w_tok: [16]usize = @splat(0);
    var w_err: [16]?Error = @splat(null);
    var handles: [16]?std.Thread = @splat(null);
    const chunk = (windows.len + n_threads - 1) / n_threads;

    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= windows.len) break;
        const end = @min(start + chunk, windows.len);
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{Worker{
            .allocator = allocator,
            .weights = weights,
            .windows = windows,
            .w_start = start,
            .w_end = end,
            .loss_cfg = loss_cfg,
            .nll_sum = &w_nll[t],
            .rec_sum = &w_rec[t],
            .targets = &w_tok[t],
            .err_out = &w_err[t],
        }}) catch null;
        if (handles[t] == null) {
            Worker.run(.{
                .allocator = allocator,
                .weights = weights,
                .windows = windows,
                .w_start = start,
                .w_end = end,
                .loss_cfg = loss_cfg,
                .nll_sum = &w_nll[t],
                .rec_sum = &w_rec[t],
                .targets = &w_tok[t],
                .err_out = &w_err[t],
            });
        }
    }

    Worker.run(.{
        .allocator = allocator,
        .weights = weights,
        .windows = windows,
        .w_start = 0,
        .w_end = @min(chunk, windows.len),
        .loss_cfg = loss_cfg,
        .nll_sum = &w_nll[0],
        .rec_sum = &w_rec[0],
        .targets = &w_tok[0],
        .err_out = &w_err[0],
    });

    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }
    for (0..n_threads) |t| {
        if (w_err[t]) |e| return e;
    }

    var total_nll: f64 = 0.0;
    var total_rec: f64 = 0.0;
    var total_targets: usize = 0;
    for (0..n_threads) |t| {
        total_nll += w_nll[t];
        total_rec += w_rec[t];
        total_targets += w_tok[t];
    }

    if (total_targets == 0) {
        return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
    }
    const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
    return .{
        .token_nll = mean_nll,
        .perplexity = @exp(mean_nll),
        .rec_loss = total_rec / @as(f64, @floatFromInt(windows.len)),
        .total_targets = total_targets,
    };
}

/// Runs greedy PHOTON generation on a BPE-tokenized UTF-8 prompt and returns the decoded completion string.
pub fn generatePhotonBpeText(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    tok: *const model.BpeTokenizer,
    mode: generation.GenerationMode,
    prompt_text: []const u8,
    max_new_tokens: usize,
) Error![]u8 {
    const prompt_ids = try tok.encode(allocator, prompt_text);
    defer allocator.free(prompt_ids);

    var sess = try generation.GenerationSession.init(allocator, weights, .{
        .mode = mode,
        .max_context_tokens = prompt_ids.len + max_new_tokens + 16,
        .sampling = .{ .mode = .greedy },
        .eos_token_id = tok.eosId(),
    });
    defer sess.deinit();

    try generation.runPrefill(&sess, prompt_ids);
    var res = try generation.generate(allocator, &sess, .{ .max_new_tokens = max_new_tokens });
    defer res.deinit();

    return tok.decode(allocator, res.tokens);
}

/// Measures HierGen vs RecGen rollout drift on BPE-encoded prompts under greedy decoding.
pub fn evalBpeRolloutDrift(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    tok: *const model.BpeTokenizer,
    prompt_text: []const u8,
    ref_mode: generation.GenerationMode,
    cmp_mode: generation.GenerationMode,
    gen_steps: usize,
) Error!generation.DriftMetrics {
    const prompt_ids = try tok.encode(allocator, prompt_text);
    defer allocator.free(prompt_ids);

    return generation.measureRolloutDrift(
        allocator,
        weights,
        prompt_ids,
        ref_mode,
        cmp_mode,
        gen_steps,
        .{ .mode = .greedy },
    );
}
