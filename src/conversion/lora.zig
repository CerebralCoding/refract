const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const reference = @import("../reference/mod.zig");
const teacher = @import("teacher.zig");
const wsp = @import("wsp.zig");
const metal_distill = @import("metal_distill.zig");

const Io = std.Io;
const HostTensor = core.HostTensor;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TeacherConfig = teacher.TeacherConfig;
const TeacherWeights = teacher.TeacherWeights;
const DeterministicRng = reference.DeterministicRng;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const ComputeEncoder = metal.ComputeEncoder;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const TrainPrecision = metal_distill.TrainPrecision;

pub const LoraError = error{
    InvalidCacheMagic,
    UnsupportedCacheVersion,
    CacheShapeMismatch,
    CacheTruncated,
    InvalidLoRARank,
};

pub const Error = LoraError ||
    wsp.Error ||
    core.MetalError ||
    std.Io.File.WriteStreamingError ||
    std.Io.File.ReadPositionalError ||
    std.Io.File.OpenError ||
    std.Io.Dir.OpenError ||
    std.Io.Dir.CreateDirPathError;

// ---------------------------------------------------------------------------
// 1. Compact Binary Offline Teacher Top-K Cache (`RFTK` v1)
// ---------------------------------------------------------------------------

pub const RFTK_MAGIC: [4]u8 = .{ 'R', 'F', 'T', 'K' };
pub const RFTK_VERSION: u32 = 1;
pub const RFTK_HEADER_BYTES: usize = 32;

pub const OfflineTopKHeader = struct {
    vocab_size: u32,
    num_windows: u32,
    seq_len: u32,
    top_k: u32,
    temperature: f32,

    pub fn targetsPerWindow(self: OfflineTopKHeader) usize {
        return if (self.seq_len > 1) @as(usize, self.seq_len) - 1 else 0;
    }

    pub fn rowBytes(self: OfflineTopKHeader) usize {
        return @as(usize, self.top_k) * (@sizeOf(u32) + @sizeOf(u16));
    }

    pub fn windowBytes(self: OfflineTopKHeader) usize {
        return self.targetsPerWindow() * self.rowBytes();
    }

    pub fn encode(self: OfflineTopKHeader) [RFTK_HEADER_BYTES]u8 {
        var buf: [RFTK_HEADER_BYTES]u8 = @splat(0);
        @memcpy(buf[0..4], &RFTK_MAGIC);
        std.mem.writeInt(u32, buf[4..8], RFTK_VERSION, .little);
        std.mem.writeInt(u32, buf[8..12], self.vocab_size, .little);
        std.mem.writeInt(u32, buf[12..16], self.num_windows, .little);
        std.mem.writeInt(u32, buf[16..20], self.seq_len, .little);
        std.mem.writeInt(u32, buf[20..24], self.top_k, .little);
        std.mem.writeInt(u32, buf[24..28], @bitCast(self.temperature), .little);
        std.mem.writeInt(u32, buf[28..32], 0, .little);
        return buf;
    }

    pub fn decode(buf: *const [RFTK_HEADER_BYTES]u8) LoraError!OfflineTopKHeader {
        if (!std.mem.eql(u8, buf[0..4], &RFTK_MAGIC)) return error.InvalidCacheMagic;
        const ver = std.mem.readInt(u32, buf[4..8], .little);
        if (ver != RFTK_VERSION) return error.UnsupportedCacheVersion;
        const vocab_size = std.mem.readInt(u32, buf[8..12], .little);
        const num_windows = std.mem.readInt(u32, buf[12..16], .little);
        const seq_len = std.mem.readInt(u32, buf[16..20], .little);
        const top_k = std.mem.readInt(u32, buf[20..24], .little);
        const temp: f32 = @bitCast(std.mem.readInt(u32, buf[24..28], .little));
        if (vocab_size == 0 or num_windows == 0 or seq_len < 2 or top_k == 0 or top_k > 64 or !std.math.isFinite(temp) or temp <= 0.0) {
            return error.CacheShapeMismatch;
        }
        return .{
            .vocab_size = vocab_size,
            .num_windows = num_windows,
            .seq_len = seq_len,
            .top_k = top_k,
            .temperature = temp,
        };
    }
};

fn writeAllToFile(file: Io.File, io: Io, offset: *u64, bytes: []const u8) std.Io.File.WritePositionalError!void {
    const chunk_max: usize = 64 * 1024 * 1024;
    var done: usize = 0;
    while (done < bytes.len) {
        const take: usize = @min(chunk_max, bytes.len - done);
        try file.writePositionalAll(io, bytes[done .. done + take], offset.*);
        offset.* += take;
        done += take;
    }
}

fn packTopKRowsToBytes(
    ids: []const u32,
    probs: []const f32,
    num_rows: usize,
    top_k: usize,
    out_bytes: []u8,
) void {
    const row_bytes = top_k * (@sizeOf(u32) + @sizeOf(u16));
    std.debug.assert(ids.len == num_rows * top_k);
    std.debug.assert(probs.len == num_rows * top_k);
    std.debug.assert(out_bytes.len == num_rows * row_bytes);

    for (0..num_rows) |r| {
        const dst = out_bytes[r * row_bytes ..][0..row_bytes];
        const id_row = ids[r * top_k ..][0..top_k];
        const pr_row = probs[r * top_k ..][0..top_k];
        for (0..top_k) |k| {
            std.mem.writeInt(u32, dst[k * 4 ..][0..4], id_row[k], .little);
        }
        const prob_off = top_k * 4;
        for (0..top_k) |k| {
            const p_f16: f16 = @floatCast(@max(pr_row[k], 0.0));
            std.mem.writeInt(u16, dst[prob_off + k * 2 ..][0..2], @bitCast(p_f16), .little);
        }
    }
}

/// Random-access reader for `RFTK` v1 offline teacher top-K caches.
/// Keeps zero cache payload in RAM; streams only the active minibatch windows via positional reads!
pub const OfflineTopKCacheReader = struct {
    io: Io,
    file: Io.File,
    header: OfflineTopKHeader,
    raw_win_scratch: []u8,
    allocator: std.mem.Allocator,

    pub fn open(
        allocator: std.mem.Allocator,
        io: Io,
        path: []const u8,
        expected_vocab: usize,
        expected_seq_len: usize,
        expected_top_k: usize,
    ) (LoraError || std.mem.Allocator.Error || std.Io.File.OpenError || std.Io.File.ReadPositionalError)!OfflineTopKCacheReader {
        const file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        errdefer file.close(io);

        var hdr_bytes: [RFTK_HEADER_BYTES]u8 = undefined;
        const n = try file.readPositionalAll(io, &hdr_bytes, 0);
        if (n != RFTK_HEADER_BYTES) return error.CacheTruncated;

        const hdr = try OfflineTopKHeader.decode(&hdr_bytes);
        if (hdr.vocab_size != expected_vocab or hdr.seq_len != expected_seq_len or hdr.top_k != expected_top_k) {
            return error.CacheShapeMismatch;
        }

        const raw_win_scratch = try allocator.alloc(u8, hdr.windowBytes());
        errdefer allocator.free(raw_win_scratch);

        return .{
            .io = io,
            .file = file,
            .header = hdr,
            .raw_win_scratch = raw_win_scratch,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *OfflineTopKCacheReader) void {
        self.allocator.free(self.raw_win_scratch);
        self.file.close(self.io);
    }

    /// Reads top-K `(ids, probs)` for `window_indices` into `ids_out` and `probs_out`
    /// (`len == window_indices.len * (seq_len - 1) * top_k`), converting FP16 probabilities to
    /// normalized FP32 distributions.
    pub fn readWindowBatch(
        self: *OfflineTopKCacheReader,
        window_indices: []const usize,
        ids_out: []u32,
        probs_out: []f32,
    ) (LoraError || std.Io.File.ReadPositionalError)!void {
        const t_per_win = self.header.targetsPerWindow();
        const top_k: usize = @intCast(self.header.top_k);
        const row_bytes = self.header.rowBytes();
        const win_bytes = self.header.windowBytes();
        const win_elems = t_per_win * top_k;
        std.debug.assert(ids_out.len == window_indices.len * win_elems);
        std.debug.assert(probs_out.len == window_indices.len * win_elems);

        for (window_indices, 0..) |wi_raw, bi| {
            const wi = wi_raw % @as(usize, self.header.num_windows);
            const file_off: u64 = RFTK_HEADER_BYTES + @as(u64, @intCast(wi)) * @as(u64, @intCast(win_bytes));
            const n = try self.file.readPositionalAll(self.io, self.raw_win_scratch, file_off);
            if (n != win_bytes) return error.CacheTruncated;

            const dst_ids = ids_out[bi * win_elems ..][0..win_elems];
            const dst_probs = probs_out[bi * win_elems ..][0..win_elems];
            const prob_off = top_k * 4;
            for (0..t_per_win) |r| {
                const src = self.raw_win_scratch[r * row_bytes ..][0..row_bytes];
                var p_sum: f64 = 0.0;
                for (0..top_k) |k| {
                    const tid = std.mem.readInt(u32, src[k * 4 ..][0..4], .little);
                    if (tid >= self.header.vocab_size) return error.CacheShapeMismatch;
                    dst_ids[r * top_k + k] = tid;
                    const bits = std.mem.readInt(u16, src[prob_off + k * 2 ..][0..2], .little);
                    const hf: f16 = @bitCast(bits);
                    const pf: f32 = @max(@as(f32, @floatCast(hf)), 0.0);
                    dst_probs[r * top_k + k] = pf;
                    p_sum += @floatCast(pf);
                }
                if (p_sum > 1e-12) {
                    const inv: f32 = @floatCast(1.0 / p_sum);
                    for (0..top_k) |k| dst_probs[r * top_k + k] *= inv;
                } else {
                    const uni: f32 = 1.0 / @as(f32, @floatFromInt(top_k));
                    for (0..top_k) |k| dst_probs[r * top_k + k] = uni;
                }
            }
        }
    }
};

fn extractTopKFromLogitsCpu(
    logits_row: []const f32,
    inv_tau: f32,
    top_k: usize,
    ids_out: []u32,
    probs_out: []f32,
) void {
    var top_vals: [64]f32 = @splat(-std.math.inf(f32));
    var top_ids: [64]u32 = @splat(0);
    for (logits_row, 0..) |v_raw, vi| {
        const v = v_raw * inv_tau;
        if (v <= top_vals[top_k - 1]) continue;
        var pos: usize = top_k - 1;
        while (pos > 0 and v > top_vals[pos - 1]) : (pos -= 1) {
            top_vals[pos] = top_vals[pos - 1];
            top_ids[pos] = top_ids[pos - 1];
        }
        top_vals[pos] = v;
        top_ids[pos] = @intCast(vi);
    }
    const max_v = top_vals[0];
    var sum_e: f64 = 0.0;
    for (0..top_k) |k| {
        const e = @exp(@as(f64, @floatCast(top_vals[k] - max_v)));
        probs_out[k] = @floatCast(e);
        ids_out[k] = top_ids[k];
        sum_e += e;
    }
    const inv: f32 = if (sum_e > 0.0) @floatCast(1.0 / sum_e) else 1.0 / @as(f32, @floatFromInt(top_k));
    for (0..top_k) |k| probs_out[k] *= inv;
}

/// Writes an `RFTK` v1 offline teacher top-K cache file from an in-memory `TeacherWeights` (CPU reference/tests).
pub fn writeOfflineTopKCacheFromTeacherWeights(
    allocator: std.mem.Allocator,
    io: Io,
    t_weights: *const TeacherWeights,
    windows: []const []const u32,
    top_k: usize,
    temperature: f32,
    out_path: []const u8,
) !void {
    if (windows.len == 0 or windows[0].len < 2) return error.EmptyCorpus;
    if (top_k == 0 or top_k > 64) return error.CacheShapeMismatch;

    const cfg = &t_weights.config;
    const seq_len = windows[0].len;
    const t_per_win = seq_len - 1;
    const hdr = OfflineTopKHeader{
        .vocab_size = @intCast(cfg.vocab_size),
        .num_windows = @intCast(windows.len),
        .seq_len = @intCast(seq_len),
        .top_k = @intCast(top_k),
        .temperature = temperature,
    };

    if (std.fs.path.dirname(out_path)) |parent| {
        if (parent.len > 0) try Io.Dir.cwd().createDirPath(io, parent);
    }
    var file = try Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
    defer file.close(io);

    var file_off: u64 = 0;
    const hdr_bytes = hdr.encode();
    try writeAllToFile(file, io, &file_off, &hdr_bytes);

    const logits = try allocator.alloc(f32, seq_len * cfg.vocab_size);
    defer allocator.free(logits);
    const ids_win = try allocator.alloc(u32, t_per_win * top_k);
    defer allocator.free(ids_win);
    const probs_win = try allocator.alloc(f32, t_per_win * top_k);
    defer allocator.free(probs_win);
    const packed_win = try allocator.alloc(u8, hdr.windowBytes());
    defer allocator.free(packed_win);

    const inv_tau: f32 = 1.0 / temperature;
    for (windows) |win| {
        try teacher.forwardLogits(allocator, t_weights, win, logits, 4);
        for (0..t_per_win) |p| {
            extractTopKFromLogitsCpu(
                logits[p * cfg.vocab_size ..][0..cfg.vocab_size],
                inv_tau,
                top_k,
                ids_win[p * top_k ..][0..top_k],
                probs_win[p * top_k ..][0..top_k],
            );
        }
        packTopKRowsToBytes(ids_win, probs_win, t_per_win, top_k, packed_win);
        try writeAllToFile(file, io, &file_off, packed_win);
    }
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff +% lsb);
    return @truncate(rounded >> 16);
}

/// Generates an `RFTK` v1 offline teacher top-K cache on Metal GPU by streaming the teacher
/// **1 layer resident at a time** from `hf_dir` (`< 4 GiB` peak GPU UMA even on 8B–32B!),
/// freeing the teacher completely before Stage B begins!
pub fn generateOfflineTopKCacheStreaming(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    hf_dir: []const u8,
    windows: []const []const u32,
    top_k: usize,
    temperature: f32,
    precision: TrainPrecision,
    out_path: []const u8,
    log_writer: ?*Io.Writer,
) !void {
    if (windows.len == 0 or windows[0].len < 2) return error.EmptyCorpus;
    if (top_k == 0 or top_k > 64) return error.CacheShapeMismatch;
    const t0 = nowNs();

    const cfg_bytes = blk: {
        var dir = try Io.Dir.cwd().openDir(io, hf_dir, .{});
        defer dir.close(io);
        break :blk try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
    };
    defer allocator.free(cfg_bytes);
    var t_cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

    var stream = try wsp.StreamingSafetensors.openDirPath(allocator, io, hf_dir);
    defer stream.deinit();
    t_cfg.resolveOptionalAttentionFromStore(&stream);

    const d = t_cfg.d_model;
    const v = t_cfg.vocab_size;
    const seq_len = windows[0].len;
    const t_per_win = seq_len - 1;
    const hdr = OfflineTopKHeader{
        .vocab_size = @intCast(v),
        .num_windows = @intCast(windows.len),
        .seq_len = @intCast(seq_len),
        .top_k = @intCast(top_k),
        .temperature = temperature,
    };

    if (std.fs.path.dirname(out_path)) |parent| {
        if (parent.len > 0) try Io.Dir.cwd().createDirPath(io, parent);
    }
    var out_file = try Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
    defer out_file.close(io);

    var file_off: u64 = 0;
    const hdr_bytes = hdr.encode();
    try writeAllToFile(out_file, io, &file_off, &hdr_bytes);

    // Load only embeddings, final_norm, and lm_head into host/GPU once.
    var embed_tokens = try HostTensor.allocZeroed(allocator, .f32, &.{ v, d });
    defer embed_tokens.deinit();
    try stream.readCheckedHostTensor("model.embed_tokens.weight", &embed_tokens);
    const emb_slice = try embed_tokens.asSliceConst(f32);

    var final_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
    defer final_norm.deinit();
    try stream.readCheckedHostTensor("model.norm.weight", &final_norm);

    var lm_head_opt: ?HostTensor = null;
    defer if (lm_head_opt) |*lh| lh.deinit();
    const lm_head_slice: []const f32 = if (stream.findTensor("lm_head.weight") != null) blk: {
        var lh = try HostTensor.allocZeroed(allocator, .f32, &.{ v, d });
        try stream.readCheckedHostTensor("lm_head.weight", &lh);
        lm_head_opt = lh;
        break :blk try lm_head_opt.?.asSliceConst(f32);
    } else emb_slice;

    // Upload `final_norm` + `lm_head` (BF16 when bf16_nax) onto GPU for fast chunked top-K extraction
    const use_bf16 = (precision == .bf16_nax and train_kernels.hasBf16Nax());
    var fn_buf = try device.allocBuffer(@max(d * @sizeOf(f32), 256), .shared);
    defer fn_buf.deinit();
    {
        const bytes = (try fn_buf.asBytesMut())[0 .. d * @sizeOf(f32)];
        const ptr: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
        @memcpy(ptr[0..d], try final_norm.asSliceConst(f32));
    }
    var lm_buf = try device.allocBuffer(if (use_bf16) v * d * @sizeOf(u16) else v * d * @sizeOf(f32), .shared);
    defer lm_buf.deinit();
    if (use_bf16) {
        const bytes = (try lm_buf.asBytesMut())[0 .. v * d * @sizeOf(u16)];
        const ptr: [*]u16 = @ptrCast(@alignCast(bytes.ptr));
        for (lm_head_slice, ptr[0 .. v * d]) |fv, *bv| bv.* = f32ToBf16(fv);
    } else {
        const bytes = (try lm_buf.asBytesMut())[0 .. v * d * @sizeOf(f32)];
        const ptr: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
        @memcpy(ptr[0 .. v * d], lm_head_slice);
    }

    // Single reusable teacher layer host + GPU
    var single_layer = try wsp.allocSingleTeacherLayer(allocator, t_cfg);
    defer single_layer.deinit();

    var gpu_layer = try wsp.StreamingTeacherLayerGpu.init(allocator, device, train_kernels, photon_kernels, t_cfg, precision);
    defer gpu_layer.deinit();

    // Process windows in mega-chunks (`<= 256 MiB` of activations) so each layer is read from disk
    // only `ceil(windows / mega_chunk)` times while keeping total UMA tiny!
    const target_act_bytes: usize = 256 * 1024 * 1024;
    const bytes_per_win = seq_len * d * @sizeOf(f32);
    const mega_chunk: usize = @max(@as(usize, 1), @min(windows.len, target_act_bytes / @max(bytes_per_win, 1)));
    const micro_batch: usize = @min(mega_chunk, 16);
    const logit_chunk_wins: usize = @max(@as(usize, 1), @min(mega_chunk, (128 * 1024 * 1024) / @max(seq_len * v * @sizeOf(f32), 1)));

    const h_mega = try allocator.alloc(f32, mega_chunk * seq_len * d);
    defer allocator.free(h_mega);

    var h_gpu = try device.allocBuffer(logit_chunk_wins * seq_len * d * @sizeOf(f32), .shared);
    defer h_gpu.deinit();
    var h_norm_gpu = try device.allocBuffer(logit_chunk_wins * seq_len * d * @sizeOf(f32), .shared);
    defer h_norm_gpu.deinit();
    var inv_rms_gpu = try device.allocBuffer(@max(logit_chunk_wins * seq_len * @sizeOf(f32), 256), .shared);
    defer inv_rms_gpu.deinit();
    var h_bf16_gpu = try device.allocBuffer(@max(logit_chunk_wins * seq_len * d * @sizeOf(u16), 256), .shared);
    defer h_bf16_gpu.deinit();
    var logits_gpu = try device.allocBuffer(logit_chunk_wins * seq_len * v * @sizeOf(f32), .shared);
    defer logits_gpu.deinit();
    var ids_gpu = try device.allocBuffer(logit_chunk_wins * t_per_win * top_k * @sizeOf(u32), .shared);
    defer ids_gpu.deinit();
    var probs_gpu = try device.allocBuffer(logit_chunk_wins * t_per_win * top_k * @sizeOf(f32), .shared);
    defer probs_gpu.deinit();

    const packed_chunk = try allocator.alloc(u8, logit_chunk_wins * hdr.windowBytes());
    defer allocator.free(packed_chunk);

    if (log_writer) |lw| {
        try lw.print(
            "[Offline Top-K Cache] Streaming {d}L teacher over {d} windows x {d} tok (top-{d}, T={d:.2}, mega_chunk={d}) -> {s}\n",
            .{ t_cfg.n_layers, windows.len, seq_len, top_k, temperature, mega_chunk, out_path },
        );
        try lw.flush();
    }

    const inv_tau: f32 = 1.0 / temperature;
    var w_start: usize = 0;
    while (w_start < windows.len) {
        const w_end: usize = @min(w_start + mega_chunk, windows.len);
        const cur_wins = w_end - w_start;

        // Embed this mega-chunk
        for (0..cur_wins) |wi| {
            try photon.ops.embedLookup(windows[w_start + wi], emb_slice, v, d, h_mega[wi * seq_len * d ..][0 .. seq_len * d]);
        }

        // Stream all teacher layers 0..N-1 ONE AT A TIME over this mega-chunk!
        for (0..t_cfg.n_layers) |li| {
            try stream.readLayerInto(li, &single_layer);
            try gpu_layer.uploadLayer(&single_layer);
            var mb_off: usize = 0;
            while (mb_off < cur_wins) {
                const mb_end: usize = @min(mb_off + micro_batch, cur_wins);
                const mb = mb_end - mb_off;
                const h_mb = h_mega[mb_off * seq_len * d .. mb_end * seq_len * d];
                const out = try gpu_layer.forwardLayerBatch(li, h_mb, mb, seq_len);
                @memcpy(h_mb, out.h_out);
                mb_off = mb_end;
            }
        }

        // Run final_norm + lm_head + GPU Top-K extraction in logit chunks and write to disk
        var lc_off: usize = 0;
        while (lc_off < cur_wins) {
            const lc_end: usize = @min(lc_off + logit_chunk_wins, cur_wins);
            const lc = lc_end - lc_off;
            const rows = lc * seq_len;

            {
                const bytes = (try h_gpu.asBytesMut())[0 .. rows * d * @sizeOf(f32)];
                const ptr: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
                @memcpy(ptr[0 .. rows * d], h_mega[lc_off * seq_len * d .. lc_end * seq_len * d]);
            }

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try train_kernels.encodeRmsNormFwdTrain(&enc, BufferSlice.whole(&h_gpu), BufferSlice.whole(&fn_buf), BufferSlice.whole(&h_norm_gpu), BufferSlice.whole(&inv_rms_gpu), rows, d, t_cfg.norm_eps);
            enc.memoryBarrier();
            if (use_bf16) {
                try train_kernels.encodeCastF32ToBf16(&enc, BufferSlice.whole(&h_norm_gpu), BufferSlice.whole(&h_bf16_gpu), rows * d);
                enc.memoryBarrier();
                try train_kernels.encodeMatmulBf16Nax(&enc, BufferSlice.whole(&h_bf16_gpu), BufferSlice.whole(&lm_buf), null, BufferSlice.whole(&logits_gpu), rows, v, d);
            } else {
                try train_kernels.encodeMatmul(&enc, BufferSlice.whole(&h_norm_gpu), BufferSlice.whole(&lm_buf), null, BufferSlice.whole(&logits_gpu), rows, v, d);
            }
            enc.memoryBarrier();
            try train_kernels.encodeTopKExtract(&enc, BufferSlice.whole(&logits_gpu), BufferSlice.whole(&ids_gpu), BufferSlice.whole(&probs_gpu), lc, seq_len, v, top_k, true, true, inv_tau);
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, null, "offline_topk_head");

            const out_rows = lc * t_per_win;
            const id_bytes = (try ids_gpu.asBytesConst())[0 .. out_rows * top_k * @sizeOf(u32)];
            const id_ptr: [*]const u32 = @ptrCast(@alignCast(id_bytes.ptr));
            const pr_bytes = (try probs_gpu.asBytesConst())[0 .. out_rows * top_k * @sizeOf(f32)];
            const pr_ptr: [*]const f32 = @ptrCast(@alignCast(pr_bytes.ptr));

            const chunk_out_bytes = lc * hdr.windowBytes();
            packTopKRowsToBytes(id_ptr[0 .. out_rows * top_k], pr_ptr[0 .. out_rows * top_k], out_rows, top_k, packed_chunk[0..chunk_out_bytes]);
            try writeAllToFile(out_file, io, &file_off, packed_chunk[0..chunk_out_bytes]);

            lc_off = lc_end;
        }
        w_start = w_end;
    }

    if (log_writer) |lw| {
        const wall_s = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
        try lw.print(
            "[Offline Top-K Cache] Wrote {d} bytes ({d:.1} MiB) in {d:.2}s | peak_gpu={d:.2} GiB (teacher now FREED!)\n",
            .{ file_off, @as(f64, @floatFromInt(file_off)) / (1024.0 * 1024.0), wall_s, @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0 * 1024.0) },
        );
        try lw.flush();
    }
}

// ---------------------------------------------------------------------------
// 2. Frozen-Backbone Rank-R LoRA (FP32 Adapters + Exact Weight Folding)
// ---------------------------------------------------------------------------

pub const LoRAConfig = struct {
    rank: usize = 0,
    alpha: f32 = 16.0,
    lr_scale: f32 = 1.0,
    seed: u64 = 1337,

    pub fn isEnabled(self: LoRAConfig) bool {
        return self.rank > 0;
    }

    pub fn scale(self: LoRAConfig) f32 {
        if (self.rank == 0) return 0.0;
        return self.alpha / @as(f32, @floatFromInt(self.rank));
    }
};

pub const SharedF32View = struct {
    slice: BufferSlice,
    data: []f32,
};

pub const LoRAProjViews = struct {
    in_dim: usize,
    out_dim: usize,
    a: SharedF32View, // [r, in_dim]
    b: SharedF32View, // [out_dim, r]
    da: SharedF32View, // [r, in_dim]
    db: SharedF32View, // [out_dim, r]
    ma: SharedF32View, // [r, in_dim]
    va: SharedF32View, // [r, in_dim]
    mb: SharedF32View, // [out_dim, r]
    vb: SharedF32View, // [out_dim, r]
};

pub const LoRALayerViews = struct {
    w_q: LoRAProjViews,
    w_k: LoRAProjViews,
    w_v: LoRAProjViews,
    w_o: LoRAProjViews,
    w_gate: LoRAProjViews,
    w_up: LoRAProjViews,
    w_down: LoRAProjViews,
};

pub const LoRAStackViews = struct {
    layers: []LoRALayerViews,
};

pub const LoRALevelViews = struct {
    encoder: LoRAStackViews,
    decoder: LoRAStackViews,
};

const LoraArena = struct {
    allocator: std.mem.Allocator,
    buf: ?*Buffer = null,
    cap_bytes: usize = 0,
    cursor: usize = 0,

    fn initEmpty(allocator: std.mem.Allocator) LoraArena {
        return .{ .allocator = allocator };
    }

    fn align256(x: usize) usize {
        return (x + 255) & ~@as(usize, 255);
    }

    fn sizeFloats(cursor: *usize, count: usize) void {
        cursor.* = align256(cursor.* + @max(count, 1) * @sizeOf(f32));
    }

    fn initCapacity(allocator: std.mem.Allocator, device: *Device, bytes: usize) (core.MetalError || std.mem.Allocator.Error)!LoraArena {
        const cap = @max(align256(bytes), 4096);
        const b = try allocator.create(Buffer);
        errdefer allocator.destroy(b);
        b.* = try device.allocBuffer(cap, .shared);
        @memset((try b.asBytesMut())[0..cap], 0);
        return .{ .allocator = allocator, .buf = b, .cap_bytes = cap, .cursor = 0 };
    }

    fn ensureCapacity(self: *LoraArena, device: *Device, bytes: usize) (core.MetalError || std.mem.Allocator.Error)!void {
        const need = @max(align256(bytes), 4096);
        if (self.buf != null and self.cap_bytes >= need) return;
        if (self.buf) |old| {
            old.deinit();
            self.allocator.destroy(old);
            self.buf = null;
        }
        const b = try self.allocator.create(Buffer);
        errdefer self.allocator.destroy(b);
        b.* = try device.allocBuffer(need, .shared);
        self.buf = b;
        self.cap_bytes = need;
        self.cursor = 0;
    }

    fn allocFloats(self: *LoraArena, count: usize) SharedF32View {
        const n = @max(count, 1);
        const off = self.cursor;
        self.cursor = align256(off + n * @sizeOf(f32));
        const b = self.buf.?;
        const bytes = (b.asBytesMut() catch unreachable)[off .. off + count * @sizeOf(f32)];
        const ptr: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
        return .{
            .slice = BufferSlice.at(b, off),
            .data = ptr[0..count],
        };
    }

    fn deinit(self: *LoraArena) void {
        if (self.buf) |b| {
            b.deinit();
            self.allocator.destroy(b);
            self.buf = null;
        }
        self.cap_bytes = 0;
        self.cursor = 0;
    }
};

/// Manages FP32 rank-`R` LoRA adapters `(A [r, in], B [out, r])` attached to all frozen
/// backbone 2D projections (`w_q, w_k, w_v, w_o, w_gate, w_up, w_down`), their FP32 gradients,
/// AdamW moments, GPU forward/backward hooks, and exact weight-folding into `PhotonWeights`!
pub const MetalLoRAState = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    cfg: PhotonConfig,
    lora_cfg: LoRAConfig,
    scale: f32,
    total_params: u64,

    w_arena: LoraArena,
    g_arena: LoraArena,
    m_arena: LoraArena,
    v_arena: LoraArena,
    scratch_arena: LoraArena,
    scratch_rows_cap: usize,

    h_tmp: SharedF32View = undefined,
    h_scaled: SharedF32View = undefined,
    delta_out: SharedF32View = undefined,

    levels: []LoRALevelViews,

    fn calcStackProjBytes(cfg: *const PhotonConfig, rank: usize, n_layers: usize) usize {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        var cursor: usize = 0;
        for (0..n_layers) |_| {
            inline for (.{
                .{ d, q_dim },
                .{ d, kv_dim },
                .{ d, kv_dim },
                .{ q_dim, d },
                .{ d, cfg.d_ff },
                .{ d, cfg.d_ff },
                .{ cfg.d_ff, d },
            }) |dims| {
                LoraArena.sizeFloats(&cursor, rank * dims[0]); // A
                LoraArena.sizeFloats(&cursor, dims[1] * rank); // B
            }
        }
        return cursor;
    }

    fn allocProj(
        w_ar: *LoraArena,
        g_ar: *LoraArena,
        m_ar: *LoraArena,
        v_ar: *LoraArena,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        rng: *DeterministicRng,
    ) LoRAProjViews {
        const a_cnt = rank * in_dim;
        const b_cnt = out_dim * rank;
        const p = LoRAProjViews{
            .in_dim = in_dim,
            .out_dim = out_dim,
            .a = w_ar.allocFloats(a_cnt),
            .b = w_ar.allocFloats(b_cnt),
            .da = g_ar.allocFloats(a_cnt),
            .db = g_ar.allocFloats(b_cnt),
            .ma = m_ar.allocFloats(a_cnt),
            .va = v_ar.allocFloats(a_cnt),
            .mb = m_ar.allocFloats(b_cnt),
            .vb = v_ar.allocFloats(b_cnt),
        };
        const std_a: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(in_dim)));
        for (p.a.data) |*val| val.* = rng.nextNormal(std_a);
        @memset(p.b.data, 0.0); // Exact zero-shock at step 0!
        return p;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: PhotonConfig,
        lora_cfg: LoRAConfig,
    ) (LoraError || core.MetalError || std.mem.Allocator.Error)!MetalLoRAState {
        if (lora_cfg.rank == 0) return error.InvalidLoRARank;
        const rank = lora_cfg.rank;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        var total_bytes: usize = 0;
        var total_params: u64 = 0;
        const params_per_layer: u64 = @intCast(
            rank * (d + q_dim) +
                2 * rank * (d + kv_dim) +
                rank * (q_dim + d) +
                2 * rank * (d + cfg.d_ff) +
                rank * (cfg.d_ff + d),
        );
        for (0..cfg.num_levels) |lvl| {
            const ne = cfg.encLayersAt(lvl);
            const nd = cfg.decLayersAt(lvl);
            total_bytes += calcStackProjBytes(&cfg, rank, ne);
            total_bytes += calcStackProjBytes(&cfg, rank, nd);
            total_params += (@as(u64, ne) + @as(u64, nd)) * params_per_layer;
        }

        var w_arena = try LoraArena.initCapacity(allocator, device, total_bytes + 4096);
        errdefer w_arena.deinit();
        var g_arena = try LoraArena.initCapacity(allocator, device, total_bytes + 4096);
        errdefer g_arena.deinit();
        var m_arena = try LoraArena.initCapacity(allocator, device, total_bytes + 4096);
        errdefer m_arena.deinit();
        var v_arena = try LoraArena.initCapacity(allocator, device, total_bytes + 4096);
        errdefer v_arena.deinit();

        const levels = try allocator.alloc(LoRALevelViews, cfg.num_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                allocator.free(lv.encoder.layers);
                allocator.free(lv.decoder.layers);
            }
            allocator.free(levels);
        }

        var rng = DeterministicRng.init(lora_cfg.seed);
        for (0..cfg.num_levels) |lvl| {
            const ne = cfg.encLayersAt(lvl);
            const nd = cfg.decLayersAt(lvl);
            const enc_l = try allocator.alloc(LoRALayerViews, ne);
            errdefer allocator.free(enc_l);
            for (enc_l) |*l| {
                l.* = .{
                    .w_q = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, q_dim, rank, &rng),
                    .w_k = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, kv_dim, rank, &rng),
                    .w_v = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, kv_dim, rank, &rng),
                    .w_o = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, q_dim, d, rank, &rng),
                    .w_gate = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, cfg.d_ff, rank, &rng),
                    .w_up = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, cfg.d_ff, rank, &rng),
                    .w_down = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, cfg.d_ff, d, rank, &rng),
                };
            }
            const dec_l = try allocator.alloc(LoRALayerViews, nd);
            errdefer allocator.free(dec_l);
            for (dec_l) |*l| {
                l.* = .{
                    .w_q = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, q_dim, rank, &rng),
                    .w_k = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, kv_dim, rank, &rng),
                    .w_v = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, kv_dim, rank, &rng),
                    .w_o = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, q_dim, d, rank, &rng),
                    .w_gate = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, cfg.d_ff, rank, &rng),
                    .w_up = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, d, cfg.d_ff, rank, &rng),
                    .w_down = allocProj(&w_arena, &g_arena, &m_arena, &v_arena, cfg.d_ff, d, rank, &rng),
                };
            }
            levels[lvl] = .{
                .encoder = .{ .layers = enc_l },
                .decoder = .{ .layers = dec_l },
            };
            init_lvls += 1;
        }

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .lora_cfg = lora_cfg,
            .scale = lora_cfg.scale(),
            .total_params = total_params,
            .w_arena = w_arena,
            .g_arena = g_arena,
            .m_arena = m_arena,
            .v_arena = v_arena,
            .scratch_arena = LoraArena.initEmpty(allocator),
            .scratch_rows_cap = 0,
            .levels = levels,
        };
    }

    pub fn deinit(self: *MetalLoRAState) void {
        for (self.levels) |*lv| {
            self.allocator.free(lv.encoder.layers);
            self.allocator.free(lv.decoder.layers);
        }
        self.allocator.free(self.levels);
        self.scratch_arena.deinit();
        self.v_arena.deinit();
        self.m_arena.deinit();
        self.g_arena.deinit();
        self.w_arena.deinit();
    }

    pub fn totalGpuBytes(self: *const MetalLoRAState) u64 {
        return @intCast(
            self.w_arena.cap_bytes + self.g_arena.cap_bytes +
                self.m_arena.cap_bytes + self.v_arena.cap_bytes + self.scratch_arena.cap_bytes,
        );
    }

    pub const StateBytesConst = struct {
        w: []const u8 = &.{},
        m: []const u8 = &.{},
        v: []const u8 = &.{},
    };

    pub const StateBytesMut = struct {
        w: []u8 = &.{},
        m: []u8 = &.{},
        v: []u8 = &.{},
    };

    pub fn stateByteSlices(self: *const MetalLoRAState) StateBytesConst {
        const wb: []const u8 = if (self.w_arena.buf) |b| (b.asBytesConst() catch unreachable)[0..self.w_arena.cursor] else &.{};
        const mb: []const u8 = if (self.m_arena.buf) |b| (b.asBytesConst() catch unreachable)[0..self.m_arena.cursor] else &.{};
        const vb: []const u8 = if (self.v_arena.buf) |b| (b.asBytesConst() catch unreachable)[0..self.v_arena.cursor] else &.{};
        return .{ .w = wb, .m = mb, .v = vb };
    }

    pub fn stateByteSlicesMut(self: *MetalLoRAState) StateBytesMut {
        const wb: []u8 = if (self.w_arena.buf) |b| (b.asBytesMut() catch unreachable)[0..self.w_arena.cursor] else &.{};
        const mb: []u8 = if (self.m_arena.buf) |b| (b.asBytesMut() catch unreachable)[0..self.m_arena.cursor] else &.{};
        const vb: []u8 = if (self.v_arena.buf) |b| (b.asBytesMut() catch unreachable)[0..self.v_arena.cursor] else &.{};
        return .{ .w = wb, .m = mb, .v = vb };
    }

    pub fn ensureScratch(self: *MetalLoRAState, max_rows: usize) (core.MetalError || std.mem.Allocator.Error)!void {
        if (max_rows <= self.scratch_rows_cap and self.scratch_arena.buf != null) return;
        const r = self.lora_cfg.rank;
        const q_dim = self.cfg.n_heads * self.cfg.head_dim;
        const kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        const max_out = @max(self.cfg.d_model, @max(self.cfg.d_ff, @max(q_dim, kv_dim)));
        var bytes: usize = 0;
        LoraArena.sizeFloats(&bytes, max_rows * r); // h_tmp
        LoraArena.sizeFloats(&bytes, max_rows * r); // h_scaled
        LoraArena.sizeFloats(&bytes, max_rows * max_out); // delta_out
        try self.scratch_arena.ensureCapacity(self.device, bytes + 1024);
        self.scratch_arena.cursor = 0;
        self.h_tmp = self.scratch_arena.allocFloats(max_rows * r);
        self.h_scaled = self.scratch_arena.allocFloats(max_rows * r);
        self.delta_out = self.scratch_arena.allocFloats(max_rows * max_out);
        self.scratch_rows_cap = max_rows;
    }

    /// Forward hook: adds `scale * ((x @ A^T) @ B^T)` into `y` (`[rows, out_dim]`).
    pub fn encodeForwardAdd(
        self: *const MetalLoRAState,
        enc: *ComputeEncoder,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        proj: *const LoRAProjViews,
        x: BufferSlice,
        y: BufferSlice,
        rows: usize,
    ) core.MetalError!void {
        const r = self.lora_cfg.rank;
        try train_kernels.encodeMatmul(enc, x, proj.a.slice, null, self.h_tmp.slice, rows, r, proj.in_dim);
        enc.memoryBarrier();
        try train_kernels.encodeMatmul(enc, self.h_tmp.slice, proj.b.slice, null, self.delta_out.slice, rows, proj.out_dim, r);
        enc.memoryBarrier();
        try photon_kernels.encodeAxpy(enc, y, self.delta_out.slice, rows * proj.out_dim, self.scale);
        enc.memoryBarrier();
    }

    /// Backward hook: accumulates exact `dB += scale * dy^T @ (x @ A^T)`,
    /// `dA += scale * (dy @ B)^T @ x`, and `dx += scale * (dy @ B) @ A`.
    pub fn encodeBackward(
        self: *const MetalLoRAState,
        enc: *ComputeEncoder,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        proj: *const LoRAProjViews,
        x: BufferSlice,
        dy: BufferSlice,
        dx: BufferSlice,
        rows: usize,
    ) core.MetalError!void {
        const r = self.lora_cfg.rank;
        const mr = rows * r;

        // 1. Recompute `h = x @ A^T` (`[rows, r]`), scale into `h_scaled = scale * h`, accumulate `dB += dy^T @ h_scaled`
        try train_kernels.encodeMatmul(enc, x, proj.a.slice, null, self.h_tmp.slice, rows, r, proj.in_dim);
        try train_kernels.encodeZero(enc, self.h_scaled.slice, mr);
        enc.memoryBarrier();
        try photon_kernels.encodeAxpy(enc, self.h_scaled.slice, self.h_tmp.slice, mr, self.scale);
        enc.memoryBarrier();
        try train_kernels.encodeMatmulGradW(enc, dy, self.h_scaled.slice, proj.db.slice, rows, proj.out_dim, r, true);

        // 2. Compute `d_h = dy @ B` (`[rows, r]`), scale into `h_scaled = scale * d_h`, accumulate `dA` and `dx`
        try train_kernels.encodeMatmulGradX(enc, dy, proj.b.slice, self.h_tmp.slice, rows, proj.out_dim, r, false);
        enc.memoryBarrier();
        try train_kernels.encodeZero(enc, self.h_scaled.slice, mr);
        enc.memoryBarrier();
        try photon_kernels.encodeAxpy(enc, self.h_scaled.slice, self.h_tmp.slice, mr, self.scale);
        enc.memoryBarrier();
        try train_kernels.encodeMatmulGradW(enc, self.h_scaled.slice, x, proj.da.slice, rows, r, proj.in_dim, true);
        try train_kernels.encodeMatmulGradX(enc, self.h_scaled.slice, proj.a.slice, dx, rows, r, proj.in_dim, true);
        enc.memoryBarrier();
    }

    pub fn zeroGrads(self: *MetalLoRAState) void {
        if (self.g_arena.buf) |b| {
            @memset((b.asBytesMut() catch unreachable)[0..self.g_arena.cursor], 0);
        }
    }

    pub fn gradNormSq(self: *const MetalLoRAState) f64 {
        var sum: f64 = 0.0;
        for (self.levels) |*lv| {
            for ([_]LoRAStackViews{ lv.encoder, lv.decoder }) |st| {
                for (st.layers) |*l| {
                    inline for (.{ l.w_q, l.w_k, l.w_v, l.w_o, l.w_gate, l.w_up, l.w_down }) |p| {
                        for (p.da.data) |g| sum += @as(f64, @floatCast(g)) * @as(f64, @floatCast(g));
                        for (p.db.data) |g| sum += @as(f64, @floatCast(g)) * @as(f64, @floatCast(g));
                    }
                }
            }
        }
        return sum;
    }

    /// Runs GPU decoupled AdamW update on all LoRA `(A, B)` parameters and zeroes LoRA gradients.
    pub fn stepAdamW(
        self: *MetalLoRAState,
        train_kernels: *const TrainKernelLib,
        lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bc1: f32,
        inv_bc2: f32,
        eps: f32,
        weight_decay: f32,
        clip_scale: f32,
    ) core.MetalError!void {
        const eff_lr = lr * self.lora_cfg.lr_scale;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();
        for (self.levels) |*lv| {
            for ([_]LoRAStackViews{ lv.encoder, lv.decoder }) |st| {
                for (st.layers) |*l| {
                    inline for (.{ l.w_q, l.w_k, l.w_v, l.w_o, l.w_gate, l.w_up, l.w_down }) |p| {
                        try train_kernels.encodeAdamWStep(&enc, p.a.slice, p.da.slice, p.ma.slice, p.va.slice, p.a.data.len, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale, true);
                        try train_kernels.encodeAdamWStep(&enc, p.b.slice, p.db.slice, p.mb.slice, p.vb.slice, p.b.data.len, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale, true);
                    }
                }
            }
        }
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "lora_adamw_step");
    }

    fn foldProj(dst: *HostTensor, proj: *const LoRAProjViews, rank: usize, scale: f32) core.Error!void {
        const w = try dst.asSliceMut(f32);
        const out_dim = proj.out_dim;
        const in_dim = proj.in_dim;
        std.debug.assert(w.len == out_dim * in_dim);
        const a = proj.a.data;
        const b = proj.b.data;
        const sc: f64 = @floatCast(scale);

        for (0..out_dim) |o| {
            const w_row = w[o * in_dim ..][0..in_dim];
            const b_row = b[o * rank ..][0..rank];
            for (0..rank) |k| {
                const sb: f32 = @floatCast(sc * @as(f64, @floatCast(b_row[k])));
                if (sb == 0.0) continue;
                const a_row = a[k * in_dim ..][0..in_dim];
                const VEC = 8;
                const Vec = @Vector(VEC, f32);
                const vsb: Vec = @splat(sb);
                const vec_end = in_dim - (in_dim % VEC);
                var i: usize = 0;
                while (i < vec_end) : (i += VEC) {
                    const va: Vec = a_row[i..][0..VEC].*;
                    w_row[i..][0..VEC].* = @mulAdd(Vec, vsb, va, w_row[i..][0..VEC].*);
                }
                while (i < in_dim) : (i += 1) {
                    w_row[i] += sb * a_row[i];
                }
            }
        }
    }

    /// Folds all LoRA updates `W += (alpha / r) * (B @ A)` cleanly back into `PhotonWeights`
    /// so exported `RFRT v1` checkpoints have ZERO runtime or schema overhead!
    pub fn foldIntoPhotonWeights(self: *const MetalLoRAState, weights: *PhotonWeights) core.Error!void {
        const rank = self.lora_cfg.rank;
        for (self.levels, weights.levels) |*llv, *wlv| {
            for (llv.encoder.layers, wlv.encoder.layers) |*ll, *wl| {
                try foldProj(&wl.w_q, &ll.w_q, rank, self.scale);
                try foldProj(&wl.w_k, &ll.w_k, rank, self.scale);
                try foldProj(&wl.w_v, &ll.w_v, rank, self.scale);
                try foldProj(&wl.w_o, &ll.w_o, rank, self.scale);
                try foldProj(&wl.w_gate, &ll.w_gate, rank, self.scale);
                try foldProj(&wl.w_up, &ll.w_up, rank, self.scale);
                try foldProj(&wl.w_down, &ll.w_down, rank, self.scale);
            }
            for (llv.decoder.layers, wlv.decoder.layers) |*ll, *wl| {
                try foldProj(&wl.w_q, &ll.w_q, rank, self.scale);
                try foldProj(&wl.w_k, &ll.w_k, rank, self.scale);
                try foldProj(&wl.w_v, &ll.w_v, rank, self.scale);
                try foldProj(&wl.w_o, &ll.w_o, rank, self.scale);
                try foldProj(&wl.w_gate, &ll.w_gate, rank, self.scale);
                try foldProj(&wl.w_up, &ll.w_up, rank, self.scale);
                try foldProj(&wl.w_down, &ll.w_down, rank, self.scale);
            }
        }
    }
};
