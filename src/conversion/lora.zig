const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const reference = @import("../reference/mod.zig");
const teacher = @import("teacher.zig");
const qwen38_config = @import("../qwen38/config.zig");
const wsp = @import("wsp.zig");
const metal_distill = @import("metal_distill.zig");

const Io = std.Io;
const HostTensor = core.HostTensor;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TeacherConfig = teacher.TeacherConfig;
const TeacherWeights = teacher.TeacherWeights;
const Qwen38Config = qwen38_config.Qwen38Config;
const DeterministicRng = reference.DeterministicRng;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const ComputeEncoder = metal.ComputeEncoder;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const GdnKernelLib = metal.GdnKernelLib;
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
    /// Optional block-aggregated teacher attention grid width (`M = ceil(seq_len / meta_stride)`).
    /// When `> 0`, each window stores an additional `[M, M]` FP16 causal block-attention table
    /// right after its top-K rows for offline Lightning Indexer prose distillation.
    block_attn_metas: u32 = 0,

    pub fn targetsPerWindow(self: OfflineTopKHeader) usize {
        return if (self.seq_len > 1) @as(usize, self.seq_len) - 1 else 0;
    }

    pub fn rowBytes(self: OfflineTopKHeader) usize {
        return @as(usize, self.top_k) * (@sizeOf(u32) + @sizeOf(u16));
    }

    pub fn topKBytes(self: OfflineTopKHeader) usize {
        return self.targetsPerWindow() * self.rowBytes();
    }

    pub fn blockAttnBytes(self: OfflineTopKHeader) usize {
        const m: usize = @intCast(self.block_attn_metas);
        return m * m * @sizeOf(u16);
    }

    pub fn windowBytes(self: OfflineTopKHeader) usize {
        return self.topKBytes() + self.blockAttnBytes();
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
        std.mem.writeInt(u32, buf[28..32], self.block_attn_metas, .little);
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
        const ba_metas = std.mem.readInt(u32, buf[28..32], .little);
        if (vocab_size == 0 or num_windows == 0 or seq_len < 2 or top_k == 0 or top_k > 64 or !std.math.isFinite(temp) or temp <= 0.0 or ba_metas > seq_len) {
            return error.CacheShapeMismatch;
        }
        return .{
            .vocab_size = vocab_size,
            .num_windows = num_windows,
            .seq_len = seq_len,
            .top_k = top_k,
            .temperature = temp,
            .block_attn_metas = ba_metas,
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

fn packBlockAttnWindowToBytes(src_f32: []const f32, out_bytes: []u8) void {
    std.debug.assert(out_bytes.len == src_f32.len * @sizeOf(u16));
    for (src_f32, 0..) |v, i| {
        const vf: f16 = @floatCast(@max(v, 0.0));
        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(vf), .little);
    }
}

fn isBlockAttnSampledLayer(li: usize, n_layers: usize) bool {
    if (n_layers <= 4) return true;
    return li == (n_layers / 2) or
        li == ((5 * n_layers) / 8) or
        li == ((3 * n_layers) / 4) or
        li == (n_layers - 1);
}

fn countBlockAttnSampledLayers(n_layers: usize) usize {
    var c: usize = 0;
    for (0..n_layers) |li| {
        if (isBlockAttnSampledLayer(li, n_layers)) c += 1;
    }
    return @max(c, 1);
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
        return openChecked(allocator, io, path, expected_vocab, expected_seq_len, expected_top_k, null, null);
    }

    pub fn openChecked(
        allocator: std.mem.Allocator,
        io: Io,
        path: []const u8,
        expected_vocab: usize,
        expected_seq_len: usize,
        expected_top_k: usize,
        expected_num_windows: ?usize,
        expected_block_attn_metas: ?usize,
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
        if (expected_num_windows) |nw| {
            if (hdr.num_windows != nw) return error.CacheShapeMismatch;
        }
        if (expected_block_attn_metas) |bm| {
            if (hdr.block_attn_metas != bm) return error.CacheShapeMismatch;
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

    pub fn hasBlockAttn(self: *const OfflineTopKCacheReader) bool {
        return self.header.block_attn_metas > 0;
    }

    pub fn blockAttnMetas(self: *const OfflineTopKCacheReader) usize {
        return @intCast(self.header.block_attn_metas);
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
        return self.readWindowBatchWithBlockAttn(window_indices, ids_out, probs_out, null);
    }

    /// Reads top-K `(ids, probs)` and optional teacher `[B, M, M]` block-attention distributions
    /// for `window_indices`.
    pub fn readWindowBatchWithBlockAttn(
        self: *OfflineTopKCacheReader,
        window_indices: []const usize,
        ids_out: []u32,
        probs_out: []f32,
        block_attn_out: ?[]f32,
    ) (LoraError || std.Io.File.ReadPositionalError)!void {
        const t_per_win = self.header.targetsPerWindow();
        const top_k: usize = @intCast(self.header.top_k);
        const row_bytes = self.header.rowBytes();
        const topk_bytes = self.header.topKBytes();
        const win_bytes = self.header.windowBytes();
        const win_elems = t_per_win * top_k;
        const ba_metas: usize = @intCast(self.header.block_attn_metas);
        const ba_elems = ba_metas * ba_metas;
        std.debug.assert(ids_out.len == window_indices.len * win_elems);
        std.debug.assert(probs_out.len == window_indices.len * win_elems);
        if (block_attn_out) |ba| {
            std.debug.assert(ba_elems > 0 and ba.len == window_indices.len * ba_elems);
        }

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
            if (block_attn_out) |ba| {
                const src_ba = self.raw_win_scratch[topk_bytes .. topk_bytes + ba_elems * @sizeOf(u16)];
                const dst_ba = ba[bi * ba_elems ..][0..ba_elems];
                for (0..ba_elems) |ei| {
                    const bits = std.mem.readInt(u16, src_ba[ei * 2 ..][0..2], .little);
                    const hf: f16 = @bitCast(bits);
                    dst_ba[ei] = @max(@as(f32, @floatCast(hf)), 0.0);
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
    return generateOfflineTopKCacheStreamingWithBlockAttn(
        allocator,
        io,
        device,
        train_kernels,
        photon_kernels,
        hf_dir,
        windows,
        top_k,
        temperature,
        precision,
        0,
        out_path,
        log_writer,
    );
}

/// Generates an `RFTK` v1 offline teacher top-K cache on Metal GPU, optionally capturing
/// `[M, M]` block-aggregated causal teacher attention tables (`block_attn_stride > 0`) for
/// offline Lightning Indexer prose distillation (`ADR-0007`) with zero co-resident teacher RAM.
pub fn generateOfflineTopKCacheStreamingWithBlockAttn(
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
    block_attn_stride: usize,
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
    const capture_ba = block_attn_stride > 0 and seq_len >= block_attn_stride;
    const ba_metas: usize = if (capture_ba) (seq_len + block_attn_stride - 1) / block_attn_stride else 0;
    const ba_elems: usize = ba_metas * ba_metas;
    const ba_weight: f32 = if (capture_ba) 1.0 / @as(f32, @floatFromInt(t_cfg.n_heads * countBlockAttnSampledLayers(t_cfg.n_layers))) else 0.0;
    const hdr = OfflineTopKHeader{
        .vocab_size = @intCast(v),
        .num_windows = @intCast(windows.len),
        .seq_len = @intCast(seq_len),
        .top_k = @intCast(top_k),
        .temperature = temperature,
        .block_attn_metas = @intCast(ba_metas),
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

    // Process windows in mega-chunks (`<= 8 GiB` of activations) so each layer is read from disk
    // only `ceil(windows / mega_chunk)` times while keeping total UMA bounded!
    const target_act_bytes: usize = 8 * 1024 * 1024 * 1024;
    const bytes_per_win = seq_len * d * @sizeOf(f32) + ba_elems * @sizeOf(f32);
    const mega_chunk: usize = @max(@as(usize, 1), @min(windows.len, target_act_bytes / @max(bytes_per_win, 1)));
    const max_mb_by_ba: usize = if (capture_ba) blk_ba_mb: {
        const tri_bytes = t_cfg.n_heads * ((seq_len * (seq_len + 1)) / 2) * @sizeOf(f32);
        const cap_bytes: usize = 512 * 1024 * 1024;
        break :blk_ba_mb @max(@as(usize, 1), cap_bytes / @max(tri_bytes, 1));
    } else 16;
    const micro_batch: usize = @min(mega_chunk, @min(@as(usize, 16), max_mb_by_ba));
    const logit_chunk_wins: usize = @max(@as(usize, 1), @min(mega_chunk, (128 * 1024 * 1024) / @max(seq_len * v * @sizeOf(f32), 1)));

    const h_mega = try allocator.alloc(f32, mega_chunk * seq_len * d);
    defer allocator.free(h_mega);
    const ba_mega: []f32 = if (capture_ba) try allocator.alloc(f32, mega_chunk * ba_elems) else &.{};
    defer if (capture_ba) allocator.free(ba_mega);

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
            "[Offline Top-K Cache] Streaming {d}L teacher over {d} windows x {d} tok (top-{d}, T={d:.2}, block_attn_metas={d}, mega_chunk={d}, mb={d}) -> {s}\n",
            .{ t_cfg.n_layers, windows.len, seq_len, top_k, temperature, ba_metas, mega_chunk, micro_batch, out_path },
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
        if (capture_ba) {
            @memset(ba_mega[0 .. cur_wins * ba_elems], 0.0);
        }

        // Stream all teacher layers 0..N-1 ONE AT A TIME over this mega-chunk!
        for (0..t_cfg.n_layers) |li| {
            try stream.readLayerInto(li, &single_layer);
            try gpu_layer.uploadLayer(&single_layer);
            const ba_opts: ?wsp.StreamingTeacherLayerGpu.BlockAttnCaptureOpts = if (capture_ba and isBlockAttnSampledLayer(li, t_cfg.n_layers))
                .{ .meta_stride = block_attn_stride, .num_metas = ba_metas, .weight = ba_weight }
            else
                null;
            var mb_off: usize = 0;
            while (mb_off < cur_wins) {
                const mb_end: usize = @min(mb_off + micro_batch, cur_wins);
                const mb = mb_end - mb_off;
                const h_mb = h_mega[mb_off * seq_len * d .. mb_end * seq_len * d];
                const out = try gpu_layer.forwardLayerBatchWithBlockAttn(li, h_mb, mb, seq_len, ba_opts);
                @memcpy(h_mb, out.h_out);
                if (out.block_attn) |ba_src| {
                    const ba_dst = ba_mega[mb_off * ba_elems .. mb_end * ba_elems];
                    for (ba_dst, ba_src) |*dst_v, src_v| dst_v.* += src_v;
                }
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

            const win_bytes = hdr.windowBytes();
            const topk_bytes = hdr.topKBytes();
            const win_row_elems = t_per_win * top_k;
            for (0..lc) |wi| {
                const dst_win = packed_chunk[wi * win_bytes ..][0..win_bytes];
                packTopKRowsToBytes(
                    id_ptr[wi * win_row_elems ..][0..win_row_elems],
                    pr_ptr[wi * win_row_elems ..][0..win_row_elems],
                    t_per_win,
                    top_k,
                    dst_win[0..topk_bytes],
                );
                if (capture_ba) {
                    const ba_win = ba_mega[(lc_off + wi) * ba_elems ..][0..ba_elems];
                    packBlockAttnWindowToBytes(ba_win, dst_win[topk_bytes..win_bytes]);
                }
            }
            try writeAllToFile(out_file, io, &file_off, packed_chunk[0 .. lc * win_bytes]);

            lc_off = lc_end;
        }
        w_start = w_end;
        if (log_writer) |lw| {
            const wall_s = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
            const done_toks = w_start * seq_len;
            const tps = if (wall_s > 0.0) @as(f64, @floatFromInt(done_toks)) / wall_s else 0.0;
            try lw.print(
                "  [Offline Top-K Cache] progress: {d}/{d} win ({d} tok) in {d:.1}s ({d:.0} tok/s)\n",
                .{ w_start, windows.len, done_toks, wall_s, tps },
            );
            try lw.flush();
        }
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

fn streamReadTensorIntoBf16(
    allocator: std.mem.Allocator,
    stream: *const wsp.StreamingSafetensors,
    name: []const u8,
    dst_bf16: []u16,
) !void {
    const loc = stream.findTensor(name) orelse return error.TensorNotFound;
    if (dst_bf16.len != loc.num_elements) return error.ShapeMismatch;
    if (dst_bf16.len == 0) return;

    const file = stream.shard_files[loc.shard_idx];
    if (loc.dtype == .bf16) {
        const dst_bytes = std.mem.sliceAsBytes(dst_bf16);
        const chunk_max: usize = 64 * 1024 * 1024;
        var done: usize = 0;
        while (done < dst_bytes.len) {
            const take: usize = @min(chunk_max, dst_bytes.len - done);
            const n = try file.readPositionalAll(stream.io, dst_bytes[done .. done + take], loc.file_offset + @as(u64, @intCast(done)));
            if (n != take) return error.Unexpected;
            done += take;
        }
        return;
    }

    const chunk_elems: usize = 2 * 1024 * 1024;
    const f32_buf = try allocator.alloc(f32, @min(dst_bf16.len, chunk_elems));
    defer allocator.free(f32_buf);
    var done: usize = 0;
    while (done < dst_bf16.len) {
        const take: usize = @min(chunk_elems, dst_bf16.len - done);
        try stream.readTensorSliceAsF32(name, done, f32_buf[0..take]);
        for (f32_buf[0..take], dst_bf16[done .. done + take]) |fv, *bv| {
            bv.* = f32ToBf16(fv);
        }
        done += take;
    }
}

fn streamReadTensorIntoF32Buf(
    stream: *const wsp.StreamingSafetensors,
    name: []const u8,
    dst_buf: *Buffer,
    expected_elems: usize,
    fold_plus_one: bool,
) !void {
    const bytes = (try dst_buf.asBytesMut())[0 .. expected_elems * @sizeOf(f32)];
    const ptr: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
    const slice = ptr[0..expected_elems];
    try stream.readTensorAsF32(name, slice);
    if (fold_plus_one) {
        for (slice) |*v| v.* += 1.0;
    }
}

fn streamReadLinearIntoGpuBuf(
    allocator: std.mem.Allocator,
    stream: *const wsp.StreamingSafetensors,
    name: []const u8,
    dst_buf: *Buffer,
    expected_elems: usize,
    use_bf16: bool,
) !void {
    if (use_bf16) {
        const bytes = (try dst_buf.asBytesMut())[0 .. expected_elems * @sizeOf(u16)];
        const ptr: [*]u16 = @ptrCast(@alignCast(bytes.ptr));
        try streamReadTensorIntoBf16(allocator, stream, name, ptr[0..expected_elems]);
    } else {
        try streamReadTensorIntoF32Buf(stream, name, dst_buf, expected_elems, false);
    }
}

fn encodeLinearFwd(
    enc: *ComputeEncoder,
    train_kernels: *const TrainKernelLib,
    x_f32: BufferSlice,
    x_bf16: BufferSlice,
    w_buf: BufferSlice,
    out_f32: BufferSlice,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    use_bf16: bool,
    cast_x: bool,
) core.MetalError!void {
    if (use_bf16) {
        if (cast_x) {
            try train_kernels.encodeCastF32ToBf16(enc, x_f32, x_bf16, rows * in_dim);
            enc.memoryBarrier();
        }
        try train_kernels.encodeMatmulBf16Nax(enc, x_bf16, w_buf, null, out_f32, rows, out_dim, in_dim);
    } else {
        try train_kernels.encodeMatmul(enc, x_f32, w_buf, null, out_f32, rows, out_dim, in_dim);
    }
}

/// Generates an `RFTK` v1 offline teacher top-K cache on Metal GPU for any HF `qwen3_5` / `qwen3_5_text`
/// hybrid GDN + gated partial-RoPE checkpoint (`config.json` with optional nested `text_config` + sharded
/// BF16 safetensors) by streaming **1 layer at a time** (`< 4 GiB` peak GPU UMA even at 27B!).
pub fn generateOfflineTopKCacheQwen38Streaming(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels_opt: ?*const GdnKernelLib,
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

    var local_gdn: ?GdnKernelLib = null;
    defer if (local_gdn) |*g| g.deinit();
    const gdn_kernels: *const GdnKernelLib = if (gdn_kernels_opt) |gk| gk else blk: {
        local_gdn = try GdnKernelLib.init(device);
        break :blk &local_gdn.?;
    };

    const cfg_bytes = blk: {
        var dir = try Io.Dir.cwd().openDir(io, hf_dir, .{});
        defer dir.close(io);
        break :blk try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
    };
    defer allocator.free(cfg_bytes);
    var qcfg = try Qwen38Config.parseJson(allocator, cfg_bytes);
    defer qcfg.deinit();

    var stream = try wsp.StreamingSafetensors.openDirPath(allocator, io, hf_dir);
    defer stream.deinit();

    const prefix: []const u8 = if (stream.findTensor("model.language_model.embed_tokens.weight") != null)
        "model.language_model."
    else
        "model.";

    const d = qcfg.hidden_size;
    const d_ff = qcfg.intermediate_size;
    const v = qcfg.vocab_size;
    const n_heads = qcfg.num_attention_heads;
    const n_kv_heads = qcfg.num_key_value_heads;
    const head_dim = qcfg.head_dim;
    const rotary_dim = qcfg.rotaryDim();
    const q_dim = qcfg.qDim();
    const q_proj_out = qcfg.qProjOutDim();
    const kv_dim = qcfg.kvDim();
    const hk = qcfg.linear_num_key_heads;
    const hv = qcfg.linear_num_value_heads;
    const dk = qcfg.linear_key_head_dim;
    const dv = qcfg.linear_value_head_dim;
    const ck = qcfg.linear_conv_kernel_dim;
    const val_dim = qcfg.valueDim();
    const conv_dim = qcfg.convDim();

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

    var name_buf: [256]u8 = undefined;
    const emb_name = try allocator.dupe(u8, std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidHeader);
    defer allocator.free(emb_name);
    const norm_name = try allocator.dupe(u8, std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{prefix}) catch return error.InvalidHeader);
    defer allocator.free(norm_name);
    const lm_name_pref = std.fmt.bufPrint(&name_buf, "{s}lm_head.weight", .{prefix}) catch return error.InvalidHeader;
    const lm_name = try allocator.dupe(u8, if (stream.findTensor("lm_head.weight") != null)
        "lm_head.weight"
    else if (stream.findTensor(lm_name_pref) != null)
        lm_name_pref
    else
        emb_name);
    defer allocator.free(lm_name);

    const use_bf16 = (precision == .bf16_nax and train_kernels.hasBf16Nax());
    const elem_bytes: usize = if (use_bf16) @sizeOf(u16) else @sizeOf(f32);

    // Load final_norm (+1 folded) onto GPU once.
    var fn_buf = try device.allocBuffer(@max(d * @sizeOf(f32), 256), .shared);
    defer fn_buf.deinit();
    try streamReadTensorIntoF32Buf(&stream, norm_name, &fn_buf, d, true);

    // Reusable single-layer GPU weight buffers (max of GDN & Full-Attn; < 1 GiB even at 27B!).
    var lw_attn_norm = try device.allocBuffer(@max(d * @sizeOf(f32), 256), .shared);
    defer lw_attn_norm.deinit();
    var lw_ffn_norm = try device.allocBuffer(@max(d * @sizeOf(f32), 256), .shared);
    defer lw_ffn_norm.deinit();
    var lw_gate = try device.allocBuffer(@max(d_ff * d * elem_bytes, 256), .shared);
    defer lw_gate.deinit();
    var lw_up = try device.allocBuffer(@max(d_ff * d * elem_bytes, 256), .shared);
    defer lw_up.deinit();
    var lw_down = try device.allocBuffer(@max(d * d_ff * elem_bytes, 256), .shared);
    defer lw_down.deinit();

    // Shared projection slots reused across GDN (`qkv, z, b, a, out`) and Full-Attn (`q, k, v, o`).
    var lw_p0 = try device.allocBuffer(@max(@max(conv_dim, q_proj_out) * d * elem_bytes, 256), .shared);
    defer lw_p0.deinit();
    var lw_p1 = try device.allocBuffer(@max(@max(val_dim, kv_dim) * d * elem_bytes, 256), .shared);
    defer lw_p1.deinit();
    var lw_p2 = try device.allocBuffer(@max(@max(hv, kv_dim) * d * elem_bytes, 256), .shared);
    defer lw_p2.deinit();
    var lw_p3 = try device.allocBuffer(@max(hv * d * elem_bytes, 256), .shared);
    defer lw_p3.deinit();
    var lw_out = try device.allocBuffer(@max(d * @max(val_dim, q_dim) * elem_bytes, 256), .shared);
    defer lw_out.deinit();

    // Small 1D / conv buffers
    var lw_conv1d = try device.allocBuffer(@max(conv_dim * ck * @sizeOf(f32), 256), .shared);
    defer lw_conv1d.deinit();
    var lw_a_log = try device.allocBuffer(@max(hv * @sizeOf(f32), 256), .shared);
    defer lw_a_log.deinit();
    var lw_dt_bias = try device.allocBuffer(@max(hv * @sizeOf(f32), 256), .shared);
    defer lw_dt_bias.deinit();
    var lw_gdn_norm = try device.allocBuffer(@max(dv * @sizeOf(f32), 256), .shared);
    defer lw_gdn_norm.deinit();
    var lw_q_norm = try device.allocBuffer(@max(head_dim * @sizeOf(f32), 256), .shared);
    defer lw_q_norm.deinit();
    var lw_k_norm = try device.allocBuffer(@max(head_dim * @sizeOf(f32), 256), .shared);
    defer lw_k_norm.deinit();

    // Stream lm_head once in BF16 (2.54 GiB at 27B) so peak GPU stays < 4 GiB!
    var lm_buf = try device.allocBuffer(@max(v * d * elem_bytes, 256), .shared);
    defer lm_buf.deinit();
    try streamReadLinearIntoGpuBuf(allocator, &stream, lm_name, &lm_buf, v * d, use_bf16);

    const target_act_bytes: usize = 8 * 1024 * 1024 * 1024;
    const bytes_per_win = seq_len * d * @sizeOf(f32);
    const mega_chunk: usize = @max(@as(usize, 1), @min(windows.len, target_act_bytes / @max(bytes_per_win, 1)));
    const micro_batch: usize = @min(mega_chunk, 8);
    const max_mb_rows = micro_batch * seq_len;
    const logit_chunk_wins: usize = @max(@as(usize, 1), @min(mega_chunk, (128 * 1024 * 1024) / @max(seq_len * v * @sizeOf(f32), 1)));

    const h_mega = try allocator.alloc(f32, mega_chunk * seq_len * d);
    defer allocator.free(h_mega);

    // Reusable micro-batch activation buffers on GPU
    const max_head_rows = @max(max_mb_rows, logit_chunk_wins * seq_len);
    var h_gpu = try device.allocBuffer(@max(max_head_rows * d * @sizeOf(f32), 256), .shared);
    defer h_gpu.deinit();
    var normed_gpu = try device.allocBuffer(@max(max_head_rows * d * @sizeOf(f32), 256), .shared);
    defer normed_gpu.deinit();
    var inv_rms_gpu = try device.allocBuffer(@max(max_head_rows * @sizeOf(f32), 256), .shared);
    defer inv_rms_gpu.deinit();
    var sub_out_gpu = try device.allocBuffer(@max(max_mb_rows * d * @sizeOf(f32), 256), .shared);
    defer sub_out_gpu.deinit();
    const max_act_bf16_elems = @max(max_head_rows * d, max_mb_rows * @max(d_ff, @max(val_dim, q_dim)));
    var act_bf16_gpu = try device.allocBuffer(@max(max_act_bf16_elems * @sizeOf(u16), 256), .shared);
    defer act_bf16_gpu.deinit();

    // Shared attention / GDN activation scratch
    var buf_qkv_raw = try device.allocBuffer(@max(max_mb_rows * @max(conv_dim, q_proj_out) * @sizeOf(f32), 256), .shared);
    defer buf_qkv_raw.deinit();
    var buf_qkv_conv = try device.allocBuffer(@max(max_mb_rows * @max(conv_dim, q_dim) * @sizeOf(f32), 256), .shared);
    defer buf_qkv_conv.deinit();
    var buf_z_or_gate = try device.allocBuffer(@max(max_mb_rows * @max(val_dim, q_dim) * @sizeOf(f32), 256), .shared);
    defer buf_z_or_gate.deinit();
    var buf_k_or_a = try device.allocBuffer(@max(max_mb_rows * @max(kv_dim, hv) * @sizeOf(f32), 256), .shared);
    defer buf_k_or_a.deinit();
    var buf_v_or_b = try device.allocBuffer(@max(max_mb_rows * @max(kv_dim, hv) * @sizeOf(f32), 256), .shared);
    defer buf_v_or_b.deinit();
    var buf_ctx_or_gdn = try device.allocBuffer(@max(max_mb_rows * @max(val_dim, q_dim) * @sizeOf(f32), 256), .shared);
    defer buf_ctx_or_gdn.deinit();
    var buf_conv_state = try device.allocBuffer(@max(conv_dim * ck * @sizeOf(f32), 256), .shared);
    defer buf_conv_state.deinit();
    var buf_ssm_state = try device.allocBuffer(@max(hv * dk * dv * @sizeOf(f32), 256), .shared);
    defer buf_ssm_state.deinit();
    var buf_ffn_gate = try device.allocBuffer(@max(max_mb_rows * d_ff * @sizeOf(f32), 256), .shared);
    defer buf_ffn_gate.deinit();
    var buf_ffn_up = try device.allocBuffer(@max(max_mb_rows * d_ff * @sizeOf(f32), 256), .shared);
    defer buf_ffn_up.deinit();
    var buf_ffn_hid = try device.allocBuffer(@max(max_mb_rows * d_ff * @sizeOf(f32), 256), .shared);
    defer buf_ffn_hid.deinit();

    var logits_gpu = try device.allocBuffer(@max(logit_chunk_wins * seq_len * v * @sizeOf(f32), 256), .shared);
    defer logits_gpu.deinit();
    var ids_gpu = try device.allocBuffer(@max(logit_chunk_wins * t_per_win * top_k * @sizeOf(u32), 256), .shared);
    defer ids_gpu.deinit();
    var probs_gpu = try device.allocBuffer(@max(logit_chunk_wins * t_per_win * top_k * @sizeOf(f32), 256), .shared);
    defer probs_gpu.deinit();

    const packed_chunk = try allocator.alloc(u8, logit_chunk_wins * hdr.windowBytes());
    defer allocator.free(packed_chunk);

    // Compact unique-token embedding cache for zero-5GiB-host-FP32 embedding lookups.
    var tok_row_cache = std.AutoHashMap(u32, usize).init(allocator);
    defer tok_row_cache.deinit();
    var cached_emb_rows: std.ArrayList(f32) = .empty;
    defer cached_emb_rows.deinit(allocator);
    const tmp_emb_row = try allocator.alloc(f32, d);
    defer allocator.free(tmp_emb_row);

    if (log_writer) |lw| {
        try lw.print(
            "[Offline Top-K Cache Qwen3.8] Streaming {d}L hybrid teacher ({d} GDN + {d} Full) over {d} windows x {d} tok (top-{d}, T={d:.2}, mega_chunk={d}) -> {s}\n",
            .{ qcfg.num_hidden_layers, qcfg.numLinearLayers(), qcfg.numFullLayers(), windows.len, seq_len, top_k, temperature, mega_chunk, out_path },
        );
        try lw.flush();
    }

    const inv_tau: f32 = 1.0 / temperature;
    const use_wy_prefill = (dk == 128 and dv == 128);
    var w_start: usize = 0;
    while (w_start < windows.len) {
        const w_end: usize = @min(w_start + mega_chunk, windows.len);
        const cur_wins = w_end - w_start;

        // Embed mega-chunk by reading only unique token rows from safetensors!
        for (0..cur_wins) |wi| {
            const win = windows[w_start + wi];
            for (win, 0..) |tok, ti| {
                if (tok >= v) return error.TokenIdOutOfRange;
                const dst = h_mega[(wi * seq_len + ti) * d ..][0..d];
                if (tok_row_cache.get(tok)) |row_idx| {
                    @memcpy(dst, cached_emb_rows.items[row_idx * d ..][0..d]);
                } else {
                    try stream.readTensorSliceAsF32(emb_name, @as(usize, tok) * d, tmp_emb_row);
                    const new_idx = cached_emb_rows.items.len / d;
                    try cached_emb_rows.appendSlice(allocator, tmp_emb_row);
                    try tok_row_cache.put(tok, new_idx);
                    @memcpy(dst, tmp_emb_row);
                }
            }
        }

        // Stream all layers 0..N-1 ONE AT A TIME over this mega-chunk!
        for (0..qcfg.num_hidden_layers) |li| {
            const is_gdn = (qcfg.layer_types[li] == .linear_attention);

            try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_attn_norm, d, true);
            try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_ffn_norm, d, true);
            try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_gate, d_ff * d, use_bf16);
            try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_up, d_ff * d, use_bf16);
            try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_down, d * d_ff, use_bf16);

            if (is_gdn) {
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p0, conv_dim * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p1, val_dim * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p2, hv * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p3, hv * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_out, d * val_dim, use_bf16);
                try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_conv1d, conv_dim * ck, false);
                try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.A_log", .{ prefix, li }) catch return error.InvalidHeader, &lw_a_log, hv, false);
                try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, li }) catch return error.InvalidHeader, &lw_dt_bias, hv, false);
                try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_gdn_norm, dv, false);
            } else {
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p0, q_proj_out * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p1, kv_dim * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_p2, kv_dim * d, use_bf16);
                try streamReadLinearIntoGpuBuf(allocator, &stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_out, d * q_dim, use_bf16);
                try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_q_norm, head_dim, true);
                try streamReadTensorIntoF32Buf(&stream, std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, li }) catch return error.InvalidHeader, &lw_k_norm, head_dim, true);
            }

            var mb_off: usize = 0;
            while (mb_off < cur_wins) {
                const mb_end: usize = @min(mb_off + micro_batch, cur_wins);
                const mb = mb_end - mb_off;
                const rows = mb * seq_len;
                const h_mb = h_mega[mb_off * seq_len * d .. mb_end * seq_len * d];

                {
                    const bytes = (try h_gpu.asBytesMut())[0 .. rows * d * @sizeOf(f32)];
                    const ptr: [*]f32 = @ptrCast(@alignCast(bytes.ptr));
                    @memcpy(ptr[0 .. rows * d], h_mb);
                }

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();

                try train_kernels.encodeRmsNormFwdTrain(&enc, BufferSlice.whole(&h_gpu), BufferSlice.whole(&lw_attn_norm), BufferSlice.whole(&normed_gpu), BufferSlice.whole(&inv_rms_gpu), rows, d, qcfg.rms_norm_eps);
                enc.memoryBarrier();

                if (is_gdn) {
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p0), BufferSlice.whole(&buf_qkv_raw), rows, conv_dim, d, use_bf16, true);
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p1), BufferSlice.whole(&buf_z_or_gate), rows, val_dim, d, use_bf16, false);
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p2), BufferSlice.whole(&buf_k_or_a), rows, hv, d, use_bf16, false);
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p3), BufferSlice.whole(&buf_v_or_b), rows, hv, d, use_bf16, false);
                    enc.memoryBarrier();

                    for (0..mb) |bi| {
                        try train_kernels.encodeZero(&enc, BufferSlice.whole(&buf_conv_state), conv_dim * ck);
                        try train_kernels.encodeZero(&enc, BufferSlice.whole(&buf_ssm_state), hv * dk * dv);
                        enc.memoryBarrier();

                        const qkv_in_b = BufferSlice.at(&buf_qkv_raw, @intCast(bi * seq_len * conv_dim * @sizeOf(f32)));
                        const qkv_conv_b = BufferSlice.at(&buf_qkv_conv, @intCast(bi * seq_len * conv_dim * @sizeOf(f32)));
                        const z_b = BufferSlice.at(&buf_z_or_gate, @intCast(bi * seq_len * val_dim * @sizeOf(f32)));
                        const a_b = BufferSlice.at(&buf_k_or_a, @intCast(bi * seq_len * hv * @sizeOf(f32)));
                        const b_b = BufferSlice.at(&buf_v_or_b, @intCast(bi * seq_len * hv * @sizeOf(f32)));
                        const out_b = BufferSlice.at(&buf_ctx_or_gdn, @intCast(bi * seq_len * val_dim * @sizeOf(f32)));

                        try gdn_kernels.encodeGdnConvPrefill(&enc, qkv_in_b, BufferSlice.whole(&lw_conv1d), BufferSlice.whole(&buf_conv_state), qkv_conv_b, seq_len, conv_dim, ck);
                        enc.memoryBarrier();
                        try gdn_kernels.encodeGdnPrefill(&enc, qkv_conv_b, z_b, a_b, b_b, BufferSlice.whole(&lw_a_log), BufferSlice.whole(&lw_dt_bias), BufferSlice.whole(&lw_gdn_norm), BufferSlice.whole(&buf_ssm_state), out_b, seq_len, hk, hv, dk, dv, qcfg.rms_norm_eps, use_wy_prefill);
                        enc.memoryBarrier();
                    }

                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&buf_ctx_or_gdn), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_out), BufferSlice.whole(&sub_out_gpu), rows, d, val_dim, use_bf16, true);
                    enc.memoryBarrier();
                } else {
                    const q_dst = if (qcfg.attn_output_gate) BufferSlice.whole(&buf_qkv_raw) else BufferSlice.whole(&buf_qkv_conv);
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p0), q_dst, rows, q_proj_out, d, use_bf16, true);
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p1), BufferSlice.whole(&buf_k_or_a), rows, kv_dim, d, use_bf16, false);
                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_p2), BufferSlice.whole(&buf_v_or_b), rows, kv_dim, d, use_bf16, false);
                    enc.memoryBarrier();

                    if (qcfg.attn_output_gate) {
                        try train_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&buf_qkv_raw), BufferSlice.whole(&buf_qkv_conv), BufferSlice.whole(&buf_z_or_gate), rows, n_heads, head_dim);
                        enc.memoryBarrier();
                    }

                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&buf_qkv_conv), BufferSlice.whole(&lw_q_norm), BufferSlice.whole(&buf_qkv_conv), rows * n_heads, head_dim, qcfg.rms_norm_eps);
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&buf_k_or_a), BufferSlice.whole(&lw_k_norm), BufferSlice.whole(&buf_k_or_a), rows * n_kv_heads, head_dim, qcfg.rms_norm_eps);
                    enc.memoryBarrier();

                    if (rotary_dim < head_dim) {
                        try train_kernels.encodeBatchedPartialRope(&enc, BufferSlice.whole(&buf_qkv_conv), mb, seq_len, n_heads, head_dim, rotary_dim, 0, qcfg.rope_theta, true);
                        try train_kernels.encodeBatchedPartialRope(&enc, BufferSlice.whole(&buf_k_or_a), mb, seq_len, n_kv_heads, head_dim, rotary_dim, 0, qcfg.rope_theta, true);
                    } else {
                        try train_kernels.encodeBatchedRope(&enc, BufferSlice.whole(&buf_qkv_conv), mb, seq_len, n_heads, head_dim, 0, qcfg.rope_theta, true);
                        try train_kernels.encodeBatchedRope(&enc, BufferSlice.whole(&buf_k_or_a), mb, seq_len, n_kv_heads, head_dim, 0, qcfg.rope_theta, true);
                    }
                    enc.memoryBarrier();

                    try train_kernels.encodeBatchedCausalAttnFwd(&enc, BufferSlice.whole(&buf_qkv_conv), BufferSlice.whole(&buf_k_or_a), BufferSlice.whole(&buf_v_or_b), BufferSlice.whole(&buf_ctx_or_gdn), null, mb, seq_len, n_heads, n_kv_heads, head_dim);
                    enc.memoryBarrier();

                    if (qcfg.attn_output_gate) {
                        try gdn_kernels.encodeAttnOutputGate(&enc, BufferSlice.whole(&buf_ctx_or_gdn), BufferSlice.whole(&buf_z_or_gate), rows * q_dim);
                        enc.memoryBarrier();
                    }

                    try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&buf_ctx_or_gdn), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_out), BufferSlice.whole(&sub_out_gpu), rows, d, q_dim, use_bf16, true);
                    enc.memoryBarrier();
                }

                // Residual + SwiGLU FFN
                try train_kernels.encodeResidualAddSave(&enc, BufferSlice.whole(&h_gpu), BufferSlice.whole(&sub_out_gpu), null, rows * d);
                enc.memoryBarrier();
                try train_kernels.encodeRmsNormFwdTrain(&enc, BufferSlice.whole(&h_gpu), BufferSlice.whole(&lw_ffn_norm), BufferSlice.whole(&normed_gpu), BufferSlice.whole(&inv_rms_gpu), rows, d, qcfg.rms_norm_eps);
                enc.memoryBarrier();
                try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_gate), BufferSlice.whole(&buf_ffn_gate), rows, d_ff, d, use_bf16, true);
                try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_up), BufferSlice.whole(&buf_ffn_up), rows, d_ff, d, use_bf16, false);
                enc.memoryBarrier();
                try photon_kernels.encodeSiluMul(&enc, BufferSlice.whole(&buf_ffn_gate), BufferSlice.whole(&buf_ffn_up), BufferSlice.whole(&buf_ffn_hid), rows * d_ff);
                enc.memoryBarrier();
                try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&buf_ffn_hid), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lw_down), BufferSlice.whole(&sub_out_gpu), rows, d, d_ff, use_bf16, true);
                enc.memoryBarrier();
                try train_kernels.encodeResidualAddSave(&enc, BufferSlice.whole(&h_gpu), BufferSlice.whole(&sub_out_gpu), null, rows * d);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, null, "offline_topk_qwen38_layer");

                const out_bytes = (try h_gpu.asBytesConst())[0 .. rows * d * @sizeOf(f32)];
                const out_ptr: [*]const f32 = @ptrCast(@alignCast(out_bytes.ptr));
                @memcpy(h_mb, out_ptr[0 .. rows * d]);

                mb_off = mb_end;
            }
        }

        // Run final_norm + lm_head + GPU Top-K extraction in logit chunks and write to disk.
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
            try train_kernels.encodeRmsNormFwdTrain(&enc, BufferSlice.whole(&h_gpu), BufferSlice.whole(&fn_buf), BufferSlice.whole(&normed_gpu), BufferSlice.whole(&inv_rms_gpu), rows, d, qcfg.rms_norm_eps);
            enc.memoryBarrier();
            try encodeLinearFwd(&enc, train_kernels, BufferSlice.whole(&normed_gpu), BufferSlice.whole(&act_bf16_gpu), BufferSlice.whole(&lm_buf), BufferSlice.whole(&logits_gpu), rows, v, d, use_bf16, true);
            enc.memoryBarrier();
            try train_kernels.encodeTopKExtract(&enc, BufferSlice.whole(&logits_gpu), BufferSlice.whole(&ids_gpu), BufferSlice.whole(&probs_gpu), lc, seq_len, v, top_k, true, true, inv_tau);
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, null, "offline_topk_qwen38_head");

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
        if (log_writer) |lw| {
            const wall_s = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
            const done_toks = w_start * seq_len;
            const tps = if (wall_s > 0.0) @as(f64, @floatFromInt(done_toks)) / wall_s else 0.0;
            try lw.print(
                "  [Offline Top-K Cache Qwen3.8] progress: {d}/{d} win ({d} tok) in {d:.1}s ({d:.0} tok/s)\n",
                .{ w_start, windows.len, done_toks, wall_s, tps },
            );
            try lw.flush();
        }
    }

    if (log_writer) |lw| {
        const wall_s = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
        try lw.print(
            "[Offline Top-K Cache Qwen3.8] Wrote {d} bytes ({d:.1} MiB) in {d:.2}s | peak_gpu={d:.2} GiB\n",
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
    layer_kind: photon.weights.LayerKind = .full_attention,
    // Full-attention adapters (valid when layer_kind == .full_attention; undefined for .linear_attention)
    w_q: LoRAProjViews = undefined,
    w_k: LoRAProjViews = undefined,
    w_v: LoRAProjViews = undefined,
    w_o: LoRAProjViews = undefined,
    // GDN adapters (populated when layer_kind == .linear_attention)
    in_proj_qkv: ?LoRAProjViews = null,
    in_proj_z: ?LoRAProjViews = null,
    out_proj: ?LoRAProjViews = null,
    // Shared SwiGLU FFN adapters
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

    fn layerIsGdn(cfg: *const PhotonConfig, gdn_mask: u64, li: usize) bool {
        if (!cfg.has_gdn_layers or li >= 64) return false;
        return (gdn_mask & (@as(u64, 1) << @intCast(li))) != 0;
    }

    fn calcStackProjBytes(cfg: *const PhotonConfig, rank: usize, n_layers: usize, gdn_mask: u64) struct { bytes: usize, params: u64 } {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;

        var cursor: usize = 0;
        var params: u64 = 0;
        for (0..n_layers) |li| {
            if (layerIsGdn(cfg, gdn_mask, li)) {
                inline for (.{
                    .{ d, conv_dim },
                    .{ d, val_dim },
                    .{ val_dim, d },
                    .{ d, cfg.d_ff },
                    .{ d, cfg.d_ff },
                    .{ cfg.d_ff, d },
                }) |dims| {
                    LoraArena.sizeFloats(&cursor, rank * dims[0]);
                    LoraArena.sizeFloats(&cursor, dims[1] * rank);
                    params += @as(u64, @intCast(rank)) * @as(u64, @intCast(dims[0] + dims[1]));
                }
            } else {
                inline for (.{
                    .{ d, q_proj_out },
                    .{ d, kv_dim },
                    .{ d, kv_dim },
                    .{ q_dim, d },
                    .{ d, cfg.d_ff },
                    .{ d, cfg.d_ff },
                    .{ cfg.d_ff, d },
                }) |dims| {
                    LoraArena.sizeFloats(&cursor, rank * dims[0]);
                    LoraArena.sizeFloats(&cursor, dims[1] * rank);
                    params += @as(u64, @intCast(rank)) * @as(u64, @intCast(dims[0] + dims[1]));
                }
            }
        }
        return .{ .bytes = cursor, .params = params };
    }

    pub fn estimateGpuBytes(cfg: PhotonConfig, lora_cfg: LoRAConfig) struct { total_bytes: u64, total_params: u64 } {
        if (!lora_cfg.isEnabled()) return .{ .total_bytes = 0, .total_params = 0 };
        const rank: usize = @intCast(lora_cfg.rank);
        var per_arena_bytes: usize = 0;
        var total_params: u64 = 0;
        for (0..cfg.num_levels) |lvl| {
            const eb = calcStackProjBytes(&cfg, rank, cfg.encLayersAt(lvl), cfg.enc_gdn_mask[lvl]);
            const db = calcStackProjBytes(&cfg, rank, cfg.decLayersAt(lvl), cfg.dec_gdn_mask[lvl]);
            per_arena_bytes += eb.bytes + db.bytes;
            total_params += eb.params + db.params;
        }
        const aligned: u64 = @intCast(@max(LoraArena.align256(per_arena_bytes), 4096));
        return .{ .total_bytes = aligned * 4, .total_params = total_params };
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

    fn allocLayerViews(
        cfg: *const PhotonConfig,
        is_gdn: bool,
        w_ar: *LoraArena,
        g_ar: *LoraArena,
        m_ar: *LoraArena,
        v_ar: *LoraArena,
        rank: usize,
        rng: *DeterministicRng,
    ) LoRALayerViews {
        const d = cfg.d_model;
        if (is_gdn) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            return .{
                .layer_kind = .linear_attention,
                .in_proj_qkv = allocProj(w_ar, g_ar, m_ar, v_ar, d, conv_dim, rank, rng),
                .in_proj_z = allocProj(w_ar, g_ar, m_ar, v_ar, d, val_dim, rank, rng),
                .out_proj = allocProj(w_ar, g_ar, m_ar, v_ar, val_dim, d, rank, rng),
                .w_gate = allocProj(w_ar, g_ar, m_ar, v_ar, d, cfg.d_ff, rank, rng),
                .w_up = allocProj(w_ar, g_ar, m_ar, v_ar, d, cfg.d_ff, rank, rng),
                .w_down = allocProj(w_ar, g_ar, m_ar, v_ar, cfg.d_ff, d, rank, rng),
            };
        } else {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const q_proj_out = cfg.qProjOutDim();
            const kv_dim = cfg.n_kv_heads * cfg.head_dim;
            return .{
                .layer_kind = .full_attention,
                .w_q = allocProj(w_ar, g_ar, m_ar, v_ar, d, q_proj_out, rank, rng),
                .w_k = allocProj(w_ar, g_ar, m_ar, v_ar, d, kv_dim, rank, rng),
                .w_v = allocProj(w_ar, g_ar, m_ar, v_ar, d, kv_dim, rank, rng),
                .w_o = allocProj(w_ar, g_ar, m_ar, v_ar, q_dim, d, rank, rng),
                .w_gate = allocProj(w_ar, g_ar, m_ar, v_ar, d, cfg.d_ff, rank, rng),
                .w_up = allocProj(w_ar, g_ar, m_ar, v_ar, d, cfg.d_ff, rank, rng),
                .w_down = allocProj(w_ar, g_ar, m_ar, v_ar, cfg.d_ff, d, rank, rng),
            };
        }
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: PhotonConfig,
        lora_cfg: LoRAConfig,
    ) (LoraError || core.MetalError || std.mem.Allocator.Error)!MetalLoRAState {
        if (lora_cfg.rank == 0) return error.InvalidLoRARank;
        const rank = lora_cfg.rank;

        var total_bytes: usize = 0;
        var total_params: u64 = 0;
        for (0..cfg.num_levels) |lvl| {
            const ne = cfg.encLayersAt(lvl);
            const nd = cfg.decLayersAt(lvl);
            const enc_sz = calcStackProjBytes(&cfg, rank, ne, cfg.enc_gdn_mask[lvl]);
            const dec_sz = calcStackProjBytes(&cfg, rank, nd, cfg.dec_gdn_mask[lvl]);
            total_bytes += enc_sz.bytes + dec_sz.bytes;
            total_params += enc_sz.params + dec_sz.params;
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
            for (enc_l, 0..) |*l, li| {
                l.* = allocLayerViews(&cfg, cfg.encLayerIsGdn(lvl, li), &w_arena, &g_arena, &m_arena, &v_arena, rank, &rng);
            }
            const dec_l = try allocator.alloc(LoRALayerViews, nd);
            errdefer allocator.free(dec_l);
            for (dec_l, 0..) |*l, li| {
                l.* = allocLayerViews(&cfg, cfg.decLayerIsGdn(lvl, li), &w_arena, &g_arena, &m_arena, &v_arena, rank, &rng);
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
        const q_proj_out = self.cfg.qProjOutDim();
        const kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        const gdn_conv = if (self.cfg.has_gdn_layers) self.cfg.gdnConvDim() else 0;
        const gdn_val = if (self.cfg.has_gdn_layers) self.cfg.gdnValueDim() else 0;
        const max_out = @max(
            self.cfg.d_model,
            @max(self.cfg.d_ff, @max(q_proj_out, @max(kv_dim, @max(gdn_conv, gdn_val)))),
        );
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

    fn accumProjGradNormSq(p: *const LoRAProjViews, sum: *f64) void {
        for (p.da.data) |g| sum.* += @as(f64, @floatCast(g)) * @as(f64, @floatCast(g));
        for (p.db.data) |g| sum.* += @as(f64, @floatCast(g)) * @as(f64, @floatCast(g));
    }

    pub fn gradNormSq(self: *const MetalLoRAState) f64 {
        var sum: f64 = 0.0;
        for (self.levels) |*lv| {
            for ([_]LoRAStackViews{ lv.encoder, lv.decoder }) |st| {
                for (st.layers) |*l| {
                    if (l.layer_kind == .linear_attention) {
                        accumProjGradNormSq(&l.in_proj_qkv.?, &sum);
                        accumProjGradNormSq(&l.in_proj_z.?, &sum);
                        accumProjGradNormSq(&l.out_proj.?, &sum);
                    } else {
                        accumProjGradNormSq(&l.w_q, &sum);
                        accumProjGradNormSq(&l.w_k, &sum);
                        accumProjGradNormSq(&l.w_v, &sum);
                        accumProjGradNormSq(&l.w_o, &sum);
                    }
                    accumProjGradNormSq(&l.w_gate, &sum);
                    accumProjGradNormSq(&l.w_up, &sum);
                    accumProjGradNormSq(&l.w_down, &sum);
                }
            }
        }
        return sum;
    }

    fn encodeProjAdamW(
        enc: *ComputeEncoder,
        train_kernels: *const TrainKernelLib,
        p: *const LoRAProjViews,
        eff_lr: f32,
        beta1: f32,
        beta2: f32,
        inv_bc1: f32,
        inv_bc2: f32,
        eps: f32,
        weight_decay: f32,
        clip_scale: f32,
    ) core.MetalError!void {
        try train_kernels.encodeAdamWStep(enc, p.a.slice, p.da.slice, p.ma.slice, p.va.slice, p.a.data.len, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale, true);
        try train_kernels.encodeAdamWStep(enc, p.b.slice, p.db.slice, p.mb.slice, p.vb.slice, p.b.data.len, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale, true);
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
                    if (l.layer_kind == .linear_attention) {
                        try encodeProjAdamW(&enc, train_kernels, &l.in_proj_qkv.?, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                        try encodeProjAdamW(&enc, train_kernels, &l.in_proj_z.?, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                        try encodeProjAdamW(&enc, train_kernels, &l.out_proj.?, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                    } else {
                        try encodeProjAdamW(&enc, train_kernels, &l.w_q, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                        try encodeProjAdamW(&enc, train_kernels, &l.w_k, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                        try encodeProjAdamW(&enc, train_kernels, &l.w_v, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                        try encodeProjAdamW(&enc, train_kernels, &l.w_o, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                    }
                    try encodeProjAdamW(&enc, train_kernels, &l.w_gate, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                    try encodeProjAdamW(&enc, train_kernels, &l.w_up, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                    try encodeProjAdamW(&enc, train_kernels, &l.w_down, eff_lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay, clip_scale);
                }
            }
        }
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "lora_adamw_step");
    }

    /// Folds rows `[row_start .. row_start + row_count)` of a LoRA update `W += scale * (B @ A)`
    /// into a contiguous FP32 row chunk `w_rows` (`len == row_count * proj.in_dim`).
    pub fn foldProjRowsIntoSlice(
        w_rows: []f32,
        row_start: usize,
        row_count: usize,
        proj: *const LoRAProjViews,
        rank: usize,
        scale: f32,
    ) void {
        const in_dim = proj.in_dim;
        std.debug.assert(row_start + row_count <= proj.out_dim);
        std.debug.assert(w_rows.len == row_count * in_dim);
        const a = proj.a.data;
        const b = proj.b.data;
        const sc: f64 = @floatCast(scale);

        for (0..row_count) |ri| {
            const o = row_start + ri;
            const w_row = w_rows[ri * in_dim ..][0..in_dim];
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

    /// Folds an entire LoRA update `W += scale * (B @ A)` into an FP32 matrix slice `[out_dim, in_dim]`.
    pub fn foldProjIntoSlice(w: []f32, proj: *const LoRAProjViews, rank: usize, scale: f32) void {
        foldProjRowsIntoSlice(w, 0, proj.out_dim, proj, rank, scale);
    }

    fn foldProj(dst: *HostTensor, proj: *const LoRAProjViews, rank: usize, scale: f32) core.Error!void {
        const w = try dst.asSliceMut(f32);
        foldProjIntoSlice(w, proj, rank, scale);
    }

    /// Folds all LoRA updates `W += (alpha / r) * (B @ A)` cleanly back into `PhotonWeights`
    /// so exported `RFRT v1` checkpoints have ZERO runtime or schema overhead!
    pub fn foldIntoPhotonWeights(self: *const MetalLoRAState, weights: *PhotonWeights) core.Error!void {
        const rank = self.lora_cfg.rank;
        for (self.levels, weights.levels) |*llv, *wlv| {
            const stack_pairs = .{
                .{ llv.encoder.layers, wlv.encoder.layers },
                .{ llv.decoder.layers, wlv.decoder.layers },
            };
            inline for (stack_pairs) |sp| {
                for (sp[0], sp[1]) |*ll, *wl| {
                    if (ll.layer_kind == .linear_attention) {
                        const gdn = &wl.gdn.?;
                        try foldProj(&gdn.in_proj_qkv, &ll.in_proj_qkv.?, rank, self.scale);
                        try foldProj(&gdn.in_proj_z, &ll.in_proj_z.?, rank, self.scale);
                        try foldProj(&gdn.out_proj, &ll.out_proj.?, rank, self.scale);
                    } else {
                        try foldProj(&wl.w_q, &ll.w_q, rank, self.scale);
                        try foldProj(&wl.w_k, &ll.w_k, rank, self.scale);
                        try foldProj(&wl.w_v, &ll.w_v, rank, self.scale);
                        try foldProj(&wl.w_o, &ll.w_o, rank, self.scale);
                    }
                    try foldProj(&wl.w_gate, &ll.w_gate, rank, self.scale);
                    try foldProj(&wl.w_up, &ll.w_up, rank, self.scale);
                    try foldProj(&wl.w_down, &ll.w_down, rank, self.scale);
                }
            }
        }
    }
};
