const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const wsp = @import("../conversion/wsp.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const cpu_oracle = @import("cpu_oracle.zig");
const rfrt_io = @import("rfrt_io.zig");
const metal_kernels = @import("metal_kernels.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const StreamingSafetensors = wsp.StreamingSafetensors;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const Qwen38KernelLib = qwen38.Qwen38KernelLib;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4KernelLib = metal_kernels.Qwen4KernelLib;
const Q4DType = rfrt_io.Q4DType;
const Q4Residency = rfrt_io.Q4Residency;
const Q4TensorEntry = rfrt_io.Q4TensorEntry;
const AFFINE_GROUP_SIZE = config_mod.AFFINE_GROUP_SIZE;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;
const HINT8_SEED = config_mod.HINT8_SEED;

const STREAM_BUF_BYTES: usize = 64 * 1024 * 1024;
const GPU_CHUNK_MAX_BYTES: usize = 64 * 1024 * 1024;

pub const GptqScope = enum {
    /// Apply Hessian-guided GPTQ to all HINT8-PC matrices (dense trunk, HC, PLE, shared + routed MoE experts, lm_head).
    all,
    /// Apply Hessian-guided GPTQ to dense trunk matrices (HC, GDN, QSA, shared expert, PLE, hc_mixer, lm_head); routed MoE experts use GPU RTN.
    trunk,
};

pub const ConvertOptions = struct {
    dflash2_dir: ?[]const u8 = null,
    /// `null` includes MTP when `dflash2_dir == null` and omits the redundant 823 MiB MTP head when DFlash-2 is embedded.
    include_mtp: ?bool = null,
    use_gptq: bool = false,
    calib_tokens: usize = 512,
    calib_file: ?[]const u8 = null,
    gptq_damp_ratio: f64 = 0.01,
    gptq_scope: GptqScope = .trunk,
    log_progress: bool = false,
};

pub const ConvertReport = struct {
    total_tensors: usize,
    gpu_tensors: usize,
    host_mmap_tensors: usize,
    gpu_bytes: u64,
    host_mmap_bytes: u64,
    file_size: u64,
    has_ple: bool,
    has_mtp: bool = false,
    mtp_norms_folded: bool = false,
    has_dflash2: bool,
    dflash2_tensors: usize,
    dflash2_bytes: u64,
    has_vision: bool,
    use_gptq: bool = false,
    gptq_tensors: usize = 0,
    calib_tokens: usize = 0,
    elapsed_ms: f64,
};

const ShardTensorLoc = struct {
    shard_idx: usize,
    dtype: SrcDType,
    rank: u8,
    dims: [5]usize,
    file_offset: u64,
    byte_len: u64,
};

const SrcDType = enum {
    f32,
    f16,
    bf16,
    u8,
    u32,
    i32,
    i64,
    u64,

    fn fromStr(s: []const u8) !SrcDType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        return error.UnsupportedDType;
    }

    fn byteSize(self: SrcDType) usize {
        return switch (self) {
            .u8 => 1,
            .f16, .bf16 => 2,
            .f32, .u32, .i32 => 4,
            .i64, .u64 => 8,
        };
    }
};

const OpenShard = struct {
    file: Io.File,
    payload_offset: u64,
};

const StreamingSafetensorsIndex = struct {
    allocator: std.mem.Allocator,
    io: Io,
    shards: std.ArrayList(OpenShard) = .empty,
    tensors: std.StringHashMap(ShardTensorLoc),
    owned_names: std.ArrayList([]u8) = .empty,

    fn init(allocator: std.mem.Allocator, io: Io) StreamingSafetensorsIndex {
        return .{
            .allocator = allocator,
            .io = io,
            .tensors = std.StringHashMap(ShardTensorLoc).init(allocator),
        };
    }

    fn deinit(self: *StreamingSafetensorsIndex) void {
        for (self.shards.items) |*s| s.file.close(self.io);
        self.shards.deinit(self.allocator);
        self.tensors.deinit();
        for (self.owned_names.items) |n| self.allocator.free(n);
        self.owned_names.deinit(self.allocator);
    }

    fn addSafetensorsFile(self: *StreamingSafetensorsIndex, dir: Io.Dir, path: []const u8) !void {
        var file = try dir.openFile(self.io, path, .{});
        errdefer file.close(self.io);

        var len_buf: [8]u8 = undefined;
        try rfrt_io.readExactAt(&file, self.io, 0, &len_buf);
        const hdr_len = std.mem.readInt(u64, &len_buf, .little);
        if (hdr_len == 0 or hdr_len > 100 * 1024 * 1024) return error.InvalidHeader;

        const hdr_bytes = try self.allocator.alloc(u8, @intCast(hdr_len));
        defer self.allocator.free(hdr_bytes);
        try rfrt_io.readExactAt(&file, self.io, 8, hdr_bytes);

        const payload_offset: u64 = 8 + hdr_len;
        const shard_idx = self.shards.items.len;
        try self.shards.append(self.allocator, .{ .file = file, .payload_offset = payload_offset });

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, hdr_bytes, .{}) catch return error.InvalidHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHeader;

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return error.InvalidHeader;
            const obj = kv.value_ptr.*.object;

            const dt_v = obj.get("dtype") orelse return error.InvalidHeader;
            if (dt_v != .string) return error.InvalidHeader;
            const dtype = try SrcDType.fromStr(dt_v.string);

            const sh_v = obj.get("shape") orelse return error.InvalidHeader;
            if (sh_v != .array or sh_v.array.items.len == 0 or sh_v.array.items.len > 5) return error.InvalidHeader;
            var dims: [5]usize = .{ 0, 0, 0, 0, 0 };
            for (sh_v.array.items, 0..) |d_v, i| {
                if (d_v != .integer or d_v.integer < 0) return error.InvalidHeader;
                dims[i] = @intCast(d_v.integer);
            }

            const off_v = obj.get("data_offsets") orelse return error.InvalidHeader;
            if (off_v != .array or off_v.array.items.len != 2) return error.InvalidHeader;
            const start: u64 = @intCast(off_v.array.items[0].integer);
            const end: u64 = @intCast(off_v.array.items[1].integer);
            if (end < start) return error.InvalidHeader;

            const name_copy = try self.allocator.dupe(u8, key);
            errdefer self.allocator.free(name_copy);
            const gop = try self.tensors.getOrPut(name_copy);
            if (gop.found_existing) {
                self.allocator.free(name_copy);
                continue;
            }
            try self.owned_names.append(self.allocator, name_copy);
            gop.value_ptr.* = .{
                .shard_idx = shard_idx,
                .dtype = dtype,
                .rank = @intCast(sh_v.array.items.len),
                .dims = dims,
                .file_offset = payload_offset + start,
                .byte_len = end - start,
            };
        }
    }

    fn openMlxDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !StreamingSafetensorsIndex {
        var idx = StreamingSafetensorsIndex.init(allocator, io);
        errdefer idx.deinit();

        const index_path = try std.fs.path.join(allocator, &.{ dir_path, "model.safetensors.index.json" });
        defer allocator.free(index_path);

        const index_bytes = try dir.readFileAlloc(io, index_path, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(index_bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{}) catch return error.InvalidIndexJson;
        defer parsed.deinit();
        const wm = (parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson).object;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var shard_files: std.ArrayList([]const u8) = .empty;
        defer shard_files.deinit(allocator);

        var it = wm.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
            const sf = kv.value_ptr.*.string;
            const gop = try seen.getOrPut(sf);
            if (!gop.found_existing) {
                try shard_files.append(allocator, sf);
            }
        }
        std.mem.sort([]const u8, shard_files.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        for (shard_files.items) |sf| {
            const full = try std.fs.path.join(allocator, &.{ dir_path, sf });
            defer allocator.free(full);
            try idx.addSafetensorsFile(dir, full);
        }
        if (!seen.contains("model-mtp.safetensors")) {
            const mtp_path = try std.fs.path.join(allocator, &.{ dir_path, "model-mtp.safetensors" });
            defer allocator.free(mtp_path);
            idx.addSafetensorsFile(dir, mtp_path) catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        }
        return idx;
    }

    fn get(self: *const StreamingSafetensorsIndex, name: []const u8) ?ShardTensorLoc {
        return self.tensors.get(name);
    }

    fn readSliceAt(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc, rel_offset: u64, dst: []u8) !void {
        try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, loc.file_offset + rel_offset, dst);
    }

    fn readAlloc(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc) ![]u8 {
        const buf = try self.allocator.alloc(u8, @intCast(loc.byte_len));
        errdefer self.allocator.free(buf);
        try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, loc.file_offset, buf);
        return buf;
    }

    fn streamCopyTo(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc, dst_file: *Io.File, dst_offset: u64, scratch: []u8) !void {
        var remaining: u64 = loc.byte_len;
        var src_off: u64 = loc.file_offset;
        var out_off: u64 = dst_offset;
        while (remaining > 0) {
            const chunk: usize = @intCast(@min(remaining, @as(u64, scratch.len)));
            try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, src_off, scratch[0..chunk]);
            try rfrt_io.writeExactAt(dst_file, self.io, out_off, scratch[0..chunk]);
            src_off += chunk;
            out_off += chunk;
            remaining -= chunk;
        }
    }
};

const Hint8FromA8G64Job = struct {
    src_w: ShardTensorLoc,
    src_s: ShardTensorLoc,
    src_b: ShardTensorLoc,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    scales_entry_idx: usize,
};

const Hint8FromBf16Job = struct {
    src_bf16: ShardTensorLoc,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    scales_entry_idx: usize,
};

const ExpertFusedLayout = enum {
    /// `[E, 2 * moe_ff, D]`: rows `[0..moe_ff]` = gate, `[moe_ff..2*moe_ff]` = up.
    e_2ff_d,
    /// `[E, D, 2 * moe_ff]`: transposed, cols `[0..moe_ff]` = gate, `[moe_ff..2*moe_ff]` = up.
    e_d_2ff,
};

const Hint8FromBf16FusedGateUpJob = struct {
    src_bf16: ShardTensorLoc,
    layout: ExpertFusedLayout,
    num_experts: usize,
    moe_ff: usize,
    d: usize,
    gate_scales_entry_idx: usize,
    up_weight_entry_idx: usize,
    up_scales_entry_idx: usize,
};

const Hint8FromBf16TransposedExpertsJob = struct {
    src_bf16: ShardTensorLoc,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    scales_entry_idx: usize,
};

const A8G64FromBf16Job = struct {
    src_bf16: ShardTensorLoc,
    rows: usize,
    cols: usize,
    scales_entry_idx: usize,
    biases_entry_idx: usize,
};

const A8G64FromShardedNgramJob = struct {
    head_offset: u64,
    rows: usize,
    cols: usize,
    scales_entry_idx: usize,
    biases_entry_idx: usize,
};

const NormFoldFlags = struct {
    hc_norm: bool = false,
    qk_norm: bool = false,
    idx_norm: bool = false,
    ple_norm: bool = false,
    mtp_norm: bool = false,
    mtp_qk_norm: bool = false,
    mtp_idx_norm: bool = false,
};

/// Virtual row-addressed view over HF BF16 sharded Engram tables (`ngram_embedding.shard_0..N-1.weight`).
const ShardedNgramTable = struct {
    allocator: std.mem.Allocator,
    shards: []ShardTensorLoc,
    shard_row_offsets: []u64, // len = shards.len + 1
    head_offsets: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0),
    head_vocab_sizes: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0),
    num_heads: usize,
    cols: usize,

    fn deinit(self: *ShardedNgramTable) void {
        self.allocator.free(self.shards);
        self.allocator.free(self.shard_row_offsets);
    }

    fn tryInit(
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        cfg: *const Qwen4Config,
        ple_sp: []const u8,
    ) !?ShardedNgramTable {
        var sb: [192]u8 = undefined;
        const first_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_embedding.shard_0.weight", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(first_name) == null) return null;

        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        const hash_spec = config_mod.EngramHashSpec.init(cfg, 0);

        var shard_list: std.ArrayList(ShardTensorLoc) = .empty;
        errdefer shard_list.deinit(allocator);
        var offsets_list: std.ArrayList(u64) = .empty;
        errdefer offsets_list.deinit(allocator);
        try offsets_list.append(allocator, 0);

        var total_rows: u64 = 0;
        var si: usize = 0;
        while (true) : (si += 1) {
            const sname = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_sp, si }) catch return error.CorruptTensorTable;
            const loc = idx.get(sname) orelse break;
            if (loc.dtype != .bf16 or loc.rank != 2 or loc.dims[1] != hdim) return error.TensorShapeMismatch;
            if (loc.byte_len != @as(u64, loc.dims[0]) * @as(u64, hdim) * 2) return error.TensorShapeMismatch;
            try shard_list.append(allocator, loc);
            total_rows += @as(u64, loc.dims[0]);
            try offsets_list.append(allocator, total_rows);
        }

        var head_offsets: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var head_vocab_sizes: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var running_off: u64 = 0;
        for (0..n_heads) |h| {
            head_offsets[h] = running_off;
            head_vocab_sizes[h] = hash_spec.head_vocab_sizes[h];
            running_off += hash_spec.head_vocab_sizes[h];
        }

        // Validate & adopt exact `ngram_heads_offsets` / `ngram_heads_vocab_sizes` / `layer_multipliers` when present
        const off_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_heads_offsets", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(off_name)) |loc| {
            if (loc.dtype != .i64 or loc.byte_len != @as(u64, n_heads) * 8) return error.TensorShapeMismatch;
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            for (0..n_heads) |h| {
                const v = std.mem.readInt(i64, raw[h * 8 ..][0..8], .little);
                if (v < 0) return error.TensorShapeMismatch;
                head_offsets[h] = @intCast(v);
            }
        }
        const vsz_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_heads_vocab_sizes", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(vsz_name)) |loc| {
            if (loc.dtype != .i64 or loc.byte_len != @as(u64, n_heads) * 8) return error.TensorShapeMismatch;
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            for (0..n_heads) |h| {
                const v = std.mem.readInt(i64, raw[h * 8 ..][0..8], .little);
                if (v < 0 or @as(u64, @intCast(v)) != hash_spec.head_vocab_sizes[h]) return error.TensorShapeMismatch;
                head_vocab_sizes[h] = @intCast(v);
            }
        }
        const mul_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.layer_multipliers", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(mul_name)) |loc| {
            if (loc.dtype != .i64 or loc.byte_len != @as(u64, cfg.ngram_size) * 8) return error.TensorShapeMismatch;
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            for (0..cfg.ngram_size) |i| {
                const v = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
                if (v < 0 or @as(u64, @intCast(v)) != hash_spec.multipliers[i]) return error.TensorShapeMismatch;
            }
        }

        for (0..n_heads) |h| {
            if (head_offsets[h] + head_vocab_sizes[h] > total_rows) return error.TensorShapeMismatch;
        }

        return .{
            .allocator = allocator,
            .shards = try shard_list.toOwnedSlice(allocator),
            .shard_row_offsets = try offsets_list.toOwnedSlice(allocator),
            .head_offsets = head_offsets,
            .head_vocab_sizes = head_vocab_sizes,
            .num_heads = n_heads,
            .cols = hdim,
        };
    }

    fn findShardIdx(self: *const ShardedNgramTable, abs_row: u64) usize {
        var lo: usize = 0;
        var hi: usize = self.shards.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.shard_row_offsets[mid] <= abs_row) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    fn readRowsBf16(
        self: *const ShardedNgramTable,
        idx: *StreamingSafetensorsIndex,
        start_row: u64,
        row_count: usize,
        dst_bf16: []u8,
    ) !void {
        const row_bytes: u64 = @as(u64, self.cols) * 2;
        std.debug.assert(dst_bf16.len == @as(usize, @intCast(@as(u64, row_count) * row_bytes)));

        var cur_row: u64 = start_row;
        var remaining: usize = row_count;
        var dst_off: usize = 0;
        var si = self.findShardIdx(cur_row);
        while (remaining > 0) {
            const s_start = self.shard_row_offsets[si];
            const s_end = self.shard_row_offsets[si + 1];
            const avail: usize = @intCast(s_end - cur_row);
            const take: usize = @min(remaining, avail);
            const rel_row = cur_row - s_start;
            const byte_len: usize = take * self.cols * 2;
            try idx.readSliceAt(self.shards[si], rel_row * row_bytes, dst_bf16[dst_off .. dst_off + byte_len]);
            cur_row += @as(u64, take);
            remaining -= take;
            dst_off += byte_len;
            si += 1;
        }
    }

    fn readHeadRowAsF32(
        self: *const ShardedNgramTable,
        idx: *StreamingSafetensorsIndex,
        head: usize,
        head_row: u64,
        dst_f32: []f32,
    ) !void {
        std.debug.assert(dst_f32.len == self.cols);
        var tmp_bytes: [512 * 2]u8 = undefined;
        std.debug.assert(self.cols <= 512);
        const raw = tmp_bytes[0 .. self.cols * 2];
        try self.readRowsBf16(idx, self.head_offsets[head] + head_row, 1, raw);
        for (0..self.cols) |c| {
            const bits = std.mem.readInt(u16, raw[c * 2 ..][0..2], .little);
            dst_f32[c] = config_mod.bf16ToF32(bits);
        }
    }
};

fn quantizeBf16RowsRangeToA8G64(
    src_bf16: []const u16,
    row_start: usize,
    row_end: usize,
    cols: usize,
    dst_w: []u8,
    dst_s: []u16,
    dst_b: []u16,
) void {
    const G = AFFINE_GROUP_SIZE;
    const groups = cols / G;
    for (row_start..row_end) |r| {
        const src_row = src_bf16[r * cols ..][0..cols];
        const w_row = dst_w[r * cols ..][0..cols];
        const s_row = dst_s[r * groups ..][0..groups];
        const b_row = dst_b[r * groups ..][0..groups];
        for (0..groups) |g| {
            const base = g * G;
            var vals: [G]f32 = undefined;
            var min_v: f32 = config_mod.bf16ToF32(src_row[base]);
            var max_v: f32 = min_v;
            vals[0] = min_v;
            for (1..G) |j| {
                const v = config_mod.bf16ToF32(src_row[base + j]);
                vals[j] = v;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            const span = max_v - min_v;
            const scale_raw: f32 = if (span > 0.0) span / 255.0 else 0.0;
            const s_bf16 = config_mod.f32ToBf16(scale_raw);
            const b_bf16 = config_mod.f32ToBf16(min_v);
            s_row[g] = s_bf16;
            b_row[g] = b_bf16;
            const s_f32 = config_mod.bf16ToF32(s_bf16);
            const b_f32 = config_mod.bf16ToF32(b_bf16);
            if (s_f32 > 0.0) {
                const inv_s: f32 = 1.0 / s_f32;
                for (0..G) |j| {
                    const qf = @round((vals[j] - b_f32) * inv_s);
                    w_row[base + j] = @intFromFloat(std.math.clamp(qf, 0.0, 255.0));
                }
            } else {
                @memset(w_row[base .. base + G], 0);
            }
        }
    }
}

fn quantizeBf16ChunkToA8G64(
    src_bf16: []const u16,
    rows: usize,
    cols: usize,
    dst_w: []u8,
    dst_s: []u16,
    dst_b: []u16,
) void {
    const n_threads: usize = if (rows >= 512) @min(@as(usize, 8), rows / 128) else 1;
    if (n_threads <= 1) {
        quantizeBf16RowsRangeToA8G64(src_bf16, 0, rows, cols, dst_w, dst_s, dst_b);
        return;
    }

    const Ctx = struct {
        src_bf16: []const u16,
        r0: usize,
        r1: usize,
        cols: usize,
        dst_w: []u8,
        dst_s: []u16,
        dst_b: []u16,
        fn run(c: @This()) void {
            quantizeBf16RowsRangeToA8G64(c.src_bf16, c.r0, c.r1, c.cols, c.dst_w, c.dst_s, c.dst_b);
        }
    };

    var threads: [8]?std.Thread = @splat(null);
    const per = (rows + n_threads - 1) / n_threads;
    for (1..n_threads) |ti| {
        const r0 = @min(rows, ti * per);
        const r1 = @min(rows, r0 + per);
        if (r0 < r1) {
            threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{Ctx{
                .src_bf16 = src_bf16,
                .r0 = r0,
                .r1 = r1,
                .cols = cols,
                .dst_w = dst_w,
                .dst_s = dst_s,
                .dst_b = dst_b,
            }}) catch blk: {
                quantizeBf16RowsRangeToA8G64(src_bf16, r0, r1, cols, dst_w, dst_s, dst_b);
                break :blk null;
            };
        }
    }
    quantizeBf16RowsRangeToA8G64(src_bf16, 0, @min(rows, per), cols, dst_w, dst_s, dst_b);
    for (1..n_threads) |ti| {
        if (threads[ti]) |t| t.join();
    }
}

fn convertBf16ToA8G64File(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    io: Io,
    out_file: *Io.File,
    w_out_offset: u64,
    s_out_offset: u64,
    b_out_offset: u64,
    job: A8G64FromBf16Job,
) !void {
    const cols = job.cols;
    const groups = cols / AFFINE_GROUP_SIZE;
    const chunk_rows: usize = @min(job.rows, @max(@as(usize, 1), (32 * 1024 * 1024) / (cols * 2)));

    const src_u16 = try allocator.alloc(u16, chunk_rows * cols);
    defer allocator.free(src_u16);
    const dst_w = try allocator.alloc(u8, chunk_rows * cols);
    defer allocator.free(dst_w);
    const dst_s = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_s);
    const dst_b = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_b);

    var r0: usize = 0;
    while (r0 < job.rows) {
        const rc: usize = @min(chunk_rows, job.rows - r0);
        const src_slice = src_u16[0 .. rc * cols];
        try idx.readSliceAt(job.src_bf16, @as(u64, r0) * @as(u64, cols * 2), std.mem.sliceAsBytes(src_slice));
        quantizeBf16ChunkToA8G64(src_slice, rc, cols, dst_w[0 .. rc * cols], dst_s[0 .. rc * groups], dst_b[0 .. rc * groups]);
        try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dst_w[0 .. rc * cols]);
        try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_s[0 .. rc * groups]));
        try rfrt_io.writeExactAt(out_file, io, b_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_b[0 .. rc * groups]));
        r0 += rc;
    }
}

fn convertShardedNgramToA8G64File(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    sharded: *const ShardedNgramTable,
    io: Io,
    out_file: *Io.File,
    w_out_offset: u64,
    s_out_offset: u64,
    b_out_offset: u64,
    job: A8G64FromShardedNgramJob,
) !void {
    const cols = job.cols;
    const groups = cols / AFFINE_GROUP_SIZE;
    const chunk_rows: usize = @min(job.rows, @max(@as(usize, 1), (32 * 1024 * 1024) / (cols * 2)));

    const src_u16 = try allocator.alloc(u16, chunk_rows * cols);
    defer allocator.free(src_u16);
    const dst_w = try allocator.alloc(u8, chunk_rows * cols);
    defer allocator.free(dst_w);
    const dst_s = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_s);
    const dst_b = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_b);

    var r0: usize = 0;
    while (r0 < job.rows) {
        const rc: usize = @min(chunk_rows, job.rows - r0);
        const src_slice = src_u16[0 .. rc * cols];
        try sharded.readRowsBf16(idx, job.head_offset + @as(u64, r0), rc, std.mem.sliceAsBytes(src_slice));
        quantizeBf16ChunkToA8G64(src_slice, rc, cols, dst_w[0 .. rc * cols], dst_s[0 .. rc * groups], dst_b[0 .. rc * groups]);
        try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dst_w[0 .. rc * cols]);
        try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_s[0 .. rc * groups]));
        try rfrt_io.writeExactAt(out_file, io, b_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_b[0 .. rc * groups]));
        r0 += rc;
    }
}

const DFlash2F32Job = struct {
    src_name_buf: [80]u8 = @splat(0),
    src_name_len: u8 = 0,
    numel: usize,

    fn init(src_name: []const u8, numel: usize) !DFlash2F32Job {
        if (src_name.len == 0 or src_name.len > 80) return error.CorruptTensorTable;
        var j = DFlash2F32Job{ .src_name_len = @intCast(src_name.len), .numel = numel };
        @memcpy(j.src_name_buf[0..src_name.len], src_name);
        return j;
    }

    fn srcName(self: *const DFlash2F32Job) []const u8 {
        return self.src_name_buf[0..self.src_name_len];
    }
};

const DFlash2I8Job = struct {
    src_name_buf: [80]u8 = @splat(0),
    src_name_len: u8 = 0,
    rows: usize,
    cols: usize,
    scales_entry_idx: usize,

    fn init(src_name: []const u8, rows: usize, cols: usize, scales_entry_idx: usize) !DFlash2I8Job {
        if (src_name.len == 0 or src_name.len > 80) return error.CorruptTensorTable;
        var j = DFlash2I8Job{
            .src_name_len = @intCast(src_name.len),
            .rows = rows,
            .cols = cols,
            .scales_entry_idx = scales_entry_idx,
        };
        @memcpy(j.src_name_buf[0..src_name.len], src_name);
        return j;
    }

    fn srcName(self: *const DFlash2I8Job) []const u8 {
        return self.src_name_buf[0..self.src_name_len];
    }
};

const PlanSource = union(enum) {
    direct: ShardTensorLoc,
    owned_bytes: []u8,
    hint8_from_a8g64: Hint8FromA8G64Job,
    hint8_from_bf16: Hint8FromBf16Job,
    hint8_from_bf16_fused_gate_up: Hint8FromBf16FusedGateUpJob,
    hint8_from_bf16_transposed_experts: Hint8FromBf16TransposedExpertsJob,
    a8g64_from_bf16: A8G64FromBf16Job,
    a8g64_from_sharded_ngram: A8G64FromShardedNgramJob,
    dflash2_f32: DFlash2F32Job,
    dflash2_i8: DFlash2I8Job,
    written_by_pair: void,
};

const PlannedTensor = struct {
    entry: Q4TensorEntry,
    src: PlanSource,
};

/// Reusable Metal GPU staging buffers for streaming MLX Affine-U8-G64 / BF16 -> HINT8-B256 conversion.
const GpuHint8Converter = struct {
    device: *Device,
    kernels: *const Qwen4KernelLib,
    src_w_buf: Buffer, // up to 64 MiB (u8 or bf16)
    src_s_buf: Buffer, // up to 4 MiB (bf16 scales)
    src_b_buf: Buffer, // up to 4 MiB (bf16 biases)
    dst_w_buf: Buffer, // up to 64 MiB (i8 rotated)
    dst_s_buf: Buffer, // up to 4 MiB (f32 block-major scales)

    fn init(device: *Device, kernels: *const Qwen4KernelLib) !GpuHint8Converter {
        var sw = try device.allocShared(GPU_CHUNK_MAX_BYTES);
        errdefer sw.deinit();
        var ss = try device.allocShared(4 * 1024 * 1024);
        errdefer ss.deinit();
        var sb = try device.allocShared(4 * 1024 * 1024);
        errdefer sb.deinit();
        var dw = try device.allocShared(GPU_CHUNK_MAX_BYTES);
        errdefer dw.deinit();
        const ds = try device.allocShared(4 * 1024 * 1024);
        return .{
            .device = device,
            .kernels = kernels,
            .src_w_buf = sw,
            .src_s_buf = ss,
            .src_b_buf = sb,
            .dst_w_buf = dw,
            .dst_s_buf = ds,
        };
    }

    fn deinit(self: *GpuHint8Converter) void {
        self.dst_s_buf.deinit();
        self.dst_w_buf.deinit();
        self.src_b_buf.deinit();
        self.src_s_buf.deinit();
        self.src_w_buf.deinit();
    }

    fn convertA8G64ToFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromA8G64Job,
    ) !void {
        const cols = job.cols;
        const groups = cols / AFFINE_GROUP_SIZE;
        const sw_bytes = try self.src_w_buf.asBytesMut();
        const ss_bytes = try self.src_s_buf.asBytesMut();
        const sb_bytes = try self.src_b_buf.asBytesMut();
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        const total_rows = job.num_experts * job.rows_per_expert;
        const max_r_by_w: usize = @max(@as(usize, 1), GPU_CHUNK_MAX_BYTES / cols);
        const max_r_by_sb: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / (groups * 2));
        const max_r_by_ds: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / 4);
        const chunk_r: usize = @min(total_rows, @min(max_r_by_w, @min(max_r_by_sb, max_r_by_ds)));

        var r0: usize = 0;
        while (r0 < total_rows) {
            const rc: usize = @min(chunk_r, total_rows - r0);
            const w_len = rc * cols;
            const sb_len = rc * groups * 2;
            const ds_len = rc * 4;

            try idx.readSliceAt(job.src_w, @as(u64, r0) * @as(u64, cols), sw_bytes[0..w_len]);
            try idx.readSliceAt(job.src_s, @as(u64, r0) * @as(u64, groups * 2), ss_bytes[0..sb_len]);
            try idx.readSliceAt(job.src_b, @as(u64, r0) * @as(u64, groups * 2), sb_bytes[0..sb_len]);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeConvertA8G64ToHint8(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.src_s_buf),
                    BufferSlice.whole(&self.src_b_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    1,
                    rc,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_hint8_pc");

            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * 4, ds_bytes[0..ds_len]);
            r0 += rc;
        }
    }

    fn convertBf16ToFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromBf16Job,
    ) !void {
        const cols = job.cols;
        const sw_bytes = try self.src_w_buf.asBytesMut();
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        const total_rows = job.num_experts * job.rows_per_expert;
        const max_r_by_in: usize = @max(@as(usize, 1), GPU_CHUNK_MAX_BYTES / (cols * 2));
        const max_r_by_ds: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / 4);
        const chunk_r: usize = @min(total_rows, @min(max_r_by_in, max_r_by_ds));

        var r0: usize = 0;
        while (r0 < total_rows) {
            const rc: usize = @min(chunk_r, total_rows - r0);
            const in_len = rc * cols * 2;
            const w_len = rc * cols;
            const ds_len = rc * 4;

            try idx.readSliceAt(job.src_bf16, @as(u64, r0) * @as(u64, cols * 2), sw_bytes[0..in_len]);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeConvertBf16ToHint8(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    1,
                    rc,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_bf16_hint8_pc");

            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * 4, ds_bytes[0..ds_len]);
            r0 += rc;
        }
    }

    fn convertFusedGateUpBf16ToFile(
        self: *GpuHint8Converter,
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        gate_w_off: u64,
        gate_s_off: u64,
        up_w_off: u64,
        up_s_off: u64,
        job: Hint8FromBf16FusedGateUpJob,
    ) !void {
        const moe_ff = job.moe_ff;
        const d = job.d;
        const one_exp_elems = moe_ff * d;
        const one_exp_bf16_bytes = one_exp_elems * 2;
        const max_e_by_in: usize = @max(@as(usize, 1), @min(@as(usize, 32 * 1024 * 1024), GPU_CHUNK_MAX_BYTES) / one_exp_bf16_bytes);
        const max_e_by_ds: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / (moe_ff * 4));
        const chunk_e: usize = @min(job.num_experts, @min(max_e_by_in, max_e_by_ds));

        const raw_e = try allocator.alloc(u16, 2 * one_exp_elems);
        defer allocator.free(raw_e);
        const up_host = try allocator.alloc(u16, chunk_e * one_exp_elems);
        defer allocator.free(up_host);

        const sw_bytes = try self.src_w_buf.asBytesMut();
        const sw_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sw_bytes));
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        var e0: usize = 0;
        while (e0 < job.num_experts) {
            const ec: usize = @min(chunk_e, job.num_experts - e0);
            const rc = ec * moe_ff;
            const w_len = rc * d;
            const ds_len = rc * 4;

            for (0..ec) |ei| {
                const exp_abs = e0 + ei;
                try idx.readSliceAt(
                    job.src_bf16,
                    @as(u64, exp_abs) * @as(u64, 2 * one_exp_bf16_bytes),
                    std.mem.sliceAsBytes(raw_e),
                );
                const g_dst = sw_u16[ei * one_exp_elems ..][0..one_exp_elems];
                const u_dst = up_host[ei * one_exp_elems ..][0..one_exp_elems];
                switch (job.layout) {
                    .e_2ff_d => {
                        @memcpy(g_dst, raw_e[0..one_exp_elems]);
                        @memcpy(u_dst, raw_e[one_exp_elems .. 2 * one_exp_elems]);
                    },
                    .e_d_2ff => {
                        const stride = 2 * moe_ff;
                        for (0..d) |c| {
                            const src_row = raw_e[c * stride ..][0..stride];
                            for (0..moe_ff) |r| {
                                g_dst[r * d + c] = src_row[r];
                                u_dst[r * d + c] = src_row[moe_ff + r];
                            }
                        }
                    },
                }
            }

            // 1. Convert gate slice on Metal GPU
            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try self.kernels.encodeConvertBf16ToHint8(
                        &enc,
                        BufferSlice.whole(&self.src_w_buf),
                        BufferSlice.whole(&self.dst_w_buf),
                        BufferSlice.whole(&self.dst_s_buf),
                        1,
                        rc,
                        d,
                    );
                }
                _ = try cmd.commitAndWait(null, "qwen4_convert_bf16_fused_gate_hint8_pc");
                try rfrt_io.writeExactAt(out_file, io, gate_w_off + @as(u64, e0) * @as(u64, one_exp_elems), dw_bytes[0..w_len]);
                try rfrt_io.writeExactAt(out_file, io, gate_s_off + @as(u64, e0) * @as(u64, moe_ff * 4), ds_bytes[0..ds_len]);
            }

            // 2. Convert up slice on Metal GPU
            @memcpy(sw_u16[0 .. ec * one_exp_elems], up_host[0 .. ec * one_exp_elems]);
            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try self.kernels.encodeConvertBf16ToHint8(
                        &enc,
                        BufferSlice.whole(&self.src_w_buf),
                        BufferSlice.whole(&self.dst_w_buf),
                        BufferSlice.whole(&self.dst_s_buf),
                        1,
                        rc,
                        d,
                    );
                }
                _ = try cmd.commitAndWait(null, "qwen4_convert_bf16_fused_up_hint8_pc");
                try rfrt_io.writeExactAt(out_file, io, up_w_off + @as(u64, e0) * @as(u64, one_exp_elems), dw_bytes[0..w_len]);
                try rfrt_io.writeExactAt(out_file, io, up_s_off + @as(u64, e0) * @as(u64, moe_ff * 4), ds_bytes[0..ds_len]);
            }

            e0 += ec;
        }
    }

    fn convertTransposedExpertsBf16ToFile(
        self: *GpuHint8Converter,
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromBf16TransposedExpertsJob,
    ) !void {
        const rows = job.rows_per_expert;
        const cols = job.cols;
        const one_exp_elems = rows * cols;
        const one_exp_bf16_bytes = one_exp_elems * 2;
        const max_e_by_in: usize = @max(@as(usize, 1), @min(@as(usize, 32 * 1024 * 1024), GPU_CHUNK_MAX_BYTES) / one_exp_bf16_bytes);
        const max_e_by_ds: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / (rows * 4));
        const chunk_e: usize = @min(job.num_experts, @min(max_e_by_in, max_e_by_ds));

        const raw_e = try allocator.alloc(u16, one_exp_elems);
        defer allocator.free(raw_e);

        const sw_bytes = try self.src_w_buf.asBytesMut();
        const sw_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sw_bytes));
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        var e0: usize = 0;
        while (e0 < job.num_experts) {
            const ec: usize = @min(chunk_e, job.num_experts - e0);
            const rc = ec * rows;
            const w_len = rc * cols;
            const ds_len = rc * 4;

            for (0..ec) |ei| {
                const exp_abs = e0 + ei;
                try idx.readSliceAt(
                    job.src_bf16,
                    @as(u64, exp_abs) * @as(u64, one_exp_bf16_bytes),
                    std.mem.sliceAsBytes(raw_e),
                );
                const dst = sw_u16[ei * one_exp_elems ..][0..one_exp_elems];
                for (0..cols) |c| {
                    const src_row = raw_e[c * rows ..][0..rows];
                    for (0..rows) |r| {
                        dst[r * cols + c] = src_row[r];
                    }
                }
            }

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeConvertBf16ToHint8(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    1,
                    rc,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_bf16_transposed_exp_hint8_pc");
            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, e0) * @as(u64, one_exp_elems), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, e0) * @as(u64, rows * 4), ds_bytes[0..ds_len]);

            e0 += ec;
        }
    }
};

fn probeShouldFoldOne(allocator: std.mem.Allocator, idx: *StreamingSafetensorsIndex, name: []const u8) !bool {
    const loc = idx.get(name) orelse return false;
    const raw = try idx.readAlloc(loc);
    defer allocator.free(raw);
    var sum: f64 = 0.0;
    var count: usize = 0;
    switch (loc.dtype) {
        .bf16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            count = u16s.len;
            for (u16s) |b| sum += config_mod.bf16ToF32(b);
        },
        .f32 => {
            const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
            count = f32s.len;
            for (f32s) |v| sum += v;
        },
        .f16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            count = u16s.len;
            for (u16s) |bits| {
                const h: f16 = @bitCast(bits);
                sum += @as(f32, @floatCast(h));
            }
        },
        else => return false,
    }
    if (count == 0) return false;
    return (sum / @as(f64, @floatFromInt(count))) < 0.5;
}

/// Metal GPU-accelerated streaming conversion of an MLX 8-bit or BF16 `Qwen4-35B-A3B` directory
/// into a single unified pure 8-bit HINT8-PC `.rfrt` v1 file (`arch_tag = "qwen4-moe"`).
pub fn convertMlxDirToRfrt(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_rfrt_path: []const u8,
    dflash2_dir: ?[]const u8,
) !ConvertReport {
    return convertMlxDirToRfrtWithOpts(allocator, device, dir, io, src_dir, out_rfrt_path, .{
        .dflash2_dir = dflash2_dir,
    });
}

/// Streaming conversion of a `Qwen4-MoE` source directory (BF16 or MLX Affine-U8-G64) into a
/// canonical pure 8-bit HINT8-PC `.rfrt` v1 checkpoint, with optional layer-by-layer Hessian-guided
/// GPTQ rounding (`opts.use_gptq`) in pure Zig + Metal 4.
pub fn convertMlxDirToRfrtWithOpts(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_rfrt_path: []const u8,
    opts: ConvertOptions,
) !ConvertReport {
    const t0 = Io.Clock.awake.now(io);
    const dflash2_dir = opts.dflash2_dir;

    var cfg = try Qwen4Config.parseFromDir(allocator, dir, io, src_dir);
    defer cfg.deinit();

    var idx = try StreamingSafetensorsIndex.openMlxDir(allocator, dir, io, src_dir);
    defer idx.deinit();

    const lm_pfx: []const u8 = if (idx.get("model.language_model.embed_tokens.weight") != null)
        "model.language_model"
    else
        "model";
    const vis_pfx: []const u8 = if (idx.get("model.visual.patch_embed.proj.weight") != null)
        "model.visual"
    else
        "model.vision_tower";

    var probe_buf: [192]u8 = undefined;
    const want_mtp = opts.include_mtp orelse (dflash2_dir == null);
    const has_mtp_weights = want_mtp and (idx.get("mtp.fc_hidden.weight") != null);
    cfg.has_mtp = has_mtp_weights;
    const has_vision_weights = idx.get(std.fmt.bufPrint(&probe_buf, "{s}.patch_embed.proj.weight", .{vis_pfx}) catch unreachable) != null;
    cfg.has_vision = has_vision_weights;
    const ple_probe = std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.ple.key_proj.weight", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
    const has_ple_weights = cfg.has_ple and (idx.get(ple_probe) != null);
    cfg.has_ple = has_ple_weights;

    var sharded_ngram_opt: ?ShardedNgramTable = null;
    defer if (sharded_ngram_opt) |*sn| sn.deinit();
    if (cfg.has_ple) {
        const ple_sp_init = std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.ple", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
        sharded_ngram_opt = try ShardedNgramTable.tryInit(allocator, &idx, &cfg, ple_sp_init);
    }

    var fold_flags = NormFoldFlags{};
    fold_flags.hc_norm = try probeShouldFoldOne(
        allocator,
        &idx,
        std.fmt.bufPrint(&probe_buf, "{s}.layers.0.attn_hyper_connection.hc_norm.weight", .{lm_pfx}) catch unreachable,
    );
    for (0..cfg.num_hidden_layers) |li| {
        if (cfg.layer_types[li] == .full_attention) {
            fold_flags.qk_norm = try probeShouldFoldOne(
                allocator,
                &idx,
                std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.self_attn.q_norm.weight", .{ lm_pfx, li }) catch unreachable,
            );
            fold_flags.idx_norm = try probeShouldFoldOne(
                allocator,
                &idx,
                std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.self_attn.indexer.q_layernorm.weight", .{ lm_pfx, li }) catch unreachable,
            );
            break;
        }
    }
    if (cfg.has_ple) {
        fold_flags.ple_norm = try probeShouldFoldOne(
            allocator,
            &idx,
            std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.ple.norm_key.weight", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable,
        );
    }
    if (has_mtp_weights) {
        const mtp_probe = if (idx.get("mtp.pre_fc_norm_embedding.weight") != null)
            "mtp.pre_fc_norm_embedding.weight"
        else if (idx.get("mtp.layers.0.attn_hyper_connection.hc_norm.weight") != null)
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight"
        else
            "mtp.layers.0.self_attn.q_norm.weight";
        fold_flags.mtp_norm = fold_flags.hc_norm or try probeShouldFoldOne(allocator, &idx, mtp_probe);
        fold_flags.mtp_qk_norm = fold_flags.qk_norm or (if (idx.get("mtp.layers.0.self_attn.q_norm.weight") != null)
            try probeShouldFoldOne(allocator, &idx, "mtp.layers.0.self_attn.q_norm.weight")
        else
            fold_flags.mtp_norm);
        const mtp_idx_probe = if (idx.get("mtp.layers.0.self_attn.indexer.q_layernorm.weight") != null)
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight"
        else
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight";
        fold_flags.mtp_idx_norm = fold_flags.idx_norm or try probeShouldFoldOne(allocator, &idx, mtp_idx_probe);
    }
    const mtp_fold_one = fold_flags.mtp_norm;
    if (opts.log_progress) {
        std.debug.print(
            "  [convert-qwen4] lm_pfx={s} vis_pfx={s} sharded_ngram={} ple={} mtp={} vision={} fold(hc={},qk={},idx={},ple={},mtp={},mtp_qk={},mtp_idx={}) stop_tokens={any}\n",
            .{
                lm_pfx,
                vis_pfx,
                sharded_ngram_opt != null,
                cfg.has_ple,
                cfg.has_mtp,
                cfg.has_vision,
                fold_flags.hc_norm,
                fold_flags.qk_norm,
                fold_flags.idx_norm,
                fold_flags.ple_norm,
                fold_flags.mtp_norm,
                fold_flags.mtp_qk_norm,
                fold_flags.mtp_idx_norm,
                cfg.stop_token_ids[0..cfg.stop_token_count],
            },
        );
    }

    var df_cfg_opt: ?qwen38.dflash2.DFlash2Config = null;
    var df_cfg_json_opt: ?[]u8 = null;
    errdefer if (df_cfg_json_opt) |b| allocator.free(b);
    var df_st_opt: ?StreamingSafetensors = null;
    defer if (df_st_opt) |*st| st.deinit();

    if (dflash2_dir) |df_dir| {
        const df_cfg_path = try std.fs.path.join(allocator, &.{ df_dir, "config.json" });
        defer allocator.free(df_cfg_path);
        const df_cfg_bytes = try dir.readFileAlloc(io, df_cfg_path, allocator, .limited(4 * 1024 * 1024));
        errdefer allocator.free(df_cfg_bytes);
        const df_cfg = try qwen38.dflash2.DFlash2Config.parseFromConfigJson(allocator, df_cfg_bytes);
        if (df_cfg.hidden_size != cfg.hidden_size or df_cfg.vocab_size != cfg.vocab_size) {
            return error.TensorShapeMismatch;
        }
        for (df_cfg.targetLayers()) |tid| {
            if (tid >= cfg.num_hidden_layers) return error.TensorShapeMismatch;
        }
        var df_st = try StreamingSafetensors.openDirPath(allocator, io, df_dir);
        errdefer df_st.deinit();
        if (df_st.locs.len != df_cfg.expectedTensorCount()) return error.TensorCountMismatch;
        df_cfg_opt = df_cfg;
        df_cfg_json_opt = df_cfg_bytes;
        df_st_opt = df_st;
        cfg.has_dflash2 = true;
    } else {
        cfg.has_dflash2 = false;
    }

    var plan: std.ArrayList(PlannedTensor) = .empty;
    defer {
        for (plan.items) |it| {
            switch (it.src) {
                .owned_bytes => |b| allocator.free(b),
                else => {},
            }
        }
        plan.deinit(allocator);
    }

    const Planner = struct {
        alloc: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        plan: *std.ArrayList(PlannedTensor),

        fn addDirect(
            self: *@This(),
            dst_name: []const u8,
            src_name: []const u8,
            dtype: Q4DType,
            res: Q4Residency,
            dims: []const usize,
        ) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: u64 = 1;
            for (dims) |d| numel = std.math.mul(u64, numel, @as(u64, d)) catch return error.ByteSizeOverflow;
            const expected_bytes = try dtype.tensorByteLen(numel);
            if (loc.byte_len != expected_bytes) return error.TensorShapeMismatch;
            const entry = try Q4TensorEntry.init(dst_name, dtype, res, dims, 0, loc.byte_len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .direct = loc } });
        }

        fn addBf16DirectOrCast(
            self: *@This(),
            dst_name: []const u8,
            src_name: []const u8,
            res: Q4Residency,
            dims: []const usize,
        ) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: u64 = 1;
            for (dims) |d| numel = std.math.mul(u64, numel, @as(u64, d)) catch return error.ByteSizeOverflow;
            if (loc.dtype == .bf16) {
                if (loc.byte_len != numel * 2) return error.TensorShapeMismatch;
                const entry = try Q4TensorEntry.init(dst_name, .bf16, res, dims, 0, loc.byte_len);
                try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .direct = loc } });
                return;
            }
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, @intCast(numel * 2));
            errdefer self.alloc.free(out_bytes);
            const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_bytes));
            switch (loc.dtype) {
                .f32 => {
                    const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                    for (f32s, 0..) |v, i| out_u16[i] = config_mod.f32ToBf16(v);
                },
                .f16 => {
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                    for (u16s, 0..) |bits, i| {
                        const h: f16 = @bitCast(bits);
                        out_u16[i] = config_mod.f32ToBf16(@floatCast(h));
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, res, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addAffine(
            self: *@This(),
            dst_prefix: []const u8,
            src_prefix: []const u8,
            res: Q4Residency,
            rows: usize,
            cols: usize,
        ) !void {
            const groups = cols / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [192]u8 = undefined;
            const w_src = std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable;
            const w_loc = self.idx.get(w_src) orelse return error.MissingTensor;
            if (w_loc.dtype == .bf16) {
                const w_bytes: u64 = @as(u64, rows) * @as(u64, cols);
                const sb_bytes: u64 = @as(u64, rows) * @as(u64, groups) * 2;
                if (w_loc.byte_len != w_bytes * 2) return error.TensorShapeMismatch;
                const s_idx = self.plan.items.len + 1;
                const b_idx = self.plan.items.len + 2;
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable, .u8, res, &.{ rows, cols }, 0, w_bytes),
                    .src = .{ .a8g64_from_bf16 = .{
                        .src_bf16 = w_loc,
                        .rows = rows,
                        .cols = cols,
                        .scales_entry_idx = s_idx,
                        .biases_entry_idx = b_idx,
                    } },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable, .bf16, res, &.{ rows, groups }, 0, sb_bytes),
                    .src = .written_by_pair,
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable, .bf16, res, &.{ rows, groups }, 0, sb_bytes),
                    .src = .written_by_pair,
                });
                return;
            }
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable,
                w_src,
                .u8,
                res,
                &.{ rows, cols },
            );
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable,
                .bf16,
                res,
                &.{ rows, groups },
            );
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable,
                .bf16,
                res,
                &.{ rows, groups },
            );
        }

        fn addAffineFromShardedNgram(
            self: *@This(),
            dst_prefix: []const u8,
            head_offset: u64,
            rows: usize,
            cols: usize,
        ) !void {
            const groups = cols / AFFINE_GROUP_SIZE;
            const w_bytes: u64 = @as(u64, rows) * @as(u64, cols);
            const sb_bytes: u64 = @as(u64, rows) * @as(u64, groups) * 2;
            var db: [128]u8 = undefined;
            const s_idx = self.plan.items.len + 1;
            const b_idx = self.plan.items.len + 2;
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable, .u8, .host_mmap, &.{ rows, cols }, 0, w_bytes),
                .src = .{ .a8g64_from_sharded_ngram = .{
                    .head_offset = head_offset,
                    .rows = rows,
                    .cols = cols,
                    .scales_entry_idx = s_idx,
                    .biases_entry_idx = b_idx,
                } },
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable, .bf16, .host_mmap, &.{ rows, groups }, 0, sb_bytes),
                .src = .written_by_pair,
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable, .bf16, .host_mmap, &.{ rows, groups }, 0, sb_bytes),
                .src = .written_by_pair,
            });
        }

        /// Plans GPU-streaming conversion of a dense (`num_experts = 1`) or MoE (`num_experts = E`)
        /// affine-g64 or BF16 linear projection into HINT8-PC (`i8` weights + 1 per-channel `f32` scale/row).
        fn addHint8(
            self: *@This(),
            dst_prefix: []const u8,
            src_prefix: []const u8,
            num_experts: usize,
            rows_per_expert: usize,
            cols: usize,
        ) !void {
            const total_rows = num_experts * rows_per_expert;
            const groups = cols / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            const w_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const w_bytes: u64 = @as(u64, total_rows) * @as(u64, cols);
            const s_bytes: u64 = @as(u64, total_rows) * 4;

            const w_entry = try Q4TensorEntry.init(
                std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable,
                .i8,
                .gpu,
                &.{ total_rows, cols },
                0,
                w_bytes,
            );
            const s_entry = if (num_experts == 1)
                try Q4TensorEntry.init(
                    std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                    .f32,
                    .gpu,
                    &.{rows_per_expert},
                    0,
                    s_bytes,
                )
            else
                try Q4TensorEntry.init(
                    std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                    .f32,
                    .gpu,
                    &.{ num_experts, rows_per_expert },
                    0,
                    s_bytes,
                );

            const scales_idx = self.plan.items.len + 1;
            if (w_loc.dtype == .bf16) {
                if (w_loc.byte_len != w_bytes * 2) return error.TensorShapeMismatch;
                try self.plan.append(self.alloc, .{
                    .entry = w_entry,
                    .src = .{ .hint8_from_bf16 = .{
                        .src_bf16 = w_loc,
                        .num_experts = num_experts,
                        .rows_per_expert = rows_per_expert,
                        .cols = cols,
                        .scales_entry_idx = scales_idx,
                    } },
                });
            } else {
                const s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                if (w_loc.byte_len != w_bytes) return error.TensorShapeMismatch;
                if (s_loc.byte_len != @as(u64, total_rows) * @as(u64, groups) * 2) return error.TensorShapeMismatch;
                if (b_loc.byte_len != @as(u64, total_rows) * @as(u64, groups) * 2) return error.TensorShapeMismatch;
                try self.plan.append(self.alloc, .{
                    .entry = w_entry,
                    .src = .{ .hint8_from_a8g64 = .{
                        .src_w = w_loc,
                        .src_s = s_loc,
                        .src_b = b_loc,
                        .num_experts = num_experts,
                        .rows_per_expert = rows_per_expert,
                        .cols = cols,
                        .scales_entry_idx = scales_idx,
                    } },
                });
            }
            try self.plan.append(self.alloc, .{
                .entry = s_entry,
                .src = .written_by_pair,
            });
        }

        fn addNormBf16(self: *@This(), dst_name: []const u8, src_name: []const u8, len: usize, fold_one: bool) !void {
            if (!fold_one) {
                return self.addBf16DirectOrCast(dst_name, src_name, .gpu, &.{len});
            }
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            if (loc.byte_len != len * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, len * 2);
            errdefer self.alloc.free(out_bytes);
            const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_bytes));
            switch (loc.dtype) {
                .bf16 => {
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                    for (u16s, 0..) |b, i| out_u16[i] = config_mod.f32ToBf16(1.0 + config_mod.bf16ToF32(b));
                },
                .f32 => {
                    const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                    for (f32s, 0..) |v, i| out_u16[i] = config_mod.f32ToBf16(1.0 + v);
                },
                .f16 => {
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                    for (u16s, 0..) |bits, i| {
                        const h: f16 = @bitCast(bits);
                        out_u16[i] = config_mod.f32ToBf16(1.0 + @as(f32, @floatCast(h)));
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, .gpu, &.{len}, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addSharedExpertGateBf16(self: *@This(), dst_name: []const u8, src_prefix: []const u8, cols: usize) !void {
            var sb: [192]u8 = undefined;
            const w_name = std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable;
            const w_loc = self.idx.get(w_name) orelse return error.MissingTensor;
            if (w_loc.dtype == .bf16 or w_loc.dtype == .f32 or w_loc.dtype == .f16) {
                return self.addBf16DirectOrCast(dst_name, w_name, .gpu, &.{cols});
            }
            const s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const w_bytes = try self.idx.readAlloc(w_loc);
            defer self.alloc.free(w_bytes);
            const s_bytes = try self.idx.readAlloc(s_loc);
            defer self.alloc.free(s_bytes);
            const b_bytes = try self.idx.readAlloc(b_loc);
            defer self.alloc.free(b_bytes);

            const s_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, s_bytes));
            const b_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b_bytes));
            const out_bytes = try self.alloc.alloc(u8, cols * 2);
            errdefer self.alloc.free(out_bytes);
            const groups = cols / AFFINE_GROUP_SIZE;
            for (0..groups) |g| {
                const s = config_mod.bf16ToF32(s_u16[g]);
                const b = config_mod.bf16ToF32(b_u16[g]);
                for (0..AFFINE_GROUP_SIZE) |j| {
                    const idx_col = g * AFFINE_GROUP_SIZE + j;
                    const bv = config_mod.f32ToBf16(@as(f32, @floatFromInt(w_bytes[idx_col])) * s + b);
                    std.mem.writeInt(u16, out_bytes[idx_col * 2 ..][0..2], bv, .little);
                }
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, .gpu, &.{cols}, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addHc(self: *@This(), dst_prefix: []const u8, src_prefix: []const u8, c: *const Qwen4Config, use_combine: bool, fold_norm: bool) !void {
            const hc_dim = c.hcDim();
            const lr = c.hc_lowrank;
            const groups = hc_dim / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            try self.addNormBf16(
                std.fmt.bufPrint(&db, "{s}.hc_norm", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.hc_norm.weight", .{src_prefix}) catch unreachable,
                hc_dim,
                fold_norm,
            );

            const inject_name = std.fmt.bufPrint(&sb, "{s}.block_inject_weight.weight", .{src_prefix}) catch unreachable;
            if (use_combine and self.idx.get(inject_name) != null) {
                // Separate `block_inject_weight.weight` (BF16) + `input_mix_weight_down` -> merge & quantize to HINT8-B256!
                const inj_loc = self.idx.get(inject_name).?;
                const down_w_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.weight", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const total_rows = lr + c.hc_count;
                const merged_f32 = try self.alloc.alloc(f32, total_rows * hc_dim);
                defer self.alloc.free(merged_f32);

                if (down_w_loc.dtype == .bf16) {
                    if (down_w_loc.byte_len != lr * hc_dim * 2) return error.TensorShapeMismatch;
                    const dw_raw = try self.idx.readAlloc(down_w_loc);
                    defer self.alloc.free(dw_raw);
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, dw_raw));
                    for (0..lr * hc_dim) |i| merged_f32[i] = config_mod.bf16ToF32(u16s[i]);
                } else {
                    const down_s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                    const down_b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                    const dw_raw = try self.idx.readAlloc(down_w_loc);
                    defer self.alloc.free(dw_raw);
                    const ds_raw = try self.idx.readAlloc(down_s_loc);
                    defer self.alloc.free(ds_raw);
                    const db_raw = try self.idx.readAlloc(down_b_loc);
                    defer self.alloc.free(db_raw);
                    const ds_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, ds_raw));
                    const db_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, db_raw));
                    for (0..lr) |r| {
                        for (0..groups) |g| {
                            const s = config_mod.bf16ToF32(ds_u16[r * groups + g]);
                            const b = config_mod.bf16ToF32(db_u16[r * groups + g]);
                            const base = r * hc_dim + g * AFFINE_GROUP_SIZE;
                            for (0..AFFINE_GROUP_SIZE) |j| {
                                merged_f32[base + j] = @as(f32, @floatFromInt(dw_raw[base + j])) * s + b;
                            }
                        }
                    }
                }
                const inj_elems = c.hc_count * hc_dim;
                if (inj_loc.byte_len != inj_elems * inj_loc.dtype.byteSize()) return error.TensorShapeMismatch;
                const inj_raw = try self.idx.readAlloc(inj_loc);
                defer self.alloc.free(inj_raw);
                const inj_dst = merged_f32[lr * hc_dim ..][0..inj_elems];
                switch (inj_loc.dtype) {
                    .bf16 => {
                        const inj_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, inj_raw));
                        for (0..inj_elems) |i| inj_dst[i] = config_mod.bf16ToF32(inj_u16[i]);
                    },
                    .f32 => @memcpy(std.mem.sliceAsBytes(inj_dst), inj_raw),
                    .f16 => {
                        const inj_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, inj_raw));
                        for (0..inj_elems) |i| {
                            const h: f16 = @bitCast(inj_u16[i]);
                            inj_dst[i] = @floatCast(h);
                        }
                    },
                    else => return error.UnsupportedDType,
                }

                var h8 = try config_mod.Hint8HostMatrix.quantizeFromF32(self.alloc, merged_f32, 1, total_rows, hc_dim);
                errdefer h8.deinit(self.alloc);
                const w_owned = try self.alloc.dupe(u8, std.mem.sliceAsBytes(h8.weight));
                errdefer self.alloc.free(w_owned);
                const s_owned = try self.alloc.dupe(u8, std.mem.sliceAsBytes(h8.scales));
                errdefer self.alloc.free(s_owned);
                h8.deinit(self.alloc);

                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.weight", .{dst_prefix}) catch unreachable, .i8, .gpu, &.{ total_rows, hc_dim }, 0, w_owned.len),
                    .src = .{ .owned_bytes = w_owned },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.scales", .{dst_prefix}) catch unreachable, .f32, .gpu, &.{total_rows}, 0, s_owned.len),
                    .src = .{ .owned_bytes = s_owned },
                });
            } else {
                const down_rows = lr + (if (use_combine) c.hc_count else 0);
                try self.addHint8(
                    std.fmt.bufPrint(&db, "{s}.down", .{dst_prefix}) catch unreachable,
                    std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down", .{src_prefix}) catch unreachable,
                    1,
                    down_rows,
                    hc_dim,
                );
            }

            try self.addHint8(
                std.fmt.bufPrint(&db, "{s}.up", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.input_mix_weight_up", .{src_prefix}) catch unreachable,
                1,
                hc_dim,
                lr,
            );
        }

        fn addRoutedExperts(
            self: *@This(),
            dst_pfx: []const u8,
            src_pfx: []const u8,
            c: *const Qwen4Config,
        ) !void {
            const d = c.hidden_size;
            const n_exp = c.num_experts;
            const moe_ff = c.moe_intermediate_size;
            var db: [128]u8 = undefined;
            var sb: [192]u8 = undefined;

            const switch_gate_name = std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.gate_proj.weight", .{src_pfx}) catch unreachable;
            if (self.idx.get(switch_gate_name) != null) {
                try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.exp_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.gate_proj", .{src_pfx}) catch unreachable, n_exp, moe_ff, d);
                try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.exp_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.up_proj", .{src_pfx}) catch unreachable, n_exp, moe_ff, d);
                try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.exp_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.down_proj", .{src_pfx}) catch unreachable, n_exp, d, moe_ff);
                return;
            }

            // Official HF BF16 fused stacked experts: `mlp.experts.gate_up_proj` + `mlp.experts.down_proj`
            const gu_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.mlp.experts.gate_up_proj", .{src_pfx}) catch unreachable) orelse return error.MissingTensor;
            const dn_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.mlp.experts.down_proj", .{src_pfx}) catch unreachable) orelse return error.MissingTensor;
            if (gu_loc.dtype != .bf16 or dn_loc.dtype != .bf16) return error.UnsupportedDType;
            if (gu_loc.rank != 3 or dn_loc.rank != 3) return error.TensorShapeMismatch;
            if (gu_loc.dims[0] != n_exp or dn_loc.dims[0] != n_exp) return error.TensorShapeMismatch;

            const gu_layout: ExpertFusedLayout = if (gu_loc.dims[1] == 2 * moe_ff and gu_loc.dims[2] == d)
                .e_2ff_d
            else if (gu_loc.dims[1] == d and gu_loc.dims[2] == 2 * moe_ff)
                .e_d_2ff
            else
                return error.TensorShapeMismatch;

            const gu_expected_bytes: u64 = @as(u64, n_exp) * @as(u64, 2 * moe_ff) * @as(u64, d) * 2;
            if (gu_loc.byte_len != gu_expected_bytes) return error.TensorShapeMismatch;

            const w_gu_bytes: u64 = @as(u64, n_exp) * @as(u64, moe_ff) * @as(u64, d);
            const s_gu_bytes: u64 = @as(u64, n_exp) * @as(u64, moe_ff) * 4;
            const gs_idx = self.plan.items.len + 1;
            const uw_idx = self.plan.items.len + 2;
            const us_idx = self.plan.items.len + 3;

            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_gate.weight", .{dst_pfx}) catch unreachable, .i8, .gpu, &.{ n_exp * moe_ff, d }, 0, w_gu_bytes),
                .src = .{ .hint8_from_bf16_fused_gate_up = .{
                    .src_bf16 = gu_loc,
                    .layout = gu_layout,
                    .num_experts = n_exp,
                    .moe_ff = moe_ff,
                    .d = d,
                    .gate_scales_entry_idx = gs_idx,
                    .up_weight_entry_idx = uw_idx,
                    .up_scales_entry_idx = us_idx,
                } },
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_gate.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, moe_ff }, 0, s_gu_bytes),
                .src = .written_by_pair,
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_up.weight", .{dst_pfx}) catch unreachable, .i8, .gpu, &.{ n_exp * moe_ff, d }, 0, w_gu_bytes),
                .src = .written_by_pair,
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_up.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, moe_ff }, 0, s_gu_bytes),
                .src = .written_by_pair,
            });

            // `experts.down_proj`: `[E, D, moe_ff]` (direct) or `[E, moe_ff, D]` (transposed)
            const w_dn_bytes: u64 = @as(u64, n_exp) * @as(u64, d) * @as(u64, moe_ff);
            const s_dn_bytes: u64 = @as(u64, n_exp) * @as(u64, d) * 4;
            if (dn_loc.byte_len != w_dn_bytes * 2) return error.TensorShapeMismatch;
            const dn_scales_idx = self.plan.items.len + 1;
            const dn_w_entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_down.weight", .{dst_pfx}) catch unreachable, .i8, .gpu, &.{ n_exp * d, moe_ff }, 0, w_dn_bytes);
            const dn_s_entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_down.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, d }, 0, s_dn_bytes);

            if (dn_loc.dims[1] == d and dn_loc.dims[2] == moe_ff) {
                try self.plan.append(self.alloc, .{
                    .entry = dn_w_entry,
                    .src = .{ .hint8_from_bf16 = .{
                        .src_bf16 = dn_loc,
                        .num_experts = n_exp,
                        .rows_per_expert = d,
                        .cols = moe_ff,
                        .scales_entry_idx = dn_scales_idx,
                    } },
                });
            } else if (dn_loc.dims[1] == moe_ff and dn_loc.dims[2] == d) {
                try self.plan.append(self.alloc, .{
                    .entry = dn_w_entry,
                    .src = .{ .hint8_from_bf16_transposed_experts = .{
                        .src_bf16 = dn_loc,
                        .num_experts = n_exp,
                        .rows_per_expert = d,
                        .cols = moe_ff,
                        .scales_entry_idx = dn_scales_idx,
                    } },
                });
            } else {
                return error.TensorShapeMismatch;
            }
            try self.plan.append(self.alloc, .{
                .entry = dn_s_entry,
                .src = .written_by_pair,
            });
        }

        fn addLayer(self: *@This(), dst_pfx: []const u8, src_pfx: []const u8, c: *const Qwen4Config, lt: config_mod.LayerType, fold_hc: bool, fold_qk: bool, fold_idx: bool) !void {
            const d = c.hidden_size;
            var db: [128]u8 = undefined;
            var sb: [192]u8 = undefined;

            try self.addHc(
                std.fmt.bufPrint(&db, "{s}.attn_hc", .{dst_pfx}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.attn_hyper_connection", .{src_pfx}) catch unreachable,
                c,
                true,
                fold_hc,
            );

            switch (lt) {
                .linear_attention => {
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.qkv", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_qkv", .{src_pfx}) catch unreachable, 1, c.gdnConvDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.z", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_z", .{src_pfx}) catch unreachable, 1, c.gdnValueDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.b", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_b", .{src_pfx}) catch unreachable, 1, c.linear_num_value_heads, d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.a", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_a", .{src_pfx}) catch unreachable, 1, c.linear_num_value_heads, d);
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.conv1d", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.conv1d.weight", .{src_pfx}) catch unreachable, .gpu, &.{ c.gdnConvDim(), c.linear_conv_kernel_dim });
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.dt_bias", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.dt_bias", .{src_pfx}) catch unreachable, .gpu, &.{c.linear_num_value_heads});
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.a_log", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.A_log", .{src_pfx}) catch unreachable, .gpu, &.{c.linear_num_value_heads});
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.norm.weight", .{src_pfx}) catch unreachable, .gpu, &.{c.linear_value_head_dim});
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.out", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.out_proj", .{src_pfx}) catch unreachable, 1, d, c.gdnValueDim());
                },
                .full_attention => {
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.q", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_proj", .{src_pfx}) catch unreachable, 1, c.qProjOutDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.k", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_proj", .{src_pfx}) catch unreachable, 1, c.kvDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.v", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.v_proj", .{src_pfx}) catch unreachable, 1, c.kvDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.o", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.o_proj", .{src_pfx}) catch unreachable, 1, d, c.qDim());
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.q_norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_norm.weight", .{src_pfx}) catch unreachable, c.head_dim, fold_qk);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.k_norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_norm.weight", .{src_pfx}) catch unreachable, c.head_dim, fold_qk);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.idx_qk", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.index_qk_proj", .{src_pfx}) catch unreachable, 1, c.indexerProjOutDim(), d);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.idx_qn", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.q_layernorm.weight", .{src_pfx}) catch unreachable, c.indexer_head_dim, fold_idx);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.idx_kn", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.k_layernorm.weight", .{src_pfx}) catch unreachable, c.indexer_head_dim, fold_idx);
                },
            }

            try self.addHc(
                std.fmt.bufPrint(&db, "{s}.mlp_hc", .{dst_pfx}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.mlp_hyper_connection", .{src_pfx}) catch unreachable,
                c,
                true,
                fold_hc,
            );
            try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.moe.gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.gate.weight", .{src_pfx}) catch unreachable, .gpu, &.{ c.num_experts, d });
            try self.addRoutedExperts(dst_pfx, src_pfx, c);
            try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.sh_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.gate_proj", .{src_pfx}) catch unreachable, 1, c.shared_expert_intermediate_size, d);
            try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.sh_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.up_proj", .{src_pfx}) catch unreachable, 1, c.shared_expert_intermediate_size, d);
            try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.sh_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.down_proj", .{src_pfx}) catch unreachable, 1, d, c.shared_expert_intermediate_size);
            try self.addSharedExpertGateBf16(std.fmt.bufPrint(&db, "{s}.moe.sh_egate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert_gate", .{src_pfx}) catch unreachable, d);
        }

        fn addVisionAsF16(self: *@This(), dst_name: []const u8, src_name: []const u8, dims: []const usize) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, numel * 2);
            errdefer self.alloc.free(out_bytes);
            switch (loc.dtype) {
                .bf16 => {
                    for (0..numel) |i| {
                        const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const h: f16 = @floatCast(config_mod.bf16ToF32(b));
                        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                .f16 => @memcpy(out_bytes, raw),
                .f32 => {
                    for (0..numel) |i| {
                        const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                        const h: f16 = @floatCast(v);
                        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .f16, .gpu, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addVisionAsF32(self: *@This(), dst_name: []const u8, src_name: []const u8, dims: []const usize) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, numel * 4);
            errdefer self.alloc.free(out_bytes);
            switch (loc.dtype) {
                .bf16 => {
                    for (0..numel) |i| {
                        const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const v = config_mod.bf16ToF32(b);
                        std.mem.writeInt(u32, out_bytes[i * 4 ..][0..4], @bitCast(v), .little);
                    }
                },
                .f16 => {
                    for (0..numel) |i| {
                        const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                        const v: f32 = @floatCast(h);
                        std.mem.writeInt(u32, out_bytes[i * 4 ..][0..4], @bitCast(v), .little);
                    }
                },
                .f32 => @memcpy(out_bytes, raw),
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .f32, .gpu, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }
        fn addDFlash2F32(
            self: *@This(),
            df_st: *const StreamingSafetensors,
            dst_name: []const u8,
            src_name: []const u8,
            dims: []const usize,
        ) !void {
            const loc = df_st.findTensor(src_name) orelse return error.MissingTensor;
            if (loc.shape.len != dims.len) return error.TensorShapeMismatch;
            var numel: usize = 1;
            for (dims, 0..) |d, i| {
                if (loc.shape[i] != d) return error.TensorShapeMismatch;
                numel *= d;
            }
            const entry = try Q4TensorEntry.init(dst_name, .f32, .gpu, dims, 0, @as(u64, numel) * 4);
            try self.plan.append(self.alloc, .{
                .entry = entry,
                .src = .{ .dflash2_f32 = try DFlash2F32Job.init(src_name, numel) },
            });
        }

        fn addDFlash2I8(
            self: *@This(),
            df_st: *const StreamingSafetensors,
            dst_name: []const u8,
            src_name: []const u8,
            rows: usize,
            cols: usize,
        ) !void {
            const loc = df_st.findTensor(src_name) orelse return error.MissingTensor;
            if (loc.shape.len != 2 or loc.shape[0] != rows or loc.shape[1] != cols) return error.TensorShapeMismatch;
            const w_entry = try Q4TensorEntry.init(dst_name, .i8, .gpu, &.{ rows, cols }, 0, @as(u64, rows) * @as(u64, cols));
            var sb: [rfrt_io.Q4_MAX_NAME_LEN + 1]u8 = undefined;
            const sname = std.fmt.bufPrint(&sb, "{s}.scales", .{dst_name}) catch return error.CorruptTensorTable;
            const s_entry = try Q4TensorEntry.init(sname, .f32, .gpu, &.{rows}, 0, @as(u64, rows) * 4);
            const scales_idx = self.plan.items.len + 1;
            try self.plan.append(self.alloc, .{
                .entry = w_entry,
                .src = .{ .dflash2_i8 = try DFlash2I8Job.init(src_name, rows, cols, scales_idx) },
            });
            try self.plan.append(self.alloc, .{
                .entry = s_entry,
                .src = .written_by_pair,
            });
        }
    };

    var p = Planner{ .alloc = allocator, .idx = &idx, .plan = &plan };

    // 1. Zone 0 (GPU weights): embed_tokens (a8g64), 40 HINT8-B256 layers, PLE, hc_mixer, lm_head, Vision, optional DFlash-2
    var d_pfx: [32]u8 = undefined;
    var s_pfx: [96]u8 = undefined;
    try p.addAffine(
        "embed_tokens",
        std.fmt.bufPrint(&s_pfx, "{s}.embed_tokens", .{lm_pfx}) catch unreachable,
        .gpu,
        cfg.vocab_size,
        cfg.hidden_size,
    );

    for (0..cfg.num_hidden_layers) |li| {
        const dp = std.fmt.bufPrint(&d_pfx, "L{d}", .{li}) catch unreachable;
        const sp = std.fmt.bufPrint(&s_pfx, "{s}.layers.{d}", .{ lm_pfx, li }) catch unreachable;
        try p.addLayer(dp, sp, &cfg, cfg.layer_types[li], fold_flags.hc_norm, fold_flags.qk_norm, fold_flags.idx_norm);
    }

    if (cfg.has_ple) {
        const ple_sp = std.fmt.bufPrint(&s_pfx, "{s}.layers.{d}.ple", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
        var sb: [192]u8 = undefined;
        try p.addHint8("ple.key_proj", std.fmt.bufPrint(&sb, "{s}.key_proj", .{ple_sp}) catch unreachable, 1, cfg.hcDim(), cfg.ple_embed_dim);
        try p.addHint8("ple.value_proj", std.fmt.bufPrint(&sb, "{s}.value_proj", .{ple_sp}) catch unreachable, 1, cfg.hidden_size, cfg.ple_embed_dim);
        try p.addNormBf16("ple.norm_key", std.fmt.bufPrint(&sb, "{s}.norm_key.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), fold_flags.ple_norm);
        try p.addNormBf16("ple.norm_query", std.fmt.bufPrint(&sb, "{s}.norm_query.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), fold_flags.ple_norm);
        try p.addNormBf16("ple.norm_conv", std.fmt.bufPrint(&sb, "{s}.norm_conv.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), fold_flags.ple_norm);
        try p.addBf16DirectOrCast("ple.conv1d", std.fmt.bufPrint(&sb, "{s}.conv1d.weight", .{ple_sp}) catch unreachable, .gpu, &.{ cfg.hcDim(), cfg.ple_conv_kernel_size });
    }

    try p.addHc("hc_mixer", std.fmt.bufPrint(&s_pfx, "{s}.hyper_connection_mixer", .{lm_pfx}) catch unreachable, &cfg, false, fold_flags.hc_norm);
    if (!cfg.tie_word_embeddings) {
        try p.addHint8("lm_head", "lm_head", 1, cfg.vocab_size, cfg.hidden_size);
    }

    if (cfg.has_mtp) {
        try p.addNormBf16("mtp.pre_fc_norm_emb", "mtp.pre_fc_norm_embedding.weight", cfg.hidden_size, mtp_fold_one);
        try p.addNormBf16("mtp.pre_fc_norm_hid", "mtp.pre_fc_norm_hidden.weight", cfg.hcDim(), mtp_fold_one);
        try p.addHint8("mtp.fc_emb", "mtp.fc_embedding", 1, cfg.hidden_size, cfg.hidden_size);
        try p.addHint8("mtp.fc_hid", "mtp.fc_hidden", 1, cfg.hidden_size, cfg.hidden_size);
        try p.addLayer("mtp.L0", "mtp.layers.0", &cfg, .full_attention, mtp_fold_one, fold_flags.mtp_qk_norm, fold_flags.mtp_idx_norm);
        try p.addHc("mtp.hc_mixer", "mtp.hyper_connection_mixer", &cfg, false, mtp_fold_one);
    }

    var dflash2_tensors: usize = 0;
    var dflash2_bytes: u64 = 0;
    if (df_cfg_opt) |df_cfg| {
        const df_st = &df_st_opt.?;
        const df_start = plan.items.len;

        // Transfer ownership of config JSON bytes into the plan
        const cfg_json = df_cfg_json_opt.?;
        df_cfg_json_opt = null;
        try plan.append(allocator, .{
            .entry = try Q4TensorEntry.init("dflash2.config.json", .u8, .gpu, &.{cfg_json.len}, 0, cfg_json.len),
            .src = .{ .owned_bytes = cfg_json },
        });

        const dd = df_cfg.hidden_size;
        const dff = df_cfg.intermediate_size;
        const dq_dim = df_cfg.qDim();
        const dkv_dim = df_cfg.kvDim();
        const dhd = df_cfg.head_dim;
        const dr = df_cfg.selector_rank;
        const dcproj = df_cfg.convProjOutDim();

        try p.addDFlash2I8(df_st, "dflash2.fc.weight", "fc.weight", dd, df_cfg.fcInDim());
        try p.addDFlash2F32(df_st, "dflash2.hidden_norm.weight", "hidden_norm.weight", &.{dd});
        try p.addDFlash2F32(df_st, "dflash2.norm.weight", "norm.weight", &.{dd});
        try p.addDFlash2I8(df_st, "dflash2.candidate_selector.hidden_projection.weight", "candidate_selector.hidden_projection.weight", dr, dd);
        try p.addDFlash2I8(df_st, "dflash2.candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook", df_cfg.vocab_size, dr);
        try p.addDFlash2I8(df_st, "dflash2.candidate_selector.successor_codebook", "candidate_selector.successor_codebook", df_cfg.vocab_size, dr);

        var snb: [80]u8 = undefined;
        var dnb: [rfrt_io.Q4_MAX_NAME_LEN + 1]u8 = undefined;
        for (0..df_cfg.num_hidden_layers) |li| {
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, &.{dd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, &.{dd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, &.{ 2, 2, dd });
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, dq_dim, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, dkv_dim, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, dkv_dim, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, dd, dq_dim);
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, &.{dhd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, &.{dhd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, &.{ 2, 2, dd });
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, dff, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, dff, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, dd, dff);
        }
        dflash2_tensors = plan.items.len - df_start;
        for (plan.items[df_start..]) |it| dflash2_bytes += it.entry.byte_len;
    }

    if (cfg.has_vision) {
        const vc = cfg.vision_config;
        const vd = vc.hidden_size;
        const vff = vc.intermediate_size;
        const patch_in = vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size;
        const merge_dim = vd * vc.spatial_merge_size * vc.spatial_merge_size;
        var vb: [128]u8 = undefined;
        var vs: [192]u8 = undefined;
        try p.addVisionAsF16("vision.patch_embed.w", std.fmt.bufPrint(&vs, "{s}.patch_embed.proj.weight", .{vis_pfx}) catch unreachable, &.{ vd, patch_in });
        try p.addVisionAsF32("vision.patch_embed.b", std.fmt.bufPrint(&vs, "{s}.patch_embed.proj.bias", .{vis_pfx}) catch unreachable, &.{vd});
        try p.addVisionAsF32("vision.pos_embed", std.fmt.bufPrint(&vs, "{s}.pos_embed.weight", .{vis_pfx}) catch unreachable, &.{ vc.num_position_embeddings, vd });
        for (0..vc.depth) |bi| {
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm1.weight", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm1.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.qkv.weight", .{ vis_pfx, bi }) catch unreachable, &.{ 3 * vd, vd });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.qkv.bias", .{ vis_pfx, bi }) catch unreachable, &.{3 * vd});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.proj.weight", .{ vis_pfx, bi }) catch unreachable, &.{ vd, vd });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.proj.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm2.weight", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm2.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc1.weight", .{ vis_pfx, bi }) catch unreachable, &.{ vff, vd });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc1.bias", .{ vis_pfx, bi }) catch unreachable, &.{vff});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc2.weight", .{ vis_pfx, bi }) catch unreachable, &.{ vd, vff });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc2.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
        }
        try p.addVisionAsF32("vision.merger.norm.w", std.fmt.bufPrint(&vs, "{s}.merger.norm.weight", .{vis_pfx}) catch unreachable, &.{vd});
        try p.addVisionAsF32("vision.merger.norm.b", std.fmt.bufPrint(&vs, "{s}.merger.norm.bias", .{vis_pfx}) catch unreachable, &.{vd});
        try p.addVisionAsF16("vision.merger.fc1.w", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc1.weight", .{vis_pfx}) catch unreachable, &.{ merge_dim, merge_dim });
        try p.addVisionAsF32("vision.merger.fc1.b", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc1.bias", .{vis_pfx}) catch unreachable, &.{merge_dim});
        try p.addVisionAsF16("vision.merger.fc2.w", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc2.weight", .{vis_pfx}) catch unreachable, &.{ vc.out_hidden_size, merge_dim });
        try p.addVisionAsF32("vision.merger.fc2.b", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc2.bias", .{vis_pfx}) catch unreachable, &.{vc.out_hidden_size});
    }

    // 2. Zone 1 (CPU-mmap Engram tables — placed at the end of the file, 4KB aligned!)
    if (cfg.has_ple) {
        const hash_spec = config_mod.EngramHashSpec.init(&cfg, 0);
        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        var db: [128]u8 = undefined;
        var sb: [192]u8 = undefined;
        for (0..n_heads) |h| {
            const rows: usize = @intCast(hash_spec.head_vocab_sizes[h]);
            const dst_name = std.fmt.bufPrint(&db, "ple.ngram.{d}", .{h}) catch unreachable;
            if (sharded_ngram_opt) |*sn| {
                try p.addAffineFromShardedNgram(dst_name, sn.head_offsets[h], rows, hdim);
            } else {
                try p.addAffine(
                    dst_name,
                    std.fmt.bufPrint(&sb, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.{d}", .{ lm_pfx, cfg.ple_layer_idx, h }) catch unreachable,
                    .host_mmap,
                    rows,
                    hdim,
                );
            }
        }
    }

    // 3. Assign aligned offsets & build header + tensor table + SHA-256 digest
    const table_bytes: u64 = @as(u64, plan.items.len) * rfrt_io.Q4_ENTRY_BYTES;
    const data_offset = rfrt_io.alignUp(rfrt_io.Q4_HEADER_BYTES + table_bytes, rfrt_io.Q4_ZONE_ALIGN);
    var cur_off = data_offset;
    var entered_host_zone = false;
    var gpu_count: usize = 0;
    var host_count: usize = 0;
    var gpu_bytes: u64 = 0;
    var host_bytes: u64 = 0;

    for (plan.items) |*it| {
        if (it.entry.residency == .host_mmap and !entered_host_zone) {
            cur_off = rfrt_io.alignUp(cur_off, rfrt_io.Q4_ZONE_ALIGN);
            entered_host_zone = true;
        } else {
            cur_off = rfrt_io.alignUp(cur_off, rfrt_io.Q4_TENSOR_ALIGN);
        }
        it.entry.data_offset = cur_off;
        cur_off += it.entry.byte_len;
        if (it.entry.residency == .gpu) {
            gpu_count += 1;
            gpu_bytes += it.entry.byte_len;
        } else {
            host_count += 1;
            host_bytes += it.entry.byte_len;
        }
    }
    const trailer_offset = rfrt_io.alignUp(cur_off, rfrt_io.Q4_TENSOR_ALIGN);
    const file_size = trailer_offset + rfrt_io.Q4_TRAILER_BYTES;

    var flags: u32 = rfrt_io.FLAG_Q4_HINT8_PC;
    if (cfg.has_ple) flags |= rfrt_io.FLAG_Q4_HAS_PLE;
    if (cfg.has_mtp) flags |= rfrt_io.FLAG_Q4_HAS_MTP;
    if (cfg.has_dflash2) flags |= rfrt_io.FLAG_Q4_HAS_DFLASH2;
    if (cfg.has_vision) flags |= rfrt_io.FLAG_Q4_HAS_VISION;
    if (cfg.tie_word_embeddings) flags |= rfrt_io.FLAG_Q4_TIED_EMBEDDINGS;

    var hdr_raw: [rfrt_io.Q4_HEADER_BYTES]u8 = undefined;
    rfrt_io.encodeHeaderAndMeta(&cfg, flags, plan.items.len, data_offset, file_size, &hdr_raw);

    const table_raw = try allocator.alloc(u8, @intCast(table_bytes));
    defer allocator.free(table_raw);
    for (plan.items, 0..) |it, i| {
        const slot: *[rfrt_io.Q4_ENTRY_BYTES]u8 = @ptrCast(table_raw[i * rfrt_io.Q4_ENTRY_BYTES ..][0..rfrt_io.Q4_ENTRY_BYTES]);
        it.entry.encode(slot);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&hdr_raw);
    hasher.update(table_raw);
    var digest: [rfrt_io.Q4_TRAILER_BYTES]u8 = undefined;
    hasher.final(&digest);

    // 4. Stream output `.rfrt` file with GPU HINT8-B256 conversion & 64 MiB bounce buffer!
    var q4_kernels = try Qwen4KernelLib.init(device);
    defer q4_kernels.deinit();
    var gpu_conv = try GpuHint8Converter.init(device, &q4_kernels);
    defer gpu_conv.deinit();

    var out_file = try dir.createFile(io, out_rfrt_path, .{ .truncate = true });
    defer out_file.close(io);

    try rfrt_io.writeExactAt(&out_file, io, 0, &hdr_raw);
    try rfrt_io.writeExactAt(&out_file, io, rfrt_io.Q4_HEADER_BYTES, table_raw);

    const scratch = try allocator.alloc(u8, STREAM_BUF_BYTES);
    defer allocator.free(scratch);

    const written = try allocator.alloc(bool, plan.items.len);
    defer allocator.free(written);
    @memset(written, false);

    var gptq_tensors: usize = 0;
    const effective_gptq = opts.use_gptq and opts.calib_tokens > 0;
    if (effective_gptq) {
        gptq_tensors = try streamQwen4GptqTrunk(
            allocator,
            device,
            dir,
            io,
            src_dir,
            lm_pfx,
            fold_flags,
            if (sharded_ngram_opt) |*sn| sn else null,
            &cfg,
            &idx,
            plan.items,
            written,
            &out_file,
            opts,
        );
    }

    for (plan.items, 0..) |*it, pi| {
        if (written[pi]) continue;
        switch (it.src) {
            .direct => |loc| try idx.streamCopyTo(loc, &out_file, it.entry.data_offset, scratch),
            .owned_bytes => |bytes| try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, bytes),
            .hint8_from_a8g64 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertA8G64ToFile(&idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .hint8_from_bf16 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertBf16ToFile(&idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .hint8_from_bf16_fused_gate_up => |job| {
                const gs_off = plan.items[job.gate_scales_entry_idx].entry.data_offset;
                const uw_off = plan.items[job.up_weight_entry_idx].entry.data_offset;
                const us_off = plan.items[job.up_scales_entry_idx].entry.data_offset;
                try gpu_conv.convertFusedGateUpBf16ToFile(allocator, &idx, io, &out_file, it.entry.data_offset, gs_off, uw_off, us_off, job);
            },
            .hint8_from_bf16_transposed_experts => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertTransposedExpertsBf16ToFile(allocator, &idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .a8g64_from_bf16 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                const b_off = plan.items[job.biases_entry_idx].entry.data_offset;
                try convertBf16ToA8G64File(allocator, &idx, io, &out_file, it.entry.data_offset, s_off, b_off, job);
            },
            .a8g64_from_sharded_ngram => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                const b_off = plan.items[job.biases_entry_idx].entry.data_offset;
                try convertShardedNgramToA8G64File(allocator, &idx, &sharded_ngram_opt.?, io, &out_file, it.entry.data_offset, s_off, b_off, job);
            },
            .dflash2_f32 => |*job| {
                const df_st = &df_st_opt.?;
                const buf = try allocator.alloc(f32, job.numel);
                defer allocator.free(buf);
                try df_st.readTensorAsF32(job.srcName(), buf);
                try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, std.mem.sliceAsBytes(buf));
            },
            .dflash2_i8 => |*job| {
                const df_st = &df_st_opt.?;
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                const max_chunk_elems: usize = 16 * 1024 * 1024;
                const chunk_rows: usize = @max(@as(usize, 1), @min(job.rows, max_chunk_elems / @max(job.cols, @as(usize, 1))));
                const tmp_f32 = try allocator.alloc(f32, chunk_rows * job.cols);
                defer allocator.free(tmp_f32);
                const tmp_i8 = try allocator.alloc(i8, chunk_rows * job.cols);
                defer allocator.free(tmp_i8);
                const tmp_sc = try allocator.alloc(f32, chunk_rows);
                defer allocator.free(tmp_sc);

                var r0: usize = 0;
                while (r0 < job.rows) {
                    const take = @min(chunk_rows, job.rows - r0);
                    const elems = take * job.cols;
                    try df_st.readTensorSliceAsF32(job.srcName(), r0 * job.cols, tmp_f32[0..elems]);
                    qwen38.dflash2.quantizeRowsToI8(tmp_f32[0..elems], take, job.cols, tmp_i8[0..elems], tmp_sc[0..take]);
                    try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset + @as(u64, r0) * @as(u64, job.cols), std.mem.sliceAsBytes(tmp_i8[0..elems]));
                    try rfrt_io.writeExactAt(&out_file, io, s_off + @as(u64, r0) * 4, std.mem.sliceAsBytes(tmp_sc[0..take]));
                    r0 += take;
                }
            },
            .written_by_pair => {},
        }
    }
    try rfrt_io.writeExactAt(&out_file, io, trailer_offset, &digest);

    const elapsed_ns = t0.durationTo(Io.Clock.awake.now(io)).nanoseconds;
    return .{
        .total_tensors = plan.items.len,
        .gpu_tensors = gpu_count,
        .host_mmap_tensors = host_count,
        .gpu_bytes = gpu_bytes,
        .host_mmap_bytes = host_bytes,
        .file_size = file_size,
        .has_ple = cfg.has_ple,
        .has_mtp = cfg.has_mtp,
        .mtp_norms_folded = mtp_fold_one,
        .has_dflash2 = cfg.has_dflash2,
        .dflash2_tensors = dflash2_tensors,
        .dflash2_bytes = dflash2_bytes,
        .has_vision = cfg.has_vision,
        .use_gptq = effective_gptq,
        .gptq_tensors = gptq_tensors,
        .calib_tokens = if (effective_gptq) opts.calib_tokens else 0,
        .elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0,
    };
}

// ============================================================================
// Pure-Zig + Metal Layer-by-Layer HINT8-PC GPTQ Conversion for Qwen4-MoE
// ============================================================================

const Q4_CALIB_CORPUS_TEXT: []const u8 =
    "The Refract inference engine executes hybrid linear-and-attention MoE transformers directly on Apple Silicon Metal 4 hardware. " ++
    "In Gated DeltaNet layers, each value head maintains a recurrent state matrix updated with an exponential decay gate and delta rule correction. " ++
    "Full-attention QSA layers perform grouped-query attention with per-head QK RMSNorm, partial rotary embeddings, sigmoid output gating, and block-sparse Lightning Indexing. " ++
    "Hyper-Connections maintain multiple parallel residual streams mixed through low-rank SiLU bottlenecks and sigmoid stream injection gates. " ++
    "Sparse Mixture-of-Experts sublayers route each token to top-K experts combined with a sigmoid-gated shared expert. " ++
    "Consider a multi-step mathematical derivation: let S_t = exp(g_t) * S_{t-1} + k_t * beta_t * (v_t - (exp(g_t) * S_{t-1})^T k_t)^T. " ++
    "fn fibonacci(n: u64) u64 { var a: u64 = 0; var b: u64 = 1; var i: u64 = 0; while (i < n) : (i += 1) { const next = a + b; a = b; b = next; } return a; } " ++
    "During speculative decoding, a lightweight drafter proposes K continuation tokens while the target verifies all K+1 positions in a single batched forward pass. ";

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

pub fn buildQ4CalibrationTokens(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    calib_file: ?[]const u8,
    vocab_size: usize,
    bos_id: u32,
    t_cal: usize,
) ![]u32 {
    const out = try allocator.alloc(u32, t_cal);
    errdefer allocator.free(out);
    if (t_cal == 0) return out;

    // Locate `tokenizer.json` (MLX / standard HF) or `tokenizer-compat/tokenizer.json` (official BF16 Qwen4)
    const tok_candidates = [_][]const u8{ "tokenizer.json", "tokenizer-compat/tokenizer.json" };
    var tok_bytes_opt: ?[]u8 = null;
    defer if (tok_bytes_opt) |tb| allocator.free(tb);
    for (tok_candidates) |rel| {
        const tp = try std.fs.path.join(allocator, &.{ src_dir, rel });
        defer allocator.free(tp);
        if (dir.readFileAlloc(io, tp, allocator, .limited(64 * 1024 * 1024))) |bytes| {
            tok_bytes_opt = bytes;
            break;
        } else |_| {}
    }

    if (tok_bytes_opt) |tok_bytes| {
        var tok_opt: ?model.BpeTokenizer = model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes) catch null;
        if (tok_opt) |*tok| {
            defer tok.deinit();

            // Support comma-separated multi-domain calibration files (e.g. `wikitext1.json,wikitext2.json,code.zig`)
            // with balanced per-source token quotas so Hessians never overfit a single article.
            var multi_file_empty = false;
            if (calib_file) |cf| {
                var parts: std.ArrayList([]const u8) = .empty;
                defer parts.deinit(allocator);
                var pit = std.mem.splitScalar(u8, cf, ',');
                while (pit.next()) |raw_part| {
                    const trimmed = std.mem.trim(u8, raw_part, " \t\r\n");
                    if (trimmed.len > 0) try parts.append(allocator, trimmed);
                }

                if (parts.items.len > 1) {
                    out[0] = if (bos_id < vocab_size) bos_id else 0;
                    const rem_total = t_cal - 1;
                    const n_src = parts.items.len;
                    const base_q = rem_total / n_src;
                    const extra = rem_total % n_src;
                    var cursor: usize = 1;
                    for (parts.items, 0..) |path, si| {
                        const quota = base_q + (if (si < extra) @as(usize, 1) else 0);
                        if (quota == 0) continue;
                        const text = try qwen38.convert.readCalibrationCorpusText(allocator, io, path);
                        defer allocator.free(text);
                        const ids = try tok.encode(allocator, text);
                        defer allocator.free(ids);
                        if (ids.len == 0) continue;
                        for (0..quota) |k| {
                            const raw_id = ids[k % ids.len];
                            out[cursor] = if (raw_id < vocab_size) raw_id else @intCast(cursor % vocab_size);
                            cursor += 1;
                        }
                    }
                    const filled: usize = cursor;
                    if (filled > 1) {
                        while (cursor < t_cal) : (cursor += 1) {
                            out[cursor] = out[1 + ((cursor - 1) % (filled - 1))];
                        }
                        return out;
                    }
                    multi_file_empty = true;
                }
            }

            if (!multi_file_empty) {
                var custom_text_opt: ?[]u8 = null;
                defer if (custom_text_opt) |t| allocator.free(t);
                if (calib_file) |cf| {
                    const trimmed = std.mem.trim(u8, cf, " \t\r\n");
                    custom_text_opt = try qwen38.convert.readCalibrationCorpusText(allocator, io, trimmed);
                }
                const corpus_text: []const u8 = custom_text_opt orelse Q4_CALIB_CORPUS_TEXT;
                const encoded = tok.encode(allocator, corpus_text) catch null;
                if (encoded) |ids| {
                    defer allocator.free(ids);
                    if (ids.len > 0) {
                        out[0] = if (bos_id < vocab_size) bos_id else 0;
                        for (1..t_cal) |i| {
                            const raw_id = ids[(i - 1) % ids.len];
                            out[i] = if (raw_id < vocab_size) raw_id else @intCast(i % vocab_size);
                        }
                        return out;
                    }
                }
            }
        }
    }

    out[0] = if (bos_id < vocab_size) bos_id else 0;
    for (1..t_cal) |i| {
        out[i] = @intCast((i * 131 + 17) % vocab_size);
    }
    return out;
}

/// Reads `[r0 .. r0 + rc, cols]` rows of a BF16 or MLX Affine-U8-G64 source linear into FP32 `dst`.
fn readSourceLinearRowsAsF32(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    src_prefix: []const u8,
    r0: usize,
    rc: usize,
    cols: usize,
    dst: []f32,
) !void {
    std.debug.assert(dst.len == rc * cols);
    var sb: [192]u8 = undefined;
    const w_name = std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch return error.CorruptTensorTable;
    const w_loc = idx.get(w_name) orelse return error.MissingTensor;

    if (w_loc.dtype == .bf16) {
        const raw = try allocator.alloc(u8, rc * cols * 2);
        defer allocator.free(raw);
        try idx.readSliceAt(w_loc, @as(u64, r0) * @as(u64, cols) * 2, raw);
        const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        for (u16s, 0..) |b, i| dst[i] = config_mod.bf16ToF32(b);
        return;
    }
    if (w_loc.dtype == .f32) {
        try idx.readSliceAt(w_loc, @as(u64, r0) * @as(u64, cols) * 4, std.mem.sliceAsBytes(dst));
        return;
    }

    // MLX Affine-U8-G64 (`u8` weights + `bf16` scales + `bf16` biases, group_size = 64)
    const s_loc = idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch return error.CorruptTensorTable) orelse return error.MissingTensor;
    const b_loc = idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch return error.CorruptTensorTable) orelse return error.MissingTensor;
    const groups = cols / AFFINE_GROUP_SIZE;

    const w_raw = try allocator.alloc(u8, rc * cols);
    defer allocator.free(w_raw);
    const s_raw = try allocator.alloc(u8, rc * groups * 2);
    defer allocator.free(s_raw);
    const b_raw = try allocator.alloc(u8, rc * groups * 2);
    defer allocator.free(b_raw);

    try idx.readSliceAt(w_loc, @as(u64, r0) * @as(u64, cols), w_raw);
    try idx.readSliceAt(s_loc, @as(u64, r0) * @as(u64, groups * 2), s_raw);
    try idx.readSliceAt(b_loc, @as(u64, r0) * @as(u64, groups * 2), b_raw);

    const s_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, s_raw));
    const b_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b_raw));
    for (0..rc) |r| {
        for (0..groups) |g| {
            const s = config_mod.bf16ToF32(s_u16[r * groups + g]);
            const b = config_mod.bf16ToF32(b_u16[r * groups + g]);
            const base = r * cols + g * AFFINE_GROUP_SIZE;
            for (0..AFFINE_GROUP_SIZE) |j| {
                dst[base + j] = @as(f32, @floatFromInt(w_raw[base + j])) * s + b;
            }
        }
    }
}

fn readTensorAsF32Alloc(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    src_name: []const u8,
    expected_elems: usize,
) ![]f32 {
    const loc = idx.get(src_name) orelse return error.MissingTensor;
    if (loc.byte_len != expected_elems * loc.dtype.byteSize()) return error.TensorShapeMismatch;
    const raw = try idx.readAlloc(loc);
    defer allocator.free(raw);
    const out = try allocator.alloc(f32, expected_elems);
    errdefer allocator.free(out);
    switch (loc.dtype) {
        .bf16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            for (u16s, 0..) |b, i| out[i] = config_mod.bf16ToF32(b);
        },
        .f32 => @memcpy(std.mem.sliceAsBytes(out), raw),
        .f16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            for (u16s, 0..) |h_bits, i| {
                const h: f16 = @bitCast(h_bits);
                out[i] = @floatCast(h);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn readNormAsF32Alloc(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    src_name: []const u8,
    expected_elems: usize,
    fold_one: bool,
) ![]f32 {
    const out = try readTensorAsF32Alloc(allocator, idx, src_name, expected_elems);
    if (fold_one) {
        for (out) |*v| v.* += 1.0;
    }
    return out;
}

const ExpertProjKind = enum { gate, up, down };

/// Reads a single routed expert matrix `[rows, cols]` as FP32 from either MLX `switch_mlp.*`
/// or official HF BF16 fused `experts.gate_up_proj` / `experts.down_proj` (transposed or non-transposed).
fn readExpertLinearAsF32(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    layer_src_pfx: []const u8,
    kind: ExpertProjKind,
    expert_idx: usize,
    rows: usize,
    cols: usize,
    dst: []f32,
) !void {
    std.debug.assert(dst.len == rows * cols);
    var sb: [192]u8 = undefined;
    const switch_sub = switch (kind) {
        .gate => "gate_proj",
        .up => "up_proj",
        .down => "down_proj",
    };
    const sw_w = std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.{s}.weight", .{ layer_src_pfx, switch_sub }) catch return error.CorruptTensorTable;
    if (idx.get(sw_w) != null) {
        const sw_pfx = std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.{s}", .{ layer_src_pfx, switch_sub }) catch return error.CorruptTensorTable;
        return readSourceLinearRowsAsF32(allocator, idx, sw_pfx, expert_idx * rows, rows, cols, dst);
    }

    switch (kind) {
        .gate, .up => {
            const gu_loc = idx.get(std.fmt.bufPrint(&sb, "{s}.mlp.experts.gate_up_proj", .{layer_src_pfx}) catch return error.CorruptTensorTable) orelse return error.MissingTensor;
            if (gu_loc.dtype != .bf16 or gu_loc.rank != 3) return error.TensorShapeMismatch;
            const one_elems = rows * cols;
            if (gu_loc.dims[1] == 2 * rows and gu_loc.dims[2] == cols) {
                const slice_row_base: u64 = @as(u64, expert_idx) * @as(u64, 2 * rows) + (if (kind == .up) @as(u64, rows) else 0);
                const raw = try allocator.alloc(u8, one_elems * 2);
                defer allocator.free(raw);
                try idx.readSliceAt(gu_loc, slice_row_base * @as(u64, cols) * 2, raw);
                const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                for (u16s, 0..) |b, i| dst[i] = config_mod.bf16ToF32(b);
            } else if (gu_loc.dims[1] == cols and gu_loc.dims[2] == 2 * rows) {
                const raw = try allocator.alloc(u8, 2 * one_elems * 2);
                defer allocator.free(raw);
                try idx.readSliceAt(gu_loc, @as(u64, expert_idx) * @as(u64, 2 * one_elems) * 2, raw);
                const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                const col_off: usize = if (kind == .up) rows else 0;
                const stride = 2 * rows;
                for (0..cols) |c| {
                    const src_row = u16s[c * stride ..][0..stride];
                    for (0..rows) |r| {
                        dst[r * cols + c] = config_mod.bf16ToF32(src_row[col_off + r]);
                    }
                }
            } else {
                return error.TensorShapeMismatch;
            }
        },
        .down => {
            const dn_loc = idx.get(std.fmt.bufPrint(&sb, "{s}.mlp.experts.down_proj", .{layer_src_pfx}) catch return error.CorruptTensorTable) orelse return error.MissingTensor;
            if (dn_loc.dtype != .bf16 or dn_loc.rank != 3) return error.TensorShapeMismatch;
            const one_elems = rows * cols;
            const raw = try allocator.alloc(u8, one_elems * 2);
            defer allocator.free(raw);
            try idx.readSliceAt(dn_loc, @as(u64, expert_idx) * @as(u64, one_elems) * 2, raw);
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            if (dn_loc.dims[1] == rows and dn_loc.dims[2] == cols) {
                for (u16s, 0..) |b, i| dst[i] = config_mod.bf16ToF32(b);
            } else if (dn_loc.dims[1] == cols and dn_loc.dims[2] == rows) {
                for (0..cols) |c| {
                    const src_row = u16s[c * rows ..][0..rows];
                    for (0..rows) |r| {
                        dst[r * cols + c] = config_mod.bf16ToF32(src_row[r]);
                    }
                }
            } else {
                return error.TensorShapeMismatch;
            }
        },
    }
}

/// CPU SIMD-friendly forward pass `Y [m, n] = X_rot [m, k] @ (W_i8 [n, k] * W_scales [n])^T`
/// used for small routed MoE expert batches without GPU command-buffer commit overhead.
fn matmulPreRotatedHint8PcCpu(
    x_rot: []const f32,
    w_i8: []const i8,
    w_scales: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    const V = 8;
    const VecF32 = @Vector(V, f32);
    for (0..m) |mi| {
        const xr = x_rot[mi * k ..][0..k];
        const y_row = out[mi * n ..][0..n];
        for (0..n) |ni| {
            const wr = w_i8[ni * k ..][0..k];
            var v_acc: VecF32 = @splat(0.0);
            var ki: usize = 0;
            while (ki + V <= k) : (ki += V) {
                const vx: VecF32 = xr[ki..][0..V].*;
                var wf: [V]f32 = undefined;
                inline for (0..V) |lane| wf[lane] = @floatFromInt(wr[ki + lane]);
                const vw: VecF32 = wf;
                v_acc += vx * vw;
            }
            var acc: f32 = @reduce(.Add, v_acc);
            while (ki < k) : (ki += 1) {
                acc += xr[ki] * @as(f32, @floatFromInt(wr[ki]));
            }
            y_row[ni] = acc * w_scales[ni];
        }
    }
}

/// Reusable GPU linear forward helper using `encodeRotateHint8B256` + `encodeMatmulPerRow`
/// (`X_rot @ (W_i8 * W_scales)^T`), working across all Apple Silicon GPUs with exact FP32 activations.
const GptqGpuRunner = struct {
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: *const Int8KernelLib,
    x_in_buf: Buffer,
    x_rot_buf: Buffer,
    w_stage_buf: Buffer,
    s_stage_buf: Buffer,
    y_out_buf: Buffer,

    fn init(
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: *const Int8KernelLib,
        max_x_elems: usize,
        max_w_elems: usize,
        max_rows: usize,
        max_y_elems: usize,
    ) !GptqGpuRunner {
        var xin = try device.allocShared(@max(@as(usize, 256), max_x_elems) * @sizeOf(f32));
        errdefer xin.deinit();
        var xrot = try device.allocShared(@max(@as(usize, 256), max_x_elems) * @sizeOf(f32));
        errdefer xrot.deinit();
        var ws = try device.allocShared(@max(@as(usize, 256), max_w_elems));
        errdefer ws.deinit();
        var ss = try device.allocShared(@max(@as(usize, 64), max_rows) * @sizeOf(f32));
        errdefer ss.deinit();
        const yout = try device.allocShared(@max(@as(usize, 256), max_y_elems) * @sizeOf(f32));
        return .{
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .x_in_buf = xin,
            .x_rot_buf = xrot,
            .w_stage_buf = ws,
            .s_stage_buf = ss,
            .y_out_buf = yout,
        };
    }

    fn deinit(self: *GptqGpuRunner) void {
        self.y_out_buf.deinit();
        self.s_stage_buf.deinit();
        self.w_stage_buf.deinit();
        self.x_rot_buf.deinit();
        self.x_in_buf.deinit();
    }

    fn prepareRotatedInput(self: *GptqGpuRunner, x_host: []const f32, m: usize, k: usize) !void {
        const elems = m * k;
        @memcpy((try self.x_in_buf.asSliceMut(f32))[0..elems], x_host);
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try self.int8_kernels.encodeRotateHint8B256(
            &enc,
            BufferSlice.whole(&self.x_in_buf),
            BufferSlice.whole(&self.x_rot_buf),
            m,
            k,
            HINT8_SEED,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen4_gptq_rotate_x");
    }

    fn matmulPrepared(
        self: *GptqGpuRunner,
        w_i8: []const i8,
        w_scales: []const f32,
        m: usize,
        n: usize,
        k: usize,
        out_host: []f32,
    ) !void {
        const w_bytes = std.mem.sliceAsBytes(w_i8);
        const s_bytes = std.mem.sliceAsBytes(w_scales);
        @memcpy((try self.w_stage_buf.asBytesMut())[0..w_bytes.len], w_bytes);
        @memcpy((try self.s_stage_buf.asBytesMut())[0..s_bytes.len], s_bytes);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try self.int8_kernels.encodeMatmulPerRow(
            &enc,
            BufferSlice.whole(&self.x_rot_buf),
            BufferSlice.whole(&self.w_stage_buf),
            BufferSlice.whole(&self.s_stage_buf),
            null,
            BufferSlice.whole(&self.y_out_buf),
            m,
            n,
            k,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen4_gptq_matmul_h8");

        @memcpy(out_host, (try self.y_out_buf.asSliceConst(f32))[0 .. m * n]);
    }
};

fn findPlannedPair(
    name_map: *const std.StringHashMap(usize),
    dst_prefix: []const u8,
) !struct { w_idx: usize, s_idx: usize } {
    var nb: [128]u8 = undefined;
    const w_name = std.fmt.bufPrint(&nb, "{s}.weight", .{dst_prefix}) catch return error.CorruptTensorTable;
    const w_idx = name_map.get(w_name) orelse return error.MissingTensor;
    const s_name = std.fmt.bufPrint(&nb, "{s}.scales", .{dst_prefix}) catch return error.CorruptTensorTable;
    const s_idx = name_map.get(s_name) orelse return error.MissingTensor;
    return .{ .w_idx = w_idx, .s_idx = s_idx };
}

fn quantizeWriteAndMaybeForward(
    allocator: std.mem.Allocator,
    io: Io,
    idx: *StreamingSafetensorsIndex,
    out_file: *Io.File,
    plan_items: []const PlannedTensor,
    written: []bool,
    name_map: *const std.StringHashMap(usize),
    runner: *GptqGpuRunner,
    gptq_plan: *const core.quant.Hint8GptqPlan,
    dst_prefix: []const u8,
    src_prefix: []const u8,
    rows: usize,
    cols: usize,
    t_cal: usize,
    out_act: ?[]f32,
    gptq_counter: *usize,
) !void {
    const pair = try findPlannedPair(name_map, dst_prefix);
    const w_f32 = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w_f32);
    try readSourceLinearRowsAsF32(allocator, idx, src_prefix, 0, rows, cols, w_f32);

    const dst_i8 = try allocator.alloc(i8, rows * cols);
    defer allocator.free(dst_i8);
    const dst_scales = try allocator.alloc(f32, rows);
    defer allocator.free(dst_scales);

    try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, gptq_plan, w_f32, rows, cols, HINT8_SEED, dst_i8, dst_scales);

    try rfrt_io.writeExactAt(out_file, io, plan_items[pair.w_idx].entry.data_offset, std.mem.sliceAsBytes(dst_i8));
    try rfrt_io.writeExactAt(out_file, io, plan_items[pair.s_idx].entry.data_offset, std.mem.sliceAsBytes(dst_scales));
    written[pair.w_idx] = true;
    written[pair.s_idx] = true;
    gptq_counter.* += 1;

    if (out_act) |out_buf| {
        try runner.matmulPrepared(dst_i8, dst_scales, t_cal, rows, cols, out_buf);
    }
}

fn runHcGptqAndForward(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: *const Qwen4Config,
    idx: *StreamingSafetensorsIndex,
    out_file: *Io.File,
    plan_items: []const PlannedTensor,
    written: []bool,
    name_map: *const std.StringHashMap(usize),
    runner: *GptqGpuRunner,
    hessian_scratch: []f64,
    dst_prefix: []const u8,
    src_prefix: []const u8,
    use_combine: bool,
    fold_norm: bool,
    damp_ratio: f64,
    t_cal: usize,
    hyper: []const f32, // [t_cal, hc_dim]
    mixed_out: []f32, // [t_cal, d]
    inject_out: []f32, // [t_cal, hc_count]
    gptq_counter: *usize,
) !void {
    const d = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hc_f: f64 = @floatFromInt(hc);
    const hc_dim = cfg.hcDim();
    const lr = cfg.hc_lowrank;
    const B = HINT8_BLOCK_SIZE;
    const down_rows = lr + (if (use_combine) hc else 0);

    var sb: [192]u8 = undefined;
    var db: [128]u8 = undefined;

    const norm_w = try readNormAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.hc_norm.weight", .{src_prefix}) catch return error.CorruptTensorTable, hc_dim, fold_norm);
    defer allocator.free(norm_w);

    const hc_normed = try allocator.alloc(f32, t_cal * hc_dim);
    defer allocator.free(hc_normed);
    for (0..t_cal) |t| {
        cpu_oracle.groupRmsNormF64(
            hyper[t * hc_dim ..][0..hc_dim],
            norm_w,
            hc_normed[t * hc_dim ..][0..hc_dim],
            hc,
            d,
            cfg.rms_norm_eps,
        );
    }

    // 1. GPTQ-quantize `<dst>.down` (merging separate `block_inject_weight` if present)
    const h_down = hessian_scratch[0 .. (hc_dim / B) * B * B];
    try core.quant.accumulateRotatedHessiansCpu(allocator, hc_normed, t_cal, hc_dim, HINT8_SEED, h_down);
    var plan_down = try core.quant.Hint8GptqPlan.init(allocator, h_down, hc_dim, damp_ratio);
    defer plan_down.deinit(allocator);

    const down_f32 = try allocator.alloc(f32, down_rows * hc_dim);
    defer allocator.free(down_f32);
    const inject_name = std.fmt.bufPrint(&sb, "{s}.block_inject_weight.weight", .{src_prefix}) catch return error.CorruptTensorTable;
    if (use_combine and idx.get(inject_name) != null) {
        const down_src = std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down", .{src_prefix}) catch return error.CorruptTensorTable;
        try readSourceLinearRowsAsF32(allocator, idx, down_src, 0, lr, hc_dim, down_f32[0 .. lr * hc_dim]);
        const inj_name_2 = std.fmt.bufPrint(&sb, "{s}.block_inject_weight.weight", .{src_prefix}) catch return error.CorruptTensorTable;
        const inj_f32 = try readTensorAsF32Alloc(allocator, idx, inj_name_2, hc * hc_dim);
        defer allocator.free(inj_f32);
        @memcpy(down_f32[lr * hc_dim ..][0 .. hc * hc_dim], inj_f32);
    } else {
        const down_src = std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down", .{src_prefix}) catch return error.CorruptTensorTable;
        try readSourceLinearRowsAsF32(allocator, idx, down_src, 0, down_rows, hc_dim, down_f32);
    }

    const down_i8 = try allocator.alloc(i8, down_rows * hc_dim);
    defer allocator.free(down_i8);
    const down_sc = try allocator.alloc(f32, down_rows);
    defer allocator.free(down_sc);
    try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, &plan_down, down_f32, down_rows, hc_dim, HINT8_SEED, down_i8, down_sc);

    const down_pair = try findPlannedPair(name_map, std.fmt.bufPrint(&db, "{s}.down", .{dst_prefix}) catch return error.CorruptTensorTable);
    try rfrt_io.writeExactAt(out_file, io, plan_items[down_pair.w_idx].entry.data_offset, std.mem.sliceAsBytes(down_i8));
    try rfrt_io.writeExactAt(out_file, io, plan_items[down_pair.s_idx].entry.data_offset, std.mem.sliceAsBytes(down_sc));
    written[down_pair.w_idx] = true;
    written[down_pair.s_idx] = true;
    gptq_counter.* += 1;

    // Forward `hc.down` on GPU
    const hc_down = try allocator.alloc(f32, t_cal * down_rows);
    defer allocator.free(hc_down);
    try runner.prepareRotatedInput(hc_normed, t_cal, hc_dim);
    try runner.matmulPrepared(down_i8, down_sc, t_cal, down_rows, hc_dim, hc_down);

    const hc_act = try allocator.alloc(f32, t_cal * lr);
    defer allocator.free(hc_act);
    for (0..t_cal) |t| {
        const row = hc_down[t * down_rows ..][0..down_rows];
        for (0..lr) |i| {
            hc_act[t * lr + i] = @floatCast(siluF64(@as(f64, row[i]) / hc_f));
        }
        if (use_combine) {
            for (0..hc) |c| {
                inject_out[t * hc + c] = @floatCast(2.0 * sigmoidF64(@as(f64, row[lr + c]) / hc_f));
            }
        }
    }

    // 2. GPTQ-quantize `<dst>.up`
    const h_up = hessian_scratch[0 .. (lr / B) * B * B];
    try core.quant.accumulateRotatedHessiansCpu(allocator, hc_act, t_cal, lr, HINT8_SEED, h_up);
    var plan_up = try core.quant.Hint8GptqPlan.init(allocator, h_up, lr, damp_ratio);
    defer plan_up.deinit(allocator);

    const hc_up = try allocator.alloc(f32, t_cal * hc_dim);
    defer allocator.free(hc_up);
    try runner.prepareRotatedInput(hc_act, t_cal, lr);
    try quantizeWriteAndMaybeForward(
        allocator,
        io,
        idx,
        out_file,
        plan_items,
        written,
        name_map,
        runner,
        &plan_up,
        std.fmt.bufPrint(&db, "{s}.up", .{dst_prefix}) catch return error.CorruptTensorTable,
        std.fmt.bufPrint(&sb, "{s}.input_mix_weight_up", .{src_prefix}) catch return error.CorruptTensorTable,
        hc_dim,
        lr,
        t_cal,
        hc_up,
        gptq_counter,
    );

    // Mix across HC streams -> `mixed_out [t_cal, d]`
    for (0..t_cal) |t| {
        const up_row = hc_up[t * hc_dim ..][0..hc_dim];
        const norm_row = hc_normed[t * hc_dim ..][0..hc_dim];
        const dst_row = mixed_out[t * d ..][0..d];
        for (0..d) |j| {
            var acc: f64 = 0.0;
            for (0..hc) |c| {
                acc += sigmoidF64(@as(f64, up_row[c * d + j])) * @as(f64, norm_row[c * d + j]);
            }
            dst_row[j] = @floatCast(acc / hc_f);
        }
    }
}

fn streamQwen4GptqTrunk(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    lm_pfx: []const u8,
    fold_flags: NormFoldFlags,
    sharded_ngram: ?*const ShardedNgramTable,
    cfg: *const Qwen4Config,
    idx: *StreamingSafetensorsIndex,
    plan_items: []const PlannedTensor,
    written: []bool,
    out_file: *Io.File,
    opts: ConvertOptions,
) !usize {
    const t_cal = opts.calib_tokens;
    const d = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hc_dim = cfg.hcDim();
    const lr = cfg.hc_lowrank;
    const B = HINT8_BLOCK_SIZE;
    const damp = opts.gptq_damp_ratio;

    const conv_dim = cfg.gdnConvDim();
    const val_dim = cfg.gdnValueDim();
    const n_k = cfg.linear_num_key_heads;
    const n_v = cfg.linear_num_value_heads;
    const dk = cfg.linear_key_head_dim;
    const dv = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;

    const n_h = cfg.num_attention_heads;
    const n_kv = cfg.num_key_value_heads;
    const hd = cfg.head_dim;
    const rdim = cfg.rotaryDim();
    const q_dim = cfg.qDim();
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.kvDim();
    const idx_proj_out = cfg.indexerProjOutDim();

    const n_exp = cfg.num_experts;
    const top_k = cfg.num_experts_per_tok;
    const moe_ff = cfg.moe_intermediate_size;
    const sh_ff = cfg.shared_expert_intermediate_size;

    // 1. Name -> plan index lookup map
    var name_map = std.StringHashMap(usize).init(allocator);
    defer name_map.deinit();
    for (plan_items, 0..) |*it, pi| {
        try name_map.put(it.entry.name(), pi);
    }

    // 2. Initialize GPU kernel libraries + reusable staging buffers
    var photon_kernels = try PhotonKernelLib.init(device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try Qwen38KernelLib.init(device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try Int8KernelLib.init(device);
    defer int8_kernels.deinit();

    const max_in_k = @max(@max(hc_dim, val_dim), @max(q_dim, @max(d, @max(lr, @max(moe_ff, @max(sh_ff, cfg.ple_embed_dim))))));
    const max_out_n = @max(@max(hc_dim, lr + hc), @max(conv_dim, @max(q_proj_out, @max(val_dim, @max(d, @max(moe_ff, @max(sh_ff, idx_proj_out)))))));
    const max_w_elems = @max(
        @max(hc_dim * @max(lr, lr + hc), conv_dim * d),
        @max(q_proj_out * d, @max(d * val_dim, @max(d * q_dim, @max(hc_dim * cfg.ple_embed_dim, @max(sh_ff * d, moe_ff * d))))),
    );

    var runner = try GptqGpuRunner.init(
        device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        t_cal * max_in_k,
        max_w_elems,
        max_out_n,
        t_cal * max_out_n,
    );
    defer runner.deinit();

    // 3. Build calibration token IDs and initial tiled embeddings `hyper [t_cal, hc_dim]`
    const cal_tokens = try buildQ4CalibrationTokens(allocator, dir, io, src_dir, opts.calib_file, cfg.vocab_size, cfg.bos_token_id, t_cal);
    defer allocator.free(cal_tokens);

    const hyper = try allocator.alloc(f32, t_cal * hc_dim);
    defer allocator.free(hyper);
    {
        var emb_buf: [96]u8 = undefined;
        const emb_src = std.fmt.bufPrint(&emb_buf, "{s}.embed_tokens", .{lm_pfx}) catch return error.CorruptTensorTable;
        const tok_row = try allocator.alloc(f32, d);
        defer allocator.free(tok_row);
        for (cal_tokens, 0..) |tok, ti| {
            try readSourceLinearRowsAsF32(allocator, idx, emb_src, tok, 1, d, tok_row);
            for (0..hc) |c| {
                @memcpy(hyper[ti * hc_dim + c * d ..][0..d], tok_row);
            }
        }
    }

    const mixed = try allocator.alloc(f32, t_cal * d);
    defer allocator.free(mixed);
    const sub_out = try allocator.alloc(f32, t_cal * d);
    defer allocator.free(sub_out);
    const inject = try allocator.alloc(f32, t_cal * hc);
    defer allocator.free(inject);
    const hessian_scratch = try allocator.alloc(f64, (max_in_k / B) * B * B);
    defer allocator.free(hessian_scratch);

    // GDN GPU scratch buffers
    var gdn_qkv_buf = try device.allocShared(t_cal * conv_dim * @sizeOf(f32));
    defer gdn_qkv_buf.deinit();
    var gdn_qkv_conv_buf = try device.allocPrivate(t_cal * conv_dim * @sizeOf(f32));
    defer gdn_qkv_conv_buf.deinit();
    var gdn_z_buf = try device.allocShared(t_cal * val_dim * @sizeOf(f32));
    defer gdn_z_buf.deinit();
    var gdn_a_buf = try device.allocShared(t_cal * n_v * @sizeOf(f32));
    defer gdn_a_buf.deinit();
    var gdn_b_buf = try device.allocShared(t_cal * n_v * @sizeOf(f32));
    defer gdn_b_buf.deinit();
    var gdn_out_buf = try device.allocShared(t_cal * val_dim * @sizeOf(f32));
    defer gdn_out_buf.deinit();
    var gdn_conv_state = try device.allocShared(conv_dim * ck * @sizeOf(f32));
    defer gdn_conv_state.deinit();
    var gdn_ssm_state = try device.allocShared(n_v * dk * dv * @sizeOf(f32));
    defer gdn_ssm_state.deinit();

    // QSA GPU scratch buffers
    var q_gate_buf = try device.allocShared(t_cal * q_proj_out * @sizeOf(f32));
    defer q_gate_buf.deinit();
    var q_buf = try device.allocPrivate(t_cal * q_dim * @sizeOf(f32));
    defer q_buf.deinit();
    var gate_buf = try device.allocPrivate(t_cal * q_dim * @sizeOf(f32));
    defer gate_buf.deinit();
    var k_buf = try device.allocShared(t_cal * kv_dim * @sizeOf(f32));
    defer k_buf.deinit();
    var v_buf = try device.allocShared(t_cal * kv_dim * @sizeOf(f32));
    defer v_buf.deinit();
    var attn_out_buf = try device.allocShared(t_cal * q_dim * @sizeOf(f32));
    defer attn_out_buf.deinit();

    // MoE reusable host scratch
    const sh_gate_act = try allocator.alloc(f32, t_cal * sh_ff);
    defer allocator.free(sh_gate_act);
    const sh_up_act = try allocator.alloc(f32, t_cal * sh_ff);
    defer allocator.free(sh_up_act);
    const sh_out = try allocator.alloc(f32, t_cal * d);
    defer allocator.free(sh_out);
    const exp_w_f32 = try allocator.alloc(f32, @max(moe_ff * d, d * moe_ff));
    defer allocator.free(exp_w_f32);
    const exp_gate_i8 = try allocator.alloc(i8, moe_ff * d);
    defer allocator.free(exp_gate_i8);
    const exp_gate_sc = try allocator.alloc(f32, moe_ff);
    defer allocator.free(exp_gate_sc);
    const exp_up_i8 = try allocator.alloc(i8, moe_ff * d);
    defer allocator.free(exp_up_i8);
    const exp_up_sc = try allocator.alloc(f32, moe_ff);
    defer allocator.free(exp_up_sc);
    const exp_down_i8 = try allocator.alloc(i8, d * moe_ff);
    defer allocator.free(exp_down_i8);
    const exp_down_sc = try allocator.alloc(f32, d);
    defer allocator.free(exp_down_sc);

    const h_expert_d = try allocator.alloc(f64, (d / B) * B * B);
    defer allocator.free(h_expert_d);
    const h_expert_down = try allocator.alloc(f64, (moe_ff / B) * B * B);
    defer allocator.free(h_expert_down);
    const zero_h_down = try allocator.alloc(f64, (moe_ff / B) * B * B);
    defer allocator.free(zero_h_down);
    @memset(zero_h_down, 0.0);
    var rtn_down_plan = try core.quant.Hint8GptqPlan.init(allocator, zero_h_down, moe_ff, damp);
    defer rtn_down_plan.deinit(allocator);

    var gptq_tensors: usize = 0;
    var dp_buf: [64]u8 = undefined;
    var sp_buf: [128]u8 = undefined;
    var db: [128]u8 = undefined;
    var sb: [192]u8 = undefined;

    for (0..cfg.num_hidden_layers) |li| {
        const dp = std.fmt.bufPrint(&dp_buf, "L{d}", .{li}) catch unreachable;
        const sp = std.fmt.bufPrint(&sp_buf, "{s}.layers.{d}", .{ lm_pfx, li }) catch unreachable;

        // 4a. Optional PLE injection before `ple_layer_idx`
        if (cfg.has_ple and li == cfg.ple_layer_idx) {
            var ple_sp_buf: [128]u8 = undefined;
            const ple_sp = std.fmt.bufPrint(&ple_sp_buf, "{s}.layers.{d}.ple", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
            const hash_spec = config_mod.EngramHashSpec.init(cfg, 0);
            const n_heads_ple = cfg.ngramHeads();
            const hdim_ple = cfg.ngramHeadDim();
            const hist_len = cfg.ngram_size - 1;
            var ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(cfg.eos_token_id);

            const ple_emb = try allocator.alloc(f32, t_cal * cfg.ple_embed_dim);
            defer allocator.free(ple_emb);
            for (cal_tokens, 0..) |tok, ti| {
                var rows_h: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
                hash_spec.hashStep(tok, ple_prev[0..hist_len], rows_h[0..n_heads_ple]);
                if (hist_len > 1) {
                    for (0..hist_len - 1) |hi| ple_prev[hi] = ple_prev[hi + 1];
                }
                if (hist_len > 0) ple_prev[hist_len - 1] = tok;

                for (0..n_heads_ple) |h| {
                    const dst_h = ple_emb[ti * cfg.ple_embed_dim + h * hdim_ple ..][0..hdim_ple];
                    if (sharded_ngram) |sn| {
                        try sn.readHeadRowAsF32(idx, h, rows_h[h], dst_h);
                    } else {
                        const tbl_pfx = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_embedding.{d}", .{ ple_sp, h }) catch return error.CorruptTensorTable;
                        try readSourceLinearRowsAsF32(
                            allocator,
                            idx,
                            tbl_pfx,
                            @intCast(rows_h[h]),
                            1,
                            hdim_ple,
                            dst_h,
                        );
                    }
                }
            }

            const h_ple = hessian_scratch[0 .. (cfg.ple_embed_dim / B) * B * B];
            try core.quant.accumulateRotatedHessiansCpu(allocator, ple_emb, t_cal, cfg.ple_embed_dim, HINT8_SEED, h_ple);
            var plan_ple = try core.quant.Hint8GptqPlan.init(allocator, h_ple, cfg.ple_embed_dim, damp);
            defer plan_ple.deinit(allocator);

            const ple_key_raw = try allocator.alloc(f32, t_cal * hc_dim);
            defer allocator.free(ple_key_raw);
            const ple_val = try allocator.alloc(f32, t_cal * d);
            defer allocator.free(ple_val);

            try runner.prepareRotatedInput(ple_emb, t_cal, cfg.ple_embed_dim);
            try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_ple, "ple.key_proj", std.fmt.bufPrint(&sb, "{s}.key_proj", .{ple_sp}) catch return error.CorruptTensorTable, hc_dim, cfg.ple_embed_dim, t_cal, ple_key_raw, &gptq_tensors);
            try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_ple, "ple.value_proj", std.fmt.bufPrint(&sb, "{s}.value_proj", .{ple_sp}) catch return error.CorruptTensorTable, d, cfg.ple_embed_dim, t_cal, ple_val, &gptq_tensors);

            // Exact PLE forward update on `hyper`
            const nk = try readNormAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.norm_key.weight", .{ple_sp}) catch return error.CorruptTensorTable, hc_dim, fold_flags.ple_norm);
            defer allocator.free(nk);
            const nq = try readNormAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.norm_query.weight", .{ple_sp}) catch return error.CorruptTensorTable, hc_dim, fold_flags.ple_norm);
            defer allocator.free(nq);
            const nc = try readNormAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.norm_conv.weight", .{ple_sp}) catch return error.CorruptTensorTable, hc_dim, fold_flags.ple_norm);
            defer allocator.free(nc);
            const cw = try readTensorAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.conv1d.weight", .{ple_sp}) catch return error.CorruptTensorTable, hc_dim * cfg.ple_conv_kernel_size);
            defer allocator.free(cw);

            const state_len = cfg.pleConvStateLen();
            const ple_conv_state = try allocator.alloc(f32, state_len * hc_dim);
            defer allocator.free(ple_conv_state);
            @memset(ple_conv_state, 0.0);

            const key_norm = try allocator.alloc(f32, hc_dim);
            defer allocator.free(key_norm);
            const query_norm = try allocator.alloc(f32, hc_dim);
            defer allocator.free(query_norm);
            const gated = try allocator.alloc(f32, hc_dim);
            defer allocator.free(gated);
            const conv_in = try allocator.alloc(f32, hc_dim);
            defer allocator.free(conv_in);

            const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
            const pk = cfg.ple_conv_kernel_size;
            const dil = cfg.ngram_size;
            for (0..t_cal) |ti| {
                const hyp_t = hyper[ti * hc_dim ..][0..hc_dim];
                cpu_oracle.groupRmsNormF64(ple_key_raw[ti * hc_dim ..][0..hc_dim], nk, key_norm, hc, d, cfg.rms_norm_eps);
                cpu_oracle.groupRmsNormF64(hyp_t, nq, query_norm, hc, d, cfg.rms_norm_eps);
                const val_t = ple_val[ti * d ..][0..d];
                for (0..hc) |c| {
                    const off = c * d;
                    var dot: f64 = 0.0;
                    for (0..d) |j| dot += @as(f64, key_norm[off + j]) * @as(f64, query_norm[off + j]);
                    const raw_g = dot * inv_sqrt_d;
                    const sign_g: f64 = if (raw_g > 0.0) 1.0 else if (raw_g < 0.0) -1.0 else 0.0;
                    const g_sig = sigmoidF64(@sqrt(@max(@abs(raw_g), 1e-6)) * sign_g);
                    for (0..d) |j| gated[off + j] = @floatCast(g_sig * @as(f64, val_t[j]));
                }
                cpu_oracle.groupRmsNormF64(gated, nc, conv_in, hc, d, cfg.rms_norm_eps);
                for (0..hc_dim) |ch| {
                    var acc: f64 = 0.0;
                    for (0..pk - 1) |tt| {
                        acc += @as(f64, ple_conv_state[(tt * dil) * hc_dim + ch]) * @as(f64, cw[ch * pk + tt]);
                    }
                    acc += @as(f64, conv_in[ch]) * @as(f64, cw[ch * pk + (pk - 1)]);
                    hyp_t[ch] = @floatCast(@as(f64, hyp_t[ch]) + @as(f64, gated[ch]) + siluF64(acc));
                }
                if (state_len > 1) {
                    std.mem.copyForwards(f32, ple_conv_state[0 .. (state_len - 1) * hc_dim], ple_conv_state[hc_dim .. state_len * hc_dim]);
                }
                @memcpy(ple_conv_state[(state_len - 1) * hc_dim ..][0..hc_dim], conv_in);
            }
        }

        // 4b. Attention Hyper-Connection
        try runHcGptqAndForward(
            allocator,
            io,
            cfg,
            idx,
            out_file,
            plan_items,
            written,
            &name_map,
            &runner,
            hessian_scratch,
            std.fmt.bufPrint(&db, "{s}.attn_hc", .{dp}) catch unreachable,
            std.fmt.bufPrint(&sb, "{s}.attn_hyper_connection", .{sp}) catch unreachable,
            true,
            fold_flags.hc_norm,
            damp,
            t_cal,
            hyper,
            mixed,
            inject,
            &gptq_tensors,
        );

        // 4c. Attention Sublayer (GDN or QSA)
        const h_d = hessian_scratch[0 .. (d / B) * B * B];
        try core.quant.accumulateRotatedHessiansCpu(allocator, mixed, t_cal, d, HINT8_SEED, h_d);
        var plan_attn_in = try core.quant.Hint8GptqPlan.init(allocator, h_d, d, damp);
        defer plan_attn_in.deinit(allocator);
        try runner.prepareRotatedInput(mixed, t_cal, d);

        switch (cfg.layer_types[li]) {
            .linear_attention => {
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.gdn.qkv", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_qkv", .{sp}) catch unreachable, conv_dim, d, t_cal, (try gdn_qkv_buf.asSliceMut(f32))[0 .. t_cal * conv_dim], &gptq_tensors);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.gdn.z", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_z", .{sp}) catch unreachable, val_dim, d, t_cal, (try gdn_z_buf.asSliceMut(f32))[0 .. t_cal * val_dim], &gptq_tensors);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.gdn.b", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_b", .{sp}) catch unreachable, n_v, d, t_cal, (try gdn_b_buf.asSliceMut(f32))[0 .. t_cal * n_v], &gptq_tensors);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.gdn.a", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_a", .{sp}) catch unreachable, n_v, d, t_cal, (try gdn_a_buf.asSliceMut(f32))[0 .. t_cal * n_v], &gptq_tensors);

                const conv1d_h = try readTensorAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.linear_attn.conv1d.weight", .{sp}) catch unreachable, conv_dim * ck);
                defer allocator.free(conv1d_h);
                var conv1d_gpu = try qwen38.gdn_metal.uploadF32Buffer(device, conv1d_h, .private);
                defer conv1d_gpu.deinit();
                const a_log_h = try readTensorAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.linear_attn.A_log", .{sp}) catch unreachable, n_v);
                defer allocator.free(a_log_h);
                var a_log_gpu = try qwen38.gdn_metal.uploadF32Buffer(device, a_log_h, .private);
                defer a_log_gpu.deinit();
                const dt_bias_h = try readTensorAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.linear_attn.dt_bias", .{sp}) catch unreachable, n_v);
                defer allocator.free(dt_bias_h);
                var dt_bias_gpu = try qwen38.gdn_metal.uploadF32Buffer(device, dt_bias_h, .private);
                defer dt_bias_gpu.deinit();
                const gdn_norm_h = try readTensorAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.linear_attn.norm.weight", .{sp}) catch unreachable, dv);
                defer allocator.free(gdn_norm_h);
                var gdn_norm_gpu = try qwen38.gdn_metal.uploadF32Buffer(device, gdn_norm_h, .private);
                defer gdn_norm_gpu.deinit();

                @memset(try gdn_conv_state.asBytesMut(), 0);
                @memset(try gdn_ssm_state.asBytesMut(), 0);

                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try qwen38_kernels.encodeGdnConv1dSilu(&enc, BufferSlice.whole(&gdn_qkv_buf), BufferSlice.whole(&conv1d_gpu), BufferSlice.whole(&gdn_conv_state), BufferSlice.whole(&gdn_qkv_conv_buf), t_cal, conv_dim, ck);
                    enc.memoryBarrier();
                    try qwen38_kernels.encodeGdnStepOrPrefillWithGate(&enc, BufferSlice.whole(&gdn_qkv_conv_buf), BufferSlice.whole(&gdn_z_buf), BufferSlice.whole(&gdn_a_buf), BufferSlice.whole(&gdn_b_buf), BufferSlice.whole(&a_log_gpu), BufferSlice.whole(&dt_bias_gpu), BufferSlice.whole(&gdn_norm_gpu), BufferSlice.whole(&gdn_ssm_state), BufferSlice.whole(&gdn_out_buf), t_cal, n_k, n_v, dk, dv, cfg.rms_norm_eps, t_cal >= 8, gate_mode);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "qwen4_gptq_gdn_core");
                }

                const gdn_out_host = (try gdn_out_buf.asSliceConst(f32))[0 .. t_cal * val_dim];
                const h_val = hessian_scratch[0 .. (val_dim / B) * B * B];
                try core.quant.accumulateRotatedHessiansCpu(allocator, gdn_out_host, t_cal, val_dim, HINT8_SEED, h_val);
                var plan_gdn_out = try core.quant.Hint8GptqPlan.init(allocator, h_val, val_dim, damp);
                defer plan_gdn_out.deinit(allocator);

                try runner.prepareRotatedInput(gdn_out_host, t_cal, val_dim);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_gdn_out, std.fmt.bufPrint(&db, "{s}.gdn.out", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.out_proj", .{sp}) catch unreachable, d, val_dim, t_cal, sub_out, &gptq_tensors);
            },
            .full_attention => {
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.attn.q", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_proj", .{sp}) catch unreachable, q_proj_out, d, t_cal, (try q_gate_buf.asSliceMut(f32))[0 .. t_cal * q_proj_out], &gptq_tensors);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.attn.k", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_proj", .{sp}) catch unreachable, kv_dim, d, t_cal, (try k_buf.asSliceMut(f32))[0 .. t_cal * kv_dim], &gptq_tensors);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.attn.v", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.v_proj", .{sp}) catch unreachable, kv_dim, d, t_cal, (try v_buf.asSliceMut(f32))[0 .. t_cal * kv_dim], &gptq_tensors);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_in, std.fmt.bufPrint(&db, "{s}.attn.idx_qk", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.index_qk_proj", .{sp}) catch unreachable, idx_proj_out, d, t_cal, null, &gptq_tensors);

                const q_norm_h = try readNormAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.self_attn.q_norm.weight", .{sp}) catch unreachable, hd, fold_flags.qk_norm);
                defer allocator.free(q_norm_h);
                var q_norm_gpu = try qwen38.gdn_metal.uploadF32Buffer(device, q_norm_h, .private);
                defer q_norm_gpu.deinit();
                const k_norm_h = try readNormAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.self_attn.k_norm.weight", .{sp}) catch unreachable, hd, fold_flags.qk_norm);
                defer allocator.free(k_norm_h);
                var k_norm_gpu = try qwen38.gdn_metal.uploadF32Buffer(device, k_norm_h, .private);
                defer k_norm_gpu.deinit();

                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&q_gate_buf), BufferSlice.whole(&q_buf), BufferSlice.whole(&gate_buf), t_cal, n_h, hd);
                    enc.memoryBarrier();
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&q_norm_gpu), BufferSlice.whole(&q_buf), t_cal * n_h, hd, cfg.rms_norm_eps);
                    try photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&k_buf), BufferSlice.whole(&k_norm_gpu), BufferSlice.whole(&k_buf), t_cal * n_kv, hd, cfg.rms_norm_eps);
                    enc.memoryBarrier();
                    try qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&q_buf), t_cal, n_h, hd, rdim, 0, cfg.rope_theta);
                    try qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&k_buf), t_cal, n_kv, hd, rdim, 0, cfg.rope_theta);
                    enc.memoryBarrier();
                    try photon_kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&attn_out_buf), t_cal, t_cal, n_h, n_kv, hd, 0);
                    enc.memoryBarrier();
                    try qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&attn_out_buf), BufferSlice.whole(&gate_buf), t_cal * q_dim);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "qwen4_gptq_qsa_core");
                }

                const attn_out_host = (try attn_out_buf.asSliceConst(f32))[0 .. t_cal * q_dim];
                const h_q = hessian_scratch[0 .. (q_dim / B) * B * B];
                try core.quant.accumulateRotatedHessiansCpu(allocator, attn_out_host, t_cal, q_dim, HINT8_SEED, h_q);
                var plan_attn_o = try core.quant.Hint8GptqPlan.init(allocator, h_q, q_dim, damp);
                defer plan_attn_o.deinit(allocator);

                try runner.prepareRotatedInput(attn_out_host, t_cal, q_dim);
                try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_attn_o, std.fmt.bufPrint(&db, "{s}.attn.o", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.o_proj", .{sp}) catch unreachable, d, q_dim, t_cal, sub_out, &gptq_tensors);
            },
        }

        // Inject attention `sub_out` into `hyper`
        for (0..t_cal) |t| {
            const so = sub_out[t * d ..][0..d];
            for (0..hc) |c| {
                const g = inject[t * hc + c];
                const dst_h = hyper[t * hc_dim + c * d ..][0..d];
                for (0..d) |j| dst_h[j] += g * so[j];
            }
        }

        // 4d. MLP Hyper-Connection
        try runHcGptqAndForward(
            allocator,
            io,
            cfg,
            idx,
            out_file,
            plan_items,
            written,
            &name_map,
            &runner,
            hessian_scratch,
            std.fmt.bufPrint(&db, "{s}.mlp_hc", .{dp}) catch unreachable,
            std.fmt.bufPrint(&sb, "{s}.mlp_hyper_connection", .{sp}) catch unreachable,
            true,
            fold_flags.hc_norm,
            damp,
            t_cal,
            hyper,
            mixed,
            inject,
            &gptq_tensors,
        );

        // 4e. MoE Sublayer (Shared Expert + Routed Experts)
        try core.quant.accumulateRotatedHessiansCpu(allocator, mixed, t_cal, d, HINT8_SEED, h_d);
        var plan_moe_in = try core.quant.Hint8GptqPlan.init(allocator, h_d, d, damp);
        defer plan_moe_in.deinit(allocator);
        try runner.prepareRotatedInput(mixed, t_cal, d);
        const mixed_rot_host = (try runner.x_rot_buf.asSliceConst(f32))[0 .. t_cal * d];

        // Shared expert GPTQ + forward
        try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_moe_in, std.fmt.bufPrint(&db, "{s}.moe.sh_gate", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.gate_proj", .{sp}) catch unreachable, sh_ff, d, t_cal, sh_gate_act, &gptq_tensors);
        try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_moe_in, std.fmt.bufPrint(&db, "{s}.moe.sh_up", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.up_proj", .{sp}) catch unreachable, sh_ff, d, t_cal, sh_up_act, &gptq_tensors);
        for (0..t_cal * sh_ff) |i| {
            sh_gate_act[i] = @floatCast(siluF64(@as(f64, sh_gate_act[i])) * @as(f64, sh_up_act[i]));
        }

        const h_sh = hessian_scratch[0 .. (sh_ff / B) * B * B];
        try core.quant.accumulateRotatedHessiansCpu(allocator, sh_gate_act, t_cal, sh_ff, HINT8_SEED, h_sh);
        var plan_sh_down = try core.quant.Hint8GptqPlan.init(allocator, h_sh, sh_ff, damp);
        defer plan_sh_down.deinit(allocator);
        try runner.prepareRotatedInput(sh_gate_act, t_cal, sh_ff);
        try quantizeWriteAndMaybeForward(allocator, io, idx, out_file, plan_items, written, &name_map, &runner, &plan_sh_down, std.fmt.bufPrint(&db, "{s}.moe.sh_down", .{dp}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.down_proj", .{sp}) catch unreachable, d, sh_ff, t_cal, sh_out, &gptq_tensors);

        // Shared expert gate -> initialize `sub_out` with gated shared expert output
        const sh_egate = try allocator.alloc(f32, d);
        defer allocator.free(sh_egate);
        try readSourceLinearRowsAsF32(allocator, idx, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert_gate", .{sp}) catch unreachable, 0, 1, d, sh_egate);
        for (0..t_cal) |t| {
            var dot: f64 = 0.0;
            const x_row = mixed[t * d ..][0..d];
            for (0..d) |j| dot += @as(f64, sh_egate[j]) * @as(f64, x_row[j]);
            const sig: f32 = @floatCast(sigmoidF64(dot));
            for (0..d) |j| sub_out[t * d + j] = sig * sh_out[t * d + j];
        }

        // Router top-K assignment across all `t_cal` tokens
        const router_w = try readTensorAsF32Alloc(allocator, idx, std.fmt.bufPrint(&sb, "{s}.mlp.gate.weight", .{sp}) catch unreachable, n_exp * d);
        defer allocator.free(router_w);

        const exp_toks = try allocator.alloc(std.ArrayList(u32), n_exp);
        defer {
            for (exp_toks) |*l| l.deinit(allocator);
            allocator.free(exp_toks);
        }
        const exp_wts = try allocator.alloc(std.ArrayList(f32), n_exp);
        defer {
            for (exp_wts) |*l| l.deinit(allocator);
            allocator.free(exp_wts);
        }
        for (0..n_exp) |e| {
            exp_toks[e] = .empty;
            exp_wts[e] = .empty;
        }

        const RouterItem = struct { idx: usize, val: f64 };
        const router_items = try allocator.alloc(RouterItem, n_exp);
        defer allocator.free(router_items);
        for (0..t_cal) |t| {
            const x_row = mixed[t * d ..][0..d];
            for (0..n_exp) |e| {
                const rw = router_w[e * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, rw[j]) * @as(f64, x_row[j]);
                router_items[e] = .{ .idx = e, .val = dot };
            }
            std.mem.sort(RouterItem, router_items, {}, struct {
                fn gt(_: void, a: RouterItem, b: RouterItem) bool {
                    if (a.val != b.val) return a.val > b.val;
                    return a.idx < b.idx;
                }
            }.gt);
            var max_v = router_items[0].val;
            for (1..top_k) |ki| {
                if (router_items[ki].val > max_v) max_v = router_items[ki].val;
            }
            var sum_e: f64 = 0.0;
            var wts: [32]f64 = @splat(0.0);
            for (0..top_k) |ki| {
                wts[ki] = @exp(router_items[ki].val - max_v);
                sum_e += wts[ki];
            }
            for (0..top_k) |ki| {
                const e = router_items[ki].idx;
                try exp_toks[e].append(allocator, @intCast(t));
                try exp_wts[e].append(allocator, @floatCast(wts[ki] / sum_e));
            }
        }

        // Re-prepare rotated `mixed_rot` in case `runner.x_rot_buf` was overwritten by `sh_down`
        try runner.prepareRotatedInput(mixed, t_cal, d);
        const mixed_rot_copy = try allocator.dupe(f32, mixed_rot_host);
        defer allocator.free(mixed_rot_copy);

        // Routed experts: GPTQ all experts when `gptq_scope == .all`, or fast-propagate active experts when `.trunk`
        const eg_pair = try findPlannedPair(&name_map, std.fmt.bufPrint(&db, "{s}.moe.exp_gate", .{dp}) catch unreachable);
        const eu_pair = try findPlannedPair(&name_map, std.fmt.bufPrint(&db, "{s}.moe.exp_up", .{dp}) catch unreachable);
        const ed_pair = try findPlannedPair(&name_map, std.fmt.bufPrint(&db, "{s}.moe.exp_down", .{dp}) catch unreachable);
        const do_moe_gptq = (opts.gptq_scope == .all);

        for (0..n_exp) |e| {
            const toks = exp_toks[e].items;
            const wts = exp_wts[e].items;
            const m_e = toks.len;
            if (!do_moe_gptq and m_e == 0) continue;

            // Choose expert input plan: blended local+global when well-populated (>= 64 tokens to avoid
            // rank-deficient 256x256 Hessians), else global layer manifold
            var local_plan_opt: ?core.quant.Hint8GptqPlan = null;
            defer if (local_plan_opt) |*lp| lp.deinit(allocator);
            const in_plan: *const core.quant.Hint8GptqPlan = if (do_moe_gptq and m_e >= 64) blk: {
                try core.quant.accumulateRotatedHessiansSelectedCpu(allocator, mixed, toks, d, HINT8_SEED, h_expert_d);
                core.quant.blendHessiansInPlace(h_expert_d, h_d, 0.25);
                local_plan_opt = try core.quant.Hint8GptqPlan.init(allocator, h_expert_d, d, damp);
                break :blk &local_plan_opt.?;
            } else &plan_moe_in;

            // Gate & Up projections for expert `e`
            try readExpertLinearAsF32(allocator, idx, sp, .gate, e, moe_ff, d, exp_w_f32[0 .. moe_ff * d]);
            try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, in_plan, exp_w_f32[0 .. moe_ff * d], moe_ff, d, HINT8_SEED, exp_gate_i8, exp_gate_sc);
            if (do_moe_gptq) {
                try rfrt_io.writeExactAt(out_file, io, plan_items[eg_pair.w_idx].entry.data_offset + @as(u64, e) * @as(u64, moe_ff * d), std.mem.sliceAsBytes(exp_gate_i8));
                try rfrt_io.writeExactAt(out_file, io, plan_items[eg_pair.s_idx].entry.data_offset + @as(u64, e) * @as(u64, moe_ff * 4), std.mem.sliceAsBytes(exp_gate_sc));
            }

            try readExpertLinearAsF32(allocator, idx, sp, .up, e, moe_ff, d, exp_w_f32[0 .. moe_ff * d]);
            try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, in_plan, exp_w_f32[0 .. moe_ff * d], moe_ff, d, HINT8_SEED, exp_up_i8, exp_up_sc);
            if (do_moe_gptq) {
                try rfrt_io.writeExactAt(out_file, io, plan_items[eu_pair.w_idx].entry.data_offset + @as(u64, e) * @as(u64, moe_ff * d), std.mem.sliceAsBytes(exp_up_i8));
                try rfrt_io.writeExactAt(out_file, io, plan_items[eu_pair.s_idx].entry.data_offset + @as(u64, e) * @as(u64, moe_ff * 4), std.mem.sliceAsBytes(exp_up_sc));
            }

            // Compute expert SwiGLU activations `act_e [m_e, moe_ff]` if this expert was routed any tokens
            var act_e_opt: ?[]f32 = null;
            defer if (act_e_opt) |a| allocator.free(a);
            if (m_e > 0) {
                const x_e_rot = try allocator.alloc(f32, m_e * d);
                defer allocator.free(x_e_rot);
                for (toks, 0..) |ti, si| {
                    @memcpy(x_e_rot[si * d ..][0..d], mixed_rot_copy[@as(usize, ti) * d ..][0..d]);
                }
                const g_e = try allocator.alloc(f32, m_e * moe_ff);
                errdefer allocator.free(g_e);
                const u_e = try allocator.alloc(f32, m_e * moe_ff);
                defer allocator.free(u_e);
                matmulPreRotatedHint8PcCpu(x_e_rot, exp_gate_i8, exp_gate_sc, g_e, m_e, moe_ff, d);
                matmulPreRotatedHint8PcCpu(x_e_rot, exp_up_i8, exp_up_sc, u_e, m_e, moe_ff, d);
                for (0..m_e * moe_ff) |i| {
                    g_e[i] = @floatCast(siluF64(@as(f64, g_e[i])) * @as(f64, u_e[i]));
                }
                act_e_opt = g_e;
            }

            // Down projection for expert `e` (GPTQ only when routed >= 64 tokens; RTN fallback for sparse experts)
            try readExpertLinearAsF32(allocator, idx, sp, .down, e, d, moe_ff, exp_w_f32[0 .. d * moe_ff]);
            var down_plan_opt: ?core.quant.Hint8GptqPlan = null;
            defer if (down_plan_opt) |*dp_e| dp_e.deinit(allocator);
            const down_plan: *const core.quant.Hint8GptqPlan = if (do_moe_gptq and m_e >= 64) blk: {
                try core.quant.accumulateRotatedHessiansCpu(allocator, act_e_opt.?, m_e, moe_ff, HINT8_SEED, h_expert_down);
                down_plan_opt = try core.quant.Hint8GptqPlan.init(allocator, h_expert_down, moe_ff, damp);
                break :blk &down_plan_opt.?;
            } else &rtn_down_plan;

            try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, down_plan, exp_w_f32[0 .. d * moe_ff], d, moe_ff, HINT8_SEED, exp_down_i8, exp_down_sc);
            if (do_moe_gptq) {
                try rfrt_io.writeExactAt(out_file, io, plan_items[ed_pair.w_idx].entry.data_offset + @as(u64, e) * @as(u64, d * moe_ff), std.mem.sliceAsBytes(exp_down_i8));
                try rfrt_io.writeExactAt(out_file, io, plan_items[ed_pair.s_idx].entry.data_offset + @as(u64, e) * @as(u64, d * 4), std.mem.sliceAsBytes(exp_down_sc));
            }

            if (m_e > 0) {
                const act_e = act_e_opt.?;
                const act_e_rot = try allocator.alloc(f32, m_e * moe_ff);
                defer allocator.free(act_e_rot);
                const num_down_blocks = moe_ff / B;
                for (0..m_e) |si| {
                    for (0..num_down_blocks) |g| {
                        const col_base = g * B;
                        const src_blk: *const [B]f32 = act_e[si * moe_ff + col_base ..][0..B];
                        const dst_blk: *[B]f32 = act_e_rot[si * moe_ff + col_base ..][0..B];
                        core.quant.rotateHint8BlockForward(src_blk, dst_blk, col_base, HINT8_SEED);
                    }
                }
                const out_e = try allocator.alloc(f32, m_e * d);
                defer allocator.free(out_e);
                matmulPreRotatedHint8PcCpu(act_e_rot, exp_down_i8, exp_down_sc, out_e, m_e, d, moe_ff);
                for (toks, wts, 0..) |ti, wt, si| {
                    const dst_row = sub_out[@as(usize, ti) * d ..][0..d];
                    const src_row = out_e[si * d ..][0..d];
                    for (0..d) |j| dst_row[j] += wt * src_row[j];
                }
            }
        }
        if (do_moe_gptq) {
            written[eg_pair.w_idx] = true;
            written[eg_pair.s_idx] = true;
            written[eu_pair.w_idx] = true;
            written[eu_pair.s_idx] = true;
            written[ed_pair.w_idx] = true;
            written[ed_pair.s_idx] = true;
            gptq_tensors += 3;
        }

        // Inject MoE `sub_out` into `hyper`
        for (0..t_cal) |t| {
            const so = sub_out[t * d ..][0..d];
            for (0..hc) |c| {
                const g = inject[t * hc + c];
                const dst_h = hyper[t * hc_dim + c * d ..][0..d];
                for (0..d) |j| dst_h[j] += g * so[j];
            }
        }

        if (opts.log_progress and ((li + 1) % 4 == 0 or li + 1 == cfg.num_hidden_layers)) {
            std.debug.print("  [qwen4-gptq] layer {d}/{d} quantized ({d} HINT8-PC matrices)\n", .{ li + 1, cfg.num_hidden_layers, gptq_tensors });
        }
    }

    // 5. Final Hyper-Connection Mixer (`hc_mixer`)
    try runHcGptqAndForward(
        allocator,
        io,
        cfg,
        idx,
        out_file,
        plan_items,
        written,
        &name_map,
        &runner,
        hessian_scratch,
        "hc_mixer",
        std.fmt.bufPrint(&sb, "{s}.hyper_connection_mixer", .{lm_pfx}) catch unreachable,
        false,
        fold_flags.hc_norm,
        damp,
        t_cal,
        hyper,
        mixed,
        inject,
        &gptq_tensors,
    );

    // 6. Chunked Streaming GPTQ for `lm_head` (bounded ~32 MiB host RAM even for vocab=248,320!)
    if (!cfg.tie_word_embeddings) {
        const h_lm = hessian_scratch[0 .. (d / B) * B * B];
        try core.quant.accumulateRotatedHessiansCpu(allocator, mixed, t_cal, d, HINT8_SEED, h_lm);
        var plan_lm = try core.quant.Hint8GptqPlan.init(allocator, h_lm, d, damp);
        defer plan_lm.deinit(allocator);

        const lm_pair = try findPlannedPair(&name_map, "lm_head");
        const chunk_rows: usize = @min(cfg.vocab_size, @as(usize, 4096));
        const chunk_f32 = try allocator.alloc(f32, chunk_rows * d);
        defer allocator.free(chunk_f32);
        const chunk_i8 = try allocator.alloc(i8, chunk_rows * d);
        defer allocator.free(chunk_i8);
        const chunk_sc = try allocator.alloc(f32, chunk_rows);
        defer allocator.free(chunk_sc);

        var r0: usize = 0;
        while (r0 < cfg.vocab_size) {
            const rc: usize = @min(chunk_rows, cfg.vocab_size - r0);
            try readSourceLinearRowsAsF32(allocator, idx, "lm_head", r0, rc, d, chunk_f32[0 .. rc * d]);
            try core.quant.packHint8PcGptqWithPlanSplitCpu(allocator, &plan_lm, chunk_f32[0 .. rc * d], rc, d, HINT8_SEED, chunk_i8[0 .. rc * d], chunk_sc[0..rc]);
            try rfrt_io.writeExactAt(out_file, io, plan_items[lm_pair.w_idx].entry.data_offset + @as(u64, r0) * @as(u64, d), std.mem.sliceAsBytes(chunk_i8[0 .. rc * d]));
            try rfrt_io.writeExactAt(out_file, io, plan_items[lm_pair.s_idx].entry.data_offset + @as(u64, r0) * 4, std.mem.sliceAsBytes(chunk_sc[0..rc]));
            r0 += rc;
        }
        written[lm_pair.w_idx] = true;
        written[lm_pair.s_idx] = true;
        gptq_tensors += 1;
    }

    return gptq_tensors;
}
