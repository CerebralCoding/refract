const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const wsp = @import("../conversion/wsp.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const rfrt_io = @import("rfrt_io.zig");
const metal_kernels = @import("metal_kernels.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const MuseConfig = config_mod.MuseConfig;
const MuseKernelLib = metal_kernels.MuseKernelLib;
const MuseDType = rfrt_io.MuseDType;
const MuseTensorEntry = rfrt_io.MuseTensorEntry;
const AFFINE_GROUP_SIZE = config_mod.AFFINE_GROUP_SIZE;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;
const HINT8_SEED = config_mod.HINT8_SEED;

const GPU_CHUNK_MAX_BYTES: usize = 64 * 1024 * 1024;

pub const ConvertOptions = struct {
    dflash2_dir: ?[]const u8 = null,
    include_vision: bool = true,
    log_progress: bool = true,
};

pub const ConvertReport = struct {
    total_tensors: usize,
    file_size: u64,
    has_vision: bool,
    vision_tensors: usize,
    vision_bytes: u64,
    has_dflash2: bool,
    dflash2_tensors: usize,
    dflash2_bytes: u64,
    sha256: [32]u8,
    elapsed_ms: f64,
};

const SrcDType = enum {
    f32,
    f16,
    bf16,

    fn fromStr(s: []const u8) !SrcDType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        return error.UnsupportedDType;
    }
};

const ShardTensorLoc = struct {
    shard_idx: usize,
    dtype: SrcDType,
    rank: u8,
    dims: [5]usize,
    file_offset: u64,
    byte_len: u64,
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

    fn openModelDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !StreamingSafetensorsIndex {
        var idx = StreamingSafetensorsIndex.init(allocator, io);
        errdefer idx.deinit();

        const index_path = try std.fs.path.join(allocator, &.{ dir_path, "model.safetensors.index.json" });
        defer allocator.free(index_path);

        if (dir.readFileAlloc(io, index_path, allocator, .limited(64 * 1024 * 1024))) |index_bytes| {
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
                if (!gop.found_existing) try shard_files.append(allocator, sf);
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
            return idx;
        } else |err| switch (err) {
            error.FileNotFound => {
                const single = try std.fs.path.join(allocator, &.{ dir_path, "model.safetensors" });
                defer allocator.free(single);
                try idx.addSafetensorsFile(dir, single);
                return idx;
            },
            else => return err,
        }
    }

    fn get(self: *const StreamingSafetensorsIndex, name: []const u8) ?ShardTensorLoc {
        return self.tensors.get(name);
    }

    fn require(self: *const StreamingSafetensorsIndex, name: []const u8) !ShardTensorLoc {
        return self.get(name) orelse error.MissingTensor;
    }

    fn readSliceAt(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc, rel_offset: u64, dst: []u8) !void {
        try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, loc.file_offset + rel_offset, dst);
    }
};

fn readSrcSliceAsF32(idx: *StreamingSafetensorsIndex, loc: ShardTensorLoc, elem_off: usize, dst: []f32, raw_buf: []u8) !void {
    const n = dst.len;
    switch (loc.dtype) {
        .bf16 => {
            const bytes = n * 2;
            try idx.readSliceAt(loc, @as(u64, @intCast(elem_off)) * 2, raw_buf[0..bytes]);
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_buf[0..bytes]));
            for (u16s, dst) |b, *o| o.* = config_mod.bf16ToF32(b);
        },
        .f16 => {
            const bytes = n * 2;
            try idx.readSliceAt(loc, @as(u64, @intCast(elem_off)) * 2, raw_buf[0..bytes]);
            const f16s: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, raw_buf[0..bytes]));
            for (f16s, dst) |h, *o| o.* = @floatCast(h);
        },
        .f32 => {
            const bytes = n * 4;
            try idx.readSliceAt(loc, @as(u64, @intCast(elem_off)) * 4, raw_buf[0..bytes]);
            const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw_buf[0..bytes]));
            @memcpy(dst, f32s);
        },
    }
}

const GpuHint8Converter = struct {
    device: *Device,
    muse_k: *const MuseKernelLib,
    src_bf16_buf: Buffer,
    dst_i8_buf: Buffer,
    dst_sc_buf: Buffer,
    max_elems: usize,

    fn init(device: *Device, muse_k: *const MuseKernelLib) !GpuHint8Converter {
        const max_elems = GPU_CHUNK_MAX_BYTES / 2;
        var sb = try device.allocShared(max_elems * 2);
        errdefer sb.deinit();
        var db = try device.allocShared(max_elems);
        errdefer db.deinit();
        const scb = try device.allocShared(256 * 1024 * @sizeOf(f32));
        return .{
            .device = device,
            .muse_k = muse_k,
            .src_bf16_buf = sb,
            .dst_i8_buf = db,
            .dst_sc_buf = scb,
            .max_elems = max_elems,
        };
    }

    fn deinit(self: *GpuHint8Converter) void {
        self.dst_sc_buf.deinit();
        self.dst_i8_buf.deinit();
        self.src_bf16_buf.deinit();
    }

    fn convertBf16ToFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_dst_off: u64,
        s_dst_off: u64,
        loc: ShardTensorLoc,
        rows: usize,
        cols: usize,
    ) !void {
        std.debug.assert((cols % HINT8_BLOCK_SIZE) == 0);
        const max_rows_per_chunk = @max(@as(usize, 1), @min(rows, self.max_elems / cols));
        const bf16_host = try self.src_bf16_buf.asBytesMut();
        const i8_host = try self.dst_i8_buf.asBytesMut();
        const sc_host = try self.dst_sc_buf.asBytesMut();

        var r: usize = 0;
        while (r < rows) {
            const take = @min(rows - r, max_rows_per_chunk);
            const elems = take * cols;
            if (loc.dtype == .bf16) {
                try idx.readSliceAt(loc, @as(u64, @intCast(r * cols)) * 2, bf16_host[0 .. elems * 2]);
            } else {
                // Fallback for f16/f32 sources: convert to bf16 into staging buffer
                const tmp_bytes = elems * (if (loc.dtype == .f32) @as(usize, 4) else @as(usize, 2));
                const tmp = try idx.allocator.alloc(u8, tmp_bytes);
                defer idx.allocator.free(tmp);
                try idx.readSliceAt(loc, @as(u64, @intCast(r * cols)) * (tmp_bytes / elems), tmp);
                const dst_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bf16_host[0 .. elems * 2]));
                if (loc.dtype == .f16) {
                    const src_f16: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, tmp));
                    for (src_f16, dst_u16) |h, *o| o.* = config_mod.f32ToBf16(@floatCast(h));
                } else {
                    const src_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, tmp));
                    for (src_f32, dst_u16) |f, *o| o.* = config_mod.f32ToBf16(f);
                }
            }

            var cb = try self.device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try self.muse_k.encodeConvertBf16ToHint8Pc(
                &enc,
                BufferSlice.whole(&self.src_bf16_buf),
                BufferSlice.whole(&self.dst_i8_buf),
                BufferSlice.whole(&self.dst_sc_buf),
                take,
                cols,
                HINT8_SEED,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_convert");

            try rfrt_io.writeExactAt(out_file, io, w_dst_off + @as(u64, @intCast(r * cols)), i8_host[0..elems]);
            try rfrt_io.writeExactAt(out_file, io, s_dst_off + @as(u64, @intCast(r * @sizeOf(f32))), sc_host[0 .. take * @sizeOf(f32)]);
            r += take;
        }
    }
};

fn convertEmbedToA8G64File(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    io: Io,
    out_file: *Io.File,
    w_off: u64,
    s_off: u64,
    b_off: u64,
    loc: ShardTensorLoc,
    rows: usize,
    cols: usize,
) !void {
    const groups = cols / AFFINE_GROUP_SIZE;
    const chunk_rows = @min(rows, 4096);
    const raw_buf = try allocator.alloc(u8, chunk_rows * cols * 4);
    defer allocator.free(raw_buf);
    const f32_buf = try allocator.alloc(f32, chunk_rows * cols);
    defer allocator.free(f32_buf);
    const u8_buf = try allocator.alloc(u8, chunk_rows * cols);
    defer allocator.free(u8_buf);
    const sc_buf = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(sc_buf);
    const bi_buf = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(bi_buf);

    var r: usize = 0;
    while (r < rows) {
        const take = @min(rows - r, chunk_rows);
        try readSrcSliceAsF32(idx, loc, r * cols, f32_buf[0 .. take * cols], raw_buf);
        for (0..take) |rr| {
            for (0..groups) |g| {
                const base = rr * cols + g * AFFINE_GROUP_SIZE;
                var min_v = f32_buf[base];
                var max_v = f32_buf[base];
                for (1..AFFINE_GROUP_SIZE) |j| {
                    const v = f32_buf[base + j];
                    if (v < min_v) min_v = v;
                    if (v > max_v) max_v = v;
                }
                const range = max_v - min_v;
                const s_bf = config_mod.f32ToBf16(if (range > 0.0) range / 255.0 else 0.0);
                const b_bf = config_mod.f32ToBf16(min_v);
                const s_eff = config_mod.bf16ToF32(s_bf);
                const b_eff = config_mod.bf16ToF32(b_bf);
                sc_buf[rr * groups + g] = s_bf;
                bi_buf[rr * groups + g] = b_bf;
                for (0..AFFINE_GROUP_SIZE) |j| {
                    const q = if (s_eff > 0.0) std.math.clamp(@round((f32_buf[base + j] - b_eff) / s_eff), 0.0, 255.0) else 0.0;
                    u8_buf[base + j] = @intFromFloat(q);
                }
            }
        }
        try rfrt_io.writeExactAt(out_file, io, w_off + @as(u64, @intCast(r * cols)), u8_buf[0 .. take * cols]);
        try rfrt_io.writeExactAt(out_file, io, s_off + @as(u64, @intCast(r * groups * 2)), std.mem.sliceAsBytes(sc_buf[0 .. take * groups]));
        try rfrt_io.writeExactAt(out_file, io, b_off + @as(u64, @intCast(r * groups * 2)), std.mem.sliceAsBytes(bi_buf[0 .. take * groups]));
        r += take;
    }
}

const PlanSrc = union(enum) {
    none,
    inline_bytes: []const u8,
    f32_norm_add1: struct { loc: ShardTensorLoc, numel: usize },
    f32_direct: struct { loc: ShardTensorLoc, numel: usize },
    f16_direct: struct { loc: ShardTensorLoc, numel: usize },
    embed_a8g64: struct { loc: ShardTensorLoc, rows: usize, cols: usize, scales_idx: usize, biases_idx: usize },
    hint8_pc: struct { loc: ShardTensorLoc, rows: usize, cols: usize, scales_idx: usize },
    dflash2_f32: struct { loc: ShardTensorLoc, numel: usize },
    dflash2_i8: struct { loc: ShardTensorLoc, rows: usize, cols: usize, scales_idx: usize },
};

const PlanEntry = struct {
    entry: MuseTensorEntry,
    src: PlanSrc,
};

/// Streaming zero-host-FP32 GPU-accelerated converter from official HuggingFace BF16
/// `Muse-Glimmer-1.5-30B` (+ optional `Muse-Glimmer-1.5-30B-assistant` DFlash-2 drafter)
/// into a single self-contained `RFRT v1` (`arch_tag = "muse-glimmer"`) HINT8-PC checkpoint.
pub fn convertMuseDirToRfrt(
    allocator: std.mem.Allocator,
    device: *Device,
    muse_k: *const MuseKernelLib,
    dir: Io.Dir,
    io: Io,
    source_dir: []const u8,
    out_path: []const u8,
    opts: ConvertOptions,
) !ConvertReport {
    const t0 = Io.Timestamp.now(io, .awake);

    var cfg = try MuseConfig.loadFromDir(allocator, dir, io, source_dir);
    defer cfg.deinit();
    if (!opts.include_vision) cfg.has_vision = false;

    var idx = try StreamingSafetensorsIndex.openModelDir(allocator, dir, io, source_dir);
    defer idx.deinit();

    // Check vision tensor presence
    if (cfg.has_vision and idx.get("model.vision_tower.patch_embedder.patch_embedding.weight") == null) {
        cfg.has_vision = false;
    }

    // Optional DFlash-2 drafter
    var df_idx_opt: ?StreamingSafetensorsIndex = null;
    defer if (df_idx_opt) |*di| di.deinit();
    var df_cfg_opt: ?qwen38.dflash2.DFlash2Config = null;
    var df_cfg_json_opt: ?[]u8 = null;
    defer if (df_cfg_json_opt) |b| allocator.free(b);

    if (opts.dflash2_dir) |df_dir| {
        const df_cfg_path = try std.fs.path.join(allocator, &.{ df_dir, "config.json" });
        defer allocator.free(df_cfg_path);
        const df_cfg_bytes = try dir.readFileAlloc(io, df_cfg_path, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(df_cfg_bytes);
        const df_cfg = try qwen38.dflash2.DFlash2Config.parseFromConfigJson(allocator, df_cfg_bytes);
        try df_cfg.validate();
        if (df_cfg.hidden_size != cfg.hidden_size or df_cfg.vocab_size != cfg.vocab_size) {
            return error.InvalidConfig;
        }
        df_cfg_json_opt = try df_cfg.toConfigJson(allocator);
        df_cfg_opt = df_cfg;
        df_idx_opt = try StreamingSafetensorsIndex.openModelDir(allocator, dir, io, df_dir);
        cfg.has_dflash2 = true;
    } else {
        cfg.has_dflash2 = false;
    }

    var plan: std.ArrayList(PlanEntry) = .empty;
    defer plan.deinit(allocator);

    const PlanHelper = struct {
        plan: *std.ArrayList(PlanEntry),
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,

        fn addNormAdd1(self: *@This(), name: []const u8, numel: usize) !void {
            const loc = try self.idx.require(name);
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(name, .f32, &.{numel}, 0, numel * @sizeOf(f32)),
                .src = .{ .f32_norm_add1 = .{ .loc = loc, .numel = numel } },
            });
        }

        fn addF32Direct(self: *@This(), name: []const u8, dims: []const usize) !void {
            const loc = try self.idx.require(name);
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(name, .f32, dims, 0, numel * @sizeOf(f32)),
                .src = .{ .f32_direct = .{ .loc = loc, .numel = numel } },
            });
        }

        fn addF16Direct(self: *@This(), name: []const u8, dims: []const usize) !void {
            const loc = try self.idx.require(name);
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(name, .f16, dims, 0, numel * @sizeOf(f16)),
                .src = .{ .f16_direct = .{ .loc = loc, .numel = numel } },
            });
        }

        fn addHint8(self: *@This(), base: []const u8, rows: usize, cols: usize) !void {
            var b0: [128]u8 = undefined;
            var b1: [128]u8 = undefined;
            const wn = std.fmt.bufPrint(&b0, "{s}.weight", .{base}) catch unreachable;
            const sn = std.fmt.bufPrint(&b1, "{s}.scales", .{base}) catch unreachable;
            const loc = try self.idx.require(wn);
            const scales_idx = self.plan.items.len + 1;
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(wn, .i8, &.{ rows, cols }, 0, rows * cols),
                .src = .{ .hint8_pc = .{ .loc = loc, .rows = rows, .cols = cols, .scales_idx = scales_idx } },
            });
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(sn, .f32, &.{rows}, 0, rows * @sizeOf(f32)),
                .src = .none,
            });
        }

        fn addDFlash2F32(self: *@This(), df_idx: *StreamingSafetensorsIndex, dst_name: []const u8, src_name: []const u8, dims: []const usize) !void {
            const loc = try df_idx.require(src_name);
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(dst_name, .f32, dims, 0, numel * @sizeOf(f32)),
                .src = .{ .dflash2_f32 = .{ .loc = loc, .numel = numel } },
            });
        }

        fn addDFlash2I8(self: *@This(), df_idx: *StreamingSafetensorsIndex, dst_base: []const u8, src_name: []const u8, rows: usize, cols: usize) !void {
            const loc = try df_idx.require(src_name);
            var sn_buf: [128]u8 = undefined;
            const sn = std.fmt.bufPrint(&sn_buf, "{s}.scales", .{dst_base}) catch unreachable;
            const scales_idx = self.plan.items.len + 1;
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(dst_base, .i8, &.{ rows, cols }, 0, rows * cols),
                .src = .{ .dflash2_i8 = .{ .loc = loc, .rows = rows, .cols = cols, .scales_idx = scales_idx } },
            });
            try self.plan.append(self.allocator, .{
                .entry = try MuseTensorEntry.init(sn, .f32, &.{rows}, 0, rows * @sizeOf(f32)),
                .src = .none,
            });
        }
    };

    var p = PlanHelper{ .plan = &plan, .allocator = allocator, .idx = &idx };
    const d = cfg.hidden_size;
    const ff = cfg.intermediate_size;
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const groups = d / AFFINE_GROUP_SIZE;

    // 1. Text embeddings (Affine-U8-G64), final norm (folded `1 + w`), lm_head (HINT8-PC)
    {
        const emb_loc = try idx.require("model.language_model.embed_tokens.weight");
        const sc_idx = plan.items.len + 1;
        const bi_idx = plan.items.len + 2;
        try plan.append(allocator, .{
            .entry = try MuseTensorEntry.init("model.language_model.embed_tokens.weight", .u8, &.{ cfg.vocab_size, d }, 0, cfg.vocab_size * d),
            .src = .{ .embed_a8g64 = .{ .loc = emb_loc, .rows = cfg.vocab_size, .cols = d, .scales_idx = sc_idx, .biases_idx = bi_idx } },
        });
        try plan.append(allocator, .{
            .entry = try MuseTensorEntry.init("model.language_model.embed_tokens.scales", .bf16, &.{ cfg.vocab_size, groups }, 0, cfg.vocab_size * groups * 2),
            .src = .none,
        });
        try plan.append(allocator, .{
            .entry = try MuseTensorEntry.init("model.language_model.embed_tokens.biases", .bf16, &.{ cfg.vocab_size, groups }, 0, cfg.vocab_size * groups * 2),
            .src = .none,
        });
    }
    try p.addNormAdd1("model.language_model.norm.weight", d);
    try p.addHint8("lm_head", cfg.vocab_size, d);

    // 2. 52 Decoder layers
    var nb: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        try p.addNormAdd1(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, d);
        try p.addNormAdd1(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, d);
        try p.addNormAdd1(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}) catch unreachable, d);
        try p.addNormAdd1(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}) catch unreachable, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{li}) catch unreachable, q_dim, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{li}) catch unreachable, kv_dim, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{li}) catch unreachable, kv_dim, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.gate_proj", .{li}) catch unreachable, q_dim, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{li}) catch unreachable, d, q_dim);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{li}) catch unreachable, ff, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{li}) catch unreachable, ff, d);
        try p.addHint8(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{li}) catch unreachable, d, ff);
    }

    // 3. Embedded Vision Tower + Vision Adapter + Vision Projection
    var vision_tensors: usize = 0;
    var vision_bytes: u64 = 0;
    if (cfg.has_vision) {
        const vis_start = plan.items.len;
        const vc = cfg.vision_config;
        const dv = vc.hidden_size;
        const dff_v = vc.intermediate_size;

        try p.addF16Direct("model.vision_tower.patch_embedder.patch_embedding.weight", &.{ dv, vc.patchInputDim() });
        try p.addF16Direct("model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ vc.max_position_embeddings, dv });
        try p.addF32Direct("model.vision_tower.ln_pre.weight", &.{dv});
        try p.addF32Direct("model.vision_tower.ln_pre.bias", &.{dv});
        try p.addF32Direct("model.vision_tower.ln_post.weight", &.{dv});
        try p.addF32Direct("model.vision_tower.ln_post.bias", &.{dv});

        for (0..vc.num_hidden_layers) |vli| {
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.weight", .{vli}) catch unreachable, &.{dv});
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.bias", .{vli}) catch unreachable, &.{dv});
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.weight", .{vli}) catch unreachable, &.{dv});
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.bias", .{vli}) catch unreachable, &.{dv});
            try p.addHint8(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj", .{vli}) catch unreachable, dv, dv);
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{vli}) catch unreachable, &.{dv});
            try p.addHint8(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj", .{vli}) catch unreachable, dv, dv);
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{vli}) catch unreachable, &.{dv});
            try p.addHint8(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj", .{vli}) catch unreachable, dv, dv);
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{vli}) catch unreachable, &.{dv});
            try p.addHint8(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj", .{vli}) catch unreachable, dv, dv);
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj.bias", .{vli}) catch unreachable, &.{dv});
            try p.addHint8(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1", .{vli}) catch unreachable, dff_v, dv);
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{vli}) catch unreachable, &.{dff_v});
            try p.addHint8(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2", .{vli}) catch unreachable, dv, dff_v);
            try p.addF32Direct(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{vli}) catch unreachable, &.{dv});
        }
        try p.addHint8("model.vision_adapter.fc1", vc.projector_hidden_size, vc.out_hidden_size);
        try p.addHint8("model.vision_adapter.fc2", vc.projector_hidden_size, vc.projector_hidden_size);
        try p.addHint8("model.vision_projection", d, vc.projector_hidden_size);

        vision_tensors = plan.items.len - vis_start;
        for (plan.items[vis_start..]) |it| vision_bytes += it.entry.byte_len;
    }

    // 4. Embedded DFlash-2 Drafter (compatible with `DFlash2MetalWeights.loadFromQ4Rfrt`)
    var dflash2_tensors: usize = 0;
    var dflash2_bytes: u64 = 0;
    if (df_cfg_opt) |df_cfg| {
        const df_start = plan.items.len;
        const df_idx = &df_idx_opt.?;
        const cfg_json = df_cfg_json_opt.?;
        try plan.append(allocator, .{
            .entry = try MuseTensorEntry.init("dflash2.config.json", .u8, &.{cfg_json.len}, 0, cfg_json.len),
            .src = .{ .inline_bytes = cfg_json },
        });
        const dd = df_cfg.hidden_size;
        const dff = df_cfg.intermediate_size;
        const dq_dim = df_cfg.qDim();
        const dkv_dim = df_cfg.kvDim();
        const dhd = df_cfg.head_dim;
        const dr = df_cfg.selector_rank;
        const dcproj = df_cfg.convProjOutDim();

        try p.addDFlash2I8(df_idx, "dflash2.fc.weight", "fc.weight", dd, df_cfg.fcInDim());
        try p.addDFlash2F32(df_idx, "dflash2.hidden_norm.weight", "hidden_norm.weight", &.{dd});
        try p.addDFlash2F32(df_idx, "dflash2.norm.weight", "norm.weight", &.{dd});
        try p.addDFlash2I8(df_idx, "dflash2.candidate_selector.hidden_projection.weight", "candidate_selector.hidden_projection.weight", dr, dd);
        try p.addDFlash2I8(df_idx, "dflash2.candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook", df_cfg.vocab_size, dr);
        try p.addDFlash2I8(df_idx, "dflash2.candidate_selector.successor_codebook", "candidate_selector.successor_codebook", df_cfg.vocab_size, dr);

        var dnb: [128]u8 = undefined;
        var snb: [128]u8 = undefined;
        for (0..df_cfg.num_hidden_layers) |li| {
            try p.addDFlash2F32(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, &.{dd});
            try p.addDFlash2F32(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, &.{dd});
            try p.addDFlash2F32(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, &.{ 2, 2, dd });
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, dq_dim, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, dkv_dim, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, dkv_dim, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, dd, dq_dim);
            try p.addDFlash2F32(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, &.{dhd});
            try p.addDFlash2F32(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, &.{dhd});
            try p.addDFlash2F32(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, &.{ 2, 2, dd });
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, dff, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, dff, dd);
            try p.addDFlash2I8(df_idx, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, dd, dff);
        }
        dflash2_tensors = plan.items.len - df_start;
        for (plan.items[df_start..]) |it| dflash2_bytes += it.entry.byte_len;
    }

    // 5. Assign 64-byte aligned offsets & encode header + tensor directory + SHA-256 trailer
    const table_bytes = plan.items.len * rfrt_io.MG_ENTRY_BYTES;
    const data_offset = rfrt_io.alignUp(rfrt_io.MG_HEADER_BYTES + table_bytes, rfrt_io.MG_TENSOR_ALIGN);
    var cur_off = data_offset;
    for (plan.items) |*it| {
        cur_off = rfrt_io.alignUp(cur_off, rfrt_io.MG_TENSOR_ALIGN);
        it.entry.data_offset = cur_off;
        cur_off += it.entry.byte_len;
    }
    const payload_end = rfrt_io.alignUp(cur_off, rfrt_io.MG_TENSOR_ALIGN);
    const file_size = payload_end + rfrt_io.MG_TRAILER_BYTES;

    var flags: u32 = rfrt_io.FLAG_MG_HINT8_PC | rfrt_io.FLAG_MG_EMBED_AFFINE_U8;
    if (cfg.has_vision) flags |= rfrt_io.FLAG_MG_HAS_VISION;
    if (cfg.has_dflash2) flags |= rfrt_io.FLAG_MG_HAS_DFLASH2;
    if (cfg.tie_word_embeddings) flags |= rfrt_io.FLAG_MG_TIED_EMBEDDINGS;

    var raw_hdr: [rfrt_io.MG_HEADER_BYTES]u8 = undefined;
    rfrt_io.encodeHeaderAndMeta(&cfg, flags, plan.items.len, data_offset, file_size, &raw_hdr);

    const raw_table = try allocator.alloc(u8, table_bytes);
    defer allocator.free(raw_table);
    for (plan.items, 0..) |*it, i| {
        it.entry.encode(raw_table[i * rfrt_io.MG_ENTRY_BYTES ..][0..rfrt_io.MG_ENTRY_BYTES]);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&raw_hdr);
    hasher.update(raw_table);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);

    // Ensure parent directory exists
    if (std.fs.path.dirname(out_path)) |parent| {
        dir.createDirPath(io, parent) catch {};
    }
    var out_file = try dir.createFile(io, out_path, .{ .truncate = true });
    defer out_file.close(io);

    try rfrt_io.writeExactAt(&out_file, io, 0, &raw_hdr);
    try rfrt_io.writeExactAt(&out_file, io, rfrt_io.MG_HEADER_BYTES, raw_table);

    var gpu_conv = try GpuHint8Converter.init(device, muse_k);
    defer gpu_conv.deinit();

    // Reusable host scratch for norms, f16 vision tables, and DFlash-2 row quantization
    const host_raw = try allocator.alloc(u8, 32 * 1024 * 1024);
    defer allocator.free(host_raw);
    var host_f32 = try allocator.alloc(f32, 8 * 1024 * 1024);
    defer allocator.free(host_f32);
    var host_i8 = try allocator.alloc(i8, 8 * 1024 * 1024);
    defer allocator.free(host_i8);
    var host_sc = try allocator.alloc(f32, 256 * 1024);
    defer allocator.free(host_sc);

    if (opts.log_progress) {
        std.debug.print(
            "[convert-muse] Packing {d} tensors ({d:.2} GiB target, vision={}, dflash2={}) -> {s}\n",
            .{ plan.items.len, @as(f64, @floatFromInt(file_size)) / (1024.0 * 1024.0 * 1024.0), cfg.has_vision, cfg.has_dflash2, out_path },
        );
    }

    var done_count: usize = 0;
    for (plan.items, 0..) |*it, pi| {
        switch (it.src) {
            .none => {},
            .inline_bytes => |bytes| {
                try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, bytes);
            },
            .f32_norm_add1 => |job| {
                try readSrcSliceAsF32(&idx, job.loc, 0, host_f32[0..job.numel], host_raw);
                for (host_f32[0..job.numel]) |*v| v.* += 1.0;
                try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, std.mem.sliceAsBytes(host_f32[0..job.numel]));
            },
            .f32_direct => |job| {
                var off_e: usize = 0;
                while (off_e < job.numel) {
                    const take = @min(job.numel - off_e, host_f32.len);
                    try readSrcSliceAsF32(&idx, job.loc, off_e, host_f32[0..take], host_raw);
                    try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset + @as(u64, @intCast(off_e * @sizeOf(f32))), std.mem.sliceAsBytes(host_f32[0..take]));
                    off_e += take;
                }
            },
            .f16_direct => |job| {
                const f16_tmp = try allocator.alloc(f16, @min(job.numel, host_f32.len));
                defer allocator.free(f16_tmp);
                var off_e: usize = 0;
                while (off_e < job.numel) {
                    const take = @min(job.numel - off_e, f16_tmp.len);
                    try readSrcSliceAsF32(&idx, job.loc, off_e, host_f32[0..take], host_raw);
                    for (host_f32[0..take], f16_tmp[0..take]) |v, *h| h.* = @floatCast(v);
                    try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset + @as(u64, @intCast(off_e * @sizeOf(f16))), std.mem.sliceAsBytes(f16_tmp[0..take]));
                    off_e += take;
                }
            },
            .embed_a8g64 => |job| {
                const s_off = plan.items[job.scales_idx].entry.data_offset;
                const b_off = plan.items[job.biases_idx].entry.data_offset;
                try convertEmbedToA8G64File(allocator, &idx, io, &out_file, it.entry.data_offset, s_off, b_off, job.loc, job.rows, job.cols);
            },
            .hint8_pc => |job| {
                const s_off = plan.items[job.scales_idx].entry.data_offset;
                try gpu_conv.convertBf16ToFile(&idx, io, &out_file, it.entry.data_offset, s_off, job.loc, job.rows, job.cols);
            },
            .dflash2_f32 => |job| {
                const df_idx = &df_idx_opt.?;
                var off_e: usize = 0;
                while (off_e < job.numel) {
                    const take = @min(job.numel - off_e, host_f32.len);
                    try readSrcSliceAsF32(df_idx, job.loc, off_e, host_f32[0..take], host_raw);
                    try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset + @as(u64, @intCast(off_e * @sizeOf(f32))), std.mem.sliceAsBytes(host_f32[0..take]));
                    off_e += take;
                }
            },
            .dflash2_i8 => |job| {
                const df_idx = &df_idx_opt.?;
                const s_off = plan.items[job.scales_idx].entry.data_offset;
                const max_rows = @max(@as(usize, 1), @min(job.rows, @min(host_f32.len / job.cols, host_sc.len)));
                var r: usize = 0;
                while (r < job.rows) {
                    const take = @min(job.rows - r, max_rows);
                    const elems = take * job.cols;
                    try readSrcSliceAsF32(df_idx, job.loc, r * job.cols, host_f32[0..elems], host_raw);
                    qwen38.dflash2.quantizeRowsToI8(host_f32[0..elems], take, job.cols, host_i8[0..elems], host_sc[0..take]);
                    try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset + @as(u64, @intCast(r * job.cols)), std.mem.sliceAsBytes(host_i8[0..elems]));
                    try rfrt_io.writeExactAt(&out_file, io, s_off + @as(u64, @intCast(r * @sizeOf(f32))), std.mem.sliceAsBytes(host_sc[0..take]));
                    r += take;
                }
            },
        }
        done_count += 1;
        if (opts.log_progress and ((pi + 1) % 200 == 0 or pi + 1 == plan.items.len)) {
            std.debug.print("[convert-muse] {d}/{d} entries written\n", .{ pi + 1, plan.items.len });
        }
    }

    try rfrt_io.writeExactAt(&out_file, io, payload_end, &digest);

    const t1 = Io.Timestamp.now(io, .awake);
    const elapsed_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    return .{
        .total_tensors = plan.items.len,
        .file_size = file_size,
        .has_vision = cfg.has_vision,
        .vision_tensors = vision_tensors,
        .vision_bytes = vision_bytes,
        .has_dflash2 = cfg.has_dflash2,
        .dflash2_tensors = dflash2_tensors,
        .dflash2_bytes = dflash2_bytes,
        .sha256 = digest,
        .elapsed_ms = elapsed_ms,
    };
}
