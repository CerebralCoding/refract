const std = @import("std");
const builtin = @import("builtin");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const reference = @import("../reference/mod.zig");
const teacher = @import("teacher.zig");
const conv_init = @import("init.zig");
const calibrate = @import("calibrate.zig");
const metal_distill = @import("metal_distill.zig");

const Io = std.Io;
const HostTensor = core.HostTensor;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const TeacherConfig = teacher.TeacherConfig;
const LayerMapping = conv_init.LayerMapping;
const LayerMapMode = conv_init.LayerMapMode;
const RidgeSolveMetrics = conv_init.RidgeSolveMetrics;
const DeterministicRng = reference.DeterministicRng;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const TrainPrecision = metal_distill.TrainPrecision;

pub const WspError = error{
    InvalidShardPath,
    InvalidIndexJson,
    InvalidHeader,
    HeaderTooLarge,
    InvalidShape,
    ShapeOverflow,
    InvalidDataOffsets,
    DataOutOfBounds,
    ByteSizeMismatch,
    UnsupportedDType,
    DuplicateTensor,
    TensorNotFound,
    ShapeMismatch,
    EmptyCorpus,
    InsufficientCalibrationData,
    InvalidDimensions,
};

pub const Error = WspError ||
    conv_init.Error ||
    metal_distill.Error ||
    std.mem.Allocator.Error ||
    std.Io.Dir.OpenError ||
    std.Io.File.OpenError ||
    std.Io.File.ReadPositionalError ||
    std.Io.Dir.ReadFileAllocError ||
    std.Io.Writer.Error ||
    photon.PhotonError;

// ---------------------------------------------------------------------------
// 1. Streaming 1-Layer-at-a-Time Safetensors Reader (< 1 MiB header RAM!)
// ---------------------------------------------------------------------------

const StreamDType = enum {
    f32,
    f16,
    bf16,

    fn fromName(s: []const u8) WspError!StreamDType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        return error.UnsupportedDType;
    }

    fn byteSize(self: StreamDType) usize {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
        };
    }
};

pub const StreamTensorLoc = struct {
    name: []u8,
    shard_idx: usize,
    file_offset: u64,
    byte_len: usize,
    dtype: StreamDType,
    shape: []usize,
    num_elements: usize,
};

/// Zero-payload-RAM streaming safetensors reader for single-file and multi-shard Hugging Face
/// checkpoints (`model.safetensors` or `model.safetensors.index.json`).
/// Reads ONLY JSON headers (< 1 MiB) at open time and streams requested tensors directly from
/// disk via positional `pread` (`readPositionalAll`), keeping peak host RAM O(1 layer).
pub const StreamingSafetensors = struct {
    const SCRATCH_MAX_BYTES: usize = 8 * 1024 * 1024;

    const ScratchCell = struct {
        buf: []u8 = &.{},
        in_use: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    };

    const ScratchLease = struct {
        buf: []u8,
        owned_temp: bool,
    };

    allocator: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    shard_files: []Io.File,
    locs: []StreamTensorLoc,
    index_by_name: std.StringHashMap(usize),
    scratch: *ScratchCell,

    fn acquireScratch(self: *const StreamingSafetensors, want_bytes: usize) std.mem.Allocator.Error!ScratchLease {
        const capped = @min(want_bytes, SCRATCH_MAX_BYTES);
        if (self.scratch.in_use.cmpxchgStrong(false, true, .acquire, .monotonic) == null) {
            errdefer self.scratch.in_use.store(false, .release);
            if (self.scratch.buf.len < capped) {
                const new_len = @min(SCRATCH_MAX_BYTES, @max(capped, self.scratch.buf.len * 2));
                const new_buf = try self.allocator.alloc(u8, new_len);
                if (self.scratch.buf.len > 0) self.allocator.free(self.scratch.buf);
                self.scratch.buf = new_buf;
            }
            return .{ .buf = self.scratch.buf[0..capped], .owned_temp = false };
        }
        return .{ .buf = try self.allocator.alloc(u8, capped), .owned_temp = true };
    }

    fn releaseScratch(self: *const StreamingSafetensors, lease: ScratchLease) void {
        if (lease.owned_temp) {
            self.allocator.free(lease.buf);
        } else {
            self.scratch.in_use.store(false, .release);
        }
    }

    fn isSafeShardName(name: []const u8) bool {
        if (name.len == 0 or name[0] == '/') return false;
        if (std.mem.indexOf(u8, name, "..") != null) return false;
        if (std.mem.indexOfScalar(u8, name, '\\') != null) return false;
        if (std.mem.indexOfScalar(u8, name, '/') != null) return false;
        return true;
    }

    fn jsonIntToUsize(val: std.json.Value) ?usize {
        return switch (val) {
            .integer => |v| if (v < 0) null else std.math.cast(usize, v),
            else => null,
        };
    }

    fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
        return std.mem.order(u8, a, b) == .lt;
    }

    fn readExactPositional(file: Io.File, io: Io, offset: u64, dst: []u8) std.Io.File.ReadPositionalError!void {
        const chunk_max: usize = 64 * 1024 * 1024; // 64 MiB chunks safe on macOS
        var done: usize = 0;
        while (done < dst.len) {
            const take: usize = @min(chunk_max, dst.len - done);
            const n = try file.readPositionalAll(io, dst[done .. done + take], offset + done);
            if (n != take) return error.Unexpected;
            done += take;
        }
    }

    fn parseShardHeader(
        allocator: std.mem.Allocator,
        io: Io,
        file: Io.File,
        shard_idx: usize,
        out_locs: *std.ArrayList(StreamTensorLoc),
        index_by_name: *std.StringHashMap(usize),
    ) (WspError || std.mem.Allocator.Error || std.Io.File.ReadPositionalError)!void {
        var len_buf: [8]u8 = undefined;
        try readExactPositional(file, io, 0, &len_buf);
        const header_len_u64 = std.mem.readInt(u64, &len_buf, .little);
        if (header_len_u64 == 0 or header_len_u64 > 64 * 1024 * 1024) return error.HeaderTooLarge;
        const header_len: usize = @intCast(header_len_u64);
        const payload_offset: u64 = 8 + header_len_u64;

        const header_bytes = try allocator.alloc(u8, header_len);
        defer allocator.free(header_bytes);
        try readExactPositional(file, io, 8, header_bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_bytes, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DuplicateField => return error.DuplicateTensor,
            else => return error.InvalidHeader,
        };
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidHeader,
        };

        var it = root.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (key.len == 0) return error.InvalidHeader;

            const obj = switch (kv.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidHeader,
            };
            const dtype_val = obj.get("dtype") orelse return error.InvalidHeader;
            const dtype_str = switch (dtype_val) {
                .string => |s| s,
                else => return error.InvalidHeader,
            };
            const dtype = StreamDType.fromName(dtype_str) catch continue; // skip non-float metadata tensors if any

            const shape_val = obj.get("shape") orelse return error.InvalidHeader;
            const shape_arr = switch (shape_val) {
                .array => |a| a,
                else => return error.InvalidShape,
            };
            const shape = try allocator.alloc(usize, shape_arr.items.len);
            errdefer allocator.free(shape);

            var numel: usize = 1;
            for (shape_arr.items, 0..) |dim_v, i| {
                const dim = jsonIntToUsize(dim_v) orelse return error.InvalidShape;
                shape[i] = dim;
                numel = std.math.mul(usize, numel, dim) catch return error.ShapeOverflow;
            }
            const expected_bytes = std.math.mul(usize, numel, dtype.byteSize()) catch return error.ShapeOverflow;

            const offsets_val = obj.get("data_offsets") orelse return error.InvalidHeader;
            const offsets_arr = switch (offsets_val) {
                .array => |a| a,
                else => return error.InvalidDataOffsets,
            };
            if (offsets_arr.items.len != 2) return error.InvalidDataOffsets;
            const start = jsonIntToUsize(offsets_arr.items[0]) orelse return error.InvalidDataOffsets;
            const end = jsonIntToUsize(offsets_arr.items[1]) orelse return error.InvalidDataOffsets;
            if (start > end or (end - start) != expected_bytes) return error.ByteSizeMismatch;

            const owned_name = try allocator.dupe(u8, key);
            errdefer allocator.free(owned_name);

            const loc_idx = out_locs.items.len;
            const gop = try index_by_name.getOrPut(owned_name);
            if (gop.found_existing) {
                return error.DuplicateTensor;
            }
            gop.value_ptr.* = loc_idx;

            try out_locs.append(allocator, .{
                .name = owned_name,
                .shard_idx = shard_idx,
                .file_offset = payload_offset + @as(u64, @intCast(start)),
                .byte_len = expected_bytes,
                .dtype = dtype,
                .shape = shape,
                .num_elements = numel,
            });
        }
    }

    pub fn openDirPath(allocator: std.mem.Allocator, io: Io, dir_path: []const u8) Error!StreamingSafetensors {
        var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        errdefer dir.close(io);

        var shard_names: std.ArrayList([]u8) = .empty;
        defer {
            for (shard_names.items) |s| allocator.free(s);
            shard_names.deinit(allocator);
        }

        const index_bytes_opt: ?[]u8 = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .unlimited) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        if (index_bytes_opt) |index_bytes| {
            defer allocator.free(index_bytes);
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{
                .duplicate_field_behavior = .@"error",
            }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidIndexJson,
            };
            defer parsed.deinit();

            const root = switch (parsed.value) {
                .object => |o| o,
                else => return error.InvalidIndexJson,
            };
            const wm_val = root.get("weight_map") orelse return error.InvalidIndexJson;
            const wm = switch (wm_val) {
                .object => |o| o,
                else => return error.InvalidIndexJson,
            };
            var seen = std.StringHashMap(void).init(allocator);
            defer seen.deinit();
            var it = wm.iterator();
            while (it.next()) |kv| {
                const sf = switch (kv.value_ptr.*) {
                    .string => |s| s,
                    else => return error.InvalidIndexJson,
                };
                if (!isSafeShardName(sf)) return error.InvalidShardPath;
                const gop = try seen.getOrPut(sf);
                if (!gop.found_existing) {
                    try shard_names.append(allocator, try allocator.dupe(u8, sf));
                }
            }
            std.mem.sort([]u8, shard_names.items, {}, struct {
                fn lt(_: void, a: []u8, b: []u8) bool {
                    return std.mem.order(u8, a, b) == .lt;
                }
            }.lt);
        } else {
            try shard_names.append(allocator, try allocator.dupe(u8, "model.safetensors"));
        }

        if (shard_names.items.len == 0) return error.InvalidIndexJson;

        const shard_files = try allocator.alloc(Io.File, shard_names.items.len);
        var opened: usize = 0;
        errdefer {
            for (shard_files[0..opened]) |f| f.close(io);
            allocator.free(shard_files);
        }

        var locs: std.ArrayList(StreamTensorLoc) = .empty;
        errdefer {
            for (locs.items) |l| {
                allocator.free(l.name);
                allocator.free(l.shape);
            }
            locs.deinit(allocator);
        }
        var index_by_name = std.StringHashMap(usize).init(allocator);
        errdefer index_by_name.deinit();

        for (shard_names.items, 0..) |sname, si| {
            shard_files[si] = try dir.openFile(io, sname, .{ .mode = .read_only });
            opened += 1;
            try parseShardHeader(allocator, io, shard_files[si], si, &locs, &index_by_name);
        }

        const scratch = try allocator.create(ScratchCell);
        errdefer allocator.destroy(scratch);
        scratch.* = .{};

        return .{
            .allocator = allocator,
            .io = io,
            .dir = dir,
            .shard_files = shard_files,
            .locs = try locs.toOwnedSlice(allocator),
            .index_by_name = index_by_name,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *StreamingSafetensors) void {
        if (self.scratch.buf.len > 0) self.allocator.free(self.scratch.buf);
        self.allocator.destroy(self.scratch);
        self.index_by_name.deinit();
        for (self.locs) |l| {
            self.allocator.free(l.name);
            self.allocator.free(l.shape);
        }
        self.allocator.free(self.locs);
        for (self.shard_files) |f| f.close(self.io);
        self.allocator.free(self.shard_files);
        self.dir.close(self.io);
    }

    pub fn findTensor(self: *const StreamingSafetensors, name: []const u8) ?*const StreamTensorLoc {
        const idx = self.index_by_name.get(name) orelse return null;
        return &self.locs[idx];
    }

    /// Streams a contiguous element sub-range `[start_elem .. start_elem + out_f32.len)` of a tensor
    /// from disk and decodes BF16/F16/F32 into `out_f32` reusing a persistent `<= 8 MiB` scratch buffer
    /// with SIMD/memcpy decode.
    pub fn readTensorSliceAsF32(
        self: *const StreamingSafetensors,
        name: []const u8,
        start_elem: usize,
        out_f32: []f32,
    ) Error!void {
        const loc = self.findTensor(name) orelse return error.TensorNotFound;
        const end_elem = std.math.add(usize, start_elem, out_f32.len) catch return error.ShapeMismatch;
        if (end_elem > loc.num_elements) return error.ShapeMismatch;
        if (out_f32.len == 0) return;

        const file = self.shard_files[loc.shard_idx];
        const is_le = comptime (builtin.cpu.arch.endian() == .little);
        if (loc.dtype == .f32 and is_le) {
            const file_off = loc.file_offset + @as(u64, @intCast(start_elem * @sizeOf(f32)));
            try readExactPositional(file, self.io, file_off, std.mem.sliceAsBytes(out_f32));
            return;
        }

        const elem_bytes = loc.dtype.byteSize();
        const max_chunk_elems: usize = SCRATCH_MAX_BYTES / elem_bytes;
        const scratch_len: usize = @min(out_f32.len, max_chunk_elems) * elem_bytes;
        const lease = try self.acquireScratch(scratch_len);
        defer self.releaseScratch(lease);
        const raw = lease.buf;

        var done_elems: usize = 0;
        while (done_elems < out_f32.len) {
            const take_elems: usize = @min(max_chunk_elems, out_f32.len - done_elems);
            const take_bytes = take_elems * elem_bytes;
            const file_off = loc.file_offset + @as(u64, @intCast((start_elem + done_elems) * elem_bytes));
            try readExactPositional(file, self.io, file_off, raw[0..take_bytes]);

            const dst = out_f32[done_elems .. done_elems + take_elems];
            switch (loc.dtype) {
                .f32 => {
                    for (0..take_elems) |i| {
                        const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                        dst[i] = @bitCast(bits);
                    }
                },
                .bf16 => {
                    var i: usize = 0;
                    if (is_le) {
                        const V = 8;
                        const vec_end = take_elems - (take_elems % V);
                        while (i < vec_end) : (i += V) {
                            const raw_arr = std.mem.bytesToValue([V]u16, raw[i * 2 ..][0 .. V * 2]);
                            const v16: @Vector(V, u16) = raw_arr;
                            const v32: @Vector(V, u32) = @as(@Vector(V, u32), v16) << @as(@Vector(V, u5), @splat(16));
                            dst[i..][0..V].* = @bitCast(v32);
                        }
                    }
                    while (i < take_elems) : (i += 1) {
                        const b16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        dst[i] = @bitCast(@as(u32, b16) << 16);
                    }
                },
                .f16 => {
                    var i: usize = 0;
                    if (is_le) {
                        const V = 8;
                        const vec_end = take_elems - (take_elems % V);
                        while (i < vec_end) : (i += V) {
                            const raw_arr = std.mem.bytesToValue([V]f16, raw[i * 2 ..][0 .. V * 2]);
                            const vh: @Vector(V, f16) = raw_arr;
                            const vf: @Vector(V, f32) = @floatCast(vh);
                            dst[i..][0..V].* = vf;
                        }
                    }
                    while (i < take_elems) : (i += 1) {
                        const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const hf: f16 = @bitCast(bits);
                        dst[i] = @floatCast(hf);
                    }
                },
            }
            done_elems += take_elems;
        }
    }

    /// Detects Hugging Face checkpoint weight prefix (`"model.language_model."` for multimodal
    /// Qwen3.5/Qwen3.8 conditional-generation checkpoints vs `"model."` for standard text LMs).
    pub fn detectModelPrefix(self: *const StreamingSafetensors) []const u8 {
        if (self.findTensor("model.language_model.embed_tokens.weight") != null or
            self.findTensor("model.language_model.layers.0.input_layernorm.weight") != null)
        {
            return "model.language_model.";
        }
        return "model.";
    }

    /// Streams a single tensor from disk and decodes BF16/F16/F32 into `out_f32` using at most
    /// a small temporary byte buffer (`<= 8 MiB`).
    pub fn readTensorAsF32(self: *const StreamingSafetensors, name: []const u8, out_f32: []f32) Error!void {
        const loc = self.findTensor(name) orelse return error.TensorNotFound;
        if (out_f32.len != loc.num_elements) return error.ShapeMismatch;
        return self.readTensorSliceAsF32(name, 0, out_f32);
    }

    /// Streams a single tensor from disk as FP32, optionally adding `+1.0` to every element
    /// (zero-centered RMSNorm folding for Qwen3.5 / Qwen3.8).
    pub fn readTensorAsF32FoldPlusOne(
        self: *const StreamingSafetensors,
        name: []const u8,
        out_f32: []f32,
        fold_plus_one: bool,
    ) Error!void {
        try self.readTensorAsF32(name, out_f32);
        if (fold_plus_one) {
            for (out_f32) |*v| v.* += 1.0;
        }
    }

    /// Streams a tensor from disk into `dst_u16` (BF16 bit pattern):
    /// - On-disk `.bf16`: zero-copy positional read directly into `dst_u16` with ZERO F32 conversion!
    /// - On-disk `.f16` / `.f32`: streams in `<= 8 MiB` scratch chunks and rounds to BF16 on the fly.
    pub fn readTensorAsBf16(self: *const StreamingSafetensors, name: []const u8, dst_u16: []u16) Error!void {
        const loc = self.findTensor(name) orelse return error.TensorNotFound;
        if (dst_u16.len != loc.num_elements) return error.ShapeMismatch;
        if (dst_u16.len == 0) return;

        const file = self.shard_files[loc.shard_idx];
        if (loc.dtype == .bf16) {
            const dst_bytes = std.mem.sliceAsBytes(dst_u16);
            try readExactPositional(file, self.io, loc.file_offset, dst_bytes);
            return;
        }

        const elem_bytes = loc.dtype.byteSize();
        const max_chunk_elems: usize = SCRATCH_MAX_BYTES / elem_bytes;
        const scratch_len: usize = @min(dst_u16.len, max_chunk_elems) * elem_bytes;
        const lease = try self.acquireScratch(scratch_len);
        defer self.releaseScratch(lease);
        const raw = lease.buf;
        const is_le = comptime (builtin.cpu.arch.endian() == .little);

        var done_elems: usize = 0;
        while (done_elems < dst_u16.len) {
            const take_elems: usize = @min(max_chunk_elems, dst_u16.len - done_elems);
            const take_bytes = take_elems * elem_bytes;
            const file_off = loc.file_offset + @as(u64, @intCast(done_elems * elem_bytes));
            try readExactPositional(file, self.io, file_off, raw[0..take_bytes]);

            const dst = dst_u16[done_elems .. done_elems + take_elems];
            switch (loc.dtype) {
                .f32 => {
                    var i: usize = 0;
                    if (is_le) {
                        const V = 8;
                        const vec_end = take_elems - (take_elems % V);
                        while (i < vec_end) : (i += V) {
                            const raw_u32 = std.mem.bytesToValue([V]u32, raw[i * 4 ..][0 .. V * 4]);
                            const bits: @Vector(V, u32) = raw_u32;
                            const is_nan = (bits & @as(@Vector(V, u32), @splat(0x7fff_ffff))) > @as(@Vector(V, u32), @splat(0x7f80_0000));
                            const nan_bf16: @Vector(V, u32) = (bits >> @as(@Vector(V, u5), @splat(16))) | @as(@Vector(V, u32), @splat(0x0040));
                            const lsb: @Vector(V, u32) = (bits >> @as(@Vector(V, u5), @splat(16))) & @as(@Vector(V, u32), @splat(1));
                            const rounded: @Vector(V, u32) = (bits +% (@as(@Vector(V, u32), @splat(0x7fff)) +% lsb)) >> @as(@Vector(V, u5), @splat(16));
                            const sel = @select(u32, is_nan, nan_bf16, rounded);
                            const out_v: @Vector(V, u16) = @truncate(sel);
                            dst[i..][0..V].* = out_v;
                        }
                    }
                    while (i < take_elems) : (i += 1) {
                        const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                        dst[i] = f32ToBf16(@bitCast(bits));
                    }
                },
                .f16 => {
                    var i: usize = 0;
                    if (is_le) {
                        const V = 8;
                        const vec_end = take_elems - (take_elems % V);
                        while (i < vec_end) : (i += V) {
                            const raw_f16 = std.mem.bytesToValue([V]f16, raw[i * 2 ..][0 .. V * 2]);
                            const vf: @Vector(V, f32) = @floatCast(@as(@Vector(V, f16), raw_f16));
                            const bits: @Vector(V, u32) = @bitCast(vf);
                            const is_nan = (bits & @as(@Vector(V, u32), @splat(0x7fff_ffff))) > @as(@Vector(V, u32), @splat(0x7f80_0000));
                            const nan_bf16: @Vector(V, u32) = (bits >> @as(@Vector(V, u5), @splat(16))) | @as(@Vector(V, u32), @splat(0x0040));
                            const lsb: @Vector(V, u32) = (bits >> @as(@Vector(V, u5), @splat(16))) & @as(@Vector(V, u32), @splat(1));
                            const rounded: @Vector(V, u32) = (bits +% (@as(@Vector(V, u32), @splat(0x7fff)) +% lsb)) >> @as(@Vector(V, u5), @splat(16));
                            const sel = @select(u32, is_nan, nan_bf16, rounded);
                            const out_v: @Vector(V, u16) = @truncate(sel);
                            dst[i..][0..V].* = out_v;
                        }
                    }
                    while (i < take_elems) : (i += 1) {
                        const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const hf: f16 = @bitCast(bits);
                        dst[i] = f32ToBf16(@floatCast(hf));
                    }
                },
                .bf16 => unreachable,
            }
            done_elems += take_elems;
        }
    }

    pub fn readCheckedHostTensor(self: *const StreamingSafetensors, name: []const u8, dst: *HostTensor) Error!void {
        return self.readCheckedHostTensorFoldPlusOne(name, dst, false);
    }

    pub fn readCheckedHostTensorFoldPlusOne(
        self: *const StreamingSafetensors,
        name: []const u8,
        dst: *HostTensor,
        fold_plus_one: bool,
    ) Error!void {
        const loc = self.findTensor(name) orelse return error.TensorNotFound;
        const expected = dst.desc.shape.slice();
        if (loc.shape.len != expected.len) return error.ShapeMismatch;
        for (loc.shape, expected) |a, e| {
            if (a != e) return error.ShapeMismatch;
        }
        try self.readTensorAsF32FoldPlusOne(name, try dst.asSliceMut(f32), fold_plus_one);
    }

    /// Reads a tensor matching total element count (allowing e.g. `[conv_dim, 1, k]` -> `[conv_dim, k]`).
    pub fn readCheckedHostTensorNumel(
        self: *const StreamingSafetensors,
        name: []const u8,
        dst: *HostTensor,
        fold_plus_one: bool,
    ) Error!void {
        const loc = self.findTensor(name) orelse return error.TensorNotFound;
        const expected_numel = try dst.desc.numel();
        if (loc.num_elements != expected_numel) return error.ShapeMismatch;
        try self.readTensorAsF32FoldPlusOne(name, try dst.asSliceMut(f32), fold_plus_one);
    }

    fn fmtPrefixedLayerName(buf: *[192]u8, prefix: []const u8, li: usize, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, li, suffix }) catch unreachable;
    }

    /// Streams ONE full-attention layer (`{prefix}layers.{li}.*`) into `dst_layer`,
    /// folding `+1.0` onto `input_layernorm`, `post_attention_layernorm`, `q_norm`, and `k_norm`
    /// when `fold_plus_one_norms == true`.
    pub fn readFullAttnLayerInto(
        self: *const StreamingSafetensors,
        prefix: []const u8,
        li: usize,
        fold_plus_one_norms: bool,
        dst_layer: *TransformerLayerWeights,
    ) Error!void {
        var nb: [192]u8 = undefined;
        try self.readCheckedHostTensorFoldPlusOne(fmtPrefixedLayerName(&nb, prefix, li, "input_layernorm.weight"), &dst_layer.attn_norm, fold_plus_one_norms);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_proj.weight"), &dst_layer.w_q);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_proj.weight"), &dst_layer.w_k);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.v_proj.weight"), &dst_layer.w_v);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.o_proj.weight"), &dst_layer.w_o);
        if (dst_layer.q_bias) |*qb| {
            try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_proj.bias"), qb);
        }
        if (dst_layer.k_bias) |*kb| {
            try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_proj.bias"), kb);
        }
        if (dst_layer.v_bias) |*vb| {
            try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.v_proj.bias"), vb);
        }
        if (dst_layer.q_norm) |*qn| {
            try self.readCheckedHostTensorFoldPlusOne(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_norm.weight"), qn, fold_plus_one_norms);
        }
        if (dst_layer.k_norm) |*kn| {
            try self.readCheckedHostTensorFoldPlusOne(fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_norm.weight"), kn, fold_plus_one_norms);
        }
        try self.readCheckedHostTensorFoldPlusOne(fmtPrefixedLayerName(&nb, prefix, li, "post_attention_layernorm.weight"), &dst_layer.ffn_norm, fold_plus_one_norms);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "mlp.gate_proj.weight"), &dst_layer.w_gate);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "mlp.up_proj.weight"), &dst_layer.w_up);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "mlp.down_proj.weight"), &dst_layer.w_down);
    }

    /// Streams ONE Qwen3.8 Gated DeltaNet (`linear_attention`) layer into `dst_layer`,
    /// folding `+1.0` ONLY onto `input_layernorm` and `post_attention_layernorm` (NEVER `linear_attn.norm.weight`!).
    pub fn readGdnLayerInto(
        self: *const StreamingSafetensors,
        prefix: []const u8,
        li: usize,
        fold_plus_one_norms: bool,
        dst_layer: *TransformerLayerWeights,
    ) Error!void {
        const gdn = &(dst_layer.gdn orelse return error.InvalidDimensions);
        var nb: [192]u8 = undefined;
        try self.readCheckedHostTensorFoldPlusOne(fmtPrefixedLayerName(&nb, prefix, li, "input_layernorm.weight"), &dst_layer.attn_norm, fold_plus_one_norms);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_qkv.weight"), &gdn.in_proj_qkv);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_z.weight"), &gdn.in_proj_z);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_b.weight"), &gdn.in_proj_b);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_a.weight"), &gdn.in_proj_a);
        try self.readCheckedHostTensorNumel(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.conv1d.weight"), &gdn.conv1d_weight, false);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.A_log"), &gdn.a_log);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.dt_bias"), &gdn.dt_bias);
        // CRITICAL: `linear_attn.norm.weight` is plain `w`, NEVER `+1.0`!
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.norm.weight"), &gdn.norm_weight);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.out_proj.weight"), &gdn.out_proj);
        try self.readCheckedHostTensorFoldPlusOne(fmtPrefixedLayerName(&nb, prefix, li, "post_attention_layernorm.weight"), &dst_layer.ffn_norm, fold_plus_one_norms);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "mlp.gate_proj.weight"), &dst_layer.w_gate);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "mlp.up_proj.weight"), &dst_layer.w_up);
        try self.readCheckedHostTensor(fmtPrefixedLayerName(&nb, prefix, li, "mlp.down_proj.weight"), &dst_layer.w_down);
    }

    /// Streams ONE dense Transformer layer (`model.layers.{li}.*`) directly from disk into `dst_layer`.
    pub fn readLayerInto(
        self: *const StreamingSafetensors,
        li: usize,
        dst_layer: *TransformerLayerWeights,
    ) Error!void {
        return self.readFullAttnLayerInto("model.", li, false, dst_layer);
    }
};

// ---------------------------------------------------------------------------
// 2. Prior-Centered Woodbury Dual Ridge Solver (FP64 Cholesky, O(n^2) Dual)
// ---------------------------------------------------------------------------

pub const RidgeSolveMode = enum {
    auto,
    dual,
    primal,
};

/// In-place FP64 Cholesky factorization `A = L L^T` (lower triangle stored in `a`)
/// followed by solving `A X = B` in-place into `b` (`[m, rhs_cols]`).
fn choleskySolveInPlaceF64(a: []f64, b: []f64, m: usize, rhs_cols: usize) void {
    const VEC = 4;
    const Vec4 = @Vector(VEC, f64);
    const q_vec_end = rhs_cols - (rhs_cols % VEC);

    // Cholesky factorization: A = L L^T
    for (0..m) |i| {
        const row_i = a[i * m ..][0..m];
        for (0..i) |j| {
            const row_j = a[j * m ..][0..m];
            var v_acc: Vec4 = @splat(0.0);
            const j_vec_end = j - (j % VEC);
            var k: usize = 0;
            while (k < j_vec_end) : (k += VEC) {
                const vi: Vec4 = row_i[k..][0..VEC].*;
                const vj: Vec4 = row_j[k..][0..VEC].*;
                v_acc = @mulAdd(Vec4, vi, vj, v_acc);
            }
            var sum: f64 = row_i[j] - @reduce(.Add, v_acc);
            while (k < j) : (k += 1) sum -= row_i[k] * row_j[k];
            row_i[j] = sum / row_j[j];
        }
        var diag_v: Vec4 = @splat(0.0);
        const i_vec_end = i - (i % VEC);
        var k: usize = 0;
        while (k < i_vec_end) : (k += VEC) {
            const vi: Vec4 = row_i[k..][0..VEC].*;
            diag_v = @mulAdd(Vec4, vi, vi, diag_v);
        }
        var diag: f64 = row_i[i] - @reduce(.Add, diag_v);
        while (k < i) : (k += 1) diag -= row_i[k] * row_i[k];
        row_i[i] = @sqrt(@max(diag, 1e-18));
    }

    // Forward substitution: L Z = B
    for (0..m) |i| {
        const l_row = a[i * m ..][0..m];
        const z_row = b[i * rhs_cols ..][0..rhs_cols];
        for (0..i) |k| {
            const lik = l_row[k];
            const vlik: Vec4 = @splat(lik);
            const zk_row = b[k * rhs_cols ..][0..rhs_cols];
            var q: usize = 0;
            while (q < q_vec_end) : (q += VEC) {
                z_row[q..][0..VEC].* = @mulAdd(Vec4, -vlik, zk_row[q..][0..VEC].*, z_row[q..][0..VEC].*);
            }
            while (q < rhs_cols) : (q += 1) z_row[q] -= lik * zk_row[q];
        }
        const inv_lii = 1.0 / l_row[i];
        const vinv: Vec4 = @splat(inv_lii);
        var q: usize = 0;
        while (q < q_vec_end) : (q += VEC) {
            const vz: Vec4 = z_row[q..][0..VEC].*;
            z_row[q..][0..VEC].* = vz * vinv;
        }
        while (q < rhs_cols) : (q += 1) z_row[q] *= inv_lii;
    }

    // Back substitution: L^T X = Z
    var ii: usize = m;
    while (ii > 0) {
        ii -= 1;
        const x_row = b[ii * rhs_cols ..][0..rhs_cols];
        for (ii + 1..m) |k| {
            const lki = a[k * m + ii];
            const vlki: Vec4 = @splat(lki);
            const xk_row = b[k * rhs_cols ..][0..rhs_cols];
            var q: usize = 0;
            while (q < q_vec_end) : (q += VEC) {
                x_row[q..][0..VEC].* = @mulAdd(Vec4, -vlki, xk_row[q..][0..VEC].*, x_row[q..][0..VEC].*);
            }
            while (q < rhs_cols) : (q += 1) x_row[q] -= lki * xk_row[q];
        }
        const inv_lii = 1.0 / a[ii * m + ii];
        const vinv: Vec4 = @splat(inv_lii);
        var q: usize = 0;
        while (q < q_vec_end) : (q += VEC) {
            const vx: Vec4 = x_row[q..][0..VEC].*;
            x_row[q..][0..VEC].* = vx * vinv;
        }
        while (q < rhs_cols) : (q += 1) x_row[q] *= inv_lii;
    }
}

/// Solves Prior-Centered Ridge Regression with an explicit absolute regularization `lambda_abs`:
///   `min_{W, b} || (X @ W^T + b) - Y ||_F^2 + lambda_abs * || W - W_0 ||_F^2`
/// Uses Woodbury Dual `(X_c X_c^T + lambda I_n)^-1` when `mode == .dual` (or `mode == .auto`
/// and `n_samples < in_dim`), requiring only `8 * n^2` bytes regardless of `in_dim` (e.g., `8 MiB`
/// at `n=1024` even for 70B models!), and Primal `(X_c^T X_c + lambda I_p)^-1` otherwise.
/// Primal and Dual solutions are algebraically identical (`<= 1e-6` in FP64).
pub fn solvePriorCenteredRidgeExplicitLambda(
    allocator: std.mem.Allocator,
    x: []const f32, // [n_samples, in_dim]
    y: []const f32, // [n_samples, out_dim]
    w0_opt: ?[]const f32, // optional prior [out_dim, in_dim] row-major
    n_samples: usize,
    in_dim: usize,
    out_dim: usize,
    lambda_abs: f64,
    mode: RidgeSolveMode,
    w_out: []f32, // [out_dim, in_dim] row-major
    b_out: []f32, // [out_dim]
) std.mem.Allocator.Error!RidgeSolveMetrics {
    std.debug.assert(x.len == n_samples * in_dim);
    std.debug.assert(y.len == n_samples * out_dim);
    std.debug.assert(w_out.len == out_dim * in_dim);
    std.debug.assert(b_out.len == out_dim);
    if (w0_opt) |w0| std.debug.assert(w0.len == out_dim * in_dim);

    if (n_samples == 0 or in_dim == 0 or out_dim == 0) {
        if (w0_opt) |w0| @memcpy(w_out, w0) else @memset(w_out, 0.0);
        @memset(b_out, 0.0);
        return .{ .lambda_eff = 0.0, .mse_before_centered = 0.0, .mse_after = 0.0 };
    }

    const x_mean = try allocator.alloc(f64, in_dim);
    defer allocator.free(x_mean);
    @memset(x_mean, 0.0);
    const y_mean = try allocator.alloc(f64, out_dim);
    defer allocator.free(y_mean);
    @memset(y_mean, 0.0);

    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| x_mean[i] += @floatCast(xr[i]);
        for (0..out_dim) |q| y_mean[q] += @floatCast(yr[q]);
    }
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_samples));
    for (x_mean) |*v| v.* *= inv_n;
    for (y_mean) |*v| v.* *= inv_n;

    const xc = try allocator.alloc(f64, n_samples * in_dim);
    defer allocator.free(xc);
    const rc = try allocator.alloc(f64, n_samples * out_dim);
    defer allocator.free(rc);

    var y_var_sum: f64 = 0.0;
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        const xcr = xc[n * in_dim ..][0..in_dim];
        const rcr = rc[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| xcr[i] = @as(f64, @floatCast(xr[i])) - x_mean[i];
        for (0..out_dim) |q| {
            const dy = @as(f64, @floatCast(yr[q])) - y_mean[q];
            y_var_sum += dy * dy;
            rcr[q] = dy;
        }
    }
    const mse_before = y_var_sum / @as(f64, @floatFromInt(n_samples * out_dim));

    // Subtract prior prediction `X_c @ W_0^T` from `R_c` so we solve for `Delta W = W - W_0`.
    if (w0_opt) |w0| {
        const VEC = 4;
        const Vec4 = @Vector(VEC, f64);
        const p_vec_end = in_dim - (in_dim % VEC);
        for (0..n_samples) |n| {
            const xcr = xc[n * in_dim ..][0..in_dim];
            const rcr = rc[n * out_dim ..][0..out_dim];
            for (0..out_dim) |q| {
                const w0_row = w0[q * in_dim ..][0..in_dim];
                var acc: Vec4 = @splat(0.0);
                var i: usize = 0;
                while (i < p_vec_end) : (i += VEC) {
                    const vx: Vec4 = xcr[i..][0..VEC].*;
                    const vw: Vec4 = .{
                        @floatCast(w0_row[i + 0]),
                        @floatCast(w0_row[i + 1]),
                        @floatCast(w0_row[i + 2]),
                        @floatCast(w0_row[i + 3]),
                    };
                    acc = @mulAdd(Vec4, vx, vw, acc);
                }
                var dot: f64 = @reduce(.Add, acc);
                while (i < in_dim) : (i += 1) dot += xcr[i] * @as(f64, @floatCast(w0_row[i]));
                rcr[q] -= dot;
            }
        }
    }

    const use_dual = switch (mode) {
        .dual => true,
        .primal => false,
        .auto => (n_samples < in_dim),
    };
    const lambda_eff = @max(lambda_abs, 1e-12);
    const VEC = 4;
    const Vec4 = @Vector(VEC, f64);

    if (use_dual) {
        // Dual Gram `G = X_c X_c^T + lambda * I_n` (`[n_samples, n_samples]`)
        const g_mat = try allocator.alloc(f64, n_samples * n_samples);
        defer allocator.free(g_mat);
        const p_vec_end = in_dim - (in_dim % VEC);
        for (0..n_samples) |i| {
            const xi = xc[i * in_dim ..][0..in_dim];
            for (i..n_samples) |j| {
                const xj = xc[j * in_dim ..][0..in_dim];
                var v_acc: Vec4 = @splat(0.0);
                var k: usize = 0;
                while (k < p_vec_end) : (k += VEC) {
                    const vi: Vec4 = xi[k..][0..VEC].*;
                    const vj: Vec4 = xj[k..][0..VEC].*;
                    v_acc = @mulAdd(Vec4, vi, vj, v_acc);
                }
                var dot: f64 = @reduce(.Add, v_acc);
                while (k < in_dim) : (k += 1) dot += xi[k] * xj[k];
                g_mat[i * n_samples + j] = dot;
                g_mat[j * n_samples + i] = dot;
            }
            g_mat[i * n_samples + i] += lambda_eff;
        }

        // Solve `G A = R_c` in-place into `rc` (`A: [n_samples, out_dim]`)
        choleskySolveInPlaceF64(g_mat, rc, n_samples, out_dim);

        // `Delta W[q, i] = sum_n A[n, q] * X_c[n, i]`, `W = W_0 + Delta W`, `b = y_mean - W @ x_mean`
        const w_row_f64 = try allocator.alloc(f64, in_dim);
        defer allocator.free(w_row_f64);
        for (0..out_dim) |q| {
            if (w0_opt) |w0| {
                const w0_row = w0[q * in_dim ..][0..in_dim];
                for (0..in_dim) |i| w_row_f64[i] = @floatCast(w0_row[i]);
            } else {
                @memset(w_row_f64, 0.0);
            }
            for (0..n_samples) |n| {
                const anq = rc[n * out_dim + q];
                const vanq: Vec4 = @splat(anq);
                const xcr = xc[n * in_dim ..][0..in_dim];
                var i: usize = 0;
                while (i < p_vec_end) : (i += VEC) {
                    const vx: Vec4 = xcr[i..][0..VEC].*;
                    w_row_f64[i..][0..VEC].* = @mulAdd(Vec4, vanq, vx, w_row_f64[i..][0..VEC].*);
                }
                while (i < in_dim) : (i += 1) w_row_f64[i] += anq * xcr[i];
            }
            var dot_xm: f64 = 0.0;
            const dst_row = w_out[q * in_dim ..][0..in_dim];
            for (0..in_dim) |i| {
                dst_row[i] = @floatCast(w_row_f64[i]);
                dot_xm += w_row_f64[i] * x_mean[i];
            }
            b_out[q] = @floatCast(y_mean[q] - dot_xm);
        }
    } else {
        // Primal `A = X_c^T X_c + lambda * I_p`, `B = X_c^T R_c`
        const a_mat = try allocator.alloc(f64, in_dim * in_dim);
        defer allocator.free(a_mat);
        @memset(a_mat, 0.0);
        const b_mat = try allocator.alloc(f64, in_dim * out_dim);
        defer allocator.free(b_mat);
        @memset(b_mat, 0.0);

        const p_vec_end = in_dim - (in_dim % VEC);
        const q_vec_end = out_dim - (out_dim % VEC);
        for (0..n_samples) |n| {
            const xcr = xc[n * in_dim ..][0..in_dim];
            const rcr = rc[n * out_dim ..][0..out_dim];
            for (0..in_dim) |i| {
                const xi = xcr[i];
                const vxi: Vec4 = @splat(xi);
                const a_row = a_mat[i * in_dim ..][0..in_dim];
                var j: usize = i;
                while (j < in_dim and (j % VEC != 0)) : (j += 1) a_row[j] += xi * xcr[j];
                while (j < p_vec_end) : (j += VEC) {
                    const vxj: Vec4 = xcr[j..][0..VEC].*;
                    a_row[j..][0..VEC].* = @mulAdd(Vec4, vxi, vxj, a_row[j..][0..VEC].*);
                }
                while (j < in_dim) : (j += 1) a_row[j] += xi * xcr[j];

                const b_row = b_mat[i * out_dim ..][0..out_dim];
                var q: usize = 0;
                while (q < q_vec_end) : (q += VEC) {
                    const vrq: Vec4 = rcr[q..][0..VEC].*;
                    b_row[q..][0..VEC].* = @mulAdd(Vec4, vxi, vrq, b_row[q..][0..VEC].*);
                }
                while (q < out_dim) : (q += 1) b_row[q] += xi * rcr[q];
            }
        }
        for (0..in_dim) |i| {
            a_mat[i * in_dim + i] += lambda_eff;
            for (i + 1..in_dim) |j| a_mat[j * in_dim + i] = a_mat[i * in_dim + j];
        }

        choleskySolveInPlaceF64(a_mat, b_mat, in_dim, out_dim);

        for (0..out_dim) |q| {
            var dot_xm: f64 = 0.0;
            const dst_row = w_out[q * in_dim ..][0..in_dim];
            const w0_row: ?[]const f32 = if (w0_opt) |w0| w0[q * in_dim ..][0..in_dim] else null;
            for (0..in_dim) |i| {
                const wqi = b_mat[i * out_dim + q] + (if (w0_row) |wr| @as(f64, @floatCast(wr[i])) else 0.0);
                dst_row[i] = @floatCast(wqi);
                dot_xm += wqi * x_mean[i];
            }
            b_out[q] = @floatCast(y_mean[q] - dot_xm);
        }
    }

    // Evaluate post-solve MSE in FP64
    var err_sq_sum: f64 = 0.0;
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        for (0..out_dim) |q| {
            var pred: f64 = @floatCast(b_out[q]);
            const w_row = w_out[q * in_dim ..][0..in_dim];
            for (0..in_dim) |i| pred += @as(f64, @floatCast(xr[i])) * @as(f64, @floatCast(w_row[i]));
            const diff = pred - @as(f64, @floatCast(yr[q]));
            err_sq_sum += diff * diff;
        }
    }

    return .{
        .lambda_eff = lambda_eff,
        .mse_before_centered = mse_before,
        .mse_after = err_sq_sum / @as(f64, @floatFromInt(n_samples * out_dim)),
    };
}

/// Convenience Prior-Centered Dual Ridge with automatic trace-scaled regularization:
/// `lambda_eff = max(lambda_rel * trace(X_c^T X_c) / in_dim, 1e-6)`.
pub fn solvePriorCenteredDualRidge(
    allocator: std.mem.Allocator,
    x: []const f32,
    y: []const f32,
    w0_opt: ?[]const f32,
    n_samples: usize,
    in_dim: usize,
    out_dim: usize,
    lambda_rel: f64,
    w_out: []f32,
    b_out: []f32,
) std.mem.Allocator.Error!RidgeSolveMetrics {
    if (n_samples == 0 or in_dim == 0 or out_dim == 0) {
        return solvePriorCenteredRidgeExplicitLambda(allocator, x, y, w0_opt, n_samples, in_dim, out_dim, 1e-6, .auto, w_out, b_out);
    }
    const x_mean = try allocator.alloc(f64, in_dim);
    defer allocator.free(x_mean);
    @memset(x_mean, 0.0);
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        for (0..in_dim) |i| x_mean[i] += @floatCast(xr[i]);
    }
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_samples));
    for (x_mean) |*v| v.* *= inv_n;

    var trace_x: f64 = 0.0;
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        for (0..in_dim) |i| {
            const dx = @as(f64, @floatCast(xr[i])) - x_mean[i];
            trace_x += dx * dx;
        }
    }
    const avg_diag = trace_x / @as(f64, @floatFromInt(in_dim));
    const lambda_abs = @max(lambda_rel * avg_diag, 1e-6);
    return solvePriorCenteredRidgeExplicitLambda(allocator, x, y, w0_opt, n_samples, in_dim, out_dim, lambda_abs, .auto, w_out, b_out);
}

// ---------------------------------------------------------------------------
// 3. Frequency + Layer-0 Sensitivity Weighted SVD for `enc_embed`
// ---------------------------------------------------------------------------

fn orthonormalizeRows(basis: []f32, k: usize, d: usize, rng: *DeterministicRng) void {
    for (0..k) |r| {
        const row = basis[r * d ..][0..d];
        for (0..2) |_| {
            for (0..r) |prev| {
                const p_row = basis[prev * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, @floatCast(row[j])) * @as(f64, @floatCast(p_row[j]));
                const dot_f: f32 = @floatCast(dot);
                for (0..d) |j| row[j] -= dot_f * p_row[j];
            }
        }
        var norm_sq: f64 = 0.0;
        for (row) |v| norm_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        if (norm_sq < 1e-18) {
            for (row) |*v| v.* = rng.nextNormal(1.0);
            for (0..r) |prev| {
                const p_row = basis[prev * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, @floatCast(row[j])) * @as(f64, @floatCast(p_row[j]));
                const dot_f: f32 = @floatCast(dot);
                for (0..d) |j| row[j] -= dot_f * p_row[j];
            }
            norm_sq = 0.0;
            for (row) |v| norm_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        }
        const inv_norm: f32 = if (norm_sq > 0.0) @floatCast(1.0 / @sqrt(norm_sq)) else 0.0;
        for (row) |*v| v.* *= inv_norm;
    }
}

/// Computes diagonal layer-0 input sensitivity `s_j = sqrt(mean_r (W[r, j])^2)` across
/// `w_q, w_k, w_v, w_gate, w_up` normalized to unit RMS so weighted SVD prioritizes the
/// embedding dimensions actually read by layer 0.
pub fn computeLayer0InputSensitivity(
    allocator: std.mem.Allocator,
    layer0: *const TransformerLayerWeights,
    d: usize,
) (std.mem.Allocator.Error || core.Error)![]f32 {
    const acc = try allocator.alloc(f64, d);
    defer allocator.free(acc);
    @memset(acc, 0.0);

    const mats = [_]*const HostTensor{ &layer0.w_q, &layer0.w_k, &layer0.w_v, &layer0.w_gate, &layer0.w_up };
    for (mats) |t| {
        const s = try t.asSliceConst(f32);
        const rows = s.len / d;
        for (0..rows) |r| {
            const row = s[r * d ..][0..d];
            for (0..d) |j| {
                const v: f64 = @floatCast(row[j]);
                acc[j] += v * v;
            }
        }
    }

    const sens = try allocator.alloc(f32, d);
    var sq_sum: f64 = 0.0;
    for (0..d) |j| {
        const sv = @sqrt(@max(acc[j], 1e-12));
        sens[j] = @floatCast(sv);
        sq_sum += sv * sv;
    }
    const rms = @sqrt(sq_sum / @as(f64, @floatFromInt(@max(d, 1))));
    if (rms > 1e-12) {
        const inv: f32 = @floatCast(1.0 / rms);
        for (sens) |*v| v.* *= inv;
    } else {
        @memset(sens, 1.0);
    }
    return sens;
}

/// Initializes `enc_embed` (`[V, d_0_enc]`) via Frequency + Layer-0-Sensitivity Weighted SVD:
///   `C_w = sum_v p_v * (s ⊙ (e_v - mu_p)) (s ⊙ (e_v - mu_p))^T`
/// Extracts top-`d_0_enc` eigenvectors via block orthogonal subspace iteration, projects
/// `enc_embed = ((E - mu_p) ⊙ s) @ V_k^T`, and rescales RMS to match `teacher_emb`.
pub fn initEncEmbedWeightedSvd(
    allocator: std.mem.Allocator,
    teacher_emb: []const f32,
    vocab_size: usize,
    d: usize,
    d_0_enc: usize,
    token_weights_opt: ?[]const f32, // [vocab_size] non-negative weights (optional; uniform if null)
    col_sensitivity_opt: ?[]const f32, // [d] positive column weights (optional; 1.0 if null)
    enc_embed_out: []f32,
    power_iters: usize,
    rng: *DeterministicRng,
    num_threads: usize,
) std.mem.Allocator.Error!void {
    std.debug.assert(teacher_emb.len == vocab_size * d);
    std.debug.assert(enc_embed_out.len == vocab_size * d_0_enc);
    if (token_weights_opt) |tw| std.debug.assert(tw.len == vocab_size);
    if (col_sensitivity_opt) |cs| std.debug.assert(cs.len == d);

    // 1. Weighted mean & unweighted target RMS
    const mean_acc = try allocator.alloc(f64, d);
    defer allocator.free(mean_acc);
    @memset(mean_acc, 0.0);
    var total_w: f64 = 0.0;
    var teacher_sq_sum: f64 = 0.0;

    for (0..vocab_size) |v| {
        const w_v: f64 = if (token_weights_opt) |tw| @max(@as(f64, @floatCast(tw[v])), 0.0) else 1.0;
        total_w += w_v;
        const row = teacher_emb[v * d ..][0..d];
        for (0..d) |j| {
            const val: f64 = @floatCast(row[j]);
            mean_acc[j] += w_v * val;
            teacher_sq_sum += val * val;
        }
    }
    const mean = try allocator.alloc(f32, d);
    defer allocator.free(mean);
    const inv_w: f64 = if (total_w > 0.0) 1.0 / total_w else 1.0 / @as(f64, @floatFromInt(@max(vocab_size, 1)));
    for (0..d) |j| mean[j] = @floatCast(mean_acc[j] * inv_w);
    const teacher_rms: f64 = @sqrt(teacher_sq_sum / @as(f64, @floatFromInt(@max(vocab_size * d, 1))));

    const sens = try allocator.alloc(f32, d);
    defer allocator.free(sens);
    if (col_sensitivity_opt) |cs| {
        @memcpy(sens, cs);
    } else {
        @memset(sens, 1.0);
    }

    // 2. Parallel weighted covariance `C_w = (1 / sum w_v) * sum_v w_v * u_v u_v^T`, where `u_v = s ⊙ (e_v - mu)`
    const cov = try allocator.alloc(f32, d * d);
    defer allocator.free(cov);
    const n_threads: usize = @max(@as(usize, 1), @min(num_threads, @min(@as(usize, 16), (vocab_size + 255) / 256)));
    const partials = try allocator.alloc([]f32, n_threads);
    var p_init: usize = 0;
    defer {
        for (partials[0..p_init]) |p| allocator.free(p);
        allocator.free(partials);
    }
    for (0..n_threads) |t| {
        partials[t] = try allocator.alloc(f32, d * d);
        @memset(partials[t], 0.0);
        p_init += 1;
    }

    const Worker = struct {
        emb: []const f32,
        mean: []const f32,
        sens: []const f32,
        tok_w: ?[]const f32,
        d: usize,
        v_start: usize,
        v_end: usize,
        partial: []f32,

        fn run(ctx: @This()) void {
            const VEC = 8;
            const Vec = @Vector(VEC, f32);
            const dim = ctx.d;
            const vec_end = dim - (dim % VEC);
            var row_buf: [8192]f32 = undefined;
            const use_stack = dim <= row_buf.len;

            for (ctx.v_start..ctx.v_end) |v| {
                const wv: f32 = if (ctx.tok_w) |tw| @max(tw[v], 0.0) else 1.0;
                if (wv == 0.0) continue;
                const src = ctx.emb[v * dim ..][0..dim];
                if (use_stack) {
                    const u = row_buf[0..dim];
                    for (0..dim) |j| u[j] = (src[j] - ctx.mean[j]) * ctx.sens[j];
                    for (0..dim) |i| {
                        const ui = wv * u[i];
                        const vui: Vec = @splat(ui);
                        const dst_row = ctx.partial[i * dim ..][0..dim];
                        var j: usize = i;
                        while (j < dim and (j % VEC != 0)) : (j += 1) dst_row[j] += ui * u[j];
                        while (j < vec_end) : (j += VEC) {
                            const vu: Vec = u[j..][0..VEC].*;
                            dst_row[j..][0..VEC].* = @mulAdd(Vec, vui, vu, dst_row[j..][0..VEC].*);
                        }
                        while (j < dim) : (j += 1) dst_row[j] += ui * u[j];
                    }
                } else {
                    for (0..dim) |i| {
                        const ui = wv * (src[i] - ctx.mean[i]) * ctx.sens[i];
                        const dst_row = ctx.partial[i * dim ..][0..dim];
                        for (i..dim) |j| dst_row[j] += ui * (src[j] - ctx.mean[j]) * ctx.sens[j];
                    }
                }
            }
        }
    };

    var handles: [16]?std.Thread = @splat(null);
    const chunk = (vocab_size + n_threads - 1) / n_threads;
    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= vocab_size) break;
        const end = @min(start + chunk, vocab_size);
        const ctx = Worker{
            .emb = teacher_emb,
            .mean = mean,
            .sens = sens,
            .tok_w = token_weights_opt,
            .d = d,
            .v_start = start,
            .v_end = end,
            .partial = partials[t],
        };
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch null;
        if (handles[t] == null) Worker.run(ctx);
    }
    Worker.run(.{
        .emb = teacher_emb,
        .mean = mean,
        .sens = sens,
        .tok_w = token_weights_opt,
        .d = d,
        .v_start = 0,
        .v_end = @min(chunk, vocab_size),
        .partial = partials[0],
    });
    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }

    for (0..d) |i| {
        for (i..d) |j| {
            var acc: f64 = 0.0;
            for (0..n_threads) |t| acc += @as(f64, @floatCast(partials[t][i * d + j]));
            const val: f32 = @floatCast(acc * inv_w);
            cov[i * d + j] = val;
            cov[j * d + i] = val;
        }
    }

    // 3. Block orthogonal subspace iteration for top-`d_0_enc` eigenvectors `[d_0_enc, d]`
    const basis = try allocator.alloc(f32, d_0_enc * d);
    defer allocator.free(basis);
    const next_basis = try allocator.alloc(f32, d_0_enc * d);
    defer allocator.free(next_basis);
    for (basis) |*v| v.* = rng.nextNormal(1.0);
    orthonormalizeRows(basis, d_0_enc, d, rng);

    const iters: usize = @max(power_iters, 4);
    for (0..iters) |_| {
        teacher.linearForwardParallel(basis, cov, null, d_0_enc, d, d, next_basis, num_threads);
        @memcpy(basis, next_basis);
        orthonormalizeRows(basis, d_0_enc, d, rng);
    }

    // Fold column sensitivity `s` into `basis_scaled[k, j] = basis[k, j] * sens[j]` so projection
    // is a single matmul `E @ basis_scaled^T - mean @ basis_scaled^T` with zero extra `[V, D]` copy!
    for (0..d_0_enc) |k| {
        const row = basis[k * d ..][0..d];
        for (0..d) |j| row[j] *= sens[j];
    }

    const mean_proj = try allocator.alloc(f32, d_0_enc);
    defer allocator.free(mean_proj);
    teacher.linearForwardSimd(mean, basis, null, 1, d, d_0_enc, mean_proj);
    teacher.linearForwardParallel(teacher_emb, basis, null, vocab_size, d, d_0_enc, enc_embed_out, num_threads);

    var enc_sq_sum: f64 = 0.0;
    for (0..vocab_size) |v| {
        const row = enc_embed_out[v * d_0_enc ..][0..d_0_enc];
        for (0..d_0_enc) |k| {
            const val = row[k] - mean_proj[k];
            row[k] = val;
            enc_sq_sum += @as(f64, @floatCast(val)) * @as(f64, @floatCast(val));
        }
    }
    const enc_rms: f64 = @sqrt(enc_sq_sum / @as(f64, @floatFromInt(@max(vocab_size * d_0_enc, 1))));
    if (enc_rms > 1e-12 and teacher_rms > 0.0) {
        const scale: f32 = @floatCast(teacher_rms / enc_rms);
        for (enc_embed_out) |*v| v.* *= scale;
    }
}

// ---------------------------------------------------------------------------
// 4. WSP-3 Retrieval-Head Pullback for Lightning Indexer
// ---------------------------------------------------------------------------

pub const IndexerPullbackMetrics = struct {
    q_mse_before: f64,
    q_mse_after: f64,
    k_mse_before: f64,
    k_mse_after: f64,
    selected_heads: [photon.MAX_LIGHTNING_INDEXER_HEADS]usize = @splat(0),
    num_selected_heads: usize = 0,
};

/// WSP-3 Retrieval-Head Pullback initialization for the Lightning Indexer (`w_q, w_k, w_head`):
/// 1. Selects the top `H_idx` teacher query heads by `head_retrieval_scores` (and their corresponding GQA KV heads).
/// 2. Extracts `d_h_idx = d_idx / H_idx` dimensions per head:
///    - On RoPE layers, takes the trailing low-frequency RoPE half-pairs `[half - d_h_idx/2 .. half)` and
///      `[head_dim - d_h_idx/2 .. head_dim)` so dot products remain phase-coherent across long contexts!
///    - On NoPE layers, takes the leading `d_h_idx` dimensions directly.
/// 3. Computes teacher retrieval targets `Q_t = H_t @ W_q_sel^T`, `K_t = H_t @ W_k_sel^T` and solves
///    Prior-Centered Dual Ridge `H_top -> Q_t` and `H_top -> K_t` to initialize `indexer_w_q`, `indexer_w_k`,
///    and normalized positive `indexer_w_head`.
pub fn initLightningIndexerPullback(
    allocator: std.mem.Allocator,
    teacher_w_q: []const f32, // [n_heads * head_dim, d]
    teacher_w_k: []const f32, // [n_kv_heads * head_dim, d]
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    is_rope_layer: bool,
    head_retrieval_scores: []const f64, // [n_heads]
    x_top: []const f32, // [n_samples, d] (student top-encoder outputs)
    h_teacher: []const f32, // [n_samples, d] (aligned teacher pre-layer hidden states)
    n_samples: usize,
    d: usize,
    d_idx: usize,
    h_idx: usize,
    lambda_rel: f64,
    indexer_w_q_out: []f32, // [d_idx, d]
    indexer_w_k_out: []f32, // [d_idx, d]
    indexer_w_head_out: []f32, // [h_idx]
) std.mem.Allocator.Error!IndexerPullbackMetrics {
    std.debug.assert(n_heads > 0 and n_kv_heads > 0 and n_heads % n_kv_heads == 0);
    std.debug.assert(d_idx > 0 and h_idx > 0 and d_idx % h_idx == 0);
    std.debug.assert(head_retrieval_scores.len == n_heads);
    std.debug.assert(x_top.len == n_samples * d and h_teacher.len == n_samples * d);
    std.debug.assert(indexer_w_q_out.len == d_idx * d and indexer_w_k_out.len == d_idx * d);
    std.debug.assert(indexer_w_head_out.len == h_idx);

    const group_size = n_heads / n_kv_heads;
    const d_h_idx = d_idx / h_idx;
    const half_hd = head_dim / 2;

    // 1. Pick top-`h_idx` teacher heads by retrieval score (wrap if h_idx > n_heads).
    var used: [256]bool = @splat(false);
    var sel_heads: [photon.MAX_LIGHTNING_INDEXER_HEADS]usize = @splat(0);
    var sel_scores: [photon.MAX_LIGHTNING_INDEXER_HEADS]f64 = @splat(1.0);
    for (0..h_idx) |hi| {
        var best_h: usize = hi % n_heads;
        var best_s: f64 = -1.0e30;
        var found = false;
        for (0..n_heads) |h| {
            if (h < used.len and used[h]) continue;
            if (head_retrieval_scores[h] > best_s) {
                best_s = head_retrieval_scores[h];
                best_h = h;
                found = true;
            }
        }
        if (found and best_h < used.len) used[best_h] = true;
        sel_heads[hi] = best_h;
        sel_scores[hi] = @max(head_retrieval_scores[best_h], 1e-3);
    }

    // Normalize `indexer_w_head` proportionally to selected head retrieval scores
    var score_sum: f64 = 0.0;
    for (0..h_idx) |hi| score_sum += sel_scores[hi];
    for (0..h_idx) |hi| {
        indexer_w_head_out[hi] = @floatCast(sel_scores[hi] / @max(score_sum, 1e-12));
    }

    // 2. Build selected teacher projection rows `W_q_sel, W_k_sel` (`[d_idx, d]`)
    const wq_sel = try allocator.alloc(f32, d_idx * d);
    defer allocator.free(wq_sel);
    const wk_sel = try allocator.alloc(f32, d_idx * d);
    defer allocator.free(wk_sel);

    for (0..h_idx) |hi| {
        const qh = sel_heads[hi];
        const kh = qh / group_size;
        for (0..d_h_idx) |c| {
            const src_dim: usize = if (is_rope_layer and d_h_idx <= head_dim and (d_h_idx % 2 == 0)) blk: {
                const half_sub = d_h_idx / 2;
                if (c < half_sub) {
                    break :blk (half_hd - half_sub) + c;
                } else {
                    break :blk (head_dim - half_sub) + (c - half_sub);
                }
            } else (c % head_dim);

            const q_src = teacher_w_q[(qh * head_dim + src_dim) * d ..][0..d];
            const k_src = teacher_w_k[(kh * head_dim + src_dim) * d ..][0..d];
            @memcpy(wq_sel[(hi * d_h_idx + c) * d ..][0..d], q_src);
            @memcpy(wk_sel[(hi * d_h_idx + c) * d ..][0..d], k_src);
        }
    }

    // 3. Project teacher states to target `Q_t, K_t` (`[n_samples, d_idx]`)
    const q_tgt = try allocator.alloc(f32, n_samples * d_idx);
    defer allocator.free(q_tgt);
    const k_tgt = try allocator.alloc(f32, n_samples * d_idx);
    defer allocator.free(k_tgt);
    teacher.linearForwardParallel(h_teacher, wq_sel, null, n_samples, d, d_idx, q_tgt, 8);
    teacher.linearForwardParallel(h_teacher, wk_sel, null, n_samples, d, d_idx, k_tgt, 8);

    // 4. Solve Prior-Centered Dual Ridge `x_top -> q_tgt` and `x_top -> k_tgt`
    const b_dummy = try allocator.alloc(f32, d_idx);
    defer allocator.free(b_dummy);
    const q_m = try solvePriorCenteredDualRidge(allocator, x_top, q_tgt, null, n_samples, d, d_idx, lambda_rel, indexer_w_q_out, b_dummy);
    const k_m = try solvePriorCenteredDualRidge(allocator, x_top, k_tgt, null, n_samples, d, d_idx, lambda_rel, indexer_w_k_out, b_dummy);

    return .{
        .q_mse_before = q_m.mse_before_centered,
        .q_mse_after = q_m.mse_after,
        .k_mse_before = k_m.mse_before_centered,
        .k_mse_after = k_m.mse_after,
        .selected_heads = sel_heads,
        .num_selected_heads = h_idx,
    };
}

// ---------------------------------------------------------------------------
// 5. Streaming Single-Layer Metal Teacher Engine (O(1 layer) UMA!)
// ---------------------------------------------------------------------------

const SharedArena = struct {
    allocator: std.mem.Allocator,
    buf: ?*Buffer = null,
    cap_bytes: usize = 0,
    cursor: usize = 0,

    fn init(allocator: std.mem.Allocator) SharedArena {
        return .{ .allocator = allocator };
    }

    fn align256(x: usize) usize {
        return (x + 255) & ~@as(usize, 255);
    }

    fn sizeFloats(cursor: *usize, count: usize) void {
        cursor.* = align256(cursor.* + @max(count, 1) * @sizeOf(f32));
    }

    fn sizeU16s(cursor: *usize, count: usize) void {
        cursor.* = align256(cursor.* + @max(count, 1) * @sizeOf(u16));
    }

    fn ensureCapacity(self: *SharedArena, device: *Device, required_bytes: usize) (core.MetalError || std.mem.Allocator.Error)!void {
        const need = @max(align256(required_bytes), 4096);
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

    fn reset(self: *SharedArena) void {
        self.cursor = 0;
    }

    fn allocFloats(self: *SharedArena, count: usize) struct { slice: BufferSlice, data: []f32 } {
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

    fn allocU16s(self: *SharedArena, count: usize) struct { slice: BufferSlice, data: []u16 } {
        const n = @max(count, 1);
        const off = self.cursor;
        self.cursor = align256(off + n * @sizeOf(u16));
        const b = self.buf.?;
        const bytes = (b.asBytesMut() catch unreachable)[off .. off + count * @sizeOf(u16)];
        const ptr: [*]u16 = @ptrCast(@alignCast(bytes.ptr));
        return .{
            .slice = BufferSlice.at(b, off),
            .data = ptr[0..count],
        };
    }

    fn deinit(self: *SharedArena) void {
        if (self.buf) |b| {
            b.deinit();
            self.allocator.destroy(b);
            self.buf = null;
        }
        self.cap_bytes = 0;
        self.cursor = 0;
    }
};

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff +% lsb);
    return @truncate(rounded >> 16);
}

fn copyF32SliceToBf16(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |v, *o| o.* = f32ToBf16(v);
}

/// Executes ONE dense teacher Transformer layer at a time on Apple Silicon Metal GPU,
/// holding ONLY 1 layer's weights resident in UMA (< 1 GiB even for 8B–32B models!).
pub const StreamingTeacherLayerGpu = struct {
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    cfg: TeacherConfig,
    precision: TrainPrecision,

    w_arena: SharedArena,
    w_bf16_arena: SharedArena,
    act_arena: SharedArena,

    // Single reusable layer views
    attn_norm: BufferSlice = undefined,
    attn_norm_data: []f32 = &.{},
    w_q: BufferSlice = undefined,
    w_q_data: []f32 = &.{},
    w_k: BufferSlice = undefined,
    w_k_data: []f32 = &.{},
    w_v: BufferSlice = undefined,
    w_v_data: []f32 = &.{},
    w_o: BufferSlice = undefined,
    w_o_data: []f32 = &.{},
    q_bias: ?BufferSlice = null,
    q_bias_data: ?[]f32 = null,
    k_bias: ?BufferSlice = null,
    k_bias_data: ?[]f32 = null,
    v_bias: ?BufferSlice = null,
    v_bias_data: ?[]f32 = null,
    q_norm: ?BufferSlice = null,
    q_norm_data: ?[]f32 = null,
    k_norm: ?BufferSlice = null,
    k_norm_data: ?[]f32 = null,
    ffn_norm: BufferSlice = undefined,
    ffn_norm_data: []f32 = &.{},
    w_gate: BufferSlice = undefined,
    w_gate_data: []f32 = &.{},
    w_up: BufferSlice = undefined,
    w_up_data: []f32 = &.{},
    w_down: BufferSlice = undefined,
    w_down_data: []f32 = &.{},

    // Optional BF16 weight views for M5 NAX fast path
    b_w_q: BufferSlice = undefined,
    b_w_q_data: []u16 = &.{},
    b_w_k: BufferSlice = undefined,
    b_w_k_data: []u16 = &.{},
    b_w_v: BufferSlice = undefined,
    b_w_v_data: []u16 = &.{},
    b_w_o: BufferSlice = undefined,
    b_w_o_data: []u16 = &.{},
    b_w_gate: BufferSlice = undefined,
    b_w_gate_data: []u16 = &.{},
    b_w_up: BufferSlice = undefined,
    b_w_up_data: []u16 = &.{},
    b_w_down: BufferSlice = undefined,
    b_w_down_data: []u16 = &.{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        cfg: TeacherConfig,
        precision: TrainPrecision,
    ) (core.MetalError || std.mem.Allocator.Error)!StreamingTeacherLayerGpu {
        var self = StreamingTeacherLayerGpu{
            .device = device,
            .train_kernels = train_kernels,
            .photon_kernels = photon_kernels,
            .cfg = cfg,
            .precision = precision,
            .w_arena = SharedArena.init(allocator),
            .w_bf16_arena = SharedArena.init(allocator),
            .act_arena = SharedArena.init(allocator),
        };
        errdefer self.deinit();

        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        var w_bytes: usize = 0;
        SharedArena.sizeFloats(&w_bytes, d);
        SharedArena.sizeFloats(&w_bytes, d);
        if (cfg.has_qkv_bias) {
            SharedArena.sizeFloats(&w_bytes, q_dim);
            SharedArena.sizeFloats(&w_bytes, kv_dim);
            SharedArena.sizeFloats(&w_bytes, kv_dim);
        }
        if (cfg.has_qk_norm) {
            SharedArena.sizeFloats(&w_bytes, cfg.head_dim);
            SharedArena.sizeFloats(&w_bytes, cfg.head_dim);
        }
        if (precision != .bf16_nax) {
            SharedArena.sizeFloats(&w_bytes, q_dim * d);
            SharedArena.sizeFloats(&w_bytes, kv_dim * d);
            SharedArena.sizeFloats(&w_bytes, kv_dim * d);
            SharedArena.sizeFloats(&w_bytes, d * q_dim);
            SharedArena.sizeFloats(&w_bytes, cfg.d_ff * d);
            SharedArena.sizeFloats(&w_bytes, cfg.d_ff * d);
            SharedArena.sizeFloats(&w_bytes, d * cfg.d_ff);
        }
        try self.w_arena.ensureCapacity(device, w_bytes);

        const an = self.w_arena.allocFloats(d);
        self.attn_norm = an.slice;
        self.attn_norm_data = an.data;
        const fn_ = self.w_arena.allocFloats(d);
        self.ffn_norm = fn_.slice;
        self.ffn_norm_data = fn_.data;
        if (cfg.has_qkv_bias) {
            const qb = self.w_arena.allocFloats(q_dim);
            self.q_bias = qb.slice;
            self.q_bias_data = qb.data;
            const kb = self.w_arena.allocFloats(kv_dim);
            self.k_bias = kb.slice;
            self.k_bias_data = kb.data;
            const vb = self.w_arena.allocFloats(kv_dim);
            self.v_bias = vb.slice;
            self.v_bias_data = vb.data;
        }
        if (cfg.has_qk_norm) {
            const qn = self.w_arena.allocFloats(cfg.head_dim);
            self.q_norm = qn.slice;
            self.q_norm_data = qn.data;
            const kn = self.w_arena.allocFloats(cfg.head_dim);
            self.k_norm = kn.slice;
            self.k_norm_data = kn.data;
        }

        if (precision == .bf16_nax) {
            var b_bytes: usize = 0;
            SharedArena.sizeU16s(&b_bytes, q_dim * d);
            SharedArena.sizeU16s(&b_bytes, kv_dim * d);
            SharedArena.sizeU16s(&b_bytes, kv_dim * d);
            SharedArena.sizeU16s(&b_bytes, d * q_dim);
            SharedArena.sizeU16s(&b_bytes, cfg.d_ff * d);
            SharedArena.sizeU16s(&b_bytes, cfg.d_ff * d);
            SharedArena.sizeU16s(&b_bytes, d * cfg.d_ff);
            try self.w_bf16_arena.ensureCapacity(device, b_bytes);

            const bq = self.w_bf16_arena.allocU16s(q_dim * d);
            self.b_w_q = bq.slice;
            self.b_w_q_data = bq.data;
            const bk = self.w_bf16_arena.allocU16s(kv_dim * d);
            self.b_w_k = bk.slice;
            self.b_w_k_data = bk.data;
            const bv = self.w_bf16_arena.allocU16s(kv_dim * d);
            self.b_w_v = bv.slice;
            self.b_w_v_data = bv.data;
            const bo = self.w_bf16_arena.allocU16s(d * q_dim);
            self.b_w_o = bo.slice;
            self.b_w_o_data = bo.data;
            const bg = self.w_bf16_arena.allocU16s(cfg.d_ff * d);
            self.b_w_gate = bg.slice;
            self.b_w_gate_data = bg.data;
            const bu = self.w_bf16_arena.allocU16s(cfg.d_ff * d);
            self.b_w_up = bu.slice;
            self.b_w_up_data = bu.data;
            const bd = self.w_bf16_arena.allocU16s(d * cfg.d_ff);
            self.b_w_down = bd.slice;
            self.b_w_down_data = bd.data;
        } else {
            const wq = self.w_arena.allocFloats(q_dim * d);
            self.w_q = wq.slice;
            self.w_q_data = wq.data;
            const wk = self.w_arena.allocFloats(kv_dim * d);
            self.w_k = wk.slice;
            self.w_k_data = wk.data;
            const wv = self.w_arena.allocFloats(kv_dim * d);
            self.w_v = wv.slice;
            self.w_v_data = wv.data;
            const wo = self.w_arena.allocFloats(d * q_dim);
            self.w_o = wo.slice;
            self.w_o_data = wo.data;
            const wg = self.w_arena.allocFloats(cfg.d_ff * d);
            self.w_gate = wg.slice;
            self.w_gate_data = wg.data;
            const wu = self.w_arena.allocFloats(cfg.d_ff * d);
            self.w_up = wu.slice;
            self.w_up_data = wu.data;
            const wd = self.w_arena.allocFloats(d * cfg.d_ff);
            self.w_down = wd.slice;
            self.w_down_data = wd.data;
        }

        return self;
    }

    pub fn deinit(self: *StreamingTeacherLayerGpu) void {
        self.act_arena.deinit();
        self.w_bf16_arena.deinit();
        self.w_arena.deinit();
    }

    pub fn uploadLayer(self: *StreamingTeacherLayerGpu, layer: *const TransformerLayerWeights) core.Error!void {
        @memcpy(self.attn_norm_data, try layer.attn_norm.asSliceConst(f32));
        @memcpy(self.ffn_norm_data, try layer.ffn_norm.asSliceConst(f32));
        if (self.q_bias_data) |dst| @memcpy(dst, try layer.q_bias.?.asSliceConst(f32));
        if (self.k_bias_data) |dst| @memcpy(dst, try layer.k_bias.?.asSliceConst(f32));
        if (self.v_bias_data) |dst| @memcpy(dst, try layer.v_bias.?.asSliceConst(f32));
        if (self.q_norm_data) |dst| @memcpy(dst, try layer.q_norm.?.asSliceConst(f32));
        if (self.k_norm_data) |dst| @memcpy(dst, try layer.k_norm.?.asSliceConst(f32));

        if (self.precision == .bf16_nax) {
            copyF32SliceToBf16(try layer.w_q.asSliceConst(f32), self.b_w_q_data);
            copyF32SliceToBf16(try layer.w_k.asSliceConst(f32), self.b_w_k_data);
            copyF32SliceToBf16(try layer.w_v.asSliceConst(f32), self.b_w_v_data);
            copyF32SliceToBf16(try layer.w_o.asSliceConst(f32), self.b_w_o_data);
            copyF32SliceToBf16(try layer.w_gate.asSliceConst(f32), self.b_w_gate_data);
            copyF32SliceToBf16(try layer.w_up.asSliceConst(f32), self.b_w_up_data);
            copyF32SliceToBf16(try layer.w_down.asSliceConst(f32), self.b_w_down_data);
        } else {
            @memcpy(self.w_q_data, try layer.w_q.asSliceConst(f32));
            @memcpy(self.w_k_data, try layer.w_k.asSliceConst(f32));
            @memcpy(self.w_v_data, try layer.w_v.asSliceConst(f32));
            @memcpy(self.w_o_data, try layer.w_o.asSliceConst(f32));
            @memcpy(self.w_gate_data, try layer.w_gate.asSliceConst(f32));
            @memcpy(self.w_up_data, try layer.w_up.asSliceConst(f32));
            @memcpy(self.w_down_data, try layer.w_down.asSliceConst(f32));
        }
    }

    pub const BlockAttnCaptureOpts = struct {
        meta_stride: usize,
        num_metas: usize,
        weight: f32,
    };

    pub const LayerBatchOut = struct {
        h_out: []f32, // [batch_size * seq_len * d] (valid until next call)
        q_rot: []f32, // [batch_size * seq_len * q_dim] (valid until next call)
        k_rot: []f32, // [batch_size * seq_len * kv_dim] (valid until next call)
        block_attn: ?[]f32 = null, // [batch_size * num_metas * num_metas] when requested
    };

    /// Runs the currently uploaded teacher layer `li` forward on `h_in` (`[batch_size, seq_len, d]`),
    /// returning updated `h_out` plus post-RoPE `q_rot` and `k_rot` for retrieval-head scoring.
    pub fn forwardLayerBatch(
        self: *StreamingTeacherLayerGpu,
        li: usize,
        h_in: []const f32,
        batch_size: usize,
        seq_len: usize,
    ) (core.MetalError || std.mem.Allocator.Error)!LayerBatchOut {
        return self.forwardLayerBatchWithBlockAttn(li, h_in, batch_size, seq_len, null);
    }

    /// Runs the currently uploaded teacher layer `li` forward on `h_in`, optionally capturing
    /// block-aggregated causal attention weights (`[batch_size, num_metas, num_metas]`) via
    /// `teacher_block_attn_reduce_f32` for offline Lightning Indexer prose distillation.
    pub fn forwardLayerBatchWithBlockAttn(
        self: *StreamingTeacherLayerGpu,
        li: usize,
        h_in: []const f32,
        batch_size: usize,
        seq_len: usize,
        ba_opts: ?BlockAttnCaptureOpts,
    ) (core.MetalError || std.mem.Allocator.Error)!LayerBatchOut {
        const cfg = &self.cfg;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const total_rows = batch_size * seq_len;
        const capture_ba = ba_opts != null and ba_opts.?.num_metas > 0 and ba_opts.?.meta_stride > 0;
        const tri_per_head: usize = if (capture_ba) (seq_len * (seq_len + 1)) / 2 else 0;

        var act_bytes: usize = 0;
        SharedArena.sizeFloats(&act_bytes, total_rows * d); // h
        SharedArena.sizeFloats(&act_bytes, total_rows * d); // normed
        SharedArena.sizeFloats(&act_bytes, total_rows); // inv_rms
        SharedArena.sizeFloats(&act_bytes, total_rows * q_dim); // q
        SharedArena.sizeFloats(&act_bytes, total_rows * kv_dim); // k
        SharedArena.sizeFloats(&act_bytes, total_rows * kv_dim); // v
        SharedArena.sizeFloats(&act_bytes, total_rows * q_dim); // ctx
        SharedArena.sizeFloats(&act_bytes, total_rows * d); // sub_out
        SharedArena.sizeFloats(&act_bytes, total_rows * cfg.d_ff); // gate
        SharedArena.sizeFloats(&act_bytes, total_rows * cfg.d_ff); // up
        SharedArena.sizeFloats(&act_bytes, total_rows * cfg.d_ff); // ffn
        if (capture_ba) {
            SharedArena.sizeFloats(&act_bytes, batch_size * cfg.n_heads * tri_per_head);
            SharedArena.sizeFloats(&act_bytes, batch_size * ba_opts.?.num_metas * ba_opts.?.num_metas);
        }
        if (self.precision == .bf16_nax) {
            SharedArena.sizeU16s(&act_bytes, total_rows * @max(d, @max(q_dim, cfg.d_ff)));
        }
        try self.act_arena.ensureCapacity(self.device, act_bytes);
        self.act_arena.reset();

        const h_buf = self.act_arena.allocFloats(total_rows * d);
        @memcpy(h_buf.data, h_in);
        const normed = self.act_arena.allocFloats(total_rows * d);
        const inv_rms = self.act_arena.allocFloats(total_rows);
        const q_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const k_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const v_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const ctx_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const sub_out = self.act_arena.allocFloats(total_rows * d);
        const gate = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const up = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const ffn = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const attn_probs_tmp = if (capture_ba) self.act_arena.allocFloats(batch_size * cfg.n_heads * tri_per_head) else null;
        const block_attn_out = if (capture_ba) self.act_arena.allocFloats(batch_size * ba_opts.?.num_metas * ba_opts.?.num_metas) else null;
        const act_bf16 = if (self.precision == .bf16_nax)
            self.act_arena.allocU16s(total_rows * @max(d, @max(q_dim, cfg.d_ff)))
        else
            null;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, self.attn_norm, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_q, self.q_bias, q_buf.slice, total_rows, q_dim, d);
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_k, self.k_bias, k_buf.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_v, self.v_bias, v_buf.slice, total_rows, kv_dim, d);
        } else {
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_q, self.q_bias, q_buf.slice, total_rows, q_dim, d);
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_k, self.k_bias, k_buf.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_v, self.v_bias, v_buf.slice, total_rows, kv_dim, d);
        }
        enc.memoryBarrier();

        if (self.q_norm != null or self.k_norm != null) {
            if (self.q_norm) |qn| try self.photon_kernels.encodeRmsNorm(&enc, q_buf.slice, qn, q_buf.slice, total_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            if (self.k_norm) |kn| try self.photon_kernels.encodeRmsNorm(&enc, k_buf.slice, kn, k_buf.slice, total_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        if (cfg.layerUsesRope(li)) {
            if (cfg.rope_scaling.isScaled()) {
                for (0..batch_size) |b| {
                    const q_b = BufferSlice.at(q_buf.slice.buffer, q_buf.slice.offset + @as(u64, @intCast(b * seq_len * q_dim * @sizeOf(f32))));
                    const k_b = BufferSlice.at(k_buf.slice.buffer, k_buf.slice.offset + @as(u64, @intCast(b * seq_len * kv_dim * @sizeOf(f32))));
                    try self.photon_kernels.encodeRopeScaledInPlace(&enc, q_b, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_scaling);
                    try self.photon_kernels.encodeRopeScaledInPlace(&enc, k_b, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_scaling);
                }
            } else {
                try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, batch_size, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, true);
                try self.train_kernels.encodeBatchedRope(&enc, k_buf.slice, batch_size, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            }
            enc.memoryBarrier();
        }

        try self.train_kernels.encodeBatchedCausalAttnFwd(
            &enc,
            q_buf.slice,
            k_buf.slice,
            v_buf.slice,
            ctx_buf.slice,
            if (capture_ba) attn_probs_tmp.?.slice else null,
            batch_size,
            seq_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
        enc.memoryBarrier();

        if (capture_ba) {
            const ba = ba_opts.?;
            try self.train_kernels.encodeTeacherBlockAttnReduce(
                &enc,
                attn_probs_tmp.?.slice,
                block_attn_out.?.slice,
                batch_size,
                seq_len,
                cfg.n_heads,
                ba.meta_stride,
                ba.num_metas,
                false,
                ba.weight,
            );
            enc.memoryBarrier();
        }

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_o, null, sub_out.slice, total_rows, d, q_dim);
        } else {
            try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, self.w_o, null, sub_out.slice, total_rows, d, q_dim);
        }
        enc.memoryBarrier();
        try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
        enc.memoryBarrier();

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, self.ffn_norm, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_gate, null, gate.slice, total_rows, cfg.d_ff, d);
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_up, null, up.slice, total_rows, cfg.d_ff, d);
        } else {
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_gate, null, gate.slice, total_rows, cfg.d_ff, d);
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_up, null, up.slice, total_rows, cfg.d_ff, d);
        }
        enc.memoryBarrier();
        try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn.slice, total_rows * cfg.d_ff);
        enc.memoryBarrier();

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, ffn.slice, ab, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.b_w_down, null, sub_out.slice, total_rows, d, cfg.d_ff);
        } else {
            try self.train_kernels.encodeMatmul(&enc, ffn.slice, self.w_down, null, sub_out.slice, total_rows, d, cfg.d_ff);
        }
        enc.memoryBarrier();
        try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
        enc.end();

        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "wsp_stream_layer");
        return .{
            .h_out = h_buf.data,
            .q_rot = q_buf.data,
            .k_rot = k_buf.data,
            .block_attn = if (block_attn_out) |ba| ba.data else null,
        };
    }
};

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Executes ONE Qwen3.5 / Qwen3.8 heterogeneous teacher layer (either Gated DeltaNet
/// `linear_attention` or gated partial-RoPE `full_attention`) at a time on Apple Silicon Metal GPU,
/// streaming native BF16 weights directly from disk into `< 1 GiB` GPU UMA (`< 4 GiB` total peak
/// even at 27B!).
pub const StreamingQwen38LayerGpu = struct {
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const metal.GdnKernelLib,
    cfg: TeacherConfig,
    precision: TrainPrecision,

    /// Shared per-layer norms + MLP weights (allocated once).
    w_mlp_arena: SharedArena,
    /// Union attention/GDN weight arena (reset & re-carved per layer so GDN and Full-Attn share UMA).
    w_attn_arena: SharedArena,
    /// Reusable per-batch activation arena.
    act_arena: SharedArena,

    loaded_is_gdn: bool = false,

    // Shared norms + MLP views
    attn_norm: BufferSlice = undefined,
    attn_norm_data: []f32 = &.{},
    ffn_norm: BufferSlice = undefined,
    ffn_norm_data: []f32 = &.{},
    w_gate_f32: BufferSlice = undefined,
    w_gate_f32_data: []f32 = &.{},
    w_up_f32: BufferSlice = undefined,
    w_up_f32_data: []f32 = &.{},
    w_down_f32: BufferSlice = undefined,
    w_down_f32_data: []f32 = &.{},
    w_gate_bf16: BufferSlice = undefined,
    w_gate_bf16_data: []u16 = &.{},
    w_up_bf16: BufferSlice = undefined,
    w_up_bf16_data: []u16 = &.{},
    w_down_bf16: BufferSlice = undefined,
    w_down_bf16_data: []u16 = &.{},

    // GDN active views (valid when loaded_is_gdn == true)
    gdn_conv1d: BufferSlice = undefined,
    gdn_a_log: BufferSlice = undefined,
    gdn_dt_bias: BufferSlice = undefined,
    gdn_norm_w: BufferSlice = undefined,
    gdn_qkv_f32: BufferSlice = undefined,
    gdn_qkv_f32_data: []f32 = &.{},
    gdn_z_f32: BufferSlice = undefined,
    gdn_z_f32_data: []f32 = &.{},
    gdn_a_f32: BufferSlice = undefined,
    gdn_a_f32_data: []f32 = &.{},
    gdn_b_f32: BufferSlice = undefined,
    gdn_b_f32_data: []f32 = &.{},
    gdn_out_f32: BufferSlice = undefined,
    gdn_qkv_bf16: BufferSlice = undefined,
    gdn_qkv_bf16_data: []u16 = &.{},
    gdn_z_bf16: BufferSlice = undefined,
    gdn_z_bf16_data: []u16 = &.{},
    gdn_a_bf16: BufferSlice = undefined,
    gdn_a_bf16_data: []u16 = &.{},
    gdn_b_bf16: BufferSlice = undefined,
    gdn_b_bf16_data: []u16 = &.{},
    gdn_out_bf16: BufferSlice = undefined,

    // Full-Attn active views (valid when loaded_is_gdn == false)
    q_norm: ?BufferSlice = null,
    k_norm: ?BufferSlice = null,
    q_bias: ?BufferSlice = null,
    k_bias: ?BufferSlice = null,
    v_bias: ?BufferSlice = null,
    w_q_f32: BufferSlice = undefined,
    w_q_f32_data: []f32 = &.{},
    w_k_f32: BufferSlice = undefined,
    w_k_f32_data: []f32 = &.{},
    w_v_f32: BufferSlice = undefined,
    w_v_f32_data: []f32 = &.{},
    w_o_f32: BufferSlice = undefined,
    w_q_bf16: BufferSlice = undefined,
    w_q_bf16_data: []u16 = &.{},
    w_k_bf16: BufferSlice = undefined,
    w_k_bf16_data: []u16 = &.{},
    w_v_bf16: BufferSlice = undefined,
    w_v_bf16_data: []u16 = &.{},
    w_o_bf16: BufferSlice = undefined,

    pub const Qwen38LayerBatchOut = struct {
        h_out: []f32, // [batch_size * seq_len * d] (valid until next call)
        q_rot: ?[]f32, // [batch_size * seq_len * n_heads * head_dim] on full-attn layers, null on GDN
        k_rot: ?[]f32, // [batch_size * seq_len * n_kv_heads * head_dim] on full-attn layers, null on GDN
    };

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        gdn_kernels: *const metal.GdnKernelLib,
        cfg: TeacherConfig,
        precision: TrainPrecision,
    ) (core.MetalError || std.mem.Allocator.Error)!StreamingQwen38LayerGpu {
        var self = StreamingQwen38LayerGpu{
            .device = device,
            .train_kernels = train_kernels,
            .photon_kernels = photon_kernels,
            .gdn_kernels = gdn_kernels,
            .cfg = cfg,
            .precision = precision,
            .w_mlp_arena = SharedArena.init(allocator),
            .w_attn_arena = SharedArena.init(allocator),
            .act_arena = SharedArena.init(allocator),
        };
        errdefer self.deinit();

        const d = cfg.d_model;
        const ff = cfg.d_ff;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const conv_dim = cfg.gdnConvDim();
        const val_dim = cfg.gdnValueDim();
        const hv = cfg.linear_num_value_heads;
        const dv = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;

        // 1. Shared norms + MLP arena
        var mlp_bytes: usize = 0;
        SharedArena.sizeFloats(&mlp_bytes, d);
        SharedArena.sizeFloats(&mlp_bytes, d);
        if (precision == .bf16_nax) {
            SharedArena.sizeU16s(&mlp_bytes, ff * d);
            SharedArena.sizeU16s(&mlp_bytes, ff * d);
            SharedArena.sizeU16s(&mlp_bytes, d * ff);
        } else {
            SharedArena.sizeFloats(&mlp_bytes, ff * d);
            SharedArena.sizeFloats(&mlp_bytes, ff * d);
            SharedArena.sizeFloats(&mlp_bytes, d * ff);
        }
        try self.w_mlp_arena.ensureCapacity(device, mlp_bytes);

        const an = self.w_mlp_arena.allocFloats(d);
        self.attn_norm = an.slice;
        self.attn_norm_data = an.data;
        const fn_ = self.w_mlp_arena.allocFloats(d);
        self.ffn_norm = fn_.slice;
        self.ffn_norm_data = fn_.data;
        if (precision == .bf16_nax) {
            const bg = self.w_mlp_arena.allocU16s(ff * d);
            self.w_gate_bf16 = bg.slice;
            self.w_gate_bf16_data = bg.data;
            const bu = self.w_mlp_arena.allocU16s(ff * d);
            self.w_up_bf16 = bu.slice;
            self.w_up_bf16_data = bu.data;
            const bd = self.w_mlp_arena.allocU16s(d * ff);
            self.w_down_bf16 = bd.slice;
            self.w_down_bf16_data = bd.data;
        } else {
            const wg = self.w_mlp_arena.allocFloats(ff * d);
            self.w_gate_f32 = wg.slice;
            self.w_gate_f32_data = wg.data;
            const wu = self.w_mlp_arena.allocFloats(ff * d);
            self.w_up_f32 = wu.slice;
            self.w_up_f32_data = wu.data;
            const wd = self.w_mlp_arena.allocFloats(d * ff);
            self.w_down_f32 = wd.slice;
            self.w_down_f32_data = wd.data;
        }

        // 2. Union Attention/GDN arena sized to max(GDN, Full-Attn)
        var gdn_bytes: usize = 0;
        if (cfg.hasGdnLayers()) {
            SharedArena.sizeFloats(&gdn_bytes, conv_dim * ck);
            SharedArena.sizeFloats(&gdn_bytes, hv);
            SharedArena.sizeFloats(&gdn_bytes, hv);
            SharedArena.sizeFloats(&gdn_bytes, dv);
            if (precision == .bf16_nax) {
                SharedArena.sizeU16s(&gdn_bytes, conv_dim * d);
                SharedArena.sizeU16s(&gdn_bytes, val_dim * d);
                SharedArena.sizeU16s(&gdn_bytes, hv * d);
                SharedArena.sizeU16s(&gdn_bytes, hv * d);
                SharedArena.sizeU16s(&gdn_bytes, d * val_dim);
            } else {
                SharedArena.sizeFloats(&gdn_bytes, conv_dim * d);
                SharedArena.sizeFloats(&gdn_bytes, val_dim * d);
                SharedArena.sizeFloats(&gdn_bytes, hv * d);
                SharedArena.sizeFloats(&gdn_bytes, hv * d);
                SharedArena.sizeFloats(&gdn_bytes, d * val_dim);
            }
        }
        var full_bytes: usize = 0;
        if (cfg.has_qk_norm) {
            SharedArena.sizeFloats(&full_bytes, cfg.head_dim);
            SharedArena.sizeFloats(&full_bytes, cfg.head_dim);
        }
        if (cfg.has_qkv_bias) {
            SharedArena.sizeFloats(&full_bytes, q_proj_out);
            SharedArena.sizeFloats(&full_bytes, kv_dim);
            SharedArena.sizeFloats(&full_bytes, kv_dim);
        }
        if (precision == .bf16_nax) {
            SharedArena.sizeU16s(&full_bytes, q_proj_out * d);
            SharedArena.sizeU16s(&full_bytes, kv_dim * d);
            SharedArena.sizeU16s(&full_bytes, kv_dim * d);
            SharedArena.sizeU16s(&full_bytes, d * q_dim);
        } else {
            SharedArena.sizeFloats(&full_bytes, q_proj_out * d);
            SharedArena.sizeFloats(&full_bytes, kv_dim * d);
            SharedArena.sizeFloats(&full_bytes, kv_dim * d);
            SharedArena.sizeFloats(&full_bytes, d * q_dim);
        }
        try self.w_attn_arena.ensureCapacity(device, @max(gdn_bytes, full_bytes));

        return self;
    }

    pub fn deinit(self: *StreamingQwen38LayerGpu) void {
        self.act_arena.deinit();
        self.w_attn_arena.deinit();
        self.w_mlp_arena.deinit();
    }

    /// Streams ONE layer (`li`) directly from `StreamingSafetensors` into the GPU arenas with
    /// zero host FP32 copy for 2D matrices when `precision == .bf16_nax`.
    pub fn loadLayerFromStream(
        self: *StreamingQwen38LayerGpu,
        stream: *const StreamingSafetensors,
        prefix: []const u8,
        li: usize,
    ) Error!void {
        const cfg = &self.cfg;
        const d = cfg.d_model;
        const fold = cfg.fold_plus_one_norms;
        var nb: [192]u8 = undefined;

        try stream.readTensorAsF32FoldPlusOne(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "input_layernorm.weight"), self.attn_norm_data, fold);
        try stream.readTensorAsF32FoldPlusOne(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "post_attention_layernorm.weight"), self.ffn_norm_data, fold);

        if (self.precision == .bf16_nax) {
            try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.gate_proj.weight"), self.w_gate_bf16_data);
            try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.up_proj.weight"), self.w_up_bf16_data);
            try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.down_proj.weight"), self.w_down_bf16_data);
        } else {
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.gate_proj.weight"), self.w_gate_f32_data);
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.up_proj.weight"), self.w_up_f32_data);
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.down_proj.weight"), self.w_down_f32_data);
        }

        self.w_attn_arena.reset();
        const is_gdn = cfg.layerIsGdn(li);
        self.loaded_is_gdn = is_gdn;

        if (is_gdn) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hv = cfg.linear_num_value_heads;
            const dv = cfg.linear_value_head_dim;
            const ck = cfg.linear_conv_kernel_dim;

            const c1d = self.w_attn_arena.allocFloats(conv_dim * ck);
            self.gdn_conv1d = c1d.slice;
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.conv1d.weight"), c1d.data);

            const al = self.w_attn_arena.allocFloats(hv);
            self.gdn_a_log = al.slice;
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.A_log"), al.data);

            const dtb = self.w_attn_arena.allocFloats(hv);
            self.gdn_dt_bias = dtb.slice;
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.dt_bias"), dtb.data);

            // CRITICAL: `linear_attn.norm.weight` is plain `w`, NEVER `+1.0`!
            const nw = self.w_attn_arena.allocFloats(dv);
            self.gdn_norm_w = nw.slice;
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.norm.weight"), nw.data);

            if (self.precision == .bf16_nax) {
                const qkv = self.w_attn_arena.allocU16s(conv_dim * d);
                self.gdn_qkv_bf16 = qkv.slice;
                self.gdn_qkv_bf16_data = qkv.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_qkv.weight"), qkv.data);

                const z = self.w_attn_arena.allocU16s(val_dim * d);
                self.gdn_z_bf16 = z.slice;
                self.gdn_z_bf16_data = z.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_z.weight"), z.data);

                const a = self.w_attn_arena.allocU16s(hv * d);
                self.gdn_a_bf16 = a.slice;
                self.gdn_a_bf16_data = a.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_a.weight"), a.data);

                const b = self.w_attn_arena.allocU16s(hv * d);
                self.gdn_b_bf16 = b.slice;
                self.gdn_b_bf16_data = b.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_b.weight"), b.data);

                const o = self.w_attn_arena.allocU16s(d * val_dim);
                self.gdn_out_bf16 = o.slice;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.out_proj.weight"), o.data);
            } else {
                const qkv = self.w_attn_arena.allocFloats(conv_dim * d);
                self.gdn_qkv_f32 = qkv.slice;
                self.gdn_qkv_f32_data = qkv.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_qkv.weight"), qkv.data);

                const z = self.w_attn_arena.allocFloats(val_dim * d);
                self.gdn_z_f32 = z.slice;
                self.gdn_z_f32_data = z.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_z.weight"), z.data);

                const a = self.w_attn_arena.allocFloats(hv * d);
                self.gdn_a_f32 = a.slice;
                self.gdn_a_f32_data = a.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_a.weight"), a.data);

                const b = self.w_attn_arena.allocFloats(hv * d);
                self.gdn_b_f32 = b.slice;
                self.gdn_b_f32_data = b.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.in_proj_b.weight"), b.data);

                const o = self.w_attn_arena.allocFloats(d * val_dim);
                self.gdn_out_f32 = o.slice;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "linear_attn.out_proj.weight"), o.data);
            }
        } else {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const q_proj_out = cfg.qProjOutDim();
            const kv_dim = cfg.n_kv_heads * cfg.head_dim;

            if (cfg.has_qk_norm) {
                const qn = self.w_attn_arena.allocFloats(cfg.head_dim);
                self.q_norm = qn.slice;
                try stream.readTensorAsF32FoldPlusOne(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_norm.weight"), qn.data, fold);

                const kn = self.w_attn_arena.allocFloats(cfg.head_dim);
                self.k_norm = kn.slice;
                try stream.readTensorAsF32FoldPlusOne(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_norm.weight"), kn.data, fold);
            } else {
                self.q_norm = null;
                self.k_norm = null;
            }
            if (cfg.has_qkv_bias) {
                const qb = self.w_attn_arena.allocFloats(q_proj_out);
                self.q_bias = qb.slice;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_proj.bias"), qb.data);
                const kb = self.w_attn_arena.allocFloats(kv_dim);
                self.k_bias = kb.slice;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_proj.bias"), kb.data);
                const vb = self.w_attn_arena.allocFloats(kv_dim);
                self.v_bias = vb.slice;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.v_proj.bias"), vb.data);
            } else {
                self.q_bias = null;
                self.k_bias = null;
                self.v_bias = null;
            }

            if (self.precision == .bf16_nax) {
                const wq = self.w_attn_arena.allocU16s(q_proj_out * d);
                self.w_q_bf16 = wq.slice;
                self.w_q_bf16_data = wq.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_proj.weight"), wq.data);

                const wk = self.w_attn_arena.allocU16s(kv_dim * d);
                self.w_k_bf16 = wk.slice;
                self.w_k_bf16_data = wk.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_proj.weight"), wk.data);

                const wv = self.w_attn_arena.allocU16s(kv_dim * d);
                self.w_v_bf16 = wv.slice;
                self.w_v_bf16_data = wv.data;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.v_proj.weight"), wv.data);

                const wo = self.w_attn_arena.allocU16s(d * q_dim);
                self.w_o_bf16 = wo.slice;
                try stream.readTensorAsBf16(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.o_proj.weight"), wo.data);
            } else {
                const wq = self.w_attn_arena.allocFloats(q_proj_out * d);
                self.w_q_f32 = wq.slice;
                self.w_q_f32_data = wq.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.q_proj.weight"), wq.data);

                const wk = self.w_attn_arena.allocFloats(kv_dim * d);
                self.w_k_f32 = wk.slice;
                self.w_k_f32_data = wk.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.k_proj.weight"), wk.data);

                const wv = self.w_attn_arena.allocFloats(kv_dim * d);
                self.w_v_f32 = wv.slice;
                self.w_v_f32_data = wv.data;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.v_proj.weight"), wv.data);

                const wo = self.w_attn_arena.allocFloats(d * q_dim);
                self.w_o_f32 = wo.slice;
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "self_attn.o_proj.weight"), wo.data);
            }
        }
    }

    /// Computes diagonal column RMS input sensitivity directly from the currently loaded layer 0's
    /// GPU shared buffers (zero extra disk reads or host matrix copies).
    pub fn computeLoadedLayerInputSensitivity(
        self: *const StreamingQwen38LayerGpu,
        allocator: std.mem.Allocator,
    ) std.mem.Allocator.Error![]f32 {
        const d = self.cfg.d_model;
        const acc = try allocator.alloc(f64, d);
        defer allocator.free(acc);
        @memset(acc, 0.0);

        const accumF32 = struct {
            fn run(mat: []const f32, cols: usize, out_acc: []f64) void {
                const rows = mat.len / cols;
                for (0..rows) |r| {
                    const row = mat[r * cols ..][0..cols];
                    for (0..cols) |j| {
                        const v: f64 = @floatCast(row[j]);
                        out_acc[j] += v * v;
                    }
                }
            }
        }.run;
        const accumBf16 = struct {
            fn run(mat: []const u16, cols: usize, out_acc: []f64) void {
                const rows = mat.len / cols;
                for (0..rows) |r| {
                    const row = mat[r * cols ..][0..cols];
                    for (0..cols) |j| {
                        const v: f64 = @floatCast(bf16ToF32(row[j]));
                        out_acc[j] += v * v;
                    }
                }
            }
        }.run;

        if (self.precision == .bf16_nax) {
            accumBf16(self.w_gate_bf16_data, d, acc);
            accumBf16(self.w_up_bf16_data, d, acc);
            if (self.loaded_is_gdn) {
                accumBf16(self.gdn_qkv_bf16_data, d, acc);
                accumBf16(self.gdn_z_bf16_data, d, acc);
                accumBf16(self.gdn_a_bf16_data, d, acc);
                accumBf16(self.gdn_b_bf16_data, d, acc);
            } else {
                accumBf16(self.w_q_bf16_data, d, acc);
                accumBf16(self.w_k_bf16_data, d, acc);
                accumBf16(self.w_v_bf16_data, d, acc);
            }
        } else {
            accumF32(self.w_gate_f32_data, d, acc);
            accumF32(self.w_up_f32_data, d, acc);
            if (self.loaded_is_gdn) {
                accumF32(self.gdn_qkv_f32_data, d, acc);
                accumF32(self.gdn_z_f32_data, d, acc);
                accumF32(self.gdn_a_f32_data, d, acc);
                accumF32(self.gdn_b_f32_data, d, acc);
            } else {
                accumF32(self.w_q_f32_data, d, acc);
                accumF32(self.w_k_f32_data, d, acc);
                accumF32(self.w_v_f32_data, d, acc);
            }
        }

        const sens = try allocator.alloc(f32, d);
        var sq_sum: f64 = 0.0;
        for (0..d) |j| {
            const sv = @sqrt(@max(acc[j], 1e-12));
            sens[j] = @floatCast(sv);
            sq_sum += sv * sv;
        }
        const rms = @sqrt(sq_sum / @as(f64, @floatFromInt(@max(d, 1))));
        if (rms > 1e-12) {
            const inv: f32 = @floatCast(1.0 / rms);
            for (sens) |*v| v.* *= inv;
        } else {
            @memset(sens, 1.0);
        }
        return sens;
    }

    /// Runs the currently loaded Qwen3.8 layer `li` (GDN or Full-Attn) forward on
    /// `h_in [batch_size, seq_len, D]`, returning `h_out` and (for full-attn) `q_rot`/`k_rot`.
    pub fn forwardLayerBatch(
        self: *StreamingQwen38LayerGpu,
        li: usize,
        h_in: []const f32,
        batch_size: usize,
        seq_len: usize,
    ) (core.MetalError || std.mem.Allocator.Error)!Qwen38LayerBatchOut {
        const cfg = &self.cfg;
        const d = cfg.d_model;
        const ff = cfg.d_ff;
        const total_rows = batch_size * seq_len;

        if (self.loaded_is_gdn) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hk = cfg.linear_num_key_heads;
            const hv = cfg.linear_num_value_heads;
            const dk = cfg.linear_key_head_dim;
            const dv = cfg.linear_value_head_dim;
            const ck = cfg.linear_conv_kernel_dim;
            const conv_state_elems = conv_dim * ck;
            const gdn_state_elems = hv * dk * dv;

            var act_bytes: usize = 0;
            SharedArena.sizeFloats(&act_bytes, total_rows * d); // h
            SharedArena.sizeFloats(&act_bytes, total_rows * d); // normed
            SharedArena.sizeFloats(&act_bytes, total_rows); // inv_rms
            SharedArena.sizeFloats(&act_bytes, total_rows * conv_dim); // qkv_raw
            SharedArena.sizeFloats(&act_bytes, total_rows * conv_dim); // qkv_conv
            SharedArena.sizeFloats(&act_bytes, total_rows * val_dim); // z
            SharedArena.sizeFloats(&act_bytes, total_rows * hv); // a
            SharedArena.sizeFloats(&act_bytes, total_rows * hv); // b
            SharedArena.sizeFloats(&act_bytes, total_rows * val_dim); // gdn_out
            SharedArena.sizeFloats(&act_bytes, total_rows * d); // sub_out
            SharedArena.sizeFloats(&act_bytes, total_rows * ff); // gate
            SharedArena.sizeFloats(&act_bytes, total_rows * ff); // up
            SharedArena.sizeFloats(&act_bytes, total_rows * ff); // ffn
            for (0..batch_size) |_| {
                SharedArena.sizeFloats(&act_bytes, conv_state_elems);
                SharedArena.sizeFloats(&act_bytes, gdn_state_elems);
            }
            if (self.precision == .bf16_nax) {
                SharedArena.sizeU16s(&act_bytes, total_rows * @max(d, @max(val_dim, ff)));
            }
            try self.act_arena.ensureCapacity(self.device, act_bytes);
            self.act_arena.reset();

            const h_buf = self.act_arena.allocFloats(total_rows * d);
            @memcpy(h_buf.data, h_in);
            const normed = self.act_arena.allocFloats(total_rows * d);
            const inv_rms = self.act_arena.allocFloats(total_rows);
            const qkv_raw = self.act_arena.allocFloats(total_rows * conv_dim);
            const qkv_conv = self.act_arena.allocFloats(total_rows * conv_dim);
            const z_buf = self.act_arena.allocFloats(total_rows * val_dim);
            const a_buf = self.act_arena.allocFloats(total_rows * hv);
            const b_buf = self.act_arena.allocFloats(total_rows * hv);
            const gdn_out = self.act_arena.allocFloats(total_rows * val_dim);
            const sub_out = self.act_arena.allocFloats(total_rows * d);
            const gate = self.act_arena.allocFloats(total_rows * ff);
            const up = self.act_arena.allocFloats(total_rows * ff);
            const ffn = self.act_arena.allocFloats(total_rows * ff);
            const act_bf16 = if (self.precision == .bf16_nax)
                self.act_arena.allocU16s(total_rows * @max(d, @max(val_dim, ff)))
            else
                null;

            // Allocate 256-byte aligned zeroed per-window GDN states (independent windows).
            var conv_state_slices: [16]BufferSlice = undefined;
            var gdn_state_slices: [16]BufferSlice = undefined;
            std.debug.assert(batch_size <= 16);
            for (0..batch_size) |w| {
                const cs = self.act_arena.allocFloats(conv_state_elems);
                @memset(cs.data, 0.0);
                conv_state_slices[w] = cs.slice;
                const gs = self.act_arena.allocFloats(gdn_state_elems);
                @memset(gs.data, 0.0);
                gdn_state_slices[w] = gs.slice;
            }

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, self.attn_norm, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();

            if (self.precision == .bf16_nax) {
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.gdn_qkv_bf16, null, qkv_raw.slice, total_rows, conv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.gdn_z_bf16, null, z_buf.slice, total_rows, val_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.gdn_a_bf16, null, a_buf.slice, total_rows, hv, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.gdn_b_bf16, null, b_buf.slice, total_rows, hv, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, self.gdn_qkv_f32, null, qkv_raw.slice, total_rows, conv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, self.gdn_z_f32, null, z_buf.slice, total_rows, val_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, self.gdn_a_f32, null, a_buf.slice, total_rows, hv, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, self.gdn_b_f32, null, b_buf.slice, total_rows, hv, d);
            }
            enc.memoryBarrier();

            for (0..batch_size) |w| {
                const qkv_off = @as(u64, @intCast(w * seq_len * conv_dim * @sizeOf(f32)));
                try self.gdn_kernels.encodeGdnConvPrefill(
                    &enc,
                    BufferSlice.at(qkv_raw.slice.buffer, qkv_raw.slice.offset + qkv_off),
                    self.gdn_conv1d,
                    conv_state_slices[w],
                    BufferSlice.at(qkv_conv.slice.buffer, qkv_conv.slice.offset + qkv_off),
                    seq_len,
                    conv_dim,
                    ck,
                );
            }
            enc.memoryBarrier();

            const use_wy = (dk == 128 and dv == 128);
            for (0..batch_size) |w| {
                const qkv_off = @as(u64, @intCast(w * seq_len * conv_dim * @sizeOf(f32)));
                const val_off = @as(u64, @intCast(w * seq_len * val_dim * @sizeOf(f32)));
                const ab_off = @as(u64, @intCast(w * seq_len * hv * @sizeOf(f32)));
                try self.gdn_kernels.encodeGdnPrefill(
                    &enc,
                    BufferSlice.at(qkv_conv.slice.buffer, qkv_conv.slice.offset + qkv_off),
                    BufferSlice.at(z_buf.slice.buffer, z_buf.slice.offset + val_off),
                    BufferSlice.at(a_buf.slice.buffer, a_buf.slice.offset + ab_off),
                    BufferSlice.at(b_buf.slice.buffer, b_buf.slice.offset + ab_off),
                    self.gdn_a_log,
                    self.gdn_dt_bias,
                    self.gdn_norm_w,
                    gdn_state_slices[w],
                    BufferSlice.at(gdn_out.slice.buffer, gdn_out.slice.offset + val_off),
                    seq_len,
                    hk,
                    hv,
                    dk,
                    dv,
                    cfg.norm_eps,
                    use_wy,
                );
            }
            enc.memoryBarrier();

            if (self.precision == .bf16_nax) {
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, gdn_out.slice, ab, total_rows * val_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.gdn_out_bf16, null, sub_out.slice, total_rows, d, val_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, gdn_out.slice, self.gdn_out_f32, null, sub_out.slice, total_rows, d, val_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();

            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, self.ffn_norm, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();

            if (self.precision == .bf16_nax) {
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_gate_bf16, null, gate.slice, total_rows, ff, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_up_bf16, null, up.slice, total_rows, ff, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_gate_f32, null, gate.slice, total_rows, ff, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_up_f32, null, up.slice, total_rows, ff, d);
            }
            enc.memoryBarrier();
            try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn.slice, total_rows * ff);
            enc.memoryBarrier();

            if (self.precision == .bf16_nax) {
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ffn.slice, ab, total_rows * ff);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_down_bf16, null, sub_out.slice, total_rows, d, ff);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ffn.slice, self.w_down_f32, null, sub_out.slice, total_rows, d, ff);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
            enc.end();

            _ = try TrainKernelLib.submitAndProfile(&cmd, null, "wsp_qwen38_gdn_layer");
            return .{
                .h_out = h_buf.data,
                .q_rot = null,
                .k_rot = null,
            };
        }

        // Full-Attention layer (GQA + QK-RMSNorm + optional attn_output_gate + partial RoPE)
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const rotary_dim: usize = if (cfg.layerUsesRope(li)) cfg.rotaryDim() else 0;

        var act_bytes: usize = 0;
        SharedArena.sizeFloats(&act_bytes, total_rows * d); // h
        SharedArena.sizeFloats(&act_bytes, total_rows * d); // normed
        SharedArena.sizeFloats(&act_bytes, total_rows); // inv_rms
        SharedArena.sizeFloats(&act_bytes, total_rows * q_proj_out); // q_raw
        SharedArena.sizeFloats(&act_bytes, total_rows * q_dim); // q_rot
        SharedArena.sizeFloats(&act_bytes, if (cfg.attn_output_gate) total_rows * q_dim else 1); // attn_gate
        SharedArena.sizeFloats(&act_bytes, total_rows * kv_dim); // k
        SharedArena.sizeFloats(&act_bytes, total_rows * kv_dim); // v
        SharedArena.sizeFloats(&act_bytes, total_rows * q_dim); // ctx
        SharedArena.sizeFloats(&act_bytes, total_rows * d); // sub_out
        SharedArena.sizeFloats(&act_bytes, total_rows * ff); // gate
        SharedArena.sizeFloats(&act_bytes, total_rows * ff); // up
        SharedArena.sizeFloats(&act_bytes, total_rows * ff); // ffn
        if (self.precision == .bf16_nax) {
            SharedArena.sizeU16s(&act_bytes, total_rows * @max(d, @max(q_dim, ff)));
        }
        try self.act_arena.ensureCapacity(self.device, act_bytes);
        self.act_arena.reset();

        const h_buf = self.act_arena.allocFloats(total_rows * d);
        @memcpy(h_buf.data, h_in);
        const normed = self.act_arena.allocFloats(total_rows * d);
        const inv_rms = self.act_arena.allocFloats(total_rows);
        const q_raw = self.act_arena.allocFloats(total_rows * q_proj_out);
        const q_rot = self.act_arena.allocFloats(total_rows * q_dim);
        const attn_gate = self.act_arena.allocFloats(if (cfg.attn_output_gate) total_rows * q_dim else 1);
        const k_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const v_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const ctx_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const sub_out = self.act_arena.allocFloats(total_rows * d);
        const gate = self.act_arena.allocFloats(total_rows * ff);
        const up = self.act_arena.allocFloats(total_rows * ff);
        const ffn = self.act_arena.allocFloats(total_rows * ff);
        const act_bf16 = if (self.precision == .bf16_nax)
            self.act_arena.allocU16s(total_rows * @max(d, @max(q_dim, ff)))
        else
            null;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, self.attn_norm, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_q_bf16, self.q_bias, q_raw.slice, total_rows, q_proj_out, d);
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_k_bf16, self.k_bias, k_buf.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_v_bf16, self.v_bias, v_buf.slice, total_rows, kv_dim, d);
        } else {
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_q_f32, self.q_bias, q_raw.slice, total_rows, q_proj_out, d);
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_k_f32, self.k_bias, k_buf.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_v_f32, self.v_bias, v_buf.slice, total_rows, kv_dim, d);
        }
        enc.memoryBarrier();

        const use_yarn = (cfg.rope_scaling.kind == .yarn);
        const q_active = if (self.q_norm == null and !cfg.attn_output_gate) q_raw else q_rot;
        if (self.q_norm) |qn| {
            for (0..batch_size) |w| {
                const q_src_off = @as(u64, @intCast(w * seq_len * q_proj_out * @sizeOf(f32)));
                const q_dst_off = @as(u64, @intCast(w * seq_len * q_dim * @sizeOf(f32)));
                const g_dst = if (cfg.attn_output_gate)
                    BufferSlice.at(attn_gate.slice.buffer, attn_gate.slice.offset + q_dst_off)
                else
                    attn_gate.slice;
                if (use_yarn) {
                    try self.gdn_kernels.encodeFullQPrepYarn(
                        &enc,
                        BufferSlice.at(q_raw.slice.buffer, q_raw.slice.offset + q_src_off),
                        qn,
                        BufferSlice.at(q_active.slice.buffer, q_active.slice.offset + q_dst_off),
                        g_dst,
                        seq_len,
                        cfg.n_heads,
                        cfg.head_dim,
                        rotary_dim,
                        0,
                        cfg.attn_output_gate,
                        cfg.norm_eps,
                        cfg.rope_theta,
                        cfg.rope_scaling.factor,
                        cfg.rope_scaling.original_max_position_embeddings,
                        cfg.rope_scaling.beta_fast,
                        cfg.rope_scaling.beta_slow,
                    );
                } else {
                    try self.gdn_kernels.encodeFullQPrep(
                        &enc,
                        BufferSlice.at(q_raw.slice.buffer, q_raw.slice.offset + q_src_off),
                        qn,
                        BufferSlice.at(q_active.slice.buffer, q_active.slice.offset + q_dst_off),
                        g_dst,
                        seq_len,
                        cfg.n_heads,
                        cfg.head_dim,
                        rotary_dim,
                        0,
                        cfg.attn_output_gate,
                        cfg.norm_eps,
                        cfg.rope_theta,
                    );
                }
            }
        } else {
            if (cfg.attn_output_gate) {
                try self.gdn_kernels.encodeSplitQGate(&enc, q_raw.slice, q_active.slice, attn_gate.slice, total_rows, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }
            if (rotary_dim > 0) {
                for (0..batch_size) |w| {
                    const q_dst_off = @as(u64, @intCast(w * seq_len * q_dim * @sizeOf(f32)));
                    try self.gdn_kernels.encodePartialRopeInPlace(
                        &enc,
                        BufferSlice.at(q_active.slice.buffer, q_active.slice.offset + q_dst_off),
                        seq_len,
                        cfg.n_heads,
                        cfg.head_dim,
                        rotary_dim,
                        0,
                        cfg.rope_theta,
                    );
                }
            }
        }

        if (self.k_norm) |kn| {
            try self.photon_kernels.encodeRmsNorm(&enc, k_buf.slice, kn, k_buf.slice, total_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }
        if (rotary_dim > 0) {
            for (0..batch_size) |w| {
                const k_off = @as(u64, @intCast(w * seq_len * kv_dim * @sizeOf(f32)));
                if (use_yarn) {
                    try self.gdn_kernels.encodePartialRopeYarnInPlace(
                        &enc,
                        BufferSlice.at(k_buf.slice.buffer, k_buf.slice.offset + k_off),
                        seq_len,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        rotary_dim,
                        0,
                        cfg.rope_theta,
                        cfg.rope_scaling.factor,
                        cfg.rope_scaling.original_max_position_embeddings,
                        cfg.rope_scaling.beta_fast,
                        cfg.rope_scaling.beta_slow,
                    );
                } else {
                    try self.gdn_kernels.encodePartialRopeInPlace(
                        &enc,
                        BufferSlice.at(k_buf.slice.buffer, k_buf.slice.offset + k_off),
                        seq_len,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        rotary_dim,
                        0,
                        cfg.rope_theta,
                    );
                }
            }
        }
        enc.memoryBarrier();

        try self.train_kernels.encodeBatchedCausalAttnFwd(&enc, q_active.slice, k_buf.slice, v_buf.slice, ctx_buf.slice, null, batch_size, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        enc.memoryBarrier();

        if (cfg.attn_output_gate) {
            try self.gdn_kernels.encodeAttnOutputGate(&enc, ctx_buf.slice, attn_gate.slice, total_rows * q_dim);
            enc.memoryBarrier();
        }

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_o_bf16, null, sub_out.slice, total_rows, d, q_dim);
        } else {
            try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, self.w_o_f32, null, sub_out.slice, total_rows, d, q_dim);
        }
        enc.memoryBarrier();
        try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
        enc.memoryBarrier();

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, self.ffn_norm, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_gate_bf16, null, gate.slice, total_rows, ff, d);
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_up_bf16, null, up.slice, total_rows, ff, d);
        } else {
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_gate_f32, null, gate.slice, total_rows, ff, d);
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.w_up_f32, null, up.slice, total_rows, ff, d);
        }
        enc.memoryBarrier();
        try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn.slice, total_rows * ff);
        enc.memoryBarrier();

        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, ffn.slice, ab, total_rows * ff);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.w_down_bf16, null, sub_out.slice, total_rows, d, ff);
        } else {
            try self.train_kernels.encodeMatmul(&enc, ffn.slice, self.w_down_f32, null, sub_out.slice, total_rows, d, ff);
        }
        enc.memoryBarrier();
        try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
        enc.end();

        _ = try TrainKernelLib.submitAndProfile(&cmd, null, "wsp_qwen38_full_layer");
        return .{
            .h_out = h_buf.data,
            .q_rot = q_active.data,
            .k_rot = k_buf.data,
        };
    }
};

// ---------------------------------------------------------------------------
// 6. ShortGPT Block Influence & Wu et al. Retrieval-Head Scoring
// ---------------------------------------------------------------------------

/// Computes ShortGPT Block Influence `BI = 1 - E_t[cos(h_in[t], h_out[t])]` over all rows.
pub fn computeBlockInfluence(h_in: []const f32, h_out: []const f32, rows: usize, d: usize) f64 {
    std.debug.assert(h_in.len == rows * d and h_out.len == rows * d);
    if (rows == 0 or d == 0) return 0.0;
    var cos_sum: f64 = 0.0;
    for (0..rows) |r| {
        const a = h_in[r * d ..][0..d];
        const b = h_out[r * d ..][0..d];
        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        for (0..d) |j| {
            const av: f64 = @floatCast(a[j]);
            const bv: f64 = @floatCast(b[j]);
            dot += av * bv;
            na += av * av;
            nb += bv * bv;
        }
        const denom = @sqrt(na * nb);
        const c = if (denom > 1e-12) std.math.clamp(dot / denom, -1.0, 1.0) else 0.0;
        cos_sum += c;
    }
    return 1.0 - (cos_sum / @as(f64, @floatFromInt(rows)));
}

/// Estimates Wu et al. distant retrieval-head attention mass per query head (`[n_heads]`)
/// for queries attending outside local window `local_w` (skipping BOS slot 0 as attention sink).
fn accumulateRetrievalHeadScores(
    q_rot: []const f32, // [batch_size * seq_len * n_heads * head_dim]
    k_rot: []const f32, // [batch_size * seq_len * n_kv_heads * head_dim]
    batch_size: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    local_w: usize,
    head_scores_out: []f64, // [n_heads] accumulated
    score_scratch: []f32, // [seq_len]
) void {
    const group_size = n_heads / n_kv_heads;
    const inv_sqrt_hd: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const eff_w: usize = if (seq_len > local_w + 4) local_w else @max(@as(usize, 4), seq_len / 2);
    if (seq_len <= eff_w + 2) return;

    // Sample up to 16 evenly spaced query positions per sequence past `eff_w` for O(1) speed.
    const avail_q = seq_len - (eff_w + 1);
    const step_q: usize = @max(@as(usize, 1), avail_q / 16);

    for (0..batch_size) |b| {
        const q_base = b * seq_len * n_heads * head_dim;
        const k_base = b * seq_len * n_kv_heads * head_dim;
        var q_pos: usize = eff_w + 1;
        while (q_pos < seq_len) : (q_pos += step_q) {
            const dist_end = q_pos - eff_w; // keys in [1 .. dist_end) are non-BOS distant tokens!
            if (dist_end <= 1) continue;
            for (0..n_heads) |h| {
                const kv_h = h / group_size;
                const q_vec = q_rot[q_base + (q_pos * n_heads + h) * head_dim ..][0..head_dim];
                var max_s: f32 = -std.math.inf(f32);
                for (0..q_pos + 1) |k_pos| {
                    const k_vec = k_rot[k_base + (k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |j| dot += q_vec[j] * k_vec[j];
                    const s = dot * inv_sqrt_hd;
                    score_scratch[k_pos] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_all: f64 = 0.0;
                var sum_dist: f64 = 0.0;
                for (0..q_pos + 1) |k_pos| {
                    const e: f64 = @exp(@as(f64, @floatCast(score_scratch[k_pos] - max_s)));
                    sum_all += e;
                    if (k_pos >= 1 and k_pos < dist_end) sum_dist += e;
                }
                if (sum_all > 0.0) {
                    head_scores_out[h] += sum_dist / sum_all;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Full Streaming Analytical WSP Stage A Compiler (`--wsp-init`)
// ---------------------------------------------------------------------------

pub const WspOptions = struct {
    preset: conv_init.ConversionPreset = .auto,
    layer_map_mode: LayerMapMode = .asymmetric,
    overrides: conv_init.AsymmetricOverrides = .{},
    swa_window: u32 = photon.DEFAULT_LOCAL_SWA_WINDOW,
    sparse_recall_k: u32 = photon.DEFAULT_SPARSE_RECALL_TOP_K,
    indexer_dim: u32 = photon.DEFAULT_LIGHTNING_INDEXER_DIM,
    indexer_heads: u32 = photon.DEFAULT_LIGHTNING_INDEXER_HEADS,
    lambda_rel: f64 = 0.01,
    bos_sink_conv1: bool = true,
    bos_token_id: u32 = 0,
    seed: u64 = 42,
    num_threads: usize = 8,
    precision: TrainPrecision = .bf16_nax,
    /// Maximum calibration tokens to stream through teacher (`2,048–8,192`).
    max_cal_tokens: usize = 4096,
};

pub const WspInitReport = struct {
    weights: PhotonWeights,
    target_cfg: PhotonConfig,
    mapping: LayerMapping,
    bi_scores: []f64,
    layer_retrieval_scores: []f64,
    best_retrieval_layer: usize,
    chunker1_metrics: ?RidgeSolveMetrics,
    chunker2_metrics: ?RidgeSolveMetrics,
    conv2_metrics: ?RidgeSolveMetrics,
    conv1_metrics: ?RidgeSolveMetrics,
    indexer_metrics: ?IndexerPullbackMetrics,
    used_bos_sink_conv1: bool,
    peak_gpu_allocated_bytes: u64,
    wall_ms: f64,

    pub fn deinitMeta(self: *WspInitReport, allocator: std.mem.Allocator) void {
        allocator.free(self.bi_scores);
        allocator.free(self.layer_retrieval_scores);
    }
};

/// Compact FP32 adapter tensors for one PHOTON level (`chunker`, `converter`, `enc_final_norm`,
/// `dec_final_norm`). Holds ZERO backbone Transformer/GDN layers so 27B Stage A stays ~2 GiB!
pub const WspLevelAdapters = struct {
    chunker: photon.ChunkerWeights,
    converter: photon.ConverterWeights,
    enc_final_norm: HostTensor, // [D]
    dec_final_norm: HostTensor, // [D]

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig, lvl: usize) photon.Error!WspLevelAdapters {
        var chunker = try photon.ChunkerWeights.allocZeroed(allocator, cfg, lvl);
        errdefer chunker.deinit();
        var converter = try photon.ConverterWeights.allocZeroed(allocator, cfg, lvl);
        errdefer converter.deinit();
        var enc_final_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
        errdefer enc_final_norm.deinit();
        var dec_final_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
        errdefer dec_final_norm.deinit();
        return .{
            .chunker = chunker,
            .converter = converter,
            .enc_final_norm = enc_final_norm,
            .dec_final_norm = dec_final_norm,
        };
    }

    pub fn deinit(self: *WspLevelAdapters) void {
        self.chunker.deinit();
        self.converter.deinit();
        self.enc_final_norm.deinit();
        self.dec_final_norm.deinit();
    }
};

/// Compact host-FP32 adapter container returned by `runStreamingWspAdaptersOnly`
/// (~2 GiB at Qwen3.8-27B vs 110 GiB full host FP32 `PhotonWeights`).
/// Feeds directly into streaming GPU upload (`uploadStreamingFromSafetensors`) and streaming HINT8-PC export.
pub const WspAdapterInitReport = struct {
    allocator: std.mem.Allocator,
    target_cfg: PhotonConfig,
    mapping: LayerMapping,
    /// Detected safetensors key prefix (`"model.language_model."` or `"model."`).
    layer_prefix: []const u8,
    /// True when checkpoint RMSNorm weights (`input_layernorm`, `post_attention_layernorm`,
    /// `q_norm`, `k_norm`, `model.norm`) require `(1.0 + w)` folding (Qwen3.5 / Qwen3.8).
    fold_plus_one_norms: bool,

    // Compact FP32 adapter tensors (ZERO dec_embed, ZERO lm_head, ZERO backbone layers!)
    enc_embed: HostTensor, // [V, D_0_enc]
    start_latent: ?HostTensor, // [D] when start_latent_mode == .learned
    indexer_w_q: HostTensor, // [D_idx, D]
    indexer_w_k: HostTensor, // [D_idx, D]
    indexer_w_head: HostTensor, // [H_idx]
    levels: []WspLevelAdapters, // length target_cfg.num_levels

    // Analytical Stage A diagnostics
    bi_scores: []f64,
    layer_retrieval_scores: []f64,
    best_retrieval_layer: usize,
    chunker1_metrics: ?RidgeSolveMetrics,
    chunker2_metrics: ?RidgeSolveMetrics,
    conv2_metrics: ?RidgeSolveMetrics,
    conv1_metrics: ?RidgeSolveMetrics,
    indexer_metrics: ?IndexerPullbackMetrics,
    used_bos_sink_conv1: bool,
    peak_gpu_allocated_bytes: u64,
    wall_ms: f64,

    pub fn deinit(self: *WspAdapterInitReport) void {
        self.enc_embed.deinit();
        if (self.start_latent) |*sl| sl.deinit();
        self.indexer_w_q.deinit();
        self.indexer_w_k.deinit();
        self.indexer_w_head.deinit();
        for (self.levels) |*lv| lv.deinit();
        self.allocator.free(self.levels);
        self.allocator.free(self.bi_scores);
        self.allocator.free(self.layer_retrieval_scores);
    }

    /// Copies all solved FP32 adapter tensors into a pre-allocated matching `PhotonWeights`.
    pub fn applyToPhotonWeights(self: *const WspAdapterInitReport, dst: *PhotonWeights) Error!void {
        @memcpy(try dst.enc_embed.asSliceMut(f32), try self.enc_embed.asSliceConst(f32));
        if (self.start_latent) |*src_sl| {
            if (dst.start_latent) |*dst_sl| {
                @memcpy(try dst_sl.asSliceMut(f32), try src_sl.asSliceConst(f32));
            }
        }
        @memcpy(try dst.indexer_w_q.asSliceMut(f32), try self.indexer_w_q.asSliceConst(f32));
        @memcpy(try dst.indexer_w_k.asSliceMut(f32), try self.indexer_w_k.asSliceConst(f32));
        @memcpy(try dst.indexer_w_head.asSliceMut(f32), try self.indexer_w_head.asSliceConst(f32));
        for (self.levels, dst.levels) |*slv, *dlv| {
            @memcpy(try dlv.encoder.final_norm.asSliceMut(f32), try slv.enc_final_norm.asSliceConst(f32));
            @memcpy(try dlv.decoder.final_norm.asSliceMut(f32), try slv.dec_final_norm.asSliceConst(f32));
            @memcpy(try dlv.converter.weight.asSliceMut(f32), try slv.converter.weight.asSliceConst(f32));
            @memcpy(try dlv.converter.bias.asSliceMut(f32), try slv.converter.bias.asSliceConst(f32));
            switch (slv.chunker) {
                .concat => {},
                .rmsnorm_linear => |*sc| {
                    const dc = &dlv.chunker.rmsnorm_linear;
                    @memcpy(try dc.norm_weight.asSliceMut(f32), try sc.norm_weight.asSliceConst(f32));
                    @memcpy(try dc.proj_weight.asSliceMut(f32), try sc.proj_weight.asSliceConst(f32));
                    @memcpy(try dc.proj_bias.asSliceMut(f32), try sc.proj_bias.asSliceConst(f32));
                },
                .pos_linear => |*sc| {
                    const dc = &dlv.chunker.pos_linear;
                    @memcpy(try dc.pos_emb.asSliceMut(f32), try sc.pos_emb.asSliceConst(f32));
                    @memcpy(try dc.proj_weight.asSliceMut(f32), try sc.proj_weight.asSliceConst(f32));
                    @memcpy(try dc.proj_bias.asSliceMut(f32), try sc.proj_bias.asSliceConst(f32));
                },
                .linear => |*sc| {
                    const dc = &dlv.chunker.linear;
                    @memcpy(try dc.proj_weight.asSliceMut(f32), try sc.proj_weight.asSliceConst(f32));
                    @memcpy(try dc.proj_bias.asSliceMut(f32), try sc.proj_bias.asSliceConst(f32));
                },
            }
        }
    }
};

fn initChunkerPriors(cfg: *const PhotonConfig, chunker: *photon.ChunkerWeights, lvl: usize) core.Error!void {
    const d = cfg.d_model;
    const c_l = cfg.chunk_sizes[lvl];
    const d_in = cfg.chunkerInputDim(lvl);
    const flat_in = c_l * d_in;
    switch (chunker.*) {
        .concat => {},
        .rmsnorm_linear => |*cw| {
            @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
            const pw = try cw.proj_weight.asSliceMut(f32);
            @memset(pw, 0.0);
            if (d_in == d) {
                const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                for (0..d) |oi| {
                    for (0..c_l) |s| pw[oi * flat_in + s * d + oi] = inv_c;
                }
            } else if (flat_in == d) {
                for (0..d) |oi| pw[oi * flat_in + oi] = 1.0;
            }
            @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
        },
        .linear => |*cw| {
            const pw = try cw.proj_weight.asSliceMut(f32);
            @memset(pw, 0.0);
            if (d_in == d) {
                const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                for (0..d) |oi| {
                    for (0..c_l) |s| pw[oi * flat_in + s * d + oi] = inv_c;
                }
            } else if (flat_in == d) {
                for (0..d) |oi| pw[oi * flat_in + oi] = 1.0;
            }
            @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
        },
        .pos_linear => |*cw| {
            @memset(try cw.pos_emb.asSliceMut(f32), 0.0);
            const pw = try cw.proj_weight.asSliceMut(f32);
            @memset(pw, 0.0);
            if (d_in == d) {
                const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                for (0..d) |oi| {
                    for (0..c_l) |s| pw[oi * flat_in + s * d + oi] = inv_c;
                }
            } else if (flat_in == d) {
                for (0..d) |oi| pw[oi * flat_in + oi] = 1.0;
            }
            @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
        },
    }
}

fn runStreamingStackInPlace(
    gpu_layer: *StreamingQwen38LayerGpu,
    stream: *const StreamingSafetensors,
    prefix: []const u8,
    teacher_layers: []const usize,
    h_buf: []f32,
    n_seqs: usize,
    seq_len: usize,
    d: usize,
    micro_batch: usize,
    final_norm_w: []const f32,
    norm_eps: f32,
    device: *Device,
    peak_gpu_bytes: *u64,
) Error!void {
    if (n_seqs == 0 or seq_len == 0) return;
    const eff_mb = @max(@as(usize, 1), @min(micro_batch, @min(n_seqs, 16)));
    for (teacher_layers) |t_li| {
        try gpu_layer.loadLayerFromStream(stream, prefix, t_li);
        const cur_gpu = device.driverCurrentAllocatedBytes();
        if (cur_gpu > peak_gpu_bytes.*) peak_gpu_bytes.* = cur_gpu;

        var s_off: usize = 0;
        while (s_off < n_seqs) {
            const s_end: usize = @min(s_off + eff_mb, n_seqs);
            const mb = s_end - s_off;
            const h_mb = h_buf[s_off * seq_len * d .. s_end * seq_len * d];
            const out_mb = try gpu_layer.forwardLayerBatch(t_li, h_mb, mb, seq_len);
            @memcpy(h_mb, out_mb.h_out);
            s_off = s_end;
        }
    }
    photon.ops.rmsNormRows(h_buf, final_norm_w, norm_eps, n_seqs * seq_len, d, h_buf);
}

/// Runs the Streaming 1-Layer-at-a-Time Heterogeneous (or large Dense) WSP Stage A Compiler,
/// keeping peak GPU UMA strictly `< 4 GiB` (even at Qwen3.8-27B!) and returning ONLY the compact
/// FP32 adapter tensors (`WspAdapterInitReport`, ~2 GiB at 27B instead of 110 GiB `PhotonWeights`).
pub fn runStreamingWspAdaptersOnly(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels_opt: ?*const metal.GdnKernelLib,
    hf_dir: []const u8,
    cal_windows_in: []const []const u32,
    opts: WspOptions,
    log_writer: ?*Io.Writer,
) Error!WspAdapterInitReport {
    if (cal_windows_in.len == 0 or cal_windows_in[0].len < 16) return error.EmptyCorpus;
    const t_start = nowNs();

    // 1. Parse teacher config & open zero-payload-RAM streaming safetensors index
    const cfg_bytes = blk: {
        var dir = try Io.Dir.cwd().openDir(io, hf_dir, .{});
        defer dir.close(io);
        break :blk try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
    };
    defer allocator.free(cfg_bytes);
    var t_cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

    var stream = try StreamingSafetensors.openDirPath(allocator, io, hf_dir);
    defer stream.deinit();
    const prefix = stream.detectModelPrefix();
    t_cfg.resolveOptionalAttentionFromStore(&stream);

    // Initialize local GdnKernelLib on demand if caller did not pass one.
    var owned_gdn_lib: ?metal.GdnKernelLib = if (gdn_kernels_opt == null)
        try metal.GdnKernelLib.init(device)
    else
        null;
    defer if (owned_gdn_lib) |*g| g.deinit();
    const gdn_kernels: *const metal.GdnKernelLib = gdn_kernels_opt orelse &owned_gdn_lib.?;

    // Preview spec to know exact `d_0_enc`, chunk sizes, prefix lengths before Pass 1.
    const preview_spec = try conv_init.resolveTargetSpecEx(t_cfg, opts.preset, opts.layer_map_mode, opts.overrides);
    const num_levels = preview_spec.target_cfg.num_levels;
    const d_0_enc = preview_spec.target_cfg.d_0_enc;
    const c1 = preview_spec.target_cfg.chunk_sizes[0];
    const r1 = preview_spec.target_cfg.prefix_lens[0];
    const c2: usize = if (num_levels >= 2) preview_spec.target_cfg.chunk_sizes[1] else 1;
    const r2: usize = if (num_levels >= 2) preview_spec.target_cfg.prefix_lens[1] else 1;

    const n_teacher = t_cfg.n_layers;
    const d = t_cfg.d_model;
    const seq_len = cal_windows_in[0].len;
    const max_win: usize = @max(@as(usize, 1), opts.max_cal_tokens / seq_len);
    const n_win: usize = @min(cal_windows_in.len, max_win);
    const cal_windows = cal_windows_in[0..n_win];

    if (log_writer) |lw| {
        try lw.print(
            "[WSP Stage A Adapters-Only] Streaming teacher ({d}L hetero={} gdn={} D={d} d_ff={d} {d}:{d} hd={d} rot={d} V={d} prefix={s}) over {d}x{d} ({d} cal tok)...\n",
            .{
                n_teacher,
                t_cfg.is_qwen38_hybrid,
                t_cfg.hasGdnLayers(),
                d,
                t_cfg.d_ff,
                t_cfg.n_heads,
                t_cfg.n_kv_heads,
                t_cfg.head_dim,
                t_cfg.rotaryDim(),
                t_cfg.vocab_size,
                prefix,
                n_win,
                seq_len,
                n_win * seq_len,
            },
        );
        try lw.flush();
    }

    // 2. Stream embeddings, extract `bos_vec` + calibration window embeddings, then free `embed_tokens`
    //    right after layer-0 Weighted SVD!
    var name_buf: [192]u8 = undefined;
    const emb_name = std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;

    var embed_tokens_opt: ?HostTensor = try HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d });
    defer if (embed_tokens_opt) |*et| et.deinit();
    try stream.readCheckedHostTensor(emb_name, &embed_tokens_opt.?);
    const emb_slice = try embed_tokens_opt.?.asSliceConst(f32);

    const bos_vec = try allocator.alloc(f32, d);
    defer allocator.free(bos_vec);
    const safe_bos: usize = if (opts.bos_token_id < t_cfg.vocab_size) @intCast(opts.bos_token_id) else 0;
    @memcpy(bos_vec, emb_slice[safe_bos * d ..][0..d]);

    const tok_weights = try allocator.alloc(f32, t_cfg.vocab_size);
    defer allocator.free(tok_weights);
    @memset(tok_weights, 0.05);
    for (cal_windows) |win| {
        for (win) |tid| {
            if (tid < t_cfg.vocab_size) tok_weights[tid] += 1.0;
        }
    }

    // Current activations `h_cur [n_win, seq_len, d]` + optional copy of raw window embeddings
    const h_cur = try allocator.alloc(f32, n_win * seq_len * d);
    defer allocator.free(h_cur);
    for (cal_windows, 0..) |win, wi| {
        try photon.ops.embedLookup(win, emb_slice, t_cfg.vocab_size, d, h_cur[wi * seq_len * d ..][0 .. seq_len * d]);
    }
    const need_embed_win = (preview_spec.target_cfg.chunkerTypeAt(0) != .concat) or !opts.bos_sink_conv1;
    const h_embed_win: ?[]f32 = if (need_embed_win) blk: {
        const copy = try allocator.alloc(f32, h_cur.len);
        @memcpy(copy, h_cur);
        break :blk copy;
    } else null;
    defer if (h_embed_win) |ew| allocator.free(ew);

    // Allocate `enc_embed` right away so we can solve Weighted SVD at layer 0 and free `embed_tokens`!
    var enc_embed = try HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d_0_enc });
    errdefer enc_embed.deinit();

    // 3. Pass 1: Stream teacher layers 0..N-1 ONE AT A TIME on GPU (< 1.5 GiB GPU UMA even at 27B!)
    const stride2 = c1 * c2;
    const q1 = seq_len / c1;
    const q2 = seq_len / stride2;
    const n1 = (seq_len + c1 - 1) / c1;
    const n2 = (seq_len + stride2 - 1) / stride2;

    const bi_scores = try allocator.alloc(f64, n_teacher);
    errdefer allocator.free(bi_scores);
    @memset(bi_scores, 0.0);

    const layer_ret_scores = try allocator.alloc(f64, n_teacher);
    errdefer allocator.free(layer_ret_scores);
    @memset(layer_ret_scores, 0.0);

    const all_head_ret = try allocator.alloc(f64, n_teacher * t_cfg.n_heads);
    defer allocator.free(all_head_ret);
    @memset(all_head_ret, 0.0);

    const meta_end_rows = n_win * q2;
    const meta_pref_rows = if (n2 > 1) n_win * (n2 - 1) * r2 else 0;
    const tap_meta_end = try allocator.alloc([]f32, n_teacher);
    var tap_end_init: usize = 0;
    defer {
        for (tap_meta_end[0..tap_end_init]) |b| allocator.free(b);
        allocator.free(tap_meta_end);
    }
    const tap_meta_pref = try allocator.alloc([]f32, n_teacher);
    var tap_pref_init: usize = 0;
    defer {
        for (tap_meta_pref[0..tap_pref_init]) |b| allocator.free(b);
        allocator.free(tap_meta_pref);
    }
    for (0..n_teacher) |li| {
        tap_meta_end[li] = try allocator.alloc(f32, @max(meta_end_rows * d, 1));
        tap_end_init += 1;
        tap_meta_pref[li] = try allocator.alloc(f32, @max(meta_pref_rows * d, 1));
        tap_pref_init += 1;
    }

    var gpu_layer = try StreamingQwen38LayerGpu.init(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        gdn_kernels,
        t_cfg,
        opts.precision,
    );
    defer gpu_layer.deinit();

    const score_scratch = try allocator.alloc(f32, seq_len);
    defer allocator.free(score_scratch);

    var peak_gpu_bytes: u64 = device.driverCurrentAllocatedBytes();
    const micro_batch: usize = if (d >= 4096) @min(n_win, 4) else @min(n_win, 8);
    var rng = DeterministicRng.init(opts.seed);

    for (0..n_teacher) |li| {
        // Record compact pre-layer hidden taps BEFORE running layer `li`
        for (0..n_win) |wi| {
            const h_w = h_cur[wi * seq_len * d ..][0 .. seq_len * d];
            if (q2 > 0) {
                for (0..q2) |g| {
                    const t_pos = (g + 1) * stride2 - 1;
                    @memcpy(tap_meta_end[li][(wi * q2 + g) * d ..][0..d], h_w[t_pos * d ..][0..d]);
                }
            }
            if (n2 > 1) {
                for (1..n2) |g| {
                    const dst_row = tap_meta_pref[li][(wi * (n2 - 1) + (g - 1)) * r2 * d ..][0 .. r2 * d];
                    for (0..r2) |r| {
                        const base_pos = g * stride2;
                        const t_pos = if (base_pos + r >= r2) base_pos + r - r2 else 0;
                        @memcpy(dst_row[r * d ..][0..d], h_w[t_pos * d ..][0..d]);
                    }
                }
            }
        }

        try gpu_layer.loadLayerFromStream(&stream, prefix, li);
        const cur_gpu = device.driverCurrentAllocatedBytes();
        if (cur_gpu > peak_gpu_bytes) peak_gpu_bytes = cur_gpu;

        // Solve Weighted SVD `enc_embed` right at layer 0 using layer-0 sensitivity, then release `embed_tokens`!
        if (li == 0) {
            const layer0_sens = try gpu_layer.computeLoadedLayerInputSensitivity(allocator);
            defer allocator.free(layer0_sens);
            try initEncEmbedWeightedSvd(
                allocator,
                try embed_tokens_opt.?.asSliceConst(f32),
                t_cfg.vocab_size,
                d,
                d_0_enc,
                tok_weights,
                layer0_sens,
                try enc_embed.asSliceMut(f32),
                14,
                &rng,
                opts.num_threads,
            );
            embed_tokens_opt.?.deinit();
            embed_tokens_opt = null;
        }

        var bi_weighted: f64 = 0.0;
        var bi_rows: usize = 0;
        const head_slice = all_head_ret[li * t_cfg.n_heads ..][0..t_cfg.n_heads];

        var w_off: usize = 0;
        while (w_off < n_win) {
            const w_end: usize = @min(w_off + micro_batch, n_win);
            const mb = w_end - w_off;
            const h_mb = h_cur[w_off * seq_len * d .. w_end * seq_len * d];
            const out_mb = try gpu_layer.forwardLayerBatch(li, h_mb, mb, seq_len);

            const bi_mb = computeBlockInfluence(h_mb, out_mb.h_out, mb * seq_len, d);
            bi_weighted += bi_mb * @as(f64, @floatFromInt(mb * seq_len));
            bi_rows += mb * seq_len;

            if (out_mb.q_rot != null and out_mb.k_rot != null) {
                accumulateRetrievalHeadScores(
                    out_mb.q_rot.?,
                    out_mb.k_rot.?,
                    mb,
                    seq_len,
                    t_cfg.n_heads,
                    t_cfg.n_kv_heads,
                    t_cfg.head_dim,
                    opts.swa_window,
                    head_slice,
                    score_scratch,
                );
            }

            @memcpy(h_mb, out_mb.h_out);
            w_off = w_end;
        }

        bi_scores[li] = if (bi_rows > 0) bi_weighted / @as(f64, @floatFromInt(bi_rows)) else 0.0;
        if (!t_cfg.layerIsGdn(li)) {
            var ret_sum: f64 = 0.0;
            for (head_slice) |hs| ret_sum += hs;
            const mean_ret = ret_sum / @as(f64, @floatFromInt(@max(t_cfg.n_heads, 1)));
            const nope_bonus: f64 = if (!t_cfg.layerUsesRope(li)) 1.25 else 1.0;
            layer_ret_scores[li] = mean_ret * nope_bonus;
        } else {
            layer_ret_scores[li] = 0.0;
        }
    }

    // Pick best retrieval layer strictly among full-attention layers (`!layerIsGdn(li)`).
    var best_ret_layer: usize = n_teacher - 1;
    var best_ret_val: f64 = -1.0;
    for (0..n_teacher) |li| {
        if (t_cfg.layerIsGdn(li)) continue;
        if (layer_ret_scores[li] > best_ret_val) {
            best_ret_val = layer_ret_scores[li];
            best_ret_layer = li;
        }
    }

    // 4. Resolve final macro-block-aware `target_cfg` & `mapping` using BI + Retrieval scores!
    var spec = try conv_init.resolveTargetSpecEx(t_cfg, opts.preset, opts.layer_map_mode, opts.overrides);
    if (opts.layer_map_mode == .asymmetric or spec.resolved_preset == .qwen38_27b or t_cfg.hasGdnLayers()) {
        if (t_cfg.hasGdnLayers()) {
            spec.mapping = try conv_init.computeHeterogeneousAsymmetricLayerMapping(
                t_cfg,
                spec.target_cfg.encLayersAt(0),
                if (num_levels >= 2) spec.target_cfg.encLayersAt(1) else 1,
                if (num_levels >= 2) spec.target_cfg.decLayersAt(1) else 1,
                spec.target_cfg.decLayersAt(0),
                bi_scores,
                layer_ret_scores,
            );
        } else if (opts.layer_map_mode == .asymmetric) {
            spec.mapping = try conv_init.computeAsymmetricLayerMapping(
                n_teacher,
                spec.target_cfg.encLayersAt(0),
                spec.target_cfg.encLayersAt(1),
                spec.target_cfg.decLayersAt(1),
                spec.target_cfg.decLayersAt(0),
                bi_scores,
                layer_ret_scores,
            );
        }
        conv_init.applyTeacherHeteroMasksToConfig(t_cfg, &spec.mapping, &spec.target_cfg);
    }
    spec.target_cfg.local_swa_window = opts.swa_window;
    spec.target_cfg.sparse_recall_top_k = opts.sparse_recall_k;
    spec.target_cfg.lightning_indexer_dim = opts.indexer_dim;
    spec.target_cfg.lightning_indexer_heads = opts.indexer_heads;
    try spec.target_cfg.validate();

    const target_cfg = spec.target_cfg;
    const mapping = spec.mapping;

    if (log_writer) |lw| {
        const enc2_l: usize = if (target_cfg.num_levels >= 2) target_cfg.encLayersAt(1) else 0;
        const dec2_l: usize = if (target_cfg.num_levels >= 2) target_cfg.decLayersAt(1) else 0;
        try lw.print(
            "[WSP Stage A Adapters-Only] Map: enc=[{d},{d}] dec=[{d},{d}] dropped={d} best_ret_layer={d} | enc_gdn=[0x{x},0x{x}] dec_gdn=[0x{x},0x{x}]\n",
            .{
                target_cfg.encLayersAt(0),
                enc2_l,
                target_cfg.decLayersAt(0),
                dec2_l,
                mapping.droppedLayers(n_teacher),
                best_ret_layer,
                target_cfg.enc_gdn_mask[0],
                target_cfg.enc_gdn_mask[1],
                target_cfg.dec_gdn_mask[0],
                target_cfg.dec_gdn_mask[1],
            },
        );
        try lw.flush();
    }

    // 5. Allocate ONLY compact FP32 adapter tensors (~2 GiB at 27B vs 110 GiB full PhotonWeights!)
    var start_latent: ?HostTensor = switch (target_cfg.start_latent_mode) {
        .learned => try HostTensor.allocZeroed(allocator, .f32, &.{d}),
        .zeros => null,
    };
    errdefer if (start_latent) |*sl| sl.deinit();

    var indexer_w_q = try HostTensor.allocZeroed(allocator, .f32, &.{ @as(usize, target_cfg.lightning_indexer_dim), d });
    errdefer indexer_w_q.deinit();
    var indexer_w_k = try HostTensor.allocZeroed(allocator, .f32, &.{ @as(usize, target_cfg.lightning_indexer_dim), d });
    errdefer indexer_w_k.deinit();
    var indexer_w_head = try HostTensor.allocZeroed(allocator, .f32, &.{@as(usize, target_cfg.lightning_indexer_heads)});
    errdefer indexer_w_head.deinit();
    @memset(try indexer_w_head.asSliceMut(f32), 1.0 / @as(f32, @floatFromInt(target_cfg.lightning_indexer_heads)));

    const levels = try allocator.alloc(WspLevelAdapters, target_cfg.num_levels);
    var lv_init: usize = 0;
    errdefer {
        for (levels[0..lv_init]) |*lv| lv.deinit();
        allocator.free(levels);
    }
    for (levels, 0..) |*lv, lvl| {
        lv.* = try WspLevelAdapters.allocZeroed(allocator, &target_cfg, lvl);
        lv_init += 1;
        @memset(try lv.enc_final_norm.asSliceMut(f32), 1.0);
        @memset(try lv.dec_final_norm.asSliceMut(f32), 1.0);
        try initChunkerPriors(&target_cfg, &lv.chunker, lvl);
        const r_l = target_cfg.prefix_lens[lvl];
        const cw = try lv.converter.weight.asSliceMut(f32);
        const cb = try lv.converter.bias.asSliceMut(f32);
        @memset(cw, 0.0);
        @memset(cb, 0.0);
        for (0..r_l) |r| {
            for (0..d) |i| cw[r * d * d + i * d + i] = 1.0;
        }
    }

    // Load folded teacher final norm into `levels[0].dec_final_norm`
    const norm_name = std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{prefix}) catch return error.InvalidDimensions;
    try stream.readCheckedHostTensorFoldPlusOne(norm_name, &levels[0].dec_final_norm, t_cfg.fold_plus_one_norms);

    // 6. Analytical Stage A Adapter Solves using 1-layer GPU streaming (< 4 GiB peak GPU!)
    var chunker1_metrics: ?RidgeSolveMetrics = null;
    var chunker2_metrics: ?RidgeSolveMetrics = null;
    var conv2_metrics: ?RidgeSolveMetrics = null;
    var conv1_metrics: ?RidgeSolveMetrics = null;
    var indexer_metrics: ?IndexerPullbackMetrics = null;

    const enc_emb_const = try enc_embed.asSliceConst(f32);
    const flat1 = c1 * d_0_enc;
    const x_c1_packed = try allocator.alloc(f32, @max(n_win * q1 * flat1, 1));
    defer allocator.free(x_c1_packed);
    for (cal_windows, 0..) |win, wi| {
        for (0..q1) |g| {
            const dst_x = x_c1_packed[(wi * q1 + g) * flat1 ..][0..flat1];
            for (0..c1) |s| {
                const tok: usize = @intCast(win[g * c1 + s]);
                @memcpy(dst_x[s * d_0_enc ..][0..d_0_enc], enc_emb_const[tok * d_0_enc ..][0..d_0_enc]);
            }
        }
    }

    const h_e1 = try allocator.alloc(f32, @max(n_win * q1 * d, 1));
    defer allocator.free(h_e1);
    if (target_cfg.chunkerTypeAt(0) != .concat and q1 > 0) {
        const n_c1 = n_win * q1;
        const x_c1_normed = try allocator.alloc(f32, n_c1 * flat1);
        defer allocator.free(x_c1_normed);
        @memcpy(x_c1_normed, x_c1_packed[0 .. n_c1 * flat1]);
        if (target_cfg.chunkerTypeAt(0) == .rmsnorm_linear) {
            const nw = try levels[0].chunker.rmsnorm_linear.norm_weight.asSliceConst(f32);
            photon.ops.rmsNormRows(x_c1_normed, nw, target_cfg.norm_eps, n_c1, flat1, x_c1_normed);
        }
        const y_c1 = try allocator.alloc(f32, n_c1 * d);
        defer allocator.free(y_c1);
        const ew = h_embed_win.?;
        for (0..n_win) |wi| {
            for (0..q1) |g| {
                const t_pos = (g + 1) * c1 - 1;
                @memcpy(y_c1[(wi * q1 + g) * d ..][0..d], ew[(wi * seq_len + t_pos) * d ..][0..d]);
            }
        }
        const pw1: []f32 = switch (levels[0].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .concat => unreachable,
        };
        const pb1: []f32 = switch (levels[0].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .concat => unreachable,
        };
        chunker1_metrics = try solvePriorCenteredDualRidge(allocator, x_c1_normed, y_c1, null, n_c1, flat1, d, opts.lambda_rel, pw1, pb1);
        teacher.linearForwardParallel(x_c1_normed, pw1, pb1, n_c1, flat1, d, h_e1[0 .. n_c1 * d], opts.num_threads);
    } else if (q1 > 0) {
        @memcpy(h_e1[0 .. n_win * q1 * d], x_c1_packed[0 .. n_win * q1 * d]);
    }

    // Stream `enc[1]` 1 layer at a time!
    if (q1 > 0) {
        try runStreamingStackInPlace(
            &gpu_layer,
            &stream,
            prefix,
            mapping.enc1Slice(),
            h_e1[0 .. n_win * q1 * d],
            n_win,
            q1,
            d,
            micro_batch,
            try levels[0].enc_final_norm.asSliceConst(f32),
            target_cfg.norm_eps,
            device,
            &peak_gpu_bytes,
        );
    }

    // Level 2: `chunker[2]`, `enc[2]`, `start_latent`, `conv[2]`, Lightning Indexer pullback
    var h_e2_opt: ?[]f32 = null;
    defer if (h_e2_opt) |buf| allocator.free(buf);

    if (target_cfg.num_levels >= 2 and q2 > 0) {
        const flat2 = c2 * d;
        const x_c2 = try allocator.alloc(f32, meta_end_rows * flat2);
        defer allocator.free(x_c2);
        for (0..n_win) |wi| {
            for (0..q2) |g| {
                const dst_row = x_c2[(wi * q2 + g) * flat2 ..][0..flat2];
                @memcpy(dst_row, h_e1[(wi * q1 + g * c2) * d ..][0..flat2]);
            }
        }
        switch (levels[1].chunker) {
            .rmsnorm_linear => |*cw| {
                const nw = try cw.norm_weight.asSliceConst(f32);
                photon.ops.rmsNormRows(x_c2, nw, target_cfg.norm_eps, meta_end_rows, flat2, x_c2);
            },
            .pos_linear => |*cw| {
                const pe = try cw.pos_emb.asSliceConst(f32);
                for (0..meta_end_rows) |r| {
                    const row = x_c2[r * flat2 ..][0..flat2];
                    for (0..flat2) |k| row[k] += pe[k];
                }
            },
            .linear, .concat => {},
        }

        if (target_cfg.chunkerTypeAt(1) != .concat) {
            const w0_c2 = try allocator.alloc(f32, d * flat2);
            defer allocator.free(w0_c2);
            @memset(w0_c2, 0.0);
            const inv_c2: f32 = 1.0 / @as(f32, @floatFromInt(c2));
            for (0..d) |oi| {
                for (0..c2) |s| w0_c2[oi * flat2 + s * d + oi] = inv_c2;
            }
            const pw2: []f32 = switch (levels[1].chunker) {
                .rmsnorm_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
                .pos_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
                .linear => |*cw| try cw.proj_weight.asSliceMut(f32),
                .concat => unreachable,
            };
            const pb2: []f32 = switch (levels[1].chunker) {
                .rmsnorm_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
                .pos_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
                .linear => |*cw| try cw.proj_bias.asSliceMut(f32),
                .concat => unreachable,
            };
            const y_c2 = tap_meta_end[mapping.enc2_layers[0]][0 .. meta_end_rows * d];
            chunker2_metrics = try solvePriorCenteredDualRidge(allocator, x_c2, y_c2, w0_c2, meta_end_rows, flat2, d, opts.lambda_rel, pw2, pb2);
        }

        // Compute `h_e2 = chunker[2](x_c2)` and stream `enc[2]` 1 layer at a time!
        const h_e2 = try allocator.alloc(f32, meta_end_rows * d);
        h_e2_opt = h_e2;
        switch (levels[1].chunker) {
            .concat => @memcpy(h_e2, x_c2[0 .. meta_end_rows * d]),
            .rmsnorm_linear => |*cw| teacher.linearForwardParallel(x_c2, try cw.proj_weight.asSliceConst(f32), try cw.proj_bias.asSliceConst(f32), meta_end_rows, flat2, d, h_e2, opts.num_threads),
            .pos_linear => |*cw| teacher.linearForwardParallel(x_c2, try cw.proj_weight.asSliceConst(f32), try cw.proj_bias.asSliceConst(f32), meta_end_rows, flat2, d, h_e2, opts.num_threads),
            .linear => |*cw| teacher.linearForwardParallel(x_c2, try cw.proj_weight.asSliceConst(f32), try cw.proj_bias.asSliceConst(f32), meta_end_rows, flat2, d, h_e2, opts.num_threads),
        }

        try runStreamingStackInPlace(
            &gpu_layer,
            &stream,
            prefix,
            mapping.enc2Slice(),
            h_e2,
            n_win,
            q2,
            d,
            micro_batch,
            try levels[1].enc_final_norm.asSliceConst(f32),
            target_cfg.norm_eps,
            device,
            &peak_gpu_bytes,
        );

        // Empirical `start_latent` = mean of `h_e2`
        if (start_latent) |*sl| {
            const sl_sum = try allocator.alloc(f64, d);
            defer allocator.free(sl_sum);
            @memset(sl_sum, 0.0);
            for (0..meta_end_rows) |r| {
                const row = h_e2[r * d ..][0..d];
                for (0..d) |j| sl_sum[j] += @floatCast(row[j]);
            }
            const sl_s = try sl.asSliceMut(f32);
            const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(meta_end_rows));
            for (0..d) |j| sl_s[j] = @floatCast(sl_sum[j] * inv_c);
        }

        if (n2 > 1) {
            const rows_c2 = n_win * (n2 - 1);
            const x_conv2 = try allocator.alloc(f32, rows_c2 * d);
            defer allocator.free(x_conv2);
            for (0..n_win) |wi| {
                const src = h_e2[wi * q2 * d ..][0 .. (n2 - 1) * d];
                @memcpy(x_conv2[wi * (n2 - 1) * d ..][0 .. (n2 - 1) * d], src);
            }
            const y_conv2 = tap_meta_pref[mapping.dec2_layers[0]][0 .. rows_c2 * r2 * d];
            conv2_metrics = try solvePriorCenteredDualRidge(
                allocator,
                x_conv2,
                y_conv2,
                null,
                rows_c2,
                d,
                r2 * d,
                opts.lambda_rel,
                try levels[1].converter.weight.asSliceMut(f32),
                try levels[1].converter.bias.asSliceMut(f32),
            );

            // WSP-3 Retrieval-Head Pullback for Lightning Indexer using `best_ret_layer` (always full-attention!)
            const per_w = @min(n2 - 1, q2);
            const n_idx_rows = n_win * per_w;
            if (n_idx_rows >= 4) {
                const h_ret = try allocator.alloc(f32, n_idx_rows * d);
                defer allocator.free(h_ret);
                const x_ret = try allocator.alloc(f32, n_idx_rows * d);
                defer allocator.free(x_ret);
                var out_r: usize = 0;
                for (0..n_win) |wi| {
                    for (0..per_w) |g| {
                        @memcpy(x_ret[out_r * d ..][0..d], x_conv2[(wi * (n2 - 1) + g) * d ..][0..d]);
                        @memcpy(h_ret[out_r * d ..][0..d], tap_meta_end[best_ret_layer][(wi * q2 + g) * d ..][0..d]);
                        out_r += 1;
                    }
                }

                const q_dim = t_cfg.n_heads * t_cfg.head_dim;
                const q_proj_out = t_cfg.qProjOutDim();
                const kv_dim = t_cfg.n_kv_heads * t_cfg.head_dim;
                const wq_raw = try allocator.alloc(f32, q_proj_out * d);
                defer allocator.free(wq_raw);
                const wk_raw = try allocator.alloc(f32, kv_dim * d);
                defer allocator.free(wk_raw);
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&name_buf, prefix, best_ret_layer, "self_attn.q_proj.weight"), wq_raw);
                try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&name_buf, prefix, best_ret_layer, "self_attn.k_proj.weight"), wk_raw);

                // De-interleave per-head `[Q_h, Gate_h]` -> `[Q_h]` when `attn_output_gate == true`
                const wq_only: []const f32 = if (t_cfg.attn_output_gate) blk_q: {
                    const tmp = try allocator.alloc(f32, q_dim * d);
                    for (0..t_cfg.n_heads) |h| {
                        const src_off = (2 * h * t_cfg.head_dim) * d;
                        const dst_off = (h * t_cfg.head_dim) * d;
                        @memcpy(tmp[dst_off .. dst_off + t_cfg.head_dim * d], wq_raw[src_off .. src_off + t_cfg.head_dim * d]);
                    }
                    break :blk_q tmp;
                } else wq_raw;
                defer if (t_cfg.attn_output_gate) allocator.free(wq_only);

                indexer_metrics = try initLightningIndexerPullback(
                    allocator,
                    wq_only,
                    wk_raw,
                    t_cfg.n_heads,
                    t_cfg.n_kv_heads,
                    t_cfg.head_dim,
                    t_cfg.layerUsesRope(best_ret_layer),
                    all_head_ret[best_ret_layer * t_cfg.n_heads ..][0..t_cfg.n_heads],
                    x_ret,
                    h_ret,
                    out_r,
                    d,
                    target_cfg.lightning_indexer_dim,
                    target_cfg.lightning_indexer_heads,
                    opts.lambda_rel,
                    try indexer_w_q.asSliceMut(f32),
                    try indexer_w_k.asSliceMut(f32),
                    try indexer_w_head.asSliceMut(f32),
                );
            }
        }
    }

    // 7. `conv[1]`: Exact Zero-Shock BOS-Sink when `bos_sink_conv1` and `dec1[0] == 0`!
    const use_bos_sink = opts.bos_sink_conv1 and (mapping.dec1_layers[0] == 0);
    if (use_bos_sink) {
        const conv_w = try levels[0].converter.weight.asSliceMut(f32);
        const conv_b = try levels[0].converter.bias.asSliceMut(f32);
        @memset(conv_w, 0.0);
        for (0..r1) |r| {
            @memcpy(conv_b[r * d ..][0..d], bos_vec);
        }
    } else if (n1 > 1) {
        const rows_c1 = n_win * (n1 - 1);
        const x_conv1 = try allocator.alloc(f32, rows_c1 * d);
        defer allocator.free(x_conv1);
        if (target_cfg.num_levels == 1) {
            for (0..n_win) |wi| {
                @memcpy(x_conv1[wi * (n1 - 1) * d ..][0 .. (n1 - 1) * d], h_e1[wi * q1 * d ..][0 .. (n1 - 1) * d]);
            }
        } else {
            // Stream `dec[2]` over `n_win * n2` meta-chunks (`len = r2 + c2 - 1`) to get `x_conv1`!
            const h_e2 = h_e2_opt.?;
            const top_shifted = try allocator.alloc(f32, n_win * n2 * d);
            defer allocator.free(top_shifted);
            for (0..n_win) |wi| {
                const dst = top_shifted[wi * n2 * d ..][0 .. n2 * d];
                if (start_latent) |*sl| {
                    @memcpy(dst[0..d], try sl.asSliceConst(f32));
                } else {
                    @memset(dst[0..d], 0.0);
                }
                if (n2 > 1) {
                    @memcpy(dst[d .. n2 * d], h_e2[wi * q2 * d ..][0 .. (n2 - 1) * d]);
                }
            }
            const conv2_pref = try allocator.alloc(f32, n_win * n2 * r2 * d);
            defer allocator.free(conv2_pref);
            teacher.linearForwardParallel(
                top_shifted,
                try levels[1].converter.weight.asSliceConst(f32),
                try levels[1].converter.bias.asSliceConst(f32),
                n_win * n2,
                d,
                r2 * d,
                conv2_pref,
                opts.num_threads,
            );
            const dec2_seq_len = r2 + c2 - 1;
            const dec2_in = try allocator.alloc(f32, n_win * n2 * dec2_seq_len * d);
            defer allocator.free(dec2_in);
            for (0..n_win) |wi| {
                for (0..n2) |g| {
                    const chunk_dst = dec2_in[(wi * n2 + g) * dec2_seq_len * d ..][0 .. dec2_seq_len * d];
                    @memcpy(chunk_dst[0 .. r2 * d], conv2_pref[(wi * n2 + g) * r2 * d ..][0 .. r2 * d]);
                    for (0..c2 - 1) |k| {
                        const child_idx = g * c2 + k;
                        if (child_idx < q1) {
                            @memcpy(chunk_dst[(r2 + k) * d ..][0..d], h_e1[(wi * q1 + child_idx) * d ..][0..d]);
                        } else {
                            @memset(chunk_dst[(r2 + k) * d ..][0..d], 0.0);
                        }
                    }
                }
            }
            try runStreamingStackInPlace(
                &gpu_layer,
                &stream,
                prefix,
                mapping.dec2Slice(),
                dec2_in,
                n_win * n2,
                dec2_seq_len,
                d,
                @min(n_win * n2, 16),
                try levels[1].dec_final_norm.asSliceConst(f32),
                target_cfg.norm_eps,
                device,
                &peak_gpu_bytes,
            );
            // Extract reconstructions: positions `r2 - 1 .. r2 + c2 - 2` of each meta-chunk give `c2` child latents
            for (0..n_win) |wi| {
                var dst_c: usize = 0;
                for (0..n2) |g| {
                    const chunk_out = dec2_in[(wi * n2 + g) * dec2_seq_len * d ..][0 .. dec2_seq_len * d];
                    for (0..c2) |k| {
                        if (dst_c >= n1 - 1) break;
                        const src_pos = (r2 - 1) + k;
                        @memcpy(x_conv1[(wi * (n1 - 1) + dst_c) * d ..][0..d], chunk_out[src_pos * d ..][0..d]);
                        dst_c += 1;
                    }
                }
            }
        }
        const y_conv1 = try allocator.alloc(f32, rows_c1 * r1 * d);
        defer allocator.free(y_conv1);
        const ew = h_embed_win.?;
        for (0..n_win) |wi| {
            for (1..n1) |g| {
                const dst_row = y_conv1[(wi * (n1 - 1) + (g - 1)) * r1 * d ..][0 .. r1 * d];
                for (0..r1) |r| {
                    const base_pos = g * c1;
                    const t_pos = if (base_pos + r >= r1) base_pos + r - r1 else 0;
                    @memcpy(dst_row[r * d ..][0..d], ew[(wi * seq_len + t_pos) * d ..][0..d]);
                }
            }
        }
        conv1_metrics = try solvePriorCenteredDualRidge(
            allocator,
            x_conv1,
            y_conv1,
            null,
            rows_c1,
            d,
            r1 * d,
            opts.lambda_rel,
            try levels[0].converter.weight.asSliceMut(f32),
            try levels[0].converter.bias.asSliceMut(f32),
        );
    }

    const wall_ms: f64 = @as(f64, @floatFromInt(nowNs() - t_start)) / 1_000_000.0;
    if (log_writer) |lw| {
        try lw.print(
            "[WSP Stage A Adapters-Only] Complete in {d:.1} ms | peak_gpu={d:.2} GiB | conv1_bos_sink={} | chunker2_mse={e:.3}->{e:.3} | conv2_mse={e:.3}->{e:.3}\n",
            .{
                wall_ms,
                @as(f64, @floatFromInt(peak_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0),
                use_bos_sink,
                if (chunker2_metrics) |m| m.mse_before_centered else 0.0,
                if (chunker2_metrics) |m| m.mse_after else 0.0,
                if (conv2_metrics) |m| m.mse_before_centered else 0.0,
                if (conv2_metrics) |m| m.mse_after else 0.0,
            },
        );
        if (indexer_metrics) |im| {
            try lw.print(
                "[WSP Stage A Adapters-Only] Indexer pullback (layer {d}): Q_mse={e:.3}->{e:.3} K_mse={e:.3}->{e:.3} heads={any}\n",
                .{ best_ret_layer, im.q_mse_before, im.q_mse_after, im.k_mse_before, im.k_mse_after, im.selected_heads[0..im.num_selected_heads] },
            );
        }
        try lw.flush();
    }

    return .{
        .allocator = allocator,
        .target_cfg = target_cfg,
        .mapping = mapping,
        .layer_prefix = prefix,
        .fold_plus_one_norms = t_cfg.fold_plus_one_norms,
        .enc_embed = enc_embed,
        .start_latent = start_latent,
        .indexer_w_q = indexer_w_q,
        .indexer_w_k = indexer_w_k,
        .indexer_w_head = indexer_w_head,
        .levels = levels,
        .bi_scores = bi_scores,
        .layer_retrieval_scores = layer_ret_scores,
        .best_retrieval_layer = best_ret_layer,
        .chunker1_metrics = chunker1_metrics,
        .chunker2_metrics = chunker2_metrics,
        .conv2_metrics = conv2_metrics,
        .conv1_metrics = conv1_metrics,
        .indexer_metrics = indexer_metrics,
        .used_bos_sink_conv1 = use_bos_sink,
        .peak_gpu_allocated_bytes = peak_gpu_bytes,
        .wall_ms = wall_ms,
    };
}

pub fn allocSingleTeacherLayer(allocator: std.mem.Allocator, cfg: TeacherConfig) Error!TransformerLayerWeights {
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    var attn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
    errdefer attn_norm.deinit();
    var w_q = try HostTensor.allocZeroed(allocator, .f32, &.{ q_dim, cfg.d_model });
    errdefer w_q.deinit();
    var w_k = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, cfg.d_model });
    errdefer w_k.deinit();
    var w_v = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, cfg.d_model });
    errdefer w_v.deinit();
    var w_o = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_model, q_dim });
    errdefer w_o.deinit();
    var q_bias: ?HostTensor = if (cfg.has_qkv_bias) try HostTensor.allocZeroed(allocator, .f32, &.{q_dim}) else null;
    errdefer if (q_bias) |*b| b.deinit();
    var k_bias: ?HostTensor = if (cfg.has_qkv_bias) try HostTensor.allocZeroed(allocator, .f32, &.{kv_dim}) else null;
    errdefer if (k_bias) |*b| b.deinit();
    var v_bias: ?HostTensor = if (cfg.has_qkv_bias) try HostTensor.allocZeroed(allocator, .f32, &.{kv_dim}) else null;
    errdefer if (v_bias) |*b| b.deinit();
    var q_norm: ?HostTensor = if (cfg.has_qk_norm) try HostTensor.allocZeroed(allocator, .f32, &.{cfg.head_dim}) else null;
    errdefer if (q_norm) |*n| n.deinit();
    var k_norm: ?HostTensor = if (cfg.has_qk_norm) try HostTensor.allocZeroed(allocator, .f32, &.{cfg.head_dim}) else null;
    errdefer if (k_norm) |*n| n.deinit();
    var ffn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
    errdefer ffn_norm.deinit();
    var w_gate = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_ff, cfg.d_model });
    errdefer w_gate.deinit();
    var w_up = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_ff, cfg.d_model });
    errdefer w_up.deinit();
    var w_down = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_model, cfg.d_ff });
    errdefer w_down.deinit();
    return .{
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

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

/// Runs the complete Streaming Analytical WSP Stage A Compiler directly from a Hugging Face
/// safetensors directory (`hf_dir`) using ONLY 1 teacher layer resident at a time!
pub fn runStreamingWspInit(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    hf_dir: []const u8,
    cal_windows_in: []const []const u32,
    opts: WspOptions,
    log_writer: ?*Io.Writer,
) Error!WspInitReport {
    if (cal_windows_in.len == 0 or cal_windows_in[0].len < 16) return error.EmptyCorpus;
    const t_start = nowNs();

    // 1. Parse teacher config & open zero-payload-RAM streaming safetensors index
    const cfg_bytes = blk: {
        var dir = try Io.Dir.cwd().openDir(io, hf_dir, .{});
        defer dir.close(io);
        break :blk try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
    };
    defer allocator.free(cfg_bytes);
    var t_cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

    var stream = try StreamingSafetensors.openDirPath(allocator, io, hf_dir);
    defer stream.deinit();
    t_cfg.resolveOptionalAttentionFromStore(&stream);

    // Heterogeneous Qwen3.5/Qwen3.8 teachers route through `runStreamingWspAdaptersOnly` and
    // then materialize the mapped GDN + Full-Attn layers into `PhotonWeights` (for small models/tests).
    if (t_cfg.is_qwen38_hybrid or t_cfg.hasGdnLayers()) {
        var adapter_rep = try runStreamingWspAdaptersOnly(
            allocator,
            io,
            device,
            train_kernels,
            photon_kernels,
            null,
            hf_dir,
            cal_windows_in,
            opts,
            log_writer,
        );
        errdefer adapter_rep.deinit();

        const prefix = adapter_rep.layer_prefix;
        const fold = adapter_rep.fold_plus_one_norms;
        var w = try PhotonWeights.allocZeroed(allocator, adapter_rep.target_cfg);
        errdefer w.deinit();
        w.is_synthetic_fixture = false;
        try adapter_rep.applyToPhotonWeights(&w);

        var nb: [192]u8 = undefined;
        const emb_name = std.fmt.bufPrint(&nb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;
        try stream.readCheckedHostTensor(emb_name, &w.dec_embed);
        if (stream.findTensor("lm_head.weight") != null) {
            try stream.readCheckedHostTensor("lm_head.weight", &w.lm_head);
        } else {
            const alt_lm = std.fmt.bufPrint(&nb, "{s}lm_head.weight", .{prefix}) catch return error.InvalidDimensions;
            if (stream.findTensor(alt_lm) != null) {
                try stream.readCheckedHostTensor(alt_lm, &w.lm_head);
            } else {
                @memcpy(try w.lm_head.asSliceMut(f32), try w.dec_embed.asSliceConst(f32));
            }
        }

        const readAny = struct {
            fn run(st: *const StreamingSafetensors, pfx: []const u8, li: usize, fold_p1: bool, dst_l: *TransformerLayerWeights) Error!void {
                if (dst_l.layer_kind == .linear_attention) {
                    try st.readGdnLayerInto(pfx, li, fold_p1, dst_l);
                } else {
                    try st.readFullAttnLayerInto(pfx, li, fold_p1, dst_l);
                }
            }
        }.run;

        for (adapter_rep.mapping.enc1Slice(), 0..) |t_li, i| {
            try readAny(&stream, prefix, t_li, fold, &w.levels[0].encoder.layers[i]);
        }
        for (adapter_rep.mapping.dec1Slice(), 0..) |t_li, i| {
            try readAny(&stream, prefix, t_li, fold, &w.levels[0].decoder.layers[i]);
        }
        if (adapter_rep.target_cfg.num_levels >= 2) {
            for (adapter_rep.mapping.enc2Slice(), 0..) |t_li, i| {
                try readAny(&stream, prefix, t_li, fold, &w.levels[1].encoder.layers[i]);
            }
            for (adapter_rep.mapping.dec2Slice(), 0..) |t_li, i| {
                try readAny(&stream, prefix, t_li, fold, &w.levels[1].decoder.layers[i]);
            }
        }

        const bi_out = adapter_rep.bi_scores;
        const ret_out = adapter_rep.layer_retrieval_scores;
        const report = WspInitReport{
            .weights = w,
            .target_cfg = adapter_rep.target_cfg,
            .mapping = adapter_rep.mapping,
            .bi_scores = bi_out,
            .layer_retrieval_scores = ret_out,
            .best_retrieval_layer = adapter_rep.best_retrieval_layer,
            .chunker1_metrics = adapter_rep.chunker1_metrics,
            .chunker2_metrics = adapter_rep.chunker2_metrics,
            .conv2_metrics = adapter_rep.conv2_metrics,
            .conv1_metrics = adapter_rep.conv1_metrics,
            .indexer_metrics = adapter_rep.indexer_metrics,
            .used_bos_sink_conv1 = adapter_rep.used_bos_sink_conv1,
            .peak_gpu_allocated_bytes = adapter_rep.peak_gpu_allocated_bytes,
            .wall_ms = adapter_rep.wall_ms,
        };
        // Free adapter tensors without freeing `bi_scores` / `layer_retrieval_scores` transferred to `report`.
        adapter_rep.enc_embed.deinit();
        if (adapter_rep.start_latent) |*sl| sl.deinit();
        adapter_rep.indexer_w_q.deinit();
        adapter_rep.indexer_w_k.deinit();
        adapter_rep.indexer_w_head.deinit();
        for (adapter_rep.levels) |*lv| lv.deinit();
        allocator.free(adapter_rep.levels);
        return report;
    }

    const n_teacher = t_cfg.n_layers;
    const d = t_cfg.d_model;
    const seq_len = cal_windows_in[0].len;
    const max_win: usize = @max(@as(usize, 1), opts.max_cal_tokens / seq_len);
    const n_win: usize = @min(cal_windows_in.len, max_win);
    const cal_windows = cal_windows_in[0..n_win];

    if (log_writer) |lw| {
        try lw.print(
            "[WSP Stage A] Streaming teacher ({d}L D={d} d_ff={d} {d}:{d} GQA V={d}) over {d} windows x {d} tok ({d} cal tok), 1 layer resident at a time...\n",
            .{ n_teacher, d, t_cfg.d_ff, t_cfg.n_heads, t_cfg.n_kv_heads, t_cfg.vocab_size, n_win, seq_len, n_win * seq_len },
        );
        try lw.flush();
    }

    // 2. Stream embeddings & compute token frequencies from calibration windows
    var embed_tokens = try HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d });
    defer embed_tokens.deinit();
    try stream.readCheckedHostTensor("model.embed_tokens.weight", &embed_tokens);
    const emb_slice = try embed_tokens.asSliceConst(f32);

    const tok_weights = try allocator.alloc(f32, t_cfg.vocab_size);
    defer allocator.free(tok_weights);
    @memset(tok_weights, 0.05); // smooth floor so unseen vocab stays well-conditioned
    for (cal_windows) |win| {
        for (win) |tid| {
            if (tid < t_cfg.vocab_size) tok_weights[tid] += 1.0;
        }
    }

    // 3. Pass 1: Stream teacher layers 0..N-1 ONE AT A TIME on GPU!
    // Capture compact pre-layer hidden states at meta/chunk boundary positions for ALL layers
    // (`n_teacher * n_win * q_stride_pts * d`, ~50–150 MiB total even at 8B!) so we never need
    // a second teacher pass after selecting the BI + Retrieval-Head layer map!
    const c1: usize = 4;
    const c2: usize = 4;
    const r1: usize = 2;
    const r2: usize = 2;
    const stride2 = c1 * c2;
    const q1 = seq_len / c1;
    const q2 = seq_len / stride2;
    const n2 = (seq_len + stride2 - 1) / stride2;

    const bi_scores = try allocator.alloc(f64, n_teacher);
    errdefer allocator.free(bi_scores);
    @memset(bi_scores, 0.0);

    const layer_ret_scores = try allocator.alloc(f64, n_teacher);
    errdefer allocator.free(layer_ret_scores);
    @memset(layer_ret_scores, 0.0);

    const all_head_ret = try allocator.alloc(f64, n_teacher * t_cfg.n_heads);
    defer allocator.free(all_head_ret);
    @memset(all_head_ret, 0.0);

    // Compact per-layer tap buffers (pre-layer hidden state `h_in` at layer `li`):
    // - `tap_meta_end[li]`: `[n_win * q2, d]` (at `(g+1)*stride2 - 1`, used for `chunker[2]` & Indexer pullback)
    // - `tap_meta_pref[li]`: `[n_win * (n2 - 1) * r2, d]` (at `g*stride2 + r - r2`, used for `conv[2]`)
    const meta_end_rows = n_win * q2;
    const meta_pref_rows = if (n2 > 1) n_win * (n2 - 1) * r2 else 0;
    const tap_meta_end = try allocator.alloc([]f32, n_teacher);
    var tap_end_init: usize = 0;
    defer {
        for (tap_meta_end[0..tap_end_init]) |b| allocator.free(b);
        allocator.free(tap_meta_end);
    }
    const tap_meta_pref = try allocator.alloc([]f32, n_teacher);
    var tap_pref_init: usize = 0;
    defer {
        for (tap_meta_pref[0..tap_pref_init]) |b| allocator.free(b);
        allocator.free(tap_meta_pref);
    }
    for (0..n_teacher) |li| {
        tap_meta_end[li] = try allocator.alloc(f32, @max(meta_end_rows * d, 1));
        tap_end_init += 1;
        tap_meta_pref[li] = try allocator.alloc(f32, @max(meta_pref_rows * d, 1));
        tap_pref_init += 1;
    }

    // Current activations `h_cur [n_win, seq_len, d]` (only 32–64 MiB!)
    const h_cur = try allocator.alloc(f32, n_win * seq_len * d);
    defer allocator.free(h_cur);
    for (cal_windows, 0..) |win, wi| {
        try photon.ops.embedLookup(win, emb_slice, t_cfg.vocab_size, d, h_cur[wi * seq_len * d ..][0 .. seq_len * d]);
    }

    var single_layer = try allocSingleTeacherLayer(allocator, t_cfg);
    defer single_layer.deinit();

    var gpu_layer = try StreamingTeacherLayerGpu.init(allocator, device, train_kernels, photon_kernels, t_cfg, opts.precision);
    defer gpu_layer.deinit();

    var layer0_sens: ?[]f32 = null;
    defer if (layer0_sens) |s| allocator.free(s);

    const score_scratch = try allocator.alloc(f32, seq_len);
    defer allocator.free(score_scratch);

    var peak_gpu_bytes: u64 = device.driverCurrentAllocatedBytes();
    const micro_batch: usize = @min(n_win, 8);

    for (0..n_teacher) |li| {
        // Record pre-layer compact taps BEFORE running layer `li`
        for (0..n_win) |wi| {
            const h_w = h_cur[wi * seq_len * d ..][0 .. seq_len * d];
            if (q2 > 0) {
                for (0..q2) |g| {
                    const t_pos = (g + 1) * stride2 - 1;
                    @memcpy(tap_meta_end[li][(wi * q2 + g) * d ..][0..d], h_w[t_pos * d ..][0..d]);
                }
            }
            if (n2 > 1) {
                for (1..n2) |g| {
                    const dst_row = tap_meta_pref[li][(wi * (n2 - 1) + (g - 1)) * r2 * d ..][0 .. r2 * d];
                    for (0..r2) |r| {
                        const base_pos = g * stride2;
                        const t_pos = if (base_pos + r >= r2) base_pos + r - r2 else 0;
                        @memcpy(dst_row[r * d ..][0..d], h_w[t_pos * d ..][0..d]);
                    }
                }
            }
        }

        // Stream ONLY layer `li` from disk into reusable host + GPU buffer
        try stream.readLayerInto(li, &single_layer);
        if (li == 0) {
            layer0_sens = try computeLayer0InputSensitivity(allocator, &single_layer, d);
        }
        try gpu_layer.uploadLayer(&single_layer);

        const cur_gpu = device.driverCurrentAllocatedBytes();
        if (cur_gpu > peak_gpu_bytes) peak_gpu_bytes = cur_gpu;

        var bi_weighted: f64 = 0.0;
        var bi_rows: usize = 0;
        const head_slice = all_head_ret[li * t_cfg.n_heads ..][0..t_cfg.n_heads];

        var w_off: usize = 0;
        while (w_off < n_win) {
            const w_end: usize = @min(w_off + micro_batch, n_win);
            const mb = w_end - w_off;
            const h_mb = h_cur[w_off * seq_len * d .. w_end * seq_len * d];
            const out_mb = try gpu_layer.forwardLayerBatch(li, h_mb, mb, seq_len);

            const bi_mb = computeBlockInfluence(h_mb, out_mb.h_out, mb * seq_len, d);
            bi_weighted += bi_mb * @as(f64, @floatFromInt(mb * seq_len));
            bi_rows += mb * seq_len;

            accumulateRetrievalHeadScores(
                out_mb.q_rot,
                out_mb.k_rot,
                mb,
                seq_len,
                t_cfg.n_heads,
                t_cfg.n_kv_heads,
                t_cfg.head_dim,
                opts.swa_window,
                head_slice,
                score_scratch,
            );

            @memcpy(h_mb, out_mb.h_out);
            w_off = w_end;
        }

        bi_scores[li] = if (bi_rows > 0) bi_weighted / @as(f64, @floatFromInt(bi_rows)) else 0.0;
        // Mean top-4 head retrieval score for layer `li`, with 1.25x preference for NoPE layers!
        var ret_sum: f64 = 0.0;
        for (head_slice) |hs| ret_sum += hs;
        const mean_ret = ret_sum / @as(f64, @floatFromInt(@max(t_cfg.n_heads, 1)));
        const nope_bonus: f64 = if (!t_cfg.layerUsesRope(li)) 1.25 else 1.0;
        layer_ret_scores[li] = mean_ret * nope_bonus;
    }

    // Free the single-layer GPU runner before allocating student weights
    gpu_layer.deinit();
    // Re-init empty so defer deinit() is a safe no-op
    gpu_layer = .{
        .device = device,
        .train_kernels = train_kernels,
        .photon_kernels = photon_kernels,
        .cfg = t_cfg,
        .precision = opts.precision,
        .w_arena = SharedArena.init(allocator),
        .w_bf16_arena = SharedArena.init(allocator),
        .act_arena = SharedArena.init(allocator),
    };

    var best_ret_layer: usize = n_teacher / 2;
    var best_ret_val: f64 = -1.0;
    for (0..n_teacher) |li| {
        if (layer_ret_scores[li] > best_ret_val) {
            best_ret_val = layer_ret_scores[li];
            best_ret_layer = li;
        }
    }

    // 4. Resolve exact target config & BI/Retrieval-guided LayerMapping
    var spec = try conv_init.resolveTargetSpecEx(t_cfg, opts.preset, opts.layer_map_mode, opts.overrides);
    if (opts.layer_map_mode == .asymmetric) {
        spec.mapping = try conv_init.computeAsymmetricLayerMapping(
            n_teacher,
            spec.target_cfg.encLayersAt(0),
            spec.target_cfg.encLayersAt(1),
            spec.target_cfg.decLayersAt(1),
            spec.target_cfg.decLayersAt(0),
            bi_scores,
            layer_ret_scores,
        );
        conv_init.applyTeacherNopeMasksToConfig(t_cfg, &spec.mapping, &spec.target_cfg);
    }
    spec.target_cfg.local_swa_window = opts.swa_window;
    spec.target_cfg.sparse_recall_top_k = opts.sparse_recall_k;
    spec.target_cfg.lightning_indexer_dim = opts.indexer_dim;
    spec.target_cfg.lightning_indexer_heads = opts.indexer_heads;
    try spec.target_cfg.validate();

    const target_cfg = spec.target_cfg;
    const mapping = spec.mapping;

    if (log_writer) |lw| {
        const enc2_l: usize = if (target_cfg.num_levels >= 2) target_cfg.encLayersAt(1) else 0;
        const dec2_l: usize = if (target_cfg.num_levels >= 2) target_cfg.decLayersAt(1) else 0;
        try lw.print(
            "[WSP Stage A] Layer map ({s}): enc[1]={d}L enc[2]={d}L dec[2]={d}L dec[1]={d}L | best_ret_layer={d} (rope={}) | enc_nope=[0x{x},0x{x}] dec_nope=[0x{x},0x{x}] stride_rope={}\n",
            .{
                opts.layer_map_mode.name(),
                target_cfg.encLayersAt(0),
                enc2_l,
                dec2_l,
                target_cfg.decLayersAt(0),
                best_ret_layer,
                t_cfg.layerUsesRope(best_ret_layer),
                target_cfg.enc_nope_mask[0],
                target_cfg.enc_nope_mask[1],
                target_cfg.dec_nope_mask[0],
                target_cfg.dec_nope_mask[1],
                target_cfg.use_stride_rope,
            },
        );
        try lw.flush();
    }

    // 5. Allocate PHOTON weights & stream ONLY mapped teacher layers directly from disk!
    var w = try PhotonWeights.allocZeroed(allocator, target_cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = false;

    @memcpy(try w.dec_embed.asSliceMut(f32), emb_slice);
    if (stream.findTensor("lm_head.weight") != null) {
        try stream.readCheckedHostTensor("lm_head.weight", &w.lm_head);
    } else {
        @memcpy(try w.lm_head.asSliceMut(f32), emb_slice);
    }
    try stream.readCheckedHostTensor("model.norm.weight", &w.levels[0].decoder.final_norm);
    @memset(try w.levels[0].encoder.final_norm.asSliceMut(f32), 1.0);
    if (target_cfg.num_levels >= 2) {
        @memset(try w.levels[1].encoder.final_norm.asSliceMut(f32), 1.0);
        @memset(try w.levels[1].decoder.final_norm.asSliceMut(f32), 1.0);
    }

    for (mapping.enc1Slice(), 0..) |t_li, i| {
        try stream.readLayerInto(t_li, &w.levels[0].encoder.layers[i]);
    }
    for (mapping.dec1Slice(), 0..) |t_li, i| {
        try stream.readLayerInto(t_li, &w.levels[0].decoder.layers[i]);
    }
    if (target_cfg.num_levels >= 2) {
        for (mapping.enc2Slice(), 0..) |t_li, i| {
            try stream.readLayerInto(t_li, &w.levels[1].encoder.layers[i]);
        }
        for (mapping.dec2Slice(), 0..) |t_li, i| {
            try stream.readLayerInto(t_li, &w.levels[1].decoder.layers[i]);
        }
    }

    // 6. Weighted SVD `enc_embed` (Frequency + Layer-0 Sensitivity)
    var rng = DeterministicRng.init(opts.seed);
    try initEncEmbedWeightedSvd(
        allocator,
        emb_slice,
        target_cfg.vocab_size,
        d,
        target_cfg.d_0_enc,
        tok_weights,
        layer0_sens,
        try w.enc_embed.asSliceMut(f32),
        14,
        &rng,
        opts.num_threads,
    );

    // Initialize chunkers with clean prior before Dual Ridge refinement
    for (0..target_cfg.num_levels) |lvl| {
        const c_l = target_cfg.chunk_sizes[lvl];
        const d_in = target_cfg.chunkerInputDim(lvl);
        const flat_in = c_l * d_in;
        switch (w.levels[lvl].chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                const pw = try cw.proj_weight.asSliceMut(f32);
                @memset(pw, 0.0);
                if (d_in == d) {
                    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                    for (0..d) |oi| {
                        for (0..c_l) |s| pw[oi * flat_in + s * d + oi] = inv_c;
                    }
                } else if (flat_in == d) {
                    for (0..d) |oi| pw[oi * flat_in + oi] = 1.0;
                }
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
            .linear => |*cw| {
                const pw = try cw.proj_weight.asSliceMut(f32);
                @memset(pw, 0.0);
                if (d_in == d) {
                    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                    for (0..d) |oi| {
                        for (0..c_l) |s| pw[oi * flat_in + s * d + oi] = inv_c;
                    }
                } else if (flat_in == d) {
                    for (0..d) |oi| pw[oi * flat_in + oi] = 1.0;
                }
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
            .pos_linear => |*cw| {
                @memset(try cw.pos_emb.asSliceMut(f32), 0.0);
                const pw = try cw.proj_weight.asSliceMut(f32);
                @memset(pw, 0.0);
                if (d_in == d) {
                    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(c_l));
                    for (0..d) |oi| {
                        for (0..c_l) |s| pw[oi * flat_in + s * d + oi] = inv_c;
                    }
                } else if (flat_in == d) {
                    for (0..d) |oi| pw[oi * flat_in + oi] = 1.0;
                }
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
        }
    }

    // Default near-identity conv init before Dual Ridge / BOS-sink
    for (0..target_cfg.num_levels) |lvl| {
        const r_l = target_cfg.prefix_lens[lvl];
        const cw = try w.levels[lvl].converter.weight.asSliceMut(f32);
        const cb = try w.levels[lvl].converter.bias.asSliceMut(f32);
        @memset(cw, 0.0);
        @memset(cb, 0.0);
        for (0..r_l) |r| {
            for (0..d) |i| cw[r * d * d + i * d + i] = 1.0;
        }
    }

    // 7. Analytical Stage A Adapter Solves using Prior-Centered Woodbury Dual Ridge!
    var chunker1_metrics: ?RidgeSolveMetrics = null;
    if (target_cfg.chunkerTypeAt(0) != .concat and q1 > 0) {
        // Fit `chunker[1]` (`[d, c1 * d_0_enc]`) to predict mean/last raw embedding of each chunk!
        const flat1 = c1 * target_cfg.d_0_enc;
        const n_c1 = n_win * q1;
        const x_c1 = try allocator.alloc(f32, n_c1 * flat1);
        defer allocator.free(x_c1);
        const y_c1 = try allocator.alloc(f32, n_c1 * d);
        defer allocator.free(y_c1);
        const enc_emb = try w.enc_embed.asSliceConst(f32);

        for (cal_windows, 0..) |win, wi| {
            for (0..q1) |g| {
                const dst_x = x_c1[(wi * q1 + g) * flat1 ..][0..flat1];
                for (0..c1) |s| {
                    const tok: usize = @intCast(win[g * c1 + s]);
                    @memcpy(dst_x[s * target_cfg.d_0_enc ..][0..target_cfg.d_0_enc], enc_emb[tok * target_cfg.d_0_enc ..][0..target_cfg.d_0_enc]);
                }
                if (target_cfg.chunkerTypeAt(0) == .rmsnorm_linear) {
                    const nw = try w.levels[0].chunker.rmsnorm_linear.norm_weight.asSliceConst(f32);
                    photon.ops.rmsNormRows(dst_x, nw, target_cfg.norm_eps, 1, flat1, dst_x);
                }
                const last_tok: usize = @intCast(win[(g + 1) * c1 - 1]);
                @memcpy(y_c1[(wi * q1 + g) * d ..][0..d], emb_slice[last_tok * d ..][0..d]);
            }
        }
        const pw1: []f32 = switch (w.levels[0].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .concat => unreachable,
        };
        const pb1: []f32 = switch (w.levels[0].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .concat => unreachable,
        };
        chunker1_metrics = try solvePriorCenteredDualRidge(allocator, x_c1, y_c1, null, n_c1, flat1, d, opts.lambda_rel, pw1, pb1);
    }

    // Run lightweight student MetalDistillEngine with all-frozen mask so frozen 2D backbone
    // weights allocate ZERO FP32 GPU copies, ZERO grads, and ZERO AdamW states!
    const frozen_mask = calibrate.TrainableMask{};
    var engine = try metal_distill.MetalDistillEngine.initWithPrecisionAndMask(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        null,
        target_cfg,
        opts.precision,
        if (opts.precision == .bf16_nax) &frozen_mask else null,
    );
    defer engine.deinit();
    try engine.uploadWeights(&w);
    {
        const cur_gpu = device.driverCurrentAllocatedBytes();
        if (cur_gpu > peak_gpu_bytes) peak_gpu_bytes = cur_gpu;
    }

    var chunker2_metrics: ?RidgeSolveMetrics = null;
    var conv2_metrics: ?RidgeSolveMetrics = null;
    var conv1_metrics: ?RidgeSolveMetrics = null;
    var indexer_metrics: ?IndexerPullbackMetrics = null;

    if (target_cfg.num_levels >= 2 and q2 > 0 and target_cfg.chunkerTypeAt(1) != .concat) {
        const flat2 = c2 * d;
        const x_c2 = try allocator.alloc(f32, meta_end_rows * flat2);
        defer allocator.free(x_c2);
        var w_off: usize = 0;
        while (w_off < n_win) {
            const w_end: usize = @min(w_off + micro_batch, n_win);
            try engine.collectBatchAdapterInputs(cal_windows[w_off..w_end], .enc1_chunk2_in, x_c2[w_off * q2 * flat2 .. w_end * q2 * flat2], null, null);
            w_off = w_end;
        }
        // Build mean-pool prior `W_0` for `chunker[2]`
        const w0_c2 = try allocator.alloc(f32, d * flat2);
        defer allocator.free(w0_c2);
        @memset(w0_c2, 0.0);
        const inv_c2: f32 = 1.0 / @as(f32, @floatFromInt(c2));
        for (0..d) |oi| {
            for (0..c2) |s| w0_c2[oi * flat2 + s * d + oi] = inv_c2;
        }
        const pw2: []f32 = switch (w.levels[1].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .concat => unreachable,
        };
        const pb2: []f32 = switch (w.levels[1].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .concat => unreachable,
        };
        const y_c2 = tap_meta_end[mapping.enc2_layers[0]][0 .. meta_end_rows * d];
        chunker2_metrics = try solvePriorCenteredDualRidge(allocator, x_c2, y_c2, w0_c2, meta_end_rows, flat2, d, opts.lambda_rel, pw2, pb2);
        try engine.uploadWeights(&w);
    }

    if (target_cfg.num_levels >= 2 and n2 > 1) {
        const rows_c2 = n_win * (n2 - 1);
        const x_conv2 = try allocator.alloc(f32, rows_c2 * d);
        defer allocator.free(x_conv2);
        const sl_sum = try allocator.alloc(f64, d);
        defer allocator.free(sl_sum);
        @memset(sl_sum, 0.0);
        var sl_cnt: usize = 0;

        var w_off: usize = 0;
        while (w_off < n_win) {
            const w_end: usize = @min(w_off + micro_batch, n_win);
            try engine.collectBatchAdapterInputs(cal_windows[w_off..w_end], .enc_top_out, x_conv2[w_off * (n2 - 1) * d .. w_end * (n2 - 1) * d], sl_sum, &sl_cnt);
            w_off = w_end;
        }
        if (w.start_latent) |*sl| {
            if (sl_cnt > 0) {
                const sl_s = try sl.asSliceMut(f32);
                const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(sl_cnt));
                for (0..d) |j| sl_s[j] = @floatCast(sl_sum[j] * inv_c);
            }
        }
        const y_conv2 = tap_meta_pref[mapping.dec2_layers[0]][0 .. rows_c2 * r2 * d];
        conv2_metrics = try solvePriorCenteredDualRidge(
            allocator,
            x_conv2,
            y_conv2,
            null,
            rows_c2,
            d,
            r2 * d,
            opts.lambda_rel,
            try w.levels[1].converter.weight.asSliceMut(f32),
            try w.levels[1].converter.bias.asSliceMut(f32),
        );

        // WSP-3 Retrieval-Head Pullback for Lightning Indexer using `x_conv2` vs `tap_meta_end[best_ret_layer]`
        if (q2 > 0) {
            // Align `x_conv2` (first `n2 - 1` meta-tokens per window) with `tap_meta_end[best_ret_layer]`
            const n_idx_rows = @min(rows_c2, meta_end_rows);
            const h_ret = try allocator.alloc(f32, n_idx_rows * d);
            defer allocator.free(h_ret);
            const x_ret = try allocator.alloc(f32, n_idx_rows * d);
            defer allocator.free(x_ret);
            const per_w = @min(n2 - 1, q2);
            var out_r: usize = 0;
            for (0..n_win) |wi| {
                for (0..per_w) |g| {
                    if (out_r >= n_idx_rows) break;
                    @memcpy(x_ret[out_r * d ..][0..d], x_conv2[(wi * (n2 - 1) + g) * d ..][0..d]);
                    @memcpy(h_ret[out_r * d ..][0..d], tap_meta_end[best_ret_layer][(wi * q2 + g) * d ..][0..d]);
                    out_r += 1;
                }
            }
            if (out_r >= 4) {
                try stream.readLayerInto(best_ret_layer, &single_layer);
                indexer_metrics = try initLightningIndexerPullback(
                    allocator,
                    try single_layer.w_q.asSliceConst(f32),
                    try single_layer.w_k.asSliceConst(f32),
                    t_cfg.n_heads,
                    t_cfg.n_kv_heads,
                    t_cfg.head_dim,
                    t_cfg.layerUsesRope(best_ret_layer),
                    all_head_ret[best_ret_layer * t_cfg.n_heads ..][0..t_cfg.n_heads],
                    x_ret[0 .. out_r * d],
                    h_ret[0 .. out_r * d],
                    out_r,
                    d,
                    target_cfg.lightning_indexer_dim,
                    target_cfg.lightning_indexer_heads,
                    opts.lambda_rel,
                    try w.indexer_w_q.asSliceMut(f32),
                    try w.indexer_w_k.asSliceMut(f32),
                    try w.indexer_w_head.asSliceMut(f32),
                );
            }
        }
        try engine.uploadWeights(&w);
    }

    // 8. `conv[1]`: Exact Zero-Shock BOS-Sink when `bos_sink_conv1` and `dec1[0] == 0`!
    const use_bos_sink = opts.bos_sink_conv1 and (mapping.dec1_layers[0] == 0);
    if (use_bos_sink) {
        try conv_init.initConv1BosSink(&w, opts.bos_token_id);
    } else {
        const n1 = (seq_len + c1 - 1) / c1;
        if (n1 > 1) {
            const rows_c1 = n_win * (n1 - 1);
            const x_conv1 = try allocator.alloc(f32, rows_c1 * d);
            defer allocator.free(x_conv1);
            const y_conv1 = try allocator.alloc(f32, rows_c1 * r1 * d);
            defer allocator.free(y_conv1);
            var w_off: usize = 0;
            while (w_off < n_win) {
                const w_end: usize = @min(w_off + micro_batch, n_win);
                try engine.collectBatchAdapterInputs(cal_windows[w_off..w_end], .conv1_in, x_conv1[w_off * (n1 - 1) * d .. w_end * (n1 - 1) * d], null, null);
                w_off = w_end;
            }
            for (cal_windows, 0..) |win, wi| {
                for (1..n1) |g| {
                    const dst_row = y_conv1[(wi * (n1 - 1) + (g - 1)) * r1 * d ..][0 .. r1 * d];
                    for (0..r1) |r| {
                        const base_pos = g * c1;
                        const t_pos = if (base_pos + r >= r1) base_pos + r - r1 else 0;
                        const tok: usize = @intCast(win[t_pos]);
                        @memcpy(dst_row[r * d ..][0..d], emb_slice[tok * d ..][0..d]);
                    }
                }
            }
            conv1_metrics = try solvePriorCenteredDualRidge(
                allocator,
                x_conv1,
                y_conv1,
                null,
                rows_c1,
                d,
                r1 * d,
                opts.lambda_rel,
                try w.levels[0].converter.weight.asSliceMut(f32),
                try w.levels[0].converter.bias.asSliceMut(f32),
            );
        }
    }

    const wall_ms: f64 = @as(f64, @floatFromInt(nowNs() - t_start)) / 1_000_000.0;
    if (log_writer) |lw| {
        try lw.print(
            "[WSP Stage A] Complete in {d:.1} ms | peak_gpu={d:.2} GiB | conv1_bos_sink={} | chunker2_mse={e:.3}->{e:.3} | conv2_mse={e:.3}->{e:.3}\n",
            .{
                wall_ms,
                @as(f64, @floatFromInt(peak_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0),
                use_bos_sink,
                if (chunker2_metrics) |m| m.mse_before_centered else 0.0,
                if (chunker2_metrics) |m| m.mse_after else 0.0,
                if (conv2_metrics) |m| m.mse_before_centered else 0.0,
                if (conv2_metrics) |m| m.mse_after else 0.0,
            },
        );
        if (indexer_metrics) |im| {
            try lw.print(
                "[WSP Stage A] Indexer pullback (layer {d}): Q_mse={e:.3}->{e:.3} K_mse={e:.3}->{e:.3} heads={any}\n",
                .{ best_ret_layer, im.q_mse_before, im.q_mse_after, im.k_mse_before, im.k_mse_after, im.selected_heads[0..im.num_selected_heads] },
            );
        }
        try lw.flush();
    }

    return .{
        .weights = w,
        .target_cfg = target_cfg,
        .mapping = mapping,
        .bi_scores = bi_scores,
        .layer_retrieval_scores = layer_ret_scores,
        .best_retrieval_layer = best_ret_layer,
        .chunker1_metrics = chunker1_metrics,
        .chunker2_metrics = chunker2_metrics,
        .conv2_metrics = conv2_metrics,
        .conv1_metrics = conv1_metrics,
        .indexer_metrics = indexer_metrics,
        .used_bos_sink_conv1 = use_bos_sink,
        .peak_gpu_allocated_bytes = peak_gpu_bytes,
        .wall_ms = wall_ms,
    };
}
