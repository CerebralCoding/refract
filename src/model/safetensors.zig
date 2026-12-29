const std = @import("std");
const builtin = @import("builtin");
const core = @import("../core/mod.zig");
const checkpoint = @import("checkpoint.zig");

/// Maximum permitted JSON header length (100 MiB), matching Hugging Face safetensors bounds.
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

pub const SafetensorsError = error{
    TruncatedHeader,
    HeaderLengthOverflow,
    HeaderTooLarge,
    TruncatedFile,
    InvalidJson,
    InvalidHeader,
    UnsupportedDType,
    InvalidShape,
    InvalidDataOffsets,
    ShapeOverflow,
    ByteSizeMismatch,
    DataOutOfBounds,
    OverlappingTensors,
    DuplicateTensor,
    TensorNotFound,
    OutputLengthMismatch,
    UnsupportedConversion,
    InvalidIndexJson,
    MissingShard,
    InvalidShardPath,
    ShardTensorMismatch,
};

pub const DType = enum {
    f32,
    bf16,
    f16,
    f8_e4m3,
    f8_e5m2,
    i8,
    u8,
    u16,
    i32,
    u32,
    i64,
    u64,

    pub fn fromSafetensorsName(text: []const u8) SafetensorsError!DType {
        if (std.mem.eql(u8, text, "F32")) return .f32;
        if (std.mem.eql(u8, text, "BF16")) return .bf16;
        if (std.mem.eql(u8, text, "F16")) return .f16;
        if (std.mem.eql(u8, text, "F8_E4M3")) return .f8_e4m3;
        if (std.mem.eql(u8, text, "F8_E5M2")) return .f8_e5m2;
        if (std.mem.eql(u8, text, "I8")) return .i8;
        if (std.mem.eql(u8, text, "U8")) return .u8;
        if (std.mem.eql(u8, text, "U16")) return .u16;
        if (std.mem.eql(u8, text, "I32")) return .i32;
        if (std.mem.eql(u8, text, "U32")) return .u32;
        if (std.mem.eql(u8, text, "I64")) return .i64;
        if (std.mem.eql(u8, text, "U64")) return .u64;
        return error.UnsupportedDType;
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f32 => "F32",
            .bf16 => "BF16",
            .f16 => "F16",
            .f8_e4m3 => "F8_E4M3",
            .f8_e5m2 => "F8_E5M2",
            .i8 => "I8",
            .u8 => "U8",
            .u16 => "U16",
            .i32 => "I32",
            .u32 => "U32",
            .i64 => "I64",
            .u64 => "U64",
        };
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8, .f8_e4m3, .f8_e5m2 => 1,
            .f16, .bf16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .i64, .u64 => 8,
        };
    }
};

pub const TensorInfo = struct {
    name: []u8,
    dtype: DType,
    shape: []usize,
    num_elements: usize,
    data_start: usize,
    data_end: usize,

    pub fn byteLen(self: TensorInfo) usize {
        return self.data_end - self.data_start;
    }

    pub fn numel(self: TensorInfo) usize {
        return self.num_elements;
    }
};

const ByteSpan = struct {
    start: usize,
    end: usize,
};

fn spanLessThan(_: void, a: ByteSpan, b: ByteSpan) bool {
    if (a.start != b.start) return a.start < b.start;
    return a.end < b.end;
}

fn jsonIntToUsize(val: std.json.Value) ?usize {
    return switch (val) {
        .integer => |n| if (n < 0) null else std.math.cast(usize, n),
        else => null,
    };
}

/// Strict pure-Zig reader for Hugging Face `.safetensors` files.
/// Validates header bounds, JSON structure, tensor dtypes/shapes, non-overlapping payload offsets,
/// and exact byte-length equivalence on open.
pub const SafetensorsFile = struct {
    pub const Storage = union(enum) {
        borrowed: []const u8,
        owned: []u8,
        mmap: []align(std.heap.page_size_min) u8,
    };

    pub const OpenError = SafetensorsError || std.mem.Allocator.Error;

    allocator: std.mem.Allocator,
    storage: Storage,
    payload_offset: usize,
    entries: []TensorInfo,
    index_by_name: std.StringHashMap(usize),

    fn initFromStorage(allocator: std.mem.Allocator, storage: Storage) OpenError!SafetensorsFile {
        const bytes: []const u8 = switch (storage) {
            .borrowed => |b| b,
            .owned => |o| o,
            .mmap => |m| m,
        };

        if (bytes.len < 8) return error.TruncatedHeader;

        const header_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
        if (header_len_u64 == 0) return error.InvalidHeader;

        const payload_offset_u64 = std.math.add(u64, 8, header_len_u64) catch return error.HeaderLengthOverflow;
        const payload_offset = std.math.cast(usize, payload_offset_u64) orelse return error.HeaderLengthOverflow;
        if (header_len_u64 > MAX_HEADER_BYTES) return error.HeaderTooLarge;
        if (payload_offset > bytes.len) return error.TruncatedFile;

        const header_bytes = bytes[8..payload_offset];
        const payload_len = bytes.len - payload_offset;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_bytes, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DuplicateField => return error.DuplicateTensor,
            else => return error.InvalidJson,
        };
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidHeader,
        };

        var tensor_list: std.ArrayList(TensorInfo) = .empty;
        errdefer {
            for (tensor_list.items) |entry| {
                allocator.free(entry.name);
                allocator.free(entry.shape);
            }
            tensor_list.deinit(allocator);
        }

        var spans: std.ArrayList(ByteSpan) = .empty;
        defer spans.deinit(allocator);

        var it = root.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            const val = kv.value_ptr.*;

            if (std.mem.eql(u8, key, "__metadata__")) {
                switch (val) {
                    .object, .null => continue,
                    else => return error.InvalidHeader,
                }
            }

            if (key.len == 0) return error.InvalidHeader;

            const obj = switch (val) {
                .object => |o| o,
                else => return error.InvalidHeader,
            };

            const dtype_val = obj.get("dtype") orelse return error.InvalidHeader;
            const dtype_str = switch (dtype_val) {
                .string => |s| s,
                else => return error.InvalidHeader,
            };
            const dtype = try DType.fromSafetensorsName(dtype_str);

            const shape_val = obj.get("shape") orelse return error.InvalidHeader;
            const shape_arr = switch (shape_val) {
                .array => |a| a,
                else => return error.InvalidShape,
            };

            const shape = try allocator.alloc(usize, shape_arr.items.len);
            errdefer allocator.free(shape);

            var numel: usize = 1;
            for (shape_arr.items, 0..) |dim_val, i| {
                const dim = jsonIntToUsize(dim_val) orelse return error.InvalidShape;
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

            if (start > end) return error.InvalidDataOffsets;
            if (end > payload_len) return error.DataOutOfBounds;
            if (end - start != expected_bytes) return error.ByteSizeMismatch;

            const owned_name = try allocator.dupe(u8, key);
            errdefer allocator.free(owned_name);

            try tensor_list.append(allocator, .{
                .name = owned_name,
                .dtype = dtype,
                .shape = shape,
                .num_elements = numel,
                .data_start = start,
                .data_end = end,
            });
            try spans.append(allocator, .{ .start = start, .end = end });
        }

        // Enforce strict non-overlapping / monotonic spans across all tensors.
        std.mem.sort(ByteSpan, spans.items, {}, spanLessThan);
        for (1..spans.items.len) |i| {
            if (spans.items[i - 1].end > spans.items[i].start) {
                return error.OverlappingTensors;
            }
        }

        const owned_entries = try tensor_list.toOwnedSlice(allocator);
        errdefer {
            for (owned_entries) |entry| {
                allocator.free(entry.name);
                allocator.free(entry.shape);
            }
            allocator.free(owned_entries);
        }

        var index_by_name = std.StringHashMap(usize).init(allocator);
        errdefer index_by_name.deinit();
        try index_by_name.ensureTotalCapacity(@intCast(owned_entries.len));

        for (owned_entries, 0..) |entry, i| {
            const gop = try index_by_name.getOrPut(entry.name);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = i;
        }

        return .{
            .allocator = allocator,
            .storage = storage,
            .payload_offset = payload_offset,
            .entries = owned_entries,
            .index_by_name = index_by_name,
        };
    }

    /// Zero-copy reader over a caller-owned byte buffer (`bytes` must outlive `SafetensorsFile`).
    pub fn openBorrowed(allocator: std.mem.Allocator, bytes: []const u8) OpenError!SafetensorsFile {
        return initFromStorage(allocator, .{ .borrowed = bytes });
    }

    /// Takes ownership of `bytes` on success; caller retains ownership on error.
    pub fn openOwned(allocator: std.mem.Allocator, bytes: []u8) OpenError!SafetensorsFile {
        return initFromStorage(allocator, .{ .owned = bytes });
    }

    /// Copies `bytes` into an owned buffer and strictly validates it.
    pub fn openCopy(allocator: std.mem.Allocator, bytes: []const u8) OpenError!SafetensorsFile {
        const copy = try allocator.dupe(u8, bytes);
        errdefer allocator.free(copy);
        return initFromStorage(allocator, .{ .owned = copy });
    }

    /// Maps a `.safetensors` file via zero-copy `mmap` (`MAP_PRIVATE`, `MADV_SEQUENTIAL`)
    /// and strictly validates its header and tensor directory without eagerly reading payload pages.
    pub fn openFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) (OpenError || checkpoint.ReadFileChunkedError)!SafetensorsFile {
        var file = try dir.openFile(io, sub_path, .{});
        const total_u64 = file.length(io) catch |err| {
            file.close(io);
            return err;
        };
        if (total_u64 == 0) {
            file.close(io);
            return error.TruncatedHeader;
        }
        const total: usize = std.math.cast(usize, total_u64) orelse {
            file.close(io);
            return error.OutOfMemory;
        };

        if (std.posix.mmap(
            null,
            total,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        )) |mapped| {
            file.close(io);
            _ = std.c.madvise(@constCast(mapped.ptr), mapped.len, std.c.MADV.SEQUENTIAL);
            _ = std.c.madvise(@constCast(mapped.ptr), @min(mapped.len, 4 * 1024 * 1024), std.c.MADV.WILLNEED);
            errdefer std.posix.munmap(mapped);
            return initFromStorage(allocator, .{ .mmap = mapped });
        } else |_| {
            file.close(io);
            const bytes = try checkpoint.readFileAllocChunked(allocator, dir, io, sub_path, .@"1");
            errdefer allocator.free(bytes);
            return initFromStorage(allocator, .{ .owned = bytes });
        }
    }

    pub fn deinit(self: *SafetensorsFile) void {
        self.index_by_name.deinit();
        for (self.entries) |entry| {
            self.allocator.free(entry.name);
            self.allocator.free(entry.shape);
        }
        self.allocator.free(self.entries);
        switch (self.storage) {
            .borrowed => {},
            .owned => |o| self.allocator.free(o),
            .mmap => |m| std.posix.munmap(m),
        }
        self.entries = &.{};
        self.storage = .{ .borrowed = &.{} };
    }

    pub fn rawBytes(self: *const SafetensorsFile) []const u8 {
        return switch (self.storage) {
            .borrowed => |b| b,
            .owned => |o| o,
            .mmap => |m| m,
        };
    }

    pub fn mmapSlice(self: *const SafetensorsFile) ?[]align(std.heap.page_size_min) u8 {
        return switch (self.storage) {
            .mmap => |m| m,
            else => null,
        };
    }

    pub fn tensorFileOffset(self: *const SafetensorsFile, name: []const u8) SafetensorsError!usize {
        const info = self.findTensor(name) orelse return error.TensorNotFound;
        return self.payload_offset + info.data_start;
    }

    pub fn payloadBytes(self: *const SafetensorsFile) []const u8 {
        return self.rawBytes()[self.payload_offset..];
    }

    pub fn tensorCount(self: *const SafetensorsFile) usize {
        return self.entries.len;
    }

    pub fn tensors(self: *const SafetensorsFile) []const TensorInfo {
        return self.entries;
    }

    pub fn findTensor(self: *const SafetensorsFile, name: []const u8) ?*const TensorInfo {
        const idx = self.index_by_name.get(name) orelse return null;
        return &self.entries[idx];
    }

    /// Returns a zero-copy byte slice directly into the file's payload section.
    pub fn tensorBytes(self: *const SafetensorsFile, name: []const u8) SafetensorsError![]const u8 {
        const info = self.findTensor(name) orelse return error.TensorNotFound;
        const payload = self.payloadBytes();
        return payload[info.data_start..info.data_end];
    }

    /// Decodes a floating-point tensor (`F32`, `BF16`, or `F16`) into caller-provided `out_f32`
    /// using SIMD-vectorized decode and direct `memcpy` for little-endian `F32`.
    pub fn copyTensorAsF32(self: *const SafetensorsFile, name: []const u8, out_f32: []f32) SafetensorsError!void {
        const info = self.findTensor(name) orelse return error.TensorNotFound;
        if (out_f32.len != info.num_elements) return error.OutputLengthMismatch;

        const raw = self.payloadBytes()[info.data_start..info.data_end];
        const n = info.num_elements;
        const is_le = comptime (builtin.cpu.arch.endian() == .little);
        switch (info.dtype) {
            .f32 => {
                if (is_le) {
                    @memcpy(std.mem.sliceAsBytes(out_f32), raw);
                } else {
                    for (0..n) |i| {
                        const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                        out_f32[i] = @bitCast(bits);
                    }
                }
            },
            .bf16 => {
                var i: usize = 0;
                if (is_le) {
                    const V = 8;
                    const vec_end = n - (n % V);
                    while (i < vec_end) : (i += V) {
                        const raw_arr = std.mem.bytesToValue([V]u16, raw[i * 2 ..][0 .. V * 2]);
                        const v16: @Vector(V, u16) = raw_arr;
                        const v32: @Vector(V, u32) = @as(@Vector(V, u32), v16) << @as(@Vector(V, u5), @splat(16));
                        out_f32[i..][0..V].* = @bitCast(v32);
                    }
                }
                while (i < n) : (i += 1) {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    out_f32[i] = (core.Bf16{ .bits = bits }).toF32();
                }
            },
            .f16 => {
                var i: usize = 0;
                if (is_le) {
                    const V = 8;
                    const vec_end = n - (n % V);
                    while (i < vec_end) : (i += V) {
                        const raw_arr = std.mem.bytesToValue([V]f16, raw[i * 2 ..][0 .. V * 2]);
                        const vh: @Vector(V, f16) = raw_arr;
                        const vf: @Vector(V, f32) = @floatCast(vh);
                        out_f32[i..][0..V].* = vf;
                    }
                }
                while (i < n) : (i += 1) {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const h: f16 = @bitCast(bits);
                    out_f32[i] = @floatCast(h);
                }
            },
            .f8_e4m3 => {
                for (0..n) |i| {
                    out_f32[i] = core.decodeFp8E4M3(raw[i]);
                }
            },
            .f8_e5m2, .i8, .u8, .u16, .i32, .u32, .i64, .u64 => return error.UnsupportedConversion,
        }
    }
};

fn isSafeShardFilename(path: []const u8) bool {
    if (path.len == 0) return false;
    if (path[0] == '/' or path[0] == '\\') return false;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return false;
        }
    }
    return true;
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Unified pure-Zig reader for single-file (`model.safetensors`) OR multi-shard
/// Hugging Face safetensors directories (`model.safetensors.index.json` +
/// `model-00001-of-0000N.safetensors`), preserving chunked `>2 GiB` macOS file I/O.
pub const ShardedSafetensors = struct {
    pub const OpenDirError = SafetensorsFile.OpenError ||
        checkpoint.ReadFileChunkedError ||
        std.Io.Dir.ReadFileAllocError;

    allocator: std.mem.Allocator,
    shards: []SafetensorsFile,
    tensor_to_shard: std.StringHashMap(usize),

    /// Wraps a single already-opened `SafetensorsFile`, taking ownership on success.
    pub fn fromSingleOwned(allocator: std.mem.Allocator, sf: SafetensorsFile) SafetensorsFile.OpenError!ShardedSafetensors {
        const shards = try allocator.alloc(SafetensorsFile, 1);
        errdefer allocator.free(shards);
        shards[0] = sf;

        var tensor_to_shard = std.StringHashMap(usize).init(allocator);
        errdefer tensor_to_shard.deinit();
        try tensor_to_shard.ensureTotalCapacity(@intCast(shards[0].entries.len));

        for (shards[0].entries) |entry| {
            const gop = try tensor_to_shard.getOrPut(entry.name);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = 0;
        }

        return .{
            .allocator = allocator,
            .shards = shards,
            .tensor_to_shard = tensor_to_shard,
        };
    }

    /// Opens a single `.safetensors` file as a 1-shard `ShardedSafetensors`.
    pub fn openSingleFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) OpenDirError!ShardedSafetensors {
        var sf = try SafetensorsFile.openFile(allocator, dir, io, sub_path);
        errdefer sf.deinit();
        return fromSingleOwned(allocator, sf);
    }

    /// Opens a multi-shard Hugging Face directory via `index_sub_path` (e.g. `model.safetensors.index.json`).
    /// Strictly validates index JSON, shard filenames (no path traversal), shard existence,
    /// non-duplicate tensor names, and exact tensor presence in its declared shard.
    pub fn openIndexFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        index_sub_path: []const u8,
    ) OpenDirError!ShardedSafetensors {
        const index_bytes = try dir.readFileAlloc(io, index_sub_path, allocator, .unlimited);
        defer allocator.free(index_bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DuplicateField => return error.DuplicateTensor,
            else => return error.InvalidIndexJson,
        };
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidIndexJson,
        };
        const weight_map_val = root.get("weight_map") orelse return error.InvalidIndexJson;
        const weight_map = switch (weight_map_val) {
            .object => |obj| obj,
            else => return error.InvalidIndexJson,
        };
        if (weight_map.count() == 0) return error.InvalidIndexJson;

        // Collect unique shard filenames deterministically.
        var shard_name_set = std.StringHashMap(void).init(allocator);
        defer shard_name_set.deinit();
        var shard_names: std.ArrayList([]const u8) = .empty;
        defer shard_names.deinit(allocator);

        var map_it = weight_map.iterator();
        while (map_it.next()) |kv| {
            const tensor_name = kv.key_ptr.*;
            if (tensor_name.len == 0) return error.InvalidIndexJson;
            const shard_file = switch (kv.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidIndexJson,
            };
            if (!isSafeShardFilename(shard_file)) return error.InvalidShardPath;
            const gop = try shard_name_set.getOrPut(shard_file);
            if (!gop.found_existing) {
                try shard_names.append(allocator, shard_file);
            }
        }
        std.mem.sort([]const u8, shard_names.items, {}, strLessThan);

        var shard_idx_by_name = std.StringHashMap(usize).init(allocator);
        defer shard_idx_by_name.deinit();
        try shard_idx_by_name.ensureTotalCapacity(@intCast(shard_names.items.len));
        for (shard_names.items, 0..) |sname, si| {
            try shard_idx_by_name.put(sname, si);
        }

        const shards = try allocator.alloc(SafetensorsFile, shard_names.items.len);
        var loaded_shards: usize = 0;
        errdefer {
            for (shards[0..loaded_shards]) |*s| s.deinit();
            allocator.free(shards);
        }

        const parent_dir = std.fs.path.dirname(index_sub_path);
        for (shard_names.items, 0..) |sname, si| {
            const full_shard = if (parent_dir) |p|
                try std.fs.path.join(allocator, &.{ p, sname })
            else
                try allocator.dupe(u8, sname);
            defer allocator.free(full_shard);
            shards[si] = SafetensorsFile.openFile(allocator, dir, io, full_shard) catch |err| switch (err) {
                error.FileNotFound => return error.MissingShard,
                else => return err,
            };
            loaded_shards += 1;
        }

        var tensor_to_shard = std.StringHashMap(usize).init(allocator);
        errdefer tensor_to_shard.deinit();
        try tensor_to_shard.ensureTotalCapacity(@intCast(weight_map.count()));

        var verify_it = weight_map.iterator();
        while (verify_it.next()) |kv| {
            const tensor_name = kv.key_ptr.*;
            const shard_file = kv.value_ptr.*.string;
            const si = shard_idx_by_name.get(shard_file) orelse return error.InvalidIndexJson;
            const info = shards[si].findTensor(tensor_name) orelse return error.ShardTensorMismatch;
            const gop = try tensor_to_shard.getOrPut(info.name);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = si;
        }

        return .{
            .allocator = allocator,
            .shards = shards,
            .tensor_to_shard = tensor_to_shard,
        };
    }

    /// Opens EITHER a multi-shard directory (`model.safetensors.index.json`) OR a single-file
    /// directory (`model.safetensors`).
    pub fn openDir(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
    ) OpenDirError!ShardedSafetensors {
        return openIndexFile(allocator, dir, io, "model.safetensors.index.json") catch |err| switch (err) {
            error.FileNotFound => return openSingleFile(allocator, dir, io, "model.safetensors"),
            else => return err,
        };
    }

    pub fn deinit(self: *ShardedSafetensors) void {
        self.tensor_to_shard.deinit();
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        self.shards = &.{};
    }

    pub fn shardCount(self: *const ShardedSafetensors) usize {
        return self.shards.len;
    }

    pub fn tensorCount(self: *const ShardedSafetensors) usize {
        return self.tensor_to_shard.count();
    }

    pub fn findTensor(self: *const ShardedSafetensors, name: []const u8) ?*const TensorInfo {
        const si = self.tensor_to_shard.get(name) orelse return null;
        return self.shards[si].findTensor(name);
    }

    pub const TensorLocation = struct {
        shard_idx: usize,
        file_offset: usize,
        byte_len: usize,
    };

    pub fn locateTensor(self: *const ShardedSafetensors, name: []const u8) SafetensorsError!TensorLocation {
        const si = self.tensor_to_shard.get(name) orelse return error.TensorNotFound;
        const shard = &self.shards[si];
        const info = shard.findTensor(name) orelse return error.TensorNotFound;
        return .{
            .shard_idx = si,
            .file_offset = shard.payload_offset + info.data_start,
            .byte_len = info.byteLen(),
        };
    }

    /// Returns a zero-copy byte slice directly into the owning shard's payload section.
    pub fn tensorBytes(self: *const ShardedSafetensors, name: []const u8) SafetensorsError![]const u8 {
        const si = self.tensor_to_shard.get(name) orelse return error.TensorNotFound;
        return self.shards[si].tensorBytes(name);
    }

    /// Decodes a floating-point tensor (`F32`, `BF16`, or `F16`) into caller-provided `out_f32`.
    pub fn copyTensorAsF32(self: *const ShardedSafetensors, name: []const u8, out_f32: []f32) SafetensorsError!void {
        const si = self.tensor_to_shard.get(name) orelse return error.TensorNotFound;
        return self.shards[si].copyTensorAsF32(name, out_f32);
    }
};
