const std = @import("std");
const core = @import("../core/mod.zig");
const schema = @import("schema.zig");
const validate = @import("validate.zig");

pub const ModelIoError = schema.ModelIoError;
pub const HierarchyMeta = schema.HierarchyMeta;
pub const Provenance = schema.Provenance;
pub const TensorEntry = schema.TensorEntry;
pub const ExpectedManifest = schema.ExpectedManifest;

const IO_CHUNK_BYTES: usize = 64 * 1024 * 1024;

pub const ReadFileChunkedError = std.Io.File.OpenError ||
    std.Io.File.LengthError ||
    std.Io.File.ReadPositionalError ||
    std.mem.Allocator.Error;

pub const WriteFileChunkedError = std.Io.File.OpenError ||
    std.Io.File.WritePositionalError;

/// Reads an entire file of arbitrary size (> 2 GiB safe on macOS/Darwin) in 64 MiB positional chunks.
pub fn readFileAllocChunked(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
    comptime alignment: std.mem.Alignment,
) ReadFileChunkedError![]align(alignment.toByteUnits()) u8 {
    var file = try dir.openFile(io, sub_path, .{});
    defer file.close(io);
    const total_u64 = try file.length(io);
    const total: usize = std.math.cast(usize, total_u64) orelse return error.OutOfMemory;
    const buf = try allocator.alignedAlloc(u8, alignment, total);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < total) {
        const want: usize = @min(IO_CHUNK_BYTES, total - off);
        const got = try file.readPositional(io, &.{buf[off .. off + want]}, @intCast(off));
        if (got == 0) break;
        off += got;
    }
    return buf;
}

/// Writes an entire buffer of arbitrary size (> 2 GiB safe on macOS/Darwin) in 64 MiB positional chunks.
pub fn writeFileChunked(
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
    bytes: []const u8,
) WriteFileChunkedError!void {
    var file = try dir.createFile(io, sub_path, .{ .truncate = true });
    defer file.close(io);
    var off: usize = 0;
    while (off < bytes.len) {
        const want: usize = @min(IO_CHUNK_BYTES, bytes.len - off);
        const written = try file.writePositional(io, &.{bytes[off .. off + want]}, @intCast(off));
        if (written == 0) return error.InputOutput;
        off += written;
    }
}

pub const TensorData = struct {
    name: []const u8,
    dtype: core.DType,
    shape: core.Shape,
    bytes: []const u8,

    pub fn fromTypedSlice(
        comptime T: type,
        name: []const u8,
        dims: []const usize,
        data: []const T,
    ) (ModelIoError || core.CoreError)!TensorData {
        const dt = try core.DType.fromZigType(T);
        const shape = try core.Shape.init(dims);
        if (try shape.numel() != data.len) return error.ElementCountMismatch;
        return .{
            .name = name,
            .dtype = dt,
            .shape = shape,
            .bytes = std.mem.sliceAsBytes(data),
        };
    }

    pub fn fromHostTensor(name: []const u8, tensor: *const core.HostTensor) (ModelIoError || core.CoreError)!TensorData {
        if (!tensor.desc.isContiguous()) return error.NonContiguous;
        const raw = tensor.rawBytesConst();
        const byte_len = try tensor.desc.logicalByteSize();
        const end = std.math.add(usize, tensor.desc.byte_offset, byte_len) catch return error.ByteSizeOverflow;
        if (end > raw.len) return error.BufferTooSmall;
        return .{
            .name = name,
            .dtype = tensor.desc.dtype,
            .shape = tensor.desc.shape,
            .bytes = raw[tensor.desc.byte_offset..end],
        };
    }

    /// Creates a `TensorData` descriptor for canonical HINT8 (`hint8_b256`) packed bytes `[rows, cols]`.
    pub fn fromHint8Bytes(
        name: []const u8,
        rows: usize,
        cols: usize,
        packed_bytes: []const u8,
    ) (ModelIoError || core.CoreError)!TensorData {
        const dims = [_]usize{ rows, cols };
        if (!core.DType.hint8_b256.isValidShapeForDType(&dims)) return error.InvalidShape;
        const expected = try core.DType.hint8_b256.tensorByteSize(&dims);
        if (packed_bytes.len != expected) return error.TensorByteSizeMismatch;
        const shape = try core.Shape.init(&dims);
        return .{
            .name = name,
            .dtype = .hint8_b256,
            .shape = shape,
            .bytes = packed_bytes,
        };
    }

    /// Creates a `TensorData` descriptor for canonical HINT8-PC (`hint8_pc`) packed bytes `[rows, cols]`.
    pub fn fromHint8PcBytes(
        name: []const u8,
        rows: usize,
        cols: usize,
        packed_bytes: []const u8,
    ) (ModelIoError || core.CoreError)!TensorData {
        const dims = [_]usize{ rows, cols };
        if (!core.DType.hint8_pc.isValidShapeForDType(&dims)) return error.InvalidShape;
        const expected = try core.DType.hint8_pc.tensorByteSize(&dims);
        if (packed_bytes.len != expected) return error.TensorByteSizeMismatch;
        const shape = try core.Shape.init(&dims);
        return .{
            .name = name,
            .dtype = .hint8_pc,
            .shape = shape,
            .bytes = packed_bytes,
        };
    }
};

fn writeU16Le(buf: []u8, offset: usize, value: u16) void {
    std.mem.writeInt(u16, buf[offset..][0..2], value, .little);
}

fn writeU32Le(buf: []u8, offset: usize, value: u32) void {
    std.mem.writeInt(u32, buf[offset..][0..4], value, .little);
}

fn writeU64Le(buf: []u8, offset: usize, value: u64) void {
    std.mem.writeInt(u64, buf[offset..][0..8], value, .little);
}

pub const CheckpointWriter = struct {
    allocator: std.mem.Allocator,
    meta: HierarchyMeta,
    vision: ?schema.VisionHeader = null,
    provenance: Provenance,
    manifest: ExpectedManifest,
    expected_index: std.StringHashMap(usize),
    staged: []?TensorData,

    pub const Error = ModelIoError || core.CoreError || std.mem.Allocator.Error;

    pub fn init(allocator: std.mem.Allocator, meta: HierarchyMeta, provenance: Provenance) Error!CheckpointWriter {
        return initWithVision(allocator, meta, null, provenance);
    }

    /// Initializes a unified `RFRT` checkpoint writer with optional 96-byte `VisionHeader`.
    pub fn initWithVision(
        allocator: std.mem.Allocator,
        meta: HierarchyMeta,
        vision: ?schema.VisionHeader,
        provenance: Provenance,
    ) Error!CheckpointWriter {
        try meta.validate();
        _ = try Provenance.init(provenance.is_synthetic_fixture, provenance.seed, provenance.specVersion());

        var manifest = try schema.generateExpectedManifestWithVision(
            allocator,
            &meta,
            if (vision) |*vh| vh else null,
        );
        errdefer manifest.deinit();

        var expected_index = std.StringHashMap(usize).init(allocator);
        errdefer expected_index.deinit();
        try expected_index.ensureTotalCapacity(@intCast(manifest.tensors.len));

        for (manifest.tensors, 0..) |*exp, i| {
            try expected_index.putNoClobber(exp.name(), i);
        }

        const staged = try allocator.alloc(?TensorData, manifest.tensors.len);
        @memset(staged, null);

        return .{
            .allocator = allocator,
            .meta = meta,
            .vision = vision,
            .provenance = provenance,
            .manifest = manifest,
            .expected_index = expected_index,
            .staged = staged,
        };
    }

    pub fn deinit(self: *CheckpointWriter) void {
        self.allocator.free(self.staged);
        self.expected_index.deinit();
        self.manifest.deinit();
        self.staged = &.{};
    }

    pub fn addTensor(self: *CheckpointWriter, data: TensorData) (ModelIoError || core.CoreError)!void {
        const idx = self.expected_index.get(data.name) orelse return error.UnexpectedTensor;
        if (self.staged[idx] != null) return error.DuplicateTensor;

        const exp = &self.manifest.tensors[idx];
        if (!data.shape.eql(exp.shape)) return error.TensorShapeMismatch;
        const dtype_ok = if (data.dtype == exp.dtype)
            true
        else if (schema.isHint8DType(data.dtype))
            schema.isHint8EligibleTensor(exp.name(), exp.shape)
        else
            false;
        if (!dtype_ok) return error.TensorDTypeMismatch;

        const expected_bytes = try data.dtype.tensorByteSize(data.shape.slice());
        if (data.bytes.len != expected_bytes) return error.TensorByteSizeMismatch;

        var staged_td = data;
        staged_td.name = exp.name();
        self.staged[idx] = staged_td;
    }

    pub fn addTypedSlice(
        self: *CheckpointWriter,
        comptime T: type,
        name: []const u8,
        dims: []const usize,
        data: []const T,
    ) (ModelIoError || core.CoreError)!void {
        const td = try TensorData.fromTypedSlice(T, name, dims, data);
        try self.addTensor(td);
    }

    pub fn addHostTensor(
        self: *CheckpointWriter,
        name: []const u8,
        tensor: *const core.HostTensor,
    ) (ModelIoError || core.CoreError)!void {
        const td = try TensorData.fromHostTensor(name, tensor);
        try self.addTensor(td);
    }

    /// Serializes a deterministic, 64-byte aligned, SHA-256-protected `RFRT` checkpoint buffer.
    /// Caller owns the returned 64-byte-aligned buffer and must free it with `out_allocator`.
    pub fn writeToOwnedBytes(self: *const CheckpointWriter, out_allocator: std.mem.Allocator) Error![]align(schema.PAYLOAD_ALIGNMENT) u8 {
        const count = self.manifest.tensors.len;
        const rel_offsets = try out_allocator.alloc(u64, count);
        defer out_allocator.free(rel_offsets);

        var table_size: u64 = 0;
        var payload_size: u64 = 0;
        var has_hint8_weights = false;

        for (self.staged, 0..) |maybe_td, i| {
            const td = maybe_td orelse return error.MissingTensor;
            if (schema.isHint8DType(td.dtype)) has_hint8_weights = true;
            const rank: u64 = td.shape.rank;
            const entry_bytes = blk: {
                var s: u64 = 8;
                s = std.math.add(u64, s, rank * 8) catch return error.IntegerOverflow;
                s = std.math.add(u64, s, 16) catch return error.IntegerOverflow;
                s = std.math.add(u64, s, td.name.len) catch return error.IntegerOverflow;
                break :blk s;
            };
            table_size = std.math.add(u64, table_size, entry_bytes) catch return error.IntegerOverflow;

            rel_offsets[i] = payload_size;
            const end_raw = std.math.add(u64, payload_size, td.bytes.len) catch return error.IntegerOverflow;
            payload_size = try schema.alignUpU64(end_raw, schema.PAYLOAD_ALIGNMENT);
        }

        const has_vision = self.vision != null;
        const has_nope_mask = self.meta.hasAnyNopeMask();
        const has_hetero = self.meta.isHeterogeneous();
        const meta_offset: u64 = schema.FIXED_HEADER_SIZE;
        const lm_meta_size: u64 = schema.META_BASE_SIZE + @as(u64, self.meta.num_levels) * schema.LEVEL_META_SIZE;
        const vision_meta_size: u64 = if (has_vision) schema.VISION_HEADER_SIZE else 0;
        const nope_meta_size: u64 = if (has_nope_mask) @as(u64, self.meta.num_levels) * schema.NOPE_MASK_PER_LEVEL_BYTES else 0;
        const hetero_meta_size: u64 = if (has_hetero)
            schema.HETERO_HEADER_SIZE + @as(u64, self.meta.num_levels) * schema.GDN_MASK_PER_LEVEL_BYTES
        else
            0;
        const meta_size: u64 = lm_meta_size + vision_meta_size + nope_meta_size + hetero_meta_size;
        const table_offset = std.math.add(u64, meta_offset, meta_size) catch return error.IntegerOverflow;
        const table_end = std.math.add(u64, table_offset, table_size) catch return error.IntegerOverflow;
        const payload_offset = try schema.alignUpU64(table_end, schema.PAYLOAD_ALIGNMENT);
        const trailer_offset = std.math.add(u64, payload_offset, payload_size) catch return error.IntegerOverflow;
        const total_size_u64 = std.math.add(u64, trailer_offset, schema.SHA256_SIZE) catch return error.IntegerOverflow;
        const total_size = std.math.cast(usize, total_size_u64) orelse return error.IntegerOverflow;

        const out = try out_allocator.alignedAlloc(u8, .@"64", total_size);
        @memset(out, 0);

        // Section A: Fixed File Header (128 bytes)
        @memcpy(out[0..4], &schema.MAGIC);
        writeU32Le(out, 4, schema.FORMAT_VERSION);
        var flags: u32 = 0;
        if (has_vision) flags |= schema.FLAG_HAS_VISION_TOWER;
        if (self.meta.has_qkv_bias) flags |= schema.FLAG_HAS_QKV_BIAS;
        if (self.meta.has_qk_norm) flags |= schema.FLAG_HAS_QK_NORM;
        if (has_nope_mask) flags |= schema.FLAG_HAS_NOPE_MASK;
        if (self.meta.use_stride_rope) flags |= schema.FLAG_HAS_STRIDE_ROPE;
        if (has_hint8_weights) flags |= schema.FLAG_HAS_HINT8_WEIGHTS;
        if (has_hetero) flags |= schema.FLAG_HAS_HETEROGENEOUS_LAYERS;
        writeU32Le(out, 8, flags);
        writeU32Le(out, 12, schema.FIXED_HEADER_SIZE);
        @memcpy(out[16 .. 16 + schema.ARCH_TAG.len], schema.ARCH_TAG);
        const spec_ver = self.provenance.specVersion();
        @memcpy(out[48 .. 48 + spec_ver.len], spec_ver);
        writeU64Le(out, 64, self.provenance.seed);
        writeU64Le(out, 72, meta_offset);
        writeU64Le(out, 80, meta_size);
        writeU64Le(out, 88, table_offset);
        writeU64Le(out, 96, table_size);
        writeU64Le(out, 104, payload_offset);
        writeU64Le(out, 112, payload_size);
        writeU32Le(out, 120, @intCast(count));
        writeU32Le(out, 124, schema.PAYLOAD_ALIGNMENT);

        // Section B: Hierarchy Metadata (48-byte base + 40 * L level records)
        const meta_off: usize = @intCast(meta_offset);
        writeU32Le(out, meta_off + 0, self.meta.num_levels);
        writeU32Le(out, meta_off + 4, self.meta.vocab_size);
        writeU32Le(out, meta_off + 8, self.meta.enc_embed_dim);
        writeU32Le(out, meta_off + 12, self.meta.dec_embed_dim);
        writeU32Le(out, meta_off + 16, self.meta.max_seq_len);
        writeU32Le(out, meta_off + 20, @bitCast(self.meta.rope_theta));
        writeU32Le(out, meta_off + 24, @bitCast(self.meta.norm_eps));
        out[meta_off + 28] = @backingInt(self.meta.start_latent_mode);
        out[meta_off + 29] = @backingInt(self.meta.dtype);
        out[meta_off + 30] = if (self.provenance.is_synthetic_fixture) 1 else 0;
        out[meta_off + 31] = 0;
        writeU32Le(out, meta_off + 32, self.meta.local_swa_window);
        writeU32Le(out, meta_off + 36, self.meta.sparse_recall_top_k);
        writeU32Le(out, meta_off + 40, self.meta.lightning_indexer_dim);
        writeU32Le(out, meta_off + 44, self.meta.lightning_indexer_heads);

        for (0..self.meta.num_levels) |lvl| {
            const lm = self.meta.levels[lvl];
            const loff = meta_off + schema.META_BASE_SIZE + lvl * schema.LEVEL_META_SIZE;
            writeU32Le(out, loff + 0, lm.chunk_size);
            writeU32Le(out, loff + 4, lm.prefix_len);
            writeU32Le(out, loff + 8, lm.hidden_dim);
            writeU32Le(out, loff + 12, lm.d_ff);
            writeU32Le(out, loff + 16, lm.n_heads);
            writeU32Le(out, loff + 20, lm.n_kv_heads);
            writeU32Le(out, loff + 24, lm.head_dim);
            writeU32Le(out, loff + 28, lm.enc_layers);
            writeU32Le(out, loff + 32, lm.dec_layers);
            out[loff + 36] = @backingInt(lm.chunker_type);
            // loff + 37..40 already zero-initialized
        }

        // Section B2: Optional VisionHeader (96 bytes, iff FLAG_HAS_VISION_TOWER)
        if (self.vision) |vh| {
            const voff: usize = meta_off + @as(usize, @intCast(lm_meta_size));
            writeU32Le(out, voff + 0, @backingInt(vh.vision_arch));
            writeU32Le(out, voff + 4, vh.image_size);
            writeU32Le(out, voff + 8, vh.patch_size);
            writeU32Le(out, voff + 12, vh.spatial_merge_size);
            writeU32Le(out, voff + 16, vh.vision_hidden_dim);
            writeU32Le(out, voff + 20, vh.vision_layers);
            writeU32Le(out, voff + 24, vh.vision_heads);
            writeU32Le(out, voff + 28, vh.vision_mlp_dim);
            writeU32Le(out, voff + 32, vh.image_token_id);
            writeU32Le(out, voff + 36, @bitCast(vh.vision_norm_eps));
            out[voff + 40] = @backingInt(vh.projector_type);
            out[voff + 41] = vh.injection_level;
            out[voff + 42] = @backingInt(vh.vision_pos_mode);
            out[voff + 43] = vh.num_channels;
            writeU32Le(out, voff + 44, vh.projector_hidden_dim);
            writeU32Le(out, voff + 48, @bitCast(vh.image_mean[0]));
            writeU32Le(out, voff + 52, @bitCast(vh.image_mean[1]));
            writeU32Le(out, voff + 56, @bitCast(vh.image_mean[2]));
            writeU32Le(out, voff + 60, @bitCast(vh.image_std[0]));
            writeU32Le(out, voff + 64, @bitCast(vh.image_std[1]));
            writeU32Le(out, voff + 68, @bitCast(vh.image_std[2]));
            writeU32Le(out, voff + 72, vh.vision_start_token_id);
            writeU32Le(out, voff + 76, vh.vision_end_token_id);
            // voff + 80..96 already zero-initialized
        }

        // Section B3: Optional Per-Stack NoPE Bitmasks (`16 * L` bytes, iff FLAG_HAS_NOPE_MASK)
        if (has_nope_mask) {
            const noff_base: usize = meta_off + @as(usize, @intCast(lm_meta_size + vision_meta_size));
            for (0..self.meta.num_levels) |lvl| {
                const noff = noff_base + lvl * schema.NOPE_MASK_PER_LEVEL_BYTES;
                writeU64Le(out, noff + 0, self.meta.levels[lvl].enc_nope_mask);
                writeU64Le(out, noff + 8, self.meta.levels[lvl].dec_nope_mask);
            }
        }

        // Section B4: Optional HeterogeneousHeader (`32` bytes) + GDN Bitmasks (`16 * L` bytes, iff FLAG_HAS_HETEROGENEOUS_LAYERS)
        if (has_hetero) {
            const hoff: usize = meta_off + @as(usize, @intCast(lm_meta_size + vision_meta_size + nope_meta_size));
            out[hoff + 0] = if (self.meta.has_attn_output_gate) 1 else 0;
            out[hoff + 1] = if (self.meta.has_gdn_layers) 1 else 0;
            // hoff + 2..4 reserved (already zero)
            writeU32Le(out, hoff + 4, @bitCast(self.meta.partial_rotary_factor));
            writeU32Le(out, hoff + 8, self.meta.linear_num_key_heads);
            writeU32Le(out, hoff + 12, self.meta.linear_num_value_heads);
            writeU32Le(out, hoff + 16, self.meta.linear_key_head_dim);
            writeU32Le(out, hoff + 20, self.meta.linear_value_head_dim);
            writeU32Le(out, hoff + 24, self.meta.linear_conv_kernel_dim);
            // hoff + 28..32 reserved2 (already zero)
            const mask_base = hoff + schema.HETERO_HEADER_SIZE;
            for (0..self.meta.num_levels) |lvl| {
                const moff = mask_base + lvl * schema.GDN_MASK_PER_LEVEL_BYTES;
                writeU64Le(out, moff + 0, self.meta.levels[lvl].enc_gdn_mask);
                writeU64Le(out, moff + 8, self.meta.levels[lvl].dec_gdn_mask);
            }
        }

        // Section C: Tensor Directory Table + Section D: 64-byte aligned Payload
        var cursor: usize = @intCast(table_offset);
        const payload_base: usize = @intCast(payload_offset);
        for (self.staged, 0..) |maybe_td, i| {
            const td = maybe_td.?;
            writeU16Le(out, cursor, @intCast(td.name.len));
            out[cursor + 2] = @backingInt(td.dtype);
            out[cursor + 3] = td.shape.rank;
            writeU32Le(out, cursor + 4, 0);
            cursor += 8;

            for (td.shape.slice()) |d| {
                writeU64Le(out, cursor, @intCast(d));
                cursor += 8;
            }
            writeU64Le(out, cursor, rel_offsets[i]);
            writeU64Le(out, cursor + 8, @intCast(td.bytes.len));
            cursor += 16;

            @memcpy(out[cursor .. cursor + td.name.len], td.name);
            cursor += td.name.len;

            const dst_off = payload_base + @as(usize, @intCast(rel_offsets[i]));
            @memcpy(out[dst_off .. dst_off + td.bytes.len], td.bytes);
        }
        std.debug.assert(cursor == @as(usize, @intCast(table_end)));

        // Section E: Whole-File SHA-256 Digest Trailer
        const trailer_off: usize = @intCast(trailer_offset);
        const digest = validate.computeTrailerSha256(out[0..trailer_off]);
        @memcpy(out[trailer_off .. trailer_off + schema.SHA256_SIZE], &digest);

        return out;
    }

    pub fn writeToFile(
        self: *const CheckpointWriter,
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) (Error || WriteFileChunkedError)!void {
        const bytes = try self.writeToOwnedBytes(allocator);
        defer allocator.free(bytes);
        try writeFileChunked(dir, io, sub_path, bytes);
    }
};

fn writeDeterministicElement(dst: []u8, dt: core.DType, val: f32) void {
    switch (dt) {
        .f32 => std.mem.writeInt(u32, dst[0..4], @bitCast(val), .little),
        .f16 => {
            const h: f16 = @floatCast(val);
            std.mem.writeInt(u16, dst[0..2], @bitCast(h), .little);
        },
        .bf16 => {
            const bf = core.Bf16.fromF32(val);
            std.mem.writeInt(u16, dst[0..2], bf.bits, .little);
        },
        else => unreachable,
    }
}

fn isNormTensorName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "norm.weight") or
        std.mem.endsWith(u8, name, ".attn.q_norm") or
        std.mem.endsWith(u8, name, ".attn.k_norm") or
        std.mem.endsWith(u8, name, ".ln1.weight") or
        std.mem.endsWith(u8, name, ".ln2.weight") or
        std.mem.eql(u8, name, "vision.post_ln.weight");
}

fn isZeroInitBiasTensorName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".ln1.bias") or
        std.mem.endsWith(u8, name, ".ln2.bias") or
        std.mem.eql(u8, name, "vision.post_ln.bias");
}

/// Deterministically generates a synthetic fixture checkpoint with `is_synthetic_fixture = true`
/// and explicit provenance seed for testing.
pub fn serializeSyntheticFixture(
    allocator: std.mem.Allocator,
    meta: HierarchyMeta,
    seed: u64,
) CheckpointWriter.Error![]align(schema.PAYLOAD_ALIGNMENT) u8 {
    return serializeSyntheticFixtureWithVision(allocator, meta, null, seed);
}

/// Deterministically generates a synthetic unified `RFRT` checkpoint with optional `VisionHeader`.
pub fn serializeSyntheticFixtureWithVision(
    allocator: std.mem.Allocator,
    meta: HierarchyMeta,
    vision: ?schema.VisionHeader,
    seed: u64,
) CheckpointWriter.Error![]align(schema.PAYLOAD_ALIGNMENT) u8 {
    try meta.validate();
    var writer = try CheckpointWriter.initWithVision(allocator, meta, vision, Provenance.syntheticFixture(seed));
    defer writer.deinit();

    var total_raw_bytes: usize = 0;
    for (writer.manifest.tensors) |*exp| {
        const b = try exp.byteSize();
        total_raw_bytes = std.math.add(usize, total_raw_bytes, b) catch return error.IntegerOverflow;
    }

    const staging_buf = try allocator.alloc(u8, total_raw_bytes);
    defer allocator.free(staging_buf);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const elem_size = meta.dtype.byteSize();

    var offset: usize = 0;
    for (writer.manifest.tensors) |*exp| {
        const count = try exp.shape.numel();
        const byte_len = try exp.byteSize();
        const slice = staging_buf[offset .. offset + byte_len];
        offset += byte_len;

        const is_norm = isNormTensorName(exp.name());
        const is_zero_bias = isZeroInitBiasTensorName(exp.name());
        const is_indexer_head = std.mem.eql(u8, exp.name(), "indexer.w_head");
        const idx_head_val: f32 = 1.0 / @as(f32, @floatFromInt(meta.lightning_indexer_heads));
        for (0..count) |e| {
            const val: f32 = if (is_norm)
                1.0
            else if (is_zero_bias)
                0.0
            else if (is_indexer_head)
                idx_head_val
            else
                (rng.float(f32) * 2.0 - 1.0) * 0.02;
            writeDeterministicElement(slice[e * elem_size .. (e + 1) * elem_size], meta.dtype, val);
        }

        try writer.addTensor(.{
            .name = exp.name(),
            .dtype = exp.dtype,
            .shape = exp.shape,
            .bytes = slice,
        });
    }

    return writer.writeToOwnedBytes(allocator);
}

pub const CheckpointReader = struct {
    pub const Storage = union(enum) {
        borrowed: []const u8,
        owned_aligned: []align(schema.PAYLOAD_ALIGNMENT) u8,
    };

    allocator: std.mem.Allocator,
    storage: Storage,
    validated: validate.ValidatedCheckpoint,
    index_by_name: std.StringHashMap(usize),

    pub const OpenError = validate.ValidateError;

    fn initFromStorage(allocator: std.mem.Allocator, storage: Storage) OpenError!CheckpointReader {
        const bytes: []const u8 = switch (storage) {
            .borrowed => |b| b,
            .owned_aligned => |o| o,
        };
        var validated = try validate.validateBytes(allocator, bytes);
        errdefer validated.deinit();

        var index_by_name = std.StringHashMap(usize).init(allocator);
        errdefer index_by_name.deinit();
        try index_by_name.ensureTotalCapacity(@intCast(validated.entries.len));

        for (validated.entries, 0..) |entry, i| {
            try index_by_name.putNoClobber(entry.name, i);
        }

        return .{
            .allocator = allocator,
            .storage = storage,
            .validated = validated,
            .index_by_name = index_by_name,
        };
    }

    /// Zero-copy reader over a caller-owned byte buffer (`bytes` must outlive the reader).
    pub fn openBorrowed(allocator: std.mem.Allocator, bytes: []const u8) OpenError!CheckpointReader {
        return initFromStorage(allocator, .{ .borrowed = bytes });
    }

    /// Takes ownership of a 64-byte-aligned checkpoint buffer on success; caller retains ownership on error.
    pub fn openOwnedAligned(allocator: std.mem.Allocator, bytes: []align(schema.PAYLOAD_ALIGNMENT) u8) OpenError!CheckpointReader {
        return initFromStorage(allocator, .{ .owned_aligned = bytes });
    }

    /// Copies `bytes` into an owned 64-byte-aligned buffer and validates it.
    pub fn openCopy(allocator: std.mem.Allocator, bytes: []const u8) OpenError!CheckpointReader {
        const copy = try allocator.alignedAlloc(u8, .@"64", bytes.len);
        errdefer allocator.free(copy);
        @memcpy(copy, bytes);
        return initFromStorage(allocator, .{ .owned_aligned = copy });
    }

    /// Loads a checkpoint file into an owned 64-byte-aligned buffer and strictly validates it.
    pub fn openFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) (OpenError || ReadFileChunkedError)!CheckpointReader {
        const bytes = try readFileAllocChunked(allocator, dir, io, sub_path, .@"64");
        errdefer allocator.free(bytes);
        return initFromStorage(allocator, .{ .owned_aligned = bytes });
    }

    pub fn deinit(self: *CheckpointReader) void {
        self.index_by_name.deinit();
        self.validated.deinit();
        switch (self.storage) {
            .borrowed => {},
            .owned_aligned => |o| self.allocator.free(o),
        }
        self.storage = .{ .borrowed = &.{} };
    }

    pub fn rawBytes(self: *const CheckpointReader) []const u8 {
        return switch (self.storage) {
            .borrowed => |b| b,
            .owned_aligned => |o| o,
        };
    }

    pub fn meta(self: *const CheckpointReader) *const HierarchyMeta {
        return &self.validated.meta;
    }

    pub fn formatVersion(self: *const CheckpointReader) u32 {
        return self.validated.header.format_version;
    }

    pub fn flags(self: *const CheckpointReader) u32 {
        return self.validated.header.flags;
    }

    pub fn hasQkvBias(self: *const CheckpointReader) bool {
        return self.validated.meta.has_qkv_bias;
    }

    pub fn hasQkNorm(self: *const CheckpointReader) bool {
        return self.validated.meta.has_qk_norm;
    }

    pub fn hasNopeMask(self: *const CheckpointReader) bool {
        return (self.validated.header.flags & schema.FLAG_HAS_NOPE_MASK) != 0;
    }

    pub fn hasStrideRope(self: *const CheckpointReader) bool {
        return self.validated.meta.use_stride_rope;
    }

    pub fn hasHint8Weights(self: *const CheckpointReader) bool {
        return (self.validated.header.flags & schema.FLAG_HAS_HINT8_WEIGHTS) != 0;
    }

    pub fn hasHeterogeneousLayers(self: *const CheckpointReader) bool {
        return (self.validated.header.flags & schema.FLAG_HAS_HETEROGENEOUS_LAYERS) != 0;
    }

    pub fn hasVision(self: *const CheckpointReader) bool {
        return self.validated.vision != null;
    }

    pub fn visionHeader(self: *const CheckpointReader) ?*const schema.VisionHeader {
        if (self.validated.vision) |*vh| return vh;
        return null;
    }

    /// Runtime capability guard (ADR-0001 §3.4 Guard #6): fails explicitly on text-only checkpoints.
    pub fn requireVision(self: *const CheckpointReader) ModelIoError!*const schema.VisionHeader {
        return self.visionHeader() orelse error.ModelDoesNotSupportVision;
    }

    pub fn provenance(self: *const CheckpointReader) Provenance {
        return self.validated.header.provenance;
    }

    pub fn sha256(self: *const CheckpointReader) [schema.SHA256_SIZE]u8 {
        return self.validated.sha256;
    }

    pub fn totalParameters(self: *const CheckpointReader) u64 {
        return self.validated.total_parameters;
    }

    pub fn tensorCount(self: *const CheckpointReader) usize {
        return self.validated.entries.len;
    }

    pub fn entries(self: *const CheckpointReader) []const TensorEntry {
        return self.validated.entries;
    }

    pub fn findEntry(self: *const CheckpointReader, name: []const u8) ?*const TensorEntry {
        const idx = self.index_by_name.get(name) orelse return null;
        return &self.validated.entries[idx];
    }

    /// Returns a zero-copy byte slice directly into the checkpoint's payload section.
    pub fn tensorBytes(self: *const CheckpointReader, name: []const u8) ModelIoError![]const u8 {
        const entry = self.findEntry(name) orelse return error.TensorNotFound;
        const abs_off = self.validated.payload_offset + @as(usize, @intCast(entry.payload_rel_offset));
        const byte_len: usize = @intCast(entry.byte_size);
        return self.rawBytes()[abs_off .. abs_off + byte_len];
    }

    /// Returns a zero-copy typed read-only slice for tensor `name`.
    pub fn tensorSlice(
        self: *const CheckpointReader,
        comptime T: type,
        name: []const u8,
    ) (ModelIoError || core.CoreError)![]const T {
        const expected_dt = try core.DType.fromZigType(T);
        const entry = self.findEntry(name) orelse return error.TensorNotFound;
        if (entry.dtype != expected_dt) return error.DTypeMismatch;
        const slice_bytes = try self.tensorBytes(name);
        const count = try entry.shape.numel();
        if (count == 0) return &.{};
        if (@intFromPtr(slice_bytes.ptr) % @alignOf(T) != 0) return error.InvalidAlignment;
        const ptr: [*]const T = @ptrCast(@alignCast(slice_bytes.ptr));
        return ptr[0..count];
    }

    /// Returns a non-owning immutable `core.HostTensor` view directly over the checkpoint payload.
    pub fn tensorHostView(
        self: *const CheckpointReader,
        name: []const u8,
    ) (ModelIoError || core.CoreError)!core.HostTensor {
        const entry = self.findEntry(name) orelse return error.TensorNotFound;
        const slice_bytes = try self.tensorBytes(name);
        const addr = @intFromPtr(slice_bytes.ptr);
        const effective_align: usize = if (addr % schema.PAYLOAD_ALIGNMENT == 0)
            schema.PAYLOAD_ALIGNMENT
        else
            entry.dtype.alignment();
        const desc = try core.TensorDesc.initStrided(
            entry.dtype,
            entry.shape,
            entry.desc.strides,
            0,
            effective_align,
        );
        try desc.validateBacking(addr, slice_bytes.len);
        return .{
            .desc = desc,
            .storage = .{ .borrowed_const = slice_bytes },
        };
    }
};
