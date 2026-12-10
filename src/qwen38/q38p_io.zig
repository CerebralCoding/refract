const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const gdn_metal = @import("gdn_metal.zig");
const hybrid_photon = @import("hybrid_photon.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const KvPrecision = metal.KvPrecision;
const MetalError = core.MetalError;
const CoreError = core.CoreError;

const Qwen38Config = config_mod.Qwen38Config;
const LayerType = config_mod.LayerType;
const Qwen38HostWeights = config_mod.Qwen38HostWeights;
const MtpHostWeights = config_mod.MtpHostWeights;
const Qwen38MetalWeights = gdn_metal.Qwen38MetalWeights;
const MetalLinearWeight = gdn_metal.MetalLinearWeight;
const MetalLayerWeights = gdn_metal.MetalLayerWeights;
const MetalFullAttnLayerWeights = gdn_metal.MetalFullAttnLayerWeights;
const MtpMetalWeights = gdn_metal.MtpMetalWeights;
const Qwen38HybridPhotonConfig = hybrid_photon.Qwen38HybridPhotonConfig;
const HybridCoarseHostWeights = hybrid_photon.HybridCoarseHostWeights;
const HybridCoarseMetalWeights = hybrid_photon.HybridCoarseMetalWeights;

pub const Q38P_MAGIC: [8]u8 = .{ 'Q', '3', '8', 'P', 0, 1, 0, 0 };
pub const Q38P_FORMAT_VERSION: u32 = 1;
pub const Q38P_ALIGN: u64 = 64;
pub const Q38P_HEADER_BYTES: usize = 256;
pub const Q38P_ENTRY_BYTES: usize = 128;
pub const Q38P_TRAILER_BYTES: usize = 32;
pub const Q38P_IO_CHUNK_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (> 2 GiB safe on Darwin)

pub const FLAG_Q38P_SYNTHETIC_FIXTURE: u32 = 1 << 0;
pub const FLAG_Q38P_HAS_MTP: u32 = 1 << 1;
pub const FLAG_Q38P_HAS_HYBRID_COARSE: u32 = 1 << 2;
pub const FLAG_Q38P_EMBED_F16: u32 = 1 << 3;
pub const FLAG_Q38P_TIED_EMBEDDINGS: u32 = 1 << 4;
pub const Q38P_KNOWN_FLAGS_MASK: u32 =
    FLAG_Q38P_SYNTHETIC_FIXTURE |
    FLAG_Q38P_HAS_MTP |
    FLAG_Q38P_HAS_HYBRID_COARSE |
    FLAG_Q38P_EMBED_F16 |
    FLAG_Q38P_TIED_EMBEDDINGS;

pub const Q38pError = error{
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    TruncatedFile,
    CorruptHeader,
    CorruptTensorTable,
    DuplicateTensorName,
    MissingTensor,
    TensorShapeMismatch,
    TensorDTypeMismatch,
    ChecksumMismatch,
    WriteOrderViolation,
    ByteSizeOverflow,
};

pub const Error = Q38pError ||
    config_mod.Qwen38Error ||
    MetalError ||
    CoreError ||
    std.mem.Allocator.Error ||
    Io.File.OpenError ||
    Io.File.ReadPositionalError ||
    Io.File.WritePositionalError ||
    Io.File.LengthError;

pub const Q38pDType = enum(u8) {
    f32 = 0,
    f16 = 1,
    i8 = 2,

    pub fn byteSize(self: Q38pDType) usize {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .i8 => 1,
        };
    }

    pub fn parse(v: u8) Q38pError!Q38pDType {
        return switch (v) {
            0 => .f32,
            1 => .f16,
            2 => .i8,
            else => error.CorruptTensorTable,
        };
    }
};

pub const Q38pHeader = struct {
    format_version: u32 = Q38P_FORMAT_VERSION,
    flags: u32 = 0,
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    rms_norm_eps: f32,
    max_position_embeddings: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    attn_output_gate: u32,
    rope_theta: f32,
    partial_rotary_factor: f32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    linear_key_head_dim: u32,
    linear_value_head_dim: u32,
    linear_conv_kernel_dim: u32,
    full_attention_interval: u32,
    mtp_num_hidden_layers: u32,

    // Hybrid PHOTON metadata
    swa_window: u32,
    coarse_chunk_size: u32,
    prefix_len: u32,
    coarse_enc_layers: u32,
    sparse_recall_top_k: u32,
    indexer_dim: u32,
    indexer_heads: u32,
    coarse_kv_precision: u32, // 0 = f32, 1 = i8

    num_tensors: u32,
    selected_coarse_count: u32,
    selected_coarse_layers: [16]u32 = @splat(0),
    table_offset: u64,
    data_offset: u64,
    total_data_bytes: u64,

    pub fn isSynthetic(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_SYNTHETIC_FIXTURE) != 0;
    }

    pub fn hasMtp(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_HAS_MTP) != 0;
    }

    pub fn hasHybridCoarse(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_HAS_HYBRID_COARSE) != 0;
    }

    pub fn embedIsF16(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_EMBED_F16) != 0;
    }

    pub fn tiedEmbeddings(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_TIED_EMBEDDINGS) != 0;
    }

    pub fn toHybridConfig(self: Q38pHeader) Qwen38HybridPhotonConfig {
        return .{
            .swa_window = self.swa_window,
            .coarse_chunk_size = self.coarse_chunk_size,
            .prefix_len = self.prefix_len,
            .coarse_enc_layers = self.coarse_enc_layers,
            .sparse_recall_top_k = self.sparse_recall_top_k,
            .indexer_dim = self.indexer_dim,
            .indexer_heads = self.indexer_heads,
            .coarse_kv_precision = if (self.coarse_kv_precision == 0) .f32 else .i8,
        };
    }

    pub fn toQwen38Config(self: Q38pHeader, allocator: std.mem.Allocator, layer_types: []const LayerType) config_mod.Qwen38Error!Qwen38Config {
        const duped = try allocator.dupe(LayerType, layer_types);
        errdefer allocator.free(duped);
        const cfg = Qwen38Config{
            .allocator = allocator,
            .vocab_size = self.vocab_size,
            .hidden_size = self.hidden_size,
            .intermediate_size = self.intermediate_size,
            .num_hidden_layers = self.num_hidden_layers,
            .rms_norm_eps = self.rms_norm_eps,
            .tie_word_embeddings = self.tiedEmbeddings(),
            .max_position_embeddings = self.max_position_embeddings,
            .num_attention_heads = self.num_attention_heads,
            .num_key_value_heads = self.num_key_value_heads,
            .head_dim = self.head_dim,
            .attn_output_gate = self.attn_output_gate != 0,
            .rope_theta = self.rope_theta,
            .partial_rotary_factor = self.partial_rotary_factor,
            .linear_num_key_heads = self.linear_num_key_heads,
            .linear_num_value_heads = self.linear_num_value_heads,
            .linear_key_head_dim = self.linear_key_head_dim,
            .linear_value_head_dim = self.linear_value_head_dim,
            .linear_conv_kernel_dim = self.linear_conv_kernel_dim,
            .full_attention_interval = self.full_attention_interval,
            .layer_types = duped,
            .mtp_num_hidden_layers = self.mtp_num_hidden_layers,
        };
        try cfg.validate();
        return cfg;
    }

    pub fn encode(self: Q38pHeader) [Q38P_HEADER_BYTES]u8 {
        var buf: [Q38P_HEADER_BYTES]u8 = @splat(0);
        @memcpy(buf[0..8], &Q38P_MAGIC);
        var o: usize = 8;
        writeU32(&buf, &o, self.format_version);
        writeU32(&buf, &o, self.flags);
        writeU32(&buf, &o, self.vocab_size);
        writeU32(&buf, &o, self.hidden_size);
        writeU32(&buf, &o, self.intermediate_size);
        writeU32(&buf, &o, self.num_hidden_layers);
        writeF32(&buf, &o, self.rms_norm_eps);
        writeU32(&buf, &o, self.max_position_embeddings);
        writeU32(&buf, &o, self.num_attention_heads);
        writeU32(&buf, &o, self.num_key_value_heads);
        writeU32(&buf, &o, self.head_dim);
        writeU32(&buf, &o, self.attn_output_gate);
        writeF32(&buf, &o, self.rope_theta);
        writeF32(&buf, &o, self.partial_rotary_factor);
        writeU32(&buf, &o, self.linear_num_key_heads);
        writeU32(&buf, &o, self.linear_num_value_heads);
        writeU32(&buf, &o, self.linear_key_head_dim);
        writeU32(&buf, &o, self.linear_value_head_dim);
        writeU32(&buf, &o, self.linear_conv_kernel_dim);
        writeU32(&buf, &o, self.full_attention_interval);
        writeU32(&buf, &o, self.mtp_num_hidden_layers);
        writeU32(&buf, &o, self.swa_window);
        writeU32(&buf, &o, self.coarse_chunk_size);
        writeU32(&buf, &o, self.prefix_len);
        writeU32(&buf, &o, self.coarse_enc_layers);
        writeU32(&buf, &o, self.sparse_recall_top_k);
        writeU32(&buf, &o, self.indexer_dim);
        writeU32(&buf, &o, self.indexer_heads);
        writeU32(&buf, &o, self.coarse_kv_precision);
        writeU32(&buf, &o, self.num_tensors);
        writeU32(&buf, &o, self.selected_coarse_count);
        for (self.selected_coarse_layers) |v| writeU32(&buf, &o, v);
        // Align o to 8 before u64s (o = 8 + 31*4 + 16*4 = 196 -> pad 4 to 200)
        o = 200;
        writeU64(&buf, &o, self.table_offset);
        writeU64(&buf, &o, self.data_offset);
        writeU64(&buf, &o, self.total_data_bytes);
        return buf;
    }

    pub fn decode(buf: *const [Q38P_HEADER_BYTES]u8) Q38pError!Q38pHeader {
        if (!std.mem.eql(u8, buf[0..8], &Q38P_MAGIC)) return error.InvalidMagic;
        var o: usize = 8;
        const version = readU32(buf, &o);
        if (version != Q38P_FORMAT_VERSION) return error.UnsupportedVersion;
        const flags = readU32(buf, &o);
        if ((flags & ~Q38P_KNOWN_FLAGS_MASK) != 0) return error.UnsupportedFlags;

        var hdr = Q38pHeader{
            .format_version = version,
            .flags = flags,
            .vocab_size = readU32(buf, &o),
            .hidden_size = readU32(buf, &o),
            .intermediate_size = readU32(buf, &o),
            .num_hidden_layers = readU32(buf, &o),
            .rms_norm_eps = readF32(buf, &o),
            .max_position_embeddings = readU32(buf, &o),
            .num_attention_heads = readU32(buf, &o),
            .num_key_value_heads = readU32(buf, &o),
            .head_dim = readU32(buf, &o),
            .attn_output_gate = readU32(buf, &o),
            .rope_theta = readF32(buf, &o),
            .partial_rotary_factor = readF32(buf, &o),
            .linear_num_key_heads = readU32(buf, &o),
            .linear_num_value_heads = readU32(buf, &o),
            .linear_key_head_dim = readU32(buf, &o),
            .linear_value_head_dim = readU32(buf, &o),
            .linear_conv_kernel_dim = readU32(buf, &o),
            .full_attention_interval = readU32(buf, &o),
            .mtp_num_hidden_layers = readU32(buf, &o),
            .swa_window = readU32(buf, &o),
            .coarse_chunk_size = readU32(buf, &o),
            .prefix_len = readU32(buf, &o),
            .coarse_enc_layers = readU32(buf, &o),
            .sparse_recall_top_k = readU32(buf, &o),
            .indexer_dim = readU32(buf, &o),
            .indexer_heads = readU32(buf, &o),
            .coarse_kv_precision = readU32(buf, &o),
            .num_tensors = readU32(buf, &o),
            .selected_coarse_count = readU32(buf, &o),
            .table_offset = 0,
            .data_offset = 0,
            .total_data_bytes = 0,
        };
        for (&hdr.selected_coarse_layers) |*v| v.* = readU32(buf, &o);
        o = 200;
        hdr.table_offset = readU64(buf, &o);
        hdr.data_offset = readU64(buf, &o);
        hdr.total_data_bytes = readU64(buf, &o);

        if (hdr.num_hidden_layers == 0 or hdr.num_hidden_layers > 1024 or hdr.selected_coarse_count > 16) {
            return error.CorruptHeader;
        }
        if ((hdr.table_offset % Q38P_ALIGN) != 0 or (hdr.data_offset % Q38P_ALIGN) != 0) {
            return error.CorruptHeader;
        }
        const lt_end = Q38P_HEADER_BYTES + @as(u64, hdr.num_hidden_layers);
        if (hdr.table_offset < lt_end or hdr.data_offset < hdr.table_offset) {
            return error.CorruptHeader;
        }
        return hdr;
    }
};

pub const Q38pTensorEntry = struct {
    name_buf: [80]u8 = @splat(0),
    name_len: u8 = 0,
    dtype: Q38pDType,
    ndim: u8,
    shape: [4]u32 = @splat(0),
    data_offset: u64, // relative to header.data_offset, 64-byte aligned
    byte_len: u64,

    pub fn name(self: *const Q38pTensorEntry) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn numElements(self: *const Q38pTensorEntry) Q38pError!u64 {
        if (self.ndim == 0 or self.ndim > 4) return error.CorruptTensorTable;
        var n: u64 = 1;
        for (0..self.ndim) |i| {
            if (self.shape[i] == 0) return error.CorruptTensorTable;
            n = std.math.mul(u64, n, self.shape[i]) catch return error.ByteSizeOverflow;
        }
        return n;
    }

    pub fn encode(self: Q38pTensorEntry) [Q38P_ENTRY_BYTES]u8 {
        var buf: [Q38P_ENTRY_BYTES]u8 = @splat(0);
        @memcpy(buf[0..80], &self.name_buf);
        buf[80] = self.name_len;
        buf[81] = @backingInt(self.dtype);
        buf[82] = self.ndim;
        var o: usize = 84;
        for (self.shape) |s| writeU32(&buf, &o, s);
        o = 104;
        writeU64(&buf, &o, self.data_offset);
        writeU64(&buf, &o, self.byte_len);
        return buf;
    }

    pub fn decode(buf: *const [Q38P_ENTRY_BYTES]u8) Q38pError!Q38pTensorEntry {
        const nlen = buf[80];
        if (nlen == 0 or nlen > 80) return error.CorruptTensorTable;
        const dt = try Q38pDType.parse(buf[81]);
        const ndim = buf[82];
        if (ndim == 0 or ndim > 4) return error.CorruptTensorTable;
        var entry = Q38pTensorEntry{
            .name_len = nlen,
            .dtype = dt,
            .ndim = ndim,
            .data_offset = 0,
            .byte_len = 0,
        };
        @memcpy(&entry.name_buf, buf[0..80]);
        var o: usize = 84;
        for (&entry.shape) |*s| s.* = readU32(buf, &o);
        o = 104;
        entry.data_offset = readU64(buf, &o);
        entry.byte_len = readU64(buf, &o);

        const elems = try entry.numElements();
        const expected = std.math.mul(u64, elems, dt.byteSize()) catch return error.ByteSizeOverflow;
        if (entry.byte_len == 0 or expected != entry.byte_len or (entry.data_offset % Q38P_ALIGN) != 0) {
            return error.CorruptTensorTable;
        }
        return entry;
    }
};

pub fn alignUpU64(v: u64, alignment: u64) u64 {
    return (v + alignment - 1) & ~(alignment - 1);
}

pub fn checkedAlignUpU64(v: u64, alignment: u64) Q38pError!u64 {
    const sum = std.math.add(u64, v, alignment - 1) catch return error.ByteSizeOverflow;
    return sum & ~(alignment - 1);
}

fn writeU32(buf: []u8, o: *usize, v: u32) void {
    std.mem.writeInt(u32, buf[o.*..][0..4], v, .little);
    o.* += 4;
}

fn writeU64(buf: []u8, o: *usize, v: u64) void {
    std.mem.writeInt(u64, buf[o.*..][0..8], v, .little);
    o.* += 8;
}

fn writeF32(buf: []u8, o: *usize, v: f32) void {
    writeU32(buf, o, @bitCast(v));
}

fn readU32(buf: []const u8, o: *usize) u32 {
    const v = std.mem.readInt(u32, buf[o.*..][0..4], .little);
    o.* += 4;
    return v;
}

fn readU64(buf: []const u8, o: *usize) u64 {
    const v = std.mem.readInt(u64, buf[o.*..][0..8], .little);
    o.* += 8;
    return v;
}

fn readF32(buf: []const u8, o: *usize) f32 {
    return @bitCast(readU32(buf, o));
}

fn writePositionalChunked(file: Io.File, io: Io, offset: *u64, hasher: *Sha256, bytes: []const u8) Io.File.WritePositionalError!void {
    var done: usize = 0;
    while (done < bytes.len) {
        const take: usize = @min(Q38P_IO_CHUNK_BYTES, bytes.len - done);
        const slice = bytes[done .. done + take];
        try file.writePositionalAll(io, slice, offset.*);
        hasher.update(slice);
        offset.* += take;
        done += take;
    }
}

fn readPositionalChunked(file: Io.File, io: Io, offset: u64, dst: []u8) (Q38pError || Io.File.ReadPositionalError)!void {
    var done: usize = 0;
    while (done < dst.len) {
        const take: usize = @min(Q38P_IO_CHUNK_BYTES, dst.len - done);
        const n = try file.readPositionalAll(io, dst[done .. done + take], offset + done);
        if (n != take) return error.TruncatedFile;
        done += take;
    }
}

// ============================================================================
// Streaming Q38P v1 Writer (O(1 tensor) RAM, 64B aligned, streaming SHA-256)
// ============================================================================

pub const Q38pWriteSummary = struct {
    total_bytes: u64,
    num_tensors: usize,
    sha256: [32]u8,
};

pub const Q38pStreamWriter = struct {
    allocator: std.mem.Allocator,
    io: Io,
    file: Io.File,
    header: Q38pHeader,
    layer_types: []LayerType,
    entries: std.ArrayList(Q38pTensorEntry),
    next_rel_offset: u64 = 0,
    file_offset: u64 = 0,
    next_tensor_idx: usize = 0,
    cur_tensor_written: u64 = 0,
    data_started: bool = false,
    finished: bool = false,
    hasher: Sha256,

    pub fn create(
        allocator: std.mem.Allocator,
        io: Io,
        path: []const u8,
        cfg: *const Qwen38Config,
        hcfg: Qwen38HybridPhotonConfig,
        flags: u32,
        selected_coarse_layers: []const u32,
    ) Error!Q38pStreamWriter {
        try cfg.validate();
        const duped_lt = try allocator.dupe(LayerType, cfg.layer_types);
        errdefer allocator.free(duped_lt);

        const file = try Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        errdefer file.close(io);

        var sel_arr: [16]u32 = @splat(0);
        const sel_n: usize = @min(selected_coarse_layers.len, @as(usize, 16));
        @memcpy(sel_arr[0..sel_n], selected_coarse_layers[0..sel_n]);

        var eff_flags = flags;
        if (cfg.tie_word_embeddings) eff_flags |= FLAG_Q38P_TIED_EMBEDDINGS;

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .header = .{
                .format_version = Q38P_FORMAT_VERSION,
                .flags = eff_flags,
                .vocab_size = @intCast(cfg.vocab_size),
                .hidden_size = @intCast(cfg.hidden_size),
                .intermediate_size = @intCast(cfg.intermediate_size),
                .num_hidden_layers = @intCast(cfg.num_hidden_layers),
                .rms_norm_eps = cfg.rms_norm_eps,
                .max_position_embeddings = @intCast(cfg.max_position_embeddings),
                .num_attention_heads = @intCast(cfg.num_attention_heads),
                .num_key_value_heads = @intCast(cfg.num_key_value_heads),
                .head_dim = @intCast(cfg.head_dim),
                .attn_output_gate = if (cfg.attn_output_gate) 1 else 0,
                .rope_theta = cfg.rope_theta,
                .partial_rotary_factor = cfg.partial_rotary_factor,
                .linear_num_key_heads = @intCast(cfg.linear_num_key_heads),
                .linear_num_value_heads = @intCast(cfg.linear_num_value_heads),
                .linear_key_head_dim = @intCast(cfg.linear_key_head_dim),
                .linear_value_head_dim = @intCast(cfg.linear_value_head_dim),
                .linear_conv_kernel_dim = @intCast(cfg.linear_conv_kernel_dim),
                .full_attention_interval = @intCast(cfg.full_attention_interval),
                .mtp_num_hidden_layers = @intCast(cfg.mtp_num_hidden_layers),
                .swa_window = @intCast(hcfg.swa_window),
                .coarse_chunk_size = @intCast(hcfg.coarse_chunk_size),
                .prefix_len = @intCast(hcfg.prefix_len),
                .coarse_enc_layers = @intCast(hcfg.coarse_enc_layers),
                .sparse_recall_top_k = @intCast(hcfg.sparse_recall_top_k),
                .indexer_dim = @intCast(hcfg.indexer_dim),
                .indexer_heads = @intCast(hcfg.indexer_heads),
                .coarse_kv_precision = if (hcfg.coarse_kv_precision == .f32) 0 else 1,
                .num_tensors = 0,
                .selected_coarse_count = @intCast(sel_n),
                .selected_coarse_layers = sel_arr,
                .table_offset = 0,
                .data_offset = 0,
                .total_data_bytes = 0,
            },
            .layer_types = duped_lt,
            .entries = .empty,
            .hasher = Sha256.init(.{}),
        };
    }

    pub fn deinit(self: *Q38pStreamWriter) void {
        self.entries.deinit(self.allocator);
        self.allocator.free(self.layer_types);
        self.file.close(self.io);
    }

    pub fn addTensorSpec(
        self: *Q38pStreamWriter,
        tensor_name: []const u8,
        dtype: Q38pDType,
        dims: []const usize,
    ) Error!void {
        if (self.data_started) return error.WriteOrderViolation;
        if (tensor_name.len == 0 or tensor_name.len > 80 or dims.len == 0 or dims.len > 4) {
            return error.CorruptTensorTable;
        }
        for (self.entries.items) |*existing| {
            if (std.mem.eql(u8, existing.name(), tensor_name)) return error.DuplicateTensorName;
        }
        var elems: u64 = 1;
        var shape: [4]u32 = @splat(0);
        for (dims, 0..) |d, i| {
            if (d == 0) return error.CorruptTensorTable;
            shape[i] = std.math.cast(u32, d) orelse return error.ByteSizeOverflow;
            elems = std.math.mul(u64, elems, d) catch return error.ByteSizeOverflow;
        }
        const byte_len = std.math.mul(u64, elems, dtype.byteSize()) catch return error.ByteSizeOverflow;
        const next_end = std.math.add(u64, self.next_rel_offset, byte_len) catch return error.ByteSizeOverflow;
        const next_aligned = try checkedAlignUpU64(next_end, Q38P_ALIGN);
        var entry = Q38pTensorEntry{
            .name_len = @intCast(tensor_name.len),
            .dtype = dtype,
            .ndim = @intCast(dims.len),
            .shape = shape,
            .data_offset = self.next_rel_offset,
            .byte_len = byte_len,
        };
        @memcpy(entry.name_buf[0..tensor_name.len], tensor_name);
        try self.entries.append(self.allocator, entry);
        self.next_rel_offset = next_aligned;
    }

    pub fn addQuantLinearSpec(
        self: *Q38pStreamWriter,
        prefix: []const u8,
        rows: usize,
        cols: usize,
    ) Error!void {
        var q_buf: [80]u8 = undefined;
        var s_buf: [80]u8 = undefined;
        const q_name = std.fmt.bufPrint(&q_buf, "{s}.q", .{prefix}) catch return error.CorruptTensorTable;
        const s_name = std.fmt.bufPrint(&s_buf, "{s}.s", .{prefix}) catch return error.CorruptTensorTable;
        try self.addTensorSpec(q_name, .i8, &.{ rows, cols });
        try self.addTensorSpec(s_name, .f32, &.{rows});
    }

    /// Writes the header, layer_types, and tensor directory table, preparing for streaming payloads.
    pub fn beginData(self: *Q38pStreamWriter) Error!void {
        if (self.data_started) return error.WriteOrderViolation;
        const lt_end = std.math.add(u64, Q38P_HEADER_BYTES, @as(u64, self.layer_types.len)) catch return error.ByteSizeOverflow;
        const table_offset = try checkedAlignUpU64(lt_end, Q38P_ALIGN);
        const num_tensors_u32 = std.math.cast(u32, self.entries.items.len) orelse return error.ByteSizeOverflow;
        const table_bytes = std.math.mul(u64, @as(u64, num_tensors_u32), Q38P_ENTRY_BYTES) catch return error.ByteSizeOverflow;
        const table_end = std.math.add(u64, table_offset, table_bytes) catch return error.ByteSizeOverflow;
        const data_offset = try checkedAlignUpU64(table_end, Q38P_ALIGN);

        self.header.num_tensors = num_tensors_u32;
        self.header.table_offset = table_offset;
        self.header.data_offset = data_offset;
        self.header.total_data_bytes = self.next_rel_offset;

        const hdr_bytes = self.header.encode();
        try writePositionalChunked(self.file, self.io, &self.file_offset, &self.hasher, &hdr_bytes);

        // Layer types + padding to table_offset
        const lt_bytes = try self.allocator.alloc(u8, self.layer_types.len);
        defer self.allocator.free(lt_bytes);
        for (self.layer_types, 0..) |lt, i| lt_bytes[i] = @backingInt(lt);
        try writePositionalChunked(self.file, self.io, &self.file_offset, &self.hasher, lt_bytes);
        try self.writeZeroPadTo(table_offset);

        // Tensor table + padding to data_offset
        for (self.entries.items) |entry| {
            const eb = entry.encode();
            try writePositionalChunked(self.file, self.io, &self.file_offset, &self.hasher, &eb);
        }
        try self.writeZeroPadTo(data_offset);

        self.data_started = true;
    }

    fn writeZeroPadTo(self: *Q38pStreamWriter, target_offset: u64) Io.File.WritePositionalError!void {
        var zeros: [64]u8 = @splat(0);
        while (self.file_offset < target_offset) {
            const take: usize = @intCast(@min(@as(u64, zeros.len), target_offset - self.file_offset));
            try writePositionalChunked(self.file, self.io, &self.file_offset, &self.hasher, zeros[0..take]);
        }
    }

    /// Streams raw bytes for the next tensor in registration order (supports multi-chunk calls).
    pub fn writeTensorChunk(self: *Q38pStreamWriter, expected_name: []const u8, bytes: []const u8) Error!void {
        if (!self.data_started or self.finished or self.next_tensor_idx >= self.entries.items.len) {
            return error.WriteOrderViolation;
        }
        const entry = &self.entries.items[self.next_tensor_idx];
        if (!std.mem.eql(u8, entry.name(), expected_name)) return error.WriteOrderViolation;
        if (self.cur_tensor_written + bytes.len > entry.byte_len) return error.WriteOrderViolation;

        if (bytes.len > 0) {
            try writePositionalChunked(self.file, self.io, &self.file_offset, &self.hasher, bytes);
            self.cur_tensor_written += bytes.len;
        }
        if (self.cur_tensor_written == entry.byte_len) {
            const next_aligned = self.header.data_offset + alignUpU64(entry.data_offset + entry.byte_len, Q38P_ALIGN);
            try self.writeZeroPadTo(next_aligned);
            self.next_tensor_idx += 1;
            self.cur_tensor_written = 0;
        }
    }

    pub fn writeTensorBytes(self: *Q38pStreamWriter, expected_name: []const u8, bytes: []const u8) Error!void {
        if (!self.data_started or self.finished or self.next_tensor_idx >= self.entries.items.len) {
            return error.WriteOrderViolation;
        }
        const entry = &self.entries.items[self.next_tensor_idx];
        if (bytes.len != entry.byte_len or self.cur_tensor_written != 0) return error.WriteOrderViolation;
        try self.writeTensorChunk(expected_name, bytes);
    }

    pub fn writeF32Tensor(self: *Q38pStreamWriter, expected_name: []const u8, vals: []const f32) Error!void {
        try self.writeTensorBytes(expected_name, std.mem.sliceAsBytes(vals));
    }

    pub fn writeF16Tensor(self: *Q38pStreamWriter, expected_name: []const u8, vals: []const u16) Error!void {
        try self.writeTensorBytes(expected_name, std.mem.sliceAsBytes(vals));
    }

    /// Quantizes an FP32 `[rows, cols]` matrix per-row to `i8` + `f32` scales and streams both.
    pub fn writeQuantizedLinearFromF32(
        self: *Q38pStreamWriter,
        prefix: []const u8,
        data: []const f32,
        rows: usize,
        cols: usize,
    ) Error!void {
        var q = try quantizeRowWiseI8Fast(self.allocator, data, rows, cols);
        defer q.deinit();
        var q_buf: [80]u8 = undefined;
        var s_buf: [80]u8 = undefined;
        const q_name = std.fmt.bufPrint(&q_buf, "{s}.q", .{prefix}) catch return error.CorruptTensorTable;
        const s_name = std.fmt.bufPrint(&s_buf, "{s}.s", .{prefix}) catch return error.CorruptTensorTable;
        try self.writeTensorBytes(q_name, std.mem.sliceAsBytes(q.data));
        try self.writeTensorBytes(s_name, std.mem.sliceAsBytes(q.scales));
    }

    /// Writes the 32-byte whole-file SHA-256 trailer and returns final digest & byte count.
    pub fn finish(self: *Q38pStreamWriter) Error!Q38pWriteSummary {
        if (!self.data_started or self.finished or self.next_tensor_idx != self.entries.items.len) {
            return error.WriteOrderViolation;
        }
        var digest: [32]u8 = undefined;
        self.hasher.final(&digest);
        try self.file.writePositionalAll(self.io, &digest, self.file_offset);
        self.file_offset += Q38P_TRAILER_BYTES;
        self.finished = true;
        return .{
            .total_bytes = self.file_offset,
            .num_tensors = self.entries.items.len,
            .sha256 = digest,
        };
    }
};

/// Fast SIMD per-row symmetric INT8 quantization (`[-127, 127]`, matching `core.quant.quantizeRowWiseI8`).
pub fn quantizeRowWiseI8Fast(
    allocator: std.mem.Allocator,
    data: []const f32,
    rows: usize,
    cols: usize,
) (CoreError || std.mem.Allocator.Error)!core.quant.QuantizedMatrixI8 {
    const expected = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (rows == 0 or cols == 0 or data.len != expected) return error.InvalidShape;

    const q_data = try allocator.alloc(i8, expected);
    errdefer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);

    const V = 8;
    const VecF = @Vector(V, f32);

    for (0..rows) |r| {
        const row_src = data[r * cols ..][0..cols];
        const row_dst = q_data[r * cols ..][0..cols];

        var vmax: VecF = @splat(0.0);
        var c: usize = 0;
        while (c + V <= cols) : (c += V) {
            const v: VecF = row_src[c..][0..V].*;
            vmax = @max(vmax, @abs(v));
        }
        var amax: f32 = @reduce(.Max, vmax);
        while (c < cols) : (c += 1) {
            const av = @abs(row_src[c]);
            if (av > amax) amax = av;
        }

        const scale: f32 = amax / 127.0;
        const inv_scale: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
        scales[r] = scale;

        if (inv_scale == 0.0) {
            @memset(row_dst, 0);
            continue;
        }
        const vinv: VecF = @splat(inv_scale);
        const vlo: VecF = @splat(-127.0);
        const vhi: VecF = @splat(127.0);
        c = 0;
        while (c + V <= cols) : (c += V) {
            const v: VecF = row_src[c..][0..V].*;
            const scaled = @min(@max(@round(v * vinv), vlo), vhi);
            const qi: @Vector(V, i8) = @intFromFloat(scaled);
            row_dst[c..][0..V].* = qi;
        }
        while (c < cols) : (c += 1) {
            const s = std.math.clamp(@round(row_src[c] * inv_scale), -127.0, 127.0);
            row_dst[c] = @intFromFloat(s);
        }
    }

    return .{
        .allocator = allocator,
        .data = q_data,
        .scales = scales,
        .rows = rows,
        .cols = cols,
        .scheme = .per_row,
        .group_size = cols,
        .num_groups_per_row = 1,
    };
}

/// Converts FP32 slice to IEEE-754 FP16 bits (`u16`).
pub fn f32SliceToF16Bits(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    for (src, 0..) |v, i| {
        const clamped = std.math.clamp(v, -65504.0, 65504.0);
        const h: f16 = @floatCast(clamped);
        dst[i] = @bitCast(h);
    }
}

/// Registers the canonical Q38P v1 tensor schema for a given config + optional Hybrid coarse + optional MTP.
pub fn registerCanonicalSpecs(
    writer: *Q38pStreamWriter,
    cfg: *const Qwen38Config,
    hcfg: Qwen38HybridPhotonConfig,
    embed_f16: bool,
    has_hybrid_coarse: bool,
    num_coarse_enc_layers: usize,
    has_mtp: bool,
) Error!void {
    const d = cfg.hidden_size;
    const ff = cfg.intermediate_size;
    const conv_dim = cfg.convDim();
    const val_dim = cfg.valueDim();
    const hv = cfg.linear_num_value_heads;
    const dv = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const q_proj_out = cfg.qProjOutDim();
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const hd = cfg.head_dim;

    // 1. Embeddings, final norm, and quantized lm_head (always stored in i8 for fast 248K decode!)
    try writer.addTensorSpec("embed_tokens", if (embed_f16) .f16 else .f32, &.{ cfg.vocab_size, d });
    try writer.addTensorSpec("final_norm", .f32, &.{d});
    try writer.addQuantLinearSpec("lm_head", cfg.vocab_size, d);

    // 2. All N backbone layers (GDN + full_attention)
    var name_buf: [80]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const in_norm = std.fmt.bufPrint(&name_buf, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable;
        try writer.addTensorSpec(in_norm, .f32, &.{d});
        const post_norm = std.fmt.bufPrint(&name_buf, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable;
        try writer.addTensorSpec(post_norm, .f32, &.{d});

        switch (cfg.layer_types[li]) {
            .linear_attention => {
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, conv_dim, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, val_dim, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, hv, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, hv, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, d, val_dim);
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, .f32, &.{ conv_dim, ck });
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, .f32, &.{hv});
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, .f32, &.{hv});
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, .f32, &.{dv});
            },
            .full_attention => {
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, q_proj_out, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d);
                try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, d, q_dim);
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, .f32, &.{hd});
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, .f32, &.{hd});
            },
        }
        try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d);
        try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d);
        try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff);
    }

    // 3. Optional Hybrid PHOTON coarse tower + converter + Lightning Indexer
    if (has_hybrid_coarse) {
        const exp_dim = hcfg.prefix_len * d;
        const idx_total = hcfg.indexer_heads * hcfg.indexer_dim;
        try writer.addQuantLinearSpec("coarse.converter_w", exp_dim, d);
        try writer.addTensorSpec("coarse.converter_b", .f32, &.{exp_dim});
        try writer.addTensorSpec("coarse.enc_norm", .f32, &.{d});
        try writer.addQuantLinearSpec("coarse.enc_proj", d, d);
        try writer.addTensorSpec("coarse.idx_w_q", .f32, &.{ idx_total, d });
        try writer.addTensorSpec("coarse.idx_w_k", .f32, &.{ idx_total, d });
        try writer.addTensorSpec("coarse.idx_w_head", .f32, &.{hcfg.indexer_heads});

        for (0..num_coarse_enc_layers) |ci| {
            try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "C{d}.in_norm", .{ci}) catch return error.CorruptTensorTable, .f32, &.{d});
            try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "C{d}.post_norm", .{ci}) catch return error.CorruptTensorTable, .f32, &.{d});
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.q_proj", .{ci}) catch return error.CorruptTensorTable, q_proj_out, d);
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.k_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d);
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.v_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d);
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.o_proj", .{ci}) catch return error.CorruptTensorTable, d, q_dim);
            try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "C{d}.q_norm", .{ci}) catch return error.CorruptTensorTable, .f32, &.{hd});
            try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "C{d}.k_norm", .{ci}) catch return error.CorruptTensorTable, .f32, &.{hd});
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.mlp_gate", .{ci}) catch return error.CorruptTensorTable, ff, d);
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.mlp_up", .{ci}) catch return error.CorruptTensorTable, ff, d);
            try writer.addQuantLinearSpec(std.fmt.bufPrint(&name_buf, "C{d}.mlp_down", .{ci}) catch return error.CorruptTensorTable, d, ff);
        }
    }

    // 4. Optional native MTP-1 drafter weights
    if (has_mtp) {
        try writer.addTensorSpec("mtp.pre_fc_emb", .f32, &.{d});
        try writer.addTensorSpec("mtp.pre_fc_hid", .f32, &.{d});
        try writer.addQuantLinearSpec("mtp.fc", d, 2 * d);
        try writer.addTensorSpec("mtp.norm", .f32, &.{d});
        try writer.addTensorSpec("mtp.L0.in_norm", .f32, &.{d});
        try writer.addTensorSpec("mtp.L0.post_norm", .f32, &.{d});
        try writer.addQuantLinearSpec("mtp.L0.q_proj", q_proj_out, d);
        try writer.addQuantLinearSpec("mtp.L0.k_proj", kv_dim, d);
        try writer.addQuantLinearSpec("mtp.L0.v_proj", kv_dim, d);
        try writer.addQuantLinearSpec("mtp.L0.o_proj", d, q_dim);
        try writer.addTensorSpec("mtp.L0.q_norm", .f32, &.{hd});
        try writer.addTensorSpec("mtp.L0.k_norm", .f32, &.{hd});
        try writer.addQuantLinearSpec("mtp.L0.mlp_gate", ff, d);
        try writer.addQuantLinearSpec("mtp.L0.mlp_up", ff, d);
        try writer.addQuantLinearSpec("mtp.L0.mlp_down", d, ff);
    }
}

/// Convenience helper: quantizes in-memory `Qwen38HostWeights` (+ optional Hybrid coarse & MTP)
/// and writes a complete `Q38P` v1 checkpoint (used by unit tests & small models).
pub fn saveHostToQ38p(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    host: *const Qwen38HostWeights,
    coarse: ?*const HybridCoarseHostWeights,
    mtp: ?*const MtpHostWeights,
    hcfg: Qwen38HybridPhotonConfig,
    opts: struct {
        embed_f16: bool = true,
        is_synthetic_fixture: bool = false,
        selected_coarse_layers: []const u32 = &.{},
    },
) Error!Q38pWriteSummary {
    var flags: u32 = 0;
    if (opts.is_synthetic_fixture) flags |= FLAG_Q38P_SYNTHETIC_FIXTURE;
    if (mtp != null) flags |= FLAG_Q38P_HAS_MTP;
    if (coarse != null) flags |= FLAG_Q38P_HAS_HYBRID_COARSE;
    if (opts.embed_f16) flags |= FLAG_Q38P_EMBED_F16;

    var writer = try Q38pStreamWriter.create(allocator, io, path, &host.config, hcfg, flags, opts.selected_coarse_layers);
    defer writer.deinit();

    try registerCanonicalSpecs(&writer, &host.config, hcfg, opts.embed_f16, coarse != null, 0, mtp != null);
    try writer.beginData();

    const cfg = &host.config;
    const d = cfg.hidden_size;
    const ff = cfg.intermediate_size;
    const conv_dim = cfg.convDim();
    const val_dim = cfg.valueDim();
    const hv = cfg.linear_num_value_heads;
    const q_proj_out = cfg.qProjOutDim();
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();

    if (opts.embed_f16) {
        const f16_buf = try allocator.alloc(u16, host.embed_tokens.len);
        defer allocator.free(f16_buf);
        f32SliceToF16Bits(host.embed_tokens, f16_buf);
        try writer.writeF16Tensor("embed_tokens", f16_buf);
    } else {
        try writer.writeF32Tensor("embed_tokens", host.embed_tokens);
    }
    try writer.writeF32Tensor("final_norm", host.final_norm);
    try writer.writeQuantizedLinearFromF32("lm_head", host.lmHeadWeights(), cfg.vocab_size, d);

    var nb: [80]u8 = undefined;
    for (host.layers, 0..) |*hl, li| {
        switch (hl.*) {
            .linear_attention => |*w| {
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, w.input_layernorm);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, w.post_attention_layernorm);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, w.in_proj_qkv, conv_dim, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, w.in_proj_z, val_dim, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, w.in_proj_a, hv, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, w.in_proj_b, hv, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, w.out_proj, d, val_dim);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, w.conv1d);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, w.a_log);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, w.dt_bias);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, w.norm_weight);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, w.mlp_gate, ff, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, w.mlp_up, ff, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, w.mlp_down, d, ff);
            },
            .full_attention => |*w| {
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, w.input_layernorm);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, w.post_attention_layernorm);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, w.q_proj, q_proj_out, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, w.k_proj, kv_dim, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, w.v_proj, kv_dim, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, w.o_proj, d, q_dim);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, w.q_norm);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, w.k_norm);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, w.mlp_gate, ff, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, w.mlp_up, ff, d);
                try writer.writeQuantizedLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, w.mlp_down, d, ff);
            },
        }
    }

    if (coarse) |c| {
        const exp_dim = hcfg.prefix_len * d;
        try writer.writeQuantizedLinearFromF32("coarse.converter_w", c.converter_w, exp_dim, d);
        try writer.writeF32Tensor("coarse.converter_b", c.converter_b);
        try writer.writeF32Tensor("coarse.enc_norm", c.enc_norm);
        try writer.writeQuantizedLinearFromF32("coarse.enc_proj", c.enc_proj, d, d);
        try writer.writeF32Tensor("coarse.idx_w_q", c.idx_w_q);
        try writer.writeF32Tensor("coarse.idx_w_k", c.idx_w_k);
        try writer.writeF32Tensor("coarse.idx_w_head", c.idx_w_head);
    }

    if (mtp) |m| {
        try writer.writeF32Tensor("mtp.pre_fc_emb", m.pre_fc_norm_embedding);
        try writer.writeF32Tensor("mtp.pre_fc_hid", m.pre_fc_norm_hidden);
        try writer.writeQuantizedLinearFromF32("mtp.fc", m.fc, d, 2 * d);
        try writer.writeF32Tensor("mtp.norm", m.norm);
        const w = &m.layer0;
        try writer.writeF32Tensor("mtp.L0.in_norm", w.input_layernorm);
        try writer.writeF32Tensor("mtp.L0.post_norm", w.post_attention_layernorm);
        try writer.writeQuantizedLinearFromF32("mtp.L0.q_proj", w.q_proj, q_proj_out, d);
        try writer.writeQuantizedLinearFromF32("mtp.L0.k_proj", w.k_proj, kv_dim, d);
        try writer.writeQuantizedLinearFromF32("mtp.L0.v_proj", w.v_proj, kv_dim, d);
        try writer.writeQuantizedLinearFromF32("mtp.L0.o_proj", w.o_proj, d, q_dim);
        try writer.writeF32Tensor("mtp.L0.q_norm", w.q_norm);
        try writer.writeF32Tensor("mtp.L0.k_norm", w.k_norm);
        try writer.writeQuantizedLinearFromF32("mtp.L0.mlp_gate", w.mlp_gate, ff, d);
        try writer.writeQuantizedLinearFromF32("mtp.L0.mlp_up", w.mlp_up, ff, d);
        try writer.writeQuantizedLinearFromF32("mtp.L0.mlp_down", w.mlp_down, d, ff);
    }

    return writer.finish();
}

// ============================================================================
// Direct-to-GPU Q38P v1 Reader (Zero FP32 Weight Expansion, 64 MiB Staging!)
// ============================================================================

pub const Q38pReader = struct {
    allocator: std.mem.Allocator,
    io: Io,
    file: Io.File,
    file_len: u64,
    header: Q38pHeader,
    layer_types: []LayerType,
    entries: []Q38pTensorEntry,
    index_by_name: std.StringHashMap(usize),
    sha256: [32]u8,

    pub fn open(
        allocator: std.mem.Allocator,
        io: Io,
        path: []const u8,
        verify_checksum: bool,
    ) Error!Q38pReader {
        var file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        errdefer file.close(io);

        const file_len = try file.length(io);
        if (file_len < Q38P_HEADER_BYTES + Q38P_TRAILER_BYTES) return error.TruncatedFile;

        var hdr_bytes: [Q38P_HEADER_BYTES]u8 = undefined;
        try readPositionalChunked(file, io, 0, &hdr_bytes);
        const header = try Q38pHeader.decode(&hdr_bytes);

        const payload_end = std.math.add(u64, header.data_offset, header.total_data_bytes) catch return error.ByteSizeOverflow;
        const min_file_len = std.math.add(u64, payload_end, Q38P_TRAILER_BYTES) catch return error.ByteSizeOverflow;
        if (file_len != min_file_len) return error.TruncatedFile;

        // Read trailing SHA-256 digest
        var stored_digest: [32]u8 = undefined;
        try readPositionalChunked(file, io, file_len - Q38P_TRAILER_BYTES, &stored_digest);

        if (verify_checksum) {
            const hash_len = file_len - Q38P_TRAILER_BYTES;
            const buf_sz: usize = @intCast(@min(hash_len, @as(u64, Q38P_IO_CHUNK_BYTES)));
            const scratch = try allocator.alloc(u8, buf_sz);
            defer allocator.free(scratch);
            var hasher = Sha256.init(.{});
            var off: u64 = 0;
            while (off < hash_len) {
                const take: usize = @intCast(@min(@as(u64, buf_sz), hash_len - off));
                try readPositionalChunked(file, io, off, scratch[0..take]);
                hasher.update(scratch[0..take]);
                off += take;
            }
            var computed: [32]u8 = undefined;
            hasher.final(&computed);
            if (!std.mem.eql(u8, &computed, &stored_digest)) return error.ChecksumMismatch;
        }

        // Read layer types
        const lt_raw = try allocator.alloc(u8, header.num_hidden_layers);
        defer allocator.free(lt_raw);
        try readPositionalChunked(file, io, Q38P_HEADER_BYTES, lt_raw);
        const layer_types = try allocator.alloc(LayerType, header.num_hidden_layers);
        errdefer allocator.free(layer_types);
        for (lt_raw, 0..) |b, i| {
            layer_types[i] = switch (b) {
                0 => .linear_attention,
                1 => .full_attention,
                else => return error.CorruptHeader,
            };
        }

        // Read tensor directory table
        const num_tensors: usize = @intCast(header.num_tensors);
        const table_bytes = std.math.mul(usize, num_tensors, Q38P_ENTRY_BYTES) catch return error.ByteSizeOverflow;
        const table_end = std.math.add(u64, header.table_offset, @as(u64, table_bytes)) catch return error.ByteSizeOverflow;
        if (table_end > header.data_offset) return error.CorruptTensorTable;

        const raw_table = try allocator.alloc(u8, table_bytes);
        defer allocator.free(raw_table);
        try readPositionalChunked(file, io, header.table_offset, raw_table);

        const entries = try allocator.alloc(Q38pTensorEntry, num_tensors);
        errdefer allocator.free(entries);

        var index_by_name = std.StringHashMap(usize).init(allocator);
        errdefer index_by_name.deinit();

        const PayloadRange = struct { start: u64, end: u64 };
        const ranges = try allocator.alloc(PayloadRange, num_tensors);
        defer allocator.free(ranges);

        for (0..num_tensors) |i| {
            const eb: *const [Q38P_ENTRY_BYTES]u8 = @ptrCast(raw_table[i * Q38P_ENTRY_BYTES ..][0..Q38P_ENTRY_BYTES].ptr);
            entries[i] = try Q38pTensorEntry.decode(eb);
            const end_rel = std.math.add(u64, entries[i].data_offset, entries[i].byte_len) catch return error.ByteSizeOverflow;
            if (end_rel > header.total_data_bytes) return error.CorruptTensorTable;
            ranges[i] = .{ .start = entries[i].data_offset, .end = end_rel };
        }
        std.mem.sort(PayloadRange, ranges, {}, struct {
            fn lt(_: void, a: PayloadRange, b: PayloadRange) bool {
                if (a.start != b.start) return a.start < b.start;
                return a.end < b.end;
            }
        }.lt);
        if (num_tensors > 1) {
            for (1..num_tensors) |i| {
                if (ranges[i].start < ranges[i - 1].end) return error.CorruptTensorTable;
            }
        }
        // Populate map after `entries` is finalized so slice pointers into `entries[i].name_buf` stay stable.
        for (entries, 0..) |*e, i| {
            const gop = try index_by_name.getOrPut(e.name());
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = i;
        }

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .file_len = file_len,
            .header = header,
            .layer_types = layer_types,
            .entries = entries,
            .index_by_name = index_by_name,
            .sha256 = stored_digest,
        };
    }

    pub fn deinit(self: *Q38pReader) void {
        self.index_by_name.deinit();
        self.allocator.free(self.entries);
        self.allocator.free(self.layer_types);
        self.file.close(self.io);
    }

    pub fn findTensor(self: *const Q38pReader, name: []const u8) ?*const Q38pTensorEntry {
        const idx = self.index_by_name.get(name) orelse return null;
        return &self.entries[idx];
    }

    /// Streams a tensor straight from disk into a GPU Metal buffer using at most `stage.logical_bytes`
    /// of shared staging RAM (64 MiB), achieving zero host-RAM weight expansion!
    pub fn uploadTensorDirectToGpu(
        self: *const Q38pReader,
        device: *Device,
        stage: *Buffer,
        name: []const u8,
        expected_dtype: Q38pDType,
        expected_bytes: u64,
        mode: StorageMode,
    ) Error!Buffer {
        const entry = self.findTensor(name) orelse return error.MissingTensor;
        if (entry.dtype != expected_dtype) return error.TensorDTypeMismatch;
        if (entry.byte_len != expected_bytes) return error.TensorShapeMismatch;

        const file_off = self.header.data_offset + entry.data_offset;
        const size_usize: usize = std.math.cast(usize, entry.byte_len) orelse return error.ByteSizeOverflow;

        if (mode == .shared) {
            var buf = try device.allocShared(size_usize);
            errdefer buf.deinit();
            try readPositionalChunked(self.file, self.io, file_off, try buf.asBytesMut());
            return buf;
        }

        var priv = try device.allocPrivate(size_usize);
        errdefer priv.deinit();

        const stage_cap: usize = @intCast(stage.logical_bytes);
        var done: usize = 0;
        while (done < size_usize) {
            const take: usize = @min(stage_cap, size_usize - done);
            const stage_slice = (try stage.asBytesMut())[0..take];
            try readPositionalChunked(self.file, self.io, file_off + done, stage_slice);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(stage, 0, &priv, @intCast(done), @intCast(take));
            _ = try cmd.commitAndWait(null, "q38p_direct_upload");
            done += take;
        }
        return priv;
    }

    pub fn uploadLinearI8DirectToGpu(
        self: *const Q38pReader,
        device: *Device,
        stage: *Buffer,
        prefix: []const u8,
        rows: usize,
        cols: usize,
        mode: StorageMode,
    ) Error!MetalLinearWeight {
        var q_buf: [80]u8 = undefined;
        var s_buf: [80]u8 = undefined;
        const q_name = std.fmt.bufPrint(&q_buf, "{s}.q", .{prefix}) catch return error.CorruptTensorTable;
        const s_name = std.fmt.bufPrint(&s_buf, "{s}.s", .{prefix}) catch return error.CorruptTensorTable;

        const w_bytes = std.math.mul(u64, rows, cols) catch return error.ByteSizeOverflow;
        const s_bytes = std.math.mul(u64, rows, @sizeOf(f32)) catch return error.ByteSizeOverflow;

        var w_buf = try self.uploadTensorDirectToGpu(device, stage, q_name, .i8, w_bytes, mode);
        errdefer w_buf.deinit();
        const s_buf_gpu = try self.uploadTensorDirectToGpu(device, stage, s_name, .f32, s_bytes, mode);

        return .{ .i8 = .{
            .weights = w_buf,
            .scales = s_buf_gpu,
            .rows = rows,
            .cols = cols,
            .scheme = .per_row,
            .group_size = cols,
            .num_groups_per_row = 1,
        } };
    }
};

pub const LoadQ38pOptions = struct {
    verify_checksum: bool = true,
    load_hybrid_coarse: bool = true,
    load_mtp: bool = true,
    load_coarse_enc_layers: bool = false,
    storage_mode: StorageMode = .private,
};

pub const LoadedQ38pMetal = struct {
    allocator: std.mem.Allocator,
    header: Q38pHeader,
    hcfg: Qwen38HybridPhotonConfig,
    weights: Qwen38MetalWeights,
    coarse_weights: ?HybridCoarseMetalWeights = null,
    mtp_weights: ?MtpMetalWeights = null,
    sha256: [32]u8,
    file_bytes: u64,

    pub fn deinit(self: *LoadedQ38pMetal) void {
        if (self.mtp_weights) |*m| m.deinit();
        if (self.coarse_weights) |*c| c.deinit();
        self.weights.deinit();
    }

    pub fn totalGpuWeightBytes(self: *const LoadedQ38pMetal) usize {
        var total = self.weights.totalWeightBytes();
        if (self.coarse_weights) |*c| total += c.totalWeightBytes();
        if (self.mtp_weights) |*m| total += m.totalWeightBytes();
        return total;
    }
};

/// Loads a `Q38P` v1 8-bit checkpoint directly to Apple Silicon Metal GPU with zero FP32 weight expansion.
/// Supports loading BOTH Vanilla (`load_hybrid_coarse = false`) AND Hybrid PHOTON (`load_hybrid_coarse = true`)
/// plus optional native MTP-1 drafter from the exact same `.q38p` file!
pub fn loadQ38pToMetal(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    path: []const u8,
    opts: LoadQ38pOptions,
) Error!LoadedQ38pMetal {
    var reader = try Q38pReader.open(allocator, io, path, opts.verify_checksum);
    defer reader.deinit();

    const hcfg = reader.header.toHybridConfig();

    // Single reusable 64 MiB shared staging buffer for direct-to-Private streaming!
    const max_stage: usize = @intCast(@min(reader.header.total_data_bytes, @as(u64, Q38P_IO_CHUNK_BYTES)));
    var stage = try device.allocShared(@max(@as(usize, 4096), max_stage));
    defer stage.deinit();

    // Scope base-weight ownership inside `blk` so none of the per-field `errdefer`s
    // remain active once `weights` takes ownership (prevents double-free / double-release).
    var weights = blk: {
        var cfg = try reader.header.toQwen38Config(allocator, reader.layer_types);
        errdefer cfg.deinit();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const dv = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;

        const embed_is_f16 = reader.header.embedIsF16();
        const embed_dtype: Q38pDType = if (embed_is_f16) .f16 else .f32;
        const embed_bytes = std.math.mul(u64, cfg.vocab_size * d, embed_dtype.byteSize()) catch return error.ByteSizeOverflow;
        var embed_tokens = try reader.uploadTensorDirectToGpu(device, &stage, "embed_tokens", embed_dtype, embed_bytes, opts.storage_mode);
        errdefer embed_tokens.deinit();

        var final_norm = try reader.uploadTensorDirectToGpu(device, &stage, "final_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer final_norm.deinit();

        var lm_head = try reader.uploadLinearI8DirectToGpu(device, &stage, "lm_head", cfg.vocab_size, d, opts.storage_mode);
        errdefer lm_head.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit();
            allocator.free(layers);
        }

        var nb: [80]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var in_norm = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
            errdefer in_norm.deinit();
            var post_norm = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
            errdefer post_norm.deinit();

            switch (cfg.layer_types[li]) {
                .linear_attention => {
                    var in_qkv = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, conv_dim, d, opts.storage_mode);
                    errdefer in_qkv.deinit();
                    var in_z = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, val_dim, d, opts.storage_mode);
                    errdefer in_z.deinit();
                    var in_a = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, hv, d, opts.storage_mode);
                    errdefer in_a.deinit();
                    var in_b = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, hv, d, opts.storage_mode);
                    errdefer in_b.deinit();
                    var out_proj = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, d, val_dim, opts.storage_mode);
                    errdefer out_proj.deinit();
                    var conv1d = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(conv_dim * ck * @sizeOf(f32)), opts.storage_mode);
                    errdefer conv1d.deinit();
                    var a_log = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hv * @sizeOf(f32)), opts.storage_mode);
                    errdefer a_log.deinit();
                    var dt_bias = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hv * @sizeOf(f32)), opts.storage_mode);
                    errdefer dt_bias.deinit();
                    var norm_w = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(dv * @sizeOf(f32)), opts.storage_mode);
                    errdefer norm_w.deinit();
                    var mlp_gate = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_gate.deinit();
                    var mlp_up = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_up.deinit();
                    const mlp_down = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);

                    layers[li] = .{ .linear_attention = .{
                        .input_layernorm = in_norm,
                        .post_attention_layernorm = post_norm,
                        .in_proj_qkv = in_qkv,
                        .in_proj_z = in_z,
                        .in_proj_a = in_a,
                        .in_proj_b = in_b,
                        .out_proj = out_proj,
                        .conv1d = conv1d,
                        .a_log = a_log,
                        .dt_bias = dt_bias,
                        .norm_weight = norm_w,
                        .mlp_gate = mlp_gate,
                        .mlp_up = mlp_up,
                        .mlp_down = mlp_down,
                    } };
                },
                .full_attention => {
                    var q_proj = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, q_proj_out, d, opts.storage_mode);
                    errdefer q_proj.deinit();
                    var k_proj = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer k_proj.deinit();
                    var v_proj = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer v_proj.deinit();
                    var o_proj = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, d, q_dim, opts.storage_mode);
                    errdefer o_proj.deinit();
                    var q_norm = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer q_norm.deinit();
                    var k_norm = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer k_norm.deinit();
                    var mlp_gate = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_gate.deinit();
                    var mlp_up = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_up.deinit();
                    const mlp_down = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);

                    layers[li] = .{ .full_attention = .{
                        .input_layernorm = in_norm,
                        .post_attention_layernorm = post_norm,
                        .q_proj = q_proj,
                        .k_proj = k_proj,
                        .v_proj = v_proj,
                        .o_proj = o_proj,
                        .q_norm = q_norm,
                        .k_norm = k_norm,
                        .mlp_gate = mlp_gate,
                        .mlp_up = mlp_up,
                        .mlp_down = mlp_down,
                    } };
                },
            }
            built += 1;
        }

        break :blk Qwen38MetalWeights{
            .allocator = allocator,
            .config = cfg,
            .precision = .i8,
            .embed_is_f16 = embed_is_f16,
            .embed_tokens = embed_tokens,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
        };
    };
    errdefer weights.deinit();

    const cfg = &weights.config;
    const d = cfg.hidden_size;
    const ff = cfg.intermediate_size;
    const q_proj_out = cfg.qProjOutDim();
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const hd = cfg.head_dim;
    var nb: [80]u8 = undefined;

    // Optional Hybrid PHOTON coarse weights
    var coarse_weights: ?HybridCoarseMetalWeights = null;
    errdefer if (coarse_weights) |*c| c.deinit();
    if (opts.load_hybrid_coarse and reader.header.hasHybridCoarse()) {
        const exp_dim = hcfg.prefix_len * d;
        const idx_total = hcfg.indexer_heads * hcfg.indexer_dim;
        var converter_w = try reader.uploadLinearI8DirectToGpu(device, &stage, "coarse.converter_w", exp_dim, d, opts.storage_mode);
        errdefer converter_w.deinit();
        var converter_b = try reader.uploadTensorDirectToGpu(device, &stage, "coarse.converter_b", .f32, @intCast(exp_dim * @sizeOf(f32)), opts.storage_mode);
        errdefer converter_b.deinit();
        var enc_norm = try reader.uploadTensorDirectToGpu(device, &stage, "coarse.enc_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer enc_norm.deinit();
        var enc_proj = try reader.uploadLinearI8DirectToGpu(device, &stage, "coarse.enc_proj", d, d, opts.storage_mode);
        errdefer enc_proj.deinit();
        var idx_w_q = try reader.uploadTensorDirectToGpu(device, &stage, "coarse.idx_w_q", .f32, @intCast(idx_total * d * @sizeOf(f32)), opts.storage_mode);
        errdefer idx_w_q.deinit();
        var idx_w_k = try reader.uploadTensorDirectToGpu(device, &stage, "coarse.idx_w_k", .f32, @intCast(idx_total * d * @sizeOf(f32)), opts.storage_mode);
        errdefer idx_w_k.deinit();
        var idx_w_head = try reader.uploadTensorDirectToGpu(device, &stage, "coarse.idx_w_head", .f32, @intCast(hcfg.indexer_heads * @sizeOf(f32)), opts.storage_mode);
        errdefer idx_w_head.deinit();

        var enc_layers: []MetalFullAttnLayerWeights = &.{};
        var enc_alloc: ?std.mem.Allocator = null;
        if (opts.load_coarse_enc_layers and reader.findTensor("C0.in_norm") != null) {
            const n_c: usize = @intCast(reader.header.selected_coarse_count);
            if (n_c > 0) {
                enc_layers = try allocator.alloc(MetalFullAttnLayerWeights, n_c);
                enc_alloc = allocator;
                var c_built: usize = 0;
                errdefer {
                    for (enc_layers[0..c_built]) |*cl| cl.deinit();
                    allocator.free(enc_layers);
                }
                for (0..n_c) |ci| {
                    var c_in = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.in_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_in.deinit();
                    var c_post = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.post_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_post.deinit();
                    var c_q = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.q_proj", .{ci}) catch return error.CorruptTensorTable, q_proj_out, d, opts.storage_mode);
                    errdefer c_q.deinit();
                    var c_k = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.k_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer c_k.deinit();
                    var c_v = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.v_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer c_v.deinit();
                    var c_o = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.o_proj", .{ci}) catch return error.CorruptTensorTable, d, q_dim, opts.storage_mode);
                    errdefer c_o.deinit();
                    var c_qn = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.q_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_qn.deinit();
                    var c_kn = try reader.uploadTensorDirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.k_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_kn.deinit();
                    var c_mg = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.mlp_gate", .{ci}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer c_mg.deinit();
                    var c_mu = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.mlp_up", .{ci}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer c_mu.deinit();
                    const c_md = try reader.uploadLinearI8DirectToGpu(device, &stage, std.fmt.bufPrint(&nb, "C{d}.mlp_down", .{ci}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);
                    enc_layers[ci] = .{
                        .input_layernorm = c_in,
                        .post_attention_layernorm = c_post,
                        .q_proj = c_q,
                        .k_proj = c_k,
                        .v_proj = c_v,
                        .o_proj = c_o,
                        .q_norm = c_qn,
                        .k_norm = c_kn,
                        .mlp_gate = c_mg,
                        .mlp_up = c_mu,
                        .mlp_down = c_md,
                    };
                    c_built += 1;
                }
            }
        }

        coarse_weights = .{
            .allocator = enc_alloc,
            .converter_w = converter_w,
            .converter_b = converter_b,
            .enc_norm = enc_norm,
            .enc_proj = enc_proj,
            .idx_w_q = idx_w_q,
            .idx_w_k = idx_w_k,
            .idx_w_head = idx_w_head,
            .coarse_enc_layers = enc_layers,
        };
    }

    // Optional native MTP-1 drafter weights
    var mtp_weights: ?MtpMetalWeights = null;
    errdefer if (mtp_weights) |*m| m.deinit();
    if (opts.load_mtp and reader.header.hasMtp()) {
        var pre_emb = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.pre_fc_emb", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer pre_emb.deinit();
        var pre_hid = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.pre_fc_hid", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer pre_hid.deinit();
        var fc = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.fc", d, 2 * d, opts.storage_mode);
        errdefer fc.deinit();
        var norm = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer norm.deinit();

        var m_in = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.L0.in_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer m_in.deinit();
        var m_post = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.L0.post_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer m_post.deinit();
        var m_q = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.q_proj", q_proj_out, d, opts.storage_mode);
        errdefer m_q.deinit();
        var m_k = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.k_proj", kv_dim, d, opts.storage_mode);
        errdefer m_k.deinit();
        var m_v = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.v_proj", kv_dim, d, opts.storage_mode);
        errdefer m_v.deinit();
        var m_o = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.o_proj", d, q_dim, opts.storage_mode);
        errdefer m_o.deinit();
        var m_qn = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.L0.q_norm", .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
        errdefer m_qn.deinit();
        var m_kn = try reader.uploadTensorDirectToGpu(device, &stage, "mtp.L0.k_norm", .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
        errdefer m_kn.deinit();
        var m_mg = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.mlp_gate", ff, d, opts.storage_mode);
        errdefer m_mg.deinit();
        var m_mu = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.mlp_up", ff, d, opts.storage_mode);
        errdefer m_mu.deinit();
        const m_md = try reader.uploadLinearI8DirectToGpu(device, &stage, "mtp.L0.mlp_down", d, ff, opts.storage_mode);

        mtp_weights = .{
            .pre_fc_norm_embedding = pre_emb,
            .pre_fc_norm_hidden = pre_hid,
            .fc = fc,
            .norm = norm,
            .layer0 = .{
                .input_layernorm = m_in,
                .post_attention_layernorm = m_post,
                .q_proj = m_q,
                .k_proj = m_k,
                .v_proj = m_v,
                .o_proj = m_o,
                .q_norm = m_qn,
                .k_norm = m_kn,
                .mlp_gate = m_mg,
                .mlp_up = m_mu,
                .mlp_down = m_md,
            },
        };
    }

    return .{
        .allocator = allocator,
        .header = reader.header,
        .hcfg = hcfg,
        .weights = weights,
        .coarse_weights = coarse_weights,
        .mtp_weights = mtp_weights,
        .sha256 = reader.sha256,
        .file_bytes = reader.file_len,
    };
}
