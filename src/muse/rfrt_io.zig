const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const model = @import("../model/mod.zig");
const config_mod = @import("config.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const MuseConfig = config_mod.MuseConfig;
const MuseVisionConfig = config_mod.MuseVisionConfig;
const LayerType = config_mod.LayerType;
const VisionLayerType = config_mod.VisionLayerType;
const MuseHostWeights = config_mod.MuseHostWeights;
const Hint8HostMatrix = config_mod.Hint8HostMatrix;
const AffineG64HostMatrix = config_mod.AffineG64HostMatrix;
const MAX_VISION_LAYERS = config_mod.MAX_VISION_LAYERS;

pub const MG_FORMAT_VERSION: u32 = model.FORMAT_VERSION;
pub const MG_META_BYTES: usize = 512;
pub const MG_HEADER_BYTES: usize = model.FIXED_HEADER_SIZE + MG_META_BYTES; // 640
pub const MG_ENTRY_BYTES: usize = 128;
pub const MG_TRAILER_BYTES: usize = 32;
pub const MG_TENSOR_ALIGN: u64 = 64;
pub const MG_SPEC_VERSION: []const u8 = "muse-glimmer-15";
pub const MG_IO_CHUNK_BYTES: usize = 64 * 1024 * 1024;
pub const MG_MAX_NAME_LEN: usize = 87;

pub const FLAG_MG_HINT8_PC: u32 = 1 << 0;
pub const FLAG_MG_HAS_VISION: u32 = 1 << 1;
pub const FLAG_MG_HAS_DFLASH2: u32 = 1 << 2;
pub const FLAG_MG_TIED_EMBEDDINGS: u32 = 1 << 3;
pub const FLAG_MG_EMBED_AFFINE_U8: u32 = 1 << 4;
pub const MG_KNOWN_FLAGS_MASK: u32 =
    FLAG_MG_HINT8_PC |
    FLAG_MG_HAS_VISION |
    FLAG_MG_HAS_DFLASH2 |
    FLAG_MG_TIED_EMBEDDINGS |
    FLAG_MG_EMBED_AFFINE_U8;

pub const MuseIoError = error{
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    UnsupportedArchitecture,
    TruncatedFile,
    CorruptHeader,
    CorruptTensorTable,
    DuplicateTensorName,
    MissingTensor,
    TensorShapeMismatch,
    TensorDTypeMismatch,
    ChecksumMismatch,
    ByteSizeOverflow,
    WriteError,
};

pub const MuseDType = enum(u8) {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
    u8 = 3,
    i8 = 4,

    pub fn tensorByteLen(self: MuseDType, numel: u64) MuseIoError!u64 {
        return switch (self) {
            .f32 => std.math.mul(u64, numel, 4) catch return error.ByteSizeOverflow,
            .f16, .bf16 => std.math.mul(u64, numel, 2) catch return error.ByteSizeOverflow,
            .u8, .i8 => numel,
        };
    }

    pub fn fromTag(tag: u8) MuseIoError!MuseDType {
        return switch (tag) {
            0 => .f32,
            1 => .f16,
            2 => .bf16,
            3 => .u8,
            4 => .i8,
            else => error.CorruptTensorTable,
        };
    }
};

pub const MuseTensorEntry = struct {
    name_buf: [MG_MAX_NAME_LEN + 1]u8 = @splat(0),
    name_len: u8 = 0,
    dtype: MuseDType,
    rank: u8,
    dims: [4]u32,
    data_offset: u64,
    byte_len: u64,

    pub fn name(self: *const MuseTensorEntry) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn init(
        tensor_name: []const u8,
        dtype: MuseDType,
        dims_slice: []const usize,
        data_offset: u64,
        byte_len: u64,
    ) MuseIoError!MuseTensorEntry {
        if (tensor_name.len == 0 or tensor_name.len > MG_MAX_NAME_LEN) return error.CorruptTensorTable;
        if (dims_slice.len == 0 or dims_slice.len > 4) return error.CorruptTensorTable;
        var entry = MuseTensorEntry{
            .dtype = dtype,
            .rank = @intCast(dims_slice.len),
            .dims = .{ 0, 0, 0, 0 },
            .data_offset = data_offset,
            .byte_len = byte_len,
        };
        @memcpy(entry.name_buf[0..tensor_name.len], tensor_name);
        entry.name_len = @intCast(tensor_name.len);
        for (dims_slice, 0..) |d, i| {
            entry.dims[i] = std.math.cast(u32, d) orelse return error.ByteSizeOverflow;
        }
        return entry;
    }

    pub fn encode(self: *const MuseTensorEntry, out: *[MG_ENTRY_BYTES]u8) void {
        @memset(out, 0);
        @memcpy(out[0..self.name_len], self.name_buf[0..self.name_len]);
        out[88] = @intFromEnum(self.dtype);
        out[89] = 0; // gpu residency
        out[90] = self.rank;
        out[91] = 0;
        for (0..4) |i| {
            std.mem.writeInt(u32, out[92 + i * 4 ..][0..4], self.dims[i], .little);
        }
        std.mem.writeInt(u64, out[112..120], self.data_offset, .little);
        std.mem.writeInt(u64, out[120..128], self.byte_len, .little);
    }

    pub fn decode(raw: *const [MG_ENTRY_BYTES]u8) MuseIoError!MuseTensorEntry {
        const nlen = std.mem.indexOfScalar(u8, raw[0..88], 0) orelse 88;
        if (nlen == 0 or nlen > MG_MAX_NAME_LEN) return error.CorruptTensorTable;
        const dtype = try MuseDType.fromTag(raw[88]);
        const rank = raw[90];
        if (rank == 0 or rank > 4) return error.CorruptTensorTable;
        var entry = MuseTensorEntry{
            .name_len = @intCast(nlen),
            .dtype = dtype,
            .rank = rank,
            .dims = .{ 0, 0, 0, 0 },
            .data_offset = std.mem.readInt(u64, raw[112..120], .little),
            .byte_len = std.mem.readInt(u64, raw[120..128], .little),
        };
        @memcpy(entry.name_buf[0..nlen], raw[0..nlen]);
        var numel: u64 = 1;
        for (0..rank) |i| {
            const d = std.mem.readInt(u32, raw[92 + i * 4 ..][0..4], .little);
            entry.dims[i] = d;
            numel = std.math.mul(u64, numel, d) catch return error.ByteSizeOverflow;
        }
        const expected = try dtype.tensorByteLen(numel);
        if (expected != entry.byte_len) return error.TensorShapeMismatch;
        return entry;
    }
};

pub fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn encodeHeaderAndMeta(
    cfg: *const MuseConfig,
    flags: u32,
    tensor_count: u64,
    data_offset: u64,
    file_size: u64,
    out: *[MG_HEADER_BYTES]u8,
) void {
    @memset(out, 0);
    // Fixed 128-byte RFRT v1 header
    @memcpy(out[0..4], &model.MAGIC);
    std.mem.writeInt(u32, out[4..8], MG_FORMAT_VERSION, .little);
    std.mem.writeInt(u32, out[8..12], flags, .little);
    std.mem.writeInt(u32, out[12..16], MG_HEADER_BYTES, .little);
    @memcpy(out[16 .. 16 + model.ARCH_TAG_MUSE_GLIMMER.len], model.ARCH_TAG_MUSE_GLIMMER);
    @memcpy(out[48 .. 48 + MG_SPEC_VERSION.len], MG_SPEC_VERSION);
    std.mem.writeInt(u64, out[64..72], tensor_count, .little);
    std.mem.writeInt(u64, out[72..80], MG_HEADER_BYTES, .little);
    std.mem.writeInt(u64, out[80..88], data_offset, .little);
    std.mem.writeInt(u64, out[88..96], file_size, .little);

    // 512-byte Muse Glimmer metadata block at [128..640]
    var m = out[128..640];
    std.mem.writeInt(u32, m[0..4], @intCast(cfg.vocab_size), .little);
    std.mem.writeInt(u32, m[4..8], @intCast(cfg.hidden_size), .little);
    std.mem.writeInt(u32, m[8..12], @intCast(cfg.intermediate_size), .little);
    std.mem.writeInt(u32, m[12..16], @intCast(cfg.num_hidden_layers), .little);
    std.mem.writeInt(u32, m[16..20], @intCast(cfg.num_attention_heads), .little);
    std.mem.writeInt(u32, m[20..24], @intCast(cfg.num_key_value_heads), .little);
    std.mem.writeInt(u32, m[24..28], @intCast(cfg.head_dim), .little);
    std.mem.writeInt(u32, m[28..32], @intCast(cfg.sliding_window), .little);
    std.mem.writeInt(u32, m[32..36], @bitCast(cfg.rms_norm_eps), .little);
    std.mem.writeInt(u32, m[36..40], @bitCast(cfg.post_norm_eps), .little);
    std.mem.writeInt(u32, m[40..44], @bitCast(cfg.qk_scale_factor), .little);
    std.mem.writeInt(u32, m[44..48], @bitCast(cfg.output_multiplier), .little);
    std.mem.writeInt(u32, m[48..52], @bitCast(cfg.final_logit_softcapping), .little);
    std.mem.writeInt(u32, m[52..56], @bitCast(cfg.rope_theta), .little);
    std.mem.writeInt(u32, m[56..60], @intCast(cfg.max_position_embeddings), .little);
    std.mem.writeInt(u32, m[60..64], cfg.bos_token_id, .little);
    std.mem.writeInt(u32, m[64..68], cfg.eos_token_id, .little);
    std.mem.writeInt(u32, m[68..72], cfg.pad_token_id, .little);
    std.mem.writeInt(u32, m[72..76], @intCast(cfg.stop_token_count), .little);
    for (0..4) |i| {
        std.mem.writeInt(u32, m[76 + i * 4 ..][0..4], cfg.stop_token_ids[i], .little);
    }
    // [92..108]: image/video token IDs
    std.mem.writeInt(u32, m[92..96], cfg.image_token_id, .little);
    std.mem.writeInt(u32, m[96..100], cfg.video_token_id, .little);
    std.mem.writeInt(u32, m[100..104], cfg.image_start_token_id, .little);
    std.mem.writeInt(u32, m[104..108], cfg.image_end_token_id, .little);

    // [108..236]: per-layer bitmasks (up to 128 layers: bit=1 means full_attention, bit=1 in rope mask means uses RoPE)
    var full_mask_lo: u64 = 0;
    var full_mask_hi: u64 = 0;
    var rope_mask_lo: u64 = 0;
    var rope_mask_hi: u64 = 0;
    for (0..cfg.num_hidden_layers) |li| {
        if (li < 64) {
            if (cfg.layer_types[li] == .full_attention) full_mask_lo |= (@as(u64, 1) << @intCast(li));
            if (cfg.layer_rope_theta[li] > 0.0) rope_mask_lo |= (@as(u64, 1) << @intCast(li));
        } else if (li < 128) {
            if (cfg.layer_types[li] == .full_attention) full_mask_hi |= (@as(u64, 1) << @intCast(li - 64));
            if (cfg.layer_rope_theta[li] > 0.0) rope_mask_hi |= (@as(u64, 1) << @intCast(li - 64));
        }
    }
    std.mem.writeInt(u64, m[112..120], full_mask_lo, .little);
    std.mem.writeInt(u64, m[120..128], full_mask_hi, .little);
    std.mem.writeInt(u64, m[128..136], rope_mask_lo, .little);
    std.mem.writeInt(u64, m[136..144], rope_mask_hi, .little);

    // [160..288]: Vision metadata (128 bytes)
    if (cfg.has_vision) {
        const vc = cfg.vision_config;
        std.mem.writeInt(u32, m[160..164], @intCast(vc.hidden_size), .little);
        std.mem.writeInt(u32, m[164..168], @intCast(vc.intermediate_size), .little);
        std.mem.writeInt(u32, m[168..172], @intCast(vc.num_attention_heads), .little);
        std.mem.writeInt(u32, m[172..176], @intCast(vc.num_hidden_layers), .little);
        std.mem.writeInt(u32, m[176..180], @bitCast(vc.layer_norm_eps), .little);
        std.mem.writeInt(u32, m[180..184], @intCast(vc.patch_size), .little);
        std.mem.writeInt(u32, m[184..188], @intCast(vc.patch_temporal), .little);
        std.mem.writeInt(u32, m[188..192], @intCast(vc.merge_size), .little);
        std.mem.writeInt(u32, m[192..196], @intCast(vc.pos_emb_height), .little);
        std.mem.writeInt(u32, m[196..200], @intCast(vc.pos_emb_width), .little);
        std.mem.writeInt(u32, m[200..204], @intCast(vc.max_position_embeddings), .little);
        std.mem.writeInt(u32, m[204..208], @bitCast(vc.rope_theta), .little);
        std.mem.writeInt(u32, m[208..212], @intCast(vc.out_hidden_size), .little);
        std.mem.writeInt(u32, m[212..216], @intCast(vc.projector_hidden_size), .little);
        std.mem.writeInt(u32, m[216..220], @intCast(vc.max_image_tokens), .little);
        m[220] = if (vc.use_ij_pos_encoding) 1 else 0;
        var vis_full_mask: u64 = 0;
        for (0..@min(vc.num_hidden_layers, MAX_VISION_LAYERS)) |vli| {
            if (vc.layer_types[vli] == .full_attention) {
                vis_full_mask |= (@as(u64, 1) << @intCast(vli));
            }
        }
        std.mem.writeInt(u64, m[224..232], vis_full_mask, .little);
    }
}

pub const MuseHeader = struct {
    flags: u32,
    tensor_count: u64,
    table_offset: u64,
    data_offset: u64,
    file_size: u64,
    config: MuseConfig,

    pub fn deinit(self: *MuseHeader) void {
        self.config.deinit();
    }

    pub fn hasVision(self: *const MuseHeader) bool {
        return (self.flags & FLAG_MG_HAS_VISION) != 0;
    }

    pub fn hasDFlash2(self: *const MuseHeader) bool {
        return (self.flags & FLAG_MG_HAS_DFLASH2) != 0;
    }

    pub fn isHint8Pc(self: *const MuseHeader) bool {
        return (self.flags & FLAG_MG_HINT8_PC) != 0;
    }
};

pub fn decodeHeaderAndMeta(allocator: std.mem.Allocator, raw: *const [MG_HEADER_BYTES]u8) (MuseIoError || std.mem.Allocator.Error)!MuseHeader {
    if (!std.mem.eql(u8, raw[0..4], &model.MAGIC)) return error.InvalidMagic;
    const version = std.mem.readInt(u32, raw[4..8], .little);
    if (version != MG_FORMAT_VERSION) return error.UnsupportedVersion;
    const flags = std.mem.readInt(u32, raw[8..12], .little);
    if ((flags & ~MG_KNOWN_FLAGS_MASK) != 0) return error.UnsupportedFlags;
    const hdr_size = std.mem.readInt(u32, raw[12..16], .little);
    if (hdr_size != MG_HEADER_BYTES) return error.CorruptHeader;

    const arch_field = raw[16..48];
    const arch_end = std.mem.indexOfScalar(u8, arch_field, 0) orelse arch_field.len;
    if (!std.mem.eql(u8, arch_field[0..arch_end], model.ARCH_TAG_MUSE_GLIMMER)) return error.UnsupportedArchitecture;

    const tensor_count = std.mem.readInt(u64, raw[64..72], .little);
    const table_offset = std.mem.readInt(u64, raw[72..80], .little);
    const data_offset = std.mem.readInt(u64, raw[80..88], .little);
    const file_size = std.mem.readInt(u64, raw[88..96], .little);
    if (table_offset != MG_HEADER_BYTES) return error.CorruptHeader;

    const m = raw[128..640];
    const num_layers: usize = std.mem.readInt(u32, m[12..16], .little);
    if (num_layers == 0 or num_layers > 128) return error.CorruptHeader;

    const rope_theta: f32 = @bitCast(std.mem.readInt(u32, m[52..56], .little));
    const full_mask_lo = std.mem.readInt(u64, m[112..120], .little);
    const full_mask_hi = std.mem.readInt(u64, m[120..128], .little);
    const rope_mask_lo = std.mem.readInt(u64, m[128..136], .little);
    const rope_mask_hi = std.mem.readInt(u64, m[136..144], .little);

    const layer_types = try allocator.alloc(LayerType, num_layers);
    errdefer allocator.free(layer_types);
    const layer_rope_theta = try allocator.alloc(f32, num_layers);
    errdefer allocator.free(layer_rope_theta);

    for (0..num_layers) |li| {
        const is_full = if (li < 64)
            ((full_mask_lo >> @intCast(li)) & 1) != 0
        else
            ((full_mask_hi >> @intCast(li - 64)) & 1) != 0;
        const has_rope = if (li < 64)
            ((rope_mask_lo >> @intCast(li)) & 1) != 0
        else
            ((rope_mask_hi >> @intCast(li - 64)) & 1) != 0;
        layer_types[li] = if (is_full) .full_attention else .sliding_attention;
        layer_rope_theta[li] = if (has_rope) rope_theta else 0.0;
    }

    var cfg = MuseConfig{
        .allocator = allocator,
        .vocab_size = std.mem.readInt(u32, m[0..4], .little),
        .hidden_size = std.mem.readInt(u32, m[4..8], .little),
        .intermediate_size = std.mem.readInt(u32, m[8..12], .little),
        .num_hidden_layers = num_layers,
        .num_attention_heads = std.mem.readInt(u32, m[16..20], .little),
        .num_key_value_heads = std.mem.readInt(u32, m[20..24], .little),
        .head_dim = std.mem.readInt(u32, m[24..28], .little),
        .sliding_window = std.mem.readInt(u32, m[28..32], .little),
        .rms_norm_eps = @bitCast(std.mem.readInt(u32, m[32..36], .little)),
        .post_norm_eps = @bitCast(std.mem.readInt(u32, m[36..40], .little)),
        .qk_scale_factor = @bitCast(std.mem.readInt(u32, m[40..44], .little)),
        .output_multiplier = @bitCast(std.mem.readInt(u32, m[44..48], .little)),
        .final_logit_softcapping = @bitCast(std.mem.readInt(u32, m[48..52], .little)),
        .rope_theta = rope_theta,
        .max_position_embeddings = std.mem.readInt(u32, m[56..60], .little),
        .bos_token_id = std.mem.readInt(u32, m[60..64], .little),
        .eos_token_id = std.mem.readInt(u32, m[64..68], .little),
        .pad_token_id = std.mem.readInt(u32, m[68..72], .little),
        .stop_token_count = std.mem.readInt(u32, m[72..76], .little),
        .stop_token_ids = .{
            std.mem.readInt(u32, m[76..80], .little),
            std.mem.readInt(u32, m[80..84], .little),
            std.mem.readInt(u32, m[84..88], .little),
            std.mem.readInt(u32, m[88..92], .little),
        },
        .image_token_id = std.mem.readInt(u32, m[92..96], .little),
        .video_token_id = std.mem.readInt(u32, m[96..100], .little),
        .image_start_token_id = std.mem.readInt(u32, m[100..104], .little),
        .image_end_token_id = std.mem.readInt(u32, m[104..108], .little),
        .tie_word_embeddings = (flags & FLAG_MG_TIED_EMBEDDINGS) != 0,
        .has_vision = (flags & FLAG_MG_HAS_VISION) != 0,
        .has_dflash2 = (flags & FLAG_MG_HAS_DFLASH2) != 0,
        .layer_types = layer_types,
        .layer_rope_theta = layer_rope_theta,
    };

    if (cfg.has_vision) {
        var vc = MuseVisionConfig{
            .hidden_size = std.mem.readInt(u32, m[160..164], .little),
            .intermediate_size = std.mem.readInt(u32, m[164..168], .little),
            .num_attention_heads = std.mem.readInt(u32, m[168..172], .little),
            .num_hidden_layers = std.mem.readInt(u32, m[172..176], .little),
            .layer_norm_eps = @bitCast(std.mem.readInt(u32, m[176..180], .little)),
            .patch_size = std.mem.readInt(u32, m[180..184], .little),
            .patch_temporal = std.mem.readInt(u32, m[184..188], .little),
            .merge_size = std.mem.readInt(u32, m[188..192], .little),
            .pos_emb_height = std.mem.readInt(u32, m[192..196], .little),
            .pos_emb_width = std.mem.readInt(u32, m[196..200], .little),
            .max_position_embeddings = std.mem.readInt(u32, m[200..204], .little),
            .rope_theta = @bitCast(std.mem.readInt(u32, m[204..208], .little)),
            .out_hidden_size = std.mem.readInt(u32, m[208..212], .little),
            .projector_hidden_size = std.mem.readInt(u32, m[212..216], .little),
            .max_image_tokens = std.mem.readInt(u32, m[216..220], .little),
            .use_ij_pos_encoding = m[220] != 0,
        };
        const vis_full_mask = std.mem.readInt(u64, m[224..232], .little);
        for (0..MAX_VISION_LAYERS) |vli| {
            vc.layer_types[vli] = if (((vis_full_mask >> @intCast(vli)) & 1) != 0) .full_attention else .window_attention;
        }
        cfg.vision_config = vc;
    }

    cfg.validate() catch return error.CorruptHeader;

    return .{
        .flags = flags,
        .tensor_count = tensor_count,
        .table_offset = table_offset,
        .data_offset = data_offset,
        .file_size = file_size,
        .config = cfg,
    };
}

pub fn readExactAt(file: *Io.File, io: Io, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const take = @min(dst.len - done, MG_IO_CHUNK_BYTES);
        const n = try file.readPositionalAll(io, dst[done .. done + take], offset + done);
        if (n < take) return error.TruncatedFile;
        done += n;
    }
}

pub fn writeExactAt(file: *Io.File, io: Io, offset: u64, src: []const u8) !void {
    var done: usize = 0;
    while (done < src.len) {
        const take = @min(src.len - done, MG_IO_CHUNK_BYTES);
        try file.writePositionalAll(io, src[done .. done + take], offset + done);
        done += take;
    }
}

/// Open reader for a Muse Glimmer 1.5 `RFRT v1` (`arch_tag = "muse-glimmer"`) checkpoint.
/// Compatible with `qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt` (`header.hasDFlash2()`,
/// `entries`, `require()`, `readEntryInto()`).
pub const MuseRfrtFile = struct {
    allocator: std.mem.Allocator,
    io: Io,
    file: Io.File,
    header: MuseHeader,
    entries: []MuseTensorEntry,
    name_to_idx: std.StringHashMap(usize),
    trailer_sha256: [MG_TRAILER_BYTES]u8,

    pub fn open(
        allocator: std.mem.Allocator,
        dir: Io.Dir,
        io: Io,
        path: []const u8,
        verify_checksum: bool,
    ) !MuseRfrtFile {
        var file = try dir.openFile(io, path, .{});
        errdefer file.close(io);

        if (comptime builtin.os.tag == .macos) {
            const F_RDAHEAD: c_int = 45;
            _ = std.c.fcntl(file.handle, F_RDAHEAD, @as(c_int, 1));
        }

        const st = try file.stat(io);
        const actual_size: u64 = st.size;
        if (actual_size < MG_HEADER_BYTES + MG_TRAILER_BYTES) return error.TruncatedFile;

        var raw_hdr: [MG_HEADER_BYTES]u8 = undefined;
        try readExactAt(&file, io, 0, &raw_hdr);
        var header = try decodeHeaderAndMeta(allocator, &raw_hdr);
        errdefer header.deinit();

        if (header.file_size != actual_size) return error.TruncatedFile;
        const table_bytes = std.math.mul(u64, header.tensor_count, MG_ENTRY_BYTES) catch return error.ByteSizeOverflow;
        const table_end = std.math.add(u64, header.table_offset, table_bytes) catch return error.ByteSizeOverflow;
        if (table_end > header.data_offset or header.data_offset > actual_size - MG_TRAILER_BYTES) {
            return error.CorruptHeader;
        }

        if (comptime builtin.os.tag == .macos) {
            const data_span = (actual_size - MG_TRAILER_BYTES) - header.data_offset;
            if (data_span >= 4 * 1024 * 1024) {
                const F_RDADVISE: c_int = 44;
                const Radvisory = extern struct {
                    ra_offset: i64,
                    ra_count: c_int,
                };
                const advise_bytes: usize = @intCast(@min(data_span, @as(u64, 256 * 1024 * 1024)));
                var ra = Radvisory{
                    .ra_offset = @intCast(header.data_offset),
                    .ra_count = @intCast(advise_bytes),
                };
                _ = std.c.fcntl(file.handle, F_RDADVISE, &ra);
            }
        }

        const raw_table = try allocator.alloc(u8, @intCast(table_bytes));
        defer allocator.free(raw_table);
        try readExactAt(&file, io, header.table_offset, raw_table);

        var trailer: [MG_TRAILER_BYTES]u8 = undefined;
        try readExactAt(&file, io, actual_size - MG_TRAILER_BYTES, &trailer);

        if (verify_checksum) {
            var hasher = Sha256.init(.{});
            hasher.update(&raw_hdr);
            hasher.update(raw_table);
            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            if (!std.mem.eql(u8, &digest, &trailer)) return error.ChecksumMismatch;
        }

        const n_entries: usize = @intCast(header.tensor_count);
        const entries = try allocator.alloc(MuseTensorEntry, n_entries);
        errdefer allocator.free(entries);

        var name_to_idx = std.StringHashMap(usize).init(allocator);
        errdefer name_to_idx.deinit();
        try name_to_idx.ensureTotalCapacity(@intCast(n_entries));

        for (0..n_entries) |i| {
            const slice: *const [MG_ENTRY_BYTES]u8 = raw_table[i * MG_ENTRY_BYTES ..][0..MG_ENTRY_BYTES];
            entries[i] = try MuseTensorEntry.decode(slice);
            const end_off = std.math.add(u64, entries[i].data_offset, entries[i].byte_len) catch return error.ByteSizeOverflow;
            if (entries[i].data_offset < header.data_offset or end_off > actual_size - MG_TRAILER_BYTES) {
                return error.CorruptTensorTable;
            }
            if ((entries[i].data_offset % MG_TENSOR_ALIGN) != 0) return error.CorruptTensorTable;
            const gop = try name_to_idx.getOrPut(entries[i].name());
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = i;
        }

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .header = header,
            .entries = entries,
            .name_to_idx = name_to_idx,
            .trailer_sha256 = trailer,
        };
    }

    pub fn close(self: *MuseRfrtFile) void {
        self.file.close(self.io);
        self.name_to_idx.deinit();
        self.allocator.free(self.entries);
        self.header.deinit();
    }

    pub fn find(self: *const MuseRfrtFile, name: []const u8) ?*const MuseTensorEntry {
        const idx = self.name_to_idx.get(name) orelse return null;
        return &self.entries[idx];
    }

    pub fn require(self: *const MuseRfrtFile, name: []const u8) MuseIoError!*const MuseTensorEntry {
        return self.find(name) orelse error.MissingTensor;
    }

    pub fn readEntryInto(self: *MuseRfrtFile, entry: *const MuseTensorEntry, dst: []u8) !void {
        if (dst.len != entry.byte_len) return error.TensorShapeMismatch;
        try readExactAt(&self.file, self.io, entry.data_offset, dst);
    }

    pub fn readF32Alloc(self: *MuseRfrtFile, name: []const u8, expected_elems: usize) ![]f32 {
        const e = try self.require(name);
        if (e.dtype != .f32) return error.TensorDTypeMismatch;
        if (e.byte_len != expected_elems * @sizeOf(f32)) return error.TensorShapeMismatch;
        const buf = try self.allocator.alloc(f32, expected_elems);
        errdefer self.allocator.free(buf);
        try self.readEntryInto(e, std.mem.sliceAsBytes(buf));
        return buf;
    }

    pub fn readF16Alloc(self: *MuseRfrtFile, name: []const u8, expected_elems: usize) ![]f16 {
        const e = try self.require(name);
        if (e.dtype != .f16) return error.TensorDTypeMismatch;
        if (e.byte_len != expected_elems * @sizeOf(f16)) return error.TensorShapeMismatch;
        const buf = try self.allocator.alloc(f16, expected_elems);
        errdefer self.allocator.free(buf);
        try self.readEntryInto(e, std.mem.sliceAsBytes(buf));
        return buf;
    }

    pub fn readHint8Alloc(self: *MuseRfrtFile, base_name: []const u8, rows: usize, cols: usize) !Hint8HostMatrix {
        var name_buf: [128]u8 = undefined;
        const w_name = std.fmt.bufPrint(&name_buf, "{s}.weight", .{base_name}) catch return error.CorruptTensorTable;
        const we = try self.require(w_name);
        if (we.dtype != .i8 or we.byte_len != rows * cols) return error.TensorShapeMismatch;

        var s_buf: [128]u8 = undefined;
        const s_name = std.fmt.bufPrint(&s_buf, "{s}.scales", .{base_name}) catch return error.CorruptTensorTable;
        const se = try self.require(s_name);
        if (se.dtype != .f32 or se.byte_len != rows * @sizeOf(f32)) return error.TensorShapeMismatch;

        const w = try self.allocator.alloc(i8, rows * cols);
        errdefer self.allocator.free(w);
        const s = try self.allocator.alloc(f32, rows);
        errdefer self.allocator.free(s);
        try self.readEntryInto(we, std.mem.sliceAsBytes(w));
        try self.readEntryInto(se, std.mem.sliceAsBytes(s));
        return .{ .rows = rows, .cols = cols, .weight = w, .scales = s };
    }

    pub fn readAffineG64Alloc(self: *MuseRfrtFile, base_name: []const u8, rows: usize, cols: usize) !AffineG64HostMatrix {
        const groups = cols / config_mod.AFFINE_GROUP_SIZE;
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        const we = try self.require(std.fmt.bufPrint(&b0, "{s}.weight", .{base_name}) catch return error.CorruptTensorTable);
        const se = try self.require(std.fmt.bufPrint(&b1, "{s}.scales", .{base_name}) catch return error.CorruptTensorTable);
        const be = try self.require(std.fmt.bufPrint(&b2, "{s}.biases", .{base_name}) catch return error.CorruptTensorTable);
        if (we.dtype != .u8 or se.dtype != .bf16 or be.dtype != .bf16) return error.TensorDTypeMismatch;
        if (we.byte_len != rows * cols or se.byte_len != rows * groups * 2 or be.byte_len != rows * groups * 2) {
            return error.TensorShapeMismatch;
        }
        const w = try self.allocator.alloc(u8, rows * cols);
        errdefer self.allocator.free(w);
        const s = try self.allocator.alloc(u16, rows * groups);
        errdefer self.allocator.free(s);
        const b = try self.allocator.alloc(u16, rows * groups);
        errdefer self.allocator.free(b);
        try self.readEntryInto(we, w);
        try self.readEntryInto(se, std.mem.sliceAsBytes(s));
        try self.readEntryInto(be, std.mem.sliceAsBytes(b));
        return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .biases = b };
    }

    pub fn loadHostWeights(self: *MuseRfrtFile, allocator: std.mem.Allocator) !MuseHostWeights {
        var cfg = try self.header.config.clone(allocator);
        errdefer cfg.deinit();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        var embed = try self.readAffineG64Alloc("model.language_model.embed_tokens", cfg.vocab_size, d);
        errdefer embed.deinit(allocator);
        const final_norm = try self.readF32Alloc("model.language_model.norm.weight", d);
        errdefer allocator.free(final_norm);
        var lm_head = try self.readHint8Alloc("lm_head", cfg.vocab_size, d);
        errdefer lm_head.deinit(allocator);

        const layers = try allocator.alloc(config_mod.MuseHostLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        var nb: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const in_ln = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, d);
            errdefer allocator.free(in_ln);
            const post_attn_ln = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, d);
            errdefer allocator.free(post_attn_ln);
            const pre_ffn_ln = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}) catch unreachable, d);
            errdefer allocator.free(pre_ffn_ln);
            const post_ffn_ln = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}) catch unreachable, d);
            errdefer allocator.free(post_ffn_ln);

            var qp = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{li}) catch unreachable, q_dim, d);
            errdefer qp.deinit(allocator);
            var kp = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{li}) catch unreachable, kv_dim, d);
            errdefer kp.deinit(allocator);
            var vp = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{li}) catch unreachable, kv_dim, d);
            errdefer vp.deinit(allocator);
            var gp = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.gate_proj", .{li}) catch unreachable, q_dim, d);
            errdefer gp.deinit(allocator);
            var op = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{li}) catch unreachable, d, q_dim);
            errdefer op.deinit(allocator);

            var mgp = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{li}) catch unreachable, ff, d);
            errdefer mgp.deinit(allocator);
            var mup = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{li}) catch unreachable, ff, d);
            errdefer mup.deinit(allocator);
            var mdp = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{li}) catch unreachable, d, ff);
            errdefer mdp.deinit(allocator);

            layers[li] = .{
                .input_layernorm = in_ln,
                .post_attention_layernorm = post_attn_ln,
                .pre_feedforward_layernorm = pre_ffn_ln,
                .post_feedforward_layernorm = post_ffn_ln,
                .q_proj = qp,
                .k_proj = kp,
                .v_proj = vp,
                .gate_proj = gp,
                .o_proj = op,
                .mlp_gate_proj = mgp,
                .mlp_up_proj = mup,
                .mlp_down_proj = mdp,
            };
            built += 1;
        }

        var vision_opt: ?config_mod.MuseVisionHostWeights = null;
        errdefer if (vision_opt) |*v| v.deinit(allocator);
        if (cfg.has_vision) {
            const vc = cfg.vision_config;
            const dv = vc.hidden_size;
            const dff_v = vc.intermediate_size;
            const pe = try self.readF16Alloc("model.vision_tower.patch_embedder.patch_embedding.weight", dv * vc.patchInputDim());
            errdefer allocator.free(pe);
            const pos_tab = try self.readF16Alloc("model.vision_tower.patch_embedder.position_embedding_table.weight", vc.max_position_embeddings * dv);
            errdefer allocator.free(pos_tab);
            const ln_pre_w = try self.readF32Alloc("model.vision_tower.ln_pre.weight", dv);
            errdefer allocator.free(ln_pre_w);
            const ln_pre_b = try self.readF32Alloc("model.vision_tower.ln_pre.bias", dv);
            errdefer allocator.free(ln_pre_b);
            const ln_post_w = try self.readF32Alloc("model.vision_tower.ln_post.weight", dv);
            errdefer allocator.free(ln_post_w);
            const ln_post_b = try self.readF32Alloc("model.vision_tower.ln_post.bias", dv);
            errdefer allocator.free(ln_post_b);

            const vlayers = try allocator.alloc(config_mod.MuseVisionHostLayerWeights, vc.num_hidden_layers);
            var vbuilt: usize = 0;
            errdefer {
                for (vlayers[0..vbuilt]) |*vl| vl.deinit(allocator);
                allocator.free(vlayers);
            }
            for (0..vc.num_hidden_layers) |vli| {
                const n1w = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.weight", .{vli}) catch unreachable, dv);
                errdefer allocator.free(n1w);
                const n1b = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(n1b);
                const n2w = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.weight", .{vli}) catch unreachable, dv);
                errdefer allocator.free(n2w);
                const n2b = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(n2b);
                var vq = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj", .{vli}) catch unreachable, dv, dv);
                errdefer vq.deinit(allocator);
                const vqb = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(vqb);
                var vk = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj", .{vli}) catch unreachable, dv, dv);
                errdefer vk.deinit(allocator);
                const vkb = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(vkb);
                var vv = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj", .{vli}) catch unreachable, dv, dv);
                errdefer vv.deinit(allocator);
                const vvb = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(vvb);
                var vo = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj", .{vli}) catch unreachable, dv, dv);
                errdefer vo.deinit(allocator);
                const vob = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(vob);
                var vfc1 = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1", .{vli}) catch unreachable, dff_v, dv);
                errdefer vfc1.deinit(allocator);
                const vfc1b = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{vli}) catch unreachable, dff_v);
                errdefer allocator.free(vfc1b);
                var vfc2 = try self.readHint8Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2", .{vli}) catch unreachable, dv, dff_v);
                errdefer vfc2.deinit(allocator);
                const vfc2b = try self.readF32Alloc(std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{vli}) catch unreachable, dv);
                errdefer allocator.free(vfc2b);

                vlayers[vli] = .{
                    .norm1_w = n1w,
                    .norm1_b = n1b,
                    .norm2_w = n2w,
                    .norm2_b = n2b,
                    .q_proj = vq,
                    .q_bias = vqb,
                    .k_proj = vk,
                    .k_bias = vkb,
                    .v_proj = vv,
                    .v_bias = vvb,
                    .o_proj = vo,
                    .o_bias = vob,
                    .fc1 = vfc1,
                    .fc1_bias = vfc1b,
                    .fc2 = vfc2,
                    .fc2_bias = vfc2b,
                };
                vbuilt += 1;
            }

            var afc1 = try self.readHint8Alloc("model.vision_adapter.fc1", vc.projector_hidden_size, vc.out_hidden_size);
            errdefer afc1.deinit(allocator);
            var afc2 = try self.readHint8Alloc("model.vision_adapter.fc2", vc.projector_hidden_size, vc.projector_hidden_size);
            errdefer afc2.deinit(allocator);
            var vproj = try self.readHint8Alloc("model.vision_projection", d, vc.projector_hidden_size);
            errdefer vproj.deinit(allocator);

            vision_opt = .{
                .patch_embedding = pe,
                .position_embedding_table = pos_tab,
                .ln_pre_w = ln_pre_w,
                .ln_pre_b = ln_pre_b,
                .ln_post_w = ln_post_w,
                .ln_post_b = ln_post_b,
                .layers = vlayers,
                .adapter_fc1 = afc1,
                .adapter_fc2 = afc2,
                .vision_projection = vproj,
            };
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .vision = vision_opt,
        };
    }
};

const WritePlanItem = struct {
    entry: MuseTensorEntry,
    bytes: []const u8,
};

/// Writes an in-memory `MuseHostWeights` (for synthetic tests / oracle roundtrips) to an `RFRT v1` file.
pub fn writeHostWeightsToRfrt(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    out_path: []const u8,
    weights: *const MuseHostWeights,
) !void {
    const cfg = &weights.config;
    var items: std.ArrayList(WritePlanItem) = .empty;
    defer items.deinit(allocator);

    const add = struct {
        fn push(list: *std.ArrayList(WritePlanItem), alloc: std.mem.Allocator, name: []const u8, dtype: MuseDType, dims: []const usize, bytes: []const u8) !void {
            const entry = try MuseTensorEntry.init(name, dtype, dims, 0, bytes.len);
            try list.append(alloc, .{ .entry = entry, .bytes = bytes });
        }
        fn pushHint8(list: *std.ArrayList(WritePlanItem), alloc: std.mem.Allocator, base: []const u8, mat: *const Hint8HostMatrix) !void {
            var b0: [128]u8 = undefined;
            var b1: [128]u8 = undefined;
            try push(list, alloc, std.fmt.bufPrint(&b0, "{s}.weight", .{base}) catch unreachable, .i8, &.{ mat.rows, mat.cols }, std.mem.sliceAsBytes(mat.weight));
            try push(list, alloc, std.fmt.bufPrint(&b1, "{s}.scales", .{base}) catch unreachable, .f32, &.{mat.rows}, std.mem.sliceAsBytes(mat.scales));
        }
    };

    const groups = cfg.hidden_size / config_mod.AFFINE_GROUP_SIZE;
    try add.push(&items, allocator, "model.language_model.embed_tokens.weight", .u8, &.{ cfg.vocab_size, cfg.hidden_size }, weights.embed_tokens.weight);
    try add.push(&items, allocator, "model.language_model.embed_tokens.scales", .bf16, &.{ cfg.vocab_size, groups }, std.mem.sliceAsBytes(weights.embed_tokens.scales));
    try add.push(&items, allocator, "model.language_model.embed_tokens.biases", .bf16, &.{ cfg.vocab_size, groups }, std.mem.sliceAsBytes(weights.embed_tokens.biases));
    try add.push(&items, allocator, "model.language_model.norm.weight", .f32, &.{cfg.hidden_size}, std.mem.sliceAsBytes(weights.final_norm));
    try add.pushHint8(&items, allocator, "lm_head", &weights.lm_head);

    var nb: [128]u8 = undefined;
    for (weights.layers, 0..) |*l, li| {
        try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, .f32, &.{cfg.hidden_size}, std.mem.sliceAsBytes(l.input_layernorm));
        try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, .f32, &.{cfg.hidden_size}, std.mem.sliceAsBytes(l.post_attention_layernorm));
        try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}) catch unreachable, .f32, &.{cfg.hidden_size}, std.mem.sliceAsBytes(l.pre_feedforward_layernorm));
        try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}) catch unreachable, .f32, &.{cfg.hidden_size}, std.mem.sliceAsBytes(l.post_feedforward_layernorm));
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj", .{li}) catch unreachable, &l.q_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj", .{li}) catch unreachable, &l.k_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj", .{li}) catch unreachable, &l.v_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.gate_proj", .{li}) catch unreachable, &l.gate_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{li}) catch unreachable, &l.o_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj", .{li}) catch unreachable, &l.mlp_gate_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj", .{li}) catch unreachable, &l.mlp_up_proj);
        try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj", .{li}) catch unreachable, &l.mlp_down_proj);
    }

    if (weights.vision) |*v| {
        const vc = cfg.vision_config;
        const dv = vc.hidden_size;
        try add.push(&items, allocator, "model.vision_tower.patch_embedder.patch_embedding.weight", .f16, &.{ dv, vc.patchInputDim() }, std.mem.sliceAsBytes(v.patch_embedding));
        try add.push(&items, allocator, "model.vision_tower.patch_embedder.position_embedding_table.weight", .f16, &.{ vc.max_position_embeddings, dv }, std.mem.sliceAsBytes(v.position_embedding_table));
        try add.push(&items, allocator, "model.vision_tower.ln_pre.weight", .f32, &.{dv}, std.mem.sliceAsBytes(v.ln_pre_w));
        try add.push(&items, allocator, "model.vision_tower.ln_pre.bias", .f32, &.{dv}, std.mem.sliceAsBytes(v.ln_pre_b));
        try add.push(&items, allocator, "model.vision_tower.ln_post.weight", .f32, &.{dv}, std.mem.sliceAsBytes(v.ln_post_w));
        try add.push(&items, allocator, "model.vision_tower.ln_post.bias", .f32, &.{dv}, std.mem.sliceAsBytes(v.ln_post_b));
        for (v.layers, 0..) |*vl, vli| {
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.weight", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.norm1_w));
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.norm1_b));
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.weight", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.norm2_w));
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.norm2_b));
            try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj", .{vli}) catch unreachable, &vl.q_proj);
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.q_bias));
            try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj", .{vli}) catch unreachable, &vl.k_proj);
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.k_bias));
            try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj", .{vli}) catch unreachable, &vl.v_proj);
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.v_bias));
            try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj", .{vli}) catch unreachable, &vl.o_proj);
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.o_bias));
            try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1", .{vli}) catch unreachable, &vl.fc1);
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{vli}) catch unreachable, .f32, &.{vc.intermediate_size}, std.mem.sliceAsBytes(vl.fc1_bias));
            try add.pushHint8(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2", .{vli}) catch unreachable, &vl.fc2);
            try add.push(&items, allocator, std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{vli}) catch unreachable, .f32, &.{dv}, std.mem.sliceAsBytes(vl.fc2_bias));
        }
        try add.pushHint8(&items, allocator, "model.vision_adapter.fc1", &v.adapter_fc1);
        try add.pushHint8(&items, allocator, "model.vision_adapter.fc2", &v.adapter_fc2);
        try add.pushHint8(&items, allocator, "model.vision_projection", &v.vision_projection);
    }

    const table_bytes = items.items.len * MG_ENTRY_BYTES;
    const data_offset = alignUp(MG_HEADER_BYTES + table_bytes, MG_TENSOR_ALIGN);
    var cur_off = data_offset;
    for (items.items) |*it| {
        cur_off = alignUp(cur_off, MG_TENSOR_ALIGN);
        it.entry.data_offset = cur_off;
        cur_off += it.entry.byte_len;
    }
    const payload_end = alignUp(cur_off, MG_TENSOR_ALIGN);
    const file_size = payload_end + MG_TRAILER_BYTES;

    var flags: u32 = FLAG_MG_HINT8_PC | FLAG_MG_EMBED_AFFINE_U8;
    if (cfg.has_vision and weights.vision != null) flags |= FLAG_MG_HAS_VISION;
    if (cfg.has_dflash2) flags |= FLAG_MG_HAS_DFLASH2;
    if (cfg.tie_word_embeddings) flags |= FLAG_MG_TIED_EMBEDDINGS;

    var raw_hdr: [MG_HEADER_BYTES]u8 = undefined;
    encodeHeaderAndMeta(cfg, flags, items.items.len, data_offset, file_size, &raw_hdr);

    const raw_table = try allocator.alloc(u8, table_bytes);
    defer allocator.free(raw_table);
    for (items.items, 0..) |*it, i| {
        it.entry.encode(raw_table[i * MG_ENTRY_BYTES ..][0..MG_ENTRY_BYTES]);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&raw_hdr);
    hasher.update(raw_table);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);

    var out_file = try dir.createFile(io, out_path, .{ .truncate = true });
    defer out_file.close(io);
    try writeExactAt(&out_file, io, 0, &raw_hdr);
    try writeExactAt(&out_file, io, MG_HEADER_BYTES, raw_table);
    for (items.items) |*it| {
        try writeExactAt(&out_file, io, it.entry.data_offset, it.bytes);
    }
    try writeExactAt(&out_file, io, payload_end, &digest);
}
