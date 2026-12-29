const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const config_mod = @import("config.zig");
const hint8_mod = @import("hint8.zig");
const dflash2_mod = @import("dflash2.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Inkling2Config = config_mod.Inkling2Config;
const VisionConfig = config_mod.VisionConfig;
const DSparkConfig = config_mod.DSparkConfig;
const ExpertFormat = config_mod.ExpertFormat;
const DenseQuantMode = hint8_mod.DenseQuantMode;
const DFlash2Config = dflash2_mod.DFlash2Config;

pub const IK2_FORMAT_VERSION: u32 = model.FORMAT_VERSION;
pub const IK2_META_BYTES: usize = 512;
pub const IK2_HEADER_BYTES: usize = model.FIXED_HEADER_SIZE + IK2_META_BYTES; // 640
pub const IK2_ENTRY_BYTES: usize = 128;
pub const IK2_TRAILER_BYTES: usize = 32;
pub const IK2_TENSOR_ALIGN: u64 = model.PAYLOAD_ALIGNMENT_256; // 256
pub const IK2_SPEC_VERSION: []const u8 = "inkling2-loop-1";
pub const IK2_IO_CHUNK_BYTES: usize = 64 * 1024 * 1024;
pub const IK2_MAX_NAME_LEN: usize = 87;

// Per-architecture feature flags (lower 16 bits [0..15])
pub const FLAG_IK2_HINT8_PC: u32 = 1 << 0;
pub const FLAG_IK2_HINT8_B256: u32 = 1 << 1;
pub const FLAG_IK2_HAS_VISION: u32 = 1 << 2;
pub const FLAG_IK2_VISION_HINT8: u32 = 1 << 3;
pub const FLAG_IK2_HAS_DSPARK: u32 = 1 << 4;
pub const FLAG_IK2_DSPARK_HINT8: u32 = 1 << 5;
pub const FLAG_IK2_HAS_DFLASH2: u32 = 1 << 6;
pub const FLAG_IK2_DFLASH2_HINT8: u32 = 1 << 7;
pub const FLAG_IK2_EMBED_A8G64: u32 = 1 << 8;

// Shared upper-half RFRT v1 container flags (bits [16..30])
pub const FLAG_IK2_HYBRID_NATIVE_QUANT: u32 = model.FLAG_HYBRID_NATIVE_QUANT;
pub const FLAG_IK2_PAYLOAD_ALIGN_256: u32 = model.FLAG_PAYLOAD_ALIGN_256;

pub const IK2_KNOWN_FLAGS_MASK: u32 =
    FLAG_IK2_HINT8_PC |
    FLAG_IK2_HINT8_B256 |
    FLAG_IK2_HAS_VISION |
    FLAG_IK2_VISION_HINT8 |
    FLAG_IK2_HAS_DSPARK |
    FLAG_IK2_DSPARK_HINT8 |
    FLAG_IK2_HAS_DFLASH2 |
    FLAG_IK2_DFLASH2_HINT8 |
    FLAG_IK2_EMBED_A8G64 |
    FLAG_IK2_HYBRID_NATIVE_QUANT |
    FLAG_IK2_PAYLOAD_ALIGN_256;

pub const Inkling2IoError = error{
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
    MmapFailed,
    WriteError,
};

pub const Inkling2Residency = enum(u8) {
    gpu = 0,
    meta_blob = 1,

    pub fn fromTag(tag: u8) Inkling2IoError!Inkling2Residency {
        return switch (tag) {
            0 => .gpu,
            1 => .meta_blob,
            else => error.CorruptTensorTable,
        };
    }
};

pub const Inkling2TensorEntry = struct {
    name_buf: [IK2_MAX_NAME_LEN + 1]u8 = @splat(0),
    name_len: u8 = 0,
    dtype: model.TensorDtype,
    residency: Inkling2Residency = .gpu,
    rank: u8,
    dims: [4]u32,
    data_offset: u64,
    byte_len: u64,

    pub fn name(self: *const Inkling2TensorEntry) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn init(
        tensor_name: []const u8,
        dtype: model.TensorDtype,
        residency: Inkling2Residency,
        dims_slice: []const usize,
        data_offset: u64,
        byte_len: u64,
    ) Inkling2IoError!Inkling2TensorEntry {
        if (tensor_name.len == 0 or tensor_name.len > IK2_MAX_NAME_LEN) return error.CorruptTensorTable;
        if (dims_slice.len == 0 or dims_slice.len > 4) return error.CorruptTensorTable;
        var entry = Inkling2TensorEntry{
            .dtype = dtype,
            .residency = residency,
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
        const expected = dtype.tensorByteSize(dims_slice) catch return error.ByteSizeOverflow;
        if (expected != byte_len) return error.TensorShapeMismatch;
        return entry;
    }

    pub fn encode(self: *const Inkling2TensorEntry, out: *[IK2_ENTRY_BYTES]u8) void {
        @memset(out, 0);
        @memcpy(out[0..self.name_len], self.name_buf[0..self.name_len]);
        out[88] = @backingInt(self.dtype);
        out[89] = @backingInt(self.residency);
        out[90] = self.rank;
        out[91] = 0;
        for (0..4) |i| {
            std.mem.writeInt(u32, out[92 + i * 4 ..][0..4], self.dims[i], .little);
        }
        std.mem.writeInt(u64, out[112..120], self.data_offset, .little);
        std.mem.writeInt(u64, out[120..128], self.byte_len, .little);
    }

    pub fn decode(raw: *const [IK2_ENTRY_BYTES]u8) Inkling2IoError!Inkling2TensorEntry {
        const nlen = std.mem.indexOfScalar(u8, raw[0..88], 0) orelse 88;
        if (nlen == 0 or nlen > IK2_MAX_NAME_LEN) return error.CorruptTensorTable;
        const dtype = model.TensorDtype.fromTag(raw[88]) catch return error.CorruptTensorTable;
        const residency = try Inkling2Residency.fromTag(raw[89]);
        const rank = raw[90];
        if (rank == 0 or rank > 4) return error.CorruptTensorTable;
        var entry = Inkling2TensorEntry{
            .name_len = @intCast(nlen),
            .dtype = dtype,
            .residency = residency,
            .rank = rank,
            .dims = .{ 0, 0, 0, 0 },
            .data_offset = std.mem.readInt(u64, raw[112..120], .little),
            .byte_len = std.mem.readInt(u64, raw[120..128], .little),
        };
        @memcpy(entry.name_buf[0..nlen], raw[0..nlen]);
        var dims_usize: [4]usize = .{ 0, 0, 0, 0 };
        for (0..rank) |i| {
            const d = std.mem.readInt(u32, raw[92 + i * 4 ..][0..4], .little);
            entry.dims[i] = d;
            dims_usize[i] = d;
        }
        const expected = dtype.tensorByteSize(dims_usize[0..rank]) catch return error.ByteSizeOverflow;
        if (expected != entry.byte_len) return error.TensorShapeMismatch;
        return entry;
    }
};

pub fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn alignUp256(val: u64) Inkling2IoError!u64 {
    return model.alignUp256(val) catch return error.ByteSizeOverflow;
}

pub const Inkling2Header = struct {
    flags: u32,
    tensor_count: u64,
    table_offset: u64,
    data_offset: u64,
    file_size: u64,
    hint8_seed: u32,
    config: Inkling2Config,
    dflash2_config: ?DFlash2Config = null,

    pub fn quantMode(self: *const Inkling2Header) DenseQuantMode {
        if ((self.flags & FLAG_IK2_HINT8_PC) != 0) return .hint8_pc;
        if ((self.flags & FLAG_IK2_HINT8_B256) != 0) return .hint8_b256;
        return .bf16;
    }

    pub fn hasVision(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_HAS_VISION) != 0;
    }

    pub fn hasVisionHint8(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_VISION_HINT8) != 0;
    }

    pub fn hasDSpark(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_HAS_DSPARK) != 0;
    }

    pub fn hasDSparkHint8(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_DSPARK_HINT8) != 0;
    }

    pub fn hasDFlash2(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_HAS_DFLASH2) != 0;
    }

    pub fn hasDFlash2Hint8(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_DFLASH2_HINT8) != 0;
    }

    pub fn hasEmbedA8G64(self: *const Inkling2Header) bool {
        return (self.flags & FLAG_IK2_EMBED_A8G64) != 0;
    }

    pub fn payloadAlignment(self: *const Inkling2Header) u64 {
        return if ((self.flags & FLAG_IK2_PAYLOAD_ALIGN_256) != 0)
            model.PAYLOAD_ALIGNMENT_256
        else
            model.PAYLOAD_ALIGNMENT;
    }
};

pub fn encodeHeaderAndMeta(
    cfg: *const Inkling2Config,
    dflash2_cfg: ?*const DFlash2Config,
    flags: u32,
    hint8_seed: u32,
    tensor_count: u64,
    data_offset: u64,
    file_size: u64,
    out: *[IK2_HEADER_BYTES]u8,
) void {
    @memset(out, 0);
    // Fixed 128-byte RFRT v1 header
    @memcpy(out[0..4], &model.MAGIC);
    std.mem.writeInt(u32, out[4..8], IK2_FORMAT_VERSION, .little);
    std.mem.writeInt(u32, out[8..12], flags, .little);
    std.mem.writeInt(u32, out[12..16], IK2_HEADER_BYTES, .little);
    @memcpy(out[16 .. 16 + model.ARCH_TAG_INKLING2_LOOP.len], model.ARCH_TAG_INKLING2_LOOP);
    @memcpy(out[48 .. 48 + IK2_SPEC_VERSION.len], IK2_SPEC_VERSION);
    std.mem.writeInt(u64, out[64..72], tensor_count, .little);
    std.mem.writeInt(u64, out[72..80], IK2_HEADER_BYTES, .little);
    std.mem.writeInt(u64, out[80..88], data_offset, .little);
    std.mem.writeInt(u64, out[88..96], file_size, .little);

    // 512-byte Inkling-2 metadata block at [128..640]
    var m = out[128..640];
    std.mem.writeInt(u32, m[0..4], @intCast(cfg.vocab_size), .little);
    std.mem.writeInt(u32, m[4..8], @intCast(cfg.unpadded_vocab_size), .little);
    std.mem.writeInt(u32, m[8..12], @intCast(cfg.hidden_size), .little);
    std.mem.writeInt(u32, m[12..16], @intCast(cfg.num_hidden_layers), .little);
    std.mem.writeInt(u32, m[16..20], @intCast(cfg.num_attention_heads), .little);
    std.mem.writeInt(u32, m[20..24], @intCast(cfg.num_key_value_heads), .little);
    std.mem.writeInt(u32, m[24..28], @intCast(cfg.head_dim), .little);
    std.mem.writeInt(u32, m[28..32], @intCast(cfg.d_rel), .little);
    std.mem.writeInt(u32, m[32..36], @intCast(cfg.rel_extent), .little);
    std.mem.writeInt(u32, m[36..40], @intCast(cfg.sliding_window_size), .little);
    std.mem.writeInt(u32, m[40..44], @intCast(cfg.log_scaling_n_floor), .little);
    std.mem.writeInt(u32, m[44..48], @bitCast(cfg.log_scaling_alpha), .little);
    std.mem.writeInt(u32, m[48..52], @bitCast(cfg.rms_norm_eps), .little);
    std.mem.writeInt(u32, m[52..56], @intCast(cfg.sconv_kernel_size), .little);
    std.mem.writeInt(u32, m[56..60], @intCast(cfg.max_position_embeddings), .little);
    std.mem.writeInt(u32, m[60..64], @bitCast(cfg.qk_l2_clip_threshold), .little);
    std.mem.writeInt(u32, m[64..68], @bitCast(cfg.rel_l2_clip_threshold), .little);
    std.mem.writeInt(u32, m[68..72], @intCast(cfg.n_layers_per_attn_res_block), .little);
    m[72] = if (cfg.attn_res_normalize_values) 1 else 0;
    m[73] = if (cfg.use_value_norm_no_gamma) 1 else 0;
    std.mem.writeInt(u32, m[76..80], @bitCast(cfg.final_logit_softcapping), .little);
    std.mem.writeInt(u32, m[80..84], @intCast(cfg.n_routed_experts), .little);
    std.mem.writeInt(u32, m[84..88], @intCast(cfg.num_experts_per_tok), .little);
    std.mem.writeInt(u32, m[88..92], @intCast(cfg.moe_intermediate_size), .little);
    std.mem.writeInt(u32, m[92..96], @bitCast(cfg.mlp_gate_softcap), .little);
    std.mem.writeInt(u32, m[96..100], @bitCast(cfg.mlp_up_softcap), .little);
    std.mem.writeInt(u32, m[100..104], @bitCast(cfg.route_scale), .little);
    std.mem.writeInt(u32, m[104..108], @intCast(cfg.core_start), .little);
    std.mem.writeInt(u32, m[108..112], @intCast(cfg.core_end), .little);
    std.mem.writeInt(u32, m[112..116], @intCast(cfg.num_passes), .little);
    std.mem.writeInt(u32, m[116..120], @intCast(cfg.gate_rank), .little);
    std.mem.writeInt(u32, m[120..124], hint8_seed, .little);

    // Tokens [124..156]
    std.mem.writeInt(u32, m[124..128], cfg.eos_token_id, .little);
    std.mem.writeInt(u32, m[128..132], cfg.pad_token_id, .little);
    std.mem.writeInt(u32, m[132..136], cfg.image_token_id, .little);
    std.mem.writeInt(u32, m[136..140], @intCast(cfg.stop_token_count), .little);
    for (0..4) |i| {
        std.mem.writeInt(u32, m[140 + i * 4 ..][0..4], cfg.stop_token_ids[i], .little);
    }

    // Per-layer masks [160..232]
    var global_mask: u64 = 0;
    for (0..@min(cfg.num_hidden_layers, config_mod.MAX_PHYSICAL_LAYERS)) |li| {
        if (cfg.is_global[li]) global_mask |= (@as(u64, 1) << @intCast(li));
        m[168 + li] = @backingInt(cfg.expert_format[li]);
    }
    std.mem.writeInt(u64, m[160..168], global_mask, .little);

    // VisionConfig [232..288]
    if ((flags & FLAG_IK2_HAS_VISION) != 0) {
        const vc = cfg.vision;
        std.mem.writeInt(u32, m[232..236], @intCast(vc.text_hidden_size), .little);
        std.mem.writeInt(u32, m[236..240], @intCast(vc.temporal_patch_size), .little);
        std.mem.writeInt(u32, m[240..244], @intCast(vc.native_patch_size), .little);
        std.mem.writeInt(u32, m[244..248], @intCast(vc.adapter_merge_size), .little);
        std.mem.writeInt(u32, m[248..252], @intCast(vc.projection_hidden_dim), .little);
        m[252] = if (vc.projector_bias) 1 else 0;
        std.mem.writeInt(u32, m[256..260], @intCast(vc.hidden_size), .little);
        std.mem.writeInt(u32, m[260..264], @intCast(vc.num_hidden_layers), .little);
        std.mem.writeInt(u32, m[264..268], @intCast(vc.num_attention_heads), .little);
        std.mem.writeInt(u32, m[268..272], @intCast(vc.num_channels), .little);
        std.mem.writeInt(u32, m[272..276], @bitCast(vc.mlp_ratio), .little);
        std.mem.writeInt(u32, m[276..280], @intCast(vc.posemb_grid_size), .little);
        std.mem.writeInt(u32, m[280..284], @bitCast(vc.layer_norm_eps), .little);
        std.mem.writeInt(u32, m[284..288], @bitCast(vc.rope_theta), .little);
    }

    // DSparkConfig [288..376]
    if ((flags & FLAG_IK2_HAS_DSPARK) != 0) {
        const dc = cfg.dspark;
        std.mem.writeInt(u32, m[288..292], @intCast(dc.hidden_size), .little);
        std.mem.writeInt(u32, m[292..296], @intCast(dc.num_hidden_layers), .little);
        std.mem.writeInt(u32, m[296..300], @intCast(dc.num_attention_heads), .little);
        std.mem.writeInt(u32, m[300..304], @intCast(dc.num_key_value_heads), .little);
        std.mem.writeInt(u32, m[304..308], @intCast(dc.head_dim), .little);
        std.mem.writeInt(u32, m[308..312], @intCast(dc.intermediate_size), .little);
        std.mem.writeInt(u32, m[312..316], @intCast(dc.max_position_embeddings), .little);
        std.mem.writeInt(u32, m[316..320], @bitCast(dc.rms_norm_eps), .little);
        std.mem.writeInt(u32, m[320..324], @bitCast(dc.rope_theta), .little);
        std.mem.writeInt(u32, m[324..328], @intCast(dc.sliding_window_size), .little);
        var sl_mask: u32 = 0;
        for (0..@min(dc.num_hidden_layers, config_mod.MAX_DSPARK_LAYERS)) |i| {
            if (dc.is_sliding[i]) sl_mask |= (@as(u32, 1) << @intCast(i));
        }
        std.mem.writeInt(u32, m[328..332], sl_mask, .little);
        std.mem.writeInt(u32, m[332..336], @intCast(dc.block_size), .little);
        std.mem.writeInt(u32, m[336..340], @intCast(dc.markov_rank), .little);
        std.mem.writeInt(u32, m[340..344], @intCast(dc.tap_count), .little);
        for (0..config_mod.MAX_DSPARK_TAPS) |i| {
            std.mem.writeInt(u32, m[344 + i * 4 ..][0..4], @intCast(dc.target_layer_ids[i]), .little);
        }
    }

    // DFlash2Config [376..488]
    if ((flags & FLAG_IK2_HAS_DFLASH2) != 0) {
        if (dflash2_cfg) |df| {
            std.mem.writeInt(u32, m[376..380], @intCast(df.hidden_size), .little);
            std.mem.writeInt(u32, m[380..384], @intCast(df.num_hidden_layers), .little);
            std.mem.writeInt(u32, m[384..388], @intCast(df.num_attention_heads), .little);
            std.mem.writeInt(u32, m[388..392], @intCast(df.num_key_value_heads), .little);
            std.mem.writeInt(u32, m[392..396], @intCast(df.head_dim), .little);
            std.mem.writeInt(u32, m[396..400], @intCast(df.intermediate_size), .little);
            std.mem.writeInt(u32, m[400..404], @intCast(df.vocab_size), .little);
            std.mem.writeInt(u32, m[404..408], @intCast(df.max_position_embeddings), .little);
            std.mem.writeInt(u32, m[408..412], @bitCast(df.rms_norm_eps), .little);
            std.mem.writeInt(u32, m[412..416], @bitCast(df.rope_theta), .little);
            std.mem.writeInt(u32, m[416..420], @intCast(df.sliding_window), .little);
            m[420] = if (df.use_sliding_window) 1 else 0;
            m[421] = if (df.softcap_before_correction) 1 else 0;
            var df_sl_mask: u16 = 0;
            for (0..@min(df.num_hidden_layers, dflash2_mod.MAX_DFLASH2_LAYERS)) |i| {
                if (df.is_sliding[i]) df_sl_mask |= (@as(u16, 1) << @intCast(i));
            }
            std.mem.writeInt(u16, m[422..424], df_sl_mask, .little);
            std.mem.writeInt(u32, m[424..428], @intCast(df.block_size), .little);
            std.mem.writeInt(u32, m[428..432], @intCast(df.conv_group_size), .little);
            std.mem.writeInt(u32, m[432..436], @intCast(df.conv_kernel_size), .little);
            std.mem.writeInt(u32, m[436..440], @bitCast(df.final_logit_softcapping), .little);
            std.mem.writeInt(u32, m[440..444], df.mask_token_id, .little);
            std.mem.writeInt(u32, m[444..448], @intCast(df.selector_rank), .little);
            std.mem.writeInt(u32, m[448..452], @intCast(df.selector_top_k), .little);
            std.mem.writeInt(u32, m[452..456], @intCast(df.tap_count), .little);
            for (0..dflash2_mod.MAX_DFLASH2_TAPS) |i| {
                std.mem.writeInt(u32, m[456 + i * 4 ..][0..4], @intCast(df.target_layer_ids[i]), .little);
            }
        }
    }
}

pub fn decodeHeaderAndMeta(raw: *const [IK2_HEADER_BYTES]u8) Inkling2IoError!Inkling2Header {
    const kind = model.peekRfrtArchKind(raw[0..128]) catch |err| switch (err) {
        error.InvalidMagic, error.UnsupportedFormatGguf => return error.InvalidMagic,
        error.UnsupportedFormatVersion => return error.UnsupportedVersion,
        error.UnsupportedArchitecture => return error.UnsupportedArchitecture,
        else => return error.CorruptHeader,
    };
    if (kind != .inkling2_loop) return error.UnsupportedArchitecture;

    const flags = std.mem.readInt(u32, raw[8..12], .little);
    if ((flags & ~IK2_KNOWN_FLAGS_MASK) != 0) return error.UnsupportedFlags;
    if ((flags & FLAG_IK2_HINT8_PC) != 0 and (flags & FLAG_IK2_HINT8_B256) != 0) {
        return error.CorruptHeader;
    }
    const hdr_bytes = std.mem.readInt(u32, raw[12..16], .little);
    if (hdr_bytes != IK2_HEADER_BYTES) return error.CorruptHeader;

    const tensor_count = std.mem.readInt(u64, raw[64..72], .little);
    const table_offset = std.mem.readInt(u64, raw[72..80], .little);
    const data_offset = std.mem.readInt(u64, raw[80..88], .little);
    const file_size = std.mem.readInt(u64, raw[88..96], .little);
    if (table_offset != IK2_HEADER_BYTES or data_offset < table_offset) return error.CorruptHeader;

    const m = raw[128..640];
    const num_layers: usize = std.mem.readInt(u32, m[12..16], .little);
    if (num_layers == 0 or num_layers > config_mod.MAX_PHYSICAL_LAYERS) return error.CorruptHeader;

    var cfg = Inkling2Config{
        .vocab_size = std.mem.readInt(u32, m[0..4], .little),
        .unpadded_vocab_size = std.mem.readInt(u32, m[4..8], .little),
        .hidden_size = std.mem.readInt(u32, m[8..12], .little),
        .num_hidden_layers = num_layers,
        .num_attention_heads = std.mem.readInt(u32, m[16..20], .little),
        .num_key_value_heads = std.mem.readInt(u32, m[20..24], .little),
        .head_dim = std.mem.readInt(u32, m[24..28], .little),
        .d_rel = std.mem.readInt(u32, m[28..32], .little),
        .rel_extent = std.mem.readInt(u32, m[32..36], .little),
        .sliding_window_size = std.mem.readInt(u32, m[36..40], .little),
        .log_scaling_n_floor = std.mem.readInt(u32, m[40..44], .little),
        .log_scaling_alpha = @bitCast(std.mem.readInt(u32, m[44..48], .little)),
        .rms_norm_eps = @bitCast(std.mem.readInt(u32, m[48..52], .little)),
        .sconv_kernel_size = std.mem.readInt(u32, m[52..56], .little),
        .max_position_embeddings = std.mem.readInt(u32, m[56..60], .little),
        .qk_l2_clip_threshold = @bitCast(std.mem.readInt(u32, m[60..64], .little)),
        .rel_l2_clip_threshold = @bitCast(std.mem.readInt(u32, m[64..68], .little)),
        .n_layers_per_attn_res_block = std.mem.readInt(u32, m[68..72], .little),
        .attn_res_normalize_values = m[72] != 0,
        .use_value_norm_no_gamma = m[73] != 0,
        .final_logit_softcapping = @bitCast(std.mem.readInt(u32, m[76..80], .little)),
        .n_routed_experts = std.mem.readInt(u32, m[80..84], .little),
        .num_experts_per_tok = std.mem.readInt(u32, m[84..88], .little),
        .moe_intermediate_size = std.mem.readInt(u32, m[88..92], .little),
        .mlp_gate_softcap = @bitCast(std.mem.readInt(u32, m[92..96], .little)),
        .mlp_up_softcap = @bitCast(std.mem.readInt(u32, m[96..100], .little)),
        .route_scale = @bitCast(std.mem.readInt(u32, m[100..104], .little)),
        .core_start = std.mem.readInt(u32, m[104..108], .little),
        .core_end = std.mem.readInt(u32, m[108..112], .little),
        .num_passes = std.mem.readInt(u32, m[112..116], .little),
        .gate_rank = std.mem.readInt(u32, m[116..120], .little),
        .eos_token_id = std.mem.readInt(u32, m[124..128], .little),
        .pad_token_id = std.mem.readInt(u32, m[128..132], .little),
        .image_token_id = std.mem.readInt(u32, m[132..136], .little),
        .stop_token_count = @min(@as(usize, 4), std.mem.readInt(u32, m[136..140], .little)),
        .stop_token_ids = .{
            std.mem.readInt(u32, m[140..144], .little),
            std.mem.readInt(u32, m[144..148], .little),
            std.mem.readInt(u32, m[148..152], .little),
            std.mem.readInt(u32, m[152..156], .little),
        },
        .has_vision = (flags & FLAG_IK2_HAS_VISION) != 0,
        .has_dspark = (flags & FLAG_IK2_HAS_DSPARK) != 0,
    };
    const hint8_seed_raw = std.mem.readInt(u32, m[120..124], .little);
    const hint8_seed: u32 = if (hint8_seed_raw != 0) hint8_seed_raw else hint8_mod.HINT8_SEED;

    const global_mask = std.mem.readInt(u64, m[160..168], .little);
    @memset(&cfg.is_global, false);
    @memset(&cfg.expert_format, .nvfp4);
    for (0..num_layers) |li| {
        cfg.is_global[li] = ((global_mask >> @intCast(li)) & 1) != 0;
        cfg.expert_format[li] = switch (m[168 + li]) {
            0 => .nvfp4,
            1 => .mxfp8,
            2 => .bf16,
            else => return error.CorruptHeader,
        };
    }

    if (cfg.has_vision) {
        cfg.vision = VisionConfig{
            .text_hidden_size = std.mem.readInt(u32, m[232..236], .little),
            .temporal_patch_size = std.mem.readInt(u32, m[236..240], .little),
            .native_patch_size = std.mem.readInt(u32, m[240..244], .little),
            .adapter_merge_size = std.mem.readInt(u32, m[244..248], .little),
            .projection_hidden_dim = std.mem.readInt(u32, m[248..252], .little),
            .projector_bias = m[252] != 0,
            .hidden_size = std.mem.readInt(u32, m[256..260], .little),
            .num_hidden_layers = std.mem.readInt(u32, m[260..264], .little),
            .num_attention_heads = std.mem.readInt(u32, m[264..268], .little),
            .num_channels = std.mem.readInt(u32, m[268..272], .little),
            .mlp_ratio = @bitCast(std.mem.readInt(u32, m[272..276], .little)),
            .posemb_grid_size = std.mem.readInt(u32, m[276..280], .little),
            .layer_norm_eps = @bitCast(std.mem.readInt(u32, m[280..284], .little)),
            .rope_theta = @bitCast(std.mem.readInt(u32, m[284..288], .little)),
        };
    }

    if (cfg.has_dspark) {
        var ds = DSparkConfig{
            .hidden_size = std.mem.readInt(u32, m[288..292], .little),
            .num_hidden_layers = std.mem.readInt(u32, m[292..296], .little),
            .num_attention_heads = std.mem.readInt(u32, m[296..300], .little),
            .num_key_value_heads = std.mem.readInt(u32, m[300..304], .little),
            .head_dim = std.mem.readInt(u32, m[304..308], .little),
            .intermediate_size = std.mem.readInt(u32, m[308..312], .little),
            .max_position_embeddings = std.mem.readInt(u32, m[312..316], .little),
            .rms_norm_eps = @bitCast(std.mem.readInt(u32, m[316..320], .little)),
            .rope_theta = @bitCast(std.mem.readInt(u32, m[320..324], .little)),
            .sliding_window_size = std.mem.readInt(u32, m[324..328], .little),
            .block_size = std.mem.readInt(u32, m[332..336], .little),
            .markov_rank = std.mem.readInt(u32, m[336..340], .little),
            .tap_count = std.mem.readInt(u32, m[340..344], .little),
        };
        const sl_mask = std.mem.readInt(u32, m[328..332], .little);
        @memset(&ds.is_sliding, false);
        for (0..@min(ds.num_hidden_layers, config_mod.MAX_DSPARK_LAYERS)) |i| {
            ds.is_sliding[i] = ((sl_mask >> @intCast(i)) & 1) != 0;
        }
        for (0..config_mod.MAX_DSPARK_TAPS) |i| {
            ds.target_layer_ids[i] = std.mem.readInt(u32, m[344 + i * 4 ..][0..4], .little);
        }
        cfg.dspark = ds;
    }

    cfg.validate() catch return error.CorruptHeader;

    var dflash2_cfg: ?DFlash2Config = null;
    if ((flags & FLAG_IK2_HAS_DFLASH2) != 0) {
        var df = DFlash2Config{
            .hidden_size = std.mem.readInt(u32, m[376..380], .little),
            .num_hidden_layers = std.mem.readInt(u32, m[380..384], .little),
            .num_attention_heads = std.mem.readInt(u32, m[384..388], .little),
            .num_key_value_heads = std.mem.readInt(u32, m[388..392], .little),
            .head_dim = std.mem.readInt(u32, m[392..396], .little),
            .intermediate_size = std.mem.readInt(u32, m[396..400], .little),
            .vocab_size = std.mem.readInt(u32, m[400..404], .little),
            .max_position_embeddings = std.mem.readInt(u32, m[404..408], .little),
            .rms_norm_eps = @bitCast(std.mem.readInt(u32, m[408..412], .little)),
            .rope_theta = @bitCast(std.mem.readInt(u32, m[412..416], .little)),
            .sliding_window = std.mem.readInt(u32, m[416..420], .little),
            .use_sliding_window = m[420] != 0,
            .softcap_before_correction = m[421] != 0,
            .block_size = std.mem.readInt(u32, m[424..428], .little),
            .conv_group_size = std.mem.readInt(u32, m[428..432], .little),
            .conv_kernel_size = std.mem.readInt(u32, m[432..436], .little),
            .final_logit_softcapping = @bitCast(std.mem.readInt(u32, m[436..440], .little)),
            .mask_token_id = std.mem.readInt(u32, m[440..444], .little),
            .selector_rank = std.mem.readInt(u32, m[444..448], .little),
            .selector_top_k = std.mem.readInt(u32, m[448..452], .little),
            .tap_count = std.mem.readInt(u32, m[452..456], .little),
        };
        const df_sl_mask = std.mem.readInt(u16, m[422..424], .little);
        @memset(&df.is_sliding, false);
        for (0..@min(df.num_hidden_layers, dflash2_mod.MAX_DFLASH2_LAYERS)) |i| {
            df.is_sliding[i] = ((df_sl_mask >> @intCast(i)) & 1) != 0;
        }
        for (0..dflash2_mod.MAX_DFLASH2_TAPS) |i| {
            df.target_layer_ids[i] = std.mem.readInt(u32, m[456 + i * 4 ..][0..4], .little);
        }
        df.validate(cfg.totalVisits()) catch return error.CorruptHeader;
        dflash2_cfg = df;
    }

    return .{
        .flags = flags,
        .tensor_count = tensor_count,
        .table_offset = table_offset,
        .data_offset = data_offset,
        .file_size = file_size,
        .hint8_seed = hint8_seed,
        .config = cfg,
        .dflash2_config = dflash2_cfg,
    };
}

pub fn readExactAt(file: *Io.File, io: Io, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const take = @min(dst.len - done, IK2_IO_CHUNK_BYTES);
        const n = try file.readPositionalAll(io, dst[done .. done + take], offset + done);
        if (n < take) return error.TruncatedFile;
        done += n;
    }
}

pub fn writeExactAt(file: *Io.File, io: Io, offset: u64, src: []const u8) !void {
    var done: usize = 0;
    while (done < src.len) {
        const take = @min(src.len - done, IK2_IO_CHUNK_BYTES);
        try file.writePositionalAll(io, src[done .. done + take], offset + done);
        done += take;
    }
}

/// Zero-copy `mmap`-capable reader for a self-contained Inkling-2-Mini `RFRT v1`
/// (`arch_tag = "inkling2-loop"`) checkpoint file.
pub const Inkling2RfrtFile = struct {
    allocator: std.mem.Allocator,
    io: Io,
    file: Io.File,
    mapped: ?[]align(std.heap.page_size_min) u8 = null,
    header: Inkling2Header,
    entries: []Inkling2TensorEntry,
    name_to_idx: std.StringHashMap(usize),
    trailer_sha256: [IK2_TRAILER_BYTES]u8,

    pub fn open(
        allocator: std.mem.Allocator,
        dir: Io.Dir,
        io: Io,
        path: []const u8,
        verify_checksum: bool,
    ) !Inkling2RfrtFile {
        var file = try dir.openFile(io, path, .{});
        errdefer file.close(io);

        if (comptime builtin.os.tag == .macos) {
            const F_RDAHEAD: c_int = 45;
            _ = std.c.fcntl(file.handle, F_RDAHEAD, @as(c_int, 1));
        }

        const st = try file.stat(io);
        const actual_size: u64 = st.size;
        if (actual_size < IK2_HEADER_BYTES + IK2_TRAILER_BYTES) return error.TruncatedFile;

        var raw_hdr: [IK2_HEADER_BYTES]u8 = undefined;
        try readExactAt(&file, io, 0, &raw_hdr);
        const header = try decodeHeaderAndMeta(&raw_hdr);

        if (header.file_size != actual_size) return error.TruncatedFile;
        const table_bytes = std.math.mul(u64, header.tensor_count, IK2_ENTRY_BYTES) catch return error.ByteSizeOverflow;
        const table_end = std.math.add(u64, header.table_offset, table_bytes) catch return error.ByteSizeOverflow;
        if (table_end > header.data_offset or header.data_offset > actual_size - IK2_TRAILER_BYTES) {
            return error.CorruptHeader;
        }

        const raw_table = try allocator.alloc(u8, @intCast(table_bytes));
        defer allocator.free(raw_table);
        try readExactAt(&file, io, header.table_offset, raw_table);

        var trailer: [IK2_TRAILER_BYTES]u8 = undefined;
        try readExactAt(&file, io, actual_size - IK2_TRAILER_BYTES, &trailer);

        if (verify_checksum) {
            var hasher = Sha256.init(.{});
            hasher.update(&raw_hdr);
            hasher.update(raw_table);
            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            if (!std.mem.eql(u8, &digest, &trailer)) return error.ChecksumMismatch;
        }

        const align_req = header.payloadAlignment();
        const n_entries: usize = @intCast(header.tensor_count);
        const entries = try allocator.alloc(Inkling2TensorEntry, n_entries);
        errdefer allocator.free(entries);

        var name_to_idx = std.StringHashMap(usize).init(allocator);
        errdefer name_to_idx.deinit();
        try name_to_idx.ensureTotalCapacity(@intCast(n_entries));

        for (0..n_entries) |i| {
            const slice: *const [IK2_ENTRY_BYTES]u8 = raw_table[i * IK2_ENTRY_BYTES ..][0..IK2_ENTRY_BYTES];
            entries[i] = try Inkling2TensorEntry.decode(slice);
            const end_off = std.math.add(u64, entries[i].data_offset, entries[i].byte_len) catch return error.ByteSizeOverflow;
            if (entries[i].data_offset < header.data_offset or end_off > actual_size - IK2_TRAILER_BYTES) {
                return error.CorruptTensorTable;
            }
            if ((entries[i].data_offset % align_req) != 0) return error.CorruptTensorTable;
            const gop = try name_to_idx.getOrPut(entries[i].name());
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = i;
        }

        // Map entire file read-only (`MAP_PRIVATE`, `PROT_READ`) for zero-copy Metal `allocSharedNoCopy`.
        var mapped: ?[]align(std.heap.page_size_min) u8 = null;
        if (comptime builtin.os.tag == .macos or builtin.os.tag == .linux) {
            if (std.math.cast(usize, actual_size)) |map_len| {
                if (std.posix.mmap(
                    null,
                    map_len,
                    .{ .READ = true },
                    .{ .TYPE = .PRIVATE },
                    file.handle,
                    0,
                )) |m| {
                    mapped = m;
                } else |_| {}
            }
        }

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .mapped = mapped,
            .header = header,
            .entries = entries,
            .name_to_idx = name_to_idx,
            .trailer_sha256 = trailer,
        };
    }

    pub fn close(self: *Inkling2RfrtFile) void {
        if (self.mapped) |m| {
            std.posix.munmap(m);
            self.mapped = null;
        }
        self.file.close(self.io);
        self.name_to_idx.deinit();
        self.allocator.free(self.entries);
    }

    pub fn mmapSlice(self: *const Inkling2RfrtFile) ?[]align(std.heap.page_size_min) u8 {
        return self.mapped;
    }

    pub fn adviseDontNeedRange(self: *const Inkling2RfrtFile, start: usize, end: usize) void {
        const m = self.mapped orelse return;
        hint8_mod.adviseDontNeedRange(m, start, end);
    }

    pub fn find(self: *const Inkling2RfrtFile, name: []const u8) ?*const Inkling2TensorEntry {
        const idx = self.name_to_idx.get(name) orelse return null;
        return &self.entries[idx];
    }

    pub fn require(self: *const Inkling2RfrtFile, name: []const u8) Inkling2IoError!*const Inkling2TensorEntry {
        return self.find(name) orelse error.MissingTensor;
    }

    pub fn entryBytes(self: *const Inkling2RfrtFile, entry: *const Inkling2TensorEntry) ?[]const u8 {
        const m = self.mapped orelse return null;
        const start: usize = @intCast(entry.data_offset);
        const len: usize = @intCast(entry.byte_len);
        if (start + len > m.len) return null;
        return m[start .. start + len];
    }

    pub fn readEntryInto(self: *Inkling2RfrtFile, entry: *const Inkling2TensorEntry, dst: []u8) !void {
        if (dst.len != entry.byte_len) return error.TensorShapeMismatch;
        if (self.entryBytes(entry)) |slice| {
            @memcpy(dst, slice);
            return;
        }
        try readExactAt(&self.file, self.io, entry.data_offset, dst);
    }

    pub fn copyEntryAsF32(self: *Inkling2RfrtFile, entry: *const Inkling2TensorEntry, dst_f32: []f32) !void {
        const raw_bytes: []const u8 = if (self.entryBytes(entry)) |s|
            s
        else blk: {
            const tmp = try self.allocator.alloc(u8, @intCast(entry.byte_len));
            errdefer self.allocator.free(tmp);
            try readExactAt(&self.file, self.io, entry.data_offset, tmp);
            break :blk tmp;
        };
        defer if (self.entryBytes(entry) == null) self.allocator.free(raw_bytes);

        switch (entry.dtype) {
            .f32 => {
                if (raw_bytes.len != dst_f32.len * 4) return error.TensorShapeMismatch;
                @memcpy(std.mem.sliceAsBytes(dst_f32), raw_bytes);
            },
            .bf16 => {
                if (raw_bytes.len != dst_f32.len * 2) return error.TensorShapeMismatch;
                for (0..dst_f32.len) |i| {
                    const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                    dst_f32[i] = (core.Bf16{ .bits = bits }).toF32();
                }
            },
            .f16 => {
                if (raw_bytes.len != dst_f32.len * 2) return error.TensorShapeMismatch;
                for (0..dst_f32.len) |i| {
                    const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                    dst_f32[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            else => return error.TensorDTypeMismatch,
        }
    }
};
