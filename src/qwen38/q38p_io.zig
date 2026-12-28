const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const gdn_metal = @import("gdn_metal.zig");
const hybrid_photon = @import("hybrid_photon.zig");
const vision_mod = @import("vision.zig");
const dflash2 = @import("dflash2.zig");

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
const StackedHint8Bank = gdn_metal.StackedHint8Bank;
const Hint8LayerBanks = gdn_metal.Hint8LayerBanks;
const MetalW8A8LayerWeights = gdn_metal.MetalW8A8LayerWeights;
const Qwen38W8A8PrefillWeights = gdn_metal.Qwen38W8A8PrefillWeights;
const MetalW8A8HadamardMatrix = metal.int8_kernels.MetalW8A8HadamardMatrix;
const Qwen38HybridPhotonConfig = hybrid_photon.Qwen38HybridPhotonConfig;
const HybridCoarseHostWeights = hybrid_photon.HybridCoarseHostWeights;
const HybridCoarseMetalWeights = hybrid_photon.HybridCoarseMetalWeights;

pub const Q38P_FORMAT_VERSION: u32 = model.FORMAT_VERSION;
pub const Q38P_ALIGN: u64 = 64;
pub const Q38P_META_BYTES: usize = 512;
pub const Q38P_HEADER_BYTES: usize = model.FIXED_HEADER_SIZE + Q38P_META_BYTES; // 128 + 512 = 640
pub const Q38P_SPEC_VERSION: []const u8 = "qwen38-photon-1";
pub const Q38P_ENTRY_BYTES: usize = 128;
pub const Q38P_TRAILER_BYTES: usize = 32;
pub const Q38P_IO_CHUNK_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (> 2 GiB safe on Darwin)
const Q38P_PARALLEL_SPLIT_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;
const Q38P_PARALLEL_READ_SPLIT_BYTES: usize = 32 * 1024 * 1024;
const Q38P_MAX_READ_WORKERS: usize = 8;
const HINT8_SLICE_ALIGN_BYTES: usize = 256;

pub const FLAG_Q38P_SYNTHETIC_FIXTURE: u32 = 1 << 0;
pub const FLAG_Q38P_HAS_MTP: u32 = 1 << 1;
pub const FLAG_Q38P_HAS_HYBRID_COARSE: u32 = 1 << 2;
pub const FLAG_Q38P_EMBED_F16: u32 = 1 << 3;
pub const FLAG_Q38P_TIED_EMBEDDINGS: u32 = 1 << 4;
pub const FLAG_Q38P_HAS_HINT8_WEIGHTS: u32 = model.FLAG_HAS_HINT8_WEIGHTS; // 1 << 5
pub const FLAG_Q38P_HAS_VISION: u32 = 1 << 6;
pub const FLAG_Q38P_HAS_DRAFTER: u32 = 1 << 7;
pub const Q38P_KNOWN_FLAGS_MASK: u32 =
    FLAG_Q38P_SYNTHETIC_FIXTURE |
    FLAG_Q38P_HAS_MTP |
    FLAG_Q38P_HAS_HYBRID_COARSE |
    FLAG_Q38P_EMBED_F16 |
    FLAG_Q38P_TIED_EMBEDDINGS |
    FLAG_Q38P_HAS_HINT8_WEIGHTS |
    FLAG_Q38P_HAS_VISION |
    FLAG_Q38P_HAS_DRAFTER;

/// Returns true iff every backbone linear input dimension (`D`, `ff`, `val_dim`, `q_dim`) is
/// a non-zero multiple of `core.quant.HINT8_BLOCK_SIZE` (256), enabling direct on-disk `hint8_b256`.
pub fn canUseHint8Backbone(cfg: *const Qwen38Config) bool {
    const b = core.quant.HINT8_BLOCK_SIZE;
    if (cfg.hidden_size == 0 or (cfg.hidden_size % b) != 0) return false;
    if (cfg.intermediate_size == 0 or (cfg.intermediate_size % b) != 0) return false;
    if (cfg.valueDim() == 0 or (cfg.valueDim() % b) != 0) return false;
    if (cfg.qDim() == 0 or (cfg.qDim() % b) != 0) return false;
    return true;
}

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
    NonFiniteWeight,
};

pub const Error = Q38pError ||
    config_mod.Qwen38Error ||
    vision_mod.VisionError ||
    dflash2.DFlash2Error ||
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
    hint8_pc = 8,

    pub fn byteSize(self: Q38pDType) usize {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .i8, .hint8_pc => 1,
        };
    }

    pub fn name(self: Q38pDType) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .f16 => "f16",
            .i8 => "i8",
            .hint8_pc => "hint8_pc",
        };
    }

    pub fn parse(v: u8) Q38pError!Q38pDType {
        return switch (v) {
            0 => .f32,
            1 => .f16,
            2 => .i8,
            8 => .hint8_pc,
            else => error.CorruptTensorTable,
        };
    }

    pub fn tensorByteLen(self: Q38pDType, dims: []const usize) Q38pError!u64 {
        if (dims.len == 0 or dims.len > 4) return error.CorruptTensorTable;
        switch (self) {
            .hint8_pc => {
                if (dims.len != 2 or dims[0] == 0 or dims[1] == 0 or (dims[1] % core.quant.HINT8_BLOCK_SIZE) != 0) {
                    return error.CorruptTensorTable;
                }
                const total = core.quant.hint8PcTotalBytes(dims[0], dims[1]) catch |err| switch (err) {
                    error.ByteSizeOverflow => return error.ByteSizeOverflow,
                    else => return error.CorruptTensorTable,
                };
                return @intCast(total);
            },
            .f32, .f16, .i8 => {
                var elems: u64 = 1;
                for (dims) |d| {
                    if (d == 0) return error.CorruptTensorTable;
                    elems = std.math.mul(u64, elems, d) catch return error.ByteSizeOverflow;
                }
                return std.math.mul(u64, elems, self.byteSize()) catch return error.ByteSizeOverflow;
            },
        }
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
    rope_yarn_factor: f32 = 1.0,

    num_tensors: u32,
    selected_coarse_count: u32,
    selected_coarse_layers: [16]u32 = @splat(0),

    // Embedded Vision Tower + 3D M-RoPE metadata (zeroed when !hasVision())
    vision_depth: u32 = 0,
    vision_hidden_size: u32 = 0,
    vision_intermediate_size: u32 = 0,
    vision_num_heads: u32 = 0,
    vision_in_channels: u32 = 0,
    vision_patch_size: u32 = 0,
    vision_temporal_patch_size: u32 = 0,
    vision_spatial_merge_size: u32 = 0,
    vision_num_position_embeddings: u32 = 0,
    vision_out_hidden_size: u32 = 0,
    vision_start_token_id: u32 = 0,
    vision_end_token_id: u32 = 0,
    image_token_id: u32 = 0,
    video_token_id: u32 = 0,
    mrope_section: [3]u32 = .{ 0, 0, 0 },
    mrope_interleaved: u32 = 0,

    // Embedded DFlash-2 Drafter metadata (zeroed when !hasDrafter())
    dflash2_hidden_size: u32 = 0,
    dflash2_intermediate_size: u32 = 0,
    dflash2_num_hidden_layers: u32 = 0,
    dflash2_num_attention_heads: u32 = 0,
    dflash2_num_key_value_heads: u32 = 0,
    dflash2_head_dim: u32 = 0,
    dflash2_rms_norm_eps: f32 = 0.0,
    dflash2_rope_theta: f32 = 0.0,
    dflash2_sliding_window: u32 = 0,
    dflash2_num_target_layers: u32 = 0,
    dflash2_block_size: u32 = 0,
    dflash2_conv_group_size: u32 = 0,
    dflash2_conv_kernel_size: u32 = 0,
    dflash2_mask_token_id: u32 = 0,
    dflash2_selector_rank: u32 = 0,
    dflash2_selector_top_k: u32 = 0,
    dflash2_num_target_taps: u32 = 0,
    dflash2_target_layer_ids: [8]u32 = @splat(0),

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

    pub fn hasHint8Weights(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_HAS_HINT8_WEIGHTS) != 0;
    }

    pub fn hasVision(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_HAS_VISION) != 0;
    }

    pub fn hasDrafter(self: Q38pHeader) bool {
        return (self.flags & FLAG_Q38P_HAS_DRAFTER) != 0;
    }

    pub fn toVisionMetadata(self: Q38pHeader) config_mod.VisionMetadata {
        if (!self.hasVision()) return .{};
        return .{
            .depth = self.vision_depth,
            .hidden_size = self.vision_hidden_size,
            .intermediate_size = self.vision_intermediate_size,
            .num_heads = self.vision_num_heads,
            .in_channels = self.vision_in_channels,
            .patch_size = self.vision_patch_size,
            .temporal_patch_size = self.vision_temporal_patch_size,
            .spatial_merge_size = self.vision_spatial_merge_size,
            .num_position_embeddings = self.vision_num_position_embeddings,
            .out_hidden_size = self.vision_out_hidden_size,
        };
    }

    pub fn toDFlash2Config(self: Q38pHeader) ?dflash2.DFlash2Config {
        if (!self.hasDrafter()) return null;
        var taps: [dflash2.MAX_DFLASH2_TAPS]usize = @splat(0);
        for (0..dflash2.MAX_DFLASH2_TAPS) |i| {
            taps[i] = self.dflash2_target_layer_ids[i];
        }
        const cfg = dflash2.DFlash2Config{
            .vocab_size = self.vocab_size,
            .hidden_size = self.dflash2_hidden_size,
            .intermediate_size = self.dflash2_intermediate_size,
            .num_hidden_layers = self.dflash2_num_hidden_layers,
            .num_attention_heads = self.dflash2_num_attention_heads,
            .num_key_value_heads = self.dflash2_num_key_value_heads,
            .head_dim = self.dflash2_head_dim,
            .rms_norm_eps = self.dflash2_rms_norm_eps,
            .rope_theta = self.dflash2_rope_theta,
            .sliding_window = self.dflash2_sliding_window,
            .num_target_layers = self.dflash2_num_target_layers,
            .block_size = self.dflash2_block_size,
            .conv_group_size = self.dflash2_conv_group_size,
            .conv_kernel_size = self.dflash2_conv_kernel_size,
            .mask_token_id = self.dflash2_mask_token_id,
            .selector_rank = self.dflash2_selector_rank,
            .selector_top_k = self.dflash2_selector_top_k,
            .num_target_taps = self.dflash2_num_target_taps,
            .target_layer_ids = taps,
        };
        cfg.validate() catch return null;
        return cfg;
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
        const yarn_factor: f32 = if (std.math.isFinite(self.rope_yarn_factor) and self.rope_yarn_factor >= 1.0)
            self.rope_yarn_factor
        else
            1.0;
        var cfg = Qwen38Config{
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
            .rope_yarn_factor = yarn_factor,
            .linear_num_key_heads = self.linear_num_key_heads,
            .linear_num_value_heads = self.linear_num_value_heads,
            .linear_key_head_dim = self.linear_key_head_dim,
            .linear_value_head_dim = self.linear_value_head_dim,
            .linear_conv_kernel_dim = self.linear_conv_kernel_dim,
            .full_attention_interval = self.full_attention_interval,
            .layer_types = duped,
            .mtp_num_hidden_layers = self.mtp_num_hidden_layers,
        };
        if (self.hasVision()) {
            cfg.vision = self.toVisionMetadata();
            cfg.vision_start_token_id = self.vision_start_token_id;
            cfg.vision_end_token_id = self.vision_end_token_id;
            cfg.image_token_id = self.image_token_id;
            cfg.video_token_id = self.video_token_id;
            cfg.mrope_section = self.mrope_section;
            cfg.mrope_interleaved = self.mrope_interleaved != 0;
        }
        try cfg.validate();
        return cfg;
    }

    /// Encodes the canonical unified `RFRT v1` (`arch_tag = "qwen38-hybrid-photon"`) header:
    /// - Bytes `0..128`: RFRT v1 Fixed File Header (compatible with `model.peekRfrtArchKind`).
    /// - Bytes `128..640`: Qwen3.8 Hybrid PHOTON + optional Vision/M-RoPE + optional DFlash-2 metadata (512 bytes).
    pub fn encode(self: Q38pHeader) [Q38P_HEADER_BYTES]u8 {
        var buf: [Q38P_HEADER_BYTES]u8 = @splat(0);

        // Bytes 0..128: Canonical RFRT v1 Fixed Header
        @memcpy(buf[0..4], &model.MAGIC);
        var o: usize = 4;
        writeU32(&buf, &o, self.format_version);
        writeU32(&buf, &o, self.flags);
        writeU32(&buf, &o, model.FIXED_HEADER_SIZE);
        @memcpy(buf[16 .. 16 + model.ARCH_TAG_QWEN38_HYBRID.len], model.ARCH_TAG_QWEN38_HYBRID);
        @memcpy(buf[48 .. 48 + Q38P_SPEC_VERSION.len], Q38P_SPEC_VERSION);
        o = 64;
        writeU64(&buf, &o, 0); // provenance_seed / reserved
        writeU64(&buf, &o, model.FIXED_HEADER_SIZE); // meta_offset = 128
        writeU64(&buf, &o, Q38P_META_BYTES); // meta_size = 512
        writeU64(&buf, &o, self.table_offset);
        writeU64(&buf, &o, @as(u64, self.num_tensors) * Q38P_ENTRY_BYTES); // table_size
        writeU64(&buf, &o, self.data_offset); // payload_offset
        writeU64(&buf, &o, self.total_data_bytes); // payload_size
        writeU32(&buf, &o, self.num_tensors);
        writeU32(&buf, &o, @intCast(Q38P_ALIGN));

        // Bytes 128..308: Qwen3.8 Hybrid PHOTON core metadata
        o = model.FIXED_HEADER_SIZE;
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
        writeF32(&buf, &o, self.rope_yarn_factor);
        writeU32(&buf, &o, self.selected_coarse_count);
        for (self.selected_coarse_layers) |v| writeU32(&buf, &o, v);
        std.debug.assert(o == 308);

        // Bytes 308..380: Vision + M-RoPE metadata (72 bytes, zeroed when !hasVision())
        if (self.hasVision()) {
            writeU32(&buf, &o, self.vision_depth);
            writeU32(&buf, &o, self.vision_hidden_size);
            writeU32(&buf, &o, self.vision_intermediate_size);
            writeU32(&buf, &o, self.vision_num_heads);
            writeU32(&buf, &o, self.vision_in_channels);
            writeU32(&buf, &o, self.vision_patch_size);
            writeU32(&buf, &o, self.vision_temporal_patch_size);
            writeU32(&buf, &o, self.vision_spatial_merge_size);
            writeU32(&buf, &o, self.vision_num_position_embeddings);
            writeU32(&buf, &o, self.vision_out_hidden_size);
            writeU32(&buf, &o, self.vision_start_token_id);
            writeU32(&buf, &o, self.vision_end_token_id);
            writeU32(&buf, &o, self.image_token_id);
            writeU32(&buf, &o, self.video_token_id);
            for (self.mrope_section) |s| writeU32(&buf, &o, s);
            writeU32(&buf, &o, self.mrope_interleaved);
        } else {
            o += 72;
        }
        std.debug.assert(o == 380);

        // Bytes 380..480: DFlash-2 Drafter metadata (100 bytes, zeroed when !hasDrafter())
        if (self.hasDrafter()) {
            writeU32(&buf, &o, self.dflash2_hidden_size);
            writeU32(&buf, &o, self.dflash2_intermediate_size);
            writeU32(&buf, &o, self.dflash2_num_hidden_layers);
            writeU32(&buf, &o, self.dflash2_num_attention_heads);
            writeU32(&buf, &o, self.dflash2_num_key_value_heads);
            writeU32(&buf, &o, self.dflash2_head_dim);
            writeF32(&buf, &o, self.dflash2_rms_norm_eps);
            writeF32(&buf, &o, self.dflash2_rope_theta);
            writeU32(&buf, &o, self.dflash2_sliding_window);
            writeU32(&buf, &o, self.dflash2_num_target_layers);
            writeU32(&buf, &o, self.dflash2_block_size);
            writeU32(&buf, &o, self.dflash2_conv_group_size);
            writeU32(&buf, &o, self.dflash2_conv_kernel_size);
            writeU32(&buf, &o, self.dflash2_mask_token_id);
            writeU32(&buf, &o, self.dflash2_selector_rank);
            writeU32(&buf, &o, self.dflash2_selector_top_k);
            writeU32(&buf, &o, self.dflash2_num_target_taps);
            for (self.dflash2_target_layer_ids) |tid| writeU32(&buf, &o, tid);
        } else {
            o += 100;
        }
        std.debug.assert(o == 480);

        return buf;
    }

    pub fn decode(buf: *const [Q38P_HEADER_BYTES]u8) Q38pError!Q38pHeader {
        return decodeSlice(buf);
    }

    /// Decodes a canonical unified `RFRT v1` (`arch_tag = "qwen38-hybrid-photon"`, 640 bytes) header.
    pub fn decodeSlice(buf: []const u8) Q38pError!Q38pHeader {
        if (buf.len < 4 or !std.mem.eql(u8, buf[0..4], &model.MAGIC)) {
            return error.InvalidMagic;
        }
        if (buf.len < Q38P_HEADER_BYTES) return error.TruncatedFile;
        const kind = model.peekRfrtArchKind(buf[0..model.FIXED_HEADER_SIZE]) catch |err| switch (err) {
            error.UnsupportedFormatVersion => return error.UnsupportedVersion,
            error.InvalidMagic, error.UnsupportedFormatGguf => return error.InvalidMagic,
            else => return error.CorruptHeader,
        };
        if (kind != .qwen38_hybrid_photon) return error.CorruptHeader;

        var o: usize = 4;
        const version = readU32(buf, &o);
        if (version != Q38P_FORMAT_VERSION) return error.UnsupportedVersion;
        const flags = readU32(buf, &o);
        if ((flags & ~Q38P_KNOWN_FLAGS_MASK) != 0) return error.UnsupportedFlags;
        const fixed_hdr_len = readU32(buf, &o);
        if (fixed_hdr_len != model.FIXED_HEADER_SIZE) return error.CorruptHeader;

        o = 72;
        const meta_offset = readU64(buf, &o);
        const meta_size = readU64(buf, &o);
        const table_offset = readU64(buf, &o);
        const table_size = readU64(buf, &o);
        const data_offset = readU64(buf, &o);
        const total_data_bytes = readU64(buf, &o);
        const num_tensors = readU32(buf, &o);
        const payload_align = readU32(buf, &o);

        if (meta_offset != model.FIXED_HEADER_SIZE or meta_size != Q38P_META_BYTES or payload_align != Q38P_ALIGN) {
            return error.CorruptHeader;
        }
        const expected_table_size = std.math.mul(u64, @as(u64, num_tensors), Q38P_ENTRY_BYTES) catch return error.ByteSizeOverflow;
        if (table_size != expected_table_size) return error.CorruptHeader;

        o = model.FIXED_HEADER_SIZE;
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
            .rope_yarn_factor = readF32(buf, &o),
            .num_tensors = num_tensors,
            .selected_coarse_count = readU32(buf, &o),
            .table_offset = table_offset,
            .data_offset = data_offset,
            .total_data_bytes = total_data_bytes,
        };
        if (!std.math.isFinite(hdr.rope_yarn_factor) or hdr.rope_yarn_factor < 1.0) {
            hdr.rope_yarn_factor = 1.0;
        }
        for (&hdr.selected_coarse_layers) |*v| v.* = readU32(buf, &o);
        std.debug.assert(o == 308);

        // Bytes 308..380: Vision + M-RoPE metadata
        hdr.vision_depth = readU32(buf, &o);
        hdr.vision_hidden_size = readU32(buf, &o);
        hdr.vision_intermediate_size = readU32(buf, &o);
        hdr.vision_num_heads = readU32(buf, &o);
        hdr.vision_in_channels = readU32(buf, &o);
        hdr.vision_patch_size = readU32(buf, &o);
        hdr.vision_temporal_patch_size = readU32(buf, &o);
        hdr.vision_spatial_merge_size = readU32(buf, &o);
        hdr.vision_num_position_embeddings = readU32(buf, &o);
        hdr.vision_out_hidden_size = readU32(buf, &o);
        hdr.vision_start_token_id = readU32(buf, &o);
        hdr.vision_end_token_id = readU32(buf, &o);
        hdr.image_token_id = readU32(buf, &o);
        hdr.video_token_id = readU32(buf, &o);
        for (&hdr.mrope_section) |*s| s.* = readU32(buf, &o);
        hdr.mrope_interleaved = readU32(buf, &o);
        std.debug.assert(o == 380);

        // Bytes 380..480: DFlash-2 Drafter metadata
        hdr.dflash2_hidden_size = readU32(buf, &o);
        hdr.dflash2_intermediate_size = readU32(buf, &o);
        hdr.dflash2_num_hidden_layers = readU32(buf, &o);
        hdr.dflash2_num_attention_heads = readU32(buf, &o);
        hdr.dflash2_num_key_value_heads = readU32(buf, &o);
        hdr.dflash2_head_dim = readU32(buf, &o);
        hdr.dflash2_rms_norm_eps = readF32(buf, &o);
        hdr.dflash2_rope_theta = readF32(buf, &o);
        hdr.dflash2_sliding_window = readU32(buf, &o);
        hdr.dflash2_num_target_layers = readU32(buf, &o);
        hdr.dflash2_block_size = readU32(buf, &o);
        hdr.dflash2_conv_group_size = readU32(buf, &o);
        hdr.dflash2_conv_kernel_size = readU32(buf, &o);
        hdr.dflash2_mask_token_id = readU32(buf, &o);
        hdr.dflash2_selector_rank = readU32(buf, &o);
        hdr.dflash2_selector_top_k = readU32(buf, &o);
        hdr.dflash2_num_target_taps = readU32(buf, &o);
        for (&hdr.dflash2_target_layer_ids) |*tid| tid.* = readU32(buf, &o);
        std.debug.assert(o == 480);

        try validateDecodedHeader(&hdr);
        return hdr;
    }

    fn validateDecodedHeader(hdr: *const Q38pHeader) Q38pError!void {
        if (hdr.num_hidden_layers == 0 or hdr.num_hidden_layers > 1024 or hdr.selected_coarse_count > 16) {
            return error.CorruptHeader;
        }
        if ((hdr.table_offset % Q38P_ALIGN) != 0 or (hdr.data_offset % Q38P_ALIGN) != 0) {
            return error.CorruptHeader;
        }
        const lt_end = @as(u64, Q38P_HEADER_BYTES) + @as(u64, hdr.num_hidden_layers);
        if (hdr.table_offset < lt_end or hdr.data_offset < hdr.table_offset) {
            return error.CorruptHeader;
        }
        if (hdr.hasVision()) {
            hdr.toVisionMetadata().validate() catch return error.CorruptHeader;
        }
        if (hdr.hasDrafter()) {
            if (hdr.toDFlash2Config() == null) return error.CorruptHeader;
            if (hdr.dflash2_hidden_size != hdr.hidden_size) return error.CorruptHeader;
            if (hdr.dflash2_num_target_layers != hdr.num_hidden_layers) return error.CorruptHeader;
            for (0..hdr.dflash2_num_target_taps) |i| {
                if (hdr.dflash2_target_layer_ids[i] >= hdr.num_hidden_layers) return error.CorruptHeader;
            }
        }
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

        var dims: [4]usize = @splat(0);
        for (0..entry.ndim) |i| dims[i] = entry.shape[i];
        const expected = try dt.tensorByteLen(dims[0..entry.ndim]);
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

const ReadJob = struct {
    file_off: u64,
    dst_ptr: [*]u8,
    byte_len: usize,
};

const ParallelReadQueue = struct {
    allocator: std.mem.Allocator,
    jobs: std.ArrayList(ReadJob) = .empty,

    fn init(allocator: std.mem.Allocator) ParallelReadQueue {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *ParallelReadQueue) void {
        self.jobs.deinit(self.allocator);
    }

    fn enqueue(self: *ParallelReadQueue, file_off: u64, dst: []u8) std.mem.Allocator.Error!void {
        if (dst.len == 0) return;
        if (dst.len <= Q38P_PARALLEL_SPLIT_THRESHOLD_BYTES) {
            try self.jobs.append(self.allocator, .{
                .file_off = file_off,
                .dst_ptr = dst.ptr,
                .byte_len = dst.len,
            });
            return;
        }
        var off: usize = 0;
        while (off < dst.len) {
            const take: usize = @min(Q38P_PARALLEL_READ_SPLIT_BYTES, dst.len - off);
            try self.jobs.append(self.allocator, .{
                .file_off = file_off + @as(u64, @intCast(off)),
                .dst_ptr = dst.ptr + off,
                .byte_len = take,
            });
            off += take;
        }
    }

    fn execute(self: *ParallelReadQueue, file: Io.File, io: Io) (Q38pError || Io.File.ReadPositionalError)!void {
        const jobs = self.jobs.items;
        if (jobs.len == 0) return;

        std.mem.sort(ReadJob, jobs, {}, struct {
            fn lt(_: void, a: ReadJob, b: ReadJob) bool {
                return a.file_off < b.file_off;
            }
        }.lt);

        const cpu_count = std.Thread.getCpuCount() catch 4;
        const max_workers: usize = @min(Q38P_MAX_READ_WORKERS, @max(@as(usize, 1), cpu_count));
        const n_threads: usize = @min(max_workers, jobs.len);

        if (n_threads <= 1) {
            for (jobs) |job| {
                try readPositionalChunked(file, io, job.file_off, job.dst_ptr[0..job.byte_len]);
            }
            return;
        }

        const ReadErr = Q38pError || Io.File.ReadPositionalError;
        const Shared = struct {
            file: Io.File,
            io: Io,
            jobs: []const ReadJob,
            next_idx: std.atomic.Value(usize) = .init(0),
            err_claimed: std.atomic.Value(bool) = .init(false),
            first_err: ?ReadErr = null,

            fn workerMain(s: *@This()) void {
                while (true) {
                    if (s.err_claimed.load(.acquire)) return;
                    const idx = s.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= s.jobs.len) return;
                    const job = s.jobs[idx];
                    readPositionalChunked(s.file, s.io, job.file_off, job.dst_ptr[0..job.byte_len]) catch |err| {
                        if (!s.err_claimed.swap(true, .acq_rel)) {
                            s.first_err = err;
                        }
                        return;
                    };
                }
            }
        };

        var shared = Shared{
            .file = file,
            .io = io,
            .jobs = jobs,
        };

        var handles: [Q38P_MAX_READ_WORKERS]?std.Thread = @splat(null);
        for (1..n_threads) |t| {
            handles[t] = std.Thread.spawn(.{}, Shared.workerMain, .{&shared}) catch null;
        }
        Shared.workerMain(&shared);
        for (1..n_threads) |t| {
            if (handles[t]) |h| h.join();
        }

        if (shared.first_err) |err| return err;
    }
};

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

        var hdr = Q38pHeader{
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
            .rope_yarn_factor = cfg.rope_yarn_factor,
            .num_tensors = 0,
            .selected_coarse_count = @intCast(sel_n),
            .selected_coarse_layers = sel_arr,
            .table_offset = 0,
            .data_offset = 0,
            .total_data_bytes = 0,
        };
        if ((eff_flags & FLAG_Q38P_HAS_VISION) != 0) {
            try applyVisionHeader(&hdr, cfg);
        }

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .header = hdr,
            .layer_types = duped_lt,
            .entries = .empty,
            .hasher = Sha256.init(.{}),
        };
    }

    fn applyVisionHeader(hdr: *Q38pHeader, cfg: *const Qwen38Config) Error!void {
        if (!cfg.vision.isEnabled()) return error.InvalidConfig;
        try cfg.vision.validate();
        hdr.flags |= FLAG_Q38P_HAS_VISION;
        hdr.vision_depth = std.math.cast(u32, cfg.vision.depth) orelse return error.ByteSizeOverflow;
        hdr.vision_hidden_size = std.math.cast(u32, cfg.vision.hidden_size) orelse return error.ByteSizeOverflow;
        hdr.vision_intermediate_size = std.math.cast(u32, cfg.vision.intermediate_size) orelse return error.ByteSizeOverflow;
        hdr.vision_num_heads = std.math.cast(u32, cfg.vision.num_heads) orelse return error.ByteSizeOverflow;
        hdr.vision_in_channels = std.math.cast(u32, cfg.vision.in_channels) orelse return error.ByteSizeOverflow;
        hdr.vision_patch_size = std.math.cast(u32, cfg.vision.patch_size) orelse return error.ByteSizeOverflow;
        hdr.vision_temporal_patch_size = std.math.cast(u32, cfg.vision.temporal_patch_size) orelse return error.ByteSizeOverflow;
        hdr.vision_spatial_merge_size = std.math.cast(u32, cfg.vision.spatial_merge_size) orelse return error.ByteSizeOverflow;
        hdr.vision_num_position_embeddings = std.math.cast(u32, cfg.vision.num_position_embeddings) orelse return error.ByteSizeOverflow;
        hdr.vision_out_hidden_size = std.math.cast(u32, cfg.vision.out_hidden_size) orelse return error.ByteSizeOverflow;
        hdr.vision_start_token_id = cfg.vision_start_token_id;
        hdr.vision_end_token_id = cfg.vision_end_token_id;
        hdr.image_token_id = cfg.image_token_id;
        hdr.video_token_id = cfg.video_token_id;
        hdr.mrope_section = cfg.mrope_section;
        hdr.mrope_interleaved = if (cfg.mrope_interleaved) 1 else 0;
    }

    pub fn setVisionConfig(self: *Q38pStreamWriter, cfg: *const Qwen38Config) Error!void {
        if (self.data_started) return error.WriteOrderViolation;
        try applyVisionHeader(&self.header, cfg);
    }

    pub fn setDFlash2Config(self: *Q38pStreamWriter, df_cfg: dflash2.DFlash2Config) Error!void {
        if (self.data_started) return error.WriteOrderViolation;
        try df_cfg.validate();
        if (df_cfg.vocab_size != self.header.vocab_size) return error.InvalidConfig;
        if (df_cfg.hidden_size != self.header.hidden_size) return error.InvalidConfig;
        if (df_cfg.num_target_layers != self.header.num_hidden_layers) return error.InvalidConfig;
        for (df_cfg.targetLayers()) |tid| {
            if (tid >= self.header.num_hidden_layers) return error.InvalidConfig;
        }
        self.header.flags |= FLAG_Q38P_HAS_DRAFTER;
        self.header.dflash2_hidden_size = std.math.cast(u32, df_cfg.hidden_size) orelse return error.ByteSizeOverflow;
        self.header.dflash2_intermediate_size = std.math.cast(u32, df_cfg.intermediate_size) orelse return error.ByteSizeOverflow;
        self.header.dflash2_num_hidden_layers = std.math.cast(u32, df_cfg.num_hidden_layers) orelse return error.ByteSizeOverflow;
        self.header.dflash2_num_attention_heads = std.math.cast(u32, df_cfg.num_attention_heads) orelse return error.ByteSizeOverflow;
        self.header.dflash2_num_key_value_heads = std.math.cast(u32, df_cfg.num_key_value_heads) orelse return error.ByteSizeOverflow;
        self.header.dflash2_head_dim = std.math.cast(u32, df_cfg.head_dim) orelse return error.ByteSizeOverflow;
        self.header.dflash2_rms_norm_eps = df_cfg.rms_norm_eps;
        self.header.dflash2_rope_theta = df_cfg.rope_theta;
        self.header.dflash2_sliding_window = std.math.cast(u32, df_cfg.sliding_window) orelse return error.ByteSizeOverflow;
        self.header.dflash2_num_target_layers = std.math.cast(u32, df_cfg.num_target_layers) orelse return error.ByteSizeOverflow;
        self.header.dflash2_block_size = std.math.cast(u32, df_cfg.block_size) orelse return error.ByteSizeOverflow;
        self.header.dflash2_conv_group_size = std.math.cast(u32, df_cfg.conv_group_size) orelse return error.ByteSizeOverflow;
        self.header.dflash2_conv_kernel_size = std.math.cast(u32, df_cfg.conv_kernel_size) orelse return error.ByteSizeOverflow;
        self.header.dflash2_mask_token_id = df_cfg.mask_token_id;
        self.header.dflash2_selector_rank = std.math.cast(u32, df_cfg.selector_rank) orelse return error.ByteSizeOverflow;
        self.header.dflash2_selector_top_k = std.math.cast(u32, df_cfg.selector_top_k) orelse return error.ByteSizeOverflow;
        self.header.dflash2_num_target_taps = std.math.cast(u32, df_cfg.num_target_taps) orelse return error.ByteSizeOverflow;
        self.header.dflash2_target_layer_ids = @splat(0);
        for (0..dflash2.MAX_DFLASH2_TAPS) |i| {
            self.header.dflash2_target_layer_ids[i] = std.math.cast(u32, df_cfg.target_layer_ids[i]) orelse return error.ByteSizeOverflow;
        }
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
        var shape: [4]u32 = @splat(0);
        for (dims, 0..) |d, i| {
            if (d == 0) return error.CorruptTensorTable;
            shape[i] = std.math.cast(u32, d) orelse return error.ByteSizeOverflow;
        }
        const byte_len = try dtype.tensorByteLen(dims);
        if (dtype == .hint8_pc) {
            self.header.flags |= FLAG_Q38P_HAS_HINT8_WEIGHTS;
        }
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

    pub fn addHint8LinearSpec(
        self: *Q38pStreamWriter,
        name: []const u8,
        rows: usize,
        cols: usize,
    ) Error!void {
        try self.addTensorSpec(name, .hint8_pc, &.{ rows, cols });
    }

    pub fn addLinearSpec(
        self: *Q38pStreamWriter,
        prefix: []const u8,
        rows: usize,
        cols: usize,
        use_hint8: bool,
    ) Error!void {
        if (use_hint8 and (cols % core.quant.HINT8_BLOCK_SIZE) == 0) {
            try self.addHint8LinearSpec(prefix, rows, cols);
        } else {
            try self.addQuantLinearSpec(prefix, rows, cols);
        }
    }

    /// Writes the header, layer_types, and tensor directory table, preparing for streaming payloads.
    pub fn beginData(self: *Q38pStreamWriter) Error!void {
        if (self.data_started) return error.WriteOrderViolation;
        const lt_end = std.math.add(u64, @as(u64, Q38P_HEADER_BYTES), @as(u64, self.layer_types.len)) catch return error.ByteSizeOverflow;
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

    pub fn writeFloatTensorFromF32(self: *Q38pStreamWriter, expected_name: []const u8, vals: []const f32, dtype: Q38pDType) Error!void {
        switch (dtype) {
            .f32 => try self.writeF32Tensor(expected_name, vals),
            .f16 => {
                var chunk_buf: [4096]u16 = undefined;
                var done: usize = 0;
                while (done < vals.len) {
                    const take: usize = @min(chunk_buf.len, vals.len - done);
                    try f32SliceToF16Bits(vals[done .. done + take], chunk_buf[0..take]);
                    try self.writeTensorChunk(expected_name, std.mem.sliceAsBytes(chunk_buf[0..take]));
                    done += take;
                }
            },
            else => return error.TensorDTypeMismatch,
        }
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

    /// Packs an FP32 `[rows, cols]` (`cols % 256 == 0`) matrix directly into canonical `hint8_pc`
    /// (`I8-H256-PC`) on CPU and streams `[rows * cols] i8` + `[rows] f32` per-channel scales.
    pub fn writeHint8LinearFromF32(
        self: *Q38pStreamWriter,
        name: []const u8,
        data: []const f32,
        rows: usize,
        cols: usize,
    ) Error!void {
        const packed_bytes = try core.quant.packHint8PcCpu(
            self.allocator,
            data,
            rows,
            cols,
            core.quant.HINT8_DEFAULT_SEED,
        );
        defer self.allocator.free(packed_bytes);
        try self.writeTensorBytes(name, packed_bytes);
    }

    pub fn writeLinearFromF32(
        self: *Q38pStreamWriter,
        prefix: []const u8,
        data: []const f32,
        rows: usize,
        cols: usize,
        use_hint8: bool,
    ) Error!void {
        if (use_hint8 and (cols % core.quant.HINT8_BLOCK_SIZE) == 0) {
            try self.writeHint8LinearFromF32(prefix, data, rows, cols);
        } else {
            try self.writeQuantizedLinearFromF32(prefix, data, rows, cols);
        }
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
        const inv_scale: f32 = core.quant.safeInvScaleI8(amax);
        scales[r] = scale;

        if (inv_scale == 0.0) {
            @memset(row_dst, 0);
            continue;
        }
        const vinv: VecF = @splat(inv_scale);
        const vlo: VecF = @splat(-127.0);
        const vhi: VecF = @splat(127.0);
        const vzero: VecF = @splat(0.0);
        const vhalf: VecF = @splat(0.5);
        const vone: VecF = @splat(1.0);
        const vfmax: VecF = @splat(std.math.floatMax(f32));
        const VecI32 = @Vector(V, i32);
        const VecBool = @Vector(V, bool);
        const vtrue: VecBool = @splat(true);
        const vfalse: VecBool = @splat(false);
        const vi1: VecI32 = @splat(1);
        const vi0: VecI32 = @splat(0);
        c = 0;
        while (c + V <= cols) : (c += V) {
            const v: VecF = row_src[c..][0..V].*;
            const raw = v * vinv;
            const finite = @abs(raw) <= vfmax;
            const safe = @select(f32, finite, raw, vzero);
            const clamped = @min(@max(safe, vlo), vhi);
            const floor_v = @floor(clamped);
            const frac = clamped - floor_v;
            const fi: VecI32 = @intFromFloat(floor_v);
            const is_odd = (fi & vi1) != vi0;
            const tie_up = @select(bool, frac == vhalf, is_odd, vfalse);
            const round_up = @select(bool, frac > vhalf, vtrue, tie_up);
            const rounded = @select(f32, round_up, floor_v + vone, floor_v);
            const qi: @Vector(V, i8) = @intFromFloat(rounded);
            row_dst[c..][0..V].* = qi;
        }
        while (c < cols) : (c += 1) {
            row_dst[c] = core.quant.roundToNearestEvenI8(row_src[c] * inv_scale);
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

/// Converts finite FP32 values to IEEE-754 FP16 bits (`u16`), rejecting `NaN`/`±inf` with
/// `error.NonFiniteWeight` and clamping finite magnitudes exceeding FP16 max to `[-65504.0, 65504.0]`.
pub fn f32SliceToF16Bits(src: []const f32, dst: []u16) Q38pError!void {
    std.debug.assert(src.len == dst.len);
    for (src, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteWeight;
        const clamped = std.math.clamp(v, -65504.0, 65504.0);
        const h: f16 = @floatCast(clamped);
        dst[i] = @bitCast(h);
    }
}

/// Registers the canonical `RFRT v1` (`qwen38-hybrid-photon`) tensor schema for a given config
/// + optional Hybrid coarse + optional MTP. When `use_hint8_backbone` is true, backbone linear
/// projections are registered as native on-disk `hint8_b256` (`I8-H256-B256F`).
pub fn registerCanonicalSpecs(
    writer: *Q38pStreamWriter,
    cfg: *const Qwen38Config,
    hcfg: Qwen38HybridPhotonConfig,
    embed_f16: bool,
    has_hybrid_coarse: bool,
    num_coarse_enc_layers: usize,
    has_mtp: bool,
    use_hint8_backbone: bool,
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

    // 1. Embeddings, final norm, and quantized lm_head (per-row i8 so DFlash-2 & MTP share seamlessly)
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
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, conv_dim, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, val_dim, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, hv, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, hv, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, d, val_dim, use_hint8_backbone);
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, .f32, &.{ conv_dim, ck });
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, .f32, &.{hv});
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, .f32, &.{hv});
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, .f32, &.{dv});
            },
            .full_attention => {
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, q_proj_out, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, use_hint8_backbone);
                try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, d, q_dim, use_hint8_backbone);
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, .f32, &.{hd});
                try writer.addTensorSpec(std.fmt.bufPrint(&name_buf, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, .f32, &.{hd});
            },
        }
        try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d, use_hint8_backbone);
        try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d, use_hint8_backbone);
        try writer.addLinearSpec(std.fmt.bufPrint(&name_buf, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, use_hint8_backbone);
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

/// Registers all `9 + 12 * meta.depth` embedded Vision Tower (`model.visual.*`) tensors.
/// Weight matrices & `pos_embed` use `weight_dtype` (`.f16` or `.f32`); LayerNorms & biases use `.f32`.
pub fn registerVisionSpecs(
    writer: *Q38pStreamWriter,
    meta: config_mod.VisionMetadata,
    weight_dtype: Q38pDType,
) Error!void {
    try meta.validate();
    if (weight_dtype != .f16 and weight_dtype != .f32) return error.TensorDTypeMismatch;

    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const patch_in = meta.patchInputDim();

    try writer.addTensorSpec("model.visual.patch_embed.proj.weight", weight_dtype, &.{ d, patch_in });
    try writer.addTensorSpec("model.visual.patch_embed.proj.bias", .f32, &.{d});
    try writer.addTensorSpec("model.visual.pos_embed.weight", weight_dtype, &.{ meta.num_position_embeddings, d });

    var nb: [80]u8 = undefined;
    for (0..meta.depth) |bi| {
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.weight", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.weight", .{bi}) catch return error.CorruptTensorTable, weight_dtype, &.{ 3 * d, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{3 * d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.weight", .{bi}) catch return error.CorruptTensorTable, weight_dtype, &.{ d, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.weight", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{bi}) catch return error.CorruptTensorTable, weight_dtype, &.{ ff, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{ff});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{bi}) catch return error.CorruptTensorTable, weight_dtype, &.{ d, ff });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d});
    }

    try writer.addTensorSpec("model.visual.merger.norm.weight", .f32, &.{d});
    try writer.addTensorSpec("model.visual.merger.norm.bias", .f32, &.{d});
    try writer.addTensorSpec("model.visual.merger.linear_fc1.weight", weight_dtype, &.{ merged_d, merged_d });
    try writer.addTensorSpec("model.visual.merger.linear_fc1.bias", .f32, &.{merged_d});
    try writer.addTensorSpec("model.visual.merger.linear_fc2.weight", weight_dtype, &.{ out_d, merged_d });
    try writer.addTensorSpec("model.visual.merger.linear_fc2.bias", .f32, &.{out_d});
}

/// Registers all `6 + 15 * df_cfg.num_hidden_layers` embedded DFlash-2 Drafter (`dflash2.*`) tensors.
/// Linear/codebook matrices use `weight_dtype` (`.f16` or `.f32`); 1D RMSNorms & 3D conv base kernels use `.f32`.
pub fn registerDFlash2Specs(
    writer: *Q38pStreamWriter,
    df_cfg: dflash2.DFlash2Config,
    weight_dtype: Q38pDType,
) Error!void {
    try df_cfg.validate();
    if (weight_dtype != .f16 and weight_dtype != .f32) return error.TensorDTypeMismatch;

    const d = df_cfg.hidden_size;
    const ff = df_cfg.intermediate_size;
    const q_dim = df_cfg.qDim();
    const kv_dim = df_cfg.kvDim();
    const hd = df_cfg.head_dim;
    const r = df_cfg.selector_rank;
    const cproj = df_cfg.convProjOutDim();

    try writer.addTensorSpec("dflash2.fc.weight", weight_dtype, &.{ d, df_cfg.fcInDim() });
    try writer.addTensorSpec("dflash2.hidden_norm.weight", .f32, &.{d});
    try writer.addTensorSpec("dflash2.norm.weight", .f32, &.{d});
    try writer.addTensorSpec("dflash2.candidate_selector.hidden_projection.weight", weight_dtype, &.{ r, d });
    try writer.addTensorSpec("dflash2.candidate_selector.predecessor_codebook", weight_dtype, &.{ df_cfg.vocab_size, r });
    try writer.addTensorSpec("dflash2.candidate_selector.successor_codebook", weight_dtype, &.{ df_cfg.vocab_size, r });

    var nb: [80]u8 = undefined;
    for (0..df_cfg.num_hidden_layers) |li| {
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.CorruptTensorTable, .f32, &.{d});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch return error.CorruptTensorTable, .f32, &.{ 2, 2, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ cproj, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ q_dim, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ kv_dim, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ kv_dim, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ d, q_dim });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.CorruptTensorTable, .f32, &.{hd});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.CorruptTensorTable, .f32, &.{hd});
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch return error.CorruptTensorTable, .f32, &.{ 2, 2, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ cproj, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ ff, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ ff, d });
        try writer.addTensorSpec(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.CorruptTensorTable, weight_dtype, &.{ d, ff });
    }
}

pub const SaveHostOptions = struct {
    embed_f16: bool = true,
    is_synthetic_fixture: bool = false,
    selected_coarse_layers: []const u32 = &.{},
    /// `null` automatically enables native on-disk `hint8_b256` whenever `canUseHint8Backbone(&host.config)` holds.
    use_hint8: ?bool = null,
};

pub const SaveBundleOptions = struct {
    embed_f16: bool = true,
    is_synthetic_fixture: bool = false,
    selected_coarse_layers: []const u32 = &.{},
    /// `null` automatically enables native on-disk `hint8_b256` whenever `canUseHint8Backbone(&host.config)` holds.
    use_hint8: ?bool = null,
    vision_f16: bool = true,
    drafter_f16: bool = true,
};

/// Convenience helper: quantizes in-memory `Qwen38HostWeights` (+ optional Hybrid coarse & MTP)
/// and writes a canonical unified `RFRT v1` (`arch_tag = "qwen38-hybrid-photon"`) checkpoint.
pub fn saveHostToQ38p(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    host: *const Qwen38HostWeights,
    coarse: ?*const HybridCoarseHostWeights,
    mtp: ?*const MtpHostWeights,
    hcfg: Qwen38HybridPhotonConfig,
    opts: SaveHostOptions,
) Error!Q38pWriteSummary {
    return saveHostToQ38pBundle(allocator, io, path, host, coarse, mtp, null, null, hcfg, .{
        .embed_f16 = opts.embed_f16,
        .is_synthetic_fixture = opts.is_synthetic_fixture,
        .selected_coarse_layers = opts.selected_coarse_layers,
        .use_hint8 = opts.use_hint8,
    });
}

/// Writes an all-in-one canonical unified `RFRT v1` (`arch_tag = "qwen38-hybrid-photon"`) bundle
/// containing the LLM (+ optional Hybrid coarse, MTP, Vision Tower, and DFlash-2 Drafter).
pub fn saveHostToQ38pBundle(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    host: *const Qwen38HostWeights,
    coarse: ?*const HybridCoarseHostWeights,
    mtp: ?*const MtpHostWeights,
    vision_host: ?*const vision_mod.Qwen38VisionHostWeights,
    dflash2_host: ?*const dflash2.DFlash2HostWeights,
    hcfg: Qwen38HybridPhotonConfig,
    opts: SaveBundleOptions,
) Error!Q38pWriteSummary {
    const use_hint8_backbone = opts.use_hint8 orelse canUseHint8Backbone(&host.config);
    if (use_hint8_backbone and !canUseHint8Backbone(&host.config)) return error.InvalidConfig;

    var flags: u32 = 0;
    if (opts.is_synthetic_fixture) flags |= FLAG_Q38P_SYNTHETIC_FIXTURE;
    if (mtp != null) flags |= FLAG_Q38P_HAS_MTP;
    if (coarse != null) flags |= FLAG_Q38P_HAS_HYBRID_COARSE;
    if (opts.embed_f16) flags |= FLAG_Q38P_EMBED_F16;
    if (use_hint8_backbone) flags |= FLAG_Q38P_HAS_HINT8_WEIGHTS;

    var writer = try Q38pStreamWriter.create(allocator, io, path, &host.config, hcfg, flags, opts.selected_coarse_layers);
    defer writer.deinit();

    const vis_dtype: Q38pDType = if (opts.vision_f16) .f16 else .f32;
    const df_dtype: Q38pDType = if (opts.drafter_f16) .f16 else .f32;

    if (vision_host) |vh| {
        var vis_cfg = host.config;
        vis_cfg.vision = vh.config;
        try writer.setVisionConfig(&vis_cfg);
    }
    if (dflash2_host) |dfh| {
        try writer.setDFlash2Config(dfh.config);
    }

    try registerCanonicalSpecs(&writer, &host.config, hcfg, opts.embed_f16, coarse != null, 0, mtp != null, use_hint8_backbone);
    if (vision_host) |vh| {
        try registerVisionSpecs(&writer, vh.config, vis_dtype);
    }
    if (dflash2_host) |dfh| {
        try registerDFlash2Specs(&writer, dfh.config, df_dtype);
    }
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
        try f32SliceToF16Bits(host.embed_tokens, f16_buf);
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
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, w.in_proj_qkv, conv_dim, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, w.in_proj_z, val_dim, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, w.in_proj_a, hv, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, w.in_proj_b, hv, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, w.out_proj, d, val_dim, use_hint8_backbone);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, w.conv1d);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, w.a_log);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, w.dt_bias);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, w.norm_weight);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, w.mlp_gate, ff, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, w.mlp_up, ff, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, w.mlp_down, d, ff, use_hint8_backbone);
            },
            .full_attention => |*w| {
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, w.input_layernorm);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, w.post_attention_layernorm);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, w.q_proj, q_proj_out, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, w.k_proj, kv_dim, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, w.v_proj, kv_dim, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, w.o_proj, d, q_dim, use_hint8_backbone);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, w.q_norm);
                try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, w.k_norm);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, w.mlp_gate, ff, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, w.mlp_up, ff, d, use_hint8_backbone);
                try writer.writeLinearFromF32(std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, w.mlp_down, d, ff, use_hint8_backbone);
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

    if (vision_host) |vh| {
        try writer.writeFloatTensorFromF32("model.visual.patch_embed.proj.weight", vh.patch_embed_weight, vis_dtype);
        try writer.writeF32Tensor("model.visual.patch_embed.proj.bias", vh.patch_embed_bias);
        try writer.writeFloatTensorFromF32("model.visual.pos_embed.weight", vh.pos_embed, vis_dtype);

        for (vh.blocks, 0..) |*blk, bi| {
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.weight", .{bi}) catch return error.CorruptTensorTable, blk.norm1_weight);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.bias", .{bi}) catch return error.CorruptTensorTable, blk.norm1_bias);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.weight", .{bi}) catch return error.CorruptTensorTable, blk.qkv_weight, vis_dtype);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.bias", .{bi}) catch return error.CorruptTensorTable, blk.qkv_bias);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.weight", .{bi}) catch return error.CorruptTensorTable, blk.proj_weight, vis_dtype);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.bias", .{bi}) catch return error.CorruptTensorTable, blk.proj_bias);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.weight", .{bi}) catch return error.CorruptTensorTable, blk.norm2_weight);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.bias", .{bi}) catch return error.CorruptTensorTable, blk.norm2_bias);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{bi}) catch return error.CorruptTensorTable, blk.fc1_weight, vis_dtype);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{bi}) catch return error.CorruptTensorTable, blk.fc1_bias);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{bi}) catch return error.CorruptTensorTable, blk.fc2_weight, vis_dtype);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{bi}) catch return error.CorruptTensorTable, blk.fc2_bias);
        }

        try writer.writeF32Tensor("model.visual.merger.norm.weight", vh.merger_norm_weight);
        try writer.writeF32Tensor("model.visual.merger.norm.bias", vh.merger_norm_bias);
        try writer.writeFloatTensorFromF32("model.visual.merger.linear_fc1.weight", vh.merger_fc1_weight, vis_dtype);
        try writer.writeF32Tensor("model.visual.merger.linear_fc1.bias", vh.merger_fc1_bias);
        try writer.writeFloatTensorFromF32("model.visual.merger.linear_fc2.weight", vh.merger_fc2_weight, vis_dtype);
        try writer.writeF32Tensor("model.visual.merger.linear_fc2.bias", vh.merger_fc2_bias);
    }

    if (dflash2_host) |dfh| {
        try writer.writeFloatTensorFromF32("dflash2.fc.weight", dfh.fc, df_dtype);
        try writer.writeF32Tensor("dflash2.hidden_norm.weight", dfh.hidden_norm);
        try writer.writeF32Tensor("dflash2.norm.weight", dfh.norm);
        try writer.writeFloatTensorFromF32("dflash2.candidate_selector.hidden_projection.weight", dfh.selector_hidden_proj, df_dtype);
        try writer.writeFloatTensorFromF32("dflash2.candidate_selector.predecessor_codebook", dfh.predecessor_codebook, df_dtype);
        try writer.writeFloatTensorFromF32("dflash2.candidate_selector.successor_codebook", dfh.successor_codebook, df_dtype);

        for (dfh.layers, 0..) |*lw, li| {
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch return error.CorruptTensorTable, lw.input_layernorm);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.CorruptTensorTable, lw.post_attention_layernorm);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch return error.CorruptTensorTable, lw.attn_conv_base);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch return error.CorruptTensorTable, lw.attn_conv_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.q_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.k_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.v_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.o_proj, df_dtype);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.CorruptTensorTable, lw.q_norm);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.CorruptTensorTable, lw.k_norm);
            try writer.writeF32Tensor(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch return error.CorruptTensorTable, lw.mlp_conv_base);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch return error.CorruptTensorTable, lw.mlp_conv_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.gate_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.up_proj, df_dtype);
            try writer.writeFloatTensorFromF32(std.fmt.bufPrint(&nb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.CorruptTensorTable, lw.down_proj, df_dtype);
        }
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
        if (file_len < 4) return error.TruncatedFile;

        var hdr_bytes: [Q38P_HEADER_BYTES]u8 = @splat(0);
        const hdr_read_len: usize = @intCast(@min(file_len, @as(u64, Q38P_HEADER_BYTES)));
        try readPositionalChunked(file, io, 0, hdr_bytes[0..hdr_read_len]);
        if (!std.mem.eql(u8, hdr_bytes[0..4], &model.MAGIC)) return error.InvalidMagic;
        if (file_len < Q38P_HEADER_BYTES + Q38P_TRAILER_BYTES) return error.TruncatedFile;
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

        var saw_hint8 = false;
        var vision_tensor_count: u64 = 0;
        var drafter_tensor_count: u64 = 0;
        for (0..num_tensors) |i| {
            const eb: *const [Q38P_ENTRY_BYTES]u8 = @ptrCast(raw_table[i * Q38P_ENTRY_BYTES ..][0..Q38P_ENTRY_BYTES].ptr);
            entries[i] = try Q38pTensorEntry.decode(eb);
            if (entries[i].dtype == .hint8_pc) saw_hint8 = true;
            if (std.mem.startsWith(u8, entries[i].name(), "model.visual.")) vision_tensor_count += 1;
            if (std.mem.startsWith(u8, entries[i].name(), "dflash2.")) drafter_tensor_count += 1;
            const end_rel = std.math.add(u64, entries[i].data_offset, entries[i].byte_len) catch return error.ByteSizeOverflow;
            if (end_rel > header.total_data_bytes) return error.CorruptTensorTable;
            ranges[i] = .{ .start = entries[i].data_offset, .end = end_rel };
        }
        if (header.hasHint8Weights() != saw_hint8) return error.CorruptHeader;
        if (header.hasVision()) {
            header.toVisionMetadata().validate() catch return error.CorruptHeader;
            const expected_vis = std.math.add(
                u64,
                9,
                std.math.mul(u64, 12, @as(u64, header.vision_depth)) catch return error.ByteSizeOverflow,
            ) catch return error.ByteSizeOverflow;
            if (vision_tensor_count != expected_vis) return error.CorruptHeader;
        } else if (vision_tensor_count != 0) {
            return error.CorruptHeader;
        }
        if (header.hasDrafter()) {
            if (header.toDFlash2Config() == null) return error.CorruptHeader;
            const expected_df = std.math.add(
                u64,
                6,
                std.math.mul(u64, 15, @as(u64, header.dflash2_num_hidden_layers)) catch return error.ByteSizeOverflow,
            ) catch return error.ByteSizeOverflow;
            if (drafter_tensor_count != expected_df) return error.CorruptHeader;
        } else if (drafter_tensor_count != 0) {
            return error.CorruptHeader;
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

    fn streamFileRangeToGpuQueued(
        self: *const Q38pReader,
        device: *Device,
        stage: ?*Buffer,
        queue: ?*ParallelReadQueue,
        file_off: u64,
        dst: *Buffer,
        dst_off: u64,
        byte_len: usize,
        mode: StorageMode,
    ) Error!void {
        if (byte_len == 0) return;
        if (mode == .shared) {
            const dst_bytes = try dst.asBytesMut();
            const off_usize: usize = @intCast(dst_off);
            const slice = dst_bytes[off_usize .. off_usize + byte_len];
            if (queue) |q| {
                try q.enqueue(file_off, slice);
            } else {
                try readPositionalChunked(self.file, self.io, file_off, slice);
            }
            return;
        }
        const stg = stage orelse return error.BufferAllocationFailed;
        const stage_cap: usize = @intCast(stg.logical_bytes);
        var done: usize = 0;
        while (done < byte_len) {
            const take: usize = @min(stage_cap, byte_len - done);
            const stage_slice = (try stg.asBytesMut())[0..take];
            try readPositionalChunked(self.file, self.io, file_off + done, stage_slice);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(stg, 0, dst, dst_off + @as(u64, @intCast(done)), @intCast(take));
            _ = try cmd.commitAndWait(null, "q38p_direct_upload");
            done += take;
        }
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
        return self.uploadTensorDirectToGpuQueued(device, stage, null, name, expected_dtype, expected_bytes, mode);
    }

    fn uploadTensorDirectToGpuQueued(
        self: *const Q38pReader,
        device: *Device,
        stage: ?*Buffer,
        queue: ?*ParallelReadQueue,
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

        var buf = try device.allocBufferWithTier(size_usize, mode, .long_lived);
        errdefer buf.deinit();
        try self.streamFileRangeToGpuQueued(device, stage, queue, file_off, &buf, 0, size_usize, mode);
        return buf;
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
        return self.uploadLinearI8DirectToGpuQueued(device, stage, null, prefix, rows, cols, mode);
    }

    fn uploadLinearI8DirectToGpuQueued(
        self: *const Q38pReader,
        device: *Device,
        stage: ?*Buffer,
        queue: ?*ParallelReadQueue,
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

        var w_buf = try self.uploadTensorDirectToGpuQueued(device, stage, queue, q_name, .i8, w_bytes, mode);
        errdefer w_buf.deinit();
        const s_buf_gpu = try self.uploadTensorDirectToGpuQueued(device, stage, queue, s_name, .f32, s_bytes, mode);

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

    /// Streams 1..4 on-disk `hint8_b256` tensors DIRECTLY into one contiguous `StackedHint8Bank`
    /// GPU buffer pair (`weights` + `scales`) via direct shared read or staging blit — ZERO
    /// intermediate per-row `.i8` allocation and ZERO load-time GPU FWHT rotation!
    pub fn uploadStackedHint8BankDirectToGpu(
        self: *const Q38pReader,
        device: *Device,
        stage: *Buffer,
        names: []const []const u8,
        rows_list: []const usize,
        cols: usize,
        mode: StorageMode,
    ) Error!StackedHint8Bank {
        return self.uploadStackedHint8BankDirectToGpuQueued(device, stage, null, names, rows_list, cols, mode);
    }

    fn uploadStackedHint8BankDirectToGpuQueued(
        self: *const Q38pReader,
        device: *Device,
        stage: ?*Buffer,
        queue: ?*ParallelReadQueue,
        names: []const []const u8,
        rows_list: []const usize,
        cols: usize,
        mode: StorageMode,
    ) Error!StackedHint8Bank {
        if (names.len == 0 or names.len > 4 or names.len != rows_list.len) return error.CorruptTensorTable;
        const b = core.quant.HINT8_BLOCK_SIZE;
        if (cols == 0 or (cols % b) != 0) return error.TensorShapeMismatch;
        const num_blocks = cols / b;

        var entries: [4]*const Q38pTensorEntry = undefined;
        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };
        var slice_w_bytes: [4]usize = .{ 0, 0, 0, 0 };
        var slice_s_bytes: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        for (names, rows_list, 0..) |name, rows, i| {
            const entry = self.findTensor(name) orelse return error.MissingTensor;
            if (entry.dtype != .hint8_pc) return error.TensorDTypeMismatch;
            if (entry.ndim != 2 or entry.shape[0] != rows or entry.shape[1] != cols) {
                return error.TensorShapeMismatch;
            }
            const w_bytes = try core.quant.hint8WeightBytes(rows, cols);
            const s_bytes = try core.quant.hint8PcScaleBytes(rows, cols);
            const expected_total = try core.quant.hint8PcTotalBytes(rows, cols);
            if (entry.byte_len != expected_total) return error.TensorShapeMismatch;

            entries[i] = entry;
            slice_rows[i] = rows;
            slice_w_bytes[i] = w_bytes;
            slice_s_bytes[i] = s_bytes;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes = std.math.add(usize, total_w_bytes, w_bytes) catch return error.ByteSizeOverflow;

            const s_off: usize = @intCast(try checkedAlignUpU64(@intCast(total_s_bytes), HINT8_SLICE_ALIGN_BYTES));
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = std.math.add(usize, s_off, s_bytes) catch return error.ByteSizeOverflow;
        }

        var w_buf = try device.allocBufferWithTier(total_w_bytes, mode, .long_lived);
        errdefer w_buf.deinit();
        var s_buf = try device.allocBufferWithTier(total_s_bytes, mode, .long_lived);
        errdefer s_buf.deinit();
        if (mode == .shared) {
            const s_bytes_mut = try s_buf.asBytesMut();
            var prev_end: usize = 0;
            for (0..names.len) |i| {
                const s_off: usize = @intCast(scale_offsets[i]);
                if (s_off > prev_end) {
                    @memset(s_bytes_mut[prev_end..s_off], 0);
                }
                prev_end = s_off + slice_s_bytes[i];
            }
            if (total_s_bytes > prev_end) {
                @memset(s_bytes_mut[prev_end..total_s_bytes], 0);
            }
        }

        for (0..names.len) |i| {
            const file_off_w = self.header.data_offset + entries[i].data_offset;
            const file_off_s = file_off_w + @as(u64, @intCast(slice_w_bytes[i]));
            try self.streamFileRangeToGpuQueued(device, stage, queue, file_off_w, &w_buf, weight_offsets[i], slice_w_bytes[i], mode);
            try self.streamFileRangeToGpuQueued(device, stage, queue, file_off_s, &s_buf, scale_offsets[i], slice_s_bytes[i], mode);
        }

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .num_slices = names.len,
            .cols = cols,
            .num_blocks = num_blocks,
            .seed = core.quant.HINT8_DEFAULT_SEED,
            .is_per_channel = true,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }

    /// Streams a standalone on-disk `hint8_b256` tensor DIRECTLY into an owning `MetalW8A8HadamardMatrix`.
    pub fn uploadSingleHint8DirectToGpu(
        self: *const Q38pReader,
        device: *Device,
        stage: *Buffer,
        name: []const u8,
        rows: usize,
        cols: usize,
        mode: StorageMode,
    ) Error!MetalW8A8HadamardMatrix {
        return self.uploadSingleHint8DirectToGpuQueued(device, stage, null, name, rows, cols, mode);
    }

    fn uploadSingleHint8DirectToGpuQueued(
        self: *const Q38pReader,
        device: *Device,
        stage: ?*Buffer,
        queue: ?*ParallelReadQueue,
        name: []const u8,
        rows: usize,
        cols: usize,
        mode: StorageMode,
    ) Error!MetalW8A8HadamardMatrix {
        const entry = self.findTensor(name) orelse return error.MissingTensor;
        if (entry.dtype != .hint8_pc) return error.TensorDTypeMismatch;
        if (entry.ndim != 2 or entry.shape[0] != rows or entry.shape[1] != cols) {
            return error.TensorShapeMismatch;
        }
        const w_bytes = try core.quant.hint8WeightBytes(rows, cols);
        const s_bytes = try core.quant.hint8PcScaleBytes(rows, cols);
        const expected_total = try core.quant.hint8PcTotalBytes(rows, cols);
        if (entry.byte_len != expected_total) return error.TensorShapeMismatch;

        var w_buf = try device.allocBufferWithTier(w_bytes, mode, .long_lived);
        errdefer w_buf.deinit();
        var s_buf = try device.allocBufferWithTier(s_bytes, mode, .long_lived);
        errdefer s_buf.deinit();

        const file_off_w = self.header.data_offset + entry.data_offset;
        const file_off_s = file_off_w + @as(u64, @intCast(w_bytes));
        try self.streamFileRangeToGpuQueued(device, stage, queue, file_off_w, &w_buf, 0, w_bytes, mode);
        try self.streamFileRangeToGpuQueued(device, stage, queue, file_off_s, &s_buf, 0, s_bytes, mode);

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .rows = rows,
            .cols = cols,
            .num_blocks = cols / core.quant.HINT8_BLOCK_SIZE,
            .seed = core.quant.HINT8_DEFAULT_SEED,
            .owns_buffers = true,
            .is_per_channel = true,
        };
    }

    pub fn hasHint8Backbone(self: *const Q38pReader, cfg: *const Qwen38Config) bool {
        if (!self.header.hasHint8Weights() or !canUseHint8Backbone(cfg)) return false;
        if (cfg.num_hidden_layers == 0) return false;
        const probe_name: []const u8 = switch (cfg.layer_types[0]) {
            .linear_attention => "L0.in_qkv",
            .full_attention => "L0.q_proj",
        };
        const entry = self.findTensor(probe_name) orelse return false;
        return entry.dtype == .hint8_pc;
    }

    pub fn countHint8Tensors(self: *const Q38pReader) usize {
        var n: usize = 0;
        for (self.entries) |*e| {
            if (e.dtype == .hint8_pc) n += 1;
        }
        return n;
    }

    pub fn readTensorBytes(self: *const Q38pReader, entry: *const Q38pTensorEntry, dst: []u8) (Q38pError || Io.File.ReadPositionalError)!void {
        if (dst.len != entry.byte_len) return error.TensorShapeMismatch;
        const file_off = self.header.data_offset + entry.data_offset;
        try readPositionalChunked(self.file, self.io, file_off, dst);
    }

    pub fn readTensorRawSlice(
        self: *const Q38pReader,
        entry: *const Q38pTensorEntry,
        byte_off: u64,
        dst: []u8,
    ) (Q38pError || Io.File.ReadPositionalError)!void {
        if (dst.len == 0) return;
        const end_off = std.math.add(u64, byte_off, @as(u64, @intCast(dst.len))) catch return error.ByteSizeOverflow;
        if (end_off > entry.byte_len) return error.TensorShapeMismatch;
        const file_off = self.header.data_offset + entry.data_offset + byte_off;
        try readPositionalChunked(self.file, self.io, file_off, dst);
    }

    pub fn readTensorSliceAsF32(
        self: *const Q38pReader,
        name: []const u8,
        elem_offset: usize,
        dst: []f32,
    ) (Q38pError || Io.File.ReadPositionalError)!void {
        const entry = self.findTensor(name) orelse return error.MissingTensor;
        const total_elems = try entry.numElements();
        const end_elem = std.math.add(u64, @as(u64, @intCast(elem_offset)), @as(u64, @intCast(dst.len))) catch return error.ByteSizeOverflow;
        if (end_elem > total_elems) return error.TensorShapeMismatch;
        if (dst.len == 0) return;

        const base_off = self.header.data_offset + entry.data_offset;
        switch (entry.dtype) {
            .f32 => {
                const byte_off = std.math.mul(u64, @as(u64, @intCast(elem_offset)), @sizeOf(f32)) catch return error.ByteSizeOverflow;
                try readPositionalChunked(self.file, self.io, base_off + byte_off, std.mem.sliceAsBytes(dst));
            },
            .f16 => {
                var chunk_u16: [32768]u16 = undefined;
                var done: usize = 0;
                while (done < dst.len) {
                    const take: usize = @min(chunk_u16.len, dst.len - done);
                    const byte_off = std.math.mul(u64, @as(u64, @intCast(elem_offset + done)), @sizeOf(u16)) catch return error.ByteSizeOverflow;
                    try readPositionalChunked(self.file, self.io, base_off + byte_off, std.mem.sliceAsBytes(chunk_u16[0..take]));
                    for (0..take) |i| {
                        const h: f16 = @bitCast(chunk_u16[i]);
                        dst[done + i] = @floatCast(h);
                    }
                    done += take;
                }
            },
            else => return error.TensorDTypeMismatch,
        }
    }

    pub fn readTensorAsF32(
        self: *const Q38pReader,
        name: []const u8,
        dst: []f32,
    ) (Q38pError || Io.File.ReadPositionalError)!void {
        const entry = self.findTensor(name) orelse return error.MissingTensor;
        if (try entry.numElements() != dst.len) return error.TensorShapeMismatch;
        try self.readTensorSliceAsF32(name, 0, dst);
    }

    fn readVisionTensorCheckedRawQueued(
        self: *const Q38pReader,
        name: []const u8,
        expected_dtype: Q38pDType,
        expected_dims: []const usize,
        dst_bytes: []u8,
        dst_off: u64,
        prev_end: *usize,
        queue: *ParallelReadQueue,
    ) (Q38pError || std.mem.Allocator.Error)!void {
        const entry = self.findTensor(name) orelse return error.MissingTensor;
        if (entry.dtype != expected_dtype) return error.TensorDTypeMismatch;
        if (entry.ndim != expected_dims.len) return error.TensorShapeMismatch;
        for (expected_dims, 0..) |dim, i| {
            if (entry.shape[i] != dim) return error.TensorShapeMismatch;
        }
        const off_usize: usize = @intCast(dst_off);
        const len_usize: usize = std.math.cast(usize, entry.byte_len) orelse return error.ByteSizeOverflow;
        if (off_usize > prev_end.*) {
            @memset(dst_bytes[prev_end.*..off_usize], 0);
        }
        prev_end.* = off_usize + len_usize;
        try queue.enqueue(self.header.data_offset + entry.data_offset, dst_bytes[off_usize .. off_usize + len_usize]);
    }

    /// Streams the embedded Vision Tower (`model.visual.*`) straight from `.rfrt` into a single packed
    /// `Qwen38VisionMetalWeights` GPU buffer (matching on-disk `.f16` or `.f32` weight precision).
    pub fn loadVisionMetalWeights(
        self: *const Q38pReader,
        allocator: std.mem.Allocator,
        device: *Device,
        mode: StorageMode,
    ) Error!vision_mod.Qwen38VisionMetalWeights {
        return self.loadVisionMetalWeightsQueued(allocator, device, mode, null);
    }

    fn loadVisionMetalWeightsQueued(
        self: *const Q38pReader,
        allocator: std.mem.Allocator,
        device: *Device,
        mode: StorageMode,
        external_queue: ?*ParallelReadQueue,
    ) Error!vision_mod.Qwen38VisionMetalWeights {
        if (!self.header.hasVision()) return error.CorruptHeader;
        const meta = self.header.toVisionMetadata();
        try meta.validate();

        const checkedMul = struct {
            fn f(a: usize, b: usize) Q38pError!usize {
                return std.math.mul(usize, a, b) catch return error.ByteSizeOverflow;
            }
        }.f;

        const d = meta.hidden_size;
        const ff = meta.intermediate_size;
        const out_d = meta.out_hidden_size;
        const p2 = try checkedMul(meta.patch_size, meta.patch_size);
        const tp_p2 = try checkedMul(meta.temporal_patch_size, p2);
        const patch_in = try checkedMul(meta.in_channels, tp_p2);
        const merge_sq = try checkedMul(meta.spatial_merge_size, meta.spatial_merge_size);
        const merged_d = try checkedMul(d, merge_sq);

        const patch_w_elems = try checkedMul(d, patch_in);
        const pos_elems = try checkedMul(meta.num_position_embeddings, d);
        const d3 = try checkedMul(3, d);
        const qkv_w_elems = try checkedMul(d3, d);
        const dd_elems = try checkedMul(d, d);
        const ff_d_elems = try checkedMul(ff, d);
        const merged_sq_elems = try checkedMul(merged_d, merged_d);
        const mfc2_elems = try checkedMul(out_d, merged_d);

        const patch_entry = self.findTensor("model.visual.patch_embed.proj.weight") orelse return error.MissingTensor;
        const vis_precision: vision_mod.Qwen38VisionWeightPrecision = switch (patch_entry.dtype) {
            .f16 => .f16,
            .f32 => .f32,
            else => return error.TensorDTypeMismatch,
        };
        const mat_dtype: Q38pDType = switch (vis_precision) {
            .f16 => .f16,
            .f32 => .f32,
        };

        const SLICE_ALIGN: u64 = 16;
        const Planner = struct {
            cursor: u64 = 0,
            tensor_bytes: u64 = 0,

            fn reserveBytes(p: *@This(), bytes: u64) Q38pError!u64 {
                const aligned = try checkedAlignUpU64(p.cursor, SLICE_ALIGN);
                p.cursor = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
                p.tensor_bytes = std.math.add(u64, p.tensor_bytes, bytes) catch return error.ByteSizeOverflow;
                return aligned;
            }

            fn reserveF32(p: *@This(), elems: usize) Q38pError!u64 {
                const bytes = std.math.mul(u64, @as(u64, @intCast(elems)), @sizeOf(f32)) catch return error.ByteSizeOverflow;
                return p.reserveBytes(bytes);
            }

            fn reserveMat(p: *@This(), elems: usize, prec: vision_mod.Qwen38VisionWeightPrecision) Q38pError!u64 {
                const elem_sz: u64 = switch (prec) {
                    .f32 => @sizeOf(f32),
                    .f16 => @sizeOf(f16),
                };
                const bytes = std.math.mul(u64, @as(u64, @intCast(elems)), elem_sz) catch return error.ByteSizeOverflow;
                return p.reserveBytes(bytes);
            }
        };

        var planner = Planner{};
        const patch_w_off = try planner.reserveMat(patch_w_elems, vis_precision);
        const patch_b_off = try planner.reserveF32(d);
        const pos_off = try planner.reserveF32(pos_elems);

        const VisionBlockOffsets = std.meta.Elem(@FieldType(vision_mod.Qwen38VisionMetalWeights, "block_offsets"));
        const block_offsets = try allocator.alloc(VisionBlockOffsets, meta.depth);
        errdefer allocator.free(block_offsets);

        for (0..meta.depth) |bi| {
            block_offsets[bi] = .{
                .norm1_weight = try planner.reserveF32(d),
                .norm1_bias = try planner.reserveF32(d),
                .qkv_weight = try planner.reserveMat(qkv_w_elems, vis_precision),
                .qkv_bias = try planner.reserveF32(d3),
                .proj_weight = try planner.reserveMat(dd_elems, vis_precision),
                .proj_bias = try planner.reserveF32(d),
                .norm2_weight = try planner.reserveF32(d),
                .norm2_bias = try planner.reserveF32(d),
                .fc1_weight = try planner.reserveMat(ff_d_elems, vis_precision),
                .fc1_bias = try planner.reserveF32(ff),
                .fc2_weight = try planner.reserveMat(ff_d_elems, vis_precision),
                .fc2_bias = try planner.reserveF32(d),
            };
        }

        const mn_w_off = try planner.reserveF32(d);
        const mn_b_off = try planner.reserveF32(d);
        const mfc1_w_off = try planner.reserveMat(merged_sq_elems, vis_precision);
        const mfc1_b_off = try planner.reserveF32(merged_d);
        const mfc2_w_off = try planner.reserveMat(mfc2_elems, vis_precision);
        const mfc2_b_off = try planner.reserveF32(out_d);

        const total_bytes_u64 = @max(try checkedAlignUpU64(planner.cursor, SLICE_ALIGN), SLICE_ALIGN);
        const total_bytes: usize = std.math.cast(usize, total_bytes_u64) orelse return error.ByteSizeOverflow;

        var staging = try device.allocShared(total_bytes);
        errdefer staging.deinit();
        const dst_bytes = try staging.asBytesMut();

        // Only defer reads into the caller's queue when `mode == .shared` so `.private` blits see complete data.
        var local_queue = ParallelReadQueue.init(allocator);
        defer local_queue.deinit();
        const use_external = (mode == .shared and external_queue != null);
        const q: *ParallelReadQueue = if (use_external) external_queue.? else &local_queue;

        var prev_end: usize = 0;
        try self.readVisionTensorCheckedRawQueued("model.visual.patch_embed.proj.weight", mat_dtype, &.{ d, patch_in }, dst_bytes, patch_w_off, &prev_end, q);
        try self.readVisionTensorCheckedRawQueued("model.visual.patch_embed.proj.bias", .f32, &.{d}, dst_bytes, patch_b_off, &prev_end, q);

        // `pos_embed.weight` may be stored as `.f16` or `.f32` on disk, while the GPU kernel reads FP32.
        {
            const pos_entry = self.findTensor("model.visual.pos_embed.weight") orelse return error.MissingTensor;
            if (pos_entry.dtype != .f16 and pos_entry.dtype != .f32) return error.TensorDTypeMismatch;
            if (pos_entry.ndim != 2 or pos_entry.shape[0] != meta.num_position_embeddings or pos_entry.shape[1] != d) {
                return error.TensorShapeMismatch;
            }
            const pos_off_usize: usize = @intCast(pos_off);
            const pos_bytes = try checkedMul(pos_elems, @sizeOf(f32));
            if (pos_off_usize > prev_end) {
                @memset(dst_bytes[prev_end..pos_off_usize], 0);
            }
            prev_end = pos_off_usize + pos_bytes;
            if (pos_entry.dtype == .f32) {
                try q.enqueue(self.header.data_offset + pos_entry.data_offset, dst_bytes[pos_off_usize .. pos_off_usize + pos_bytes]);
            } else {
                const pos_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst_bytes[pos_off_usize .. pos_off_usize + pos_bytes]));
                try self.readTensorAsF32("model.visual.pos_embed.weight", pos_dst);
            }
        }

        var nb: [80]u8 = undefined;
        for (0..meta.depth) |bi| {
            const off = block_offsets[bi];
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.weight", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d}, dst_bytes, off.norm1_weight, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d}, dst_bytes, off.norm1_bias, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.weight", .{bi}) catch return error.CorruptTensorTable, mat_dtype, &.{ d3, d }, dst_bytes, off.qkv_weight, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d3}, dst_bytes, off.qkv_bias, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.weight", .{bi}) catch return error.CorruptTensorTable, mat_dtype, &.{ d, d }, dst_bytes, off.proj_weight, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d}, dst_bytes, off.proj_bias, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.weight", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d}, dst_bytes, off.norm2_weight, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d}, dst_bytes, off.norm2_bias, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{bi}) catch return error.CorruptTensorTable, mat_dtype, &.{ ff, d }, dst_bytes, off.fc1_weight, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{ff}, dst_bytes, off.fc1_bias, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{bi}) catch return error.CorruptTensorTable, mat_dtype, &.{ d, ff }, dst_bytes, off.fc2_weight, &prev_end, q);
            try self.readVisionTensorCheckedRawQueued(std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{bi}) catch return error.CorruptTensorTable, .f32, &.{d}, dst_bytes, off.fc2_bias, &prev_end, q);
        }

        try self.readVisionTensorCheckedRawQueued("model.visual.merger.norm.weight", .f32, &.{d}, dst_bytes, mn_w_off, &prev_end, q);
        try self.readVisionTensorCheckedRawQueued("model.visual.merger.norm.bias", .f32, &.{d}, dst_bytes, mn_b_off, &prev_end, q);
        try self.readVisionTensorCheckedRawQueued("model.visual.merger.linear_fc1.weight", mat_dtype, &.{ merged_d, merged_d }, dst_bytes, mfc1_w_off, &prev_end, q);
        try self.readVisionTensorCheckedRawQueued("model.visual.merger.linear_fc1.bias", .f32, &.{merged_d}, dst_bytes, mfc1_b_off, &prev_end, q);
        try self.readVisionTensorCheckedRawQueued("model.visual.merger.linear_fc2.weight", mat_dtype, &.{ out_d, merged_d }, dst_bytes, mfc2_w_off, &prev_end, q);
        try self.readVisionTensorCheckedRawQueued("model.visual.merger.linear_fc2.bias", .f32, &.{out_d}, dst_bytes, mfc2_b_off, &prev_end, q);

        if (total_bytes > prev_end) {
            @memset(dst_bytes[prev_end..total_bytes], 0);
        }

        if (!use_external) {
            try local_queue.execute(self.file, self.io);
        }

        const final_buf: Buffer = if (mode == .shared)
            staging
        else blk: {
            var priv = try device.allocPrivate(total_bytes);
            errdefer priv.deinit();
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(&staging, 0, &priv, 0, @intCast(total_bytes));
            _ = try cmd.commitAndWait(null, "q38p_upload_vision_weights");
            staging.deinit();
            break :blk priv;
        };

        return .{
            .allocator = allocator,
            .device = device,
            .config = meta,
            .precision = vis_precision,
            .storage_mode = mode,
            .buf = final_buf,
            .tensor_bytes = planner.tensor_bytes,
            .patch_embed_weight_off = patch_w_off,
            .patch_embed_bias_off = patch_b_off,
            .pos_embed_off = pos_off,
            .block_offsets = block_offsets,
            .merger_norm_weight_off = mn_w_off,
            .merger_norm_bias_off = mn_b_off,
            .merger_fc1_weight_off = mfc1_w_off,
            .merger_fc1_bias_off = mfc1_b_off,
            .merger_fc2_weight_off = mfc2_w_off,
            .merger_fc2_bias_off = mfc2_b_off,
        };
    }
};

pub const LoadQ38pOptions = struct {
    verify_checksum: bool = true,
    load_hybrid_coarse: bool = true,
    load_mtp: bool = true,
    load_coarse_enc_layers: bool = false,
    load_vision: bool = true,
    load_drafter: bool = true,
    /// Optional precision override for embedded DFlash-2 drafter weights (`null` = `.f32` if on-disk tensors are `.f32`, else `.i8`).
    drafter_precision: ?gdn_metal.WeightPrecision = null,
    storage_mode: StorageMode = .shared,
};

pub const LoadedQ38pMetal = struct {
    allocator: std.mem.Allocator,
    header: Q38pHeader,
    hcfg: Qwen38HybridPhotonConfig,
    weights: Qwen38MetalWeights,
    coarse_weights: ?HybridCoarseMetalWeights = null,
    mtp_weights: ?MtpMetalWeights = null,
    vision_weights: ?vision_mod.Qwen38VisionMetalWeights = null,
    dflash2_config: ?dflash2.DFlash2Config = null,
    dflash2_weights: ?dflash2.DFlash2MetalWeights = null,
    sha256: [32]u8,
    file_bytes: u64,

    pub fn deinit(self: *LoadedQ38pMetal) void {
        if (self.dflash2_weights) |*df| df.deinit();
        if (self.vision_weights) |*v| v.deinit();
        if (self.mtp_weights) |*m| m.deinit();
        if (self.coarse_weights) |*c| c.deinit();
        self.weights.deinit();
    }

    pub fn totalGpuWeightBytes(self: *const LoadedQ38pMetal) usize {
        var total = self.weights.totalWeightBytes();
        if (self.coarse_weights) |*c| total += c.totalWeightBytes();
        if (self.mtp_weights) |*m| total += m.totalWeightBytes();
        if (self.vision_weights) |*v| total += @intCast(v.totalWeightBytes());
        if (self.dflash2_weights) |*df| total += df.gpuByteLen();
        return total;
    }
};

/// Loads a canonical `RFRT v1` (`arch_tag = "qwen38-hybrid-photon"`) 8-bit checkpoint directly to Apple Silicon Metal GPU with zero FP32 weight expansion.
/// Supports loading BOTH Vanilla (`load_hybrid_coarse = false`) AND Hybrid PHOTON (`load_hybrid_coarse = true`)
/// plus optional native MTP-1 drafter from the exact same `.rfrt` file!
pub fn loadQ38pToMetal(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    path: []const u8,
    opts: LoadQ38pOptions,
) Error!LoadedQ38pMetal {
    var reader = try Q38pReader.open(allocator, io, path, opts.verify_checksum);
    defer reader.deinit();

    // On tighter-RAM Macs where caching the whole checkpoint file in macOS unified buffer cache
    // alongside the Metal weight buffers would cause memory pressure, bypass the OS file cache.
    const host_mem = device.queryHostMemory();
    if (host_mem.total_ram_bytes > 0 and reader.file_len *| 2 > host_mem.total_ram_bytes) {
        _ = std.c.fcntl(reader.file.handle, std.c.F.NOCACHE, @as(c_int, 1));
    }

    const hcfg = reader.header.toHybridConfig();

    // Single reusable 64 MiB shared staging buffer (only needed when explicitly requesting `.private`).
    var stage: ?Buffer = if (opts.storage_mode == .private) blk: {
        const max_stage: usize = @intCast(@min(reader.header.total_data_bytes, @as(u64, Q38P_IO_CHUNK_BYTES)));
        break :blk try device.allocShared(@max(@as(usize, 4096), max_stage));
    } else null;
    defer if (stage) |*s| s.deinit();
    const stage_ptr: ?*Buffer = if (stage) |*s| s else null;

    var read_queue = ParallelReadQueue.init(allocator);
    defer read_queue.deinit();
    const queue_ptr: ?*ParallelReadQueue = if (opts.storage_mode == .shared) &read_queue else null;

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
        var embed_tokens = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "embed_tokens", embed_dtype, embed_bytes, opts.storage_mode);
        errdefer embed_tokens.deinit();

        var final_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "final_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer final_norm.deinit();

        var lm_head = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "lm_head", cfg.vocab_size, d, opts.storage_mode);
        errdefer lm_head.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;

        if (reader.hasHint8Backbone(&cfg)) {
            errdefer {
                for (layers[0..built]) |*l| l.deinit();
                allocator.free(layers);
            }
            const banks = try allocator.alloc(Hint8LayerBanks, cfg.num_hidden_layers);
            errdefer {
                for (banks[0..built]) |*b| b.deinit();
                allocator.free(banks);
            }
            const w8_layers = try allocator.alloc(MetalW8A8LayerWeights, cfg.num_hidden_layers);
            errdefer allocator.free(w8_layers);

            var nb0: [80]u8 = undefined;
            var nb1: [80]u8 = undefined;
            var nb2: [80]u8 = undefined;
            var nb3: [80]u8 = undefined;
            for (0..cfg.num_hidden_layers) |li| {
                var in_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
                errdefer in_norm.deinit();
                var post_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
                errdefer post_norm.deinit();

                switch (cfg.layer_types[li]) {
                    .linear_attention => {
                        const n_qkv = std.fmt.bufPrint(&nb0, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable;
                        const n_z = std.fmt.bufPrint(&nb1, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable;
                        const n_a = std.fmt.bufPrint(&nb2, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable;
                        const n_b = std.fmt.bufPrint(&nb3, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable;
                        var in_bank = try reader.uploadStackedHint8BankDirectToGpuQueued(
                            device,
                            stage_ptr,
                            queue_ptr,
                            &.{ n_qkv, n_z, n_a, n_b },
                            &.{ conv_dim, val_dim, hv, hv },
                            d,
                            opts.storage_mode,
                        );
                        errdefer in_bank.deinit();

                        var out_p = try reader.uploadSingleHint8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, d, val_dim, opts.storage_mode);
                        errdefer out_p.deinit();
                        var conv1d = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(conv_dim * ck * @sizeOf(f32)), opts.storage_mode);
                        errdefer conv1d.deinit();
                        var a_log = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hv * @sizeOf(f32)), opts.storage_mode);
                        errdefer a_log.deinit();
                        var dt_bias = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hv * @sizeOf(f32)), opts.storage_mode);
                        errdefer dt_bias.deinit();
                        var norm_w = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(dv * @sizeOf(f32)), opts.storage_mode);
                        errdefer norm_w.deinit();

                        const n_mg = std.fmt.bufPrint(&nb0, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable;
                        const n_mu = std.fmt.bufPrint(&nb1, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable;
                        var mlp_gu = try reader.uploadStackedHint8BankDirectToGpuQueued(
                            device,
                            stage_ptr,
                            queue_ptr,
                            &.{ n_mg, n_mu },
                            &.{ ff, ff },
                            d,
                            opts.storage_mode,
                        );
                        errdefer mlp_gu.deinit();
                        const mlp_d = try reader.uploadSingleHint8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);

                        banks[li] = .{ .linear_attention = .{
                            .in_proj_bank = in_bank,
                            .out_proj = out_p,
                            .mlp_gate_up_bank = mlp_gu,
                            .mlp_down = mlp_d,
                        } };
                        layers[li] = .{ .linear_attention = .{
                            .input_layernorm = in_norm,
                            .post_attention_layernorm = post_norm,
                            .in_proj_qkv = undefined,
                            .in_proj_z = undefined,
                            .in_proj_a = undefined,
                            .in_proj_b = undefined,
                            .out_proj = undefined,
                            .conv1d = conv1d,
                            .a_log = a_log,
                            .dt_bias = dt_bias,
                            .norm_weight = norm_w,
                            .mlp_gate = undefined,
                            .mlp_up = undefined,
                            .mlp_down = undefined,
                        } };
                        Qwen38W8A8PrefillWeights.bindLayerViewsFromBank(&banks[li], &layers[li], &w8_layers[li]);
                    },
                    .full_attention => {
                        const n_q = std.fmt.bufPrint(&nb0, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable;
                        const n_k = std.fmt.bufPrint(&nb1, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable;
                        const n_v = std.fmt.bufPrint(&nb2, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable;
                        var qkv_bank = try reader.uploadStackedHint8BankDirectToGpuQueued(
                            device,
                            stage_ptr,
                            queue_ptr,
                            &.{ n_q, n_k, n_v },
                            &.{ q_proj_out, kv_dim, kv_dim },
                            d,
                            opts.storage_mode,
                        );
                        errdefer qkv_bank.deinit();

                        var o_p = try reader.uploadSingleHint8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, d, q_dim, opts.storage_mode);
                        errdefer o_p.deinit();
                        var q_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                        errdefer q_norm.deinit();
                        var k_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                        errdefer k_norm.deinit();

                        const n_mg = std.fmt.bufPrint(&nb0, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable;
                        const n_mu = std.fmt.bufPrint(&nb1, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable;
                        var mlp_gu = try reader.uploadStackedHint8BankDirectToGpuQueued(
                            device,
                            stage_ptr,
                            queue_ptr,
                            &.{ n_mg, n_mu },
                            &.{ ff, ff },
                            d,
                            opts.storage_mode,
                        );
                        errdefer mlp_gu.deinit();
                        const mlp_d = try reader.uploadSingleHint8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb0, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);

                        banks[li] = .{ .full_attention = .{
                            .qkv_bank = qkv_bank,
                            .o_proj = o_p,
                            .mlp_gate_up_bank = mlp_gu,
                            .mlp_down = mlp_d,
                        } };
                        layers[li] = .{ .full_attention = .{
                            .input_layernorm = in_norm,
                            .post_attention_layernorm = post_norm,
                            .q_proj = undefined,
                            .k_proj = undefined,
                            .v_proj = undefined,
                            .o_proj = undefined,
                            .q_norm = q_norm,
                            .k_norm = k_norm,
                            .mlp_gate = undefined,
                            .mlp_up = undefined,
                            .mlp_down = undefined,
                        } };
                        Qwen38W8A8PrefillWeights.bindLayerViewsFromBank(&banks[li], &layers[li], &w8_layers[li]);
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
                .w8a8_prefill = .{
                    .allocator = allocator,
                    .banks = banks,
                    .layers = w8_layers,
                },
            };
        }

        errdefer {
            for (layers[0..built]) |*l| l.deinit();
            allocator.free(layers);
        }

        var nb: [80]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var in_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.in_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
            errdefer in_norm.deinit();
            var post_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.post_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
            errdefer post_norm.deinit();

            switch (cfg.layer_types[li]) {
                .linear_attention => {
                    var in_qkv = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.in_qkv", .{li}) catch return error.CorruptTensorTable, conv_dim, d, opts.storage_mode);
                    errdefer in_qkv.deinit();
                    var in_z = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.in_z", .{li}) catch return error.CorruptTensorTable, val_dim, d, opts.storage_mode);
                    errdefer in_z.deinit();
                    var in_a = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.in_a", .{li}) catch return error.CorruptTensorTable, hv, d, opts.storage_mode);
                    errdefer in_a.deinit();
                    var in_b = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.in_b", .{li}) catch return error.CorruptTensorTable, hv, d, opts.storage_mode);
                    errdefer in_b.deinit();
                    var out_proj = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.out_proj", .{li}) catch return error.CorruptTensorTable, d, val_dim, opts.storage_mode);
                    errdefer out_proj.deinit();
                    var conv1d = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.conv1d", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(conv_dim * ck * @sizeOf(f32)), opts.storage_mode);
                    errdefer conv1d.deinit();
                    var a_log = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.a_log", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hv * @sizeOf(f32)), opts.storage_mode);
                    errdefer a_log.deinit();
                    var dt_bias = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.dt_bias", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hv * @sizeOf(f32)), opts.storage_mode);
                    errdefer dt_bias.deinit();
                    var norm_w = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.norm_w", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(dv * @sizeOf(f32)), opts.storage_mode);
                    errdefer norm_w.deinit();
                    var mlp_gate = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_gate.deinit();
                    var mlp_up = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_up.deinit();
                    const mlp_down = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);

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
                    var q_proj = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.q_proj", .{li}) catch return error.CorruptTensorTable, q_proj_out, d, opts.storage_mode);
                    errdefer q_proj.deinit();
                    var k_proj = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.k_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer k_proj.deinit();
                    var v_proj = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.v_proj", .{li}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer v_proj.deinit();
                    var o_proj = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.o_proj", .{li}) catch return error.CorruptTensorTable, d, q_dim, opts.storage_mode);
                    errdefer o_proj.deinit();
                    var q_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.q_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer q_norm.deinit();
                    var k_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.k_norm", .{li}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer k_norm.deinit();
                    var mlp_gate = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.mlp_gate", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_gate.deinit();
                    var mlp_up = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.mlp_up", .{li}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer mlp_up.deinit();
                    const mlp_down = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "L{d}.mlp_down", .{li}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);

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
        var converter_w = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.converter_w", exp_dim, d, opts.storage_mode);
        errdefer converter_w.deinit();
        var converter_b = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.converter_b", .f32, @intCast(exp_dim * @sizeOf(f32)), opts.storage_mode);
        errdefer converter_b.deinit();
        var enc_norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.enc_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer enc_norm.deinit();
        var enc_proj = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.enc_proj", d, d, opts.storage_mode);
        errdefer enc_proj.deinit();
        var idx_w_q = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.idx_w_q", .f32, @intCast(idx_total * d * @sizeOf(f32)), opts.storage_mode);
        errdefer idx_w_q.deinit();
        var idx_w_k = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.idx_w_k", .f32, @intCast(idx_total * d * @sizeOf(f32)), opts.storage_mode);
        errdefer idx_w_k.deinit();
        var idx_w_head = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "coarse.idx_w_head", .f32, @intCast(hcfg.indexer_heads * @sizeOf(f32)), opts.storage_mode);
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
                    var c_in = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.in_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_in.deinit();
                    var c_post = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.post_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_post.deinit();
                    var c_q = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.q_proj", .{ci}) catch return error.CorruptTensorTable, q_proj_out, d, opts.storage_mode);
                    errdefer c_q.deinit();
                    var c_k = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.k_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer c_k.deinit();
                    var c_v = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.v_proj", .{ci}) catch return error.CorruptTensorTable, kv_dim, d, opts.storage_mode);
                    errdefer c_v.deinit();
                    var c_o = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.o_proj", .{ci}) catch return error.CorruptTensorTable, d, q_dim, opts.storage_mode);
                    errdefer c_o.deinit();
                    var c_qn = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.q_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_qn.deinit();
                    var c_kn = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.k_norm", .{ci}) catch return error.CorruptTensorTable, .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
                    errdefer c_kn.deinit();
                    var c_mg = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.mlp_gate", .{ci}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer c_mg.deinit();
                    var c_mu = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.mlp_up", .{ci}) catch return error.CorruptTensorTable, ff, d, opts.storage_mode);
                    errdefer c_mu.deinit();
                    const c_md = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, std.fmt.bufPrint(&nb, "C{d}.mlp_down", .{ci}) catch return error.CorruptTensorTable, d, ff, opts.storage_mode);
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
        var pre_emb = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.pre_fc_emb", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer pre_emb.deinit();
        var pre_hid = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.pre_fc_hid", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer pre_hid.deinit();
        var fc = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.fc", d, 2 * d, opts.storage_mode);
        errdefer fc.deinit();
        var norm = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer norm.deinit();

        var m_in = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.in_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer m_in.deinit();
        var m_post = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.post_norm", .f32, @intCast(d * @sizeOf(f32)), opts.storage_mode);
        errdefer m_post.deinit();
        var m_q = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.q_proj", q_proj_out, d, opts.storage_mode);
        errdefer m_q.deinit();
        var m_k = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.k_proj", kv_dim, d, opts.storage_mode);
        errdefer m_k.deinit();
        var m_v = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.v_proj", kv_dim, d, opts.storage_mode);
        errdefer m_v.deinit();
        var m_o = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.o_proj", d, q_dim, opts.storage_mode);
        errdefer m_o.deinit();
        var m_qn = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.q_norm", .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
        errdefer m_qn.deinit();
        var m_kn = try reader.uploadTensorDirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.k_norm", .f32, @intCast(hd * @sizeOf(f32)), opts.storage_mode);
        errdefer m_kn.deinit();
        var m_mg = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.mlp_gate", ff, d, opts.storage_mode);
        errdefer m_mg.deinit();
        var m_mu = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.mlp_up", ff, d, opts.storage_mode);
        errdefer m_mu.deinit();
        const m_md = try reader.uploadLinearI8DirectToGpuQueued(device, stage_ptr, queue_ptr, "mtp.L0.mlp_down", d, ff, opts.storage_mode);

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

    // Optional embedded Vision Tower weights
    var vision_weights: ?vision_mod.Qwen38VisionMetalWeights = null;
    errdefer if (vision_weights) |*v| v.deinit();
    if (opts.load_vision and reader.header.hasVision()) {
        vision_weights = try reader.loadVisionMetalWeightsQueued(allocator, device, opts.storage_mode, queue_ptr);
    }

    // Overlap embedded DFlash-2 loading + quantization on a worker thread with the 8-thread
    // parallel `pread` of backbone/vision/MTP shared buffers (safe: all positional `pread`s are
    // read-only on `reader` and backbone buffers are already allocated before `read_queue.execute`).
    const want_df = opts.load_drafter and reader.header.hasDrafter();
    const DfLoadErr = dflash2.DFlash2Error || Q38pError || Io.File.ReadPositionalError;
    const DfLoadRes = DfLoadErr!dflash2.DFlash2MetalWeights;
    var df_res: ?DfLoadRes = null;
    const DfLoader = struct {
        fn run(
            a: std.mem.Allocator,
            dev: *Device,
            rdr: *const Q38pReader,
            prec: ?gdn_metal.WeightPrecision,
            mode: StorageMode,
            out: *?DfLoadRes,
        ) void {
            out.* = dflash2.DFlash2MetalWeights.loadFromQ38pReader(a, dev, rdr, prec, mode);
        }
    };
    const t_df = if (want_df and opts.storage_mode == .shared)
        std.Thread.spawn(.{}, DfLoader.run, .{ allocator, device, &reader, opts.drafter_precision, opts.storage_mode, &df_res }) catch null
    else
        null;

    var read_err: ?(Q38pError || Io.File.ReadPositionalError) = null;
    if (opts.storage_mode == .shared) {
        read_queue.execute(reader.file, reader.io) catch |err| {
            read_err = err;
        };
    }

    if (t_df) |t| {
        t.join();
    } else if (want_df and read_err == null) {
        DfLoader.run(allocator, device, &reader, opts.drafter_precision, opts.storage_mode, &df_res);
    }

    if (read_err) |err| {
        if (df_res) |r| {
            if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {}
        }
        return err;
    }

    var dflash2_config: ?dflash2.DFlash2Config = null;
    var dflash2_weights: ?dflash2.DFlash2MetalWeights = null;
    errdefer if (dflash2_weights) |*df| df.deinit();
    if (want_df) {
        const df_w = try df_res.?;
        dflash2_config = df_w.config;
        dflash2_weights = df_w;
    }

    return .{
        .allocator = allocator,
        .header = reader.header,
        .hcfg = hcfg,
        .weights = weights,
        .coarse_weights = coarse_weights,
        .mtp_weights = mtp_weights,
        .vision_weights = vision_weights,
        .dflash2_config = dflash2_config,
        .dflash2_weights = dflash2_weights,
        .sha256 = reader.sha256,
        .file_bytes = reader.file_len,
    };
}
