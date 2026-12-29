const std = @import("std");
const core = @import("../core/mod.zig");

pub const MAGIC: [4]u8 = "RFRT".*;
pub const GGUF_MAGIC: [4]u8 = "GGUF".*;
pub const FORMAT_VERSION: u32 = 1;

pub const FIXED_HEADER_SIZE: usize = 128;
pub const META_BASE_SIZE: usize = 48;
pub const LEVEL_META_SIZE: usize = 40;
pub const VISION_HEADER_SIZE: usize = 96;
pub const NOPE_MASK_PER_LEVEL_BYTES: usize = 16;
pub const HETERO_HEADER_SIZE: usize = 32;
pub const GDN_MASK_PER_LEVEL_BYTES: usize = 16;
pub const PAYLOAD_ALIGNMENT: usize = 64;
pub const PAYLOAD_ALIGNMENT_256: usize = 256;
pub const SHA256_SIZE: usize = 32;

pub const ARCH_TAG: []const u8 = "photon-hierarchical";
pub const ARCH_TAG_QWEN38_HYBRID: []const u8 = "qwen38-hybrid-photon";
pub const ARCH_TAG_QWEN4_MOE: []const u8 = "qwen4-moe";
pub const ARCH_TAG_MUSE_GLIMMER: []const u8 = "muse-glimmer";
pub const ARCH_TAG_INKLING2_LOOP: []const u8 = "inkling2-loop";
pub const ARCH_TAG_FIELD_LEN: usize = 32;
pub const SPEC_VERSION_FIELD_LEN: usize = 16;
pub const DEFAULT_SPEC_VERSION: []const u8 = "photon-spec-g0";

/// Canonical RFRT v1 tensor element/storage dtype enum (alias of `core.DType`, tags `0..12`).
pub const TensorDtype = core.DType;

pub const RfrtArchKind = enum {
    photon_hierarchical,
    qwen38_hybrid_photon,
    qwen4_moe,
    muse_glimmer,
    inkling2_loop,
};

pub const MAX_LEVELS: usize = 8;
pub const MAX_SPARSE_RECALL_K: u32 = 64;
pub const MAX_LIGHTNING_INDEXER_DIM: u32 = 1024;
pub const MAX_LIGHTNING_INDEXER_HEADS: u32 = 64;
pub const MAX_TENSOR_NAME_LEN: usize = 128;
pub const UNUSED_VISION_TOKEN_ID: u32 = 0xFFFF_FFFF;

/// Optional feature flag bits in the unified `RFRT` v1 header:
/// - bit 0: multimodal vision tower present (`VisionHeader` + `vision.*` tensors)
/// - bit 1: QKV attention projection biases present (`attn.{q,k,v}_bias` per layer)
/// - bit 2: per-head QK-RMSNorm weights present (`attn.{q,k}_norm` of shape `[head_dim]` per layer)
/// - bit 3: per-stack NoPE bitmasks present (`16 * num_levels` bytes appended to Section B)
/// - bit 4: Nyquist-clamped stride RoPE enabled on encoder stacks (`pos * S_l` for `S_l * w_i < pi`)
/// - bit 5: canonical HINT8 (`hint8_b256` or `hint8_pc`) 2D linear projection weights present
/// - bit 6: heterogeneous layer metadata present (32-byte `HeterogeneousHeader` + `16 * num_levels` GDN masks)
/// All unknown flag bits (`7..31`) MUST be zero (`error.UnsupportedFlags`).
pub const FLAG_HAS_VISION_TOWER: u32 = 1 << 0;
pub const FLAG_HAS_QKV_BIAS: u32 = 1 << 1;
pub const FLAG_HAS_QK_NORM: u32 = 1 << 2;
pub const FLAG_HAS_NOPE_MASK: u32 = 1 << 3;
pub const FLAG_HAS_STRIDE_ROPE: u32 = 1 << 4;
pub const FLAG_HAS_HINT8_WEIGHTS: u32 = 1 << 5;
pub const FLAG_HAS_HETEROGENEOUS_LAYERS: u32 = 1 << 6;
/// Shared RFRT v1 container-level flag (bit 16): checkpoint combines native non-BF16 trained weights
/// (`fp8_e4m3`, `fp8_ue8m0`, `fp4_e2m1_packed`) with dense or HINT8 tensors (hybrid native-quant paradigm).
pub const FLAG_HYBRID_NATIVE_QUANT: u32 = 1 << 16;
/// Shared RFRT v1 container-level flag (bit 17): Section D tensor payloads are 256-byte aligned
/// (`PAYLOAD_ALIGNMENT_256`) for zero-copy mmap of HINT8 / NVFP4 / MXFP8 banks.
pub const FLAG_PAYLOAD_ALIGN_256: u32 = 1 << 17;

/// Canonical `"photon-hierarchical"` flag bitmask (bits `0..6`).
pub const KNOWN_FLAGS_MASK: u32 = FLAG_HAS_VISION_TOWER |
    FLAG_HAS_QKV_BIAS |
    FLAG_HAS_QK_NORM |
    FLAG_HAS_NOPE_MASK |
    FLAG_HAS_STRIDE_ROPE |
    FLAG_HAS_HINT8_WEIGHTS |
    FLAG_HAS_HETEROGENEOUS_LAYERS;

/// Namespace grouping canonical RFRT v1 header flag bitmasks.
pub const HeaderFlags = struct {
    pub const HAS_VISION_TOWER: u32 = FLAG_HAS_VISION_TOWER;
    pub const HAS_QKV_BIAS: u32 = FLAG_HAS_QKV_BIAS;
    pub const HAS_QK_NORM: u32 = FLAG_HAS_QK_NORM;
    pub const HAS_NOPE_MASK: u32 = FLAG_HAS_NOPE_MASK;
    pub const HAS_STRIDE_ROPE: u32 = FLAG_HAS_STRIDE_ROPE;
    pub const HAS_HINT8_WEIGHTS: u32 = FLAG_HAS_HINT8_WEIGHTS;
    pub const HAS_HETEROGENEOUS_LAYERS: u32 = FLAG_HAS_HETEROGENEOUS_LAYERS;
    pub const HYBRID_NATIVE_QUANT: u32 = FLAG_HYBRID_NATIVE_QUANT;
    pub const PAYLOAD_ALIGN_256: u32 = FLAG_PAYLOAD_ALIGN_256;
    pub const CONTAINER_SHARED_MASK: u32 = FLAG_HYBRID_NATIVE_QUANT | FLAG_PAYLOAD_ALIGN_256;
};

/// 32-byte fixed wire header appended to Section B (after VisionHeader & NoPE masks)
/// iff `FLAG_HAS_HETEROGENEOUS_LAYERS` is set, immediately followed by `16 * num_levels`
/// bytes (`enc_gdn_mask: u64`, `dec_gdn_mask: u64` per level).
pub const HeterogeneousHeader = struct {
    attn_output_gate: u8 = 0,
    gdn_enabled: u8 = 0,
    reserved: [2]u8 = .{ 0, 0 },
    partial_rotary_factor: f32 = 1.0,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 128,
    linear_value_head_dim: u32 = 128,
    linear_conv_kernel_dim: u32 = 4,
    reserved2: u32 = 0,
};

pub const ModelIoError = error{
    UnsupportedFormatGguf,
    InvalidMagic,
    UnsupportedFormatVersion,
    UnsupportedFlags,
    InvalidHeader,
    UnsupportedArchitecture,
    InvalidMetadata,
    InvalidMetadataSize,
    InvalidHierarchyConfig,
    InvalidVisionConfig,
    ModelDoesNotSupportVision,
    InvalidAlignment,
    IntegerOverflow,
    TruncatedFile,
    TrailingData,
    NonZeroPadding,
    TruncatedTable,
    InvalidTableSize,
    InvalidTensorName,
    InvalidTensorEntry,
    TensorByteSizeMismatch,
    UnalignedTensorOffset,
    TensorOutOfBounds,
    DuplicateTensor,
    OverlappingTensorData,
    UnexpectedTensor,
    MissingTensor,
    TensorShapeMismatch,
    TensorDTypeMismatch,
    ParameterCountMismatch,
    ChecksumMismatch,
    TensorNotFound,
};

pub const ChunkerType = enum(u8) {
    concat = 0,
    rmsnorm_linear = 1,
    pos_linear = 2,
    linear = 3,

    pub fn fromTag(tag: u8) ModelIoError!ChunkerType {
        return switch (tag) {
            0 => .concat,
            1 => .rmsnorm_linear,
            2 => .pos_linear,
            3 => .linear,
            else => error.InvalidMetadata,
        };
    }
};

pub const StartLatentMode = enum(u8) {
    learned = 0,
    zeros = 1,

    pub fn fromTag(tag: u8) ModelIoError!StartLatentMode {
        return switch (tag) {
            0 => .learned,
            1 => .zeros,
            else => error.InvalidMetadata,
        };
    }
};

/// Logical residency group for Gate G4/G6 RecGen encoder release (PHOTON_SPEC.md §6.5)
/// and ADR-0001 dual post-prefill vision + lower-encoder release.
pub const WeightGroup = enum(u8) {
    lower_encoder = 0,
    top_encoder = 1,
    decoder_and_head = 2,
    vision_tower = 3,
};

pub const VisionArch = enum(u32) {
    siglip_vit = 1,
    qwen25_vit = 2,

    pub fn fromTag(tag: u32) ModelIoError!VisionArch {
        return switch (tag) {
            1 => .siglip_vit,
            2 => .qwen25_vit,
            else => error.InvalidVisionConfig,
        };
    }
};

pub const ProjectorType = enum(u8) {
    linear_no_bias = 0,
    linear_bias = 1,
    mlp_gelu_2layer = 2,

    pub fn fromTag(tag: u8) ModelIoError!ProjectorType {
        return switch (tag) {
            0 => .linear_no_bias,
            1 => .linear_bias,
            2 => .mlp_gelu_2layer,
            else => error.InvalidVisionConfig,
        };
    }
};

pub const VisionPosMode = enum(u8) {
    learned_2d = 0,
    rope_2d = 1,

    pub fn fromTag(tag: u8) ModelIoError!VisionPosMode {
        return switch (tag) {
            0 => .learned_2d,
            1 => .rope_2d,
            else => error.InvalidVisionConfig,
        };
    }
};

/// 96-byte optional Section B2 vision metadata header (present iff `FLAG_HAS_VISION_TOWER` is set).
pub const VisionHeader = struct {
    vision_arch: VisionArch = .siglip_vit,
    image_size: u32,
    patch_size: u32,
    spatial_merge_size: u32,
    vision_hidden_dim: u32,
    vision_layers: u32,
    vision_heads: u32,
    vision_mlp_dim: u32,
    image_token_id: u32,
    vision_norm_eps: f32 = 1e-6,
    projector_type: ProjectorType = .linear_no_bias,
    injection_level: u8 = 1,
    vision_pos_mode: VisionPosMode = .learned_2d,
    num_channels: u8 = 3,
    projector_hidden_dim: u32 = 0,
    image_mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    image_std: [3]f32 = .{ 0.5, 0.5, 0.5 },
    vision_start_token_id: u32 = UNUSED_VISION_TOKEN_ID,
    vision_end_token_id: u32 = UNUSED_VISION_TOKEN_ID,

    pub fn gridSize(self: *const VisionHeader) ModelIoError!u32 {
        if (self.patch_size == 0 or self.image_size == 0 or self.image_size % self.patch_size != 0) {
            return error.InvalidVisionConfig;
        }
        return self.image_size / self.patch_size;
    }

    pub fn numPatches(self: *const VisionHeader) ModelIoError!u64 {
        const g: u64 = try self.gridSize();
        return mulChecked(g, g);
    }

    pub fn mergedGridSize(self: *const VisionHeader) ModelIoError!u32 {
        if (self.spatial_merge_size == 0) return error.InvalidVisionConfig;
        const g = try self.gridSize();
        if (g % self.spatial_merge_size != 0) return error.InvalidVisionConfig;
        return g / self.spatial_merge_size;
    }

    pub fn numVisualTokens(self: *const VisionHeader) ModelIoError!u64 {
        const mg: u64 = try self.mergedGridSize();
        return mulChecked(mg, mg);
    }

    pub fn headDim(self: *const VisionHeader) ModelIoError!u32 {
        if (self.vision_heads == 0 or self.vision_hidden_dim == 0 or self.vision_hidden_dim % self.vision_heads != 0) {
            return error.InvalidVisionConfig;
        }
        return self.vision_hidden_dim / self.vision_heads;
    }

    pub fn projectorInputDim(self: *const VisionHeader) ModelIoError!u64 {
        if (self.spatial_merge_size == 0 or self.vision_hidden_dim == 0) return error.InvalidVisionConfig;
        const merge_sq = try mulChecked(self.spatial_merge_size, self.spatial_merge_size);
        return mulChecked(self.vision_hidden_dim, merge_sq);
    }

    /// Expected LM injection width for `injection_level`: `D_0_enc` if 0, else `D_{injection_level}`.
    pub fn targetInjectionDim(self: *const VisionHeader, meta: *const HierarchyMeta) ModelIoError!u32 {
        if (self.injection_level > meta.num_levels) return error.InvalidVisionConfig;
        if (self.injection_level == 0) return meta.enc_embed_dim;
        return meta.levels[self.injection_level - 1].hidden_dim;
    }

    pub fn validateForMeta(self: *const VisionHeader, meta: *const HierarchyMeta) ModelIoError!void {
        if (self.vision_arch != .siglip_vit) return error.InvalidVisionConfig;
        if (self.vision_pos_mode != .learned_2d) return error.InvalidVisionConfig;
        if (self.num_channels != 3) return error.InvalidVisionConfig;
        if (self.patch_size == 0 or self.spatial_merge_size == 0) return error.InvalidVisionConfig;

        const merge_stride = try mulChecked(self.patch_size, self.spatial_merge_size);
        if (self.image_size < merge_stride or (@as(u64, self.image_size) % merge_stride) != 0) {
            return error.InvalidVisionConfig;
        }
        _ = try self.numPatches();
        _ = try self.numVisualTokens();

        if (self.vision_hidden_dim < 2 or self.vision_heads == 0) return error.InvalidVisionConfig;
        if (self.vision_hidden_dim % self.vision_heads != 0) return error.InvalidVisionConfig;
        const hd = try self.headDim();
        if (hd < 2 or hd % 2 != 0) return error.InvalidVisionConfig;

        if (self.vision_layers == 0 or self.vision_mlp_dim == 0) return error.InvalidVisionConfig;
        if (self.image_token_id >= meta.vocab_size) return error.InvalidVisionConfig;
        if (self.vision_start_token_id != UNUSED_VISION_TOKEN_ID and self.vision_start_token_id >= meta.vocab_size) {
            return error.InvalidVisionConfig;
        }
        if (self.vision_end_token_id != UNUSED_VISION_TOKEN_ID and self.vision_end_token_id >= meta.vocab_size) {
            return error.InvalidVisionConfig;
        }

        if (!std.math.isFinite(self.vision_norm_eps) or self.vision_norm_eps <= 0.0) {
            return error.InvalidVisionConfig;
        }
        for (self.image_mean) |m| {
            if (!std.math.isFinite(m)) return error.InvalidVisionConfig;
        }
        for (self.image_std) |s| {
            if (!std.math.isFinite(s) or s <= 0.0) return error.InvalidVisionConfig;
        }

        if (self.injection_level > meta.num_levels) return error.InvalidVisionConfig;
        switch (self.projector_type) {
            .linear_no_bias, .linear_bias => {
                if (self.projector_hidden_dim != 0) return error.InvalidVisionConfig;
            },
            .mlp_gelu_2layer => {
                if (self.projector_hidden_dim == 0) return error.InvalidVisionConfig;
            },
        }

        const proj_in = try self.projectorInputDim();
        _ = std.math.cast(usize, proj_in) orelse return error.IntegerOverflow;
        _ = try self.targetInjectionDim(meta);

        const vision_params = try self.totalParameters(meta);
        _ = try mulChecked(vision_params, meta.dtype.byteSize());
        _ = try self.expectedTensorCount();
    }

    pub fn expectedTensorCount(self: *const VisionHeader) ModelIoError!usize {
        // patch_embed.{weight,bias} + post_ln.{weight,bias}
        var count: usize = 4;
        if (self.vision_pos_mode == .learned_2d) count += 1;
        const layer_tensors = std.math.mul(usize, self.vision_layers, 16) catch return error.IntegerOverflow;
        count = std.math.add(usize, count, layer_tensors) catch return error.IntegerOverflow;
        const proj_tensors: usize = switch (self.projector_type) {
            .linear_no_bias => 1,
            .linear_bias => 2,
            .mlp_gelu_2layer => 4,
        };
        return std.math.add(usize, count, proj_tensors) catch return error.IntegerOverflow;
    }

    /// Exact ViT encoder parameter count (excluding multimodal projector).
    pub fn visionTowerParameters(self: *const VisionHeader) ModelIoError!u64 {
        const d_v: u64 = self.vision_hidden_dim;
        const d_ff: u64 = self.vision_mlp_dim;
        const p: u64 = self.patch_size;
        const c: u64 = self.num_channels;
        const n_p = try self.numPatches();

        // patch_embed: [D_v, C, P, P] + [D_v]
        const patch_w = try mulChecked(d_v, try mulChecked(c, try mulChecked(p, p)));
        var total = try addChecked(patch_w, d_v);

        // pos_embed: [N_p, D_v]
        if (self.vision_pos_mode == .learned_2d) {
            total = try addChecked(total, try mulChecked(n_p, d_v));
        }

        // Per layer: 2 LNs (2*2*D_v) + QKVO (4*(D_v^2 + D_v)) + MLP (fc1: d_ff*D_v + d_ff, fc2: D_v*d_ff + D_v)
        const lns = try mulChecked(4, d_v);
        const qkvo_each = try addChecked(try mulChecked(d_v, d_v), d_v);
        const qkvo = try mulChecked(4, qkvo_each);
        const fc1 = try addChecked(try mulChecked(d_ff, d_v), d_ff);
        const fc2 = try addChecked(try mulChecked(d_v, d_ff), d_v);
        const per_layer = try addChecked(try addChecked(lns, qkvo), try addChecked(fc1, fc2));
        total = try addChecked(total, try mulChecked(self.vision_layers, per_layer));

        // post_ln: [D_v] weight + [D_v] bias
        total = try addChecked(total, try mulChecked(2, d_v));
        return total;
    }

    /// Exact multimodal projector parameter count for target LM dimension `proj_out_dim`.
    pub fn projectorParameters(self: *const VisionHeader, proj_out_dim: u64) ModelIoError!u64 {
        const proj_in = try self.projectorInputDim();
        return switch (self.projector_type) {
            .linear_no_bias => mulChecked(proj_out_dim, proj_in),
            .linear_bias => addChecked(try mulChecked(proj_out_dim, proj_in), proj_out_dim),
            .mlp_gelu_2layer => blk: {
                const hid: u64 = self.projector_hidden_dim;
                const fc1 = try addChecked(try mulChecked(hid, proj_in), hid);
                const fc2 = try addChecked(try mulChecked(proj_out_dim, hid), proj_out_dim);
                break :blk addChecked(fc1, fc2);
            },
        };
    }

    /// Combined vision tower + multimodal projector parameter count.
    pub fn totalParameters(self: *const VisionHeader, meta: *const HierarchyMeta) ModelIoError!u64 {
        const proj_out: u64 = try self.targetInjectionDim(meta);
        return addChecked(try self.visionTowerParameters(), try self.projectorParameters(proj_out));
    }

    pub fn eql(self: VisionHeader, other: VisionHeader) bool {
        if (self.vision_arch != other.vision_arch or
            self.image_size != other.image_size or
            self.patch_size != other.patch_size or
            self.spatial_merge_size != other.spatial_merge_size or
            self.vision_hidden_dim != other.vision_hidden_dim or
            self.vision_layers != other.vision_layers or
            self.vision_heads != other.vision_heads or
            self.vision_mlp_dim != other.vision_mlp_dim or
            self.image_token_id != other.image_token_id or
            @as(u32, @bitCast(self.vision_norm_eps)) != @as(u32, @bitCast(other.vision_norm_eps)) or
            self.projector_type != other.projector_type or
            self.injection_level != other.injection_level or
            self.vision_pos_mode != other.vision_pos_mode or
            self.num_channels != other.num_channels or
            self.projector_hidden_dim != other.projector_hidden_dim or
            self.vision_start_token_id != other.vision_start_token_id or
            self.vision_end_token_id != other.vision_end_token_id)
        {
            return false;
        }
        for (0..3) |c| {
            if (@as(u32, @bitCast(self.image_mean[c])) != @as(u32, @bitCast(other.image_mean[c]))) return false;
            if (@as(u32, @bitCast(self.image_std[c])) != @as(u32, @bitCast(other.image_std[c]))) return false;
        }
        return true;
    }
};

pub const Provenance = struct {
    is_synthetic_fixture: bool = false,
    seed: u64 = 0,
    spec_version_buf: [SPEC_VERSION_FIELD_LEN]u8 = blk: {
        var buf: [SPEC_VERSION_FIELD_LEN]u8 = @splat(0);
        for (DEFAULT_SPEC_VERSION, 0..) |c, i| buf[i] = c;
        break :blk buf;
    },
    spec_version_len: u8 = @intCast(DEFAULT_SPEC_VERSION.len),

    pub fn init(is_synthetic_fixture: bool, seed: u64, spec_version: []const u8) ModelIoError!Provenance {
        if (spec_version.len == 0 or spec_version.len > SPEC_VERSION_FIELD_LEN) {
            return error.InvalidMetadata;
        }
        var buf: [SPEC_VERSION_FIELD_LEN]u8 = @splat(0);
        for (spec_version, 0..) |c, i| {
            if (c < 0x20 or c > 0x7E) return error.InvalidMetadata;
            buf[i] = c;
        }
        return .{
            .is_synthetic_fixture = is_synthetic_fixture,
            .seed = seed,
            .spec_version_buf = buf,
            .spec_version_len = @intCast(spec_version.len),
        };
    }

    pub fn syntheticFixture(seed: u64) Provenance {
        return init(true, seed, DEFAULT_SPEC_VERSION) catch unreachable;
    }

    pub fn specVersion(self: *const Provenance) []const u8 {
        return self.spec_version_buf[0..self.spec_version_len];
    }

    pub fn eql(self: Provenance, other: Provenance) bool {
        return self.is_synthetic_fixture == other.is_synthetic_fixture and
            self.seed == other.seed and
            std.mem.eql(u8, self.specVersion(), other.specVersion());
    }
};

pub const LevelMeta = struct {
    chunk_size: u32,
    prefix_len: u32,
    hidden_dim: u32,
    d_ff: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    enc_layers: u32,
    dec_layers: u32,
    chunker_type: ChunkerType,
    /// Per-layer NoPE bitmask for `encoder` stack (bit `i == 1` => layer `i` skips RoPE).
    enc_nope_mask: u64 = 0,
    /// Per-layer NoPE bitmask for `decoder` stack (bit `i == 1` => layer `i` skips RoPE).
    dec_nope_mask: u64 = 0,
    /// Per-layer GDN bitmask for `encoder` stack (bit `i == 1` => layer `i` is `linear_attention`).
    enc_gdn_mask: u64 = 0,
    /// Per-layer GDN bitmask for `decoder` stack (bit `i == 1` => layer `i` is `linear_attention`).
    dec_gdn_mask: u64 = 0,

    pub fn encLayerUsesRope(self: LevelMeta, layer_idx: usize) bool {
        if (layer_idx >= 64) return true;
        return (self.enc_nope_mask & (@as(u64, 1) << @intCast(layer_idx))) == 0;
    }

    pub fn decLayerUsesRope(self: LevelMeta, layer_idx: usize) bool {
        if (layer_idx >= 64) return true;
        return (self.dec_nope_mask & (@as(u64, 1) << @intCast(layer_idx))) == 0;
    }

    pub fn encLayerIsGdn(self: LevelMeta, layer_idx: usize) bool {
        if (layer_idx >= 64) return false;
        return (self.enc_gdn_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    pub fn decLayerIsGdn(self: LevelMeta, layer_idx: usize) bool {
        if (layer_idx >= 64) return false;
        return (self.dec_gdn_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
    }

    pub fn eql(self: LevelMeta, other: LevelMeta) bool {
        return self.chunk_size == other.chunk_size and
            self.prefix_len == other.prefix_len and
            self.hidden_dim == other.hidden_dim and
            self.d_ff == other.d_ff and
            self.n_heads == other.n_heads and
            self.n_kv_heads == other.n_kv_heads and
            self.head_dim == other.head_dim and
            self.enc_layers == other.enc_layers and
            self.dec_layers == other.dec_layers and
            self.chunker_type == other.chunker_type and
            self.enc_nope_mask == other.enc_nope_mask and
            self.dec_nope_mask == other.dec_nope_mask and
            self.enc_gdn_mask == other.enc_gdn_mask and
            self.dec_gdn_mask == other.dec_gdn_mask;
    }
};

pub const UniformOptions = struct {
    vocab_size: u32,
    enc_embed_dim: u32,
    hidden_dim: u32,
    dec_embed_dim: ?u32 = null,
    d_ff: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_layers: u32,
    chunk_sizes: []const u32,
    prefix_lens: []const u32,
    chunker_types: ?[]const ChunkerType = null,
    max_seq_len: u32 = 0,
    rope_theta: f32 = 10000.0,
    norm_eps: f32 = 1e-5,
    start_latent_mode: StartLatentMode = .learned,
    dtype: core.DType = .f32,
    local_swa_window: u32 = 128,
    sparse_recall_top_k: u32 = 4,
    lightning_indexer_dim: u32 = 128,
    lightning_indexer_heads: u32 = 4,
    has_qkv_bias: bool = false,
    has_qk_norm: bool = false,
    enc_layers_per_level: ?[]const u32 = null,
    dec_layers_per_level: ?[]const u32 = null,
    enc_nope_masks: ?[]const u64 = null,
    dec_nope_masks: ?[]const u64 = null,
    use_stride_rope: bool = false,
    has_attn_output_gate: bool = false,
    partial_rotary_factor: f32 = 1.0,
    has_gdn_layers: bool = false,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 128,
    linear_value_head_dim: u32 = 128,
    linear_conv_kernel_dim: u32 = 4,
    enc_gdn_masks: ?[]const u64 = null,
    dec_gdn_masks: ?[]const u64 = null,
};

pub const HierarchyMeta = struct {
    num_levels: u32,
    vocab_size: u32,
    enc_embed_dim: u32,
    dec_embed_dim: u32,
    max_seq_len: u32 = 0,
    rope_theta: f32 = 10000.0,
    norm_eps: f32 = 1e-5,
    start_latent_mode: StartLatentMode = .learned,
    dtype: core.DType = .f32,
    local_swa_window: u32 = 128,
    sparse_recall_top_k: u32 = 4,
    lightning_indexer_dim: u32 = 128,
    lightning_indexer_heads: u32 = 4,
    has_qkv_bias: bool = false,
    has_qk_norm: bool = false,
    use_stride_rope: bool = false,
    has_attn_output_gate: bool = false,
    partial_rotary_factor: f32 = 1.0,
    has_gdn_layers: bool = false,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 128,
    linear_value_head_dim: u32 = 128,
    linear_conv_kernel_dim: u32 = 4,
    levels: [MAX_LEVELS]LevelMeta = @splat(zeroLevel()),

    pub fn hasAnyNopeMask(self: *const HierarchyMeta) bool {
        const n: usize = @min(@as(usize, self.num_levels), MAX_LEVELS);
        for (0..n) |lvl| {
            if (self.levels[lvl].enc_nope_mask != 0 or self.levels[lvl].dec_nope_mask != 0) {
                return true;
            }
        }
        return false;
    }

    pub fn hasAnyGdnMask(self: *const HierarchyMeta) bool {
        const n: usize = @min(@as(usize, self.num_levels), MAX_LEVELS);
        for (0..n) |lvl| {
            if (self.levels[lvl].enc_gdn_mask != 0 or self.levels[lvl].dec_gdn_mask != 0) {
                return true;
            }
        }
        return false;
    }

    pub fn isHeterogeneous(self: *const HierarchyMeta) bool {
        return self.has_attn_output_gate or self.has_gdn_layers or self.hasAnyGdnMask() or self.partial_rotary_factor != 1.0;
    }

    pub fn rotaryDim(self: *const HierarchyMeta, head_dim: u32) usize {
        const raw: f64 = @as(f64, @floatFromInt(head_dim)) * @as(f64, self.partial_rotary_factor);
        if (!std.math.isFinite(raw) or raw <= 0.0) return 0;
        const rounded: usize = @intFromFloat(@round(raw));
        return (rounded / 2) * 2;
    }

    pub fn gdnKeyDim(self: *const HierarchyMeta) u64 {
        return @as(u64, self.linear_num_key_heads) * @as(u64, self.linear_key_head_dim);
    }

    pub fn gdnValueDim(self: *const HierarchyMeta) u64 {
        return @as(u64, self.linear_num_value_heads) * @as(u64, self.linear_value_head_dim);
    }

    pub fn gdnConvDim(self: *const HierarchyMeta) u64 {
        return 2 * self.gdnKeyDim() + self.gdnValueDim();
    }

    pub fn encLayerIsGdn(self: *const HierarchyMeta, lvl: usize, layer_idx: usize) bool {
        if (!self.has_gdn_layers) return false;
        return self.levels[lvl].encLayerIsGdn(layer_idx);
    }

    pub fn decLayerIsGdn(self: *const HierarchyMeta, lvl: usize, layer_idx: usize) bool {
        if (!self.has_gdn_layers) return false;
        return self.levels[lvl].decLayerIsGdn(layer_idx);
    }

    pub fn zeroLevel() LevelMeta {
        return .{
            .chunk_size = 0,
            .prefix_len = 0,
            .hidden_dim = 0,
            .d_ff = 0,
            .n_heads = 0,
            .n_kv_heads = 0,
            .head_dim = 0,
            .enc_layers = 0,
            .dec_layers = 0,
            .chunker_type = .concat,
        };
    }

    pub fn initUniform(opts: UniformOptions) ModelIoError!HierarchyMeta {
        if (opts.chunk_sizes.len == 0 or opts.chunk_sizes.len > MAX_LEVELS) {
            return error.InvalidHierarchyConfig;
        }
        if (opts.prefix_lens.len != opts.chunk_sizes.len) {
            return error.InvalidHierarchyConfig;
        }
        if (opts.chunker_types) |cts| {
            if (cts.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }
        if (opts.enc_layers_per_level) |el| {
            if (el.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }
        if (opts.dec_layers_per_level) |dl| {
            if (dl.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }
        if (opts.enc_nope_masks) |em| {
            if (em.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }
        if (opts.dec_nope_masks) |dm| {
            if (dm.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }
        if (opts.enc_gdn_masks) |eg| {
            if (eg.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }
        if (opts.dec_gdn_masks) |dg| {
            if (dg.len != opts.chunk_sizes.len) return error.InvalidHierarchyConfig;
        }

        var meta = HierarchyMeta{
            .num_levels = @intCast(opts.chunk_sizes.len),
            .vocab_size = opts.vocab_size,
            .enc_embed_dim = opts.enc_embed_dim,
            .dec_embed_dim = opts.dec_embed_dim orelse opts.hidden_dim,
            .max_seq_len = opts.max_seq_len,
            .rope_theta = opts.rope_theta,
            .norm_eps = opts.norm_eps,
            .start_latent_mode = opts.start_latent_mode,
            .dtype = opts.dtype,
            .local_swa_window = opts.local_swa_window,
            .sparse_recall_top_k = opts.sparse_recall_top_k,
            .lightning_indexer_dim = opts.lightning_indexer_dim,
            .lightning_indexer_heads = opts.lightning_indexer_heads,
            .has_qkv_bias = opts.has_qkv_bias,
            .has_qk_norm = opts.has_qk_norm,
            .use_stride_rope = opts.use_stride_rope,
            .has_attn_output_gate = opts.has_attn_output_gate,
            .partial_rotary_factor = opts.partial_rotary_factor,
            .has_gdn_layers = opts.has_gdn_layers,
            .linear_num_key_heads = opts.linear_num_key_heads,
            .linear_num_value_heads = opts.linear_num_value_heads,
            .linear_key_head_dim = opts.linear_key_head_dim,
            .linear_value_head_dim = opts.linear_value_head_dim,
            .linear_conv_kernel_dim = opts.linear_conv_kernel_dim,
            .levels = @splat(zeroLevel()),
        };

        for (0..opts.chunk_sizes.len) |lvl| {
            const ct: ChunkerType = if (opts.chunker_types) |cts|
                cts[lvl]
            else if (lvl == 0)
                .concat
            else
                .rmsnorm_linear;

            meta.levels[lvl] = .{
                .chunk_size = opts.chunk_sizes[lvl],
                .prefix_len = opts.prefix_lens[lvl],
                .hidden_dim = opts.hidden_dim,
                .d_ff = opts.d_ff,
                .n_heads = opts.n_heads,
                .n_kv_heads = opts.n_kv_heads,
                .head_dim = opts.head_dim,
                .enc_layers = if (opts.enc_layers_per_level) |el| el[lvl] else opts.n_layers,
                .dec_layers = if (opts.dec_layers_per_level) |dl| dl[lvl] else opts.n_layers,
                .chunker_type = ct,
                .enc_nope_mask = if (opts.enc_nope_masks) |em| em[lvl] else 0,
                .dec_nope_mask = if (opts.dec_nope_masks) |dm| dm[lvl] else 0,
                .enc_gdn_mask = if (opts.enc_gdn_masks) |eg| eg[lvl] else 0,
                .dec_gdn_mask = if (opts.dec_gdn_masks) |dg| dg[lvl] else 0,
            };
        }

        try meta.validate();
        return meta;
    }

    pub fn activeLevels(self: *const HierarchyMeta) []const LevelMeta {
        const n: usize = @min(@as(usize, self.num_levels), MAX_LEVELS);
        return self.levels[0..n];
    }

    /// Input dimension feeding chunker at 0-based `lvl`: D_0_enc for lvl==0, else D_{lvl-1}.
    pub fn prevEncDim(self: *const HierarchyMeta, lvl: usize) u32 {
        return if (lvl == 0) self.enc_embed_dim else self.levels[lvl - 1].hidden_dim;
    }

    /// Hidden dimension of decoder stack G^(l) and converter U^(l) output at 0-based `lvl`.
    pub fn decHiddenDim(self: *const HierarchyMeta, lvl: usize) u32 {
        return if (lvl == 0) self.dec_embed_dim else self.levels[lvl - 1].hidden_dim;
    }

    /// Cumulative token stride C_{<= level_1based} = prod_{k=1..level_1based} C_k.
    pub fn cumStride(self: *const HierarchyMeta, level_1based: usize) ModelIoError!u64 {
        if (level_1based > self.num_levels) return error.InvalidHierarchyConfig;
        var prod: u64 = 1;
        for (0..level_1based) |lvl| {
            prod = std.math.mul(u64, prod, self.levels[lvl].chunk_size) catch return error.IntegerOverflow;
        }
        return prod;
    }

    /// Meta-context size B = C_{<= L}.
    pub fn metaContextSize(self: *const HierarchyMeta) ModelIoError!u64 {
        return self.cumStride(self.num_levels);
    }

    pub fn validate(self: *const HierarchyMeta) ModelIoError!void {
        if (self.num_levels == 0 or self.num_levels > MAX_LEVELS) {
            return error.InvalidHierarchyConfig;
        }
        if (self.vocab_size == 0 or self.enc_embed_dim == 0 or self.dec_embed_dim == 0) {
            return error.InvalidHierarchyConfig;
        }
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) {
            return error.InvalidHierarchyConfig;
        }
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0.0) {
            return error.InvalidHierarchyConfig;
        }
        if (!self.dtype.isFloatingPoint()) {
            return error.InvalidHierarchyConfig;
        }
        if (self.local_swa_window == 0) {
            return error.InvalidHierarchyConfig;
        }
        if (self.sparse_recall_top_k == 0 or self.sparse_recall_top_k > MAX_SPARSE_RECALL_K) {
            return error.InvalidHierarchyConfig;
        }
        if (self.lightning_indexer_dim == 0 or self.lightning_indexer_dim > MAX_LIGHTNING_INDEXER_DIM) {
            return error.InvalidHierarchyConfig;
        }
        if (self.lightning_indexer_heads == 0 or self.lightning_indexer_heads > MAX_LIGHTNING_INDEXER_HEADS) {
            return error.InvalidHierarchyConfig;
        }
        if (self.lightning_indexer_dim % self.lightning_indexer_heads != 0) {
            return error.InvalidHierarchyConfig;
        }

        if (!std.math.isFinite(self.partial_rotary_factor) or self.partial_rotary_factor <= 0.0 or self.partial_rotary_factor > 1.0) {
            return error.InvalidHierarchyConfig;
        }
        if (self.has_gdn_layers) {
            if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0 or
                (self.linear_num_value_heads % self.linear_num_key_heads) != 0)
            {
                return error.InvalidHierarchyConfig;
            }
            if (self.linear_key_head_dim == 0 or self.linear_key_head_dim > 256 or
                self.linear_value_head_dim == 0 or self.linear_value_head_dim > 256 or
                self.linear_conv_kernel_dim == 0 or self.linear_conv_kernel_dim > 8)
            {
                return error.InvalidHierarchyConfig;
            }
            const k_dim = try mulChecked(self.linear_num_key_heads, self.linear_key_head_dim);
            const v_dim = try mulChecked(self.linear_num_value_heads, self.linear_value_head_dim);
            _ = try addChecked(try mulChecked(2, k_dim), v_dim);
        }

        const b = try self.metaContextSize();
        if (self.max_seq_len != 0 and @as(u64, self.max_seq_len) < b) {
            return error.InvalidHierarchyConfig;
        }

        for (0..self.num_levels) |lvl| {
            const lm = self.levels[lvl];
            if (lm.chunk_size == 0 or lm.prefix_len == 0) return error.InvalidHierarchyConfig;
            if (lm.hidden_dim == 0 or lm.d_ff == 0) return error.InvalidHierarchyConfig;
            if (lm.n_heads == 0 or lm.n_kv_heads == 0) return error.InvalidHierarchyConfig;
            if (lm.n_heads % lm.n_kv_heads != 0) return error.InvalidHierarchyConfig;
            if (lm.head_dim < 2 or lm.head_dim % 2 != 0) return error.InvalidHierarchyConfig;
            const rdim = self.rotaryDim(lm.head_dim);
            if (rdim < 2 or rdim > lm.head_dim or (rdim % 2) != 0) return error.InvalidHierarchyConfig;
            if (lm.enc_layers == 0 or lm.dec_layers == 0) return error.InvalidHierarchyConfig;
            if (lm.enc_nope_mask != 0 and lm.enc_layers < 64) {
                const valid_enc_bits: u64 = (@as(u64, 1) << @intCast(lm.enc_layers)) - 1;
                if ((lm.enc_nope_mask & ~valid_enc_bits) != 0) return error.InvalidMetadata;
            }
            if (lm.dec_nope_mask != 0 and lm.dec_layers < 64) {
                const valid_dec_bits: u64 = (@as(u64, 1) << @intCast(lm.dec_layers)) - 1;
                if ((lm.dec_nope_mask & ~valid_dec_bits) != 0) return error.InvalidMetadata;
            }
            if (self.has_gdn_layers) {
                if (lm.enc_gdn_mask != 0 and lm.enc_layers < 64) {
                    const valid_enc_bits: u64 = (@as(u64, 1) << @intCast(lm.enc_layers)) - 1;
                    if ((lm.enc_gdn_mask & ~valid_enc_bits) != 0) return error.InvalidMetadata;
                }
                if (lm.dec_gdn_mask != 0 and lm.dec_layers < 64) {
                    const valid_dec_bits: u64 = (@as(u64, 1) << @intCast(lm.dec_layers)) - 1;
                    if ((lm.dec_gdn_mask & ~valid_dec_bits) != 0) return error.InvalidMetadata;
                }
            } else {
                if (lm.enc_gdn_mask != 0 or lm.dec_gdn_mask != 0) return error.InvalidMetadata;
            }

            // Checked head projections
            const q_dim = std.math.mul(u64, lm.n_heads, lm.head_dim) catch return error.IntegerOverflow;
            if (self.has_attn_output_gate) {
                _ = std.math.mul(u64, q_dim, 2) catch return error.IntegerOverflow;
            }
            _ = std.math.mul(u64, lm.n_kv_heads, lm.head_dim) catch return error.IntegerOverflow;

            // Checked chunker input dimension
            const prev_dim: u64 = self.prevEncDim(lvl);
            const flat_chunk_dim = std.math.mul(u64, lm.chunk_size, prev_dim) catch return error.IntegerOverflow;
            if (lm.chunker_type == .concat and flat_chunk_dim != lm.hidden_dim) {
                return error.InvalidHierarchyConfig;
            }

            // Checked converter output dimension
            const dec_dim: u64 = self.decHiddenDim(lvl);
            _ = std.math.mul(u64, lm.prefix_len, dec_dim) catch return error.IntegerOverflow;
        }

        // Verify exact parameter count and total payload byte size do not overflow.
        const total_params = try self.totalParameters();
        _ = std.math.mul(u64, total_params, self.dtype.byteSize()) catch return error.IntegerOverflow;
        _ = try self.expectedTensorCount();
    }

    pub fn expectedTensorCount(self: *const HierarchyMeta) ModelIoError!usize {
        if (self.num_levels == 0 or self.num_levels > MAX_LEVELS) return error.InvalidHierarchyConfig;
        // enc_embed, dec_embed, lm_head + lightning indexer (w_q, w_k, w_head) + optional start_latent
        var count: usize = 6;
        if (self.start_latent_mode == .learned) count += 1;

        const full_layer_tensors: usize = 9 +
            (if (self.has_qkv_bias) @as(usize, 3) else @as(usize, 0)) +
            (if (self.has_qk_norm) @as(usize, 2) else @as(usize, 0));
        // GDN layer: attn_norm(1) + 9 gdn tensors + ffn_norm(1) + 3 ffn tensors = 14
        const gdn_layer_tensors: usize = 14;

        for (0..self.num_levels) |lvl| {
            const lm = self.levels[lvl];
            const chunker_tensors: usize = switch (lm.chunker_type) {
                .concat => 0,
                .rmsnorm_linear => 3,
                .pos_linear => 3,
                .linear => 2,
            };
            var enc_gdn: usize = 0;
            var dec_gdn: usize = 0;
            if (self.has_gdn_layers) {
                for (0..lm.enc_layers) |li| {
                    if (self.encLayerIsGdn(lvl, li)) enc_gdn += 1;
                }
                for (0..lm.dec_layers) |li| {
                    if (self.decLayerIsGdn(lvl, li)) dec_gdn += 1;
                }
            }
            const enc_full = @as(usize, lm.enc_layers) - enc_gdn;
            const dec_full = @as(usize, lm.dec_layers) - dec_gdn;
            const enc_layer_tensors = std.math.add(
                usize,
                std.math.mul(usize, enc_full, full_layer_tensors) catch return error.IntegerOverflow,
                std.math.mul(usize, enc_gdn, gdn_layer_tensors) catch return error.IntegerOverflow,
            ) catch return error.IntegerOverflow;
            const dec_layer_tensors = std.math.add(
                usize,
                std.math.mul(usize, dec_full, full_layer_tensors) catch return error.IntegerOverflow,
                std.math.mul(usize, dec_gdn, gdn_layer_tensors) catch return error.IntegerOverflow,
            ) catch return error.IntegerOverflow;
            // +1 enc final_norm, +2 converter (weight+bias), +1 dec final_norm
            const level_total = blk: {
                var s = std.math.add(usize, chunker_tensors, enc_layer_tensors) catch return error.IntegerOverflow;
                s = std.math.add(usize, s, 1) catch return error.IntegerOverflow;
                s = std.math.add(usize, s, 2) catch return error.IntegerOverflow;
                s = std.math.add(usize, s, dec_layer_tensors) catch return error.IntegerOverflow;
                s = std.math.add(usize, s, 1) catch return error.IntegerOverflow;
                break :blk s;
            };
            count = std.math.add(usize, count, level_total) catch return error.IntegerOverflow;
        }
        return count;
    }

    /// Closed-form total parameter count matching PHOTON_SPEC.md §8.1.
    pub fn totalParameters(self: *const HierarchyMeta) ModelIoError!u64 {
        if (self.num_levels == 0 or self.num_levels > MAX_LEVELS) return error.InvalidHierarchyConfig;

        var total: u64 = 0;
        // Global embeddings & LM head (all strictly untied)
        total = try addChecked(total, try mulChecked(self.vocab_size, self.enc_embed_dim));
        total = try addChecked(total, try mulChecked(self.vocab_size, self.dec_embed_dim));
        total = try addChecked(total, try mulChecked(self.vocab_size, self.dec_embed_dim));

        if (self.start_latent_mode == .learned) {
            total = try addChecked(total, self.levels[self.num_levels - 1].hidden_dim);
        }
        {
            const top_dim: u64 = self.levels[self.num_levels - 1].hidden_dim;
            const w_qk = try mulChecked(2, try mulChecked(self.lightning_indexer_dim, top_dim));
            total = try addChecked(total, w_qk);
            total = try addChecked(total, self.lightning_indexer_heads);
        }

        for (0..self.num_levels) |lvl| {
            const lm = self.levels[lvl];
            const prev_dim: u64 = self.prevEncDim(lvl);
            const dec_dim: u64 = self.decHiddenDim(lvl);
            const d_l: u64 = lm.hidden_dim;
            const c_l: u64 = lm.chunk_size;
            const r_l: u64 = lm.prefix_len;
            const q_dim = try mulChecked(lm.n_heads, lm.head_dim);
            const kv_dim = try mulChecked(lm.n_kv_heads, lm.head_dim);
            const flat_chunk_dim = try mulChecked(c_l, prev_dim);

            // Chunker C^(l)
            const chunker_params: u64 = switch (lm.chunker_type) {
                .concat => 0,
                .rmsnorm_linear, .pos_linear => blk: {
                    const proj = try mulChecked(d_l, flat_chunk_dim);
                    const s1 = try addChecked(proj, flat_chunk_dim);
                    break :blk try addChecked(s1, d_l);
                },
                .linear => blk: {
                    const proj = try mulChecked(d_l, flat_chunk_dim);
                    break :blk try addChecked(proj, d_l);
                },
            };
            total = try addChecked(total, chunker_params);

            // Encoder F^(l)
            const enc_params = try heterogeneousStackParameters(
                self,
                d_l,
                lm.d_ff,
                q_dim,
                kv_dim,
                lm.head_dim,
                lm.enc_layers,
                lm.enc_gdn_mask,
            );
            total = try addChecked(total, enc_params);

            // Converter U^(l)
            const conv_out = try mulChecked(r_l, dec_dim);
            const conv_w = try mulChecked(conv_out, d_l);
            const conv_params = try addChecked(conv_w, conv_out);
            total = try addChecked(total, conv_params);

            // Decoder G^(l)
            const dec_params = try heterogeneousStackParameters(
                self,
                dec_dim,
                lm.d_ff,
                q_dim,
                kv_dim,
                lm.head_dim,
                lm.dec_layers,
                lm.dec_gdn_mask,
            );
            total = try addChecked(total, dec_params);
        }

        return total;
    }

    pub fn eql(self: *const HierarchyMeta, other: *const HierarchyMeta) bool {
        if (self.num_levels != other.num_levels or
            self.vocab_size != other.vocab_size or
            self.enc_embed_dim != other.enc_embed_dim or
            self.dec_embed_dim != other.dec_embed_dim or
            self.max_seq_len != other.max_seq_len or
            @as(u32, @bitCast(self.rope_theta)) != @as(u32, @bitCast(other.rope_theta)) or
            @as(u32, @bitCast(self.norm_eps)) != @as(u32, @bitCast(other.norm_eps)) or
            self.start_latent_mode != other.start_latent_mode or
            self.dtype != other.dtype or
            self.local_swa_window != other.local_swa_window or
            self.sparse_recall_top_k != other.sparse_recall_top_k or
            self.lightning_indexer_dim != other.lightning_indexer_dim or
            self.lightning_indexer_heads != other.lightning_indexer_heads or
            self.has_qkv_bias != other.has_qkv_bias or
            self.has_qk_norm != other.has_qk_norm or
            self.use_stride_rope != other.use_stride_rope or
            self.has_attn_output_gate != other.has_attn_output_gate or
            @as(u32, @bitCast(self.partial_rotary_factor)) != @as(u32, @bitCast(other.partial_rotary_factor)) or
            self.has_gdn_layers != other.has_gdn_layers or
            self.linear_num_key_heads != other.linear_num_key_heads or
            self.linear_num_value_heads != other.linear_num_value_heads or
            self.linear_key_head_dim != other.linear_key_head_dim or
            self.linear_value_head_dim != other.linear_value_head_dim or
            self.linear_conv_kernel_dim != other.linear_conv_kernel_dim)
        {
            return false;
        }
        for (0..self.num_levels) |lvl| {
            if (!self.levels[lvl].eql(other.levels[lvl])) return false;
        }
        return true;
    }

    // --- Recommended Tiny Deterministic Presets (PHOTON_SPEC.md §8.3) ---

    pub fn tinyL1() HierarchyMeta {
        return initUniform(.{
            .vocab_size = 64,
            .enc_embed_dim = 8,
            .hidden_dim = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 8,
            .n_layers = 2,
            .chunk_sizes = &.{4},
            .prefix_lens = &.{2},
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    pub fn tinyL2Uniform() HierarchyMeta {
        return initUniform(.{
            .vocab_size = 64,
            .enc_embed_dim = 8,
            .hidden_dim = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 8,
            .n_layers = 2,
            .chunk_sizes = &.{ 4, 4 },
            .prefix_lens = &.{ 2, 2 },
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    pub fn tinyL2Nonuniform() HierarchyMeta {
        return initUniform(.{
            .vocab_size = 64,
            .enc_embed_dim = 16,
            .hidden_dim = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 8,
            .n_layers = 2,
            .chunk_sizes = &.{ 2, 3 },
            .prefix_lens = &.{ 2, 1 },
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    pub fn tinyL3Nonuniform() HierarchyMeta {
        return initUniform(.{
            .vocab_size = 64,
            .enc_embed_dim = 16,
            .hidden_dim = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .chunk_sizes = &.{ 2, 3, 2 },
            .prefix_lens = &.{ 2, 2, 2 },
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    pub fn tinyL2ExactRec() HierarchyMeta {
        return initUniform(.{
            .vocab_size = 32,
            .enc_embed_dim = 8,
            .hidden_dim = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .chunk_sizes = &.{ 2, 2 },
            .prefix_lens = &.{ 2, 2 },
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 8,
            .lightning_indexer_heads = 2,
        }) catch unreachable;
    }

    // --- Published P1 Appendix D Presets (PHOTON_SPEC.md §8.2, Tables 16-18) ---

    pub fn published600M(start_latent_mode: StartLatentMode) HierarchyMeta {
        return initUniform(.{
            .vocab_size = 32000,
            .enc_embed_dim = 416,
            .hidden_dim = 1664,
            .d_ff = 4096,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 52,
            .n_layers = 4,
            .chunk_sizes = &.{ 4, 4 },
            .prefix_lens = &.{ 2, 2 },
            .max_seq_len = 2048,
            .start_latent_mode = start_latent_mode,
        }) catch unreachable;
    }

    pub fn published900M(start_latent_mode: StartLatentMode) HierarchyMeta {
        return initUniform(.{
            .vocab_size = 32000,
            .enc_embed_dim = 448,
            .hidden_dim = 1792,
            .d_ff = 4608,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 56,
            .n_layers = 5,
            .chunk_sizes = &.{ 4, 4 },
            .prefix_lens = &.{ 2, 2 },
            .max_seq_len = 2048,
            .start_latent_mode = start_latent_mode,
        }) catch unreachable;
    }

    pub fn published1_2B(start_latent_mode: StartLatentMode) HierarchyMeta {
        return initUniform(.{
            .vocab_size = 32000,
            .enc_embed_dim = 480,
            .hidden_dim = 1920,
            .d_ff = 5120,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 60,
            .n_layers = 6,
            .chunk_sizes = &.{ 4, 4 },
            .prefix_lens = &.{ 2, 2 },
            .max_seq_len = 2048,
            .start_latent_mode = start_latent_mode,
        }) catch unreachable;
    }
};

/// Clean aliases for downstream G2/G4/G5 bridging without circular dependencies.
pub const ModelSpec = HierarchyMeta;
pub const HierarchySpec = HierarchyMeta;

pub const ExpectedTensor = struct {
    name_buf: [MAX_TENSOR_NAME_LEN]u8,
    name_len: u16,
    dtype: core.DType,
    shape: core.Shape,
    group: WeightGroup,

    pub fn name(self: *const ExpectedTensor) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn byteSize(self: *const ExpectedTensor) core.CoreError!usize {
        return self.shape.byteSize(self.dtype);
    }
};

pub const ExpectedManifest = struct {
    allocator: std.mem.Allocator,
    tensors: []ExpectedTensor,

    pub fn deinit(self: *ExpectedManifest) void {
        self.allocator.free(self.tensors);
        self.tensors = &.{};
    }

    pub fn totalParameters(self: *const ExpectedManifest) ModelIoError!u64 {
        var total: u64 = 0;
        for (self.tensors) |*t| {
            const n = t.shape.numel() catch return error.IntegerOverflow;
            total = try addChecked(total, @intCast(n));
        }
        return total;
    }
};

pub const TensorEntry = struct {
    /// Name slice pointing into the validated checkpoint byte buffer.
    name: []const u8,
    dtype: core.DType,
    shape: core.Shape,
    desc: core.TensorDesc,
    /// Offset relative to `payload_offset` (guaranteed 64-byte aligned).
    payload_rel_offset: u64,
    byte_size: u64,
    group: WeightGroup,
};

fn addChecked(a: u64, b: u64) ModelIoError!u64 {
    return std.math.add(u64, a, b) catch error.IntegerOverflow;
}

fn mulChecked(a: u64, b: u64) ModelIoError!u64 {
    return std.math.mul(u64, a, b) catch error.IntegerOverflow;
}

fn heterogeneousStackParameters(
    meta: *const HierarchyMeta,
    hidden: u64,
    d_ff: u64,
    q_dim: u64,
    kv_dim: u64,
    head_dim: u64,
    n_layers: u64,
    gdn_mask: u64,
) ModelIoError!u64 {
    var n_gdn: u64 = 0;
    if (meta.has_gdn_layers) {
        for (0..@as(usize, @intCast(n_layers))) |li| {
            if (li < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(li))) != 0)) n_gdn += 1;
        }
    }
    const n_full = n_layers - n_gdn;
    var total: u64 = hidden; // final_norm

    if (n_full > 0) {
        const q_proj_out = if (meta.has_attn_output_gate) try mulChecked(2, q_dim) else q_dim;
        const w_q = try mulChecked(hidden, q_proj_out);
        const w_o = try mulChecked(hidden, q_dim);
        const k_v = try mulChecked(2, try mulChecked(hidden, kv_dim));
        const ffn = try mulChecked(3, try mulChecked(hidden, d_ff));
        const norms = try mulChecked(2, hidden);
        var per_full = try addChecked(try addChecked(w_q, w_o), try addChecked(k_v, try addChecked(ffn, norms)));
        if (meta.has_qkv_bias) {
            const qkv_bias = try addChecked(q_proj_out, try mulChecked(2, kv_dim));
            per_full = try addChecked(per_full, qkv_bias);
        }
        if (meta.has_qk_norm) {
            const qk_norm = try mulChecked(2, head_dim);
            per_full = try addChecked(per_full, qk_norm);
        }
        total = try addChecked(total, try mulChecked(n_full, per_full));
    }

    if (n_gdn > 0) {
        const conv_dim = meta.gdnConvDim();
        const val_dim = meta.gdnValueDim();
        const hv: u64 = meta.linear_num_value_heads;
        const dv: u64 = meta.linear_value_head_dim;
        const ck: u64 = meta.linear_conv_kernel_dim;

        const norms = try mulChecked(2, hidden);
        const w_qkv = try mulChecked(conv_dim, hidden);
        const w_z = try mulChecked(val_dim, hidden);
        const w_ab = try mulChecked(2, try mulChecked(hv, hidden));
        const w_out = try mulChecked(hidden, val_dim);
        const w_conv = try mulChecked(conv_dim, ck);
        const gdn_vecs = try addChecked(try mulChecked(2, hv), dv);
        const ffn = try mulChecked(3, try mulChecked(hidden, d_ff));

        var per_gdn = try addChecked(norms, w_qkv);
        per_gdn = try addChecked(per_gdn, w_z);
        per_gdn = try addChecked(per_gdn, w_ab);
        per_gdn = try addChecked(per_gdn, w_out);
        per_gdn = try addChecked(per_gdn, w_conv);
        per_gdn = try addChecked(per_gdn, gdn_vecs);
        per_gdn = try addChecked(per_gdn, ffn);
        total = try addChecked(total, try mulChecked(n_gdn, per_gdn));
    }

    return total;
}

fn makeExpected(
    dtype: core.DType,
    dims: []const usize,
    group: WeightGroup,
    comptime fmt: []const u8,
    args: anytype,
) (ModelIoError || core.CoreError)!ExpectedTensor {
    var name_buf: [MAX_TENSOR_NAME_LEN]u8 = @splat(0);
    const formatted = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;
    const shape = try core.Shape.init(dims);
    // Validate byte size eagerly against overflow.
    _ = try shape.byteSize(dtype);
    return .{
        .name_buf = name_buf,
        .name_len = @intCast(formatted.len),
        .dtype = dtype,
        .shape = shape,
        .group = group,
    };
}

/// Generates the exact canonical ordered manifest of all parameter tensors for `meta`
/// matching PHOTON_SPEC.md §3/§8 and CHECKPOINT_SCHEMA.md §3, and cross-checks total parameters.
pub fn generateExpectedManifest(
    allocator: std.mem.Allocator,
    meta: *const HierarchyMeta,
) (ModelIoError || core.CoreError || std.mem.Allocator.Error)!ExpectedManifest {
    return generateExpectedManifestWithVision(allocator, meta, null);
}

/// Generates the exact canonical ordered manifest of LM + optional vision tensors
/// matching `CHECKPOINT_SCHEMA.md` §3.
pub fn generateExpectedManifestWithVision(
    allocator: std.mem.Allocator,
    meta: *const HierarchyMeta,
    vision: ?*const VisionHeader,
) (ModelIoError || core.CoreError || std.mem.Allocator.Error)!ExpectedManifest {
    try meta.validate();
    const lm_count = try meta.expectedTensorCount();
    const vision_count: usize = if (vision) |vh| blk: {
        try vh.validateForMeta(meta);
        break :blk try vh.expectedTensorCount();
    } else 0;
    const expected_count = std.math.add(usize, lm_count, vision_count) catch return error.IntegerOverflow;
    const out = try allocator.alloc(ExpectedTensor, expected_count);
    errdefer allocator.free(out);

    var idx: usize = 0;
    const dt = meta.dtype;
    const v: usize = meta.vocab_size;

    const enc_embed_group: WeightGroup = if (meta.num_levels == 1) .top_encoder else .lower_encoder;
    out[idx] = try makeExpected(dt, &.{ v, meta.enc_embed_dim }, enc_embed_group, "enc_embed.weight", .{});
    idx += 1;

    out[idx] = try makeExpected(dt, &.{ v, meta.dec_embed_dim }, .decoder_and_head, "dec_embed.weight", .{});
    idx += 1;

    out[idx] = try makeExpected(dt, &.{ v, meta.dec_embed_dim }, .decoder_and_head, "lm_head.weight", .{});
    idx += 1;

    if (meta.start_latent_mode == .learned) {
        const top_dim: usize = meta.levels[meta.num_levels - 1].hidden_dim;
        out[idx] = try makeExpected(dt, &.{top_dim}, .decoder_and_head, "start_latent", .{});
        idx += 1;
    }

    {
        const top_dim: usize = meta.levels[meta.num_levels - 1].hidden_dim;
        const d_idx: usize = meta.lightning_indexer_dim;
        const h_idx: usize = meta.lightning_indexer_heads;
        out[idx] = try makeExpected(dt, &.{ d_idx, top_dim }, .decoder_and_head, "indexer.w_q", .{});
        idx += 1;
        out[idx] = try makeExpected(dt, &.{ d_idx, top_dim }, .decoder_and_head, "indexer.w_k", .{});
        idx += 1;
        out[idx] = try makeExpected(dt, &.{h_idx}, .decoder_and_head, "indexer.w_head", .{});
        idx += 1;
    }

    for (0..meta.num_levels) |lvl| {
        const l1: usize = lvl + 1;
        const lm = meta.levels[lvl];
        const prev_dim: usize = meta.prevEncDim(lvl);
        const dec_dim: usize = meta.decHiddenDim(lvl);
        const d_l: usize = lm.hidden_dim;
        const c_l: usize = lm.chunk_size;
        const r_l: usize = lm.prefix_len;
        const d_ff: usize = lm.d_ff;
        const q_dim: usize = std.math.mul(usize, lm.n_heads, lm.head_dim) catch return error.IntegerOverflow;
        const kv_dim: usize = std.math.mul(usize, lm.n_kv_heads, lm.head_dim) catch return error.IntegerOverflow;
        const flat_chunk_dim: usize = std.math.mul(usize, c_l, prev_dim) catch return error.IntegerOverflow;
        const conv_out_dim: usize = std.math.mul(usize, r_l, dec_dim) catch return error.IntegerOverflow;

        const enc_group: WeightGroup = if (lvl + 1 == meta.num_levels) .top_encoder else .lower_encoder;

        // 1. Context Chunker C^(l)
        switch (lm.chunker_type) {
            .concat => {},
            .rmsnorm_linear => {
                out[idx] = try makeExpected(dt, &.{flat_chunk_dim}, enc_group, "level.{d}.chunker.norm.weight", .{l1});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ d_l, flat_chunk_dim }, enc_group, "level.{d}.chunker.proj.weight", .{l1});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.chunker.proj.bias", .{l1});
                idx += 1;
            },
            .pos_linear => {
                out[idx] = try makeExpected(dt, &.{ c_l, prev_dim }, enc_group, "level.{d}.chunker.pos_emb", .{l1});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ d_l, flat_chunk_dim }, enc_group, "level.{d}.chunker.proj.weight", .{l1});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.chunker.proj.bias", .{l1});
                idx += 1;
            },
            .linear => {
                out[idx] = try makeExpected(dt, &.{ d_l, flat_chunk_dim }, enc_group, "level.{d}.chunker.proj.weight", .{l1});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.chunker.proj.bias", .{l1});
                idx += 1;
            },
        }

        // 2. Context Encoder F^(l)
        const head_dim: usize = lm.head_dim;
        const q_proj_out: usize = if (meta.has_attn_output_gate)
            std.math.mul(usize, q_dim, 2) catch return error.IntegerOverflow
        else
            q_dim;
        const gdn_conv_dim: usize = if (meta.has_gdn_layers) std.math.cast(usize, meta.gdnConvDim()) orelse return error.IntegerOverflow else 0;
        const gdn_val_dim: usize = if (meta.has_gdn_layers) std.math.cast(usize, meta.gdnValueDim()) orelse return error.IntegerOverflow else 0;
        const gdn_hv: usize = meta.linear_num_value_heads;
        const gdn_dv: usize = meta.linear_value_head_dim;
        const gdn_ck: usize = meta.linear_conv_kernel_dim;

        for (0..lm.enc_layers) |layer_i| {
            out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.encoder.layers.{d}.attn_norm.weight", .{ l1, layer_i });
            idx += 1;
            if (meta.encLayerIsGdn(lvl, layer_i)) {
                out[idx] = try makeExpected(dt, &.{ gdn_conv_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.gdn.in_proj_qkv", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_val_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.gdn.in_proj_z", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_hv, d_l }, enc_group, "level.{d}.encoder.layers.{d}.gdn.in_proj_b", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_hv, d_l }, enc_group, "level.{d}.encoder.layers.{d}.gdn.in_proj_a", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_conv_dim, gdn_ck }, enc_group, "level.{d}.encoder.layers.{d}.gdn.conv1d.weight", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{gdn_hv}, enc_group, "level.{d}.encoder.layers.{d}.gdn.a_log", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{gdn_hv}, enc_group, "level.{d}.encoder.layers.{d}.gdn.dt_bias", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{gdn_dv}, enc_group, "level.{d}.encoder.layers.{d}.gdn.norm.weight", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ d_l, gdn_val_dim }, enc_group, "level.{d}.encoder.layers.{d}.gdn.out_proj", .{ l1, layer_i });
                idx += 1;
            } else {
                out[idx] = try makeExpected(dt, &.{ q_proj_out, d_l }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_q", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ kv_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_k", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ kv_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_v", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ d_l, q_dim }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_o", .{ l1, layer_i });
                idx += 1;
                if (meta.has_qkv_bias) {
                    out[idx] = try makeExpected(dt, &.{q_proj_out}, enc_group, "level.{d}.encoder.layers.{d}.attn.q_bias", .{ l1, layer_i });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{kv_dim}, enc_group, "level.{d}.encoder.layers.{d}.attn.k_bias", .{ l1, layer_i });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{kv_dim}, enc_group, "level.{d}.encoder.layers.{d}.attn.v_bias", .{ l1, layer_i });
                    idx += 1;
                }
                if (meta.has_qk_norm) {
                    out[idx] = try makeExpected(dt, &.{head_dim}, enc_group, "level.{d}.encoder.layers.{d}.attn.q_norm", .{ l1, layer_i });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{head_dim}, enc_group, "level.{d}.encoder.layers.{d}.attn.k_norm", .{ l1, layer_i });
                    idx += 1;
                }
            }
            out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.encoder.layers.{d}.ffn_norm.weight", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_ff, d_l }, enc_group, "level.{d}.encoder.layers.{d}.ffn.w_gate", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_ff, d_l }, enc_group, "level.{d}.encoder.layers.{d}.ffn.w_up", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_l, d_ff }, enc_group, "level.{d}.encoder.layers.{d}.ffn.w_down", .{ l1, layer_i });
            idx += 1;
        }
        out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.encoder.final_norm.weight", .{l1});
        idx += 1;

        // 3. Context Converter U^(l)
        out[idx] = try makeExpected(dt, &.{ conv_out_dim, d_l }, .decoder_and_head, "level.{d}.converter.weight", .{l1});
        idx += 1;
        out[idx] = try makeExpected(dt, &.{conv_out_dim}, .decoder_and_head, "level.{d}.converter.bias", .{l1});
        idx += 1;

        // 4. Context Decoder G^(l)
        for (0..lm.dec_layers) |layer_i| {
            out[idx] = try makeExpected(dt, &.{dec_dim}, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn_norm.weight", .{ l1, layer_i });
            idx += 1;
            if (meta.decLayerIsGdn(lvl, layer_i)) {
                out[idx] = try makeExpected(dt, &.{ gdn_conv_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.in_proj_qkv", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_val_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.in_proj_z", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_hv, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.in_proj_b", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_hv, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.in_proj_a", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ gdn_conv_dim, gdn_ck }, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.conv1d.weight", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{gdn_hv}, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.a_log", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{gdn_hv}, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.dt_bias", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{gdn_dv}, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.norm.weight", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ dec_dim, gdn_val_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.gdn.out_proj", .{ l1, layer_i });
                idx += 1;
            } else {
                out[idx] = try makeExpected(dt, &.{ q_proj_out, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_q", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ kv_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_k", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ kv_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_v", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ dec_dim, q_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_o", .{ l1, layer_i });
                idx += 1;
                if (meta.has_qkv_bias) {
                    out[idx] = try makeExpected(dt, &.{q_proj_out}, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.q_bias", .{ l1, layer_i });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{kv_dim}, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.k_bias", .{ l1, layer_i });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{kv_dim}, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.v_bias", .{ l1, layer_i });
                    idx += 1;
                }
                if (meta.has_qk_norm) {
                    out[idx] = try makeExpected(dt, &.{head_dim}, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.q_norm", .{ l1, layer_i });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{head_dim}, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.k_norm", .{ l1, layer_i });
                    idx += 1;
                }
            }
            out[idx] = try makeExpected(dt, &.{dec_dim}, .decoder_and_head, "level.{d}.decoder.layers.{d}.ffn_norm.weight", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_ff, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.ffn.w_gate", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_ff, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.ffn.w_up", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ dec_dim, d_ff }, .decoder_and_head, "level.{d}.decoder.layers.{d}.ffn.w_down", .{ l1, layer_i });
            idx += 1;
        }
        out[idx] = try makeExpected(dt, &.{dec_dim}, .decoder_and_head, "level.{d}.decoder.final_norm.weight", .{l1});
        idx += 1;
    }

    if (vision) |vh| {
        const d_v: usize = vh.vision_hidden_dim;
        const d_ff_v: usize = vh.vision_mlp_dim;
        const patch: usize = vh.patch_size;
        const ch: usize = vh.num_channels;
        const n_p: usize = std.math.cast(usize, try vh.numPatches()) orelse return error.IntegerOverflow;
        const proj_in: usize = std.math.cast(usize, try vh.projectorInputDim()) orelse return error.IntegerOverflow;
        const proj_out: usize = try vh.targetInjectionDim(meta);

        out[idx] = try makeExpected(dt, &.{ d_v, ch, patch, patch }, .vision_tower, "vision.patch_embed.weight", .{});
        idx += 1;
        out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.patch_embed.bias", .{});
        idx += 1;

        if (vh.vision_pos_mode == .learned_2d) {
            out[idx] = try makeExpected(dt, &.{ n_p, d_v }, .vision_tower, "vision.pos_embed.weight", .{});
            idx += 1;
        }

        for (0..vh.vision_layers) |layer_i| {
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.ln1.weight", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.ln1.bias", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_v, d_v }, .vision_tower, "vision.layers.{d}.attn.w_q", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.attn.b_q", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_v, d_v }, .vision_tower, "vision.layers.{d}.attn.w_k", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.attn.b_k", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_v, d_v }, .vision_tower, "vision.layers.{d}.attn.w_v", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.attn.b_v", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_v, d_v }, .vision_tower, "vision.layers.{d}.attn.w_o", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.attn.b_o", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.ln2.weight", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.ln2.bias", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_ff_v, d_v }, .vision_tower, "vision.layers.{d}.mlp.fc1.weight", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_ff_v}, .vision_tower, "vision.layers.{d}.mlp.fc1.bias", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_v, d_ff_v }, .vision_tower, "vision.layers.{d}.mlp.fc2.weight", .{layer_i});
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.layers.{d}.mlp.fc2.bias", .{layer_i});
            idx += 1;
        }

        out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.post_ln.weight", .{});
        idx += 1;
        out[idx] = try makeExpected(dt, &.{d_v}, .vision_tower, "vision.post_ln.bias", .{});
        idx += 1;

        switch (vh.projector_type) {
            .linear_no_bias => {
                out[idx] = try makeExpected(dt, &.{ proj_out, proj_in }, .vision_tower, "vision.projector.weight", .{});
                idx += 1;
            },
            .linear_bias => {
                out[idx] = try makeExpected(dt, &.{ proj_out, proj_in }, .vision_tower, "vision.projector.weight", .{});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{proj_out}, .vision_tower, "vision.projector.bias", .{});
                idx += 1;
            },
            .mlp_gelu_2layer => {
                const proj_hid: usize = vh.projector_hidden_dim;
                out[idx] = try makeExpected(dt, &.{ proj_hid, proj_in }, .vision_tower, "vision.projector.fc1.weight", .{});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{proj_hid}, .vision_tower, "vision.projector.fc1.bias", .{});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ proj_out, proj_hid }, .vision_tower, "vision.projector.fc2.weight", .{});
                idx += 1;
                out[idx] = try makeExpected(dt, &.{proj_out}, .vision_tower, "vision.projector.fc2.bias", .{});
                idx += 1;
            },
        }
    }

    std.debug.assert(idx == expected_count);

    const manifest = ExpectedManifest{
        .allocator = allocator,
        .tensors = out,
    };

    const sum_params = try manifest.totalParameters();
    var formula_params = try meta.totalParameters();
    if (vision) |vh| {
        formula_params = try addChecked(formula_params, try vh.totalParameters(meta));
    }
    if (sum_params != formula_params) {
        return error.ParameterCountMismatch;
    }

    return manifest;
}

pub fn alignUpU64(value: u64, alignment: u64) ModelIoError!u64 {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
    const mask = alignment - 1;
    const bumped = std.math.add(u64, value, mask) catch return error.IntegerOverflow;
    return bumped & ~mask;
}

/// Aligns `value` up to `PAYLOAD_ALIGNMENT_256` (256 bytes) for zero-copy HINT8/NVFP4/MXFP8 mmap slices.
pub fn alignUp256(value: u64) ModelIoError!u64 {
    return alignUpU64(value, PAYLOAD_ALIGNMENT_256);
}

/// Returns true iff `alignment` is a supported RFRT v1 Section D payload alignment (`64` or `256` bytes).
pub fn isSupportedPayloadAlignment(alignment: u32) bool {
    return alignment == PAYLOAD_ALIGNMENT or alignment == PAYLOAD_ALIGNMENT_256;
}

fn matchArchTag(field: *const [ARCH_TAG_FIELD_LEN]u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, field[0..tag.len], tag)) return false;
    for (field[tag.len..]) |b| {
        if (b != 0) return false;
    }
    return true;
}

/// Peeks the unified `RFRT` v1 fixed header (`header_bytes.len >= 48`), validates `"RFRT"` magic
/// and `FORMAT_VERSION == 1`, and dispatches the 32-byte `arch_tag` at offset `16..48`.
pub fn peekRfrtArchKind(header_bytes: []const u8) ModelIoError!RfrtArchKind {
    if (header_bytes.len >= 4 and std.mem.eql(u8, header_bytes[0..4], &GGUF_MAGIC)) {
        return error.UnsupportedFormatGguf;
    }
    if (header_bytes.len < 4) return error.TruncatedFile;
    if (!std.mem.eql(u8, header_bytes[0..4], &MAGIC)) return error.InvalidMagic;
    if (header_bytes.len < 8) return error.TruncatedFile;

    const format_version = std.mem.readInt(u32, header_bytes[4..8], .little);
    if (format_version != FORMAT_VERSION) return error.UnsupportedFormatVersion;
    if (header_bytes.len < 48) return error.TruncatedFile;

    const field: *const [ARCH_TAG_FIELD_LEN]u8 = header_bytes[16..48];
    if (matchArchTag(field, ARCH_TAG)) return .photon_hierarchical;
    if (matchArchTag(field, ARCH_TAG_QWEN38_HYBRID)) return .qwen38_hybrid_photon;
    if (matchArchTag(field, ARCH_TAG_QWEN4_MOE)) return .qwen4_moe;
    if (matchArchTag(field, ARCH_TAG_MUSE_GLIMMER)) return .muse_glimmer;
    if (matchArchTag(field, ARCH_TAG_INKLING2_LOOP)) return .inkling2_loop;
    return error.UnsupportedArchitecture;
}

/// Returns true iff `dt` is a canonical on-disk HINT8 weight dtype (`hint8_b256` or `hint8_pc`).
pub fn isHint8DType(dt: core.DType) bool {
    return dt == .hint8_b256 or dt == .hint8_pc;
}

/// Returns true iff a `"photon-hierarchical"` manifest tensor may be stored as canonical `hint8_b256` or `hint8_pc`.
/// Embeddings, norms, biases, 4D patch convs, 1D/depthwise convs, Lightning Indexer weights, and matrices
/// with `K % 256 != 0` must remain floating-point (`f32`/`f16`/`bf16`); 2D linear projections with
/// `K % 256 == 0` may be `hint8_b256` or `hint8_pc`.
pub fn isHint8EligibleTensor(name: []const u8, shape: core.Shape) bool {
    if (!core.DType.hint8_b256.isValidShapeForDType(shape.slice())) return false;
    if (std.mem.eql(u8, name, "enc_embed.weight")) return false;
    if (std.mem.eql(u8, name, "dec_embed.weight")) return false;
    if (std.mem.eql(u8, name, "vision.pos_embed.weight")) return false;
    if (std.mem.endsWith(u8, name, ".pos_emb")) return false;
    if (std.mem.endsWith(u8, name, ".conv1d.weight")) return false;
    if (std.mem.startsWith(u8, name, "indexer.")) return false;
    return true;
}
