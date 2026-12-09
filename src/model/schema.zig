const std = @import("std");
const core = @import("../core/mod.zig");

pub const MAGIC: [4]u8 = "RFRT".*;
pub const GGUF_MAGIC: [4]u8 = "GGUF".*;
pub const FORMAT_VERSION: u32 = 1;
pub const FORMAT_VERSION_V1: u32 = 1;
pub const FORMAT_VERSION_V2: u32 = 2;

pub const FIXED_HEADER_SIZE: usize = 128;
pub const META_BASE_SIZE: usize = 40;
pub const LEVEL_META_SIZE: usize = 40;
pub const VISION_HEADER_SIZE: usize = 96;
pub const INDEXER_HEADER_SIZE: usize = 8;
pub const COARSE_MOE_HEADER_SIZE: usize = 24;
pub const PAYLOAD_ALIGNMENT: usize = 64;
pub const SHA256_SIZE: usize = 32;

pub const ARCH_TAG: []const u8 = "photon-hierarchical";
pub const ARCH_TAG_FIELD_LEN: usize = 32;
pub const SPEC_VERSION_FIELD_LEN: usize = 16;
pub const DEFAULT_SPEC_VERSION: []const u8 = "photon-spec-g0";

pub const MAX_LEVELS: usize = 8;
pub const MAX_MTP_HEADS: u32 = 16;
pub const MAX_SPARSE_RECALL_K: u32 = 64;
pub const MAX_LIGHTNING_INDEXER_DIM: u32 = 1024;
pub const MAX_LIGHTNING_INDEXER_HEADS: u32 = 64;
pub const MAX_MOE_EXPERTS: u32 = 256;
pub const MAX_MOE_TOP_K: u32 = 64;
pub const MAX_MOE_SHARED_EXPERTS: u32 = 16;
pub const MAX_TENSOR_NAME_LEN: usize = 128;
pub const UNUSED_VISION_TOKEN_ID: u32 = 0xFFFF_FFFF;

pub const FLAG_IS_SYNTHETIC_FIXTURE: u32 = 1 << 0;
pub const FLAG_HAS_VISION_TOWER: u32 = 1 << 1;
pub const FLAG_HAS_SWA_WINDOW: u32 = 1 << 2;
pub const FLAG_HAS_LOOPED_TOP_ENCODER: u32 = 1 << 3;
pub const FLAG_HAS_MTP_HEADS: u32 = 1 << 4;
pub const FLAG_HAS_SPARSE_RECALL: u32 = 1 << 5;
pub const FLAG_HAS_LIGHTNING_INDEXER: u32 = 1 << 6;
pub const FLAG_HAS_COARSE_MOE: u32 = 1 << 7;
pub const KNOWN_FLAGS_MASK: u32 = FLAG_IS_SYNTHETIC_FIXTURE;
pub const KNOWN_FLAGS_MASK_V1: u32 = FLAG_IS_SYNTHETIC_FIXTURE;
pub const KNOWN_FLAGS_MASK_V2: u32 =
    FLAG_IS_SYNTHETIC_FIXTURE | FLAG_HAS_VISION_TOWER | FLAG_HAS_SWA_WINDOW | FLAG_HAS_LOOPED_TOP_ENCODER | FLAG_HAS_MTP_HEADS | FLAG_HAS_SPARSE_RECALL | FLAG_HAS_LIGHTNING_INDEXER | FLAG_HAS_COARSE_MOE;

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

/// 96-byte optional Section B2 vision metadata header for RFRT v2 (ADR-0001 §3.2).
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

/// 24-byte optional Section B4 asymmetric coarse MoE metadata header for RFRT v2 (ADR-0008).
/// Applies strictly to top-level coarse encoder `enc[L]` ONLY; lower encoders and all decoders stay dense.
pub const CoarseMoEHeader = struct {
    moe_num_experts: u32 = 0,
    moe_top_k: u32 = 0,
    moe_num_shared_experts: u32 = 0,
    moe_intermediate_size: u32 = 0,
    moe_norm_topk_prob: u8 = 0,

    pub fn validate(self: CoarseMoEHeader) ModelIoError!void {
        if (self.moe_num_experts == 0) {
            if (self.moe_top_k != 0 or self.moe_num_shared_experts != 0 or self.moe_intermediate_size != 0 or self.moe_norm_topk_prob != 0) {
                return error.InvalidHierarchyConfig;
            }
            return;
        }
        if (self.moe_num_experts > MAX_MOE_EXPERTS) return error.InvalidHierarchyConfig;
        if (self.moe_top_k == 0 or self.moe_top_k > self.moe_num_experts or self.moe_top_k > MAX_MOE_TOP_K) {
            return error.InvalidHierarchyConfig;
        }
        if (self.moe_num_shared_experts > MAX_MOE_SHARED_EXPERTS) return error.InvalidHierarchyConfig;
        if (self.moe_intermediate_size == 0) return error.InvalidHierarchyConfig;
        if (self.moe_norm_topk_prob > 1) return error.InvalidMetadata;
    }

    pub fn eql(self: CoarseMoEHeader, other: CoarseMoEHeader) bool {
        return self.moe_num_experts == other.moe_num_experts and
            self.moe_top_k == other.moe_top_k and
            self.moe_num_shared_experts == other.moe_num_shared_experts and
            self.moe_intermediate_size == other.moe_intermediate_size and
            self.moe_norm_topk_prob == other.moe_norm_topk_prob;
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
            self.chunker_type == other.chunker_type;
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
    local_swa_window: u32 = 0,
    top_encoder_loops: u32 = 1,
    mtp_num_heads: u32 = 0,
    sparse_recall_top_k: u32 = 0,
    lightning_indexer_dim: u32 = 0,
    lightning_indexer_heads: u32 = 0,
    moe_num_experts: u32 = 0,
    moe_top_k: u32 = 0,
    moe_num_shared_experts: u32 = 0,
    moe_intermediate_size: u32 = 0,
    moe_norm_topk_prob: bool = false,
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
    local_swa_window: u32 = 0,
    top_encoder_loops: u32 = 1,
    mtp_num_heads: u32 = 0,
    sparse_recall_top_k: u32 = 0,
    lightning_indexer_dim: u32 = 0,
    lightning_indexer_heads: u32 = 0,
    moe_num_experts: u32 = 0,
    moe_top_k: u32 = 0,
    moe_num_shared_experts: u32 = 0,
    moe_intermediate_size: u32 = 0,
    moe_norm_topk_prob: bool = false,
    levels: [MAX_LEVELS]LevelMeta = @splat(zeroLevel()),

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
            .top_encoder_loops = opts.top_encoder_loops,
            .mtp_num_heads = opts.mtp_num_heads,
            .sparse_recall_top_k = opts.sparse_recall_top_k,
            .lightning_indexer_dim = opts.lightning_indexer_dim,
            .lightning_indexer_heads = opts.lightning_indexer_heads,
            .moe_num_experts = opts.moe_num_experts,
            .moe_top_k = opts.moe_top_k,
            .moe_num_shared_experts = opts.moe_num_shared_experts,
            .moe_intermediate_size = opts.moe_intermediate_size,
            .moe_norm_topk_prob = opts.moe_norm_topk_prob,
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
                .enc_layers = opts.n_layers,
                .dec_layers = opts.n_layers,
                .chunker_type = ct,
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

    pub fn coarseMoEHeader(self: *const HierarchyMeta) CoarseMoEHeader {
        return .{
            .moe_num_experts = self.moe_num_experts,
            .moe_top_k = self.moe_top_k,
            .moe_num_shared_experts = self.moe_num_shared_experts,
            .moe_intermediate_size = self.moe_intermediate_size,
            .moe_norm_topk_prob = if (self.moe_norm_topk_prob) 1 else 0,
        };
    }

    pub fn hasCoarseMoE(self: *const HierarchyMeta) bool {
        return self.moe_num_experts > 0;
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
        if (self.top_encoder_loops == 0) {
            return error.InvalidHierarchyConfig;
        }
        if (self.mtp_num_heads > MAX_MTP_HEADS) {
            return error.InvalidHierarchyConfig;
        }
        if (self.sparse_recall_top_k > MAX_SPARSE_RECALL_K) {
            return error.InvalidHierarchyConfig;
        }
        if (self.sparse_recall_top_k > 0 and self.local_swa_window == 0) {
            return error.InvalidHierarchyConfig;
        }
        if (self.lightning_indexer_dim == 0) {
            if (self.lightning_indexer_heads != 0) return error.InvalidHierarchyConfig;
        } else {
            if (self.local_swa_window == 0) return error.InvalidHierarchyConfig;
            if (self.lightning_indexer_dim > MAX_LIGHTNING_INDEXER_DIM) return error.InvalidHierarchyConfig;
            if (self.lightning_indexer_heads == 0 or self.lightning_indexer_heads > MAX_LIGHTNING_INDEXER_HEADS) {
                return error.InvalidHierarchyConfig;
            }
            if (self.lightning_indexer_dim % self.lightning_indexer_heads != 0) {
                return error.InvalidHierarchyConfig;
            }
        }
        try self.coarseMoEHeader().validate();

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
            if (lm.enc_layers == 0 or lm.dec_layers == 0) return error.InvalidHierarchyConfig;

            // Checked head projections
            _ = std.math.mul(u64, lm.n_heads, lm.head_dim) catch return error.IntegerOverflow;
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
        // enc_embed, dec_embed, lm_head (+ optional start_latent + optional top_enc_loop.{in,out}_alpha)
        var count: usize = 3;
        if (self.start_latent_mode == .learned) count += 1;
        if (self.top_encoder_loops > 1) count += 2;
        if (self.mtp_num_heads > 0) {
            count = std.math.add(usize, count, self.mtp_num_heads) catch return error.IntegerOverflow;
        }
        if (self.lightning_indexer_dim > 0) {
            count = std.math.add(usize, count, 3) catch return error.IntegerOverflow;
        }

        for (0..self.num_levels) |lvl| {
            const lm = self.levels[lvl];
            const chunker_tensors: usize = switch (lm.chunker_type) {
                .concat => 0,
                .rmsnorm_linear => 3,
                .pos_linear => 3,
                .linear => 2,
            };
            const is_top_moe = (lvl + 1 == self.num_levels and self.moe_num_experts > 0);
            const enc_per_layer: usize = if (is_top_moe) blk: {
                // 5 attn + attn_norm + ffn_norm = 6, +1 router, + 3 * (E + S) experts
                const total_exp = std.math.add(usize, self.moe_num_experts, self.moe_num_shared_experts) catch return error.IntegerOverflow;
                const exp_tensors = std.math.mul(usize, total_exp, 3) catch return error.IntegerOverflow;
                break :blk std.math.add(usize, 7, exp_tensors) catch return error.IntegerOverflow;
            } else 9;
            const enc_layer_tensors = std.math.mul(usize, lm.enc_layers, enc_per_layer) catch return error.IntegerOverflow;
            const dec_layer_tensors = std.math.mul(usize, lm.dec_layers, 9) catch return error.IntegerOverflow;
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
        if (self.top_encoder_loops > 1) {
            total = try addChecked(total, 2);
        }
        if (self.mtp_num_heads > 0) {
            const mtp_in = try mulChecked(2, self.dec_embed_dim);
            const per_head = try mulChecked(self.dec_embed_dim, mtp_in);
            total = try addChecked(total, try mulChecked(self.mtp_num_heads, per_head));
        }
        if (self.lightning_indexer_dim > 0) {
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
            const enc_params = if (lvl + 1 == self.num_levels and self.moe_num_experts > 0)
                try moeStackParameters(
                    d_l,
                    q_dim,
                    kv_dim,
                    lm.enc_layers,
                    self.moe_num_experts,
                    self.moe_num_shared_experts,
                    self.moe_intermediate_size,
                )
            else
                try stackParameters(d_l, lm.d_ff, q_dim, kv_dim, lm.enc_layers);
            total = try addChecked(total, enc_params);

            // Converter U^(l)
            const conv_out = try mulChecked(r_l, dec_dim);
            const conv_w = try mulChecked(conv_out, d_l);
            const conv_params = try addChecked(conv_w, conv_out);
            total = try addChecked(total, conv_params);

            // Decoder G^(l)
            const dec_params = try stackParameters(dec_dim, lm.d_ff, q_dim, kv_dim, lm.dec_layers);
            total = try addChecked(total, dec_params);
        }

        return total;
    }

    /// Active parameters evaluated per coarse step (excludes `(E - K_e)` inactive routed experts in `enc[L]`).
    pub fn activeParametersPerCoarseStep(self: *const HierarchyMeta) ModelIoError!u64 {
        const total = try self.totalParameters();
        if (self.moe_num_experts == 0) return total;
        const top_lm = self.levels[self.num_levels - 1];
        const inactive_e: u64 = self.moe_num_experts - self.moe_top_k;
        const per_expert = try mulChecked(3, try mulChecked(top_lm.hidden_dim, self.moe_intermediate_size));
        const inactive_total = try mulChecked(top_lm.enc_layers, try mulChecked(inactive_e, per_expert));
        return total - inactive_total;
    }

    /// Amortized active parameters per generated token in `RecGen` (`enc[L]` active params divided by `B = C_1 * ... * C_L`).
    pub fn amortizedActiveParametersPerToken(self: *const HierarchyMeta) ModelIoError!f64 {
        try self.validate();
        const top_lvl = self.num_levels - 1;
        var amortized: f64 = 0.0;

        // Per-token embeddings/head/MTP (evaluated every token in RecGen)
        amortized += @as(f64, @floatFromInt(try mulChecked(self.vocab_size, self.dec_embed_dim))); // dec_embed
        amortized += @as(f64, @floatFromInt(try mulChecked(self.vocab_size, self.dec_embed_dim))); // lm_head
        if (self.mtp_num_heads > 0) {
            const mtp_p = try mulChecked(self.mtp_num_heads, try mulChecked(self.dec_embed_dim, try mulChecked(2, self.dec_embed_dim)));
            amortized += @as(f64, @floatFromInt(mtp_p));
        }

        // Decoders & converters amortized by their invocation cadence (`C_{<=l-1}` for dec[l], `C_{<=l}` for conv[l])
        for (0..self.num_levels) |lvl| {
            const lm = self.levels[lvl];
            const dec_dim: u64 = self.decHiddenDim(lvl);
            const q_dim = try mulChecked(lm.n_heads, lm.head_dim);
            const kv_dim = try mulChecked(lm.n_kv_heads, lm.head_dim);

            const dec_stride: f64 = @floatFromInt(try self.cumStride(lvl));
            const dec_params = try stackParameters(dec_dim, lm.d_ff, q_dim, kv_dim, lm.dec_layers);
            amortized += @as(f64, @floatFromInt(dec_params)) / dec_stride;

            const conv_stride: f64 = @floatFromInt(try self.cumStride(lvl + 1));
            const conv_out = try mulChecked(lm.prefix_len, dec_dim);
            const conv_params = try addChecked(try mulChecked(conv_out, lm.hidden_dim), conv_out);
            amortized += @as(f64, @floatFromInt(conv_params)) / conv_stride;
        }

        // Top coarse encoder + top chunker + lightning indexer amortized by full meta-context stride B = C_{<=L}
        const meta_stride: f64 = @floatFromInt(try self.metaContextSize());
        const top_lm = self.levels[top_lvl];
        const prev_dim: u64 = self.prevEncDim(top_lvl);
        const flat_chunk_dim = try mulChecked(top_lm.chunk_size, prev_dim);
        const top_chunker: u64 = switch (top_lm.chunker_type) {
            .concat => 0,
            .rmsnorm_linear, .pos_linear => try addChecked(try addChecked(try mulChecked(top_lm.hidden_dim, flat_chunk_dim), flat_chunk_dim), top_lm.hidden_dim),
            .linear => try addChecked(try mulChecked(top_lm.hidden_dim, flat_chunk_dim), top_lm.hidden_dim),
        };
        const q_dim = try mulChecked(top_lm.n_heads, top_lm.head_dim);
        const kv_dim = try mulChecked(top_lm.n_kv_heads, top_lm.head_dim);
        const top_enc_active: u64 = if (self.moe_num_experts > 0)
            try moeActiveStackParameters(
                top_lm.hidden_dim,
                q_dim,
                kv_dim,
                top_lm.enc_layers,
                self.moe_num_experts,
                self.moe_top_k,
                self.moe_num_shared_experts,
                self.moe_intermediate_size,
            )
        else
            try stackParameters(top_lm.hidden_dim, top_lm.d_ff, q_dim, kv_dim, top_lm.enc_layers);

        var coarse_active: u64 = try addChecked(top_chunker, top_enc_active);
        if (self.lightning_indexer_dim > 0) {
            const w_qk = try mulChecked(2, try mulChecked(self.lightning_indexer_dim, top_lm.hidden_dim));
            coarse_active = try addChecked(coarse_active, try addChecked(w_qk, self.lightning_indexer_heads));
        }
        amortized += @as(f64, @floatFromInt(coarse_active)) / meta_stride;
        return amortized;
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
            self.top_encoder_loops != other.top_encoder_loops or
            self.mtp_num_heads != other.mtp_num_heads or
            self.sparse_recall_top_k != other.sparse_recall_top_k or
            self.lightning_indexer_dim != other.lightning_indexer_dim or
            self.lightning_indexer_heads != other.lightning_indexer_heads or
            !self.coarseMoEHeader().eql(other.coarseMoEHeader()))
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

fn stackParameters(hidden: u64, d_ff: u64, q_dim: u64, kv_dim: u64, n_layers: u64) ModelIoError!u64 {
    const q_o = try mulChecked(2, try mulChecked(hidden, q_dim));
    const k_v = try mulChecked(2, try mulChecked(hidden, kv_dim));
    const ffn = try mulChecked(3, try mulChecked(hidden, d_ff));
    const norms = try mulChecked(2, hidden);
    const per_layer = try addChecked(try addChecked(q_o, k_v), try addChecked(ffn, norms));
    const layers_total = try mulChecked(n_layers, per_layer);
    return addChecked(layers_total, hidden);
}

fn moeStackParameters(
    hidden: u64,
    q_dim: u64,
    kv_dim: u64,
    n_layers: u64,
    num_experts: u64,
    num_shared: u64,
    d_exp: u64,
) ModelIoError!u64 {
    const q_o = try mulChecked(2, try mulChecked(hidden, q_dim));
    const k_v = try mulChecked(2, try mulChecked(hidden, kv_dim));
    const router = try mulChecked(num_experts, hidden);
    const total_exp = try addChecked(num_experts, num_shared);
    const ffn = try mulChecked(total_exp, try mulChecked(3, try mulChecked(hidden, d_exp)));
    const norms = try mulChecked(2, hidden);
    const per_layer = try addChecked(try addChecked(q_o, k_v), try addChecked(try addChecked(router, ffn), norms));
    const layers_total = try mulChecked(n_layers, per_layer);
    return addChecked(layers_total, hidden);
}

fn moeActiveStackParameters(
    hidden: u64,
    q_dim: u64,
    kv_dim: u64,
    n_layers: u64,
    num_experts: u64,
    top_k: u64,
    num_shared: u64,
    d_exp: u64,
) ModelIoError!u64 {
    const q_o = try mulChecked(2, try mulChecked(hidden, q_dim));
    const k_v = try mulChecked(2, try mulChecked(hidden, kv_dim));
    const router = try mulChecked(num_experts, hidden);
    const active_exp = try addChecked(top_k, num_shared);
    const ffn = try mulChecked(active_exp, try mulChecked(3, try mulChecked(hidden, d_exp)));
    const norms = try mulChecked(2, hidden);
    const per_layer = try addChecked(try addChecked(q_o, k_v), try addChecked(try addChecked(router, ffn), norms));
    const layers_total = try mulChecked(n_layers, per_layer);
    return addChecked(layers_total, hidden);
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

/// Generates the exact canonical ordered manifest of LM + optional RFRT v2 vision tensors
/// matching PHOTON_SPEC.md §3/§8, CHECKPOINT_SCHEMA.md §3, and ADR-0001 §3.3.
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

    if (meta.top_encoder_loops > 1) {
        out[idx] = try makeExpected(dt, &.{1}, .top_encoder, "top_enc_loop.in_alpha", .{});
        idx += 1;
        out[idx] = try makeExpected(dt, &.{1}, .top_encoder, "top_enc_loop.out_alpha", .{});
        idx += 1;
    }

    if (meta.mtp_num_heads > 0) {
        const dec_d: usize = meta.dec_embed_dim;
        const mtp_in: usize = std.math.mul(usize, 2, dec_d) catch return error.IntegerOverflow;
        for (0..meta.mtp_num_heads) |head_i| {
            out[idx] = try makeExpected(dt, &.{ dec_d, mtp_in }, .decoder_and_head, "mtp.head.{d}.proj", .{head_i});
            idx += 1;
        }
    }

    if (meta.lightning_indexer_dim > 0) {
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
        const is_top_moe = (lvl + 1 == meta.num_levels and meta.moe_num_experts > 0);
        for (0..lm.enc_layers) |layer_i| {
            out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.encoder.layers.{d}.attn_norm.weight", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ q_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_q", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ kv_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_k", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ kv_dim, d_l }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_v", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ d_l, q_dim }, enc_group, "level.{d}.encoder.layers.{d}.attn.w_o", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{d_l}, enc_group, "level.{d}.encoder.layers.{d}.ffn_norm.weight", .{ l1, layer_i });
            idx += 1;
            if (is_top_moe) {
                const n_exp: usize = meta.moe_num_experts;
                const n_shared: usize = meta.moe_num_shared_experts;
                const d_exp: usize = meta.moe_intermediate_size;
                out[idx] = try makeExpected(dt, &.{ n_exp, d_l }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.router.weight", .{ l1, layer_i });
                idx += 1;
                for (0..n_exp) |e| {
                    out[idx] = try makeExpected(dt, &.{ d_exp, d_l }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.experts.{d}.w_gate", .{ l1, layer_i, e });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{ d_exp, d_l }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.experts.{d}.w_up", .{ l1, layer_i, e });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{ d_l, d_exp }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.experts.{d}.w_down", .{ l1, layer_i, e });
                    idx += 1;
                }
                for (0..n_shared) |s| {
                    out[idx] = try makeExpected(dt, &.{ d_exp, d_l }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.shared.{d}.w_gate", .{ l1, layer_i, s });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{ d_exp, d_l }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.shared.{d}.w_up", .{ l1, layer_i, s });
                    idx += 1;
                    out[idx] = try makeExpected(dt, &.{ d_l, d_exp }, .top_encoder, "level.{d}.encoder.layers.{d}.moe.shared.{d}.w_down", .{ l1, layer_i, s });
                    idx += 1;
                }
            } else {
                out[idx] = try makeExpected(dt, &.{ d_ff, d_l }, enc_group, "level.{d}.encoder.layers.{d}.ffn.w_gate", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ d_ff, d_l }, enc_group, "level.{d}.encoder.layers.{d}.ffn.w_up", .{ l1, layer_i });
                idx += 1;
                out[idx] = try makeExpected(dt, &.{ d_l, d_ff }, enc_group, "level.{d}.encoder.layers.{d}.ffn.w_down", .{ l1, layer_i });
                idx += 1;
            }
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
            out[idx] = try makeExpected(dt, &.{ q_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_q", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ kv_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_k", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ kv_dim, dec_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_v", .{ l1, layer_i });
            idx += 1;
            out[idx] = try makeExpected(dt, &.{ dec_dim, q_dim }, .decoder_and_head, "level.{d}.decoder.layers.{d}.attn.w_o", .{ l1, layer_i });
            idx += 1;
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
