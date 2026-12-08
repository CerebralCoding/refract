const std = @import("std");
const model = @import("../model/mod.zig");

pub const VisionArch = model.VisionArch;
pub const ProjectorType = model.ProjectorType;
pub const VisionPosMode = model.VisionPosMode;
pub const VisionHeader = model.VisionHeader;
pub const HierarchyMeta = model.HierarchyMeta;
pub const UNUSED_VISION_TOKEN_ID = model.UNUSED_VISION_TOKEN_ID;

pub const VisionConfigError = error{
    InvalidVisionConfig,
    IntegerOverflow,
};

/// Normative PHOTON visual-token injection point (ADR-0001 §2.2).
pub const InjectionLevel = enum(u8) {
    level_0 = 0,
    level_1 = 1,
    level_top = 2,

    pub fn resolve(self: InjectionLevel, num_levels: u32) VisionConfigError!u32 {
        if (num_levels == 0 or num_levels > model.MAX_LEVELS) return error.InvalidVisionConfig;
        return switch (self) {
            .level_0 => 0,
            .level_1 => 1,
            .level_top => num_levels,
        };
    }

    pub fn toHeaderByte(self: InjectionLevel, num_levels: u32) VisionConfigError!u8 {
        const resolved = try self.resolve(num_levels);
        if (resolved > num_levels) return error.InvalidVisionConfig;
        return @intCast(resolved);
    }

    pub fn fromHeaderByte(raw: u8, num_levels: u32) VisionConfigError!InjectionLevel {
        if (num_levels == 0 or raw > num_levels) return error.InvalidVisionConfig;
        if (raw == 0) return .level_0;
        if (raw == 1) return .level_1;
        if (raw == num_levels) return .level_top;
        return error.InvalidVisionConfig;
    }
};

/// Verified multimodal parameter accounting breakdown (ADR-0001 §3.3 & VISION_PLAN.md §1–§2).
pub const MultimodalParamSummary = struct {
    vision_tower_params: u64,
    projector_params: u64,
    vision_total_params: u64,
    lm_total_params: u64,
    multimodal_total_params: u64,
    vision_tensor_count: usize,
    lm_tensor_count: usize,
    total_tensor_count: usize,
};

/// Configuration for the clean-room SigLIP Vision Transformer & multimodal projector (ADR-0001).
pub const VisionConfig = struct {
    vision_arch: VisionArch = .siglip_vit,
    image_size: u32,
    patch_size: u32,
    spatial_merge_size: u32,
    vision_hidden_dim: u32,
    vision_mlp_dim: u32,
    vision_layers: u32,
    vision_heads: u32,
    lm_hidden_dim: u32,
    projector_type: ProjectorType = .linear_no_bias,
    projector_hidden_dim: u32 = 0,
    injection_level: InjectionLevel = .level_1,
    vision_pos_mode: VisionPosMode = .learned_2d,
    num_channels: u8 = 3,
    image_token_id: u32 = 0,
    vision_start_token_id: u32 = UNUSED_VISION_TOKEN_ID,
    vision_end_token_id: u32 = UNUSED_VISION_TOKEN_ID,
    image_mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    image_std: [3]f32 = .{ 0.5, 0.5, 0.5 },
    norm_eps: f32 = 1e-6,

    fn mulChecked(a: u64, b: u64) VisionConfigError!u64 {
        return std.math.mul(u64, a, b) catch error.IntegerOverflow;
    }

    fn addChecked(a: u64, b: u64) VisionConfigError!u64 {
        return std.math.add(u64, a, b) catch error.IntegerOverflow;
    }

    pub fn gridSize(self: *const VisionConfig) VisionConfigError!u32 {
        if (self.patch_size == 0 or self.image_size == 0 or self.image_size % self.patch_size != 0) {
            return error.InvalidVisionConfig;
        }
        return self.image_size / self.patch_size;
    }

    pub fn numPatches(self: *const VisionConfig) VisionConfigError!u64 {
        const g: u64 = try self.gridSize();
        return mulChecked(g, g);
    }

    pub fn mergedGridSize(self: *const VisionConfig) VisionConfigError!u32 {
        if (self.spatial_merge_size == 0) return error.InvalidVisionConfig;
        const g = try self.gridSize();
        if (g % self.spatial_merge_size != 0) return error.InvalidVisionConfig;
        return g / self.spatial_merge_size;
    }

    pub fn numVisualTokens(self: *const VisionConfig) VisionConfigError!u64 {
        const mg: u64 = try self.mergedGridSize();
        return mulChecked(mg, mg);
    }

    pub fn headDim(self: *const VisionConfig) VisionConfigError!u32 {
        if (self.vision_heads == 0 or self.vision_hidden_dim == 0 or self.vision_hidden_dim % self.vision_heads != 0) {
            return error.InvalidVisionConfig;
        }
        return self.vision_hidden_dim / self.vision_heads;
    }

    pub fn projectorInputDim(self: *const VisionConfig) VisionConfigError!u64 {
        if (self.spatial_merge_size == 0 or self.vision_hidden_dim == 0) return error.InvalidVisionConfig;
        const merge_sq = try mulChecked(self.spatial_merge_size, self.spatial_merge_size);
        return mulChecked(self.vision_hidden_dim, merge_sq);
    }

    pub fn validate(self: *const VisionConfig) VisionConfigError!void {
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

        if (self.vision_layers == 0 or self.vision_mlp_dim == 0 or self.lm_hidden_dim == 0) {
            return error.InvalidVisionConfig;
        }
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0.0) {
            return error.InvalidVisionConfig;
        }
        for (self.image_mean) |m| {
            if (!std.math.isFinite(m)) return error.InvalidVisionConfig;
        }
        for (self.image_std) |s| {
            if (!std.math.isFinite(s) or s <= 0.0) return error.InvalidVisionConfig;
        }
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
        _ = try self.totalParameters();
        _ = try self.expectedTensorCount();
    }

    pub fn validateForMeta(self: *const VisionConfig, meta: *const HierarchyMeta) VisionConfigError!void {
        try self.validate();
        const vh = try self.toVisionHeader(meta);
        vh.validateForMeta(meta) catch |err| switch (err) {
            error.IntegerOverflow => return error.IntegerOverflow,
            else => return error.InvalidVisionConfig,
        };
        const target_dim = vh.targetInjectionDim(meta) catch return error.InvalidVisionConfig;
        if (self.lm_hidden_dim != target_dim) return error.InvalidVisionConfig;
    }

    /// Exact ViT encoder parameter count (excluding multimodal projector).
    /// Matches `google/siglip-base-patch16-512` = 86,433,024.
    pub fn visionTowerParameters(self: *const VisionConfig) VisionConfigError!u64 {
        const d_v: u64 = self.vision_hidden_dim;
        const d_ff: u64 = self.vision_mlp_dim;
        const p: u64 = self.patch_size;
        const c: u64 = self.num_channels;
        const n_p = try self.numPatches();

        const patch_w = try mulChecked(d_v, try mulChecked(c, try mulChecked(p, p)));
        var total = try addChecked(patch_w, d_v);

        if (self.vision_pos_mode == .learned_2d) {
            total = try addChecked(total, try mulChecked(n_p, d_v));
        }

        const lns = try mulChecked(4, d_v);
        const qkvo_each = try addChecked(try mulChecked(d_v, d_v), d_v);
        const qkvo = try mulChecked(4, qkvo_each);
        const fc1 = try addChecked(try mulChecked(d_ff, d_v), d_ff);
        const fc2 = try addChecked(try mulChecked(d_v, d_ff), d_v);
        const per_layer = try addChecked(try addChecked(lns, qkvo), try addChecked(fc1, fc2));
        total = try addChecked(total, try mulChecked(self.vision_layers, per_layer));

        // post_ln weight + bias
        total = try addChecked(total, try mulChecked(2, d_v));
        return total;
    }

    /// Exact multimodal projector parameter count.
    /// Matches 4x4 SmolVLM-256M = 7,077,888 and SmolVLM-500M = 11,796,480.
    pub fn projectorParameters(self: *const VisionConfig) VisionConfigError!u64 {
        const proj_in = try self.projectorInputDim();
        const proj_out: u64 = self.lm_hidden_dim;
        return switch (self.projector_type) {
            .linear_no_bias => mulChecked(proj_out, proj_in),
            .linear_bias => addChecked(try mulChecked(proj_out, proj_in), proj_out),
            .mlp_gelu_2layer => blk: {
                const hid: u64 = self.projector_hidden_dim;
                const fc1 = try addChecked(try mulChecked(hid, proj_in), hid);
                const fc2 = try addChecked(try mulChecked(proj_out, hid), proj_out);
                break :blk addChecked(fc1, fc2);
            },
        };
    }

    pub fn totalParameters(self: *const VisionConfig) VisionConfigError!u64 {
        return addChecked(try self.visionTowerParameters(), try self.projectorParameters());
    }

    pub fn expectedTensorCount(self: *const VisionConfig) VisionConfigError!usize {
        var count: usize = 4; // patch_embed.{w,b} + post_ln.{w,b}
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

    pub fn multimodalParamSummary(self: *const VisionConfig, lm_meta: *const HierarchyMeta) VisionConfigError!MultimodalParamSummary {
        try self.validateForMeta(lm_meta);
        const vit = try self.visionTowerParameters();
        const proj = try self.projectorParameters();
        const vision_total = try addChecked(vit, proj);
        const lm_total = lm_meta.totalParameters() catch |err| switch (err) {
            error.IntegerOverflow => return error.IntegerOverflow,
            else => return error.InvalidVisionConfig,
        };
        const mm_total = try addChecked(vision_total, lm_total);
        const v_tensors = try self.expectedTensorCount();
        const lm_tensors = lm_meta.expectedTensorCount() catch |err| switch (err) {
            error.IntegerOverflow => return error.IntegerOverflow,
            else => return error.InvalidVisionConfig,
        };
        const total_tensors = std.math.add(usize, v_tensors, lm_tensors) catch return error.IntegerOverflow;
        return .{
            .vision_tower_params = vit,
            .projector_params = proj,
            .vision_total_params = vision_total,
            .lm_total_params = lm_total,
            .multimodal_total_params = mm_total,
            .vision_tensor_count = v_tensors,
            .lm_tensor_count = lm_tensors,
            .total_tensor_count = total_tensors,
        };
    }

    pub fn toVisionHeader(self: *const VisionConfig, meta: *const HierarchyMeta) VisionConfigError!VisionHeader {
        try self.validate();
        const inj_byte = try self.injection_level.toHeaderByte(meta.num_levels);
        const vh = VisionHeader{
            .vision_arch = self.vision_arch,
            .image_size = self.image_size,
            .patch_size = self.patch_size,
            .spatial_merge_size = self.spatial_merge_size,
            .vision_hidden_dim = self.vision_hidden_dim,
            .vision_layers = self.vision_layers,
            .vision_heads = self.vision_heads,
            .vision_mlp_dim = self.vision_mlp_dim,
            .image_token_id = self.image_token_id,
            .vision_norm_eps = self.norm_eps,
            .projector_type = self.projector_type,
            .injection_level = inj_byte,
            .vision_pos_mode = self.vision_pos_mode,
            .num_channels = self.num_channels,
            .projector_hidden_dim = self.projector_hidden_dim,
            .image_mean = self.image_mean,
            .image_std = self.image_std,
            .vision_start_token_id = self.vision_start_token_id,
            .vision_end_token_id = self.vision_end_token_id,
        };
        const target_dim = vh.targetInjectionDim(meta) catch return error.InvalidVisionConfig;
        if (self.lm_hidden_dim != target_dim) return error.InvalidVisionConfig;
        vh.validateForMeta(meta) catch |err| switch (err) {
            error.IntegerOverflow => return error.IntegerOverflow,
            else => return error.InvalidVisionConfig,
        };
        return vh;
    }

    pub fn fromVisionHeader(vh: *const VisionHeader, meta: *const HierarchyMeta) VisionConfigError!VisionConfig {
        vh.validateForMeta(meta) catch |err| switch (err) {
            error.IntegerOverflow => return error.IntegerOverflow,
            else => return error.InvalidVisionConfig,
        };
        const inj = try InjectionLevel.fromHeaderByte(vh.injection_level, meta.num_levels);
        const lm_dim = vh.targetInjectionDim(meta) catch return error.InvalidVisionConfig;
        const cfg = VisionConfig{
            .vision_arch = vh.vision_arch,
            .image_size = vh.image_size,
            .patch_size = vh.patch_size,
            .spatial_merge_size = vh.spatial_merge_size,
            .vision_hidden_dim = vh.vision_hidden_dim,
            .vision_mlp_dim = vh.vision_mlp_dim,
            .vision_layers = vh.vision_layers,
            .vision_heads = vh.vision_heads,
            .lm_hidden_dim = lm_dim,
            .projector_type = vh.projector_type,
            .projector_hidden_dim = vh.projector_hidden_dim,
            .injection_level = inj,
            .vision_pos_mode = vh.vision_pos_mode,
            .num_channels = vh.num_channels,
            .image_token_id = vh.image_token_id,
            .vision_start_token_id = vh.vision_start_token_id,
            .vision_end_token_id = vh.vision_end_token_id,
            .image_mean = vh.image_mean,
            .image_std = vh.image_std,
            .norm_eps = vh.vision_norm_eps,
        };
        try cfg.validate();
        return cfg;
    }

    pub fn eql(self: VisionConfig, other: VisionConfig) bool {
        if (self.vision_arch != other.vision_arch or
            self.image_size != other.image_size or
            self.patch_size != other.patch_size or
            self.spatial_merge_size != other.spatial_merge_size or
            self.vision_hidden_dim != other.vision_hidden_dim or
            self.vision_mlp_dim != other.vision_mlp_dim or
            self.vision_layers != other.vision_layers or
            self.vision_heads != other.vision_heads or
            self.lm_hidden_dim != other.lm_hidden_dim or
            self.projector_type != other.projector_type or
            self.projector_hidden_dim != other.projector_hidden_dim or
            self.injection_level != other.injection_level or
            self.vision_pos_mode != other.vision_pos_mode or
            self.num_channels != other.num_channels or
            self.image_token_id != other.image_token_id or
            self.vision_start_token_id != other.vision_start_token_id or
            self.vision_end_token_id != other.vision_end_token_id or
            @as(u32, @bitCast(self.norm_eps)) != @as(u32, @bitCast(other.norm_eps)))
        {
            return false;
        }
        for (0..3) |c| {
            if (@as(u32, @bitCast(self.image_mean[c])) != @as(u32, @bitCast(other.image_mean[c]))) return false;
            if (@as(u32, @bitCast(self.image_std[c])) != @as(u32, @bitCast(other.image_std[c]))) return false;
        }
        return true;
    }

    // --- Canonical Verified Apache-2.0 Target Presets (VISION_PLAN.md §1–§2) ---

    /// `google/siglip-base-patch16-512` (86,433,024) + 4x4 linear projector (7,077,888)
    /// targeting `SmolVLM-PHOTON-256M-L2-U7` (`D_1 = 576`, `V = 49,280`, `image_token_id = 49,190`).
    pub fn siglip_base_512_smolvlm256() VisionConfig {
        return .{
            .vision_arch = .siglip_vit,
            .image_size = 512,
            .patch_size = 16,
            .spatial_merge_size = 4,
            .vision_hidden_dim = 768,
            .vision_mlp_dim = 3072,
            .vision_layers = 12,
            .vision_heads = 12,
            .lm_hidden_dim = 576,
            .projector_type = .linear_no_bias,
            .projector_hidden_dim = 0,
            .injection_level = .level_1,
            .vision_pos_mode = .learned_2d,
            .num_channels = 3,
            .image_token_id = 49190,
            .vision_start_token_id = 49189,
            .vision_end_token_id = 49189,
            .image_mean = .{ 0.5, 0.5, 0.5 },
            .image_std = .{ 0.5, 0.5, 0.5 },
            .norm_eps = 1e-6,
        };
    }

    /// `google/siglip-base-patch16-512` (86,433,024) + 4x4 linear projector (11,796,480)
    /// targeting `SmolVLM-PHOTON-500M-L2-U8` (`D_1 = 960`, `V = 49,280`, `image_token_id = 49,190`).
    pub fn siglip_base_512_smolvlm500() VisionConfig {
        return .{
            .vision_arch = .siglip_vit,
            .image_size = 512,
            .patch_size = 16,
            .spatial_merge_size = 4,
            .vision_hidden_dim = 768,
            .vision_mlp_dim = 3072,
            .vision_layers = 12,
            .vision_heads = 12,
            .lm_hidden_dim = 960,
            .projector_type = .linear_no_bias,
            .projector_hidden_dim = 0,
            .injection_level = .level_1,
            .vision_pos_mode = .learned_2d,
            .num_channels = 3,
            .image_token_id = 49190,
            .vision_start_token_id = 49189,
            .vision_end_token_id = 49189,
            .image_mean = .{ 0.5, 0.5, 0.5 },
            .image_std = .{ 0.5, 0.5, 0.5 },
            .norm_eps = 1e-6,
        };
    }

    /// Tiny deterministic test preset pairing with `HierarchyMeta.tinyL2Uniform()` (`D_1 = 32`, `V = 64`).
    /// 16x16 image, 4x4 patch -> 4x4 = 16 patches -> 2x2 merge -> 4 visual tokens of width 32.
    pub fn tinyDeterministic() VisionConfig {
        return .{
            .vision_arch = .siglip_vit,
            .image_size = 16,
            .patch_size = 4,
            .spatial_merge_size = 2,
            .vision_hidden_dim = 16,
            .vision_mlp_dim = 32,
            .vision_layers = 2,
            .vision_heads = 4,
            .lm_hidden_dim = 32,
            .projector_type = .linear_no_bias,
            .projector_hidden_dim = 0,
            .injection_level = .level_1,
            .vision_pos_mode = .learned_2d,
            .num_channels = 3,
            .image_token_id = 60,
            .vision_start_token_id = 61,
            .vision_end_token_id = 62,
            .image_mean = .{ 0.5, 0.5, 0.5 },
            .image_std = .{ 0.5, 0.5, 0.5 },
            .norm_eps = 1e-6,
        };
    }

    /// Ultra-tiny deterministic test preset pairing with `HierarchyMeta.tinyL2ExactRec()` (`D_1 = 16`, `V = 32`).
    /// 8x8 image, 2x2 patch -> 4x4 = 16 patches -> 2x2 merge -> 4 visual tokens of width 16.
    pub fn tinyExactRec() VisionConfig {
        return .{
            .vision_arch = .siglip_vit,
            .image_size = 8,
            .patch_size = 2,
            .spatial_merge_size = 2,
            .vision_hidden_dim = 8,
            .vision_mlp_dim = 16,
            .vision_layers = 2,
            .vision_heads = 2,
            .lm_hidden_dim = 16,
            .projector_type = .linear_no_bias,
            .projector_hidden_dim = 0,
            .injection_level = .level_1,
            .vision_pos_mode = .learned_2d,
            .num_channels = 3,
            .image_token_id = 30,
            .vision_start_token_id = UNUSED_VISION_TOKEN_ID,
            .vision_end_token_id = UNUSED_VISION_TOKEN_ID,
            .image_mean = .{ 0.5, 0.5, 0.5 },
            .image_std = .{ 0.5, 0.5, 0.5 },
            .norm_eps = 1e-6,
        };
    }
};

/// `SmolVLM-PHOTON-256M-L2-U7` LM backbone metadata (`V = 49,280`, `D = 576`, `L = 2`, `7` layers/stack).
pub fn smolPhoton256LmMeta() HierarchyMeta {
    return HierarchyMeta.initUniform(.{
        .vocab_size = 49280,
        .enc_embed_dim = 144,
        .hidden_dim = 576,
        .d_ff = 1536,
        .n_heads = 9,
        .n_kv_heads = 3,
        .head_dim = 64,
        .n_layers = 7,
        .chunk_sizes = &.{ 4, 4 },
        .prefix_lens = &.{ 2, 2 },
        .max_seq_len = 8192,
        .start_latent_mode = .learned,
    }) catch unreachable;
}

/// `SmolVLM-PHOTON-500M-L2-U8` LM backbone metadata (`V = 49,280`, `D = 960`, `L = 2`, `8` layers/stack zero-drop).
pub fn smolPhoton500LmMeta() HierarchyMeta {
    return HierarchyMeta.initUniform(.{
        .vocab_size = 49280,
        .enc_embed_dim = 240,
        .hidden_dim = 960,
        .d_ff = 2560,
        .n_heads = 15,
        .n_kv_heads = 5,
        .head_dim = 64,
        .n_layers = 8,
        .chunk_sizes = &.{ 4, 4 },
        .prefix_lens = &.{ 2, 2 },
        .max_seq_len = 8192,
        .start_latent_mode = .learned,
    }) catch unreachable;
}
