const std = @import("std");
const model = @import("../model/mod.zig");

pub const Qwen38Error = error{
    InvalidConfig,
    UnsupportedArchitecture,
    InvalidLayerTypes,
    MissingTensor,
    TensorShapeMismatch,
    ContextLengthExceeded,
    EmptyPrompt,
    InvalidTokenId,
} || model.SafetensorsError || std.mem.Allocator.Error;

pub const LayerType = enum(u8) {
    linear_attention = 0,
    full_attention = 1,

    pub fn parse(s: []const u8) Qwen38Error!LayerType {
        if (std.mem.eql(u8, s, "linear_attention")) return .linear_attention;
        if (std.mem.eql(u8, s, "full_attention")) return .full_attention;
        return error.InvalidLayerTypes;
    }

    pub fn name(self: LayerType) []const u8 {
        return switch (self) {
            .linear_attention => "linear_attention",
            .full_attention => "full_attention",
        };
    }
};

pub const VisionMetadata = struct {
    depth: usize = 0,
    hidden_size: usize = 0,
    intermediate_size: usize = 0,
    num_heads: usize = 0,
    in_channels: usize = 3,
    patch_size: usize = 16,
    temporal_patch_size: usize = 2,
    spatial_merge_size: usize = 2,
    num_position_embeddings: usize = 0,
    out_hidden_size: usize = 0,

    pub fn isEnabled(self: VisionMetadata) bool {
        return self.depth > 0 and self.hidden_size > 0;
    }

    pub fn headDim(self: VisionMetadata) usize {
        if (self.num_heads == 0) return 0;
        return self.hidden_size / self.num_heads;
    }

    pub fn patchInputDim(self: VisionMetadata) usize {
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
    }

    pub fn mergedHiddenSize(self: VisionMetadata) usize {
        return self.hidden_size * self.spatial_merge_size * self.spatial_merge_size;
    }

    pub fn gridPerSide(self: VisionMetadata) usize {
        return std.math.sqrt(self.num_position_embeddings);
    }

    pub fn spatialFactor(self: VisionMetadata) usize {
        return self.patch_size * self.spatial_merge_size;
    }

    pub fn validate(self: VisionMetadata) Qwen38Error!void {
        if (self.depth == 0 or self.hidden_size == 0 or self.intermediate_size == 0 or self.num_heads == 0) {
            return error.InvalidConfig;
        }
        if ((self.hidden_size % self.num_heads) != 0) return error.InvalidConfig;
        const hd = self.headDim();
        // 2D Vision RoPE splits head_dim into half_hd = hd/2 and freq_dim = half_hd/2.
        if (hd < 4 or (hd % 4) != 0 or hd > 256) return error.InvalidConfig;
        if (self.in_channels != 3) return error.InvalidConfig;
        if (self.patch_size == 0 or self.temporal_patch_size == 0 or self.spatial_merge_size == 0) {
            return error.InvalidConfig;
        }
        if (self.num_position_embeddings == 0 or self.out_hidden_size == 0) {
            return error.InvalidConfig;
        }
        const side = self.gridPerSide();
        if (side == 0 or side * side != self.num_position_embeddings) {
            return error.InvalidConfig;
        }
    }

    pub fn totalParams(self: VisionMetadata) u64 {
        if (self.depth == 0 or self.hidden_size == 0) return 0;
        const d: u64 = @intCast(self.hidden_size);
        const ff: u64 = @intCast(self.intermediate_size);
        const c: u64 = @intCast(self.in_channels);
        const p: u64 = @intCast(self.patch_size);
        const tp: u64 = @intCast(self.temporal_patch_size);
        const m: u64 = @intCast(self.spatial_merge_size);
        const pos: u64 = @intCast(self.num_position_embeddings);
        const out_d: u64 = @intCast(self.out_hidden_size);

        const patch_embed = d * c * tp * p * p + d;
        const pos_embed = pos * d;
        // Per ViT block: norm1(w+b) + norm2(w+b) + qkv(w+b) + proj(w+b) + fc1(w+b) + fc2(w+b)
        const per_block = (2 * d) + (2 * d) + (3 * d * d + 3 * d) + (d * d + d) + (ff * d + ff) + (d * ff + d);
        const blocks = @as(u64, @intCast(self.depth)) * per_block;
        // Merger: pre-shuffle LayerNorm(d) + fc1(d*m^2 -> d*m^2) + fc2(d*m^2 -> out_d)
        const merged = d * m * m;
        const merger = (2 * d) + (merged * merged + merged) + (out_d * merged + out_d);
        return patch_embed + pos_embed + blocks + merger;
    }
};

pub const ParameterAccounting = struct {
    embed_params: u64,
    lm_norm_params: u64,
    lm_head_params: u64,
    per_linear_layer_params: u64,
    per_full_layer_params: u64,
    num_linear_layers: usize,
    num_full_layers: usize,
    lm_total_params: u64,
    mtp_params: u64,
    vision_params: u64,
    grand_total_params: u64,
};

/// Complete `Qwen3_5ForConditionalGeneration` / `Qwen3.8-27B` / `Qwen3.5` text configuration.
pub const Qwen38Config = struct {
    allocator: ?std.mem.Allocator = null,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    rms_norm_eps: f32 = 1e-6,
    tie_word_embeddings: bool = false,
    max_position_embeddings: usize = 262144,

    // Full attention (GQA + QK-RMSNorm + attn_output_gate + partial RoPE)
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize = 256,
    attn_output_gate: bool = true,
    rope_theta: f32 = 10_000_000.0,
    partial_rotary_factor: f32 = 0.25,
    rope_yarn_factor: f32 = 1.0,
    rope_yarn_orig_max_pos: usize = 262144,
    rope_yarn_beta_fast: f32 = 32.0,
    rope_yarn_beta_slow: f32 = 1.0,

    // Linear attention (Gated DeltaNet)
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize = 128,
    linear_value_head_dim: usize = 128,
    linear_conv_kernel_dim: usize = 4,

    full_attention_interval: usize = 4,
    layer_types: []const LayerType,

    // Optional auxiliary module metadata (for exact parameter accounting; skipped on LM load)
    mtp_num_hidden_layers: usize = 0,
    vision: VisionMetadata = .{},

    // Multimodal special token IDs & 3D M-RoPE metadata
    vision_start_token_id: u32 = 248053,
    vision_end_token_id: u32 = 248054,
    image_token_id: u32 = 248056,
    video_token_id: u32 = 248057,
    mrope_section: [3]u32 = .{ 11, 11, 10 },
    mrope_interleaved: bool = true,

    pub fn deinit(self: *Qwen38Config) void {
        if (self.allocator) |a| {
            a.free(self.layer_types);
            self.allocator = null;
        }
        self.layer_types = &.{};
    }

    pub fn rotaryDim(self: *const Qwen38Config) usize {
        const raw: f64 = @as(f64, @floatFromInt(self.head_dim)) * @as(f64, self.partial_rotary_factor);
        const rounded: usize = @intFromFloat(@round(raw));
        return (rounded / 2) * 2;
    }

    pub fn qDim(self: *const Qwen38Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn qProjOutDim(self: *const Qwen38Config) usize {
        return self.qDim() * (if (self.attn_output_gate) @as(usize, 2) else @as(usize, 1));
    }

    pub fn kvDim(self: *const Qwen38Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn keyDim(self: *const Qwen38Config) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    pub fn valueDim(self: *const Qwen38Config) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    pub fn convDim(self: *const Qwen38Config) usize {
        return 2 * self.keyDim() + self.valueDim();
    }

    pub fn numLinearLayers(self: *const Qwen38Config) usize {
        var count: usize = 0;
        for (self.layer_types) |lt| {
            if (lt == .linear_attention) count += 1;
        }
        return count;
    }

    pub fn numFullLayers(self: *const Qwen38Config) usize {
        var count: usize = 0;
        for (self.layer_types) |lt| {
            if (lt == .full_attention) count += 1;
        }
        return count;
    }

    pub fn validate(self: *const Qwen38Config) Qwen38Error!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.intermediate_size == 0 or self.num_hidden_layers == 0) {
            return error.InvalidConfig;
        }
        if (self.layer_types.len != self.num_hidden_layers) return error.InvalidLayerTypes;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or (self.num_attention_heads % self.num_key_value_heads) != 0) {
            return error.InvalidConfig;
        }
        if (self.head_dim == 0 or self.head_dim > 256 or (self.head_dim % 2) != 0) return error.InvalidConfig;
        const rdim = self.rotaryDim();
        if (rdim == 0 or rdim > self.head_dim or (rdim % 2) != 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_yarn_factor) or self.rope_yarn_factor < 1.0) return error.InvalidConfig;
        if (self.rope_yarn_orig_max_pos == 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_yarn_beta_fast) or !std.math.isFinite(self.rope_yarn_beta_slow) or
            self.rope_yarn_beta_fast <= 0.0 or self.rope_yarn_beta_slow <= 0.0)
        {
            return error.InvalidConfig;
        }
        if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0 or (self.linear_num_value_heads % self.linear_num_key_heads) != 0) {
            return error.InvalidConfig;
        }
        if (self.linear_key_head_dim == 0 or self.linear_key_head_dim > 256 or
            self.linear_value_head_dim == 0 or self.linear_value_head_dim > 256 or
            self.linear_conv_kernel_dim == 0 or self.linear_conv_kernel_dim > 8)
        {
            return error.InvalidConfig;
        }
        if (self.vision.depth > 0 or self.vision.hidden_size > 0) {
            try self.vision.validate();
        }
    }

    /// Exact parameter breakdown matching Hugging Face `Qwen3_5ForConditionalGeneration` safetensors.
    pub fn parameterAccounting(self: *const Qwen38Config) ParameterAccounting {
        const v: u64 = @intCast(self.vocab_size);
        const d: u64 = @intCast(self.hidden_size);
        const ff: u64 = @intCast(self.intermediate_size);
        const q_proj_out: u64 = @intCast(self.qProjOutDim());
        const q_dim: u64 = @intCast(self.qDim());
        const kv_dim: u64 = @intCast(self.kvDim());
        const hd: u64 = @intCast(self.head_dim);

        const conv_dim: u64 = @intCast(self.convDim());
        const val_dim: u64 = @intCast(self.valueDim());
        const hv: u64 = @intCast(self.linear_num_value_heads);
        const dv: u64 = @intCast(self.linear_value_head_dim);
        const ck: u64 = @intCast(self.linear_conv_kernel_dim);

        const embed_params = v * d;
        const lm_norm_params = d;
        const lm_head_params: u64 = if (self.tie_word_embeddings) 0 else v * d;

        const mlp_params = 3 * d * ff;
        const per_linear = (2 * d) +
            (conv_dim * d) + (val_dim * d) + (hv * d) + (hv * d) + (d * val_dim) +
            (conv_dim * ck) + (2 * hv) + dv + mlp_params;
        const per_full = (2 * d) +
            (q_proj_out * d) + (kv_dim * d) + (kv_dim * d) + (d * q_dim) + (2 * hd) + mlp_params;

        const n_lin = self.numLinearLayers();
        const n_full = self.numFullLayers();
        const lm_total = embed_params + lm_norm_params + lm_head_params +
            @as(u64, @intCast(n_lin)) * per_linear +
            @as(u64, @intCast(n_full)) * per_full;

        const mtp_params: u64 = if (self.mtp_num_hidden_layers > 0)
            @as(u64, @intCast(self.mtp_num_hidden_layers)) * (d * (2 * d) + 3 * d + per_full)
        else
            0;
        const vision_params = self.vision.totalParams();

        return .{
            .embed_params = embed_params,
            .lm_norm_params = lm_norm_params,
            .lm_head_params = lm_head_params,
            .per_linear_layer_params = per_linear,
            .per_full_layer_params = per_full,
            .num_linear_layers = n_lin,
            .num_full_layers = n_full,
            .lm_total_params = lm_total,
            .mtp_params = mtp_params,
            .vision_params = vision_params,
            .grand_total_params = lm_total + mtp_params + vision_params,
        };
    }

    /// Exact `Qwen/Qwen3.8-27B` preset (`64L = 48 GDN + 16 full`, `D=5120`, `27,781,427,952` total params).
    pub fn qwen38_27B(allocator: std.mem.Allocator) std.mem.Allocator.Error!Qwen38Config {
        const layers = try buildPeriodicLayerTypes(allocator, 64, 4);
        return .{
            .allocator = allocator,
            .vocab_size = 248320,
            .hidden_size = 5120,
            .intermediate_size = 17408,
            .num_hidden_layers = 64,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 262144,
            .num_attention_heads = 24,
            .num_key_value_heads = 4,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 48,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .layer_types = layers,
            .mtp_num_hidden_layers = 1,
            .vision = .{
                .depth = 27,
                .hidden_size = 1152,
                .intermediate_size = 4304,
                .num_heads = 16,
                .in_channels = 3,
                .patch_size = 16,
                .temporal_patch_size = 2,
                .spatial_merge_size = 2,
                .num_position_embeddings = 2304,
                .out_hidden_size = 5120,
            },
        };
    }

    /// Exact `Qwen/Qwen3.5-0.8B` preset (`24L = 18 GDN + 6 full`, `D=1024`, tied embeddings).
    pub fn qwen35_0_8B(allocator: std.mem.Allocator) std.mem.Allocator.Error!Qwen38Config {
        const layers = try buildPeriodicLayerTypes(allocator, 24, 4);
        return .{
            .allocator = allocator,
            .vocab_size = 248320,
            .hidden_size = 1024,
            .intermediate_size = 3584,
            .num_hidden_layers = 24,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = true,
            .max_position_embeddings = 262144,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 16,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .layer_types = layers,
            .mtp_num_hidden_layers = 1,
            .vision = .{
                .depth = 12,
                .hidden_size = 768,
                .intermediate_size = 3072,
                .num_heads = 12,
                .in_channels = 3,
                .patch_size = 16,
                .temporal_patch_size = 2,
                .spatial_merge_size = 2,
                .num_position_embeddings = 2304,
                .out_hidden_size = 1024,
            },
        };
    }

    /// Parses HF `config.json` with either nested `text_config` (`Qwen3_5ForConditionalGeneration`)
    /// or direct `qwen3_5_text` JSON root.
    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) Qwen38Error!Qwen38Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidConfig,
        };
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidConfig,
        };

        const text_obj = if (root.get("text_config")) |tc| switch (tc) {
            .object => |o| o,
            else => return error.InvalidConfig,
        } else root;

        const vocab_size = jsonGetUsize(text_obj, "vocab_size") orelse return error.InvalidConfig;
        const hidden_size = jsonGetUsize(text_obj, "hidden_size") orelse return error.InvalidConfig;
        const intermediate_size = jsonGetUsize(text_obj, "intermediate_size") orelse return error.InvalidConfig;
        const num_hidden_layers = jsonGetUsize(text_obj, "num_hidden_layers") orelse return error.InvalidConfig;
        const rms_norm_eps = jsonGetF32(text_obj, "rms_norm_eps") orelse 1e-6;
        const tie_word_embeddings = jsonGetBool(text_obj, "tie_word_embeddings") orelse
            jsonGetBool(root, "tie_word_embeddings") orelse false;
        const max_pos = jsonGetUsize(text_obj, "max_position_embeddings") orelse 262144;

        const num_attn_heads = jsonGetUsize(text_obj, "num_attention_heads") orelse return error.InvalidConfig;
        const num_kv_heads = jsonGetUsize(text_obj, "num_key_value_heads") orelse num_attn_heads;
        const head_dim = jsonGetUsize(text_obj, "head_dim") orelse (hidden_size / num_attn_heads);
        const attn_output_gate = jsonGetBool(text_obj, "attn_output_gate") orelse true;

        var rope_theta: f32 = jsonGetF32(text_obj, "rope_theta") orelse 10_000_000.0;
        var partial_rotary_factor: f32 = jsonGetF32(text_obj, "partial_rotary_factor") orelse 0.25;
        var rope_yarn_factor: f32 = 1.0;
        var rope_yarn_orig_max_pos: usize = max_pos;
        var rope_yarn_beta_fast: f32 = 32.0;
        var rope_yarn_beta_slow: f32 = 1.0;
        var mrope_section: [3]u32 = .{ 11, 11, 10 };
        var mrope_interleaved: bool = jsonGetBool(text_obj, "mrope_interleaved") orelse true;
        if (jsonGetU32Array3(text_obj, "mrope_section")) |ms| mrope_section = ms;

        if (text_obj.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (jsonGetF32(rp.object, "rope_theta")) |rt| rope_theta = rt;
                if (jsonGetF32(rp.object, "partial_rotary_factor")) |prf| partial_rotary_factor = prf;
                if (jsonGetU32Array3(rp.object, "mrope_section")) |ms| mrope_section = ms;
                if (jsonGetBool(rp.object, "mrope_interleaved")) |mi| mrope_interleaved = mi;
                parseYarnFields(rp.object, &rope_yarn_factor, &rope_yarn_orig_max_pos, &rope_yarn_beta_fast, &rope_yarn_beta_slow);
            }
        }
        if (text_obj.get("rope_scaling")) |rs| {
            if (rs == .object) {
                if (jsonGetF32(rs.object, "rope_theta")) |rt| rope_theta = rt;
                if (jsonGetF32(rs.object, "partial_rotary_factor")) |prf| partial_rotary_factor = prf;
                if (jsonGetU32Array3(rs.object, "mrope_section")) |ms| mrope_section = ms;
                if (jsonGetBool(rs.object, "mrope_interleaved")) |mi| mrope_interleaved = mi;
                parseYarnFields(rs.object, &rope_yarn_factor, &rope_yarn_orig_max_pos, &rope_yarn_beta_fast, &rope_yarn_beta_slow);
            }
        }

        const vision_start_token_id: u32 = jsonGetU32(root, "vision_start_token_id") orelse
            jsonGetU32(text_obj, "vision_start_token_id") orelse 248053;
        const vision_end_token_id: u32 = jsonGetU32(root, "vision_end_token_id") orelse
            jsonGetU32(text_obj, "vision_end_token_id") orelse 248054;
        const image_token_id: u32 = jsonGetU32(root, "image_token_id") orelse
            jsonGetU32(text_obj, "image_token_id") orelse 248056;
        const video_token_id: u32 = jsonGetU32(root, "video_token_id") orelse
            jsonGetU32(text_obj, "video_token_id") orelse 248057;

        const lin_k_heads = jsonGetUsize(text_obj, "linear_num_key_heads") orelse return error.InvalidConfig;
        const lin_v_heads = jsonGetUsize(text_obj, "linear_num_value_heads") orelse return error.InvalidConfig;
        const lin_k_dim = jsonGetUsize(text_obj, "linear_key_head_dim") orelse 128;
        const lin_v_dim = jsonGetUsize(text_obj, "linear_value_head_dim") orelse 128;
        const lin_conv_k = jsonGetUsize(text_obj, "linear_conv_kernel_dim") orelse 4;
        const full_interval = jsonGetUsize(text_obj, "full_attention_interval") orelse 4;
        const mtp_layers = jsonGetUsize(text_obj, "mtp_num_hidden_layers") orelse 0;

        var layer_types: []LayerType = undefined;
        if (text_obj.get("layer_types")) |lt_val| {
            const arr = switch (lt_val) {
                .array => |a| a,
                else => return error.InvalidLayerTypes,
            };
            if (arr.items.len != num_hidden_layers) return error.InvalidLayerTypes;
            layer_types = try allocator.alloc(LayerType, num_hidden_layers);
            errdefer allocator.free(layer_types);
            for (arr.items, 0..) |item, i| {
                const s = switch (item) {
                    .string => |str| str,
                    else => return error.InvalidLayerTypes,
                };
                layer_types[i] = try LayerType.parse(s);
            }
        } else {
            layer_types = try buildPeriodicLayerTypes(allocator, num_hidden_layers, full_interval);
        }
        errdefer allocator.free(layer_types);

        var vision_meta = VisionMetadata{};
        if (root.get("vision_config")) |vc_val| {
            if (vc_val == .object) {
                const vc = vc_val.object;
                vision_meta = .{
                    .depth = jsonGetUsize(vc, "depth") orelse 0,
                    .hidden_size = jsonGetUsize(vc, "hidden_size") orelse 0,
                    .intermediate_size = jsonGetUsize(vc, "intermediate_size") orelse 0,
                    .num_heads = jsonGetUsize(vc, "num_heads") orelse 0,
                    .in_channels = jsonGetUsize(vc, "in_channels") orelse 3,
                    .patch_size = jsonGetUsize(vc, "patch_size") orelse 16,
                    .temporal_patch_size = jsonGetUsize(vc, "temporal_patch_size") orelse 2,
                    .spatial_merge_size = jsonGetUsize(vc, "spatial_merge_size") orelse 2,
                    .num_position_embeddings = jsonGetUsize(vc, "num_position_embeddings") orelse 0,
                    .out_hidden_size = jsonGetUsize(vc, "out_hidden_size") orelse hidden_size,
                };
            }
        }

        const cfg = Qwen38Config{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .hidden_size = hidden_size,
            .intermediate_size = intermediate_size,
            .num_hidden_layers = num_hidden_layers,
            .rms_norm_eps = rms_norm_eps,
            .tie_word_embeddings = tie_word_embeddings,
            .max_position_embeddings = max_pos,
            .num_attention_heads = num_attn_heads,
            .num_key_value_heads = num_kv_heads,
            .head_dim = head_dim,
            .attn_output_gate = attn_output_gate,
            .rope_theta = rope_theta,
            .partial_rotary_factor = partial_rotary_factor,
            .rope_yarn_factor = rope_yarn_factor,
            .rope_yarn_orig_max_pos = rope_yarn_orig_max_pos,
            .rope_yarn_beta_fast = rope_yarn_beta_fast,
            .rope_yarn_beta_slow = rope_yarn_beta_slow,
            .linear_num_key_heads = lin_k_heads,
            .linear_num_value_heads = lin_v_heads,
            .linear_key_head_dim = lin_k_dim,
            .linear_value_head_dim = lin_v_dim,
            .linear_conv_kernel_dim = lin_conv_k,
            .full_attention_interval = full_interval,
            .layer_types = layer_types,
            .mtp_num_hidden_layers = mtp_layers,
            .vision = vision_meta,
            .vision_start_token_id = vision_start_token_id,
            .vision_end_token_id = vision_end_token_id,
            .image_token_id = image_token_id,
            .video_token_id = video_token_id,
            .mrope_section = mrope_section,
            .mrope_interleaved = mrope_interleaved,
        };
        try cfg.validate();
        return cfg;
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
    ) (Qwen38Error || std.Io.Dir.ReadFileAllocError)!Qwen38Config {
        const bytes = try dir.readFileAlloc(io, "config.json", allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(bytes);
        return parseJson(allocator, bytes);
    }
};

pub fn buildPeriodicLayerTypes(
    allocator: std.mem.Allocator,
    num_layers: usize,
    full_interval: usize,
) std.mem.Allocator.Error![]LayerType {
    const out = try allocator.alloc(LayerType, num_layers);
    const interval = if (full_interval == 0) 4 else full_interval;
    for (0..num_layers) |i| {
        out[i] = if (((i + 1) % interval) == 0) .full_attention else .linear_attention;
    }
    return out;
}

fn jsonGetUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n < 0) null else std.math.cast(usize, n),
        else => null,
    };
}

fn jsonGetU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n < 0) null else std.math.cast(u32, n),
        else => null,
    };
}

fn jsonGetU32Array3(obj: std.json.ObjectMap, key: []const u8) ?[3]u32 {
    const v = obj.get(key) orelse return null;
    const arr = switch (v) {
        .array => |a| a,
        else => return null,
    };
    if (arr.items.len != 3) return null;
    var out: [3]u32 = undefined;
    for (0..3) |i| {
        out[i] = switch (arr.items[i]) {
            .integer => |n| if (n < 0) return null else (std.math.cast(u32, n) orelse return null),
            else => return null,
        };
    }
    return out;
}

fn jsonGetF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn jsonGetBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

fn jsonGetString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn parseYarnFields(
    obj: std.json.ObjectMap,
    factor: *f32,
    orig_max_pos: *usize,
    beta_fast: *f32,
    beta_slow: *f32,
) void {
    const rope_type = jsonGetString(obj, "rope_type") orelse jsonGetString(obj, "type");
    const is_yarn = if (rope_type) |rt| std.mem.eql(u8, rt, "yarn") else false;
    if (is_yarn or jsonGetF32(obj, "factor") != null) {
        if (jsonGetF32(obj, "factor")) |f| {
            if (is_yarn or f > 1.0) factor.* = f;
        }
        if (jsonGetUsize(obj, "original_max_position_embeddings")) |omp| {
            orig_max_pos.* = omp;
        }
        if (jsonGetF32(obj, "beta_fast")) |bf| beta_fast.* = bf;
        if (jsonGetF32(obj, "beta_slow")) |bs| beta_slow.* = bs;
    }
}

// ============================================================================
// Host FP32 Weights Loader (Zero-Centered `1 + w` Folded at Load Time)
// ============================================================================

pub const GdnLayerWeights = struct {
    input_layernorm: []f32, // [D] (folded 1+w)
    post_attention_layernorm: []f32, // [D] (folded 1+w)
    in_proj_qkv: []f32, // [conv_dim, D]
    in_proj_z: []f32, // [val_dim, D]
    in_proj_a: []f32, // [H_v, D]
    in_proj_b: []f32, // [H_v, D]
    out_proj: []f32, // [D, val_dim]
    conv1d: []f32, // [conv_dim, conv_k]
    a_log: []f32, // [H_v]
    dt_bias: []f32, // [H_v]
    norm_weight: []f32, // [d_v] (PLAIN w, NOT 1+w!)
    mlp_gate: []f32, // [d_ff, D]
    mlp_up: []f32, // [d_ff, D]
    mlp_down: []f32, // [D, d_ff]

    pub fn deinit(self: *GdnLayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.input_layernorm);
        allocator.free(self.post_attention_layernorm);
        allocator.free(self.in_proj_qkv);
        allocator.free(self.in_proj_z);
        allocator.free(self.in_proj_a);
        allocator.free(self.in_proj_b);
        allocator.free(self.out_proj);
        allocator.free(self.conv1d);
        allocator.free(self.a_log);
        allocator.free(self.dt_bias);
        allocator.free(self.norm_weight);
        allocator.free(self.mlp_gate);
        allocator.free(self.mlp_up);
        allocator.free(self.mlp_down);
    }
};

pub const FullAttnLayerWeights = struct {
    input_layernorm: []f32, // [D] (folded 1+w)
    post_attention_layernorm: []f32, // [D] (folded 1+w)
    q_proj: []f32, // [H_q * (2 if gate else 1) * head_dim, D]
    k_proj: []f32, // [H_kv * head_dim, D]
    v_proj: []f32, // [H_kv * head_dim, D]
    o_proj: []f32, // [D, H_q * head_dim]
    q_norm: []f32, // [head_dim] (folded 1+w)
    k_norm: []f32, // [head_dim] (folded 1+w)
    mlp_gate: []f32, // [d_ff, D]
    mlp_up: []f32, // [d_ff, D]
    mlp_down: []f32, // [D, d_ff]

    pub fn deinit(self: *FullAttnLayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.input_layernorm);
        allocator.free(self.post_attention_layernorm);
        allocator.free(self.q_proj);
        allocator.free(self.k_proj);
        allocator.free(self.v_proj);
        allocator.free(self.o_proj);
        allocator.free(self.q_norm);
        allocator.free(self.k_norm);
        allocator.free(self.mlp_gate);
        allocator.free(self.mlp_up);
        allocator.free(self.mlp_down);
    }
};

pub const LayerWeights = union(LayerType) {
    linear_attention: GdnLayerWeights,
    full_attention: FullAttnLayerWeights,

    pub fn deinit(self: *LayerWeights, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .linear_attention => |*w| w.deinit(allocator),
            .full_attention => |*w| w.deinit(allocator),
        }
    }
};

/// Decoded host FP32 weights for `Qwen3_5ForConditionalGeneration` / `Qwen3.8-27B`.
/// Zero-centered `(1.0 + w)` RMSNorm weights are already folded at load time;
/// `linear_attn.norm.weight` remains plain `w`.
pub const Qwen38HostWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen38Config,
    embed_tokens: []f32, // [vocab_size, D]
    final_norm: []f32, // [D] (folded 1+w)
    lm_head: ?[]f32, // [vocab_size, D] when untied; null when tied to embed_tokens
    layers: []LayerWeights,

    pub fn deinit(self: *Qwen38HostWeights) void {
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        if (self.lm_head) |h| self.allocator.free(h);
        self.allocator.free(self.final_norm);
        self.allocator.free(self.embed_tokens);
        self.config.deinit();
    }

    pub fn lmHeadWeights(self: *const Qwen38HostWeights) []const f32 {
        return self.lm_head orelse self.embed_tokens;
    }

    /// Loads `Qwen3_5ForConditionalGeneration` LM weights from a single-file or multi-shard
    /// Hugging Face directory (`model.language_model.*` prefix, skipping `model.visual.*` & `mtp.*`).
    pub fn loadFromSafetensorsDir(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
    ) (Qwen38Error || model.ShardedSafetensors.OpenDirError)!Qwen38HostWeights {
        var cfg = try Qwen38Config.loadFromDir(allocator, dir, io);
        errdefer cfg.deinit();

        var st = try model.ShardedSafetensors.openDir(allocator, dir, io);
        defer st.deinit();

        return loadFromSharded(allocator, cfg, &st);
    }

    /// Loads LM weights from an already-opened `ShardedSafetensors` (takes ownership of `cfg`).
    pub fn loadFromSharded(
        allocator: std.mem.Allocator,
        cfg: Qwen38Config,
        st: *const model.ShardedSafetensors,
    ) Qwen38Error!Qwen38HostWeights {
        try cfg.validate();

        // Detect `model.language_model.` vs `model.` prefix cleanly.
        const prefix: []const u8 = if (st.findTensor("model.language_model.embed_tokens.weight") != null)
            "model.language_model."
        else if (st.findTensor("model.embed_tokens.weight") != null)
            "model."
        else
            return error.MissingTensor;

        var name_buf: [256]u8 = undefined;

        const embed_name = std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidConfig;
        const embed_tokens = try loadTensorF32(allocator, st, embed_name, cfg.vocab_size * cfg.hidden_size, false);
        errdefer allocator.free(embed_tokens);

        const norm_name = std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{prefix}) catch return error.InvalidConfig;
        const final_norm = try loadTensorF32(allocator, st, norm_name, cfg.hidden_size, true);
        errdefer allocator.free(final_norm);

        var lm_head: ?[]f32 = null;
        errdefer if (lm_head) |h| allocator.free(h);
        if (!cfg.tie_word_embeddings) {
            if (st.findTensor("lm_head.weight") != null) {
                lm_head = try loadTensorF32(allocator, st, "lm_head.weight", cfg.vocab_size * cfg.hidden_size, false);
            } else {
                const alt_lm = std.fmt.bufPrint(&name_buf, "{s}lm_head.weight", .{prefix}) catch return error.InvalidConfig;
                lm_head = try loadTensorF32(allocator, st, alt_lm, cfg.vocab_size * cfg.hidden_size, false);
            }
        }

        const layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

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

        for (0..cfg.num_hidden_layers) |li| {
            switch (cfg.layer_types[li]) {
                .linear_attention => {
                    const in_norm = try loadLayerTensor(allocator, st, prefix, li, "input_layernorm.weight", d, true);
                    errdefer allocator.free(in_norm);
                    const post_norm = try loadLayerTensor(allocator, st, prefix, li, "post_attention_layernorm.weight", d, true);
                    errdefer allocator.free(post_norm);
                    const in_qkv = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.in_proj_qkv.weight", conv_dim * d, false);
                    errdefer allocator.free(in_qkv);
                    const in_z = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.in_proj_z.weight", val_dim * d, false);
                    errdefer allocator.free(in_z);
                    const in_a = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.in_proj_a.weight", hv * d, false);
                    errdefer allocator.free(in_a);
                    const in_b = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.in_proj_b.weight", hv * d, false);
                    errdefer allocator.free(in_b);
                    const out_proj = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.out_proj.weight", d * val_dim, false);
                    errdefer allocator.free(out_proj);
                    const conv1d = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.conv1d.weight", conv_dim * ck, false);
                    errdefer allocator.free(conv1d);
                    const a_log = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.A_log", hv, false);
                    errdefer allocator.free(a_log);
                    const dt_bias = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.dt_bias", hv, false);
                    errdefer allocator.free(dt_bias);
                    // CRITICAL: `linear_attn.norm.weight` is plain `w`, NOT `1 + w`!
                    const norm_w = try loadLayerTensor(allocator, st, prefix, li, "linear_attn.norm.weight", dv, false);
                    errdefer allocator.free(norm_w);
                    const mlp_gate = try loadLayerTensor(allocator, st, prefix, li, "mlp.gate_proj.weight", ff * d, false);
                    errdefer allocator.free(mlp_gate);
                    const mlp_up = try loadLayerTensor(allocator, st, prefix, li, "mlp.up_proj.weight", ff * d, false);
                    errdefer allocator.free(mlp_up);
                    const mlp_down = try loadLayerTensor(allocator, st, prefix, li, "mlp.down_proj.weight", d * ff, false);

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
                    const in_norm = try loadLayerTensor(allocator, st, prefix, li, "input_layernorm.weight", d, true);
                    errdefer allocator.free(in_norm);
                    const post_norm = try loadLayerTensor(allocator, st, prefix, li, "post_attention_layernorm.weight", d, true);
                    errdefer allocator.free(post_norm);
                    const q_proj = try loadLayerTensor(allocator, st, prefix, li, "self_attn.q_proj.weight", q_proj_out * d, false);
                    errdefer allocator.free(q_proj);
                    const k_proj = try loadLayerTensor(allocator, st, prefix, li, "self_attn.k_proj.weight", kv_dim * d, false);
                    errdefer allocator.free(k_proj);
                    const v_proj = try loadLayerTensor(allocator, st, prefix, li, "self_attn.v_proj.weight", kv_dim * d, false);
                    errdefer allocator.free(v_proj);
                    const o_proj = try loadLayerTensor(allocator, st, prefix, li, "self_attn.o_proj.weight", d * q_dim, false);
                    errdefer allocator.free(o_proj);
                    const q_norm = try loadLayerTensor(allocator, st, prefix, li, "self_attn.q_norm.weight", hd, true);
                    errdefer allocator.free(q_norm);
                    const k_norm = try loadLayerTensor(allocator, st, prefix, li, "self_attn.k_norm.weight", hd, true);
                    errdefer allocator.free(k_norm);
                    const mlp_gate = try loadLayerTensor(allocator, st, prefix, li, "mlp.gate_proj.weight", ff * d, false);
                    errdefer allocator.free(mlp_gate);
                    const mlp_up = try loadLayerTensor(allocator, st, prefix, li, "mlp.up_proj.weight", ff * d, false);
                    errdefer allocator.free(mlp_up);
                    const mlp_down = try loadLayerTensor(allocator, st, prefix, li, "mlp.down_proj.weight", d * ff, false);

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
            loaded_layers += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed_tokens,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
        };
    }

    /// Deterministic synthetic `Qwen3_5` model generator for CPU-vs-Metal parity tests.
    /// Takes ownership of `cfg`.
    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        cfg: Qwen38Config,
        seed: u64,
    ) Qwen38Error!Qwen38HostWeights {
        try cfg.validate();
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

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

        const embed_tokens = try allocRand(allocator, rand, cfg.vocab_size * d, 0.25);
        errdefer allocator.free(embed_tokens);
        const final_norm = try allocNorm(allocator, rand, d, true);
        errdefer allocator.free(final_norm);
        const lm_head: ?[]f32 = if (cfg.tie_word_embeddings) null else try allocRand(allocator, rand, cfg.vocab_size * d, 0.2);
        errdefer if (lm_head) |h| allocator.free(h);

        const layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        const scale_d: f32 = 0.35 / @sqrt(@as(f32, @floatFromInt(d)));
        const scale_ff: f32 = 0.35 / @sqrt(@as(f32, @floatFromInt(ff)));
        const scale_v: f32 = 0.35 / @sqrt(@as(f32, @floatFromInt(val_dim)));
        const scale_q: f32 = 0.35 / @sqrt(@as(f32, @floatFromInt(q_dim)));

        for (0..cfg.num_hidden_layers) |li| {
            switch (cfg.layer_types[li]) {
                .linear_attention => {
                    const in_norm = try allocNorm(allocator, rand, d, true);
                    errdefer allocator.free(in_norm);
                    const post_norm = try allocNorm(allocator, rand, d, true);
                    errdefer allocator.free(post_norm);
                    const in_qkv = try allocRand(allocator, rand, conv_dim * d, scale_d);
                    errdefer allocator.free(in_qkv);
                    const in_z = try allocRand(allocator, rand, val_dim * d, scale_d);
                    errdefer allocator.free(in_z);
                    const in_a = try allocRand(allocator, rand, hv * d, scale_d);
                    errdefer allocator.free(in_a);
                    const in_b = try allocRand(allocator, rand, hv * d, scale_d);
                    errdefer allocator.free(in_b);
                    const out_proj = try allocRand(allocator, rand, d * val_dim, scale_v);
                    errdefer allocator.free(out_proj);
                    const conv1d = try allocRand(allocator, rand, conv_dim * ck, 0.35);
                    errdefer allocator.free(conv1d);
                    const a_log = try allocRandRange(allocator, rand, hv, -2.5, -0.5);
                    errdefer allocator.free(a_log);
                    const dt_bias = try allocRandRange(allocator, rand, hv, -1.0, 0.5);
                    errdefer allocator.free(dt_bias);
                    const norm_w = try allocNorm(allocator, rand, dv, false);
                    errdefer allocator.free(norm_w);
                    const mlp_gate = try allocRand(allocator, rand, ff * d, scale_d);
                    errdefer allocator.free(mlp_gate);
                    const mlp_up = try allocRand(allocator, rand, ff * d, scale_d);
                    errdefer allocator.free(mlp_up);
                    const mlp_down = try allocRand(allocator, rand, d * ff, scale_ff);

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
                    const in_norm = try allocNorm(allocator, rand, d, true);
                    errdefer allocator.free(in_norm);
                    const post_norm = try allocNorm(allocator, rand, d, true);
                    errdefer allocator.free(post_norm);
                    const q_proj = try allocRand(allocator, rand, q_proj_out * d, scale_d);
                    errdefer allocator.free(q_proj);
                    const k_proj = try allocRand(allocator, rand, kv_dim * d, scale_d);
                    errdefer allocator.free(k_proj);
                    const v_proj = try allocRand(allocator, rand, kv_dim * d, scale_d);
                    errdefer allocator.free(v_proj);
                    const o_proj = try allocRand(allocator, rand, d * q_dim, scale_q);
                    errdefer allocator.free(o_proj);
                    const q_norm = try allocNorm(allocator, rand, hd, true);
                    errdefer allocator.free(q_norm);
                    const k_norm = try allocNorm(allocator, rand, hd, true);
                    errdefer allocator.free(k_norm);
                    const mlp_gate = try allocRand(allocator, rand, ff * d, scale_d);
                    errdefer allocator.free(mlp_gate);
                    const mlp_up = try allocRand(allocator, rand, ff * d, scale_d);
                    errdefer allocator.free(mlp_up);
                    const mlp_down = try allocRand(allocator, rand, d * ff, scale_ff);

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

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed_tokens,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
        };
    }
};

/// Native `Qwen3_5` / `Qwen3.8-27B` MTP-1 Drafter host FP32 weights (`15` tensors, shares
/// `embed_tokens` + `lm_head` with the main model; all RMSNorms folded `1 + w`).
pub const MtpHostWeights = struct {
    allocator: std.mem.Allocator,
    pre_fc_norm_embedding: []f32, // [D] (folded 1+w)
    pre_fc_norm_hidden: []f32, // [D] (folded 1+w)
    fc: []f32, // [D, 2*D]
    norm: []f32, // [D] (folded 1+w)
    layer0: FullAttnLayerWeights,

    pub fn deinit(self: *MtpHostWeights) void {
        self.layer0.deinit(self.allocator);
        self.allocator.free(self.norm);
        self.allocator.free(self.fc);
        self.allocator.free(self.pre_fc_norm_hidden);
        self.allocator.free(self.pre_fc_norm_embedding);
    }

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        cfg: *const Qwen38Config,
        seed: u64,
    ) Qwen38Error!MtpHostWeights {
        try cfg.validate();
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;

        const pre_fc_emb = try allocNorm(allocator, rand, d, true);
        errdefer allocator.free(pre_fc_emb);
        const pre_fc_hid = try allocNorm(allocator, rand, d, true);
        errdefer allocator.free(pre_fc_hid);
        const fc = try allocRand(allocator, rand, d * (2 * d), 0.12);
        errdefer allocator.free(fc);
        const norm = try allocNorm(allocator, rand, d, true);
        errdefer allocator.free(norm);

        const in_norm = try allocNorm(allocator, rand, d, true);
        errdefer allocator.free(in_norm);
        const post_norm = try allocNorm(allocator, rand, d, true);
        errdefer allocator.free(post_norm);
        const q_proj = try allocRand(allocator, rand, q_proj_out * d, 0.15);
        errdefer allocator.free(q_proj);
        const k_proj = try allocRand(allocator, rand, kv_dim * d, 0.15);
        errdefer allocator.free(k_proj);
        const v_proj = try allocRand(allocator, rand, kv_dim * d, 0.15);
        errdefer allocator.free(v_proj);
        const o_proj = try allocRand(allocator, rand, d * q_dim, 0.15);
        errdefer allocator.free(o_proj);
        const q_norm = try allocNorm(allocator, rand, hd, true);
        errdefer allocator.free(q_norm);
        const k_norm = try allocNorm(allocator, rand, hd, true);
        errdefer allocator.free(k_norm);
        const mlp_gate = try allocRand(allocator, rand, ff * d, 0.15);
        errdefer allocator.free(mlp_gate);
        const mlp_up = try allocRand(allocator, rand, ff * d, 0.15);
        errdefer allocator.free(mlp_up);
        const mlp_down = try allocRand(allocator, rand, d * ff, 0.15);

        return .{
            .allocator = allocator,
            .pre_fc_norm_embedding = pre_fc_emb,
            .pre_fc_norm_hidden = pre_fc_hid,
            .fc = fc,
            .norm = norm,
            .layer0 = .{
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
            },
        };
    }

    pub fn loadFromSharded(
        allocator: std.mem.Allocator,
        cfg: *const Qwen38Config,
        st: *const model.ShardedSafetensors,
    ) Qwen38Error!?MtpHostWeights {
        if (st.findTensor("mtp.fc.weight") == null) return null;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;

        const pre_fc_emb = try loadTensorF32(allocator, st, "mtp.pre_fc_norm_embedding.weight", d, true);
        errdefer allocator.free(pre_fc_emb);
        const pre_fc_hid = try loadTensorF32(allocator, st, "mtp.pre_fc_norm_hidden.weight", d, true);
        errdefer allocator.free(pre_fc_hid);
        const fc = try loadTensorF32(allocator, st, "mtp.fc.weight", d * 2 * d, false);
        errdefer allocator.free(fc);
        const norm = try loadTensorF32(allocator, st, "mtp.norm.weight", d, true);
        errdefer allocator.free(norm);

        const in_norm = try loadTensorF32(allocator, st, "mtp.layers.0.input_layernorm.weight", d, true);
        errdefer allocator.free(in_norm);
        const post_norm = try loadTensorF32(allocator, st, "mtp.layers.0.post_attention_layernorm.weight", d, true);
        errdefer allocator.free(post_norm);
        const q_proj = try loadTensorF32(allocator, st, "mtp.layers.0.self_attn.q_proj.weight", q_proj_out * d, false);
        errdefer allocator.free(q_proj);
        const k_proj = try loadTensorF32(allocator, st, "mtp.layers.0.self_attn.k_proj.weight", kv_dim * d, false);
        errdefer allocator.free(k_proj);
        const v_proj = try loadTensorF32(allocator, st, "mtp.layers.0.self_attn.v_proj.weight", kv_dim * d, false);
        errdefer allocator.free(v_proj);
        const o_proj = try loadTensorF32(allocator, st, "mtp.layers.0.self_attn.o_proj.weight", d * q_dim, false);
        errdefer allocator.free(o_proj);
        const q_norm = try loadTensorF32(allocator, st, "mtp.layers.0.self_attn.q_norm.weight", hd, true);
        errdefer allocator.free(q_norm);
        const k_norm = try loadTensorF32(allocator, st, "mtp.layers.0.self_attn.k_norm.weight", hd, true);
        errdefer allocator.free(k_norm);
        const mlp_gate = try loadTensorF32(allocator, st, "mtp.layers.0.mlp.gate_proj.weight", ff * d, false);
        errdefer allocator.free(mlp_gate);
        const mlp_up = try loadTensorF32(allocator, st, "mtp.layers.0.mlp.up_proj.weight", ff * d, false);
        errdefer allocator.free(mlp_up);
        const mlp_down = try loadTensorF32(allocator, st, "mtp.layers.0.mlp.down_proj.weight", d * ff, false);

        return .{
            .allocator = allocator,
            .pre_fc_norm_embedding = pre_fc_emb,
            .pre_fc_norm_hidden = pre_fc_hid,
            .fc = fc,
            .norm = norm,
            .layer0 = .{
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
            },
        };
    }
};

fn loadLayerTensor(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    prefix: []const u8,
    layer_idx: usize,
    suffix: []const u8,
    expected_len: usize,
    fold_plus_one: bool,
) Qwen38Error![]f32 {
    var buf: [256]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ prefix, layer_idx, suffix }) catch return error.InvalidConfig;
    return loadTensorF32(allocator, st, name, expected_len, fold_plus_one);
}

fn loadTensorF32(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    name: []const u8,
    expected_len: usize,
    fold_plus_one: bool,
) Qwen38Error![]f32 {
    const info = st.findTensor(name) orelse return error.MissingTensor;
    if (info.num_elements != expected_len) return error.TensorShapeMismatch;
    const out = try allocator.alloc(f32, expected_len);
    errdefer allocator.free(out);
    try st.copyTensorAsF32(name, out);
    if (fold_plus_one) {
        for (out) |*v| v.* += 1.0;
    }
    return out;
}

fn allocRand(allocator: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    }
    return out;
}

fn allocRandRange(allocator: std.mem.Allocator, rand: std.Random, n: usize, lo: f32, hi: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        v.* = lo + rand.float(f32) * (hi - lo);
    }
    return out;
}

fn allocNorm(allocator: std.mem.Allocator, rand: std.Random, n: usize, zero_centered_folded: bool) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        const raw = (rand.float(f32) * 2.0 - 1.0) * 0.15;
        v.* = if (zero_centered_folded) 1.0 + raw else 1.0 + raw;
    }
    return out;
}
