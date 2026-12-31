const std = @import("std");
const Io = std.Io;

pub const MAX_PHYSICAL_LAYERS: usize = 64;
pub const MAX_LOGICAL_VISITS: usize = 128;
pub const MAX_DSPARK_LAYERS: usize = 8;
pub const MAX_DSPARK_TAPS: usize = 8;

pub const OutputTokenMask = extern struct {
    pub const first: u32 = 199_998;
    pub const end: u32 = 200_058;
    pub const suppressed_logit: f32 = -1.0e4;

    start: u32 = first,
    blocked: [2]u32 = blk: {
        var bits = [_]u32{ 0, 0 };
        for (0..end - first) |i| {
            if (isForbidden(@intCast(first + i))) bits[i / 32] |= @as(u32, 1) << @intCast(i % 32);
        }
        break :blk bits;
    },

    pub fn isForbidden(tok: u32) bool {
        if (tok < first or tok >= end) return false;
        return switch (tok) {
            200_001, // <|message_model|>
            200_004, // <|content_text|>
            200_006, // <|content_model_end_sampling|>
            200_008, // <|content_thinking|>
            200_010, // <|end_message|>
            200_022, // <|content_tool_error|>
            200_049, // <|content_invoke_tool_json|>
            200_057, // <|content_invoke_tool_text|>
            => false,
            else => true,
        };
    }
};

pub const Inkling2Error = error{
    InvalidConfig,
    InvalidJson,
    UnsupportedArchitecture,
    UnsupportedQuantization,
    MissingField,
    ContextLengthExceeded,
    EmptyPrompt,
    InvalidTokenId,
    MissingWeight,
    WeightShapeMismatch,
    OutOfMemory,
};

pub const ExpertFormat = enum(u8) {
    nvfp4 = 0, // E2M1 packed u8 [E, out, in/2] + F8_E4M3 scales [E, out, in/16] + F32 outer factor [E]
    mxfp8 = 1, // F8_E4M3 u8 [E, out, in] + UE8M0 u8 scales [E, out, in/32]
    bf16 = 2, // Unquantized BF16 (unit tests / synthetic fixtures)
};

pub const VisionConfig = struct {
    text_hidden_size: usize = 2304,
    temporal_patch_size: usize = 2,
    native_patch_size: usize = 20,
    adapter_merge_size: usize = 2,
    projection_hidden_dim: usize = 4096,
    projector_bias: bool = false,
    hidden_size: usize = 1024,
    num_hidden_layers: usize = 23,
    num_attention_heads: usize = 16,
    num_channels: usize = 3,
    mlp_ratio: f32 = 4.0,
    posemb_grid_size: usize = 32,
    layer_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,

    pub fn headDim(self: VisionConfig) usize {
        return self.hidden_size / self.num_attention_heads;
    }

    pub fn mlpDim(self: VisionConfig) usize {
        return @intFromFloat(@round(@as(f64, @floatFromInt(self.hidden_size)) * @as(f64, self.mlp_ratio)));
    }

    pub fn patchInputDim(self: VisionConfig) usize {
        return self.num_channels * self.native_patch_size * self.native_patch_size;
    }

    pub fn mergedHiddenDim(self: VisionConfig) usize {
        return self.adapter_merge_size * self.adapter_merge_size * self.hidden_size;
    }

    pub fn tokenPatchPixels(self: VisionConfig) usize {
        return self.native_patch_size * self.adapter_merge_size;
    }

    pub fn validate(self: VisionConfig) Inkling2Error!void {
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_attention_heads == 0) return error.InvalidConfig;
        if (self.hidden_size % self.num_attention_heads != 0) return error.InvalidConfig;
        if (self.headDim() < 4 or self.headDim() % 4 != 0) return error.InvalidConfig;
        if (self.native_patch_size == 0 or self.adapter_merge_size == 0 or self.posemb_grid_size == 0) return error.InvalidConfig;
        if (self.projection_hidden_dim == 0 or self.text_hidden_size == 0) return error.InvalidConfig;
    }
};

pub const DSparkConfig = struct {
    hidden_size: usize = 2304,
    num_hidden_layers: usize = 3,
    num_attention_heads: usize = 24,
    num_key_value_heads: usize = 8,
    head_dim: usize = 128,
    intermediate_size: usize = 9216,
    max_position_embeddings: usize = 1_048_576,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    sliding_window_size: usize = 1024,
    is_sliding: [MAX_DSPARK_LAYERS]bool = blk: {
        var arr: [MAX_DSPARK_LAYERS]bool = @splat(false);
        arr[0] = true;
        arr[2] = true;
        break :blk arr;
    },
    block_size: usize = 8,
    markov_rank: usize = 256,
    tap_count: usize = 4,
    target_layer_ids: [MAX_DSPARK_TAPS]usize = .{ 5, 23, 41, 48, 0, 0, 0, 0 },

    pub fn qDim(self: DSparkConfig) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: DSparkConfig) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn validate(self: DSparkConfig, total_visits: usize) Inkling2Error!void {
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_hidden_layers > MAX_DSPARK_LAYERS) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if (self.num_attention_heads % self.num_key_value_heads != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or self.head_dim % 2 != 0) return error.InvalidConfig;
        if (self.block_size < 2 or self.block_size > 16) return error.InvalidConfig;
        if (self.markov_rank == 0 or self.tap_count == 0 or self.tap_count > MAX_DSPARK_TAPS) return error.InvalidConfig;
        for (self.target_layer_ids[0..self.tap_count]) |t| {
            if (t > total_visits) return error.InvalidConfig;
        }
    }
};

pub const Inkling2Config = struct {
    // Text trunk
    vocab_size: usize = 201_024,
    unpadded_vocab_size: usize = 200_058,
    hidden_size: usize = 2304,
    num_hidden_layers: usize = 24,
    num_attention_heads: usize = 24,
    num_key_value_heads: usize = 8,
    head_dim: usize = 128,
    d_rel: usize = 16,
    rel_extent: usize = 1024,
    sliding_window_size: usize = 1024,
    log_scaling_n_floor: usize = 8192,
    log_scaling_alpha: f32 = 0.1,
    rms_norm_eps: f32 = 1e-6,
    sconv_kernel_size: usize = 4,
    max_position_embeddings: usize = 1_048_576,
    qk_l2_clip_threshold: f32 = 22.627416997969522,
    rel_l2_clip_threshold: f32 = 8.0,
    n_layers_per_attn_res_block: usize = 6,
    attn_res_normalize_values: bool = true,
    use_value_norm_no_gamma: bool = true,
    final_logit_softcapping: f32 = 30.0,

    // Sparse MoE
    n_routed_experts: usize = 128,
    num_experts_per_tok: usize = 8,
    moe_intermediate_size: usize = 1152,
    mlp_gate_softcap: f32 = 4.0,
    mlp_up_softcap: f32 = 25.0,
    route_scale: f32 = 8.0,

    // Looped core
    core_start: usize = 6,
    core_end: usize = 18,
    num_passes: usize = 3,
    gate_rank: usize = 64,

    // Layer types & expert formats
    is_global: [MAX_PHYSICAL_LAYERS]bool = defaultGlobalFlags(),
    expert_format: [MAX_PHYSICAL_LAYERS]ExpertFormat = defaultExpertFormats(),

    // Tokens
    eos_token_id: u32 = 200_006,
    pad_token_id: u32 = 199_999,
    image_token_id: u32 = 200_054,
    stop_token_ids: [4]u32 = .{ 200_006, 0, 0, 0 },
    stop_token_count: usize = 1,

    // Optional Vision & Native DSpark drafter
    has_vision: bool = false,
    vision: VisionConfig = .{},
    has_dspark: bool = false,
    dspark: DSparkConfig = .{},

    pub fn defaultGlobalFlags() [MAX_PHYSICAL_LAYERS]bool {
        var arr: [MAX_PHYSICAL_LAYERS]bool = @splat(false);
        arr[5] = true;
        arr[11] = true;
        arr[17] = true;
        arr[23] = true;
        return arr;
    }

    pub fn defaultExpertFormats() [MAX_PHYSICAL_LAYERS]ExpertFormat {
        var arr: [MAX_PHYSICAL_LAYERS]ExpertFormat = @splat(.nvfp4);
        for (20..24) |i| arr[i] = .mxfp8;
        return arr;
    }

    pub fn qDim(self: *const Inkling2Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: *const Inkling2Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn relDim(self: *const Inkling2Config) usize {
        return self.num_attention_heads * self.d_rel;
    }

    pub fn isLoopLayer(self: *const Inkling2Config, layer_idx: usize) bool {
        return self.num_passes > 1 and layer_idx >= self.core_start and layer_idx < self.core_end;
    }

    pub fn isBlockBoundary(self: *const Inkling2Config, layer_idx: usize) bool {
        return (layer_idx % self.n_layers_per_attn_res_block) == 0;
    }

    pub fn numLoopLayers(self: *const Inkling2Config) usize {
        if (self.num_passes <= 1) return 0;
        return self.core_end - self.core_start;
    }

    pub fn totalVisits(self: *const Inkling2Config) usize {
        if (self.num_passes <= 1) return self.num_hidden_layers;
        return self.num_hidden_layers + (self.num_passes - 1) * (self.core_end - self.core_start);
    }

    /// Maps logical visit index `[0..totalVisits())` to `(physical_layer_idx, loop_pass_idx)`.
    pub const VisitInfo = struct {
        layer_idx: usize,
        pass_idx: usize, // 0 for prelude, first loop pass, and coda; 1..num_passes-1 for repeated core passes
        is_loop_restart: bool, // true at the first layer of pass >= 1
    };

    pub fn visitInfo(self: *const Inkling2Config, visit: usize) VisitInfo {
        if (self.num_passes <= 1 or visit < self.core_start) {
            return .{ .layer_idx = visit, .pass_idx = 0, .is_loop_restart = false };
        }
        const core_len = self.core_end - self.core_start;
        const rel = visit - self.core_start;
        if (rel < core_len * self.num_passes) {
            const pass = rel / core_len;
            const offset = rel % core_len;
            return .{
                .layer_idx = self.core_start + offset,
                .pass_idx = pass,
                .is_loop_restart = (pass > 0 and offset == 0),
            };
        }
        const coda_offset = rel - core_len * self.num_passes;
        return .{
            .layer_idx = self.core_end + coda_offset,
            .pass_idx = 0,
            .is_loop_restart = false,
        };
    }

    pub fn isStopToken(self: *const Inkling2Config, tok: u32) bool {
        for (self.stop_token_ids[0..self.stop_token_count]) |s| {
            if (tok == s) return true;
        }
        return false;
    }

    pub fn validate(self: *const Inkling2Config) Inkling2Error!void {
        if (self.vocab_size == 0 or self.unpadded_vocab_size == 0 or self.unpadded_vocab_size > self.vocab_size) return error.InvalidConfig;
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_hidden_layers > MAX_PHYSICAL_LAYERS) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if (self.num_attention_heads % self.num_key_value_heads != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or self.head_dim % 2 != 0) return error.InvalidConfig;
        if (self.d_rel == 0 or self.rel_extent == 0 or self.sliding_window_size == 0) return error.InvalidConfig;
        if (self.sconv_kernel_size < 2 or self.sconv_kernel_size > 16) return error.InvalidConfig;
        if (self.n_layers_per_attn_res_block == 0) return error.InvalidConfig;
        if (self.n_routed_experts == 0 or self.n_routed_experts > 256 or
            self.num_experts_per_tok == 0 or self.num_experts_per_tok > @min(16, self.n_routed_experts)) return error.InvalidConfig;
        if (self.moe_intermediate_size == 0) return error.InvalidConfig;
        if (self.num_passes == 0) return error.InvalidConfig;
        if (self.num_passes > 1) {
            if (self.core_start == 0 or self.core_start >= self.core_end or self.core_end > self.num_hidden_layers) return error.InvalidConfig;
            if (self.core_start % self.n_layers_per_attn_res_block != 0 or self.core_end % self.n_layers_per_attn_res_block != 0) return error.InvalidConfig;
            if (self.gate_rank == 0) return error.InvalidConfig;
        }
        if (self.totalVisits() > MAX_LOGICAL_VISITS) return error.InvalidConfig;
        if (self.has_vision) try self.vision.validate();
        if (self.has_dspark) try self.dspark.validate(self.totalVisits());
    }

    pub fn parseFromJson(allocator: std.mem.Allocator, json_bytes: []const u8) Inkling2Error!Inkling2Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;

        if (root.get("model_type")) |mt| {
            if (mt == .string) {
                if (!std.mem.eql(u8, mt.string, "inkling2_loop") and
                    !std.mem.eql(u8, mt.string, "inkling2") and
                    !std.mem.eql(u8, mt.string, "inkling2_loop_text"))
                {
                    return error.UnsupportedArchitecture;
                }
            }
        }

        const tc = if (root.get("text_config")) |v|
            (if (v == .object) v.object else return error.InvalidJson)
        else
            root;

        var cfg = Inkling2Config{};
        cfg.vocab_size = try reqUsize(tc, "vocab_size");
        cfg.unpadded_vocab_size = optUsize(tc, "unpadded_vocab_size") orelse cfg.vocab_size;
        cfg.hidden_size = try reqUsize(tc, "hidden_size");
        cfg.num_hidden_layers = try reqUsize(tc, "num_hidden_layers");
        cfg.num_attention_heads = try reqUsize(tc, "num_attention_heads");
        cfg.num_key_value_heads = try reqUsize(tc, "num_key_value_heads");
        cfg.head_dim = optUsize(tc, "head_dim") orelse (cfg.hidden_size / cfg.num_attention_heads);
        cfg.d_rel = optUsize(tc, "d_rel") orelse 16;
        cfg.rel_extent = optUsize(tc, "rel_extent") orelse 1024;
        cfg.sliding_window_size = optUsize(tc, "sliding_window_size") orelse 1024;
        cfg.log_scaling_n_floor = optUsize(tc, "log_scaling_n_floor") orelse 8192;
        cfg.log_scaling_alpha = optF32(tc, "log_scaling_alpha") orelse 0.1;
        cfg.rms_norm_eps = optF32(tc, "rms_norm_eps") orelse 1e-6;
        cfg.sconv_kernel_size = optUsize(tc, "sconv_kernel_size") orelse optUsize(tc, "conv_kernel_size") orelse 4;
        cfg.max_position_embeddings = optUsize(tc, "model_max_length") orelse optUsize(tc, "max_position_embeddings") orelse 1_048_576;
        cfg.qk_l2_clip_threshold = optF32(tc, "qk_l2_clip_threshold") orelse 22.627416997969522;
        cfg.rel_l2_clip_threshold = optF32(tc, "rel_l2_clip_threshold") orelse 8.0;
        cfg.n_layers_per_attn_res_block = optUsize(tc, "n_layers_per_attn_res_block") orelse 6;
        cfg.attn_res_normalize_values = optBool(tc, "attn_res_normalize_values") orelse true;
        cfg.use_value_norm_no_gamma = optBool(tc, "use_value_norm_no_gamma") orelse true;
        cfg.final_logit_softcapping = optF32(tc, "final_logit_softcapping") orelse 30.0;

        cfg.n_routed_experts = optUsize(tc, "n_routed_experts") orelse optUsize(tc, "num_local_experts") orelse 128;
        cfg.num_experts_per_tok = optUsize(tc, "num_experts_per_tok") orelse 8;
        cfg.moe_intermediate_size = optUsize(tc, "intermediate_size") orelse optUsize(tc, "moe_intermediate_size") orelse 1152;
        cfg.mlp_gate_softcap = optF32(tc, "mlp_gate_softcap") orelse 4.0;
        cfg.mlp_up_softcap = optF32(tc, "mlp_up_softcap") orelse 25.0;
        cfg.route_scale = optF32(tc, "route_scale") orelse optF32(tc, "routed_scaling_factor") orelse 8.0;

        // Global vs sliding layers
        @memset(&cfg.is_global, false);
        if (tc.get("local_layer_ids")) |ll| {
            if (ll != .array) return error.InvalidConfig;
            for (0..cfg.num_hidden_layers) |i| cfg.is_global[i] = true;
            for (ll.array.items) |item| {
                if (item != .integer or item.integer < 0) return error.InvalidConfig;
                const idx: usize = @intCast(item.integer);
                if (idx < cfg.num_hidden_layers) cfg.is_global[idx] = false;
            }
        } else if (tc.get("layer_types")) |lt| {
            if (lt != .array or lt.array.items.len != cfg.num_hidden_layers) return error.InvalidConfig;
            for (lt.array.items, 0..) |item, i| {
                if (item != .string) return error.InvalidConfig;
                cfg.is_global[i] = !std.mem.eql(u8, item.string, "hybrid_sliding");
            }
        } else {
            for (0..cfg.num_hidden_layers) |i| {
                cfg.is_global[i] = ((i + 1) % 6 == 0);
            }
        }

        // Loop config
        if (tc.get("loop_config")) |lc| {
            if (lc != .object) return error.InvalidConfig;
            cfg.core_start = optUsize(lc.object, "core_start") orelse 6;
            cfg.core_end = optUsize(lc.object, "core_end") orelse 18;
            cfg.num_passes = optUsize(lc.object, "num_passes") orelse 3;
            cfg.gate_rank = optUsize(lc.object, "gate_rank") orelse 64;
        } else if (tc.get("loop_num_passes") != null) {
            cfg.core_start = optUsize(tc, "loop_layer_index_start") orelse 6;
            cfg.core_end = optUsize(tc, "loop_layer_index_end") orelse 18;
            cfg.num_passes = optUsize(tc, "loop_num_passes") orelse 3;
            cfg.gate_rank = optUsize(tc, "loop_gate_rank") orelse 64;
        } else {
            cfg.num_passes = 1;
            cfg.core_start = 0;
            cfg.core_end = 0;
        }

        // EOS / image token IDs
        const eos: u32 = @intCast(optUsize(root, "eos_token_id") orelse optUsize(tc, "eos_token_id") orelse 200_006);
        cfg.eos_token_id = eos;
        cfg.stop_token_ids = .{ eos, 0, 0, 0 };
        cfg.stop_token_count = 1;
        cfg.image_token_id = @intCast(optUsize(root, "image_token_id") orelse 200_054);

        // Vision config
        if (root.get("vision_config")) |vv| {
            if (vv == .object) {
                const vo = vv.object;
                cfg.has_vision = true;
                cfg.vision = .{
                    .text_hidden_size = optUsize(vo, "text_hidden_size") orelse cfg.hidden_size,
                    .temporal_patch_size = optUsize(vo, "temporal_patch_size") orelse 2,
                    .native_patch_size = optUsize(vo, "native_patch_size") orelse 20,
                    .adapter_merge_size = optUsize(vo, "adapter_merge_size") orelse 2,
                    .projection_hidden_dim = optUsize(vo, "projection_hidden_dim") orelse 4096,
                    .projector_bias = optBool(vo, "projector_bias") orelse false,
                    .hidden_size = optUsize(vo, "hidden_size") orelse 1024,
                    .num_hidden_layers = optUsize(vo, "num_hidden_layers") orelse 23,
                    .num_attention_heads = optUsize(vo, "num_attention_heads") orelse 16,
                    .num_channels = optUsize(vo, "num_channels") orelse 3,
                    .mlp_ratio = optF32(vo, "mlp_ratio") orelse 4.0,
                    .posemb_grid_size = optUsize(vo, "posemb_grid_size") orelse 32,
                    .layer_norm_eps = optF32(vo, "layer_norm_eps") orelse 1e-5,
                    .rope_theta = optF32(vo, "rope_theta") orelse 10000.0,
                };
            }
        }

        // Native DSpark (`mtp_config`)
        if (root.get("mtp_config")) |mv| {
            if (mv == .object) {
                const mo = mv.object;
                cfg.has_dspark = true;
                var ds = DSparkConfig{
                    .hidden_size = optUsize(mo, "hidden_size") orelse cfg.hidden_size,
                    .num_hidden_layers = optUsize(mo, "num_hidden_layers") orelse 3,
                    .num_attention_heads = optUsize(mo, "num_attention_heads") orelse cfg.num_attention_heads,
                    .num_key_value_heads = optUsize(mo, "num_key_value_heads") orelse cfg.num_key_value_heads,
                    .head_dim = optUsize(mo, "head_dim") orelse cfg.head_dim,
                    .intermediate_size = optUsize(mo, "intermediate_size") orelse 9216,
                    .max_position_embeddings = optUsize(mo, "max_position_embeddings") orelse cfg.max_position_embeddings,
                    .rms_norm_eps = optF32(mo, "rms_norm_eps") orelse 1e-6,
                    .rope_theta = optF32(mo, "rope_theta") orelse 1_000_000.0,
                    .sliding_window_size = optUsize(mo, "sliding_window_size") orelse 1024,
                    .block_size = optUsize(mo, "block_size") orelse 8,
                    .markov_rank = optUsize(mo, "markov_rank") orelse 256,
                };
                @memset(&ds.is_sliding, false);
                if (mo.get("local_layer_ids")) |ll| {
                    if (ll == .array) {
                        for (ll.array.items) |item| {
                            if (item == .integer and item.integer >= 0) {
                                const idx: usize = @intCast(item.integer);
                                if (idx < MAX_DSPARK_LAYERS) ds.is_sliding[idx] = true;
                            }
                        }
                    }
                }
                if (mo.get("target_layer_ids")) |tl| {
                    if (tl == .array and tl.array.items.len > 0 and tl.array.items.len <= MAX_DSPARK_TAPS) {
                        ds.tap_count = tl.array.items.len;
                        for (tl.array.items, 0..) |item, i| {
                            if (item != .integer or item.integer < 0) return error.InvalidConfig;
                            ds.target_layer_ids[i] = @intCast(item.integer);
                        }
                    }
                }
                cfg.dspark = ds;
            }
        }

        try cfg.validate();
        return cfg;
    }

    /// Applies per-layer expert quantization metadata from `hf_quant_config.json`.
    pub fn applyQuantConfigJson(self: *Inkling2Config, allocator: std.mem.Allocator, json_bytes: []const u8) Inkling2Error!void {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;
        const model_obj = root.get("model") orelse return;
        if (model_obj != .object) return;
        const groups = model_obj.object.get("parameter_groups") orelse return;
        if (groups != .array) return;

        for (groups.array.items) |g_val| {
            if (g_val != .object) continue;
            const kind_val = g_val.object.get("weight_transform") orelse continue;
            if (kind_val != .string) continue;
            const fmt: ExpertFormat = if (std.mem.eql(u8, kind_val.string, "nvfp4_nearest"))
                .nvfp4
            else if (std.mem.eql(u8, kind_val.string, "mxfp8_nearest"))
                .mxfp8
            else
                continue;

            const tensors_val = g_val.object.get("tensors") orelse continue;
            if (tensors_val != .array) continue;
            for (tensors_val.array.items) |t_val| {
                if (t_val != .string) continue;
                if (extractLayerIdx(t_val.string)) |li| {
                    if (li < self.num_hidden_layers) {
                        self.expert_format[li] = fmt;
                    }
                }
            }
        }
    }

    pub fn parseFromDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !Inkling2Config {
        const cfg_path = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
        defer allocator.free(cfg_path);
        const bytes = try dir.readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(bytes);
        var cfg = try parseFromJson(allocator, bytes);

        const quant_path = try std.fs.path.join(allocator, &.{ dir_path, "hf_quant_config.json" });
        defer allocator.free(quant_path);
        if (dir.readFileAlloc(io, quant_path, allocator, .limited(4 * 1024 * 1024))) |qbytes| {
            defer allocator.free(qbytes);
            try cfg.applyQuantConfigJson(allocator, qbytes);
        } else |_| {}

        const gen_path = try std.fs.path.join(allocator, &.{ dir_path, "generation_config.json" });
        defer allocator.free(gen_path);
        if (dir.readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024))) |gbytes| {
            defer allocator.free(gbytes);
            if (std.json.parseFromSlice(std.json.Value, allocator, gbytes, .{})) |gp| {
                defer gp.deinit();
                if (gp.value == .object) {
                    if (optUsize(gp.value.object, "pad_token_id")) |p| cfg.pad_token_id = @intCast(p);
                    if (gp.value.object.get("eos_token_id")) |ev| {
                        if (ev == .integer and ev.integer >= 0) {
                            cfg.eos_token_id = @intCast(ev.integer);
                            cfg.stop_token_ids[0] = cfg.eos_token_id;
                            cfg.stop_token_count = 1;
                        } else if (ev == .array) {
                            var count: usize = 0;
                            for (ev.array.items) |it| {
                                if (it == .integer and it.integer >= 0 and count < 4) {
                                    cfg.stop_token_ids[count] = @intCast(it.integer);
                                    count += 1;
                                }
                            }
                            if (count > 0) {
                                cfg.eos_token_id = cfg.stop_token_ids[0];
                                cfg.stop_token_count = count;
                            }
                        }
                    }
                }
            } else |_| {}
        } else |_| {}

        return cfg;
    }
};

fn extractLayerIdx(name: []const u8) ?usize {
    const marker = "layers.";
    const pos = std.mem.indexOf(u8, name, marker) orelse return null;
    const after = name[pos + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, after, '.') orelse return null;
    return std.fmt.parseInt(usize, after[0..dot], 10) catch null;
}

fn reqUsize(obj: std.json.ObjectMap, key: []const u8) Inkling2Error!usize {
    const val = obj.get(key) orelse return error.MissingField;
    if (val != .integer or val.integer < 0) return error.InvalidConfig;
    return @intCast(val.integer);
}

fn optUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const val = obj.get(key) orelse return null;
    if (val != .integer or val.integer < 0) return null;
    return @intCast(val.integer);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn optBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}
