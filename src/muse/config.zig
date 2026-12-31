const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const core = @import("../core/mod.zig");

pub const AFFINE_GROUP_SIZE: usize = 64;
pub const KV_Q4_GROUP_SIZE: usize = 32;
pub const HINT8_BLOCK_SIZE: usize = metal.int8_kernels.w8a8_hadamard_block_size;
pub const HINT8_SEED: u32 = metal.int8_kernels.default_hadamard_seed;
pub const MAX_VISION_LAYERS: usize = 64;

/// KV cache precision for Muse Glimmer 1.5 sessions:
/// - `.f32`: Exact FP32 (unit/parity tests)
/// - `.i8`: Symmetric INT8 Group-64 (`132 B/tok/head` @ hd=128 -> 6.70 GiB @ 1M Global KV)
/// - `.q4`: Asymmetric INT4 Group-32 (`80 B/tok/head` @ hd=128 -> 4.06 GiB @ 1M Global KV)
pub const MuseKvPrecision = enum(u8) {
    f32 = 0,
    i8 = 1,
    q4 = 2,

    pub fn name(self: MuseKvPrecision) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .i8 => "i8",
            .q4 => "q4",
        };
    }

    pub fn fromMetalKvPrecision(p: metal.KvPrecision) MuseKvPrecision {
        return switch (p) {
            .f32 => .f32,
            .i8 => .i8,
        };
    }

    pub fn toMetalKvPrecision(self: MuseKvPrecision) metal.KvPrecision {
        return switch (self) {
            .f32 => .f32,
            .i8, .q4 => .i8,
        };
    }
};

pub const MuseError = error{
    InvalidConfig,
    InvalidJson,
    UnsupportedArchitecture,
    ContextLengthExceeded,
    EmptyPrompt,
    InvalidTokenId,
    OutOfMemory,
};

pub const LayerType = enum(u8) {
    sliding_attention = 0,
    full_attention = 1,
};

pub const VisionLayerType = enum(u8) {
    window_attention = 0,
    full_attention = 1,
};

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @intCast((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @intCast((bits +% rounding_bias) >> 16);
}

pub const MuseVisionConfig = struct {
    hidden_size: usize = 1536,
    intermediate_size: usize = 8960,
    num_attention_heads: usize = 16,
    num_hidden_layers: usize = 50,
    layer_norm_eps: f32 = 1e-5,
    patch_size: usize = 14,
    patch_temporal: usize = 2,
    merge_size: usize = 2,
    pos_emb_height: usize = 32,
    pos_emb_width: usize = 32,
    max_position_embeddings: usize = 1024,
    rope_theta: f32 = 10000.0,
    use_ij_pos_encoding: bool = true,
    out_hidden_size: usize = 6144,
    projector_hidden_size: usize = 4096,
    max_image_tokens: usize = 4096,
    layer_types: [MAX_VISION_LAYERS]VisionLayerType = defaultVisionLayerTypes(),

    pub fn defaultVisionLayerTypes() [MAX_VISION_LAYERS]VisionLayerType {
        var arr: [MAX_VISION_LAYERS]VisionLayerType = @splat(.window_attention);
        for (0..50) |i| {
            if ((i % 4) == 3 or i == 49) {
                arr[i] = .full_attention;
            }
        }
        return arr;
    }

    pub fn headDim(self: *const MuseVisionConfig) usize {
        return self.hidden_size / self.num_attention_heads;
    }

    pub fn patchInputDim(self: *const MuseVisionConfig) usize {
        return self.patch_temporal * 3 * self.patch_size * self.patch_size;
    }

    pub fn spatialFactor(self: *const MuseVisionConfig) usize {
        return self.patch_size * self.merge_size;
    }

    /// Window size in patches along each spatial axis (`pos_emb_height = 32`, i.e., 448px = 32*14).
    pub fn windowPatches(self: *const MuseVisionConfig) usize {
        return self.pos_emb_height;
    }

    pub fn layerType(self: *const MuseVisionConfig, idx: usize) VisionLayerType {
        if (idx < MAX_VISION_LAYERS) return self.layer_types[idx];
        return .full_attention;
    }

    pub fn validate(self: *const MuseVisionConfig) MuseError!void {
        if (self.hidden_size == 0 or self.intermediate_size == 0) return error.InvalidConfig;
        if (self.num_hidden_layers == 0 or self.num_hidden_layers > MAX_VISION_LAYERS) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or (self.hidden_size % self.num_attention_heads) != 0) return error.InvalidConfig;
        const hd = self.headDim();
        if (hd < 4 or (hd % 4) != 0 or hd > 256) return error.InvalidConfig;
        if (self.patch_size == 0 or self.patch_temporal == 0 or self.merge_size == 0) return error.InvalidConfig;
        if (self.pos_emb_height == 0 or self.pos_emb_width == 0) return error.InvalidConfig;
        if (self.pos_emb_height * self.pos_emb_width != self.max_position_embeddings) return error.InvalidConfig;
        if (self.out_hidden_size != self.hidden_size * self.merge_size * self.merge_size) return error.InvalidConfig;
        if (self.projector_hidden_size == 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.layer_norm_eps) or self.layer_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
    }
};

pub const MuseConfig = struct {
    allocator: std.mem.Allocator,

    // Core text backbone dimensions
    vocab_size: usize = 202_048,
    hidden_size: usize = 6656,
    intermediate_size: usize = 19_968,
    num_hidden_layers: usize = 52,
    num_attention_heads: usize = 32,
    num_key_value_heads: usize = 2,
    head_dim: usize = 128,
    sliding_window: usize = 2048,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    qk_scale_factor: f32 = 3.87,
    output_multiplier: f32 = 0.19611613513818404,
    final_logit_softcapping: f32 = 20.0,
    rope_theta: f32 = 500_000.0,
    max_position_embeddings: usize = 1_048_576,
    tie_word_embeddings: bool = false,

    // Special tokens
    bos_token_id: u32 = 200_000,
    eos_token_id: u32 = 200_001,
    pad_token_id: u32 = 200_018,
    stop_token_ids: [4]u32 = .{ 200_001, 200_008, 0, 0 },
    stop_token_count: usize = 2,

    // Per-layer hybrid attention schedule (`sliding_attention` + RoPE vs `full_attention` + NoPE)
    layer_types: []LayerType,
    layer_rope_theta: []f32,

    // Optional embedded Vision Tower + Projector
    has_vision: bool = false,
    vision_config: MuseVisionConfig = .{},
    image_token_id: u32 = 200_092, // <|patch|>
    video_token_id: u32 = 200_091, // <|video|>
    image_start_token_id: u32 = 200_080, // <|image_start|>
    image_end_token_id: u32 = 200_081, // <|image_end|>

    // Optional embedded DFlash-2 speculative drafter
    has_dflash2: bool = false,

    pub fn deinit(self: *MuseConfig) void {
        if (self.layer_types.len > 0) self.allocator.free(self.layer_types);
        if (self.layer_rope_theta.len > 0) self.allocator.free(self.layer_rope_theta);
        self.layer_types = &.{};
        self.layer_rope_theta = &.{};
    }

    pub fn clone(self: *const MuseConfig, allocator: std.mem.Allocator) !MuseConfig {
        var copy = self.*;
        copy.allocator = allocator;
        copy.layer_types = try allocator.dupe(LayerType, self.layer_types);
        errdefer allocator.free(copy.layer_types);
        copy.layer_rope_theta = try allocator.dupe(f32, self.layer_rope_theta);
        return copy;
    }

    pub fn qDim(self: *const MuseConfig) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: *const MuseConfig) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn gqaRatio(self: *const MuseConfig) usize {
        return self.num_attention_heads / self.num_key_value_heads;
    }

    pub fn numFullAttnLayers(self: *const MuseConfig) usize {
        var n: usize = 0;
        for (self.layer_types) |lt| {
            if (lt == .full_attention) n += 1;
        }
        return n;
    }

    pub fn numSlidingAttnLayers(self: *const MuseConfig) usize {
        return self.num_hidden_layers - self.numFullAttnLayers();
    }

    pub fn layerUsesRope(self: *const MuseConfig, layer_idx: usize) bool {
        return self.layer_rope_theta[layer_idx] > 0.0;
    }

    pub fn isStopToken(self: *const MuseConfig, tok: u32) bool {
        for (self.stop_token_ids[0..self.stop_token_count]) |s| {
            if (tok == s) return true;
        }
        return tok == self.eos_token_id;
    }

    pub fn canUseHint8(self: *const MuseConfig) bool {
        if ((self.hidden_size % HINT8_BLOCK_SIZE) != 0) return false;
        if ((self.intermediate_size % HINT8_BLOCK_SIZE) != 0) return false;
        if ((self.qDim() % HINT8_BLOCK_SIZE) != 0) return false;
        return true;
    }

    pub fn validate(self: *const MuseConfig) MuseError!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.intermediate_size == 0) return error.InvalidConfig;
        if (self.num_hidden_layers == 0) return error.InvalidConfig;
        if (self.layer_types.len != self.num_hidden_layers) return error.InvalidConfig;
        if (self.layer_rope_theta.len != self.num_hidden_layers) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or (self.head_dim % 2) != 0 or self.head_dim > 256) return error.InvalidConfig;
        if (self.sliding_window == 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.post_norm_eps) or self.post_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.qk_scale_factor) or self.qk_scale_factor <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.output_multiplier) or self.output_multiplier <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.final_logit_softcapping) or self.final_logit_softcapping < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
        if (self.stop_token_count > self.stop_token_ids.len) return error.InvalidConfig;
        if (self.has_vision) try self.vision_config.validate();
    }

    pub fn parseFromConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) MuseError!MuseConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;

        if (root.get("model_type")) |mt| {
            if (mt == .string) {
                if (!std.mem.eql(u8, mt.string, "muse_glimmer") and
                    !std.mem.eql(u8, mt.string, "muse_glimmer_text"))
                {
                    return error.UnsupportedArchitecture;
                }
            }
        }

        const tc = if (root.get("text_config")) |v| switch (v) {
            .object => |o| o,
            else => root,
        } else root;

        const num_layers = jsonUsize(tc, "num_hidden_layers") orelse return error.InvalidConfig;
        if (num_layers == 0) return error.InvalidConfig;

        var layer_types = try allocator.alloc(LayerType, num_layers);
        errdefer allocator.free(layer_types);
        var layer_rope_theta = try allocator.alloc(f32, num_layers);
        errdefer allocator.free(layer_rope_theta);

        var default_theta: f32 = 500_000.0;
        if (jsonF32(tc, "rope_theta")) |t| default_theta = t;
        if (tc.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (jsonF32(rp.object, "rope_theta")) |t| default_theta = t;
            }
        }

        if (tc.get("layer_types")) |lt_val| {
            if (lt_val != .array or lt_val.array.items.len != num_layers) return error.InvalidConfig;
            for (lt_val.array.items, 0..) |item, i| {
                if (item != .string) return error.InvalidConfig;
                if (std.mem.eql(u8, item.string, "sliding_attention")) {
                    layer_types[i] = .sliding_attention;
                } else if (std.mem.eql(u8, item.string, "full_attention")) {
                    layer_types[i] = .full_attention;
                } else {
                    return error.InvalidConfig;
                }
            }
        } else {
            for (0..num_layers) |i| {
                layer_types[i] = if ((i % 4) == 3) .full_attention else .sliding_attention;
            }
        }

        if (tc.get("layer_rope_theta")) |lrt_val| {
            if (lrt_val != .array or lrt_val.array.items.len != num_layers) return error.InvalidConfig;
            for (lrt_val.array.items, 0..) |item, i| {
                layer_rope_theta[i] = jsonNumberAsF32(item) orelse return error.InvalidConfig;
            }
        } else {
            for (0..num_layers) |i| {
                layer_rope_theta[i] = if (layer_types[i] == .sliding_attention) default_theta else 0.0;
            }
        }

        var cfg = MuseConfig{
            .allocator = allocator,
            .vocab_size = jsonUsize(tc, "vocab_size") orelse 202_048,
            .hidden_size = jsonUsize(tc, "hidden_size") orelse 6656,
            .intermediate_size = jsonUsize(tc, "intermediate_size") orelse 19_968,
            .num_hidden_layers = num_layers,
            .num_attention_heads = jsonUsize(tc, "num_attention_heads") orelse 32,
            .num_key_value_heads = jsonUsize(tc, "num_key_value_heads") orelse 2,
            .head_dim = jsonUsize(tc, "head_dim") orelse 128,
            .sliding_window = jsonUsize(tc, "sliding_window") orelse 2048,
            .rms_norm_eps = jsonF32(tc, "rms_norm_eps") orelse 1e-5,
            .post_norm_eps = jsonF32(tc, "post_norm_eps") orelse 1e-8,
            .qk_scale_factor = jsonF32(tc, "qk_scale_factor") orelse 3.87,
            .output_multiplier = jsonF32(tc, "output_multiplier") orelse 0.19611613513818404,
            .final_logit_softcapping = jsonF32(tc, "final_logit_softcapping") orelse 20.0,
            .rope_theta = default_theta,
            .max_position_embeddings = jsonUsize(tc, "max_position_embeddings") orelse 1_048_576,
            .tie_word_embeddings = jsonBool(tc, "tie_word_embeddings") orelse false,
            .bos_token_id = @intCast(jsonUsize(tc, "bos_token_id") orelse 200_000),
            .eos_token_id = @intCast(jsonUsize(tc, "eos_token_id") orelse 200_001),
            .pad_token_id = @intCast(jsonUsize(tc, "pad_token_id") orelse 200_018),
            .layer_types = layer_types,
            .layer_rope_theta = layer_rope_theta,
        };

        cfg.stop_token_ids = .{ cfg.eos_token_id, 200_008, 0, 0 };
        cfg.stop_token_count = if (cfg.eos_token_id == 200_008) 1 else 2;
        if (tc.get("eos_token_id")) |ev| {
            if (ev == .array and ev.array.items.len > 0) {
                var sc: usize = 0;
                for (ev.array.items) |it| {
                    if (it == .integer and it.integer >= 0 and sc < cfg.stop_token_ids.len) {
                        cfg.stop_token_ids[sc] = @intCast(it.integer);
                        sc += 1;
                    }
                }
                if (sc > 0) {
                    cfg.eos_token_id = cfg.stop_token_ids[0];
                    cfg.stop_token_count = sc;
                }
            }
        }

        if (jsonUsize(root, "image_token_id")) |v| cfg.image_token_id = @intCast(v);
        if (jsonUsize(root, "video_token_id")) |v| cfg.video_token_id = @intCast(v);

        if (root.get("vision_config")) |vc_val| {
            if (vc_val == .object) {
                const vc = vc_val.object;
                cfg.has_vision = true;
                var vcfg = MuseVisionConfig{};
                if (jsonUsize(vc, "hidden_size")) |v| vcfg.hidden_size = v;
                if (jsonUsize(vc, "intermediate_size")) |v| vcfg.intermediate_size = v;
                if (jsonUsize(vc, "num_attention_heads")) |v| vcfg.num_attention_heads = v;
                if (jsonUsize(vc, "num_hidden_layers")) |v| vcfg.num_hidden_layers = v;
                if (jsonF32(vc, "layer_norm_eps")) |v| vcfg.layer_norm_eps = v;
                if (jsonUsize(vc, "patch_size")) |v| vcfg.patch_size = v;
                if (jsonUsize(vc, "patch_temporal")) |v| vcfg.patch_temporal = v;
                if (jsonUsize(vc, "merge_size")) |v| vcfg.merge_size = v;
                if (jsonUsize(vc, "pos_emb_height")) |v| vcfg.pos_emb_height = v;
                if (jsonUsize(vc, "pos_emb_width")) |v| vcfg.pos_emb_width = v;
                if (jsonUsize(vc, "max_position_embeddings")) |v| vcfg.max_position_embeddings = v;
                if (jsonBool(vc, "use_ij_pos_encoding")) |v| vcfg.use_ij_pos_encoding = v;
                if (vc.get("rope_parameters")) |rp| {
                    if (rp == .object) {
                        if (jsonF32(rp.object, "rope_theta")) |t| vcfg.rope_theta = t;
                    }
                } else if (jsonF32(vc, "rope_theta")) |t| {
                    vcfg.rope_theta = t;
                }
                if (jsonUsize(root, "out_hidden_size")) |v| vcfg.out_hidden_size = v else vcfg.out_hidden_size = vcfg.hidden_size * vcfg.merge_size * vcfg.merge_size;
                if (jsonUsize(root, "projector_hidden_size")) |v| vcfg.projector_hidden_size = v;

                if (vc.get("layer_types")) |vlt| {
                    if (vlt == .array and vlt.array.items.len == vcfg.num_hidden_layers and vcfg.num_hidden_layers <= MAX_VISION_LAYERS) {
                        for (vlt.array.items, 0..) |item, i| {
                            if (item != .string) return error.InvalidConfig;
                            if (std.mem.eql(u8, item.string, "window_attention")) {
                                vcfg.layer_types[i] = .window_attention;
                            } else if (std.mem.eql(u8, item.string, "full_attention")) {
                                vcfg.layer_types[i] = .full_attention;
                            } else {
                                return error.InvalidConfig;
                            }
                        }
                    }
                }
                cfg.vision_config = vcfg;
            }
        }

        try cfg.validate();
        return cfg;
    }

    pub fn loadFromDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !MuseConfig {
        const cfg_path = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_bytes = try dir.readFileAlloc(io, cfg_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(cfg_bytes);
        var cfg = try parseFromConfigJson(allocator, cfg_bytes);
        errdefer cfg.deinit();

        // Merge generation_config.json stop tokens if present
        const gen_path = try std.fs.path.join(allocator, &.{ dir_path, "generation_config.json" });
        defer allocator.free(gen_path);
        if (dir.readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024))) |gen_bytes| {
            defer allocator.free(gen_bytes);
            if (std.json.parseFromSlice(std.json.Value, allocator, gen_bytes, .{})) |*gp| {
                defer gp.deinit();
                if (gp.value == .object) {
                    if (gp.value.object.get("eos_token_id")) |ev| {
                        if (ev == .array and ev.array.items.len > 0) {
                            var sc: usize = 0;
                            for (ev.array.items) |it| {
                                if (it == .integer and it.integer >= 0 and sc < cfg.stop_token_ids.len) {
                                    cfg.stop_token_ids[sc] = @intCast(it.integer);
                                    sc += 1;
                                }
                            }
                            if (sc > 0) {
                                cfg.eos_token_id = cfg.stop_token_ids[0];
                                cfg.stop_token_count = sc;
                            }
                        }
                    }
                }
            } else |_| {}
        } else |_| {}

        // Merge processor_config.json max_image_tokens if present
        if (cfg.has_vision) {
            const proc_path = try std.fs.path.join(allocator, &.{ dir_path, "processor_config.json" });
            defer allocator.free(proc_path);
            if (dir.readFileAlloc(io, proc_path, allocator, .limited(1024 * 1024))) |proc_bytes| {
                defer allocator.free(proc_bytes);
                if (std.json.parseFromSlice(std.json.Value, allocator, proc_bytes, .{})) |*pp| {
                    defer pp.deinit();
                    if (pp.value == .object) {
                        if (pp.value.object.get("image_processor")) |ip| {
                            if (ip == .object) {
                                if (jsonUsize(ip.object, "max_image_tokens")) |v| {
                                    if (v > 0) cfg.vision_config.max_image_tokens = v;
                                }
                            }
                        }
                    }
                } else |_| {}
            } else |_| {}
        }

        try cfg.validate();
        return cfg;
    }
};

/// Canonical HINT8-PC host matrix (`[rows, cols]` `i8` + `[rows]` `f32` per-channel scales,
/// rotated by 256-point signed Walsh-Hadamard transform with `seed = HINT8_SEED`).
pub const Hint8HostMatrix = struct {
    rows: usize,
    cols: usize,
    weight: []i8,
    scales: []f32,
    seed: u32 = HINT8_SEED,

    pub fn deinit(self: *Hint8HostMatrix, allocator: std.mem.Allocator) void {
        if (self.weight.len > 0) allocator.free(self.weight);
        if (self.scales.len > 0) allocator.free(self.scales);
        self.weight = &.{};
        self.scales = &.{};
    }

    pub fn quantizeFromF32(
        allocator: std.mem.Allocator,
        src: []const f32,
        rows: usize,
        cols: usize,
        seed: u32,
    ) !Hint8HostMatrix {
        return packRows(allocator, src, rows, cols, seed, .weights);
    }

    fn packRows(
        allocator: std.mem.Allocator,
        src: []const f32,
        rows: usize,
        cols: usize,
        seed: u32,
        comptime source: enum { weights, seeded_fixture },
    ) !Hint8HostMatrix {
        std.debug.assert(src.len == rows * cols);
        std.debug.assert((cols % HINT8_BLOCK_SIZE) == 0);
        const weight = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(weight);
        const scales = try allocator.alloc(f32, rows);
        errdefer allocator.free(scales);

        var rot_row = try allocator.alloc(f32, cols);
        defer allocator.free(rot_row);

        const num_blocks = cols / HINT8_BLOCK_SIZE;
        var signs: [HINT8_BLOCK_SIZE]f32 = undefined;
        for (0..rows) |r| {
            const row_src = src[r * cols .. (r + 1) * cols];
            var row_max: f32 = 0.0;
            for (0..num_blocks) |b| {
                const col_base = b * HINT8_BLOCK_SIZE;
                var block: [HINT8_BLOCK_SIZE]f32 = undefined;
                for (0..HINT8_BLOCK_SIZE) |j| {
                    signs[j] = metal.int8_kernels.hadamardSignF32(@intCast(col_base + j), seed);
                    block[j] = row_src[col_base + j] * signs[j];
                }
                metal.int8_kernels.fwht256InPlace(&block);
                for (0..HINT8_BLOCK_SIZE) |j| {
                    rot_row[col_base + j] = block[j];
                    row_max = @max(row_max, @abs(block[j]));
                }
            }
            const scale: f32 = if (row_max > 0.0) row_max / 127.0 else 1.0;
            const inv_scale: f32 = core.quant.safeInvScaleI8(row_max);
            scales[r] = scale;
            const row_dst = weight[r * cols .. (r + 1) * cols];
            for (row_dst, rot_row) |*q, value| {
                const scaled = value * inv_scale;
                // Keep the synthetic PRNG's seed-to-matrix mapping stable.
                q.* = switch (source) {
                    .weights => core.quant.roundToNearestEvenI8(scaled),
                    .seeded_fixture => @intFromFloat(@round(std.math.clamp(scaled, -127.0, 127.0))),
                };
            }
        }

        return .{
            .rows = rows,
            .cols = cols,
            .weight = weight,
            .scales = scales,
            .seed = seed,
        };
    }

    /// Dequantizes a single row back into the unrotated space (`W_orig = W_rot * H_256 * D(seed)`).
    pub fn dequantizeRowToF32(self: *const Hint8HostMatrix, row: usize, dst: []f32) void {
        std.debug.assert(dst.len == self.cols);
        const s = self.scales[row];
        const w_row = self.weight[row * self.cols .. (row + 1) * self.cols];
        const num_blocks = self.cols / HINT8_BLOCK_SIZE;
        for (0..num_blocks) |b| {
            const col_base = b * HINT8_BLOCK_SIZE;
            var block: [HINT8_BLOCK_SIZE]f32 = undefined;
            for (0..HINT8_BLOCK_SIZE) |j| {
                block[j] = @as(f32, @floatFromInt(w_row[col_base + j])) * s;
            }
            metal.int8_kernels.fwht256InPlace(&block);
            for (0..HINT8_BLOCK_SIZE) |j| {
                const sign = metal.int8_kernels.hadamardSignF32(@intCast(col_base + j), self.seed);
                dst[col_base + j] = block[j] * sign;
            }
        }
    }
};

/// Affine-U8 Group-64 host matrix (for compact `embed_tokens` lookup table matching Qwen4 & DFlash-2).
pub const AffineG64HostMatrix = struct {
    rows: usize,
    cols: usize,
    weight: []u8, // [rows, cols]
    scales: []u16, // [rows, cols / 64] bf16
    biases: []u16, // [rows, cols / 64] bf16

    pub fn deinit(self: *AffineG64HostMatrix, allocator: std.mem.Allocator) void {
        if (self.weight.len > 0) allocator.free(self.weight);
        if (self.scales.len > 0) allocator.free(self.scales);
        if (self.biases.len > 0) allocator.free(self.biases);
        self.weight = &.{};
        self.scales = &.{};
        self.biases = &.{};
    }

    pub fn quantizeFromF32(allocator: std.mem.Allocator, src: []const f32, rows: usize, cols: usize) !AffineG64HostMatrix {
        std.debug.assert(src.len == rows * cols and (cols % AFFINE_GROUP_SIZE) == 0);
        const groups = cols / AFFINE_GROUP_SIZE;
        const weight = try allocator.alloc(u8, rows * cols);
        errdefer allocator.free(weight);
        const scales = try allocator.alloc(u16, rows * groups);
        errdefer allocator.free(scales);
        const biases = try allocator.alloc(u16, rows * groups);
        errdefer allocator.free(biases);

        for (0..rows) |r| {
            for (0..groups) |g| {
                const base = r * cols + g * AFFINE_GROUP_SIZE;
                var min_v: f32 = src[base];
                var max_v: f32 = src[base];
                for (1..AFFINE_GROUP_SIZE) |j| {
                    const v = src[base + j];
                    if (v < min_v) min_v = v;
                    if (v > max_v) max_v = v;
                }
                const range = max_v - min_v;
                const scale_f32: f32 = if (range > 0.0) range / 255.0 else 0.0;
                const scale_bf = f32ToBf16(scale_f32);
                const bias_bf = f32ToBf16(min_v);
                const s_eff = bf16ToF32(scale_bf);
                const b_eff = bf16ToF32(bias_bf);
                scales[r * groups + g] = scale_bf;
                biases[r * groups + g] = bias_bf;
                for (0..AFFINE_GROUP_SIZE) |j| {
                    const q_f = if (s_eff > 0.0) std.math.clamp(@round((src[base + j] - b_eff) / s_eff), 0.0, 255.0) else 0.0;
                    weight[base + j] = @intFromFloat(q_f);
                }
            }
        }
        return .{ .rows = rows, .cols = cols, .weight = weight, .scales = scales, .biases = biases };
    }

    pub fn dequantizeRowToF32(self: *const AffineG64HostMatrix, row: usize, dst: []f32) void {
        const groups = self.cols / AFFINE_GROUP_SIZE;
        for (0..groups) |g| {
            const s = bf16ToF32(self.scales[row * groups + g]);
            const b = bf16ToF32(self.biases[row * groups + g]);
            const base = row * self.cols + g * AFFINE_GROUP_SIZE;
            for (0..AFFINE_GROUP_SIZE) |j| {
                dst[g * AFFINE_GROUP_SIZE + j] = @as(f32, @floatFromInt(self.weight[base + j])) * s + b;
            }
        }
    }
};

pub const MuseHostLayerWeights = struct {
    // Effective RMSNorm weights (`1.0 + raw_weight` already folded!)
    input_layernorm: []f32, // [hidden_size]
    post_attention_layernorm: []f32, // [hidden_size]
    pre_feedforward_layernorm: []f32, // [hidden_size]
    post_feedforward_layernorm: []f32, // [hidden_size]

    // Attention HINT8-PC projections
    q_proj: Hint8HostMatrix, // [q_dim, hidden_size]
    k_proj: Hint8HostMatrix, // [kv_dim, hidden_size]
    v_proj: Hint8HostMatrix, // [kv_dim, hidden_size]
    gate_proj: Hint8HostMatrix, // [q_dim, hidden_size]
    o_proj: Hint8HostMatrix, // [hidden_size, q_dim]

    // SwiGLU MLP HINT8-PC projections
    mlp_gate_proj: Hint8HostMatrix, // [intermediate_size, hidden_size]
    mlp_up_proj: Hint8HostMatrix, // [intermediate_size, hidden_size]
    mlp_down_proj: Hint8HostMatrix, // [hidden_size, intermediate_size]

    pub fn deinit(self: *MuseHostLayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.input_layernorm);
        allocator.free(self.post_attention_layernorm);
        allocator.free(self.pre_feedforward_layernorm);
        allocator.free(self.post_feedforward_layernorm);
        self.q_proj.deinit(allocator);
        self.k_proj.deinit(allocator);
        self.v_proj.deinit(allocator);
        self.gate_proj.deinit(allocator);
        self.o_proj.deinit(allocator);
        self.mlp_gate_proj.deinit(allocator);
        self.mlp_up_proj.deinit(allocator);
        self.mlp_down_proj.deinit(allocator);
    }
};

pub const MuseVisionHostLayerWeights = struct {
    norm1_w: []f32,
    norm1_b: []f32,
    norm2_w: []f32,
    norm2_b: []f32,
    q_proj: Hint8HostMatrix,
    q_bias: []f32,
    k_proj: Hint8HostMatrix,
    k_bias: []f32,
    v_proj: Hint8HostMatrix,
    v_bias: []f32,
    o_proj: Hint8HostMatrix,
    o_bias: []f32,
    fc1: Hint8HostMatrix,
    fc1_bias: []f32,
    fc2: Hint8HostMatrix,
    fc2_bias: []f32,

    pub fn deinit(self: *MuseVisionHostLayerWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.norm1_w);
        allocator.free(self.norm1_b);
        allocator.free(self.norm2_w);
        allocator.free(self.norm2_b);
        self.q_proj.deinit(allocator);
        allocator.free(self.q_bias);
        self.k_proj.deinit(allocator);
        allocator.free(self.k_bias);
        self.v_proj.deinit(allocator);
        allocator.free(self.v_bias);
        self.o_proj.deinit(allocator);
        allocator.free(self.o_bias);
        self.fc1.deinit(allocator);
        allocator.free(self.fc1_bias);
        self.fc2.deinit(allocator);
        allocator.free(self.fc2_bias);
    }
};

pub const MuseVisionHostWeights = struct {
    patch_embedding: []f16, // [D_vis, patch_in]
    position_embedding_table: []f16, // [max_pos, D_vis]
    ln_pre_w: []f32,
    ln_pre_b: []f32,
    ln_post_w: []f32,
    ln_post_b: []f32,
    layers: []MuseVisionHostLayerWeights,
    adapter_fc1: Hint8HostMatrix, // [projector_hidden, out_hidden]
    adapter_fc2: Hint8HostMatrix, // [projector_hidden, projector_hidden]
    vision_projection: Hint8HostMatrix, // [text_hidden, projector_hidden]

    pub fn deinit(self: *MuseVisionHostWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.patch_embedding);
        allocator.free(self.position_embedding_table);
        allocator.free(self.ln_pre_w);
        allocator.free(self.ln_pre_b);
        allocator.free(self.ln_post_w);
        allocator.free(self.ln_post_b);
        for (self.layers) |*l| l.deinit(allocator);
        allocator.free(self.layers);
        self.adapter_fc1.deinit(allocator);
        self.adapter_fc2.deinit(allocator);
        self.vision_projection.deinit(allocator);
    }
};

pub const MuseHostWeights = struct {
    allocator: std.mem.Allocator,
    config: MuseConfig,
    embed_tokens: AffineG64HostMatrix,
    final_norm: []f32, // effective `1.0 + raw_weight`
    lm_head: Hint8HostMatrix,
    layers: []MuseHostLayerWeights,
    vision: ?MuseVisionHostWeights = null,

    pub fn deinit(self: *MuseHostWeights) void {
        const a = self.allocator;
        self.embed_tokens.deinit(a);
        a.free(self.final_norm);
        self.lm_head.deinit(a);
        for (self.layers) |*l| l.deinit(a);
        a.free(self.layers);
        if (self.vision) |*v| v.deinit(a);
        self.config.deinit();
    }

    /// Deterministic synthetic fixture generator for CPU-vs-Metal parity and RFRT roundtrip tests.
    pub fn initSynthetic(allocator: std.mem.Allocator, base_cfg: MuseConfig, seed: u64) !MuseHostWeights {
        var cfg = try base_cfg.clone(allocator);
        errdefer cfg.deinit();
        try cfg.validate();

        var rng = std.Random.DefaultPrng.init(seed);
        const rand = rng.random();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        const embed_f32 = try allocRandF32(allocator, rand, cfg.vocab_size * d, 0.25);
        defer allocator.free(embed_f32);
        var embed_tokens = try AffineG64HostMatrix.quantizeFromF32(allocator, embed_f32, cfg.vocab_size, d);
        errdefer embed_tokens.deinit(allocator);

        const final_norm = try allocRandNormF32(allocator, rand, d);
        errdefer allocator.free(final_norm);

        const lm_f32 = try allocRandF32(allocator, rand, cfg.vocab_size * d, 0.08);
        defer allocator.free(lm_f32);
        var lm_head = try Hint8HostMatrix.quantizeFromF32(allocator, lm_f32, cfg.vocab_size, d, HINT8_SEED);
        errdefer lm_head.deinit(allocator);

        const layers = try allocator.alloc(MuseHostLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit(allocator);
            allocator.free(layers);
        }

        for (0..cfg.num_hidden_layers) |li| {
            const in_ln = try allocRandNormF32(allocator, rand, d);
            errdefer allocator.free(in_ln);
            const post_attn_ln = try allocRandNormF32(allocator, rand, d);
            errdefer allocator.free(post_attn_ln);
            const pre_ffn_ln = try allocRandNormF32(allocator, rand, d);
            errdefer allocator.free(pre_ffn_ln);
            const post_ffn_ln = try allocRandNormF32(allocator, rand, d);
            errdefer allocator.free(post_ffn_ln);

            var qp = try randHint8(allocator, rand, q_dim, d, 0.08);
            errdefer qp.deinit(allocator);
            var kp = try randHint8(allocator, rand, kv_dim, d, 0.08);
            errdefer kp.deinit(allocator);
            var vp = try randHint8(allocator, rand, kv_dim, d, 0.08);
            errdefer vp.deinit(allocator);
            var gp = try randHint8(allocator, rand, q_dim, d, 0.08);
            errdefer gp.deinit(allocator);
            var op = try randHint8(allocator, rand, d, q_dim, 0.06);
            errdefer op.deinit(allocator);
            var mgp = try randHint8(allocator, rand, ff, d, 0.06);
            errdefer mgp.deinit(allocator);
            var mup = try randHint8(allocator, rand, ff, d, 0.06);
            errdefer mup.deinit(allocator);
            var mdp = try randHint8(allocator, rand, d, ff, 0.05);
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

        var vision_opt: ?MuseVisionHostWeights = null;
        errdefer if (vision_opt) |*v| v.deinit(allocator);
        if (cfg.has_vision) {
            const vc = cfg.vision_config;
            const dv = vc.hidden_size;
            const dff_v = vc.intermediate_size;
            const pin = vc.patchInputDim();

            const pe = try allocRandF16(allocator, rand, dv * pin, 0.08);
            errdefer allocator.free(pe);
            const pos_tab = try allocRandF16(allocator, rand, vc.max_position_embeddings * dv, 0.05);
            errdefer allocator.free(pos_tab);
            const ln_pre_w = try allocRandNormF32(allocator, rand, dv);
            errdefer allocator.free(ln_pre_w);
            const ln_pre_b = try allocRandF32(allocator, rand, dv, 0.02);
            errdefer allocator.free(ln_pre_b);
            const ln_post_w = try allocRandNormF32(allocator, rand, dv);
            errdefer allocator.free(ln_post_w);
            const ln_post_b = try allocRandF32(allocator, rand, dv, 0.02);
            errdefer allocator.free(ln_post_b);

            const vlayers = try allocator.alloc(MuseVisionHostLayerWeights, vc.num_hidden_layers);
            var vbuilt: usize = 0;
            errdefer {
                for (vlayers[0..vbuilt]) |*vl| vl.deinit(allocator);
                allocator.free(vlayers);
            }
            for (0..vc.num_hidden_layers) |vli| {
                const n1w = try allocRandNormF32(allocator, rand, dv);
                errdefer allocator.free(n1w);
                const n1b = try allocRandF32(allocator, rand, dv, 0.02);
                errdefer allocator.free(n1b);
                const n2w = try allocRandNormF32(allocator, rand, dv);
                errdefer allocator.free(n2w);
                const n2b = try allocRandF32(allocator, rand, dv, 0.02);
                errdefer allocator.free(n2b);
                var vq = try randHint8(allocator, rand, dv, dv, 0.08);
                errdefer vq.deinit(allocator);
                const vqb = try allocRandF32(allocator, rand, dv, 0.02);
                errdefer allocator.free(vqb);
                var vk = try randHint8(allocator, rand, dv, dv, 0.08);
                errdefer vk.deinit(allocator);
                const vkb = try allocRandF32(allocator, rand, dv, 0.02);
                errdefer allocator.free(vkb);
                var vv = try randHint8(allocator, rand, dv, dv, 0.08);
                errdefer vv.deinit(allocator);
                const vvb = try allocRandF32(allocator, rand, dv, 0.02);
                errdefer allocator.free(vvb);
                var vo = try randHint8(allocator, rand, dv, dv, 0.08);
                errdefer vo.deinit(allocator);
                const vob = try allocRandF32(allocator, rand, dv, 0.02);
                errdefer allocator.free(vob);
                var vfc1 = try randHint8(allocator, rand, dff_v, dv, 0.06);
                errdefer vfc1.deinit(allocator);
                const vfc1b = try allocRandF32(allocator, rand, dff_v, 0.02);
                errdefer allocator.free(vfc1b);
                var vfc2 = try randHint8(allocator, rand, dv, dff_v, 0.06);
                errdefer vfc2.deinit(allocator);
                const vfc2b = try allocRandF32(allocator, rand, dv, 0.02);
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

            var afc1 = try randHint8(allocator, rand, vc.projector_hidden_size, vc.out_hidden_size, 0.06);
            errdefer afc1.deinit(allocator);
            var afc2 = try randHint8(allocator, rand, vc.projector_hidden_size, vc.projector_hidden_size, 0.06);
            errdefer afc2.deinit(allocator);
            var vproj = try randHint8(allocator, rand, d, vc.projector_hidden_size, 0.06);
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
            .embed_tokens = embed_tokens,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .vision = vision_opt,
        };
    }
};

fn allocRandF32(allocator: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) ![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    }
    return out;
}

fn allocRandF16(allocator: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) ![]f16 {
    const out = try allocator.alloc(f16, n);
    for (out) |*v| {
        v.* = @floatCast((rand.float(f32) * 2.0 - 1.0) * scale);
    }
    return out;
}

fn allocRandNormF32(allocator: std.mem.Allocator, rand: std.Random, n: usize) ![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        v.* = 0.8 + rand.float(f32) * 0.4;
    }
    return out;
}

fn randHint8(allocator: std.mem.Allocator, rand: std.Random, rows: usize, cols: usize, scale: f32) !Hint8HostMatrix {
    const tmp = try allocRandF32(allocator, rand, rows * cols, scale);
    defer allocator.free(tmp);
    return Hint8HostMatrix.packRows(allocator, tmp, rows, cols, HINT8_SEED, .seeded_fixture);
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0.0 and std.math.isFinite(f)) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return jsonNumberAsF32(v);
}

fn jsonNumberAsF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}
