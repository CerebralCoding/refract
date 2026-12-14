const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const training = @import("../training/mod.zig");

const HostTensor = core.HostTensor;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const SafetensorsFile = model.SafetensorsFile;
const ShardedSafetensors = model.ShardedSafetensors;

pub const MAX_TEACHER_LAYERS: usize = 128;

pub const TeacherError = error{
    InvalidConfigJson,
    UnsupportedArchitecture,
    UnsupportedActivation,
    UnsupportedBiasConfig,
    UnsupportedRopeConfig,
    InvalidDimension,
    InvalidHeadConfig,
    InvalidLayerCount,
    ShapeMismatch,
    InsufficientTokens,
    TokenIdOutOfRange,
    KvCacheOverflow,
};

pub const Error = TeacherError ||
    model.SafetensorsError ||
    photon.Error ||
    core.CoreError ||
    std.mem.Allocator.Error;

/// Exact configuration for a dense LLaMA-style causal LM teacher (e.g. `HuggingFaceTB/SmolLM2-135M`).
pub const TeacherConfig = struct {
    vocab_size: usize,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_layers: usize,
    rope_theta: f32 = 100000.0,
    rope_scaling: photon.RopeScaling = .{},
    norm_eps: f32 = 1e-5,
    max_position_embeddings: usize = 8192,
    tie_word_embeddings: bool = true,
    has_qkv_bias: bool = false,
    has_qk_norm: bool = false,
    bos_token_id: u32 = 0,
    eos_token_id: u32 = 0,
    /// Optional periodic NoPE interval (e.g. `4` for SmolLM3 where every 4th layer skips RoPE; `0` = all RoPE).
    no_rope_layer_interval: usize = 0,
    /// Per-layer RoPE mask (`true` = apply RoPE, `false` = NoPE / skip RoPE), matching HuggingFace `SmolLM3Config.no_rope_layers`.
    use_rope_layer: [MAX_TEACHER_LAYERS]bool = @splat(true),
    /// True for Qwen3.5 / Qwen3.8 hybrid GDN + gated full-attention architectures.
    is_qwen38_hybrid: bool = false,
    /// True when checkpoint RMSNorm weights (`input_layernorm`, `post_attention_layernorm`,
    /// `q_norm`, `k_norm`, `model.norm`) are zero-centered and require `(1.0 + w)` folding.
    fold_plus_one_norms: bool = false,
    /// True when full-attention `q_proj` outputs interleaved `[Q_h, Gate_h]` (`2 * n_heads * head_dim`).
    attn_output_gate: bool = false,
    /// Fraction of `head_dim` rotated by RoPE (`(0, 1]`; `0.25` for Qwen3.8).
    partial_rotary_factor: f32 = 1.0,
    /// Per-layer GDN mask (`true` = `linear_attention` GDN, `false` = `full_attention`).
    layer_is_gdn: [MAX_TEACHER_LAYERS]bool = @splat(false),
    /// GDN key head count `H_k` (`0` for dense models).
    linear_num_key_heads: usize = 0,
    /// GDN value head count `H_v` (`0` for dense models).
    linear_num_value_heads: usize = 0,
    /// GDN key head dimension `d_k` (default `128`).
    linear_key_head_dim: usize = 128,
    /// GDN value head dimension `d_v` (default `128`).
    linear_value_head_dim: usize = 128,
    /// GDN causal depthwise conv1d kernel width (default `4`).
    linear_conv_kernel_dim: usize = 4,
    /// Periodic full-attention interval (e.g. `4` for 3:1 GDN:Full macro-blocks; `0` = none).
    full_attention_interval: usize = 0,

    /// Returns whether teacher layer `layer_idx` applies RoPE (`true`) or NoPE (`false`).
    pub fn layerUsesRope(self: *const TeacherConfig, layer_idx: usize) bool {
        if (layer_idx < MAX_TEACHER_LAYERS) {
            return self.use_rope_layer[layer_idx];
        }
        if (self.no_rope_layer_interval > 0) {
            return ((layer_idx + 1) % self.no_rope_layer_interval) != 0;
        }
        return true;
    }

    /// Returns true if any layer in `0..self.n_layers` disables RoPE (NoPE).
    pub fn hasNoRopeLayers(self: *const TeacherConfig) bool {
        for (0..self.n_layers) |li| {
            if (!self.layerUsesRope(li)) return true;
        }
        return false;
    }

    /// Returns whether teacher layer `li` is a Gated DeltaNet (`linear_attention`) layer.
    pub fn layerIsGdn(self: *const TeacherConfig, li: usize) bool {
        if (li < MAX_TEACHER_LAYERS) {
            return self.layer_is_gdn[li];
        }
        if (self.full_attention_interval > 0) {
            return ((li + 1) % self.full_attention_interval) != 0;
        }
        return false;
    }

    /// Returns true if any layer in `0..self.n_layers` is a Gated DeltaNet layer.
    pub fn hasGdnLayers(self: *const TeacherConfig) bool {
        for (0..self.n_layers) |li| {
            if (self.layerIsGdn(li)) return true;
        }
        return false;
    }

    /// Leading per-head dimensions rotated by RoPE (`<= head_dim`, even).
    pub fn rotaryDim(self: *const TeacherConfig) usize {
        const raw: f64 = @as(f64, @floatFromInt(self.head_dim)) * @as(f64, self.partial_rotary_factor);
        if (!std.math.isFinite(raw) or raw <= 0.0) return 0;
        const rounded: usize = @intFromFloat(@round(raw));
        return (rounded / 2) * 2;
    }

    /// Full-attention `q_proj` output width (`2 * n_heads * head_dim` when `attn_output_gate`).
    pub fn qProjOutDim(self: *const TeacherConfig) usize {
        const q_dim = self.n_heads * self.head_dim;
        return if (self.attn_output_gate) q_dim * 2 else q_dim;
    }

    /// Total GDN key projection width `H_k * d_k`.
    pub fn gdnKeyDim(self: *const TeacherConfig) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    /// Total GDN value projection width `H_v * d_v`.
    pub fn gdnValueDim(self: *const TeacherConfig) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    /// Total GDN combined QKV conv1d width `2 * H_k * d_k + H_v * d_v`.
    pub fn gdnConvDim(self: *const TeacherConfig) usize {
        return 2 * self.gdnKeyDim() + self.gdnValueDim();
    }

    /// Canonical `HuggingFaceTB/SmolLM2-135M` configuration (`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`).
    pub fn smolLm2_135M() TeacherConfig {
        return .{
            .vocab_size = 49152,
            .d_model = 576,
            .d_ff = 1536,
            .n_heads = 9,
            .n_kv_heads = 3,
            .head_dim = 64,
            .n_layers = 30,
            .rope_theta = 100000.0,
            .norm_eps = 1e-5,
            .max_position_embeddings = 8192,
            .tie_word_embeddings = true,
            .bos_token_id = 0,
            .eos_token_id = 0,
        };
    }

    /// Canonical `HuggingFaceTB/SmolLM2-360M` configuration (`f8027fd0eaeea54caa13c31d31b9fdc459c38b49`).
    pub fn smolLm2_360M() TeacherConfig {
        return .{
            .vocab_size = 49152,
            .d_model = 960,
            .d_ff = 2560,
            .n_heads = 15,
            .n_kv_heads = 5,
            .head_dim = 64,
            .n_layers = 32,
            .rope_theta = 100000.0,
            .norm_eps = 1e-5,
            .max_position_embeddings = 8192,
            .tie_word_embeddings = true,
            .bos_token_id = 0,
            .eos_token_id = 0,
        };
    }

    /// Canonical `HuggingFaceTB/SmolLM2-1.7B` configuration (`effd688a12921b4cc83e3312b6feb579f70f9c71`).
    pub fn smolLm2_1_7B() TeacherConfig {
        return .{
            .vocab_size = 49152,
            .d_model = 2048,
            .d_ff = 8192,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 64,
            .n_layers = 24,
            .rope_theta = 130000.0,
            .norm_eps = 1e-5,
            .max_position_embeddings = 8192,
            .tie_word_embeddings = true,
            .bos_token_id = 0,
            .eos_token_id = 0,
        };
    }

    /// Canonical `HuggingFaceTB/SmolLM3-3B` configuration (`a07cc9a04f16550a088caea529712d1d335b0ac1`).
    /// 36 layers with 3:1 RoPE/NoPE (`no_rope_layer_interval = 4`, NoPE at layers 3, 7, ..., 35),
    /// `16:4` GQA, `head_dim = 128`, `V = 128,256`, `rope_theta = 5,000,000`, `rms_norm_eps = 1e-6`.
    pub fn smolLm3_3B() TeacherConfig {
        var mask: [MAX_TEACHER_LAYERS]bool = @splat(true);
        for (0..36) |li| {
            mask[li] = ((li + 1) % 4) != 0;
        }
        return .{
            .vocab_size = 128256,
            .d_model = 2048,
            .d_ff = 11008,
            .n_heads = 16,
            .n_kv_heads = 4,
            .head_dim = 128,
            .n_layers = 36,
            .rope_theta = 5000000.0,
            .norm_eps = 1e-6,
            .max_position_embeddings = 65536,
            .tie_word_embeddings = true,
            .bos_token_id = 128000,
            .eos_token_id = 128012,
            .no_rope_layer_interval = 4,
            .use_rope_layer = mask,
        };
    }

    pub fn matchesGeometry(self: *const TeacherConfig, other: TeacherConfig) bool {
        return self.vocab_size == other.vocab_size and
            self.d_model == other.d_model and
            self.d_ff == other.d_ff and
            self.n_heads == other.n_heads and
            self.n_kv_heads == other.n_kv_heads and
            self.head_dim == other.head_dim and
            self.n_layers == other.n_layers;
    }

    pub fn isSmolLm2_135M(self: *const TeacherConfig) bool {
        return self.matchesGeometry(smolLm2_135M());
    }

    pub fn isSmolLm2_360M(self: *const TeacherConfig) bool {
        return self.matchesGeometry(smolLm2_360M());
    }

    pub fn isSmolLm2_1_7B(self: *const TeacherConfig) bool {
        return self.matchesGeometry(smolLm2_1_7B());
    }

    /// Canonical `Qwen/Qwen3.8-27B` hybrid GDN + gated full-attention LM configuration
    /// (`64L = 48 GDN + 16 full`, `D=5120`, `d_ff=17408`, `24:4` GQA `head_dim=256`, `partial_rotary=0.25`,
    /// `GDN 16/48 heads d=128 k=4`, `V=248320`, untied embeddings).
    pub fn qwen38_27B() TeacherConfig {
        var gdn_mask: [MAX_TEACHER_LAYERS]bool = @splat(false);
        for (0..64) |li| {
            gdn_mask[li] = ((li + 1) % 4) != 0;
        }
        return .{
            .vocab_size = 248320,
            .d_model = 5120,
            .d_ff = 17408,
            .n_heads = 24,
            .n_kv_heads = 4,
            .head_dim = 256,
            .n_layers = 64,
            .rope_theta = 10_000_000.0,
            .norm_eps = 1e-6,
            .max_position_embeddings = 262144,
            .tie_word_embeddings = false,
            .has_qkv_bias = false,
            .has_qk_norm = true,
            .is_qwen38_hybrid = true,
            .fold_plus_one_norms = true,
            .attn_output_gate = true,
            .partial_rotary_factor = 0.25,
            .layer_is_gdn = gdn_mask,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 48,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
        };
    }

    pub fn isSmolLm3_3B(self: *const TeacherConfig) bool {
        return self.matchesGeometry(smolLm3_3B());
    }

    pub fn isQwen38_27B(self: *const TeacherConfig) bool {
        return self.is_qwen38_hybrid and
            self.matchesGeometry(qwen38_27B()) and
            self.linear_num_key_heads == 16 and
            self.linear_num_value_heads == 48 and
            self.linear_key_head_dim == 128 and
            self.linear_value_head_dim == 128;
    }

    pub fn validate(self: *const TeacherConfig) TeacherError!void {
        if (self.vocab_size == 0 or self.d_model == 0 or self.d_ff == 0) {
            return error.InvalidDimension;
        }
        if (self.n_layers == 0) return error.InvalidLayerCount;
        if (self.n_heads == 0 or self.n_kv_heads == 0 or self.head_dim < 2) {
            return error.InvalidHeadConfig;
        }
        if (self.head_dim % 2 != 0 or self.n_heads % self.n_kv_heads != 0) {
            return error.InvalidHeadConfig;
        }
        _ = std.math.mul(usize, self.n_heads, self.head_dim) catch return error.InvalidHeadConfig;
        if (self.attn_output_gate) {
            _ = std.math.mul(usize, self.n_heads * self.head_dim, 2) catch return error.InvalidHeadConfig;
        }
        _ = std.math.mul(usize, self.n_kv_heads, self.head_dim) catch return error.InvalidHeadConfig;
        if (!std.math.isFinite(self.partial_rotary_factor) or self.partial_rotary_factor <= 0.0 or self.partial_rotary_factor > 1.0) {
            return error.UnsupportedRopeConfig;
        }
        const rdim = self.rotaryDim();
        if (rdim < 2 or rdim > self.head_dim or (rdim % 2) != 0) {
            return error.UnsupportedRopeConfig;
        }
        if (self.hasGdnLayers()) {
            if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0 or
                (self.linear_num_value_heads % self.linear_num_key_heads) != 0)
            {
                return error.InvalidHeadConfig;
            }
            if (self.linear_key_head_dim == 0 or self.linear_key_head_dim > 256 or
                self.linear_value_head_dim == 0 or self.linear_value_head_dim > 256 or
                self.linear_conv_kernel_dim == 0 or self.linear_conv_kernel_dim > 8)
            {
                return error.InvalidHeadConfig;
            }
            const k_dim = std.math.mul(usize, self.linear_num_key_heads, self.linear_key_head_dim) catch return error.InvalidHeadConfig;
            const v_dim = std.math.mul(usize, self.linear_num_value_heads, self.linear_value_head_dim) catch return error.InvalidHeadConfig;
            const two_k = std.math.mul(usize, 2, k_dim) catch return error.InvalidHeadConfig;
            _ = std.math.add(usize, two_k, v_dim) catch return error.InvalidHeadConfig;
        }
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) {
            return error.InvalidDimension;
        }
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0.0) {
            return error.InvalidDimension;
        }
        switch (self.rope_scaling.kind) {
            .none => {},
            .linear, .nyquist_stride => {
                if (!std.math.isFinite(self.rope_scaling.factor) or self.rope_scaling.factor <= 0.0) {
                    return error.UnsupportedRopeConfig;
                }
            },
            .llama3 => {
                if (!std.math.isFinite(self.rope_scaling.factor) or self.rope_scaling.factor <= 0.0 or
                    !std.math.isFinite(self.rope_scaling.low_freq_factor) or self.rope_scaling.low_freq_factor <= 0.0 or
                    !std.math.isFinite(self.rope_scaling.high_freq_factor) or self.rope_scaling.high_freq_factor <= self.rope_scaling.low_freq_factor or
                    self.rope_scaling.original_max_position_embeddings == 0)
                {
                    return error.UnsupportedRopeConfig;
                }
            },
            .yarn => {
                if (!std.math.isFinite(self.rope_scaling.factor) or self.rope_scaling.factor <= 0.0 or
                    !std.math.isFinite(self.rope_scaling.beta_fast) or !std.math.isFinite(self.rope_scaling.beta_slow) or
                    self.rope_scaling.beta_fast <= self.rope_scaling.beta_slow or
                    self.rope_scaling.original_max_position_embeddings == 0 or
                    !std.math.isFinite(self.rope_scaling.attention_factor) or self.rope_scaling.attention_factor <= 0.0)
                {
                    return error.UnsupportedRopeConfig;
                }
            },
        }
    }

    /// Detects optional QKV biases (`self_attn.q_proj.bias`) and per-head QK-RMSNorm (`self_attn.q_norm.weight`)
    /// directly from a safetensors store, supporting both `model.layers.*` and `model.language_model.layers.*`
    /// prefixes and probing the first full-attention layer for hybrid GDN checkpoints.
    pub fn resolveOptionalAttentionFromStore(self: *TeacherConfig, store: anytype) void {
        if (self.n_layers == 0) return;
        const prefix: []const u8 = if (store.findTensor("model.language_model.embed_tokens.weight") != null or
            store.findTensor("model.language_model.layers.0.input_layernorm.weight") != null)
            "model.language_model."
        else
            "model.";

        var first_full: usize = 0;
        for (0..self.n_layers) |li| {
            if (!self.layerIsGdn(li)) {
                first_full = li;
                break;
            }
        }
        var name_buf: [160]u8 = undefined;
        const bias_name = std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.bias", .{ prefix, first_full }) catch return;
        self.has_qkv_bias = store.findTensor(bias_name) != null;

        const norm_name = std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, first_full }) catch return;
        self.has_qk_norm = store.findTensor(norm_name) != null;
    }

    /// Exact parameter count matching HF `safetensors.total` (`134,515,008` for SmolLM2-135M;
    /// `26,895,998,464` LM params for Qwen3.8-27B).
    pub fn totalParams(self: *const TeacherConfig) u64 {
        const d: u64 = @intCast(self.d_model);
        const ff: u64 = @intCast(self.d_ff);
        const q_dim: u64 = @intCast(self.n_heads * self.head_dim);
        const q_proj_out: u64 = @intCast(self.qProjOutDim());
        const kv_dim: u64 = @intCast(self.n_kv_heads * self.head_dim);
        const hd: u64 = @intCast(self.head_dim);
        const v: u64 = @intCast(self.vocab_size);
        const bias_params: u64 = if (self.has_qkv_bias) q_proj_out + 2 * kv_dim else 0;
        const qk_norm_params: u64 = if (self.has_qk_norm) 2 * hd else 0;
        const per_full: u64 = d * q_proj_out + d * q_dim + 2 * d * kv_dim + bias_params + qk_norm_params + 3 * d * ff + 2 * d;

        var n_gdn: u64 = 0;
        for (0..self.n_layers) |li| {
            if (self.layerIsGdn(li)) n_gdn += 1;
        }
        const n_full: u64 = @as(u64, @intCast(self.n_layers)) - n_gdn;

        const per_gdn: u64 = if (n_gdn > 0) blk: {
            const conv_dim: u64 = @intCast(self.gdnConvDim());
            const val_dim: u64 = @intCast(self.gdnValueDim());
            const hv: u64 = @intCast(self.linear_num_value_heads);
            const dv: u64 = @intCast(self.linear_value_head_dim);
            const ck: u64 = @intCast(self.linear_conv_kernel_dim);
            break :blk (2 * d) +
                (conv_dim * d) + (val_dim * d) + (2 * hv * d) + (d * val_dim) +
                (conv_dim * ck) + (2 * hv) + dv + (3 * d * ff);
        } else 0;

        const emb_params: u64 = if (self.tie_word_embeddings) v * d else 2 * v * d;
        return n_full * per_full + n_gdn * per_gdn + d + emb_params;
    }

    /// Parses a Hugging Face `config.json` for `LlamaForCausalLM`, `SmolLM3ForCausalLM`,
    /// `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, `MistralForCausalLM`, and
    /// `Qwen3_5ForConditionalGeneration` / `qwen3_5` / `qwen3_5_text` (unwrapping nested `text_config`).
    pub fn parseConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) (TeacherError || std.mem.Allocator.Error)!TeacherConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidConfigJson,
        };
        defer parsed.deinit();

        const top_root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidConfigJson,
        };

        // Unwrap nested `text_config` when present (e.g. Qwen3.5 / Qwen3.8 multimodal checkpoints).
        const root = if (top_root.get("text_config")) |tc| switch (tc) {
            .object => |o| o,
            .null => top_root,
            else => return error.InvalidConfigJson,
        } else top_root;

        var model_type: []const u8 = "llama";
        if (root.get("model_type") orelse top_root.get("model_type")) |mt| {
            switch (mt) {
                .string => |s| {
                    if (!std.mem.eql(u8, s, "llama") and
                        !std.mem.eql(u8, s, "smollm3") and
                        !std.mem.eql(u8, s, "qwen2") and
                        !std.mem.eql(u8, s, "qwen3") and
                        !std.mem.eql(u8, s, "qwen3_5") and
                        !std.mem.eql(u8, s, "qwen3_5_text") and
                        !std.mem.eql(u8, s, "mistral"))
                    {
                        return error.UnsupportedArchitecture;
                    }
                    model_type = s;
                },
                else => return error.InvalidConfigJson,
            }
        }
        const is_qwen38 = std.mem.eql(u8, model_type, "qwen3_5") or std.mem.eql(u8, model_type, "qwen3_5_text");

        if (root.get("hidden_act")) |ha| {
            switch (ha) {
                .string => |s| if (!std.mem.eql(u8, s, "silu")) return error.UnsupportedActivation,
                else => return error.InvalidConfigJson,
            }
        }
        var has_qkv_bias: bool = std.mem.eql(u8, model_type, "qwen2");
        if (root.get("attention_bias")) |ab| {
            switch (ab) {
                .bool => |b| has_qkv_bias = b,
                .null => {},
                else => return error.InvalidConfigJson,
            }
        }
        const has_qk_norm: bool = std.mem.eql(u8, model_type, "qwen3") or is_qwen38;
        var attn_output_gate: bool = is_qwen38;
        if (root.get("attn_output_gate")) |aog| {
            switch (aog) {
                .bool => |b| attn_output_gate = b,
                .null => {},
                else => return error.InvalidConfigJson,
            }
        }
        if (root.get("mlp_bias")) |mb| {
            switch (mb) {
                .bool => |b| if (b) return error.UnsupportedBiasConfig,
                .null => {},
                else => return error.InvalidConfigJson,
            }
        }
        if (root.get("rope_interleaved")) |ri| {
            switch (ri) {
                .bool => |b| if (b) return error.UnsupportedRopeConfig,
                .null => {},
                else => return error.InvalidConfigJson,
            }
        }

        const vocab_size = jsonUsize(root.get("vocab_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
        const d_model = jsonUsize(root.get("hidden_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
        const d_ff = jsonUsize(root.get("intermediate_size") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
        const n_heads = jsonUsize(root.get("num_attention_heads") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;
        const n_kv_heads = if (root.get("num_key_value_heads")) |kv|
            jsonUsize(kv) orelse return error.InvalidConfigJson
        else
            n_heads;
        const n_layers = jsonUsize(root.get("num_hidden_layers") orelse return error.InvalidConfigJson) orelse return error.InvalidConfigJson;

        if (n_heads == 0) return error.InvalidHeadConfig;
        const head_dim = if (root.get("head_dim")) |hd| switch (hd) {
            .null => blk: {
                if (d_model % n_heads != 0) return error.InvalidHeadConfig;
                break :blk d_model / n_heads;
            },
            else => jsonUsize(hd) orelse return error.InvalidConfigJson,
        } else blk: {
            if (d_model % n_heads != 0) return error.InvalidHeadConfig;
            break :blk d_model / n_heads;
        };

        var rope_theta: f32 = if (is_qwen38) 10_000_000.0 else 10000.0;
        if (root.get("rope_theta")) |rt| {
            if (rt != .null) rope_theta = jsonF32(rt) orelse return error.InvalidConfigJson;
        }
        var partial_rotary_factor: f32 = if (is_qwen38) 0.25 else 1.0;
        if (root.get("partial_rotary_factor")) |prf| {
            if (prf != .null) partial_rotary_factor = jsonF32(prf) orelse return error.InvalidConfigJson;
        }
        if (root.get("rope_parameters")) |rp| switch (rp) {
            .object => |rp_obj| {
                if (rp_obj.get("rope_theta")) |rt| {
                    if (rt != .null) rope_theta = jsonF32(rt) orelse return error.InvalidConfigJson;
                }
                if (rp_obj.get("partial_rotary_factor")) |prf| {
                    if (prf != .null) partial_rotary_factor = jsonF32(prf) orelse return error.InvalidConfigJson;
                }
            },
            .null => {},
            else => return error.InvalidConfigJson,
        };
        if (root.get("rope_scaling")) |rs| switch (rs) {
            .object => |rs_obj| {
                if (rs_obj.get("rope_theta")) |rt| {
                    if (rt != .null) rope_theta = jsonF32(rt) orelse return error.InvalidConfigJson;
                }
                if (rs_obj.get("partial_rotary_factor")) |prf| {
                    if (prf != .null) partial_rotary_factor = jsonF32(prf) orelse return error.InvalidConfigJson;
                }
            },
            .null => {},
            else => return error.InvalidConfigJson,
        };

        const max_pos: usize = if (root.get("max_position_embeddings")) |mp|
            jsonUsize(mp) orelse return error.InvalidConfigJson
        else if (is_qwen38)
            262144
        else
            8192;

        const rope_scaling: photon.RopeScaling = blk: {
            const rs_val = root.get("rope_scaling") orelse root.get("rope_parameters");
            if (rs_val) |rv| {
                switch (rv) {
                    .null => break :blk .{},
                    .object => |rs_obj| break :blk try parseRopeScalingObj(rs_obj, max_pos),
                    else => return error.InvalidConfigJson,
                }
            }
            break :blk .{};
        };

        const norm_eps: f32 = if (root.get("rms_norm_eps")) |ne|
            jsonF32(ne) orelse return error.InvalidConfigJson
        else if (is_qwen38)
            1e-6
        else
            1e-5;

        const tie_emb: bool = if (root.get("tie_word_embeddings") orelse top_root.get("tie_word_embeddings")) |te| switch (te) {
            .bool => |b| b,
            else => return error.InvalidConfigJson,
        } else !is_qwen38;

        const bos_id: u32 = if (root.get("bos_token_id") orelse top_root.get("bos_token_id")) |v|
            @intCast(jsonUsize(v) orelse 0)
        else
            0;
        const eos_id: u32 = if (root.get("eos_token_id") orelse top_root.get("eos_token_id")) |v| switch (v) {
            .array => |arr| if (arr.items.len > 0) @intCast(jsonUsize(arr.items[0]) orelse 0) else 0,
            else => @intCast(jsonUsize(v) orelse 0),
        } else 0;

        const no_rope_interval: usize = if (root.get("no_rope_layer_interval")) |nri| switch (nri) {
            .null => 0,
            else => jsonUsize(nri) orelse return error.InvalidConfigJson,
        } else 0;

        var use_rope_layer: [MAX_TEACHER_LAYERS]bool = @splat(true);
        if (root.get("no_rope_layers")) |nrl| {
            switch (nrl) {
                .null => {
                    if (no_rope_interval > 0) {
                        for (0..@min(n_layers, MAX_TEACHER_LAYERS)) |li| {
                            use_rope_layer[li] = ((li + 1) % no_rope_interval) != 0;
                        }
                    }
                },
                .array => |arr| {
                    if (arr.items.len != n_layers or n_layers > MAX_TEACHER_LAYERS) {
                        return error.InvalidConfigJson;
                    }
                    for (arr.items, 0..) |item, li| {
                        const flag = jsonUsize(item) orelse return error.InvalidConfigJson;
                        if (flag > 1) return error.InvalidConfigJson;
                        use_rope_layer[li] = (flag != 0);
                    }
                },
                else => return error.InvalidConfigJson,
            }
        } else if (no_rope_interval > 0) {
            for (0..@min(n_layers, MAX_TEACHER_LAYERS)) |li| {
                use_rope_layer[li] = ((li + 1) % no_rope_interval) != 0;
            }
        }

        // Qwen3.5 / Qwen3.8 Gated DeltaNet fields & `layer_types`
        const full_attn_interval: usize = if (root.get("full_attention_interval")) |fai| switch (fai) {
            .null => if (is_qwen38) @as(usize, 4) else 0,
            else => jsonUsize(fai) orelse return error.InvalidConfigJson,
        } else if (is_qwen38) 4 else 0;

        const lin_k_heads: usize = if (root.get("linear_num_key_heads")) |v| switch (v) {
            .null => 0,
            else => jsonUsize(v) orelse return error.InvalidConfigJson,
        } else 0;
        const lin_v_heads: usize = if (root.get("linear_num_value_heads")) |v| switch (v) {
            .null => 0,
            else => jsonUsize(v) orelse return error.InvalidConfigJson,
        } else 0;
        const lin_k_dim: usize = if (root.get("linear_key_head_dim")) |v| switch (v) {
            .null => 128,
            else => jsonUsize(v) orelse return error.InvalidConfigJson,
        } else 128;
        const lin_v_dim: usize = if (root.get("linear_value_head_dim")) |v| switch (v) {
            .null => 128,
            else => jsonUsize(v) orelse return error.InvalidConfigJson,
        } else 128;
        const lin_conv_k: usize = if (root.get("linear_conv_kernel_dim")) |v| switch (v) {
            .null => 4,
            else => jsonUsize(v) orelse return error.InvalidConfigJson,
        } else 4;

        var layer_is_gdn: [MAX_TEACHER_LAYERS]bool = @splat(false);
        if (root.get("layer_types")) |lt_val| {
            switch (lt_val) {
                .null => {
                    if (is_qwen38 and full_attn_interval > 0) {
                        for (0..@min(n_layers, MAX_TEACHER_LAYERS)) |li| {
                            layer_is_gdn[li] = ((li + 1) % full_attn_interval) != 0;
                        }
                    }
                },
                .array => |arr| {
                    if (arr.items.len != n_layers or n_layers > MAX_TEACHER_LAYERS) {
                        return error.InvalidConfigJson;
                    }
                    for (arr.items, 0..) |item, li| {
                        const s = switch (item) {
                            .string => |str| str,
                            else => return error.InvalidConfigJson,
                        };
                        if (std.mem.eql(u8, s, "linear_attention")) {
                            layer_is_gdn[li] = true;
                        } else if (std.mem.eql(u8, s, "full_attention")) {
                            layer_is_gdn[li] = false;
                        } else {
                            return error.InvalidConfigJson;
                        }
                    }
                },
                else => return error.InvalidConfigJson,
            }
        } else if (is_qwen38 and full_attn_interval > 0) {
            for (0..@min(n_layers, MAX_TEACHER_LAYERS)) |li| {
                layer_is_gdn[li] = ((li + 1) % full_attn_interval) != 0;
            }
        }

        const cfg = TeacherConfig{
            .vocab_size = vocab_size,
            .d_model = d_model,
            .d_ff = d_ff,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .n_layers = n_layers,
            .rope_theta = rope_theta,
            .rope_scaling = rope_scaling,
            .norm_eps = norm_eps,
            .max_position_embeddings = max_pos,
            .tie_word_embeddings = tie_emb,
            .has_qkv_bias = has_qkv_bias,
            .has_qk_norm = has_qk_norm,
            .bos_token_id = bos_id,
            .eos_token_id = eos_id,
            .no_rope_layer_interval = no_rope_interval,
            .use_rope_layer = use_rope_layer,
            .is_qwen38_hybrid = is_qwen38,
            .fold_plus_one_norms = is_qwen38,
            .attn_output_gate = attn_output_gate,
            .partial_rotary_factor = partial_rotary_factor,
            .layer_is_gdn = layer_is_gdn,
            .linear_num_key_heads = lin_k_heads,
            .linear_num_value_heads = lin_v_heads,
            .linear_key_head_dim = lin_k_dim,
            .linear_value_head_dim = lin_v_dim,
            .linear_conv_kernel_dim = lin_conv_k,
            .full_attention_interval = full_attn_interval,
        };
        try cfg.validate();
        return cfg;
    }
};

fn parseRopeScalingObj(rs_obj: std.json.ObjectMap, default_max_pos: usize) TeacherError!photon.RopeScaling {
    const rt_val = rs_obj.get("rope_type") orelse rs_obj.get("type") orelse return .{};
    const rt_str = switch (rt_val) {
        .string => |s| s,
        .null => return .{},
        else => return error.InvalidConfigJson,
    };

    if (std.mem.eql(u8, rt_str, "default") or std.mem.eql(u8, rt_str, "mrope")) {
        return .{};
    } else if (std.mem.eql(u8, rt_str, "linear")) {
        const factor = if (rs_obj.get("factor")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            return error.InvalidConfigJson;
        return .{
            .kind = .linear,
            .factor = factor,
        };
    } else if (std.mem.eql(u8, rt_str, "llama3")) {
        const factor = if (rs_obj.get("factor")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            return error.InvalidConfigJson;
        const low_f = if (rs_obj.get("low_freq_factor")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            1.0;
        const high_f = if (rs_obj.get("high_freq_factor")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            4.0;
        const orig_max = if (rs_obj.get("original_max_position_embeddings")) |v|
            jsonUsize(v) orelse return error.InvalidConfigJson
        else
            8192;
        return .{
            .kind = .llama3,
            .factor = factor,
            .low_freq_factor = low_f,
            .high_freq_factor = high_f,
            .original_max_position_embeddings = orig_max,
        };
    } else if (std.mem.eql(u8, rt_str, "yarn")) {
        const factor = if (rs_obj.get("factor")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            return error.InvalidConfigJson;
        const orig_max = if (rs_obj.get("original_max_position_embeddings")) |v|
            jsonUsize(v) orelse return error.InvalidConfigJson
        else
            default_max_pos;
        const beta_fast = if (rs_obj.get("beta_fast")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            32.0;
        const beta_slow = if (rs_obj.get("beta_slow")) |v|
            jsonF32(v) orelse return error.InvalidConfigJson
        else
            1.0;
        const mscale_opt: ?f32 = if (rs_obj.get("mscale")) |v| switch (v) {
            .null => null,
            else => jsonF32(v) orelse return error.InvalidConfigJson,
        } else null;
        const mscale_all_opt: ?f32 = if (rs_obj.get("mscale_all_dim")) |v| switch (v) {
            .null => null,
            else => jsonF32(v) orelse return error.InvalidConfigJson,
        } else null;
        const attn_factor: f32 = if (rs_obj.get("attention_factor")) |v| switch (v) {
            .null => computeYarnAttnFactor(factor, mscale_opt, mscale_all_opt),
            else => jsonF32(v) orelse return error.InvalidConfigJson,
        } else computeYarnAttnFactor(factor, mscale_opt, mscale_all_opt);
        return .{
            .kind = .yarn,
            .factor = factor,
            .original_max_position_embeddings = orig_max,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .attention_factor = attn_factor,
        };
    }
    return error.UnsupportedRopeConfig;
}

fn computeYarnAttnFactor(factor: f32, mscale: ?f32, mscale_all_dim: ?f32) f32 {
    if (mscale != null and mscale_all_dim != null and mscale.? != 0.0 and mscale_all_dim.? != 0.0) {
        return photon.RopeScaling.computeYarnMscale(factor, mscale.?) /
            photon.RopeScaling.computeYarnMscale(factor, mscale_all_dim.?);
    }
    return photon.RopeScaling.computeYarnMscale(factor, mscale orelse 1.0);
}

fn jsonUsize(val: std.json.Value) ?usize {
    return switch (val) {
        .integer => |n| if (n < 0) null else std.math.cast(usize, n),
        else => null,
    };
}

fn jsonF32(val: std.json.Value) ?f32 {
    return switch (val) {
        .integer => |n| @floatFromInt(n),
        .float => |f| @floatCast(f),
        else => null,
    };
}

// ---------------------------------------------------------------------------
// High-Throughput SIMD + Multi-Threaded FP32 Linear Algebra (Shared by Conversion)
// ---------------------------------------------------------------------------

const VEC_LEN: usize = 8;
const VecF32 = @Vector(VEC_LEN, f32);
const VecF64 = @Vector(VEC_LEN, f64);

/// Returns a bounded thread count suitable for Apple Silicon (`1 .. min(cpu_count, max_threads)`).
pub fn defaultThreadCount(max_threads: usize) usize {
    const cpu_count = std.Thread.getCpuCount() catch 4;
    return @max(1, @min(cpu_count, @max(1, max_threads)));
}

/// Fast SIMD FP32 GEMM (`out = x @ weight^T + bias`) on a contiguous slice of output columns `[o_start .. o_end)`.
/// Processes 4 output rows at a time to reuse input vectors in NEON registers and saturate FMA pipelines.
pub fn linearForwardRange(
    x: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    o_start: usize,
    o_end: usize,
    out: []f32,
) void {
    const vec_end = in_dim - (in_dim % VEC_LEN);

    for (0..rows) |r| {
        const x_row = x[r * in_dim ..][0..in_dim];
        const out_row = out[r * out_dim ..][0..out_dim];

        var o: usize = o_start;
        while (o + 4 <= o_end) : (o += 4) {
            const w0 = weight[(o + 0) * in_dim ..][0..in_dim];
            const w1 = weight[(o + 1) * in_dim ..][0..in_dim];
            const w2 = weight[(o + 2) * in_dim ..][0..in_dim];
            const w3 = weight[(o + 3) * in_dim ..][0..in_dim];

            var a0: VecF64 = @splat(0.0);
            var a1: VecF64 = @splat(0.0);
            var a2: VecF64 = @splat(0.0);
            var a3: VecF64 = @splat(0.0);

            var k: usize = 0;
            while (k < vec_end) : (k += VEC_LEN) {
                const vx: VecF64 = @floatCast(@as(VecF32, x_row[k..][0..VEC_LEN].*));
                a0 = @mulAdd(VecF64, vx, @floatCast(@as(VecF32, w0[k..][0..VEC_LEN].*)), a0);
                a1 = @mulAdd(VecF64, vx, @floatCast(@as(VecF32, w1[k..][0..VEC_LEN].*)), a1);
                a2 = @mulAdd(VecF64, vx, @floatCast(@as(VecF32, w2[k..][0..VEC_LEN].*)), a2);
                a3 = @mulAdd(VecF64, vx, @floatCast(@as(VecF32, w3[k..][0..VEC_LEN].*)), a3);
            }

            var s0: f64 = (if (bias) |b| @as(f64, @floatCast(b[o + 0])) else 0.0) + @reduce(.Add, a0);
            var s1: f64 = (if (bias) |b| @as(f64, @floatCast(b[o + 1])) else 0.0) + @reduce(.Add, a1);
            var s2: f64 = (if (bias) |b| @as(f64, @floatCast(b[o + 2])) else 0.0) + @reduce(.Add, a2);
            var s3: f64 = (if (bias) |b| @as(f64, @floatCast(b[o + 3])) else 0.0) + @reduce(.Add, a3);

            while (k < in_dim) : (k += 1) {
                const xv: f64 = @floatCast(x_row[k]);
                s0 += xv * @as(f64, @floatCast(w0[k]));
                s1 += xv * @as(f64, @floatCast(w1[k]));
                s2 += xv * @as(f64, @floatCast(w2[k]));
                s3 += xv * @as(f64, @floatCast(w3[k]));
            }

            out_row[o + 0] = @floatCast(s0);
            out_row[o + 1] = @floatCast(s1);
            out_row[o + 2] = @floatCast(s2);
            out_row[o + 3] = @floatCast(s3);
        }

        while (o < o_end) : (o += 1) {
            const w_row = weight[o * in_dim ..][0..in_dim];
            var v_acc: VecF64 = @splat(0.0);
            var k: usize = 0;
            while (k < vec_end) : (k += VEC_LEN) {
                const vx: VecF64 = @floatCast(@as(VecF32, x_row[k..][0..VEC_LEN].*));
                const vw: VecF64 = @floatCast(@as(VecF32, w_row[k..][0..VEC_LEN].*));
                v_acc = @mulAdd(VecF64, vx, vw, v_acc);
            }
            var acc: f64 = (if (bias) |b| @as(f64, @floatCast(b[o])) else 0.0) + @reduce(.Add, v_acc);
            while (k < in_dim) : (k += 1) {
                acc += @as(f64, @floatCast(x_row[k])) * @as(f64, @floatCast(w_row[k]));
            }
            out_row[o] = @floatCast(acc);
        }
    }
}

/// Single-threaded 4-way SIMD FP32 linear forward: `out = x @ weight^T + bias`.
pub fn linearForwardSimd(
    x: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: []f32,
) void {
    std.debug.assert(x.len == rows * in_dim);
    std.debug.assert(weight.len == out_dim * in_dim);
    std.debug.assert(out.len == rows * out_dim);
    if (rows == 0 or out_dim == 0) return;
    linearForwardRange(x, weight, bias, rows, in_dim, out_dim, 0, out_dim, out);
}

/// Multi-threaded SIMD FP32 linear forward across `num_threads` (parallelizes over output columns
/// whenever total MACs exceed `2_000_000` so small ops have zero thread overhead).
pub fn linearForwardParallel(
    x: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: []f32,
    num_threads: usize,
) void {
    std.debug.assert(x.len == rows * in_dim);
    std.debug.assert(weight.len == out_dim * in_dim);
    std.debug.assert(out.len == rows * out_dim);
    if (rows == 0 or out_dim == 0) return;

    const total_macs = @as(u64, rows) * @as(u64, in_dim) * @as(u64, out_dim);
    const n_threads: usize = @min(num_threads, @min(16, (out_dim + 63) / 64));
    if (n_threads <= 1 or total_macs < 2_000_000) {
        linearForwardRange(x, weight, bias, rows, in_dim, out_dim, 0, out_dim, out);
        return;
    }

    const WorkerCtx = struct {
        x: []const f32,
        weight: []const f32,
        bias: ?[]const f32,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        out: []f32,
        o_start: usize,
        o_end: usize,

        fn run(ctx: @This()) void {
            linearForwardRange(
                ctx.x,
                ctx.weight,
                ctx.bias,
                ctx.rows,
                ctx.in_dim,
                ctx.out_dim,
                ctx.o_start,
                ctx.o_end,
                ctx.out,
            );
        }
    };

    var handles: [16]?std.Thread = @splat(null);
    const chunk = (out_dim + n_threads - 1) / n_threads;

    for (1..n_threads) |t| {
        const start = t * chunk;
        if (start >= out_dim) break;
        const end = @min(start + chunk, out_dim);
        handles[t] = std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{
            .x = x,
            .weight = weight,
            .bias = bias,
            .rows = rows,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .out = out,
            .o_start = start,
            .o_end = end,
        }}) catch null;
        if (handles[t] == null) {
            linearForwardRange(x, weight, bias, rows, in_dim, out_dim, start, end, out);
        }
    }

    linearForwardRange(x, weight, bias, rows, in_dim, out_dim, 0, @min(chunk, out_dim), out);

    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }
}

/// Fast SIMD accumulating backward for `out = x @ weight^T + bias` with optional `d_weight` / `d_bias`
/// (passing `d_weight = null` skips weight-gradient MACs completely for frozen layers!).
pub fn linearBackwardSimd(
    x: []const f32,
    weight: []const f32,
    d_out: []const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    dx: ?[]f32,
    d_weight: ?[]f32,
    d_bias: ?[]f32,
) void {
    std.debug.assert(x.len == rows * in_dim);
    std.debug.assert(weight.len == out_dim * in_dim);
    std.debug.assert(d_out.len == rows * out_dim);
    if (dx) |dx_s| std.debug.assert(dx_s.len == rows * in_dim);
    if (d_weight) |dw_s| std.debug.assert(dw_s.len == out_dim * in_dim);
    if (d_bias) |db_s| std.debug.assert(db_s.len == out_dim);

    const vec_end = in_dim - (in_dim % VEC_LEN);

    for (0..rows) |r| {
        const x_row = x[r * in_dim ..][0..in_dim];
        const dy_row = d_out[r * out_dim ..][0..out_dim];
        const dx_row = if (dx) |dx_s| dx_s[r * in_dim ..][0..in_dim] else null;

        if (d_weight) |dw_all| {
            for (0..out_dim) |o| {
                const g = dy_row[o];
                if (g == 0.0) continue;
                if (d_bias) |db_s| db_s[o] += g;

                const vg: VecF32 = @splat(g);
                const w_row = weight[o * in_dim ..][0..in_dim];
                const dw_row = dw_all[o * in_dim ..][0..in_dim];
                if (dx_row) |dx_r| {
                    var k: usize = 0;
                    while (k < vec_end) : (k += VEC_LEN) {
                        const vx: VecF32 = x_row[k..][0..VEC_LEN].*;
                        const vw: VecF32 = w_row[k..][0..VEC_LEN].*;
                        dx_r[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, vw, dx_r[k..][0..VEC_LEN].*);
                        dw_row[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, vx, dw_row[k..][0..VEC_LEN].*);
                    }
                    while (k < in_dim) : (k += 1) {
                        dx_r[k] += g * w_row[k];
                        dw_row[k] += g * x_row[k];
                    }
                } else {
                    var k: usize = 0;
                    while (k < vec_end) : (k += VEC_LEN) {
                        const vx: VecF32 = x_row[k..][0..VEC_LEN].*;
                        dw_row[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, vx, dw_row[k..][0..VEC_LEN].*);
                    }
                    while (k < in_dim) : (k += 1) {
                        dw_row[k] += g * x_row[k];
                    }
                }
            }
        } else {
            // Frozen weight path: skip `d_weight` completely! Only compute `dx` (and optional `d_bias`).
            if (d_bias) |db_s| {
                for (0..out_dim) |o| db_s[o] += dy_row[o];
            }
            if (dx_row) |dx_r| {
                var o: usize = 0;
                while (o + 4 <= out_dim) : (o += 4) {
                    const g0 = dy_row[o + 0];
                    const g1 = dy_row[o + 1];
                    const g2 = dy_row[o + 2];
                    const g3 = dy_row[o + 3];
                    if (g0 == 0.0 and g1 == 0.0 and g2 == 0.0 and g3 == 0.0) continue;

                    const vg0: VecF32 = @splat(g0);
                    const vg1: VecF32 = @splat(g1);
                    const vg2: VecF32 = @splat(g2);
                    const vg3: VecF32 = @splat(g3);
                    const w0 = weight[(o + 0) * in_dim ..][0..in_dim];
                    const w1 = weight[(o + 1) * in_dim ..][0..in_dim];
                    const w2 = weight[(o + 2) * in_dim ..][0..in_dim];
                    const w3 = weight[(o + 3) * in_dim ..][0..in_dim];

                    var k: usize = 0;
                    while (k < vec_end) : (k += VEC_LEN) {
                        var acc: VecF32 = dx_r[k..][0..VEC_LEN].*;
                        acc = @mulAdd(VecF32, vg0, w0[k..][0..VEC_LEN].*, acc);
                        acc = @mulAdd(VecF32, vg1, w1[k..][0..VEC_LEN].*, acc);
                        acc = @mulAdd(VecF32, vg2, w2[k..][0..VEC_LEN].*, acc);
                        acc = @mulAdd(VecF32, vg3, w3[k..][0..VEC_LEN].*, acc);
                        dx_r[k..][0..VEC_LEN].* = acc;
                    }
                    while (k < in_dim) : (k += 1) {
                        dx_r[k] += g0 * w0[k] + g1 * w1[k] + g2 * w2[k] + g3 * w3[k];
                    }
                }
                while (o < out_dim) : (o += 1) {
                    const g = dy_row[o];
                    if (g == 0.0) continue;
                    const vg: VecF32 = @splat(g);
                    const w_row = weight[o * in_dim ..][0..in_dim];
                    var k: usize = 0;
                    while (k < vec_end) : (k += VEC_LEN) {
                        dx_r[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, w_row[k..][0..VEC_LEN].*, dx_r[k..][0..VEC_LEN].*);
                    }
                    while (k < in_dim) : (k += 1) {
                        dx_r[k] += g * w_row[k];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dense Teacher Weights & Exact FP32 Loader
// ---------------------------------------------------------------------------

pub const TeacherWeights = struct {
    allocator: std.mem.Allocator,
    config: TeacherConfig,
    embed_tokens: HostTensor, // [V, D]
    lm_head: ?HostTensor, // null when tie_word_embeddings == true
    layers: []TransformerLayerWeights, // length n_layers
    final_norm: HostTensor, // [D]

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: TeacherConfig) Error!TeacherWeights {
        try cfg.validate();

        var embed_tokens = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d_model });
        errdefer embed_tokens.deinit();

        var lm_head: ?HostTensor = if (!cfg.tie_word_embeddings)
            try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d_model })
        else
            null;
        errdefer if (lm_head) |*h| h.deinit();

        const layers = try allocator.alloc(TransformerLayerWeights, cfg.n_layers);
        var initialized: usize = 0;
        errdefer {
            for (layers[0..initialized]) |*l| l.deinit();
            allocator.free(layers);
        }

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        for (layers) |*layer| {
            var attn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
            errdefer attn_norm.deinit();
            var w_q = try HostTensor.allocZeroed(allocator, .f32, &.{ q_dim, cfg.d_model });
            errdefer w_q.deinit();
            var w_k = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, cfg.d_model });
            errdefer w_k.deinit();
            var w_v = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, cfg.d_model });
            errdefer w_v.deinit();
            var w_o = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_model, q_dim });
            errdefer w_o.deinit();
            var q_bias: ?HostTensor = if (cfg.has_qkv_bias) try HostTensor.allocZeroed(allocator, .f32, &.{q_dim}) else null;
            errdefer if (q_bias) |*b| b.deinit();
            var k_bias: ?HostTensor = if (cfg.has_qkv_bias) try HostTensor.allocZeroed(allocator, .f32, &.{kv_dim}) else null;
            errdefer if (k_bias) |*b| b.deinit();
            var v_bias: ?HostTensor = if (cfg.has_qkv_bias) try HostTensor.allocZeroed(allocator, .f32, &.{kv_dim}) else null;
            errdefer if (v_bias) |*b| b.deinit();
            var q_norm: ?HostTensor = if (cfg.has_qk_norm) try HostTensor.allocZeroed(allocator, .f32, &.{cfg.head_dim}) else null;
            errdefer if (q_norm) |*n| n.deinit();
            var k_norm: ?HostTensor = if (cfg.has_qk_norm) try HostTensor.allocZeroed(allocator, .f32, &.{cfg.head_dim}) else null;
            errdefer if (k_norm) |*n| n.deinit();
            var ffn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
            errdefer ffn_norm.deinit();
            var w_gate = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_ff, cfg.d_model });
            errdefer w_gate.deinit();
            var w_up = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_ff, cfg.d_model });
            errdefer w_up.deinit();
            var w_down = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.d_model, cfg.d_ff });
            errdefer w_down.deinit();

            layer.* = .{
                .attn_norm = attn_norm,
                .w_q = w_q,
                .w_k = w_k,
                .w_v = w_v,
                .w_o = w_o,
                .q_bias = q_bias,
                .k_bias = k_bias,
                .v_bias = v_bias,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .ffn_norm = ffn_norm,
                .w_gate = w_gate,
                .w_up = w_up,
                .w_down = w_down,
            };
            initialized += 1;
        }

        var final_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
        errdefer final_norm.deinit();

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed_tokens,
            .lm_head = lm_head,
            .layers = layers,
            .final_norm = final_norm,
        };
    }

    pub fn deinit(self: *TeacherWeights) void {
        self.embed_tokens.deinit();
        if (self.lm_head) |*h| h.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.final_norm.deinit();
    }

    pub fn lmHeadTensor(self: *const TeacherWeights) *const HostTensor {
        return if (self.lm_head) |*h| h else &self.embed_tokens;
    }

    pub fn totalParams(self: *const TeacherWeights) u64 {
        var sum: u64 = @intCast(self.embed_tokens.desc.numel() catch unreachable);
        if (self.lm_head) |*h| {
            sum += @intCast(h.desc.numel() catch unreachable);
        }
        for (self.layers) |*l| {
            sum += l.totalParams();
        }
        sum += @intCast(self.final_norm.desc.numel() catch unreachable);
        return sum;
    }

    /// Loads exact FP32 weights (converting `BF16`/`F16`/`F32`) from a validated Hugging Face `SafetensorsFile`.
    pub fn loadFromSafetensors(
        allocator: std.mem.Allocator,
        sf: *const SafetensorsFile,
        cfg: TeacherConfig,
    ) Error!TeacherWeights {
        return loadFromStore(allocator, sf, cfg);
    }

    /// Loads exact FP32 weights (converting `BF16`/`F16`/`F32`) from a single-file or multi-shard
    /// Hugging Face `ShardedSafetensors` bundle.
    pub fn loadFromShardedSafetensors(
        allocator: std.mem.Allocator,
        ssf: *const ShardedSafetensors,
        cfg: TeacherConfig,
    ) Error!TeacherWeights {
        return loadFromStore(allocator, ssf, cfg);
    }

    fn loadFromStore(
        allocator: std.mem.Allocator,
        store: anytype,
        cfg: TeacherConfig,
    ) Error!TeacherWeights {
        var resolved_cfg = cfg;
        resolved_cfg.resolveOptionalAttentionFromStore(store);

        var w = try allocZeroed(allocator, resolved_cfg);
        errdefer w.deinit();

        try loadCheckedTensor(store, "model.embed_tokens.weight", &w.embed_tokens);
        try loadCheckedTensor(store, "model.norm.weight", &w.final_norm);

        if (w.lm_head) |*h| {
            if (store.findTensor("lm_head.weight") != null) {
                try loadCheckedTensor(store, "lm_head.weight", h);
            } else {
                const src = try w.embed_tokens.asSliceConst(f32);
                const dst = try h.asSliceMut(f32);
                @memcpy(dst, src);
            }
        }

        var name_buf: [128]u8 = undefined;
        for (w.layers, 0..) |*layer, i| {
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.input_layernorm.weight", i), &layer.attn_norm);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.q_proj.weight", i), &layer.w_q);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.k_proj.weight", i), &layer.w_k);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.v_proj.weight", i), &layer.w_v);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.o_proj.weight", i), &layer.w_o);
            if (layer.q_bias) |*qb| {
                try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.q_proj.bias", i), qb);
            }
            if (layer.k_bias) |*kb| {
                try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.k_proj.bias", i), kb);
            }
            if (layer.v_bias) |*vb| {
                try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.v_proj.bias", i), vb);
            }
            if (layer.q_norm) |*qn| {
                try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.q_norm.weight", i), qn);
            }
            if (layer.k_norm) |*kn| {
                try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.self_attn.k_norm.weight", i), kn);
            }
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.post_attention_layernorm.weight", i), &layer.ffn_norm);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.mlp.gate_proj.weight", i), &layer.w_gate);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.mlp.up_proj.weight", i), &layer.w_up);
            try loadCheckedTensor(store, fmtName(&name_buf, "model.layers.{d}.mlp.down_proj.weight", i), &layer.w_down);
        }

        return w;
    }

    /// Loads `config.json` and single or sharded `.safetensors` weights from a Hugging Face cache directory.
    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        io: std.Io,
        dir_path: []const u8,
    ) (Error || std.Io.Dir.OpenError || ShardedSafetensors.OpenDirError)!TeacherWeights {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);

        const cfg_bytes = try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
        defer allocator.free(cfg_bytes);
        const cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

        var ssf = try ShardedSafetensors.openDir(allocator, dir, io);
        defer ssf.deinit();

        return loadFromShardedSafetensors(allocator, &ssf, cfg);
    }
};

fn fmtName(buf: *[128]u8, comptime fmt: []const u8, layer_idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{layer_idx}) catch unreachable;
}

fn loadCheckedTensor(sf: anytype, name: []const u8, dst: *HostTensor) Error!void {
    const info = sf.findTensor(name) orelse return error.TensorNotFound;
    const expected_dims = dst.desc.shape.slice();
    if (info.shape.len != expected_dims.len) return error.ShapeMismatch;
    for (info.shape, expected_dims) |actual, expected| {
        if (actual != expected) return error.ShapeMismatch;
    }
    try sf.copyTensorAsF32(name, try dst.asSliceMut(f32));
}

// ---------------------------------------------------------------------------
// Exact FP32 Teacher Forward Pass (SIMD + Multi-Threaded) & KV-Cached Decode
// ---------------------------------------------------------------------------

/// Runs a single dense LLaMA Transformer layer forward on `h` (`[seq_len, D]`) in-place,
/// using exact half-split RoPE and GQA causal attention.
fn teacherLayerForward(
    cfg: *const TeacherConfig,
    layer: *const TransformerLayerWeights,
    apply_rope: bool,
    h: []f32,
    normed: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    ctx_buf: []f32,
    sub_out: []f32,
    gate: []f32,
    up: []f32,
    scores: []f32,
    seq_len: usize,
    num_threads: usize,
) Error!void {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

    // 1. Attention sublayer
    photon.ops.rmsNormRows(h, try layer.attn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, normed);
    const qb: ?[]const f32 = if (layer.q_bias) |*b| try b.asSliceConst(f32) else null;
    const kb: ?[]const f32 = if (layer.k_bias) |*b| try b.asSliceConst(f32) else null;
    const vb: ?[]const f32 = if (layer.v_bias) |*b| try b.asSliceConst(f32) else null;
    linearForwardParallel(normed, try layer.w_q.asSliceConst(f32), qb, seq_len, d, q_dim, q_buf, num_threads);
    linearForwardParallel(normed, try layer.w_k.asSliceConst(f32), kb, seq_len, d, kv_dim, k_buf, num_threads);
    linearForwardParallel(normed, try layer.w_v.asSliceConst(f32), vb, seq_len, d, kv_dim, v_buf, num_threads);

    if (layer.q_norm) |*qn| {
        photon.ops.applyPerHeadRmsNormInPlace(q_buf, try qn.asSliceConst(f32), cfg.norm_eps, seq_len, cfg.n_heads, cfg.head_dim);
    }
    if (layer.k_norm) |*kn| {
        photon.ops.applyPerHeadRmsNormInPlace(k_buf, try kn.asSliceConst(f32), cfg.norm_eps, seq_len, cfg.n_kv_heads, cfg.head_dim);
    }

    if (apply_rope) {
        photon.ops.applyRopeScaledInPlace(q_buf, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_scaling);
        photon.ops.applyRopeScaledInPlace(k_buf, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_scaling);
    }

    for (0..seq_len) |q_pos| {
        for (0..cfg.n_heads) |head| {
            const kv_h = head / group_size;
            const q_vec = q_buf[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];

            var max_score: f32 = -std.math.inf(f32);
            for (0..q_pos + 1) |k_pos| {
                const k_vec = k_buf[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                var dot: f32 = 0.0;
                for (0..cfg.head_dim) |j| dot += q_vec[j] * k_vec[j];
                const s = dot * scale;
                scores[k_pos] = s;
                if (s > max_score) max_score = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..q_pos + 1) |k_pos| {
                const e = @exp(scores[k_pos] - max_score);
                scores[k_pos] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / sum_exp;
            const out_head = ctx_buf[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
            @memset(out_head, 0.0);
            for (0..q_pos + 1) |k_pos| {
                const prob = scores[k_pos] * inv_sum;
                const v_vec = v_buf[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                for (0..cfg.head_dim) |j| out_head[j] += prob * v_vec[j];
            }
        }
    }

    linearForwardParallel(ctx_buf, try layer.w_o.asSliceConst(f32), null, seq_len, q_dim, d, sub_out, num_threads);
    for (0..seq_len * d) |i| h[i] += sub_out[i];

    // 2. SwiGLU FFN sublayer
    photon.ops.rmsNormRows(h, try layer.ffn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, normed);
    linearForwardParallel(normed, try layer.w_gate.asSliceConst(f32), null, seq_len, d, cfg.d_ff, gate, num_threads);
    linearForwardParallel(normed, try layer.w_up.asSliceConst(f32), null, seq_len, d, cfg.d_ff, up, num_threads);

    for (0..seq_len * cfg.d_ff) |i| {
        const g = gate[i];
        gate[i] = (g / (1.0 + @exp(-g))) * up[i];
    }

    linearForwardParallel(gate, try layer.w_down.asSliceConst(f32), null, seq_len, cfg.d_ff, d, sub_out, num_threads);
    for (0..seq_len * d) |i| h[i] += sub_out[i];
}

/// Exact FP32 dense teacher forward pass producing standard causal LM logits `[seq_len, V]`.
/// `logits_out[p * V .. (p + 1) * V]` predicts `tokens[p + 1]` from `tokens[0 .. p]`.
/// Optionally captures the post-layer hidden states of `capture_layer_idx` into `capture_out` (`[seq_len, D]`).
pub fn forwardLogitsWithCapture(
    allocator: std.mem.Allocator,
    weights: *const TeacherWeights,
    tokens: []const u32,
    logits_out: ?[]f32,
    capture_layer_idx: ?usize,
    capture_out: ?[]f32,
    num_threads: usize,
) Error!void {
    const cfg = &weights.config;
    const seq_len = tokens.len;
    if (seq_len == 0) return;
    if (logits_out) |lo| std.debug.assert(lo.len == seq_len * cfg.vocab_size);
    if (capture_out) |co| std.debug.assert(co.len == seq_len * cfg.d_model);

    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;

    const h = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(h);
    const normed = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(normed);
    const q_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx_buf);
    const sub_out = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(sub_out);
    const gate = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(gate);
    const up = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(up);
    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    try photon.ops.embedLookup(tokens, try weights.embed_tokens.asSliceConst(f32), cfg.vocab_size, d, h);

    for (weights.layers, 0..) |*layer, li| {
        try teacherLayerForward(
            cfg,
            layer,
            cfg.layerUsesRope(li),
            h,
            normed,
            q_buf,
            k_buf,
            v_buf,
            ctx_buf,
            sub_out,
            gate,
            up,
            scores,
            seq_len,
            num_threads,
        );
        if (capture_layer_idx) |target_li| {
            if (li == target_li) {
                if (capture_out) |co| @memcpy(co, h);
                if (logits_out == null) return;
            }
        }
    }

    if (logits_out) |lo| {
        photon.ops.rmsNormRows(h, try weights.final_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, normed);
        linearForwardParallel(
            normed,
            try weights.lmHeadTensor().asSliceConst(f32),
            null,
            seq_len,
            d,
            cfg.vocab_size,
            lo,
            num_threads,
        );
    }
}

pub fn forwardLogits(
    allocator: std.mem.Allocator,
    weights: *const TeacherWeights,
    tokens: []const u32,
    logits_out: []f32,
    num_threads: usize,
) Error!void {
    return forwardLogitsWithCapture(allocator, weights, tokens, logits_out, null, null, num_threads);
}

/// Computes the empirical mean hidden state of `layer_idx` (e.g. teacher layer 13) across calibration windows.
pub fn computeEmpiricalLayerMean(
    allocator: std.mem.Allocator,
    weights: *const TeacherWeights,
    windows: []const []const u32,
    layer_idx: usize,
    num_threads: usize,
) Error![]f32 {
    const d = weights.config.d_model;
    const acc = try allocator.alloc(f64, d);
    defer allocator.free(acc);
    @memset(acc, 0.0);

    var total_tokens: usize = 0;
    for (windows) |win| {
        if (win.len == 0) continue;
        const cap = try allocator.alloc(f32, win.len * d);
        defer allocator.free(cap);
        try forwardLogitsWithCapture(allocator, weights, win, null, layer_idx, cap, num_threads);
        for (0..win.len) |p| {
            const row = cap[p * d ..][0..d];
            for (0..d) |j| acc[j] += @as(f64, @floatCast(row[j]));
        }
        total_tokens += win.len;
    }

    const out = try allocator.alloc(f32, d);
    if (total_tokens == 0) {
        @memset(out, 0.02);
        return out;
    }
    const inv: f64 = 1.0 / @as(f64, @floatFromInt(total_tokens));
    for (0..d) |j| out[j] = @floatCast(acc[j] * inv);
    return out;
}

/// Evaluates held-out token-only NLL and PPL (`exp(NLL)`) over `windows` on the exact same
/// `p = 1 .. win.len - 1` next-token targets as PHOTON Convention P (`teacher_logits[p - 1]` -> `win[p]`).
pub fn evalTeacherTokenNll(
    allocator: std.mem.Allocator,
    weights: *const TeacherWeights,
    windows: []const []const u32,
    num_threads: usize,
) Error!training.EvalMetrics {
    const v = weights.config.vocab_size;
    var total_nll: f64 = 0.0;
    var total_targets: usize = 0;

    for (windows) |win| {
        if (win.len < 2) return error.InsufficientTokens;
        const logits = try allocator.alloc(f32, win.len * v);
        defer allocator.free(logits);
        try forwardLogits(allocator, weights, win, logits, num_threads);

        for (1..win.len) |p| {
            const target = win[p];
            if (target >= v) return error.TokenIdOutOfRange;
            const row = logits[(p - 1) * v ..][0..v];

            var max_val: f32 = -std.math.inf(f32);
            for (row) |val| {
                if (val > max_val) max_val = val;
            }
            var sum_exp: f64 = 0.0;
            for (row) |val| {
                sum_exp += @exp(@as(f64, @floatCast(val - max_val)));
            }
            const lse = @as(f64, @floatCast(max_val)) + @log(sum_exp);
            total_nll += lse - @as(f64, @floatCast(row[target]));
            total_targets += 1;
        }
    }

    if (total_targets == 0) {
        return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
    }
    const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
    return .{
        .token_nll = mean_nll,
        .perplexity = @exp(mean_nll),
        .rec_loss = 0.0,
        .total_targets = total_targets,
    };
}

// ---------------------------------------------------------------------------
// KV-Cached Exact FP32 Teacher Greedy Generation
// ---------------------------------------------------------------------------

pub const TeacherKvCache = struct {
    allocator: std.mem.Allocator,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
    k_data: []f32, // [n_layers, capacity, n_kv_heads * head_dim]
    v_data: []f32,

    pub fn init(allocator: std.mem.Allocator, cfg: *const TeacherConfig, capacity: usize) std.mem.Allocator.Error!TeacherKvCache {
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const total = cfg.n_layers * capacity * kv_dim;
        const k_data = try allocator.alloc(f32, total);
        errdefer allocator.free(k_data);
        const v_data = try allocator.alloc(f32, total);
        errdefer allocator.free(v_data);
        return .{
            .allocator = allocator,
            .n_layers = cfg.n_layers,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .capacity = capacity,
            .len = 0,
            .k_data = k_data,
            .v_data = v_data,
        };
    }

    pub fn deinit(self: *TeacherKvCache) void {
        self.allocator.free(self.k_data);
        self.allocator.free(self.v_data);
    }

    fn layerK(self: *TeacherKvCache, li: usize) []f32 {
        const stride = self.capacity * self.n_kv_heads * self.head_dim;
        return self.k_data[li * stride ..][0..stride];
    }

    fn layerV(self: *TeacherKvCache, li: usize) []f32 {
        const stride = self.capacity * self.n_kv_heads * self.head_dim;
        return self.v_data[li * stride ..][0..stride];
    }
};

/// Advances `kv_cache` by `tokens` (`[seq_len]`) and writes the final position's next-token logits `[V]` into `last_logits_out`.
pub fn teacherCachedStep(
    allocator: std.mem.Allocator,
    weights: *const TeacherWeights,
    kv_cache: *TeacherKvCache,
    tokens: []const u32,
    last_logits_out: []f32,
    num_threads: usize,
) Error!void {
    const cfg = &weights.config;
    const seq_len = tokens.len;
    if (seq_len == 0) return;
    if (kv_cache.len + seq_len > kv_cache.capacity) return error.KvCacheOverflow;
    std.debug.assert(last_logits_out.len == cfg.vocab_size);

    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const pos_offset = kv_cache.len;
    const total_kv_len = pos_offset + seq_len;

    const h = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(h);
    const normed = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(normed);
    const q_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx_buf);
    const sub_out = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(sub_out);
    const gate = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(gate);
    const up = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(up);
    const scores = try allocator.alloc(f32, total_kv_len);
    defer allocator.free(scores);

    try photon.ops.embedLookup(tokens, try weights.embed_tokens.asSliceConst(f32), cfg.vocab_size, d, h);

    for (weights.layers, 0..) |*layer, li| {
        photon.ops.rmsNormRows(h, try layer.attn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, normed);
        const qb: ?[]const f32 = if (layer.q_bias) |*b| try b.asSliceConst(f32) else null;
        const kb: ?[]const f32 = if (layer.k_bias) |*b| try b.asSliceConst(f32) else null;
        const vb: ?[]const f32 = if (layer.v_bias) |*b| try b.asSliceConst(f32) else null;
        linearForwardParallel(normed, try layer.w_q.asSliceConst(f32), qb, seq_len, d, q_dim, q_buf, num_threads);
        linearForwardParallel(normed, try layer.w_k.asSliceConst(f32), kb, seq_len, d, kv_dim, k_buf, num_threads);
        linearForwardParallel(normed, try layer.w_v.asSliceConst(f32), vb, seq_len, d, kv_dim, v_buf, num_threads);

        if (layer.q_norm) |*qn| {
            photon.ops.applyPerHeadRmsNormInPlace(q_buf, try qn.asSliceConst(f32), cfg.norm_eps, seq_len, cfg.n_heads, cfg.head_dim);
        }
        if (layer.k_norm) |*kn| {
            photon.ops.applyPerHeadRmsNormInPlace(k_buf, try kn.asSliceConst(f32), cfg.norm_eps, seq_len, cfg.n_kv_heads, cfg.head_dim);
        }

        if (cfg.layerUsesRope(li)) {
            photon.ops.applyRopeScaledInPlace(q_buf, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_scaling);
            photon.ops.applyRopeScaledInPlace(k_buf, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_scaling);
        }

        const lk = kv_cache.layerK(li);
        const lv = kv_cache.layerV(li);
        @memcpy(lk[pos_offset * kv_dim .. total_kv_len * kv_dim], k_buf);
        @memcpy(lv[pos_offset * kv_dim .. total_kv_len * kv_dim], v_buf);

        for (0..seq_len) |qs| {
            const abs_q = pos_offset + qs;
            for (0..cfg.n_heads) |head| {
                const kv_h = head / group_size;
                const q_vec = q_buf[(qs * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..abs_q + 1) |kp| {
                    const k_vec = lk[(kp * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    var dot: f32 = 0.0;
                    for (0..cfg.head_dim) |j| dot += q_vec[j] * k_vec[j];
                    const s = dot * scale;
                    scores[kp] = s;
                    if (s > max_score) max_score = s;
                }

                var sum_exp: f32 = 0.0;
                for (0..abs_q + 1) |kp| {
                    const e = @exp(scores[kp] - max_score);
                    scores[kp] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;
                const out_head = ctx_buf[(qs * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                @memset(out_head, 0.0);
                for (0..abs_q + 1) |kp| {
                    const prob = scores[kp] * inv_sum;
                    const v_vec = lv[(kp * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    for (0..cfg.head_dim) |j| out_head[j] += prob * v_vec[j];
                }
            }
        }

        linearForwardParallel(ctx_buf, try layer.w_o.asSliceConst(f32), null, seq_len, q_dim, d, sub_out, num_threads);
        for (0..seq_len * d) |i| h[i] += sub_out[i];

        photon.ops.rmsNormRows(h, try layer.ffn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, normed);
        linearForwardParallel(normed, try layer.w_gate.asSliceConst(f32), null, seq_len, d, cfg.d_ff, gate, num_threads);
        linearForwardParallel(normed, try layer.w_up.asSliceConst(f32), null, seq_len, d, cfg.d_ff, up, num_threads);
        for (0..seq_len * cfg.d_ff) |i| {
            const g = gate[i];
            gate[i] = (g / (1.0 + @exp(-g))) * up[i];
        }
        linearForwardParallel(gate, try layer.w_down.asSliceConst(f32), null, seq_len, cfg.d_ff, d, sub_out, num_threads);
        for (0..seq_len * d) |i| h[i] += sub_out[i];
    }

    kv_cache.len = total_kv_len;

    // Only project the last position's hidden state to vocab logits.
    const last_h = h[(seq_len - 1) * d ..][0..d];
    const last_normed = normed[0..d];
    photon.ops.rmsNormRows(last_h, try weights.final_norm.asSliceConst(f32), cfg.norm_eps, 1, d, last_normed);
    linearForwardParallel(
        last_normed,
        try weights.lmHeadTensor().asSliceConst(f32),
        null,
        1,
        d,
        cfg.vocab_size,
        last_logits_out,
        num_threads,
    );
}

fn argmax(logits: []const f32) u32 {
    var best_idx: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

/// Runs KV-cached greedy generation on the dense teacher, returning newly generated token IDs.
pub fn generateGreedy(
    allocator: std.mem.Allocator,
    weights: *const TeacherWeights,
    prompt_tokens: []const u32,
    max_new_tokens: usize,
    eos_token_id: ?u32,
    num_threads: usize,
) Error![]u32 {
    if (prompt_tokens.len == 0) return error.InsufficientTokens;

    var kv = try TeacherKvCache.init(allocator, &weights.config, prompt_tokens.len + max_new_tokens + 2);
    defer kv.deinit();

    const logits = try allocator.alloc(f32, weights.config.vocab_size);
    defer allocator.free(logits);

    var generated: std.ArrayList(u32) = .empty;
    errdefer generated.deinit(allocator);
    try generated.ensureTotalCapacity(allocator, max_new_tokens);

    try teacherCachedStep(allocator, weights, &kv, prompt_tokens, logits, num_threads);

    for (0..max_new_tokens) |_| {
        const next_tok = argmax(logits);
        try generated.append(allocator, next_tok);
        if (eos_token_id) |eos| {
            if (next_tok == eos) break;
        }
        if (generated.items.len < max_new_tokens) {
            try teacherCachedStep(allocator, weights, &kv, &.{next_tok}, logits, num_threads);
        }
    }

    return generated.toOwnedSlice(allocator);
}
