const std = @import("std");
const core = @import("../core/mod.zig");

/// Maximum supported PHOTON hierarchy depth `L`.
pub const MAX_LEVELS: usize = 8;
/// Maximum supported Lightning-Indexer-routed sparse fine-block recall top-K blocks in `dec[1]`.
pub const MAX_SPARSE_RECALL_K: u32 = 64;
/// Maximum supported trainable Lightning Indexer projection dimension `D_idx` (ADR-0007).
pub const MAX_LIGHTNING_INDEXER_DIM: u32 = 1024;
/// Maximum supported trainable Lightning Indexer head count `H_idx`.
pub const MAX_LIGHTNING_INDEXER_HEADS: u32 = 64;
/// Default split-region SWA window `W` for `dec[1]`.
pub const DEFAULT_LOCAL_SWA_WINDOW: u32 = 128;
/// Default Lightning-Indexer sparse fine-block recall `top-K`.
pub const DEFAULT_SPARSE_RECALL_TOP_K: u32 = 4;
/// Default Lightning Indexer projection dimension `D_idx`.
pub const DEFAULT_LIGHTNING_INDEXER_DIM: u32 = 128;
/// Default Lightning Indexer head count `H_idx`.
pub const DEFAULT_LIGHTNING_INDEXER_HEADS: u32 = 4;

pub const PhotonError = error{
    InvalidHierarchyDepth,
    InvalidChunkSize,
    InvalidPrefixLength,
    InvalidVocabSize,
    InvalidDimension,
    InvalidHeadConfig,
    InvalidLayerCount,
    InvalidHyperparameter,
    InvalidChunkerDimension,
    LatentWidthMismatch,
    InvalidWeightTying,
    IncompatibleRecLossDims,
    StrideOverflow,
    ParamCountOverflow,
    TokenIdOutOfRange,
    UnsupportedLeftPadding,
    InvalidPaddingMaskLength,
    InsufficientTokensForLoss,
    InvalidLossWeight,
    ExactFixtureRequiresDepthAtLeast2,
};

pub const Error = PhotonError || core.CoreError || std.mem.Allocator.Error;

/// Context chunker operator family (PHOTON_SPEC §3.3).
pub const ChunkerType = enum(u8) {
    /// Parameter-free concatenation `[C_l, D_{l-1}] -> [C_l * D_{l-1}]`.
    /// Normative default for level 1 (`l = 1`), requiring `D_1 == C_1 * D_0_enc`.
    concat = 0,
    /// Flattened RMSNorm + biased linear projection (`C_l * D_{l-1} -> D_l`).
    /// Normative default for levels `l >= 2` (exact match to P1 Tables 16-18).
    rmsnorm_linear = 1,
    /// Learned intra-chunk positional bias + biased linear projection (`C_l * D_{l-1} -> D_l`).
    /// Exact parameter-count equivalent to `rmsnorm_linear`.
    pos_linear = 2,
    /// Minimal biased linear projection (`C_l * D_{l-1} -> D_l`).
    linear = 3,
};

/// Top-level starting latent `X_0^(L)` parameterization (PHOTON_SPEC §3.5).
pub const StartLatentMode = enum(u8) {
    /// Learnable `[D_L]` vector (normative default per P1 §2.1.2).
    learned = 0,
    /// Constant zero `[D_L]` vector (0 trainable parameters; exact P1 Tables 16-18 sum parity).
    zeros = 1,
};

/// Optional Rotary Position Embedding (RoPE) frequency scaling mode matching Hugging Face Transformers.
pub const RopeScalingKind = enum(u32) {
    none = 0,
    linear = 1,
    llama3 = 2,
    yarn = 3,
    nyquist_stride = 4,
};

/// RoPE frequency scaling parameters supporting standard (`none`), `linear`, `llama3` smooth-step,
/// and `yarn` NTK-by-parts scaling with optional `attention_factor` (mscale).
pub const RopeScaling = struct {
    kind: RopeScalingKind = .none,
    factor: f32 = 1.0,
    low_freq_factor: f32 = 1.0,
    high_freq_factor: f32 = 4.0,
    original_max_position_embeddings: usize = 8192,
    beta_fast: f32 = 32.0,
    beta_slow: f32 = 1.0,
    attention_factor: f32 = 1.0,

    pub fn isScaled(self: RopeScaling) bool {
        return self.kind != .none;
    }

    pub fn computeYarnMscale(scale: f32, mscale: f32) f32 {
        if (scale <= 1.0) return 1.0;
        return 0.1 * mscale * @log(scale) + 1.0;
    }

    pub fn yarnCorrectionBounds(self: RopeScaling, head_dim: usize, rope_theta: f32) struct { low: f32, high: f32 } {
        const d_f: f64 = @floatFromInt(head_dim);
        const orig_f: f64 = @floatFromInt(@max(self.original_max_position_embeddings, 1));
        const ln_theta: f64 = @log(@as(f64, @floatCast(rope_theta)));
        const two_pi: f64 = 2.0 * std.math.pi;

        const dim_fast = (d_f * @log(orig_f / (@as(f64, @floatCast(self.beta_fast)) * two_pi))) / (2.0 * ln_theta);
        const dim_slow = (d_f * @log(orig_f / (@as(f64, @floatCast(self.beta_slow)) * two_pi))) / (2.0 * ln_theta);

        const low_f = @max(@floor(dim_fast), 0.0);
        var high_f = @min(@ceil(dim_slow), d_f - 1.0);
        if (low_f == high_f) high_f += 0.001;
        return .{ .low = @floatCast(low_f), .high = @floatCast(high_f) };
    }
};

/// Complete PHOTON model configuration supporting arbitrary hierarchy depth `L >= 1`,
/// uniform or nonuniform chunk sizes `C_1..C_L`, and converter prefix lengths `R_1..R_L`.
pub const PhotonConfig = struct {
    /// Hierarchy depth `L` (`1 <= num_levels <= MAX_LEVELS`).
    num_levels: usize,
    /// Per-level chunk lengths `C_1..C_L` at indices `0..num_levels`.
    chunk_sizes: [MAX_LEVELS]usize = @splat(0),
    /// Per-level converter prefix lengths `R_1..R_L` at indices `0..num_levels`.
    prefix_lens: [MAX_LEVELS]usize = @splat(0),

    /// Vocabulary size `V`.
    vocab_size: usize,
    /// Encoder token embedding dimension `D_0_enc`.
    /// Explicitly exempt from head-divisibility checks per PHOTON_SPEC §3.2.
    d_0_enc: usize,
    /// Core hidden dimension `D` shared across encoder/decoder latent stacks (`l >= 1`) and `D_0_dec`.
    d_model: usize,
    /// Optional explicit decoder token embedding dimension `D_0_dec` (defaults to `d_model`).
    d_0_dec: ?usize = null,
    /// Optional explicit latent decoder width check (if set and `!= d_model`, rejected per TV-01).
    d_dec_latent: ?usize = null,
    /// SwiGLU FFN intermediate dimension `d_ff`.
    d_ff: usize,
    /// Attention query head count `n_heads`.
    n_heads: usize,
    /// Attention key/value head count `n_kv_heads` (MHA when equal to `n_heads`, GQA when divisor).
    n_kv_heads: usize,
    /// Per-head dimension `head_dim` (must be even for RoPE).
    head_dim: usize,
    /// Default uniform Transformer layers `N` per stack (used when `enc_layers[lvl]`/`dec_layers[lvl]` is 0).
    n_layers: usize = 0,
    /// Optional explicit per-level encoder layer counts (`0` falls back to `n_layers`).
    enc_layers: [MAX_LEVELS]usize = @splat(0),
    /// Optional explicit per-level decoder layer counts (`0` falls back to `n_layers`).
    dec_layers: [MAX_LEVELS]usize = @splat(0),
    /// Per-level encoder NoPE bitmasks (bit `i == 1` => encoder layer `i` skips RoPE).
    enc_nope_mask: [MAX_LEVELS]u64 = @splat(0),
    /// Per-level decoder NoPE bitmasks (bit `i == 1` => decoder layer `i` skips RoPE).
    dec_nope_mask: [MAX_LEVELS]u64 = @splat(0),
    /// When true, encoder stacks `enc[l]` (`cumStride(l) > 1`) apply Nyquist-clamped stride RoPE.
    use_stride_rope: bool = false,

    /// Rotary positional embedding base frequency `rope_theta`.
    rope_theta: f32 = 10000.0,
    /// Optional RoPE frequency scaling (`.none` by default).
    rope_scaling: RopeScaling = .{},
    /// RMSNorm epsilon `norm_eps`.
    norm_eps: f32 = 1e-5,

    /// Chunker operator for level 1 (`l = 1`, default `.concat`).
    level1_chunker_type: ChunkerType = .concat,
    /// Chunker operator for levels `l >= 2` (default `.rmsnorm_linear`).
    chunker_type: ChunkerType = .rmsnorm_linear,
    /// Starting latent mode for top level `X_0^(L)` (default `.learned`).
    start_latent_mode: StartLatentMode = .learned,

    /// Weight tying is unsupported/invalid when `d_0_enc != d_0_dec` (PHOTON_SPEC §3.2, TV-01).
    tie_word_embeddings: bool = false,
    /// Optional inclusion of level-1 token embeddings in `L_rec` (only valid if `d_0_enc == d_0_dec`).
    rec_loss_include_token_level: bool = false,
    /// Split-region sliding-window attention (SWA) window in `dec[1]` (REQUIRED `> 0`; default `128`).
    /// Causal local token ring of `W` past tokens + current token (`W + 1` slots).
    local_swa_window: u32 = 128,
    /// Lightning-Indexer-routed sparse fine-block recall top-`K` meta-contexts in `dec[1]` (REQUIRED `1..=64`; default `4`).
    /// Overridable to `0` at runtime via session config / `--sparse-recall-k 0`.
    sparse_recall_top_k: u32 = 4,
    /// Trainable Lightning Indexer projection dimension `D_idx` (REQUIRED `1..=1024`; default `128`).
    lightning_indexer_dim: u32 = 128,
    /// Number of Lightning Indexer heads `H_idx` (REQUIRED `1..=64`, dividing `D_idx`; default `4`).
    lightning_indexer_heads: u32 = 4,
    /// Optional QKV attention projection biases (`q_bias`, `k_bias`, `v_bias`; e.g. Qwen2.5).
    has_qkv_bias: bool = false,
    /// Optional per-head QK-RMSNorm applied right before RoPE (`q_norm`, `k_norm` of shape `[head_dim]`; e.g. Qwen3).
    has_qk_norm: bool = false,
    /// When true, full-attention `w_q` has shape `[2 * n_heads * head_dim, d_model]` interleaved per head
    /// `[q_h, gate_h]`, multiplying SDPA output by `sigmoid(gate)` before `w_o` (Qwen3.5/Qwen3.8).
    has_attn_output_gate: bool = false,
    /// Fraction of `head_dim` rotated by RoPE (`0 < partial_rotary_factor <= 1.0`, default `1.0`).
    partial_rotary_factor: f32 = 1.0,
    /// When true, stacks may contain Gated DeltaNet (`linear_attention`) layers selected by `enc_gdn_mask` / `dec_gdn_mask`.
    has_gdn_layers: bool = false,
    /// Per-level encoder GDN bitmasks (bit `i == 1` => encoder layer `i` is `linear_attention`).
    enc_gdn_mask: [MAX_LEVELS]u64 = @splat(0),
    /// Per-level decoder GDN bitmasks (bit `i == 1` => decoder layer `i` is `linear_attention`).
    dec_gdn_mask: [MAX_LEVELS]u64 = @splat(0),
    /// GDN key head count `H_k` (required `> 0` when `has_gdn_layers`).
    linear_num_key_heads: usize = 0,
    /// GDN value head count `H_v` (required `> 0` and multiple of `H_k` when `has_gdn_layers`).
    linear_num_value_heads: usize = 0,
    /// GDN per-head key dimension `d_k` (default `128`).
    linear_key_head_dim: usize = 128,
    /// GDN per-head value dimension `d_v` (default `128`).
    linear_value_head_dim: usize = 128,
    /// GDN causal depthwise conv1d kernel width (default `4`).
    linear_conv_kernel_dim: usize = 4,

    pub fn initLevels(
        chunk_sizes_in: []const usize,
        prefix_lens_in: []const usize,
        base: struct {
            vocab_size: usize,
            d_0_enc: usize,
            d_model: usize,
            d_0_dec: ?usize = null,
            d_dec_latent: ?usize = null,
            d_ff: usize,
            n_heads: usize,
            n_kv_heads: usize,
            head_dim: usize,
            n_layers: usize = 0,
            enc_layers: ?[]const usize = null,
            dec_layers: ?[]const usize = null,
            enc_nope_mask: ?[]const u64 = null,
            dec_nope_mask: ?[]const u64 = null,
            use_stride_rope: bool = false,
            rope_theta: f32 = 10000.0,
            norm_eps: f32 = 1e-5,
            level1_chunker_type: ChunkerType = .concat,
            chunker_type: ChunkerType = .rmsnorm_linear,
            start_latent_mode: StartLatentMode = .learned,
            tie_word_embeddings: bool = false,
            rec_loss_include_token_level: bool = false,
            local_swa_window: u32 = 128,
            sparse_recall_top_k: u32 = 4,
            lightning_indexer_dim: u32 = 128,
            lightning_indexer_heads: u32 = 4,
            has_qkv_bias: bool = false,
            has_qk_norm: bool = false,
            has_attn_output_gate: bool = false,
            partial_rotary_factor: f32 = 1.0,
            has_gdn_layers: bool = false,
            enc_gdn_mask: ?[]const u64 = null,
            dec_gdn_mask: ?[]const u64 = null,
            linear_num_key_heads: usize = 0,
            linear_num_value_heads: usize = 0,
            linear_key_head_dim: usize = 128,
            linear_value_head_dim: usize = 128,
            linear_conv_kernel_dim: usize = 4,
        },
    ) PhotonError!PhotonConfig {
        if (chunk_sizes_in.len == 0 or chunk_sizes_in.len > MAX_LEVELS) {
            return error.InvalidHierarchyDepth;
        }
        if (prefix_lens_in.len != chunk_sizes_in.len) {
            return error.InvalidPrefixLength;
        }
        if (base.enc_layers) |el| {
            if (el.len != chunk_sizes_in.len) return error.InvalidLayerCount;
        }
        if (base.dec_layers) |dl| {
            if (dl.len != chunk_sizes_in.len) return error.InvalidLayerCount;
        }
        if (base.enc_nope_mask) |em| {
            if (em.len != chunk_sizes_in.len) return error.InvalidLayerCount;
        }
        if (base.dec_nope_mask) |dm| {
            if (dm.len != chunk_sizes_in.len) return error.InvalidLayerCount;
        }
        if (base.enc_gdn_mask) |eg| {
            if (eg.len != chunk_sizes_in.len) return error.InvalidLayerCount;
        }
        if (base.dec_gdn_mask) |dg| {
            if (dg.len != chunk_sizes_in.len) return error.InvalidLayerCount;
        }

        const resolved_n_layers: usize = if (base.n_layers != 0)
            base.n_layers
        else if (base.dec_layers) |dl|
            dl[0]
        else if (base.enc_layers) |el|
            el[0]
        else
            0;

        var cfg = PhotonConfig{
            .num_levels = chunk_sizes_in.len,
            .vocab_size = base.vocab_size,
            .d_0_enc = base.d_0_enc,
            .d_model = base.d_model,
            .d_0_dec = base.d_0_dec,
            .d_dec_latent = base.d_dec_latent,
            .d_ff = base.d_ff,
            .n_heads = base.n_heads,
            .n_kv_heads = base.n_kv_heads,
            .head_dim = base.head_dim,
            .n_layers = resolved_n_layers,
            .use_stride_rope = base.use_stride_rope,
            .rope_theta = base.rope_theta,
            .norm_eps = base.norm_eps,
            .level1_chunker_type = base.level1_chunker_type,
            .chunker_type = base.chunker_type,
            .start_latent_mode = base.start_latent_mode,
            .tie_word_embeddings = base.tie_word_embeddings,
            .rec_loss_include_token_level = base.rec_loss_include_token_level,
            .local_swa_window = base.local_swa_window,
            .sparse_recall_top_k = base.sparse_recall_top_k,
            .lightning_indexer_dim = base.lightning_indexer_dim,
            .lightning_indexer_heads = base.lightning_indexer_heads,
            .has_qkv_bias = base.has_qkv_bias,
            .has_qk_norm = base.has_qk_norm,
            .has_attn_output_gate = base.has_attn_output_gate,
            .partial_rotary_factor = base.partial_rotary_factor,
            .has_gdn_layers = base.has_gdn_layers,
            .linear_num_key_heads = base.linear_num_key_heads,
            .linear_num_value_heads = base.linear_num_value_heads,
            .linear_key_head_dim = base.linear_key_head_dim,
            .linear_value_head_dim = base.linear_value_head_dim,
            .linear_conv_kernel_dim = base.linear_conv_kernel_dim,
        };
        for (chunk_sizes_in, 0..) |c, i| {
            cfg.chunk_sizes[i] = c;
            cfg.enc_layers[i] = if (base.enc_layers) |el| el[i] else base.n_layers;
            cfg.dec_layers[i] = if (base.dec_layers) |dl| dl[i] else base.n_layers;
            cfg.enc_nope_mask[i] = if (base.enc_nope_mask) |em| em[i] else 0;
            cfg.dec_nope_mask[i] = if (base.dec_nope_mask) |dm| dm[i] else 0;
            cfg.enc_gdn_mask[i] = if (base.enc_gdn_mask) |eg| eg[i] else 0;
            cfg.dec_gdn_mask[i] = if (base.dec_gdn_mask) |dg| dg[i] else 0;
        }
        for (prefix_lens_in, 0..) |r, i| {
            cfg.prefix_lens[i] = r;
        }
        try cfg.validate();
        return cfg;
    }

    pub fn d0Dec(self: *const PhotonConfig) usize {
        return self.d_0_dec orelse self.d_model;
    }

    pub fn chunkSizes(self: *const PhotonConfig) []const usize {
        return self.chunk_sizes[0..self.num_levels];
    }

    pub fn prefixLens(self: *const PhotonConfig) []const usize {
        return self.prefix_lens[0..self.num_levels];
    }

    /// Number of Transformer layers in encoder stack `enc[lvl + 1]`.
    pub fn encLayersAt(self: *const PhotonConfig, lvl: usize) usize {
        std.debug.assert(lvl < self.num_levels);
        return if (self.enc_layers[lvl] != 0) self.enc_layers[lvl] else self.n_layers;
    }

    /// Number of Transformer layers in decoder stack `dec[lvl + 1]`.
    pub fn decLayersAt(self: *const PhotonConfig, lvl: usize) usize {
        std.debug.assert(lvl < self.num_levels);
        return if (self.dec_layers[lvl] != 0) self.dec_layers[lvl] else self.n_layers;
    }

    /// Maximum Transformer layer count across all active encoder and decoder stacks.
    pub fn maxStackLayers(self: *const PhotonConfig) usize {
        var m: usize = 0;
        for (0..self.num_levels) |lvl| {
            m = @max(m, @max(self.encLayersAt(lvl), self.decLayersAt(lvl)));
        }
        return m;
    }

    /// Returns true if all active encoder and decoder stacks share the same layer count.
    pub fn isUniformLayers(self: *const PhotonConfig) bool {
        if (self.num_levels == 0) return true;
        const n0 = self.encLayersAt(0);
        for (0..self.num_levels) |lvl| {
            if (self.encLayersAt(lvl) != n0 or self.decLayersAt(lvl) != n0) return false;
        }
        return true;
    }

    /// Returns whether encoder layer `layer_idx` at 0-based `lvl` applies RoPE (`true`) or NoPE (`false`).
    pub fn encLayerUsesRope(self: *const PhotonConfig, lvl: usize, layer_idx: usize) bool {
        std.debug.assert(lvl < self.num_levels);
        if (layer_idx >= 64) return true;
        return (self.enc_nope_mask[lvl] & (@as(u64, 1) << @intCast(layer_idx))) == 0;
    }

    /// Returns whether decoder layer `layer_idx` at 0-based `lvl` applies RoPE (`true`) or NoPE (`false`).
    pub fn decLayerUsesRope(self: *const PhotonConfig, lvl: usize, layer_idx: usize) bool {
        std.debug.assert(lvl < self.num_levels);
        if (layer_idx >= 64) return true;
        return (self.dec_nope_mask[lvl] & (@as(u64, 1) << @intCast(layer_idx))) == 0;
    }

    /// Returns true if any active encoder or decoder stack has a non-zero NoPE mask.
    pub fn hasAnyNopeMask(self: *const PhotonConfig) bool {
        for (0..self.num_levels) |lvl| {
            if (self.enc_nope_mask[lvl] != 0 or self.dec_nope_mask[lvl] != 0) return true;
        }
        return false;
    }

    /// Number of leading per-head dimensions rotated by RoPE (`<= head_dim`, even).
    pub fn rotaryDim(self: *const PhotonConfig) usize {
        const raw: f64 = @as(f64, @floatFromInt(self.head_dim)) * @as(f64, self.partial_rotary_factor);
        if (!std.math.isFinite(raw) or raw <= 0.0) return 0;
        const rounded: usize = @intFromFloat(@round(raw));
        return (rounded / 2) * 2;
    }

    /// Output rows of full-attention `w_q`: `n_heads * head_dim` (or `2 * n_heads * head_dim` when gated).
    pub fn qProjOutDim(self: *const PhotonConfig) usize {
        const q_dim = self.n_heads * self.head_dim;
        return if (self.has_attn_output_gate) q_dim * 2 else q_dim;
    }

    /// Total GDN key projection width `H_k * d_k`.
    pub fn gdnKeyDim(self: *const PhotonConfig) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    /// Total GDN value projection width `H_v * d_v`.
    pub fn gdnValueDim(self: *const PhotonConfig) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    /// Total GDN combined QKV conv1d width `2 * H_k * d_k + H_v * d_v`.
    pub fn gdnConvDim(self: *const PhotonConfig) usize {
        return 2 * self.gdnKeyDim() + self.gdnValueDim();
    }

    /// Returns whether encoder layer `i` at 0-based `lvl` is a GDN (`linear_attention`) layer.
    pub fn encLayerIsGdn(self: *const PhotonConfig, lvl: usize, i: usize) bool {
        std.debug.assert(lvl < self.num_levels);
        if (!self.has_gdn_layers or i >= 64) return false;
        return (self.enc_gdn_mask[lvl] & (@as(u64, 1) << @intCast(i))) != 0;
    }

    /// Returns whether decoder layer `i` at 0-based `lvl` is a GDN (`linear_attention`) layer.
    pub fn decLayerIsGdn(self: *const PhotonConfig, lvl: usize, i: usize) bool {
        std.debug.assert(lvl < self.num_levels);
        if (!self.has_gdn_layers or i >= 64) return false;
        return (self.dec_gdn_mask[lvl] & (@as(u64, 1) << @intCast(i))) != 0;
    }

    /// Returns true if `has_gdn_layers` is enabled and any stack has at least one GDN layer bit set.
    pub fn hasAnyGdnLayer(self: *const PhotonConfig) bool {
        if (!self.has_gdn_layers) return false;
        for (0..self.num_levels) |lvl| {
            if (self.enc_gdn_mask[lvl] != 0 or self.dec_gdn_mask[lvl] != 0) return true;
        }
        return false;
    }

    /// Returns true if any heterogeneous feature (output gate, partial RoPE, or GDN layers) is active.
    pub fn isHeterogeneous(self: *const PhotonConfig) bool {
        return self.has_attn_output_gate or self.has_gdn_layers or self.hasAnyGdnLayer() or self.partial_rotary_factor != 1.0;
    }

    /// Builds a periodic 3:1 (or `(interval-1):1`) GDN bitmask over `n_layers`:
    /// bit `i == 1` (GDN) iff `(i + 1) % full_interval != 0`, else `0` (Full Attention).
    pub fn periodicGdnMask(n_layers: usize, full_interval: usize) u64 {
        const interval = if (full_interval == 0) 4 else full_interval;
        const limit = @min(n_layers, 64);
        var mask: u64 = 0;
        for (0..limit) |i| {
            if (((i + 1) % interval) != 0) {
                mask |= (@as(u64, 1) << @intCast(i));
            }
        }
        return mask;
    }

    /// Effective Nyquist-clamped RoPE stride multiplier for encoder stack `enc[lvl + 1]`.
    /// Returns `1.0` when `use_stride_rope == false`.
    pub fn encRopeStrideAt(self: *const PhotonConfig, lvl: usize) f32 {
        std.debug.assert(lvl < self.num_levels);
        if (!self.use_stride_rope) return 1.0;
        const s = self.cumStride(lvl + 1) catch 1;
        return @floatFromInt(s);
    }

    /// Returns `RopeScaling` for encoder stack `enc[lvl + 1]` (Nyquist-clamped stride RoPE when enabled).
    pub fn encRopeScalingAt(self: *const PhotonConfig, lvl: usize) RopeScaling {
        const stride_f = self.encRopeStrideAt(lvl);
        if (stride_f > 1.0) {
            return .{
                .kind = .nyquist_stride,
                .factor = stride_f,
            };
        }
        return self.rope_scaling;
    }

    /// Returns the chunker type for 0-based level `lvl` (`0` = level 1, `lvl >= 1` = level `l >= 2`).
    pub fn chunkerTypeAt(self: *const PhotonConfig, lvl: usize) ChunkerType {
        std.debug.assert(lvl < self.num_levels);
        return if (lvl == 0) self.level1_chunker_type else self.chunker_type;
    }

    /// Input dimension entering level `lvl` chunker (`D_0_enc` for `lvl == 0`, `D` for `lvl >= 1`).
    pub fn chunkerInputDim(self: *const PhotonConfig, lvl: usize) usize {
        std.debug.assert(lvl < self.num_levels);
        return if (lvl == 0) self.d_0_enc else self.d_model;
    }

    /// Output dimension of level `lvl` converter and hidden dimension of level `lvl` decoder.
    pub fn decoderDimAt(self: *const PhotonConfig, lvl: usize) usize {
        std.debug.assert(lvl < self.num_levels);
        return if (lvl == 0) self.d0Dec() else self.d_model;
    }

    /// Cumulative compression stride `C_{\le level}` where `level` is in `0..=num_levels`.
    /// `cumStride(0) == 1`; `cumStride(num_levels) == B` (meta-context size).
    pub fn cumStride(self: *const PhotonConfig, level: usize) PhotonError!usize {
        if (level > self.num_levels) return error.InvalidHierarchyDepth;
        var prod: usize = 1;
        for (0..level) |i| {
            prod = std.math.mul(usize, prod, self.chunk_sizes[i]) catch return error.StrideOverflow;
        }
        return prod;
    }

    /// Meta-context size `B = C_{\le L} = prod_{l=1}^L C_l`.
    pub fn metaContextSize(self: *const PhotonConfig) PhotonError!usize {
        return self.cumStride(self.num_levels);
    }

    /// Strict configuration validator enforcing PHOTON_SPEC §3.1-§3.5 and §7.1.
    pub fn validate(self: *const PhotonConfig) PhotonError!void {
        if (self.num_levels == 0 or self.num_levels > MAX_LEVELS) {
            return error.InvalidHierarchyDepth;
        }
        if (self.vocab_size == 0) return error.InvalidVocabSize;
        if (self.d_0_enc == 0 or self.d_model == 0 or self.d_ff == 0) {
            return error.InvalidDimension;
        }

        const d_0_dec = self.d0Dec();
        if (d_0_dec == 0 or d_0_dec != self.d_model) {
            return error.InvalidDimension;
        }
        if (self.d_dec_latent) |d_dec_lat| {
            if (d_dec_lat != self.d_model) return error.LatentWidthMismatch;
        }

        for (0..self.num_levels) |lvl| {
            const el = self.encLayersAt(lvl);
            const dl = self.decLayersAt(lvl);
            if (el == 0 or dl == 0) return error.InvalidLayerCount;
            if (self.enc_nope_mask[lvl] != 0 and el < 64) {
                const valid_bits: u64 = (@as(u64, 1) << @intCast(el)) - 1;
                if ((self.enc_nope_mask[lvl] & ~valid_bits) != 0) return error.InvalidHyperparameter;
            }
            if (self.dec_nope_mask[lvl] != 0 and dl < 64) {
                const valid_bits: u64 = (@as(u64, 1) << @intCast(dl)) - 1;
                if ((self.dec_nope_mask[lvl] & ~valid_bits) != 0) return error.InvalidHyperparameter;
            }
            if (self.has_gdn_layers) {
                if (self.enc_gdn_mask[lvl] != 0 and el < 64) {
                    const valid_bits: u64 = (@as(u64, 1) << @intCast(el)) - 1;
                    if ((self.enc_gdn_mask[lvl] & ~valid_bits) != 0) return error.InvalidHyperparameter;
                }
                if (self.dec_gdn_mask[lvl] != 0 and dl < 64) {
                    const valid_bits: u64 = (@as(u64, 1) << @intCast(dl)) - 1;
                    if ((self.dec_gdn_mask[lvl] & ~valid_bits) != 0) return error.InvalidHyperparameter;
                }
            } else {
                if (self.enc_gdn_mask[lvl] != 0 or self.dec_gdn_mask[lvl] != 0) {
                    return error.InvalidHyperparameter;
                }
            }
        }

        // Validate attention head configuration (explicit `head_dim` allowed with `n_heads * head_dim != d_model`, e.g. Qwen3).
        // Explicitly exempt `d_0_enc` per PHOTON_SPEC §3.2 (no self-attention at level 0).
        if (self.n_heads == 0 or self.n_kv_heads == 0 or self.head_dim < 2) {
            return error.InvalidHeadConfig;
        }
        if (self.head_dim % 2 != 0) return error.InvalidHeadConfig;
        if (self.n_heads % self.n_kv_heads != 0) return error.InvalidHeadConfig;
        const q_dim = std.math.mul(usize, self.n_heads, self.head_dim) catch return error.InvalidHeadConfig;
        if (self.has_attn_output_gate) {
            _ = std.math.mul(usize, q_dim, 2) catch return error.InvalidHeadConfig;
        }
        _ = std.math.mul(usize, self.n_kv_heads, self.head_dim) catch return error.InvalidHeadConfig;

        if (!std.math.isFinite(self.partial_rotary_factor) or self.partial_rotary_factor <= 0.0 or self.partial_rotary_factor > 1.0) {
            return error.InvalidHyperparameter;
        }
        const rdim = self.rotaryDim();
        if (rdim < 2 or rdim > self.head_dim or (rdim % 2) != 0) {
            return error.InvalidHyperparameter;
        }

        if (self.has_gdn_layers) {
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
            return error.InvalidHyperparameter;
        }
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0.0) {
            return error.InvalidHyperparameter;
        }
        if (self.local_swa_window == 0) {
            return error.InvalidHyperparameter;
        }
        if (self.sparse_recall_top_k == 0 or self.sparse_recall_top_k > MAX_SPARSE_RECALL_K) {
            return error.InvalidHyperparameter;
        }
        if (self.lightning_indexer_dim == 0 or self.lightning_indexer_dim > MAX_LIGHTNING_INDEXER_DIM) {
            return error.InvalidHyperparameter;
        }
        if (self.lightning_indexer_heads == 0 or self.lightning_indexer_heads > MAX_LIGHTNING_INDEXER_HEADS) {
            return error.InvalidHyperparameter;
        }
        if (self.lightning_indexer_dim % self.lightning_indexer_heads != 0) {
            return error.InvalidHyperparameter;
        }

        if (self.tie_word_embeddings) {
            return error.InvalidWeightTying;
        }
        if (self.rec_loss_include_token_level and self.d_0_enc != d_0_dec) {
            return error.IncompatibleRecLossDims;
        }

        var stride: usize = 1;
        for (0..self.num_levels) |lvl| {
            const c_l = self.chunk_sizes[lvl];
            const r_l = self.prefix_lens[lvl];
            if (c_l == 0) return error.InvalidChunkSize;
            if (r_l == 0) return error.InvalidPrefixLength;
            stride = std.math.mul(usize, stride, c_l) catch return error.StrideOverflow;

            const ct = self.chunkerTypeAt(lvl);
            const in_dim = self.chunkerInputDim(lvl);
            const flat_dim = std.math.mul(usize, c_l, in_dim) catch return error.InvalidChunkerDimension;
            if (ct == .concat and flat_dim != self.d_model) {
                return error.InvalidChunkerDimension;
            }
        }
    }

    // --- Published P1 Appendix D configurations (PHOTON_SPEC §8.2, Tables 16-18) ---

    /// Published PHOTON 600M configuration (P1 Table 16).
    pub fn published600M(start_latent_mode: StartLatentMode) PhotonConfig {
        return initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 32000,
            .d_0_enc = 416,
            .d_model = 1664,
            .d_ff = 4096,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 52,
            .n_layers = 4,
            .start_latent_mode = start_latent_mode,
        }) catch unreachable;
    }

    /// Published PHOTON 900M configuration (P1 Table 17).
    pub fn published900M(start_latent_mode: StartLatentMode) PhotonConfig {
        return initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 32000,
            .d_0_enc = 448,
            .d_model = 1792,
            .d_ff = 4608,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 56,
            .n_layers = 5,
            .start_latent_mode = start_latent_mode,
        }) catch unreachable;
    }

    /// Published PHOTON 1.2B configuration (P1 Table 18, Candidate A resolved: 1920 -> 1920, R=2).
    pub fn published1_2B(start_latent_mode: StartLatentMode) PhotonConfig {
        return initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 32000,
            .d_0_enc = 480,
            .d_model = 1920,
            .d_ff = 5120,
            .n_heads = 32,
            .n_kv_heads = 32,
            .head_dim = 60,
            .n_layers = 6,
            .start_latent_mode = start_latent_mode,
        }) catch unreachable;
    }

    /// Canonical Qwen3.8-27B L=2 asymmetric heterogeneous PHOTON preset:
    /// `C=[4,4], R=[2,2], D_0_enc=1280, D=5120, d_ff=17408, V=248320, 24:4 GQA, head_dim=256`,
    /// `attn_output_gate=true, partial_rotary_factor=0.25, has_qk_norm=true`,
    /// `GDN(16/48, 128/128, k=4)`, `enc=[4,12], dec=[44,4]` with 3:1 GDN:Full macro-block masks.
    pub fn qwen38_27B_photon_asymmetric() PhotonConfig {
        const enc_masks = [_]u64{
            periodicGdnMask(4, 4),
            periodicGdnMask(12, 4),
        };
        const dec_masks = [_]u64{
            periodicGdnMask(44, 4),
            periodicGdnMask(4, 4),
        };
        return initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 248320,
            .d_0_enc = 1280,
            .d_model = 5120,
            .d_ff = 17408,
            .n_heads = 24,
            .n_kv_heads = 4,
            .head_dim = 256,
            .enc_layers = &.{ 4, 12 },
            .dec_layers = &.{ 44, 4 },
            .rope_theta = 10_000_000.0,
            .norm_eps = 1e-6,
            .has_qk_norm = true,
            .has_attn_output_gate = true,
            .partial_rotary_factor = 0.25,
            .has_gdn_layers = true,
            .enc_gdn_mask = &enc_masks,
            .dec_gdn_mask = &dec_masks,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 48,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
        }) catch unreachable;
    }

    // --- Tiny deterministic test configurations T1..T5 ---

    /// T1 (`tiny-L1`): L=1, C=[4], R=[2], W=8, K=2, indexer=16/4.
    pub fn tinyL1() PhotonConfig {
        return initLevels(&.{4}, &.{2}, .{
            .vocab_size = 64,
            .d_0_enc = 8,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 8,
            .n_layers = 2,
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    /// T2 (`tiny-L2-uniform`): L=2, C=[4,4], R=[2,2], W=8, K=2, indexer=16/4.
    pub fn tinyL2Uniform() PhotonConfig {
        return initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 64,
            .d_0_enc = 8,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 8,
            .n_layers = 2,
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    /// T3 (`tiny-L2-nonuniform`): L=2, C=[2,3], R=[2,1], W=8, K=2, indexer=16/4.
    pub fn tinyL2Nonuniform() PhotonConfig {
        return initLevels(&.{ 2, 3 }, &.{ 2, 1 }, .{
            .vocab_size = 64,
            .d_0_enc = 16,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 8,
            .n_layers = 2,
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    /// T4 (`tiny-L3-nonuniform`): L=3, C=[2,3,2], R=[2,2,2], GQA (n_kv=2 < n_h=4), W=8, K=2, indexer=16/4.
    pub fn tinyL3Nonuniform() PhotonConfig {
        return initLevels(&.{ 2, 3, 2 }, &.{ 2, 2, 2 }, .{
            .vocab_size = 64,
            .d_0_enc = 16,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 4,
        }) catch unreachable;
    }

    /// T5 (`tiny-L2-exact-rec`): L=2, C=[2,2], R=[2,2], W=8, K=2, indexer=8/2.
    pub fn tinyL2ExactRec() PhotonConfig {
        return initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .local_swa_window = 8,
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 8,
            .lightning_indexer_heads = 2,
        }) catch unreachable;
    }
};
