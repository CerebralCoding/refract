const std = @import("std");
const core = @import("../core/mod.zig");

/// Maximum supported PHOTON hierarchy depth `L`.
pub const MAX_LEVELS: usize = 8;
/// Maximum supported parallel MTP speculation heads `K` inside `dec[1]` (ADR-0005).
pub const MAX_MTP_HEADS: u32 = 16;
/// Maximum supported `enc[L]`-indexed sparse fine-block recall top-K blocks in `dec[1]` (ADR-0006).
pub const MAX_SPARSE_RECALL_K: u32 = 64;
/// Maximum supported trainable Lightning Indexer projection dimension `D_idx` (ADR-0007).
pub const MAX_LIGHTNING_INDEXER_DIM: u32 = 1024;
/// Maximum supported trainable Lightning Indexer head count `H_idx` (ADR-0007).
pub const MAX_LIGHTNING_INDEXER_HEADS: u32 = 64;
/// Maximum supported routed experts `E` in top-level coarse encoder `enc[L]` (ADR-0008).
pub const MAX_MOE_EXPERTS: u32 = 256;
/// Maximum supported top-k active experts `K_e` in `enc[L]` MoE (ADR-0008).
pub const MAX_MOE_TOP_K: u32 = 64;
/// Maximum supported shared experts `S` in `enc[L]` MoE (ADR-0008).
pub const MAX_MOE_SHARED_EXPERTS: u32 = 16;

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
    /// Number of Transformer layers `N` per encoder/decoder stack.
    n_layers: usize,

    /// Rotary positional embedding base frequency `rope_theta`.
    rope_theta: f32 = 10000.0,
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
    /// Optional split-region sliding-window attention (SWA) window in `dec[1]` (ADR-0002).
    /// `0` = exact canonical PHOTON; `W > 0` = causal local token ring of `W` past tokens + current token (`W + 1` slots).
    local_swa_window: u32 = 0,
    /// Number of recurrent passes through the top coarse encoder `enc[L]` with LPT Recursion-1 shared KV (ADR-0004).
    /// `1` = exact canonical PHOTON / Rung 1-2 behavior (zero extra parameters); `R > 1` adds 2 loop gate scalars.
    top_encoder_loops: u32 = 1,
    /// Number of parallel chunk-conditioned MTP speculation heads in `dec[1]` (ADR-0005).
    /// `0` = disabled (zero extra parameters); `K > 0` adds `K` `[D, 2*D]` projections in `core_decode_group`.
    mtp_num_heads: u32 = 0,
    /// Optional `enc[L]`-indexed sparse fine-block recall top-`K` meta-contexts in `dec[1]` (ADR-0006).
    /// `0` = disabled (zero extra parameters & zero overhead); `K > 0` requires `local_swa_window > 0`.
    sparse_recall_top_k: u32 = 0,
    /// Optional trainable DeepSeek-V3.2-style Lightning Indexer projection dimension `D_idx` (ADR-0007).
    /// `0` = disabled (falls back to Rung 5 `enc[L]` attention routing); `> 0` requires `local_swa_window > 0`.
    lightning_indexer_dim: u32 = 0,
    /// Number of Lightning Indexer heads `H_idx` (`0` when `D_idx == 0`; `1..=64` dividing `D_idx` when `D_idx > 0`).
    lightning_indexer_heads: u32 = 0,
    /// Optional Asymmetric Coarse MoE routed expert count `E` in top-level `enc[L]` ONLY (ADR-0008).
    /// `0` = canonical dense `enc[L]` (zero extra parameters & zero overhead); `1..=256` replaces `enc[L]` FFN with MoE.
    moe_num_experts: u32 = 0,
    /// Active routed experts `K_e` selected per coarse step (`0` when `E == 0`; `1 <= K_e <= E` when `E > 0`).
    moe_top_k: u32 = 0,
    /// Optional always-active shared expert count `S` in `enc[L]` (`0..=16`; `0` when `E == 0`).
    moe_num_shared_experts: u32 = 0,
    /// Per-expert SwiGLU intermediate width `D_exp` (`0` when `E == 0`; `>= 1` when `E > 0`).
    moe_intermediate_size: u32 = 0,
    /// If `true`, renormalizes selected top-k routing probabilities `w_i = p_i / sum_j p_j` (`false` when `E == 0`).
    moe_norm_topk_prob: bool = false,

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
            n_layers: usize,
            rope_theta: f32 = 10000.0,
            norm_eps: f32 = 1e-5,
            level1_chunker_type: ChunkerType = .concat,
            chunker_type: ChunkerType = .rmsnorm_linear,
            start_latent_mode: StartLatentMode = .learned,
            tie_word_embeddings: bool = false,
            rec_loss_include_token_level: bool = false,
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
        },
    ) PhotonError!PhotonConfig {
        if (chunk_sizes_in.len == 0 or chunk_sizes_in.len > MAX_LEVELS) {
            return error.InvalidHierarchyDepth;
        }
        if (prefix_lens_in.len != chunk_sizes_in.len) {
            return error.InvalidPrefixLength;
        }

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
            .n_layers = base.n_layers,
            .rope_theta = base.rope_theta,
            .norm_eps = base.norm_eps,
            .level1_chunker_type = base.level1_chunker_type,
            .chunker_type = base.chunker_type,
            .start_latent_mode = base.start_latent_mode,
            .tie_word_embeddings = base.tie_word_embeddings,
            .rec_loss_include_token_level = base.rec_loss_include_token_level,
            .local_swa_window = base.local_swa_window,
            .top_encoder_loops = base.top_encoder_loops,
            .mtp_num_heads = base.mtp_num_heads,
            .sparse_recall_top_k = base.sparse_recall_top_k,
            .lightning_indexer_dim = base.lightning_indexer_dim,
            .lightning_indexer_heads = base.lightning_indexer_heads,
            .moe_num_experts = base.moe_num_experts,
            .moe_top_k = base.moe_top_k,
            .moe_num_shared_experts = base.moe_num_shared_experts,
            .moe_intermediate_size = base.moe_intermediate_size,
            .moe_norm_topk_prob = base.moe_norm_topk_prob,
        };
        for (chunk_sizes_in, 0..) |c, i| {
            cfg.chunk_sizes[i] = c;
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

    /// True iff top-level coarse encoder `enc[L]` uses Asymmetric Coarse MoE (ADR-0008).
    pub fn hasCoarseMoE(self: *const PhotonConfig) bool {
        return self.moe_num_experts > 0;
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

        if (self.n_layers == 0) return error.InvalidLayerCount;

        // Validate attention head configuration on stack hidden dim `D`.
        // Explicitly exempt `d_0_enc` per PHOTON_SPEC §3.2 (no self-attention at level 0).
        if (self.n_heads == 0 or self.n_kv_heads == 0 or self.head_dim < 2) {
            return error.InvalidHeadConfig;
        }
        if (self.head_dim % 2 != 0) return error.InvalidHeadConfig;
        if (self.n_heads % self.n_kv_heads != 0) return error.InvalidHeadConfig;
        const attn_dim = std.math.mul(usize, self.n_heads, self.head_dim) catch return error.InvalidHeadConfig;
        if (attn_dim != self.d_model) return error.InvalidHeadConfig;

        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) {
            return error.InvalidHyperparameter;
        }
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0.0) {
            return error.InvalidHyperparameter;
        }
        if (self.top_encoder_loops == 0) {
            return error.InvalidHyperparameter;
        }
        if (self.mtp_num_heads > MAX_MTP_HEADS) {
            return error.InvalidHyperparameter;
        }
        if (self.sparse_recall_top_k > MAX_SPARSE_RECALL_K) {
            return error.InvalidHyperparameter;
        }
        if (self.sparse_recall_top_k > 0 and self.local_swa_window == 0) {
            return error.InvalidHyperparameter;
        }
        if (self.lightning_indexer_dim == 0) {
            if (self.lightning_indexer_heads != 0) return error.InvalidHyperparameter;
        } else {
            if (self.local_swa_window == 0) return error.InvalidHyperparameter;
            if (self.lightning_indexer_dim > MAX_LIGHTNING_INDEXER_DIM) return error.InvalidHyperparameter;
            if (self.lightning_indexer_heads == 0 or self.lightning_indexer_heads > MAX_LIGHTNING_INDEXER_HEADS) {
                return error.InvalidHyperparameter;
            }
            if (self.lightning_indexer_dim % self.lightning_indexer_heads != 0) {
                return error.InvalidHyperparameter;
            }
        }
        if (self.moe_num_experts == 0) {
            if (self.moe_top_k != 0 or self.moe_num_shared_experts != 0 or self.moe_intermediate_size != 0 or self.moe_norm_topk_prob) {
                return error.InvalidHyperparameter;
            }
        } else {
            if (self.moe_num_experts > MAX_MOE_EXPERTS) return error.InvalidHyperparameter;
            if (self.moe_top_k == 0 or self.moe_top_k > self.moe_num_experts or self.moe_top_k > MAX_MOE_TOP_K) {
                return error.InvalidHyperparameter;
            }
            if (self.moe_num_shared_experts > MAX_MOE_SHARED_EXPERTS) return error.InvalidHyperparameter;
            if (self.moe_intermediate_size == 0) return error.InvalidHyperparameter;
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

    // --- Tiny deterministic test configurations T1..T5 (PHOTON_SPEC §8.3) ---

    /// T1 (`tiny-L1`): L=1, C=[4], R=[2], exact params = 48,032.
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
        }) catch unreachable;
    }

    /// T2 (`tiny-L2-uniform`): L=2, C=[4,4], R=[2,2], exact params = 95,680.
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
        }) catch unreachable;
    }

    /// T3 (`tiny-L2-nonuniform`): L=2, C=[2,3], R=[2,1], exact params = 94,080.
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
        }) catch unreachable;
    }

    /// T4 (`tiny-L3-nonuniform`): L=3, C=[2,3,2], R=[2,2,2], GQA (n_kv=2 < n_h=4), exact params = 72,704.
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
        }) catch unreachable;
    }

    /// T5 (`tiny-L2-exact-rec`): L=2, C=[2,2], R=[2,2], exact params = 13,376.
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
        }) catch unreachable;
    }
};
