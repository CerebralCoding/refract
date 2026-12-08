const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const autograd = @import("autograd.zig");

const HostTensor = core.HostTensor;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const StackConfig = autograd.StackConfig;
const ParamGradSlice = autograd.ParamGradSlice;
const Error = photon.Error;

/// Configuration for the matched-parameter Vanilla LLaMA-style causal Transformer baseline
/// (identical RMSNorm, half-split RoPE, causal MHA/GQA SDPA, SwiGLU FFN, untied embed/LM head).
pub const VanillaConfig = struct {
    vocab_size: usize,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_layers: usize,
    rope_theta: f32 = 10000.0,
    norm_eps: f32 = 1e-5,

    pub fn validate(self: *const VanillaConfig) photon.PhotonError!void {
        if (self.vocab_size == 0) return error.InvalidVocabSize;
        if (self.d_model == 0 or self.d_ff == 0) return error.InvalidDimension;
        if (self.n_layers == 0) return error.InvalidLayerCount;
        if (self.n_heads == 0 or self.n_kv_heads == 0 or self.head_dim < 2) return error.InvalidHeadConfig;
        if (self.head_dim % 2 != 0) return error.InvalidHeadConfig;
        if (self.n_heads % self.n_kv_heads != 0) return error.InvalidHeadConfig;
        const attn_dim = std.math.mul(usize, self.n_heads, self.head_dim) catch return error.InvalidHeadConfig;
        if (attn_dim != self.d_model) return error.InvalidHeadConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidHyperparameter;
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0.0) return error.InvalidHyperparameter;
    }

    pub fn stackConfig(self: *const VanillaConfig) StackConfig {
        return .{
            .d_model = self.d_model,
            .d_ff = self.d_ff,
            .n_heads = self.n_heads,
            .n_kv_heads = self.n_kv_heads,
            .head_dim = self.head_dim,
            .n_layers = self.n_layers,
            .rope_theta = self.rope_theta,
            .norm_eps = self.norm_eps,
        };
    }

    /// Exact closed-form parameter count for verification against matched PHOTON configs.
    pub fn expectedParams(self: *const VanillaConfig) u64 {
        const v: u64 = @intCast(self.vocab_size);
        const d: u64 = @intCast(self.d_model);
        const ff: u64 = @intCast(self.d_ff);
        const q_dim: u64 = @intCast(self.n_heads * self.head_dim);
        const kv_dim: u64 = @intCast(self.n_kv_heads * self.head_dim);
        const n: u64 = @intCast(self.n_layers);

        const embed_and_head = 2 * v * d;
        const per_layer = 2 * d * q_dim + 2 * d * kv_dim + 3 * d * ff + 2 * d;
        return embed_and_head + n * per_layer + d;
    }
};

fn allocLayerZeroed(allocator: std.mem.Allocator, cfg: *const VanillaConfig) Error!TransformerLayerWeights {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;

    var attn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
    errdefer attn_norm.deinit();
    var w_q = try HostTensor.allocZeroed(allocator, .f32, &.{ q_dim, d });
    errdefer w_q.deinit();
    var w_k = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, d });
    errdefer w_k.deinit();
    var w_v = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, d });
    errdefer w_v.deinit();
    var w_o = try HostTensor.allocZeroed(allocator, .f32, &.{ d, q_dim });
    errdefer w_o.deinit();
    var ffn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
    errdefer ffn_norm.deinit();
    var w_gate = try HostTensor.allocZeroed(allocator, .f32, &.{ ff, d });
    errdefer w_gate.deinit();
    var w_up = try HostTensor.allocZeroed(allocator, .f32, &.{ ff, d });
    errdefer w_up.deinit();
    var w_down = try HostTensor.allocZeroed(allocator, .f32, &.{ d, ff });
    errdefer w_down.deinit();

    return .{
        .attn_norm = attn_norm,
        .w_q = w_q,
        .w_k = w_k,
        .w_v = w_v,
        .w_o = w_o,
        .ffn_norm = ffn_norm,
        .w_gate = w_gate,
        .w_up = w_up,
        .w_down = w_down,
    };
}

/// Owned FP32 weights (or gradient storage) for the matched Vanilla Transformer baseline.
pub const VanillaWeights = struct {
    allocator: std.mem.Allocator,
    config: VanillaConfig,
    token_embed: HostTensor, // [V, D] (untied)
    layers: []TransformerLayerWeights, // length n_layers
    final_norm: HostTensor, // [D]
    lm_head: HostTensor, // [V, D] (untied)

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: VanillaConfig) Error!VanillaWeights {
        try cfg.validate();

        var token_embed = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d_model });
        errdefer token_embed.deinit();

        const layers = try allocator.alloc(TransformerLayerWeights, cfg.n_layers);
        var init_cnt: usize = 0;
        errdefer {
            for (layers[0..init_cnt]) |*l| l.deinit();
            allocator.free(layers);
        }
        for (layers) |*l| {
            l.* = try allocLayerZeroed(allocator, &cfg);
            init_cnt += 1;
        }

        var final_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
        errdefer final_norm.deinit();

        var lm_head = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d_model });
        errdefer lm_head.deinit();

        return .{
            .allocator = allocator,
            .config = cfg,
            .token_embed = token_embed,
            .layers = layers,
            .final_norm = final_norm,
            .lm_head = lm_head,
        };
    }

    pub fn deinit(self: *VanillaWeights) void {
        self.token_embed.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.final_norm.deinit();
        self.lm_head.deinit();
    }

    pub fn totalParams(self: *const VanillaWeights) u64 {
        var sum: u64 = @intCast(self.token_embed.desc.numel() catch unreachable);
        sum += @intCast(self.final_norm.desc.numel() catch unreachable);
        sum += @intCast(self.lm_head.desc.numel() catch unreachable);
        for (self.layers) |*l| sum += l.totalParams();
        return sum;
    }
};

pub const VanillaLossResult = struct {
    /// Mean next-token negative log-likelihood over targets `t[1..T-1]` given `t[0..T-2]`.
    token_nll: f32,
    /// Strictly `exp(token_nll)`.
    perplexity: f32,
    /// Number of valid token prediction targets (`T - 1`).
    valid_token_targets: usize,
};

pub fn collectVanillaParamGrads(
    allocator: std.mem.Allocator,
    weights: *VanillaWeights,
    grads: *VanillaWeights,
) Error![]ParamGradSlice {
    var list: std.ArrayList(ParamGradSlice) = .empty;
    errdefer list.deinit(allocator);

    try list.append(allocator, .{
        .param = try weights.token_embed.asSliceMut(f32),
        .grad = try grads.token_embed.asSliceMut(f32),
        .decay = true,
        .name = "token_embed",
    });
    try autograd.appendStackParamGradSlices(
        allocator,
        &list,
        weights.layers,
        &weights.final_norm,
        grads.layers,
        &grads.final_norm,
        "vanilla",
    );
    try list.append(allocator, .{
        .param = try weights.lm_head.asSliceMut(f32),
        .grad = try grads.lm_head.asSliceMut(f32),
        .decay = true,
        .name = "lm_head",
    });

    return list.toOwnedSlice(allocator);
}

/// Forward pass over `input_tokens` of length `S` producing next-token logits `[S, V]`
/// where `logits[i]` predicts the token immediately following `input_tokens[0..i]`.
pub fn vanillaForwardLogits(
    allocator: std.mem.Allocator,
    weights: *const VanillaWeights,
    input_tokens: []const u32,
    logits_out: []f32,
) Error!void {
    const cfg = &weights.config;
    const seq_len = input_tokens.len;
    std.debug.assert(logits_out.len == seq_len * cfg.vocab_size);
    if (seq_len == 0) return;

    const emb = try allocator.alloc(f32, seq_len * cfg.d_model);
    defer allocator.free(emb);
    const hidden = try allocator.alloc(f32, seq_len * cfg.d_model);
    defer allocator.free(hidden);

    try photon.ops.embedLookup(
        input_tokens,
        try weights.token_embed.asSliceConst(f32),
        cfg.vocab_size,
        cfg.d_model,
        emb,
    );

    var cache = try autograd.transformerStackForwardCached(
        allocator,
        cfg.stackConfig(),
        weights.layers,
        &weights.final_norm,
        emb,
        seq_len,
        0,
        hidden,
    );
    cache.deinit();

    autograd.linearForward(
        hidden,
        try weights.lm_head.asSliceConst(f32),
        null,
        seq_len,
        cfg.d_model,
        cfg.vocab_size,
        logits_out,
    );
}

/// Evaluates exact token NLL and PPL on `tokens[0..T-1]` predicting `tokens[1..T-1]`
/// given strict prefixes `tokens[0..p-1]` — apples-to-apples identical targets to PHOTON Convention P.
pub fn vanillaEvalLoss(
    allocator: std.mem.Allocator,
    weights: *const VanillaWeights,
    tokens: []const u32,
) Error!VanillaLossResult {
    const cfg = &weights.config;
    try cfg.validate();
    if (tokens.len < 2) return error.InsufficientTokensForLoss;

    const num_targets = tokens.len - 1;
    const logits = try allocator.alloc(f32, num_targets * cfg.vocab_size);
    defer allocator.free(logits);

    try vanillaForwardLogits(allocator, weights, tokens[0..num_targets], logits);

    var nll_sum: f32 = 0.0;
    for (0..num_targets) |i| {
        const target = tokens[i + 1];
        if (target >= cfg.vocab_size) return error.TokenIdOutOfRange;
        const row = logits[i * cfg.vocab_size ..][0..cfg.vocab_size];

        var max_val: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > max_val) max_val = v;
        }
        var sum_exp: f32 = 0.0;
        for (row) |v| {
            sum_exp += @exp(v - max_val);
        }
        nll_sum += (max_val + @log(sum_exp)) - row[target];
    }

    const token_nll = nll_sum / @as(f32, @floatFromInt(num_targets));
    return .{
        .token_nll = token_nll,
        .perplexity = @exp(token_nll),
        .valid_token_targets = num_targets,
    };
}

/// Complete FP32 forward + exact reverse-mode backward pass for the matched Vanilla Transformer.
/// Evaluates `tokens[0..T-2] -> tokens[1..T-1]` (exact same `T-1` targets as PHOTON) and
/// accumulates `loss_scale * d(token_nll)/dtheta` into `grads`.
pub fn vanillaForwardBackward(
    allocator: std.mem.Allocator,
    weights: *const VanillaWeights,
    grads: *VanillaWeights,
    tokens: []const u32,
    loss_scale: f32,
) Error!VanillaLossResult {
    const cfg = &weights.config;
    try cfg.validate();
    if (tokens.len < 2) return error.InsufficientTokensForLoss;

    const num_targets = tokens.len - 1;
    const vocab_size = cfg.vocab_size;
    const d_model = cfg.d_model;
    const input_tokens = tokens[0..num_targets];

    // Check targets upfront so errors happen before gradient mutation.
    for (tokens) |tok| {
        if (tok >= vocab_size) return error.TokenIdOutOfRange;
    }

    const emb = try allocator.alloc(f32, num_targets * d_model);
    defer allocator.free(emb);
    const hidden = try allocator.alloc(f32, num_targets * d_model);
    defer allocator.free(hidden);
    const logits = try allocator.alloc(f32, num_targets * vocab_size);
    defer allocator.free(logits);

    try photon.ops.embedLookup(
        input_tokens,
        try weights.token_embed.asSliceConst(f32),
        vocab_size,
        d_model,
        emb,
    );

    var cache = try autograd.transformerStackForwardCached(
        allocator,
        cfg.stackConfig(),
        weights.layers,
        &weights.final_norm,
        emb,
        num_targets,
        0,
        hidden,
    );
    defer cache.deinit();

    autograd.linearForward(
        hidden,
        try weights.lm_head.asSliceConst(f32),
        null,
        num_targets,
        d_model,
        vocab_size,
        logits,
    );

    const d_logits = try allocator.alloc(f32, num_targets * vocab_size);
    defer allocator.free(d_logits);

    const inv_num_targets: f32 = 1.0 / @as(f32, @floatFromInt(num_targets));
    const grad_scale: f32 = loss_scale * inv_num_targets;
    var nll_sum: f32 = 0.0;

    for (0..num_targets) |i| {
        const target = tokens[i + 1];
        const row = logits[i * vocab_size ..][0..vocab_size];
        const d_row = d_logits[i * vocab_size ..][0..vocab_size];

        var max_val: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > max_val) max_val = v;
        }
        var sum_exp: f32 = 0.0;
        for (0..vocab_size) |v| {
            const e = @exp(row[v] - max_val);
            d_row[v] = e;
            sum_exp += e;
        }
        nll_sum += (max_val + @log(sum_exp)) - row[target];

        const inv_sum = 1.0 / sum_exp;
        for (0..vocab_size) |v| {
            const prob = d_row[v] * inv_sum;
            d_row[v] = (prob - @as(f32, if (v == target) 1.0 else 0.0)) * grad_scale;
        }
    }

    const d_hidden = try allocator.alloc(f32, num_targets * d_model);
    defer allocator.free(d_hidden);
    @memset(d_hidden, 0.0);

    autograd.linearBackward(
        hidden,
        try weights.lm_head.asSliceConst(f32),
        d_logits,
        num_targets,
        d_model,
        vocab_size,
        d_hidden,
        try grads.lm_head.asSliceMut(f32),
        null,
    );

    const d_emb = try allocator.alloc(f32, num_targets * d_model);
    defer allocator.free(d_emb);
    @memset(d_emb, 0.0);

    try autograd.transformerStackBackward(
        allocator,
        cfg.stackConfig(),
        weights.layers,
        &weights.final_norm,
        grads.layers,
        &grads.final_norm,
        &cache,
        d_hidden,
        d_emb,
    );

    const g_emb = try grads.token_embed.asSliceMut(f32);
    for (input_tokens, 0..) |tok, p| {
        const dst = g_emb[@as(usize, tok) * d_model ..][0..d_model];
        const src = d_emb[p * d_model ..][0..d_model];
        for (0..d_model) |k| dst[k] += src[k];
    }

    const token_nll = nll_sum * inv_num_targets;
    return .{
        .token_nll = token_nll,
        .perplexity = @exp(token_nll),
        .valid_token_targets = num_targets,
    };
}

/// Deterministic autoregressive generation for the Vanilla Transformer baseline.
/// Returns newly emitted token IDs (caller owns returned slice).
pub fn vanillaGenerate(
    allocator: std.mem.Allocator,
    weights: *const VanillaWeights,
    prompt: []const u32,
    max_new_tokens: usize,
    sampling_cfg: generation.SamplingConfig,
    eos_token_id: ?u32,
) (Error || generation.SamplerError)![]u32 {
    if (prompt.len == 0) return error.InsufficientTokensForLoss;

    var sampler = try generation.Sampler.init(sampling_cfg);
    var context: std.ArrayList(u32) = .empty;
    defer context.deinit(allocator);
    try context.ensureTotalCapacity(allocator, prompt.len + max_new_tokens);
    try context.appendSlice(allocator, prompt);

    var emitted: std.ArrayList(u32) = .empty;
    errdefer emitted.deinit(allocator);
    try emitted.ensureTotalCapacity(allocator, max_new_tokens);

    const vocab_size = weights.config.vocab_size;

    for (0..max_new_tokens) |_| {
        const cur_len = context.items.len;
        const logits = try allocator.alloc(f32, cur_len * vocab_size);
        defer allocator.free(logits);

        try vanillaForwardLogits(allocator, weights, context.items, logits);
        const last_logits = logits[(cur_len - 1) * vocab_size ..][0..vocab_size];

        const next_tok = try sampler.sample(allocator, last_logits);
        try emitted.append(allocator, next_tok);
        if (eos_token_id) |eos| {
            if (next_tok == eos) break;
        }
        try context.append(allocator, next_tok);
    }

    return emitted.toOwnedSlice(allocator);
}
