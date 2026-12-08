const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const forward_mod = @import("forward.zig");

const PhotonConfig = config_mod.PhotonConfig;
const Error = config_mod.Error;
const MAX_LEVELS = config_mod.MAX_LEVELS;
const PhotonWeights = weights_mod.PhotonWeights;
const ForwardOutput = forward_mod.ForwardOutput;

pub const RecLossMode = enum(u8) {
    cosine = 0,
    jepa_smooth_l1 = 1,

    pub fn parse(text: []const u8) ?RecLossMode {
        if (std.mem.eql(u8, text, "cosine")) return .cosine;
        if (std.mem.eql(u8, text, "jepa-smooth-l1")) return .jepa_smooth_l1;
        return null;
    }

    pub fn name(self: RecLossMode) []const u8 {
        return switch (self) {
            .cosine => "cosine",
            .jepa_smooth_l1 => "jepa-smooth-l1",
        };
    }
};

pub const LossConfig = struct {
    /// Weight `alpha >= 0` on recursive consistency loss `L_rec` (`total_loss = token_nll + alpha * rec_loss`).
    alpha: f32 = 0.0,
    /// Denominator floor `eps` in FP32 cosine distance (PHOTON_SPEC §7.1 default `1e-8`).
    rec_eps: f32 = 1e-8,
    /// Optional inclusion of level-1 token embeddings in `L_rec` (requires `D_0_enc == D_0_dec`).
    rec_loss_include_token_level: bool = false,
    /// Stop-gradient on encoder targets `X^(l-1)` in `L_rec` (explicitly tracked in loss result).
    stop_grad_target: bool = true,
    /// Recursive consistency loss formulation (default `.cosine` = canonical ACL 2026 PHOTON;
    /// `.jepa_smooth_l1` = norm-aware cosine + Smooth-L1 against EMA/stop-grad encoder state, ADR-0003).
    rec_loss_mode: RecLossMode = .cosine,
    /// Weight on cosine distance term in `.jepa_smooth_l1` mode.
    rec_cos_weight: f32 = 1.0,
    /// Weight on mean elementwise Smooth-L1 term in `.jepa_smooth_l1` mode.
    rec_l1_weight: f32 = 1.0,
    /// Transition threshold `beta > 0` for Smooth-L1 (`0.5 * e^2 / beta` if `|e| < beta`, `|e| - 0.5 * beta` otherwise).
    rec_smooth_l1_beta: f32 = 1.0,
    /// EMA decay for JEPA target lower encoder (`0.0` disables EMA and uses instant stop-grad encoder state).
    rec_ema_decay: f32 = 0.996,
};

pub const LossResult = struct {
    /// Mean next-token negative log-likelihood over valid target positions `1 .. T_valid - 1`.
    token_nll: f32,
    /// Strictly `exp(token_nll)` — NEVER contaminated by `alpha * rec_loss` (PHOTON_SPEC §7.1, TV-09).
    perplexity: f32,
    /// Mean cosine-distance recursive consistency loss `L_rec` over active levels & valid complete chunks.
    rec_loss: f32,
    /// Combined training objective `token_nll + alpha * rec_loss`.
    total_loss: f32,
    /// Number of valid token prediction targets (`T_valid - 1`).
    valid_token_targets: usize,
    /// Per-level cosine distance mean (0-based `lvl = l - 1`; `0.0` when inactive or 0 valid chunks).
    per_level_rec_loss: [MAX_LEVELS]f32,
    /// Number of fully valid level-`(l-1)` units averaged at each level `lvl = l - 1`.
    per_level_valid_chunks: [MAX_LEVELS]usize,
    /// Records whether encoder targets `X^(l-1)` are treated as stop-gradient constants.
    stop_grad_target: bool,
};

/// FP32 cosine distance `1 - <pred, target> / max(||pred||_2 * ||target||_2, eps)` (PHOTON_SPEC §7.1 Eq. 1).
pub fn cosineDistance(pred: []const f32, target: []const f32, eps: f32) f32 {
    std.debug.assert(pred.len == target.len and pred.len > 0);
    var dot: f32 = 0.0;
    var norm_p_sq: f32 = 0.0;
    var norm_t_sq: f32 = 0.0;
    for (0..pred.len) |d| {
        const p = pred[d];
        const t = target[d];
        dot += p * t;
        norm_p_sq += p * p;
        norm_t_sq += t * t;
    }
    const denom = @max(@sqrt(norm_p_sq) * @sqrt(norm_t_sq), eps);
    return 1.0 - (dot / denom);
}

/// Mean elementwise Smooth-L1 (Huber) distance between `pred` and `target` with threshold `beta > 0`.
pub fn smoothL1Mean(pred: []const f32, target: []const f32, beta: f32) f32 {
    std.debug.assert(pred.len == target.len and pred.len > 0 and beta > 0.0);
    var sum: f32 = 0.0;
    const half_beta = 0.5 * beta;
    const inv_beta = 1.0 / beta;
    for (0..pred.len) |d| {
        const abs_e = @abs(pred[d] - target[d]);
        if (abs_e < beta) {
            sum += 0.5 * abs_e * abs_e * inv_beta;
        } else {
            sum += abs_e - half_beta;
        }
    }
    return sum / @as(f32, @floatFromInt(pred.len));
}

/// Evaluates the configured per-unit `L_rec` distance (`cosine` or norm-aware `jepa_smooth_l1`, ADR-0003).
pub fn recUnitLoss(pred: []const f32, target: []const f32, loss_cfg: LossConfig) f32 {
    return switch (loss_cfg.rec_loss_mode) {
        .cosine => cosineDistance(pred, target, loss_cfg.rec_eps),
        .jepa_smooth_l1 => loss_cfg.rec_cos_weight * cosineDistance(pred, target, loss_cfg.rec_eps) +
            loss_cfg.rec_l1_weight * smoothL1Mean(pred, target, loss_cfg.rec_smooth_l1_beta),
    };
}

/// Computes `d(cosineDistance(pred, sg(target))) / d(pred)` into `grad_pred`
/// (with `d/d(target) = 0` under stop-gradient targets).
pub fn cosineDistanceGradPredStopGradTarget(
    pred: []const f32,
    target: []const f32,
    eps: f32,
    grad_pred: []f32,
) void {
    std.debug.assert(pred.len == target.len and pred.len == grad_pred.len and pred.len > 0);
    var dot: f32 = 0.0;
    var norm_p_sq: f32 = 0.0;
    var norm_t_sq: f32 = 0.0;
    for (0..pred.len) |d| {
        const p = pred[d];
        const t = target[d];
        dot += p * t;
        norm_p_sq += p * p;
        norm_t_sq += t * t;
    }
    const norm_p = @sqrt(norm_p_sq);
    const norm_t = @sqrt(norm_t_sq);
    const prod = norm_p * norm_t;
    if (prod <= eps or norm_p_sq == 0.0) {
        for (0..pred.len) |d| {
            grad_pred[d] = -target[d] / eps;
        }
        return;
    }
    const inv_prod = 1.0 / prod;
    const dot_over_norm_p_sq = dot / norm_p_sq;
    for (0..pred.len) |d| {
        grad_pred[d] = -inv_prod * (target[d] - dot_over_norm_p_sq * pred[d]);
    }
}

/// Computes PHOTON training loss (`L_token`, `PPL`, `L_rec`, `L_total`) from a forward pass
/// with captured trace (PHOTON_SPEC §7.1).
/// Strictly enforces:
/// - Right-padding only (`error.UnsupportedLeftPadding` on left-padding).
/// - Minimum 2 valid tokens (`error.InsufficientTokensForLoss` on `T_valid < 2`).
/// - Perplexity computed strictly from token NLL alone.
/// - `L_rec` averaged only over fully valid chunks so it is strictly right-padding invariant.
pub fn computeLossFromOutput(
    cfg: *const PhotonConfig,
    output: *const ForwardOutput,
    tokens: []const u32,
    valid_mask: ?[]const bool,
    loss_cfg: LossConfig,
) Error!LossResult {
    try cfg.validate();

    if (!std.math.isFinite(loss_cfg.alpha) or loss_cfg.alpha < 0.0) {
        return error.InvalidLossWeight;
    }
    if (!std.math.isFinite(loss_cfg.rec_eps) or loss_cfg.rec_eps <= 0.0) {
        return error.InvalidHyperparameter;
    }
    if (!std.math.isFinite(loss_cfg.rec_smooth_l1_beta) or loss_cfg.rec_smooth_l1_beta <= 0.0 or
        !std.math.isFinite(loss_cfg.rec_cos_weight) or loss_cfg.rec_cos_weight < 0.0 or
        !std.math.isFinite(loss_cfg.rec_l1_weight) or loss_cfg.rec_l1_weight < 0.0)
    {
        return error.InvalidHyperparameter;
    }
    if (loss_cfg.rec_loss_include_token_level and cfg.d_0_enc != cfg.d0Dec()) {
        return error.IncompatibleRecLossDims;
    }

    const valid_len = try forward_mod.validateRightPaddingMask(tokens.len, valid_mask);
    if (valid_len < 2) {
        return error.InsufficientTokensForLoss;
    }

    const vocab_size = cfg.vocab_size;
    const logits_slice = try output.logits.asSliceConst(f32);
    if (logits_slice.len != tokens.len * vocab_size) {
        return error.ElementCountMismatch;
    }

    // 1. Token NLL over valid positions p = 1 .. valid_len - 1 (Convention P).
    var nll_sum: f32 = 0.0;
    const num_targets = valid_len - 1;
    for (1..valid_len) |p| {
        const target = tokens[p];
        if (target >= vocab_size) return error.TokenIdOutOfRange;

        const row = logits_slice[p * vocab_size .. (p + 1) * vocab_size];
        var max_val: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > max_val) max_val = v;
        }
        var sum_exp: f32 = 0.0;
        for (row) |v| {
            sum_exp += @exp(v - max_val);
        }
        const log_sum_exp = max_val + @log(sum_exp);
        nll_sum += log_sum_exp - row[target];
    }

    const token_nll = nll_sum / @as(f32, @floatFromInt(num_targets));
    const perplexity = @exp(token_nll);

    // 2. Recursive consistency loss L_rec (PHOTON_SPEC §7.1 Eq. 1).
    var per_level_rec: [MAX_LEVELS]f32 = @splat(0.0);
    var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
    var rec_loss: f32 = 0.0;

    if (output.trace) |*tr| {
        const start_lvl: usize = if (loss_cfg.rec_loss_include_token_level) 0 else 1;
        var active_levels_with_data: usize = 0;
        var rec_level_sum: f32 = 0.0;

        for (start_lvl..cfg.num_levels) |lvl| {
            // Level l = lvl + 1 compares X_hat^(l-1) against X^(l-1).
            // Number of fully valid level-(l-1) units under right-padding: floor(valid_len / C_{\le l-1}).
            const unit_stride = try cfg.cumStride(lvl);
            const num_valid_units = valid_len / unit_stride;
            per_level_chunks[lvl] = num_valid_units;

            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_all = try tr.levels[lvl].dec_reconstructions.asSliceConst(f32);
            const tgt_all: []const f32 = if (lvl == 0)
                try tr.enc_token_inputs.asSliceConst(f32)
            else
                try tr.levels[lvl - 1].enc_states.asSliceConst(f32);

            std.debug.assert(pred_all.len >= num_valid_units * d);
            std.debug.assert(tgt_all.len >= num_valid_units * d);

            var dist_sum: f32 = 0.0;
            for (0..num_valid_units) |k| {
                const pred_k = pred_all[k * d .. (k + 1) * d];
                const tgt_k = tgt_all[k * d .. (k + 1) * d];
                dist_sum += recUnitLoss(pred_k, tgt_k, loss_cfg);
            }
            const lvl_mean = dist_sum / @as(f32, @floatFromInt(num_valid_units));
            per_level_rec[lvl] = lvl_mean;
            rec_level_sum += lvl_mean;
            active_levels_with_data += 1;
        }

        if (active_levels_with_data > 0) {
            rec_loss = rec_level_sum / @as(f32, @floatFromInt(active_levels_with_data));
        }
    }

    const total_loss = token_nll + loss_cfg.alpha * rec_loss;

    return .{
        .token_nll = token_nll,
        .perplexity = perplexity,
        .rec_loss = rec_loss,
        .total_loss = total_loss,
        .valid_token_targets = num_targets,
        .per_level_rec_loss = per_level_rec,
        .per_level_valid_chunks = per_level_chunks,
        .stop_grad_target = loss_cfg.stop_grad_target,
    };
}

/// Convenience helper executing forward pass (with trace) and computing PHOTON loss.
pub fn computeLoss(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    tokens: []const u32,
    valid_mask: ?[]const bool,
    loss_cfg: LossConfig,
) Error!LossResult {
    // Eagerly validate mask and token count before running forward.
    const valid_len = try forward_mod.validateRightPaddingMask(tokens.len, valid_mask);
    if (valid_len < 2) {
        return error.InsufficientTokensForLoss;
    }

    var out = try forward_mod.forward(allocator, weights, tokens, .{
        .valid_mask = valid_mask,
        .capture_trace = true,
    });
    defer out.deinit();

    return computeLossFromOutput(&weights.config, &out, tokens, valid_mask, loss_cfg);
}
