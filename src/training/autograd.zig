const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");

const HostTensor = core.HostTensor;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const TransformerStackWeights = photon.TransformerStackWeights;
const ChunkerWeights = photon.ChunkerWeights;
const ConverterWeights = photon.ConverterWeights;
const LossConfig = photon.LossConfig;
const LossResult = photon.LossResult;
const MAX_LEVELS = photon.MAX_LEVELS;
const Error = photon.Error;

/// Shared LLaMA-style causal Transformer stack configuration used by both PHOTON stacks
/// and the matched Vanilla Transformer baseline.
pub const StackConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_layers: usize,
    rope_theta: f32 = 10000.0,
    norm_eps: f32 = 1e-5,
    has_qkv_bias: bool = false,
    has_qk_norm: bool = false,
    nope_mask: u64 = 0,
    rope_stride: f32 = 1.0,
    has_attn_output_gate: bool = false,
    rotary_dim: usize = 0,
    has_gdn_layers: bool = false,
    gdn_mask: u64 = 0,
    linear_num_key_heads: usize = 0,
    linear_num_value_heads: usize = 0,
    linear_key_head_dim: usize = 128,
    linear_value_head_dim: usize = 128,
    linear_conv_kernel_dim: usize = 4,

    pub fn layerUsesRope(self: StackConfig, li: usize) bool {
        if (li >= 64) return true;
        return (self.nope_mask & (@as(u64, 1) << @intCast(li))) == 0;
    }

    pub fn layerIsGdn(self: StackConfig, li: usize) bool {
        if (!self.has_gdn_layers or li >= 64) return false;
        return (self.gdn_mask & (@as(u64, 1) << @intCast(li))) != 0;
    }

    pub fn effectiveRotaryDim(self: StackConfig) usize {
        return if (self.rotary_dim == 0) self.head_dim else self.rotary_dim;
    }

    pub fn usesPartialRope(self: StackConfig) bool {
        return self.effectiveRotaryDim() < self.head_dim;
    }

    pub fn qProjOutDim(self: StackConfig) usize {
        const q_dim = self.n_heads * self.head_dim;
        return if (self.has_attn_output_gate) 2 * q_dim else q_dim;
    }

    pub fn gdnKeyDim(self: StackConfig) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    pub fn gdnValueDim(self: StackConfig) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    pub fn gdnConvDim(self: StackConfig) usize {
        return 2 * self.gdnKeyDim() + self.gdnValueDim();
    }

    pub fn hasAnyGdnLayer(self: StackConfig) bool {
        if (!self.has_gdn_layers or self.gdn_mask == 0) return false;
        for (0..self.n_layers) |li| {
            if (self.layerIsGdn(li)) return true;
        }
        return false;
    }

    pub fn hasAnyFullAttnLayer(self: StackConfig) bool {
        for (0..self.n_layers) |li| {
            if (!self.layerIsGdn(li)) return true;
        }
        return false;
    }

    pub fn fromPhoton(cfg: *const PhotonConfig) StackConfig {
        return .{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .n_layers = cfg.n_layers,
            .rope_theta = cfg.rope_theta,
            .norm_eps = cfg.norm_eps,
            .has_qkv_bias = cfg.has_qkv_bias,
            .has_qk_norm = cfg.has_qk_norm,
            .has_attn_output_gate = cfg.has_attn_output_gate,
            .rotary_dim = cfg.rotaryDim(),
            .has_gdn_layers = cfg.has_gdn_layers,
            .linear_num_key_heads = cfg.linear_num_key_heads,
            .linear_num_value_heads = cfg.linear_num_value_heads,
            .linear_key_head_dim = cfg.linear_key_head_dim,
            .linear_value_head_dim = cfg.linear_value_head_dim,
            .linear_conv_kernel_dim = cfg.linear_conv_kernel_dim,
        };
    }

    pub fn fromPhotonEncoder(cfg: *const PhotonConfig, lvl: usize) StackConfig {
        return .{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .n_layers = cfg.encLayersAt(lvl),
            .rope_theta = cfg.rope_theta,
            .norm_eps = cfg.norm_eps,
            .has_qkv_bias = cfg.has_qkv_bias,
            .has_qk_norm = cfg.has_qk_norm,
            .nope_mask = cfg.enc_nope_mask[lvl],
            .rope_stride = cfg.encRopeStrideAt(lvl),
            .has_attn_output_gate = cfg.has_attn_output_gate,
            .rotary_dim = cfg.rotaryDim(),
            .has_gdn_layers = cfg.has_gdn_layers,
            .gdn_mask = cfg.enc_gdn_mask[lvl],
            .linear_num_key_heads = cfg.linear_num_key_heads,
            .linear_num_value_heads = cfg.linear_num_value_heads,
            .linear_key_head_dim = cfg.linear_key_head_dim,
            .linear_value_head_dim = cfg.linear_value_head_dim,
            .linear_conv_kernel_dim = cfg.linear_conv_kernel_dim,
        };
    }

    pub fn fromPhotonDecoder(cfg: *const PhotonConfig, lvl: usize) StackConfig {
        return .{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .n_layers = cfg.decLayersAt(lvl),
            .rope_theta = cfg.rope_theta,
            .norm_eps = cfg.norm_eps,
            .has_qkv_bias = cfg.has_qkv_bias,
            .has_qk_norm = cfg.has_qk_norm,
            .nope_mask = cfg.dec_nope_mask[lvl],
            .rope_stride = 1.0,
            .has_attn_output_gate = cfg.has_attn_output_gate,
            .rotary_dim = cfg.rotaryDim(),
            .has_gdn_layers = cfg.has_gdn_layers,
            .gdn_mask = cfg.dec_gdn_mask[lvl],
            .linear_num_key_heads = cfg.linear_num_key_heads,
            .linear_num_value_heads = cfg.linear_num_value_heads,
            .linear_key_head_dim = cfg.linear_key_head_dim,
            .linear_value_head_dim = cfg.linear_value_head_dim,
            .linear_conv_kernel_dim = cfg.linear_conv_kernel_dim,
        };
    }
};

/// Reference to a single mutable FP32 parameter tensor and its corresponding gradient tensor,
/// plus whether decoupled AdamW weight decay should apply (2D matrices: true; norms/biases/latents: false).
pub const ParamGradSlice = struct {
    param: []f32,
    grad: []f32,
    decay: bool,
    name: []const u8,
};

// ---------------------------------------------------------------------------
// Primitive Forward + Backward Kernels (Exact FP32)
// ---------------------------------------------------------------------------

const VEC_LEN: usize = 8;
const VecF32 = @Vector(VEC_LEN, f32);

/// `out = x @ weight^T + bias`
/// `x`: `[rows, in_dim]`, `weight`: `[out_dim, in_dim]`, `bias`: optional `[out_dim]`, `out`: `[rows, out_dim]`.
pub fn linearForward(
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
    if (bias) |b| std.debug.assert(b.len == out_dim);

    const vec_end = in_dim - (in_dim % VEC_LEN);

    for (0..rows) |r| {
        const x_row = x[r * in_dim ..][0..in_dim];
        const out_row = out[r * out_dim ..][0..out_dim];
        for (0..out_dim) |o| {
            const w_row = weight[o * in_dim ..][0..in_dim];
            var v_acc: VecF32 = @splat(0.0);
            var k: usize = 0;
            while (k < vec_end) : (k += VEC_LEN) {
                const vx: VecF32 = x_row[k..][0..VEC_LEN].*;
                const vw: VecF32 = w_row[k..][0..VEC_LEN].*;
                v_acc = @mulAdd(VecF32, vx, vw, v_acc);
            }
            var acc: f32 = (if (bias) |b| b[o] else 0.0) + @reduce(.Add, v_acc);
            while (k < in_dim) : (k += 1) {
                acc += x_row[k] * w_row[k];
            }
            out_row[o] = acc;
        }
    }
}

/// Accumulating backward pass for `out = x @ weight^T + bias`:
/// - `dx[r, k] += sum_o d_out[r, o] * weight[o, k]`
/// - `d_weight[o, k] += sum_r d_out[r, o] * x[r, k]`
/// - `d_bias[o] += sum_r d_out[r, o]`
pub fn linearBackward(
    x: []const f32,
    weight: []const f32,
    d_out: []const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    dx: ?[]f32,
    d_weight: []f32,
    d_bias: ?[]f32,
) void {
    std.debug.assert(x.len == rows * in_dim);
    std.debug.assert(weight.len == out_dim * in_dim);
    std.debug.assert(d_out.len == rows * out_dim);
    std.debug.assert(d_weight.len == out_dim * in_dim);
    if (dx) |dx_s| std.debug.assert(dx_s.len == rows * in_dim);
    if (d_bias) |db_s| std.debug.assert(db_s.len == out_dim);

    const vec_end = in_dim - (in_dim % VEC_LEN);

    for (0..rows) |r| {
        const x_row = x[r * in_dim ..][0..in_dim];
        const dy_row = d_out[r * out_dim ..][0..out_dim];
        const dx_row = if (dx) |dx_s| dx_s[r * in_dim ..][0..in_dim] else null;

        for (0..out_dim) |o| {
            const g = dy_row[o];
            if (g == 0.0) continue;

            if (d_bias) |db_s| {
                db_s[o] += g;
            }

            const vg: VecF32 = @splat(g);
            const w_row = weight[o * in_dim ..][0..in_dim];
            const dw_row = d_weight[o * in_dim ..][0..in_dim];
            if (dx_row) |dx_r| {
                var k: usize = 0;
                while (k < vec_end) : (k += VEC_LEN) {
                    const vx: VecF32 = x_row[k..][0..VEC_LEN].*;
                    const vw: VecF32 = w_row[k..][0..VEC_LEN].*;
                    const vdx: VecF32 = dx_r[k..][0..VEC_LEN].*;
                    const vdw: VecF32 = dw_row[k..][0..VEC_LEN].*;
                    dx_r[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, vw, vdx);
                    dw_row[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, vx, vdw);
                }
                while (k < in_dim) : (k += 1) {
                    dx_r[k] += g * w_row[k];
                    dw_row[k] += g * x_row[k];
                }
            } else {
                var k: usize = 0;
                while (k < vec_end) : (k += VEC_LEN) {
                    const vx: VecF32 = x_row[k..][0..VEC_LEN].*;
                    const vdw: VecF32 = dw_row[k..][0..VEC_LEN].*;
                    dw_row[k..][0..VEC_LEN].* = @mulAdd(VecF32, vg, vx, vdw);
                }
                while (k < in_dim) : (k += 1) {
                    dw_row[k] += g * x_row[k];
                }
            }
        }
    }
}

/// Row-wise FP32 RMSNorm forward, optionally recording `inv_rms[r]` per row.
pub fn rmsNormRowsForward(
    x: []const f32,
    weight: []const f32,
    eps: f32,
    rows: usize,
    dim: usize,
    out: []f32,
    inv_rms_out: ?[]f32,
) void {
    std.debug.assert(x.len == rows * dim and out.len == rows * dim and weight.len == dim);
    if (inv_rms_out) |ir| std.debug.assert(ir.len == rows);
    const inv_dim: f32 = 1.0 / @as(f32, @floatFromInt(dim));

    for (0..rows) |r| {
        const x_row = x[r * dim ..][0..dim];
        const y_row = out[r * dim ..][0..dim];
        var sum_sq: f32 = 0.0;
        for (x_row) |v| {
            sum_sq += v * v;
        }
        const inv_rms: f32 = 1.0 / @sqrt(sum_sq * inv_dim + eps);
        if (inv_rms_out) |ir| ir[r] = inv_rms;
        for (0..dim) |i| {
            y_row[i] = x_row[i] * inv_rms * weight[i];
        }
    }
}

/// Accumulating backward pass for row-wise FP32 RMSNorm:
/// `y[i] = x[i] * inv_rms * weight[i]`.
pub fn rmsNormRowsBackward(
    x: []const f32,
    weight: []const f32,
    inv_rms_buf: []const f32,
    d_out: []const f32,
    rows: usize,
    dim: usize,
    dx_accum: []f32,
    d_weight_accum: []f32,
) void {
    std.debug.assert(x.len == rows * dim and d_out.len == rows * dim and dx_accum.len == rows * dim);
    std.debug.assert(weight.len == dim and d_weight_accum.len == dim and inv_rms_buf.len == rows);
    const inv_dim: f32 = 1.0 / @as(f32, @floatFromInt(dim));

    for (0..rows) |r| {
        const x_row = x[r * dim ..][0..dim];
        const dy_row = d_out[r * dim ..][0..dim];
        const dx_row = dx_accum[r * dim ..][0..dim];
        const inv_rms = inv_rms_buf[r];

        var dot_ux: f32 = 0.0;
        for (0..dim) |i| {
            const u = dy_row[i] * weight[i];
            dot_ux += u * x_row[i];
            d_weight_accum[i] += dy_row[i] * x_row[i] * inv_rms;
        }
        const coeff = (inv_rms * inv_rms * inv_rms) * dot_ux * inv_dim;
        for (0..dim) |i| {
            dx_row[i] += inv_rms * (dy_row[i] * weight[i]) - coeff * x_row[i];
        }
    }
}

fn computeRopeInvFreq(head_dim: usize, rope_theta: f32, inv_freq: []f32) void {
    const half = head_dim / 2;
    const inv_head_dim: f32 = 1.0 / @as(f32, @floatFromInt(head_dim));
    for (0..half) |i| {
        const exponent: f32 = @as(f32, @floatFromInt(2 * i)) * inv_head_dim;
        inv_freq[i] = 1.0 / std.math.pow(f32, rope_theta, exponent);
    }
}

/// Forward half-split LLaMA RoPE in-place with Nyquist-clamped stride support (`rope_stride == 1.0` == standard).
pub fn applyRopeForwardInPlaceStride(
    buf: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    rope_stride: f32,
) void {
    if (rope_stride <= 1.0) {
        applyRopeForwardInPlace(buf, seq_len, n_heads, head_dim, pos_offset, rope_theta);
        return;
    }
    const scaling = photon.RopeScaling{ .kind = .nyquist_stride, .factor = rope_stride };
    photon.ops.applyRopeScaledInPlace(buf, seq_len, n_heads, head_dim, pos_offset, rope_theta, scaling);
}

/// Exact inverse/transpose half-split LLaMA RoPE in-place with Nyquist-clamped stride support.
pub fn applyRopeBackwardInPlaceStride(
    buf: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    rope_stride: f32,
) void {
    if (rope_stride <= 1.0) {
        applyRopeBackwardInPlace(buf, seq_len, n_heads, head_dim, pos_offset, rope_theta);
        return;
    }
    std.debug.assert(head_dim % 2 == 0);
    std.debug.assert(buf.len == seq_len * n_heads * head_dim);
    if (seq_len == 0) return;

    const half = head_dim / 2;
    const scaling = photon.RopeScaling{ .kind = .nyquist_stride, .factor = rope_stride };
    for (0..seq_len) |s| {
        const pos_f: f32 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half) |i| {
                const inv_f = photon.ops.ropeInvFreqAt(i, head_dim, rope_theta, scaling);
                const angle = pos_f * inv_f;
                const cos_a = @cos(angle);
                const sin_a = @sin(angle);

                const g0 = buf[base + i];
                const g1 = buf[base + i + half];
                buf[base + i] = g0 * cos_a + g1 * sin_a;
                buf[base + i + half] = -g0 * sin_a + g1 * cos_a;
            }
        }
    }
}

/// Forward half-split LLaMA RoPE in-place (bit-identical to `photon.ops.applyRopeInPlace`).
pub fn applyRopeForwardInPlace(
    buf: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
) void {
    std.debug.assert(head_dim % 2 == 0);
    std.debug.assert(buf.len == seq_len * n_heads * head_dim);
    if (seq_len == 0) return;

    const half = head_dim / 2;
    var stack_inv_freq: [128]f32 = undefined;
    const use_stack = half <= stack_inv_freq.len;
    if (use_stack) {
        computeRopeInvFreq(head_dim, rope_theta, stack_inv_freq[0..half]);
    }
    const inv_head_dim: f32 = 1.0 / @as(f32, @floatFromInt(head_dim));

    for (0..seq_len) |s| {
        const pos_f: f32 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half) |i| {
                const inv_f = if (use_stack)
                    stack_inv_freq[i]
                else
                    1.0 / std.math.pow(f32, rope_theta, @as(f32, @floatFromInt(2 * i)) * inv_head_dim);
                const angle = pos_f * inv_f;
                const cos_a = @cos(angle);
                const sin_a = @sin(angle);

                const x0 = buf[base + i];
                const x1 = buf[base + i + half];
                buf[base + i] = x0 * cos_a - x1 * sin_a;
                buf[base + i + half] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// Exact inverse/transpose half-split LLaMA RoPE in-place for backprop (`R(theta)^T = R(-theta)`).
pub fn applyRopeBackwardInPlace(
    buf: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
) void {
    std.debug.assert(head_dim % 2 == 0);
    std.debug.assert(buf.len == seq_len * n_heads * head_dim);
    if (seq_len == 0) return;

    const half = head_dim / 2;
    var stack_inv_freq: [128]f32 = undefined;
    const use_stack = half <= stack_inv_freq.len;
    if (use_stack) {
        computeRopeInvFreq(head_dim, rope_theta, stack_inv_freq[0..half]);
    }
    const inv_head_dim: f32 = 1.0 / @as(f32, @floatFromInt(head_dim));

    for (0..seq_len) |s| {
        const pos_f: f32 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half) |i| {
                const inv_f = if (use_stack)
                    stack_inv_freq[i]
                else
                    1.0 / std.math.pow(f32, rope_theta, @as(f32, @floatFromInt(2 * i)) * inv_head_dim);
                const angle = pos_f * inv_f;
                const cos_a = @cos(angle);
                const sin_a = @sin(angle);

                const dy0 = buf[base + i];
                const dy1 = buf[base + i + half];
                buf[base + i] = dy0 * cos_a + dy1 * sin_a;
                buf[base + i + half] = -dy0 * sin_a + dy1 * cos_a;
            }
        }
    }
}

/// Exact FP32 cosine distance backward for `d = 1 - <pred, target> / max(||pred||_2 * ||target||_2, eps)`.
/// Accumulates `scale * d/d(pred)` into `d_pred_accum`, and when `d_target_accum != null`,
/// also accumulates `scale * d/d(target)` into `d_target_accum`.
pub fn cosineDistanceBackward(
    pred: []const f32,
    target: []const f32,
    eps: f32,
    scale: f32,
    d_pred_accum: []f32,
    d_target_accum: ?[]f32,
) void {
    std.debug.assert(pred.len == target.len and pred.len == d_pred_accum.len and pred.len > 0);
    if (d_target_accum) |dt| std.debug.assert(dt.len == target.len);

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

    if (prod <= eps or norm_p_sq == 0.0 or norm_t_sq == 0.0) {
        const s_inv_eps = -scale / eps;
        for (0..pred.len) |d| {
            d_pred_accum[d] += s_inv_eps * target[d];
        }
        if (d_target_accum) |dt| {
            for (0..target.len) |d| {
                dt[d] += s_inv_eps * pred[d];
            }
        }
        return;
    }

    const neg_s_inv_prod = -scale / prod;
    const dot_over_p_sq = dot / norm_p_sq;
    for (0..pred.len) |d| {
        d_pred_accum[d] += neg_s_inv_prod * (target[d] - dot_over_p_sq * pred[d]);
    }
    if (d_target_accum) |dt| {
        const dot_over_t_sq = dot / norm_t_sq;
        for (0..target.len) |d| {
            dt[d] += neg_s_inv_prod * (pred[d] - dot_over_t_sq * target[d]);
        }
    }
}

/// Exact FP32 Smooth-L1 mean backward for `L = (1 / D) * sum_d SmoothL1_beta(pred[d] - target[d])`.
/// Accumulates `scale * dL/d(pred)` into `d_pred_accum`, and when `d_target_accum != null`,
/// accumulates `scale * dL/d(target) = -scale * dL/d(pred)` into `d_target_accum`.
pub fn smoothL1MeanBackward(
    pred: []const f32,
    target: []const f32,
    beta: f32,
    scale: f32,
    d_pred_accum: []f32,
    d_target_accum: ?[]f32,
) void {
    std.debug.assert(pred.len == target.len and pred.len == d_pred_accum.len and pred.len > 0 and beta > 0.0);
    if (d_target_accum) |dt| std.debug.assert(dt.len == target.len);

    const inv_dim: f32 = scale / @as(f32, @floatFromInt(pred.len));
    const inv_beta: f32 = 1.0 / beta;
    for (0..pred.len) |d| {
        const diff = pred[d] - target[d];
        const abs_e = @abs(diff);
        const g: f32 = if (abs_e < beta)
            diff * inv_beta * inv_dim
        else if (diff > 0.0)
            inv_dim
        else
            -inv_dim;
        d_pred_accum[d] += g;
        if (d_target_accum) |dt| {
            dt[d] -= g;
        }
    }
}

/// Dispatches exact backward for configured `L_rec` mode (`cosine` or `jepa_smooth_l1`, ADR-0003).
pub fn recUnitLossBackward(
    pred: []const f32,
    target: []const f32,
    loss_cfg: LossConfig,
    scale: f32,
    d_pred_accum: []f32,
    d_target_accum: ?[]f32,
) void {
    switch (loss_cfg.rec_loss_mode) {
        .cosine => cosineDistanceBackward(pred, target, loss_cfg.rec_eps, scale, d_pred_accum, d_target_accum),
        .jepa_smooth_l1 => {
            if (loss_cfg.rec_cos_weight > 0.0) {
                cosineDistanceBackward(pred, target, loss_cfg.rec_eps, scale * loss_cfg.rec_cos_weight, d_pred_accum, d_target_accum);
            }
            if (loss_cfg.rec_l1_weight > 0.0) {
                smoothL1MeanBackward(pred, target, loss_cfg.rec_smooth_l1_beta, scale * loss_cfg.rec_l1_weight, d_pred_accum, d_target_accum);
            }
        },
    }
}

// ---------------------------------------------------------------------------
// Transformer Stack Cached Forward & Exact Backward
// ---------------------------------------------------------------------------

pub const LayerActivationCache = struct {
    allocator: std.mem.Allocator,
    h_in: []f32, // [S, D]
    attn_inv_rms: []f32, // [S]
    attn_normed: []f32, // [S, D]
    q_rot: []f32, // [S, q_dim]
    k_rot: []f32, // [S, kv_dim]
    v_buf: []f32, // [S, kv_dim]
    q_pre_norm: ?[]f32 = null, // [S, q_dim] when has_qk_norm
    q_inv_rms: ?[]f32 = null, // [S * n_heads] when has_qk_norm
    k_pre_norm: ?[]f32 = null, // [S, kv_dim] when has_qk_norm
    k_inv_rms: ?[]f32 = null, // [S * n_kv_heads] when has_qk_norm
    attn_probs: []f32, // [n_heads, S*(S+1)/2]
    ctx_buf: []f32, // [S, q_dim]
    h_mid: []f32, // [S, D]
    ffn_inv_rms: []f32, // [S]
    ffn_normed: []f32, // [S, D]
    gate: []f32, // [S, d_ff]
    up: []f32, // [S, d_ff]
    ffn_hidden: []f32, // [S, d_ff]

    pub fn deinit(self: *LayerActivationCache) void {
        self.allocator.free(self.h_in);
        self.allocator.free(self.attn_inv_rms);
        self.allocator.free(self.attn_normed);
        self.allocator.free(self.q_rot);
        self.allocator.free(self.k_rot);
        self.allocator.free(self.v_buf);
        if (self.q_pre_norm) |s| self.allocator.free(s);
        if (self.q_inv_rms) |s| self.allocator.free(s);
        if (self.k_pre_norm) |s| self.allocator.free(s);
        if (self.k_inv_rms) |s| self.allocator.free(s);
        self.allocator.free(self.attn_probs);
        self.allocator.free(self.ctx_buf);
        self.allocator.free(self.h_mid);
        self.allocator.free(self.ffn_inv_rms);
        self.allocator.free(self.ffn_normed);
        self.allocator.free(self.gate);
        self.allocator.free(self.up);
        self.allocator.free(self.ffn_hidden);
    }
};

/// Geometry for `dec[1]` split-region SWA (`W = local_swa_window > 0`) packed as
/// `[prefixes: num_chunks * r_1, tokens: num_tokens]`.
pub const SwaShape = struct {
    num_chunks: usize,
    r_1: usize,
    c_1: usize,
    num_tokens: usize,
    swa_window: usize,

    pub fn prefRows(self: SwaShape) usize {
        return self.num_chunks * self.r_1;
    }

    pub fn seqRows(self: SwaShape) usize {
        return self.prefRows() + self.num_tokens;
    }

    pub fn maxKeys(self: SwaShape) usize {
        return self.r_1 + @min(self.num_tokens, self.swa_window + 1);
    }
};

pub fn applySwaRopeForwardInPlace(
    buf: []f32,
    swa: SwaShape,
    n_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) void {
    const stride = n_heads * head_dim;
    for (0..swa.num_chunks) |k| {
        const off = k * swa.r_1 * stride;
        applyRopeForwardInPlace(buf[off .. off + swa.r_1 * stride], swa.r_1, n_heads, head_dim, k * swa.c_1, rope_theta);
    }
    if (swa.num_tokens > 0) {
        const off = swa.prefRows() * stride;
        applyRopeForwardInPlace(buf[off .. off + swa.num_tokens * stride], swa.num_tokens, n_heads, head_dim, swa.r_1, rope_theta);
    }
}

pub fn applySwaRopeBackwardInPlace(
    buf: []f32,
    swa: SwaShape,
    n_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) void {
    const stride = n_heads * head_dim;
    for (0..swa.num_chunks) |k| {
        const off = k * swa.r_1 * stride;
        applyRopeBackwardInPlace(buf[off .. off + swa.r_1 * stride], swa.r_1, n_heads, head_dim, k * swa.c_1, rope_theta);
    }
    if (swa.num_tokens > 0) {
        const off = swa.prefRows() * stride;
        applyRopeBackwardInPlace(buf[off .. off + swa.num_tokens * stride], swa.num_tokens, n_heads, head_dim, swa.r_1, rope_theta);
    }
}

pub fn swaAttentionForward(
    cfg: StackConfig,
    swa: SwaShape,
    q_rot: []const f32,
    k_rot: []const f32,
    v_buf: []const f32,
    attn_probs: []f32,
    ctx_buf: []f32,
    scores: []f32,
) void {
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const pref_rows = swa.prefRows();
    const seq_rows = swa.seqRows();
    const max_keys = swa.maxKeys();

    // 1. Ephemeral prefix causal self-attention within each chunk k
    for (0..swa.num_chunks) |k| {
        for (0..swa.r_1) |r| {
            const q_row = k * swa.r_1 + r;
            for (0..cfg.n_heads) |head| {
                const kv_h = head / group_size;
                const q_vec = q_rot[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..r + 1) |kr| {
                    const k_row = k * swa.r_1 + kr;
                    const k_vec = k_rot[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    var dot: f32 = 0.0;
                    for (0..cfg.head_dim) |j| dot += q_vec[j] * k_vec[j];
                    const s = dot * scale;
                    scores[kr] = s;
                    if (s > max_score) max_score = s;
                }

                var sum_exp: f32 = 0.0;
                for (0..r + 1) |kr| {
                    const e = @exp(scores[kr] - max_score);
                    scores[kr] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;
                const probs_row = attn_probs[(head * seq_rows + q_row) * max_keys ..][0 .. r + 1];
                const out_head = ctx_buf[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                @memset(out_head, 0.0);

                for (0..r + 1) |kr| {
                    const prob = scores[kr] * inv_sum;
                    probs_row[kr] = prob;
                    const k_row = k * swa.r_1 + kr;
                    const v_vec = v_buf[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    for (0..cfg.head_dim) |j| out_head[j] += prob * v_vec[j];
                }
            }
        }
    }

    // 2. Token split-region attention: own chunk prefix + local SWA window [max(0, p-W)..p]
    for (0..swa.num_tokens) |p| {
        const k = p / swa.c_1;
        const q_row = pref_rows + p;
        const q_start: usize = if (p > swa.swa_window) p - swa.swa_window else 0;
        const tok_keys = p - q_start + 1;
        const total_keys = swa.r_1 + tok_keys;

        for (0..cfg.n_heads) |head| {
            const kv_h = head / group_size;
            const q_vec = q_rot[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];

            var max_score: f32 = -std.math.inf(f32);
            for (0..swa.r_1) |kr| {
                const k_row = k * swa.r_1 + kr;
                const k_vec = k_rot[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                var dot: f32 = 0.0;
                for (0..cfg.head_dim) |j| dot += q_vec[j] * k_vec[j];
                const s = dot * scale;
                scores[kr] = s;
                if (s > max_score) max_score = s;
            }
            for (0..tok_keys) |ti| {
                const k_row = pref_rows + q_start + ti;
                const k_vec = k_rot[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                var dot: f32 = 0.0;
                for (0..cfg.head_dim) |j| dot += q_vec[j] * k_vec[j];
                const s = dot * scale;
                scores[swa.r_1 + ti] = s;
                if (s > max_score) max_score = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..total_keys) |ki| {
                const e = @exp(scores[ki] - max_score);
                scores[ki] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / sum_exp;
            const probs_row = attn_probs[(head * seq_rows + q_row) * max_keys ..][0..total_keys];
            const out_head = ctx_buf[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
            @memset(out_head, 0.0);

            for (0..swa.r_1) |kr| {
                const prob = scores[kr] * inv_sum;
                probs_row[kr] = prob;
                const k_row = k * swa.r_1 + kr;
                const v_vec = v_buf[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                for (0..cfg.head_dim) |j| out_head[j] += prob * v_vec[j];
            }
            for (0..tok_keys) |ti| {
                const prob = scores[swa.r_1 + ti] * inv_sum;
                probs_row[swa.r_1 + ti] = prob;
                const k_row = pref_rows + q_start + ti;
                const v_vec = v_buf[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                for (0..cfg.head_dim) |j| out_head[j] += prob * v_vec[j];
            }
        }
    }
}

pub fn swaAttentionBackward(
    cfg: StackConfig,
    swa: SwaShape,
    q_rot: []const f32,
    k_rot: []const f32,
    v_buf: []const f32,
    attn_probs: []const f32,
    d_ctx: []const f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    d_prob: []f32,
) void {
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const pref_rows = swa.prefRows();
    const seq_rows = swa.seqRows();
    const max_keys = swa.maxKeys();

    // 1. Prefix rows backward
    for (0..swa.num_chunks) |k| {
        for (0..swa.r_1) |r| {
            const q_row = k * swa.r_1 + r;
            for (0..cfg.n_heads) |head| {
                const kv_h = head / group_size;
                const d_out_head = d_ctx[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                const probs_row = attn_probs[(head * seq_rows + q_row) * max_keys ..][0 .. r + 1];

                var dot_pd: f32 = 0.0;
                for (0..r + 1) |kr| {
                    const prob = probs_row[kr];
                    const k_row = k * swa.r_1 + kr;
                    const v_vec = v_buf[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    const dv_vec = dv[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    var dp: f32 = 0.0;
                    for (0..cfg.head_dim) |j| {
                        dp += d_out_head[j] * v_vec[j];
                        dv_vec[j] += prob * d_out_head[j];
                    }
                    d_prob[kr] = dp;
                    dot_pd += prob * dp;
                }

                const q_vec = q_rot[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                const dq_vec = dq[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                for (0..r + 1) |kr| {
                    const d_score = probs_row[kr] * (d_prob[kr] - dot_pd) * scale;
                    const k_row = k * swa.r_1 + kr;
                    const k_vec = k_rot[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    const dk_vec = dk[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    for (0..cfg.head_dim) |j| {
                        dq_vec[j] += d_score * k_vec[j];
                        dk_vec[j] += d_score * q_vec[j];
                    }
                }
            }
        }
    }

    // 2. Token rows backward
    for (0..swa.num_tokens) |p| {
        const k = p / swa.c_1;
        const q_row = pref_rows + p;
        const q_start: usize = if (p > swa.swa_window) p - swa.swa_window else 0;
        const tok_keys = p - q_start + 1;
        const total_keys = swa.r_1 + tok_keys;

        for (0..cfg.n_heads) |head| {
            const kv_h = head / group_size;
            const d_out_head = d_ctx[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
            const probs_row = attn_probs[(head * seq_rows + q_row) * max_keys ..][0..total_keys];

            var dot_pd: f32 = 0.0;
            for (0..swa.r_1) |kr| {
                const prob = probs_row[kr];
                const k_row = k * swa.r_1 + kr;
                const v_vec = v_buf[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                const dv_vec = dv[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                var dp: f32 = 0.0;
                for (0..cfg.head_dim) |j| {
                    dp += d_out_head[j] * v_vec[j];
                    dv_vec[j] += prob * d_out_head[j];
                }
                d_prob[kr] = dp;
                dot_pd += prob * dp;
            }
            for (0..tok_keys) |ti| {
                const prob = probs_row[swa.r_1 + ti];
                const k_row = pref_rows + q_start + ti;
                const v_vec = v_buf[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                const dv_vec = dv[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                var dp: f32 = 0.0;
                for (0..cfg.head_dim) |j| {
                    dp += d_out_head[j] * v_vec[j];
                    dv_vec[j] += prob * d_out_head[j];
                }
                d_prob[swa.r_1 + ti] = dp;
                dot_pd += prob * dp;
            }

            const q_vec = q_rot[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
            const dq_vec = dq[(q_row * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
            for (0..swa.r_1) |kr| {
                const d_score = probs_row[kr] * (d_prob[kr] - dot_pd) * scale;
                const k_row = k * swa.r_1 + kr;
                const k_vec = k_rot[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                const dk_vec = dk[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                for (0..cfg.head_dim) |j| {
                    dq_vec[j] += d_score * k_vec[j];
                    dk_vec[j] += d_score * q_vec[j];
                }
            }
            for (0..tok_keys) |ti| {
                const d_score = probs_row[swa.r_1 + ti] * (d_prob[swa.r_1 + ti] - dot_pd) * scale;
                const k_row = pref_rows + q_start + ti;
                const k_vec = k_rot[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                const dk_vec = dk[(k_row * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                for (0..cfg.head_dim) |j| {
                    dq_vec[j] += d_score * k_vec[j];
                    dk_vec[j] += d_score * q_vec[j];
                }
            }
        }
    }
}

pub const StackActivationCache = struct {
    allocator: std.mem.Allocator,
    seq_len: usize,
    pos_offset: usize,
    swa: ?SwaShape = null,
    layers: []LayerActivationCache,
    h_final_in: []f32, // [S, D]
    final_inv_rms: []f32, // [S]

    pub fn deinit(self: *StackActivationCache) void {
        for (self.layers) |*lc| lc.deinit();
        self.allocator.free(self.layers);
        self.allocator.free(self.h_final_in);
        self.allocator.free(self.final_inv_rms);
    }
};

pub fn transformerStackForwardCached(
    allocator: std.mem.Allocator,
    cfg: StackConfig,
    layers: []const TransformerLayerWeights,
    final_norm_w: *const HostTensor,
    input: []const f32,
    seq_len: usize,
    pos_offset: usize,
    out: []f32,
) Error!StackActivationCache {
    return transformerStackForwardCachedEx(allocator, cfg, layers, final_norm_w, input, seq_len, pos_offset, null, out);
}

pub fn transformerStackForwardCachedEx(
    allocator: std.mem.Allocator,
    cfg: StackConfig,
    layers: []const TransformerLayerWeights,
    final_norm_w: *const HostTensor,
    input: []const f32,
    seq_len: usize,
    pos_offset: usize,
    swa_opt: ?SwaShape,
    out: []f32,
) Error!StackActivationCache {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;
    const probs_len = if (swa_opt) |sw| cfg.n_heads * seq_len * sw.maxKeys() else cfg.n_heads * tri_len;
    const scores_len = if (swa_opt) |sw| sw.maxKeys() else seq_len;

    std.debug.assert(layers.len == cfg.n_layers);
    std.debug.assert(input.len == seq_len * d and out.len == seq_len * d);

    const layer_caches = try allocator.alloc(LayerActivationCache, cfg.n_layers);
    var initialized: usize = 0;
    errdefer {
        for (layer_caches[0..initialized]) |*lc| lc.deinit();
        allocator.free(layer_caches);
    }

    const h = try allocator.alloc(f32, seq_len * d);
    errdefer allocator.free(h);
    const sub_out = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(sub_out);
    const scores = try allocator.alloc(f32, scores_len);
    defer allocator.free(scores);

    @memcpy(h, input);

    for (layers, 0..) |*layer, li| {
        const h_in = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(h_in);
        @memcpy(h_in, h);

        const attn_inv_rms = try allocator.alloc(f32, seq_len);
        errdefer allocator.free(attn_inv_rms);
        const attn_normed = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(attn_normed);
        const q_rot = try allocator.alloc(f32, seq_len * q_dim);
        errdefer allocator.free(q_rot);
        const k_rot = try allocator.alloc(f32, seq_len * kv_dim);
        errdefer allocator.free(k_rot);
        const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
        errdefer allocator.free(v_buf);
        const attn_probs = try allocator.alloc(f32, probs_len);
        errdefer allocator.free(attn_probs);
        const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
        errdefer allocator.free(ctx_buf);
        const h_mid = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(h_mid);
        const ffn_inv_rms = try allocator.alloc(f32, seq_len);
        errdefer allocator.free(ffn_inv_rms);
        const ffn_normed = try allocator.alloc(f32, seq_len * d);
        errdefer allocator.free(ffn_normed);
        const gate = try allocator.alloc(f32, seq_len * cfg.d_ff);
        errdefer allocator.free(gate);
        const up = try allocator.alloc(f32, seq_len * cfg.d_ff);
        errdefer allocator.free(up);
        const ffn_hidden = try allocator.alloc(f32, seq_len * cfg.d_ff);
        errdefer allocator.free(ffn_hidden);

        // Attention sublayer
        rmsNormRowsForward(h, try layer.attn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, attn_normed, attn_inv_rms);
        linearForward(attn_normed, try layer.w_q.asSliceConst(f32), null, seq_len, d, q_dim, q_rot);
        linearForward(attn_normed, try layer.w_k.asSliceConst(f32), null, seq_len, d, kv_dim, k_rot);
        linearForward(attn_normed, try layer.w_v.asSliceConst(f32), null, seq_len, d, kv_dim, v_buf);

        if (swa_opt) |sw| {
            if (cfg.layerUsesRope(li)) {
                applySwaRopeForwardInPlace(q_rot, sw, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
                applySwaRopeForwardInPlace(k_rot, sw, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
            }
            swaAttentionForward(cfg, sw, q_rot, k_rot, v_buf, attn_probs, ctx_buf, scores);
        } else {
            if (cfg.layerUsesRope(li)) {
                applyRopeForwardInPlaceStride(q_rot, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride);
                applyRopeForwardInPlaceStride(k_rot, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride);
            }

            for (0..seq_len) |q_pos| {
                const row_off = q_pos * (q_pos + 1) / 2;
                for (0..cfg.n_heads) |head| {
                    const kv_h = head / group_size;
                    const q_vec = q_rot[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];

                    var max_score: f32 = -std.math.inf(f32);
                    for (0..q_pos + 1) |k_pos| {
                        const k_vec = k_rot[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        var dot: f32 = 0.0;
                        for (0..cfg.head_dim) |j| {
                            dot += q_vec[j] * k_vec[j];
                        }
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
                    const probs_row = attn_probs[head * tri_len + row_off ..][0 .. q_pos + 1];
                    const out_head = ctx_buf[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    @memset(out_head, 0.0);

                    for (0..q_pos + 1) |k_pos| {
                        const prob = scores[k_pos] * inv_sum;
                        probs_row[k_pos] = prob;
                        const v_vec = v_buf[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        for (0..cfg.head_dim) |j| {
                            out_head[j] += prob * v_vec[j];
                        }
                    }
                }
            }
        }

        linearForward(ctx_buf, try layer.w_o.asSliceConst(f32), null, seq_len, q_dim, d, sub_out);
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
            h_mid[i] = h[i];
        }

        // SwiGLU FFN sublayer
        rmsNormRowsForward(h, try layer.ffn_norm.asSliceConst(f32), cfg.norm_eps, seq_len, d, ffn_normed, ffn_inv_rms);
        linearForward(ffn_normed, try layer.w_gate.asSliceConst(f32), null, seq_len, d, cfg.d_ff, gate);
        linearForward(ffn_normed, try layer.w_up.asSliceConst(f32), null, seq_len, d, cfg.d_ff, up);

        for (0..seq_len * cfg.d_ff) |i| {
            const g = gate[i];
            const silu_g = g / (1.0 + @exp(-g));
            ffn_hidden[i] = silu_g * up[i];
        }
        linearForward(ffn_hidden, try layer.w_down.asSliceConst(f32), null, seq_len, cfg.d_ff, d, sub_out);
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
        }

        layer_caches[li] = .{
            .allocator = allocator,
            .h_in = h_in,
            .attn_inv_rms = attn_inv_rms,
            .attn_normed = attn_normed,
            .q_rot = q_rot,
            .k_rot = k_rot,
            .v_buf = v_buf,
            .attn_probs = attn_probs,
            .ctx_buf = ctx_buf,
            .h_mid = h_mid,
            .ffn_inv_rms = ffn_inv_rms,
            .ffn_normed = ffn_normed,
            .gate = gate,
            .up = up,
            .ffn_hidden = ffn_hidden,
        };
        initialized += 1;
    }

    const final_inv_rms = try allocator.alloc(f32, seq_len);
    errdefer allocator.free(final_inv_rms);
    rmsNormRowsForward(h, try final_norm_w.asSliceConst(f32), cfg.norm_eps, seq_len, d, out, final_inv_rms);

    return .{
        .allocator = allocator,
        .seq_len = seq_len,
        .pos_offset = pos_offset,
        .swa = swa_opt,
        .layers = layer_caches,
        .h_final_in = h,
        .final_inv_rms = final_inv_rms,
    };
}

/// Exact reverse-mode backward pass for an N-layer LLaMA causal Transformer stack + final RMSNorm.
/// Accumulates parameter gradients into `grad_layers` / `grad_final_norm` and input gradient into `d_input_accum`.
pub fn transformerStackBackward(
    allocator: std.mem.Allocator,
    cfg: StackConfig,
    layers: []const TransformerLayerWeights,
    final_norm_w: *const HostTensor,
    grad_layers: []TransformerLayerWeights,
    grad_final_norm: *HostTensor,
    cache: *const StackActivationCache,
    d_out: []const f32,
    d_input_accum: []f32,
) Error!void {
    const seq_len = cache.seq_len;
    if (seq_len == 0) return;

    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;

    const dh = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(dh);
    @memset(dh, 0.0);

    // 1. Final RMSNorm backward
    rmsNormRowsBackward(
        cache.h_final_in,
        try final_norm_w.asSliceConst(f32),
        cache.final_inv_rms,
        d_out,
        seq_len,
        d,
        dh,
        try grad_final_norm.asSliceMut(f32),
    );

    // Scratch buffers reused across layers
    const d_ffn_hidden = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(d_ffn_hidden);
    const d_gate = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(d_gate);
    const d_up = try allocator.alloc(f32, seq_len * cfg.d_ff);
    defer allocator.free(d_up);
    const d_normed = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(d_normed);
    const d_ctx = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(d_ctx);
    const dq = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(dq);
    const dk = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(dk);
    const dv = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(dv);
    const d_prob_len = if (cache.swa) |sw| sw.maxKeys() else seq_len;
    const d_prob = try allocator.alloc(f32, d_prob_len);
    defer allocator.free(d_prob);

    var li: usize = cfg.n_layers;
    while (li > 0) {
        li -= 1;
        const layer = &layers[li];
        const glayer = &grad_layers[li];
        const lc = &cache.layers[li];

        // --- FFN sublayer backward (residual: h_out = h_mid + ffn(ffn_norm(h_mid))) ---
        @memset(d_ffn_hidden, 0.0);
        linearBackward(
            lc.ffn_hidden,
            try layer.w_down.asSliceConst(f32),
            dh,
            seq_len,
            cfg.d_ff,
            d,
            d_ffn_hidden,
            try glayer.w_down.asSliceMut(f32),
            null,
        );

        for (0..seq_len * cfg.d_ff) |i| {
            const g = lc.gate[i];
            const sig = 1.0 / (1.0 + @exp(-g));
            const silu_g = g * sig;
            const dsilu_dg = sig * (1.0 + g * (1.0 - sig));
            const dfh = d_ffn_hidden[i];
            d_up[i] = dfh * silu_g;
            d_gate[i] = dfh * lc.up[i] * dsilu_dg;
        }

        @memset(d_normed, 0.0);
        linearBackward(
            lc.ffn_normed,
            try layer.w_gate.asSliceConst(f32),
            d_gate,
            seq_len,
            d,
            cfg.d_ff,
            d_normed,
            try glayer.w_gate.asSliceMut(f32),
            null,
        );
        linearBackward(
            lc.ffn_normed,
            try layer.w_up.asSliceConst(f32),
            d_up,
            seq_len,
            d,
            cfg.d_ff,
            d_normed,
            try glayer.w_up.asSliceMut(f32),
            null,
        );

        // Residual skip already sits in `dh`; accumulate ffn_norm backward into `dh`.
        rmsNormRowsBackward(
            lc.h_mid,
            try layer.ffn_norm.asSliceConst(f32),
            lc.ffn_inv_rms,
            d_normed,
            seq_len,
            d,
            dh,
            try glayer.ffn_norm.asSliceMut(f32),
        );

        // --- Attention sublayer backward (residual: h_mid = h_in + attn(attn_norm(h_in))) ---
        @memset(d_ctx, 0.0);
        linearBackward(
            lc.ctx_buf,
            try layer.w_o.asSliceConst(f32),
            dh,
            seq_len,
            q_dim,
            d,
            d_ctx,
            try glayer.w_o.asSliceMut(f32),
            null,
        );

        @memset(dq, 0.0);
        @memset(dk, 0.0);
        @memset(dv, 0.0);

        if (cache.swa) |sw| {
            swaAttentionBackward(cfg, sw, lc.q_rot, lc.k_rot, lc.v_buf, lc.attn_probs, d_ctx, dq, dk, dv, d_prob);
            if (cfg.layerUsesRope(li)) {
                applySwaRopeBackwardInPlace(dq, sw, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
                applySwaRopeBackwardInPlace(dk, sw, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
            }
        } else {
            for (0..seq_len) |q_pos| {
                const row_off = q_pos * (q_pos + 1) / 2;
                for (0..cfg.n_heads) |head| {
                    const kv_h = head / group_size;
                    const d_out_head = d_ctx[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    const probs_row = lc.attn_probs[head * tri_len + row_off ..][0 .. q_pos + 1];

                    var dot_pd: f32 = 0.0;
                    for (0..q_pos + 1) |k_pos| {
                        const prob = probs_row[k_pos];
                        const v_vec = lc.v_buf[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        const dv_vec = dv[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];

                        var dp: f32 = 0.0;
                        for (0..cfg.head_dim) |j| {
                            dp += d_out_head[j] * v_vec[j];
                            dv_vec[j] += prob * d_out_head[j];
                        }
                        d_prob[k_pos] = dp;
                        dot_pd += prob * dp;
                    }

                    const q_vec = lc.q_rot[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    const dq_vec = dq[(q_pos * cfg.n_heads + head) * cfg.head_dim ..][0..cfg.head_dim];
                    for (0..q_pos + 1) |k_pos| {
                        const d_score = probs_row[k_pos] * (d_prob[k_pos] - dot_pd) * scale;
                        const k_vec = lc.k_rot[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        const dk_vec = dk[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        for (0..cfg.head_dim) |j| {
                            dq_vec[j] += d_score * k_vec[j];
                            dk_vec[j] += d_score * q_vec[j];
                        }
                    }
                }
            }

            if (cfg.layerUsesRope(li)) {
                applyRopeBackwardInPlaceStride(dq, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride);
                applyRopeBackwardInPlaceStride(dk, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride);
            }
        }

        @memset(d_normed, 0.0);
        linearBackward(
            lc.attn_normed,
            try layer.w_q.asSliceConst(f32),
            dq,
            seq_len,
            d,
            q_dim,
            d_normed,
            try glayer.w_q.asSliceMut(f32),
            null,
        );
        linearBackward(
            lc.attn_normed,
            try layer.w_k.asSliceConst(f32),
            dk,
            seq_len,
            d,
            kv_dim,
            d_normed,
            try glayer.w_k.asSliceMut(f32),
            null,
        );
        linearBackward(
            lc.attn_normed,
            try layer.w_v.asSliceConst(f32),
            dv,
            seq_len,
            d,
            kv_dim,
            d_normed,
            try glayer.w_v.asSliceMut(f32),
            null,
        );

        // Residual skip sits in `dh`; accumulate attn_norm backward into `dh`.
        rmsNormRowsBackward(
            lc.h_in,
            try layer.attn_norm.asSliceConst(f32),
            lc.attn_inv_rms,
            d_normed,
            seq_len,
            d,
            dh,
            try glayer.attn_norm.asSliceMut(f32),
        );
    }

    for (0..seq_len * d) |i| {
        d_input_accum[i] += dh[i];
    }
}

// ---------------------------------------------------------------------------
// Chunker Cached Forward & Exact Backward
// ---------------------------------------------------------------------------

const ChunkerCache = struct {
    allocator: std.mem.Allocator,
    num_chunks: usize,
    flat_in: usize,
    /// For `.rmsnorm_linear`: saved normalized chunks `[num_chunks, flat_in]`.
    /// For `.pos_linear`: saved shifted chunks `[num_chunks, flat_in]`.
    aux: ?[]f32 = null,
    /// For `.rmsnorm_linear`: saved per-chunk `inv_rms` `[num_chunks]`.
    inv_rms: ?[]f32 = null,

    fn deinit(self: *ChunkerCache) void {
        if (self.aux) |a| self.allocator.free(a);
        if (self.inv_rms) |ir| self.allocator.free(ir);
    }
};

fn chunkerForwardCached(
    allocator: std.mem.Allocator,
    chunker: *const ChunkerWeights,
    input: []const f32,
    num_chunks: usize,
    chunk_size: usize,
    d_in: usize,
    d_out: usize,
    norm_eps: f32,
    out: []f32,
) Error!ChunkerCache {
    const flat_in = chunk_size * d_in;
    var cache = ChunkerCache{
        .allocator = allocator,
        .num_chunks = num_chunks,
        .flat_in = flat_in,
    };
    if (num_chunks == 0) return cache;

    switch (chunker.*) {
        .concat => {
            std.debug.assert(flat_in == d_out);
            @memcpy(out, input[0 .. num_chunks * flat_in]);
        },
        .rmsnorm_linear => |*w| {
            const normed = try allocator.alloc(f32, num_chunks * flat_in);
            errdefer allocator.free(normed);
            const inv_rms = try allocator.alloc(f32, num_chunks);
            errdefer allocator.free(inv_rms);

            rmsNormRowsForward(
                input[0 .. num_chunks * flat_in],
                try w.norm_weight.asSliceConst(f32),
                norm_eps,
                num_chunks,
                flat_in,
                normed,
                inv_rms,
            );
            linearForward(
                normed,
                try w.proj_weight.asSliceConst(f32),
                try w.proj_bias.asSliceConst(f32),
                num_chunks,
                flat_in,
                d_out,
                out,
            );
            cache.aux = normed;
            cache.inv_rms = inv_rms;
        },
        .pos_linear => |*w| {
            const pos_emb = try w.pos_emb.asSliceConst(f32);
            const shifted = try allocator.alloc(f32, num_chunks * flat_in);
            errdefer allocator.free(shifted);

            for (0..num_chunks) |g| {
                const base = g * flat_in;
                for (0..flat_in) |k| {
                    shifted[base + k] = input[base + k] + pos_emb[k];
                }
            }
            linearForward(
                shifted,
                try w.proj_weight.asSliceConst(f32),
                try w.proj_bias.asSliceConst(f32),
                num_chunks,
                flat_in,
                d_out,
                out,
            );
            cache.aux = shifted;
        },
        .linear => |*w| {
            linearForward(
                input[0 .. num_chunks * flat_in],
                try w.proj_weight.asSliceConst(f32),
                try w.proj_bias.asSliceConst(f32),
                num_chunks,
                flat_in,
                d_out,
                out,
            );
        },
    }
    return cache;
}

fn chunkerBackward(
    allocator: std.mem.Allocator,
    chunker: *const ChunkerWeights,
    grad_chunker: *ChunkerWeights,
    cache: *const ChunkerCache,
    input: []const f32,
    d_out: []const f32,
    d_out_dim: usize,
    d_input_accum: []f32,
) Error!void {
    const num_chunks = cache.num_chunks;
    const flat_in = cache.flat_in;
    if (num_chunks == 0) return;

    switch (chunker.*) {
        .concat => {
            for (0..num_chunks * flat_in) |i| {
                d_input_accum[i] += d_out[i];
            }
        },
        .rmsnorm_linear => |*w| {
            const gw = &grad_chunker.rmsnorm_linear;
            const d_normed = try allocator.alloc(f32, num_chunks * flat_in);
            defer allocator.free(d_normed);
            @memset(d_normed, 0.0);

            linearBackward(
                cache.aux.?,
                try w.proj_weight.asSliceConst(f32),
                d_out,
                num_chunks,
                flat_in,
                d_out_dim,
                d_normed,
                try gw.proj_weight.asSliceMut(f32),
                try gw.proj_bias.asSliceMut(f32),
            );
            rmsNormRowsBackward(
                input[0 .. num_chunks * flat_in],
                try w.norm_weight.asSliceConst(f32),
                cache.inv_rms.?,
                d_normed,
                num_chunks,
                flat_in,
                d_input_accum[0 .. num_chunks * flat_in],
                try gw.norm_weight.asSliceMut(f32),
            );
        },
        .pos_linear => |*w| {
            const gw = &grad_chunker.pos_linear;
            const d_shifted = try allocator.alloc(f32, num_chunks * flat_in);
            defer allocator.free(d_shifted);
            @memset(d_shifted, 0.0);

            linearBackward(
                cache.aux.?,
                try w.proj_weight.asSliceConst(f32),
                d_out,
                num_chunks,
                flat_in,
                d_out_dim,
                d_shifted,
                try gw.proj_weight.asSliceMut(f32),
                try gw.proj_bias.asSliceMut(f32),
            );
            const g_pos = try gw.pos_emb.asSliceMut(f32);
            for (0..num_chunks) |g| {
                const base = g * flat_in;
                for (0..flat_in) |k| {
                    d_input_accum[base + k] += d_shifted[base + k];
                    g_pos[k] += d_shifted[base + k];
                }
            }
        },
        .linear => |*w| {
            const gw = &grad_chunker.linear;
            linearBackward(
                input[0 .. num_chunks * flat_in],
                try w.proj_weight.asSliceConst(f32),
                d_out,
                num_chunks,
                flat_in,
                d_out_dim,
                d_input_accum[0 .. num_chunks * flat_in],
                try gw.proj_weight.asSliceMut(f32),
                try gw.proj_bias.asSliceMut(f32),
            );
        },
    }
}

// ---------------------------------------------------------------------------
// Complete PHOTON Forward + Exact Reverse-Mode Backward
// ---------------------------------------------------------------------------

const LevelForwardCache = struct {
    allocator: std.mem.Allocator,
    agg_summaries: []f32, // [q_l, D]
    enc_states: []f32, // [q_l, D]
    chunker_cache: ChunkerCache,
    enc_stack_cache: ?StackActivationCache,
    conv_prefixes: []f32, // [N_l, R_l * D_dec]
    dec_reconstructions: []f32, // [N_{l-1}, D_dec]
    dec_chunk_caches: []StackActivationCache, // length N_l

    fn deinit(self: *LevelForwardCache) void {
        self.allocator.free(self.agg_summaries);
        self.allocator.free(self.enc_states);
        self.chunker_cache.deinit();
        if (self.enc_stack_cache) |*ec| ec.deinit();
        self.allocator.free(self.conv_prefixes);
        self.allocator.free(self.dec_reconstructions);
        for (self.dec_chunk_caches) |*dc| dc.deinit();
        self.allocator.free(self.dec_chunk_caches);
    }
};

/// Executes a complete FP32 PHOTON forward pass, computes `L_token`, `PPL = exp(L_token)` (strictly
/// token-only), `L_rec`, and `L_total = L_token + alpha * L_rec`, and accumulates exact reverse-mode
/// gradients (`loss_scale * dL_total / dtheta`) into `grads` (which must have identical config to `weights`).
pub fn photonForwardBackward(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    grads: *PhotonWeights,
    tokens: []const u32,
    valid_mask: ?[]const bool,
    loss_cfg: LossConfig,
    loss_scale: f32,
) Error!LossResult {
    const cfg = &weights.config;
    try cfg.validate();

    if (!std.math.isFinite(loss_cfg.alpha) or loss_cfg.alpha < 0.0) {
        return error.InvalidLossWeight;
    }
    if (!std.math.isFinite(loss_cfg.rec_eps) or loss_cfg.rec_eps <= 0.0) {
        return error.InvalidHyperparameter;
    }
    if (loss_cfg.rec_loss_include_token_level and cfg.d_0_enc != cfg.d0Dec()) {
        return error.IncompatibleRecLossDims;
    }

    const seq_len = tokens.len;
    const valid_len = try photon.forward.validateRightPaddingMask(seq_len, valid_mask);
    if (valid_len < 2) {
        return error.InsufficientTokensForLoss;
    }

    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();
    const vocab_size = cfg.vocab_size;

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
    q_counts[0] = seq_len;
    n_counts[0] = seq_len;
    for (1..num_levels + 1) |l| {
        const stride = try cfg.cumStride(l);
        q_counts[l] = seq_len / stride;
        n_counts[l] = (seq_len + stride - 1) / stride;
    }

    // 1. Embeddings
    const enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(enc_token_inputs);
    const dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(dec_token_inputs);

    try photon.ops.embedLookup(tokens, try weights.enc_embed.asSliceConst(f32), vocab_size, cfg.d_0_enc, enc_token_inputs);
    try photon.ops.embedLookup(tokens, try weights.dec_embed.asSliceConst(f32), vocab_size, d_0_dec, dec_token_inputs);

    // 2. Allocate per-level forward caches
    const level_caches = try allocator.alloc(LevelForwardCache, num_levels);
    var lc_init: usize = 0;
    defer {
        for (level_caches[0..lc_init]) |*lc| lc.deinit();
        allocator.free(level_caches);
    }

    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const q_l = q_counts[l];
        const n_l = n_counts[l];
        const n_child = n_counts[l - 1];

        const agg = try allocator.alloc(f32, q_l * d_model);
        errdefer allocator.free(agg);
        const enc = try allocator.alloc(f32, q_l * d_model);
        errdefer allocator.free(enc);
        const conv = try allocator.alloc(f32, n_l * r_l * d_dec);
        errdefer allocator.free(conv);
        const dec_rec = try allocator.alloc(f32, n_child * d_dec);
        errdefer allocator.free(dec_rec);
        const dec_chunks = try allocator.alloc(StackActivationCache, n_l);
        errdefer allocator.free(dec_chunks);
        // Initialize empty slices so errdefer/deinit is always safe if an error occurs mid-loop.
        for (dec_chunks) |*dc| {
            dc.* = .{
                .allocator = allocator,
                .seq_len = 0,
                .pos_offset = 0,
                .layers = &.{},
                .h_final_in = &.{},
                .final_inv_rms = &.{},
            };
        }

        level_caches[lvl] = .{
            .allocator = allocator,
            .agg_summaries = agg,
            .enc_states = enc,
            .chunker_cache = .{ .allocator = allocator, .num_chunks = 0, .flat_in = 0 },
            .enc_stack_cache = null,
            .conv_prefixes = conv,
            .dec_reconstructions = dec_rec,
            .dec_chunk_caches = dec_chunks,
        };
        lc_init += 1;
    }

    // 3. Bottom-up full-chunks-only encoding (l = 1 .. L)
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const prev_enc: []const f32 = if (lvl == 0)
            enc_token_inputs
        else
            level_caches[lvl - 1].enc_states;

        level_caches[lvl].chunker_cache = try chunkerForwardCached(
            allocator,
            &weights.levels[lvl].chunker,
            prev_enc,
            num_full,
            cfg.chunk_sizes[lvl],
            cfg.chunkerInputDim(lvl),
            d_model,
            cfg.norm_eps,
            level_caches[lvl].agg_summaries,
        );

        level_caches[lvl].enc_stack_cache = try transformerStackForwardCached(
            allocator,
            StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            level_caches[lvl].agg_summaries,
            num_full,
            0,
            level_caches[lvl].enc_states,
        );
    }

    // 4. Single causal shift at top level (l = L)
    const n_top = n_counts[num_levels];
    const top_shifted_latents = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(top_shifted_latents);

    if (weights.start_latent) |*sl| {
        @memcpy(top_shifted_latents[0..d_model], try sl.asSliceConst(f32));
    } else {
        @memset(top_shifted_latents[0..d_model], 0.0);
    }
    if (n_top > 1) {
        @memcpy(
            top_shifted_latents[d_model .. n_top * d_model],
            level_caches[top_lvl].enc_states[0 .. (n_top - 1) * d_model],
        );
    }

    // 5. Top-down tree-aligned recursive decoding (l = L .. 1)
    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const cond_latents: []const f32 = if (lvl == top_lvl)
            top_shifted_latents
        else
            level_caches[lvl + 1].dec_reconstructions;

        linearForward(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            try weights.levels[lvl].converter.bias.asSliceConst(f32),
            n_curr,
            d_model,
            r_l * d_dec,
            level_caches[lvl].conv_prefixes,
        );

        if (lvl == 0) {
            const num_tokens = seq_len - 1;
            const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
            const sw = SwaShape{
                .num_chunks = num_active_chunks,
                .r_1 = r_l,
                .c_1 = c_l,
                .num_tokens = num_tokens,
                .swa_window = cfg.local_swa_window,
            };
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const swa_in = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_in);
            const swa_out = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(swa_out);

            @memcpy(swa_in[0 .. pref_rows * d_dec], level_caches[0].conv_prefixes[0 .. pref_rows * d_dec]);
            @memcpy(swa_in[pref_rows * d_dec .. seq_rows * d_dec], dec_token_inputs[0 .. num_tokens * d_dec]);

            level_caches[0].dec_chunk_caches[0] = try transformerStackForwardCachedEx(
                allocator,
                StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                swa_in,
                seq_rows,
                0,
                sw,
                swa_out,
            );

            @memcpy(level_caches[0].dec_reconstructions[0..d_dec], swa_out[(r_l - 1) * d_dec .. r_l * d_dec]);
            @memcpy(level_caches[0].dec_reconstructions[d_dec .. seq_len * d_dec], swa_out[pref_rows * d_dec .. seq_rows * d_dec]);
        } else {
            const hist_stream: []const f32 = level_caches[lvl - 1].enc_states;
            const max_local_len = r_l + c_l - 1;
            const local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_in);
            const local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(local_out);

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;

                const prefix_g = level_caches[lvl].conv_prefixes[g0 * r_l * d_dec ..][0 .. r_l * d_dec];
                @memcpy(local_in[0 .. r_l * d_dec], prefix_g);
                if (m > 1) {
                    @memcpy(
                        local_in[r_l * d_dec .. local_len * d_dec],
                        hist_stream[base * d_dec .. (base + m - 1) * d_dec],
                    );
                }

                level_caches[lvl].dec_chunk_caches[g0] = try transformerStackForwardCached(
                    allocator,
                    StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    local_in[0 .. local_len * d_dec],
                    local_len,
                    0,
                    local_out[0 .. local_len * d_dec],
                );

                const start_off = (r_l - 1) * d_dec;
                @memcpy(
                    level_caches[lvl].dec_reconstructions[base * d_dec .. (base + m) * d_dec],
                    local_out[start_off .. start_off + m * d_dec],
                );
            }
        }
    }

    // 6. LM head logits `[T, V]`
    const logits = try allocator.alloc(f32, seq_len * vocab_size);
    defer allocator.free(logits);
    linearForward(
        level_caches[0].dec_reconstructions,
        try weights.lm_head.asSliceConst(f32),
        null,
        seq_len,
        d_0_dec,
        vocab_size,
        logits,
    );

    // 7. Token NLL + exact d_logits
    const d_logits = try allocator.alloc(f32, seq_len * vocab_size);
    defer allocator.free(d_logits);
    @memset(d_logits, 0.0);

    const num_targets = valid_len - 1;
    const inv_num_targets: f32 = 1.0 / @as(f32, @floatFromInt(num_targets));
    const token_grad_scale: f32 = loss_scale * inv_num_targets;
    var nll_sum: f32 = 0.0;

    for (1..valid_len) |p| {
        const target = tokens[p];
        const row = logits[p * vocab_size ..][0..vocab_size];
        const d_row = d_logits[p * vocab_size ..][0..vocab_size];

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
        const log_sum_exp = max_val + @log(sum_exp);
        nll_sum += log_sum_exp - row[target];

        const inv_sum = 1.0 / sum_exp;
        for (0..vocab_size) |v| {
            const prob = d_row[v] * inv_sum;
            d_row[v] = (prob - @as(f32, if (v == target) 1.0 else 0.0)) * token_grad_scale;
        }
    }

    const token_nll = nll_sum * inv_num_targets;
    const perplexity = @exp(token_nll);

    // 8. Recursive Consistency Loss L_rec (PHOTON_SPEC §7.1 Eq. 1)
    var per_level_rec: [MAX_LEVELS]f32 = @splat(0.0);
    var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
    var rec_loss: f32 = 0.0;

    const start_lvl: usize = if (loss_cfg.rec_loss_include_token_level) 0 else 1;
    var active_levels_with_data: usize = 0;
    var rec_level_sum: f32 = 0.0;

    for (start_lvl..num_levels) |lvl| {
        const unit_stride = try cfg.cumStride(lvl);
        const num_valid_units = valid_len / unit_stride;
        per_level_chunks[lvl] = num_valid_units;
        if (num_valid_units == 0) continue;

        const d = cfg.decoderDimAt(lvl);
        const pred_all = level_caches[lvl].dec_reconstructions;
        const tgt_all: []const f32 = if (lvl == 0)
            enc_token_inputs
        else
            level_caches[lvl - 1].enc_states;

        var dist_sum: f32 = 0.0;
        for (0..num_valid_units) |k| {
            dist_sum += photon.loss.cosineDistance(
                pred_all[k * d ..][0..d],
                tgt_all[k * d ..][0..d],
                loss_cfg.rec_eps,
            );
        }
        const lvl_mean = dist_sum / @as(f32, @floatFromInt(num_valid_units));
        per_level_rec[lvl] = lvl_mean;
        rec_level_sum += lvl_mean;
        active_levels_with_data += 1;
    }

    if (active_levels_with_data > 0) {
        rec_loss = rec_level_sum / @as(f32, @floatFromInt(active_levels_with_data));
    }

    const total_loss = token_nll + loss_cfg.alpha * rec_loss;

    // -----------------------------------------------------------------------
    // Reverse-Mode Backward Pass
    // -----------------------------------------------------------------------

    const d_enc_token_inputs = try allocator.alloc(f32, seq_len * cfg.d_0_enc);
    defer allocator.free(d_enc_token_inputs);
    @memset(d_enc_token_inputs, 0.0);

    const d_dec_token_inputs = try allocator.alloc(f32, seq_len * d_0_dec);
    defer allocator.free(d_dec_token_inputs);
    @memset(d_dec_token_inputs, 0.0);

    const d_top_shifted_latents = try allocator.alloc(f32, n_top * d_model);
    defer allocator.free(d_top_shifted_latents);
    @memset(d_top_shifted_latents, 0.0);

    const d_dec_recs = try allocator.alloc([]f32, num_levels);
    var ddr_init: usize = 0;
    defer {
        for (d_dec_recs[0..ddr_init]) |s| allocator.free(s);
        allocator.free(d_dec_recs);
    }

    const d_enc_states = try allocator.alloc([]f32, num_levels);
    var des_init: usize = 0;
    defer {
        for (d_enc_states[0..des_init]) |s| allocator.free(s);
        allocator.free(d_enc_states);
    }

    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const d_dec = cfg.decoderDimAt(lvl);
        const s_dec = try allocator.alloc(f32, n_counts[l - 1] * d_dec);
        @memset(s_dec, 0.0);
        d_dec_recs[lvl] = s_dec;
        ddr_init += 1;

        const s_enc = try allocator.alloc(f32, q_counts[l] * d_model);
        @memset(s_enc, 0.0);
        d_enc_states[lvl] = s_enc;
        des_init += 1;
    }

    // B1. LM head backward -> accumulates into `d_dec_recs[0]` and `grads.lm_head`
    linearBackward(
        level_caches[0].dec_reconstructions,
        try weights.lm_head.asSliceConst(f32),
        d_logits,
        seq_len,
        d_0_dec,
        vocab_size,
        d_dec_recs[0],
        try grads.lm_head.asSliceMut(f32),
        null,
    );

    // B2. Recursive consistency loss backward (if alpha > 0)
    if (loss_cfg.alpha > 0.0 and active_levels_with_data > 0) {
        const inv_active = 1.0 / @as(f32, @floatFromInt(active_levels_with_data));
        for (start_lvl..num_levels) |lvl| {
            const num_valid_units = per_level_chunks[lvl];
            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_all = level_caches[lvl].dec_reconstructions;
            const tgt_all: []const f32 = if (lvl == 0)
                enc_token_inputs
            else
                level_caches[lvl - 1].enc_states;
            const d_tgt_all: ?[]f32 = if (loss_cfg.stop_grad_target)
                null
            else if (lvl == 0)
                d_enc_token_inputs
            else
                d_enc_states[lvl - 1];

            const w_rec = loss_scale * loss_cfg.alpha * inv_active / @as(f32, @floatFromInt(num_valid_units));
            for (0..num_valid_units) |k| {
                cosineDistanceBackward(
                    pred_all[k * d ..][0..d],
                    tgt_all[k * d ..][0..d],
                    loss_cfg.rec_eps,
                    w_rec,
                    d_dec_recs[lvl][k * d ..][0..d],
                    if (d_tgt_all) |dt| dt[k * d ..][0..d] else null,
                );
            }
        }
    }

    // B3. Top-down decoder backward — runs in reverse of top-down, i.e., bottom-up `lvl = 0 .. L - 1`
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const d_u = try allocator.alloc(f32, n_curr * r_l * d_dec);
        defer allocator.free(d_u);
        @memset(d_u, 0.0);

        if (lvl == 0) {
            const cache_swa = &level_caches[0].dec_chunk_caches[0];
            const sw = cache_swa.swa.?;
            const pref_rows = sw.prefRows();
            const seq_rows = sw.seqRows();
            const d_lo = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(d_lo);
            const d_li = try allocator.alloc(f32, seq_rows * d_dec);
            defer allocator.free(d_li);
            @memset(d_lo, 0.0);
            @memset(d_li, 0.0);

            @memcpy(d_lo[(r_l - 1) * d_dec .. r_l * d_dec], d_dec_recs[0][0..d_dec]);
            @memcpy(d_lo[pref_rows * d_dec .. seq_rows * d_dec], d_dec_recs[0][d_dec .. seq_len * d_dec]);

            try transformerStackBackward(
                allocator,
                StackConfig.fromPhotonDecoder(cfg, 0),
                weights.levels[0].decoder.layers,
                &weights.levels[0].decoder.final_norm,
                grads.levels[0].decoder.layers,
                &grads.levels[0].decoder.final_norm,
                cache_swa,
                d_lo,
                d_li,
            );

            @memcpy(d_u[0 .. pref_rows * d_dec], d_li[0 .. pref_rows * d_dec]);
            const dst_tok = d_dec_token_inputs[0 .. sw.num_tokens * d_dec];
            const src_tok = d_li[pref_rows * d_dec .. seq_rows * d_dec];
            for (dst_tok, src_tok) |*dv_e, sv_e| dv_e.* += sv_e;
        } else {
            const max_local_len = r_l + c_l - 1;
            const d_local_out = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(d_local_out);
            const d_local_in = try allocator.alloc(f32, max_local_len * d_dec);
            defer allocator.free(d_local_in);

            const d_hist_stream: []f32 = d_enc_states[lvl - 1];

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;

                const d_lo = d_local_out[0 .. local_len * d_dec];
                const d_li = d_local_in[0 .. local_len * d_dec];
                @memset(d_lo, 0.0);
                @memset(d_li, 0.0);

                const start_off = (r_l - 1) * d_dec;
                @memcpy(
                    d_lo[start_off .. start_off + m * d_dec],
                    d_dec_recs[lvl][base * d_dec .. (base + m) * d_dec],
                );

                try transformerStackBackward(
                    allocator,
                    StackConfig.fromPhotonDecoder(cfg, lvl),
                    weights.levels[lvl].decoder.layers,
                    &weights.levels[lvl].decoder.final_norm,
                    grads.levels[lvl].decoder.layers,
                    &grads.levels[lvl].decoder.final_norm,
                    &level_caches[lvl].dec_chunk_caches[g0],
                    d_lo,
                    d_li,
                );

                @memcpy(
                    d_u[g0 * r_l * d_dec ..][0 .. r_l * d_dec],
                    d_li[0 .. r_l * d_dec],
                );
                if (m > 1) {
                    const dst_hist = d_hist_stream[base * d_dec .. (base + m - 1) * d_dec];
                    const src_hist = d_li[r_l * d_dec .. local_len * d_dec];
                    for (0..dst_hist.len) |i| {
                        dst_hist[i] += src_hist[i];
                    }
                }
            }
        }

        // Converter backward -> accumulates into `d_top_shifted_latents` (top) or `d_dec_recs[lvl + 1]`
        const cond_latents: []const f32 = if (lvl == top_lvl)
            top_shifted_latents
        else
            level_caches[lvl + 1].dec_reconstructions;
        const d_cond_accum: []f32 = if (lvl == top_lvl)
            d_top_shifted_latents
        else
            d_dec_recs[lvl + 1];

        linearBackward(
            cond_latents,
            try weights.levels[lvl].converter.weight.asSliceConst(f32),
            d_u,
            n_curr,
            d_model,
            r_l * d_dec,
            d_cond_accum,
            try grads.levels[lvl].converter.weight.asSliceMut(f32),
            try grads.levels[lvl].converter.bias.asSliceMut(f32),
        );
    }

    // B4. Top-level shift backward
    if (grads.start_latent) |*g_sl| {
        const g_sl_s = try g_sl.asSliceMut(f32);
        for (0..d_model) |i| {
            g_sl_s[i] += d_top_shifted_latents[i];
        }
    }
    if (n_top > 1) {
        const d_x_top = d_enc_states[top_lvl];
        for (0..(n_top - 1) * d_model) |i| {
            d_x_top[i] += d_top_shifted_latents[d_model + i];
        }
    }

    // B5. Bottom-up encoder backward — runs in reverse of bottom-up, i.e., top-down `lvl = L - 1 .. 0`
    var enc_lvl_rev: usize = num_levels;
    while (enc_lvl_rev > 0) {
        enc_lvl_rev -= 1;
        const lvl = enc_lvl_rev;
        const l = lvl + 1;
        const num_full = q_counts[l];
        if (num_full == 0) continue;

        const d_agg = try allocator.alloc(f32, num_full * d_model);
        defer allocator.free(d_agg);
        @memset(d_agg, 0.0);

        try transformerStackBackward(
            allocator,
            StackConfig.fromPhotonEncoder(cfg, lvl),
            weights.levels[lvl].encoder.layers,
            &weights.levels[lvl].encoder.final_norm,
            grads.levels[lvl].encoder.layers,
            &grads.levels[lvl].encoder.final_norm,
            &level_caches[lvl].enc_stack_cache.?,
            d_enc_states[lvl],
            d_agg,
        );

        const prev_enc: []const f32 = if (lvl == 0)
            enc_token_inputs
        else
            level_caches[lvl - 1].enc_states;
        const d_prev_enc: []f32 = if (lvl == 0)
            d_enc_token_inputs
        else
            d_enc_states[lvl - 1];

        try chunkerBackward(
            allocator,
            &weights.levels[lvl].chunker,
            &grads.levels[lvl].chunker,
            &level_caches[lvl].chunker_cache,
            prev_enc,
            d_agg,
            d_model,
            d_prev_enc,
        );
    }

    // B6. Embedding lookup backward
    const g_enc_emb = try grads.enc_embed.asSliceMut(f32);
    const g_dec_emb = try grads.dec_embed.asSliceMut(f32);
    for (tokens, 0..) |tok, p| {
        const enc_dst = g_enc_emb[@as(usize, tok) * cfg.d_0_enc ..][0..cfg.d_0_enc];
        const enc_src = d_enc_token_inputs[p * cfg.d_0_enc ..][0..cfg.d_0_enc];
        for (0..cfg.d_0_enc) |i| enc_dst[i] += enc_src[i];

        const dec_dst = g_dec_emb[@as(usize, tok) * d_0_dec ..][0..d_0_dec];
        const dec_src = d_dec_token_inputs[p * d_0_dec ..][0..d_0_dec];
        for (0..d_0_dec) |i| dec_dst[i] += dec_src[i];
    }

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

// ---------------------------------------------------------------------------
// Parameter / Gradient Collection & Utility Helpers
// ---------------------------------------------------------------------------

pub fn appendStackParamGradSlices(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(ParamGradSlice),
    w_layers: []TransformerLayerWeights,
    w_final_norm: *HostTensor,
    g_layers: []TransformerLayerWeights,
    g_final_norm: *HostTensor,
    comptime prefix: []const u8,
) Error!void {
    for (w_layers, g_layers) |*wl, *gl| {
        try list.append(allocator, .{ .param = try wl.attn_norm.asSliceMut(f32), .grad = try gl.attn_norm.asSliceMut(f32), .decay = false, .name = prefix ++ ".attn_norm" });
        try list.append(allocator, .{ .param = try wl.w_q.asSliceMut(f32), .grad = try gl.w_q.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_q" });
        try list.append(allocator, .{ .param = try wl.w_k.asSliceMut(f32), .grad = try gl.w_k.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_k" });
        try list.append(allocator, .{ .param = try wl.w_v.asSliceMut(f32), .grad = try gl.w_v.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_v" });
        try list.append(allocator, .{ .param = try wl.w_o.asSliceMut(f32), .grad = try gl.w_o.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_o" });
        try list.append(allocator, .{ .param = try wl.ffn_norm.asSliceMut(f32), .grad = try gl.ffn_norm.asSliceMut(f32), .decay = false, .name = prefix ++ ".ffn_norm" });
        try list.append(allocator, .{ .param = try wl.w_gate.asSliceMut(f32), .grad = try gl.w_gate.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_gate" });
        try list.append(allocator, .{ .param = try wl.w_up.asSliceMut(f32), .grad = try gl.w_up.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_up" });
        try list.append(allocator, .{ .param = try wl.w_down.asSliceMut(f32), .grad = try gl.w_down.asSliceMut(f32), .decay = true, .name = prefix ++ ".w_down" });
    }
    try list.append(allocator, .{
        .param = try w_final_norm.asSliceMut(f32),
        .grad = try g_final_norm.asSliceMut(f32),
        .decay = false,
        .name = prefix ++ ".final_norm",
    });
}

/// Collects every trainable parameter slice paired with its gradient slice for a PHOTON model.
pub fn collectPhotonParamGrads(
    allocator: std.mem.Allocator,
    weights: *PhotonWeights,
    grads: *PhotonWeights,
) Error![]ParamGradSlice {
    var list: std.ArrayList(ParamGradSlice) = .empty;
    errdefer list.deinit(allocator);

    try list.append(allocator, .{ .param = try weights.enc_embed.asSliceMut(f32), .grad = try grads.enc_embed.asSliceMut(f32), .decay = true, .name = "enc_embed" });
    try list.append(allocator, .{ .param = try weights.dec_embed.asSliceMut(f32), .grad = try grads.dec_embed.asSliceMut(f32), .decay = true, .name = "dec_embed" });
    try list.append(allocator, .{ .param = try weights.lm_head.asSliceMut(f32), .grad = try grads.lm_head.asSliceMut(f32), .decay = true, .name = "lm_head" });
    if (weights.start_latent) |*w_sl| {
        const g_sl = &grads.start_latent.?;
        try list.append(allocator, .{ .param = try w_sl.asSliceMut(f32), .grad = try g_sl.asSliceMut(f32), .decay = false, .name = "start_latent" });
    }

    for (weights.levels, grads.levels) |*wl, *gl| {
        switch (wl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*wc| {
                const gc = &gl.chunker.rmsnorm_linear;
                try list.append(allocator, .{ .param = try wc.norm_weight.asSliceMut(f32), .grad = try gc.norm_weight.asSliceMut(f32), .decay = false, .name = "chunker.norm" });
                try list.append(allocator, .{ .param = try wc.proj_weight.asSliceMut(f32), .grad = try gc.proj_weight.asSliceMut(f32), .decay = true, .name = "chunker.proj_weight" });
                try list.append(allocator, .{ .param = try wc.proj_bias.asSliceMut(f32), .grad = try gc.proj_bias.asSliceMut(f32), .decay = false, .name = "chunker.proj_bias" });
            },
            .pos_linear => |*wc| {
                const gc = &gl.chunker.pos_linear;
                try list.append(allocator, .{ .param = try wc.pos_emb.asSliceMut(f32), .grad = try gc.pos_emb.asSliceMut(f32), .decay = false, .name = "chunker.pos_emb" });
                try list.append(allocator, .{ .param = try wc.proj_weight.asSliceMut(f32), .grad = try gc.proj_weight.asSliceMut(f32), .decay = true, .name = "chunker.proj_weight" });
                try list.append(allocator, .{ .param = try wc.proj_bias.asSliceMut(f32), .grad = try gc.proj_bias.asSliceMut(f32), .decay = false, .name = "chunker.proj_bias" });
            },
            .linear => |*wc| {
                const gc = &gl.chunker.linear;
                try list.append(allocator, .{ .param = try wc.proj_weight.asSliceMut(f32), .grad = try gc.proj_weight.asSliceMut(f32), .decay = true, .name = "chunker.proj_weight" });
                try list.append(allocator, .{ .param = try wc.proj_bias.asSliceMut(f32), .grad = try gc.proj_bias.asSliceMut(f32), .decay = false, .name = "chunker.proj_bias" });
            },
        }
        try appendStackParamGradSlices(allocator, &list, wl.encoder.layers, &wl.encoder.final_norm, gl.encoder.layers, &gl.encoder.final_norm, "encoder");
        try list.append(allocator, .{ .param = try wl.converter.weight.asSliceMut(f32), .grad = try gl.converter.weight.asSliceMut(f32), .decay = true, .name = "converter.weight" });
        try list.append(allocator, .{ .param = try wl.converter.bias.asSliceMut(f32), .grad = try gl.converter.bias.asSliceMut(f32), .decay = false, .name = "converter.bias" });
        try appendStackParamGradSlices(allocator, &list, wl.decoder.layers, &wl.decoder.final_norm, gl.decoder.layers, &gl.decoder.final_norm, "decoder");
    }

    return list.toOwnedSlice(allocator);
}

pub fn zeroGrads(pairs: []const ParamGradSlice) void {
    for (pairs) |p| {
        @memset(p.grad, 0.0);
    }
}

pub fn gradNormL2(pairs: []const ParamGradSlice) f64 {
    const V = 4;
    const VF32 = @Vector(V, f32);
    const VF64 = @Vector(V, f64);
    var vacc: VF64 = @splat(0.0);
    var sum_sq: f64 = 0.0;
    for (pairs) |p| {
        const g = p.grad;
        const vec_end = g.len - (g.len % V);
        var i: usize = 0;
        while (i < vec_end) : (i += V) {
            const gf: VF64 = @floatCast(@as(VF32, g[i..][0..V].*));
            vacc = @mulAdd(VF64, gf, gf, vacc);
        }
        while (i < g.len) : (i += 1) {
            const gf: f64 = @floatCast(g[i]);
            sum_sq += gf * gf;
        }
    }
    sum_sq += @reduce(.Add, vacc);
    return @sqrt(sum_sq);
}

pub fn clipGrads(pairs: []const ParamGradSlice, max_norm: f32) f64 {
    const norm = gradNormL2(pairs);
    if (max_norm > 0.0 and norm > @as(f64, @floatCast(max_norm))) {
        const scale: f32 = @floatCast(@as(f64, @floatCast(max_norm)) / norm);
        const V = 8;
        const VF = @Vector(V, f32);
        const vscale: VF = @splat(scale);
        for (pairs) |p| {
            const g = p.grad;
            const vec_end = g.len - (g.len % V);
            var i: usize = 0;
            while (i < vec_end) : (i += V) {
                g[i..][0..V].* = @as(VF, g[i..][0..V].*) * vscale;
            }
            while (i < g.len) : (i += 1) {
                g[i] *= scale;
            }
        }
    }
    return norm;
}

pub fn stackGradNormL2(stack: *const TransformerStackWeights) Error!f64 {
    var sum_sq: f64 = 0.0;
    for (try stack.final_norm.asSliceConst(f32)) |v| sum_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
    for (stack.layers) |*l| {
        const tensors = [_]*const HostTensor{
            &l.attn_norm,
            &l.w_q,
            &l.w_k,
            &l.w_v,
            &l.w_o,
            &l.ffn_norm,
            &l.w_gate,
            &l.w_up,
            &l.w_down,
        };
        for (tensors) |t| {
            for (try t.asSliceConst(f32)) |v| {
                const vf: f64 = @floatCast(v);
                sum_sq += vf * vf;
            }
        }
    }
    return @sqrt(sum_sq);
}
