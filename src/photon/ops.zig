const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");

const PhotonConfig = config_mod.PhotonConfig;
const Error = config_mod.Error;
const TransformerStackWeights = weights_mod.TransformerStackWeights;
const ChunkerWeights = weights_mod.ChunkerWeights;
const ConverterWeights = weights_mod.ConverterWeights;

/// Scalar FP32 RMSNorm on a single vector `x` of length `d` (PHOTON_SPEC §3.1).
pub fn rmsNormVec(x: []const f32, weight: []const f32, eps: f32, out: []f32) void {
    const d = x.len;
    std.debug.assert(weight.len == d and out.len == d and d > 0);

    var sum_sq: f32 = 0.0;
    for (x) |v| {
        sum_sq += v * v;
    }
    const mean_sq = sum_sq / @as(f32, @floatFromInt(d));
    const inv_rms: f32 = 1.0 / @sqrt(mean_sq + eps);

    for (0..d) |i| {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Row-wise FP32 RMSNorm on `[rows, dim]`.
pub fn rmsNormRows(x: []const f32, weight: []const f32, eps: f32, rows: usize, dim: usize, out: []f32) void {
    std.debug.assert(x.len == rows * dim and out.len == rows * dim and weight.len == dim);
    for (0..rows) |r| {
        const off = r * dim;
        rmsNormVec(x[off .. off + dim], weight, eps, out[off .. off + dim]);
    }
}

/// Applies canonical half-split LLaMA RoPE in-place to `[seq_len, n_heads, head_dim]`
/// at positions `pos_offset + 0 .. pos_offset + seq_len - 1`.
/// `head_dim` must be even.
pub fn applyRopeInPlace(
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
    const inv_head_dim: f32 = 1.0 / @as(f32, @floatFromInt(head_dim));

    for (0..seq_len) |s| {
        const pos_f: f32 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half) |i| {
                const exponent: f32 = @as(f32, @floatFromInt(2 * i)) * inv_head_dim;
                const inv_freq: f32 = 1.0 / std.math.pow(f32, rope_theta, exponent);
                const angle = pos_f * inv_freq;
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

/// Deterministic FP32 linear projection: `out = x @ weight^T + bias`
/// `x`: `[rows, in_dim]`, `weight`: `[out_dim, in_dim]`, `bias`: optional `[out_dim]`, `out`: `[rows, out_dim]`.
pub fn linear(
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

    for (0..rows) |r| {
        const x_row = x[r * in_dim .. (r + 1) * in_dim];
        const out_row = out[r * out_dim .. (r + 1) * out_dim];
        for (0..out_dim) |o| {
            const w_row = weight[o * in_dim .. (o + 1) * in_dim];
            var acc: f32 = if (bias) |b| b[o] else 0.0;
            for (0..in_dim) |k| {
                acc += x_row[k] * w_row[k];
            }
            out_row[o] = acc;
        }
    }
}

/// Deterministic FP32 SwiGLU FFN: `W_down(SiLU(W_gate u) * (W_up u))` (PHOTON_SPEC §3.1).
pub fn swigluFfn(
    allocator: std.mem.Allocator,
    u: []const f32,
    w_gate: []const f32,
    w_up: []const f32,
    w_down: []const f32,
    rows: usize,
    d_model: usize,
    d_ff: usize,
    out: []f32,
) Error!void {
    std.debug.assert(u.len == rows * d_model and out.len == rows * d_model);
    if (rows == 0) return;

    const gate = try allocator.alloc(f32, rows * d_ff);
    defer allocator.free(gate);
    const up = try allocator.alloc(f32, rows * d_ff);
    defer allocator.free(up);

    linear(u, w_gate, null, rows, d_model, d_ff, gate);
    linear(u, w_up, null, rows, d_model, d_ff, up);

    for (0..rows * d_ff) |i| {
        const g = gate[i];
        const silu_g = g / (1.0 + @exp(-g));
        gate[i] = silu_g * up[i];
    }

    linear(gate, w_down, null, rows, d_ff, d_model, out);
}

/// Deterministic FP32 causal multi-head / GQA scaled dot-product attention with RoPE
/// and output projection `W_o`.
/// Causal mask strictly restricts query position `q` to key positions `k <= q`
/// (summation order is independent of `seq_len` for bit-identical prefix causality).
pub fn causalAttention(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_q: []const f32,
    w_k: []const f32,
    w_v: []const f32,
    w_o: []const f32,
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    out: []f32,
) Error!void {
    std.debug.assert(x.len == seq_len * d_model and out.len == seq_len * d_model);
    if (seq_len == 0) return;

    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const q_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx_buf);
    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    linear(x, w_q, null, seq_len, d_model, q_dim, q_buf);
    linear(x, w_k, null, seq_len, d_model, kv_dim, k_buf);
    linear(x, w_v, null, seq_len, d_model, kv_dim, v_buf);

    applyRopeInPlace(q_buf, seq_len, n_heads, head_dim, pos_offset, rope_theta);
    applyRopeInPlace(k_buf, seq_len, n_kv_heads, head_dim, pos_offset, rope_theta);

    for (0..seq_len) |q_pos| {
        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const q_vec = q_buf[(q_pos * n_heads + h) * head_dim ..][0..head_dim];

            // Causal attention: strictly attend only to keys `0 .. q_pos` inclusive.
            var max_score: f32 = -std.math.inf(f32);
            for (0..q_pos + 1) |k_pos| {
                const k_vec = k_buf[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| {
                    dot += q_vec[d] * k_vec[d];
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

            const out_head = ctx_buf[(q_pos * n_heads + h) * head_dim ..][0..head_dim];
            @memset(out_head, 0.0);
            for (0..q_pos + 1) |k_pos| {
                const prob = scores[k_pos] * inv_sum;
                const v_vec = v_buf[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| {
                    out_head[d] += prob * v_vec[d];
                }
            }
        }
    }

    linear(ctx_buf, w_o, null, seq_len, q_dim, d_model, out);
}

/// Runs an `N`-layer pre-norm LLaMA causal Transformer stack + final RMSNorm (PHOTON_SPEC §3.1).
/// `input` and `out` have shape `[seq_len, d_model]`.
pub fn transformerStackForward(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    input: []const f32,
    seq_len: usize,
    pos_offset: usize,
    out: []f32,
) Error!void {
    const d = cfg.d_model;
    std.debug.assert(input.len == seq_len * d and out.len == seq_len * d);
    if (seq_len == 0) return;

    const h = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(h);
    const normed = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(normed);
    const sub_out = try allocator.alloc(f32, seq_len * d);
    defer allocator.free(sub_out);

    @memcpy(h, input);

    for (stack.layers) |*layer| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        const w_q = try layer.w_q.asSliceConst(f32);
        const w_k = try layer.w_k.asSliceConst(f32);
        const w_v = try layer.w_v.asSliceConst(f32);
        const w_o = try layer.w_o.asSliceConst(f32);

        rmsNormRows(h, attn_norm, cfg.norm_eps, seq_len, d, normed);
        try causalAttention(
            allocator,
            normed,
            w_q,
            w_k,
            w_v,
            w_o,
            seq_len,
            d,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            pos_offset,
            cfg.rope_theta,
            sub_out,
        );
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
        }

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
        const w_gate = try layer.w_gate.asSliceConst(f32);
        const w_up = try layer.w_up.asSliceConst(f32);
        const w_down = try layer.w_down.asSliceConst(f32);

        rmsNormRows(h, ffn_norm, cfg.norm_eps, seq_len, d, normed);
        try swigluFfn(allocator, normed, w_gate, w_up, w_down, seq_len, d, cfg.d_ff, sub_out);
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
        }
    }

    const final_norm = try stack.final_norm.asSliceConst(f32);
    rmsNormRows(h, final_norm, cfg.norm_eps, seq_len, d, out);
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Causal multi-head / GQA attention for LPT Recursion-1 shared-KV loops (ADR-0004):
/// computes only `Q_r = RoPE(x @ W_q^T)` and attends causally (`0..q_pos`) against
/// precomputed loop-0 rotated keys `k_shared` and values `v_shared` (`[seq_len, kv_dim]`).
pub fn causalAttentionSharedKv(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_q: []const f32,
    k_shared: []const f32,
    v_shared: []const f32,
    w_o: []const f32,
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    out: []f32,
) Error!void {
    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    std.debug.assert(x.len == seq_len * d_model);
    std.debug.assert(k_shared.len == seq_len * kv_dim);
    std.debug.assert(v_shared.len == seq_len * kv_dim);
    std.debug.assert(out.len == seq_len * d_model);

    const q = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q);
    const ctx = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx);
    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    linear(x, w_q, null, seq_len, d_model, q_dim, q);
    applyRopeInPlace(q, seq_len, n_heads, head_dim, pos_offset, rope_theta);

    for (0..seq_len) |q_pos| {
        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const q_vec = q[(q_pos * n_heads + h) * head_dim ..][0..head_dim];

            var max_score: f32 = -std.math.inf(f32);
            for (0..q_pos + 1) |k_pos| {
                const k_vec = k_shared[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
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

            const out_head = ctx[(q_pos * n_heads + h) * head_dim ..][0..head_dim];
            @memset(out_head, 0.0);
            for (0..q_pos + 1) |k_pos| {
                const prob = scores[k_pos] * inv_sum;
                const v_vec = v_shared[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
            }
        }
    }

    linear(ctx, w_o, null, seq_len, q_dim, d_model, out);
}

/// Looped top coarse encoder `enc[L]` with LPT Recursion-1 Shared KV (ADR-0004):
/// - Loop `r = 0`: full encoder stack on `h_0 = input`, capturing rotated `K_0, V_0` per layer -> `h_1`.
/// - Loops `r = 1 .. R - 1`: `x_in = (1 - g_in) * h_0 + g_in * h_r`, query-only shared-KV attention
///   against `K_0, V_0` + FFN + `final_norm` -> `enc_out_r`, `h_{r+1} = h_r + g_out * (enc_out_r - h_r)`.
pub fn loopedEncoderStackForward(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const weights_mod.TransformerStackWeights,
    input: []const f32,
    seq_len: usize,
    pos_offset: usize,
    in_alpha: f32,
    out_alpha: f32,
    out: []f32,
) Error!void {
    const loops: usize = cfg.top_encoder_loops;
    if (loops <= 1) {
        return transformerStackForward(allocator, cfg, stack, input, seq_len, pos_offset, out);
    }

    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const elems = seq_len * d;
    std.debug.assert(input.len == elems and out.len == elems);

    const g_in = sigmoid(in_alpha);
    const g_out = std.math.tanh(out_alpha);

    const layer_kv_elems = seq_len * kv_dim;
    const k_shared = try allocator.alloc(f32, cfg.n_layers * layer_kv_elems);
    defer allocator.free(k_shared);
    const v_shared = try allocator.alloc(f32, cfg.n_layers * layer_kv_elems);
    defer allocator.free(v_shared);

    const h_cur = try allocator.alloc(f32, elems);
    defer allocator.free(h_cur);
    const work = try allocator.alloc(f32, elems);
    defer allocator.free(work);
    const normed = try allocator.alloc(f32, elems);
    defer allocator.free(normed);
    const sub_out = try allocator.alloc(f32, elems);
    defer allocator.free(sub_out);
    const enc_out = try allocator.alloc(f32, elems);
    defer allocator.free(enc_out);

    const q_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q_buf);
    const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx_buf);
    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    const final_norm = try stack.final_norm.asSliceConst(f32);

    // Loop r = 0: full stack capturing rotated K_0 and V_0 per layer -> h_1 in `h_cur`.
    @memcpy(work, input);
    for (stack.layers, 0..) |*layer, li| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        const w_q = try layer.w_q.asSliceConst(f32);
        const w_k = try layer.w_k.asSliceConst(f32);
        const w_v = try layer.w_v.asSliceConst(f32);
        const w_o = try layer.w_o.asSliceConst(f32);

        rmsNormRows(work, attn_norm, cfg.norm_eps, seq_len, d, normed);

        const k_layer = k_shared[li * layer_kv_elems .. (li + 1) * layer_kv_elems];
        const v_layer = v_shared[li * layer_kv_elems .. (li + 1) * layer_kv_elems];
        linear(normed, w_q, null, seq_len, d, q_dim, q_buf);
        linear(normed, w_k, null, seq_len, d, kv_dim, k_layer);
        linear(normed, w_v, null, seq_len, d, kv_dim, v_layer);

        applyRopeInPlace(q_buf, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
        applyRopeInPlace(k_layer, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta);

        for (0..seq_len) |q_pos| {
            for (0..cfg.n_heads) |h| {
                const kv_h = h / group_size;
                const q_vec = q_buf[(q_pos * cfg.n_heads + h) * cfg.head_dim ..][0..cfg.head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..q_pos + 1) |k_pos| {
                    const k_vec = k_layer[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    var dot: f32 = 0.0;
                    for (0..cfg.head_dim) |di| dot += q_vec[di] * k_vec[di];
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

                const out_head = ctx_buf[(q_pos * cfg.n_heads + h) * cfg.head_dim ..][0..cfg.head_dim];
                @memset(out_head, 0.0);
                for (0..q_pos + 1) |k_pos| {
                    const prob = scores[k_pos] * inv_sum;
                    const v_vec = v_layer[(k_pos * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                    for (0..cfg.head_dim) |di| out_head[di] += prob * v_vec[di];
                }
            }
        }

        linear(ctx_buf, w_o, null, seq_len, q_dim, d, sub_out);
        for (0..elems) |i| work[i] += sub_out[i];

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
        const w_gate = try layer.w_gate.asSliceConst(f32);
        const w_up = try layer.w_up.asSliceConst(f32);
        const w_down = try layer.w_down.asSliceConst(f32);

        rmsNormRows(work, ffn_norm, cfg.norm_eps, seq_len, d, normed);
        try swigluFfn(allocator, normed, w_gate, w_up, w_down, seq_len, d, cfg.d_ff, sub_out);
        for (0..elems) |i| work[i] += sub_out[i];
    }
    rmsNormRows(work, final_norm, cfg.norm_eps, seq_len, d, h_cur);

    // Loops r = 1 .. R - 1: LPT Recursion-1 shared-KV passes.
    for (1..loops) |_| {
        const one_minus_gin = 1.0 - g_in;
        for (0..elems) |i| {
            work[i] = one_minus_gin * input[i] + g_in * h_cur[i];
        }

        for (stack.layers, 0..) |*layer, li| {
            const attn_norm = try layer.attn_norm.asSliceConst(f32);
            const w_q = try layer.w_q.asSliceConst(f32);
            const w_o = try layer.w_o.asSliceConst(f32);
            const k_layer = k_shared[li * layer_kv_elems .. (li + 1) * layer_kv_elems];
            const v_layer = v_shared[li * layer_kv_elems .. (li + 1) * layer_kv_elems];

            rmsNormRows(work, attn_norm, cfg.norm_eps, seq_len, d, normed);
            try causalAttentionSharedKv(
                allocator,
                normed,
                w_q,
                k_layer,
                v_layer,
                w_o,
                seq_len,
                d,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                pos_offset,
                cfg.rope_theta,
                sub_out,
            );
            for (0..elems) |i| work[i] += sub_out[i];

            const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
            const w_gate = try layer.w_gate.asSliceConst(f32);
            const w_up = try layer.w_up.asSliceConst(f32);
            const w_down = try layer.w_down.asSliceConst(f32);

            rmsNormRows(work, ffn_norm, cfg.norm_eps, seq_len, d, normed);
            try swigluFfn(allocator, normed, w_gate, w_up, w_down, seq_len, d, cfg.d_ff, sub_out);
            for (0..elems) |i| work[i] += sub_out[i];
        }

        rmsNormRows(work, final_norm, cfg.norm_eps, seq_len, d, enc_out);
        for (0..elems) |i| {
            h_cur[i] = h_cur[i] + g_out * (enc_out[i] - h_cur[i]);
        }
    }

    @memcpy(out, h_cur);
}

/// Optional per-layer KV capture buffers populated by `swaDecoderStackForward` during cached prefill.
/// - `last_pref_k` / `last_pref_v`: `[n_layers, r_1, kv_dim]` capturing the final chunk's ephemeral prefix KV.
/// - `swa_ring_k` / `swa_ring_v`: `[n_layers, W + 1, kv_dim]` capturing the tail `min(num_tokens, W + 1)` token KVs
///   at ring slots `p % (W + 1)`.
pub const SwaKvCapture = struct {
    last_pref_k: ?[]f32 = null,
    last_pref_v: ?[]f32 = null,
    last_pref_stride: usize = 0,
    swa_ring_k: ?[]f32 = null,
    swa_ring_v: ?[]f32 = null,
    swa_ring_stride: usize = 0,
    /// Optional explicit ring capacity (`0` defaults to `swa_window + 1`; set to `W + 1 + K` when MTP is active).
    swa_ring_cap: usize = 0,
};

/// Single-layer split-region SWA attention for `dec[1]` (ADR-0002):
/// - Ephemeral prefix `U_k[0..r_1-1]` uses RoPE `k * c_1 + r` and self-attends strictly causally within `0..r`.
/// - Token `t[p]` (`k = p / c_1`) uses RoPE `p + r_1` and attends causally to:
///   1. `U_k[0..r_1-1]` (`r_1` slots)
///   2. `t[max(0, p - W)..p]` (inclusive, `<= W + 1` slots)
///   in exact chronological order `[prefix 0..r_1-1, tokens q_start..p]`.
pub fn swaSplitRegionAttentionLayer(
    allocator: std.mem.Allocator,
    norm_pref: []const f32,
    norm_tok: []const f32,
    w_q: []const f32,
    w_k: []const f32,
    w_v: []const f32,
    w_o: []const f32,
    num_chunks: usize,
    r_1: usize,
    c_1: usize,
    num_tokens: usize,
    swa_window: usize,
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    out_pref: []f32,
    out_tok: []f32,
    capture: ?SwaKvCapture,
    layer_idx: usize,
) Error!void {
    std.debug.assert(num_chunks >= 1 and r_1 >= 1 and c_1 >= 1 and swa_window >= 1);
    const total_pref_rows = num_chunks * r_1;
    std.debug.assert(norm_pref.len == total_pref_rows * d_model and out_pref.len == total_pref_rows * d_model);
    std.debug.assert(norm_tok.len == num_tokens * d_model and out_tok.len == num_tokens * d_model);

    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const ring_cap = swa_window + 1;

    const q_pref = try allocator.alloc(f32, total_pref_rows * q_dim);
    defer allocator.free(q_pref);
    const k_pref = try allocator.alloc(f32, total_pref_rows * kv_dim);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, total_pref_rows * kv_dim);
    defer allocator.free(v_pref);
    const ctx_pref = try allocator.alloc(f32, total_pref_rows * q_dim);
    defer allocator.free(ctx_pref);

    linear(norm_pref, w_q, null, total_pref_rows, d_model, q_dim, q_pref);
    linear(norm_pref, w_k, null, total_pref_rows, d_model, kv_dim, k_pref);
    linear(norm_pref, w_v, null, total_pref_rows, d_model, kv_dim, v_pref);

    for (0..num_chunks) |k| {
        const q_off = k * r_1 * q_dim;
        const kv_off = k * r_1 * kv_dim;
        applyRopeInPlace(q_pref[q_off .. q_off + r_1 * q_dim], r_1, n_heads, head_dim, k * c_1, rope_theta);
        applyRopeInPlace(k_pref[kv_off .. kv_off + r_1 * kv_dim], r_1, n_kv_heads, head_dim, k * c_1, rope_theta);
    }

    const q_tok = try allocator.alloc(f32, num_tokens * q_dim);
    defer allocator.free(q_tok);
    const k_tok = try allocator.alloc(f32, num_tokens * kv_dim);
    defer allocator.free(k_tok);
    const v_tok = try allocator.alloc(f32, num_tokens * kv_dim);
    defer allocator.free(v_tok);
    const ctx_tok = try allocator.alloc(f32, num_tokens * q_dim);
    defer allocator.free(ctx_tok);

    if (num_tokens > 0) {
        linear(norm_tok, w_q, null, num_tokens, d_model, q_dim, q_tok);
        linear(norm_tok, w_k, null, num_tokens, d_model, kv_dim, k_tok);
        linear(norm_tok, w_v, null, num_tokens, d_model, kv_dim, v_tok);
        applyRopeInPlace(q_tok, num_tokens, n_heads, head_dim, r_1, rope_theta);
        applyRopeInPlace(k_tok, num_tokens, n_kv_heads, head_dim, r_1, rope_theta);
    }

    if (capture) |cap| {
        if (cap.last_pref_k) |dst_k| {
            const dst_v = cap.last_pref_v.?;
            const src_off = (num_chunks - 1) * r_1 * kv_dim;
            const dst_off = layer_idx * cap.last_pref_stride;
            @memcpy(dst_k[dst_off .. dst_off + r_1 * kv_dim], k_pref[src_off .. src_off + r_1 * kv_dim]);
            @memcpy(dst_v[dst_off .. dst_off + r_1 * kv_dim], v_pref[src_off .. src_off + r_1 * kv_dim]);
        }
        if (cap.swa_ring_k) |dst_rk| {
            if (num_tokens > 0) {
                const dst_rv = cap.swa_ring_v.?;
                const dst_layer_off = layer_idx * cap.swa_ring_stride;
                const cap_ring = if (cap.swa_ring_cap > 0) cap.swa_ring_cap else ring_cap;
                const tail_start: usize = if (num_tokens > cap_ring) num_tokens - cap_ring else 0;
                for (tail_start..num_tokens) |p| {
                    const slot = p % cap_ring;
                    const src_off = p * kv_dim;
                    const dst_off = dst_layer_off + slot * kv_dim;
                    @memcpy(dst_rk[dst_off .. dst_off + kv_dim], k_tok[src_off .. src_off + kv_dim]);
                    @memcpy(dst_rv[dst_off .. dst_off + kv_dim], v_tok[src_off .. src_off + kv_dim]);
                }
            }
        }
    }

    const max_keys = r_1 + ring_cap;
    const scores = try allocator.alloc(f32, max_keys);
    defer allocator.free(scores);

    // 1. Ephemeral prefix causal self-attention within each chunk k (0..r).
    for (0..num_chunks) |k| {
        const pref_q_base = k * r_1 * q_dim;
        const pref_kv_base = k * r_1 * kv_dim;
        for (0..r_1) |r| {
            for (0..n_heads) |h| {
                const kv_h = h / group_size;
                const q_vec = q_pref[pref_q_base + (r * n_heads + h) * head_dim ..][0..head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..r + 1) |kr| {
                    const k_vec = k_pref[pref_kv_base + (kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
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

                const out_head = ctx_pref[pref_q_base + (r * n_heads + h) * head_dim ..][0..head_dim];
                @memset(out_head, 0.0);
                for (0..r + 1) |kr| {
                    const prob = scores[kr] * inv_sum;
                    const v_vec = v_pref[pref_kv_base + (kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
                }
            }
        }
    }

    // 2. Token split-region SWA attention: Region 1 = U_k[0..r_1-1], Region 2 = t[max(0, p-W)..p].
    for (0..num_tokens) |p| {
        const k = p / c_1;
        const pref_kv_base = k * r_1 * kv_dim;
        const q_start: usize = if (p > swa_window) p - swa_window else 0;
        const tok_keys = p - q_start + 1;
        const total_keys = r_1 + tok_keys;

        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const q_vec = q_tok[(p * n_heads + h) * head_dim ..][0..head_dim];

            var max_score: f32 = -std.math.inf(f32);
            for (0..r_1) |kr| {
                const k_vec = k_pref[pref_kv_base + (kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                const s = dot * scale;
                scores[kr] = s;
                if (s > max_score) max_score = s;
            }
            for (0..tok_keys) |ti| {
                const q_pos = q_start + ti;
                const k_vec = k_tok[(q_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                const s = dot * scale;
                scores[r_1 + ti] = s;
                if (s > max_score) max_score = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..total_keys) |idx| {
                const e = @exp(scores[idx] - max_score);
                scores[idx] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / sum_exp;

            const out_head = ctx_tok[(p * n_heads + h) * head_dim ..][0..head_dim];
            @memset(out_head, 0.0);
            for (0..r_1) |kr| {
                const prob = scores[kr] * inv_sum;
                const v_vec = v_pref[pref_kv_base + (kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
            }
            for (0..tok_keys) |ti| {
                const q_pos = q_start + ti;
                const prob = scores[r_1 + ti] * inv_sum;
                const v_vec = v_tok[(q_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
            }
        }
    }

    linear(ctx_pref, w_o, null, total_pref_rows, q_dim, d_model, out_pref);
    if (num_tokens > 0) {
        linear(ctx_tok, w_o, null, num_tokens, q_dim, d_model, out_tok);
    }
}

/// Full `N`-layer `dec[1]` stack with split-region SWA (`W = cfg.local_swa_window > 0`, ADR-0002).
/// Shared between uncached `forward()` and cached `prefill()` so summation order is 100% bit-identical.
pub fn swaDecoderStackForward(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    prefixes: []const f32,
    tokens: []const f32,
    num_chunks: usize,
    r_1: usize,
    c_1: usize,
    num_tokens: usize,
    out_prefix0_last: ?[]f32,
    out_tokens: []f32,
    capture: ?SwaKvCapture,
) Error!void {
    const d = cfg.d_model;
    const swa_window: usize = cfg.local_swa_window;
    std.debug.assert(swa_window > 0 and num_chunks >= 1 and r_1 >= 1 and c_1 >= 1);
    const total_pref_rows = num_chunks * r_1;
    std.debug.assert(prefixes.len == total_pref_rows * d);
    std.debug.assert(tokens.len == num_tokens * d and out_tokens.len == num_tokens * d);
    if (out_prefix0_last) |p0| std.debug.assert(p0.len == d);

    const h_pref = try allocator.alloc(f32, total_pref_rows * d);
    defer allocator.free(h_pref);
    const norm_pref = try allocator.alloc(f32, total_pref_rows * d);
    defer allocator.free(norm_pref);
    const sub_pref = try allocator.alloc(f32, total_pref_rows * d);
    defer allocator.free(sub_pref);

    const h_tok = try allocator.alloc(f32, num_tokens * d);
    defer allocator.free(h_tok);
    const norm_tok = try allocator.alloc(f32, num_tokens * d);
    defer allocator.free(norm_tok);
    const sub_tok = try allocator.alloc(f32, num_tokens * d);
    defer allocator.free(sub_tok);

    @memcpy(h_pref, prefixes);
    if (num_tokens > 0) @memcpy(h_tok, tokens);

    for (stack.layers, 0..) |*layer, layer_idx| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        const w_q = try layer.w_q.asSliceConst(f32);
        const w_k = try layer.w_k.asSliceConst(f32);
        const w_v = try layer.w_v.asSliceConst(f32);
        const w_o = try layer.w_o.asSliceConst(f32);

        rmsNormRows(h_pref, attn_norm, cfg.norm_eps, total_pref_rows, d, norm_pref);
        if (num_tokens > 0) rmsNormRows(h_tok, attn_norm, cfg.norm_eps, num_tokens, d, norm_tok);

        try swaSplitRegionAttentionLayer(
            allocator,
            norm_pref,
            norm_tok,
            w_q,
            w_k,
            w_v,
            w_o,
            num_chunks,
            r_1,
            c_1,
            num_tokens,
            swa_window,
            d,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rope_theta,
            sub_pref,
            sub_tok,
            capture,
            layer_idx,
        );

        for (0..total_pref_rows * d) |i| h_pref[i] += sub_pref[i];
        for (0..num_tokens * d) |i| h_tok[i] += sub_tok[i];

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
        const w_gate = try layer.w_gate.asSliceConst(f32);
        const w_up = try layer.w_up.asSliceConst(f32);
        const w_down = try layer.w_down.asSliceConst(f32);

        rmsNormRows(h_pref, ffn_norm, cfg.norm_eps, total_pref_rows, d, norm_pref);
        try swigluFfn(allocator, norm_pref, w_gate, w_up, w_down, total_pref_rows, d, cfg.d_ff, sub_pref);
        for (0..total_pref_rows * d) |i| h_pref[i] += sub_pref[i];

        if (num_tokens > 0) {
            rmsNormRows(h_tok, ffn_norm, cfg.norm_eps, num_tokens, d, norm_tok);
            try swigluFfn(allocator, norm_tok, w_gate, w_up, w_down, num_tokens, d, cfg.d_ff, sub_tok);
            for (0..num_tokens * d) |i| h_tok[i] += sub_tok[i];
        }
    }

    const final_norm = try stack.final_norm.asSliceConst(f32);
    if (out_prefix0_last) |p0| {
        rmsNormVec(h_pref[(r_1 - 1) * d .. r_1 * d], final_norm, cfg.norm_eps, p0);
    }
    if (num_tokens > 0) {
        rmsNormRows(h_tok, final_norm, cfg.norm_eps, num_tokens, d, out_tokens);
    }
}

/// Context Chunker `C^(l)` (PHOTON_SPEC §3.3).
/// Maps `num_chunks * chunk_size` level-`(l-1)` vectors of width `d_in` into `num_chunks` vectors of width `d_out`.
pub fn chunkerForward(
    allocator: std.mem.Allocator,
    chunker: *const ChunkerWeights,
    input: []const f32,
    num_chunks: usize,
    chunk_size: usize,
    d_in: usize,
    d_out: usize,
    norm_eps: f32,
    out: []f32,
) Error!void {
    const flat_in = chunk_size * d_in;
    std.debug.assert(input.len >= num_chunks * flat_in);
    std.debug.assert(out.len == num_chunks * d_out);
    if (num_chunks == 0) return;

    switch (chunker.*) {
        .concat => {
            std.debug.assert(flat_in == d_out);
            @memcpy(out, input[0 .. num_chunks * flat_in]);
        },
        .rmsnorm_linear => |*w| {
            const norm_w = try w.norm_weight.asSliceConst(f32);
            const proj_w = try w.proj_weight.asSliceConst(f32);
            const proj_b = try w.proj_bias.asSliceConst(f32);

            const normed = try allocator.alloc(f32, num_chunks * flat_in);
            defer allocator.free(normed);
            rmsNormRows(input[0 .. num_chunks * flat_in], norm_w, norm_eps, num_chunks, flat_in, normed);
            linear(normed, proj_w, proj_b, num_chunks, flat_in, d_out, out);
        },
        .pos_linear => |*w| {
            const pos_emb = try w.pos_emb.asSliceConst(f32);
            const proj_w = try w.proj_weight.asSliceConst(f32);
            const proj_b = try w.proj_bias.asSliceConst(f32);

            const shifted = try allocator.alloc(f32, num_chunks * flat_in);
            defer allocator.free(shifted);
            for (0..num_chunks) |g| {
                const base = g * flat_in;
                for (0..flat_in) |k| {
                    shifted[base + k] = input[base + k] + pos_emb[k];
                }
            }
            linear(shifted, proj_w, proj_b, num_chunks, flat_in, d_out, out);
        },
        .linear => |*w| {
            const proj_w = try w.proj_weight.asSliceConst(f32);
            const proj_b = try w.proj_bias.asSliceConst(f32);
            linear(input[0 .. num_chunks * flat_in], proj_w, proj_b, num_chunks, flat_in, d_out, out);
        },
    }
}

/// Context Converter `U^(l)` (PHOTON_SPEC §3.4).
/// Expands `[num_chunks, d_in]` into `[num_chunks, prefix_len, d_out]` (flattened row-major;
/// prefix index `r` is the outer axis within each chunk: `U[g, r, d] = y[g, r * d_out + d]`).
pub fn converterForward(
    converter: *const ConverterWeights,
    latents: []const f32,
    num_chunks: usize,
    d_in: usize,
    prefix_len: usize,
    d_out: usize,
    out: []f32,
) Error!void {
    const expanded = prefix_len * d_out;
    std.debug.assert(latents.len == num_chunks * d_in);
    std.debug.assert(out.len == num_chunks * expanded);
    if (num_chunks == 0) return;

    const w = try converter.weight.asSliceConst(f32);
    const b = try converter.bias.asSliceConst(f32);
    linear(latents, w, b, num_chunks, d_in, expanded, out);
}

/// Token embedding lookup with explicit vocabulary bounds checking.
pub fn embedLookup(
    tokens: []const u32,
    table: []const f32,
    vocab_size: usize,
    dim: usize,
    out: []f32,
) Error!void {
    std.debug.assert(table.len == vocab_size * dim);
    std.debug.assert(out.len == tokens.len * dim);

    for (tokens, 0..) |tok, i| {
        if (tok >= vocab_size) return error.TokenIdOutOfRange;
        const src = table[@as(usize, tok) * dim ..][0..dim];
        const dst = out[i * dim ..][0..dim];
        @memcpy(dst, src);
    }
}

/// LM output head projection: `hidden [seq_len, d_0_dec] @ lm_head^T [d_0_dec, V] -> logits [seq_len, V]`.
pub fn lmHeadForward(
    hidden: []const f32,
    lm_head_weight: []const f32,
    seq_len: usize,
    d_0_dec: usize,
    vocab_size: usize,
    logits: []f32,
) void {
    if (seq_len == 0) return;
    linear(hidden, lm_head_weight, null, seq_len, d_0_dec, vocab_size, logits);
}
