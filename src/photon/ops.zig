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
