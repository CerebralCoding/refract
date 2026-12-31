const std = @import("std");
const core = @import("../core/mod.zig");
const config_mod = @import("config.zig");

pub const Inkling2Config = config_mod.Inkling2Config;
pub const ExpertFormat = config_mod.ExpertFormat;

/// Exact CPU reference dot product for one NVFP4 row (`in_dim % 16 == 0`).
/// `packed_row`: `[in_dim / 2]` u8 (low nibble = even col, high nibble = odd col).
/// `scale_row`: `[in_dim / 16]` FP8 E4M3FN u8.
/// `outer_factor`: `amax[expert] / outer_scale_denominator`.
pub fn nvfp4DotF64(x: []const f32, packed_row: []const u8, scale_row: []const u8, outer_factor: f32) f32 {
    const k = x.len;
    std.debug.assert(k % 16 == 0);
    std.debug.assert(packed_row.len == k / 2);
    std.debug.assert(scale_row.len == k / 16);

    var acc: f64 = 0.0;
    const num_groups = k / 16;
    for (0..num_groups) |g| {
        const s: f64 = core.decodeFp8E4M3(scale_row[g]);
        const base = g * 16;
        var gdot: f64 = 0.0;
        for (0..8) |b| {
            const byte = packed_row[g * 8 + b];
            const w0: f64 = core.decodeE2M1(byte & 0x0F);
            const w1: f64 = core.decodeE2M1((byte >> 4) & 0x0F);
            gdot += @as(f64, x[base + b * 2]) * w0 + @as(f64, x[base + b * 2 + 1]) * w1;
        }
        acc += gdot * s;
    }
    return @floatCast(acc * @as(f64, outer_factor));
}

/// Exact CPU reference dot product for one MXFP8 row (`in_dim % 32 == 0`).
/// `weight_row`: `[in_dim]` FP8 E4M3FN u8.
/// `scale_row`: `[in_dim / 32]` UE8M0 u8.
pub fn mxfp8DotF64(x: []const f32, weight_row: []const u8, scale_row: []const u8) f32 {
    const k = x.len;
    std.debug.assert(k % 32 == 0);
    std.debug.assert(weight_row.len == k);
    std.debug.assert(scale_row.len == k / 32);

    var acc: f64 = 0.0;
    const num_groups = k / 32;
    for (0..num_groups) |g| {
        const s: f64 = core.decodeUe8M0(scale_row[g]);
        const base = g * 32;
        var gdot: f64 = 0.0;
        for (0..32) |j| {
            const w: f64 = core.decodeFp8E4M3(weight_row[base + j]);
            gdot += @as(f64, x[base + j]) * w;
        }
        acc += gdot * s;
    }
    return @floatCast(acc);
}

/// Exact CPU reference matvec for a BF16 row-major weight matrix `[rows, cols]`.
pub fn bf16MatvecF64(x: []const f32, w_bf16: []const u16, rows: usize, cols: usize, out: []f32) void {
    std.debug.assert(x.len == cols and out.len == rows and w_bf16.len == rows * cols);
    for (0..rows) |r| {
        const row = w_bf16[r * cols ..][0..cols];
        var acc: f64 = 0.0;
        for (0..cols) |c| {
            const w: f64 = (core.Bf16{ .bits = row[c] }).toF32();
            acc += @as(f64, x[c]) * w;
        }
        out[r] = @floatCast(acc);
    }
}

/// Exact CPU reference weighted or unweighted RMSNorm.
pub fn rmsNormRef(x: []const f32, weight: ?[]const f32, eps: f32, out: []f32) void {
    std.debug.assert(x.len == out.len);
    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const vf: f64 = v;
        sum_sq += vf * vf;
    }
    const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    if (weight) |w| {
        for (0..x.len) |i| out[i] = @floatCast(@as(f64, x[i]) * inv * @as(f64, w[i]));
    } else {
        for (0..x.len) |i| out[i] = @floatCast(@as(f64, x[i]) * inv);
    }
}

/// Exact CPU reference `Inkling2LoopBlockAttentionResidual` for one token position.
/// `states`: `num_states` vectors of length `dim` (already unweighted-RMSNorm'd if `already_normed`).
/// `query`: `[dim]` F32 query.
pub fn blockAttnResidualRef(
    states: []const []const f32,
    query: []const f32,
    already_normed: bool,
    out: []f32,
) void {
    const dim = query.len;
    const n = states.len;
    std.debug.assert(n > 0 and n <= 32 and out.len == dim);

    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    var inv_norms: [32]f64 = undefined;
    var logits: [32]f64 = undefined;
    var max_l: f64 = -std.math.inf(f64);

    for (0..n) |i| {
        const st = states[i];
        var inv: f64 = 1.0;
        if (!already_normed) {
            var ss: f64 = 0.0;
            for (st) |v| ss += @as(f64, v) * @as(f64, v);
            inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(dim)) + 1e-6);
        }
        inv_norms[i] = inv;
        var dot: f64 = 0.0;
        for (0..dim) |d| dot += @as(f64, st[d]) * inv * @as(f64, query[d]);
        logits[i] = dot * inv_sqrt_d;
        if (logits[i] > max_l) max_l = logits[i];
    }

    var sum_e: f64 = 0.0;
    var weights: [32]f64 = undefined;
    for (0..n) |i| {
        const e = @exp(logits[i] - max_l);
        weights[i] = e;
        sum_e += e;
    }
    for (0..n) |i| weights[i] /= sum_e;

    @memset(out, 0.0);
    for (0..dim) |d| {
        var acc: f64 = 0.0;
        for (0..n) |i| {
            acc += weights[i] * (@as(f64, states[i][d]) * inv_norms[i]);
        }
        out[d] = @floatCast(acc);
    }
}

/// Exact CPU reference `SoftcappedSwiGLU`:
/// `gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)`.
pub fn softcappedSwigluScalar(gate: f32, up: f32, gate_cap: f32, up_cap: f32) f32 {
    const g: f64 = gate;
    const u: f64 = up;
    const gc: f64 = gate_cap;
    const uc: f64 = up_cap;
    const g_capped = std.math.tanh(g / gc) * gc;
    const sig = 1.0 / (1.0 + @exp(-g));
    const u_capped = std.math.tanh(u / uc) * uc;
    return @floatCast(g_capped * sig * u_capped);
}

/// Exact CPU reference `L2Clip` (optional per-element scale, norm clip to `threshold`, optional `tau`).
pub fn l2ClipHeadRef(x: []const f32, scale: ?[]const f32, threshold: f32, tau: f32, out: []f32) void {
    std.debug.assert(x.len == out.len);
    var ss: f64 = 0.0;
    for (0..x.len) |i| {
        const v: f64 = if (scale) |s| @as(f64, x[i]) * @as(f64, s[i]) else @as(f64, x[i]);
        out[i] = @floatCast(v);
        ss += v * v;
    }
    const norm = @sqrt(ss);
    const factor: f64 = @min(@as(f64, threshold) / (norm + 1e-6), 1.0) * @as(f64, tau);
    for (out) |*v| v.* = @floatCast(@as(f64, v.*) * factor);
}

/// Exact CPU reference static causal `ShortConvolution` for one step (`kernel_size = 4`).
/// `state`: `[3 * channels]` holding `[t-3, t-2, t-1]` (row-major `[3, channels]`).
/// `weight`: `[channels, 4]` where `weight[c*4 + 0]` is `t-3`, ..., `weight[c*4 + 3]` is `t`.
pub fn shortConvStepRef(
    x: []const f32,
    state: []f32,
    weight_c4: []const f32,
    channels: usize,
    out: []f32,
) void {
    const inv_sqrt_5: f64 = 1.0 / @sqrt(5.0);
    for (0..channels) |c| {
        const x0: f64 = state[0 * channels + c];
        const x1: f64 = state[1 * channels + c];
        const x2: f64 = state[2 * channels + c];
        const x3: f64 = x[c];
        const w = weight_c4[c * 4 ..][0..4];
        const conv = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
        out[c] = @floatCast((conv + x3) * inv_sqrt_5);
        state[0 * channels + c] = @floatCast(x1);
        state[1 * channels + c] = @floatCast(x2);
        state[2 * channels + c] = @floatCast(x3);
    }
}

/// Exact CPU reference `DynamicShortConvolution` for one step (`kernel_size = 4`).
/// `static_w`: `[4, channels]` where `static_w[lag * channels + c]` weights `t - lag`.
/// `dyn_w`: `[num_heads, 4]` where `dyn_w[h * 4 + lag]` adds to `static_w[lag, h*head_dim + d]`.
pub fn dynamicShortConvStepRef(
    x: []const f32,
    state: []f32,
    static_w: []const f32,
    dyn_w: []const f32,
    num_heads: usize,
    head_dim: usize,
    out: []f32,
) void {
    const channels = num_heads * head_dim;
    const inv_sqrt_9: f64 = 1.0 / 3.0; // 1 / sqrt(2*4 + 1)
    for (0..num_heads) |h| {
        const dw = dyn_w[h * 4 ..][0..4];
        for (0..head_dim) |d| {
            const c = h * head_dim + d;
            const t3: f64 = state[0 * channels + c]; // lag 3
            const t2: f64 = state[1 * channels + c]; // lag 2
            const t1: f64 = state[2 * channels + c]; // lag 1
            const t0: f64 = x[c]; // lag 0
            const w0: f64 = @as(f64, static_w[0 * channels + c]) + @as(f64, dw[0]);
            const w1: f64 = @as(f64, static_w[1 * channels + c]) + @as(f64, dw[1]);
            const w2: f64 = @as(f64, static_w[2 * channels + c]) + @as(f64, dw[2]);
            const w3: f64 = @as(f64, static_w[3 * channels + c]) + @as(f64, dw[3]);
            const conv = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3;
            out[c] = @floatCast((conv + t0) * inv_sqrt_9);
            state[0 * channels + c] = @floatCast(t2);
            state[1 * channels + c] = @floatCast(t1);
            state[2 * channels + c] = @floatCast(t0);
        }
    }
}

/// Exact CPU reference sigmoid top-k router with `e_score_correction_bias` and `route_scale`.
pub fn routeTopKRef(
    logits: []const f32,
    bias: []const f32,
    top_k: usize,
    route_scale: f32,
    out_indices: []u32,
    out_weights: []f32,
) void {
    const n = logits.len;
    std.debug.assert(bias.len == n and out_indices.len == top_k and out_weights.len == top_k and n <= 256);
    var scores: [256]f32 = undefined;
    var biased: [256]f32 = undefined;
    var used: [256]bool = @splat(false);

    for (0..n) |i| {
        const s: f32 = @floatCast(1.0 / (1.0 + @exp(-@as(f64, logits[i]))));
        biased[i] = s + bias[i];
        const valid = std.math.isFinite(logits[i]) and std.math.isFinite(biased[i]);
        scores[i] = if (valid) s else 0;
        if (!valid) biased[i] = -std.math.inf(f32);
    }

    var sum_w: f64 = 0.0;
    for (0..top_k) |k| {
        var best_idx: usize = n;
        var best_val: f32 = -std.math.inf(f32);
        for (0..n) |i| {
            if (!used[i] and (best_idx == n or biased[i] > best_val)) {
                best_val = biased[i];
                best_idx = i;
            }
        }
        used[best_idx] = true;
        out_indices[k] = @intCast(best_idx);
        out_weights[k] = scores[best_idx];
        sum_w += scores[best_idx];
    }
    const inv = @as(f64, route_scale) / (sum_w + 1e-20);
    for (out_weights) |*w| w.* = @floatCast(@as(f64, w.*) * inv);
}

/// Exact CPU reference `Inkling2LoopMessageGate`:
/// `gate_hidden = down_proj(concat(unweighted_rms_norm(h), unweighted_rms_norm(msg)))`
/// `out = (1 - tanh(forget(gate_hidden))) * h + tanh(gain(gate_hidden)) * msg`
pub fn messageGateRef(
    allocator: std.mem.Allocator,
    hidden: []const f32,
    message: []const f32,
    down_bf16: []const u16,
    forget_bf16: []const u16,
    gain_bf16: []const u16,
    dim: usize,
    rank: usize,
    eps: f32,
    out: []f32,
) !void {
    const pair = try allocator.alloc(f32, 2 * dim);
    defer allocator.free(pair);
    rmsNormRef(hidden, null, eps, pair[0..dim]);
    rmsNormRef(message, null, eps, pair[dim .. 2 * dim]);

    const mid = try allocator.alloc(f32, rank);
    defer allocator.free(mid);
    bf16MatvecF64(pair, down_bf16, rank, 2 * dim, mid);

    const forget = try allocator.alloc(f32, dim);
    defer allocator.free(forget);
    const gain = try allocator.alloc(f32, dim);
    defer allocator.free(gain);
    bf16MatvecF64(mid, forget_bf16, dim, rank, forget);
    bf16MatvecF64(mid, gain_bf16, dim, rank, gain);

    for (0..dim) |d| {
        const fg = std.math.tanh(@as(f64, forget[d]));
        const gn = std.math.tanh(@as(f64, gain[d]));
        out[d] = @floatCast((1.0 - fg) * @as(f64, hidden[d]) + gn * @as(f64, message[d]));
    }
}
