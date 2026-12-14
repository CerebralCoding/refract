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

    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const vd: f64 = @floatCast(v);
        sum_sq += vd * vd;
    }
    const mean_sq: f32 = @floatCast(sum_sq / @as(f64, @floatFromInt(d)));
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

/// Computes the RoPE inverse frequency for pair index `pair_idx` (`0 .. head_dim / 2 - 1`)
/// under optional `RopeScaling` (`none`, `linear`, `llama3` smooth-step, or `yarn`).
pub fn ropeInvFreqAt(
    pair_idx: usize,
    head_dim: usize,
    rope_theta: f32,
    scaling: config_mod.RopeScaling,
) f32 {
    const exponent: f32 = @as(f32, @floatFromInt(2 * pair_idx)) / @as(f32, @floatFromInt(head_dim));
    const base_inv_freq: f32 = 1.0 / std.math.pow(f32, rope_theta, exponent);
    return switch (scaling.kind) {
        .none => base_inv_freq,
        .linear => base_inv_freq / scaling.factor,
        .llama3 => blk: {
            const old_ctx: f32 = @floatFromInt(scaling.original_max_position_embeddings);
            const low_freq_wavelen = old_ctx / scaling.low_freq_factor;
            const high_freq_wavelen = old_ctx / scaling.high_freq_factor;
            const wavelen: f32 = (2.0 * std.math.pi) / base_inv_freq;
            if (wavelen < high_freq_wavelen) {
                break :blk base_inv_freq;
            } else if (wavelen > low_freq_wavelen) {
                break :blk base_inv_freq / scaling.factor;
            } else {
                const smooth = (old_ctx / wavelen - scaling.low_freq_factor) /
                    (scaling.high_freq_factor - scaling.low_freq_factor);
                break :blk (1.0 - smooth) * (base_inv_freq / scaling.factor) + smooth * base_inv_freq;
            }
        },
        .yarn => blk: {
            const bounds = scaling.yarnCorrectionBounds(head_dim, rope_theta);
            const idx_f: f32 = @floatFromInt(pair_idx);
            const ramp = std.math.clamp((idx_f - bounds.low) / (bounds.high - bounds.low), 0.0, 1.0);
            break :blk (base_inv_freq / scaling.factor) * ramp + base_inv_freq * (1.0 - ramp);
        },
        .nyquist_stride => blk: {
            if (scaling.factor <= 1.0) break :blk base_inv_freq;
            const scaled_w: f32 = base_inv_freq * scaling.factor;
            const pi: f32 = 3.14159265358979323846;
            const nyq_lo: f32 = 0.75 * pi;
            if (scaled_w <= nyq_lo) {
                break :blk scaled_w;
            } else if (scaled_w >= pi) {
                break :blk base_inv_freq;
            } else {
                const t: f32 = (pi - scaled_w) / (0.25 * pi);
                break :blk base_inv_freq * (1.0 + t * (scaling.factor - 1.0));
            }
        },
    };
}

/// Applies canonical half-split LLaMA RoPE with optional `RopeScaling` (`none`, `linear`, `llama3`, `yarn`)
/// in-place to `[seq_len, n_heads, head_dim]` at positions `pos_offset + 0 .. pos_offset + seq_len - 1`.
pub fn applyRopeScaledInPlace(
    buf: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    scaling: config_mod.RopeScaling,
) void {
    if (!scaling.isScaled()) {
        applyRopeInPlace(buf, seq_len, n_heads, head_dim, pos_offset, rope_theta);
        return;
    }
    std.debug.assert(head_dim % 2 == 0);
    std.debug.assert(buf.len == seq_len * n_heads * head_dim);
    if (seq_len == 0) return;

    const half = head_dim / 2;
    const attn_factor: f32 = if (scaling.kind == .yarn) scaling.attention_factor else 1.0;

    for (0..seq_len) |s| {
        const pos_f: f32 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half) |i| {
                const inv_freq = ropeInvFreqAt(i, head_dim, rope_theta, scaling);
                const angle = pos_f * inv_freq;
                const cos_a = @cos(angle) * attn_factor;
                const sin_a = @sin(angle) * attn_factor;

                const x0 = buf[base + i];
                const x1 = buf[base + i + half];
                buf[base + i] = x0 * cos_a - x1 * sin_a;
                buf[base + i + half] = x0 * sin_a + x1 * cos_a;
            }
        }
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

/// Applies partial half-split RoPE to the leading `rotary_dim` elements (`0..rotary_dim`)
/// of each head in `[seq_len, n_heads, head_dim]`, leaving `[rotary_dim..head_dim)` untouched.
/// When `rotary_dim == 0` or `rotary_dim == head_dim`, delegates directly to `applyRopeScaledInPlace`
/// for 100% bit-exact parity with homogeneous PHOTON models.
pub fn applyPartialRopeScaledInPlace(
    buf: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    scaling: config_mod.RopeScaling,
) void {
    const rdim = if (rotary_dim == 0) head_dim else rotary_dim;
    if (rdim == head_dim) {
        applyRopeScaledInPlace(buf, seq_len, n_heads, head_dim, pos_offset, rope_theta, scaling);
        return;
    }
    std.debug.assert(rdim >= 2 and rdim < head_dim and (rdim % 2) == 0);
    std.debug.assert(buf.len == seq_len * n_heads * head_dim);
    if (seq_len == 0) return;

    const half_rot = rdim / 2;
    if (!scaling.isScaled()) {
        const theta_f: f64 = @as(f64, rope_theta);
        const rdim_f: f64 = @floatFromInt(rdim);
        for (0..seq_len) |s| {
            const pos_f: f64 = @floatFromInt(pos_offset + s);
            for (0..n_heads) |h| {
                const base = (s * n_heads + h) * head_dim;
                for (0..half_rot) |i| {
                    const exponent = (2.0 * @as(f64, @floatFromInt(i))) / rdim_f;
                    const inv_freq = 1.0 / std.math.pow(f64, theta_f, exponent);
                    const angle = pos_f * inv_freq;
                    const cos_a = @cos(angle);
                    const sin_a = @sin(angle);
                    const x0: f64 = buf[base + i];
                    const x1: f64 = buf[base + i + half_rot];
                    buf[base + i] = @floatCast(x0 * cos_a - x1 * sin_a);
                    buf[base + i + half_rot] = @floatCast(x1 * cos_a + x0 * sin_a);
                }
            }
        }
        return;
    }

    const attn_factor: f32 = if (scaling.kind == .yarn) scaling.attention_factor else 1.0;
    for (0..seq_len) |s| {
        const pos_f: f32 = @floatFromInt(pos_offset + s);
        for (0..n_heads) |h| {
            const base = (s * n_heads + h) * head_dim;
            for (0..half_rot) |i| {
                const inv_freq = ropeInvFreqAt(i, rdim, rope_theta, scaling);
                const angle = pos_f * inv_freq;
                const cos_a = @cos(angle) * attn_factor;
                const sin_a = @sin(angle) * attn_factor;
                const x0 = buf[base + i];
                const x1 = buf[base + i + half_rot];
                buf[base + i] = x0 * cos_a - x1 * sin_a;
                buf[base + i + half_rot] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// Recurrent state for a single Gated DeltaNet (`linear_attention`) layer:
/// causal depthwise conv1d shift register `[conv_dim, conv_k]` and SSM matrix `[H_v, d_k, d_v]`.
pub const GdnLayerState = struct {
    conv_state: []f32 = &.{},
    ssm_state: []f32 = &.{},

    pub fn init(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!GdnLayerState {
        const conv_elems = std.math.mul(usize, cfg.gdnConvDim(), cfg.linear_conv_kernel_dim) catch return error.ShapeOverflow;
        const ssm_hd = std.math.mul(usize, cfg.linear_key_head_dim, cfg.linear_value_head_dim) catch return error.ShapeOverflow;
        const ssm_elems = std.math.mul(usize, cfg.linear_num_value_heads, ssm_hd) catch return error.ShapeOverflow;

        const conv_state = try allocator.alloc(f32, conv_elems);
        errdefer allocator.free(conv_state);
        @memset(conv_state, 0.0);

        const ssm_state = try allocator.alloc(f32, ssm_elems);
        errdefer allocator.free(ssm_state);
        @memset(ssm_state, 0.0);

        return .{
            .conv_state = conv_state,
            .ssm_state = ssm_state,
        };
    }

    pub fn deinit(self: *GdnLayerState, allocator: std.mem.Allocator) void {
        if (self.conv_state.len > 0) {
            allocator.free(self.conv_state);
            self.conv_state = &.{};
        }
        if (self.ssm_state.len > 0) {
            allocator.free(self.ssm_state);
            self.ssm_state = &.{};
        }
    }

    pub fn reset(self: *GdnLayerState) void {
        if (self.conv_state.len > 0) @memset(self.conv_state, 0.0);
        if (self.ssm_state.len > 0) @memset(self.ssm_state, 0.0);
    }

    pub fn allocatedBytes(self: *const GdnLayerState) u64 {
        return @as(u64, @intCast(self.conv_state.len + self.ssm_state.len)) * @sizeOf(f32);
    }
};

/// Per-stack container of recurrent `GdnLayerState` buffers (one slot per stack layer;
/// non-GDN layers hold zero-length slices with 0 allocated bytes).
pub const StackGdnState = struct {
    allocator: std.mem.Allocator,
    n_layers: usize,
    gdn_mask: u64,
    has_gdn_layers: bool,
    conv_dim: usize,
    conv_k: usize,
    num_v_heads: usize,
    key_head_dim: usize,
    val_head_dim: usize,
    layers: []GdnLayerState,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        n_layers: usize,
        gdn_mask: u64,
    ) Error!StackGdnState {
        var st = StackGdnState{
            .allocator = allocator,
            .n_layers = n_layers,
            .gdn_mask = gdn_mask,
            .has_gdn_layers = cfg.has_gdn_layers,
            .conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0,
            .conv_k = if (cfg.has_gdn_layers) cfg.linear_conv_kernel_dim else 0,
            .num_v_heads = if (cfg.has_gdn_layers) cfg.linear_num_value_heads else 0,
            .key_head_dim = if (cfg.has_gdn_layers) cfg.linear_key_head_dim else 0,
            .val_head_dim = if (cfg.has_gdn_layers) cfg.linear_value_head_dim else 0,
            .layers = &.{},
        };
        try st.ensureAllocated();
        return st;
    }

    pub fn ensureAllocated(self: *StackGdnState) Error!void {
        if (!self.has_gdn_layers or self.gdn_mask == 0 or self.n_layers == 0 or self.layers.len > 0) return;

        const layers = try self.allocator.alloc(GdnLayerState, self.n_layers);
        for (layers) |*l| l.* = .{};
        errdefer {
            for (layers) |*l| l.deinit(self.allocator);
            self.allocator.free(layers);
        }

        const conv_elems = std.math.mul(usize, self.conv_dim, self.conv_k) catch return error.ShapeOverflow;
        const ssm_hd = std.math.mul(usize, self.key_head_dim, self.val_head_dim) catch return error.ShapeOverflow;
        const ssm_elems = std.math.mul(usize, self.num_v_heads, ssm_hd) catch return error.ShapeOverflow;

        for (0..self.n_layers) |li| {
            if (li < 64 and ((self.gdn_mask & (@as(u64, 1) << @intCast(li))) != 0)) {
                const cs = try self.allocator.alloc(f32, conv_elems);
                errdefer self.allocator.free(cs);
                @memset(cs, 0.0);
                const ss = try self.allocator.alloc(f32, ssm_elems);
                @memset(ss, 0.0);
                layers[li] = .{ .conv_state = cs, .ssm_state = ss };
            }
        }
        self.layers = layers;
    }

    pub fn reset(self: *StackGdnState) void {
        for (self.layers) |*l| l.reset();
    }

    pub fn release(self: *StackGdnState) void {
        if (self.layers.len > 0) {
            for (self.layers) |*l| l.deinit(self.allocator);
            self.allocator.free(self.layers);
            self.layers = &.{};
        }
    }

    pub fn deinit(self: *StackGdnState) void {
        self.release();
    }

    pub fn allocatedBytes(self: *const StackGdnState) u64 {
        var total: u64 = 0;
        for (self.layers) |*l| total += l.allocatedBytes();
        return total;
    }

    pub fn layerState(self: *StackGdnState, layer_idx: usize) ?*GdnLayerState {
        if (layer_idx >= self.layers.len) return null;
        if (self.layers[layer_idx].conv_state.len == 0) return null;
        return &self.layers[layer_idx];
    }
};

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Exact FP64-accumulated Gated DeltaNet (`linear_attention`) forward matching `src/qwen38/gdn_cpu.zig`.
/// Advances `state` causally over `seq_len` pre-RMSNorm rows `[seq_len, d_model]` and writes `[seq_len, d_model]`.
pub fn gdnLayerForwardSequence(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    gdn: *const weights_mod.GdnLayerWeights,
    state: *GdnLayerState,
    normed_in: []const f32,
    seq_len: usize,
    out: []f32,
) Error!void {
    const d = cfg.d_model;
    std.debug.assert(normed_in.len == seq_len * d and out.len == seq_len * d);
    if (seq_len == 0) return;

    const conv_dim = cfg.gdnConvDim();
    const key_dim = cfg.gdnKeyDim();
    const val_dim = cfg.gdnValueDim();
    const hk_count = cfg.linear_num_key_heads;
    const hv_count = cfg.linear_num_value_heads;
    const d_k = cfg.linear_key_head_dim;
    const d_v = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const gva_ratio = hv_count / hk_count;

    const w_qkv = try gdn.in_proj_qkv.asSliceConst(f32);
    const w_z = try gdn.in_proj_z.asSliceConst(f32);
    const w_b = try gdn.in_proj_b.asSliceConst(f32);
    const w_a = try gdn.in_proj_a.asSliceConst(f32);
    const w_conv = try gdn.conv1d_weight.asSliceConst(f32);
    const a_log = try gdn.a_log.asSliceConst(f32);
    const dt_bias = try gdn.dt_bias.asSliceConst(f32);
    const norm_weight = try gdn.norm_weight.asSliceConst(f32);
    const w_out = try gdn.out_proj.asSliceConst(f32);

    const qkv_buf = try allocator.alloc(f32, conv_dim);
    defer allocator.free(qkv_buf);
    const qkv_conv_buf = try allocator.alloc(f32, conv_dim);
    defer allocator.free(qkv_conv_buf);
    const z_buf = try allocator.alloc(f32, val_dim);
    defer allocator.free(z_buf);
    const a_buf = try allocator.alloc(f32, hv_count);
    defer allocator.free(a_buf);
    const b_buf = try allocator.alloc(f32, hv_count);
    defer allocator.free(b_buf);
    const gdn_out = try allocator.alloc(f32, val_dim);
    defer allocator.free(gdn_out);

    const q_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));
    const eps_f64: f64 = 1e-6;
    const norm_eps_f64: f64 = @as(f64, cfg.norm_eps);
    const hist_len = ck - 1;

    var q_normed_head: [256]f64 = undefined;
    var k_normed_head: [256]f64 = undefined;
    var o_head: [256]f64 = undefined;

    for (0..seq_len) |t| {
        const x_t = normed_in[t * d .. (t + 1) * d];
        const out_t = out[t * d .. (t + 1) * d];

        linear(x_t, w_qkv, null, 1, d, conv_dim, qkv_buf);
        linear(x_t, w_z, null, 1, d, val_dim, z_buf);
        linear(x_t, w_a, null, 1, d, hv_count, a_buf);
        linear(x_t, w_b, null, 1, d, hv_count, b_buf);

        for (0..conv_dim) |c| {
            const base = c * ck;
            var acc: f64 = 0.0;
            for (0..hist_len) |j| {
                acc += @as(f64, w_conv[base + j]) * @as(f64, state.conv_state[base + j]);
            }
            const x_cur = qkv_buf[c];
            acc += @as(f64, w_conv[base + hist_len]) * @as(f64, x_cur);
            qkv_conv_buf[c] = @floatCast(siluF64(acc));

            if (hist_len > 0) {
                for (0..hist_len - 1) |j| {
                    state.conv_state[base + j] = state.conv_state[base + j + 1];
                }
                state.conv_state[base + hist_len - 1] = x_cur;
            }
        }

        for (0..hv_count) |hv| {
            const hk = hv / gva_ratio;
            const q_raw = qkv_conv_buf[hk * d_k ..][0..d_k];
            const k_raw = qkv_conv_buf[key_dim + hk * d_k ..][0..d_k];
            const v_raw = qkv_conv_buf[2 * key_dim + hv * d_v ..][0..d_v];
            const z_raw = z_buf[hv * d_v ..][0..d_v];
            const S_h = state.ssm_state[hv * d_k * d_v ..][0 .. d_k * d_v];

            var q_sq: f64 = 0.0;
            var k_sq: f64 = 0.0;
            for (0..d_k) |i| {
                const qv: f64 = q_raw[i];
                const kv: f64 = k_raw[i];
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            const inv_q = q_scale / @sqrt(q_sq + eps_f64);
            const inv_k = 1.0 / @sqrt(k_sq + eps_f64);
            for (0..d_k) |i| {
                q_normed_head[i] = @as(f64, q_raw[i]) * inv_q;
                k_normed_head[i] = @as(f64, k_raw[i]) * inv_k;
            }

            const beta: f64 = 1.0 / (1.0 + @exp(-@as(f64, b_buf[hv])));
            const x_a: f64 = @as(f64, a_buf[hv]) + @as(f64, dt_bias[hv]);
            const sp: f64 = if (x_a > 20.0) x_a else std.math.log1p(@exp(x_a));
            const g: f64 = -@exp(@as(f64, a_log[hv])) * sp;
            const decay: f64 = @exp(g);

            var o_sq: f64 = 0.0;
            for (0..d_v) |j| {
                var kv_mem: f64 = 0.0;
                for (0..d_k) |i| {
                    kv_mem += (@as(f64, S_h[i * d_v + j]) * decay) * k_normed_head[i];
                }
                const delta_j = (@as(f64, v_raw[j]) - kv_mem) * beta;

                var o_j: f64 = 0.0;
                for (0..d_k) |i| {
                    const s_new = @as(f64, S_h[i * d_v + j]) * decay + k_normed_head[i] * delta_j;
                    S_h[i * d_v + j] = @floatCast(s_new);
                    o_j += s_new * q_normed_head[i];
                }
                o_head[j] = o_j;
                o_sq += o_j * o_j;
            }

            const inv_rms = 1.0 / @sqrt(o_sq / @as(f64, @floatFromInt(d_v)) + norm_eps_f64);
            const out_h = gdn_out[hv * d_v ..][0..d_v];
            for (0..d_v) |j| {
                const normed_o = o_head[j] * inv_rms * @as(f64, norm_weight[j]);
                out_h[j] = @floatCast(normed_o * siluF64(@as(f64, z_raw[j])));
            }
        }

        linear(gdn_out, w_out, null, 1, val_dim, d, out_t);
    }
}

/// Stateless GDN forward starting from a fresh zeroed `GdnLayerState`.
pub fn gdnLayerForwardStateless(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    gdn: *const weights_mod.GdnLayerWeights,
    normed_in: []const f32,
    seq_len: usize,
    out: []f32,
) Error!void {
    if (seq_len == 0) return;
    var tmp_state = try GdnLayerState.init(allocator, cfg);
    defer tmp_state.deinit(allocator);
    try gdnLayerForwardSequence(allocator, cfg, gdn, &tmp_state, normed_in, seq_len, out);
}

/// Projects Q (and optional interleaved per-head output gate when `has_attn_output_gate`).
pub fn projectQWithOptionalGate(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_q: []const f32,
    q_bias: ?[]const f32,
    rows: usize,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    has_attn_output_gate: bool,
    q_out: []f32,
    gate_out: ?[]f32,
) Error!void {
    const q_dim = n_heads * head_dim;
    if (!has_attn_output_gate) {
        linear(x, w_q, q_bias, rows, d_model, q_dim, q_out);
        return;
    }
    const q_gate = try allocator.alloc(f32, rows * 2 * q_dim);
    defer allocator.free(q_gate);
    linear(x, w_q, q_bias, rows, d_model, 2 * q_dim, q_gate);
    const g_dst = gate_out.?;
    for (0..rows) |r| {
        for (0..n_heads) |h| {
            const src = q_gate[(r * n_heads + h) * 2 * head_dim ..];
            const dst_off = (r * n_heads + h) * head_dim;
            @memcpy(q_out[dst_off .. dst_off + head_dim], src[0..head_dim]);
            @memcpy(g_dst[dst_off .. dst_off + head_dim], src[head_dim .. 2 * head_dim]);
        }
    }
}

/// Multiplies attention context output in-place by `sigmoid(gate)` (FP64 accumulation).
pub fn applyOutputSigmoidGateInPlace(ctx_buf: []f32, gate_buf: []const f32) void {
    std.debug.assert(ctx_buf.len == gate_buf.len);
    for (0..ctx_buf.len) |i| {
        const sig: f64 = 1.0 / (1.0 + @exp(-@as(f64, gate_buf[i])));
        ctx_buf[i] = @floatCast(@as(f64, ctx_buf[i]) * sig);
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
            var acc: f64 = if (bias) |b| @floatCast(b[o]) else 0.0;
            for (0..in_dim) |k| {
                acc += @as(f64, @floatCast(x_row[k])) * @as(f64, @floatCast(w_row[k]));
            }
            out_row[o] = @floatCast(acc);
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

/// Dispatches dense SwiGLU FFN for a Transformer layer.
pub fn layerFfnForward(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    layer: *const weights_mod.TransformerLayerWeights,
    normed: []const f32,
    rows: usize,
    out: []f32,
) Error!void {
    const w_gate = try layer.w_gate.asSliceConst(f32);
    const w_up = try layer.w_up.asSliceConst(f32);
    const w_down = try layer.w_down.asSliceConst(f32);
    return swigluFfn(allocator, normed, w_gate, w_up, w_down, rows, cfg.d_model, cfg.d_ff, out);
}

/// Returns the number of historical meta-contexts `0 .. count - 1` strictly outside
/// the active SWA window `[max(0, meta_idx * meta_size - swa_window), meta_idx * meta_size - 1]` (ADR-0006).
pub fn eligibleRecallBlockCount(meta_idx: usize, meta_size: usize, swa_window: usize) usize {
    const boundary_tok = meta_idx * meta_size;
    if (boundary_tok <= swa_window or meta_size == 0) return 0;
    return (boundary_tok - swa_window) / meta_size;
}

/// Deterministically selects up to `top_k` historical meta-context block indices from `0 .. eligible_count - 1`
/// maximizing `scores[m]` (tie-break: lowest index `m`), then sorts the selected indices ascending (ADR-0006).
/// Returns the number of selected blocks written into `out_selected[0..n_sel]`.
pub fn selectTopKRecallBlocks(
    scores: []const f32,
    eligible_count: usize,
    top_k: usize,
    out_selected: []u32,
) usize {
    const elig = @min(eligible_count, scores.len);
    const k = @min(elig, @min(top_k, out_selected.len));
    if (k == 0) return 0;

    var best_scores: [config_mod.MAX_SPARSE_RECALL_K]f32 = undefined;
    var best_idx: [config_mod.MAX_SPARSE_RECALL_K]u32 = undefined;
    std.debug.assert(k <= config_mod.MAX_SPARSE_RECALL_K);

    var count: usize = 0;
    for (0..elig) |m| {
        const s = scores[m];
        const idx_u32: u32 = @intCast(m);
        if (count < k) {
            var pos = count;
            while (pos > 0) {
                const prev_s = best_scores[pos - 1];
                const prev_i = best_idx[pos - 1];
                const better = (s > prev_s) or (s == prev_s and idx_u32 < prev_i);
                if (!better) break;
                best_scores[pos] = prev_s;
                best_idx[pos] = prev_i;
                pos -= 1;
            }
            best_scores[pos] = s;
            best_idx[pos] = idx_u32;
            count += 1;
        } else {
            const worst_s = best_scores[k - 1];
            const worst_i = best_idx[k - 1];
            const better_than_worst = (s > worst_s) or (s == worst_s and idx_u32 < worst_i);
            if (better_than_worst) {
                var pos = k - 1;
                while (pos > 0) {
                    const prev_s = best_scores[pos - 1];
                    const prev_i = best_idx[pos - 1];
                    const better = (s > prev_s) or (s == prev_s and idx_u32 < prev_i);
                    if (!better) break;
                    best_scores[pos] = prev_s;
                    best_idx[pos] = prev_i;
                    pos -= 1;
                }
                best_scores[pos] = s;
                best_idx[pos] = idx_u32;
            }
        }
    }

    @memcpy(out_selected[0..k], best_idx[0..k]);
    std.mem.sort(u32, out_selected[0..k], {}, std.sort.asc(u32));
    return k;
}

/// Computes single-query DeepSeek-V3.2-style Lightning Indexer scores (ADR-0007):
/// `out_scores[m] = sum_{h=0..H_idx-1} w_head[h] * ReLU(dot(q[h], keys[m, h]) / sqrt(d_h_idx))`
/// for `0 <= m < num_keys`.
pub fn lightningIndexerScoresRow(
    q_vec: []const f32,
    keys: []const f32,
    w_head: []const f32,
    num_keys: usize,
    n_heads: usize,
    head_dim: usize,
    out_scores: []f32,
) void {
    const d_idx = n_heads * head_dim;
    std.debug.assert(q_vec.len == d_idx and w_head.len == n_heads);
    std.debug.assert(keys.len >= num_keys * d_idx and out_scores.len >= num_keys);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    for (0..num_keys) |m| {
        const k_row = keys[m * d_idx .. (m + 1) * d_idx];
        var total: f32 = 0.0;
        for (0..n_heads) |h| {
            const q_h = q_vec[h * head_dim .. (h + 1) * head_dim];
            const k_h = k_row[h * head_dim .. (h + 1) * head_dim];
            var dot: f32 = 0.0;
            for (0..head_dim) |di| dot += q_h[di] * k_h[di];
            const scaled = dot * scale;
            if (scaled > 0.0) {
                total += w_head[h] * scaled;
            }
        }
        out_scores[m] = total;
    }
}

/// Computes all causal Lightning Indexer scores `[num_queries, num_keys]` from top encoder states `x_top [num_queries, D]`
/// (where `q_idx = g - 1` scores historical blocks `0 <= m <= q_idx`, zeroing future `m > q_idx`, ADR-0007).
pub fn lightningIndexerScoresFromStates(
    allocator: std.mem.Allocator,
    x_top: []const f32,
    w_q: []const f32,
    w_k: []const f32,
    w_head: []const f32,
    num_blocks: usize,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    out_scores: []f32,
) Error!void {
    const d_idx = n_heads * head_dim;
    std.debug.assert(x_top.len == num_blocks * d_model);
    std.debug.assert(w_q.len == d_idx * d_model and w_k.len == d_idx * d_model and w_head.len == n_heads);
    std.debug.assert(out_scores.len == num_blocks * num_blocks);
    @memset(out_scores, 0.0);
    if (num_blocks == 0) return;

    const q_all = try allocator.alloc(f32, num_blocks * d_idx);
    defer allocator.free(q_all);
    const k_all = try allocator.alloc(f32, num_blocks * d_idx);
    defer allocator.free(k_all);

    linear(x_top, w_q, null, num_blocks, d_model, d_idx, q_all);
    linear(x_top, w_k, null, num_blocks, d_model, d_idx, k_all);

    for (0..num_blocks) |q_idx| {
        const q_row = q_all[q_idx * d_idx .. (q_idx + 1) * d_idx];
        const dst_row = out_scores[q_idx * num_blocks .. (q_idx + 1) * num_blocks];
        lightningIndexerScoresRow(q_row, k_all, w_head, q_idx + 1, n_heads, head_dim, dst_row);
    }
}

/// Optional per-layer attention projection biases (Qwen2.5), per-head QK-RMSNorm (Qwen3),
/// per-layer RoPE/NoPE control (SmolLM3), and RoPE frequency scaling / Nyquist-clamped stride RoPE.
pub const AttentionExtras = struct {
    q_bias: ?[]const f32 = null,
    k_bias: ?[]const f32 = null,
    v_bias: ?[]const f32 = null,
    q_norm: ?[]const f32 = null,
    k_norm: ?[]const f32 = null,
    norm_eps: f32 = 1e-5,
    use_rope: bool = true,
    rope_scaling: config_mod.RopeScaling = .{},
    has_attn_output_gate: bool = false,
    rotary_dim: usize = 0,
    /// Gate G1 lossless identity compatibility route for `dec[0]`:
    /// masks out Region 1 prefix & Region 2 recall, uses RoPE offset 0, and attends causally over `0..p`.
    identity_bypass: bool = false,
};

/// Applies per-head RMSNorm in-place on `[rows, n_heads, head_dim]` with weight `[head_dim]`.
pub fn applyPerHeadRmsNormInPlace(
    buf: []f32,
    weight: []const f32,
    eps: f32,
    rows: usize,
    n_heads: usize,
    head_dim: usize,
) void {
    std.debug.assert(weight.len == head_dim);
    std.debug.assert(buf.len == rows * n_heads * head_dim);
    if (rows == 0) return;
    rmsNormRows(buf, weight, eps, rows * n_heads, head_dim, buf);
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
    return causalAttentionEx(
        allocator,
        x,
        w_q,
        w_k,
        w_v,
        w_o,
        .{},
        seq_len,
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        pos_offset,
        rope_theta,
        out,
    );
}

pub fn causalAttentionEx(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_q: []const f32,
    w_k: []const f32,
    w_v: []const f32,
    w_o: []const f32,
    extras: AttentionExtras,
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
    const gate_buf: []f32 = if (extras.has_attn_output_gate)
        try allocator.alloc(f32, seq_len * q_dim)
    else
        &.{};
    defer if (extras.has_attn_output_gate) allocator.free(gate_buf);
    const k_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx_buf);
    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    try projectQWithOptionalGate(
        allocator,
        x,
        w_q,
        extras.q_bias,
        seq_len,
        d_model,
        n_heads,
        head_dim,
        extras.has_attn_output_gate,
        q_buf,
        if (extras.has_attn_output_gate) gate_buf else null,
    );
    linear(x, w_k, extras.k_bias, seq_len, d_model, kv_dim, k_buf);
    linear(x, w_v, extras.v_bias, seq_len, d_model, kv_dim, v_buf);

    if (extras.q_norm) |qn| applyPerHeadRmsNormInPlace(q_buf, qn, extras.norm_eps, seq_len, n_heads, head_dim);
    if (extras.k_norm) |kn| applyPerHeadRmsNormInPlace(k_buf, kn, extras.norm_eps, seq_len, n_kv_heads, head_dim);

    if (extras.use_rope) {
        applyPartialRopeScaledInPlace(q_buf, seq_len, n_heads, head_dim, extras.rotary_dim, pos_offset, rope_theta, extras.rope_scaling);
        applyPartialRopeScaledInPlace(k_buf, seq_len, n_kv_heads, head_dim, extras.rotary_dim, pos_offset, rope_theta, extras.rope_scaling);
    }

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

    if (extras.has_attn_output_gate) {
        applyOutputSigmoidGateInPlace(ctx_buf, gate_buf);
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
    return transformerStackForwardWithRope(allocator, cfg, stack, input, seq_len, pos_offset, 0, .{}, out);
}

/// Runs an `N`-layer pre-norm LLaMA causal Transformer stack + final RMSNorm with per-layer NoPE
/// bitmask (`bit li == 1` skips RoPE) and optional RoPE frequency/stride scaling.
pub fn transformerStackForwardWithRope(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    input: []const f32,
    seq_len: usize,
    pos_offset: usize,
    nope_mask: u64,
    rope_scaling: config_mod.RopeScaling,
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

    for (stack.layers, 0..) |*layer, li| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        rmsNormRows(h, attn_norm, cfg.norm_eps, seq_len, d, normed);

        if (layer.layer_kind == .linear_attention) {
            try gdnLayerForwardStateless(allocator, cfg, &layer.gdn.?, normed, seq_len, sub_out);
        } else {
            const w_q = try layer.w_q.asSliceConst(f32);
            const w_k = try layer.w_k.asSliceConst(f32);
            const w_v = try layer.w_v.asSliceConst(f32);
            const w_o = try layer.w_o.asSliceConst(f32);
            const use_rope = if (li < 64) ((nope_mask & (@as(u64, 1) << @intCast(li))) == 0) else true;

            const extras = AttentionExtras{
                .q_bias = if (layer.q_bias) |*t| try t.asSliceConst(f32) else null,
                .k_bias = if (layer.k_bias) |*t| try t.asSliceConst(f32) else null,
                .v_bias = if (layer.v_bias) |*t| try t.asSliceConst(f32) else null,
                .q_norm = if (layer.q_norm) |*t| try t.asSliceConst(f32) else null,
                .k_norm = if (layer.k_norm) |*t| try t.asSliceConst(f32) else null,
                .norm_eps = cfg.norm_eps,
                .use_rope = use_rope,
                .rope_scaling = rope_scaling,
                .has_attn_output_gate = cfg.has_attn_output_gate,
                .rotary_dim = cfg.rotaryDim(),
            };

            try causalAttentionEx(
                allocator,
                normed,
                w_q,
                w_k,
                w_v,
                w_o,
                extras,
                seq_len,
                d,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                pos_offset,
                cfg.rope_theta,
                sub_out,
            );
        }
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
        }

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);

        rmsNormRows(h, ffn_norm, cfg.norm_eps, seq_len, d, normed);
        try layerFfnForward(allocator, cfg, layer, normed, seq_len, sub_out);
        for (0..seq_len * d) |i| {
            h[i] += sub_out[i];
        }
    }

    const final_norm = try stack.final_norm.asSliceConst(f32);
    rmsNormRows(h, final_norm, cfg.norm_eps, seq_len, d, out);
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
    swa_gdn_capture: ?*StackGdnState = null,
};

/// Materialized per-block recall K/V context for 3-region `dec[1]` split-attention (ADR-0006).
/// - `recall_k` / `recall_v`: `[n_layers, num_mat_blocks * block_len * kv_dim]`
/// - `meta_sel_counts[g]`: number of selected recalled blocks for meta-context `g` (`0 .. max_k_blocks`)
/// - `meta_sel_blocks[g * max_k_blocks + s]`: materialized block slot index in `0 .. num_mat_blocks - 1`
pub const SwaRecallContext = struct {
    recall_k: []const f32,
    recall_v: []const f32,
    layer_stride: usize,
    block_len: usize,
    max_k_blocks: usize,
    meta_sel_counts: []const u32,
    meta_sel_blocks: []const u32,
};

/// On-demand independent per-block causal materialization in `dec[1]` (ADR-0006):
/// Runs `n_blocks` independent `block_len`-token blocks through `dec[1]` layers `0 .. n_layers - 1`
/// with exact original global RoPE positions `block_rope_starts[bi] + 0 .. block_len - 1` (`m * B + b + R_1`),
/// writing per-layer rotated `K` and `V` into `out_k` / `out_v` (`[n_layers, out_layer_stride]`).
/// Final layer `n_layers - 1` computes ONLY `attn_norm -> W_k, W_v -> RoPE(K)` (zero wasted attention/FFN).
pub fn materializeRecallBlocksKv(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    dec0_stack: *const TransformerStackWeights,
    block_embs: []const f32,
    block_rope_starts: []const usize,
    n_blocks: usize,
    block_len: usize,
    out_k: []f32,
    out_v: []f32,
    out_layer_stride: usize,
) Error!void {
    return materializeRecallBlocksKvTail(
        allocator,
        cfg,
        dec0_stack,
        block_embs,
        block_rope_starts,
        n_blocks,
        block_len,
        block_len,
        0,
        out_k,
        out_v,
        out_layer_stride,
    );
}

/// On-demand independent per-block causal materialization in `dec[1]` with optional causal warm-up halo:
/// Runs `n_blocks` spans of length `span_len` through `dec[1]` layers `0 .. n_layers - 1` with exact
/// original global RoPE positions `span_rope_starts[bi] + 0 .. span_len - 1`, writing ONLY the trailing
/// `keep_tail` tokens' K/V of each span into `out_k` / `out_v` starting at token offset `out_tok_offset`.
pub fn materializeRecallBlocksKvTail(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    dec0_stack: *const TransformerStackWeights,
    span_embs: []const f32,
    span_rope_starts: []const usize,
    n_blocks: usize,
    span_len: usize,
    keep_tail: usize,
    out_tok_offset: usize,
    out_k: []f32,
    out_v: []f32,
    out_layer_stride: usize,
) Error!void {
    if (n_blocks == 0 or keep_tail == 0) return;
    std.debug.assert(keep_tail <= span_len);

    // Find the last full-attention layer in `dec[1]`; if none exist (all-GDN), no recall K/V is needed.
    var last_full_layer: ?usize = null;
    for (dec0_stack.layers, 0..) |*layer, li| {
        if (layer.layer_kind == .full_attention) last_full_layer = li;
    }
    const stop_layer = last_full_layer orelse return;

    const d = cfg.d_model;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const group_size = cfg.n_heads / cfg.n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const total_rows = n_blocks * span_len;
    const tail_start = span_len - keep_tail;
    const rdim = cfg.rotaryDim();

    std.debug.assert(span_embs.len == total_rows * d);
    std.debug.assert(span_rope_starts.len == n_blocks);
    std.debug.assert(out_layer_stride >= (out_tok_offset + n_blocks * keep_tail) * kv_dim);

    const h = try allocator.alloc(f32, total_rows * d);
    defer allocator.free(h);
    const normed = try allocator.alloc(f32, total_rows * d);
    defer allocator.free(normed);
    const k_buf = try allocator.alloc(f32, total_rows * kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, total_rows * kv_dim);
    defer allocator.free(v_buf);

    const need_mid = stop_layer > 0;
    const q_buf: []f32 = if (need_mid) try allocator.alloc(f32, total_rows * q_dim) else &.{};
    defer if (need_mid) allocator.free(q_buf);
    const gate_buf: []f32 = if (need_mid and cfg.has_attn_output_gate)
        try allocator.alloc(f32, total_rows * q_dim)
    else
        &.{};
    defer if (need_mid and cfg.has_attn_output_gate) allocator.free(gate_buf);
    const ctx_buf: []f32 = if (need_mid) try allocator.alloc(f32, total_rows * q_dim) else &.{};
    defer if (need_mid) allocator.free(ctx_buf);
    const sub_out: []f32 = if (need_mid) try allocator.alloc(f32, total_rows * d) else &.{};
    defer if (need_mid) allocator.free(sub_out);
    const scores: []f32 = if (need_mid) try allocator.alloc(f32, span_len) else &.{};
    defer if (need_mid) allocator.free(scores);

    @memcpy(h, span_embs);

    for (dec0_stack.layers[0 .. stop_layer + 1], 0..) |*layer, li| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        rmsNormRows(h, attn_norm, cfg.norm_eps, total_rows, d, normed);

        if (layer.layer_kind == .linear_attention) {
            const gdn_w = &layer.gdn.?;
            for (0..n_blocks) |bi| {
                const off = bi * span_len * d;
                try gdnLayerForwardStateless(allocator, cfg, gdn_w, normed[off .. off + span_len * d], span_len, sub_out[off .. off + span_len * d]);
            }
            for (0..total_rows * d) |i| h[i] += sub_out[i];

            const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
            const w_gate = try layer.w_gate.asSliceConst(f32);
            const w_up = try layer.w_up.asSliceConst(f32);
            const w_down = try layer.w_down.asSliceConst(f32);

            rmsNormRows(h, ffn_norm, cfg.norm_eps, total_rows, d, normed);
            try swigluFfn(allocator, normed, w_gate, w_up, w_down, total_rows, d, cfg.d_ff, sub_out);
            for (0..total_rows * d) |i| h[i] += sub_out[i];
            continue;
        }

        const w_k = try layer.w_k.asSliceConst(f32);
        const w_v = try layer.w_v.asSliceConst(f32);
        const is_last = (li == stop_layer);

        const k_bias = if (layer.k_bias) |*t| try t.asSliceConst(f32) else null;
        const v_bias = if (layer.v_bias) |*t| try t.asSliceConst(f32) else null;
        const k_norm = if (layer.k_norm) |*t| try t.asSliceConst(f32) else null;

        linear(normed, w_k, k_bias, total_rows, d, kv_dim, k_buf);
        linear(normed, w_v, v_bias, total_rows, d, kv_dim, v_buf);
        if (k_norm) |kn| applyPerHeadRmsNormInPlace(k_buf, kn, cfg.norm_eps, total_rows, cfg.n_kv_heads, cfg.head_dim);

        const use_rope = cfg.decLayerUsesRope(0, li);
        if (use_rope) {
            for (0..n_blocks) |bi| {
                const kv_off = bi * span_len * kv_dim;
                applyPartialRopeScaledInPlace(k_buf[kv_off .. kv_off + span_len * kv_dim], span_len, cfg.n_kv_heads, cfg.head_dim, rdim, span_rope_starts[bi], cfg.rope_theta, .{});
            }
        }

        const dst_layer_off = li * out_layer_stride;
        for (0..n_blocks) |bi| {
            const src_off = (bi * span_len + tail_start) * kv_dim;
            const dst_off = dst_layer_off + (out_tok_offset + bi * keep_tail) * kv_dim;
            @memcpy(out_k[dst_off .. dst_off + keep_tail * kv_dim], k_buf[src_off .. src_off + keep_tail * kv_dim]);
            @memcpy(out_v[dst_off .. dst_off + keep_tail * kv_dim], v_buf[src_off .. src_off + keep_tail * kv_dim]);
        }

        if (is_last) break;

        const w_q = try layer.w_q.asSliceConst(f32);
        const w_o = try layer.w_o.asSliceConst(f32);
        const q_bias = if (layer.q_bias) |*t| try t.asSliceConst(f32) else null;
        const q_norm = if (layer.q_norm) |*t| try t.asSliceConst(f32) else null;
        try projectQWithOptionalGate(
            allocator,
            normed,
            w_q,
            q_bias,
            total_rows,
            d,
            cfg.n_heads,
            cfg.head_dim,
            cfg.has_attn_output_gate,
            q_buf,
            if (cfg.has_attn_output_gate) gate_buf else null,
        );
        if (q_norm) |qn| applyPerHeadRmsNormInPlace(q_buf, qn, cfg.norm_eps, total_rows, cfg.n_heads, cfg.head_dim);
        if (use_rope) {
            for (0..n_blocks) |bi| {
                const q_off = bi * span_len * q_dim;
                applyPartialRopeScaledInPlace(q_buf[q_off .. q_off + span_len * q_dim], span_len, cfg.n_heads, cfg.head_dim, rdim, span_rope_starts[bi], cfg.rope_theta, .{});
            }
        }

        // Independent per-block causal self-attention within each `span_len`-token span.
        for (0..n_blocks) |bi| {
            const q_blk_base = bi * span_len * q_dim;
            const kv_blk_base = bi * span_len * kv_dim;
            for (0..span_len) |qp| {
                for (0..cfg.n_heads) |hd| {
                    const kv_h = hd / group_size;
                    const q_vec = q_buf[q_blk_base + (qp * cfg.n_heads + hd) * cfg.head_dim ..][0..cfg.head_dim];

                    var max_score: f32 = -std.math.inf(f32);
                    for (0..qp + 1) |kp| {
                        const k_vec = k_buf[kv_blk_base + (kp * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        var dot: f32 = 0.0;
                        for (0..cfg.head_dim) |di| dot += q_vec[di] * k_vec[di];
                        const s = dot * scale;
                        scores[kp] = s;
                        if (s > max_score) max_score = s;
                    }

                    var sum_exp: f32 = 0.0;
                    for (0..qp + 1) |kp| {
                        const e = @exp(scores[kp] - max_score);
                        scores[kp] = e;
                        sum_exp += e;
                    }
                    const inv_sum = 1.0 / sum_exp;

                    const out_head = ctx_buf[q_blk_base + (qp * cfg.n_heads + hd) * cfg.head_dim ..][0..cfg.head_dim];
                    @memset(out_head, 0.0);
                    for (0..qp + 1) |kp| {
                        const prob = scores[kp] * inv_sum;
                        const v_vec = v_buf[kv_blk_base + (kp * cfg.n_kv_heads + kv_h) * cfg.head_dim ..][0..cfg.head_dim];
                        for (0..cfg.head_dim) |di| out_head[di] += prob * v_vec[di];
                    }
                }
            }
        }

        if (cfg.has_attn_output_gate) {
            applyOutputSigmoidGateInPlace(ctx_buf, gate_buf);
        }

        linear(ctx_buf, w_o, null, total_rows, q_dim, d, sub_out);
        for (0..total_rows * d) |i| h[i] += sub_out[i];

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
        const w_gate = try layer.w_gate.asSliceConst(f32);
        const w_up = try layer.w_up.asSliceConst(f32);
        const w_down = try layer.w_down.asSliceConst(f32);

        rmsNormRows(h, ffn_norm, cfg.norm_eps, total_rows, d, normed);
        try swigluFfn(allocator, normed, w_gate, w_up, w_down, total_rows, d, cfg.d_ff, sub_out);
        for (0..total_rows * d) |i| h[i] += sub_out[i];
    }
}

/// Materializes contiguous eligible recall blocks `0 .. max_elig - 1` using a strictly causal
/// `H = block_len` warm-up halo (`[m-1, m]` for `m > 0`, `0` warm-up for `m == 0`), keeping ONLY
/// target block `m`'s `block_len` K/V entries in `out_k` / `out_v`.
pub fn materializeContiguousRecallBlocksWithHalo(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    dec0_stack: *const TransformerStackWeights,
    all_embs: []const f32,
    max_elig: usize,
    block_len: usize,
    rope_base: usize,
    out_k: []f32,
    out_v: []f32,
    out_layer_stride: usize,
) Error!void {
    if (max_elig == 0) return;
    const d = cfg.d_model;
    const rope0 = [_]usize{rope_base};
    try materializeRecallBlocksKvTail(
        allocator,
        cfg,
        dec0_stack,
        all_embs[0 .. block_len * d],
        &rope0,
        1,
        block_len,
        block_len,
        0,
        out_k,
        out_v,
        out_layer_stride,
    );
    if (max_elig <= 1) return;

    const halo_blocks = max_elig - 1;
    const span_len = 2 * block_len;
    const halo_embs = try allocator.alloc(f32, halo_blocks * span_len * d);
    defer allocator.free(halo_embs);
    const halo_ropes = try allocator.alloc(usize, halo_blocks);
    defer allocator.free(halo_ropes);
    for (0..halo_blocks) |bi| {
        const src_off = bi * block_len * d;
        @memcpy(halo_embs[bi * span_len * d ..][0 .. span_len * d], all_embs[src_off .. src_off + span_len * d]);
        halo_ropes[bi] = bi * block_len + rope_base;
    }
    try materializeRecallBlocksKvTail(
        allocator,
        cfg,
        dec0_stack,
        halo_embs,
        halo_ropes,
        halo_blocks,
        span_len,
        block_len,
        block_len,
        out_k,
        out_v,
        out_layer_stride,
    );
}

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
    return swaSplitRegionAttentionLayerWithRecall(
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
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
        out_pref,
        out_tok,
        capture,
        null,
        layer_idx,
    );
}

/// Single-layer 2-region (SWA) or 3-region (SWA + `enc[L]`-indexed sparse fine-block recall, ADR-0006)
/// attention for `dec[1]`. When `recall == null`, bit-identical to ADR-0002.
pub fn swaSplitRegionAttentionLayerWithRecall(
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
    recall: ?SwaRecallContext,
    layer_idx: usize,
) Error!void {
    return swaSplitRegionAttentionLayerWithRecallEx(
        allocator,
        norm_pref,
        norm_tok,
        w_q,
        w_k,
        w_v,
        w_o,
        .{},
        num_chunks,
        r_1,
        c_1,
        num_tokens,
        swa_window,
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
        out_pref,
        out_tok,
        capture,
        recall,
        layer_idx,
    );
}

pub fn swaSplitRegionAttentionLayerWithRecallEx(
    allocator: std.mem.Allocator,
    norm_pref: []const f32,
    norm_tok: []const f32,
    w_q: []const f32,
    w_k: []const f32,
    w_v: []const f32,
    w_o: []const f32,
    extras: AttentionExtras,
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
    recall: ?SwaRecallContext,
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
    const gate_pref: []f32 = if (extras.has_attn_output_gate)
        try allocator.alloc(f32, total_pref_rows * q_dim)
    else
        &.{};
    defer if (extras.has_attn_output_gate) allocator.free(gate_pref);
    const k_pref = try allocator.alloc(f32, total_pref_rows * kv_dim);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, total_pref_rows * kv_dim);
    defer allocator.free(v_pref);
    const ctx_pref = try allocator.alloc(f32, total_pref_rows * q_dim);
    defer allocator.free(ctx_pref);

    try projectQWithOptionalGate(
        allocator,
        norm_pref,
        w_q,
        extras.q_bias,
        total_pref_rows,
        d_model,
        n_heads,
        head_dim,
        extras.has_attn_output_gate,
        q_pref,
        if (extras.has_attn_output_gate) gate_pref else null,
    );
    linear(norm_pref, w_k, extras.k_bias, total_pref_rows, d_model, kv_dim, k_pref);
    linear(norm_pref, w_v, extras.v_bias, total_pref_rows, d_model, kv_dim, v_pref);

    if (extras.q_norm) |qn| applyPerHeadRmsNormInPlace(q_pref, qn, extras.norm_eps, total_pref_rows, n_heads, head_dim);
    if (extras.k_norm) |kn| applyPerHeadRmsNormInPlace(k_pref, kn, extras.norm_eps, total_pref_rows, n_kv_heads, head_dim);

    if (extras.use_rope) {
        for (0..num_chunks) |k| {
            const q_off = k * r_1 * q_dim;
            const kv_off = k * r_1 * kv_dim;
            applyPartialRopeScaledInPlace(q_pref[q_off .. q_off + r_1 * q_dim], r_1, n_heads, head_dim, extras.rotary_dim, k * c_1, rope_theta, .{});
            applyPartialRopeScaledInPlace(k_pref[kv_off .. kv_off + r_1 * kv_dim], r_1, n_kv_heads, head_dim, extras.rotary_dim, k * c_1, rope_theta, .{});
        }
    }

    const q_tok = try allocator.alloc(f32, num_tokens * q_dim);
    defer allocator.free(q_tok);
    const gate_tok: []f32 = if (extras.has_attn_output_gate and num_tokens > 0)
        try allocator.alloc(f32, num_tokens * q_dim)
    else
        &.{};
    defer if (extras.has_attn_output_gate and num_tokens > 0) allocator.free(gate_tok);
    const k_tok = try allocator.alloc(f32, num_tokens * kv_dim);
    defer allocator.free(k_tok);
    const v_tok = try allocator.alloc(f32, num_tokens * kv_dim);
    defer allocator.free(v_tok);
    const ctx_tok = try allocator.alloc(f32, num_tokens * q_dim);
    defer allocator.free(ctx_tok);

    if (num_tokens > 0) {
        try projectQWithOptionalGate(
            allocator,
            norm_tok,
            w_q,
            extras.q_bias,
            num_tokens,
            d_model,
            n_heads,
            head_dim,
            extras.has_attn_output_gate,
            q_tok,
            if (extras.has_attn_output_gate) gate_tok else null,
        );
        linear(norm_tok, w_k, extras.k_bias, num_tokens, d_model, kv_dim, k_tok);
        linear(norm_tok, w_v, extras.v_bias, num_tokens, d_model, kv_dim, v_tok);
        if (extras.q_norm) |qn| applyPerHeadRmsNormInPlace(q_tok, qn, extras.norm_eps, num_tokens, n_heads, head_dim);
        if (extras.k_norm) |kn| applyPerHeadRmsNormInPlace(k_tok, kn, extras.norm_eps, num_tokens, n_kv_heads, head_dim);
        if (extras.use_rope) {
            const tok_rope_off: usize = if (extras.identity_bypass) 0 else r_1;
            applyPartialRopeScaledInPlace(q_tok, num_tokens, n_heads, head_dim, extras.rotary_dim, tok_rope_off, rope_theta, .{});
            applyPartialRopeScaledInPlace(k_tok, num_tokens, n_kv_heads, head_dim, extras.rotary_dim, tok_rope_off, rope_theta, .{});
        }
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
                const tail_start: usize = if (num_tokens > ring_cap) num_tokens - ring_cap else 0;
                for (tail_start..num_tokens) |p| {
                    const slot = p % ring_cap;
                    const src_off = p * kv_dim;
                    const dst_off = dst_layer_off + slot * kv_dim;
                    @memcpy(dst_rk[dst_off .. dst_off + kv_dim], k_tok[src_off .. src_off + kv_dim]);
                    @memcpy(dst_rv[dst_off .. dst_off + kv_dim], v_tok[src_off .. src_off + kv_dim]);
                }
            }
        }
    }

    const max_recall_keys: usize = if (recall) |rc| rc.max_k_blocks * rc.block_len else 0;
    const max_keys = if (extras.identity_bypass) @max(num_tokens, r_1) else (r_1 + max_recall_keys + ring_cap);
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

    // 2. Token split-region attention:
    //    Region 1: Ephemeral coarse prefix U_k[0..r_1-1]
    //    Region 2 (optional, ADR-0006): Recalled fine blocks recall_kv[0..n_recall-1] (strictly < p - W)
    //    Region 3: Persistent local SWA window t[max(0, p-W)..p]
    for (0..num_tokens) |p| {
        const k = p / c_1;
        const pref_kv_base = k * r_1 * kv_dim;
        const eff_r1: usize = if (extras.identity_bypass) 0 else r_1;
        const q_start: usize = if (extras.identity_bypass) 0 else if (p > swa_window) p - swa_window else 0;
        const tok_keys = p - q_start + 1;

        var n_sel_blks: usize = 0;
        var sel_blks_slice: []const u32 = &.{};
        var rec_layer_k: []const f32 = &.{};
        var rec_layer_v: []const f32 = &.{};
        var blk_len: usize = 0;
        if (!extras.identity_bypass) {
            if (recall) |rc| {
                const g = p / rc.block_len;
                if (g < rc.meta_sel_counts.len) {
                    n_sel_blks = rc.meta_sel_counts[g];
                    if (n_sel_blks > 0) {
                        blk_len = rc.block_len;
                        sel_blks_slice = rc.meta_sel_blocks[g * rc.max_k_blocks .. g * rc.max_k_blocks + n_sel_blks];
                        rec_layer_k = rc.recall_k[layer_idx * rc.layer_stride ..];
                        rec_layer_v = rc.recall_v[layer_idx * rc.layer_stride ..];
                    }
                }
            }
        }
        const recall_keys = n_sel_blks * blk_len;
        const total_keys = eff_r1 + recall_keys + tok_keys;

        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const q_vec = q_tok[(p * n_heads + h) * head_dim ..][0..head_dim];

            var max_score: f32 = -std.math.inf(f32);
            // Region 1: Prefix
            for (0..eff_r1) |kr| {
                const k_vec = k_pref[pref_kv_base + (kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                const s = dot * scale;
                scores[kr] = s;
                if (s > max_score) max_score = s;
            }
            // Region 2: Recalled fine blocks
            for (0..n_sel_blks) |bi| {
                const mat_slot: usize = sel_blks_slice[bi];
                for (0..blk_len) |ti| {
                    const row = mat_slot * blk_len + ti;
                    const k_vec = rec_layer_k[(row * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                    const s = dot * scale;
                    scores[eff_r1 + bi * blk_len + ti] = s;
                    if (s > max_score) max_score = s;
                }
            }
            // Region 3: Local SWA window (or full causal `0..p` in `identity_bypass`)
            for (0..tok_keys) |ti| {
                const q_pos = q_start + ti;
                const k_vec = k_tok[(q_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += q_vec[d] * k_vec[d];
                const s = dot * scale;
                scores[eff_r1 + recall_keys + ti] = s;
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
            for (0..eff_r1) |kr| {
                const prob = scores[kr] * inv_sum;
                const v_vec = v_pref[pref_kv_base + (kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
            }
            for (0..n_sel_blks) |bi| {
                const mat_slot: usize = sel_blks_slice[bi];
                for (0..blk_len) |ti| {
                    const row = mat_slot * blk_len + ti;
                    const prob = scores[eff_r1 + bi * blk_len + ti] * inv_sum;
                    const v_vec = rec_layer_v[(row * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
                }
            }
            for (0..tok_keys) |ti| {
                const q_pos = q_start + ti;
                const prob = scores[eff_r1 + recall_keys + ti] * inv_sum;
                const v_vec = v_tok[(q_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| out_head[d] += prob * v_vec[d];
            }
        }
    }

    if (extras.has_attn_output_gate) {
        applyOutputSigmoidGateInPlace(ctx_pref, gate_pref);
        if (num_tokens > 0) {
            applyOutputSigmoidGateInPlace(ctx_tok, gate_tok);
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
    return swaDecoderStackForwardWithRecall(
        allocator,
        cfg,
        stack,
        prefixes,
        tokens,
        num_chunks,
        r_1,
        c_1,
        num_tokens,
        out_prefix0_last,
        out_tokens,
        capture,
        null,
    );
}

pub fn swaDecoderStackForwardWithRecall(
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
    recall: ?SwaRecallContext,
) Error!void {
    return swaDecoderStackForwardWithRecallEx(
        allocator,
        cfg,
        stack,
        prefixes,
        tokens,
        num_chunks,
        r_1,
        c_1,
        num_tokens,
        out_prefix0_last,
        out_tokens,
        capture,
        recall,
        false,
    );
}

pub fn swaDecoderStackForwardWithRecallEx(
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
    recall: ?SwaRecallContext,
    identity_bypass: bool,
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
        rmsNormRows(h_pref, attn_norm, cfg.norm_eps, total_pref_rows, d, norm_pref);
        if (num_tokens > 0) rmsNormRows(h_tok, attn_norm, cfg.norm_eps, num_tokens, d, norm_tok);

        if (layer.layer_kind == .linear_attention) {
            const gdn_w = &layer.gdn.?;
            // Ephemeral chunk prefixes each start from fresh zero GDN state.
            for (0..num_chunks) |k| {
                const off = k * r_1 * d;
                try gdnLayerForwardStateless(
                    allocator,
                    cfg,
                    gdn_w,
                    norm_pref[off .. off + r_1 * d],
                    r_1,
                    sub_pref[off .. off + r_1 * d],
                );
            }
            // Token stream maintains continuous recurrent GDN state across all tokens.
            if (num_tokens > 0) {
                const cap_gdn: ?*GdnLayerState = if (capture) |cap|
                    if (cap.swa_gdn_capture) |sg| sg.layerState(layer_idx) else null
                else
                    null;
                if (cap_gdn) |gdn_st| {
                    try gdnLayerForwardSequence(allocator, cfg, gdn_w, gdn_st, norm_tok, num_tokens, sub_tok);
                } else {
                    try gdnLayerForwardStateless(allocator, cfg, gdn_w, norm_tok, num_tokens, sub_tok);
                }
            }
        } else {
            const w_q = try layer.w_q.asSliceConst(f32);
            const w_k = try layer.w_k.asSliceConst(f32);
            const w_v = try layer.w_v.asSliceConst(f32);
            const w_o = try layer.w_o.asSliceConst(f32);

            const extras = AttentionExtras{
                .q_bias = if (layer.q_bias) |*t| try t.asSliceConst(f32) else null,
                .k_bias = if (layer.k_bias) |*t| try t.asSliceConst(f32) else null,
                .v_bias = if (layer.v_bias) |*t| try t.asSliceConst(f32) else null,
                .q_norm = if (layer.q_norm) |*t| try t.asSliceConst(f32) else null,
                .k_norm = if (layer.k_norm) |*t| try t.asSliceConst(f32) else null,
                .norm_eps = cfg.norm_eps,
                .use_rope = cfg.decLayerUsesRope(0, layer_idx),
                .has_attn_output_gate = cfg.has_attn_output_gate,
                .rotary_dim = cfg.rotaryDim(),
                .identity_bypass = identity_bypass,
            };

            try swaSplitRegionAttentionLayerWithRecallEx(
                allocator,
                norm_pref,
                norm_tok,
                w_q,
                w_k,
                w_v,
                w_o,
                extras,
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
                recall,
                layer_idx,
            );
        }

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
