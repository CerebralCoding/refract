const std = @import("std");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

const MuseConfig = config_mod.MuseConfig;
const MuseVisionConfig = config_mod.MuseVisionConfig;
const MuseHostWeights = config_mod.MuseHostWeights;
const MuseVisionHostWeights = config_mod.MuseVisionHostWeights;
const Hint8HostMatrix = config_mod.Hint8HostMatrix;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;

extern "c" fn erf(x: f64) f64;
const INV_SQRT2_F64: f64 = 1.0 / @sqrt(2.0);

fn geluExact(x: f64) f64 {
    return 0.5 * x * (1.0 + erf(x * INV_SQRT2_F64));
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Weightless FP64-accumulated RMSNorm (`MuseGlimmerScalelessRMSNorm`: `embed_norm`, `perception_emb_norm`, `q_norm`, `k_norm`).
pub fn scalelessRmsNorm(x: []const f32, dst: []f32, eps: f32) void {
    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const d: f64 = v;
        sum_sq += d * d;
    }
    const inv_rms: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, dst) |v, *o| {
        o.* = @floatCast(@as(f64, v) * inv_rms);
    }
}

/// Weighted FP64-accumulated RMSNorm (uses pre-folded effective weight `w_eff = 1.0 + raw_weight`).
pub fn rmsNorm(x: []const f32, w: []const f32, dst: []f32, eps: f32) void {
    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const d: f64 = v;
        sum_sq += d * d;
    }
    const inv_rms: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, w, dst) |v, wi, *o| {
        o.* = @floatCast(@as(f64, v) * inv_rms * @as(f64, wi));
    }
}

/// LayerNorm with weight & bias (for Vision Tower `ln_pre`, `ln_post`, `norm1`, `norm2`).
pub fn layerNorm(x: []const f32, w: []const f32, b: []const f32, dst: []f32, eps: f32) void {
    const n_f: f64 = @floatFromInt(x.len);
    var sum: f64 = 0.0;
    for (x) |v| sum += @as(f64, v);
    const mean = sum / n_f;
    var var_sum: f64 = 0.0;
    for (x) |v| {
        const diff = @as(f64, v) - mean;
        var_sum += diff * diff;
    }
    const inv_std = 1.0 / @sqrt(var_sum / n_f + @as(f64, eps));
    for (x, w, b, dst) |v, wi, bi, *o| {
        o.* = @floatCast((@as(f64, v) - mean) * inv_std * @as(f64, wi) + @as(f64, bi));
    }
}

/// Forward signed 256-pt FWHT on an input activation vector (matches GPU `HINT8-PC` dot product!).
fn fwhtRotateVec(x: []const f32, out: []f32, seed: u32) void {
    const num_blocks = x.len / HINT8_BLOCK_SIZE;
    for (0..num_blocks) |b| {
        const base = b * HINT8_BLOCK_SIZE;
        var blk: [HINT8_BLOCK_SIZE]f32 = undefined;
        for (0..HINT8_BLOCK_SIZE) |j| {
            blk[j] = x[base + j] * metal.int8_kernels.hadamardSignF32(@intCast(base + j), seed);
        }
        metal.int8_kernels.fwht256InPlace(&blk);
        @memcpy(out[base .. base + HINT8_BLOCK_SIZE], &blk);
    }
}

/// Exact FP64-accumulated `y = W * x (+ bias)` in the rotated HINT8-PC basis (zero rotation drift).
pub fn hint8Matvec(mat: *const Hint8HostMatrix, x_rot: []const f32, bias: ?[]const f32, y: []f32) void {
    const rows = mat.rows;
    const cols = mat.cols;
    for (0..rows) |r| {
        const w_row = mat.weight[r * cols .. (r + 1) * cols];
        var acc: f64 = 0.0;
        for (0..cols) |c| {
            acc += @as(f64, @floatFromInt(w_row[c])) * @as(f64, x_rot[c]);
        }
        var val = acc * @as(f64, mat.scales[r]);
        if (bias) |b| val += @as(f64, b[r]);
        y[r] = @floatCast(val);
    }
}

/// Half-split RoPE over full `head_dim` (`[0..hd/2)` paired with `[hd/2..hd)`).
fn applyRopeHalfSplit(vec: []f32, pos: usize, theta: f32) void {
    const hd = vec.len;
    const half = hd / 2;
    const p_f: f64 = @floatFromInt(pos);
    const th: f64 = @floatCast(theta);
    for (0..half) |i| {
        const exponent = (@as(f64, @floatFromInt(2 * i))) / @as(f64, @floatFromInt(hd));
        const freq = 1.0 / std.math.pow(f64, th, exponent);
        const angle = p_f * freq;
        const c = @cos(angle);
        const s = @sin(angle);
        const x0: f64 = vec[i];
        const x1: f64 = vec[i + half];
        vec[i] = @floatCast(x0 * c - x1 * s);
        vec[i + half] = @floatCast(x0 * s + x1 * c);
    }
}

const CpuLayerKv = struct {
    k: []f32, // [max_seq, kv_dim]
    v: []f32, // [max_seq, kv_dim]

    fn init(allocator: std.mem.Allocator, max_seq: usize, kv_dim: usize) !CpuLayerKv {
        const k = try allocator.alloc(f32, max_seq * kv_dim);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, max_seq * kv_dim);
        @memset(k, 0);
        @memset(v, 0);
        return .{ .k = k, .v = v };
    }

    fn deinit(self: *CpuLayerKv, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
    }
};

/// Normative FP64-accumulated CPU reference oracle for Muse Glimmer 1.5 text decoding.
pub const MuseCpuSession = struct {
    allocator: std.mem.Allocator,
    weights: *const MuseHostWeights,
    max_seq: usize,
    pos: usize = 0,
    kv: []CpuLayerKv,

    // Reusable scratch buffers
    h: []f32,
    norm_buf: []f32,
    rot_d: []f32,
    rot_q: []f32,
    rot_ff: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    gate_buf: []f32,
    attn_out: []f32,
    proj_out: []f32,
    mlp_gate: []f32,
    mlp_up: []f32,
    mlp_mid: []f32,
    scores: []f64,
    logits: []f32,

    pub fn init(allocator: std.mem.Allocator, weights: *const MuseHostWeights, max_seq: usize) !MuseCpuSession {
        const cfg = &weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        const kv = try allocator.alloc(CpuLayerKv, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv[0..built]) |*lk| lk.deinit(allocator);
            allocator.free(kv);
        }
        for (0..cfg.num_hidden_layers) |li| {
            kv[li] = try CpuLayerKv.init(allocator, max_seq, kv_dim);
            built += 1;
        }

        const h = try allocator.alloc(f32, d);
        errdefer allocator.free(h);
        const norm_buf = try allocator.alloc(f32, d);
        errdefer allocator.free(norm_buf);
        const rot_d = try allocator.alloc(f32, d);
        errdefer allocator.free(rot_d);
        const rot_q = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(rot_q);
        const rot_ff = try allocator.alloc(f32, ff);
        errdefer allocator.free(rot_ff);
        const q_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_buf);
        const gate_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(gate_buf);
        const attn_out = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, d);
        errdefer allocator.free(proj_out);
        const mlp_gate = try allocator.alloc(f32, ff);
        errdefer allocator.free(mlp_gate);
        const mlp_up = try allocator.alloc(f32, ff);
        errdefer allocator.free(mlp_up);
        const mlp_mid = try allocator.alloc(f32, ff);
        errdefer allocator.free(mlp_mid);
        const scores = try allocator.alloc(f64, max_seq);
        errdefer allocator.free(scores);
        const logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(logits);

        return .{
            .allocator = allocator,
            .weights = weights,
            .max_seq = max_seq,
            .kv = kv,
            .h = h,
            .norm_buf = norm_buf,
            .rot_d = rot_d,
            .rot_q = rot_q,
            .rot_ff = rot_ff,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .gate_buf = gate_buf,
            .attn_out = attn_out,
            .proj_out = proj_out,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_mid = mlp_mid,
            .scores = scores,
            .logits = logits,
        };
    }

    pub fn deinit(self: *MuseCpuSession) void {
        const a = self.allocator;
        for (self.kv) |*lk| lk.deinit(a);
        a.free(self.kv);
        a.free(self.h);
        a.free(self.norm_buf);
        a.free(self.rot_d);
        a.free(self.rot_q);
        a.free(self.rot_ff);
        a.free(self.q_buf);
        a.free(self.k_buf);
        a.free(self.v_buf);
        a.free(self.gate_buf);
        a.free(self.attn_out);
        a.free(self.proj_out);
        a.free(self.mlp_gate);
        a.free(self.mlp_up);
        a.free(self.mlp_mid);
        a.free(self.scores);
        a.free(self.logits);
    }

    pub fn reset(self: *MuseCpuSession) void {
        self.pos = 0;
    }

    /// Runs a single token forward pass starting from a token ID (applies `embed_norm`).
    pub fn stepToken(self: *MuseCpuSession, tok: u32, compute_logits: bool) ![]const f32 {
        const cfg = &self.weights.config;
        if (tok >= cfg.vocab_size) return error.InvalidTokenId;
        self.weights.embed_tokens.dequantizeRowToF32(tok, self.norm_buf);
        scalelessRmsNorm(self.norm_buf, self.h, cfg.rms_norm_eps);
        return self.stepHidden(compute_logits);
    }

    /// Runs a single step from a pre-normalized embedding vector (e.g., scattered vision token).
    pub fn stepEmbed(self: *MuseCpuSession, embed: []const f32, compute_logits: bool) ![]const f32 {
        @memcpy(self.h, embed);
        return self.stepHidden(compute_logits);
    }

    fn stepHidden(self: *MuseCpuSession, compute_logits: bool) ![]const f32 {
        const cfg = &self.weights.config;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        const cur_pos = self.pos;
        const d = cfg.hidden_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const kv_dim = cfg.kvDim();
        const gqa = n_heads / n_kv;
        const inv_sqrt_hd: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

        for (0..cfg.num_hidden_layers) |li| {
            const lw = &self.weights.layers[li];

            // 1. Pre-attention RMSNorm (`rms_norm_eps`)
            rmsNorm(self.h, lw.input_layernorm, self.norm_buf, cfg.rms_norm_eps);
            fwhtRotateVec(self.norm_buf, self.rot_d, lw.q_proj.seed);

            // 2. Q, K, V, Gate projections
            hint8Matvec(&lw.q_proj, self.rot_d, null, self.q_buf);
            hint8Matvec(&lw.k_proj, self.rot_d, null, self.k_buf);
            hint8Matvec(&lw.v_proj, self.rot_d, null, self.v_buf);
            hint8Matvec(&lw.gate_proj, self.rot_d, null, self.gate_buf);

            // 3. Per-head scaleless QK-RMSNorm (`rms_norm_eps`), Q * qk_scale_factor, optional RoPE
            const theta = cfg.layer_rope_theta[li];
            for (0..n_heads) |hi| {
                const qh = self.q_buf[hi * hd .. (hi + 1) * hd];
                scalelessRmsNorm(qh, qh, cfg.rms_norm_eps);
                for (qh) |*v| v.* *= cfg.qk_scale_factor;
                if (theta > 0.0) applyRopeHalfSplit(qh, cur_pos, theta);
            }
            for (0..n_kv) |kvi| {
                const kh = self.k_buf[kvi * hd .. (kvi + 1) * hd];
                scalelessRmsNorm(kh, kh, cfg.rms_norm_eps);
                if (theta > 0.0) applyRopeHalfSplit(kh, cur_pos, theta);
            }

            // 4. Write K, V to KV cache
            @memcpy(self.kv[li].k[cur_pos * kv_dim .. (cur_pos + 1) * kv_dim], self.k_buf);
            @memcpy(self.kv[li].v[cur_pos * kv_dim .. (cur_pos + 1) * kv_dim], self.v_buf);

            // 5. Causal GQA SDPA (sliding window W=2048 on local layers, full causal on global layers)
            const start_pos: usize = if (cfg.layer_types[li] == .sliding_attention and cur_pos + 1 > cfg.sliding_window)
                cur_pos + 1 - cfg.sliding_window
            else
                0;
            const win_len = cur_pos + 1 - start_pos;

            for (0..n_heads) |hi| {
                const kvi = hi / gqa;
                const qh = self.q_buf[hi * hd .. (hi + 1) * hd];
                var max_s: f64 = -std.math.inf(f64);
                for (0..win_len) |wi| {
                    const t = start_pos + wi;
                    const kh = self.kv[li].k[t * kv_dim + kvi * hd ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |j| dot += @as(f64, qh[j]) * @as(f64, kh[j]);
                    const s = dot * inv_sqrt_hd;
                    self.scores[wi] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f64 = 0.0;
                for (0..win_len) |wi| {
                    const e = @exp(self.scores[wi] - max_s);
                    self.scores[wi] = e;
                    sum_e += e;
                }
                const inv_sum = 1.0 / sum_e;
                const oh = self.attn_out[hi * hd .. (hi + 1) * hd];
                const gh = self.gate_buf[hi * hd .. (hi + 1) * hd];
                for (0..hd) |j| {
                    var acc: f64 = 0.0;
                    for (0..win_len) |wi| {
                        const t = start_pos + wi;
                        const v_val: f64 = self.kv[li].v[t * kv_dim + kvi * hd + j];
                        acc += (self.scores[wi] * inv_sum) * v_val;
                    }
                    // 6. Elementwise sigmoid attention output gate
                    oh[j] = @floatCast(acc * sigmoidF64(@as(f64, gh[j])));
                }
            }

            // 7. Output projection + post-attention RMSNorm (`post_norm_eps`) + residual add
            fwhtRotateVec(self.attn_out, self.rot_q, lw.o_proj.seed);
            hint8Matvec(&lw.o_proj, self.rot_q, null, self.proj_out);
            rmsNorm(self.proj_out, lw.post_attention_layernorm, self.norm_buf, cfg.post_norm_eps);
            for (0..d) |i| self.h[i] += self.norm_buf[i];

            // 8. Pre-FFN RMSNorm (`rms_norm_eps`) + SwiGLU MLP + post-FFN RMSNorm (`post_norm_eps`) + residual
            rmsNorm(self.h, lw.pre_feedforward_layernorm, self.norm_buf, cfg.rms_norm_eps);
            fwhtRotateVec(self.norm_buf, self.rot_d, lw.mlp_gate_proj.seed);
            hint8Matvec(&lw.mlp_gate_proj, self.rot_d, null, self.mlp_gate);
            hint8Matvec(&lw.mlp_up_proj, self.rot_d, null, self.mlp_up);
            for (0..cfg.intermediate_size) |i| {
                self.mlp_mid[i] = @floatCast(siluF64(@as(f64, self.mlp_gate[i])) * @as(f64, self.mlp_up[i]));
            }
            fwhtRotateVec(self.mlp_mid, self.rot_ff, lw.mlp_down_proj.seed);
            hint8Matvec(&lw.mlp_down_proj, self.rot_ff, null, self.proj_out);
            rmsNorm(self.proj_out, lw.post_feedforward_layernorm, self.norm_buf, cfg.post_norm_eps);
            for (0..d) |i| self.h[i] += self.norm_buf[i];
        }

        self.pos += 1;

        if (!compute_logits) return self.logits[0..0];

        // 9. Final RMSNorm (`rms_norm_eps`) -> lm_head -> output_multiplier -> final_logit_softcapping
        rmsNorm(self.h, self.weights.final_norm, self.norm_buf, cfg.rms_norm_eps);
        fwhtRotateVec(self.norm_buf, self.rot_d, self.weights.lm_head.seed);
        hint8Matvec(&self.weights.lm_head, self.rot_d, null, self.logits);

        const mul: f64 = @floatCast(cfg.output_multiplier);
        const cap: f64 = @floatCast(cfg.final_logit_softcapping);
        for (self.logits) |*lv| {
            var v = @as(f64, lv.*) * mul;
            if (cap > 0.0) {
                v = cap * std.math.tanh(v / cap);
            }
            lv.* = @floatCast(v);
        }
        return self.logits;
    }

    pub fn prefill(self: *MuseCpuSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        var out: []const f32 = self.logits[0..0];
        for (tokens, 0..) |tok, i| {
            out = try self.stepToken(tok, i + 1 == tokens.len);
        }
        return out;
    }
};

/// Bilinear interpolation of `[pos_h, pos_w, D]` position embedding table to `[gh, gw, D]`.
/// When `use_ij == true` (Muse Glimmer 1.5), row index `i in 0..gh-1` maps onto `0..pos_h-1`
/// and col index `j in 0..gw-1` maps onto `0..pos_w-1`.
pub fn interpolateVisionPosEmbed(
    table: []const f16,
    pos_h: usize,
    pos_w: usize,
    dv: usize,
    gh: usize,
    gw: usize,
    use_ij: bool,
    out: []f32,
) void {
    std.debug.assert(out.len == gh * gw * dv);
    const ph_f: f64 = @floatFromInt(pos_h);
    const pw_f: f64 = @floatFromInt(pos_w);
    const gh_f: f64 = @floatFromInt(gh);
    const gw_f: f64 = @floatFromInt(gw);

    for (0..gh) |r| {
        // align_corners=False bilinear coordinates: (idx + 0.5) * src / dst - 0.5
        const y_raw = (@as(f64, @floatFromInt(r)) + 0.5) * ph_f / gh_f - 0.5;
        const y_clamped = std.math.clamp(y_raw, 0.0, ph_f - 1.0);
        const y0: usize = @intFromFloat(@floor(y_clamped));
        const y1: usize = @min(y0 + 1, pos_h - 1);
        const wy: f64 = y_clamped - @as(f64, @floatFromInt(y0));

        for (0..gw) |c| {
            const x_raw = (@as(f64, @floatFromInt(c)) + 0.5) * pw_f / gw_f - 0.5;
            const x_clamped = std.math.clamp(x_raw, 0.0, pw_f - 1.0);
            const x0: usize = @intFromFloat(@floor(x_clamped));
            const x1: usize = @min(x0 + 1, pos_w - 1);
            const wx: f64 = x_clamped - @as(f64, @floatFromInt(x0));

            const w00 = (1.0 - wy) * (1.0 - wx);
            const w01 = (1.0 - wy) * wx;
            const w10 = wy * (1.0 - wx);
            const w11 = wy * wx;

            const idx00 = if (use_ij) y0 * pos_w + x0 else x0 * pos_h + y0;
            const idx01 = if (use_ij) y0 * pos_w + x1 else x1 * pos_h + y0;
            const idx10 = if (use_ij) y1 * pos_w + x0 else x0 * pos_h + y1;
            const idx11 = if (use_ij) y1 * pos_w + x1 else x1 * pos_h + y1;

            const dst_row = out[(r * gw + c) * dv ..][0..dv];
            for (0..dv) |k| {
                const v00: f64 = @floatCast(table[idx00 * dv + k]);
                const v01: f64 = @floatCast(table[idx01 * dv + k]);
                const v10: f64 = @floatCast(table[idx10 * dv + k]);
                const v11: f64 = @floatCast(table[idx11 * dv + k]);
                dst_row[k] = @floatCast(w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11);
            }
        }
    }
}

/// 1-indexed 2D axial RoPE on a single vision head `[hd]` (`hd % 4 == 0`):
/// First `hd/2` dims rotate by 1-indexed `pos_h`, second `hd/2` dims rotate by 1-indexed `pos_w`
/// using half-split within each `hd/2` axial half (equivalently `cos/sin` of `[h_freqs, w_freqs]` repeated).
pub fn applyVision2dRope(head: []f32, pos_h_1idx: usize, pos_w_1idx: usize, theta: f32) void {
    const hd = head.len;
    const half = hd / 2;
    const quarter = hd / 4;
    const ph: f64 = @floatFromInt(pos_h_1idx);
    const pw: f64 = @floatFromInt(pos_w_1idx);
    const th: f64 = @floatCast(theta);
    const denom: f64 = @floatFromInt(half);

    // Note: HF MuseGlimmerVisionRotaryEmbedding computes `inv_freq` over `head_dim // 2` (`quarter` freqs),
    // builds `freqs = cat([h * inv_freq, w * inv_freq])` of length `half`, then `emb = cat([freqs, freqs])` of length `hd`,
    // and applies standard `rotate_half` (`[-x[half:], x[:half]]`).
    for (0..quarter) |i| {
        const exp_v = @as(f64, @floatFromInt(2 * i)) / denom;
        const inv_f = 1.0 / std.math.pow(f64, th, exp_v);

        // W half: indices `i` and `i + half` (`[freq_w, freq_h, freq_w, freq_h]`)
        const ang_w = pw * inv_f;
        const cw = @cos(ang_w);
        const sw = @sin(ang_w);
        const wx0: f64 = head[i];
        const wx1: f64 = head[i + half];
        head[i] = @floatCast(wx0 * cw - wx1 * sw);
        head[i + half] = @floatCast(wx0 * sw + wx1 * cw);

        // H half: indices `quarter + i` and `quarter + i + half`
        const ang_h = ph * inv_f;
        const ch = @cos(ang_h);
        const sh = @sin(ang_h);
        const hx0: f64 = head[quarter + i];
        const hx1: f64 = head[quarter + i + half];
        head[quarter + i] = @floatCast(hx0 * ch - hx1 * sh);
        head[quarter + i + half] = @floatCast(hx0 * sh + hx1 * ch);
    }
}

/// Normative FP64-accumulated CPU Vision Tower oracle matching GPU `MuseVisionEncoder`.
/// `patches`: `[gh * gw, patch_in]` in row-major `(r, c)` order.
/// Returns `[(gh / merge) * (gw / merge), text_hidden_size]` post-`perception_emb_norm` embeddings.
pub fn encodeVisionCpu(
    allocator: std.mem.Allocator,
    cfg: *const MuseConfig,
    vw: *const MuseVisionHostWeights,
    patches: []const f32,
    gh: usize,
    gw: usize,
) ![]f32 {
    const vc = cfg.vision_config;
    const dv = vc.hidden_size;
    const dff_v = vc.intermediate_size;
    const n_heads = vc.num_attention_heads;
    const hd = vc.headDim();
    const pin = vc.patchInputDim();
    const m = vc.merge_size;
    const n_patches = gh * gw;
    const n_merged = (gh / m) * (gw / m);
    const win_p = vc.windowPatches();

    // 1. Patch projection + interpolated position embeddings + ln_pre
    var hidden = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(hidden);
    const pos_emb = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(pos_emb);
    interpolateVisionPosEmbed(vw.position_embedding_table, vc.pos_emb_height, vc.pos_emb_width, dv, gh, gw, vc.use_ij_pos_encoding, pos_emb);

    for (0..n_patches) |p| {
        const p_in = patches[p * pin ..][0..pin];
        const dst = hidden[p * dv ..][0..dv];
        for (0..dv) |o| {
            var acc: f64 = 0.0;
            const w_row = vw.patch_embedding[o * pin ..][0..pin];
            for (0..pin) |k| {
                acc += @as(f64, @floatCast(w_row[k])) * @as(f64, p_in[k]);
            }
            dst[o] = @floatCast(acc + @as(f64, pos_emb[p * dv + o]));
        }
        layerNorm(dst, vw.ln_pre_w, vw.ln_pre_b, dst, vc.layer_norm_eps);
    }

    // Build window grouping assignments: each patch `(r, c)` belongs to window `(r / win_p, c / win_p)`.
    const n_win_w = (gw + win_p - 1) / win_p;
    const win_id = try allocator.alloc(usize, n_patches);
    defer allocator.free(win_id);
    for (0..gh) |r| {
        for (0..gw) |c| {
            win_id[r * gw + c] = (r / win_p) * n_win_w + (c / win_p);
        }
    }

    // Working buffers
    const norm_all = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(norm_all);
    const q_all = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(q_all);
    const k_all = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(k_all);
    const v_all = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(v_all);
    const attn_all = try allocator.alloc(f32, n_patches * dv);
    defer allocator.free(attn_all);
    const rot_dv = try allocator.alloc(f32, dv);
    defer allocator.free(rot_dv);
    const rot_ff = try allocator.alloc(f32, dff_v);
    defer allocator.free(rot_ff);
    const mlp_mid = try allocator.alloc(f32, dff_v);
    defer allocator.free(mlp_mid);
    const proj_tmp = try allocator.alloc(f32, dv);
    defer allocator.free(proj_tmp);
    const scores = try allocator.alloc(f64, n_patches);
    defer allocator.free(scores);

    const inv_sqrt_hd: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    // 2. 50 Vision Transformer blocks
    for (0..vc.num_hidden_layers) |vli| {
        const vl = &vw.layers[vli];
        const is_window = vc.layerType(vli) == .window_attention;

        for (0..n_patches) |p| {
            layerNorm(hidden[p * dv ..][0..dv], vl.norm1_w, vl.norm1_b, norm_all[p * dv ..][0..dv], vc.layer_norm_eps);
            fwhtRotateVec(norm_all[p * dv ..][0..dv], rot_dv, vl.q_proj.seed);
            hint8Matvec(&vl.q_proj, rot_dv, vl.q_bias, q_all[p * dv ..][0..dv]);
            hint8Matvec(&vl.k_proj, rot_dv, vl.k_bias, k_all[p * dv ..][0..dv]);
            hint8Matvec(&vl.v_proj, rot_dv, vl.v_bias, v_all[p * dv ..][0..dv]);

            const r = p / gw;
            const c = p % gw;
            for (0..n_heads) |hi| {
                applyVision2dRope(q_all[p * dv + hi * hd ..][0..hd], r + 1, c + 1, vc.rope_theta);
                applyVision2dRope(k_all[p * dv + hi * hd ..][0..hd], r + 1, c + 1, vc.rope_theta);
            }
        }

        // Bidirectional full or window self-attention
        for (0..n_patches) |p| {
            const pw_id = win_id[p];
            for (0..n_heads) |hi| {
                const qh = q_all[p * dv + hi * hd ..][0..hd];
                var max_s: f64 = -std.math.inf(f64);
                for (0..n_patches) |q_idx| {
                    if (is_window and win_id[q_idx] != pw_id) {
                        scores[q_idx] = -std.math.inf(f64);
                        continue;
                    }
                    const kh = k_all[q_idx * dv + hi * hd ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |j| dot += @as(f64, qh[j]) * @as(f64, kh[j]);
                    const s = dot * inv_sqrt_hd;
                    scores[q_idx] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f64 = 0.0;
                for (0..n_patches) |q_idx| {
                    if (is_window and win_id[q_idx] != pw_id) {
                        scores[q_idx] = 0.0;
                        continue;
                    }
                    const e = @exp(scores[q_idx] - max_s);
                    scores[q_idx] = e;
                    sum_e += e;
                }
                const inv_sum = 1.0 / sum_e;
                const oh = attn_all[p * dv + hi * hd ..][0..hd];
                for (0..hd) |j| {
                    var acc: f64 = 0.0;
                    for (0..n_patches) |q_idx| {
                        const prob = scores[q_idx] * inv_sum;
                        if (prob == 0.0) continue;
                        acc += prob * @as(f64, v_all[q_idx * dv + hi * hd + j]);
                    }
                    oh[j] = @floatCast(acc);
                }
            }
            fwhtRotateVec(attn_all[p * dv ..][0..dv], rot_dv, vl.o_proj.seed);
            hint8Matvec(&vl.o_proj, rot_dv, vl.o_bias, proj_tmp);
            for (0..dv) |j| hidden[p * dv + j] += proj_tmp[j];
        }

        // MLP: norm2 -> fc1 -> gelu -> fc2 + residual
        for (0..n_patches) |p| {
            layerNorm(hidden[p * dv ..][0..dv], vl.norm2_w, vl.norm2_b, proj_tmp, vc.layer_norm_eps);
            fwhtRotateVec(proj_tmp, rot_dv, vl.fc1.seed);
            hint8Matvec(&vl.fc1, rot_dv, vl.fc1_bias, mlp_mid);
            for (mlp_mid) |*v| v.* = @floatCast(geluExact(@as(f64, v.*)));
            fwhtRotateVec(mlp_mid, rot_ff, vl.fc2.seed);
            hint8Matvec(&vl.fc2, rot_ff, vl.fc2_bias, proj_tmp);
            for (0..dv) |j| hidden[p * dv + j] += proj_tmp[j];
        }
    }

    // 3. ln_post
    for (0..n_patches) |p| {
        const dst = hidden[p * dv ..][0..dv];
        layerNorm(dst, vw.ln_post_w, vw.ln_post_b, dst, vc.layer_norm_eps);
    }

    // 4. Pixel shuffle (`merge_size = 2`) -> vision_adapter (`gelu(fc2(gelu(fc1(x))))`) -> vision_projection -> perception_emb_norm
    const out_embeds = try allocator.alloc(f32, n_merged * cfg.hidden_size);
    errdefer allocator.free(out_embeds);

    const shuffled = try allocator.alloc(f32, vc.out_hidden_size);
    defer allocator.free(shuffled);
    const rot_out = try allocator.alloc(f32, vc.out_hidden_size);
    defer allocator.free(rot_out);
    const a1 = try allocator.alloc(f32, vc.projector_hidden_size);
    defer allocator.free(a1);
    const a2 = try allocator.alloc(f32, vc.projector_hidden_size);
    defer allocator.free(a2);
    const rot_proj = try allocator.alloc(f32, vc.projector_hidden_size);
    defer allocator.free(rot_proj);
    const proj_d = try allocator.alloc(f32, cfg.hidden_size);
    defer allocator.free(proj_d);

    const gh_m = gh / m;
    const gw_m = gw / m;
    const m2 = m * m;
    for (0..gh_m) |br| {
        for (0..gw_m) |bc| {
            // PixelUnshuffle channel-outer layout: `[dv, m, m]` -> `d * m2 + mr * m + mc`
            for (0..m) |mr| {
                for (0..m) |mc| {
                    const pr = br * m + mr;
                    const pc = bc * m + mc;
                    const src_patch = hidden[(pr * gw + pc) * dv ..][0..dv];
                    const sub = mr * m + mc;
                    for (0..dv) |d_idx| {
                        shuffled[d_idx * m2 + sub] = src_patch[d_idx];
                    }
                }
            }
            fwhtRotateVec(shuffled, rot_out, vw.adapter_fc1.seed);
            hint8Matvec(&vw.adapter_fc1, rot_out, null, a1);
            for (a1) |*v| v.* = @floatCast(geluExact(@as(f64, v.*)));

            fwhtRotateVec(a1, rot_proj, vw.adapter_fc2.seed);
            hint8Matvec(&vw.adapter_fc2, rot_proj, null, a2);
            for (a2) |*v| v.* = @floatCast(geluExact(@as(f64, v.*)));

            fwhtRotateVec(a2, rot_proj, vw.vision_projection.seed);
            hint8Matvec(&vw.vision_projection, rot_proj, null, proj_d);

            // perception_emb_norm (scaleless RMSNorm with text rms_norm_eps)
            const dst_tok = out_embeds[(br * gw_m + bc) * cfg.hidden_size ..][0..cfg.hidden_size];
            scalelessRmsNorm(proj_d, dst_tok, cfg.rms_norm_eps);
        }
    }

    return out_embeds;
}
