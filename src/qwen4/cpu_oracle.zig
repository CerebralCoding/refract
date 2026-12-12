const std = @import("std");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");

const Qwen4Config = config_mod.Qwen4Config;
const Qwen4Error = config_mod.Qwen4Error;
const Qwen4HostWeights = config_mod.Qwen4HostWeights;
const Qwen4LayerHostWeights = config_mod.Qwen4LayerHostWeights;
const HcHostWeights = config_mod.HcHostWeights;
const GdnHostWeights = config_mod.GdnHostWeights;
const QsaAttnHostWeights = config_mod.QsaAttnHostWeights;
const MoeHostWeights = config_mod.MoeHostWeights;
const EngramHashSpec = config_mod.EngramHashSpec;

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    return @log(1.0 + @exp(x));
}

pub fn rmsNormF64(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const dv: f64 = v;
        sum_sq += dv * dv;
    }
    const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, w, out) |xv, wv, *ov| {
        ov.* = @floatCast(@as(f64, xv) * inv * @as(f64, wv));
    }
}

pub fn groupRmsNormF64(x: []const f32, w: []const f32, out: []f32, groups: usize, group_size: usize, eps: f32) void {
    for (0..groups) |g| {
        const off = g * group_size;
        rmsNormF64(x[off .. off + group_size], w[off .. off + group_size], out[off .. off + group_size], eps);
    }
}

pub fn applyPartialRopeInPlace(buf: []f32, n_heads: usize, head_dim: usize, rotary_dim: usize, pos: usize, rope_theta: f32) void {
    const half = rotary_dim / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const theta: f64 = rope_theta;
    const rdim_f: f64 = @floatFromInt(rotary_dim);
    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half) |i| {
            const exp_arg = -(@as(f64, @floatFromInt(2 * i)) / rdim_f);
            const freq = std.math.pow(f64, theta, exp_arg);
            const angle = pos_f * freq;
            const c = @cos(angle);
            const s = @sin(angle);
            const x0: f64 = buf[base + i];
            const x1: f64 = buf[base + half + i];
            buf[base + i] = @floatCast(x0 * c - x1 * s);
            buf[base + half + i] = @floatCast(x0 * s + x1 * c);
        }
    }
}

const CpuGdnState = struct {
    conv_state: []f32, // [(K-1), conv_dim]
    ssm_state: []f32, // [n_v, dk, dv]

    fn init(allocator: std.mem.Allocator, cfg: *const Qwen4Config) !CpuGdnState {
        const cs = try allocator.alloc(f32, (cfg.linear_conv_kernel_dim - 1) * cfg.gdnConvDim());
        errdefer allocator.free(cs);
        @memset(cs, 0.0);
        const ss = try allocator.alloc(f32, cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim);
        @memset(ss, 0.0);
        return .{ .conv_state = cs, .ssm_state = ss };
    }

    fn deinit(self: *CpuGdnState, allocator: std.mem.Allocator) void {
        allocator.free(self.conv_state);
        allocator.free(self.ssm_state);
    }

    fn reset(self: *CpuGdnState) void {
        @memset(self.conv_state, 0.0);
        @memset(self.ssm_state, 0.0);
    }
};

const CpuQsaState = struct {
    k_cache: []f32, // [max_seq, n_kv, hd]
    v_cache: []f32, // [max_seq, n_kv, hd]
    idx_raw_k: []f32, // [max_seq, idx_hd]
    idx_block_k: []f32, // [max_blocks, idx_hd]

    fn init(allocator: std.mem.Allocator, cfg: *const Qwen4Config, max_seq: usize) !CpuQsaState {
        const kv_elems = max_seq * cfg.kvDim();
        const kc = try allocator.alloc(f32, kv_elems);
        errdefer allocator.free(kc);
        const vc = try allocator.alloc(f32, kv_elems);
        errdefer allocator.free(vc);
        const rk = try allocator.alloc(f32, max_seq * cfg.indexer_head_dim);
        errdefer allocator.free(rk);
        const max_blocks = (max_seq + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio;
        const bk = try allocator.alloc(f32, max_blocks * cfg.indexer_head_dim);
        @memset(kc, 0.0);
        @memset(vc, 0.0);
        @memset(rk, 0.0);
        @memset(bk, 0.0);
        return .{ .k_cache = kc, .v_cache = vc, .idx_raw_k = rk, .idx_block_k = bk };
    }

    fn deinit(self: *CpuQsaState, allocator: std.mem.Allocator) void {
        allocator.free(self.k_cache);
        allocator.free(self.v_cache);
        allocator.free(self.idx_raw_k);
        allocator.free(self.idx_block_k);
    }

    fn reset(self: *CpuQsaState) void {
        @memset(self.k_cache, 0.0);
        @memset(self.v_cache, 0.0);
        @memset(self.idx_raw_k, 0.0);
        @memset(self.idx_block_k, 0.0);
    }
};

const CpuLayerState = union(config_mod.LayerType) {
    linear_attention: CpuGdnState,
    full_attention: CpuQsaState,

    fn deinit(self: *CpuLayerState, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(allocator),
            .full_attention => |*q| q.deinit(allocator),
        }
    }

    fn reset(self: *CpuLayerState) void {
        switch (self.*) {
            .linear_attention => |*g| g.reset(),
            .full_attention => |*q| q.reset(),
        }
    }
};

pub const Qwen4CpuSession = struct {
    allocator: std.mem.Allocator,
    weights: *const Qwen4HostWeights,
    max_seq: usize,
    pos: usize = 0,
    mtp_pos: usize = 0,
    mrope_pos_offset: i64 = 0,
    layer_states: []CpuLayerState,
    mtp_qsa: ?CpuQsaState = null,
    ple_hash: ?EngramHashSpec = null,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    ple_conv_state: []f32, // [ple_conv_state_len * hc_dim]

    // Scratch buffers
    hyper: []f32, // [hc_dim]
    last_pre_mixer_hyper: []f32, // [hc_dim] saved for MTP
    hc_normed: []f32, // [hc_dim]
    hc_down: []f32, // [hc_lowrank + hc_count]
    hc_up: []f32, // [hc_dim]
    mixed: []f32, // [D]
    sub_out: []f32, // [D]
    logits: []f32, // [V]

    pub fn init(allocator: std.mem.Allocator, weights: *const Qwen4HostWeights, max_seq: usize) !Qwen4CpuSession {
        const cfg = &weights.config;
        const states = try allocator.alloc(CpuLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| states[i].deinit(allocator);
            allocator.free(states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try CpuGdnState.init(allocator, cfg) },
                .full_attention => .{ .full_attention = try CpuQsaState.init(allocator, cfg, max_seq) },
            };
            built += 1;
        }

        var mtp_qsa: ?CpuQsaState = null;
        errdefer if (mtp_qsa) |*q| q.deinit(allocator);
        if (weights.mtp != null) {
            mtp_qsa = try CpuQsaState.init(allocator, cfg, max_seq);
        }

        const ple_state_len = if (cfg.has_ple) cfg.pleConvStateLen() * cfg.hcDim() else 0;
        const ple_conv_state = try allocator.alloc(f32, ple_state_len);
        errdefer allocator.free(ple_conv_state);
        @memset(ple_conv_state, 0.0);

        const hyper = try allocator.alloc(f32, cfg.hcDim());
        errdefer allocator.free(hyper);
        const last_pre_mixer_hyper = try allocator.alloc(f32, cfg.hcDim());
        errdefer allocator.free(last_pre_mixer_hyper);
        const hc_normed = try allocator.alloc(f32, cfg.hcDim());
        errdefer allocator.free(hc_normed);
        const hc_down = try allocator.alloc(f32, cfg.hcDownDim());
        errdefer allocator.free(hc_down);
        const hc_up = try allocator.alloc(f32, cfg.hcDim());
        errdefer allocator.free(hc_up);
        const mixed = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(mixed);
        const sub_out = try allocator.alloc(f32, cfg.hidden_size);
        errdefer allocator.free(sub_out);
        const logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(logits);

        var sess = Qwen4CpuSession{
            .allocator = allocator,
            .weights = weights,
            .max_seq = max_seq,
            .layer_states = states,
            .mtp_qsa = mtp_qsa,
            .ple_hash = if (cfg.has_ple) EngramHashSpec.init(cfg, 0) else null,
            .ple_conv_state = ple_conv_state,
            .hyper = hyper,
            .last_pre_mixer_hyper = last_pre_mixer_hyper,
            .hc_normed = hc_normed,
            .hc_down = hc_down,
            .hc_up = hc_up,
            .mixed = mixed,
            .sub_out = sub_out,
            .logits = logits,
        };
        sess.reset();
        return sess;
    }

    pub fn deinit(self: *Qwen4CpuSession) void {
        self.allocator.free(self.logits);
        self.allocator.free(self.sub_out);
        self.allocator.free(self.mixed);
        self.allocator.free(self.hc_up);
        self.allocator.free(self.hc_down);
        self.allocator.free(self.hc_normed);
        self.allocator.free(self.last_pre_mixer_hyper);
        self.allocator.free(self.hyper);
        self.allocator.free(self.ple_conv_state);
        if (self.mtp_qsa) |*q| q.deinit(self.allocator);
        for (self.layer_states) |*st| st.deinit(self.allocator);
        self.allocator.free(self.layer_states);
    }

    pub fn reset(self: *Qwen4CpuSession) void {
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_pos_offset = 0;
        for (self.layer_states) |*st| st.reset();
        if (self.mtp_qsa) |*q| q.reset();
        @memset(self.ple_conv_state, 0.0);
        @memset(&self.ple_prev, self.weights.config.eos_token_id);
    }

    pub fn prefill(self: *Qwen4CpuSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        for (tokens) |tok| {
            _ = try self.decodeStep(tok);
        }
        return self.logits;
    }

    /// Multimodal prefill with 3D interleaved M-RoPE and visual embedding injection.
    pub fn prefillMultimodal(
        self: *Qwen4CpuSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
    ) ![]const f32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (self.pos != 0) return error.InvalidConfig;
        const cfg = &self.weights.config;
        var expanded = try qwen38.gdn_cpu.expandMultimodalTokens(self.allocator, prompt_tokens, cfg.image_token_id, images);
        defer expanded.deinit();
        try qwen38.gdn_cpu.validateMultimodalPrompt(&expanded, images, cfg.hidden_size, cfg.vocab_size);

        var span_idx: usize = 0;
        for (expanded.tokens, 0..) |tok, ti| {
            while (span_idx < expanded.image_spans.len and
                ti >= expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens)
            {
                span_idx += 1;
            }
            var custom_embed: ?[]const f32 = null;
            if (span_idx < expanded.image_spans.len) {
                const sp = expanded.image_spans[span_idx];
                if (ti >= sp.start_token and ti < sp.start_token + sp.num_tokens) {
                    const local_i = ti - sp.start_token;
                    custom_embed = images[sp.image_index].embeddings[local_i * cfg.hidden_size ..][0..cfg.hidden_size];
                }
            }
            const pos_thw = [3]usize{
                expanded.pos_thw[ti * 3 + 0],
                expanded.pos_thw[ti * 3 + 1],
                expanded.pos_thw[ti * 3 + 2],
            };
            _ = try self.decodeStepWithEmbedAndPos(tok, custom_embed, pos_thw);
        }
        self.mrope_pos_offset = expanded.mropePositionDelta();
        return self.logits;
    }

    pub fn decodeStep(self: *Qwen4CpuSession, token_id: u32) ![]const f32 {
        const eff_pos = qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);
        return self.decodeStepWithEmbedAndPos(token_id, null, .{ eff_pos, eff_pos, eff_pos });
    }

    fn decodeStepWithEmbedAndPos(
        self: *Qwen4CpuSession,
        token_id: u32,
        custom_embed: ?[]const f32,
        pos_thw: [3]usize,
    ) ![]const f32 {
        const cfg = &self.weights.config;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;
        if (custom_embed == null and token_id >= cfg.vocab_size) return error.InvalidConfig;

        const d = cfg.hidden_size;
        // 1. Token embedding (or visual embedding) -> tile across hc_count streams
        if (custom_embed) |ce| {
            @memcpy(self.mixed, ce);
        } else {
            self.weights.embed_tokens.dequantizeRow(token_id, self.mixed);
        }
        for (0..cfg.hc_count) |c| {
            @memcpy(self.hyper[c * d ..][0..d], self.mixed);
        }

        // 2. Run 40 decoder layers
        for (0..cfg.num_hidden_layers) |li| {
            if (cfg.has_ple and li == cfg.ple_layer_idx) {
                try self.runPleStep(token_id);
            }
            try self.runDecoderLayer(&self.weights.layers[li], &self.layer_states[li], self.pos, pos_thw);
        }

        // Save pre-mixer 4-stream hidden state for MTP
        @memcpy(self.last_pre_mixer_hyper, self.hyper);

        // 3. Final hyper-connection mixer (no separate final norm)
        var dummy_inject: [config_mod.MAX_HC_COUNT]f32 = @splat(0.0);
        self.runHcForward(&self.weights.hc_mixer, self.hyper, self.mixed, &dummy_inject);

        // 4. LM head
        if (self.weights.lm_head) |*lm| {
            lm.matvecF64(self.mixed, self.logits);
        } else {
            self.weights.embed_tokens.matvecF64(self.mixed, self.logits);
        }

        self.pos += 1;
        return self.logits;
    }

    /// Runs the 1-layer Qwen4 MTP head given `prev_pre_mixer_hyper` (`[hc_dim]`) and `next_token_id`.
    pub fn mtpStep(self: *Qwen4CpuSession, prev_pre_mixer_hyper: []const f32, next_token_id: u32) ![]const f32 {
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const qsa_st = &(self.mtp_qsa orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        if (self.mtp_pos >= self.max_seq) return error.ContextLengthExceeded;

        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // norm_e = rms_norm(embed(next_tok), pre_fc_norm_embedding); fe = fc_embedding(norm_e)
        self.weights.embed_tokens.dequantizeRow(next_token_id, self.mixed);
        rmsNormF64(self.mixed, mtp.pre_fc_norm_embedding, self.sub_out, cfg.rms_norm_eps);
        const fe = try self.allocator.alloc(f32, d);
        defer self.allocator.free(fe);
        mtp.fc_embedding.matvecF64(self.sub_out, fe);

        // norm_h = group_rms_norm(prev_hyper, pre_fc_norm_hidden); per stream c: h[c] = fc_hidden(norm_h[c]) + fe
        groupRmsNormF64(prev_pre_mixer_hyper, mtp.pre_fc_norm_hidden, self.hc_normed, hc, d, cfg.rms_norm_eps);
        for (0..hc) |c| {
            mtp.fc_hidden.matvecF64(self.hc_normed[c * d ..][0..d], self.mixed);
            for (0..d) |j| {
                self.hyper[c * d + j] = self.mixed[j] + fe[j];
            }
        }

        var st_union = CpuLayerState{ .full_attention = qsa_st.* };
        const eff_mtp_pos = qwen38.gdn_cpu.effectiveRopePos(self.mtp_pos, self.mrope_pos_offset);
        try self.runDecoderLayer(&mtp.layer, &st_union, self.mtp_pos, .{ eff_mtp_pos, eff_mtp_pos, eff_mtp_pos });
        qsa_st.* = st_union.full_attention;

        var dummy_inject: [config_mod.MAX_HC_COUNT]f32 = @splat(0.0);
        self.runHcForward(&mtp.hc_mixer, self.hyper, self.mixed, &dummy_inject);

        if (self.weights.lm_head) |*lm| {
            lm.matvecF64(self.mixed, self.logits);
        } else {
            self.weights.embed_tokens.matvecF64(self.mixed, self.logits);
        }

        self.mtp_pos += 1;
        return self.logits;
    }

    fn runHcForward(
        self: *Qwen4CpuSession,
        hc_w: *const HcHostWeights,
        hyper: []const f32,
        mixed_out: []f32,
        inject_out: *[config_mod.MAX_HC_COUNT]f32,
    ) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_f: f64 = @floatFromInt(hc);
        const lr = cfg.hc_lowrank;

        groupRmsNormF64(hyper, hc_w.hc_norm, self.hc_normed, hc, d, cfg.rms_norm_eps);
        const down_len = lr + (if (hc_w.use_combine) hc else 0);
        hc_w.input_mix_weight_down.matvecF64(self.hc_normed, self.hc_down[0..down_len]);

        for (0..lr) |i| {
            self.hc_down[i] = @floatCast(siluF64(@as(f64, self.hc_down[i]) / hc_f));
        }
        hc_w.input_mix_weight_up.matvecF64(self.hc_down[0..lr], self.hc_up);

        for (0..d) |j| {
            var acc: f64 = 0.0;
            for (0..hc) |c| {
                const w = sigmoidF64(@as(f64, self.hc_up[c * d + j]));
                acc += w * @as(f64, self.hc_normed[c * d + j]);
            }
            mixed_out[j] = @floatCast(acc / hc_f);
        }
        if (hc_w.use_combine) {
            for (0..hc) |c| {
                inject_out[c] = @floatCast(2.0 * sigmoidF64(@as(f64, self.hc_down[lr + c]) / hc_f));
            }
        }
    }

    fn runHcInject(self: *Qwen4CpuSession, x: []const f32, inject: *const [config_mod.MAX_HC_COUNT]f32) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        for (0..cfg.hc_count) |c| {
            const g: f64 = inject[c];
            const dst = self.hyper[c * d ..][0..d];
            for (0..d) |j| {
                dst[j] = @floatCast(@as(f64, dst[j]) + g * @as(f64, x[j]));
            }
        }
    }

    fn runPleStep(self: *Qwen4CpuSession, token_id: u32) !void {
        const ple = &(self.weights.ple orelse return);
        const hash_spec = &(self.ple_hash orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        const hist_len = cfg.ngram_size - 1;

        var rows: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        hash_spec.hashStep(token_id, self.ple_prev[0..hist_len], rows[0..n_heads]);
        // Shift token history
        for (0..hist_len - 1) |i| self.ple_prev[i] = self.ple_prev[i + 1];
        self.ple_prev[hist_len - 1] = token_id;

        const emb = try self.allocator.alloc(f32, cfg.ple_embed_dim);
        defer self.allocator.free(emb);
        for (0..n_heads) |h| {
            ple.tables[h].dequantizeRow(@intCast(rows[h]), emb[h * hdim ..][0..hdim]);
        }

        const key_raw = try self.allocator.alloc(f32, hc_dim);
        defer self.allocator.free(key_raw);
        const key_norm = try self.allocator.alloc(f32, hc_dim);
        defer self.allocator.free(key_norm);
        const query_norm = try self.allocator.alloc(f32, hc_dim);
        defer self.allocator.free(query_norm);
        const value = try self.allocator.alloc(f32, d);
        defer self.allocator.free(value);
        const gated = try self.allocator.alloc(f32, hc_dim);
        defer self.allocator.free(gated);
        const conv_in = try self.allocator.alloc(f32, hc_dim);
        defer self.allocator.free(conv_in);

        ple.key_proj.matvecF64(emb, key_raw);
        groupRmsNormF64(key_raw, ple.norm_key, key_norm, hc, d, cfg.rms_norm_eps);
        ple.value_proj.matvecF64(emb, value);
        groupRmsNormF64(self.hyper, ple.norm_query, query_norm, hc, d, cfg.rms_norm_eps);

        const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
        for (0..hc) |c| {
            const off = c * d;
            var dot: f64 = 0.0;
            for (0..d) |j| {
                dot += @as(f64, key_norm[off + j]) * @as(f64, query_norm[off + j]);
            }
            const raw_g = dot * inv_sqrt_d;
            const sign_g: f64 = if (raw_g > 0.0) 1.0 else if (raw_g < 0.0) -1.0 else 0.0;
            const g_scaled = @sqrt(@max(@abs(raw_g), 1e-6)) * sign_g;
            const g_sig = sigmoidF64(g_scaled);
            for (0..d) |j| {
                gated[off + j] = @floatCast(g_sig * @as(f64, value[j]));
            }
        }

        groupRmsNormF64(gated, ple.norm_conv, conv_in, hc, d, cfg.rms_norm_eps);

        // Dilated depthwise conv1d: k = ple_conv_kernel_size (4), dilation = ngram_size (3), state_len = 9.
        // full = [state[0..8], conv_in]; taps are full[0], full[3], full[6], full[9] = conv_in.
        const k = cfg.ple_conv_kernel_size;
        const dil = cfg.ngram_size;
        const state_len = cfg.pleConvStateLen();
        for (0..hc_dim) |ch| {
            var acc: f64 = 0.0;
            for (0..k - 1) |t| {
                const tap_idx = t * dil;
                acc += @as(f64, self.ple_conv_state[tap_idx * hc_dim + ch]) * @as(f64, ple.conv1d_weight[ch * k + t]);
            }
            acc += @as(f64, conv_in[ch]) * @as(f64, ple.conv1d_weight[ch * k + (k - 1)]);
            const conv_act = siluF64(acc);
            self.hyper[ch] = @floatCast(@as(f64, self.hyper[ch]) + @as(f64, gated[ch]) + conv_act);
        }

        // Shift state left by 1 frame and append conv_in at end
        if (state_len > 1) {
            std.mem.copyForwards(f32, self.ple_conv_state[0 .. (state_len - 1) * hc_dim], self.ple_conv_state[hc_dim .. state_len * hc_dim]);
        }
        @memcpy(self.ple_conv_state[(state_len - 1) * hc_dim ..][0..hc_dim], conv_in);
    }

    fn runDecoderLayer(self: *Qwen4CpuSession, lw: *const Qwen4LayerHostWeights, st: *CpuLayerState, pos: usize, pos_thw: [3]usize) !void {
        var inject: [config_mod.MAX_HC_COUNT]f32 = @splat(0.0);
        self.runHcForward(&lw.attn_hc, self.hyper, self.mixed, &inject);
        switch (lw.attn) {
            .linear_attention => |*gw| try self.runGdnStep(gw, &st.linear_attention),
            .full_attention => |*aw| try self.runQsaStep(aw, &st.full_attention, pos, pos_thw),
        }
        self.runHcInject(self.sub_out, &inject);

        self.runHcForward(&lw.mlp_hc, self.hyper, self.mixed, &inject);
        try self.runMoeStep(&lw.moe);
        self.runHcInject(self.sub_out, &inject);
    }

    fn runGdnStep(self: *Qwen4CpuSession, gw: *const GdnHostWeights, st: *CpuGdnState) !void {
        const cfg = &self.weights.config;
        const conv_dim = cfg.gdnConvDim();
        const key_dim = cfg.gdnKeyDim();
        const val_dim = cfg.gdnValueDim();
        const n_k = cfg.linear_num_key_heads;
        const n_v = cfg.linear_num_value_heads;
        const dk = cfg.linear_key_head_dim;
        const dv = cfg.linear_value_head_dim;
        const k_dim = cfg.linear_conv_kernel_dim;
        const v_per_k = n_v / n_k;

        const qkv = try self.allocator.alloc(f32, conv_dim);
        defer self.allocator.free(qkv);
        const z = try self.allocator.alloc(f32, val_dim);
        defer self.allocator.free(z);
        const b_raw = try self.allocator.alloc(f32, n_v);
        defer self.allocator.free(b_raw);
        const a_raw = try self.allocator.alloc(f32, n_v);
        defer self.allocator.free(a_raw);
        const conv_out = try self.allocator.alloc(f32, conv_dim);
        defer self.allocator.free(conv_out);
        const gdn_out = try self.allocator.alloc(f32, val_dim);
        defer self.allocator.free(gdn_out);

        gw.in_proj_qkv.matvecF64(self.mixed, qkv);
        gw.in_proj_z.matvecF64(self.mixed, z);
        gw.in_proj_b.matvecF64(self.mixed, b_raw);
        gw.in_proj_a.matvecF64(self.mixed, a_raw);

        // Depthwise causal conv1d + SiLU
        const s_len = k_dim - 1;
        for (0..conv_dim) |ch| {
            var acc: f64 = 0.0;
            for (0..s_len) |t| {
                acc += @as(f64, st.conv_state[t * conv_dim + ch]) * @as(f64, gw.conv1d_weight[ch * k_dim + t]);
            }
            acc += @as(f64, qkv[ch]) * @as(f64, gw.conv1d_weight[ch * k_dim + s_len]);
            conv_out[ch] = @floatCast(siluF64(acc));
        }
        if (s_len > 1) {
            std.mem.copyForwards(f32, st.conv_state[0 .. (s_len - 1) * conv_dim], st.conv_state[conv_dim .. s_len * conv_dim]);
        }
        @memcpy(st.conv_state[(s_len - 1) * conv_dim ..][0..conv_dim], qkv);

        const q = conv_out[0..key_dim];
        const k = conv_out[key_dim .. 2 * key_dim];
        const v = conv_out[2 * key_dim ..][0..val_dim];

        // L2 norm Q (scaled by 1/sqrt(dk)) and K
        const inv_sqrt_dk = 1.0 / @sqrt(@as(f64, @floatFromInt(dk)));
        for (0..n_k) |hk| {
            var q_sq: f64 = 0.0;
            var k_sq: f64 = 0.0;
            for (0..dk) |i| {
                const qv: f64 = q[hk * dk + i];
                const kv: f64 = k[hk * dk + i];
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            const q_scale = inv_sqrt_dk / @sqrt(q_sq + 1e-6);
            const k_scale = 1.0 / @sqrt(k_sq + 1e-6);
            for (0..dk) |i| {
                q[hk * dk + i] = @floatCast(@as(f64, q[hk * dk + i]) * q_scale);
                k[hk * dk + i] = @floatCast(@as(f64, k[hk * dk + i]) * k_scale);
            }
        }

        // Gated Delta Rule recurrence per value head
        for (0..n_v) |hv| {
            const hk = hv / v_per_k;
            const qh = q[hk * dk ..][0..dk];
            const kh = k[hk * dk ..][0..dk];
            const vh = v[hv * dv ..][0..dv];
            const s_mat = st.ssm_state[hv * dk * dv ..][0 .. dk * dv];

            const beta = sigmoidF64(@as(f64, b_raw[hv]));
            const g_exp = @exp(-@exp(@as(f64, gw.a_log[hv])) * softplusF64(@as(f64, a_raw[hv]) + @as(f64, gw.dt_bias[hv])));

            // Decay S *= g_exp
            for (s_mat) |*sv| sv.* = @floatCast(@as(f64, sv.*) * g_exp);

            // kv_mem[j] = sum_i S[i, j] * k[i], delta[j] = beta * (v[j] - kv_mem[j]), S[i,j] += k[i] * delta[j]
            // out[j] = sum_i S[i, j] * q[i]
            for (0..dv) |j| {
                var kv_mem: f64 = 0.0;
                for (0..dk) |i| {
                    kv_mem += @as(f64, s_mat[i * dv + j]) * @as(f64, kh[i]);
                }
                const delta = beta * (@as(f64, vh[j]) - kv_mem);
                var y: f64 = 0.0;
                for (0..dk) |i| {
                    const updated = @as(f64, s_mat[i * dv + j]) + @as(f64, kh[i]) * delta;
                    s_mat[i * dv + j] = @floatCast(updated);
                    y += updated * @as(f64, qh[i]);
                }
                gdn_out[hv * dv + j] = @floatCast(y);
            }

            // RMSNormGated with sigmoid (Qwen4) or silu
            const oh = gdn_out[hv * dv ..][0..dv];
            const zh = z[hv * dv ..][0..dv];
            var sq: f64 = 0.0;
            for (oh) |ov| sq += @as(f64, ov) * @as(f64, ov);
            const inv_r = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dv)) + @as(f64, cfg.rms_norm_eps));
            for (0..dv) |j| {
                const normed = @as(f64, oh[j]) * inv_r * @as(f64, gw.norm_weight[j]);
                const gate_val = switch (cfg.output_gate_type) {
                    .sigmoid => sigmoidF64(@as(f64, zh[j])),
                    .silu => siluF64(@as(f64, zh[j])),
                };
                oh[j] = @floatCast(normed * gate_val);
            }
        }

        gw.out_proj.matvecF64(gdn_out, self.sub_out);
    }

    fn runQsaStep(self: *Qwen4CpuSession, aw: *const QsaAttnHostWeights, st: *CpuQsaState, pos: usize, pos_thw: [3]usize) !void {
        const cfg = &self.weights.config;
        const n_h = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const gqa = n_h / n_kv;
        const kv_len = pos + 1;
        const mrope_sec = [3]u32{
            @intCast(cfg.mrope_section[0]),
            @intCast(cfg.mrope_section[1]),
            @intCast(cfg.mrope_section[2]),
        };

        const q_gate = try self.allocator.alloc(f32, cfg.qProjOutDim());
        defer self.allocator.free(q_gate);
        const q = try self.allocator.alloc(f32, cfg.qDim());
        defer self.allocator.free(q);
        const gate = try self.allocator.alloc(f32, cfg.qDim());
        defer self.allocator.free(gate);
        const k_cur = try self.allocator.alloc(f32, cfg.kvDim());
        defer self.allocator.free(k_cur);
        const v_cur = try self.allocator.alloc(f32, cfg.kvDim());
        defer self.allocator.free(v_cur);
        const attn_out = try self.allocator.alloc(f32, cfg.qDim());
        defer self.allocator.free(attn_out);

        aw.q_proj.matvecF64(self.mixed, q_gate);
        for (0..n_h) |h| {
            @memcpy(q[h * hd ..][0..hd], q_gate[h * 2 * hd ..][0..hd]);
            @memcpy(gate[h * hd ..][0..hd], q_gate[h * 2 * hd + hd ..][0..hd]);
            rmsNormF64(q[h * hd ..][0..hd], aw.q_norm, q[h * hd ..][0..hd], cfg.rms_norm_eps);
        }
        aw.k_proj.matvecF64(self.mixed, k_cur);
        for (0..n_kv) |h| {
            rmsNormF64(k_cur[h * hd ..][0..hd], aw.k_norm, k_cur[h * hd ..][0..hd], cfg.rms_norm_eps);
        }
        aw.v_proj.matvecF64(self.mixed, v_cur);

        qwen38.gdn_cpu.applyPartialMropeInPlace(q, n_h, hd, rdim, pos_thw, cfg.rope_theta, mrope_sec, cfg.mrope_interleaved);
        qwen38.gdn_cpu.applyPartialMropeInPlace(k_cur, n_kv, hd, rdim, pos_thw, cfg.rope_theta, mrope_sec, cfg.mrope_interleaved);

        @memcpy(st.k_cache[pos * cfg.kvDim() ..][0..cfg.kvDim()], k_cur);
        @memcpy(st.v_cache[pos * cfg.kvDim() ..][0..cfg.kvDim()], v_cur);

        // Update QSA Indexer raw_k and complete block key
        const idx_nh = cfg.indexer_n_heads;
        const idx_hd = cfg.indexer_head_dim;
        const r = cfg.indexer_compress_ratio;
        const iqk = try self.allocator.alloc(f32, cfg.indexerProjOutDim());
        defer self.allocator.free(iqk);
        aw.indexer_qk_proj.matvecF64(self.mixed, iqk);

        const iq = iqk[0 .. idx_nh * idx_hd];
        const raw_k = iqk[idx_nh * idx_hd ..][0..idx_hd];
        @memcpy(st.idx_raw_k[pos * idx_hd ..][0..idx_hd], raw_k);

        if (kv_len % r == 0) {
            const blk = (kv_len / r) - 1;
            const pooled = try self.allocator.alloc(f32, idx_hd);
            defer self.allocator.free(pooled);
            const r_f: f64 = @floatFromInt(r);
            for (0..idx_hd) |j| {
                var sum: f64 = 0.0;
                for (0..r) |t| {
                    sum += @as(f64, st.idx_raw_k[(blk * r + t) * idx_hd + j]);
                }
                pooled[j] = @floatCast(sum / r_f);
            }
            const dst = st.idx_block_k[blk * idx_hd ..][0..idx_hd];
            rmsNormF64(pooled, aw.indexer_k_norm, dst, cfg.rms_norm_eps);
            applyPartialRopeInPlace(dst, 1, idx_hd, rdim, blk * r, cfg.rope_theta);
        }

        // Determine attended token indices (exact causal if kv_len <= budget, else QSA top-k blocks + partial block)
        var sel_tokens: std.ArrayList(usize) = .empty;
        defer sel_tokens.deinit(self.allocator);

        if (kv_len <= cfg.indexer_budget) {
            try sel_tokens.ensureTotalCapacity(self.allocator, kv_len);
            for (0..kv_len) |t| sel_tokens.appendAssumeCapacity(t);
        } else {
            for (0..idx_nh) |h| {
                rmsNormF64(iq[h * idx_hd ..][0..idx_hd], aw.indexer_q_norm, iq[h * idx_hd ..][0..idx_hd], cfg.rms_norm_eps);
            }
            qwen38.gdn_cpu.applyPartialMropeInPlace(iq, idx_nh, idx_hd, rdim, pos_thw, cfg.rope_theta, mrope_sec, cfg.mrope_interleaved);

            const n_complete = kv_len / r;
            const ScoredBlk = struct { blk: usize, score: f64 };
            const scored = try self.allocator.alloc(ScoredBlk, n_complete);
            defer self.allocator.free(scored);
            const inv_sqrt_ihd = 1.0 / @sqrt(@as(f64, @floatFromInt(idx_hd)));

            for (0..n_complete) |b| {
                const bk = st.idx_block_k[b * idx_hd ..][0..idx_hd];
                var s_tot: f64 = 0.0;
                for (0..idx_nh) |h| {
                    var dot: f64 = 0.0;
                    for (0..idx_hd) |j| {
                        dot += @as(f64, iq[h * idx_hd + j]) * @as(f64, bk[j]);
                    }
                    if (dot > 0.0) s_tot += dot;
                }
                scored[b] = .{ .blk = b, .score = s_tot * inv_sqrt_ihd };
            }
            std.mem.sort(ScoredBlk, scored, {}, struct {
                fn gt(_: void, a: ScoredBlk, b: ScoredBlk) bool {
                    if (a.score != b.score) return a.score > b.score;
                    return a.blk < b.blk;
                }
            }.gt);

            const keep = @min(cfg.indexerBlockTopK(), n_complete);
            for (0..keep) |i| {
                const b = scored[i].blk;
                for (0..r) |t| {
                    const tok = b * r + t;
                    if (tok < kv_len) try sel_tokens.append(self.allocator, tok);
                }
            }
            // Always include the query's own partial block `n_complete`
            var t = n_complete * r;
            while (t < kv_len) : (t += 1) {
                try sel_tokens.append(self.allocator, t);
            }
        }

        // Scaled dot-product attention over `sel_tokens`
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        const scores = try self.allocator.alloc(f64, sel_tokens.items.len);
        defer self.allocator.free(scores);

        for (0..n_h) |h| {
            const kvh = h / gqa;
            const qh = q[h * hd ..][0..hd];
            var max_s: f64 = -std.math.inf(f64);
            for (sel_tokens.items, 0..) |tok, ti| {
                const kh = st.k_cache[tok * cfg.kvDim() + kvh * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |j| dot += @as(f64, qh[j]) * @as(f64, kh[j]);
                const s = dot * scale;
                scores[ti] = s;
                if (s > max_s) max_s = s;
            }
            var denom: f64 = 0.0;
            for (scores) |*s| {
                s.* = @exp(s.* - max_s);
                denom += s.*;
            }
            const inv_denom = if (denom > 0.0) 1.0 / denom else 0.0;
            const oh = attn_out[h * hd ..][0..hd];
            const gh = gate[h * hd ..][0..hd];
            for (0..hd) |j| {
                var acc: f64 = 0.0;
                for (sel_tokens.items, 0..) |tok, ti| {
                    const vh = st.v_cache[tok * cfg.kvDim() + kvh * hd ..][0..hd];
                    acc += (scores[ti] * inv_denom) * @as(f64, vh[j]);
                }
                oh[j] = @floatCast(acc * sigmoidF64(@as(f64, gh[j])));
            }
        }

        aw.o_proj.matvecF64(attn_out, self.sub_out);
    }

    fn runMoeStep(self: *Qwen4CpuSession, mw: *const MoeHostWeights) !void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const n_exp = cfg.num_experts;
        const top_k = cfg.num_experts_per_tok;
        const moe_ff = cfg.moe_intermediate_size;
        const sh_ff = cfg.shared_expert_intermediate_size;

        const RouterItem = struct { idx: usize, val: f64 };
        const router = try self.allocator.alloc(RouterItem, n_exp);
        defer self.allocator.free(router);
        for (0..n_exp) |e| {
            var dot: f64 = 0.0;
            const rw = mw.router_gate[e * d ..][0..d];
            for (0..d) |j| dot += @as(f64, rw[j]) * @as(f64, self.mixed[j]);
            router[e] = .{ .idx = e, .val = dot };
        }
        std.mem.sort(RouterItem, router, {}, struct {
            fn gt(_: void, a: RouterItem, b: RouterItem) bool {
                if (a.val != b.val) return a.val > b.val;
                return a.idx < b.idx;
            }
        }.gt);

        // Softmax over top-K logits
        var max_v: f64 = router[0].val;
        for (1..top_k) |i| {
            if (router[i].val > max_v) max_v = router[i].val;
        }
        var sum_e: f64 = 0.0;
        var top_w: [32]f64 = @splat(0.0);
        for (0..top_k) |i| {
            top_w[i] = @exp(router[i].val - max_v);
            sum_e += top_w[i];
        }
        for (0..top_k) |i| top_w[i] /= sum_e;

        const acc_f64 = try self.allocator.alloc(f64, d);
        defer self.allocator.free(acc_f64);
        @memset(acc_f64, 0.0);

        const g_buf = try self.allocator.alloc(f32, moe_ff);
        defer self.allocator.free(g_buf);
        const u_buf = try self.allocator.alloc(f32, moe_ff);
        defer self.allocator.free(u_buf);
        const d_buf = try self.allocator.alloc(f32, d);
        defer self.allocator.free(d_buf);

        for (0..top_k) |i| {
            const e = router[i].idx;
            mw.experts_gate.matvecExpertF64(e, self.mixed, g_buf);
            mw.experts_up.matvecExpertF64(e, self.mixed, u_buf);
            for (0..moe_ff) |j| {
                g_buf[j] = @floatCast(siluF64(@as(f64, g_buf[j])) * @as(f64, u_buf[j]));
            }
            mw.experts_down.matvecExpertF64(e, g_buf, d_buf);
            const wt = top_w[i];
            for (0..d) |j| acc_f64[j] += wt * @as(f64, d_buf[j]);
        }

        // Gated shared expert
        const sg_buf = try self.allocator.alloc(f32, sh_ff);
        defer self.allocator.free(sg_buf);
        const su_buf = try self.allocator.alloc(f32, sh_ff);
        defer self.allocator.free(su_buf);
        mw.shared_gate.matvecF64(self.mixed, sg_buf);
        mw.shared_up.matvecF64(self.mixed, su_buf);
        for (0..sh_ff) |j| {
            sg_buf[j] = @floatCast(siluF64(@as(f64, sg_buf[j])) * @as(f64, su_buf[j]));
        }
        mw.shared_down.matvecF64(sg_buf, d_buf);

        var sh_gate_dot: f64 = 0.0;
        for (0..d) |j| sh_gate_dot += @as(f64, mw.shared_expert_gate[j]) * @as(f64, self.mixed[j]);
        const sh_sig = sigmoidF64(sh_gate_dot);
        for (0..d) |j| {
            self.sub_out[j] = @floatCast(acc_f64[j] + sh_sig * @as(f64, d_buf[j]));
        }
    }
};
