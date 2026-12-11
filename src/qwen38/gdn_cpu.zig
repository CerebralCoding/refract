const std = @import("std");
const config_mod = @import("config.zig");

const Qwen38Config = config_mod.Qwen38Config;
const Qwen38HostWeights = config_mod.Qwen38HostWeights;
const GdnLayerWeights = config_mod.GdnLayerWeights;
const FullAttnLayerWeights = config_mod.FullAttnLayerWeights;
const Qwen38Error = config_mod.Qwen38Error;

pub const MultimodalError = error{
    ImageCountMismatch,
    InvalidImageGrid,
    EmbeddingSizeMismatch,
} || std.mem.Allocator.Error;

pub const MultimodalImageSpan = struct {
    /// Encoded visual embeddings `[num_tokens * hidden_size]` (FP32)
    embeddings: []const f32,
    grid_t: usize = 1,
    grid_h_merged: usize,
    grid_w_merged: usize,

    pub fn numTokens(self: MultimodalImageSpan) usize {
        return self.grid_t * self.grid_h_merged * self.grid_w_merged;
    }
};

pub const ImageTokenSpan = struct {
    start_token: usize,
    num_tokens: usize,
    image_index: usize,
};

pub const ExpandedMultimodalPrompt = struct {
    allocator: std.mem.Allocator,
    tokens: []u32,
    /// Interleaved 3D M-RoPE positions `[tokens.len * 3]` (T, H, W)
    pos_thw: []u32,
    image_spans: []ImageTokenSpan,
    /// Next scalar 1D position for text/decode tokens after this sequence
    next_mrope_pos: usize,

    pub fn deinit(self: *ExpandedMultimodalPrompt) void {
        self.allocator.free(self.image_spans);
        self.allocator.free(self.pos_thw);
        self.allocator.free(self.tokens);
        self.image_spans = &.{};
        self.pos_thw = &.{};
        self.tokens = &.{};
    }

    pub fn mropePositionDelta(self: *const ExpandedMultimodalPrompt) i64 {
        return @as(i64, @intCast(self.next_mrope_pos)) - @as(i64, @intCast(self.tokens.len));
    }
};

/// Expands each single `image_token_id` placeholder in `prompt_tokens` 1:1 with `images`
/// into `grid_t * grid_h_merged * grid_w_merged` tokens and computes exact Qwen3.5/Qwen3.8
/// 3D M-RoPE `(T, H, W)` positions matching HF `get_rope_index`.
pub fn expandMultimodalTokens(
    allocator: std.mem.Allocator,
    prompt_tokens: []const u32,
    image_token_id: u32,
    images: []const MultimodalImageSpan,
) MultimodalError!ExpandedMultimodalPrompt {
    var placeholder_count: usize = 0;
    for (prompt_tokens) |tok| {
        if (tok == image_token_id) placeholder_count += 1;
    }
    if (placeholder_count != images.len) return error.ImageCountMismatch;

    var total_tokens: usize = prompt_tokens.len - images.len;
    for (images) |img| {
        if (img.grid_t == 0 or img.grid_h_merged == 0 or img.grid_w_merged == 0) {
            return error.InvalidImageGrid;
        }
        const hw = std.math.mul(usize, img.grid_h_merged, img.grid_w_merged) catch return error.InvalidImageGrid;
        const n_toks = std.math.mul(usize, img.grid_t, hw) catch return error.InvalidImageGrid;
        total_tokens = std.math.add(usize, total_tokens, n_toks) catch return error.InvalidImageGrid;
    }

    const pos_elems = std.math.mul(usize, total_tokens, 3) catch return error.InvalidImageGrid;
    const tokens = try allocator.alloc(u32, total_tokens);
    errdefer allocator.free(tokens);
    const pos_thw = try allocator.alloc(u32, pos_elems);
    errdefer allocator.free(pos_thw);
    const image_spans = try allocator.alloc(ImageTokenSpan, images.len);
    errdefer allocator.free(image_spans);

    var out_idx: usize = 0;
    var img_idx: usize = 0;
    var cur_pos: u32 = 0;

    for (prompt_tokens) |tok| {
        if (tok == image_token_id) {
            const img = images[img_idx];
            const num_toks = img.numTokens();
            image_spans[img_idx] = .{
                .start_token = out_idx,
                .num_tokens = num_toks,
                .image_index = img_idx,
            };
            for (0..img.grid_t) |t| {
                const pt = std.math.add(u32, cur_pos, std.math.cast(u32, t) orelse return error.InvalidImageGrid) catch return error.InvalidImageGrid;
                for (0..img.grid_h_merged) |r| {
                    const ph = std.math.add(u32, cur_pos, std.math.cast(u32, r) orelse return error.InvalidImageGrid) catch return error.InvalidImageGrid;
                    for (0..img.grid_w_merged) |c| {
                        const pw = std.math.add(u32, cur_pos, std.math.cast(u32, c) orelse return error.InvalidImageGrid) catch return error.InvalidImageGrid;
                        tokens[out_idx] = image_token_id;
                        pos_thw[out_idx * 3 + 0] = pt;
                        pos_thw[out_idx * 3 + 1] = ph;
                        pos_thw[out_idx * 3 + 2] = pw;
                        out_idx += 1;
                    }
                }
            }
            const max_dim = @max(img.grid_t, @max(img.grid_h_merged, img.grid_w_merged));
            cur_pos = std.math.add(u32, cur_pos, std.math.cast(u32, max_dim) orelse return error.InvalidImageGrid) catch return error.InvalidImageGrid;
            img_idx += 1;
        } else {
            tokens[out_idx] = tok;
            pos_thw[out_idx * 3 + 0] = cur_pos;
            pos_thw[out_idx * 3 + 1] = cur_pos;
            pos_thw[out_idx * 3 + 2] = cur_pos;
            out_idx += 1;
            cur_pos = std.math.add(u32, cur_pos, 1) catch return error.InvalidImageGrid;
        }
    }

    return .{
        .allocator = allocator,
        .tokens = tokens,
        .pos_thw = pos_thw,
        .image_spans = image_spans,
        .next_mrope_pos = cur_pos,
    };
}

pub fn validateMultimodalPrompt(
    expanded: *const ExpandedMultimodalPrompt,
    images: []const MultimodalImageSpan,
    hidden_size: usize,
    vocab_size: usize,
) Qwen38Error!void {
    if (expanded.tokens.len == 0) return error.EmptyPrompt;
    if (expanded.pos_thw.len != expanded.tokens.len * 3) return error.TensorShapeMismatch;

    var prev_end: usize = 0;
    for (expanded.image_spans) |span| {
        if (span.image_index >= images.len) return error.InvalidConfig;
        if (span.start_token < prev_end) return error.InvalidConfig;
        const span_end = std.math.add(usize, span.start_token, span.num_tokens) catch return error.InvalidConfig;
        if (span_end > expanded.tokens.len) return error.InvalidConfig;

        const img = images[span.image_index];
        if (img.grid_t == 0 or img.grid_h_merged == 0 or img.grid_w_merged == 0) return error.InvalidConfig;
        if (img.numTokens() != span.num_tokens) return error.TensorShapeMismatch;
        const expected_elems = std.math.mul(usize, span.num_tokens, hidden_size) catch return error.TensorShapeMismatch;
        if (img.embeddings.len != expected_elems) return error.TensorShapeMismatch;
        prev_end = span_end;
    }

    // Validate all non-image text token IDs are in vocab bounds (and image tokens too if used by embed lookup).
    var span_idx: usize = 0;
    for (expanded.tokens, 0..) |tok, ti| {
        while (span_idx < expanded.image_spans.len and ti >= expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens) {
            span_idx += 1;
        }
        const in_span = span_idx < expanded.image_spans.len and
            ti >= expanded.image_spans[span_idx].start_token and
            ti < expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens;
        if (!in_span and tok >= vocab_size) return error.InvalidTokenId;
    }
}

pub fn effectiveRopePos(pos: usize, mrope_pos_offset: i64) usize {
    const signed = @as(i64, @intCast(pos)) + mrope_pos_offset;
    std.debug.assert(signed >= 0);
    return @intCast(signed);
}

const GdnLayerState = struct {
    conv_state: []f32, // [conv_dim, conv_k] (slots [0..conv_k-2] hold history)
    ssm_state: []f32, // [H_v, d_k, d_v]

    fn init(allocator: std.mem.Allocator, cfg: *const Qwen38Config) std.mem.Allocator.Error!GdnLayerState {
        const conv_state = try allocator.alloc(f32, cfg.convDim() * cfg.linear_conv_kernel_dim);
        errdefer allocator.free(conv_state);
        @memset(conv_state, 0.0);

        const ssm_state = try allocator.alloc(f32, cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim);
        @memset(ssm_state, 0.0);

        return .{
            .conv_state = conv_state,
            .ssm_state = ssm_state,
        };
    }

    fn deinit(self: *GdnLayerState, allocator: std.mem.Allocator) void {
        allocator.free(self.conv_state);
        allocator.free(self.ssm_state);
    }

    fn reset(self: *GdnLayerState) void {
        @memset(self.conv_state, 0.0);
        @memset(self.ssm_state, 0.0);
    }
};

const FullKvState = struct {
    k_cache: []f32, // [max_seq, H_kv, head_dim]
    v_cache: []f32, // [max_seq, H_kv, head_dim]
    max_seq: usize,

    fn init(allocator: std.mem.Allocator, cfg: *const Qwen38Config, max_seq: usize) std.mem.Allocator.Error!FullKvState {
        const elems = max_seq * cfg.kvDim();
        const k_cache = try allocator.alloc(f32, elems);
        errdefer allocator.free(k_cache);
        @memset(k_cache, 0.0);
        const v_cache = try allocator.alloc(f32, elems);
        @memset(v_cache, 0.0);
        return .{ .k_cache = k_cache, .v_cache = v_cache, .max_seq = max_seq };
    }

    fn deinit(self: *FullKvState, allocator: std.mem.Allocator) void {
        allocator.free(self.k_cache);
        allocator.free(self.v_cache);
    }

    fn reset(self: *FullKvState) void {
        @memset(self.k_cache, 0.0);
        @memset(self.v_cache, 0.0);
    }
};

const LayerState = union(config_mod.LayerType) {
    linear_attention: GdnLayerState,
    full_attention: FullKvState,

    fn deinit(self: *LayerState, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .linear_attention => |*s| s.deinit(allocator),
            .full_attention => |*s| s.deinit(allocator),
        }
    }

    fn reset(self: *LayerState) void {
        switch (self.*) {
            .linear_attention => |*s| s.reset(),
            .full_attention => |*s| s.reset(),
        }
    }
};

/// Exact FP64-accumulated CPU reference oracle for `Qwen3_5ForConditionalGeneration` / `Qwen3.8-27B`.
pub const Qwen38CpuSession = struct {
    allocator: std.mem.Allocator,
    weights: *const Qwen38HostWeights,
    max_seq: usize,
    pos: usize = 0,
    mrope_pos_offset: i64 = 0,
    layer_states: []LayerState,

    // Reusable single-token scratch buffers
    hidden: []f32,
    normed: []f32,
    sub_out: []f32,
    qkv_buf: []f32,
    qkv_conv_buf: []f32,
    z_buf: []f32,
    a_buf: []f32,
    b_buf: []f32,
    gdn_out: []f32,
    q_gate_buf: []f32,
    q_buf: []f32,
    gate_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out: []f32,
    ffn_gate: []f32,
    ffn_up: []f32,
    logits: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        weights: *const Qwen38HostWeights,
        max_seq: usize,
    ) Qwen38Error!Qwen38CpuSession {
        const cfg = &weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        const layer_states = try allocator.alloc(LayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layer_states[0..built]) |*s| s.deinit(allocator);
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try GdnLayerState.init(allocator, cfg) },
                .full_attention => .{ .full_attention = try FullKvState.init(allocator, cfg, max_seq) },
            };
            built += 1;
        }

        const hidden = try allocator.alloc(f32, d);
        errdefer allocator.free(hidden);
        const normed = try allocator.alloc(f32, d);
        errdefer allocator.free(normed);
        const sub_out = try allocator.alloc(f32, d);
        errdefer allocator.free(sub_out);
        const qkv_buf = try allocator.alloc(f32, conv_dim);
        errdefer allocator.free(qkv_buf);
        const qkv_conv_buf = try allocator.alloc(f32, conv_dim);
        errdefer allocator.free(qkv_conv_buf);
        const z_buf = try allocator.alloc(f32, val_dim);
        errdefer allocator.free(z_buf);
        const a_buf = try allocator.alloc(f32, hv);
        errdefer allocator.free(a_buf);
        const b_buf = try allocator.alloc(f32, hv);
        errdefer allocator.free(b_buf);
        const gdn_out = try allocator.alloc(f32, val_dim);
        errdefer allocator.free(gdn_out);
        const q_gate_buf = try allocator.alloc(f32, q_proj_out);
        errdefer allocator.free(q_gate_buf);
        const q_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(q_buf);
        const gate_buf = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(gate_buf);
        const k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, q_dim);
        errdefer allocator.free(attn_out);
        const ffn_gate = try allocator.alloc(f32, ff);
        errdefer allocator.free(ffn_gate);
        const ffn_up = try allocator.alloc(f32, ff);
        errdefer allocator.free(ffn_up);
        const logits = try allocator.alloc(f32, cfg.vocab_size);

        return .{
            .allocator = allocator,
            .weights = weights,
            .max_seq = max_seq,
            .layer_states = layer_states,
            .hidden = hidden,
            .normed = normed,
            .sub_out = sub_out,
            .qkv_buf = qkv_buf,
            .qkv_conv_buf = qkv_conv_buf,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .logits = logits,
        };
    }

    pub fn deinit(self: *Qwen38CpuSession) void {
        self.allocator.free(self.logits);
        self.allocator.free(self.ffn_up);
        self.allocator.free(self.ffn_gate);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.gate_buf);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.q_gate_buf);
        self.allocator.free(self.gdn_out);
        self.allocator.free(self.b_buf);
        self.allocator.free(self.a_buf);
        self.allocator.free(self.z_buf);
        self.allocator.free(self.qkv_conv_buf);
        self.allocator.free(self.qkv_buf);
        self.allocator.free(self.sub_out);
        self.allocator.free(self.normed);
        self.allocator.free(self.hidden);
        for (self.layer_states) |*s| s.deinit(self.allocator);
        self.allocator.free(self.layer_states);
    }

    pub fn reset(self: *Qwen38CpuSession) void {
        self.pos = 0;
        self.mrope_pos_offset = 0;
        for (self.layer_states) |*s| s.reset();
    }

    /// Prefills `tokens`, returning a borrowed slice of the final token's logits `[vocab_size]`.
    pub fn prefill(self: *Qwen38CpuSession, tokens: []const u32) Qwen38Error![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.max_seq) return error.ContextLengthExceeded;
        for (tokens[0 .. tokens.len - 1]) |tok| {
            try self.stepHiddenOnly(tok);
        }
        return self.decodeStep(tokens[tokens.len - 1]);
    }

    /// Prefills an expanded multimodal prompt with visual embeddings and exact 3D M-RoPE positions,
    /// updating `mrope_pos_offset` for subsequent 1D decode steps, and returns final token logits.
    pub fn prefillMultimodal(
        self: *Qwen38CpuSession,
        expanded: *const ExpandedMultimodalPrompt,
        images: []const MultimodalImageSpan,
    ) Qwen38Error![]const f32 {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        try validateMultimodalPrompt(expanded, images, d, cfg.vocab_size);
        if (self.pos + expanded.tokens.len > self.max_seq) return error.ContextLengthExceeded;

        const base_rope_pos = effectiveRopePos(self.pos, self.mrope_pos_offset);
        var span_idx: usize = 0;
        for (expanded.tokens, 0..) |tok, ti| {
            while (span_idx < expanded.image_spans.len and
                ti >= expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens)
            {
                span_idx += 1;
            }
            const emb: []const f32 = if (span_idx < expanded.image_spans.len and
                ti >= expanded.image_spans[span_idx].start_token and
                ti < expanded.image_spans[span_idx].start_token + expanded.image_spans[span_idx].num_tokens)
            blk: {
                const span = expanded.image_spans[span_idx];
                const img_row = ti - span.start_token;
                break :blk images[span.image_index].embeddings[img_row * d ..][0..d];
            } else blk: {
                const emb_off = @as(usize, tok) * d;
                break :blk self.weights.embed_tokens[emb_off .. emb_off + d];
            };

            const pos_thw = [3]usize{
                base_rope_pos + @as(usize, expanded.pos_thw[ti * 3 + 0]),
                base_rope_pos + @as(usize, expanded.pos_thw[ti * 3 + 1]),
                base_rope_pos + @as(usize, expanded.pos_thw[ti * 3 + 2]),
            };
            try self.stepEmbeddingWithPos(emb, pos_thw);
        }

        self.mrope_pos_offset += expanded.mropePositionDelta();
        rmsNormF64(self.hidden, self.weights.final_norm, self.normed, cfg.rms_norm_eps);
        matvecF64(self.normed, self.weights.lmHeadWeights(), self.logits, cfg.vocab_size, cfg.hidden_size);
        return self.logits;
    }

    /// Advances one token and computes full output logits `[vocab_size]`.
    pub fn decodeStep(self: *Qwen38CpuSession, token_id: u32) Qwen38Error![]const f32 {
        try self.stepHiddenOnly(token_id);
        const cfg = &self.weights.config;
        rmsNormF64(self.hidden, self.weights.final_norm, self.normed, cfg.rms_norm_eps);
        matvecF64(self.normed, self.weights.lmHeadWeights(), self.logits, cfg.vocab_size, cfg.hidden_size);
        return self.logits;
    }

    fn stepHiddenOnly(self: *Qwen38CpuSession, token_id: u32) Qwen38Error!void {
        const cfg = &self.weights.config;
        if (token_id >= cfg.vocab_size) return error.InvalidTokenId;
        const d = cfg.hidden_size;
        const emb_off = @as(usize, token_id) * d;
        return self.stepEmbeddingWithPos(self.weights.embed_tokens[emb_off .. emb_off + d], null);
    }

    fn stepEmbeddingWithPos(self: *Qwen38CpuSession, emb: []const f32, pos_thw: ?[3]usize) Qwen38Error!void {
        const cfg = &self.weights.config;
        if (self.pos >= self.max_seq) return error.ContextLengthExceeded;

        @memcpy(self.hidden, emb);

        for (0..cfg.num_hidden_layers) |li| {
            switch (self.weights.layers[li]) {
                .linear_attention => |*lw| {
                    self.runGdnLayer(lw, &self.layer_states[li].linear_attention);
                },
                .full_attention => |*lw| {
                    self.runFullAttnLayer(lw, &self.layer_states[li].full_attention, pos_thw);
                },
            }
        }
        self.pos += 1;
    }

    fn runGdnLayer(self: *Qwen38CpuSession, w: *const GdnLayerWeights, st: *GdnLayerState) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const key_dim = cfg.keyDim();
        const val_dim = cfg.valueDim();
        const hk_count = cfg.linear_num_key_heads;
        const hv_count = cfg.linear_num_value_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const gva_ratio = hv_count / hk_count;

        // 1. Input RMSNorm (folded 1+w)
        rmsNormF64(self.hidden, w.input_layernorm, self.normed, cfg.rms_norm_eps);

        // 2. Linear projections
        matvecF64(self.normed, w.in_proj_qkv, self.qkv_buf, conv_dim, d);
        matvecF64(self.normed, w.in_proj_z, self.z_buf, val_dim, d);
        matvecF64(self.normed, w.in_proj_a, self.a_buf, hv_count, d);
        matvecF64(self.normed, w.in_proj_b, self.b_buf, hv_count, d);

        // 3. Causal depthwise conv1d + SiLU updating [conv_dim, conv_k] shift state
        const hist_len = ck - 1;
        for (0..conv_dim) |c| {
            const base = c * ck;
            var acc: f64 = 0.0;
            for (0..hist_len) |j| {
                acc += @as(f64, w.conv1d[base + j]) * @as(f64, st.conv_state[base + j]);
            }
            const x_cur = self.qkv_buf[c];
            acc += @as(f64, w.conv1d[base + hist_len]) * @as(f64, x_cur);
            self.qkv_conv_buf[c] = @floatCast(siluF64(acc));

            if (hist_len > 0) {
                for (0..hist_len - 1) |j| {
                    st.conv_state[base + j] = st.conv_state[base + j + 1];
                }
                st.conv_state[base + hist_len - 1] = x_cur;
            }
        }

        // 4. Split Q[H_k, d_k], K[H_k, d_k], V[H_v, d_v]; L2-norm Q & K in FP32/FP64;
        //    GVA repeat_interleave Q & K -> H_v; recurrent S update; Gated RMSNorm.
        const q_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));
        const eps_f64: f64 = 1e-6;
        const norm_eps_f64: f64 = @as(f64, cfg.rms_norm_eps);

        var q_normed_head: [256]f64 = undefined;
        var k_normed_head: [256]f64 = undefined;
        var o_head: [256]f64 = undefined;

        for (0..hv_count) |hv| {
            const hk = hv / gva_ratio;
            const q_raw = self.qkv_conv_buf[hk * d_k ..][0..d_k];
            const k_raw = self.qkv_conv_buf[key_dim + hk * d_k ..][0..d_k];
            const v_raw = self.qkv_conv_buf[2 * key_dim + hv * d_v ..][0..d_v];
            const z_raw = self.z_buf[hv * d_v ..][0..d_v];
            const S_h = st.ssm_state[hv * d_k * d_v ..][0 .. d_k * d_v];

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

            // Strictly FP32/FP64 gates
            const beta: f64 = 1.0 / (1.0 + @exp(-@as(f64, self.b_buf[hv])));
            const x_a: f64 = @as(f64, self.a_buf[hv]) + @as(f64, w.dt_bias[hv]);
            const sp: f64 = if (x_a > 20.0) x_a else std.math.log1p(@exp(x_a));
            const g: f64 = -@exp(@as(f64, w.a_log[hv])) * sp;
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

            // Gated RMSNorm: rmsnorm(o_h, w.norm_weight, eps) * silu(z_h)
            const inv_rms = 1.0 / @sqrt(o_sq / @as(f64, @floatFromInt(d_v)) + norm_eps_f64);
            const out_h = self.gdn_out[hv * d_v ..][0..d_v];
            for (0..d_v) |j| {
                const normed_o = o_head[j] * inv_rms * @as(f64, w.norm_weight[j]);
                out_h[j] = @floatCast(normed_o * siluF64(@as(f64, z_raw[j])));
            }
        }

        // 5. Out projection + residual
        matvecF64(self.gdn_out, w.out_proj, self.sub_out, d, val_dim);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];

        // 6. Post-attention RMSNorm + SwiGLU MLP + residual
        self.runSwiGluMlp(w.post_attention_layernorm, w.mlp_gate, w.mlp_up, w.mlp_down, d, ff);
    }

    fn runFullAttnLayer(self: *Qwen38CpuSession, w: *const FullAttnLayerWeights, st: *FullKvState, pos_thw: ?[3]usize) void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        // 1. Input RMSNorm (folded 1+w)
        rmsNormF64(self.hidden, w.input_layernorm, self.normed, cfg.rms_norm_eps);

        // 2. Q(+gate), K, V projections
        if (cfg.attn_output_gate) {
            matvecF64(self.normed, w.q_proj, self.q_gate_buf, cfg.qProjOutDim(), d);
            for (0..n_heads) |h| {
                const src = self.q_gate_buf[h * 2 * hd ..];
                @memcpy(self.q_buf[h * hd ..][0..hd], src[0..hd]);
                @memcpy(self.gate_buf[h * hd ..][0..hd], src[hd .. 2 * hd]);
            }
        } else {
            matvecF64(self.normed, w.q_proj, self.q_buf, q_dim, d);
        }
        matvecF64(self.normed, w.k_proj, self.k_buf, kv_dim, d);
        matvecF64(self.normed, w.v_proj, self.v_buf, kv_dim, d);

        // 3. Per-head QK-RMSNorm (folded 1+w)
        for (0..n_heads) |h| {
            const slice = self.q_buf[h * hd ..][0..hd];
            rmsNormF64(slice, w.q_norm, slice, cfg.rms_norm_eps);
        }
        for (0..n_kv) |h| {
            const slice = self.k_buf[h * hd ..][0..hd];
            rmsNormF64(slice, w.k_norm, slice, cfg.rms_norm_eps);
        }

        // 4. Partial half-split RoPE (1D with mrope_pos_offset, or 3D interleaved M-RoPE) on [0..rotary_dim)
        if (pos_thw) |thw| {
            applyPartialMropeYarnInPlace(
                self.q_buf,
                n_heads,
                hd,
                rdim,
                thw,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
                cfg.mrope_section,
                cfg.mrope_interleaved,
            );
            applyPartialMropeYarnInPlace(
                self.k_buf,
                n_kv,
                hd,
                rdim,
                thw,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
                cfg.mrope_section,
                cfg.mrope_interleaved,
            );
        } else {
            const rope_pos = effectiveRopePos(self.pos, self.mrope_pos_offset);
            applyPartialRopeYarnInPlace(
                self.q_buf,
                n_heads,
                hd,
                rdim,
                rope_pos,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
            applyPartialRopeYarnInPlace(
                self.k_buf,
                n_kv,
                hd,
                rdim,
                rope_pos,
                cfg.rope_theta,
                cfg.rope_yarn_factor,
                cfg.rope_yarn_orig_max_pos,
                cfg.rope_yarn_beta_fast,
                cfg.rope_yarn_beta_slow,
            );
        }

        // 5. Append K, V to cache
        const cache_off = self.pos * kv_dim;
        @memcpy(st.k_cache[cache_off .. cache_off + kv_dim], self.k_buf);
        @memcpy(st.v_cache[cache_off .. cache_off + kv_dim], self.v_buf);

        // 6. Causal GQA SDPA (FP64 accumulation)
        const kv_len = self.pos + 1;
        const gqa = n_heads / n_kv;
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

        for (0..n_heads) |h| {
            const kvh = h / gqa;
            const q_h = self.q_buf[h * hd ..][0..hd];
            const out_h = self.attn_out[h * hd ..][0..hd];

            var max_score: f64 = -std.math.inf(f64);
            var sum_exp: f64 = 0.0;
            var acc: [256]f64 = undefined;
            @memset(acc[0..hd], 0.0);

            for (0..kv_len) |t| {
                const k_t = st.k_cache[(t * n_kv + kvh) * hd ..][0..hd];
                const v_t = st.v_cache[(t * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |i| dot += @as(f64, q_h[i]) * @as(f64, k_t[i]);
                const score = dot * scale;

                if (score > max_score) {
                    const corr = if (std.math.isFinite(max_score)) @exp(max_score - score) else 0.0;
                    sum_exp = sum_exp * corr + 1.0;
                    for (0..hd) |i| acc[i] = acc[i] * corr + @as(f64, v_t[i]);
                    max_score = score;
                } else {
                    const weight = @exp(score - max_score);
                    sum_exp += weight;
                    for (0..hd) |i| acc[i] += weight * @as(f64, v_t[i]);
                }
            }

            const inv_sum = 1.0 / sum_exp;
            for (0..hd) |i| {
                out_h[i] = @floatCast(acc[i] * inv_sum);
            }
        }

        // 7. Attention output sigmoid gate epilogue: attn_out *= sigmoid(gate)
        if (cfg.attn_output_gate) {
            for (0..q_dim) |i| {
                const sig: f64 = 1.0 / (1.0 + @exp(-@as(f64, self.gate_buf[i])));
                self.attn_out[i] = @floatCast(@as(f64, self.attn_out[i]) * sig);
            }
        }

        // 8. Output projection + residual
        matvecF64(self.attn_out, w.o_proj, self.sub_out, d, q_dim);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];

        // 9. Post-attention RMSNorm + SwiGLU MLP + residual
        self.runSwiGluMlp(w.post_attention_layernorm, w.mlp_gate, w.mlp_up, w.mlp_down, d, ff);
    }

    fn runSwiGluMlp(
        self: *Qwen38CpuSession,
        post_norm: []const f32,
        w_gate: []const f32,
        w_up: []const f32,
        w_down: []const f32,
        d: usize,
        ff: usize,
    ) void {
        rmsNormF64(self.hidden, post_norm, self.normed, self.weights.config.rms_norm_eps);
        matvecF64(self.normed, w_gate, self.ffn_gate, ff, d);
        matvecF64(self.normed, w_up, self.ffn_up, ff, d);
        for (0..ff) |i| {
            self.ffn_gate[i] = @floatCast(siluF64(@as(f64, self.ffn_gate[i])) * @as(f64, self.ffn_up[i]));
        }
        matvecF64(self.ffn_gate, w_down, self.sub_out, d, ff);
        for (0..d) |i| self.hidden[i] += self.sub_out[i];
    }
};

pub fn argmaxF32(vals: []const f32) u32 {
    var best_idx: usize = 0;
    var best_val: f32 = vals[0];
    for (vals[1..], 1..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

pub fn rmsNormF64(x: []const f32, weight: []const f32, out: []f32, eps: f32) void {
    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const vf: f64 = v;
        sum_sq += vf * vf;
    }
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (0..x.len) |i| {
        out[i] = @floatCast(@as(f64, x[i]) * inv_rms * @as(f64, weight[i]));
    }
}

fn matvecF64Range(x: []const f32, w: []const f32, out: []f32, row_start: usize, row_end: usize, k: usize) void {
    const k_vec = k & ~@as(usize, 3);
    for (row_start..row_end) |row| {
        const w_row = w[row * k ..][0..k];
        var v_acc: @Vector(4, f64) = @splat(0.0);
        var c: usize = 0;
        while (c < k_vec) : (c += 4) {
            const vx: @Vector(4, f64) = .{ x[c], x[c + 1], x[c + 2], x[c + 3] };
            const vw: @Vector(4, f64) = .{ w_row[c], w_row[c + 1], w_row[c + 2], w_row[c + 3] };
            v_acc += vx * vw;
        }
        var acc: f64 = @reduce(.Add, v_acc);
        while (c < k) : (c += 1) {
            acc += @as(f64, x[c]) * @as(f64, w_row[c]);
        }
        out[row] = @floatCast(acc);
    }
}

pub fn matvecF64(x: []const f32, w: []const f32, out: []f32, n: usize, k: usize) void {
    if (n * k >= 2_000_000 and n >= 64) {
        const max_threads: usize = 8;
        const rows_per = (n + max_threads - 1) / max_threads;
        var threads: [max_threads - 1]?std.Thread = @splat(null);
        var t: usize = 1;
        while (t < max_threads) : (t += 1) {
            const r0 = t * rows_per;
            if (r0 >= n) break;
            const r1: usize = @min(n, r0 + rows_per);
            threads[t - 1] = std.Thread.spawn(.{}, matvecF64Range, .{ x, w, out, r0, r1, k }) catch null;
            if (threads[t - 1] == null) {
                matvecF64Range(x, w, out, r0, r1, k);
            }
        }
        matvecF64Range(x, w, out, 0, @min(n, rows_per), k);
        for (threads) |th_opt| {
            if (th_opt) |th| th.join();
        }
        return;
    }
    matvecF64Range(x, w, out, 0, n, k);
}

pub fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

pub fn applyPartialRopeInPlace(
    data: []f32,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    rope_theta: f32,
) void {
    applyPartialRopeYarnInPlace(data, n_heads, head_dim, rotary_dim, pos, rope_theta, 1.0, 262144, 32.0, 1.0);
}

/// Exact FP64 partial half-split RoPE with optional HuggingFace Qwen YaRN wavelength ramp
/// and `mscale = 0.1 * ln(factor) + 1.0`. Fast path when `yarn_factor <= 1.0` is bit-identical
/// to native `256K` partial RoPE.
pub fn applyPartialRopeYarnInPlace(
    data: []f32,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    rope_theta: f32,
    yarn_factor: f32,
    yarn_orig_max_pos: usize,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
) void {
    const half_rot = rotary_dim / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const theta_f: f64 = @as(f64, rope_theta);
    const rdim_f: f64 = @floatFromInt(rotary_dim);

    if (yarn_factor <= 1.0) {
        for (0..n_heads) |h| {
            const base = h * head_dim;
            for (0..half_rot) |i| {
                const exponent = (2.0 * @as(f64, @floatFromInt(i))) / rdim_f;
                const inv_freq = 1.0 / std.math.pow(f64, theta_f, exponent);
                const angle = pos_f * inv_freq;
                const c = @cos(angle);
                const s = @sin(angle);
                const x0: f64 = data[base + i];
                const x1: f64 = data[base + i + half_rot];
                data[base + i] = @floatCast(x0 * c - x1 * s);
                data[base + i + half_rot] = @floatCast(x1 * c + x0 * s);
            }
        }
        return;
    }

    const factor: f64 = @as(f64, yarn_factor);
    const orig_max: f64 = @floatFromInt(yarn_orig_max_pos);
    const two_pi: f64 = 2.0 * std.math.pi;
    const log_theta: f64 = @log(theta_f);
    const mscale: f64 = 0.1 * @log(factor) + 1.0;

    // HuggingFace YaRN correction range:
    // find_correction_dim(r) = (dim * ln(orig_max_pos / (r * 2 * pi))) / (2 * ln(base))
    const raw_low = (rdim_f * @log(orig_max / (@as(f64, yarn_beta_fast) * two_pi))) / (2.0 * log_theta);
    const raw_high = (rdim_f * @log(orig_max / (@as(f64, yarn_beta_slow) * two_pi))) / (2.0 * log_theta);
    const low: f64 = @max(@floor(raw_low), 0.0);
    var high: f64 = @min(@ceil(raw_high), rdim_f - 1.0);
    if (high <= low) high = low + 0.001;
    const inv_span = 1.0 / (high - low);

    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half_rot) |i| {
            const exponent = (2.0 * @as(f64, @floatFromInt(i))) / rdim_f;
            const inv_freq_extrap = 1.0 / std.math.pow(f64, theta_f, exponent);
            const inv_freq_interp = inv_freq_extrap / factor;
            const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - low) * inv_span, 0.0, 1.0);
            const extrap_weight = 1.0 - ramp;
            const inv_freq = inv_freq_interp * ramp + inv_freq_extrap * extrap_weight;

            const angle = pos_f * inv_freq;
            const c = @cos(angle) * mscale;
            const s = @sin(angle) * mscale;
            const x0: f64 = data[base + i];
            const x1: f64 = data[base + i + half_rot];
            data[base + i] = @floatCast(x0 * c - x1 * s);
            data[base + i + half_rot] = @floatCast(x1 * c + x0 * s);
        }
    }
}

pub inline fn selectMropePos(
    pair_idx: usize,
    half_rot: usize,
    pos_thw: [3]usize,
    mrope_section: [3]u32,
    mrope_interleaved: bool,
) usize {
    const sec_t: usize = mrope_section[0];
    const sec_h: usize = mrope_section[1];
    const sec_w: usize = mrope_section[2];
    if (sec_t + sec_h + sec_w == half_rot) {
        if (mrope_interleaved) {
            const rem = pair_idx % 3;
            if (rem == 1 and pair_idx < 3 * sec_h) return pos_thw[1];
            if (rem == 2 and pair_idx < 3 * sec_w) return pos_thw[2];
            return pos_thw[0];
        } else {
            if (pair_idx < sec_t) return pos_thw[0];
            if (pair_idx < sec_t + sec_h) return pos_thw[1];
            return pos_thw[2];
        }
    }
    return pos_thw[0];
}

pub fn applyPartialMropeInPlace(
    data: []f32,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_thw: [3]usize,
    rope_theta: f32,
    mrope_section: [3]u32,
    mrope_interleaved: bool,
) void {
    applyPartialMropeYarnInPlace(
        data,
        n_heads,
        head_dim,
        rotary_dim,
        pos_thw,
        rope_theta,
        1.0,
        262144,
        32.0,
        1.0,
        mrope_section,
        mrope_interleaved,
    );
}

/// Exact FP64 interleaved/contiguous 3D M-RoPE with optional YaRN scaling.
/// Bit-identical to `applyPartialRopeYarnInPlace` whenever `pos_thw[0] == pos_thw[1] == pos_thw[2]`.
pub fn applyPartialMropeYarnInPlace(
    data: []f32,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_thw: [3]usize,
    rope_theta: f32,
    yarn_factor: f32,
    yarn_orig_max_pos: usize,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    mrope_section: [3]u32,
    mrope_interleaved: bool,
) void {
    const half_rot = rotary_dim / 2;
    const theta_f: f64 = @as(f64, rope_theta);
    const rdim_f: f64 = @floatFromInt(rotary_dim);

    if (yarn_factor <= 1.0) {
        for (0..n_heads) |h| {
            const base = h * head_dim;
            for (0..half_rot) |i| {
                const pos_i = selectMropePos(i, half_rot, pos_thw, mrope_section, mrope_interleaved);
                const exponent = (2.0 * @as(f64, @floatFromInt(i))) / rdim_f;
                const inv_freq = 1.0 / std.math.pow(f64, theta_f, exponent);
                const angle = @as(f64, @floatFromInt(pos_i)) * inv_freq;
                const c = @cos(angle);
                const s = @sin(angle);
                const x0: f64 = data[base + i];
                const x1: f64 = data[base + i + half_rot];
                data[base + i] = @floatCast(x0 * c - x1 * s);
                data[base + i + half_rot] = @floatCast(x1 * c + x0 * s);
            }
        }
        return;
    }

    const factor: f64 = @as(f64, yarn_factor);
    const orig_max: f64 = @floatFromInt(yarn_orig_max_pos);
    const two_pi: f64 = 2.0 * std.math.pi;
    const log_theta: f64 = @log(theta_f);
    const mscale: f64 = 0.1 * @log(factor) + 1.0;

    const raw_low = (rdim_f * @log(orig_max / (@as(f64, yarn_beta_fast) * two_pi))) / (2.0 * log_theta);
    const raw_high = (rdim_f * @log(orig_max / (@as(f64, yarn_beta_slow) * two_pi))) / (2.0 * log_theta);
    const low: f64 = @max(@floor(raw_low), 0.0);
    var high: f64 = @min(@ceil(raw_high), rdim_f - 1.0);
    if (high <= low) high = low + 0.001;
    const inv_span = 1.0 / (high - low);

    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half_rot) |i| {
            const pos_i = selectMropePos(i, half_rot, pos_thw, mrope_section, mrope_interleaved);
            const exponent = (2.0 * @as(f64, @floatFromInt(i))) / rdim_f;
            const inv_freq_extrap = 1.0 / std.math.pow(f64, theta_f, exponent);
            const inv_freq_interp = inv_freq_extrap / factor;
            const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - low) * inv_span, 0.0, 1.0);
            const extrap_weight = 1.0 - ramp;
            const inv_freq = inv_freq_interp * ramp + inv_freq_extrap * extrap_weight;

            const angle = @as(f64, @floatFromInt(pos_i)) * inv_freq;
            const c = @cos(angle) * mscale;
            const s = @sin(angle) * mscale;
            const x0: f64 = data[base + i];
            const x1: f64 = data[base + i + half_rot];
            data[base + i] = @floatCast(x0 * c - x1 * s);
            data[base + i + half_rot] = @floatCast(x1 * c + x0 * s);
        }
    }
}
