const std = @import("std");
const core = @import("../core/mod.zig");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const ops = @import("ops.zig");

const HostTensor = core.HostTensor;
const PhotonConfig = config_mod.PhotonConfig;
const PhotonError = config_mod.PhotonError;
const Error = config_mod.Error;
const MAX_LEVELS = config_mod.MAX_LEVELS;
const PhotonWeights = weights_mod.PhotonWeights;

pub const ForwardOptions = struct {
    /// Optional right-padding validity mask of length `tokens.len`.
    /// Must be contiguous leading `true` followed by trailing `false`.
    /// Any left-padding (`false` preceding `true`) fails explicitly with `error.UnsupportedLeftPadding`.
    valid_mask: ?[]const bool = null,
    /// When `true`, retains all intermediate streams in `ForwardOutput.trace`.
    capture_trace: bool = false,
    /// Optional runtime override for `enc[L]`-indexed sparse fine-block recall top-K (ADR-0006).
    /// `null` uses `weights.config.sparse_recall_top_k`.
    sparse_recall_top_k_override: ?u32 = null,
};

/// Per-level non-conflated intermediate streams (PHOTON_SPEC §2.2).
pub const LevelTrace = struct {
    /// Aggregated chunk summaries `A^(l)`: `[q_l, D_l]`.
    agg_summaries: HostTensor,
    /// Contextual encoder states `X^(l)`: `[q_l, D_l]`.
    enc_states: HostTensor,
    /// Converter conditioning prefixes `U^(l)`: `[N_l, R_l, D_{l-1_dec}]`.
    conv_prefixes: HostTensor,
    /// Top-down decoder reconstructions `X_hat^(l-1)`: `[N_{l-1}, D_{l-1_dec}]`.
    dec_reconstructions: HostTensor,
    /// Maximum local decoder attention window executed at this level (`<= R_l + C_l - 1`).
    max_local_window_used: usize,

    pub fn deinit(self: *LevelTrace) void {
        self.agg_summaries.deinit();
        self.enc_states.deinit();
        self.conv_prefixes.deinit();
        self.dec_reconstructions.deinit();
    }
};

/// Complete non-conflated golden trace for G2/G3/G4 parity testing (PHOTON_SPEC §2.2).
pub const ForwardTrace = struct {
    allocator: std.mem.Allocator,
    /// Encoder token embeddings `X^(0)`: `[T, D_0_enc]`.
    enc_token_inputs: HostTensor,
    /// Decoder token embeddings `E_dec(t)`: `[T, D_0_dec]`.
    dec_token_inputs: HostTensor,
    /// Top-level shifted conditioning latents `Z^(L)`: `[N_L, D_L]`.
    top_shifted_latents: HostTensor,
    /// Per-level streams indexed `0..L-1` (`lvl = l - 1`).
    levels: []LevelTrace,

    pub fn deinit(self: *ForwardTrace) void {
        self.enc_token_inputs.deinit();
        self.dec_token_inputs.deinit();
        self.top_shifted_latents.deinit();
        for (self.levels) |*lt| lt.deinit();
        self.allocator.free(self.levels);
    }
};

pub const ForwardOutput = struct {
    /// Next-token logits `[T, V]` under Convention P (`logits[p]` predicts `t[p]` from `t[0..p-1]`).
    logits: HostTensor,
    /// Number of leading valid (non-padded) tokens (`T` if unpadded).
    valid_len: usize,
    /// Optional golden trace of all intermediate streams.
    trace: ?ForwardTrace,

    pub fn deinit(self: *ForwardOutput) void {
        self.logits.deinit();
        if (self.trace) |*tr| tr.deinit();
    }
};

/// Validates a right-padding mask and returns the count of leading valid tokens `T_valid`.
/// Explicitly rejects left-padding or interior pad holes with `error.UnsupportedLeftPadding`
/// (PHOTON_SPEC §6.1, FM-04).
pub fn validateRightPaddingMask(seq_len: usize, valid_mask: ?[]const bool) PhotonError!usize {
    const mask = valid_mask orelse return seq_len;
    if (mask.len != seq_len) return error.InvalidPaddingMaskLength;

    var seen_pad = false;
    var valid_len: usize = 0;
    for (mask) |is_valid| {
        if (is_valid) {
            if (seen_pad) return error.UnsupportedLeftPadding;
            valid_len += 1;
        } else {
            seen_pad = true;
        }
    }
    return valid_len;
}

/// Decodes a single local chunk `[U_g; hist]` of length `R_l + num_outputs - 1` through `G^(l)`
/// with local RoPE positions `0 .. R_l + num_outputs - 2` and strict local causal mask `M_{R_l, C_l}`,
/// writing the `num_outputs` sliced reconstructions `[R_l - 1 .. R_l + num_outputs - 2]` into `out_chunk`.
pub fn decodeLocalChunk(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    dec_stack: *const weights_mod.TransformerStackWeights,
    prefix: []const f32,
    history: []const f32,
    prefix_len: usize,
    num_outputs: usize,
    d_dec: usize,
    out_chunk: []f32,
) Error!void {
    std.debug.assert(num_outputs >= 1);
    std.debug.assert(prefix.len == prefix_len * d_dec);
    std.debug.assert(history.len == (num_outputs - 1) * d_dec);
    std.debug.assert(out_chunk.len == num_outputs * d_dec);

    const local_len = prefix_len + num_outputs - 1;
    const local_in = try allocator.alloc(f32, local_len * d_dec);
    defer allocator.free(local_in);
    const local_out = try allocator.alloc(f32, local_len * d_dec);
    defer allocator.free(local_out);

    @memcpy(local_in[0 .. prefix_len * d_dec], prefix);
    if (num_outputs > 1) {
        @memcpy(local_in[prefix_len * d_dec ..], history);
    }

    // Local decoder RoPE ALWAYS resets to position 0 at every chunk boundary (PHOTON_SPEC §3.1).
    try ops.transformerStackForward(allocator, cfg, dec_stack, local_in, local_len, 0, local_out);

    // Discard redundant prefix positions `[0 .. R_l - 2]`, retain `[R_l - 1 .. R_l + num_outputs - 2]`.
    const start_off = (prefix_len - 1) * d_dec;
    @memcpy(out_chunk, local_out[start_off .. start_off + num_outputs * d_dec]);
}

/// Uncached arbitrary-`T` FP32 PHOTON forward pass implementing PHOTON_SPEC §2-§4 Convention P:
/// - Full-chunks-only bottom-up encoding (`q_l = floor(T / C_{\le l})`, zero fabricated padding).
/// - Single causal shift at top level `l = L` using `start_latent` for `g0 == 0` and `X^(L)[g0 - 1]` for `g0 >= 1`.
/// - Tree-aligned top-down decoding over complete + open trailing chunks (`N_l = ceil(T / C_{\le l})`),
///   feeding `X_hat^(l)` (never `X^(l)`) into lower-level converters `U^(l)` (FM-03).
/// - Teacher-forced strictly-preceding intra-chunk history (`X^(l-1)` for `l >= 2`, `E_dec(t)` for `l = 1`).
/// - Explicit empty `T = 0` (`logits [0, V]`) and `T = 1` support; explicit left-padding rejection.
pub fn forward(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    tokens: []const u32,
    options: ForwardOptions,
) Error!ForwardOutput {
    const cfg = &weights.config;
    try cfg.validate();

    const seq_len = tokens.len;
    const valid_len = try validateRightPaddingMask(seq_len, options.valid_mask);
    const num_levels = cfg.num_levels;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
    q_counts[0] = seq_len;
    n_counts[0] = seq_len;
    for (1..num_levels + 1) |l| {
        const stride = try cfg.cumStride(l);
        q_counts[l] = seq_len / stride;
        n_counts[l] = if (seq_len == 0) 0 else (seq_len + stride - 1) / stride;
    }

    // Allocate non-conflated streams (PHOTON_SPEC §2.2).
    var enc_token_inputs = try HostTensor.allocZeroed(allocator, .f32, &.{ seq_len, cfg.d_0_enc });
    errdefer enc_token_inputs.deinit();
    var dec_token_inputs = try HostTensor.allocZeroed(allocator, .f32, &.{ seq_len, d_0_dec });
    errdefer dec_token_inputs.deinit();
    var top_shifted_latents = try HostTensor.allocZeroed(allocator, .f32, &.{ n_counts[num_levels], d_model });
    errdefer top_shifted_latents.deinit();

    const level_traces = try allocator.alloc(LevelTrace, num_levels);
    var lt_initialized: usize = 0;
    errdefer {
        for (level_traces[0..lt_initialized]) |*lt| lt.deinit();
        allocator.free(level_traces);
    }

    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);

        var agg_summaries = try HostTensor.allocZeroed(allocator, .f32, &.{ q_counts[l], d_model });
        errdefer agg_summaries.deinit();
        var enc_states = try HostTensor.allocZeroed(allocator, .f32, &.{ q_counts[l], d_model });
        errdefer enc_states.deinit();
        var conv_prefixes = try HostTensor.allocZeroed(allocator, .f32, &.{ n_counts[l], r_l, d_dec });
        errdefer conv_prefixes.deinit();
        var dec_reconstructions = try HostTensor.allocZeroed(allocator, .f32, &.{ n_counts[l - 1], d_dec });
        errdefer dec_reconstructions.deinit();

        level_traces[lvl] = .{
            .agg_summaries = agg_summaries,
            .enc_states = enc_states,
            .conv_prefixes = conv_prefixes,
            .dec_reconstructions = dec_reconstructions,
            .max_local_window_used = 0,
        };
        lt_initialized += 1;
    }

    var logits = try HostTensor.allocZeroed(allocator, .f32, &.{ seq_len, cfg.vocab_size });
    errdefer logits.deinit();

    const effective_recall_k: u32 = options.sparse_recall_top_k_override orelse cfg.sparse_recall_top_k;
    if (effective_recall_k > config_mod.MAX_SPARSE_RECALL_K) return error.InvalidHyperparameter;
    if (effective_recall_k > 0 and cfg.local_swa_window == 0) return error.InvalidHyperparameter;

    var top_enc_avg_probs: []f32 = &.{};
    defer if (top_enc_avg_probs.len > 0) allocator.free(top_enc_avg_probs);
    const use_lightning_indexer = effective_recall_k > 0 and cfg.lightning_indexer_dim > 0;

    if (seq_len > 0) {
        if (effective_recall_k > 0 and q_counts[num_levels] > 0) {
            top_enc_avg_probs = try allocator.alloc(f32, q_counts[num_levels] * q_counts[num_levels]);
        }
        // 1. Token embeddings (strictly untied enc_embed vs dec_embed).
        const enc_emb_table = try weights.enc_embed.asSliceConst(f32);
        const dec_emb_table = try weights.dec_embed.asSliceConst(f32);
        const x0_slice = try enc_token_inputs.asSliceMut(f32);
        const e_dec_slice = try dec_token_inputs.asSliceMut(f32);

        try ops.embedLookup(tokens, enc_emb_table, cfg.vocab_size, cfg.d_0_enc, x0_slice);
        try ops.embedLookup(tokens, dec_emb_table, cfg.vocab_size, d_0_dec, e_dec_slice);

        // 2. Bottom-up full-chunks-only encoding (l = 1 .. L).
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const num_full = q_counts[l];
            if (num_full == 0) continue;

            const prev_enc: []const f32 = if (lvl == 0)
                x0_slice
            else
                try level_traces[lvl - 1].enc_states.asSliceConst(f32);

            const agg_slice = try level_traces[lvl].agg_summaries.asSliceMut(f32);
            const enc_slice = try level_traces[lvl].enc_states.asSliceMut(f32);

            try ops.chunkerForward(
                allocator,
                &weights.levels[lvl].chunker,
                prev_enc,
                num_full,
                cfg.chunk_sizes[lvl],
                cfg.chunkerInputDim(lvl),
                d_model,
                cfg.norm_eps,
                agg_slice,
            );

            const want_top_probs: ?[]f32 = if (lvl == num_levels - 1 and top_enc_avg_probs.len > 0 and !use_lightning_indexer) top_enc_avg_probs else null;
            if (lvl == num_levels - 1 and cfg.top_encoder_loops > 1) {
                const in_alpha = (try weights.top_enc_loop_in_alpha.?.asSliceConst(f32))[0];
                const out_alpha = (try weights.top_enc_loop_out_alpha.?.asSliceConst(f32))[0];
                try ops.loopedEncoderStackForwardWithLastAvgProbs(
                    allocator,
                    cfg,
                    &weights.levels[lvl].encoder,
                    agg_slice,
                    num_full,
                    0,
                    in_alpha,
                    out_alpha,
                    enc_slice,
                    want_top_probs,
                );
            } else {
                try ops.transformerStackForwardWithLastAvgProbs(
                    allocator,
                    cfg,
                    &weights.levels[lvl].encoder,
                    agg_slice,
                    num_full,
                    0,
                    enc_slice,
                    want_top_probs,
                );
            }
            if (lvl == num_levels - 1 and use_lightning_indexer and top_enc_avg_probs.len > 0) {
                const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                const dh_idx: usize = @as(usize, cfg.lightning_indexer_dim) / h_idx;
                try ops.lightningIndexerScoresFromStates(
                    allocator,
                    enc_slice,
                    try weights.indexer_w_q.?.asSliceConst(f32),
                    try weights.indexer_w_k.?.asSliceConst(f32),
                    try weights.indexer_w_head.?.asSliceConst(f32),
                    num_full,
                    d_model,
                    h_idx,
                    dh_idx,
                    top_enc_avg_probs,
                );
            }
        }

        // 3. Single causal shift at top level (l = L).
        const z_top = try top_shifted_latents.asSliceMut(f32);
        const top_lvl = num_levels - 1;
        const n_top = n_counts[num_levels];
        std.debug.assert(n_top >= 1);

        if (weights.start_latent) |*sl| {
            const sl_slice = try sl.asSliceConst(f32);
            @memcpy(z_top[0..d_model], sl_slice);
        } else {
            @memset(z_top[0..d_model], 0.0);
        }
        if (n_top > 1) {
            const x_top = try level_traces[top_lvl].enc_states.asSliceConst(f32);
            std.debug.assert(n_top - 1 <= q_counts[num_levels]);
            @memcpy(z_top[d_model .. n_top * d_model], x_top[0 .. (n_top - 1) * d_model]);
        }

        // 4. Top-down tree-aligned recursive decoding (l = L .. 1).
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

            // Conditioning latent: Z^(L) at top level, X_hat^(l) from level above for l < L (NEVER X^(l)!).
            const cond_latents: []const f32 = if (lvl == top_lvl)
                try top_shifted_latents.asSliceConst(f32)
            else
                try level_traces[lvl + 1].dec_reconstructions.asSliceConst(f32);

            const u_slice = try level_traces[lvl].conv_prefixes.asSliceMut(f32);
            try ops.converterForward(
                &weights.levels[lvl].converter,
                cond_latents,
                n_curr,
                d_model,
                r_l,
                d_dec,
                u_slice,
            );

            // Teacher-forced intra-chunk history stream: X^(l-1) for l >= 2, E_dec(t) for l = 1.
            const hist_stream: []const f32 = if (lvl == 0)
                e_dec_slice
            else
                try level_traces[lvl - 1].enc_states.asSliceConst(f32);

            const x_hat_child = try level_traces[lvl].dec_reconstructions.asSliceMut(f32);

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks: usize = if (num_tokens == 0) 1 else ((num_tokens - 1) / c_l) + 1;
                std.debug.assert(num_active_chunks <= n_curr);

                var recall_k_buf: []f32 = &.{};
                defer if (recall_k_buf.len > 0) allocator.free(recall_k_buf);
                var recall_v_buf: []f32 = &.{};
                defer if (recall_v_buf.len > 0) allocator.free(recall_v_buf);
                var meta_sel_counts: []u32 = &.{};
                defer if (meta_sel_counts.len > 0) allocator.free(meta_sel_counts);
                var meta_sel_blocks: []u32 = &.{};
                defer if (meta_sel_blocks.len > 0) allocator.free(meta_sel_blocks);
                var recall_ctx: ?ops.SwaRecallContext = null;
                var max_recall_toks: usize = 0;

                if (effective_recall_k > 0 and num_tokens > 0 and top_enc_avg_probs.len > 0) {
                    const meta_size = try cfg.metaContextSize();
                    const num_metas = ((num_tokens - 1) / meta_size) + 1;
                    const max_elig = ops.eligibleRecallBlockCount(num_metas - 1, meta_size, cfg.local_swa_window);
                    if (max_elig > 0) {
                        const k_blk: usize = @intCast(effective_recall_k);
                        meta_sel_counts = try allocator.alloc(u32, num_metas);
                        @memset(meta_sel_counts, 0);
                        meta_sel_blocks = try allocator.alloc(u32, num_metas * k_blk);
                        @memset(meta_sel_blocks, 0);

                        const q_top = q_counts[num_levels];
                        for (1..num_metas) |g| {
                            const elig = ops.eligibleRecallBlockCount(g, meta_size, cfg.local_swa_window);
                            if (elig == 0) continue;
                            const score_row = top_enc_avg_probs[(g - 1) * q_top .. g * q_top];
                            const dst = meta_sel_blocks[g * k_blk .. (g + 1) * k_blk];
                            const n_sel = ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst);
                            meta_sel_counts[g] = @intCast(n_sel);
                            if (n_sel * meta_size > max_recall_toks) max_recall_toks = n_sel * meta_size;
                        }

                        // Materialize all unique eligible historical blocks `0 .. max_elig - 1` once.
                        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                        const layer_stride = max_elig * meta_size * kv_dim;
                        recall_k_buf = try allocator.alloc(f32, cfg.n_layers * layer_stride);
                        recall_v_buf = try allocator.alloc(f32, cfg.n_layers * layer_stride);
                        const rope_starts = try allocator.alloc(usize, max_elig);
                        defer allocator.free(rope_starts);
                        for (0..max_elig) |m| rope_starts[m] = m * meta_size + r_l;

                        try ops.materializeRecallBlocksKv(
                            allocator,
                            cfg,
                            &weights.levels[0].decoder,
                            e_dec_slice[0 .. max_elig * meta_size * d_dec],
                            rope_starts,
                            max_elig,
                            meta_size,
                            recall_k_buf,
                            recall_v_buf,
                            layer_stride,
                        );
                        recall_ctx = .{
                            .recall_k = recall_k_buf,
                            .recall_v = recall_v_buf,
                            .layer_stride = layer_stride,
                            .block_len = meta_size,
                            .max_k_blocks = k_blk,
                            .meta_sel_counts = meta_sel_counts,
                            .meta_sel_blocks = meta_sel_blocks,
                        };
                    }
                }

                try ops.swaDecoderStackForwardWithRecall(
                    allocator,
                    cfg,
                    &weights.levels[0].decoder,
                    u_slice[0 .. num_active_chunks * r_l * d_dec],
                    e_dec_slice[0 .. num_tokens * d_dec],
                    num_active_chunks,
                    r_l,
                    c_l,
                    num_tokens,
                    x_hat_child[0..d_dec],
                    x_hat_child[d_dec .. seq_len * d_dec],
                    null,
                    recall_ctx,
                );
                level_traces[0].max_local_window_used = r_l + max_recall_toks + @min(num_tokens, @as(usize, cfg.local_swa_window) + 1);
            } else {
                var max_win: usize = 0;
                for (0..n_curr) |g0| {
                    const base = g0 * c_l;
                    const remaining = n_child - base;
                    const m = @min(c_l, remaining);
                    std.debug.assert(m >= 1 and m <= c_l);

                    const local_win = r_l + m - 1;
                    std.debug.assert(local_win <= r_l + c_l - 1);
                    if (local_win > max_win) max_win = local_win;

                    const prefix_g = u_slice[g0 * r_l * d_dec .. (g0 + 1) * r_l * d_dec];
                    const hist_g = if (m > 1)
                        hist_stream[base * d_dec .. (base + m - 1) * d_dec]
                    else
                        &[_]f32{};
                    const out_g = x_hat_child[base * d_dec .. (base + m) * d_dec];

                    try decodeLocalChunk(
                        allocator,
                        cfg,
                        &weights.levels[lvl].decoder,
                        prefix_g,
                        hist_g,
                        r_l,
                        m,
                        d_dec,
                        out_g,
                    );
                }
                level_traces[lvl].max_local_window_used = max_win;
            }
        }

        // 5. LM output head projection: X_hat^(0) -> logits [T, V].
        const x_hat_0 = try level_traces[0].dec_reconstructions.asSliceConst(f32);
        const lm_head_w = try weights.lm_head.asSliceConst(f32);
        const logits_slice = try logits.asSliceMut(f32);
        ops.lmHeadForward(x_hat_0, lm_head_w, seq_len, d_0_dec, cfg.vocab_size, logits_slice);
    }

    if (options.capture_trace) {
        return .{
            .logits = logits,
            .valid_len = valid_len,
            .trace = .{
                .allocator = allocator,
                .enc_token_inputs = enc_token_inputs,
                .dec_token_inputs = dec_token_inputs,
                .top_shifted_latents = top_shifted_latents,
                .levels = level_traces,
            },
        };
    } else {
        enc_token_inputs.deinit();
        dec_token_inputs.deinit();
        top_shifted_latents.deinit();
        for (level_traces) |*lt| lt.deinit();
        allocator.free(level_traces);
        return .{
            .logits = logits,
            .valid_len = valid_len,
            .trace = null,
        };
    }
}
