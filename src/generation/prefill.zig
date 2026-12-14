const std = @import("std");
const photon = @import("../photon/mod.zig");
const session_mod = @import("session.zig");

const ops = photon.ops;
const PhotonConfig = photon.PhotonConfig;
const TransformerStackWeights = photon.TransformerStackWeights;
const KvCache = session_mod.KvCache;
const GenerationSession = session_mod.GenerationSession;
const MAX_LEVELS = session_mod.MAX_LEVELS;
const Error = session_mod.Error;

/// Incremental FP32 causal multi-head / GQA attention with RoPE and explicit KV cache.
/// Appends `new_len` projected K/V entries into `cache` at `layer_idx` starting at `cache.len`
/// and computes causal attention over `0 .. cache.len + q_idx` in identical FP32 summation order
/// to `photon.ops.causalAttention` for bit-exact cached-vs-uncached parity.
fn cachedCausalAttention(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_q: []const f32,
    w_k: []const f32,
    w_v: []const f32,
    w_o: []const f32,
    extras: ops.AttentionExtras,
    cache: *KvCache,
    layer_idx: usize,
    new_len: usize,
    rope_pos_offset: usize,
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    out: []f32,
) Error!void {
    std.debug.assert(x.len == new_len * d_model and out.len == new_len * d_model);
    if (new_len == 0) return;

    const cache_len = cache.len;
    const total_len = std.math.add(usize, cache_len, new_len) catch return error.KvCacheOverflow;
    if (total_len > cache.capacity) return error.KvCacheOverflow;

    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const q_buf = try allocator.alloc(f32, new_len * q_dim);
    defer allocator.free(q_buf);
    const gate_buf: []f32 = if (extras.has_attn_output_gate)
        try allocator.alloc(f32, new_len * q_dim)
    else
        &.{};
    defer if (extras.has_attn_output_gate) allocator.free(gate_buf);
    const k_new = try allocator.alloc(f32, new_len * kv_dim);
    defer allocator.free(k_new);
    const v_new = try allocator.alloc(f32, new_len * kv_dim);
    defer allocator.free(v_new);
    const ctx_buf = try allocator.alloc(f32, new_len * q_dim);
    defer allocator.free(ctx_buf);
    const scores = try allocator.alloc(f32, total_len);
    defer allocator.free(scores);

    try ops.projectQWithOptionalGate(
        allocator,
        x,
        w_q,
        extras.q_bias,
        new_len,
        d_model,
        n_heads,
        head_dim,
        extras.has_attn_output_gate,
        q_buf,
        if (extras.has_attn_output_gate) gate_buf else null,
    );
    ops.linear(x, w_k, extras.k_bias, new_len, d_model, kv_dim, k_new);
    ops.linear(x, w_v, extras.v_bias, new_len, d_model, kv_dim, v_new);

    if (extras.q_norm) |qn| ops.applyPerHeadRmsNormInPlace(q_buf, qn, extras.norm_eps, new_len, n_heads, head_dim);
    if (extras.k_norm) |kn| ops.applyPerHeadRmsNormInPlace(k_new, kn, extras.norm_eps, new_len, n_kv_heads, head_dim);

    if (extras.use_rope) {
        ops.applyPartialRopeScaledInPlace(q_buf, new_len, n_heads, head_dim, extras.rotary_dim, rope_pos_offset, rope_theta, extras.rope_scaling);
        ops.applyPartialRopeScaledInPlace(k_new, new_len, n_kv_heads, head_dim, extras.rotary_dim, rope_pos_offset, rope_theta, extras.rope_scaling);
    }

    const k_layer_mut = cache.layerKMut(layer_idx);
    const v_layer_mut = cache.layerVMut(layer_idx);
    @memcpy(k_layer_mut[cache_len * kv_dim .. total_len * kv_dim], k_new);
    @memcpy(v_layer_mut[cache_len * kv_dim .. total_len * kv_dim], v_new);

    const k_layer = cache.layerKConst(layer_idx);
    const v_layer = cache.layerVConst(layer_idx);

    for (0..new_len) |q_idx| {
        const abs_q = cache_len + q_idx;
        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const q_vec = q_buf[(q_idx * n_heads + h) * head_dim ..][0..head_dim];

            var max_score: f32 = -std.math.inf(f32);
            for (0..abs_q + 1) |k_pos| {
                const k_vec = k_layer[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| {
                    dot += q_vec[d] * k_vec[d];
                }
                const s = dot * scale;
                scores[k_pos] = s;
                if (s > max_score) max_score = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..abs_q + 1) |k_pos| {
                const e = @exp(scores[k_pos] - max_score);
                scores[k_pos] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / sum_exp;

            const out_head = ctx_buf[(q_idx * n_heads + h) * head_dim ..][0..head_dim];
            @memset(out_head, 0.0);
            for (0..abs_q + 1) |k_pos| {
                const prob = scores[k_pos] * inv_sum;
                const v_vec = v_layer[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| {
                    out_head[d] += prob * v_vec[d];
                }
            }
        }
    }

    if (extras.has_attn_output_gate) {
        ops.applyOutputSigmoidGateInPlace(ctx_buf, gate_buf);
    }

    ops.linear(ctx_buf, w_o, null, new_len, q_dim, d_model, out);
}

/// Runs an `N`-layer pre-norm LLaMA causal Transformer stack + final RMSNorm incrementally
/// against `cache`, appending `new_len` KV entries at `[cache.len .. cache.len + new_len)`.
pub fn cachedTransformerStackForward(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    cache: *KvCache,
    input: []const f32,
    new_len: usize,
    out: []f32,
) Error!void {
    return cachedTransformerStackForwardAtPos(allocator, cfg, stack, cache, input, new_len, cache.len, out);
}

/// Same as `cachedTransformerStackForward`, with explicit RoPE position offset `rope_pos_offset`
/// (used by split-region SWA to load ephemeral chunk-`k` prefix `U_k[0..R_1-1]` at RoPE `k * C_1 + r`).
pub fn cachedTransformerStackForwardAtPos(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    cache: *KvCache,
    input: []const f32,
    new_len: usize,
    rope_pos_offset: usize,
    out: []f32,
) Error!void {
    return cachedTransformerStackForwardAtPosWithRope(allocator, cfg, stack, cache, input, new_len, rope_pos_offset, 0, .{}, out);
}

pub fn cachedTransformerStackForwardAtPosWithRope(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    cache: *KvCache,
    input: []const f32,
    new_len: usize,
    rope_pos_offset: usize,
    nope_mask: u64,
    rope_scaling: photon.RopeScaling,
    out: []f32,
) Error!void {
    return cachedTransformerStackForwardAtPosWithRopeAndGdn(
        allocator,
        cfg,
        stack,
        cache,
        null,
        input,
        new_len,
        rope_pos_offset,
        nope_mask,
        rope_scaling,
        out,
    );
}

pub fn cachedTransformerStackForwardAtPosWithRopeAndGdn(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    stack: *const TransformerStackWeights,
    cache: *KvCache,
    gdn_state: ?*ops.StackGdnState,
    input: []const f32,
    new_len: usize,
    rope_pos_offset: usize,
    nope_mask: u64,
    rope_scaling: photon.RopeScaling,
    out: []f32,
) Error!void {
    const d = cfg.d_model;
    std.debug.assert(input.len == new_len * d and out.len == new_len * d);
    if (new_len == 0) return;

    const total_len = std.math.add(usize, cache.len, new_len) catch return error.KvCacheOverflow;
    if (total_len > cache.capacity) return error.KvCacheOverflow;

    const h = try allocator.alloc(f32, new_len * d);
    defer allocator.free(h);
    const normed = try allocator.alloc(f32, new_len * d);
    defer allocator.free(normed);
    const sub_out = try allocator.alloc(f32, new_len * d);
    defer allocator.free(sub_out);

    @memcpy(h, input);

    for (stack.layers, 0..) |*layer, layer_idx| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        ops.rmsNormRows(h, attn_norm, cfg.norm_eps, new_len, d, normed);

        if (layer.layer_kind == .linear_attention) {
            const gdn_w = &layer.gdn.?;
            const st_opt: ?*ops.GdnLayerState = if (gdn_state) |gs| gs.layerState(layer_idx) else null;
            if (st_opt) |st| {
                try ops.gdnLayerForwardSequence(allocator, cfg, gdn_w, st, normed, new_len, sub_out);
            } else {
                try ops.gdnLayerForwardStateless(allocator, cfg, gdn_w, normed, new_len, sub_out);
            }
        } else {
            const w_q = try layer.w_q.asSliceConst(f32);
            const w_k = try layer.w_k.asSliceConst(f32);
            const w_v = try layer.w_v.asSliceConst(f32);
            const w_o = try layer.w_o.asSliceConst(f32);
            const use_rope = if (layer_idx < 64) ((nope_mask & (@as(u64, 1) << @intCast(layer_idx))) == 0) else true;

            const extras = ops.AttentionExtras{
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

            try cachedCausalAttention(
                allocator,
                normed,
                w_q,
                w_k,
                w_v,
                w_o,
                extras,
                cache,
                layer_idx,
                new_len,
                rope_pos_offset,
                d,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rope_theta,
                sub_out,
            );
        }
        for (0..new_len * d) |i| {
            h[i] += sub_out[i];
        }

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);

        ops.rmsNormRows(h, ffn_norm, cfg.norm_eps, new_len, d, normed);
        try ops.layerFfnForward(allocator, cfg, layer, normed, new_len, sub_out);
        for (0..new_len * d) |i| {
            h[i] += sub_out[i];
        }
    }

    cache.len = total_len;

    const final_norm = try stack.final_norm.asSliceConst(f32);
    ops.rmsNormRows(h, final_norm, cfg.norm_eps, new_len, d, out);
}

/// Runs encoder level `lvl` incrementally against `cache`.
pub fn cachedEncoderStackForward(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    weights_ref: session_mod.WeightsRef,
    lvl: usize,
    stack: *const TransformerStackWeights,
    cache: *KvCache,
    input: []const f32,
    new_len: usize,
    out: []f32,
) Error!void {
    return cachedEncoderStackForwardWithGdn(allocator, cfg, weights_ref, lvl, stack, cache, null, input, new_len, out);
}

/// Runs encoder level `lvl` incrementally against `cache` and optional streaming `gdn_state`.
pub fn cachedEncoderStackForwardWithGdn(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    weights_ref: session_mod.WeightsRef,
    lvl: usize,
    stack: *const TransformerStackWeights,
    cache: *KvCache,
    gdn_state: ?*ops.StackGdnState,
    input: []const f32,
    new_len: usize,
    out: []f32,
) Error!void {
    _ = weights_ref;
    return cachedTransformerStackForwardAtPosWithRopeAndGdn(
        allocator,
        cfg,
        stack,
        cache,
        gdn_state,
        input,
        new_len,
        cache.len,
        cfg.enc_nope_mask[lvl],
        cfg.encRopeScalingAt(lvl),
        out,
    );
}

/// Selects the deterministic top-K historical meta-contexts strictly outside `swa_window`
/// for upcoming meta-context `next_meta_idx` from `enc[L]`'s head-averaged attention weights `scores` (ADR-0006).
/// Marks `recall_kv_dirty` so materialization runs lazily on the next `dec[1]` token step (matching Metal 1-CB decode).
pub fn updatePendingRecallBlocks(session: *GenerationSession, scores: []const f32, next_meta_idx: usize) void {
    const k_blk = session.effective_sparse_recall_k;
    if (k_blk == 0) return;
    const cfg = session.modelConfig();
    const meta_size = session.cum_strides[cfg.num_levels];
    const elig = ops.eligibleRecallBlockCount(next_meta_idx, meta_size, cfg.local_swa_window);
    const n_sel = ops.selectTopKRecallBlocks(scores, elig, k_blk, &session.pending_recall_blocks);
    session.pending_recall_count = n_sel;
    if (session.recall_kv) |*rkv| {
        rkv.len = n_sel * meta_size;
    }
    session.recall_kv_dirty = (n_sel > 0);
}

/// Appends newly completed `enc[L]` state(s) `x_top [new_len, D]` into `session.indexer_k`,
/// computes Lightning Indexer scores for the upcoming meta-context `next_meta_idx = old_len + new_len`,
/// and updates `session.pending_recall_blocks` (ADR-0007).
pub fn updatePendingRecallBlocksFromIndexer(
    session: *GenerationSession,
    x_top: []const f32,
    new_len: usize,
) Error!void {
    const k_blk = session.effective_sparse_recall_k;
    const cfg = session.modelConfig();
    if (k_blk == 0 or new_len == 0) return;

    const d = cfg.d_model;
    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
    const dh_idx = d_idx / h_idx;
    const old_len = session.indexer_k_len;
    const next_meta_idx = old_len + new_len;
    if (next_meta_idx * d_idx > session.indexer_k.len) return error.KvCacheOverflow;

    const w_q = try session.weights_ref.indexerWQ().asSliceConst(f32);
    const w_k = try session.weights_ref.indexerWK().asSliceConst(f32);
    const w_head = try session.weights_ref.indexerWHead().asSliceConst(f32);

    // Append keys `k_m = W_k @ X_m^(L)` for every newly completed meta-context.
    ops.linear(
        x_top,
        w_k,
        null,
        new_len,
        d,
        d_idx,
        session.indexer_k[old_len * d_idx .. next_meta_idx * d_idx],
    );
    session.indexer_k_len = next_meta_idx;

    const meta_size = session.cum_strides[cfg.num_levels];
    const elig = ops.eligibleRecallBlockCount(next_meta_idx, meta_size, cfg.local_swa_window);
    if (elig == 0) {
        session.pending_recall_count = 0;
        if (session.recall_kv) |*rkv| rkv.len = 0;
        session.recall_kv_dirty = false;
        return;
    }

    const q_vec = try session.allocator.alloc(f32, d_idx);
    defer session.allocator.free(q_vec);
    const scores = try session.allocator.alloc(f32, elig);
    defer session.allocator.free(scores);

    const last_x = x_top[(new_len - 1) * d .. new_len * d];
    ops.linear(last_x, w_q, null, 1, d, d_idx, q_vec);
    ops.lightningIndexerScoresRow(q_vec, session.indexer_k, w_head, elig, h_idx, dh_idx, scores);
    updatePendingRecallBlocks(session, scores, next_meta_idx);
}

/// Lazily materializes `session.pending_recall_blocks[0..pending_recall_count]` into `session.recall_kv`
/// via one batched per-block causal `dec[1]` pass over raw `history_tokens` (ADR-0006).
pub fn ensureRecallKvMaterialized(session: *GenerationSession) Error!void {
    if (!session.recall_kv_dirty) return;
    session.recall_kv_dirty = false;
    const n_sel = session.pending_recall_count;
    if (n_sel == 0) return;

    const allocator = session.allocator;
    const cfg = session.modelConfig();
    const meta_size = session.cum_strides[cfg.num_levels];
    const r_1 = cfg.prefix_lens[0];
    const d_0_dec = cfg.d0Dec();
    const n_recall = n_sel * meta_size;

    const dec_emb_table = try session.weights_ref.decEmbed().asSliceConst(f32);
    const rkv = &(session.recall_kv.?);
    const has_blk0 = (session.pending_recall_blocks[0] == 0);
    if (has_blk0) {
        const embs0 = try allocator.alloc(f32, meta_size * d_0_dec);
        defer allocator.free(embs0);
        try ops.embedLookup(session.history_tokens.items[0..meta_size], dec_emb_table, cfg.vocab_size, d_0_dec, embs0);
        const rope0 = [_]usize{r_1};
        try ops.materializeRecallBlocksKvTail(
            allocator,
            cfg,
            session.weights_ref.decoder(0),
            embs0,
            &rope0,
            1,
            meta_size,
            meta_size,
            0,
            rkv.k,
            rkv.v,
            rkv.layerStride(),
        );
    }
    const halo_start: usize = if (has_blk0) 1 else 0;
    const n_halo = n_sel - halo_start;
    if (n_halo > 0) {
        const span_len = 2 * meta_size;
        const tok_ids = try allocator.alloc(u32, n_halo * span_len);
        defer allocator.free(tok_ids);
        const rope_starts = try allocator.alloc(usize, n_halo);
        defer allocator.free(rope_starts);
        for (0..n_halo) |hi| {
            const m: usize = session.pending_recall_blocks[halo_start + hi];
            std.debug.assert(m > 0);
            const src_start = (m - 1) * meta_size;
            @memcpy(tok_ids[hi * span_len .. (hi + 1) * span_len], session.history_tokens.items[src_start .. src_start + span_len]);
            rope_starts[hi] = src_start + r_1;
        }
        const embs_h = try allocator.alloc(f32, n_halo * span_len * d_0_dec);
        defer allocator.free(embs_h);
        try ops.embedLookup(tok_ids, dec_emb_table, cfg.vocab_size, d_0_dec, embs_h);
        try ops.materializeRecallBlocksKvTail(
            allocator,
            cfg,
            session.weights_ref.decoder(0),
            embs_h,
            rope_starts,
            n_halo,
            span_len,
            meta_size,
            halo_start * meta_size,
            rkv.k,
            rkv.v,
            rkv.layerStride(),
        );
    }
    rkv.len = n_recall;
    session.counters.recall_materializations += 1;
}

/// Single-token split-region SWA (+ optional sparse fine-block recall, ADR-0006) step for `dec[1]`.
pub fn stepSwaDec0Token(
    session: *GenerationSession,
    tok_emb: []const f32,
    out_vec: []f32,
) Error!void {
    try ensureRecallKvMaterialized(session);
    const allocator = session.allocator;
    const cfg = session.modelConfig();
    const stack = session.weights_ref.decoder(0);
    const d = cfg.d_model;
    const r_1 = cfg.prefix_lens[0];
    const swa_window: usize = cfg.local_swa_window;
    std.debug.assert(swa_window > 0 and tok_emb.len == d and out_vec.len == d);

    const pref_cache = &session.dec_kv[0];
    std.debug.assert(pref_cache.len == r_1);
    const swa_cache = &session.swa_kv;
    const ring_cap = swa_cache.capacity;
    std.debug.assert(ring_cap >= swa_window + 1);
    const recall_len: usize = if (session.recall_kv) |*rkv| rkv.len else 0;

    const p = session.swa_tokens_written;
    const write_slot = p % ring_cap;
    const q_start: usize = if (p > swa_window) p - swa_window else 0;
    const tok_keys = p - q_start + 1;
    const total_keys = r_1 + recall_len + tok_keys;

    const n_heads = cfg.n_heads;
    const n_kv_heads = cfg.n_kv_heads;
    const head_dim = cfg.head_dim;
    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const h = try allocator.alloc(f32, d);
    defer allocator.free(h);
    const normed = try allocator.alloc(f32, d);
    defer allocator.free(normed);
    const sub_out = try allocator.alloc(f32, d);
    defer allocator.free(sub_out);
    const q_buf = try allocator.alloc(f32, q_dim);
    defer allocator.free(q_buf);
    const gate_buf: []f32 = if (cfg.has_attn_output_gate)
        try allocator.alloc(f32, q_dim)
    else
        &.{};
    defer if (cfg.has_attn_output_gate) allocator.free(gate_buf);
    const k_buf = try allocator.alloc(f32, kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, kv_dim);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, q_dim);
    defer allocator.free(ctx_buf);
    const scores = try allocator.alloc(f32, total_keys);
    defer allocator.free(scores);
    const rdim = cfg.rotaryDim();

    @memcpy(h, tok_emb);

    for (stack.layers, 0..) |*layer, layer_idx| {
        const attn_norm = try layer.attn_norm.asSliceConst(f32);
        ops.rmsNormVec(h, attn_norm, cfg.norm_eps, normed);

        if (layer.layer_kind == .linear_attention) {
            const gdn_w = &layer.gdn.?;
            const gdn_st = session.swa_gdn.layerState(layer_idx).?;
            try ops.gdnLayerForwardSequence(allocator, cfg, gdn_w, gdn_st, normed, 1, sub_out);
        } else {
            const w_q = try layer.w_q.asSliceConst(f32);
            const w_k = try layer.w_k.asSliceConst(f32);
            const w_v = try layer.w_v.asSliceConst(f32);
            const w_o = try layer.w_o.asSliceConst(f32);

            const q_bias = if (layer.q_bias) |*t| try t.asSliceConst(f32) else null;
            const k_bias = if (layer.k_bias) |*t| try t.asSliceConst(f32) else null;
            const v_bias = if (layer.v_bias) |*t| try t.asSliceConst(f32) else null;
            const q_norm = if (layer.q_norm) |*t| try t.asSliceConst(f32) else null;
            const k_norm = if (layer.k_norm) |*t| try t.asSliceConst(f32) else null;

            try ops.projectQWithOptionalGate(
                allocator,
                normed,
                w_q,
                q_bias,
                1,
                d,
                n_heads,
                head_dim,
                cfg.has_attn_output_gate,
                q_buf,
                if (cfg.has_attn_output_gate) gate_buf else null,
            );
            ops.linear(normed, w_k, k_bias, 1, d, kv_dim, k_buf);
            ops.linear(normed, w_v, v_bias, 1, d, kv_dim, v_buf);

            if (q_norm) |qn| ops.applyPerHeadRmsNormInPlace(q_buf, qn, cfg.norm_eps, 1, n_heads, head_dim);
            if (k_norm) |kn| ops.applyPerHeadRmsNormInPlace(k_buf, kn, cfg.norm_eps, 1, n_kv_heads, head_dim);

            if (cfg.decLayerUsesRope(0, layer_idx)) {
                ops.applyPartialRopeScaledInPlace(q_buf, 1, n_heads, head_dim, rdim, p + r_1, cfg.rope_theta, .{});
                ops.applyPartialRopeScaledInPlace(k_buf, 1, n_kv_heads, head_dim, rdim, p + r_1, cfg.rope_theta, .{});
            }

            // Write token p's (K, V) into persistent O(1) ring slot `p % (W + 1)`.
            const ring_k_mut = swa_cache.layerKMut(layer_idx);
            const ring_v_mut = swa_cache.layerVMut(layer_idx);
            @memcpy(ring_k_mut[write_slot * kv_dim .. (write_slot + 1) * kv_dim], k_buf);
            @memcpy(ring_v_mut[write_slot * kv_dim .. (write_slot + 1) * kv_dim], v_buf);

            const pref_k = pref_cache.layerKConst(layer_idx);
            const pref_v = pref_cache.layerVConst(layer_idx);
            const ring_k = swa_cache.layerKConst(layer_idx);
            const ring_v = swa_cache.layerVConst(layer_idx);
            const rec_k: []const f32 = if (recall_len > 0) session.recall_kv.?.layerKConst(layer_idx) else &.{};
            const rec_v: []const f32 = if (recall_len > 0) session.recall_kv.?.layerVConst(layer_idx) else &.{};

            for (0..n_heads) |hd_idx| {
                const kv_h = hd_idx / group_size;
                const q_vec = q_buf[hd_idx * head_dim ..][0..head_dim];

                var max_score: f32 = -std.math.inf(f32);
                // Region 1: Ephemeral coarse prefix U_k[0..R_1-1].
                for (0..r_1) |kr| {
                    const k_vec = pref_k[(kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |di| dot += q_vec[di] * k_vec[di];
                    const s = dot * scale;
                    scores[kr] = s;
                    if (s > max_score) max_score = s;
                }
                // Region 2: Ephemeral recalled fine blocks recall_kv[0..recall_len-1].
                for (0..recall_len) |ri| {
                    const k_vec = rec_k[(ri * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |di| dot += q_vec[di] * k_vec[di];
                    const s = dot * scale;
                    scores[r_1 + ri] = s;
                    if (s > max_score) max_score = s;
                }
                // Region 3: Persistent token ring `q_start..p` in exact chronological order.
                for (0..tok_keys) |ti| {
                    const slot = (q_start + ti) % ring_cap;
                    const k_vec = ring_k[(slot * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |di| dot += q_vec[di] * k_vec[di];
                    const s = dot * scale;
                    scores[r_1 + recall_len + ti] = s;
                    if (s > max_score) max_score = s;
                }

                var sum_exp: f32 = 0.0;
                for (0..total_keys) |idx| {
                    const e = @exp(scores[idx] - max_score);
                    scores[idx] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;

                const out_head = ctx_buf[hd_idx * head_dim ..][0..head_dim];
                @memset(out_head, 0.0);
                for (0..r_1) |kr| {
                    const prob = scores[kr] * inv_sum;
                    const v_vec = pref_v[(kr * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    for (0..head_dim) |di| out_head[di] += prob * v_vec[di];
                }
                for (0..recall_len) |ri| {
                    const prob = scores[r_1 + ri] * inv_sum;
                    const v_vec = rec_v[(ri * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    for (0..head_dim) |di| out_head[di] += prob * v_vec[di];
                }
                for (0..tok_keys) |ti| {
                    const slot = (q_start + ti) % ring_cap;
                    const prob = scores[r_1 + recall_len + ti] * inv_sum;
                    const v_vec = ring_v[(slot * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    for (0..head_dim) |di| out_head[di] += prob * v_vec[di];
                }
            }

            if (cfg.has_attn_output_gate) {
                ops.applyOutputSigmoidGateInPlace(ctx_buf, gate_buf);
            }

            ops.linear(ctx_buf, w_o, null, 1, q_dim, d, sub_out);
        }
        for (0..d) |i| h[i] += sub_out[i];

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
        const w_gate = try layer.w_gate.asSliceConst(f32);
        const w_up = try layer.w_up.asSliceConst(f32);
        const w_down = try layer.w_down.asSliceConst(f32);

        ops.rmsNormVec(h, ffn_norm, cfg.norm_eps, normed);
        try ops.swigluFfn(allocator, normed, w_gate, w_up, w_down, 1, d, cfg.d_ff, sub_out);
        for (0..d) |i| h[i] += sub_out[i];
    }

    session.swa_tokens_written = p + 1;
    swa_cache.len = @min(session.swa_tokens_written, swa_window + 1);
    session.counters.decoder_local_steps[0] += 1;

    const final_norm = try stack.final_norm.asSliceConst(f32);
    ops.rmsNormVec(h, final_norm, cfg.norm_eps, out_vec);
}

/// Resets bounded local decoder KV caches and runs converter + prefix prefill top-down
/// from `start_lvl` down to level 0, saving `active_rec_state[lvl - 1]` for `lvl > 0`,
/// `active_token_rec` at `lvl == 0`, and finishing with `lm_head` -> `session.last_logits`.
/// Requires `session.active_rec_state[start_lvl]` to already hold the conditioning latent.
pub fn cascadeTopDownFrom(session: *GenerationSession, start_lvl: usize) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();
    const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

    var lvl_rev: usize = start_lvl + 1;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);

        if (session.dec_kv[lvl].len > 0) {
            session.counters.dec_kv_resets[lvl] += 1;
        }
        session.dec_kv[lvl].reset();
        session.dec_gdn[lvl].reset();

        try ops.converterForward(
            weights_ref.converter(lvl),
            session.active_rec_state[lvl],
            1,
            d_model,
            r_l,
            d_dec,
            session.active_conv_prefix[lvl],
        );
        session.counters.converter_invocations[lvl] += 1;

        const local_out = try allocator.alloc(f32, r_l * d_dec);
        defer allocator.free(local_out);

        if (lvl == 0) {
            const chunk_idx = session.swa_tokens_written / cfg.chunk_sizes[0];
            session.active_dec0_chunk_idx = chunk_idx;
            try cachedTransformerStackForwardAtPosWithRopeAndGdn(
                allocator,
                cfg,
                weights_ref.decoder(0),
                &session.dec_kv[0],
                null,
                session.active_conv_prefix[0],
                r_l,
                chunk_idx * cfg.chunk_sizes[0],
                cfg.dec_nope_mask[0],
                .{},
                local_out,
            );
            session.counters.decoder_local_steps[0] += @intCast(r_l);
            // Only at empty-prompt T=0 (`swa_tokens_written == 0`) does U_0[R_1 - 1] produce logits[0].
            // After any token is ingested, token p's output already set `active_token_rec` and `last_logits`.
            if (session.swa_tokens_written == 0) {
                const last_vec = local_out[(r_l - 1) * d_dec .. r_l * d_dec];
                @memcpy(session.active_token_rec, last_vec);
                ops.lmHeadForward(last_vec, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
            }
        } else {
            try cachedTransformerStackForwardAtPosWithRopeAndGdn(
                allocator,
                cfg,
                weights_ref.decoder(lvl),
                &session.dec_kv[lvl],
                &session.dec_gdn[lvl],
                session.active_conv_prefix[lvl],
                r_l,
                session.dec_kv[lvl].len,
                cfg.dec_nope_mask[lvl],
                .{},
                local_out,
            );
            session.counters.decoder_local_steps[lvl] += @intCast(r_l);

            const last_vec = local_out[(r_l - 1) * d_dec .. r_l * d_dec];
            @memcpy(session.active_rec_state[lvl - 1], last_vec);
        }
    }
}

/// Runs a single local decoder step at `lvl` using existing `dec_kv[lvl]` + `dec_gdn[lvl]`, writing the 1-vector output to `out_vec`.
pub fn stepLocalDecoder(
    session: *GenerationSession,
    lvl: usize,
    input_vec: []const f32,
    out_vec: []f32,
) Error!void {
    const cfg = session.modelConfig();
    try cachedTransformerStackForwardAtPosWithRopeAndGdn(
        session.allocator,
        cfg,
        session.weights_ref.decoder(lvl),
        &session.dec_kv[lvl],
        &session.dec_gdn[lvl],
        input_vec,
        1,
        session.dec_kv[lvl].len,
        cfg.dec_nope_mask[lvl],
        .{},
        out_vec,
    );
    session.counters.decoder_local_steps[lvl] += 1;
}

/// Shared arbitrary-length hierarchical prefill under Convention P (PHOTON_SPEC §5.1).
/// Supports `T = 0`, `T = 1`, partial chunks, exact boundaries, and multi-chunk prompts
/// with zero fabricated padding and zero unnecessary decoding of closed prompt chunks.
/// For `.rec_gen`, initializes `open_bottleneck` and transitions out of lower-encoder residency
/// per SPEC §5.1 Step 3 (immediately freeing `enc_kv[0..L-2]` and `open_enc_states[1..L-1]`
/// unless `retain_encoder_for_multiturn == true`).
pub fn prefill(session: *GenerationSession, prompt: []const u32) Error!void {
    return prefillCore(session, prompt, false);
}

/// Internal prefill used by both normal `prefill()` and RecGen's explicit counted multi-turn
/// `appendTokens` fallback (`preserve_fallback_counters = true` preserves cumulative decode & fallback stats).
pub fn prefillCore(
    session: *GenerationSession,
    prompt: []const u32,
    preserve_fallback_counters: bool,
) Error!void {
    if (session.cancelled) return error.Cancelled;
    if (prompt.len > session.config.max_context_tokens) {
        return error.ContextLengthExceeded;
    }

    const cfg = session.modelConfig();
    for (prompt) |tok| {
        if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
    }

    // Check required encoder weight availability BEFORE mutating session state.
    const num_levels = cfg.num_levels;
    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var r_counts: [MAX_LEVELS]usize = @splat(0);
    q_counts[0] = prompt.len;
    for (0..num_levels) |lvl| {
        q_counts[lvl + 1] = prompt.len / session.cum_strides[lvl + 1];
        r_counts[lvl] = q_counts[lvl] % cfg.chunk_sizes[lvl];
    }

    const needs_enc_embed = (q_counts[1] > 0) or (session.config.mode == .rec_gen and num_levels == 1 and r_counts[0] > 0);
    if (needs_enc_embed) {
        _ = try session.weights_ref.encEmbed();
    }
    for (0..num_levels) |lvl| {
        if (q_counts[lvl + 1] > 0) {
            _ = try session.weights_ref.chunker(lvl);
            _ = try session.weights_ref.encoder(lvl);
        }
    }

    const saved_counters = session.counters;
    const saved_sampler_rng = session.sampler.rng;

    // Copy prompt if it aliases `session.retained_tokens.items` before reset clears it.
    const prompt_copy = if (preserve_fallback_counters)
        try session.allocator.dupe(u32, prompt)
    else
        null;
    defer if (prompt_copy) |pc| session.allocator.free(pc);
    const active_prompt = prompt_copy orelse prompt;

    try session.reset();
    if (active_prompt.len > 0) {
        try session.penalty_state.recordPromptTokens(session.allocator, active_prompt);
    }
    if (preserve_fallback_counters) {
        session.sampler.rng = saved_sampler_rng;
        session.counters.tokens_emitted = saved_counters.tokens_emitted;
        session.counters.recgen_bottleneck_updates = saved_counters.recgen_bottleneck_updates;
        session.counters.fallback_reencode_count = saved_counters.fallback_reencode_count;
        session.counters.fallback_to_hiergen_count = saved_counters.fallback_to_hiergen_count;
        session.counters.fallback_reason = saved_counters.fallback_reason;
        session.counters.enc_decode_invocations = saved_counters.enc_decode_invocations;
        session.counters.chunker_decode_invocations = saved_counters.chunker_decode_invocations;
    }

    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();

    // Temporary storage for completed encoder states produced during prefill (freed on return).
    var enc_outputs: [MAX_LEVELS][]f32 = @splat(&.{});
    defer {
        for (enc_outputs[0..num_levels]) |buf| {
            if (buf.len > 0) allocator.free(buf);
        }
    }
    var indexer_scores: []f32 = &.{};
    defer if (indexer_scores.len > 0) allocator.free(indexer_scores);
    const use_lightning_indexer = session.effective_sparse_recall_k > 0;
    if (use_lightning_indexer) {
        try session.history_tokens.appendSlice(allocator, active_prompt);
        if (q_counts[num_levels] > 0) {
            indexer_scores = try allocator.alloc(f32, q_counts[num_levels] * q_counts[num_levels]);
        }
    }

    // 1. Bottom-up full-chunks-only encoder prefill (l = 1 .. L).
    for (0..num_levels) |lvl| {
        const num_full = q_counts[lvl + 1];
        if (num_full == 0) continue;

        const c_l = cfg.chunk_sizes[lvl];
        const agg = try allocator.alloc(f32, num_full * d_model);
        defer allocator.free(agg);

        const chunker_w = try weights_ref.chunker(lvl);
        const encoder_w = try weights_ref.encoder(lvl);

        if (lvl == 0) {
            const enc_emb_table = try (try weights_ref.encEmbed()).asSliceConst(f32);
            const full_tok_count = num_full * c_l;
            const x0_full = try allocator.alloc(f32, full_tok_count * cfg.d_0_enc);
            defer allocator.free(x0_full);

            try ops.embedLookup(active_prompt[0..full_tok_count], enc_emb_table, cfg.vocab_size, cfg.d_0_enc, x0_full);
            try ops.chunkerForward(
                allocator,
                chunker_w,
                x0_full,
                num_full,
                c_l,
                cfg.d_0_enc,
                d_model,
                cfg.norm_eps,
                agg,
            );
        } else {
            const prev_full_len = num_full * c_l * d_model;
            try ops.chunkerForward(
                allocator,
                chunker_w,
                enc_outputs[lvl - 1][0..prev_full_len],
                num_full,
                c_l,
                d_model,
                d_model,
                cfg.norm_eps,
                agg,
            );
        }
        session.counters.chunker_invocations[lvl] += @intCast(num_full);
        session.counters.chunker_prefill_invocations[lvl] += @intCast(num_full);

        const enc_out = try allocator.alloc(f32, num_full * d_model);
        enc_outputs[lvl] = enc_out;

        try cachedEncoderStackForwardWithGdn(
            allocator,
            cfg,
            weights_ref,
            lvl,
            encoder_w,
            &session.enc_kv[lvl],
            &session.enc_gdn[lvl],
            agg,
            num_full,
            enc_out,
        );
        if (lvl == num_levels - 1 and use_lightning_indexer and num_full > 0) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const dh_idx = d_idx / h_idx;
            const w_q = try weights_ref.indexerWQ().asSliceConst(f32);
            const w_k = try weights_ref.indexerWK().asSliceConst(f32);
            const w_head = try weights_ref.indexerWHead().asSliceConst(f32);
            // ALWAYS cache prompt block keys into `indexer_k` even if `max_elig == 0` during prefill!
            ops.linear(enc_out, w_k, null, num_full, d_model, d_idx, session.indexer_k[0 .. num_full * d_idx]);
            session.indexer_k_len = num_full;
            if (indexer_scores.len > 0) {
                const q_all = try allocator.alloc(f32, num_full * d_idx);
                defer allocator.free(q_all);
                ops.linear(enc_out, w_q, null, num_full, d_model, d_idx, q_all);
                @memset(indexer_scores, 0.0);
                for (0..num_full) |q_idx| {
                    ops.lightningIndexerScoresRow(
                        q_all[q_idx * d_idx .. (q_idx + 1) * d_idx],
                        session.indexer_k,
                        w_head,
                        q_idx + 1,
                        h_idx,
                        dh_idx,
                        indexer_scores[q_idx * num_full .. (q_idx + 1) * num_full],
                    );
                }
            }
        }
        session.counters.encoder_invocations[lvl] += @intCast(num_full);
        session.counters.enc_prefill_invocations[lvl] += @intCast(num_full);
        session.counters.cache_updates[lvl] += @intCast(num_full);
    }

    // Save open trailing partial buffers at every level.
    const full_l1_tokens = q_counts[1] * cfg.chunk_sizes[0];
    session.open_tokens_len = r_counts[0];
    if (r_counts[0] > 0) {
        @memcpy(session.open_tokens[0..r_counts[0]], active_prompt[full_l1_tokens..active_prompt.len]);
        if (session.meta_pending_tokens.len > 0) {
            @memcpy(session.meta_pending_tokens[0..r_counts[0]], active_prompt[full_l1_tokens..active_prompt.len]);
        }
    }
    session.meta_pending_len = if (session.meta_pending_tokens.len > 0) r_counts[0] else 0;

    for (1..num_levels) |lvl| {
        const open_cnt = r_counts[lvl];
        session.open_enc_counts[lvl] = open_cnt;
        if (open_cnt > 0) {
            const start_idx = q_counts[lvl + 1] * cfg.chunk_sizes[lvl];
            const src_start = start_idx * d_model;
            const copy_len = open_cnt * d_model;
            @memcpy(session.open_enc_states[lvl][0..copy_len], enc_outputs[lvl - 1][src_start .. src_start + copy_len]);
        }
    }

    // 2. Open-chunk top-down decoder initialization (l = L .. 1).
    const top_lvl = num_levels - 1;
    if (q_counts[num_levels] == 0) {
        if (weights_ref.startLatent()) |sl| {
            const sl_slice = try sl.asSliceConst(f32);
            @memcpy(session.active_rec_state[top_lvl], sl_slice);
        } else {
            @memset(session.active_rec_state[top_lvl], 0.0);
        }
    } else {
        const last_top_off = (q_counts[num_levels] - 1) * d_model;
        @memcpy(session.active_rec_state[top_lvl], enc_outputs[top_lvl][last_top_off .. last_top_off + d_model]);
    }

    const dec_emb_table = try weights_ref.decEmbed().asSliceConst(f32);
    const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

    if (active_prompt.len == 0) {
        try cascadeTopDownFrom(session, top_lvl);
    } else {
        // 2a. Open-chunk top-down initialization for levels `L - 1 .. 1`.
        var lvl_rev: usize = num_levels;
        while (lvl_rev > 1) {
            lvl_rev -= 1;
            const lvl = lvl_rev;
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const open_len = r_counts[lvl];
            const local_len = r_l + open_len;

            try ops.converterForward(
                weights_ref.converter(lvl),
                session.active_rec_state[lvl],
                1,
                d_model,
                r_l,
                d_dec,
                session.active_conv_prefix[lvl],
            );
            session.counters.converter_invocations[lvl] += 1;

            const local_in = try allocator.alloc(f32, local_len * d_dec);
            defer allocator.free(local_in);
            const local_out = try allocator.alloc(f32, local_len * d_dec);
            defer allocator.free(local_out);

            @memcpy(local_in[0 .. r_l * d_dec], session.active_conv_prefix[lvl]);
            if (open_len > 0) {
                @memcpy(
                    local_in[r_l * d_dec ..],
                    session.open_enc_states[lvl][0 .. open_len * d_dec],
                );
            }

            try cachedTransformerStackForwardAtPosWithRopeAndGdn(
                allocator,
                cfg,
                weights_ref.decoder(lvl),
                &session.dec_kv[lvl],
                &session.dec_gdn[lvl],
                local_in,
                local_len,
                session.dec_kv[lvl].len,
                cfg.dec_nope_mask[lvl],
                .{},
                local_out,
            );
            session.counters.decoder_local_steps[lvl] += @intCast(local_len);

            const last_vec = local_out[(local_len - 1) * d_dec .. local_len * d_dec];
            @memcpy(session.active_rec_state[lvl - 1], last_vec);
        }

        // 2b. Compute all level-1 conditioning latents `cond_l1[0..n_pref_1]` covering prompt tokens `0..T_p-1`
        // so `dec[1]` populates `swa_kv` across all prompt chunks with bit-exact parity to uncached `forward()`.
        var n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        n_pref[0] = active_prompt.len;
        for (1..num_levels + 1) |l| {
            n_pref[l] = (active_prompt.len + session.cum_strides[l] - 1) / session.cum_strides[l];
        }

        const n_top_pref = n_pref[num_levels];
        var cur_cond = try allocator.alloc(f32, n_top_pref * d_model);
        errdefer allocator.free(cur_cond);
        if (weights_ref.startLatent()) |sl| {
            const sl_slice = try sl.asSliceConst(f32);
            @memcpy(cur_cond[0..d_model], sl_slice);
        } else {
            @memset(cur_cond[0..d_model], 0.0);
        }
        if (n_top_pref > 1) {
            @memcpy(cur_cond[d_model .. n_top_pref * d_model], enc_outputs[top_lvl][0 .. (n_top_pref - 1) * d_model]);
        }

        var d_lvl_rev: usize = num_levels;
        while (d_lvl_rev > 1) {
            d_lvl_rev -= 1;
            const lvl = d_lvl_rev;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const n_curr = n_pref[lvl + 1];
            const n_child = n_pref[lvl];

            const u_all = try allocator.alloc(f32, n_curr * r_l * d_model);
            defer allocator.free(u_all);
            try ops.converterForward(
                weights_ref.converter(lvl),
                cur_cond,
                n_curr,
                d_model,
                r_l,
                d_model,
                u_all,
            );

            const next_cond = try allocator.alloc(f32, n_child * d_model);
            errdefer allocator.free(next_cond);
            const hist_stream = enc_outputs[lvl - 1];

            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_len = r_l + m - 1;
                const local_in = try allocator.alloc(f32, local_len * d_model);
                defer allocator.free(local_in);
                const local_out = try allocator.alloc(f32, local_len * d_model);
                defer allocator.free(local_out);

                @memcpy(local_in[0 .. r_l * d_model], u_all[g0 * r_l * d_model .. (g0 + 1) * r_l * d_model]);
                if (m > 1) {
                    @memcpy(local_in[r_l * d_model ..], hist_stream[base * d_model .. (base + m - 1) * d_model]);
                }
                try ops.transformerStackForwardWithRope(
                    allocator,
                    cfg,
                    weights_ref.decoder(lvl),
                    local_in,
                    local_len,
                    0,
                    cfg.dec_nope_mask[lvl],
                    .{},
                    local_out,
                );
                @memcpy(
                    next_cond[base * d_model .. (base + m) * d_model],
                    local_out[(r_l - 1) * d_model .. local_len * d_model],
                );
            }

            allocator.free(cur_cond);
            cur_cond = next_cond;
        }
        defer allocator.free(cur_cond);

        // 2c. Level-0 split-region SWA prefill over `U_0..U_{n_pref_1-1}` + all `T_p` prompt tokens.
        const n_pref_1 = n_pref[1];
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        const u_l1 = try allocator.alloc(f32, n_pref_1 * r_1 * d_0_dec);
        defer allocator.free(u_l1);
        try ops.converterForward(
            weights_ref.converter(0),
            cur_cond,
            n_pref_1,
            d_model,
            r_1,
            d_0_dec,
            u_l1,
        );
        session.counters.converter_invocations[0] += @intCast(n_pref_1);

        const e_dec_prompt = try allocator.alloc(f32, active_prompt.len * d_0_dec);
        defer allocator.free(e_dec_prompt);
        try ops.embedLookup(active_prompt, dec_emb_table, cfg.vocab_size, d_0_dec, e_dec_prompt);

        const tok_out = try allocator.alloc(f32, active_prompt.len * d_0_dec);
        defer allocator.free(tok_out);

        const swa_cache = &session.swa_kv;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const capture = ops.SwaKvCapture{
            .last_pref_k = if (r_counts[0] > 0) session.dec_kv[0].k else null,
            .last_pref_v = if (r_counts[0] > 0) session.dec_kv[0].v else null,
            .last_pref_stride = session.dec_kv[0].capacity * kv_dim,
            .swa_ring_k = swa_cache.k,
            .swa_ring_v = swa_cache.v,
            .swa_ring_stride = swa_cache.capacity * kv_dim,
            .swa_gdn_capture = &session.swa_gdn,
        };

        var prefill_recall_k: []f32 = &.{};
        defer if (prefill_recall_k.len > 0) allocator.free(prefill_recall_k);
        var prefill_recall_v: []f32 = &.{};
        defer if (prefill_recall_v.len > 0) allocator.free(prefill_recall_v);
        var meta_sel_counts: []u32 = &.{};
        defer if (meta_sel_counts.len > 0) allocator.free(meta_sel_counts);
        var meta_sel_blocks: []u32 = &.{};
        defer if (meta_sel_blocks.len > 0) allocator.free(meta_sel_blocks);
        var recall_ctx: ?ops.SwaRecallContext = null;

        if (session.effective_sparse_recall_k > 0 and indexer_scores.len > 0) {
            const k_blk: usize = @intCast(session.effective_sparse_recall_k);
            const meta_size = session.cum_strides[num_levels];
            const q_top = q_counts[num_levels];
            const num_metas = ((active_prompt.len - 1) / meta_size) + 1;
            const g_next = active_prompt.len / meta_size;
            const max_g = @max(num_metas - 1, g_next);
            const max_elig = ops.eligibleRecallBlockCount(max_g, meta_size, cfg.local_swa_window);

            if (max_elig > 0) {
                meta_sel_counts = try allocator.alloc(u32, num_metas);
                @memset(meta_sel_counts, 0);
                meta_sel_blocks = try allocator.alloc(u32, num_metas * k_blk);
                @memset(meta_sel_blocks, 0);

                for (1..num_metas) |g| {
                    const elig = ops.eligibleRecallBlockCount(g, meta_size, cfg.local_swa_window);
                    if (elig == 0) continue;
                    const score_row = indexer_scores[(g - 1) * q_top .. g * q_top];
                    const dst = meta_sel_blocks[g * k_blk .. (g + 1) * k_blk];
                    meta_sel_counts[g] = @intCast(ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst));
                }

                // Select blocks for upcoming open meta-context `g_next`
                const next_elig = ops.eligibleRecallBlockCount(g_next, meta_size, cfg.local_swa_window);
                const next_n_sel = if (g_next >= 1 and next_elig > 0)
                    ops.selectTopKRecallBlocks(
                        indexer_scores[(g_next - 1) * q_top .. g_next * q_top],
                        next_elig,
                        k_blk,
                        &session.pending_recall_blocks,
                    )
                else
                    0;
                session.pending_recall_count = next_n_sel;

                // Materialize all unique eligible historical blocks `0 .. max_elig - 1` once.
                const layer_stride = max_elig * meta_size * kv_dim;
                prefill_recall_k = try allocator.alloc(f32, cfg.decLayersAt(0) * layer_stride);
                prefill_recall_v = try allocator.alloc(f32, cfg.decLayersAt(0) * layer_stride);
                @memset(prefill_recall_k, 0.0);
                @memset(prefill_recall_v, 0.0);
                try ops.materializeContiguousRecallBlocksWithHalo(
                    allocator,
                    cfg,
                    weights_ref.decoder(0),
                    e_dec_prompt[0 .. max_elig * meta_size * d_0_dec],
                    max_elig,
                    meta_size,
                    r_1,
                    prefill_recall_k,
                    prefill_recall_v,
                    layer_stride,
                );
                recall_ctx = .{
                    .recall_k = prefill_recall_k,
                    .recall_v = prefill_recall_v,
                    .layer_stride = layer_stride,
                    .block_len = meta_size,
                    .max_k_blocks = k_blk,
                    .meta_sel_counts = meta_sel_counts,
                    .meta_sel_blocks = meta_sel_blocks,
                };

                // Populate active `session.recall_kv` for `g_next` directly from the materialized blocks.
                const rkv = &(session.recall_kv.?);
                const blk_elems = meta_size * kv_dim;
                for (0..cfg.decLayersAt(0)) |li| {
                    const src_layer_k = prefill_recall_k[li * layer_stride ..];
                    const src_layer_v = prefill_recall_v[li * layer_stride ..];
                    const dst_layer_k = rkv.layerKMut(li);
                    const dst_layer_v = rkv.layerVMut(li);
                    for (0..next_n_sel) |bi| {
                        const m: usize = session.pending_recall_blocks[bi];
                        @memcpy(dst_layer_k[bi * blk_elems .. (bi + 1) * blk_elems], src_layer_k[m * blk_elems .. (m + 1) * blk_elems]);
                        @memcpy(dst_layer_v[bi * blk_elems .. (bi + 1) * blk_elems], src_layer_v[m * blk_elems .. (m + 1) * blk_elems]);
                    }
                }
                rkv.len = next_n_sel * meta_size;
                session.recall_kv_dirty = false;
                session.counters.recall_materializations += 1;
            }
        }

        try ops.swaDecoderStackForwardWithRecall(
            allocator,
            cfg,
            weights_ref.decoder(0),
            u_l1,
            e_dec_prompt,
            n_pref_1,
            r_1,
            c_1,
            active_prompt.len,
            null,
            tok_out,
            capture,
            recall_ctx,
        );
        session.counters.decoder_local_steps[0] += @intCast(n_pref_1 * r_1 + active_prompt.len);

        const last_tok_vec = tok_out[(active_prompt.len - 1) * d_0_dec .. active_prompt.len * d_0_dec];
        @memcpy(session.active_token_rec, last_tok_vec);
        ops.lmHeadForward(last_tok_vec, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);

        session.swa_tokens_written = active_prompt.len;
        swa_cache.len = @min(active_prompt.len, @as(usize, cfg.local_swa_window) + 1);
        session.active_dec0_chunk_idx = q_counts[1];

        if (r_counts[0] > 0) {
            session.dec_kv[0].len = r_1;
            const last_u = u_l1[(n_pref_1 - 1) * r_1 * d_0_dec .. n_pref_1 * r_1 * d_0_dec];
            @memcpy(session.active_conv_prefix[0], last_u);
        } else {
            // Exact level-1 boundary (`T_p % C_1 == 0`): preload next chunk `U_{q_1}` into `dec_kv[0]`
            // WITHOUT modifying `swa_kv`, `active_token_rec`, or `last_logits`.
            try ops.converterForward(
                weights_ref.converter(0),
                session.active_rec_state[0],
                1,
                d_model,
                r_1,
                d_0_dec,
                session.active_conv_prefix[0],
            );
            session.counters.converter_invocations[0] += 1;

            const pref_out = try allocator.alloc(f32, r_1 * d_0_dec);
            defer allocator.free(pref_out);
            try cachedTransformerStackForwardAtPosWithRope(
                allocator,
                cfg,
                weights_ref.decoder(0),
                &session.dec_kv[0],
                session.active_conv_prefix[0],
                r_1,
                q_counts[1] * c_1,
                cfg.dec_nope_mask[0],
                .{},
                pref_out,
            );
            session.counters.decoder_local_steps[0] += @intCast(r_1);
        }
    }

    // 3. Mode-specific post-prefill transition for `.rec_gen` (PHOTON_SPEC §5.1 Step 3).
    if (session.config.mode == .rec_gen) {
        if (num_levels == 1) {
            // Level 1 is the top bottleneck level (`d_0_enc == d_0_dec`): seed `open_bottleneck`
            // from the `r_1` prompt token encoder embeddings.
            session.open_bottleneck_len = r_counts[0];
            if (r_counts[0] > 0) {
                const enc_emb_table = try (try weights_ref.encEmbed()).asSliceConst(f32);
                try ops.embedLookup(
                    session.open_tokens[0..r_counts[0]],
                    enc_emb_table,
                    cfg.vocab_size,
                    cfg.d_0_enc,
                    session.open_bottleneck[0 .. r_counts[0] * cfg.d_0_enc],
                );
            }
        } else {
            // Retain ONLY the `r_L` already-completed prompt encoder bottleneck vectors `open_enc_states[L-1]`.
            const r_top = r_counts[top_lvl];
            session.open_bottleneck_len = r_top;
            if (r_top > 0) {
                @memcpy(
                    session.open_bottleneck[0 .. r_top * d_model],
                    session.open_enc_states[top_lvl][0 .. r_top * d_model],
                );
            }
        }

        if (session.config.retain_encoder_for_multiturn) {
            session.retained_tokens.clearRetainingCapacity();
            try session.retained_tokens.appendSlice(allocator, active_prompt);
        } else {
            // Immediately release lower encoder KV caches `1..L-1` and intermediate open states!
            _ = session.releaseLowerEncoders();
        }
    }

    session.counters.tokens_ingested = @intCast(active_prompt.len);
    session.counters.tokens_prefilled = @intCast(active_prompt.len);
    session.is_prefilled = true;
}
