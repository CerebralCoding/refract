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
    cache: *KvCache,
    layer_idx: usize,
    new_len: usize,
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
    const k_new = try allocator.alloc(f32, new_len * kv_dim);
    defer allocator.free(k_new);
    const v_new = try allocator.alloc(f32, new_len * kv_dim);
    defer allocator.free(v_new);
    const ctx_buf = try allocator.alloc(f32, new_len * q_dim);
    defer allocator.free(ctx_buf);
    const scores = try allocator.alloc(f32, total_len);
    defer allocator.free(scores);

    ops.linear(x, w_q, null, new_len, d_model, q_dim, q_buf);
    ops.linear(x, w_k, null, new_len, d_model, kv_dim, k_new);
    ops.linear(x, w_v, null, new_len, d_model, kv_dim, v_new);

    ops.applyRopeInPlace(q_buf, new_len, n_heads, head_dim, cache_len, rope_theta);
    ops.applyRopeInPlace(k_new, new_len, n_kv_heads, head_dim, cache_len, rope_theta);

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
        const w_q = try layer.w_q.asSliceConst(f32);
        const w_k = try layer.w_k.asSliceConst(f32);
        const w_v = try layer.w_v.asSliceConst(f32);
        const w_o = try layer.w_o.asSliceConst(f32);

        ops.rmsNormRows(h, attn_norm, cfg.norm_eps, new_len, d, normed);
        try cachedCausalAttention(
            allocator,
            normed,
            w_q,
            w_k,
            w_v,
            w_o,
            cache,
            layer_idx,
            new_len,
            d,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rope_theta,
            sub_out,
        );
        for (0..new_len * d) |i| {
            h[i] += sub_out[i];
        }

        const ffn_norm = try layer.ffn_norm.asSliceConst(f32);
        const w_gate = try layer.w_gate.asSliceConst(f32);
        const w_up = try layer.w_up.asSliceConst(f32);
        const w_down = try layer.w_down.asSliceConst(f32);

        ops.rmsNormRows(h, ffn_norm, cfg.norm_eps, new_len, d, normed);
        try ops.swigluFfn(allocator, normed, w_gate, w_up, w_down, new_len, d, cfg.d_ff, sub_out);
        for (0..new_len * d) |i| {
            h[i] += sub_out[i];
        }
    }

    cache.len = total_len;

    const final_norm = try stack.final_norm.asSliceConst(f32);
    ops.rmsNormRows(h, final_norm, cfg.norm_eps, new_len, d, out);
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

        session.dec_kv[lvl].reset();
        session.counters.dec_kv_resets[lvl] += 1;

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

        try cachedTransformerStackForward(
            allocator,
            cfg,
            weights_ref.decoder(lvl),
            &session.dec_kv[lvl],
            session.active_conv_prefix[lvl],
            r_l,
            local_out,
        );
        session.counters.decoder_local_steps[lvl] += @intCast(r_l);

        const last_vec = local_out[(r_l - 1) * d_dec .. r_l * d_dec];
        if (lvl > 0) {
            @memcpy(session.active_rec_state[lvl - 1], last_vec);
        } else {
            @memcpy(session.active_token_rec, last_vec);
            ops.lmHeadForward(last_vec, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
        }
    }
}

/// Runs a single local decoder step at `lvl` using existing `dec_kv[lvl]`, writing the 1-vector output to `out_vec`.
pub fn stepLocalDecoder(
    session: *GenerationSession,
    lvl: usize,
    input_vec: []const f32,
    out_vec: []f32,
) Error!void {
    const cfg = session.modelConfig();
    try cachedTransformerStackForward(
        session.allocator,
        cfg,
        session.weights_ref.decoder(lvl),
        &session.dec_kv[lvl],
        input_vec,
        1,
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

        try cachedTransformerStackForward(
            allocator,
            cfg,
            encoder_w,
            &session.enc_kv[lvl],
            agg,
            num_full,
            enc_out,
        );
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

    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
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
            if (lvl == 0) {
                try ops.embedLookup(
                    session.open_tokens[0..open_len],
                    dec_emb_table,
                    cfg.vocab_size,
                    d_0_dec,
                    local_in[r_l * d_dec ..],
                );
            } else {
                @memcpy(
                    local_in[r_l * d_dec ..],
                    session.open_enc_states[lvl][0 .. open_len * d_dec],
                );
            }
        }

        try cachedTransformerStackForward(
            allocator,
            cfg,
            weights_ref.decoder(lvl),
            &session.dec_kv[lvl],
            local_in,
            local_len,
            local_out,
        );
        session.counters.decoder_local_steps[lvl] += @intCast(local_len);

        const last_vec = local_out[(local_len - 1) * d_dec .. local_len * d_dec];
        if (lvl > 0) {
            @memcpy(session.active_rec_state[lvl - 1], last_vec);
        } else {
            @memcpy(session.active_token_rec, last_vec);
            ops.lmHeadForward(last_vec, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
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
