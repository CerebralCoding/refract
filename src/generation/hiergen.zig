const std = @import("std");
const photon = @import("../photon/mod.zig");
const sampler_mod = @import("sampler.zig");
const session_mod = @import("session.zig");
const prefill_mod = @import("prefill.zig");
const recgen_mod = @import("recgen.zig");

const ops = photon.ops;
const GenerationSession = session_mod.GenerationSession;
const Error = session_mod.Error;

const IngestPhase = enum {
    prefill,
    decode,
};

pub const StopReason = enum(u8) {
    max_tokens = 0,
    eos = 1,
    context_limit = 2,
    cancelled = 3,
};

pub const StepResult = struct {
    /// Sampled token ID.
    token: u32,
    /// True if `token == eos_token_id` and `!ignore_eos` (session halted cleanly without rollover).
    is_eos: bool,
    /// 0-based global token position of the emitted token.
    position: usize,
};

pub const GenerateOptions = struct {
    /// Maximum number of new tokens to emit.
    max_new_tokens: usize,
    /// When true, records the `[tokens.len, V]` pre-sample logits emitted before each token step
    /// for Convention-P cached-vs-uncached rollout parity verification.
    capture_pre_sample_logits: bool = false,
};

pub const GenerateResult = struct {
    allocator: std.mem.Allocator,
    /// Emitted token IDs (including terminating EOS if `stop_reason == .eos`).
    tokens: []u32,
    stop_reason: StopReason,
    /// Optional flattened `[tokens.len * V]` pre-sample logits captured before each sampled token.
    pre_sample_logits: ?[]f32,

    pub fn deinit(self: *GenerateResult) void {
        self.allocator.free(self.tokens);
        if (self.pre_sample_logits) |logits| {
            self.allocator.free(logits);
        }
    }
};

/// Normative Eager Teacher-Forced HierGen single-token ingestion (PHOTON_SPEC §5.2):
/// - Intra-chunk (`open_tokens_len < C_1`): advances ONLY local decoder `dec[0]` (zero encoder invocations!).
/// - Chunk boundary (`open_tokens_len == C_1`): cascades `chunker[l]` + `encoder[l]` bottom-up
///   strictly for levels whose chunk completes (`T_seen % C_{<=l} == 0`), then updates parent
///   local decoder / resets child local caches top-down.
fn ingestTokenEager(session: *GenerationSession, tok: u32, phase: IngestPhase) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const d_0_dec = cfg.d0Dec();

    if (session.effective_sparse_recall_k > 0) {
        try session.history_tokens.append(allocator, tok);
    }
    session.open_tokens[session.open_tokens_len] = tok;
    session.open_tokens_len += 1;
    session.counters.tokens_ingested += 1;

    // Split-region SWA (`W > 0`): every token (intra-chunk AND chunk boundary) steps `dec[0]` FIRST
    // against active `U_k` + persistent `swa_kv` ring, producing `active_token_rec` & `last_logits` for `t[p + 1]`.
    if (cfg.local_swa_window > 0) {
        const dec_emb_table = try weights_ref.decEmbed().asSliceConst(f32);
        const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

        const tok_emb = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(tok_emb);
        const dec_out = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(dec_out);

        try ops.embedLookup(&.{tok}, dec_emb_table, cfg.vocab_size, d_0_dec, tok_emb);
        try prefill_mod.stepSwaDec0Token(session, tok_emb, dec_out);
        @memcpy(session.active_token_rec, dec_out);
        ops.lmHeadForward(dec_out, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
        if (session.open_tokens_len < cfg.chunk_sizes[0]) return;
    } else if (session.open_tokens_len < cfg.chunk_sizes[0]) {
        // Case A: Intra-chunk token — zero encoder/chunker/converter invocations!
        const dec_emb_table = try weights_ref.decEmbed().asSliceConst(f32);
        const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

        const tok_emb = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(tok_emb);
        const dec_out = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(dec_out);

        try ops.embedLookup(&.{tok}, dec_emb_table, cfg.vocab_size, d_0_dec, tok_emb);
        try prefill_mod.stepLocalDecoder(session, 0, tok_emb, dec_out);
        @memcpy(session.active_token_rec, dec_out);
        ops.lmHeadForward(dec_out, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
        return;
    }

    // Case B: Level-1 chunk boundary (`open_tokens_len == C_1`) -> bottom-up cascade for completed chunks only.
    try rolloverChunkEager(session, phase);
}

fn rolloverChunkEager(session: *GenerationSession, phase: IngestPhase) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const num_levels = cfg.num_levels;
    const d_model = cfg.d_model;

    const agg = try allocator.alloc(f32, d_model);
    defer allocator.free(agg);
    const enc_vec = try allocator.alloc(f32, d_model);
    defer allocator.free(enc_vec);

    // Level 0 (1-based l = 1): embed `open_tokens[0..C_1]`, chunk, and advance `enc[0]`.
    {
        const c_0 = cfg.chunk_sizes[0];
        const enc_emb_table = try (try weights_ref.encEmbed()).asSliceConst(f32);
        const chunker_w = try weights_ref.chunker(0);
        const encoder_w = try weights_ref.encoder(0);
        const x0_chunk = try allocator.alloc(f32, c_0 * cfg.d_0_enc);
        defer allocator.free(x0_chunk);

        try ops.embedLookup(session.open_tokens[0..c_0], enc_emb_table, cfg.vocab_size, cfg.d_0_enc, x0_chunk);
        try ops.chunkerForward(
            allocator,
            chunker_w,
            x0_chunk,
            1,
            c_0,
            cfg.d_0_enc,
            d_model,
            cfg.norm_eps,
            agg,
        );
        session.counters.chunker_invocations[0] += 1;
        switch (phase) {
            .prefill => session.counters.chunker_prefill_invocations[0] += 1,
            .decode => session.counters.chunker_decode_invocations[0] += 1,
        }

        const use_indexer = (num_levels == 1 and session.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0);
        const want_top_probs = (num_levels == 1 and session.effective_sparse_recall_k > 0 and !use_indexer);
        const top_scores: []f32 = if (want_top_probs)
            try allocator.alloc(f32, session.enc_kv[0].len + 1)
        else
            &.{};
        defer if (want_top_probs) allocator.free(top_scores);

        try prefill_mod.cachedEncoderStackForwardWithLastAvgProbs(
            allocator,
            cfg,
            weights_ref,
            0,
            encoder_w,
            &session.enc_kv[0],
            agg,
            1,
            enc_vec,
            if (want_top_probs) top_scores else null,
        );
        if (use_indexer) {
            try prefill_mod.updatePendingRecallBlocksFromIndexer(session, enc_vec, 1);
        } else if (want_top_probs) {
            prefill_mod.updatePendingRecallBlocks(session, top_scores, session.enc_kv[0].len);
        }
        session.counters.encoder_invocations[0] += 1;
        switch (phase) {
            .prefill => session.counters.enc_prefill_invocations[0] += 1,
            .decode => session.counters.enc_decode_invocations[0] += 1,
        }
        if (num_levels == 1) {
            session.counters.recordCoarseMoE(cfg, phase == .decode);
        }
        session.counters.cache_updates[0] += 1;
        session.open_tokens_len = 0;
    }

    var max_lvl: usize = 0;
    if (num_levels > 1) {
        const dst_off = session.open_enc_counts[1] * d_model;
        @memcpy(session.open_enc_states[1][dst_off .. dst_off + d_model], enc_vec);
        session.open_enc_counts[1] += 1;

        var lvl: usize = 1;
        while (lvl < num_levels and session.open_enc_counts[lvl] == cfg.chunk_sizes[lvl]) : (lvl += 1) {
            max_lvl = lvl;
            const c_l = cfg.chunk_sizes[lvl];
            const chunker_w = try weights_ref.chunker(lvl);
            const encoder_w = try weights_ref.encoder(lvl);
            try ops.chunkerForward(
                allocator,
                chunker_w,
                session.open_enc_states[lvl][0 .. c_l * d_model],
                1,
                c_l,
                d_model,
                d_model,
                cfg.norm_eps,
                agg,
            );
            session.counters.chunker_invocations[lvl] += 1;
            switch (phase) {
                .prefill => session.counters.chunker_prefill_invocations[lvl] += 1,
                .decode => session.counters.chunker_decode_invocations[lvl] += 1,
            }

            const use_indexer = (lvl == num_levels - 1 and session.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0);
            const want_top_probs = (lvl == num_levels - 1 and session.effective_sparse_recall_k > 0 and !use_indexer);
            const top_scores: []f32 = if (want_top_probs)
                try allocator.alloc(f32, session.enc_kv[lvl].len + 1)
            else
                &.{};
            defer if (want_top_probs) allocator.free(top_scores);

            try prefill_mod.cachedEncoderStackForwardWithLastAvgProbs(
                allocator,
                cfg,
                weights_ref,
                lvl,
                encoder_w,
                &session.enc_kv[lvl],
                agg,
                1,
                enc_vec,
                if (want_top_probs) top_scores else null,
            );
            if (use_indexer) {
                try prefill_mod.updatePendingRecallBlocksFromIndexer(session, enc_vec, 1);
            } else if (want_top_probs) {
                prefill_mod.updatePendingRecallBlocks(session, top_scores, session.enc_kv[lvl].len);
            }
            session.counters.encoder_invocations[lvl] += 1;
            switch (phase) {
                .prefill => session.counters.enc_prefill_invocations[lvl] += 1,
                .decode => session.counters.enc_decode_invocations[lvl] += 1,
            }
            if (lvl == num_levels - 1) {
                session.counters.recordCoarseMoE(cfg, phase == .decode);
            }
            session.counters.cache_updates[lvl] += 1;
            session.open_enc_counts[lvl] = 0;

            if (lvl + 1 < num_levels) {
                const next_off = session.open_enc_counts[lvl + 1] * d_model;
                @memcpy(session.open_enc_states[lvl + 1][next_off .. next_off + d_model], enc_vec);
                session.open_enc_counts[lvl + 1] += 1;
            }
        }
    }

    // Top-down refresh:
    if (max_lvl == num_levels - 1) {
        // Full meta-context rollover: condition top level on newly completed `X_new^(L)`.
        @memcpy(session.active_rec_state[num_levels - 1], enc_vec);
        try prefill_mod.cascadeTopDownFrom(session, num_levels - 1);
    } else {
        // Advance parent local decoder `dec[max_lvl + 1]` by 1 teacher-forced step `X_new^(max_lvl + 1)`,
        // then recompute converters & reset bounded local caches for levels `max_lvl .. 0`.
        const adv_lvl = max_lvl + 1;
        const adv_out = try allocator.alloc(f32, d_model);
        defer allocator.free(adv_out);
        try prefill_mod.stepLocalDecoder(session, adv_lvl, enc_vec, adv_out);
        @memcpy(session.active_rec_state[max_lvl], adv_out);
        try prefill_mod.cascadeTopDownFrom(session, max_lvl);
    }
}

/// Optional Formal Appendix B.2 Def. B.2 Meta-Context HierGen single-token decode (PHOTON_SPEC §5.2):
/// - Intra-chunk: advances only `dec[0]`.
/// - Intra-meta-context chunk boundaries (`max_lvl < L - 1`): runs hat-fed top-down updates
///   without invoking bottom-up encoders, buffering tokens in `meta_pending_tokens`.
/// - Meta-context boundary (`T_seen % B == 0`): performs bottom-up encoding over the buffered
///   meta-context tokens across all levels `0 .. L - 1`, then refreshes top-down from `L - 1 .. 0`.
fn ingestTokenMeta(session: *GenerationSession, tok: u32) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const d_0_dec = cfg.d0Dec();

    if (session.effective_sparse_recall_k > 0) {
        try session.history_tokens.append(allocator, tok);
    }
    session.open_tokens[session.open_tokens_len] = tok;
    session.open_tokens_len += 1;
    session.meta_pending_tokens[session.meta_pending_len] = tok;
    session.meta_pending_len += 1;
    session.counters.tokens_ingested += 1;

    // Split-region SWA (`W > 0`): every token steps `dec[0]` FIRST against active `U_k` + `swa_kv` ring.
    if (cfg.local_swa_window > 0) {
        const dec_emb_table = try weights_ref.decEmbed().asSliceConst(f32);
        const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

        const tok_emb = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(tok_emb);
        const dec_out = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(dec_out);

        try ops.embedLookup(&.{tok}, dec_emb_table, cfg.vocab_size, d_0_dec, tok_emb);
        try prefill_mod.stepSwaDec0Token(session, tok_emb, dec_out);
        @memcpy(session.active_token_rec, dec_out);
        ops.lmHeadForward(dec_out, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
        if (session.open_tokens_len < cfg.chunk_sizes[0]) return;
    } else if (session.open_tokens_len < cfg.chunk_sizes[0]) {
        // Case A: Intra-chunk token.
        const dec_emb_table = try weights_ref.decEmbed().asSliceConst(f32);
        const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

        const tok_emb = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(tok_emb);
        const dec_out = try allocator.alloc(f32, d_0_dec);
        defer allocator.free(dec_out);

        try ops.embedLookup(&.{tok}, dec_emb_table, cfg.vocab_size, d_0_dec, tok_emb);
        try prefill_mod.stepLocalDecoder(session, 0, tok_emb, dec_out);
        @memcpy(session.active_token_rec, dec_out);
        ops.lmHeadForward(dec_out, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
        return;
    }

    // Level-1 chunk completed. Find highest level `max_lvl` whose boundary coincides with `tokens_ingested`.
    try rolloverChunkMeta(session);
}

fn rolloverChunkMeta(session: *GenerationSession) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const num_levels = cfg.num_levels;
    const d_model = cfg.d_model;

    session.open_tokens_len = 0;
    const total_ingested: usize = @intCast(session.counters.tokens_ingested);
    var max_lvl: usize = 0;
    for (1..num_levels) |lvl| {
        if (total_ingested % session.cum_strides[lvl + 1] == 0) {
            max_lvl = lvl;
        } else {
            break;
        }
    }

    // Case B1: Intra-meta-context boundary (`max_lvl < L - 1`): hat-fed top-down advance, zero encoder calls!
    if (max_lvl < num_levels - 1) {
        const adv_lvl = max_lvl + 1;
        const adv_out = try allocator.alloc(f32, d_model);
        defer allocator.free(adv_out);
        // Feed active decoder reconstruction `X_hat^(max_lvl + 1)` back into `dec[adv_lvl]`.
        try prefill_mod.stepLocalDecoder(session, adv_lvl, session.active_rec_state[max_lvl], adv_out);
        @memcpy(session.active_rec_state[max_lvl], adv_out);
        try prefill_mod.cascadeTopDownFrom(session, max_lvl);
        return;
    }

    // Case B2: Meta-context boundary (`max_lvl == L - 1`): bottom-up re-encode buffered meta-context tokens.
    const enc_emb_table = try (try weights_ref.encEmbed()).asSliceConst(f32);
    const pending_n = session.meta_pending_len;
    std.debug.assert(pending_n > 0 and pending_n % cfg.chunk_sizes[0] == 0);

    var prev_buf = try allocator.alloc(f32, pending_n * cfg.d_0_enc);
    defer allocator.free(prev_buf);
    var prev_count: usize = pending_n;
    try ops.embedLookup(session.meta_pending_tokens[0..pending_n], enc_emb_table, cfg.vocab_size, cfg.d_0_enc, prev_buf);

    for (0..num_levels) |lvl| {
        const c_l = cfg.chunk_sizes[lvl];
        const in_dim = cfg.chunkerInputDim(lvl);
        const chunker_w = try weights_ref.chunker(lvl);
        const encoder_w = try weights_ref.encoder(lvl);

        // Combine any prompt-prefilled partial encoder states at `lvl >= 1` with newly produced `prev_buf`.
        const open_cnt = if (lvl == 0) 0 else session.open_enc_counts[lvl];
        const combined_cnt = open_cnt + prev_count;
        std.debug.assert(combined_cnt > 0 and combined_cnt % c_l == 0);
        const num_chunks = combined_cnt / c_l;

        const combined_in = if (open_cnt == 0)
            prev_buf
        else blk: {
            const buf = try allocator.alloc(f32, combined_cnt * in_dim);
            @memcpy(buf[0 .. open_cnt * in_dim], session.open_enc_states[lvl][0 .. open_cnt * in_dim]);
            @memcpy(buf[open_cnt * in_dim ..], prev_buf);
            break :blk buf;
        };
        defer if (open_cnt > 0) allocator.free(combined_in);
        if (lvl > 0) session.open_enc_counts[lvl] = 0;

        const agg = try allocator.alloc(f32, num_chunks * d_model);
        defer allocator.free(agg);

        try ops.chunkerForward(
            allocator,
            chunker_w,
            combined_in,
            num_chunks,
            c_l,
            in_dim,
            d_model,
            cfg.norm_eps,
            agg,
        );
        session.counters.chunker_invocations[lvl] += @intCast(num_chunks);
        session.counters.chunker_decode_invocations[lvl] += @intCast(num_chunks);

        const next_buf = try allocator.alloc(f32, num_chunks * d_model);
        errdefer allocator.free(next_buf);

        const use_indexer = (lvl == num_levels - 1 and session.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0);
        const want_top_probs = (lvl == num_levels - 1 and session.effective_sparse_recall_k > 0 and !use_indexer);
        const top_scores: []f32 = if (want_top_probs)
            try allocator.alloc(f32, num_chunks * (session.enc_kv[lvl].len + num_chunks))
        else
            &.{};
        defer if (want_top_probs) allocator.free(top_scores);

        try prefill_mod.cachedEncoderStackForwardWithLastAvgProbs(
            allocator,
            cfg,
            weights_ref,
            lvl,
            encoder_w,
            &session.enc_kv[lvl],
            agg,
            num_chunks,
            next_buf,
            if (want_top_probs) top_scores else null,
        );
        if (use_indexer) {
            try prefill_mod.updatePendingRecallBlocksFromIndexer(session, next_buf, num_chunks);
        } else if (want_top_probs) {
            const total_len = session.enc_kv[lvl].len;
            const last_row = top_scores[(num_chunks - 1) * total_len .. num_chunks * total_len];
            prefill_mod.updatePendingRecallBlocks(session, last_row, total_len);
        }
        session.counters.encoder_invocations[lvl] += @intCast(num_chunks);
        session.counters.enc_decode_invocations[lvl] += @intCast(num_chunks);
        session.counters.cache_updates[lvl] += @intCast(num_chunks);
        if (lvl == num_levels - 1) {
            session.counters.recordCoarseMoE(cfg, true);
        }

        allocator.free(prev_buf);
        prev_buf = next_buf;
        prev_count = num_chunks;
    }

    std.debug.assert(prev_count == 1);
    session.meta_pending_len = 0;
    @memcpy(session.active_rec_state[num_levels - 1], prev_buf[0..d_model]);
    try prefill_mod.cascadeTopDownFrom(session, num_levels - 1);
}

/// Incrementally appends `tokens` into an active session without sampling (PHOTON_SPEC §6.2).
/// - `.hier_gen`: matches single-shot `prefill(concat(prompt_A, prompt_B))` bit-for-bit.
/// - `.rec_gen`: fails explicitly with `error.LowerEncodersReleased` if lower encoders were released,
///   or performs an explicit counted fallback re-encode when `retain_encoder_for_multiturn == true`.
pub fn appendTokens(session: *GenerationSession, tokens: []const u32) Error!void {
    if (session.cancelled) return error.Cancelled;

    const cfg = session.modelConfig();
    const cur_len: usize = @intCast(session.counters.tokens_ingested);
    const new_total = std.math.add(usize, cur_len, tokens.len) catch return error.ContextLengthExceeded;
    if (new_total > session.config.max_context_tokens) {
        return error.ContextLengthExceeded;
    }

    for (tokens) |tok| {
        if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
    }

    if (!session.is_prefilled) {
        return prefill_mod.prefill(session, tokens);
    }

    if (session.config.mode == .rec_gen) {
        return recgen_mod.appendTokensRecGen(session, tokens);
    }

    if (tokens.len == 0) return;

    if (session.config.mode == .hier_gen_meta and session.meta_pending_len > session.open_tokens_len) {
        // Deferred hat-fed chunks exist in mid-meta-context; not eligible for silent eager splice.
        return error.UnsupportedMode;
    }

    session.counters.eos_hit = false;
    for (tokens) |tok| {
        try ingestTokenEager(session, tok, .prefill);
        session.counters.tokens_prefilled += 1;
        if (session.config.mode == .hier_gen_meta) {
            if (session.open_tokens_len > 0) {
                @memcpy(
                    session.meta_pending_tokens[0..session.open_tokens_len],
                    session.open_tokens[0..session.open_tokens_len],
                );
            }
            session.meta_pending_len = session.open_tokens_len;
        }
    }
}

/// Executes a single autoregressive decode step from `session.last_logits`:
/// 1. Samples `token` using `session.sampler`.
/// 2. If `token == eos_token_id` and `!ignore_eos`, sets `eos_hit = true` and halts cleanly
///    mid-chunk without triggering rollovers or modifying KV caches.
/// 3. Otherwise ingests `token` according to `session.config.mode` and updates `session.last_logits`.
pub fn stepToken(session: *GenerationSession) Error!StepResult {
    if (session.cancelled) return error.Cancelled;
    if (!session.is_prefilled) return error.SessionNotPrefilled;
    if (session.counters.eos_hit) return error.AlreadyStoppedAtEos;
    if (session.counters.tokens_ingested >= session.config.max_context_tokens) {
        return error.ContextLengthExceeded;
    }

    const tok = try session.sampler.sample(session.allocator, session.last_logits);
    const pos: usize = @intCast(session.counters.tokens_ingested);
    session.counters.tokens_emitted += 1;

    const is_eos = (!session.config.ignore_eos) and
        (if (session.config.eos_token_id) |eos| tok == eos else false);

    if (is_eos) {
        session.counters.eos_hit = true;
        return .{
            .token = tok,
            .is_eos = true,
            .position = pos,
        };
    }

    switch (session.config.mode) {
        .hier_gen => try ingestTokenEager(session, tok, .decode),
        .hier_gen_meta => try ingestTokenMeta(session, tok),
        .rec_gen => try recgen_mod.ingestTokenRecGen(session, tok),
    }

    return .{
        .token = tok,
        .is_eos = false,
        .position = pos,
    };
}

/// Runs a single lossless parallel MTP speculative draft + verify step on CPU (ADR-0005).
/// Guarantees 100% bit-identical greedy token emission and pre-sample logits to 1-token `stepToken`.
fn generateMtpLoop(
    allocator: std.mem.Allocator,
    session: *GenerationSession,
    options: GenerateOptions,
    emitted: *std.ArrayList(u32),
    captured_logits: *std.ArrayList(f32),
) Error!StopReason {
    const cfg = session.modelConfig();
    const d = cfg.d0Dec();
    const vocab_size = cfg.vocab_size;
    const c_1 = cfg.chunk_sizes[0];
    const k_heads: usize = @intCast(cfg.mtp_num_heads);
    const max_verify: usize = 1 + k_heads;

    const dec_emb_table = try session.weights_ref.decEmbed().asSliceConst(f32);
    const lm_head_w = try session.weights_ref.lmHead().asSliceConst(f32);
    const final_norm_w = try session.weights_ref.decoder(0).final_norm.asSliceConst(f32);

    const z_buf = try allocator.alloc(f32, 2 * d);
    defer allocator.free(z_buf);
    const delta_buf = try allocator.alloc(f32, d);
    defer allocator.free(delta_buf);
    const pre_norm_buf = try allocator.alloc(f32, d);
    defer allocator.free(pre_norm_buf);
    const draft_h = try allocator.alloc(f32, k_heads * d);
    defer allocator.free(draft_h);
    const draft_logits = try allocator.alloc(f32, k_heads * vocab_size);
    defer allocator.free(draft_logits);
    const h_base_saved = try allocator.alloc(f32, d);
    defer allocator.free(h_base_saved);

    const verify_tokens = try allocator.alloc(u32, max_verify);
    defer allocator.free(verify_tokens);
    const verify_embs = try allocator.alloc(f32, max_verify * d);
    defer allocator.free(verify_embs);
    const verify_h = try allocator.alloc(f32, max_verify * d);
    defer allocator.free(verify_h);
    const verify_logits = try allocator.alloc(f32, max_verify * vocab_size);
    defer allocator.free(verify_logits);

    while (emitted.items.len < options.max_new_tokens) {
        if (session.cancelled) return .cancelled;
        if (session.counters.eos_hit) return .eos;
        const cur_ingested: usize = @intCast(session.counters.tokens_ingested);
        if (cur_ingested >= session.config.max_context_tokens) return .context_limit;

        const rem_new = options.max_new_tokens - emitted.items.len;
        const rem_ctx = session.config.max_context_tokens - cur_ingested;
        const max_extra_budget = @min(rem_new - 1, rem_ctx - 1);

        const max_extra_chunk: usize = if (cfg.local_swa_window > 0) blk: {
            const rem_chunk = c_1 - session.open_tokens_len;
            break :blk if (rem_chunk > 1) rem_chunk - 1 else 0;
        } else blk: {
            // Canonical local decoder capacity is `R_1 + C_1 - 1`; never cross rollover boundary.
            const free_slots = (c_1 - 1) - session.open_tokens_len;
            break :blk if (free_slots >= 2) free_slots - 1 else 0;
        };

        const n_draft = @min(k_heads, @min(max_extra_budget, max_extra_chunk));
        if (n_draft == 0) {
            if (options.capture_pre_sample_logits) {
                try captured_logits.appendSlice(allocator, session.last_logits);
            }
            const step = try stepToken(session);
            try emitted.append(allocator, step.token);
            session.counters.mtp_verify_steps += 1;
            if (step.is_eos) return .eos;
            continue;
        }

        // Sample base token `tok_curr` from `session.last_logits` (exact lowest-ID greedy).
        if (options.capture_pre_sample_logits) {
            try captured_logits.appendSlice(allocator, session.last_logits);
        }
        const tok_curr = try sampler_mod.sampleGreedy(session.last_logits);
        session.counters.tokens_emitted += 1;
        try emitted.append(allocator, tok_curr);

        const is_curr_eos = (!session.config.ignore_eos) and
            (if (session.config.eos_token_id) |eos| tok_curr == eos else false);
        if (is_curr_eos) {
            session.counters.eos_hit = true;
            session.counters.mtp_verify_steps += 1;
            return .eos;
        }

        // Stage A: 1-pass batched parallel draft (`M = n_draft`) conditioned on `(h_base, U_k^(1)[0])`.
        @memcpy(h_base_saved, session.active_token_rec);
        @memcpy(z_buf[0..d], h_base_saved);
        @memcpy(z_buf[d .. 2 * d], session.active_conv_prefix[0][0..d]);

        for (0..n_draft) |hi| {
            const proj_w = try session.weights_ref.mtpHeadProj(hi).asSliceConst(f32);
            ops.linear(z_buf, proj_w, null, 1, 2 * d, d, delta_buf);
            for (0..d) |di| pre_norm_buf[di] = h_base_saved[di] + delta_buf[di];
            ops.rmsNormVec(pre_norm_buf, final_norm_w, cfg.norm_eps, draft_h[hi * d .. (hi + 1) * d]);
        }

        ops.lmHeadForward(
            draft_h[0 .. n_draft * d],
            lm_head_w,
            n_draft,
            d,
            vocab_size,
            draft_logits[0 .. n_draft * vocab_size],
        );

        verify_tokens[0] = tok_curr;
        for (0..n_draft) |hi| {
            verify_tokens[1 + hi] = try sampler_mod.sampleGreedy(draft_logits[hi * vocab_size .. (hi + 1) * vocab_size]);
        }

        // Stage B: 1-pass batched verify (`M = 1 + n_draft`) through `dec[1]` + `lm_head`.
        const m_verify = 1 + n_draft;
        try ops.embedLookup(verify_tokens[0..m_verify], dec_emb_table, vocab_size, d, verify_embs[0 .. m_verify * d]);

        const prev_swa_written = session.swa_tokens_written;
        const prev_dec0_len = session.dec_kv[0].len;

        if (cfg.local_swa_window > 0) {
            try prefill_mod.stepSwaDec0TokensBatch(
                session,
                verify_embs[0 .. m_verify * d],
                m_verify,
                verify_h[0 .. m_verify * d],
            );
        } else {
            try prefill_mod.cachedTransformerStackForward(
                allocator,
                cfg,
                session.weights_ref.decoder(0),
                &session.dec_kv[0],
                verify_embs[0 .. m_verify * d],
                m_verify,
                verify_h[0 .. m_verify * d],
            );
        }

        ops.lmHeadForward(
            verify_h[0 .. m_verify * d],
            lm_head_w,
            m_verify,
            d,
            vocab_size,
            verify_logits[0 .. m_verify * vocab_size],
        );

        // Stage C: Exact lossless acceptance & rollback.
        // Always commit `tok_curr` (index 0), then accept longest matching prefix of non-EOS draft tokens.
        session.counters.mtp_verify_steps += 1;
        session.counters.mtp_draft_tokens += @intCast(n_draft);
        for (0..n_draft) |hi| session.counters.mtp_head_drafts[hi] += 1;

        var n_accepted: usize = 0;
        for (0..n_draft) |j| {
            const v_logits = verify_logits[j * vocab_size .. (j + 1) * vocab_size];
            const v_tok = try sampler_mod.sampleGreedy(v_logits);
            const is_v_eos = (!session.config.ignore_eos) and
                (if (session.config.eos_token_id) |eos| v_tok == eos else false);
            if (v_tok == verify_tokens[1 + j] and !is_v_eos) {
                if (options.capture_pre_sample_logits) {
                    try captured_logits.appendSlice(allocator, v_logits);
                }
                session.counters.tokens_emitted += 1;
                try emitted.append(allocator, v_tok);
                session.counters.mtp_head_accepted[j] += 1;
                n_accepted += 1;
            } else {
                break;
            }
        }
        session.counters.mtp_accepted_tokens += @intCast(n_accepted);

        const n_ingested = 1 + n_accepted;
        const last_idx = n_ingested - 1;

        // Commit exact accepted tokens into session tracking buffers.
        for (0..n_ingested) |i| {
            const tok = verify_tokens[i];
            if (session.effective_sparse_recall_k > 0) {
                try session.history_tokens.append(allocator, tok);
            }
            if (session.config.mode == .rec_gen and session.config.retain_encoder_for_multiturn and !session.lower_encoders_released) {
                try session.retained_tokens.append(allocator, tok);
            }
            if (session.config.mode == .rec_gen and cfg.num_levels == 1) {
                const b_off = session.open_bottleneck_len * d;
                const pre_rec = if (i == 0) h_base_saved else verify_h[(i - 1) * d .. i * d];
                @memcpy(session.open_bottleneck[b_off .. b_off + d], pre_rec);
                session.open_bottleneck_len += 1;
            }
            session.open_tokens[session.open_tokens_len] = tok;
            session.open_tokens_len += 1;
            if (session.config.mode == .hier_gen_meta) {
                session.meta_pending_tokens[session.meta_pending_len] = tok;
                session.meta_pending_len += 1;
            }
            session.counters.tokens_ingested += 1;
        }

        // Exact KV / SWA cursor commit & rollback of any rejected draft slots.
        if (cfg.local_swa_window > 0) {
            session.swa_tokens_written = prev_swa_written + n_ingested;
            session.swa_kv.?.len = @min(session.swa_tokens_written, @as(usize, cfg.local_swa_window) + 1);
        } else {
            session.dec_kv[0].len = prev_dec0_len + n_ingested;
        }
        session.counters.decoder_local_steps[0] += @intCast(n_ingested);

        // Commit exact post-step hidden state and next-token logits.
        @memcpy(session.active_token_rec, verify_h[last_idx * d .. (last_idx + 1) * d]);
        @memcpy(session.last_logits, verify_logits[last_idx * vocab_size .. (last_idx + 1) * vocab_size]);

        // Advance chunk rollover at the exact accepted boundary (only reachable in W > 0 when chunk filled).
        if (session.open_tokens_len == c_1) {
            switch (session.config.mode) {
                .hier_gen => try rolloverChunkEager(session, .decode),
                .hier_gen_meta => try rolloverChunkMeta(session),
                .rec_gen => try recgen_mod.rolloverChunkRecGen(session),
            }
        }
    }

    return .max_tokens;
}

/// Runs multi-step autoregressive generation up to `options.max_new_tokens`, stopping cleanly
/// on EOS, context limit (`max_context_tokens`), or cancellation.
pub fn generate(
    allocator: std.mem.Allocator,
    session: *GenerationSession,
    options: GenerateOptions,
) Error!GenerateResult {
    if (session.cancelled) return error.Cancelled;
    if (!session.is_prefilled) return error.SessionNotPrefilled;

    const cfg = session.modelConfig();
    const vocab_size = cfg.vocab_size;

    var emitted: std.ArrayList(u32) = .empty;
    errdefer emitted.deinit(allocator);
    try emitted.ensureTotalCapacity(allocator, options.max_new_tokens);

    var captured_logits: std.ArrayList(f32) = .empty;
    errdefer captured_logits.deinit(allocator);
    if (options.capture_pre_sample_logits) {
        try captured_logits.ensureTotalCapacity(allocator, options.max_new_tokens * vocab_size);
    }

    var stop_reason: StopReason = .max_tokens;
    const use_mtp = cfg.mtp_num_heads > 0 and
        session.config.enable_mtp and
        session.config.sampling.mode == .greedy;

    if (use_mtp) {
        stop_reason = try generateMtpLoop(allocator, session, options, &emitted, &captured_logits);
    } else {
        for (0..options.max_new_tokens) |_| {
            if (session.cancelled) {
                stop_reason = .cancelled;
                break;
            }
            if (session.counters.eos_hit) {
                stop_reason = .eos;
                break;
            }
            if (session.counters.tokens_ingested >= session.config.max_context_tokens) {
                stop_reason = .context_limit;
                break;
            }

            if (options.capture_pre_sample_logits) {
                try captured_logits.appendSlice(allocator, session.last_logits);
            }

            const step = try stepToken(session);
            try emitted.append(allocator, step.token);
            if (step.is_eos) {
                stop_reason = .eos;
                break;
            }
        }
    }

    const tokens_owned = try emitted.toOwnedSlice(allocator);
    errdefer allocator.free(tokens_owned);

    const logits_owned: ?[]f32 = if (options.capture_pre_sample_logits)
        try captured_logits.toOwnedSlice(allocator)
    else
        null;

    return .{
        .allocator = allocator,
        .tokens = tokens_owned,
        .stop_reason = stop_reason,
        .pre_sample_logits = logits_owned,
    };
}
