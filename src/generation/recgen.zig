const std = @import("std");
const photon = @import("../photon/mod.zig");
const sampler_mod = @import("sampler.zig");
const session_mod = @import("session.zig");
const prefill_mod = @import("prefill.zig");

const ops = photon.ops;
const GenerationSession = session_mod.GenerationSession;
const GenerationMode = session_mod.GenerationMode;
const Error = session_mod.Error;

pub const RecGenWeights = session_mod.RecGenWeights;
pub const WeightsRef = session_mod.WeightsRef;
pub const SessionReleaseReport = session_mod.SessionReleaseReport;
pub const ReleaseReport = session_mod.ReleaseReport;

/// Quantified divergence metrics comparing a reference rollout (e.g. `.hier_gen` or `.hier_gen_meta`)
/// against a comparison rollout (e.g. `.rec_gen`) across `steps` generated tokens (PHOTON_SPEC §5.4).
pub const DriftMetrics = struct {
    steps: usize,
    max_logit_abs_diff: f32,
    mean_logit_abs_diff: f32,
    /// Mean `KL(softmax(ref_logits) || softmax(cmp_logits))` in nats.
    mean_kl_divergence: f64,
    /// Maximum per-step KL divergence in nats.
    max_kl_divergence: f64,
    /// Mean cosine similarity between active bottleneck reconstructions `X_hat^(L-1)`.
    mean_rec_cosine_similarity: f64,
    /// Minimum cosine similarity across rollout steps.
    min_rec_cosine_similarity: f64,
    /// Mean cosine distance `1.0 - cosine_similarity` (matches PHOTON_SPEC §7.1 `L_rec` formulation).
    mean_rec_cosine_distance: f64,
    /// Exact token agreement fraction (`matching_tokens / steps`).
    token_agreement_rate: f64,
    matching_tokens: usize,
    /// First 0-based step index where emitted tokens diverged (`null` if 100% identical).
    first_token_divergence_step: ?usize,
};

/// Numerically stable FP64 KL divergence `KL(softmax(p_logits) || softmax(q_logits))` in nats.
pub fn computeLogitKl(p_logits: []const f32, q_logits: []const f32) f64 {
    std.debug.assert(p_logits.len == q_logits.len and p_logits.len > 0);

    var max_p: f64 = -std.math.inf(f64);
    var max_q: f64 = -std.math.inf(f64);
    for (p_logits, q_logits) |pv, qv| {
        const pf: f64 = @floatCast(pv);
        const qf: f64 = @floatCast(qv);
        if (pf > max_p) max_p = pf;
        if (qf > max_q) max_q = qf;
    }

    var sum_exp_p: f64 = 0.0;
    var sum_exp_q: f64 = 0.0;
    for (p_logits, q_logits) |pv, qv| {
        sum_exp_p += @exp(@as(f64, @floatCast(pv)) - max_p);
        sum_exp_q += @exp(@as(f64, @floatCast(qv)) - max_q);
    }

    const lse_p = max_p + @log(sum_exp_p);
    const lse_q = max_q + @log(sum_exp_q);

    var kl: f64 = 0.0;
    for (p_logits, q_logits) |pv, qv| {
        const log_p = @as(f64, @floatCast(pv)) - lse_p;
        const log_q = @as(f64, @floatCast(qv)) - lse_q;
        const prob_p = @exp(log_p);
        kl += prob_p * (log_p - log_q);
    }
    return if (kl < 0.0) 0.0 else kl;
}

/// FP64 cosine similarity `dot(a, b) / max(||a||_2 * ||b||_2, 1e-8)` matching PHOTON_SPEC §7.1.
pub fn computeCosineSimilarity(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len and a.len > 0);
    var dot: f64 = 0.0;
    var norm_a_sq: f64 = 0.0;
    var norm_b_sq: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = @floatCast(av);
        const bf: f64 = @floatCast(bv);
        dot += af * bf;
        norm_a_sq += af * af;
        norm_b_sq += bf * bf;
    }
    const denom = @max(@sqrt(norm_a_sq) * @sqrt(norm_b_sq), 1e-8);
    return dot / denom;
}

/// Normative Sequential-Token `RecGen` single-token decode update (PHOTON_SPEC §5.3 Step 1).
/// - NEVER invokes `enc_embed`, `chunker[0..L-2]`, or `encoder[0..L-2]`!
/// - For `L >= 2`:
///   * Intra-chunk (`open_tokens_len < C_1`): advances ONLY local decoder `dec[0]`.
///   * Level-1 chunk boundary (`open_tokens_len == C_1`):
///     - Captures `active_rec_state[L - 2]` into `open_bottleneck` whenever `max_lvl >= L - 2`.
///     - If `max_lvl < L - 1`: advances `dec[max_lvl + 1]` hat-fed on `active_rec_state[max_lvl]`
///       and cascades top-down `max_lvl .. 0`.
///     - If `max_lvl == L - 1` (`open_bottleneck_len == C_L`): advances ONLY top-level `chunker[L - 1]`
///       and `encoder[L - 1]` using `enc_kv[L - 1]`, clears `open_bottleneck`, and cascades `L - 1 .. 0`.
/// - For `L == 1` (`d_0_enc == d_0_dec`):
///   * Level 1 is the top bottleneck level: appends `active_token_rec` (`X_hat^(0)`) to `open_bottleneck`
///     on every token; when `open_bottleneck_len == C_1`, advances `chunker[0]` + `encoder[0]`.
pub fn ingestTokenRecGen(session: *GenerationSession, tok: u32) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const num_levels = cfg.num_levels;
    const d_0_dec = cfg.d0Dec();

    if (session.effective_sparse_recall_k > 0) {
        try session.history_tokens.append(allocator, tok);
    }
    if (session.config.retain_encoder_for_multiturn and !session.lower_encoders_released) {
        try session.retained_tokens.append(allocator, tok);
    }

    session.open_tokens[session.open_tokens_len] = tok;
    session.open_tokens_len += 1;
    session.counters.tokens_ingested += 1;

    // Special case L == 1 (d_0_enc == d_0_dec): level 0 IS the top bottleneck level.
    if (num_levels == 1) {
        const c_top = cfg.chunk_sizes[0];
        const b_off = session.open_bottleneck_len * d_0_dec;
        @memcpy(session.open_bottleneck[b_off .. b_off + d_0_dec], session.active_token_rec);
        session.open_bottleneck_len += 1;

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
            if (session.open_tokens_len < c_top) return;
        } else if (session.open_tokens_len < c_top) {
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

        // Top-level chunk completed (`open_bottleneck_len == C_1`).
        try rolloverChunkRecGen(session);
        return;
    }

    // General L >= 2 RecGen schedule (PHOTON_SPEC §5.3 Step 1).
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
        // Case A: Intra-chunk token (`open_tokens_len < C_1`) — advances ONLY `dec[0]`.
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

    try rolloverChunkRecGen(session);
}

/// Executes the RecGen level-1 chunk rollover once `session.open_tokens_len == C_1`.
/// Shared by sequential `ingestTokenRecGen` and batched MTP speculative verification (ADR-0005).
pub fn rolloverChunkRecGen(session: *GenerationSession) Error!void {
    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const cfg = session.modelConfig();
    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();

    if (num_levels == 1) {
        const c_top = cfg.chunk_sizes[0];
        std.debug.assert(session.open_bottleneck_len == c_top);
        session.open_tokens_len = 0;

        const agg = try allocator.alloc(f32, d_model);
        defer allocator.free(agg);
        const x_new_top = try allocator.alloc(f32, d_model);
        defer allocator.free(x_new_top);

        try ops.chunkerForward(
            allocator,
            weights_ref.topChunker(),
            session.open_bottleneck[0 .. c_top * d_0_dec],
            1,
            c_top,
            d_0_dec,
            d_model,
            cfg.norm_eps,
            agg,
        );
        session.counters.chunker_invocations[0] += 1;
        session.counters.chunker_decode_invocations[0] += 1;

        const use_indexer = (session.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0);
        const want_top_probs = (session.effective_sparse_recall_k > 0 and !use_indexer);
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
            weights_ref.topEncoder(),
            &session.enc_kv[0],
            agg,
            1,
            x_new_top,
            if (want_top_probs) top_scores else null,
        );
        if (use_indexer) {
            try prefill_mod.updatePendingRecallBlocksFromIndexer(session, x_new_top, 1);
        } else if (want_top_probs) {
            prefill_mod.updatePendingRecallBlocks(session, top_scores, session.enc_kv[0].len);
        }
        session.counters.encoder_invocations[0] += 1;
        session.counters.enc_decode_invocations[0] += 1;
        session.counters.cache_updates[0] += 1;
        session.counters.recgen_bottleneck_updates += 1;
        session.counters.recordCoarseMoE(cfg, true);

        session.open_bottleneck_len = 0;
        @memcpy(session.active_rec_state[0], x_new_top);
        try prefill_mod.cascadeTopDownFrom(session, 0);
        return;
    }

    // Case B: Level-1 chunk boundary (`open_tokens_len == C_1`) — ZERO calls to lower encoders!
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

    // Single clean bottleneck capture rule for all L >= 2 (PHOTON_SPEC §5.3 Step 1):
    // Whenever a level-(L-1) chunk completes (`max_lvl >= L - 2`), capture `active_rec_state[L - 2]`.
    if (max_lvl >= top_lvl - 1) {
        const b_off = session.open_bottleneck_len * d_model;
        @memcpy(session.open_bottleneck[b_off .. b_off + d_model], session.active_rec_state[top_lvl - 1]);
        session.open_bottleneck_len += 1;
    }

    // Subcase B1: Intra-meta-context boundary (`max_lvl < L - 1`) — hat-fed top-down advance only.
    if (max_lvl < top_lvl) {
        const adv_lvl = max_lvl + 1;
        const adv_out = try allocator.alloc(f32, d_model);
        defer allocator.free(adv_out);
        try prefill_mod.stepLocalDecoder(session, adv_lvl, session.active_rec_state[max_lvl], adv_out);
        @memcpy(session.active_rec_state[max_lvl], adv_out);
        try prefill_mod.cascadeTopDownFrom(session, max_lvl);
        return;
    }

    // Subcase B2: Meta-context complete (`max_lvl == L - 1`, `open_bottleneck_len == C_L`).
    const c_top = cfg.chunk_sizes[top_lvl];
    std.debug.assert(session.open_bottleneck_len == c_top);

    const agg = try allocator.alloc(f32, d_model);
    defer allocator.free(agg);
    const x_new_top = try allocator.alloc(f32, d_model);
    defer allocator.free(x_new_top);

    try ops.chunkerForward(
        allocator,
        weights_ref.topChunker(),
        session.open_bottleneck[0 .. c_top * d_model],
        1,
        c_top,
        d_model,
        d_model,
        cfg.norm_eps,
        agg,
    );
    session.counters.chunker_invocations[top_lvl] += 1;
    session.counters.chunker_decode_invocations[top_lvl] += 1;

    const use_indexer = (session.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0);
    const want_top_probs = (session.effective_sparse_recall_k > 0 and !use_indexer);
    const top_scores: []f32 = if (want_top_probs)
        try allocator.alloc(f32, session.enc_kv[top_lvl].len + 1)
    else
        &.{};
    defer if (want_top_probs) allocator.free(top_scores);

    try prefill_mod.cachedEncoderStackForwardWithLastAvgProbs(
        allocator,
        cfg,
        weights_ref,
        top_lvl,
        weights_ref.topEncoder(),
        &session.enc_kv[top_lvl],
        agg,
        1,
        x_new_top,
        if (want_top_probs) top_scores else null,
    );
    if (use_indexer) {
        try prefill_mod.updatePendingRecallBlocksFromIndexer(session, x_new_top, 1);
    } else if (want_top_probs) {
        prefill_mod.updatePendingRecallBlocks(session, top_scores, session.enc_kv[top_lvl].len);
    }
    session.counters.encoder_invocations[top_lvl] += 1;
    session.counters.enc_decode_invocations[top_lvl] += 1;
    session.counters.cache_updates[top_lvl] += 1;
    session.counters.recgen_bottleneck_updates += 1;
    session.counters.recordCoarseMoE(cfg, true);

    session.open_bottleneck_len = 0;
    @memcpy(session.active_rec_state[top_lvl], x_new_top);
    try prefill_mod.cascadeTopDownFrom(session, top_lvl);
}

/// Explicit external prompt append for `.rec_gen` (PHOTON_SPEC §5.6 & §6.2):
/// - If lower encoder caches or weights were released: fails explicitly with `error.LowerEncodersReleased`.
/// - If lower encoders were explicitly retained (`retain_encoder_for_multiturn = true`):
///   performs a counted fallback re-encode over the accumulated token sequence and increments
///   `fallback_reencode_count` / `fallback_to_hiergen_count` with `.multiturn_append`.
pub fn appendTokensRecGen(session: *GenerationSession, tokens: []const u32) Error!void {
    if (session.lower_encoders_released or session.weights_ref.lowerEncodersReleased()) {
        return error.LowerEncodersReleased;
    }
    if (!session.config.retain_encoder_for_multiturn) {
        return error.LowerEncodersReleased;
    }
    if (tokens.len == 0) return;

    session.counters.fallback_reencode_count += 1;
    session.counters.fallback_to_hiergen_count += 1;
    session.counters.fallback_reason = .multiturn_append;
    session.counters.eos_hit = false;

    try session.retained_tokens.appendSlice(session.allocator, tokens);
    try prefill_mod.prefillCore(session, session.retained_tokens.items, true);
}

/// Compares two generation modes (e.g. `.hier_gen` vs `.rec_gen`, or `.hier_gen_meta` vs `.rec_gen`)
/// over a `steps`-token rollout from `prompt` under identical sampling configuration, returning
/// exact logit drift, KL divergence, bottleneck reconstruction cosine similarity, and token agreement.
pub fn measureRolloutDrift(
    allocator: std.mem.Allocator,
    weights: *const photon.PhotonWeights,
    prompt: []const u32,
    ref_mode: GenerationMode,
    cmp_mode: GenerationMode,
    steps: usize,
    sampling: sampler_mod.SamplingConfig,
) Error!DriftMetrics {
    const hiergen_mod = @import("hiergen.zig");

    const max_ctx = prompt.len + steps + 4;
    var ref_sess = try GenerationSession.init(allocator, weights, .{
        .mode = ref_mode,
        .max_context_tokens = max_ctx,
        .sampling = sampling,
    });
    defer ref_sess.deinit();

    var cmp_sess = try GenerationSession.init(allocator, weights, .{
        .mode = cmp_mode,
        .max_context_tokens = max_ctx,
        .sampling = sampling,
    });
    defer cmp_sess.deinit();

    try prefill_mod.prefill(&ref_sess, prompt);
    try prefill_mod.prefill(&cmp_sess, prompt);

    if (steps == 0) {
        return .{
            .steps = 0,
            .max_logit_abs_diff = 0.0,
            .mean_logit_abs_diff = 0.0,
            .mean_kl_divergence = 0.0,
            .max_kl_divergence = 0.0,
            .mean_rec_cosine_similarity = 1.0,
            .min_rec_cosine_similarity = 1.0,
            .mean_rec_cosine_distance = 0.0,
            .token_agreement_rate = 1.0,
            .matching_tokens = 0,
            .first_token_divergence_step = null,
        };
    }

    var max_abs_diff: f32 = 0.0;
    var sum_abs_diff: f64 = 0.0;
    var total_logit_elems: usize = 0;

    var sum_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;

    var sum_cos: f64 = 0.0;
    var min_cos: f64 = std.math.inf(f64);

    var matching: usize = 0;
    var first_div: ?usize = null;

    for (0..steps) |s| {
        const ref_logits = try ref_sess.nextLogits();
        const cmp_logits = try cmp_sess.nextLogits();

        for (ref_logits, cmp_logits) |rl, cl| {
            const d = @abs(rl - cl);
            if (d > max_abs_diff) max_abs_diff = d;
            sum_abs_diff += @as(f64, @floatCast(d));
        }
        total_logit_elems += ref_logits.len;

        const kl = computeLogitKl(ref_logits, cmp_logits);
        sum_kl += kl;
        if (kl > max_kl) max_kl = kl;

        const cos = computeCosineSimilarity(
            ref_sess.activeBottleneckReconstruction(),
            cmp_sess.activeBottleneckReconstruction(),
        );
        sum_cos += cos;
        if (cos < min_cos) min_cos = cos;

        const ref_step = try hiergen_mod.stepToken(&ref_sess);
        const cmp_step = try hiergen_mod.stepToken(&cmp_sess);

        if (ref_step.token == cmp_step.token) {
            matching += 1;
        } else if (first_div == null) {
            first_div = s;
        }
    }

    const steps_f: f64 = @floatFromInt(steps);
    const mean_cos = sum_cos / steps_f;

    return .{
        .steps = steps,
        .max_logit_abs_diff = max_abs_diff,
        .mean_logit_abs_diff = @floatCast(sum_abs_diff / @as(f64, @floatFromInt(total_logit_elems))),
        .mean_kl_divergence = sum_kl / steps_f,
        .max_kl_divergence = max_kl,
        .mean_rec_cosine_similarity = mean_cos,
        .min_rec_cosine_similarity = min_cos,
        .mean_rec_cosine_distance = 1.0 - mean_cos,
        .token_agreement_rate = @as(f64, @floatFromInt(matching)) / steps_f,
        .matching_tokens = matching,
        .first_token_divergence_step = first_div,
    };
}
