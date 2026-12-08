const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const model = refract.model;
const reference = refract.reference;
const gen = refract.generation;
const training = refract.training;
const autograd = training.autograd;
const baseline = training.baseline;
const corpus = training.corpus;

const GradCheckStats = struct {
    checked: usize,
    max_abs_err: f64,
    max_rel_err: f64,
};

fn checkFiniteDiffError(analytical: f32, numerical: f64) struct { abs_err: f64, rel_err: f64, ok: bool } {
    const a: f64 = @floatCast(analytical);
    const abs_err = @abs(a - numerical);
    const denom = @max(@abs(a), @abs(numerical));
    const rel_err = if (denom > 1e-4) abs_err / denom else 0.0;
    const ok = (abs_err <= 1e-3) or (rel_err <= 1e-2);
    return .{ .abs_err = abs_err, .rel_err = rel_err, .ok = ok };
}

fn checkPhotonFiniteDiff(
    allocator: std.mem.Allocator,
    cfg: photon.PhotonConfig,
    seed: u64,
    tokens: []const u32,
    loss_cfg: photon.LossConfig,
) !GradCheckStats {
    var weights = try reference.initSyntheticWeights(allocator, cfg, seed);
    defer weights.deinit();
    var grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer grads.deinit();

    const pairs = try autograd.collectPhotonParamGrads(allocator, &weights, &grads);
    defer allocator.free(pairs);

    const bwd_loss = try autograd.photonForwardBackward(allocator, &weights, &grads, tokens, null, loss_cfg, 1.0);
    const ref_loss = try photon.loss.computeLoss(allocator, &weights, tokens, null, loss_cfg);

    // Verify autograd forward matches G1 reference oracle strictly.
    try testing.expectApproxEqAbs(ref_loss.token_nll, bwd_loss.token_nll, 1e-5);
    try testing.expectApproxEqAbs(ref_loss.rec_loss, bwd_loss.rec_loss, 1e-5);
    try testing.expectApproxEqAbs(ref_loss.total_loss, bwd_loss.total_loss, 1e-5);
    try testing.expectApproxEqAbs(ref_loss.perplexity, bwd_loss.perplexity, 1e-4);

    const eps: f32 = 1e-3;
    var stats = GradCheckStats{ .checked = 0, .max_abs_err = 0.0, .max_rel_err = 0.0 };

    // Deterministically check multiple indices in EVERY tensor slice.
    for (pairs, 0..) |pair, t_idx| {
        const len = pair.param.len;
        if (len == 0) continue;
        const probes = [_]usize{
            0,
            (t_idx * 7 + 1) % len,
            len / 2,
            len - 1,
        };
        var prev_idx: ?usize = null;
        for (probes) |idx| {
            if (prev_idx != null and prev_idx.? == idx) continue;
            prev_idx = idx;

            const orig = pair.param[idx];

            pair.param[idx] = orig + eps;
            const l_plus = try photon.loss.computeLoss(allocator, &weights, tokens, null, loss_cfg);

            pair.param[idx] = orig - eps;
            const l_minus = try photon.loss.computeLoss(allocator, &weights, tokens, null, loss_cfg);

            pair.param[idx] = orig;

            const num_grad: f64 = (@as(f64, @floatCast(l_plus.total_loss)) - @as(f64, @floatCast(l_minus.total_loss))) / (2.0 * @as(f64, @floatCast(eps)));
            const chk = checkFiniteDiffError(pair.grad[idx], num_grad);

            if (chk.abs_err > stats.max_abs_err) stats.max_abs_err = chk.abs_err;
            if (chk.rel_err > stats.max_rel_err) stats.max_rel_err = chk.rel_err;
            stats.checked += 1;

            if (!chk.ok) {
                std.debug.print(
                    "PHOTON grad mismatch in {s}[{d}]: analytical={e:.6} numerical={e:.6} abs={e:.3} rel={e:.3}\n",
                    .{ pair.name, idx, pair.grad[idx], num_grad, chk.abs_err, chk.rel_err },
                );
                return error.TestExpectedApproxEqAbs;
            }
        }
    }

    return stats;
}

test "G5-GRAD-PHOTON-ALPHA0: central finite-difference gradient check for L=2 PHOTON (alpha=0.0, GQA, FM-03 non-zero F^(L) grad)" {
    const allocator = testing.allocator;
    const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 12,
        .d_0_enc = 4,
        .d_model = 8,
        .d_ff = 16,
        .n_heads = 2,
        .n_kv_heads = 1, // Exercise GQA backward path as well as MHA
        .head_dim = 4,
        .n_layers = 1,
        .chunker_type = .rmsnorm_linear,
    });
    const tokens = [_]u32{ 1, 5, 3, 9, 2, 7, 4, 10 };

    const stats = try checkPhotonFiniteDiff(
        allocator,
        cfg,
        50101,
        &tokens,
        .{ .alpha = 0.0, .stop_grad_target = false },
    );
    try testing.expect(stats.checked >= 100);
    try testing.expect(stats.max_abs_err <= 1e-3);

    // Explicitly verify FM-03: top-level encoder F^(L) MUST receive strictly non-zero gradient even at alpha=0.0!
    var weights = try reference.initSyntheticWeights(allocator, cfg, 50101);
    defer weights.deinit();
    var grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer grads.deinit();
    _ = try autograd.photonForwardBackward(allocator, &weights, &grads, &tokens, null, .{ .alpha = 0.0 }, 1.0);

    const top_enc_grad_norm = try autograd.stackGradNormL2(&grads.levels[1].encoder);
    try testing.expect(top_enc_grad_norm > 1e-4);
    if (std.c.getenv("REFRACT_GRAD_STATS") != null) {
        std.debug.print(
            "[G5-GRAD-PHOTON-ALPHA0] checked={d} max_abs_err={e:.3} max_rel_err={e:.3} top_enc_grad_l2={e:.3}\n",
            .{ stats.checked, stats.max_abs_err, stats.max_rel_err, top_enc_grad_norm },
        );
    }
}

test "G5-GRAD-PHOTON-ALPHA025: central finite-difference gradient check for L=2 PHOTON (alpha=0.25 joint & stop-grad target, plus pos_linear & linear chunkers)" {
    const allocator = testing.allocator;
    const tokens = [_]u32{ 2, 6, 1, 8, 11, 3, 5, 4 };

    // 1. Joint gradient flow (`stop_grad_target = false`) across all 3 learned chunker variants.
    const chunker_variants = [_]photon.ChunkerType{ .rmsnorm_linear, .pos_linear, .linear };
    for (chunker_variants, 0..) |ct, idx| {
        const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 12,
            .d_0_enc = 4,
            .d_model = 8,
            .d_ff = 16,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 4,
            .n_layers = 1,
            .chunker_type = ct,
        });
        const stats = try checkPhotonFiniteDiff(
            allocator,
            cfg,
            50200 + idx,
            &tokens,
            .{ .alpha = 0.25, .stop_grad_target = false },
        );
        try testing.expect(stats.checked >= 90);
        try testing.expect(stats.max_abs_err <= 1e-3);
        if (std.c.getenv("REFRACT_GRAD_STATS") != null) {
            std.debug.print(
                "[G5-GRAD-PHOTON-ALPHA025-{s}] checked={d} max_abs_err={e:.3} max_rel_err={e:.3}\n",
                .{ @tagName(ct), stats.checked, stats.max_abs_err, stats.max_rel_err },
            );
        }
    }

    // 2. Verify `stop_grad_target = true` matches exact derivative holding encoder target `X^(1)` fixed!
    const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 12,
        .d_0_enc = 4,
        .d_model = 8,
        .d_ff = 16,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 4,
        .n_layers = 1,
        .chunker_type = .rmsnorm_linear,
    });
    var weights = try reference.initSyntheticWeights(allocator, cfg, 50299);
    defer weights.deinit();
    var grads_sg = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer grads_sg.deinit();

    const loss_cfg_sg = photon.LossConfig{ .alpha = 0.25, .stop_grad_target = true };
    _ = try autograd.photonForwardBackward(allocator, &weights, &grads_sg, &tokens, null, loss_cfg_sg, 1.0);

    // Capture fixed encoder target X^(1) at base weights.
    var base_fwd = try photon.forward.forward(allocator, &weights, &tokens, .{ .capture_trace = true });
    defer base_fwd.deinit();
    const fixed_x1 = try allocator.dupe(f32, try base_fwd.trace.?.levels[0].enc_states.asSliceConst(f32));
    defer allocator.free(fixed_x1);

    const pairs = try autograd.collectPhotonParamGrads(allocator, &weights, &grads_sg);
    defer allocator.free(pairs);

    const eps: f32 = 1e-3;
    for (pairs) |pair| {
        if (pair.param.len == 0) continue;
        const idx = pair.param.len / 2;
        const orig = pair.param[idx];

        // Helper evaluating L_token(theta) + 0.25 * L_rec(X_hat^(1)(theta), fixed_x1)
        const evalFixedTarget = struct {
            fn eval(alloc: std.mem.Allocator, w: *const photon.PhotonWeights, toks: []const u32, fx1: []const f32) !f64 {
                var out = try photon.forward.forward(alloc, w, toks, .{ .capture_trace = true });
                defer out.deinit();
                const l0 = try photon.loss.computeLossFromOutput(&w.config, &out, toks, null, .{ .alpha = 0.0 });
                const pred_all = try out.trace.?.levels[1].dec_reconstructions.asSliceConst(f32);
                const d = w.config.d_model;
                const n_units = toks.len / w.config.chunk_sizes[0];
                var dsum: f64 = 0.0;
                for (0..n_units) |k| {
                    dsum += @as(f64, @floatCast(photon.loss.cosineDistance(
                        pred_all[k * d ..][0..d],
                        fx1[k * d ..][0..d],
                        1e-8,
                    )));
                }
                return @as(f64, @floatCast(l0.token_nll)) + 0.25 * (dsum / @as(f64, @floatFromInt(n_units)));
            }
        }.eval;

        pair.param[idx] = orig + eps;
        const lp = try evalFixedTarget(allocator, &weights, &tokens, fixed_x1);
        pair.param[idx] = orig - eps;
        const lm = try evalFixedTarget(allocator, &weights, &tokens, fixed_x1);
        pair.param[idx] = orig;

        const num_grad = (lp - lm) / (2.0 * @as(f64, @floatCast(eps)));
        const chk = checkFiniteDiffError(pair.grad[idx], num_grad);
        try testing.expect(chk.ok);
    }
}

test "G5-GRAD-VANILLA: central finite-difference gradient check for matched Vanilla Transformer" {
    const allocator = testing.allocator;
    const cfg = baseline.VanillaConfig{
        .vocab_size = 12,
        .d_model = 8,
        .d_ff = 16,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
        .n_layers = 2,
    };
    const tokens = [_]u32{ 3, 1, 7, 4, 11, 2, 9, 5 };

    var weights = try training.initTrainableVanillaWeights(allocator, cfg, 50301);
    defer weights.deinit();
    var grads = try baseline.VanillaWeights.allocZeroed(allocator, cfg);
    defer grads.deinit();

    const pairs = try baseline.collectVanillaParamGrads(allocator, &weights, &grads);
    defer allocator.free(pairs);

    const bwd = try baseline.vanillaForwardBackward(allocator, &weights, &grads, &tokens, 1.0);
    const ev = try baseline.vanillaEvalLoss(allocator, &weights, &tokens);
    try testing.expectApproxEqAbs(ev.token_nll, bwd.token_nll, 1e-5);
    try testing.expectApproxEqAbs(ev.perplexity, bwd.perplexity, 1e-4);

    const eps: f32 = 1e-3;
    var checked: usize = 0;
    var max_abs_err: f64 = 0.0;
    var max_rel_err: f64 = 0.0;
    for (pairs, 0..) |pair, t_idx| {
        const len = pair.param.len;
        if (len == 0) continue;
        const probes = [_]usize{ 0, (t_idx * 5 + 1) % len, len / 2, len - 1 };
        var prev: ?usize = null;
        for (probes) |idx| {
            if (prev != null and prev.? == idx) continue;
            prev = idx;

            const orig = pair.param[idx];
            pair.param[idx] = orig + eps;
            const lp = try baseline.vanillaEvalLoss(allocator, &weights, &tokens);
            pair.param[idx] = orig - eps;
            const lm = try baseline.vanillaEvalLoss(allocator, &weights, &tokens);
            pair.param[idx] = orig;

            const num_grad: f64 = (@as(f64, @floatCast(lp.token_nll)) - @as(f64, @floatCast(lm.token_nll))) / (2.0 * @as(f64, @floatCast(eps)));
            const chk = checkFiniteDiffError(pair.grad[idx], num_grad);
            if (chk.abs_err > max_abs_err) max_abs_err = chk.abs_err;
            if (chk.rel_err > max_rel_err) max_rel_err = chk.rel_err;
            if (!chk.ok) {
                std.debug.print(
                    "Vanilla grad mismatch in {s}[{d}]: analytical={e:.6} numerical={e:.6} abs={e:.3} rel={e:.3}\n",
                    .{ pair.name, idx, pair.grad[idx], num_grad, chk.abs_err, chk.rel_err },
                );
                return error.TestExpectedApproxEqAbs;
            }
            checked += 1;
        }
    }
    try testing.expect(checked >= 60);
    if (std.c.getenv("REFRACT_GRAD_STATS") != null) {
        std.debug.print(
            "[G5-GRAD-VANILLA] checked={d} max_abs_err={e:.3} max_rel_err={e:.3}\n",
            .{ checked, max_abs_err, max_rel_err },
        );
    }
}

test "G5-TOKEN-ONLY-PPL: evalPhotonTokenNll and perplexity are strictly invariant to alpha" {
    const allocator = testing.allocator;
    const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
    });
    var weights = try training.initTrainablePhotonWeights(allocator, cfg, 50401);
    defer weights.deinit();

    const toks = try corpus.encodeText(allocator, corpus.OVERFIT_PASSAGE);
    defer allocator.free(toks);
    const windows = try corpus.buildEvalWindows(allocator, toks, 32, 16);
    defer allocator.free(windows);

    const m0 = try training.evalPhotonTokenNll(allocator, &weights, windows, .{ .alpha = 0.0 });
    const m25 = try training.evalPhotonTokenNll(allocator, &weights, windows, .{ .alpha = 0.25 });
    const m1 = try training.evalPhotonTokenNll(allocator, &weights, windows, .{ .alpha = 1.0 });

    try testing.expectApproxEqAbs(m0.token_nll, m25.token_nll, 1e-6);
    try testing.expectApproxEqAbs(m0.token_nll, m1.token_nll, 1e-6);
    try testing.expectApproxEqAbs(m0.perplexity, @exp(m0.token_nll), 1e-6);
    try testing.expectApproxEqAbs(m0.perplexity, m25.perplexity, 1e-6);
    try testing.expectApproxEqAbs(m0.perplexity, m1.perplexity, 1e-6);
    try testing.expect(m0.rec_loss > 0.0);
}

test "G5-OVERFIT: Mandate §10 tiny L=2 PHOTON overfits short passage to NLL < 0.15 and reproduces accurately via greedy HierGen" {
    const allocator = testing.allocator;
    const passage = "The hierarchical encoder compresses blocks.\n";
    const tokens = try corpus.encodeText(allocator, passage);
    defer allocator.free(tokens);
    try testing.expectEqual(@as(usize, 44), tokens.len); // Divisible by B=4

    const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
    });

    var weights = try training.initTrainablePhotonWeights(allocator, cfg, 50501);
    defer weights.deinit();

    const eval_wins = [_][]const u32{tokens};
    const summary = try training.trainPhoton(allocator, &weights, tokens, &eval_wins, &eval_wins, .{
        .steps = 220,
        .batch_size = 1,
        .seq_len = tokens.len,
        .seed = 50502,
        .adamw = .{
            .lr = 1.5e-2,
            .min_lr = 1e-3,
            .weight_decay = 0.0,
            .grad_clip_norm = 1.0,
            .warmup_steps = 15,
            .total_steps = 220,
        },
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
    });

    try testing.expect(!weights.is_synthetic_fixture);
    try testing.expect(summary.train_eval.token_nll < 0.15);

    // Verify greedy HierGen from prefix reproduces the remainder of the passage accurately.
    const prefix_len: usize = 8; // "The hier"
    const expected_rest = passage[prefix_len..];
    const generated = try training.generateTextPhoton(
        allocator,
        &weights,
        .hier_gen,
        passage[0..prefix_len],
        expected_rest.len,
        .{ .mode = .greedy },
    );
    defer allocator.free(generated);

    try testing.expectEqualStrings(expected_rest, generated);
    if (std.c.getenv("REFRACT_GRAD_STATS") != null) {
        std.debug.print(
            "[G5-OVERFIT] initial_step_nll={d:.4} final_nll={d:.5} final_ppl={d:.4} exact_match=true ({d}/{d} bytes)\n",
            .{ summary.initial_step_nll, summary.train_eval.token_nll, summary.train_eval.perplexity, generated.len, expected_rest.len },
        );
    }
}

test "G5-ROUNDTRIP-AND-DRIFT: learned L=2 RFRT v1 export (is_synthetic_fixture=false), reload parity, and independent RecGen drift for alpha=0 vs alpha=0.25" {
    const allocator = testing.allocator;
    const train_text =
        "The coastal observatory records wind velocity and tidal height.\n" ++
        "The coastal observatory records calm sea states and wind speed.\n";
    const train_tokens = try corpus.encodeText(allocator, train_text);
    defer allocator.free(train_tokens);
    const eval_wins = try corpus.buildEvalWindows(allocator, train_tokens, 32, 32);
    defer allocator.free(eval_wins);

    const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
    });

    // Train alpha=0.0 and alpha=0.25 models from the exact same initialization seed.
    var w_a0 = try training.initTrainablePhotonWeights(allocator, cfg, 50601);
    defer w_a0.deinit();
    const sum_a0 = try training.trainPhoton(allocator, &w_a0, train_tokens, eval_wins, eval_wins, .{
        .steps = 80,
        .batch_size = 2,
        .seq_len = 32,
        .seed = 50610,
        .adamw = .{ .lr = 1e-2, .min_lr = 1e-3, .warmup_steps = 10, .total_steps = 80 },
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = false },
    });

    var w_a25 = try training.initTrainablePhotonWeights(allocator, cfg, 50601);
    defer w_a25.deinit();
    const sum_a25 = try training.trainPhoton(allocator, &w_a25, train_tokens, eval_wins, eval_wins, .{
        .steps = 80,
        .batch_size = 2,
        .seq_len = 32,
        .seed = 50610,
        .adamw = .{ .lr = 1e-2, .min_lr = 1e-3, .warmup_steps = 10, .total_steps = 80 },
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = false },
    });

    // Both trained models should have dropped NLL substantially from random baseline (~5.56).
    try testing.expect(sum_a0.train_eval.token_nll < 3.0);
    try testing.expect(sum_a25.train_eval.token_nll < 3.0);
    // alpha=0.25 should drive L_rec down meaningfully compared to alpha=0.0.
    try testing.expect(sum_a25.train_eval.rec_loss < sum_a0.train_eval.rec_loss);

    // Export learned alpha=0.25 model to RFRT v1 (`is_synthetic_fixture = false`) and validate strict reload.
    var exported = try training.exportLearnedCheckpointBytes(allocator, &w_a25, 50601, 128);
    defer exported.deinit();

    var reader = try model.CheckpointReader.openBorrowed(allocator, exported.bytes);
    defer reader.deinit();
    try testing.expect(!reader.provenance().is_synthetic_fixture);
    try testing.expectEqual(@as(u64, 50601), reader.provenance().seed);
    try testing.expectEqual(w_a25.totalParams(), reader.totalParameters());

    var reloaded = try gen.loadWeightsFromReader(allocator, &reader);
    defer reloaded.deinit();
    try testing.expect(!reloaded.weights.is_synthetic_fixture);

    // Verify BIT-IDENTICAL HierGen pre-sample logits between in-memory trained weights and reloaded RFRT v1 checkpoint.
    const prompt_ids = try corpus.encodeText(allocator, "The coastal ");
    defer allocator.free(prompt_ids);

    var sess_mem = try gen.GenerationSession.init(allocator, &w_a25, .{
        .mode = .hier_gen,
        .max_context_tokens = 64,
        .sampling = .{ .mode = .greedy },
    });
    defer sess_mem.deinit();
    try gen.runPrefill(&sess_mem, prompt_ids);
    var res_mem = try gen.generate(allocator, &sess_mem, .{ .max_new_tokens = 16, .capture_pre_sample_logits = true });
    defer res_mem.deinit();

    var sess_disk = try gen.GenerationSession.init(allocator, &reloaded.weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 64,
        .sampling = .{ .mode = .greedy },
    });
    defer sess_disk.deinit();
    try gen.runPrefill(&sess_disk, prompt_ids);
    var res_disk = try gen.generate(allocator, &sess_disk, .{ .max_new_tokens = 16, .capture_pre_sample_logits = true });
    defer res_disk.deinit();

    try testing.expectEqualSlices(u32, res_mem.tokens, res_disk.tokens);
    const mem_logits = res_mem.pre_sample_logits.?;
    const disk_logits = res_disk.pre_sample_logits.?;
    try testing.expectEqual(mem_logits.len, disk_logits.len);
    for (mem_logits, disk_logits) |a, b| {
        try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }

    // Measure RecGen drift independently for alpha=0.0 vs alpha=0.25 and verify zero lower-encoder decode calls.
    const drift_a0 = try gen.measureRolloutDrift(allocator, &w_a0, prompt_ids, .hier_gen, .rec_gen, 16, .{ .mode = .greedy });
    const drift_a25 = try gen.measureRolloutDrift(allocator, &reloaded.weights, prompt_ids, .hier_gen, .rec_gen, 16, .{ .mode = .greedy });

    try testing.expect(std.math.isFinite(drift_a0.mean_rec_cosine_distance));
    try testing.expect(std.math.isFinite(drift_a0.mean_kl_divergence));
    try testing.expect(std.math.isFinite(drift_a25.mean_rec_cosine_distance));
    try testing.expect(std.math.isFinite(drift_a25.mean_kl_divergence));

    var rec_sess = try gen.GenerationSession.init(allocator, &reloaded.weights, .{
        .mode = .rec_gen,
        .max_context_tokens = 64,
        .sampling = .{ .mode = .greedy },
    });
    defer rec_sess.deinit();
    try gen.runPrefill(&rec_sess, prompt_ids);
    var rec_res = try gen.generate(allocator, &rec_sess, .{ .max_new_tokens = 16 });
    defer rec_res.deinit();

    try testing.expectEqual(@as(u64, 0), rec_sess.counters.enc_decode_invocations[0]);
    try testing.expectEqual(@as(u64, 0), rec_sess.counters.fallback_to_hiergen_count);
    try testing.expect(rec_sess.counters.recgen_bottleneck_updates >= 4);
}
