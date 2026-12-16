const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const model = refract.model;
const p5l = refract.conversion.phase5_lock;
const p5s = refract.conversion.phase5_stats;
const p5ret = refract.conversion.phase5_retrieval;
const p5rec = refract.conversion.phase5_recgen;

fn buildSyntheticQwen38BpeJson(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator,
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [
        \\    {"id": 256, "content": "<|endoftext|>", "special": true},
        \\    {"id": 257, "content": "<|im_start|>", "special": true},
        \\    {"id": 258, "content": "<|im_end|>", "special": true},
        \\    {"id": 259, "content": "<think>", "special": true},
        \\    {"id": 260, "content": "</think>", "special": true}
        \\  ],
        \\  "pre_tokenizer": {
        \\    "type": "ByteLevel",
        \\    "add_prefix_space": false,
        \\    "trim_offsets": false,
        \\    "use_regex": false
        \\  },
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\
    );
    var num_buf: [32]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try out.appendSlice(allocator, ",\n");
        var utf8_buf: [4]u8 = undefined;
        const piece = model.bpe_tokenizer.byteToUtf8(@intCast(b), &utf8_buf);
        try out.appendSlice(allocator, "      \"");
        for (piece) |ch| {
            switch (ch) {
                '"' => try out.appendSlice(allocator, "\\\""),
                '\\' => try out.appendSlice(allocator, "\\\\"),
                else => try out.append(allocator, ch),
            }
        }
        const id_str = std.fmt.bufPrint(&num_buf, "\": {d}", .{b}) catch unreachable;
        try out.appendSlice(allocator, id_str);
    }
    try out.appendSlice(allocator,
        \\
        \\    },
        \\    "merges": []
        \\  }
        \\}
        \\
    );
    return out.toOwnedSlice(allocator);
}

test "AWSP-P5-G3-G6-HARNESS-1: needle trial generator balanced strata strictly outside W, all 8 categories, determinism & local-window guard" {
    const allocator = testing.allocator;
    const bpe_json = try buildSyntheticQwen38BpeJson(allocator);
    defer allocator.free(bpe_json);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, bpe_json);
    defer bpe.deinit();

    const swa_w: usize = 128;
    const blk_sz: usize = 16;
    const target_len: usize = 1024;

    var ts1 = try p5ret.buildNeedleTrialSet(allocator, &bpe, .{
        .n_trials = 24,
        .target_prompt_tokens = target_len,
        .swa_window = swa_w,
        .block_size = blk_sz,
        .seed = 2026_1216_01,
        .partition = .development,
    });
    defer ts1.deinit();

    // Determinism check: identical seed produces bit-identical prompt hashes and required blocks.
    var ts2 = try p5ret.buildNeedleTrialSet(allocator, &bpe, .{
        .n_trials = 24,
        .target_prompt_tokens = target_len,
        .swa_window = swa_w,
        .block_size = blk_sz,
        .seed = 2026_1216_01,
        .partition = .development,
    });
    defer ts2.deinit();
    try testing.expectEqualStrings(&ts1.combined_prompt_sha256, &ts2.combined_prompt_sha256);

    // Check balanced categories (3 each for 24 trials) and balanced strata (8 each for 24 trials).
    var cat_counts: [p5ret.NeedleCategory.ALL.len]usize = @splat(0);
    var strat_counts: [p5ret.DistanceStratum.ALL.len]usize = @splat(0);
    var sum_dist_by_strat: [p5ret.DistanceStratum.ALL.len]f64 = @splat(0.0);

    for (ts1.trials) |tr| {
        cat_counts[tr.category.idx()] += 1;
        strat_counts[tr.stratum.idx()] += 1;
        sum_dist_by_strat[tr.stratum.idx()] += @floatFromInt(tr.min_needle_distance);

        // Strict placement outside local SWA window W: needle_end_pos < prompt_len - W!
        try testing.expect(tr.max_needle_end_pos < tr.prompt_tokens.len - swa_w);
        try testing.expect(tr.min_needle_distance > swa_w);
        try testing.expect(tr.required_blocks.len > 0);
        for (tr.needle_spans) |sp| {
            try testing.expect(sp.end_tok < tr.prompt_tokens.len - swa_w);
        }
        for (tr.required_blocks) |rb| {
            try testing.expect(rb < tr.eligible_blocks);
        }
    }

    for (cat_counts) |c| try testing.expectEqual(@as(usize, 3), c);
    for (strat_counts) |s| try testing.expectEqual(@as(usize, 8), s);

    // Mean distance must strictly obey: far > mid > near > W!
    const mean_near = sum_dist_by_strat[p5ret.DistanceStratum.near.idx()] / 8.0;
    const mean_mid = sum_dist_by_strat[p5ret.DistanceStratum.mid.idx()] / 8.0;
    const mean_far = sum_dist_by_strat[p5ret.DistanceStratum.far.idx()] / 8.0;
    try testing.expect(mean_far > mean_mid);
    try testing.expect(mean_mid > mean_near);
    try testing.expect(mean_near > @as(f64, @floatFromInt(swa_w)));

    // Confirmation partition uses disjoint haystack provenance & enforces >= 100 trials.
    try testing.expectError(
        error.ConfirmationMinTrialsNotMet,
        p5ret.buildNeedleTrialSet(allocator, &bpe, .{
            .n_trials = 40,
            .target_prompt_tokens = target_len,
            .swa_window = swa_w,
            .block_size = blk_sz,
            .partition = .confirmation,
        }),
    );

    var ts_conf = try p5ret.buildNeedleTrialSet(allocator, &bpe, .{
        .n_trials = 100,
        .target_prompt_tokens = target_len,
        .swa_window = swa_w,
        .block_size = blk_sz,
        .seed = 2026_1216_01,
        .partition = .confirmation,
    });
    defer ts_conf.deinit();
    try testing.expect(!std.mem.eql(u8, &ts1.haystack_source_sha256, &ts_conf.haystack_source_sha256));
    try testing.expect(!std.mem.eql(u8, &ts1.combined_prompt_sha256, &ts_conf.combined_prompt_sha256));
}

test "AWSP-P5-G3-G6-HARNESS-2: multi-needle required block spans R deduplication, boundary straddling & inside-W rejection" {
    const allocator = testing.allocator;

    // 1. Needle 1 straddles blocks 2..4 (tokens 44..66 with B=16 -> blocks 2, 3, 4),
    //    Needle 2 overlaps block 4 and spans into block 5 (tokens 70..85 -> blocks 4, 5).
    //    Deduplicated sorted R must be [2, 3, 4, 5].
    const spans = [_]p5ret.NeedleSpan{
        .{ .start_tok = 44, .end_tok = 66 },
        .{ .start_tok = 70, .end_tok = 85 },
    };
    const info = try p5ret.computeAndVerifyRequiredBlocks(allocator, &spans, 512, 128, 16);
    defer allocator.free(info.required_blocks);

    try testing.expectEqualSlices(u32, &.{ 2, 3, 4, 5 }, info.required_blocks);
    try testing.expectEqual(@as(usize, 85), info.max_needle_end_pos);
    try testing.expect(info.eligible_blocks > 5);

    // 2. Reject any needle whose end_tok falls inside [prompt_len - W .. prompt_len).
    const bad_spans = [_]p5ret.NeedleSpan{
        .{ .start_tok = 370, .end_tok = 384 }, // prompt_len=512, W=128 -> prompt_len-W = 384 (not strictly < 384!)
    };
    try testing.expectError(
        error.NeedleInsideLocalWindow,
        p5ret.computeAndVerifyRequiredBlocks(allocator, &bad_spans, 512, 128, 16),
    );

    // 3. Verify generated multi_needle and multi_hop trials always cover >= 2 required blocks.
    const bpe_json = try buildSyntheticQwen38BpeJson(allocator);
    defer allocator.free(bpe_json);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, bpe_json);
    defer bpe.deinit();

    var ts = try p5ret.buildNeedleTrialSet(allocator, &bpe, .{
        .n_trials = 24,
        .target_prompt_tokens = 1024,
        .swa_window = 128,
        .block_size = 16,
    });
    defer ts.deinit();

    var multi_checked: usize = 0;
    var hop_checked: usize = 0;
    for (ts.trials) |tr| {
        if (tr.category == .multi_needle) {
            try testing.expect(tr.needle_spans.len >= 2);
            try testing.expect(tr.required_blocks.len >= 2);
            multi_checked += 1;
        } else if (tr.category == .multi_hop) {
            try testing.expect(tr.needle_spans.len == 2);
            try testing.expect(tr.required_blocks.len >= 2);
            hop_checked += 1;
        }
    }
    try testing.expectEqual(@as(usize, 3), multi_checked);
    try testing.expectEqual(@as(usize, 3), hop_checked);
}

test "AWSP-P5-G3-G6-HARNESS-3: frozen exact normalized answer scorer accepts normalized exact matches and rejects substring false positives" {
    const allocator = testing.allocator;

    // Exact normalized matches (case, whitespace, punctuation, stop markers)
    try testing.expect(try p5ret.scoreExactNormalizedAnswer(allocator, "  429817.  ", "429817"));
    try testing.expect(try p5ret.scoreExactNormalizedAnswer(allocator, "0x1A2B<|im_end|>\n", "0x1a2b"));
    try testing.expect(try p5ret.scoreExactNormalizedAnswer(allocator, "111222, 333444.", "111222 333444"));
    try testing.expect(try p5ret.scoreExactNormalizedAnswer(allocator, "  -42.5! ", "-42.5"));
    try testing.expect(try p5ret.scoreExactNormalizedAnswer(allocator, "  東京 884210. ", "東京 884210"));

    // STRICT rejection of substring false positives & partial/extra content!
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "The answer is 429817", "429817"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "4298170", "429817"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "1429817", "429817"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "429817 or 999999", "429817"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "not 429817", "429817"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "111222", "111222 333444"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "111222 333444 555666", "111222 333444"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "42", "-42"));
    try testing.expect(!try p5ret.scoreExactNormalizedAnswer(allocator, "", "42"));
}

test "AWSP-P5-G3-G6-HARNESS-4: retrieval RecBlk@K, all_required, phase5_stats CIs, §9.3 gate, lock policy & ledger protection" {
    const allocator = testing.allocator;
    const bpe_json = try buildSyntheticQwen38BpeJson(allocator);
    defer allocator.free(bpe_json);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, bpe_json);
    defer bpe.deinit();

    var ts = try p5ret.buildNeedleTrialSet(allocator, &bpe, .{
        .n_trials = 24,
        .target_prompt_tokens = 1024,
        .swa_window = 128,
        .block_size = 16,
        .seed = 2026_1216_04,
    });
    defer ts.deinit();

    // Case A: High-recall passing candidate matched against Native (23/24 exact on both -> 0pp diff, 24/24 blocks hit)
    const cand_pass = try allocator.alloc(p5ret.CandidateTrialOutcome, ts.trials.len);
    defer allocator.free(cand_pass);
    const nat_out = try allocator.alloc(p5ret.NativeTrialOutcome, ts.trials.len);
    defer allocator.free(nat_out);

    for (ts.trials, 0..) |tr, i| {
        cand_pass[i] = .{
            .trial_id = tr.trial_id,
            .prompt_sha256 = tr.prompt_sha256,
            .predicted_text = if (i == 0) "wrong_answer" else tr.expected_answer,
            .selected_blocks = tr.required_blocks,
            .ckv_hits = 4,
            .ckv_misses = 1,
            .ckv_evictions = 0,
            .lower_enc_decode_dispatches = 0,
            .prefill_ms = 12.0,
            .decode_ms = 80.0,
            .emitted_tokens = 8,
        };
        nat_out[i] = .{
            .trial_id = tr.trial_id,
            .prompt_sha256 = tr.prompt_sha256,
            .predicted_text = if (i == 0) "wrong_answer" else tr.expected_answer,
            .prefill_ms = 20.0,
            .decode_ms = 120.0,
            .emitted_tokens = 8,
        };
    }

    const rep_pass = try p5ret.evaluateNeedleOutcomes(
        allocator,
        ts.trials,
        cand_pass,
        nat_out,
        .{},
        .{ .replicates = 500, .seed = 777 },
    );
    try testing.expectApproxEqAbs(@as(f64, 1.0), rep_pass.retrieval.mean_rec_blk_at_k, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), rep_pass.retrieval.all_required_exact_rate, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 23.0 / 24.0), rep_pass.cand_answer.rate, 1e-12);
    try testing.expect(rep_pass.paired_answer != null);
    try testing.expectApproxEqAbs(@as(f64, 0.0), rep_pass.paired_answer.?.diff_pp, 1e-9);
    try testing.expectEqual(@as(u64, 96), rep_pass.cache.ckv_hits);
    try testing.expectEqual(@as(u64, 24), rep_pass.cache.ckv_misses);
    try testing.expect(rep_pass.gate.overall_passed);

    // Case A2: Verify CI lower bound catches underpowered discordant drop (-4.17pp point, -12.5pp CI lo < -10pp on n=24!)
    nat_out[0].predicted_text = ts.trials[0].expected_answer;
    const rep_ci_fail = try p5ret.evaluateNeedleOutcomes(
        allocator,
        ts.trials,
        cand_pass,
        nat_out,
        .{},
        .{ .replicates = 500, .seed = 777 },
    );
    try testing.expectApproxEqAbs(@as(f64, -100.0 / 24.0), rep_ci_fail.paired_answer.?.diff_pp, 1e-9);
    try testing.expect(rep_ci_fail.paired_answer.?.one_sided_95_lo_pp < -10.0);
    try testing.expect(!rep_ci_fail.paired_diff_passed);
    try testing.expect(!rep_ci_fail.gate.overall_passed);

    // Ledger JSONL formatting produces single-line valid JSON with run_id.
    const line = try p5ret.formatRetrievalLedgerRecord(
        allocator,
        "p5_g3_unit_run",
        "2026-12-16T12:00:00Z",
        "cand_unit",
        .development,
        "int8_cached",
        false,
        1024,
        128,
        16,
        16,
        .mean_key_q,
        .hier_adaptive,
        2026_1216_04,
        ts.haystack_source_sha256,
        null,
        &rep_pass,
    );
    defer allocator.free(line);
    try testing.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("p5_g3_unit_run", parsed.value.object.get("run_id").?.string);
    try testing.expect(parsed.value.object.get("gate_passed").?.bool);

    // Case B: Substring-only predictions ("The answer is <X>") MUST score 0% and FAIL the gate!
    var wrapped_preds = try allocator.alloc([]u8, ts.trials.len);
    defer {
        for (wrapped_preds) |s| allocator.free(s);
        allocator.free(wrapped_preds);
    }
    const cand_sub = try allocator.dupe(p5ret.CandidateTrialOutcome, cand_pass);
    defer allocator.free(cand_sub);
    for (ts.trials, 0..) |tr, i| {
        wrapped_preds[i] = try std.fmt.allocPrint(allocator, "The answer is {s}", .{tr.expected_answer});
        cand_sub[i].predicted_text = wrapped_preds[i];
    }
    const rep_sub = try p5ret.evaluateNeedleOutcomes(
        allocator,
        ts.trials,
        cand_sub,
        nat_out,
        .{},
        .{ .replicates = 200, .seed = 777 },
    );
    try testing.expectApproxEqAbs(@as(f64, 0.0), rep_sub.cand_answer.rate, 1e-12);
    try testing.expect(!rep_sub.gate.overall_passed);

    // Case C: Non-zero lower_enc_decode_dispatches fails closed immediately!
    cand_sub[3].lower_enc_decode_dispatches = 1;
    try testing.expectError(
        error.LowerEncoderDispatchedInRecGen,
        p5ret.evaluateNeedleOutcomes(allocator, ts.trials, cand_sub, nat_out, .{}, .{ .replicates = 100, .seed = 1 }),
    );

    // Case D: Confirmation lock policy & phase4_ledger protection
    const io = testing.io;
    try testing.expectError(
        error.DrafterMustBeDisabled,
        p5ret.validateG3RunPolicy(allocator, io, .{ .load_drafter = true }, null),
    );
    try testing.expectError(
        error.Phase4LedgerProtected,
        p5ret.validateG3RunPolicy(allocator, io, .{ .ledger_out_path = "docs/experiments/wsp/phase4_ledger.jsonl" }, null),
    );
    try testing.expectError(
        error.ConfirmationRequiresPromotionLock,
        p5ret.validateG3RunPolicy(allocator, io, .{
            .partition = .confirmation,
            .n_trials = 100,
            .promotion_lock_path = null,
        }, null),
    );
    try testing.expectError(
        error.OracleModeForbiddenOnConfirmation,
        p5ret.validateG3RunPolicy(allocator, io, .{
            .partition = .confirmation,
            .n_trials = 100,
            .repr_ablation = .exact_kv,
        }, null),
    );
}

test "AWSP-P5-G3-G6-HARNESS-5: exact stable D_KL zero on identical logits, finite on extreme logits, NaN/Inf fail-closed" {
    // 1. Identical logits -> exact D_KL == 0.0, top1_agree == true
    const id_l = [_]f32{ -2.5, 0.0, 3.75, 1.25, -8.0 };
    const m_id = try p5rec.computeExactStableKlAndNll(&id_l, &id_l, 2);
    try testing.expectApproxEqAbs(@as(f64, 0.0), m_id.kl_hier_rec, 1e-15);
    try testing.expectApproxEqAbs(@as(f64, 0.0), m_id.max_abs_logit_diff, 1e-15);
    try testing.expect(m_id.top1_agree);
    try testing.expectApproxEqAbs(m_id.hier_nll, m_id.rec_nll, 1e-15);

    // 2. Shift invariance: adding constant +500 to q_logits must still yield D_KL == 0.0
    const shifted = [_]f32{ 497.5, 500.0, 503.75, 501.25, 492.0 };
    const m_sh = try p5rec.computeExactStableKlAndNll(&id_l, &shifted, 2);
    try testing.expectApproxEqAbs(@as(f64, 0.0), m_sh.kl_hier_rec, 1e-12);
    try testing.expect(m_sh.top1_agree);

    // 3. Analytical 2-class KL check: p = [0.75, 0.25], q = [0.5, 0.5]
    //    D_KL(p || q) = 0.75 * ln(0.75/0.5) + 0.25 * ln(0.25/0.5)
    const p_bin = [_]f32{ @floatCast(@log(@as(f64, 0.75))), @floatCast(@log(@as(f64, 0.25))) };
    const q_bin = [_]f32{ 0.0, 0.0 };
    const m_bin = try p5rec.computeExactStableKlOnly(&p_bin, &q_bin);
    const exp_kl = 0.75 * @log(@as(f64, 1.5)) + 0.25 * @log(@as(f64, 0.5));
    try testing.expectApproxEqAbs(exp_kl, m_bin.kl_hier_rec, 1e-6);

    // 4. Extreme logits: [-1e4, +1e4] must remain strictly finite & non-negative (no exp overflow/NaN!)
    const ext_p = [_]f32{ 10000.0, -10000.0, 9999.0, -5000.0 };
    const ext_q = [_]f32{ 9998.0, -10000.0, 10000.0, -5000.0 };
    const m_ext = try p5rec.computeExactStableKlAndNll(&ext_p, &ext_q, 0);
    try testing.expect(std.math.isFinite(m_ext.kl_hier_rec));
    try testing.expect(m_ext.kl_hier_rec >= 0.0);
    try testing.expect(std.math.isFinite(m_ext.hier_nll));
    try testing.expect(std.math.isFinite(m_ext.rec_nll));
    try testing.expect(!m_ext.top1_agree);

    // 5. NaN / +Inf / -Inf fail closed immediately!
    const nan_l = [_]f32{ 1.0, std.math.nan(f32), 2.0 };
    const inf_l = [_]f32{ 1.0, std.math.inf(f32), 2.0 };
    const ninf_l = [_]f32{ 1.0, -std.math.inf(f32), 2.0 };
    const ok3 = [_]f32{ 1.0, 0.5, 2.0 };
    try testing.expectError(error.NonFiniteLogits, p5rec.computeExactStableKlAndNll(&nan_l, &ok3, 0));
    try testing.expectError(error.NonFiniteLogits, p5rec.computeExactStableKlAndNll(&ok3, &inf_l, 0));
    try testing.expectError(error.NonFiniteLogits, p5rec.computeExactStableKlOnly(&ok3, &ninf_l));
    try testing.expectError(error.VocabSizeMismatch, p5rec.computeExactStableKlOnly(&ok3, &id_l));
}

test "AWSP-P5-G3-G6-HARNESS-6: nested horizon prefix sharing, no silent truncation, intermediate-horizon +1% & worst-window +3% & lower_enc_disp fail-closed" {
    const allocator = testing.allocator;

    // 1. Reject silent truncation when p + H > max_ctx or > window_len
    try testing.expectError(error.SilentTruncationForbidden, p5rec.validateNoSilentTruncation(3072, 2048, 5120, 4096));
    try testing.expectError(error.SilentTruncationForbidden, p5rec.validateNoSilentTruncation(1024, 1024, 1500, 4096));
    try p5rec.validateNoSilentTruncation(1024, 1024, 2048, 2048);

    // Build 8 independent windows of length cont_len = 1024 sharing nested horizons [64, 256, 512, 1024].
    const n_wins: usize = 8;
    const cont_len: usize = 1024;
    const horizons = [_]usize{ 64, 256, 512, 1024 };

    var win_ids: [n_wins][16]u8 = undefined;
    var grp_ids: [n_wins][16]u8 = undefined;
    const tok_bufs = try allocator.alloc([]u32, n_wins);
    const h_bufs = try allocator.alloc([]f64, n_wins);
    const r_bufs = try allocator.alloc([]f64, n_wins);
    const kl_bufs = try allocator.alloc([]f64, n_wins);
    const t1_bufs = try allocator.alloc([]bool, n_wins);
    defer {
        for (0..n_wins) |i| {
            allocator.free(tok_bufs[i]);
            allocator.free(h_bufs[i]);
            allocator.free(r_bufs[i]);
            allocator.free(kl_bufs[i]);
            allocator.free(t1_bufs[i]);
        }
        allocator.free(tok_bufs);
        allocator.free(h_bufs);
        allocator.free(r_bufs);
        allocator.free(kl_bufs);
        allocator.free(t1_bufs);
    }

    var trajs: [n_wins]p5rec.WindowNestedTrajectory = undefined;
    for (0..n_wins) |wi| {
        const wid = std.fmt.bufPrint(&win_ids[wi], "w_{d:0>2}", .{wi}) catch unreachable;
        const gid = std.fmt.bufPrint(&grp_ids[wi], "g_{d:0>2}", .{wi}) catch unreachable;
        tok_bufs[wi] = try allocator.alloc(u32, cont_len);
        h_bufs[wi] = try allocator.alloc(f64, cont_len);
        r_bufs[wi] = try allocator.alloc(f64, cont_len);
        kl_bufs[wi] = try allocator.alloc(f64, cont_len);
        t1_bufs[wi] = try allocator.alloc(bool, cont_len);
        for (0..cont_len) |s| {
            tok_bufs[wi][s] = @intCast((wi * 131 + s) % 4096);
            h_bufs[wi][s] = 2.0;
            r_bufs[wi][s] = 2.002; // +0.2% RelPPL everywhere (passes +1% & +3%)
            kl_bufs[wi][s] = 0.002; // <= 0.01
            t1_bufs[wi][s] = true; // 100% >= 98%
        }
        trajs[wi] = .{
            .window_id = wid,
            .group_id = gid,
            .domain = .fineweb_edu,
            .prompt_len = 1024,
            .target_tokens = tok_bufs[wi],
            .hier_step_nlls = h_bufs[wi],
            .rec_step_nlls = r_bufs[wi],
            .step_kls = kl_bufs[wi],
            .step_top1_agree = t1_bufs[wi],
            .first_target_kl = 0.001,
            .first_target_max_abs_logit_diff = 0.01,
            .first_target_top1_agree = true,
            .first_target_hier_nll = 2.0,
            .first_target_rec_nll = 2.002,
            .lower_enc_decode_dispatches = 0,
        };
    }

    // 2. Clean passing nested run across H=64, 256, 512, 1024
    var rep_ok = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &horizons,
        4096,
        .{},
        .{ .replicates = 300, .seed = 123 },
    );
    defer rep_ok.deinit();
    try testing.expect(rep_ok.nested_prefix_verified);
    try testing.expect(rep_ok.all_horizons_passed);
    try testing.expect(rep_ok.gate.overall_passed);
    try testing.expectEqual(@as(usize, 4), rep_ok.horizons.len);
    // Verify nested horizon counts strictly grow (64 ⊂ 256 ⊂ 512 ⊂ 1024)
    try testing.expectEqual(@as(usize, n_wins * 64), rep_ok.horizons[0].total_tokens);
    try testing.expectEqual(@as(usize, n_wins * 256), rep_ok.horizons[1].total_tokens);
    try testing.expectEqual(@as(usize, n_wins * 512), rep_ok.horizons[2].total_tokens);
    try testing.expectEqual(@as(usize, n_wins * 1024), rep_ok.horizons[3].total_tokens);

    // 3. Intermediate-horizon +1% failure MUST NEVER be masked by H=1024 passing!
    // Inject a localized spike in [64..256) so H=256 fails (> +1.0%), then compensate in [512..1024)
    // so H=1024 returns to <= +0.5% and passes!
    for (0..n_wins) |wi| {
        for (64..256) |s| r_bufs[wi][s] = 2.025; // drives H=256 mean delta to ~+0.019 nats (~+1.9% > +1%!)
        for (512..1024) |s| r_bufs[wi][s] = 1.995; // pulls H=1024 mean delta down to ~+0.002 nats (~+0.2% PASS!)
    }
    var rep_mid_fail = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &horizons,
        4096,
        .{},
        .{ .replicates = 300, .seed = 123 },
    );
    defer rep_mid_fail.deinit();
    try testing.expect(rep_mid_fail.horizons[0].horizon_passed); // H=64 passed
    try testing.expect(!rep_mid_fail.horizons[1].horizon_passed); // H=256 FAILED (> +1%)
    try testing.expect(!rep_mid_fail.horizons[1].passes_point_1pct);
    try testing.expect(rep_mid_fail.horizons[3].horizon_passed); // H=1024 itself passed!
    // Overall gate MUST FAIL because H=256 failed (no masking!)
    try testing.expect(!rep_mid_fail.all_horizons_passed);
    try testing.expectEqual(@as(?usize, 256), rep_mid_fail.first_failed_horizon);
    try testing.expect(!rep_mid_fail.gate.overall_passed);

    // 4. Worst-window +3% guard failure (single bad window while aggregate stays < +1%)
    for (0..n_wins) |wi| {
        for (0..cont_len) |s| {
            r_bufs[wi][s] = if (wi == 0) 2.040 else 2.000; // win 0 is +4.08% (> +3%!), aggregate is +0.50% (< +1%)
        }
    }
    var rep_ww_fail = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &horizons,
        4096,
        .{},
        .{ .replicates = 300, .seed = 123 },
    );
    defer rep_ww_fail.deinit();
    try testing.expect(rep_ww_fail.horizons[3].worst_window_rel_ppl_pct > 3.0);
    try testing.expect(!rep_ww_fail.horizons[3].passes_worst_window_3pct);
    try testing.expect(!rep_ww_fail.gate.overall_passed);

    // 5. lower_enc_disp > 0 fail-closed check (both error mode and gate-flag mode)
    for (0..n_wins) |wi| {
        for (0..cont_len) |s| r_bufs[wi][s] = 2.001;
    }
    trajs[2].lower_enc_decode_dispatches = 1;
    try testing.expectError(
        error.LowerEncoderDispatchedInRecGen,
        p5rec.evaluateNestedRecGenTrajectories(allocator, &trajs, &horizons, 4096, .{ .fail_closed_on_lower_enc_disp = true }, .{ .replicates = 100, .seed = 1 }),
    );
    var rep_low_gate = try p5rec.evaluateNestedRecGenTrajectories(
        allocator,
        &trajs,
        &horizons,
        4096,
        .{ .fail_closed_on_lower_enc_disp = false },
        .{ .replicates = 100, .seed = 1 },
    );
    defer rep_low_gate.deinit();
    try testing.expect(!rep_low_gate.lower_enc_passed);
    try testing.expect(!rep_low_gate.gate.overall_passed);
}

test "AWSP-P5-G3-G6-HARNESS-7: free-greedy divergence, pre-divergence-only KL, repetition loop detector, direct tok/s & ledger protection" {
    const allocator = testing.allocator;

    // 1. Repetition / stall n-gram loop detector
    const diverse = [_]u32{ 10, 21, 32, 43, 54, 65, 76, 87, 98, 109, 120, 131, 142, 153 };
    try testing.expect(!p5rec.detectRepetitionLoop(&diverse, .{}).detected);

    const single_loop = [_]u32{ 1, 2, 3, 77, 77, 77, 77, 77, 77, 77, 77, 4 };
    const rep1 = p5rec.detectRepetitionLoop(&single_loop, .{});
    try testing.expect(rep1.detected);
    try testing.expectEqual(@as(usize, 1), rep1.ngram_len);
    try testing.expectEqual(@as(?usize, 3), rep1.loop_start_step);
    try testing.expect(rep1.repeat_count >= 8);

    const tri_loop = [_]u32{ 5, 9, 11, 22, 33, 11, 22, 33, 11, 22, 33, 99 };
    const rep3 = p5rec.detectRepetitionLoop(&tri_loop, .{});
    try testing.expect(rep3.detected);
    try testing.expectEqual(@as(usize, 3), rep3.ngram_len);
    try testing.expectEqual(@as(?usize, 2), rep3.loop_start_step);
    try testing.expectEqual(@as(usize, 3), rep3.repeat_count);

    // 2. Closed-loop free-greedy divergence & PRE-DIVERGENCE-ONLY KL isolation!
    // Tokens match at steps 0, 1, 2; first diverge at step 3 (40 vs 41); steps 4, 5 are POST-divergence!
    const h_toks = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const r_toks = [_]u32{ 10, 20, 30, 41, 99, 88 };
    const h_lats = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0, 15.0 };
    const r_lats = [_]f64{ 8.0, 8.5, 9.0, 9.5, 10.0, 20.0 };

    // Construct per-step logits:
    // - Steps 0..2: identical logits (KL == 0.0)
    // - Step 3 (divergence step, still shared causal history): slight difference (small finite KL)
    // - Steps 4..5 (POST-divergence): extreme wild logits AND NaN! Because `analyzeFreeGreedyPair`
    //   MUST NEVER compare distributions after `first_divergence_step`, steps 4..5 MUST NOT even be touched!
    const lg_same = [_]f32{ 2.0, 0.0, -1.0 };
    const lg_div_h = [_]f32{ 2.0, 1.9, -1.0 };
    const lg_div_r = [_]f32{ 1.9, 2.0, -1.0 };
    const lg_poison = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };

    const h_logits = [_][]const f32{ &lg_same, &lg_same, &lg_same, &lg_div_h, &lg_poison, &lg_poison };
    const r_logits = [_][]const f32{ &lg_same, &lg_same, &lg_same, &lg_div_r, &lg_poison, &lg_poison };

    const pair = try p5rec.analyzeFreeGreedyPair(
        allocator,
        "free_win_0",
        1024,
        .{
            .tokens = &h_toks,
            .stop_reason = .max_new_tokens,
            .first_token_latency_ms = 55.0,
            .total_decode_ms = 75.0,
            .step_latencies_ms = &h_lats,
        },
        .{
            .tokens = &r_toks,
            .stop_reason = .max_new_tokens,
            .first_token_latency_ms = 50.0,
            .total_decode_ms = 60.0,
            .step_latencies_ms = &r_lats,
            .lower_enc_decode_dispatches = 0,
        },
        &h_logits,
        &r_logits,
        null,
        .{},
        true,
    );

    try testing.expectEqual(@as(usize, 3), pair.exact_matched_prefix_len);
    try testing.expectEqual(@as(?usize, 3), pair.first_divergence_step);
    // Shared-history KL steps == 4 (steps 0, 1, 2, 3); post-divergence steps 4..5 NEVER touched!
    try testing.expectEqual(@as(usize, 4), pair.pre_div_kl_steps);
    try testing.expect(std.math.isFinite(pair.pre_div_mean_kl));
    try testing.expect(pair.pre_div_mean_kl > 0.0 and pair.pre_div_mean_kl < 0.05);
    // Direct tok/s computed from ACTUAL emitted tokens (6 tokens / 60ms = 100 tok/s for RecGen).
    try testing.expectApproxEqAbs(@as(f64, 100.0), pair.rec_direct_tok_s, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 80.0), pair.hier_direct_tok_s, 1e-9);
    try testing.expect(pair.rec_step_p95_ms > pair.rec_step_p50_ms);
    try testing.expect(pair.lower_enc_passed);

    // 3. Free-greedy lower_enc_disp > 0 fails closed!
    try testing.expectError(
        error.LowerEncoderDispatchedInRecGen,
        p5rec.analyzeFreeGreedyPair(
            allocator,
            "free_win_bad",
            1024,
            .{
                .tokens = &h_toks,
                .stop_reason = .eos,
                .first_token_latency_ms = 10.0,
                .total_decode_ms = 20.0,
                .step_latencies_ms = &h_lats,
            },
            .{
                .tokens = &h_toks,
                .stop_reason = .eos,
                .first_token_latency_ms = 10.0,
                .total_decode_ms = 20.0,
                .step_latencies_ms = &r_lats,
                .lower_enc_decode_dispatches = 2,
            },
            null,
            null,
            null,
            .{},
            true,
        ),
    );

    // 4. Phase IV ledger protection & confirmation lock enforcement in G6
    const io = testing.io;
    try testing.expectError(
        error.Phase4LedgerProtected,
        p5rec.validateG6RunPolicy(allocator, io, .{ .ledger_out_path = "docs/experiments/wsp/phase4_ledger.jsonl" }, null),
    );
    try testing.expectError(
        error.DrafterMustBeDisabled,
        p5rec.validateG6RunPolicy(allocator, io, .{ .load_drafter = true }, null),
    );
    try testing.expectError(
        error.ConfirmationRequiresPromotionLock,
        p5rec.validateG6RunPolicy(allocator, io, .{ .partition = .confirmation, .promotion_lock_path = null }, null),
    );

    // 5. Verify atomic Phase V ledger append via phase5_lock works on a temporary test ledger under zig-out
    const test_ledger = "zig-out/test-p5-g3-g6-ledger.jsonl";
    std.Io.Dir.cwd().deleteFile(io, test_ledger) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, test_ledger) catch {};
    const rec_json = "{\"run_id\":\"p5_g6_unit_atomic\",\"gate\":\"P5-G6\",\"status\":\"PASS\"}";
    try p5l.appendLedgerLineAtomic(allocator, io, test_ledger, rec_json, true);
    try testing.expectError(error.DuplicateLedgerRunId, p5l.appendLedgerLineAtomic(allocator, io, test_ledger, rec_json, true));
}

test "AWSP-P5-G3-G6-HARNESS-8: confirmation lock run_id & OP enforcement, explicit horizon fail-closed & RFRT W/B mismatch guard" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Real promotion lock roundtrip verifying run_id + full OP binding in G3 & G6
    const lock_path = "zig-out/test-p5-g3-g6-promo-lock.json";
    const ledger_path = "zig-out/test-p5-g3-g6-confirm-ledger.jsonl";
    std.Io.Dir.cwd().deleteFile(io, lock_path) catch {};
    std.Io.Dir.cwd().deleteFile(io, ledger_path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, lock_path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, ledger_path) catch {};

    const hex_a: [64]u8 = @splat('a');
    const hex_b: [64]u8 = @splat('b');
    const hex_c: [64]u8 = @splat('c');
    const suites = [_]p5l.SuiteLockEntry{.{
        .suite_name = "confirm_4k",
        .window_count = 16,
        .prompt_len = 3072,
        .cont_len = 1024,
        .role_mask_sha256 = hex_a,
        .combined_window_sha256 = hex_b,
        .combined_prompt_sha256 = hex_c,
        .combined_target_sha256 = hex_a,
        .require_full_suite = true,
    }};
    const lock_spec = p5l.PromotionLockSpec{
        .build_git_sha = "1cda8a0abcdef",
        .build_flags = "-Doptimize=ReleaseFast",
        .binary_sha256 = hex_a,
        .native_rfrt_full_sha256 = hex_b,
        .native_rfrt_manifest_sha256 = hex_c,
        .candidate_rfrt_full_sha256 = hex_a,
        .candidate_rfrt_manifest_sha256 = hex_b,
        .tokenizer_sha256 = hex_a,
        .tokenizer_config_sha256 = hex_b,
        .chat_template_sha256 = hex_c,
        .chat_format_version = "qwen38_native_jinja_v2",
        .dev_selection_criterion = "pareto_min_rel_ppl",
        .source_manifest_sha256 = hex_a,
        .confirm_manifest_sha256 = hex_b,
        .tokens_bin_sha256 = hex_c,
        .role_masks_bin_sha256 = hex_a,
        .required_suites = &suites,
        .op = .{
            .prefill_mode = "causal_group_frontier",
            .decode_mode = "rec_gen",
            .swa_window = 512,
            .block_size = 16,
            .recall_k = 16,
            .adaptive_policy = "fixed",
            .router_mode = "mean_key_q",
            .router_refresh_interval = 16,
            .router_inv_temp_milli = 4000,
            .router_min_layer_frac_milli = 350,
            .bg_mode = "hier_adaptive",
            .bg_adaptive_top_m = 32,
            .bg_log_w_bias_milli = 0,
            .recall_repr_mode = "compressed_kv_int8",
            .recall_halo_blocks = 1,
            .recall_kv_cache_cap_mib = 256,
            .native_kv_precision = "f32",
            .weight_quantization = "hint8_pc",
            .use_fused_hint8_decode = true,
            .recgen_cadence = 4,
            .seed = 2026_1216,
            .measurement_mode = "direct_monotonic",
            .load_drafter = false,
            .p5_group_q = 64,
            .p5_router_mode = "legacy",
            .p5_cache_policy = "stratified_coverage",
            .p5_miss_policy = "demote_to_bg_summary",
            .release_lower_enc_weights = true,
        },
        .expected_run_id = "p5_confirm_run_001",
        .expected_ledger_path = ledger_path,
    };
    const lock_sha = try p5l.writePromotionLockFile(allocator, io, lock_path, &lock_spec);

    // G3 matching confirmation config (both exact & suite-qualified run_id) passes and returns canonical lock SHA.
    const g3_ok = p5ret.G3NeedleCliConfig{
        .partition = .confirmation,
        .promotion_lock_path = lock_path,
        .ledger_out_path = ledger_path,
        .run_id = "p5_confirm_run_001:g3_needles_4k",
        .n_trials = 100,
        .swa_window = 512,
        .block_size = 16,
        .recall_k = 16,
        .router_mode = .mean_key_q,
        .router_refresh_interval = 16,
        .router_inv_temp = 4.0,
        .router_min_layer_frac = 0.35,
        .bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 32,
        .bg_log_w_bias = 0.0,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_halo_blocks = 1,
        .recall_kv_cache_cap_mib = 256,
        .native_kv_precision = .f32,
        .use_fused_hint8_decode = true,
        .seed = 2026_1216,
        .load_drafter = false,
        .p5_prefill_mode = .causal_group_frontier,
        .p5_group_q = 64,
        .p5_swa_w = 512,
        .p5_router_mode = .legacy,
        .p5_cache_policy = .stratified_coverage,
        .p5_miss_policy = .demote_to_bg_summary,
        .release_lower_enc_weights = true,
    };
    const g3_sha = (try p5ret.validateG3RunPolicy(allocator, io, g3_ok, null)).?;
    try testing.expectEqualStrings(&lock_sha, &g3_sha);

    // G3 mismatches MUST fail closed!
    var g3_bad_run = g3_ok;
    g3_bad_run.run_id = "p5_confirm_wrong_id";
    try testing.expectError(error.RunIdMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_run, null));
    g3_bad_run.run_id = "p5_confirm_run_001:";
    try testing.expectError(error.RunIdMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_run, null));

    var g3_bad_k = g3_ok;
    g3_bad_k.recall_k = 8;
    try testing.expectError(error.OperatingPointMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_k, null));

    var g3_bad_w = g3_ok;
    g3_bad_w.swa_window = 128;
    g3_bad_w.p5_swa_w = 128;
    try testing.expectError(error.OperatingPointMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_w, null));

    var g3_bad_q = g3_ok;
    g3_bad_q.p5_group_q = 32;
    try testing.expectError(error.OperatingPointMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_q, null));

    var g3_bad_cp = g3_ok;
    g3_bad_cp.p5_cache_policy = .recency_ring;
    try testing.expectError(error.OperatingPointMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_cp, null));

    var g3_bad_mp = g3_ok;
    g3_bad_mp.p5_miss_policy = .stateless_halo_fallback;
    try testing.expectError(error.OperatingPointMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_mp, null));

    var g3_bad_seed = g3_ok;
    g3_bad_seed.seed = 999;
    try testing.expectError(error.OperatingPointMismatch, p5ret.validateG3RunPolicy(allocator, io, g3_bad_seed, null));

    // G6 matching confirmation config (with distinct qualified run_id under same lock!) passes and mismatches fail closed!
    const g6_ok = p5rec.G6RecGenCliConfig{
        .partition = .confirmation,
        .promotion_lock_path = lock_path,
        .ledger_out_path = ledger_path,
        .run_id = "p5_confirm_run_001:g6_recgen_4k",
        .eval_windows_limit = 0,
        .recall_k = 16,
        .router_mode = .mean_key_q,
        .router_refresh_interval = 16,
        .router_inv_temp = 4.0,
        .router_min_layer_frac = 0.35,
        .bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 32,
        .bg_log_w_bias = 0.0,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_halo_blocks = 1,
        .recall_kv_cache_cap_mib = 256,
        .native_kv_precision = .f32,
        .use_fused_hint8_decode = true,
        .seed = 2026_1216,
        .load_drafter = false,
        .p5_prefill_mode = .causal_group_frontier,
        .p5_group_q = 64,
        .p5_swa_w = 512,
        .p5_router_mode = .legacy,
        .p5_cache_policy = .stratified_coverage,
        .p5_miss_policy = .demote_to_bg_summary,
        .release_lower_enc_weights = true,
    };
    const g6_sha = (try p5rec.validateG6RunPolicy(allocator, io, g6_ok, null)).?;
    try testing.expectEqualStrings(&lock_sha, &g6_sha);

    // Record G3 run_id in ledger -> G3 duplicate MUST fail while distinct G6 run_id STILL passes!
    try p5l.appendLedgerLineAtomic(allocator, io, ledger_path, "{\"run_id\":\"p5_confirm_run_001:g3_needles_4k\",\"status\":\"PASS\"}", true);
    try testing.expectError(error.DuplicateLedgerRunId, p5ret.validateG3RunPolicy(allocator, io, g3_ok, null));
    _ = try p5rec.validateG6RunPolicy(allocator, io, g6_ok, null);

    var g6_bad_run = g6_ok;
    g6_bad_run.run_id = "wrong_run";
    try testing.expectError(error.RunIdMismatch, p5rec.validateG6RunPolicy(allocator, io, g6_bad_run, null));

    var g6_bad_router = g6_ok;
    g6_bad_router.router_mode = .quest_hybrid;
    try testing.expectError(error.OperatingPointMismatch, p5rec.validateG6RunPolicy(allocator, io, g6_bad_router, null));

    var g6_bad_w = g6_ok;
    g6_bad_w.p5_swa_w = 128;
    try testing.expectError(error.OperatingPointMismatch, p5rec.validateG6RunPolicy(allocator, io, g6_bad_w, null));

    var g6_bad_q = g6_ok;
    g6_bad_q.p5_group_q = 32;
    try testing.expectError(error.OperatingPointMismatch, p5rec.validateG6RunPolicy(allocator, io, g6_bad_q, null));

    var g6_bad_cp = g6_ok;
    g6_bad_cp.p5_cache_policy = .recency_ring;
    try testing.expectError(error.OperatingPointMismatch, p5rec.validateG6RunPolicy(allocator, io, g6_bad_cp, null));

    var g6_bad_mp = g6_ok;
    g6_bad_mp.p5_miss_policy = .stateless_halo_fallback;
    try testing.expectError(error.OperatingPointMismatch, p5rec.validateG6RunPolicy(allocator, io, g6_bad_mp, null));

    var g6_bad_subset = g6_ok;
    g6_bad_subset.eval_windows_limit = 4;
    try testing.expectError(error.IncompleteConfirmationSubsetForbidden, p5rec.validateG6RunPolicy(allocator, io, g6_bad_subset, null));

    // 2. Explicit vs default nested-horizon resolution (NO silent dropping of explicit horizons!)
    const req_h = [_]usize{ 64, 256, 512, 1024, 2048 };
    try testing.expectError(
        error.SilentTruncationForbidden,
        p5rec.resolveNestedHorizons(allocator, &req_h, true, 1024, 1024, 4096),
    );
    try testing.expectError(
        error.SilentTruncationForbidden,
        p5rec.resolveNestedHorizons(allocator, &.{ 64, 256, 1024 }, true, 3500, 1024, 4096),
    );
    const auto_h = try p5rec.resolveNestedHorizons(allocator, &req_h, false, 1024, 1024, 4096);
    defer allocator.free(auto_h);
    try testing.expectEqualSlices(usize, &.{ 64, 256, 512, 1024 }, auto_h);

    const exp_ok = try p5rec.resolveNestedHorizons(allocator, &.{ 64, 256, 1024 }, true, 1024, 1024, 4096);
    defer allocator.free(exp_ok);
    try testing.expectEqualSlices(usize, &.{ 64, 256, 1024 }, exp_ok);

    // 3. RFRT checkpoint W/B auto-adoption & mismatch fail-closed checks
    const adopted = try p5ret.resolveCheckpointWindowAndBlock(128, false, 16, false, 512, 16);
    try testing.expectEqual(@as(u32, 512), adopted.swa_window);
    try testing.expectEqual(@as(u32, 16), adopted.block_size);

    try testing.expectError(
        error.CheckpointWindowMismatch,
        p5ret.resolveCheckpointWindowAndBlock(128, true, 16, false, 512, 16),
    );
    try testing.expectError(
        error.CheckpointBlockSizeMismatch,
        p5ret.resolveCheckpointWindowAndBlock(512, true, 8, true, 512, 16),
    );
    const stricter = try p5ret.resolveCheckpointWindowAndBlock(1024, true, 16, true, 512, 16);
    try testing.expectEqual(@as(u32, 1024), stricter.swa_window);
    try testing.expectEqual(@as(u32, 16), stricter.block_size);
}
