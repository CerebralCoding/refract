const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const p6c = refract.conversion.phase6_corpus;
const p6n = refract.conversion.phase6_needles;
const p6cap = refract.conversion.phase6_capability;

fn makeDeterministicUniqueTokens(allocator: std.mem.Allocator, seed: u64, len: usize) ![]u32 {
    const out = try allocator.alloc(u32, len);
    var st = seed +% 0x9e3779b97f4a7c15;
    for (0..len) |i| {
        st = (st ^ (st >> 30)) *% 0xbf58476d1ce4e5b9;
        st = (st ^ (st >> 27)) *% 0x94d049bb133111eb;
        st = st ^ (st >> 31);
        out[i] = @intCast(500 + (st % 90_000));
    }
    return out;
}

fn makeNaturalProse(allocator: std.mem.Allocator, seed: u64, num_sentences: usize) ![]u8 {
    const subjects = [_][]const u8{
        "Astronomers", "Hydrologists", "Geologists", "Archivists", "Metallurgists",
        "Cartographers", "Biochemists", "Linguists", "Oceanographers", "Botanists",
    };
    const verbs = [_][]const u8{
        "documented", "reconstructed", "measured", "catalogued", "compared",
        "calibrated", "interpreted", "verified", "mapped", "examined",
    };
    const objects = [_][]const u8{
        "sedimentary layers across northern fjords",
        "seasonal pressure anomalies along coastal ridges",
        "medieval maritime ledger fragments in limestone vaults",
        "crystalline lattice transitions under high thermal gradients",
        "migratory acoustic patterns near abyssal seamounts",
        "dialectal vowel shifts across highland valleys",
        "pollen stratigraphy inside glacial moraine cores",
        "harmonic resonance profiles within copper waveguides",
    };
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    var st = seed +% 0x517cc1b727220a95;
    for (0..num_sentences) |i| {
        st = (st ^ (st >> 30)) *% 0xbf58476d1ce4e5b9;
        const s = subjects[@intCast(st % subjects.len)];
        const v = verbs[@intCast((st >> 8) % verbs.len)];
        const o = objects[@intCast((st >> 16) % objects.len)];
        const yr = 1880 + (st >> 24) % 145;
        try buf.print(allocator, "Record {d}-{d}: {s} carefully {s} {s} during survey {d} (index {x}).\n", .{
            seed % 997, i, s, v, o, yr, st & 0xfffff,
        });
    }
    return try buf.toOwnedSlice(allocator);
}

test "P6-CORPUS: winnowing 13-token w=32 catches 44-token spans past 16K and matches streaming file index" {
    const allocator = testing.allocator;
    const io = testing.io;

    // Prior document length 24,000 tokens (well beyond Phase V's 16,384-token clip blind spot!)
    const prior_toks = try makeDeterministicUniqueTokens(allocator, 0x1001, 24_000);
    defer allocator.free(prior_toks);

    var mem_idx = p6c.WinnowingIndex.init(allocator);
    defer mem_idx.deinit();
    _ = try mem_idx.indexTokens(prior_toks);
    try testing.expect(mem_idx.fingerprintCount() > 500);

    // Copy a 50-token contiguous span from offset 22,100 (past 16K!) into an otherwise fresh doc
    const cand_copied = try makeDeterministicUniqueTokens(allocator, 0x2002, 2000);
    defer allocator.free(cand_copied);
    @memcpy(cand_copied[900..950], prior_toks[22_100..22_150]);

    const ov_copied = mem_idx.checkOverlap(cand_copied);
    try testing.expect(ov_copied.matched_fingerprints >= 1);

    // Completely fresh unrelated document must have 0 winnowing collisions
    const cand_fresh = try makeDeterministicUniqueTokens(allocator, 0x3003, 2000);
    defer allocator.free(cand_fresh);
    const ov_fresh = mem_idx.checkOverlap(cand_fresh);
    try testing.expectEqual(@as(usize, 0), ov_fresh.matched_fingerprints);

    // Streaming binary file parity check across chunk boundaries
    const tmp_dir = "zig-out/test-tmp-phase6-winnow";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    const bin_path = try std.fmt.allocPrint(allocator, "{s}/tokens.bin", .{tmp_dir});
    defer allocator.free(bin_path);
    const raw = try allocator.alloc(u8, prior_toks.len * 4);
    defer allocator.free(raw);
    for (prior_toks, 0..) |t, i| {
        std.mem.writeInt(u32, raw[i * 4 ..][0..4], t, .little);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bin_path, .data = raw });

    var stream_idx = p6c.WinnowingIndex.init(allocator);
    defer stream_idx.deinit();
    const read_cnt = try stream_idx.indexTokenFileStreaming(io, bin_path);
    try testing.expectEqual(@as(u64, prior_toks.len), read_cnt);
    try testing.expectEqual(mem_idx.fingerprintCount(), stream_idx.fingerprintCount());
    const ov_stream = stream_idx.checkOverlap(cand_copied);
    try testing.expectEqual(ov_copied.matched_fingerprints, ov_stream.matched_fingerprints);
}

test "P6-CORPUS: model-agnostic degeneracy filter rejects boilerplate and passes natural prose/code" {
    const allocator = testing.allocator;

    // 1. Natural prose passes
    const good_text = try makeNaturalProse(allocator, 42, 40);
    defer allocator.free(good_text);
    const good_toks = try makeDeterministicUniqueTokens(allocator, 42, 600);
    defer allocator.free(good_toks);
    const v_good = try p6c.evaluateDegeneracy(allocator, .dolma_books, good_text, good_toks, p6c.FROZEN_DEGENERACY_CONFIG);
    try testing.expect(v_good.passed);
    try testing.expectEqual(p6c.DegeneracyRejectReason.pass, v_good.reason);

    // 2. Repeated-line boilerplate rejected
    var rep_lines: std.ArrayList(u8) = .empty;
    defer rep_lines.deinit(allocator);
    for (0..80) |_| {
        try rep_lines.appendSlice(allocator, "AUTO_GENERATED_HEADER_LINE_CONSTANT_VALUE_0001\n");
    }
    const v_lines = try p6c.evaluateDegeneracy(allocator, .code, rep_lines.items, good_toks, p6c.FROZEN_DEGENERACY_CONFIG);
    try testing.expect(!v_lines.passed);
    try testing.expectEqual(p6c.DegeneracyRejectReason.repeated_lines, v_lines.reason);

    // 3. Low unique-token 4K block inside a longer doc rejected (catches PPL~1.000 tail tables!)
    const bad_block_toks = try allocator.alloc(u32, 8192);
    defer allocator.free(bad_block_toks);
    for (0..4096) |i| bad_block_toks[i] = @intCast(1000 + i); // healthy first 4K
    for (4096..8192) |i| bad_block_toks[i] = @intCast(50 + (i % 10)); // degenerate second 4K!
    const v_uniq = try p6c.evaluateDegeneracy(allocator, .code, good_text, bad_block_toks, p6c.FROZEN_DEGENERACY_CONFIG);
    try testing.expect(!v_uniq.passed);
    try testing.expectEqual(p6c.DegeneracyRejectReason.low_unique_token_block, v_uniq.reason);

    // 4. Numeric CSV table rejected
    var csv_dump: std.ArrayList(u8) = .empty;
    defer csv_dump.deinit(allocator);
    for (0..60) |i| {
        try csv_dump.print(allocator, "{d},0.1234,9.8765,{d},42.001,7.319\n", .{ i, i * 17 });
    }
    const v_csv = try p6c.evaluateDegeneracy(allocator, .code, csv_dump.items, good_toks, p6c.FROZEN_DEGENERACY_CONFIG);
    try testing.expect(!v_csv.passed);
    try testing.expectEqual(p6c.DegeneracyRejectReason.numeric_or_punct_table, v_csv.reason);
}

test "P6-CORPUS: protected P1-P5 historical paths rejected fail-closed" {
    try testing.expectError(error.ProtectedHistoricalPath, p6c.validatePhase6OutputPath("docs/experiments/wsp/phase5_ledger.jsonl"));
    try testing.expectError(error.ProtectedHistoricalPath, p6c.validatePhase6OutputPath("docs/experiments/wsp/phase5_promotion_lock.json"));
    try testing.expectError(error.ProtectedHistoricalPath, p6c.validatePhase6OutputPath("zig-out/phase5-confirm/confirm_manifest.json"));
    try testing.expectError(error.ProtectedHistoricalPath, p6c.validatePhase6OutputPath("zig-out/hf-cache/refract-phase4/manifests/dev_manifest.json"));
    try p6c.validatePhase6OutputPath("zig-out/phase6-corpus");
}

test "P6-CORPUS: 3-way split-before-windowing, P1-P5 exclusion, non-packed long context & >=3 domains" {
    const allocator = testing.allocator;
    const io = testing.io;

    const tmp_dir = "zig-out/test-tmp-phase6-builder";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    // Seed P1-P5 prior exclusion with 1 blocked doc_id, 1 blocked group, and 1 prior token doc
    var prior = p6c.Phase6PriorExclusionIndex.init(allocator);
    defer prior.deinit();
    const leaked_toks = try makeDeterministicUniqueTokens(allocator, 0x9999, 2000);
    defer allocator.free(leaked_toks);
    try prior.addPriorDocument("prior_doc_0", "doc:prior_grp_0", null, null, leaked_toks);

    // Build 36 distinct clean synthetic docs across 3 coherent domains (`dolma_books`, `scientific_papers`, `code`)
    // plus 2 intentionally leaked candidates that MUST be rejected!
    var cands: std.ArrayList(p6c.CandidateDocument) = .empty;
    defer cands.deinit(allocator);
    var owned_texts: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_texts.items) |s| allocator.free(s);
        owned_texts.deinit(allocator);
    }
    var owned_ids: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_ids.items) |s| allocator.free(s);
        owned_ids.deinit(allocator);
    }
    var owned_toks: std.ArrayList([]u32) = .empty;
    defer {
        for (owned_toks.items) |s| allocator.free(s);
        owned_toks.deinit(allocator);
    }

    const doms = [_]p6c.Phase6Domain{ .dolma_books, .scientific_papers, .code };
    // Create 15 docs per domain (45 total) so fit, dev, and holdout each get >=1 doc per domain!
    for (doms, 0..) |dom, di| {
        for (0..15) |j| {
            const idx = di * 100 + j;
            const txt = try makeNaturalProse(allocator, 1000 + idx, 35);
            try owned_texts.append(allocator, txt);
            const id = try std.fmt.allocPrint(allocator, "p6_synth_{s}_{d}", .{ @tagName(dom), j });
            try owned_ids.append(allocator, id);
            const toks = try makeDeterministicUniqueTokens(allocator, 50_000 + idx, 1600);
            try owned_toks.append(allocator, toks);
            try cands.append(allocator, .{
                .doc_id = id,
                .group_kind = .document_id,
                .raw_group_key = id,
                .domain = dom,
                .source_repo = "synthetic-test",
                .source_revision = "rev-test",
                .license = "odc-by",
                .raw_text = txt,
                .pre_tokens = toks,
            });
        }
    }

    // Add a candidate with a 60-token copied span from `leaked_toks` (must be caught by winnowing!)
    const sneak_txt = try makeNaturalProse(allocator, 7777, 35);
    try owned_texts.append(allocator, sneak_txt);
    const sneak_toks = try makeDeterministicUniqueTokens(allocator, 88_888, 1600);
    try owned_toks.append(allocator, sneak_toks);
    @memcpy(sneak_toks[400..460], leaked_toks[1200..1260]);
    try cands.append(allocator, .{
        .doc_id = "p6_sneak_copy",
        .group_kind = .document_id,
        .raw_group_key = "p6_sneak_copy",
        .domain = .dolma_books,
        .source_repo = "synthetic-test",
        .source_revision = "rev-test",
        .license = "odc-by",
        .raw_text = sneak_txt,
        .pre_tokens = sneak_toks,
    });

    const test_suites = [_]p6c.Phase6SuiteSpec{
        .{ .id = .ctx_1k, .name = "1k", .prompt_len = 1024, .cont_len = 512, .target_windows = 6, .allow_packed_chat = false, .min_required_domains = 3 },
    };

    var summary = try p6c.buildPhase6CorpusFromCandidates(allocator, io, .{
        .out_dir = tmp_dir,
        .enforce_min_128k_domains = false,
        .seal_holdout_readonly = true,
        .suites = &test_suites,
    }, &prior, null, cands.items);
    defer summary.deinit(allocator);

    try testing.expect(summary.disjointness.isZeroLeak());
    try testing.expectEqual(@as(usize, 1), summary.rejections[p6c.Phase6Domain.dolma_books.idx()].rejected_prior_winnow);
    try testing.expect(summary.accepted_by_partition[p6c.Phase6Partition.fit.idx()] > 0);
    try testing.expect(summary.accepted_by_partition[p6c.Phase6Partition.dev.idx()] > 0);
    try testing.expect(summary.accepted_by_partition[p6c.Phase6Partition.holdout.idx()] > 0);

    // Verify dev manifest reloads cleanly with full hash verification and sources.json contains zero raw prose!
    const dev_man_path = try std.fmt.allocPrint(allocator, "{s}/phase6_dev_manifest.json", .{tmp_dir});
    defer allocator.free(dev_man_path);
    const loaded = try p6c.loadPhase6ManifestSuite(allocator, io, dev_man_path, "1k", false);
    defer {
        for (loaded) |*w| w.deinit(allocator);
        allocator.free(loaded);
    }
    try testing.expect(loaded.len >= 3);

    // Holdout manifest MUST fail closed when `allow_holdout = false`, and succeed when `allow_holdout = true`!
    const hold_man_path = try std.fmt.allocPrint(allocator, "{s}/phase6_holdout_manifest.json", .{tmp_dir});
    defer allocator.free(hold_man_path);
    try testing.expectError(error.HoldoutAccessForbidden, p6c.loadPhase6ManifestSuite(allocator, io, hold_man_path, "1k", false));
    const loaded_hold = try p6c.loadPhase6ManifestSuite(allocator, io, hold_man_path, "1k", true);
    defer {
        for (loaded_hold) |*w| w.deinit(allocator);
        allocator.free(loaded_hold);
    }
    try testing.expect(loaded_hold.len >= 1);

    // Tampering with tokens.bin MUST fail closed with `ManifestHashMismatch`!
    const tok_bin_path = try std.fmt.allocPrint(allocator, "{s}/tokens.bin", .{tmp_dir});
    defer allocator.free(tok_bin_path);
    const tok_orig = try std.Io.Dir.cwd().readFileAlloc(io, tok_bin_path, allocator, .unlimited);
    defer allocator.free(tok_orig);
    if (tok_orig.len > 0) {
        var b_i: usize = 0;
        while (b_i < tok_orig.len) : (b_i += 128) {
            tok_orig[b_i] ^= 0xff;
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_bin_path, .data = tok_orig });
        try testing.expectError(error.ManifestHashMismatch, p6c.loadPhase6ManifestSuite(allocator, io, dev_man_path, "1k", false));
    }

    const src_path = try std.fmt.allocPrint(allocator, "{s}/sources.json", .{tmp_dir});
    defer allocator.free(src_path);
    const src_bytes = try std.Io.Dir.cwd().readFileAlloc(io, src_path, allocator, .unlimited);
    defer allocator.free(src_bytes);
    try testing.expect(std.mem.indexOf(u8, src_bytes, "sedimentary layers") == null);
}

test "P6-CORPUS: hard needle generator enforces sink/local/Gt exclusion, B=16 straddling, opaque nonces & shared-prefix group IDs" {
    const allocator = testing.allocator;

    // Build 12 distinct haystack documents across 3 domains
    var docs: [12]p6n.HaystackSourceDoc = undefined;
    var doc_toks: [12][]u32 = undefined;
    var doc_gids: [12][]u8 = undefined;
    const doms = [_]p6c.Phase6Domain{ .dolma_books, .scientific_papers, .code };
    for (0..12) |i| {
        doc_toks[i] = try makeDeterministicUniqueTokens(allocator, 9000 + i, 3000);
        doc_gids[i] = try std.fmt.allocPrint(allocator, "doc:p6_dev_haystack_{d}", .{i});
        docs[i] = .{
            .source_group_id = doc_gids[i],
            .domain = doms[i % doms.len],
            .tokens = doc_toks[i],
        };
    }
    defer for (0..12) |i| {
        allocator.free(doc_toks[i]);
        allocator.free(doc_gids[i]);
    };

    const enc = p6n.TextEncoder{ .synthetic_word = .{} };
    var dev_suite = try p6n.generateHardNeedleSuite(allocator, enc, &docs, .{
        .partition = .dev,
        .seed = p6n.DEFAULT_DEV_SEED,
        .prompt_len = 2048,
        .num_trials = 96,
        .swa_window = 512,
        .block_size = 16,
        .pinned_sink_blocks = 1,
        .queries_per_prefix = 2,
        .enforce_min_trials = true,
    });
    defer dev_suite.deinit(allocator);

    try testing.expectEqual(@as(usize, 96), dev_suite.trials.len);
    // Both block-straddling AND intra-block value placements must occur!
    try testing.expect(dev_suite.straddling_trial_count > 10);
    try testing.expect(dev_suite.non_straddling_trial_count > 10);

    var cat_counts: [p6n.NeedleCategory.ALL.len]usize = @splat(0);
    var saw_before_dist = false;
    var saw_between_dist = false;
    var saw_after_dist = false;
    var saw_spread_multi = false;

    for (dev_suite.trials) |tr| {
        cat_counts[tr.category.idx()] += 1;
        try testing.expectEqual(@as(usize, 2048), tr.prompt_tokens.len);
        try testing.expect(tr.required_blocks.len > 0);
        try testing.expect(tr.key_blocks.len > 0);
        try testing.expect(tr.value_blocks.len > 0);

        // Strict sink + local + decode-gap G_t exclusion on EVERY block & EVERY needle token!
        for (tr.needles) |nr| {
            try testing.expect(nr.full_span.start_tok >= tr.pinned_sink_blocks * tr.block_size);
            try testing.expect(nr.full_span.end_tok < tr.prompt_tokens.len - tr.swa_window);
        }
        for (tr.required_blocks) |b| {
            try testing.expect(b >= tr.pinned_sink_blocks);
            try testing.expect(b < tr.eligible_blocks_at_end);
        }

        // Verify multi_needle_spread actually spreads across distant strata (gap >> 32 tokens!)
        if (tr.category == .multi_needle_spread and tr.needles.len >= 2) {
            const gap = tr.needles[1].full_span.start_tok - tr.needles[0].full_span.end_tok;
            if (gap >= 128) saw_spread_multi = true;
        }
        for (tr.distractors) |dr| {
            switch (dr.relative_pos) {
                .before_first => saw_before_dist = true,
                .between_needles => saw_between_dist = true,
                .after_last => saw_after_dist = true,
            }
        }
    }

    // All 8 categories equally represented (12 each in 96 trials)
    for (cat_counts) |c| try testing.expectEqual(@as(usize, 12), c);
    try testing.expect(saw_spread_multi);
    try testing.expect(saw_before_dist);
    try testing.expect(saw_between_dist);
    try testing.expect(saw_after_dist);

    // Distinct queries over same prefix share the exact same canonical source_group_id!
    try testing.expectEqualStrings(dev_suite.trials[0].source_group_id, dev_suite.trials[1].source_group_id);
    try testing.expect(!std.mem.eql(u8, dev_suite.trials[0].expected_answer, dev_suite.trials[1].expected_answer));

    // Holdout suite with holdout seed has completely disjoint nonces & different suite_sha256
    var hold_suite = try p6n.generateHardNeedleSuite(allocator, enc, &docs, .{
        .partition = .holdout,
        .seed = p6n.DEFAULT_HOLDOUT_SEED,
        .prompt_len = 2048,
        .num_trials = 96,
        .swa_window = 512,
        .block_size = 16,
        .pinned_sink_blocks = 1,
        .queries_per_prefix = 2,
        .enforce_min_trials = true,
    });
    defer hold_suite.deinit(allocator);
    try testing.expect(!std.mem.eql(u8, &dev_suite.suite_sha256, &hold_suite.suite_sha256));
    try testing.expect(!std.mem.eql(u8, dev_suite.trials[0].expected_answer, hold_suite.trials[0].expected_answer));
}

test "P6-CORPUS: capability parser handles thinking tags, Markdown/LaTeX, fractions/units & rejects hedging/truncation" {
    const r42 = p6cap.RationalVal.init(42, 1).?;
    const r1234 = p6cap.RationalVal.init(1234, 1).?;
    const r7_12 = p6cap.RationalVal.init(7, 12).?;

    // 1. Thinking + bold ANSWER + boxed LaTeX passes (ignores wrong scratchpad 999 inside <think>)
    const res1 = p6cap.verifyMathResponse("<think>maybe 999, let me recheck: 6*7=42</think>\n\n**ANSWER**: $\\boxed{42}$", r42, false, true);
    try testing.expect(res1.passed);
    try testing.expectEqual(p6cap.ParseStatus.ok, res1.status);

    // 2. Unclosed <think> (truncated inside thinking) MUST fail closed even if scratchpad has ANSWER: 42!
    const res_trunc = p6cap.verifyMathResponse("<think>draft ANSWER: 42 still checking", r42, false, true);
    try testing.expect(!res_trunc.passed);
    try testing.expectEqual(p6cap.ParseStatus.truncated_in_think, res_trunc.status);

    // 3. LaTeX fraction, plain fraction, commas + single unit suffix pass
    try testing.expect(p6cap.verifyMathResponse("Step 1...\nANSWER: $\\frac{7}{12}$", r7_12, true, false).passed);
    try testing.expect(p6cap.verifyMathResponse("ANSWER: **14/24**.", r7_12, true, false).passed);
    try testing.expect(p6cap.verifyMathResponse("ANSWER: 1,234 credits.", r1234, false, false).passed);

    // 4. Multi-answer hedging MUST be strictly rejected!
    const res_hedge1 = p6cap.verifyMathResponse("ANSWER: 42 or 43", r42, false, false);
    try testing.expect(!res_hedge1.passed);
    try testing.expectEqual(p6cap.ParseStatus.hedging_rejected, res_hedge1.status);

    const res_hedge2 = p6cap.verifyMathResponse("ANSWER: 42 / 99", r42, false, false);
    try testing.expect(!res_hedge2.passed);

    const res_hedge3 = p6cap.verifyMathResponse("ANSWER: 42 and 17", r42, false, false);
    try testing.expect(!res_hedge3.passed);

    // 5. Code answers tolerate Markdown bold, backticks, LaTeX \log, trailing period
    try testing.expect(p6cap.verifyCodeResponse("<think>trace</think>\n**ANSWER:** `LINE 4`.", "LINE 4", true).passed);
    try testing.expect(p6cap.verifyCodeResponse("ANSWER: $O(n \\log n)$.", "O(n log n)", false).passed);
    try testing.expect(!p6cap.verifyCodeResponse("ANSWER: LINE 4 or LINE 5", "LINE 4", false).passed);
}

test "P6-CORPUS: upgraded 2K-8K grounded QA places all evidence outside W=512 & sink block 0; dev vs holdout disjoint" {
    const allocator = testing.allocator;
    const enc = p6n.TextEncoder{ .synthetic_word = .{} };

    var dev_suite = try p6cap.generatePhase6CapabilitySuite(allocator, enc, .{
        .partition = .dev,
        .seed = p6cap.DEFAULT_DEV_CAP_SEED,
        .thinking_mode = .thinking_low,
        .tasks_per_category = 8,
        .long_qa_prompt_tokens = 2048,
        .swa_window = 512,
        .block_size = 16,
        .pinned_sink_blocks = 1,
    });
    defer dev_suite.deinit(allocator);

    var hold_suite = try p6cap.generatePhase6CapabilitySuite(allocator, enc, .{
        .partition = .holdout,
        .seed = p6cap.DEFAULT_HOLDOUT_CAP_SEED,
        .thinking_mode = .thinking_low,
        .tasks_per_category = 8,
        .long_qa_prompt_tokens = 2048,
        .swa_window = 512,
        .block_size = 16,
        .pinned_sink_blocks = 1,
    });
    defer hold_suite.deinit(allocator);

    try testing.expectEqual(@as(usize, 32), dev_suite.tasks.len);
    try testing.expect(!std.mem.eql(u8, &dev_suite.lock_meta.task_set_sha256, &hold_suite.lock_meta.task_set_sha256));

    var long_qa_checked: usize = 0;
    for (dev_suite.tasks) |t| {
        if (t.category == .long_grounded_qa) {
            long_qa_checked += 1;
            try testing.expect(t.verified_prompt_tokens >= 2048);
            try testing.expectEqual(@as(usize, 3), t.evidence_spans.len);
            const elig_blocks = p6n.eligibleRecallBlockCount((t.verified_prompt_tokens - 1) / 16, 16, 512);
            for (t.evidence_spans) |sp| {
                try testing.expect(sp.start_tok >= 32); // strictly outside pinned sink block 0 + chat prefix margin
                try testing.expect(sp.end_tok < t.verified_prompt_tokens - 512); // strictly outside W=512!
                try testing.expect(sp.end_tok < elig_blocks * 16); // strictly outside decode mid-block gap G_t!
            }
        }
    }
    try testing.expectEqual(@as(usize, 8), long_qa_checked);
}

test "P6-CORPUS: native-only calibration band gate catches floor/ceiling/truncation traps and passes 25-90% band" {
    // 1. Healthy in-band Native dev outcomes (60% across all 4 categories, 0% truncation)
    var good_out: [40]p6cap.TaskRunTelemetry = undefined;
    for (0..40) |i| {
        const cat = p6cap.CapabilityCategory.ALL[i / 10];
        const j = i % 10;
        good_out[i] = .{
            .task_id = i,
            .category = cat,
            .passed = (j < 6),
            .status = if (j < 6) .ok else .wrong_value,
            .thinking_tokens = 80,
            .answer_tokens = 12,
            .total_emitted_tokens = 92,
            .hit_stop_token = true,
            .truncated_at_budget = false,
        };
    }
    const rep_ok = p6cap.evaluateNativeCalibrationBand(&good_out, .{});
    try testing.expect(rep_ok.all_categories_in_band);

    // 2. Floor trap on math (0/10) + ceiling trap on grounded_qa (10/10) MUST fail closed!
    var bad_out = good_out;
    for (0..10) |j| bad_out[j].passed = false; // math = 0%
    for (30..40) |j| bad_out[j].passed = true; // long_grounded_qa = 100%
    const rep_bad = p6cap.evaluateNativeCalibrationBand(&bad_out, .{});
    try testing.expect(!rep_bad.all_categories_in_band);
    try testing.expect(rep_bad.per_category[p6cap.CapabilityCategory.math.idx()].floor_trapped);
    try testing.expect(rep_bad.per_category[p6cap.CapabilityCategory.long_grounded_qa.idx()].ceiling_trapped);
}

test "P6-CORPUS-disk-guard: statvfs floor, directory budget, and fail-closed acquisition cleanup" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Free-space floor succeeds for 1 MiB (both existing dir and non-existent nested target path).
    const avail_cwd = try p6c.checkAvailableDiskSpaceBytes(".", 1024 * 1024);
    try testing.expect(avail_cwd >= 1024 * 1024);
    const avail_nested = try p6c.checkAvailableDiskSpaceBytes("zig-out/nonexistent-disk-guard-probe/sub/out.rfrt", 1024 * 1024);
    try testing.expect(avail_nested >= 1024 * 1024);

    // 2. Impossibly large floor MUST fail closed with InsufficientDiskSpace.
    try testing.expectError(
        error.InsufficientDiskSpace,
        p6c.checkAvailableDiskSpaceBytes(".", std.math.maxInt(u64) / 2),
    );

    // 3. Protected & non-acquisition paths MUST be rejected by auto-cleanup guard.
    const unsafe_paths = [_][]const u8{
        "",
        ".",
        "..",
        "/",
        "zig-out",
        "zig-out/models",
        "zig-out/hf-cache",
        "zig-out/hf-cache/Qwen3.8-27B",
        "zig-out/hf-cache/refract-phase4/acquisition",
        "zig-out/phase5-confirm",
        "zig-out/phase6-corpus",
        "zig-out/bin",
        "docs/experiments/wsp",
        "zig-out/hf-cache/refract-phase6/acquisition/../../models",
        "zig-out/hf-cache/refract-phase6/acquisition/tokens.bin",
    };
    for (unsafe_paths) |p| {
        try testing.expect(!p6c.isSafePhase6AcquisitionCleanupPath(p));
        try testing.expectError(error.UnsafeCleanupPath, p6c.cleanupSafePhase6AcquisitionCache(io, p));
    }

    // 4. Dedicated Phase VI acquisition paths are accepted, measured, and auto-cleaned safely.
    try testing.expect(p6c.isSafePhase6AcquisitionCleanupPath("zig-out/hf-cache/refract-phase6/acquisition"));
    try testing.expect(p6c.isSafePhase6AcquisitionCleanupPath("zig-out/phase6-acq"));

    const tmp_acq = "zig-out/test-tmp-phase6-acq/disk-guard";
    std.Io.Dir.cwd().deleteTree(io, tmp_acq) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_acq);
    defer std.Io.Dir.cwd().deleteTree(io, "zig-out/test-tmp-phase6-acq") catch {};

    const shard_path = try std.fmt.allocPrint(allocator, "{s}/shard.jsonl", .{tmp_acq});
    defer allocator.free(shard_path);
    const payload: [1024]u8 = @splat('x');
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = shard_path, .data = &payload });

    const sz_before = try p6c.computeDirectorySizeBytes(allocator, io, tmp_acq);
    try testing.expectEqual(@as(u64, 1024), sz_before);

    try p6c.cleanupSafePhase6AcquisitionCache(io, tmp_acq);
    const sz_after = try p6c.computeDirectorySizeBytes(allocator, io, tmp_acq);
    try testing.expectEqual(@as(u64, 0), sz_after);
}

test "P6-CORPUS-capability-v2: multi-constraint IF verifier, satisfiability, math self-check, and JSONL ledger" {
    const allocator = testing.allocator;
    const enc = p6n.TextEncoder{ .synthetic_word = .{} };

    // 1. Multi-constraint IF verifier positive & negative matrix (3 bullets, 3 sents, 18 words, no 'e', start Bright, end gold, kw PRISM)
    const spec: p6cap.InstructionConstraintSpec = .{
        .exact_bullet_count = 3,
        .exact_sentence_count = 3,
        .exact_word_count = 18,
        .forbidden_letter = 'e',
        .forbidden_word = "the",
        .required_start_token = "Bright",
        .required_end_token = "gold",
        .required_uppercase_keyword = "PRISM",
        .min_uppercase_words = 1,
    };
    const good_if =
        "<think>Count 6+6+6=18 words, avoid letter e, include PRISM.</think>\n\nANSWER:\n" ++
        "- Bright PRISM glows softly in dusk.\n" ++
        "- Warm light shifts across dark rock.\n" ++
        "- Calm night brings bold solid gold.";
    const r_ok = p6cap.verifyInstructionFollowingResponse(good_if, spec, true);
    try testing.expect(r_ok.passed);
    try testing.expectEqual(p6cap.ParseStatus.ok, r_ok.status);

    // Forbidden letter 'e' inside answer block MUST fail
    const bad_char =
        "<think>ok</think>\nANSWER:\n" ++
        "- Bright PRISM glows softly in dusk.\n" ++
        "- Warm light shifts over dark rock.\n" ++
        "- Calm night brings bold solid gold.";
    try testing.expect(!p6cap.verifyInstructionFollowingResponse(bad_char, spec, true).passed);

    // Wrong word count (17 vs 18) MUST fail
    const bad_wc =
        "<think>ok</think>\nANSWER:\n" ++
        "- Bright PRISM glows in dusk.\n" ++
        "- Warm light shifts across dark rock.\n" ++
        "- Calm night brings bold solid gold.";
    try testing.expect(!p6cap.verifyInstructionFollowingResponse(bad_wc, spec, true).passed);

    // Lowercase keyword (`prism` instead of `PRISM`) MUST fail
    const bad_kw =
        "<think>ok</think>\nANSWER:\n" ++
        "- Bright prism glows softly in dusk.\n" ++
        "- Warm light shifts across dark rock.\n" ++
        "- Calm night brings bold solid gold.";
    try testing.expect(!p6cap.verifyInstructionFollowingResponse(bad_kw, spec, true).passed);

    // Forbidden whole word ("the") MUST fail (even with forbidden_letter = 0)
    var word_spec = spec;
    word_spec.forbidden_letter = 0;
    word_spec.exact_word_count = 0;
    const bad_word =
        "<think>ok</think>\nANSWER:\n" ++
        "- Bright PRISM glows softly in the dusk.\n" ++
        "- Warm light shifts across dark rock.\n" ++
        "- Calm night brings bold solid gold.";
    try testing.expect(!p6cap.verifyInstructionFollowingResponse(bad_word, word_spec, true).passed);

    // Truncated inside <think> MUST fail closed
    const bad_trunc = "<think>ANSWER:\n- Bright PRISM glows softly in dusk.";
    const r_trunc = p6cap.verifyInstructionFollowingResponse(bad_trunc, spec, true);
    try testing.expect(!r_trunc.passed);
    try testing.expectEqual(p6cap.ParseStatus.truncated_in_think, r_trunc.status);

    // 2. Generated v2 dev & holdout suites: verify IF constraint satisfiability & math ground-truth self-consistency
    var dev_suite = try p6cap.generatePhase6CapabilitySuite(allocator, enc, .{
        .partition = .dev,
        .seed = p6cap.DEFAULT_DEV_CAP_SEED,
        .thinking_mode = .thinking_low,
        .tasks_per_category = 12,
        .long_qa_prompt_tokens = 2048,
    });
    defer dev_suite.deinit(allocator);

    for (dev_suite.tasks) |t| {
        if (t.category == .math) {
            const rat = t.expected_rational orelse return error.TestUnexpectedResult;
            const fake_out = try std.fmt.allocPrint(allocator, "<think>ok</think>\nANSWER: {s}", .{t.expected_answer});
            defer allocator.free(fake_out);
            try testing.expect(p6cap.verifyMathResponse(fake_out, rat, t.allow_fraction, true).passed);
        } else if (t.category == .instruction_following) {
            const ifc = t.if_constraints orelse return error.TestUnexpectedResult;
            try testing.expectEqual(@as(u8, 0), ifc.forbidden_letter);
            try testing.expectEqual(@as(usize, 0), ifc.exact_word_count);
            try testing.expect(ifc.forbidden_word.len > 0);
            try testing.expect(ifc.exact_sentence_count >= 2);
            try testing.expect(ifc.min_uppercase_words >= 3);
            // None of the required words may collide with the forbidden whole word!
            for ([_][]const u8{ ifc.required_start_token, ifc.required_end_token, ifc.required_uppercase_keyword }) |w| {
                try testing.expect(!std.ascii.eqlIgnoreCase(w, ifc.forbidden_word));
            }
        }
    }

    // 3. Metadata-only JSONL capability ledger formatter (parseable JSON, paired stats, zero raw text)
    var nat_oc: [8]p6cap.TaskRunTelemetry = undefined;
    var cand_oc: [8]p6cap.TaskRunTelemetry = undefined;
    for (0..8) |i| {
        const cat = p6cap.CapabilityCategory.ALL[i / 2];
        nat_oc[i] = .{
            .task_id = i,
            .category = cat,
            .passed = (i % 2 == 0),
            .status = if (i % 2 == 0) .ok else .wrong_value,
            .thinking_tokens = 40,
            .answer_tokens = 10,
            .total_emitted_tokens = 50,
            .hit_stop_token = true,
            .truncated_at_budget = false,
        };
        cand_oc[i] = nat_oc[i];
        if (i == 1) cand_oc[i].passed = true; // 1 cand-only win (n01=1, n10=0)
    }
    const line = try p6cap.formatCapabilityLedgerLineJson(allocator, .{
        .partition = "dev",
        .thinking_mode = "thinking_low",
        .task_set_sha256 = &dev_suite.lock_meta.task_set_sha256,
        .presence_penalty_milli = 0,
        .long_qa_prompt_tokens = 2048,
        .model_role = "candidate",
        .is_native = false,
        .router_mode = "p6_g2b_ckv_i8",
        .cache_policy = "causal_salience_hybrid",
        .kv_precision = "compressed_kv_int8",
        .swa_window = 512,
        .recall_k = 32,
        .group_q = 64,
        .prefill_route_q = 16,
        .sticky_beta = 0.25,
        .xlayer_alpha = 0.50,
        .native_prefill_chunk = 0,
    }, &cand_oc, &nat_oc);
    defer allocator.free(line);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqualStrings("phase6_capability", obj.get("record_type").?.string);
    try testing.expectEqualStrings(p6cap.CAPABILITY_VERIFIER_VERSION, obj.get("verifier_version").?.string);
    try testing.expectEqual(@as(i64, 5), obj.get("passed").?.integer);
    try testing.expectEqualStrings("11101010", obj.get("pass_mask").?.string);
    try testing.expectEqualStrings("10101010", obj.get("native_pass_mask").?.string);
    const paired_obj = obj.get("paired").?.object;
    try testing.expectEqual(@as(i64, 4), paired_obj.get("n11").?.integer);
    try testing.expectEqual(@as(i64, 1), paired_obj.get("n01").?.integer);
    try testing.expectEqual(@as(i64, 0), paired_obj.get("n10").?.integer);
    try testing.expectEqual(@as(i64, 3), paired_obj.get("n00").?.integer);
    try testing.expect(obj.get("prompt") == null);
    try testing.expect(obj.get("response") == null);
}
