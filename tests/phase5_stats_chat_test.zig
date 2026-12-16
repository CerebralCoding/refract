const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const model = refract.model;
const serve = refract.serve;
const p2e = refract.conversion.phase2_eval;
const p5c = refract.conversion.phase5_corpus;
const p5l = refract.conversion.phase5_lock;
const p5s = refract.conversion.phase5_stats;
const p5chat = refract.conversion.phase5_chat_eval;

const LOCAL_QWEN38_DIRS = [_][]const u8{
    "zig-out/hf-cache/Qwen3.8-27B",
    "/Users/sebastian/Developer/refract/zig-out/hf-cache/Qwen3.8-27B",
};

const LOCAL_P4_DIRS = [_][]const u8{
    "zig-out/hf-cache/refract-phase4",
    "/Users/sebastian/Developer/refract/zig-out/hf-cache/refract-phase4",
};

fn findExistingDir(io: std.Io, candidates: []const []const u8) ?[]const u8 {
    for (candidates) |dir| {
        var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch continue;
        d.close(io);
        return dir;
    }
    return null;
}

fn fillHex(comptime ch: u8) [64]u8 {
    return @splat(ch);
}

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

test "AWSP-P5-G7-STATS-CHAT-1: cluster bootstrap determinism, group correlation preservation, micro vs macro log-scale NLL, and non-inferiority boundaries" {
    const allocator = testing.allocator;

    // 1. Determinism & permutation invariance + group correlation preservation
    // 8 groups, 16 windows each (128 windows total). Each group has constant delta +0.08 or -0.08.
    var grouped_obs: [128]p5s.PairedWindowObservation = undefined;
    var ungrouped_obs: [128]p5s.PairedWindowObservation = undefined;
    var win_names: [128][16]u8 = undefined;
    var grp_names: [8][16]u8 = undefined;
    for (0..8) |g| {
        _ = std.fmt.bufPrint(&grp_names[g], "doc_grp_{d:0>2}", .{g}) catch unreachable;
    }
    for (0..128) |i| {
        const g = i / 16;
        const delta: f64 = if (g % 2 == 0) 0.08 else -0.08;
        _ = std.fmt.bufPrint(&win_names[i], "win_{d:0>3}", .{i}) catch unreachable;
        grouped_obs[i] = .{
            .window_id = win_names[i][0..7],
            .group_id = grp_names[g][0..10],
            .domain = .fineweb_edu,
            .native_nll = 2.0,
            .candidate_nll = 2.0 + delta,
            .target_tokens = 256,
        };
        // Same window values, but treating each window as an independent group (128 groups).
        ungrouped_obs[i] = .{
            .window_id = win_names[i][0..7],
            .group_id = win_names[i][0..7],
            .domain = .fineweb_edu,
            .native_nll = 2.0,
            .candidate_nll = 2.0 + delta,
            .target_tokens = 256,
        };
    }

    const r1 = try p5s.evaluatePairedNll(allocator, &grouped_obs, .{
        .replicates = 2000,
        .seed = 2026_0902,
    });
    const r2 = try p5s.evaluatePairedNll(allocator, &grouped_obs, .{
        .replicates = 2000,
        .seed = 2026_0902,
    });
    try testing.expectEqual(r1.micro.d_bar_nats, r2.micro.d_bar_nats);
    try testing.expectEqual(r1.micro.ci95_lo_nats, r2.micro.ci95_lo_nats);
    try testing.expectEqual(r1.micro.ci95_hi_nats, r2.micro.ci95_hi_nats);
    try testing.expectEqual(r1.micro.one_sided_95_hi_nats, r2.micro.one_sided_95_hi_nats);

    // Reverse input order -> must be bit-identical because clusters are canonically sorted.
    var rev_obs: [128]p5s.PairedWindowObservation = undefined;
    for (0..128) |i| rev_obs[i] = grouped_obs[127 - i];
    const r_rev = try p5s.evaluatePairedNll(allocator, &rev_obs, .{
        .replicates = 2000,
        .seed = 2026_0902,
    });
    try testing.expectApproxEqAbs(r1.micro.ci95_lo_nats, r_rev.micro.ci95_lo_nats, 1e-15);
    try testing.expectApproxEqAbs(r1.micro.ci95_hi_nats, r_rev.micro.ci95_hi_nats, 1e-15);
    try testing.expectEqual(@as(usize, 8), r1.micro.n_groups);
    try testing.expectEqual(@as(usize, 128), r1.micro.n_windows);
    try testing.expect(!r1.underpowered_overall);

    // Cluster bootstrap over 8 correlated groups must have ~4x wider CI than 128 independent windows!
    const r_indep = try p5s.evaluatePairedNll(allocator, &ungrouped_obs, .{
        .replicates = 2000,
        .seed = 2026_0902,
    });
    const w_cluster = r1.micro.ci95_hi_nats - r1.micro.ci95_lo_nats;
    const w_indep = r_indep.micro.ci95_hi_nats - r_indep.micro.ci95_lo_nats;
    try testing.expect(w_cluster > 3.0 * w_indep);

    // 2. Micro (token-pooled) vs Macro (equal-domain log-scale NLL, NEVER averaging raw PPL!)
    // Domain A (fineweb_edu): 1000 tokens/group, baseline NLL=1.0, delta=+0.00
    // Domain B (code):        100 tokens/group,  baseline NLL=3.0, delta=+0.10
    var dom_obs: [16]p5s.PairedWindowObservation = undefined;
    var dom_gnames: [16][16]u8 = undefined;
    for (0..8) |i| {
        _ = std.fmt.bufPrint(&dom_gnames[i], "fw_g{d:0>2}", .{i}) catch unreachable;
        dom_obs[i] = .{
            .window_id = dom_gnames[i][0..6],
            .group_id = dom_gnames[i][0..6],
            .domain = .fineweb_edu,
            .native_nll = 1.0,
            .candidate_nll = 1.0,
            .target_tokens = 1000,
        };
    }
    for (0..8) |i| {
        _ = std.fmt.bufPrint(&dom_gnames[8 + i], "cd_g{d:0>2}", .{i}) catch unreachable;
        dom_obs[8 + i] = .{
            .window_id = dom_gnames[8 + i][0..6],
            .group_id = dom_gnames[8 + i][0..6],
            .domain = .code,
            .native_nll = 3.0,
            .candidate_nll = 3.10,
            .target_tokens = 100,
        };
    }
    const r_dom = try p5s.evaluatePairedNll(allocator, &dom_obs, .{
        .replicates = 1000,
        .seed = 42,
        .domain_stratified_micro = true,
    });
    // Micro = (8*1000*0.0 + 8*100*0.10) / (8*1100) = 0.10 / 11
    try testing.expectApproxEqAbs(0.10 / 11.0, r_dom.micro.d_bar_nats, 1e-12);
    // Macro = 0.5 * (0.0 + 0.10) = 0.05 (log-scale mean, NOT raw PPL mean!)
    try testing.expectApproxEqAbs(0.05, r_dom.macro.d_bar_nats, 1e-12);
    try testing.expectApproxEqAbs(100.0 * (@exp(0.05) - 1.0), r_dom.macro.rel_ppl_pct, 1e-10);
    try testing.expectEqual(p5s.DomainKind.code, r_dom.worst_domain);
    try testing.expectApproxEqAbs(0.10, r_dom.worst_domain_delta_nats, 1e-12);
    try testing.expectApproxEqAbs(0.10, r_dom.worst_window_delta_nats, 1e-12);

    // 3. Exact +5% (log(1.05)) and +1% (log(1.01)) non-inferiority boundaries
    const cases = [_]struct { delta: f64, pass5: bool, pass1: bool }{
        .{ .delta = @log(@as(f64, 1.005)), .pass5 = true, .pass1 = true },
        .{ .delta = @log(@as(f64, 1.03)), .pass5 = true, .pass1 = false },
        .{ .delta = @log(@as(f64, 1.06)), .pass5 = false, .pass1 = false },
    };
    for (cases) |tc| {
        var obs: [10]p5s.PairedWindowObservation = undefined;
        var gns: [10][8]u8 = undefined;
        for (0..10) |i| {
            _ = std.fmt.bufPrint(&gns[i], "g_{d:0>2}", .{i}) catch unreachable;
            obs[i] = .{
                .window_id = gns[i][0..4],
                .group_id = gns[i][0..4],
                .domain = .chat,
                .native_nll = 2.5,
                .candidate_nll = 2.5 + tc.delta,
                .target_tokens = 128,
            };
        }
        const rep = try p5s.evaluatePairedNll(allocator, &obs, .{ .replicates = 500, .seed = 7 });
        try testing.expectEqual(tc.pass5, rep.micro.passes_non_inferiority_5pct);
        try testing.expectEqual(tc.pass1, rep.micro.passes_non_inferiority_1pct);
    }

    // Point estimate below +1% (0.008 < log(1.01) ~ 0.00995) but high variance -> upper 95% bound fails +1%!
    var noisy_obs: [10]p5s.PairedWindowObservation = undefined;
    var noisy_gns: [10][8]u8 = undefined;
    for (0..10) |i| {
        _ = std.fmt.bufPrint(&noisy_gns[i], "n_{d:0>2}", .{i}) catch unreachable;
        const d: f64 = if (i % 2 == 0) 0.028 else -0.012; // exact mean = 0.008 < log(1.01)
        noisy_obs[i] = .{
            .window_id = noisy_gns[i][0..4],
            .group_id = noisy_gns[i][0..4],
            .domain = .chat,
            .native_nll = 2.0,
            .candidate_nll = 2.0 + d,
            .target_tokens = 100,
        };
    }
    const noisy_rep = try p5s.evaluatePairedNll(allocator, &noisy_obs, .{ .replicates = 4000, .seed = 99 });
    try testing.expect(noisy_rep.micro.d_bar_nats < p5s.NON_INFERIORITY_1PCT_NATS);
    try testing.expect(noisy_rep.micro.one_sided_95_hi_nats > p5s.NON_INFERIORITY_1PCT_NATS);
    try testing.expect(!noisy_rep.micro.passes_non_inferiority_1pct);
    try testing.expect(noisy_rep.micro.passes_non_inferiority_5pct);

    // 4. Underpowered warning & fail-closed validation
    const single_obs = [_]p5s.PairedWindowObservation{.{
        .window_id = "w0",
        .group_id = "only_one_group",
        .domain = .math,
        .native_nll = 1.5,
        .candidate_nll = 1.51,
        .target_tokens = 64,
    }};
    const under_rep = try p5s.evaluatePairedNll(allocator, &single_obs, .{ .replicates = 200, .seed = 1 });
    try testing.expect(under_rep.underpowered_overall);
    try testing.expect(under_rep.underpowered_any_domain);

    try testing.expectError(error.EmptyObservations, p5s.evaluatePairedNll(allocator, &.{}, .{}));
    try testing.expectError(error.ZeroTargetTokens, p5s.evaluatePairedNll(allocator, &.{.{
        .window_id = "w0",
        .group_id = "g0",
        .domain = .chat,
        .native_nll = 1.0,
        .candidate_nll = 1.0,
        .target_tokens = 0,
    }}, .{}));
    try testing.expectError(error.GroupDomainConflict, p5s.evaluatePairedNll(allocator, &.{
        .{ .window_id = "w0", .group_id = "same_g", .domain = .chat, .native_nll = 1.0, .candidate_nll = 1.0, .target_tokens = 10 },
        .{ .window_id = "w1", .group_id = "same_g", .domain = .code, .native_nll = 1.0, .candidate_nll = 1.0, .target_tokens = 10 },
    }, .{}));
}

test "AWSP-P5-G7-STATS-CHAT-2: Wilson 95% CI analytical parity, paired discordant binary accuracy, RecBlk@K trial bootstrap, and intersection-union gate" {
    const allocator = testing.allocator;

    // 1. Exact Wilson 95% CI analytical values
    const w50 = try p5s.wilson95Ci(50, 100);
    try testing.expectApproxEqAbs(0.5, w50.rate, 1e-12);
    try testing.expectApproxEqAbs(0.4038315, w50.ci95_lo, 1e-6);
    try testing.expectApproxEqAbs(0.5961685, w50.ci95_hi, 1e-6);

    const w0 = try p5s.wilson95Ci(0, 10);
    const z2 = p5s.WILSON_Z_95 * p5s.WILSON_Z_95;
    try testing.expectEqual(@as(f64, 0.0), w0.ci95_lo);
    try testing.expectApproxEqAbs(z2 / (10.0 + z2), w0.ci95_hi, 1e-12);

    const w10 = try p5s.wilson95Ci(10, 10);
    try testing.expectApproxEqAbs(10.0 / (10.0 + z2), w10.ci95_lo, 1e-12);
    try testing.expectEqual(@as(f64, 1.0), w10.ci95_hi);

    const w80 = try p5s.wilson95Ci(80, 100);
    try testing.expectApproxEqAbs(0.7111708344068411, w80.ci95_lo, 1e-12);
    try testing.expectApproxEqAbs(0.8666330666689676, w80.ci95_hi, 1e-12);
    // Exact Wilson symmetry identity: (lo + hi) / 2 == (p + z^2/(2n)) / (1 + z^2/n)
    try testing.expectApproxEqAbs((0.8 + z2 / 200.0) / (1.0 + z2 / 100.0), 0.5 * (w80.ci95_lo + w80.ci95_hi), 1e-15);

    try testing.expectError(error.InvalidTrialCounts, p5s.wilson95Ci(0, 0));
    try testing.expectError(error.InvalidTrialCounts, p5s.wilson95Ci(11, 10));

    // 2. Paired binary discordant accuracy difference `C - N` (pp) & group clustering
    // 10 groups x 2 trials = 20 trials:
    //   12 both_pass, 3 both_fail, 4 cand_only (C=1,N=0), 1 native_only (C=0,N=1)
    //   => Native = 13/20 (65%), Cand = 16/20 (80%), diff_pp = +15.0 pp
    const paired_trials = [_]p5s.PairedBinaryTrial{
        .{ .trial_id = "t00", .group_id = "g0", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t01", .group_id = "g0", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t02", .group_id = "g1", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t03", .group_id = "g1", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t04", .group_id = "g2", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t05", .group_id = "g2", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t06", .group_id = "g3", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t07", .group_id = "g3", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t08", .group_id = "g4", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t09", .group_id = "g4", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t10", .group_id = "g5", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t11", .group_id = "g5", .native_passed = true, .candidate_passed = true },
        .{ .trial_id = "t12", .group_id = "g6", .native_passed = false, .candidate_passed = true },
        .{ .trial_id = "t13", .group_id = "g6", .native_passed = false, .candidate_passed = true },
        .{ .trial_id = "t14", .group_id = "g7", .native_passed = false, .candidate_passed = true },
        .{ .trial_id = "t15", .group_id = "g7", .native_passed = false, .candidate_passed = true },
        .{ .trial_id = "t16", .group_id = "g8", .native_passed = true, .candidate_passed = false },
        .{ .trial_id = "t17", .group_id = "g8", .native_passed = false, .candidate_passed = false },
        .{ .trial_id = "t18", .group_id = "g9", .native_passed = false, .candidate_passed = false },
        .{ .trial_id = "t19", .group_id = "g9", .native_passed = false, .candidate_passed = false },
    };
    const pbin = try p5s.evaluatePairedBinaryAccuracy(allocator, &paired_trials, .{
        .replicates = 4000,
        .seed = 12345,
    });
    try testing.expectEqual(@as(usize, 10), pbin.n_groups);
    try testing.expectEqual(@as(usize, 12), pbin.n_both_pass);
    try testing.expectEqual(@as(usize, 3), pbin.n_both_fail);
    try testing.expectEqual(@as(usize, 4), pbin.n_cand_only);
    try testing.expectEqual(@as(usize, 1), pbin.n_native_only);
    try testing.expectApproxEqAbs(15.0, pbin.diff_pp, 1e-12);
    try testing.expect(pbin.ci95_lo_pp <= pbin.diff_pp and pbin.diff_pp <= pbin.ci95_hi_pp);
    try testing.expect(!pbin.underpowered);

    // 3. Retrieval RecBlk@K & all-required multi-block exact rate `1[R subseteq S]`
    // Deduplication check: duplicate hits in `selected_blocks` cannot inflate recall > 1.0.
    const dup_score = try p5s.scoreRetrievalTrial(allocator, &.{ 10, 20, 20 }, &.{ 10, 10, 10, 99 });
    try testing.expectEqual(@as(usize, 2), dup_score.required_unique);
    try testing.expectEqual(@as(usize, 1), dup_score.hits);
    try testing.expectApproxEqAbs(0.5, dup_score.rec_blk_at_k, 1e-12);
    try testing.expect(!dup_score.all_required_exact);

    // 10 trials, each requiring 4 blocks:
    //   5 trials hit all 4/4 (rec=1.0, exact=1)
    //   3 trials hit 2/4     (rec=0.5, exact=0)
    //   2 trials hit 0/4     (rec=0.0, exact=0)
    //   => mean RecBlk@K = (5*1.0 + 3*0.5 + 2*0.0)/10 = 0.65
    //   => all_required_exact_rate = 5/10 = 0.50
    const r_all = [_]u32{ 1, 2, 3, 4 };
    const s_all = [_]u32{ 4, 2, 1, 3, 99 };
    const s_half = [_]u32{ 1, 3, 88, 77 };
    const s_none = [_]u32{ 50, 51, 52, 53 };
    const ret_trials = [_]p5s.RetrievalTrial{
        .{ .trial_id = "r0", .group_id = "r0", .required_blocks = &r_all, .selected_blocks = &s_all },
        .{ .trial_id = "r1", .group_id = "r1", .required_blocks = &r_all, .selected_blocks = &s_all },
        .{ .trial_id = "r2", .group_id = "r2", .required_blocks = &r_all, .selected_blocks = &s_all },
        .{ .trial_id = "r3", .group_id = "r3", .required_blocks = &r_all, .selected_blocks = &s_all },
        .{ .trial_id = "r4", .group_id = "r4", .required_blocks = &r_all, .selected_blocks = &s_all },
        .{ .trial_id = "r5", .group_id = "r5", .required_blocks = &r_all, .selected_blocks = &s_half },
        .{ .trial_id = "r6", .group_id = "r6", .required_blocks = &r_all, .selected_blocks = &s_half },
        .{ .trial_id = "r7", .group_id = "r7", .required_blocks = &r_all, .selected_blocks = &s_half },
        .{ .trial_id = "r8", .group_id = "r8", .required_blocks = &r_all, .selected_blocks = &s_none },
        .{ .trial_id = "r9", .group_id = "r9", .required_blocks = &r_all, .selected_blocks = &s_none },
    };
    const ret_rep = try p5s.evaluateRetrievalRecall(allocator, &ret_trials, .{
        .replicates = 4000,
        .seed = 2026,
    });
    try testing.expectApproxEqAbs(0.65, ret_rep.mean_rec_blk_at_k, 1e-12);
    try testing.expectApproxEqAbs(0.50, ret_rep.all_required_exact_rate, 1e-12);
    try testing.expectEqual(@as(usize, 5), ret_rep.all_required_exact_count);
    try testing.expectEqual(@as(usize, 40), ret_rep.total_required_unique_blocks);
    try testing.expectEqual(@as(usize, 26), ret_rep.total_hit_blocks);
    // Trial-level bootstrap CI width for 50% hit rate over 10 trials must reflect trial N=10 (~0.5..0.7 width),
    // never falsely shrunk by block-level N=40.
    try testing.expect((ret_rep.rec_blk_ci95_hi - ret_rep.rec_blk_ci95_lo) > 0.35);
    try testing.expectError(error.EmptyRequiredBlocks, p5s.scoreRetrievalTrial(allocator, &.{}, &.{1}));

    // 4. Intersection-Union multi-claim gate failure propagation (macro pass CANNOT hide a context failure!)
    const all_pass_comps = [_]p5s.GateComponent{
        .{ .name = "macro_nll_5pct", .kind = .nll_non_inferiority, .passed = true, .observed_value = 0.01, .threshold_value = p5s.NON_INFERIORITY_5PCT_NATS, .ci_bound = 0.02 },
        .{ .name = "ctx_128k_nll", .kind = .nll_non_inferiority, .passed = true, .observed_value = 0.02, .threshold_value = p5s.NON_INFERIORITY_5PCT_NATS, .ci_bound = 0.04 },
        .{ .name = "diag_optional", .kind = .custom, .passed = false, .observed_value = 0.2, .threshold_value = 0.1, .ci_bound = 0.25, .required = false },
    };
    const iu_ok = try p5s.evaluateIntersectionUnionGate(&all_pass_comps, .{});
    try testing.expect(iu_ok.overall_passed);
    try testing.expectEqual(@as(usize, 1), iu_ok.optional_failed);

    const hidden_fail_comps = [_]p5s.GateComponent{
        .{ .name = "macro_nll_5pct", .kind = .nll_non_inferiority, .passed = true, .observed_value = 0.005, .threshold_value = p5s.NON_INFERIORITY_5PCT_NATS, .ci_bound = 0.01 },
        .{ .name = "ctx_1k_nll", .kind = .nll_non_inferiority, .passed = true, .observed_value = 0.004, .threshold_value = p5s.NON_INFERIORITY_5PCT_NATS, .ci_bound = 0.01 },
        .{ .name = "ctx_128k_nll", .kind = .nll_non_inferiority, .passed = false, .observed_value = 0.08, .threshold_value = p5s.NON_INFERIORITY_5PCT_NATS, .ci_bound = 0.11 },
        .{ .name = "rec_blk_k16", .kind = .retrieval_recall, .passed = true, .observed_value = 0.96, .threshold_value = 0.90, .ci_bound = 0.92 },
    };
    const iu_fail = try p5s.evaluateIntersectionUnionGate(&hidden_fail_comps, .{});
    try testing.expect(!iu_fail.overall_passed);
    try testing.expectEqual(@as(usize, 1), iu_fail.required_failed);
    try testing.expectEqualStrings("ctx_128k_nll", iu_fail.first_failure_name.?);

    // Underpowered enforcement check
    const under_comps = [_]p5s.GateComponent{
        .{ .name = "ctx_128k_nll", .kind = .nll_non_inferiority, .passed = true, .observed_value = 0.01, .threshold_value = 0.05, .ci_bound = 0.02, .underpowered = true },
    };
    try testing.expect((try p5s.evaluateIntersectionUnionGate(&under_comps, .{ .fail_on_underpowered = false })).overall_passed);
    try testing.expect(!(try p5s.evaluateIntersectionUnionGate(&under_comps, .{ .fail_on_underpowered = true })).overall_passed);
}

test "AWSP-P5-G7-STATS-CHAT-3: Pareto frontier builder and explicit dominance vs tradeoff classification" {
    const allocator = testing.allocator;
    const tol = p5s.ParetoTolerance{
        .prefill_s_tol = 0.01,
        .decode_s_per_tok_tol = 0.0005,
        .peak_phys_gib_tol = 0.1,
        .quality_loss_nats_tol = 0.005,
    };

    const native = p5s.ParetoPoint{
        .label = "native_27b",
        .prefill_s = 10.0,
        .decode_s_per_tok = 0.040,
        .peak_phys_gib = 34.0,
        .quality_loss_nats = 0.0,
    };

    // 1. Dominates Native: faster decode & lower memory, within tolerance on prefill & quality
    const dom_cand = p5s.ParetoPoint{
        .label = "photon_dom",
        .prefill_s = 10.005,
        .decode_s_per_tok = 0.020,
        .peak_phys_gib = 31.0,
        .quality_loss_nats = 0.003,
    };
    const cmp_dom = try p5s.compareCandidateToReference(dom_cand, native, tol);
    try testing.expect(cmp_dom.candidate_dominates);
    try testing.expectEqual(p5s.DominanceRelation.dominates_reference, cmp_dom.relation);

    // 2. Dominated by Native
    const bad_cand = p5s.ParetoPoint{
        .label = "photon_bad",
        .prefill_s = 12.0,
        .decode_s_per_tok = 0.045,
        .peak_phys_gib = 38.0,
        .quality_loss_nats = 0.040,
    };
    const cmp_bad = try p5s.compareCandidateToReference(bad_cand, native, tol);
    try testing.expect(cmp_bad.reference_dominates);
    try testing.expectEqual(p5s.DominanceRelation.dominated_by_reference, cmp_bad.relation);

    // 3. Speed vs Memory tradeoff (faster decode, higher peak_phys_gib, quality within tolerance)
    const sm_cand = p5s.ParetoPoint{
        .label = "photon_speed_mem",
        .prefill_s = 9.0,
        .decode_s_per_tok = 0.025,
        .peak_phys_gib = 37.5,
        .quality_loss_nats = 0.002,
    };
    const cmp_sm = try p5s.compareCandidateToReference(sm_cand, native, tol);
    try testing.expect(!cmp_sm.candidate_dominates);
    try testing.expectEqual(p5s.DominanceRelation.tradeoff_speed_vs_memory, cmp_sm.relation);

    // 4. Quality vs Speed tradeoff (faster decode, worse quality, memory within tolerance)
    const qs_cand = p5s.ParetoPoint{
        .label = "photon_qual_speed",
        .prefill_s = 8.0,
        .decode_s_per_tok = 0.018,
        .peak_phys_gib = 34.0,
        .quality_loss_nats = 0.030,
    };
    const cmp_qs = try p5s.compareCandidateToReference(qs_cand, native, tol);
    try testing.expect(!cmp_qs.candidate_dominates);
    try testing.expectEqual(p5s.DominanceRelation.tradeoff_quality_vs_speed, cmp_qs.relation);

    // 5. Quality vs Memory tradeoff
    const qm_cand = p5s.ParetoPoint{
        .label = "photon_qual_mem",
        .prefill_s = 10.0,
        .decode_s_per_tok = 0.040,
        .peak_phys_gib = 24.0,
        .quality_loss_nats = 0.025,
    };
    const cmp_qm = try p5s.compareCandidateToReference(qm_cand, native, tol);
    try testing.expectEqual(p5s.DominanceRelation.tradeoff_quality_vs_memory, cmp_qm.relation);

    // 6. Nondominated frontier construction
    const pts = [_]p5s.ParetoPoint{ native, dom_cand, bad_cand, sm_cand, qs_cand, qm_cand };
    var front = try p5s.buildParetoFrontier(allocator, &pts, tol);
    defer front.deinit();

    // `native` (idx 0) and `bad_cand` (idx 2) are dominated by `dom_cand` (idx 1).
    try testing.expect(!front.entries[0].is_nondominated);
    try testing.expectEqual(@as(?usize, 1), front.entries[0].dominated_by_index);
    try testing.expect(front.entries[1].is_nondominated);
    try testing.expect(!front.entries[2].is_nondominated);
    // `dom_cand` (1), `sm_cand` (3: faster prefill=9.0), `qs_cand` (4: faster prefill=8.0 & decode=0.018),
    // `qm_cand` (5: lowest memory=24.0) are all nondominated!
    try testing.expectEqual(@as(usize, 4), front.frontier_indices.len);
    // Deterministically sorted by quality_loss_nats ascending: sm_cand (0.002), dom_cand (0.003), qm_cand (0.025), qs_cand (0.030)
    try testing.expectEqual(@as(usize, 3), front.frontier_indices[0]);
    try testing.expectEqual(@as(usize, 1), front.frontier_indices[1]);
    try testing.expectEqual(@as(usize, 5), front.frontier_indices[2]);
    try testing.expectEqual(@as(usize, 4), front.frontier_indices[3]);
}

test "AWSP-P5-G7-STATS-CHAT-4: dual-masked NLL separation, zero separator/padding scoring, paired chat stats, and Phase V ledger guards" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 2 conversations with explicit extreme NLLs on .separator and .padding (999.0) so any leak is obvious!
    const toks0 = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const roles0 = [_]p5c.ChatTokenRole{
        .assistant_content, // 1.0
        .assistant_content, // 1.0
        .assistant_eos, // 2.0
        .template_control, // 5.0
        .user_content, // 5.0
        .assistant_content, // 1.0
        .separator, // 999.0 (MUST be excluded!)
        .padding, // 999.0 (MUST be excluded!)
    };
    const nat_nlls0 = [_]f64{ 1.0, 1.0, 2.0, 5.0, 5.0, 1.0, 999.0, 999.0 };
    const cand_nlls0 = [_]f64{ 1.02, 1.02, 2.0, 5.10, 5.10, 1.02, 999.0, 999.0 };

    const toks1 = [_]u32{ 20, 21, 22, 23, 24 };
    const roles1 = [_]p5c.ChatTokenRole{
        .assistant_content, // 1.5
        .assistant_content, // 1.5
        .assistant_eos, // 3.0
        .template_control, // 4.0
        .padding, // 888.0 (MUST be excluded!)
    };
    const nat_nlls1 = [_]f64{ 1.5, 1.5, 3.0, 4.0, 888.0 };
    const cand_nlls1 = [_]f64{ 1.53, 1.53, 3.0, 4.20, 888.0 };

    const inputs = [_]p5chat.DualEvalWindowInput{
        .{ .window_id = "c0", .group_key = "tree_0", .cont_tokens = &toks0, .cont_roles = &roles0 },
        .{ .window_id = "c1", .group_key = "tree_1", .cont_tokens = &toks1, .cont_roles = &roles1 },
    };

    // 1. include_assistant_eos = false
    var nat_res = try p5chat.evaluateDualMaskedStepNlls(
        allocator,
        "native_27b",
        &inputs,
        &.{ &nat_nlls0, &nat_nlls1 },
        false,
    );
    defer nat_res.deinit();

    // Assistant tokens: 3 tokens at 1.0 + 2 tokens at 1.5 => pooled NLL = (3.0 + 3.0) / 5 = 1.2
    try testing.expectEqual(@as(usize, 5), nat_res.assistant_content_tokens);
    try testing.expectApproxEqAbs(1.2, nat_res.assistant_content_nll, 1e-12);
    try testing.expectApproxEqAbs(@exp(1.2), nat_res.assistant_content_ppl, 1e-12);
    // Equal-conversation mean log-scale NLL = 0.5 * (1.0 + 1.5) = 1.25
    try testing.expectApproxEqAbs(1.25, nat_res.mean_conv_assistant_nll, 1e-12);

    // Full transcript tokens: 6 tokens in c0 (sum = 1+1+2+5+5+1 = 15) + 4 tokens in c1 (sum = 1.5+1.5+3+4 = 10)
    // => pooled full NLL = 25.0 / 10 = 2.5; ZERO contamination from 999.0 or 888.0!
    try testing.expectEqual(@as(usize, 10), nat_res.full_transcript_tokens);
    try testing.expectEqual(@as(usize, 3), nat_res.excluded_sep_or_pad_tokens);
    try testing.expectApproxEqAbs(2.5, nat_res.full_transcript_nll, 1e-12);
    try testing.expectApproxEqAbs(@exp(2.5), nat_res.full_transcript_ppl, 1e-12);

    // 2. include_assistant_eos = true adds the 2 assistant_eos tokens (2.0 and 3.0)
    var nat_eos = try p5chat.evaluateDualMaskedStepNlls(
        allocator,
        "native_27b",
        &inputs,
        &.{ &nat_nlls0, &nat_nlls1 },
        true,
    );
    defer nat_eos.deinit();
    try testing.expectEqual(@as(usize, 7), nat_eos.assistant_content_tokens);
    try testing.expectApproxEqAbs((3.0 + 2.0 + 3.0 + 3.0) / 7.0, nat_eos.assistant_content_nll, 1e-12);
    // Full transcript count/NLL unchanged by include_assistant_eos!
    try testing.expectEqual(nat_res.full_transcript_tokens, nat_eos.full_transcript_tokens);
    try testing.expectApproxEqAbs(nat_res.full_transcript_nll, nat_eos.full_transcript_nll, 1e-12);

    // 3. Separate paired comparison (assistant_only delta vs full_transcript delta)
    var cand_res = try p5chat.evaluateDualMaskedStepNlls(
        allocator,
        "photon_cand",
        &inputs,
        &.{ &cand_nlls0, &cand_nlls1 },
        false,
    );
    defer cand_res.deinit();

    const paired = try p5chat.compareDualMaskedSuites(allocator, &nat_res, &cand_res, .{
        .replicates = 500,
        .seed = 2026,
    });
    // Assistant delta: (3*0.02 + 2*0.03)/5 = 0.024
    try testing.expectApproxEqAbs(0.024, paired.assistant_only_gate.micro.d_bar_nats, 1e-12);
    // Full transcript delta: (3*0.02 + 2*0.10 + 2*0.03 + 1*0.20)/10 = 0.052
    try testing.expectApproxEqAbs(0.052, paired.full_transcript_gate.micro.d_bar_nats, 1e-12);

    // 4. Guards: phase4_ledger.jsonl protected, load_drafter=true rejected, atomic ledger write works
    try testing.expectError(error.Phase4LedgerProtected, p5chat.validatePhase5LedgerPath("docs/experiments/wsp/phase4_ledger.jsonl"));
    var dummy_buf: [64]u8 = undefined;
    var dummy_writer = std.Io.Writer.fixed(&dummy_buf);
    try testing.expectError(error.DrafterMustBeDisabled, p5chat.runChatSanityEvalCli(allocator, io, .{
        .load_drafter = true,
        .native_hint8_rfrt_path = "nonexistent.rfrt",
    }, &dummy_writer));

    const test_ledger = ".zig-cache/test-phase5-stats-chat/test_phase5_ledger.jsonl";
    std.Io.Dir.cwd().deleteFile(io, test_ledger) catch {};
    const json_rec = try p5chat.formatChatSanityLedgerRecord(
        allocator,
        "test_run_01",
        "2026-12-16T09:00:00Z",
        "chat_sanity_dev",
        fillHex('a'),
        fillHex('b'),
        p5c.QWEN38_CHAT_FORMAT_VERSION,
        &cand_res,
        &paired,
    );
    defer allocator.free(json_rec);
    try p5chat.appendPhase5LedgerLine(allocator, io, test_ledger, json_rec);
    const ledger_bytes = try std.Io.Dir.cwd().readFileAlloc(io, test_ledger, allocator, .unlimited);
    defer allocator.free(ledger_bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, ledger_bytes, " \r\n"), .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("P5-G0.4b", parsed.value.object.get("gate").?.string);
    try testing.expectEqual(false, parsed.value.object.get("load_drafter").?.bool);
    try testing.expectEqual(@as(i64, 5), parsed.value.object.get("assistant_content").?.object.get("tokens").?.integer);
    try testing.expectEqual(@as(i64, 10), parsed.value.object.get("full_transcript").?.object.get("tokens").?.integer);
}

test "AWSP-P5-G7-STATS-CHAT-5: FreshPhase5CorpusBuilder P1-P4 dedupe, canonical grouping, sealed confirmation isolation, and end-to-end build_chat_sanity" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. FreshPhase5CorpusBuilder: P1-P4 exclusion, canonical URL dedupe, split-before-windowing, sealed confirmation isolation
    var builder = p5chat.FreshPhase5CorpusBuilder.init(allocator, p5c.PHASE5_SPLIT_SEED, 0.80, 0.30);
    defer builder.deinit();

    const prior_toks = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115 };
    const prior_roles: [prior_toks.len]p5c.ChatTokenRole = @splat(.ordinary_content);
    try builder.registerPriorDocument("p4:doc_0", "prior_tree_0", null, null, &prior_toks);

    // Same doc_id rejected
    const r_dup_id = try builder.addDocument(.{
        .doc_id = "p4:doc_0",
        .group_kind = .document_id,
        .raw_group_key = "fresh_key",
        .source_label = "test",
        .source_revision = "rev1",
        .license = "apache-2.0",
        .domain = .fineweb_edu,
        .raw_text = "unique text",
        .tokens = &.{ 1, 2, 3, 4 },
        .roles = &.{ .ordinary_content, .ordinary_content, .ordinary_content, .ordinary_content },
    });
    try testing.expectEqual(p5chat.AddDocStatus.prior_doc_id_dup, r_dup_id.status);

    // Same prior token shingle rejected even with fresh doc_id and text!
    const r_dup_shingle = try builder.addDocument(.{
        .doc_id = "p5:shingle_copy",
        .group_kind = .document_id,
        .raw_group_key = "fresh_key_2",
        .source_label = "test",
        .source_revision = "rev1",
        .license = "apache-2.0",
        .domain = .fineweb_edu,
        .raw_text = "different wrapper text",
        .tokens = &prior_toks,
        .roles = &prior_roles,
    });
    try testing.expect(r_dup_shingle.status == .minhash_near_dup or r_dup_shingle.status == .shingle_overlap_dup);

    // Add distinct documents until we have at least one dev and one confirmation doc
    var dev_doc_idx: ?usize = null;
    var conf_doc_idx: ?usize = null;
    var di: usize = 0;
    while (di < 64 and (dev_doc_idx == null or conf_doc_idx == null)) : (di += 1) {
        var did_buf: [32]u8 = undefined;
        const did = try std.fmt.bufPrint(&did_buf, "p5:fresh_{d}", .{di});
        var txt_buf: [64]u8 = undefined;
        const txt = try std.fmt.bufPrint(&txt_buf, "Fresh Phase V unique document payload number {d}!", .{di});
        var toks: [24]u32 = undefined;
        for (0..24) |ti| toks[ti] = @intCast(5000 + di * 37 + ti);
        const roles: [24]p5c.ChatTokenRole = @splat(.ordinary_content);
        const res = try builder.addDocument(.{
            .doc_id = did,
            .group_kind = .document_id,
            .raw_group_key = did,
            .source_label = "synthetic",
            .source_revision = "rev1",
            .license = "apache-2.0",
            .domain = .fineweb_edu,
            .raw_text = txt,
            .tokens = &toks,
            .roles = &roles,
        });
        try testing.expectEqual(p5chat.AddDocStatus.accepted, res.status);
        if (res.partition.? == .development and dev_doc_idx == null) dev_doc_idx = res.doc_index;
        if (res.partition.? == .confirmation and conf_doc_idx == null) conf_doc_idx = res.doc_index;
    }
    try testing.expect(dev_doc_idx != null and conf_doc_idx != null);

    const dev_d = builder.docs.items[dev_doc_idx.?];
    const conf_d = builder.docs.items[conf_doc_idx.?];
    const dev_toks = builder.tokens.items[dev_d.token_offset .. dev_d.token_offset + dev_d.token_len];
    const dev_roles = builder.roles.items[dev_d.role_offset .. dev_d.role_offset + dev_d.token_len];
    const conf_toks = builder.tokens.items[conf_d.token_offset .. conf_d.token_offset + conf_d.token_len];
    const conf_roles = builder.roles.items[conf_d.role_offset .. conf_d.role_offset + conf_d.token_len];

    const dev_w = p5c.Phase5EvalWindow{
        .window_id = try allocator.dupe(u8, "dev_w0"),
        .domain = .fineweb_edu,
        .packing = .contiguous,
        .doc_ids = try allocator.dupe(u8, dev_d.doc_id),
        .group_keys = try allocator.dupe(u8, dev_d.canonical_group_key),
        .token_offset = dev_d.token_offset,
        .token_len = dev_d.token_len,
        .role_offset = dev_d.role_offset,
        .prompt_len = 12,
        .cont_len = 12,
        .separator_token_count = 0,
        .full_transcript_target_tokens = 12,
        .assistant_target_tokens = 0,
        .prompt_sha256 = p2e.hashTokenSliceHex(dev_toks[0..12]),
        .target_sha256 = p2e.hashTokenSliceHex(dev_toks[12..24]),
        .window_sha256 = p2e.hashTokenSliceHex(dev_toks),
        .role_mask_sha256 = p5c.hashRoleSliceHex(dev_roles),
    };
    defer {
        var mut_w = dev_w;
        mut_w.deinit(allocator);
    }
    const conf_w = p5c.Phase5EvalWindow{
        .window_id = try allocator.dupe(u8, "conf_w0"),
        .domain = .fineweb_edu,
        .packing = .contiguous,
        .doc_ids = try allocator.dupe(u8, conf_d.doc_id),
        .group_keys = try allocator.dupe(u8, conf_d.canonical_group_key),
        .token_offset = conf_d.token_offset,
        .token_len = conf_d.token_len,
        .role_offset = conf_d.role_offset,
        .prompt_len = 12,
        .cont_len = 12,
        .separator_token_count = 0,
        .full_transcript_target_tokens = 12,
        .assistant_target_tokens = 0,
        .prompt_sha256 = p2e.hashTokenSliceHex(conf_toks[0..12]),
        .target_sha256 = p2e.hashTokenSliceHex(conf_toks[12..24]),
        .window_sha256 = p2e.hashTokenSliceHex(conf_toks),
        .role_mask_sha256 = p5c.hashRoleSliceHex(conf_roles),
    };
    defer {
        var mut_w = conf_w;
        mut_w.deinit(allocator);
    }

    const fake_assets = p5c.ChatAssetHashes{
        .tokenizer_sha256 = fillHex('1'),
        .tokenizer_config_sha256 = fillHex('2'),
        .chat_template_sha256 = fillHex('3'),
    };
    const corpus_out = ".zig-cache/test-phase5-stats-chat/fresh_corpus";
    const written = try builder.writeManifests(
        io,
        corpus_out,
        fake_assets,
        &.{.{ .name = "1k", .windows = &.{dev_w} }},
        &.{.{ .name = "1k", .windows = &.{conf_w} }},
        &.{},
    );
    try testing.expect(written.dev_manifest_sha256 != null);
    try testing.expect(written.confirm_manifest_sha256 != null);

    // Dev manifest loads cleanly under .dev_tuning; sealed confirmation manifest MUST FAIL CLOSED under .dev_tuning!
    const dev_man_path = ".zig-cache/test-phase5-stats-chat/fresh_corpus/dev_manifest.json";
    var loaded_dev = try p5c.loadPhase5EvalSuite(allocator, io, dev_man_path, "1k", fake_assets, .dev_tuning, null);
    defer loaded_dev.deinit();
    try testing.expectEqual(@as(usize, 1), loaded_dev.windows.len);

    const conf_man_path = ".zig-cache/test-phase5-stats-chat/fresh_corpus/confirm_manifest.json";
    try testing.expectError(
        error.ConfirmationPartitionAccessForbidden,
        p5c.loadPhase5EvalSuite(allocator, io, conf_man_path, "1k", fake_assets, .dev_tuning, null),
    );

    // 2. Unconditional end-to-end buildChatSanitySuiteWithAssets on synthetic OASST1 JSONL + synthetic BPE tokenizer
    const synth_dir = ".zig-cache/test-phase5-stats-chat/synth_oasst";
    try std.Io.Dir.cwd().createDirPath(io, synth_dir);

    const synth_oasst_path = ".zig-cache/test-phase5-stats-chat/synth_oasst/trees.jsonl";
    const synth_prior_path = ".zig-cache/test-phase5-stats-chat/synth_oasst/prior_p4.jsonl";
    const synth_prior_jsonl =
        \\{"doc_id":"oasst1:tree_prior_excluded","domain":"chat","partition":"calibration","source":"OpenAssistant/oasst1","token_offset":0,"token_len":100,"text_sha256":"0000000000000000000000000000000000000000000000000000000000000001"}
        \\
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = synth_prior_path, .data = synth_prior_jsonl });

    const synth_oasst_jsonl =
        \\{"message_tree_id":"tree_prior_excluded","prompt":{"role":"prompter","deleted":false,"text":"This conversation was already used in Phase IV and must be excluded cleanly.","replies":[{"role":"assistant","rank":0,"deleted":false,"text":"Excluded prior Phase IV assistant reply with plenty of tokens to exceed length threshold cleanly.","replies":[]}]}}
        \\{"message_tree_id":"tree_fresh_alpha","prompt":{"role":"prompter","deleted":false,"text":"Explain how binary search works on a sorted array and state its time complexity clearly.","replies":[{"role":"assistant","rank":0,"deleted":false,"text":"Binary search repeatedly compares the target with the middle element of the active interval, halving the remaining search range on every step for O(log n) worst-case time complexity.","replies":[{"role":"prompter","deleted":false,"text":"What precondition must hold for binary search to be correct?","replies":[{"role":"assistant","rank":0,"deleted":false,"text":"The input array must be sorted in a known monotonic order matching the comparison predicate.","replies":[]}]}]}]}}
        \\{"message_tree_id":"tree_fresh_beta","prompt":{"role":"prompter","deleted":false,"text":"Summarize the difference between stack memory and heap memory in systems programming.","replies":[{"role":"assistant","rank":0,"deleted":false,"text":"Stack memory grows and shrinks in strict LIFO order per call frame with fast pointer bumps, while heap memory supports dynamic lifetimes and arbitrary sizes via an allocator.","replies":[]}]}}
        \\
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = synth_oasst_path, .data = synth_oasst_jsonl });

    {
        const bpe_json = try buildSyntheticQwen38BpeJson(allocator);
        defer allocator.free(bpe_json);
        var synth_bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, bpe_json);
        defer synth_bpe.deinit();

        const synth_out_dir = ".zig-cache/test-phase5-stats-chat/synth_out";
        var synth_sum = try p5chat.buildChatSanitySuiteWithAssets(allocator, io, .{
            .oasst_jsonl_path = synth_oasst_path,
            .prior_p4_docs_jsonl_path = synth_prior_path,
            .out_dir = synth_out_dir,
            .max_conversations = 4,
            .min_assistant_tokens = 8,
            .min_chat_chars = 100,
            .only_dev_partition = false,
            .verify_jinja_parity = false,
        }, &synth_bpe, null, fake_assets);
        defer synth_sum.deinit(allocator);

        // Prior tree excluded -> exactly 2 fresh trees selected!
        try testing.expectEqual(@as(usize, 2), synth_sum.conversations_selected);
        try testing.expectEqual(@as(usize, 1), synth_sum.prior_or_dup_skipped);
        // v2 adds <think>\n\n</think>\n\n per assistant turn -> strictly more total tokens than v1,
        // while assistant content tokens match identically across v2 and v1!
        try testing.expect(synth_sum.v2_total_tokens > synth_sum.v1_total_tokens);
        try testing.expectEqual(synth_sum.v2_assistant_target_tokens, synth_sum.v1_assistant_target_tokens);

        // Round-trip load BOTH v2 native and v1 legacy Schema v3 manifests with full SHA verification!
        var loaded_v2 = try p5c.loadPhase5EvalSuite(allocator, io, synth_sum.v2_manifest_path, p5chat.DEFAULT_CHAT_SANITY_SUITE_V2, fake_assets, .dev_tuning, null);
        defer loaded_v2.deinit();
        var loaded_v1 = try p5c.loadPhase5EvalSuite(allocator, io, synth_sum.v1_manifest_path, p5chat.DEFAULT_CHAT_SANITY_SUITE_V1_LEGACY, fake_assets, .dev_tuning, null);
        defer loaded_v1.deinit();
        try testing.expectEqual(@as(usize, 2), loaded_v2.windows.len);
        try testing.expectEqual(@as(usize, 2), loaded_v1.windows.len);
        // Multi-turn conversation 0 has user turns & control tokens in continuation -> full > assistant!
        try testing.expect(loaded_v2.windows[0].full_transcript_target_tokens > loaded_v2.windows[0].assistant_target_tokens);
        // Verify exact special token IDs in v2: <think> (259) and </think> (260) present in v2, absent in v1!
        try testing.expect(std.mem.indexOfScalar(u32, loaded_v2.windows[0].tokens, 259) != null);
        try testing.expect(std.mem.indexOfScalar(u32, loaded_v2.windows[0].tokens, 260) != null);
        try testing.expect(std.mem.indexOfScalar(u32, loaded_v1.windows[0].tokens, 259) == null);
        try testing.expect(std.mem.indexOfScalar(u32, loaded_v1.windows[0].tokens, 260) == null);
    }

    // 3. When local Qwen3.8-27B tokenizer/chat_template.jinja & local OASST1 exist on disk,
    //    verify exact real Qwen3.8 Jinja + token-ID parity and zero P4 overlap!
    const qwen_dir = findExistingDir(io, &LOCAL_QWEN38_DIRS) orelse return;
    {
        const qwen_synth_out = ".zig-cache/test-phase5-stats-chat/qwen_synth_out";
        var qsum = try p5chat.buildChatSanitySuite(allocator, io, .{
            .hf_dir = qwen_dir,
            .oasst_jsonl_path = synth_oasst_path,
            .prior_p4_docs_jsonl_path = synth_prior_path,
            .out_dir = qwen_synth_out,
            .max_conversations = 4,
            .min_assistant_tokens = 8,
            .min_chat_chars = 100,
            .only_dev_partition = false,
            .verify_jinja_parity = true,
        });
        defer qsum.deinit(allocator);
        try testing.expectEqual(@as(usize, 2), qsum.conversations_selected);
        try testing.expectEqualStrings(&p5c.QWEN38_TOKENIZER_SHA256, &qsum.assets.tokenizer_sha256);
        try testing.expectEqualStrings(&p5c.QWEN38_CHAT_TEMPLATE_SHA256, &qsum.assets.chat_template_sha256);
    }

    if (findExistingDir(io, &LOCAL_P4_DIRS)) |p4_dir| {
        const real_oasst = try std.fmt.allocPrint(allocator, "{s}/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl", .{p4_dir});
        defer allocator.free(real_oasst);
        const real_p4_docs = try std.fmt.allocPrint(allocator, "{s}/manifests/documents.jsonl", .{p4_dir});
        defer allocator.free(real_p4_docs);

        if (std.Io.Dir.cwd().openFile(io, real_oasst, .{ .mode = .read_only })) |f| {
            f.close(io);
            const real_out = ".zig-cache/test-phase5-stats-chat/real_oasst_dev_4";
            var real_sum = try p5chat.buildChatSanitySuite(allocator, io, .{
                .hf_dir = qwen_dir,
                .oasst_jsonl_path = real_oasst,
                .prior_p4_docs_jsonl_path = real_p4_docs,
                .out_dir = real_out,
                .max_conversations = 4,
                .min_assistant_tokens = 16,
                .only_dev_partition = true,
                .verify_jinja_parity = true,
            });
            defer real_sum.deinit(allocator);

            try testing.expectEqual(@as(usize, 4), real_sum.conversations_selected);
            try testing.expect(real_sum.prior_p4_docs_loaded >= 1600);
            try testing.expect(real_sum.prior_or_dup_skipped > 0);

            var r_v2 = try p5c.loadPhase5EvalSuite(allocator, io, real_sum.v2_manifest_path, p5chat.DEFAULT_CHAT_SANITY_SUITE_V2, real_sum.assets, .dev_tuning, null);
            defer r_v2.deinit();
            var r_v1 = try p5c.loadPhase5EvalSuite(allocator, io, real_sum.v1_manifest_path, p5chat.DEFAULT_CHAT_SANITY_SUITE_V1_LEGACY, real_sum.assets, .dev_tuning, null);
            defer r_v1.deinit();
            try testing.expectEqual(@as(usize, 4), r_v2.windows.len);
            try testing.expectEqual(@as(usize, 4), r_v1.windows.len);
        } else |_| {}
    }
}
