const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const generation = refract.generation;
const p3 = refract.conversion.phase3_eval;
const p4 = refract.conversion.phase4_pipeline;
const p6o = refract.conversion.phase6_oracle;
const p6n = refract.conversion.phase6_needles;

test "P7-EVAL-cells: parseG1CellKind recognizes BB, FD, and canonical cells and rejects unknown flags" {
    try testing.expectEqual(p6o.G1CellKind.bb, p6o.parseG1CellKind("BB").?);
    try testing.expectEqual(p6o.G1CellKind.bb, p6o.parseG1CellKind(" bb ").?);
    try testing.expectEqual(p6o.G1CellKind.fd, p6o.parseG1CellKind("FD").?);
    try testing.expectEqual(p6o.G1CellKind.dd, p6o.parseG1CellKind("dd").?);
    try testing.expectEqual(p6o.G1CellKind.fc_closed_loop, p6o.parseG1CellKind("FC_closed_loop").?);
    try testing.expectEqual(p6o.G1CellKind.fi_int8_allhit, p6o.parseG1CellKind("FI_int8_allhit").?);
    try testing.expectEqual(p6o.G1CellKind.fc_open_loop, p6o.parseG1CellKind("FC_open_loop").?);
    try testing.expectEqual(@as(?p6o.G1CellKind, null), p6o.parseG1CellKind("not_a_real_cell"));
    try testing.expectEqualStrings("BB", p6o.G1CellKind.bb.name());
    try testing.expect(p6o.G1CellKind.bb.usesBoundaryExactPrefill());
    try testing.expect(!p6o.G1CellKind.bb.isDiagnosticOrOracle());
}

test "P7-EVAL-g2b-configs: G2-B live cells never force exact_kv_oracle, FI_INT8_ALLHIT fails closed, and non-G2-B clears prefill_route_q" {
    const base_g2b = p6o.G1CellConfig{
        .cell = .fc_closed_loop,
        .max_context_tokens = 16896,
        .swa_window = 512,
        .sparse_recall_k = 32,
        .frontier_group_q = 64,
        .cache_cap_mib = 1024,
        .live_router_mode = .p6_g2b_ckv_i8,
        .live_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.25,
        .p6_router_xlayer_alpha = 0.50,
        .p6_prefill_route_q = 16,
    };

    // 1. Live G2-B closed-loop cells (`FC_closed_loop`, `BC_closed_loop`, `BB`, `FM`, `BM`, `FD`, `BD`)
    // MUST keep `compressed_kv_int8` (preventing the `FM` vs `compressed_kv_int8` InvalidSessionConfig crash)
    // and preserve `p6_prefill_route_q = 16`.
    for ([_]p6o.G1CellKind{ .fc_closed_loop, .bc_closed_loop, .bb, .fm, .bm, .fd, .bd }) |ck| {
        var c = base_g2b;
        c.cell = ck;
        const sc = try c.buildSessionConfig();
        try testing.expectEqual(generation.SparseRouterMode.p6_g2b_ckv_i8, sc.sparse_router_mode);
        try testing.expectEqual(generation.RecallRepresentationMode.compressed_kv_int8, sc.recall_repr_mode);
        try testing.expectEqual(@as(u32, 16), sc.p6_prefill_route_q);
        try testing.expectEqual(generation.session.CompressedKvMissPolicy.demote_to_bg_summary, sc.compressed_kv_miss_policy.?);
        if (ck == .fd or ck == .bd) {
            try testing.expectEqual(generation.session.Phase5OracleMode.hd, sc.phase5_oracle_mode);
            try testing.expect(sc.capture_exact_kv_diagnostic);
        }
    }

    // 2. Non-G2-B & dense cells MUST zero `p6_prefill_route_q` so passing `--p6-prefill-route-q 16` never crashes.
    const dummy_step: []const u32 = &.{0};
    const dummy_trace: []const []const u32 = &.{dummy_step};
    for ([_]p6o.G1CellKind{
        .dd,
        .fo_shared_lag1,
        .fo_shared_lag0,
        .fo_perlayer_lag0,
        .f_rand,
        .fi_exact,
        .fi_int8_allhit,
        .bi_exact,
        .bi_int8_allhit,
        .fc_open_loop,
        .fbg_none,
        .fbg_mean,
        .fbg_hier_adaptive,
        .fbg_hier_l2,
    }) |ck| {
        var c = base_g2b;
        c.cell = ck;
        if (ck.trajectoryMode() == .open_loop_trace_replay) {
            c.fixed_step_trace = dummy_trace;
        }
        const sc = try c.buildSessionConfig();
        try testing.expectEqual(@as(u32, 0), sc.p6_prefill_route_q);
        if (ck.trajectoryMode() == .open_loop_trace_replay) {
            // Open-loop replay of decoupled `Q_tile=64, Q_route=16` traces MUST execute prefill at `Q_route=16`
            // so all 4 sub-group anchors per 64-token tile match `trace.prefill_microgroup_steps`.
            try testing.expectEqual(@as(u32, 16), sc.prefill_group_q);
        } else {
            try testing.expectEqual(@as(u32, 64), sc.prefill_group_q);
        }
    }

    // 3. `FI_int8_allhit` and `BI_int8_allhit` MUST fail closed on any miss (NEVER stateless halo fallback!).
    for ([_]p6o.G1CellKind{ .fi_int8_allhit, .bi_int8_allhit }) |ck| {
        var c = base_g2b;
        c.cell = ck;
        c.fixed_step_trace = dummy_trace;
        const sc = try c.buildSessionConfig();
        try testing.expect(sc.fail_closed_on_compressed_miss);
        try testing.expectEqual(generation.session.CompressedKvMissPolicy.demote_to_bg_summary, sc.compressed_kv_miss_policy.?);
        try testing.expectEqual(generation.RecallRepresentationMode.compressed_kv_int8, sc.recall_repr_mode);
    }

    // 4. Open-loop cell without any trace MUST fail closed.
    {
        var c = base_g2b;
        c.cell = .fi_int8_allhit;
        try testing.expectError(error.OpenLoopTraceRequired, c.buildSessionConfig());
    }
}

test "P7-EVAL-alloc-scope: explicit 128K prompt_len vs scored_len vs session_capacity boundary and negative tests" {
    // 128K suite has prompt_len=131072, cont_len=512 => scored_len=131584, last_pos_consumed=131583.
    // Strict limit with requested_max_context=131072 MUST fail closed instead of silently overriding!
    try testing.expectError(
        error.ContextExceedsSessionCapacity,
        p3.AllocationScope.resolve(131_072, 512, 131_072, 64, 262_144, true),
    );

    // Strict limit with requested_max_context=131584 succeeds with auto_padded=false.
    const strict_ok = try p3.AllocationScope.resolve(131_072, 512, 131_584, 64, 262_144, true);
    try testing.expectEqual(@as(usize, 131_072), strict_ok.prompt_len);
    try testing.expectEqual(@as(usize, 131_584), strict_ok.scored_len);
    try testing.expectEqual(@as(usize, 131_583), strict_ok.last_pos_consumed);
    try testing.expectEqual(@as(usize, 131_584), strict_ok.session_capacity);
    try testing.expectEqual(@as(usize, 262_144), strict_ok.rfrt_limit);
    try testing.expect(!strict_ok.auto_padded);

    // Non-strict mode records explicit auto_padded=true and alloc_padding=64 rather than hiding it.
    const padded = try p3.AllocationScope.resolve(131_072, 512, 131_072, 64, 262_144, false);
    try testing.expectEqual(@as(usize, 131_648), padded.session_capacity);
    try testing.expectEqual(@as(usize, 64), padded.alloc_padding);
    try testing.expect(padded.auto_padded);

    // Exceeding checkpoint RFRT limit MUST fail closed in both strict and padded modes.
    try testing.expectError(
        error.SessionCapacityExceedsRfrtLimit,
        p3.AllocationScope.resolve(131_072, 512, 131_072, 64, 131_072, false),
    );
    try testing.expectError(
        error.InvalidAllocationScope,
        p3.AllocationScope.resolve(0, 512, 4096, 64, 262_144, false),
    );

    // Phase4 buildG2EvalPhotonConfig respects strict_context_limit without silent expansion.
    var dummy_w: refract.metal.MetalPhotonWeights = undefined;
    const strict_cfg = p4.buildG2EvalPhotonConfig(.{
        .max_context_tokens = 131_072,
        .strict_context_limit = true,
    }, 131_072, 512, &dummy_w);
    try testing.expectEqual(@as(usize, 131_072), strict_cfg.max_context_tokens);
    try testing.expect(strict_cfg.strict_context_limit);
}

test "P7-EVAL-needles-timely: separates per-layer timely recall from final-layer and later union" {
    var req = [_]u32{ 10, 20 };
    var key_b = [_]u32{10};
    var val_b = [_]u32{20};
    var ans = "ALPHA".*;
    var gid = "grp0".*;
    var empty_toks = [_]u32{};
    var empty_needles = [_]p6n.NeedleRecord{};
    var empty_dist = [_]p6n.DistractorRecord{};
    const trial = p6n.HardNeedleTrial{
        .trial_id = 0,
        .category = .single_opaque,
        .primary_stratum = .mid,
        .query_style = .concise_colon,
        .straddle_target = .intra_block,
        .source_group_id = &gid,
        .haystack_domain = .fineweb_edu,
        .prefix_group_idx = 0,
        .query_variant_idx = 0,
        .prompt_tokens = &empty_toks,
        .prompt_sha256 = @splat('0'),
        .expected_answer = &ans,
        .needles = &empty_needles,
        .distractors = &empty_dist,
        .required_blocks = &req,
        .key_blocks = &key_b,
        .value_blocks = &val_b,
        .eligible_blocks_at_end = 100,
        .pinned_sink_blocks = 1,
        .swa_window = 512,
        .block_size = 16,
        .any_value_straddles = false,
    };

    // Suppose layer 0 recalls both {10, 20} at step 0, while final layer 15 only recalls {10} at step 0
    // and picks up {20} only later during decode.
    const timely_all = p6n.scoreRecallBreakdown(&trial, &.{ 10, 20 });
    const timely_final = p6n.scoreRecallBreakdown(&trial, &.{10});
    const later_union = p6n.scoreRecallBreakdown(&trial, &.{ 10, 20 });

    const outcomes = [_]p6n.CandidateNeedleOutcome{.{
        .trial_id = 0,
        .correct = true,
        .prefill_recall = timely_final,
        .decode_union_recall = later_union,
        .decode_min_step_rec_blk = 0.5,
        .decode_steps_measured = 4,
        .timely_all_layers_recall = timely_all,
        .timely_final_layer_recall = timely_final,
        .prefill_all_layers_recall = timely_all,
        .decode_union_all_layers_recall = later_union,
        .decode_min_step_all_layers_rec_blk = 1.0,
        .ckv_hits = 10,
        .ckv_misses = 0,
        .ckv_evictions = 0,
        .lower_enc_decode_dispatches = 0,
        .prefill_ms = 1.0,
        .decode_ms = 1.0,
        .emitted_tokens = 5,
    }};

    const sum = p6n.summarizeNeedleOutcomes(&.{trial}, &outcomes, null);
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum.timely_all_layers_rec_blk_mean, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum.timely_all_layers_all_req_rate, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), sum.timely_final_layer_rec_blk_mean, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), sum.timely_final_layer_all_req_rate, 1e-12);
}

test "P7-EVAL-all-cells-g2b-valid: every G1CellKind builds a valid SessionConfig under p6_g2b_ckv_i8 and p6_prefill_route_q=16" {
    const dummy_step: []const u32 = &.{0};
    const dummy_trace: []const []const u32 = &.{dummy_step};
    for (std.meta.tags(p6o.G1CellKind)) |ck| {
        var cfg = p6o.G1CellConfig{
            .cell = ck,
            .max_context_tokens = 16896,
            .swa_window = 512,
            .sparse_recall_k = 32,
            .frontier_group_q = 64,
            .cache_cap_mib = 1024,
            .live_router_mode = .p6_g2b_ckv_i8,
            .live_cache_policy = .causal_salience_hybrid,
            .p6_router_subblock_count = 2,
            .p6_router_shortlist_alpha = 4,
            .p6_router_submodular_tau = 0.75,
            .p6_router_sticky_gamma = 0.85,
            .p6_router_sticky_beta = 0.25,
            .p6_router_xlayer_alpha = 0.50,
            .p6_prefill_route_q = 16,
        };
        if (ck.trajectoryMode() == .open_loop_trace_replay) {
            cfg.fixed_step_trace = dummy_trace;
        }
        const sc = try cfg.buildSessionConfig();
        // Mirrors `photon_runtime.zig:6991-7008` invariants so no cell crashes with InvalidSessionConfig.
        if (sc.sparse_router_mode == .p6_g2b_ckv_i8) {
            try testing.expectEqual(generation.RecallRepresentationMode.compressed_kv_int8, sc.recall_repr_mode);
        }
        if (sc.p6_prefill_route_q > 0) {
            try testing.expectEqual(generation.SparseRouterMode.p6_g2b_ckv_i8, sc.sparse_router_mode);
            try testing.expect(sc.phase5_prefill_mode != .legacy_swa);
            try testing.expect(sc.prefill_group_q > 0 and sc.prefill_group_q % sc.p6_prefill_route_q == 0);
        }
    }
}

test "P7-EVAL-g3-ablation-retention: P6AblationArm & P6RetentionPolicy parse and propagate without altering R00 defaults" {
    const Arm = generation.session.P6AblationArm;
    const Ret = generation.session.P6RetentionPolicy;

    try testing.expectEqual(Arm.r00, Arm.parse("r00").?);
    try testing.expectEqual(Arm.r01, Arm.parse("r01").?);
    try testing.expectEqual(Arm.r10, Arm.parse("r10").?);
    try testing.expectEqual(Arm.r11, Arm.parse("r11").?);
    try testing.expectEqual(@as(?Arm, null), Arm.parse("r22"));

    try testing.expect(!Arm.r00.shortlistResidentBackfill() and !Arm.r00.normResidentOnly());
    try testing.expect(!Arm.r01.shortlistResidentBackfill() and Arm.r01.normResidentOnly());
    try testing.expect(Arm.r10.shortlistResidentBackfill() and !Arm.r10.normResidentOnly());
    try testing.expect(Arm.r11.shortlistResidentBackfill() and Arm.r11.normResidentOnly());

    try testing.expectEqual(Ret.causal_salience_hybrid, Ret.parse("hybrid").?);
    try testing.expectEqual(Ret.recency_only, Ret.parse("recency").?);
    try testing.expectEqual(Ret.age_stratified, Ret.parse("age_stratified").?);
    try testing.expectEqual(Ret.normalized_all_layer_salience, Ret.parse("normalized_all_layer").?);
    try testing.expectEqual(@as(?Ret, null), Ret.parse("unknown_policy"));

    // Default Phase4Config -> buildG2EvalPhotonConfig preserves R00 (all-false, null retention).
    var dummy_w: refract.metal.MetalPhotonWeights = undefined;
    const def_p3 = p4.buildG2EvalPhotonConfig(.{}, 16384, 512, &dummy_w);
    try testing.expect(!def_p3.p6_shortlist_resident_backfill);
    try testing.expect(!def_p3.p6_norm_resident_only);
    try testing.expect(!def_p3.p6_sticky_resident_only);
    try testing.expectEqual(@as(?Ret, null), def_p3.p6_retention_policy);

    // Non-default R11 + sticky_resident_only + age_stratified propagates through both Phase4Config and G1CellConfig.
    const r11_p3 = p4.buildG2EvalPhotonConfig(.{
        .p6_shortlist_resident_backfill = Arm.r11.shortlistResidentBackfill(),
        .p6_norm_resident_only = Arm.r11.normResidentOnly(),
        .p6_sticky_resident_only = true,
        .p6_retention_policy = .age_stratified,
    }, 16384, 512, &dummy_w);
    try testing.expect(r11_p3.p6_shortlist_resident_backfill);
    try testing.expect(r11_p3.p6_norm_resident_only);
    try testing.expect(r11_p3.p6_sticky_resident_only);
    try testing.expectEqual(@as(?Ret, .age_stratified), r11_p3.p6_retention_policy);

    const cell_sc = try (p6o.G1CellConfig{
        .cell = .fc_closed_loop,
        .max_context_tokens = 16896,
        .swa_window = 512,
        .sparse_recall_k = 32,
        .frontier_group_q = 64,
        .cache_cap_mib = 1024,
        .live_router_mode = .p6_g2b_ckv_i8,
        .p6_shortlist_resident_backfill = Arm.r10.shortlistResidentBackfill(),
        .p6_norm_resident_only = Arm.r10.normResidentOnly(),
        .p6_sticky_resident_only = true,
        .p6_retention_policy = .normalized_all_layer_salience,
    }).buildSessionConfig();
    try testing.expect(cell_sc.p6_shortlist_resident_backfill);
    try testing.expect(!cell_sc.p6_norm_resident_only);
    try testing.expect(cell_sc.p6_sticky_resident_only);
    try testing.expectEqual(@as(?Ret, .normalized_all_layer_salience), cell_sc.p6_retention_policy);
}

test "P7-EVAL-mem-watermarks-and-fast-native: PhaseMemoryWatermarks defaults and native_hybrid_exact symbol exported" {
    const wm = p3.PhaseMemoryWatermarks{};
    try testing.expectEqual(@as(u64, 0), wm.m_init_bytes);
    try testing.expectEqual(@as(u64, 0), wm.m_prefill_bytes);
    try testing.expectEqual(@as(u64, 0), wm.m_post_release_bytes);
    try testing.expectEqual(@as(u64, 0), wm.m_decode_bytes);
    try testing.expectEqual(@as(u64, 0), wm.m_peak_bytes);
    try testing.expectEqual(@as(u64, 0), wm.m_final_bytes);
    try testing.expectEqual(refract.metal.PeakBoundKind.sampled_lower_bound, wm.peak_bound_kind);
    try testing.expectEqualStrings("sampled_lower_bound", wm.peak_bound_kind.name());

    // Compile-time check that the fast-native comparator entrypoint & Phase4Config switch are wired.
    const cfg = p4.Phase4Config{ .native_hybrid_exact = true };
    try testing.expect(cfg.native_hybrid_exact);
    _ = &p3.evalMultiWindowNativeHybridExactWithRoleMasks;
}

test "P7-EVAL-g4-g5-config-wiring: p7_sdpa_opt_stage, p7_profile_prefill_stages, and p6_bg_expand_budget default to baseline and propagate cleanly" {
    var dummy_w: refract.metal.MetalPhotonWeights = undefined;
    const def_p3 = p4.buildG2EvalPhotonConfig(.{}, 16384, 512, &dummy_w);
    try testing.expectEqual(@as(u8, 0), def_p3.p7_sdpa_opt_stage);
    try testing.expect(!def_p3.p7_profile_prefill_stages);
    try testing.expectEqual(@as(u32, 0), def_p3.p6_bg_expand_budget);

    const opt_p3 = p4.buildG2EvalPhotonConfig(.{
        .p7_sdpa_opt_stage = 3,
        .p7_profile_prefill_stages = true,
        .p6_bg_expand_budget = 120,
    }, 16384, 512, &dummy_w);
    try testing.expectEqual(@as(u8, 3), opt_p3.p7_sdpa_opt_stage);
    try testing.expect(opt_p3.p7_profile_prefill_stages);
    try testing.expectEqual(@as(u32, 120), opt_p3.p6_bg_expand_budget);

    const cell_sc = try (p6o.G1CellConfig{
        .cell = .fc_closed_loop,
        .max_context_tokens = 16896,
        .swa_window = 512,
        .sparse_recall_k = 32,
        .frontier_group_q = 64,
        .cache_cap_mib = 1024,
        .live_router_mode = .p6_g2b_ckv_i8,
        .p7_sdpa_opt_stage = 2,
        .p7_profile_prefill_stages = true,
        .p6_bg_expand_budget = 60,
    }).buildSessionConfig();
    try testing.expectEqual(@as(u8, 2), cell_sc.p7_sdpa_opt_stage);
    try testing.expect(cell_sc.p7_profile_prefill_stages);
    try testing.expectEqual(@as(u32, 60), cell_sc.p6_bg_expand_budget);
}

test "P7-EVAL-cap-stop-reasons-and-budget-mult: StopReason classification & paired ledger JSON formatting" {
    const p6cap = refract.conversion.phase6_capability;
    try testing.expectEqual(p6cap.StopReason.im_end, p6cap.classifyStopReason(true, false, false, .ok));
    try testing.expectEqual(p6cap.StopReason.eos, p6cap.classifyStopReason(false, true, false, .ok));
    try testing.expectEqual(p6cap.StopReason.budget_truncated, p6cap.classifyStopReason(false, false, true, .wrong_value));
    try testing.expectEqual(p6cap.StopReason.truncated_in_think, p6cap.classifyStopReason(false, false, true, .truncated_in_think));

    const nat_outcomes = [_]p6cap.TaskRunTelemetry{
        .{ .task_id = 0, .category = .math, .passed = true, .status = .ok, .thinking_tokens = 20, .answer_tokens = 5, .total_emitted_tokens = 25, .hit_stop_token = true, .truncated_at_budget = false, .stop_reason = .im_end },
        .{ .task_id = 1, .category = .code_reasoning, .passed = false, .status = .truncated_in_think, .thinking_tokens = 896, .answer_tokens = 0, .total_emitted_tokens = 896, .hit_stop_token = false, .truncated_at_budget = true, .stop_reason = .truncated_in_think },
    };
    const cand_outcomes = [_]p6cap.TaskRunTelemetry{
        .{ .task_id = 0, .category = .math, .passed = true, .status = .ok, .thinking_tokens = 22, .answer_tokens = 5, .total_emitted_tokens = 27, .hit_stop_token = true, .truncated_at_budget = false, .stop_reason = .eos },
        .{ .task_id = 1, .category = .code_reasoning, .passed = false, .status = .wrong_value, .thinking_tokens = 200, .answer_tokens = 1592, .total_emitted_tokens = 1792, .hit_stop_token = false, .truncated_at_budget = true, .stop_reason = .budget_truncated },
    };
    const c_cnt = p6cap.countStopReasons(&cand_outcomes);
    try testing.expectEqual(@as(usize, 1), c_cnt.eos);
    try testing.expectEqual(@as(usize, 0), c_cnt.im_end);
    try testing.expectEqual(@as(usize, 1), c_cnt.budget_truncated);
    try testing.expectEqual(@as(usize, 0), c_cnt.truncated_in_think);

    const line = try p6cap.formatCapabilityLedgerLineJson(testing.allocator, .{
        .partition = "dev",
        .thinking_mode = "thinking_low",
        .task_set_sha256 = "0000000000000000000000000000000000000000000000000000000000000000",
        .presence_penalty_milli = 0,
        .long_qa_prompt_tokens = 4608,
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
        .budget_multiplier = 2,
        .p7_sdpa_opt_stage = 3,
        .p6_bg_expand_budget = 60,
    }, &cand_outcomes, &nat_outcomes);
    defer testing.allocator.free(line);

    try testing.expect(std.mem.indexOf(u8, line, "\"budget_multiplier\":2") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"stop_reasons\":[\"eos\",\"budget_truncated\"]") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"native_stop_reasons\":[\"im_end\",\"truncated_in_think\"]") != null);
}

test "P7-EVAL-needles-all-prompt-lens-and-fresh-seed: hard needle generator supports 2K..128K with fresh Phase VII seed" {
    var haystack_toks: [256]u32 = undefined;
    for (&haystack_toks, 0..) |*t, i| t.* = @intCast(1000 + i);
    const haystacks = [_]p6n.HaystackSourceDoc{.{
        .source_group_id = "synthetic_doc_0",
        .domain = .fineweb_edu,
        .tokens = &haystack_toks,
    }};

    for (p6n.PHASE7_SUPPORTED_PROMPT_LENS) |plen| {
        var s_p7 = try p6n.generateHardNeedleSuite(testing.allocator, .{ .synthetic_word = .{} }, &haystacks, .{
            .partition = .dev,
            .seed = p6n.DEFAULT_PHASE7_DEV_SEED,
            .prompt_len = plen,
            .num_trials = 2,
            .swa_window = 512,
            .block_size = 16,
            .pinned_sink_blocks = 1,
            .queries_per_prefix = 1,
            .enforce_min_trials = false,
        });
        defer s_p7.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), s_p7.trials.len);
        for (s_p7.trials) |tr| {
            try testing.expectEqual(plen, tr.prompt_tokens.len);
            try testing.expect(tr.required_blocks.len > 0);
        }
        if (plen == 2048) {
            var s_p6 = try p6n.generateHardNeedleSuite(testing.allocator, .{ .synthetic_word = .{} }, &haystacks, .{
                .partition = .dev,
                .seed = p6n.DEFAULT_DEV_SEED,
                .prompt_len = plen,
                .num_trials = 2,
                .swa_window = 512,
                .block_size = 16,
                .pinned_sink_blocks = 1,
                .queries_per_prefix = 1,
                .enforce_min_trials = false,
            });
            defer s_p6.deinit(testing.allocator);
            try testing.expect(!std.mem.eql(u8, &s_p7.suite_sha256, &s_p6.suite_sha256));
        }
    }
}

test "P7-EVAL-g5-fast-prefill-and-qtile: p7_fast_prefill defaults false, propagates cleanly, and Q_tile=256/512 with Q_route=16 validate" {
    const P5Mode = generation.session.Phase5PrefillMode;
    try testing.expect(P5Mode.isValidGroupQ(64));
    try testing.expect(P5Mode.isValidGroupQ(128));
    try testing.expect(P5Mode.isValidGroupQ(256));
    try testing.expect(P5Mode.isValidGroupQ(512));
    try testing.expect(!P5Mode.isValidGroupQ(0));
    try testing.expect(!P5Mode.isValidGroupQ(1024));

    var dummy_w: refract.metal.MetalPhotonWeights = undefined;
    const def_p3 = p4.buildG2EvalPhotonConfig(.{}, 32768, 512, &dummy_w);
    try testing.expect(!def_p3.p7_fast_prefill);
    try testing.expectEqual(@as(u32, 1), def_p3.p6_decode_router_refresh);

    const fast_p3 = p4.buildG2EvalPhotonConfig(.{
        .p5_group_q = 512,
        .p6_prefill_route_q = 16,
        .p7_sdpa_opt_stage = 3,
        .p7_fast_prefill = true,
        .p6_decode_router_refresh = 2,
    }, 32768, 512, &dummy_w);
    try testing.expect(fast_p3.p7_fast_prefill);
    try testing.expectEqual(@as(u32, 512), fast_p3.prefill_group_q);
    try testing.expectEqual(@as(u32, 16), fast_p3.p6_prefill_route_q);
    try testing.expectEqual(@as(u32, 2), fast_p3.p6_decode_router_refresh);

    for ([_]u32{ 256, 512 }) |q_tile| {
        const sc = try (p6o.G1CellConfig{
            .cell = .fc_closed_loop,
            .max_context_tokens = 33280,
            .swa_window = 512,
            .sparse_recall_k = 32,
            .frontier_group_q = q_tile,
            .cache_cap_mib = 1024,
            .live_router_mode = .p6_g2b_ckv_i8,
            .p6_prefill_route_q = 16,
            .p7_sdpa_opt_stage = 3,
            .p7_fast_prefill = true,
            .p6_decode_router_refresh = 4,
        }).buildSessionConfig();
        try testing.expect(sc.p7_fast_prefill);
        try testing.expectEqual(q_tile, sc.prefill_group_q);
        try testing.expectEqual(@as(u32, 16), sc.p6_prefill_route_q);
        try testing.expectEqual(@as(u32, 4), sc.p6_decode_router_refresh);
        try testing.expectEqual(@as(u32, 0), sc.prefill_group_q % sc.p6_prefill_route_q);
        try testing.expect(sc.prefill_group_q <= sc.local_swa_window_override.?);
    }
}
