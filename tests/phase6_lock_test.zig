const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const gen_session = refract.generation.session;
const p5c = refract.conversion.phase5_corpus;
const p5l = refract.conversion.phase5_lock;
const p6cap = refract.conversion.phase6_capability;
const p6n = refract.conversion.phase6_needles;
const p6l = refract.conversion.phase6_lock;

fn hex64(comptime ch: u8) [64]u8 {
    return @splat(ch);
}

fn makeValidSuites() [2]p6l.SuiteLockEntryV3 {
    return .{
        .{
            .suite_name = "16k",
            .window_count = 24,
            .prompt_len = 16384,
            .cont_len = 512,
            .primary_native_kv_precision = "f32",
            .include_assistant_eos = false,
            .role_mask_sha256 = hex64('a'),
            .combined_window_sha256 = hex64('b'),
            .combined_prompt_sha256 = hex64('c'),
            .combined_target_sha256 = hex64('d'),
        },
        .{
            .suite_name = "128k",
            .window_count = 9,
            .prompt_len = 131072,
            .cont_len = 512,
            .primary_native_kv_precision = "i8",
            .include_assistant_eos = false,
            .role_mask_sha256 = hex64('e'),
            .combined_window_sha256 = hex64('f'),
            .combined_prompt_sha256 = hex64('1'),
            .combined_target_sha256 = hex64('2'),
        },
    };
}

fn makeValidSpecV3(suites: []const p6l.SuiteLockEntryV3, ledger_path: []const u8) p6l.Phase6PromotionLockSpec {
    return .{
        .build_git_sha = "224afd607e985b10d8ce0f4a71380e63bfb16eef",
        .build_flags = "ReleaseFast,metal4.0,arm64-macos27.3",
        .binary_sha256 = hex64('1'),
        .native_rfrt_full_sha256 = hex64('2'),
        .native_rfrt_manifest_sha256 = hex64('3'),
        .candidate_rfrt_full_sha256 = hex64('4'),
        .candidate_rfrt_manifest_sha256 = hex64('5'),
        .tokenizer_sha256 = p5c.QWEN38_TOKENIZER_SHA256,
        .tokenizer_config_sha256 = p5c.QWEN38_TOKENIZER_CONFIG_SHA256,
        .chat_template_sha256 = p5c.QWEN38_CHAT_TEMPLATE_SHA256,
        .chat_format_version = p5c.QWEN38_CHAT_FORMAT_VERSION,
        .include_assistant_eos = false,
        .dev_selection_criterion = "p6_dev_pareto_strict_causal_16k_128k",
        .source_manifest_sha256 = hex64('6'),
        .holdout_manifest_sha256 = hex64('7'),
        .tokens_bin_sha256 = hex64('8'),
        .role_masks_bin_sha256 = hex64('9'),
        .native_f32 = .{
            .kv_precision = "f32",
            .prefill_chunk = 512,
            .load_drafter = false,
            .load_mtp = false,
            .max_verify_tokens = 1,
            .batch_size = 1,
            .weight_quantization = "hint8",
        },
        .native_i8 = .{
            .kv_precision = "i8",
            .prefill_chunk = 512,
            .load_drafter = false,
            .load_mtp = false,
            .max_verify_tokens = 1,
            .batch_size = 1,
            .weight_quantization = "hint8",
        },
        .capability = .{
            .verifier_version = p6cap.CAPABILITY_VERIFIER_VERSION,
            .thinking_mode = "thinking_low",
            .presence_penalty_milli = 0,
            .max_new_tokens_math = 1024,
            .max_new_tokens_code = 896,
            .max_new_tokens_if = 512,
            .max_new_tokens_qa = 512,
            .stop_tokens_csv = "<|im_end|>,<|endoftext|>",
            .task_set_sha256 = hex64('a'),
        },
        .needle = .{
            .generator_version = p6n.PHASE6_NEEDLE_GENERATOR_VERSION,
            .corpus_manifest_sha256 = hex64('b'),
            .suite_sha256 = hex64('c'),
            .min_trials_per_context = 96,
        },
        .required_suites = suites,
        .op = .{
            .adaptive_k_max = 0,
            .adaptive_k_min = 0,
            .adaptive_mass_thresh_milli = 0,
            .adaptive_policy = p5l.ADAPTIVE_POLICY_FIXED,
            .batch_size = 1,
            .bg_adaptive_top_m = 64,
            .bg_log_w_bias_milli = 0,
            .bg_mode = "hier_adaptive",
            .block_size = 16,
            .decode_mode = "rec_gen_single_token",
            .load_drafter = false,
            .load_mtp = false,
            .max_context = 131072,
            .max_verify_tokens = 1,
            .measurement_mode = "isolated_gpu_lock",
            .p5_cache_policy = "stratified_coverage",
            .p5_group_q = 64,
            .p5_max_bg_nodes = 0,
            .p5_max_visits = 0,
            .p5_miss_policy = "demote_to_bg_summary",
            .p5_pin_sink_blocks = 1,
            .p5_query_pool_len = 1,
            .p5_router_mode = "legacy",
            .prefill_mode = "causal_group_frontier",
            .recall_halo_blocks = 1,
            .recall_k = 32,
            .recall_kv_cache_cap_mib = 1024,
            .recall_repr_mode = "compressed_kv_int8",
            .recgen_cadence = 4,
            .release_lower_enc_weights = true,
            .retain_encoder_for_multiturn = false,
            .router_artifact_sha256 = "none",
            .router_inv_temp_milli = 1000,
            .router_min_layer_frac_milli = 500,
            .router_mode = "mean_key_q",
            .router_refresh_interval = 1,
            .router_sketch_config = "none",
            .router_sketch_version = "none",
            .seed = 2026_1218,
            .strict_causal_invariance = true,
            .swa_window = 512,
            .use_fused_hint8_decode = true,
            .weight_quantization = "hint8_pc",
        },
        .expected_run_id = "p6_confirm_run_001",
        .expected_ledger_path = ledger_path,
    };
}

fn makeMatchingCtxV3(spec: *const p6l.Phase6PromotionLockSpec, suite: p6l.SuiteLockEntryV3) p6l.Phase6ConfirmationRuntimeContext {
    const comp = if (std.mem.eql(u8, suite.primary_native_kv_precision, "f32")) spec.native_f32 else spec.native_i8;
    return .{
        .phase = .confirmation,
        .partition = .holdout,
        .oracle_audit = .{},
        .build_git_sha = spec.build_git_sha,
        .build_flags = spec.build_flags,
        .binary_sha256 = spec.binary_sha256,
        .native_rfrt_full_sha256 = spec.native_rfrt_full_sha256,
        .native_rfrt_manifest_sha256 = spec.native_rfrt_manifest_sha256,
        .candidate_rfrt_full_sha256 = spec.candidate_rfrt_full_sha256,
        .candidate_rfrt_manifest_sha256 = spec.candidate_rfrt_manifest_sha256,
        .tokenizer_sha256 = spec.tokenizer_sha256,
        .tokenizer_config_sha256 = spec.tokenizer_config_sha256,
        .chat_template_sha256 = spec.chat_template_sha256,
        .chat_format_version = spec.chat_format_version,
        .include_assistant_eos = spec.include_assistant_eos,
        .dev_selection_criterion = spec.dev_selection_criterion,
        .source_manifest_sha256 = spec.source_manifest_sha256,
        .holdout_manifest_sha256 = spec.holdout_manifest_sha256,
        .tokens_bin_sha256 = spec.tokens_bin_sha256,
        .role_masks_bin_sha256 = spec.role_masks_bin_sha256,
        .active_native_comparator = comp,
        .capability = spec.capability,
        .needle = spec.needle,
        .suite_name = suite.suite_name,
        .actual_window_count = suite.window_count,
        .actual_prompt_len = suite.prompt_len,
        .actual_cont_len = suite.cont_len,
        .actual_suite_include_assistant_eos = suite.include_assistant_eos,
        .eval_windows_limit = 0,
        .per_domain_limit = 0,
        .actual_role_mask_sha256 = suite.role_mask_sha256,
        .actual_combined_window_sha256 = suite.combined_window_sha256,
        .actual_combined_prompt_sha256 = suite.combined_prompt_sha256,
        .actual_combined_target_sha256 = suite.combined_target_sha256,
        .op = spec.op,
        .run_id = spec.expected_run_id,
        .ledger_path = spec.expected_ledger_path,
    };
}

test "P6-LOCK-V3: round-trip encode/write/parse/verify & canonical determinism" {
    const allocator = testing.allocator;
    const io = testing.io;

    const tmp_dir = "zig-out/test-tmp-phase6-lock-v3";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    const suites = makeValidSuites();
    const ledger_path = "zig-out/phase6_confirm_ledger.jsonl";
    const spec = makeValidSpecV3(&suites, ledger_path);

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/phase6_lock_v3.json", .{tmp_dir});
    defer allocator.free(lock_path);

    const w1 = try p6l.writePromotionLockV3File(allocator, io, lock_path, &spec);
    const w2 = try p6l.writePromotionLockV3File(allocator, io, lock_path, &spec);
    try testing.expectEqualStrings(&w1.canonical_sha256, &w2.canonical_sha256);

    var loaded = try p6l.loadAndVerifyPhase6LockFile(allocator, io, lock_path);
    defer loaded.deinit();
    try testing.expectEqual(p6l.PROMOTION_LOCK_SCHEMA_VERSION_V3, loaded.schema_version);
    try testing.expectEqualStrings(&w1.canonical_sha256, &loaded.canonical_sha256);

    // Both `16k` (f32 comparator) and `128k` (i8 comparator) verify cleanly!
    const ctx_16k = makeMatchingCtxV3(&loaded.spec, loaded.spec.required_suites[0]);
    const t16 = try p6l.verifyPhase6ConfirmationRuntime(&loaded, &ctx_16k);
    try testing.expectEqualStrings("f32", t16.primary_native_kv_precision);

    const ctx_128k = makeMatchingCtxV3(&loaded.spec, loaded.spec.required_suites[1]);
    const t128 = try p6l.verifyPhase6ConfirmationRuntime(&loaded, &ctx_128k);
    try testing.expectEqualStrings("i8", t128.primary_native_kv_precision);
}

test "P6-LOCK-V3: 100% live OracleAuditState hook matrix & diagnostic router/repr modes fail closed" {
    const allocator = testing.allocator;
    const suites = makeValidSuites();
    const spec = makeValidSpecV3(&suites, "zig-out/phase6_confirm_ledger.jsonl");
    const enc = try p6l.encodePromotionLockV3FileBytes(allocator, &spec);
    defer allocator.free(enc.bytes);
    var loaded = try p6l.parseAndVerifyPhase6LockBytes(allocator, enc.bytes);
    defer loaded.deinit();

    const base_ctx = makeMatchingCtxV3(&loaded.spec, loaded.spec.required_suites[0]);

    // Mutate EVERY SINGLE one of the 11 OracleAuditState hooks (and every diagnostic variant)!
    const bad_audits = [_]gen_session.OracleAuditState{
        .{ .phase5_oracle_mode = .dd },
        .{ .phase5_oracle_mode = .sd },
        .{ .phase6_oracle_intervention = .required_block_replace },
        .{ .phase6_oracle_intervention = .exact_mass_shared_lag0 },
        .{ .phase6_oracle_intervention = .exact_mass_perlayer_lag0 },
        .{ .sparse_router_mode = .needle_oracle },
        .{ .sparse_router_mode = .candidate_exact_mass_oracle },
        .{ .sparse_router_mode = .fixed_trace },
        .{ .sparse_router_mode = .random_eligible },
        .{ .recall_repr_mode = .exact_kv_oracle },
        .{ .recall_repr_mode = .dense_exact_kv_oracle },
        .{ .has_oracle_target_blocks = true },
        .{ .has_oracle_required_blocks = true },
        .{ .has_fixed_recall_blocks = true },
        .{ .has_fixed_step_trace = true },
        .{ .capture_exact_kv_diagnostic = true },
        .{ .has_g1_step_probe = true },
        .{ .has_state_probe = true },
    };
    for (bad_audits) |aud| {
        var c = base_ctx;
        c.oracle_audit = aud;
        try testing.expectError(error.OracleModeForbiddenInLock, p6l.verifyPhase6ConfirmationRuntime(&loaded, &c));
    }

    // Diagnostic router_mode and recall_repr_mode inside spec MUST also fail closed!
    const diag_routers = [_][]const u8{ "oracle_exact_kv", "candidate_exact_mass_oracle", "needle_oracle", "fixed_trace", "random_eligible" };
    for (diag_routers) |rm| {
        var s = spec;
        s.op.router_mode = rm;
        try testing.expectError(error.OracleModeForbiddenInLock, p6l.validateSpecV3Invariants(&s));
    }
    const diag_reprs = [_][]const u8{ "exact_kv", "exact_kv_oracle", "dense_exact_kv_oracle" };
    for (diag_reprs) |rr| {
        var s = spec;
        s.op.recall_repr_mode = rr;
        try testing.expectError(error.OracleModeForbiddenInLock, p6l.validateSpecV3Invariants(&s));
    }
}

test "P6-LOCK-V3: closes native KV precision bypass, chunk=0, missing build ID, strict-causal & range/float holes" {
    const allocator = testing.allocator;
    const suites = makeValidSuites();
    const spec = makeValidSpecV3(&suites, "zig-out/phase6_confirm_ledger.jsonl");
    const enc = try p6l.encodePromotionLockV3FileBytes(allocator, &spec);
    defer allocator.free(enc.bytes);
    var loaded = try p6l.parseAndVerifyPhase6LockBytes(allocator, enc.bytes);
    defer loaded.deinit();

    // 1. Native KV precision bypass closed: running native_i8 under f32 suite MUST FAIL!
    {
        var c = makeMatchingCtxV3(&loaded.spec, loaded.spec.required_suites[0]);
        c.active_native_comparator = loaded.spec.native_i8;
        try testing.expectError(error.InvalidNativeComparator, p6l.verifyPhase6ConfirmationRuntime(&loaded, &c));
    }
    {
        var c = makeMatchingCtxV3(&loaded.spec, loaded.spec.required_suites[0]);
        c.active_native_comparator.prefill_chunk = 256;
        try testing.expectError(error.NativeComparatorMismatch, p6l.verifyPhase6ConfirmationRuntime(&loaded, &c));
    }

    // 2. Unresolved `native_prefill_chunk == 0` rejected!
    {
        var s = spec;
        s.native_f32.prefill_chunk = 0;
        try testing.expectError(error.UnresolvedNativePrefillChunk, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.native_i8.prefill_chunk = 0;
        try testing.expectError(error.UnresolvedNativePrefillChunk, p6l.validateSpecV3Invariants(&s));
    }

    // 3. Mandatory build identity (no optional skip!)
    {
        var s = spec;
        s.build_git_sha = "";
        try testing.expectError(error.MissingBuildIdentity, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.build_flags = "";
        try testing.expectError(error.MissingBuildIdentity, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.binary_sha256 = hex64('0');
        try testing.expectError(error.MissingBuildIdentity, p6l.validateSpecV3Invariants(&s));
    }

    // 4. Strict causal invariance violations
    const non_strict_prefills = [_][]const u8{ "causal_group_frontier_boundary_exact", "legacy_swa", "causal_row_reference" };
    for (non_strict_prefills) |pm| {
        var s = spec;
        s.op.strict_causal_invariance = true;
        s.op.prefill_mode = pm;
        try testing.expectError(error.StrictCausalInvarianceViolation, p6l.validateSpecV3Invariants(&s));
    }
    // Strict mode forbids `stateless_halo_fallback` under `compressed_kv_int8`
    {
        var s = spec;
        s.op.strict_causal_invariance = true;
        s.op.recall_repr_mode = "compressed_kv_int8";
        s.op.p5_miss_policy = "stateless_halo_fallback";
        try testing.expectError(error.InvalidCacheOrMissPolicy, p6l.validateSpecV3Invariants(&s));
    }

    // 5. Inference contract invariants
    {
        var s = spec;
        s.op.load_drafter = true;
        try testing.expectError(error.DrafterMustBeDisabled, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.load_mtp = true;
        try testing.expectError(error.MtpMustBeDisabled, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.max_verify_tokens = 2;
        try testing.expectError(error.InvalidVerifyTokens, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.batch_size = 2;
        try testing.expectError(error.InvalidBatchSize, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.retain_encoder_for_multiturn = true;
        try testing.expectError(error.RetainEncoderForbidden, p6l.validateSpecV3Invariants(&s));
    }

    // 6. Range & non-finite / sub-milli float hardening
    try testing.expectError(error.NonFiniteOrSubMilliFloat, p6l.roundMilliStrict(std.math.nan(f32)));
    try testing.expectError(error.NonFiniteOrSubMilliFloat, p6l.roundMilliStrict(std.math.inf(f32)));
    try testing.expectError(error.NonFiniteOrSubMilliFloat, p6l.roundMilliStrict(-std.math.inf(f32)));
    try testing.expectError(error.NonFiniteOrSubMilliFloat, p6l.roundMilliStrict(1.2345));
    try testing.expectEqual(@as(i32, 1250), try p6l.roundMilliStrict(1.25));

    {
        var s = spec;
        s.op.router_inv_temp_milli = 0;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.router_min_layer_frac_milli = -1;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.router_min_layer_frac_milli = 1000;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.swa_window = 0;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.block_size = 0;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.recgen_cadence = 0;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.router_refresh_interval = 0;
        try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.router_artifact_sha256 = "not-a-sha";
        try testing.expectError(error.InvalidArtifactHash, p6l.validateSpecV3Invariants(&s));
    }

    // 7. Duplicate suite_name shadowing & non-fixed adaptive_k_max == 0 MUST fail closed!
    {
        var dup_suites = suites;
        dup_suites[1].suite_name = dup_suites[0].suite_name;
        var s = spec;
        s.required_suites = &dup_suites;
        try testing.expectError(error.InvalidPromotionLock, p6l.validateSpecV3Invariants(&s));
    }
    {
        var s = spec;
        s.op.adaptive_policy = p5l.ADAPTIVE_POLICY_K_BOUNDS;
        s.op.adaptive_k_min = 8;
        s.op.adaptive_k_max = 0;
        try testing.expectError(error.InvalidAdaptivePolicy, p6l.validateSpecV3Invariants(&s));
    }

    // 8. Protected P1-P5 ledger/lock/manifest paths
    try testing.expectError(error.ProtectedHistoricalPath, p6l.validatePhase6LedgerPath("docs/experiments/wsp/phase5_ledger.jsonl"));
    try testing.expectError(error.ProtectedHistoricalPath, p6l.validatePhase6LedgerPath("docs/experiments/wsp/phase5_promotion_lock.json"));
    try testing.expectError(error.ProtectedHistoricalPath, p6l.validatePhase6LedgerPath("docs/experiments/wsp/phase6_control_manifest.json"));
}

test "P6-LOCK-V3: 100% field-by-field runtime mutation matrix (every top-level, comparator, suite, capability, needle & op field)" {
    const allocator = testing.allocator;
    const suites = makeValidSuites();
    const spec = makeValidSpecV3(&suites, "zig-out/phase6_confirm_ledger.jsonl");
    const enc = try p6l.encodePromotionLockV3FileBytes(allocator, &spec);
    defer allocator.free(enc.bytes);
    var loaded = try p6l.parseAndVerifyPhase6LockBytes(allocator, enc.bytes);
    defer loaded.deinit();

    const base = makeMatchingCtxV3(&loaded.spec, loaded.spec.required_suites[0]);
    const expectFail = struct {
        fn check(l: *const p6l.LoadedPhase6Lock, c: *const p6l.Phase6ConfirmationRuntimeContext) !void {
            if (p6l.verifyPhase6ConfirmationRuntime(l, c)) |_| {
                return error.MutationWasNotRejected;
            } else |_| {}
        }
    }.check;

    // Top-level runtime fields (every single one!)
    { var c = base; c.phase = .dev; try expectFail(&loaded, &c); }
    { var c = base; c.partition = .dev; try expectFail(&loaded, &c); }
    { var c = base; c.build_git_sha = "deadbeef0000000"; try expectFail(&loaded, &c); }
    { var c = base; c.build_flags = "Debug"; try expectFail(&loaded, &c); }
    { var c = base; c.binary_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.native_rfrt_full_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.native_rfrt_manifest_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.candidate_rfrt_full_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.candidate_rfrt_manifest_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.tokenizer_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.tokenizer_config_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.chat_template_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.chat_format_version = "other_v1"; try expectFail(&loaded, &c); }
    { var c = base; c.include_assistant_eos = true; try expectFail(&loaded, &c); }
    { var c = base; c.dev_selection_criterion = "other"; try expectFail(&loaded, &c); }
    { var c = base; c.source_manifest_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.holdout_manifest_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.tokens_bin_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.role_masks_bin_sha256 = hex64('a'); try expectFail(&loaded, &c); }
    { var c = base; c.eval_windows_limit = 4; try expectFail(&loaded, &c); }
    { var c = base; c.per_domain_limit = 2; try expectFail(&loaded, &c); }
    { var c = base; c.run_id = "wrong_run"; try expectFail(&loaded, &c); }
    { var c = base; c.ledger_path = "zig-out/other_ledger.jsonl"; try expectFail(&loaded, &c); }

    // Suite fields (every single one!)
    { var c = base; c.suite_name = "4k"; try expectFail(&loaded, &c); }
    { var c = base; c.actual_window_count = 12; try expectFail(&loaded, &c); }
    { var c = base; c.actual_prompt_len = 8192; try expectFail(&loaded, &c); }
    { var c = base; c.actual_cont_len = 256; try expectFail(&loaded, &c); }
    { var c = base; c.actual_suite_include_assistant_eos = true; try expectFail(&loaded, &c); }
    { var c = base; c.actual_role_mask_sha256 = hex64('9'); try expectFail(&loaded, &c); }
    { var c = base; c.actual_combined_window_sha256 = hex64('9'); try expectFail(&loaded, &c); }
    { var c = base; c.actual_combined_prompt_sha256 = hex64('9'); try expectFail(&loaded, &c); }
    { var c = base; c.actual_combined_target_sha256 = hex64('9'); try expectFail(&loaded, &c); }

    // Active Native Comparator fields (every single one!)
    { var c = base; c.active_native_comparator.kv_precision = "i8"; try expectFail(&loaded, &c); }
    { var c = base; c.active_native_comparator.prefill_chunk = 128; try expectFail(&loaded, &c); }
    { var c = base; c.active_native_comparator.load_drafter = true; try expectFail(&loaded, &c); }
    { var c = base; c.active_native_comparator.load_mtp = true; try expectFail(&loaded, &c); }
    { var c = base; c.active_native_comparator.max_verify_tokens = 4; try expectFail(&loaded, &c); }
    { var c = base; c.active_native_comparator.batch_size = 2; try expectFail(&loaded, &c); }
    { var c = base; c.active_native_comparator.weight_quantization = "f16"; try expectFail(&loaded, &c); }

    // Capability binding fields (every single one!)
    { var c = base; c.capability.verifier_version = "v0"; try expectFail(&loaded, &c); }
    { var c = base; c.capability.thinking_mode = "non_thinking"; try expectFail(&loaded, &c); }
    { var c = base; c.capability.presence_penalty_milli = 1500; try expectFail(&loaded, &c); }
    { var c = base; c.capability.max_new_tokens_math = 224; try expectFail(&loaded, &c); }
    { var c = base; c.capability.max_new_tokens_code = 128; try expectFail(&loaded, &c); }
    { var c = base; c.capability.max_new_tokens_if = 128; try expectFail(&loaded, &c); }
    { var c = base; c.capability.max_new_tokens_qa = 64; try expectFail(&loaded, &c); }
    { var c = base; c.capability.stop_tokens_csv = "<|im_end|>"; try expectFail(&loaded, &c); }
    { var c = base; c.capability.task_set_sha256 = hex64('9'); try expectFail(&loaded, &c); }

    // Needle binding fields (every single one!)
    { var c = base; c.needle.generator_version = "v0"; try expectFail(&loaded, &c); }
    { var c = base; c.needle.corpus_manifest_sha256 = hex64('9'); try expectFail(&loaded, &c); }
    { var c = base; c.needle.suite_sha256 = hex64('9'); try expectFail(&loaded, &c); }
    { var c = base; c.needle.min_trials_per_context = 24; try expectFail(&loaded, &c); }

    // OperatingPointLockV3 fields (ALL 43 fields mutated one by one!)
    { var c = base; c.op.adaptive_k_max = 32; try expectFail(&loaded, &c); }
    { var c = base; c.op.adaptive_k_min = 8; try expectFail(&loaded, &c); }
    { var c = base; c.op.adaptive_mass_thresh_milli = 900; try expectFail(&loaded, &c); }
    { var c = base; c.op.adaptive_policy = p5l.ADAPTIVE_POLICY_K_BOUNDS; try expectFail(&loaded, &c); }
    { var c = base; c.op.batch_size = 2; try expectFail(&loaded, &c); }
    { var c = base; c.op.bg_adaptive_top_m = 32; try expectFail(&loaded, &c); }
    { var c = base; c.op.bg_log_w_bias_milli = 100; try expectFail(&loaded, &c); }
    { var c = base; c.op.bg_mode = "mean"; try expectFail(&loaded, &c); }
    { var c = base; c.op.block_size = 32; try expectFail(&loaded, &c); }
    { var c = base; c.op.decode_mode = "exact_single_token"; try expectFail(&loaded, &c); }
    { var c = base; c.op.load_drafter = true; try expectFail(&loaded, &c); }
    { var c = base; c.op.load_mtp = true; try expectFail(&loaded, &c); }
    { var c = base; c.op.max_context = 65536; try expectFail(&loaded, &c); }
    { var c = base; c.op.max_verify_tokens = 2; try expectFail(&loaded, &c); }
    { var c = base; c.op.measurement_mode = "latch_isolated"; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_cache_policy = "lru"; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_cache_policy = "causal_salience_hybrid"; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_group_q = 32; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_max_bg_nodes = 16; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_max_visits = 8; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_miss_policy = "stateless_halo_fallback"; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_pin_sink_blocks = 2; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_query_pool_len = 2; try expectFail(&loaded, &c); }
    { var c = base; c.op.p5_router_mode = "extrema"; try expectFail(&loaded, &c); }
    { var c = base; c.op.prefill_mode = "causal_group_frontier_boundary_exact"; try expectFail(&loaded, &c); }
    { var c = base; c.op.recall_halo_blocks = 2; try expectFail(&loaded, &c); }
    { var c = base; c.op.recall_k = 16; try expectFail(&loaded, &c); }
    { var c = base; c.op.recall_kv_cache_cap_mib = 512; try expectFail(&loaded, &c); }
    { var c = base; c.op.recall_repr_mode = "stateless_halo"; try expectFail(&loaded, &c); }
    { var c = base; c.op.p6_causal_turn_trigger_enabled = true; c.op.p6_causal_turn_trigger_tokens_csv = "151644,151645"; try expectFail(&loaded, &c); }
    { var c = base; c.op.p6_prefill_route_q = 16; try expectFail(&loaded, &c); }
    { var c = base; c.op.p6_router_sticky_beta_milli = 250; try expectFail(&loaded, &c); }
    { var c = base; c.op.p6_router_sticky_gamma_milli = 900; try expectFail(&loaded, &c); }
    { var c = base; c.op.p6_router_xlayer_alpha_milli = 500; try expectFail(&loaded, &c); }
    { var c = base; c.op.recgen_cadence = 8; try expectFail(&loaded, &c); }
    { var c = base; c.op.release_lower_enc_weights = false; try expectFail(&loaded, &c); }
    { var c = base; c.op.retain_encoder_for_multiturn = true; try expectFail(&loaded, &c); }
    const f_sha = hex64('f');
    { var c = base; c.op.router_artifact_sha256 = &f_sha; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_inv_temp_milli = 2000; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_min_layer_frac_milli = 250; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_mode = "lightning_indexer"; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_mode = "p6_g2b_ckv_i8"; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_refresh_interval = 4; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_sketch_config = "dim=32"; try expectFail(&loaded, &c); }
    { var c = base; c.op.router_sketch_version = "p6_sketch_v1"; try expectFail(&loaded, &c); }
    { var c = base; c.op.seed = 999; try expectFail(&loaded, &c); }
    { var c = base; c.op.strict_causal_invariance = false; try expectFail(&loaded, &c); }
    { var c = base; c.op.swa_window = 256; try expectFail(&loaded, &c); }
    { var c = base; c.op.use_fused_hint8_decode = false; try expectFail(&loaded, &c); }
    { var c = base; c.op.weight_quantization = "hint8"; try expectFail(&loaded, &c); }

    // Positive + negative round-trip for Phase VI G2-B router + G3 causal_salience_hybrid + turn-trigger + sticky operating point.
    var p6_spec = spec;
    p6_spec.op.router_mode = "p6_g2b_ckv_i8";
    p6_spec.op.p5_cache_policy = "causal_salience_hybrid";
    p6_spec.op.p6_causal_turn_trigger_enabled = true;
    p6_spec.op.p6_causal_turn_trigger_tokens_csv = "151644,151645,151667,151668";
    p6_spec.op.p6_prefill_route_q = 16;
    p6_spec.op.p6_router_sticky_gamma_milli = 850;
    p6_spec.op.p6_router_sticky_beta_milli = 250;
    p6_spec.op.p6_router_xlayer_alpha_milli = 500;
    const enc_p6 = try p6l.encodePromotionLockV3FileBytes(allocator, &p6_spec);
    defer allocator.free(enc_p6.bytes);
    var loaded_p6 = try p6l.parseAndVerifyPhase6LockBytes(allocator, enc_p6.bytes);
    defer loaded_p6.deinit();
    const base_p6 = makeMatchingCtxV3(&loaded_p6.spec, loaded_p6.spec.required_suites[0]);
    _ = try p6l.verifyPhase6ConfirmationRuntime(&loaded_p6, &base_p6);
    { var c = base_p6; c.op.router_mode = "mean_key_q"; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p5_cache_policy = "stratified_coverage"; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p6_causal_turn_trigger_enabled = false; c.op.p6_causal_turn_trigger_tokens_csv = "none"; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p6_causal_turn_trigger_tokens_csv = "151644,151645"; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p6_router_sticky_gamma_milli = 800; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p6_router_sticky_beta_milli = 0; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p6_router_xlayer_alpha_milli = 0; try expectFail(&loaded_p6, &c); }
    { var c = base_p6; c.op.p6_prefill_route_q = 0; try expectFail(&loaded_p6, &c); }

    // Negative invariant validation for sticky ranges & turn-trigger token CSV formatting.
    { var bad = p6_spec; bad.op.p6_prefill_route_q = 24; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_prefill_route_q = 128; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_router_sticky_gamma_milli = -1; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_router_sticky_gamma_milli = 1001; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_router_sticky_beta_milli = -1; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_router_xlayer_alpha_milli = -1; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_router_xlayer_alpha_milli = 1001; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_causal_turn_trigger_tokens_csv = "none"; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_causal_turn_trigger_tokens_csv = "151645,151644"; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_causal_turn_trigger_tokens_csv = "151644,151644"; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = p6_spec; bad.op.p6_causal_turn_trigger_tokens_csv = "0151644"; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }
    { var bad = spec; bad.op.p6_causal_turn_trigger_enabled = false; bad.op.p6_causal_turn_trigger_tokens_csv = "151644"; try testing.expectError(error.InvalidRangeOrParameter, p6l.validateSpecV3Invariants(&bad)); }

    // Canonical token-ID CSV formatter & zero-alloc matcher.
    const raw_ids = [_]u32{ 151668, 151644, 151645, 151667, 151644 };
    const canon_csv = try p6l.formatCanonicalTokenIdsCsv(allocator, &raw_ids);
    defer allocator.free(canon_csv);
    try testing.expectEqualStrings("151644,151645,151667,151668", canon_csv);
    try testing.expect(p6l.tokenIdsMatchCanonicalCsv(&raw_ids, canon_csv));
    try testing.expect(!p6l.tokenIdsMatchCanonicalCsv(&[_]u32{ 151644, 151645 }, canon_csv));
    try testing.expect(p6l.tokenIdsMatchCanonicalCsv(&.{}, "none"));
    try testing.expect(!p6l.tokenIdsMatchCanonicalCsv(&.{}, canon_csv));
}

test "P6-LOCK-V3: unknown extra keys, duplicate keys, canonical hash tamper & v1/v2 downgrade rejection" {
    const allocator = testing.allocator;
    const io = testing.io;
    const suites = makeValidSuites();
    const spec = makeValidSpecV3(&suites, "zig-out/phase6_confirm_ledger.jsonl");
    const enc = try p6l.encodePromotionLockV3FileBytes(allocator, &spec);
    defer allocator.free(enc.bytes);

    // 1. Extra unknown keys injected into ALL 8 object scopes MUST fail!
    const extra_injections = [_]struct { needle: []const u8, repl: []const u8 }{
        .{ .needle = "{\"schema_version\":3,", .repl = "{\"extra_root\":1,\"schema_version\":3," },
        .{ .needle = "\"spec\":{", .repl = "\"spec\":{\"extra_spec\":1," },
        .{ .needle = "\"native_f32\":{", .repl = "\"native_f32\":{\"extra_f32\":1," },
        .{ .needle = "\"native_i8\":{", .repl = "\"native_i8\":{\"extra_i8\":1," },
        .{ .needle = "\"capability\":{", .repl = "\"capability\":{\"extra_cap\":1," },
        .{ .needle = "\"needle\":{", .repl = "\"needle\":{\"extra_needle\":1," },
        .{ .needle = "\"required_suites\":[{", .repl = "\"required_suites\":[{\"extra_suite\":1," },
        .{ .needle = "\"op\":{", .repl = "\"op\":{\"extra_op\":1," },
    };
    for (extra_injections) |inj| {
        const bad = try std.mem.replaceOwned(u8, allocator, enc.bytes, inj.needle, inj.repl);
        defer allocator.free(bad);
        try testing.expectError(error.InvalidPromotionLock, p6l.parseAndVerifyPhase6LockBytes(allocator, bad));
    }
    // 4. Duplicate key injected MUST fail
    {
        const bad = try std.mem.replaceOwned(u8, allocator, enc.bytes, "\"seed\":20261218,", "\"seed\":20261218,\"seed\":20261218,");
        defer allocator.free(bad);
        try testing.expectError(error.InvalidPromotionLock, p6l.parseAndVerifyPhase6LockBytes(allocator, bad));
    }
    // 5. Canonical hash tamper MUST fail
    {
        const bad = try std.mem.replaceOwned(u8, allocator, enc.bytes, "\"recall_k\":32", "\"recall_k\":16");
        defer allocator.free(bad);
        try testing.expectError(error.CanonicalHashMismatch, p6l.parseAndVerifyPhase6LockBytes(allocator, bad));
    }
    // 6. v2 downgrade attempt MUST fail on `parseAndVerifyPhase6LockBytes`
    {
        const bad_v2 = try std.mem.replaceOwned(u8, allocator, enc.bytes, "\"schema_version\":3", "\"schema_version\":2");
        defer allocator.free(bad_v2);
        try testing.expectError(error.UnsupportedPromotionLockSchemaVersion, p6l.parseAndVerifyPhase6LockBytes(allocator, bad_v2));
    }

    // 7. Historical immutable Phase V v1 lock (`a63d7831...`) rejected by v3 loader, cleanly readable by audit-only loader!
    const p5_lock_path = "docs/experiments/wsp/phase5_promotion_lock.json";
    if (std.Io.Dir.cwd().readFileAlloc(io, p5_lock_path, allocator, .unlimited)) |p5_bytes| {
        defer allocator.free(p5_bytes);
        try testing.expectError(error.UnsupportedPromotionLockSchemaVersion, p6l.parseAndVerifyPhase6LockBytes(allocator, p5_bytes));
        var audited = try p6l.parseHistoricalLockBytesForAudit(allocator, p5_bytes);
        defer audited.deinit();
        switch (audited) {
            .historical_v1_or_v2 => |h| {
                try testing.expect(h.is_historical_v1);
                try testing.expectEqualStrings("a63d783150054bca38df735e0aaf531ae12fe1bc765f983eb5090349d6bfb2ce", &h.canonical_sha256);
            },
            .current_v3 => return error.UnexpectedV3,
        }
    } else |_| {}
}

test "P6-LOCK-V3: Schema v4 holdout suite hash computation, f32/i8 precision threshold & round-trip seal" {
    const allocator = testing.allocator;
    const io = testing.io;
    const p2e = refract.conversion.phase2_eval;
    const p3e = refract.conversion.phase3_eval;

    const tmp_dir = "zig-out/test-tmp-phase6-lock-gen";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    // Write tiny synthetic tokens.bin (64 tokens) and role_masks.bin (64 bytes).
    var toks: [64]u32 = undefined;
    var raw_toks: [64 * 4]u8 = undefined;
    var roles: [64]p5c.ChatTokenRole = undefined;
    var raw_roles: [64]u8 = undefined;
    for (0..64) |i| {
        toks[i] = @intCast(100 + i);
        std.mem.writeInt(u32, raw_toks[i * 4 ..][0..4], toks[i], .little);
        roles[i] = .ordinary_content;
        raw_roles[i] = @intFromEnum(p5c.ChatTokenRole.ordinary_content);
    }
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokens.bin", .{tmp_dir});
    defer allocator.free(tok_path);
    const role_path = try std.fmt.allocPrint(allocator, "{s}/role_masks.bin", .{tmp_dir});
    defer allocator.free(role_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_path, .data = &raw_toks });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = role_path, .data = &raw_roles });

    const tok_sha = p3e.hashBytesHex(&raw_toks);
    const role_sha = p3e.hashBytesHex(&raw_roles);

    const w0_toks = toks[0..32];
    const w0_p_sha = p2e.hashTokenSliceHex(w0_toks[0..24]);
    const w0_t_sha = p2e.hashTokenSliceHex(w0_toks[24..32]);
    const w0_w_sha = p2e.hashTokenSliceHex(w0_toks);
    const w0_r_sha = p5c.hashRoleSliceHex(roles[0..32]);

    const w1_toks = toks[32..64];
    const w1_p_sha = p2e.hashTokenSliceHex(w1_toks[0..28]);
    const w1_t_sha = p2e.hashTokenSliceHex(w1_toks[28..32]);
    const w1_w_sha = p2e.hashTokenSliceHex(w1_toks);
    const w1_r_sha = p5c.hashRoleSliceHex(roles[32..64]);

    const hold_man_path = try std.fmt.allocPrint(allocator, "{s}/holdout_manifest.json", .{tmp_dir});
    defer allocator.free(hold_man_path);
    const hold_json = try std.fmt.allocPrint(
        allocator,
        "{{\"schema_version\":4,\"partition\":\"holdout\",\"tokens_bin_path\":\"{s}\",\"tokens_bin_sha256\":\"{s}\",\"role_masks_bin_path\":\"{s}\",\"role_masks_bin_sha256\":\"{s}\",\"windows\":[" ++
            "{{\"window_id\":\"w0\",\"suite\":\"short_s\",\"domain\":\"fineweb_edu\",\"packing\":\"contiguous\",\"token_offset\":0,\"token_len\":32,\"role_offset\":0,\"prompt_len\":24,\"cont_len\":8,\"prompt_sha256\":\"{s}\",\"target_sha256\":\"{s}\",\"window_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"doc_ids\":\"d0\",\"group_keys\":\"g0\"}}," ++
            "{{\"window_id\":\"w1\",\"suite\":\"long_s\",\"domain\":\"dolma_books\",\"packing\":\"contiguous\",\"token_offset\":32,\"token_len\":32,\"role_offset\":32,\"prompt_len\":28,\"cont_len\":4,\"prompt_sha256\":\"{s}\",\"target_sha256\":\"{s}\",\"window_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"doc_ids\":\"d1\",\"group_keys\":\"g1\"}}" ++
            "]}}",
        .{
            tok_path, &tok_sha, role_path, &role_sha,
            &w0_p_sha, &w0_t_sha, &w0_w_sha, &w0_r_sha,
            &w1_p_sha, &w1_t_sha, &w1_w_sha, &w1_r_sha,
        },
    );
    defer allocator.free(hold_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = hold_man_path, .data = hold_json });

    // Non-holdout manifest MUST fail closed with HoldoutPartitionRequired!
    const dev_man_path = try std.fmt.allocPrint(allocator, "{s}/dev_manifest.json", .{tmp_dir});
    defer allocator.free(dev_man_path);
    const dev_json = try std.mem.replaceOwned(u8, allocator, hold_json, "\"partition\":\"holdout\"", "\"partition\":\"dev\"");
    defer allocator.free(dev_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dev_man_path, .data = dev_json });
    try testing.expectError(
        error.HoldoutPartitionRequired,
        p6l.computePhase6HoldoutSuiteLockEntries(allocator, io, dev_man_path, &.{ "short_s" }, false, 24),
    );

    // Threshold 24 -> `short_s` (prompt_len=24) binds "f32", `long_s` (prompt_len=28) binds "i8"!
    var data = try p6l.computePhase6HoldoutSuiteLockEntries(allocator, io, hold_man_path, &.{ "short_s", "long_s" }, false, 24);
    defer data.deinit(allocator);
    try testing.expectEqual(@as(usize, 2), data.entries.len);
    try testing.expectEqualStrings("f32", data.entries[0].primary_native_kv_precision);
    try testing.expectEqualStrings("i8", data.entries[1].primary_native_kv_precision);
    try testing.expectEqualStrings(&tok_sha, &data.tokens_bin_sha256);
    try testing.expectEqualStrings(&role_sha, &data.role_masks_bin_sha256);

    // Round-trip seal via writePromotionLockV3File + loadAndVerifyPhase6LockFile
    const base_suites = makeValidSuites();
    var spec = makeValidSpecV3(&base_suites, "zig-out/phase6_confirm_ledger.jsonl");
    spec.holdout_manifest_sha256 = data.holdout_manifest_sha256;
    spec.tokens_bin_sha256 = data.tokens_bin_sha256;
    spec.role_masks_bin_sha256 = data.role_masks_bin_sha256;
    spec.required_suites = data.entries;
    spec.op.router_mode = "p6_g2b_ckv_i8";
    spec.op.p5_cache_policy = "causal_salience_hybrid";
    spec.op.p6_prefill_route_q = 16;
    spec.op.p6_causal_turn_trigger_enabled = true;
    spec.op.p6_causal_turn_trigger_tokens_csv = "151644,151645,151667,151668";
    spec.op.p6_router_sticky_beta_milli = 250;
    spec.op.p6_router_xlayer_alpha_milli = 500;

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/phase6_promotion_lock.json", .{tmp_dir});
    defer allocator.free(lock_path);
    const written = try p6l.writePromotionLockV3File(allocator, io, lock_path, &spec);
    var loaded = try p6l.loadAndVerifyPhase6LockFile(allocator, io, lock_path);
    defer loaded.deinit();
    try testing.expectEqualStrings(&written.canonical_sha256, &loaded.canonical_sha256);
    try testing.expectEqual(@as(usize, 2), loaded.spec.required_suites.len);
    try testing.expectEqualStrings("f32", loaded.spec.required_suites[0].primary_native_kv_precision);
    try testing.expectEqualStrings("i8", loaded.spec.required_suites[1].primary_native_kv_precision);
}

test "P6-LOCK-V3: g2_eval and g6_recgen Lock v3 confirmation dispatch (f32/i8 comparators + fail-closed)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const model = refract.model;
    const p2e = refract.conversion.phase2_eval;
    const p3e = refract.conversion.phase3_eval;
    const p4p = refract.conversion.phase4_pipeline;
    const p5r = refract.conversion.phase5_recgen;

    const tmp_dir = "zig-out/test-tmp-phase6-lock-dispatch";
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    // 1. Write synthetic tokenizer assets, binary, sources manifest, and two synthetic RFRT checkpoints.
    const tok_json_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{tmp_dir});
    defer allocator.free(tok_json_path);
    const tok_cfg_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{tmp_dir});
    defer allocator.free(tok_cfg_path);
    const chat_tpl_path = try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{tmp_dir});
    defer allocator.free(chat_tpl_path);
    const bin_path = try std.fmt.allocPrint(allocator, "{s}/refract-convert-p6-active", .{tmp_dir});
    defer allocator.free(bin_path);
    const src_path = try std.fmt.allocPrint(allocator, "{s}/sources.json", .{tmp_dir});
    defer allocator.free(src_path);
    const nat_rfrt_path = try std.fmt.allocPrint(allocator, "{s}/native.rfrt", .{tmp_dir});
    defer allocator.free(nat_rfrt_path);
    const cand_rfrt_path = try std.fmt.allocPrint(allocator, "{s}/cand.rfrt", .{tmp_dir});
    defer allocator.free(cand_rfrt_path);
    const ledger_path = try std.fmt.allocPrint(allocator, "{s}/phase6_test_ledger.jsonl", .{tmp_dir});
    defer allocator.free(ledger_path);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_json_path, .data = "{\"version\":\"1.0\"}" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_cfg_path, .data = "{\"eos_token\":\"<|im_end|>\"}" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = chat_tpl_path, .data = "{{ messages }}" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bin_path, .data = "REFRACT-P6-BINARY-V3" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = src_path, .data = "{\"sources\":[\"fineweb_edu\"]}" });

    {
        const meta = try model.HierarchyMeta.initUniform(.{
            .vocab_size = 16,
            .enc_embed_dim = 4,
            .hidden_dim = 8,
            .d_ff = 16,
            .n_heads = 2,
            .n_kv_heads = 1,
            .head_dim = 4,
            .n_layers = 1,
            .chunk_sizes = &.{2},
            .prefix_lens = &.{1},
        });
        const nb = try model.serializeSyntheticFixture(allocator, meta, 6001);
        defer allocator.free(nb);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = nat_rfrt_path, .data = nb });
        const cb = try model.serializeSyntheticFixture(allocator, meta, 6002);
        defer allocator.free(cb);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cand_rfrt_path, .data = cb });
    }

    const nat_id = try p5l.computeRfrtIdentity(allocator, io, nat_rfrt_path);
    const cand_id = try p5l.computeRfrtIdentity(allocator, io, cand_rfrt_path);
    const bin_sha = try p3e.hashFileHex(allocator, io, bin_path);
    const src_sha = try p3e.hashFileHex(allocator, io, src_path);
    const assets = try p5c.hashQwen38TokenizerAssets(allocator, io, tmp_dir);

    // 2. Write synthetic Schema v4 holdout manifest (`16k` suite with 1 window).
    var toks: [32]u32 = undefined;
    var raw_toks: [32 * 4]u8 = undefined;
    var roles: [32]p5c.ChatTokenRole = undefined;
    var raw_roles: [32]u8 = undefined;
    for (0..32) |i| {
        toks[i] = @intCast(200 + i);
        std.mem.writeInt(u32, raw_toks[i * 4 ..][0..4], toks[i], .little);
        roles[i] = .ordinary_content;
        raw_roles[i] = @intFromEnum(p5c.ChatTokenRole.ordinary_content);
    }
    const tok_bin_path = try std.fmt.allocPrint(allocator, "{s}/tokens.bin", .{tmp_dir});
    defer allocator.free(tok_bin_path);
    const role_bin_path = try std.fmt.allocPrint(allocator, "{s}/role_masks.bin", .{tmp_dir});
    defer allocator.free(role_bin_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_bin_path, .data = &raw_toks });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = role_bin_path, .data = &raw_roles });

    const tok_bin_sha = p3e.hashBytesHex(&raw_toks);
    const role_bin_sha = p3e.hashBytesHex(&raw_roles);
    const w0_p_sha = p2e.hashTokenSliceHex(toks[0..24]);
    const w0_t_sha = p2e.hashTokenSliceHex(toks[24..32]);
    const w0_w_sha = p2e.hashTokenSliceHex(&toks);
    const w0_r_sha = p5c.hashRoleSliceHex(&roles);

    const hold_man_path = try std.fmt.allocPrint(allocator, "{s}/phase6_holdout_manifest.json", .{tmp_dir});
    defer allocator.free(hold_man_path);
    const hold_json = try std.fmt.allocPrint(
        allocator,
        "{{\"schema_version\":4,\"partition\":\"holdout\",\"tokens_bin_path\":\"{s}\",\"tokens_bin_sha256\":\"{s}\",\"role_masks_bin_path\":\"{s}\",\"role_masks_bin_sha256\":\"{s}\",\"windows\":[" ++
            "{{\"window_id\":\"h0\",\"suite\":\"16k\",\"domain\":\"fineweb_edu\",\"packing\":\"contiguous\",\"token_offset\":0,\"token_len\":32,\"role_offset\":0,\"prompt_len\":24,\"cont_len\":8,\"prompt_sha256\":\"{s}\",\"target_sha256\":\"{s}\",\"window_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"doc_ids\":\"d0\",\"group_keys\":\"g0\"}}" ++
            "]}}",
        .{ tok_bin_path, &tok_bin_sha, role_bin_path, &role_bin_sha, &w0_p_sha, &w0_t_sha, &w0_w_sha, &w0_r_sha },
    );
    defer allocator.free(hold_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = hold_man_path, .data = hold_json });

    var hdata = try p6l.computePhase6HoldoutSuiteLockEntries(allocator, io, hold_man_path, &.{"16k"}, false, p6l.DEFAULT_NATIVE_F32_MAX_PROMPT_LEN);
    defer hdata.deinit(allocator);

    // 3. Seal Lock v3 matching OP-P6-Bal (`p6_g2b_ckv_i8`, `Q=64`, `Q_route=16`, `turn_trigger`, `xl=500`, `chunk=1024`).
    const base_suites = makeValidSuites();
    var spec = makeValidSpecV3(&base_suites, ledger_path);
    spec.build_git_sha = "ca6da3c5dcdf6483c5e859d1122e9dfa2bc14ac3";
    spec.build_flags = "zig build convert -Doptimize=ReleaseFast";
    spec.binary_sha256 = bin_sha;
    spec.native_rfrt_full_sha256 = nat_id.full_sha256;
    spec.native_rfrt_manifest_sha256 = nat_id.manifest_sha256;
    spec.candidate_rfrt_full_sha256 = cand_id.full_sha256;
    spec.candidate_rfrt_manifest_sha256 = cand_id.manifest_sha256;
    spec.tokenizer_sha256 = assets.tokenizer_sha256;
    spec.tokenizer_config_sha256 = assets.tokenizer_config_sha256;
    spec.chat_template_sha256 = assets.chat_template_sha256;
    spec.source_manifest_sha256 = src_sha;
    spec.holdout_manifest_sha256 = hdata.holdout_manifest_sha256;
    spec.tokens_bin_sha256 = hdata.tokens_bin_sha256;
    spec.role_masks_bin_sha256 = hdata.role_masks_bin_sha256;
    spec.required_suites = hdata.entries;
    spec.expected_run_id = "p6_g7_confirm";
    spec.native_f32.prefill_chunk = 1024;
    spec.native_i8.prefill_chunk = 1024;
    spec.op.p5_cache_policy = "causal_salience_hybrid";
    spec.op.p5_max_bg_nodes = 64;
    spec.op.p5_max_visits = 256;
    spec.op.p5_query_pool_len = 8;
    spec.op.router_mode = "p6_g2b_ckv_i8";
    spec.op.router_sketch_config = "sb=2,alpha=4,tau=750,kmin=16,acov=0,slack=0";
    spec.op.router_sketch_version = "p6_g2b_ckv_i8_v1";
    spec.op.p6_causal_turn_trigger_enabled = true;
    spec.op.p6_causal_turn_trigger_tokens_csv = "248045,248046,248068,248069";
    spec.op.p6_prefill_route_q = 16;
    spec.op.p6_router_sticky_gamma_milli = 850;
    spec.op.p6_router_sticky_beta_milli = 250;
    spec.op.p6_router_xlayer_alpha_milli = 500;
    spec.op.seed = 42;

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/phase6_promotion_lock.json", .{tmp_dir});
    defer allocator.free(lock_path);
    const written = try p6l.writePromotionLockV3File(allocator, io, lock_path, &spec);

    const trig = [_]u32{ 248045, 248046, 248068, 248069 };
    const base_g2 = p4p.Phase4Config{
        .hf_dir = tmp_dir,
        .manifest_path = hold_man_path,
        .suite_name = "16k",
        .photon_rfrt_path = cand_rfrt_path,
        .native_hint8_rfrt_path = null,
        .ledger_out_path = ledger_path,
        .run_id = "p6_g7_confirm:16k_cand",
        .max_context_tokens = 16896,
        .recall_k = 32,
        .bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 64,
        .bg_log_w_bias = 0.0,
        .router_mode = .p6_g2b_ckv_i8,
        .router_refresh_interval = 1,
        .router_inv_temp = 1.0,
        .router_min_layer_frac = 0.5,
        .use_fused_hint8_decode = true,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_halo_blocks = 1,
        .recall_kv_cache_cap_mib = 1024,
        .native_kv_precision = .f32,
        .native_prefill_chunk = 1024,
        .allow_confirmation = true,
        .promotion_lock_path = lock_path,
        .build_git_sha = spec.build_git_sha,
        .build_flags = spec.build_flags,
        .binary_path = bin_path,
        .source_manifest_path = src_path,
        .measurement_mode = "direct_monotonic",
        .seed = 42,
        .p5_prefill_mode = .causal_group_frontier,
        .p5_group_q = 64,
        .p5_swa_w_override = 512,
        .p5_pin_sink_blocks = 1,
        .p5_router_mode = .legacy,
        .p5_cache_policy = .causal_salience_hybrid,
        .p5_miss_policy = .demote_to_bg_summary,
        .p5_max_visited_nodes = 256,
        .p5_query_pool_len = 8,
        .p5_max_bg_nodes = 64,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_router_k_min = 16,
        .p6_causal_turn_trigger_tokens = &trig,
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.25,
        .p6_router_xlayer_alpha = 0.50,
        .p6_prefill_route_q = 16,
        .release_lower_enc_weights = true,
    };

    // 4a. g2_eval Candidate-only PASS
    {
        var v = try p4p.verifyAndLoadG2EvalSuite(allocator, io, base_g2);
        defer v.deinit();
        try testing.expect(v.lock_verified);
        try testing.expectEqualStrings(&written.canonical_sha256, &v.lock_canonical_sha256.?);
        try testing.expectEqualStrings(&role_bin_sha, &v.role_masks_bin_sha256.?);
        try testing.expectEqual(@as(usize, 1), v.eval_suite.windows.len);
    }

    // 4b. g2_eval Native-only f32 (primary) AND Native-only i8 (bound secondary control) on 16k PASS
    {
        var nat_f32 = base_g2;
        nat_f32.photon_rfrt_path = null;
        nat_f32.native_hint8_rfrt_path = nat_rfrt_path;
        nat_f32.run_id = "p6_g7_confirm:16k_nat_f32";
        var vf = try p4p.verifyAndLoadG2EvalSuite(allocator, io, nat_f32);
        defer vf.deinit();
        try testing.expect(vf.lock_verified);

        var nat_i8 = nat_f32;
        nat_i8.native_kv_precision = .i8;
        nat_i8.run_id = "p6_g7_confirm:16k_nat_i8";
        var vi = try p4p.verifyAndLoadG2EvalSuite(allocator, io, nat_i8);
        defer vi.deinit();
        try testing.expect(vi.lock_verified);

        // Wrong chunk on secondary Native i8 MUST fail closed!
        var bad_i8 = nat_i8;
        bad_i8.native_prefill_chunk = 256;
        try testing.expectError(error.NativeComparatorMismatch, p4p.verifyAndLoadG2EvalSuite(allocator, io, bad_i8));
    }

    // 4c. g2_eval Fail-closed negative checks (op drift, oracle router, protected P5 ledger, subsetting)
    {
        var bad_q = base_g2;
        bad_q.p6_prefill_route_q = 32;
        try testing.expectError(error.OperatingPointMismatch, p4p.verifyAndLoadG2EvalSuite(allocator, io, bad_q));

        var bad_oracle = base_g2;
        bad_oracle.router_mode = .candidate_exact_mass_oracle;
        try testing.expectError(error.OracleModeForbiddenInLock, p4p.verifyAndLoadG2EvalSuite(allocator, io, bad_oracle));

        var bad_ledger = base_g2;
        bad_ledger.ledger_out_path = "docs/experiments/wsp/phase5_ledger.jsonl";
        try testing.expectError(error.ProtectedHistoricalPath, p4p.verifyAndLoadG2EvalSuite(allocator, io, bad_ledger));

        var bad_sub = base_g2;
        bad_sub.eval_windows_limit = 1;
        try testing.expectError(error.ConfirmationSubsetForbidden, p4p.verifyAndLoadG2EvalSuite(allocator, io, bad_sub));
    }

    // 5. g6_recgen Lock v3 confirmation dispatch PASS + fail-closed checks
    const base_g6 = p5r.G6RecGenCliConfig{
        .hf_dir = tmp_dir,
        .manifest_path = hold_man_path,
        .suite_name = "16k",
        .partition = .confirmation,
        .promotion_lock_path = lock_path,
        .photon_rfrt_path = cand_rfrt_path,
        .ledger_out_path = ledger_path,
        .run_id = "p6_g7_confirm:g6_recgen_16k",
        .max_context_tokens = 16896,
        .recall_k = 32,
        .bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 64,
        .bg_log_w_bias = 0.0,
        .router_mode = .p6_g2b_ckv_i8,
        .router_refresh_interval = 1,
        .router_inv_temp = 1.0,
        .router_min_layer_frac = 0.5,
        .use_fused_hint8_decode = true,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_halo_blocks = 1,
        .recall_kv_cache_cap_mib = 1024,
        .seed = 42,
        .p5_prefill_mode = .causal_group_frontier,
        .p5_group_q = 64,
        .p5_swa_w = 512,
        .p5_pin_sink_blocks = 1,
        .p5_router_mode = .legacy,
        .p5_cache_policy = .causal_salience_hybrid,
        .p5_miss_policy = .demote_to_bg_summary,
        .p5_max_visits = 256,
        .p5_query_pool_len = 8,
        .p5_max_bg_nodes = 64,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_router_k_min = 16,
        .p6_causal_turn_trigger_tokens = &trig,
        .p6_router_sticky_gamma = 0.85,
        .p6_router_sticky_beta = 0.25,
        .p6_router_xlayer_alpha = 0.50,
        .p6_prefill_route_q = 16,
        .measurement_mode = "direct_monotonic",
        .build_git_sha = spec.build_git_sha,
        .build_flags = spec.build_flags,
        .binary_path = bin_path,
        .source_manifest_path = src_path,
        .release_lower_enc_weights = true,
    };
    const g6_sha = (try p5r.validateG6RunPolicy(allocator, io, base_g6, assets)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings(&written.canonical_sha256, &g6_sha);

    var bad_g6_diag = base_g6;
    bad_g6_diag.diagnose_router_isolation = true;
    try testing.expectError(error.DiagnosticModeForbiddenInConfirmation, p5r.validateG6RunPolicy(allocator, io, bad_g6_diag, assets));

    var bad_g6_xl = base_g6;
    bad_g6_xl.p6_router_xlayer_alpha = 0.25;
    try testing.expectError(error.OperatingPointMismatch, p5r.validateG6RunPolicy(allocator, io, bad_g6_xl, assets));
}
