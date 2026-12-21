const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const p7l = refract.conversion.phase7_lock;

fn makeHex(ch: u8) [64]u8 {
    return @splat(ch);
}

const TEST_ALLOC_SCOPES = [_]p7l.AllocationScopeEntryV7{
    .{
        .suite_name = "32k",
        .prompt_len = 32768,
        .cont_len = 512,
        .scored_len = 33280,
        .last_pos_consumed = 33279,
        .session_capacity = 33344,
        .rfrt_limit = 262144,
        .alloc_padding = 64,
    },
    .{
        .suite_name = "128k",
        .prompt_len = 131072,
        .cont_len = 512,
        .scored_len = 131584,
        .last_pos_consumed = 131583,
        .session_capacity = 131648,
        .rfrt_limit = 262144,
        .alloc_padding = 64,
    },
};

const TEST_REQUIRED_SUITES = [_]p7l.SuiteLockEntryV7{
    .{
        .suite_name = "32k",
        .prompt_len = 32768,
        .cont_len = 512,
        .window_count = 15,
        .group_count = 15,
        .combined_target_sha256 = makeHex('a'),
        .role_mask_sha256 = makeHex('b'),
        .claimed_scope = "confirmatory",
    },
    .{
        .suite_name = "128k",
        .prompt_len = 131072,
        .cont_len = 512,
        .window_count = 9,
        .group_count = 9,
        .combined_target_sha256 = makeHex('c'),
        .role_mask_sha256 = makeHex('d'),
        .claimed_scope = "confirmatory",
    },
};

fn makeValidLockSpec() p7l.Phase7PromotionLockSpec {
    return .{
        .operating_point_name = "OP-P7-Rec",
        .op = .{
            .ablation = "r11",
            .retention = "normalized_all_layer",
            .sdpa_opt_stage = 3,
            .bg_expand_budget = 120,
            .fast_prefill = true,
            .prefill_group_q = 256,
            .p6_prefill_route_q = 16,
            .p6_decode_router_refresh = 1,
            .cap_mib = 1024,
            .kv_prec = "compressed_kv_int8",
            .exact_k = 32,
            .shortlist = 128,
            .sub_blocks = 2,
            .pinned_sink = 1,
            .recgen_cadence = 4,
            .swa_window = 512,
            .sticky_gamma_milli = 850,
            .sticky_beta_milli = 250,
            .xlayer_alpha_milli = 500,
            .sticky_resident_only = false,
            .strict_causal_invariance = true,
        },
        .allocation_scopes = &TEST_ALLOC_SCOPES,
        .native_hybrid_exact = .{
            .arm_name = "native_hybrid_exact",
            .kv_precision = "i8",
            .recall_mode = "exact",
            .recall_top_k = 64,
            .prefill_chunk = 512,
            .batch_size = 1,
            .load_drafter = false,
            .load_mtp = false,
            .max_verify_tokens = 1,
            .no_suffix_speculation = true,
        },
        .native_vanilla = .{
            .arm_name = "native_vanilla",
            .kv_precision = "i8",
            .recall_mode = "dense_vanilla",
            .recall_top_k = 0,
            .prefill_chunk = 512,
            .batch_size = 1,
            .load_drafter = false,
            .load_mtp = false,
            .max_verify_tokens = 1,
            .no_suffix_speculation = true,
        },
        .build_git_sha = "ec07e7dc8c99a7ebb143f1101dddcc518fd6f9c3",
        .build_flags = "zig build convert -Doptimize=ReleaseFast",
        .binary_sha256 = makeHex('1'),
        .native_rfrt_sha256 = makeHex('2'),
        .candidate_rfrt_sha256 = makeHex('3'),
        .corpus_manifest_sha256 = makeHex('4'),
        .role_masks_bin_sha256 = makeHex('5'),
        .tokens_bin_sha256 = makeHex('6'),
        .required_suites = &TEST_REQUIRED_SUITES,
        .timing_repeats = 3,
        .statistical_method = .{
            .name = "cluster_bootstrap_group",
            .replicates = 10_000,
            .seed = 2026_1221_0701,
        },
        .verifier_versions = .{
            .needle_generator_version = "phase6_hard_needles_v1",
            .capability_verifier_version = "phase6_cap_verifier_v2",
            .lock_verifier_version = p7l.PHASE7_LOCK_VERIFIER_VERSION,
        },
        .stopping_rules = .{
            .max_confirmatory_runs = 1,
            .no_post_hoc_retuning = true,
            .no_subsetting_allowed = true,
            .expected_run_id = "p7_g6_confirmatory_v1",
            .expected_ledger_path = "docs/experiments/wsp/phase7_confirmatory_ledger.jsonl",
        },
    };
}

fn makeValidRuntimeCtx(spec: *const p7l.Phase7PromotionLockSpec) p7l.Phase7RuntimeContext {
    return .{
        .op = spec.op,
        .allocation_scope = spec.allocation_scopes[1],
        .active_comparator = spec.native_hybrid_exact,
        .build_git_sha = spec.build_git_sha,
        .binary_sha256 = spec.binary_sha256,
        .native_rfrt_sha256 = spec.native_rfrt_sha256,
        .candidate_rfrt_sha256 = spec.candidate_rfrt_sha256,
        .corpus_manifest_sha256 = spec.corpus_manifest_sha256,
        .role_masks_bin_sha256 = spec.role_masks_bin_sha256,
        .tokens_bin_sha256 = spec.tokens_bin_sha256,
        .suite_name = "128k",
        .window_count = 9,
        .group_count = 9,
        .combined_target_sha256 = makeHex('c'),
        .role_mask_sha256 = makeHex('d'),
        .run_id = spec.stopping_rules.expected_run_id,
    };
}

test "P7-LOCK-roundtrip-and-canonical-digest: sealed lock v1 verifies cleanly and rejects ANY digest or schema tamper" {
    const spec = makeValidLockSpec();
    const sealed = try p7l.formatSealedLockJson(testing.allocator, &spec);
    defer testing.allocator.free(sealed);

    var loaded = try p7l.verifyPhase7LockJson(testing.allocator, sealed);
    defer loaded.deinit();
    try testing.expectEqual(@as(u32, 1), loaded.schema_version);
    try testing.expectEqualStrings("OP-P7-Rec", loaded.spec.operating_point_name);
    try testing.expectEqual(@as(usize, 2), loaded.spec.required_suites.len);

    // Positive live runtime verification passes
    const valid_ctx = makeValidRuntimeCtx(&spec);
    try p7l.verifyPhase7RuntimeContext(&loaded, &valid_ctx);

    // Tamper canonical_sha256 -> CanonicalHashMismatch
    const bad_digest = try testing.allocator.dupe(u8, sealed);
    defer testing.allocator.free(bad_digest);
    const sha_pos = std.mem.indexOf(u8, bad_digest, "\"canonical_sha256\":\"").? + "\"canonical_sha256\":\"".len;
    bad_digest[sha_pos] = if (bad_digest[sha_pos] == 'a') 'b' else 'a';
    try testing.expectError(error.CanonicalHashMismatch, p7l.verifyPhase7LockJson(testing.allocator, bad_digest));

    // Tamper spec payload without updating digest -> CanonicalHashMismatch
    const bad_cap = try std.mem.replaceOwned(u8, testing.allocator, sealed, "\"cap_mib\":1024", "\"cap_mib\":2048");
    defer testing.allocator.free(bad_cap);
    try testing.expectError(error.CanonicalHashMismatch, p7l.verifyPhase7LockJson(testing.allocator, bad_cap));

    // Tamper schema name -> UnsupportedSchema
    const bad_schema = try std.mem.replaceOwned(u8, testing.allocator, sealed, "phase7_promotion_lock_v1", "phase6_promotion_lock_v3");
    defer testing.allocator.free(bad_schema);
    try testing.expectError(error.UnsupportedSchema, p7l.verifyPhase7LockJson(testing.allocator, bad_schema));

    // Protected historical output paths fail closed
    try testing.expectError(error.ProtectedHistoricalPath, p7l.validatePhase7OutputPath("docs/experiments/wsp/phase6_ledger.jsonl"));
    try testing.expectError(error.ProtectedHistoricalPath, p7l.validatePhase7OutputPath("docs/experiments/wsp/phase6_promotion_lock.json"));
}

test "P7-LOCK-negative-runtime-mutations: mutating ANY operating point, build, checkpoint, corpus, role mask, or alloc scope fails closed" {
    const spec = makeValidLockSpec();
    const sealed = try p7l.formatSealedLockJson(testing.allocator, &spec);
    defer testing.allocator.free(sealed);

    var loaded = try p7l.verifyPhase7LockJson(testing.allocator, sealed);
    defer loaded.deinit();

    const base = makeValidRuntimeCtx(&spec);

    // 1. Operating point mutations
    {
        var c = base;
        c.op.ablation = "r10";
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.retention = "hybrid";
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.cap_mib = 2048;
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.prefill_group_q = 64;
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.p6_decode_router_refresh = 2;
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.bg_expand_budget = 0;
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.sdpa_opt_stage = 0;
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.op.fast_prefill = false;
        try testing.expectError(error.OperatingPointMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }

    // 2. Build & binary identity mutations
    {
        var c = base;
        c.build_git_sha = "0000000000000000000000000000000000000000";
        try testing.expectError(error.BuildIdentityMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.binary_sha256 = makeHex('9');
        try testing.expectError(error.BuildIdentityMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }

    // 3. Checkpoint RFRT mutations
    {
        var c = base;
        c.native_rfrt_sha256 = makeHex('f');
        try testing.expectError(error.CheckpointIdentityMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.candidate_rfrt_sha256 = makeHex('e');
        try testing.expectError(error.CheckpointIdentityMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }

    // 4. Corpus manifest, tokens, & role mask mutations
    {
        var c = base;
        c.corpus_manifest_sha256 = makeHex('f');
        try testing.expectError(error.CorpusIdentityMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.tokens_bin_sha256 = makeHex('f');
        try testing.expectError(error.CorpusIdentityMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.role_masks_bin_sha256 = makeHex('f');
        try testing.expectError(error.RoleMaskMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.role_mask_sha256 = makeHex('f');
        try testing.expectError(error.RoleMaskMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }

    // 5. AllocationScope & Comparator & Suite & RunID mutations
    {
        var c = base;
        c.allocation_scope.session_capacity = 131072;
        try testing.expectError(error.AllocationScopeMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.active_comparator.load_drafter = true;
        try testing.expectError(error.ComparatorMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.suite_name = "64k";
        try testing.expectError(error.SuiteNotBoundInLock, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
    {
        var c = base;
        c.run_id = "other_run_id";
        try testing.expectError(error.RunIdMismatch, p7l.verifyPhase7RuntimeContext(&loaded, &c));
    }
}

test "P7-LOCK-ledger-replay-rolemask-and-reorder-guards: rejects duplicate job_id replay, role mask change, and reordered ledger rows" {
    const spec = makeValidLockSpec();
    const sealed = try p7l.formatSealedLockJson(testing.allocator, &spec);
    defer testing.allocator.free(sealed);

    var loaded = try p7l.verifyPhase7LockJson(testing.allocator, sealed);
    defer loaded.deinit();

    var sha0: [64]u8 = undefined;
    const row0_env = p7l.Phase7LedgerEnvelope{
        .row_index = 0,
        .prev_row_sha256 = p7l.ZERO_SHA256_HEX,
        .run_id = spec.stopping_rules.expected_run_id,
        .job_id = "job_32k_op_p7_rec",
        .gate = "G6",
        .utc = "2026-12-21T21:30:00Z",
        .arm = "OP-P7-Rec",
        .suite = "32k",
        .group_ids_sha256 = makeHex('7'),
        .role_mask_sha256 = makeHex('b'),
        .lock_sha256 = loaded.canonical_sha256,
        .platform = "Mac17,14_M5Max_128GiB",
        .m_init_bytes = 30_000_000_000,
        .m_prefill_bytes = 35_000_000_000,
        .m_post_release_bytes = 34_000_000_000,
        .m_decode_bytes = 34_000_000_000,
        .m_peak_bytes = 35_600_000_000,
        .m_final_bytes = 29_000_000_000,
        .peak_bound_kind = "os_lifetime_and_sampled",
    };
    const row0 = try p7l.formatPhase7LedgerRowJson(testing.allocator, &row0_env, &sha0);
    defer testing.allocator.free(row0);

    var sha1: [64]u8 = undefined;
    const row1_env = p7l.Phase7LedgerEnvelope{
        .row_index = 1,
        .prev_row_sha256 = sha0,
        .run_id = spec.stopping_rules.expected_run_id,
        .job_id = "job_128k_op_p7_rec",
        .gate = "G6",
        .utc = "2026-12-21T21:35:00Z",
        .arm = "OP-P7-Rec",
        .suite = "128k",
        .group_ids_sha256 = makeHex('8'),
        .role_mask_sha256 = makeHex('d'),
        .lock_sha256 = loaded.canonical_sha256,
        .platform = "Mac17,14_M5Max_128GiB",
        .m_init_bytes = 31_000_000_000,
        .m_prefill_bytes = 38_000_000_000,
        .m_post_release_bytes = 36_000_000_000,
        .m_decode_bytes = 36_000_000_000,
        .m_peak_bytes = 39_100_000_000,
        .m_final_bytes = 30_000_000_000,
        .peak_bound_kind = "os_lifetime_and_sampled",
    };
    const row1 = try p7l.formatPhase7LedgerRowJson(testing.allocator, &row1_env, &sha1);
    defer testing.allocator.free(row1);

    // 1. Valid 2-row chained ledger passes
    const valid_ledger = try std.fmt.allocPrint(testing.allocator, "{s}\n{s}\n", .{ row0, row1 });
    defer testing.allocator.free(valid_ledger);
    const verified = try p7l.verifyPhase7LedgerAgainstLock(testing.allocator, &loaded, valid_ledger);
    try testing.expectEqual(@as(usize, 2), verified.row_count);
    try testing.expectEqualStrings(&sha1, &verified.final_chain_sha256);

    // 2. Reordering ledger rows fails closed (LedgerRowOrderViolation)
    const reordered = try std.fmt.allocPrint(testing.allocator, "{s}\n{s}\n", .{ row1, row0 });
    defer testing.allocator.free(reordered);
    try testing.expectError(error.LedgerRowOrderViolation, p7l.verifyPhase7LedgerAgainstLock(testing.allocator, &loaded, reordered));

    // 3. Replaying a completed job_id (even with freshly chained row_index=2 and valid job_sha256!) fails closed (DuplicateJobReplay)
    var replay_env = row0_env;
    replay_env.row_index = 2;
    replay_env.prev_row_sha256 = sha1;
    const replay_row = try p7l.formatPhase7LedgerRowJson(testing.allocator, &replay_env, null);
    defer testing.allocator.free(replay_row);
    const with_replay = try std.fmt.allocPrint(testing.allocator, "{s}\n{s}\n{s}\n", .{ row0, row1, replay_row });
    defer testing.allocator.free(with_replay);
    try testing.expectError(error.DuplicateJobReplay, p7l.verifyPhase7LedgerAgainstLock(testing.allocator, &loaded, with_replay));

    // 4. Changing role_mask_sha256 in a ledger row (even with recomputed job_sha256!) fails closed (RoleMaskMismatch)
    var bad_rm_env = row1_env;
    bad_rm_env.role_mask_sha256 = makeHex('f');
    const bad_rm_row = try p7l.formatPhase7LedgerRowJson(testing.allocator, &bad_rm_env, null);
    defer testing.allocator.free(bad_rm_row);
    const with_bad_rm = try std.fmt.allocPrint(testing.allocator, "{s}\n{s}\n", .{ row0, bad_rm_row });
    defer testing.allocator.free(with_bad_rm);
    try testing.expectError(error.RoleMaskMismatch, p7l.verifyPhase7LedgerAgainstLock(testing.allocator, &loaded, with_bad_rm));

    // 5. Tampering peak bytes without recomputing job_sha256 fails closed (JobDigestMismatch)
    const tampered_peak = try std.mem.replaceOwned(u8, testing.allocator, valid_ledger, "39100000000", "25000000000");
    defer testing.allocator.free(tampered_peak);
    try testing.expectError(error.JobDigestMismatch, p7l.verifyPhase7LedgerAgainstLock(testing.allocator, &loaded, tampered_peak));
}
