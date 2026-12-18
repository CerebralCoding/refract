const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const metal = refract.metal;
const generation = refract.generation;
const p6_stats = refract.conversion.phase6_stats;
const p6_oracle = refract.conversion.phase6_oracle;

const PhotonConfig = photon.PhotonConfig;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;

fn fillTensorDeterministic(rng: std.Random, t: *core.HostTensor, scale: f32) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    for (slice) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn fillTensorConst(t: *core.HostTensor, val: f32) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    @memset(slice, val);
}

/// Builds a Qwen3.8-geometry-faithful synthetic heterogeneous `PhotonWeights` fixture:
/// `L=2, C=[4,4] (B=16), R=[2,2]`, 3:1 GDN:Full (`[GDN, GDN, GDN, Full]`),
/// 6:1 GQA (`H_q=6, H_kv=1`), `head_dim=16`, `partial_rotary_factor=0.25` (`rotary_dim=4`),
/// `has_qk_norm=true`, `has_attn_output_gate=true`.
fn buildQwen38SyntheticG1Fixture(
    allocator: std.mem.Allocator,
    seed: u64,
    swa_window: u32,
) !photon.PhotonWeights {
    const mask4 = PhotonConfig.periodicGdnMask(4, 4);
    const cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 12,
        .d_model = 48,
        .d_ff = 96,
        .n_heads = 6,
        .n_kv_heads = 1,
        .head_dim = 16,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ 4, 1 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = swa_window,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.25,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ 0, 0 },
        .dec_gdn_mask = &.{ mask4, 0 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
    });

    var w = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const ws: f32 = 0.14;

    fillTensorDeterministic(rng, &w.enc_embed, 0.25);
    fillTensorDeterministic(rng, &w.dec_embed, 0.25);
    fillTensorDeterministic(rng, &w.lm_head, ws);
    if (w.start_latent) |*sl| fillTensorDeterministic(rng, sl, 0.20);
    fillTensorDeterministic(rng, &w.indexer_w_q, ws);
    fillTensorDeterministic(rng, &w.indexer_w_k, ws);
    fillTensorConst(&w.indexer_w_head, 0.5);

    for (w.levels) |*lvl| {
        switch (lvl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                fillTensorConst(&cw.norm_weight, 1.0);
                fillTensorDeterministic(rng, &cw.proj_weight, ws);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.02);
            },
            .pos_linear => |*cw| {
                fillTensorDeterministic(rng, &cw.pos_emb, 0.1);
                fillTensorDeterministic(rng, &cw.proj_weight, ws);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.02);
            },
            .linear => |*cw| {
                fillTensorDeterministic(rng, &cw.proj_weight, ws);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.02);
            },
        }
        fillTensorDeterministic(rng, &lvl.converter.weight, ws);
        fillTensorDeterministic(rng, &lvl.converter.bias, 0.02);

        const stacks = [_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder };
        for (stacks) |st| {
            fillTensorConst(&st.final_norm, 1.0);
            for (st.layers) |*layer| {
                fillTensorConst(&layer.attn_norm, 1.0);
                fillTensorConst(&layer.ffn_norm, 1.0);
                fillTensorDeterministic(rng, &layer.w_gate, ws);
                fillTensorDeterministic(rng, &layer.w_up, ws);
                fillTensorDeterministic(rng, &layer.w_down, ws);
                if (layer.layer_kind == .linear_attention) {
                    const gdn = &layer.gdn.?;
                    fillTensorDeterministic(rng, &gdn.in_proj_qkv, ws);
                    fillTensorDeterministic(rng, &gdn.in_proj_z, ws);
                    fillTensorDeterministic(rng, &gdn.in_proj_b, ws);
                    fillTensorDeterministic(rng, &gdn.in_proj_a, ws);
                    fillTensorDeterministic(rng, &gdn.conv1d_weight, 0.2);
                    fillTensorDeterministic(rng, &gdn.a_log, 0.25);
                    fillTensorDeterministic(rng, &gdn.dt_bias, 0.15);
                    fillTensorConst(&gdn.norm_weight, 1.0);
                    fillTensorDeterministic(rng, &gdn.out_proj, ws);
                } else {
                    fillTensorDeterministic(rng, &layer.w_q, ws);
                    fillTensorDeterministic(rng, &layer.w_k, ws);
                    fillTensorDeterministic(rng, &layer.w_v, ws);
                    fillTensorDeterministic(rng, &layer.w_o, ws);
                    if (layer.q_bias) |*t| fillTensorDeterministic(rng, t, 0.02);
                    if (layer.k_bias) |*t| fillTensorDeterministic(rng, t, 0.02);
                    if (layer.v_bias) |*t| fillTensorDeterministic(rng, t, 0.02);
                    if (layer.q_norm) |*t| fillTensorConst(t, 1.0);
                    if (layer.k_norm) |*t| fillTensorConst(t, 1.0);
                }
            }
        }
    }
    return w;
}

// ============================================================================
// 1. P6-STATS Unit Tests (CPU, Deterministic, Exact Analytic Checks)
// ============================================================================

test "P6-STATS: exact cluster bootstrap enumeration matches Monte Carlo and rejects G > 5" {
    const allocator = testing.allocator;

    const groups = [_]p6_stats.WeightedGroupSample{
        .{ .delta_sum = 10.0, .weight = 100.0 }, // 0.10
        .{ .delta_sum = 30.0, .weight = 100.0 }, // 0.30
        .{ .delta_sum = 50.0, .weight = 100.0 }, // 0.50
        .{ .delta_sum = 90.0, .weight = 100.0 }, // 0.90
    };
    const exact = try p6_stats.exactEnumerateClusterBootstrap(allocator, &groups);
    // G = 4 => 4^4 = 256 exact equal-weight bootstrap resamples.
    try testing.expectEqual(@as(usize, 4), exact.n_groups);
    try testing.expectEqual(@as(usize, 256), exact.total_resamples);
    // For equal weights, E[X_bar*] == (0.1 + 0.3 + 0.5 + 0.9) / 4 = 0.45 exactly!
    try testing.expectApproxEqAbs(@as(f64, 0.45), exact.exact_mean, 1e-12);
    // Exact variance of sample mean of 4 i.i.d. draws from {0.1, 0.3, 0.5, 0.9}:
    // Var(X) = ((0.1-0.45)^2 + (0.3-0.45)^2 + (0.5-0.45)^2 + (0.9-0.45)^2) / 4 = 0.0875
    // Var(X_bar*) = 0.0875 / 4 = 0.021875 => std = sqrt(0.021875)
    try testing.expectApproxEqAbs(@as(f64, 0.021875), exact.exact_variance, 1e-12);
    try testing.expectApproxEqAbs(@sqrt(@as(f64, 0.021875)), exact.exact_std, 1e-12);
    try testing.expect(exact.q025 < exact.exact_mean and exact.exact_mean < exact.q975);
    try testing.expect(exact.q025 >= 0.10 and exact.q975 <= 0.90);

    // Cross-check against Monte Carlo `evaluatePairedNll` on the same 4 single-window groups.
    const obs = [_]p6_stats.PairedWindowObservation{
        .{ .window_id = "w0", .group_id = "g0", .domain = .fineweb_edu, .target_tokens = 100, .candidate_nll = 2.10, .native_nll = 2.00 },
        .{ .window_id = "w1", .group_id = "g1", .domain = .fineweb_edu, .target_tokens = 100, .candidate_nll = 2.30, .native_nll = 2.00 },
        .{ .window_id = "w2", .group_id = "g2", .domain = .fineweb_edu, .target_tokens = 100, .candidate_nll = 2.50, .native_nll = 2.00 },
        .{ .window_id = "w3", .group_id = "g3", .domain = .fineweb_edu, .target_tokens = 100, .candidate_nll = 2.90, .native_nll = 2.00 },
    };
    const rep = try p6_stats.evaluatePairedNll(allocator, &obs, .{ .replicates = 10_000, .seed = 0x6001 });
    try testing.expectApproxEqAbs(exact.exact_mean, rep.micro.d_bar_nats, 1e-12);
    try testing.expectApproxEqAbs(exact.q025, rep.micro.ci95_lo_nats, 0.04);
    try testing.expectApproxEqAbs(exact.q975, rep.micro.ci95_hi_nats, 0.04);

    // G = 6 (> MAX_EXACT_ENUMERATION_GROUPS = 5) must fail closed.
    const six_groups = [_]p6_stats.WeightedGroupSample{
        .{ .delta_sum = 1.0, .weight = 10.0 },
        .{ .delta_sum = 2.0, .weight = 10.0 },
        .{ .delta_sum = 3.0, .weight = 10.0 },
        .{ .delta_sum = 4.0, .weight = 10.0 },
        .{ .delta_sum = 5.0, .weight = 10.0 },
        .{ .delta_sum = 6.0, .weight = 10.0 },
    };
    try testing.expectError(error.EnumerationTooLarge, p6_stats.exactEnumerateClusterBootstrap(allocator, &six_groups));
}

test "P6-STATS: Clopper-Pearson, exact McNemar, and Newcombe Method 10 boundary accuracy" {
    // 0/60 exact Clopper-Pearson 95% CI: [0, 1 - 0.025^(1/60)]
    const cp_zero = try p6_stats.clopperPearson95Ci(0, 60);
    const expected_hi_0_60 = 1.0 - std.math.pow(f64, 0.025, 1.0 / 60.0);
    try testing.expectEqual(@as(f64, 0.0), cp_zero.ci_lo);
    try testing.expectApproxEqAbs(expected_hi_0_60, cp_zero.ci_hi, 1e-12);

    // 60/60 exact Clopper-Pearson 95% CI: [0.025^(1/60), 1]
    const cp_full = try p6_stats.clopperPearson95Ci(60, 60);
    const expected_lo_60_60 = std.math.pow(f64, 0.025, 1.0 / 60.0);
    try testing.expectApproxEqAbs(expected_lo_60_60, cp_full.ci_lo, 1e-12);
    try testing.expectEqual(@as(f64, 1.0), cp_full.ci_hi);

    // 50/100 symmetric exact Clopper-Pearson 95% CI (~[0.39832, 0.60168])
    const cp_mid = try p6_stats.clopperPearson95Ci(50, 100);
    try testing.expectApproxEqAbs(@as(f64, 0.3983211), cp_mid.ci_lo, 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 0.6016789), cp_mid.ci_hi, 1e-5);
    try testing.expectApproxEqAbs(1.0, cp_mid.ci_lo + cp_mid.ci_hi, 1e-10);

    // Exact McNemar at 0/0 discordant -> p = 1.0
    const mc_tie = p6_stats.exactMcNemarTest(0, 0);
    try testing.expectEqual(@as(f64, 1.0), mc_tie.p_value_two_sided);
    try testing.expectEqual(@as(f64, 1.0), mc_tie.p_value_native_better);

    // Exact McNemar at b=1 (cand_only), c=15 (native_only):
    // n = 16, P(Bin(16, 0.5) >= 15) = (1 + 16) / 2^16 = 17 / 65536; two-sided = 34 / 65536
    const mc_skew = p6_stats.exactMcNemarTest(1, 15);
    try testing.expectApproxEqAbs(@as(f64, 17.0 / 65536.0), mc_skew.p_value_native_better, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 34.0 / 65536.0), mc_skew.p_value_two_sided, 1e-12);

    // Newcombe Method 10 at 0/0 discordant (a=60, b=0, c=0, d=0):
    // must NOT collapse to degenerate [0, 0]!
    const nw_all_pass = try p6_stats.newcombePairedDiff95Ci(60, 0, 0, 0);
    try testing.expectApproxEqAbs(@as(f64, 0.0), nw_all_pass.diff_pp, 1e-12);
    try testing.expect(nw_all_pass.ci95_lo_pp < 0.0 and nw_all_pass.ci95_hi_pp > 0.0);

    // Newcombe Method 10 on skewed discordant pair (a=40, b=0, c=10, d=10 => diff_pp = -1000/60)
    const nw_skew = try p6_stats.newcombePairedDiff95Ci(40, 0, 10, 10);
    try testing.expectApproxEqAbs(@as(f64, -1000.0 / 60.0), nw_skew.diff_pp, 1e-12);
    try testing.expect(nw_skew.ci95_lo_pp < nw_skew.diff_pp and nw_skew.diff_pp < nw_skew.ci95_hi_pp);
    try testing.expect(nw_skew.ci95_hi_pp < 0.0);
}

test "P6-STATS: fail-closed validation for negative NLL, invalid quantiles, underpowered gates, and UMA watermarks" {
    const allocator = testing.allocator;

    // Negative NLL rejected in paired NLL evaluation and G1 decomposition
    const neg_obs = [_]p6_stats.PairedWindowObservation{
        .{ .window_id = "w0", .group_id = "g0", .domain = .code, .target_tokens = 64, .candidate_nll = -0.01, .native_nll = 1.5 },
    };
    try testing.expectError(error.NegativeNll, p6_stats.evaluatePairedNll(allocator, &neg_obs, .{}));
    try testing.expectError(
        error.NegativeNll,
        p6_oracle.G1DecompositionReport.compute(1.0, -0.1, 1.1, 1.1, 1.2, 1.3, 1.35),
    );

    // Invalid quantiles rejected (never silently clamped!)
    const sorted = [_]f64{ 1.0, 2.0, 3.0 };
    try testing.expectError(error.InvalidQuantile, p6_stats.quantileSorted(&sorted, -0.001));
    try testing.expectError(error.InvalidQuantile, p6_stats.quantileSorted(&sorted, 1.001));
    try testing.expectError(error.InvalidQuantile, p6_stats.quantileSorted(&sorted, std.math.nan(f64)));

    // Additive identity check passes at <= 1e-12 and fails closed above 1e-12
    const ok_res = try p6_stats.verifyAdditiveDecompositionIdentity(
        0.5,
        &.{ 0.1, 0.2, 0.15, 0.05 },
        p6_stats.ADDITIVE_IDENTITY_TOL,
    );
    try testing.expect(ok_res <= p6_stats.ADDITIVE_IDENTITY_TOL);
    try testing.expectError(
        error.AdditiveIdentityViolation,
        p6_stats.verifyAdditiveDecompositionIdentity(0.5, &.{ 0.1, 0.2, 0.15 }, p6_stats.ADDITIVE_IDENTITY_TOL),
    );

    // Intersection-union gate fails closed on underpowered confirmation by default
    const comps = [_]p6_stats.GateComponent{
        .{
            .name = "16k_nll",
            .kind = .nll_non_inferiority,
            .passed = true,
            .observed_value = 0.005,
            .threshold_value = p6_stats.NON_INFERIORITY_5PCT_NATS,
            .ci_bound = 0.01,
            .underpowered = true,
        },
    };
    const gate_strict = try p6_stats.evaluateIntersectionUnionGate(&comps, .{});
    try testing.expect(!gate_strict.overall_passed);
    try testing.expectEqual(@as(usize, 1), gate_strict.underpowered_required_count);

    const gate_dev = try p6_stats.evaluateIntersectionUnionGate(&comps, .{ .fail_on_underpowered = false });
    try testing.expect(gate_dev.overall_passed);
    try testing.expectEqual(@as(usize, 1), gate_dev.underpowered_required_count);

    // UMA memory summary check rejects non-monotonic peak and non-zero unclassified bytes
    const valid_uma = p6_stats.UmaMemorySummaryCheck{
        .os_peak_bytes = 2000,
        .os_prefill_bytes = 1800,
        .os_steady_bytes = 1500,
        .os_final_bytes = 1200,
        .metal_driver_peak_bytes = 1400,
        .metal_driver_steady_bytes = 1200,
        .metal_driver_final_bytes = 1000,
        .metal_tracked_peak_bytes = 1350,
        .unclassified_gpu_allocated_bytes = 0,
        .unclassified_gpu_logical_bytes = 0,
    };
    try valid_uma.validate();

    var bad_peak = valid_uma;
    bad_peak.os_peak_bytes = 1100;
    try testing.expectError(error.NonMonotonicMemoryWatermark, bad_peak.validate());

    var bad_unclass = valid_uma;
    bad_unclass.unclassified_gpu_allocated_bytes = 4096;
    try testing.expectError(error.UnclassifiedTrackedBytes, bad_unclass.validate());
}

// ============================================================================
// 2. P6-G1 Pure CPU Partition, Equal-K Replacement, and Lock-Mode Tests
// ============================================================================

test "P6-G1: causal partition coverage invariants and FP64 mass sum <= 1e-12 (prefill & mid-block decode)" {
    const allocator = testing.allocator;

    // Case A: Mid-block decode (`t = 70`, `W = 32`, `B = 16`):
    // `elig_blocks = eligibleRecallBlockCount(70/16 = 4, 16, 32) = (64 - 32)/16 = 2`
    // `H_t = [0, 32)`, `G_t = [32, 38)` (6 tokens), `L_t = [38, 70]` (33 tokens) -> 32 + 6 + 33 = 71 == t + 1!
    const part_dec = try p6_oracle.CausalPartition.fromSpec(.{
        .step_pos = 70,
        .is_prefill = false,
        .is_dense = false,
        .swa_window = 32,
        .block_size = 16,
        .prefix_len = 2,
        .hist_boundary = 32,
        .elig_blocks = 2,
    });
    try testing.expectEqual(@as(usize, 32), part_dec.histTokenCount());
    try testing.expectEqual(@as(usize, 6), part_dec.gapTokenCount());
    try testing.expectEqual(@as(usize, 33), part_dec.localTokenCount());
    try testing.expectEqual(@as(usize, 71), part_dec.totalTokenKeys());

    // Case B: Prefill causal_group_frontier (`t = 79`, `h = 32`, `elig_blocks = 2`, `G_t` empty):
    const part_pref = try p6_oracle.CausalPartition.fromSpec(.{
        .step_pos = 79,
        .is_prefill = true,
        .is_dense = false,
        .swa_window = 32,
        .block_size = 16,
        .prefix_len = 2,
        .hist_boundary = 32,
        .elig_blocks = 2,
    });
    try testing.expectEqual(@as(usize, 32), part_pref.histTokenCount());
    try testing.expectEqual(@as(usize, 0), part_pref.gapTokenCount());
    try testing.expectEqual(@as(usize, 48), part_pref.localTokenCount());

    // Fail-closed invalid partition specs
    try testing.expectError(error.InvalidBlockSize, p6_oracle.CausalPartition.fromSpec(.{
        .step_pos = 70,
        .is_prefill = false,
        .is_dense = false,
        .swa_window = 32,
        .block_size = 0,
        .prefix_len = 2,
        .hist_boundary = 0,
        .elig_blocks = 0,
    }));
    try testing.expectError(error.InvalidPartition, p6_oracle.CausalPartition.fromSpec(.{
        .step_pos = 70,
        .is_prefill = false,
        .is_dense = false,
        .swa_window = 32,
        .block_size = 16,
        .prefix_len = 2,
        .hist_boundary = 48,
        .elig_blocks = 3, // 48 > local_start (38)!
    }));

    // Run FP64 exact attention analysis on synthetic 6:1 GQA tensors at `part_dec`
    const n_heads: usize = 6;
    const n_kv_heads: usize = 1;
    const head_dim: usize = 16;
    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;

    var prng = std.Random.DefaultPrng.init(0x6100_ABCD);
    const rng = prng.random();
    const q = try allocator.alloc(f32, q_dim);
    defer allocator.free(q);
    const k_pref = try allocator.alloc(f32, part_dec.prefix_len * kv_dim);
    defer allocator.free(k_pref);
    const v_pref = try allocator.alloc(f32, part_dec.prefix_len * kv_dim);
    defer allocator.free(v_pref);
    const k_tok = try allocator.alloc(f32, part_dec.totalTokenKeys() * kv_dim);
    defer allocator.free(k_tok);
    const v_tok = try allocator.alloc(f32, part_dec.totalTokenKeys() * kv_dim);
    defer allocator.free(v_tok);

    for (q) |*x| x.* = (rng.float(f32) * 2.0 - 1.0);
    for (k_pref) |*x| x.* = (rng.float(f32) * 2.0 - 1.0);
    for (v_pref) |*x| x.* = (rng.float(f32) * 2.0 - 1.0);
    for (k_tok) |*x| x.* = (rng.float(f32) * 2.0 - 1.0);
    for (v_tok) |*x| x.* = (rng.float(f32) * 2.0 - 1.0);

    var an = try p6_oracle.analyzeLayerExactAttentionF64(
        allocator,
        3,
        0,
        part_dec,
        n_heads,
        n_kv_heads,
        head_dim,
        q,
        k_pref,
        v_pref,
        k_tok,
        v_tok,
        null,
        &.{0},
        &.{1},
        1,
    );
    defer an.deinit();

    try testing.expect(an.max_head_full_partition_err <= p6_oracle.MASS_PARTITION_TOL);
    try testing.expect(an.max_head_cond_partition_err <= p6_oracle.MASS_PARTITION_TOL);
    try testing.expect(an.mass_ceiling.partition_sum_residual <= p6_oracle.MASS_PARTITION_TOL);
    try testing.expect(an.mass_ceiling.cond_hist_sum_residual <= p6_oracle.MASS_PARTITION_TOL);
    try testing.expect(an.gap_mass > 0.0);
    try testing.expect(an.mass_ceiling.realized_mass_cond <= an.mass_ceiling.mass_at_k_cond + 1e-12);
    try testing.expect(an.mass_ceiling.recall_mass_ratio >= 0.0 and an.mass_ceiling.recall_mass_ratio <= 1.0 + 1e-12);
    try testing.expectEqual(@as(usize, 1), an.required_diagnostics.len);
    try testing.expect(an.required_diagnostics[0].is_eligible);
    try testing.expect(!an.required_diagnostics[0].selected_by_router);
}

test "P6-G1: equal-K required-block replacement deduplication, tie-breaking, budget_infeasible, and fail-closed eligibility" {
    // Base selection (K = 4, pin_sink_blocks = 1 -> block 0 pinned): [0, 2, 5, 7]
    // Scores: b0=10.0, b1=1.0, b2=2.0, b3=1.0, b4=1.0, b5=2.0, b6=1.0, b7=3.0 (tie between b2=2.0 and b5=2.0!)
    // Required blocks R_i = [0, 4, 4] (duplicate 4 AND overlap with pinned sink 0!)
    // Deterministic replacement MUST:
    // - Not double-count 0 or 4 (`required_unique_count = 2`, `constrained_union_count = 2 <= K = 4`)
    // - Evict strictly lowest-ranked non-required non-pinned block; tie between b2 (2.0) and b5 (2.0)
    //   MUST evict larger blk_id `b5`!
    // - Keep exact K = 4 blocks sorted ascending: [0, 2, 4, 7]
    const base_sel = [_]u32{ 0, 2, 5, 7 };
    const scores = [_]f32{ 10.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 3.0 };
    const req_dup = [_]u32{ 0, 4, 4 };
    var out_sel: [8]u32 = @splat(0);

    const res = try p6_oracle.applyRequiredBlockReplaceIntervention(
        &base_sel,
        &scores,
        scores.len,
        4,
        1,
        &req_dup,
        true,
        &out_sel,
    );
    try testing.expectEqual(@as(usize, 4), res.selected_count);
    try testing.expectEqual(@as(usize, 2), res.unique_required_count);
    try testing.expectEqual(@as(usize, 2), res.unique_constraint_count);
    try testing.expectEqual(@as(usize, 1), res.injected_count);
    try testing.expectEqual(@as(usize, 1), res.already_selected_count);
    try testing.expect(!res.budget_infeasible);
    try testing.expectEqualSlices(u32, &.{ 0, 2, 4, 7 }, out_sel[0..res.selected_count]);

    // Budget infeasible: `|unique(R_i ∪ pinned)| = |{0, 1, 3, 6}| = 4 > K = 3`
    // Must flag `budget_infeasible = true` and NEVER exceed K = 3!
    const req_over = [_]u32{ 1, 3, 6 };
    const res_over = try p6_oracle.applyRequiredBlockReplaceIntervention(
        &.{ 0, 2, 5 },
        &scores,
        scores.len,
        3,
        1,
        &req_over,
        true,
        &out_sel,
    );
    try testing.expect(res_over.budget_infeasible);
    try testing.expectEqual(@as(usize, 3), res_over.selected_count);
    try testing.expectEqual(@as(usize, 4), res_over.unique_constraint_count);

    // Fail-closed ineligible required block (`blk = 8 >= elig_blocks = 8`) when strict = true
    try testing.expectError(
        error.RequiredBlockNotEligible,
        p6_oracle.applyRequiredBlockReplaceIntervention(
            &base_sel,
            &scores,
            scores.len,
            4,
            1,
            &.{ 4, 8 },
            true,
            &out_sel,
        ),
    );
}

test "P6-G1: live OracleAuditState fail-closed enforcement in locked mode" {
    const clean = generation.SessionConfig{
        .mode = .rec_gen,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_oracle_mode = .none,
        .phase6_oracle_intervention = .none,
        .capture_exact_kv_diagnostic = false,
    };
    try p6_oracle.enforceLockedModeFromConfig(&clean, false, false);

    // Every single diagnostic/oracle hook MUST independently fail closed!
    try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&clean, true, false));
    try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&clean, false, true));

    {
        var c = clean;
        c.phase5_oracle_mode = .dd;
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    for ([_]p6_oracle.Phase6OracleIntervention{
        .required_block_replace,
        .exact_mass_shared_lag0,
        .exact_mass_perlayer_lag0,
    }) |iv| {
        var c = clean;
        c.phase6_oracle_intervention = iv;
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    for ([_]generation.SparseRouterMode{
        .needle_oracle,
        .candidate_exact_mass_oracle,
        .fixed_trace,
        .random_eligible,
    }) |rm| {
        var c = clean;
        c.sparse_router_mode = rm;
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    for ([_]generation.RecallRepresentationMode{
        .exact_kv_oracle,
        .dense_exact_kv_oracle,
    }) |rep| {
        var c = clean;
        c.recall_repr_mode = rep;
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    {
        var c = clean;
        c.oracle_target_blocks = &.{1};
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    {
        var c = clean;
        c.oracle_required_blocks = &.{1};
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    {
        var c = clean;
        c.fixed_recall_blocks = &.{1};
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    {
        const trace_step: []const u32 = &.{0};
        const trace: []const []const u32 = &.{trace_step};
        var c = clean;
        c.fixed_step_trace = trace;
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }
    {
        var c = clean;
        c.capture_exact_kv_diagnostic = true;
        try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromConfig(&c, false, false));
    }

    // Historical ledger/manifest protection
    try p6_oracle.validatePhase6LedgerPath(p6_oracle.DEFAULT_PHASE6_LEDGER_PATH);
    try testing.expectError(error.ProtectedHistoricalArtifact, p6_oracle.validatePhase6LedgerPath("docs/experiments/wsp/phase5_ledger.jsonl"));
    try testing.expectError(error.ProtectedHistoricalArtifact, p6_oracle.validatePhase6LedgerPath("docs/experiments/wsp/phase5_promotion_lock.json"));
    try testing.expectError(error.ProtectedHistoricalArtifact, p6_oracle.validatePhase6LedgerPath("docs/experiments/wsp/phase6_control_manifest.json"));
}

// ============================================================================
// 3. P6-G1 Metal GPU-vs-CPU FP64 Exact SDPA Parity & Factorial Smoke Tests
// ============================================================================

test "P6-G1-sdpa-parity: GPU pre-gate attn_ctx matches CPU FP64 exact attention < 1e-4 rel L2 (Qwen3.8 GQA/QK-norm/gate/partial-RoPE)" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const swa_window: u32 = 32;
    var cpu_weights = try buildQwen38SyntheticG1Fixture(allocator, 0x61A0_2026, swa_window);
    defer cpu_weights.deinit();
    var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
    defer gpu_weights.deinit();

    // Prompt length = 80 (`5 * B`), so prefill final token is `step_pos = 79` (`elig_blocks > 0`),
    // followed by 5 decode steps landing on `step_pos = 84` (`84 % 16 == 4`, mid-block `G_t` of 4 tokens!).
    const prompt_len: usize = 80;
    const decode_steps: usize = 5;
    var tokens: [prompt_len + decode_steps]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % 64);

    const dd_cfg = try (p6_oracle.G1CellConfig{
        .cell = .dd,
        .max_context_tokens = 128,
        .swa_window = swa_window,
        .sparse_recall_k = 2,
        .frontier_group_q = 32,
        .capture_exact_kv = true,
    }).buildSessionConfig();

    var sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, dd_cfg);
    defer sess.deinit();

    // Live session audit must detect dense oracle mode and reject lock mode.
    try testing.expect(sess.oracleAuditState().hasAnyDiagnosticOrOracle());
    try testing.expectError(error.OracleModeForbiddenInLock, p6_oracle.enforceLockedModeFromSession(&sess));

    var probe = try p6_oracle.MetalG1StepProbe.initAllFullAttnLayers(&device, &gpu_weights.config);
    defer probe.deinit();
    sess.attachG1StepProbe(&probe);

    // 1. Prefill final token (`step_pos = 79`)
    try sess.prefill(tokens[0..prompt_len]);
    try testing.expect(probe.has_capture);
    try testing.expect(probe.captured_is_prefill);
    try testing.expect(probe.captured_is_dense);
    try testing.expectEqual(@as(usize, prompt_len - 1), probe.captured_step_pos);

    {
        var pref_an = try p6_oracle.analyzeCapturedStepExactF64(allocator, &sess, &probe, &.{0}, 2);
        defer pref_an.deinit();
        try testing.expectEqual(@as(usize, 1), pref_an.layers.len); // dec0 has 1 full-attn layer at idx 3
        try testing.expectEqual(@as(usize, 3), pref_an.layers[0].layer_idx);
        try testing.expect(pref_an.max_partition_err <= p6_oracle.MASS_PARTITION_TOL);
        try testing.expect(pref_an.max_output_rel_l2_err < 1e-4);
        try testing.expect(pref_an.min_output_cosine > 0.999999);
    }

    // 2. Decode steps landing on mid-block `step_pos = 84` (`G_t = [48, 52)` -> 4 tokens!)
    for (0..decode_steps) |s| {
        _ = try sess.stepForcedToken(tokens[prompt_len + s]);
    }
    try testing.expect(probe.has_capture);
    try testing.expect(!probe.captured_is_prefill);
    try testing.expect(probe.captured_is_dense);
    try testing.expectEqual(@as(usize, prompt_len + decode_steps - 1), probe.captured_step_pos);

    {
        var dec_an = try p6_oracle.analyzeCapturedStepExactF64(allocator, &sess, &probe, &.{1}, 2);
        defer dec_an.deinit();
        try testing.expectEqual(@as(usize, 4), dec_an.partition.gapTokenCount());
        try testing.expect(dec_an.max_partition_err <= p6_oracle.MASS_PARTITION_TOL);
        try testing.expect(dec_an.max_output_rel_l2_err < 1e-4);
        try testing.expect(dec_an.min_output_cosine > 0.999999);
    }
}

test "P6-G1-factorial-smoke: end-to-end closed-loop and open-loop G1 cells plus additive decomposition" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const swa_window: u32 = 32;
    var cpu_weights = try buildQwen38SyntheticG1Fixture(allocator, 0x61B0_2026, swa_window);
    defer cpu_weights.deinit();
    var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
    defer gpu_weights.deinit();

    const prompt_len: usize = 96; // 6 blocks (elig_blocks = (96-32)/16 = 4)
    const decode_steps: usize = 4;
    var win0: [prompt_len + decode_steps]u32 = undefined;
    for (&win0, 0..) |*t, i| t.* = @intCast((i * 13 + 3) % 64);
    const windows = [_][]const u32{&win0};

    // Base helper config
    const base = p6_oracle.G1CellConfig{
        .cell = .dd,
        .max_context_tokens = 128,
        .swa_window = swa_window,
        .sparse_recall_k = 2,
        .frontier_group_q = 32,
        .pin_sink_blocks = 1,
        .bg_adaptive_top_m = 4,
        .cache_cap_mib = 1,
    };

    // 1. Closed-loop core cells: DD, FD, BD, FM (recording trace), FO (lag1, shared lag0, perlayer lag0), FF, F0, Frand, FC_closed
    var res_dd = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, base, &windows, prompt_len, decode_steps, true, null, null);
    defer res_dd.deinit();

    var cfg_fd = base;
    cfg_fd.cell = .fd;
    var res_fd = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fd, &windows, prompt_len, decode_steps, false, null, null);
    defer res_fd.deinit();

    var cfg_bd = base;
    cfg_bd.cell = .bd;
    var res_bd = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_bd, &windows, prompt_len, decode_steps, false, null, null);
    defer res_bd.deinit();

    var cfg_fm = base;
    cfg_fm.cell = .fm;
    var fm_traces: [1]p6_oracle.RecordedBlockTrace = undefined;
    var res_fm = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fm, &windows, prompt_len, decode_steps, true, null, &fm_traces);
    defer res_fm.deinit();
    defer fm_traces[0].deinit();
    try testing.expectEqual(decode_steps, fm_traces[0].steps.len);

    var cfg_fo1 = base;
    cfg_fo1.cell = .fo_shared_lag1;
    var res_fo1 = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fo1, &windows, prompt_len, decode_steps, false, null, null);
    defer res_fo1.deinit();

    var cfg_fo0 = base;
    cfg_fo0.cell = .fo_shared_lag0;
    var res_fo0 = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fo0, &windows, prompt_len, decode_steps, false, null, null);
    defer res_fo0.deinit();

    var cfg_fopl = base;
    cfg_fopl.cell = .fo_perlayer_lag0;
    var res_fopl = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fopl, &windows, prompt_len, decode_steps, true, null, null);
    defer res_fopl.deinit();

    var cfg_ff = base;
    cfg_ff.cell = .ff;
    cfg_ff.required_blocks = &.{1};
    var res_ff = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_ff, &windows, prompt_len, decode_steps, false, null, null);
    defer res_ff.deinit();
    try testing.expect(!res_ff.windows[0].last_intervention.budget_infeasible);
    try testing.expectEqual(@as(usize, 1), res_ff.windows[0].last_intervention.unique_required_count);

    var cfg_f0 = base;
    cfg_f0.cell = .f0;
    var res_f0 = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_f0, &windows, prompt_len, decode_steps, false, null, null);
    defer res_f0.deinit();

    var cfg_frand = base;
    cfg_frand.cell = .f_rand;
    var res_frand = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_frand, &windows, prompt_len, decode_steps, false, null, null);
    defer res_frand.deinit();

    var cfg_fc_closed = base;
    cfg_fc_closed.cell = .fc_closed_loop;
    var res_fc_closed = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fc_closed, &windows, prompt_len, decode_steps, false, null, null);
    defer res_fc_closed.deinit();

    // 2. Open-loop matched-trace replay cells: FI_exact, FI_int8_allhit, FC_open_loop, FBG_none, FBG_hier_adaptive
    var cfg_fi_ex = base;
    cfg_fi_ex.cell = .fi_exact;
    var res_fi_ex = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fi_ex, &windows, prompt_len, decode_steps, false, &fm_traces, null);
    defer res_fi_ex.deinit();
    try testing.expectEqual(p6_oracle.G1TrajectoryMode.open_loop_trace_replay, res_fi_ex.trajectory_mode);

    var cfg_fi_i8 = base;
    cfg_fi_i8.cell = .fi_int8_allhit;
    var res_fi_i8 = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fi_i8, &windows, prompt_len, decode_steps, false, &fm_traces, null);
    defer res_fi_i8.deinit();

    var cfg_fc_open = base;
    cfg_fc_open.cell = .fc_open_loop;
    var res_fc_open = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fc_open, &windows, prompt_len, decode_steps, false, &fm_traces, null);
    defer res_fc_open.deinit();

    var cfg_fbg_none = base;
    cfg_fbg_none.cell = .fbg_none;
    var res_fbg_none = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fbg_none, &windows, prompt_len, decode_steps, false, &fm_traces, null);
    defer res_fbg_none.deinit();

    var cfg_fbg_hier = base;
    cfg_fbg_hier.cell = .fbg_hier_adaptive;
    var res_fbg_hier = try p6_oracle.evalG1CellOnWindows(allocator, &device, &kernels, null, &gpu_weights, cfg_fbg_hier, &windows, prompt_len, decode_steps, false, &fm_traces, null);
    defer res_fbg_hier.deinit();

    // All cells produce finite non-negative NLLs
    const all_nlls = [_]f64{
        res_dd.pooled_nll,
        res_fd.pooled_nll,
        res_bd.pooled_nll,
        res_fm.pooled_nll,
        res_fo1.pooled_nll,
        res_fo0.pooled_nll,
        res_fopl.pooled_nll,
        res_ff.pooled_nll,
        res_f0.pooled_nll,
        res_frand.pooled_nll,
        res_fc_closed.pooled_nll,
        res_fi_ex.pooled_nll,
        res_fi_i8.pooled_nll,
        res_fc_open.pooled_nll,
        res_fbg_none.pooled_nll,
        res_fbg_hier.pooled_nll,
    };
    for (all_nlls) |v| {
        try testing.expect(std.math.isFinite(v) and v >= 0.0);
    }

    // 3. Exact additive decomposition verified to <= 1e-12
    var decomp = try p6_oracle.G1DecompositionReport.compute(
        res_dd.pooled_nll, // synthetic reference stand-in for Native
        res_dd.pooled_nll,
        res_fd.pooled_nll,
        res_bd.pooled_nll,
        res_fopl.pooled_nll,
        res_fm.pooled_nll,
        res_fc_closed.pooled_nll,
    );
    try decomp.attachOpenLoopDeltas(
        res_fi_ex.pooled_nll,
        res_fi_i8.pooled_nll,
        res_fc_open.pooled_nll,
        res_fbg_none.pooled_nll,
        res_fbg_hier.pooled_nll,
    );
    try testing.expect(decomp.closed_identity_residual <= p6_oracle.ADDITIVE_IDENTITY_TOL);
    try testing.expect(decomp.has_open_loop_repr);
    try testing.expect(decomp.has_open_loop_cache);
    try testing.expect(decomp.has_open_loop_bg);

    // 4. Ledger JSON record includes live audit state and trajectory_mode
    const line = try p6_oracle.formatG1CellLedgerJson(
        allocator,
        "smoke_g1",
        prompt_len,
        &res_fopl,
        res_fopl.windows[0].audit_state,
    );
    defer allocator.free(line);
    try testing.expect(std.mem.indexOf(u8, line, "\"cell\":\"FO_perlayer_lag0\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"trajectory_mode\":\"closed_loop_trajectory\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"has_diagnostic_or_oracle\":true") != null);
}
