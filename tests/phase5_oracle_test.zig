const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const generation = refract.generation;
const reference = refract.reference;
const p5 = refract.conversion.phase5_oracle;
const Phase5OracleMode = generation.session.Phase5OracleMode;

fn buildSyntheticHybridPhoton(
    allocator: std.mem.Allocator,
    seed: u64,
    swa_window: u32,
    dec0_layers: usize,
) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    // Alternating GDN (even layers) and Full-Attention (odd layers) so depth/type interaction is exercised.
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(dec0_layers, 2);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ dec0_layers, 1 },
        .local_swa_window = swa_window,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_gdn_layers = true,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .enc_gdn_mask = &.{ 0, 0 },
        .dec_gdn_mask = &.{ mask_l0, 0 },
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;

    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    }
    for (try pw.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);

    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try gw.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.25);
                    for (try gw.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

fn cpuRefCausalDensePrefixSdpa(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_pref: []const f32,
    v_pref: []const f32,
    k_all: []const f32,
    v_all: []const f32,
    q_len: usize,
    prefix_len: usize,
    chunk_size: usize,
    start_tok_pos: usize,
    start_chunk_idx: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, q_len * n_heads * head_dim);
    @memset(out, 0.0);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const group_size = n_heads / n_kv_heads;
    const kv_stride = n_kv_heads * head_dim;

    for (0..q_len) |q_idx| {
        const p = start_tok_pos + q_idx;
        const pref_chunk = if (prefix_len > 0) (p / chunk_size) - start_chunk_idx else 0;
        const total_keys = prefix_len + p + 1;
        const scores = try allocator.alloc(f64, total_keys);
        defer allocator.free(scores);

        for (0..n_heads) |h| {
            const kh = h / group_size;
            const q_base = (q_idx * n_heads + h) * head_dim;
            var max_s: f64 = -std.math.inf(f64);

            for (0..prefix_len) |r| {
                const kv_base = (pref_chunk * prefix_len + r) * kv_stride + kh * head_dim;
                var acc: f64 = 0.0;
                for (0..head_dim) |d| acc += @as(f64, q[q_base + d]) * @as(f64, k_pref[kv_base + d]);
                const s = acc * scale;
                scores[r] = s;
                if (s > max_s) max_s = s;
            }
            for (0..p + 1) |t| {
                const kv_base = t * kv_stride + kh * head_dim;
                var acc: f64 = 0.0;
                for (0..head_dim) |d| acc += @as(f64, q[q_base + d]) * @as(f64, k_all[kv_base + d]);
                const s = acc * scale;
                scores[prefix_len + t] = s;
                if (s > max_s) max_s = s;
            }

            var sum_w: f64 = 0.0;
            for (scores) |*s| {
                s.* = @exp(s.* - max_s);
                sum_w += s.*;
            }
            const inv_sum = 1.0 / sum_w;

            for (0..head_dim) |d| {
                var val: f64 = 0.0;
                for (0..prefix_len) |r| {
                    const kv_base = (pref_chunk * prefix_len + r) * kv_stride + kh * head_dim;
                    val += scores[r] * @as(f64, v_pref[kv_base + d]);
                }
                for (0..p + 1) |t| {
                    const kv_base = t * kv_stride + kh * head_dim;
                    val += scores[prefix_len + t] * @as(f64, v_all[kv_base + d]);
                }
                out[q_base + d] = @floatCast(val * inv_sum);
            }
        }
    }
    return out;
}

// ============================================================================
// CPU Deterministic Unit Tests (safe to run without GPU lock)
// ============================================================================

test "AWSP-P5-G1-ORACLE-CPU: Phase5OracleMode enum parsing, invariants, and reserved G2 modes" {
    try testing.expectEqual(Phase5OracleMode.none, Phase5OracleMode.parse("none").?);
    try testing.expectEqual(Phase5OracleMode.dd, Phase5OracleMode.parse("DD").?);
    try testing.expectEqual(Phase5OracleMode.dd, Phase5OracleMode.parse("dd").?);
    try testing.expectEqual(Phase5OracleMode.sd, Phase5OracleMode.parse("SD").?);
    try testing.expectEqual(Phase5OracleMode.ds, Phase5OracleMode.parse("DS").?);
    try testing.expectEqual(Phase5OracleMode.ss, Phase5OracleMode.parse("SS").?);
    try testing.expectEqual(Phase5OracleMode.hd, Phase5OracleMode.parse("HD").?);
    try testing.expectEqual(Phase5OracleMode.hs, Phase5OracleMode.parse("HS").?);
    try testing.expect(Phase5OracleMode.parse("invalid") == null);

    try testing.expect(!Phase5OracleMode.none.isDiagnosticOracle());
    try testing.expect(Phase5OracleMode.dd.usesDenseExactPrefill() and Phase5OracleMode.dd.usesDenseExactDecode());
    try testing.expect(Phase5OracleMode.sd.usesSwaOnlyPrefill() and Phase5OracleMode.sd.usesDenseExactDecode());
    try testing.expect(Phase5OracleMode.ds.usesDenseExactPrefill() and Phase5OracleMode.ds.usesSparseHierDecode());
    try testing.expect(Phase5OracleMode.ss.usesSwaOnlyPrefill() and Phase5OracleMode.ss.usesSparseHierDecode());
    try testing.expect(Phase5OracleMode.hd.isReservedG2() and Phase5OracleMode.hs.isReservedG2());
    try testing.expect(!Phase5OracleMode.dd.isReservedG2());

    // Compile-time type check of all GPU test bodies without executing on Metal GPU.
    _ = &gpuTestTiledDenseSdpaParity;
    _ = &gpuTestDdBatchedVsQ1Parity;
    _ = &gpuTestFactorialWiringAndStateFidelity;
}

test "AWSP-P5-G1-ORACLE-CPU: exact additive log-scale NLL decomposition identity and bootstrap CIs" {
    const allocator = testing.allocator;
    const n_native = [_]f64{ 1.820, 2.150, 1.440, 2.310, 1.970, 1.650 };
    const n_dd = [_]f64{ 1.895, 2.210, 1.490, 2.385, 2.020, 1.710 };
    const n_sd = [_]f64{ 2.010, 2.380, 1.560, 2.520, 2.140, 1.805 };
    const n_ds = [_]f64{ 1.925, 2.245, 1.515, 2.415, 2.045, 1.735 };
    const n_ss = [_]f64{ 2.070, 2.455, 1.605, 2.610, 2.195, 1.860 };
    const targets = [_]usize{ 256, 512, 128, 256, 384, 256 };
    const tgt_hash: [64]u8 = @splat('a');

    const d = try p5.computeFactorialNllDecomposition(
        allocator,
        &n_native,
        &n_dd,
        &n_sd,
        &n_ds,
        &n_ss,
        &targets,
        tgt_hash,
        2000,
        2026_1216,
    );

    try testing.expect(d.has_native);
    try testing.expectEqual(@as(usize, 6), d.n_windows);
    try testing.expectEqual(@as(usize, 1792), d.total_targets);

    // Exact additive identity: n_SS - n_native == d_arch + d_prefill + d_dec + d_int
    try testing.expect(d.identity_residual_mean < 1e-12);
    try testing.expect(d.identity_residual_pooled < 1e-12);
    try testing.expect(d.max_window_identity_residual < 1e-12);

    const sum_mean = d.delta_architecture.mean_nats + d.delta_prefill.mean_nats + d.delta_dec.mean_nats + d.delta_int.mean_nats;
    try testing.expectApproxEqAbs(d.mean_nll_ss - d.mean_nll_native, sum_mean, 1e-12);

    const sum_pooled = d.delta_architecture.pooled_nats + d.delta_prefill.pooled_nats + d.delta_dec.pooled_nats + d.delta_int.pooled_nats;
    try testing.expectApproxEqAbs(d.pooled_nll_ss - d.pooled_nll_native, sum_pooled, 1e-12);

    // Verify exact relative PPL formula 100 * (exp(d) - 1) and CI monotonicity
    try testing.expectApproxEqAbs(100.0 * (@exp(d.delta_prefill.mean_nats) - 1.0), d.delta_prefill.rel_ppl_pct, 1e-12);
    try testing.expect(d.delta_prefill.ci_lo_nats <= d.delta_prefill.ci_hi_nats);
    try testing.expect(d.delta_prefill.ci_lo_rel_ppl_pct <= d.delta_prefill.ci_hi_rel_ppl_pct);
    try testing.expect(d.delta_int.mean_nats > 0.0); // positive interaction constructed above

    // Without native reference: d_arch == 0, n_SS - n_DD == d_prefill + d_dec + d_int
    const d_nonat = try p5.computeFactorialNllDecomposition(
        allocator,
        null,
        &n_dd,
        &n_sd,
        &n_ds,
        &n_ss,
        &targets,
        tgt_hash,
        500,
        2026_1216,
    );
    try testing.expect(!d_nonat.has_native);
    try testing.expectApproxEqAbs(0.0, d_nonat.delta_architecture.mean_nats, 1e-12);
    try testing.expect(d_nonat.identity_residual_mean < 1e-12);

    // Fail-closed on mismatched window counts
    try testing.expectError(
        error.WindowCountMismatch,
        p5.computeFactorialNllDecomposition(allocator, &n_native, &n_dd, n_sd[0..4], &n_ds, &n_ss, &targets, tgt_hash, 100, 1),
    );
}

test "AWSP-P5-G1-ORACLE-CPU: state fidelity metrics, Qwen3.8 GDN gates, KL, and CountSketch validation" {
    const allocator = testing.allocator;

    // 1. Scale drift with identical direction: cosine == 1.0, yet rel_l2 == 0.5 and norm_ratio == 1.5!
    const a = [_]f32{ 1.0, -2.0, 3.0, -4.0 };
    const b = [_]f32{ 1.5, -3.0, 4.5, -6.0 };
    const mf = try p5.computeTensorFidelity(&a, &b);
    try testing.expectApproxEqAbs(1.0, mf.cosine, 1e-9);
    try testing.expectApproxEqAbs(0.5, mf.rel_l2, 1e-6);
    try testing.expectApproxEqAbs(1.5, mf.norm_ratio, 1e-6);
    try testing.expectApproxEqAbs(2.0, mf.max_abs_err, 1e-6);
    try testing.expect(!mf.has_non_finite);

    // 2. Per-head breakdown catches single corrupted head
    const h_ref = [_]f32{ 1.0, 2.0, 3.0, 4.0, 1.0, 1.0 };
    const h_cand = [_]f32{ 1.0, 2.0, 3.0, 4.0, -1.0, -1.0 }; // head 2 inverted!
    const ph = try p5.computePerHeadFidelityContiguous(&h_ref, &h_cand, 3, 2);
    try testing.expectEqual(@as(usize, 2), ph.worst_head_idx);
    try testing.expectApproxEqAbs(-1.0, ph.min_cosine, 1e-6);
    try testing.expectApproxEqAbs(2.0, ph.max_rel_l2, 1e-6);

    // 3. Exact Qwen3.8 GDN gate equations: beta = sigmoid(b), g = -exp(a_log)*softplus(a + dt_bias), decay = exp(g)
    const a_log = [_]f32{ 0.0, @as(f32, @floatCast(@log(2.0))) };
    const dt_bias = [_]f32{ 0.0, 0.5 };
    const a_ref = [_]f32{ 0.0, -0.5 };
    const b_ref = [_]f32{ 0.0, 2.0 };
    const z_ref = [_]f32{ 1.0, -1.0, 0.5, 2.0 };
    const gates_id = try p5.computeQwen38GdnGateComparison(allocator, &a_log, &dt_bias, &a_ref, &b_ref, &z_ref, &a_ref, &b_ref, &z_ref);
    try testing.expectApproxEqAbs(0.0, gates_id.beta.rel_l2, 1e-12);
    try testing.expectApproxEqAbs(0.0, gates_id.decay.rel_l2, 1e-12);
    // Head 0: a+dt_bias=0 => softplus(0)=ln(2), exp(a_log)=1 => g=-ln(2) => decay=0.5;
    // Head 1: a+dt_bias=0 => softplus(0)=ln(2), exp(a_log)=2 => g=-2*ln(2) => decay=0.25 => mean_decay = 0.375!
    try testing.expectApproxEqAbs(0.375, gates_id.mean_decay_ref, 1e-5);
    const exp_mean_beta = 0.5 * (0.5 + 1.0 / (1.0 + @exp(-2.0)));
    try testing.expectApproxEqAbs(exp_mean_beta, gates_id.mean_beta_ref, 1e-5);

    // 4. Exact Logit KL D_KL(p || q)
    const lg_p = [_]f32{ 2.0, 0.0, -1.0, 1.0 };
    const lg_q = [_]f32{ 1.0, 0.5, -0.5, 0.8 };
    const lfid_zero = try p5.computeLogitFidelity(&lg_p, &lg_p, 0);
    try testing.expectApproxEqAbs(0.0, lfid_zero.kl_ref_to_cand, 1e-12);
    try testing.expect(lfid_zero.argmax_match);
    const lfid_diff = try p5.computeLogitFidelity(&lg_p, &lg_q, 0);
    try testing.expect(lfid_diff.kl_ref_to_cand > 0.01);
    try testing.expect(lfid_diff.nll_delta > 0.0); // target 0 has higher logit in p than q

    // 5. CountSketch validation against exact computation on small fixture (linearity + norm/rel_l2 preservation)
    var rng = reference.DeterministicRng.init(42);
    const dim: usize = 2048;
    const x = try allocator.alloc(f32, dim);
    defer allocator.free(x);
    const y = try allocator.alloc(f32, dim);
    defer allocator.free(y);
    const diff = try allocator.alloc(f32, dim);
    defer allocator.free(diff);
    for (0..dim) |i| {
        x[i] = rng.nextNormal(1.0);
        y[i] = x[i] + rng.nextNormal(0.25);
        diff[i] = x[i] - y[i];
    }
    const exact = try p5.computeTensorFidelity(x, y);

    // Linearity check: sketch(x - y) == sketch(x) - sketch(y)
    const sx0 = try p5.computeDeterministicCountSketch(allocator, x, 512, 999);
    defer allocator.free(sx0);
    const sy0 = try p5.computeDeterministicCountSketch(allocator, y, 512, 999);
    defer allocator.free(sy0);
    const sd0 = try p5.computeDeterministicCountSketch(allocator, diff, 512, 999);
    defer allocator.free(sd0);
    for (0..512) |i| {
        try testing.expectApproxEqAbs(sd0[i], sx0[i] - sy0[i], 1e-4);
    }

    // Average unbiased estimator over 8 deterministic seeds -> matches exact rel_l2 & cosine within 5%!
    var est_rel_l2_sum: f64 = 0.0;
    var est_cos_sum: f64 = 0.0;
    const n_trials: usize = 8;
    for (0..n_trials) |t| {
        const sx = try p5.computeDeterministicCountSketch(allocator, x, 1024, 1000 + t);
        defer allocator.free(sx);
        const sy = try p5.computeDeterministicCountSketch(allocator, y, 1024, 1000 + t);
        defer allocator.free(sy);
        const sf = try p5.computeTensorFidelity(sx, sy);
        est_rel_l2_sum += sf.rel_l2;
        est_cos_sum += sf.cosine;
    }
    const est_rel_l2 = est_rel_l2_sum / @as(f64, @floatFromInt(n_trials));
    const est_cos = est_cos_sum / @as(f64, @floatFromInt(n_trials));
    try testing.expect(@abs(est_rel_l2 - exact.rel_l2) / exact.rel_l2 < 0.05);
    try testing.expect(@abs(est_cos - exact.cosine) < 0.02);

    // 6. Probe positions include log-spaced, tile edges, first target, and decode horizons
    const pos_list = try p5.buildDefaultProbePositions(allocator, 4096, 512, 128);
    defer allocator.free(pos_list);
    var saw_tile_edge = false;
    var saw_first_target = false;
    var saw_h64 = false;
    var saw_h512 = false;
    for (pos_list, 0..) |pp, idx| {
        if (idx > 0) try testing.expect(pos_list[idx - 1].seq_len <= pp.seq_len);
        if (pp.kind == .prompt_tile_edge and pp.seq_len == 2048) saw_tile_edge = true;
        if (pp.kind == .first_target and pp.seq_len == 4096) saw_first_target = true;
        if (pp.kind == .decode_horizon and pp.decode_horizon == 64) saw_h64 = true;
        if (pp.kind == .decode_horizon and pp.decode_horizon == 512) saw_h512 = true;
    }
    try testing.expect(saw_tile_edge and saw_first_target and saw_h64 and saw_h512);
}

// ============================================================================
// Metal GPU Deterministic Verification Tests (require GPU lock when run)
// ============================================================================

fn gpuTestTiledDenseSdpaParity() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const Case = struct {
        total_len: usize,
        start_tok_pos: usize,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    };
    const cases = [_]Case{
        // Case 1: Small head_dim, full single-tile prefill
        .{ .total_len = 64, .start_tok_pos = 0, .q_len = 64, .prefix_len = 2, .chunk_size = 4, .n_heads = 4, .n_kv_heads = 2, .head_dim = 32 },
        // Case 2: Qwen3.8 head_dim=256, non-multiple-of-8/16 q_len, second tile (start_tok_pos > 0)!
        .{ .total_len = 137, .start_tok_pos = 64, .q_len = 73, .prefix_len = 2, .chunk_size = 4, .n_heads = 6, .n_kv_heads = 2, .head_dim = 256 },
        // Case 3: prefix_len == 0 edge case
        .{ .total_len = 45, .start_tok_pos = 0, .q_len = 45, .prefix_len = 0, .chunk_size = 4, .n_heads = 4, .n_kv_heads = 4, .head_dim = 64 },
    };

    for (cases, 0..) |c, ci| {
        var rng = reference.DeterministicRng.init(7777 + ci * 101);
        const start_chunk_idx = c.start_tok_pos / c.chunk_size;
        const end_chunk_idx = (c.start_tok_pos + c.q_len - 1) / c.chunk_size;
        const num_chunks = end_chunk_idx - start_chunk_idx + 1;
        const pref_rows = @max(num_chunks * c.prefix_len, 1);

        const q_host = try allocator.alloc(f32, c.q_len * c.n_heads * c.head_dim);
        defer allocator.free(q_host);
        const kp_host = try allocator.alloc(f32, pref_rows * c.n_kv_heads * c.head_dim);
        defer allocator.free(kp_host);
        const vp_host = try allocator.alloc(f32, pref_rows * c.n_kv_heads * c.head_dim);
        defer allocator.free(vp_host);
        const ka_host = try allocator.alloc(f32, c.total_len * c.n_kv_heads * c.head_dim);
        defer allocator.free(ka_host);
        const va_host = try allocator.alloc(f32, c.total_len * c.n_kv_heads * c.head_dim);
        defer allocator.free(va_host);

        for (q_host) |*v| v.* = rng.nextNormal(0.6);
        for (kp_host) |*v| v.* = rng.nextNormal(0.6);
        for (vp_host) |*v| v.* = rng.nextNormal(0.6);
        for (ka_host) |*v| v.* = rng.nextNormal(0.6);
        for (va_host) |*v| v.* = rng.nextNormal(0.6);

        const ref_out = try cpuRefCausalDensePrefixSdpa(
            allocator,
            q_host,
            kp_host,
            vp_host,
            ka_host,
            va_host,
            c.q_len,
            c.prefix_len,
            c.chunk_size,
            c.start_tok_pos,
            start_chunk_idx,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
        );
        defer allocator.free(ref_out);

        var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
        defer q_buf.deinit();
        var kp_buf = try device.allocShared(kp_host.len * @sizeOf(f32));
        defer kp_buf.deinit();
        var vp_buf = try device.allocShared(vp_host.len * @sizeOf(f32));
        defer vp_buf.deinit();
        var ka_buf = try device.allocShared(ka_host.len * @sizeOf(f32));
        defer ka_buf.deinit();
        var va_buf = try device.allocShared(va_host.len * @sizeOf(f32));
        defer va_buf.deinit();
        var out_buf = try device.allocShared(ref_out.len * @sizeOf(f32));
        defer out_buf.deinit();

        try q_buf.writeSlice(f32, q_host);
        try kp_buf.writeSlice(f32, kp_host);
        try vp_buf.writeSlice(f32, vp_host);
        try ka_buf.writeSlice(f32, ka_host);
        try va_buf.writeSlice(f32, va_host);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try kernels.encodeCausalSdpaDensePrefixTiled(
                &enc,
                metal.photon_kernels.BufferSlice.whole(&q_buf),
                metal.photon_kernels.BufferSlice.whole(&kp_buf),
                metal.photon_kernels.BufferSlice.whole(&vp_buf),
                metal.photon_kernels.BufferSlice.whole(&ka_buf),
                metal.photon_kernels.BufferSlice.whole(&va_buf),
                metal.photon_kernels.BufferSlice.whole(&out_buf),
                c.q_len,
                c.prefix_len,
                c.chunk_size,
                c.start_tok_pos,
                start_chunk_idx,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "p5_dense_sdpa_parity");
        }

        const got_out = try allocator.alloc(f32, ref_out.len);
        defer allocator.free(got_out);
        try out_buf.readSlice(f32, got_out);

        const fid = try p5.computeTensorFidelity(ref_out, got_out);
        try testing.expect(!fid.has_non_finite);
        try testing.expect(fid.max_abs_err < 1e-5);
        try testing.expect(fid.rel_l2 < 1e-5);

        // Strict causal prefix invariance: corrupt future tokens strictly > p_cut and verify rows <= q_cut are BIT-IDENTICAL!
        const q_cut = c.q_len / 2;
        const p_cut = c.start_tok_pos + q_cut;
        const kv_stride = c.n_kv_heads * c.head_dim;
        for (p_cut + 1..c.total_len) |t| {
            for (0..kv_stride) |j| {
                ka_host[t * kv_stride + j] = 1000.0;
                va_host[t * kv_stride + j] = -1000.0;
            }
        }
        try ka_buf.writeSlice(f32, ka_host);
        try va_buf.writeSlice(f32, va_host);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try kernels.encodeCausalSdpaDensePrefixTiled(
                &enc,
                metal.photon_kernels.BufferSlice.whole(&q_buf),
                metal.photon_kernels.BufferSlice.whole(&kp_buf),
                metal.photon_kernels.BufferSlice.whole(&vp_buf),
                metal.photon_kernels.BufferSlice.whole(&ka_buf),
                metal.photon_kernels.BufferSlice.whole(&va_buf),
                metal.photon_kernels.BufferSlice.whole(&out_buf),
                c.q_len,
                c.prefix_len,
                c.chunk_size,
                c.start_tok_pos,
                start_chunk_idx,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "p5_dense_sdpa_prefix_inv");
        }

        const got_perturbed = try allocator.alloc(f32, ref_out.len);
        defer allocator.free(got_perturbed);
        try out_buf.readSlice(f32, got_perturbed);

        const prefix_elems = (q_cut + 1) * c.n_heads * c.head_dim;
        for (0..prefix_elems) |idx| {
            try testing.expectEqual(got_out[idx], got_perturbed[idx]);
        }
    }
}

test "AWSP-P5-G1-ORACLE-GPU: tiled causal dense SDPA parity vs CPU reference and strict prefix invariance" {
    try gpuTestTiledDenseSdpaParity();
}

fn gpuTestDdBatchedVsQ1Parity() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhoton(allocator, 2026_1216, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    // Prompt length 64 > SWA window 16 so dense attention strictly differs from SWA!
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 17 + 5) % 64);

    // 1. Batched DD prefill (`hier_gen` + `.dd`)
    var sess_batched = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 128,
        .sampling = .{ .mode = .greedy },
        .one_softmax_bg_mode = .hier_adaptive, // verify DD strictly suppresses summary nodes!
        .sparse_router_mode = .mean_key_q,
        .phase5_oracle_mode = .dd,
    });
    defer sess_batched.deinit();
    try sess_batched.prefill(&prompt);

    // Zero duplicate summary nodes in DD
    try testing.expectEqual(@as(u64, 0), sess_batched.gpu_stats.one_softmax_bg_dispatches);
    try testing.expectEqual(@as(u64, 0), sess_batched.gpu_stats.one_softmax_bg_chunks_attended);

    // 2. Per-row token-by-token (`Q=1`) dense PHOTON forward (`hier_gen` + `.dd`)
    var sess_q1 = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 128,
        .sampling = .{ .mode = .greedy },
        .one_softmax_bg_mode = .none,
        .sparse_router_mode = .mean_key_q,
        .phase5_oracle_mode = .dd,
    });
    defer sess_q1.deinit();
    try sess_q1.prefill(prompt[0..1]);
    for (prompt[1..]) |tok| {
        _ = try sess_q1.stepForcedToken(tok);
    }

    try testing.expectEqual(@as(u64, 0), sess_q1.gpu_stats.one_softmax_bg_dispatches);

    // Compare final logits
    const lg_b = try sess_batched.nextLogits();
    const lg_q = try sess_q1.nextLogits();
    const lg_fid = try p5.computeLogitFidelity(lg_q, lg_b, prompt[63]);
    try testing.expect(!lg_fid.logits.has_non_finite);
    try testing.expect(lg_fid.logits.max_abs_err < 2e-4);
    try testing.expect(lg_fid.logits.rel_l2 < 2e-4);
    try testing.expect(lg_fid.kl_ref_to_cand < 1e-8);
    try testing.expect(lg_fid.argmax_match);

    // Compare GDN state (S_t + conv_state) and Full-Attn retained K/V across ALL 4 layers!
    for (0..4) |li| {
        const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
        if (is_gdn) {
            var st_b = try sess_batched.readSwaGdnLayerState(allocator, li);
            defer st_b.deinit();
            var st_q = try sess_q1.readSwaGdnLayerState(allocator, li);
            defer st_q.deinit();
            const conv_f = try p5.computeTensorFidelity(st_q.conv_state, st_b.conv_state);
            const ssm_f = try p5.computeTensorFidelity(st_q.ssm_state, st_b.ssm_state);
            try testing.expect(conv_f.max_abs_err < 2e-4);
            try testing.expect(ssm_f.max_abs_err < 2e-4);
            try testing.expect(ssm_f.rel_l2 < 2e-4);
        } else {
            var kv_b = try sess_batched.readOracleExactKvLayer(allocator, li, 0, prompt.len);
            defer kv_b.deinit();
            var kv_q = try sess_q1.readOracleExactKvLayer(allocator, li, 0, prompt.len);
            defer kv_q.deinit();
            const kf = try p5.computeTensorFidelity(kv_q.k, kv_b.k);
            const vf = try p5.computeTensorFidelity(kv_q.v, kv_b.v);
            try testing.expect(kf.max_abs_err < 2e-4);
            try testing.expect(vf.max_abs_err < 2e-4);
            try testing.expect(kf.rel_l2 < 2e-4);
            try testing.expect(vf.rel_l2 < 2e-4);
        }
    }
}

test "AWSP-P5-G1-ORACLE-GPU: DD batched dense prefill parity vs Q=1 token-by-token dense PHOTON forward" {
    try gpuTestDdBatchedVsQ1Parity();
}

fn gpuTestFactorialWiringAndStateFidelity() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhoton(allocator, 2026_9999, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    // 1. Reserved G2 variants (HD / HS) MUST fail closed with UnsupportedMode (never silent fallback!)
    try testing.expectError(
        error.UnsupportedMode,
        metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 128,
            .phase5_oracle_mode = .hd,
        }),
    );
    try testing.expectError(
        error.UnsupportedMode,
        metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 128,
            .phase5_oracle_mode = .hs,
        }),
    );
    // DS / SS with diagnostic exact_kv_oracle recall repr MUST fail closed!
    try testing.expectError(
        error.InvalidSessionConfig,
        metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 128,
            .recall_repr_mode = .dense_exact_kv_oracle,
            .phase5_oracle_mode = .ds,
        }),
    );

    // 2. Verify SD Stage-1 cutoff matches Phase IV Mode E (`recall_repr_mode = .dense_exact_kv_oracle`, `mode = .hier_gen` so prefillCore runs directly)
    var win0: [96]u32 = undefined;
    var win1: [96]u32 = undefined;
    for (0..96) |i| {
        win0[i] = @intCast((i * 13 + 7) % 64);
        win1[i] = @intCast((i * 29 + 3) % 64);
    }

    var sess_sd = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 128,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .mean_key_q,
        .phase5_oracle_mode = .sd,
    });
    defer sess_sd.deinit();
    try sess_sd.prefill(win0[0..64]);

    var sess_mode_e = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 128,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .dense_exact_kv_oracle,
        .one_softmax_bg_mode = .none,
        .phase5_oracle_mode = .none,
    });
    defer sess_mode_e.deinit();
    try sess_mode_e.prefill(win0[0..64]);

    const lg_sd = try sess_sd.nextLogits();
    const lg_me = try sess_mode_e.nextLogits();
    const sd_vs_e = try p5.computeTensorFidelity(lg_me, lg_sd);
    try testing.expect(sd_vs_e.max_abs_err < 1e-6);

    // 3. Full 2x2 factorial cell evaluation under BOTH RecGen and HierGen
    const windows = [_][]const u32{ &win0, &win1 };
    const oracle_cfg = p5.Phase5OracleConfig{
        .max_context_tokens = 128,
        .recall_k = 2,
        .bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 4,
        .router_mode = .mean_key_q,
        .router_refresh_interval = 16,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .use_fused_hint8_decode = false,
        .bootstrap_resamples = 200,
    };

    for ([_]generation.GenerationMode{ .rec_gen, .hier_gen }) |gm| {
        var r_dd = try p5.evalOracleCell(allocator, &device, &kernels, &gpu_w, &windows, 64, 24, gm, .dd, oracle_cfg);
        defer r_dd.deinit();
        var r_sd = try p5.evalOracleCell(allocator, &device, &kernels, &gpu_w, &windows, 64, 24, gm, .sd, oracle_cfg);
        defer r_sd.deinit();
        var r_ds = try p5.evalOracleCell(allocator, &device, &kernels, &gpu_w, &windows, 64, 24, gm, .ds, oracle_cfg);
        defer r_ds.deinit();
        var r_ss = try p5.evalOracleCell(allocator, &device, &kernels, &gpu_w, &windows, 64, 24, gm, .ss, oracle_cfg);
        defer r_ss.deinit();

        // Identical target hashes across all 4 cells
        try testing.expectEqualSlices(u8, &r_dd.target_hash, &r_sd.target_hash);
        try testing.expectEqualSlices(u8, &r_dd.target_hash, &r_ds.target_hash);
        try testing.expectEqualSlices(u8, &r_dd.target_hash, &r_ss.target_hash);

        // Zero lower-encoder decode dispatches in RecGen!
        if (gm == .rec_gen) {
            try testing.expectEqual(@as(u64, 0), r_dd.lower_enc_decode_dispatches);
            try testing.expectEqual(@as(u64, 0), r_sd.lower_enc_decode_dispatches);
            try testing.expectEqual(@as(u64, 0), r_ds.lower_enc_decode_dispatches);
            try testing.expectEqual(@as(u64, 0), r_ss.lower_enc_decode_dispatches);
        }

        // DD and SD strictly NEVER attend to coarse summary nodes; DS and SS DO!
        try testing.expectEqual(@as(u64, 0), r_dd.one_softmax_bg_dispatches);
        try testing.expectEqual(@as(u64, 0), r_sd.one_softmax_bg_dispatches);
        try testing.expect(r_ds.one_softmax_bg_dispatches > 0);
        try testing.expect(r_ss.one_softmax_bg_dispatches > 0);

        // Exact additive decomposition identity holds to < 1e-12
        const decomp = try p5.computeFactorialNllDecomposition(
            allocator,
            null,
            r_dd.per_window_nll,
            r_sd.per_window_nll,
            r_ds.per_window_nll,
            r_ss.per_window_nll,
            r_dd.per_window_targets,
            r_dd.target_hash,
            200,
            2026_1216,
        );
        try testing.expect(decomp.identity_residual_mean < 1e-12);
        try testing.expect(decomp.identity_residual_pooled < 1e-12);
        try testing.expect(decomp.max_window_identity_residual < 1e-12);
        // Because T_p=64 > W=16, dense prefill strictly differs from SWA prefill!
        try testing.expect(@abs(decomp.delta_prefill.mean_nats) > 1e-6);
    }

    // 4. End-to-end §3.3 State Fidelity Sweep (DD vs SD) across prompt positions and decode horizon
    const layer_ids = try p5.selectDefaultProbeLayers(allocator, &pw.config);
    defer allocator.free(layer_ids);
    try testing.expectEqual(@as(usize, 4), layer_ids.len);

    const sweep = try p5.runStateFidelitySweep(
        allocator,
        &device,
        &kernels,
        &gpu_w,
        &win0,
        64,
        24,
        .rec_gen,
        .dd,
        .sd,
        layer_ids,
        oracle_cfg,
    );
    defer {
        for (sweep.reports) |*r| r.deinit();
        allocator.free(sweep.reports);
    }
    try testing.expect(sweep.reports.len >= 3);

    // At seq_len == 16 (<= W == 16): SWA covers ALL tokens 0..15, so DD == SD (zero drift!)
    // At seq_len == 64 (> W == 16): DD != SD (measurable non-zero state + logit drift!)
    var saw_zero_before_w = false;
    var saw_drift_after_w = false;
    for (sweep.reports) |*rep| {
        try testing.expect(!rep.logits.logits.has_non_finite);
        try testing.expect(rep.gdn_layers.len == 2);
        try testing.expect(rep.full_attn_layers.len == 2);
        try testing.expect(rep.hierarchy_levels.len == 2);
        if (rep.pos.seq_len <= 16) {
            try testing.expect(rep.max_state_rel_l2 < 1e-5);
            try testing.expect(rep.logits.kl_ref_to_cand < 1e-8);
            saw_zero_before_w = true;
        }
        if (rep.pos.seq_len == 64) {
            try testing.expect(rep.max_state_rel_l2 > 1e-4);
            try testing.expect(rep.logits.kl_ref_to_cand > 1e-6);
            saw_drift_after_w = true;
        }
    }
    try testing.expect(saw_zero_before_w and saw_drift_after_w);
    try testing.expect(sweep.summary.first_drift_seq_len != null);
    try testing.expect(sweep.summary.first_drift_seq_len.? > 16);
}

test "AWSP-P5-G1-ORACLE-GPU: 2x2 factorial wiring, SD cutoff, G2 rejection, RecGen zero lower-enc, and state fidelity sweep" {
    try gpuTestFactorialWiringAndStateFidelity();
}
