const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const model = refract.model;
const qwen38 = refract.qwen38;
const generation = refract.generation;
const reference = refract.reference;
const conversion = refract.conversion;
const gdn_lift = conversion.gdn_lift;
const hier_attn = conversion.hier_attn;
const awsp = conversion.analytical_wsp;

fn copySlice(dst: *core.HostTensor, src: []const f32) !void {
    const d = try dst.asSliceMut(f32);
    try testing.expectEqual(src.len, d.len);
    @memcpy(d, src);
}

fn buildIdentityPhotonFromQwen38(
    allocator: std.mem.Allocator,
    qw: *const qwen38.Qwen38HostWeights,
) !photon.PhotonWeights {
    const qcfg = &qw.config;
    const n_layers = qcfg.num_hidden_layers;
    var gdn_mask: u64 = 0;
    for (0..n_layers) |li| {
        if (qcfg.layer_types[li] == .linear_attention) {
            gdn_mask |= (@as(u64, 1) << @intCast(li));
        }
    }

    // [1, 1] lossless identity hierarchy: d_0_enc = d_model, full_dec1 holds ALL layers 0..N-1 in exact order!
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 1, 1 }, &.{ 1, 1 }, .{
        .vocab_size = qcfg.vocab_size,
        .d_0_enc = qcfg.hidden_size,
        .d_model = qcfg.hidden_size,
        .d_ff = qcfg.intermediate_size,
        .n_heads = qcfg.num_attention_heads,
        .n_kv_heads = qcfg.num_key_value_heads,
        .head_dim = qcfg.head_dim,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ n_layers, 1 },
        .rope_theta = qcfg.rope_theta,
        .norm_eps = qcfg.rms_norm_eps,
        .level1_chunker_type = .concat,
        .chunker_type = .linear,
        .local_swa_window = 256,
        .sparse_recall_top_k = 1,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
        .has_qk_norm = true,
        .has_attn_output_gate = qcfg.attn_output_gate,
        .partial_rotary_factor = qcfg.partial_rotary_factor,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ gdn_mask & 1, gdn_mask & 1 },
        .dec_gdn_mask = &.{ gdn_mask, gdn_mask & 1 },
        .linear_num_key_heads = qcfg.linear_num_key_heads,
        .linear_num_value_heads = qcfg.linear_num_value_heads,
        .linear_key_head_dim = qcfg.linear_key_head_dim,
        .linear_value_head_dim = qcfg.linear_value_head_dim,
        .linear_conv_kernel_dim = qcfg.linear_conv_kernel_dim,
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;

    try copySlice(&pw.enc_embed, qw.embed_tokens);
    try copySlice(&pw.dec_embed, qw.embed_tokens);
    try copySlice(&pw.lm_head, qw.lmHeadWeights());
    try copySlice(&pw.levels[0].decoder.final_norm, qw.final_norm);

    // Copy identity norms into aux stacks
    @memset(try pw.levels[0].encoder.final_norm.asSliceMut(f32), 1.0);
    @memset(try pw.levels[1].encoder.final_norm.asSliceMut(f32), 1.0);
    @memset(try pw.levels[1].decoder.final_norm.asSliceMut(f32), 1.0);

    // Copy every native layer 0..N-1 in exact original order into `dec[0]`!
    for (0..n_layers) |li| {
        const dst_l = &pw.levels[0].decoder.layers[li];
        switch (qw.layers[li]) {
            .linear_attention => |*src| {
                const dg = &dst_l.gdn.?;
                try copySlice(&dst_l.attn_norm, src.input_layernorm);
                try copySlice(&dg.in_proj_qkv, src.in_proj_qkv);
                try copySlice(&dg.in_proj_z, src.in_proj_z);
                try copySlice(&dg.in_proj_b, src.in_proj_b);
                try copySlice(&dg.in_proj_a, src.in_proj_a);
                try copySlice(&dg.conv1d_weight, src.conv1d);
                try copySlice(&dg.a_log, src.a_log);
                try copySlice(&dg.dt_bias, src.dt_bias);
                try copySlice(&dg.norm_weight, src.norm_weight);
                try copySlice(&dg.out_proj, src.out_proj);
                try copySlice(&dst_l.ffn_norm, src.post_attention_layernorm);
                try copySlice(&dst_l.w_gate, src.mlp_gate);
                try copySlice(&dst_l.w_up, src.mlp_up);
                try copySlice(&dst_l.w_down, src.mlp_down);
            },
            .full_attention => |*src| {
                try copySlice(&dst_l.attn_norm, src.input_layernorm);
                try copySlice(&dst_l.w_q, src.q_proj);
                try copySlice(&dst_l.w_k, src.k_proj);
                try copySlice(&dst_l.w_v, src.v_proj);
                try copySlice(&dst_l.w_o, src.o_proj);
                try copySlice(&dst_l.q_norm.?, src.q_norm);
                try copySlice(&dst_l.k_norm.?, src.k_norm);
                try copySlice(&dst_l.ffn_norm, src.post_attention_layernorm);
                try copySlice(&dst_l.w_gate, src.mlp_gate);
                try copySlice(&dst_l.w_up, src.mlp_up);
                try copySlice(&dst_l.w_down, src.mlp_down);
            },
        }
    }
    return pw;
}

// ============================================================================
// GATE G1: Lossless Identity Hierarchy Parity & Future Non-Leakage
// ============================================================================

test "AWSP-G1: [1,1] identity hierarchy + identity_bypass matches native Qwen38CpuSession (rel_l2 <= 1e-5) and blocks future leakage" {
    const allocator = testing.allocator;

    const layer_types = try qwen38.config.buildPeriodicLayerTypes(allocator, 8, 4);
    const qcfg = qwen38.Qwen38Config{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 8,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 256,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.5,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 6, // GVA 3:1
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 4,
        .layer_types = layer_types,
    };

    var qw = try qwen38.Qwen38HostWeights.initSynthetic(allocator, qcfg, 2026_101);
    defer qw.deinit();

    var pw = try buildIdentityPhotonFromQwen38(allocator, &qw);
    defer pw.deinit();

    const tokens = [_]u32{ 5, 19, 3, 44, 12, 28, 7, 51, 9, 36, 2, 17, 60, 14, 25, 31, 8, 42, 11, 55, 6, 23, 39, 1 };
    const n_pred = tokens.len - 1;
    const v = qcfg.vocab_size;

    // 1. Run immutable native Qwen38CpuSession reference
    var native_sess = try qwen38.Qwen38CpuSession.init(allocator, &qw, 64);
    defer native_sess.deinit();
    const native_logits = try allocator.alloc(f32, n_pred * v);
    defer allocator.free(native_logits);
    for (0..n_pred) |p| {
        const l = try native_sess.decodeStep(tokens[p]);
        @memcpy(native_logits[p * v ..][0..v], l);
    }

    // 2. Run PHOTON [1,1] with `identity_bypass = true`
    var ph_id = try photon.forward.forward(allocator, &pw, &tokens, .{ .identity_bypass = true });
    defer ph_id.deinit();
    const ph_id_logits = (try ph_id.logits.asSliceConst(f32))[v .. tokens.len * v];

    const dist = awsp.computeLogitDistMetrics(native_logits, ph_id_logits, tokens[1..], v);
    try testing.expect(dist.mean_logit_rel_l2 <= 1e-5);
    try testing.expect(dist.max_logit_abs_err <= 1e-4);
    try testing.expect(dist.mean_kl <= 1e-9);
    try testing.expectEqual(@as(f64, 1.0), dist.top1_overlap);
    try testing.expect(@abs(dist.rel_ppl_delta) <= 1e-5);

    // 3. Contrast with standard `[1,1]` WITHOUT `identity_bypass` (proves prefix + RoPE shift causes measurable delta)
    var ph_std = try photon.forward.forward(allocator, &pw, &tokens, .{ .identity_bypass = false });
    defer ph_std.deinit();
    const ph_std_logits = (try ph_std.logits.asSliceConst(f32))[v .. tokens.len * v];
    const dist_std = awsp.computeLogitDistMetrics(native_logits, ph_std_logits, tokens[1..], v);
    try testing.expect(dist_std.mean_logit_rel_l2 > 1e-3);

    // 4. Strict future-token perturbation test: mutating token 18 MUST NOT change logits at 0..17!
    var tokens_pert = tokens;
    tokens_pert[18] = (tokens_pert[18] + 17) % @as(u32, @intCast(v));
    var ph_pert = try photon.forward.forward(allocator, &pw, &tokens_pert, .{ .identity_bypass = true });
    defer ph_pert.deinit();
    const orig_all = try ph_id.logits.asSliceConst(f32);
    const pert_all = try ph_pert.logits.asSliceConst(f32);
    const prefix_err = awsp.computeTensorErrorsF32(orig_all[0 .. 19 * v], pert_all[0 .. 19 * v]);
    try testing.expectEqual(@as(f64, 0.0), prefix_err.max_abs_err);
}

// ============================================================================
// GATE G2: Workstream A — Exact GDN Transition Lifting & Action Fitting
// ============================================================================

test "AWSP-G2: Exact GDN sequential vs dense (A,B) vs Compact-WY vs hierarchical scan + conv state + coarse action fit" {
    const allocator = testing.allocator;
    var rng = reference.DeterministicRng.init(2026_202);

    // Part A: Single-head exact algebraic verification in FP64 across arbitrary uneven chunking
    const d_k: usize = 16;
    const d_v: usize = 16;
    const seq_len: usize = 23;

    const q_data = try allocator.alloc(f64, seq_len * d_k);
    defer allocator.free(q_data);
    const k_data = try allocator.alloc(f64, seq_len * d_k);
    defer allocator.free(k_data);
    const v_data = try allocator.alloc(f64, seq_len * d_v);
    defer allocator.free(v_data);
    const steps = try allocator.alloc(gdn_lift.GdnHeadStep, seq_len);
    defer allocator.free(steps);

    for (0..seq_len) |t| {
        const q_r = q_data[t * d_k ..][0..d_k];
        const k_r = k_data[t * d_k ..][0..d_k];
        const v_r = v_data[t * d_v ..][0..d_v];
        var qsq: f64 = 0.0;
        var ksq: f64 = 0.0;
        for (0..d_k) |i| {
            q_r[i] = @floatCast(rng.nextNormal(0.5));
            k_r[i] = @floatCast(rng.nextNormal(0.5));
            qsq += q_r[i] * q_r[i];
            ksq += k_r[i] * k_r[i];
        }
        const iq = (1.0 / @sqrt(@as(f64, @floatFromInt(d_k)))) / @sqrt(qsq + 1e-6);
        const ik = 1.0 / @sqrt(ksq + 1e-6);
        for (0..d_k) |i| {
            q_r[i] *= iq;
            k_r[i] *= ik;
        }
        for (0..d_v) |j| v_r[j] = @floatCast(rng.nextNormal(0.4));

        const alpha = @exp(-0.02 - 0.15 * @abs(@as(f64, rng.nextNormal(0.5))));
        const b_raw: f64 = @floatCast(rng.nextNormal(0.8));
        const beta = 1.0 / (1.0 + @exp(-b_raw));
        steps[t] = .{ .q = q_r, .k = k_r, .v = v_r, .alpha = alpha, .beta = beta };
    }

    const s_init = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_init);
    for (s_init) |*s| s.* = @floatCast(rng.nextNormal(0.3));

    const s_seq = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_seq);
    const o_seq = try allocator.alloc(f64, seq_len * d_v);
    defer allocator.free(o_seq);
    gdn_lift.runSequentialHead(steps, d_k, d_v, s_init, s_seq, o_seq);

    // Dense associative composition (left-to-right AND right-to-left)
    var dense_lr = try gdn_lift.DenseGdnTransition.initIdentity(allocator, d_k, d_v);
    defer dense_lr.deinit();
    for (steps) |st| {
        var tr = try gdn_lift.DenseGdnTransition.fromStep(allocator, st);
        defer tr.deinit();
        const next = try gdn_lift.DenseGdnTransition.compose(allocator, &dense_lr, &tr);
        dense_lr.deinit();
        dense_lr = next;
    }
    const s_dense = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_dense);
    dense_lr.applyToState(s_init, s_dense);
    try testing.expect(awsp.computeTensorErrorsF64(s_seq, s_dense).rel_l2_err <= 1e-12);

    // Compact-WY hierarchical prefix scan on two distinct uneven partitions!
    const partitions = [_][]const usize{
        &.{ 1, 4, 3, 5, 2, 4, 4 },
        &.{ 4, 4, 4, 4, 7 },
    };
    const s_wy = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_wy);
    const o_wy = try allocator.alloc(f64, seq_len * d_v);
    defer allocator.free(o_wy);
    for (partitions) |part| {
        try gdn_lift.runHierarchicalPrefixScanWy(allocator, steps, part, d_k, d_v, s_init, s_wy, o_wy);
        try testing.expect(awsp.computeTensorErrorsF64(s_seq, s_wy).rel_l2_err <= 1e-12);
        try testing.expect(awsp.computeTensorErrorsF64(o_seq, o_wy).rel_l2_err <= 1e-12);
    }

    // Verify 4x4=16 hierarchical WY composition matches 16-step sequential AND check storage savings!
    var wy0 = try gdn_lift.CompactWyChunk.fromSteps(allocator, steps[0..4], d_k, d_v);
    defer wy0.deinit();
    var wy1 = try gdn_lift.CompactWyChunk.fromSteps(allocator, steps[4..8], d_k, d_v);
    defer wy1.deinit();
    var wy2 = try gdn_lift.CompactWyChunk.fromSteps(allocator, steps[8..12], d_k, d_v);
    defer wy2.deinit();
    var wy3 = try gdn_lift.CompactWyChunk.fromSteps(allocator, steps[12..16], d_k, d_v);
    defer wy3.deinit();
    // For realistic d_k=d_v=128, m=4: dense=32768 floats vs Compact-WY=1537 floats (21.3x smaller!)
    try testing.expect(wy0.floatCount() < dense_lr.floatCount());

    var wy01 = try gdn_lift.CompactWyChunk.compose(allocator, &wy0, &wy1);
    defer wy01.deinit();
    var wy23 = try gdn_lift.CompactWyChunk.compose(allocator, &wy2, &wy3);
    defer wy23.deinit();
    var wy16 = try gdn_lift.CompactWyChunk.compose(allocator, &wy01, &wy23);
    defer wy16.deinit();

    const s_16_seq = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_16_seq);
    const o_16_seq = try allocator.alloc(f64, 16 * d_v);
    defer allocator.free(o_16_seq);
    gdn_lift.runSequentialHead(steps[0..16], d_k, d_v, s_init, s_16_seq, o_16_seq);
    try wy16.applyToState(allocator, s_init, s_wy);
    try testing.expect(awsp.computeTensorErrorsF64(s_16_seq, s_wy).rel_l2_err <= 1e-12);

    // Part B: Full GDN layer parity (conv1d shift state + GVA + Gated RMSNorm + out_proj)
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ 1, 1 },
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ 1, 1 },
        .dec_gdn_mask = &.{ 1, 1 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 6,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
    });
    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    defer pw.deinit();
    const gdn_w = &pw.levels[0].decoder.layers[0].gdn.?;
    for ([_]*core.HostTensor{
        &gdn_w.in_proj_qkv, &gdn_w.in_proj_z, &gdn_w.in_proj_b, &gdn_w.in_proj_a,
        &gdn_w.conv1d_weight, &gdn_w.a_log, &gdn_w.dt_bias, &gdn_w.out_proj,
    }) |t| {
        for (try t.asSliceMut(f32)) |*val| val.* = rng.nextNormal(0.15);
    }
    @memset(try gdn_w.norm_weight.asSliceMut(f32), 1.0);

    var st_ref = try photon.ops.GdnLayerState.init(allocator, &pcfg);
    defer st_ref.deinit(allocator);
    var st_wy = try photon.ops.GdnLayerState.init(allocator, &pcfg);
    defer st_wy.deinit(allocator);
    // Non-zero initial conv_state and ssm_state!
    for (st_ref.conv_state, st_wy.conv_state) |*a, *b| {
        const v_init = rng.nextNormal(0.2);
        a.* = v_init;
        b.* = v_init;
    }
    for (st_ref.ssm_state, st_wy.ssm_state) |*a, *b| {
        const v_init = rng.nextNormal(0.2);
        a.* = v_init;
        b.* = v_init;
    }

    const layer_seq: usize = 17;
    const x_in = try allocator.alloc(f32, layer_seq * pcfg.d_model);
    defer allocator.free(x_in);
    for (x_in) |*v_in| v_in.* = rng.nextNormal(0.4);
    const out_ref = try allocator.alloc(f32, layer_seq * pcfg.d_model);
    defer allocator.free(out_ref);
    const out_wy = try allocator.alloc(f32, layer_seq * pcfg.d_model);
    defer allocator.free(out_wy);

    try photon.ops.gdnLayerForwardSequence(allocator, &pcfg, gdn_w, &st_ref, x_in, layer_seq, out_ref);
    try gdn_lift.gdnLayerForwardChunkedWy(allocator, &pcfg, gdn_w, &st_wy, x_in, layer_seq, &.{ 3, 4, 2, 5, 3 }, out_wy);

    try testing.expect(awsp.computeTensorErrorsF32(out_ref, out_wy).rel_l2_err <= 1e-5);
    try testing.expect(awsp.computeTensorErrorsF32(st_ref.ssm_state, st_wy.ssm_state).rel_l2_err <= 1e-5);
    try testing.expectEqualSlices(f32, st_ref.conv_state, st_wy.conv_state);

    // Part C: Closed-form coarse GDN transition fitting (direct_ab vs compact_wy vs state_action_ridge)
    const c_dk: usize = 4;
    const c_dv: usize = 4;
    const d_z: usize = 6;
    const n_tr: usize = 16;
    const n_va: usize = 6;
    const n_tot = n_tr + n_va;
    const n_probes: usize = 4;

    const z_all = try allocator.alloc(f32, n_tot * d_z);
    defer allocator.free(z_all);
    const wy_all = try allocator.alloc(gdn_lift.CompactWyChunk, n_tot);
    var wy_built: usize = 0;
    defer {
        for (wy_all[0..wy_built]) |*c| c.deinit();
        allocator.free(wy_all);
    }

    // Generate structured chunks where step coefficients depend smoothly on coarse latent `z_c`
    var ck_buf: [4][c_dk]f64 = undefined;
    var cv_buf: [4][c_dv]f64 = undefined;
    var cq_buf: [4][c_dk]f64 = undefined;
    var c_steps: [4]gdn_lift.GdnHeadStep = undefined;
    for (0..n_tot) |c| {
        const z_c = z_all[c * d_z ..][0..d_z];
        for (0..d_z) |p| z_c[p] = rng.nextNormal(0.5);
        for (0..4) |s| {
            var ksq: f64 = 0.0;
            for (0..c_dk) |i| {
                const diag_bias: f64 = if (i == s) 0.5 else 0.0;
                const kv: f64 = 0.3 * @as(f64, z_c[(i + s) % d_z]) + 0.05 * @as(f64, rng.nextNormal(1.0)) + diag_bias;
                ck_buf[s][i] = kv;
                cq_buf[s][i] = kv;
                ksq += kv * kv;
            }
            const ik = 1.0 / @sqrt(ksq + 1e-6);
            for (0..c_dk) |i| ck_buf[s][i] *= ik;
            for (0..c_dv) |j| cv_buf[s][j] = 0.4 * @as(f64, z_c[(j + 2 * s) % d_z]) + 0.05 * @as(f64, rng.nextNormal(1.0));
            c_steps[s] = .{ .q = &cq_buf[s], .k = &ck_buf[s], .v = &cv_buf[s], .alpha = 0.92, .beta = 0.25 };
        }
        wy_all[c] = try gdn_lift.CompactWyChunk.fromSteps(allocator, &c_steps, c_dk, c_dv);
        wy_built += 1;
    }

    const probes = try allocator.alloc(f64, n_tot * n_probes * c_dk * c_dv);
    defer allocator.free(probes);
    for (probes) |*p| p.* = @floatCast(rng.nextNormal(0.5));

    const s_true = try allocator.alloc(f64, c_dk * c_dv);
    defer allocator.free(s_true);
    const s_pred = try allocator.alloc(f64, c_dk * c_dv);
    defer allocator.free(s_pred);

    for ([_]gdn_lift.CoarseTransitionFitMode{ .direct_ab, .compact_wy_factors, .state_action_ridge }) |mode| {
        var pred = try gdn_lift.fitCoarseGdnPredictor(
            allocator,
            mode,
            z_all[0 .. n_tr * d_z],
            wy_all[0..n_tr],
            probes[0 .. n_tr * n_probes * c_dk * c_dv],
            n_probes,
            d_z,
            0.05,
        );
        defer pred.deinit();

        var err_sum: f64 = 0.0;
        var max_sn: f64 = 0.0;
        for (n_tr..n_tot) |c| {
            var tr_hat = try pred.predictDense(allocator, z_all[c * d_z ..][0..d_z], true);
            defer tr_hat.deinit();
            const sn = gdn_lift.estimateSpectralNorm(tr_hat.a, c_dk);
            if (sn > max_sn) max_sn = sn;

            const s_test = probes[(c * n_probes) * c_dk * c_dv ..][0 .. c_dk * c_dv];
            try wy_all[c].applyToState(allocator, s_test, s_true);
            tr_hat.applyToState(s_test, s_pred);
            err_sum += awsp.computeTensorErrorsF64(s_true, s_pred).rel_l2_err;
        }
        const mean_val_err = err_sum / @as(f64, @floatFromInt(n_va));
        try testing.expect(std.math.isFinite(mean_val_err));
        try testing.expect(max_sn <= 1.001);
        // State-action and direct-AB must generalize cleanly on unseen states & chunks
        try testing.expect(mean_val_err < 0.35);
    }
}

// ============================================================================
// GATE G3: Workstream B — Exact One-Softmax Hierarchical Attention & Moments
// ============================================================================

test "AWSP-G3: Exact one-softmax parity, unequal-size merge, Cauchy-Schwarz bounds, selective refinement, & memory budget" {
    const allocator = testing.allocator;
    var rng = reference.DeterministicRng.init(2026_303);

    // Part A: Full GQA + QK-RMSNorm + partial RoPE + output gate layer parity (all-refined vs native)
    const seq_len: usize = 37; // intentionally non-multiple of chunk_size=4!
    const d_model: usize = 32;
    const n_heads: usize = 4;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 16;
    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;

    const x = try allocator.alloc(f32, seq_len * d_model);
    defer allocator.free(x);
    const w_q = try allocator.alloc(f32, 2 * q_dim * d_model); // gated
    defer allocator.free(w_q);
    const w_k = try allocator.alloc(f32, kv_dim * d_model);
    defer allocator.free(w_k);
    const w_v = try allocator.alloc(f32, kv_dim * d_model);
    defer allocator.free(w_v);
    const w_o = try allocator.alloc(f32, d_model * q_dim);
    defer allocator.free(w_o);
    const q_norm = try allocator.alloc(f32, head_dim);
    defer allocator.free(q_norm);
    const k_norm = try allocator.alloc(f32, head_dim);
    defer allocator.free(k_norm);

    for (x) |*v| v.* = rng.nextNormal(0.4);
    for (w_q) |*v| v.* = rng.nextNormal(0.15);
    for (w_k) |*v| v.* = rng.nextNormal(0.15);
    for (w_v) |*v| v.* = rng.nextNormal(0.15);
    for (w_o) |*v| v.* = rng.nextNormal(0.15);
    for (q_norm) |*v| v.* = 1.0 + rng.nextNormal(0.1);
    for (k_norm) |*v| v.* = 1.0 + rng.nextNormal(0.1);

    const extras = photon.ops.AttentionExtras{
        .q_norm = q_norm,
        .k_norm = k_norm,
        .norm_eps = 1e-6,
        .use_rope = true,
        .has_attn_output_gate = true,
        .rotary_dim = 8,
    };

    const out_native = try allocator.alloc(f32, seq_len * d_model);
    defer allocator.free(out_native);
    const out_hier_exact = try allocator.alloc(f32, seq_len * d_model);
    defer allocator.free(out_hier_exact);

    try photon.ops.causalAttentionEx(allocator, x, w_q, w_k, w_v, w_o, extras, seq_len, d_model, n_heads, n_kv_heads, head_dim, 0, 10_000_000.0, out_native);
    _ = try hier_attn.hierarchicalAttentionLayerForward(allocator, x, w_q, w_k, w_v, w_o, extras, seq_len, d_model, n_heads, n_kv_heads, head_dim, 10_000_000.0, .{ .mode = .exact_all, .chunk_size = 4 }, out_hier_exact);

    const exact_err = awsp.computeTensorErrorsF32(out_native, out_hier_exact);
    try testing.expect(exact_err.rel_l2_err <= 1e-5);
    try testing.expect(exact_err.max_abs_err <= 1e-4);

    // Future-token non-leakage on hierarchical attention!
    const x_pert = try allocator.dupe(f32, x);
    defer allocator.free(x_pert);
    for (0..d_model) |j| x_pert[25 * d_model + j] += 3.0;
    const out_pert = try allocator.alloc(f32, seq_len * d_model);
    defer allocator.free(out_pert);
    _ = try hier_attn.hierarchicalAttentionLayerForward(allocator, x_pert, w_q, w_k, w_v, w_o, extras, seq_len, d_model, n_heads, n_kv_heads, head_dim, 10_000_000.0, .{ .mode = .selective_refine_moment, .chunk_size = 4, .local_window = 8, .refine_top_k = 2 }, out_pert);
    const out_orig_sel = try allocator.alloc(f32, seq_len * d_model);
    defer allocator.free(out_orig_sel);
    _ = try hier_attn.hierarchicalAttentionLayerForward(allocator, x, w_q, w_k, w_v, w_o, extras, seq_len, d_model, n_heads, n_kv_heads, head_dim, 10_000_000.0, .{ .mode = .selective_refine_moment, .chunk_size = 4, .local_window = 8, .refine_top_k = 2 }, out_orig_sel);
    try testing.expectEqual(@as(f64, 0.0), awsp.computeTensorErrorsF32(out_orig_sel[0 .. 25 * d_model], out_pert[0 .. 25 * d_model]).max_abs_err);

    // Part B: Exact unequal-size merge (3 + 5 = 8) & Cauchy-Schwarz interval verification!
    const hd_m: usize = 16;
    const k_m = try allocator.alloc(f32, 64 * hd_m);
    defer allocator.free(k_m);
    const v_m = try allocator.alloc(f32, 64 * hd_m);
    defer allocator.free(v_m);
    for (k_m) |*val| val.* = rng.nextNormal(0.6);
    for (v_m) |*val| val.* = rng.nextNormal(0.6);

    var s_a = try hier_attn.AttnChunkSummary.buildFromSpan(allocator, k_m, v_m, hd_m, 0, 3, 16);
    defer s_a.deinit();
    var s_b = try hier_attn.AttnChunkSummary.buildFromSpan(allocator, k_m, v_m, hd_m, 3, 8, 16);
    defer s_b.deinit();
    var s_merged = try hier_attn.AttnChunkSummary.mergeChildren(allocator, &s_a, &s_b, 16);
    defer s_merged.deinit();
    var s_direct = try hier_attn.AttnChunkSummary.buildFromSpan(allocator, k_m, v_m, hd_m, 0, 8, 16);
    defer s_direct.deinit();

    try testing.expect(awsp.computeTensorErrorsF64(s_direct.mu_k, s_merged.mu_k).max_abs_err <= 1e-12);
    try testing.expect(awsp.computeTensorErrorsF64(s_direct.mu_v, s_merged.mu_v).max_abs_err <= 1e-12);

    const sk_dir = try allocator.alloc(f64, hd_m * hd_m);
    defer allocator.free(sk_dir);
    const svk_dir = try allocator.alloc(f64, hd_m * hd_m);
    defer allocator.free(svk_dir);
    const sk_mrg = try allocator.alloc(f64, hd_m * hd_m);
    defer allocator.free(sk_mrg);
    const svk_mrg = try allocator.alloc(f64, hd_m * hd_m);
    defer allocator.free(svk_mrg);
    s_direct.materializeDenseCov(sk_dir, svk_dir);
    s_merged.materializeDenseCov(sk_mrg, svk_mrg);
    try testing.expect(awsp.computeTensorErrorsF64(sk_dir, sk_mrg).max_abs_err <= 1e-12);
    try testing.expect(awsp.computeTensorErrorsF64(svk_dir, svk_mrg).max_abs_err <= 1e-12);

    // Cauchy-Schwarz score & partition bounds must hold strictly for every key in the chunk!
    var q_probe: [hd_m]f32 = undefined;
    for (&q_probe) |*qv| qv.* = rng.nextNormal(0.8);
    const bounds = s_direct.scoreBounds(&q_probe);
    const inv_sd = 1.0 / @sqrt(@as(f64, @floatFromInt(hd_m)));
    var exact_z: f64 = 0.0;
    for (0..8) |t| {
        var dot: f64 = 0.0;
        for (0..hd_m) |d| dot += @as(f64, q_probe[d]) * @as(f64, k_m[t * hd_m + d]);
        const sc = dot * inv_sd;
        try testing.expect(sc >= bounds.lower_score - 1e-12);
        try testing.expect(sc <= bounds.upper_score + 1e-12);
        exact_z += @exp(sc);
    }
    const log_z_exact = @log(exact_z);
    try testing.expect(log_z_exact >= bounds.log_z_lower - 1e-12);
    try testing.expect(log_z_exact <= bounds.log_z_upper + 1e-12);

    // Part C: Peaked-needle selective-refinement ablation + memory accounting
    // Plant a strong needle at position 18 inside chunk 4 (`[16..20)`)!
    for (0..hd_m) |d| {
        k_m[18 * hd_m + d] = q_probe[d] * 3.0;
        v_m[18 * hd_m + d] = 5.0;
    }
    var sums: [16]hier_attn.AttnChunkSummary = undefined;
    for (0..16) |ci| {
        sums[ci] = try hier_attn.AttnChunkSummary.buildFromSpan(allocator, k_m, v_m, hd_m, ci * 4, (ci + 1) * 4, 3);
    }
    defer for (&sums) |*s| s.deinit();

    var o_ref: [hd_m]f64 = undefined;
    var o_mean: [hd_m]f64 = undefined;
    var o_mom: [hd_m]f64 = undefined;
    var o_sel: [hd_m]f64 = undefined;
    hier_attn.evalNativeAttentionHead(&q_probe, k_m, v_m, hd_m, 63, &o_ref);
    _ = try hier_attn.evalHierAttentionHead(allocator, &q_probe, k_m, v_m, &sums, hd_m, 63, .{ .mode = .mean_only, .chunk_size = 4, .local_window = 8 }, &o_mean);
    _ = try hier_attn.evalHierAttentionHead(allocator, &q_probe, k_m, v_m, &sums, hd_m, 63, .{ .mode = .moment_approx, .chunk_size = 4, .local_window = 8 }, &o_mom);
    const sel_stats = try hier_attn.evalHierAttentionHead(allocator, &q_probe, k_m, v_m, &sums, hd_m, 63, .{ .mode = .selective_refine_moment, .chunk_size = 4, .local_window = 8, .refine_top_k = 2 }, &o_sel);

    try testing.expectEqual(@as(usize, 64), sel_stats.covered_tokens);
    const err_mean = awsp.computeTensorErrorsF64(&o_ref, &o_mean).rel_l2_err;
    const err_sel = awsp.computeTensorErrorsF64(&o_ref, &o_sel).rel_l2_err;
    try testing.expect(err_sel < err_mean);
    try testing.expect(err_sel < 0.05);

    // Explicit memory accounting includes backing store when exact refinement is enabled!
    const bud_exact = hier_attn.HierAttnMemoryBudget.compute(4096, 4, 256, 16, 2, true, 2, 2);
    const bud_coarse = hier_attn.HierAttnMemoryBudget.compute(4096, 4, 256, 16, 2, false, 2, 2);
    try testing.expectEqual(bud_exact.vanilla_kv_bytes, bud_exact.retained_fine_kv_bytes);
    try testing.expect(bud_exact.total_hier_bytes > bud_exact.vanilla_kv_bytes);
    try testing.expect(bud_coarse.total_hier_bytes < bud_coarse.vanilla_kv_bytes);
}

// ============================================================================
// GATE G4: Workstream C — Operator-Preserving WSP Compiler Primitives
// ============================================================================

test "AWSP-G4: Linear projection kernel-inclusion test, forward-only local linearization, validated ridge fallback, undo-weighted SVD, & w_down residual fit" {
    const allocator = testing.allocator;
    var rng = reference.DeterministicRng.init(2026_404);

    // 1. Exact kernel-inclusion test `ker(C) subseteq ker(C F)` vs non-commuting F
    const m_c: usize = 3;
    const n_fine: usize = 6;
    // Block-averaging chunker C: averages pairs (0,1), (2,3), (4,5)
    var c_mat: [m_c * n_fine]f64 = @splat(0.0);
    c_mat[0 * n_fine + 0] = 0.5;
    c_mat[0 * n_fine + 1] = 0.5;
    c_mat[1 * n_fine + 2] = 0.5;
    c_mat[1 * n_fine + 3] = 0.5;
    c_mat[2 * n_fine + 4] = 0.5;
    c_mat[2 * n_fine + 5] = 0.5;

    // F_comm preserves pair averages (exact block-constant columns)
    var f_comm: [n_fine * n_fine]f64 = @splat(0.0);
    for (0..m_c) |bi| {
        for (0..m_c) |bj| {
            const val: f64 = @floatCast(rng.nextNormal(0.5));
            f_comm[(2 * bi + 0) * n_fine + (2 * bj + 0)] = val;
            f_comm[(2 * bi + 0) * n_fine + (2 * bj + 1)] = val;
            f_comm[(2 * bi + 1) * n_fine + (2 * bj + 0)] = val;
            f_comm[(2 * bi + 1) * n_fine + (2 * bj + 1)] = val;
        }
    }
    var proj_exact = try awsp.projectLinearOperatorExact(allocator, &c_mat, &f_comm, m_c, n_fine, 1e-12);
    defer proj_exact.deinit();
    try testing.expect(proj_exact.kernel_leakage_rel <= 1e-10);

    // F_noncomm mixes intra-pair differences into averages -> non-zero irreducible kernel leakage!
    var f_noncomm: [n_fine * n_fine]f64 = undefined;
    for (&f_noncomm) |*v| v.* = @floatCast(rng.nextNormal(0.6));
    var proj_lossy = try awsp.projectLinearOperatorExact(allocator, &c_mat, &f_noncomm, m_c, n_fine, 1e-12);
    defer proj_lossy.deinit();
    try testing.expect(proj_lossy.kernel_leakage_rel > 0.1);

    // 2. Forward-only local linearization `J_c ≈ C J_F(x_0) C^+` on nonlinear F(x) = tanh(W x)
    const NonlinearCtx = struct {
        w: []const f64,
        n: usize,
        fn eval(ctx: @This(), x: []const f64, y: []f64) void {
            for (0..ctx.n) |i| {
                var acc: f64 = 0.0;
                for (0..ctx.n) |j| acc += ctx.w[i * ctx.n + j] * x[j];
                y[i] = std.math.tanh(acc);
            }
        }
    };
    const x0 = [_]f64{ 0.2, -0.3, 0.5, -0.1, 0.4, -0.2 };
    var j_c_fd: [m_c * m_c]f64 = undefined;
    var base_out: [m_c]f64 = undefined;
    try awsp.computeLocalLinearizationForwardOnly(
        allocator,
        NonlinearCtx{ .w = &f_noncomm, .n = n_fine },
        NonlinearCtx.eval,
        &x0,
        &c_mat,
        proj_lossy.c_pinv,
        m_c,
        n_fine,
        1e-6,
        &j_c_fd,
        &base_out,
    );
    // Analytical Jacobian: J_F(x_0)[i, j] = (1 - tanh(w_i . x0)^2) * W[i, j]
    var j_f_exact: [n_fine * n_fine]f64 = undefined;
    for (0..n_fine) |i| {
        var acc: f64 = 0.0;
        for (0..n_fine) |j| acc += f_noncomm[i * n_fine + j] * x0[j];
        const th = std.math.tanh(acc);
        const dth = 1.0 - th * th;
        for (0..n_fine) |j| j_f_exact[i * n_fine + j] = dth * f_noncomm[i * n_fine + j];
    }
    var j_proj_exact = try awsp.projectLinearOperatorExact(allocator, &c_mat, &j_f_exact, m_c, n_fine, 1e-12);
    defer j_proj_exact.deinit();
    try testing.expect(awsp.computeTensorErrorsF64(j_proj_exact.f_c, &j_c_fd).max_abs_err <= 1e-7);

    // 3. Validated Prior-Centered Ridge fallback when training targets are pure noise vs signal!
    const n_tr: usize = 24;
    const n_va: usize = 12;
    const p_dim: usize = 8;
    const q_dim: usize = 4;
    const x_tr = try allocator.alloc(f32, n_tr * p_dim);
    defer allocator.free(x_tr);
    const x_va = try allocator.alloc(f32, n_va * p_dim);
    defer allocator.free(x_va);
    const y_tr_noise = try allocator.alloc(f32, n_tr * q_dim);
    defer allocator.free(y_tr_noise);
    const y_va_noise = try allocator.alloc(f32, n_va * q_dim);
    defer allocator.free(y_va_noise);
    for (x_tr) |*v| v.* = rng.nextNormal(1.0);
    for (x_va) |*v| v.* = rng.nextNormal(1.0);
    for (y_tr_noise) |*v| v.* = rng.nextNormal(1.0);
    for (y_va_noise) |*v| v.* = rng.nextNormal(1.0);

    const w_out = try allocator.alloc(f32, q_dim * p_dim);
    defer allocator.free(w_out);
    const b_out = try allocator.alloc(f32, q_dim);
    defer allocator.free(b_out);
    const lambdas = [_]f64{ 1e-4, 1e-2, 1e-1, 1.0, 10.0 };
    const rep_noise = try awsp.selectLambdaAndFitPriorCenteredRidge(allocator, x_tr, y_tr_noise, x_va, y_va_noise, null, null, null, n_tr, n_va, p_dim, q_dim, &lambdas, w_out, b_out);
    // Pure zero-mean independent noise -> keeping zero prior should achieve <= or near best val MSE!
    try testing.expect(rep_noise.best_val_mse <= rep_noise.prior_val_mse + 1e-9);

    // 4. Exact undo-weighted SVD beats unweighted on high-weight tokens
    const v_sz: usize = 64;
    const d_emb: usize = 16;
    const r_emb: usize = 4;
    const emb = try allocator.alloc(f32, v_sz * d_emb);
    defer allocator.free(emb);
    const row_w = try allocator.alloc(f32, v_sz);
    defer allocator.free(row_w);
    const unif_w = try allocator.alloc(f32, v_sz);
    defer allocator.free(unif_w);
    for (0..v_sz) |i| {
        unif_w[i] = 1.0;
        if (i < 8) {
            row_w[i] = 100.0;
            for (0..d_emb) |j| emb[i * d_emb + j] = if (j < 4) rng.nextNormal(1.0) else rng.nextNormal(0.02);
        } else {
            row_w[i] = 0.01;
            for (0..d_emb) |j| emb[i * d_emb + j] = if (j >= 4) rng.nextNormal(1.0) else rng.nextNormal(0.02);
        }
    }
    const enc_w = try allocator.alloc(f32, v_sz * r_emb);
    defer allocator.free(enc_w);
    const enc_u = try allocator.alloc(f32, v_sz * r_emb);
    defer allocator.free(enc_u);
    var res_w = try awsp.fitWeightedEmbeddingSvdExactUndo(allocator, emb, row_w, 0.01, v_sz, d_emb, r_emb, enc_w, 16, 42);
    defer res_w.deinit();
    var res_u = try awsp.fitWeightedEmbeddingSvdExactUndo(allocator, emb, unif_w, 0.01, v_sz, d_emb, r_emb, enc_u, 16, 42);
    defer res_u.deinit();
    // Weighted SVD captures the high-weight subspace near the irreducible noise floor (~0.057)
    // and beats unweighted SVD by >10x on weighted reconstruction error!
    try testing.expect(res_w.weighted_rel_err < 0.08);
    // Evaluate unweighted SVD's basis on the same weighted objective to confirm strict superiority
    var uw_on_w_err_sq: f64 = 0.0;
    var w_norm_sq: f64 = 0.0;
    for (0..v_sz) |i| {
        const wv: f64 = row_w[i];
        for (0..d_emb) |j| {
            const e_ij: f64 = emb[i * d_emb + j];
            w_norm_sq += wv * e_ij * e_ij;
            var rec: f64 = 0.0;
            for (0..r_emb) |r| rec += @as(f64, enc_u[i * r_emb + r]) * @as(f64, res_u.v_basis[r * d_emb + j]);
            const d_ij = e_ij - rec;
            uw_on_w_err_sq += wv * d_ij * d_ij;
        }
    }
    const uw_weighted_err = @sqrt(uw_on_w_err_sq) / @sqrt(w_norm_sq);
    try testing.expect(res_w.weighted_rel_err < uw_weighted_err * 0.15);

    // 5. Operator-preserving closed-form `w_down` residual fit reduces held-out commutation error
    const d_ff: usize = 12;
    const d_m: usize = 8;
    const phi_tr = try allocator.alloc(f32, n_tr * d_ff);
    defer allocator.free(phi_tr);
    const phi_va = try allocator.alloc(f32, n_va * d_ff);
    defer allocator.free(phi_va);
    const h_pre_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(h_pre_tr);
    const h_pre_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(h_pre_va);
    const w_true = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w_true);
    const w_prior = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w_prior);
    for (phi_tr) |*v| v.* = rng.nextNormal(0.8);
    for (phi_va) |*v| v.* = rng.nextNormal(0.8);
    for (h_pre_tr) |*v| v.* = rng.nextNormal(0.5);
    for (h_pre_va) |*v| v.* = rng.nextNormal(0.5);
    for (w_true, w_prior) |*wt, *wp| {
        wt.* = rng.nextNormal(0.3);
        wp.* = wt.* + rng.nextNormal(0.2); // perturbed copied prior
    }
    const y_src_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(y_src_tr);
    const y_src_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(y_src_va);
    photon.ops.linear(phi_tr, w_true, null, n_tr, d_ff, d_m, y_src_tr);
    for (0..n_tr * d_m) |i| y_src_tr[i] += h_pre_tr[i];
    photon.ops.linear(phi_va, w_true, null, n_va, d_ff, d_m, y_src_va);
    for (0..n_va * d_m) |i| y_src_va[i] += h_pre_va[i];

    const res_fit = try awsp.fitStackOutputResidualClosedForm(allocator, phi_tr, h_pre_tr, y_src_tr, phi_va, h_pre_va, y_src_va, w_prior, n_tr, n_va, d_ff, d_m, &lambdas);
    try testing.expect(!res_fit.ridge_report.kept_prior);
    try testing.expect(res_fit.comm_err_after_val < res_fit.comm_err_before_val * 0.2);
}

// ============================================================================
// GATES G5, G6, G7: HierGen Non-Leakage, Closed-Form RecGen Compiler, & RFRT
// ============================================================================

test "AWSP-G5-G6-G7: Genuine HierGen causality, closed-form RecGen bottleneck compilation, zero lower-enc calls, & RFRT round-trip" {
    const allocator = testing.allocator;
    var rng = reference.DeterministicRng.init(2026_567);

    const mask2 = photon.PhotonConfig.periodicGdnMask(2, 2); // [GDN, Full]
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 2, 2 },
        .dec_layers = &.{ 2, 2 },
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.5,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask2, mask2 },
        .dec_gdn_mask = &.{ mask2, mask2 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 4,
        .linear_value_head_dim = 4,
        .linear_conv_kernel_dim = 4,
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    defer pw.deinit();
    pw.is_synthetic_fixture = true;

    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.25);
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.25);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    }
    for (try pw.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    @memset(try pw.indexer_w_head.asSliceMut(f32), 0.5);

    for (pw.levels) |*lv| {
        switch (lv.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
                for (try cw.proj_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
            },
            else => {},
        }
        for (try lv.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
        for (try lv.converter.bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
        for ([_]*photon.TransformerStackWeights{ &lv.encoder, &lv.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                if (layer.layer_kind == .linear_attention) {
                    const g = &layer.gdn.?;
                    for (try g.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try g.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try g.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try g.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try g.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
                    for (try g.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
                    for (try g.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    @memset(try g.norm_weight.asSliceMut(f32), 1.0);
                    for (try g.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                } else {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    @memset(try layer.q_norm.?.asSliceMut(f32), 1.0);
                    @memset(try layer.k_norm.?.asSliceMut(f32), 1.0);
                }
            }
        }
    }

    // G5: Strict HierGen future-token non-leakage check (perturbing token 11 leaves 0..10 bit-identical!)
    const w_a = [_]u32{ 1, 5, 11, 3, 7, 19, 2, 13, 4, 21, 9, 15, 6, 27, 8, 30 };
    var w_b = w_a;
    w_b[11] = 29;
    var f_a = try photon.forward.forward(allocator, &pw, &w_a, .{});
    defer f_a.deinit();
    var f_b = try photon.forward.forward(allocator, &pw, &w_b, .{});
    defer f_b.deinit();
    try testing.expectEqual(
        @as(f64, 0.0),
        awsp.computeTensorErrorsF32(
            (try f_a.logits.asSliceConst(f32))[0 .. 11 * pcfg.vocab_size],
            (try f_b.logits.asSliceConst(f32))[0 .. 11 * pcfg.vocab_size],
        ).max_abs_err,
    );

    // G6: Closed-form RecGen top-chunker bottleneck compilation on disjoint train/val splits!
    var tr_buf: [8][24]u32 = undefined;
    var tr_slices: [8][]const u32 = undefined;
    for (0..8) |wi| {
        for (0..24) |t| tr_buf[wi][t] = @intCast((wi * 7 + t * 5 + 3) % pcfg.vocab_size);
        tr_slices[wi] = &tr_buf[wi];
    }
    var va_buf: [3][24]u32 = undefined;
    var va_slices: [3][]const u32 = undefined;
    for (0..3) |wi| {
        for (0..24) |t| va_buf[wi][t] = @intCast((wi * 11 + t * 13 + 17) % pcfg.vocab_size);
        va_slices[wi] = &va_buf[wi];
    }

    const lambdas = [_]f64{ 1e-3, 1e-2, 1e-1, 1.0, 10.0 };
    const rec_rep = try awsp.compileRecGenTopChunkerClosedForm(allocator, &pw, &tr_slices, &va_slices, &lambdas);
    try testing.expect(!rec_rep.ridge_report.kept_prior);
    try testing.expect(rec_rep.e_rec_val_after < rec_rep.e_rec_val_before);

    // Verify genuine RecGen executes ZERO lower-encoder decode invocations!
    var rec_sess = try generation.GenerationSession.init(allocator, &pw, .{
        .mode = .rec_gen,
        .max_context_tokens = 64,
        .sampling = .{ .temperature = 0.0 },
    });
    defer rec_sess.deinit();
    try generation.prefill.prefill(&rec_sess, &w_a);
    _ = rec_sess.releaseLowerEncoders();
    var gen_res = try generation.hiergen.generate(allocator, &rec_sess, .{ .max_new_tokens = 12 });
    defer gen_res.deinit();
    try testing.expectEqual(@as(usize, 12), gen_res.tokens.len);
    try testing.expectEqual(@as(u64, 0), rec_sess.counters.enc_decode_invocations[0]);
    try testing.expect(rec_sess.counters.recgen_bottleneck_updates >= 3);

    // Measure forced-prefix rollout drift HierGen vs RecGen
    const drift = try generation.recgen.measureRolloutDrift(allocator, &pw, &w_a, .hier_gen, .rec_gen, 12, .{ .temperature = 0.0 });
    try testing.expect(std.math.isFinite(drift.mean_kl_divergence));

    // G7: RFRT v1 FP32 round-trip bit-exactness after analytical compilation
    const rfrt_bytes = try generation.weights_io.saveWeightsToBytes(allocator, &pw, .{
        .provenance_seed = 2026_567,
        .quantize_hint8 = false,
    });
    defer allocator.free(rfrt_bytes);
    var loaded = try generation.weights_io.loadWeightsFromBytes(allocator, rfrt_bytes);
    defer loaded.deinit();
    var f_orig = try photon.forward.forward(allocator, &pw, &w_a, .{});
    defer f_orig.deinit();
    var f_load = try photon.forward.forward(allocator, &loaded.weights, &w_a, .{});
    defer f_load.deinit();
    try testing.expectEqualSlices(f32, try f_orig.logits.asSliceConst(f32), try f_load.logits.asSliceConst(f32));
}

test "AWSP-P2: fast dual-space W_down ridge matches reference and paired bootstrap is deterministic" {
    const allocator = testing.allocator;
    const block_compile = conversion.block_compile;
    const phase2_eval = conversion.phase2_eval;

    const n_tr: usize = 24;
    const n_va: usize = 12;
    const d_ff: usize = 48;
    const d_m: usize = 16;

    var rng = reference.DeterministicRng.init(2026_1214);
    const phi_tr = try allocator.alloc(f32, n_tr * d_ff);
    defer allocator.free(phi_tr);
    const phi_va = try allocator.alloc(f32, n_va * d_ff);
    defer allocator.free(phi_va);
    const h_pre_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(h_pre_tr);
    const h_pre_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(h_pre_va);
    const w0 = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w0);
    const w_true = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w_true);

    for (phi_tr) |*v| v.* = rng.nextNormal(0.5);
    for (phi_va) |*v| v.* = rng.nextNormal(0.5);
    for (h_pre_tr) |*v| v.* = rng.nextNormal(0.3);
    for (h_pre_va) |*v| v.* = rng.nextNormal(0.3);
    for (w0, w_true) |*a, *b| {
        a.* = rng.nextNormal(0.1);
        b.* = a.* + rng.nextNormal(0.08);
    }

    const y_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(y_tr);
    const y_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(y_va);
    photon.ops.linear(phi_tr, w_true, null, n_tr, d_ff, d_m, y_tr);
    photon.ops.linear(phi_va, w_true, null, n_va, d_ff, d_m, y_va);
    for (0..n_tr * d_m) |i| y_tr[i] += h_pre_tr[i];
    for (0..n_va * d_m) |i| y_va[i] += h_pre_va[i];

    const lam_grid = [_]f64{ 1e-3, 1e-2, 1e-1, 1.0, 10.0 };

    const w_ref = try allocator.dupe(f32, w0);
    defer allocator.free(w_ref);
    const ref_rep = try awsp.fitStackOutputResidualClosedForm(
        allocator,
        phi_tr,
        h_pre_tr,
        y_tr,
        phi_va,
        h_pre_va,
        y_va,
        w_ref,
        n_tr,
        n_va,
        d_ff,
        d_m,
        &lam_grid,
    );

    const w_fast = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w_fast);
    const h_out_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(h_out_tr);
    const h_out_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(h_out_va);
    const fast_rep = try block_compile.fitWDownDualRidgeFast(
        allocator,
        phi_tr,
        h_pre_tr,
        y_tr,
        phi_va,
        h_pre_va,
        y_va,
        w0,
        n_tr,
        n_va,
        d_ff,
        d_m,
        &lam_grid,
        w_fast,
        h_out_tr,
        h_out_va,
    );

    try testing.expect(!fast_rep.kept_prior);
    try testing.expectEqual(ref_rep.ridge_report.chosen_lambda_rel, fast_rep.chosen_lambda_rel);
    try testing.expectApproxEqAbs(ref_rep.comm_err_before_val, fast_rep.comm_val_before, 1e-5);
    try testing.expectApproxEqAbs(ref_rep.comm_err_after_val, fast_rep.comm_val_after, 1e-5);
    const w_err = awsp.computeTensorErrorsF32(w_ref, w_fast);
    try testing.expect(w_err.rel_l2_err <= 1e-4);

    // Check dual-space output prediction matches explicit matmul `h_pre_va + phi_va @ w_fast^T`
    const h_check = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(h_check);
    photon.ops.linear(phi_va, w_fast, null, n_va, d_ff, d_m, h_check);
    for (0..n_va * d_m) |i| h_check[i] += h_pre_va[i];
    try testing.expect(awsp.computeTensorErrorsF32(h_check, h_out_va).rel_l2_err <= 1e-4);

    // Paired bootstrap CI sanity & determinism
    const ref_w = [_]f64{ 2.50, 2.60, 2.40, 2.55, 2.48, 2.62 };
    const cand_w = [_]f64{ 2.52, 2.63, 2.42, 2.58, 2.50, 2.65 };
    const b1 = try phase2_eval.computePairedBootstrapDelta(allocator, &ref_w, &cand_w, 42, 500);
    const b2 = try phase2_eval.computePairedBootstrapDelta(allocator, &ref_w, &cand_w, 42, 500);
    try testing.expectEqual(b1.rel_ppl_delta, b2.rel_ppl_delta);
    try testing.expectEqual(b1.rel_ppl_ci95_low, b2.rel_ppl_ci95_low);
    try testing.expectEqual(b1.rel_ppl_ci95_high, b2.rel_ppl_ci95_high);
    try testing.expect(b1.rel_ppl_ci95_low <= b1.rel_ppl_delta and b1.rel_ppl_delta <= b1.rel_ppl_ci95_high);
}

test "AWSP-P2-G6: Metal summarize_kv_blocks and 4-region one-softmax background parity & zero double-counting" {
    const allocator = testing.allocator;
    const metal = refract.metal;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var rng = reference.DeterministicRng.init(2026_606);
    const n_heads: usize = 4;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 64;
    const kv_dim = n_kv_heads * head_dim;
    const q_dim = n_heads * head_dim;
    const prefix_len: usize = 2;
    const chunk_size: usize = 4;
    const block_size: usize = 4; // B = 4
    const swa_window: usize = 8;
    const ring_cap: usize = swa_window + 1; // 9
    const num_bg_blocks: usize = 5; // covers tokens 0..19 (all strictly before q_start = 24 - 8 = 16? wait: p=28 -> q_start=20!)
    const start_tok_pos: usize = 28; // q_start = 20, ring holds positions 20..28 (9 slots)
    const recall_blocks = [_]usize{ 1, 3 }; // refined blocks (2 blocks = 8 rows in k_recall)
    const recall_len: usize = recall_blocks.len * block_size;

    // 1. Build synthetic KV history for 20 background tokens + 9 ring tokens + 2 prefix tokens + 1 query
    const bg_tok_k = try allocator.alloc(f32, num_bg_blocks * block_size * kv_dim);
    defer allocator.free(bg_tok_k);
    const bg_tok_v = try allocator.alloc(f32, num_bg_blocks * block_size * kv_dim);
    defer allocator.free(bg_tok_v);
    for (bg_tok_k) |*x| x.* = rng.nextNormal(0.6);
    for (bg_tok_v) |*x| x.* = rng.nextNormal(0.6);

    const k_pref_h = try allocator.alloc(f32, prefix_len * kv_dim);
    defer allocator.free(k_pref_h);
    const v_pref_h = try allocator.alloc(f32, prefix_len * kv_dim);
    defer allocator.free(v_pref_h);
    for (k_pref_h) |*x| x.* = rng.nextNormal(0.6);
    for (v_pref_h) |*x| x.* = rng.nextNormal(0.6);

    const k_ring_h = try allocator.alloc(f32, ring_cap * kv_dim);
    defer allocator.free(k_ring_h);
    const v_ring_h = try allocator.alloc(f32, ring_cap * kv_dim);
    defer allocator.free(v_ring_h);
    for (k_ring_h) |*x| x.* = rng.nextNormal(0.6);
    for (v_ring_h) |*x| x.* = rng.nextNormal(0.6);

    const k_rec_h = try allocator.alloc(f32, recall_len * kv_dim);
    defer allocator.free(k_rec_h);
    const v_rec_h = try allocator.alloc(f32, recall_len * kv_dim);
    defer allocator.free(v_rec_h);
    for (recall_blocks, 0..) |rb, ri| {
        @memcpy(
            k_rec_h[ri * block_size * kv_dim ..][0 .. block_size * kv_dim],
            bg_tok_k[rb * block_size * kv_dim ..][0 .. block_size * kv_dim],
        );
        @memcpy(
            v_rec_h[ri * block_size * kv_dim ..][0 .. block_size * kv_dim],
            bg_tok_v[rb * block_size * kv_dim ..][0 .. block_size * kv_dim],
        );
    }

    const q_h = try allocator.alloc(f32, q_dim);
    defer allocator.free(q_h);
    for (q_h) |*x| x.* = rng.nextNormal(0.6);

    // 2. Upload buffers to Metal and run `summarize_kv_blocks_f32`
    var b_tok_k = try device.allocShared(bg_tok_k.len * @sizeOf(f32));
    defer b_tok_k.deinit();
    try b_tok_k.writeSlice(f32, bg_tok_k);
    var b_tok_v = try device.allocShared(bg_tok_v.len * @sizeOf(f32));
    defer b_tok_v.deinit();
    try b_tok_v.writeSlice(f32, bg_tok_v);
    var b_bg_k = try device.allocShared(num_bg_blocks * kv_dim * @sizeOf(f32));
    defer b_bg_k.deinit();
    var b_bg_v = try device.allocShared(num_bg_blocks * kv_dim * @sizeOf(f32));
    defer b_bg_v.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeSummarizeKvBlocks(
            &enc,
            metal.BufferSlice.whole(&b_tok_k),
            metal.BufferSlice.whole(&b_tok_v),
            metal.BufferSlice.whole(&b_bg_k),
            metal.BufferSlice.whole(&b_bg_v),
            0,
            0,
            num_bg_blocks,
            block_size,
            0,
            n_kv_heads,
            head_dim,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p2_g6_summarize");
    }

    const gpu_bg_k = try b_bg_k.asSliceConst(f32);
    const gpu_bg_v = try b_bg_v.asSliceConst(f32);
    const cpu_bg_k = try allocator.alloc(f32, num_bg_blocks * kv_dim);
    defer allocator.free(cpu_bg_k);
    const cpu_bg_v = try allocator.alloc(f32, num_bg_blocks * kv_dim);
    defer allocator.free(cpu_bg_v);
    @memset(cpu_bg_k, 0.0);
    @memset(cpu_bg_v, 0.0);
    for (0..num_bg_blocks) |b| {
        for (0..block_size) |s| {
            for (0..kv_dim) |c| {
                cpu_bg_k[b * kv_dim + c] += bg_tok_k[(b * block_size + s) * kv_dim + c] / @as(f32, @floatFromInt(block_size));
                cpu_bg_v[b * kv_dim + c] += bg_tok_v[(b * block_size + s) * kv_dim + c] / @as(f32, @floatFromInt(block_size));
            }
        }
    }
    try testing.expect(awsp.computeTensorErrorsF32(cpu_bg_k, gpu_bg_k).rel_l2_err <= 1e-6);
    try testing.expect(awsp.computeTensorErrorsF32(cpu_bg_v, gpu_bg_v).rel_l2_err <= 1e-6);

    // 3. Compare Metal 4-region `causal_sdpa_swa_recall_bg_f32` vs:
    //    (A) 3-region exact recall when ALL bg blocks are masked (-1e30)
    //    (B) Exact FP64 CPU 4-region one-softmax when blocks {1, 3} are masked (recalled) & {0, 2, 4} are unrefined!
    var b_q = try device.allocShared(q_dim * @sizeOf(f32));
    defer b_q.deinit();
    try b_q.writeSlice(f32, q_h);
    var b_kp = try device.allocShared(k_pref_h.len * @sizeOf(f32));
    defer b_kp.deinit();
    try b_kp.writeSlice(f32, k_pref_h);
    var b_vp = try device.allocShared(v_pref_h.len * @sizeOf(f32));
    defer b_vp.deinit();
    try b_vp.writeSlice(f32, v_pref_h);
    var b_kr = try device.allocShared(k_rec_h.len * @sizeOf(f32));
    defer b_kr.deinit();
    try b_kr.writeSlice(f32, k_rec_h);
    var b_vr = try device.allocShared(v_rec_h.len * @sizeOf(f32));
    defer b_vr.deinit();
    try b_vr.writeSlice(f32, v_rec_h);
    var b_kring = try device.allocShared(k_ring_h.len * @sizeOf(f32));
    defer b_kring.deinit();
    try b_kring.writeSlice(f32, k_ring_h);
    var b_vring = try device.allocShared(v_ring_h.len * @sizeOf(f32));
    defer b_vring.deinit();
    try b_vring.writeSlice(f32, v_ring_h);
    var b_lw = try device.allocShared(num_bg_blocks * @sizeOf(f32));
    defer b_lw.deinit();
    var b_out3 = try device.allocShared(q_dim * @sizeOf(f32));
    defer b_out3.deinit();
    var b_out4_allref = try device.allocShared(q_dim * @sizeOf(f32));
    defer b_out4_allref.deinit();
    var b_out4_mix = try device.allocShared(q_dim * @sizeOf(f32));
    defer b_out4_mix.deinit();

    // (A) All-refined parity
    {
        const lw = try b_lw.asSliceMut(f32);
        @memset(lw, -1.0e30);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeCausalSdpaSwaRecall(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_kp),
            metal.BufferSlice.whole(&b_vp),
            metal.BufferSlice.whole(&b_kr),
            metal.BufferSlice.whole(&b_vr),
            metal.BufferSlice.whole(&b_kring),
            metal.BufferSlice.whole(&b_vring),
            metal.BufferSlice.whole(&b_out3),
            1,
            prefix_len,
            recall_len,
            chunk_size,
            swa_window,
            start_tok_pos,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        try kernels.encodeCausalSdpaSwaRecallBg(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_kp),
            metal.BufferSlice.whole(&b_vp),
            metal.BufferSlice.whole(&b_kr),
            metal.BufferSlice.whole(&b_vr),
            metal.BufferSlice.whole(&b_kring),
            metal.BufferSlice.whole(&b_vring),
            metal.BufferSlice.whole(&b_bg_k),
            metal.BufferSlice.whole(&b_bg_v),
            metal.BufferSlice.whole(&b_lw),
            metal.BufferSlice.whole(&b_out4_allref),
            1,
            prefix_len,
            recall_len,
            num_bg_blocks,
            chunk_size,
            swa_window,
            start_tok_pos,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p2_g6_allref");
    }
    const o3 = try b_out3.asSliceConst(f32);
    const o4_all = try b_out4_allref.asSliceConst(f32);
    try testing.expect(awsp.computeTensorErrorsF32(o3, o4_all).rel_l2_err <= 1e-6);

    // (B) Selective recall {1, 3} + unrefined coarse mean background {0, 2, 4} vs exact FP64 CPU reference
    const log_b: f32 = @floatCast(@log(@as(f64, @floatFromInt(block_size))));
    {
        const lw = try b_lw.asSliceMut(f32);
        @memset(lw, log_b);
        for (recall_blocks) |rb| lw[rb] = -1.0e30;
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeCausalSdpaSwaRecallBg(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_kp),
            metal.BufferSlice.whole(&b_vp),
            metal.BufferSlice.whole(&b_kr),
            metal.BufferSlice.whole(&b_vr),
            metal.BufferSlice.whole(&b_kring),
            metal.BufferSlice.whole(&b_vring),
            metal.BufferSlice.whole(&b_bg_k),
            metal.BufferSlice.whole(&b_bg_v),
            metal.BufferSlice.whole(&b_lw),
            metal.BufferSlice.whole(&b_out4_mix),
            1,
            prefix_len,
            recall_len,
            num_bg_blocks,
            chunk_size,
            swa_window,
            start_tok_pos,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p2_g6_mix");
    }

    const cpu_mix = try allocator.alloc(f32, q_dim);
    defer allocator.free(cpu_mix);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const group_size = n_heads / n_kv_heads;
    const q_start = start_tok_pos - swa_window;
    for (0..n_heads) |h| {
        const kvh = h / group_size;
        const qv = q_h[h * head_dim ..][0..head_dim];
        var m_max: f64 = -std.math.inf(f64);
        var z_sum: f64 = 0.0;
        var acc: [head_dim]f64 = @splat(0.0);

        const addKey = struct {
            fn f(
                q_s: []const f32,
                k_s: []const f32,
                v_s: []const f32,
                sc: f64,
                bias: f64,
                mm: *f64,
                zz: *f64,
                aa: *[head_dim]f64,
            ) void {
                var dot: f64 = 0.0;
                for (0..head_dim) |d| dot += @as(f64, q_s[d]) * @as(f64, k_s[d]);
                const score = dot * sc + bias;
                if (zz.* == 0.0) {
                    mm.* = score;
                    zz.* = 1.0;
                    for (0..head_dim) |d| aa[d] = v_s[d];
                } else {
                    const nm = @max(mm.*, score);
                    const rs = @exp(mm.* - nm);
                    const w = @exp(score - nm);
                    zz.* = zz.* * rs + w;
                    for (0..head_dim) |d| aa[d] = aa[d] * rs + w * @as(f64, v_s[d]);
                    mm.* = nm;
                }
            }
        }.f;

        for (0..prefix_len) |i| {
            addKey(qv, k_pref_h[i * kv_dim + kvh * head_dim ..][0..head_dim], v_pref_h[i * kv_dim + kvh * head_dim ..][0..head_dim], scale, 0.0, &m_max, &z_sum, &acc);
        }
        for (0..recall_len) |i| {
            addKey(qv, k_rec_h[i * kv_dim + kvh * head_dim ..][0..head_dim], v_rec_h[i * kv_dim + kvh * head_dim ..][0..head_dim], scale, 0.0, &m_max, &z_sum, &acc);
        }
        for (q_start..start_tok_pos + 1) |pos| {
            const slot = pos % ring_cap;
            addKey(qv, k_ring_h[slot * kv_dim + kvh * head_dim ..][0..head_dim], v_ring_h[slot * kv_dim + kvh * head_dim ..][0..head_dim], scale, 0.0, &m_max, &z_sum, &acc);
        }
        for (0..num_bg_blocks) |b| {
            if (b == 1 or b == 3) continue; // refined -> must not double-count!
            addKey(qv, cpu_bg_k[b * kv_dim + kvh * head_dim ..][0..head_dim], cpu_bg_v[b * kv_dim + kvh * head_dim ..][0..head_dim], scale, @as(f64, log_b), &m_max, &z_sum, &acc);
        }
        for (0..head_dim) |d| cpu_mix[h * head_dim + d] = @floatCast(acc[d] / z_sum);
    }
    const o4_mix = try b_out4_mix.asSliceConst(f32);
    const mix_err = awsp.computeTensorErrorsF32(cpu_mix, o4_mix);
    try testing.expect(mix_err.rel_l2_err <= 1e-5);
    // Confirm unrefined coarse background actually changes output vs sparse-only!
    try testing.expect(awsp.computeTensorErrorsF32(o3, o4_mix).rel_l2_err > 1e-3);
}

// ============================================================================
// PHASE III GATES (AWSP-P3): Query-Aware Routing, Bounds, Oracles & Compact KV
// ============================================================================

test "AWSP-P3-G1: Metal QUEST [k_min, k_max] bounds, exact candidate-mass oracle, and GQA parity vs FP64 CPU" {
    const metal = refract.metal;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var rng = reference.DeterministicRng.init(2026_3010);
    const n_heads: usize = 8;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 32;
    const block_size: usize = 16;
    const elig_blocks: usize = 12;
    const total_toks: usize = elig_blocks * block_size;
    const kv_dim = n_kv_heads * head_dim;
    const q_dim = n_heads * head_dim;
    const needle_blk: usize = 5;
    const needle_pos: usize = needle_blk * block_size + 11; // non-zero phase inside block 5

    var b_q = try device.allocShared(q_dim * @sizeOf(f32));
    defer b_q.deinit();
    var b_k = try device.allocShared(total_toks * kv_dim * @sizeOf(f32));
    defer b_k.deinit();
    var b_v = try device.allocShared(total_toks * kv_dim * @sizeOf(f32));
    defer b_v.deinit();

    var b_k_mean = try device.allocShared(elig_blocks * kv_dim * @sizeOf(f32));
    defer b_k_mean.deinit();
    var b_v_mean = try device.allocShared(elig_blocks * kv_dim * @sizeOf(f32));
    defer b_v_mean.deinit();
    var b_k_min = try device.allocShared(elig_blocks * kv_dim * @sizeOf(f32));
    defer b_k_min.deinit();
    var b_k_max = try device.allocShared(elig_blocks * kv_dim * @sizeOf(f32));
    defer b_k_max.deinit();
    var b_raw = try device.allocShared(n_heads * elig_blocks * @sizeOf(f32));
    defer b_raw.deinit();
    var b_out = try device.allocShared(elig_blocks * @sizeOf(f32));
    defer b_out.deinit();

    const q_h = try b_q.asSliceMut(f32);
    const k_h = try b_k.asSliceMut(f32);
    const v_h = try b_v.asSliceMut(f32);
    for (q_h) |*x| x.* = rng.nextNormal(0.9);
    for (k_h) |*x| x.* = rng.nextNormal(0.45);
    for (v_h) |*x| x.* = rng.nextNormal(0.45);

    // Plant a peaked needle at one single token inside block 5 (kv_head 0 & 1) with mixed signs!
    const group_size = n_heads / n_kv_heads;
    for (0..n_kv_heads) |kvh| {
        const ref_q_h = kvh * group_size;
        for (0..head_dim) |d| {
            k_h[needle_pos * kv_dim + kvh * head_dim + d] = q_h[ref_q_h * head_dim + d] * 3.5;
        }
    }

    // 1. Run GPU summarize_kv_blocks_minmax_f32 and verify exact FP64 parity for mean/min/max.
    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeSummarizeKvBlocksMinMax(
            &enc,
            metal.BufferSlice.whole(&b_k),
            metal.BufferSlice.whole(&b_v),
            metal.BufferSlice.whole(&b_k_mean),
            metal.BufferSlice.whole(&b_v_mean),
            metal.BufferSlice.whole(&b_k_min),
            metal.BufferSlice.whole(&b_k_max),
            0,
            0,
            elig_blocks,
            block_size,
            0,
            n_kv_heads,
            head_dim,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p3_summarize_minmax");
    }

    const gpu_km = try b_k_mean.asSliceConst(f32);
    const gpu_vm = try b_v_mean.asSliceConst(f32);
    const gpu_kmin = try b_k_min.asSliceConst(f32);
    const gpu_kmax = try b_k_max.asSliceConst(f32);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const log_b: f64 = @log(@as(f64, @floatFromInt(block_size)));

    for (0..elig_blocks) |b| {
        for (0..kv_dim) |col| {
            var sk: f64 = 0.0;
            var sv: f64 = 0.0;
            var mn: f32 = std.math.inf(f32);
            var mx: f32 = -std.math.inf(f32);
            for (0..block_size) |s| {
                const idx = (b * block_size + s) * kv_dim + col;
                sk += k_h[idx];
                sv += v_h[idx];
                if (k_h[idx] < mn) mn = k_h[idx];
                if (k_h[idx] > mx) mx = k_h[idx];
            }
            const dst = b * kv_dim + col;
            try testing.expectApproxEqAbs(@as(f32, @floatCast(sk / @as(f64, @floatFromInt(block_size)))), gpu_km[dst], 1e-5);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(sv / @as(f64, @floatFromInt(block_size)))), gpu_vm[dst], 1e-5);
            try testing.expectEqual(mn, gpu_kmin[dst]);
            try testing.expectEqual(mx, gpu_kmax[dst]);
        }
    }

    // 2. Verify QUEST coordinate-extrema theorem: s^- <= s_i <= s^+ and log B + mean <= log Z <= log B + s^+
    for (0..n_heads) |h| {
        const kvh = h / group_size;
        const qv = q_h[h * head_dim ..][0..head_dim];
        for (0..elig_blocks) |b| {
            var s_lo: f64 = 0.0;
            var s_hi: f64 = 0.0;
            var s_mean: f64 = 0.0;
            for (0..head_dim) |d| {
                const col = kvh * head_dim + d;
                const p0 = @as(f64, qv[d]) * @as(f64, gpu_kmin[b * kv_dim + col]);
                const p1 = @as(f64, qv[d]) * @as(f64, gpu_kmax[b * kv_dim + col]);
                s_lo += @min(p0, p1);
                s_hi += @max(p0, p1);
                s_mean += @as(f64, qv[d]) * @as(f64, gpu_km[b * kv_dim + col]);
            }
            s_lo *= scale;
            s_hi *= scale;
            s_mean *= scale;

            var max_s: f64 = -std.math.inf(f64);
            var scores_blk: [block_size]f64 = undefined;
            for (0..block_size) |s| {
                var dot: f64 = 0.0;
                for (0..head_dim) |d| {
                    dot += @as(f64, qv[d]) * @as(f64, k_h[(b * block_size + s) * kv_dim + kvh * head_dim + d]);
                }
                const sc = dot * scale;
                scores_blk[s] = sc;
                try testing.expect(sc >= s_lo - 1e-5);
                try testing.expect(sc <= s_hi + 1e-5);
                if (sc > max_s) max_s = sc;
            }
            var sum_exp: f64 = 0.0;
            for (scores_blk) |sc| sum_exp += @exp(sc - max_s);
            const log_z = max_s + @log(sum_exp);
            try testing.expect(log_z >= log_b + s_mean - 1e-4); // Jensen lower bound
            try testing.expect(log_z <= log_b + s_hi + 1e-4); // QUEST upper bound
        }
    }

    // 3. Test GPU exact candidate-mass oracle (mode 3) vs FP64 CPU reference & verify needle_blk ranks #1!
    var cpu_oracle_probs: [elig_blocks]f64 = @splat(0.0);
    for (0..n_heads) |h| {
        const kvh = h / group_size;
        const qv = q_h[h * head_dim ..][0..head_dim];
        var lse_arr: [elig_blocks]f64 = undefined;
        var max_lse: f64 = -std.math.inf(f64);
        for (0..elig_blocks) |b| {
            var ms: f64 = -std.math.inf(f64);
            var tmp: [block_size]f64 = undefined;
            for (0..block_size) |s| {
                var dot: f64 = 0.0;
                for (0..head_dim) |d| dot += @as(f64, qv[d]) * @as(f64, k_h[(b * block_size + s) * kv_dim + kvh * head_dim + d]);
                tmp[s] = dot * scale;
                if (tmp[s] > ms) ms = tmp[s];
            }
            var se: f64 = 0.0;
            for (tmp) |sc| se += @exp(sc - ms);
            lse_arr[b] = ms + @log(se);
            if (lse_arr[b] > max_lse) max_lse = lse_arr[b];
        }
        var denom: f64 = 0.0;
        for (lse_arr) |v| denom += @exp(v - max_lse);
        for (0..elig_blocks) |b| cpu_oracle_probs[b] += (@exp(lse_arr[b] - max_lse) / denom) / @as(f64, @floatFromInt(n_heads));
    }

    {
        @memset(try b_out.asSliceMut(f32), 0.0);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeScoreBlocksQueryAware(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_k),
            metal.BufferSlice.whole(&b_k),
            metal.BufferSlice.whole(&b_raw),
            metal.BufferSlice.whole(&b_out),
            elig_blocks,
            block_size,
            n_heads,
            n_kv_heads,
            head_dim,
            3, // exact mass oracle
            0.5,
            1.0,
            1.0,
            false,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p3_exact_oracle");
    }
    const gpu_oracle = try b_out.asSliceConst(f32);
    var best_blk: usize = 0;
    for (0..elig_blocks) |b| {
        try testing.expectApproxEqAbs(@as(f32, @floatCast(cpu_oracle_probs[b])), gpu_oracle[b], 1e-4);
        if (gpu_oracle[b] > gpu_oracle[best_blk]) best_blk = b;
    }
    try testing.expectEqual(needle_blk, best_blk);

    // 4. Test GPU QUEST minmax (mode 1) and hybrid (mode 2) both rank the single-token needle block #1!
    for ([_]u32{ 1, 2 }) |mode_id| {
        @memset(try b_out.asSliceMut(f32), 0.0);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeScoreBlocksQueryAware(
            &enc,
            metal.BufferSlice.whole(&b_q),
            metal.BufferSlice.whole(&b_k_min),
            metal.BufferSlice.whole(&b_k_max),
            metal.BufferSlice.whole(&b_raw),
            metal.BufferSlice.whole(&b_out),
            elig_blocks,
            block_size,
            n_heads,
            n_kv_heads,
            head_dim,
            mode_id,
            0.5,
            1.0,
            1.0,
            false,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "p3_quest");
        const sc = try b_out.asSliceConst(f32);
        var top_b: usize = 0;
        for (1..elig_blocks) |b| {
            if (sc[b] > sc[top_b]) top_b = b;
        }
        try testing.expectEqual(needle_blk, top_b);
    }
}

test "AWSP-P3-G1b: Non-query router controls (recent, random, needle_oracle) causality & budget invariants" {
    const metal = refract.metal;
    const selectNonQuery = metal.photon_runtime.selectBlocksNonQuery;
    var dst: [8]u32 = @splat(0);

    // Recent eligible
    const n_rec = selectNonQuery(.recent_eligible, 30, 4, 42, 7, &.{}, &dst);
    try testing.expectEqual(@as(usize, 4), n_rec);
    try testing.expectEqualSlices(u32, &.{ 26, 27, 28, 29 }, dst[0..n_rec]);

    // Random eligible: deterministic, unique, ascending, strictly < elig
    var dst_a: [8]u32 = @splat(0);
    var dst_b: [8]u32 = @splat(0);
    const n_ra = selectNonQuery(.random_eligible, 30, 4, 12345, 99, &.{}, &dst_a);
    const n_rb = selectNonQuery(.random_eligible, 30, 4, 12345, 99, &.{}, &dst_b);
    try testing.expectEqual(@as(usize, 4), n_ra);
    try testing.expectEqualSlices(u32, dst_a[0..n_ra], dst_b[0..n_rb]);
    for (0..n_ra) |i| {
        try testing.expect(dst_a[i] < 30);
        if (i > 0) try testing.expect(dst_a[i] > dst_a[i - 1]);
    }

    // Needle oracle: includes eligible targets, rejects ineligible (>= elig), deduplicates, never inflates K
    const n_ora = selectNonQuery(.needle_oracle, 28, 4, 0, 0, &.{ 3, 28, 99, 3, 12 }, &dst);
    try testing.expectEqual(@as(usize, 4), n_ora);
    try testing.expectEqualSlices(u32, &.{ 3, 12, 26, 27 }, dst[0..n_ora]);

    // Infeasible oracle (> K targets): truncates strictly to K=2, never inflates K
    const n_trunc = selectNonQuery(.needle_oracle, 28, 2, 0, 0, &.{ 1, 5, 9, 14 }, &dst);
    try testing.expectEqual(@as(usize, 2), n_trunc);
    try testing.expectEqualSlices(u32, &.{ 1, 5 }, dst[0..n_trunc]);
}

test "AWSP-P3-G4: Compact full-attention MetalKvCache 4x reduction & exact pruned-schedule mapping" {
    const metal = refract.metal;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    // 64-layer Qwen3.8 3:1 schedule: full attention at layers 3,7,11,...,63 (16 layers); GDN at all other 48.
    var mask64: u64 = 0;
    for (0..64) |li| {
        if ((li % 4) != 3) mask64 |= (@as(u64, 1) << @intCast(li));
    }

    var full_kv = try metal.MetalKvCache.init(&device, 64, 4, 256, 129);
    defer full_kv.deinit();
    var compact_kv = try metal.MetalKvCache.initCompact(&device, 64, mask64, 4, 256, 129);
    defer compact_kv.deinit();

    try testing.expectEqual(@as(usize, 16), compact_kv.active_layers);
    try testing.expectEqual(full_kv.total_logical_capacity_bytes / 4, compact_kv.total_logical_capacity_bytes);
    try testing.expect(compact_kv.allocatedBytes() <= full_kv.allocatedBytes() / 3);

    var seen_slots: [16]bool = @splat(false);
    for (0..64) |li| {
        const is_full = (li % 4) == 3;
        try testing.expectEqual(is_full, compact_kv.hasLayer(li));
        if (is_full) {
            const slot = compact_kv.slotForLayer(li);
            try testing.expect(slot < 16);
            try testing.expect(!seen_slots[slot]);
            seen_slots[slot] = true;
            const bufs = try compact_kv.layerBuffers(li);
            try testing.expectEqual(@as(u64, @intCast(slot)) * compact_kv.layer_bytes, bufs.k_cache.offset);
        }
    }

    // All-GDN stack allocates ZERO GPU bytes!
    var zero_kv = try metal.MetalKvCache.initCompact(&device, 8, 0xFF, 4, 256, 64);
    defer zero_kv.deinit();
    try testing.expectEqual(@as(usize, 0), zero_kv.active_layers);
    try testing.expectEqual(@as(u64, 0), zero_kv.allocatedBytes());
    try testing.expect(!zero_kv.isAllocated());
}

test "AWSP-P3-G0: Strict SWA/recall causal disjointness across all B=16 phase offsets" {
    const B: usize = 16;
    const W: usize = 128;
    for (0..512) |t| {
        const g = t / B;
        const elig = photon.ops.eligibleRecallBlockCount(g, B, W);
        const swa_start: usize = if (t >= W) t - W else 0;
        if (elig > 0) {
            const max_recalled_pos = elig * B - 1;
            // Every recalled token MUST lie strictly before the local SWA window [swa_start .. t]!
            try testing.expect(max_recalled_pos < swa_start);
        }
    }
}

test "AWSP-P3-G4b: Fused HINT8-PC pre-rotated decode kernels match inline HINT8-PC reference" {
    const allocator = testing.allocator;
    const metal = refract.metal;
    var device = metal.Device.initDefault() catch |err| switch (err) {
        error.DeviceUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();

    var pk = try metal.PhotonKernelLib.init(&device);
    defer pk.deinit();
    var ik = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer ik.deinit();

    const k: usize = 1024;
    const n: usize = 512;
    const seed: u32 = core.quant.HINT8_DEFAULT_SEED;
    const eps: f32 = 1e-6;

    var rng = reference.DeterministicRng.init(2026_0315);
    const x_h = try allocator.alloc(f32, k);
    defer allocator.free(x_h);
    const nw_h = try allocator.alloc(f32, k);
    defer allocator.free(nw_h);
    const w_i8 = try allocator.alloc(i8, n * k);
    defer allocator.free(w_i8);
    const s_f32 = try allocator.alloc(f32, n);
    defer allocator.free(s_f32);
    for (x_h) |*v| v.* = rng.nextNormal(0.7);
    for (nw_h) |*v| v.* = 1.0 + rng.nextNormal(0.2);
    for (w_i8, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 37 + 13) % 251)) - 125);
    for (s_f32) |*v| v.* = 0.002 + @abs(rng.nextNormal(0.001));

    var x_buf = try device.allocShared(k * @sizeOf(f32));
    defer x_buf.deinit();
    try x_buf.writeSlice(f32, x_h);
    var nw_buf = try device.allocShared(k * @sizeOf(f32));
    defer nw_buf.deinit();
    try nw_buf.writeSlice(f32, nw_h);
    var w_buf = try device.allocShared(w_i8.len);
    defer w_buf.deinit();
    try w_buf.writeSlice(i8, w_i8);
    var s_buf = try device.allocShared(s_f32.len * @sizeOf(f32));
    defer s_buf.deinit();
    try s_buf.writeSlice(f32, s_f32);

    var normed_buf = try device.allocShared(k * @sizeOf(f32));
    defer normed_buf.deinit();
    var xrot_buf = try device.allocShared(k * @sizeOf(f32));
    defer xrot_buf.deinit();
    var out_inline = try device.allocShared(n * @sizeOf(f32));
    defer out_inline.deinit();
    var out_fused = try device.allocShared(n * @sizeOf(f32));
    defer out_fused.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();
        // Path A: unfused rmsnorm + inline hint8_pc
        try pk.encodeRmsNorm(&enc, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&nw_buf), metal.BufferSlice.whole(&normed_buf), 1, k, eps);
        enc.memoryBarrier();
        try ik.encodeLinearHint8Pc(&enc, metal.BufferSlice.whole(&normed_buf), metal.BufferSlice.whole(&w_buf), metal.BufferSlice.whole(&s_buf), null, metal.BufferSlice.whole(&out_inline), 1, n, k, seed);
        enc.memoryBarrier();
        // Path B: fused rmsnorm_rotate_hint8_b256 + gemv_hint8_pc_prerotated
        try ik.encodeRmsNormRotateHint8B256(&enc, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&nw_buf), metal.BufferSlice.whole(&xrot_buf), 1, k, eps, seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotated(&enc, metal.BufferSlice.whole(&xrot_buf), metal.BufferSlice.whole(&w_buf), metal.BufferSlice.whole(&s_buf), null, metal.BufferSlice.whole(&out_fused), 1, n, k);
    }
    _ = try cmd.commitAndWait(null, "awsp_p3_g4b_fused_parity");

    const ref_out = try out_inline.asSliceConst(f32);
    const fus_out = try out_fused.asSliceConst(f32);
    var max_diff: f32 = 0.0;
    for (ref_out, fus_out) |a, b| {
        const d = @abs(a - b);
        if (d > max_diff) max_diff = d;
    }
    try testing.expect(max_diff < 1e-4);

    // Also test SwiGLU (k=1024, n=3584) and AddResidual (k=3584, n=1024)
    const ff: usize = 3584;
    const wg_i8 = try allocator.alloc(i8, ff * k);
    defer allocator.free(wg_i8);
    const wu_i8 = try allocator.alloc(i8, ff * k);
    defer allocator.free(wu_i8);
    const wd_i8 = try allocator.alloc(i8, k * ff);
    defer allocator.free(wd_i8);
    const sg_f = try allocator.alloc(f32, ff);
    defer allocator.free(sg_f);
    const su_f = try allocator.alloc(f32, ff);
    defer allocator.free(su_f);
    const sd_f = try allocator.alloc(f32, k);
    defer allocator.free(sd_f);
    for (wg_i8, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 29 + 7) % 251)) - 125);
    for (wu_i8, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 43 + 11) % 251)) - 125);
    for (wd_i8, 0..) |*v, idx| v.* = @intCast(@as(i32, @intCast((idx * 53 + 17) % 251)) - 125);
    for (sg_f) |*v| v.* = 0.002 + @abs(rng.nextNormal(0.001));
    for (su_f) |*v| v.* = 0.002 + @abs(rng.nextNormal(0.001));
    for (sd_f) |*v| v.* = 0.002 + @abs(rng.nextNormal(0.001));

    var wg_b = try device.allocShared(wg_i8.len);
    defer wg_b.deinit();
    try wg_b.writeSlice(i8, wg_i8);
    var wu_b = try device.allocShared(wu_i8.len);
    defer wu_b.deinit();
    try wu_b.writeSlice(i8, wu_i8);
    var wd_b = try device.allocShared(wd_i8.len);
    defer wd_b.deinit();
    try wd_b.writeSlice(i8, wd_i8);
    var sg_b = try device.allocShared(ff * @sizeOf(f32));
    defer sg_b.deinit();
    try sg_b.writeSlice(f32, sg_f);
    var su_b = try device.allocShared(ff * @sizeOf(f32));
    defer su_b.deinit();
    try su_b.writeSlice(f32, su_f);
    var sd_b = try device.allocShared(k * @sizeOf(f32));
    defer sd_b.deinit();
    try sd_b.writeSlice(f32, sd_f);

    var gate_ref = try device.allocShared(ff * @sizeOf(f32));
    defer gate_ref.deinit();
    var up_ref = try device.allocShared(ff * @sizeOf(f32));
    defer up_ref.deinit();
    var swi_fus = try device.allocShared(ff * @sizeOf(f32));
    defer swi_fus.deinit();
    var rot_ff = try device.allocShared(ff * @sizeOf(f32));
    defer rot_ff.deinit();
    var down_ref = try device.allocShared(k * @sizeOf(f32));
    defer down_ref.deinit();
    var res_ref = try device.allocShared(k * @sizeOf(f32));
    defer res_ref.deinit();
    var res_fus = try device.allocShared(k * @sizeOf(f32));
    defer res_fus.deinit();

    var cmd2 = try device.beginCommandBuffer();
    defer cmd2.deinit();
    {
        var enc = try cmd2.beginComputeEncoder();
        defer enc.end();
        // Unfused SwiGLU + W_down + residual
        try ik.encodeLinearHint8Pc(&enc, metal.BufferSlice.whole(&normed_buf), metal.BufferSlice.whole(&wg_b), metal.BufferSlice.whole(&sg_b), null, metal.BufferSlice.whole(&gate_ref), 1, ff, k, seed);
        try ik.encodeLinearHint8Pc(&enc, metal.BufferSlice.whole(&normed_buf), metal.BufferSlice.whole(&wu_b), metal.BufferSlice.whole(&su_b), null, metal.BufferSlice.whole(&up_ref), 1, ff, k, seed);
        enc.memoryBarrier();
        try pk.encodeSiluMul(&enc, metal.BufferSlice.whole(&gate_ref), metal.BufferSlice.whole(&up_ref), metal.BufferSlice.whole(&gate_ref), ff);
        enc.memoryBarrier();
        try ik.encodeLinearHint8Pc(&enc, metal.BufferSlice.whole(&gate_ref), metal.BufferSlice.whole(&wd_b), metal.BufferSlice.whole(&sd_b), null, metal.BufferSlice.whole(&down_ref), 1, k, ff, seed);
        enc.memoryBarrier();
        try pk.encodeResidualAdd(&enc, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&down_ref), metal.BufferSlice.whole(&res_ref), k);
        enc.memoryBarrier();
        // Fused SwiGLU + rotate + W_down add residual
        try ik.encodeGemvHint8PcPreRotatedSwiGlu(&enc, metal.BufferSlice.whole(&xrot_buf), metal.BufferSlice.whole(&wg_b), metal.BufferSlice.whole(&sg_b), metal.BufferSlice.whole(&wu_b), metal.BufferSlice.whole(&su_b), metal.BufferSlice.whole(&swi_fus), 1, ff, k);
        enc.memoryBarrier();
        try ik.encodeRotateHint8B256(&enc, metal.BufferSlice.whole(&swi_fus), metal.BufferSlice.whole(&rot_ff), 1, ff, seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, metal.BufferSlice.whole(&rot_ff), metal.BufferSlice.whole(&wd_b), metal.BufferSlice.whole(&sd_b), null, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&res_fus), 1, k, ff);
    }
    _ = try cmd2.commitAndWait(null, "awsp_p3_g4b_swiglu_res_parity");

    var swi_diff: f32 = 0.0;
    var swi_max: f32 = 1.0;
    for (try gate_ref.asSliceConst(f32), try swi_fus.asSliceConst(f32)) |a, b| {
        swi_diff = @max(swi_diff, @abs(a - b));
        swi_max = @max(swi_max, @abs(a));
    }
    var res_diff: f32 = 0.0;
    var res_max: f32 = 1.0;
    const rr = try res_ref.asSliceConst(f32);
    const rf = try res_fus.asSliceConst(f32);
    for (rr, rf) |a, b| {
        res_diff = @max(res_diff, @abs(a - b));
        res_max = @max(res_max, @abs(a));
    }
    try testing.expect(swi_diff / swi_max < 1e-5);
    try testing.expect(res_diff / res_max < 1e-5);
}

test "AWSP-P3-128K: decoupled checkpoint max_seq_len validation, 128K halo unpack, and tiled SWA prefill exact parity" {
    const allocator = testing.allocator;
    const metal = refract.metal;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var pk = try metal.PhotonKernelLib.init(&device);
    defer pk.deinit();

    // 1. Verify causal recall eligibility and kv_ring_unpack_halo_f32 at 128K positions (131072).
    const pos_128k: usize = 131071;
    const b_sz: usize = 16;
    const w_swa: usize = 128;
    const elig_128k = photon.ops.eligibleRecallBlockCount(pos_128k / b_sz, b_sz, w_swa);
    try testing.expect(elig_128k > 8000);
    // Strict disjointness: last eligible token must be strictly before local SWA start (pos - W).
    try testing.expect(elig_128k * b_sz <= pos_128k - w_swa);

    // Verify kv_ring_unpack_halo_f32 wraps cleanly at pos = 131072 - 128 with ring_cap = 129.
    {
        const n_kv_heads: usize = 2;
        const head_dim: usize = 64;
        const kv_dim = n_kv_heads * head_dim;
        const ring_cap: usize = w_swa + 1;
        const start_pos: usize = 131072 - w_swa;

        const k_ring_h = try allocator.alloc(f32, ring_cap * kv_dim);
        defer allocator.free(k_ring_h);
        const v_ring_h = try allocator.alloc(f32, ring_cap * kv_dim);
        defer allocator.free(v_ring_h);
        for (0..ring_cap) |slot| {
            for (0..kv_dim) |e| {
                k_ring_h[slot * kv_dim + e] = @as(f32, @floatFromInt(slot * 1000 + e)) * 0.001;
                v_ring_h[slot * kv_dim + e] = -@as(f32, @floatFromInt(slot * 1000 + e)) * 0.001;
            }
        }
        var k_ring_b = try device.allocShared(k_ring_h.len * @sizeOf(f32));
        defer k_ring_b.deinit();
        try k_ring_b.writeSlice(f32, k_ring_h);
        var v_ring_b = try device.allocShared(v_ring_h.len * @sizeOf(f32));
        defer v_ring_b.deinit();
        try v_ring_b.writeSlice(f32, v_ring_h);
        var k_out_b = try device.allocShared(w_swa * kv_dim * @sizeOf(f32));
        defer k_out_b.deinit();
        var v_out_b = try device.allocShared(w_swa * kv_dim * @sizeOf(f32));
        defer v_out_b.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try pk.encodeKvRingUnpackHalo(
                &enc,
                metal.BufferSlice.whole(&k_ring_b),
                metal.BufferSlice.whole(&v_ring_b),
                metal.BufferSlice.whole(&k_out_b),
                metal.BufferSlice.whole(&v_out_b),
                w_swa,
                n_kv_heads,
                head_dim,
                start_pos,
                ring_cap,
            );
        }
        _ = try cmd.commitAndWait(null, "awsp_p3_128k_halo_unpack");

        const ko = try k_out_b.asSliceConst(f32);
        const vo = try v_out_b.asSliceConst(f32);
        for (0..w_swa) |s| {
            const slot = (start_pos + s) % ring_cap;
            for (0..kv_dim) |e| {
                try testing.expectEqual(k_ring_h[slot * kv_dim + e], ko[s * kv_dim + e]);
                try testing.expectEqual(v_ring_h[slot * kv_dim + e], vo[s * kv_dim + e]);
            }
        }
    }

    // 2. Build tiny heterogeneous 2-level PHOTON model (GDN + full-attn, C1=4, C2=4, W=16)
    //    and test: (a) decoupled checkpoint_max_seq_len enforcement & backward compatibility,
    //    (b) tiled SWA prefill across the 2048-token tile boundary matches exact step-by-step decode!
    var rng = reference.DeterministicRng.init(2026_1280);
    const mask_l0 = photon.PhotonConfig.periodicGdnMask(2, 2); // [GDN, Full]
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 1, 1 }, .{
        .vocab_size = 32,
        .d_0_enc = 4,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 2, 2 },
        .dec_layers = &.{ 2, 2 },
        .local_swa_window = 16,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .sparse_recall_top_k = 2,
        .has_qk_norm = true,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask_l0, mask_l0 },
        .dec_gdn_mask = &.{ mask_l0, mask_l0 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 4,
        .linear_value_head_dim = 4,
        .linear_conv_kernel_dim = 4,
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    defer pw.deinit();
    pw.is_synthetic_fixture = true;
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    }
    for (pw.levels) |*lv| {
        switch (lv.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                for (try cw.proj_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            },
            else => {},
        }
        for (try lv.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
        for (try lv.converter.bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
        for ([_]*photon.TransformerStackWeights{ &lv.encoder, &lv.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                if (layer.layer_kind == .linear_attention) {
                    const g = &layer.gdn.?;
                    for (try g.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
                    for (try g.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
                    for (try g.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    @memset(try g.norm_weight.asSliceMut(f32), 1.0);
                    for (try g.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                } else {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    @memset(try layer.q_norm.?.asSliceMut(f32), 1.0);
                    @memset(try layer.k_norm.?.asSliceMut(f32), 1.0);
                }
            }
        }
    }

    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{});
    defer gpu_w.deinit();

    // (a) Decoupled checkpoint_max_seq_len enforcement + legacy compatibility.
    gpu_w.checkpoint_max_seq_len = 4096;
    try testing.expectError(
        error.ContextLengthExceeded,
        metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 4097,
        }),
    );

    gpu_w.checkpoint_max_seq_len = 262144;
    {
        var small_sess = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
        });
        defer small_sess.deinit();
        // Allocated strictly for requested 256 tokens (64 level-1 slots), NOT checkpoint 262144!
        try testing.expectEqual(@as(usize, 64), small_sess.enc_kv[0].capacity);
        try testing.expectEqual(@as(usize, 16), small_sess.enc_kv[1].capacity);
    }

    // Legacy checkpoint (max_seq_len == 0) remains backward compatible.
    gpu_w.checkpoint_max_seq_len = 0;

    // (b) Tiled SWA prefill across the 2048-token tile boundary (prompt=2085, r_counts[0]=1)
    //     MUST match single-tile prefill(2048) + 37 stepForcedToken calls within FP32 tolerance!
    const total_len: usize = 2093;
    const prompt_tiled_len: usize = 2085; // crosses 2048 boundary AND has r_counts[0] == 1!
    const prompt_base_len: usize = 2048;
    const seq = try allocator.alloc(u32, total_len);
    defer allocator.free(seq);
    for (0..total_len) |i| seq[i] = @intCast((i * 7 + 3) % pcfg.vocab_size);

    var sess_tiled = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 4096,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 0,
        .one_softmax_bg_mode = .none,
    });
    defer sess_tiled.deinit();

    var sess_ref = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 4096,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 0,
        .one_softmax_bg_mode = .none,
    });
    defer sess_ref.deinit();

    try sess_tiled.prefill(seq[0..prompt_tiled_len]);
    try sess_ref.prefill(seq[0..prompt_base_len]);
    for (prompt_base_len..prompt_tiled_len) |t| {
        _ = try sess_ref.stepForcedToken(seq[t]);
    }

    const prefill_err = awsp.computeTensorErrorsF32(sess_ref.last_logits, sess_tiled.last_logits);
    try testing.expect(prefill_err.max_abs_err < 1e-3);

    // Step 8 more tokens after the tiled prefill and assert continuing decode parity!
    for (prompt_tiled_len..total_len) |t| {
        _ = try sess_tiled.stepForcedToken(seq[t]);
        _ = try sess_ref.stepForcedToken(seq[t]);
        const step_err = awsp.computeTensorErrorsF32(sess_ref.last_logits, sess_tiled.last_logits);
        try testing.expect(step_err.max_abs_err < 1e-3);
    }
}

test "AWSP-P4-G0a: Metal lifecycle/leak regression (create->prefill->decode->reset->deinit, large->small, pool drain, repeated capture/solve)" {
    const allocator = testing.allocator;
    const metal = refract.metal;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var pk = try metal.PhotonKernelLib.init(&device);
    defer pk.deinit();

    // Build tiny heterogeneous 2-level PHOTON model (GDN + full-attn, C1=4, C2=4, W=16, K=2, bg=mean).
    var rng = reference.DeterministicRng.init(2026_0400);
    const mask_l0 = photon.PhotonConfig.periodicGdnMask(2, 2);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 1, 1 }, .{
        .vocab_size = 32,
        .d_0_enc = 4,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 2, 2 },
        .dec_layers = &.{ 2, 2 },
        .local_swa_window = 16,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .sparse_recall_top_k = 2,
        .has_qk_norm = true,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask_l0, mask_l0 },
        .dec_gdn_mask = &.{ mask_l0, mask_l0 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 4,
        .linear_value_head_dim = 4,
        .linear_conv_kernel_dim = 4,
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    defer pw.deinit();
    pw.is_synthetic_fixture = true;
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
    }
    for (pw.levels) |*lv| {
        switch (lv.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                for (try cw.proj_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            },
            else => {},
        }
        for (try lv.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
        for (try lv.converter.bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
        for ([_]*photon.TransformerStackWeights{ &lv.encoder, &lv.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                if (layer.layer_kind == .linear_attention) {
                    const g = &layer.gdn.?;
                    for (try g.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try g.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
                    for (try g.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
                    for (try g.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    @memset(try g.norm_weight.asSliceMut(f32), 1.0);
                    for (try g.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                } else {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    @memset(try layer.q_norm.?.asSliceMut(f32), 1.0);
                    @memset(try layer.k_norm.?.asSliceMut(f32), 1.0);
                }
            }
        }
    }

    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{});
    defer gpu_w.deinit();

    // Error-path LIFO autoreleasepool safety check.
    {
        const err_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(err_pool);
        gpu_w.checkpoint_max_seq_len = 256;
        try testing.expectError(
            error.ContextLengthExceeded,
            metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
                .mode = .rec_gen,
                .max_context_tokens = 512,
            }),
        );
        gpu_w.checkpoint_max_seq_len = 0;
    }

    const base_live_bufs = device.accounting.live_buffer_count;
    const base_tracked_bytes = device.accounting.totalAllocatedBytes();

    var prompt_large: [131]u32 = undefined; // non-aligned to B=16 and C1=4 (131 % 4 == 3)
    var prompt_small: [17]u32 = undefined; // partial chunk (17 % 4 == 1)
    for (&prompt_large, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % pcfg.vocab_size);
    for (&prompt_small, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % pcfg.vocab_size);

    const ref_small_logits = try allocator.alloc(f32, pcfg.vocab_size);
    defer allocator.free(ref_small_logits);
    const ref_large_logits = try allocator.alloc(f32, pcfg.vocab_size);
    defer allocator.free(ref_large_logits);

    var post_cycle1_drv: u64 = 0;
    var post_cycle4_drv: u64 = 0;

    // 1. Repeated create -> prefill(large) -> decode -> reset via prefill(small) -> decode -> deinit cycles.
    for (0..4) |cycle| {
        {
            const cyc_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(cyc_pool);

            var sess = try metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .sampling = .{ .mode = .greedy },
                .sparse_recall_top_k_override = 2,
                .sparse_router_mode = .mean_key_q,
                .router_refresh_interval = 4,
                .one_softmax_bg_mode = .mean,
            });
            defer sess.deinit();

            // Large non-aligned prompt + 9 decode steps (crosses two C1=4 boundaries)
            try sess.prefill(&prompt_large);
            for (0..9) |s| {
                _ = try sess.stepForcedToken(@intCast((s * 3 + 7) % pcfg.vocab_size));
            }
            const lg_large = try sess.nextLogits();
            if (cycle == 0) {
                @memcpy(ref_large_logits, lg_large);
            } else {
                const err = awsp.computeTensorErrorsF32(ref_large_logits, lg_large);
                try testing.expect(err.max_abs_err < 1e-5);
            }

            // Large -> small reset on the same session: must have zero stale state!
            try sess.prefill(&prompt_small);
            for (0..5) |s| {
                _ = try sess.stepForcedToken(@intCast((s * 7 + 2) % pcfg.vocab_size));
            }
            const lg_small = try sess.nextLogits();
            if (cycle == 0) {
                @memcpy(ref_small_logits, lg_small);
            } else {
                const err = awsp.computeTensorErrorsF32(ref_small_logits, lg_small);
                try testing.expect(err.max_abs_err < 1e-5);
            }
        }

        // After session deinit + pool pop, tracked buffer counts & bytes must return exactly to baseline.
        try testing.expectEqual(base_live_bufs, device.accounting.live_buffer_count);
        try testing.expectEqual(base_tracked_bytes, device.accounting.totalAllocatedBytes());
        const drv_now = device.driverCurrentAllocatedBytes();
        if (cycle == 1) post_cycle1_drv = drv_now;
        if (cycle == 3) post_cycle4_drv = drv_now;
    }

    // Driver steady-state memory must stabilize across repeated cycles (no monotonic leak).
    try testing.expect(post_cycle4_drv <= post_cycle1_drv + 4 * 1024 * 1024);

    // 2. Repeated activation-capture + prior-centered ridge solve cycles under scoped pools.
    const n_tr: usize = 64;
    const n_va: usize = 16;
    const d_ff: usize = 32;
    const d_m: usize = 16;
    const phi_tr = try allocator.alloc(f32, n_tr * d_ff);
    defer allocator.free(phi_tr);
    const h_pre_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(h_pre_tr);
    const y_tr = try allocator.alloc(f32, n_tr * d_m);
    defer allocator.free(y_tr);
    const phi_va = try allocator.alloc(f32, n_va * d_ff);
    defer allocator.free(phi_va);
    const h_pre_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(h_pre_va);
    const y_va = try allocator.alloc(f32, n_va * d_m);
    defer allocator.free(y_va);
    const w0 = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w0);
    const w_out = try allocator.alloc(f32, d_m * d_ff);
    defer allocator.free(w_out);

    for (phi_tr) |*v| v.* = rng.nextNormal(0.5);
    for (h_pre_tr) |*v| v.* = rng.nextNormal(0.5);
    for (y_tr) |*v| v.* = rng.nextNormal(0.5);
    for (phi_va) |*v| v.* = rng.nextNormal(0.5);
    for (h_pre_va) |*v| v.* = rng.nextNormal(0.5);
    for (y_va) |*v| v.* = rng.nextNormal(0.5);
    for (w0) |*v| v.* = rng.nextNormal(0.1);

    const lam_grid = [_]f64{ 0.1, 1.0, 10.0 };
    var ref_comm_after: f64 = 0.0;
    for (0..4) |c| {
        const solve_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(solve_pool);

        const fit = try refract.conversion.block_compile.fitWDownDualRidgeFastEx(
            allocator,
            phi_tr,
            h_pre_tr,
            y_tr,
            phi_va,
            h_pre_va,
            y_va,
            w0,
            n_tr,
            n_va,
            d_ff,
            d_m,
            &lam_grid,
            true,
            w_out,
            null,
            null,
        );
        if (c == 0) {
            ref_comm_after = fit.comm_val_after;
        } else {
            try testing.expectApproxEqAbs(ref_comm_after, fit.comm_val_after, 1e-12);
        }
    }
    try testing.expectEqual(base_live_bufs, device.accounting.live_buffer_count);
    try testing.expectEqual(base_tracked_bytes, device.accounting.totalAllocatedBytes());
}

test "AWSP-P4-G0: deterministic group partitioning, exact+URL+MinHash near-dup rejection, and fail-closed manifest guard" {
    const allocator = testing.allocator;
    const p4c = refract.conversion.phase4_corpus;

    // 1. Deterministic group-based partitioning (consistent per group, balanced ~65/18/17)
    var counts: [3]usize = @splat(0);
    for (0..1000) |gi| {
        var gbuf: [64]u8 = undefined;
        const gid = try std.fmt.bufPrint(&gbuf, "org/repo-{d}", .{gi});
        const p1 = p4c.assignPartition(.code, gid);
        const p2 = p4c.assignPartition(.code, gid);
        try testing.expectEqual(p1, p2);
        counts[@intFromEnum(p1)] += 1;
    }
    try testing.expect(counts[0] > 550 and counts[0] < 750);
    try testing.expect(counts[1] > 120 and counts[1] < 240);
    try testing.expect(counts[2] > 110 and counts[2] < 230);

    // 2. Exact hash, canonical URL, and MinHash 5-token shingle near-duplicate rejection
    var idx = p4c.MinHashIndex.init(allocator);
    defer idx.deinit();

    var toks_a: [64]u32 = undefined;
    var toks_near: [64]u32 = undefined;
    var toks_b: [64]u32 = undefined;
    for (0..64) |i| {
        toks_a[i] = @intCast(100 + i * 3);
        toks_near[i] = toks_a[i];
        toks_b[i] = @intCast(5000 + i * 17);
    }
    toks_near[30] = 99999; // tiny 1-token edit -> high shingle Jaccard!

    const h_a = p4c.normalizeTextHash("Hello   World\nThis is document A.");
    const h_a_ws = p4c.normalizeTextHash("hello world this is document a.");
    const h_near = p4c.normalizeTextHash("Hello World This is document A edited.");
    const h_b = p4c.normalizeTextHash("Completely unrelated document B with different text.");

    const u_a = p4c.canonicalUrlHash("https://www.Example.COM/doc/1/?utm_source=x#top");
    const u_a_dup = p4c.canonicalUrlHash("http://example.com/doc/1");
    try testing.expect(u_a != null and u_a_dup != null);
    try testing.expectEqualSlices(u8, &u_a.?, &u_a_dup.?);

    // First insert accepted
    try testing.expect(!(try idx.checkAndInsert(h_a, u_a, &toks_a, 0.65)));
    // Whitespace/case exact duplicate rejected
    try testing.expect(try idx.checkAndInsert(h_a_ws, null, &toks_b, 0.65));
    // Canonical URL duplicate rejected even with different text/tokens
    try testing.expect(try idx.checkAndInsert(h_b, u_a_dup, &toks_b, 0.65));
    // Near-duplicate MinHash shingle rejected even with new text hash & no URL
    try testing.expect(try idx.checkAndInsert(h_near, null, &toks_near, 0.65));
    // Truly distinct document accepted
    try testing.expect(!(try idx.checkAndInsert(h_b, null, &toks_b, 0.65)));
}

test "AWSP-P4-G1: Streaming primal vs dual exact numerical parity, weighted & rank-deficient solves, supervised subspace, and memory planner" {
    const allocator = testing.allocator;
    const p4s = refract.conversion.phase4_solver;
    const bc = refract.conversion.block_compile;

    var rng = reference.DeterministicRng.init(2026_0401);
    const n_tr: usize = 96;
    const n_va: usize = 32;
    const f: usize = 48;
    const d: usize = 24;

    const phi_tr = try allocator.alloc(f32, n_tr * f);
    defer allocator.free(phi_tr);
    const h_pre_tr = try allocator.alloc(f32, n_tr * d);
    defer allocator.free(h_pre_tr);
    const y_tr = try allocator.alloc(f32, n_tr * d);
    defer allocator.free(y_tr);
    const phi_va = try allocator.alloc(f32, n_va * f);
    defer allocator.free(phi_va);
    const h_pre_va = try allocator.alloc(f32, n_va * d);
    defer allocator.free(h_pre_va);
    const y_va = try allocator.alloc(f32, n_va * d);
    defer allocator.free(y_va);
    const w0 = try allocator.alloc(f32, d * f);
    defer allocator.free(w0);
    const w_true_delta = try allocator.alloc(f32, d * f);
    defer allocator.free(w_true_delta);

    for (phi_tr) |*v| v.* = rng.nextNormal(0.6);
    for (h_pre_tr) |*v| v.* = rng.nextNormal(0.4);
    for (phi_va) |*v| v.* = rng.nextNormal(0.6);
    for (h_pre_va) |*v| v.* = rng.nextNormal(0.4);
    for (w0) |*v| v.* = rng.nextNormal(0.15);
    for (w_true_delta) |*v| v.* = rng.nextNormal(0.08);

    // Synthesize ground-truth linear + small noise targets so ridge genuinely improves validation MSE!
    const w_tot = try allocator.alloc(f32, d * f);
    defer allocator.free(w_tot);
    for (0..d * f) |i| w_tot[i] = w0[i] + w_true_delta[i];
    refract.conversion.teacher.linearForwardParallel(phi_tr, w_tot, null, n_tr, f, d, y_tr, 2);
    refract.conversion.teacher.linearForwardParallel(phi_va, w_tot, null, n_va, f, d, y_va, 2);
    for (0..n_tr * d) |i| y_tr[i] += h_pre_tr[i] + rng.nextNormal(0.05);
    for (0..n_va * d) |i| y_va[i] += h_pre_va[i] + rng.nextNormal(0.05);

    const lam_grid = [_]f64{ 0.1, 1.0, 10.0, 100.0 };
    const w_dual = try allocator.alloc(f32, d * f);
    defer allocator.free(w_dual);
    const w_primal = try allocator.alloc(f32, d * f);
    defer allocator.free(w_primal);

    // 1. Exact Dual vs Streaming Primal parity (uniform lambda AND per-channel lambda!)
    for ([_]bool{ false, true }) |per_ch| {
        const dual_rep = try bc.fitWDownDualRidgeFastEx(
            allocator,
            phi_tr,
            h_pre_tr,
            y_tr,
            phi_va,
            h_pre_va,
            y_va,
            w0,
            n_tr,
            n_va,
            f,
            d,
            &lam_grid,
            per_ch,
            w_dual,
            null,
            null,
        );

        // Stream training in 3 uneven micro-batches (29 + 37 + 30 = 96) and validation in 2 batches (13 + 19 = 32)!
        var acc = try p4s.StreamingPrimalAccumulator.init(allocator, f, d);
        defer acc.deinit();
        const tr_splits = [_]usize{ 0, 29, 66, n_tr };
        for (0..3) |bi| {
            const s = tr_splits[bi];
            const e = tr_splits[bi + 1];
            try acc.addBatch(phi_tr[s * f .. e * f], h_pre_tr[s * d .. e * d], y_tr[s * d .. e * d], w0, null, e - s, false);
        }
        const va_splits = [_]usize{ 0, 13, n_va };
        for (0..2) |bi| {
            const s = va_splits[bi];
            const e = va_splits[bi + 1];
            try acc.addBatch(phi_va[s * f .. e * f], h_pre_va[s * d .. e * d], y_va[s * d .. e * d], w0, null, e - s, true);
        }

        const prim_rep = try acc.solve(w0, &lam_grid, per_ch, w_primal);
        try testing.expect(!dual_rep.kept_prior and !prim_rep.kept_prior);
        try testing.expectApproxEqAbs(dual_rep.comm_val_before, prim_rep.comm_val_before, 1e-6);
        try testing.expectApproxEqAbs(dual_rep.comm_val_after, prim_rep.comm_val_after, 1e-5);

        const err = awsp.computeTensorErrorsF32(w_dual, w_primal);
        try testing.expect(err.max_abs_err < 1e-4);
        try testing.expect(err.rel_l2_err < 1e-4);
    }

    // 2. Weighted + rank-deficient X stability & supervised subspace U^T U = I check
    {
        const phi_sing = try allocator.dupe(f32, phi_tr);
        defer allocator.free(phi_sing);
        // Zero out columns 10..15 and duplicate col 0 into col 1 to make X strictly rank-deficient!
        for (0..n_tr) |r| {
            phi_sing[r * f + 1] = phi_sing[r * f + 0];
            for (10..16) |k| phi_sing[r * f + k] = 0.0;
        }
        const weights = try allocator.alloc(f64, n_tr);
        defer allocator.free(weights);
        for (weights, 0..) |*wv, i| wv.* = if (i % 2 == 0) 1.5 else 0.5;

        var acc_w = try p4s.StreamingPrimalAccumulator.init(allocator, f, d);
        defer acc_w.deinit();
        try acc_w.addBatch(phi_sing, h_pre_tr, y_tr, w0, weights, n_tr, false);
        try acc_w.addBatch(phi_va, h_pre_va, y_va, w0, null, n_va, true);

        const w_sub = try allocator.alloc(f32, d * f);
        defer allocator.free(w_sub);
        const sub_rep = try p4s.solveSubspaceFromPrimalStats(allocator, &acc_w, w0, 16, 2026_0401, &lam_grid, true, w_sub);
        try testing.expect(std.math.isFinite(sub_rep.comm_val_after));
        try testing.expect(sub_rep.comm_val_after < sub_rep.comm_val_before);
        for (w_sub) |v| try testing.expect(std.math.isFinite(v));

        // Verify orthonormality U^T U == I_r
        const u = try p4s.buildSupervisedSubspaceBasis(allocator, acc_w.c_tr, f, d, 12, 2026_0401);
        defer allocator.free(u);
        for (0..12) |a| {
            for (0..12) |b| {
                var dot: f64 = 0.0;
                for (0..f) |k| dot += u[k * 12 + a] * u[k * 12 + b];
                const expected: f64 = if (a == b) 1.0 else 0.0;
                try testing.expectApproxEqAbs(expected, dot, 1e-11);
            }
        }
    }

    // 3. Memory planner check on 27B dimensions (d=5120, f=17408) at N=32,768 and N=131,072
    const plan_32k = p4s.MemoryPlan.estimate(32_768 + 4_096, 1024, 5120, 17408, .primal_exact, 1024, 90 * 1024 * 1024 * 1024);
    try plan_32k.check();
    try testing.expect(plan_32k.total_estimated_bytes < 20 * 1024 * 1024 * 1024);

    const plan_131k = p4s.MemoryPlan.estimate(131_072 + 4_096, 1024, 5120, 17408, .primal_exact, 1024, 90 * 1024 * 1024 * 1024);
    try plan_131k.check();
    try testing.expect(plan_131k.total_estimated_bytes < 25 * 1024 * 1024 * 1024);

    const plan_too_tight = p4s.MemoryPlan.estimate(32_768 + 4_096, 1024, 5120, 17408, .primal_exact, 1024, 1 * 1024 * 1024 * 1024);
    try testing.expectError(error.MemoryBudgetExceeded, plan_too_tight.check());
}

test "AWSP-P4-G3: exact K/V oracle, fixed-trace replay, halo sweep, dense Mode E, and bounded-cap INT8 historical KV store" {
    const allocator = testing.allocator;
    const rt = refract.metal.photon_runtime;

    // 1. Pure-Zig unit checks for CompressedKvBlockIndex (sink pinning, recency ring, eviction & reset)
    {
        var idx = try rt.CompressedKvBlockIndex.init(allocator, 4);
        defer idx.deinit();
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(0));
        try testing.expectEqual(@as(usize, 0), idx.assignSlot(0)); // sink block 0 -> slot 0
        try testing.expectEqual(@as(usize, 1), idx.assignSlot(1));
        try testing.expectEqual(@as(usize, 2), idx.assignSlot(2));
        try testing.expectEqual(@as(usize, 3), idx.assignSlot(3));
        try testing.expectEqual(@as(?u32, 0), idx.lookupSlot(0));
        try testing.expectEqual(@as(?u32, 1), idx.lookupSlot(1));
        // Block 4 evicts block 1 (slot 1), while sink block 0 remains pinned!
        try testing.expectEqual(@as(usize, 1), idx.assignSlot(4));
        try testing.expectEqual(@as(?u32, 0), idx.lookupSlot(0));
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(1));
        try testing.expectEqual(@as(?u32, 1), idx.lookupSlot(4));
        idx.reset();
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(0));
        try testing.expectEqual(@as(?u32, null), idx.lookupSlot(4));
    }

    // 2. Fixed-trace selector must reproduce exact provided valid IDs without extra padding
    {
        var out_sel: [8]u32 = @splat(0);
        const trace = [_]u32{ 5, 1, 99, 1 };
        const n = rt.selectBlocksNonQuery(.fixed_trace, 10, 4, 0, 0, &trace, &out_sel);
        try testing.expectEqual(@as(usize, 2), n);
        try testing.expectEqual(@as(u32, 1), out_sel[0]);
        try testing.expectEqual(@as(u32, 5), out_sel[1]);
    }

    // 3. End-to-end Metal GPU verification on tiny GDN+Full-Attention PHOTON model
    var device = refract.metal.Device.initDefault() catch return;
    defer device.deinit();
    var pk = try refract.metal.PhotonKernelLib.init(&device);
    defer pk.deinit();

    var rng = reference.DeterministicRng.init(2026_0403);
    const mask_l0 = photon.PhotonConfig.periodicGdnMask(2, 2);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ 2, 1 },
        .local_swa_window = 32,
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
    defer pw.deinit();
    pw.is_synthetic_fixture = true;
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    }
    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    var gpu_w = try refract.metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{});
    defer gpu_w.deinit();

    var prompt: [112]u32 = undefined; // 7 meta-blocks of 16 -> elig = 4 blocks outside W=32
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % pcfg.vocab_size);

    // Exact K/V oracle (Mode C with fixed trace [0, 2]) must achieve K_cos == 1.0 & V_cos == 1.0!
    const fixed_ids = [_]u32{ 0, 2 };
    var sess_exact = try refract.metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .fixed_trace,
        .fixed_recall_blocks = &fixed_ids,
        .recall_repr_mode = .exact_kv_oracle,
        .one_softmax_bg_mode = .mean,
    });
    defer sess_exact.deinit();
    try sess_exact.prefill(&prompt);
    const fid_exact = try sess_exact.measureRecallKvFidelityVsExactOracle(allocator);
    try testing.expect(fid_exact.n_layers_measured == 1);
    try testing.expectApproxEqAbs(@as(f64, 1.0), fid_exact.mean_k_cos, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 1.0), fid_exact.mean_v_cos, 1e-6);
    try testing.expect(fid_exact.mean_k_rel_l2 < 1e-6);

    // Deployable `.compressed_kv_int8` on exact same blocks must get >0.999 K/V cosine, 100% cache hits, and 0 lower enc dispatches!
    var sess_ckv = try refract.metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .fixed_trace,
        .fixed_recall_blocks = &fixed_ids,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .one_softmax_bg_mode = .mean,
        .capture_exact_kv_diagnostic = true,
    });
    defer sess_ckv.deinit();
    try sess_ckv.prefill(&prompt);
    const fid_ckv = try sess_ckv.measureRecallKvFidelityVsExactOracle(allocator);
    try testing.expect(fid_ckv.mean_k_cos > 0.999);
    try testing.expect(fid_ckv.mean_v_cos > 0.999);
    try testing.expect(sess_ckv.gpu_stats.compressed_kv_hits >= 2);
    try testing.expectEqual(@as(u64, 0), sess_ckv.gpu_stats.compressed_kv_misses);
    _ = try sess_ckv.stepForcedToken(5);
    try testing.expectEqual(@as(u64, 0), sess_ckv.gpu_stats.lower_encoder_decode_dispatches);

    // Dense Mode E & Extended Halo H=32 must produce finite logits with zero lower-encoder dispatches
    var sess_dense = try refract.metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .dense_exact_kv_oracle,
        .one_softmax_bg_mode = .none,
    });
    defer sess_dense.deinit();
    try sess_dense.prefill(&prompt);
    for (try sess_dense.nextLogits()) |v| try testing.expect(std.math.isFinite(v));

    var sess_halo = try refract.metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .fixed_trace,
        .fixed_recall_blocks = &fixed_ids,
        .recall_repr_mode = .stateless_halo,
        .recall_halo_blocks = 2,
        .one_softmax_bg_mode = .none,
    });
    defer sess_halo.deinit();
    try sess_halo.prefill(&prompt);
    try testing.expect(sess_halo.gpu_stats.recall_replayed_tokens >= 16 + 48); // blk 0 (16) + blk 2 with H=32 (48)
    for (try sess_halo.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
}

test "AWSP-P4-G4: disjoint hierarchical background tree conservation, adaptive top-M, and GPU indexed parity" {
    const allocator = testing.allocator;
    const rt = refract.metal.photon_runtime;

    const meta_size: usize = 16;
    const l1_base: usize = 1024;
    const l2_base: usize = 1024 + 64;
    var node_ids: [1024]u32 = @splat(0);
    var log_ws: [1024]f32 = @splat(0);

    // 1. Exact token conservation across arbitrary partial & full eligible block counts and all tree modes!
    const elig_cases = [_]usize{ 1, 4, 15, 16, 17, 63, 64, 255, 256, 257, 520 };
    const refined = [_]u32{ 0, 17, 256 };
    var scores: [520]f32 = undefined;
    for (&scores, 0..) |*s, i| s.* = @floatFromInt((i * 37) % 100);

    for (elig_cases) |elig| {
        var ref_in_elig: usize = 0;
        for (refined) |rb| if (rb < elig) {
            ref_in_elig += 1;
        };
        const expected_bg_toks = (elig - ref_in_elig) * meta_size;

        for ([_]refract.generation.OneSoftmaxBgMode{ .hier_l1, .hier_l2, .hier_adaptive }) |mode| {
            const fsum = rt.buildDisjointBgFrontier(
                mode,
                elig,
                &refined,
                &scores,
                16,
                l1_base,
                l2_base,
                meta_size,
                0.0,
                &node_ids,
                &log_ws,
            );
            try testing.expectEqual(expected_bg_toks, fsum.covered_tokens);
            // Verify zero duplicate node IDs and exact sum of exp(log_w) == expected_bg_toks!
            var weight_tok_sum: f64 = 0.0;
            for (0..fsum.frontier_len) |i| {
                weight_tok_sum += @exp(@as(f64, log_ws[i]));
                for (i + 1..fsum.frontier_len) |j| {
                    try testing.expect(node_ids[i] != node_ids[j]);
                }
            }
            try testing.expectApproxEqRel(@as(f64, @floatFromInt(expected_bg_toks)), weight_tok_sum, 1e-4);
        }
    }

    // 2. All-refined parity: when every eligible block is refined, frontier must be empty (0 tokens)!
    const all_ref = [_]u32{ 0, 1, 2, 3 };
    const f_empty = rt.buildDisjointBgFrontier(.hier_l2, 4, &all_ref, null, 0, l1_base, l2_base, meta_size, 0.0, &node_ids, &log_ws);
    try testing.expectEqual(@as(usize, 0), f_empty.frontier_len);
    try testing.expectEqual(@as(usize, 0), f_empty.covered_tokens);

    // 3. Verify exact analytical frontier compression at elig=520 (82 nodes vs 517 flat) and 128K (elig=8184 -> ~111 nodes, >70x compression!)
    const f_l2 = rt.buildDisjointBgFrontier(.hier_l2, 520, &refined, null, 0, l1_base, l2_base, meta_size, 0.0, &node_ids, &log_ws);
    try testing.expectEqual(@as(usize, 82), f_l2.frontier_len);
    const f_l2_128k = rt.buildDisjointBgFrontier(.hier_l2, 8184, &refined, null, 0, 8192, 8192 + 512, meta_size, 0.0, &node_ids, &log_ws);
    try testing.expectEqual((8184 - 3) * meta_size, f_l2_128k.covered_tokens);
    try testing.expect(f_l2_128k.frontier_len < 150);

    // 4. End-to-end Metal GPU parity: when elig < 16 (no L1 parent yet), `.hier_l1` and flat `.mean` must be IDENTICAL!
    var device = refract.metal.Device.initDefault() catch return;
    defer device.deinit();
    var pk = try refract.metal.PhotonKernelLib.init(&device);
    defer pk.deinit();

    var rng = reference.DeterministicRng.init(2026_0404);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ 2, 1 },
        .local_swa_window = 32,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
    });
    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    defer pw.deinit();
    pw.is_synthetic_fixture = true;
    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    }
    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            }
        }
    }
    var gpu_w = try refract.metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{});
    defer gpu_w.deinit();

    // Short prompt (elig = 4 < 16): `.hier_l1` has only L0 leaves, so logits MUST match flat `.mean` to < 1e-5!
    var prompt_short: [112]u32 = undefined;
    for (&prompt_short, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % pcfg.vocab_size);
    var sess_flat = try refract.metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 1024,
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .mean_key_q,
        .one_softmax_bg_mode = .mean,
    });
    defer sess_flat.deinit();
    var sess_h1 = try refract.metal.MetalSession.init(allocator, &device, &pk, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 1024,
        .sparse_recall_top_k_override = 2,
        .sparse_router_mode = .mean_key_q,
        .one_softmax_bg_mode = .hier_l1,
    });
    defer sess_h1.deinit();
    try sess_flat.prefill(&prompt_short);
    try sess_h1.prefill(&prompt_short);
    const err_short = awsp.computeTensorErrorsF32(try sess_flat.nextLogits(), try sess_h1.nextLogits());
    try testing.expect(err_short.max_abs_err < 1e-5);

    // Longer prompt (864 toks -> elig = 51 >= 48, three full L1 groups): by pigeonhole with K=2, >=1 L1 group collapses!
    var prompt_long: [864]u32 = undefined;
    for (&prompt_long, 0..) |*t, i| t.* = @intCast((i * 11 + 2) % pcfg.vocab_size);
    try sess_flat.prefill(&prompt_long);
    try sess_h1.prefill(&prompt_long);
    const flat_chunks = sess_flat.gpu_stats.one_softmax_bg_chunks_attended;
    const h1_chunks = sess_h1.gpu_stats.one_softmax_bg_chunks_attended;
    try testing.expect(h1_chunks < flat_chunks);
    for (try sess_h1.nextLogits()) |v| try testing.expect(std.math.isFinite(v));
}
