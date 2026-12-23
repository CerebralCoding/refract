const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const metal = refract.metal;
const generation = refract.generation;
const reference = refract.reference;
const conversion = refract.conversion;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

test "WSP-1: Asymmetric stacks (enc=[1,2], dec=[3,1]) + NoPE mask + Nyquist stride RoPE RFRT v1 round-trip & CPU-vs-Metal RecGen/i8-nax16/kv-i8/batched_nax parity (0 leaks)" {
    const allocator = testing.allocator;

    var cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 48,
        .d_0_enc = 16,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 3,
        .rope_theta = 10000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .rmsnorm_linear,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .use_stride_rope = true,
    });
    cfg.enc_layers[0] = 1;
    cfg.enc_layers[1] = 2;
    cfg.dec_layers[0] = 3;
    cfg.dec_layers[1] = 1;
    cfg.enc_nope_mask[0] = 0;
    cfg.enc_nope_mask[1] = 0b10; // enc[2] layer 1 is NoPE
    cfg.dec_nope_mask[0] = 0b010; // dec[1] layer 1 is NoPE
    cfg.dec_nope_mask[1] = 0b1; // dec[2] layer 0 is NoPE
    try cfg.validate();

    try testing.expect(!cfg.isUniformLayers());
    try testing.expect(cfg.hasAnyNopeMask());
    try testing.expect(cfg.encLayerUsesRope(1, 0));
    try testing.expect(!cfg.encLayerUsesRope(1, 1));
    try testing.expect(cfg.decLayerUsesRope(0, 0));
    try testing.expect(!cfg.decLayerUsesRope(0, 1));
    try testing.expect(cfg.decLayerUsesRope(0, 2));
    try testing.expect(!cfg.decLayerUsesRope(1, 0));

    var weights = try reference.initSyntheticWeights(allocator, cfg, 45001);
    defer weights.deinit();

    // 1. RFRT FORMAT_VERSION == 1 round-trip preserving asymmetric layers, NoPE masks, and stride RoPE!
    const bytes = try generation.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 45001,
        .max_seq_len = 128,
    });
    defer allocator.free(bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();
    try testing.expectEqual(@as(u32, 1), reader.formatVersion());
    try testing.expect((reader.flags() & model.FLAG_HAS_NOPE_MASK) != 0);
    try testing.expect((reader.flags() & model.FLAG_HAS_STRIDE_ROPE) != 0);
    try testing.expectEqual(@as(u32, 1), reader.meta().levels[0].enc_layers);
    try testing.expectEqual(@as(u32, 3), reader.meta().levels[0].dec_layers);
    try testing.expectEqual(@as(u32, 2), reader.meta().levels[1].enc_layers);
    try testing.expectEqual(@as(u32, 1), reader.meta().levels[1].dec_layers);
    try testing.expectEqual(@as(u64, 0b10), reader.meta().levels[1].enc_nope_mask);
    try testing.expectEqual(@as(u64, 0b010), reader.meta().levels[0].dec_nope_mask);
    try testing.expectEqual(@as(u64, 0b1), reader.meta().levels[1].dec_nope_mask);
    try testing.expect(reader.meta().use_stride_rope);

    var reloaded_box = try generation.loadWeightsFromReader(allocator, &reader);
    defer reloaded_box.deinit();
    const reloaded = &reloaded_box.weights;
    try testing.expectEqual(cfg.encLayersAt(0), reloaded.config.encLayersAt(0));
    try testing.expectEqual(cfg.encLayersAt(1), reloaded.config.encLayersAt(1));
    try testing.expectEqual(cfg.decLayersAt(0), reloaded.config.decLayersAt(0));
    try testing.expectEqual(cfg.decLayersAt(1), reloaded.config.decLayersAt(1));
    try testing.expectEqual(cfg.enc_nope_mask[1], reloaded.config.enc_nope_mask[1]);
    try testing.expectEqual(cfg.dec_nope_mask[0], reloaded.config.dec_nope_mask[0]);
    try testing.expectEqual(cfg.use_stride_rope, reloaded.config.use_stride_rope);

    // 2. CPU vs Metal RecGen parity (29 tokens > W=16 so sparse recall K=2 + halo is active!)
    var prompt: [29]u32 = undefined;
    for (0..prompt.len) |i| prompt[i] = @intCast((i * 11 + 3) % cfg.vocab_size);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const sess_cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        };

        var cpu_rw = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, reloaded);
        defer cpu_rw.deinit();
        var cpu_sess = try generation.GenerationSession.initWithRecGenWeights(allocator, &cpu_rw, sess_cfg);
        defer cpu_sess.deinit();

        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, reloaded, .{ .precision = .f32 });
        defer gpu_w.deinit();
        var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, sess_cfg);
        defer gpu_sess.deinit();

        try generation.runPrefill(&cpu_sess, &prompt);
        try gpu_sess.prefill(&prompt);
        try testing.expect(maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits()) <= 1e-4);

        _ = cpu_sess.releaseLowerEncodersAndWeights();
        const gpu_rel = gpu_sess.releaseLowerEncodersAndWeights(&gpu_w);
        try testing.expect(gpu_rel.totalAllocatedBytesReleased() > 0);

        var cpu_gen = try generation.generate(allocator, &cpu_sess, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
        defer cpu_gen.deinit();
        var gpu_gen = try gpu_sess.generate(allocator, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
        defer gpu_gen.deinit();

        try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
        try testing.expect(maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?) <= 1e-4);
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);

        // 3. Live i8-nax16 + kv-i8 decode on asymmetric NoPE + stride-RoPE model
        var gpu_w_i8 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, reloaded, .{ .precision = .i8_row_f16 });
        defer gpu_w_i8.deinit();
        var gpu_sess_i8 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &gpu_w_i8, sess_cfg, .i8);
        defer gpu_sess_i8.deinit();
        try gpu_sess_i8.prefill(&prompt);
        _ = gpu_sess_i8.releaseLowerEncodersAndWeights(&gpu_w_i8);
        var gen_i8 = try gpu_sess_i8.generate(allocator, .{ .max_new_tokens = 10, .capture_pre_sample_logits = true });
        defer gen_i8.deinit();
        try testing.expectEqual(@as(usize, 10), gen_i8.tokens.len);
        for (gen_i8.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(u64, 0), gpu_sess_i8.gpu_stats.lower_encoder_decode_dispatches);

        // 4. Batched NAX executor (`B=2`) parity against single-sequence `MetalSession`
        var gpu_w_b = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, reloaded, .{ .precision = .f32 });
        defer gpu_w_b.deinit();
        var s0 = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w_b, sess_cfg);
        defer s0.deinit();
        var s1 = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w_b, sess_cfg);
        defer s1.deinit();
        try s0.prefill(&prompt);
        try s1.prefill(&prompt);

        var batch_exec = try metal.MetalBatchedRecGenExecutor.init(allocator, &device, &kernels, null, &gpu_w_b, 2);
        defer batch_exec.deinit();
        var sessions = [_]*metal.MetalSession{ &s0, &s1 };
        var emitted: [2 * 6]u32 = undefined;
        var done_steps: usize = 0;
        while (done_steps < 6) {
            const burst = try batch_exec.executeFusedGreedyBurst(null, &sessions, 6 - done_steps, emitted[done_steps * 2 ..]);
            try testing.expect(burst.steps >= 1);
            done_steps += burst.steps;
        }
        for (0..6) |st| {
            try testing.expectEqual(cpu_gen.tokens[st], emitted[st * 2 + 0]);
            try testing.expectEqual(cpu_gen.tokens[st], emitted[st * 2 + 1]);
        }
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "WSP-2: Prior-Centered Woodbury Dual Ridge exactness (<= 1e-6 vs primal), Weighted SVD enc_embed, and Zero-Shock BOS-Sink Theorem" {
    const allocator = testing.allocator;

    // 1. Prior-Centered Woodbury Dual Ridge vs Primal exactness (n_samples < in_dim!)
    {
        const n_samples: usize = 24;
        const in_dim: usize = 64;
        const out_dim: usize = 16;
        var rng = reference.DeterministicRng.init(45002);

        const x = try allocator.alloc(f32, n_samples * in_dim);
        defer allocator.free(x);
        const y = try allocator.alloc(f32, n_samples * out_dim);
        defer allocator.free(y);
        const w0 = try allocator.alloc(f32, out_dim * in_dim);
        defer allocator.free(w0);

        for (x) |*v| v.* = rng.nextNormal(1.0);
        for (w0) |*v| v.* = rng.nextNormal(0.25);
        for (0..n_samples) |n| {
            for (0..out_dim) |q| {
                var acc: f32 = 0.5;
                for (0..in_dim) |i| acc += x[n * in_dim + i] * (w0[q * in_dim + i] + 0.1 * @as(f32, @floatFromInt((q + i) % 5)));
                y[n * out_dim + q] = acc + rng.nextNormal(0.05);
            }
        }

        const w_dual = try allocator.alloc(f32, out_dim * in_dim);
        defer allocator.free(w_dual);
        const b_dual = try allocator.alloc(f32, out_dim);
        defer allocator.free(b_dual);
        const w_primal = try allocator.alloc(f32, out_dim * in_dim);
        defer allocator.free(w_primal);
        const b_primal = try allocator.alloc(f32, out_dim);
        defer allocator.free(b_primal);

        const m_dual = try conversion.wsp.solvePriorCenteredRidgeExplicitLambda(allocator, x, y, w0, n_samples, in_dim, out_dim, 0.25, .dual, w_dual, b_dual);
        const m_primal = try conversion.wsp.solvePriorCenteredRidgeExplicitLambda(allocator, x, y, w0, n_samples, in_dim, out_dim, 0.25, .primal, w_primal, b_primal);

        try testing.expect(maxAbsDiff(w_dual, w_primal) <= 1e-6);
        try testing.expect(maxAbsDiff(b_dual, b_primal) <= 1e-6);
        try testing.expect(@abs(m_dual.mse_after - m_primal.mse_after) <= 1e-10);
        try testing.expect(m_dual.mse_after < m_dual.mse_before_centered * 0.1);
    }

    // 2. Frequency + Layer-0 Sensitivity Weighted SVD `enc_embed`
    {
        const vocab: usize = 64;
        const d: usize = 32;
        const d0: usize = 8;
        var rng = reference.DeterministicRng.init(45003);
        const emb = try allocator.alloc(f32, vocab * d);
        defer allocator.free(emb);
        for (emb) |*v| v.* = rng.nextNormal(0.5);
        const tok_w = try allocator.alloc(f32, vocab);
        defer allocator.free(tok_w);
        for (tok_w, 0..) |*w, i| w.* = if (i < 8) 50.0 else 0.1;
        const sens = try allocator.alloc(f32, d);
        defer allocator.free(sens);
        for (sens, 0..) |*s, j| s.* = if (j < 8) 3.0 else 0.5;

        const enc_emb = try allocator.alloc(f32, vocab * d0);
        defer allocator.free(enc_emb);
        try conversion.wsp.initEncEmbedWeightedSvd(allocator, emb, vocab, d, d0, tok_w, sens, enc_emb, 12, &rng, 2);

        var t_sq: f64 = 0.0;
        for (emb) |v| t_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        var e_sq: f64 = 0.0;
        for (enc_emb) |v| {
            try testing.expect(std.math.isFinite(v));
            e_sq += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        }
        const t_rms = @sqrt(t_sq / @as(f64, @floatFromInt(emb.len)));
        const e_rms = @sqrt(e_sq / @as(f64, @floatFromInt(enc_emb.len)));
        try testing.expect(@abs(t_rms - e_rms) <= 1e-4);
    }

    // 3. Exact Zero-Shock Theorem: `full-dec1` + BOS-sink `conv[1]` + `K=0` matches dense teacher
    //    logits to <= 1e-4 across T <= W with ZERO training!
    {
        var t_cfg = conversion.teacher.TeacherConfig{
            .vocab_size = 48,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 4,
            .max_position_embeddings = 128,
            .rope_theta = 10000.0,
            .norm_eps = 1e-5,
            .tie_word_embeddings = false,
            .no_rope_layer_interval = 4, // Layer 3 is NoPE!
        };
        t_cfg.use_rope_layer[3] = false;
        try testing.expect(!t_cfg.layerUsesRope(3));

        var tw = try conversion.teacher.TeacherWeights.allocZeroed(allocator, t_cfg);
        defer tw.deinit();
        var rng = reference.DeterministicRng.init(45004);
        for (try tw.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
        for (try tw.lm_head.?.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
        @memset(try tw.final_norm.asSliceMut(f32), 1.0);
        for (tw.layers) |*l| {
            @memset(try l.attn_norm.asSliceMut(f32), 1.0);
            @memset(try l.ffn_norm.asSliceMut(f32), 1.0);
            for (try l.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            for (try l.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            for (try l.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            for (try l.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            for (try l.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            for (try l.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
            for (try l.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        }

        const bos_id: u32 = 1;
        var spec = try conversion.init.resolveTargetSpecEx(t_cfg, .auto, .full_dec1, .{});
        spec.target_cfg.local_swa_window = 32;
        spec.target_cfg.sparse_recall_top_k = 1;
        try spec.target_cfg.validate();

        var pw = try conversion.init.initPhotonFromTeacher(allocator, &tw, spec.target_cfg, .{
            .seed = 45005,
            .explicit_mapping = spec.mapping,
            .bos_sink_conv1 = true,
            .bos_token_id = bos_id,
            .num_threads = 2,
        });
        defer pw.deinit();

        // Confirm teacher NoPE layer 3 propagated to dec[1] layer 3!
        try testing.expect(!pw.config.decLayerUsesRope(0, 3));

        // Prompt of T=16 tokens (4 chunks of C_1=4, all <= W=32)
        const r1 = pw.config.prefix_lens[0]; // 2
        const tokens = [_]u32{ 5, 12, 7, 23, 9, 31, 4, 18, 22, 6, 15, 29, 3, 41, 8, 19 };
        var teacher_seq: [2 + tokens.len]u32 = undefined;
        for (0..r1) |r| teacher_seq[r] = bos_id;
        @memcpy(teacher_seq[r1..], &tokens);

        const t_logits = try allocator.alloc(f32, teacher_seq.len * t_cfg.vocab_size);
        defer allocator.free(t_logits);
        try conversion.teacher.forwardLogits(allocator, &tw, &teacher_seq, t_logits, 2);

        var p_out = try photon.forward.forward(allocator, &pw, &tokens, .{ .sparse_recall_top_k_override = 0 });
        defer p_out.deinit();

        // In PHOTON Split-Region SWA (`ops.zig:907`), chunk 0 prefix `U_0[0..R_1-1]` has RoPE
        // `0..R_1-1` and tokens `t[0..C_1-1]` have RoPE `R_1..R_1+C_1-1`, matching the dense
        // teacher on `[BOS; R_1] ++ tokens` to <= 1e-4 with ZERO training!
        const p_logits = try p_out.logits.asSliceConst(f32);
        const c1 = pw.config.chunk_sizes[0];
        var chunk0_worst: f32 = 0.0;
        for (0..c1 + 1) |t| {
            const t_row = t_logits[(r1 + t - 1) * t_cfg.vocab_size ..][0..t_cfg.vocab_size];
            const p_row = p_logits[t * t_cfg.vocab_size ..][0..t_cfg.vocab_size];
            const d = maxAbsDiff(t_row, p_row);
            if (d > chunk0_worst) chunk0_worst = d;
        }
        try testing.expect(chunk0_worst <= 1e-4);

        // On a pure-NoPE teacher (zero RoPE phase shift on U_k across chunks k >= 1), exact
        // Zero-Shock holds across ALL T=16 <= W tokens (all 4 chunks) to <= 1e-4!
        var t_cfg_nope = t_cfg;
        for (0..t_cfg_nope.n_layers) |li| t_cfg_nope.use_rope_layer[li] = false;
        tw.config = t_cfg_nope;
        var pw_nope = try conversion.init.initPhotonFromTeacher(allocator, &tw, spec.target_cfg, .{
            .seed = 45005,
            .explicit_mapping = spec.mapping,
            .bos_sink_conv1 = true,
            .bos_token_id = bos_id,
            .num_threads = 2,
        });
        defer pw_nope.deinit();

        try conversion.teacher.forwardLogits(allocator, &tw, &teacher_seq, t_logits, 2);
        var p_out_nope = try photon.forward.forward(allocator, &pw_nope, &tokens, .{ .sparse_recall_top_k_override = 0 });
        defer p_out_nope.deinit();
        const p_logits_nope = try p_out_nope.logits.asSliceConst(f32);
        var all_chunks_worst: f32 = 0.0;
        for (0..tokens.len) |t| {
            const t_row = t_logits[(r1 + t - 1) * t_cfg.vocab_size ..][0..t_cfg.vocab_size];
            const p_row = p_logits_nope[t * t_cfg.vocab_size ..][0..t_cfg.vocab_size];
            const d = maxAbsDiff(t_row, p_row);
            if (d > all_chunks_worst) all_chunks_worst = d;
        }
        try testing.expect(all_chunks_worst <= 1e-4);
    }
}

test "WSP-3: Retrieval-Head Pullback indexer init, Offline Top-K Cache RFTK round-trip, and Frozen-Backbone LoRA finite-diff backward & exact folding parity (0 leaks)" {
    const allocator = testing.allocator;

    // 1. WSP-3 Retrieval-Head Pullback for Lightning Indexer
    {
        const d: usize = 32;
        const n_heads: usize = 4;
        const n_kv: usize = 2;
        const hd: usize = 8;
        const d_idx: usize = 16;
        const h_idx: usize = 2;
        const n_s: usize = 24;
        var rng = reference.DeterministicRng.init(45010);

        const twq = try allocator.alloc(f32, n_heads * hd * d);
        defer allocator.free(twq);
        const twk = try allocator.alloc(f32, n_kv * hd * d);
        defer allocator.free(twk);
        const x_top = try allocator.alloc(f32, n_s * d);
        defer allocator.free(x_top);
        const h_t = try allocator.alloc(f32, n_s * d);
        defer allocator.free(h_t);
        for (twq) |*v| v.* = rng.nextNormal(0.2);
        for (twk) |*v| v.* = rng.nextNormal(0.2);
        for (x_top, h_t) |*xv, *hv| {
            const z = rng.nextNormal(1.0);
            xv.* = z;
            hv.* = 0.8 * z + rng.nextNormal(0.1);
        }

        const scores = [_]f64{ 0.05, 0.42, 0.11, 0.28 };
        const iw_q = try allocator.alloc(f32, d_idx * d);
        defer allocator.free(iw_q);
        const iw_k = try allocator.alloc(f32, d_idx * d);
        defer allocator.free(iw_k);
        const iw_h = try allocator.alloc(f32, h_idx);
        defer allocator.free(iw_h);

        const im = try conversion.wsp.initLightningIndexerPullback(
            allocator,
            twq,
            twk,
            n_heads,
            n_kv,
            hd,
            true,
            &scores,
            x_top,
            h_t,
            n_s,
            d,
            d_idx,
            h_idx,
            0.01,
            iw_q,
            iw_k,
            iw_h,
        );
        try testing.expectEqual(@as(usize, 1), im.selected_heads[0]);
        try testing.expectEqual(@as(usize, 3), im.selected_heads[1]);
        try testing.expect(im.q_mse_after < im.q_mse_before * 0.25);
        try testing.expect(im.k_mse_after < im.k_mse_before * 0.25);
        try testing.expect(@abs((iw_h[0] + iw_h[1]) - 1.0) <= 1e-5);
        try testing.expect(iw_h[0] > iw_h[1]);
    }

    // 2. Offline Teacher Top-K Cache (`RFTK` v1) write + random-access read round-trip
    {
        var io_impl: std.Io.Threaded = .init(allocator, .{});
        defer io_impl.deinit();
        const io = io_impl.io();

        const t_cfg = conversion.teacher.TeacherConfig{
            .vocab_size = 48,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 2,
            .max_position_embeddings = 64,
            .rope_theta = 10000.0,
            .norm_eps = 1e-5,
            .tie_word_embeddings = false,
        };
        var tw = try conversion.teacher.TeacherWeights.allocZeroed(allocator, t_cfg);
        defer tw.deinit();
        var rng = reference.DeterministicRng.init(45011);
        for (try tw.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
        for (try tw.lm_head.?.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.2);
        @memset(try tw.final_norm.asSliceMut(f32), 1.0);
        for (tw.layers) |*l| {
            @memset(try l.attn_norm.asSliceMut(f32), 1.0);
            @memset(try l.ffn_norm.asSliceMut(f32), 1.0);
            for (try l.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
            for (try l.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
            for (try l.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
            for (try l.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
            for (try l.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
            for (try l.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
            for (try l.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
        }

        const w0 = [_]u32{ 1, 5, 9, 13, 2, 6, 10, 14 };
        const w1 = [_]u32{ 3, 7, 11, 15, 4, 8, 12, 16 };
        const wins = [_][]const u32{ &w0, &w1 };
        const cache_path = "zig-out/wsp_test_topk.rftk";
        try conversion.lora.writeOfflineTopKCacheFromTeacherWeights(allocator, io, &tw, &wins, 8, 2.0, cache_path);
        defer std.Io.Dir.cwd().deleteFile(io, cache_path) catch {};

        var reader = try conversion.lora.OfflineTopKCacheReader.open(allocator, io, cache_path, 48, 8, 8);
        defer reader.deinit();
        try testing.expectEqual(@as(u32, 2), reader.header.num_windows);

        const ids_out = try allocator.alloc(u32, 2 * 7 * 8);
        defer allocator.free(ids_out);
        const probs_out = try allocator.alloc(f32, 2 * 7 * 8);
        defer allocator.free(probs_out);
        try reader.readWindowBatch(&.{ 1, 0 }, ids_out, probs_out);

        // Verify probabilities sum to 1.0 and top-1 matches exact teacher argmax!
        const logits_w1 = try allocator.alloc(f32, 8 * 48);
        defer allocator.free(logits_w1);
        try conversion.teacher.forwardLogits(allocator, &tw, &w1, logits_w1, 2);
        for (0..7) |p| {
            var psum: f32 = 0.0;
            for (0..8) |k| psum += probs_out[p * 8 + k];
            try testing.expect(@abs(psum - 1.0) <= 1e-4);

            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (0..48) |v| {
                const lv = logits_w1[p * 48 + v];
                if (lv > best_v) {
                    best_v = lv;
                    best_id = @intCast(v);
                }
            }
            try testing.expectEqual(best_id, ids_out[p * 8]);
        }

        // Regression: zero-window RFTK header must be rejected on decode (no div-by-zero).
        const bad_zero_hdr = (conversion.lora.OfflineTopKHeader{
            .vocab_size = 48,
            .num_windows = 0,
            .seq_len = 8,
            .top_k = 8,
            .temperature = 2.0,
        }).encode();
        try testing.expectError(error.CacheShapeMismatch, conversion.lora.OfflineTopKHeader.decode(&bad_zero_hdr));

        // Regression: corrupt RFTK payload with OOB token ID (>= vocab_size) must be rejected.
        {
            const corrupt_path = "zig-out/wsp_test_topk_corrupt.rftk";
            var raw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cache_path, allocator, .unlimited);
            defer allocator.free(raw_bytes);
            // Overwrite first row's top-0 token ID (at offset RFTK_HEADER_BYTES) with OOB vocab_size.
            std.mem.writeInt(u32, raw_bytes[conversion.lora.RFTK_HEADER_BYTES..][0..4], 48, .little);
            {
                var cf = try std.Io.Dir.cwd().createFile(io, corrupt_path, .{ .truncate = true });
                defer cf.close(io);
                try cf.writePositionalAll(io, raw_bytes, 0);
            }
            defer std.Io.Dir.cwd().deleteFile(io, corrupt_path) catch {};

            var bad_reader = try conversion.lora.OfflineTopKCacheReader.open(allocator, io, corrupt_path, 48, 8, 8);
            defer bad_reader.deinit();
            try testing.expectError(error.CacheShapeMismatch, bad_reader.readWindowBatch(&.{0}, ids_out[0 .. 7 * 8], probs_out[0 .. 7 * 8]));
        }

        // Regression: asymmetric / NoPE / stride-RoPE `--resume` compatibility checks.
        {
            const base_cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
                .vocab_size = 48,
                .d_0_enc = 8,
                .d_model = 16,
                .d_ff = 32,
                .n_heads = 2,
                .n_kv_heads = 2,
                .head_dim = 8,
                .n_layers = 1,
                .enc_layers = &.{ 1, 2 },
                .dec_layers = &.{ 3, 1 },
                .enc_nope_mask = &.{ 0, 0b10 },
                .dec_nope_mask = &.{ 0b100, 0 },
                .use_stride_rope = true,
            });
            var same_cfg = base_cfg;
            same_cfg.n_layers = 99; // Unused scalar when per-level counts match
            try testing.expect(conversion.configsCompatible(base_cfg, same_cfg));

            var diff_enc = base_cfg;
            diff_enc.enc_layers[1] = 3;
            try testing.expect(!conversion.configsCompatible(base_cfg, diff_enc));

            var diff_dec = base_cfg;
            diff_dec.dec_layers[0] = 2;
            try testing.expect(!conversion.configsCompatible(base_cfg, diff_dec));

            var diff_enc_nope = base_cfg;
            diff_enc_nope.enc_nope_mask[1] = 0;
            try testing.expect(!conversion.configsCompatible(base_cfg, diff_enc_nope));

            var diff_dec_nope = base_cfg;
            diff_dec_nope.dec_nope_mask[0] = 0b001;
            try testing.expect(!conversion.configsCompatible(base_cfg, diff_dec_nope));

            var diff_stride = base_cfg;
            diff_stride.use_stride_rope = false;
            try testing.expect(!conversion.configsCompatible(base_cfg, diff_stride));
        }
    }

    // 3. Frozen-Backbone LoRA finite-difference backward check & exact weight-folding parity!
    {
        var cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .rope_theta = 10000.0,
            .norm_eps = 1e-5,
            .level1_chunker_type = .concat,
            .chunker_type = .rmsnorm_linear,
            .start_latent_mode = .learned,
            .local_swa_window = 16,
            .sparse_recall_top_k = 1,
            .lightning_indexer_dim = 8,
            .lightning_indexer_heads = 2,
        });
        try cfg.validate();

        var base_w = try reference.initSyntheticWeights(allocator, cfg, 45012);
        defer base_w.deinit();

        var device = try metal.Device.initDefault();
        defer device.deinit();
        {
            var tk = try metal.TrainKernelLib.init(&device);
            defer tk.deinit();
            var pk = try metal.PhotonKernelLib.init(&device);
            defer pk.deinit();

            const mask = conversion.calibrate.TrainableMask.armBAdaptersOnly(&cfg);
            var engine = try conversion.metal_distill.MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &tk, &pk, null, cfg, .f32, &mask);
            defer engine.deinit();
            try engine.uploadWeights(&base_w);

            var lora_st = try conversion.lora.MetalLoRAState.init(allocator, &device, cfg, .{
                .rank = 4,
                .alpha = 8.0,
                .seed = 45013,
            });
            defer lora_st.deinit();

            // Set non-zero B so both A and B gradients are non-trivial!
            var rng = reference.DeterministicRng.init(45014);
            for (lora_st.levels) |*lv| {
                for ([_]conversion.lora.LoRAStackViews{ lv.encoder, lv.decoder }) |st| {
                    for (st.layers) |*l| {
                        inline for (.{ l.w_q, l.w_k, l.w_v, l.w_o, l.w_gate, l.w_up, l.w_down }) |p| {
                            for (p.b.data) |*bv| bv.* = rng.nextNormal(0.15);
                        }
                    }
                }
            }
            engine.lora_state = &lora_st;

            const seq = [_]u32{ 1, 4, 7, 11, 2, 8, 15, 21 };
            const batch = [_][]const u32{&seq};
            const loss_cfg = conversion.calibrate.DistillLossConfig{
                .lambda_ce = 1.0,
                .lambda_kl = 0.0,
                .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true },
            };

            engine.params.zeroAllGrads();
            lora_st.zeroGrads();
            const res0 = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, 1.0, true);
            try testing.expect(std.math.isFinite(res0.token_nll));

            // Finite-difference check on dec[1] layer 0 `w_q.a[0]`, `w_q.b[0]`, `w_down.a[3]`, `w_down.b[2]`!
            const eps: f32 = 1e-3;
            const probes = [_]struct { p: *f32, g: f32 }{
                .{ .p = &lora_st.levels[0].decoder.layers[0].w_q.a.data[0], .g = lora_st.levels[0].decoder.layers[0].w_q.da.data[0] },
                .{ .p = &lora_st.levels[0].decoder.layers[0].w_q.b.data[0], .g = lora_st.levels[0].decoder.layers[0].w_q.db.data[0] },
                .{ .p = &lora_st.levels[0].decoder.layers[0].w_down.a.data[3], .g = lora_st.levels[0].decoder.layers[0].w_down.da.data[3] },
                .{ .p = &lora_st.levels[0].decoder.layers[0].w_down.b.data[2], .g = lora_st.levels[0].decoder.layers[0].w_down.db.data[2] },
            };
            var max_probe_grad: f64 = 0.0;
            for (probes) |pr| {
                const orig = pr.p.*;
                pr.p.* = orig + eps;
                const lp = (try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, 1.0, false)).token_nll;
                pr.p.* = orig - eps;
                const lm = (try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, 1.0, false)).token_nll;
                pr.p.* = orig;
                const num_g: f64 = (lp - lm) / (2.0 * @as(f64, eps));
                if (@abs(num_g) > max_probe_grad) max_probe_grad = @abs(num_g);
                const diff = @abs(@as(f64, pr.g) - num_g);
                const tol = 2e-3 + 2e-2 * @abs(num_g);
                try testing.expect(diff <= tol);
            }
            try testing.expect(max_probe_grad > 1e-4);

            // Exact weight-folding parity: `base + LoRA` forward loss/eval == `folded PhotonWeights` forward loss/eval (`<= 1e-4`)!
            const eval_lora = try engine.evalWindowsMetal(&batch, .{ .alpha = 0.25, .stop_grad_target = true }, 1);
            try lora_st.foldIntoPhotonWeights(&base_w);

            engine.lora_state = null;
            try engine.uploadWeights(&base_w);
            const eval_folded = try engine.evalWindowsMetal(&batch, .{ .alpha = 0.25, .stop_grad_target = true }, 1);
            try testing.expect(@abs(eval_lora.token_nll - eval_folded.token_nll) <= 1e-4);
            try testing.expect(@abs(eval_lora.rec_loss - eval_folded.rec_loss) <= 1e-4);
        }
        try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    }
}

test "WSP-4: 36L asymmetric split (2/10/4/20), RFTK offline block-attention parity, and 2-stage ReLoRA + offline indexer distillation (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Verify 36L asymmetric split default (`2/10/4/20`, zero dropped layers)
    const asym36 = conversion.init.defaultAsymmetricCounts(36);
    try testing.expectEqualSlices(usize, &.{ 2, 10, 4, 20 }, &asym36);
    try testing.expectEqual(@as(usize, 36), asym36[0] + asym36[1] + asym36[2] + asym36[3]);

    // 2. Verify RFTK header with `block_attn_metas` encodes/decodes and rejects out-of-range metas
    const hdr_ba = conversion.lora.OfflineTopKHeader{
        .vocab_size = 48,
        .num_windows = 2,
        .seq_len = 32,
        .top_k = 8,
        .temperature = 2.0,
        .block_attn_metas = 8,
    };
    const encoded_ba = hdr_ba.encode();
    const decoded_ba = try conversion.lora.OfflineTopKHeader.decode(&encoded_ba);
    try testing.expectEqual(@as(u32, 8), decoded_ba.block_attn_metas);
    try testing.expectEqual(hdr_ba.topKBytes() + 8 * 8 * @sizeOf(u16), decoded_ba.windowBytes());

    const bad_ba = (conversion.lora.OfflineTopKHeader{
        .vocab_size = 48,
        .num_windows = 2,
        .seq_len = 16,
        .top_k = 8,
        .temperature = 2.0,
        .block_attn_metas = 17, // > seq_len
    }).encode();
    try testing.expectError(error.CacheShapeMismatch, conversion.lora.OfflineTopKHeader.decode(&bad_ba));

    // 3. StreamingTeacherLayerGpu block-attn parity vs MetalTeacherRunner + offline RFTK + indexer + 2-stage ReLoRA
    const t_cfg = conversion.teacher.TeacherConfig{
        .vocab_size = 48,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 4,
        .max_position_embeddings = 128,
        .rope_theta = 10000.0,
        .norm_eps = 1e-5,
        .tie_word_embeddings = false,
    };
    var tw = try conversion.teacher.TeacherWeights.allocZeroed(allocator, t_cfg);
    defer tw.deinit();
    var rng = reference.DeterministicRng.init(45020);
    for (try tw.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    for (try tw.lm_head.?.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    @memset(try tw.final_norm.asSliceMut(f32), 1.0);
    for (tw.layers) |*l| {
        @memset(try l.attn_norm.asSliceMut(f32), 1.0);
        @memset(try l.ffn_norm.asSliceMut(f32), 1.0);
        for (try l.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try l.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try l.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try l.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try l.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try l.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try l.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
    }

    const w0 = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31, 4, 8, 12, 16, 20, 24, 28, 32 };
    const w1 = [_]u32{ 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23 };
    const wins = [_][]const u32{ &w0, &w1 };

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var tk = try metal.TrainKernelLib.init(&device);
        defer tk.deinit();
        var pk = try metal.PhotonKernelLib.init(&device);
        defer pk.deinit();

        // Compare online MetalTeacherRunner block-attention vs StreamingTeacherLayerGpu block-attention
        var runner = try conversion.metal_distill.MetalTeacherRunner.initWithPrecision(allocator, &device, &tk, &pk, null, &tw, .f32);
        defer runner.deinit();
        const online_tk = try runner.forwardBatchTopKWithBlockAttn(&wins, 8, 2.0, 4);
        const online_ba = online_tk.block_attn.?;
        try testing.expectEqual(@as(usize, 8), online_tk.block_attn_metas);

        var stream_gpu = try conversion.wsp.StreamingTeacherLayerGpu.init(allocator, &device, &tk, &pk, t_cfg, .f32);
        defer stream_gpu.deinit();
        const h_buf = try allocator.alloc(f32, 2 * 32 * 32);
        defer allocator.free(h_buf);
        const emb = try tw.embed_tokens.asSliceConst(f32);
        try photon.ops.embedLookup(&w0, emb, 48, 32, h_buf[0 .. 32 * 32]);
        try photon.ops.embedLookup(&w1, emb, 48, 32, h_buf[32 * 32 .. 64 * 32]);

        const stream_ba = try allocator.alloc(f32, 2 * 8 * 8);
        defer allocator.free(stream_ba);
        @memset(stream_ba, 0.0);
        for (0..4) |li| {
            try stream_gpu.uploadLayer(&tw.layers[li]);
            const out = try stream_gpu.forwardLayerBatchWithBlockAttn(li, h_buf, 2, 32, .{
                .meta_stride = 4,
                .num_metas = 8,
                .weight = 1.0 / @as(f32, @floatFromInt(t_cfg.n_heads * 4)),
            });
            @memcpy(h_buf, out.h_out);
            for (stream_ba, out.block_attn.?) |*dst_v, src_v| dst_v.* += src_v;
        }
        try testing.expect(maxAbsDiff(online_ba.data, stream_ba) <= 1e-4);

        // Write an RFTK file containing both top-8 KL and the 8x8 block-attention tables
        const tmp_dir = "zig-out/wsp-test-tmp";
        try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
        defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
        const cache_path = tmp_dir ++ "/offline_ba.rftk";
        {
            var f = try std.Io.Dir.cwd().createFile(io, cache_path, .{ .truncate = true });
            defer f.close(io);
            var off: u64 = 0;
            const hb = hdr_ba.encode();
            try f.writePositionalAll(io, &hb, off);
            off += hb.len;

            const win_bytes = hdr_ba.windowBytes();
            const topk_bytes = hdr_ba.topKBytes();
            const win_buf = try allocator.alloc(u8, win_bytes);
            defer allocator.free(win_buf);
            const t_per_win: usize = 31;
            for (0..2) |wi| {
                const row_bytes = hdr_ba.rowBytes();
                for (0..t_per_win) |r| {
                    const dst = win_buf[r * row_bytes ..][0..row_bytes];
                    for (0..8) |k| {
                        const idx = (wi * t_per_win + r) * 8 + k;
                        std.mem.writeInt(u32, dst[k * 4 ..][0..4], online_tk.ids.data[idx], .little);
                        const pf16: f16 = @floatCast(@max(online_tk.probs.data[idx], 0.0));
                        std.mem.writeInt(u16, dst[8 * 4 + k * 2 ..][0..2], @bitCast(pf16), .little);
                    }
                }
                const ba_src = stream_ba[wi * 64 ..][0..64];
                for (0..64) |ei| {
                    const bf16: f16 = @floatCast(@max(ba_src[ei], 0.0));
                    std.mem.writeInt(u16, win_buf[topk_bytes + ei * 2 ..][0..2], @bitCast(bf16), .little);
                }
                try f.writePositionalAll(io, win_buf, off);
                off += win_buf.len;
            }
        }

        // Verify openChecked enforces num_windows and block_attn_metas
        try testing.expectError(error.CacheShapeMismatch, conversion.lora.OfflineTopKCacheReader.openChecked(allocator, io, cache_path, 48, 32, 8, 3, 8));
        try testing.expectError(error.CacheShapeMismatch, conversion.lora.OfflineTopKCacheReader.openChecked(allocator, io, cache_path, 48, 32, 8, 2, 4));
        var reader = try conversion.lora.OfflineTopKCacheReader.openChecked(allocator, io, cache_path, 48, 32, 8, 2, 8);
        defer reader.deinit();
        try testing.expect(reader.hasBlockAttn());

        // Run 2-stage ReLoRA offline distillation (Stage 1 -> fold -> Stage 2) with needle + prose indexer loss
        var cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 48,
            .d_0_enc = 16,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .rope_theta = 10000.0,
            .norm_eps = 1e-5,
            .level1_chunker_type = .concat,
            .chunker_type = .rmsnorm_linear,
            .start_latent_mode = .learned,
            .local_swa_window = 8, // < seq_len=32 so eligibleRecallBlockCount > 0!
            .sparse_recall_top_k = 2,
            .lightning_indexer_dim = 16,
            .lightning_indexer_heads = 2,
        });
        try cfg.validate();

        var weights = try reference.initSyntheticWeights(allocator, cfg, 45021);
        defer weights.deinit();

        const init_iq = try allocator.dupe(f32, try weights.indexer_w_q.asSliceConst(f32));
        defer allocator.free(init_iq);
        const init_wh = try allocator.dupe(f32, try weights.indexer_w_head.asSliceConst(f32));
        defer allocator.free(init_wh);
        const init_dec_wq = try allocator.dupe(f32, try weights.levels[0].decoder.layers[0].w_q.asSliceConst(f32));
        defer allocator.free(init_dec_wq);

        const needle_tgts = [_]?conversion.metal_distill.NeedleSupervisionTarget{
            null, // prose window -> supervised by offline RFTK block_attn!
            .{
                .answer_meta_start = 6,
                .answer_meta_end = 7,
                .needle_block_start = 1,
                .needle_block_end = 1,
                .answer_tok_start = 26,
                .answer_tok_end = 30,
            },
        };
        const mask = conversion.calibrate.TrainableMask.armBAdaptersOnly(&cfg);

        // Stage 1: rank-4 LoRA + offline KL + offline prose block-attn + needle indexer loss (folds into `weights` on exit)
        const s1 = try conversion.metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &tk,
            &pk,
            null,
            &weights,
            mask,
            &wins,
            null,
            null,
            &wins,
            .{
                .steps = 3,
                .batch_size = 2,
                .seed = 45022,
                .adapter_lr = 3e-3,
                .min_lr = 3e-4,
                .backbone_lr_scale = 0.0,
                .vocab_lr_scale = 0.0,
                .indexer_lr_scale = 5.0,
                .indexer_loss_weight = 0.5,
                .indexer_prose_loss_weight = 0.5,
                .needle_targets = &needle_tgts,
                .needle_answer_weight = 2.0,
                .distill = .{ .lambda_ce = 0.5, .lambda_kl = 0.5, .temperature = 2.0, .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true } },
                .precision = .f32,
                .lora_cfg = .{ .rank = 4, .alpha = 8.0, .seed = 45023 },
                .offline_topk_cache = &reader,
                .grad_checkpoint = true,
            },
            null,
        );
        try testing.expect(std.math.isFinite(s1.final_step_nll));
        // Confirm Lightning Indexer weights actually updated AND LoRA folded into frozen backbone w_q!
        try testing.expect(maxAbsDiff(init_iq, try weights.indexer_w_q.asSliceConst(f32)) > 1e-5);
        try testing.expect(maxAbsDiff(init_wh, try weights.indexer_w_head.asSliceConst(f32)) > 1e-5);
        try testing.expect(maxAbsDiff(init_dec_wq, try weights.levels[0].decoder.layers[0].w_q.asSliceConst(f32)) > 1e-6);

        const post_s1_wq = try allocator.dupe(f32, try weights.levels[0].decoder.layers[0].w_q.asSliceConst(f32));
        defer allocator.free(post_s1_wq);

        // Stage 2 (ReLoRA): fresh rank-4 LoRA on top of folded Stage 1 weights
        const s2 = try conversion.metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &tk,
            &pk,
            null,
            &weights,
            mask,
            &wins,
            null,
            null,
            &wins,
            .{
                .steps = 2,
                .batch_size = 2,
                .seed = 45024,
                .adapter_lr = 1.5e-3,
                .min_lr = 1.5e-4,
                .backbone_lr_scale = 0.0,
                .vocab_lr_scale = 0.0,
                .indexer_lr_scale = 5.0,
                .indexer_loss_weight = 0.5,
                .indexer_prose_loss_weight = 0.5,
                .needle_targets = &needle_tgts,
                .rec_scheduled_p = 0.5,
                .distill = .{ .lambda_ce = 0.5, .lambda_kl = 0.5, .temperature = 2.0, .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true } },
                .precision = .f32,
                .lora_cfg = .{ .rank = 4, .alpha = 8.0, .seed = 45025 },
                .offline_topk_cache = &reader,
                .grad_checkpoint = true,
            },
            null,
        );
        try testing.expect(std.math.isFinite(s2.final_step_nll));
        try testing.expect(maxAbsDiff(post_s1_wq, try weights.levels[0].decoder.layers[0].w_q.asSliceConst(f32)) > 1e-6);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
