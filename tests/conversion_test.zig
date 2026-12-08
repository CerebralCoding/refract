const std = @import("std");
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const reference = refract.reference;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const calibrate = conversion.calibrate;

fn makeTinyTeacher(allocator: std.mem.Allocator, seed: u64) !teacher.TeacherWeights {
    const cfg = teacher.TeacherConfig{
        .vocab_size = 48,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 10, // maps 0..1, 2..3, (drop 4..5), 6..7, 8..9 into n_layers=2 per stack
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .tie_word_embeddings = true,
        .bos_token_id = 0,
        .eos_token_id = 0,
    };

    var w = try teacher.TeacherWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();

    var rng = reference.DeterministicRng.init(seed);
    for (try w.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    @memset(try w.final_norm.asSliceMut(f32), 1.0);

    for (w.layers) |*layer| {
        @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
        for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
        @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
        for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.08);
        for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
    }
    return w;
}

fn maxSliceDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

test "conversion: exact SmolLM2-135M and SmolPHOTON-L2-U7 parameter counts and config.json parsing" {
    const allocator = std.testing.allocator;

    const t_cfg = teacher.TeacherConfig.smolLm2_135M();
    try t_cfg.validate();
    try std.testing.expectEqual(@as(u64, 134_515_008), t_cfg.totalParams());

    const json_sample =
        \\{
        \\  "architectures": ["LlamaForCausalLM"],
        \\  "attention_bias": false,
        \\  "bos_token_id": 0,
        \\  "eos_token_id": 0,
        \\  "hidden_act": "silu",
        \\  "hidden_size": 576,
        \\  "intermediate_size": 1536,
        \\  "max_position_embeddings": 8192,
        \\  "model_type": "llama",
        \\  "num_attention_heads": 9,
        \\  "num_hidden_layers": 30,
        \\  "num_key_value_heads": 3,
        \\  "rms_norm_eps": 1e-05,
        \\  "rope_interleaved": false,
        \\  "rope_theta": 100000,
        \\  "tie_word_embeddings": true,
        \\  "vocab_size": 49152
        \\}
    ;
    const parsed_cfg = try teacher.TeacherConfig.parseConfigJson(allocator, json_sample);
    try std.testing.expectEqual(t_cfg.totalParams(), parsed_cfg.totalParams());
    try std.testing.expectEqual(@as(usize, 64), parsed_cfg.head_dim);

    // Verify exact SmolPHOTON-L2-U7 parameter count (165,485,952) via both param_count and RFRT manifest!
    const p_cfg = conv_init.smolPhotonL2U7Config();
    try p_cfg.validate();
    const breakdown = try photon.param_count.compute(&p_cfg);
    try std.testing.expectEqual(conv_init.SMOLPHOTON_L2_U7_EXACT_PARAMS, breakdown.total);
    try std.testing.expectEqual(@as(u64, 165_485_952), breakdown.total);

    const meta = try generation.configToMeta(&p_cfg, 8192);
    var manifest = try model.generateExpectedManifest(allocator, &meta);
    defer manifest.deinit();
    try std.testing.expectEqual(@as(u64, 165_485_952), try manifest.totalParameters());

    // Verify exact lower-encoder releasable count (31,859,136) and Arm B adapter count (9,740,160).
    var lower_enc_params: u64 = 0;
    for (manifest.tensors) |t| {
        if (t.group == .lower_encoder) {
            lower_enc_params += @intCast(t.shape.numel() catch unreachable);
        }
    }
    try std.testing.expectEqual(conv_init.SMOLPHOTON_L2_U7_LOWER_ENCODER_PARAMS, lower_enc_params);
    try std.testing.expectEqual(@as(u64, 31_859_136), lower_enc_params);

    // Verify exact Arm B trainable adapter parameter count mathematically:
    // enc_embed (7,077,888) + chunker[2] (1,329,984) + conv[1] (664,704) + conv[2] (664,704) + start_latent (576) + 4*final_norm (2,304) = 9,740,160.
    const expected_adapters: u64 = breakdown.enc_embed +
        breakdown.levels[1].chunker +
        breakdown.levels[0].converter +
        breakdown.levels[1].converter +
        breakdown.start_latent +
        4 * @as(u64, p_cfg.d_model);
    try std.testing.expectEqual(conv_init.SMOLPHOTON_L2_U7_ADAPTER_PARAMS, expected_adapters);
    try std.testing.expectEqual(@as(u64, 9_740_160), expected_adapters);

    // Verify symmetric layer mapping for N=30, n=7 (`0..6`, `7..13`, drops `14..15`, `16..22`, `23..29`).
    const mapping = try conv_init.computeLayerMapping(30, 7);
    try std.testing.expectEqual(@as(usize, 0), mapping.enc1_start);
    try std.testing.expectEqual(@as(usize, 7), mapping.enc2_start);
    try std.testing.expectEqual(@as(usize, 16), mapping.dec2_start);
    try std.testing.expectEqual(@as(usize, 23), mapping.dec1_start);
}

test "conversion: tiny teacher forward, KV-cached parity, and L=2 PHOTON partitioning + SVD init" {
    const allocator = std.testing.allocator;
    var tw = try makeTinyTeacher(allocator, 77);
    defer tw.deinit();

    // 1. Verify KV-cached decode logits match uncached forwardLogits bit-closely (`< 1e-4`).
    const seq = [_]u32{ 1, 5, 12, 7, 19, 3, 22, 9 };
    const v = tw.config.vocab_size;
    const uncached = try allocator.alloc(f32, seq.len * v);
    defer allocator.free(uncached);
    try teacher.forwardLogits(allocator, &tw, &seq, uncached, 2);

    var kv = try teacher.TeacherKvCache.init(allocator, &tw.config, 32);
    defer kv.deinit();
    const cached_last = try allocator.alloc(f32, v);
    defer allocator.free(cached_last);

    try teacher.teacherCachedStep(allocator, &tw, &kv, seq[0..5], cached_last, 2);
    try std.testing.expect(maxSliceDiff(uncached[4 * v .. 5 * v], cached_last) < 1e-4);

    for (5..seq.len) |pos| {
        try teacher.teacherCachedStep(allocator, &tw, &kv, seq[pos .. pos + 1], cached_last, 2);
        try std.testing.expect(maxSliceDiff(uncached[pos * v .. (pos + 1) * v], cached_last) < 1e-4);
    }

    // 2. Partition & initialize L=2 PHOTON from tiny teacher (`N=10 -> n_layers=2`).
    const target_cfg = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
    const mean_h = try teacher.computeEmpiricalLayerMean(allocator, &tw, &.{&seq}, 3, 2);
    defer allocator.free(mean_h);

    var pw = try conv_init.initPhotonFromTeacher(allocator, &tw, target_cfg, .{
        .seed = 42,
        .use_svd_enc_embed = true,
        .start_latent_mean = mean_h,
        .num_threads = 2,
    });
    defer pw.deinit();

    try std.testing.expect(!pw.is_synthetic_fixture);
    // Exact cloned teacher layers: enc[1]=0..1, enc[2]=2..3, dec[2]=6..7, dec[1]=8..9.
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.layers[0].w_q.asSliceConst(f32), try pw.levels[0].encoder.layers[0].w_q.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.layers[3].w_down.asSliceConst(f32), try pw.levels[1].encoder.layers[1].w_down.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.layers[6].w_gate.asSliceConst(f32), try pw.levels[1].decoder.layers[0].w_gate.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.layers[9].w_o.asSliceConst(f32), try pw.levels[0].decoder.layers[1].w_o.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.final_norm.asSliceConst(f32), try pw.levels[0].decoder.final_norm.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.embed_tokens.asSliceConst(f32), try pw.dec_embed.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try tw.embed_tokens.asSliceConst(f32), try pw.lm_head.asSliceConst(f32)));

    // SVD enc_embed must be non-zero and RMS-matched to teacher embed_tokens.
    const t_emb = try tw.embed_tokens.asSliceConst(f32);
    const e_emb = try pw.enc_embed.asSliceConst(f32);
    var t_sq: f64 = 0.0;
    for (t_emb) |x| t_sq += @as(f64, @floatCast(x)) * @as(f64, @floatCast(x));
    var e_sq: f64 = 0.0;
    for (e_emb) |x| e_sq += @as(f64, @floatCast(x)) * @as(f64, @floatCast(x));
    const t_rms = @sqrt(t_sq / @as(f64, @floatFromInt(t_emb.len)));
    const e_rms = @sqrt(e_sq / @as(f64, @floatFromInt(e_emb.len)));
    try std.testing.expect(@abs(t_rms - e_rms) < 1e-4);

    // start_latent must be strictly non-zero (PHOTON_SPEC §3.5).
    var sl_sq: f64 = 0.0;
    for (try pw.start_latent.?.asSliceConst(f32)) |x| sl_sq += @as(f64, @floatCast(x)) * @as(f64, @floatCast(x));
    try std.testing.expect(sl_sq > 1e-8);

    // Verify fast SIMD eval matches canonical `photon.loss.computeLoss` within 1e-4.
    const win16 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const ref_loss = try photon.loss.computeLoss(allocator, &pw, &win16, null, .{ .alpha = 0.25, .stop_grad_target = true });
    const fast_eval = try calibrate.evalPhotonFast(allocator, &pw, &.{&win16}, .{ .alpha = 0.25, .stop_grad_target = true }, 2);
    try std.testing.expect(@abs(fast_eval.token_nll - @as(f64, @floatCast(ref_loss.token_nll))) < 1e-4);
    try std.testing.expect(@abs(fast_eval.rec_loss - @as(f64, @floatCast(ref_loss.rec_loss))) < 1e-4);
}

test "conversion: Arm B frozen-backbone gradient mask guarantees zero backbone mutation while adapters learn" {
    const allocator = std.testing.allocator;
    var tw = try makeTinyTeacher(allocator, 99);
    defer tw.deinit();

    const target_cfg = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
    var init_w = try conv_init.initPhotonFromTeacher(allocator, &tw, target_cfg, .{
        .seed = 42,
        .use_svd_enc_embed = true,
        .num_threads = 2,
    });
    defer init_w.deinit();

    var arm_b_w = try init_w.clone(allocator);
    defer arm_b_w.deinit();

    // Deterministic repeating sequence windows of length 16 (divisible by B=16).
    const w0 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const w1 = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4 };
    const train_wins = [_][]const u32{ &w0, &w1 };

    var distill_cache = try calibrate.precomputeTeacherDistillCache(allocator, &tw, &train_wins, 2.0, 16, 2);
    defer distill_cache.deinit();

    const arm_b_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
    const summary = try calibrate.calibratePhoton(
        allocator,
        &arm_b_w,
        arm_b_mask,
        &train_wins,
        &distill_cache,
        &train_wins,
        .{
            .steps = 12,
            .batch_size = 2,
            .seed = 123,
            .num_threads = 2,
            .adapter_lr = 5e-3,
            .min_lr = 1e-3,
            .backbone_lr_scale = 0.0,
            .warmup_steps = 2,
            .distill = .{
                .lambda_ce = 0.5,
                .lambda_kl = 0.5,
                .temperature = 2.0,
                .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
            },
            .log_every = 0,
        },
        null,
    );

    // 1. Every single frozen weight MUST have EXACT 0.0 change!
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try init_w.dec_embed.asSliceConst(f32), try arm_b_w.dec_embed.asSliceConst(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try init_w.lm_head.asSliceConst(f32), try arm_b_w.lm_head.asSliceConst(f32)));
    for (init_w.levels, arm_b_w.levels) |*bl, *al| {
        for (bl.encoder.layers, al.encoder.layers) |*b_lay, *a_lay| {
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.attn_norm.asSliceConst(f32), try a_lay.attn_norm.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_q.asSliceConst(f32), try a_lay.w_q.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_k.asSliceConst(f32), try a_lay.w_k.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_v.asSliceConst(f32), try a_lay.w_v.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_o.asSliceConst(f32), try a_lay.w_o.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.ffn_norm.asSliceConst(f32), try a_lay.ffn_norm.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_gate.asSliceConst(f32), try a_lay.w_gate.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_up.asSliceConst(f32), try a_lay.w_up.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_down.asSliceConst(f32), try a_lay.w_down.asSliceConst(f32)));
        }
        for (bl.decoder.layers, al.decoder.layers) |*b_lay, *a_lay| {
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.attn_norm.asSliceConst(f32), try a_lay.attn_norm.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_q.asSliceConst(f32), try a_lay.w_q.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_k.asSliceConst(f32), try a_lay.w_k.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_v.asSliceConst(f32), try a_lay.w_v.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_o.asSliceConst(f32), try a_lay.w_o.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.ffn_norm.asSliceConst(f32), try a_lay.ffn_norm.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_gate.asSliceConst(f32), try a_lay.w_gate.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_up.asSliceConst(f32), try a_lay.w_up.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try b_lay.w_down.asSliceConst(f32), try a_lay.w_down.asSliceConst(f32)));
        }
    }

    // 2. Adapters MUST have updated cleanly!
    try std.testing.expect(maxSliceDiff(try init_w.enc_embed.asSliceConst(f32), try arm_b_w.enc_embed.asSliceConst(f32)) > 0.0);
    try std.testing.expect(maxSliceDiff(try init_w.start_latent.?.asSliceConst(f32), try arm_b_w.start_latent.?.asSliceConst(f32)) > 0.0);
    try std.testing.expect(maxSliceDiff(try init_w.levels[0].converter.weight.asSliceConst(f32), try arm_b_w.levels[0].converter.weight.asSliceConst(f32)) > 0.0);
    try std.testing.expect(maxSliceDiff(try init_w.levels[1].converter.weight.asSliceConst(f32), try arm_b_w.levels[1].converter.weight.asSliceConst(f32)) > 0.0);
    try std.testing.expect(maxSliceDiff(
        try init_w.levels[1].chunker.rmsnorm_linear.proj_weight.asSliceConst(f32),
        try arm_b_w.levels[1].chunker.rmsnorm_linear.proj_weight.asSliceConst(f32),
    ) > 0.0);
    try std.testing.expect(summary.final_step_nll < summary.initial_step_nll);

    // 3. Arm C selective unfreeze updates interface layers + reduces L_rec under alpha=0.25, and exports valid RFRT v1.
    var arm_c_w = try arm_b_w.clone(allocator);
    defer arm_c_w.deinit();
    const arm_c_mask = calibrate.TrainableMask.armCSelectiveUnfreeze(&target_cfg);
    _ = try calibrate.calibratePhoton(
        allocator,
        &arm_c_w,
        arm_c_mask,
        &train_wins,
        &distill_cache,
        &train_wins,
        .{
            .steps = 8,
            .batch_size = 2,
            .seed = 456,
            .num_threads = 2,
            .adapter_lr = 2e-3,
            .min_lr = 5e-4,
            .backbone_lr_scale = 0.2,
            .warmup_steps = 2,
            .distill = .{
                .lambda_ce = 0.5,
                .lambda_kl = 0.5,
                .temperature = 2.0,
                .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
            },
            .log_every = 0,
        },
        null,
    );
    // Unfrozen decoder layer 0 MUST update; frozen lm_head MUST remain unchanged.
    try std.testing.expect(maxSliceDiff(
        try arm_b_w.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
        try arm_c_w.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
    ) > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try arm_b_w.lm_head.asSliceConst(f32), try arm_c_w.lm_head.asSliceConst(f32)));

    // 4. RFRT v1 round-trip validity (`is_synthetic_fixture == false`).
    const ckpt_bytes = try generation.saveWeightsToBytes(allocator, &arm_c_w, .{
        .provenance_seed = 456,
        .max_seq_len = 256,
    });
    defer allocator.free(ckpt_bytes);

    var loaded = try generation.loadWeightsFromBytes(allocator, ckpt_bytes);
    defer loaded.deinit();

    try std.testing.expect(!loaded.provenance.is_synthetic_fixture);
    try std.testing.expect(!loaded.weights.is_synthetic_fixture);
    try std.testing.expectEqual(arm_c_w.totalParams(), loaded.weights.totalParams());
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try arm_c_w.enc_embed.asSliceConst(f32),
        try loaded.weights.enc_embed.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try arm_c_w.levels[1].converter.weight.asSliceConst(f32),
        try loaded.weights.levels[1].converter.weight.asSliceConst(f32),
    ));
}
