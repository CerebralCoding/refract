const std = @import("std");
const refract = @import("refract");

const core = refract.core;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const reference = refract.reference;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const calibrate = conversion.calibrate;
const metal_distill = conversion.metal_distill;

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

    // Verify exact SmolPHOTON-L2-U7 parameter count (165,633,412 with Lightning Indexer) via both param_count and RFRT manifest!
    const p_cfg = conv_init.smolPhotonL2U7Config();
    try p_cfg.validate();
    const breakdown = try photon.param_count.compute(&p_cfg);
    try std.testing.expectEqual(conv_init.SMOLPHOTON_L2_U7_EXACT_PARAMS, breakdown.total);
    try std.testing.expectEqual(@as(u64, 165_633_412), breakdown.total);

    const meta = try generation.configToMeta(&p_cfg, 8192);
    var manifest = try model.generateExpectedManifest(allocator, &meta);
    defer manifest.deinit();
    try std.testing.expectEqual(@as(u64, 165_633_412), try manifest.totalParameters());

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
    // enc_embed (7,077,888) + chunker[2] (1,329,984) + conv[1] (664,704) + conv[2] (664,704) + start_latent (576) + 4*final_norm (2,304) + lightning_indexer (147,460) = 9,887,620.
    const expected_adapters: u64 = breakdown.enc_embed +
        breakdown.levels[1].chunker +
        breakdown.levels[0].converter +
        breakdown.levels[1].converter +
        breakdown.start_latent +
        4 * @as(u64, p_cfg.d_model) +
        breakdown.lightning_indexer;
    try std.testing.expectEqual(conv_init.SMOLPHOTON_L2_U7_ADAPTER_PARAMS, expected_adapters);
    try std.testing.expectEqual(@as(u64, 9_887_620), expected_adapters);

    // Verify symmetric layer mapping for N=30, n=7 (`0..6`, `7..13`, drops `14..15`, `16..22`, `23..29`).
    const mapping = try conv_init.computeLayerMapping(30, 7);
    try std.testing.expectEqual(@as(usize, 0), mapping.enc1_start);
    try std.testing.expectEqual(@as(usize, 7), mapping.enc2_start);
    try std.testing.expectEqual(@as(usize, 16), mapping.dec2_start);
    try std.testing.expectEqual(@as(usize, 23), mapping.dec1_start);
    try std.testing.expectEqual(@as(usize, 2), mapping.droppedLayers(30));
    try std.testing.expectEqual(@as(usize, 13), mapping.topEncoderTeacherLayer());

    const spec_auto = try conv_init.resolveTargetSpec(parsed_cfg, .auto);
    try std.testing.expectEqual(conv_init.ConversionPreset.smol135m, spec_auto.resolved_preset);
    try std.testing.expectEqual(@as(usize, 2), spec_auto.dropped_layers);
    try std.testing.expectEqualStrings("smolphoton-l2-u7", spec_auto.file_prefix);
}

test "conversion: exact SmolLM2-360M and zero-drop SmolPHOTON-360M-L2-U8 parameter counts, preset resolution, and 32-layer partition" {
    const allocator = std.testing.allocator;

    const t_cfg = teacher.TeacherConfig.smolLm2_360M();
    try t_cfg.validate();
    try std.testing.expectEqual(@as(u64, 361_821_120), t_cfg.totalParams());

    const json_360m =
        \\{
        \\  "architectures": ["LlamaForCausalLM"],
        \\  "attention_bias": false,
        \\  "attention_dropout": 0.0,
        \\  "bos_token_id": 0,
        \\  "eos_token_id": 0,
        \\  "hidden_act": "silu",
        \\  "hidden_size": 960,
        \\  "initializer_range": 0.02,
        \\  "intermediate_size": 2560,
        \\  "is_llama_config": true,
        \\  "max_position_embeddings": 8192,
        \\  "model_type": "llama",
        \\  "num_attention_heads": 15,
        \\  "num_hidden_layers": 32,
        \\  "num_key_value_heads": 5,
        \\  "pretraining_tp": 1,
        \\  "rms_norm_eps": 1e-05,
        \\  "rope_interleaved": false,
        \\  "rope_scaling": null,
        \\  "rope_theta": 100000,
        \\  "tie_word_embeddings": true,
        \\  "torch_dtype": "bfloat16",
        \\  "vocab_size": 49152
        \\}
    ;
    const parsed_cfg = try teacher.TeacherConfig.parseConfigJson(allocator, json_360m);
    try std.testing.expectEqual(@as(u64, 361_821_120), parsed_cfg.totalParams());
    try std.testing.expectEqual(@as(usize, 64), parsed_cfg.head_dim);
    try std.testing.expect(parsed_cfg.isSmolLm2_360M());

    // Automatic config.json detection AND explicit `--preset smol360m` resolve zero-drop SmolPHOTON-360M-L2-U8.
    const spec_auto = try conv_init.resolveTargetSpec(parsed_cfg, .auto);
    const spec_explicit = try conv_init.resolveTargetSpec(parsed_cfg, .smol360m);
    try std.testing.expectEqual(conv_init.ConversionPreset.smol360m, spec_auto.resolved_preset);
    try std.testing.expectEqual(conv_init.ConversionPreset.smol360m, spec_explicit.resolved_preset);
    try std.testing.expectEqual(@as(usize, 0), spec_auto.dropped_layers);
    try std.testing.expectEqual(@as(usize, 15), spec_auto.top_enc_teacher_layer);
    try std.testing.expectEqualStrings("smolphoton-360m-l2-u8", spec_auto.file_prefix);
    try std.testing.expectError(error.IncompatibleDimensions, conv_init.resolveTargetSpec(parsed_cfg, .smol135m));

    // Exact zero-drop 32-layer partition: enc[1]=0..7, enc[2]=8..15, dec[2]=16..23, dec[1]=24..31.
    try std.testing.expectEqual(@as(usize, 0), spec_auto.mapping.enc1_start);
    try std.testing.expectEqual(@as(usize, 8), spec_auto.mapping.enc2_start);
    try std.testing.expectEqual(@as(usize, 16), spec_auto.mapping.dec2_start);
    try std.testing.expectEqual(@as(usize, 24), spec_auto.mapping.dec1_start);
    try std.testing.expectEqual(@as(usize, 8), spec_auto.mapping.layers_per_stack);

    // Exact total parameter count (428,188,800) via both param_count and canonical RFRT v1 manifest!
    const p_cfg = spec_auto.target_cfg;
    try p_cfg.validate();
    try std.testing.expectEqual(@as(usize, 240), p_cfg.d_0_enc);
    try std.testing.expectEqual(@as(usize, 960), p_cfg.d_model);
    try std.testing.expectEqual(@as(usize, 2560), p_cfg.d_ff);
    try std.testing.expectEqual(@as(usize, 15), p_cfg.n_heads);
    try std.testing.expectEqual(@as(usize, 5), p_cfg.n_kv_heads);
    try std.testing.expectEqual(@as(usize, 8), p_cfg.n_layers);

    const breakdown = try photon.param_count.compute(&p_cfg);
    try std.testing.expectEqual(conv_init.SMOLPHOTON_360M_L2_U8_EXACT_PARAMS, breakdown.total);
    try std.testing.expectEqual(@as(u64, 428_434_564), breakdown.total);

    const meta = try generation.configToMeta(&p_cfg, 8192);
    var manifest = try model.generateExpectedManifest(allocator, &meta);
    defer manifest.deinit();
    try std.testing.expectEqual(@as(u64, 428_434_564), try manifest.totalParameters());

    // Exact lower-encoder releasable count (90,456,000): enc_embed (11,796,480) + enc[1] 8 layers (78,658,560) + norm (960).
    var lower_enc_params: u64 = 0;
    for (manifest.tensors) |t| {
        if (t.group == .lower_encoder) {
            lower_enc_params += @intCast(t.shape.numel() catch unreachable);
        }
    }
    try std.testing.expectEqual(conv_init.SMOLPHOTON_360M_L2_U8_LOWER_ENCODER_PARAMS, lower_enc_params);
    try std.testing.expectEqual(@as(u64, 90_456_000), lower_enc_params);
    // Resident decode params (337,978,564) are strictly fewer than the 361,821,120-param dense teacher!
    try std.testing.expectEqual(@as(u64, 337_978_564), breakdown.total - lower_enc_params);
    try std.testing.expect(breakdown.total - lower_enc_params < t_cfg.totalParams());

    // Exact Arm B adapter count (19,428,484):
    // enc_embed (11,796,480) + chunker[2] (3,691,200) + conv[1] (1,845,120) + conv[2] (1,845,120) + start_latent (960) + 4*final_norm (3,840) + lightning_indexer (245,764).
    const expected_adapters: u64 = breakdown.enc_embed +
        breakdown.levels[1].chunker +
        breakdown.levels[0].converter +
        breakdown.levels[1].converter +
        breakdown.start_latent +
        4 * @as(u64, p_cfg.d_model) +
        breakdown.lightning_indexer;
    try std.testing.expectEqual(conv_init.SMOLPHOTON_360M_L2_U8_ADAPTER_PARAMS, expected_adapters);
    try std.testing.expectEqual(@as(u64, 19_428_484), expected_adapters);

    // Generic LlamaForCausalLM auto-detection (e.g. 24-layer custom teacher -> zero-drop n_layers=6/stack).
    const generic_cfg = teacher.TeacherConfig{
        .vocab_size = 32000,
        .d_model = 512,
        .d_ff = 1536,
        .n_heads = 8,
        .n_kv_heads = 4,
        .head_dim = 64,
        .n_layers = 24,
        .rope_theta = 500000.0,
        .norm_eps = 1e-5,
        .tie_word_embeddings = false,
    };
    const generic_spec = try conv_init.resolveTargetSpec(generic_cfg, .auto);
    try std.testing.expectEqual(conv_init.ConversionPreset.auto, generic_spec.resolved_preset);
    try std.testing.expectEqual(@as(usize, 6), generic_spec.target_cfg.n_layers);
    try std.testing.expectEqual(@as(usize, 128), generic_spec.target_cfg.d_0_enc);
    try std.testing.expectEqual(@as(usize, 0), generic_spec.dropped_layers);
    try std.testing.expectEqual(@as(usize, 11), generic_spec.top_enc_teacher_layer);

    // Zero-drop layer cloning verification on a tiny 8-layer teacher (`n_layers=2` per stack, 0 dropped).
    const tiny8_cfg = teacher.TeacherConfig{
        .vocab_size = 48,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 8,
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .tie_word_embeddings = true,
    };
    var tw8 = try teacher.TeacherWeights.allocZeroed(allocator, tiny8_cfg);
    defer tw8.deinit();
    var rng = reference.DeterministicRng.init(360);
    for (try tw8.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.1);
    @memset(try tw8.final_norm.asSliceMut(f32), 1.0);
    for (tw8.layers, 0..) |*lay, li| {
        @memset(try lay.attn_norm.asSliceMut(f32), 1.0);
        @memset(try lay.ffn_norm.asSliceMut(f32), 1.0);
        @memset(try lay.w_q.asSliceMut(f32), @as(f32, @floatFromInt(li + 1)) * 0.125);
        @memset(try lay.w_k.asSliceMut(f32), 0.01);
        @memset(try lay.w_v.asSliceMut(f32), 0.01);
        @memset(try lay.w_o.asSliceMut(f32), 0.01);
        @memset(try lay.w_gate.asSliceMut(f32), 0.01);
        @memset(try lay.w_up.asSliceMut(f32), 0.01);
        @memset(try lay.w_down.asSliceMut(f32), 0.01);
    }
    const spec8 = try conv_init.resolveTargetSpec(tiny8_cfg, .auto);
    try std.testing.expectEqual(@as(usize, 0), spec8.dropped_layers);
    var pw8 = try conv_init.initPhotonFromTeacher(allocator, &tw8, spec8.target_cfg, .{
        .seed = 42,
        .use_svd_enc_embed = true,
        .num_threads = 2,
    });
    defer pw8.deinit();
    // Every teacher layer 0..7 is preserved contiguously across enc[1], enc[2], dec[2], dec[1]!
    try std.testing.expectEqual(@as(f32, 0.125), (try pw8.levels[0].encoder.layers[0].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.250), (try pw8.levels[0].encoder.layers[1].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.375), (try pw8.levels[1].encoder.layers[0].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.500), (try pw8.levels[1].encoder.layers[1].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.625), (try pw8.levels[1].decoder.layers[0].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.750), (try pw8.levels[1].decoder.layers[1].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.875), (try pw8.levels[0].decoder.layers[0].w_q.asSliceConst(f32))[0]);
    try std.testing.expectEqual(@as(f32, 1.000), (try pw8.levels[0].decoder.layers[1].w_q.asSliceConst(f32))[0]);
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

fn maxAbsVal(s: []const f32) f32 {
    var m: f32 = 0.0;
    for (s) |v| {
        const a = @abs(v);
        if (a > m) m = a;
    }
    return m;
}

fn checkMaskedGradParity(
    mask: *const calibrate.TrainableMask,
    cpu_g: *const calibrate.MaskedGrads,
    gpu_g: *const photon.PhotonWeights,
    tol: f32,
) !void {
    // 1. Embeddings, LM Head, Start Latent
    if (mask.enc_embed) {
        try std.testing.expect(maxSliceDiff(cpu_g.enc_embed.?, try gpu_g.enc_embed.asSliceConst(f32)) <= tol);
    } else {
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gpu_g.enc_embed.asSliceConst(f32)));
    }
    if (mask.dec_embed) {
        try std.testing.expect(maxSliceDiff(cpu_g.dec_embed.?, try gpu_g.dec_embed.asSliceConst(f32)) <= tol);
    } else {
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gpu_g.dec_embed.asSliceConst(f32)));
    }
    if (mask.lm_head) {
        try std.testing.expect(maxSliceDiff(cpu_g.lm_head.?, try gpu_g.lm_head.asSliceConst(f32)) <= tol);
    } else {
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gpu_g.lm_head.asSliceConst(f32)));
    }
    if (gpu_g.start_latent) |*sl| {
        if (mask.start_latent) {
            try std.testing.expect(maxSliceDiff(cpu_g.start_latent.?, try sl.asSliceConst(f32)) <= tol);
        } else {
            try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try sl.asSliceConst(f32)));
        }
    }

    // 2. Per-level chunker, encoder layers, converter, decoder layers, final norms
    for (gpu_g.levels, cpu_g.levels, 0..) |*gl, *cl, lvl| {
        switch (gl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*gc| {
                if (mask.chunker[lvl]) {
                    try std.testing.expect(maxSliceDiff(cl.chunker_norm.?, try gc.norm_weight.asSliceConst(f32)) <= tol);
                    try std.testing.expect(maxSliceDiff(cl.chunker_proj_w.?, try gc.proj_weight.asSliceConst(f32)) <= tol);
                    try std.testing.expect(maxSliceDiff(cl.chunker_proj_b.?, try gc.proj_bias.asSliceConst(f32)) <= tol);
                } else {
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.norm_weight.asSliceConst(f32)));
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.proj_weight.asSliceConst(f32)));
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.proj_bias.asSliceConst(f32)));
                }
            },
            .pos_linear => |*gc| {
                if (mask.chunker[lvl]) {
                    try std.testing.expect(maxSliceDiff(cl.chunker_pos.?, try gc.pos_emb.asSliceConst(f32)) <= tol);
                    try std.testing.expect(maxSliceDiff(cl.chunker_proj_w.?, try gc.proj_weight.asSliceConst(f32)) <= tol);
                    try std.testing.expect(maxSliceDiff(cl.chunker_proj_b.?, try gc.proj_bias.asSliceConst(f32)) <= tol);
                } else {
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.pos_emb.asSliceConst(f32)));
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.proj_weight.asSliceConst(f32)));
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.proj_bias.asSliceConst(f32)));
                }
            },
            .linear => |*gc| {
                if (mask.chunker[lvl]) {
                    try std.testing.expect(maxSliceDiff(cl.chunker_proj_w.?, try gc.proj_weight.asSliceConst(f32)) <= tol);
                    try std.testing.expect(maxSliceDiff(cl.chunker_proj_b.?, try gc.proj_bias.asSliceConst(f32)) <= tol);
                } else {
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.proj_weight.asSliceConst(f32)));
                    try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gc.proj_bias.asSliceConst(f32)));
                }
            },
        }

        for (gl.encoder.layers, cl.enc_layers, 0..) |*g_lay, *maybe_c_lay, li| {
            if (mask.isEncLayerTrainable(lvl, li)) {
                const c_lay = &maybe_c_lay.*.?;
                try std.testing.expect(maxSliceDiff(c_lay.attn_norm, try g_lay.attn_norm.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_q, try g_lay.w_q.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_k, try g_lay.w_k.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_v, try g_lay.w_v.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_o, try g_lay.w_o.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.ffn_norm, try g_lay.ffn_norm.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_gate, try g_lay.w_gate.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_up, try g_lay.w_up.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_down, try g_lay.w_down.asSliceConst(f32)) <= tol);
            } else {
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.attn_norm.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_q.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_k.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_v.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_o.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.ffn_norm.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_gate.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_up.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_down.asSliceConst(f32)));
            }
        }
        if (mask.enc_final_norm[lvl]) {
            try std.testing.expect(maxSliceDiff(cl.enc_final_norm.?, try gl.encoder.final_norm.asSliceConst(f32)) <= tol);
        } else {
            try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gl.encoder.final_norm.asSliceConst(f32)));
        }

        if (mask.converter[lvl]) {
            try std.testing.expect(maxSliceDiff(cl.conv_w.?, try gl.converter.weight.asSliceConst(f32)) <= tol);
            try std.testing.expect(maxSliceDiff(cl.conv_b.?, try gl.converter.bias.asSliceConst(f32)) <= tol);
        } else {
            try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gl.converter.weight.asSliceConst(f32)));
            try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gl.converter.bias.asSliceConst(f32)));
        }

        for (gl.decoder.layers, cl.dec_layers, 0..) |*g_lay, *maybe_c_lay, li| {
            if (mask.isDecLayerTrainable(lvl, li)) {
                const c_lay = &maybe_c_lay.*.?;
                try std.testing.expect(maxSliceDiff(c_lay.attn_norm, try g_lay.attn_norm.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_q, try g_lay.w_q.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_k, try g_lay.w_k.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_v, try g_lay.w_v.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_o, try g_lay.w_o.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.ffn_norm, try g_lay.ffn_norm.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_gate, try g_lay.w_gate.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_up, try g_lay.w_up.asSliceConst(f32)) <= tol);
                try std.testing.expect(maxSliceDiff(c_lay.w_down, try g_lay.w_down.asSliceConst(f32)) <= tol);
            } else {
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.attn_norm.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_q.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_k.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_v.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_o.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.ffn_norm.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_gate.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_up.asSliceConst(f32)));
                try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try g_lay.w_down.asSliceConst(f32)));
            }
        }
        if (mask.dec_final_norm[lvl]) {
            try std.testing.expect(maxSliceDiff(cl.dec_final_norm.?, try gl.decoder.final_norm.asSliceConst(f32)) <= tol);
        } else {
            try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gl.decoder.final_norm.asSliceConst(f32)));
        }
    }
}

test "conversion metal: dense teacher forward parity & Phase 1/Phase 2 CPU-vs-Metal distillation gradient parity (<= 1e-4, zero leaks)" {
    const allocator = std.testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var tw = try makeTinyTeacher(allocator, 2026);
    defer tw.deinit();

    const seq0 = [_]u32{ 1, 7, 13, 2, 19, 31, 4, 8, 25, 11, 3, 17, 29, 6, 14, 9 };
    const seq1 = [_]u32{ 5, 18, 2, 27, 10, 3, 22, 15, 8, 33, 12, 1, 40, 7, 16, 20 };
    const batch = [_][]const u32{ &seq0, &seq1 };
    const v = tw.config.vocab_size;

    // 1. Dense Teacher GPU forwardLogits + evalTeacherTokenNll + empirical layer mean parity vs CPU (`<= 1e-4`).
    {
        var t_runner = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &photon_kernels, null, &tw);
        defer t_runner.deinit();

        const cpu_logits0 = try allocator.alloc(f32, seq0.len * v);
        defer allocator.free(cpu_logits0);
        const cpu_logits1 = try allocator.alloc(f32, seq1.len * v);
        defer allocator.free(cpu_logits1);
        try teacher.forwardLogits(allocator, &tw, &seq0, cpu_logits0, 2);
        try teacher.forwardLogits(allocator, &tw, &seq1, cpu_logits1, 2);

        const gpu_logits = try t_runner.forwardBatchLogits(&batch);
        try std.testing.expect(maxSliceDiff(cpu_logits0, gpu_logits.data[0 .. seq0.len * v]) <= 1e-4);
        try std.testing.expect(maxSliceDiff(cpu_logits1, gpu_logits.data[seq0.len * v .. 2 * seq0.len * v]) <= 1e-4);

        const cpu_eval = try teacher.evalTeacherTokenNll(allocator, &tw, &batch, 2);
        const gpu_eval = try t_runner.evalTeacherTokenNllMetal(&batch, 2);
        try std.testing.expect(@abs(cpu_eval.token_nll - gpu_eval.token_nll) <= 1e-4);
        try std.testing.expectEqual(cpu_eval.total_targets, gpu_eval.total_targets);

        const cpu_mean = try teacher.computeEmpiricalLayerMean(allocator, &tw, &batch, 3, 2);
        defer allocator.free(cpu_mean);
        const gpu_mean = try t_runner.computeEmpiricalLayerMeanMetal(&batch, 3);
        defer allocator.free(gpu_mean);
        try std.testing.expect(maxSliceDiff(cpu_mean, gpu_mean) <= 1e-4);
    }

    // 2. Partition student from teacher and precompute deterministic top-K teacher targets
    const target_cfg = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
    var student_w = try conv_init.initPhotonFromTeacher(allocator, &tw, target_cfg, .{
        .seed = 42,
        .use_svd_enc_embed = true,
        .num_threads = 2,
    });
    defer student_w.deinit();

    var distill_cache = try calibrate.precomputeTeacherDistillCache(allocator, &tw, &batch, 2.0, 16, 2);
    defer distill_cache.deinit();

    const distill_cfg = calibrate.DistillLossConfig{
        .lambda_ce = 0.5,
        .lambda_kl = 0.5,
        .temperature = 2.0,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
    };

    // 3. Phase 1 Parity: Frozen-Backbone Adapters Only (`armBAdaptersOnly`) -> exact 0.0 backbone grad + <= 1e-4 adapter grad!
    {
        const p1_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
        var cpu_grads = try calibrate.MaskedGrads.allocZeroed(allocator, &target_cfg, &p1_mask);
        defer cpu_grads.deinit();
        var gpu_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer gpu_grads.deinit();

        const cpu_res = try calibrate.photonForwardBackwardDistill(
            allocator,
            &student_w,
            &cpu_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
        );
        const gpu_res = try metal_distill.photonForwardBackwardDistillMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_w,
            &p1_mask,
            &gpu_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
        );

        try std.testing.expect(@abs(cpu_res.token_nll - gpu_res.token_nll) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.kl_loss - gpu_res.kl_loss) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.rec_loss - gpu_res.rec_loss) <= 1e-4);
        try checkMaskedGradParity(&p1_mask, &cpu_grads, &gpu_grads, 1e-4);
    }

    // 4. Phase 2 Parity (All Backbone Unfrozen, Vocab Frozen) AND (100% Unfrozen including Vocab)
    //    Verified across BOTH top-K teacher KL AND full-vocab online GPU teacher KL!
    const unfreeze_modes = [_]bool{ false, true };
    for (unfreeze_modes) |unfreeze_vocab| {
        const p2_mask = calibrate.TrainableMask.phase2FullBackbone(&target_cfg, unfreeze_vocab);
        var cpu_grads = try calibrate.MaskedGrads.allocZeroed(allocator, &target_cfg, &p2_mask);
        defer cpu_grads.deinit();
        var gpu_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer gpu_grads.deinit();

        const cpu_res = try calibrate.photonForwardBackwardDistill(
            allocator,
            &student_w,
            &cpu_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
        );
        const gpu_res = try metal_distill.photonForwardBackwardDistillMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_w,
            &p2_mask,
            &gpu_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
        );

        try std.testing.expect(@abs(cpu_res.token_nll - gpu_res.token_nll) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.kl_loss - gpu_res.kl_loss) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.rec_loss - gpu_res.rec_loss) <= 1e-4);
        try checkMaskedGradParity(&p2_mask, &cpu_grads, &gpu_grads, 1e-4);
    }

    // 5. Full-Vocab Online GPU Teacher KL parity: verify online full-vocab KL matches CPU top-V (K == vocab_size)!
    {
        const full_mask = calibrate.TrainableMask.phase2FullBackbone(&target_cfg, true);
        var full_cache = try calibrate.precomputeTeacherDistillCache(allocator, &tw, &batch, 2.0, v, 2);
        defer full_cache.deinit();

        var cpu_grads = try calibrate.MaskedGrads.allocZeroed(allocator, &target_cfg, &full_mask);
        defer cpu_grads.deinit();
        const cpu_res = try calibrate.photonForwardBackwardDistill(
            allocator,
            &student_w,
            &cpu_grads,
            &seq0,
            full_cache.windowIds(0),
            full_cache.windowProbs(0),
            full_cache.top_k,
            distill_cfg,
            1.0,
        );

        var t_runner = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &photon_kernels, null, &tw);
        defer t_runner.deinit();
        var engine = try metal_distill.MetalDistillEngine.init(allocator, &device, &train_kernels, &photon_kernels, null, target_cfg);
        defer engine.deinit();
        try engine.params.uploadWeights(&student_w);
        engine.params.zeroAllGrads();

        const single_batch = [_][]const u32{&seq0};
        const t_logits = try t_runner.forwardBatchLogits(&single_batch);
        const gpu_res = try engine.forwardBackwardBatchDistill(
            &single_batch,
            &full_mask,
            .{ .online_teacher_logits = t_logits.slice },
            distill_cfg,
            1.0,
            true,
        );
        var gpu_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer gpu_grads.deinit();
        try engine.params.downloadAllGrads(&gpu_grads);

        try std.testing.expect(@abs(cpu_res.token_nll - gpu_res.token_nll) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.kl_loss - gpu_res.kl_loss) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.rec_loss - gpu_res.rec_loss) <= 1e-4);
        try checkMaskedGradParity(&full_mask, &cpu_grads, &gpu_grads, 1e-4);
    }

    // 6. End-to-End 2-Stage Metal Distillation Loop (Phase 1 frozen exact 0.0 + Phase 2 loss reduction)
    {
        var t_runner = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &photon_kernels, null, &tw);
        defer t_runner.deinit();

        var p1_w = try student_w.clone(allocator);
        defer p1_w.deinit();
        const p1_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
        const p1_sum = try metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &p1_w,
            p1_mask,
            &batch,
            &t_runner,
            null,
            &batch,
            .{
                .steps = 6,
                .batch_size = 2,
                .seed = 301,
                .adapter_lr = 5e-3,
                .min_lr = 1e-3,
                .backbone_lr_scale = 0.0,
                .warmup_steps = 1,
                .distill = distill_cfg,
                .log_every = 0,
            },
            null,
        );
        try std.testing.expect(p1_sum.final_step_nll < p1_sum.initial_step_nll);
        // Frozen weights strictly untouched after Phase 1 GPU AdamW updates!
        try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try student_w.lm_head.asSliceConst(f32), try p1_w.lm_head.asSliceConst(f32)));
        try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
            try student_w.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
            try p1_w.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
        ));

        // Phase 2 unfrozen GPU distillation updates backbone & lowers NLL further
        var p2_w = try p1_w.clone(allocator);
        defer p2_w.deinit();
        const p2_mask = calibrate.TrainableMask.phase2FullBackbone(&target_cfg, false);
        const p2_sum = try metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &p2_w,
            p2_mask,
            &batch,
            &t_runner,
            null,
            &batch,
            .{
                .steps = 6,
                .batch_size = 2,
                .seed = 302,
                .adapter_lr = 3e-3,
                .min_lr = 5e-4,
                .backbone_lr_scale = 0.25,
                .warmup_steps = 1,
                .distill = distill_cfg,
                .log_every = 0,
            },
            null,
        );
        try std.testing.expect(p2_sum.final_step_nll < p2_sum.initial_step_nll);
        try std.testing.expect(maxSliceDiff(
            try p1_w.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
            try p2_w.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
        ) > 0.0);
        try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(try p1_w.lm_head.asSliceConst(f32), try p2_w.lm_head.asSliceConst(f32)));
    }

    // 7. Strict zero Metal buffer leak verification!
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn checkAllFinite(s: []const f32) bool {
    for (s) |v| {
        if (!std.math.isFinite(v)) return false;
    }
    return true;
}

test "conversion metal: BF16-NAX mixed-precision L=2 PHOTON distillation parity vs FP32 & --resume RFRT v1 round-trip" {
    const allocator = std.testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    if (device.info.supports_apple10 and device.info.supports_metal4 and device.info.supports_bfloat16) {
        try std.testing.expect(train_kernels.hasBf16Nax());
    }
    if (!train_kernels.hasBf16Nax()) {
        return;
    }

    var tw = try makeTinyTeacher(allocator, 3030);
    defer tw.deinit();

    const seq0 = [_]u32{ 1, 7, 13, 2, 19, 31, 4, 8, 25, 11, 3, 17, 29, 6, 14, 9 };
    const seq1 = [_]u32{ 5, 18, 2, 27, 10, 3, 22, 15, 8, 33, 12, 1, 40, 7, 16, 20 };
    const batch = [_][]const u32{ &seq0, &seq1 };

    // 1. Online BF16-NAX dense teacher logits vs FP32 teacher logits
    {
        var t_f32 = try metal_distill.MetalTeacherRunner.initWithPrecision(allocator, &device, &train_kernels, &photon_kernels, null, &tw, .f32);
        defer t_f32.deinit();
        var t_bf16 = try metal_distill.MetalTeacherRunner.initWithPrecision(allocator, &device, &train_kernels, &photon_kernels, null, &tw, .bf16_nax);
        defer t_bf16.deinit();

        try std.testing.expectEqual(metal_distill.TrainPrecision.bf16_nax, t_bf16.precision);

        const f32_logits = try t_f32.forwardBatchLogits(&batch);
        const bf16_logits = try t_bf16.forwardBatchLogits(&batch);
        try std.testing.expect(checkAllFinite(bf16_logits.data));
        try std.testing.expect(maxSliceDiff(f32_logits.data, bf16_logits.data) <= 5e-2);

        const eval_f32 = try t_f32.evalTeacherTokenNllMetal(&batch, 2);
        const eval_bf16 = try t_bf16.evalTeacherTokenNllMetal(&batch, 2);
        try std.testing.expect(@abs(eval_f32.token_nll - eval_bf16.token_nll) <= 2e-2);
    }

    // 2. Single-step L=2 PHOTON BF16-NAX vs FP32 distillation parity (both Phase 1 frozen & Phase 2 unfrozen vocab)
    const target_cfg = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
    var student_w = try conv_init.initPhotonFromTeacher(allocator, &tw, target_cfg, .{
        .seed = 42,
        .use_svd_enc_embed = true,
        .num_threads = 2,
    });
    defer student_w.deinit();

    var distill_cache = try calibrate.precomputeTeacherDistillCache(allocator, &tw, &batch, 2.0, 16, 2);
    defer distill_cache.deinit();

    const distill_cfg = calibrate.DistillLossConfig{
        .lambda_ce = 0.5,
        .lambda_kl = 0.5,
        .temperature = 2.0,
        .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
    };

    // Phase 1: frozen backbone exact 0.0 under BF16-NAX + close loss/grads vs FP32
    {
        const p1_mask = calibrate.TrainableMask.armBAdaptersOnly(&target_cfg);
        var f32_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer f32_grads.deinit();
        var bf16_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer bf16_grads.deinit();

        const r_f32 = try metal_distill.photonForwardBackwardDistillMetalWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_w,
            &p1_mask,
            &f32_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
            .f32,
        );
        const r_bf16 = try metal_distill.photonForwardBackwardDistillMetalWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_w,
            &p1_mask,
            &bf16_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
            .bf16_nax,
        );

        try std.testing.expect(@abs(r_f32.token_nll - r_bf16.token_nll) <= 2e-2);
        try std.testing.expect(@abs(r_f32.kl_loss - r_bf16.kl_loss) <= 2e-2);
        try std.testing.expect(@abs(r_f32.rec_loss - r_bf16.rec_loss) <= 2e-2);

        // Frozen layers strictly 0.0 under BF16-NAX
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try bf16_grads.lm_head.asSliceConst(f32)));
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try bf16_grads.dec_embed.asSliceConst(f32)));
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try bf16_grads.levels[0].decoder.layers[0].w_q.asSliceConst(f32)));
        // Trainable adapter grads match FP32 closely and are finite
        try std.testing.expect(checkAllFinite(try bf16_grads.levels[0].converter.weight.asSliceConst(f32)));
        try std.testing.expect(maxSliceDiff(
            try f32_grads.levels[0].converter.weight.asSliceConst(f32),
            try bf16_grads.levels[0].converter.weight.asSliceConst(f32),
        ) <= 2e-2);
    }

    // Phase 2 (unfrozen vocab): BF16-NAX step parity vs FP32
    {
        const p2_mask = calibrate.TrainableMask.phase2FullBackbone(&target_cfg, true);
        var f32_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer f32_grads.deinit();
        var bf16_grads = try photon.PhotonWeights.allocZeroed(allocator, target_cfg);
        defer bf16_grads.deinit();

        const r_f32 = try metal_distill.photonForwardBackwardDistillMetalWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_w,
            &p2_mask,
            &f32_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
            .f32,
        );
        const r_bf16 = try metal_distill.photonForwardBackwardDistillMetalWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_w,
            &p2_mask,
            &bf16_grads,
            &seq0,
            distill_cache.windowIds(0),
            distill_cache.windowProbs(0),
            distill_cache.top_k,
            distill_cfg,
            1.0,
            .bf16_nax,
        );

        try std.testing.expect(@abs(r_f32.token_nll - r_bf16.token_nll) <= 2e-2);
        try std.testing.expect(@abs(r_f32.kl_loss - r_bf16.kl_loss) <= 2e-2);
        try std.testing.expect(@abs(r_f32.rec_loss - r_bf16.rec_loss) <= 2e-2);
        try std.testing.expect(checkAllFinite(try bf16_grads.lm_head.asSliceConst(f32)));
        try std.testing.expect(maxSliceDiff(
            try f32_grads.lm_head.asSliceConst(f32),
            try bf16_grads.lm_head.asSliceConst(f32),
        ) <= 2e-2);
        try std.testing.expect(maxSliceDiff(
            try f32_grads.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
            try bf16_grads.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
        ) <= 2e-2);
    }

    // 3. End-to-End BF16-NAX Distillation + RFRT v1 `--resume` Checkpoint Round-Trip
    {
        var t_bf16 = try metal_distill.MetalTeacherRunner.initWithPrecision(allocator, &device, &train_kernels, &photon_kernels, null, &tw, .bf16_nax);
        defer t_bf16.deinit();

        var part1_w = try student_w.clone(allocator);
        defer part1_w.deinit();

        const full_vocab_mask = calibrate.TrainableMask.phase2FullBackbone(&target_cfg, true);
        const s1 = try metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &part1_w,
            full_vocab_mask,
            &batch,
            &t_bf16,
            null,
            &batch,
            .{
                .steps = 5,
                .batch_size = 2,
                .seed = 401,
                .adapter_lr = 4e-3,
                .min_lr = 1e-3,
                .backbone_lr_scale = 0.25,
                .vocab_lr_scale = 0.15,
                .warmup_steps = 1,
                .distill = distill_cfg,
                .log_every = 0,
                .precision = .bf16_nax,
            },
            null,
        );
        try std.testing.expect(s1.final_step_nll < s1.initial_step_nll);
        // Verify unfrozen vocab updated with differential LR
        try std.testing.expect(maxSliceDiff(try student_w.lm_head.asSliceConst(f32), try part1_w.lm_head.asSliceConst(f32)) > 0.0);
        try std.testing.expect(maxSliceDiff(try student_w.dec_embed.asSliceConst(f32), try part1_w.dec_embed.asSliceConst(f32)) > 0.0);

        // Save to validated RFRT v1 bytes & reload (simulating --resume <checkpoint.rfrt>)
        const ckpt_bytes = try generation.saveWeightsToBytes(allocator, &part1_w, .{
            .provenance_seed = 401,
            .max_seq_len = 256,
        });
        defer allocator.free(ckpt_bytes);

        var resumed = try generation.loadWeightsFromBytes(allocator, ckpt_bytes);
        defer resumed.deinit();
        try std.testing.expect(!resumed.provenance.is_synthetic_fixture);
        try std.testing.expect(!resumed.weights.is_synthetic_fixture);

        // Exact starting loss verification before resuming!
        var eval_eng = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, &device, &train_kernels, &photon_kernels, null, target_cfg, .f32);
        defer eval_eng.deinit();
        try eval_eng.uploadWeights(&part1_w);
        const eval_before_save = try eval_eng.evalWindowsMetal(&batch, distill_cfg.loss_cfg, 2);
        try eval_eng.uploadWeights(&resumed.weights);
        const eval_after_reload = try eval_eng.evalWindowsMetal(&batch, distill_cfg.loss_cfg, 2);
        try std.testing.expect(@abs(eval_before_save.token_nll - eval_after_reload.token_nll) <= 1e-6);
        try std.testing.expect(@abs(eval_before_save.rec_loss - eval_after_reload.rec_loss) <= 1e-6);

        // Resume BF16-NAX distillation seamlessly for 5 more steps & confirm continued decrease!
        const s2 = try metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &resumed.weights,
            full_vocab_mask,
            &batch,
            &t_bf16,
            null,
            &batch,
            .{
                .steps = 5,
                .batch_size = 2,
                .seed = 402,
                .adapter_lr = 3e-3,
                .min_lr = 5e-4,
                .backbone_lr_scale = 0.25,
                .vocab_lr_scale = 0.15,
                .warmup_steps = 1,
                .distill = distill_cfg,
                .log_every = 0,
                .precision = .bf16_nax,
            },
            null,
        );
        try std.testing.expect(s2.val_eval.token_nll < eval_after_reload.token_nll);
    }

    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "conversion: U-Net layer mapping & smol135m-l1 exact param/layer-map accounting" {
    const allocator = std.testing.allocator;

    // 1. SmolLM2-135M (30L) L=2 U-Net layer mapping
    const t135 = teacher.TeacherConfig.smolLm2_135M();
    const spec_unet = try conv_init.resolveTargetSpecWithLayerMap(t135, .smol135m, .unet);
    try std.testing.expectEqual(conv_init.LayerMapMode.unet, spec_unet.mapping.mode);
    try std.testing.expectEqual(@as(usize, 2), spec_unet.dropped_layers);
    try std.testing.expectEqual(@as(u64, conv_init.SMOLPHOTON_L2_U7_EXACT_PARAMS), (try photon.param_count.compute(&spec_unet.target_cfg)).total);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 26, 27, 28, 29 }, spec_unet.mapping.dec1Slice());
    try std.testing.expectEqualSlices(usize, &.{ 3, 4, 5, 6, 7, 8, 9 }, spec_unet.mapping.enc1Slice());
    try std.testing.expectEqualSlices(usize, &.{ 10, 11, 12, 13, 14, 15, 16 }, spec_unet.mapping.enc2Slice());
    try std.testing.expectEqualSlices(usize, &.{ 17, 18, 19, 20, 21, 22, 23 }, spec_unet.mapping.dec2Slice());

    // 2. SmolLM2-360M (32L) L=2 U-Net zero-drop layer mapping
    const t360 = teacher.TeacherConfig.smolLm2_360M();
    const spec_360_unet = try conv_init.resolveTargetSpecWithLayerMap(t360, .smol360m, .unet);
    try std.testing.expectEqual(@as(usize, 0), spec_360_unet.dropped_layers);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 28, 29, 30, 31 }, spec_360_unet.mapping.dec1Slice());
    try std.testing.expectEqualSlices(usize, &.{ 4, 5, 6, 7, 8, 9, 10, 11 }, spec_360_unet.mapping.enc1Slice());
    try std.testing.expectEqualSlices(usize, &.{ 12, 13, 14, 15, 16, 17, 18, 19 }, spec_360_unet.mapping.enc2Slice());
    try std.testing.expectEqualSlices(usize, &.{ 20, 21, 22, 23, 24, 25, 26, 27 }, spec_360_unet.mapping.dec2Slice());

    // 3. smol135m-l1 (L=1, C=[4], R=[2], 15L/15L, zero dropped layers) exact param accounting
    const spec_l1 = try conv_init.resolveTargetSpecWithLayerMap(t135, .smol135m_l1, .sequential);
    try std.testing.expectEqual(@as(usize, 1), spec_l1.target_cfg.num_levels);
    try std.testing.expectEqual(@as(usize, 4), spec_l1.target_cfg.chunk_sizes[0]);
    try std.testing.expectEqual(@as(usize, 2), spec_l1.target_cfg.prefix_lens[0]);
    try std.testing.expectEqual(@as(usize, 144), spec_l1.target_cfg.d_0_enc);
    try std.testing.expectEqual(@as(usize, 576), spec_l1.target_cfg.d_model);
    try std.testing.expectEqual(@as(usize, 15), spec_l1.target_cfg.n_layers);
    try std.testing.expectEqual(@as(usize, 0), spec_l1.dropped_layers);
    try std.testing.expectEqual(@as(usize, 14), spec_l1.top_enc_teacher_layer);
    try std.testing.expectEqual(@as(u64, conv_init.SMOLPHOTON_L1_U15_EXACT_PARAMS), (try photon.param_count.compute(&spec_l1.target_cfg)).total);
    for (0..15) |i| {
        try std.testing.expectEqual(i, spec_l1.mapping.enc1_layers[i]);
        try std.testing.expectEqual(15 + i, spec_l1.mapping.dec1_layers[i]);
    }

    // 4. Verify actual tensor copy under `unet` and `L=1` on tiny teacher
    var tw = try makeTinyTeacher(allocator, 4040);
    defer tw.deinit();

    const cfg_l2 = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
    var w_unet = try conv_init.initPhotonFromTeacher(allocator, &tw, cfg_l2, .{
        .seed = 42,
        .layer_map_mode = .unet,
        .num_threads = 2,
    });
    defer w_unet.deinit();
    // For N=10, n=2: dec[1]={0, 9}, enc[1]={1, 2}, enc[2]={3, 4}, dec[2]={5, 6} (drops 7, 8)
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try tw.layers[0].w_q.asSliceConst(f32),
        try w_unet.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try tw.layers[9].w_q.asSliceConst(f32),
        try w_unet.levels[0].decoder.layers[1].w_q.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try tw.layers[1].w_q.asSliceConst(f32),
        try w_unet.levels[0].encoder.layers[0].w_q.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try tw.layers[5].w_q.asSliceConst(f32),
        try w_unet.levels[1].decoder.layers[0].w_q.asSliceConst(f32),
    ));

    const cfg_l1 = try conv_init.buildL1TargetConfig(tw.config, 4, 4, 2);
    var w_l1 = try conv_init.initPhotonFromTeacher(allocator, &tw, cfg_l1, .{
        .seed = 42,
        .num_threads = 2,
    });
    defer w_l1.deinit();
    try std.testing.expectEqual((try photon.param_count.compute(&cfg_l1)).total, w_l1.totalParams());
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try tw.layers[0].w_q.asSliceConst(f32),
        try w_l1.levels[0].encoder.layers[0].w_q.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
        try tw.layers[6].w_q.asSliceConst(f32),
        try w_l1.levels[0].decoder.layers[0].w_q.asSliceConst(f32),
    ));
}

test "conversion: FP64 Cholesky Ridge Init synthetic linear recovery & end-to-end Metal adapter init" {
    const allocator = std.testing.allocator;

    // 1. Exact synthetic linear system Y = X @ W_true^T + b_true
    const n_samp: usize = 96;
    const in_d: usize = 16;
    const out_d: usize = 12;

    var rng = reference.DeterministicRng.init(5050);
    const x = try allocator.alloc(f32, n_samp * in_d);
    defer allocator.free(x);
    const w_true = try allocator.alloc(f32, out_d * in_d);
    defer allocator.free(w_true);
    const b_true = try allocator.alloc(f32, out_d);
    defer allocator.free(b_true);
    const y = try allocator.alloc(f32, n_samp * out_d);
    defer allocator.free(y);

    for (x) |*v| v.* = rng.nextNormal(1.0);
    for (w_true) |*v| v.* = rng.nextNormal(0.5);
    for (b_true) |*v| v.* = rng.nextNormal(0.3);
    teacher.linearForwardSimd(x, w_true, b_true, n_samp, in_d, out_d, y);

    const w_hat = try allocator.alloc(f32, out_d * in_d);
    defer allocator.free(w_hat);
    const b_hat = try allocator.alloc(f32, out_d);
    defer allocator.free(b_hat);

    const metrics = try conv_init.solveRidgeRegression(allocator, x, y, n_samp, in_d, out_d, 1e-6, w_hat, b_hat);
    try std.testing.expect(metrics.mse_before_centered > 1.0);
    try std.testing.expect(metrics.mse_after < 1e-6);
    try std.testing.expect(maxSliceDiff(w_true, w_hat) < 1e-3);
    try std.testing.expect(maxSliceDiff(b_true, b_hat) < 1e-3);

    // 2. End-to-end Metal Ridge Init on tiny L=2 and L=1 models (zero buffer leaks!)
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    {
        var tw = try makeTinyTeacher(allocator, 5051);
        defer tw.deinit();
        var t_runner = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &photon_kernels, null, &tw);
        defer t_runner.deinit();

        const seq0 = [_]u32{ 1, 7, 13, 2, 19, 31, 4, 8, 25, 11, 3, 17, 29, 6, 14, 9, 2, 15, 23, 5, 10, 18, 27, 4, 12, 20, 28, 3, 11, 21, 30, 8 };
        const seq1 = [_]u32{ 5, 18, 2, 27, 10, 3, 22, 15, 8, 33, 12, 1, 40, 7, 16, 20, 6, 13, 24, 9, 17, 26, 35, 11, 19, 29, 38, 14, 21, 31, 41, 2 };
        const cal_wins = [_][]const u32{ &seq0, &seq1 };

        const cfg_l2 = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
        const map_l2 = try conv_init.computeLayerMappingWithMode(tw.config.n_layers, 2, 2, .sequential);
        var w_l2 = try conv_init.initPhotonFromTeacher(allocator, &tw, cfg_l2, .{ .seed = 77, .num_threads = 2 });
        defer w_l2.deinit();

        const rep_l2 = try metal_distill.ridgeInitAdaptersMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &t_runner,
            &w_l2,
            map_l2,
            &cal_wins,
            0.05,
            .f32,
            null,
        );
        try std.testing.expect(rep_l2.chunker2_metrics != null);
        try std.testing.expect(rep_l2.conv2_metrics != null);
        try std.testing.expect(rep_l2.chunker2_metrics.?.mse_after < rep_l2.chunker2_metrics.?.mse_before_centered);
        try std.testing.expect(rep_l2.conv2_metrics.?.mse_after < rep_l2.conv2_metrics.?.mse_before_centered);
        try std.testing.expect(rep_l2.conv1_metrics.mse_after < rep_l2.conv1_metrics.mse_before_centered);

        const cfg_l1 = try conv_init.buildL1TargetConfig(tw.config, 4, 4, 2);
        const map_l1 = try conv_init.computeLayerMappingWithMode(tw.config.n_layers, 4, 1, .sequential);
        var w_l1 = try conv_init.initPhotonFromTeacher(allocator, &tw, cfg_l1, .{ .seed = 78, .num_threads = 2 });
        defer w_l1.deinit();

        const rep_l1 = try metal_distill.ridgeInitAdaptersMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &t_runner,
            &w_l1,
            map_l1,
            &cal_wins,
            0.05,
            .f32,
            null,
        );
        try std.testing.expect(rep_l1.chunker2_metrics == null);
        try std.testing.expect(rep_l1.conv2_metrics == null);
        try std.testing.expect(rep_l1.conv1_metrics.mse_after < rep_l1.conv1_metrics.mse_before_centered);
    }

    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "conversion metal: Stage-0 hidden-state alignment CPU-vs-Metal gradient parity (<= 1e-4) & online Top-K KL parity" {
    const allocator = std.testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    {
        var tw = try makeTinyTeacher(allocator, 6060);
        defer tw.deinit();

        const seq0 = [_]u32{ 1, 7, 13, 2, 19, 31, 4, 8, 25, 11, 3, 17, 29, 6, 14, 9 };
        const seq1 = [_]u32{ 5, 18, 2, 27, 10, 3, 22, 15, 8, 33, 12, 1, 40, 7, 16, 20 };
        const batch = [_][]const u32{ &seq0, &seq1 };

        var t_runner = try metal_distill.MetalTeacherRunner.init(allocator, &device, &train_kernels, &photon_kernels, null, &tw);
        defer t_runner.deinit();

        // 1. Stage-0 CPU-vs-Metal gradient parity on L=2 (with all 4 hidden taps + L_rec, skipping lm_head!)
        const cfg_l2 = try conv_init.buildL2TargetConfig(tw.config, 2, 4, 4, 2, 2);
        const map_l2 = try conv_init.computeLayerMappingWithMode(tw.config.n_layers, 2, 2, .sequential);
        var student_l2 = try conv_init.initPhotonFromTeacher(allocator, &tw, cfg_l2, .{ .seed = 81, .num_threads = 2 });
        defer student_l2.deinit();

        const single_batch = [_][]const u32{&seq0};
        const tap_spec = metal_distill.TeacherTapSpec{
            .tap_e1 = map_l2.enc1LastTeacherLayer(),
            .tap_e2 = map_l2.enc2LastTeacherLayer(),
            .tap_d2 = map_l2.dec2LastTeacherLayer(),
            .norm_intermediate_taps = true,
        };
        const t_h = try t_runner.forwardBatchHiddenStates(&single_batch, tap_spec);

        const s0_mask = calibrate.TrainableMask.phase2FullBackbone(&cfg_l2, false);
        const s0_loss_cfg = calibrate.HiddenAlignLossConfig{
            .w_mse = 1.0,
            .w_cos = 1.0,
            .aux_enc1_weight = 0.05,
            .aux_enc2_weight = 0.05,
            .aux_dec2_weight = 0.05,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
        };

        var cpu_grads = try calibrate.MaskedGrads.allocZeroed(allocator, &cfg_l2, &s0_mask);
        defer cpu_grads.deinit();
        var gpu_grads = try photon.PhotonWeights.allocZeroed(allocator, cfg_l2);
        defer gpu_grads.deinit();

        const cpu_res = try calibrate.photonForwardBackwardHiddenAlign(
            allocator,
            &student_l2,
            &cpu_grads,
            &seq0,
            t_h.h_final.data,
            t_h.h_e1.?.data,
            t_h.h_e2.?.data,
            t_h.h_d2.?.data,
            s0_loss_cfg,
            1.0,
        );
        const gpu_res = try metal_distill.photonForwardBackwardHiddenAlignMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_l2,
            &s0_mask,
            &gpu_grads,
            &seq0,
            t_h.h_final.data,
            t_h.h_e1.?.data,
            t_h.h_e2.?.data,
            t_h.h_d2.?.data,
            s0_loss_cfg,
            1.0,
        );

        try std.testing.expect(@abs(cpu_res.final_mse - gpu_res.final_mse) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.final_cos_dist - gpu_res.final_cos_dist) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.aux_loss - gpu_res.aux_loss) <= 1e-4);
        try std.testing.expect(@abs(cpu_res.rec_loss - gpu_res.rec_loss) <= 1e-4);
        try std.testing.expectEqual(@as(f32, 0.0), maxAbsVal(try gpu_grads.lm_head.asSliceConst(f32)));
        try checkMaskedGradParity(&s0_mask, &cpu_grads, &gpu_grads, 1e-4);

        // 2. Stage-0 CPU-vs-Metal gradient parity on L=1
        const cfg_l1 = try conv_init.buildL1TargetConfig(tw.config, 4, 4, 2);
        const map_l1 = try conv_init.computeLayerMappingWithMode(tw.config.n_layers, 4, 1, .sequential);
        var student_l1 = try conv_init.initPhotonFromTeacher(allocator, &tw, cfg_l1, .{ .seed = 82, .num_threads = 2 });
        defer student_l1.deinit();

        const tap_l1 = metal_distill.TeacherTapSpec{
            .tap_e1 = map_l1.enc1LastTeacherLayer(),
            .tap_e2 = null,
            .tap_d2 = null,
            .norm_intermediate_taps = true,
        };
        const t_h1 = try t_runner.forwardBatchHiddenStates(&single_batch, tap_l1);
        const s0_mask_l1 = calibrate.TrainableMask.phase2FullBackbone(&cfg_l1, false);
        var cpu_g1 = try calibrate.MaskedGrads.allocZeroed(allocator, &cfg_l1, &s0_mask_l1);
        defer cpu_g1.deinit();
        var gpu_g1 = try photon.PhotonWeights.allocZeroed(allocator, cfg_l1);
        defer gpu_g1.deinit();

        const cpu_r1 = try calibrate.photonForwardBackwardHiddenAlign(
            allocator,
            &student_l1,
            &cpu_g1,
            &seq0,
            t_h1.h_final.data,
            t_h1.h_e1.?.data,
            null,
            null,
            s0_loss_cfg,
            1.0,
        );
        const gpu_r1 = try metal_distill.photonForwardBackwardHiddenAlignMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &student_l1,
            &s0_mask_l1,
            &gpu_g1,
            &seq0,
            t_h1.h_final.data,
            t_h1.h_e1.?.data,
            null,
            null,
            s0_loss_cfg,
            1.0,
        );
        try std.testing.expect(@abs(cpu_r1.final_mse - gpu_r1.final_mse) <= 1e-4);
        try std.testing.expect(@abs(cpu_r1.final_cos_dist - gpu_r1.final_cos_dist) <= 1e-4);
        try checkMaskedGradParity(&s0_mask_l1, &cpu_g1, &gpu_g1, 1e-4);

        // 3. End-to-end Stage-0 hidden alignment loop reduces hidden MSE & cosine distance while keeping lm_head untouched
        var s0_w = try student_l2.clone(allocator);
        defer s0_w.deinit();
        const s0_sum = try metal_distill.calibrateStage0HiddenMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &s0_w,
            s0_mask,
            &batch,
            &t_runner,
            &batch,
            .{
                .steps = 8,
                .batch_size = 2,
                .seed = 601,
                .adapter_lr = 5e-3,
                .min_lr = 1e-3,
                .backbone_lr_scale = 0.25,
                .warmup_steps = 1,
                .loss = s0_loss_cfg,
                .tap_spec = tap_spec,
                .log_every = 0,
                .eval_every = 0,
                .precision = .f32,
            },
            null,
        );
        try std.testing.expect(s0_sum.final_mse < s0_sum.initial_mse);
        try std.testing.expect(s0_sum.final_cos_dist < s0_sum.initial_cos_dist);
        try std.testing.expectEqual(@as(f32, 0.0), maxSliceDiff(
            try student_l2.lm_head.asSliceConst(f32),
            try s0_w.lm_head.asSliceConst(f32),
        ));

        // 4. Online GPU Top-K KL (`forwardBatchTopK` -> `cross_entropy_topk_kl_f32`) parity vs CPU `precomputeTeacherDistillCache`
        const k_test: usize = 16;
        var cpu_cache = try calibrate.precomputeTeacherDistillCache(allocator, &tw, &single_batch, 2.0, k_test, 2);
        defer cpu_cache.deinit();

        const distill_cfg = calibrate.DistillLossConfig{
            .lambda_ce = 0.5,
            .lambda_kl = 0.5,
            .temperature = 2.0,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
        };
        const p2_mask = calibrate.TrainableMask.phase2FullBackbone(&cfg_l2, true);
        var cpu_tk_grads = try calibrate.MaskedGrads.allocZeroed(allocator, &cfg_l2, &p2_mask);
        defer cpu_tk_grads.deinit();
        const cpu_tk_res = try calibrate.photonForwardBackwardDistill(
            allocator,
            &student_l2,
            &cpu_tk_grads,
            &seq0,
            cpu_cache.windowIds(0),
            cpu_cache.windowProbs(0),
            k_test,
            distill_cfg,
            1.0,
        );

        var eng = try metal_distill.MetalDistillEngine.initWithPrecision(allocator, &device, &train_kernels, &photon_kernels, null, cfg_l2, .f32);
        defer eng.deinit();
        try eng.uploadWeights(&student_l2);
        eng.params.zeroAllGrads();
        const tk_gpu = try t_runner.forwardBatchTopK(&single_batch, k_test, 2.0);
        const gpu_tk_res = try eng.forwardBackwardBatchDistill(
            &single_batch,
            &p2_mask,
            .{ .online_teacher_topk = .{ .ids = tk_gpu.ids.slice, .probs = tk_gpu.probs.slice, .top_k = tk_gpu.top_k } },
            distill_cfg,
            1.0,
            true,
        );
        var gpu_tk_grads = try photon.PhotonWeights.allocZeroed(allocator, cfg_l2);
        defer gpu_tk_grads.deinit();
        try eng.params.downloadAllGrads(&gpu_tk_grads);

        try std.testing.expect(@abs(cpu_tk_res.token_nll - gpu_tk_res.token_nll) <= 1e-4);
        try std.testing.expect(@abs(cpu_tk_res.kl_loss - gpu_tk_res.kl_loss) <= 1e-4);
        try std.testing.expect(@abs(cpu_tk_res.rec_loss - gpu_tk_res.rec_loss) <= 1e-4);
        try checkMaskedGradParity(&p2_mask, &cpu_tk_grads, &gpu_tk_grads, 1e-4);
    }

    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
