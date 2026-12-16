const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const model = refract.model;
const generation = refract.generation;
const metal = refract.metal;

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

fn fillTensorZeroPaddedBf16(rng: std.Random, t: *core.HostTensor, scale: f32) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    for (slice) |*v| {
        const raw: f32 = (rng.float(f32) * 2.0 - 1.0) * scale;
        const bits: u32 = @bitCast(raw);
        v.* = @bitCast(bits & 0xFFFF_0000);
    }
}

fn copyHostTensorExact(dst: *core.HostTensor, src: *const core.HostTensor) void {
    std.debug.assert(dst.desc.dtype == src.desc.dtype);
    std.debug.assert(dst.desc.shape.eql(src.desc.shape));
    const dst_bytes = dst.rawBytesMut() catch unreachable;
    @memcpy(dst_bytes, src.rawBytesConst());
}

fn copyLayerWeightsExact(
    dst: *photon.TransformerLayerWeights,
    src: *const photon.TransformerLayerWeights,
) void {
    std.debug.assert(dst.layer_kind == src.layer_kind);
    copyHostTensorExact(&dst.attn_norm, &src.attn_norm);
    if (src.layer_kind == .linear_attention) {
        const sg = &src.gdn.?;
        const dg = &dst.gdn.?;
        copyHostTensorExact(&dg.in_proj_qkv, &sg.in_proj_qkv);
        copyHostTensorExact(&dg.in_proj_z, &sg.in_proj_z);
        copyHostTensorExact(&dg.in_proj_b, &sg.in_proj_b);
        copyHostTensorExact(&dg.in_proj_a, &sg.in_proj_a);
        copyHostTensorExact(&dg.conv1d_weight, &sg.conv1d_weight);
        copyHostTensorExact(&dg.a_log, &sg.a_log);
        copyHostTensorExact(&dg.dt_bias, &sg.dt_bias);
        copyHostTensorExact(&dg.norm_weight, &sg.norm_weight);
        copyHostTensorExact(&dg.out_proj, &sg.out_proj);
    } else {
        copyHostTensorExact(&dst.w_q, &src.w_q);
        copyHostTensorExact(&dst.w_k, &src.w_k);
        copyHostTensorExact(&dst.w_v, &src.w_v);
        copyHostTensorExact(&dst.w_o, &src.w_o);
        if (src.q_bias) |*t| copyHostTensorExact(&dst.q_bias.?, t);
        if (src.k_bias) |*t| copyHostTensorExact(&dst.k_bias.?, t);
        if (src.v_bias) |*t| copyHostTensorExact(&dst.v_bias.?, t);
        if (src.q_norm) |*t| copyHostTensorExact(&dst.q_norm.?, t);
        if (src.k_norm) |*t| copyHostTensorExact(&dst.k_norm.?, t);
    }
    copyHostTensorExact(&dst.ffn_norm, &src.ffn_norm);
    copyHostTensorExact(&dst.w_gate, &src.w_gate);
    copyHostTensorExact(&dst.w_up, &src.w_up);
    copyHostTensorExact(&dst.w_down, &src.w_down);
}

fn flipOneBit(t: *core.HostTensor, byte_index: usize) void {
    const raw = t.rawBytesMut() catch unreachable;
    raw[byte_index] ^= 0x01;
}

fn heteroL2DedupConfig() PhotonConfig {
    const mask4 = PhotonConfig.periodicGdnMask(4, 4); // [GDN, GDN, GDN, Full]
    return PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 4,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.5,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 4,
        .linear_value_head_dim = 4,
        .linear_conv_kernel_dim = 4,
    }) catch unreachable;
}

fn heteroHint8PcL2DedupConfig() PhotonConfig {
    const mask4 = PhotonConfig.periodicGdnMask(4, 4);
    return PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 256,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 64,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.25,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .linear_conv_kernel_dim = 4,
    }) catch unreachable;
}

fn initDeterministicWeights(
    allocator: std.mem.Allocator,
    cfg: PhotonConfig,
    seed: u64,
    dec_embed_bf16: bool,
) !photon.PhotonWeights {
    var w = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    fillTensorDeterministic(rng, &w.enc_embed, 0.25);
    if (dec_embed_bf16) {
        fillTensorZeroPaddedBf16(rng, &w.dec_embed, 0.25);
    } else {
        fillTensorDeterministic(rng, &w.dec_embed, 0.25);
    }
    fillTensorDeterministic(rng, &w.lm_head, 0.08);
    if (w.start_latent) |*sl| fillTensorDeterministic(rng, sl, 0.2);
    fillTensorDeterministic(rng, &w.indexer_w_q, 0.08);
    fillTensorDeterministic(rng, &w.indexer_w_k, 0.08);
    fillTensorDeterministic(rng, &w.indexer_w_head, 0.2);

    for (w.levels) |*lvl| {
        switch (lvl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                fillTensorDeterministic(rng, &cw.norm_weight, 0.5);
                fillTensorDeterministic(rng, &cw.proj_weight, 0.08);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.03);
            },
            .pos_linear => |*cw| {
                fillTensorDeterministic(rng, &cw.pos_emb, 0.1);
                fillTensorDeterministic(rng, &cw.proj_weight, 0.08);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.03);
            },
            .linear => |*cw| {
                fillTensorDeterministic(rng, &cw.proj_weight, 0.08);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.03);
            },
        }
        fillTensorDeterministic(rng, &lvl.converter.weight, 0.08);
        fillTensorDeterministic(rng, &lvl.converter.bias, 0.03);

        const stacks = [_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder };
        for (stacks) |st| {
            fillTensorDeterministic(rng, &st.final_norm, 0.5);
            for (st.layers) |*layer| {
                // Distinct attn_norm per layer by default so distinct layers do not share quick_tag.
                fillTensorDeterministic(rng, &layer.attn_norm, 0.5);
                fillTensorDeterministic(rng, &layer.ffn_norm, 0.5);
                fillTensorDeterministic(rng, &layer.w_gate, 0.08);
                fillTensorDeterministic(rng, &layer.w_up, 0.08);
                fillTensorDeterministic(rng, &layer.w_down, 0.08);
                if (layer.layer_kind == .linear_attention) {
                    const gdn = &layer.gdn.?;
                    fillTensorDeterministic(rng, &gdn.in_proj_qkv, 0.08);
                    fillTensorDeterministic(rng, &gdn.in_proj_z, 0.08);
                    fillTensorDeterministic(rng, &gdn.in_proj_b, 0.08);
                    fillTensorDeterministic(rng, &gdn.in_proj_a, 0.08);
                    fillTensorDeterministic(rng, &gdn.conv1d_weight, 0.2);
                    fillTensorDeterministic(rng, &gdn.a_log, 0.25);
                    fillTensorDeterministic(rng, &gdn.dt_bias, 0.15);
                    fillTensorDeterministic(rng, &gdn.norm_weight, 0.5);
                    fillTensorDeterministic(rng, &gdn.out_proj, 0.08);
                } else {
                    fillTensorDeterministic(rng, &layer.w_q, 0.08);
                    fillTensorDeterministic(rng, &layer.w_k, 0.08);
                    fillTensorDeterministic(rng, &layer.w_v, 0.08);
                    fillTensorDeterministic(rng, &layer.w_o, 0.08);
                    if (layer.q_bias) |*t| fillTensorDeterministic(rng, t, 0.03);
                    if (layer.k_bias) |*t| fillTensorDeterministic(rng, t, 0.03);
                    if (layer.v_bias) |*t| fillTensorDeterministic(rng, t, 0.03);
                    if (layer.q_norm) |*t| fillTensorDeterministic(rng, t, 0.5);
                    if (layer.k_norm) |*t| fillTensorDeterministic(rng, t, 0.5);
                }
            }
        }
    }
    return w;
}

/// Copies 10 of 12 candidate layers from `dec[1]`:
/// - `enc[1]` layers 0..3 -> exact copies of `dec[1]` layers 0..3 (4 aliased)
/// - `enc[2]` layer 0 -> `dec[1]` layer 1 (non-identity index!), layer 3 -> `dec[1]` layer 3 (2 aliased; layers 1,2 stay unique)
/// - `dec[2]` layers 0..3 -> exact copies of `dec[1]` layers 0..3 (4 aliased)
fn applyKnownAliasingPattern(w: *photon.PhotonWeights) void {
    const dec0 = &w.levels[0].decoder;
    for (0..4) |i| {
        copyLayerWeightsExact(&w.levels[0].encoder.layers[i], &dec0.layers[i]);
        copyLayerWeightsExact(&w.levels[1].decoder.layers[i], &dec0.layers[i]);
    }
    copyLayerWeightsExact(&w.levels[1].encoder.layers[0], &dec0.layers[1]);
    copyLayerWeightsExact(&w.levels[1].encoder.layers[3], &dec0.layers[3]);
}

fn expectLayerOffsetsAliasDec0(
    aliased: metal.photon_weights.LayerOffsets,
    dec0: metal.photon_weights.LayerOffsets,
    expected_dec0_idx: usize,
) !void {
    try testing.expect(aliased.aliased_in_core);
    try testing.expectEqual(@as(?usize, expected_dec0_idx), aliased.aliased_dec0_layer);
    try testing.expectEqual(dec0.layer_kind, aliased.layer_kind);
    try testing.expectEqual(dec0.attn_norm, aliased.attn_norm);
    try testing.expectEqual(dec0.ffn_norm, aliased.ffn_norm);
    try testing.expectEqual(dec0.w_gate, aliased.w_gate);
    try testing.expectEqual(dec0.w_up, aliased.w_up);
    try testing.expectEqual(dec0.w_down, aliased.w_down);
    if (dec0.layer_kind == .linear_attention) {
        try testing.expectEqual(dec0.gdn.?, aliased.gdn.?);
    } else {
        try testing.expectEqual(dec0.w_q, aliased.w_q);
        try testing.expectEqual(dec0.w_k, aliased.w_k);
        try testing.expectEqual(dec0.w_v, aliased.w_v);
        try testing.expectEqual(dec0.w_o, aliased.w_o);
        try testing.expectEqual(dec0.q_norm, aliased.q_norm);
        try testing.expectEqual(dec0.k_norm, aliased.k_norm);
    }
}

test "AWSP-P5-G4-WEIGHTS-CPU-1: Bit-exact layer aliasing on FP32 & HINT8-PC RFRT and PhotonWeights reduces unique bytes with 0-byte drift" {
    const allocator = testing.allocator;

    // Part A: In-memory PhotonWeights (both .f32 and .i8_row)
    {
        const cfg = heteroL2DedupConfig();
        var w = try initDeterministicWeights(allocator, cfg, 0x51A5_0001, true);
        defer w.deinit();
        applyKnownAliasingPattern(&w);

        for ([_]metal.photon_weights.WeightPrecision{ .f32, .i8_row }) |prec| {
            var plan_nodedup = try MetalPhotonWeights.LayoutPlan.initWithOptions(allocator, &cfg, prec, &w, false);
            defer plan_nodedup.deinit(allocator);
            var plan_dedup = try MetalPhotonWeights.LayoutPlan.initWithOptions(allocator, &cfg, prec, &w, true);
            defer plan_dedup.deinit(allocator);

            try testing.expectEqual(@as(usize, 0), plan_nodedup.aliased_layer_count);
            try testing.expectEqual(@as(u64, 0), plan_nodedup.aliasedBytesSaved());
            try testing.expectEqual(@as(usize, 10), plan_dedup.aliased_layer_count);
            try testing.expect(plan_dedup.aliasedBytesSaved() > 0);

            const logical_nodedup = try plan_nodedup.logicalWeightBytes(&cfg);
            const logical_dedup = try plan_dedup.logicalWeightBytes(&cfg);
            const unique_dedup = try plan_dedup.uniqueWeightBytes(&cfg);
            try testing.expectEqual(logical_nodedup, logical_dedup);
            try testing.expectEqual(logical_nodedup, unique_dedup + plan_dedup.aliasedBytesSaved());
            try testing.expect(plan_dedup.lowerLogicalBufferBytes() < plan_nodedup.lowerLogicalBufferBytes());
            try testing.expect(plan_dedup.coreLogicalBufferBytes() < plan_nodedup.coreLogicalBufferBytes());
            try testing.expect(plan_dedup.dec_embed_bf16_lossless_eligible);

            // Verify exact offset aliasing (including non-identity enc[2].layer[0] -> dec[1].layer[1])
            const dec0_layers = plan_dedup.decoder_offsets[0].layers;
            for (0..4) |i| {
                try testing.expect(!dec0_layers[i].aliased_in_core);
                try expectLayerOffsetsAliasDec0(plan_dedup.lower_encoder_offsets[0].layers[i], dec0_layers[i], i);
                try expectLayerOffsetsAliasDec0(plan_dedup.decoder_offsets[1].layers[i], dec0_layers[i], i);
            }
            try expectLayerOffsetsAliasDec0(plan_dedup.top_encoder_offset.layers[0], dec0_layers[1], 1);
            try testing.expect(!plan_dedup.top_encoder_offset.layers[1].aliased_in_core);
            try testing.expect(!plan_dedup.top_encoder_offset.layers[2].aliased_in_core);
            try expectLayerOffsetsAliasDec0(plan_dedup.top_encoder_offset.layers[3], dec0_layers[3], 3);

            // Pack into CPU staging buffers and verify aliased core bytes match non-dedup bytes bit-for-bit
            const lower_dedup_buf = try allocator.alloc(u8, plan_dedup.lowerLogicalBufferBytes());
            defer allocator.free(lower_dedup_buf);
            const core_dedup_buf = try allocator.alloc(u8, plan_dedup.coreLogicalBufferBytes());
            defer allocator.free(core_dedup_buf);
            try plan_dedup.packFromPhotonWeights(allocator, &cfg, prec, &w, lower_dedup_buf, core_dedup_buf);

            const lower_ref_buf = try allocator.alloc(u8, plan_nodedup.lowerLogicalBufferBytes());
            defer allocator.free(lower_ref_buf);
            const core_ref_buf = try allocator.alloc(u8, plan_nodedup.coreLogicalBufferBytes());
            defer allocator.free(core_ref_buf);
            try plan_nodedup.packFromPhotonWeights(allocator, &cfg, prec, &w, lower_ref_buf, core_ref_buf);

            const attn_norm_bytes = cfg.d_model * @sizeOf(f32);
            const enc0_l0_ref_off: usize = @intCast(plan_nodedup.lower_encoder_offsets[0].layers[0].attn_norm);
            const enc0_l0_aliased_off: usize = @intCast(plan_dedup.lower_encoder_offsets[0].layers[0].attn_norm);
            try testing.expectEqualSlices(
                u8,
                lower_ref_buf[enc0_l0_ref_off .. enc0_l0_ref_off + attn_norm_bytes],
                core_dedup_buf[enc0_l0_aliased_off .. enc0_l0_aliased_off + attn_norm_bytes],
            );

            const top_l0_ref_off: usize = @intCast(plan_nodedup.top_encoder_offset.layers[0].w_down.data);
            const top_l0_aliased_off: usize = @intCast(plan_dedup.top_encoder_offset.layers[0].w_down.data);
            const w_down_bytes: usize = if (prec.isQuantizedI8())
                cfg.d_model * cfg.d_ff
            else
                cfg.d_model * cfg.d_ff * @sizeOf(f32);
            try testing.expectEqualSlices(
                u8,
                core_ref_buf[top_l0_ref_off .. top_l0_ref_off + w_down_bytes],
                core_dedup_buf[top_l0_aliased_off .. top_l0_aliased_off + w_down_bytes],
            );
        }
    }

    // Part B: Serialized canonical HINT8-PC RFRT checkpoint via CheckpointReader
    {
        const cfg = heteroHint8PcL2DedupConfig();
        var w = try initDeterministicWeights(allocator, cfg, 0x51A5_0002, true);
        defer w.deinit();
        applyKnownAliasingPattern(&w);

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();

        const ckpt_name = "p5_g4_hint8pc_dedup.rfrt";
        try generation.weights_io.saveWeightsToFile(allocator, &w, tmp.dir, testing.io, ckpt_name, .{
            .provenance_seed = 4201,
            .quantize_hint8 = true,
            .hint8_format = .pc,
        });

        var reader = try model.CheckpointReader.openFile(allocator, tmp.dir, testing.io, ckpt_name);
        defer reader.deinit();
        try testing.expect(reader.hasHint8Weights());

        var plan_nodedup = try MetalPhotonWeights.LayoutPlan.initForReaderWithOptions(allocator, &cfg, .f32, &reader, false);
        defer plan_nodedup.deinit(allocator);
        var plan_dedup = try MetalPhotonWeights.LayoutPlan.initForReaderWithOptions(allocator, &cfg, .f32, &reader, true);
        defer plan_dedup.deinit(allocator);

        try testing.expectEqual(@as(usize, 10), plan_dedup.aliased_layer_count);
        try testing.expectEqual(try plan_nodedup.logicalWeightBytes(&cfg), try plan_dedup.logicalWeightBytes(&cfg));
        try testing.expectEqual(
            try plan_nodedup.logicalWeightBytes(&cfg),
            (try plan_dedup.uniqueWeightBytes(&cfg)) + plan_dedup.aliasedBytesSaved(),
        );
        try testing.expect(plan_dedup.lower_encoder_offsets[0].has_hint8);
        try testing.expect(plan_dedup.top_encoder_offset.has_hint8);
        try testing.expect(plan_dedup.decoder_offsets[0].has_hint8);
        try testing.expect(plan_dedup.decoder_offsets[1].has_hint8);
        try testing.expect(plan_dedup.dec_embed_bf16_lossless_eligible);

        // Parameter accounting invariant used by uploadFromCheckpointReader must match meta.totalParameters()
        const start_latent_omit: u64 = if (cfg.start_latent_mode == .zeros) cfg.d_model * @sizeOf(f32) else 0;
        const expected_lm_params = (plan_dedup.lower_builder.fp32_reference_bytes +
            (plan_dedup.core_builder.fp32_reference_bytes - start_latent_omit) +
            plan_dedup.aliased_fp32_reference_bytes) / @sizeOf(f32);
        try testing.expectEqual(try reader.meta().totalParameters(), expected_lm_params);

        // Pack and verify HINT8-PC payload bytes at aliased offsets match non-dedup bytes bit-for-bit
        const lower_dedup_buf = try allocator.alloc(u8, plan_dedup.lowerLogicalBufferBytes());
        defer allocator.free(lower_dedup_buf);
        const core_dedup_buf = try allocator.alloc(u8, plan_dedup.coreLogicalBufferBytes());
        defer allocator.free(core_dedup_buf);
        try plan_dedup.packFromCheckpointReader(allocator, &cfg, .f32, &reader, lower_dedup_buf, core_dedup_buf);

        const lower_ref_buf = try allocator.alloc(u8, plan_nodedup.lowerLogicalBufferBytes());
        defer allocator.free(lower_ref_buf);
        const core_ref_buf = try allocator.alloc(u8, plan_nodedup.coreLogicalBufferBytes());
        defer allocator.free(core_ref_buf);
        try plan_nodedup.packFromCheckpointReader(allocator, &cfg, .f32, &reader, lower_ref_buf, core_ref_buf);

        const q_w_bytes = try core.quant.hint8WeightBytes(cfg.qProjOutDim(), cfg.d_model);
        const dec1_l3_ref_off: usize = @intCast(plan_nodedup.decoder_offsets[1].layers[3].w_q.data);
        const dec1_l3_aliased_off: usize = @intCast(plan_dedup.decoder_offsets[1].layers[3].w_q.data);
        try testing.expect(plan_dedup.decoder_offsets[1].layers[3].w_q.is_hint8_pc);
        try testing.expectEqualSlices(
            u8,
            core_ref_buf[dec1_l3_ref_off .. dec1_l3_ref_off + q_w_bytes],
            core_dedup_buf[dec1_l3_aliased_off .. dec1_l3_aliased_off + q_w_bytes],
        );
    }
}

test "AWSP-P5-G4-WEIGHTS-CPU-2: Single 1-bit flip in any tensor prevents aliasing (fail-closed across quick_tag and deep tensors)" {
    const allocator = testing.allocator;
    const cfg = heteroL2DedupConfig();
    var w = try initDeterministicWeights(allocator, cfg, 0x51A5_0003, false);
    defer w.deinit();

    // Start with all 12 candidate layers (enc[1], enc[2], dec[2]) identical to dec[1]
    const dec0 = &w.levels[0].decoder;
    for (0..4) |i| {
        copyLayerWeightsExact(&w.levels[0].encoder.layers[i], &dec0.layers[i]);
        copyLayerWeightsExact(&w.levels[1].encoder.layers[i], &dec0.layers[i]);
        copyLayerWeightsExact(&w.levels[1].decoder.layers[i], &dec0.layers[i]);
    }

    // Mutate 1 single bit in 4 different layers:
    // 1. attn_norm (rejected at quick_tag)
    flipOneBit(&w.levels[0].encoder.layers[0].attn_norm, 0);
    // 2. deep GDN tensor dt_bias (passes quick_tag, rejected by full SHA-256 + byte-equality!)
    flipOneBit(&w.levels[0].encoder.layers[1].gdn.?.dt_bias, 3);
    // 3. deep full-attn FFN tensor w_down (passes quick_tag, rejected by full SHA-256 + byte-equality!)
    flipOneBit(&w.levels[1].encoder.layers[3].w_down, 17);
    // 4. deep full-attn q_norm (passes quick_tag, rejected by full SHA-256 + byte-equality!)
    flipOneBit(&w.levels[1].decoder.layers[3].q_norm.?, 5);

    // Verify fail-closed on in-memory PhotonWeights path
    {
        var plan = try MetalPhotonWeights.LayoutPlan.initWithOptions(allocator, &cfg, .f32, &w, true);
        defer plan.deinit(allocator);

        try testing.expectEqual(@as(usize, 8), plan.aliased_layer_count);
        try testing.expect(!plan.lower_encoder_offsets[0].layers[0].aliased_in_core);
        try testing.expect(!plan.lower_encoder_offsets[0].layers[1].aliased_in_core);
        try testing.expect(plan.lower_encoder_offsets[0].layers[2].aliased_in_core);
        try testing.expect(plan.lower_encoder_offsets[0].layers[3].aliased_in_core);

        try testing.expect(plan.top_encoder_offset.layers[0].aliased_in_core);
        try testing.expect(plan.top_encoder_offset.layers[1].aliased_in_core);
        try testing.expect(plan.top_encoder_offset.layers[2].aliased_in_core);
        try testing.expect(!plan.top_encoder_offset.layers[3].aliased_in_core);

        try testing.expect(plan.decoder_offsets[1].layers[0].aliased_in_core);
        try testing.expect(plan.decoder_offsets[1].layers[1].aliased_in_core);
        try testing.expect(plan.decoder_offsets[1].layers[2].aliased_in_core);
        try testing.expect(!plan.decoder_offsets[1].layers[3].aliased_in_core);
    }

    // Verify identical fail-closed behavior on serialized RFRT CheckpointReader path
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const ckpt_name = "p5_g4_bitflip.rfrt";
        try generation.weights_io.saveWeightsToFile(allocator, &w, tmp.dir, testing.io, ckpt_name, .{
            .provenance_seed = 4202,
            .quantize_hint8 = false,
        });

        var reader = try model.CheckpointReader.openFile(allocator, tmp.dir, testing.io, ckpt_name);
        defer reader.deinit();

        var plan = try MetalPhotonWeights.LayoutPlan.initForReaderWithOptions(allocator, &cfg, .f32, &reader, true);
        defer plan.deinit(allocator);

        try testing.expectEqual(@as(usize, 8), plan.aliased_layer_count);
        try testing.expect(!plan.lower_encoder_offsets[0].layers[0].aliased_in_core);
        try testing.expect(!plan.lower_encoder_offsets[0].layers[1].aliased_in_core);
        try testing.expect(!plan.top_encoder_offset.layers[3].aliased_in_core);
        try testing.expect(!plan.decoder_offsets[1].layers[3].aliased_in_core);
        try testing.expect(plan.lower_encoder_offsets[0].layers[2].aliased_in_core);
        try testing.expect(plan.top_encoder_offset.layers[0].aliased_in_core);
        try testing.expect(plan.decoder_offsets[1].layers[2].aliased_in_core);
    }

    // Verify 100% quick_tag collision (all layers share identical attn_norm = 1.0) still has
    // zero false positives AND still matches the true duplicate layer at a different index.
    {
        var w_collide = try initDeterministicWeights(allocator, cfg, 0x51A5_0013, false);
        defer w_collide.deinit();
        for (w_collide.levels) |*lvl| {
            for (lvl.encoder.layers) |*l| @memset(l.attn_norm.asSliceMut(f32) catch unreachable, 1.0);
            for (lvl.decoder.layers) |*l| @memset(l.attn_norm.asSliceMut(f32) catch unreachable, 1.0);
        }
        // Only copy dec[1].layers[2] -> enc[2].layers[0] (non-identity index under full quick_tag collision)
        copyLayerWeightsExact(&w_collide.levels[1].encoder.layers[0], &w_collide.levels[0].decoder.layers[2]);

        var plan = try MetalPhotonWeights.LayoutPlan.initWithOptions(allocator, &cfg, .f32, &w_collide, true);
        defer plan.deinit(allocator);

        try testing.expectEqual(@as(usize, 1), plan.aliased_layer_count);
        try testing.expect(plan.top_encoder_offset.layers[0].aliased_in_core);
        try testing.expectEqual(@as(?usize, 2), plan.top_encoder_offset.layers[0].aliased_dec0_layer);
        try testing.expect(!plan.top_encoder_offset.layers[1].aliased_in_core);
        try testing.expect(!plan.lower_encoder_offsets[0].layers[0].aliased_in_core);
        try testing.expect(!plan.decoder_offsets[1].layers[2].aliased_in_core);
    }

    // Verify exact 1-bit flip directly inside a serialized on-disk HINT8-PC tensor payload fails closed
    {
        const pc_cfg = heteroHint8PcL2DedupConfig();
        var w_pc = try initDeterministicWeights(allocator, pc_cfg, 0x51A5_0023, true);
        defer w_pc.deinit();
        applyKnownAliasingPattern(&w_pc);

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const ckpt_name = "p5_g4_hint8pc_bitflip.rfrt";
        try generation.weights_io.saveWeightsToFile(allocator, &w_pc, tmp.dir, testing.io, ckpt_name, .{
            .provenance_seed = 4209,
            .quantize_hint8 = true,
            .hint8_format = .pc,
        });

        const raw_file = try model.readFileAllocChunked(allocator, tmp.dir, testing.io, ckpt_name, .@"64");
        defer allocator.free(raw_file);

        // Locate `level.2.decoder.layers.3.ffn.w_down` payload offset inside the RFRT buffer and flip 1 bit
        var orig_reader = try model.CheckpointReader.openBorrowed(allocator, raw_file);
        defer orig_reader.deinit();
        const target_entry = orig_reader.findEntry("level.2.decoder.layers.3.ffn.w_down").?;
        try testing.expectEqual(core.DType.hint8_pc, target_entry.dtype);
        const abs_off: usize = @intCast(orig_reader.validated.header.payload_offset + target_entry.payload_rel_offset);
        // Flip 1 bit in the last byte (inside the per-channel scale suffix of hint8_pc)
        const flip_pos = abs_off + @as(usize, @intCast(target_entry.byte_size)) - 1;
        raw_file[flip_pos] ^= 0x01;
        const new_digest = model.computeTrailerSha256(raw_file[0 .. raw_file.len - model.SHA256_SIZE]);
        @memcpy(raw_file[raw_file.len - model.SHA256_SIZE ..], &new_digest);

        var mutated_reader = try model.CheckpointReader.openBorrowed(allocator, raw_file);
        defer mutated_reader.deinit();

        var plan = try MetalPhotonWeights.LayoutPlan.initForReaderWithOptions(allocator, &pc_cfg, .f32, &mutated_reader, true);
        defer plan.deinit(allocator);

        // 10 aliased layers in applyKnownAliasingPattern minus 1 mutated layer = 9
        try testing.expectEqual(@as(usize, 9), plan.aliased_layer_count);
        try testing.expect(!plan.decoder_offsets[1].layers[3].aliased_in_core);
        try testing.expect(plan.decoder_offsets[1].layers[2].aliased_in_core);
    }
}

test "AWSP-P5-G4-WEIGHTS-CPU-3: Lossless BF16 detection & packing 0-ULP round-trip and non-zero low-16-bit rejection" {
    const allocator = testing.allocator;

    const exact_bf16_f32 = [_]f32{
        @bitCast(@as(u32, 0x0000_0000)), // +0.0
        @bitCast(@as(u32, 0x8000_0000)), // -0.0
        @bitCast(@as(u32, 0x3F80_0000)), // +1.0
        @bitCast(@as(u32, 0xBF80_0000)), // -1.0
        @bitCast(@as(u32, 0x42F6_0000)), // 123.0
        @bitCast(@as(u32, 0x7F80_0000)), // +Inf
        @bitCast(@as(u32, 0xFF80_0000)), // -Inf
        @bitCast(@as(u32, 0x0001_0000)), // zero-padded subnormal
    };

    try testing.expect(metal.photon_weights.isZeroPaddedBf16(&exact_bf16_f32));
    try testing.expect(metal.photon_weights.isZeroPaddedBf16Bytes(std.mem.sliceAsBytes(&exact_bf16_f32)));

    var packed_bf16: [exact_bf16_f32.len]u16 = undefined;
    var unpacked_f32: [exact_bf16_f32.len]f32 = undefined;
    try metal.photon_weights.packF32ToBf16Lossless(&exact_bf16_f32, &packed_bf16);
    try metal.photon_weights.unpackBf16ToF32Exact(&packed_bf16, &unpacked_f32);
    for (exact_bf16_f32, unpacked_f32) |orig, rt| {
        try testing.expectEqual(@as(u32, @bitCast(orig)), @as(u32, @bitCast(rt)));
    }

    // Non-zero low 16 bits must fail closed
    const lossy_cases = [_]u32{ 0x3F80_0001, 0x0000_0001, 0xBF80_8000, 0x3F80_0100 };
    for (lossy_cases) |bad_bits| {
        const bad = [_]f32{ @bitCast(@as(u32, 0x3F80_0000)), @bitCast(bad_bits) };
        try testing.expect(!metal.photon_weights.isZeroPaddedBf16(&bad));
        try testing.expect(!metal.photon_weights.isZeroPaddedBf16Bytes(std.mem.sliceAsBytes(&bad)));
        var dst: [2]u16 = undefined;
        try testing.expectError(error.LossyBf16Conversion, metal.photon_weights.packF32ToBf16Lossless(&bad, &dst));
    }

    // Non-multiple-of-4 raw byte length fails closed
    try testing.expect(!metal.photon_weights.isZeroPaddedBf16Bytes(&[_]u8{ 0, 0, 0 }));

    // Verify `dec_embed_bf16_lossless_eligible` flag on RFRT checkpoints (true vs 1-bit-flipped false)
    const cfg = heteroL2DedupConfig();
    var w = try initDeterministicWeights(allocator, cfg, 0x51A5_0004, true);
    defer w.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try generation.weights_io.saveWeightsToFile(allocator, &w, tmp.dir, testing.io, "bf16_ok.rfrt", .{
        .provenance_seed = 4203,
        .quantize_hint8 = false,
    });
    {
        var reader = try model.CheckpointReader.openFile(allocator, tmp.dir, testing.io, "bf16_ok.rfrt");
        defer reader.deinit();
        var plan = try MetalPhotonWeights.LayoutPlan.initForReaderWithOptions(allocator, &cfg, .f32, &reader, true);
        defer plan.deinit(allocator);
        try testing.expect(plan.dec_embed_bf16_lossless_eligible);
    }

    // Flip 1 bit in low 16 bits of dec_embed element 0 (byte 0 in little-endian f32)
    flipOneBit(&w.dec_embed, 0);
    try generation.weights_io.saveWeightsToFile(allocator, &w, tmp.dir, testing.io, "bf16_no.rfrt", .{
        .provenance_seed = 4204,
        .quantize_hint8 = false,
    });
    {
        var reader = try model.CheckpointReader.openFile(allocator, tmp.dir, testing.io, "bf16_no.rfrt");
        defer reader.deinit();
        var plan = try MetalPhotonWeights.LayoutPlan.initForReaderWithOptions(allocator, &cfg, .f32, &reader, true);
        defer plan.deinit(allocator);
        try testing.expect(!plan.dec_embed_bf16_lossless_eligible);
    }
}

test "AWSP-P5-G4-WEIGHTS-CPU-4: Lower-encoder aliasing isolates lower_encoder_group to non-aliased tensors only" {
    const allocator = testing.allocator;
    const cfg = heteroL2DedupConfig();
    var w = try initDeterministicWeights(allocator, cfg, 0x51A5_0005, true);
    defer w.deinit();
    applyKnownAliasingPattern(&w);

    var plan = try MetalPhotonWeights.LayoutPlan.initWithOptions(allocator, &cfg, .f32, &w, true);
    defer plan.deinit(allocator);

    // When all 4 layers of enc[1] alias dec[1], lower_builder holds ONLY:
    // enc_embed + chunker[0] + enc[1].final_norm (zero layer bytes!).
    const enc_embed_bytes: u64 = @intCast(cfg.vocab_size * cfg.d_0_enc * @sizeOf(f32));
    const flat_in: usize = cfg.chunk_sizes[0] * cfg.chunkerInputDim(0);
    const chunker0_bytes: u64 = switch (cfg.chunkerTypeAt(0)) {
        .concat => 0,
        .rmsnorm_linear => @intCast((flat_in + cfg.d_model * flat_in + cfg.d_model) * @sizeOf(f32)),
        .pos_linear => @intCast((flat_in + cfg.d_model * flat_in + cfg.d_model) * @sizeOf(f32)),
        .linear => @intCast((cfg.d_model * flat_in + cfg.d_model) * @sizeOf(f32)),
    };
    const final_norm_bytes: u64 = @intCast(cfg.d_model * @sizeOf(f32));
    try testing.expectEqual(enc_embed_bytes + chunker0_bytes + final_norm_bytes, plan.lowerUniqueBytes());
    try testing.expect(plan.lower_aliased_tensor_bytes > 0);

    // Every dec[1], enc[2], and dec[2] offset stays strictly within core_decode_buf bounds
    const core_limit: u64 = @intCast(plan.coreLogicalBufferBytes());
    for (plan.decoder_offsets) |st| {
        try testing.expect(st.final_norm < core_limit);
        for (st.layers) |lo| {
            try testing.expect(lo.attn_norm < core_limit);
            try testing.expect(lo.ffn_norm < core_limit);
            try testing.expect(lo.w_down.data < core_limit);
        }
    }
    try testing.expect(plan.top_encoder_offset.final_norm < core_limit);
    for (plan.top_encoder_offset.layers) |lo| {
        try testing.expect(lo.attn_norm < core_limit);
        try testing.expect(lo.w_down.data < core_limit);
    }
}

test "AWSP-P5-G4-WEIGHTS-GPU: Live Metal dedup upload, releaseLowerEncoders safety, and exact RecGen parity" {
    const allocator = testing.allocator;
    const cfg = heteroL2DedupConfig();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var cpu_w = try initDeterministicWeights(allocator, cfg, 0x51A5_0006, true);
    defer cpu_w.deinit();
    applyKnownAliasingPattern(&cpu_w);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ckpt_name = "p5_g4_gpu_dedup.rfrt";
    try generation.weights_io.saveWeightsToFile(allocator, &cpu_w, tmp.dir, testing.io, ckpt_name, .{
        .provenance_seed = 4206,
        .quantize_hint8 = false,
    });
    var reader = try model.CheckpointReader.openFile(allocator, tmp.dir, testing.io, ckpt_name);
    defer reader.deinit();

    {
        var w_nodedup = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
            .storage_mode = .shared,
            .precision = .f32,
            .dedup_identical_layers = false,
        });
        defer w_nodedup.deinit();

        var w_dedup = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
            .storage_mode = .shared,
            .precision = .f32,
            .dedup_identical_layers = true,
        });
        defer w_dedup.deinit();

        try testing.expectEqual(@as(usize, 0), w_nodedup.aliased_layer_count);
        try testing.expectEqual(@as(usize, 10), w_dedup.aliased_layer_count);
        try testing.expectEqual(w_nodedup.logical_weight_bytes, w_dedup.logical_weight_bytes);
        try testing.expectEqual(w_dedup.logical_weight_bytes, w_dedup.unique_weight_bytes + w_dedup.aliased_bytes_saved);
        try testing.expect(w_dedup.unique_weight_bytes < w_nodedup.unique_weight_bytes);
        try testing.expect(w_dedup.logicalBytes() < w_nodedup.logicalBytes());
        try testing.expect(w_dedup.dec_embed_bf16_lossless_eligible);

        // Verify enc[1] aliased GDN layer 0 and full-attn layer 3 point to core_decode_buf while final_norm stays in lower_encoder_buf
        const enc0_slices = try w_dedup.encoder(0);
        const dec0_slices = w_dedup.decoder(0);
        const enc0_l0_w = enc0_slices.layerWeights(0);
        const dec0_l0_w = dec0_slices.layerWeights(0);
        try testing.expectEqual(photon.weights.LayerKind.linear_attention, enc0_l0_w.layer_kind);
        try testing.expectEqual(dec0_l0_w.attn_norm.buffer, enc0_l0_w.attn_norm.buffer);
        try testing.expectEqual(dec0_l0_w.attn_norm.offset, enc0_l0_w.attn_norm.offset);
        try testing.expectEqual(dec0_l0_w.gdn.?.in_proj_qkv.f32.buffer, enc0_l0_w.gdn.?.in_proj_qkv.f32.buffer);
        try testing.expectEqual(dec0_l0_w.gdn.?.in_proj_qkv.f32.offset, enc0_l0_w.gdn.?.in_proj_qkv.f32.offset);

        const enc0_l3_bufs = enc0_slices.layerBuffers(3);
        const dec0_l3_bufs = dec0_slices.layerBuffers(3);
        try testing.expectEqual(dec0_l3_bufs.attn_norm.buffer, enc0_l3_bufs.attn_norm.buffer);
        try testing.expectEqual(dec0_l3_bufs.attn_norm.offset, enc0_l3_bufs.attn_norm.offset);
        try testing.expectEqual(dec0_l3_bufs.w_q.buffer, enc0_l3_bufs.w_q.buffer);
        try testing.expectEqual(dec0_l3_bufs.w_q.offset, enc0_l3_bufs.w_q.offset);
        try testing.expect(enc0_slices.finalNorm().buffer != dec0_l0_w.attn_norm.buffer);

        // Run RecGen prefill -> releaseLowerEncoders -> generate and compare logits bit-for-bit
        const prompt = [_]u32{ 3, 11, 7, 19, 2, 14, 9, 25 };
        const sess_cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 32,
            .sampling = .{ .mode = .greedy },
            .retain_encoder_for_multiturn = true,
        };

        var sess_ref = try MetalSession.init(allocator, &device, &kernels, &w_nodedup, sess_cfg);
        defer sess_ref.deinit();
        var sess_dedup = try MetalSession.init(allocator, &device, &kernels, &w_dedup, sess_cfg);
        defer sess_dedup.deinit();

        try sess_ref.prefill(&prompt);
        try sess_dedup.prefill(&prompt);
        try testing.expectEqualSlices(f32, try sess_ref.nextLogits(), try sess_dedup.nextLogits());

        // Release lower encoders on dedup weights and verify accounting + idempotency + post-release safety
        const expected_lower_unique = w_dedup.lower_encoder_unique_bytes;
        const expected_core_unique = w_dedup.core_decode_unique_bytes;
        const expected_aliased_saved = w_dedup.aliased_bytes_saved;
        const rel1 = sess_dedup.releaseLowerEncodersAndWeights(&w_dedup);
        try testing.expectEqual(expected_lower_unique, rel1.weights.tensor_bytes_released);
        try testing.expect(rel1.weights.allocated_bytes_released > 0);
        try testing.expectEqual(@as(u64, 0), w_dedup.lower_encoder_unique_bytes);
        try testing.expectEqual(expected_core_unique, w_dedup.unique_weight_bytes);
        try testing.expectEqual(expected_core_unique, w_dedup.tensorBytes());
        try testing.expectEqual(expected_aliased_saved, w_dedup.aliased_bytes_saved);
        try testing.expectError(error.LowerEncodersReleased, w_dedup.encEmbed());
        try testing.expectError(error.LowerEncodersReleased, w_dedup.encoder(0));

        // Idempotent second release
        const rel2 = w_dedup.releaseLowerEncoders();
        try testing.expectEqual(@as(u64, 0), rel2.allocated_bytes_released);
        try testing.expectEqual(@as(u64, 0), rel2.tensor_bytes_released);

        _ = sess_ref.releaseLowerEncodersAndWeights(&w_nodedup);

        var res_ref = try sess_ref.generate(allocator, .{
            .max_new_tokens = 6,
            .capture_pre_sample_logits = true,
        });
        defer res_ref.deinit();
        var res_dedup = try sess_dedup.generate(allocator, .{
            .max_new_tokens = 6,
            .capture_pre_sample_logits = true,
        });
        defer res_dedup.deinit();

        try testing.expectEqualSlices(u32, res_ref.tokens, res_dedup.tokens);
        try testing.expectEqualSlices(f32, res_ref.pre_sample_logits.?, res_dedup.pre_sample_logits.?);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
