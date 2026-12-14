const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const model = refract.model;
const generation = refract.generation;

fn writeU32Le(buf: []u8, offset: usize, value: u32) void {
    std.mem.writeInt(u32, buf[offset..][0..4], value, .little);
}

fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len and a.len > 0);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    const denom = @max(@sqrt(na) * @sqrt(nb), 1e-12);
    return dot / denom;
}

/// Tiny L=2 heterogeneous `[GDN, GDN, GDN, Full]` config for fast CPU oracle verification.
fn tinyHeteroL2Config() photon.PhotonConfig {
    const mask4 = photon.PhotonConfig.periodicGdnMask(4, 4); // 0b0111 = [GDN, GDN, GDN, Full]
    return photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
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
        .partial_rotary_factor = 0.5, // rotary_dim = 4 < head_dim = 8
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

/// Tiny L=2 heterogeneous `[GDN, GDN, GDN, Full]` config with `d_model = 256` (`K % 256 == 0`)
/// to exercise canonical on-disk `HINT8-PC` packing & round-trip validation.
fn tinyHeteroHint8L2Config() photon.PhotonConfig {
    const mask4 = photon.PhotonConfig.periodicGdnMask(4, 4);
    return photon.PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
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
        .partial_rotary_factor = 0.25, // rotary_dim = 16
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

fn initDeterministicHeteroWeights(
    allocator: std.mem.Allocator,
    cfg: photon.PhotonConfig,
    seed: u64,
) !photon.PhotonWeights {
    var w = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    fillTensorDeterministic(rng, &w.enc_embed, 0.25);
    fillTensorDeterministic(rng, &w.dec_embed, 0.25);
    fillTensorDeterministic(rng, &w.lm_head, 0.25);
    if (w.start_latent) |*sl| fillTensorDeterministic(rng, sl, 0.25);
    fillTensorDeterministic(rng, &w.indexer_w_q, 0.2);
    fillTensorDeterministic(rng, &w.indexer_w_k, 0.2);
    fillTensorConst(&w.indexer_w_head, 1.0 / @as(f32, @floatFromInt(cfg.lightning_indexer_heads)));

    for (w.levels) |*lvl| {
        switch (lvl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                fillTensorConst(&cw.norm_weight, 1.0);
                fillTensorDeterministic(rng, &cw.proj_weight, 0.15);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.05);
            },
            .pos_linear => |*cw| {
                fillTensorDeterministic(rng, &cw.pos_emb, 0.1);
                fillTensorDeterministic(rng, &cw.proj_weight, 0.15);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.05);
            },
            .linear => |*cw| {
                fillTensorDeterministic(rng, &cw.proj_weight, 0.15);
                fillTensorDeterministic(rng, &cw.proj_bias, 0.05);
            },
        }
        fillTensorDeterministic(rng, &lvl.converter.weight, 0.15);
        fillTensorDeterministic(rng, &lvl.converter.bias, 0.05);

        const stacks = [_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder };
        for (stacks) |st| {
            fillTensorConst(&st.final_norm, 1.0);
            for (st.layers) |*layer| {
                fillTensorConst(&layer.attn_norm, 1.0);
                fillTensorConst(&layer.ffn_norm, 1.0);
                fillTensorDeterministic(rng, &layer.w_gate, 0.15);
                fillTensorDeterministic(rng, &layer.w_up, 0.15);
                fillTensorDeterministic(rng, &layer.w_down, 0.15);
                if (layer.layer_kind == .linear_attention) {
                    const gdn = &layer.gdn.?;
                    fillTensorDeterministic(rng, &gdn.in_proj_qkv, 0.15);
                    fillTensorDeterministic(rng, &gdn.in_proj_z, 0.15);
                    fillTensorDeterministic(rng, &gdn.in_proj_b, 0.15);
                    fillTensorDeterministic(rng, &gdn.in_proj_a, 0.15);
                    fillTensorDeterministic(rng, &gdn.conv1d_weight, 0.25);
                    fillTensorDeterministic(rng, &gdn.a_log, 0.3);
                    fillTensorDeterministic(rng, &gdn.dt_bias, 0.2);
                    fillTensorConst(&gdn.norm_weight, 1.0);
                    fillTensorDeterministic(rng, &gdn.out_proj, 0.15);
                } else {
                    fillTensorDeterministic(rng, &layer.w_q, 0.15);
                    fillTensorDeterministic(rng, &layer.w_k, 0.15);
                    fillTensorDeterministic(rng, &layer.w_v, 0.15);
                    fillTensorDeterministic(rng, &layer.w_o, 0.15);
                    if (layer.q_bias) |*t| fillTensorDeterministic(rng, t, 0.05);
                    if (layer.k_bias) |*t| fillTensorDeterministic(rng, t, 0.05);
                    if (layer.v_bias) |*t| fillTensorDeterministic(rng, t, 0.05);
                    if (layer.q_norm) |*t| fillTensorConst(t, 1.0);
                    if (layer.k_norm) |*t| fillTensorConst(t, 1.0);
                }
            }
        }
    }

    return w;
}

test "HETERO-1: DType.hint8_pc ABI, sizing, and pack/dequant round-trip" {
    const allocator = testing.allocator;

    try testing.expectEqual(@as(u8, 9), @intFromEnum(core.DType.hint8_pc));
    try testing.expectEqual(core.DType.hint8_pc, try core.DType.fromTag(9));
    try testing.expectEqual(core.DType.hint8_pc, try core.DType.fromName("hint8_pc"));
    try testing.expectEqualStrings("hint8_pc", core.DType.hint8_pc.name());
    try testing.expectEqual(@as(usize, 1), core.DType.hint8_pc.byteSize());
    try testing.expectEqual(@alignOf(f32), core.DType.hint8_pc.alignment());
    try testing.expect(!core.DType.hint8_pc.isFloatingPoint());
    try testing.expect(!core.DType.hint8_pc.isSignedInteger());
    try testing.expect(!core.DType.hint8_pc.isUnsignedInteger());
    try testing.expect(core.DType.hint8_pc.isBlockQuantized());

    try testing.expect(core.DType.hint8_pc.isValidShapeForDType(&.{ 32, 256 }));
    try testing.expect(core.DType.hint8_pc.isValidShapeForDType(&.{ 64, 512 }));
    try testing.expect(!core.DType.hint8_pc.isValidShapeForDType(&.{256}));
    try testing.expect(!core.DType.hint8_pc.isValidShapeForDType(&.{ 32, 128 }));
    try testing.expect(!core.DType.hint8_pc.isValidShapeForDType(&.{ 0, 256 }));
    try testing.expect(!core.DType.hint8_pc.isValidShapeForDType(&.{ 1, 32, 256 }));

    // Exact byte formula: N * K + N * 4
    try testing.expectEqual(
        try core.quant.hint8PcTotalBytes(64, 512),
        try core.DType.hint8_pc.tensorByteSize(&.{ 64, 512 }),
    );
    try testing.expectEqual(@as(usize, 64 * 512 + 64 * 4), try core.DType.hint8_pc.tensorByteSize(&.{ 64, 512 }));
    try testing.expectError(error.InvalidShape, core.DType.hint8_pc.tensorByteSize(&.{ 64, 300 }));
    try testing.expectError(error.InvalidShape, core.DType.hint8_pc.tensorByteSize(&.{256}));

    // Round-trip packHint8PcCpu <-> dequantHint8PcCpu
    const rows: usize = 32;
    const cols: usize = 512;
    const src = try allocator.alloc(f32, rows * cols);
    defer allocator.free(src);
    var prng = std.Random.DefaultPrng.init(0xA1B2_C3D4);
    const rng = prng.random();
    for (src) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.4;

    const packed_pc = try core.quant.packHint8PcCpu(allocator, src, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(packed_pc);
    try testing.expectEqual(try core.DType.hint8_pc.tensorByteSize(&.{ rows, cols }), packed_pc.len);

    const deq = try core.quant.dequantHint8PcCpu(allocator, packed_pc, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(deq);
    try testing.expect(cosineSimilarityF32(src, deq) > 0.999);
}

test "HETERO-2: qwen38_27B_photon_asymmetric config, param_count, manifest parity, and config guards" {
    const allocator = testing.allocator;

    const cfg = photon.PhotonConfig.qwen38_27B_photon_asymmetric();
    try cfg.validate();

    try testing.expectEqual(@as(usize, 2), cfg.num_levels);
    try testing.expectEqualSlices(usize, &.{ 4, 4 }, cfg.chunkSizes());
    try testing.expectEqualSlices(usize, &.{ 2, 2 }, cfg.prefixLens());
    try testing.expectEqual(@as(usize, 1280), cfg.d_0_enc);
    try testing.expectEqual(@as(usize, 5120), cfg.d_model);
    try testing.expectEqual(@as(usize, 17408), cfg.d_ff);
    try testing.expectEqual(@as(usize, 248320), cfg.vocab_size);
    try testing.expectEqual(@as(usize, 24), cfg.n_heads);
    try testing.expectEqual(@as(usize, 4), cfg.n_kv_heads);
    try testing.expectEqual(@as(usize, 256), cfg.head_dim);
    try testing.expect(cfg.has_attn_output_gate);
    try testing.expect(cfg.has_qk_norm);
    try testing.expect(cfg.has_gdn_layers);
    try testing.expect(cfg.hasAnyGdnLayer());
    try testing.expect(cfg.isHeterogeneous());
    try testing.expectEqual(@as(usize, 64), cfg.rotaryDim());
    try testing.expectEqual(@as(usize, 24 * 256 * 2), cfg.qProjOutDim());
    try testing.expectEqual(@as(usize, 16 * 128), cfg.gdnKeyDim());
    try testing.expectEqual(@as(usize, 48 * 128), cfg.gdnValueDim());
    try testing.expectEqual(@as(usize, 2 * 2048 + 6144), cfg.gdnConvDim());

    // Exact 3:1 GDN:Full layer masks across [enc0=4, enc1=12, dec0=44, dec1=4] -> 48 GDN + 16 Full = 64L
    try testing.expectEqual(@as(u64, 0x7), cfg.enc_gdn_mask[0]);
    try testing.expectEqual(@as(u64, 0x777), cfg.enc_gdn_mask[1]);
    try testing.expectEqual(@as(u64, 0x777_7777_7777), cfg.dec_gdn_mask[0]);
    try testing.expectEqual(@as(u64, 0x7), cfg.dec_gdn_mask[1]);
    try testing.expect(cfg.encLayerIsGdn(0, 0));
    try testing.expect(cfg.encLayerIsGdn(0, 1));
    try testing.expect(cfg.encLayerIsGdn(0, 2));
    try testing.expect(!cfg.encLayerIsGdn(0, 3));
    try testing.expect(cfg.decLayerIsGdn(0, 42));
    try testing.expect(!cfg.decLayerIsGdn(0, 43));

    // Closed-form param_count must match HierarchyMeta.totalParameters() and ExpectedManifest sum identically
    const breakdown = try photon.param_count.compute(&cfg);
    const meta = try generation.weights_io.configToMeta(&cfg, 0);
    try testing.expectEqual(breakdown.total, try meta.totalParameters());

    var manifest = try model.generateExpectedManifest(allocator, &meta);
    defer manifest.deinit();
    try testing.expectEqual(breakdown.total, try manifest.totalParameters());
    // Sanity range: ~27.8B params for Qwen3.8-27B backbone + PHOTON enc_embed/chunker/converters
    try testing.expect(breakdown.total > 27_000_000_000 and breakdown.total < 29_000_000_000);

    // Negative validation guards
    {
        var bad = cfg;
        bad.enc_gdn_mask[0] |= (@as(u64, 1) << 4); // bit 4 out of range for el=4
        try testing.expectError(error.InvalidHyperparameter, bad.validate());
    }
    {
        var bad = cfg;
        bad.dec_gdn_mask[1] |= (@as(u64, 1) << 5); // bit 5 out of range for dl=4
        try testing.expectError(error.InvalidHyperparameter, bad.validate());
    }
    {
        var bad = photon.PhotonConfig.tinyL2Uniform();
        bad.enc_gdn_mask[0] = 1; // nonzero mask when has_gdn_layers == false
        try testing.expectError(error.InvalidHyperparameter, bad.validate());
    }
    {
        var bad = cfg;
        bad.partial_rotary_factor = 0.0;
        try testing.expectError(error.InvalidHyperparameter, bad.validate());
    }
    {
        var bad = cfg;
        bad.partial_rotary_factor = 1.25;
        try testing.expectError(error.InvalidHyperparameter, bad.validate());
    }
    {
        var bad = cfg;
        bad.linear_num_value_heads = 17; // not divisible by linear_num_key_heads=16
        try testing.expectError(error.InvalidHeadConfig, bad.validate());
    }
}

test "HETERO-3: RFRT v1 heterogeneous FP32 & HINT8-PC round-trip, canonical names, and anti-spoofing guards" {
    const allocator = testing.allocator;
    const cfg = tinyHeteroHint8L2Config();

    var weights = try initDeterministicHeteroWeights(allocator, cfg, 0x1234_5678);
    defer weights.deinit();

    // Verify PhotonWeights.totalParams() matches closed-form param_count
    const breakdown = try photon.param_count.compute(&cfg);
    try testing.expectEqual(breakdown.total, weights.totalParams());

    const prompt = [_]u32{ 1, 5, 11, 3, 7, 19, 2, 13, 4 };
    var ref_out = try photon.forward.forward(allocator, &weights, &prompt, .{});
    defer ref_out.deinit();
    const ref_logits = try ref_out.logits.asSliceConst(f32);

    // 1. FP32 RFRT v1 round-trip
    const fp32_bytes = try generation.weights_io.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 42,
        .quantize_hint8 = false,
    });
    defer allocator.free(fp32_bytes);

    {
        var reader = try model.CheckpointReader.openBorrowed(allocator, fp32_bytes);
        defer reader.deinit();
        try testing.expect(reader.hasHeterogeneousLayers());
        try testing.expect(!reader.hasHint8Weights());
        try testing.expectEqual(breakdown.total, reader.totalParameters());

        // Verify canonical GDN and gated full-attention tensor names & shapes
        const gdn_qkv = reader.findEntry("level.1.encoder.layers.0.gdn.in_proj_qkv").?;
        try testing.expectEqualSlices(usize, &.{ cfg.gdnConvDim(), cfg.d_model }, gdn_qkv.shape.slice());
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.in_proj_z") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.in_proj_b") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.in_proj_a") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.conv1d.weight") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.a_log") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.dt_bias") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.norm.weight") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.gdn.out_proj") != null);
        try testing.expect(reader.findEntry("level.1.encoder.layers.0.attn.w_q") == null);

        const full_wq = reader.findEntry("level.1.decoder.layers.3.attn.w_q").?;
        try testing.expectEqualSlices(usize, &.{ cfg.qProjOutDim(), cfg.d_model }, full_wq.shape.slice());
        try testing.expect(reader.findEntry("level.1.decoder.layers.3.gdn.in_proj_qkv") == null);
    }

    var loaded_fp32 = try generation.weights_io.loadWeightsFromBytes(allocator, fp32_bytes);
    defer loaded_fp32.deinit();
    var loaded_fp32_out = try photon.forward.forward(allocator, &loaded_fp32.weights, &prompt, .{});
    defer loaded_fp32_out.deinit();
    try testing.expectEqualSlices(f32, ref_logits, try loaded_fp32_out.logits.asSliceConst(f32));

    // 2. Canonical HINT8-PC RFRT v1 round-trip
    const pc_bytes = try generation.weights_io.saveWeightsToBytes(allocator, &weights, .{
        .provenance_seed = 42,
        .quantize_hint8 = true,
        .hint8_format = .pc,
    });
    defer allocator.free(pc_bytes);
    try testing.expect(pc_bytes.len < fp32_bytes.len);

    {
        var reader = try model.CheckpointReader.openBorrowed(allocator, pc_bytes);
        defer reader.deinit();
        try testing.expect(reader.hasHeterogeneousLayers());
        try testing.expect(reader.hasHint8Weights());
        try testing.expectEqual(breakdown.total, reader.totalParameters());

        // Eligible 2D K%256==0 linear projections are hint8_pc
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.1.encoder.layers.0.gdn.in_proj_qkv").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.1.encoder.layers.0.gdn.in_proj_z").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.1.encoder.layers.0.gdn.out_proj").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.1.decoder.layers.3.attn.w_q").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.1.decoder.layers.3.ffn.w_down").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.2.chunker.proj.weight").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("level.1.converter.weight").?.dtype);
        try testing.expectEqual(core.DType.hint8_pc, reader.findEntry("lm_head.weight").?.dtype);

        // Embeddings, conv1d, norms, biases, indexer remain f32
        try testing.expectEqual(core.DType.f32, reader.findEntry("enc_embed.weight").?.dtype);
        try testing.expectEqual(core.DType.f32, reader.findEntry("dec_embed.weight").?.dtype);
        try testing.expectEqual(core.DType.f32, reader.findEntry("level.1.encoder.layers.0.gdn.conv1d.weight").?.dtype);
        try testing.expectEqual(core.DType.f32, reader.findEntry("level.1.encoder.layers.0.gdn.a_log").?.dtype);
        try testing.expectEqual(core.DType.f32, reader.findEntry("level.1.encoder.layers.0.gdn.dt_bias").?.dtype);
        try testing.expectEqual(core.DType.f32, reader.findEntry("level.1.encoder.layers.0.gdn.norm.weight").?.dtype);
        try testing.expectEqual(core.DType.f32, reader.findEntry("indexer.w_q").?.dtype);
    }

    var loaded_pc = try generation.weights_io.loadWeightsFromBytes(allocator, pc_bytes);
    defer loaded_pc.deinit();
    var loaded_pc_out = try photon.forward.forward(allocator, &loaded_pc.weights, &prompt, .{});
    defer loaded_pc_out.deinit();
    const pc_logits = try loaded_pc_out.logits.asSliceConst(f32);
    for (pc_logits) |v| try testing.expect(std.math.isFinite(v));
    try testing.expect(cosineSimilarityF32(ref_logits, pc_logits) > 0.99);

    // 3. Corruption & anti-spoofing negative guards
    // 3a. Single bit flip in payload -> ChecksumMismatch
    {
        const corrupt = try allocator.dupe(u8, pc_bytes);
        defer allocator.free(corrupt);
        corrupt[corrupt.len - model.SHA256_SIZE - 16] ^= 0x01;
        try testing.expectError(error.ChecksumMismatch, model.validateBytes(allocator, corrupt));
    }
    // 3b. Clear FLAG_HAS_HINT8_WEIGHTS on HINT8-PC checkpoint (recompute SHA-256) -> InvalidHeader
    {
        const spoof = try allocator.dupe(u8, pc_bytes);
        defer allocator.free(spoof);
        const orig_flags = std.mem.readInt(u32, spoof[8..12], .little);
        writeU32Le(spoof, 8, orig_flags & ~model.schema.FLAG_HAS_HINT8_WEIGHTS);
        const t_off = spoof.len - model.SHA256_SIZE;
        const digest = model.computeTrailerSha256(spoof[0..t_off]);
        @memcpy(spoof[t_off..], &digest);
        try testing.expectError(error.InvalidHeader, model.validateBytes(allocator, spoof));
    }
    // 3c. Set FLAG_HAS_HINT8_WEIGHTS on FP32 heterogeneous checkpoint -> InvalidHeader
    {
        const spoof = try allocator.dupe(u8, fp32_bytes);
        defer allocator.free(spoof);
        const orig_flags = std.mem.readInt(u32, spoof[8..12], .little);
        writeU32Le(spoof, 8, orig_flags | model.schema.FLAG_HAS_HINT8_WEIGHTS);
        const t_off = spoof.len - model.SHA256_SIZE;
        const digest = model.computeTrailerSha256(spoof[0..t_off]);
        @memcpy(spoof[t_off..], &digest);
        try testing.expectError(error.InvalidHeader, model.validateBytes(allocator, spoof));
    }
    // 3d. Clear FLAG_HAS_HETEROGENEOUS_LAYERS without stripping Section B4 -> InvalidMetadataSize
    {
        const spoof = try allocator.dupe(u8, fp32_bytes);
        defer allocator.free(spoof);
        const orig_flags = std.mem.readInt(u32, spoof[8..12], .little);
        writeU32Le(spoof, 8, orig_flags & ~model.schema.FLAG_HAS_HETEROGENEOUS_LAYERS);
        const t_off = spoof.len - model.SHA256_SIZE;
        const digest = model.computeTrailerSha256(spoof[0..t_off]);
        @memcpy(spoof[t_off..], &digest);
        try testing.expectError(error.InvalidMetadataSize, model.validateBytes(allocator, spoof));
    }
    // 3e. Non-zero reserved byte in HeterogeneousHeader -> NonZeroPadding
    {
        const spoof = try allocator.dupe(u8, fp32_bytes);
        defer allocator.free(spoof);
        const hetero_off = model.FIXED_HEADER_SIZE + model.META_BASE_SIZE + cfg.num_levels * model.LEVEL_META_SIZE;
        spoof[hetero_off + 2] = 0xAA; // reserved[0]
        const t_off = spoof.len - model.SHA256_SIZE;
        const digest = model.computeTrailerSha256(spoof[0..t_off]);
        @memcpy(spoof[t_off..], &digest);
        try testing.expectError(error.NonZeroPadding, model.validateBytes(allocator, spoof));
    }
    // 3f. `isHint8EligibleTensor` rejects conv1d.weight and embeddings even with 256-aligned K
    {
        const shape_256 = try core.Shape.init(&.{ 32, 256 });
        try testing.expect(!model.schema.isHint8EligibleTensor("level.1.encoder.layers.0.gdn.conv1d.weight", shape_256));
        try testing.expect(!model.schema.isHint8EligibleTensor("dec_embed.weight", shape_256));
        try testing.expect(model.schema.isHint8EligibleTensor("level.1.encoder.layers.0.gdn.in_proj_qkv", shape_256));
        try testing.expect(model.schema.isHint8EligibleTensor("level.1.encoder.layers.0.gdn.out_proj", shape_256));
    }
}

test "HETERO-4: strict causality across chunks, meta-contexts, SWA, and sparse recall" {
    const allocator = testing.allocator;
    const cfg = tinyHeteroL2Config();

    var weights = try initDeterministicHeteroWeights(allocator, cfg, 0xCAFE_0001);
    defer weights.deinit();

    const tokens_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
    var out_a = try photon.forward.forward(allocator, &weights, &tokens_a, .{});
    defer out_a.deinit();
    const logits_a = try out_a.logits.asSliceConst(f32);

    // Mutate token at several future positions (mid-chunk, chunk boundary, meta-context boundary, post-SWA recall)
    const mutate_positions = [_]usize{ 3, 4, 8, 13 };
    const v = cfg.vocab_size;

    for (mutate_positions) |pos| {
        var tokens_b = tokens_a;
        tokens_b[pos] = (tokens_b[pos] + 7) % @as(u32, @intCast(v));
        var out_b = try photon.forward.forward(allocator, &weights, &tokens_b, .{});
        defer out_b.deinit();
        const logits_b = try out_b.logits.asSliceConst(f32);

        // Under Convention P, logits[0..=pos] depend strictly on tokens[0..pos-1] and MUST be bit-identical!
        try testing.expectEqualSlices(f32, logits_a[0 .. (pos + 1) * v], logits_b[0 .. (pos + 1) * v]);

        // And logits[pos + 1] (which sees tokens[pos]) MUST actually change!
        var diff_after: f32 = 0.0;
        for (0..v) |vi| {
            const d = @abs(logits_a[(pos + 1) * v + vi] - logits_b[(pos + 1) * v + vi]);
            if (d > diff_after) diff_after = d;
        }
        try testing.expect(diff_after > 1e-6);
    }
}

test "HETERO-5: exact uncached forward vs cached prefill + HierGen parity (including SWA + sparse recall + appendTokens)" {
    const allocator = testing.allocator;
    const cfg = tinyHeteroL2Config();

    var weights = try initDeterministicHeteroWeights(allocator, cfg, 0xBEEF_4242);
    defer weights.deinit();

    const full_seq = [_]u32{ 2, 7, 1, 19, 4, 12, 8, 25, 3, 14, 6, 21, 9, 17, 0, 11, 5, 13 };
    const prompt_lens = [_]usize{ 0, 1, 2, 3, 4, 6, 8, 11 };
    const gen_steps: usize = 7;
    const v = cfg.vocab_size;

    for (prompt_lens) |p_len| {
        const prompt = full_seq[0..p_len];
        var sess = try generation.GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .temperature = 0.0 },
        });
        defer sess.deinit();

        try generation.prefill.prefill(&sess, prompt);
        var gen_res = try generation.hiergen.generate(allocator, &sess, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer gen_res.deinit();

        const combined_len = p_len + gen_res.tokens.len;
        const combined = try allocator.alloc(u32, combined_len);
        defer allocator.free(combined);
        @memcpy(combined[0..p_len], prompt);
        @memcpy(combined[p_len..], gen_res.tokens);

        var ref_out = try photon.forward.forward(allocator, &weights, combined, .{});
        defer ref_out.deinit();
        const ref_logits = try ref_out.logits.asSliceConst(f32);
        const cached_logits = gen_res.pre_sample_logits.?;

        var max_diff: f32 = 0.0;
        for (0..gen_res.tokens.len) |s| {
            const ref_row = ref_logits[(p_len + s) * v .. (p_len + s + 1) * v];
            const cmp_row = cached_logits[s * v .. (s + 1) * v];
            for (ref_row, cmp_row) |r, c| {
                const d = @abs(r - c);
                if (d > max_diff) max_diff = d;
            }
        }
        try testing.expect(max_diff < 1e-5);
    }

    // Verify incremental `appendTokens` matches single-shot `prefill(A ++ B)` bit-for-bit
    {
        var sess_one = try generation.GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .temperature = 0.0 },
        });
        defer sess_one.deinit();
        try generation.prefill.prefill(&sess_one, full_seq[0..15]);

        var sess_inc = try generation.GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .temperature = 0.0 },
        });
        defer sess_inc.deinit();
        try generation.prefill.prefill(&sess_inc, full_seq[0..5]);
        try generation.hiergen.appendTokens(&sess_inc, full_seq[5..10]);
        try generation.hiergen.appendTokens(&sess_inc, full_seq[10..15]);

        try testing.expectEqualSlices(f32, try sess_one.nextLogits(), try sess_inc.nextLogits());
    }
}

test "HETERO-6: RecGen lower-encoder KV + GDN state + weight release on heterogeneous L=2 model" {
    const allocator = testing.allocator;
    const cfg = tinyHeteroL2Config();

    var full_w = try initDeterministicHeteroWeights(allocator, cfg, 0xD00D_7777);
    defer full_w.deinit();

    var rec_w = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &full_w);
    defer rec_w.deinit();

    var sess = try generation.GenerationSession.initWithRecGenWeights(allocator, &rec_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 64,
        .sampling = .{ .temperature = 0.0 },
        .retain_encoder_for_multiturn = false,
    });
    defer sess.deinit();

    // Before prefill: lower encoder KV and GDN state are both allocated
    try testing.expect(sess.lowerEncoderAllocatedKvBytes() > 0);
    try testing.expect(sess.lowerEncoderAllocatedGdnStateBytes() > 0);
    const total_gdn_before = sess.totalAllocatedGdnStateBytes();
    try testing.expect(total_gdn_before > 0);

    const prompt = [_]u32{ 3, 9, 1, 14, 5, 22, 8 };
    try generation.prefill.prefill(&sess, &prompt);

    // Post-prefill: lower encoder KV AND lower encoder GDN state were physically freed!
    try testing.expect(sess.lower_encoders_released);
    try testing.expectEqual(@as(u64, 0), sess.lowerEncoderAllocatedKvBytes());
    try testing.expectEqual(@as(u64, 0), sess.lowerEncoderAllocatedGdnStateBytes());
    try testing.expect(sess.lower_encoder_kv_bytes_released > 0);
    try testing.expect(sess.lower_encoder_gdn_bytes_released > 0);
    // Top encoder GDN state (`enc_gdn[1]`), `dec_gdn[1]`, and `swa_gdn` remain allocated
    try testing.expect(sess.enc_gdn[1].allocatedBytes() > 0);
    try testing.expect(sess.dec_gdn[1].allocatedBytes() > 0);
    try testing.expect(sess.swa_gdn.allocatedBytes() > 0);

    // Release lower-encoder weights too
    const rep = sess.releaseLowerEncodersAndWeights();
    try testing.expect(rep.weight_bytes_released > 0);
    try testing.expect(rec_w.lower_encoders_released);
    try testing.expect(rec_w.enc_embed == null);
    try testing.expect(rec_w.lower_encoders == null);

    // Generate across multiple chunk & meta-context boundaries (`B = 4`, generate 12 tokens -> 3 meta-contexts)
    var gen = try generation.hiergen.generate(allocator, &sess, .{
        .max_new_tokens = 12,
        .capture_pre_sample_logits = true,
    });
    defer gen.deinit();

    try testing.expectEqual(@as(usize, 12), gen.tokens.len);
    for (gen.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));

    // Strictly ZERO lower-encoder invocations during RecGen decode; positive top-encoder bottleneck updates!
    try testing.expectEqual(@as(u64, 0), sess.counters.enc_decode_invocations[0]);
    try testing.expectEqual(@as(u64, 0), sess.counters.chunker_decode_invocations[0]);
    try testing.expect(sess.counters.enc_decode_invocations[1] >= 2);
    try testing.expect(sess.counters.recgen_bottleneck_updates >= 2);

    // External appendTokens MUST fail explicitly after lower-encoder release
    try testing.expectError(error.LowerEncodersReleased, generation.hiergen.appendTokens(&sess, &.{ 1, 2 }));
}
