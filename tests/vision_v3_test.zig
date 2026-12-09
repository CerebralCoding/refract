const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;
const generation = refract.generation;
const vision = refract.vision;
const metal = refract.metal;
const cli = refract.cli;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn writeU32Be(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .big);
}

fn appendPngChunk(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    chunk_type: *const [4]u8,
    data: []const u8,
) !void {
    var len_be: [4]u8 = undefined;
    writeU32Be(&len_be, 0, @intCast(data.len));
    try out.appendSlice(allocator, &len_be);
    try out.appendSlice(allocator, chunk_type);
    try out.appendSlice(allocator, data);

    var crc = std.hash.Crc32.init();
    crc.update(chunk_type);
    crc.update(data);
    var crc_be: [4]u8 = undefined;
    writeU32Be(&crc_be, 0, crc.final());
    try out.appendSlice(allocator, &crc_be);
}

fn encodeMinimalRgbPng(allocator: std.mem.Allocator, width: u32, height: u32, rgb: []const u8) ![]u8 {
    const row_bytes: usize = 1 + @as(usize, width) * 3;
    const raw_len: usize = row_bytes * @as(usize, height);
    const raw = try allocator.alloc(u8, raw_len);
    defer allocator.free(raw);
    for (0..height) |y| {
        raw[y * row_bytes] = 0;
        const src_off = y * @as(usize, width) * 3;
        @memcpy(raw[y * row_bytes + 1 .. (y + 1) * row_bytes], rgb[src_off .. src_off + @as(usize, width) * 3]);
    }
    const zlib_len: usize = 2 + 5 + raw_len + 4;
    const zlib_buf = try allocator.alloc(u8, zlib_len);
    defer allocator.free(zlib_buf);
    zlib_buf[0] = 0x78;
    zlib_buf[1] = 0x01;
    zlib_buf[2] = 0x01;
    const len16: u16 = @intCast(raw_len);
    std.mem.writeInt(u16, zlib_buf[3..5], len16, .little);
    std.mem.writeInt(u16, zlib_buf[5..7], ~len16, .little);
    @memcpy(zlib_buf[7 .. 7 + raw_len], raw);
    writeU32Be(zlib_buf, 7 + raw_len, std.hash.Adler32.hash(raw));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &[_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A });
    var ihdr: [13]u8 = undefined;
    writeU32Be(&ihdr, 0, width);
    writeU32Be(&ihdr, 4, height);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(allocator, &out, "IHDR", &ihdr);
    try appendPngChunk(allocator, &out, "IDAT", zlib_buf);
    try appendPngChunk(allocator, &out, "IEND", &.{});
    return out.toOwnedSlice(allocator);
}

fn makeFilledTile(allocator: std.mem.Allocator, h: usize, w: usize, seed: u64) !core.HostTensor {
    var t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ 1, 3, h, w });
    errdefer t.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (try t.asSliceMut(f32)) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    return t;
}

test "multimodal hybrid prefill: CPU-vs-Metal parity across [text,image,text], [image,text,image,text], HierGen/RecGen, and injection levels" {
    testing.refAllDecls(vision.multimodal);

    var device = try metal.Device.initDefault();
    defer device.deinit();

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const lm_meta = model.HierarchyMeta.tinyL2Uniform();
        const vis_cfg = vision.VisionConfig.tinyDeterministic();
        const vh = try vis_cfg.toVisionHeader(&lm_meta);

        const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 20263);
        defer testing.allocator.free(ckpt_bytes);

        var reader = try model.CheckpointReader.openBorrowed(testing.allocator, ckpt_bytes);
        defer reader.deinit();

        var cpu_loaded = try generation.loadWeightsFromReader(testing.allocator, &reader);
        defer cpu_loaded.deinit();
        var cpu_vision = try vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &reader);
        defer cpu_vision.deinit();

        var gpu_weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &reader, .{
            .storage_mode = .private,
            .precision = .f32,
        });
        defer gpu_weights.deinit();
        try testing.expect(gpu_weights.hasVision());

        var img0 = try makeFilledTile(testing.allocator, 16, 16, 1001);
        defer img0.deinit();
        var img1 = try makeFilledTile(testing.allocator, 16, 16, 2002);
        defer img1.deinit();

        const text_pre = [_]u32{ 5, 12, 19 }; // len=3 -> 1 right-pad token to C_1=4
        const text_mid = [_]u32{ 7, 8, 9, 10, 11 }; // len=5 -> 3 right-pad tokens to C_1=4
        const text_tail = [_]u32{ 21, 22, 23, 24, 25, 26 }; // len=6 -> 1 full chunk + 2 open tokens, ZERO pad!

        const prompt_cases = [_]struct {
            segments: []const vision.PromptSegment,
            expected_pad: usize,
            expected_vtoks: usize,
        }{
            .{
                .segments = &.{
                    .{ .text = &text_pre },
                    .{ .image = .{ .tiles_nchw = &img0 } },
                    .{ .text = &text_tail },
                },
                .expected_pad = 1,
                .expected_vtoks = 4,
            },
            .{
                .segments = &.{
                    .{ .image = .{ .tiles_nchw = &img0 } },
                    .{ .text = &text_mid },
                    .{ .image = .{ .tiles_nchw = &img1 } },
                    .{ .text = &text_tail },
                },
                .expected_pad = 3,
                .expected_vtoks = 8,
            },
        };

        for ([_]generation.GenerationMode{ .hier_gen, .rec_gen }) |mode| {
            for (prompt_cases) |pc| {
                const sess_cfg = generation.SessionConfig{
                    .mode = mode,
                    .max_context_tokens = 256,
                    .retain_encoder_for_multiturn = false,
                    .sampling = .{ .mode = .greedy, .seed = 77 },
                };

                var cpu_sess = try generation.GenerationSession.init(testing.allocator, &cpu_loaded.weights, sess_cfg);
                defer cpu_sess.deinit();
                var gpu_sess = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_weights, sess_cfg);
                defer gpu_sess.deinit();

                const cpu_rep = try vision.prefillMultimodalCpu(&cpu_sess, &cpu_vision, pc.segments, .{});
                const gpu_rep = try gpu_sess.prefillMultimodal(pc.segments, .{});

                try testing.expectEqual(pc.expected_pad, cpu_rep.align_pad_tokens);
                try testing.expectEqual(pc.expected_pad, gpu_rep.align_pad_tokens);
                try testing.expectEqual(pc.expected_vtoks, cpu_rep.visual_tokens_injected);
                try testing.expectEqual(pc.expected_vtoks, gpu_rep.visual_tokens_injected);
                try testing.expect(gpu_rep.vision_dispatches > 0);
                try testing.expectEqual(gpu_rep.vision_dispatches, gpu_sess.gpu_stats.vision_prefill_dispatches);
                try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.vision_decode_dispatches);

                // Prefill logits parity <= 1e-4
                const prefill_err = maxAbsDiff(cpu_sess.last_logits, gpu_sess.last_logits);
                try testing.expect(prefill_err <= 1e-4);

                // Multi-step decode parity (crosses C_1=4 and B=16 boundaries!)
                var cpu_gen = try generation.generate(testing.allocator, &cpu_sess, .{
                    .max_new_tokens = 18,
                    .capture_pre_sample_logits = true,
                });
                defer cpu_gen.deinit();
                var gpu_gen = try gpu_sess.generate(testing.allocator, .{
                    .max_new_tokens = 18,
                    .capture_pre_sample_logits = true,
                });
                defer gpu_gen.deinit();

                try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
                const decode_err = maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?);
                try testing.expect(decode_err <= 1e-4);
                try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.vision_decode_dispatches);
                if (mode == .rec_gen) {
                    try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                }
            }
        }

        // Also verify injection_level = .level_0 and .level_top CPU-vs-Metal parity
        for ([_]vision.InjectionLevel{ .level_0, .level_top }) |inj| {
            var alt_cfg = vision.VisionConfig.tinyDeterministic();
            alt_cfg.injection_level = inj;
            alt_cfg.lm_hidden_dim = if (inj == .level_0) lm_meta.enc_embed_dim else lm_meta.levels[0].hidden_dim;
            const alt_vh = try alt_cfg.toVisionHeader(&lm_meta);
            const alt_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, alt_vh, 9911);
            defer testing.allocator.free(alt_bytes);

            var alt_reader = try model.CheckpointReader.openBorrowed(testing.allocator, alt_bytes);
            defer alt_reader.deinit();
            var alt_cpu_lm = try generation.loadWeightsFromReader(testing.allocator, &alt_reader);
            defer alt_cpu_lm.deinit();
            var alt_cpu_vis = try vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &alt_reader);
            defer alt_cpu_vis.deinit();
            var alt_gpu_w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &alt_reader, .{});
            defer alt_gpu_w.deinit();

            const segs = [_]vision.PromptSegment{
                .{ .text = &text_pre },
                .{ .image = .{ .tiles_nchw = &img0 } },
                .{ .text = &text_tail },
            };
            const scfg = generation.SessionConfig{ .mode = .hier_gen, .max_context_tokens = 256 };
            var cs = try generation.GenerationSession.init(testing.allocator, &alt_cpu_lm.weights, scfg);
            defer cs.deinit();
            var gs = try metal.MetalSession.init(testing.allocator, &device, &kernels, &alt_gpu_w, scfg);
            defer gs.deinit();

            _ = try vision.prefillMultimodalCpu(&cs, &alt_cpu_vis, &segs, .{});
            _ = try gs.prefillMultimodal(&segs, .{});
            try testing.expect(maxAbsDiff(cs.last_logits, gs.last_logits) <= 1e-4);
        }

        // Text-only model rejects multimodal image prefill with ModelDoesNotSupportVision
        {
            const text_only = try model.serializeSyntheticFixture(testing.allocator, lm_meta, 55);
            defer testing.allocator.free(text_only);
            var tr = try model.CheckpointReader.openBorrowed(testing.allocator, text_only);
            defer tr.deinit();
            var tw = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &tr, .{});
            defer tw.deinit();
            try testing.expect(!tw.hasVision());

            var ts = try metal.MetalSession.init(testing.allocator, &device, &kernels, &tw, .{ .max_context_tokens = 128 });
            defer ts.deinit();
            const segs = [_]vision.PromptSegment{.{ .image = .{ .tiles_nchw = &img0 } }};
            try testing.expectError(error.ModelDoesNotSupportVision, ts.prefillMultimodal(&segs, .{}));
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "multimodal causality: perturbing Image #2 leaves all logits before Image #2 bit-identical (0.0 diff)" {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const lm_meta = model.HierarchyMeta.tinyL2Uniform();
        const vis_cfg = vision.VisionConfig.tinyDeterministic();
        const vh = try vis_cfg.toVisionHeader(&lm_meta);
        const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 4444);
        defer testing.allocator.free(ckpt_bytes);

        var reader = try model.CheckpointReader.openBorrowed(testing.allocator, ckpt_bytes);
        defer reader.deinit();
        var gpu_weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &reader, .{});
        defer gpu_weights.deinit();

        var img0 = try makeFilledTile(testing.allocator, 16, 16, 11);
        defer img0.deinit();
        var img1_a = try makeFilledTile(testing.allocator, 16, 16, 22);
        defer img1_a.deinit();
        var img1_b = try makeFilledTile(testing.allocator, 16, 16, 33);
        defer img1_b.deinit();

        const text0 = [_]u32{ 1, 2, 3, 4 };
        const text1 = [_]u32{ 5, 6, 7, 8 };
        const text2 = [_]u32{ 9, 10 };

        const scfg = generation.SessionConfig{ .mode = .hier_gen, .max_context_tokens = 256 };

        // 1. Prefix up to before Image #2: [text0, img0, text1] — identical regardless of what comes next
        var s_pre_a = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_weights, scfg);
        defer s_pre_a.deinit();
        var s_pre_b = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_weights, scfg);
        defer s_pre_b.deinit();

        const prefix_segs = [_]vision.PromptSegment{
            .{ .text = &text0 },
            .{ .image = .{ .tiles_nchw = &img0 } },
            .{ .text = &text1 },
        };
        _ = try s_pre_a.prefillMultimodal(&prefix_segs, .{});
        _ = try s_pre_b.prefillMultimodal(&prefix_segs, .{});
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(s_pre_a.last_logits, s_pre_b.last_logits));

        // 2. Full sequence [text0, img0, text1, img1_a/b, text2]:
        //    Check that KV^(1) & KV^(2) entries strictly before Image #2 are unaffected AND post-Image #2 logits DO change!
        var s_full_a = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_weights, scfg);
        defer s_full_a.deinit();
        var s_full_b = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_weights, scfg);
        defer s_full_b.deinit();

        const full_a = [_]vision.PromptSegment{
            .{ .text = &text0 },
            .{ .image = .{ .tiles_nchw = &img0 } },
            .{ .text = &text1 },
            .{ .image = .{ .tiles_nchw = &img1_a } },
            .{ .text = &text2 },
        };
        const full_b = [_]vision.PromptSegment{
            .{ .text = &text0 },
            .{ .image = .{ .tiles_nchw = &img0 } },
            .{ .text = &text1 },
            .{ .image = .{ .tiles_nchw = &img1_b } },
            .{ .text = &text2 },
        };
        _ = try s_full_a.prefillMultimodal(&full_a, .{});
        _ = try s_full_b.prefillMultimodal(&full_b, .{});

        // Post-Image #2 logits MUST differ when Image #2 is perturbed
        try testing.expect(maxAbsDiff(s_full_a.last_logits, s_full_b.last_logits) > 1e-4);

        // Verify causal independence of pre-Image #2 positions directly on CPU encoder outputs
        var cpu_lm = try generation.loadWeightsFromReader(testing.allocator, &reader);
        defer cpu_lm.deinit();
        var cpu_vis = try vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &reader);
        defer cpu_vis.deinit();

        var cs_a = try generation.GenerationSession.init(testing.allocator, &cpu_lm.weights, scfg);
        defer cs_a.deinit();
        var cs_b = try generation.GenerationSession.init(testing.allocator, &cpu_lm.weights, scfg);
        defer cs_b.deinit();
        _ = try vision.prefillMultimodalCpu(&cs_a, &cpu_vis, &full_a, .{});
        _ = try vision.prefillMultimodalCpu(&cs_b, &cpu_vis, &full_b, .{});

        // Positions 0..5 of Level-1 KV (1 chunk text0 + 4 visual tokens img0 + 1 chunk text1 = 6 positions)
        // precede Image #2 and MUST have exact 0.0 difference in K and V caches across all layers!
        const kv_dim = cpu_lm.weights.config.n_kv_heads * cpu_lm.weights.config.head_dim;
        const pre_img2_l1_slots: usize = 1 + 4 + 1;
        for (0..cpu_lm.weights.config.n_layers) |li| {
            const ka = cs_a.enc_kv[0].layerKConst(li)[0 .. pre_img2_l1_slots * kv_dim];
            const kb = cs_b.enc_kv[0].layerKConst(li)[0 .. pre_img2_l1_slots * kv_dim];
            const va = cs_a.enc_kv[0].layerVConst(li)[0 .. pre_img2_l1_slots * kv_dim];
            const vb = cs_b.enc_kv[0].layerVConst(li)[0 .. pre_img2_l1_slots * kv_dim];
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(ka, kb));
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(va, vb));
        }
        // And Level-2 KV slot 0 (meta-context 0: chunks 0..3, strictly before Image #2!) MUST have exact 0.0 diff!
        for (0..cpu_lm.weights.config.n_layers) |li| {
            const ka = cs_a.enc_kv[1].layerKConst(li)[0..kv_dim];
            const kb = cs_b.enc_kv[1].layerKConst(li)[0..kv_dim];
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(ka, kb));
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "dual post-prefill release: physically frees vision_tower_group + lower_encoder_group with driver drop, 0 decode vision/lower dispatches, and VisionTowerReleased" {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        // Medium L=2 model + medium ViT spanning many 16 KiB Metal pages so live driver residency drop is measurable
        const lm_meta = try model.HierarchyMeta.initUniform(.{
            .vocab_size = 259,
            .enc_embed_dim = 64,
            .hidden_dim = 256,
            .d_ff = 512,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 64,
            .n_layers = 2,
            .chunk_sizes = &.{ 4, 4 },
            .prefix_lens = &.{ 2, 2 },
        });
        const vis_cfg = vision.VisionConfig{
            .vision_arch = .siglip_vit,
            .image_size = 32,
            .patch_size = 8,
            .spatial_merge_size = 2,
            .vision_hidden_dim = 256,
            .vision_mlp_dim = 512,
            .vision_layers = 4,
            .vision_heads = 4,
            .lm_hidden_dim = 256,
            .projector_type = .linear_no_bias,
            .injection_level = .level_1,
            .image_token_id = 250,
        };
        const vh = try vis_cfg.toVisionHeader(&lm_meta);
        const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 6060);
        defer testing.allocator.free(ckpt_bytes);

        var reader = try model.CheckpointReader.openBorrowed(testing.allocator, ckpt_bytes);
        defer reader.deinit();

        var weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &reader, .{
            .storage_mode = .private,
            .precision = .f32,
        });
        defer weights.deinit();

        const expected_vision_alloc = weights.visionAllocatedBytes();
        const expected_lower_alloc = weights.lowerEncoderAllocatedBytes();
        try testing.expect(expected_vision_alloc > 0);
        try testing.expect(expected_lower_alloc > 0);

        var sess = try metal.MetalSession.init(testing.allocator, &device, &kernels, &weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 512,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy, .seed = 1 },
        });
        defer sess.deinit();

        var img = try makeFilledTile(testing.allocator, 32, 32, 909);
        defer img.deinit();
        const text_pre = [_]u32{ 65, 66, 67 };
        const text_post = [_]u32{ 68, 69, 70, 71, 72 };
        const segs = [_]vision.PromptSegment{
            .{ .text = &text_pre },
            .{ .image = .{ .tiles_nchw = &img } },
            .{ .text = &text_post },
        };

        const pre_rep = try sess.prefillMultimodal(&segs, .{});
        try testing.expect(pre_rep.vision_dispatches > 0);

        // Physically release BOTH vision_tower_group AND lower_encoder_group + KV^(1)
        const dual = sess.releaseVisionAndLowerEncoders(&weights);
        try testing.expectEqual(expected_vision_alloc, dual.vision.allocated_bytes_released);
        try testing.expectEqual(expected_lower_alloc, dual.weights.allocated_bytes_released);
        try testing.expect(dual.session.totalAllocatedBytesReleased() > 0);
        try testing.expect(dual.totalAllocatedBytesReleased() > expected_vision_alloc + expected_lower_alloc);
        try testing.expect(weights.visionTowerReleased());
        try testing.expect(weights.lowerEncodersReleased());
        try testing.expectEqual(@as(u64, 0), weights.visionAllocatedBytes());
        try testing.expectEqual(@as(u64, 0), weights.lowerEncoderAllocatedBytes());
        try testing.expect(dual.driverAllocatedAfter() < dual.driverAllocatedBefore());

        // Multi-meta-context RecGen decode AFTER dual release: 24 tokens (> B = 16)
        var gen = try sess.generate(testing.allocator, .{
            .max_new_tokens = 24,
            .capture_pre_sample_logits = false,
        });
        defer gen.deinit();
        try testing.expectEqual(@as(usize, 24), gen.tokens.len);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.vision_decode_dispatches);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expect(sess.gpu_stats.top_encoder_decode_dispatches > 0);

        // Re-invoking image prefill after vision release MUST fail explicitly with VisionTowerReleased
        try testing.expectError(error.VisionTowerReleased, sess.prefillMultimodal(&segs, .{}));
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "CLI multimodal RFRT inspect and repeatable --image generate smoke test (in-memory pure-Zig PNG)" {
    // 1. CLI arg parsing with repeatable --image
    const cmd = try cli.parseArgs(&.{
        "generate",
        "--model",
        "vlm.rfrt",
        "--prompt",
        "describe",
        "--image",
        "a.png",
        "--image",
        "b.png",
        "--mode",
        "recgen",
        "--release-lower-encoders",
        "--stats",
    });
    try testing.expectEqual(@as(usize, 2), cmd.generate.image_count);
    try testing.expectEqualStrings("a.png", cmd.generate.images()[0]);
    try testing.expectEqualStrings("b.png", cmd.generate.images()[1]);

    // 2. Build multimodal RFRT checkpoint (vocab=259 -> built-in byte tokenizer!) + in-memory PNG on tmpDir
    const lm_meta = try model.HierarchyMeta.initUniform(.{
        .vocab_size = 259,
        .enc_embed_dim = 8,
        .hidden_dim = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{ 4, 4 },
        .prefix_lens = &.{ 2, 2 },
    });
    var vis_cfg = vision.VisionConfig.tinyDeterministic();
    vis_cfg.image_token_id = 250;
    vis_cfg.vision_start_token_id = model.UNUSED_VISION_TOKEN_ID;
    vis_cfg.vision_end_token_id = model.UNUSED_VISION_TOKEN_ID;
    const vh = try vis_cfg.toVisionHeader(&lm_meta);

    const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 31415);
    defer testing.allocator.free(ckpt_bytes);

    var reader = try model.CheckpointReader.openBorrowed(testing.allocator, ckpt_bytes);
    defer reader.deinit();

    // 3. `refract inspect` on multimodal RFRT prints VisionHeader + vision_tower_group_bytes
    {
        var out_buf: std.Io.Writer.Allocating = .init(testing.allocator);
        defer out_buf.deinit();
        try cli.inspectReader(testing.allocator, &reader, "vlm_test.rfrt", &out_buf.writer);
        const text = out_buf.written();
        try testing.expect(std.mem.indexOf(u8, text, "RFRT v1") != null);
        try testing.expect(std.mem.indexOf(u8, text, "vision_tower                   : arch=siglip_vit") != null);
        try testing.expect(std.mem.indexOf(u8, text, "vision_tower_group_bytes") != null);
    }

    // 4. Write pure-Zig minimal RGB PNG to tmpDir and run `refract generate --image ... --mode recgen --release-lower-encoders --stats`
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const rgb = [_]u8{
        255, 0, 0,   0,   255, 0,
        0,   0, 255, 255, 255, 0,
    };
    const png_bytes = try encodeMinimalRgbPng(testing.allocator, 2, 2, &rgb);
    defer testing.allocator.free(png_bytes);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "sample.png", .data = png_bytes });
    const png_path = try tmp.dir.realPathFileAlloc(testing.io, "sample.png", testing.allocator);
    defer testing.allocator.free(png_path);

    var gen_opts = cli.GenerateOpts{
        .model_path = "vlm_test.rfrt",
        .prompt = "hi",
        .mode = .rec_gen,
        .backend = .metal,
        .max_tokens = 8,
        .release_lower_encoders = true,
        .stats = true,
    };
    gen_opts.image_paths[0] = png_path;
    gen_opts.image_count = 1;

    var gen_out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer gen_out.deinit();
    try cli.generateFromReader(testing.allocator, &reader, gen_opts, &gen_out.writer);
    const gtext = gen_out.written();
    try testing.expect(std.mem.indexOf(u8, gtext, "vision_dispatches") != null);
    try testing.expect(std.mem.indexOf(u8, gtext, "vision_release_bytes") != null);
    try testing.expect(std.mem.indexOf(u8, gtext, "lower_encoder_decode_dispatches: 0") != null);
}
