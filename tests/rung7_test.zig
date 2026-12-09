const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const vision = refract.vision;
const metal = refract.metal;
const conversion = refract.conversion;
const smolvlm = vision.smolvlm_import;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn recomputeTrailerSha256(buf: []u8) void {
    const trailer_off = buf.len - model.SHA256_SIZE;
    const digest = model.validate.computeTrailerSha256(buf[0..trailer_off]);
    @memcpy(buf[trailer_off..], &digest);
}

const SyntheticStTensor = struct {
    name: []u8,
    shape: []const usize,
    bf16_data: []u16,
};

fn buildSyntheticSmolVlmSafetensors(
    allocator: std.mem.Allocator,
    vis_cfg: vision.VisionConfig,
    target_vocab: usize,
    seed: u64,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var tensors: std.ArrayList(SyntheticStTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            allocator.free(t.name);
            allocator.free(t.shape);
            allocator.free(t.bf16_data);
        }
        tensors.deinit(allocator);
    }

    const addTensor = struct {
        fn run(
            alloc: std.mem.Allocator,
            list: *std.ArrayList(SyntheticStTensor),
            r: std.Random,
            name: []const u8,
            dims: []const usize,
            scale: f32,
            bias_const: ?f32,
        ) !void {
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            const buf = try alloc.alloc(u16, numel);
            errdefer alloc.free(buf);
            for (buf) |*v| {
                const f: f32 = if (bias_const) |c| c else (r.float(f32) * 2.0 - 1.0) * scale;
                v.* = core.Bf16.fromF32(f).bits;
            }
            const name_dup = try alloc.dupe(u8, name);
            errdefer alloc.free(name_dup);
            const shape_dup = try alloc.dupe(usize, dims);
            errdefer alloc.free(shape_dup);
            try list.append(alloc, .{ .name = name_dup, .shape = shape_dup, .bf16_data = buf });
        }
    }.run;

    const d_v: usize = vis_cfg.vision_hidden_dim;
    const d_ff: usize = vis_cfg.vision_mlp_dim;
    const p: usize = vis_cfg.patch_size;
    const n_p: usize = @intCast(try vis_cfg.numPatches());
    const proj_in: usize = @intCast(try vis_cfg.projectorInputDim());
    const lm_d: usize = vis_cfg.lm_hidden_dim;

    try addTensor(allocator, &tensors, rng, "model.vision_model.embeddings.patch_embedding.weight", &.{ d_v, 3, p, p }, 0.08, null);
    try addTensor(allocator, &tensors, rng, "model.vision_model.embeddings.patch_embedding.bias", &.{d_v}, 0.02, null);
    try addTensor(allocator, &tensors, rng, "model.vision_model.embeddings.position_embedding.weight", &.{ n_p, d_v }, 0.02, null);

    var nbuf: [160]u8 = undefined;
    for (0..vis_cfg.vision_layers) |i| {
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.layer_norm1.weight", .{i}) catch unreachable, &.{d_v}, 0.0, 1.0);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.layer_norm1.bias", .{i}) catch unreachable, &.{d_v}, 0.0, 0.0);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.q_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v }, 0.08, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.q_proj.bias", .{i}) catch unreachable, &.{d_v}, 0.02, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.k_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v }, 0.08, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.k_proj.bias", .{i}) catch unreachable, &.{d_v}, 0.02, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.v_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v }, 0.08, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.v_proj.bias", .{i}) catch unreachable, &.{d_v}, 0.02, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.out_proj.weight", .{i}) catch unreachable, &.{ d_v, d_v }, 0.08, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.self_attn.out_proj.bias", .{i}) catch unreachable, &.{d_v}, 0.02, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.layer_norm2.weight", .{i}) catch unreachable, &.{d_v}, 0.0, 1.0);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.layer_norm2.bias", .{i}) catch unreachable, &.{d_v}, 0.0, 0.0);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.mlp.fc1.weight", .{i}) catch unreachable, &.{ d_ff, d_v }, 0.08, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.mlp.fc1.bias", .{i}) catch unreachable, &.{d_ff}, 0.02, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.mlp.fc2.weight", .{i}) catch unreachable, &.{ d_v, d_ff }, 0.08, null);
        try addTensor(allocator, &tensors, rng, std.fmt.bufPrint(&nbuf, "model.vision_model.encoder.layers.{d}.mlp.fc2.bias", .{i}) catch unreachable, &.{d_v}, 0.02, null);
    }

    try addTensor(allocator, &tensors, rng, "model.vision_model.post_layernorm.weight", &.{d_v}, 0.0, 1.0);
    try addTensor(allocator, &tensors, rng, "model.vision_model.post_layernorm.bias", &.{d_v}, 0.0, 0.0);
    try addTensor(allocator, &tensors, rng, "model.connector.modality_projection.proj.weight", &.{ lm_d, proj_in }, 0.06, null);
    try addTensor(allocator, &tensors, rng, "model.text_model.embed_tokens.weight", &.{ target_vocab, lm_d }, 0.10, null);
    try addTensor(allocator, &tensors, rng, "lm_head.weight", &.{ target_vocab, lm_d }, 0.10, null);

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');

    var payload_off: usize = 0;
    for (tensors.items, 0..) |t, idx| {
        if (idx > 0) try header.append(allocator, ',');
        const byte_len = t.bf16_data.len * @sizeOf(u16);
        const start = payload_off;
        const end = start + byte_len;
        payload_off = end;

        var shape_str: std.ArrayList(u8) = .empty;
        defer shape_str.deinit(allocator);
        try shape_str.append(allocator, '[');
        for (t.shape, 0..) |d, di| {
            if (di > 0) try shape_str.append(allocator, ',');
            var dbuf: [24]u8 = undefined;
            try shape_str.appendSlice(allocator, std.fmt.bufPrint(&dbuf, "{d}", .{d}) catch unreachable);
        }
        try shape_str.append(allocator, ']');

        const entry = try std.fmt.allocPrint(
            allocator,
            "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}",
            .{ t.name, shape_str.items, start, end },
        );
        defer allocator.free(entry);
        try header.appendSlice(allocator, entry);
    }
    try header.append(allocator, '}');

    const total_len = 8 + header.items.len + payload_off;
    const out = try allocator.alloc(u8, total_len);
    errdefer allocator.free(out);
    std.mem.writeInt(u64, out[0..8], @intCast(header.items.len), .little);
    @memcpy(out[8 .. 8 + header.items.len], header.items);

    var cursor = 8 + header.items.len;
    for (tensors.items) |t| {
        for (t.bf16_data) |bits| {
            std.mem.writeInt(u16, out[cursor..][0..2], bits, .little);
            cursor += 2;
        }
    }
    std.debug.assert(cursor == total_len);
    return out;
}

test "Rung 7: RFRT v2 combined Vision + SWA + Sparse Recall + Lightning Indexer round-trip, graft preservation, and header anti-spoofing" {
    const allocator = testing.allocator;

    // 1. Verify SmolLM2-360M zero-drop 32L U-Net partition + Lightning Indexer exact parameter math.
    const t360 = conversion.teacher.TeacherConfig{
        .vocab_size = 49152,
        .d_model = 960,
        .d_ff = 2560,
        .n_layers = 32,
        .n_heads = 15,
        .n_kv_heads = 5,
        .head_dim = 64,
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .max_position_embeddings = 8192,
        .tie_word_embeddings = true,
    };
    const spec = try conversion.init.resolveTargetSpecWithLayerMap(t360, .smol360m, .unet);
    try testing.expectEqual(@as(usize, 0), spec.dropped_layers);
    try testing.expectEqualSlices(usize, &.{ 4, 5, 6, 7, 8, 9, 10, 11 }, spec.mapping.enc1Slice());
    try testing.expectEqualSlices(usize, &.{ 12, 13, 14, 15, 16, 17, 18, 19 }, spec.mapping.enc2Slice());
    try testing.expectEqualSlices(usize, &.{ 20, 21, 22, 23, 24, 25, 26, 27 }, spec.mapping.dec2Slice());
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 28, 29, 30, 31 }, spec.mapping.dec1Slice());

    var cfg360 = spec.target_cfg;
    cfg360.local_swa_window = 128;
    cfg360.sparse_recall_top_k = 4;
    cfg360.lightning_indexer_dim = 128;
    cfg360.lightning_indexer_heads = 4;
    try cfg360.validate();
    // Base 428,188,800 + indexer (2 * 128 * 960 + 4 = 245,764) = 428,434,564
    const pc360 = try photon.param_count.compute(&cfg360);
    try testing.expectEqual(@as(u64, 428_434_564), pc360.total);

    // 2. Round-trip RFRT v2 with FLAG_HAS_VISION_TOWER | FLAG_HAS_SWA_WINDOW | FLAG_HAS_SPARSE_RECALL | FLAG_HAS_LIGHTNING_INDEXER.
    var base_meta = model.HierarchyMeta.tinyL2Uniform();
    base_meta.local_swa_window = 128;
    base_meta.sparse_recall_top_k = 4;
    base_meta.lightning_indexer_dim = 16;
    base_meta.lightning_indexer_heads = 4;
    try base_meta.validate();

    const base_rfrt = try model.serializeSyntheticFixture(allocator, base_meta, 7071);
    defer allocator.free(base_rfrt);
    var base_reader = try model.CheckpointReader.openBorrowed(allocator, base_rfrt);
    defer base_reader.deinit();

    var vis_cfg = vision.VisionConfig.tinyDeterministic();
    vis_cfg.image_token_id = 68;
    vis_cfg.vision_start_token_id = 67;
    vis_cfg.vision_end_token_id = 67;

    const st_bytes = try buildSyntheticSmolVlmSafetensors(allocator, vis_cfg, 72, 7072);
    defer allocator.free(st_bytes);
    var sf = try model.SafetensorsFile.openBorrowed(allocator, st_bytes);
    defer sf.deinit();

    // Graft onto the Refract-v2 base LM and assert EVERY v2 flag, header, and indexer tensor survives!
    var graft = try smolvlm.graftAndExportRfrtV2Bytes(allocator, &base_reader, &sf, vis_cfg, 72, .{
        .max_seq_len = 512,
        .num_threads = 2,
    });
    defer graft.deinit();

    try testing.expectEqual(@as(u32, 128), graft.report.local_swa_window);
    try testing.expectEqual(@as(u32, 4), graft.report.sparse_recall_top_k);
    try testing.expectEqual(@as(u32, 16), graft.report.lightning_indexer_dim);
    try testing.expectEqual(@as(u32, 4), graft.report.lightning_indexer_heads);

    var v2_reader = try model.CheckpointReader.openBorrowed(allocator, graft.bytes);
    defer v2_reader.deinit();
    try testing.expectEqual(@as(u32, 2), v2_reader.formatVersion());
    const expected_flags: u32 = model.FLAG_HAS_VISION_TOWER |
        model.FLAG_HAS_SWA_WINDOW |
        model.FLAG_HAS_SPARSE_RECALL |
        model.FLAG_HAS_LIGHTNING_INDEXER;
    try testing.expectEqual(expected_flags, v2_reader.validated.header.flags & expected_flags);
    try testing.expectEqual(@as(u32, 128), v2_reader.meta().local_swa_window);
    try testing.expectEqual(@as(u32, 4), v2_reader.meta().sparse_recall_top_k);
    try testing.expectEqual(@as(u32, 16), v2_reader.meta().lightning_indexer_dim);
    try testing.expectEqual(@as(u32, 4), v2_reader.meta().lightning_indexer_heads);
    _ = try v2_reader.requireVision();
    try testing.expectEqualSlices(f32, try base_reader.tensorSlice(f32, "indexer.w_q"), try v2_reader.tensorSlice(f32, "indexer.w_q"));
    try testing.expectEqualSlices(f32, try base_reader.tensorSlice(f32, "indexer.w_k"), try v2_reader.tensorSlice(f32, "indexer.w_k"));
    try testing.expectEqualSlices(f32, try base_reader.tensorSlice(f32, "indexer.w_head"), try v2_reader.tensorSlice(f32, "indexer.w_head"));

    // 3. Corrupted / mismatched combined header rejection (with valid trailer SHA-256).
    const lm_meta_size = model.schema.META_BASE_SIZE + @as(usize, v2_reader.meta().num_levels) * model.schema.LEVEL_META_SIZE;
    const idx_hdr_off = model.schema.FIXED_HEADER_SIZE + lm_meta_size + model.schema.VISION_HEADER_SIZE;

    // 3a. Clear FLAG_HAS_LIGHTNING_INDEXER while FLAG_HAS_SPARSE_RECALL remains set -> RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, graft.bytes);
        defer allocator.free(bad);
        const cur_flags = std.mem.readInt(u32, bad[8..12], .little);
        std.mem.writeInt(u32, bad[8..12], cur_flags & ~model.FLAG_HAS_LIGHTNING_INDEXER, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 3a2. Clear both FLAG_HAS_LIGHTNING_INDEXER and FLAG_HAS_SPARSE_RECALL while IndexerHeader bytes remain -> InvalidMetadataSize
    {
        const bad = try allocator.dupe(u8, graft.bytes);
        defer allocator.free(bad);
        const cur_flags = std.mem.readInt(u32, bad[8..12], .little);
        std.mem.writeInt(u32, bad[8..12], cur_flags & ~(model.FLAG_HAS_LIGHTNING_INDEXER | model.FLAG_HAS_SPARSE_RECALL), .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.InvalidMetadataSize, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 3b. Clear FLAG_HAS_VISION_TOWER while VisionHeader bytes remain -> InvalidMetadataSize
    {
        const bad = try allocator.dupe(u8, graft.bytes);
        defer allocator.free(bad);
        const cur_flags = std.mem.readInt(u32, bad[8..12], .little);
        std.mem.writeInt(u32, bad[8..12], cur_flags & ~model.FLAG_HAS_VISION_TOWER, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.InvalidMetadataSize, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 3c. Non-zero reserved padding in IndexerHeader [4..8] -> NonZeroPadding
    {
        const bad = try allocator.dupe(u8, graft.bytes);
        defer allocator.free(bad);
        bad[idx_hdr_off + 5] = 0x42;
        recomputeTrailerSha256(bad);
        try testing.expectError(error.NonZeroPadding, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 3d. FLAG_HAS_SWA_WINDOW set with local_swa_window == 0 -> UnsupportedFlags
    {
        const bad = try allocator.dupe(u8, graft.bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[model.schema.FIXED_HEADER_SIZE + 32 ..][0..4], 0, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }
}

test "Rung 7: SmolLM2-360M-style 15:5 GQA CPU vs Metal parity (SWA + Lightning Indexer + RecGen + lower release + i8-nax16 + kv-i8)" {
    const allocator = testing.allocator;

    // Exact 15:5 GQA ratio matching SmolLM2-360M (n_heads=15, n_kv_heads=5, group_size=3)
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 96,
        .d_0_enc = 30,
        .d_model = 120,
        .d_ff = 160,
        .n_heads = 15,
        .n_kv_heads = 5,
        .head_dim = 8,
        .n_layers = 2,
        .rope_theta = 100000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 32,
        .lightning_indexer_heads = 4,
    });
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 7073);
    defer weights.deinit();

    // 49 tokens = 3 full meta-contexts (48) + 1 open token -> eligibleRecallBlockCount(3, 16, 16) = 2 > 0!
    var prompt: [49]u32 = undefined;
    for (0..prompt.len) |i| prompt[i] = @intCast((i * 17 + 5) % cfg.vocab_size);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        // 1. Exact FP32 CPU vs Metal parity for BOTH K=0 ablation and K=2 Lightning Indexer in RecGen + lower release
        for ([_]?u32{ 0, 2 }) |k_ov| {
            const sess_cfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = 128,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = k_ov,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            };

            var cpu_rw = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &weights);
            defer cpu_rw.deinit();
            var cpu_sess = try generation.GenerationSession.initWithRecGenWeights(allocator, &cpu_rw, sess_cfg);
            defer cpu_sess.deinit();

            var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{
                .precision = .f32,
            });
            defer gpu_w.deinit();
            var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, sess_cfg);
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);

            const cpu_pre = try cpu_sess.nextLogits();
            const gpu_pre = try gpu_sess.nextLogits();
            try testing.expect(maxAbsDiff(cpu_pre, gpu_pre) <= 1e-4);

            const cpu_rel = cpu_sess.releaseLowerEncodersAndWeights();
            const gpu_rel = gpu_sess.releaseLowerEncodersAndWeights(&gpu_w);
            try testing.expect(cpu_rel.totalBytesReleased() > 0);
            try testing.expect(gpu_rel.totalAllocatedBytesReleased() > 0);
            try testing.expect(gpu_w.lowerEncodersReleased());

            var cpu_gen = try generation.generate(allocator, &cpu_sess, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer cpu_gen.deinit();
            var gpu_gen = try gpu_sess.generate(allocator, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer gpu_gen.deinit();

            try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
            try testing.expectEqual(cpu_sess.counters, gpu_sess.counters);
            try testing.expect(maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?) <= 1e-4);
            try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
            if (k_ov.? > 0) {
                try testing.expectEqualStrings("lightning", gpu_sess.indexerRoutingMode());
                try testing.expect(gpu_sess.counters.recall_materializations > 0);
                try testing.expect(gpu_sess.indexerKvAllocatedBytes() > 0);
                try testing.expect(gpu_sess.recallKvAllocatedBytes() > 0);
            } else {
                try testing.expectEqual(@as(u64, 0), gpu_sess.counters.recall_materializations);
            }
        }

        // 2. Live INT8-NAX16 + INT8 KV^(2) + Lightning Indexer + lower release on 15:5 GQA
        var gpu_w_i8 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{
            .precision = .i8_row_f16,
        });
        defer gpu_w_i8.deinit();
        var gpu_sess_i8 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &gpu_w_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 128,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        }, .i8);
        defer gpu_sess_i8.deinit();

        try gpu_sess_i8.prefill(&prompt);
        const rel_i8 = gpu_sess_i8.releaseLowerEncodersAndWeights(&gpu_w_i8);
        try testing.expect(rel_i8.totalAllocatedBytesReleased() > 0);

        var gen_i8 = try gpu_sess_i8.generate(allocator, .{
            .max_new_tokens = 18,
            .capture_pre_sample_logits = true,
        });
        defer gen_i8.deinit();
        try testing.expectEqual(@as(usize, 18), gen_i8.tokens.len);
        for (gen_i8.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(u64, 0), gpu_sess_i8.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expect(gpu_sess_i8.counters.recall_materializations > 0);
        try testing.expectEqualStrings("lightning", gpu_sess_i8.indexerRoutingMode());
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Rung 7: Multimodal RecGen CPU vs Metal parity + dual release combining Vision + W=16 SWA + INT8 KV^(2) + Lightning Indexer (0 leaks)" {
    const allocator = testing.allocator;

    // 32x32 image with patch_size=4, merge=2 -> 64 patches -> 16 visual tokens at A^(1) -> 64 virtual level-0 positions!
    // With W=16 and B=16: g_next = 64/16 = 4 -> eligibleRecallBlockCount(4, 16, 16) = 3 > 0 (recall activates live!).
    var lm_meta = model.HierarchyMeta.tinyL2Uniform();
    lm_meta.local_swa_window = 16;
    lm_meta.sparse_recall_top_k = 2;
    lm_meta.lightning_indexer_dim = 16;
    lm_meta.lightning_indexer_heads = 4;
    try lm_meta.validate();

    var vis_cfg = vision.VisionConfig.tinyDeterministic();
    vis_cfg.image_size = 32;
    vis_cfg.patch_size = 4;
    vis_cfg.spatial_merge_size = 2;
    vis_cfg.image_token_id = 60;
    try vis_cfg.validate();

    const vh = try vis_cfg.toVisionHeader(&lm_meta);
    const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(allocator, lm_meta, vh, 7074);
    defer allocator.free(ckpt_bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
    defer reader.deinit();

    var loaded_lm = try generation.loadWeightsFromReader(allocator, &reader);
    defer loaded_lm.deinit();
    var cpu_vis = try vision.VisionWeights.loadFromCheckpointReader(allocator, &reader);
    defer cpu_vis.deinit();

    // Deterministic non-uniform normalized 32x32 tile
    var tile = try core.HostTensor.allocZeroed(allocator, .f32, &.{ 1, 3, 32, 32 });
    defer tile.deinit();
    {
        const s = try tile.asSliceMut(f32);
        for (0..s.len) |i| {
            const x: f32 = @floatFromInt(i % 97);
            s[i] = (x / 97.0) * 2.0 - 1.0;
        }
    }
    const post_prompt = [_]u32{ 3, 7, 11, 19, 23 };
    const segs = [_]vision.PromptSegment{
        .{ .image = .{ .tiles_nchw = &tile } },
        .{ .text = &post_prompt },
    };

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        // 1. Exact FP32 CPU vs Metal multimodal RecGen parity + dual release for BOTH K=0 and K=2 (Lightning Indexer)
        for ([_]?u32{ 0, 2 }) |k_ov| {
            const sess_cfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = k_ov,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            };

            var cpu_rw = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &loaded_lm.weights);
            defer cpu_rw.deinit();
            var cpu_sess = try generation.GenerationSession.initWithRecGenWeights(allocator, &cpu_rw, sess_cfg);
            defer cpu_sess.deinit();

            var gpu_w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
                .precision = .f32,
            });
            defer gpu_w.deinit();
            var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, sess_cfg);
            defer gpu_sess.deinit();

            const cpu_pre_rep = try vision.prefillMultimodalCpu(&cpu_sess, &cpu_vis, &segs, .{});
            const gpu_pre_rep = try gpu_sess.prefillMultimodal(&segs, .{});
            try testing.expectEqual(@as(usize, 16), cpu_pre_rep.visual_tokens_injected);
            try testing.expectEqual(@as(usize, 16), gpu_pre_rep.visual_tokens_injected);
            try testing.expect(gpu_pre_rep.vision_dispatches > 0);
            try testing.expect(gpu_pre_rep.vision_encode_gpu_ns > 0);

            const cpu_logits = try cpu_sess.nextLogits();
            const gpu_logits = try gpu_sess.nextLogits();
            try testing.expect(maxAbsDiff(cpu_logits, gpu_logits) <= 1e-4);

            // Dual post-prefill release: physically frees BOTH vision_tower and lower_encoder groups!
            const cpu_rel = cpu_sess.releaseLowerEncodersAndWeights();
            const dual = gpu_sess.releaseVisionAndLowerEncoders(&gpu_w);
            try testing.expect(cpu_rel.totalBytesReleased() > 0);
            try testing.expect(dual.vision.allocated_bytes_released > 0);
            try testing.expect(dual.session.totalAllocatedBytesReleased() > 0);
            try testing.expect(dual.weights.allocated_bytes_released > 0);
            try testing.expect(gpu_w.visionTowerReleased());
            try testing.expect(gpu_w.lowerEncodersReleased());

            var cpu_gen = try generation.generate(allocator, &cpu_sess, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer cpu_gen.deinit();
            var gpu_gen = try gpu_sess.generate(allocator, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer gpu_gen.deinit();

            try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
            try testing.expectEqual(cpu_sess.counters, gpu_sess.counters);
            try testing.expect(maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?) <= 1e-4);
            try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.vision_decode_dispatches);
            try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
            if (k_ov.? > 0) {
                try testing.expectEqualStrings("lightning", gpu_sess.indexerRoutingMode());
                try testing.expect(gpu_sess.counters.recall_materializations > 0);
                try testing.expect(gpu_sess.indexerKvAllocatedBytes() > 0);
                try testing.expect(gpu_sess.recallKvAllocatedBytes() > 0);
            } else {
                try testing.expectEqual(@as(u64, 0), gpu_sess.counters.recall_materializations);
            }
        }

        // 2. End-to-end multimodal i8-nax16 + INT8 KV^(2) + SWA + Lightning Indexer + dual release
        var gpu_w_i8 = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
            .precision = .i8_row_f16,
        });
        defer gpu_w_i8.deinit();
        var gpu_sess_i8 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &gpu_w_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        }, .i8);
        defer gpu_sess_i8.deinit();

        const pre_i8 = try gpu_sess_i8.prefillMultimodal(&segs, .{});
        try testing.expect(pre_i8.vision_dispatches > 0);
        try testing.expect(pre_i8.vision_encode_gpu_ns > 0);

        const dual_i8 = gpu_sess_i8.releaseVisionAndLowerEncoders(&gpu_w_i8);
        try testing.expect(dual_i8.vision.allocated_bytes_released > 0);
        try testing.expect(dual_i8.session.totalAllocatedBytesReleased() > 0);
        try testing.expect(dual_i8.weights.allocated_bytes_released > 0);
        try testing.expect(dual_i8.driverAllocatedAfter() < dual_i8.driverAllocatedBefore());

        var gen_i8 = try gpu_sess_i8.generate(allocator, .{
            .max_new_tokens = 18,
            .capture_pre_sample_logits = true,
        });
        defer gen_i8.deinit();
        try testing.expectEqual(@as(usize, 18), gen_i8.tokens.len);
        for (gen_i8.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(u64, 0), gpu_sess_i8.gpu_stats.vision_decode_dispatches);
        try testing.expectEqual(@as(u64, 0), gpu_sess_i8.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expect(gpu_sess_i8.counters.recall_materializations > 0);
        try testing.expectEqualStrings("lightning", gpu_sess_i8.indexerRoutingMode());
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Rung 7: Path B (level_top) multimodal RecGen CPU vs Metal parity with W=16 SWA, Lightning Indexer K=2, and r1 > 0 open tokens (0 leaks)" {
    const allocator = testing.allocator;

    // Path B (`injection_level = .level_top`): 4 visual tokens directly at A^(2) (= 64 virtual level-0 positions = 4 meta-contexts)
    // + 5 trailing text tokens (tail_q1=1 closed L1 chunk, r1=1 open token -> exercises BOTH pending recall readback AND open SWA stepping!).
    // With W=16, B=16: q_top=4 -> eligibleRecallBlockCount(4, 16, 16) = 3 > 0 (recall activates live on the open token!).
    var lm_meta = model.HierarchyMeta.tinyL2Uniform();
    lm_meta.local_swa_window = 16;
    lm_meta.sparse_recall_top_k = 2;
    lm_meta.lightning_indexer_dim = 16;
    lm_meta.lightning_indexer_heads = 4;
    try lm_meta.validate();

    var vis_cfg = vision.VisionConfig.tinyDeterministic();
    vis_cfg.injection_level = .level_top;
    vis_cfg.image_token_id = 60;
    try vis_cfg.validate();

    const vh = try vis_cfg.toVisionHeader(&lm_meta);
    const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(allocator, lm_meta, vh, 7075);
    defer allocator.free(ckpt_bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, ckpt_bytes);
    defer reader.deinit();

    var loaded_lm = try generation.loadWeightsFromReader(allocator, &reader);
    defer loaded_lm.deinit();
    var cpu_vis = try vision.VisionWeights.loadFromCheckpointReader(allocator, &reader);
    defer cpu_vis.deinit();

    // 16x16 image with patch=4, merge=2 -> 4 visual tokens at A^(2) (= 4 meta-contexts)
    var tile = try core.HostTensor.allocZeroed(allocator, .f32, &.{ 1, 3, 16, 16 });
    defer tile.deinit();
    {
        const s = try tile.asSliceMut(f32);
        for (0..s.len) |i| {
            const x: f32 = @floatFromInt((i * 13 + 7) % 89);
            s[i] = (x / 89.0) * 2.0 - 1.0;
        }
    }
    // 6 trailing tokens -> 1 closed L1 chunk (4) + r1=2 open tokens (> 0)
    const post_prompt = [_]u32{ 5, 9, 14, 21, 27, 33 };
    const segs = [_]vision.PromptSegment{
        .{ .image = .{ .tiles_nchw = &tile } },
        .{ .text = &post_prompt },
    };

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const sess_cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        };

        var cpu_rw = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &loaded_lm.weights);
        defer cpu_rw.deinit();
        var cpu_sess = try generation.GenerationSession.initWithRecGenWeights(allocator, &cpu_rw, sess_cfg);
        defer cpu_sess.deinit();

        var gpu_w = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{
            .precision = .f32,
        });
        defer gpu_w.deinit();
        var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, sess_cfg);
        defer gpu_sess.deinit();

        const cpu_pre = try vision.prefillMultimodalCpu(&cpu_sess, &cpu_vis, &segs, .{});
        const gpu_pre = try gpu_sess.prefillMultimodal(&segs, .{});
        try testing.expectEqual(@as(usize, 4), cpu_pre.visual_tokens_injected);
        try testing.expectEqual(@as(usize, 4), gpu_pre.visual_tokens_injected);
        try testing.expectEqual(@as(usize, 2), cpu_sess.swa_tokens_written);
        try testing.expectEqual(@as(usize, 2), gpu_sess.swa_tokens_written);
        try testing.expect(cpu_sess.counters.recall_materializations > 0);
        try testing.expect(gpu_sess.counters.recall_materializations > 0);

        const cpu_logits = try cpu_sess.nextLogits();
        const gpu_logits = try gpu_sess.nextLogits();
        try testing.expect(maxAbsDiff(cpu_logits, gpu_logits) <= 1e-4);

        const cpu_rel = cpu_sess.releaseLowerEncodersAndWeights();
        const dual = gpu_sess.releaseVisionAndLowerEncoders(&gpu_w);
        try testing.expect(cpu_rel.totalBytesReleased() > 0);
        try testing.expect(dual.vision.allocated_bytes_released > 0);
        try testing.expect(dual.weights.allocated_bytes_released > 0);

        var cpu_gen = try generation.generate(allocator, &cpu_sess, .{
            .max_new_tokens = 12,
            .capture_pre_sample_logits = true,
        });
        defer cpu_gen.deinit();
        var gpu_gen = try gpu_sess.generate(allocator, .{
            .max_new_tokens = 12,
            .capture_pre_sample_logits = true,
        });
        defer gpu_gen.deinit();

        try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
        try testing.expectEqual(cpu_sess.counters, gpu_sess.counters);
        try testing.expect(maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?) <= 1e-4);
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.vision_decode_dispatches);
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
