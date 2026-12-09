const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const vision = refract.vision;
const metal = refract.metal;
const scheduler = refract.scheduler;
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

    // Serialize JSON header + BF16 payload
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

test "V4 SmolVLM safetensors importer: config parse, BF16->FP32 SigLIP load, vocab expansion (64->72), and multimodal RFRT Metal execution" {
    testing.refAllDecls(smolvlm);

    // 1. Verify SmolVLM config.json parser against authentic 256M/500M schema
    const sample_json =
        \\{
        \\  "model_type": "idefics3",
        \\  "image_token_id": 49190,
        \\  "scale_factor": 4,
        \\  "vocab_size": 49280,
        \\  "text_config": { "hidden_size": 960, "num_hidden_layers": 32, "vocab_size": 49280 },
        \\  "vision_config": {
        \\    "image_size": 512, "patch_size": 16, "hidden_size": 768,
        \\    "intermediate_size": 3072, "num_hidden_layers": 12,
        \\    "num_attention_heads": 12, "layer_norm_eps": 1e-6, "num_channels": 3
        \\  }
        \\}
    ;
    const parsed_cfg = try smolvlm.parseSmolVlmConfigJson(testing.allocator, sample_json);
    try testing.expectEqual(@as(u32, 49280), parsed_cfg.vocab_size);
    try testing.expectEqual(@as(u32, 49190), parsed_cfg.vision.image_token_id);
    try testing.expectEqual(@as(u32, 512), parsed_cfg.vision.image_size);
    try testing.expectEqual(@as(u32, 960), parsed_cfg.vision.lm_hidden_dim);
    try testing.expectEqual(@as(u64, 86_433_024), try parsed_cfg.vision.visionTowerParameters());
    try testing.expectEqual(@as(u64, 11_796_480), try parsed_cfg.vision.projectorParameters());

    // 2. Build base RFRT v1 LM checkpoint (V_old = 64, D = 32, D_0_enc = 8)
    const base_meta = model.HierarchyMeta.tinyL2Uniform();
    const base_rfrt_v1 = try model.serializeSyntheticFixture(testing.allocator, base_meta, 4041);
    defer testing.allocator.free(base_rfrt_v1);

    var base_reader = try model.CheckpointReader.openBorrowed(testing.allocator, base_rfrt_v1);
    defer base_reader.deinit();

    // 3. Build synthetic SmolVLM BF16 safetensors with expanded vocab (V_new = 72, image_token_id = 68)
    var vis_cfg = vision.VisionConfig.tinyDeterministic();
    vis_cfg.image_token_id = 68;
    vis_cfg.vision_start_token_id = 67;
    vis_cfg.vision_end_token_id = 67;

    const st_bytes = try buildSyntheticSmolVlmSafetensors(testing.allocator, vis_cfg, 72, 9001);
    defer testing.allocator.free(st_bytes);

    var sf = try model.SafetensorsFile.openBorrowed(testing.allocator, st_bytes);
    defer sf.deinit();

    // 4. Graft & export validated multimodal RFRT bytes
    var graft = try smolvlm.graftAndExportRfrtBytes(testing.allocator, &base_reader, &sf, vis_cfg, 72, .{
        .max_seq_len = 256,
        .num_threads = 2,
    });
    defer graft.deinit();

    try testing.expectEqual(@as(u32, 64), graft.report.base_vocab_size);
    try testing.expectEqual(@as(u32, 72), graft.report.target_vocab_size);
    try testing.expectEqual(@as(u32, 8), graft.report.vocab_rows_added);
    try testing.expectEqual(try vis_cfg.expectedTensorCount(), graft.report.vision_tensors_loaded);
    try testing.expect(std.math.isFinite(graft.report.enc_embed_projection_rmse));

    var mm_reader = try model.CheckpointReader.openBorrowed(testing.allocator, graft.bytes);
    defer mm_reader.deinit();
    try testing.expectEqual(model.FORMAT_VERSION, mm_reader.formatVersion());
    try testing.expect(!mm_reader.provenance().is_synthetic_fixture);
    try testing.expectEqual(@as(u32, 72), mm_reader.meta().vocab_size);
    const vh = try mm_reader.requireVision();
    try testing.expectEqual(@as(u8, 1), vh.injection_level);
    try testing.expectEqual(@as(u32, 68), vh.image_token_id);

    // 5. Verify base vocab rows 0..64 copied verbatim and added rows 64..72 match SmolVLM BF16->FP32
    const old_dec = try base_reader.tensorSlice(f32, "dec_embed.weight");
    const new_dec = try mm_reader.tensorSlice(f32, "dec_embed.weight");
    try testing.expectEqualSlices(f32, old_dec, new_dec[0..old_dec.len]);

    const old_enc = try base_reader.tensorSlice(f32, "enc_embed.weight");
    const new_enc = try mm_reader.tensorSlice(f32, "enc_embed.weight");
    try testing.expectEqualSlices(f32, old_enc, new_enc[0..old_enc.len]);

    const expected_vlm_emb = try testing.allocator.alloc(f32, 72 * 32);
    defer testing.allocator.free(expected_vlm_emb);
    try sf.copyTensorAsF32("model.text_model.embed_tokens.weight", expected_vlm_emb);
    try testing.expectEqualSlices(f32, expected_vlm_emb[64 * 32 .. 72 * 32], new_dec[64 * 32 .. 72 * 32]);

    // Verify new enc_embed rows 64..72 are finite and non-trivial
    var max_new_enc: f32 = 0.0;
    for (new_enc[64 * 8 .. 72 * 8]) |v| {
        try testing.expect(std.math.isFinite(v));
        if (@abs(v) > max_new_enc) max_new_enc = @abs(v);
    }
    try testing.expect(max_new_enc > 1e-6);

    // 6. Verify vision projector weights match safetensors BF16->FP32 verbatim
    const expected_proj = try testing.allocator.alloc(f32, 32 * 64);
    defer testing.allocator.free(expected_proj);
    try sf.copyTensorAsF32("model.connector.modality_projection.proj.weight", expected_proj);
    const mm_proj = try mm_reader.tensorSlice(f32, "vision.projector.weight");
    try testing.expectEqualSlices(f32, expected_proj, mm_proj);

    // 7. Verify the grafted multimodal RFRT executes end-to-end on Apple Silicon Metal with dual release!
    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var mw = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &mm_reader, .{
            .precision = .f32,
        });
        defer mw.deinit();
        var sess = try metal.MetalSession.init(testing.allocator, &device, &kernels, &mw, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .retain_encoder_for_multiturn = true,
        });
        defer sess.deinit();

        var tile = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 1, 3, 16, 16 });
        defer tile.deinit();
        @memset(try tile.asSliceMut(f32), 0.25);

        const prompt = [_]u32{ 1, 2, 68, 3 };
        const segs = [_]vision.PromptSegment{
            .{ .image = .{ .tiles_nchw = &tile } },
            .{ .text = &prompt },
        };
        const pre_rep = try sess.prefillMultimodal(&segs, .{});
        try testing.expectEqual(@as(usize, 4), pre_rep.visual_tokens_injected);

        const dual = sess.releaseVisionAndLowerEncoders(&mw);
        try testing.expect(dual.vision.allocated_bytes_released > 0);
        try testing.expect(dual.weights.allocated_bytes_released > 0);
        try testing.expect(mw.visionTowerReleased());
        try testing.expect(mw.lowerEncodersReleased());

        var gen = try sess.generate(testing.allocator, .{ .max_new_tokens = 4 });
        defer gen.deinit();
        try testing.expectEqual(@as(usize, 4), gen.tokens.len);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.vision_decode_dispatches);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.lower_encoder_decode_dispatches);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "V5 MultimodalBudget: 1..64-frame video scaling, exact 64x patch-to-KV compression, dual-release RecGen, and c=1..32 capacity" {
    testing.refAllDecls(scheduler.budget);

    const m5_max_80pct_budget: u64 = 86 * 1024 * 1024 * 1024; // ~86 GiB (80% of 107.52 GiB working set)

    const lm_256 = try generation.weights_io.metaToConfig(&vision.smolPhoton256LmMeta());
    const vis_256 = vision.VisionConfig.siglip_base_512_smolvlm256();
    const lm_500 = try generation.weights_io.metaToConfig(&vision.smolPhoton500LmMeta());
    const vis_500 = vision.VisionConfig.siglip_base_512_smolvlm500();

    for ([_]struct { lm: photon.PhotonConfig, vis: vision.VisionConfig }{
        .{ .lm = lm_256, .vis = vis_256 },
        .{ .lm = lm_500, .vis = vis_500 },
    }) |m| {
        const w_1 = try scheduler.MultimodalBudget.estimateSession(&m.lm, &m.vis, .{
            .num_frames = 1,
            .text_tokens = 8128,
            .kv_dtype = .bf16,
            .weight_precision = .i8_row_f16,
            .mode = .rec_gen,
        });
        const w_5 = try scheduler.MultimodalBudget.estimateSession(&m.lm, &m.vis, .{
            .num_frames = 5,
            .text_tokens = 7872,
            .kv_dtype = .bf16,
            .weight_precision = .i8_row_f16,
            .mode = .rec_gen,
        });
        const w_64 = try scheduler.MultimodalBudget.estimateSession(&m.lm, &m.vis, .{
            .num_frames = 64,
            .text_tokens = 4096,
            .kv_dtype = .bf16,
            .weight_precision = .i8_row_f16,
            .mode = .rec_gen,
        });

        // Exact 64x patch-to-KV^(2) compression across 1, 5, and 64 frames!
        // 1,024 patches/frame -> 64 Level-1 tokens -> 16 Level-2 KV slots
        try testing.expectApproxEqAbs(@as(f64, 64.0), w_1.patch_to_top_kv_compression_ratio, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 64.0), w_5.patch_to_top_kv_compression_ratio, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 64.0), w_64.patch_to_top_kv_compression_ratio, 1e-9);
        try testing.expectEqual(@as(u64, 16), w_1.top_visual_slots);
        try testing.expectEqual(@as(u64, 80), w_5.top_visual_slots);
        try testing.expectEqual(@as(u64, 1024), w_64.top_visual_slots);
        try testing.expectEqual(@as(u64, 1280), w_64.top_total_slots); // 1024 visual + 256 text

        // O(1) local decoder KV stays strictly invariant from 1 -> 64 frames!
        try testing.expectEqual(w_1.kv_dec_local_logical_bytes, w_5.kv_dec_local_logical_bytes);
        try testing.expectEqual(w_1.kv_dec_local_logical_bytes, w_64.kv_dec_local_logical_bytes);

        // RecGen steady-state KV drops lower-encoder KV^(1) completely
        try testing.expect(w_64.kv_lower_logical_bytes > w_64.kv_top_logical_bytes);
        try testing.expectEqual(w_64.kv_top_logical_bytes + w_64.kv_dec_local_logical_bytes, w_64.steady_state_kv_logical_bytes);
        try testing.expect(w_64.vit_peak_scratch_bytes_per_tile > 0);
        try testing.expect(w_64.peak_prefill_session_bytes > w_64.steady_state_session_bytes);

        // Dual post-prefill weight release frees BOTH vision_tower and lower_encoder groups
        const wt = try scheduler.MultimodalBudget.estimateWeights(&m.lm, &m.vis, .{
            .weight_precision = .i8_row_f16,
            .mode = .rec_gen,
            .release_vision_after_prefill = true,
            .release_lower_encoders_after_prefill = true,
        });
        try testing.expectEqual(wt.core_decode_bytes, wt.steady_state_weights_bytes);
        try testing.expectEqual(wt.vision_tower_bytes + wt.lower_encoder_bytes, wt.dual_released_weight_bytes);
        try testing.expect(wt.dual_released_weight_bytes > 0);

        // Multi-session capacity: c=1, c=8, c=32 64-frame video sessions all fit comfortably in M5 Max budget!
        for ([_]usize{ 1, 8, 32 }) |c| {
            const cap = try scheduler.MultimodalBudget.estimateMultiSession(&m.lm, &m.vis, .{
                .num_frames = 64,
                .text_tokens = 4096,
                .kv_dtype = .bf16,
                .weight_precision = .i8_row_f16,
                .mode = .rec_gen,
            }, c, m5_max_80pct_budget);
            try testing.expect(cap.fits_budget);
            try testing.expect(cap.max_concurrent_sessions_in_budget >= 32);
            try testing.expect(cap.steady_state_total_bytes < cap.peak_prefill_total_bytes);
        }

        // Tight budget rejects oversized concurrency cleanly
        const tight = try scheduler.MultimodalBudget.estimateMultiSession(&m.lm, &m.vis, .{
            .num_frames = 64,
            .text_tokens = 4096,
            .kv_dtype = .bf16,
            .weight_precision = .i8_row_f16,
            .mode = .rec_gen,
        }, 32, 64 * 1024 * 1024);
        try testing.expect(!tight.fits_budget);
        try testing.expectEqual(@as(usize, 0), tight.max_concurrent_sessions_in_budget);
    }
}

test "V5 vision sensitivity: two distinct in-memory PNGs produce measurably different Metal next-token logits (> 1e-3)" {
    // Generate two visually distinct 32x32 RGB PNGs purely in Zig
    const w: u32 = 32;
    const h: u32 = 32;
    const rgb_a = try testing.allocator.alloc(u8, w * h * 3);
    defer testing.allocator.free(rgb_a);
    const rgb_b = try testing.allocator.alloc(u8, w * h * 3);
    defer testing.allocator.free(rgb_b);

    for (0..h) |y| {
        for (0..w) |x| {
            const off = (y * w + x) * 3;
            // Pattern A: high-contrast bright red horizontal bars
            const bar = ((y / 4) % 2) == 0;
            rgb_a[off + 0] = if (bar) 250 else 10;
            rgb_a[off + 1] = 15;
            rgb_a[off + 2] = 15;

            // Pattern B: high-contrast cyan/white vertical checkerboard
            const chk = (((x / 4) + (y / 4)) % 2) == 0;
            rgb_b[off + 0] = if (chk) 10 else 245;
            rgb_b[off + 1] = if (chk) 240 else 250;
            rgb_b[off + 2] = if (chk) 250 else 250;
        }
    }

    const png_a = try smolvlm.encodeRgb8Png(testing.allocator, w, h, rgb_a);
    defer testing.allocator.free(png_a);
    const png_b = try smolvlm.encodeRgb8Png(testing.allocator, w, h, rgb_b);
    defer testing.allocator.free(png_b);

    // Decode via Apple native ImageIO -> resize -> normalize
    var rgba_a = try vision.decodeMemory(png_a, vision.image_io.DEFAULT_MAX_DIM);
    defer rgba_a.deinit();
    var rgba_b = try vision.decodeMemory(png_b, vision.image_io.DEFAULT_MAX_DIM);
    defer rgba_b.deinit();

    const lm_meta = model.HierarchyMeta.tinyL2Uniform();
    const vis_cfg = vision.VisionConfig.tinyDeterministic();
    const vh = try vis_cfg.toVisionHeader(&lm_meta);

    var res_a = try vision.resizeRgba8Bilinear(testing.allocator, rgba_a.view(), vh.image_size, vh.image_size);
    defer res_a.deinit();
    var res_b = try vision.resizeRgba8Bilinear(testing.allocator, rgba_b.view(), vh.image_size, vh.image_size);
    defer res_b.deinit();

    var norm_a = try vision.normalizeToPlanarChw(testing.allocator, res_a.view(), vh.image_mean, vh.image_std);
    defer norm_a.deinit();
    var norm_b = try vision.normalizeToPlanarChw(testing.allocator, res_b.view(), vh.image_mean, vh.image_std);
    defer norm_b.deinit();

    const ckpt_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 51515);
    defer testing.allocator.free(ckpt_bytes);
    var reader = try model.CheckpointReader.openBorrowed(testing.allocator, ckpt_bytes);
    defer reader.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var mw = try metal.MetalPhotonWeights.uploadFromCheckpointReader(testing.allocator, &device, &reader, .{
            .precision = .f32,
        });
        defer mw.deinit();

        const scfg = generation.SessionConfig{ .mode = .rec_gen, .max_context_tokens = 256 };
        var sess_a = try metal.MetalSession.init(testing.allocator, &device, &kernels, &mw, scfg);
        defer sess_a.deinit();
        var sess_b = try metal.MetalSession.init(testing.allocator, &device, &kernels, &mw, scfg);
        defer sess_b.deinit();

        const prompt = [_]u32{ 4, 9, 15, 22, 31 };
        const segs_a = [_]vision.PromptSegment{
            .{ .image = .{ .tiles_nchw = &norm_a } },
            .{ .text = &prompt },
        };
        const segs_b = [_]vision.PromptSegment{
            .{ .image = .{ .tiles_nchw = &norm_b } },
            .{ .text = &prompt },
        };

        _ = try sess_a.prefillMultimodal(&segs_a, .{});
        _ = try sess_b.prefillMultimodal(&segs_b, .{});

        const diff = maxAbsDiff(try sess_a.nextLogits(), try sess_b.nextLogits());
        try testing.expect(diff > 1e-3);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
