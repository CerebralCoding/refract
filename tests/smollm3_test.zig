const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;
const metal = refract.metal;
const sched = refract.scheduler;
const conversion = refract.conversion;
const teacher = conversion.teacher;
const conv_init = conversion.init;
const metal_distill = conversion.metal_distill;

const SafetensorsFile = model.SafetensorsFile;
const ShardedSafetensors = model.ShardedSafetensors;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const BufferSlice = metal.BufferSlice;
const SplitKScratchBuffers = metal.SplitKScratchBuffers;
const ConcurrentScheduler = sched.ConcurrentScheduler;

const SyntheticTensorSpec = struct {
    name: []const u8,
    dtype: model.SafetensorsDType,
    shape: []const usize,
    raw_bytes: []const u8,
};

fn buildSafetensorsBytes(
    allocator: std.mem.Allocator,
    specs: []const SyntheticTensorSpec,
) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);

    try hdr.append(allocator, '{');
    var offset: usize = 0;
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(allocator, ',');
        const end = offset + sp.raw_bytes.len;
        try hdr.print(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ sp.name, sp.dtype.name() });
        for (sp.shape, 0..) |dim, di| {
            if (di > 0) try hdr.append(allocator, ',');
            try hdr.print(allocator, "{d}", .{dim});
        }
        try hdr.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        offset = end;
    }
    try hdr.append(allocator, '}');

    const total_len = 8 + hdr.items.len + offset;
    const out = try allocator.alloc(u8, total_len);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var cur = 8 + hdr.items.len;
    for (specs) |sp| {
        @memcpy(out[cur .. cur + sp.raw_bytes.len], sp.raw_bytes);
        cur += sp.raw_bytes.len;
    }
    return out;
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

test "SMOLLM3-1: multi-shard safetensors index + loader round-trip, single-file fallback, and strict error rejection" {
    const allocator = testing.allocator;

    // Prepare deterministic F32, BF16, F16 tensor payloads across 2 shards.
    const t0_vals = [_]f32{ 1.25, -2.5, 0.75, 4.0, -0.125, 3.5 };
    var t0_bytes: [t0_vals.len * 4]u8 = undefined;
    for (t0_vals, 0..) |v, i| {
        std.mem.writeInt(u32, t0_bytes[i * 4 ..][0..4], @bitCast(v), .little);
    }

    const t1_vals = [_]f32{ -1.5, 0.5, 2.0, -4.0 };
    var t1_bytes: [t1_vals.len * 2]u8 = undefined;
    for (t1_vals, 0..) |v, i| {
        const bf = core.Bf16.fromF32(v);
        std.mem.writeInt(u16, t1_bytes[i * 2 ..][0..2], bf.bits, .little);
    }

    const t2_vals = [_]f32{ 0.25, -0.75, 1.5, 6.0 };
    var t2_bytes: [t2_vals.len * 2]u8 = undefined;
    for (t2_vals, 0..) |v, i| {
        const h: f16 = @floatCast(v);
        std.mem.writeInt(u16, t2_bytes[i * 2 ..][0..2], @bitCast(h), .little);
    }

    const t3_vals = [_]f32{ 10.0, -20.0, 30.0 };
    var t3_bytes: [t3_vals.len * 4]u8 = undefined;
    for (t3_vals, 0..) |v, i| {
        std.mem.writeInt(u32, t3_bytes[i * 4 ..][0..4], @bitCast(v), .little);
    }

    const shard1_bytes = try buildSafetensorsBytes(allocator, &.{
        .{ .name = "model.embed_tokens.weight", .dtype = .f32, .shape = &.{ 2, 3 }, .raw_bytes = &t0_bytes },
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .dtype = .bf16, .shape = &.{ 2, 2 }, .raw_bytes = &t1_bytes },
    });
    defer allocator.free(shard1_bytes);

    const shard2_bytes = try buildSafetensorsBytes(allocator, &.{
        .{ .name = "model.layers.1.self_attn.q_proj.weight", .dtype = .f16, .shape = &.{ 2, 2 }, .raw_bytes = &t2_bytes },
        .{ .name = "model.norm.weight", .dtype = .f32, .shape = &.{3}, .raw_bytes = &t3_bytes },
    });
    defer allocator.free(shard2_bytes);

    // 1. Multi-shard openDir + exact round-trip across both shards.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();

        const index_json =
            \\{
            \\  "metadata": { "total_size": 44 },
            \\  "weight_map": {
            \\    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            \\    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            \\    "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
            \\    "model.norm.weight": "model-00002-of-00002.safetensors"
            \\  }
            \\}
        ;
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = shard1_bytes });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = shard2_bytes });

        var ssf = try ShardedSafetensors.openDir(allocator, tmp.dir, testing.io);
        defer ssf.deinit();

        try testing.expectEqual(@as(usize, 2), ssf.shardCount());
        try testing.expectEqual(@as(usize, 4), ssf.tensorCount());
        try testing.expect(ssf.findTensor("nonexistent") == null);

        var out0: [6]f32 = undefined;
        try ssf.copyTensorAsF32("model.embed_tokens.weight", &out0);
        try testing.expectEqualSlices(f32, &t0_vals, &out0);

        var out1: [4]f32 = undefined;
        try ssf.copyTensorAsF32("model.layers.0.self_attn.q_proj.weight", &out1);
        try testing.expectEqualSlices(f32, &t1_vals, &out1);

        var out2: [4]f32 = undefined;
        try ssf.copyTensorAsF32("model.layers.1.self_attn.q_proj.weight", &out2);
        try testing.expectEqualSlices(f32, &t2_vals, &out2);

        var out3: [3]f32 = undefined;
        try ssf.copyTensorAsF32("model.norm.weight", &out3);
        try testing.expectEqualSlices(f32, &t3_vals, &out3);

        const raw_norm = try ssf.tensorBytes("model.norm.weight");
        try testing.expectEqualSlices(u8, &t3_bytes, raw_norm);
    }

    // 2. Single-file fallback via openDir (`model.safetensors`).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = shard1_bytes });

        var ssf = try ShardedSafetensors.openDir(allocator, tmp.dir, testing.io);
        defer ssf.deinit();
        try testing.expectEqual(@as(usize, 1), ssf.shardCount());
        try testing.expectEqual(@as(usize, 2), ssf.tensorCount());

        var out0: [6]f32 = undefined;
        try ssf.copyTensorAsF32("model.embed_tokens.weight", &out0);
        try testing.expectEqualSlices(f32, &t0_vals, &out0);
    }

    // 3. Strict error rejection: missing shard, path traversal, shard tensor mismatch, empty index.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();

        const missing_shard_idx =
            \\{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00002.safetensors","model.norm.weight":"model-00002-of-00002.safetensors"}}
        ;
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = missing_shard_idx });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = shard1_bytes });
        try testing.expectError(error.MissingShard, ShardedSafetensors.openDir(allocator, tmp.dir, testing.io));

        const traversal_idx =
            \\{"weight_map":{"model.embed_tokens.weight":"../escape.safetensors"}}
        ;
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = traversal_idx });
        try testing.expectError(error.InvalidShardPath, ShardedSafetensors.openDir(allocator, tmp.dir, testing.io));

        const mismatch_idx =
            \\{"weight_map":{"model.does_not_exist":"model-00001-of-00002.safetensors"}}
        ;
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = mismatch_idx });
        try testing.expectError(error.ShardTensorMismatch, ShardedSafetensors.openDir(allocator, tmp.dir, testing.io));

        const empty_idx =
            \\{"weight_map":{}}
        ;
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = empty_idx });
        try testing.expectError(error.InvalidIndexJson, ShardedSafetensors.openDir(allocator, tmp.dir, testing.io));
    }
}

test "SMOLLM3-2: exact SmolLM3-3B config.json parsing, no_rope_layers 3:1 RoPE/NoPE, and zero-drop smol3b U-Net preset" {
    const allocator = testing.allocator;

    const smollm3_json =
        \\{
        \\  "architectures": ["SmolLM3ForCausalLM"],
        \\  "attention_bias": false,
        \\  "bos_token_id": 128000,
        \\  "eos_token_id": 128012,
        \\  "hidden_act": "silu",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 11008,
        \\  "max_position_embeddings": 65536,
        \\  "mlp_bias": false,
        \\  "model_type": "smollm3",
        \\  "no_rope_layer_interval": 4,
        \\  "no_rope_layers": [1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0],
        \\  "num_attention_heads": 16,
        \\  "num_hidden_layers": 36,
        \\  "num_key_value_heads": 4,
        \\  "rms_norm_eps": 1e-06,
        \\  "rope_theta": 5000000.0,
        \\  "tie_word_embeddings": true,
        \\  "vocab_size": 128256
        \\}
    ;

    const cfg = try teacher.TeacherConfig.parseConfigJson(allocator, smollm3_json);
    try testing.expect(cfg.isSmolLm3_3B());
    try testing.expectEqual(@as(u64, 3_075_098_624), cfg.totalParams());
    try testing.expectEqual(@as(usize, 128), cfg.head_dim);
    try testing.expectEqual(@as(usize, 65536), cfg.max_position_embeddings);
    try testing.expectEqual(@as(f32, 5_000_000.0), cfg.rope_theta);
    try testing.expectApproxEqAbs(@as(f32, 1e-6), cfg.norm_eps, 1e-12);
    try testing.expect(cfg.hasNoRopeLayers());
    for (0..36) |li| {
        try testing.expectEqual(((li + 1) % 4) != 0, cfg.layerUsesRope(li));
    }

    // Verify `no_rope_layer_interval` fallback when `no_rope_layers` is omitted.
    const interval_only_json =
        \\{
        \\  "model_type": "smollm3",
        \\  "hidden_size": 256,
        \\  "intermediate_size": 512,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "num_hidden_layers": 8,
        \\  "no_rope_layer_interval": 4,
        \\  "vocab_size": 64
        \\}
    ;
    const cfg_iv = try teacher.TeacherConfig.parseConfigJson(allocator, interval_only_json);
    for (0..8) |li| {
        try testing.expectEqual(((li + 1) % 4) != 0, cfg_iv.layerUsesRope(li));
    }

    // Verify zero-drop `smol3b` 9L/stack U-Net preset & exact RFRT manifest (ZERO schema changes).
    const spec = try conv_init.resolveTargetSpecWithLayerMap(cfg, .auto, .unet);
    try testing.expectEqual(conv_init.ConversionPreset.smol3b, spec.resolved_preset);
    try testing.expectEqual(@as(usize, 0), spec.dropped_layers);
    try testing.expectEqual(@as(usize, 9), spec.target_cfg.n_layers);
    try testing.expectEqual(@as(usize, 512), spec.target_cfg.d_0_enc);
    try testing.expectEqual(@as(usize, 2048), spec.target_cfg.d_model);
    try testing.expectEqual(@as(usize, 11008), spec.target_cfg.d_ff);
    try testing.expectEqual(@as(usize, 16), spec.target_cfg.n_heads);
    try testing.expectEqual(@as(usize, 4), spec.target_cfg.n_kv_heads);
    try testing.expectEqual(@as(usize, 128), spec.target_cfg.head_dim);
    try testing.expectEqual(@as(usize, 128256), spec.target_cfg.vocab_size);
    try testing.expectEqual(@as(u32, 128), spec.target_cfg.local_swa_window);
    try testing.expectEqual(@as(u32, 4), spec.target_cfg.sparse_recall_top_k);
    try testing.expectEqual(@as(u32, 128), spec.target_cfg.lightning_indexer_dim);
    try testing.expectEqual(@as(u32, 4), spec.target_cfg.lightning_indexer_heads);
    try testing.expectEqualSlices(usize, &.{ 4, 5, 6, 7, 8, 9, 10, 11, 12 }, spec.mapping.enc1Slice());
    try testing.expectEqualSlices(usize, &.{ 13, 14, 15, 16, 17, 18, 19, 20, 21 }, spec.mapping.enc2Slice());
    try testing.expectEqualSlices(usize, &.{ 22, 23, 24, 25, 26, 27, 28, 29, 30 }, spec.mapping.dec2Slice());
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 31, 32, 33, 34, 35 }, spec.mapping.dec1Slice());

    const breakdown = try photon.param_count.compute(&spec.target_cfg);
    try testing.expectEqual(conv_init.SMOLPHOTON_3B_L2_U9_EXACT_PARAMS, breakdown.total);

    const meta = try gen.configToMeta(&spec.target_cfg, 65536);
    var manifest = try model.generateExpectedManifest(allocator, &meta);
    defer manifest.deinit();
    try testing.expectEqual(conv_init.SMOLPHOTON_3B_L2_U9_EXACT_PARAMS, try manifest.totalParameters());

    var lower_enc: u64 = 0;
    for (manifest.tensors) |t| {
        if (t.group == .lower_encoder) {
            lower_enc += @intCast(t.shape.numel() catch unreachable);
        }
    }
    try testing.expectEqual(conv_init.SMOLPHOTON_3B_L2_U9_LOWER_ENCODER_PARAMS, lower_enc);

    const adapters: u64 = breakdown.enc_embed +
        breakdown.levels[1].chunker +
        breakdown.levels[0].converter +
        breakdown.levels[1].converter +
        breakdown.start_latent +
        4 * @as(u64, spec.target_cfg.d_model) +
        breakdown.lightning_indexer;
    try testing.expectEqual(conv_init.SMOLPHOTON_3B_L2_U9_ADAPTER_PARAMS, adapters);
}

test "SMOLLM3-3: no_rope_layers (3:1 RoPE/NoPE) CPU-vs-Metal teacher parity (<= 1e-4, head_dim=128, 16:4 GQA)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var rope_mask: [teacher.MAX_TEACHER_LAYERS]bool = @splat(true);
        rope_mask[3] = false; // 3:1 RoPE/NoPE (layers 0,1,2 = RoPE, layer 3 = NoPE)

        const cfg = teacher.TeacherConfig{
            .vocab_size = 48,
            .d_model = 2048,
            .d_ff = 256,
            .n_heads = 16,
            .n_kv_heads = 4,
            .head_dim = 128,
            .n_layers = 4,
            .rope_theta = 5_000_000.0,
            .norm_eps = 1e-6,
            .max_position_embeddings = 1024,
            .tie_word_embeddings = true,
            .bos_token_id = 0,
            .eos_token_id = 1,
            .no_rope_layer_interval = 4,
            .use_rope_layer = rope_mask,
        };

        var tw = try teacher.TeacherWeights.allocZeroed(allocator, cfg);
        defer tw.deinit();

        var rng = reference.DeterministicRng.init(20261210);
        for (try tw.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
        @memset(try tw.final_norm.asSliceMut(f32), 1.0);
        for (tw.layers) |*layer| {
            @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
            for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
            for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
            for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.03);
        }

        const tokens = [_]u32{ 3, 17, 9, 41, 22, 6, 35, 11 };
        const cpu_logits = try allocator.alloc(f32, tokens.len * cfg.vocab_size);
        defer allocator.free(cpu_logits);
        try teacher.forwardLogits(allocator, &tw, &tokens, cpu_logits, 4);

        // Verify CPU KV-cached step matches CPU full forwardLogits on NoPE layers.
        var kv = try teacher.TeacherKvCache.init(allocator, &cfg, 32);
        defer kv.deinit();
        const cached_last = try allocator.alloc(f32, cfg.vocab_size);
        defer allocator.free(cached_last);
        try teacher.teacherCachedStep(allocator, &tw, &kv, tokens[0..5], cached_last, 4);
        for (tokens[5..]) |t| {
            try teacher.teacherCachedStep(allocator, &tw, &kv, &.{t}, cached_last, 4);
        }
        const cpu_last = cpu_logits[(tokens.len - 1) * cfg.vocab_size ..][0..cfg.vocab_size];
        try testing.expect(maxAbsDiff(cpu_last, cached_last) <= 1e-5);

        // Verify MetalTeacherRunner FP32 matches CPU FP32 <= 1e-4 on 3:1 RoPE/NoPE.
        var tr_f32 = try metal_distill.MetalTeacherRunner.initWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &tw,
            .f32,
        );
        defer tr_f32.deinit();

        const gpu_logits = try tr_f32.forwardBatchLogits(&.{&tokens});
        const diff = maxAbsDiff(cpu_logits, gpu_logits.data);
        try testing.expect(diff <= 1e-4);

        // Verify NoPE layer actually changed outputs vs all-RoPE (non-vacuous check).
        var tw_all_rope = tw;
        tw_all_rope.config.use_rope_layer = @splat(true);
        tw_all_rope.config.no_rope_layer_interval = 0;
        const cpu_all_rope = try allocator.alloc(f32, tokens.len * cfg.vocab_size);
        defer allocator.free(cpu_all_rope);
        try teacher.forwardLogits(allocator, &tw_all_rope, &tokens, cpu_all_rope, 4);
        try testing.expect(maxAbsDiff(cpu_logits, cpu_all_rope) > 1e-4);

        // Verify BF16-NAX MetalTeacherRunner runs cleanly with BF16-only 2D weight arena.
        if (train_kernels.hasBf16Nax()) {
            var tr_bf16 = try metal_distill.MetalTeacherRunner.initWithPrecision(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                &tw,
                .bf16_nax,
            );
            defer tr_bf16.deinit();

            // Weight arena should only hold embed_tokens + norms (no FP32 2D layer matrices).
            try testing.expect(tr_bf16.weight_arena.capacity < tr_f32.weight_arena.capacity / 4);
            const tk = try tr_bf16.forwardBatchTopK(&.{&tokens}, 16, 2.0);
            try testing.expectEqual(@as(usize, 16), tk.top_k);
            try testing.expectEqual((tokens.len - 1) * 16, tk.ids.data.len);
            for (tk.probs.data) |p| try testing.expect(std.math.isFinite(p) and p >= 0.0);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "SMOLLM3-4: SmolPHOTON-3B geometry (head_dim=128, 16:4 GQA, W=16, Lightning Indexer, H=16 halo) CPU-vs-Metal RecGen + i8-nax16 + kv-i8 + Split-K + batched_nax parity" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        // 1. Direct Split-K FlashDecoding (FP32 and INT8 KV) parity at head_dim=128, 16:4 GQA, kv_len=544!
        {
            const n_heads: usize = 16;
            const n_kv_heads: usize = 4;
            const head_dim: usize = 128;
            const kv_len: usize = 544; // > SPLITK_MIN_KV_LEN = 512
            const num_splits = PhotonKernelLib.splitKNumSplits(kv_len, n_heads, metal.SPLITK_MAX_SPLITS);
            try testing.expect(num_splits >= 2);

            var rng = reference.DeterministicRng.init(20261211);
            const q_host = try allocator.alloc(f32, n_heads * head_dim);
            defer allocator.free(q_host);
            const k_host = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
            defer allocator.free(k_host);
            const v_host = try allocator.alloc(f32, kv_len * n_kv_heads * head_dim);
            defer allocator.free(v_host);
            for (q_host) |*x| x.* = rng.nextNormal(0.5);
            for (k_host) |*x| x.* = rng.nextNormal(0.5);
            for (v_host) |*x| x.* = rng.nextNormal(0.5);

            var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
            defer q_buf.deinit();
            try q_buf.writeSlice(f32, q_host);
            var k_buf = try device.allocShared(k_host.len * @sizeOf(f32));
            defer k_buf.deinit();
            try k_buf.writeSlice(f32, k_host);
            var v_buf = try device.allocShared(v_host.len * @sizeOf(f32));
            defer v_buf.deinit();
            try v_buf.writeSlice(f32, v_host);

            var k_i8 = try device.allocPrivate(k_host.len);
            defer k_i8.deinit();
            var v_i8 = try device.allocPrivate(v_host.len);
            defer v_i8.deinit();
            var k_sc = try device.allocPrivate(kv_len * n_kv_heads * @sizeOf(f32));
            defer k_sc.deinit();
            var v_sc = try device.allocPrivate(kv_len * n_kv_heads * @sizeOf(f32));
            defer v_sc.deinit();

            var sk_max = try device.allocPrivate(n_heads * metal.SPLITK_MAX_SPLITS * @sizeOf(f32));
            defer sk_max.deinit();
            var sk_sum = try device.allocPrivate(n_heads * metal.SPLITK_MAX_SPLITS * @sizeOf(f32));
            defer sk_sum.deinit();
            var sk_out = try device.allocPrivate(n_heads * metal.SPLITK_MAX_SPLITS * head_dim * @sizeOf(f32));
            defer sk_out.deinit();
            const splitk = SplitKScratchBuffers{
                .partial_max = BufferSlice.whole(&sk_max),
                .partial_sum = BufferSlice.whole(&sk_sum),
                .partial_out = BufferSlice.whole(&sk_out),
                .max_splits = metal.SPLITK_MAX_SPLITS,
            };

            var out_f32_ref = try device.allocShared(n_heads * head_dim * @sizeOf(f32));
            defer out_f32_ref.deinit();
            var out_f32_sk = try device.allocShared(n_heads * head_dim * @sizeOf(f32));
            defer out_f32_sk.deinit();
            var out_i8_ref = try device.allocShared(n_heads * head_dim * @sizeOf(f32));
            defer out_i8_ref.deinit();
            var out_i8_sk = try device.allocShared(n_heads * head_dim * @sizeOf(f32));
            defer out_i8_sk.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                try kernels.encodeKvCacheAppendI8(
                    &enc,
                    BufferSlice.whole(&k_buf),
                    BufferSlice.whole(&v_buf),
                    BufferSlice.whole(&k_i8),
                    BufferSlice.whole(&v_i8),
                    BufferSlice.whole(&k_sc),
                    BufferSlice.whole(&v_sc),
                    kv_len,
                    n_kv_heads,
                    head_dim,
                    0,
                    kv_len,
                );
                enc.memoryBarrier();
                try kernels.encodeCausalSdpa(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), BufferSlice.whole(&out_f32_ref), 1, kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1);
                try kernels.encodeCausalSdpaSplitK(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_buf), BufferSlice.whole(&v_buf), splitk, BufferSlice.whole(&out_f32_sk), kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1, num_splits);
                enc.memoryBarrier();
                try kernels.encodeCausalSdpaKvI8(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_i8), BufferSlice.whole(&v_i8), BufferSlice.whole(&k_sc), BufferSlice.whole(&v_sc), BufferSlice.whole(&out_i8_ref), 1, kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1);
                try kernels.encodeCausalSdpaSplitKKvI8(&enc, BufferSlice.whole(&q_buf), BufferSlice.whole(&k_i8), BufferSlice.whole(&v_i8), BufferSlice.whole(&k_sc), BufferSlice.whole(&v_sc), splitk, BufferSlice.whole(&out_i8_sk), kv_len, n_heads, n_kv_heads, head_dim, kv_len - 1, num_splits);
                enc.end();
            }
            _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "smollm3_splitk_hd128");

            try testing.expect(maxAbsDiff(try out_f32_ref.asSliceConst(f32), try out_f32_sk.asSliceConst(f32)) <= 1e-4);
            try testing.expect(maxAbsDiff(try out_i8_ref.asSliceConst(f32), try out_i8_sk.asSliceConst(f32)) <= 1e-4);
        }

        // 2. Full SmolPHOTON-3B geometry (`head_dim=128`, `16:4` GQA, `W=16`, Lightning Indexer, `H=16` halo):
        //    CPU-vs-Metal FP32 RecGen parity (<= 1e-4, 0 lower disp.) + i8-nax16 + kv-i8 + batched_nax parity!
        const cfg = try PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
            .vocab_size = 64,
            .d_0_enc = 512,
            .d_model = 2048,
            .d_ff = 256,
            .n_heads = 16,
            .n_kv_heads = 4,
            .head_dim = 128,
            .n_layers = 1,
            .rope_theta = 5_000_000.0,
            .norm_eps = 1e-6,
            .local_swa_window = 16,
            .sparse_recall_top_k = 4,
            .lightning_indexer_dim = 32,
            .lightning_indexer_heads = 4,
        });

        var weights = try reference.initSyntheticWeights(allocator, cfg, 20261212);
        defer weights.deinit();

        // Prompt length 48 = 3 meta-blocks (16 tokens each) -> triggers H=16 halo + Lightning Indexer recall beyond W=16!
        var prompt: [48]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % cfg.vocab_size);
        const decode_steps: usize = 6;
        const sess_cfg = gen.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 128,
            .ignore_eos = true,
            .retain_encoder_for_multiturn = false,
            .sparse_recall_top_k_override = 4,
            .sampling = .{ .mode = .greedy },
        };

        // 2a. CPU vs Metal FP32 RecGen exact parity
        var cpu_sess = try gen.GenerationSession.init(allocator, &weights, sess_cfg);
        defer cpu_sess.deinit();
        try gen.runPrefill(&cpu_sess, &prompt);

        var mw_f32 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{});
        defer mw_f32.deinit();
        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &mw_f32, sess_cfg);
        defer gpu_sess.deinit();
        try gpu_sess.prefill(&prompt);

        try testing.expect(maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits()) <= 1e-4);

        var cpu_res = try gen.generate(allocator, &cpu_sess, .{
            .max_new_tokens = decode_steps,
            .capture_pre_sample_logits = true,
        });
        defer cpu_res.deinit();

        var gpu_res = try gpu_sess.generate(allocator, .{
            .max_new_tokens = decode_steps,
            .capture_pre_sample_logits = true,
        });
        defer gpu_res.deinit();

        try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
        try testing.expect(maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?) <= 1e-4);
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);

        // 2b. i8-nax16 + kv-i8 single-session vs batched_nax (ConcurrentScheduler batch=4) parity!
        const precision: metal.photon_weights.WeightPrecision = if (int8.hasNaxF16()) .i8_row_f16 else .i8_row;
        var mw_i8 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{
            .precision = precision,
        });
        defer mw_i8.deinit();

        var single_i8 = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &mw_i8, sess_cfg, .i8);
        defer single_i8.deinit();
        try single_i8.prefill(&prompt);

        var single_res = try single_i8.generate(allocator, .{
            .max_new_tokens = decode_steps,
            .capture_pre_sample_logits = true,
        });
        defer single_res.deinit();
        try testing.expectEqual(@as(u64, 0), single_i8.gpu_stats.lower_encoder_decode_dispatches);

        const batch_c: usize = 4;
        var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &mw_i8, .{
            .max_concurrency = batch_c,
            .execution_mode = .batched_nax,
            .kv_precision = .i8,
            .borrowed_int8_kernels = &int8,
        });
        defer scheduler.deinit();

        var ids: [batch_c]u64 = undefined;
        for (0..batch_c) |bi| {
            ids[bi] = try scheduler.submit(.{
                .prompt = &prompt,
                .max_new_tokens = decode_steps,
                .session_config = sess_cfg,
                .capture_pre_sample_logits = true,
            });
        }
        const m = try scheduler.runAll();
        try testing.expectEqual(@as(u64, batch_c), m.total_requests_completed);
        try testing.expectEqual(@as(u64, 0), m.total_requests_cancelled);
        if (precision == .i8_row_f16 and int8.hasNaxF16()) {
            try testing.expect(scheduler.batchedGpuStats().int8_nax_f16_dispatches > 0);
        }

        for (ids) |rid| {
            const rm = try scheduler.requestMetrics(rid);
            try testing.expectEqual(@as(u64, 0), rm.gpu_stats.lower_encoder_decode_dispatches);
            const toks = try scheduler.requestTokens(rid);
            const logits = (try scheduler.requestCapturedLogits(rid)).?;
            try testing.expect(maxAbsDiff(single_res.pre_sample_logits.?, logits) <= 5e-2);
            try testing.expectEqualSlices(u32, single_res.tokens, toks);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "SMOLLM3-5: ChatML and XML tool-calling distillation sample generator sanity and strict eval disjointness" {
    const allocator = testing.allocator;

    const tok = model.Tokenizer{ .byte = .{} };
    const seq_len: usize = 1024;
    const num_windows: usize = 8;

    var set_a = try metal_distill.buildChatToolWindows(allocator, &tok, num_windows, seq_len, 20261210);
    defer set_a.deinit();
    var set_b = try metal_distill.buildChatToolWindows(allocator, &tok, num_windows, seq_len, 20261210);
    defer set_b.deinit();

    try testing.expectEqual(num_windows, set_a.windows.len);

    var saw_im_start = false;
    var saw_im_end = false;
    var saw_think = false;
    var saw_tools = false;
    var saw_tool_call = false;
    var saw_tool_resp = false;

    for (set_a.windows, set_b.windows) |wa, wb| {
        try testing.expectEqual(seq_len, wa.len);
        try testing.expectEqualSlices(u32, wa, wb); // deterministic reproducibility
        for (wa) |tid| {
            try testing.expect(tid < tok.vocabSize());
        }

        const decoded = try tok.decode(allocator, wa);
        defer allocator.free(decoded);

        if (std.mem.indexOf(u8, decoded, "<|im_start|>") != null) saw_im_start = true;
        if (std.mem.indexOf(u8, decoded, "<|im_end|>") != null) saw_im_end = true;
        if (std.mem.indexOf(u8, decoded, "<think>") != null and std.mem.indexOf(u8, decoded, "</think>") != null) saw_think = true;
        if (std.mem.indexOf(u8, decoded, "<tools>") != null and std.mem.indexOf(u8, decoded, "</tools>") != null) saw_tools = true;
        if (std.mem.indexOf(u8, decoded, "<tool_call>") != null and std.mem.indexOf(u8, decoded, "</tool_call>") != null) saw_tool_call = true;
        if (std.mem.indexOf(u8, decoded, "<tool_response>") != null and std.mem.indexOf(u8, decoded, "</tool_response>") != null) saw_tool_resp = true;

        // Strictly disjoint from held-out eval tool names and held-out needle eval tags.
        for (metal_distill.CHAT_EVAL_TOOLS) |eval_tool| {
            try testing.expect(std.mem.indexOf(u8, decoded, eval_tool) == null);
        }
        for (metal_distill.NEEDLE_EVAL_TAGS) |eval_tag| {
            try testing.expect(std.mem.indexOf(u8, decoded, eval_tag) == null);
        }
    }

    try testing.expect(saw_im_start);
    try testing.expect(saw_im_end);
    try testing.expect(saw_think);
    try testing.expect(saw_tools);
    try testing.expect(saw_tool_call);
    try testing.expect(saw_tool_resp);
}

test "SMOLLM3-6: MetalTeacherRunner forwardBatchLogits and chunked forwardBatchTopK parity with total_rows > 512" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var use_rope: [teacher.MAX_TEACHER_LAYERS]bool = @splat(true);
        use_rope[1] = false; // 1 RoPE + 1 NoPE layer

        const cfg = teacher.TeacherConfig{
            .vocab_size = 64,
            .d_model = 64,
            .d_ff = 128,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 16,
            .n_layers = 2,
            .rope_theta = 5_000_000.0,
            .norm_eps = 1e-6,
            .max_position_embeddings = 1024,
            .tie_word_embeddings = true,
            .no_rope_layer_interval = 2,
            .use_rope_layer = use_rope,
        };
        try cfg.validate();

        var tw = try teacher.TeacherWeights.allocZeroed(allocator, cfg);
        defer tw.deinit();

        var rng = reference.DeterministicRng.init(20261213);
        for (try tw.embed_tokens.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.05);
        for (try tw.final_norm.asSliceMut(f32)) |*v| v.* = 1.0 + rng.nextNormal(0.02);
        for (tw.layers) |*layer| {
            for (try layer.attn_norm.asSliceMut(f32)) |*v| v.* = 1.0 + rng.nextNormal(0.02);
            for (try layer.ffn_norm.asSliceMut(f32)) |*v| v.* = 1.0 + rng.nextNormal(0.02);
            for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
            for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
            for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
            for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
            for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
            for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
            for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.04);
        }

        // B=2, T=300 => total_rows = 600 > TEACHER_TOPK_CHUNK_ROWS (512).
        const seq_len: usize = 300;
        var seq0: [seq_len]u32 = undefined;
        var seq1: [seq_len]u32 = undefined;
        for (0..seq_len) |i| {
            seq0[i] = @intCast((i * 13 + 5) % cfg.vocab_size);
            seq1[i] = @intCast((i * 29 + 17) % cfg.vocab_size);
        }
        const batch = [_][]const u32{ &seq0, &seq1 };

        const cpu_logits = try allocator.alloc(f32, 2 * seq_len * cfg.vocab_size);
        defer allocator.free(cpu_logits);
        try teacher.forwardLogits(allocator, &tw, &seq0, cpu_logits[0 .. seq_len * cfg.vocab_size], 4);
        try teacher.forwardLogits(allocator, &tw, &seq1, cpu_logits[seq_len * cfg.vocab_size ..], 4);

        // 1. FP32 full logits + chunked top-K with total_rows = 600 > 512.
        var tr_f32 = try metal_distill.MetalTeacherRunner.initWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &tw,
            .f32,
        );
        defer tr_f32.deinit();

        const gpu_logits = try tr_f32.forwardBatchLogits(&batch);
        try testing.expectEqual(2 * seq_len * cfg.vocab_size, gpu_logits.data.len);
        for (gpu_logits.data) |v| try testing.expect(std.math.isFinite(v));
        try testing.expect(maxAbsDiff(cpu_logits, gpu_logits.data) <= 1e-4);

        const top_k: usize = 16;
        const temp: f32 = 2.0;
        const tk_f32 = try tr_f32.forwardBatchTopK(&batch, top_k, temp);
        try testing.expectEqual(top_k, tk_f32.top_k);
        try testing.expectEqual(2 * (seq_len - 1) * top_k, tk_f32.ids.data.len);
        try testing.expectEqual(2 * (seq_len - 1) * top_k, tk_f32.probs.data.len);

        // Spot-check packed Convention-P rows spanning both chunks (row 0, row 298, row 299, row 597).
        const check_rows = [_]usize{ 0, 298, 299, 2 * (seq_len - 1) - 1 };
        for (check_rows) |packed_r| {
            const b = packed_r / (seq_len - 1);
            const t = packed_r % (seq_len - 1);
            const cpu_row = cpu_logits[(b * seq_len + t) * cfg.vocab_size ..][0..cfg.vocab_size];

            var top_max: f32 = -std.math.inf(f32);
            var min_top_logit: f32 = std.math.inf(f32);
            for (0..top_k) |k| {
                const tid = tk_f32.ids.data[packed_r * top_k + k];
                try testing.expect(tid < cfg.vocab_size);
                const z = cpu_row[tid];
                top_max = @max(top_max, z / temp);
                min_top_logit = @min(min_top_logit, z);
            }
            // Verify no un-selected vocab entry exceeds the smallest selected top-K logit.
            var count_strictly_greater: usize = 0;
            for (cpu_row) |z| {
                if (z > min_top_logit + 2e-4) count_strictly_greater += 1;
            }
            try testing.expect(count_strictly_greater < top_k);

            var sum_topk_e: f64 = 0.0;
            for (0..top_k) |k| {
                const tid = tk_f32.ids.data[packed_r * top_k + k];
                sum_topk_e += @exp(@as(f64, (cpu_row[tid] / temp) - top_max));
            }

            var prob_sum: f64 = 0.0;
            var prev_p: f32 = std.math.inf(f32);
            for (0..top_k) |k| {
                const idx = packed_r * top_k + k;
                const tid = tk_f32.ids.data[idx];
                const p = tk_f32.probs.data[idx];
                try testing.expect(std.math.isFinite(p) and p >= 0.0 and p <= prev_p + 1e-5);
                prev_p = p;
                prob_sum += p;

                const expected_p: f32 = @floatCast(@exp(@as(f64, (cpu_row[tid] / temp) - top_max)) / sum_topk_e);
                try testing.expect(@abs(p - expected_p) <= 1e-4);
            }
            try testing.expect(@abs(prob_sum - 1.0) <= 1e-4);
        }

        // 2. BF16-NAX full logits + chunked top-K with total_rows = 600 > 512 (no arena overwrite / NaN).
        if (train_kernels.hasBf16Nax()) {
            var tr_bf16 = try metal_distill.MetalTeacherRunner.initWithPrecision(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                &tw,
                .bf16_nax,
            );
            defer tr_bf16.deinit();

            const bf16_logits = try tr_bf16.forwardBatchLogits(&batch);
            try testing.expectEqual(2 * seq_len * cfg.vocab_size, bf16_logits.data.len);
            for (bf16_logits.data) |v| try testing.expect(std.math.isFinite(v));

            const tk_bf16 = try tr_bf16.forwardBatchTopK(&batch, top_k, temp);
            try testing.expectEqual(2 * (seq_len - 1) * top_k, tk_bf16.probs.data.len);
            for (tk_bf16.probs.data) |p| try testing.expect(std.math.isFinite(p) and p >= 0.0 and p <= 1.0001);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
