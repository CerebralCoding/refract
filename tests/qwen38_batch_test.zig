const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const generation = refract.generation;
const qwen38 = refract.qwen38;
const dflash2 = qwen38.dflash2;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn argmaxF32(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn tinyBatchQwen38Config(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const layers = try allocator.alloc(qwen38.LayerType, 4);
    layers[0] = .linear_attention;
    layers[1] = .linear_attention;
    layers[2] = .linear_attention;
    layers[3] = .full_attention;
    return .{
        .allocator = allocator,
        .vocab_size = 96,
        .hidden_size = 64,
        .intermediate_size = 128,
        .num_hidden_layers = 4,
        .rms_norm_eps = 1e-6,
        .max_position_embeddings = 512,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 16,
        .linear_value_head_dim = 16,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 4,
        .mtp_num_hidden_layers = 0,
        .tie_word_embeddings = false,
        .layer_types = layers,
    };
}

test "Q38-BATCH-1: Packed multi-slot prefill matches independent single-slot prefills with 0 leaks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    {
        const cfg = try tinyBatchQwen38Config(allocator);
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xB47C_0001);
        defer host.deinit();
        var weights = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer weights.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .fine_kv_format = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, cfg.hidden_size, hcfg, 0xB47C_0002);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &weights,
            &coarse_metal,
            hcfg,
            128,
            16,
            64,
        );
        defer sess.deinit();

        const p0 = [_]u32{ 3, 17, 42 };
        const p1 = [_]u32{ 11, 22, 33, 44, 55, 66, 77 };
        const p2 = [_]u32{ 5, 9, 13, 21, 34, 55, 89, 2, 8, 19, 31, 47, 61 };
        const p3 = [_]u32{ 7, 14, 28, 56, 12, 24, 48, 91, 4, 16, 64, 32, 18, 36, 72, 15, 30, 60, 81 };
        const prompts = [4][]const u32{ &p0, &p1, &p2, &p3 };
        const vocab = cfg.vocab_size;

        // Ground truth: independent single-slot prefills on main session
        var ref_logits: [4][]f32 = undefined;
        for (0..4) |bi| ref_logits[bi] = try allocator.alloc(f32, vocab);
        defer for (0..4) |bi| allocator.free(ref_logits[bi]);

        for (0..4) |bi| {
            try sess.reset();
            const lg = try sess.prefill(prompts[bi]);
            @memcpy(ref_logits[bi], lg);
        }

        // Packed multi-slot prefill across slots 0..3 in two waves (splitting p3 across chunks)
        const slots = [_]usize{ 0, 1, 2, 3 };
        for (slots) |si| try sess.resetBatchSlot(si);

        const wave1_toks = [_][]const u32{ &p0, &p1, p2[0..6], p3[0..9] };
        const wave1_cl = [_]bool{ true, true, false, false };
        const w1_lg = try sess.prefillBatchSlots(&slots, &wave1_toks, &wave1_cl);
        try testing.expectEqual(2 * vocab, w1_lg.len);

        for (0..2) |bi| {
            const got = w1_lg[bi * vocab ..][0..vocab];
            try testing.expect(cosineSim(ref_logits[bi], got) >= 0.99999);
            try testing.expect(maxAbsDiff(ref_logits[bi], got) <= 2e-3);
            try testing.expectEqual(argmaxF32(ref_logits[bi]), argmaxF32(got));
        }

        const wave2_slots = [_]usize{ 2, 3 };
        const wave2_toks = [_][]const u32{ p2[6..], p3[9..] };
        const wave2_cl = [_]bool{ true, true };
        const w2_lg = try sess.prefillBatchSlots(&wave2_slots, &wave2_toks, &wave2_cl);
        try testing.expectEqual(2 * vocab, w2_lg.len);

        for (0..2) |wi| {
            const got = w2_lg[wi * vocab ..][0..vocab];
            const ref = ref_logits[wi + 2];
            try testing.expect(cosineSim(ref, got) >= 0.99999);
            try testing.expect(maxAbsDiff(ref, got) <= 2e-3);
            try testing.expectEqual(argmaxF32(ref), argmaxF32(got));
        }

        for (slots, 0..) |si, bi| {
            try testing.expectEqual(prompts[bi].len, sess.batchSlotPos(si));
            sess.releaseBatchSlot(si);
        }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "Q38-BATCH-2: Batched speculative verify, ping-pong swap, partial replay rollback, and handover parity with 0 leaks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    {
        const cfg = try tinyBatchQwen38Config(allocator);
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xB47C_0010);
        defer host.deinit();
        var weights = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer weights.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .fine_kv_format = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, cfg.hidden_size, hcfg, 0xB47C_0011);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &weights,
            &coarse_metal,
            hcfg,
            128,
            16,
            64,
        );
        defer sess.deinit();

        const p0 = [_]u32{ 1, 5, 9, 13 };
        const p1 = [_]u32{ 2, 6, 10, 14, 18, 22 };
        const p2 = [_]u32{ 3, 7, 11, 15, 19 };
        const p3 = [_]u32{ 4, 8, 12 };

        // Round 1 proposals (heterogeneous lengths: 5, 6, 4, 1)
        const v0 = [_]u32{ 20, 21, 22, 23, 24 }; // full accept = 5 (ping-pong swap!)
        const v1 = [_]u32{ 30, 31, 32, 33, 34, 35 }; // partial accept = 3/6 (deferred GDN replay!)
        const v2 = [_]u32{ 40, 41, 42, 43 }; // 1-token commit = 1/4 (anchor only, 0 drafts accepted!)
        const v3 = [_]u32{50}; // plain k=0 decode (in-place!)

        // Round 2 follow-up tokens to prove post-swap & post-rollback state is bit-accurate!
        const r2_0 = [_]u32{ 60, 61, 62 };
        const r2_1 = [_]u32{ 70, 71 };
        const r2_2 = [_]u32{ 80, 81, 82, 83 };
        const r2_3 = [_]u32{90};

        // Ground truth sequences for each slot after prefill + accepted round 1 + round 2:
        const gt0 = p0 ++ v0 ++ r2_0;
        const gt1 = p1 ++ v1[0..3].* ++ r2_1;
        const gt2 = p2 ++ v2[0..1].* ++ r2_2;
        const gt3 = p3 ++ v3 ++ r2_3;
        const gts = [4][]const u32{ &gt0, &gt1, &gt2, &gt3 };
        const vocab = cfg.vocab_size;

        var ref_final: [4][]f32 = undefined;
        for (0..4) |bi| ref_final[bi] = try allocator.alloc(f32, vocab);
        defer for (0..4) |bi| allocator.free(ref_final[bi]);

        for (0..4) |bi| {
            try sess.reset();
            const lg = try sess.prefill(gts[bi]);
            @memcpy(ref_final[bi], lg);
        }

        // Run batched lifecycle: prefill (slot 0 via handoverMainToBatchSlot, slots 1..3 via packed prefill)
        try sess.reset();
        _ = try sess.prefillNoLogits(&p0);
        try sess.handoverMainToBatchSlot(0);
        try testing.expectEqual(p0.len, sess.batchSlotPos(0));

        const s123 = [_]usize{ 1, 2, 3 };
        for (s123) |si| try sess.resetBatchSlot(si);
        const t123 = [_][]const u32{ &p1, &p2, &p3 };
        const cl123 = [_]bool{ false, false, false };
        _ = try sess.prefillBatchSlots(&s123, &t123, &cl123);

        // Round 1 batched speculative verify (greedy argmax path!)
        const all_slots = [_]usize{ 0, 1, 2, 3 };
        const r1_toks = [_][]const u32{ &v0, &v1, &v2, &v3 };
        const r1_am = try sess.verifyBatchSlotsGreedy(&all_slots, &r1_toks);
        try testing.expectEqual(v0.len + v1.len + v2.len + v3.len, r1_am.len);

        // Commit heterogeneous outcomes: full-accept (5/5), partial (3/6), 0-draft (1/4), plain (1/1)
        try sess.commitBatchSlotVerify(0, 5);
        try sess.commitBatchSlotVerify(1, 3);
        try sess.commitBatchSlotVerify(2, 1);
        try sess.commitBatchSlotVerify(3, 1);

        try testing.expectEqual(p0.len + 5, sess.batchSlotPos(0));
        try testing.expectEqual(p1.len + 3, sess.batchSlotPos(1));
        try testing.expectEqual(p2.len + 1, sess.batchSlotPos(2));
        try testing.expectEqual(p3.len + 1, sess.batchSlotPos(3));

        // Round 2 batched verify (full logits path — exercises deferred replay + swapped ping-pong pool!)
        const r2_toks = [_][]const u32{ &r2_0, &r2_1, &r2_2, &r2_3 };
        const r2_lg = try sess.verifyBatchSlots(&all_slots, &r2_toks);
        const r2_lens = [4]usize{ r2_0.len, r2_1.len, r2_2.len, r2_3.len };
        var row_off: usize = 0;
        for (0..4) |bi| {
            const last_row = row_off + r2_lens[bi] - 1;
            const got = r2_lg[last_row * vocab ..][0..vocab];
            try testing.expect(cosineSim(ref_final[bi], got) >= 0.99995);
            try testing.expect(maxAbsDiff(ref_final[bi], got) <= 5e-3);
            try testing.expectEqual(argmaxF32(ref_final[bi]), argmaxF32(got));
            row_off += r2_lens[bi];
        }

        for (all_slots) |si| sess.releaseBatchSlot(si);
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "Q38-BATCH-3: Batched DFlash-2 ingest and parallel draft match independent single-slot sessions with 0 leaks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    {
        const cfg = dflash2.DFlash2Config{
            .vocab_size = 64,
            .hidden_size = 32,
            .intermediate_size = 64,
            .num_hidden_layers = 5,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 16,
            .num_target_layers = 64,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 63,
            .selector_rank = 16,
            .selector_top_k = 16,
            .num_target_taps = 5,
            .target_layer_ids = .{ 5, 19, 33, 47, 61, 0, 0, 0 },
        };
        try cfg.validate();

        var host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, cfg, 0xDFBA_0001);
        defer host.deinit();
        var weights = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer weights.deinit();

        var rng = generation.SplitMix64.init(0xDFBA_0002);
        const target_embed = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_embed);
        const target_lm_head = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_lm_head);
        for (target_embed) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        for (target_lm_head) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.20);

        var target_embed_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, target_embed, .private);
        defer target_embed_gpu.deinit();
        var target_lm_head_gpu = try qwen38.gdn_metal.MetalLinearWeight.upload(
            allocator,
            &device,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            .f32,
            .private,
        );
        defer target_lm_head_gpu.deinit();
        const target_shared = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_head_gpu,
        };

        // Heterogeneous context lengths (including > sliding_window wraparound on slot 2!)
        const counts = [3]usize{ 5, 11, 20 };
        const row_offs = [3]usize{ 0, 5, 16 };
        const total_rows: usize = 36;
        const fc_in = cfg.fcInDim();
        const anchors = [3]u32{ 7, 19, 41 };

        const taps_host = try allocator.alloc(f32, total_rows * fc_in);
        defer allocator.free(taps_host);
        for (taps_host) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.3);
        var taps_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, taps_host, .private);
        defer taps_gpu.deinit();

        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &weights,
            .{ .kv_f16 = false, .max_ctx_chunk = 12 },
        );
        defer df_sess.deinit();

        // Ground truth: independent single-slot ingest + draft for each of the 3 contexts
        var ref_drafts: [3]dflash2.DFlash2DraftResult = undefined;
        const tap_row_bytes: u64 = @intCast(fc_in * @sizeOf(f32));
        for (0..3) |bi| {
            df_sess.reset();
            try df_sess.ingestTargetContextGpu(
                metal.BufferSlice.at(&taps_gpu, @as(u64, @intCast(row_offs[bi])) * tap_row_bytes),
                counts[bi],
                false,
            );
            ref_drafts[bi] = try df_sess.draftStepWithLimit(anchors[bi], target_shared, null, null, 7);
        }

        // Batched ingest + parallel draft across batch slots 0, 1, 2
        const slots = [_]usize{ 0, 1, 2 };
        for (slots) |si| try df_sess.resetBatchSlot(si);
        try df_sess.ingestBatchTargetContextGpu(&slots, &taps_gpu, &row_offs, &counts);
        for (slots, 0..) |si, bi| {
            try testing.expectEqual(counts[bi], df_sess.batchSlotCtxLen(si));
        }

        const samplings = [3]?generation.SamplingConfig{ null, null, null };
        const rngs = [3]?*generation.SplitMix64{ null, null, null };
        var batch_drafts: [3]dflash2.DFlash2DraftResult = undefined;
        try df_sess.draftBatchStep(&slots, &anchors, 7, target_shared, &samplings, &rngs, &batch_drafts);

        for (0..3) |bi| {
            try testing.expectEqual(ref_drafts[bi].len, batch_drafts[bi].len);
            try testing.expectEqualSlices(u32, ref_drafts[bi].slice(), batch_drafts[bi].slice());
        }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "Q38-BATCH-4: Production-shape i8 NAX (hd=256, d_k=128, DFlash-2 f16 KV hd=128) batched parity with 0 leaks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    {
        // Target: hd=256, d_k=d_v=128, d=256, i8 weights -> exercises encodeFullQPrep, encodeFullKvPrepI8,
        // dense_sdpa_prefill/decode_gqa6/gqa32, WY-64/ping-pong GDN, and i8 NAX GEMM!
        const layers = try allocator.alloc(qwen38.LayerType, 2);
        layers[0] = .linear_attention;
        layers[1] = .full_attention;
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 256,
            .num_hidden_layers = 2,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 512,
            .num_attention_heads = 6,
            .num_key_value_heads = 1,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 1,
            .linear_num_value_heads = 2,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .mtp_num_hidden_layers = 0,
            .tie_word_embeddings = false,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xB47C_0040);
        defer host.deinit();
        var weights = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer weights.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .fine_kv_format = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, cfg.hidden_size, hcfg, 0xB47C_0041);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &weights,
            &coarse_metal,
            hcfg,
            256,
            16,
            128,
        );
        defer sess.deinit();

        const p0 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        const p1 = [_]u32{ 11, 22, 33, 44, 55, 66 };
        const v0 = [_]u32{ 20, 21, 22, 23, 24, 25, 26, 27 }; // M=8
        const v1 = [_]u32{ 30, 31, 32, 33, 34, 35, 36, 37 }; // M=8 -> total_m = 16!

        const gt0 = p0 ++ v0[0..4].*;
        const gt1 = p1 ++ v1;
        const vocab = cfg.vocab_size;

        try sess.reset();
        const ref0_full = try allocator.dupe(f32, try sess.prefill(&gt0));
        defer allocator.free(ref0_full);
        try sess.reset();
        const ref1_full = try allocator.dupe(f32, try sess.prefill(&gt1));
        defer allocator.free(ref1_full);

        const slots = [_]usize{ 0, 1 };
        try sess.resetBatchSlot(0);
        try sess.resetBatchSlot(1);
        _ = try sess.prefillBatchSlots(&slots, &.{ &p0, &p1 }, &.{ false, false });
        _ = try sess.verifyBatchSlotsGreedy(&slots, &.{ &v0, &v1 });
        try sess.commitBatchSlotVerify(0, 4); // partial replay
        try sess.commitBatchSlotVerify(1, 8); // full ping-pong swap

        const follow = [_]u32{ 99, 100 };
        const lg = try sess.decodeBatchStep(&slots, &follow);
        // Check parity against single-slot follow-up!
        try sess.reset();
        _ = try sess.prefillNoLogits(&gt0);
        const ref0_next = try allocator.dupe(f32, try sess.decodeStep(follow[0]));
        defer allocator.free(ref0_next);
        try sess.reset();
        _ = try sess.prefillNoLogits(&gt1);
        const ref1_next = try allocator.dupe(f32, try sess.decodeStep(follow[1]));
        defer allocator.free(ref1_next);

        try testing.expect(cosineSim(ref0_next, lg[0..vocab]) >= 0.9999);
        try testing.expect(cosineSim(ref1_next, lg[vocab .. 2 * vocab]) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref0_next), argmaxF32(lg[0..vocab]));
        try testing.expectEqual(argmaxF32(ref1_next), argmaxF32(lg[vocab .. 2 * vocab]));

        // DFlash-2 i8 + f16 KV + hd=128 NAX SWA SDPA batched draft parity!
        const df_cfg = dflash2.DFlash2Config{
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 256,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 64,
            .num_target_layers = 2,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 127,
            .selector_rank = 32,
            .selector_top_k = 16,
            .num_target_taps = 2,
            .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
        };
        try df_cfg.validate();
        var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xDFBA_0040);
        defer df_host.deinit();
        var df_w = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .i8, .private);
        defer df_w.deinit();

        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &df_w,
            .{ .kv_f16 = true, .max_ctx_chunk = 32 },
        );
        defer df_sess.deinit();

        var rng = generation.SplitMix64.init(0xDFBA_0041);
        const fc_in = df_cfg.fcInDim();
        const taps_host = try allocator.alloc(f32, 24 * fc_in);
        defer allocator.free(taps_host);
        for (taps_host) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        var taps_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, taps_host, .private);
        defer taps_gpu.deinit();

        const target_shared = (qwen38.Qwen38TargetSession{ .hybrid = &sess }).sharedDFlash2Ref();
        const anchors = [2]u32{ 12, 45 };
        const df_counts = [2]usize{ 10, 14 };
        const df_offs = [2]usize{ 0, 10 };
        const row_b: u64 = @intCast(fc_in * @sizeOf(f32));

        var ref_d: [2]dflash2.DFlash2DraftResult = undefined;
        for (0..2) |bi| {
            df_sess.reset();
            try df_sess.ingestTargetContextGpu(metal.BufferSlice.at(&taps_gpu, @as(u64, @intCast(df_offs[bi])) * row_b), df_counts[bi], false);
            ref_d[bi] = try df_sess.draftStepWithLimit(anchors[bi], target_shared, null, null, 7);
        }

        try df_sess.resetBatchSlot(0);
        try df_sess.resetBatchSlot(1);
        try df_sess.ingestBatchTargetContextGpu(&slots, &taps_gpu, &df_offs, &df_counts);
        var got_d: [2]dflash2.DFlash2DraftResult = undefined;
        try df_sess.draftBatchStep(&slots, &anchors, 7, target_shared, &.{ null, null }, &.{ null, null }, &got_d);
        for (0..2) |bi| {
            try testing.expectEqual(ref_d[bi].len, got_d[bi].len);
            try testing.expectEqualSlices(u32, ref_d[bi].slice(), got_d[bi].slice());
        }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "Q38-BATCH-5: Self-contained Full-Attn KV prefix checkpoints restore into batch slots, save back from batch slots, and match solo parity with 0 leaks" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    {
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer qwen38_kernels.deinit();
        var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_kernels.deinit();
        var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
        defer dflash2_kernels.deinit();

        const layers = try allocator.alloc(qwen38.LayerType, 4);
        layers[0] = .linear_attention;
        layers[1] = .full_attention;
        layers[2] = .linear_attention;
        layers[3] = .full_attention;
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 256,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 256,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 2,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .mtp_num_hidden_layers = 0,
            .tie_word_embeddings = false,
            .layer_types = layers,
        };

        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xB47C_0050);
        defer host.deinit();
        var weights = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer weights.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .fine_kv_format = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, cfg.hidden_size, hcfg, 0xB47C_0051);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &weights,
            &coarse_metal,
            hcfg,
            256,
            16,
            128,
        );
        defer sess.deinit();

        const shared_prefix = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63 };
        const fork_suffix = [_]u32{ 70, 71, 72, 73, 74 };
        const turn2_ext = [_]u32{ 80, 81, 82, 83 };
        const follow_tok: u32 = 95;
        const vocab = cfg.vocab_size;

        // Reference 1: fresh solo prefill of `shared_prefix ++ fork_suffix`
        try sess.reset();
        const ref_fork = try allocator.dupe(f32, try sess.prefill(&(shared_prefix ++ fork_suffix)));
        defer allocator.free(ref_fork);

        // Reference 2: fresh solo prefill of `shared_prefix ++ fork_suffix ++ turn2_ext` + decode `follow_tok`
        try sess.reset();
        try sess.prefillNoLogits(&(shared_prefix ++ fork_suffix ++ turn2_ext));
        const ref_after_save = try allocator.dupe(f32, try sess.decodeStep(follow_tok));
        defer allocator.free(ref_after_save);

        // 1. Main session prefills `shared_prefix` and saves self-contained checkpoint slot 0
        try sess.reset();
        try sess.prefillNoLogits(&shared_prefix);
        try testing.expect(try sess.savePrefixCheckpointAt(0));
        try testing.expect(sess.prefixCheckpointHasFullKv(0));
        try testing.expectEqual(@as(?usize, shared_prefix.len), sess.prefixCheckpointPosAt(0));

        // 2. Restore checkpoint slot 0 directly into batch slot 1 (like concurrent `title-fork`!)
        try sess.restorePrefixCheckpointToBatchSlot(1, 0);
        try testing.expectEqual(shared_prefix.len, sess.batchSlotPos(1));
        const batch_fork_lg = (try sess.prefillSlotChunk(1, &fork_suffix, true)).?;
        try testing.expect(cosineSim(ref_fork, batch_fork_lg[0..vocab]) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref_fork), argmaxF32(batch_fork_lg[0..vocab]));

        // 3. Advance batch slot 1 with `turn2_ext` (partial verify commit!) and save batch slot 1 -> ckpt slot 2
        const v_batch = [_]u32{ 80, 81, 82, 83, 84, 85 };
        _ = try sess.verifyBatchSlotsGreedy(&.{1}, &.{&v_batch});
        try sess.commitBatchSlotVerify(1, turn2_ext.len);
        try testing.expect(try sess.savePrefixCheckpointFromBatchSlot(1, 2));
        try testing.expect(sess.prefixCheckpointHasFullKv(2));
        const expected_deep_pos = shared_prefix.len + fork_suffix.len + turn2_ext.len;
        try testing.expectEqual(@as(?usize, expected_deep_pos), sess.prefixCheckpointPosAt(2));

        // 4. Restore deeper batch-saved checkpoint slot 2 into BOTH main session (saved_pos > main.pos!) AND batch slot 0
        try testing.expect(sess.canRestorePrefixCheckpointAt(2));
        try sess.restorePrefixCheckpointAt(2);
        try testing.expectEqual(expected_deep_pos, sess.pos);
        const main_restored_lg = try allocator.dupe(f32, try sess.decodeStep(follow_tok));
        defer allocator.free(main_restored_lg);
        try testing.expect(cosineSim(ref_after_save, main_restored_lg) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref_after_save), argmaxF32(main_restored_lg));

        // Shallower checkpoint slot 0 must STILL remain valid and restorable after restoring slot 2!
        try testing.expect(sess.prefixCheckpointHasFullKv(0));
        try sess.restorePrefixCheckpointToBatchSlot(0, 2);
        const slot0_lg = try sess.decodeBatchStep(&.{0}, &.{follow_tok});
        try testing.expect(cosineSim(ref_after_save, slot0_lg[0..vocab]) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref_after_save), argmaxF32(slot0_lg[0..vocab]));

        // 5. DFlash-2 batch-slot prefix checkpoint save/restore round-trip parity!
        const df_cfg = dflash2.DFlash2Config{
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 256,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 64,
            .num_target_layers = 2,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 127,
            .selector_rank = 32,
            .selector_top_k = 16,
            .num_target_taps = 2,
            .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
        };
        try df_cfg.validate();
        var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xDFBA_0050);
        defer df_host.deinit();
        var df_w = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .i8, .private);
        defer df_w.deinit();
        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &df_w,
            .{ .kv_f16 = true, .max_ctx_chunk = 32 },
        );
        defer df_sess.deinit();

        var rng = generation.SplitMix64.init(0xDFBA_0051);
        const fc_in = df_cfg.fcInDim();
        const taps_host = try allocator.alloc(f32, 16 * fc_in);
        defer allocator.free(taps_host);
        for (taps_host) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        var taps_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, taps_host, .private);
        defer taps_gpu.deinit();

        const target_shared = (qwen38.Qwen38TargetSession{ .hybrid = &sess }).sharedDFlash2Ref();
        try df_sess.resetBatchSlot(1);
        try df_sess.ingestBatchTargetContextGpu(&.{1}, &taps_gpu, &.{0}, &.{12});
        var ref_draft: [1]dflash2.DFlash2DraftResult = undefined;
        try df_sess.draftBatchStep(&.{1}, &.{17}, 7, target_shared, &.{null}, &.{null}, &ref_draft);

        try testing.expect(try df_sess.savePrefixCheckpointFromBatchSlot(1, 2));
        try testing.expectEqual(@as(?usize, 12), df_sess.prefixCheckpointPosAt(2));
        try df_sess.restorePrefixCheckpointToBatchSlot(2, 0);
        var got_draft: [1]dflash2.DFlash2DraftResult = undefined;
        try df_sess.draftBatchStep(&.{0}, &.{17}, 7, target_shared, &.{null}, &.{null}, &got_draft);
        try testing.expectEqual(ref_draft[0].len, got_draft[0].len);
        try testing.expectEqualSlices(u32, ref_draft[0].slice(), got_draft[0].slice());
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "Q38 HINT8-PC non-NAX fallback shares each row scale across FWHT blocks" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var ph = try metal.PhotonKernelLib.init(&device);
    defer ph.deinit();
    var ik = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer ik.deinit();
    ik.device_supports_nax = false;

    const m = 9;
    const n = 8;
    const k = 512;
    const seed = 0xD0A1_F016;
    const b = metal.BufferSlice.whole;
    var x = try device.allocShared(m * k * @sizeOf(f32));
    defer x.deinit();
    const xv = try x.asSliceMut(f32);
    @memset(xv, 0);
    for (0..m) |i| {
        xv[i * k] = 16 * metal.int8_kernels.hadamardSignF32(0, seed);
        xv[i * k + 256] = 32 * metal.int8_kernels.hadamardSignF32(256, seed);
    }

    // Pad the scales so an incorrect blockwise lookup yields a sentinel, never an out-of-bounds read.
    const q: [n * k]i8 = @splat(1);
    var scales: [n * 2]f32 = @splat(12345);
    for (0..n) |r| scales[r] = @as(f32, @floatFromInt(r + 1)) / 256;
    var weight = try qwen38.gdn_metal.MetalLinearWeight.uploadRawI8(&device, &q, &scales, n, k, .shared);
    defer weight.deinit();
    weight.i8.is_hint8 = true;
    weight.i8.hint8_seed = seed;
    var out = try device.allocShared(m * n * @sizeOf(f32));
    defer out.deinit();
    var residual = try device.allocShared(n * @sizeOf(f32));
    defer residual.deinit();
    @memset(try residual.asSliceMut(f32), 0.25);
    var tmp = try device.allocShared(n * @sizeOf(f32));
    defer tmp.deinit();
    var resout = try device.allocShared(n * @sizeOf(f32));
    defer resout.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    var enc = try cmd.beginComputeEncoder();
    try qwen38.gdn_metal.encodeLinearDispatch(&ph, null, &ik, &enc, b(&x), null, &weight, b(&out), m, n, k);
    try qwen38.gdn_metal.encodeLinearAddResidualDispatch(&ph, null, &ik, &enc, b(&x), null, &weight, b(&residual), b(&tmp), b(&resout), 1, n, k);
    enc.end();
    _ = try cmd.commitAndWait(null, "q38_hint8_pc_fallback");
    const got = try out.asSliceConst(f32);
    const got_res = try resout.asSliceConst(f32);
    for (0..n) |r| {
        const expected = @as(f32, @floatFromInt(3 * (r + 1)));
        for (0..m) |i| try testing.expectEqual(expected, got[i * n + r]);
        try testing.expectEqual(expected + 0.25, got_res[r]);
    }
}

test "Q38-BATCH-DUAL-FP16: HINT8-PC Dual-FP16 M=3,5,8 verify & batch-slot parity vs M=1 (zero leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const Io = std.Io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    if (!int8_kernels.hasDualFp16Nax()) return;

    const rfrt_path = ".zig-cache/tmp_q38_dual_fp16_verify.rfrt";
    defer Io.Dir.cwd().deleteFile(io, rfrt_path) catch {};

    {
        const layers = try allocator.alloc(qwen38.LayerType, 4);
        layers[0] = .linear_attention;
        layers[1] = .linear_attention;
        layers[2] = .linear_attention;
        layers[3] = .full_attention;
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 512,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 512,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 128,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 2,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .mtp_num_hidden_layers = 0,
            .tie_word_embeddings = false,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xD0A1_F016);
        defer host.deinit();
        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .exact,
            .fine_kv_format = .f32,
            .swa_window = 32,
            .coarse_chunk_size = 8,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 16,
            .indexer_heads = 2,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, cfg.hidden_size, hcfg, 0xD0A1_C0A5);
        defer coarse_host.deinit();

        _ = try qwen38.saveHostToQ38p(allocator, io, rfrt_path, &host, &coarse_host, null, hcfg, .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
            .selected_coarse_layers = &.{3},
        });
    }

    {
        var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, rfrt_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = true,
            .load_mtp = false,
        });
        defer loaded.deinit();

        try testing.expect(loaded.weights.w8a8_prefill != null);
        try testing.expect(switch (loaded.weights.w8a8_prefill.?.banks[0]) {
            .linear_attention => |*b| b.in_proj_bank.is_per_channel,
            .full_attention => |*b| b.qkv_bank.is_per_channel,
        });

        const vocab = loaded.weights.config.vocab_size;
        const prompt = [_]u32{ 5, 19, 43, 87, 131, 211, 307, 401, 17, 61, 109, 251 };
        const verify_toks = [_]u32{ 11, 29, 71, 149, 223, 331, 419, 487 };

        // 1. Hybrid PHOTON: sequential M=1 reference vs Dual-FP16 M=3, 5, 8 (verifyDraftTokens + Greedy + BatchSlots)
        {
            var hyb = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &loaded.weights,
                &loaded.coarse_weights.?,
                loaded.hcfg,
                128,
                8,
                32,
            );
            defer hyb.deinit();

            const ref_logits = try allocator.alloc(f32, verify_toks.len * vocab);
            defer allocator.free(ref_logits);
            var ref_toks: [verify_toks.len]u32 = undefined;

            _ = try hyb.prefill(&prompt);
            for (verify_toks, 0..) |tok, i| {
                const lg = try hyb.decodeStep(tok);
                @memcpy(ref_logits[i * vocab ..][0..vocab], lg);
                ref_toks[i] = argmaxF32(lg);
            }

            for ([_]usize{ 3, 5, 8 }) |m| {
                try hyb.reset();
                _ = try hyb.prefill(&prompt);
                const got_lg = try hyb.verifyDraftTokens(verify_toks[0..m]);
                const diff = maxAbsDiff(ref_logits[0 .. m * vocab], got_lg);
                try testing.expect(diff < 5e-4);
                for (0..m) |r| {
                    try testing.expectEqual(ref_toks[r], argmaxF32(got_lg[r * vocab ..][0..vocab]));
                }

                try hyb.reset();
                _ = try hyb.prefill(&prompt);
                const got_greedy = try hyb.verifyDraftTokensGreedy(verify_toks[0..m]);
                try testing.expectEqualSlices(u32, ref_toks[0..m], got_greedy);
            }

            // Continuous batching with 2 slots (3 + 5 = 8 tokens -> Dual-FP16 NAX + Dual-FP16 lm_head)
            try hyb.resetBatchSlot(0);
            try hyb.resetBatchSlot(1);
            const slots = [_]usize{ 0, 1 };
            const p_slices = [_][]const u32{ &prompt, &prompt };
            const p_cl = [_]bool{ false, false };
            _ = try hyb.prefillBatchSlots(&slots, &p_slices, &p_cl);

            const v_slices = [_][]const u32{ verify_toks[0..3], verify_toks[0..5] };
            const batch_lg = try hyb.verifyBatchSlots(&slots, &v_slices);
            try testing.expectEqual(8 * vocab, batch_lg.len);
            try testing.expect(maxAbsDiff(ref_logits[0 .. 3 * vocab], batch_lg[0 .. 3 * vocab]) < 5e-4);
            try testing.expect(maxAbsDiff(ref_logits[0 .. 5 * vocab], batch_lg[3 * vocab .. 8 * vocab]) < 5e-4);
            for (0..3) |r| try testing.expectEqual(ref_toks[r], argmaxF32(batch_lg[r * vocab ..][0..vocab]));
            for (0..5) |r| try testing.expectEqual(ref_toks[r], argmaxF32(batch_lg[(3 + r) * vocab ..][0..vocab]));

            if (hyb.fast_kernels.hasGemvHint8PcF16InNax()) {
                for ([_]usize{ 1, 8 }) |other| {
                    try hyb.resetBatchSlot(0);
                    try hyb.resetBatchSlot(1);
                    _ = try hyb.prefillBatchSlots(&slots, &p_slices, &p_cl);
                    const mixed = [_][]const u32{ &verify_toks, verify_toks[0..other] };
                    const got = try hyb.verifyBatchSlots(&slots, &mixed);
                    try testing.expectEqual((8 + other) * vocab, got.len);
                    try testing.expect(cosineSim(ref_logits, got[0 .. 8 * vocab]) > 0.99999);
                    try testing.expect(cosineSim(ref_logits[0 .. other * vocab], got[8 * vocab ..]) > 0.99999);
                }
            }
        }

        // 2. Vanilla Qwen38MetalSession: sequential M=1 reference vs Dual-FP16 M=3, 5, 8
        {
            var van = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
                .max_seq = 128,
                .max_prefill_chunk = 32,
                .kv_precision = .f32,
                .use_wy_prefill = false,
                .max_verify_tokens = 8,
            });
            defer van.deinit();

            const ref_logits = try allocator.alloc(f32, verify_toks.len * vocab);
            defer allocator.free(ref_logits);
            var ref_toks: [verify_toks.len]u32 = undefined;

            _ = try van.prefill(&prompt);
            for (verify_toks, 0..) |tok, i| {
                const lg = try van.decodeStep(tok);
                @memcpy(ref_logits[i * vocab ..][0..vocab], lg);
                ref_toks[i] = argmaxF32(lg);
            }

            for ([_]usize{ 3, 5, 8 }) |m| {
                van.reset();
                _ = try van.prefill(&prompt);
                const got_lg = try van.verifyDraftTokens(verify_toks[0..m]);
                const diff = maxAbsDiff(ref_logits[0 .. m * vocab], got_lg);
                try testing.expect(diff < 5e-4);
                for (0..m) |r| {
                    try testing.expectEqual(ref_toks[r], argmaxF32(got_lg[r * vocab ..][0..vocab]));
                }

                van.reset();
                _ = try van.prefill(&prompt);
                const got_greedy = try van.verifyDraftTokensGreedy(verify_toks[0..m]);
                try testing.expectEqualSlices(u32, ref_toks[0..m], got_greedy);
            }
        }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}
