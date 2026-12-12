const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const qwen38 = refract.qwen38;
const qwen4 = refract.qwen4;

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const dx: f64 = x;
        const dy: f64 = y;
        dot += dx * dy;
        na += dx * dx;
        nb += dy * dy;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn argmaxF32(xs: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = xs[0];
    for (xs[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn expectArgmaxOrCloseMargin(cpu_logits: []const f32, gpu_logits: []const f32, max_margin: f32) !void {
    const ca = argmaxF32(cpu_logits);
    const ga = argmaxF32(gpu_logits);
    if (ca == ga) return;
    // With W8A8 activation quantization vs f64 CPU oracle on synthetic Gaussian weights,
    // two competing random tokens can sit within ~0.05 logit margin while cos > 0.999.
    try testing.expect((cpu_logits[ca] - cpu_logits[ga]) <= max_margin);
    try testing.expect((gpu_logits[ga] - gpu_logits[ca]) <= max_margin);
}

fn makeTinyQwen4Config(allocator: std.mem.Allocator) !qwen4.Qwen4Config {
    // 4 layers: [GDN, GDN (with PLE!), GDN, Full-Attn QSA]
    // All linear/MoE/HC/PLE input dimensions are multiples of 256 (HINT8-B256).
    // Tiny indexer_budget=16 (4 blocks of 4) so even a 24-token prompt exercises BOTH exact dense AND QSA sparse!
    const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
    return .{
        .allocator = allocator,
        .vocab_size = 128,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 512,
        .bos_token_id = 126,
        .eos_token_id = 126,
        .stop_token_ids = .{ 127, 126, 0, 0 },
        .stop_token_count = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .mrope_interleaved = true,
        .mrope_section = .{ 4, 2, 2 },
        .indexer_n_heads = 2,
        .indexer_kv_heads = 1,
        .indexer_head_dim = 64,
        .indexer_compress_ratio = 4,
        .indexer_budget = 16,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .linear_conv_kernel_dim = 4,
        .output_gate_type = .sigmoid,
        .full_attention_interval = 4,
        .layer_types = lts,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .shared_expert_intermediate_size = 256,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_embed_dim = 256,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .heads_per_ngram = 2,
        .ngram_vocab_size_base = 64,
        .ple_seed = 1234,
        .has_mtp = true,
        .mtp_num_hidden_layers = 1,
        .has_vision = true,
        .vision_config = .{
            .depth = 2,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_heads = 4,
            .in_channels = 3,
            .patch_size = 8,
            .spatial_merge_size = 2,
            .temporal_patch_size = 2,
            .out_hidden_size = 256,
            .num_position_embeddings = 16,
        },
        .image_token_id = 120,
        .video_token_id = 123,
        .vision_start_token_id = 121,
        .vision_end_token_id = 122,
    };
}

test "QWEN4-1: Engram prime table sizes & RFRT arch_tag match Qwen4-35B-A3B spec" {
    const allocator = testing.allocator;

    const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 40, 4);
    var real_cfg = qwen4.Qwen4Config{
        .allocator = allocator,
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .layer_types = lts,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_embed_dim = 2048,
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .ngram_vocab_size_base = 10_000_000,
        .ple_seed = 1234,
    };
    defer real_cfg.deinit();
    try real_cfg.validate();

    const spec = qwen4.EngramHashSpec.init(&real_cfg, 0);
    try testing.expectEqual(@as(usize, 16), spec.ngram_heads);
    try testing.expectEqual(@as(u64, 10_000_019), spec.head_vocab_sizes[0]);
    try testing.expectEqual(@as(u64, 10_000_261), spec.head_vocab_sizes[12]);
    try testing.expectEqual(@as(u64, 10_000_271), spec.head_vocab_sizes[13]);
    try testing.expectEqual(@as(u64, 10_000_303), spec.head_vocab_sizes[14]);
    try testing.expectEqual(@as(u64, 10_000_339), spec.head_vocab_sizes[15]);
    for (0..3) |i| {
        try testing.expect((spec.multipliers[i] & 1) == 1);
    }

    // Verify RFRT v1 arch_tag detection for `qwen4-moe`
    var hdr: [128]u8 = @splat(0);
    @memcpy(hdr[0..4], &model.MAGIC);
    std.mem.writeInt(u32, hdr[4..8], model.FORMAT_VERSION, .little);
    @memcpy(hdr[16 .. 16 + model.ARCH_TAG_QWEN4_MOE.len], model.ARCH_TAG_QWEN4_MOE);
    try testing.expectEqual(model.RfrtArchKind.qwen4_moe, try model.peekRfrtArchKind(&hdr));
}

test "QWEN4-2: Full HINT8-B256 CPU-vs-Metal parity (GDN + QSA dense/sparse + 4-stream HC + MoE + PLE + MTP + Verify/Rollback + RFRT mmap, 0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer q4_kernels.deinit();
    var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer q38_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x4004_2026);
        defer host.deinit();

        // Round-trip through `.rfrt` v1 (Zone 0 GPU HINT8 + Vision + Zone 1 CPU-mmap Engram!)
        const tmp_path = "zig-out/test_qwen4_roundtrip.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, cwd, io, tmp_path, &host);
        defer cwd.deleteFile(io, tmp_path) catch {};

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, cwd, io, tmp_path);
        defer mw.deinit();

        try testing.expect(mw.engram_mmap != null);
        try testing.expect(mw.mtp != null);
        try testing.expect(mw.vision != null);

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 128);
        defer cpu.deinit();

        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_kernels, &q38_kernels, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 16,
            .max_verify_tokens = 4,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        // 0. Pure FP32-activation HINT8 M=1 decode (4 steps) + M=4 verify sanity check: MUST be >= 0.9999 exact!
        {
            var t0: u32 = 5;
            for (0..4) |_| {
                const cl0 = try cpu.decodeStep(t0);
                const gl0 = try gpu.decodeStep(t0);
                const cos0 = cosineSimilarity(cl0, gl0);
                if (cos0 < 0.9999) {
                    std.debug.print("\n[QWEN4-2 DEBUG] pure-m1 cos={d:.6} diff={d:.6}\n", .{ cos0, maxAbsDiff(cl0, gl0) });
                }
                try testing.expect(cos0 >= 0.9999);
                try testing.expectEqual(argmaxF32(cl0), argmaxF32(gl0));
                t0 = argmaxF32(cl0);
            }
            const d4 = [_]u32{ t0, 11, 22, 33 };
            try gpu.snapshotState();
            const vl4 = try gpu.verifyDraftTokens(&d4);
            for (d4, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl4[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                const cosr = cosineSimilarity(cr, gr);
                if (cosr < 0.9999) {
                    std.debug.print("\n[QWEN4-2 DEBUG] pure-m4[{d}] cos={d:.6} diff={d:.6}\n", .{ ri, cosr, maxAbsDiff(cr, gr) });
                }
                try testing.expect(cosr >= 0.9999);
                try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
            }
            cpu.reset();
            try gpu.reset();
        }

        // 1. Prompt length = 24 tokens (> indexer_budget=16!), split across 2 prefill chunks (16 + 8):
        //    Chunk 0 (M=16): exercises W8A8 NAX GEMM + W8A8 NAX grouped MoE + exact dense SDPA!
        //    Chunk 1 (M=8):  exercises W8A8 NAX Narrow + W8A8 NAX grouped MoE + QSA SPARSE SDPA beyond budget=16!
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 13 + 5) % 115);

        const cpu_p = try cpu.prefill(&prompt);
        const gpu_p = try gpu.prefill(&prompt);
        const cos_p = cosineSimilarity(cpu_p, gpu_p);
        if (cos_p < 0.995) {
            std.debug.print("\n[QWEN4-2 DEBUG] prefill24 cos={d:.6} diff={d:.6} cpu[0..4]={any} gpu[0..4]={any}\n", .{ cos_p, maxAbsDiff(cpu_p, gpu_p), cpu_p[0..4], gpu_p[0..4] });
        }
        try testing.expect(cos_p >= 0.995);
        try testing.expectEqual(argmaxF32(cpu_p), argmaxF32(gpu_p));

        // 2. Save prefix checkpoint at pos=24 before decoding
        try gpu.savePrefixCheckpoint(0);

        // 3. 4 decode steps (pre-rotated HINT8 + QSA sparse Split-K + PLE dilated conv + GDN sigmoid + MoE decode)
        var tok = argmaxF32(cpu_p);
        for (0..4) |_| {
            const cl = try cpu.decodeStep(tok);
            const gl = try gpu.decodeStep(tok);
            try testing.expect(cosineSimilarity(cl, gl) >= 0.99);
            try expectArgmaxOrCloseMargin(cl, gl, 0.15);
            tok = argmaxF32(cl);
        }

        // 4. 1-layer MTP head parity (`mtpStepFromLastHidden` vs CPU `mtpStep`)
        const cpu_mtp = try cpu.mtpStep(cpu.last_pre_mixer_hyper, tok);
        const gpu_mtp = try gpu.mtpStepFromLastHidden(tok);
        try testing.expect(cosineSimilarity(cpu_mtp, gpu_mtp) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_mtp, gpu_mtp, 0.15);

        // 5. Speculative `snapshotState` + `verifyDraftTokens(M=4)` + `restoreStateTo(2)` + decode parity!
        const draft = [_]u32{ tok, 7, 19, 31 };
        try gpu.snapshotState();
        const ver_logits = try gpu.verifyDraftTokens(&draft);
        try testing.expectEqual(draft.len * cfg.vocab_size, ver_logits.len);

        const cpu_row0 = try cpu.decodeStep(draft[0]);
        try testing.expect(cosineSimilarity(cpu_row0, ver_logits[0..cfg.vocab_size]) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_row0, ver_logits[0..cfg.vocab_size], 0.15);

        const cpu_row1 = try cpu.decodeStep(draft[1]);
        try testing.expect(cosineSimilarity(cpu_row1, ver_logits[cfg.vocab_size .. 2 * cfg.vocab_size]) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_row1, ver_logits[cfg.vocab_size .. 2 * cfg.vocab_size], 0.15);

        // Rollback GPU to accepted=2 (matching CPU's exact state after draft[0], draft[1]!) and verify next step!
        try gpu.restoreStateTo(2);
        try testing.expectEqual(@as(usize, 30), gpu.pos);
        const next_tok: u32 = 42;
        const cpu_post = try cpu.decodeStep(next_tok);
        const gpu_post = try gpu.decodeStep(next_tok);
        try testing.expect(cosineSimilarity(cpu_post, gpu_post) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_post, gpu_post, 0.15);

        // 6. Prefix checkpoint restore at pos=24 matches fresh decode from pos=24!
        try gpu.restorePrefixCheckpoint(0);
        try testing.expectEqual(@as(usize, 24), gpu.pos);
        cpu.reset();
        _ = try cpu.prefill(&prompt);
        const cpu_branch = try cpu.decodeStep(99);
        const gpu_branch = try gpu.decodeStep(99);
        try testing.expect(cosineSimilarity(cpu_branch, gpu_branch) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_branch, gpu_branch, 0.15);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-3: W8A8 NAX Layout-S (M=128) + i8 KV + WY-64 GDN (dk=dv=128) + prefillWithMtp parity vs CPU oracle" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 512,
            .bos_token_id = 126,
            .eos_token_id = 126,
            .stop_token_ids = .{ 127, 126, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 4, 2, 2 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 1,
            .linear_num_value_heads = 2,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .moe_intermediate_size = 256,
            .shared_expert_intermediate_size = 256,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 256,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 1234,
            .has_mtp = true,
            .mtp_num_hidden_layers = 1,
        };
        defer cfg.deinit();

        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2026_1211);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-wy64-i8.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host_w, 256);
        defer cpu.deinit();

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var metal_w = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer metal_w.deinit();

        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &metal_w, .{
            .max_seq = 256,
            .max_prefill_chunk = 128,
            .max_verify_tokens = 4,
            .kv_precision = .i8,
            .use_wy64_prefill = true,
        });
        defer gpu.deinit();

        // 128 tokens exercises W8A8 Layout-S NAX, grouped W8A8 NAX MoE,
        // parallel Engram gather (>=64), WY-64 GDN prefill, i8 QSA sparse, AND batched MTP sync!
        var prompt: [128]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % 115);

        const cpu_pre = try cpu.prefill(&prompt);
        const gpu_pre = try gpu.prefillWithMtp(&prompt);
        const cos_pre = cosineSimilarity(cpu_pre, gpu_pre);
        try testing.expect(cos_pre >= 0.998);
        try expectArgmaxOrCloseMargin(cpu_pre, gpu_pre, 0.10);
        try testing.expectEqual(@as(usize, 127), gpu.mtp_pos);

        var tok = argmaxF32(cpu_pre);
        for (0..4) |_| {
            const cl = try cpu.decodeStep(tok);
            const gl = try gpu.decodeStep(tok);
            try testing.expect(cosineSimilarity(cl, gl) >= 0.98);
            tok = argmaxF32(cl);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-4: Vision ViT + 3D Interleaved M-RoPE multimodal CPU-vs-Metal parity (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x5151_2026);
        defer host.deinit();

        const tmp_path = "zig-out/test-qwen4-vision.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var vis_k = try qwen38.Qwen38VisionKernelLib.init(&device);
        defer vis_k.deinit();

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();
        try testing.expect(mw.vision != null);

        // Synthesize a 32x32 RGBA gradient image (patch_size=8, merge=2 -> 4x4 patches -> 2x2 = 4 visual tokens!)
        const w: usize = 32;
        const h: usize = 32;
        const rgba = try allocator.alloc(u8, w * h * 4);
        defer allocator.free(rgba);
        for (0..h) |y| {
            for (0..w) |x| {
                const idx = (y * w + x) * 4;
                rgba[idx + 0] = @intCast((x * 8) & 0xFF);
                rgba[idx + 1] = @intCast((y * 8) & 0xFF);
                rgba[idx + 2] = @intCast(((x + y) * 4) & 0xFF);
                rgba[idx + 3] = 255;
            }
        }
        const img_view = refract.vision.RgbaImageView{ .rgba_pixels = rgba, .width = @intCast(w), .height = @intCast(h) };
        var pre = try qwen38.vision.preprocessImageForQwen38(allocator, img_view, cfg.vision_config, .{
            .min_pixels = 16 * 16,
            .max_pixels = 32 * 32,
        });
        defer pre.deinit();
        try testing.expectEqual(@as(usize, 4), pre.num_tokens);

        // Encode patches on Metal ViT tower
        var enc = try qwen38.vision.encodePatchesMetal(allocator, &device, &photon_k, &vis_k, &mw.vision.?, &pre);
        defer enc.deinit();
        try testing.expectEqual(@as(usize, 4), enc.num_tokens);
        try testing.expectEqual(@as(usize, 4 * cfg.hidden_size), enc.embeddings.len);

        const img_spans = [_]qwen38.gdn_cpu.MultimodalImageSpan{.{
            .embeddings = enc.embeddings,
            .grid_t = enc.grid_t,
            .grid_h_merged = enc.grid_h_merged,
            .grid_w_merged = enc.grid_w_merged,
        }};

        // Prompt with <|vision_start|> <|image_pad|> <|vision_end|> surrounded by text
        const mm_prompt = [_]u32{ 5, 11, cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id, 17, 23, 29 };

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 128);
        defer cpu.deinit();

        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 8, // Split across 2 chunks (8 + 3) to test chunked multimodal M-RoPE + MTP sync!
            .max_verify_tokens = 4,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        const cpu_mm = try cpu.prefillMultimodal(&mm_prompt, &img_spans);
        const gpu_mm = try gpu.prefillMultimodal(&mm_prompt, &img_spans, true);
        const cos_mm = cosineSimilarity(cpu_mm, gpu_mm);
        if (cos_mm < 0.995) {
            std.debug.print("\n[QWEN4-4 DEBUG] multimodal prefill cos={d:.6} diff={d:.6}\n", .{ cos_mm, maxAbsDiff(cpu_mm, gpu_mm) });
        }
        try testing.expect(cos_mm >= 0.995);
        try testing.expectEqual(argmaxF32(cpu_mm), argmaxF32(gpu_mm));
        try testing.expectEqual(cpu.mrope_pos_offset, gpu.mrope_pos_offset);
        try testing.expect(gpu.mrope_pos_offset != 0);
        try testing.expectEqual(@as(usize, 10), gpu.mtp_pos);

        // Subsequent text decode steps MUST apply the exact `mrope_pos_offset` delta!
        var tok = argmaxF32(cpu_mm);
        for (0..3) |_| {
            const cl = try cpu.decodeStep(tok);
            const gl = try gpu.decodeStep(tok);
            try testing.expect(cosineSimilarity(cl, gl) >= 0.999);
            try expectArgmaxOrCloseMargin(cl, gl, 0.10);
            tok = argmaxF32(cl);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-5: Qwen4ServeEngine multi-turn prefix cache reuse, MTP cascade, & multimodal vision E2E" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xCAFE_4444);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-serve.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 128,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 1,
        });
        defer engine.destroy();
        try testing.expect(engine.hasVision());
        try testing.expectEqualStrings("hint8-b256", engine.quantName());

        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        // Turn 1: fresh prefill + MTP cascade decode
        var sink1 = Sink{ .alloc = allocator };
        defer sink1.toks.deinit(allocator);
        const prompt1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const out1 = try engine.runRequest(.{
            .prompt = &prompt1,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink1), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 0), out1.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 6), out1.tokens_emitted);
        try testing.expectEqual(@as(usize, 6), sink1.toks.items.len);

        // Turn 2: extends Turn 1 prompt + generated tokens -> MUST hit prefix cache!
        var prompt2: std.ArrayList(u32) = .empty;
        defer prompt2.deinit(allocator);
        try prompt2.appendSlice(allocator, &prompt1);
        try prompt2.appendSlice(allocator, sink1.toks.items);
        try prompt2.appendSlice(allocator, &.{ 20, 21, 22 });

        var sink2 = Sink{ .alloc = allocator };
        defer sink2.toks.deinit(allocator);
        const out2 = try engine.runRequest(.{
            .prompt = prompt2.items,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink2), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expect(out2.cached_prompt_tokens >= prompt1.len);
        try testing.expectEqual(@as(usize, 4), out2.tokens_emitted);

        // Turn 3: Multimodal request with preprocessed image -> ViT + 3D M-RoPE + MTP cascade!
        const w: usize = 32;
        const h: usize = 32;
        const rgba = try allocator.alloc(u8, w * h * 4);
        defer allocator.free(rgba);
        @memset(rgba, 128);
        var pre = try qwen38.vision.preprocessImageForQwen38(
            allocator,
            .{ .rgba_pixels = rgba, .width = @intCast(w), .height = @intCast(h) },
            engine.visionConfig().?,
            engine.smartResizeOptions(),
        );
        defer pre.deinit();

        var sink3 = Sink{ .alloc = allocator };
        defer sink3.toks.deinit(allocator);
        const mm_prompt = [_]u32{ 5, cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id, 17, 23 };
        const pre_arr = [_]qwen38.PreprocessedImage{pre};
        const out3 = try engine.runRequest(.{
            .prompt = &mm_prompt,
            .preprocessed_images = &pre_arr,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink3), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 0), out3.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 4), out3.tokens_emitted);

        const st = engine.statsSnapshot();
        try testing.expect(st.prefix_reuse_hits >= 1);
        try testing.expect(st.total_spec_proposed > 0);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-6: 1M context & 128K output limits + dynamic QSA KV/indexer growth preserves state & checkpoints (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    try testing.expectEqual(@as(usize, 1_048_576), refract.serve.q4_backend.MAX_QWEN4_CONTEXT);
    try testing.expectEqual(@as(usize, 131_072), refract.serve.server.MAX_ALLOWED_MAX_TOKENS);

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x1048_5760);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-grow-kv.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();

        // Session A starts tiny (`initial_kv_cap = 32`) and grows 32 -> 64 -> 128 dynamically.
        var grow_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .initial_kv_cap = 32,
            .max_prefill_chunk = 16,
            .max_verify_tokens = 4,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer grow_sess.deinit();
        try testing.expectEqual(@as(usize, 32), grow_sess.kv_cap);

        // Session B preallocates full `128` as exact GPU reference.
        var ref_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .initial_kv_cap = 128,
            .max_prefill_chunk = 16,
            .max_verify_tokens = 4,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer ref_sess.deinit();

        var p0: [24]u32 = undefined;
        for (&p0, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 115);

        const g0 = try grow_sess.prefillWithMtp(&p0);
        const r0 = try ref_sess.prefillWithMtp(&p0);
        try testing.expect(cosineSimilarity(g0, r0) >= 0.999999);
        try testing.expectEqual(@as(usize, 32), grow_sess.kv_cap);

        // Save prefix checkpoint BEFORE growth
        try grow_sess.savePrefixCheckpoint(0);
        try ref_sess.savePrefixCheckpoint(0);

        // Decode 12 tokens: crosses 32 -> grows to 64 mid-decode!
        var tok = argmaxF32(r0);
        for (0..12) |_| {
            const gl = try grow_sess.decodeStep(tok);
            const rl = try ref_sess.decodeStep(tok);
            try testing.expect(cosineSimilarity(gl, rl) >= 0.999999);
            try testing.expectEqual(argmaxF32(rl), argmaxF32(gl));
            tok = argmaxF32(rl);
        }
        try testing.expectEqual(@as(usize, 64), grow_sess.kv_cap);

        // Prefill 40 more tokens (`pos = 36 -> 76`): crosses 64 -> grows to 128!
        var p1: [40]u32 = undefined;
        for (&p1, 0..) |*t, i| t.* = @intCast((i * 11 + 19) % 115);
        const g1 = try grow_sess.prefillWithMtp(&p1);
        const r1 = try ref_sess.prefillWithMtp(&p1);
        try testing.expect(cosineSimilarity(g1, r1) >= 0.999999);
        try testing.expectEqual(argmaxF32(r1), argmaxF32(g1));
        try testing.expectEqual(@as(usize, 128), grow_sess.kv_cap);

        // MTP step after two growths matches reference identically!
        const gm = try grow_sess.mtpStepFromLastHidden(argmaxF32(r1));
        const rm = try ref_sess.mtpStepFromLastHidden(argmaxF32(r1));
        try testing.expect(cosineSimilarity(gm, rm) >= 0.999999);

        // Restore prefix checkpoint saved at pos=24 (before growths) -> must remain bit-exact!
        try grow_sess.restorePrefixCheckpoint(0);
        try ref_sess.restorePrefixCheckpoint(0);
        const gb = try grow_sess.decodeStep(55);
        const rb = try ref_sess.decodeStep(55);
        try testing.expect(cosineSimilarity(gb, rb) >= 0.999999);
        try testing.expectEqual(argmaxF32(rb), argmaxF32(gb));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-7: Stochastic MTP SparseDraftDist, Cascade Suffix->MTP KV sync, Penalties, GuestScope 128K, & Prefix Slot Invalidation (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    // (a.1) Direct statistical check: stochastic MTP with temp=1.0, top_p=0.95, top_k=20
    // passing real `SparseDraftDist` achieves high Leviathan acceptance vs 1-hot `null` collapse.
    {
        const vocab: usize = 128;
        const scfg = refract.generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 1.0,
            .top_p = 0.95,
            .top_k = 20,
            .seed = 0x570C_4A57,
        };
        var draft_logits: [vocab]f32 = @splat(-10.0);
        var target_logits: [2 * vocab]f32 = @splat(-10.0);
        // 12 competitive tokens so max_v p_target(v) ~ 0.16, while draft closely tracks target.
        for (0..12) |i| {
            const base: f32 = 2.0 - @as(f32, @floatFromInt(i)) * 0.12;
            draft_logits[i] = base;
            target_logits[i] = base + (if ((i & 1) == 0) @as(f32, 0.05) else @as(f32, -0.05));
            target_logits[vocab + i] = base;
        }

        var sparse_tmp: std.ArrayList(refract.generation.speculative.SparseProb) = .empty;
        defer sparse_tmp.deinit(allocator);
        var ids_buf: std.ArrayList(u32) = .empty;
        defer ids_buf.deinit(allocator);
        var probs_buf: std.ArrayList(f64) = .empty;
        defer probs_buf.deinit(allocator);

        var rng_real = refract.generation.SplitMix64.init(0x1111_2222);
        var rng_null = refract.generation.SplitMix64.init(0x1111_2222);
        const trials: usize = 400;
        var acc_real: usize = 0;
        var acc_null: usize = 0;
        const greedy_draft = try refract.generation.sampleGreedy(&draft_logits);

        for (0..trials) |_| {
            const sampled = try refract.serve.q4_backend.sampleMtpDraftDist(
                allocator,
                &draft_logits,
                scfg,
                &rng_real,
                &sparse_tmp,
                &ids_buf,
                &probs_buf,
            );
            try testing.expect(sampled.dist.ids.len > 1 and sampled.dist.ids.len <= 20);
            const draft_arr = [_]u32{sampled.tok};
            const dist_arr = [_]refract.generation.speculative.SparseDraftDist{sampled.dist};
            const out_real = try refract.generation.speculative.verifySparseStochastic(
                allocator,
                &draft_arr,
                &dist_arr,
                &target_logits,
                vocab,
                scfg,
                &rng_real,
            );
            acc_real += out_real.accepted_count;

            const null_draft = [_]u32{greedy_draft};
            const out_null = try refract.generation.speculative.verifySparseStochastic(
                allocator,
                &null_draft,
                null,
                &target_logits,
                vocab,
                scfg,
                &rng_null,
            );
            acc_null += out_null.accepted_count;
        }

        const rate_real = @as(f64, @floatFromInt(acc_real)) / @as(f64, @floatFromInt(trials));
        const rate_null = @as(f64, @floatFromInt(acc_null)) / @as(f64, @floatFromInt(trials));
        try testing.expect(rate_real >= 0.85);
        try testing.expect(rate_null < 0.35);
    }

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        cfg.max_position_embeddings = 1024;
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x7777_4004);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-serve-spec.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 1024,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 1,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();

        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            cancel_after: ?usize = null,
            cancel_flag: ?*std.atomic.Value(bool) = null,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
                if (self.cancel_after) |lim| {
                    if (self.toks.items.len >= lim) {
                        if (self.cancel_flag) |cf| cf.store(true, .release);
                    }
                }
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        // (a.2) Stochastic MTP E2E (temp=1.0, top_p=0.95, top_k=20) + penalties turn: zero `mtp_pos` drift!
        {
            const prompt_s = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 };
            var sink_s = Sink{ .alloc = allocator };
            defer sink_s.toks.deinit(allocator);
            const out_s = try engine.runRequest(.{
                .prompt = &prompt_s,
                .max_new_tokens = 16,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 1.0,
                    .top_p = 0.95,
                    .top_k = 20,
                    .seed = 12345,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_s), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 16), out_s.tokens_emitted);
            try testing.expectEqual(engine.session.pos - 1, engine.session.mtp_pos);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > 0);

            // Non-thinking turn with `presence_penalty = 1.5`: speculation stays active and `mtp_pos` stays locked!
            const prop_before_pen = engine.statsSnapshot().total_spec_proposed;
            var prompt_pen: std.ArrayList(u32) = .empty;
            defer prompt_pen.deinit(allocator);
            try prompt_pen.appendSlice(allocator, &prompt_s);
            try prompt_pen.appendSlice(allocator, &.{ 51, 55, 59 });

            var sink_pen = Sink{ .alloc = allocator };
            defer sink_pen.toks.deinit(allocator);
            const out_pen = try engine.runRequest(.{
                .prompt = prompt_pen.items,
                .max_new_tokens = 10,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 1.0,
                    .top_p = 0.95,
                    .top_k = 20,
                    .presence_penalty = 1.5,
                    .seed = 67890,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_pen), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 10), out_pen.tokens_emitted);
            try testing.expect(out_pen.cached_prompt_tokens >= prompt_s.len);
            try testing.expectEqual(engine.session.pos - 1, engine.session.mtp_pos);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > prop_before_pen);
        }

        // (b) `.cascade` cross-turn Suffix hit (capped <= 3) followed by MTP step:
        // `mtp_pos` and MTP logits MUST match sequential `prefillWithMtp` reference!
        {
            const prompt_a = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
            var sink_a1 = Sink{ .alloc = allocator };
            defer sink_a1.toks.deinit(allocator);
            _ = try engine.runRequest(.{
                .prompt = &prompt_a,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_a1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(engine.session.pos - 1, engine.session.mtp_pos);

            // Disjoint short turn forces main session reset (clearing prefix cache while keeping suffix cross-turn archive).
            const prompt_flush = [_]u32{ 90, 91, 92, 93, 94, 95 };
            var sink_flush = Sink{ .alloc = allocator };
            defer sink_flush.toks.deinit(allocator);
            _ = try engine.runRequest(.{
                .prompt = &prompt_flush,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_flush), .push_fn = Sink.push },
                .io = io,
            });

            // Re-run `prompt_a` for 14 tokens: cross-turn suffix matches first 8 tokens (accepted in <=3-token chunks),
            // then defers to MTP for the remaining novel tokens!
            const suf_hits_before = engine.suffix_drafter.stats.hits;
            const suf_acc_before = engine.suffix_drafter.stats.tokens_accepted;
            var sink_a2 = Sink{ .alloc = allocator };
            defer sink_a2.toks.deinit(allocator);
            const out_a2 = try engine.runRequest(.{
                .prompt = &prompt_a,
                .max_new_tokens = 14,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_a2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_a2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 14), out_a2.tokens_emitted);
            try testing.expectEqualSlices(u32, sink_a1.toks.items, sink_a2.toks.items[0..sink_a1.toks.items.len]);
            try testing.expect(engine.suffix_drafter.stats.hits > suf_hits_before);
            try testing.expect(engine.suffix_drafter.stats.tokens_accepted >= suf_acc_before + 2);
            try testing.expectEqual(engine.session.pos - 1, engine.session.mtp_pos);

            // Build sequential reference session over the exact same committed tokens and compare MTP logits!
            var ref_sess = try qwen4.Qwen4MetalSession.init(
                allocator,
                &device,
                &engine.qwen4_kernels,
                &engine.qwen38_kernels,
                &engine.weights,
                .{
                    .max_seq = 1024,
                    .max_prefill_chunk = 64,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                },
            );
            defer ref_sess.deinit();

            _ = try ref_sess.prefillWithMtp(&prompt_a);
            for (engine.active_tokens.items[prompt_a.len..]) |tok| {
                _ = try ref_sess.prefillWithMtp(&.{tok});
            }
            try testing.expectEqual(ref_sess.pos, engine.session.pos);
            try testing.expectEqual(ref_sess.mtp_pos, engine.session.mtp_pos);

            const probe_tok = sink_a2.toks.items[sink_a2.toks.items.len - 1];
            const eng_mtp = try engine.session.mtpStepFromLastHidden(probe_tok);
            const ref_mtp = try ref_sess.mtpStepFromLastHidden(probe_tok);
            const cos_mtp = cosineSimilarity(eng_mtp, ref_mtp);
            try testing.expect(cos_mtp >= 0.999);
            try testing.expectEqual(argmaxF32(ref_mtp), argmaxF32(eng_mtp));
        }

        // (c) GuestScope triggers for `max_new_tokens = 131_072` without disturbing main prefix cache,
        // plus prefix slot invalidation on deeper restore & reset!
        {
            var main_prompt: [520]u32 = undefined;
            for (&main_prompt, 0..) |*p, i| p.* = @intCast((i * 5 + 1) % 60);

            var sink_m1 = Sink{ .alloc = allocator };
            defer sink_m1.toks.deinit(allocator);
            const out_m1 = try engine.runRequest(.{
                .prompt = &main_prompt,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_m1.used_guest_scope);
            try testing.expectEqual(engine.session.pos - 1, engine.session.mtp_pos);

            const main_pos_before = engine.session.pos;
            const main_mtp_before = engine.session.mtp_pos;
            const main_active_len = engine.active_tokens.items.len;

            // Disjoint short background call with OMP's `max_new_tokens = 131_072`: MUST use GuestScope!
            var guest_prompt: [16]u32 = undefined;
            for (&guest_prompt, 0..) |*p, i| p.* = @intCast(80 + (i % 30));
            var guest_cancel = std.atomic.Value(bool).init(false);
            var sink_guest = Sink{
                .alloc = allocator,
                .cancel_after = 3,
                .cancel_flag = &guest_cancel,
            };
            defer sink_guest.toks.deinit(allocator);
            const out_guest = try engine.runRequest(.{
                .prompt = &guest_prompt,
                .max_new_tokens = 131_072,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &guest_cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_guest), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(out_guest.used_guest_scope);
            try testing.expectEqual(@as(u64, 1), engine.statsSnapshot().guest_requests_served);
            try testing.expectEqual(main_pos_before, engine.session.pos);
            try testing.expectEqual(main_mtp_before, engine.session.mtp_pos);
            try testing.expectEqual(main_active_len, engine.active_tokens.items.len);

            // Follow-up main turn extends `main_prompt` -> MUST still hit main prefix cache!
            var main_prompt2: [528]u32 = undefined;
            @memcpy(main_prompt2[0..520], &main_prompt);
            for (main_prompt2[520..], 0..) |*p, i| p.* = @intCast(61 + i);

            var sink_m2 = Sink{ .alloc = allocator };
            defer sink_m2.toks.deinit(allocator);
            const out_m2 = try engine.runRequest(.{
                .prompt = &main_prompt2,
                .max_new_tokens = 3,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_m2.used_guest_scope);
            try testing.expectEqual(@as(usize, 520), out_m2.cached_prompt_tokens);
            try testing.expectEqual(engine.session.pos - 1, engine.session.mtp_pos);

            // Restore to `520` on a divergent branch -> deeper checkpoint at `528` MUST be invalidated!
            var main_prompt3: [524]u32 = undefined;
            @memcpy(main_prompt3[0..520], &main_prompt);
            for (main_prompt3[520..], 0..) |*p, i| p.* = @intCast(70 + i);

            var sink_m3 = Sink{ .alloc = allocator };
            defer sink_m3.toks.deinit(allocator);
            const out_m3 = try engine.runRequest(.{
                .prompt = &main_prompt3,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m3), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 520), out_m3.cached_prompt_tokens);
            for (engine.prefix_slots) |sl| {
                if (sl.valid) try testing.expect(sl.tokens.items.len <= 524);
            }

            // Full reset on large disjoint prompt (`300 * 2 > 524` -> bypasses GuestScope, resets main):
            // all prior checkpoints (`520`, `524`) MUST be invalidated!
            var reset_prompt: [300]u32 = undefined;
            for (&reset_prompt, 0..) |*p, i| p.* = @intCast(90 + (i % 20));
            var sink_rst = Sink{ .alloc = allocator };
            defer sink_rst.toks.deinit(allocator);
            const out_rst = try engine.runRequest(.{
                .prompt = &reset_prompt,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_rst), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_rst.used_guest_scope);
            try testing.expectEqual(@as(usize, 0), out_rst.cached_prompt_tokens);
            for (engine.prefix_slots) |sl| {
                if (sl.valid) try testing.expectEqual(@as(usize, 300), sl.tokens.items.len);
            }
        }
    }
    // (d) 0 GPU buffer leaks across all sessions, guest sessions, checkpoints, and resets!
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
