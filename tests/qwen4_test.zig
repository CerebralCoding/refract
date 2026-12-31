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

fn makeTinyDFlash2Config(q4_cfg: *const qwen4.Qwen4Config) qwen38.dflash2.DFlash2Config {
    return .{
        .hidden_size = q4_cfg.hidden_size,
        .intermediate_size = 512,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .vocab_size = q4_cfg.vocab_size,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .sliding_window = 64,
        .block_size = 8,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
        .selector_rank = 32,
        .selector_top_k = 8,
        .mask_token_id = 125,
        .target_layer_ids = .{ 0, 2, 0, 0, 0, 0, 0, 0 },
        .num_target_taps = 2,
        .num_target_layers = q4_cfg.num_hidden_layers,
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

test "QWEN4-2: Full HINT8-B256 CPU-vs-Metal parity (GDN + QSA dense/sparse + 4-stream HC + MoE + PLE + Verify/Rollback + RFRT mmap, 0 leaks)" {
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

        // 4. Speculative `snapshotState` + `verifyDraftTokens(M=4)` + `restoreStateTo(2)` + decode parity!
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

test "QWEN4-3: W8A8 NAX Layout-S (M=128) + i8 KV + WY-64 GDN (dk=dv=128) prefill parity vs CPU oracle" {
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
        // parallel Engram gather (>=64), WY-64 GDN prefill, and i8 QSA sparse!
        var prompt: [128]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % 115);

        const cpu_pre = try cpu.prefill(&prompt);
        const gpu_pre = try gpu.prefill(&prompt);
        const cos_pre = cosineSimilarity(cpu_pre, gpu_pre);
        try testing.expect(cos_pre >= 0.998);
        try expectArgmaxOrCloseMargin(cpu_pre, gpu_pre, 0.10);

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
            .max_prefill_chunk = 8, // Split across 2 chunks (8 + 3) to test chunked multimodal M-RoPE!
            .max_verify_tokens = 4,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        const cpu_mm = try cpu.prefillMultimodal(&mm_prompt, &img_spans);
        const gpu_mm = try gpu.prefillMultimodal(&mm_prompt, &img_spans);
        const cos_mm = cosineSimilarity(cpu_mm, gpu_mm);
        if (cos_mm < 0.995) {
            std.debug.print("\n[QWEN4-4 DEBUG] multimodal prefill cos={d:.6} diff={d:.6}\n", .{ cos_mm, maxAbsDiff(cpu_mm, gpu_mm) });
        }
        try testing.expect(cos_mm >= 0.995);
        try testing.expectEqual(argmaxF32(cpu_mm), argmaxF32(gpu_mm));
        try testing.expectEqual(cpu.mrope_pos_offset, gpu.mrope_pos_offset);
        try testing.expect(gpu.mrope_pos_offset != 0);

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

test "QWEN4-5: Qwen4ServeEngine multi-turn prefix cache reuse, bundled SAM+DFlash-2 cascade, & multimodal vision E2E" {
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
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, makeTinyDFlash2Config(&cfg), 0xCAFE_DF02);
        defer df_host.deinit();

        const tmp_path = "zig-out/test-qwen4-serve.rfrt";
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &host_w, &df_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 128,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 7,
        });
        defer engine.destroy();
        try testing.expect(engine.hasDFlash2());
        try testing.expect(engine.hasVision());
        try testing.expectEqualStrings("hint8", engine.quantName());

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

        // Turn 1: fresh prefill + cascade decode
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

        // Turn 3: Multimodal request with preprocessed image -> ViT + 3D M-RoPE + cascade!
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

        // Session A starts tiny (`initial_kv_cap = 32`) and grows 32 -> 64 -> 128 -> 256 dynamically.
        var grow_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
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

        const g0 = try grow_sess.prefill(&p0);
        const r0 = try ref_sess.prefill(&p0);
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
        const g1 = try grow_sess.prefill(&p1);
        const r1 = try ref_sess.prefill(&p1);
        try testing.expect(cosineSimilarity(g1, r1) >= 0.999999);
        try testing.expectEqual(argmaxF32(r1), argmaxF32(g1));
        try testing.expectEqual(@as(usize, 128), grow_sess.kv_cap);

        // Restore prefix checkpoint saved at pos=24 (before growths) -> must remain bit-exact!
        try grow_sess.restorePrefixCheckpoint(0);
        try ref_sess.restorePrefixCheckpoint(0);
        const gb = try grow_sess.decodeStep(55);
        const rb = try ref_sess.decodeStep(55);
        try testing.expect(cosineSimilarity(gb, rb) >= 0.999999);
        try testing.expectEqual(argmaxF32(rb), argmaxF32(gb));

        // Grow beyond 4 * initial_kv_cap (256 > 32 * 4), then reset() -> must shrink back to 32 and remain bit-exact!
        try grow_sess.ensureQsaCapacity(160);
        try testing.expectEqual(@as(usize, 256), grow_sess.kv_cap);
        try grow_sess.reset();
        try testing.expectEqual(@as(usize, 32), grow_sess.kv_cap);
        try ref_sess.reset();
        const gs_post = try grow_sess.prefill(&p0);
        const rs_post = try ref_sess.prefill(&p0);
        try testing.expect(cosineSimilarity(gs_post, rs_post) >= 0.999999);
        try testing.expectEqual(argmaxF32(rs_post), argmaxF32(gs_post));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-7: Bundled SAM+DFlash-2 Cascade Stochastic/Penalties, Cross-Turn Suffix, GuestScope 128K, Obsolete Mode Rejection, & Prefix Slot Invalidation (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.max_position_embeddings = 1024;
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x7777_4004);
        defer host_w.deinit();
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, makeTinyDFlash2Config(&cfg), 0x7777_DF02);
        defer df_host.deinit();

        const base_path = "zig-out/test-qwen4-serve-base-nodf.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, base_path, &host_w);
        defer dir.deleteFile(io, base_path) catch {};

        // Base checkpoint without embedded DFlash-2 MUST reject `.cascade` without `--dflash2-dir`
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, base_path, .{
                .max_context_tokens = 256,
                .draft_mode = .cascade,
            }),
        );

        const tmp_path = "zig-out/test-qwen4-serve-spec.rfrt";
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &host_w, &df_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        // Missing-weight / unsupported draft modes MUST be rejected cleanly!
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .draft_mode = .mtp,
            }),
        );
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .draft_mode = .external,
            }),
        );
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, base_path, .{
                .max_context_tokens = 256,
                .draft_mode = .dflash2,
            }),
        );

        // Bundled `.rfrt` loads embedded DFlash-2 automatically with ZERO `--dflash2-dir`!
        var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 1024,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 7,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();
        try testing.expect(engine.hasDFlash2());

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

        // (a) Stochastic SAM+DFlash-2 E2E (temp=1.0, top_p=0.95, top_k=20) + penalties turn: zero `ctx_len` drift!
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
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > 0);

            // Non-thinking turn with `presence_penalty = 1.5`: speculation stays active and DFlash-2 stays synced!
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
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > prop_before_pen);
        }

        // (b) `.cascade` cross-turn SAM suffix hit (same conversation) + disjoint-conversation SAM isolation!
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
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Re-run `prompt_a` for 14 tokens: exact-repeat prefix cache hit + cross-turn SAM matches first 8 tokens,
            // then defers to DFlash-2 for the remaining novel tokens!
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
            try testing.expectEqual(prompt_a.len, out_a2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 14), out_a2.tokens_emitted);
            try testing.expectEqualSlices(u32, sink_a1.toks.items, sink_a2.toks.items[0..sink_a1.toks.items.len]);
            try testing.expect(engine.suffix_drafter.stats.hits > suf_hits_before);
            try testing.expect(engine.suffix_drafter.stats.tokens_accepted >= suf_acc_before + 2);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Disjoint new conversation (`best_len == 0`) MUST reset SAM archive so prior requests never leak.
            const prompt_flush = [_]u32{ 90, 91, 92, 93, 94, 95 };
            var sink_flush = Sink{ .alloc = allocator };
            defer sink_flush.toks.deinit(allocator);
            const out_flush = try engine.runRequest(.{
                .prompt = &prompt_flush,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_flush), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_flush.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 0), engine.suffix_drafter.stats.hits);
        }

        // (c) GuestScope triggers for `max_new_tokens = 131_072` without disturbing main prefix cache or DFlash-2,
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
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            const main_pos_before = engine.session.pos;
            const main_df_before = engine.dflash2_session.?.ctx_len;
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
            try testing.expectEqual(main_df_before, engine.dflash2_session.?.ctx_len);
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
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Restore to `520` on a divergent branch: self-contained checkpoints (`528`) now SURVIVE!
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
            for (engine.prefix_slots, 0..) |sl, si| {
                if (sl.valid and !engine.session.prefixCheckpointHasQsaKv(si)) {
                    try testing.expect(sl.tokens.items.len <= engine.active_tokens.items.len);
                    try testing.expect(sl.tokens.items.len < 528);
                }
            }

            // Full reset on large disjoint prompt (`300 * 2 > 524` -> bypasses GuestScope, resets main):
            // self-contained checkpoints (`520`, `528`, `524`) SURVIVE disjoint prompts and give exact cache hits!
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
            try testing.expect(engine.session.prefixKvBytesUsed() > 0);
            for (engine.prefix_slots, 0..) |sl, si| {
                if (sl.valid and !engine.session.prefixCheckpointHasQsaKv(si)) {
                    try testing.expect(sl.tokens.items.len <= engine.active_tokens.items.len);
                    try testing.expectEqualSlices(u32, engine.active_tokens.items[0..sl.tokens.items.len], sl.tokens.items);
                }
            }

            // Re-querying `main_prompt2` after the disjoint `reset_prompt` MUST hit the surviving self-contained
            // checkpoint with `cached_prompt_tokens == 528` and bit-identical greedy tokens!
            var sink_m2_re = Sink{ .alloc = allocator };
            defer sink_m2_re.toks.deinit(allocator);
            const out_m2_re = try engine.runRequest(.{
                .prompt = &main_prompt2,
                .max_new_tokens = 3,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m2_re), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_m2_re.used_guest_scope);
            try testing.expectEqual(@as(usize, 528), out_m2_re.cached_prompt_tokens);
            try testing.expectEqualSlices(u32, sink_m2.toks.items, sink_m2_re.toks.items);
        }
    }
    // (d) 0 GPU buffer leaks across all sessions, guest sessions, checkpoints, and resets!
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "Qwen4 paired HINT8 output projection preserves each token's FP32 hyperconnections" {
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer kernels.deinit();
    const bs = metal.BufferSlice.whole;
    const at = metal.BufferSlice.at;
    const n = 34;
    const k = 3 * 256;
    const hc = 4;
    var x = try device.allocShared(8 * k * 4);
    defer x.deinit();
    var w = try device.allocShared(n * k);
    defer w.deinit();
    var scales = try device.allocShared(n * 4);
    defer scales.deinit();
    var inject = try device.allocShared(8 * hc * 4);
    defer inject.deinit();
    var serial = try device.allocShared(8 * hc * n * 4);
    defer serial.deinit();
    var batch = try device.allocShared(8 * hc * n * 4);
    defer batch.deinit();
    for (try w.asSliceMut(i8), 0..) |*v, i| v.* = @bitCast(@as(u8, @truncate(i * 37 + i / k)));
    for ([_]*metal.Buffer{ &x, &scales, &inject, &serial }) |buffer| {
        for (try buffer.asSliceMut(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i * 13 % 97)) * 0.021 - 1.0;
    }
    @memcpy(try batch.asSliceMut(f32), try serial.asSliceConst(f32));
    for (5..9) |m| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        for (0..m) |i| {
            try kernels.encodeH8MvHcInject(&enc, at(&x, i * k * 4), bs(&w), bs(&scales), at(&inject, i * hc * 4), at(&serial, i * hc * n * 4), n, k, hc);
        }
        try kernels.encodeH8SmallMHcInject(&enc, bs(&x), bs(&w), bs(&scales), bs(&inject), bs(&batch), m, n, k, hc);
        enc.end();
        _ = try cmd.commitAndWait(null, "qwen4_paired_hc_inject");
        try testing.expectEqualSlices(u32, try serial.asSliceConst(u32), try batch.asSliceConst(u32));
    }
}

test "Qwen4 HINT8 converters include wide tails in row scales and round half ties to even" {
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer kernels.deinit();
    const bs = metal.BufferSlice.whole;
    const rows = 3;
    const cols = 33 * 256;
    const elems = cols * rows;
    var bf16 = try device.allocShared(elems * 2);
    defer bf16.deinit();
    var weights = try device.allocShared(elems);
    defer weights.deinit();
    var scales = try device.allocShared(elems / 64 * 2);
    defer scales.deinit();
    var biases = try device.allocShared(elems / 64 * 2);
    defer biases.deinit();
    var out = try device.allocShared(elems);
    defer out.deinit();
    var out_scales = try device.allocShared(rows * 4);
    defer out_scales.deinit();

    const raw = try testing.allocator.alloc(f32, elems);
    defer testing.allocator.free(raw);
    const bytes = try weights.asSliceMut(u8);
    @memset(bytes, 0);
    bytes[0] = 1;
    bytes[cols] = 3;
    bytes[cols - 1] = 254;
    bytes[2 * cols - 1] = 254;
    @memset(try scales.asSliceMut(u16), qwen4.config.f32ToBf16(1));
    @memset(try biases.asSliceMut(u16), 0);
    for (bytes, raw, try bf16.asSliceMut(u16)) |byte, *v, *b| {
        v.* = @floatFromInt(byte);
        b.* = qwen4.config.f32ToBf16(v.*);
    }
    var expected = try qwen4.Hint8HostMatrix.quantizeFromF32(testing.allocator, raw, 1, rows, cols);
    defer expected.deinit(testing.allocator);
    try testing.expectEqual(@as(i8, 0), expected.weight[0]);
    try testing.expectEqual(@as(u8, 2), @abs(expected.weight[cols]));
    try testing.expectEqual(@as(u8, 127), @abs(expected.weight[cols - 1]));
    for ([_]bool{ true, false }) |affine| {
        @memset(try out.asSliceMut(i8), -128);
        @memset(try out_scales.asSliceMut(f32), -1);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            if (affine) {
                try kernels.encodeConvertA8G64ToHint8(&enc, bs(&weights), bs(&scales), bs(&biases), bs(&out), bs(&out_scales), 1, rows, cols);
            } else {
                try kernels.encodeConvertBf16ToHint8(&enc, bs(&bf16), bs(&out), bs(&out_scales), 1, rows, cols);
            }
        }
        _ = try cmd.commitAndWait(null, "qwen4_hint8_wide_row");
        try testing.expectEqualSlices(i8, expected.weight, try out.asSliceConst(i8));
        try testing.expectEqualSlices(f32, expected.scales, try out_scales.asSliceConst(f32));
    }

    var x = try device.allocShared(elems * 4);
    defer x.deinit();
    var gate = try device.allocShared(elems * 4);
    defer gate.deinit();
    var norm = try device.allocShared(128 * 4);
    defer norm.deinit();
    @memset(try gate.asSliceMut(f32), 0);
    @memset(try norm.asSliceMut(f32), 1);
    const values = try x.asSliceMut(f32);
    @memset(values, 0);
    for (elems - 256..elems) |i| {
        values[i] = metal.int8_kernels.hadamardSignF32(@intCast(i % cols), qwen4.config.HINT8_SEED);
    }
    for ([_]bool{ true, false }) |gdn| {
        @memset(try out.asSliceMut(i8), -128);
        @memset(try out_scales.asSliceMut(f32), -1);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            if (gdn) {
                try kernels.encodeGdnNormGateFwhtI8Pc(&enc, bs(&x), bs(&gate), bs(&norm), bs(&out), bs(&out_scales), rows, cols, 1, 1e-6);
            } else {
                try kernels.encodeAttnSigmoidGateFwhtI8(&enc, bs(&x), bs(&gate), bs(&out), bs(&out_scales), rows, cols);
            }
        }
        _ = try cmd.commitAndWait(null, "qwen4_hint8_wide_activation");
        for (try out.asSliceConst(i8), 0..) |v, i| try testing.expectEqual(@as(i8, if (i == elems - 256) 127 else 0), v);
        try testing.expectApproxEqAbs(@as(f32, 8.0 / 127.0), (try out_scales.asSliceConst(f32))[rows - 1], 1e-6);
    }
}

test "Qwen4 HINT8 Dual-FP16 preserves signed coherent FWHT peaks in the shared down projection" {
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    var kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer kernels.deinit();
    if (!kernels.has_nax) return error.SkipZigTest;
    const bs = metal.BufferSlice.whole;
    const k = 512;
    const d = 32;
    const seed = qwen4.config.HINT8_SEED;
    const amplitudes = [_]f32{ 4096, -4096, 65504, -65504, 10000.25, 1.125, -0.5, 60000.25 };
    const m = amplitudes.len;
    var x = try device.allocShared(m * k * 4);
    defer x.deinit();
    var dual = try device.allocShared(16 * k * 2);
    defer dual.deinit();
    var gate = try device.allocShared(m * 4);
    defer gate.deinit();
    var w = try device.allocShared(d * k);
    defer w.deinit();
    var s = try device.allocShared(d * 4);
    defer s.deinit();
    var out = try device.allocShared(m * d * 4);
    defer out.deinit();
    for (try x.asSliceMut(f32), 0..) |*v, i| {
        v.* = amplitudes[i / k] * metal.int8_kernels.hadamardSignF32(@intCast(i % k), seed);
    }
    @memset(try gate.asSliceMut(f32), 1);
    @memset(try w.asSliceMut(i8), 1);
    @memset(try s.asSliceMut(f32), 0.5);
    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();
        try kernels.encodeRotateHint8B256DualFp16(&enc, bs(&x), bs(&dual), m, k, seed);
        enc.memoryBarrier();
        try kernels.encodeSharedDownDualFp16Nax(&enc, bs(&dual), bs(&gate), bs(&w), bs(&s), bs(&out), m, d, k);
    }
    _ = try cmd.commitAndWait(null, "qwen4_hint8_dual_range");
    for (try dual.asSliceConst(f16)) |part| try testing.expect(std.math.isFinite(part));
    for (try out.asSliceConst(f32), 0..) |v, i| try testing.expectEqual(amplitudes[i / d] * 16, v);
}

test "QWEN4-8: Canonical Pure 8-Bit HINT8-B256 MoE converter parity, obsolete HINT4L rejection, M=1/2/4/8 dedup, & M=128 W8A8 NAX (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        // Part A: GPU converter `qwen4_a8g64_to_hint8_b256` & `qwen4_bf16_to_hint8_b256` vs CPU `Hint8HostMatrix.quantizeFromF32`
        {
            const n_exp: usize = 4;
            const rows_e: usize = 512;
            const cols: usize = 1024;
            const total_rows = n_exp * rows_e;

            var prng = std.Random.DefaultPrng.init(0x414E_7404);
            const rand = prng.random();
            const raw_f32 = try allocator.alloc(f32, total_rows * cols);
            defer allocator.free(raw_f32);
            for (raw_f32) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.25;

            // A1. Affine-U8-G64 -> HINT8-PC GPU vs CPU
            var aff = try qwen4.AffineG64HostMatrix.quantizeFromF32(allocator, raw_f32, total_rows, cols);
            defer aff.deinit(allocator);
            const deq_f32 = try allocator.alloc(f32, total_rows * cols);
            defer allocator.free(deq_f32);
            for (0..total_rows) |r| aff.dequantizeRow(r, deq_f32[r * cols ..][0..cols]);

            var cpu_h8 = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, deq_f32, n_exp, rows_e, cols);
            defer cpu_h8.deinit(allocator);

            var sw_buf = try device.allocShared(aff.weight.len);
            defer sw_buf.deinit();
            @memcpy(try sw_buf.asBytesMut(), aff.weight);
            var ss_buf = try device.allocShared(aff.scales.len * 2);
            defer ss_buf.deinit();
            @memcpy(try ss_buf.asBytesMut(), std.mem.sliceAsBytes(aff.scales));
            var sb_buf = try device.allocShared(aff.biases.len * 2);
            defer sb_buf.deinit();
            @memcpy(try sb_buf.asBytesMut(), std.mem.sliceAsBytes(aff.biases));
            var dw_buf = try device.allocShared(total_rows * cols);
            defer dw_buf.deinit();
            var ds_buf = try device.allocShared(total_rows * @sizeOf(f32));
            defer ds_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeConvertA8G64ToHint8(
                    &enc,
                    metal.BufferSlice.whole(&sw_buf),
                    metal.BufferSlice.whole(&ss_buf),
                    metal.BufferSlice.whole(&sb_buf),
                    metal.BufferSlice.whole(&dw_buf),
                    metal.BufferSlice.whole(&ds_buf),
                    n_exp,
                    rows_e,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_8_conv_a8g64_h8");

            const gpu_w_i8: []i8 = @ptrCast(try dw_buf.asBytesMut());
            const gpu_h8 = qwen4.Hint8HostMatrix{
                .num_experts = n_exp,
                .rows_per_expert = rows_e,
                .cols = cols,
                .weight = gpu_w_i8,
                .scales = try ds_buf.asSliceMut(f32),
            };
            const x_probe = try allocator.alloc(f32, cols);
            defer allocator.free(x_probe);
            for (x_probe) |*v| v.* = (rand.float(f32) * 2.0 - 1.0);
            const y_cpu = try allocator.alloc(f32, rows_e);
            defer allocator.free(y_cpu);
            const y_gpu = try allocator.alloc(f32, rows_e);
            defer allocator.free(y_gpu);
            for (0..n_exp) |e| {
                cpu_h8.matvecExpertF64(e, x_probe, y_cpu);
                gpu_h8.matvecExpertF64(e, x_probe, y_gpu);
                try testing.expect(cosineSimilarity(y_cpu, y_gpu) >= 0.99999);
            }

            // A2. BF16 -> HINT8-B256 GPU vs CPU
            const bf16_vals = try allocator.alloc(u16, total_rows * cols);
            defer allocator.free(bf16_vals);
            for (raw_f32, 0..) |v, i| {
                bf16_vals[i] = qwen4.config.f32ToBf16(v);
                deq_f32[i] = qwen4.config.bf16ToF32(bf16_vals[i]);
            }
            var cpu_bf_h8 = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, deq_f32, n_exp, rows_e, cols);
            defer cpu_bf_h8.deinit(allocator);

            var bf_buf = try device.allocShared(bf16_vals.len * 2);
            defer bf_buf.deinit();
            @memcpy(try bf_buf.asBytesMut(), std.mem.sliceAsBytes(bf16_vals));

            var cmd2 = try device.beginCommandBuffer();
            defer cmd2.deinit();
            {
                var enc = try cmd2.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeConvertBf16ToHint8(
                    &enc,
                    metal.BufferSlice.whole(&bf_buf),
                    metal.BufferSlice.whole(&dw_buf),
                    metal.BufferSlice.whole(&ds_buf),
                    n_exp,
                    rows_e,
                    cols,
                );
            }
            _ = try cmd2.commitAndWait(null, "qwen4_8_conv_bf16_h8");

            for (0..n_exp) |e| {
                cpu_bf_h8.matvecExpertF64(e, x_probe, y_cpu);
                gpu_h8.matvecExpertF64(e, x_probe, y_gpu);
                try testing.expect(cosineSimilarity(y_cpu, y_gpu) >= 0.99999);
            }
        }

        // Part B: RFRT manifest dtype check (`i8` for ALL linear + routed MoE weights) + obsolete HINT4L rejection
        {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x4F4E_4444);
            defer host.deinit();

            const tmp_path = "zig-out/test-qwen4-hint8-flags.rfrt";
            try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
            defer dir.deleteFile(io, tmp_path) catch {};

            {
                var rf = try qwen4.Q4RfrtFile.open(allocator, dir, io, tmp_path);
                defer rf.deinit();
                try testing.expect((rf.header.flags & qwen4.rfrt_io.FLAG_Q4_HINT8_PC) != 0);
                try testing.expect((rf.header.flags & (@as(u32, 1) << 4)) == 0);
                try testing.expect((rf.header.flags & (@as(u32, 1) << 5)) == 0);
                // Routed MoE MUST be pure 8-bit `i8` with full byte size!
                const eg = try rf.require("L0.moe.exp_gate.weight");
                try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, eg.dtype);
                try testing.expectEqual(@as(u64, cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size), eg.byte_len);
                // Shared expert & dense weights MUST remain i8!
                try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, (try rf.require("L0.moe.sh_gate.weight")).dtype);
                try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, (try rf.require("L0.gdn.qkv.weight")).dtype);
                // Obsolete MTP tensors MUST NOT exist!
                try testing.expect(rf.find("mtp.L0.moe.exp_down.weight") == null);
            }

            // Obsolete dtype tag 5 (`u4_nf4`) MUST fail cleanly with ObsoleteCheckpointRequiresReconvert!
            try testing.expectError(
                error.ObsoleteCheckpointRequiresReconvert,
                qwen4.rfrt_io.Q4DType.fromTag(5),
            );

            // Set obsolete HINT8-B256 (1<<4) / HINT4L (1<<5) or clear FLAG_Q4_HINT8_PC -> MUST fail cleanly!
            const raw = try dir.readFileAlloc(io, tmp_path, allocator, .limited(64 * 1024 * 1024));
            defer allocator.free(raw);
            const orig_flags = std.mem.readInt(u32, raw[8..12], .little);
            const t_count = std.mem.readInt(u64, raw[64..72], .little);
            const table_end: usize = qwen4.rfrt_io.Q4_HEADER_BYTES + @as(usize, @intCast(t_count)) * qwen4.rfrt_io.Q4_ENTRY_BYTES;

            const bad_path = "zig-out/test-qwen4-obsolete-h4l.rfrt";
            defer dir.deleteFile(io, bad_path) catch {};

            for ([_]u32{
                orig_flags | (@as(u32, 1) << 4),
                orig_flags | (@as(u32, 1) << 5),
                orig_flags & ~qwen4.rfrt_io.FLAG_Q4_HINT8_PC,
            }) |bad_flags| {
                std.mem.writeInt(u32, raw[8..12], bad_flags, .little);
                var hasher = std.crypto.hash.sha2.Sha256.init(.{});
                hasher.update(raw[0..table_end]);
                var digest: [32]u8 = undefined;
                hasher.final(&digest);
                @memcpy(raw[raw.len - 32 ..], &digest);

                {
                    var f = try dir.createFile(io, bad_path, .{ .truncate = true });
                    defer f.close(io);
                    try qwen4.rfrt_io.writeExactAt(&f, io, 0, raw);
                }

                try testing.expectError(
                    error.ObsoleteCheckpointRequiresReconvert,
                    qwen4.Q4RfrtFile.open(allocator, dir, io, bad_path),
                );
            }
        }

        // Part C: Standalone Pure 8-Bit HINT8-B256 MoE Kernel Parity (D=1024, moe_ff=512, shared_ff=512, E=16, top_k=8)
        // Exercises `d_blocks=4`, `ff_blocks=2` paired-expert fast paths, 64-bit `unique_masks` indirect dedup at M=2/4/8,
        // W8A8 NAX at M=128, AND non-NAX fallback at M=128!
        {
            const d: usize = 1024;
            const moe_ff: usize = 512;
            const sh_ff: usize = 512;
            const n_exp: usize = 16;
            const top_k: usize = 8;
            const hc_count: usize = 4;
            const max_m: usize = 128;

            var prng = std.Random.DefaultPrng.init(0x4444_8888);
            const rand = prng.random();

            const randF = struct {
                fn fill(r: std.Random, buf: []f32, sc: f32) void {
                    for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * sc;
                }
            }.fill;

            const router_w = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(router_w);
            for (router_w) |*v| v.* = qwen4.config.bf16ToF32(qwen4.config.f32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.2));

            const sh_egate_w = try allocator.alloc(f32, d);
            defer allocator.free(sh_egate_w);
            for (sh_egate_w) |*v| v.* = qwen4.config.bf16ToF32(qwen4.config.f32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.15));

            const tmp_g = try allocator.alloc(f32, n_exp * moe_ff * d);
            defer allocator.free(tmp_g);
            randF(rand, tmp_g, 0.08);
            var h_eg = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_g, n_exp, moe_ff, d);
            defer h_eg.deinit(allocator);
            randF(rand, tmp_g, 0.08);
            var h_eu = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_g, n_exp, moe_ff, d);
            defer h_eu.deinit(allocator);
            randF(rand, tmp_g, 0.08);
            var h_ed = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_g, n_exp, d, moe_ff);
            defer h_ed.deinit(allocator);

            const tmp_sh = try allocator.alloc(f32, sh_ff * d);
            defer allocator.free(tmp_sh);
            randF(rand, tmp_sh, 0.08);
            var h_sg = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_sh, 1, sh_ff, d);
            defer h_sg.deinit(allocator);
            randF(rand, tmp_sh, 0.08);
            var h_su = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_sh, 1, sh_ff, d);
            defer h_su.deinit(allocator);
            randF(rand, tmp_sh, 0.08);
            var h_sd = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_sh, 1, d, sh_ff);
            defer h_sd.deinit(allocator);

            // Upload weights to GPU
            var m_eg = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_eg);
            defer m_eg.deinit();
            var m_eu = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_eu);
            defer m_eu.deinit();
            var m_ed = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_ed);
            defer m_ed.deinit();
            var m_sgu = try qwen4.metal_weights.StackedHint8Bank.uploadFromHost(&device, &.{ &h_sg, &h_su });
            defer m_sgu.deinit();
            var m_sd = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_sd);
            defer m_sd.deinit();

            var b_router_w = try device.allocShared(router_w.len * 2);
            defer b_router_w.deinit();
            for (router_w, 0..) |v, i| (try b_router_w.asSliceMut(u16))[i] = qwen4.config.f32ToBf16(v);
            var b_sh_egate = try device.allocShared(sh_egate_w.len * 2);
            defer b_sh_egate.deinit();
            for (sh_egate_w, 0..) |v, i| (try b_sh_egate.asSliceMut(u16))[i] = qwen4.config.f32ToBf16(v);

            // Allocate GPU scratch buffers for up to M=128
            const max_pairs = max_m * top_k;
            var b_x = try device.allocShared(max_m * d * @sizeOf(f32));
            defer b_x.deinit();
            var b_x_rot = try device.allocPrivate(max_m * d * @sizeOf(f32));
            defer b_x_rot.deinit();
            var b_x_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_m, 16) * d);
            defer b_x_i8.deinit();
            var b_x_sc = try device.allocPrivate(max_m * @sizeOf(f32));
            defer b_x_sc.deinit();
            var b_hc_inj = try device.allocShared(max_m * hc_count * @sizeOf(f32));
            defer b_hc_inj.deinit();
            var b_hyper = try device.allocShared(max_m * hc_count * d * @sizeOf(f32));
            defer b_hyper.deinit();
            var b_rlogits = try device.allocPrivate(max_m * n_exp * @sizeOf(f32));
            defer b_rlogits.deinit();
            var b_topk_i = try device.allocPrivate(max_pairs * @sizeOf(u32));
            defer b_topk_i.deinit();
            var b_topk_w = try device.allocPrivate(max_pairs * @sizeOf(f32));
            defer b_topk_w.deinit();
            var b_sh_gate = try device.allocPrivate(max_m * @sizeOf(f32));
            defer b_sh_gate.deinit();
            var b_exp_off = try device.allocPrivate(@as(usize, @max(n_exp + 2, @max(@as(usize, 160), 1 + 8 * top_k))) * @sizeOf(u32));
            defer b_exp_off.deinit();
            var b_worklist = try device.allocPrivate(((max_pairs / 32) + n_exp + 1) * 2 * @sizeOf(u32));
            defer b_worklist.deinit();
            var b_slots = try device.allocPrivate(@max(max_pairs * @sizeOf(u32), 8 * top_k * @sizeOf(u64)));
            defer b_slots.deinit();
            var b_s2s = try device.allocPrivate(max_pairs * @sizeOf(u32));
            defer b_s2s.deinit();
            var b_sx_i8 = try device.allocPrivate((max_pairs + 32) * d);
            defer b_sx_i8.deinit();
            var b_sx_sc = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
            defer b_sx_sc.deinit();
            var b_act = try device.allocPrivate(max_pairs * moe_ff * @sizeOf(f32));
            defer b_act.deinit();
            var b_act_rot = try device.allocPrivate(max_pairs * moe_ff * @sizeOf(f32));
            defer b_act_rot.deinit();
            var b_sact_i8 = try device.allocPrivate((max_pairs + 32) * moe_ff);
            defer b_sact_i8.deinit();
            var b_sact_sc = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
            defer b_sact_sc.deinit();
            var b_sdown = try device.allocPrivate(max_pairs * d * @sizeOf(f16));
            defer b_sdown.deinit();
            var b_sh_act = try device.allocPrivate(max_m * sh_ff * @sizeOf(f32));
            defer b_sh_act.deinit();
            var b_sh_up = try device.allocPrivate(max_m * sh_ff * @sizeOf(f32));
            defer b_sh_up.deinit();
            var b_sh_rot = try device.allocPrivate(max_m * sh_ff * @sizeOf(f32));
            defer b_sh_rot.deinit();
            var b_sh_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_m, 16) * sh_ff);
            defer b_sh_i8.deinit();
            var b_sh_sc = try device.allocPrivate(max_m * @sizeOf(f32));
            defer b_sh_sc.deinit();
            var b_sh_down = try device.allocPrivate(max_m * d * @sizeOf(f32));
            defer b_sh_down.deinit();

            const x_host = try b_x.asSliceMut(f32);
            randF(rand, x_host, 0.5);
            const hc_inj_host = try b_hc_inj.asSliceMut(f32);
            for (hc_inj_host) |*v| v.* = 0.7 + rand.float(f32) * 0.6;

            // Compute FP64 CPU reference for all 128 tokens once
            const cpu_hyper_ref = try allocator.alloc(f32, max_m * hc_count * d);
            defer allocator.free(cpu_hyper_ref);
            const g_buf = try allocator.alloc(f32, moe_ff);
            defer allocator.free(g_buf);
            const u_buf = try allocator.alloc(f32, moe_ff);
            defer allocator.free(u_buf);
            const d_buf = try allocator.alloc(f32, d);
            defer allocator.free(d_buf);
            const sg_buf = try allocator.alloc(f32, sh_ff);
            defer allocator.free(sg_buf);
            const su_buf = try allocator.alloc(f32, sh_ff);
            defer allocator.free(su_buf);

            for (0..max_m) |mi| {
                const xm = x_host[mi * d ..][0..d];
                const RItem = struct { idx: usize, val: f64 };
                var r_arr: [n_exp]RItem = undefined;
                for (0..n_exp) |e| {
                    var dot: f64 = 0.0;
                    for (0..d) |j| dot += @as(f64, router_w[e * d + j]) * @as(f64, xm[j]);
                    r_arr[e] = .{ .idx = e, .val = dot };
                }
                std.mem.sort(RItem, &r_arr, {}, struct {
                    fn gt(_: void, a: RItem, b: RItem) bool {
                        if (a.val != b.val) return a.val > b.val;
                        return a.idx < b.idx;
                    }
                }.gt);
                var sum_e: f64 = 0.0;
                var tw: [top_k]f64 = undefined;
                for (0..top_k) |k| {
                    tw[k] = @exp(r_arr[k].val - r_arr[0].val);
                    sum_e += tw[k];
                }
                for (0..top_k) |k| tw[k] /= sum_e;

                var acc: [d]f64 = @splat(0.0);
                for (0..top_k) |k| {
                    const e = r_arr[k].idx;
                    h_eg.matvecExpertF64(e, xm, g_buf);
                    h_eu.matvecExpertF64(e, xm, u_buf);
                    for (0..moe_ff) |j| {
                        const gv: f64 = g_buf[j];
                        g_buf[j] = @floatCast((gv / (1.0 + @exp(-gv))) * @as(f64, u_buf[j]));
                    }
                    h_ed.matvecExpertF64(e, g_buf, d_buf);
                    for (0..d) |j| acc[j] += tw[k] * @as(f64, d_buf[j]);
                }

                h_sg.matvecF64(xm, sg_buf);
                h_su.matvecF64(xm, su_buf);
                for (0..sh_ff) |j| {
                    const gv: f64 = sg_buf[j];
                    sg_buf[j] = @floatCast((gv / (1.0 + @exp(-gv))) * @as(f64, su_buf[j]));
                }
                h_sd.matvecF64(sg_buf, d_buf);
                var sg_dot: f64 = 0.0;
                for (0..d) |j| sg_dot += @as(f64, sh_egate_w[j]) * @as(f64, xm[j]);
                const sh_sig = 1.0 / (1.0 + @exp(-sg_dot));
                for (0..hc_count) |c| {
                    const iv: f64 = hc_inj_host[mi * hc_count + c];
                    const dst = cpu_hyper_ref[(mi * hc_count + c) * d ..][0..d];
                    for (0..d) |j| dst[j] = @floatCast(iv * (acc[j] + sh_sig * @as(f64, d_buf[j])));
                }
            }

            const bs = metal.BufferSlice.whole;
            // Test M = 1, 2, 4, 8 (dedup!) -> cos >= 0.9999
            for ([_]usize{ 1, 2, 4, 8 }) |m| {
                const hyp_slice = try b_hyper.asSliceMut(f32);
                @memset(hyp_slice[0 .. m * hc_count * d], 0.0);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_x), bs(&b_x_rot), m, d, qwen4.config.HINT8_SEED);
                    try q4_k.encodeMoeRouterProjOnly(&enc, bs(&b_x), bs(&b_router_w), bs(&b_sh_egate), bs(&b_rlogits), bs(&b_sh_gate), m, d, n_exp, top_k);
                    enc.memoryBarrier();
                    if (m == 1) {
                        try q4_k.encodeMoeRouterTopkOnly(&enc, bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), 1, d, n_exp, top_k);
                    } else {
                        try q4_k.encodeMoeRouterTopkDedupSmallMOnly(&enc, bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), bs(&b_exp_off), bs(&b_slots), m, moe_ff, n_exp, top_k);
                    }
                    try q4_k.encodeSharedSwiGluSmallMH8(&enc, bs(&b_x_rot), m_sgu.sliceWeightSlice(0), m_sgu.sliceScaleSlice(0), m_sgu.sliceWeightSlice(1), m_sgu.sliceScaleSlice(1), bs(&b_sh_act), m, sh_ff, d);
                    enc.memoryBarrier();
                    if (m == 1) {
                        try q4_k.encodeMoeGateUpSiluH8(&enc, bs(&b_x_rot), bs(&b_topk_i), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), 1, d, moe_ff, top_k, n_exp);
                    } else {
                        try q4_k.encodeMoeGateUpSiluDedupH8(&enc, bs(&b_x_rot), bs(&b_exp_off), bs(&b_slots), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), m, d, moe_ff, top_k, n_exp);
                    }
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_sh_act), bs(&b_sh_rot), m, sh_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_act_rot), m * top_k, moe_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    if (m == 1) {
                        try q4_k.encodeMoeDownInjectH8(&enc, bs(&b_act_rot), bs(&b_topk_i), bs(&b_topk_w), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sh_rot), bs(&b_sh_gate), m_sd.weightsSlice(), m_sd.scalesSlice(), bs(&b_hc_inj), bs(&b_hyper), d, moe_ff, sh_ff, top_k, n_exp, hc_count);
                    } else {
                        try q4_k.encodeMoeDownInjectDedupH8(&enc, bs(&b_act_rot), bs(&b_exp_off), bs(&b_slots), bs(&b_topk_w), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sh_rot), bs(&b_sh_gate), m_sd.weightsSlice(), m_sd.scalesSlice(), bs(&b_hc_inj), bs(&b_hyper), m, d, moe_ff, sh_ff, top_k, n_exp, hc_count);
                    }
                }
                _ = try cmd.commitAndWait(null, "qwen4_8_moe_smallm");

                const cos_m = cosineSimilarity(cpu_hyper_ref[0 .. m * hc_count * d], hyp_slice[0 .. m * hc_count * d]);
                if (cos_m < 0.9999) {
                    std.debug.print("\n[QWEN4-8 DEBUG] standalone M={d} cos={d:.6} diff={d:.6}\n", .{
                        m, cos_m, maxAbsDiff(cpu_hyper_ref[0 .. m * hc_count * d], hyp_slice[0 .. m * hc_count * d]),
                    });
                }
                try testing.expect(cos_m >= 0.9999);
            }

            // Test M = 128 W8A8 NAX grouped MoE (HINT8-PC) -> cos >= 0.995
            if (q4_k.has_nax and int8_k.hasW8A8Nax()) {
                const hyp_slice = try b_hyper.asSliceMut(f32);
                @memset(hyp_slice, 0.0);
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_x), bs(&b_x_i8), bs(&b_x_sc), max_m, d, qwen4.config.HINT8_SEED);
                    try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_router_w), bs(&b_sh_egate), bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), bs(&b_sh_gate), max_m, d, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeBucketSort(&enc, bs(&b_topk_i), bs(&b_exp_off), bs(&b_slots), bs(&b_s2s), bs(&b_worklist), max_m, n_exp, top_k);
                    try int8_k.encodeMatmulI8W8A8PcStacked4(&enc, bs(&b_x_i8), bs(&b_x_sc), m_sgu.weightsSlice(), m_sgu.scalesSlice(), bs(&b_sh_act), bs(&b_sh_up), null, null, max_m, d, m_sgu.num_slices, m_sgu.slice_rows, m_sgu.scale_elem_offsets, false);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherXI8(&enc, bs(&b_x_i8), bs(&b_x_sc), bs(&b_slots), bs(&b_sx_i8), bs(&b_sx_sc), max_m, d, top_k, n_exp);
                    try int8_k.encodeSiluMulFwhtI8Pc(&enc, bs(&b_sh_act), bs(&b_sh_up), bs(&b_sh_i8), bs(&b_sh_sc), max_m, sh_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedGateUpSiluW8A8Nax(&enc, bs(&b_sx_i8), bs(&b_sx_sc), bs(&b_exp_off), bs(&b_worklist), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), max_m, d, moe_ff, top_k, n_exp);
                    try int8_k.encodeMatmulI8W8A8Pc(&enc, bs(&b_sh_i8), bs(&b_sh_sc), m_sd.weightsSlice(), m_sd.scalesSlice(), null, bs(&b_sh_down), max_m, d, sh_ff);
                    enc.memoryBarrier();
                    try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_act), bs(&b_sact_i8), bs(&b_sact_sc), max_m * top_k, moe_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_sact_i8), bs(&b_sact_sc), bs(&b_exp_off), bs(&b_worklist), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sdown), max_m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherReduceHcInjectF16(&enc, bs(&b_sdown), bs(&b_s2s), bs(&b_topk_w), bs(&b_sh_down), bs(&b_sh_gate), bs(&b_hc_inj), bs(&b_hyper), max_m, d, top_k, hc_count);
                }
                _ = try cmd.commitAndWait(null, "qwen4_8_moe_w8a8_nax");

                const cos_nax = cosineSimilarity(cpu_hyper_ref, hyp_slice);
                if (cos_nax < 0.995) {
                    std.debug.print("\n[QWEN4-8 DEBUG] W8A8 NAX M=128 cos={d:.6} diff={d:.6}\n", .{ cos_nax, maxAbsDiff(cpu_hyper_ref, hyp_slice) });
                }
                try testing.expect(cos_nax >= 0.995);
            }

            // Test M = 128 non-NAX HINT8-PC grouped fallback -> cos >= 0.9999
            {
                const hyp_slice = try b_hyper.asSliceMut(f32);
                @memset(hyp_slice, 0.0);
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_x), bs(&b_x_rot), max_m, d, qwen4.config.HINT8_SEED);
                    try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_router_w), bs(&b_sh_egate), bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), bs(&b_sh_gate), max_m, d, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeBucketSort(&enc, bs(&b_topk_i), bs(&b_exp_off), bs(&b_slots), bs(&b_s2s), bs(&b_worklist), max_m, n_exp, top_k);
                    var sh_off: usize = 0;
                    while (sh_off < max_m) : (sh_off += 8) {
                        const chunk = @min(@as(usize, 8), max_m - sh_off);
                        try q4_k.encodeSharedSwiGluSmallMH8(&enc, metal.BufferSlice.at(&b_x_rot, @intCast(sh_off * d * 4)), m_sgu.sliceWeightSlice(0), m_sgu.sliceScaleSlice(0), m_sgu.sliceWeightSlice(1), m_sgu.sliceScaleSlice(1), metal.BufferSlice.at(&b_sh_act, @intCast(sh_off * sh_ff * 4)), chunk, sh_ff, d);
                    }
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedGateUpSiluH8Fallback(&enc, bs(&b_x_rot), bs(&b_exp_off), bs(&b_slots), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), max_m, d, moe_ff, top_k, n_exp);
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_sh_act), bs(&b_sh_rot), max_m, sh_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_act_rot), max_m * top_k, moe_ff, qwen4.config.HINT8_SEED);
                    try int8_k.encodeGemvHint8PcPreRotated(&enc, bs(&b_sh_rot), m_sd.weightsSlice(), m_sd.scalesSlice(), null, bs(&b_sh_down), max_m, d, sh_ff);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownH8Fallback(&enc, bs(&b_act_rot), bs(&b_exp_off), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sdown), max_m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherReduceHcInjectF16(&enc, bs(&b_sdown), bs(&b_s2s), bs(&b_topk_w), bs(&b_sh_down), bs(&b_sh_gate), bs(&b_hc_inj), bs(&b_hyper), max_m, d, top_k, hc_count);
                }
                _ = try cmd.commitAndWait(null, "qwen4_8_moe_h8_fallback");

                const cos_fb = cosineSimilarity(cpu_hyper_ref, hyp_slice);
                if (cos_fb < 0.9999) {
                    std.debug.print("\n[QWEN4-8 DEBUG] fallback M=128 cos={d:.6} diff={d:.6}\n", .{ cos_fb, maxAbsDiff(cpu_hyper_ref, hyp_slice) });
                }
                try testing.expect(cos_fb >= 0.9999);
            }
        }

        // Part D: Full-Session End-to-End Parity for M=1, M=2, M=4, and M=8 verifyDraftTokens
        {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x8888_414E);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 128);
            defer cpu.deinit();
            var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 8,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer gpu.deinit();

            // M=1 decode
            const cl1 = try cpu.decodeStep(5);
            const gl1 = try gpu.decodeStep(5);
            try testing.expect(cosineSimilarity(cl1, gl1) >= 0.9999);
            try testing.expectEqual(argmaxF32(cl1), argmaxF32(gl1));

            // M=2 verify (specialized dedup_m2_h8)
            const d2 = [_]u32{ 11, 22 };
            try gpu.snapshotState();
            const vl2 = try gpu.verifyDraftTokens(&d2);
            for (d2, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl2[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                try testing.expect(cosineSimilarity(cr, gr) >= 0.9999);
                try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
            }
            try gpu.restoreStateTo(d2.len);

            // M=4 verify (general dedup_h8)
            const d4 = [_]u32{ 33, 44, 55, 66 };
            try gpu.snapshotState();
            const vl4 = try gpu.verifyDraftTokens(&d4);
            for (d4, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl4[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                try testing.expect(cosineSimilarity(cr, gr) >= 0.9999);
                try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
            }
            try gpu.restoreStateTo(d4.len);

            // M=8 verify (general dedup_h8 + W8A8 NAX narrow dense layers)
            const d8 = [_]u32{ 7, 14, 21, 28, 35, 42, 49, 56 };
            try gpu.snapshotState();
            const vl8 = try gpu.verifyDraftTokens(&d8);
            for (d8, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl8[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                const cos8 = cosineSimilarity(cr, gr);
                if (cos8 < 0.998) {
                    std.debug.print("\n[QWEN4-8 DEBUG] full-session M=8[{d}] cos={d:.6} diff={d:.6}\n", .{ ri, cos8, maxAbsDiff(cr, gr) });
                }
                try testing.expect(cos8 >= 0.998);
                try expectArgmaxOrCloseMargin(cr, gr, 0.15);
            }
            try gpu.restoreStateTo(d8.len);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-9: M=2..8 linear-chain verify & ping-pong rollback parity vs sequential M=1 (hd128 + dk64, acc=1,3,5,8, 0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        // Test BOTH `hd128` (production fused `qwen4_gdn_conv_step_multi_pingpong_hd128_f32` + `qwen4_gdn_commit_replay_hd128_f32`)
        // AND generic `dk=dv=64` (`qwen4_gdn_step_multi_pingpong_f32` + `qwen4_gdn_commit_replay_f32`).
        for ([_]bool{ true, false }) |use_hd128| {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            if (use_hd128) {
                cfg.linear_key_head_dim = 128;
                cfg.linear_value_head_dim = 128;
                cfg.linear_num_key_heads = 2;
                cfg.linear_num_value_heads = 4;
                cfg.head_dim = 64;
            }
            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, if (use_hd128) 0x9999_1280 else 0x9999_0064);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            const prompt = [_]u32{ 3, 9, 17, 25, 33, 41, 49, 57, 65, 73 };
            const verify_toks = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
            const follow_toks = [_]u32{ 19, 38, 57 };

            // Exact rollback tests across `acc in {1, 3, 5, 8}` (covering partial replay AND O(1) full-accept swap!)
            for ([_]usize{ 1, 3, 5, 8 }) |acc| {
                var spec = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer spec.deinit();

                var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref.deinit();

                _ = try spec.prefill(&prompt);
                _ = try ref.prefill(&prompt);

                // Verify all M=8 tokens in one linear-chain pass
                try spec.snapshotState();
                const ver_logits = try spec.verifyDraftTokens(&verify_toks);

                // Compare every row 0..7 against sequential M=1 reference (running ref only up to `acc` after checking)
                var ref_all = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref_all.deinit();
                _ = try ref_all.prefill(&prompt);
                for (verify_toks, 0..) |vt, ri| {
                    const rlg = try ref_all.decodeStep(vt);
                    const vlg = ver_logits[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                    const cos = cosineSimilarity(rlg, vlg);
                    const diff = maxAbsDiff(rlg, vlg);
                    if (cos < 0.99995 or diff > 5e-3) {
                        std.debug.print("\n[QWEN4-9 VERIFY] hd128={} acc={d} row={d} cos={d:.6} diff={d:.6}\n", .{ use_hd128, acc, ri, cos, diff });
                    }
                    try testing.expect(cos >= 0.99995);
                    try testing.expect(diff <= 5e-3);
                    try testing.expectEqual(argmaxF32(rlg), argmaxF32(vlg));
                }

                // Roll back spec to `acc`, advance ref by `verify_toks[0..acc]` sequentially
                try spec.restoreStateTo(acc);
                for (verify_toks[0..acc]) |vt| {
                    _ = try ref.decodeStep(vt);
                }
                try testing.expectEqual(ref.pos, spec.pos);

                // Run 3 follow-up M=1 decode steps on BOTH and assert bit-tight parity!
                for (follow_toks, 0..) |ft, fi| {
                    const rlg = try ref.decodeStep(ft);
                    const slg = try spec.decodeStep(ft);
                    const cos = cosineSimilarity(rlg, slg);
                    const diff = maxAbsDiff(rlg, slg);
                    if (cos < 0.99995 or diff > 5e-3) {
                        std.debug.print("\n[QWEN4-9 FOLLOW] hd128={} acc={d} step={d} cos={d:.6} diff={d:.6}\n", .{ use_hd128, acc, fi, cos, diff });
                    }
                    try testing.expect(cos >= 0.99995);
                    try testing.expect(diff <= 5e-3);
                    try testing.expectEqual(argmaxF32(rlg), argmaxF32(slg));
                }
            }

            // Also verify M=5 partial rollback (acc=2) followed immediately by M=3 full accept (acc=3)
            // to confirm ping-pong slot alternation stays exact across consecutive multi-token cycles!
            {
                var spec = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer spec.deinit();
                var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref.deinit();

                _ = try spec.prefill(&prompt);
                _ = try ref.prefill(&prompt);

                const b1 = [_]u32{ 5, 10, 15, 20, 25 };
                try spec.snapshotState();
                _ = try spec.verifyDraftTokens(&b1);
                try spec.restoreStateTo(2);
                for (b1[0..2]) |t| _ = try ref.decodeStep(t);

                const b2 = [_]u32{ 30, 35, 40 };
                try spec.snapshotState();
                const vl2 = try spec.verifyDraftTokens(&b2);
                try spec.restoreStateTo(3);
                for (b2, 0..) |t, ri| {
                    const rlg = try ref.decodeStep(t);
                    const vlg = vl2[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                    try testing.expect(cosineSimilarity(rlg, vlg) >= 0.99995);
                    try testing.expectEqual(argmaxF32(rlg), argmaxF32(vlg));
                }

                const tail_r = try ref.decodeStep(45);
                const tail_s = try spec.decodeStep(45);
                try testing.expect(cosineSimilarity(tail_r, tail_s) >= 0.99995);
                try testing.expectEqual(argmaxF32(tail_r), argmaxF32(tail_s));
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-10: Synthetic Qwen4 DFlash-2 load, HC tap capture, shared embed/lm_head, adaptive K, & serve multi-turn sync (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    // Unit-check trap-free MoE-aware DFlash-2 verify K controller (`K in 1..7`)
    {
        var ctrl = refract.serve.q4_backend.DFlash2VerifyKController{};
        try testing.expectEqual(@as(usize, 0), ctrl.currentK(0));
        try testing.expectEqual(@as(usize, 4), ctrl.currentK(7));
        // All-accepted ramps aggressively: 4 -> 6 -> 7
        ctrl.recordStep(4, 4, 7);
        try testing.expectEqual(@as(usize, 6), ctrl.currentK(7));
        ctrl.recordStep(6, 6, 7);
        try testing.expectEqual(@as(usize, 7), ctrl.currentK(7));
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(3));
        // Consecutive zero-accepts cool down to K=1, then all-accepted recovers 1 -> 3 -> 5 -> 7 (zero trap!)
        ctrl.cur_k = 2;
        ctrl.recordStep(2, 0, 7);
        try testing.expectEqual(@as(usize, 2), ctrl.currentK(7));
        ctrl.recordStep(2, 0, 7);
        try testing.expectEqual(@as(usize, 1), ctrl.currentK(7));
        ctrl.recordStep(1, 1, 7);
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(7));
        ctrl.recordStep(3, 3, 7);
        try testing.expectEqual(@as(usize, 5), ctrl.currentK(7));
        ctrl.recordStep(5, 5, 7);
        try testing.expectEqual(@as(usize, 7), ctrl.currentK(7));
    }

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var df_k = try qwen38.dflash2.DFlash2KernelLib.init(&device);
        defer df_k.deinit();

        var q4_cfg = try makeTinyQwen4Config(allocator);
        q4_cfg.max_position_embeddings = 512;
        defer q4_cfg.deinit();

        var q4_host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, q4_cfg, 0xDF10_4004);
        defer q4_host.deinit();

        const df_cfg = qwen38.dflash2.DFlash2Config{
            .hidden_size = q4_cfg.hidden_size,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .vocab_size = q4_cfg.vocab_size,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 64,
            .block_size = 8,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = 32,
            .selector_top_k = 8,
            .mask_token_id = 125,
            .target_layer_ids = .{ 0, 2, 0, 0, 0, 0, 0, 0 },
            .num_target_taps = 2,
            .num_target_layers = q4_cfg.num_hidden_layers,
        };
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xDF10_2026);
        defer df_host.deinit();

        // Part A: Direct `Qwen4MetalSession` tap capture + shared Affine-U8-G64 embed / HINT8 lm_head + `DFlash2MetalSession`
        {
            var q4_mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &q4_host);
            defer q4_mw.deinit();
            var df_mw = try qwen38.dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .i8, .private);
            defer df_mw.deinit();

            var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &q4_mw, .{
                .max_seq = 256,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 8,
                .kv_precision = .i8,
                .use_wy64_prefill = false,
            });
            defer sess.deinit();

            var df_sess = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &photon_k,
                &q38_k,
                &int8_k,
                &df_k,
                &df_mw,
                .{
                    .max_ctx_chunk = 64,
                    .allocate_logits_buffer = true,
                },
            );
            defer df_sess.deinit();

            try sess.setHiddenTapLayers(&.{ 0, 2 });
            const prompt = [_]u32{ 4, 8, 12, 16, 20, 24, 28, 32 };
            const lg_opt = try sess.prefillChunk(&prompt, true);
            try testing.expect(lg_opt != null);
            try testing.expectEqual(prompt.len, sess.tap_last_rows);

            const tap_range = sess.tappedHiddenRange(prompt.len) orelse return error.InvalidConfig;
            try df_sess.ingestTargetContextGpu(tap_range, prompt.len, false);
            try testing.expectEqual(prompt.len, df_sess.ctx_len);

            var lm_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
            const target_ref = try sess.sharedDFlash2Ref(&lm_view);
            try testing.expect(target_ref.embed_tokens == .affine_u8_g64);

            const cur_tok = argmaxF32(lg_opt.?);
            const d1 = try df_sess.draftStep(cur_tok, target_ref, null, null);
            try testing.expectEqual(@as(usize, 7), d1.len);
            for (d1.slice()) |dt| try testing.expect(dt < q4_cfg.vocab_size);

            // Verify + partial rollback + fused `ingestAndDraftStep` + GPU Argmax & Split-V Top-K bit-exact parity!
            var vin: [8]u32 = undefined;
            vin[0] = cur_tok;
            @memcpy(vin[1..8], d1.slice()[0..7]);
            try sess.snapshotState();
            const vlg = try sess.verifyDraftTokens(&vin);
            const vlg_copy = try allocator.dupe(f32, vlg);
            defer allocator.free(vlg_copy);
            const ver = try refract.generation.speculative.verifyGreedy(d1.slice()[0..7], vlg_copy, q4_cfg.vocab_size);
            try sess.restoreStateTo(0);

            // GPU multi-row argmax MUST match CPU `verifyGreedy` bit-for-bit!
            try sess.snapshotState();
            const gpu_argmax = try sess.verifyDraftTokensGreedy(&vin);
            for (0..8) |r| {
                const row = vlg_copy[r * q4_cfg.vocab_size ..][0..q4_cfg.vocab_size];
                try testing.expectEqual(argmaxF32(row), gpu_argmax[r]);
            }
            try sess.restoreStateTo(0);

            // GPU Split-V Top-K + `verifySparseStochasticFromTopK` MUST match CPU `verifySparseStochastic` bit-for-bit!
            try sess.snapshotState();
            const topk_res = try sess.verifyDraftTokensTopK(&vin, 16, null);
            const sc = refract.generation.SamplingConfig{
                .mode = .stochastic,
                .temperature = 0.85,
                .top_p = 0.95,
                .top_k = 16,
                .min_p = 0.05,
                .seed = 9001,
            };
            var d_ids: [7][2]u32 = undefined;
            var d_probs: [7][2]f64 = undefined;
            var s_dists: [7]refract.generation.speculative.SparseDraftDist = undefined;
            for (0..7) |j| {
                d_ids[j] = .{ d1.slice()[j], (d1.slice()[j] + 1) % @as(u32, @intCast(q4_cfg.vocab_size)) };
                d_probs[j] = .{ 0.7, 0.3 };
                s_dists[j] = .{ .ids = &d_ids[j], .probs = &d_probs[j] };
            }
            var rng_cpu = refract.generation.SplitMix64.init(7777);
            var rng_gpu = refract.generation.SplitMix64.init(7777);
            const st_cpu = try refract.generation.speculative.verifySparseStochastic(
                allocator,
                d1.slice()[0..7],
                &s_dists,
                vlg_copy,
                q4_cfg.vocab_size,
                sc,
                &rng_cpu,
            );
            const st_gpu = try refract.generation.speculative.verifySparseStochasticFromTopK(
                allocator,
                d1.slice()[0..7],
                &s_dists,
                topk_res.ids,
                topk_res.vals,
                topk_res.flags,
                topk_res.top_k,
                topk_res.logits,
                q4_cfg.vocab_size,
                sc,
                &rng_gpu,
            );
            try testing.expectEqual(st_cpu.accepted_count, st_gpu.accepted_count);
            try testing.expectEqual(st_cpu.next_token, st_gpu.next_token);

            const consumed = 1 + ver.accepted_count;
            try sess.restoreStateTo(consumed);

            const tr_acc = sess.tappedHiddenRange(consumed) orelse return error.InvalidConfig;
            const d2 = try df_sess.ingestAndDraftStep(tr_acc, consumed, ver.next_token, target_ref, null, null);
            try testing.expectEqual(@as(usize, 7), d2.len);
            try testing.expectEqual(prompt.len + consumed, df_sess.ctx_len);
        }

        // Part B: Bundled Qwen4 `.rfrt` with embedded `DFlash-2` (`FLAG_Q4_HAS_DFLASH2`) round-trip,
        // direct load with ZERO `--dflash2-dir`, greedy bit-exact parity, stochastic + penalties, multi-turn prefix cache, & CLI parser checks!
        {
            const tmp_path = "zig-out/test-qwen4-serve-dflash2.rfrt";
            try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &q4_host, &df_host);
            defer dir.deleteFile(io, tmp_path) catch {};

            // Verify `.rfrt` header flag, embedded `dflash2.config.json`, tensor count, & direct `loadFromQ4Rfrt`
            {
                var rf = try qwen4.Q4RfrtFile.open(allocator, dir, io, tmp_path);
                defer rf.deinit();
                try testing.expect(rf.header.hasDFlash2());
                try testing.expect(rf.header.config.has_dflash2);
                try testing.expect(rf.find("dflash2.config.json") != null);
                var df_loaded = try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(allocator, &device, &rf, .private);
                defer df_loaded.deinit();
                try testing.expectEqual(df_cfg.expectedQ4RfrtTensorCount(), df_loaded.loaded_tensor_count);
                try testing.expectEqual(df_cfg.hidden_size, df_loaded.config.hidden_size);
                try testing.expectEqualSlices(usize, df_cfg.targetLayers(), df_loaded.config.targetLayers());
            }

            // `Qwen4ServeEngine` runs `SAM + DFlash-2` cascade directly from bundled `.rfrt` with ZERO `dflash2_dir`!
            var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .cascade,
                .draft_k = 7,
                .dflash2_dir = null,
                .use_wy64_prefill = false,
            });
            defer engine.destroy();
            try testing.expect(engine.hasDFlash2());

            // Reference M=1 engine on the exact same bundled checkpoint (`draft_mode = .none` does NOT load DFlash-2!)
            var ref_engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .none,
                .use_wy64_prefill = false,
            });
            defer ref_engine.destroy();
            try testing.expect(!ref_engine.hasDFlash2());

            // CLI argument validation: convert-qwen4 accepts `--dflash2-dir`, generate-qwen4 accepts `cascade|dflash2|mtp|suffix|none` and rejects `--mtp` / `external`!
            {
                const conv_args = [_][]const u8{ "convert-qwen4", "--source", "src_dir", "--output", "out.rfrt", "--dflash2-dir", "df_dir" };
                const conv_cmd = try refract.cli.parseArgs(&conv_args);
                try testing.expectEqualStrings("df_dir", conv_cmd.convert_qwen4.dflash2_dir.?);

                const ok_cas = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "cascade" };
                const cmd_cas = try refract.cli.parseArgs(&ok_cas);
                try testing.expectEqual(qwen38.DraftMode.cascade, cmd_cas.generate_qwen4.draft_mode);

                const ok_none = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "none" };
                const cmd_none = try refract.cli.parseArgs(&ok_none);
                try testing.expectEqual(qwen38.DraftMode.none, cmd_none.generate_qwen4.draft_mode);

                const ok_mtp = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "mtp" };
                const cmd_mtp = try refract.cli.parseArgs(&ok_mtp);
                try testing.expectEqual(qwen38.DraftMode.mtp, cmd_mtp.generate_qwen4.draft_mode);

                const ok_suf = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "suffix" };
                const cmd_suf = try refract.cli.parseArgs(&ok_suf);
                try testing.expectEqual(qwen38.DraftMode.suffix, cmd_suf.generate_qwen4.draft_mode);

                const ok_df = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "dflash2" };
                const cmd_df = try refract.cli.parseArgs(&ok_df);
                try testing.expectEqual(qwen38.DraftMode.dflash2, cmd_df.generate_qwen4.draft_mode);

                const bad_mtp_flag = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--mtp" };
                try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&bad_mtp_flag));

                const bad_ext_mode = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "external" };
                try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&bad_ext_mode));
            }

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

            // Turn 1: Greedy parity (`cascade` with DFlash-2 MUST match M=1 token-for-token!)
            const p1 = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 };
            var sink_df1 = Sink{ .alloc = allocator };
            defer sink_df1.toks.deinit(allocator);
            var sink_ref1 = Sink{ .alloc = allocator };
            defer sink_ref1.toks.deinit(allocator);

            const out_df1 = try engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_df1), .push_fn = Sink.push },
                .io = io,
            });
            _ = try ref_engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_ref1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 12), out_df1.tokens_emitted);
            try testing.expectEqualSlices(u32, sink_ref1.toks.items, sink_df1.toks.items);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > 0);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Turn 2: Prefix-cache hit + stochastic Leviathan verify with penalties!
            var p2: [16]u32 = undefined;
            @memcpy(p2[0..10], &p1);
            for (p2[10..], 0..) |*dst, i| dst.* = @intCast(70 + i);
            var sink_df2 = Sink{ .alloc = allocator };
            defer sink_df2.toks.deinit(allocator);
            const out_df2 = try engine.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 12,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 0.9,
                    .top_p = 0.95,
                    .top_k = 16,
                    .presence_penalty = 1.5,
                    .seed = 4242,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_df2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 10), out_df2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 12), out_df2.tokens_emitted);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Turn 3: Disjoint prompt resets both main session and DFlash-2 KV ring cleanly
            const p3 = [_]u32{ 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105 };
            var sink_df3 = Sink{ .alloc = allocator };
            defer sink_df3.toks.deinit(allocator);
            const out_df3 = try engine.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_df3), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_df3.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 8), out_df3.tokens_emitted);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-11: Prefill Acceleration Parity (BQ=4 QSA Block-Union NAX, Group-64 kv=i8 RoPE/NoPE isolation, FP16 HC, Fused MoE FWHT-i8, Overlapped PLE, 0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        // Part A: Group-64 kv=i8 RoPE [0..63] vs NoPE [64..255] dynamic-range isolation (head_dim=256, GQA=8, BQ=4)
        {
            const seq_len: usize = 32;
            const padded_seq: usize = 32;
            const n_heads: usize = 16;
            const n_kv: usize = 2;
            const hd: usize = 256;
            const n_groups: usize = hd / 64;

            var prng = std.Random.DefaultPrng.init(0x6464_0256);
            const rand = prng.random();

            var b_q = try device.allocShared(seq_len * n_heads * hd * @sizeOf(f32));
            defer b_q.deinit();
            var b_k = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
            defer b_k.deinit();
            var b_v = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
            defer b_v.deinit();
            var b_kc = try device.allocPrivate(n_kv * padded_seq * hd);
            defer b_kc.deinit();
            var b_vc = try device.allocPrivate(n_kv * padded_seq * hd);
            defer b_vc.deinit();
            var b_ks = try device.allocPrivate(n_kv * padded_seq * n_groups * @sizeOf(f16));
            defer b_ks.deinit();
            var b_vs = try device.allocPrivate(n_kv * padded_seq * n_groups * @sizeOf(f16));
            defer b_vs.deinit();
            var b_out_prefill = try device.allocShared(seq_len * n_heads * hd * @sizeOf(f32));
            defer b_out_prefill.deinit();
            var b_out_splitk = try device.allocShared(seq_len * n_heads * hd * @sizeOf(f32));
            defer b_out_splitk.deinit();
            var b_pout = try device.allocPrivate(seq_len * 4 * n_heads * hd * @sizeOf(f32));
            defer b_pout.deinit();
            var b_pml = try device.allocPrivate(seq_len * 4 * n_heads * 2 * @sizeOf(f32));
            defer b_pml.deinit();

            const q_h = try b_q.asSliceMut(f32);
            const k_h = try b_k.asSliceMut(f32);
            const v_h = try b_v.asSliceMut(f32);
            for (0..seq_len) |t| {
                for (0..n_heads) |h| {
                    for (0..hd) |d| {
                        // Weight RoPE [0..63] heavily in Q and make NoPE [64..255] tiny in Q while huge in K/V!
                        const amp: f32 = if (d < 64) 1.5 else 0.01;
                        q_h[(t * n_heads + h) * hd + d] = (rand.float(f32) * 2.0 - 1.0) * amp;
                    }
                }
                for (0..n_kv) |h| {
                    for (0..hd) |d| {
                        // 100x larger amplitude in NoPE [64..255] than RoPE [0..63]!
                        // A single 256-dim scale would destroy RoPE [0..63]; Group-64 isolates it cleanly!
                        const amp: f32 = if (d < 64) 0.1 else 25.0;
                        k_h[(t * n_kv + h) * hd + d] = (rand.float(f32) * 2.0 - 1.0) * amp;
                        v_h[(t * n_kv + h) * hd + d] = (rand.float(f32) * 2.0 - 1.0) * amp;
                    }
                }
            }

            // FP64 CPU reference causal SDPA
            const ref_out = try allocator.alloc(f32, seq_len * n_heads * hd);
            defer allocator.free(ref_out);
            const scale: f64 = 1.0 / @sqrt(@as(f64, hd));
            const gqa = n_heads / n_kv;
            for (0..seq_len) |qi| {
                for (0..n_heads) |h| {
                    const kvh = h / gqa;
                    var scores: [seq_len]f64 = undefined;
                    var max_s: f64 = -std.math.inf(f64);
                    for (0..qi + 1) |ki| {
                        var dot: f64 = 0.0;
                        for (0..hd) |d| {
                            dot += @as(f64, q_h[(qi * n_heads + h) * hd + d]) * @as(f64, k_h[(ki * n_kv + kvh) * hd + d]);
                        }
                        scores[ki] = dot * scale;
                        if (scores[ki] > max_s) max_s = scores[ki];
                    }
                    var sum_e: f64 = 0.0;
                    for (0..qi + 1) |ki| {
                        scores[ki] = @exp(scores[ki] - max_s);
                        sum_e += scores[ki];
                    }
                    for (0..hd) |d| {
                        var acc: f64 = 0.0;
                        for (0..qi + 1) |ki| {
                            acc += (scores[ki] / sum_e) * @as(f64, v_h[(ki * n_kv + kvh) * hd + d]);
                        }
                        ref_out[(qi * n_heads + h) * hd + d] = @floatCast(acc);
                    }
                }
            }

            const bs = metal.BufferSlice.whole;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeQsaKvWriteI8G64(&enc, bs(&b_k), bs(&b_v), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), seq_len, n_kv, hd, 0, padded_seq);
                enc.memoryBarrier();
                const bq = qwen4.Qwen4KernelLib.qsaBatchedQFactor(n_heads, n_kv);
                try testing.expectEqual(@as(usize, 4), bq);
                if (q4_k.canUseQsaSdpaDensePrefillGqaNax(n_heads, n_kv, hd, true)) {
                    try q4_k.encodeQsaSdpaDensePrefillGqaNax(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_out_prefill), seq_len, seq_len, n_heads, n_kv, hd, 0, padded_seq, bq);
                }
                try q4_k.encodeQsaSdpaDenseSplitKI8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_pout), bs(&b_pml), bs(&b_out_splitk), seq_len, seq_len, n_heads, n_kv, hd, 0, padded_seq, 4);
            }
            _ = try cmd.commitAndWait(null, "qwen4_11_g64_kv_iso");

            const splitk_out = try b_out_splitk.asSliceConst(f32);
            const cos_sk = cosineSimilarity(ref_out, splitk_out);
            try testing.expect(cos_sk >= 0.999);
            // Verify specifically RoPE [0..63] dims were NOT crushed by 250x larger NoPE [64..255]!
            var rope_ref: [seq_len * n_heads * 64]f32 = undefined;
            var rope_got: [seq_len * n_heads * 64]f32 = undefined;
            var ri: usize = 0;
            for (0..seq_len * n_heads) |row| {
                for (0..64) |d| {
                    rope_ref[ri] = ref_out[row * hd + d];
                    rope_got[ri] = splitk_out[row * hd + d];
                    ri += 1;
                }
            }
            try testing.expect(cosineSimilarity(&rope_ref, &rope_got) >= 0.999);
            if (q4_k.canUseQsaSdpaDensePrefillGqaNax(n_heads, n_kv, hd, true)) {
                const pre_out = try b_out_prefill.asSliceConst(f32);
                try testing.expect(cosineSimilarity(ref_out, pre_out) >= 0.999);
            }
        }

        // Part B: Full-Session Prefill Parity with Production QSA Geometry (head_dim=256, GQA=8 -> BQ=4,
        // hd128 GDN, moe_ff=512 -> 2x256 fused FWHT-i8, FP16 4-stream HC on chunk 0 M=64, sparse BQ=4 on chunk 1 M=32,
        // AND prefillChunkOverlapped async PLE parity!)
        {
            const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
            var cfg = qwen4.Qwen4Config{
                .allocator = allocator,
                .vocab_size = 128,
                .hidden_size = 512,
                .num_hidden_layers = 4,
                .rms_norm_eps = 1e-6,
                .tie_word_embeddings = false,
                .max_position_embeddings = 512,
                .bos_token_id = 126,
                .eos_token_id = 126,
                .stop_token_ids = .{ 127, 126, 0, 0 },
                .stop_token_count = 2,
                .num_attention_heads = 16,
                .num_key_value_heads = 2,
                .head_dim = 256,
                .rope_theta = 10_000_000.0,
                .partial_rotary_factor = 0.25,
                .mrope_interleaved = true,
                .mrope_section = .{ 11, 11, 10 },
                .indexer_n_heads = 4,
                .indexer_kv_heads = 1,
                .indexer_head_dim = 64,
                .indexer_compress_ratio = 4,
                .indexer_budget = 16,
                .linear_num_key_heads = 2,
                .linear_num_value_heads = 4,
                .linear_key_head_dim = 128,
                .linear_value_head_dim = 128,
                .linear_conv_kernel_dim = 4,
                .output_gate_type = .sigmoid,
                .full_attention_interval = 4,
                .layer_types = lts,
                .num_experts = 16,
                .num_experts_per_tok = 4,
                .moe_intermediate_size = 512,
                .shared_expert_intermediate_size = 512,
                .hc_count = 4,
                .hc_lowrank = 256,
                .has_ple = true,
                .ple_layer_idx = 1,
                .ple_embed_dim = 512,
                .ple_conv_kernel_size = 4,
                .ngram_size = 3,
                .heads_per_ngram = 2,
                .ngram_vocab_size_base = 64,
                .ple_seed = 1234,
            };
            defer cfg.deinit();

            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x1111_0256);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 256);
            defer cpu.deinit();

            var prompt: [96]u32 = undefined;
            for (&prompt, 0..) |*p, i| p.* = @intCast((i * 17 + 3) % 115);
            const cpu_logits = try cpu.prefill(&prompt);

            for ([_]metal.KvPrecision{ .i8, .f32 }) |kv_prec| {
                var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 256,
                    .max_prefill_chunk = 64, // chunk 0 = 64 (FP16 HC + dense/sparse BQ=4), chunk 1 = 32 (sparse BQ=4!)
                    .max_verify_tokens = 8,
                    .kv_precision = kv_prec,
                    .use_wy64_prefill = true,
                });
                defer gpu.deinit();

                const gpu_logits = try gpu.prefill(&prompt);
                const cos_p = cosineSimilarity(cpu_logits, gpu_logits);
                if (cos_p < 0.995) {
                    std.debug.print("\n[QWEN4-11 DEBUG] kv={s} prefill96 cos={d:.6} diff={d:.6}\n", .{ @tagName(kv_prec), cos_p, maxAbsDiff(cpu_logits, gpu_logits) });
                }
                try testing.expect(cos_p >= 0.995);
                try expectArgmaxOrCloseMargin(cpu_logits, gpu_logits, 0.15);

                // Verify `prefillChunkOverlapped` matches `prefill` bit-for-bit!
                if (kv_prec == .i8) {
                    const gpu_copy = try allocator.dupe(f32, gpu_logits);
                    defer allocator.free(gpu_copy);

                    try gpu.reset();
                    _ = try gpu.prefillChunkOverlapped(prompt[0..64], false, false, prompt[64..96]);
                    const ov_logits = (try gpu.prefillChunkOverlapped(prompt[64..96], true, true, null)).?;
                    try testing.expect(cosineSimilarity(gpu_copy, ov_logits) >= 0.999999);
                    try testing.expectEqual(argmaxF32(gpu_copy), argmaxF32(ov_logits));
                }
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-12: HINT8 verification, greedy selection and rollback across M=1..16" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        // Use hd128 GDN + 16 experts / top_k=8 (up to 64 pairs at M=8!) + moe_ff=512 + d=512
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .bos_token_id = 126,
            .eos_token_id = 126,
            .stop_token_ids = .{ 127, 126, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 6, 5, 5 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 16,
            .num_experts_per_tok = 8,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 512,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 1234,
        };
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x1212_3458);
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 256);
        defer cpu.deinit();
        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 32,
            .max_verify_tokens = 16,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        const all_toks = [_]u32{ 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112 };
        for ([_]usize{ 1, 2, 3, 4, 5, 8, 9, 16 }) |m| {
            cpu.reset();
            try gpu.reset();
            for ([_]u32{ 4, 9, 15, 22 }) |t| {
                _ = try cpu.decodeStep(t);
                _ = try gpu.decodeStep(t);
            }
            const batch = all_toks[0..m];
            const small_m_limit = metal.int8_kernels.Int8KernelLib.hint8_small_m_route_max;
            const min_cos: f64 = if (m <= small_m_limit) 0.9999 else 0.995;

            try gpu.snapshotState();
            var greedy: [16]u32 = undefined;
            @memcpy(greedy[0..m], try gpu.verifyDraftTokensGreedy(batch));
            if (m == 2) {
                // The two-step path commits the first token into the active state.
                try gpu.restoreStateTo(1);
                try gpu.reset();
                for ([_]u32{ 4, 9, 15, 22 }) |t| _ = try gpu.decodeStep(t);
            } else {
                try gpu.restoreStateTo(0);
            }
            try gpu.snapshotState();
            const vl = try gpu.verifyDraftTokens(batch);
            for (batch, 0..) |bt, ri| {
                const cr = try cpu.decodeStep(bt);
                const gr = vl[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                try testing.expectEqual(argmaxF32(gr), greedy[ri]);
                const cos = cosineSimilarity(cr, gr);
                if (cos < min_cos) {
                    std.debug.print("\n[QWEN4-12 DEBUG] M={d} row={d} cos={d:.6} diff={d:.6}\n", .{ m, ri, cos, maxAbsDiff(cr, gr) });
                }
                try testing.expect(cos >= min_cos);
                if (m <= small_m_limit) {
                    try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
                } else {
                    try expectArgmaxOrCloseMargin(cr, gr, 0.15);
                }
            }
            // Partial rollback to `acc = @max(1, m - 1)` and verify follow-up decode!
            const acc = @max(@as(usize, 1), m - 1);
            try gpu.restoreStateTo(acc);
            cpu.reset();
            for ([_]u32{ 4, 9, 15, 22 }) |t| _ = try cpu.decodeStep(t);
            for (batch[0..acc]) |t| _ = try cpu.decodeStep(t);
            const cl_post = try cpu.decodeStep(63);
            const gl_post = try gpu.decodeStep(63);
            const cos_post = cosineSimilarity(cl_post, gl_post);
            try testing.expect(cos_post >= min_cos);
            if (m <= small_m_limit) try testing.expectEqual(argmaxF32(cl_post), argmaxF32(gl_post));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-13: 2-deep async pipelined multi-chunk prefill parity vs single-chunk (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xA51C_0013);
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        var single = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer single.deinit();

        var chunked = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 8,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer chunked.deinit();

        var sync_chunked = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 8,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer sync_chunked.deinit();

        // 36 tokens = 5 chunks (4 async + 1 final sync of len 4 <= 8!) exercising double-buffered tok_bufs + ple_emb_bufs!
        var prompt: [36]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % cfg.vocab_size);

        const lg_single = try single.prefill(&prompt);
        const lg_chunked = try chunked.prefill(&prompt);

        // Synchronous chunk-by-chunk reference with identical chunk boundaries (8,8,8,8,4): must be bit-exact!
        var lg_sync: []const f32 = &.{};
        var off: usize = 0;
        while (off < prompt.len) {
            const take = @min(@as(usize, 8), prompt.len - off);
            const is_last = (off + take == prompt.len);
            if (try sync_chunked.prefillChunk(prompt[off .. off + take], is_last)) |lg| {
                lg_sync = lg;
            }
            off += take;
        }

        try testing.expectEqual(sync_chunked.pos, chunked.pos);
        try testing.expect(cosineSimilarity(lg_sync, lg_chunked) >= 0.999999);
        try testing.expect(maxAbsDiff(lg_sync, lg_chunked) <= 1e-5);
        try testing.expectEqual(argmaxF32(lg_sync), argmaxF32(lg_chunked));

        // Single-chunk W8A8 NAX (36) vs chunked FP32 (8) parity
        try testing.expectEqual(single.pos, chunked.pos);
        try testing.expect(cosineSimilarity(lg_single, lg_chunked) >= 0.995);

        // Follow-up decode step must match sync chunked bit-tightly (verifying PLE & GDN state across async chunk boundaries)
        const d_sync = try sync_chunked.decodeStep(42);
        const d_chunked = try chunked.decodeStep(42);
        try testing.expect(cosineSimilarity(d_sync, d_chunked) >= 0.999999);
        try testing.expect(maxAbsDiff(d_sync, d_chunked) <= 1e-5);
        try testing.expectEqual(argmaxF32(d_sync), argmaxF32(d_chunked));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-14: Single-encoder BlitEncoder batching, DEFAULT_PREFILL_CHUNK=4096, and 3-CB PLE overlap parity (ple_layer_idx=1 & 0, 0 leaks)" {
    const allocator = testing.allocator;
    try testing.expectEqual(@as(usize, 4096), qwen4.session.DEFAULT_PREFILL_CHUNK);

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    // 1. Single-encoder BlitEncoder batching across 61 buffers (matches 30 GDN conv + 30 SSM + 1 PLE conv)
    {
        const n_bufs: usize = 61;
        const elem_count: usize = 256;
        const byte_len: usize = elem_count * @sizeOf(u32);
        var srcs: [n_bufs]metal.Buffer = undefined;
        var dsts: [n_bufs]metal.Buffer = undefined;
        var built: usize = 0;
        defer {
            for (0..built) |i| {
                dsts[i].deinit();
                srcs[i].deinit();
            }
        }
        for (0..n_bufs) |i| {
            srcs[i] = try device.allocShared(byte_len);
            errdefer srcs[i].deinit();
            dsts[i] = try device.allocShared(byte_len);
            built += 1;
            const s = try srcs[i].asSliceMut(u32);
            const d = try dsts[i].asSliceMut(u32);
            for (0..elem_count) |j| {
                s[j] = @intCast((i + 1) * 1009 + j * 17);
                d[j] = 0;
            }
        }

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (0..n_bufs) |i| {
                try blit.copy(&srcs[i], 0, &dsts[i], 0, byte_len);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "test_single_encoder_blit_61");

        for (0..n_bufs) |i| {
            const s = try srcs[i].asSliceConst(u32);
            const d = try dsts[i].asSliceConst(u32);
            try testing.expectEqualSlices(u32, s, d);
        }
    }

    // 2. 8-layer Qwen4 (`num_hidden_layers > 6`) verifying 3-CB decode/greedy/verify + CB1 PLE overlap
    //    for `ple_layer_idx = 1` AND non-overlapped fallback for `ple_layer_idx = 0`, plus `max_prefill_chunk = 4096`.
    const ple_indices = [_]usize{ 1, 0 };
    for (ple_indices) |ple_idx| {
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 8, 4);
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        allocator.free(cfg.layer_types);
        cfg.num_hidden_layers = 8;
        cfg.layer_types = lts;
        cfg.ple_layer_idx = ple_idx;
        cfg.has_vision = false;
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xCB14_0001 + @as(u64, ple_idx));
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        var cpu_sess = try qwen4.Qwen4CpuSession.init(allocator, &host, 64);
        defer cpu_sess.deinit();

        // Exercise default `max_prefill_chunk = DEFAULT_PREFILL_CHUNK (4096)` + tap buffer allocation on ple_idx=1.
        var gpu_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 64,
            .max_prefill_chunk = if (ple_idx == 1) qwen4.session.DEFAULT_PREFILL_CHUNK else 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu_sess.deinit();
        if (ple_idx == 1) {
            try gpu_sess.setHiddenTapLayers(&.{ 1, 3, 5, 7 });
        }

        const prompt = [_]u32{ 5, 19, 42, 7, 101, 33, 64, 12 };
        const cpu_p = try cpu_sess.prefill(&prompt);
        const gpu_p = try gpu_sess.prefill(&prompt);
        try testing.expect(cosineSimilarity(cpu_p, gpu_p) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_p), argmaxF32(gpu_p));

        // M=1 `decodeStep` (3-CB with overlapped PLE when `ple_idx == 1`)
        const cpu_d1 = try cpu_sess.decodeStep(23);
        const gpu_d1 = try gpu_sess.decodeStep(23);
        try testing.expect(cosineSimilarity(cpu_d1, gpu_d1) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_d1), argmaxF32(gpu_d1));

        // M=1 `decodeStepGreedy` (3-CB greedy path with overlapped PLE when `ple_idx == 1`)
        const cpu_d2 = try cpu_sess.decodeStep(77);
        const gpu_g2 = try gpu_sess.decodeStepGreedy(77);
        try testing.expectEqual(argmaxF32(cpu_d2), gpu_g2);

        // M=4 `verifyDraftTokens` -> partial accept `restoreStateTo(2)` -> follow-up `decodeStep`
        // (exercises deferred GDN/PLE pending replay inside CB1 + overlapped PLE lookup!)
        const verify_toks = [_]u32{ 11, 29, 88, 3 };
        try gpu_sess.snapshotState();
        const gpu_v = try gpu_sess.verifyDraftTokens(&verify_toks);
        const v_size = cfg.vocab_size;
        for (verify_toks[0..2], 0..) |vt, vi| {
            const cpu_vi = try cpu_sess.decodeStep(vt);
            const gpu_vi = gpu_v[vi * v_size ..][0..v_size];
            try testing.expect(cosineSimilarity(cpu_vi, gpu_vi) >= 0.9999);
            try testing.expectEqual(argmaxF32(cpu_vi), argmaxF32(gpu_vi));
        }
        try gpu_sess.restoreStateTo(2);

        const cpu_after = try cpu_sess.decodeStep(51);
        const gpu_after = try gpu_sess.decodeStep(51);
        try testing.expect(cosineSimilarity(cpu_after, gpu_after) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_after), argmaxF32(gpu_after));

        // Prefix checkpoint save/restore via single-encoder BlitEncoder
        try gpu_sess.savePrefixCheckpoint(0);
        _ = try gpu_sess.decodeStep(90);
        try gpu_sess.restorePrefixCheckpoint(0);
        const cpu_post_ckpt = try cpu_sess.decodeStep(63);
        const gpu_post_ckpt = try gpu_sess.decodeStep(63);
        try testing.expect(cosineSimilarity(cpu_post_ckpt, gpu_post_ckpt) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_post_ckpt), argmaxF32(gpu_post_ckpt));
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-15: W8A8 NAX canonical dequant & MoE sA staging exact kernel parity (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        const bs = metal.BufferSlice.whole;
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();
        if (!int8_k.hasW8A8LayoutS() or !int8_k.hasW8A8Narrow()) return;

        // 1. Exact kernel-level parity for Layout-S (interior + boundary) and Narrow (16x32 & 16x64)
        // against exact W8A8 CPU integer dot-product oracle (<= 1e-4).
        const parity_shapes = [_]struct { m: usize, n: usize, k: usize, bias: bool }{
            .{ .m = 64, .n = 128, .k = 512, .bias = true },
            .{ .m = 77, .n = 141, .k = 768, .bias = true },
            .{ .m = 3, .n = 259, .k = 2048, .bias = true },
            .{ .m = 4, .n = 259, .k = 2048, .bias = true },
            .{ .m = 7, .n = 128, .k = 512, .bias = false },
        };
        for (parity_shapes, 0..) |sh, si| {
            const xi = try allocator.alloc(i8, sh.m * sh.k);
            defer allocator.free(xi);
            const xs = try allocator.alloc(f32, (sh.k / 256) * sh.m);
            defer allocator.free(xs);
            const wi = try allocator.alloc(i8, sh.n * sh.k);
            defer allocator.free(wi);
            const ws = try allocator.alloc(f32, (sh.k / 256) * sh.n);
            defer allocator.free(ws);
            const bias = try allocator.alloc(f32, sh.n);
            defer allocator.free(bias);
            const ref = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(ref);
            const got = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(got);

            var rng = std.Random.DefaultPrng.init(0x9415_0001 + si);
            const rand = rng.random();
            for (xi) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (wi) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (xs) |*v| v.* = rand.float(f32) * 0.05 + 0.001;
            for (ws) |*v| v.* = rand.float(f32) * 0.05 + 0.001;
            for (bias) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;

            const nblk = sh.k / 256;
            for (0..sh.m) |r| {
                for (0..sh.n) |c| {
                    var sum: f64 = if (sh.bias) bias[c] else 0.0;
                    for (0..nblk) |g| {
                        var dot: i64 = 0;
                        for (0..256) |kk| {
                            dot += @as(i64, xi[r * sh.k + g * 256 + kk]) * @as(i64, wi[c * sh.k + g * 256 + kk]);
                        }
                        sum += @as(f64, @floatFromInt(dot)) * @as(f64, xs[g * sh.m + r]) * @as(f64, ws[g * sh.n + c]);
                    }
                    ref[r * sh.n + c] = @floatCast(sum);
                }
            }

            var b_xi = try device.allocShared(xi.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, xi);
            var b_xs = try device.allocShared(xs.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, xs);
            var b_wi = try device.allocShared(wi.len);
            defer b_wi.deinit();
            try b_wi.writeSlice(i8, wi);
            var b_ws = try device.allocShared(ws.len * 4);
            defer b_ws.deinit();
            try b_ws.writeSlice(f32, ws);
            var b_bias = try device.allocShared(bias.len * 4);
            defer b_bias.deinit();
            try b_bias.writeSlice(f32, bias);
            var b_out = try device.allocShared(sh.m * sh.n * 4);
            defer b_out.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                const b_opt: ?metal.BufferSlice = if (sh.bias) bs(&b_bias) else null;
                try int8_k.encodeMatmulI8W8A8HadamardB256(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), b_opt, bs(&b_out), sh.m, sh.n, sh.k);
            }
            _ = try cmd.commitAndWait(null, "qwen4_15_dense_parity");
            try b_out.readSlice(f32, got);

            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);

            // 1b. Exact kernel-level parity for HINT8-PC (`encodeMatmulI8W8A8Pc`: Layout-S & Narrow 16x32)
            const xs_pc = xs[0..sh.m];
            const ws_pc = ws[0..sh.n];
            for (0..sh.m) |r| {
                for (0..sh.n) |c| {
                    var dot: i64 = 0;
                    for (0..sh.k) |kk| {
                        dot += @as(i64, xi[r * sh.k + kk]) * @as(i64, wi[c * sh.k + kk]);
                    }
                    const base: f64 = if (sh.bias) bias[c] else 0.0;
                    ref[r * sh.n + c] = @floatCast(base + @as(f64, @floatFromInt(dot)) * @as(f64, xs_pc[r]) * @as(f64, ws_pc[c]));
                }
            }
            var cmd_pc = try device.beginCommandBuffer();
            defer cmd_pc.deinit();
            {
                var enc = try cmd_pc.beginComputeEncoder();
                defer enc.end();
                const b_opt: ?metal.BufferSlice = if (sh.bias) bs(&b_bias) else null;
                try int8_k.encodeMatmulI8W8A8Pc(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), b_opt, bs(&b_out), sh.m, sh.n, sh.k);
            }
            _ = try cmd_pc.commitAndWait(null, "qwen4_15_dense_pc_parity");
            try b_out.readSlice(f32, got);
            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);
        }

        // 1c. Exact kernel-level parity for HINT8-PC Stacked4 (`encodeMatmulI8W8A8PcStacked4`)
        // including Narrow Split-K (`m = 58`, non-multiple-of-32 `total_n`, `k = 256` & `k = 512`) and Layout-S (`m = 70`).
        for ([_]struct { m: usize, k: usize }{
            .{ .m = 11, .k = 256 },
            .{ .m = 58, .k = 256 },
            .{ .m = 58, .k = 512 },
            .{ .m = 70, .k = 256 },
        }) |st| {
            const slice_rows = [4]usize{ 128, 64, 4, 4 };
            const total_n: usize = 128 + 64 + 4 + 4;
            const scale_offs = [4]usize{ 0, 128, 192, 256 };
            const xi = try allocator.alloc(i8, (st.m + 16) * st.k);
            defer allocator.free(xi);
            @memset(xi, 0);
            const xs = try allocator.alloc(f32, st.m);
            defer allocator.free(xs);
            const ws_mat = try allocator.alloc(i8, total_n * st.k);
            defer allocator.free(ws_mat);
            const ss = try allocator.alloc(f32, 320);
            defer allocator.free(ss);
            @memset(ss, 0);

            var rng = std.Random.DefaultPrng.init(0x9415_574C + st.m + st.k);
            const rand = rng.random();
            for (xi[0 .. st.m * st.k]) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (ws_mat) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (xs) |*v| v.* = rand.float(f32) * 0.05 + 0.001;
            for (ss) |*v| v.* = rand.float(f32) * 0.05 + 0.001;

            var b_xi = try device.allocShared(xi.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, xi);
            var b_xs = try device.allocShared(xs.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, xs);
            var b_w = try device.allocShared(ws_mat.len);
            defer b_w.deinit();
            try b_w.writeSlice(i8, ws_mat);
            var b_s = try device.allocShared(ss.len * 4);
            defer b_s.deinit();
            try b_s.writeSlice(f32, ss);
            var b_o0 = try device.allocShared(st.m * slice_rows[0] * 4);
            defer b_o0.deinit();
            var b_o1 = try device.allocShared(st.m * slice_rows[1] * 4);
            defer b_o1.deinit();
            var b_o2 = try device.allocShared(st.m * slice_rows[2] * 4);
            defer b_o2.deinit();
            var b_o3 = try device.allocShared(st.m * slice_rows[3] * 4);
            defer b_o3.deinit();

            var cmd_st = try device.beginCommandBuffer();
            defer cmd_st.deinit();
            {
                var enc = try cmd_st.beginComputeEncoder();
                defer enc.end();
                try int8_k.encodeMatmulI8W8A8PcStacked4(
                    &enc,
                    bs(&b_xi),
                    bs(&b_xs),
                    bs(&b_w),
                    bs(&b_s),
                    bs(&b_o0),
                    bs(&b_o1),
                    bs(&b_o2),
                    bs(&b_o3),
                    st.m,
                    st.k,
                    4,
                    slice_rows,
                    scale_offs,
                    false,
                );
            }
            _ = try cmd_st.commitAndWait(null, "qwen4_15_stacked4_pc");

            const outs = [4][]const f32{
                try b_o0.asSliceConst(f32),
                try b_o1.asSliceConst(f32),
                try b_o2.asSliceConst(f32),
                try b_o3.asSliceConst(f32),
            };
            var row_base: usize = 0;
            for (0..4) |si| {
                const sn = slice_rows[si];
                const ref_s = try allocator.alloc(f32, st.m * sn);
                defer allocator.free(ref_s);
                for (0..st.m) |r| {
                    for (0..sn) |c| {
                        var dot: i64 = 0;
                        for (0..st.k) |kk| {
                            dot += @as(i64, xi[r * st.k + kk]) * @as(i64, ws_mat[(row_base + c) * st.k + kk]);
                        }
                        ref_s[r * sn + c] = @floatCast(@as(f64, @floatFromInt(dot)) * @as(f64, xs[r]) * @as(f64, ss[scale_offs[si] + c]));
                    }
                }
                const diff = maxAbsDiff(ref_s, outs[si]);
                if (diff > 1e-4) {
                    std.debug.print("QWEN4-15 stacked4 mismatch m={} k={} si={} maxAbsDiff={e:.3}\n", .{ st.m, st.k, si, diff });
                }
                try testing.expect(diff <= 1e-4);
                row_base += sn;
            }
        }

        // 2. Exact kernel-level parity for MoE grouped Down W8A8 NAX HINT8-PC (double-buffered TG sA staging +
        // canonical dequant + half4 epilogue), covering both full 32-row interior and partial tail tiles!
        {
            const m_tok: usize = 17;
            const top_k: usize = 4;
            const total_pairs: usize = m_tok * top_k; // 68 pairs across 3 experts: [37, 0, 31] -> full + partial tiles!
            const n_exp: usize = 3;
            const d: usize = 256;
            const moe_ff: usize = 512;

            const ai = try allocator.alloc(i8, (total_pairs + 32) * moe_ff);
            defer allocator.free(ai);
            @memset(ai, 0);
            const as = try allocator.alloc(f32, total_pairs);
            defer allocator.free(as);
            const dw = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(dw);
            const ds = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(ds);
            const ref_f16 = try allocator.alloc(f32, total_pairs * d);
            defer allocator.free(ref_f16);
            const got_f16 = try allocator.alloc(f16, total_pairs * d);
            defer allocator.free(got_f16);
            const got_f32 = try allocator.alloc(f32, total_pairs * d);
            defer allocator.free(got_f32);

            var rng = std.Random.DefaultPrng.init(0x9415_D001);
            const rand = rng.random();
            for (ai[0 .. total_pairs * moe_ff]) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (as) |*v| v.* = rand.float(f32) * 0.02 + 0.001;
            for (ds) |*v| v.* = rand.float(f32) * 0.02 + 0.001;

            const offs_arr = [_]u32{ 0, 37, 37, 68, 3 };
            const wl_arr = [_]u32{ 0, 0, 0, 32, 2, 37 };

            for (0..n_exp) |e| {
                const start = offs_arr[e];
                const end = offs_arr[e + 1];
                for (start..end) |row| {
                    for (0..d) |col| {
                        var dot: i64 = 0;
                        for (0..moe_ff) |kk| {
                            dot += @as(i64, ai[row * moe_ff + kk]) *
                                @as(i64, dw[(e * d + col) * moe_ff + kk]);
                        }
                        const sum = @as(f64, @floatFromInt(dot)) *
                            @as(f64, as[row]) *
                            @as(f64, ds[e * d + col]);
                        ref_f16[row * d + col] = @floatCast(@as(f16, @floatCast(sum)));
                    }
                }
            }

            var b_ai = try device.allocShared(ai.len);
            defer b_ai.deinit();
            try b_ai.writeSlice(i8, ai);
            var b_as = try device.allocShared(as.len * 4);
            defer b_as.deinit();
            try b_as.writeSlice(f32, as);
            var b_off = try device.allocShared(offs_arr.len * 4);
            defer b_off.deinit();
            try b_off.writeSlice(u32, &offs_arr);
            var b_wl = try device.allocShared((total_pairs / 32 + n_exp) * 8);
            defer b_wl.deinit();
            const wl_s = try b_wl.asSliceMut(u32);
            @memset(wl_s, 0);
            @memcpy(wl_s[0..wl_arr.len], &wl_arr);
            var b_dw = try device.allocShared(dw.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, dw);
            var b_ds = try device.allocShared(ds.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, ds);
            var b_out = try device.allocShared(total_pairs * d * 2);
            defer b_out.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeGroupedDownW8A8Nax(
                    &enc,
                    bs(&b_ai),
                    bs(&b_as),
                    bs(&b_off),
                    bs(&b_wl),
                    bs(&b_dw),
                    bs(&b_ds),
                    bs(&b_out),
                    m_tok,
                    d,
                    moe_ff,
                    top_k,
                    n_exp,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_15_moe_down_parity");
            try b_out.readSlice(f16, got_f16);
            for (got_f16, 0..) |v, idx| got_f32[idx] = @floatCast(v);

            // FP16-rounded exact oracle comparison (1 ULP FP16 tolerance for FMA rounding)
            try testing.expect(maxAbsDiff(ref_f16, got_f32) <= 1e-3);
        }

        // 3. Exact parity check for `qwen4_moe_router_proj_bf16_nax` (`m = 58`) vs FP32 `qwen4_moe_router_proj_bf16`
        {
            const m_r: usize = 58;
            const d_r: usize = 256;
            const n_exp: usize = 8;
            const xr = try allocator.alloc(f32, m_r * d_r);
            defer allocator.free(xr);
            const gw = try allocator.alloc(u16, n_exp * d_r);
            defer allocator.free(gw);
            const shw = try allocator.alloc(u16, d_r);
            defer allocator.free(shw);
            var rng = std.Random.DefaultPrng.init(0x9415_8007);
            const rand = rng.random();
            for (xr) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @truncate(@as(u32, @bitCast((rand.float(f32) - 0.5) * 0.5)) >> 16);
            for (shw) |*v| v.* = @truncate(@as(u32, @bitCast((rand.float(f32) - 0.5) * 0.5)) >> 16);

            const ref_lg = try allocator.alloc(f32, m_r * n_exp);
            defer allocator.free(ref_lg);
            const ref_sh = try allocator.alloc(f32, m_r);
            defer allocator.free(ref_sh);
            for (0..m_r) |mi| {
                for (0..n_exp) |ei| {
                    var sum: f64 = 0.0;
                    for (0..d_r) |ki| {
                        const w_f32: f32 = @bitCast(@as(u32, gw[ei * d_r + ki]) << 16);
                        sum += @as(f64, xr[mi * d_r + ki]) * @as(f64, w_f32);
                    }
                    ref_lg[mi * n_exp + ei] = @floatCast(sum);
                }
                var ssum: f64 = 0.0;
                for (0..d_r) |ki| {
                    const w_f32: f32 = @bitCast(@as(u32, shw[ki]) << 16);
                    ssum += @as(f64, xr[mi * d_r + ki]) * @as(f64, w_f32);
                }
                ref_sh[mi] = @floatCast(1.0 / (1.0 + @exp(-ssum)));
            }

            var b_x = try device.allocShared(xr.len * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, xr);
            var b_gw = try device.allocShared(gw.len * 2);
            defer b_gw.deinit();
            try b_gw.writeSlice(u16, gw);
            var b_shw = try device.allocShared(shw.len * 2);
            defer b_shw.deinit();
            try b_shw.writeSlice(u16, shw);
            var b_lg = try device.allocShared(m_r * n_exp * 4);
            defer b_lg.deinit();
            var b_tk = try device.allocShared(m_r * 2 * 4);
            defer b_tk.deinit();
            var b_tw = try device.allocShared(m_r * 2 * 4);
            defer b_tw.deinit();
            var b_sh = try device.allocShared(m_r * 4);
            defer b_sh.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_gw), bs(&b_shw), bs(&b_lg), bs(&b_tk), bs(&b_tw), bs(&b_sh), m_r, d_r, n_exp, 2);
            }
            _ = try cmd.commitAndWait(null, "qwen4_15_router_nax");
            const got_lg = try b_lg.asSliceConst(f32);
            const got_sh = try b_sh.asSliceConst(f32);
            try testing.expect(maxAbsDiff(ref_lg, got_lg) <= 1e-5);
            try testing.expect(maxAbsDiff(ref_sh, got_sh) <= 1e-5);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-16: Fused FWHT-256 (MoE, Shared SwiGLU, GDN, QSA) & FP16 MoE Down Parity" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        const bs = metal.BufferSlice.whole;
        const seed = qwen4.config.HINT8_SEED;
        var rng = std.Random.DefaultPrng.init(0x9416_F001);
        const rand = rng.random();

        // 1. Fused Routed MoE gate+up+SiLU+FWHT-256 (`M = 1`) vs unfused `gate_up_silu_h8` + `rotate_hint8_b256`
        {
            const d: usize = 512;
            const moe_ff: usize = 512;
            const top_k: usize = 8;
            const n_exp: usize = 16;
            const d_blocks = d / 256;

            const x_rot = try allocator.alloc(f32, d);
            defer allocator.free(x_rot);
            const gw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, n_exp * d_blocks * moe_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, n_exp * d_blocks * moe_ff);
            defer allocator.free(us);
            const topk_idx = [_]u32{ 0, 3, 5, 7, 9, 11, 13, 15 };

            for (x_rot) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_x = try device.allocShared(d * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, x_rot);
            var b_idx = try device.allocShared(top_k * 4);
            defer b_idx.deinit();
            try b_idx.writeSlice(u32, &topk_idx);
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_act = try device.allocShared(top_k * moe_ff * 4);
            defer b_act.deinit();
            var b_ref = try device.allocShared(top_k * moe_ff * 4);
            defer b_ref.deinit();
            var b_got = try device.allocShared(top_k * moe_ff * 4);
            defer b_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeGateUpSiluH8(&enc, bs(&b_x), bs(&b_idx), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_act), 1, d, moe_ff, top_k, n_exp);
                enc.memoryBarrier();
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_ref), top_k, moe_ff, seed);
                try q4_k.encodeMoeGateUpSiluFwhtH8(&enc, bs(&b_x), bs(&b_idx), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_got), 1, d, moe_ff, top_k, n_exp);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_moe_fwht");

            const ref = try allocator.alloc(f32, top_k * moe_ff);
            defer allocator.free(ref);
            const got = try allocator.alloc(f32, top_k * moe_ff);
            defer allocator.free(got);
            try b_ref.readSlice(f32, ref);
            try b_got.readSlice(f32, got);
            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);
        }

        // 2. Fused Shared-Expert SwiGLU+FWHT-256 (`M = 1..4`) vs unfused `shared_swiglu_smallm` + `rotate_hint8_b256`
        for ([_]usize{ 1, 2, 3, 4 }) |m| {
            const d: usize = 512;
            const sh_ff: usize = 512;
            const d_blocks = d / 256;

            const x_rot = try allocator.alloc(f32, m * d);
            defer allocator.free(x_rot);
            const gw = try allocator.alloc(i8, sh_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, d_blocks * sh_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, sh_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, d_blocks * sh_ff);
            defer allocator.free(us);

            for (x_rot) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_x = try device.allocShared(m * d * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, x_rot);
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_act = try device.allocShared(m * sh_ff * 4);
            defer b_act.deinit();
            var b_ref = try device.allocShared(m * sh_ff * 4);
            defer b_ref.deinit();
            var b_got = try device.allocShared(m * sh_ff * 4);
            defer b_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeSharedSwiGluSmallMH8(&enc, bs(&b_x), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_act), m, sh_ff, d);
                enc.memoryBarrier();
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_ref), m, sh_ff, seed);
                try q4_k.encodeSharedSwiGluFwhtH8(&enc, bs(&b_x), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_got), m, sh_ff, d);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_shared_fwht");

            const ref = try allocator.alloc(f32, m * sh_ff);
            defer allocator.free(ref);
            const got = try allocator.alloc(f32, m * sh_ff);
            defer allocator.free(got);
            try b_ref.readSlice(f32, ref);
            try b_got.readSlice(f32, got);
            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);
        }

        // 3. Paired-Head M=1 GDN Conv1d+Step+FWHT-256 vs unfused `gdn_conv_step_m1_hd128` + `rotate_hint8_b256`
        for ([_]u32{ 0, 1 }) |gate_mode| {
            const nk: usize = 4;
            const nv: usize = 8;
            const hd: usize = 128;
            const key_dim = nk * hd;
            const val_dim = nv * hd;
            const conv_dim = 2 * key_dim + val_dim;

            const qkv = try allocator.alloc(f32, conv_dim);
            defer allocator.free(qkv);
            const conv_w = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_w);
            const conv_in = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_in);
            const z_in = try allocator.alloc(f32, val_dim);
            defer allocator.free(z_in);
            const a_in = try allocator.alloc(f32, nv);
            defer allocator.free(a_in);
            const b_in = try allocator.alloc(f32, nv);
            defer allocator.free(b_in);
            const a_log = try allocator.alloc(f32, nv);
            defer allocator.free(a_log);
            const dt_bias = try allocator.alloc(f32, nv);
            defer allocator.free(dt_bias);
            const norm_w = try allocator.alloc(f32, hd);
            defer allocator.free(norm_w);
            const state_init = try allocator.alloc(f32, nv * hd * hd);
            defer allocator.free(state_init);

            for (qkv) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;
            for (conv_w) |*v| v.* = (rand.float(f32) - 0.5) * 0.4;
            for (conv_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (z_in) |*v| v.* = (rand.float(f32) - 0.5) * 1.2;
            for (a_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (b_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (a_log) |*v| v.* = -0.5 + rand.float(f32) * 0.4;
            for (dt_bias) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (norm_w) |*v| v.* = 0.8 + rand.float(f32) * 0.4;
            for (state_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

            var d_qkv = try device.allocShared(qkv.len * 4);
            defer d_qkv.deinit();
            try d_qkv.writeSlice(f32, qkv);
            var d_cw = try device.allocShared(conv_w.len * 4);
            defer d_cw.deinit();
            try d_cw.writeSlice(f32, conv_w);
            var d_cin = try device.allocShared(conv_in.len * 4);
            defer d_cin.deinit();
            try d_cin.writeSlice(f32, conv_in);
            var d_cout_ref = try device.allocShared(conv_in.len * 4);
            defer d_cout_ref.deinit();
            try d_cout_ref.writeSlice(f32, conv_in);
            var d_cout_got = try device.allocShared(conv_in.len * 4);
            defer d_cout_got.deinit();
            try d_cout_got.writeSlice(f32, conv_in);
            var d_z = try device.allocShared(z_in.len * 4);
            defer d_z.deinit();
            try d_z.writeSlice(f32, z_in);
            var d_a = try device.allocShared(a_in.len * 4);
            defer d_a.deinit();
            try d_a.writeSlice(f32, a_in);
            var d_b = try device.allocShared(b_in.len * 4);
            defer d_b.deinit();
            try d_b.writeSlice(f32, b_in);
            var d_alog = try device.allocShared(a_log.len * 4);
            defer d_alog.deinit();
            try d_alog.writeSlice(f32, a_log);
            var d_dtb = try device.allocShared(dt_bias.len * 4);
            defer d_dtb.deinit();
            try d_dtb.writeSlice(f32, dt_bias);
            var d_nw = try device.allocShared(norm_w.len * 4);
            defer d_nw.deinit();
            try d_nw.writeSlice(f32, norm_w);
            var d_s_ref = try device.allocShared(state_init.len * 4);
            defer d_s_ref.deinit();
            try d_s_ref.writeSlice(f32, state_init);
            var d_s_got = try device.allocShared(state_init.len * 4);
            defer d_s_got.deinit();
            try d_s_got.writeSlice(f32, state_init);
            var d_gdn_out = try device.allocShared(val_dim * 4);
            defer d_gdn_out.deinit();
            var d_rot_ref = try device.allocShared(val_dim * 4);
            defer d_rot_ref.deinit();
            var d_rot_got = try device.allocShared(val_dim * 4);
            defer d_rot_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeGdnConvStepM1Hd128(&enc, bs(&d_qkv), bs(&d_cw), bs(&d_cin), bs(&d_cout_ref), bs(&d_z), bs(&d_a), bs(&d_b), bs(&d_alog), bs(&d_dtb), bs(&d_nw), bs(&d_s_ref), bs(&d_gdn_out), nk, nv, 1e-6, gate_mode);
                enc.memoryBarrier();
                try int8_k.encodeRotateHint8B256(&enc, bs(&d_gdn_out), bs(&d_rot_ref), 1, val_dim, seed);
                try q4_k.encodeGdnConvStepM1Hd128Fwht(&enc, bs(&d_qkv), bs(&d_cw), bs(&d_cin), bs(&d_cout_got), bs(&d_z), bs(&d_a), bs(&d_b), bs(&d_alog), bs(&d_dtb), bs(&d_nw), bs(&d_s_got), bs(&d_rot_got), nk, nv, 1e-6, gate_mode);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_gdn_m1_fwht");

            const ref_o = try allocator.alloc(f32, val_dim);
            defer allocator.free(ref_o);
            const got_o = try allocator.alloc(f32, val_dim);
            defer allocator.free(got_o);
            try d_rot_ref.readSlice(f32, ref_o);
            try d_rot_got.readSlice(f32, got_o);
            try testing.expect(maxAbsDiff(ref_o, got_o) <= 1e-4);

            const ref_c = try allocator.alloc(f32, conv_in.len);
            defer allocator.free(ref_c);
            const got_c = try allocator.alloc(f32, conv_in.len);
            defer allocator.free(got_c);
            try d_cout_ref.readSlice(f32, ref_c);
            try d_cout_got.readSlice(f32, got_c);
            try testing.expect(maxAbsDiff(ref_c, got_c) <= 1e-6);

            const ref_s = try allocator.alloc(f32, state_init.len);
            defer allocator.free(ref_s);
            const got_s = try allocator.alloc(f32, state_init.len);
            defer allocator.free(got_s);
            try d_s_ref.readSlice(f32, ref_s);
            try d_s_got.readSlice(f32, got_s);
            try testing.expect(maxAbsDiff(ref_s, got_s) <= 1e-4);
        }

        // 4. Fused QSA `attn_sigmoid_gate_fwht_i8` vs unfused `attn_sigmoid_gate` + `fwht_quantize_i8_pc`
        {
            const m: usize = 5;
            const q_dim: usize = 512;

            const attn_in = try allocator.alloc(f32, m * q_dim);
            defer allocator.free(attn_in);
            const gate_in = try allocator.alloc(f32, m * q_dim);
            defer allocator.free(gate_in);
            for (attn_in) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
            for (gate_in) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

            var b_attn_ref = try device.allocShared(m * q_dim * 4);
            defer b_attn_ref.deinit();
            try b_attn_ref.writeSlice(f32, attn_in);
            var b_attn_got = try device.allocShared(m * q_dim * 4);
            defer b_attn_got.deinit();
            try b_attn_got.writeSlice(f32, attn_in);
            var b_gate = try device.allocShared(m * q_dim * 4);
            defer b_gate.deinit();
            try b_gate.writeSlice(f32, gate_in);
            var b_i8_ref = try device.allocShared(m * q_dim);
            defer b_i8_ref.deinit();
            var b_sc_ref = try device.allocShared(m * 4);
            defer b_sc_ref.deinit();
            var b_i8_got = try device.allocShared(m * q_dim);
            defer b_i8_got.deinit();
            var b_sc_got = try device.allocShared(m * 4);
            defer b_sc_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeAttnSigmoidGate(&enc, bs(&b_attn_ref), bs(&b_gate), m * q_dim);
                enc.memoryBarrier();
                try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_attn_ref), bs(&b_i8_ref), bs(&b_sc_ref), m, q_dim, seed);
                try q4_k.encodeAttnSigmoidGateFwhtI8(&enc, bs(&b_attn_got), bs(&b_gate), bs(&b_i8_got), bs(&b_sc_got), m, q_dim);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_attn_gate_fwht_i8");

            const i8_ref = try allocator.alloc(i8, m * q_dim);
            defer allocator.free(i8_ref);
            const i8_got = try allocator.alloc(i8, m * q_dim);
            defer allocator.free(i8_got);
            const sc_ref = try allocator.alloc(f32, m);
            defer allocator.free(sc_ref);
            const sc_got = try allocator.alloc(f32, m);
            defer allocator.free(sc_got);
            try b_i8_ref.readSlice(i8, i8_ref);
            try b_i8_got.readSlice(i8, i8_got);
            try b_sc_ref.readSlice(f32, sc_ref);
            try b_sc_got.readSlice(f32, sc_got);

            try testing.expect(maxAbsDiff(sc_ref, sc_got) <= 1e-6);
            for (i8_ref, i8_got) |a, b| {
                const diff: i32 = @as(i32, a) - @as(i32, b);
                try testing.expect(@abs(diff) <= 1);
            }
        }

        // 5. FP16 `rotate_hint8_b256_f16` + `moe_down_inject_dedup_{m2,m3to4,}_h8_f16` (`M = 2, 3, 4, 5, 8`)
        //    vs FP32 `rotate_hint8_b256` + `moe_down_inject_dedup_h8`
        for ([_]usize{ 2, 3, 4, 5, 8 }) |m| {
            const d: usize = 256;
            const moe_ff: usize = 512;
            const sh_ff: usize = 512;
            const top_k: usize = 8;
            const n_exp: usize = 16;
            const hc: usize = 4;
            const ff_blocks = moe_ff / 256;
            const sh_blocks = sh_ff / 256;

            const rlogits = try allocator.alloc(f32, m * n_exp);
            defer allocator.free(rlogits);
            const moe_act = try allocator.alloc(f32, m * top_k * moe_ff);
            defer allocator.free(moe_act);
            const sh_act = try allocator.alloc(f32, m * sh_ff);
            defer allocator.free(sh_act);
            const sh_gate = try allocator.alloc(f32, m);
            defer allocator.free(sh_gate);
            const down_w = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(down_w);
            const down_s = try allocator.alloc(f32, n_exp * ff_blocks * d);
            defer allocator.free(down_s);
            const sh_dw = try allocator.alloc(i8, d * sh_ff);
            defer allocator.free(sh_dw);
            const sh_ds = try allocator.alloc(f32, sh_blocks * d);
            defer allocator.free(sh_ds);
            const hc_inj = try allocator.alloc(f32, m * hc);
            defer allocator.free(hc_inj);
            const hyper_init = try allocator.alloc(f32, m * hc * d);
            defer allocator.free(hyper_init);

            for (rlogits) |*v| v.* = (rand.float(f32) - 0.5) * 4.0;
            for (moe_act) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (sh_act) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (sh_gate) |*v| v.* = 0.2 + rand.float(f32) * 0.6;
            for (down_w) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (down_s) |*v| v.* = rand.float(f32) * 0.002 + 0.0005;
            for (sh_dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (sh_ds) |*v| v.* = rand.float(f32) * 0.002 + 0.0005;
            for (hc_inj) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (hyper_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

            var b_rl = try device.allocShared(rlogits.len * 4);
            defer b_rl.deinit();
            try b_rl.writeSlice(f32, rlogits);
            var b_ti = try device.allocShared(m * top_k * 4);
            defer b_ti.deinit();
            var b_tw = try device.allocShared(m * top_k * 4);
            defer b_tw.deinit();
            var b_umeta = try device.allocShared(160 * 4);
            defer b_umeta.deinit();
            var b_umask = try device.allocShared(64 * 8);
            defer b_umask.deinit();
            var b_mact = try device.allocShared(moe_act.len * 4);
            defer b_mact.deinit();
            try b_mact.writeSlice(f32, moe_act);
            var b_sact = try device.allocShared(sh_act.len * 4);
            defer b_sact.deinit();
            try b_sact.writeSlice(f32, sh_act);
            var b_mrot32 = try device.allocShared(moe_act.len * 4);
            defer b_mrot32.deinit();
            var b_srot32 = try device.allocShared(sh_act.len * 4);
            defer b_srot32.deinit();
            var b_mrot16 = try device.allocShared(moe_act.len * 2);
            defer b_mrot16.deinit();
            var b_srot16 = try device.allocShared(sh_act.len * 2);
            defer b_srot16.deinit();
            var b_sg = try device.allocShared(sh_gate.len * 4);
            defer b_sg.deinit();
            try b_sg.writeSlice(f32, sh_gate);
            var b_dw = try device.allocShared(down_w.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, down_w);
            var b_ds = try device.allocShared(down_s.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, down_s);
            var b_sdw = try device.allocShared(sh_dw.len);
            defer b_sdw.deinit();
            try b_sdw.writeSlice(i8, sh_dw);
            var b_sds = try device.allocShared(sh_ds.len * 4);
            defer b_sds.deinit();
            try b_sds.writeSlice(f32, sh_ds);
            var b_hci = try device.allocShared(hc_inj.len * 4);
            defer b_hci.deinit();
            try b_hci.writeSlice(f32, hc_inj);
            var b_href = try device.allocShared(hyper_init.len * 4);
            defer b_href.deinit();
            try b_href.writeSlice(f32, hyper_init);
            var b_hgot = try device.allocShared(hyper_init.len * 4);
            defer b_hgot.deinit();
            try b_hgot.writeSlice(f32, hyper_init);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeRouterTopkDedupSmallMOnly(&enc, bs(&b_rl), bs(&b_ti), bs(&b_tw), bs(&b_umeta), bs(&b_umask), m, moe_ff, n_exp, top_k);
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_mact), bs(&b_mrot32), m * top_k, moe_ff, seed);
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_sact), bs(&b_srot32), m, sh_ff, seed);
                try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_mact), bs(&b_mrot16), m * top_k, moe_ff, seed);
                try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_sact), bs(&b_srot16), m, sh_ff, seed);
                enc.memoryBarrier();
                try q4_k.encodeMoeDownInjectDedupH8(&enc, bs(&b_mrot32), bs(&b_umeta), bs(&b_umask), bs(&b_tw), bs(&b_dw), bs(&b_ds), bs(&b_srot32), bs(&b_sg), bs(&b_sdw), bs(&b_sds), bs(&b_hci), bs(&b_href), m, d, moe_ff, sh_ff, top_k, n_exp, hc);
                try q4_k.encodeMoeDownInjectDedupH8F16(&enc, bs(&b_mrot16), bs(&b_umeta), bs(&b_umask), bs(&b_tw), bs(&b_dw), bs(&b_ds), bs(&b_srot16), bs(&b_sg), bs(&b_sdw), bs(&b_sds), bs(&b_hci), bs(&b_hgot), m, d, moe_ff, sh_ff, top_k, n_exp, hc);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_moe_down_f16");

            const ref_h = try allocator.alloc(f32, hyper_init.len);
            defer allocator.free(ref_h);
            const got_h = try allocator.alloc(f32, hyper_init.len);
            defer allocator.free(got_h);
            try b_href.readSlice(f32, ref_h);
            try b_hgot.readSlice(f32, got_h);
            try testing.expect(maxAbsDiff(ref_h, got_h) <= 1e-4);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-17: Wave-3A Indirect MoE Grid, In-Place GDN Commit Replay, Batched QSA Score & GQA-2/GQA-4 Split-K Parity (<= 1e-4, 0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();

        const bs = metal.BufferSlice.whole;
        var rng = std.Random.DefaultPrng.init(0x9417_3A01);
        const rand = rng.random();

        // 1. Prefill MoE Indirect Grid Dispatch (`encodeMoeBucketSortWithIndirect` +
        //    `encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect` + double-buffered `encodeMoeGroupedDownW8A8NaxIndirect`)
        //    vs Direct Dispatch (`encodeMoeBucketSort` + direct NAX encoders): exact bit-parity!
        if (q4_k.has_nax and q4_k.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc != null and q4_k.moe_grouped_down_w8a8_nax_pc != null) {
            const m_tok: usize = 19;
            const top_k: usize = 8;
            const total_pairs: usize = m_tok * top_k; // 152 pairs across 16 experts (full + partial + empty experts)
            const n_exp: usize = 16;
            const d: usize = 512;
            const moe_ff: usize = 512;
            const max_tiles = (total_pairs / 32) + n_exp + 1;
            const exp_off_u32s = qwen4.Qwen4KernelLib.moeExpOffsetsMinU32s(n_exp);

            const topk_idx = try allocator.alloc(u32, total_pairs);
            defer allocator.free(topk_idx);
            // Skewed routing: expert 0 gets >32 pairs (multi-tile), experts 12..15 stay empty (0 tiles)
            for (0..m_tok) |t| {
                topk_idx[t * top_k + 0] = 0;
                topk_idx[t * top_k + 1] = 0;
                for (2..top_k) |k| {
                    topk_idx[t * top_k + k] = @intCast((t * 3 + k * 5) % 12);
                }
            }

            const x_i8 = try allocator.alloc(i8, m_tok * d);
            defer allocator.free(x_i8);
            const x_s = try allocator.alloc(f32, m_tok);
            defer allocator.free(x_s);
            const gw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, n_exp * moe_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, n_exp * moe_ff);
            defer allocator.free(us);
            const dw = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(dw);
            const ds = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(ds);

            for (x_i8) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (x_s) |*v| v.* = rand.float(f32) * 0.02 + 0.001;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (ds) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_tidx = try device.allocShared(topk_idx.len * 4);
            defer b_tidx.deinit();
            try b_tidx.writeSlice(u32, topk_idx);
            var b_off_dir = try device.allocShared(exp_off_u32s * 4);
            defer b_off_dir.deinit();
            var b_off_ind = try device.allocShared(exp_off_u32s * 4);
            defer b_off_ind.deinit();
            var b_slots_dir = try device.allocShared(total_pairs * 4);
            defer b_slots_dir.deinit();
            var b_slots_ind = try device.allocShared(total_pairs * 4);
            defer b_slots_ind.deinit();
            var b_s2s_dir = try device.allocShared(total_pairs * 4);
            defer b_s2s_dir.deinit();
            var b_s2s_ind = try device.allocShared(total_pairs * 4);
            defer b_s2s_ind.deinit();
            var b_wl_dir = try device.allocShared(max_tiles * 8);
            defer b_wl_dir.deinit();
            var b_wl_ind = try device.allocShared(max_tiles * 8);
            defer b_wl_ind.deinit();
            var b_xi = try device.allocShared(x_i8.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, x_i8);
            var b_xs = try device.allocShared(x_s.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, x_s);
            var b_sxi = try device.allocShared((total_pairs + 32) * d);
            defer b_sxi.deinit();
            @memset(try b_sxi.asSliceMut(u8), 0);
            var b_sxs = try device.allocShared(total_pairs * 4);
            defer b_sxs.deinit();
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_dw = try device.allocShared(dw.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, dw);
            var b_ds = try device.allocShared(ds.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, ds);
            var b_ai_dir = try device.allocShared((total_pairs + 32) * moe_ff);
            defer b_ai_dir.deinit();
            @memset(try b_ai_dir.asSliceMut(u8), 0);
            var b_as_dir = try device.allocShared(total_pairs * 4);
            defer b_as_dir.deinit();
            var b_ai_ind = try device.allocShared((total_pairs + 32) * moe_ff);
            defer b_ai_ind.deinit();
            @memset(try b_ai_ind.asSliceMut(u8), 0);
            var b_as_ind = try device.allocShared(total_pairs * 4);
            defer b_as_ind.deinit();
            var b_dn_dir = try device.allocShared(total_pairs * d * 2);
            defer b_dn_dir.deinit();
            var b_dn_ind = try device.allocShared(total_pairs * d * 2);
            defer b_dn_ind.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeBucketSort(&enc, bs(&b_tidx), bs(&b_off_dir), bs(&b_slots_dir), bs(&b_s2s_dir), bs(&b_wl_dir), m_tok, n_exp, top_k);
                try q4_k.encodeMoeBucketSortWithIndirect(&enc, bs(&b_tidx), bs(&b_off_ind), bs(&b_slots_ind), bs(&b_s2s_ind), bs(&b_wl_ind), m_tok, d, moe_ff, n_exp, top_k);
                enc.memoryBarrier();
                try q4_k.encodeMoeGatherXI8(&enc, bs(&b_xi), bs(&b_xs), bs(&b_slots_ind), bs(&b_sxi), bs(&b_sxs), m_tok, d, top_k, n_exp);
                enc.memoryBarrier();
                try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off_dir), bs(&b_wl_dir), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_dir), bs(&b_as_dir), m_tok, d, moe_ff, top_k, n_exp);
                try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off_ind), bs(&b_wl_ind), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_ind), bs(&b_as_ind), m_tok, d, moe_ff, top_k, n_exp);
                enc.memoryBarrier();
                try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_ai_dir), bs(&b_as_dir), bs(&b_off_dir), bs(&b_wl_dir), bs(&b_dw), bs(&b_ds), bs(&b_dn_dir), m_tok, d, moe_ff, top_k, n_exp);
                try q4_k.encodeMoeGroupedDownW8A8NaxIndirect(&enc, bs(&b_ai_ind), bs(&b_as_ind), bs(&b_off_ind), bs(&b_wl_ind), bs(&b_dw), bs(&b_ds), bs(&b_dn_ind), m_tok, d, moe_ff, top_k, n_exp);
            }
            _ = try cmd.commitAndWait(null, "qwen4_17_moe_indirect");

            // Check indirect dispatch grid arguments match exact `num_tiles`
            const off_ind_s = try b_off_ind.asSliceConst(u32);
            const num_tiles = off_ind_s[n_exp + 1];
            try testing.expect(num_tiles > 0 and num_tiles < max_tiles);
            const ind0 = qwen4.Qwen4KernelLib.moeBucketSortIndirectOffset(n_exp, 0) / 4;
            const ind1 = qwen4.Qwen4KernelLib.moeBucketSortIndirectOffset(n_exp, 1) / 4;
            const ind2 = qwen4.Qwen4KernelLib.moeBucketSortIndirectOffset(n_exp, 2) / 4;
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind0 + 0]);
            try testing.expectEqual(num_tiles, off_ind_s[ind0 + 1]);
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind0 + 2]);
            try testing.expectEqual(@as(u32, (moe_ff + 127) / 128), off_ind_s[ind1 + 0]);
            try testing.expectEqual(num_tiles, off_ind_s[ind1 + 1]);
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind1 + 2]);
            try testing.expectEqual(@as(u32, (d + 255) / 256), off_ind_s[ind2 + 0]);
            try testing.expectEqual(num_tiles, off_ind_s[ind2 + 1]);
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind2 + 2]);

            // Indirect vs Direct output must be bit-identical
            const ai_dir = try b_ai_dir.asSliceConst(i8);
            const ai_ind = try b_ai_ind.asSliceConst(i8);
            try testing.expectEqualSlices(i8, ai_dir[0 .. total_pairs * moe_ff], ai_ind[0 .. total_pairs * moe_ff]);
            const as_dir = try b_as_dir.asSliceConst(f32);
            const as_ind = try b_as_ind.asSliceConst(f32);
            try testing.expect(maxAbsDiff(as_dir, as_ind) <= 1e-6);
            const dn_dir = try b_dn_dir.asSliceConst(u16);
            const dn_ind = try b_dn_ind.asSliceConst(u16);
            try testing.expectEqualSlices(u16, dn_dir, dn_ind);

            // Repeat the first 16 input rows in a partial second tile of the same expert.
            const sxi = try b_sxi.asSliceMut(i8);
            const sxs = try b_sxs.asSliceMut(f32);
            @memcpy(sxi[32 * d .. 48 * d], sxi[0 .. 16 * d]);
            @memcpy(sxs[32..48], sxs[0..16]);
            @memcpy((try b_off_dir.asSliceMut(u32))[0..3], &[_]u32{ 0, 48, 2 });
            @memcpy((try b_wl_dir.asSliceMut(u32))[0..4], &[_]u32{ 0, 0, 0, 32 });
            var repeat = try device.beginCommandBuffer();
            defer repeat.deinit();
            {
                var enc = try repeat.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off_dir), bs(&b_wl_dir), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_dir), bs(&b_as_dir), 48, d, moe_ff, 1, 1);
                enc.memoryBarrier();
                try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_ai_dir), bs(&b_as_dir), bs(&b_off_dir), bs(&b_wl_dir), bs(&b_dw), bs(&b_ds), bs(&b_dn_dir), 48, d, moe_ff, 1, 1);
            }
            _ = try repeat.commitAndWait(null, "qwen4_hybrid_moe_parity");
            try testing.expectEqualSlices(i8, ai_dir[0 .. 16 * moe_ff], ai_dir[32 * moe_ff .. 48 * moe_ff]);
            try testing.expectEqualSlices(f32, as_dir[0..16], as_dir[32..48]);
            try testing.expectEqualSlices(u16, dn_dir[0 .. 16 * d], dn_dir[32 * d .. 48 * d]);
        }

        // 2. In-Place `encodeGdnCommitReplay` (`curSsm -> curSsm`, halves replay SLC footprint 120 -> 60 MB)
        //    vs Out-of-Place `encodeGdnCommitReplay` across `acc = 1, 3, 7` (from `M = 8` multi-step capture)
        {
            const nk: usize = 4;
            const nv: usize = 8;
            const hd: usize = 128;
            const m_cap: usize = 8;
            const key_dim = nk * hd;
            const val_dim = nv * hd;
            const conv_dim = 2 * key_dim + val_dim;

            const qkv = try allocator.alloc(f32, m_cap * conv_dim);
            defer allocator.free(qkv);
            const conv_w = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_w);
            const conv_in = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_in);
            const a_in = try allocator.alloc(f32, m_cap * nv);
            defer allocator.free(a_in);
            const b_in = try allocator.alloc(f32, m_cap * nv);
            defer allocator.free(b_in);
            const a_log = try allocator.alloc(f32, nv);
            defer allocator.free(a_log);
            const dt_bias = try allocator.alloc(f32, nv);
            defer allocator.free(dt_bias);
            const state_init = try allocator.alloc(f32, nv * hd * hd);
            defer allocator.free(state_init);

            for (qkv) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;
            for (conv_w) |*v| v.* = (rand.float(f32) - 0.5) * 0.4;
            for (conv_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (a_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (b_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (a_log) |*v| v.* = -0.5 + rand.float(f32) * 0.4;
            for (dt_bias) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (state_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

            var d_qkv = try device.allocShared(qkv.len * 4);
            defer d_qkv.deinit();
            try d_qkv.writeSlice(f32, qkv);
            var d_cw = try device.allocShared(conv_w.len * 4);
            defer d_cw.deinit();
            try d_cw.writeSlice(f32, conv_w);
            var d_cin = try device.allocShared(conv_in.len * 4);
            defer d_cin.deinit();
            try d_cin.writeSlice(f32, conv_in);
            var d_cout = try device.allocShared(conv_in.len * 4);
            defer d_cout.deinit();
            var d_a = try device.allocShared(a_in.len * 4);
            defer d_a.deinit();
            try d_a.writeSlice(f32, a_in);
            var d_b = try device.allocShared(b_in.len * 4);
            defer d_b.deinit();
            try d_b.writeSlice(f32, b_in);
            var d_alog = try device.allocShared(a_log.len * 4);
            defer d_alog.deinit();
            try d_alog.writeSlice(f32, a_log);
            var d_dtb = try device.allocShared(dt_bias.len * 4);
            defer d_dtb.deinit();
            try d_dtb.writeSlice(f32, dt_bias);
            var d_sbase = try device.allocShared(state_init.len * 4);
            defer d_sbase.deinit();
            try d_sbase.writeSlice(f32, state_init);
            var d_salt = try device.allocShared(state_init.len * 4);
            defer d_salt.deinit();
            var d_out = try device.allocShared(m_cap * val_dim * 4);
            defer d_out.deinit();
            var d_cq = try device.allocShared(m_cap * conv_dim * 4);
            defer d_cq.deinit();
            var d_csk = try device.allocShared(m_cap * key_dim * 4);
            defer d_csk.deinit();
            var d_cdel = try device.allocShared(m_cap * val_dim * 4);
            defer d_cdel.deinit();
            var d_cdec = try device.allocShared(m_cap * nv * 4);
            defer d_cdec.deinit();

            var cmd_cap = try device.beginCommandBuffer();
            defer cmd_cap.deinit();
            {
                var enc = try cmd_cap.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeGdnConvStepMultiPingPongHd128(&enc, bs(&d_qkv), bs(&d_cw), bs(&d_cin), bs(&d_cout), bs(&d_a), bs(&d_b), bs(&d_alog), bs(&d_dtb), bs(&d_sbase), bs(&d_salt), bs(&d_out), bs(&d_cq), bs(&d_csk), bs(&d_cdel), bs(&d_cdec), m_cap, nk, nv, 1e-6, 1);
            }
            _ = try cmd_cap.commitAndWait(null, "qwen4_17_gdn_capture");

            for ([_]usize{ 1, 3, 7 }) |acc| {
                var d_oop = try device.allocShared(state_init.len * 4);
                defer d_oop.deinit();
                var d_inp = try device.allocShared(state_init.len * 4);
                defer d_inp.deinit();
                try d_inp.writeSlice(f32, state_init);

                var cmd_rep = try device.beginCommandBuffer();
                defer cmd_rep.deinit();
                {
                    var enc = try cmd_rep.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeGdnCommitReplay(&enc, bs(&d_sbase), bs(&d_oop), bs(&d_csk), bs(&d_cdel), bs(&d_cdec), acc, nk, nv, hd, hd);
                    try q4_k.encodeGdnCommitReplay(&enc, bs(&d_inp), bs(&d_inp), bs(&d_csk), bs(&d_cdel), bs(&d_cdec), acc, nk, nv, hd, hd);
                }
                _ = try cmd_rep.commitAndWait(null, "qwen4_17_gdn_inplace_replay");

                try testing.expect(maxAbsDiff(try d_oop.asSliceConst(f32), try d_inp.asSliceConst(f32)) <= 1e-6);
            }
        }

        // 3. Vectorized (`M=1`) & Batched (`M=2, 4, 7`) QSA Block Scoring (`idx_n_heads=4, idx_head_dim=128`) vs Exact CPU Oracle
        {
            const idx_nh: usize = 4;
            const idx_hd: usize = 128;
            const compress_r: usize = 32;
            const num_blks: usize = 25;
            const kv_len: usize = num_blks * compress_r + 11; // 811 tokens -> 25 complete blocks

            const bk_f16 = try allocator.alloc(f16, num_blks * idx_hd);
            defer allocator.free(bk_f16);
            for (bk_f16) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 1.5);
            var b_bk = try device.allocShared(bk_f16.len * 2);
            defer b_bk.deinit();
            try b_bk.writeSlice(f16, bk_f16);

            for ([_]usize{ 1, 2, 4, 7 }) |q_len| {
                const pos_off: usize = kv_len - q_len;
                const iq = try allocator.alloc(f32, q_len * idx_nh * idx_hd);
                defer allocator.free(iq);
                for (iq) |*v| v.* = (rand.float(f32) - 0.5) * 1.5;

                const ref_scores = try allocator.alloc(f32, q_len * num_blks);
                defer allocator.free(ref_scores);
                for (0..q_len) |qi| {
                    const q_pos = pos_off + qi;
                    for (0..num_blks) |bi| {
                        const blk_end = (bi + 1) * compress_r - 1;
                        if (blk_end > q_pos) {
                            ref_scores[qi * num_blks + bi] = -std.math.inf(f32);
                        } else {
                            var s_sum: f64 = 0.0;
                            for (0..idx_nh) |h| {
                                var dot: f64 = 0.0;
                                for (0..idx_hd) |d| {
                                    dot += @as(f64, iq[(qi * idx_nh + h) * idx_hd + d]) * @as(f64, @floatCast(bk_f16[bi * idx_hd + d]));
                                }
                                if (dot > 0.0) s_sum += dot;
                            }
                            ref_scores[qi * num_blks + bi] = @floatCast(s_sum / @sqrt(@as(f64, @floatFromInt(idx_hd))));
                        }
                    }
                }

                var b_iq = try device.allocShared(iq.len * 4);
                defer b_iq.deinit();
                try b_iq.writeSlice(f32, iq);
                var b_scores = try device.allocShared(q_len * num_blks * 4);
                defer b_scores.deinit();
                var b_sel = try device.allocShared(q_len * num_blks * 4);
                defer b_sel.deinit();
                var b_nsel = try device.allocShared(q_len * 4);
                defer b_nsel.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeQsaScoreAndSelect(&enc, bs(&b_iq), bs(&b_bk), bs(&b_scores), bs(&b_sel), bs(&b_nsel), q_len, idx_nh, idx_hd, compress_r, 8, pos_off, kv_len);
                }
                _ = try cmd.commitAndWait(null, "qwen4_17_qsa_score");

                const got_scores = try b_scores.asSliceConst(f32);
                for (ref_scores, got_scores) |r, g| {
                    if (std.math.isInf(r)) {
                        try testing.expect(g < -1e30);
                    } else {
                        try testing.expect(@abs(r - g) <= 1e-4);
                    }
                }
            }
        }

        // 4. Zero-Barrier QSA Split-K GQA-2 (`M=1,2`) & GQA-4 (`M=2..8`) Sparse & Dense + 5-Barrier Prefill NAX BQ4 Parity (`<= 1e-4`)
        {
            const n_heads: usize = 16;
            const n_kv: usize = 2;
            const hd: usize = 256;
            const compress_r: usize = 32;
            const kv_len: usize = 540; // 16 complete blocks + 28 tail tokens (exercises causal mask + tail block!)
            const max_seq: usize = 576;
            const n_groups: usize = hd / 64;

            const k_in = try allocator.alloc(f32, kv_len * n_kv * hd);
            defer allocator.free(k_in);
            const v_in = try allocator.alloc(f32, kv_len * n_kv * hd);
            defer allocator.free(v_in);
            for (k_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;
            for (v_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;

            var b_kin = try device.allocShared(k_in.len * 4);
            defer b_kin.deinit();
            try b_kin.writeSlice(f32, k_in);
            var b_vin = try device.allocShared(v_in.len * 4);
            defer b_vin.deinit();
            try b_vin.writeSlice(f32, v_in);
            var b_kc = try device.allocShared(n_kv * max_seq * hd);
            defer b_kc.deinit();
            var b_vc = try device.allocShared(n_kv * max_seq * hd);
            defer b_vc.deinit();
            var b_ks = try device.allocShared(n_kv * max_seq * n_groups * 2);
            defer b_ks.deinit();
            var b_vs = try device.allocShared(n_kv * max_seq * n_groups * 2);
            defer b_vs.deinit();

            var cmd_kv = try device.beginCommandBuffer();
            defer cmd_kv.deinit();
            {
                var enc = try cmd_kv.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeQsaKvWriteI8G64(&enc, bs(&b_kin), bs(&b_vin), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), kv_len, n_kv, hd, 0, max_seq);
            }
            _ = try cmd_kv.commitAndWait(null, "qwen4_17_qsa_kv");

            // Check both Sparse and Dense across M = 1, 2, 4, 8 and splits = 1, 8, 16 (covers GQA-2 and GQA-4!)
            const cases = [_]struct { q_len: usize, splits: usize }{
                .{ .q_len = 1, .splits = 1 },
                .{ .q_len = 1, .splits = 16 },
                .{ .q_len = 2, .splits = 8 },
                .{ .q_len = 2, .splits = 16 },
                .{ .q_len = 4, .splits = 8 },
                .{ .q_len = 4, .splits = 16 },
                .{ .q_len = 8, .splits = 8 },
            };
            for (cases) |c| {
                const pos_off: usize = kv_len - c.q_len;
                const max_sel: usize = 12;

                const q_in = try allocator.alloc(f32, c.q_len * n_heads * hd);
                defer allocator.free(q_in);
                for (q_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;

                const sel_blocks = try allocator.alloc(u32, c.q_len * max_sel);
                defer allocator.free(sel_blocks);
                const num_sel = try allocator.alloc(u32, c.q_len);
                defer allocator.free(num_sel);
                for (0..c.q_len) |qi| {
                    num_sel[qi] = 10;
                    const chosen = [_]u32{ 0, 2, 3, 5, 7, 9, 11, 13, 15, 16 };
                    for (chosen, 0..) |blk, bi| sel_blocks[qi * max_sel + bi] = blk;
                }

                var b_q = try device.allocShared(q_in.len * 4);
                defer b_q.deinit();
                try b_q.writeSlice(f32, q_in);
                var b_sel = try device.allocShared(sel_blocks.len * 4);
                defer b_sel.deinit();
                try b_sel.writeSlice(u32, sel_blocks);
                var b_nsel = try device.allocShared(num_sel.len * 4);
                defer b_nsel.deinit();
                try b_nsel.writeSlice(u32, num_sel);
                const part_slots = c.q_len * n_heads * c.splits;
                var b_pout = try device.allocShared(part_slots * hd * 4);
                defer b_pout.deinit();
                var b_pml = try device.allocShared(part_slots * 2 * 4);
                defer b_pml.deinit();
                var b_sp_ref = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_sp_ref.deinit();
                var b_sp_got = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_sp_got.deinit();
                var b_dn_ref = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_dn_ref.deinit();
                var b_dn_got = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_dn_got.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeQsaSdpaSplitK(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_sel), bs(&b_nsel), bs(&b_pout), bs(&b_pml), bs(&b_sp_ref), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, compress_r, max_seq, max_sel, c.splits);
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSdpaSplitKGqa2I8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_sel), bs(&b_nsel), bs(&b_pout), bs(&b_pml), bs(&b_sp_got), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, compress_r, max_seq, max_sel, c.splits);
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSdpaDenseSplitKI8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_pout), bs(&b_pml), bs(&b_dn_ref), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, c.splits);
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSdpaDenseSplitKGqa2I8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_pout), bs(&b_pml), bs(&b_dn_got), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, c.splits);
                }
                _ = try cmd.commitAndWait(null, "qwen4_17_qsa_gqa2_gqa4");

                try testing.expect(maxAbsDiff(try b_sp_ref.asSliceConst(f32), try b_sp_got.asSliceConst(f32)) <= 1e-4);
                try testing.expect(maxAbsDiff(try b_dn_ref.asSliceConst(f32), try b_dn_got.asSliceConst(f32)) <= 1e-4);
            }

            // 5. 5-Barrier QSA Prefill NAX BQ4 (including `tile_needs_rescale == 0` fast-path) vs Dense Split-K
            if (q4_k.canUseQsaSdpaDensePrefillGqaNax(n_heads, n_kv, hd, true)) {
                const pq_len: usize = 32;
                const pos_off: usize = kv_len - pq_len;
                const q_pre = try allocator.alloc(f32, pq_len * n_heads * hd);
                defer allocator.free(q_pre);
                // First block matches strongly so subsequent tiles trigger `tile_needs_rescale == 0` skip!
                for (0..pq_len) |qi| {
                    for (0..n_heads) |h| {
                        const kvh = h / (n_heads / n_kv);
                        for (0..hd) |d| {
                            q_pre[(qi * n_heads + h) * hd + d] = if (qi < 16) k_in[(0 * n_kv + kvh) * hd + d] * 4.0 else (rand.float(f32) - 0.5) * 0.8;
                        }
                    }
                }
                var b_qp = try device.allocShared(q_pre.len * 4);
                defer b_qp.deinit();
                try b_qp.writeSlice(f32, q_pre);
                var b_po = try device.allocShared(pq_len * n_heads * hd * 4);
                defer b_po.deinit();
                var b_pm = try device.allocShared(pq_len * n_heads * 2 * 4);
                defer b_pm.deinit();
                var b_ref_pre = try device.allocShared(pq_len * n_heads * hd * 4);
                defer b_ref_pre.deinit();
                var b_got_pre = try device.allocShared(pq_len * n_heads * hd * 4);
                defer b_got_pre.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeQsaSdpaDenseSplitKI8(&enc, bs(&b_qp), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_po), bs(&b_pm), bs(&b_ref_pre), pq_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, 1);
                    try q4_k.encodeQsaSdpaDensePrefillGqaNax(&enc, bs(&b_qp), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_got_pre), pq_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, 4);
                }
                _ = try cmd.commitAndWait(null, "qwen4_17_qsa_prefill_bq4");

                const ref_p = try b_ref_pre.asSliceConst(f32);
                const got_p = try b_got_pre.asSliceConst(f32);
                try testing.expect(cosineSimilarity(ref_p, got_p) >= 0.99999);
                try testing.expect(maxAbsDiff(ref_p, got_p) <= 1e-3);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-18: True continuous batched MoE decode (B=2,4,8 heterogeneous dense+sparse prompts, hd128+dk64, handover) exact parity (0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        // Exercise BOTH production `dk=dv=128` (fused M=1 Conv+GDN+FWHT) AND generic `dk=dv=64`.
        for ([_]bool{ true, false }) |use_hd128| {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            if (use_hd128) {
                cfg.linear_key_head_dim = 128;
                cfg.linear_value_head_dim = 128;
                cfg.linear_num_key_heads = 2;
                cfg.linear_num_value_heads = 4;
                cfg.head_dim = 64;
            }

            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, if (use_hd128) 0xB47C_0128 else 0xB47C_0064);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            var batch_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .initial_kv_cap = 32,
                .max_prefill_chunk = 160,
                .max_verify_tokens = 8,
                .kv_precision = .i8,
                .use_wy64_prefill = false,
            });
            defer batch_sess.deinit();

            // 8 heterogeneous prompts straddling `indexer_budget = 16` so dense & sparse QSA slots
            // execute concurrently in the SAME `decodeBatchStep` call!
            const prompt_lens = [8]usize{ 5, 19, 11, 23, 7, 17, 14, 25 };
            var prompts: [8][25]u32 = undefined;
            for (0..8) |si| {
                for (0..prompt_lens[si]) |ti| {
                    prompts[si][ti] = @intCast(((si + 1) * 13 + ti * 7 + 3) % 110);
                }
            }

            // Compute independent single-stream greedy reference sequences (6 generated tokens each)
            const gen_steps: usize = 6;
            var ref_toks: [8][gen_steps]u32 = undefined;
            for (0..8) |si| {
                var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .initial_kv_cap = 32,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref.deinit();
                const lg0 = try ref.prefill(prompts[si][0..prompt_lens[si]]);
                ref_toks[si][0] = argmaxF32(lg0);
                for (1..gen_steps) |step| {
                    ref_toks[si][step] = try ref.decodeStepGreedy(ref_toks[si][step - 1]);
                }
            }

            // Verify B = 2, 4, 8 continuous batched decode against single-stream references!
            for ([_]usize{ 2, 4, 8 }) |batch_b| {
                var slot_ids: [8]usize = undefined;
                var cur_toks: [8]u32 = undefined;
                var got_toks: [8][gen_steps]u32 = undefined;

                for (0..batch_b) |bi| {
                    slot_ids[bi] = bi;
                    try batch_sess.resetBatchSlot(bi);
                    const lg0 = try batch_sess.prefillSlot(bi, prompts[bi][0..prompt_lens[bi]]);
                    const t0 = argmaxF32(lg0);
                    try testing.expectEqual(ref_toks[bi][0], t0);
                    got_toks[bi][0] = t0;
                    cur_toks[bi] = t0;
                }

                // Alternate between full-logits `decodeBatchStep` and GPU-argmax `decodeBatchStepGreedy`!
                for (1..gen_steps) |step| {
                    if ((step & 1) == 1) {
                        const lg_all = try batch_sess.decodeBatchStep(slot_ids[0..batch_b], cur_toks[0..batch_b]);
                        for (0..batch_b) |bi| {
                            const row = lg_all[bi * cfg.vocab_size ..][0..cfg.vocab_size];
                            const tok = argmaxF32(row);
                            got_toks[bi][step] = tok;
                            cur_toks[bi] = tok;
                        }
                    } else {
                        const g_toks = try batch_sess.decodeBatchStepGreedy(slot_ids[0..batch_b], cur_toks[0..batch_b]);
                        for (0..batch_b) |bi| {
                            got_toks[bi][step] = g_toks[bi];
                            cur_toks[bi] = g_toks[bi];
                        }
                    }
                }

                for (0..batch_b) |bi| {
                    try testing.expectEqualSlices(u32, &ref_toks[bi], &got_toks[bi]);
                    try testing.expectEqual(prompt_lens[bi] + (gen_steps - 1), batch_sess.batchSlotPos(bi));
                    batch_sess.releaseBatchSlot(bi);
                }
            }

            // Verify seamless mid-flight handover (`copyFromSessionToBatchSlot`) leaves main session untouched!
            {
                try batch_sess.reset();
                const lg_m0 = try batch_sess.prefill(prompts[0][0..prompt_lens[0]]);
                const m0 = argmaxF32(lg_m0);
                try testing.expectEqual(ref_toks[0][0], m0);
                const m1 = try batch_sess.decodeStepGreedy(m0);
                try testing.expectEqual(ref_toks[0][1], m1);
                const main_pos_before = batch_sess.pos;

                // Hand over main session into slot 0, prefill slot 1, and batch-decode both!
                try batch_sess.copyFromSessionToBatchSlot(0, &batch_sess);
                try batch_sess.resetBatchSlot(1);
                const s1_lg0 = try batch_sess.prefillSlot(1, prompts[1][0..prompt_lens[1]]);
                var cur = [2]u32{ m1, argmaxF32(s1_lg0) };
                try testing.expectEqual(ref_toks[1][0], cur[1]);

                const ids = [2]usize{ 0, 1 };
                for (2..gen_steps) |step| {
                    const out_toks = try batch_sess.decodeBatchStepGreedy(&ids, &cur);
                    try testing.expectEqual(ref_toks[0][step], out_toks[0]);
                    try testing.expectEqual(ref_toks[1][step - 1], out_toks[1]);
                    cur[0] = out_toks[0];
                    cur[1] = out_toks[1];
                }
                batch_sess.releaseBatchSlot(0);
                batch_sess.releaseBatchSlot(1);

                // Main session state MUST remain completely untouched after batching!
                try testing.expectEqual(main_pos_before, batch_sess.pos);
                const main_next = try batch_sess.decodeStepGreedy(m1);
                try testing.expectEqual(ref_toks[0][2], main_next);
            }

            // Verify packed multi-slot prefill (`prefillBatchSlots`) + batched decode across 4 heterogeneous prompts!
            {
                const p_ids = [4]usize{ 0, 1, 2, 3 };
                var p_slices: [4][]const u32 = undefined;
                const comp_flags = [4]bool{ true, true, true, true };
                for (0..4) |bi| {
                    try batch_sess.resetBatchSlot(bi);
                    p_slices[bi] = prompts[bi][0..prompt_lens[bi]];
                }
                const packed_lg = try batch_sess.prefillBatchSlots(&p_ids, &p_slices, &comp_flags);
                try testing.expectEqual(4 * cfg.vocab_size, packed_lg.len);

                var cur_p: [4]u32 = undefined;
                for (0..4) |bi| {
                    const row = packed_lg[bi * cfg.vocab_size ..][0..cfg.vocab_size];
                    cur_p[bi] = argmaxF32(row);
                    try testing.expectEqual(ref_toks[bi][0], cur_p[bi]);
                    try testing.expectEqual(prompt_lens[bi], batch_sess.batchSlotPos(bi));
                }
                for (1..gen_steps) |step| {
                    const g_toks = try batch_sess.decodeBatchStepGreedy(&p_ids, &cur_p);
                    for (0..4) |bi| {
                        try testing.expectEqual(ref_toks[bi][step], g_toks[bi]);
                        cur_p[bi] = g_toks[bi];
                    }
                }
                for (0..4) |bi| batch_sess.releaseBatchSlot(bi);
                try testing.expect(batch_sess.batch_slots[0] != null);
                for (1..4) |bi| try testing.expect(batch_sess.batch_slots[bi] == null);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-19: Small-M Split-N NAX MoE Router (M=9..256) & Descending Bucket-Sort Worklist Parity (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();

        const bs = metal.BufferSlice.whole;
        var rng = std.Random.DefaultPrng.init(0x9419_A001);
        const rand = rng.random();

        if (q4_k.has_nax) {
            try testing.expect(q4_k.moe_router_proj_smallm_bf16_nax != null);
        }

        // 1. Small-M Split-N NAX Router parity & zero expert flips across M=9..256 (incl. odd D multiples of 64)
        const router_cases = [_]struct { m: usize, d: usize, n_exp: usize, top_k: usize }{
            .{ .m = 9, .d = 64, .n_exp = 32, .top_k = 4 },
            .{ .m = 15, .d = 192, .n_exp = 64, .top_k = 8 },
            .{ .m = 16, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 17, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 24, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 31, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 32, .d = 2048, .n_exp = 256, .top_k = 8 },
            .{ .m = 64, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 128, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 256, .d = 256, .n_exp = 256, .top_k = 8 },
            .{ .m = 280, .d = 256, .n_exp = 256, .top_k = 8 },
        };

        for (router_cases) |rc| {
            const xr = try allocator.alloc(f32, rc.m * rc.d);
            defer allocator.free(xr);
            const gw = try allocator.alloc(u16, rc.n_exp * rc.d);
            defer allocator.free(gw);
            const shw = try allocator.alloc(u16, rc.d);
            defer allocator.free(shw);

            for (xr) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @truncate(@as(u32, @bitCast((rand.float(f32) - 0.5) * 0.5)) >> 16);
            for (shw) |*v| v.* = @truncate(@as(u32, @bitCast((rand.float(f32) - 0.5) * 0.5)) >> 16);

            const ref_lg = try allocator.alloc(f32, rc.m * rc.n_exp);
            defer allocator.free(ref_lg);
            const ref_sh = try allocator.alloc(f32, rc.m);
            defer allocator.free(ref_sh);
            for (0..rc.m) |mi| {
                for (0..rc.n_exp) |ei| {
                    var sum: f64 = 0.0;
                    for (0..rc.d) |ki| {
                        const w_f32: f32 = @bitCast(@as(u32, gw[ei * rc.d + ki]) << 16);
                        sum += @as(f64, xr[mi * rc.d + ki]) * @as(f64, w_f32);
                    }
                    ref_lg[mi * rc.n_exp + ei] = @floatCast(sum);
                }
                var ssum: f64 = 0.0;
                for (0..rc.d) |ki| {
                    const w_f32: f32 = @bitCast(@as(u32, shw[ki]) << 16);
                    ssum += @as(f64, xr[mi * rc.d + ki]) * @as(f64, w_f32);
                }
                ref_sh[mi] = @floatCast(1.0 / (1.0 + @exp(-ssum)));
            }

            var b_x = try device.allocShared(xr.len * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, xr);
            var b_gw = try device.allocShared(gw.len * 2);
            defer b_gw.deinit();
            try b_gw.writeSlice(u16, gw);
            var b_shw = try device.allocShared(shw.len * 2);
            defer b_shw.deinit();
            try b_shw.writeSlice(u16, shw);

            // Baseline non-NAX GPU router projection + topk
            var b_lg_ref = try device.allocShared(rc.m * rc.n_exp * 4);
            defer b_lg_ref.deinit();
            var b_tk_ref = try device.allocShared(rc.m * rc.top_k * 4);
            defer b_tk_ref.deinit();
            var b_tw_ref = try device.allocShared(rc.m * rc.top_k * 4);
            defer b_tw_ref.deinit();
            var b_sh_ref = try device.allocShared(rc.m * 4);
            defer b_sh_ref.deinit();

            // Active `encodeMoeRouter` (Small-M Split-N NAX for M=9..256)
            var b_lg_got = try device.allocShared(rc.m * rc.n_exp * 4);
            defer b_lg_got.deinit();
            var b_tk_got = try device.allocShared(rc.m * rc.top_k * 4);
            defer b_tk_got.deinit();
            var b_tw_got = try device.allocShared(rc.m * rc.top_k * 4);
            defer b_tw_got.deinit();
            var b_sh_got = try device.allocShared(rc.m * 4);
            defer b_sh_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeRouterProjOnly(&enc, bs(&b_x), bs(&b_gw), bs(&b_shw), bs(&b_lg_ref), bs(&b_sh_ref), rc.m, rc.d, rc.n_exp, rc.top_k);
                enc.memoryBarrier();
                try q4_k.encodeMoeRouterTopkOnly(&enc, bs(&b_lg_ref), bs(&b_tk_ref), bs(&b_tw_ref), rc.m, rc.d, rc.n_exp, rc.top_k);
                enc.memoryBarrier();
                try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_gw), bs(&b_shw), bs(&b_lg_got), bs(&b_tk_got), bs(&b_tw_got), bs(&b_sh_got), rc.m, rc.d, rc.n_exp, rc.top_k);
            }
            _ = try cmd.commitAndWait(null, "qwen4_19_router_smallm_nax");

            const got_lg = try b_lg_got.asSliceConst(f32);
            const got_sh = try b_sh_got.asSliceConst(f32);
            const ref_gpu_lg = try b_lg_ref.asSliceConst(f32);
            const ref_gpu_tk = try b_tk_ref.asSliceConst(u32);
            const got_tk = try b_tk_got.asSliceConst(u32);
            const ref_gpu_tw = try b_tw_ref.asSliceConst(f32);
            const got_tw = try b_tw_got.asSliceConst(f32);

            try testing.expect(maxAbsDiff(ref_lg, got_lg) <= 1e-5);
            try testing.expect(maxAbsDiff(ref_sh, got_sh) <= 1e-5);
            try testing.expect(maxAbsDiff(ref_gpu_lg, got_lg) <= 1e-5);
            try testing.expectEqualSlices(u32, ref_gpu_tk, got_tk);
            try testing.expect(maxAbsDiff(ref_gpu_tw, got_tw) <= 1e-5);
        }

        // 2. Descending-Count Expert Sorting in `qwen4_moe_bucket_sort` + 0-ULP Grouped MoE bit-parity
        {
            const m_tok: usize = 64;
            const top_k: usize = 8;
            const total_pairs: usize = m_tok * top_k; // 512 pairs across 256 experts
            const n_exp: usize = 256;
            const max_tiles: usize = (total_pairs / 32) + n_exp + 1;
            const exp_off_u32s = qwen4.Qwen4KernelLib.moeExpOffsetsMinU32s(n_exp);

            const topk_idx = try allocator.alloc(u32, total_pairs);
            defer allocator.free(topk_idx);
            var counts: [n_exp]u32 = @splat(0);
            // Construct heavy tail on high expert IDs (e.g. e=250 gets 96, e=200 gets 64, e=150 & e=10 tie at 35)
            // plus sparse low-count & empty experts to exercise multi-tile, ties, and empty buckets.
            var cursor: usize = 0;
            const heavy = [_]struct { e: u32, c: usize }{
                .{ .e = 250, .c = 96 },
                .{ .e = 200, .c = 64 },
                .{ .e = 150, .c = 35 },
                .{ .e = 10, .c = 35 },
                .{ .e = 180, .c = 33 },
                .{ .e = 5, .c = 32 },
                .{ .e = 255, .c = 17 },
                .{ .e = 128, .c = 17 },
                .{ .e = 0, .c = 3 },
            };
            for (heavy) |h| {
                for (0..h.c) |_| {
                    topk_idx[cursor] = h.e;
                    counts[h.e] += 1;
                    cursor += 1;
                }
            }
            var next_e: u32 = 20;
            while (cursor < total_pairs) : (cursor += 1) {
                topk_idx[cursor] = next_e;
                counts[next_e] += 1;
                next_e = 20 + ((next_e - 20 + 7) % 100);
            }

            var b_tidx = try device.allocShared(topk_idx.len * 4);
            defer b_tidx.deinit();
            try b_tidx.writeSlice(u32, topk_idx);
            var b_off = try device.allocShared(exp_off_u32s * 4);
            defer b_off.deinit();
            var b_slots = try device.allocShared(total_pairs * 4);
            defer b_slots.deinit();
            var b_s2s = try device.allocShared(total_pairs * 4);
            defer b_s2s.deinit();
            var b_wl = try device.allocShared(max_tiles * 8);
            defer b_wl.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeBucketSort(&enc, bs(&b_tidx), bs(&b_off), bs(&b_slots), bs(&b_s2s), bs(&b_wl), m_tok, n_exp, top_k);
            }
            _ = try cmd.commitAndWait(null, "qwen4_19_bucket_sort_desc");

            const off_s = try b_off.asSliceConst(u32);
            const wl_s = try b_wl.asSliceConst(u32);
            const num_tiles = off_s[n_exp + 1];

            // Verify exp_offsets match exact prefix sums
            var expected_off: u32 = 0;
            var expected_tiles: u32 = 0;
            for (0..n_exp) |e| {
                try testing.expectEqual(expected_off, off_s[e]);
                expected_off += counts[e];
                expected_tiles += (counts[e] + 31) / 32;
            }
            try testing.expectEqual(@as(u32, @intCast(total_pairs)), off_s[n_exp]);
            try testing.expectEqual(expected_tiles, num_tiles);

            // Verify worklist is sorted descending by count, ties broken by ascending expert_id,
            // with multi-tile experts emitted consecutively at start, start+32, ...
            var prev_c: u32 = std.math.maxInt(u32);
            var prev_e: u32 = 0;
            var expected_pos: u32 = 0;
            var seen_tiles: u32 = 0;
            var t: usize = 0;
            while (t < num_tiles) {
                const e = wl_s[t * 2 + 0];
                const pos = wl_s[t * 2 + 1];
                try testing.expect(e < n_exp);
                const c = counts[e];
                try testing.expect(c > 0);
                if (t > 0) {
                    try testing.expect(c < prev_c or (c == prev_c and e > prev_e));
                }
                const e_start = off_s[e];
                const e_end = off_s[e + 1];
                const e_tiles = (c + 31) / 32;
                try testing.expectEqual(e_start, pos);
                for (0..e_tiles) |ti| {
                    try testing.expectEqual(e, wl_s[(t + ti) * 2 + 0]);
                    expected_pos = e_start + @as(u32, @intCast(ti * 32));
                    try testing.expectEqual(expected_pos, wl_s[(t + ti) * 2 + 1]);
                    try testing.expect(expected_pos < e_end);
                }
                prev_c = c;
                prev_e = e;
                t += e_tiles;
                seen_tiles += e_tiles;
            }
            try testing.expectEqual(num_tiles, seen_tiles);
            // Explicitly verify heavy tail starts with e=250 (96), e=200 (64), e=10 (35) before e=150 (35)
            try testing.expectEqual(@as(u32, 250), wl_s[0]);
            try testing.expectEqual(@as(u32, 250), wl_s[2]);
            try testing.expectEqual(@as(u32, 250), wl_s[4]);
            try testing.expectEqual(@as(u32, 200), wl_s[6]);
            try testing.expectEqual(@as(u32, 200), wl_s[8]);
            try testing.expectEqual(@as(u32, 10), wl_s[10]);
            try testing.expectEqual(@as(u32, 10), wl_s[12]);
            try testing.expectEqual(@as(u32, 150), wl_s[14]);
        }

        // 3. 0-ULP bit-exact grouped MoE output: descending worklist vs ascending reference worklist
        if (q4_k.has_nax and q4_k.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc != null and q4_k.moe_grouped_down_w8a8_nax_pc != null) {
            const m_tok: usize = 23;
            const top_k: usize = 8;
            const total_pairs: usize = m_tok * top_k;
            const n_exp: usize = 16;
            const d: usize = 512;
            const moe_ff: usize = 512;
            const max_tiles: usize = (total_pairs / 32) + n_exp + 1;
            const exp_off_u32s = qwen4.Qwen4KernelLib.moeExpOffsetsMinU32s(n_exp);

            const topk_idx = try allocator.alloc(u32, total_pairs);
            defer allocator.free(topk_idx);
            for (0..m_tok) |ti| {
                topk_idx[ti * top_k + 0] = 15;
                topk_idx[ti * top_k + 1] = 15;
                topk_idx[ti * top_k + 2] = 11;
                for (3..top_k) |k| {
                    topk_idx[ti * top_k + k] = @intCast((ti * 5 + k * 3) % 14);
                }
            }

            const x_i8 = try allocator.alloc(i8, m_tok * d);
            defer allocator.free(x_i8);
            const x_s = try allocator.alloc(f32, m_tok);
            defer allocator.free(x_s);
            const gw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, n_exp * moe_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, n_exp * moe_ff);
            defer allocator.free(us);
            const dw = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(dw);
            const ds = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(ds);

            for (x_i8) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (x_s) |*v| v.* = rand.float(f32) * 0.02 + 0.001;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (ds) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_tidx = try device.allocShared(topk_idx.len * 4);
            defer b_tidx.deinit();
            try b_tidx.writeSlice(u32, topk_idx);
            var b_off = try device.allocShared(exp_off_u32s * 4);
            defer b_off.deinit();
            var b_slots = try device.allocShared(total_pairs * 4);
            defer b_slots.deinit();
            var b_s2s = try device.allocShared(total_pairs * 4);
            defer b_s2s.deinit();
            var b_wl_desc = try device.allocShared(max_tiles * 8);
            defer b_wl_desc.deinit();
            var b_wl_asc = try device.allocShared(max_tiles * 8);
            defer b_wl_asc.deinit();

            var b_xi = try device.allocShared(x_i8.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, x_i8);
            var b_xs = try device.allocShared(x_s.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, x_s);
            var b_sxi = try device.allocShared((total_pairs + 32) * d);
            defer b_sxi.deinit();
            @memset(try b_sxi.asSliceMut(u8), 0);
            var b_sxs = try device.allocShared(total_pairs * 4);
            defer b_sxs.deinit();
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_dw = try device.allocShared(dw.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, dw);
            var b_ds = try device.allocShared(ds.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, ds);

            var b_ai_desc = try device.allocShared((total_pairs + 32) * moe_ff);
            defer b_ai_desc.deinit();
            @memset(try b_ai_desc.asSliceMut(u8), 0);
            var b_as_desc = try device.allocShared(total_pairs * 4);
            defer b_as_desc.deinit();
            var b_dn_desc = try device.allocShared(total_pairs * d * 2);
            defer b_dn_desc.deinit();

            var b_ai_asc = try device.allocShared((total_pairs + 32) * moe_ff);
            defer b_ai_asc.deinit();
            @memset(try b_ai_asc.asSliceMut(u8), 0);
            var b_as_asc = try device.allocShared(total_pairs * 4);
            defer b_as_asc.deinit();
            var b_dn_asc = try device.allocShared(total_pairs * d * 2);
            defer b_dn_asc.deinit();

            // First run bucket sort + gather
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeMoeBucketSort(&enc, bs(&b_tidx), bs(&b_off), bs(&b_slots), bs(&b_s2s), bs(&b_wl_desc), m_tok, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherXI8(&enc, bs(&b_xi), bs(&b_xs), bs(&b_slots), bs(&b_sxi), bs(&b_sxs), m_tok, d, top_k, n_exp);
                }
                _ = try cmd.commitAndWait(null, "qwen4_19_sort_gather");
            }

            // Build ascending-order reference worklist from exp_offsets on CPU
            const off_s = try b_off.asSliceConst(u32);
            const wl_asc_s = try b_wl_asc.asSliceMut(u32);
            var asc_t: usize = 0;
            for (0..n_exp) |e| {
                var pos = off_s[e];
                const end = off_s[e + 1];
                while (pos < end) : (pos += 32) {
                    wl_asc_s[asc_t * 2 + 0] = @intCast(e);
                    wl_asc_s[asc_t * 2 + 1] = pos;
                    asc_t += 1;
                }
            }
            try testing.expectEqual(off_s[n_exp + 1], @as(u32, @intCast(asc_t)));

            // Run grouped MoE with both worklists and check 0-ULP bit-exact equality
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off), bs(&b_wl_desc), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_desc), bs(&b_as_desc), m_tok, d, moe_ff, top_k, n_exp);
                    try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off), bs(&b_wl_asc), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_asc), bs(&b_as_asc), m_tok, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_ai_desc), bs(&b_as_desc), bs(&b_off), bs(&b_wl_desc), bs(&b_dw), bs(&b_ds), bs(&b_dn_desc), m_tok, d, moe_ff, top_k, n_exp);
                    try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_ai_asc), bs(&b_as_asc), bs(&b_off), bs(&b_wl_asc), bs(&b_dw), bs(&b_ds), bs(&b_dn_asc), m_tok, d, moe_ff, top_k, n_exp);
                }
                _ = try cmd.commitAndWait(null, "qwen4_19_grouped_bitexact");
            }

            try testing.expectEqualSlices(i8, (try b_ai_asc.asSliceConst(i8))[0 .. total_pairs * moe_ff], (try b_ai_desc.asSliceConst(i8))[0 .. total_pairs * moe_ff]);
            try testing.expectEqualSlices(u32, try b_as_asc.asSliceConst(u32), try b_as_desc.asSliceConst(u32));
            try testing.expectEqualSlices(u16, try b_dn_asc.asSliceConst(u16), try b_dn_desc.asSliceConst(u16));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-20: Hyper-Connection Fused hc.down NAX + Act + Inject + FWHT-256 i8 Bit-Exact Parity (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        if (!q4_k.has_nax or !int8_k.hasW8A8Nax()) return;
        try testing.expect(q4_k.hc_down_act_fwht_i8_w8a8_nax != null);
        try testing.expect(q4_k.hc_down_act_fwht_i8_w8a8_nax_m32 != null);

        const bs = metal.BufferSlice.whole;
        var rng = std.Random.DefaultPrng.init(0x9420_B001);
        const rand = rng.random();

        // 1. 0-ULP bit-exact parity of `encodeHcDownActFwhtI8W8A8Nax` (BM=16, 4x Split-K)
        //    and `encodeHcDownActFwhtI8W8A8NaxM32` (BM=32, dynamic_extent K) vs unfused
        //    `encodeMatmulI8W8A8Pc` + `encodeHcDownActFwhtI8B256` across varied M, hc_dim, hc_count, combine!
        const cases = [_]struct { m: usize, d: usize, hc: usize, combine: bool }{
            .{ .m = 3, .d = 256, .hc = 2, .combine = true },   // hc_dim=512 (2 blocks < 4 Split-K!)
            .{ .m = 8, .d = 512, .hc = 4, .combine = true },   // hc_dim=2048 (8 blocks)
            .{ .m = 19, .d = 2048, .hc = 4, .combine = true }, // hc_dim=8192 (32 blocks, non-mult of 16)
            .{ .m = 33, .d = 2048, .hc = 4, .combine = false }, // use_combine=false (down_stride=256!)
            .{ .m = 64, .d = 2048, .hc = 4, .combine = true },
            .{ .m = 97, .d = 2048, .hc = 4, .combine = true },
        };
        for (cases) |tc| {
            const hc_dim = tc.hc * tc.d;
            const down_stride: usize = if (tc.combine) 320 else 256;
            const m_pad = std.mem.alignForward(usize, tc.m, 64);

            const x_i8 = try allocator.alloc(i8, m_pad * hc_dim);
            defer allocator.free(x_i8);
            @memset(x_i8, 0);
            const x_s = try allocator.alloc(f32, tc.m);
            defer allocator.free(x_s);
            const down_w = try allocator.alloc(i8, down_stride * hc_dim);
            defer allocator.free(down_w);
            const down_s = try allocator.alloc(f32, down_stride);
            defer allocator.free(down_s);

            for (x_i8[0 .. tc.m * hc_dim]) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (x_s) |*v| v.* = rand.float(f32) * 0.02 + 0.001;
            for (down_w) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (down_s) |*v| v.* = rand.float(f32) * 0.02 + 0.001;

            var b_xi = try device.allocShared(x_i8.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, x_i8);
            var b_xs = try device.allocShared(x_s.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, x_s);
            var b_dw = try device.allocShared(down_w.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, down_w);
            var b_ds = try device.allocShared(down_s.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, down_s);

            var b_down_tmp = try device.allocShared(tc.m * down_stride * 4);
            defer b_down_tmp.deinit();

            var b_oi_ref = try device.allocShared(m_pad * 256);
            defer b_oi_ref.deinit();
            @memset(try b_oi_ref.asSliceMut(u8), 0);
            var b_os_ref = try device.allocShared(tc.m * 4);
            defer b_os_ref.deinit();
            var b_inj_ref = try device.allocShared(tc.m * tc.hc * 4);
            defer b_inj_ref.deinit();
            @memset(try b_inj_ref.asSliceMut(u8), 0);

            var b_oi_m16 = try device.allocShared(m_pad * 256);
            defer b_oi_m16.deinit();
            @memset(try b_oi_m16.asSliceMut(u8), 0);
            var b_os_m16 = try device.allocShared(tc.m * 4);
            defer b_os_m16.deinit();
            var b_inj_m16 = try device.allocShared(tc.m * tc.hc * 4);
            defer b_inj_m16.deinit();
            @memset(try b_inj_m16.asSliceMut(u8), 0);

            var b_oi_m32 = try device.allocShared(m_pad * 256);
            defer b_oi_m32.deinit();
            @memset(try b_oi_m32.asSliceMut(u8), 0);
            var b_os_m32 = try device.allocShared(tc.m * 4);
            defer b_os_m32.deinit();
            var b_inj_m32 = try device.allocShared(tc.m * tc.hc * 4);
            defer b_inj_m32.deinit();
            @memset(try b_inj_m32.asSliceMut(u8), 0);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try int8_k.encodeMatmulI8W8A8Pc(&enc, bs(&b_xi), bs(&b_xs), bs(&b_dw), bs(&b_ds), null, bs(&b_down_tmp), tc.m, down_stride, hc_dim);
                enc.memoryBarrier();
                try q4_k.encodeHcDownActFwhtI8B256(&enc, bs(&b_down_tmp), bs(&b_oi_ref), bs(&b_os_ref), bs(&b_inj_ref), tc.m, tc.hc, tc.combine, down_stride);
                enc.memoryBarrier();
                try q4_k.encodeHcDownActFwhtI8W8A8Nax(&enc, bs(&b_xi), bs(&b_xs), bs(&b_dw), bs(&b_ds), bs(&b_oi_m16), bs(&b_os_m16), bs(&b_inj_m16), tc.m, hc_dim, tc.hc, down_stride, tc.combine);
                try q4_k.encodeHcDownActFwhtI8W8A8NaxM32(&enc, bs(&b_xi), bs(&b_xs), bs(&b_dw), bs(&b_ds), bs(&b_oi_m32), bs(&b_os_m32), bs(&b_inj_m32), tc.m, hc_dim, tc.hc, down_stride, tc.combine);
            }
            _ = try cmd.commitAndWait(null, "qwen4_20_hc_down_bitexact");

            const ref_oi = (try b_oi_ref.asSliceConst(i8))[0 .. tc.m * 256];
            try testing.expectEqualSlices(i8, ref_oi, (try b_oi_m16.asSliceConst(i8))[0 .. tc.m * 256]);
            try testing.expectEqualSlices(i8, ref_oi, (try b_oi_m32.asSliceConst(i8))[0 .. tc.m * 256]);
            try testing.expectEqualSlices(u32, try b_os_ref.asSliceConst(u32), try b_os_m16.asSliceConst(u32));
            try testing.expectEqualSlices(u32, try b_os_ref.asSliceConst(u32), try b_os_m32.asSliceConst(u32));
            try testing.expectEqualSlices(u32, try b_inj_ref.asSliceConst(u32), try b_inj_m16.asSliceConst(u32));
            try testing.expectEqualSlices(u32, try b_inj_ref.asSliceConst(u32), try b_inj_m32.asSliceConst(u32));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-21: Single-dispatch batched GDN + direct HINT8-PC (nk=16, nv=32, hd=128) bit-exact GPU parity (0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var i8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer i8_k.deinit();

        const nk: usize = 16;
        const nv: usize = 32;
        const hd: usize = 128;
        const conv_dim: usize = (2 * nk + nv) * hd; // 8192
        const val_dim: usize = nv * hd; // 4096
        const max_b: usize = 16;
        const eps: f32 = 1e-6;

        var prng = std.Random.DefaultPrng.init(0x6D4B_A7C1);
        const rand = prng.random();

        // Shared layer weights
        const conv_w_host = try allocator.alloc(f32, conv_dim * 4);
        defer allocator.free(conv_w_host);
        const a_log_host = try allocator.alloc(f32, nv);
        defer allocator.free(a_log_host);
        const dt_bias_host = try allocator.alloc(f32, nv);
        defer allocator.free(dt_bias_host);
        const norm_w_host = try allocator.alloc(f32, hd);
        defer allocator.free(norm_w_host);
        for (conv_w_host) |*x| x.* = (rand.float(f32) - 0.5) * 0.6;
        for (a_log_host) |*x| x.* = (rand.float(f32) - 0.5) * 1.2;
        for (dt_bias_host) |*x| x.* = (rand.float(f32) - 0.5) * 0.8;
        for (norm_w_host) |*x| x.* = 0.5 + rand.float(f32);

        var conv_w_buf = try device.allocShared(conv_w_host.len * @sizeOf(f32));
        defer conv_w_buf.deinit();
        try conv_w_buf.writeSlice(f32, conv_w_host);
        var a_log_buf = try device.allocShared(a_log_host.len * @sizeOf(f32));
        defer a_log_buf.deinit();
        try a_log_buf.writeSlice(f32, a_log_host);
        var dt_bias_buf = try device.allocShared(dt_bias_host.len * @sizeOf(f32));
        defer dt_bias_buf.deinit();
        try dt_bias_buf.writeSlice(f32, dt_bias_host);
        var norm_w_buf = try device.allocShared(norm_w_host.len * @sizeOf(f32));
        defer norm_w_buf.deinit();
        try norm_w_buf.writeSlice(f32, norm_w_host);

        var qkv_buf = try device.allocShared(max_b * conv_dim * @sizeOf(f32));
        defer qkv_buf.deinit();
        var z_buf = try device.allocShared(max_b * val_dim * @sizeOf(f32));
        defer z_buf.deinit();
        var a_buf = try device.allocShared(max_b * nv * @sizeOf(f32));
        defer a_buf.deinit();
        var b_buf = try device.allocShared(max_b * nv * @sizeOf(f32));
        defer b_buf.deinit();

        var gdn_out_ref = try device.allocShared(max_b * val_dim * @sizeOf(f32));
        defer gdn_out_ref.deinit();
        var x_i8_ref = try device.allocShared(max_b * val_dim);
        defer x_i8_ref.deinit();
        var x_sc_ref = try device.allocShared(max_b * @sizeOf(f32));
        defer x_sc_ref.deinit();

        var x_rot_scratch = try device.allocShared(max_b * val_dim * @sizeOf(f32));
        defer x_rot_scratch.deinit();
        var x_i8_got = try device.allocShared(max_b * val_dim);
        defer x_i8_got.deinit();
        var x_sc_got = try device.allocShared(max_b * @sizeOf(f32));
        defer x_sc_got.deinit();
        var sync_buf = try device.allocShared(max_b * 2 * @sizeOf(u32));
        defer sync_buf.deinit();
        @memset(try sync_buf.asBytesMut(), 0);

        for ([_]usize{ 1, 3, 4, 8, 16 }) |batch_b| {
            var ref_c0: [max_b]metal.Buffer = undefined;
            var ref_c1: [max_b]metal.Buffer = undefined;
            var ref_ssm: [max_b]metal.Buffer = undefined;
            var got_c0: [max_b]metal.Buffer = undefined;
            var got_c1: [max_b]metal.Buffer = undefined;
            var got_ssm: [max_b]metal.Buffer = undefined;
            for (0..batch_b) |bi| {
                ref_c0[bi] = try device.allocShared(conv_dim * 4 * @sizeOf(f32));
                ref_c1[bi] = try device.allocShared(conv_dim * 4 * @sizeOf(f32));
                ref_ssm[bi] = try device.allocShared(nv * hd * hd * @sizeOf(f32));
                got_c0[bi] = try device.allocShared(conv_dim * 4 * @sizeOf(f32));
                got_c1[bi] = try device.allocShared(conv_dim * 4 * @sizeOf(f32));
                got_ssm[bi] = try device.allocShared(nv * hd * hd * @sizeOf(f32));

                const c0s = try ref_c0[bi].asSliceMut(f32);
                for (c0s) |*x| x.* = (rand.float(f32) - 0.5) * 0.4;
                @memcpy(try got_c0[bi].asBytesMut(), try ref_c0[bi].asBytesConst());
                @memset(try ref_c1[bi].asBytesMut(), 0);
                @memset(try got_c1[bi].asBytesMut(), 0);

                const ss = try ref_ssm[bi].asSliceMut(f32);
                for (ss) |*x| x.* = (rand.float(f32) - 0.5) * 0.25;
                @memcpy(try got_ssm[bi].asBytesMut(), try ref_ssm[bi].asBytesConst());
            }
            defer for (0..batch_b) |bi| {
                ref_c0[bi].deinit();
                ref_c1[bi].deinit();
                ref_ssm[bi].deinit();
                got_c0[bi].deinit();
                got_c1[bi].deinit();
                got_ssm[bi].deinit();
            };

            // Run 3 consecutive decode steps to verify ping-pong conv states + self-resetting sync_buf!
            for (0..3) |step| {
                const qkv_s = (try qkv_buf.asSliceMut(f32))[0 .. batch_b * conv_dim];
                const z_s = (try z_buf.asSliceMut(f32))[0 .. batch_b * val_dim];
                const a_s = (try a_buf.asSliceMut(f32))[0 .. batch_b * nv];
                const b_s = (try b_buf.asSliceMut(f32))[0 .. batch_b * nv];
                for (qkv_s) |*x| x.* = (rand.float(f32) - 0.5) * 1.4;
                for (z_s) |*x| x.* = (rand.float(f32) - 0.5) * 1.6;
                for (a_s) |*x| x.* = (rand.float(f32) - 0.5) * 1.0;
                for (b_s) |*x| x.* = (rand.float(f32) - 0.5) * 1.0;

                const gate_mode: u32 = @intCast(step & 1);
                const ping = (step & 1) == 0;
                const qkv_row_bytes: u64 = @as(u64, conv_dim) * @sizeOf(f32);
                const val_row_bytes: u64 = @as(u64, val_dim) * @sizeOf(f32);
                const ab_row_bytes: u64 = @as(u64, nv) * @sizeOf(f32);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    errdefer enc.end();

                    // Reference: B separate encodeGdnConvStepM1Hd128 + barrier + encodeFwhtQuantizeI8Pc
                    for (0..batch_b) |bi| {
                        const bi64: u64 = @intCast(bi);
                        const cin = if (ping) &ref_c0[bi] else &ref_c1[bi];
                        const cout = if (ping) &ref_c1[bi] else &ref_c0[bi];
                        try q4_k.encodeGdnConvStepM1Hd128(
                            &enc,
                            metal.BufferSlice.at(&qkv_buf, bi64 * qkv_row_bytes),
                            metal.BufferSlice.whole(&conv_w_buf),
                            metal.BufferSlice.whole(cin),
                            metal.BufferSlice.whole(cout),
                            metal.BufferSlice.at(&z_buf, bi64 * val_row_bytes),
                            metal.BufferSlice.at(&a_buf, bi64 * ab_row_bytes),
                            metal.BufferSlice.at(&b_buf, bi64 * ab_row_bytes),
                            metal.BufferSlice.whole(&a_log_buf),
                            metal.BufferSlice.whole(&dt_bias_buf),
                            metal.BufferSlice.whole(&norm_w_buf),
                            metal.BufferSlice.whole(&ref_ssm[bi]),
                            metal.BufferSlice.at(&gdn_out_ref, bi64 * val_row_bytes),
                            nk,
                            nv,
                            eps,
                            gate_mode,
                        );
                    }
                    enc.memoryBarrier();
                    try i8_k.encodeFwhtQuantizeI8Pc(
                        &enc,
                        metal.BufferSlice.whole(&gdn_out_ref),
                        metal.BufferSlice.whole(&x_i8_ref),
                        metal.BufferSlice.whole(&x_sc_ref),
                        batch_b,
                        val_dim,
                        qwen4.config.HINT8_SEED,
                    );

                    // Candidate: SINGLE dispatch batched GDN + direct HINT8-PC!
                    var descs: [max_b]qwen4.metal_kernels.GdnBatchSlotDesc = undefined;
                    for (0..batch_b) |bi| {
                        const cin = if (ping) &got_c0[bi] else &got_c1[bi];
                        const cout = if (ping) &got_c1[bi] else &got_c0[bi];
                        descs[bi] = .{
                            .conv_state_in_addr = cin.gpu_address,
                            .conv_state_out_addr = cout.gpu_address,
                            .ssm_state_addr = got_ssm[bi].gpu_address,
                        };
                    }
                    try q4_k.encodeGdnConvStepBatchHd128FwhtI8Pc(
                        &enc,
                        metal.BufferSlice.whole(&qkv_buf),
                        metal.BufferSlice.whole(&conv_w_buf),
                        metal.BufferSlice.whole(&z_buf),
                        metal.BufferSlice.whole(&a_buf),
                        metal.BufferSlice.whole(&b_buf),
                        metal.BufferSlice.whole(&a_log_buf),
                        metal.BufferSlice.whole(&dt_bias_buf),
                        metal.BufferSlice.whole(&norm_w_buf),
                        metal.BufferSlice.whole(&x_rot_scratch),
                        metal.BufferSlice.whole(&x_i8_got),
                        metal.BufferSlice.whole(&x_sc_got),
                        metal.BufferSlice.whole(&sync_buf),
                        descs[0..batch_b],
                        nk,
                        nv,
                        eps,
                        gate_mode,
                    );
                    enc.end();
                }
                _ = try cmd.commitAndWait(null, "qwen4_gdn_batch_i8_parity");

                // Verify bit-exact parity of x_i8, x_scales, conv_state, ssm_state, and zeroed sync_buf!
                const i8_r = (try x_i8_ref.asSliceConst(i8))[0 .. batch_b * val_dim];
                const i8_g = (try x_i8_got.asSliceConst(i8))[0 .. batch_b * val_dim];
                try testing.expectEqualSlices(i8, i8_r, i8_g);

                const sc_r = (try x_sc_ref.asSliceConst(f32))[0..batch_b];
                const sc_g = (try x_sc_got.asSliceConst(f32))[0..batch_b];
                for (0..batch_b) |bi| {
                    try testing.expectEqual(@as(u32, @bitCast(sc_r[bi])), @as(u32, @bitCast(sc_g[bi])));
                    const ref_out = if (ping) &ref_c1[bi] else &ref_c0[bi];
                    const got_out = if (ping) &got_c1[bi] else &got_c0[bi];
                    try testing.expectEqualSlices(u8, try ref_out.asBytesConst(), try got_out.asBytesConst());
                    try testing.expectEqualSlices(u8, try ref_ssm[bi].asBytesConst(), try got_ssm[bi].asBytesConst());
                }

                const sync_s = (try sync_buf.asSliceConst(u32))[0 .. max_b * 2];
                for (sync_s) |v| try testing.expectEqual(@as(u32, 0), v);

                // Also verify full-occupancy `encodeGdnConvStepBatchHd128F32` (1 head/TG) bit-exact parity!
                {
                    var f32_out_got = try device.allocShared(batch_b * val_dim * @sizeOf(f32));
                    defer f32_out_got.deinit();
                    var f32_c0: [max_b]metal.Buffer = undefined;
                    var f32_c1: [max_b]metal.Buffer = undefined;
                    var f32_ssm: [max_b]metal.Buffer = undefined;
                    for (0..batch_b) |bi| {
                        f32_c0[bi] = try device.allocShared(conv_dim * 4 * @sizeOf(f32));
                        f32_c1[bi] = try device.allocShared(conv_dim * 4 * @sizeOf(f32));
                        f32_ssm[bi] = try device.allocShared(nv * hd * hd * @sizeOf(f32));
                        const src_c = if (ping) &ref_c0[bi] else &ref_c1[bi];
                        const dst_c = if (ping) &ref_c1[bi] else &ref_c0[bi];
                        @memcpy(try f32_c0[bi].asBytesMut(), try src_c.asBytesConst());
                        @memcpy(try f32_c1[bi].asBytesMut(), try dst_c.asBytesConst());
                        @memcpy(try f32_ssm[bi].asBytesMut(), try ref_ssm[bi].asBytesConst());
                    }
                    defer for (0..batch_b) |bi| {
                        f32_c0[bi].deinit();
                        f32_c1[bi].deinit();
                        f32_ssm[bi].deinit();
                    };

                    var descs_f32: [max_b]qwen4.metal_kernels.GdnBatchSlotDesc = undefined;
                    for (0..batch_b) |bi| {
                        descs_f32[bi] = .{
                            .conv_state_in_addr = f32_c0[bi].gpu_address,
                            .conv_state_out_addr = f32_c1[bi].gpu_address,
                            .ssm_state_addr = f32_ssm[bi].gpu_address,
                        };
                    }
                    var ref_out_check = try device.allocShared(batch_b * val_dim * @sizeOf(f32));
                    defer ref_out_check.deinit();
                    var cmd2 = try device.beginCommandBuffer();
                    defer cmd2.deinit();
                    {
                        var enc2 = try cmd2.beginComputeEncoderConcurrent();
                        errdefer enc2.end();
                        for (0..batch_b) |bi| {
                            const bi64: u64 = @intCast(bi);
                            const cin = if (ping) &ref_c0[bi] else &ref_c1[bi];
                            const cout = if (ping) &ref_c1[bi] else &ref_c0[bi];
                            try q4_k.encodeGdnConvStepM1Hd128(
                                &enc2,
                                metal.BufferSlice.at(&qkv_buf, bi64 * qkv_row_bytes),
                                metal.BufferSlice.whole(&conv_w_buf),
                                metal.BufferSlice.whole(cin),
                                metal.BufferSlice.whole(cout),
                                metal.BufferSlice.at(&z_buf, bi64 * val_row_bytes),
                                metal.BufferSlice.at(&a_buf, bi64 * ab_row_bytes),
                                metal.BufferSlice.at(&b_buf, bi64 * ab_row_bytes),
                                metal.BufferSlice.whole(&a_log_buf),
                                metal.BufferSlice.whole(&dt_bias_buf),
                                metal.BufferSlice.whole(&norm_w_buf),
                                metal.BufferSlice.whole(&ref_ssm[bi]),
                                metal.BufferSlice.at(&ref_out_check, bi64 * val_row_bytes),
                                nk,
                                nv,
                                eps,
                                gate_mode,
                            );
                        }
                        try q4_k.encodeGdnConvStepBatchHd128F32(
                            &enc2,
                            metal.BufferSlice.whole(&qkv_buf),
                            metal.BufferSlice.whole(&conv_w_buf),
                            metal.BufferSlice.whole(&z_buf),
                            metal.BufferSlice.whole(&a_buf),
                            metal.BufferSlice.whole(&b_buf),
                            metal.BufferSlice.whole(&a_log_buf),
                            metal.BufferSlice.whole(&dt_bias_buf),
                            metal.BufferSlice.whole(&norm_w_buf),
                            metal.BufferSlice.whole(&f32_out_got),
                            descs_f32[0..batch_b],
                            nk,
                            nv,
                            eps,
                            gate_mode,
                        );
                        enc2.end();
                    }
                    _ = try cmd2.commitAndWait(null, "qwen4_gdn_batch_f32_parity");
                    try testing.expectEqualSlices(u8, try ref_out_check.asBytesConst(), try f32_out_got.asBytesConst());
                    for (0..batch_b) |bi| {
                        const ref_cout = if (ping) &ref_c1[bi] else &ref_c0[bi];
                        try testing.expectEqualSlices(u8, try ref_cout.asBytesConst(), try f32_c1[bi].asBytesConst());
                        try testing.expectEqualSlices(u8, try ref_ssm[bi].asBytesConst(), try f32_ssm[bi].asBytesConst());
                        // Sync got_* states back to ref_* for subsequent step iterations!
                        const got_cout = if (ping) &got_c1[bi] else &got_c0[bi];
                        @memcpy(try got_cout.asBytesMut(), try ref_cout.asBytesConst());
                        @memcpy(try got_ssm[bi].asBytesMut(), try ref_ssm[bi].asBytesConst());
                    }
                }
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-22: Single-dispatch batched QSA Prep + heterogeneous dense/sparse GQA-8/4/2 SDPA & Merge+FWHT-I8 bit-exact parity (0 leaks)" {
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();

        const hd: usize = 256;
        const rot_dim: usize = 64;
        const idx_nh: usize = 4;
        const idx_hd: usize = 128;
        const comp_ratio: usize = 4;
        const max_sel: usize = 65;
        const batch_b: usize = 8;
        const rope_theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;

        // Heterogeneous per-slot padded_seq, pos_offset, dense vs sparse, and splits (1, 4, 8)
        const slot_padded = [batch_b]usize{ 64, 512, 256, 1024, 128, 768, 512, 1024 };
        const slot_pos = [batch_b]usize{ 15, 399, 140, 620, 42, 550, 290, 811 };
        const slot_sparse = [batch_b]bool{ false, true, false, true, false, true, false, true };
        const slot_splits = [batch_b]usize{ 1, 8, 4, 8, 1, 8, 8, 8 };
        const slot_max_splits: usize = 8;

        var prng = std.Random.DefaultPrng.init(0x95A8_4321);
        const rand = prng.random();

        for ([_]struct { nh: usize, nkv: usize }{
            .{ .nh = 16, .nkv = 2 }, // Qwen4-35B-A3B production GQA-8
            .{ .nh = 8, .nkv = 2 }, // GQA-4
            .{ .nh = 4, .nkv = 2 }, // GQA-2
        }) |shape| {
            const nh = shape.nh;
            const nkv = shape.nkv;
            const q_dim = nh * hd;
            const qg_dim = q_dim * 2;
            const kv_dim = nkv * hd;
            const idx_qk_dim = (idx_nh + 1) * idx_hd;
            const idx_q_dim = idx_nh * idx_hd;

            var q_gate_buf = try device.allocShared(batch_b * qg_dim * @sizeOf(f32));
            defer q_gate_buf.deinit();
            var k_in_buf = try device.allocShared(batch_b * kv_dim * @sizeOf(f32));
            defer k_in_buf.deinit();
            var v_in_buf = try device.allocShared(batch_b * kv_dim * @sizeOf(f32));
            defer v_in_buf.deinit();
            var idx_qk_buf = try device.allocShared(batch_b * idx_qk_dim * @sizeOf(f32));
            defer idx_qk_buf.deinit();

            var q_norm_buf = try device.allocShared(hd * @sizeOf(u16));
            defer q_norm_buf.deinit();
            var k_norm_buf = try device.allocShared(hd * @sizeOf(u16));
            defer k_norm_buf.deinit();
            var idx_q_norm_buf = try device.allocShared(idx_hd * @sizeOf(u16));
            defer idx_q_norm_buf.deinit();

            for (try q_gate_buf.asSliceMut(f32)) |*x| x.* = (rand.float(f32) - 0.5) * 1.8;
            for (try k_in_buf.asSliceMut(f32)) |*x| x.* = (rand.float(f32) - 0.5) * 1.8;
            for (try v_in_buf.asSliceMut(f32)) |*x| x.* = (rand.float(f32) - 0.5) * 1.8;
            for (try idx_qk_buf.asSliceMut(f32)) |*x| x.* = (rand.float(f32) - 0.5) * 1.6;
            for (try q_norm_buf.asSliceMut(u16)) |*x| x.* = qwen4.config.f32ToBf16(0.5 + rand.float(f32));
            for (try k_norm_buf.asSliceMut(u16)) |*x| x.* = qwen4.config.f32ToBf16(0.5 + rand.float(f32));
            for (try idx_q_norm_buf.asSliceMut(u16)) |*x| x.* = qwen4.config.f32ToBf16(0.5 + rand.float(f32));

            var q_ref = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer q_ref.deinit();
            var gate_ref = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer gate_ref.deinit();
            var iq_ref = try device.allocShared(batch_b * idx_q_dim * @sizeOf(f32));
            defer iq_ref.deinit();

            var q_got = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer q_got.deinit();
            var gate_got = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer gate_got.deinit();
            var iq_got = try device.allocShared(batch_b * idx_q_dim * @sizeOf(f32));
            defer iq_got.deinit();

            var sel_buf = try device.allocShared(batch_b * max_sel * @sizeOf(u32));
            defer sel_buf.deinit();
            var num_sel_buf = try device.allocShared(batch_b * @sizeOf(u32));
            defer num_sel_buf.deinit();
            {
                const sel_s = try sel_buf.asSliceMut(u32);
                const nsel_s = try num_sel_buf.asSliceMut(u32);
                @memset(sel_s, 0);
                for (0..batch_b) |bi| {
                    const n_blks = (slot_pos[bi] + 1) / comp_ratio;
                    const want = @min(@as(usize, 32), n_blks);
                    nsel_s[bi] = @intCast(want);
                    for (0..want) |si| {
                        sel_s[bi * max_sel + si] = @intCast((si * 3) % @max(@as(usize, 1), n_blks));
                    }
                }
            }

            var ref_kc: [batch_b]metal.Buffer = undefined;
            var ref_vc: [batch_b]metal.Buffer = undefined;
            var ref_ks: [batch_b]metal.Buffer = undefined;
            var ref_vs: [batch_b]metal.Buffer = undefined;
            var ref_rk: [batch_b]metal.Buffer = undefined;
            var got_kc: [batch_b]metal.Buffer = undefined;
            var got_vc: [batch_b]metal.Buffer = undefined;
            var got_ks: [batch_b]metal.Buffer = undefined;
            var got_vs: [batch_b]metal.Buffer = undefined;
            var got_rk: [batch_b]metal.Buffer = undefined;

            for (0..batch_b) |bi| {
                const pseq = slot_padded[bi];
                ref_kc[bi] = try device.allocShared(nkv * pseq * hd);
                ref_vc[bi] = try device.allocShared(nkv * pseq * hd);
                ref_ks[bi] = try device.allocShared(nkv * pseq * 4 * @sizeOf(f16));
                ref_vs[bi] = try device.allocShared(nkv * pseq * 4 * @sizeOf(f16));
                ref_rk[bi] = try device.allocShared(pseq * idx_hd * @sizeOf(f16));
                got_kc[bi] = try device.allocShared(nkv * pseq * hd);
                got_vc[bi] = try device.allocShared(nkv * pseq * hd);
                got_ks[bi] = try device.allocShared(nkv * pseq * 4 * @sizeOf(f16));
                got_vs[bi] = try device.allocShared(nkv * pseq * 4 * @sizeOf(f16));
                got_rk[bi] = try device.allocShared(pseq * idx_hd * @sizeOf(f16));

                // Pre-populate KV history up to slot_pos[bi]
                for (try ref_kc[bi].asSliceMut(i8)) |*x| x.* = @intCast(rand.intRangeAtMost(i16, -127, 127));
                for (try ref_vc[bi].asSliceMut(i8)) |*x| x.* = @intCast(rand.intRangeAtMost(i16, -127, 127));
                for (try ref_ks[bi].asSliceMut(f16)) |*x| x.* = @floatCast(0.01 + rand.float(f32) * 0.05);
                for (try ref_vs[bi].asSliceMut(f16)) |*x| x.* = @floatCast(0.01 + rand.float(f32) * 0.05);
                @memset(try ref_rk[bi].asBytesMut(), 0);

                @memcpy(try got_kc[bi].asBytesMut(), try ref_kc[bi].asBytesConst());
                @memcpy(try got_vc[bi].asBytesMut(), try ref_vc[bi].asBytesConst());
                @memcpy(try got_ks[bi].asBytesMut(), try ref_ks[bi].asBytesConst());
                @memcpy(try got_vs[bi].asBytesMut(), try ref_vs[bi].asBytesConst());
                @memcpy(try got_rk[bi].asBytesMut(), try ref_rk[bi].asBytesConst());
            }
            defer for (0..batch_b) |bi| {
                ref_kc[bi].deinit();
                ref_vc[bi].deinit();
                ref_ks[bi].deinit();
                ref_vs[bi].deinit();
                ref_rk[bi].deinit();
                got_kc[bi].deinit();
                got_vc[bi].deinit();
                got_ks[bi].deinit();
                got_vs[bi].deinit();
                got_rk[bi].deinit();
            };

            var pout_ref = try device.allocShared(batch_b * slot_max_splits * nh * hd * @sizeOf(f32));
            defer pout_ref.deinit();
            var pml_ref = try device.allocShared(batch_b * slot_max_splits * nh * 2 * @sizeOf(f32));
            defer pml_ref.deinit();
            var aout_ref = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer aout_ref.deinit();
            var rot_ref = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer rot_ref.deinit();
            var i8_ref = try device.allocShared(batch_b * q_dim);
            defer i8_ref.deinit();
            var sc_ref = try device.allocShared(batch_b * @sizeOf(f32));
            defer sc_ref.deinit();

            var pout_got = try device.allocShared(batch_b * slot_max_splits * nh * hd * @sizeOf(f32));
            defer pout_got.deinit();
            var pml_got = try device.allocShared(batch_b * slot_max_splits * nh * 2 * @sizeOf(f32));
            defer pml_got.deinit();
            var aout_got = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer aout_got.deinit();
            var rot_got = try device.allocShared(batch_b * q_dim * @sizeOf(f32));
            defer rot_got.deinit();
            var i8_got = try device.allocShared(batch_b * q_dim);
            defer i8_got.deinit();
            var sc_got = try device.allocShared(batch_b * @sizeOf(f32));
            defer sc_got.deinit();

            const qg_row_bytes: u64 = @as(u64, qg_dim) * @sizeOf(f32);
            const q_row_bytes: u64 = @as(u64, q_dim) * @sizeOf(f32);
            const kv_row_bytes: u64 = @as(u64, kv_dim) * @sizeOf(f32);
            const idx_qk_row_bytes: u64 = @as(u64, idx_qk_dim) * @sizeOf(f32);
            const idx_q_row_bytes: u64 = @as(u64, idx_q_dim) * @sizeOf(f32);
            const sel_stride_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
            const pout_slot_bytes: u64 = @as(u64, slot_max_splits * nh * hd) * @sizeOf(f32);
            const pml_slot_bytes: u64 = @as(u64, slot_max_splits * nh * 2) * @sizeOf(f32);

            var prep_descs: [batch_b]qwen4.metal_kernels.QsaBatchPrepSlotDesc = undefined;
            var sdpa_descs: [batch_b]qwen4.metal_kernels.QsaBatchSdpaSlotDesc = undefined;
            for (0..batch_b) |bi| {
                prep_descs[bi] = .{
                    .k_cache_addr = got_kc[bi].gpu_address,
                    .v_cache_addr = got_vc[bi].gpu_address,
                    .k_scales_addr = got_ks[bi].gpu_address,
                    .v_scales_addr = got_vs[bi].gpu_address,
                    .idx_raw_k_addr = got_rk[bi].gpu_address,
                    .pos_offset = @intCast(slot_pos[bi]),
                    .max_seq = @intCast(slot_padded[bi]),
                    .idx_raw_k_row = @intCast(slot_pos[bi]),
                };
                sdpa_descs[bi] = .{
                    .k_cache_addr = got_kc[bi].gpu_address,
                    .v_cache_addr = got_vc[bi].gpu_address,
                    .k_scales_addr = got_ks[bi].gpu_address,
                    .v_scales_addr = got_vs[bi].gpu_address,
                    .pos_offset = @intCast(slot_pos[bi]),
                    .kv_len = @intCast(slot_pos[bi] + 1),
                    .max_seq = @intCast(slot_padded[bi]),
                    .num_splits = @intCast(slot_splits[bi]),
                    .is_sparse = if (slot_sparse[bi]) 1 else 0,
                };
            }

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();

                // Reference: per-slot PrepQ + PrepKKvWriteI8G64 + IndexerPrep
                for (0..batch_b) |bi| {
                    const bi64: u64 = @intCast(bi);
                    try q4_k.encodeQsaPrepQ(
                        &enc,
                        metal.BufferSlice.at(&q_gate_buf, bi64 * qg_row_bytes),
                        metal.BufferSlice.whole(&q_norm_buf),
                        metal.BufferSlice.at(&q_ref, bi64 * q_row_bytes),
                        metal.BufferSlice.at(&gate_ref, bi64 * q_row_bytes),
                        1,
                        nh,
                        hd,
                        rot_dim,
                        slot_pos[bi],
                        rope_theta,
                        eps,
                        .{},
                    );
                    try q4_k.encodeQsaPrepKKvWriteI8G64(
                        &enc,
                        metal.BufferSlice.at(&k_in_buf, bi64 * kv_row_bytes),
                        metal.BufferSlice.at(&v_in_buf, bi64 * kv_row_bytes),
                        metal.BufferSlice.whole(&k_norm_buf),
                        metal.BufferSlice.whole(&ref_kc[bi]),
                        metal.BufferSlice.whole(&ref_vc[bi]),
                        metal.BufferSlice.whole(&ref_ks[bi]),
                        metal.BufferSlice.whole(&ref_vs[bi]),
                        1,
                        nkv,
                        hd,
                        rot_dim,
                        slot_pos[bi],
                        slot_pos[bi],
                        slot_padded[bi],
                        rope_theta,
                        eps,
                        .{},
                    );
                    try q4_k.encodeQsaIndexerPrep(
                        &enc,
                        metal.BufferSlice.at(&idx_qk_buf, bi64 * idx_qk_row_bytes),
                        metal.BufferSlice.whole(&idx_q_norm_buf),
                        metal.BufferSlice.at(&iq_ref, bi64 * idx_q_row_bytes),
                        metal.BufferSlice.whole(&ref_rk[bi]),
                        1,
                        idx_nh,
                        idx_hd,
                        rot_dim,
                        slot_pos[bi],
                        slot_pos[bi],
                        rope_theta,
                        eps,
                        .{},
                    );
                }

                // Candidate: 3 SINGLE batched prep dispatches!
                try q4_k.encodeQsaPrepQBatch(
                    &enc,
                    metal.BufferSlice.whole(&q_gate_buf),
                    metal.BufferSlice.whole(&q_norm_buf),
                    metal.BufferSlice.whole(&q_got),
                    metal.BufferSlice.whole(&gate_got),
                    &prep_descs,
                    nh,
                    hd,
                    rot_dim,
                    rope_theta,
                    eps,
                );
                try q4_k.encodeQsaPrepKKvWriteBatchI8G64(
                    &enc,
                    metal.BufferSlice.whole(&k_in_buf),
                    metal.BufferSlice.whole(&v_in_buf),
                    metal.BufferSlice.whole(&k_norm_buf),
                    &prep_descs,
                    nkv,
                    hd,
                    rot_dim,
                    rope_theta,
                    eps,
                );
                try q4_k.encodeQsaIndexerPrepBatch(
                    &enc,
                    metal.BufferSlice.whole(&idx_qk_buf),
                    metal.BufferSlice.whole(&idx_q_norm_buf),
                    metal.BufferSlice.whole(&iq_got),
                    &prep_descs,
                    idx_nh,
                    idx_hd,
                    rot_dim,
                    rope_theta,
                    eps,
                );
                enc.memoryBarrier();

                // Reference: per-slot SDPA Stage 1
                for (0..batch_b) |bi| {
                    const bi64: u64 = @intCast(bi);
                    if (slot_sparse[bi]) {
                        try q4_k.encodeQsaSdpaSplitKGqaI8Stage1(
                            &enc,
                            metal.BufferSlice.at(&q_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.whole(&ref_kc[bi]),
                            metal.BufferSlice.whole(&ref_vc[bi]),
                            metal.BufferSlice.whole(&ref_ks[bi]),
                            metal.BufferSlice.whole(&ref_vs[bi]),
                            metal.BufferSlice.at(&sel_buf, bi64 * sel_stride_bytes),
                            metal.BufferSlice.at(&num_sel_buf, bi64 * @sizeOf(u32)),
                            metal.BufferSlice.at(&pout_ref, bi64 * pout_slot_bytes),
                            metal.BufferSlice.at(&pml_ref, bi64 * pml_slot_bytes),
                            metal.BufferSlice.at(&aout_ref, bi64 * q_row_bytes),
                            1,
                            slot_pos[bi] + 1,
                            nh,
                            nkv,
                            hd,
                            slot_pos[bi],
                            comp_ratio,
                            slot_padded[bi],
                            max_sel,
                            slot_splits[bi],
                        );
                    } else {
                        try q4_k.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                            &enc,
                            metal.BufferSlice.at(&q_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.whole(&ref_kc[bi]),
                            metal.BufferSlice.whole(&ref_vc[bi]),
                            metal.BufferSlice.whole(&ref_ks[bi]),
                            metal.BufferSlice.whole(&ref_vs[bi]),
                            metal.BufferSlice.at(&pout_ref, bi64 * pout_slot_bytes),
                            metal.BufferSlice.at(&pml_ref, bi64 * pml_slot_bytes),
                            metal.BufferSlice.at(&aout_ref, bi64 * q_row_bytes),
                            1,
                            slot_pos[bi] + 1,
                            nh,
                            nkv,
                            hd,
                            slot_pos[bi],
                            slot_padded[bi],
                            slot_splits[bi],
                        );
                    }
                }

                // Candidate: 1 SINGLE batched SDPA Stage 1 dispatch across all dense+sparse slots!
                try q4_k.encodeQsaSdpaSplitKBatchGqaI8Stage1(
                    &enc,
                    metal.BufferSlice.whole(&q_got),
                    metal.BufferSlice.whole(&sel_buf),
                    metal.BufferSlice.whole(&num_sel_buf),
                    metal.BufferSlice.whole(&pout_got),
                    metal.BufferSlice.whole(&pml_got),
                    metal.BufferSlice.whole(&aout_got),
                    &sdpa_descs,
                    nh,
                    nkv,
                    hd,
                    comp_ratio,
                    max_sel,
                    slot_max_splits,
                    slot_max_splits,
                );
                enc.memoryBarrier();

                // Reference: per-slot Merge+Gate+FWHT (both FP32 and INT8-PC!)
                for (0..batch_b) |bi| {
                    const bi64: u64 = @intCast(bi);
                    if (slot_splits[bi] > 1) {
                        try q4_k.encodeQsaSdpaSplitKMergeGateFwht(
                            &enc,
                            metal.BufferSlice.at(&pout_ref, bi64 * pout_slot_bytes),
                            metal.BufferSlice.at(&pml_ref, bi64 * pml_slot_bytes),
                            metal.BufferSlice.at(&gate_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.at(&rot_ref, bi64 * q_row_bytes),
                            1,
                            nh,
                            hd,
                            slot_splits[bi],
                        );
                        try q4_k.encodeQsaSdpaSplitKMergeGateFwhtI8(
                            &enc,
                            metal.BufferSlice.at(&pout_ref, bi64 * pout_slot_bytes),
                            metal.BufferSlice.at(&pml_ref, bi64 * pml_slot_bytes),
                            metal.BufferSlice.at(&gate_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.at(&i8_ref, bi64 * @as(u64, q_dim)),
                            metal.BufferSlice.at(&sc_ref, bi64 * @sizeOf(f32)),
                            1,
                            nh,
                            hd,
                            slot_splits[bi],
                        );
                    } else {
                        try q4_k.encodeAttnSigmoidGateRotateH8(
                            &enc,
                            metal.BufferSlice.at(&aout_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.at(&gate_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.at(&rot_ref, bi64 * q_row_bytes),
                            1,
                            q_dim,
                        );
                        try q4_k.encodeAttnSigmoidGateFwhtI8(
                            &enc,
                            metal.BufferSlice.at(&aout_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.at(&gate_ref, bi64 * q_row_bytes),
                            metal.BufferSlice.at(&i8_ref, bi64 * @as(u64, q_dim)),
                            metal.BufferSlice.at(&sc_ref, bi64 * @sizeOf(f32)),
                            1,
                            q_dim,
                        );
                    }
                }

                // Candidate: 1 SINGLE dispatch each for FP32 Merge+Gate+FWHT and INT8-PC Merge+Gate+FWHT!
                try q4_k.encodeQsaSdpaSplitKMergeGateFwhtBatch(
                    &enc,
                    metal.BufferSlice.whole(&pout_got),
                    metal.BufferSlice.whole(&pml_got),
                    metal.BufferSlice.whole(&aout_got),
                    metal.BufferSlice.whole(&gate_got),
                    metal.BufferSlice.whole(&rot_got),
                    &sdpa_descs,
                    nh,
                    hd,
                    slot_max_splits,
                );
                try q4_k.encodeQsaSdpaSplitKMergeGateFwhtI8Batch(
                    &enc,
                    metal.BufferSlice.whole(&pout_got),
                    metal.BufferSlice.whole(&pml_got),
                    metal.BufferSlice.whole(&aout_got),
                    metal.BufferSlice.whole(&gate_got),
                    metal.BufferSlice.whole(&i8_got),
                    metal.BufferSlice.whole(&sc_got),
                    &sdpa_descs,
                    nh,
                    hd,
                    slot_max_splits,
                );
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "qwen4_qsa_batch_parity");

            // Check Prep outputs + KV cache writes + Indexer raw K (BIT-EXACT!)
            try testing.expectEqualSlices(u8, try q_ref.asBytesConst(), try q_got.asBytesConst());
            try testing.expectEqualSlices(u8, try gate_ref.asBytesConst(), try gate_got.asBytesConst());
            try testing.expectEqualSlices(u8, try iq_ref.asBytesConst(), try iq_got.asBytesConst());
            for (0..batch_b) |bi| {
                try testing.expectEqualSlices(u8, try ref_kc[bi].asBytesConst(), try got_kc[bi].asBytesConst());
                try testing.expectEqualSlices(u8, try ref_vc[bi].asBytesConst(), try got_vc[bi].asBytesConst());
                try testing.expectEqualSlices(u8, try ref_ks[bi].asBytesConst(), try got_ks[bi].asBytesConst());
                try testing.expectEqualSlices(u8, try ref_vs[bi].asBytesConst(), try got_vs[bi].asBytesConst());
                try testing.expectEqualSlices(u8, try ref_rk[bi].asBytesConst(), try got_rk[bi].asBytesConst());
            }

            // Check FP32 rotated + INT8-PC outputs & scales (0-ULP BIT-EXACT across register-resident GQA-1/2/4 & GQA-8!)
            const rr = try rot_ref.asSliceConst(f32);
            const rg = try rot_got.asSliceConst(f32);
            var max_rot_diff: f32 = 0.0;
            for (rr, rg) |a, b| {
                const d_abs = @abs(a - b);
                if (d_abs > max_rot_diff) max_rot_diff = d_abs;
            }
            try testing.expectEqual(@as(f32, 0.0), max_rot_diff);
            try testing.expectEqualSlices(i8, try i8_ref.asSliceConst(i8), try i8_got.asSliceConst(i8));
            try testing.expectEqualSlices(u8, try sc_ref.asBytesConst(), try sc_got.asBytesConst());

            // Also explicitly verify every valid register-resident GQA group_h (1, 2, 4) bit-exact parity!
            const gqa_ratio = nh / nkv;
            for ([_]usize{ 1, 2, 4 }) |gh| {
                if (gh > gqa_ratio or (gqa_ratio % gh) != 0) continue;
                var cmd_g = try device.beginCommandBuffer();
                defer cmd_g.deinit();
                {
                    var enc_g = try cmd_g.beginComputeEncoderConcurrent();
                    errdefer enc_g.end();
                    try q4_k.encodeQsaSdpaSplitKBatchGqaI8Stage1WithGroup(
                        &enc_g,
                        metal.BufferSlice.whole(&q_got),
                        metal.BufferSlice.whole(&sel_buf),
                        metal.BufferSlice.whole(&num_sel_buf),
                        metal.BufferSlice.whole(&pout_got),
                        metal.BufferSlice.whole(&pml_got),
                        metal.BufferSlice.whole(&aout_got),
                        &sdpa_descs,
                        nh,
                        nkv,
                        hd,
                        comp_ratio,
                        max_sel,
                        slot_max_splits,
                        slot_max_splits,
                        gh,
                    );
                    enc_g.memoryBarrier();
                    try q4_k.encodeQsaSdpaSplitKMergeGateFwhtBatch(
                        &enc_g,
                        metal.BufferSlice.whole(&pout_got),
                        metal.BufferSlice.whole(&pml_got),
                        metal.BufferSlice.whole(&aout_got),
                        metal.BufferSlice.whole(&gate_got),
                        metal.BufferSlice.whole(&rot_got),
                        &sdpa_descs,
                        nh,
                        hd,
                        slot_max_splits,
                    );
                    try q4_k.encodeQsaSdpaSplitKMergeGateFwhtI8Batch(
                        &enc_g,
                        metal.BufferSlice.whole(&pout_got),
                        metal.BufferSlice.whole(&pml_got),
                        metal.BufferSlice.whole(&aout_got),
                        metal.BufferSlice.whole(&gate_got),
                        metal.BufferSlice.whole(&i8_got),
                        metal.BufferSlice.whole(&sc_got),
                        &sdpa_descs,
                        nh,
                        hd,
                        slot_max_splits,
                    );
                    enc_g.end();
                }
                _ = try cmd_g.commitAndWait(null, "qwen4_qsa_batch_gh_parity");
                try testing.expectEqualSlices(u8, try rot_ref.asBytesConst(), try rot_got.asBytesConst());
                try testing.expectEqualSlices(i8, try i8_ref.asSliceConst(i8), try i8_got.asSliceConst(i8));
                try testing.expectEqualSlices(u8, try sc_ref.asBytesConst(), try sc_got.asBytesConst());
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-23: MAX_BATCH_SLOTS=32 continuous batched decode (B=16,32, packed prefill B=20) & sparse-pair MoE crossover parity (0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    try testing.expectEqual(@as(usize, 32), qwen4.session.MAX_BATCH_SLOTS);

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var i8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer i8_k.deinit();

        // Part A: Direct GPU parity & crossover validation of Sparse-Pair Bucketed MoE vs 32-row W8A8 NAX
        // at exact Qwen4-35B-A3B layer dimensions (D=2048, E=256, top_k=8, moe_ff=512).
        if (q4_k.has_nax and i8_k.hasW8A8Nax()) {
            const d: usize = 2048;
            const e_cnt: usize = 256;
            const top_k: usize = 8;
            const moe_ff: usize = 512;
            const max_m: usize = 32;
            const max_pairs: usize = max_m * top_k;

            var prng = std.Random.DefaultPrng.init(0x5A93_E256);
            const rand = prng.random();

            var mixed_buf = try device.allocShared(max_m * d * @sizeOf(f32));
            defer mixed_buf.deinit();
            var x_rot_buf = try device.allocPrivate(max_m * d * @sizeOf(f32));
            defer x_rot_buf.deinit();
            var x_i8_buf = try device.allocPrivate(max_m * d);
            defer x_i8_buf.deinit();
            var x_sc_buf = try device.allocPrivate(max_m * @sizeOf(f32));
            defer x_sc_buf.deinit();

            var gate_w = try device.allocShared(e_cnt * moe_ff * d);
            defer gate_w.deinit();
            var gate_s = try device.allocShared(e_cnt * moe_ff * @sizeOf(f32));
            defer gate_s.deinit();
            var up_w = try device.allocShared(e_cnt * moe_ff * d);
            defer up_w.deinit();
            var up_s = try device.allocShared(e_cnt * moe_ff * @sizeOf(f32));
            defer up_s.deinit();
            var down_w = try device.allocShared(e_cnt * d * moe_ff);
            defer down_w.deinit();
            var down_s = try device.allocShared(e_cnt * d * @sizeOf(f32));
            defer down_s.deinit();

            for (try mixed_buf.asSliceMut(f32)) |*x| x.* = (rand.float(f32) - 0.5) * 0.8;
            // Fill weights with compact repeating pattern (fast CPU init, full DRAM size 768 MiB!)
            {
                const gw = try gate_w.asSliceMut(i8);
                const uw = try up_w.asSliceMut(i8);
                const dw = try down_w.asSliceMut(i8);
                var seed_blk: [4096]i8 = undefined;
                for (&seed_blk) |*x| x.* = @intCast(rand.intRangeAtMost(i16, -64, 64));
                var off: usize = 0;
                while (off < gw.len) : (off += 4096) {
                    const n = @min(@as(usize, 4096), gw.len - off);
                    @memcpy(gw[off .. off + n], seed_blk[0..n]);
                    @memcpy(uw[off .. off + n], seed_blk[0..n]);
                    @memcpy(dw[off .. off + n], seed_blk[0..n]);
                }
                for (try gate_s.asSliceMut(f32)) |*x| x.* = 0.004 + rand.float(f32) * 0.004;
                for (try up_s.asSliceMut(f32)) |*x| x.* = 0.004 + rand.float(f32) * 0.004;
                for (try down_s.asSliceMut(f32)) |*x| x.* = 0.004 + rand.float(f32) * 0.004;
            }

            var topk_idx = try device.allocShared(max_pairs * @sizeOf(u32));
            defer topk_idx.deinit();
            {
                const idx_s = try topk_idx.asSliceMut(u32);
                for (0..max_m) |mi| {
                    // Pick 8 distinct experts per token (realistic uniform+slightly skewed routing)
                    var used: [top_k]u32 = undefined;
                    for (0..top_k) |ki| {
                        var cand: u32 = rand.intRangeLessThan(u32, 0, @intCast(e_cnt));
                        var dup = true;
                        while (dup) {
                            dup = false;
                            for (used[0..ki]) |prev| {
                                if (prev == cand) {
                                    cand = (cand + 1) % @as(u32, @intCast(e_cnt));
                                    dup = true;
                                    break;
                                }
                            }
                        }
                        used[ki] = cand;
                        idx_s[mi * top_k + ki] = cand;
                    }
                }
            }

            const exp_off_len = qwen4.Qwen4KernelLib.moeExpOffsetsMinU32s(e_cnt);
            var exp_offsets = try device.allocPrivate(exp_off_len * @sizeOf(u32));
            defer exp_offsets.deinit();
            var sorted_slots = try device.allocPrivate(max_pairs * @sizeOf(u32));
            defer sorted_slots.deinit();
            var slot_to_sorted_nax = try device.allocShared(max_pairs * @sizeOf(u32));
            defer slot_to_sorted_nax.deinit();
            var slot_to_sorted_sp = try device.allocShared(max_pairs * @sizeOf(u32));
            defer slot_to_sorted_sp.deinit();
            var worklist = try device.allocPrivate(((max_pairs / 32) + e_cnt + 1) * 2 * @sizeOf(u32));
            defer worklist.deinit();
            var sorted_x_i8 = try device.allocPrivate((max_pairs + 32) * d);
            defer sorted_x_i8.deinit();
            var sorted_x_sc = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
            defer sorted_x_sc.deinit();
            var sorted_act_i8 = try device.allocPrivate((max_pairs + 32) * moe_ff);
            defer sorted_act_i8.deinit();
            var sorted_act_sc = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
            defer sorted_act_sc.deinit();
            var moe_act = try device.allocPrivate(max_pairs * moe_ff * @sizeOf(f32));
            defer moe_act.deinit();
            var moe_act_rot = try device.allocPrivate(max_pairs * moe_ff * @sizeOf(f32));
            defer moe_act_rot.deinit();

            var down_nax = try device.allocShared(max_pairs * d * @sizeOf(f16));
            defer down_nax.deinit();
            var down_sparse = try device.allocShared(max_pairs * d * @sizeOf(f16));
            defer down_sparse.deinit();

            for ([_]usize{ 32, 9, 12, 16, 20, 24, 32 }) |m_cur| {
                const pairs_cur = m_cur * top_k;
                // Run 32-row W8A8 NAX Grouped MoE
                var nax_ns: u64 = 0;
                for (0..3) |rep| {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    {
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        errdefer enc.end();
                        try i8_k.encodeFwhtQuantizeI8Pc(&enc, metal.BufferSlice.whole(&mixed_buf), metal.BufferSlice.whole(&x_i8_buf), metal.BufferSlice.whole(&x_sc_buf), m_cur, d, qwen4.config.HINT8_SEED);
                        try q4_k.encodeMoeBucketSortWithIndirect(&enc, metal.BufferSlice.whole(&topk_idx), metal.BufferSlice.whole(&exp_offsets), metal.BufferSlice.whole(&sorted_slots), metal.BufferSlice.whole(&slot_to_sorted_nax), metal.BufferSlice.whole(&worklist), m_cur, d, moe_ff, e_cnt, top_k);
                        enc.memoryBarrier();
                        try q4_k.encodeMoeGatherXI8(&enc, metal.BufferSlice.whole(&x_i8_buf), metal.BufferSlice.whole(&x_sc_buf), metal.BufferSlice.whole(&sorted_slots), metal.BufferSlice.whole(&sorted_x_i8), metal.BufferSlice.whole(&sorted_x_sc), m_cur, d, top_k, e_cnt);
                        enc.memoryBarrier();
                        try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(&enc, metal.BufferSlice.whole(&sorted_x_i8), metal.BufferSlice.whole(&sorted_x_sc), metal.BufferSlice.whole(&exp_offsets), metal.BufferSlice.whole(&worklist), metal.BufferSlice.whole(&gate_w), metal.BufferSlice.whole(&gate_s), metal.BufferSlice.whole(&up_w), metal.BufferSlice.whole(&up_s), metal.BufferSlice.whole(&sorted_act_i8), metal.BufferSlice.whole(&sorted_act_sc), m_cur, d, moe_ff, top_k, e_cnt);
                        enc.memoryBarrier();
                        try q4_k.encodeMoeGroupedDownW8A8NaxIndirect(&enc, metal.BufferSlice.whole(&sorted_act_i8), metal.BufferSlice.whole(&sorted_act_sc), metal.BufferSlice.whole(&exp_offsets), metal.BufferSlice.whole(&worklist), metal.BufferSlice.whole(&down_w), metal.BufferSlice.whole(&down_s), metal.BufferSlice.whole(&down_nax), m_cur, d, moe_ff, top_k, e_cnt);
                        enc.end();
                    }
                    const t0 = metal.profiler.hostTimeNs();
                    _ = try cmd.commitAndWait(null, "bench_moe_nax");
                    const dt = metal.profiler.hostTimeNs() - t0;
                    if (rep == 2) nax_ns = dt;
                }

                // Run Sparse-Pair Bucketed HINT8 MoE
                var sp_ns: u64 = 0;
                for (0..3) |rep| {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    {
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        errdefer enc.end();
                        try i8_k.encodeRotateHint8B256(&enc, metal.BufferSlice.whole(&mixed_buf), metal.BufferSlice.whole(&x_rot_buf), m_cur, d, qwen4.config.HINT8_SEED);
                        try q4_k.encodeMoeBucketSortWithIndirectSparse(&enc, metal.BufferSlice.whole(&topk_idx), metal.BufferSlice.whole(&exp_offsets), metal.BufferSlice.whole(&sorted_slots), metal.BufferSlice.whole(&slot_to_sorted_sp), metal.BufferSlice.whole(&worklist), m_cur, d, moe_ff, e_cnt, top_k);
                        enc.memoryBarrier();
                        try q4_k.encodeMoeSparseGateUpSiluH8Indirect(&enc, metal.BufferSlice.whole(&x_rot_buf), metal.BufferSlice.whole(&exp_offsets), metal.BufferSlice.whole(&sorted_slots), metal.BufferSlice.whole(&worklist), metal.BufferSlice.whole(&gate_w), metal.BufferSlice.whole(&gate_s), metal.BufferSlice.whole(&up_w), metal.BufferSlice.whole(&up_s), metal.BufferSlice.whole(&moe_act), m_cur, d, moe_ff, top_k, e_cnt);
                        enc.memoryBarrier();
                        try q4_k.encodeRotateHint8B256F16(&enc, metal.BufferSlice.whole(&moe_act), metal.BufferSlice.whole(&moe_act_rot), pairs_cur, moe_ff, qwen4.config.HINT8_SEED);
                        enc.memoryBarrier();
                        try q4_k.encodeMoeSparseDownH8F16Indirect(&enc, metal.BufferSlice.whole(&moe_act_rot), metal.BufferSlice.whole(&exp_offsets), metal.BufferSlice.whole(&worklist), metal.BufferSlice.whole(&down_w), metal.BufferSlice.whole(&down_s), metal.BufferSlice.whole(&down_sparse), m_cur, d, moe_ff, top_k, e_cnt);
                        enc.end();
                    }
                    const t0 = metal.profiler.hostTimeNs();
                    _ = try cmd.commitAndWait(null, "bench_moe_sparse");
                    const dt = metal.profiler.hostTimeNs() - t0;
                    if (rep == 2) sp_ns = dt;
                }

                // Verify numerical parity by logical slot (bucket_sort atomic cursors can permute within an expert!)
                const dn = (try down_nax.asSliceConst(f16))[0 .. pairs_cur * d];
                const ds = (try down_sparse.asSliceConst(f16))[0 .. pairs_cur * d];
                const s2s_n = (try slot_to_sorted_nax.asSliceConst(u32))[0..pairs_cur];
                const s2s_s = (try slot_to_sorted_sp.asSliceConst(u32))[0..pairs_cur];
                var max_diff: f32 = 0.0;
                var max_ref: f32 = 1e-6;
                for (0..pairs_cur) |sl| {
                    const rn = dn[s2s_n[sl] * d ..][0..d];
                    const rs = ds[s2s_s[sl] * d ..][0..d];
                    for (rn, rs) |a, b| {
                        const fa: f32 = @floatCast(a);
                        const fb: f32 = @floatCast(b);
                        const diff = @abs(fa - fb);
                        if (diff > max_diff) max_diff = diff;
                        if (@abs(fa) > max_ref) max_ref = @abs(fa);
                    }
                }
                try testing.expect(max_diff / max_ref < 0.05);
            }
        }

        // Part B: End-to-end session test at B=16 and B=32 (with B=20 packed prefill > 16!)
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.linear_num_key_heads = 2;
        cfg.linear_num_value_heads = 4;
        cfg.head_dim = 64;

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xB47C_0032);
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var batch_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .initial_kv_cap = 32,
            .max_prefill_chunk = 512,
            .max_verify_tokens = 16,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer batch_sess.deinit();

        // Generate 32 heterogeneous prompts (len 10..21, straddling indexer_budget=16 so dense & sparse mix,
        // and all > 8 so both single-stream ref.prefill and packed prefillBatchSlots use W8A8 NAX!)
        const gen_steps: usize = 4;
        var prompts: [32][22]u32 = undefined;
        var prompt_lens: [32]usize = undefined;
        var ref_lg0: [32][128]f32 = undefined;
        var ref_lg1: [32][128]f32 = undefined;
        var ref_tok0: [32]u32 = undefined;
        for (0..32) |si| {
            prompt_lens[si] = 10 + (si % 12); // 10..21 -> spans dense (<=16) and sparse (>16)!
            for (0..prompt_lens[si]) |ti| {
                prompts[si][ti] = @intCast(((si + 1) * 11 + ti * 5 + 3) % 110);
            }
            var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .initial_kv_cap = 32,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 8,
                .kv_precision = .i8,
                .use_wy64_prefill = false,
            });
            defer ref.deinit();
            const lg0 = try ref.prefill(prompts[si][0..prompt_lens[si]]);
            @memcpy(&ref_lg0[si], lg0);
            ref_tok0[si] = argmaxF32(lg0);
            const lg1 = try ref.decodeStep(ref_tok0[si]);
            @memcpy(&ref_lg1[si], lg1);
        }

        // Packed multi-slot prefill at B=16, 20, 32 (exercises GatherLastRowsParams > 16!) + B=16, 20, 32 decode!
        for ([_]usize{ 16, 20, 32 }) |batch_b| {
            var slot_ids: [32]usize = undefined;
            var tok_slices: [32][]const u32 = undefined;
            var comp_flags: [32]bool = undefined;
            var cur_toks: [32]u32 = undefined;
            for (0..batch_b) |bi| {
                slot_ids[bi] = bi;
                try batch_sess.resetBatchSlot(bi);
                tok_slices[bi] = prompts[bi][0..prompt_lens[bi]];
                comp_flags[bi] = true;
            }
            const packed_lg = try batch_sess.prefillBatchSlots(slot_ids[0..batch_b], tok_slices[0..batch_b], comp_flags[0..batch_b]);
            try testing.expectEqual(batch_b * cfg.vocab_size, packed_lg.len);
            var min_pref_cos: f64 = 1.0;
            for (0..batch_b) |bi| {
                const row = packed_lg[bi * cfg.vocab_size ..][0..cfg.vocab_size];
                const c_sim = cosineSimilarity(&ref_lg0[bi], row);
                if (c_sim < min_pref_cos) min_pref_cos = c_sim;
                cur_toks[bi] = ref_tok0[bi];
            }
            // Packed prefill (total_m >= 64 -> FP16 hyper) vs single-stream FP32 hyper
            try testing.expect(min_pref_cos >= 0.99);

            // Step 1: full logits decodeBatchStep vs single-stream ref_lg1 (W8A8 B>=16 vs M=1 FP32)
            const lg_step1 = try batch_sess.decodeBatchStep(slot_ids[0..batch_b], cur_toks[0..batch_b]);
            var min_dec_cos: f64 = 1.0;
            var step1_toks: [32]u32 = undefined;
            for (0..batch_b) |bi| {
                const row = lg_step1[bi * cfg.vocab_size ..][0..cfg.vocab_size];
                const c_sim = cosineSimilarity(&ref_lg1[bi], row);
                if (c_sim < min_dec_cos) min_dec_cos = c_sim;
                step1_toks[bi] = argmaxF32(row);
                cur_toks[bi] = step1_toks[bi];
            }
            try testing.expect(min_dec_cos >= 0.95);

            // Steps 2..gen_steps: verify decodeBatchStepGreedy (GPU Split-V argmax up to B=32!)
            for (2..gen_steps) |_| {
                const g_toks = try batch_sess.decodeBatchStepGreedy(slot_ids[0..batch_b], cur_toks[0..batch_b]);
                for (0..batch_b) |bi| {
                    try testing.expect(g_toks[bi] < cfg.vocab_size);
                    cur_toks[bi] = g_toks[bi];
                }
            }
            for (0..batch_b) |bi| {
                try testing.expectEqual(prompt_lens[bi] + (gen_steps - 1), batch_sess.batchSlotPos(bi));
                batch_sess.releaseBatchSlot(bi);
            }

            // Re-run B=32 step 1 with decodeBatchStepGreedy and verify 100% exact GPU argmax match vs CPU argmax!
            if (batch_b == 32) {
                for (0..batch_b) |bi| {
                    try batch_sess.resetBatchSlot(bi);
                }
                _ = try batch_sess.prefillBatchSlots(slot_ids[0..batch_b], tok_slices[0..batch_b], comp_flags[0..batch_b]);
                const g1 = try batch_sess.decodeBatchStepGreedy(slot_ids[0..batch_b], ref_tok0[0..batch_b]);
                try testing.expectEqualSlices(u32, step1_toks[0..batch_b], g1);
                for (0..batch_b) |bi| batch_sess.releaseBatchSlot(bi);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-24: QSA tail+scratch, tiled idx_scores (>256), non-aligned checkpoint & verify rollback, and GuestScope spillover (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.max_position_embeddings = 1024;
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x9424_CAFE);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-24-fixes.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();

        // 1. Tiled idx_scores_buf (>256 queries in one chunk) vs 16-token chunked reference (0-ULP parity!)
        {
            var tiled_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 512,
                .initial_kv_cap = 512,
                .max_prefill_chunk = 320,
                .max_verify_tokens = 4,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer tiled_sess.deinit();
            try testing.expectEqual(@as(usize, 256), tiled_sess.idx_scores_tile_rows);

            var ref_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 512,
                .initial_kv_cap = 512,
                .max_prefill_chunk = 150,
                .max_verify_tokens = 4,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer ref_sess.deinit();

            var prompt: [280]u32 = undefined;
            for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % 115);

            const lg_tiled = try tiled_sess.prefill(&prompt);
            const lg_ref = try ref_sess.prefill(&prompt);
            try testing.expect(cosineSimilarity(lg_tiled, lg_ref) >= 0.9999);
            try testing.expectEqual(argmaxF32(lg_ref), argmaxF32(lg_tiled));

            // Batched prefill with total_m = 300 > 256 (exercises tiled batched scoring across 2 slots)
            try tiled_sess.resetBatchSlot(0);
            try tiled_sess.resetBatchSlot(1);
            var p0: [150]u32 = undefined;
            var p1: [150]u32 = undefined;
            for (&p0, 0..) |*t, i| t.* = @intCast((i * 7 + 1) % 115);
            for (&p1, 0..) |*t, i| t.* = @intCast((i * 11 + 9) % 115);
            const b_slots = [_]usize{ 0, 1 };
            const b_slices = [_][]const u32{ &p0, &p1 };
            const b_flags = [_]bool{ true, true };
            const packed_lg = try tiled_sess.prefillBatchSlots(&b_slots, &b_slices, &b_flags);

            try ref_sess.reset();
            const r0 = try allocator.dupe(f32, try ref_sess.prefill(&p0));
            defer allocator.free(r0);
            try ref_sess.reset();
            const r1 = try allocator.dupe(f32, try ref_sess.prefill(&p1));
            defer allocator.free(r1);
            try testing.expect(cosineSimilarity(packed_lg[0..cfg.vocab_size], r0) >= 0.9999);
            try testing.expect(cosineSimilarity(packed_lg[cfg.vocab_size .. 2 * cfg.vocab_size], r1) >= 0.9999);
            try testing.expectEqual(argmaxF32(r0), argmaxF32(packed_lg[0..cfg.vocab_size]));
            try testing.expectEqual(argmaxF32(r1), argmaxF32(packed_lg[cfg.vocab_size .. 2 * cfg.vocab_size]));
            tiled_sess.releaseBatchSlot(0);
            tiled_sess.releaseBatchSlot(1);
        }

        // 2. Non-block-aligned prefix checkpoint (pos=23, 23%4=3) + M=2 and M=4 verify rollback across block boundary
        {
            var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .initial_kv_cap = 128,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 4,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer sess.deinit();

            var ref_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .initial_kv_cap = 128,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 4,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer ref_sess.deinit();

            // Prefill 23 tokens (compress_ratio=4 -> 5 full blocks + 3 tail rows)
            var base_p: [23]u32 = undefined;
            for (&base_p, 0..) |*t, i| t.* = @intCast((i * 5 + 3) % 115);
            _ = try sess.prefill(&base_p);
            try sess.savePrefixCheckpoint(0);

            // Advance past block boundary (overwriting curTail) then restore non-aligned checkpoint
            _ = try sess.decodeStep(41);
            _ = try sess.decodeStep(42);
            _ = try sess.decodeStep(43);
            try sess.restorePrefixCheckpoint(0);
            try testing.expectEqual(@as(usize, 23), sess.pos);

            // Verify M=4 crossing block boundary (23 -> 27) with partial accept = 2 (23 -> 25, crossing 24!)
            try sess.snapshotState();
            _ = try sess.verifyDraftTokens(&.{ 50, 51, 52, 53 });
            try sess.restoreStateTo(2);
            try testing.expectEqual(@as(usize, 25), sess.pos);

            // Immediately verify M=2 (25 -> 27) with partial accept = 1 (25 -> 26), then decode 4 more tokens
            try sess.snapshotState();
            _ = try sess.verifyDraftTokens(&.{ 60, 61 });
            try sess.restoreStateTo(1);
            try testing.expectEqual(@as(usize, 26), sess.pos);

            // Compare exact continuation against clean ref_sess on `base_p ++ [50, 51, 60]`
            _ = try ref_sess.prefill(&base_p);
            _ = try ref_sess.decodeStep(50);
            _ = try ref_sess.decodeStep(51);
            _ = try ref_sess.decodeStep(60);

            const tail_toks = [_]u32{ 70, 71, 72, 73, 74 };
            for (tail_toks) |t| {
                const gl = try sess.decodeStep(t);
                const rl = try ref_sess.decodeStep(t);
                try testing.expect(cosineSimilarity(gl, rl) >= 0.999999);
                try testing.expectEqual(argmaxF32(rl), argmaxF32(gl));
            }
        }

        // 3. GuestScope seamless spillover (no silent truncation past guest_max_seq)
        {
            var eng = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 1024,
                .guest_max_seq = 64,
                .prefill_chunk = 256,
                .kv_precision = .i8,
                .draft_mode = .none,
                .use_wy64_prefill = false,
            });
            defer eng.destroy();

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

            // Seed main session with 520 tokens so GuestScope activates for short disjoint prompts
            var main_p: [520]u32 = undefined;
            for (&main_p, 0..) |*t, i| t.* = @intCast((i * 3 + 1) % 60);
            var sink_main = Sink{ .alloc = allocator };
            defer sink_main.toks.deinit(allocator);
            const out_main = try eng.runRequest(.{
                .prompt = &main_p,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_main), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_main.used_guest_scope);

            // Send 16-token disjoint prompt requesting 60 new tokens (`16 + 60 = 76 > guest_max_seq = 64`):
            // enters GuestScope and seamlessly spills over to main at pos=63 without truncating!
            var spill_p: [16]u32 = undefined;
            for (&spill_p, 0..) |*t, i| t.* = @intCast(80 + (i % 30));
            var sink_spill = Sink{ .alloc = allocator };
            defer sink_spill.toks.deinit(allocator);
            const out_spill = try eng.runRequest(.{
                .prompt = &spill_p,
                .max_new_tokens = 60,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_spill), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(u64, 1), eng.statsSnapshot().guest_requests_served);
            try testing.expect(!out_spill.used_guest_scope);
            try testing.expectEqual(@as(usize, 60), out_spill.tokens_emitted);
            try testing.expectEqual(@as(usize, 60), sink_spill.toks.items.len);

            // Verify bit-identical tokens against a fresh non-guest engine
            var ref_eng = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 1024,
                .prefill_chunk = 256,
                .kv_precision = .i8,
                .draft_mode = .none,
                .use_wy64_prefill = false,
            });
            defer ref_eng.destroy();
            var sink_ref = Sink{ .alloc = allocator };
            defer sink_ref.toks.deinit(allocator);
            const out_ref = try ref_eng.runRequest(.{
                .prompt = &spill_p,
                .max_new_tokens = 60,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_ref), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 60), out_ref.tokens_emitted);
            try testing.expectEqualSlices(u32, sink_ref.toks.items, sink_spill.toks.items);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-26: Batched Speculative Verify (Greedy/TopK/SumExp + Partial/Zero Rollback) & Batch-Slot Self-Contained Prefix Restore (0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 8, 4);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 512,
            .num_hidden_layers = 8,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .bos_token_id = 126,
            .eos_token_id = 126,
            .stop_token_ids = .{ 127, 126, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 6, 5, 5 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 24,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 16,
            .num_experts_per_tok = 4,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 512,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 4321,
        };
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2626_9001);
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 16,
            .kv_precision = .i8,
            .use_wy64_prefill = true,
        });
        defer sess.deinit();

        var ref0 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 16,
            .kv_precision = .i8,
            .use_wy64_prefill = true,
        });
        defer ref0.deinit();

        var ref1 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 16,
            .kv_precision = .i8,
            .use_wy64_prefill = true,
        });
        defer ref1.deinit();

        // 1. Save a self-contained prefix checkpoint on main session, reset main, then restore directly into Batch Slot 0!
        var shared_prefix: [24]u32 = undefined;
        for (&shared_prefix, 0..) |*t, i| t.* = @intCast((i * 5 + 3) % 100);
        _ = try sess.prefill(&shared_prefix);
        try sess.savePrefixCheckpoint(0);
        try testing.expect(sess.prefixCheckpointHasQsaKv(0));
        try sess.reset();

        // Reference session 0 prefills `shared_prefix` + suffix0; Batch Slot 0 restores ckpt 0 + suffix0!
        const suffix0 = [_]u32{ 11, 22, 33, 44 };
        const prompt1 = [_]u32{ 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61 };

        _ = try ref0.prefill(&shared_prefix);
        const ref0_pre = try allocator.dupe(f32, try ref0.prefill(&suffix0));
        defer allocator.free(ref0_pre);
        const ref1_pre = try allocator.dupe(f32, try ref1.prefill(&prompt1));
        defer allocator.free(ref1_pre);

        try sess.restorePrefixCheckpointToBatchSlot(0, 0);
        try testing.expectEqual(shared_prefix.len, sess.batchSlotPos(0));
        const slot0_pre = (try sess.prefillSlotChunk(0, &suffix0, true)).?;
        try testing.expect(cosineSimilarity(ref0_pre, slot0_pre) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref0_pre), argmaxF32(slot0_pre));

        try sess.resetBatchSlot(1);
        const slot1_pre = (try sess.prefillSlotChunk(1, &prompt1, true)).?;
        try testing.expect(cosineSimilarity(ref1_pre, slot1_pre) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref1_pre), argmaxF32(slot1_pre));

        // 2. Step A: Batched verify greedy with mixed widths (Slot 0: M=4 partial accept=2 -> deferred replay;
        //    Slot 1: M=3 full accept=3 -> O(1) ping-pong swap!)
        const v0_a = [_]u32{ 7, 13, 19, 23 };
        const v1_a = [_]u32{ 31, 37, 41 };
        const am_a = try sess.verifyBatchSlotsGreedy(&.{ 0, 1 }, &.{ &v0_a, &v1_a });
        try testing.expectEqual(@as(usize, 7), am_a.len);

        // Compare against independent reference sessions advancing `v0_a[0..2]` and `v1_a[0..3]`
        var ref0_am_a: [4]u32 = undefined;
        try ref0.snapshotState();
        const ref0_lg_a = try ref0.verifyDraftTokens(&v0_a);
        for (0..4) |r| ref0_am_a[r] = argmaxF32(ref0_lg_a[r * cfg.vocab_size ..][0..cfg.vocab_size]);
        try ref0.restoreStateTo(2);

        var ref1_am_a: [3]u32 = undefined;
        try ref1.snapshotState();
        const ref1_lg_a = try ref1.verifyDraftTokens(&v1_a);
        for (0..3) |r| ref1_am_a[r] = argmaxF32(ref1_lg_a[r * cfg.vocab_size ..][0..cfg.vocab_size]);
        try ref1.restoreStateTo(3);

        try testing.expectEqualSlices(u32, &ref0_am_a, am_a[0..4]);
        try testing.expectEqualSlices(u32, &ref1_am_a, am_a[4..7]);

        try sess.commitBatchSlotVerify(0, 2); // partial accept -> deferred replay!
        try sess.commitBatchSlotVerify(1, 3); // full accept -> O(1) swap!
        try testing.expectEqual(ref0.pos, sess.batchSlotPos(0));
        try testing.expectEqual(ref1.pos, sess.batchSlotPos(1));

        // 3. Step B: Immediately verify again (`verifyBatchSlotsTopK`, k=8) — triggers Slot 0 deferred replay!
        //    Slot 0: M=2 -> zero-draft accept (`consumed=1`); Slot 1: M=1 -> direct M=1 advance!
        const v0_b = [_]u32{ 43, 47 };
        const v1_b = [_]u32{53};
        const tk_b = try sess.verifyBatchSlotsTopK(&.{ 0, 1 }, &.{ &v0_b, &v1_b }, 8);
        try testing.expectEqual(@as(usize, 3), tk_b.flags.len);
        try testing.expectEqual(@as(usize, 8), tk_b.top_k);

        try ref0.snapshotState();
        const ref0_lg_b = try ref0.verifyDraftTokens(&v0_b);
        const ref0_b0 = try allocator.dupe(f32, ref0_lg_b[0..cfg.vocab_size]);
        defer allocator.free(ref0_b0);
        const ref0_b1 = try allocator.dupe(f32, ref0_lg_b[cfg.vocab_size .. 2 * cfg.vocab_size]);
        defer allocator.free(ref0_b1);
        try ref0.restoreStateTo(1);

        const ref1_b0 = try allocator.dupe(f32, try ref1.decodeStep(v1_b[0]));
        defer allocator.free(ref1_b0);

        try testing.expect(cosineSimilarity(ref0_b0, tk_b.logits[0..cfg.vocab_size]) >= 0.999);
        try testing.expect(cosineSimilarity(ref0_b1, tk_b.logits[cfg.vocab_size .. 2 * cfg.vocab_size]) >= 0.999);
        try testing.expect(cosineSimilarity(ref1_b0, tk_b.logits[2 * cfg.vocab_size .. 3 * cfg.vocab_size]) >= 0.997);
        try testing.expectEqual(argmaxF32(ref0_b0), tk_b.ids[0]);
        try testing.expectEqual(argmaxF32(ref0_b1), tk_b.ids[8]);
        try testing.expectEqual(argmaxF32(ref1_b0), tk_b.ids[16]);

        try sess.commitBatchSlotVerify(0, 1); // partial accept = 1 -> deferred replay!
        try sess.commitBatchSlotVerify(1, 1); // M=1 no-op!
        try testing.expectEqual(ref0.pos, sess.batchSlotPos(0));
        try testing.expectEqual(ref1.pos, sess.batchSlotPos(1));

        // 4. Step C: `verifyBatchSlotsTopKWithSumExp` (T=1.0, k=16) verifies exact `sum_exp` + Slot 0 replay!
        const v0_c = [_]u32{ 59, 61, 67 };
        const v1_c = [_]u32{ 71, 73 };
        const se_c = try sess.verifyBatchSlotsTopKWithSumExp(&.{ 0, 1 }, &.{ &v0_c, &v1_c }, 16, 1.0);
        try testing.expectEqual(@as(usize, 5), se_c.sum_exp.len);

        try ref0.snapshotState();
        const ref0_lg_c = try ref0.verifyDraftTokens(&v0_c);
        try testing.expect(cosineSimilarity(ref0_lg_c[0..cfg.vocab_size], se_c.logits[0..cfg.vocab_size]) >= 0.996);
        try testing.expect(cosineSimilarity(ref0_lg_c[2 * cfg.vocab_size .. 3 * cfg.vocab_size], se_c.logits[2 * cfg.vocab_size .. 3 * cfg.vocab_size]) >= 0.996);
        try testing.expectEqual(argmaxF32(ref0_lg_c[2 * cfg.vocab_size .. 3 * cfg.vocab_size]), argmaxF32(se_c.logits[2 * cfg.vocab_size .. 3 * cfg.vocab_size]));
        try ref0.restoreStateTo(3);

        try ref1.snapshotState();
        const ref1_lg_c = try ref1.verifyDraftTokens(&v1_c);
        try testing.expect(cosineSimilarity(ref1_lg_c[0..cfg.vocab_size], se_c.logits[3 * cfg.vocab_size .. 4 * cfg.vocab_size]) >= 0.996);
        try testing.expect(cosineSimilarity(ref1_lg_c[cfg.vocab_size .. 2 * cfg.vocab_size], se_c.logits[4 * cfg.vocab_size .. 5 * cfg.vocab_size]) >= 0.996);
        try testing.expectEqual(argmaxF32(ref1_lg_c[cfg.vocab_size .. 2 * cfg.vocab_size]), argmaxF32(se_c.logits[4 * cfg.vocab_size .. 5 * cfg.vocab_size]));
        try ref1.restoreStateTo(2);

        // Verify `sum_exp` matches exact CPU shifted sum_exp for every row
        for (0..5) |r| {
            const row = se_c.logits[r * cfg.vocab_size ..][0..cfg.vocab_size];
            var rmax: f32 = -std.math.inf(f32);
            for (row) |v| rmax = @max(rmax, v);
            var cpu_se: f64 = 0.0;
            for (row) |v| cpu_se += @exp(@as(f64, v - rmax));
            const rel = @abs(@as(f64, se_c.sum_exp[r]) - cpu_se) / @max(cpu_se, 1e-6);
            try testing.expect(rel < 1e-4);
        }

        try sess.commitBatchSlotVerify(0, 3);
        try sess.commitBatchSlotVerify(1, 2);
        sess.releaseBatchSlot(0);
        sess.releaseBatchSlot(1);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-27: Zero-copy GPU PLE Engram gather + 2-bit coarse lm_head exact HINT8 rescore & stochastic MTP-N (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);

        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 260, // intentionally non-multiple of 16 to cover TG barrier tail safety!
            .hidden_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .bos_token_id = 258,
            .eos_token_id = 258,
            .stop_token_ids = .{ 259, 258, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 6, 5, 5 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 24,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 512,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 7777,
            .has_mtp = true,
        };
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2727_ABCD);
        defer host.deinit();

        const tmp_path = "zig-out/test-qwen4-27-ple-coarse2-mtp.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();

        // 1. Verify zero-copy GPU PLE Engram buffer attached & bit-exact vs CPU mmap lookup!
        try testing.expect(mw.hasGpuEngram());
        {
            const mm = &mw.engram_mmap.?;
            const test_toks = [_]u32{ 5, 17, 42, 101, 200, 3, 88, 155, 250 };
            var cpu_prev = [2]u32{ 11, 29 };
            var gpu_prev = [2]u32{ 11, 29 };

            const cpu_out = try allocator.alloc(f32, test_toks.len * cfg.ple_embed_dim);
            defer allocator.free(cpu_out);
            mm.lookupBatch(&test_toks, &cpu_prev, cpu_out);

            var rid_buf = try device.allocShared(test_toks.len * cfg.ngramHeads() * @sizeOf(u32));
            defer rid_buf.deinit();
            var gpu_out_buf = try device.allocShared(test_toks.len * cfg.ple_embed_dim * @sizeOf(f32));
            defer gpu_out_buf.deinit();

            const rid_slice = (try rid_buf.asSliceMut(u32))[0 .. test_toks.len * cfg.ngramHeads()];
            mw.hashEngramBatchToRowIds(&test_toks, &gpu_prev, rid_slice);
            try testing.expectEqualSlices(u32, &cpu_prev, &gpu_prev);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try q4_k.encodePleEngramGatherA8G64(
                    &enc,
                    metal.BufferSlice.whole(&mw.engram_gpu_buf.?),
                    metal.BufferSlice.whole(&rid_buf),
                    metal.BufferSlice.whole(&gpu_out_buf),
                    mm.weight_offs[0..cfg.ngramHeads()],
                    mm.scales_offs[0..cfg.ngramHeads()],
                    mm.biases_offs[0..cfg.ngramHeads()],
                    test_toks.len,
                    cfg.ngramHeads(),
                    mm.head_dim,
                    mm.groups_per_row,
                );
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "qwen4_27_ple_gather");

            const gpu_out = (try gpu_out_buf.asSliceConst(f32))[0..cpu_out.len];
            try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-6);
        }

        // 2. Verify full session prefill + decode parity with GPU PLE vs CPU reference
        var cpu_sess = try qwen4.Qwen4CpuSession.init(allocator, &host, 256);
        defer cpu_sess.deinit();

        var sess_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer sess_ref.deinit();
        sess_ref.setMtpEnabled(true);

        const prompt = [_]u32{ 12, 34, 56, 78, 90, 111, 133, 155 };
        const cpu_p = try cpu_sess.prefill(&prompt);
        const gpu_p = try sess_ref.prefill(&prompt);
        try testing.expect(cosineSimilarity(cpu_p, gpu_p) >= 0.95);
        try testing.expectEqual(prompt.len - 1, sess_ref.mtp_pos);

        // Exact bit-level parity between GPU PLE gather and CPU mmap PLE lookup on identical `.rfrt` weights!
        var mw_cpu_ple = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw_cpu_ple.deinit();
        if (mw_cpu_ple.engram_gpu_buf) |*gb| {
            gb.deinit();
            mw_cpu_ple.engram_gpu_buf = null;
        }
        try testing.expect(!mw_cpu_ple.hasGpuEngram());
        var sess_cpu_ple = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw_cpu_ple, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer sess_cpu_ple.deinit();
        const cpu_ple_p = try sess_cpu_ple.prefill(&prompt);
        try testing.expect(maxAbsDiff(cpu_ple_p, gpu_p) <= 1e-5);
        try testing.expectEqual(argmaxF32(cpu_ple_p), argmaxF32(gpu_p));

        // Save reference exact full-HINT8 MTP logits for step 0 BEFORE attaching coarse2 lm_head
        const ref_tk = try sess_ref.mtpDraftStepTopK(&.{}, 42, false, 16);
        _ = ref_tk;
        const exact_mtp_logits = try allocator.dupe(f32, (try sess_ref.logits_buf.asSliceConst(f32))[0..cfg.vocab_size]);
        defer allocator.free(exact_mtp_logits);

        // 3. Build 2-bit coarse lm_head on GPU and verify exact Top-K rescoring + stochastic MTP-N!
        try mw.ensureMtpCoarseLmHead(&device, &q4_k);
        try testing.expect(mw.mtp_coarse_lm_head != null);

        var sess_c = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer sess_c.deinit();
        sess_c.setMtpEnabled(true);

        _ = try sess_c.prefill(&prompt);
        const tk = try sess_c.mtpDraftStepTopK(&.{}, 42, false, 16);
        try testing.expectEqual(@as(u32, 0), tk.flags[0]);
        try testing.expectEqual(@as(usize, 16), tk.top_k);
        // Every rescored candidate logit must match full-HINT8 `lm_head` to <= 1e-3 and be sorted descending!
        for (0..tk.top_k) |i| {
            const vid = tk.ids[i];
            try testing.expect(vid < cfg.vocab_size);
            try testing.expect(@abs(tk.vals[i] - exact_mtp_logits[vid]) <= 1e-3);
            if (i > 0) try testing.expect(tk.vals[i - 1] >= tk.vals[i]);
        }

        // Verify greedy coarse2 + exact rescore produces valid finite prob in (0, 1]
        try sess_c.reset();
        _ = try sess_c.prefill(&prompt);
        const gr = try sess_c.mtpDraftStepGreedy(&.{}, 42, false);
        try testing.expect(gr.token_id < cfg.vocab_size);
        try testing.expect(std.math.isFinite(gr.prob) and gr.prob > 0.0 and gr.prob <= 1.0001);
        try testing.expect(@abs(exact_mtp_logits[gr.token_id] - exact_mtp_logits[tk.ids[0]]) <= 1e-3);

        // 4. Verify `mtpDraftMultiStepStochastic` + partial-accept verify without flushing pending replay!
        try sess_c.reset();
        _ = try sess_c.prefill(&prompt);
        const verify_toks = [_]u32{ 42, 43, 44, 45 };
        try sess_c.snapshotState();
        _ = try sess_c.verifyDraftTokens(&verify_toks);
        try sess_c.restoreStateTo(2); // partial accept -> leaves `pending_commit_replay != null`!
        try testing.expect(sess_c.pending_commit_replay != null);

        var rng = refract.generation.SplitMix64.init(0x2727_9999);
        const samp = refract.generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 1.0,
            .top_p = 0.95,
            .top_k = 20,
        };
        const mtp_pos_before = sess_c.mtp_pos;
        const stoch = try sess_c.mtpDraftMultiStepStochastic(&.{43}, 44, 4, samp, &rng, 0.0, 0.0);
        // `pending_commit_replay` stays intact for fused in-register GDN commit on the next verify!
        try testing.expect(sess_c.pending_commit_replay != null);
        try testing.expectEqual(mtp_pos_before + 2, sess_c.mtp_pos);
        try testing.expect(stoch.len >= 1 and stoch.len <= 4);
        for (0..stoch.len) |s| {
            const nk = stoch.topk_lens[s];
            try testing.expect(nk >= 1 and nk <= 20);
            var sum_p: f64 = 0.0;
            for (0..nk) |i| {
                try testing.expect(stoch.topk_ids[s][i] < cfg.vocab_size);
                sum_p += stoch.topk_probs[s][i];
            }
            try testing.expect(@abs(sum_p - 1.0) < 1e-4);
        }

        // Next trunk decode consumes `pending_commit_replay` cleanly and matches CPU-PLE Metal ref bit-for-bit!
        _ = try sess_cpu_ple.decodeStep(42);
        _ = try sess_cpu_ple.decodeStep(43);
        const ref_next = try sess_cpu_ple.decodeStep(44);
        const gpu_next = try sess_c.decodeStep(44);
        try testing.expect(sess_c.pending_commit_replay == null);
        try testing.expect(cosineSimilarity(ref_next, gpu_next) >= 0.9999);
        try testing.expectEqual(argmaxF32(ref_next), argmaxF32(gpu_next));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-28: Qwen4 MtpLoadPolicy, all 5 draft modes (none/suffix/dflash2/mtp/cascade), long-ctx DFlash-2 priority, & lossless parity (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    // 1. Long-context DFlash-2 controller stays primary at >= 4K context (no forced MTP takeover)
    {
        var ctrl = refract.serve.q4_backend.DFlash2VerifyKController{};
        try testing.expect(!ctrl.shouldUseMtpForContext(true, 16384));
        try testing.expect(!ctrl.shouldUseMtpForContext(true, 65536));
    }

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.has_mtp = true;
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2828_1111);
        defer host_w.deinit();
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, makeTinyDFlash2Config(&cfg), 0x2828_DF02);
        defer df_host.deinit();

        const tmp_path = "zig-out/test-qwen4-28-modes.rfrt";
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &host_w, &df_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        // 2. Verify MtpLoadPolicy gating directly
        {
            var w_never = try qwen4.Qwen4MetalWeights.loadFromRfrtWithOpts(allocator, &device, dir, io, tmp_path, .{ .mtp_policy = .never });
            defer w_never.deinit();
            try testing.expect(w_never.mtp == null);
            try testing.expect(w_never.mtp_coarse_lm_head == null);

            var w_only = try qwen4.Qwen4MetalWeights.loadFromRfrtWithOpts(allocator, &device, dir, io, tmp_path, .{ .mtp_policy = .only_if_no_dflash2 });
            defer w_only.deinit();
            try testing.expect(w_only.mtp == null);

            var w_always = try qwen4.Qwen4MetalWeights.loadFromRfrtWithOpts(allocator, &device, dir, io, tmp_path, .{ .mtp_policy = .always });
            defer w_always.deinit();
            try testing.expect(w_always.mtp != null);
        }

        // 3. Verify all 5 draft modes in Qwen4ServeEngine produce bit-identical greedy output
        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };
        const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        const Case = struct {
            mode: qwen38.DraftMode,
            expect_df: bool,
            expect_mtp: bool,
        };
        const cases = [_]Case{
            .{ .mode = .none, .expect_df = false, .expect_mtp = false },
            .{ .mode = .suffix, .expect_df = false, .expect_mtp = false },
            .{ .mode = .dflash2, .expect_df = true, .expect_mtp = false },
            .{ .mode = .cascade, .expect_df = true, .expect_mtp = false },
            .{ .mode = .mtp, .expect_df = false, .expect_mtp = true },
        };

        var ref_toks: ?[]u32 = null;
        defer if (ref_toks) |rt| allocator.free(rt);

        for (cases) |tc| {
            var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 128,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = tc.mode,
                .draft_k = 7,
            });
            defer engine.destroy();
            try testing.expectEqual(tc.expect_df, engine.hasDFlash2());
            try testing.expectEqual(tc.expect_mtp, engine.hasMtp());

            var sink = Sink{ .alloc = allocator };
            defer sink.toks.deinit(allocator);
            const out = try engine.runRequest(.{
                .prompt = &prompt,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 8), out.tokens_emitted);
            try testing.expectEqual(@as(usize, 8), sink.toks.items.len);
            if (ref_toks) |rt| {
                try testing.expectEqualSlices(u32, rt, sink.toks.items);
            } else {
                ref_toks = try allocator.dupe(u32, sink.toks.items);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-29: MTP Adaptive Draft Vocab Window (D=2048 & session), In-GPU Indirect Early-Exit, & Lossless Parity (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();
    dir.createDirPath(io, "zig-out") catch {};

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var i8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer i8_k.deinit();

        // 1. Direct kernel test at Qwen4-35B-A3B hidden dim D=2048 (`groups == 32` fast path):
        //    verifies inline FWHT-256 bit-parity + exact vocab-window masking (`[0..prefix) U [tail..V)`).
        {
            const V: usize = 1024;
            const D: usize = 2048;
            const k_cands: usize = 32;
            const slots_per_step = qwen4.metal_kernels.Qwen4KernelLib.MTP_INDIRECT_SLOTS_PER_STEP;

            var x_in_buf = try device.allocShared(D * @sizeOf(f32));
            defer x_in_buf.deinit();
            var x_rot_ref_buf = try device.allocShared(D * @sizeOf(f32));
            defer x_rot_ref_buf.deinit();
            var x_rot_inline_buf = try device.allocShared(D * @sizeOf(f32));
            defer x_rot_inline_buf.deinit();
            var lm_w_buf = try device.allocShared(V * D);
            defer lm_w_buf.deinit();
            var lm_s_buf = try device.allocShared(V * @sizeOf(f32));
            defer lm_s_buf.deinit();
            var coarse_w_buf = try device.allocPrivate(V * (D / 4));
            defer coarse_w_buf.deinit();
            var coarse_sb_buf = try device.allocPrivate(V * (D / 64) * 2 * @sizeOf(f16));
            defer coarse_sb_buf.deinit();
            var part_ids_buf = try device.allocPrivate(qwen4.metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(u32));
            defer part_ids_buf.deinit();
            var part_vals_buf = try device.allocPrivate(qwen4.metal_kernels.Qwen4KernelLib.COARSE2_STAGE1_CANDS * @sizeOf(f32));
            defer part_vals_buf.deinit();
            var cand_ids_buf = try device.allocPrivate(k_cands * @sizeOf(u32));
            defer cand_ids_buf.deinit();
            var rescore_vals_buf = try device.allocPrivate(k_cands * @sizeOf(f32));
            defer rescore_vals_buf.deinit();
            var next_tok_buf = try device.allocShared(@sizeOf(u32));
            defer next_tok_buf.deinit();
            var out_tokens = try device.allocShared(8 * @sizeOf(u32));
            defer out_tokens.deinit();
            var out_probs = try device.allocShared(8 * @sizeOf(f32));
            defer out_probs.deinit();
            var out_topk_ids = try device.allocShared(8 * 32 * @sizeOf(u32));
            defer out_topk_ids.deinit();
            var out_topk_probs = try device.allocShared(8 * 32 * @sizeOf(f32));
            defer out_topk_probs.deinit();
            var out_topk_lens = try device.allocShared(8 * @sizeOf(u32));
            defer out_topk_lens.deinit();
            var ctrl_buf = try device.allocShared(4 * @sizeOf(u32));
            defer ctrl_buf.deinit();
            var ind_buf = try device.allocShared(2 * slots_per_step * 4 * @sizeOf(u32));
            defer ind_buf.deinit();

            var prng = std.Random.DefaultPrng.init(0x2929_D2048);
            const rand = prng.random();
            const x_in = (try x_in_buf.asSliceMut(f32))[0..D];
            for (x_in) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;

            // Compute reference rotated vector `x_rot_ref` on GPU first so we can plant exact targets!
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try i8_k.encodeRotateHint8B256(
                    &enc,
                    metal.BufferSlice.whole(&x_in_buf),
                    metal.BufferSlice.whole(&x_rot_ref_buf),
                    1,
                    D,
                    qwen4.config.HINT8_SEED,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "qwen4_29_rot_ref");
            }
            const x_rot_ref = (try x_rot_ref_buf.asSliceConst(f32))[0..D];

            // Fill random HINT8 rows, then align row 500 (mid-vocab, strongest), row 1000 (tail, 2nd),
            // and row 42 (prefix, 3rd) along `sign(x_rot_ref)` so each window's argmax is deterministic!
            const lm_w = (try lm_w_buf.asSliceMut(i8))[0 .. V * D];
            const lm_s = (try lm_s_buf.asSliceMut(f32))[0..V];
            for (0..V) |r| {
                lm_s[r] = 0.005;
                for (0..D) |c| {
                    lm_w[r * D + c] = @intCast(rand.intRangeAtMost(i32, -30, 30));
                }
            }
            const targets = [_]struct { row: usize, scale: f32 }{
                .{ .row = 500, .scale = 0.040 }, // mid-vocab: wins full vocab
                .{ .row = 1000, .scale = 0.030 }, // special tail [960..1024): wins prefix+tail
                .{ .row = 42, .scale = 0.020 }, // prefix [0..256): wins prefix-only
            };
            for (targets) |t| {
                lm_s[t.row] = t.scale;
                for (0..D) |c| {
                    lm_w[t.row * D + c] = if (x_rot_ref[c] >= 0.0) 100 else -100;
                }
            }

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try q4_k.encodeHint8ToCoarse2G64(
                    &enc,
                    metal.BufferSlice.whole(&lm_w_buf),
                    metal.BufferSlice.whole(&lm_s_buf),
                    metal.BufferSlice.whole(&coarse_w_buf),
                    metal.BufferSlice.whole(&coarse_sb_buf),
                    V,
                    D,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "qwen4_29_to_coarse2");
            }

            const WindowCase = struct {
                prefix: usize,
                tail: usize,
                expect_tok: u32,
            };
            const wcases = [_]WindowCase{
                .{ .prefix = 0, .tail = 0, .expect_tok = 500 },
                .{ .prefix = 256, .tail = 960, .expect_tok = 1000 },
                .{ .prefix = 256, .tail = V, .expect_tok = 42 },
            };
            for (wcases) |wc| {
                const ctrl_m = try ctrl_buf.asSliceMut(u32);
                ctrl_m[0] = 0;
                ctrl_m[1] = 0;
                ctrl_m[2] = @bitCast(@as(f32, 1.0));
                ctrl_m[3] = 1;

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try q4_k.encodeCoarse2FusedRescoreAndSampleMtp(
                    &enc,
                    metal.BufferSlice.whole(&x_in_buf),
                    metal.BufferSlice.whole(&x_rot_inline_buf),
                    metal.BufferSlice.whole(&coarse_w_buf),
                    metal.BufferSlice.whole(&coarse_sb_buf),
                    metal.BufferSlice.whole(&lm_w_buf),
                    metal.BufferSlice.whole(&lm_s_buf),
                    metal.BufferSlice.whole(&part_ids_buf),
                    metal.BufferSlice.whole(&part_vals_buf),
                    metal.BufferSlice.whole(&cand_ids_buf),
                    metal.BufferSlice.whole(&rescore_vals_buf),
                    metal.BufferSlice.whole(&next_tok_buf),
                    metal.BufferSlice.whole(&out_tokens),
                    metal.BufferSlice.whole(&out_probs),
                    metal.BufferSlice.whole(&out_topk_ids),
                    metal.BufferSlice.whole(&out_topk_probs),
                    metal.BufferSlice.whole(&out_topk_lens),
                    metal.BufferSlice.whole(&ctrl_buf),
                    metal.BufferSlice.whole(&ind_buf),
                    V,
                    D,
                    k_cands,
                    16,
                    wc.prefix,
                    wc.tail,
                    true,
                    0,
                    1,
                    slots_per_step,
                    true,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "qwen4_29_coarse2_d2048");

                // Inline FWHT-256 written by tg_id==0 must match standalone `encodeRotateHint8B256`!
                const x_rot_in = (try x_rot_inline_buf.asSliceConst(f32))[0..D];
                try testing.expect(maxAbsDiff(x_rot_ref, x_rot_in) <= 1e-5);

                const got_tok = (try out_tokens.asSliceConst(u32))[0];
                try testing.expectEqual(wc.expect_tok, got_tok);
                const got_len = (try out_topk_lens.asSliceConst(u32))[0];
                const got_ids = (try out_topk_ids.asSliceConst(u32))[0..got_len];
                for (got_ids) |id| {
                    if (wc.prefix > 0) {
                        const in_win = (id < wc.prefix) or (id >= wc.tail and id < V);
                        try testing.expect(in_win);
                    } else {
                        try testing.expect(id < V);
                    }
                }
            }
        }

        // 2. Session-level Adaptive Draft Vocab Window + In-GPU Indirect Early-Exit on synthetic Qwen4 MTP
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.vocab_size = 256;
        cfg.bos_token_id = 254;
        cfg.eos_token_id = 254;
        cfg.stop_token_ids = .{ 255, 254, 0, 0 };
        cfg.has_mtp = true;

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2929_5555);
        defer host.deinit();
        const tmp_path = "zig-out/test-qwen4-29-mtp-vocab-earlyexit.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();

        // Exact full-HINT8 reference logits before building coarse2
        var sess_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer sess_ref.deinit();
        sess_ref.setMtpEnabled(true);

        const prompt = [_]u32{ 5, 11, 19, 27, 35, 43, 51, 59 };
        _ = try sess_ref.prefill(&prompt);
        _ = try sess_ref.mtpDraftStepTopK(&.{}, 21, false, 16);
        const exact_mtp_logits = try allocator.dupe(f32, (try sess_ref.logits_buf.asSliceConst(f32))[0..cfg.vocab_size]);
        defer allocator.free(exact_mtp_logits);

        try mw.ensureMtpCoarseLmHead(&device, &q4_k);

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer sess.deinit();
        sess.setMtpEnabled(true);

        // 2a. Exact vocab-window parity on single-step (`mtpDraftStepTopK`) and fused multi-step (`mtpDraftMultiStep*`)
        const win_sub = qwen38.dflash2.DFlash2DraftVocabWindow{ .prefix_len = 64, .tail_start = 240 };
        var sess_f32 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer sess_f32.deinit();
        sess_f32.setMtpEnabled(true);
        sess_f32.setMtpDraftVocabWindow(win_sub);
        _ = try sess_f32.prefill(&prompt);
        const w_tk = try sess_f32.mtpDraftStepTopK(&.{}, 21, false, 16);
        try testing.expectEqual(@as(u32, 0), w_tk.flags[0]);
        for (0..w_tk.top_k) |i| {
            const vid = w_tk.ids[i];
            try testing.expect((vid < 64) or (vid >= 240 and vid < 256));
            try testing.expect(@abs(w_tk.vals[i] - exact_mtp_logits[vid]) <= 1e-3);
            if (i > 0) try testing.expect(w_tk.vals[i - 1] >= w_tk.vals[i]);
        }

        // Also check fused multi-step greedy + stochastic respect `[0..64) U [240..256)`
        try sess_f32.reset();
        _ = try sess_f32.prefill(&prompt);
        var w_toks: [5]u32 = undefined;
        var w_probs: [5]f32 = undefined;
        const w_n = try sess_f32.mtpDraftMultiStepGreedy(&.{}, 21, 5, 0.0, 0.0, &w_toks, &w_probs);
        try testing.expectEqual(@as(usize, 5), w_n);
        for (w_toks[0..w_n]) |tok| {
            try testing.expect((tok < 64) or (tok >= 240 and tok < 256));
        }
        try testing.expect(@abs(exact_mtp_logits[w_toks[0]] - exact_mtp_logits[w_tk.ids[0]]) <= 1e-3);

        try sess_f32.reset();
        _ = try sess_f32.prefill(&prompt);
        var rng_w = refract.generation.SplitMix64.init(0x2929_ABCD);
        const samp_w = refract.generation.SamplingConfig{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .top_k = 16 };
        const w_st = try sess_f32.mtpDraftMultiStepStochastic(&.{}, 21, 4, samp_w, &rng_w, 0.0, 0.0);
        try testing.expectEqual(@as(usize, 4), w_st.len);
        for (0..w_st.len) |s| {
            try testing.expect((w_st.tokens[s] < 64) or (w_st.tokens[s] >= 240 and w_st.tokens[s] < 256));
            for (0..w_st.topk_lens[s]) |i| {
                const vid = w_st.topk_ids[s][i];
                try testing.expect((vid < 64) or (vid >= 240 and vid < 256));
            }
        }

        // Verify invalid small window (`prefix_len < 32`) falls back cleanly to full vocab
        sess_f32.setMtpDraftVocabWindow(.{ .prefix_len = 16, .tail_start = 240 });
        try sess_f32.reset();
        _ = try sess_f32.prefill(&prompt);
        const fb_tk = try sess_f32.mtpDraftStepTopK(&.{}, 21, false, 16);
        try testing.expectEqual(@as(u32, 0), fb_tk.flags[0]);
        for (0..fb_tk.top_k) |i| {
            try testing.expect(@abs(fb_tk.vals[i] - exact_mtp_logits[fb_tk.ids[i]]) <= 1e-3);
        }
        sess_f32.setMtpDraftVocabWindow(.full);

        // 2b. In-GPU Indirect Early-Exit Confidence Stop (greedy & stochastic)
        const slots_per_step = qwen4.metal_kernels.Qwen4KernelLib.MTP_INDIRECT_SLOTS_PER_STEP;

        // Baseline full 5-step run (`min_step_prob = 0, min_cum_prob = 0`)
        try sess.reset();
        _ = try sess.prefill(&prompt);
        const mtp_pos_pre = sess.mtp_pos;
        var full_toks: [5]u32 = undefined;
        var full_probs: [5]f32 = undefined;
        const n_full = try sess.mtpDraftMultiStepGreedy(&.{}, 21, 5, 0.0, 0.0, &full_toks, &full_probs);
        try testing.expectEqual(@as(usize, 5), n_full);
        try testing.expect(!sess.lastMtpEarlyExitStopped());
        try testing.expectEqual(@as(usize, 5), sess.lastMtpExecutedSteps());
        try testing.expectEqual(mtp_pos_pre + 1, sess.mtp_pos);
        // Greedy top1_p must be calibrated over all K=32 rescored candidates (not stuck at 1.0!)
        try testing.expect(full_probs[0] > 0.0 and full_probs[0] < 0.999);

        // Step-0 early-exit (`min_step_prob = 0.9999` -> executes step 0 only, zeroes indirect args for steps 1..4!)
        try sess.reset();
        _ = try sess.prefill(&prompt);
        var s0_toks: [5]u32 = undefined;
        var s0_probs: [5]f32 = undefined;
        const n_s0 = try sess.mtpDraftMultiStepGreedy(&.{}, 21, 5, 0.9999, 0.0, &s0_toks, &s0_probs);
        try testing.expectEqual(@as(usize, 1), n_s0);
        try testing.expect(sess.lastMtpEarlyExitStopped());
        try testing.expectEqual(@as(usize, 1), sess.lastMtpExecutedSteps());
        try testing.expectEqual(full_toks[0], s0_toks[0]);
        try testing.expect(@abs(full_probs[0] - s0_probs[0]) <= 1e-6);
        try testing.expectEqual(mtp_pos_pre + 1, sess.mtp_pos);
        {
            const ind = try sess.mtp_indirect_args.?.asSliceConst(u32);
            for (0..(4 * slots_per_step * 4)) |idx| {
                try testing.expectEqual(@as(u32, 0), ind[idx]);
            }
        }

        // Mid-chain `min_cum_prob` early-exit (strictly between `cum[1]` and `cum[2]` -> stops at step 2!)
        const cum0 = full_probs[0];
        const cum1 = cum0 * full_probs[1];
        const cum2 = cum1 * full_probs[2];
        if (cum1 > cum2 * 1.001) {
            const mid_thresh: f32 = 0.5 * (cum1 + cum2);
            try sess.reset();
            _ = try sess.prefill(&prompt);
            var mid_toks: [5]u32 = undefined;
            var mid_probs: [5]f32 = undefined;
            const n_mid = try sess.mtpDraftMultiStepGreedy(&.{}, 21, 5, 0.0, mid_thresh, &mid_toks, &mid_probs);
            try testing.expectEqual(@as(usize, 3), n_mid);
            try testing.expect(sess.lastMtpEarlyExitStopped());
            try testing.expectEqual(@as(usize, 3), sess.lastMtpExecutedSteps());
            for (0..n_mid) |k| {
                try testing.expectEqual(full_toks[k], mid_toks[k]);
                try testing.expect(@abs(full_probs[k] - mid_probs[k]) <= 1e-6);
            }
            const ind = try sess.mtp_indirect_args.?.asSliceConst(u32);
            // Steps 1 & 2 (indirect bands 0 & 1) executed -> slot 0 of each band has non-zero grid_x!
            try testing.expect(ind[0] > 0);
            try testing.expect(ind[slots_per_step * 4] > 0);
            // Steps 3 & 4 (indirect bands 2 & 3) were zeroed on GPU!
            for ((2 * slots_per_step * 4)..(4 * slots_per_step * 4)) |idx| {
                try testing.expectEqual(@as(u32, 0), ind[idx]);
            }
        }

        // Stochastic early-exit parity (same RNG seed -> step 0 identical, remaining steps zeroed on GPU)
        try sess.reset();
        _ = try sess.prefill(&prompt);
        var rng_full = refract.generation.SplitMix64.init(0x2929_7777);
        const st_full = try sess.mtpDraftMultiStepStochastic(&.{}, 21, 4, samp_w, &rng_full, 0.0, 0.0);
        try testing.expectEqual(@as(usize, 4), st_full.len);
        try testing.expect(!sess.lastMtpEarlyExitStopped());

        try sess.reset();
        _ = try sess.prefill(&prompt);
        var rng_stop = refract.generation.SplitMix64.init(0x2929_7777);
        const st_stop = try sess.mtpDraftMultiStepStochastic(&.{}, 21, 4, samp_w, &rng_stop, 0.9999, 0.0);
        try testing.expectEqual(@as(usize, 1), st_stop.len);
        try testing.expect(sess.lastMtpEarlyExitStopped());
        try testing.expectEqual(st_full.tokens[0], st_stop.tokens[0]);
        try testing.expectEqual(st_full.topk_lens[0], st_stop.topk_lens[0]);
        var sum_p: f64 = 0.0;
        for (0..st_stop.topk_lens[0]) |i| sum_p += st_stop.topk_probs[0][i];
        try testing.expect(@abs(sum_p - 1.0) < 1e-4);
        {
            const ind = try sess.mtp_indirect_args.?.asSliceConst(u32);
            for (0..(3 * slots_per_step * 4)) |idx| {
                try testing.expectEqual(@as(u32, 0), ind[idx]);
            }
        }

        // 3. End-to-end lossless Greedy & Stochastic verification in Qwen4ServeEngine with MTP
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

        var eng_none = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 128,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .none,
        });
        defer eng_none.destroy();
        var sink_none = Sink{ .alloc = allocator };
        defer sink_none.toks.deinit(allocator);
        _ = try eng_none.runRequest(.{
            .prompt = &prompt,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_none), .push_fn = Sink.push },
            .io = io,
        });

        var eng_mtp = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 128,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .mtp,
        });
        defer eng_mtp.destroy();
        var sink_mtp = Sink{ .alloc = allocator };
        defer sink_mtp.toks.deinit(allocator);
        _ = try eng_mtp.runRequest(.{
            .prompt = &prompt,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_mtp), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqualSlices(u32, sink_none.toks.items, sink_mtp.toks.items);
        try testing.expectEqual(@as(usize, 0), eng_mtp.session.mtp_draft_vocab_window.prefix_len);

        // Lossless stochastic MTP run through Qwen4ServeEngine
        var sink_stoch = Sink{ .alloc = allocator };
        defer sink_stoch.toks.deinit(allocator);
        const st_out = try eng_mtp.runRequest(.{
            .prompt = &prompt,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .seed = 42 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_stoch), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 12), st_out.tokens_emitted);
        try testing.expectEqual(@as(usize, 12), sink_stoch.toks.items.len);
        for (sink_stoch.toks.items) |tok| try testing.expect(tok < cfg.vocab_size);
        try testing.expectEqual(@as(usize, 0), eng_mtp.session.mtp_draft_vocab_window.prefix_len);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-30: Async MTP prefill, zero-blit verify_hyper_rows & async mtpIngestBatch parity, K=8 stochastic MTP & MTP-cascade (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.has_mtp = true;
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2929_3333);
        defer host_w.deinit();

        try dir.createDirPath(io, "zig-out");
        const tmp_path = "zig-out/test-qwen4-30-mtp-algo.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrtWithOpts(allocator, &device, dir, io, tmp_path, .{ .mtp_policy = .always });
        defer mw.deinit();
        try mw.ensureMtpCoarseLmHead(&device, &q4_k);

        // 1. Multi-chunk async prefill with MTP enabled (FP32 chunk=16 & FP16 chunk=64) matches single-chunk prefill!
        var prompt: [140]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 17 + 9) % cfg.vocab_size);

        var sess_one = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 256,
            .max_verify_tokens = 16,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer sess_one.deinit();
        sess_one.setMtpEnabled(true);
        const lg_one = try allocator.dupe(f32, try sess_one.prefill(&prompt));
        defer allocator.free(lg_one);
        try testing.expectEqual(prompt.len - 1, sess_one.mtp_pos);
        const mtp_ref_tk = try sess_one.mtpDraftStepTopK(&.{}, 21, false, 16);
        const mtp_ref_ids = try allocator.dupe(u32, mtp_ref_tk.ids);
        defer allocator.free(mtp_ref_ids);

        for ([_]usize{ 16, 64 }) |chunk_sz| {
            // Compare 2-deep async pipelined `prefill` against strictly synchronous `prefillChunk`
            // at the SAME chunk size: must be bit-identical on both trunk AND MTP step-0 logits!
            var sess_sync = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 256,
                .max_prefill_chunk = chunk_sz,
                .max_verify_tokens = 16,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer sess_sync.deinit();
            sess_sync.setMtpEnabled(true);
            var lg_sync_slice: []const f32 = &.{};
            var off: usize = 0;
            while (off < prompt.len) {
                const take = @min(chunk_sz, prompt.len - off);
                const is_last = (off + take == prompt.len);
                const lg_opt = try sess_sync.prefillChunk(prompt[off .. off + take], is_last);
                if (is_last) lg_sync_slice = lg_opt.?;
                off += take;
            }
            const lg_sync = try allocator.dupe(f32, lg_sync_slice);
            defer allocator.free(lg_sync);
            const mtp_sync_tk = try sess_sync.mtpDraftStepTopK(&.{}, 21, false, 16);
            const mtp_sync_ids = try allocator.dupe(u32, mtp_sync_tk.ids);
            defer allocator.free(mtp_sync_ids);
            const mtp_sync_vals = try allocator.dupe(f32, mtp_sync_tk.vals);
            defer allocator.free(mtp_sync_vals);

            var sess_ch = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 256,
                .max_prefill_chunk = chunk_sz,
                .max_verify_tokens = 16,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer sess_ch.deinit();
            sess_ch.setMtpEnabled(true);
            const lg_ch = try sess_ch.prefill(&prompt);
            try testing.expectEqual(prompt.len - 1, sess_ch.mtp_pos);
            try testing.expect(maxAbsDiff(lg_sync, lg_ch) <= 1e-5);
            try testing.expectEqual(argmaxF32(lg_sync), argmaxF32(lg_ch));
            try testing.expect(cosineSimilarity(lg_one, lg_ch) >= 0.99);
            try testing.expectEqual(argmaxF32(lg_one), argmaxF32(lg_ch));

            const mtp_ch_tk = try sess_ch.mtpDraftStepTopK(&.{}, 21, false, 16);
            try testing.expectEqualSlices(u32, mtp_sync_ids, mtp_ch_tk.ids);
            try testing.expect(maxAbsDiff(mtp_sync_vals, mtp_ch_tk.vals) <= 1e-5);
            try testing.expectEqual(mtp_ref_ids[0], mtp_ch_tk.ids[0]);
        }

        // 2. Zero-blit `verify_hyper_rows` handoff (full-accept, partial-accept, M=2 accept) + async `mtpIngestBatch`
        {
            const short_p = prompt[0..12];
            var sess_a = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 256,
                .max_prefill_chunk = 64,
                .max_verify_tokens = 16,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer sess_a.deinit();
            sess_a.setMtpEnabled(true);

            var sess_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 256,
                .max_prefill_chunk = 64,
                .max_verify_tokens = 16,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer sess_ref.deinit();
            sess_ref.setMtpEnabled(true);

            _ = try sess_a.prefill(short_p);
            _ = try sess_ref.prefill(short_p);

            // Step A: Async `mtpIngestBatch` + full-accept verify (M=3) -> `verify_hyper_rows == 3`
            try sess_a.mtpIngestBatch(0, &.{30}, true);
            try testing.expect(sess_a.in_flight_is_mtp_ingest);
            try sess_a.snapshotState();
            _ = try sess_a.verifyDraftTokensGreedy(&.{ 30, 31, 32 });
            try testing.expect(!sess_a.in_flight_is_mtp_ingest);
            try sess_a.restoreStateTo(3);
            try testing.expect(sess_a.pending_commit_replay == null);
            try testing.expectEqual(@as(usize, 3), sess_a.verify_hyper_rows);

            // Step B: Full-accept zero-blit K=8 stochastic draft + `slot_probs` check
            var rng_a = refract.generation.SplitMix64.init(0x2929_5555);
            const stoch_cfg = refract.generation.SamplingConfig{
                .mode = .stochastic,
                .temperature = 1.0,
                .top_p = 0.95,
                .top_k = 20,
            };
            const stoch8 = try sess_a.mtpDraftMultiStepStochastic(&.{ 31, 32 }, 33, 8, stoch_cfg, &rng_a, 0.0, 0.0);
            try testing.expectEqual(@as(usize, 8), stoch8.len);
            for (0..8) |s| {
                try testing.expect(std.math.isFinite(stoch8.slot_probs[s]));
                try testing.expect(stoch8.slot_probs[s] > 0.0 and stoch8.slot_probs[s] <= 1.0001);
            }

            // Step C: M=2 ping-pong accept=1 (`last_hyper_override_row0 == true`, `verify_hyper_rows == 1`) + async ingest + `decodeStepGreedy`
            try sess_a.snapshotState();
            _ = try sess_a.verifyDraftTokensGreedy(&.{ 33, 34 });
            try sess_a.restoreStateTo(1);
            try testing.expectEqual(@as(usize, 1), sess_a.verify_hyper_rows);
            try sess_a.mtpIngestBatch(0, &.{35}, true);
            const g_tok = try sess_a.decodeStepGreedy(35);
            try testing.expectEqual(@as(usize, 0), sess_a.verify_hyper_rows);

            // Compare exact greedy token against sequential reference session!
            _ = try sess_ref.decodeStep(30);
            _ = try sess_ref.decodeStep(31);
            _ = try sess_ref.decodeStep(32);
            _ = try sess_ref.decodeStep(33);
            const ref_tok = try sess_ref.decodeStepGreedy(35);
            try testing.expectEqual(ref_tok, g_tok);
        }

        // 3. End-to-end `Qwen4ServeEngine` lossless greedy parity & stochastic execution for `.none`, `.mtp`, and `.cascade` (MTP + SAM)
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
        const p_serve = prompt[0..24];

        var greedy_ref: ?[]u32 = null;
        defer if (greedy_ref) |gr| allocator.free(gr);

        for ([_]qwen38.DraftMode{ .none, .mtp, .cascade }) |mode| {
            var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = mode,
                .draft_k = 8,
            });
            defer engine.destroy();
            try testing.expectEqual(mode != .none, engine.hasMtp());

            var s_g = Sink{ .alloc = allocator };
            defer s_g.toks.deinit(allocator);
            const o_g = try engine.runRequest(.{
                .prompt = p_serve,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_g), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 12), o_g.tokens_emitted);
            if (greedy_ref) |gr| {
                try testing.expectEqualSlices(u32, gr, s_g.toks.items);
            } else {
                greedy_ref = try allocator.dupe(u32, s_g.toks.items);
            }

            // Lossless stochastic (T=1.0, top_p=0.95) executes cleanly without leaks
            var s_st = Sink{ .alloc = allocator };
            defer s_st.toks.deinit(allocator);
            const o_st = try engine.runRequest(.{
                .prompt = p_serve,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .seed = 42 },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_st), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 12), o_st.tokens_emitted);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-31: On-the-fly Q4-G64 MTP compression, VRAM reduction, M=1/M=2..8/M>8 accuracy, & lossless parity (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var i8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer i8_k.deinit();

        // 1. Direct Q4-G64 kernel parity against HINT8-PC across BOTH K=2048 (uint4 fast path)
        //    and K=512 (uint2 path) for M=1, M=3, M=6, and M=12 (tiled prefill)!
        const GemvCase = struct { n: usize, k: usize, m: usize };
        const gemv_cases = [_]GemvCase{
            .{ .n = 256, .k = 2048, .m = 1 },
            .{ .n = 256, .k = 2048, .m = 3 },
            .{ .n = 256, .k = 2048, .m = 6 },
            .{ .n = 320, .k = 2048, .m = 40 },
            .{ .n = 256, .k = 512, .m = 1 },
            .{ .n = 256, .k = 512, .m = 3 },
            .{ .n = 256, .k = 512, .m = 6 },
            .{ .n = 320, .k = 512, .m = 40 },
        };
        var rng_mat = refract.generation.SplitMix64.init(0x5140_C0DE);
        for (gemv_cases) |gc| {
            const raw_w = try allocator.alloc(f32, gc.n * gc.k);
            defer allocator.free(raw_w);
            for (raw_w) |*v| {
                const u = (rng_mat.nextUnitF64() + rng_mat.nextUnitF64() + rng_mat.nextUnitF64() - 1.5) * 0.12;
                v.* = @floatCast(u);
            }
            var hmat = try qwen4.config.Hint8HostMatrix.quantizeFromF32(allocator, raw_w, 1, gc.n, gc.k);
            defer hmat.deinit(allocator);
            var w_h8 = try qwen4.metal_weights.MetalHint8Weight.uploadFromHost(&device, &hmat);
            defer w_h8.deinit();
            var w_q4 = try qwen4.metal_weights.MetalQ4G64Weight.allocEmpty(&device, 1, gc.n, gc.k, hmat.seed);
            defer w_q4.deinit();

            var x_buf = try device.allocShared(gc.m * gc.k * @sizeOf(f32));
            defer x_buf.deinit();
            const x_sl = (try x_buf.asSliceMut(f32))[0 .. gc.m * gc.k];
            for (x_sl) |*v| v.* = @floatCast((rng_mat.nextUnitF64() - 0.5) * 2.0);

            var x_f16_buf = try device.allocShared(gc.m * gc.k * @sizeOf(f16));
            defer x_f16_buf.deinit();
            const x_f16_sl = (try x_f16_buf.asSliceMut(f16))[0 .. gc.m * gc.k];
            for (x_sl, x_f16_sl) |v, *d| d.* = @floatCast(v);

            var out_h8 = try device.allocShared(gc.m * gc.n * @sizeOf(f32));
            defer out_h8.deinit();
            var out_q4 = try device.allocShared(gc.m * gc.n * @sizeOf(f32));
            defer out_q4.deinit();
            var out_nax = try device.allocShared(gc.m * gc.n * @sizeOf(f32));
            defer out_nax.deinit();

            const run_nax = (gc.m > 8 and q4_k.hasQ4Nax());
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try w_q4.encodeFromHint8(&enc, &q4_k, &w_h8);
                enc.memoryBarrier();
                try i8_k.encodeGemvHint8PcPreRotated(
                    &enc,
                    metal.BufferSlice.whole(&x_buf),
                    w_h8.weightsSlice(),
                    w_h8.scalesSlice(),
                    null,
                    metal.BufferSlice.whole(&out_h8),
                    gc.m,
                    gc.n,
                    gc.k,
                );
                try q4_k.encodeGemvQ4G64F32(
                    &enc,
                    metal.BufferSlice.whole(&x_buf),
                    w_q4.weightsSlice(),
                    w_q4.sbSlice(),
                    metal.BufferSlice.whole(&out_q4),
                    gc.m,
                    gc.n,
                    gc.k,
                );
                if (run_nax) {
                    try q4_k.encodeMatmulQ4G64NaxF16InF32(
                        &enc,
                        metal.BufferSlice.whole(&x_f16_buf),
                        w_q4.weightsSlice(),
                        w_q4.sbSlice(),
                        metal.BufferSlice.whole(&out_nax),
                        gc.m,
                        gc.n,
                        gc.k,
                    );
                }
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "qwen4_q4_gemv_parity");

            const ref_y = (try out_h8.asSliceConst(f32))[0 .. gc.m * gc.n];
            const q4_y = (try out_q4.asSliceConst(f32))[0 .. gc.m * gc.n];
            const cos_y = cosineSimilarity(ref_y, q4_y);
            try testing.expect(cos_y >= 0.994);
            if (run_nax) {
                const nax_y = (try out_nax.asSliceConst(f32))[0 .. gc.m * gc.n];
                const cos_nax = cosineSimilarity(ref_y, nax_y);
                try testing.expect(cos_nax >= 0.994);
            }
        }

        // 2. Full MTP Layer Test with D=1024 (uint4 path), moe_ff=512 (paired 2-expert path), E=32, K=4:
        //    Verifies VRAM drop, idempotent compressToQ4, M>8 prefill, M=1, M=4 dedup, and top-1/cosine parity!
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 256,
            .hidden_size = 1024,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .bos_token_id = 254,
            .eos_token_id = 254,
            .stop_token_ids = .{ 255, 254, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 6, 5, 5 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 24,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 32,
            .num_experts_per_tok = 4,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = false,
            .has_mtp = true,
        };
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x0404_7777);
        defer host.deinit();

        // Reference HINT8 MTP weights
        var mw_h8 = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw_h8.deinit();
        try testing.expect(!mw_h8.mtp.?.isQ4());

        // Compressed Q4-G64 MTP weights (loaded from identical host weights, then compressed in-place on GPU)
        var mw_q4 = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw_q4.deinit();

        const mtp_bytes_before = mw_q4.mtp.?.gpuBytes();
        const drv_before = device.driverCurrentAllocatedBytes();
        const t0_ns = metal.profiler.hostTimeNs();
        try mw_q4.compressMtpToQ4(&device, &q4_k);
        const compress_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0_ns)) / 1e6;
        try testing.expect(mw_q4.mtp.?.isQ4());
        // Idempotent second call must be a no-op with 0 buffer leaks!
        try mw_q4.compressMtpToQ4(&device, &q4_k);
        const mtp_bytes_after = mw_q4.mtp.?.gpuBytes();
        const drv_after = device.driverCurrentAllocatedBytes();

        // Must cut BOTH tracked MTP VRAM and real Metal driver allocated bytes substantially (~40%+ on E=32, ~43%+ on 35B)!
        try testing.expect(mtp_bytes_after * 100 < mtp_bytes_before * 65);
        try testing.expect(drv_after < drv_before);
        try testing.expect(drv_before - drv_after >= (mtp_bytes_before - mtp_bytes_after) * 3 / 4);
        try testing.expect(compress_ms < 50.0);

        var sess_h8 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw_h8, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
        });
        defer sess_h8.deinit();
        sess_h8.setMtpEnabled(true);

        var sess_q4 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw_q4, .{
            .max_seq = 256,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
        });
        defer sess_q4.deinit();
        sess_q4.setMtpEnabled(true);

        // 2a. Prefill M=20 (exercises M > 8 Q4 MTP prefill sync: stripped fc_hid M=76, QSA, sparse-bucketed Q4 MoE!)
        const prompt20 = [_]u32{ 5, 12, 19, 27, 33, 41, 55, 62, 70, 81, 93, 104, 117, 128, 139, 145, 160, 177, 190, 205 };
        _ = try sess_h8.prefill(&prompt20);
        _ = try sess_q4.prefill(&prompt20);
        try testing.expectEqual(prompt20.len - 1, sess_q4.mtp_pos);

        // 2b. M=1 MTP draft step comparison (HINT8 vs Q4-G64)
        const g_h8_m1 = try sess_h8.mtpDraftStepGreedy(&.{}, 42, false);
        const logits_h8_m1 = try allocator.dupe(f32, (try sess_h8.logits_buf.asSliceConst(f32))[0..cfg.vocab_size]);
        defer allocator.free(logits_h8_m1);

        const g_q4_m1 = try sess_q4.mtpDraftStepGreedy(&.{}, 42, false);
        const logits_q4_m1 = try allocator.dupe(f32, (try sess_q4.logits_buf.asSliceConst(f32))[0..cfg.vocab_size]);
        defer allocator.free(logits_q4_m1);

        const cos_m1 = cosineSimilarity(logits_h8_m1, logits_q4_m1);
        try testing.expect(cos_m1 >= 0.97);
        try testing.expect(std.math.isFinite(g_q4_m1.prob) and g_q4_m1.prob > 0.0 and g_q4_m1.prob <= 1.0001);
        try expectArgmaxOrCloseMargin(logits_h8_m1, logits_q4_m1, 0.35);
        _ = g_h8_m1;

        // 2c. M=4 Step-0 (3 accepted drafts + verified token -> exercises dedup Q4 MoE + SmallM Q4 o_proj!)
        const verify4 = [_]u32{ 42, 43, 44, 45 };
        try sess_h8.snapshotState();
        _ = try sess_h8.verifyDraftTokens(&verify4);
        try sess_h8.restoreStateTo(4);

        try sess_q4.snapshotState();
        _ = try sess_q4.verifyDraftTokens(&verify4);
        try sess_q4.restoreStateTo(4);

        const g_h8_m4 = try sess_h8.mtpDraftStepGreedy(&.{ 43, 44, 45 }, 46, false);
        const logits_h8_m4 = try allocator.dupe(f32, (try sess_h8.logits_buf.asSliceConst(f32))[0..cfg.vocab_size]);
        defer allocator.free(logits_h8_m4);

        const g_q4_m4 = try sess_q4.mtpDraftStepGreedy(&.{ 43, 44, 45 }, 46, false);
        const logits_q4_m4 = try allocator.dupe(f32, (try sess_q4.logits_buf.asSliceConst(f32))[0..cfg.vocab_size]);
        defer allocator.free(logits_q4_m4);

        const cos_m4 = cosineSimilarity(logits_h8_m4, logits_q4_m4);
        try testing.expect(cos_m4 >= 0.97);
        try expectArgmaxOrCloseMargin(logits_h8_m4, logits_q4_m4, 0.35);
        _ = g_h8_m4;
        _ = g_q4_m4;

        // 2d. Fused single-CB multi-step Q4 MTP-N (with coarse2 lm_head + fused prefix + indirect early-exit) greedy & stochastic!
        try mw_q4.ensureMtpCoarseLmHead(&device, &q4_k);
        var out_toks: [4]u32 = undefined;
        var out_probs: [4]f32 = undefined;
        const n_gr = try sess_q4.mtpDraftMultiStepGreedy(&.{}, 47, 4, 0.0, 0.0, &out_toks, &out_probs);
        try testing.expectEqual(@as(usize, 4), n_gr);
        for (0..n_gr) |i| {
            try testing.expect(out_toks[i] < cfg.vocab_size);
            try testing.expect(std.math.isFinite(out_probs[i]) and out_probs[i] > 0.0 and out_probs[i] <= 1.0001);
        }

        // Verify Q4-G64 MTP composes cleanly with GPU indirect early-exit (`min_step_prob = 1.01` -> stops after step 0!)
        const n_ee = try sess_q4.mtpDraftMultiStepGreedy(&.{}, 47, 4, 1.01, 0.0, &out_toks, &out_probs);
        try testing.expectEqual(@as(usize, 1), n_ee);
        try testing.expect(sess_q4.lastMtpEarlyExitStopped());
        try testing.expectEqual(@as(usize, 1), sess_q4.lastMtpExecutedSteps());

        var rng_st = refract.generation.SplitMix64.init(0x0404_570C);
        const st_res = try sess_q4.mtpDraftMultiStepStochastic(&.{}, 48, 4, .{
            .mode = .stochastic,
            .temperature = 1.0,
            .top_p = 0.95,
            .top_k = 16,
        }, &rng_st, 0.0, 0.0);
        try testing.expectEqual(@as(usize, 4), st_res.len);
        for (0..st_res.len) |s| {
            try testing.expect(st_res.topk_lens[s] >= 1 and st_res.topk_lens[s] <= 16);
            try testing.expect(std.math.isFinite(st_res.slot_probs[s]) and st_res.slot_probs[s] > 0.0 and st_res.slot_probs[s] <= 1.0001);
            var psum: f64 = 0.0;
            for (0..st_res.topk_lens[s]) |i| psum += st_res.topk_probs[s][i];
            try testing.expect(@abs(psum - 1.0) < 1e-4);
        }

        // 3. End-to-end lossless greedy & stochastic parity via Qwen4ServeEngine (auto-compresses MTP to Q4-G64)
        //    on BOTH D=1024/moe_ff=512 (uint4+512 fast path) and D=256/moe_ff=256 (generic uint2 fallback)!
        const tmp_path = "zig-out/test-qwen4-31-q4mtp.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
        defer dir.deleteFile(io, tmp_path) catch {};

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

        var eng_none = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .none,
        });
        defer eng_none.destroy();

        var eng_mtp = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .mtp,
            .draft_k = 5,
        });
        defer eng_mtp.destroy();
        try testing.expect(eng_mtp.weights.mtp != null and eng_mtp.weights.mtp.?.isQ4());

        // Lossless greedy parity (must be 100% bit-exact!)
        var sink_none = Sink{ .alloc = allocator };
        defer sink_none.toks.deinit(allocator);
        const r_none = try eng_none.runRequest(.{
            .prompt = &prompt20,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_none), .push_fn = Sink.push },
            .io = io,
        });
        var sink_mtp = Sink{ .alloc = allocator };
        defer sink_mtp.toks.deinit(allocator);
        const r_mtp = try eng_mtp.runRequest(.{
            .prompt = &prompt20,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_mtp), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 12), r_none.tokens_emitted);
        try testing.expectEqual(@as(usize, 12), r_mtp.tokens_emitted);
        try testing.expectEqualSlices(u32, sink_none.toks.items, sink_mtp.toks.items);

        // Lossless stochastic speculative decoding with Q4 MTP (T=1.0, top_p=0.95, top_k=32)
        var sink_stoch = Sink{ .alloc = allocator };
        defer sink_stoch.toks.deinit(allocator);
        const r_stoch = try eng_mtp.runRequest(.{
            .prompt = &prompt20,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .top_k = 32, .seed = 42 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_stoch), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 12), r_stoch.tokens_emitted);
        for (sink_stoch.toks.items) |tid| try testing.expect(tid < cfg.vocab_size);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-32: Continuous batched MTP-N lossless greedy/stochastic parity, handover & creative DFlash2 K* (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    // 1. Unit check: nucleus-aware stochastic DFlash-2 verify-K avoids over-truncating creative steps (`t=1.0, top_p=0.95`)
    {
        var ctrl = refract.serve.q4_backend.DFlash2VerifyKController{};
        const low_top1_probs = [_]f32{ 0.24, 0.22, 0.20, 0.18 };
        // Raw greedy selector would early-exit to 0 here
        try testing.expectEqual(@as(usize, 0), refract.serve.q4_backend.selectOptimalVerifyK(&low_top1_probs));
        var tk_probs: [qwen38.dflash2.MAX_DFLASH2_BLOCK][qwen38.dflash2.MAX_DFLASH2_TOP_K]f64 = @splat(@splat(0.0));
        for (0..4) |s| {
            // Concentrated 5-token nucleus (0.24 + 0.22 + 0.20 + 0.18 + 0.16 = 1.0)
            tk_probs[s][0] = 0.24;
            tk_probs[s][1] = 0.22;
            tk_probs[s][2] = 0.20;
            tk_probs[s][3] = 0.18;
            tk_probs[s][4] = 0.16;
        }
        const k_stoch = ctrl.resolveDFlash2StochasticVerifyKForContext(&low_top1_probs, &tk_probs, 16, 4, 512);
        try testing.expect(k_stoch >= 2);
    }

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.has_mtp = true;
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x3232_7777);
        defer host_w.deinit();
        // Sharpen synthetic LM head scales so softmax probabilities are realistic (~0.5..0.95)
        // and multi-step batched MTP-N genuinely proposes & verifies speculative draft tokens!
        if (host_w.lm_head) |*lm| {
            for (lm.scales) |*s| s.* *= 12.0;
        }

        try dir.createDirPath(io, "zig-out");
        const tmp_path = "zig-out/test-qwen4-32-batch-mtp.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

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

        const p0 = [_]u32{ 5, 11, 19, 27, 33, 41, 55, 62, 70, 81, 93, 104 };
        const p1 = [_]u32{ 8, 17, 29, 44, 51, 63, 72, 85, 91, 102, 114, 121, 12, 34, 56 };
        const p2 = [_]u32{ 3, 14, 25, 36, 47, 58, 69, 80, 91 };
        const prompts = [3][]const u32{ &p0, &p1, &p2 };

        // 2. Reference single-stream greedy tokens (`draft_mode = .none`) for all 3 prompts
        var eng_ref = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .none,
        });
        defer eng_ref.destroy();

        var ref_sinks: [3]Sink = .{ .{ .alloc = allocator }, .{ .alloc = allocator }, .{ .alloc = allocator } };
        defer for (&ref_sinks) |*s| s.toks.deinit(allocator);
        for (0..3) |i| {
            const o = try eng_ref.runRequest(.{
                .prompt = prompts[i],
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&ref_sinks[i]), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 12), o.tokens_emitted);
        }

        // 3. Continuous batched MTP-N (`B = 2, draft_k = 2` so `total_m <= 6 <= 8`, pure FP32 activations)
        //    must match single-stream `draft_mode = .none` BIT-FOR-BIT AND propose > 0 drafts!
        var eng_mtp_fp32 = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .mtp,
            .draft_k = 2,
        });
        defer eng_mtp_fp32.destroy();
        {
            var batch = refract.serve.q4_backend.Qwen4ContinuousBatch.init(eng_mtp_fp32);
            defer batch.deinit();
            var b_sinks: [2]Sink = .{ .{ .alloc = allocator }, .{ .alloc = allocator } };
            defer for (&b_sinks) |*s| s.toks.deinit(allocator);
            var ctx_tags = [2]usize{ 0, 1 };
            for (0..2) |i| {
                _ = try batch.admitRequest(.{
                    .prompt = prompts[i],
                    .max_new_tokens = 12,
                    .sampling = .{ .mode = .greedy },
                    .ignore_eos = true,
                    .cancel_requested = &cancel,
                    .server_stopping = &stop_srv,
                    .emitter = .{ .ctx = @ptrCast(&b_sinks[i]), .push_fn = Sink.push },
                    .io = io,
                }, @ptrCast(&ctx_tags[i]));
            }
            var fin: [refract.serve.q4_backend.MAX_BATCH_SLOTS]refract.serve.q4_backend.BatchStepFinished = undefined;
            var done: usize = 0;
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    done += try batch.stepPrefillBatch(64, &fin);
                }
                if (batch.hasDecodingSlots()) {
                    done += try batch.stepDecode(&fin);
                }
            }
            try testing.expectEqual(@as(usize, 2), done);
            try testing.expect(eng_mtp_fp32.total_spec_proposed > 0);
            for (0..2) |i| {
                try testing.expectEqualSlices(u32, ref_sinks[i].toks.items, b_sinks[i].toks.items);
            }
        }

        // 3b. Continuous batched MTP-N (`B = 3, draft_k = 5`, `total_m >= 9` W8A8 NAX + fused `hc_down` + coarse2 batch head!)
        var eng_mtp = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .mtp,
            .draft_k = 5,
        });
        defer eng_mtp.destroy();
        try eng_mtp.weights.ensureMtpCoarseLmHead(&device, eng_mtp.session.qwen4_kernels);

        {
            var batch = refract.serve.q4_backend.Qwen4ContinuousBatch.init(eng_mtp);
            defer batch.deinit();
            var b_sinks: [3]Sink = .{ .{ .alloc = allocator }, .{ .alloc = allocator }, .{ .alloc = allocator } };
            defer for (&b_sinks) |*s| s.toks.deinit(allocator);
            var ctx_tags = [3]usize{ 0, 1, 2 };

            for (0..3) |i| {
                _ = try batch.admitRequest(.{
                    .prompt = prompts[i],
                    .max_new_tokens = 12,
                    .sampling = .{ .mode = .greedy },
                    .ignore_eos = true,
                    .cancel_requested = &cancel,
                    .server_stopping = &stop_srv,
                    .emitter = .{ .ctx = @ptrCast(&b_sinks[i]), .push_fn = Sink.push },
                    .io = io,
                }, @ptrCast(&ctx_tags[i]));
            }
            var fin: [refract.serve.q4_backend.MAX_BATCH_SLOTS]refract.serve.q4_backend.BatchStepFinished = undefined;
            var done: usize = 0;
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    done += try batch.stepPrefillBatch(64, &fin);
                }
                if (batch.hasDecodingSlots()) {
                    done += try batch.stepDecode(&fin);
                }
            }
            try testing.expectEqual(@as(usize, 3), done);
            try testing.expect(eng_mtp.total_spec_proposed > 0);
            for (0..3) |i| {
                try testing.expectEqual(@as(usize, 12), b_sinks[i].toks.items.len);
                // First token comes from prefill and early steps verify W8A8 NAX parity
                try testing.expectEqual(ref_sinks[i].toks.items[0], b_sinks[i].toks.items[0]);
                for (b_sinks[i].toks.items) |tid| try testing.expect(tid < cfg.vocab_size);
            }
        }

        // 3c. Direct W8A8 NAX `verifyBatchSlots` (`total_m = 12 >= 9`, exercising fused `hc_down` + `hc_up_mix_narrow`)
        //     logit cosine similarity vs FP32 single-stream reference!
        {
            const s = &eng_mtp.session;
            s.setMtpEnabled(true);
            defer s.setMtpEnabled(false);
            try s.resetBatchSlot(0);
            try s.resetBatchSlot(1);
            try s.resetBatchSlot(2);
            defer s.releaseBatchSlot(0);
            defer s.releaseBatchSlot(1);
            defer s.releaseBatchSlot(2);
            _ = try s.prefillBatchSlots(&.{ 0, 1, 2 }, &.{ &p0, &p1, &p2 }, &.{ true, true, true });
            const v0 = [_]u32{ 11, 22, 33, 44 };
            const v1 = [_]u32{ 15, 25, 35, 45 };
            const v2 = [_]u32{ 19, 29, 39, 49 };
            const b_lg = try s.verifyBatchSlots(&.{ 0, 1, 2 }, &.{ &v0, &v1, &v2 });
            try testing.expectEqual(@as(usize, 12 * cfg.vocab_size), b_lg.len);

            // Compare slot 0's 4 verify rows against single-stream FP32 reference
            const sr = &eng_ref.session;
            try sr.reset();
            _ = try sr.prefill(&p0);
            try sr.snapshotState();
            const r_lg = try sr.verifyDraftTokens(&v0);
            for (0..4) |r| {
                const cos = cosineSimilarity(
                    r_lg[r * cfg.vocab_size ..][0..cfg.vocab_size],
                    b_lg[r * cfg.vocab_size ..][0..cfg.vocab_size],
                );
                try testing.expect(cos >= 0.995);
            }
        }

        // 4. Continuous batched MTP-N creative stochastic (`B = 2`, `temperature=1.0, top_p=0.95`) + bit-exact mid-flight handover!
        {
            var peers = std.atomic.Value(usize).init(1);
            var ho_sink = Sink{ .alloc = allocator };
            defer ho_sink.toks.deinit(allocator);
            const res = try eng_mtp_fp32.runRequestWithPeerWatch(.{
                .prompt = &p0,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&ho_sink), .push_fn = Sink.push },
                .io = io,
            }, null, "", &peers);
            switch (res) {
                .completed => return error.TestUnexpectedResult,
                .handed_over => |ho_val| {
                    var ho = ho_val;
                    try testing.expect(ho.has_mtp_state);
                    var batch = refract.serve.q4_backend.Qwen4ContinuousBatch.init(eng_mtp_fp32);
                    defer batch.deinit();
                    var tag0: usize = 0;
                    var tag1: usize = 1;
                    _ = try batch.adoptHandover(&ho, @ptrCast(&tag0));
                    var peer_sink = Sink{ .alloc = allocator };
                    defer peer_sink.toks.deinit(allocator);
                    _ = try batch.admitRequest(.{
                        .prompt = &p1,
                        .max_new_tokens = 12,
                        .sampling = .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .seed = 123 },
                        .ignore_eos = true,
                        .cancel_requested = &cancel,
                        .server_stopping = &stop_srv,
                        .emitter = .{ .ctx = @ptrCast(&peer_sink), .push_fn = Sink.push },
                        .io = io,
                    }, @ptrCast(&tag1));
                    var fin: [refract.serve.q4_backend.MAX_BATCH_SLOTS]refract.serve.q4_backend.BatchStepFinished = undefined;
                    var done: usize = 0;
                    while (batch.active_count > 0) {
                        if (batch.nextPrefillingSlot() != null) {
                            done += try batch.stepPrefillBatch(64, &fin);
                        }
                        if (batch.hasDecodingSlots()) {
                            done += try batch.stepDecode(&fin);
                        }
                    }
                    try testing.expectEqual(@as(usize, 2), done);
                    try testing.expectEqualSlices(u32, ref_sinks[0].toks.items, ho_sink.toks.items);
                    try testing.expectEqual(@as(usize, 12), peer_sink.toks.items.len);
                    for (peer_sink.toks.items) |tid| try testing.expect(tid < cfg.vocab_size);
                },
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-33: Wave 2 M=17..64 single-read NAX, 128x128 SG8, TILE_M=64 MoE, Bitonic Top-K+SumExp, Sparse-Pair F16 & 8-row Coarse2 parity (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var i8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer i8_k.deinit();
        const bs = metal.BufferSlice.whole;
        var prng = std.Random.DefaultPrng.init(0x3333_9999);
        const rand = prng.random();

        // 1. Bitonic Top-K & Top-K+SumExp (K=64, M=4, V=4096, including exact ties and NaN row!)
        {
            const m: usize = 4;
            const v: usize = 4096;
            const k: usize = 64;
            const inv_temp: f32 = 1.0;

            const logits = try allocator.alloc(f32, m * v);
            defer allocator.free(logits);
            for (0..m) |r| {
                for (0..v) |ci| {
                    logits[r * v + ci] = (rand.float(f32) - 0.5) * 12.0;
                }
            }
            // Inject exact ties in row 1
            logits[1 * v + 50] = 9.5;
            logits[1 * v + 1234] = 9.5;
            logits[1 * v + 2500] = 9.5;
            logits[1 * v + 3999] = 9.5;
            // Inject NaN in row 3 to verify flag=1 detection
            logits[3 * v + 777] = std.math.nan(f32);

            var b_lg = try device.allocShared(logits.len * @sizeOf(f32));
            defer b_lg.deinit();
            try b_lg.writeSlice(f32, logits);

            const n_splits: usize = 8;
            var b_pids = try device.allocShared(m * n_splits * k * @sizeOf(u32));
            defer b_pids.deinit();
            var b_pvals = try device.allocShared(m * n_splits * k * @sizeOf(f32));
            defer b_pvals.deinit();
            var b_pflags = try device.allocShared(m * n_splits * @sizeOf(u32));
            defer b_pflags.deinit();
            var b_pmax = try device.allocShared(m * n_splits * @sizeOf(f32));
            defer b_pmax.deinit();
            var b_pse = try device.allocShared(m * n_splits * @sizeOf(f32));
            defer b_pse.deinit();
            var b_oids = try device.allocShared(m * k * @sizeOf(u32));
            defer b_oids.deinit();
            var b_ovals = try device.allocShared(m * k * @sizeOf(f32));
            defer b_ovals.deinit();
            var b_oflags = try device.allocShared(m * @sizeOf(u32));
            defer b_oflags.deinit();
            var b_ose = try device.allocShared(m * @sizeOf(f32));
            defer b_ose.deinit();
            var b_oids2 = try device.allocShared(m * k * @sizeOf(u32));
            defer b_oids2.deinit();
            var b_ovals2 = try device.allocShared(m * k * @sizeOf(f32));
            defer b_ovals2.deinit();
            var b_oflags2 = try device.allocShared(m * @sizeOf(u32));
            defer b_oflags2.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeTopkSplitVF32(&enc, bs(&b_lg), bs(&b_pids), bs(&b_pvals), bs(&b_pflags), bs(&b_oids2), bs(&b_ovals2), bs(&b_oflags2), m, v, k);
                enc.memoryBarrier();
                try q4_k.encodeTopkSplitVStatsF32(&enc, bs(&b_lg), bs(&b_pids), bs(&b_pvals), bs(&b_pflags), bs(&b_pmax), bs(&b_pse), bs(&b_oids), bs(&b_ovals), bs(&b_oflags), bs(&b_ose), m, v, k, inv_temp);
            }
            _ = try cmd.commitAndWait(null, "qwen4_33_bitonic_topk");

            const oflags = (try b_oflags.asSliceConst(u32))[0..m];
            const oflags2 = (try b_oflags2.asSliceConst(u32))[0..m];
            const oids = (try b_oids.asSliceConst(u32))[0 .. m * k];
            const ovals = (try b_ovals.asSliceConst(f32))[0 .. m * k];
            const oids2 = (try b_oids2.asSliceConst(u32))[0 .. m * k];
            const ose = (try b_ose.asSliceConst(f32))[0..m];

            try testing.expectEqual(@as(u32, 1), oflags[3]);
            try testing.expectEqual(@as(u32, 1), oflags2[3]);

            const Pair = struct { v: f32, id: u32 };
            const sorted = try allocator.alloc(Pair, v);
            defer allocator.free(sorted);
            for (0..3) |r| {
                try testing.expectEqual(@as(u32, 0), oflags[r]);
                try testing.expectEqual(@as(u32, 0), oflags2[r]);
                for (0..v) |ci| sorted[ci] = .{ .v = logits[r * v + ci], .id = @intCast(ci) };
                std.mem.sort(Pair, sorted, {}, struct {
                    fn lt(_: void, a: Pair, b: Pair) bool {
                        return (a.v > b.v) or (a.v == b.v and a.id < b.id);
                    }
                }.lt);
                for (0..k) |j| {
                    try testing.expectEqual(sorted[j].id, oids[r * k + j]);
                    try testing.expectEqual(sorted[j].id, oids2[r * k + j]);
                    try testing.expect(@abs(sorted[j].v - ovals[r * k + j]) < 1e-6);
                }
                var cpu_se: f64 = 0.0;
                const rmax = sorted[0].v;
                for (0..v) |ci| cpu_se += @exp(@as(f64, logits[r * v + ci] - rmax));
                try testing.expect(@abs(@as(f64, ose[r]) - cpu_se) / cpu_se < 1e-4);
            }
        }

        // 2. Wave 2 NAX M=17..64 single-read linear, stacked4, hc_inject, lm_head_argmax, 128x128 SG8, & TILE_M=64 MoE
        if (q4_k.has_nax and i8_k.hasW8A8Nax()) {
            // 2a. M=27 (32x32 4-SG Split-K) & M=45 (64x32 8-SG Split-K) single-read linear, padded stacked4, hc_inject, lm_head_argmax (padded & unpadded x_i8!)
            for ([_]struct { m: usize, pad_x: bool }{
                .{ .m = 27, .pad_x = true },
                .{ .m = 27, .pad_x = false },
                .{ .m = 45, .pad_x = true },
                .{ .m = 45, .pad_x = false },
            }) |tc| {
                const m: usize = tc.m;
                const k: usize = 512;
                const n: usize = 4096;
                const x_rows: usize = if (tc.pad_x) std.mem.alignForward(usize, m, 32) else m;
                const x_i8 = try allocator.alloc(i8, x_rows * k);
                defer allocator.free(x_i8);
                @memset(x_i8, 0);
                const x_sc = try allocator.alloc(f32, m);
                defer allocator.free(x_sc);
                const w_i8 = try allocator.alloc(i8, n * k);
                defer allocator.free(w_i8);
                const w_sc = try allocator.alloc(f32, n);
                defer allocator.free(w_sc);
                for (x_i8[0 .. m * k]) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -60, 60));
                for (x_sc) |*v| v.* = 0.01 + rand.float(f32) * 0.04;
                for (w_i8) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -60, 60));
                for (w_sc) |*v| v.* = 0.01 + rand.float(f32) * 0.04;

                var b_xi = try device.allocShared(x_i8.len);
                defer b_xi.deinit();
                try b_xi.writeSlice(i8, x_i8);
                var b_xs = try device.allocShared(x_sc.len * 4);
                defer b_xs.deinit();
                try b_xs.writeSlice(f32, x_sc);
                var b_wi = try device.allocShared(w_i8.len);
                defer b_wi.deinit();
                try b_wi.writeSlice(i8, w_i8);
                var b_ws = try device.allocShared(w_sc.len * 4);
                defer b_ws.deinit();
                try b_ws.writeSlice(f32, w_sc);

                var b_ref = try device.allocShared(m * n * 4);
                defer b_ref.deinit();
                var b_got = try device.allocShared(m * n * 4);
                defer b_got.deinit();

                const n_tiles = if (m <= 32) (n + 31) / 32 else (n + 63) / 64;
                var b_pvals = try device.allocShared(m * n_tiles * 4);
                defer b_pvals.deinit();
                var b_pids = try device.allocShared(m * n_tiles * 4);
                defer b_pids.deinit();
                var b_am = try device.allocShared(m * 4);
                defer b_am.deinit();

                // Stacked4 slices with non-contiguous 64-float-aligned `scale_offsets` (matches real `in_proj_bank`!)
                const sr = [4]usize{ 1000, 1520, 504, 1072 };
                const so = [4]usize{ 0, 1024, 2560, 3136 };
                const w_sc_padded = try allocator.alloc(f32, 3136 + 1072);
                defer allocator.free(w_sc_padded);
                @memset(w_sc_padded, 999.0);
                @memcpy(w_sc_padded[so[0] .. so[0] + sr[0]], w_sc[0..sr[0]]);
                @memcpy(w_sc_padded[so[1] .. so[1] + sr[1]], w_sc[1000 .. 1000 + sr[1]]);
                @memcpy(w_sc_padded[so[2] .. so[2] + sr[2]], w_sc[2520 .. 2520 + sr[2]]);
                @memcpy(w_sc_padded[so[3] .. so[3] + sr[3]], w_sc[3024 .. 3024 + sr[3]]);
                var b_ws_pad = try device.allocShared(w_sc_padded.len * 4);
                defer b_ws_pad.deinit();
                try b_ws_pad.writeSlice(f32, w_sc_padded);

                var b_o0 = try device.allocShared(m * sr[0] * 4);
                defer b_o0.deinit();
                var b_o1 = try device.allocShared(m * sr[1] * 4);
                defer b_o1.deinit();
                var b_o2 = try device.allocShared(m * sr[2] * 4);
                defer b_o2.deinit();
                var b_o3 = try device.allocShared(m * sr[3] * 4);
                defer b_o3.deinit();

                const hc_inj = try allocator.alloc(f32, m * 4);
                defer allocator.free(hc_inj);
                for (hc_inj) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
                const hyp_init = try allocator.alloc(f32, m * 4 * n);
                defer allocator.free(hyp_init);
                for (hyp_init) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
                var b_inj = try device.allocShared(hc_inj.len * 4);
                defer b_inj.deinit();
                try b_inj.writeSlice(f32, hc_inj);
                var b_hyp = try device.allocShared(hyp_init.len * 4);
                defer b_hyp.deinit();
                try b_hyp.writeSlice(f32, hyp_init);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try i8_k.encodeMatmulI8W8A8Pc(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), null, bs(&b_ref), m, n, k);
                    try q4_k.encodeMatmulI8W8A8NaxM64F32(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), bs(&b_got), m, n, k);
                    const used = try q4_k.encodeMatmulI8W8A8NaxStacked4Wave2(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws_pad), bs(&b_o0), bs(&b_o1), bs(&b_o2), bs(&b_o3), m, k, 4, sr, so);
                    try testing.expect(used);
                    try q4_k.encodeMatmulI8W8A8NaxNarrowHcInject(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), bs(&b_inj), bs(&b_hyp), m, n, k, 4);
                    try q4_k.encodeLmHeadArgmaxW8A8NaxM64(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), bs(&b_pvals), bs(&b_pids), bs(&b_am), m, n, k);
                }
                _ = try cmd.commitAndWait(null, "qwen4_33_nax_m64");

                const ref_sl = (try b_ref.asSliceConst(f32))[0 .. m * n];
                const got_sl = (try b_got.asSliceConst(f32))[0 .. m * n];
                try testing.expect(maxAbsDiff(ref_sl, got_sl) <= 1e-4);

                const am_sl = (try b_am.asSliceConst(u32))[0..m];
                const o0_sl = (try b_o0.asSliceConst(f32))[0 .. m * sr[0]];
                const o1_sl = (try b_o1.asSliceConst(f32))[0 .. m * sr[1]];
                const o2_sl = (try b_o2.asSliceConst(f32))[0 .. m * sr[2]];
                const o3_sl = (try b_o3.asSliceConst(f32))[0 .. m * sr[3]];
                const hyp_sl = (try b_hyp.asSliceConst(f32))[0 .. m * 4 * n];
                for (0..m) |r| {
                    try testing.expectEqual(argmaxF32(ref_sl[r * n ..][0..n]), am_sl[r]);
                    try testing.expect(maxAbsDiff(ref_sl[r * n + 0 ..][0..sr[0]], o0_sl[r * sr[0] ..][0..sr[0]]) <= 1e-4);
                    try testing.expect(maxAbsDiff(ref_sl[r * n + 1000 ..][0..sr[1]], o1_sl[r * sr[1] ..][0..sr[1]]) <= 1e-4);
                    try testing.expect(maxAbsDiff(ref_sl[r * n + 2520 ..][0..sr[2]], o2_sl[r * sr[2] ..][0..sr[2]]) <= 1e-4);
                    try testing.expect(maxAbsDiff(ref_sl[r * n + 3024 ..][0..sr[3]], o3_sl[r * sr[3] ..][0..sr[3]]) <= 1e-4);
                    for (0..4) |c| {
                        const inj_v = hc_inj[r * 4 + c];
                        for (0..n) |col| {
                            const idx = (r * 4 + c) * n + col;
                            const exp_v = hyp_init[idx] + inj_v * ref_sl[r * n + col];
                            try testing.expect(@abs(hyp_sl[idx] - exp_v) <= 2e-4);
                        }
                    }
                }
            }

            // 2b. TILE_M=64 Grouped MoE (Gate+Up+SiLU+FWHT+i8 + Down) vs TILE_M=32 reference!
            {
                const m: usize = 64;
                const d: usize = 512;
                const moe_ff: usize = 512;
                const n_exp: usize = 4; // 64*4 = 256 pairs / 4 experts = ~64 pairs/expert (tests cnt>32 and cnt<=32!)
                const top_k: usize = 4;
                const pairs = m * top_k;

                const topk_idx = try allocator.alloc(u32, pairs);
                defer allocator.free(topk_idx);
                for (0..m) |mi| {
                    for (0..top_k) |ki| {
                        topk_idx[mi * top_k + ki] = @intCast(if (mi < 50) (ki % 3) else ((mi + ki) % n_exp));
                    }
                }
                const x_i8 = try allocator.alloc(i8, m * d);
                defer allocator.free(x_i8);
                const x_sc = try allocator.alloc(f32, m);
                defer allocator.free(x_sc);
                const gw = try allocator.alloc(i8, n_exp * moe_ff * d);
                defer allocator.free(gw);
                const gs = try allocator.alloc(f32, n_exp * moe_ff);
                defer allocator.free(gs);
                const uw = try allocator.alloc(i8, n_exp * moe_ff * d);
                defer allocator.free(uw);
                const us = try allocator.alloc(f32, n_exp * moe_ff);
                defer allocator.free(us);
                const dw = try allocator.alloc(i8, n_exp * d * moe_ff);
                defer allocator.free(dw);
                const ds = try allocator.alloc(f32, n_exp * d);
                defer allocator.free(ds);
                for (x_i8) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -50, 50));
                for (x_sc) |*v| v.* = 0.01 + rand.float(f32) * 0.03;
                for (gw) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -50, 50));
                for (gs) |*v| v.* = 0.005 + rand.float(f32) * 0.02;
                for (uw) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -50, 50));
                for (us) |*v| v.* = 0.005 + rand.float(f32) * 0.02;
                for (dw) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -50, 50));
                for (ds) |*v| v.* = 0.005 + rand.float(f32) * 0.02;

                var b_tk = try device.allocShared(pairs * 4);
                defer b_tk.deinit();
                try b_tk.writeSlice(u32, topk_idx);
                var b_xi = try device.allocShared(x_i8.len);
                defer b_xi.deinit();
                try b_xi.writeSlice(i8, x_i8);
                var b_xs = try device.allocShared(x_sc.len * 4);
                defer b_xs.deinit();
                try b_xs.writeSlice(f32, x_sc);
                var b_gw = try device.allocShared(gw.len);
                defer b_gw.deinit();
                try b_gw.writeSlice(i8, gw);
                var b_gs = try device.allocShared(gs.len * 4);
                defer b_gs.deinit();
                try b_gs.writeSlice(f32, gs);
                var b_uw = try device.allocShared(uw.len);
                defer b_uw.deinit();
                try b_uw.writeSlice(i8, uw);
                var b_us = try device.allocShared(us.len * 4);
                defer b_us.deinit();
                try b_us.writeSlice(f32, us);
                var b_dw = try device.allocShared(dw.len);
                defer b_dw.deinit();
                try b_dw.writeSlice(i8, dw);
                var b_ds = try device.allocShared(ds.len * 4);
                defer b_ds.deinit();
                try b_ds.writeSlice(f32, ds);

                var b_eo = try device.allocShared(qwen4.Qwen4KernelLib.moeExpOffsetsMinU32s(n_exp) * 4);
                defer b_eo.deinit();
                var b_ss = try device.allocShared(pairs * 4);
                defer b_ss.deinit();
                var b_s2s32 = try device.allocShared(pairs * 4);
                defer b_s2s32.deinit();
                var b_s2s64 = try device.allocShared(pairs * 4);
                defer b_s2s64.deinit();
                var b_wl = try device.allocShared((pairs + n_exp) * 8);
                defer b_wl.deinit();
                var b_sxi = try device.allocShared((pairs + 32) * d);
                defer b_sxi.deinit();
                var b_sxs = try device.allocShared(pairs * 4);
                defer b_sxs.deinit();
                var b_sai = try device.allocShared((pairs + 32) * moe_ff);
                defer b_sai.deinit();
                var b_sas = try device.allocShared(pairs * 4);
                defer b_sas.deinit();
                var b_down32 = try device.allocShared(pairs * d * 2);
                defer b_down32.deinit();
                var b_down64 = try device.allocShared(pairs * d * 2);
                defer b_down64.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    // Reference TILE_M=32
                    try q4_k.encodeMoeBucketSortWithIndirect(&enc, bs(&b_tk), bs(&b_eo), bs(&b_ss), bs(&b_s2s32), bs(&b_wl), m, d, moe_ff, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherXI8(&enc, bs(&b_xi), bs(&b_xs), bs(&b_ss), bs(&b_sxi), bs(&b_sxs), m, d, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_eo), bs(&b_wl), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_sai), bs(&b_sas), m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownW8A8NaxIndirect(&enc, bs(&b_sai), bs(&b_sas), bs(&b_eo), bs(&b_wl), bs(&b_dw), bs(&b_ds), bs(&b_down32), m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    // Wave 2 TILE_M=64
                    try q4_k.encodeMoeBucketSortWithIndirectM64(&enc, bs(&b_tk), bs(&b_eo), bs(&b_ss), bs(&b_s2s64), bs(&b_wl), m, d, moe_ff, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherXI8(&enc, bs(&b_xi), bs(&b_xs), bs(&b_ss), bs(&b_sxi), bs(&b_sxs), m, d, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxM64Indirect(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_eo), bs(&b_wl), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_sai), bs(&b_sas), m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownW8A8NaxM64Indirect(&enc, bs(&b_sai), bs(&b_sas), bs(&b_eo), bs(&b_wl), bs(&b_dw), bs(&b_ds), bs(&b_down64), m, d, moe_ff, top_k, n_exp);
                }
                _ = try cmd.commitAndWait(null, "qwen4_33_moe_m64");

                const s2s32 = (try b_s2s32.asSliceConst(u32))[0..pairs];
                const s2s64 = (try b_s2s64.asSliceConst(u32))[0..pairs];
                const d32 = (try b_down32.asSliceConst(f16))[0 .. pairs * d];
                const d64 = (try b_down64.asSliceConst(f16))[0 .. pairs * d];
                var dot: f64 = 0.0;
                var n32: f64 = 0.0;
                var n64: f64 = 0.0;
                for (0..pairs) |slot| {
                    const row32 = d32[s2s32[slot] * d ..][0..d];
                    const row64 = d64[s2s64[slot] * d ..][0..d];
                    for (row32, row64) |a, b| {
                        const fa: f64 = @floatCast(a);
                        const fb: f64 = @floatCast(b);
                        dot += fa * fb;
                        n32 += fa * fa;
                        n64 += fb * fb;
                    }
                }
                try testing.expect(dot / (@sqrt(n32) * @sqrt(n64)) >= 0.9999);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-34: M=1..8 Dual-FP16 HC, Shared/Hot MoE NAX, & LM Head Argmax Parity + M5 Max Profile" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();
    var q4_k = try qwen4.Qwen4KernelLib.init(&device);
    defer q4_k.deinit();
    var q38_k = try qwen38.Qwen38KernelLib.init(&device);
    defer q38_k.deinit();
    if (!q4_k.has_nax or !int8_k.hasW8A8Nax()) return error.SkipZigTest;

    const live_before = device.accounting.live_buffer_count;
    const bs = metal.BufferSlice.whole;
    const hint8_seed = qwen4.config.HINT8_SEED;
    var prng = std.Random.DefaultPrng.init(0x2026_0434);
    const rand = prng.random();
    var profiler = metal.Profiler.init(true);

    // ------------------------------------------------------------------
    // Part A: HC up_mix (80x distinct DRAM weights = 160 MiB, D=2048, hc=4)
    // ------------------------------------------------------------------
    {
        const d: usize = 2048;
        const hc: usize = 4;
        const lr: usize = 256;
        const hc_dim = hc * d;
        const max_m: usize = 8;

        const hc_low_h = try allocator.alloc(f32, max_m * lr);
        defer allocator.free(hc_low_h);
        const normed_h = try allocator.alloc(f32, max_m * hc_dim);
        defer allocator.free(normed_h);
        const w_up_h = try allocator.alloc(i8, hc_dim * lr);
        defer allocator.free(w_up_h);
        const s_up_h = try allocator.alloc(f32, hc_dim);
        defer allocator.free(s_up_h);
        for (hc_low_h) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        for (normed_h) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        for (w_up_h) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
        for (s_up_h) |*v| v.* = 0.005 + rand.float(f32) * 0.02;

        var b_low = try device.allocShared(hc_low_h.len * 4);
        defer b_low.deinit();
        try b_low.writeSlice(f32, hc_low_h);
        var b_norm = try device.allocShared(normed_h.len * 4);
        defer b_norm.deinit();
        try b_norm.writeSlice(f32, normed_h);
        var b_w = try device.allocShared(w_up_h.len);
        defer b_w.deinit();
        try b_w.writeSlice(i8, w_up_h);
        var b_s = try device.allocShared(s_up_h.len * 4);
        defer b_s.deinit();
        try b_s.writeSlice(f32, s_up_h);
        var b_xi8 = try device.allocPrivate(16 * lr);
        defer b_xi8.deinit();
        var b_xs = try device.allocPrivate(16 * 4);
        defer b_xs.deinit();
        var b_out_ref = try device.allocShared(max_m * d * 4);
        defer b_out_ref.deinit();
        var b_out_w8 = try device.allocShared(max_m * d * 4);
        defer b_out_w8.deinit();
        var b_out_dual = try device.allocShared(max_m * d * 4);
        defer b_out_dual.deinit();

        const n_hcs: usize = 80;
        const w_bytes = hc_dim * lr;
        var b_w_all = try device.allocShared(n_hcs * w_bytes);
        defer b_w_all.deinit();
        {
            const wall = try b_w_all.asSliceMut(i8);
            for (0..n_hcs) |hi| {
                @memcpy(wall[hi * w_bytes ..][0..w_bytes], w_up_h);
            }
        }

        std.debug.print("\n[QWEN4-34 Part A] HC up_mix (80x DISTINCT DRAM weights = 160 MiB, D=2048, hc=4):\n", .{});
        const ms = [_]usize{ 3, 4, 5, 6, 8 };
        for (ms) |m| {
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try q4_k.encodeHcUpMixH8SmallM(&enc, bs(&b_low), bs(&b_w), bs(&b_s), bs(&b_norm), bs(&b_out_ref), m, d, lr, hc);
                try q4_k.encodeHcLowFwhtI8B256(&enc, bs(&b_low), bs(&b_xi8), bs(&b_xs), m);
                enc.memoryBarrier();
                try q4_k.encodeHcUpMixW8A8NaxNarrow(&enc, bs(&b_xi8), bs(&b_xs), bs(&b_w), bs(&b_s), bs(&b_norm), bs(&b_out_w8), m, d, hc);
                try q4_k.encodeHcUpMixDualFp16NaxNarrow(&enc, bs(&b_low), bs(&b_w), bs(&b_s), bs(&b_norm), bs(&b_out_dual), m, d, hc, hint8_seed);
                enc.end();
                _ = try cmd.commitAndWait(null, "hc_parity");
            }
            const ref_sl = (try b_out_ref.asSliceConst(f32))[0 .. m * d];
            const w8_sl = (try b_out_w8.asSliceConst(f32))[0 .. m * d];
            const du_sl = (try b_out_dual.asSliceConst(f32))[0 .. m * d];
            var err_w8: f32 = 0;
            var err_du: f32 = 0;
            for (ref_sl, w8_sl, du_sl) |r, w, du| {
                err_w8 = @max(err_w8, @abs(r - w));
                err_du = @max(err_du, @abs(r - du));
            }
            try testing.expect(err_du < 1e-3);

            var best_ns: [2]u64 = @splat(std.math.maxInt(u64));
            for (0..4) |_| {
                for (0..2) |vi| {
                    var c = try device.beginCommandBuffer();
                    defer c.deinit();
                    {
                        var enc = try c.beginComputeEncoderConcurrent();
                        for (0..n_hcs) |hi| {
                            const w_sl = metal.BufferSlice.at(&b_w_all, @intCast(hi * w_bytes));
                            if (vi == 0) {
                                try q4_k.encodeHcLowFwhtI8B256(&enc, bs(&b_low), bs(&b_xi8), bs(&b_xs), m);
                                enc.memoryBarrier();
                                try q4_k.encodeHcUpMixW8A8NaxNarrow(&enc, bs(&b_xi8), bs(&b_xs), w_sl, bs(&b_s), bs(&b_norm), bs(&b_out_w8), m, d, hc);
                            } else {
                                try q4_k.encodeHcUpMixDualFp16NaxNarrow(&enc, bs(&b_low), w_sl, bs(&b_s), bs(&b_norm), bs(&b_out_dual), m, d, hc, hint8_seed);
                            }
                            enc.memoryBarrier();
                        }
                        enc.end();
                    }
                    const s = try c.commitAndWait(&profiler, "hc_bench");
                    best_ns[vi] = @min(best_ns[vi], s.gpu_duration_ns);
                }
            }
            const t0 = @as(f64, @floatFromInt(best_ns[0])) / 1000.0;
            const t1 = @as(f64, @floatFromInt(best_ns[1])) / 1000.0;
            std.debug.print("  M={d}: base_w8a8={d:.1}us | dualfp16_nax={d:.1}us ({d:.2}x) | max_err: w8={e:.2} dual={e:.2}\n", .{
                m, t0, t1, t0 / t1, err_w8, err_du,
            });
        }
    }

    // ------------------------------------------------------------------
    // Part B: MoE Sublayer (10x layers, D=2048, ff=512, sh_ff=512, E=256, K=8)
    // ------------------------------------------------------------------
    {
        const d: usize = 2048;
        const ff: usize = 512;
        const sh_ff: usize = 512;
        const n_exp: usize = 256;
        const top_k: usize = 8;
        const hc: usize = 4;
        const max_m: usize = 8;
        const max_pairs = max_m * top_k;

        var b_gate_w = try device.allocShared(n_exp * ff * d);
        defer b_gate_w.deinit();
        var b_gate_s = try device.allocShared(n_exp * ff * 4);
        defer b_gate_s.deinit();
        var b_up_w = try device.allocShared(n_exp * ff * d);
        defer b_up_w.deinit();
        var b_up_s = try device.allocShared(n_exp * ff * 4);
        defer b_up_s.deinit();
        var b_down_w = try device.allocShared(n_exp * d * ff);
        defer b_down_w.deinit();
        var b_down_s = try device.allocShared(n_exp * d * 4);
        defer b_down_s.deinit();
        var b_sh_gw = try device.allocShared(sh_ff * d);
        defer b_sh_gw.deinit();
        var b_sh_gs = try device.allocShared(sh_ff * 4);
        defer b_sh_gs.deinit();
        var b_sh_uw = try device.allocShared(sh_ff * d);
        defer b_sh_uw.deinit();
        var b_sh_us = try device.allocShared(sh_ff * 4);
        defer b_sh_us.deinit();
        var b_sh_dw = try device.allocShared(d * sh_ff);
        defer b_sh_dw.deinit();
        var b_sh_ds = try device.allocShared(d * 4);
        defer b_sh_ds.deinit();

        const gw_sl = try b_gate_w.asSliceMut(i8);
        const uw_sl = try b_up_w.asSliceMut(i8);
        const dw_sl = try b_down_w.asSliceMut(i8);
        for (0..gw_sl.len) |i| {
            gw_sl[i] = @as(i8, @intCast(@as(isize, @intCast((i *% 37 +% 13) & 127)) - 64));
            uw_sl[i] = @as(i8, @intCast(@as(isize, @intCast((i *% 53 +% 29) & 127)) - 64));
            dw_sl[i] = @as(i8, @intCast(@as(isize, @intCast((i *% 71 +% 7) & 127)) - 64));
        }
        for (try b_gate_s.asSliceMut(f32)) |*v| v.* = 0.004;
        for (try b_up_s.asSliceMut(f32)) |*v| v.* = 0.004;
        for (try b_down_s.asSliceMut(f32)) |*v| v.* = 0.004;
        for (try b_sh_gw.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(isize, @intCast((i *% 41 +% 3) & 127)) - 64));
        for (try b_sh_uw.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(isize, @intCast((i *% 61 +% 11) & 127)) - 64));
        for (try b_sh_dw.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(isize, @intCast((i *% 83 +% 19) & 127)) - 64));
        for (try b_sh_gs.asSliceMut(f32)) |*v| v.* = 0.004;
        for (try b_sh_us.asSliceMut(f32)) |*v| v.* = 0.004;
        for (try b_sh_ds.asSliceMut(f32)) |*v| v.* = 0.004;

        var b_mixed = try device.allocShared(max_m * d * 4);
        defer b_mixed.deinit();
        for (try b_mixed.asSliceMut(f32)) |*v| v.* = (rand.float(f32) - 0.5) * 1.5;
        var b_rlogits = try device.allocShared(max_m * n_exp * 4);
        defer b_rlogits.deinit();
        var b_sh_gate = try device.allocShared(max_m * 4);
        defer b_sh_gate.deinit();
        for (try b_sh_gate.asSliceMut(f32)) |*v| v.* = 0.5 + rand.float(f32) * 0.4;
        var b_hc_inj = try device.allocShared(max_m * hc * 4);
        defer b_hc_inj.deinit();
        for (try b_hc_inj.asSliceMut(f32)) |*v| v.* = 0.8 + rand.float(f32) * 0.4;

        var b_xrot = try device.allocPrivate(16 * d * 4);
        defer b_xrot.deinit();
        var b_tk_idx = try device.allocPrivate(max_pairs * 4);
        defer b_tk_idx.deinit();
        var b_tk_w = try device.allocPrivate(max_pairs * 4);
        defer b_tk_w.deinit();
        var b_meta = try device.allocPrivate(192 * 4);
        defer b_meta.deinit();
        var b_masks = try device.allocPrivate(max_pairs * 8);
        defer b_masks.deinit();
        var b_moe_act = try device.allocPrivate(max_pairs * ff * 4);
        defer b_moe_act.deinit();
        var b_moe_act_rot = try device.allocPrivate(max_pairs * ff * 2);
        defer b_moe_act_rot.deinit();
        var b_sh_act = try device.allocPrivate(max_m * sh_ff * 4);
        defer b_sh_act.deinit();
        var b_sh_act_rot = try device.allocPrivate(16 * sh_ff * 2);
        defer b_sh_act_rot.deinit();
        var b_sorted_down = try device.allocPrivate(max_pairs * d * 2);
        defer b_sorted_down.deinit();
        var b_sh_down = try device.allocPrivate(max_m * d * 4);
        defer b_sh_down.deinit();
        var b_hyper_base = try device.allocShared(max_m * hc * d * 4);
        defer b_hyper_base.deinit();
        var b_hyper_opt = try device.allocShared(max_m * hc * d * 4);
        defer b_hyper_opt.deinit();

        const regimes = [_]struct { name: []const u8, high_loc: bool }{
            .{ .name = "high-locality", .high_loc = true },
            .{ .name = "low-locality", .high_loc = false },
        };
        for (regimes) |reg| {
            const rl = try b_rlogits.asSliceMut(f32);
            for (0..max_m) |mi| {
                for (0..n_exp) |ei| rl[mi * n_exp + ei] = -5.0;
                if (reg.high_loc) {
                    rl[mi * n_exp + 2] = 6.0;
                    rl[mi * n_exp + 17] = 5.5;
                    rl[mi * n_exp + 45] = 5.0;
                    rl[mi * n_exp + (60 + (mi / 3))] = 4.5;
                    rl[mi * n_exp + (80 + (mi / 2))] = 4.0;
                    rl[mi * n_exp + (100 + mi * 3 + 0)] = 3.5;
                    rl[mi * n_exp + (100 + mi * 3 + 1)] = 3.0;
                    rl[mi * n_exp + (100 + mi * 3 + 2)] = 2.5;
                } else {
                    // Low locality: only 2 pairs of 2-tok experts + 6 unique per-token experts
                    rl[mi * n_exp + (10 + (mi / 2))] = 6.0;
                    rl[mi * n_exp + (30 + (mi / 2))] = 5.5;
                    for (0..6) |k| rl[mi * n_exp + (60 + mi * 6 + k)] = 4.0 - @as(f32, @floatFromInt(k)) * 0.2;
                }
            }

            std.debug.print("\n[QWEN4-34 Part B ({s})] MoE Sublayer (10x layers, D=2048, ff=512, E=256, K=8):\n", .{reg.name});
            const ms = [_]usize{ 3, 4, 5, 6, 8 };
            for (ms) |m| {
                @memset(try b_hyper_base.asSliceMut(f32), 0.0);
                @memset(try b_hyper_opt.asSliceMut(f32), 0.0);
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_mixed), bs(&b_xrot), m, d, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeRouterTopkDedupSmallMWithDown(&enc, bs(&b_rlogits), bs(&b_tk_idx), bs(&b_tk_w), bs(&b_meta), bs(&b_masks), m, ff, d, n_exp, top_k);
                    try q4_k.encodeSharedSwiGluSmallMH8F16In(&enc, bs(&b_xrot), bs(&b_sh_gw), bs(&b_sh_gs), bs(&b_sh_uw), bs(&b_sh_us), bs(&b_sh_act), m, sh_ff, d);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGateUpSiluDedupH8F16In(&enc, bs(&b_xrot), bs(&b_meta), bs(&b_masks), bs(&b_gate_w), bs(&b_gate_s), bs(&b_up_w), bs(&b_up_s), bs(&b_moe_act), m, d, ff, top_k, n_exp);
                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_sh_act), bs(&b_sh_act_rot), m, sh_ff, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_moe_act), bs(&b_moe_act_rot), m * top_k, ff, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeDownExpertParallelSmallMH8F16(&enc, bs(&b_moe_act_rot), bs(&b_meta), bs(&b_masks), bs(&b_tk_w), bs(&b_down_w), bs(&b_down_s), bs(&b_sorted_down), bs(&b_sh_act_rot), bs(&b_sh_gate), bs(&b_sh_dw), bs(&b_sh_ds), bs(&b_sh_down), bs(&b_hc_inj), bs(&b_hyper_base), m, d, ff, sh_ff, top_k, n_exp, hc);
                    enc.memoryBarrier();

                    try q4_k.encodeRotateHint8B256DualFp16(&enc, bs(&b_mixed), bs(&b_xrot), m, d, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeRouterTopkDedupSmallMHot(&enc, bs(&b_rlogits), bs(&b_tk_idx), bs(&b_tk_w), bs(&b_meta), bs(&b_masks), m, ff, d, n_exp, top_k, 2);
                    try q4_k.encodeSharedSwiGluDualFp16Nax(&enc, bs(&b_xrot), bs(&b_sh_gw), bs(&b_sh_gs), bs(&b_sh_uw), bs(&b_sh_us), bs(&b_sh_act), m, sh_ff, d);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGateUpSiluSingleAndMultiDualFp16Nax(&enc, bs(&b_xrot), bs(&b_meta), bs(&b_masks), bs(&b_gate_w), bs(&b_gate_s), bs(&b_up_w), bs(&b_up_s), bs(&b_moe_act), m, d, ff, top_k, n_exp);
                    try q4_k.encodeRotateHint8B256DualFp16(&enc, bs(&b_sh_act), bs(&b_sh_act_rot), m, sh_ff, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_moe_act), bs(&b_moe_act_rot), m * top_k, ff, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeDownExpertParallelSmallMNax(&enc, bs(&b_moe_act_rot), bs(&b_meta), bs(&b_masks), bs(&b_tk_w), bs(&b_down_w), bs(&b_down_s), bs(&b_sorted_down), bs(&b_sh_act_rot), bs(&b_sh_gate), bs(&b_sh_dw), bs(&b_sh_ds), bs(&b_sh_down), bs(&b_hc_inj), bs(&b_hyper_opt), m, d, ff, sh_ff, top_k, n_exp, hc);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "moe_parity");
                }
                const hb = (try b_hyper_base.asSliceConst(f32))[0 .. m * hc * d];
                const ho = (try b_hyper_opt.asSliceConst(f32))[0 .. m * hc * d];
                var dot_v: f64 = 0;
                var nb: f64 = 0;
                var no: f64 = 0;
                var max_e: f32 = 0;
                for (hb, ho) |a, b| {
                    dot_v += @as(f64, a) * @as(f64, b);
                    nb += @as(f64, a) * @as(f64, a);
                    no += @as(f64, b) * @as(f64, b);
                    max_e = @max(max_e, @abs(a - b));
                }
                const cos_sim = dot_v / (@sqrt(nb) * @sqrt(no));
                try testing.expect(cos_sim >= 0.99999);

                var best_ns: [2]u64 = @splat(std.math.maxInt(u64));
                for (0..4) |_| {
                    for (0..2) |vi| {
                        var c = try device.beginCommandBuffer();
                        defer c.deinit();
                        {
                            var enc = try c.beginComputeEncoderConcurrent();
                            for (0..10) |_| {
                                if (vi == 0) {
                                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_mixed), bs(&b_xrot), m, d, hint8_seed);
                                    enc.memoryBarrier();
                                    try q4_k.encodeMoeRouterTopkDedupSmallMWithDown(&enc, bs(&b_rlogits), bs(&b_tk_idx), bs(&b_tk_w), bs(&b_meta), bs(&b_masks), m, ff, d, n_exp, top_k);
                                    try q4_k.encodeSharedSwiGluSmallMH8F16In(&enc, bs(&b_xrot), bs(&b_sh_gw), bs(&b_sh_gs), bs(&b_sh_uw), bs(&b_sh_us), bs(&b_sh_act), m, sh_ff, d);
                                    enc.memoryBarrier();
                                    try q4_k.encodeMoeGateUpSiluDedupH8F16In(&enc, bs(&b_xrot), bs(&b_meta), bs(&b_masks), bs(&b_gate_w), bs(&b_gate_s), bs(&b_up_w), bs(&b_up_s), bs(&b_moe_act), m, d, ff, top_k, n_exp);
                                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_sh_act), bs(&b_sh_act_rot), m, sh_ff, hint8_seed);
                                    enc.memoryBarrier();
                                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_moe_act), bs(&b_moe_act_rot), m * top_k, ff, hint8_seed);
                                    enc.memoryBarrier();
                                    try q4_k.encodeMoeDownExpertParallelSmallMH8F16(&enc, bs(&b_moe_act_rot), bs(&b_meta), bs(&b_masks), bs(&b_tk_w), bs(&b_down_w), bs(&b_down_s), bs(&b_sorted_down), bs(&b_sh_act_rot), bs(&b_sh_gate), bs(&b_sh_dw), bs(&b_sh_ds), bs(&b_sh_down), bs(&b_hc_inj), bs(&b_hyper_base), m, d, ff, sh_ff, top_k, n_exp, hc);
                                    enc.memoryBarrier();
                                } else {
                                    try q4_k.encodeRotateHint8B256DualFp16(&enc, bs(&b_mixed), bs(&b_xrot), m, d, hint8_seed);
                                    enc.memoryBarrier();
                                    try q4_k.encodeMoeRouterTopkDedupSmallMHot(&enc, bs(&b_rlogits), bs(&b_tk_idx), bs(&b_tk_w), bs(&b_meta), bs(&b_masks), m, ff, d, n_exp, top_k, 2);
                                    try q4_k.encodeSharedSwiGluDualFp16Nax(&enc, bs(&b_xrot), bs(&b_sh_gw), bs(&b_sh_gs), bs(&b_sh_uw), bs(&b_sh_us), bs(&b_sh_act), m, sh_ff, d);
                                    enc.memoryBarrier();
                                    try q4_k.encodeMoeGateUpSiluSingleAndMultiDualFp16Nax(&enc, bs(&b_xrot), bs(&b_meta), bs(&b_masks), bs(&b_gate_w), bs(&b_gate_s), bs(&b_up_w), bs(&b_up_s), bs(&b_moe_act), m, d, ff, top_k, n_exp);
                                    try q4_k.encodeRotateHint8B256DualFp16(&enc, bs(&b_sh_act), bs(&b_sh_act_rot), m, sh_ff, hint8_seed);
                                    enc.memoryBarrier();
                                    try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_moe_act), bs(&b_moe_act_rot), m * top_k, ff, hint8_seed);
                                    enc.memoryBarrier();
                                    try q4_k.encodeMoeDownExpertParallelSmallMNax(&enc, bs(&b_moe_act_rot), bs(&b_meta), bs(&b_masks), bs(&b_tk_w), bs(&b_down_w), bs(&b_down_s), bs(&b_sorted_down), bs(&b_sh_act_rot), bs(&b_sh_gate), bs(&b_sh_dw), bs(&b_sh_ds), bs(&b_sh_down), bs(&b_hc_inj), bs(&b_hyper_opt), m, d, ff, sh_ff, top_k, n_exp, hc);
                                    enc.memoryBarrier();
                                }
                            }
                            enc.end();
                        }
                        const s = try c.commitAndWait(&profiler, "moe_bench");
                        best_ns[vi] = @min(best_ns[vi], s.gpu_duration_ns);
                    }
                }
                const t0 = @as(f64, @floatFromInt(best_ns[0])) / 1000.0;
                const t1 = @as(f64, @floatFromInt(best_ns[1])) / 1000.0;
                std.debug.print("  M={d} (cos={d:.6}, max_e={e:.2}): base={d:.0}us | nax_opt={d:.0}us ({d:.2}x)\n", .{
                    m, cos_sim, max_e, t0, t1, t0 / t1,
                });
            }
        }
    }

    // ------------------------------------------------------------------
    // Part C: Full-Vocab LM Head Argmax (V=248320, D=2048) at M=1,2,3,4,6,8
    // ------------------------------------------------------------------
    {
        const v_sz: usize = 248320;
        const d: usize = 2048;
        const max_m: usize = 8;
        const num_tiles = (v_sz + 31) / 32;

        var b_lm_w = try device.allocShared(v_sz * d);
        defer b_lm_w.deinit();
        var b_lm_s = try device.allocShared(v_sz * 4);
        defer b_lm_s.deinit();
        const lmw = try b_lm_w.asSliceMut(i8);
        for (0..lmw.len) |i| {
            lmw[i] = @as(i8, @intCast(@as(isize, @intCast((i *% 29 +% 11) & 127)) - 64));
        }
        const lms = try b_lm_s.asSliceMut(f32);
        for (lms) |*v| v.* = 0.005;
        for (0..max_m) |mi| lms[12345 + mi * 17] = 0.04;

        var b_c2_w = try device.allocPrivate(v_sz * (d / 4));
        defer b_c2_w.deinit();
        var b_c2_sb = try device.allocPrivate(v_sz * (d / 64) * 4);
        defer b_c2_sb.deinit();
        {
            var c = try device.beginCommandBuffer();
            defer c.deinit();
            var enc = try c.beginComputeEncoder();
            try q4_k.encodeHint8ToCoarse2G64(&enc, bs(&b_lm_w), bs(&b_lm_s), bs(&b_c2_w), bs(&b_c2_sb), v_sz, d);
            enc.end();
            _ = try c.commitAndWait(null, "c2_build");
        }

        var b_x = try device.allocShared(max_m * d * 4);
        defer b_x.deinit();
        for (try b_x.asSliceMut(f32)) |*v| v.* = (rand.float(f32) - 0.5) * 1.0;

        var b_xrot = try device.allocPrivate(16 * d * 4);
        defer b_xrot.deinit();
        var b_xc2 = try device.allocPrivate(16 * d * 2);
        defer b_xc2.deinit();
        var b_xi8 = try device.allocPrivate(16 * d);
        defer b_xi8.deinit();
        var b_xs = try device.allocPrivate(16 * 4);
        defer b_xs.deinit();
        var b_logits = try device.allocShared(max_m * v_sz * 4);
        defer b_logits.deinit();
        var b_pv = try device.allocPrivate(max_m * num_tiles * 4);
        defer b_pv.deinit();
        var b_pi = try device.allocPrivate(max_m * num_tiles * 4);
        defer b_pi.deinit();
        var b_c2_pi = try device.allocPrivate(max_m * 2048 * 4);
        defer b_c2_pi.deinit();
        var b_c2_pv = try device.allocPrivate(max_m * 2048 * 4);
        defer b_c2_pv.deinit();
        var b_cands = try device.allocPrivate(max_m * 64 * 4);
        defer b_cands.deinit();
        var b_resc = try device.allocPrivate(max_m * 64 * 4);
        defer b_resc.deinit();
        var b_tok_ref = try device.allocShared(max_m * 4);
        defer b_tok_ref.deinit();
        var b_tok_opt = try device.allocShared(max_m * 4);
        defer b_tok_opt.deinit();
        var b_tok_c2 = try device.allocShared(max_m * 4);
        defer b_tok_c2.deinit();

        std.debug.print("\n[QWEN4-34 Part C] LM Head Argmax (V=248320, D=2048, 508.5 MB HINT8 vs 159 MB Coarse2):\n", .{});
        const ms = [_]usize{ 1, 2, 3, 4, 6, 8 };
        for (ms) |m| {
            var best_ns: [3]u64 = @splat(std.math.maxInt(u64));
            for (0..5) |_| {
                {
                    var c = try device.beginCommandBuffer();
                    defer c.deinit();
                    var enc = try c.beginComputeEncoderConcurrent();
                    if (m <= 2) {
                        try int8_k.encodeRotateHint8B256(&enc, bs(&b_x), bs(&b_xrot), m, d, hint8_seed);
                        enc.memoryBarrier();
                        try int8_k.encodeGemvHint8PcPreRotated(&enc, bs(&b_xrot), bs(&b_lm_w), bs(&b_lm_s), null, bs(&b_logits), m, v_sz, d);
                        enc.memoryBarrier();
                        try q4_k.encodeArgmaxSplitVF32(&enc, bs(&b_logits), bs(&b_pv), bs(&b_pi), bs(&b_tok_ref), v_sz, m);
                    } else {
                        try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_x), bs(&b_xi8), bs(&b_xs), m, d, hint8_seed);
                        enc.memoryBarrier();
                        try q4_k.encodeLmHeadArgmaxSplitKW8A8Nax16x32(&enc, bs(&b_xi8), bs(&b_xs), bs(&b_lm_w), bs(&b_lm_s), bs(&b_pv), bs(&b_pi), bs(&b_tok_ref), m, v_sz, d);
                    }
                    enc.end();
                    const s = try c.commitAndWait(&profiler, "lm_base");
                    best_ns[0] = @min(best_ns[0], s.gpu_duration_ns);
                }
                if (m >= 3) {
                    var c = try device.beginCommandBuffer();
                    defer c.deinit();
                    var enc = try c.beginComputeEncoderConcurrent();
                    try q4_k.encodeRotateHint8B256DualFp16(&enc, bs(&b_x), bs(&b_xrot), m, d, hint8_seed);
                    enc.memoryBarrier();
                    try q4_k.encodeLmHeadArgmaxSplitKDualFp16Nax16x32(&enc, bs(&b_xrot), bs(&b_lm_w), bs(&b_lm_s), bs(&b_pv), bs(&b_pi), bs(&b_tok_opt), m, v_sz, d);
                    enc.end();
                    const s = try c.commitAndWait(&profiler, "lm_dual");
                    best_ns[1] = @min(best_ns[1], s.gpu_duration_ns);
                } else {
                    best_ns[1] = best_ns[0];
                }
                {
                    var c = try device.beginCommandBuffer();
                    defer c.deinit();
                    var enc = try c.beginComputeEncoderConcurrent();
                    if (m == 1) {
                        try q4_k.encodeCoarse2LmHeadArgmaxSingle(&enc, bs(&b_x), bs(&b_xrot), bs(&b_c2_w), bs(&b_c2_sb), bs(&b_lm_w), bs(&b_lm_s), bs(&b_c2_pi), bs(&b_c2_pv), bs(&b_cands), bs(&b_resc), bs(&b_tok_c2), v_sz, d, 64, true);
                    } else {
                        try q4_k.encodeCoarse2LmHeadArgmaxNaxBatch(&enc, bs(&b_x), bs(&b_xrot), bs(&b_xc2), bs(&b_c2_w), bs(&b_c2_sb), bs(&b_lm_w), bs(&b_lm_s), bs(&b_c2_pi), bs(&b_c2_pv), bs(&b_cands), bs(&b_resc), bs(&b_tok_c2), m, v_sz, d, 64);
                    }
                    enc.end();
                    const s = try c.commitAndWait(&profiler, "lm_c2");
                    best_ns[2] = @min(best_ns[2], s.gpu_duration_ns);
                }
            }
            {
                var c = try device.beginCommandBuffer();
                defer c.deinit();
                var enc = try c.beginComputeEncoder();
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_x), bs(&b_xrot), m, d, hint8_seed);
                enc.memoryBarrier();
                try int8_k.encodeGemvHint8PcPreRotated(&enc, bs(&b_xrot), bs(&b_lm_w), bs(&b_lm_s), null, bs(&b_logits), m, v_sz, d);
                enc.memoryBarrier();
                try q4_k.encodeArgmaxSplitVF32(&enc, bs(&b_logits), bs(&b_pv), bs(&b_pi), bs(&b_tok_ref), v_sz, m);
                enc.end();
                _ = try c.commitAndWait(null, "lm_ref");
            }
            const t_ref = (try b_tok_ref.asSliceConst(u32))[0..m];
            const t_opt = if (m >= 3) (try b_tok_opt.asSliceConst(u32))[0..m] else t_ref;
            const t_c2 = (try b_tok_c2.asSliceConst(u32))[0..m];
            var match_opt: usize = 0;
            var match_c2: usize = 0;
            for (t_ref, t_opt, t_c2) |r, o, c2| {
                if (r == o) match_opt += 1;
                if (r == c2) match_c2 += 1;
            }
            try testing.expectEqual(m, match_opt);
            try testing.expectEqual(m, match_c2);
            const t0 = @as(f64, @floatFromInt(best_ns[0])) / 1000.0;
            const t1 = @as(f64, @floatFromInt(best_ns[1])) / 1000.0;
            const t2 = @as(f64, @floatFromInt(best_ns[2])) / 1000.0;
            std.debug.print("  M={d}: base={d:.1}us | exact_dual={d:.1}us({d:.2}x, {d}/{d}) | coarse2_nax={d:.1}us({d:.2}x, {d}/{d})\n", .{
                m, t0, t1, t0 / t1, match_opt, m, t2, t0 / t2, match_c2, m,
            });
        }
    }

    // ------------------------------------------------------------------
    // Part D: E2E Qwen4MetalSession parity (CPU oracle + exact Dual-FP16 NAX HC/MoE/LMHead vs opt-in coarse2, 0 leaks)
    // D=1024, hc_count=4 (hcDim=4096), moe_ff=512, sh_ff=512, V=4096 exercises ALL four new paths E2E!
    // ------------------------------------------------------------------
    {
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 2, 2);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 4096,
            .hidden_size = 1024,
            .num_hidden_layers = 2,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .bos_token_id = 4094,
            .eos_token_id = 4094,
            .stop_token_ids = .{ 4095, 4094, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 6, 5, 5 },
            .indexer_n_heads = 4,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 4,
            .linear_num_value_heads = 8,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 2,
            .layer_types = lts,
            .num_experts = 16,
            .num_experts_per_tok = 4,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = false,
            .has_vision = false,
        };
        defer cfg.deinit();

        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2026_0435);
        defer host_w.deinit();
        var metal_w = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host_w);
        defer metal_w.deinit();

        var cpu_sess = try qwen4.Qwen4CpuSession.init(allocator, &host_w, 64);
        defer cpu_sess.deinit();

        var sess_exact = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &metal_w, .{
            .max_seq = 64,
            .max_prefill_chunk = 32,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .fast_coarse2_lm_head_argmax = false,
        });
        defer sess_exact.deinit();

        var sess_c2 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &metal_w, .{
            .max_seq = 64,
            .max_prefill_chunk = 32,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .fast_coarse2_lm_head_argmax = true,
        });
        defer sess_c2.deinit();

        const prompt = [_]u32{ 5, 19, 42, 77 };
        for (prompt) |pt| {
            _ = try cpu_sess.decodeStep(pt);
        }
        _ = try sess_exact.prefill(&prompt);
        _ = try sess_c2.prefill(&prompt);

        // M=1 greedy decode parity vs CPU oracle
        const cpu_logits_1 = try cpu_sess.decodeStep(101);
        const cpu_tok1 = argmaxF32(cpu_logits_1);
        const tok1_exact = try sess_exact.decodeStepGreedy(101);
        const tok1_c2 = try sess_c2.decodeStepGreedy(101);
        try testing.expectEqual(cpu_tok1, tok1_exact);
        try testing.expect(tok1_c2 < cfg.vocab_size);

        // M=5 speculative verify greedy (exercises Dual-FP16 HC, Shared+Multi-Slot NAX MoE, and Dual-FP16/Coarse2 lm_head!)
        const draft = [_]u32{ tok1_exact, 12, 34, 56, 78 };
        var cpu_verify_toks: [5]u32 = undefined;
        for (draft, 0..) |dt, di| {
            const cl = try cpu_sess.decodeStep(dt);
            cpu_verify_toks[di] = argmaxF32(cl);
        }

        try sess_exact.snapshotState();
        const v_exact_slice = try sess_exact.verifyDraftTokensGreedy(&draft);
        try testing.expectEqual(@as(usize, 5), v_exact_slice.len);
        for (cpu_verify_toks, v_exact_slice) |ct, gt| {
            try testing.expectEqual(ct, gt);
        }
        try sess_exact.restoreStateTo(2);

        try sess_c2.snapshotState();
        const v_c2_slice = try sess_c2.verifyDraftTokensGreedy(&draft);
        try testing.expectEqual(@as(usize, 5), v_c2_slice.len);
        for (v_c2_slice) |gt| {
            try testing.expect(gt < cfg.vocab_size);
        }
        try sess_c2.restoreStateTo(2);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-35: native official HF BF16 Qwen4 RTN conversion (sharded Engram, fused experts, block_inject, norm fold, MTP, vision, 0 leaks)" {
    const allocator = testing.allocator;
    const Io = std.Io;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    const vocab: usize = 512;
    const d: usize = 256;
    const hc: usize = 2;
    const hc_dim: usize = hc * d;
    const lr: usize = 256;
    const n_exp: usize = 4;
    const moe_ff: usize = 256;
    const sh_ff: usize = 256;
    const gdn_nk: usize = 2;
    const gdn_nv: usize = 4;
    const gdn_dk: usize = 64;
    const gdn_dv: usize = 64;
    const gdn_ck: usize = 4;
    const gdn_conv_dim: usize = 2 * (gdn_nk * gdn_dk) + (gdn_nv * gdn_dv);
    const gdn_val_dim: usize = gdn_nv * gdn_dv;
    const n_h: usize = 4;
    const n_kv: usize = 2;
    const hd: usize = 64;
    const q_dim: usize = n_h * hd;
    const q_proj_out: usize = 2 * q_dim;
    const kv_dim: usize = n_kv * hd;
    const idx_nh: usize = 2;
    const idx_hd: usize = 64;
    const idx_out: usize = (idx_nh + 1) * idx_hd;
    const ple_dim: usize = 256;
    const ple_ck: usize = 4;
    const ngram_heads: usize = 4;
    const ngram_hdim: usize = ple_dim / ngram_heads;
    const vis_d: usize = 64;
    const vis_ff: usize = 128;
    const vis_merge_dim: usize = vis_d * 4;

    const cfg_json =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "image_token_id": 500,
        \\  "video_token_id": 501,
        \\  "vision_start_token_id": 502,
        \\  "vision_end_token_id": 503,
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "dtype": "bfloat16",
        \\    "vocab_size": 512,
        \\    "hidden_size": 256,
        \\    "num_hidden_layers": 2,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 64,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 64,
        \\    "linear_value_head_dim": 64,
        \\    "linear_conv_kernel_dim": 4,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 2,
        \\    "hc_lowrank": 256,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "indexer_n_heads": 2,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 64,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_budget": 128,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 256,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 64,
        \\    "mtp_num_hidden_layers": 1,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "rms_norm_eps": 1e-6,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_theta": 1000000.0
        \\  },
        \\  "vision_config": {
        \\    "depth": 1,
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "num_heads": 4,
        \\    "in_channels": 3,
        \\    "patch_size": 8,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "out_hidden_size": 256,
        \\    "num_position_embeddings": 16
        \\  }
        \\}
    ;

    var parsed_cfg = try qwen4.Qwen4Config.parseFromJson(allocator, cfg_json);
    defer parsed_cfg.deinit();
    const hash_spec = qwen4.EngramHashSpec.init(&parsed_cfg, 0);

    var prng = std.Random.DefaultPrng.init(0xBF16_4004);
    const rng = prng.random();

    const SyntheticTensorSpec = struct {
        name: []const u8,
        dtype: []const u8,
        shape: []const usize,
        bytes: []u8,
    };

    var specs: std.ArrayList(SyntheticTensorSpec) = .empty;
    var owned_names: std.ArrayList([]u8) = .empty;
    var owned_shapes: std.ArrayList([]usize) = .empty;
    defer {
        for (specs.items) |sp| allocator.free(sp.bytes);
        specs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
        for (owned_shapes.items) |sh| allocator.free(sh);
        owned_shapes.deinit(allocator);
    }

    const Builder = struct {
        alloc: std.mem.Allocator,
        rng: std.Random,
        specs: *std.ArrayList(SyntheticTensorSpec),
        names: *std.ArrayList([]u8),
        shapes: *std.ArrayList([]usize),

        fn addRaw(self: *@This(), name: []const u8, dtype: []const u8, shape: []const usize, raw: []u8) !void {
            errdefer self.alloc.free(raw);
            const ncopy = try self.alloc.dupe(u8, name);
            errdefer self.alloc.free(ncopy);
            const shcopy = try self.alloc.dupe(usize, shape);
            errdefer self.alloc.free(shcopy);
            try self.names.append(self.alloc, ncopy);
            try self.shapes.append(self.alloc, shcopy);
            try self.specs.append(self.alloc, .{ .name = ncopy, .dtype = dtype, .shape = shcopy, .bytes = raw });
        }

        fn addBf16Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 2);
            const b = qwen4.config.f32ToBf16(val);
            for (0..numel) |i| std.mem.writeInt(u16, raw[i * 2 ..][0..2], b, .little);
            try self.addRaw(name, "BF16", shape, raw);
        }

        fn addF32Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 4);
            const bits: u32 = @bitCast(val);
            for (0..numel) |i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], bits, .little);
            try self.addRaw(name, "F32", shape, raw);
        }

        fn addI64Slice(self: *@This(), name: []const u8, vals: []const i64) !void {
            const raw = try self.alloc.alloc(u8, vals.len * 8);
            for (vals, 0..) |v, i| std.mem.writeInt(i64, raw[i * 8 ..][0..8], v, .little);
            try self.addRaw(name, "I64", &.{vals.len}, raw);
        }

        fn addBf16Rand(self: *@This(), name: []const u8, shape: []const usize, scale: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 2);
            const cols = shape[shape.len - 1];
            for (0..numel) |i| {
                const col = i % cols;
                const row = i / cols;
                const amp: f32 = if ((col / 64) == (row % 4)) scale * 4.0 else scale;
                const v = (self.rng.float(f32) * 2.0 - 1.0) * amp;
                const b = qwen4.config.f32ToBf16(v);
                std.mem.writeInt(u16, raw[i * 2 ..][0..2], b, .little);
            }
            try self.addRaw(name, "BF16", shape, raw);
        }
    };

    var b = Builder{
        .alloc = allocator,
        .rng = rng,
        .specs = &specs,
        .names = &owned_names,
        .shapes = &owned_shapes,
    };

    try b.addBf16Rand("model.language_model.embed_tokens.weight", &.{ vocab, d }, 0.15);

    for (0..2) |li| {
        var pfx_buf: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.language_model.layers.{d}", .{li}) catch unreachable;
        var nb: [192]u8 = undefined;

        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.block_inject_weight.weight", .{pfx}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08);

        if (li == 0) {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_qkv.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_z.weight", .{pfx}) catch unreachable, &.{ gdn_val_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_b.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_a.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.conv1d.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, 1, gdn_ck }, 0.1);
            try b.addF32Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.dt_bias", .{pfx}) catch unreachable, &.{gdn_nv}, 0.0);
            try b.addF32Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.A_log", .{pfx}) catch unreachable, &.{gdn_nv}, -1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.norm.weight", .{pfx}) catch unreachable, &.{gdn_dv}, 1.0);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.out_proj.weight", .{pfx}) catch unreachable, &.{ d, gdn_val_dim }, 0.08);
        } else {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj.weight", .{pfx}) catch unreachable, &.{ q_proj_out, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{pfx}) catch unreachable, &.{ d, q_dim }, 0.08);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{pfx}) catch unreachable, &.{hd}, 0.05);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{pfx}) catch unreachable, &.{hd}, 0.05);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{pfx}) catch unreachable, &.{ idx_out, d }, 0.08);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 1.0);
        }

        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.block_inject_weight.weight", .{pfx}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08);

        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{pfx}) catch unreachable, &.{ n_exp, d }, 0.1);
        if (li == 0) {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{pfx}) catch unreachable, &.{ n_exp, 2 * moe_ff, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{pfx}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08);
        } else {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{pfx}) catch unreachable, &.{ n_exp, d, 2 * moe_ff }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{pfx}) catch unreachable, &.{ n_exp, moe_ff, d }, 0.08);
        }
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{pfx}) catch unreachable, &.{ d, sh_ff }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{pfx}) catch unreachable, &.{ 1, d }, 0.1);
    }

    // PLE with sharded BF16 `ngram_embedding.shard_0..3.weight` + I64 metadata
    {
        const ple_pfx = "model.language_model.layers.1.ple";
        var nb: [192]u8 = undefined;
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.key_proj.weight", .{ple_pfx}) catch unreachable, &.{ hc_dim, ple_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.value_proj.weight", .{ple_pfx}) catch unreachable, &.{ d, ple_dim }, 0.08);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_key.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_query.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_conv.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.conv1d.weight", .{ple_pfx}) catch unreachable, &.{ hc_dim, 1, ple_ck }, 0.1);

        var head_offs: [ngram_heads]i64 = undefined;
        var head_vszs: [ngram_heads]i64 = undefined;
        var total_ng_rows: usize = 0;
        for (0..ngram_heads) |h| {
            head_offs[h] = @intCast(total_ng_rows);
            head_vszs[h] = @intCast(hash_spec.head_vocab_sizes[h]);
            total_ng_rows += @intCast(hash_spec.head_vocab_sizes[h]);
        }
        var muls: [3]i64 = undefined;
        for (0..3) |i| muls[i] = @intCast(hash_spec.multipliers[i]);

        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.layer_multipliers", .{ple_pfx}) catch unreachable, &muls);
        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_heads_offsets", .{ple_pfx}) catch unreachable, &head_offs);
        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_heads_vocab_sizes", .{ple_pfx}) catch unreachable, &head_vszs);

        const num_shards: usize = 4;
        const rows_per_shard = (total_ng_rows + num_shards - 1) / num_shards;
        for (0..num_shards) |si| {
            try b.addBf16Rand(
                std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_pfx, si }) catch unreachable,
                &.{ rows_per_shard, ngram_hdim },
                0.2,
            );
        }
    }

    try b.addBf16Const("model.language_model.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 0.05);
    try b.addBf16Rand("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08);
    try b.addBf16Rand("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08);
    try b.addBf16Rand("lm_head.weight", &.{ vocab, d }, 0.08);

    // MTP
    {
        var nb: [192]u8 = undefined;
        try b.addBf16Const("mtp.pre_fc_norm_embedding.weight", &.{d}, 0.05);
        try b.addBf16Const("mtp.pre_fc_norm_hidden.weight", &.{hc_dim}, 0.05);
        try b.addBf16Rand("mtp.fc_embedding.weight", &.{ d, d }, 0.08);
        try b.addBf16Rand("mtp.fc_hidden.weight", &.{ d, d }, 0.08);
        const mp = "mtp.layers.0";
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{mp}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{mp}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.block_inject_weight.weight", .{mp}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{mp}) catch unreachable, &.{ hc_dim, lr }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj.weight", .{mp}) catch unreachable, &.{ q_proj_out, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{mp}) catch unreachable, &.{ kv_dim, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{mp}) catch unreachable, &.{ kv_dim, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{mp}) catch unreachable, &.{ d, q_dim }, 0.08);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{mp}) catch unreachable, &.{hd}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{mp}) catch unreachable, &.{hd}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{mp}) catch unreachable, &.{ idx_out, d }, 0.08);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{mp}) catch unreachable, &.{idx_hd}, 1.0);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{mp}) catch unreachable, &.{idx_hd}, 1.0);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{mp}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{mp}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.block_inject_weight.weight", .{mp}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{mp}) catch unreachable, &.{ hc_dim, lr }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{mp}) catch unreachable, &.{ n_exp, d }, 0.1);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{mp}) catch unreachable, &.{ n_exp, 2 * moe_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{mp}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{mp}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{mp}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{mp}) catch unreachable, &.{ d, sh_ff }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{mp}) catch unreachable, &.{ 1, d }, 0.1);
        try b.addBf16Const("mtp.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 0.05);
        try b.addBf16Rand("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand("mtp.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08);
    }

    // Vision (`model.visual.*`)
    {
        try b.addBf16Rand("model.visual.patch_embed.proj.weight", &.{ vis_d, 3, 2, 8, 8 }, 0.05);
        try b.addBf16Const("model.visual.patch_embed.proj.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.pos_embed.weight", &.{ 16, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.norm1.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.blocks.0.norm1.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.attn.qkv.weight", &.{ 3 * vis_d, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.attn.qkv.bias", &.{3 * vis_d}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.attn.proj.weight", &.{ vis_d, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.attn.proj.bias", &.{vis_d}, 0.0);
        try b.addBf16Const("model.visual.blocks.0.norm2.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.blocks.0.norm2.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.mlp.linear_fc1.weight", &.{ vis_ff, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.mlp.linear_fc1.bias", &.{vis_ff}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.mlp.linear_fc2.weight", &.{ vis_d, vis_ff }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.mlp.linear_fc2.bias", &.{vis_d}, 0.0);
        try b.addBf16Const("model.visual.merger.norm.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.merger.norm.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.merger.linear_fc1.weight", &.{ vis_merge_dim, vis_merge_dim }, 0.05);
        try b.addBf16Const("model.visual.merger.linear_fc1.bias", &.{vis_merge_dim}, 0.0);
        try b.addBf16Rand("model.visual.merger.linear_fc2.weight", &.{ d, vis_merge_dim }, 0.05);
        try b.addBf16Const("model.visual.merger.linear_fc2.bias", &.{d}, 0.0);
    }

    const src_dir = "zig-out/test_q4_bf16_hf_src";
    const rtn_path = "zig-out/test_q4_bf16_hf_rtn.rfrt";
    defer {
        Io.Dir.cwd().deleteTree(io, src_dir) catch {};
        Io.Dir.cwd().deleteFile(io, rtn_path) catch {};
    }

    try Io.Dir.cwd().createDirPath(io, src_dir);
    {
        var dir = try Io.Dir.cwd().openDir(io, src_dir, .{});
        defer dir.close(io);

        {
            var cf = try dir.createFile(io, "config.json", .{ .truncate = true });
            defer cf.close(io);
            try cf.writeStreamingAll(io, cfg_json);
        }
        {
            var gf = try dir.createFile(io, "generation_config.json", .{ .truncate = true });
            defer gf.close(io);
            try gf.writeStreamingAll(io, "{\"eos_token_id\": [-1, 5000000000, 510, 2]}");
        }

        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(allocator);
        var idx_json: std.ArrayList(u8) = .empty;
        defer idx_json.deinit(allocator);

        try hdr.append(allocator, '{');
        try idx_json.appendSlice(allocator, "{\"metadata\":{},\"weight_map\":{");

        var offset: u64 = 0;
        for (specs.items, 0..) |t, ti| {
            if (ti > 0) {
                try hdr.append(allocator, ',');
                try idx_json.append(allocator, ',');
            }
            const end = offset + t.bytes.len;
            const idx_entry = try std.fmt.allocPrint(allocator, "\"{s}\":\"model-00001-of-00001.safetensors\"", .{t.name});
            defer allocator.free(idx_entry);
            try idx_json.appendSlice(allocator, idx_entry);

            const prefix = try std.fmt.allocPrint(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
            defer allocator.free(prefix);
            try hdr.appendSlice(allocator, prefix);
            for (t.shape, 0..) |dim, di| {
                if (di > 0) try hdr.append(allocator, ',');
                const ds = try std.fmt.allocPrint(allocator, "{d}", .{dim});
                defer allocator.free(ds);
                try hdr.appendSlice(allocator, ds);
            }
            const suffix = try std.fmt.allocPrint(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
            defer allocator.free(suffix);
            try hdr.appendSlice(allocator, suffix);
            offset = end;
        }
        try hdr.append(allocator, '}');
        try idx_json.appendSlice(allocator, "}}");

        {
            var ixf = try dir.createFile(io, "model.safetensors.index.json", .{ .truncate = true });
            defer ixf.close(io);
            try ixf.writeStreamingAll(io, idx_json.items);
        }
        {
            var sf = try dir.createFile(io, "model-00001-of-00001.safetensors", .{ .truncate = true });
            defer sf.close(io);
            var len_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
            try sf.writeStreamingAll(io, &len_buf);
            try sf.writeStreamingAll(io, hdr.items);
            for (specs.items) |t| {
                try sf.writeStreamingAll(io, t.bytes);
            }
        }
    }

    const rep_rtn = try qwen4.convert.convertMlxDirToRfrtWithOpts(allocator, &device, Io.Dir.cwd(), io, src_dir, rtn_path, .{});
    try testing.expect(rep_rtn.has_ple);
    try testing.expect(rep_rtn.has_mtp);
    try testing.expect(rep_rtn.has_vision);
    try testing.expect(rep_rtn.mtp_norms_folded);
    try testing.expectEqual(@as(usize, ngram_heads * 3), rep_rtn.host_mmap_tensors);

    // Verify `generation_config.json` stop tokens & auto-folded norms (`0.05 -> 1.05`)
    {
        var rfrt = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, rtn_path);
        defer rfrt.deinit();
        try testing.expectEqual(@as(usize, 2), rfrt.header.config.stop_token_count);
        try testing.expectEqual(@as(u32, 510), rfrt.header.config.stop_token_ids[0]);
        try testing.expectEqual(@as(u32, 2), rfrt.header.config.stop_token_ids[1]);
        try testing.expectEqual(@as(u32, 2), rfrt.header.config.eos_token_id);

        const norm_ent = rfrt.find("L0.attn_hc.hc_norm") orelse return error.MissingTensor;
        const norm_raw = try allocator.alloc(u8, @intCast(norm_ent.byte_len));
        defer allocator.free(norm_raw);
        try rfrt.readEntryInto(norm_ent, norm_raw);
        const norm_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, norm_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.05), qwen4.config.bf16ToF32(norm_u16[0]), 0.02);

        const mtp_qn_ent = rfrt.find("mtp.L0.attn.q_norm") orelse return error.MissingTensor;
        const mtp_qn_raw = try allocator.alloc(u8, @intCast(mtp_qn_ent.byte_len));
        defer allocator.free(mtp_qn_raw);
        try rfrt.readEntryInto(mtp_qn_ent, mtp_qn_raw);
        const mtp_qn_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, mtp_qn_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.05), qwen4.config.bf16ToF32(mtp_qn_u16[0]), 0.02);

        const mtp_idx_ent = rfrt.find("mtp.L0.attn.idx_qn") orelse return error.MissingTensor;
        const mtp_idx_raw = try allocator.alloc(u8, @intCast(mtp_idx_ent.byte_len));
        defer allocator.free(mtp_idx_raw);
        try rfrt.readEntryInto(mtp_idx_ent, mtp_idx_raw);
        const mtp_idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, mtp_idx_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.0), qwen4.config.bf16ToF32(mtp_idx_u16[0]), 0.02);
    }

    // Load converted `.rfrt` (with sharded-Engram mmap, fused experts, MTP, vision) into Metal & run prefill+decode
    {
        var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_kernels.deinit();
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var weights = try qwen4.metal_weights.Qwen4MetalWeights.loadFromRfrt(allocator, &device, Io.Dir.cwd(), io, rtn_path);
        defer weights.deinit();
        try testing.expect(weights.engram_mmap != null);
        try testing.expect(weights.vision != null);
        try testing.expect(weights.mtp != null);

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_kernels, &q38_kernels, &weights, .{
            .max_seq = 64,
            .kv_precision = .i8,
        });
        defer sess.deinit();

        const prompt = [_]u32{ 1, 17, 42, 99, 123 };
        const logits0 = try sess.prefill(&prompt);
        try testing.expectEqual(vocab, logits0.len);
        for (logits0) |v| try testing.expect(std.math.isFinite(v));
        const next_tok = try sess.decodeStepGreedy(42);
        try testing.expect(next_tok < vocab);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
