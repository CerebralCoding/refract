const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const muse = refract.muse;
const serve = refract.serve;
const core = refract.core;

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

fn makeTinyMuseConfig(allocator: std.mem.Allocator, with_vision: bool) !muse.MuseConfig {
    // 4 layers: [SWA(4)+RoPE, SWA(4)+RoPE, SWA(4)+RoPE, Full+NoPE]
    // All projection input dims are multiples of 256 (HINT8-B256):
    // hidden=256, intermediate=512, heads=4, kv_heads=2, head_dim=64 -> q_dim=256, kv_dim=128
    const n_layers: usize = 4;
    const lts = try allocator.alloc(muse.LayerType, n_layers);
    errdefer allocator.free(lts);
    const thetas = try allocator.alloc(f32, n_layers);
    errdefer allocator.free(thetas);
    for (0..n_layers) |li| {
        if (li == n_layers - 1) {
            lts[li] = .full_attention;
            thetas[li] = 0.0;
        } else {
            lts[li] = .sliding_attention;
            thetas[li] = 500_000.0;
        }
    }

    var vcfg = muse.MuseVisionConfig{
        .hidden_size = 256,
        .intermediate_size = 512,
        .num_hidden_layers = 4,
        .num_attention_heads = 4, // head_dim = 64 (multiple of 4 for 2D RoPE)
        .patch_size = 4,
        .patch_temporal = 2,
        .merge_size = 2,
        .layer_norm_eps = 1e-5,
        .pos_emb_height = 4,
        .pos_emb_width = 4,
        .max_position_embeddings = 16,
        .rope_theta = 10_000.0,
        .use_ij_pos_encoding = true,
        .out_hidden_size = 1024, // 256 * 2 * 2
        .projector_hidden_size = 256,
        .max_image_tokens = 64,
    };
    vcfg.layer_types[0] = .window_attention;
    vcfg.layer_types[1] = .window_attention;
    vcfg.layer_types[2] = .window_attention;
    vcfg.layer_types[3] = .full_attention;

    return .{
        .allocator = allocator,
        .vocab_size = 128,
        .hidden_size = 256,
        .intermediate_size = 512,
        .num_hidden_layers = n_layers,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .sliding_window = 4,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.19611613513818404,
        .final_logit_softcapping = 20.0,
        .rope_theta = 500_000.0,
        .max_position_embeddings = 512,
        .tie_word_embeddings = false,
        .bos_token_id = 120,
        .eos_token_id = 121,
        .pad_token_id = 122,
        .stop_token_ids = .{ 121, 123, 0, 0 },
        .stop_token_count = 2,
        .layer_types = lts,
        .layer_rope_theta = thetas,
        .has_vision = with_vision,
        .vision_config = vcfg,
        .image_token_id = 124,
        .video_token_id = 125,
        .image_start_token_id = 126,
        .image_end_token_id = 127,
        .has_dflash2 = false,
    };
}

test "muse: StreamParser reasoning (to=self), channel stripping, and <atem:function_calls>" {
    const alloc = testing.allocator;

    const declared = [_][]const u8{
        "get_weather",
        "search_docs",
    };

    var parser = try serve.tool_parser.StreamParser.initWithOptions(alloc, .{
        .declared_tools = &declared,
        .parse_tool_calls = true,
        .parse_reasoning = true,
    });
    defer parser.deinit();

    // Feed in 3-byte chunks to stress streaming tag boundaries
    const sample =
        "to=self<|message|>Let me check the weather first.<|eom|>" ++
        "<|start|>assistant to=user<|message|>Sure, checking now.\n" ++
        "<atem:function_calls>\n" ++
        "<atem:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Zurich</atem:parameter>\n" ++
        "<atem:parameter name=\"days\">3</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls><|eot|>";

    var reasoning_all: std.ArrayList(u8) = .empty;
    defer reasoning_all.deinit(alloc);
    var content_all: std.ArrayList(u8) = .empty;
    defer content_all.deinit(alloc);
    var calls_all: std.ArrayList(serve.tool_parser.ParsedToolCall) = .empty;
    defer {
        for (calls_all.items) |*tc| tc.deinit(alloc);
        calls_all.deinit(alloc);
    }

    var idx: usize = 0;
    while (idx < sample.len) : (idx += 3) {
        const end = @min(idx + 3, sample.len);
        var ev = try parser.pushBytes(sample[idx..end]);
        defer ev.deinit(alloc);
        if (ev.reasoning_content.len > 0) try reasoning_all.appendSlice(alloc, ev.reasoning_content);
        if (ev.content.len > 0) try content_all.appendSlice(alloc, ev.content);
        for (ev.tool_calls) |tc| {
            try calls_all.append(alloc, .{
                .id = try alloc.dupe(u8, tc.id),
                .name = try alloc.dupe(u8, tc.name),
                .arguments = try alloc.dupe(u8, tc.arguments),
            });
        }
    }
    {
        var ev = try parser.finish();
        defer ev.deinit(alloc);
        if (ev.reasoning_content.len > 0) try reasoning_all.appendSlice(alloc, ev.reasoning_content);
        if (ev.content.len > 0) try content_all.appendSlice(alloc, ev.content);
        for (ev.tool_calls) |tc| {
            try calls_all.append(alloc, .{
                .id = try alloc.dupe(u8, tc.id),
                .name = try alloc.dupe(u8, tc.name),
                .arguments = try alloc.dupe(u8, tc.arguments),
            });
        }
    }

    try testing.expectEqualStrings("Let me check the weather first.", reasoning_all.items);
    try testing.expect(std.mem.indexOf(u8, content_all.items, "Sure, checking now.") != null);
    try testing.expect(std.mem.indexOf(u8, content_all.items, "to=user") == null);
    try testing.expect(std.mem.indexOf(u8, content_all.items, "<|eom|>") == null);
    try testing.expectEqual(@as(usize, 1), calls_all.items.len);
    try testing.expectEqualStrings("get_weather", calls_all.items[0].name);
    try testing.expect(std.mem.indexOf(u8, calls_all.items[0].arguments, "\"city\":\"Zurich\"") != null);
    try testing.expect(std.mem.indexOf(u8, calls_all.items[0].arguments, "\"days\":") != null);
}

test "muse: RFRT v1 write/read/checksum roundtrip with Vision Tower" {
    const alloc = testing.allocator;
    const io = testing.io;

    var cfg = try makeTinyMuseConfig(alloc, true);
    defer cfg.deinit();

    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0xA1B2C3D4);
    defer host.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try muse.rfrt_io.writeHostWeightsToRfrt(alloc, tmp.dir, io, "tiny_muse.rfrt", &host);

    // Verify arch_tag peek returns .muse_glimmer
    var hdr_buf: [model.FIXED_HEADER_SIZE]u8 = undefined;
    {
        const f = try tmp.dir.openFile(io, "tiny_muse.rfrt", .{});
        defer f.close(io);
        _ = try f.readPositionalAll(io, &hdr_buf, 0);
    }
    try testing.expectEqual(model.RfrtArchKind.muse_glimmer, try model.peekRfrtArchKind(&hdr_buf));

    var rf = try muse.MuseRfrtFile.open(alloc, tmp.dir, io, "tiny_muse.rfrt", true);
    defer rf.close();

    try testing.expect(rf.header.hasVision());
    try testing.expect(!rf.header.hasDFlash2());
    try testing.expectEqual(cfg.hidden_size, rf.header.config.hidden_size);
    try testing.expectEqual(cfg.num_hidden_layers, rf.header.config.num_hidden_layers);
    try testing.expectEqual(cfg.sliding_window, rf.header.config.sliding_window);
    try testing.expectApproxEqAbs(cfg.qk_scale_factor, rf.header.config.qk_scale_factor, 1e-6);
    try testing.expectApproxEqAbs(cfg.output_multiplier, rf.header.config.output_multiplier, 1e-6);
    try testing.expectApproxEqAbs(cfg.final_logit_softcapping, rf.header.config.final_logit_softcapping, 1e-6);
    try testing.expectEqual(cfg.vision_config.num_hidden_layers, rf.header.config.vision_config.num_hidden_layers);
    try testing.expectEqual(cfg.vision_config.out_hidden_size, rf.header.config.vision_config.out_hidden_size);

    // Corrupt a byte in the tensor table and confirm strict SHA-256 rejection
    {
        const f = try tmp.dir.openFile(io, "tiny_muse.rfrt", .{ .mode = .read_write });
        defer f.close(io);
        var b: [1]u8 = undefined;
        _ = try f.readPositionalAll(io, &b, rf.header.table_offset);
        b[0] ^= 0xFF;
        try f.writePositionalAll(io, &b, rf.header.table_offset);
    }
    try testing.expectError(error.ChecksumMismatch, muse.MuseRfrtFile.open(alloc, tmp.dir, io, "tiny_muse.rfrt", true));
}

test "muse: Metal 4 GPU vs FP64 CPU Oracle text parity (SWA wrap, NoPE, NAX prefill, verify+rollback, prefix snapshot)" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();

    var cfg = try makeTinyMuseConfig(alloc, false);
    defer cfg.deinit();
    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x15_2026);
    defer host.deinit();

    var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
    defer gpu_w.deinit();

    // 1. Test both F32 and I8 KV precision against FP64 CPU oracle across M=10 prefill (>8 exercises W8A8 NAX!) + 4 decode steps (wraps SWA=4!)
    const prompt = [_]u32{ 3, 17, 42, 99, 5, 61, 12, 88, 24, 73 };
    const decode_toks = [_]u32{ 9, 51, 111, 2 };

    var cpu_sess = try muse.MuseCpuSession.init(alloc, &host, 64);
    defer cpu_sess.deinit();
    const cpu_pre_lg = try cpu_sess.prefill(&prompt);

    inline for (.{ metal.KvPrecision.f32, metal.KvPrecision.i8 }) |kv_prec| {
        var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 64,
            .max_prefill_chunk = 32,
            .max_verify_tokens = 8,
            .kv_precision = kv_prec,
        });
        defer gpu_sess.deinit();

        const gpu_pre_lg = try gpu_sess.prefill(&prompt);
        const pre_cos = cosineSimilarity(cpu_pre_lg, gpu_pre_lg);
        try testing.expect(pre_cos > 0.995);

        // Save prefix snapshot at pos=10 before decode steps
        var snap = try gpu_sess.savePrefixSnapshot(alloc);
        defer snap.deinit();

        // Check decode steps against CPU oracle (exercises circular SWA wrap & global NoPE KV)
        var cpu_step_sess = try muse.MuseCpuSession.init(alloc, &host, 64);
        defer cpu_step_sess.deinit();
        _ = try cpu_step_sess.prefill(&prompt);

        for (decode_toks) |tok| {
            const c_lg = try cpu_step_sess.stepToken(tok, true);
            const g_lg = try gpu_sess.step(tok);
            const cos = cosineSimilarity(c_lg, g_lg);
            const min_cos: f64 = if (kv_prec == .f32) 0.995 else 0.990;
            try testing.expect(cos > min_cos);
        }

        // Restore prefix snapshot and verify speculative verifyTokens + rollbackTo matches sequential step()
        try gpu_sess.restorePrefixSnapshot(&snap);
        try testing.expectEqual(prompt.len, gpu_sess.pos);
        const saved_pos = gpu_sess.pos;
        const ver_all = try gpu_sess.verifyTokens(&decode_toks);
        const last_ver_lg = ver_all[(decode_toks.len - 1) * cfg.vocab_size .. decode_toks.len * cfg.vocab_size];
        const ver_cos = cosineSimilarity(cpu_step_sess.logits, last_ver_lg);
        try testing.expect(ver_cos > (if (kv_prec == .f32) 0.995 else 0.990));

        // Rollback to saved_pos + 2 and verify next step matches sequential step(decode_toks[2])
        gpu_sess.rollbackTo(saved_pos + 2);
        try testing.expectEqual(saved_pos + 2, gpu_sess.pos);
        const after_rb_lg = try gpu_sess.step(decode_toks[2]);

        var cpu_rb = try muse.MuseCpuSession.init(alloc, &host, 64);
        defer cpu_rb.deinit();
        _ = try cpu_rb.prefill(&prompt);
        _ = try cpu_rb.stepToken(decode_toks[0], false);
        _ = try cpu_rb.stepToken(decode_toks[1], false);
        const cpu_rb_lg = try cpu_rb.stepToken(decode_toks[2], true);
        try testing.expect(cosineSimilarity(cpu_rb_lg, after_rb_lg) > (if (kv_prec == .f32) 0.995 else 0.990));
    }
}

test "muse: Metal 4 NAX GQA-16 hd=128 FlashAttention SDPA (direct + Split-K), fused reduce+gate+FWHT, fused post/pre-norm, and GPU greedy argmax parity" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();

    // 4 layers: [SWA(64)+RoPE x 3, Full+NoPE], GQA=16 (16 Q heads, 1 KV head), head_dim=128, hidden=512
    const n_layers: usize = 4;
    const lts = try alloc.alloc(muse.LayerType, n_layers);
    const thetas = alloc.alloc(f32, n_layers) catch |err| {
        alloc.free(lts);
        return err;
    };
    for (0..n_layers) |li| {
        if (li == n_layers - 1) {
            lts[li] = .full_attention;
            thetas[li] = 0.0;
        } else {
            lts[li] = .sliding_attention;
            thetas[li] = 500_000.0;
        }
    }

    var cfg = muse.MuseConfig{
        .allocator = alloc,
        .vocab_size = 128,
        .hidden_size = 512,
        .intermediate_size = 512,
        .num_hidden_layers = n_layers,
        .num_attention_heads = 16,
        .num_key_value_heads = 1,
        .head_dim = 128,
        .sliding_window = 64,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.19611613513818404,
        .final_logit_softcapping = 20.0,
        .rope_theta = 500_000.0,
        .max_position_embeddings = 1024,
        .tie_word_embeddings = false,
        .bos_token_id = 120,
        .eos_token_id = 121,
        .pad_token_id = 122,
        .stop_token_ids = .{ 121, 123, 0, 0 },
        .stop_token_count = 2,
        .layer_types = lts,
        .layer_rope_theta = thetas,
        .has_vision = false,
        .vision_config = .{},
        .image_token_id = 124,
        .video_token_id = 125,
        .image_start_token_id = 126,
        .image_end_token_id = 127,
        .has_dflash2 = false,
    };
    defer cfg.deinit();

    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x99_1280);
    defer host.deinit();
    var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
    defer gpu_w.deinit();

    // 300-token prompt (> 256 so Split-K triggers at decode/verify, > 64 so SWA wraps, chunk=96 > 64 so direct NAX prefill triggers!)
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 37 + 11) % 118);
    }
    const verify_seq = [_]u32{ 4, 19, 63, 102, 15, 87 };

    const argmaxSlice = struct {
        fn call(xs: []const f32) u32 {
            var bi: usize = 0;
            var bv: f32 = xs[0];
            for (xs[1..], 1..) |v, i| {
                if (v > bv) {
                    bv = v;
                    bi = i;
                }
            }
            return @intCast(bi);
        }
    }.call;

    var cpu_sess = try muse.MuseCpuSession.init(alloc, &host, 512);
    defer cpu_sess.deinit();
    var cpu_pre_copy: [128]f32 = undefined;
    @memcpy(&cpu_pre_copy, try cpu_sess.prefill(&prompt));
    var cpu_ver_lg: [verify_seq.len][128]f32 = undefined;
    for (verify_seq, 0..) |tok, vi| {
        const lg = try cpu_sess.stepToken(tok, true);
        @memcpy(&cpu_ver_lg[vi], lg);
    }

    inline for (.{ metal.KvPrecision.f32, metal.KvPrecision.i8 }) |kv_prec| {
        var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 512,
            .max_prefill_chunk = 96,
            .max_verify_tokens = 16,
            .kv_precision = kv_prec,
        });
        defer gpu_sess.deinit();

        const min_cos: f64 = if (kv_prec == .f32) 0.995 else 0.990;

        // 1. Multi-chunk prefill: 96 + 96 + 96 (direct NAX SDPA) + 12 (Split-K NAX SDPA + fused reduce+gate+FWHT I8)
        const gpu_pre_lg = try gpu_sess.prefill(&prompt);
        try testing.expect(cosineSimilarity(&cpu_pre_copy, gpu_pre_lg) > min_cos);

        var snap = try gpu_sess.savePrefixSnapshot(alloc);
        defer snap.deinit();

        // 2. Single-token decode M=1 (Split-K NAX SDPA + fused reduce+gate+FWHT F32 + fused post/pre-norm F32)
        const gpu_step0_lg = try gpu_sess.step(verify_seq[0]);
        try testing.expect(cosineSimilarity(&cpu_ver_lg[0], gpu_step0_lg) > min_cos);
        const expected_step0_tok = argmaxSlice(gpu_step0_lg);

        // 3. stepGreedy() exact match vs argmax(step())
        try gpu_sess.restorePrefixSnapshot(&snap);
        const greedy_step0_tok = try gpu_sess.stepGreedy(verify_seq[0]);
        try testing.expectEqual(expected_step0_tok, greedy_step0_tok);

        // 4. Parallel verifyTokens(M=6) (Split-K NAX SDPA + fused reduce+gate+FWHT I8 + fused post/pre-norm I8)
        // W8A8 NAX quantizes activations to per-row INT8 across 4 layers + lm_head vs FP64 CPU oracle.
        const ver_min_cos: f64 = if (kv_prec == .f32) 0.990 else 0.985;
        try gpu_sess.restorePrefixSnapshot(&snap);
        const gpu_ver_all = try gpu_sess.verifyTokens(&verify_seq);
        var expected_ver_toks: [verify_seq.len]u32 = undefined;
        for (0..verify_seq.len) |vi| {
            const row = gpu_ver_all[vi * cfg.vocab_size .. (vi + 1) * cfg.vocab_size];
            try testing.expect(cosineSimilarity(&cpu_ver_lg[vi], row) > ver_min_cos);
            expected_ver_toks[vi] = argmaxSlice(row);
        }

        // 5. verifyTokensGreedy(M=6) exact match on ALL 6 rows vs argmax(verifyTokens())
        try gpu_sess.restorePrefixSnapshot(&snap);
        const greedy_ver_toks = try gpu_sess.verifyTokensGreedy(&verify_seq);
        try testing.expectEqualSlices(u32, &expected_ver_toks, greedy_ver_toks);
    }
}

test "muse: Metal 4 GPU vs FP64 CPU Oracle Vision Tower parity (non-square grid + ij pos + 2D RoPE + multimodal prefill)" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();

    var cfg = try makeTinyMuseConfig(alloc, true);
    defer cfg.deinit();
    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x55_7788);
    defer host.deinit();

    var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
    defer gpu_w.deinit();

    // Non-square synthetic image: height=16 (4 patches), width=24 (6 patches) -> 24 patches -> 2x3 = 6 merged vision tokens!
    const vc = &cfg.vision_config;
    const grid_h: usize = 4;
    const grid_w: usize = 6;
    const n_patches = grid_h * grid_w;
    const patch_in = vc.patchInputDim();
    const patches = try alloc.alloc(f32, n_patches * patch_in);
    defer alloc.free(patches);
    for (patches, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i % 97)) * 0.13) * 0.5;
    }

    const pre_img = muse.MusePreprocessedImage{
        .allocator = alloc,
        .patches = patches,
        .resized_height = @intCast(grid_h * vc.patch_size),
        .resized_width = @intCast(grid_w * vc.patch_size),
        .gh = grid_h,
        .gw = grid_w,
        .gh_merged = grid_h / vc.merge_size,
        .gw_merged = grid_w / vc.merge_size,
        .num_patches = n_patches,
        .num_tokens = (grid_h / vc.merge_size) * (grid_w / vc.merge_size),
        .patch_in = patch_in,
    };

    const cpu_vis = try muse.cpu_oracle.encodeVisionCpu(alloc, &cfg, &host.vision.?, patches, grid_h, grid_w);
    defer alloc.free(cpu_vis);

    var gpu_vis_buf = try muse.vision.encodeImageMetal(&device, &muse_k, &int8_k, &gpu_w, &pre_img);
    defer gpu_vis_buf.deinit();
    const gpu_vis = try gpu_vis_buf.asSliceConst(f32);

    try testing.expectEqual(cpu_vis.len, gpu_vis.len);
    const vis_cos = cosineSimilarity(cpu_vis, gpu_vis);
    try testing.expect(vis_cos > 0.995);

    // End-to-end multimodal prefill: [bos, image_start, 6 x <|patch|>, image_end, text...]
    const mm_prompt = [_]u32{
        cfg.bos_token_id,
        cfg.image_start_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_end_token_id,
        7,
        19,
        44,
    };

    var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
        .max_seq = 64,
        .max_prefill_chunk = 32,
        .max_verify_tokens = 4,
        .kv_precision = .f32,
    });
    defer gpu_sess.deinit();

    const imgs = [_]muse.MusePreprocessedImage{pre_img};
    const mm_lg = try gpu_sess.prefillMultimodal(&mm_prompt, &imgs, null);
    try testing.expectEqual(cfg.vocab_size, mm_lg.len);
    for (mm_lg) |v| {
        try testing.expect(std.math.isFinite(v));
        try testing.expect(@abs(v) <= cfg.final_logit_softcapping + 1e-4);
    }
}

test "muse: GPU BF16 -> HINT8-PC converter kernel matches host quantizeFromF32" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();

    const rows: usize = 32;
    const cols: usize = 512;
    const bf16_src = try alloc.alloc(u16, rows * cols);
    defer alloc.free(bf16_src);
    const f32_src = try alloc.alloc(f32, rows * cols);
    defer alloc.free(f32_src);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rand = prng.random();
    for (0..rows * cols) |i| {
        const raw: f32 = (rand.float(f32) * 2.0 - 1.0) * 1.5;
        const b = core.Bf16.fromF32(raw);
        bf16_src[i] = b.bits;
        f32_src[i] = b.toF32();
    }

    var cpu_h8 = try muse.Hint8HostMatrix.quantizeFromF32(alloc, f32_src, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer cpu_h8.deinit(alloc);

    var in_buf = try device.allocShared(rows * cols * @sizeOf(u16));
    defer in_buf.deinit();
    var q_buf = try device.allocShared(rows * cols);
    defer q_buf.deinit();
    var s_buf = try device.allocShared(rows * @sizeOf(f32));
    defer s_buf.deinit();

    @memcpy(try in_buf.asSliceMut(u16), bf16_src);

    var cb = try device.beginCommandBuffer();
    defer cb.deinit();
    var enc = try cb.beginComputeEncoder();
    try muse_k.encodeConvertBf16ToHint8Pc(
        &enc,
        metal.BufferSlice.whole(&in_buf),
        metal.BufferSlice.whole(&q_buf),
        metal.BufferSlice.whole(&s_buf),
        rows,
        cols,
        core.quant.HINT8_DEFAULT_SEED,
    );
    enc.end();
    _ = try cb.commitAndWait(null, "muse_test_bf16_hint8");

    const gpu_q = try q_buf.asSliceConst(i8);
    const gpu_s = try s_buf.asSliceConst(f32);

    try testing.expect(maxAbsDiff(cpu_h8.scales, gpu_s) < 1e-5);
    var max_q_diff: i32 = 0;
    for (cpu_h8.weight, gpu_q) |cq, gq| {
        const d: i32 = @intCast(@abs(@as(i32, cq) - @as(i32, gq)));
        if (d > max_q_diff) max_q_diff = d;
    }
    try testing.expect(max_q_diff <= 1);
}

test "muse: real Muse-Glimmer-1.5-30B config.json, tokenizer.json, and chat_template.jinja" {
    const alloc = testing.allocator;
    const io = testing.io;
    const model_dir = "/Users/sebastian/.models/meta-models/Muse-Glimmer-1.5-30B";

    // Skip cleanly on machines without the local model weights.
    const check_f = std.Io.Dir.cwd().openFile(io, model_dir ++ "/config.json", .{}) catch return;
    check_f.close(io);

    var cfg = try muse.MuseConfig.loadFromDir(alloc, std.Io.Dir.cwd(), io, model_dir);
    defer cfg.deinit();

    try testing.expectEqual(@as(usize, 202_048), cfg.vocab_size);
    try testing.expectEqual(@as(usize, 6656), cfg.hidden_size);
    try testing.expectEqual(@as(usize, 19_968), cfg.intermediate_size);
    try testing.expectEqual(@as(usize, 52), cfg.num_hidden_layers);
    try testing.expectEqual(@as(usize, 32), cfg.num_attention_heads);
    try testing.expectEqual(@as(usize, 2), cfg.num_key_value_heads);
    try testing.expectEqual(@as(usize, 128), cfg.head_dim);
    try testing.expectEqual(@as(usize, 2048), cfg.sliding_window);
    try testing.expect(cfg.has_vision);
    try testing.expectEqual(@as(usize, 50), cfg.vision_config.num_hidden_layers);
    try testing.expectEqual(@as(usize, 1536), cfg.vision_config.hidden_size);
    try testing.expectEqual(@as(usize, 8960), cfg.vision_config.intermediate_size);
    try testing.expectEqual(@as(u32, 200_092), cfg.image_token_id);

    // Tokenizer load + roundtrip
    var tok = try model.Tokenizer.bpeFromFile(alloc, std.Io.Dir.cwd(), io, model_dir ++ "/tokenizer.json");
    defer tok.deinit();
    const ids = try tok.encode(alloc, "Hello Muse Glimmer 1.5!");
    defer alloc.free(ids);
    try testing.expect(ids.len >= 4);
    const dec = try tok.decode(alloc, ids);
    defer alloc.free(dec);
    try testing.expectEqualStrings("Hello Muse Glimmer 1.5!", dec);

    // Chat template compilation & rendering
    var tmpl = try serve.ChatTemplate.loadFromFile(alloc, std.Io.Dir.cwd(), io, model_dir ++ "/chat_template.jinja");
    defer tmpl.deinit();
    const msgs = [_]serve.ChatMessage{
        .{ .role = .user, .content = "What is 2 + 2?" },
    };
    var rendered = try serve.renderChatPrompt(alloc, &msgs, &.{}, .auto, .{ .chat_template = &tmpl });
    defer rendered.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, rendered.text, "What is 2 + 2?") != null);
    try testing.expect(std.mem.indexOf(u8, rendered.text, "assistant") != null);
}
