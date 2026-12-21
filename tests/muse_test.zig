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

    inline for (.{ muse.MuseKvPrecision.f32, muse.MuseKvPrecision.i8, muse.MuseKvPrecision.q4 }) |kv_fmt| {
        var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 64,
            .max_prefill_chunk = 32,
            .max_verify_tokens = 8,
            .kv_format = kv_fmt,
        });
        defer gpu_sess.deinit();

        const min_cos: f64 = switch (kv_fmt) {
            .f32 => 0.995,
            .i8 => 0.990,
            .q4 => 0.880,
        };

        const gpu_pre_lg = try gpu_sess.prefill(&prompt);
        const pre_cos = cosineSimilarity(cpu_pre_lg, gpu_pre_lg);
        try testing.expect(pre_cos > min_cos);

        // Save prefix snapshot at pos=10 before decode steps (includes SWA rollback slack up to SNAP_SWA_ROLLBACK_SLACK)
        var snap = try gpu_sess.savePrefixSnapshot(alloc);
        defer snap.deinit();
        const expected_swa_saved = @min(prompt.len, @min(gpu_sess.swa_cap, cfg.sliding_window + muse.session.SNAP_SWA_ROLLBACK_SLACK));
        try testing.expectEqual(expected_swa_saved, snap.saved_lens[0]);
        try testing.expectEqual(prompt.len, snap.maxRollbackSlack(cfg.sliding_window));

        // Check decode steps against CPU oracle (exercises circular SWA wrap & global NoPE KV)
        var cpu_step_sess = try muse.MuseCpuSession.init(alloc, &host, 64);
        defer cpu_step_sess.deinit();
        _ = try cpu_step_sess.prefill(&prompt);

        for (decode_toks) |tok| {
            const c_lg = try cpu_step_sess.stepToken(tok, true);
            const g_lg = try gpu_sess.step(tok);
            const cos = cosineSimilarity(c_lg, g_lg);
            try testing.expect(cos > min_cos);
        }

        // Restore prefix snapshot and verify speculative verifyTokens + rollbackTo matches sequential step()
        try gpu_sess.restorePrefixSnapshot(&snap);
        try testing.expectEqual(prompt.len, gpu_sess.pos);
        const saved_pos = gpu_sess.pos;
        const ver_all = try gpu_sess.verifyTokens(&decode_toks);
        const last_ver_lg = ver_all[(decode_toks.len - 1) * cfg.vocab_size .. decode_toks.len * cfg.vocab_size];
        const ver_cos = cosineSimilarity(cpu_step_sess.logits, last_ver_lg);
        try testing.expect(ver_cos > min_cos);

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
        try testing.expect(cosineSimilarity(cpu_rb_lg, after_rb_lg) > min_cos);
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

    inline for (.{ muse.MuseKvPrecision.f32, muse.MuseKvPrecision.i8, muse.MuseKvPrecision.q4 }) |kv_fmt| {
        var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 512,
            .max_prefill_chunk = 96,
            .max_verify_tokens = 16,
            .kv_format = kv_fmt,
        });
        defer gpu_sess.deinit();

        const min_cos: f64 = switch (kv_fmt) {
            .f32 => 0.995,
            .i8 => 0.990,
            .q4 => 0.820,
        };

        // 1. Multi-chunk prefill: 96 + 96 + 96 (prefill64 NAX SDPA) + 12 (Split-K NAX SDPA + fused reduce+gate+FWHT I8)
        const gpu_pre_lg = try gpu_sess.prefill(&prompt);
        try testing.expect(cosineSimilarity(&cpu_pre_copy, gpu_pre_lg) > min_cos);

        var snap = try gpu_sess.savePrefixSnapshot(alloc);
        defer snap.deinit();
        const expected_swa_saved = @min(prompt.len, @min(gpu_sess.swa_cap, cfg.sliding_window + muse.session.SNAP_SWA_ROLLBACK_SLACK));
        try testing.expectEqual(expected_swa_saved, snap.saved_lens[0]);
        try testing.expectEqual(expected_swa_saved -| cfg.sliding_window, snap.maxRollbackSlack(cfg.sliding_window));
        try testing.expectEqual(prompt.len, snap.saved_lens[n_layers - 1]);

        // 2. Single-token decode M=1 (dedicated 16x32 M=1 Split-K NAX SDPA + multi-TG reduce+gate+FWHT F32)
        const gpu_step0_lg = try gpu_sess.step(verify_seq[0]);
        try testing.expect(cosineSimilarity(&cpu_ver_lg[0], gpu_step0_lg) > min_cos);
        const expected_step0_tok = argmaxSlice(gpu_step0_lg);

        // 3. stepGreedy() exact match vs argmax(step())
        try gpu_sess.restorePrefixSnapshot(&snap);
        const greedy_step0_tok = try gpu_sess.stepGreedy(verify_seq[0]);
        try testing.expectEqual(expected_step0_tok, greedy_step0_tok);

        // 4. Parallel verifyTokens(M=6) (BK=128 SG=4 balanced narrow W8A8 NAX + single-pass SiLU-FWHT + Split-K NAX SDPA)
        const ver_min_cos: f64 = switch (kv_fmt) {
            .f32 => 0.990,
            .i8 => 0.985,
            .q4 => 0.800,
        };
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

test "muse: High-Split-K (32-64 splits), single-CB global KV grow, Q4-G32 KV, and continuous batching (4 heterogeneous slots) parity" {
    comptime {
        if (!@hasDecl(muse.MuseMetalSession, "MAX_BATCH_SLOTS")) @compileError("MuseMetalSession.MAX_BATCH_SLOTS missing");
        if (!@hasDecl(muse.MuseMetalSession, "MAX_BATCH_VERIFY_ROWS")) @compileError("MuseMetalSession.MAX_BATCH_VERIFY_ROWS missing");
        if (muse.MuseMetalSession.MAX_BATCH_SLOTS != 8) @compileError("unexpected MAX_BATCH_SLOTS");
        if (muse.MuseMetalSession.MAX_BATCH_VERIFY_ROWS < 64) @compileError("unexpected MAX_BATCH_VERIFY_ROWS");
    }
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();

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
        .max_position_embeddings = 1_048_576,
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

    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x2026_CAFE);
    defer host.deinit();
    var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
    defer gpu_w.deinit();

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

    // Part A: 544-token prompt exercises multi-doubling single-CB global KV grow (128->256->512->640),
    // prefill64 NAX FlashAttention, and high-Split-K at M=1 across F32, I8, and Q4-G32 KV vs FP64 CPU oracle.
    const long_prompt = try alloc.alloc(u32, 544);
    defer alloc.free(long_prompt);
    for (long_prompt, 0..) |*t, i| {
        t.* = @intCast((i * 53 + 7) % 118);
    }

    var cpu_long = try muse.MuseCpuSession.init(alloc, &host, 640);
    defer cpu_long.deinit();
    const cpu_long_pre = try alloc.dupe(f32, try cpu_long.prefill(long_prompt));
    defer alloc.free(cpu_long_pre);
    const cpu_long_step = try alloc.dupe(f32, try cpu_long.stepToken(41, true));
    defer alloc.free(cpu_long_step);

    inline for (.{ muse.MuseKvPrecision.f32, muse.MuseKvPrecision.i8, muse.MuseKvPrecision.q4 }) |kv_fmt| {
        var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 640,
            .initial_global_kv_cap = 128,
            .max_prefill_chunk = 256,
            .max_verify_tokens = 16,
            .kv_format = kv_fmt,
        });
        defer gpu_sess.deinit();

        const min_cos: f64 = switch (kv_fmt) {
            .f32 => 0.995,
            .i8 => 0.985,
            .q4 => 0.800,
        };
        const g_pre = try gpu_sess.prefill(long_prompt);
        try testing.expect(cosineSimilarity(cpu_long_pre, g_pre) > min_cos);
        try testing.expectEqual(long_prompt.len, gpu_sess.pos);

        // M=1 decode at pos=544 triggers dedicated 16x32 high-Split-K on Global NoPE layer
        const g_step = try gpu_sess.step(41);
        try testing.expect(cosineSimilarity(cpu_long_step, g_step) > min_cos);
    }

    // Part A2: Fast GPU-only 64-split M=1 & 4,096-token stress check (F32 vs I8 vs Q4 consistency at 64 splits!)
    {
        const p4k = try alloc.alloc(u32, 4128);
        defer alloc.free(p4k);
        for (p4k, 0..) |*t, i| {
            t.* = @intCast((i * 41 + 19) % 118);
        }
        var sess_f32 = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 4352,
            .initial_global_kv_cap = 512,
            .max_prefill_chunk = 512,
            .max_verify_tokens = 16,
            .kv_format = .f32,
        });
        defer sess_f32.deinit();
        _ = try sess_f32.prefill(p4k);
        const f32_step = try alloc.dupe(f32, try sess_f32.step(17));
        defer alloc.free(f32_step);

        var sess_i8 = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 4352,
            .initial_global_kv_cap = 512,
            .max_prefill_chunk = 512,
            .max_verify_tokens = 16,
            .kv_format = .i8,
        });
        defer sess_i8.deinit();
        _ = try sess_i8.prefill(p4k);
        const i8_step = try sess_i8.step(17);
        try testing.expect(cosineSimilarity(f32_step, i8_step) > 0.985);

        var sess_q4 = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 4352,
            .initial_global_kv_cap = 512,
            .max_prefill_chunk = 512,
            .max_verify_tokens = 16,
            .kv_format = .q4,
        });
        defer sess_q4.deinit();
        _ = try sess_q4.prefill(p4k);
        const q4_step = try sess_q4.step(17);
        try testing.expect(cosineSimilarity(f32_step, q4_step) > 0.850);
    }

    // Part B: Continuous Batching across 4 heterogeneous slots (`prefillBatchSlots`, `decodeBatchStep*`, `verifyBatchSlots*`, handover)
    var gpu_sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
        .max_seq = 512,
        .initial_global_kv_cap = 128,
        .max_prefill_chunk = 512,
        .max_verify_tokens = 16,
        .kv_format = .i8,
    });
    defer gpu_sess.deinit();

    const slot_lens = [4]usize{ 17, 73, 140, 260 };
    const slot_ids = [4]usize{ 0, 1, 2, 3 };
    const compute_mask = [4]bool{ true, true, true, true };
    const total_pre = 17 + 73 + 140 + 260;

    var flat_pre = try alloc.alloc(u32, total_pre);
    defer alloc.free(flat_pre);
    for (flat_pre, 0..) |*t, i| {
        t.* = @intCast((i * 29 + 3) % 118);
    }

    var cpu_slots: [4]muse.MuseCpuSession = undefined;
    var cpu_pre_lgs: [4][128]f32 = undefined;
    var off: usize = 0;
    for (0..4) |bi| {
        cpu_slots[bi] = try muse.MuseCpuSession.init(alloc, &host, 512);
        const seg = flat_pre[off .. off + slot_lens[bi]];
        @memcpy(&cpu_pre_lgs[bi], try cpu_slots[bi].prefill(seg));
        off += slot_lens[bi];
        try gpu_sess.resetBatchSlot(slot_ids[bi]);
    }
    defer for (0..4) |bi| cpu_slots[bi].deinit();

    // 1. Packed multi-slot prefill (reads all weights ONCE across 4 heterogeneous prompts!)
    const batch_pre_lgs = try gpu_sess.prefillBatchSlots(&slot_ids, flat_pre, &slot_lens, &compute_mask);
    for (0..4) |bi| {
        const row = batch_pre_lgs[bi * cfg.vocab_size .. (bi + 1) * cfg.vocab_size];
        try testing.expect(cosineSimilarity(&cpu_pre_lgs[bi], row) > 0.985);
        try testing.expectEqual(slot_lens[bi], gpu_sess.batchSlotPos(slot_ids[bi]));
    }

    // 2. Continuous batched decode M=B=4 (`decodeBatchStep` + `decodeBatchStepGreedy` parity)
    const step_toks = [4]u32{ 5, 22, 67, 109 };
    const batch_dec_lgs = try gpu_sess.decodeBatchStep(&slot_ids, &step_toks);
    var expected_dec_toks: [4]u32 = undefined;
    for (0..4) |bi| {
        const c_lg = try cpu_slots[bi].stepToken(step_toks[bi], true);
        const g_lg = batch_dec_lgs[bi * cfg.vocab_size .. (bi + 1) * cfg.vocab_size];
        try testing.expect(cosineSimilarity(c_lg, g_lg) > 0.985);
        expected_dec_toks[bi] = argmaxSlice(g_lg);
    }

    // Roll back 1 token on each slot and verify `decodeBatchStepGreedy` matches exact argmax!
    for (0..4) |bi| gpu_sess.rollbackBatchSlot(slot_ids[bi], slot_lens[bi]);
    const greedy_dec_toks = try gpu_sess.decodeBatchStepGreedy(&slot_ids, &step_toks);
    try testing.expectEqualSlices(u32, &expected_dec_toks, greedy_dec_toks);

    // 3. Packed multi-slot speculative verify (`verifyBatchSlots` + `verifyBatchSlotsGreedy`, variable lengths sum=18 > 16!)
    const ver_lens = [4]usize{ 4, 3, 6, 5 };
    const ver_flat = [_]u32{
        1, 2, 3, 4,
        10, 11, 12,
        20, 21, 22, 23, 24, 25,
        30, 31, 32, 33, 34,
    };
    const batch_ver_lgs = try gpu_sess.verifyBatchSlots(&slot_ids, &ver_flat, &ver_lens);
    var expected_ver_toks: [18]u32 = undefined;
    var v_off: usize = 0;
    for (0..4) |bi| {
        for (0..ver_lens[bi]) |vi| {
            const c_lg = try cpu_slots[bi].stepToken(ver_flat[v_off + vi], true);
            const g_lg = batch_ver_lgs[(v_off + vi) * cfg.vocab_size .. (v_off + vi + 1) * cfg.vocab_size];
            try testing.expect(cosineSimilarity(c_lg, g_lg) > 0.980);
            expected_ver_toks[v_off + vi] = argmaxSlice(g_lg);
        }
        v_off += ver_lens[bi];
    }

    for (0..4) |bi| gpu_sess.rollbackBatchSlot(slot_ids[bi], slot_lens[bi] + 1);
    const greedy_ver_toks = try gpu_sess.verifyBatchSlotsGreedy(&slot_ids, &ver_flat, &ver_lens);
    try testing.expectEqualSlices(u32, &expected_ver_toks, greedy_ver_toks);

    // 4. Handover (`copyFromSessionToBatchSlot`) & `restorePrefixSnapshotToSlot`
    gpu_sess.reset();
    _ = try gpu_sess.prefill(flat_pre[0..slot_lens[0]]);
    var snap0 = try gpu_sess.savePrefixSnapshot(alloc);
    defer snap0.deinit();
    try gpu_sess.copyFromSessionToBatchSlot(4);
    try testing.expectEqual(slot_lens[0], gpu_sess.batchSlotPos(4));
    try gpu_sess.restorePrefixSnapshotToSlot(5, &snap0);
    try testing.expectEqual(slot_lens[0], gpu_sess.batchSlotPos(5));
    const hand_toks = try gpu_sess.decodeBatchStepGreedy(&.{ 4, 5 }, &.{ step_toks[0], step_toks[0] });
    try testing.expectEqual(hand_toks[0], hand_toks[1]);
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

test "muse: Metal 4 NAX Vision FlashAttention (hd=96) Window & Full Attention vs FP64 CPU Oracle" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();

    // Non-square grid exercising all 4 unequal window tiles (32x32, 32x8, 4x32, 4x8) AND 1440-patch full attention.
    const gh: usize = 36;
    const gw: usize = 40;
    const n_patches: usize = gh * gw;
    const n_heads: usize = 4;
    const hd: usize = 96;
    const dv: usize = n_heads * hd;
    const win_patches: usize = 32;
    const total: usize = n_patches * dv;

    const q_host = try alloc.alloc(f32, total);
    defer alloc.free(q_host);
    const k_host = try alloc.alloc(f32, total);
    defer alloc.free(k_host);
    const v_host = try alloc.alloc(f32, total);
    defer alloc.free(v_host);

    var prng = std.Random.DefaultPrng.init(0x96_0512);
    const rand = prng.random();
    for (0..total) |i| {
        q_host[i] = (rand.float(f32) * 2.0 - 1.0) * 1.1;
        k_host[i] = (rand.float(f32) * 2.0 - 1.0) * 1.1;
        v_host[i] = (rand.float(f32) * 2.0 - 1.0) * 1.1;
    }

    var q_buf = try device.allocShared(total * @sizeOf(f32));
    defer q_buf.deinit();
    var k_buf = try device.allocShared(total * @sizeOf(f32));
    defer k_buf.deinit();
    var v_buf = try device.allocShared(total * @sizeOf(f32));
    defer v_buf.deinit();
    var out_nax_buf = try device.allocShared(total * @sizeOf(f32));
    defer out_nax_buf.deinit();
    var out_scalar_buf = try device.allocShared(total * @sizeOf(f32));
    defer out_scalar_buf.deinit();

    @memcpy(try q_buf.asSliceMut(f32), q_host);
    @memcpy(try k_buf.asSliceMut(f32), k_host);
    @memcpy(try v_buf.asSliceMut(f32), v_host);

    const cpu_out = try alloc.alloc(f32, total);
    defer alloc.free(cpu_out);
    const scores = try alloc.alloc(f64, n_patches);
    defer alloc.free(scores);
    const inv_sqrt_hd: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    inline for (.{ true, false }) |is_window| {
        // Strict FP64 CPU reference for window (32x32) and full bidirectional attention
        for (0..n_patches) |qi| {
            const qr = qi / gw;
            const qc = qi % gw;
            const wr0 = if (is_window) (qr / win_patches) * win_patches else 0;
            const wr1 = if (is_window) @min(gh, wr0 + win_patches) else gh;
            const wc0 = if (is_window) (qc / win_patches) * win_patches else 0;
            const wc1 = if (is_window) @min(gw, wc0 + win_patches) else gw;

            for (0..n_heads) |h| {
                const q_base = qi * dv + h * hd;
                var max_s: f64 = -std.math.inf(f64);
                var n_keys: usize = 0;
                for (wr0..wr1) |kr| {
                    for (wc0..wc1) |kc| {
                        const ki = kr * gw + kc;
                        const k_base = ki * dv + h * hd;
                        var dot: f64 = 0.0;
                        for (0..hd) |d| {
                            dot += @as(f64, q_host[q_base + d]) * @as(f64, k_host[k_base + d]);
                        }
                        const s = dot * inv_sqrt_hd;
                        scores[n_keys] = s;
                        if (s > max_s) max_s = s;
                        n_keys += 1;
                    }
                }
                var sum_e: f64 = 0.0;
                for (0..n_keys) |idx| {
                    const e = @exp(scores[idx] - max_s);
                    scores[idx] = e;
                    sum_e += e;
                }
                const inv_sum = 1.0 / sum_e;
                var acc: [hd]f64 = @splat(0.0);
                var idx: usize = 0;
                for (wr0..wr1) |kr| {
                    for (wc0..wc1) |kc| {
                        const ki = kr * gw + kc;
                        const v_base = ki * dv + h * hd;
                        const w = scores[idx] * inv_sum;
                        idx += 1;
                        for (0..hd) |d| {
                            acc[d] += w * @as(f64, v_host[v_base + d]);
                        }
                    }
                }
                for (0..hd) |d| {
                    cpu_out[q_base + d] = @floatCast(acc[d]);
                }
            }
        }

        var cb = try device.beginCommandBuffer();
        defer cb.deinit();
        var enc = try cb.beginComputeEncoder();
        try muse_k.encodeVisionSdpa(
            &enc,
            metal.BufferSlice.whole(&q_buf),
            metal.BufferSlice.whole(&k_buf),
            metal.BufferSlice.whole(&v_buf),
            metal.BufferSlice.whole(&out_nax_buf),
            n_patches,
            gh,
            gw,
            n_heads,
            hd,
            win_patches,
            is_window,
        );
        try muse_k.encodeVisionSdpaScalar(
            &enc,
            metal.BufferSlice.whole(&q_buf),
            metal.BufferSlice.whole(&k_buf),
            metal.BufferSlice.whole(&v_buf),
            metal.BufferSlice.whole(&out_scalar_buf),
            n_patches,
            gh,
            gw,
            n_heads,
            hd,
            win_patches,
            is_window,
        );
        enc.end();
        _ = try cb.commitAndWait(null, "muse_test_vis_sdpa_nax_hd96");

        const gpu_nax = try out_nax_buf.asSliceConst(f32);
        const gpu_scalar = try out_scalar_buf.asSliceConst(f32);
        try testing.expect(cosineSimilarity(cpu_out, gpu_nax) > 0.9999);
        try testing.expect(maxAbsDiff(cpu_out, gpu_nax) < 2e-3);
        try testing.expect(cosineSimilarity(gpu_scalar, gpu_nax) > 0.9999);
    }
}

test "muse: Split-V GPU greedy argmax (vocab >= 16384) exact parity vs CPU including ties" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();

    const vocab: usize = 20_003; // non-multiple of 4, >= 16384 so Split-V triggers
    const max_rows: usize = 17;
    const splits: usize = 32;

    const host_logits = try alloc.alloc(f32, max_rows * vocab);
    defer alloc.free(host_logits);
    var prng = std.Random.DefaultPrng.init(0xA9_0017);
    const rand = prng.random();
    for (host_logits) |*v| {
        v.* = (rand.float(f32) * 2.0 - 1.0) * 10.0;
    }
    // Inject deliberate exact ties across split boundaries to verify smallest-index tie-breaking
    host_logits[0 * vocab + 1234] = 15.25;
    host_logits[0 * vocab + 18999] = 15.25;
    host_logits[5 * vocab + 20002] = 19.5; // very last tail element (non-vec4)
    host_logits[16 * vocab + 0] = 20.0; // index 0

    var logits_buf = try device.allocShared(max_rows * vocab * @sizeOf(f32));
    defer logits_buf.deinit();
    var part_v_buf = try device.allocShared(max_rows * splits * @sizeOf(f32));
    defer part_v_buf.deinit();
    var part_i_buf = try device.allocShared(max_rows * splits * @sizeOf(u32));
    defer part_i_buf.deinit();
    var out_tok_buf = try device.allocShared(max_rows * @sizeOf(u32));
    defer out_tok_buf.deinit();

    @memcpy(try logits_buf.asSliceMut(f32), host_logits);

    inline for (.{ @as(usize, 1), max_rows }) |rows| {
        var cb = try device.beginCommandBuffer();
        defer cb.deinit();
        var enc = try cb.beginComputeEncoder();
        try muse_k.encodeArgmaxRowsSplitVF32(
            &enc,
            metal.BufferSlice.whole(&logits_buf),
            metal.BufferSlice.whole(&part_v_buf),
            metal.BufferSlice.whole(&part_i_buf),
            metal.BufferSlice.whole(&out_tok_buf),
            rows,
            vocab,
            splits,
        );
        enc.end();
        _ = try cb.commitAndWait(null, "muse_test_argmax_splitv");

        const got = (try out_tok_buf.asSliceConst(u32))[0..rows];
        for (0..rows) |r| {
            const row = host_logits[r * vocab .. (r + 1) * vocab];
            var best_i: usize = 0;
            var best_v: f32 = row[0];
            for (row[1..], 1..) |v, i| {
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
            try testing.expectEqual(@as(u32, @intCast(best_i)), got[r]);
        }
    }
}

test "muse: ChatTemplate detects <atem:function_calls> XML tools and <|patch|> multimodal" {
    const alloc = testing.allocator;

    var muse_tpl = try serve.template.ChatTemplate.compileSource(
        alloc,
        "{% if tools %}<atem:function_calls></atem:function_calls>{% endif %}{% for m in messages %}<|patch|>{{ m.content }}{% endfor %}",
        null,
        null,
    );
    defer muse_tpl.deinit();
    try testing.expect(muse_tpl.usesXmlToolCalls());
    try testing.expect(muse_tpl.supportsMultimodalContent());

    var qwen_tpl = try serve.template.ChatTemplate.compileSource(
        alloc,
        "{% if tools %}<tool_call><function=foo></function></tool_call>{% endif %}{{ messages[0].content }}",
        null,
        null,
    );
    defer qwen_tpl.deinit();
    try testing.expect(qwen_tpl.usesXmlToolCalls());
    try testing.expect(!qwen_tpl.supportsMultimodalContent());

    var json_tpl = try serve.template.ChatTemplate.compileSource(
        alloc,
        "{% if tools %}<tool_call>{\"name\":\"foo\"}</tool_call>{% endif %}{{ messages[0].content }}",
        null,
        null,
    );
    defer json_tpl.deinit();
    try testing.expect(!json_tpl.usesXmlToolCalls());
    try testing.expect(!json_tpl.supportsMultimodalContent());
}

test "muse: GPU Split-V Top-K, Top-K+sum_exp, and verify penalties exact parity vs CPU" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();

        const vocab: usize = 20_003; // non-multiple of 4
        const rows: usize = 5;
        const top_k: usize = 32;
        const splits = muse.metal_kernels.TOPK_SPLITV_SPLITS;
        const rep_penalty: f32 = 1.15;
        const pres_penalty: f32 = 0.6;
        const freq_penalty: f32 = 0.25;
        const inv_temp: f32 = 1.0 / 0.8;

        const base_logits = try alloc.alloc(f32, rows * vocab);
        defer alloc.free(base_logits);
        const cpu_logits = try alloc.alloc(f32, rows * vocab);
        defer alloc.free(cpu_logits);
        var prng = std.Random.DefaultPrng.init(0x5EED_CAFE);
        const rand = prng.random();
        for (base_logits) |*v| {
            v.* = (rand.float(f32) * 2.0 - 1.0) * 6.0;
        }
        // Inject ties across split boundaries + positive & negative penalized entries.
        base_logits[0 * vocab + 77] = 9.5;
        base_logits[0 * vocab + 19_001] = 9.5;
        base_logits[2 * vocab + 123] = -4.0;
        base_logits[4 * vocab + 20_002] = 11.25;
        @memcpy(cpu_logits, base_logits);

        // Base penalty entries (tokens unmodified by draft prefix: 123 prompt-only, 500 gen_count=1).
        // Tokens appearing in the draft prefix (77, 20_002) are masked out of base_entries and emitted
        // per-row in draft_entries by IncrementalVerifyPenaltyCache so base and draft writes are disjoint.
        const base_entries = [_]muse.metal_kernels.PenEntry{
            .{ .token_id = 123, .count_and_prompt = 0x8000_0000 },
            .{ .token_id = 500, .count_and_prompt = 1 },
        };
        const draft_entries = [_]muse.metal_kernels.DraftPenEntry{
            .{ .row = 0, .token_id = 77, .count_and_prompt = 2 | 0x8000_0000 },
            .{ .row = 1, .token_id = 77, .count_and_prompt = 2 | 0x8000_0000 },
            .{ .row = 2, .token_id = 77, .count_and_prompt = 3 | 0x8000_0000 },
            .{ .row = 3, .token_id = 77, .count_and_prompt = 3 | 0x8000_0000 },
            .{ .row = 4, .token_id = 77, .count_and_prompt = 3 | 0x8000_0000 },
            .{ .row = 4, .token_id = 20_002, .count_and_prompt = 1 },
        };

        // Exact CPU penalty reference matching muse_apply_penalties_verify_f32.
        for (0..rows) |r| {
            for (base_entries) |be| {
                const count: u32 = be.count_and_prompt & 0x7FFF_FFFF;
                const in_prompt: bool = (be.count_and_prompt & 0x8000_0000) != 0;
                const idx = r * vocab + be.token_id;
                var v = cpu_logits[idx];
                if (rep_penalty != 1.0 and (count > 0 or in_prompt)) {
                    v = if (v > 0.0) v / rep_penalty else v * rep_penalty;
                }
                if (count > 0) {
                    v -= pres_penalty + freq_penalty * @as(f32, @floatFromInt(count));
                }
                cpu_logits[idx] = v;
            }
        }
        // Apply draft overrides from base_logits (exact match with kernel order: draft overwrites base on same (row,tok)).
        for (draft_entries) |de| {
            const count: u32 = de.count_and_prompt & 0x7FFF_FFFF;
            const in_prompt: bool = (de.count_and_prompt & 0x8000_0000) != 0;
            const idx = @as(usize, de.row) * vocab + de.token_id;
            var v = base_logits[idx];
            if (rep_penalty != 1.0 and (count > 0 or in_prompt)) {
                v = if (v > 0.0) v / rep_penalty else v * rep_penalty;
            }
            if (count > 0) {
                v -= pres_penalty + freq_penalty * @as(f32, @floatFromInt(count));
            }
            cpu_logits[idx] = v;
        }

        var logits_buf = try device.allocShared(rows * vocab * @sizeOf(f32));
        defer logits_buf.deinit();
        var base_buf = try device.allocShared(base_entries.len * @sizeOf(muse.metal_kernels.PenEntry));
        defer base_buf.deinit();
        var draft_buf = try device.allocShared(draft_entries.len * @sizeOf(muse.metal_kernels.DraftPenEntry));
        defer draft_buf.deinit();

        var part_ids = try device.allocShared(rows * splits * top_k * @sizeOf(u32));
        defer part_ids.deinit();
        var part_vals = try device.allocShared(rows * splits * top_k * @sizeOf(f32));
        defer part_vals.deinit();
        var part_flags = try device.allocShared(rows * splits * @sizeOf(u32));
        defer part_flags.deinit();
        var part_max = try device.allocShared(rows * splits * @sizeOf(f32));
        defer part_max.deinit();
        var part_sum_exp = try device.allocShared(rows * splits * @sizeOf(f32));
        defer part_sum_exp.deinit();

        var out_ids = try device.allocShared(rows * top_k * @sizeOf(u32));
        defer out_ids.deinit();
        var out_vals = try device.allocShared(rows * top_k * @sizeOf(f32));
        defer out_vals.deinit();
        var out_flags = try device.allocShared(rows * @sizeOf(u32));
        defer out_flags.deinit();
        var out_sum_exp = try device.allocShared(rows * @sizeOf(f32));
        defer out_sum_exp.deinit();

        @memcpy(try logits_buf.asSliceMut(f32), base_logits);
        @memcpy(try base_buf.asSliceMut(muse.metal_kernels.PenEntry), &base_entries);
        @memcpy(try draft_buf.asSliceMut(muse.metal_kernels.DraftPenEntry), &draft_entries);

        // Apply penalties + TopK + sum_exp on GPU in one command buffer.
        {
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeApplyPenaltiesVerifyF32(
                &enc,
                metal.BufferSlice.whole(&logits_buf),
                metal.BufferSlice.whole(&base_buf),
                metal.BufferSlice.whole(&draft_buf),
                rows,
                vocab,
                base_entries.len,
                draft_entries.len,
                rep_penalty,
                pres_penalty,
                freq_penalty,
            );
            enc.memoryBarrier();
            try muse_k.encodeTopkSplitVStatsF32(
                &enc,
                metal.BufferSlice.whole(&logits_buf),
                metal.BufferSlice.whole(&part_ids),
                metal.BufferSlice.whole(&part_vals),
                metal.BufferSlice.whole(&part_flags),
                metal.BufferSlice.whole(&part_max),
                metal.BufferSlice.whole(&part_sum_exp),
                metal.BufferSlice.whole(&out_ids),
                metal.BufferSlice.whole(&out_vals),
                metal.BufferSlice.whole(&out_flags),
                metal.BufferSlice.whole(&out_sum_exp),
                rows,
                vocab,
                top_k,
                inv_temp,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_pen_topk_stats");
        }

        const gpu_logits = try logits_buf.asSliceConst(f32);
        try testing.expect(maxAbsDiff(cpu_logits, gpu_logits) < 1e-5);

        const got_ids = try out_ids.asSliceConst(u32);
        const got_vals = try out_vals.asSliceConst(f32);
        const got_flags = try out_flags.asSliceConst(u32);
        const got_sum = try out_sum_exp.asSliceConst(f32);

        // Verify Top-K ordering, ties, non-finite flag == 0, and sum_exp against CPU.
        const Pair = struct { id: u32, val: f32 };
        const row_pairs = try alloc.alloc(Pair, vocab);
        defer alloc.free(row_pairs);
        for (0..rows) |r| {
            try testing.expectEqual(@as(u32, 0), got_flags[r]);
            const row = cpu_logits[r * vocab .. (r + 1) * vocab];
            for (row, 0..) |v, i| row_pairs[i] = .{ .id = @intCast(i), .val = v };
            std.mem.sort(Pair, row_pairs, {}, struct {
                fn lessThan(_: void, a: Pair, b: Pair) bool {
                    if (a.val != b.val) return a.val > b.val;
                    return a.id < b.id;
                }
            }.lessThan);
            const max_v = row_pairs[0].val;
            var cpu_sum: f64 = 0.0;
            for (row) |v| {
                cpu_sum += @exp(@as(f64, v - max_v) * @as(f64, inv_temp));
            }
            for (0..top_k) |k| {
                try testing.expectEqual(row_pairs[k].id, got_ids[r * top_k + k]);
                try testing.expectApproxEqAbs(row_pairs[k].val, got_vals[r * top_k + k], 1e-5);
            }
            const rel_err = @abs(@as(f64, got_sum[r]) - cpu_sum) / @max(cpu_sum, 1e-9);
            try testing.expect(rel_err < 1e-4);
        }

        // Also verify Top-K without stats matches exact same Top-K IDs/values.
        {
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeTopkSplitVF32(
                &enc,
                metal.BufferSlice.whole(&logits_buf),
                metal.BufferSlice.whole(&part_ids),
                metal.BufferSlice.whole(&part_vals),
                metal.BufferSlice.whole(&part_flags),
                metal.BufferSlice.whole(&out_ids),
                metal.BufferSlice.whole(&out_vals),
                metal.BufferSlice.whole(&out_flags),
                rows,
                vocab,
                top_k,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_topk_splitv");
        }
        const got_ids2 = try out_ids.asSliceConst(u32);
        const got_flags2 = try out_flags.asSliceConst(u32);
        for (0..rows) |r| {
            try testing.expectEqual(@as(u32, 0), got_flags2[r]);
            const row = cpu_logits[r * vocab .. (r + 1) * vocab];
            for (row, 0..) |v, i| row_pairs[i] = .{ .id = @intCast(i), .val = v };
            std.mem.sort(Pair, row_pairs, {}, struct {
                fn lessThan(_: void, a: Pair, b: Pair) bool {
                    if (a.val != b.val) return a.val > b.val;
                    return a.id < b.id;
                }
            }.lessThan);
            for (0..top_k) |k| {
                try testing.expectEqual(row_pairs[k].id, got_ids2[r * top_k + k]);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
