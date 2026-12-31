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

test "muse: HINT8-PC M=9 and M=16 verification tracks sequential logits in single and packed slots" {
    const alloc = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var muse_k = try muse.MuseKernelLib.init(&device);
    defer muse_k.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();
    if (!int8_k.hasFp16PcNax() or int8_k.cast_f32_to_f16 == null) return;

    var cfg = try makeTinyMuseConfig(alloc, false);
    defer cfg.deinit();
    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x15_2026);
    defer host.deinit();
    var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
    defer gpu_w.deinit();
    var sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
        .max_seq = 64,
        .max_prefill_chunk = 32,
        .max_verify_tokens = 16,
        .kv_format = .f32,
    });
    defer sess.deinit();

    const seq = [_]u32{ 3, 17, 42, 99, 5, 61, 12, 88, 24, 73, 9, 51, 111, 2, 7, 37 };
    const v = cfg.vocab_size;
    const reference = try alloc.alloc(f32, v * seq.len);
    defer alloc.free(reference);
    for (seq, 0..) |tok, i| @memcpy(reference[i * v ..][0..v], try sess.step(tok));
    for ([_]usize{ 9, 16 }) |m| {
        sess.reset();
        const got = try sess.verifyTokens(seq[0..m]);
        try testing.expect(cosineSimilarity(reference[0 .. m * v], got) > 0.99999);
        var ids: [seq.len]u32 = undefined;
        for (0..m) |i| {
            const row = got[i * v ..][0..v];
            var best: usize = 0;
            for (1..v) |j| {
                if (row[j] > row[best]) best = j;
            }
            ids[i] = @intCast(best);
        }
        sess.reset();
        try testing.expectEqualSlices(u32, ids[0..m], try sess.verifyTokensGreedy(seq[0..m]));

        try sess.resetBatchSlot(0);
        try sess.resetBatchSlot(1);
        const twin = seq[0..8].* ++ seq[0..8].*;
        const batch = try sess.verifyBatchSlots(&.{ 0, 1 }, twin[0..m], &.{ 8, m - 8 });
        try testing.expect(cosineSimilarity(reference[0 .. 8 * v], batch[0 .. 8 * v]) > 0.99999);
        try testing.expect(cosineSimilarity(reference[0 .. (m - 8) * v], batch[8 * v ..]) > 0.99999);
    }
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
        1,  2,  3,  4,
        10, 11, 12, 20,
        21, 22, 23, 24,
        25, 30, 31, 32,
        33, 34,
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

    // Two single-coefficient FWHT blocks give exactly 127 and ±2.5 after scaling.
    for ([_]f32{ 2.5, -2.5 }, 0..) |tie, row| {
        const values = f32_src[row * cols ..][0..cols];
        @memset(values, 0);
        values[0] = 127;
        values[256] = tie * metal.int8_kernels.hadamardSignF32(256, core.quant.HINT8_DEFAULT_SEED);
        for (values, 0..) |v, j| bf16_src[row * cols + j] = core.Bf16.fromF32(v).bits;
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

    try testing.expectEqual(@as(i8, 2), cpu_h8.weight[256]);
    try testing.expectEqual(@as(i8, -2), cpu_h8.weight[cols + 256]);
    try testing.expectEqualSlices(i8, cpu_h8.weight[0 .. 2 * cols], gpu_q[0 .. 2 * cols]);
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

test "muse: Split-K 64x64 NAX SDPA (f32/i8/q4, SWA + Global, M=3/5/16) parity vs direct NAX" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        if (!muse_k.hasSdpaNaxHd128SplitK64x64()) return;

        const n_heads: usize = 32;
        const n_kv: usize = 2;
        const hd: usize = 128;
        const q_dim: usize = n_heads * hd;
        const kv_dim: usize = n_kv * hd;
        const kv_cap: usize = 512;
        const max_m: usize = 16;
        const max_splits: usize = 16;

        var prng = std.Random.DefaultPrng.init(0x6464_5D9A);
        const rand = prng.random();

        const k_hist = try alloc.alloc(f32, 400 * kv_dim);
        defer alloc.free(k_hist);
        const v_hist = try alloc.alloc(f32, 400 * kv_dim);
        defer alloc.free(v_hist);
        for (k_hist) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 1.3;
        for (v_hist) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 1.1;

        var rope_buf = try device.allocShared((hd / 2) * @sizeOf(f32));
        defer rope_buf.deinit();
        {
            const dst = try rope_buf.asSliceMut(f32);
            for (0..hd / 2) |i| {
                dst[i] = @floatCast(1.0 / std.math.pow(f64, 500_000.0, @as(f64, @floatFromInt(2 * i)) / 128.0));
            }
        }

        var q_buf = try device.allocShared(400 * q_dim * @sizeOf(f32));
        defer q_buf.deinit();
        var q16_buf = try device.allocShared(max_m * q_dim * @sizeOf(f16));
        defer q16_buf.deinit();
        var k_buf = try device.allocShared(400 * kv_dim * @sizeOf(f32));
        defer k_buf.deinit();
        var v_buf = try device.allocShared(400 * kv_dim * @sizeOf(f32));
        defer v_buf.deinit();
        var out_ref = try device.allocShared(max_m * q_dim * @sizeOf(f32));
        defer out_ref.deinit();
        var out_sk = try device.allocShared(max_m * q_dim * @sizeOf(f32));
        defer out_sk.deinit();
        var part_out = try device.allocPrivate(max_m * max_splits * n_heads * hd * @sizeOf(f32));
        defer part_out.deinit();
        var part_m = try device.allocPrivate(max_m * max_splits * n_heads * @sizeOf(f32));
        defer part_m.deinit();
        var part_l = try device.allocPrivate(max_m * max_splits * n_heads * @sizeOf(f32));
        defer part_l.deinit();
        var dummy_sc = try device.allocPrivate(64);
        defer dummy_sc.deinit();

        inline for (.{ muse.MuseKvPrecision.f32, muse.MuseKvPrecision.i8, muse.MuseKvPrecision.q4 }) |kv_fmt| {
            const row_b: usize = switch (kv_fmt) {
                .f32 => hd * @sizeOf(f32),
                .i8 => hd,
                .q4 => hd / 2,
            };
            const sc_b: usize = switch (kv_fmt) {
                .f32 => 0,
                .i8 => 2 * @sizeOf(f16),
                .q4 => 4 * 2 * @sizeOf(f16),
            };
            var kc = try device.allocPrivate(n_kv * kv_cap * row_b);
            defer kc.deinit();
            var vc = try device.allocPrivate(n_kv * kv_cap * row_b);
            defer vc.deinit();
            var ks: ?metal.Buffer = if (sc_b > 0) try device.allocPrivate(n_kv * kv_cap * sc_b) else null;
            defer if (ks) |*b| b.deinit();
            var vs: ?metal.Buffer = if (sc_b > 0) try device.allocPrivate(n_kv * kv_cap * sc_b) else null;
            defer if (vs) |*b| b.deinit();
            const ks_sl = if (ks) |*b| metal.BufferSlice.whole(b) else metal.BufferSlice.whole(&dummy_sc);
            const vs_sl = if (vs) |*b| metal.BufferSlice.whole(b) else metal.BufferSlice.whole(&dummy_sc);

            // Test both Global (sliding_window=0, start_pos=320) and SWA-256 (sliding_window=256, start_pos=320)
            inline for (.{ @as(usize, 0), @as(usize, 256) }) |swa| {
                const start_pos: usize = 320;
                const theta: f32 = if (swa > 0) 500_000.0 else 0.0;
                // Populate KV cache [0..start_pos)
                {
                    const q_dst = try q_buf.asSliceMut(f32);
                    @memset(q_dst[0 .. start_pos * q_dim], 0.1);
                    @memcpy((try k_buf.asSliceMut(f32))[0 .. start_pos * kv_dim], k_hist[0 .. start_pos * kv_dim]);
                    @memcpy((try v_buf.asSliceMut(f32))[0 .. start_pos * kv_dim], v_hist[0 .. start_pos * kv_dim]);
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    try muse_k.encodeQkNormRopeKvWrite(
                        &enc,
                        metal.BufferSlice.whole(&q_buf),
                        metal.BufferSlice.whole(&k_buf),
                        metal.BufferSlice.whole(&v_buf),
                        metal.BufferSlice.whole(&kc),
                        metal.BufferSlice.whole(&vc),
                        ks_sl,
                        vs_sl,
                        metal.BufferSlice.whole(&rope_buf),
                        start_pos,
                        0,
                        n_heads,
                        n_kv,
                        hd,
                        kv_cap,
                        swa > 0,
                        kv_fmt,
                        1e-6,
                        1.0,
                        theta,
                    );
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_test_sk64_fill");
                }

                inline for (.{ @as(usize, 3), @as(usize, 5), @as(usize, 16) }) |m| {
                    const q_raw = try alloc.alloc(f32, m * q_dim);
                    defer alloc.free(q_raw);
                    for (q_raw) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 1.2;

                    // 1) Reference: encodeQkNormRopeKvWrite + encodeSdpaNaxHd128
                    @memcpy((try q_buf.asSliceMut(f32))[0 .. m * q_dim], q_raw);
                    @memcpy((try k_buf.asSliceMut(f32))[0 .. m * kv_dim], k_hist[start_pos * kv_dim .. (start_pos + m) * kv_dim]);
                    @memcpy((try v_buf.asSliceMut(f32))[0 .. m * kv_dim], v_hist[start_pos * kv_dim .. (start_pos + m) * kv_dim]);
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeQkNormRopeKvWrite(
                            &enc,
                            metal.BufferSlice.whole(&q_buf),
                            metal.BufferSlice.whole(&k_buf),
                            metal.BufferSlice.whole(&v_buf),
                            metal.BufferSlice.whole(&kc),
                            metal.BufferSlice.whole(&vc),
                            ks_sl,
                            vs_sl,
                            metal.BufferSlice.whole(&rope_buf),
                            m,
                            start_pos,
                            n_heads,
                            n_kv,
                            hd,
                            kv_cap,
                            swa > 0,
                            kv_fmt,
                            1e-6,
                            1.0,
                            theta,
                        );
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaNaxHd128(
                            &enc,
                            metal.BufferSlice.whole(&q_buf),
                            metal.BufferSlice.whole(&kc),
                            metal.BufferSlice.whole(&vc),
                            ks_sl,
                            vs_sl,
                            metal.BufferSlice.whole(&out_ref),
                            m,
                            start_pos,
                            n_heads,
                            n_kv,
                            kv_cap,
                            swa,
                            kv_fmt,
                        );
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_test_sk64_ref");
                    }

                    // 2) Test: encodeQkNormRopeKvWriteQ16 + encodeSdpaNaxHd128SplitK64x64 + encodeSdpaReduce
                    inline for (.{ @as(usize, 1), @as(usize, 4), @as(usize, 16) }) |splits| {
                        @memcpy((try q_buf.asSliceMut(f32))[0 .. m * q_dim], q_raw);
                        @memcpy((try k_buf.asSliceMut(f32))[0 .. m * kv_dim], k_hist[start_pos * kv_dim .. (start_pos + m) * kv_dim]);
                        @memcpy((try v_buf.asSliceMut(f32))[0 .. m * kv_dim], v_hist[start_pos * kv_dim .. (start_pos + m) * kv_dim]);
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeQkNormRopeKvWriteQ16(
                            &enc,
                            metal.BufferSlice.whole(&q_buf),
                            metal.BufferSlice.whole(&k_buf),
                            metal.BufferSlice.whole(&v_buf),
                            metal.BufferSlice.whole(&q16_buf),
                            metal.BufferSlice.whole(&kc),
                            metal.BufferSlice.whole(&vc),
                            ks_sl,
                            vs_sl,
                            metal.BufferSlice.whole(&rope_buf),
                            m,
                            start_pos,
                            n_heads,
                            n_kv,
                            kv_cap,
                            swa > 0,
                            kv_fmt,
                            1e-6,
                            1.0,
                            theta,
                        );
                        enc.memoryBarrier();
                        if (splits == 1) {
                            try muse_k.encodeSdpaNaxHd128Prefill64x64(
                                &enc,
                                metal.BufferSlice.whole(&q16_buf),
                                metal.BufferSlice.whole(&kc),
                                metal.BufferSlice.whole(&vc),
                                ks_sl,
                                vs_sl,
                                metal.BufferSlice.whole(&out_sk),
                                m,
                                start_pos,
                                n_heads,
                                n_kv,
                                kv_cap,
                                swa,
                                kv_fmt,
                            );
                        } else {
                            try muse_k.encodeSdpaNaxHd128SplitK64x64(
                                &enc,
                                metal.BufferSlice.whole(&q16_buf),
                                metal.BufferSlice.whole(&kc),
                                metal.BufferSlice.whole(&vc),
                                ks_sl,
                                vs_sl,
                                metal.BufferSlice.whole(&part_out),
                                metal.BufferSlice.whole(&part_m),
                                metal.BufferSlice.whole(&part_l),
                                m,
                                start_pos,
                                n_heads,
                                n_kv,
                                kv_cap,
                                swa,
                                kv_fmt,
                                splits,
                            );
                            enc.memoryBarrier();
                            try muse_k.encodeSdpaReduce(
                                &enc,
                                metal.BufferSlice.whole(&part_out),
                                metal.BufferSlice.whole(&part_m),
                                metal.BufferSlice.whole(&part_l),
                                metal.BufferSlice.whole(&out_sk),
                                m,
                                n_heads,
                                hd,
                                splits,
                            );
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_test_sk64_run");

                        const ref_sl = (try out_ref.asSliceConst(f32))[0 .. m * q_dim];
                        const got_sl = (try out_sk.asSliceConst(f32))[0 .. m * q_dim];
                        try testing.expect(cosineSimilarity(ref_sl, got_sl) > 0.9999);
                        try testing.expect(maxAbsDiff(ref_sl, got_sl) < 5e-3);
                    }
                }
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: 128x128 SG8 prefill GEMM (+ stacked4), contiguous K/8 narrow GEMM, and fused LM-head argmax parity" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        if (!muse_k.hasW8A8Prefill128x128Sg8() or !muse_k.hasLmHeadArgmaxSplitK()) return;

        var prng = std.Random.DefaultPrng.init(0x128_5680);
        const rand = prng.random();

        // 1. Test 128x128 SG8 prefill GEMM (M=133 non-aligned, N=260 non-aligned, K=1024) + narrow GEMM (M=16, 31)
        const max_m: usize = 133;
        const n: usize = 260;
        const k: usize = 1024;
        var x_buf = try device.allocShared(max_m * k);
        defer x_buf.deinit();
        var xs_buf = try device.allocShared(max_m * @sizeOf(f32));
        defer xs_buf.deinit();
        var w_buf = try device.allocShared(n * k);
        defer w_buf.deinit();
        var ws_buf = try device.allocShared(n * @sizeOf(f32));
        defer ws_buf.deinit();
        var out_buf = try device.allocShared(max_m * n * @sizeOf(f32));
        defer out_buf.deinit();

        const x_h = try x_buf.asSliceMut(i8);
        const xs_h = try xs_buf.asSliceMut(f32);
        const w_h = try w_buf.asSliceMut(i8);
        const ws_h = try ws_buf.asSliceMut(f32);
        for (x_h) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
        for (xs_h) |*v| v.* = 0.01 + rand.float(f32) * 0.05;
        for (w_h) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
        for (ws_h) |*v| v.* = 0.01 + rand.float(f32) * 0.05;

        const cpu_out = try alloc.alloc(f32, max_m * n);
        defer alloc.free(cpu_out);
        for (0..max_m) |mi| {
            for (0..n) |ni| {
                var acc: i32 = 0;
                for (0..k) |ki| {
                    acc += @as(i32, x_h[mi * k + ki]) * @as(i32, w_h[ni * k + ki]);
                }
                cpu_out[mi * n + ni] = @as(f32, @floatFromInt(acc)) * (xs_h[mi] * ws_h[ni]);
            }
        }

        // 1a. 128x128 SG8 prefill GEMM
        {
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeMatmulI8W8A8PcPrefill128x128Sg8(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                null,
                metal.BufferSlice.whole(&out_buf),
                max_m,
                n,
                k,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_128x128");
            try testing.expect(maxAbsDiff(cpu_out, try out_buf.asSliceConst(f32)) < 1e-3);
        }

        // 1b. Contiguous K/8 narrow GEMM (M=16 and M=31)
        inline for (.{ @as(usize, 16), @as(usize, 31) }) |nm| {
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeMatmulI8W8A8PcNarrowFast(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                null,
                metal.BufferSlice.whole(&out_buf),
                nm,
                n,
                k,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_narrow_k8");
            try testing.expect(maxAbsDiff(cpu_out[0 .. nm * n], (try out_buf.asSliceConst(f32))[0 .. nm * n]) < 1e-3);
        }

        // 1c. Stacked-4 128x128 SG8 prefill GEMM (2 slices: 128 + 132 = 260)
        {
            const n0: usize = 128;
            const n1: usize = 132;
            var o0 = try device.allocShared(max_m * n0 * @sizeOf(f32));
            defer o0.deinit();
            var o1 = try device.allocShared(max_m * n1 * @sizeOf(f32));
            defer o1.deinit();
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeMatmulI8W8A8PcPrefillStacked4128x128Sg8(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                metal.BufferSlice.whole(&o0),
                metal.BufferSlice.whole(&o1),
                null,
                null,
                max_m,
                k,
                2,
                .{ n0, n1, 0, 0 },
                .{ 0, n0, 0, 0 },
                false,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_128x128_st4");
            const g0 = try o0.asSliceConst(f32);
            const g1 = try o1.asSliceConst(f32);
            for (0..max_m) |mi| {
                try testing.expect(maxAbsDiff(cpu_out[mi * n .. mi * n + n0], g0[mi * n0 .. (mi + 1) * n0]) < 1e-3);
                try testing.expect(maxAbsDiff(cpu_out[mi * n + n0 .. (mi + 1) * n], g1[mi * n1 .. (mi + 1) * n1]) < 1e-3);
            }
        }

        // 2. Fused zero-DRAM Split-K LM head + argmax (16x32 SG8) including exact cross-tile ties
        {
            const lm_m: usize = 16;
            const lm_n: usize = 5003; // non-multiple of 32
            const lm_k: usize = 512;
            const n_tiles = (lm_n + 31) / 32;
            var lx = try device.allocShared(lm_m * lm_k);
            defer lx.deinit();
            var lxs = try device.allocShared(lm_m * @sizeOf(f32));
            defer lxs.deinit();
            var lw = try device.allocShared(lm_n * lm_k);
            defer lw.deinit();
            var lws = try device.allocShared(lm_n * @sizeOf(f32));
            defer lws.deinit();
            var pv = try device.allocPrivate(lm_m * n_tiles * @sizeOf(f32));
            defer pv.deinit();
            var pi = try device.allocPrivate(lm_m * n_tiles * @sizeOf(u32));
            defer pi.deinit();
            var out_tok = try device.allocShared(lm_m * @sizeOf(u32));
            defer out_tok.deinit();

            const lx_h = try lx.asSliceMut(i8);
            const lxs_h = try lxs.asSliceMut(f32);
            const lw_h = try lw.asSliceMut(i8);
            const lws_h = try lws.asSliceMut(f32);
            for (lx_h) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -64, 64)));
            for (lxs_h) |*v| v.* = 0.02 + rand.float(f32) * 0.03;
            for (lw_h) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -64, 64)));
            for (lws_h) |*v| v.* = 0.02 + rand.float(f32) * 0.03;

            // Inject exact cross-tile tie on row 0 between col 17 and col 4999 (identical weights + scale)
            for (0..lm_k) |ki| {
                const v: i8 = if (lx_h[ki] >= 0) 127 else -127;
                lw_h[17 * lm_k + ki] = v;
                lw_h[4999 * lm_k + ki] = v;
            }
            lws_h[17] = 1.0;
            lws_h[4999] = 1.0;

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeLmHeadArgmaxSplitK(
                &enc,
                metal.BufferSlice.whole(&lx),
                metal.BufferSlice.whole(&lxs),
                metal.BufferSlice.whole(&lw),
                metal.BufferSlice.whole(&lws),
                metal.BufferSlice.whole(&pv),
                metal.BufferSlice.whole(&pi),
                metal.BufferSlice.whole(&out_tok),
                lm_m,
                lm_n,
                lm_k,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_lm_argmax");

            const got = try out_tok.asSliceConst(u32);
            try testing.expectEqual(@as(u32, 17), got[0]);
            for (0..lm_m) |mi| {
                var best_i: usize = 0;
                var best_v: f32 = -std.math.inf(f32);
                for (0..lm_n) |ni| {
                    var acc: i32 = 0;
                    for (0..lm_k) |ki| acc += @as(i32, lx_h[mi * lm_k + ki]) * @as(i32, lw_h[ni * lm_k + ki]);
                    const val = @as(f32, @floatFromInt(acc)) * (lxs_h[mi] * lws_h[ni]);
                    if (val > best_v) {
                        best_v = val;
                        best_i = ni;
                    }
                }
                try testing.expectEqual(@as(u32, @intCast(best_i)), got[mi]);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: Bitonic Top-K+sum_exp fused softcap & raw-logit inverse-tanh top_p spill parity vs CPU" {
    const alloc = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();

        const vocab: usize = 20_003;
        const rows: usize = 3;
        const top_k: usize = 64;
        const splits = muse.metal_kernels.TOPK_SPLITV_SPLITS;
        const mult: f32 = 0.19611613;
        const softcap: f32 = 30.0;
        const samp_cfg = refract.generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 1.0,
            .top_p = 0.95,
            .top_k = null,
            .min_p = 0.0,
        };

        var raw_buf = try device.allocShared(rows * vocab * @sizeOf(f32));
        defer raw_buf.deinit();
        const raw_h = try raw_buf.asSliceMut(f32);
        var prng = std.Random.DefaultPrng.init(0x50F7_CA90);
        const rand = prng.random();
        for (0..vocab) |i| {
            // Row 0: peaked distribution (fits inside Top-64)
            raw_h[0 * vocab + i] = (rand.float(f32) * 2.0 - 1.0) * 12.0;
            // Row 1: flat high-entropy distribution (spills past Top-64 -> exercises inverse-tanh SIMD spill!)
            raw_h[1 * vocab + i] = (rand.float(f32) * 2.0 - 1.0) * 1.5;
            // Row 2: moderate distribution with ~200 tokens in top-p=0.95
            raw_h[2 * vocab + i] = (rand.float(f32) * 2.0 - 1.0) * 10.0;
        }
        raw_h[0 * vocab + 42] = 95.0;
        raw_h[0 * vocab + 19_500] = 88.0;
        for (0..220) |j| {
            raw_h[2 * vocab + j * 83] = 28.0 - @as(f32, @floatFromInt(j)) * 0.02;
        }

        const post_cpu = try alloc.alloc(f32, rows * vocab);
        defer alloc.free(post_cpu);
        for (raw_h, 0..) |rv, idx| {
            post_cpu[idx] = muse.session.applyMuseLogitPostF32(rv, mult, softcap);
        }

        var part_ids = try device.allocPrivate(rows * splits * top_k * @sizeOf(u32));
        defer part_ids.deinit();
        var part_vals = try device.allocPrivate(rows * splits * top_k * @sizeOf(f32));
        defer part_vals.deinit();
        var part_flags = try device.allocPrivate(rows * splits * @sizeOf(u32));
        defer part_flags.deinit();
        var part_max = try device.allocPrivate(rows * splits * @sizeOf(f32));
        defer part_max.deinit();
        var part_sum_exp = try device.allocPrivate(rows * splits * @sizeOf(f32));
        defer part_sum_exp.deinit();
        var out_ids = try device.allocShared(rows * top_k * @sizeOf(u32));
        defer out_ids.deinit();
        var out_vals = try device.allocShared(rows * top_k * @sizeOf(f32));
        defer out_vals.deinit();
        var out_flags = try device.allocShared(rows * @sizeOf(u32));
        defer out_flags.deinit();
        var out_sum_exp = try device.allocShared(rows * @sizeOf(f32));
        defer out_sum_exp.deinit();

        var cb = try device.beginCommandBuffer();
        defer cb.deinit();
        var enc = try cb.beginComputeEncoder();
        try muse_k.encodeTopkSplitVStatsF32WithPost(
            &enc,
            metal.BufferSlice.whole(&raw_buf),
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
            1.0,
            mult,
            softcap,
        );
        enc.end();
        _ = try cb.commitAndWait(null, "muse_test_fused_topk_stats");

        const g_ids = try out_ids.asSliceConst(u32);
        const g_vals = try out_vals.asSliceConst(f32);
        const g_flags = try out_flags.asSliceConst(u32);
        const g_se = try out_sum_exp.asSliceConst(f32);

        var gpu_cands: std.ArrayList(refract.generation.speculative.SparseProb) = .empty;
        defer gpu_cands.deinit(alloc);
        var cpu_cands: std.ArrayList(refract.generation.speculative.SparseProb) = .empty;
        defer cpu_cands.deinit(alloc);

        for (0..rows) |r| {
            try testing.expectEqual(@as(u32, 0), g_flags[r]);
            try serve.muse_backend.extractMuseSupportFromTopKWithSumExp(
                alloc,
                g_ids[r * top_k .. (r + 1) * top_k],
                g_vals[r * top_k .. (r + 1) * top_k],
                g_flags[r],
                g_se[r],
                raw_h[r * vocab .. (r + 1) * vocab],
                true,
                mult,
                softcap,
                samp_cfg,
                &gpu_cands,
            );
            try refract.generation.speculative.extractFilteredSupport(
                alloc,
                post_cpu[r * vocab .. (r + 1) * vocab],
                samp_cfg,
                &cpu_cands,
            );
            // Verify probability distribution total variation distance < 1e-4 across peaked, moderate, and flat rows!
            var l1_diff: f64 = 0.0;
            for (cpu_cands.items) |cc| {
                const gp = refract.generation.speculative.lookupSparseProb(gpu_cands.items, cc.idx);
                l1_diff += @abs(cc.p - gp);
            }
            try testing.expect(l1_diff < 1e-4);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: Wave 2c M=17..32 4-SG Split-K 32x32, M=33..64 zero-SRAM 64x64 (+stacked4), M=17..64 zero-barrier LM-head argmax, and in-place Split SiLU+FWHT parity" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        if (!muse_k.hasW8A8NarrowBk64Sg8() or !muse_k.hasW8A8NarrowM64() or !muse_k.hasLmHeadArgmaxSplitKM64()) return;

        var prng = std.Random.DefaultPrng.init(0x2026_1223);
        const rand = prng.random();

        // 1. M=25 (32x32_bk128_sg4), M=45 (64x64_sg4 boundary), and M=64 (64x64_sg4 interior) + stacked4 parity vs CPU FP64
        inline for (.{ 25, 45, 64 }) |m_val| {
            const m: usize = m_val;
            const k: usize = 512;
            const n0: usize = 96;
            const n1: usize = 64;
            const n2: usize = 32;
            const n3: usize = 45; // unaligned N tail!
            const total_n = n0 + n1 + n2 + n3;
            const padded_m = std.mem.alignForward(usize, m, 64);

            var x_buf = try device.allocShared(padded_m * k);
            defer x_buf.deinit();
            var xs_buf = try device.allocShared(m * @sizeOf(f32));
            defer xs_buf.deinit();
            var w_buf = try device.allocShared(total_n * k);
            defer w_buf.deinit();
            var ws_buf = try device.allocShared(total_n * @sizeOf(f32));
            defer ws_buf.deinit();
            var bias_buf = try device.allocShared(total_n * @sizeOf(f32));
            defer bias_buf.deinit();
            var out_lin = try device.allocShared(m * total_n * @sizeOf(f32));
            defer out_lin.deinit();
            var out0 = try device.allocShared(m * n0 * @sizeOf(f32));
            defer out0.deinit();
            var out1 = try device.allocShared(m * n1 * @sizeOf(f32));
            defer out1.deinit();
            var out2 = try device.allocShared(m * n2 * @sizeOf(f32));
            defer out2.deinit();
            var out3 = try device.allocShared(m * n3 * @sizeOf(f32));
            defer out3.deinit();

            const xh = try x_buf.asSliceMut(i8);
            @memset(xh, 0);
            const xsh = try xs_buf.asSliceMut(f32);
            const wh = try w_buf.asSliceMut(i8);
            const wsh = try ws_buf.asSliceMut(f32);
            const bh = try bias_buf.asSliceMut(f32);
            for (0..m * k) |i| xh[i] = @intCast(@as(i32, rand.intRangeAtMost(i32, -80, 80)));
            for (xsh) |*v| v.* = 0.01 + rand.float(f32) * 0.04;
            for (wh) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -80, 80)));
            for (wsh) |*v| v.* = 0.01 + rand.float(f32) * 0.04;
            for (bh) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeMatmulI8W8A8PcNarrowFast(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                metal.BufferSlice.whole(&bias_buf),
                metal.BufferSlice.whole(&out_lin),
                m,
                total_n,
                k,
            );
            try muse_k.encodeMatmulI8W8A8PcNarrowStacked4Fast(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                metal.BufferSlice.whole(&out0),
                metal.BufferSlice.whole(&out1),
                metal.BufferSlice.whole(&out2),
                metal.BufferSlice.whole(&out3),
                m,
                k,
                4,
                .{ n0, n1, n2, n3 },
                .{ 0, n0, n0 + n1, n0 + n1 + n2 },
                false,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_w2_64x32");

            const gl = try out_lin.asSliceConst(f32);
            const g0 = try out0.asSliceConst(f32);
            const g1 = try out1.asSliceConst(f32);
            const g2 = try out2.asSliceConst(f32);
            const g3 = try out3.asSliceConst(f32);

            for (0..m) |mi| {
                for (0..total_n) |ni| {
                    var acc: i32 = 0;
                    for (0..k) |ki| acc += @as(i32, xh[mi * k + ki]) * @as(i32, wh[ni * k + ki]);
                    const ref_nobias = @as(f32, @floatFromInt(acc)) * (xsh[mi] * wsh[ni]);
                    const ref_bias = ref_nobias + bh[ni];
                    try testing.expectApproxEqAbs(ref_bias, gl[mi * total_n + ni], 1e-4);
                    const stacked_v: f32 = if (ni < n0)
                        g0[mi * n0 + ni]
                    else if (ni < n0 + n1)
                        g1[mi * n1 + (ni - n0)]
                    else if (ni < n0 + n1 + n2)
                        g2[mi * n2 + (ni - n0 - n1)]
                    else
                        g3[mi * n3 + (ni - n0 - n1 - n2)];
                    try testing.expectApproxEqAbs(ref_nobias, stacked_v, 1e-4);
                }
            }
        }

        // 2. Single-read fused LM-head argmax for M=25 (32x32) and M=47 (64x32) with cross-tile tie breaking
        inline for (.{ 25, 47 }) |lm_m_val| {
            const lm_m: usize = lm_m_val;
            const lm_n: usize = 2117;
            const lm_k: usize = 512;
            const padded_m = std.mem.alignForward(usize, lm_m, 64);
            const num_tiles_n = (lm_n + 31) / 32;

            var lx = try device.allocShared(padded_m * lm_k);
            defer lx.deinit();
            var lxs = try device.allocShared(lm_m * @sizeOf(f32));
            defer lxs.deinit();
            var lw = try device.allocShared(lm_n * lm_k);
            defer lw.deinit();
            var lws = try device.allocShared(lm_n * @sizeOf(f32));
            defer lws.deinit();
            var pv = try device.allocPrivate(lm_m * num_tiles_n * @sizeOf(f32));
            defer pv.deinit();
            var pi = try device.allocPrivate(lm_m * num_tiles_n * @sizeOf(u32));
            defer pi.deinit();
            var out_tok = try device.allocShared(lm_m * @sizeOf(u32));
            defer out_tok.deinit();

            const lxh = try lx.asSliceMut(i8);
            @memset(lxh, 0);
            const lxsh = try lxs.asSliceMut(f32);
            const lwh = try lw.asSliceMut(i8);
            const lwsh = try lws.asSliceMut(f32);
            for (0..lm_m * lm_k) |i| lxh[i] = @intCast(@as(i32, rand.intRangeAtMost(i32, -64, 64)));
            for (lxsh) |*v| v.* = 0.02 + rand.float(f32) * 0.03;
            for (lwh) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -64, 64)));
            for (lwsh) |*v| v.* = 0.02 + rand.float(f32) * 0.03;

            // Inject exact cross-tile tie on row `lm_m - 1` (tests phase-2 half in 64x32!)
            const tie_row = lm_m - 1;
            for (0..lm_k) |ki| {
                const v: i8 = if (lxh[tie_row * lm_k + ki] >= 0) 127 else -127;
                lwh[29 * lm_k + ki] = v;
                lwh[2080 * lm_k + ki] = v;
            }
            lwsh[29] = 1.0;
            lwsh[2080] = 1.0;

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodeLmHeadArgmaxSplitK(
                &enc,
                metal.BufferSlice.whole(&lx),
                metal.BufferSlice.whole(&lxs),
                metal.BufferSlice.whole(&lw),
                metal.BufferSlice.whole(&lws),
                metal.BufferSlice.whole(&pv),
                metal.BufferSlice.whole(&pi),
                metal.BufferSlice.whole(&out_tok),
                lm_m,
                lm_n,
                lm_k,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_w2_lm_argmax_m64");

            const got = try out_tok.asSliceConst(u32);
            try testing.expectEqual(@as(u32, 29), got[tie_row]);
            for (0..lm_m) |mi| {
                var best_i: usize = 0;
                var best_v: f32 = -std.math.inf(f32);
                for (0..lm_n) |ni| {
                    var acc: i32 = 0;
                    for (0..lm_k) |ki| acc += @as(i32, lxh[mi * lm_k + ki]) * @as(i32, lwh[ni * lm_k + ki]);
                    const val = @as(f32, @floatFromInt(acc)) * (lxsh[mi] * lwsh[ni]);
                    if (val > best_v) {
                        best_v = val;
                        best_i = ni;
                    }
                }
                try testing.expectEqual(@as(u32, @intCast(best_i)), got[mi]);
            }
        }

        // 3. In-place `rot_out = gate_buf` parity for `encodeSiluMulFwhtI8PcSplit` (prefill M=128, FF=19968)
        {
            const m: usize = 128;
            const ff: usize = 19968;
            const num_blocks = ff / muse.config.HINT8_BLOCK_SIZE;
            const seed = muse.config.HINT8_SEED;

            var gate_ref = try device.allocShared(m * ff * @sizeOf(f32));
            defer gate_ref.deinit();
            var gate_inp = try device.allocShared(m * ff * @sizeOf(f32));
            defer gate_inp.deinit();
            var up_buf = try device.allocShared(m * ff * @sizeOf(f32));
            defer up_buf.deinit();
            var rot_ref = try device.allocPrivate(m * ff * @sizeOf(f32));
            defer rot_ref.deinit();
            var pa_tmp = try device.allocPrivate(m * num_blocks * @sizeOf(f32));
            defer pa_tmp.deinit();
            var i8_ref = try device.allocShared(m * ff);
            defer i8_ref.deinit();
            var sc_ref = try device.allocShared(m * @sizeOf(f32));
            defer sc_ref.deinit();
            var i8_inp = try device.allocShared(m * ff);
            defer i8_inp.deinit();
            var sc_inp = try device.allocShared(m * @sizeOf(f32));
            defer sc_inp.deinit();

            const gr = try gate_ref.asSliceMut(f32);
            const gi = try gate_inp.asSliceMut(f32);
            const ub = try up_buf.asSliceMut(f32);
            for (0..m * ff) |i| {
                const gv = (rand.float(f32) * 2.0 - 1.0) * 3.0;
                gr[i] = gv;
                gi[i] = gv;
                ub[i] = (rand.float(f32) * 2.0 - 1.0) * 2.0;
            }

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try int8_k.encodeSiluMulFwhtI8PcSplit(
                &enc,
                metal.BufferSlice.whole(&gate_ref),
                metal.BufferSlice.whole(&up_buf),
                metal.BufferSlice.whole(&rot_ref),
                metal.BufferSlice.whole(&pa_tmp),
                metal.BufferSlice.whole(&i8_ref),
                metal.BufferSlice.whole(&sc_ref),
                m,
                ff,
                seed,
            );
            enc.memoryBarrier();
            try int8_k.encodeSiluMulFwhtI8PcSplit(
                &enc,
                metal.BufferSlice.whole(&gate_inp),
                metal.BufferSlice.whole(&up_buf),
                metal.BufferSlice.whole(&gate_inp),
                metal.BufferSlice.whole(&pa_tmp),
                metal.BufferSlice.whole(&i8_inp),
                metal.BufferSlice.whole(&sc_inp),
                m,
                ff,
                seed,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_w2c_silu_inplace");

            try testing.expectEqualSlices(f32, try sc_ref.asSliceConst(f32), try sc_inp.asSliceConst(f32));
            try testing.expectEqualSlices(i8, try i8_ref.asSliceConst(i8), try i8_inp.asSliceConst(i8));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: Wave 2b multi-SG PostNorm+Res+PreNorm (D=6656, 13 SGs) & SinglePass SiLU+FWHT (FF=19968, 26 SGs, M=128) parity" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        var prng = std.Random.DefaultPrng.init(0x2B_6656);
        const rand = prng.random();
        const seed = muse.config.HINT8_SEED;

        // 1. Multi-SG D=6656 (26 blocks -> 13 SGs/TG) race check for BOTH rot_f32 and i8_pc!
        {
            const m: usize = 16;
            const d: usize = 6656;
            const post_eps: f32 = 1e-8;
            const pre_eps: f32 = 1e-6;

            var res_ref = try device.allocShared(m * d * @sizeOf(f32));
            defer res_ref.deinit();
            var res_rot = try device.allocShared(m * d * @sizeOf(f32));
            defer res_rot.deinit();
            var res_i8 = try device.allocShared(m * d * @sizeOf(f32));
            defer res_i8.deinit();
            var branch_buf = try device.allocShared(m * d * @sizeOf(f32));
            defer branch_buf.deinit();
            var post_w_buf = try device.allocShared(d * @sizeOf(f32));
            defer post_w_buf.deinit();
            var pre_w_buf = try device.allocShared(d * @sizeOf(f32));
            defer pre_w_buf.deinit();
            var rot_ref_buf = try device.allocShared(m * d * @sizeOf(f32));
            defer rot_ref_buf.deinit();
            var rot_fus_buf = try device.allocShared(m * d * @sizeOf(f32));
            defer rot_fus_buf.deinit();
            var i8_ref_buf = try device.allocShared(m * d);
            defer i8_ref_buf.deinit();
            var sc_ref_buf = try device.allocShared(m * @sizeOf(f32));
            defer sc_ref_buf.deinit();
            var i8_fus_buf = try device.allocShared(m * d);
            defer i8_fus_buf.deinit();
            var sc_fus_buf = try device.allocShared(m * @sizeOf(f32));
            defer sc_fus_buf.deinit();

            const r0 = try res_ref.asSliceMut(f32);
            const r1 = try res_rot.asSliceMut(f32);
            const r2 = try res_i8.asSliceMut(f32);
            const br = try branch_buf.asSliceMut(f32);
            const pw = try post_w_buf.asSliceMut(f32);
            const nw = try pre_w_buf.asSliceMut(f32);
            for (0..m * d) |i| {
                const rv = (rand.float(f32) * 2.0 - 1.0) * 1.5;
                r0[i] = rv;
                r1[i] = rv;
                r2[i] = rv;
                br[i] = (rand.float(f32) * 2.0 - 1.0) * 2.0;
            }
            for (0..d) |i| {
                pw[i] = 0.5 + rand.float(f32);
                nw[i] = 0.5 + rand.float(f32);
            }

            // Repeat 8 times to make any multi-SG race 100% deterministic to trigger!
            for (0..8) |_| {
                @memcpy(r1, r0);
                @memcpy(r2, r0);
                var cb = try device.beginCommandBuffer();
                defer cb.deinit();
                var enc = try cb.beginComputeEncoder();
                // Unfused reference (post_norm_add_residual + int8_k pre_norm+fwht)
                try muse_k.encodePostNormAddResidual(&enc, metal.BufferSlice.whole(&res_ref), metal.BufferSlice.whole(&branch_buf), metal.BufferSlice.whole(&post_w_buf), m, d, post_eps);
                enc.memoryBarrier();
                try int8_k.encodeRmsNormRotateHint8B256(&enc, metal.BufferSlice.whole(&res_ref), metal.BufferSlice.whole(&pre_w_buf), metal.BufferSlice.whole(&rot_ref_buf), m, d, pre_eps, seed);
                try int8_k.encodeRmsNormFwhtQuantizeI8Pc(&enc, metal.BufferSlice.whole(&res_ref), metal.BufferSlice.whole(&pre_w_buf), metal.BufferSlice.whole(&i8_ref_buf), metal.BufferSlice.whole(&sc_ref_buf), m, d, pre_eps, seed);
                // Fused rot_f32
                try muse_k.encodePostNormResPreNormRotF32(&enc, metal.BufferSlice.whole(&res_rot), metal.BufferSlice.whole(&branch_buf), metal.BufferSlice.whole(&post_w_buf), metal.BufferSlice.whole(&pre_w_buf), metal.BufferSlice.whole(&rot_fus_buf), m, d, post_eps, pre_eps, seed);
                // Fused i8_pc
                try muse_k.encodePostNormResPreNormI8Pc(&enc, metal.BufferSlice.whole(&res_i8), metal.BufferSlice.whole(&branch_buf), metal.BufferSlice.whole(&post_w_buf), metal.BufferSlice.whole(&pre_w_buf), metal.BufferSlice.whole(&i8_fus_buf), metal.BufferSlice.whole(&sc_fus_buf), m, d, post_eps, pre_eps, seed);
                enc.end();
                _ = try cb.commitAndWait(null, "muse_test_w2b_ppn_d6656");

                try testing.expect(maxAbsDiff(try res_ref.asSliceConst(f32), try res_rot.asSliceConst(f32)) < 2e-5);
                try testing.expect(maxAbsDiff(try res_ref.asSliceConst(f32), try res_i8.asSliceConst(f32)) < 2e-5);
                try testing.expect(maxAbsDiff(try rot_ref_buf.asSliceConst(f32), try rot_fus_buf.asSliceConst(f32)) < 5e-5);
                try testing.expect(maxAbsDiff(try sc_ref_buf.asSliceConst(f32), try sc_fus_buf.asSliceConst(f32)) < 2e-5);
                const q_ref = try i8_ref_buf.asSliceConst(i8);
                const q_fus = try i8_fus_buf.asSliceConst(i8);
                var max_qd: i32 = 0;
                for (q_ref, q_fus) |a, b| {
                    const dq: i32 = @intCast(@abs(@as(i32, a) - @as(i32, b)));
                    if (dq > max_qd) max_qd = dq;
                }
                try testing.expect(max_qd <= 1);
            }
        }

        // 2. Single-pass SiLU+FWHT+I8-PC at exact Muse 30B shape (FF=19968, 78 blocks, 26 SGs, M=128) vs split path!
        {
            const m: usize = 128;
            const ff: usize = 19968;
            const num_blocks = ff / muse.config.HINT8_BLOCK_SIZE;
            try testing.expect(muse_k.canSinglePassSiluFwhtI8Pc(ff));

            var gate_buf = try device.allocShared(m * ff * @sizeOf(f32));
            defer gate_buf.deinit();
            var up_buf = try device.allocShared(m * ff * @sizeOf(f32));
            defer up_buf.deinit();
            var rot_tmp = try device.allocPrivate(m * ff * @sizeOf(f32));
            defer rot_tmp.deinit();
            var pa_tmp = try device.allocPrivate(m * num_blocks * @sizeOf(f32));
            defer pa_tmp.deinit();
            var i8_ref = try device.allocShared(m * ff);
            defer i8_ref.deinit();
            var sc_ref = try device.allocShared(m * @sizeOf(f32));
            defer sc_ref.deinit();
            var i8_fast = try device.allocShared(m * ff);
            defer i8_fast.deinit();
            var sc_fast = try device.allocShared(m * @sizeOf(f32));
            defer sc_fast.deinit();

            const gh = try gate_buf.asSliceMut(f32);
            const uh = try up_buf.asSliceMut(f32);
            for (0..m * ff) |i| {
                gh[i] = (rand.float(f32) * 2.0 - 1.0) * 3.0;
                uh[i] = (rand.float(f32) * 2.0 - 1.0) * 2.0;
            }

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try int8_k.encodeSiluMulFwhtI8PcSplit(
                &enc,
                metal.BufferSlice.whole(&gate_buf),
                metal.BufferSlice.whole(&up_buf),
                metal.BufferSlice.whole(&rot_tmp),
                metal.BufferSlice.whole(&pa_tmp),
                metal.BufferSlice.whole(&i8_ref),
                metal.BufferSlice.whole(&sc_ref),
                m,
                ff,
                seed,
            );
            try muse_k.encodeSiluMulFwhtI8Pc(
                &enc,
                metal.BufferSlice.whole(&gate_buf),
                metal.BufferSlice.whole(&up_buf),
                metal.BufferSlice.whole(&i8_fast),
                metal.BufferSlice.whole(&sc_fast),
                m,
                ff,
                seed,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "muse_test_w2b_silu_ff19968_m128");

            try testing.expect(maxAbsDiff(try sc_ref.asSliceConst(f32), try sc_fast.asSliceConst(f32)) < 2e-5);
            const q_ref = try i8_ref.asSliceConst(i8);
            const q_fast = try i8_fast.asSliceConst(i8);
            var max_qd: i32 = 0;
            for (q_ref, q_fast) |a, b| {
                const dq: i32 = @intCast(@abs(@as(i32, a) - @as(i32, b)));
                if (dq > max_qd) max_qd = dq;
            }
            try testing.expect(max_qd <= 1);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: MuseContinuousBatch preserves prefill and decode-end prefix snapshots across concurrent turns" {
    const alloc = testing.allocator;
    const io = testing.io;

    var cfg = try makeTinyMuseConfig(alloc, false);
    defer cfg.deinit();

    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0xCAFE_B012);
    defer host.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try muse.rfrt_io.writeHostWeightsToRfrt(alloc, tmp.dir, io, "tiny_muse_batch_cache.rfrt", &host);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var engine = try serve.muse_backend.MuseServeEngine.create(
            alloc,
            &device,
            tmp.dir,
            io,
            "tiny_muse_batch_cache.rfrt",
            .{
                .max_context_tokens = 256,
                .prefill_chunk = 64,
                .kv_precision = .i8,
                .draft_mode = .none,
            },
        );
        defer engine.destroy();

        const Capture = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };

        var prompt1: [40]u32 = undefined;
        for (0..prompt1.len) |i| prompt1[i] = @intCast((i * 7 + 3) % (cfg.vocab_size - 4) + 1);
        var fork_prompt: [48]u32 = undefined;
        @memcpy(fork_prompt[0..40], &prompt1);
        for (40..48) |i| fork_prompt[i] = @intCast((i * 11 + 5) % (cfg.vocab_size - 4) + 1);

        var cap1 = Capture{ .alloc = alloc };
        defer cap1.toks.deinit(alloc);
        var cap_fork = Capture{ .alloc = alloc };
        defer cap_fork.toks.deinit(alloc);
        var cancel = std.atomic.Value(bool).init(false);
        var stopping = std.atomic.Value(bool).init(false);

        const req1 = serve.q38p_backend.Q38pRunRequest{
            .prompt = &prompt1,
            .max_new_tokens = 24,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cap1), .push_fn = Capture.push },
            .io = io,
        };
        const req_fork = serve.q38p_backend.Q38pRunRequest{
            .prompt = &fork_prompt,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cap_fork), .push_fn = Capture.push },
            .io = io,
        };

        // Run Turn 1 and concurrent title-fork inside MuseContinuousBatch
        var tag1: usize = 1;
        var tag_fork: usize = 2;
        var batch = try serve.muse_backend.MuseContinuousBatch.init(engine);
        defer batch.deinit();
        _ = try batch.admitRequest(req1, @ptrCast(&tag1));
        _ = try batch.admitRequest(req_fork, @ptrCast(&tag_fork));

        var fin_buf: [serve.muse_backend.MAX_BATCH_SLOTS]serve.q38p_backend.BatchStepFinished = undefined;
        while (batch.active_count > 0) {
            if (batch.nextPrefillingSlot() != null) {
                _ = try batch.stepPrefillBatch(64, &fin_buf);
            }
            if (batch.hasDecodingSlots()) {
                _ = try batch.stepDecode(&fin_buf);
            }
        }
        try testing.expectEqual(@as(usize, 24), cap1.toks.items.len);
        try testing.expectEqual(@as(usize, 12), cap_fork.toks.items.len);

        // Turn 2 extends Turn 1's full prompt + generated tokens: must hit Turn 1's decode-end snapshot!
        var prompt2: std.ArrayList(u32) = .empty;
        defer prompt2.deinit(alloc);
        try prompt2.appendSlice(alloc, &prompt1);
        try prompt2.appendSlice(alloc, cap1.toks.items[0..23]); // all 23 committed decode tokens
        try prompt2.appendSlice(alloc, &[_]u32{ 5, 6, 7, 8 });

        var cap2 = Capture{ .alloc = alloc };
        defer cap2.toks.deinit(alloc);
        const out2 = try engine.runRequest(.{
            .prompt = prompt2.items,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cap2), .push_fn = Capture.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, prompt1.len + 23), out2.cached_prompt_tokens);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "MUSE-21: M=2..16 mlp_gate_up stacked4 BK64-SG8 parity & SWA-2048 Split-K64x64 tuning" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return error.SkipZigTest;

    const live_before = device.accounting.live_buffer_count;
    {
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var muse_k = try muse.metal_kernels.MuseKernelLib.init(&device);
        defer muse_k.deinit();

        const median7 = struct {
            fn m(arr: *[7]f64) f64 {
                std.mem.sort(f64, arr, {}, std.sort.asc(f64));
                return arr[3];
            }
        }.m;

        // 1. Exact numerical parity: muse_k stacked4 BK64-SG8 vs int8_k stacked4 on wide 2-slice projection (M=2, 8, 16)
        {
            const n_s: usize = 512;
            const k_p: usize = 1024;
            var prng = std.Random.DefaultPrng.init(0xA510_2101);
            const rand = prng.random();

            var x_p = try device.allocShared(16 * k_p);
            defer x_p.deinit();
            var xs_p = try device.allocShared(16 * @sizeOf(f32));
            defer xs_p.deinit();
            var w_p = try device.allocShared(2 * n_s * k_p);
            defer w_p.deinit();
            var ws_p = try device.allocShared(2 * n_s * @sizeOf(f32));
            defer ws_p.deinit();
            var g_ref = try device.allocShared(16 * n_s * @sizeOf(f32));
            defer g_ref.deinit();
            var u_ref = try device.allocShared(16 * n_s * @sizeOf(f32));
            defer u_ref.deinit();
            var g_mk = try device.allocShared(16 * n_s * @sizeOf(f32));
            defer g_mk.deinit();
            var u_mk = try device.allocShared(16 * n_s * @sizeOf(f32));
            defer u_mk.deinit();

            for (try x_p.asSliceMut(i8)) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -80, 80)));
            for (try xs_p.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.04;
            for (try w_p.asSliceMut(i8)) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -80, 80)));
            for (try ws_p.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.04;

            inline for (.{ 2, 8, 16 }) |mv| {
                var cb = try device.beginCommandBuffer();
                defer cb.deinit();
                var enc = try cb.beginComputeEncoder();
                try int8_k.encodeMatmulI8W8A8PcStacked4(&enc, metal.BufferSlice.whole(&x_p), metal.BufferSlice.whole(&xs_p), metal.BufferSlice.whole(&w_p), metal.BufferSlice.whole(&ws_p), metal.BufferSlice.whole(&g_ref), metal.BufferSlice.whole(&u_ref), null, null, mv, k_p, 2, .{ n_s, n_s, 0, 0 }, .{ 0, n_s, 0, 0 }, false);
                try muse_k.encodeMatmulI8W8A8PcNarrowStacked4Fast(&enc, metal.BufferSlice.whole(&x_p), metal.BufferSlice.whole(&xs_p), metal.BufferSlice.whole(&w_p), metal.BufferSlice.whole(&ws_p), metal.BufferSlice.whole(&g_mk), metal.BufferSlice.whole(&u_mk), null, null, mv, k_p, 2, .{ n_s, n_s, 0, 0 }, .{ 0, n_s, 0, 0 }, false);
                enc.end();
                _ = try cb.commitAndWait(null, "muse_21_stacked4_parity");

                const gr = (try g_ref.asSliceConst(f32))[0 .. mv * n_s];
                const ur = (try u_ref.asSliceConst(f32))[0 .. mv * n_s];
                const gm = (try g_mk.asSliceConst(f32))[0 .. mv * n_s];
                const um = (try u_mk.asSliceConst(f32))[0 .. mv * n_s];
                for (gr, gm) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
                for (ur, um) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
            }
        }

        // 2. Muse-Glimmer-30B mlp_gate_up ([19968, 19968] x 6656) timing at M = 2, 4, 8, 16
        var x_i8 = try device.allocPrivate(16 * 6656);
        defer x_i8.deinit();
        var x_sc = try device.allocPrivate(16 * @sizeOf(f32));
        defer x_sc.deinit();
        var w_gu = try device.allocPrivate(39_936 * 6656);
        defer w_gu.deinit();
        var ws_gu = try device.allocPrivate(39_936 * @sizeOf(f32));
        defer ws_gu.deinit();
        var out_g = try device.allocPrivate(16 * 19_968 * @sizeOf(f32));
        defer out_g.deinit();
        var out_u = try device.allocPrivate(16 * 19_968 * @sizeOf(f32));
        defer out_u.deinit();

        inline for (.{ 2, 4, 8, 16 }) |mv| {
            var t_i8: [7]f64 = undefined;
            var t_mk: [7]f64 = undefined;
            for (0..9) |it| {
                const t0 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..4) |_| try int8_k.encodeMatmulI8W8A8PcStacked4(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&ws_gu), metal.BufferSlice.whole(&out_g), metal.BufferSlice.whole(&out_u), null, null, mv, 6656, 2, .{ 19_968, 19_968, 0, 0 }, .{ 0, 19_968, 0, 0 }, false);
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_21_gu_i8");
                }
                const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 4000.0;

                const t1 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..4) |_| try muse_k.encodeMatmulI8W8A8PcNarrowStacked4Fast(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&ws_gu), metal.BufferSlice.whole(&out_g), metal.BufferSlice.whole(&out_u), null, null, mv, 6656, 2, .{ 19_968, 19_968, 0, 0 }, .{ 0, 19_968, 0, 0 }, false);
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_21_gu_mk");
                }
                const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 4000.0;
                if (it >= 2) {
                    t_i8[it - 2] = d0;
                    t_mk[it - 2] = d1;
                }
            }
            const mi8 = median7(&t_i8);
            const mmk = median7(&t_mk);
            std.debug.print(
                "\n[MUSE-21 MLP_GATE_UP M={d}] int8_k={d:.0}us -> muse_k_bk64={d:.0}us ({d:.2}x, 52L save={d:.2}ms)",
                .{ mv, mi8, mmk, mi8 / mmk, (mi8 - mmk) * 52.0 / 1000.0 },
            );
        }

        // 3. SWA-2048 SDPA Split-K64x64 balanced split-count timing at M = 8 (sp20->sp32) and M = 16 (sp10->sp16)
        {
            const kv_cap: usize = 2048;
            const n_heads: usize = 32;
            const n_kv: usize = 2;
            const hd: usize = 128;
            var q_h16 = try device.allocPrivate(16 * n_heads * hd * @sizeOf(f16));
            defer q_h16.deinit();
            var k_kv = try device.allocPrivate(n_kv * kv_cap * hd);
            defer k_kv.deinit();
            var v_kv = try device.allocPrivate(n_kv * kv_cap * hd);
            defer v_kv.deinit();
            var ks_kv = try device.allocPrivate(n_kv * kv_cap * @sizeOf(f16));
            defer ks_kv.deinit();
            var vs_kv = try device.allocPrivate(n_kv * kv_cap * @sizeOf(f16));
            defer vs_kv.deinit();
            var p_out = try device.allocPrivate(16 * 32 * n_heads * hd * @sizeOf(f32));
            defer p_out.deinit();
            var p_m = try device.allocPrivate(16 * 32 * n_heads * @sizeOf(f32));
            defer p_m.deinit();
            var p_l = try device.allocPrivate(16 * 32 * n_heads * @sizeOf(f32));
            defer p_l.deinit();
            var g_b = try device.allocPrivate(16 * n_heads * hd * @sizeOf(f32));
            defer g_b.deinit();
            var rot_b = try device.allocPrivate(16 * n_heads * hd * @sizeOf(f32));
            defer rot_b.deinit();
            var pamax_b = try device.allocPrivate(16 * ((n_heads * hd) / muse.config.HINT8_BLOCK_SIZE) * @sizeOf(f32));
            defer pamax_b.deinit();

            const Case = struct { m: usize, sp_old: usize, sp_new: usize };
            inline for ([_]Case{
                .{ .m = 8, .sp_old = 20, .sp_new = 32 },
                .{ .m = 16, .sp_old = 10, .sp_new = 16 },
            }) |c| {
                const start_pos: usize = kv_cap - c.m;
                var t_old: [7]f64 = undefined;
                var t_new: [7]f64 = undefined;
                for (0..9) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..8) |_| {
                            try muse_k.encodeSdpaNaxHd128SplitK64x64(&enc, metal.BufferSlice.whole(&q_h16), metal.BufferSlice.whole(&k_kv), metal.BufferSlice.whole(&v_kv), metal.BufferSlice.whole(&ks_kv), metal.BufferSlice.whole(&vs_kv), metal.BufferSlice.whole(&p_out), metal.BufferSlice.whole(&p_m), metal.BufferSlice.whole(&p_l), c.m, start_pos, n_heads, n_kv, kv_cap, 2048, .i8, c.sp_old);
                            enc.memoryBarrier();
                            try muse_k.encodeSdpaReduceGateFwhtI8PcParallel(&enc, metal.BufferSlice.whole(&p_out), metal.BufferSlice.whole(&p_m), metal.BufferSlice.whole(&p_l), metal.BufferSlice.whole(&g_b), metal.BufferSlice.whole(&rot_b), metal.BufferSlice.whole(&pamax_b), metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), c.m, n_heads, hd, c.sp_old, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_21_sdpa_old");
                    }
                    const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 8000.0;

                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..8) |_| {
                            try muse_k.encodeSdpaNaxHd128SplitK64x64(&enc, metal.BufferSlice.whole(&q_h16), metal.BufferSlice.whole(&k_kv), metal.BufferSlice.whole(&v_kv), metal.BufferSlice.whole(&ks_kv), metal.BufferSlice.whole(&vs_kv), metal.BufferSlice.whole(&p_out), metal.BufferSlice.whole(&p_m), metal.BufferSlice.whole(&p_l), c.m, start_pos, n_heads, n_kv, kv_cap, 2048, .i8, c.sp_new);
                            enc.memoryBarrier();
                            try muse_k.encodeSdpaReduceGateFwhtI8PcParallel(&enc, metal.BufferSlice.whole(&p_out), metal.BufferSlice.whole(&p_m), metal.BufferSlice.whole(&p_l), metal.BufferSlice.whole(&g_b), metal.BufferSlice.whole(&rot_b), metal.BufferSlice.whole(&pamax_b), metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), c.m, n_heads, hd, c.sp_new, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_21_sdpa_new");
                    }
                    const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 8000.0;
                    if (it >= 2) {
                        t_old[it - 2] = d0;
                        t_new[it - 2] = d1;
                    }
                }
                const mo = median7(&t_old);
                const mn = median7(&t_new);
                std.debug.print(
                    "\n[MUSE-21 SWA-2048 SDPA M={d}] sp{d}={d:.1}us -> sp{d}={d:.1}us ({d:.2}x, 42L save={d:.2}ms)",
                    .{ c.m, c.sp_old, mo, c.sp_new, mn, mo / mn, (mo - mn) * 42.0 / 1000.0 },
                );
            }
        }
        std.debug.print("\n", .{});
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "MUSE-22: Attention/SWA/NoPE/RoPE/Batch-Descriptor parity & M5 Max microbench" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return error.SkipZigTest;

    const live_before = device.accounting.live_buffer_count;
    {
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var muse_k = try muse.metal_kernels.MuseKernelLib.init(&device);
        defer muse_k.deinit();

        try testing.expect(muse_k.hasSdpaNaxHd128F16Partials());
        try testing.expect(muse_k.hasSdpaNaxHd128BatchF16());

        const n_heads: usize = 32;
        const n_kv: usize = 2;
        const hd: usize = 128;
        const q_dim: usize = n_heads * hd;
        const kv_dim: usize = n_kv * hd;
        const seed = muse.config.HINT8_SEED;
        var prng = std.Random.DefaultPrng.init(0xA510_2201);
        const rand = prng.random();

        // --------------------------------------------------------------------
        // 1. Parity: Shared RoPE CS + 4-SG qk_norm_rope_kv_write_q16_fast,
        //    FP16 Split-K (64x64, 64x32_coop, 128x32, m1_bn32, m1_bn64),
        //    FP16 Reduce (f32/par4/i8/i8_par), Gated-FP16 Prefill + FWHT-F16,
        //    and Descriptor-Batched (B=4 heterogeneous + M=1 batch + Prefill batch)
        //    across f32 / i8 / q4 KV, SWA wrap & Global NoPE!
        // --------------------------------------------------------------------
        {
            const kv_cap: usize = 512;
            const swa_win: usize = 256;
            const max_m: usize = 32;

            var rope_inv = try device.allocShared(64 * @sizeOf(f32));
            defer rope_inv.deinit();
            {
                const ri = try rope_inv.asSliceMut(f32);
                for (0..64) |i| {
                    const exp = @as(f64, @floatFromInt(2 * i)) / 128.0;
                    ri[i] = @floatCast(1.0 / std.math.pow(f64, 500000.0, exp));
                }
            }
            var rope_cs = try device.allocShared(max_m * 128 * @sizeOf(f32));
            defer rope_cs.deinit();

            var q_in = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer q_in.deinit();
            var k_in = try device.allocShared(max_m * kv_dim * @sizeOf(f32));
            defer k_in.deinit();
            var v_in = try device.allocShared(max_m * kv_dim * @sizeOf(f32));
            defer v_in.deinit();
            var gate_in = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer gate_in.deinit();

            for (try q_in.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.5;
            for (try k_in.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.5;
            for (try v_in.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.2;
            for (try gate_in.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 2.0;

            var q16_ref = try device.allocShared(max_m * q_dim * @sizeOf(f16));
            defer q16_ref.deinit();
            var q16_fast = try device.allocShared(max_m * q_dim * @sizeOf(f16));
            defer q16_fast.deinit();
            var q_f32_norm = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer q_f32_norm.deinit();

            const kv_bytes_max = n_kv * kv_cap * hd * @sizeOf(f32);
            const sc_bytes_max = n_kv * kv_cap * 8 * @sizeOf(f16);
            var kc_ref = try device.allocShared(kv_bytes_max);
            defer kc_ref.deinit();
            var vc_ref = try device.allocShared(kv_bytes_max);
            defer vc_ref.deinit();
            var ks_ref = try device.allocShared(sc_bytes_max);
            defer ks_ref.deinit();
            var vs_ref = try device.allocShared(sc_bytes_max);
            defer vs_ref.deinit();

            var kc_fast = try device.allocShared(kv_bytes_max);
            defer kc_fast.deinit();
            var vc_fast = try device.allocShared(kv_bytes_max);
            defer vc_fast.deinit();
            var ks_fast = try device.allocShared(sc_bytes_max);
            defer ks_fast.deinit();
            var vs_fast = try device.allocShared(sc_bytes_max);
            defer vs_fast.deinit();

            // Pre-populate KV cache for positions 0..384 (wraps SWA ring!) with valid data
            var hist_k = try device.allocShared(384 * kv_dim * @sizeOf(f32));
            defer hist_k.deinit();
            var hist_v = try device.allocShared(384 * kv_dim * @sizeOf(f32));
            defer hist_v.deinit();
            var hist_q = try device.allocShared(384 * q_dim * @sizeOf(f32));
            defer hist_q.deinit();
            var hist_q16 = try device.allocPrivate(384 * q_dim * @sizeOf(f16));
            defer hist_q16.deinit();
            for (try hist_k.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.4;
            for (try hist_v.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.1;
            for (try hist_q.asSliceMut(f32)) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.4;

            var po_f16 = try device.allocPrivate(512 * q_dim * @sizeOf(f16));
            defer po_f16.deinit();
            var pml = try device.allocPrivate(512 * n_heads * 2 * @sizeOf(f32));
            defer pml.deinit();
            var po_f32 = try device.allocPrivate(512 * q_dim * @sizeOf(f32));
            defer po_f32.deinit();
            var pm_f32 = try device.allocPrivate(512 * n_heads * @sizeOf(f32));
            defer pm_f32.deinit();
            var pl_f32 = try device.allocPrivate(512 * n_heads * @sizeOf(f32));
            defer pl_f32.deinit();

            var attn_ref = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer attn_ref.deinit();
            var attn_got = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer attn_got.deinit();
            var attn_f16 = try device.allocPrivate(max_m * q_dim * @sizeOf(f16));
            defer attn_f16.deinit();
            var rot_ref = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer rot_ref.deinit();
            var rot_got = try device.allocShared(max_m * q_dim * @sizeOf(f32));
            defer rot_got.deinit();
            var pamax_tmp = try device.allocPrivate(max_m * (q_dim / 256) * @sizeOf(f32));
            defer pamax_tmp.deinit();
            var i8_ref = try device.allocShared(max_m * q_dim);
            defer i8_ref.deinit();
            var sc_ref = try device.allocShared(max_m * @sizeOf(f32));
            defer sc_ref.deinit();
            var i8_got = try device.allocShared(max_m * q_dim);
            defer i8_got.deinit();
            var sc_got = try device.allocShared(max_m * @sizeOf(f32));
            defer sc_got.deinit();

            inline for ([_]muse.config.MuseKvPrecision{ .f32, .i8, .q4 }) |kv_fmt| {
                inline for ([_]bool{ true, false }) |is_swa| {
                    const start_pos: usize = 340; // wraps SWA-256!
                    const m_test: usize = 13; // non-multiple of 4 & 8!
                    const win: usize = if (is_swa) swa_win else 0;
                    const theta: f32 = if (is_swa) 500000.0 else 0.0;

                    // Fill history 0..start_pos into both ref & fast KV caches
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.whole(&hist_q), metal.BufferSlice.whole(&hist_k), metal.BufferSlice.whole(&hist_v), metal.BufferSlice.whole(&hist_q16), metal.BufferSlice.whole(&kc_ref), metal.BufferSlice.whole(&vc_ref), metal.BufferSlice.whole(&ks_ref), metal.BufferSlice.whole(&vs_ref), metal.BufferSlice.whole(&rope_inv), start_pos, 0, n_heads, n_kv, kv_cap, is_swa, kv_fmt, 1e-6, 1.0, theta);
                        try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.whole(&hist_q), metal.BufferSlice.whole(&hist_k), metal.BufferSlice.whole(&hist_v), metal.BufferSlice.whole(&hist_q16), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&rope_inv), start_pos, 0, n_heads, n_kv, kv_cap, is_swa, kv_fmt, 1e-6, 1.0, theta);
                        enc.memoryBarrier();

                        // Compare qk_norm_rope_kv_write_q16 vs precompute_rope_cs + qk_norm_rope_kv_write_q16_fast
                        try muse_k.encodePrecomputeRopeCs(&enc, metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), m_test, start_pos, hd);
                        enc.memoryBarrier();
                        try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.whole(&q_in), metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&q16_ref), metal.BufferSlice.whole(&kc_ref), metal.BufferSlice.whole(&vc_ref), metal.BufferSlice.whole(&ks_ref), metal.BufferSlice.whole(&vs_ref), metal.BufferSlice.whole(&rope_inv), m_test, start_pos, n_heads, n_kv, kv_cap, is_swa, kv_fmt, 1e-6, 1.0, theta);
                        try muse_k.encodeQkNormRopeKvWriteQ16Fast(&enc, metal.BufferSlice.whole(&q_in), metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), m_test, start_pos, n_heads, n_kv, kv_cap, is_swa, kv_fmt, is_swa, 1e-6, 1.0, theta);
                        enc.memoryBarrier();

                        // Reference prefill64x64
                        try muse_k.encodeSdpaNaxHd128Prefill64x64(&enc, metal.BufferSlice.whole(&q16_ref), metal.BufferSlice.whole(&kc_ref), metal.BufferSlice.whole(&vc_ref), metal.BufferSlice.whole(&ks_ref), metal.BufferSlice.whole(&vs_ref), metal.BufferSlice.whole(&attn_ref), m_test, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_parity_ref");
                    }

                    // Verify q16_fast == q16_ref bit-for-bit!
                    try testing.expectEqualSlices(u16, (try q16_ref.asSliceConst(u16))[0 .. m_test * q_dim], (try q16_fast.asSliceConst(u16))[0 .. m_test * q_dim]);

                    const ref_out = (try attn_ref.asSliceConst(f32))[0 .. m_test * q_dim];

                    // Verify Split-K 64x64_f16, 64x32_coop_f16, 128x32_f16 (sp = 1, 5, 12 including empty splits!)
                    inline for ([_]usize{ 1, 5, 12 }) |sp| {
                        // 64x64_f16
                        {
                            var cb = try device.beginCommandBuffer();
                            defer cb.deinit();
                            var enc = try cb.beginComputeEncoder();
                            try muse_k.encodeSdpaNaxHd128SplitK64x64F16(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), m_test, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt, sp);
                            enc.memoryBarrier();
                            try muse_k.encodeSdpaReduceF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&attn_got), m_test, n_heads, hd, sp);
                            enc.end();
                            _ = try cb.commitAndWait(null, "muse_22_sk64x64");
                            try testing.expect(maxAbsDiff(ref_out, (try attn_got.asSliceConst(f32))[0 .. m_test * q_dim]) < 3e-3);
                        }
                        // 64x32_coop_f16
                        {
                            var cb = try device.beginCommandBuffer();
                            defer cb.deinit();
                            var enc = try cb.beginComputeEncoder();
                            try muse_k.encodeSdpaNaxHd128SplitK64x32CoopF16(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), m_test, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt, sp);
                            enc.memoryBarrier();
                            try muse_k.encodeSdpaReduceF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&attn_got), m_test, n_heads, hd, sp);
                            enc.end();
                            _ = try cb.commitAndWait(null, "muse_22_sk64x32");
                            try testing.expect(maxAbsDiff(ref_out, (try attn_got.asSliceConst(f32))[0 .. m_test * q_dim]) < 3e-3);
                        }
                        // 128x32_f16
                        {
                            var cb = try device.beginCommandBuffer();
                            defer cb.deinit();
                            var enc = try cb.beginComputeEncoder();
                            try muse_k.encodeSdpaNaxHd128SplitK128x32F16(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), m_test, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt, sp);
                            enc.memoryBarrier();
                            try muse_k.encodeSdpaReduceF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&attn_got), m_test, n_heads, hd, sp);
                            enc.end();
                            _ = try cb.commitAndWait(null, "muse_22_sk128x32");
                            try testing.expect(maxAbsDiff(ref_out, (try attn_got.asSliceConst(f32))[0 .. m_test * q_dim]) < 3e-3);
                        }
                    }

                    // Verify Gated-FP16 Prefill + FWHT-I8-F16 & FP16 Reduce-Gate-FWHT-I8 (single-pass & parallel) vs reference
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, metal.BufferSlice.whole(&attn_ref), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&i8_ref), metal.BufferSlice.whole(&sc_ref), m_test, q_dim, seed);
                        try muse_k.encodeSdpaNaxHd128Prefill64x64GatedF16(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&attn_f16), m_test, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt);
                        enc.memoryBarrier();
                        try muse_k.encodeFwhtQuantizeI8PcF16(&enc, metal.BufferSlice.whole(&attn_f16), metal.BufferSlice.whole(&i8_got), metal.BufferSlice.whole(&sc_got), m_test, q_dim, seed);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_gated_f16");
                        try testing.expect(maxAbsDiff((try sc_ref.asSliceConst(f32))[0..m_test], (try sc_got.asSliceConst(f32))[0..m_test]) < 5e-4);
                        var max_qd: i32 = 0;
                        for ((try i8_ref.asSliceConst(i8))[0 .. m_test * q_dim], (try i8_got.asSliceConst(i8))[0 .. m_test * q_dim]) |a, b| {
                            const dq: i32 = @intCast(@abs(@as(i32, a) - @as(i32, b)));
                            if (dq > max_qd) max_qd = dq;
                        }
                        try testing.expect(max_qd <= 2);
                    }
                    // Single-pass & parallel FP16 Reduce-Gate-FWHT-I8
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeSdpaNaxHd128SplitK64x64F16(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), m_test, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt, 4);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcFromF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&i8_got), metal.BufferSlice.whole(&sc_got), m_test, n_heads, hd, 4, seed);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_rgf_i8_1p");
                        try testing.expect(maxAbsDiff((try sc_ref.asSliceConst(f32))[0..m_test], (try sc_got.asSliceConst(f32))[0..m_test]) < 5e-4);
                        var max_qd: i32 = 0;
                        for ((try i8_ref.asSliceConst(i8))[0 .. m_test * q_dim], (try i8_got.asSliceConst(i8))[0 .. m_test * q_dim]) |a, b| {
                            const dq: i32 = @intCast(@abs(@as(i32, a) - @as(i32, b)));
                            if (dq > max_qd) max_qd = dq;
                        }
                        try testing.expect(max_qd <= 2);
                    }
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcParallelFromF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_got), metal.BufferSlice.whole(&pamax_tmp), metal.BufferSlice.whole(&i8_got), metal.BufferSlice.whole(&sc_got), m_test, n_heads, hd, 4, seed);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_rgf_i8_2p");
                        try testing.expect(maxAbsDiff((try sc_ref.asSliceConst(f32))[0..m_test], (try sc_got.asSliceConst(f32))[0..m_test]) < 5e-4);
                    }

                    // Verify M=1 Q16 BN=32 & BN=64 + par4 FP16 reduce (num_splits = 20) vs legacy m1_splitk_4sg!
                    {
                        @memcpy((try q_f32_norm.asSliceMut(f32))[0..q_dim], (try q_in.asSliceConst(f32))[0..q_dim]);
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeQkNormRopeKvWrite(&enc, metal.BufferSlice.whole(&q_f32_norm), metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&kc_ref), metal.BufferSlice.whole(&vc_ref), metal.BufferSlice.whole(&ks_ref), metal.BufferSlice.whole(&vs_ref), metal.BufferSlice.whole(&rope_inv), 1, start_pos, n_heads, n_kv, hd, kv_cap, is_swa, kv_fmt, 1e-6, 1.0, theta);
                        try muse_k.encodeQkNormRopeKvWriteQ16Fast(&enc, metal.BufferSlice.whole(&q_in), metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), 1, start_pos, n_heads, n_kv, kv_cap, is_swa, kv_fmt, is_swa, 1e-6, 1.0, theta);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaNaxHd128SplitK(&enc, metal.BufferSlice.whole(&q_f32_norm), metal.BufferSlice.whole(&kc_ref), metal.BufferSlice.whole(&vc_ref), metal.BufferSlice.whole(&ks_ref), metal.BufferSlice.whole(&vs_ref), metal.BufferSlice.whole(&po_f32), metal.BufferSlice.whole(&pm_f32), metal.BufferSlice.whole(&pl_f32), 1, start_pos, n_heads, n_kv, kv_cap, win, kv_fmt, 20);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtF32(&enc, metal.BufferSlice.whole(&po_f32), metal.BufferSlice.whole(&pm_f32), metal.BufferSlice.whole(&pl_f32), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_ref), 1, n_heads, hd, 20, seed);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_m1_ref");

                        inline for ([_]bool{ false, true }) |use_bn64| {
                            var cb2 = try device.beginCommandBuffer();
                            defer cb2.deinit();
                            var enc2 = try cb2.beginComputeEncoder();
                            try muse_k.encodeSdpaNaxHd128M1Q16F16(&enc2, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&kc_fast), metal.BufferSlice.whole(&vc_fast), metal.BufferSlice.whole(&ks_fast), metal.BufferSlice.whole(&vs_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), start_pos, n_heads, n_kv, kv_cap, win, kv_fmt, 20, use_bn64);
                            enc2.memoryBarrier();
                            try muse_k.encodeSdpaReduceGateFwhtF32FromF16(&enc2, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_got), 1, n_heads, hd, 20, seed);
                            enc2.end();
                            _ = try cb2.commitAndWait(null, "muse_22_m1_new");
                            try testing.expect(maxAbsDiff((try rot_ref.asSliceConst(f32))[0..q_dim], (try rot_got.asSliceConst(f32))[0..q_dim]) < 3e-3);
                        }
                    }
                }
            }

            // Descriptor-Batched B=4 heterogeneous parity (mixed lens={1,5,8,3}, mixed sp={1,4,8,2})!
            {
                const b_cnt: usize = 4;
                const b_lens = [4]usize{ 1, 5, 8, 3 };
                const b_pos = [4]usize{ 120, 290, 350, 80 };
                const b_sp = [4]usize{ 1, 4, 8, 2 };
                const total_m: usize = 1 + 5 + 8 + 3;
                const is_swa = true;
                const kv_fmt: muse.config.MuseKvPrecision = .i8;

                var b_kc: [b_cnt]metal.Buffer = undefined;
                var b_vc: [b_cnt]metal.Buffer = undefined;
                var b_ks: [b_cnt]metal.Buffer = undefined;
                var b_vs: [b_cnt]metal.Buffer = undefined;
                var built: usize = 0;
                defer {
                    for (0..built) |bi| {
                        b_kc[bi].deinit();
                        b_vc[bi].deinit();
                        b_ks[bi].deinit();
                        b_vs[bi].deinit();
                    }
                }
                for (0..b_cnt) |bi| {
                    b_kc[bi] = try device.allocPrivate(n_kv * kv_cap * hd);
                    b_vc[bi] = try device.allocPrivate(n_kv * kv_cap * hd);
                    b_ks[bi] = try device.allocPrivate(n_kv * kv_cap * 2 * @sizeOf(f16));
                    b_vs[bi] = try device.allocPrivate(n_kv * kv_cap * 2 * @sizeOf(f16));
                    built += 1;
                }

                // Populate history for each slot and compute single-stream reference
                var descs: [b_cnt]muse.metal_kernels.MuseBatchSlotDesc = undefined;
                var row_acc: usize = 0;
                var po_acc: usize = 0;
                var qt_acc: usize = 0;
                var max_sp: usize = 1;
                for (0..b_cnt) |bi| {
                    descs[bi] = .{
                        .k_cache_addr = b_kc[bi].gpu_address,
                        .v_cache_addr = b_vc[bi].gpu_address,
                        .k_scales_addr = b_ks[bi].gpu_address,
                        .v_scales_addr = b_vs[bi].gpu_address,
                        .row_off = @intCast(row_acc),
                        .q_len = @intCast(b_lens[bi]),
                        .start_pos = @intCast(b_pos[bi]),
                        .kv_cap = @intCast(kv_cap),
                        .kv_cap_mask = @intCast(kv_cap - 1),
                        .num_splits = @intCast(b_sp[bi]),
                        .po_row_off = @intCast(po_acc),
                        .q_tile_off = @intCast(qt_acc),
                    };
                    row_acc += b_lens[bi];
                    po_acc += b_lens[bi] * b_sp[bi];
                    qt_acc += (b_lens[bi] + 3) / 4;
                    if (b_sp[bi] > max_sp) max_sp = b_sp[bi];
                }

                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..b_cnt) |bi| {
                        try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.whole(&hist_q), metal.BufferSlice.whole(&hist_k), metal.BufferSlice.whole(&hist_v), metal.BufferSlice.whole(&hist_q16), metal.BufferSlice.whole(&b_kc[bi]), metal.BufferSlice.whole(&b_vc[bi]), metal.BufferSlice.whole(&b_ks[bi]), metal.BufferSlice.whole(&b_vs[bi]), metal.BufferSlice.whole(&rope_inv), b_pos[bi], 0, n_heads, n_kv, kv_cap, is_swa, kv_fmt, 1e-6, 1.0, 500000.0);
                    }
                    enc.memoryBarrier();
                    // Reference per-slot
                    for (0..b_cnt) |bi| {
                        const r0 = descs[bi].row_off;
                        const q_off: u64 = @intCast(r0 * q_dim * @sizeOf(f32));
                        const kv_off: u64 = @intCast(r0 * kv_dim * @sizeOf(f32));
                        const q16_off: u64 = @intCast(r0 * q_dim * @sizeOf(f16));
                        try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.at(&q_in, q_off), metal.BufferSlice.at(&k_in, kv_off), metal.BufferSlice.at(&v_in, kv_off), metal.BufferSlice.at(&q16_ref, q16_off), metal.BufferSlice.whole(&b_kc[bi]), metal.BufferSlice.whole(&b_vc[bi]), metal.BufferSlice.whole(&b_ks[bi]), metal.BufferSlice.whole(&b_vs[bi]), metal.BufferSlice.whole(&rope_inv), b_lens[bi], b_pos[bi], n_heads, n_kv, kv_cap, is_swa, kv_fmt, 1e-6, 1.0, 500000.0);
                    }
                    enc.memoryBarrier();
                    for (0..b_cnt) |bi| {
                        const r0 = descs[bi].row_off;
                        const q_off: u64 = @intCast(r0 * q_dim * @sizeOf(f32));
                        const q16_off: u64 = @intCast(r0 * q_dim * @sizeOf(f16));
                        try muse_k.encodeSdpaNaxHd128Prefill64x64(&enc, metal.BufferSlice.at(&q16_ref, q16_off), metal.BufferSlice.whole(&b_kc[bi]), metal.BufferSlice.whole(&b_vc[bi]), metal.BufferSlice.whole(&b_ks[bi]), metal.BufferSlice.whole(&b_vs[bi]), metal.BufferSlice.at(&attn_ref, q_off), b_lens[bi], b_pos[bi], n_heads, n_kv, kv_cap, swa_win, kv_fmt);
                    }
                    enc.memoryBarrier();
                    try int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, metal.BufferSlice.whole(&attn_ref), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&i8_ref), metal.BufferSlice.whole(&sc_ref), total_m, q_dim, seed);
                    try int8_k.encodeSigmoidGateRotateHint8B256(&enc, metal.BufferSlice.whole(&attn_ref), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_ref), total_m, q_dim, seed);
                    enc.memoryBarrier();

                    // Single-dispatch descriptor-batched path!
                    try muse_k.encodePrecomputeRopeCsBatch(&enc, metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), &descs, total_m, hd);
                    enc.memoryBarrier();
                    try muse_k.encodeQkNormRopeKvWriteQ16Batch(&enc, metal.BufferSlice.whole(&q_in), metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), &descs, total_m, n_heads, n_kv, is_swa, kv_fmt, true, 1e-6, 1.0, 500000.0);
                    enc.memoryBarrier();
                    try muse_k.encodeSdpaNaxHd128SplitK64x64F16Batch(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), &descs, max_sp, qt_acc, n_heads, n_kv, swa_win, kv_fmt);
                    enc.memoryBarrier();
                    try muse_k.encodeSdpaReduceGateFwhtI8BatchF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&i8_got), metal.BufferSlice.whole(&sc_got), &descs, total_m, n_heads, hd, seed);
                    try muse_k.encodeSdpaReduceGateFwhtF32BatchF16(&enc, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_got), &descs, total_m, n_heads, hd, seed);
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_22_batch_desc");
                }
                try testing.expectEqualSlices(u16, (try q16_ref.asSliceConst(u16))[0 .. total_m * q_dim], (try q16_fast.asSliceConst(u16))[0 .. total_m * q_dim]);
                try testing.expect(maxAbsDiff((try rot_ref.asSliceConst(f32))[0 .. total_m * q_dim], (try rot_got.asSliceConst(f32))[0 .. total_m * q_dim]) < 3e-3);
                try testing.expect(maxAbsDiff((try sc_ref.asSliceConst(f32))[0..total_m], (try sc_got.asSliceConst(f32))[0..total_m]) < 5e-4);

                // Also test batched gated FP16 prefill!
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    try muse_k.encodeSdpaNaxHd128Prefill64x64GatedF16Batch(&enc, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&attn_f16), &descs, qt_acc, n_heads, n_kv, swa_win, kv_fmt);
                    enc.memoryBarrier();
                    try muse_k.encodeFwhtQuantizeI8PcF16(&enc, metal.BufferSlice.whole(&attn_f16), metal.BufferSlice.whole(&i8_got), metal.BufferSlice.whole(&sc_got), total_m, q_dim, seed);
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_22_batch_prefill_f16");
                }
                try testing.expect(maxAbsDiff((try sc_ref.asSliceConst(f32))[0..total_m], (try sc_got.asSliceConst(f32))[0..total_m]) < 5e-4);

                // Also test M=1 batched FlashDecode (BN=32 & BN=64) across 4 slots!
                var m1_descs = descs;
                for (0..b_cnt) |bi| {
                    m1_descs[bi].row_off = @intCast(bi);
                    m1_descs[bi].q_len = 1;
                    m1_descs[bi].num_splits = @intCast(b_sp[bi]);
                    m1_descs[bi].po_row_off = @intCast(bi * 8);
                }
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    try muse_k.encodePrecomputeRopeCsBatch(&enc, metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), &m1_descs, b_cnt, hd);
                    enc.memoryBarrier();
                    try muse_k.encodeQkNormRopeKvWriteQ16Batch(&enc, metal.BufferSlice.whole(&q_in), metal.BufferSlice.whole(&k_in), metal.BufferSlice.whole(&v_in), metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&rope_inv), metal.BufferSlice.whole(&rope_cs), &m1_descs, b_cnt, n_heads, n_kv, is_swa, kv_fmt, true, 1e-6, 1.0, 500000.0);
                    enc.memoryBarrier();
                    for (0..b_cnt) |bi| {
                        const q_off: u64 = @intCast(bi * q_dim * @sizeOf(f32));
                        const q16_off: u64 = @intCast(bi * q_dim * @sizeOf(f16));
                        try muse_k.encodeSdpaNaxHd128Prefill64x64(&enc, metal.BufferSlice.at(&q16_fast, q16_off), metal.BufferSlice.whole(&b_kc[bi]), metal.BufferSlice.whole(&b_vc[bi]), metal.BufferSlice.whole(&b_ks[bi]), metal.BufferSlice.whole(&b_vs[bi]), metal.BufferSlice.at(&attn_ref, q_off), 1, b_pos[bi], n_heads, n_kv, kv_cap, swa_win, kv_fmt);
                    }
                    enc.memoryBarrier();
                    try int8_k.encodeSigmoidGateRotateHint8B256(&enc, metal.BufferSlice.whole(&attn_ref), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_ref), b_cnt, q_dim, seed);
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_22_m1_batch_ref");

                    inline for ([_]bool{ false, true }) |use_bn64| {
                        var cb2 = try device.beginCommandBuffer();
                        defer cb2.deinit();
                        var enc2 = try cb2.beginComputeEncoder();
                        try muse_k.encodeSdpaNaxHd128M1Q16F16Batch(&enc2, metal.BufferSlice.whole(&q16_fast), metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), &m1_descs, max_sp, n_heads, n_kv, swa_win, kv_fmt, use_bn64);
                        enc2.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtF32BatchF16(&enc2, metal.BufferSlice.whole(&po_f16), metal.BufferSlice.whole(&pml), metal.BufferSlice.whole(&gate_in), metal.BufferSlice.whole(&rot_got), &m1_descs, b_cnt, n_heads, hd, seed);
                        enc2.end();
                        _ = try cb2.commitAndWait(null, "muse_22_m1_batch_new");
                        try testing.expect(maxAbsDiff((try rot_ref.asSliceConst(f32))[0 .. b_cnt * q_dim], (try rot_got.asSliceConst(f32))[0 .. b_cnt * q_dim]) < 3e-3);
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // 2. Live M5 Max Microbenchmarks (Muse-Glimmer-30B exact shapes, i8 KV)
        // --------------------------------------------------------------------
        const median7 = struct {
            fn m(arr: *[7]f64) f64 {
                std.mem.sort(f64, arr, {}, std.sort.asc(f64));
                return arr[3];
            }
        }.m;

        const max_kv: usize = 16384;
        var q_f32_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f32));
        defer q_f32_b.deinit();
        var k_f32_b = try device.allocPrivate(2048 * kv_dim * @sizeOf(f32));
        defer k_f32_b.deinit();
        var v_f32_b = try device.allocPrivate(2048 * kv_dim * @sizeOf(f32));
        defer v_f32_b.deinit();
        var q_h16_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f16));
        defer q_h16_b.deinit();
        var kc_b = try device.allocPrivate(n_kv * max_kv * hd);
        defer kc_b.deinit();
        var vc_b = try device.allocPrivate(n_kv * max_kv * hd);
        defer vc_b.deinit();
        var ks_b = try device.allocPrivate(n_kv * max_kv * 2 * @sizeOf(f16));
        defer ks_b.deinit();
        var vs_b = try device.allocPrivate(n_kv * max_kv * 2 * @sizeOf(f16));
        defer vs_b.deinit();
        var po32_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f32));
        defer po32_b.deinit();
        var pm32_b = try device.allocPrivate(2048 * n_heads * @sizeOf(f32));
        defer pm32_b.deinit();
        var pl32_b = try device.allocPrivate(2048 * n_heads * @sizeOf(f32));
        defer pl32_b.deinit();
        var po16_b = try device.allocPrivate(4096 * q_dim * @sizeOf(f16));
        defer po16_b.deinit();
        var pml_b = try device.allocPrivate(4096 * n_heads * 2 * @sizeOf(f32));
        defer pml_b.deinit();
        var gate_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f32));
        defer gate_b.deinit();
        var ao32_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f32));
        defer ao32_b.deinit();
        var ao16_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f16));
        defer ao16_b.deinit();
        var rot_b = try device.allocPrivate(2048 * q_dim * @sizeOf(f32));
        defer rot_b.deinit();
        var pamax_b = try device.allocPrivate(2048 * (q_dim / 256) * @sizeOf(f32));
        defer pamax_b.deinit();
        var xi8_b = try device.allocPrivate(2048 * q_dim);
        defer xi8_b.deinit();
        var xsc_b = try device.allocPrivate(2048 * @sizeOf(f32));
        defer xsc_b.deinit();
        var ri_b = try device.allocPrivate(64 * @sizeOf(f32));
        defer ri_b.deinit();
        var rcs_b = try device.allocPrivate(2048 * 128 * @sizeOf(f32));
        defer rcs_b.deinit();

        // 2a. M=1 FlashDecode + Reduce-Gate-FWHT-F32: Old m1_4sg vs BN=32 vs BN=64
        const M1Case = struct { name: []const u8, kv: usize, win: usize, sp32: usize, sp64: usize };
        inline for ([_]M1Case{
            .{ .name = "SWA-2048", .kv = 2048, .win = 2048, .sp32 = 32, .sp64 = 32 },
            .{ .name = "Glob-4K", .kv = 4096, .win = 0, .sp32 = 64, .sp64 = 64 },
            .{ .name = "Glob-8K", .kv = 8192, .win = 0, .sp32 = 64, .sp64 = 64 },
            .{ .name = "Glob-16K", .kv = 16384, .win = 0, .sp32 = 64, .sp64 = 64 },
        }) |c| {
            var t_old: [7]f64 = undefined;
            var t_bn32: [7]f64 = undefined;
            var t_bn64: [7]f64 = undefined;
            const cap: usize = if (c.win > 0) 2048 else max_kv;
            for (0..9) |it| {
                const t0 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..8) |_| {
                        try muse_k.encodeSdpaNaxHd128SplitK(&enc, metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po32_b), metal.BufferSlice.whole(&pm32_b), metal.BufferSlice.whole(&pl32_b), 1, c.kv - 1, n_heads, n_kv, cap, c.win, .i8, c.sp32);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtF32(&enc, metal.BufferSlice.whole(&po32_b), metal.BufferSlice.whole(&pm32_b), metal.BufferSlice.whole(&pl32_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), 1, n_heads, hd, c.sp32, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_m1_old");
                }
                const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 8000.0;

                const t1 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..8) |_| {
                        try muse_k.encodeSdpaNaxHd128M1Q16F16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), c.kv - 1, n_heads, n_kv, cap, c.win, .i8, c.sp32, false);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtF32FromF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), 1, n_heads, hd, c.sp32, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_m1_bn32");
                }
                const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 8000.0;

                const t2 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..8) |_| {
                        try muse_k.encodeSdpaNaxHd128M1Q16F16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), c.kv - 1, n_heads, n_kv, cap, c.win, .i8, c.sp64, true);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtF32FromF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), 1, n_heads, hd, c.sp64, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_m1_bn64");
                }
                const d2 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t2)) / 8000.0;

                if (it >= 2) {
                    t_old[it - 2] = d0;
                    t_bn32[it - 2] = d1;
                    t_bn64[it - 2] = d2;
                }
            }
            const mo = median7(&t_old);
            const m32 = median7(&t_bn32);
            const m64 = median7(&t_bn64);
            std.debug.print("\n[MUSE-22 M=1 {s}] old_4sg={d:.1}us | q16_bn32={d:.1}us ({d:.2}x) | q16_bn64={d:.1}us ({d:.2}x)", .{ c.name, mo, m32, mo / m32, m64, mo / m64 });
        }

        // 2b. Verify M=2, 4, 8, 16: old splitk64x32 vs 64x64_f16 vs 64x32_coop_f16 vs 128x32_f16 (and 1-pass vs 2-pass reduce)
        const VerCase = struct { name: []const u8, kv: usize, win: usize, m: usize, sp64: usize, sp32: usize, sp128: usize };
        inline for ([_]VerCase{
            .{ .name = "SWA-2048", .kv = 2048, .win = 2048, .m = 4, .sp64 = 32, .sp32 = 32, .sp128 = 32 },
            .{ .name = "SWA-2048", .kv = 2048, .win = 2048, .m = 8, .sp64 = 16, .sp32 = 32, .sp128 = 32 },
            .{ .name = "SWA-2048", .kv = 2048, .win = 2048, .m = 16, .sp64 = 16, .sp32 = 16, .sp128 = 32 },
            .{ .name = "Glob-4K", .kv = 4096, .win = 0, .m = 8, .sp64 = 32, .sp32 = 32, .sp128 = 64 },
            .{ .name = "Glob-8K", .kv = 8192, .win = 0, .m = 8, .sp64 = 32, .sp32 = 32, .sp128 = 64 },
            .{ .name = "Glob-16K", .kv = 16384, .win = 0, .m = 8, .sp64 = 32, .sp32 = 32, .sp128 = 64 },
            .{ .name = "Glob-16K", .kv = 16384, .win = 0, .m = 16, .sp64 = 16, .sp32 = 32, .sp128 = 32 },
        }) |c| {
            var t_old: [7]f64 = undefined;
            var t_64x64_1p: [7]f64 = undefined;
            var t_64x64_2p: [7]f64 = undefined;
            var t_64x32c: [7]f64 = undefined;
            var t_128x32: [7]f64 = undefined;
            const cap: usize = if (c.win > 0) 2048 else max_kv;
            const sp_old: usize = @min(c.sp32, 2048 / c.m);
            for (0..9) |it| {
                const t0 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..6) |_| {
                        try muse_k.encodeSdpaNaxHd128SplitK64x64(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po32_b), metal.BufferSlice.whole(&pm32_b), metal.BufferSlice.whole(&pl32_b), c.m, c.kv - c.m, n_heads, n_kv, cap, c.win, .i8, sp_old);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcParallel(&enc, metal.BufferSlice.whole(&po32_b), metal.BufferSlice.whole(&pm32_b), metal.BufferSlice.whole(&pl32_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), metal.BufferSlice.whole(&pamax_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), c.m, n_heads, hd, sp_old, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_v_old");
                }
                const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 6000.0;

                const t1 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..6) |_| {
                        try muse_k.encodeSdpaNaxHd128SplitK64x64F16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), c.m, c.kv - c.m, n_heads, n_kv, cap, c.win, .i8, c.sp64);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcFromF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), c.m, n_heads, hd, c.sp64, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_v_64x64_1p");
                }
                const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 6000.0;

                const t2 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..6) |_| {
                        try muse_k.encodeSdpaNaxHd128SplitK64x64F16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), c.m, c.kv - c.m, n_heads, n_kv, cap, c.win, .i8, c.sp64);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcParallelFromF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), metal.BufferSlice.whole(&pamax_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), c.m, n_heads, hd, c.sp64, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_v_64x64_2p");
                }
                const d2 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t2)) / 6000.0;

                const t3 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..6) |_| {
                        try muse_k.encodeSdpaNaxHd128SplitK64x32CoopF16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), c.m, c.kv - c.m, n_heads, n_kv, cap, c.win, .i8, c.sp32);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcParallelFromF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), metal.BufferSlice.whole(&pamax_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), c.m, n_heads, hd, c.sp32, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_v_64x32c");
                }
                const d3 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t3)) / 6000.0;

                const t4 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    for (0..6) |_| {
                        try muse_k.encodeSdpaNaxHd128SplitK128x32F16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), c.m, c.kv - c.m, n_heads, n_kv, cap, c.win, .i8, c.sp128);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8PcParallelFromF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rot_b), metal.BufferSlice.whole(&pamax_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), c.m, n_heads, hd, c.sp128, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_v_128x32");
                }
                const d4 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t4)) / 6000.0;

                if (it >= 2) {
                    t_old[it - 2] = d0;
                    t_64x64_1p[it - 2] = d1;
                    t_64x64_2p[it - 2] = d2;
                    t_64x32c[it - 2] = d3;
                    t_128x32[it - 2] = d4;
                }
            }
            const mo = median7(&t_old);
            const m1p = median7(&t_64x64_1p);
            const m2p = median7(&t_64x64_2p);
            const mc32 = median7(&t_64x32c);
            const m128 = median7(&t_128x32);
            std.debug.print(
                "\n[MUSE-22 Ver {s} M={d}] old={d:.1}us | 64x64_1p={d:.1}us ({d:.2}x) | 64x64_2p={d:.1}us ({d:.2}x) | 64x32c={d:.1}us ({d:.2}x) | 128x32={d:.1}us ({d:.2}x)",
                .{ c.name, c.m, mo, m1p, mo / m1p, m2p, mo / m2p, mc32, mo / mc32, m128, mo / m128 },
            );
        }

        // 2c. Prefill M=2048: old (qk_norm_q16 + prefill64x64 + sigmoid_gate_fwht_i8) vs new (qk_norm_fast + prefill64x64_gated_f16 + fwht_f16)
        const PrefCase = struct { name: []const u8, start_pos: usize, win: usize, theta: f32 };
        inline for ([_]PrefCase{
            .{ .name = "SWA-2048", .start_pos = 2048, .win = 2048, .theta = 500000.0 },
            .{ .name = "Glob-8K", .start_pos = 6144, .win = 0, .theta = 0.0 },
        }) |c| {
            var t_old: [7]f64 = undefined;
            var t_new: [7]f64 = undefined;
            const cap: usize = if (c.win > 0) 2048 else max_kv;
            for (0..9) |it| {
                const t0 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&k_f32_b), metal.BufferSlice.whole(&v_f32_b), metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&ri_b), 2048, c.start_pos, n_heads, n_kv, cap, c.win > 0, .i8, 1e-6, 1.0, c.theta);
                    enc.memoryBarrier();
                    try muse_k.encodeSdpaNaxHd128Prefill64x64(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&ao32_b), 2048, c.start_pos, n_heads, n_kv, cap, c.win, .i8);
                    enc.memoryBarrier();
                    try int8_k.encodeSigmoidGateFwhtQuantizeI8Pc(&enc, metal.BufferSlice.whole(&ao32_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), 2048, q_dim, seed);
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_pref_old");
                }
                const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1000.0;

                const t1 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    try muse_k.encodeQkNormRopeKvWriteQ16Fast(&enc, metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&k_f32_b), metal.BufferSlice.whole(&v_f32_b), metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&ri_b), metal.BufferSlice.whole(&rcs_b), 2048, c.start_pos, n_heads, n_kv, cap, c.win > 0, .i8, c.theta > 0.0, 1e-6, 1.0, c.theta);
                    enc.memoryBarrier();
                    try muse_k.encodeSdpaNaxHd128Prefill64x64GatedF16(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&ao16_b), 2048, c.start_pos, n_heads, n_kv, cap, c.win, .i8);
                    enc.memoryBarrier();
                    try muse_k.encodeFwhtQuantizeI8PcF16(&enc, metal.BufferSlice.whole(&ao16_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), 2048, q_dim, seed);
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_pref_new");
                }
                const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 1000.0;
                if (it >= 2) {
                    t_old[it - 2] = d0;
                    t_new[it - 2] = d1;
                }
            }
            const mo = median7(&t_old);
            const mn = median7(&t_new);
            std.debug.print("\n[MUSE-22 Prefill M=2048 {s}] old={d:.0}us -> new={d:.0}us ({d:.2}x)", .{ c.name, mo, mn, mo / mn });
        }

        // 2d. Batched B=8 Verify (lens=8, total_m=64): 24 dispatches/L vs 3 descriptor-batched dispatches/L
        {
            const b_cnt: usize = 8;
            const l_per: usize = 8;
            const total_m: usize = b_cnt * l_per;
            const sp: usize = 8;
            var descs: [b_cnt]muse.metal_kernels.MuseBatchSlotDesc = undefined;
            for (0..b_cnt) |bi| {
                descs[bi] = .{
                    .k_cache_addr = kc_b.gpu_address,
                    .v_cache_addr = vc_b.gpu_address,
                    .k_scales_addr = ks_b.gpu_address,
                    .v_scales_addr = vs_b.gpu_address,
                    .row_off = @intCast(bi * l_per),
                    .q_len = l_per,
                    .start_pos = 4088,
                    .kv_cap = max_kv,
                    .kv_cap_mask = 0,
                    .num_splits = sp,
                    .po_row_off = @intCast(bi * l_per * sp),
                    .q_tile_off = @intCast(bi * 2),
                };
            }
            var t_old: [7]f64 = undefined;
            var t_new: [7]f64 = undefined;
            for (0..9) |it| {
                const t0 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoderConcurrent();
                    for (0..4) |_| {
                        for (0..b_cnt) |bi| {
                            try muse_k.encodeQkNormRopeKvWriteQ16(&enc, metal.BufferSlice.at(&q_f32_b, bi * l_per * q_dim * 4), metal.BufferSlice.at(&k_f32_b, bi * l_per * kv_dim * 4), metal.BufferSlice.at(&v_f32_b, bi * l_per * kv_dim * 4), metal.BufferSlice.at(&q_h16_b, bi * l_per * q_dim * 2), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&ri_b), l_per, 4088, n_heads, n_kv, max_kv, false, .i8, 1e-6, 1.0, 0.0);
                        }
                        enc.memoryBarrier();
                        for (0..b_cnt) |bi| {
                            try muse_k.encodeSdpaNaxHd128SplitK64x64(&enc, metal.BufferSlice.at(&q_h16_b, bi * l_per * q_dim * 2), metal.BufferSlice.whole(&kc_b), metal.BufferSlice.whole(&vc_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.at(&po32_b, bi * l_per * sp * q_dim * 4), metal.BufferSlice.at(&pm32_b, bi * l_per * sp * n_heads * 4), metal.BufferSlice.at(&pl32_b, bi * l_per * sp * n_heads * 4), l_per, 4088, n_heads, n_kv, max_kv, 0, .i8, sp);
                        }
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8Pc(&enc, metal.BufferSlice.whole(&po32_b), metal.BufferSlice.whole(&pm32_b), metal.BufferSlice.whole(&pl32_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), total_m, n_heads, hd, sp, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_b8_old");
                }
                const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 4000.0;

                const t1 = metal.profiler.hostTimeNs();
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoderConcurrent();
                    for (0..4) |_| {
                        try muse_k.encodeQkNormRopeKvWriteQ16Batch(&enc, metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&k_f32_b), metal.BufferSlice.whole(&v_f32_b), metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&ri_b), metal.BufferSlice.whole(&rcs_b), &descs, total_m, n_heads, n_kv, false, .i8, false, 1e-6, 1.0, 0.0);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaNaxHd128SplitK64x64F16Batch(&enc, metal.BufferSlice.whole(&q_h16_b), metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), &descs, sp, b_cnt * 2, n_heads, n_kv, 0, .i8);
                        enc.memoryBarrier();
                        try muse_k.encodeSdpaReduceGateFwhtI8BatchF16(&enc, metal.BufferSlice.whole(&po16_b), metal.BufferSlice.whole(&pml_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&xi8_b), metal.BufferSlice.whole(&xsc_b), &descs, total_m, n_heads, hd, seed);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "m22_b8_new");
                }
                const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 4000.0;
                if (it >= 2) {
                    t_old[it - 2] = d0;
                    t_new[it - 2] = d1;
                }
            }
            const mo = median7(&t_old);
            const mn = median7(&t_new);
            std.debug.print("\n[MUSE-22 Batch B=8x8 Glob-4K] old_17disp={d:.1}us -> desc_3disp={d:.1}us ({d:.2}x)\n", .{ mo, mn, mo / mn });
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: MAX_BATCH_VERIFY_ROWS=128 prefillBatchSlotsGreedy, verifyBatchSlotsGreedy, and Speculative Channel-Header Prefill parity" {
    const alloc = testing.allocator;
    const io = testing.io;

    var cfg = try makeTinyMuseConfig(alloc, false);
    defer cfg.deinit();

    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x5EED_B128);
    defer host.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try muse.rfrt_io.writeHostWeightsToRfrt(alloc, tmp.dir, io, "tiny_muse_spec_batch128.rfrt", &host);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
        defer gpu_w.deinit();
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        try testing.expectEqual(@as(usize, 128), muse.MuseMetalSession.MAX_BATCH_VERIFY_ROWS);

        var sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 256,
            .max_prefill_chunk = 128,
            .max_verify_tokens = 32,
            .kv_format = .i8,
        });
        defer sess.deinit();

        // 1. Verify prefillChunkVerifyGreedy matches exact sequential prefillChunkGreedy + stepGreedy
        //    for BOTH exact-hit AND partial-mismatch speculative channel headers!
        const prompt = [_]u32{ 4, 9, 15, 22, 31, 45, 58, 63, 71, 82, 95, 104 };
        const ref_t0 = try sess.prefillChunkGreedy(&prompt);
        const ref_t1 = try sess.stepGreedy(ref_t0);
        const ref_t2 = try sess.stepGreedy(ref_t1);
        const ref_t3 = try sess.stepGreedy(ref_t2);
        const ref_t4 = try sess.stepGreedy(ref_t3);

        // 1a. Full speculative channel-header HIT (H=3 -> emits t0..t3 in ONE target pass!)
        sess.reset();
        var hit_buf: [prompt.len + 3]u32 = undefined;
        @memcpy(hit_buf[0..prompt.len], &prompt);
        hit_buf[prompt.len + 0] = ref_t0;
        hit_buf[prompt.len + 1] = ref_t1;
        hit_buf[prompt.len + 2] = ref_t2;
        const hit_out = try sess.prefillChunkVerifyGreedy(&hit_buf, 4);
        try testing.expectEqual(ref_t0, hit_out[0]);
        try testing.expectEqual(ref_t1, hit_out[1]);
        try testing.expectEqual(ref_t2, hit_out[2]);
        try testing.expectEqual(ref_t3, hit_out[3]);
        const after_hit_t4 = try sess.stepGreedy(ref_t3);
        try testing.expectEqual(ref_t4, after_hit_t4);

        // 1b. Speculative header MISMATCH at index 1 -> O(1) rollback produces bit-exact ref_t2!
        sess.reset();
        var mis_buf: [prompt.len + 3]u32 = undefined;
        @memcpy(mis_buf[0..prompt.len], &prompt);
        mis_buf[prompt.len + 0] = ref_t0;
        mis_buf[prompt.len + 1] = (ref_t1 + 7) % 100 + 1;
        mis_buf[prompt.len + 2] = 5;
        const mis_out = try sess.prefillChunkVerifyGreedy(&mis_buf, 4);
        try testing.expectEqual(ref_t0, mis_out[0]);
        try testing.expectEqual(ref_t1, mis_out[1]);
        sess.rollbackTo(prompt.len + 1);
        try testing.expectEqual(ref_t2, try sess.stepGreedy(ref_t1));

        // 1c. Verify prefillChunkVerifyTopKWithSumExp produces valid top-1 matching greedy argmax
        sess.reset();
        const tks = try sess.prefillChunkVerifyTopKWithSumExp(&hit_buf, 4, 16, 1.0);
        try testing.expectEqual(ref_t0, tks.ids[0]);
        try testing.expectEqual(ref_t1, tks.ids[16]);
        try testing.expectEqual(ref_t2, tks.ids[32]);
        try testing.expectEqual(ref_t3, tks.ids[48]);

        // 2. Verify B=8 x 16 = 128 rows (`MAX_BATCH_VERIFY_ROWS = 128`) in `prefillBatchSlotsGreedy`
        //    and `verifyBatchSlotsGreedy` matches single-stream oracle bit-for-bit!
        const slot_ids = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for (slot_ids) |si| try sess.resetBatchSlot(si);
        var flat_pre: [8 * 12]u32 = undefined;
        var pre_lens: [8]usize = @splat(12);
        var comp_lg: [8]bool = @splat(true);
        for (0..8) |bi| @memcpy(flat_pre[bi * 12 ..][0..12], &prompt);
        const batch_t0 = try sess.prefillBatchSlotsGreedy(&slot_ids, &flat_pre, &pre_lens, &comp_lg);
        try testing.expectEqual(@as(usize, 8), batch_t0.len);
        for (batch_t0) |t0| try testing.expectEqual(ref_t0, t0);

        // Verify 8 x 16 = 128 rows in ONE verifyBatchSlotsGreedy sweep!
        var flat_v: [128]u32 = undefined;
        var v_lens: [8]usize = @splat(16);
        for (0..8) |bi| {
            flat_v[bi * 16 + 0] = ref_t0;
            flat_v[bi * 16 + 1] = ref_t1;
            flat_v[bi * 16 + 2] = ref_t2;
            flat_v[bi * 16 + 3] = ref_t3;
            for (4..16) |k| flat_v[bi * 16 + k] = @intCast((k * 3 + bi) % 100 + 1);
        }
        const batch_v = try sess.verifyBatchSlotsGreedy(&slot_ids, &flat_v, &v_lens);
        try testing.expectEqual(@as(usize, 128), batch_v.len);
        for (0..8) |bi| {
            try testing.expectEqual(ref_t1, batch_v[bi * 16 + 0]);
            try testing.expectEqual(ref_t2, batch_v[bi * 16 + 1]);
            try testing.expectEqual(ref_t3, batch_v[bi * 16 + 2]);
            try testing.expectEqual(ref_t4, batch_v[bi * 16 + 3]);
        }
        for (slot_ids) |si| sess.releaseBatchSlot(si);

        // 3. End-to-end engine test: speculative channel-header prefill + coalesced batch restore/save
        var engine = try serve.muse_backend.MuseServeEngine.create(
            alloc,
            &device,
            tmp.dir,
            io,
            "tiny_muse_spec_batch128.rfrt",
            .{
                .max_context_tokens = 256,
                .prefill_chunk = 64,
                .kv_precision = .i8,
                .draft_mode = .suffix,
            },
        );
        defer engine.destroy();

        const Capture = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stopping = std.atomic.Value(bool).init(false);

        // Run two identical-tail prompts so LearnedChannelHeaderCache confirms a header, then verify
        // a 3rd prompt sharing that tail produces exact bit-for-bit greedy parity!
        const p_a = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 100, 101, 102 };
        const p_b = [_]u32{ 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 100, 101, 102 };

        var cap_a = Capture{ .alloc = alloc };
        defer cap_a.toks.deinit(alloc);
        _ = try engine.runRequest(.{
            .prompt = &p_a,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cap_a), .push_fn = Capture.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 8), cap_a.toks.items.len);

        // Pre-confirm a mismatched header for tail [100, 101, 102] to exercise rollback parity in runRequest!
        engine.channel_header_cache.observeEmitted(&p_b, &[_]u32{ 1, 2, 3, 4 }, cfg.vocab_size);
        engine.channel_header_cache.observeEmitted(&p_b, &[_]u32{ 1, 2, 3, 4 }, cfg.vocab_size);

        var cap_b = Capture{ .alloc = alloc };
        defer cap_b.toks.deinit(alloc);
        _ = try engine.runRequest(.{
            .prompt = &p_b,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cap_b), .push_fn = Capture.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 8), cap_b.toks.items.len);

        // Compare against pure session oracle on p_b
        sess.reset();
        var expected_b: [8]u32 = undefined;
        expected_b[0] = try sess.prefillChunkGreedy(&p_b);
        for (1..8) |i| expected_b[i] = try sess.stepGreedy(expected_b[i - 1]);
        try testing.expectEqualSlices(u32, &expected_b, cap_b.toks.items);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "MUSE-23: Linear/NAX wave-2 parity (SwiGLU-F16, Dual-FP16, LM-Head 64-col, Fused Creative TopK) & M5 Max microbenchmarks" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    if (!device.info.supports_apple10 or !device.info.supports_metal4) return;

    const live_before = device.accounting.live_buffer_count;
    {
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        const median5 = struct {
            fn f(vals: *[5]f64) f64 {
                for (0..5) |i| {
                    var j = i + 1;
                    while (j < 5) : (j += 1) {
                        if (vals[j] < vals[i]) {
                            const t = vals[i];
                            vals[i] = vals[j];
                            vals[j] = t;
                        }
                    }
                }
                return vals[2];
            }
        }.f;

        // 1. Parity: Paired Fused-SwiGLU FP16 + 1-input FP16 FWHT-I8-PC vs FP32 Stacked4 + muse_silu_mul_fwht_i8_pc
        //    Test both interior (M=64, FF=512, K=512) and boundary (M=70, FF=512, K=512) shapes!
        inline for ([_]usize{ 64, 70 }) |m_test| {
            const ff_t: usize = 512;
            const k_t: usize = 512;
            var x_i8 = try device.allocShared(m_test * k_t);
            defer x_i8.deinit();
            var x_sc = try device.allocShared(m_test * @sizeOf(f32));
            defer x_sc.deinit();
            var w_st = try device.allocShared(2 * ff_t * k_t);
            defer w_st.deinit();
            var s_st = try device.allocShared(2 * ff_t * @sizeOf(f32));
            defer s_st.deinit();
            var ref_gate = try device.allocShared(m_test * ff_t * @sizeOf(f32));
            defer ref_gate.deinit();
            var ref_up = try device.allocShared(m_test * ff_t * @sizeOf(f32));
            defer ref_up.deinit();
            var ref_i8 = try device.allocShared(m_test * ff_t);
            defer ref_i8.deinit();
            var ref_sc = try device.allocShared(m_test * @sizeOf(f32));
            defer ref_sc.deinit();
            var f16_mid = try device.allocShared(m_test * ff_t * @sizeOf(f16));
            defer f16_mid.deinit();
            var got_i8 = try device.allocShared(m_test * ff_t);
            defer got_i8.deinit();
            var got_sc = try device.allocShared(m_test * @sizeOf(f32));
            defer got_sc.deinit();

            var prng = std.Random.DefaultPrng.init(0x22_0001 + m_test);
            const rng = prng.random();
            for (try x_i8.asSliceMut(i8)) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -80, 80));
            for (try x_sc.asSliceMut(f32)) |*v| v.* = 0.005 + 0.01 * rng.float(f32);
            for (try w_st.asSliceMut(i8)) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -80, 80));
            for (try s_st.asSliceMut(f32)) |*v| v.* = 0.002 + 0.004 * rng.float(f32);

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try int8_k.encodeMatmulI8W8A8PcStacked4(
                &enc,
                metal.BufferSlice.whole(&x_i8),
                metal.BufferSlice.whole(&x_sc),
                metal.BufferSlice.whole(&w_st),
                metal.BufferSlice.whole(&s_st),
                metal.BufferSlice.whole(&ref_gate),
                metal.BufferSlice.whole(&ref_up),
                null,
                null,
                m_test,
                k_t,
                2,
                .{ ff_t, ff_t, 0, 0 },
                .{ 0, ff_t, 0, 0 },
                false,
            );
            enc.memoryBarrier();
            try muse_k.encodeSiluMulFwhtI8Pc(&enc, metal.BufferSlice.whole(&ref_gate), metal.BufferSlice.whole(&ref_up), metal.BufferSlice.whole(&ref_i8), metal.BufferSlice.whole(&ref_sc), m_test, ff_t, muse.config.HINT8_SEED);
            enc.memoryBarrier();
            try muse_k.encodeMatmulI8W8A8PcSwiglu64x128F16Out(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_st), metal.BufferSlice.whole(&s_st), metal.BufferSlice.whole(&f16_mid), m_test, ff_t, k_t, 0, ff_t);
            enc.memoryBarrier();
            try muse_k.encodeFwhtI8PcF16(&enc, metal.BufferSlice.whole(&f16_mid), metal.BufferSlice.whole(&got_i8), metal.BufferSlice.whole(&got_sc), m_test, ff_t, muse.config.HINT8_SEED);
            enc.end();
            _ = try cb.commitAndWait(null, "muse_22_swiglu_f16");

            const r_i8 = try ref_i8.asSliceConst(i8);
            const g_i8 = try got_i8.asSliceConst(i8);
            const r_sc = try ref_sc.asSliceConst(f32);
            const g_sc = try got_sc.asSliceConst(f32);
            var sum_sq_err: f64 = 0.0;
            var sum_sq_ref: f64 = 0.0;
            var max_i8_diff: i32 = 0;
            for (0..m_test) |r| {
                for (0..ff_t) |c| {
                    const idx = r * ff_t + c;
                    const rv = @as(f64, @floatFromInt(r_i8[idx])) * @as(f64, r_sc[r]);
                    const gv = @as(f64, @floatFromInt(g_i8[idx])) * @as(f64, g_sc[r]);
                    const diff = rv - gv;
                    sum_sq_err += diff * diff;
                    sum_sq_ref += rv * rv;
                    const idiff = @as(i32, @intCast(@abs(@as(i32, r_i8[idx]) - @as(i32, g_i8[idx]))));
                    if (idiff > max_i8_diff) max_i8_diff = idiff;
                }
            }
            const rel_rms = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
            if (!(rel_rms < 5e-3 and max_i8_diff <= 1)) {
                std.debug.print("\n[MUSE-23 FAIL SWIGLU M={d}] rel_rms={e} max_i8_diff={d} r_sc0={d} g_sc0={d}\n", .{ m_test, rel_rms, max_i8_diff, r_sc[0], g_sc[0] });
            }
            try testing.expect(rel_rms < 5e-3);
            try testing.expect(max_i8_diff <= 1);
        }

        // 2. Parity: Dual-FP16 + W8A8 LM-Head (Argmax 32x64/64x64 + Creative Tile-Skip Top-K) across M in {1, 4, 8, 16, 20, 40}!
        {
            const d_t: usize = 512;
            const v_t: usize = 4096 + 19; // non-multiple of 32 & 64 to exercise boundary masking!
            const max_m: usize = 40;
            const top_k_t: usize = 32;
            const mult: f32 = 0.196116;
            const sc_val: f32 = 20.0;
            const inv_temp: f32 = 1.0;

            var x_f32 = try device.allocShared(max_m * d_t * @sizeOf(f32));
            defer x_f32.deinit();
            var x_dual = try device.allocShared(16 * d_t * @sizeOf(f16));
            defer x_dual.deinit();
            var x_i8 = try device.allocShared(64 * d_t);
            defer x_i8.deinit();
            var x_sc = try device.allocShared(64 * @sizeOf(f32));
            defer x_sc.deinit();
            var w_i8 = try device.allocShared(v_t * d_t);
            defer w_i8.deinit();
            var w_sc = try device.allocShared(v_t * @sizeOf(f32));
            defer w_sc.deinit();
            var logits_ref = try device.allocShared(max_m * v_t * @sizeOf(f32));
            defer logits_ref.deinit();
            var logits_got = try device.allocShared(max_m * v_t * @sizeOf(f32));
            defer logits_got.deinit();
            var part_v = try device.allocPrivate(max_m * ((v_t + 31) / 32) * @sizeOf(f32));
            defer part_v.deinit();
            var part_i = try device.allocPrivate(max_m * ((v_t + 31) / 32) * @sizeOf(u32));
            defer part_i.deinit();
            var out_tok = try device.allocShared(max_m * @sizeOf(u32));
            defer out_tok.deinit();
            var out_ids = try device.allocShared(max_m * top_k_t * @sizeOf(u32));
            defer out_ids.deinit();
            var out_vals = try device.allocShared(max_m * top_k_t * @sizeOf(f32));
            defer out_vals.deinit();
            var out_flags = try device.allocShared(max_m * @sizeOf(u32));
            defer out_flags.deinit();
            var out_se = try device.allocShared(max_m * @sizeOf(f32));
            defer out_se.deinit();

            var prng = std.Random.DefaultPrng.init(0x22_0002);
            const rng = prng.random();
            for (try x_f32.asSliceMut(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
            for (try w_i8.asSliceMut(i8)) |*v| v.* = @intCast(rng.intRangeAtMost(i32, -100, 100));
            for (try w_sc.asSliceMut(f32)) |*v| v.* = 0.005 + 0.015 * rng.float(f32);

            const cpu_logits = try allocator.alloc(f32, max_m * v_t);
            defer allocator.free(cpu_logits);

            inline for ([_]usize{ 1, 4, 8, 16, 20, 40 }) |m_t| {
                const is_dual = (m_t <= 8);
                {
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var enc = try cb.beginComputeEncoder();
                    if (is_dual) {
                        try int8_k.encodePackDualFp16(&enc, metal.BufferSlice.whole(&x_f32), metal.BufferSlice.whole(&x_dual), m_t, d_t);
                        enc.memoryBarrier();
                        try int8_k.encodeMatmulI8DualFp16Pc(&enc, metal.BufferSlice.whole(&x_dual), metal.BufferSlice.whole(&w_i8), metal.BufferSlice.whole(&w_sc), null, metal.BufferSlice.whole(&logits_ref), m_t, v_t, d_t);
                        enc.memoryBarrier();
                        try muse_k.encodeLmHeadArgmaxDualFp16(&enc, metal.BufferSlice.whole(&x_dual), metal.BufferSlice.whole(&w_i8), metal.BufferSlice.whole(&w_sc), metal.BufferSlice.whole(&part_v), metal.BufferSlice.whole(&part_i), metal.BufferSlice.whole(&out_tok), m_t, v_t, d_t);
                        enc.memoryBarrier();
                        try muse_k.encodeLmHeadTopKStatsDualFp16(&enc, metal.BufferSlice.whole(&x_dual), metal.BufferSlice.whole(&w_i8), metal.BufferSlice.whole(&w_sc), metal.BufferSlice.whole(&logits_got), metal.BufferSlice.whole(&part_v), metal.BufferSlice.whole(&part_i), metal.BufferSlice.whole(&out_ids), metal.BufferSlice.whole(&out_vals), metal.BufferSlice.whole(&out_flags), metal.BufferSlice.whole(&out_se), m_t, v_t, d_t, top_k_t, inv_temp, mult, sc_val);
                    } else {
                        const xf = try x_f32.asSliceConst(f32);
                        const xi = try x_i8.asSliceMut(i8);
                        const xs = try x_sc.asSliceMut(f32);
                        for (0..m_t) |r| {
                            var am: f32 = 0.0;
                            for (0..d_t) |c| am = @max(am, @abs(xf[r * d_t + c]));
                            xs[r] = am / 127.0;
                            const inv = if (am > 0.0) 127.0 / am else 0.0;
                            for (0..d_t) |c| {
                                const q = std.math.clamp(@round(xf[r * d_t + c] * inv), -127.0, 127.0);
                                xi[r * d_t + c] = @intFromFloat(q);
                            }
                        }
                        try int8_k.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_i8), metal.BufferSlice.whole(&w_sc), null, metal.BufferSlice.whole(&logits_ref), m_t, v_t, d_t);
                        enc.memoryBarrier();
                        try muse_k.encodeLmHeadArgmaxSplitK(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_i8), metal.BufferSlice.whole(&w_sc), metal.BufferSlice.whole(&part_v), metal.BufferSlice.whole(&part_i), metal.BufferSlice.whole(&out_tok), m_t, v_t, d_t);
                        enc.memoryBarrier();
                        try muse_k.encodeLmHeadTopKStatsW8A8(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_i8), metal.BufferSlice.whole(&w_sc), metal.BufferSlice.whole(&logits_got), metal.BufferSlice.whole(&part_v), metal.BufferSlice.whole(&part_i), metal.BufferSlice.whole(&out_ids), metal.BufferSlice.whole(&out_vals), metal.BufferSlice.whole(&out_flags), metal.BufferSlice.whole(&out_se), m_t, v_t, d_t, top_k_t, inv_temp, mult, sc_val);
                    }
                    enc.end();
                    _ = try cb.commitAndWait(null, "muse_22_lm_head");
                }

                const lref = try logits_ref.asSliceConst(f32);
                const lgot = try logits_got.asSliceConst(f32);
                const toks = try out_tok.asSliceConst(u32);
                const tids = try out_ids.asSliceConst(u32);
                const tvals = try out_vals.asSliceConst(f32);
                const tfl = try out_flags.asSliceConst(u32);
                const tse = try out_se.asSliceConst(f32);

                if (is_dual) {
                    const xf = try x_f32.asSliceConst(f32);
                    const wi = try w_i8.asSliceConst(i8);
                    const ws = try w_sc.asSliceConst(f32);
                    var sq_err: f64 = 0.0;
                    var sq_ref: f64 = 0.0;
                    for (0..m_t) |r| {
                        for (0..v_t) |n_i| {
                            var acc: f64 = 0.0;
                            for (0..d_t) |k_i| acc += @as(f64, xf[r * d_t + k_i]) * @as(f64, @floatFromInt(wi[n_i * d_t + k_i]));
                            const exact = acc * @as(f64, ws[n_i]);
                            const d = exact - @as(f64, lref[r * v_t + n_i]);
                            sq_err += d * d;
                            sq_ref += exact * exact;
                        }
                    }
                    const dr = @sqrt(sq_err / @max(sq_ref, 1e-12));
                    if (!(dr < 1e-5)) {
                        std.debug.print("\n[MUSE-23 FAIL DUALFP16 M={d}] rel_rms={e}\n", .{ m_t, dr });
                    }
                    try testing.expect(dr < 1e-5);
                }

                for (0..m_t) |r| {
                    try testing.expectEqual(@as(u32, 0), tfl[r]);
                    var best_v: f32 = -std.math.inf(f32);
                    var best_i: u32 = 0;
                    for (0..v_t) |n_i| {
                        const raw = lref[r * v_t + n_i];
                        if (raw > best_v) {
                            best_v = raw;
                            best_i = @intCast(n_i);
                        }
                        const post = muse.session.applyMuseLogitPostF32(raw, mult, sc_val);
                        cpu_logits[r * v_t + n_i] = post;
                        if (!(@abs(post - lgot[r * v_t + n_i]) < 1e-4)) {
                            std.debug.print("\n[MUSE-23 FAIL LOGIT M={d} r={d} n={d}] post={d} got={d} raw={d}\n", .{ m_t, r, n_i, post, lgot[r * v_t + n_i], raw });
                        }
                        try testing.expect(@abs(post - lgot[r * v_t + n_i]) < 1e-4);
                    }
                    try testing.expectEqual(best_i, toks[r]);

                    var cpu_se: f64 = 0.0;
                    const max_post = muse.session.applyMuseLogitPostF32(best_v, mult, sc_val);
                    for (0..v_t) |n_i| {
                        cpu_se += @exp(@as(f64, cpu_logits[r * v_t + n_i] - max_post) * @as(f64, inv_temp));
                    }
                    const rel_se = @abs(@as(f64, tse[r]) - cpu_se) / @max(cpu_se, 1e-9);
                    if (!(rel_se < 1e-4)) {
                        std.debug.print("\n[MUSE-23 FAIL SUMEXP M={d} r={d}] gpu_se={d} cpu_se={d} rel={e}\n", .{ m_t, r, tse[r], cpu_se, rel_se });
                    }
                    try testing.expect(rel_se < 1e-4);

                    try testing.expectEqual(best_i, tids[r * top_k_t]);
                    for (0..top_k_t) |ki| {
                        const id = tids[r * top_k_t + ki];
                        try testing.expect(id < v_t);
                        try testing.expect(@abs(tvals[r * top_k_t + ki] - lgot[r * v_t + id]) < 1e-5);
                        if (ki > 0) try testing.expect(tvals[r * top_k_t + ki - 1] >= tvals[r * top_k_t + ki]);
                    }
                }
            }
        }

        // 2b. Parity: Dual-FP16 fused prep kernels (`post_norm_res_pre_norm_dualfp16` & `sdpa_reduce_gate_fwht_dualfp16`)
        //     against FP32 `post_norm_res_pre_norm_rot_f32` & `sdpa_reduce_gate_fwht_f32` (<1e-5 rel_rms!)
        {
            const m_d: usize = 5;
            const d_p: usize = 512;
            const n_heads_p: usize = 4;
            const hd_p: usize = 128;
            const n_sp_p: usize = 4;
            var res_ref = try device.allocShared(m_d * d_p * @sizeOf(f32));
            defer res_ref.deinit();
            var res_got = try device.allocShared(m_d * d_p * @sizeOf(f32));
            defer res_got.deinit();
            var br_b = try device.allocShared(m_d * d_p * @sizeOf(f32));
            defer br_b.deinit();
            var pw_b = try device.allocShared(d_p * @sizeOf(f32));
            defer pw_b.deinit();
            var nw_b = try device.allocShared(d_p * @sizeOf(f32));
            defer nw_b.deinit();
            var rot_ref = try device.allocShared(m_d * d_p * @sizeOf(f32));
            defer rot_ref.deinit();
            var dual_got = try device.allocShared(16 * d_p * @sizeOf(f16));
            defer dual_got.deinit();
            var po_b = try device.allocShared(m_d * n_heads_p * n_sp_p * hd_p * @sizeOf(f32));
            defer po_b.deinit();
            var pm_b = try device.allocShared(m_d * n_heads_p * n_sp_p * @sizeOf(f32));
            defer pm_b.deinit();
            var pl_b = try device.allocShared(m_d * n_heads_p * n_sp_p * @sizeOf(f32));
            defer pl_b.deinit();
            var gate_b = try device.allocShared(m_d * d_p * @sizeOf(f32));
            defer gate_b.deinit();
            var rgf_ref = try device.allocShared(m_d * d_p * @sizeOf(f32));
            defer rgf_ref.deinit();
            var rgf_dual = try device.allocShared(16 * d_p * @sizeOf(f16));
            defer rgf_dual.deinit();

            var prng_p = std.Random.DefaultPrng.init(0x22_5555);
            const rp = prng_p.random();
            for (try res_ref.asSliceMut(f32), try res_got.asSliceMut(f32)) |*a, *b| {
                const v = (rp.float(f32) - 0.5) * 3.0;
                a.* = v;
                b.* = v;
            }
            for (try br_b.asSliceMut(f32)) |*v| v.* = (rp.float(f32) - 0.5) * 2.0;
            for (try pw_b.asSliceMut(f32)) |*v| v.* = 0.5 + rp.float(f32);
            for (try nw_b.asSliceMut(f32)) |*v| v.* = 0.5 + rp.float(f32);
            for (try po_b.asSliceMut(f32)) |*v| v.* = (rp.float(f32) - 0.5) * 2.0;
            for (try pm_b.asSliceMut(f32)) |*v| v.* = (rp.float(f32) - 0.5) * 4.0;
            for (try pl_b.asSliceMut(f32)) |*v| v.* = 0.5 + rp.float(f32) * 2.0;
            for (try gate_b.asSliceMut(f32)) |*v| v.* = (rp.float(f32) - 0.5) * 3.0;

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try muse_k.encodePostNormResPreNormRotF32(&enc, metal.BufferSlice.whole(&res_ref), metal.BufferSlice.whole(&br_b), metal.BufferSlice.whole(&pw_b), metal.BufferSlice.whole(&nw_b), metal.BufferSlice.whole(&rot_ref), m_d, d_p, 1e-8, 1e-6, muse.config.HINT8_SEED);
            try muse_k.encodePostNormResPreNormDualFp16(&enc, metal.BufferSlice.whole(&res_got), metal.BufferSlice.whole(&br_b), metal.BufferSlice.whole(&pw_b), metal.BufferSlice.whole(&nw_b), metal.BufferSlice.whole(&dual_got), m_d, d_p, 1e-8, 1e-6, muse.config.HINT8_SEED);
            try muse_k.encodeSdpaReduceGateFwhtF32(&enc, metal.BufferSlice.whole(&po_b), metal.BufferSlice.whole(&pm_b), metal.BufferSlice.whole(&pl_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rgf_ref), m_d, n_heads_p, hd_p, n_sp_p, muse.config.HINT8_SEED);
            try muse_k.encodeSdpaReduceGateFwhtDualFp16(&enc, metal.BufferSlice.whole(&po_b), metal.BufferSlice.whole(&pm_b), metal.BufferSlice.whole(&pl_b), metal.BufferSlice.whole(&gate_b), metal.BufferSlice.whole(&rgf_dual), m_d, n_heads_p, hd_p, n_sp_p, muse.config.HINT8_SEED);
            enc.end();
            _ = try cb.commitAndWait(null, "muse_22_dualfp16_prep");

            const r1 = try res_ref.asSliceConst(f32);
            const r2 = try res_got.asSliceConst(f32);
            for (r1, r2) |a, b| try testing.expect(@abs(a - b) < 1e-6);

            const checkDual = struct {
                fn f(ref_s: []const f32, dual_s: []const f16, m_rows: usize, dim: usize) !void {
                    var se: f64 = 0.0;
                    var sr: f64 = 0.0;
                    for (0..m_rows) |r| {
                        for (0..dim) |c| {
                            const hi: f64 = @floatCast(dual_s[r * dim + c]);
                            const lo: f64 = @floatCast(dual_s[(m_rows + r) * dim + c]);
                            const rec = hi + lo * (1.0 / 2048.0);
                            const rv: f64 = ref_s[r * dim + c];
                            se += (rv - rec) * (rv - rec);
                            sr += rv * rv;
                        }
                    }
                    try testing.expect(@sqrt(se / @max(sr, 1e-12)) < 1e-5);
                }
            }.f;
            try checkDual(try rot_ref.asSliceConst(f32), try dual_got.asSliceConst(f16), m_d, d_p);
            try checkDual(try rgf_ref.asSliceConst(f32), try rgf_dual.asSliceConst(f16), m_d, d_p);
        }

        // 3. M5 Max Microbenchmarks on Real Muse-Glimmer-1.5-30B Shapes!
        {
            const d_real: usize = 6656;
            const ff_real: usize = 19968;
            const v_real: usize = 202048;

            var x_i8 = try device.allocPrivate(4096 * ff_real);
            defer x_i8.deinit();
            var x_sc = try device.allocPrivate(4096 * @sizeOf(f32));
            defer x_sc.deinit();
            var w_gu = try device.allocPrivate(2 * ff_real * d_real);
            defer w_gu.deinit();
            var s_gu = try device.allocPrivate(2 * ff_real * @sizeOf(f32));
            defer s_gu.deinit();
            var g_buf = try device.allocPrivate(4096 * ff_real * @sizeOf(f32));
            defer g_buf.deinit();
            var u_buf = try device.allocPrivate(4096 * ff_real * @sizeOf(f32));
            defer u_buf.deinit();
            var out_i8 = try device.allocPrivate(4096 * ff_real);
            defer out_i8.deinit();
            var out_sc = try device.allocPrivate(4096 * @sizeOf(f32));
            defer out_sc.deinit();
            var x_dual = try device.allocPrivate(16 * ff_real * @sizeOf(f16));
            defer x_dual.deinit();
            var pamax = try device.allocPrivate(64 * (ff_real / 256) * @sizeOf(f32));
            defer pamax.deinit();

            inline for ([_]usize{ 64, 96, 128 }) |m_b| {
                var w_dn = try device.allocPrivate(d_real * ff_real);
                defer w_dn.deinit();
                var s_dn = try device.allocPrivate(d_real * @sizeOf(f32));
                defer s_dn.deinit();
                var y_dn = try device.allocPrivate(128 * d_real * @sizeOf(f32));
                defer y_dn.deinit();

                var t_gu_sw: [5]f64 = undefined;
                var t_gu_128: [5]f64 = undefined;
                var t_dn_cur: [5]f64 = undefined;
                var t_dn_128: [5]f64 = undefined;
                for (0..7) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..4) |_| {
                            try muse_k.encodeMatmulI8W8A8PcSwiglu64x128F16Out(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&s_gu), metal.BufferSlice.whole(&g_buf), m_b, ff_real, d_real, 0, ff_real);
                            enc.memoryBarrier();
                            try muse_k.encodeFwhtI8PcF16(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), m_b, ff_real, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_23_gu_sw");
                    }
                    const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 4000.0;

                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..4) |_| {
                            try muse_k.encodeMatmulI8W8A8PcPrefillStacked4128x128Sg8(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&s_gu), metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), null, null, m_b, d_real, 2, .{ ff_real, ff_real, 0, 0 }, .{ 0, ff_real, 0, 0 }, false);
                            enc.memoryBarrier();
                            try muse_k.encodeSiluMulFwhtI8Pc(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), m_b, ff_real, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_23_gu_128");
                    }
                    const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 4000.0;

                    const t2 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..4) |_| {
                            if (m_b <= 64) {
                                try muse_k.encodeMatmulI8W8A8PcNarrowFast(&enc, metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), metal.BufferSlice.whole(&w_dn), metal.BufferSlice.whole(&s_dn), null, metal.BufferSlice.whole(&y_dn), m_b, d_real, ff_real);
                            } else {
                                try int8_k.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), metal.BufferSlice.whole(&w_dn), metal.BufferSlice.whole(&s_dn), null, metal.BufferSlice.whole(&y_dn), m_b, d_real, ff_real);
                            }
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_23_dn_cur");
                    }
                    const d2 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t2)) / 4000.0;

                    const t3 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..4) |_| {
                            try muse_k.encodeMatmulI8W8A8PcPrefill128x128Sg8(&enc, metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), metal.BufferSlice.whole(&w_dn), metal.BufferSlice.whole(&s_dn), null, metal.BufferSlice.whole(&y_dn), m_b, d_real, ff_real);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_23_dn_128");
                    }
                    const d3 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t3)) / 4000.0;

                    if (it >= 2) {
                        t_gu_sw[it - 2] = d0;
                        t_gu_128[it - 2] = d1;
                        t_dn_cur[it - 2] = d2;
                        t_dn_128[it - 2] = d3;
                    }
                }
                const mg_sw = median5(&t_gu_sw);
                const mg_128 = median5(&t_gu_128);
                const md_cur = median5(&t_dn_cur);
                const md_128 = median5(&t_dn_128);
                std.debug.print(
                    "\n[MUSE-23 BATCH MLP M={d}] gu_swiglu64={d:.0}us gu_128x128={d:.0}us | dn_cur={d:.0}us dn_128x128={d:.0}us | 52L cur={d:.2}ms 128={d:.2}ms",
                    .{ m_b, mg_sw, mg_128, md_cur, md_128, (mg_sw + md_cur) * 52.0 / 1000.0, (mg_128 + md_128) * 52.0 / 1000.0 },
                );
            }

            inline for ([_]usize{ 2048, 4096 }) |m_p| {
                var t_old: [5]f64 = undefined;
                var t_new: [5]f64 = undefined;
                for (0..7) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try int8_k.encodeMatmulI8W8A8PcStacked4(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&s_gu), metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), null, null, m_p, d_real, 2, .{ ff_real, ff_real, 0, 0 }, .{ 0, ff_real, 0, 0 }, false);
                        enc.memoryBarrier();
                        try muse_k.encodeSiluMulFwhtI8Pc(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), m_p, ff_real, muse.config.HINT8_SEED);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_prefill_old");
                    }
                    const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;

                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        try muse_k.encodeMatmulI8W8A8PcSwiglu64x128F16Out(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&s_gu), metal.BufferSlice.whole(&g_buf), m_p, ff_real, d_real, 0, ff_real);
                        enc.memoryBarrier();
                        try muse_k.encodeFwhtI8PcF16(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), m_p, ff_real, muse.config.HINT8_SEED);
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_prefill_new");
                    }
                    const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 1e6;
                    if (it >= 2) {
                        t_old[it - 2] = d0;
                        t_new[it - 2] = d1;
                    }
                }
                const mo = median5(&t_old);
                const mn = median5(&t_new);
                const flops = 2.0 * @as(f64, @floatFromInt(m_p)) * @as(f64, @floatFromInt(2 * ff_real)) * @as(f64, @floatFromInt(d_real));
                std.debug.print(
                    "\n[MUSE-23 PREFILL MLP_GU M={d}] fp32_st4={d:.2}ms ({d:.1} TOPS) -> swiglu_f16={d:.2}ms ({d:.1} TOPS, {d:.2}x, 52L save={d:.1}ms)",
                    .{ m_p, mo, flops / (mo * 1e9), mn, flops / (mn * 1e9), mo / mn, (mo - mn) * 52.0 },
                );
            }

            inline for ([_]usize{ 2, 4, 8 }) |m_v| {
                var t_w8: [5]f64 = undefined;
                var t_df: [5]f64 = undefined;
                for (0..7) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..4) |_| {
                            try muse_k.encodeMatmulI8W8A8PcNarrowStacked4Fast(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&s_gu), metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), null, null, m_v, d_real, 2, .{ ff_real, ff_real, 0, 0 }, .{ 0, ff_real, 0, 0 }, false);
                            enc.memoryBarrier();
                            try int8_k.encodeSiluMulFwhtI8PcSplit(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&pamax), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), m_v, ff_real, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_v_w8");
                    }
                    const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 4000.0;

                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..4) |_| {
                            try int8_k.encodeMatmulI8DualFp16PcStacked4(&enc, metal.BufferSlice.whole(&x_dual), metal.BufferSlice.whole(&w_gu), metal.BufferSlice.whole(&s_gu), metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), null, null, m_v, d_real, 2, .{ ff_real, ff_real, 0, 0 }, .{ 0, ff_real, 0, 0 }, false);
                            enc.memoryBarrier();
                            try int8_k.encodeSiluMulRotateHint8DualFp16(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), metal.BufferSlice.whole(&x_dual), m_v, ff_real, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_v_df");
                    }
                    const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 4000.0;
                    if (it >= 2) {
                        t_w8[it - 2] = d0;
                        t_df[it - 2] = d1;
                    }
                }
                const mw = median5(&t_w8);
                const md = median5(&t_df);
                std.debug.print(
                    "\n[MUSE-23 MLP_GU+SILU M={d}] w8a8_2pass={d:.0}us -> dualfp16_1pass={d:.0}us ({d:.2}x, 52L save={d:.2}ms)",
                    .{ m_v, mw, md, mw / md, (mw - md) * 52.0 / 1000.0 },
                );
            }

            {
                var t_sp: [5]f64 = undefined;
                var t_1p: [5]f64 = undefined;
                for (0..7) |it| {
                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..8) |_| {
                            try int8_k.encodeSiluMulFwhtI8PcSplit(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&pamax), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), 16, ff_real, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_silu_split");
                    }
                    const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 8000.0;
                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cb = try device.beginCommandBuffer();
                        defer cb.deinit();
                        var enc = try cb.beginComputeEncoder();
                        for (0..8) |_| {
                            try muse_k.encodeSiluMulFwhtI8Pc(&enc, metal.BufferSlice.whole(&g_buf), metal.BufferSlice.whole(&u_buf), metal.BufferSlice.whole(&out_i8), metal.BufferSlice.whole(&out_sc), 16, ff_real, muse.config.HINT8_SEED);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cb.commitAndWait(null, "muse_22_silu_1p");
                    }
                    const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 8000.0;
                    if (it >= 2) {
                        t_sp[it - 2] = d0;
                        t_1p[it - 2] = d1;
                    }
                }
                std.debug.print(
                    "\n[MUSE-23 SILU+FWHT M=16] split={d:.1}us -> single_pass={d:.1}us (52L delta={d:.2}ms)",
                    .{ median5(&t_sp), median5(&t_1p), (median5(&t_sp) - median5(&t_1p)) * 52.0 / 1000.0 },
                );
            }

            // Populate realistic non-zero scales & inputs for Creative LM-head so Top-K doesn't bail on uniform zeros
            {
                var x_i8_s = try device.allocShared(64 * d_real);
                defer x_i8_s.deinit();
                var x_sc_s = try device.allocShared(64 * @sizeOf(f32));
                defer x_sc_s.deinit();
                var x_dual_s = try device.allocShared(16 * d_real * @sizeOf(f16));
                defer x_dual_s.deinit();
                var w_lm = try device.allocPrivate(v_real * d_real);
                defer w_lm.deinit();
                var s_lm = try device.allocShared(v_real * @sizeOf(f32));
                defer s_lm.deinit();
                var prng_lm = std.Random.DefaultPrng.init(0x22_9999);
                const rng_lm = prng_lm.random();
                for (try x_i8_s.asSliceMut(i8)) |*v| v.* = @intCast(rng_lm.intRangeAtMost(i32, -80, 80));
                for (try x_sc_s.asSliceMut(f32)) |*v| v.* = 0.01 + 0.01 * rng_lm.float(f32);
                for (try x_dual_s.asSliceMut(f16)) |*v| v.* = @floatCast((rng_lm.float(f32) - 0.5) * 1.5);
                for (try s_lm.asSliceMut(f32)) |*v| v.* = 0.005 + 0.02 * rng_lm.float(f32);
                // Seed w_lm with non-zero bytes via a tiny shared upload copy (first 4 MB repeated -> realistic spread)
                {
                    var w_seed = try device.allocShared(4096 * d_real);
                    defer w_seed.deinit();
                    for (try w_seed.asSliceMut(i8)) |*v| v.* = @intCast(rng_lm.intRangeAtMost(i32, -90, 90));
                    var cb = try device.beginCommandBuffer();
                    defer cb.deinit();
                    var blit = try cb.beginBlitEncoder();
                    const chunk_b: u64 = 4096 * d_real;
                    const total_b: u64 = v_real * d_real;
                    var off_b: u64 = 0;
                    while (off_b < total_b) : (off_b += chunk_b) {
                        const sz = @min(chunk_b, total_b - off_b);
                        try blit.copy(&w_seed, 0, &w_lm, off_b, sz);
                    }
                    blit.end();
                    _ = try cb.commitAndWait(null, "muse_22_seed_wlm");
                }
                var lg = try device.allocShared(64 * v_real * @sizeOf(f32));
                defer lg.deinit();
                var pv = try device.allocPrivate(64 * ((v_real + 31) / 32) * @sizeOf(f32));
                defer pv.deinit();
                var pi = try device.allocPrivate(64 * ((v_real + 31) / 32) * @sizeOf(u32));
                defer pi.deinit();
                var p_ids = try device.allocPrivate(64 * 32 * 64 * @sizeOf(u32));
                defer p_ids.deinit();
                var p_vals = try device.allocPrivate(64 * 32 * 64 * @sizeOf(f32));
                defer p_vals.deinit();
                var p_fl = try device.allocPrivate(64 * 32 * @sizeOf(u32));
                defer p_fl.deinit();
                var p_mx = try device.allocPrivate(64 * 32 * @sizeOf(f32));
                defer p_mx.deinit();
                var p_se = try device.allocPrivate(64 * 32 * @sizeOf(f32));
                defer p_se.deinit();
                var o_ids = try device.allocShared(64 * 64 * @sizeOf(u32));
                defer o_ids.deinit();
                var o_vals = try device.allocShared(64 * 64 * @sizeOf(f32));
                defer o_vals.deinit();
                var o_fl = try device.allocShared(64 * @sizeOf(u32));
                defer o_fl.deinit();
                var o_se = try device.allocShared(64 * @sizeOf(f32));
                defer o_se.deinit();
                var o_arg = try device.allocShared(64 * @sizeOf(u32));
                defer o_arg.deinit();

                inline for ([_]usize{ 1, 8, 16, 32, 64 }) |m_ag| {
                    var t_ag: [5]f64 = undefined;
                    for (0..7) |it| {
                        const ta = metal.profiler.hostTimeNs();
                        {
                            var cb = try device.beginCommandBuffer();
                            defer cb.deinit();
                            var enc = try cb.beginComputeEncoder();
                            if (m_ag <= 8) {
                                try muse_k.encodeLmHeadArgmaxDualFp16(&enc, metal.BufferSlice.whole(&x_dual_s), metal.BufferSlice.whole(&w_lm), metal.BufferSlice.whole(&s_lm), metal.BufferSlice.whole(&pv), metal.BufferSlice.whole(&pi), metal.BufferSlice.whole(&o_arg), m_ag, v_real, d_real);
                            } else {
                                try muse_k.encodeLmHeadArgmaxSplitK(&enc, metal.BufferSlice.whole(&x_i8_s), metal.BufferSlice.whole(&x_sc_s), metal.BufferSlice.whole(&w_lm), metal.BufferSlice.whole(&s_lm), metal.BufferSlice.whole(&pv), metal.BufferSlice.whole(&pi), metal.BufferSlice.whole(&o_arg), m_ag, v_real, d_real);
                            }
                            enc.end();
                            _ = try cb.commitAndWait(null, "muse_22_lm_argmax");
                        }
                        const da = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - ta)) / 1e6;
                        if (it >= 2) t_ag[it - 2] = da;
                    }
                    const ma = median5(&t_ag);
                    std.debug.print(
                        "\n[MUSE-23 GREEDY LM_HEAD M={d}] {s}={d:.2}ms ({d:.0} GB/s)",
                        .{ m_ag, if (m_ag <= 8) "dualfp16_16x32" else if (m_ag <= 16) "w8a8_16x32" else "w8a8_64col_0sram", ma, (@as(f64, @floatFromInt(v_real * d_real)) / 1e9) / (ma / 1e3) },
                    );
                }

                inline for ([_]usize{ 1, 8, 16, 64 }) |m_lm| {
                    var t_old: [5]f64 = undefined;
                    var t_new: [5]f64 = undefined;
                    for (0..7) |it| {
                        const t0 = metal.profiler.hostTimeNs();
                        {
                            var cb = try device.beginCommandBuffer();
                            defer cb.deinit();
                            var enc = try cb.beginComputeEncoder();
                            try muse_k.encodeMatmulI8W8A8PcNarrowFast(&enc, metal.BufferSlice.whole(&x_i8_s), metal.BufferSlice.whole(&x_sc_s), metal.BufferSlice.whole(&w_lm), metal.BufferSlice.whole(&s_lm), null, metal.BufferSlice.whole(&lg), m_lm, v_real, d_real);
                            enc.memoryBarrier();
                            try muse_k.encodeTopkSplitVStatsF32WithPost(&enc, metal.BufferSlice.whole(&lg), metal.BufferSlice.whole(&p_ids), metal.BufferSlice.whole(&p_vals), metal.BufferSlice.whole(&p_fl), metal.BufferSlice.whole(&p_mx), metal.BufferSlice.whole(&p_se), metal.BufferSlice.whole(&o_ids), metal.BufferSlice.whole(&o_vals), metal.BufferSlice.whole(&o_fl), metal.BufferSlice.whole(&o_se), m_lm, v_real, 64, 1.0, 0.196116, 20.0);
                            enc.end();
                            _ = try cb.commitAndWait(null, "muse_22_lm_old");
                        }
                        const d0 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t0)) / 1e6;

                        const t1 = metal.profiler.hostTimeNs();
                        {
                            var cb = try device.beginCommandBuffer();
                            defer cb.deinit();
                            var enc = try cb.beginComputeEncoder();
                            if (m_lm <= 8) {
                                try muse_k.encodeLmHeadTopKStatsDualFp16(&enc, metal.BufferSlice.whole(&x_dual_s), metal.BufferSlice.whole(&w_lm), metal.BufferSlice.whole(&s_lm), metal.BufferSlice.whole(&lg), metal.BufferSlice.whole(&pv), metal.BufferSlice.whole(&pi), metal.BufferSlice.whole(&o_ids), metal.BufferSlice.whole(&o_vals), metal.BufferSlice.whole(&o_fl), metal.BufferSlice.whole(&o_se), m_lm, v_real, d_real, 64, 1.0, 0.196116, 20.0);
                            } else {
                                try muse_k.encodeLmHeadTopKStatsW8A8(&enc, metal.BufferSlice.whole(&x_i8_s), metal.BufferSlice.whole(&x_sc_s), metal.BufferSlice.whole(&w_lm), metal.BufferSlice.whole(&s_lm), metal.BufferSlice.whole(&lg), metal.BufferSlice.whole(&pv), metal.BufferSlice.whole(&pi), metal.BufferSlice.whole(&o_ids), metal.BufferSlice.whole(&o_vals), metal.BufferSlice.whole(&o_fl), metal.BufferSlice.whole(&o_se), m_lm, v_real, d_real, 64, 1.0, 0.196116, 20.0);
                            }
                            enc.end();
                            _ = try cb.commitAndWait(null, "muse_22_lm_new");
                        }
                        const d1 = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() - t1)) / 1e6;
                        if (it >= 2) {
                            t_old[it - 2] = d0;
                            t_new[it - 2] = d1;
                        }
                    }
                    const mo = median5(&t_old);
                    const mn = median5(&t_new);
                    const fl0 = (try o_fl.asSliceConst(u32))[0];
                    std.debug.print(
                        "\n[MUSE-23 CREATIVE LM_HEAD M={d}] old_splitv={d:.2}ms -> fused_tileskip={d:.2}ms ({d:.2}x, save={d:.2}ms, fl={d})",
                        .{ m_lm, mo, mn, mo / mn, mo - mn, fl0 },
                    );
                }
            }
            std.debug.print("\n", .{});
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "muse: Wave 3 greedy & creative exact prefix hits after Speculative Channel-Header Prefill and EMA-aware batch draft budget" {
    const alloc = testing.allocator;
    const io = testing.io;

    // 1. EMA-aware batch draft budget & geometric cost-model check
    {
        const wants = [_]usize{ 15, 15, 15, 15, 15, 15, 15, 15 };
        var out: [8]usize = undefined;

        // 1a. Normal EMA (~3.5, and uneven 3.0..5.0) at B=8 stays <= 64 total rows AND k <= 7 (DFlash-2 b=8!)
        const normal_w = [_]f32{ 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5 };
        serve.muse_backend.allocateMuseBatchDraftBudget(&wants, &normal_w, serve.muse_backend.MAX_BATCH_VERIFY_ROWS - 8, &out);
        var sum_norm: usize = 0;
        for (out) |v| {
            sum_norm += v;
            try testing.expect(v <= 7);
        }
        try testing.expect(8 + sum_norm <= serve.muse_backend.BATCH_VERIFY_SOFT_ROW_BUDGET);
        try testing.expectEqual(@as(usize, 56), sum_norm);

        const uneven_norm_w = [_]f32{ 3.0, 3.5, 4.0, 5.0, 3.2, 3.8, 3.1, 4.5 };
        serve.muse_backend.allocateMuseBatchDraftBudget(&wants, &uneven_norm_w, serve.muse_backend.MAX_BATCH_VERIFY_ROWS - 8, &out);
        var sum_uneven: usize = 0;
        for (out) |v| {
            sum_uneven += v;
            try testing.expect(v <= 7);
        }
        try testing.expect(8 + sum_uneven <= serve.muse_backend.BATCH_VERIFY_SOFT_ROW_BUDGET);

        // 1b. High EMA (~10.0 >= 6.0) at B=8 expands > 64 up to MAX_BATCH_VERIFY_ROWS=128
        const high_w = [_]f32{ 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
        serve.muse_backend.allocateMuseBatchDraftBudget(&wants, &high_w, serve.muse_backend.MAX_BATCH_VERIFY_ROWS - 8, &out);
        var sum_high: usize = 0;
        for (out) |v| {
            sum_high += v;
            try testing.expectEqual(@as(usize, 15), v);
        }
        try testing.expect(8 + sum_high > serve.muse_backend.BATCH_VERIFY_SOFT_ROW_BUDGET);
        try testing.expectEqual(@as(usize, 128), 8 + sum_high);

        // 1c. B=4 at normal EMA stays in 1 BM=64 tile with full K=15
        const wants4 = [_]usize{ 15, 15, 15, 15 };
        const norm4 = [_]f32{ 3.5, 3.5, 3.5, 3.5 };
        var out4: [4]usize = undefined;
        serve.muse_backend.allocateMuseBatchDraftBudget(&wants4, &norm4, serve.muse_backend.MAX_BATCH_VERIFY_ROWS - 4, &out4);
        for (out4) |v| try testing.expectEqual(@as(usize, 15), v);

        // 1d. Cost-model check using measured M5 Max step latencies (T(64)~97ms vs T(128)~125ms):
        //     E[tok/step] = 1 + mu * (1 - p^k), p = mu / (1 + mu)
        const rate = struct {
            fn eval(mu: f64, k: usize, step_ms: f64) f64 {
                const p = mu / (1.0 + mu);
                const e_acc = mu * (1.0 - std.math.pow(f64, p, @as(f64, @floatFromInt(k))));
                return (1.0 + e_acc) / step_ms;
            }
        }.eval;
        try testing.expect(rate(3.5, 7, 97.0) > rate(3.5, 15, 125.0));
        try testing.expect(rate(10.0, 15, 125.0) > rate(10.0, 7, 97.0));

        // 1e. Verify extractArgmaxFromTopKStatsRow handles clean, overflow (stale ids), and non-finite rows
        const stale_ids = [_]u32{ 99, 1, 2, 3 };
        const fake_logits = [_]f32{ -1.0, 0.25, 3.5, 1.2, -0.5 };
        try testing.expectEqual(@as(?u32, 99), serve.muse_backend.extractArgmaxFromTopKStatsRow(&stale_ids, 0, &fake_logits, fake_logits.len));
        try testing.expectEqual(@as(?u32, 2), serve.muse_backend.extractArgmaxFromTopKStatsRow(&stale_ids, 2, &fake_logits, fake_logits.len));
        try testing.expectEqual(@as(?u32, null), serve.muse_backend.extractArgmaxFromTopKStatsRow(&stale_ids, 1, &fake_logits, fake_logits.len));
        try testing.expectEqual(@as(?u32, null), serve.muse_backend.extractArgmaxFromTopKStatsRow(&stale_ids, 3, &fake_logits, fake_logits.len));
    }

    // 2. Greedy & Creative exact prefix hits after Speculative Channel-Header Prefill
    var cfg = try makeTinyMuseConfig(alloc, false);
    defer cfg.deinit();

    var host = try muse.MuseHostWeights.initSynthetic(alloc, cfg, 0x5EED_3A7E);
    defer host.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try muse.rfrt_io.writeHostWeightsToRfrt(alloc, tmp.dir, io, "tiny_muse_wave3_exact.rfrt", &host);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var gpu_w = try muse.MuseMetalWeights.uploadFromHost(alloc, &device, &host);
        defer gpu_w.deinit();
        var muse_k = try muse.MuseKernelLib.init(&device);
        defer muse_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        var sess = try muse.MuseMetalSession.init(alloc, &device, &muse_k, &int8_k, &gpu_w, .{
            .max_seq = 256,
            .max_prefill_chunk = 128,
            .max_verify_tokens = 32,
            .kv_format = .i8,
        });
        defer sess.deinit();

        var engine = try serve.muse_backend.MuseServeEngine.create(
            alloc,
            &device,
            tmp.dir,
            io,
            "tiny_muse_wave3_exact.rfrt",
            .{
                .max_context_tokens = 256,
                .prefill_chunk = 64,
                .kv_precision = .i8,
                .draft_mode = .suffix,
            },
        );
        defer engine.destroy();

        const BurstCapture = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            first_burst_len: usize = 0,
            push_calls: usize = 0,

            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (self.push_calls == 0) self.first_burst_len = 1;
                self.push_calls += 1;
                try self.toks.append(self.alloc, tok);
            }
            fn pushBatch(ctx: *anyopaque, toks: []const u32, _: ?[]const refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (self.push_calls == 0) self.first_burst_len = toks.len;
                self.push_calls += 1;
                try self.toks.appendSlice(self.alloc, toks);
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stopping = std.atomic.Value(bool).init(false);

        // Prompt A (48 tokens >= 32 -> prefix-cacheable): compute greedy oracle first
        var p_greedy: [48]u32 = undefined;
        for (&p_greedy, 0..) |*t, i| t.* = @intCast((i * 5 + 7) % 90 + 1);
        p_greedy[45] = 100;
        p_greedy[46] = 101;
        p_greedy[47] = 102;

        sess.reset();
        var ref_g: [10]u32 = undefined;
        ref_g[0] = try sess.prefillChunkGreedy(&p_greedy);
        for (1..ref_g.len) |i| ref_g[i] = try sess.stepGreedy(ref_g[i - 1]);

        // Pre-confirm the 3-token channel header [ref_g[0], ref_g[1], ref_g[2]] so cold prefill
        // runs Speculative Channel-Header Prefill (`used_spec_hdr == true`) with full acceptance!
        engine.channel_header_cache.observeEmitted(&p_greedy, ref_g[0..3], cfg.vocab_size);
        engine.channel_header_cache.observeEmitted(&p_greedy, ref_g[0..3], cfg.vocab_size);

        // 2a. Cold greedy run with Speculative Channel-Header Prefill -> saves header_len >= 3!
        var cg1 = BurstCapture{ .alloc = alloc };
        defer cg1.toks.deinit(alloc);
        const og1 = try engine.runRequest(.{
            .prompt = &p_greedy,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cg1), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 0), og1.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, &ref_g, cg1.toks.items);
        const info_g = engine.exactPrefixSlotInfo(&p_greedy) orelse return error.TestUnexpectedResult;
        try testing.expect(info_g.header_len >= 3);
        try testing.expect(info_g.has_first_argmax);

        // 2b. Warm live exact greedy repeat -> cached=48/48, first burst emits header + first visible token (>= 4)!
        var cg2 = BurstCapture{ .alloc = alloc };
        defer cg2.toks.deinit(alloc);
        const og2 = try engine.runRequest(.{
            .prompt = &p_greedy,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cg2), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_greedy.len, og2.cached_prompt_tokens);
        try testing.expect(cg2.first_burst_len >= 4);
        try testing.expectEqualSlices(u32, &ref_g, cg2.toks.items);

        // 2c. Prompt B (48 tokens): cold CREATIVE run with Speculative Channel-Header Prefill
        //     (`prefillChunkVerifyTopKWithSumExp` -> has_first_logits=false, has_first_top64=true, header_top64 valid!)
        var p_creative: [48]u32 = undefined;
        for (&p_creative, 0..) |*t, i| t.* = @intCast((i * 11 + 13) % 90 + 1);
        p_creative[45] = 103;
        p_creative[46] = 104;
        p_creative[47] = 105;

        // Compute exact W8A8 argmax header for p_creative (so synthetic d=256 weights have no M=1 vs W8A8 near-tie)
        var ref_c_hdr: [4]u32 = undefined;
        {
            var probe_buf: [p_creative.len + 3]u32 = undefined;
            @memcpy(probe_buf[0..p_creative.len], &p_creative);
            sess.reset();
            ref_c_hdr[0] = try sess.prefillChunkGreedy(&p_creative);
            probe_buf[p_creative.len] = ref_c_hdr[0];
            sess.reset();
            ref_c_hdr[1] = (try sess.prefillChunkVerifyGreedy(probe_buf[0 .. p_creative.len + 1], 2))[1];
            probe_buf[p_creative.len + 1] = ref_c_hdr[1];
            sess.reset();
            ref_c_hdr[2] = (try sess.prefillChunkVerifyGreedy(probe_buf[0 .. p_creative.len + 2], 3))[2];
            probe_buf[p_creative.len + 2] = ref_c_hdr[2];
            sess.reset();
            ref_c_hdr[3] = (try sess.prefillChunkVerifyGreedy(probe_buf[0 .. p_creative.len + 3], 4))[3];
        }

        engine.channel_header_cache.observeEmitted(&p_creative, ref_c_hdr[0..3], cfg.vocab_size);
        engine.channel_header_cache.observeEmitted(&p_creative, ref_c_hdr[0..3], cfg.vocab_size);

        // Sharp stochastic temperature with top_p < 1.0 (fast_stoch_sumexp_req) concentrates mass
        // on the W8A8 top-1 token so all 3 speculative header tokens accept and replay deterministically
        const creative_samp = refract.generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 1e-5,
            .top_p = 0.9,
            .min_p = 0.0,
            .seed = 0,
        };
        var cc1 = BurstCapture{ .alloc = alloc };
        defer cc1.toks.deinit(alloc);
        const oc1 = try engine.runRequest(.{
            .prompt = &p_creative,
            .max_new_tokens = 10,
            .sampling = creative_samp,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cc1), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 0), oc1.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 10), cc1.toks.items.len);

        const info_c = engine.exactPrefixSlotInfo(&p_creative) orelse return error.TestUnexpectedResult;
        try testing.expect(!info_c.has_first_logits); // proved zero-extra-GPU-work TopK+SumExp path!
        try testing.expect(info_c.has_first_top64);
        try testing.expect(info_c.header_len >= 3);
        try testing.expectEqual(info_c.header_len, info_c.header_top64_valid_count);

        // 2d. Warm exact creative repeat -> cached=48/48 (NOT 47/48!), first burst emits header + visible token (>= 4)!
        var cc2 = BurstCapture{ .alloc = alloc };
        defer cc2.toks.deinit(alloc);
        const oc2 = try engine.runRequest(.{
            .prompt = &p_creative,
            .max_new_tokens = 10,
            .sampling = creative_samp,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cc2), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_creative.len, oc2.cached_prompt_tokens);
        try testing.expectEqual(info_c.header_len + 1, cc2.first_burst_len);
        try testing.expectEqualSlices(u32, &ref_c_hdr, cc2.toks.items[0..4]);
        try testing.expectEqual(@as(usize, 10), cc2.toks.items.len);

        // 2d-bis. High-entropy creative sampling (T=0.8, top_p=0.9, min_p=0.05) on flat synthetic logits
        //         genuinely spills past top-64 -> first_top64 is populated, top_k=16 matches exact=true (48/48),
        //         while spilling top_p/min_p cleanly falls back to non-exact (47/48)!
        var p_creative_hi: [48]u32 = undefined;
        for (&p_creative_hi, 0..) |*t, i| t.* = @intCast((i * 13 + 17) % 90 + 1);
        p_creative_hi[45] = 103;
        p_creative_hi[46] = 104;
        p_creative_hi[47] = 105;
        const creative_hi_samp = refract.generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 0.8,
            .top_p = 0.9,
            .min_p = 0.05,
            .seed = 0,
        };
        var chi1 = BurstCapture{ .alloc = alloc };
        defer chi1.toks.deinit(alloc);
        const ochi1 = try engine.runRequest(.{
            .prompt = &p_creative_hi,
            .max_new_tokens = 6,
            .sampling = creative_hi_samp,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&chi1), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 0), ochi1.cached_prompt_tokens);
        const info_chi = engine.exactPrefixSlotInfo(&p_creative_hi) orelse return error.TestUnexpectedResult;
        try testing.expect(!info_chi.has_first_logits);
        try testing.expect(info_chi.has_first_top64);

        // Top-K <= 64 at T=0.8 fits inside first_top64 -> exact hit (48/48)!
        var chi_tk = BurstCapture{ .alloc = alloc };
        defer chi_tk.toks.deinit(alloc);
        const ochi_tk = try engine.runRequest(.{
            .prompt = &p_creative_hi,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .stochastic, .temperature = 0.8, .top_k = 16, .top_p = 0.9, .min_p = 0.05, .seed = 0 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&chi_tk), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_creative_hi.len, ochi_tk.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 6), chi_tk.toks.items.len);

        // Flat synthetic logits at T=0.8, top_k=null spill past top-64 -> clean non-exact fallback (47/48)!
        var chi2 = BurstCapture{ .alloc = alloc };
        defer chi2.toks.deinit(alloc);
        const ochi2 = try engine.runRequest(.{
            .prompt = &p_creative_hi,
            .max_new_tokens = 6,
            .sampling = creative_hi_samp,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&chi2), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_creative_hi.len - 1, ochi2.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 6), chi2.toks.items.len);

        // 2e. Non-live exact greedy repeat of Prompt A (restored from snapshot after Prompt B displaced live KV!)
        var cg3 = BurstCapture{ .alloc = alloc };
        defer cg3.toks.deinit(alloc);
        const og3 = try engine.runRequest(.{
            .prompt = &p_greedy,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cg3), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_greedy.len, og3.cached_prompt_tokens);
        try testing.expect(cg3.first_burst_len >= 4);
        try testing.expectEqualSlices(u32, &ref_g, cg3.toks.items);

        // 2f. Cross-mode exact greedy hit on the creatively-populated Prompt B slot -> exact hit + oracle parity!
        var cc_g = BurstCapture{ .alloc = alloc };
        defer cc_g.toks.deinit(alloc);
        const oc_g = try engine.runRequest(.{
            .prompt = &p_creative,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cc_g), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_creative.len, oc_g.cached_prompt_tokens);
        try testing.expect(cc_g.first_burst_len >= 4);
        try testing.expectEqualSlices(u32, &ref_c_hdr, cc_g.toks.items[0..4]);

        // 2g. Request requiring full first_logits (penalties) on top64-only Prompt B slot falls back cleanly to prompt.len - 1!
        var cc_pen = BurstCapture{ .alloc = alloc };
        defer cc_pen.toks.deinit(alloc);
        const oc_pen = try engine.runRequest(.{
            .prompt = &p_creative,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .stochastic, .temperature = 0.8, .top_p = 0.9, .repetition_penalty = 1.15, .seed = 0 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stopping,
            .emitter = .{ .ctx = @ptrCast(&cc_pen), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
            .io = io,
        }, &.{});
        try testing.expectEqual(p_creative.len - 1, oc_pen.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 4), cc_pen.toks.items.len);

        // 2h. MuseContinuousBatch creative exact hit with header_len == 0 and first_logits.len == 0
        //     must sample stochastically from first_top64 (NOT emit hardcoded first_argmax!).
        var p_batch_t64: [48]u32 = undefined;
        for (&p_batch_t64, 0..) |*t, i| t.* = @intCast((i * 19 + 23) % 90 + 1);
        p_batch_t64[45] = 106;
        p_batch_t64[46] = 107;
        p_batch_t64[47] = 108;
        // Pre-confirm a guaranteed-mismatched header [125, 126, 127] (outside normal argmax)
        // so cold creative spec-prefill produces header_len == 0 with first_top64.valid == true!
        sess.reset();
        const greedy_t0_bt64 = try sess.prefillChunkGreedy(&p_batch_t64);
        const bad_tok: u32 = if (greedy_t0_bt64 == 1) 2 else 1;
        engine.channel_header_cache.observeEmitted(&p_batch_t64, &[_]u32{ bad_tok, bad_tok, bad_tok }, cfg.vocab_size);
        engine.channel_header_cache.observeEmitted(&p_batch_t64, &[_]u32{ bad_tok, bad_tok, bad_tok }, cfg.vocab_size);
        {
            var cb_cold = BurstCapture{ .alloc = alloc };
            defer cb_cold.toks.deinit(alloc);
            _ = try engine.runRequest(.{
                .prompt = &p_batch_t64,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .stochastic, .temperature = 0.8, .top_p = 0.9, .min_p = 0.05, .seed = 0 },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stopping,
                .emitter = .{ .ctx = @ptrCast(&cb_cold), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
                .io = io,
            }, &.{});
            const info_bt64 = engine.exactPrefixSlotInfo(&p_batch_t64) orelse return error.TestUnexpectedResult;
            try testing.expect(!info_bt64.has_first_logits);
            try testing.expect(info_bt64.has_first_top64);
            try testing.expectEqual(@as(usize, 0), info_bt64.header_len);

            var batch = try serve.muse_backend.MuseContinuousBatch.init(engine);
            defer batch.deinit();
            var bcaps: [4]BurstCapture = .{
                .{ .alloc = alloc },
                .{ .alloc = alloc },
                .{ .alloc = alloc },
                .{ .alloc = alloc },
            };
            defer for (&bcaps) |*bc| bc.toks.deinit(alloc);
            var btags: [4]usize = .{ 0, 1, 2, 3 };
            for (0..4) |bi| {
                _ = try batch.admitRequest(.{
                    .prompt = &p_batch_t64,
                    .max_new_tokens = 2,
                    .sampling = .{ .mode = .stochastic, .temperature = 0.8, .top_k = 16, .top_p = 1.0, .min_p = 0.0, .seed = 0 },
                    .ignore_eos = true,
                    .cancel_requested = &cancel,
                    .server_stopping = &stopping,
                    .emitter = .{ .ctx = @ptrCast(&bcaps[bi]), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
                    .io = io,
                }, @ptrCast(&btags[bi]));
            }
            var fin_buf: [serve.muse_backend.MAX_BATCH_SLOTS]serve.q38p_backend.BatchStepFinished = undefined;
            var exact_batch_hits: usize = 0;
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    const nf = try batch.stepPrefillBatch(64, &fin_buf);
                    for (fin_buf[0..nf]) |f| {
                        if (f.outcome.cached_prompt_tokens == p_batch_t64.len) exact_batch_hits += 1;
                    }
                }
                if (batch.hasDecodingSlots()) {
                    const nf = try batch.stepDecode(&fin_buf);
                    for (fin_buf[0..nf]) |f| {
                        if (f.outcome.cached_prompt_tokens == p_batch_t64.len) exact_batch_hits += 1;
                    }
                }
            }
            try testing.expectEqual(@as(usize, 4), exact_batch_hits);
            var any_non_greedy_t0 = false;
            for (&bcaps) |*bc| {
                try testing.expectEqual(@as(usize, 2), bc.toks.items.len);
                if (bc.toks.items[0] != greedy_t0_bt64) any_non_greedy_t0 = true;
            }
            try testing.expect(any_non_greedy_t0);
        }

        // 2i. Muse official sampling (`temperature=1.0, top_p=0.95, top_k=64`) must hit
        //     Speculative Channel-Header Prefill, exact top64 prefix-cache replay,
        //     and fused `.topk_stats` continuous batching (including mixed top_k=64 + top_k=null).
        {
            const generation = refract.generation;
            // Verify exact top-K slicing when GPU returns more elements (`16`) than `cfg.top_k` (`4`).
            var ids16: [16]u32 = undefined;
            var vals16: [16]f32 = undefined;
            var sum_exp_16: f64 = 0.0;
            for (0..16) |i| {
                ids16[i] = @intCast(i);
                vals16[i] = 10.0 - 0.1 * @as(f32, @floatFromInt(i));
                sum_exp_16 += @exp(@as(f64, @floatCast(vals16[i] - vals16[0])));
            }
            var cands_tk: std.ArrayList(generation.speculative.SparseProb) = .empty;
            defer cands_tk.deinit(alloc);
            const ok_slice = try generation.speculative.tryBuildSparseSupportFromTopKWithSumExp(
                alloc,
                &ids16,
                &vals16,
                0,
                @floatCast(sum_exp_16),
                .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.99, .top_k = 4 },
                &cands_tk,
            );
            try testing.expect(ok_slice);
            try testing.expectEqual(@as(usize, 4), cands_tk.items.len);
            // `top_k > ids.len` must decline and force full-logit fallback.
            const ok_over = try generation.speculative.tryBuildSparseSupportFromTopKWithSumExp(
                alloc,
                &ids16,
                &vals16,
                0,
                @floatCast(sum_exp_16),
                .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .top_k = 20 },
                &cands_tk,
            );
            try testing.expect(!ok_over);

            // End-to-end MuseServeEngine with `temperature=1.0, top_p=0.95, top_k=64`:
            // cold spec-header prefill populates `first_top64` (no full `first_logits`),
            // and exact repeat hits `p_topk64.len / p_topk64.len` from cache.
            var p_topk64: [48]u32 = undefined;
            for (&p_topk64, 0..) |*t, i| t.* = @intCast((i * 11 + 17) % 90 + 1);
            p_topk64[45] = 109;
            p_topk64[46] = 110;
            p_topk64[47] = 111;
            sess.reset();
            var ref_tk64_hdr: [4]u32 = undefined;
            {
                ref_tk64_hdr[0] = try sess.prefillChunkGreedy(&p_topk64);
                for (1..4) |hi| {
                    ref_tk64_hdr[hi] = try sess.stepGreedy(ref_tk64_hdr[hi - 1]);
                }
            }
            engine.channel_header_cache.observeEmitted(&p_topk64, &ref_tk64_hdr, cfg.vocab_size);
            engine.channel_header_cache.observeEmitted(&p_topk64, &ref_tk64_hdr, cfg.vocab_size);

            const muse_tk64_cfg: generation.SamplingConfig = .{
                .mode = .stochastic,
                .temperature = 1.0,
                .top_p = 0.95,
                .top_k = 64,
                .min_p = 0.0,
                .seed = 0,
            };
            var ctk_cold = BurstCapture{ .alloc = alloc };
            defer ctk_cold.toks.deinit(alloc);
            _ = try engine.runRequest(.{
                .prompt = &p_topk64,
                .max_new_tokens = 8,
                .sampling = muse_tk64_cfg,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stopping,
                .emitter = .{ .ctx = @ptrCast(&ctk_cold), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
                .io = io,
            }, &.{});
            try testing.expectEqual(@as(usize, 8), ctk_cold.toks.items.len);
            const info_tk64 = engine.exactPrefixSlotInfo(&p_topk64) orelse return error.TestUnexpectedResult;
            try testing.expect(!info_tk64.has_first_logits);
            try testing.expect(info_tk64.has_first_top64);

            var ctk_hit = BurstCapture{ .alloc = alloc };
            defer ctk_hit.toks.deinit(alloc);
            const otk_hit = try engine.runRequest(.{
                .prompt = &p_topk64,
                .max_new_tokens = 8,
                .sampling = muse_tk64_cfg,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stopping,
                .emitter = .{ .ctx = @ptrCast(&ctk_hit), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
                .io = io,
            }, &.{});
            try testing.expectEqual(p_topk64.len, otk_hit.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 8), ctk_hit.toks.items.len);

            // Mixed continuous batch (`top_k=64` + `top_k=null, top_p=0.95` at `T=1.0`)
            // runs cleanly through fused `.topk_stats`.
            var mix_batch = try serve.muse_backend.MuseContinuousBatch.init(engine);
            defer mix_batch.deinit();
            var mcaps: [2]BurstCapture = .{ .{ .alloc = alloc }, .{ .alloc = alloc } };
            defer for (&mcaps) |*mc| mc.toks.deinit(alloc);
            var mtags: [2]usize = .{ 0, 1 };
            _ = try mix_batch.admitRequest(.{
                .prompt = &p_topk64,
                .max_new_tokens = 6,
                .sampling = muse_tk64_cfg,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stopping,
                .emitter = .{ .ctx = @ptrCast(&mcaps[0]), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
                .io = io,
            }, @ptrCast(&mtags[0]));
            _ = try mix_batch.admitRequest(.{
                .prompt = &p_topk64,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95, .top_k = null, .seed = 0 },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stopping,
                .emitter = .{ .ctx = @ptrCast(&mcaps[1]), .push_fn = BurstCapture.push, .push_batch_fn = BurstCapture.pushBatch },
                .io = io,
            }, @ptrCast(&mtags[1]));
            var mfin: [serve.muse_backend.MAX_BATCH_SLOTS]serve.q38p_backend.BatchStepFinished = undefined;
            while (mix_batch.active_count > 0) {
                if (mix_batch.nextPrefillingSlot() != null) _ = try mix_batch.stepPrefillBatch(64, &mfin);
                if (mix_batch.hasDecodingSlots()) _ = try mix_batch.stepDecode(&mfin);
            }
            try testing.expectEqual(@as(usize, 6), mcaps[0].toks.items.len);
            try testing.expectEqual(@as(usize, 6), mcaps[1].toks.items.len);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
