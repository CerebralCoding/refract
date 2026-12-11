const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const qwen38 = refract.qwen38;
const cli = refract.cli;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn tinyQwen38Config(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 2);
    return .{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 4, // [GDN, Full, GDN, Full]
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 256,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000.0,
        .partial_rotary_factor = 0.5,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = layers,
        .mtp_num_hidden_layers = 1,
    };
}

// ============================================================================
// QWEN38-DRAFT-1: Q38P v1 Direct-i8 Round-Trip, SHA-256 Tamper Rejection,
//                 FP16 Embedding GPU Parity, & Vanilla+Hybrid Dual Load
// ============================================================================

test "QWEN38-DRAFT-1: Q38P v1 streaming round-trip, SHA-256 tamper rejection, FP16 embed parity, & dual mode load" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cfg = try tinyQwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xCAFE_1101);
    defer host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 8,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xCAFE_2202);
    defer coarse_host.deinit();
    var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, 0xCAFE_3303);
    defer mtp_host.deinit();

    const tmp_path = "zig-out/test_qwen38_draft1.q38p";
    defer Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

    const summary = try qwen38.saveHostToQ38p(allocator, io, tmp_path, &host, &coarse_host, &mtp_host, hcfg, .{
        .embed_f16 = true,
        .is_synthetic_fixture = true,
        .selected_coarse_layers = &.{1},
    });
    try testing.expect(summary.total_bytes > qwen38.q38p_io.Q38P_HEADER_BYTES + qwen38.q38p_io.Q38P_TRAILER_BYTES);
    try testing.expect(summary.num_tensors > 20);

    // 1. Load Vanilla-only (skipping coarse + MTP) from the Q38P checkpoint
    {
        var loaded_van = try qwen38.loadQ38pToMetal(allocator, io, &device, tmp_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
        });
        defer loaded_van.deinit();
        try testing.expect(loaded_van.header.isSynthetic());
        try testing.expect(loaded_van.header.hasMtp());
        try testing.expect(loaded_van.header.hasHybridCoarse());
        try testing.expect(loaded_van.weights.embed_is_f16);
        try testing.expect(loaded_van.coarse_weights == null);
        try testing.expect(loaded_van.mtp_weights == null);
        try testing.expectEqualSlices(u8, &summary.sha256, &loaded_van.sha256);

        // Verify GPU FP16 embedding lookup parity vs FP32 host (<= 1e-3)
        const test_toks = [_]u32{ 0, 5, 17, 63 };
        var tok_buf = try device.allocShared(test_toks.len * @sizeOf(u32));
        defer tok_buf.deinit();
        @memcpy(try tok_buf.asSliceMut(u32), &test_toks);

        const d = host.config.hidden_size;
        var out_buf = try device.allocShared(test_toks.len * d * @sizeOf(f32));
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try qwen38_kernels.encodeEmbedLookupF16(&enc, metal.BufferSlice.whole(&tok_buf), metal.BufferSlice.whole(&loaded_van.weights.embed_tokens), metal.BufferSlice.whole(&out_buf), test_toks.len, host.config.vocab_size, d);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_embed_f16");

        const got = try out_buf.asSliceConst(f32);
        var worst: f64 = 0.0;
        for (test_toks, 0..) |t, r| {
            const ref_row = host.embed_tokens[@as(usize, t) * d ..][0..d];
            const diff = maxAbsDiff(got[r * d ..][0..d], ref_row);
            if (diff > worst) worst = diff;
        }
        try testing.expect(worst <= 1e-3);
    }

    // 2. Load Hybrid PHOTON + MTP from the EXACT SAME Q38P checkpoint
    {
        var loaded_hyb = try qwen38.loadQ38pToMetal(allocator, io, &device, tmp_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = true,
            .load_mtp = true,
        });
        defer loaded_hyb.deinit();
        try testing.expect(loaded_hyb.coarse_weights != null);
        try testing.expect(loaded_hyb.mtp_weights != null);

        var hyb_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &loaded_hyb.weights,
            &loaded_hyb.coarse_weights.?,
            loaded_hyb.hcfg,
            64,
            8,
        );
        defer hyb_sess.deinit();
        const logits = try hyb_sess.prefill(&.{ 1, 2, 3, 4, 5 });
        try testing.expectEqual(@as(usize, 64), logits.len);
        for (logits) |v| try testing.expect(std.math.isFinite(v));
    }

    // 3. Flip 1 bit in payload -> whole-file SHA-256 trailer MUST reject with ChecksumMismatch!
    {
        var f = try Io.Dir.cwd().openFile(io, tmp_path, .{ .mode = .read_write });
        defer f.close(io);
        var one: [1]u8 = undefined;
        const tamper_off = summary.total_bytes - qwen38.q38p_io.Q38P_TRAILER_BYTES - 16;
        _ = try f.readPositionalAll(io, &one, tamper_off);
        one[0] ^= 0x01;
        try f.writePositionalAll(io, &one, tamper_off);
    }
    try testing.expectError(
        error.ChecksumMismatch,
        qwen38.loadQ38pToMetal(allocator, io, &device, tmp_path, .{ .verify_checksum = true }),
    );
}

// ============================================================================
// QWEN38-DRAFT-2: Batched M=K+1 Verification + GPU GDN Snapshot/Rollback Parity
//                 Across Accept Counts a = 0, 1, 2, K on Vanilla & Hybrid PHOTON
// ============================================================================

test "QWEN38-DRAFT-2: Batched M=K+1 verification and GPU GDN snapshot/rollback parity on Vanilla & Hybrid PHOTON" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cfg = try tinyQwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xBEEF_0202);
    defer host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 8,
        .coarse_chunk_size = 4, // Verify crosses chunk boundary cleanly!
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xBEEF_0303);
    defer coarse_host.deinit();

    var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
    defer mw.deinit();
    var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
    defer cw.deinit();

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23 }; // pos = 6 (so +5 tokens crosses chunk boundary at 8!)
    const verify_batch = [_]u32{ 27, 31, 35, 39, 43 }; // M = 5 (K = 4; exercises small_m8!)
    const follow_tok: u32 = 41;
    const vocab = host.config.vocab_size;

    // 1. Test Vanilla Qwen38MetalSession across a = 0, 1, 2, 3, 4, 5 (all accepted)
    for ([_]usize{ 0, 1, 2, 3, 4, 5 }) |accept_cnt| {
        var ref_sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{
            .max_seq = 64,
            .max_prefill_chunk = 16,
            .kv_precision = .f32,
        });
        defer ref_sess.deinit();
        _ = try ref_sess.prefill(&prompt);
        const ref_verify_logits = try allocator.alloc(f32, verify_batch.len * vocab);
        defer allocator.free(ref_verify_logits);
        for (verify_batch, 0..) |tok, idx| {
            const l = try ref_sess.decodeStep(tok);
            @memcpy(ref_verify_logits[idx * vocab .. (idx + 1) * vocab], l);
        }

        // Reference session stepped only through prompt + verify_batch[0..accept_cnt] + follow_tok
        var ref_after = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{
            .max_seq = 64,
            .max_prefill_chunk = 16,
            .kv_precision = .f32,
        });
        defer ref_after.deinit();
        _ = try ref_after.prefill(&prompt);
        for (verify_batch[0..accept_cnt]) |tok| {
            _ = try ref_after.decodeStep(tok);
        }
        const ref_next = try ref_after.decodeStep(follow_tok);

        // Speculative session: snapshot -> verifyDraftTokens(M=4) -> restoreStateTo(accept_cnt) -> decodeStep(follow_tok)
        var spec_sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{
            .max_seq = 64,
            .max_prefill_chunk = 16,
            .kv_precision = .f32,
        });
        defer spec_sess.deinit();
        _ = try spec_sess.prefill(&prompt);
        try spec_sess.snapshotState();
        const got_verify = try spec_sess.verifyDraftTokens(&verify_batch);
        try testing.expect(maxAbsDiff(got_verify, ref_verify_logits) <= 1e-4);

        try spec_sess.restoreStateTo(accept_cnt);
        try testing.expectEqual(prompt.len + accept_cnt, spec_sess.pos);
        const got_next = try spec_sess.decodeStep(follow_tok);
        try testing.expect(maxAbsDiff(got_next, ref_next) <= 1e-4);
    }

    // 2. Test Hybrid PHOTON Qwen38HybridPhotonSession across chunk boundary for a = 0, 1, 2, 3, 4, 5
    for ([_]usize{ 0, 1, 2, 3, 4, 5 }) |accept_cnt| {
        var ref_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg, 64, 8);
        defer ref_sess.deinit();
        _ = try ref_sess.prefill(&prompt);
        const ref_verify_logits = try allocator.alloc(f32, verify_batch.len * vocab);
        defer allocator.free(ref_verify_logits);
        for (verify_batch, 0..) |tok, idx| {
            const l = try ref_sess.decodeStep(tok);
            @memcpy(ref_verify_logits[idx * vocab .. (idx + 1) * vocab], l);
        }

        var ref_after = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg, 64, 8);
        defer ref_after.deinit();
        _ = try ref_after.prefill(&prompt);
        for (verify_batch[0..accept_cnt]) |tok| {
            _ = try ref_after.decodeStep(tok);
        }
        const ref_next = try ref_after.decodeStep(follow_tok);

        var spec_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &cw, hcfg, 64, 8);
        defer spec_sess.deinit();
        _ = try spec_sess.prefill(&prompt);
        try spec_sess.snapshotState();
        const got_verify = try spec_sess.verifyDraftTokens(&verify_batch);
        try testing.expect(maxAbsDiff(got_verify, ref_verify_logits) <= 1e-4);

        try spec_sess.restoreStateTo(accept_cnt);
        try testing.expectEqual(prompt.len + accept_cnt, spec_sess.pos);
        const got_next = try spec_sess.decodeStep(follow_tok);
        try testing.expect(maxAbsDiff(got_next, ref_next) <= 1e-4);
    }
}

// ============================================================================
// QWEN38-DRAFT-3: Native MTP CPU-vs-Metal FP32 Parity (<= 1e-4), Lossless
//                 Greedy Exact Match (none == mtp == external), & Leviathan
//                 Stochastic Rejection Sampling Unit Test
// ============================================================================

test "QWEN38-DRAFT-3: MTP CPU-vs-Metal parity, lossless greedy exact match (none==mtp==external), & Leviathan stochastic verification" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cfg = try tinyQwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xFACE_0101);
    defer host.deinit();
    var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, 0xFACE_0202);
    defer mtp_host.deinit();

    // 1. Native MtpDrafter CPU-vs-Metal FP32 parity (<= 1e-4 across 4 sequential KV steps)
    {
        var mw_f32 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw_f32.deinit();
        var mtp_f32 = try qwen38.MtpMetalWeights.uploadFromHost(allocator, &device, &host.config, &mtp_host, .f32, .private);
        defer mtp_f32.deinit();

        var cpu_mtp = try qwen38.MtpCpuSession.init(allocator, &host, &mtp_host, 32);
        defer cpu_mtp.deinit();
        var gpu_mtp = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, null, &mw_f32, &mtp_f32, 32, .f32);
        defer gpu_mtp.deinit();

        const d = host.config.hidden_size;
        const hidden_vec = try allocator.alloc(f32, d);
        defer allocator.free(hidden_vec);
        for (0..d) |i| hidden_vec[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.03;

        const seq = [_]u32{ 2, 9, 18, 29 };
        for (seq, 0..) |tok, step_idx| {
            const cpu_logits = try cpu_mtp.step(tok, hidden_vec, 10 + step_idx);
            const gpu_logits = try gpu_mtp.stepFromHostHidden(tok, hidden_vec, 10 + step_idx);
            const err = maxAbsDiff(cpu_logits, gpu_logits);
            try testing.expect(err <= 1e-4);
            // Chain hidden vector for next step
            @memcpy(hidden_vec, cpu_mtp.hidden);
        }
    }

    // 2. End-to-end LOSSLESS greedy exact match: target_only == mtp == external on BOTH Vanilla & Hybrid PHOTON!
    {
        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 8,
            .indexer_heads = 2,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xFACE_0303);
        defer coarse_host.deinit();

        var mw_i8 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw_i8.deinit();
        var cw = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw.deinit();
        var mtp_i8 = try qwen38.MtpMetalWeights.uploadFromHost(allocator, &device, &host.config, &mtp_host, .i8, .private);
        defer mtp_i8.deinit();

        // External drafter with different seed (different weights -> mixed accepts & rejections!)
        const d_cfg = try tinyQwen38Config(allocator);
        var ext_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, d_cfg, 0xDEAD_9999);
        defer ext_host.deinit();
        var ext_mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &ext_host, .i8, .private);
        defer ext_mw.deinit();

        const prompt = [_]u32{ 1, 4, 9, 16, 25 };
        const n_gen: usize = 16;

        // 2a. Vanilla: none == mtp == external
        {
            var t_sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, .{ .max_seq = 64, .max_prefill_chunk = 16 });
            defer t_sess.deinit();
            var r_none = try qwen38.generateQwen38(allocator, .{ .vanilla = &t_sess }, .none, &prompt, .{ .max_new_tokens = n_gen, .ignore_eos = true });
            defer r_none.deinit();

            t_sess.reset();
            var mtp_s = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_i8, 64, .f32);
            defer mtp_s.deinit();
            var r_mtp = try qwen38.generateQwen38(allocator, .{ .vanilla = &t_sess }, .{ .mtp = &mtp_s }, &prompt, .{ .max_new_tokens = n_gen, .draft_k = 3, .ignore_eos = true });
            defer r_mtp.deinit();
            try testing.expectEqualSlices(u32, r_none.tokens, r_mtp.tokens);
            try testing.expect(r_mtp.stats.steps > 0);
            try testing.expectEqual(n_gen, r_mtp.stats.total_emitted);

            t_sess.reset();
            var ext_s = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &ext_mw, .{ .max_seq = 64, .max_prefill_chunk = 16 });
            defer ext_s.deinit();
            var ext_d = qwen38.ExternalQwen38Drafter.init(&ext_s);
            var r_ext = try qwen38.generateQwen38(allocator, .{ .vanilla = &t_sess }, .{ .external = &ext_d }, &prompt, .{ .max_new_tokens = n_gen, .draft_k = 3, .ignore_eos = true });
            defer r_ext.deinit();
            try testing.expectEqualSlices(u32, r_none.tokens, r_ext.tokens);
        }

        // 2b. Hybrid PHOTON: none == mtp == external
        {
            var h_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &cw, hcfg, 64, 8);
            defer h_sess.deinit();
            var r_none = try qwen38.generateQwen38(allocator, .{ .hybrid = &h_sess }, .none, &prompt, .{ .max_new_tokens = n_gen, .ignore_eos = true });
            defer r_none.deinit();

            try h_sess.reset();
            var mtp_s = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_i8, 64, .f32);
            defer mtp_s.deinit();
            var r_mtp = try qwen38.generateQwen38(allocator, .{ .hybrid = &h_sess }, .{ .mtp = &mtp_s }, &prompt, .{ .max_new_tokens = n_gen, .draft_k = 3, .ignore_eos = true });
            defer r_mtp.deinit();
            try testing.expectEqualSlices(u32, r_none.tokens, r_mtp.tokens);

            try h_sess.reset();
            var ext_s = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &ext_mw, .{ .max_seq = 64, .max_prefill_chunk = 16 });
            defer ext_s.deinit();
            var ext_d = qwen38.ExternalQwen38Drafter.init(&ext_s);
            var r_ext = try qwen38.generateQwen38(allocator, .{ .hybrid = &h_sess }, .{ .external = &ext_d }, &prompt, .{ .max_new_tokens = n_gen, .draft_k = 3, .ignore_eos = true });
            defer r_ext.deinit();
            try testing.expectEqualSlices(u32, r_none.tokens, r_ext.tokens);
        }
    }

    // 3. Exact Leviathan et al. stochastic rejection sampling distribution preservation test
    {
        // Target distribution p_t = [0.1, 0.2, 0.5, 0.2], Draft distribution p_d = [0.5, 0.2, 0.2, 0.1]
        const target_row = [4]f32{ @log(0.1), @log(0.2), @log(0.5), @log(0.2) };
        const draft_row = [4]f32{ @log(0.5), @log(0.2), @log(0.2), @log(0.1) };
        const target_logits = [_]f32{
            target_row[0], target_row[1], target_row[2], target_row[3],
            target_row[0], target_row[1], target_row[2], target_row[3],
        };
        const scfg = generation.SamplingConfig{ .mode = .stochastic, .temperature = 1.0, .seed = 12345 };
        var rng = generation.SplitMix64.init(777);

        var counts = [4]usize{ 0, 0, 0, 0 };
        const trials: usize = 20_000;
        for (0..trials) |_| {
            // Sample x from p_draft
            const u = rng.nextUnitF64();
            const d_tok: u32 = if (u < 0.5) 0 else if (u < 0.7) 1 else if (u < 0.9) 2 else 3;
            const out = try generation.speculative.verifyStochastic(
                allocator,
                &.{d_tok},
                &draft_row,
                &target_logits,
                4,
                scfg,
                &rng,
            );
            const emitted_tok: u32 = if (out.accepted_count == 1) d_tok else out.next_token;
            counts[emitted_tok] += 1;
        }
        // Empirical marginal MUST match p_target = [0.1, 0.2, 0.5, 0.2] within Monte Carlo tolerance (0.015)!
        const expected = [4]f64{ 0.1, 0.2, 0.5, 0.2 };
        for (0..4) |v| {
            const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(trials));
            try testing.expect(@abs(emp - expected[v]) < 0.015);
        }
    }
}

// ============================================================================
// QWEN38-DRAFT-4: Generic RFRT Dual-Model Speculative Drafter (100% Lossless
//                 Greedy Match on MetalSession) + CLI Parse Tests + Live 0.8B
// ============================================================================

test "QWEN38-DRAFT-4: Generic RFRT dual-model speculative drafter (lossless greedy match) & Qwen3.8 CLI parsing" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. CLI parser tests for convert-qwen38, generate-qwen38, and bench-qwen38
    {
        const c1 = try cli.parseArgs(&.{
            "convert-qwen38",
            "--teacher-dir",
            "zig-out/hf-cache/Qwen3.5-0.8B",
            "--out",
            "zig-out/models/test.q38p",
            "--calib-tokens",
            "256",
            "--coarse-layers",
            "4",
        });
        try testing.expect(c1 == .convert_qwen38);
        try testing.expectEqual(@as(usize, 256), c1.convert_qwen38.calib_tokens);
        try testing.expectEqual(@as(usize, 4), c1.convert_qwen38.coarse_layers);

        const c2 = try cli.parseArgs(&.{
            "generate-qwen38",
            "--model",
            "m.q38p",
            "--tokenizer",
            "tok.json",
            "--prompt",
            "Hello",
            "--mode",
            "photon",
            "--draft-mode",
            "mtp",
            "--draft-k",
            "3",
            "--max-tokens",
            "32",
            "--stats",
        });
        try testing.expect(c2 == .generate_qwen38);
        try testing.expectEqual(cli.Qwen38Mode.photon, c2.generate_qwen38.mode);
        try testing.expectEqual(cli.Qwen38DraftMode.mtp, c2.generate_qwen38.draft_mode);
        try testing.expectEqual(@as(usize, 3), c2.generate_qwen38.draft_k);

        const c3 = try cli.parseArgs(&.{
            "bench-qwen38",
            "--model",
            "m.q38p",
            "--tokenizer",
            "tok.json",
            "--draft-model",
            "d.q38p",
            "--contexts",
            "128,8192,32768",
            "--max-tokens",
            "64",
        });
        try testing.expect(c3 == .bench_qwen38);
        try testing.expectEqual(@as(usize, 3), c3.bench_qwen38.context_count);
        try testing.expectEqual(@as(usize, 32768), c3.bench_qwen38.contexts[2]);
    }

    // 2. Generic RFRT dual-model speculative decoding on MetalSession (tiny synthetic draft + target -> 100% lossless greedy match!)
    {
        var device = try metal.Device.initDefault();
        defer device.deinit();
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const p_cfg = photon.PhotonConfig.tinyL2ExactRec();
        var target_hw = try refract.reference.initSyntheticWeights(allocator, p_cfg, 0x1111_AAAA);
        defer target_hw.deinit();
        var draft_hw = try refract.reference.initSyntheticWeights(allocator, p_cfg, 0x2222_BBBB);
        defer draft_hw.deinit();

        var target_mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &target_hw, .{});
        defer target_mw.deinit();
        var draft_mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &draft_hw, .{});
        defer draft_mw.deinit();

        var target_sess = try metal.MetalSession.init(allocator, &device, &kernels, &target_mw, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .ignore_eos = true,
        });
        defer target_sess.deinit();

        var draft_sess = try metal.MetalSession.init(allocator, &device, &kernels, &draft_mw, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .ignore_eos = true,
        });
        defer draft_sess.deinit();

        const prompt = [_]u32{ 2, 5, 8, 11, 14 };
        const n_gen: usize = 12;

        // Target-only reference greedy sequence
        try target_sess.prefill(&prompt);
        var ref_toks: [n_gen]u32 = undefined;
        for (0..n_gen) |i| {
            const step = try target_sess.stepToken();
            ref_toks[i] = step.token;
        }

        // Dual-model speculative greedy sequence MUST be 100% identical!
        var spec_res = try generation.speculative.runRfrtDualModelSpeculative(
            metal.MetalSession,
            metal.MetalSession,
            allocator,
            &draft_sess,
            &target_sess,
            &prompt,
            p_cfg.vocab_size,
            .{ .draft_k = 3, .max_new_tokens = n_gen },
        );
        defer spec_res.deinit();

        try testing.expectEqualSlices(u32, &ref_toks, spec_res.tokens);
        try testing.expectEqual(n_gen, spec_res.stats.total_emitted);
        try testing.expect(spec_res.stats.steps > 0);
    }

    // 3. Optional live Qwen/Qwen3.5-0.8B smoke check if pre-converted .q38p is present
    const live_08b_path = "zig-out/models/qwen35-0.8b-photon-i8.q38p";
    const has_08b = blk: {
        const f = Io.Dir.cwd().openFile(io, live_08b_path, .{ .mode = .read_only }) catch break :blk false;
        f.close(io);
        break :blk true;
    };
    if (has_08b) {
        var device = try metal.Device.initDefault();
        defer device.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer qwen38_kernels.deinit();
        var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_kernels.deinit();

        var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, live_08b_path, .{
            .verify_checksum = false,
            .load_hybrid_coarse = true,
            .load_mtp = true,
        });
        defer loaded.deinit();

        const prompt = [_]u32{ 9707, 11, 1879 }; // "Hello, world"
        var h_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, &loaded.coarse_weights.?, loaded.hcfg, 64, 8);
        defer h_sess.deinit();
        var r_none = try qwen38.generateQwen38(allocator, .{ .hybrid = &h_sess }, .none, &prompt, .{ .max_new_tokens = 8, .ignore_eos = true });
        defer r_none.deinit();

        try h_sess.reset();
        var mtp_s = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, &loaded.mtp_weights.?, 64, .i8);
        defer mtp_s.deinit();
        var r_mtp = try qwen38.generateQwen38(allocator, .{ .hybrid = &h_sess }, .{ .mtp = &mtp_s }, &prompt, .{ .max_new_tokens = 8, .draft_k = 2, .ignore_eos = true });
        defer r_mtp.deinit();
        try testing.expectEqualSlices(u32, r_none.tokens, r_mtp.tokens);
    }
}

// ============================================================================
// QWEN38-DRAFT-5: Audit Regression Suite (Q38P Validation, Error-Path Ownership,
//                 MTP all_accepted Multi-Burst Continuity, & top_k+top_p Renorm)
// ============================================================================

test "QWEN38-DRAFT-5: Q38P validation, loadQ38pToMetal error-path safety, MTP all_accepted continuity, & top_k+top_p renorm" {
    const allocator = testing.allocator;
    const io = testing.io;
    const qio = qwen38.q38p_io;

    // 1. Q38pHeader.decode rejects table_offset overlapping layer_types
    {
        var hdr = qio.Q38pHeader{
            .format_version = qio.Q38P_FORMAT_VERSION,
            .flags = qio.FLAG_Q38P_SYNTHETIC_FIXTURE,
            .vocab_size = 64,
            .hidden_size = 32,
            .intermediate_size = 64,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 256,
            .num_attention_heads = 2,
            .num_key_value_heads = 1,
            .head_dim = 16,
            .attn_output_gate = 1,
            .rope_theta = 10_000.0,
            .partial_rotary_factor = 0.5,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 8,
            .linear_value_head_dim = 8,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .mtp_num_hidden_layers = 0,
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 8,
            .indexer_heads = 2,
            .coarse_kv_precision = 0,
            .num_tensors = 0,
            .selected_coarse_count = 0,
            .table_offset = qio.Q38P_HEADER_BYTES, // Overlaps 4-byte layer_types!
            .data_offset = qio.Q38P_HEADER_BYTES,
            .total_data_bytes = 0,
        };
        const raw = hdr.encode();
        try testing.expectError(error.CorruptHeader, qio.Q38pHeader.decode(&raw));
    }

    // 2. Q38pTensorEntry.decode rejects shape[i] == 0 and byte_len == 0
    {
        var e = qio.Q38pTensorEntry{
            .name_len = 3,
            .dtype = .f32,
            .ndim = 2,
            .shape = .{ 4, 0, 0, 0 },
            .data_offset = 0,
            .byte_len = 0,
        };
        @memcpy(e.name_buf[0..3], "bad");
        const raw = e.encode();
        try testing.expectError(error.CorruptTensorTable, qio.Q38pTensorEntry.decode(&raw));
    }

    // 3. Q38pStreamWriter rejects duplicate tensor names at write time
    {
        var cfg = try tinyQwen38Config(allocator);
        defer cfg.deinit();
        const dup_path = "zig-out/test_qwen38_dup.q38p";
        defer Io.Dir.cwd().deleteFile(io, dup_path) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, dup_path, &cfg, .{}, 0, &.{});
        defer w.deinit();
        try w.addTensorSpec("a", .f32, &.{4});
        try testing.expectError(error.DuplicateTensorName, w.addTensorSpec("a", .f32, &.{4}));
    }

    // 4. Q38pReader.open rejects crafted overlapping tensor payload ranges (with valid SHA-256!)
    {
        var cfg = try tinyQwen38Config(allocator);
        defer cfg.deinit();
        const overlap_path = "zig-out/test_qwen38_overlap.q38p";
        defer Io.Dir.cwd().deleteFile(io, overlap_path) catch {};
        {
            var w = try qio.Q38pStreamWriter.create(allocator, io, overlap_path, &cfg, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE, &.{});
            defer w.deinit();
            try w.addTensorSpec("t0", .f32, &.{32}); // 128 B at [0, 128)
            try w.addTensorSpec("t1", .f32, &.{16}); // 64 B at [128, 192)
            try w.beginData();
            const z0: [32]f32 = @splat(1.0);
            const z1: [16]f32 = @splat(2.0);
            try w.writeF32Tensor("t0", &z0);
            try w.writeF32Tensor("t1", &z1);
            _ = try w.finish();
        }
        // Patch t1.data_offset from 128 to 64 (overlapping t0 [0, 128)) and recompute SHA-256 trailer
        {
            var f = try Io.Dir.cwd().openFile(io, overlap_path, .{ .mode = .read_write });
            defer f.close(io);
            const flen = try f.length(io);
            const buf = try allocator.alloc(u8, @intCast(flen));
            defer allocator.free(buf);
            _ = try f.readPositionalAll(io, buf, 0);
            const hdr = try qio.Q38pHeader.decode(@ptrCast(buf[0..qio.Q38P_HEADER_BYTES].ptr));
            const e1_off: usize = @intCast(hdr.table_offset + qio.Q38P_ENTRY_BYTES);
            std.mem.writeInt(u64, buf[e1_off + 104 ..][0..8], 64, .little);
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - qio.Q38P_TRAILER_BYTES], &digest, .{});
            @memcpy(buf[buf.len - qio.Q38P_TRAILER_BYTES ..], &digest);
            try f.writePositionalAll(io, buf, 0);
        }
        try testing.expectError(
            error.CorruptTensorTable,
            qio.Q38pReader.open(allocator, io, overlap_path, true),
        );
    }

    // 5. loadQ38pToMetal error-path ownership safety (no double-free / double-release when MTP load fails!)
    {
        var device = try metal.Device.initDefault();
        defer device.deinit();

        const cfg = try tinyQwen38Config(allocator);
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xCAFE_5505);
        defer host.deinit();
        const err_path = "zig-out/test_qwen38_errpath.q38p";
        defer Io.Dir.cwd().deleteFile(io, err_path) catch {};

        // Save WITHOUT MTP weights, then set FLAG_Q38P_HAS_MTP + recompute SHA-256 so base weights load
        // completely and MTP upload fails with MissingTensor!
        _ = try qwen38.saveHostToQ38p(allocator, io, err_path, &host, null, null, .{}, .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
        });
        {
            var f = try Io.Dir.cwd().openFile(io, err_path, .{ .mode = .read_write });
            defer f.close(io);
            const flen = try f.length(io);
            const buf = try allocator.alloc(u8, @intCast(flen));
            defer allocator.free(buf);
            _ = try f.readPositionalAll(io, buf, 0);
            // Canonical RFRT v1 header stores flags at offset 8..12
            const old_flags = std.mem.readInt(u32, buf[8..12], .little);
            std.mem.writeInt(u32, buf[8..12], old_flags | qio.FLAG_Q38P_HAS_MTP, .little);
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - qio.Q38P_TRAILER_BYTES], &digest, .{});
            @memcpy(buf[buf.len - qio.Q38P_TRAILER_BYTES ..], &digest);
            try f.writePositionalAll(io, buf, 0);
        }
        try testing.expectError(
            error.MissingTensor,
            qwen38.loadQ38pToMetal(allocator, io, &device, err_path, .{
                .verify_checksum = true,
                .load_hybrid_coarse = false,
                .load_mtp = true,
            }),
        );
    }

    // 6. MTP all_accepted multi-burst continuity + rollbackTo monotonic bound + draftK ContextLengthExceeded
    {
        var device = try metal.Device.initDefault();
        defer device.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer qwen38_kernels.deinit();
        var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_kernels.deinit();

        const cfg = try tinyQwen38Config(allocator);
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xA11A_0001);
        defer host.deinit();
        var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, 0xA11A_0002);
        defer mtp_host.deinit();

        // Force both target and MTP to deterministically predict token 7 on every step by
        // aligning final_norm/mtp.norm positively and giving lm_head row 7 a dominant positive weight!
        const d = host.config.hidden_size;
        @memset(host.final_norm, 1.0);
        @memset(mtp_host.norm, 1.0);
        for (0..host.config.vocab_size) |v| {
            const row = host.lm_head.?[v * d .. (v + 1) * d];
            @memset(row, if (v == 7) @as(f32, 4.0) else @as(f32, -4.0));
        }
        // Make input hidden states strictly positive mean so row 7 always wins regardless of context
        @memset(host.embed_tokens, 1.0);

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw.deinit();
        var mtp_w = try qwen38.MtpMetalWeights.uploadFromHost(allocator, &device, &host.config, &mtp_host, .i8, .private);
        defer mtp_w.deinit();

        var t_sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, .{ .max_seq = 64, .max_prefill_chunk = 16 });
        defer t_sess.deinit();
        const prompt = [_]u32{ 1, 2, 3, 4 };
        var r_none = try qwen38.generateQwen38(allocator, .{ .vanilla = &t_sess }, .none, &prompt, .{ .max_new_tokens = 12, .ignore_eos = true });
        defer r_none.deinit();

        t_sess.reset();
        var mtp_s = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &mtp_w, 64, .f32);
        defer mtp_s.deinit();
        var r_mtp = try qwen38.generateQwen38(allocator, .{ .vanilla = &t_sess }, .{ .mtp = &mtp_s }, &prompt, .{ .max_new_tokens = 12, .draft_k = 2, .ignore_eos = true });
        defer r_mtp.deinit();

        try testing.expectEqualSlices(u32, r_none.tokens, r_mtp.tokens);
        // Must have executed multiple consecutive all_accepted bursts!
        try testing.expect(r_mtp.stats.steps >= 3);
        try testing.expectEqual(r_mtp.stats.draft_proposed, r_mtp.stats.draft_accepted);
        // rollbackTo MUST NOT advance past written slots
        const pos_after = mtp_s.pos;
        mtp_s.rollbackTo(pos_after + 10);
        try testing.expectEqual(pos_after, mtp_s.pos);

        // draftK MUST return ContextLengthExceeded when pos + k > max_seq (never returning undefined entries!)
        var tiny_mtp = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw, &mtp_w, 2, .f32);
        defer tiny_mtp.deinit();
        var out_toks = [_]u32{ 0, 0, 0 };
        var rng = generation.SplitMix64.init(1);
        try testing.expectError(
            error.ContextLengthExceeded,
            tiny_mtp.draftK(allocator, 7, t_sess.lastNormedHiddenSlice(0), 0, 3, .{ .mode = .greedy }, &rng, &out_toks, null),
        );
    }

    // 7. computeFilteredProbs: top_k + top_p renormalizes kept mass before applying top_p
    {
        // Probs = [0.4, 0.3, 0.2, 0.1]
        const logits = [4]f32{ @log(0.4), @log(0.3), @log(0.2), @log(0.1) };
        var probs: [4]f64 = undefined;
        try generation.speculative.computeFilteredProbs(allocator, &logits, .{
            .mode = .stochastic,
            .temperature = 1.0,
            .top_k = 2, // Keeps [0.4, 0.3] -> renormalized [0.5714, 0.4286]
            .top_p = 0.5, // Must cut at token 0 alone after renormalization!
        }, &probs);
        try testing.expect(@abs(probs[0] - 1.0) < 1e-12);
        try testing.expectEqual(@as(f64, 0.0), probs[1]);
        try testing.expectEqual(@as(f64, 0.0), probs[2]);
        try testing.expectEqual(@as(f64, 0.0), probs[3]);
    }
}

fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = @floatCast(x);
        const yf: f64 = @floatCast(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn k256Qwen38Config(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 2, 2);
    return .{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 256,
        .intermediate_size = 256,
        .num_hidden_layers = 2, // [GDN, Full]
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 256,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64, // qDim = 4*64 = 256
        .attn_output_gate = true,
        .rope_theta = 10_000.0,
        .partial_rotary_factor = 0.5,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64, // valDim = 4*64 = 256
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = layers,
        .mtp_num_hidden_layers = 0,
    };
}

// ============================================================================
// L2-1: Canonical RFRT v1 (qwen38-hybrid-photon) + On-Disk hint8_b256 Zero-Repack Load
// ============================================================================

test "L2-1: canonical RFRT v1 qwen38-hybrid-photon on-disk hint8_b256 zero-repack load, 0ms prepareW8A8, and FP32 parity" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cfg = try k256Qwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x1201_2560);
    defer host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 8,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 16,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0x1201_C0A5);
    defer coarse_host.deinit();

    const rfrt_path = "zig-out/test_l2_1_qwen38_hint8.rfrt";
    defer Io.Dir.cwd().deleteFile(io, rfrt_path) catch {};

    const summary = try qwen38.saveHostToQ38p(allocator, io, rfrt_path, &host, &coarse_host, null, hcfg, .{
        .embed_f16 = true,
        .is_synthetic_fixture = true,
        .selected_coarse_layers = &.{1},
    });
    try testing.expect(summary.total_bytes > qwen38.q38p_io.Q38P_HEADER_BYTES + qwen38.q38p_io.Q38P_TRAILER_BYTES);

    // 1. Verify raw header bytes are canonical RFRT v1 with arch_tag == "qwen38-hybrid-photon" + FLAG_HAS_HINT8_WEIGHTS
    {
        const f = try Io.Dir.cwd().openFile(io, rfrt_path, .{});
        defer f.close(io);
        var hdr128: [model.FIXED_HEADER_SIZE]u8 = undefined;
        const n = try f.readPositionalAll(io, &hdr128, 0);
        try testing.expectEqual(model.FIXED_HEADER_SIZE, n);
        try testing.expectEqual(model.RfrtArchKind.qwen38_hybrid_photon, try model.peekRfrtArchKind(&hdr128));
        const flags = std.mem.readInt(u32, hdr128[8..12], .little);
        try testing.expect((flags & model.FLAG_HAS_HINT8_WEIGHTS) != 0);
    }

    // 2. Direct load into Metal: MUST populate w8a8_prefill directly from disk with ZERO GPU rotation!
    var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, rfrt_path, .{
        .verify_checksum = true,
        .load_hybrid_coarse = true,
        .load_mtp = false,
    });
    defer loaded.deinit();

    try testing.expect(!loaded.header.is_legacy_q38p);
    try testing.expect(loaded.header.hasHint8Weights());
    try testing.expect(loaded.weights.w8a8_prefill != null);
    try testing.expect(loaded.weights.hasHint8Weights());

    // 3. prepareW8A8PrefillWeights MUST be an instant 0 ms no-op (zero buffer churn!)
    const bufs_before = device.accounting.live_buffer_count;
    const t0 = metal.profiler.hostTimeNs();
    try loaded.weights.prepareW8A8PrefillWeights(&device, &qwen38_kernels);
    const prep_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;
    try testing.expectEqual(bufs_before, device.accounting.live_buffer_count);
    try testing.expect(prep_ms < 1.0);

    // 4. Prefill & decode parity vs exact FP32 GPU reference (`cos > 0.999`)
    var fp32_weights = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
    defer fp32_weights.deinit();

    var ref_sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &fp32_weights, .{
        .max_seq = 64,
        .max_prefill_chunk = 16,
        .kv_precision = .f32,
    });
    defer ref_sess.deinit();

    var h8_sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = 64,
        .max_prefill_chunk = 16,
        .kv_precision = .f32,
    });
    defer h8_sess.deinit();

    const prompt = [_]u32{ 3, 11, 27, 42, 7, 19, 55, 1 };
    const ref_pf = try allocator.dupe(f32, try ref_sess.prefill(&prompt));
    defer allocator.free(ref_pf);
    const h8_pf = try allocator.dupe(f32, try h8_sess.prefill(&prompt));
    defer allocator.free(h8_pf);
    const cos_pf = cosineSimilarityF32(ref_pf, h8_pf);
    try testing.expect(cos_pf > 0.999);

    const ref_dec = try allocator.dupe(f32, try ref_sess.decodeStep(5));
    defer allocator.free(ref_dec);
    const h8_dec = try allocator.dupe(f32, try h8_sess.decodeStep(5));
    defer allocator.free(h8_dec);
    const cos_dec = cosineSimilarityF32(ref_dec, h8_dec);
    try testing.expect(cos_dec > 0.999);

    // Also exercise Hybrid PHOTON session on the direct-loaded hint8_b256 weights
    var hyb_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
        allocator,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        &loaded.weights,
        &loaded.coarse_weights.?,
        loaded.hcfg,
        64,
        4,
        16,
    );
    defer hyb_sess.deinit();
    const hyb_tok = try hyb_sess.prefillGreedy(&prompt);
    try testing.expect(hyb_tok < host.config.vocab_size);
    const hyb_next = try hyb_sess.decodeGreedy(hyb_tok);
    try testing.expect(hyb_next < host.config.vocab_size);

    std.debug.print(
        "\n[L2-1] RFRT v1 hint8_b256 direct load: prepareW8A8={d:.4}ms cos_prefill={d:.6} cos_decode={d:.6}\n",
        .{ prep_ms, cos_pf, cos_dec },
    );

    // 5. Anti-spoofing guard: FLAG_Q38P_HAS_HINT8_WEIGHTS MUST match presence of hint8_b256 tensors!
    {
        // 5a. Clear bit 5 on a hint8_b256 checkpoint + recompute SHA-256 -> MUST fail with error.CorruptHeader
        const spoof_clear_path = "zig-out/test_l2_1_spoof_clear.rfrt";
        defer Io.Dir.cwd().deleteFile(io, spoof_clear_path) catch {};
        const orig = try model.readFileAllocChunked(allocator, Io.Dir.cwd(), io, rfrt_path, .@"1");
        defer allocator.free(orig);
        const orig_flags = std.mem.readInt(u32, orig[8..12], .little);
        std.mem.writeInt(u32, orig[8..12], orig_flags & ~qwen38.q38p_io.FLAG_Q38P_HAS_HINT8_WEIGHTS, .little);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(orig[0 .. orig.len - qwen38.q38p_io.Q38P_TRAILER_BYTES], &digest, .{});
        @memcpy(orig[orig.len - qwen38.q38p_io.Q38P_TRAILER_BYTES ..], &digest);
        try model.writeFileChunked(Io.Dir.cwd(), io, spoof_clear_path, orig);
        try testing.expectError(
            error.CorruptHeader,
            qwen38.Q38pReader.open(allocator, io, spoof_clear_path, true),
        );

        // 5b. Set bit 5 on a non-hint8 checkpoint + recompute SHA-256 -> MUST fail with error.CorruptHeader
        const spoof_set_path = "zig-out/test_l2_1_spoof_set.rfrt";
        defer Io.Dir.cwd().deleteFile(io, spoof_set_path) catch {};
        _ = try qwen38.saveHostToQ38p(allocator, io, spoof_set_path, &host, null, null, hcfg, .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
            .use_hint8 = false,
        });
        const non_h8 = try model.readFileAllocChunked(allocator, Io.Dir.cwd(), io, spoof_set_path, .@"1");
        defer allocator.free(non_h8);
        const non_h8_flags = std.mem.readInt(u32, non_h8[8..12], .little);
        std.mem.writeInt(u32, non_h8[8..12], non_h8_flags | qwen38.q38p_io.FLAG_Q38P_HAS_HINT8_WEIGHTS, .little);
        std.crypto.hash.sha2.Sha256.hash(non_h8[0 .. non_h8.len - qwen38.q38p_io.Q38P_TRAILER_BYTES], &digest, .{});
        @memcpy(non_h8[non_h8.len - qwen38.q38p_io.Q38P_TRAILER_BYTES ..], &digest);
        try model.writeFileChunked(Io.Dir.cwd(), io, spoof_set_path, non_h8);
        try testing.expectError(
            error.CorruptHeader,
            qwen38.Q38pReader.open(allocator, io, spoof_set_path, true),
        );
    }
}

// ============================================================================
// L2-2: Legacy "Q38P" Magic Read-Only Backward Compatibility
// ============================================================================

test "L2-2: legacy Q38P magic files still open, verify SHA-256, and load cleanly to Metal" {
    const allocator = testing.allocator;
    const io = testing.io;
    const qio = qwen38.q38p_io;

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cfg = try tinyQwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x1202_0380);
    defer host.deinit();

    const legacy_path = "zig-out/test_l2_2_legacy.q38p";
    defer Io.Dir.cwd().deleteFile(io, legacy_path) catch {};

    _ = try qio.saveHostToLegacyQ38p(allocator, io, legacy_path, &host, null, null, .{}, .{
        .embed_f16 = true,
        .is_synthetic_fixture = true,
    });

    // Confirm raw file starts with legacy "Q38P" magic (NOT "RFRT")
    {
        const f = try Io.Dir.cwd().openFile(io, legacy_path, .{});
        defer f.close(io);
        var magic: [8]u8 = undefined;
        try testing.expectEqual(@as(usize, 8), try f.readPositionalAll(io, &magic, 0));
        try testing.expectEqualSlices(u8, &qio.Q38P_MAGIC, &magic);
    }
    try testing.expect(cli.isQ38pCheckpoint(io, legacy_path));

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, legacy_path, .{
        .verify_checksum = true,
        .load_hybrid_coarse = false,
        .load_mtp = false,
    });
    defer loaded.deinit();

    try testing.expect(loaded.header.is_legacy_q38p);
    try testing.expect(!loaded.header.hasHint8Weights());
    try testing.expect(loaded.weights.w8a8_prefill == null);

    var sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = 32,
        .max_prefill_chunk = 8,
    });
    defer sess.deinit();
    const tok = try sess.prefillGreedy(&.{ 1, 2, 3, 4 });
    try testing.expect(tok < host.config.vocab_size);
}

// ============================================================================
// L2-4: Streaming `--gptq` Hessian-Guided Conversion on Synthetic K=256 Safetensors
// ============================================================================

const SyntheticStTensor = struct {
    name: []const u8,
    dims: [4]usize = .{ 0, 0, 0, 0 },
    ndim: usize,
    data: []const f32,
};

fn writeSyntheticSafetensorsFile(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    sub_path: []const u8,
    tensors: []const SyntheticStTensor,
) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);

    try hdr.append(allocator, '{');
    var data_off: usize = 0;
    var num_buf: [64]u8 = undefined;
    for (tensors, 0..) |t, ti| {
        if (ti > 0) try hdr.append(allocator, ',');
        const byte_len = t.data.len * @sizeOf(f32);
        try hdr.append(allocator, '"');
        try hdr.appendSlice(allocator, t.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"F32\",\"shape\":[");
        for (0..t.ndim) |di| {
            if (di > 0) try hdr.append(allocator, ',');
            const ds = std.fmt.bufPrint(&num_buf, "{d}", .{t.dims[di]}) catch unreachable;
            try hdr.appendSlice(allocator, ds);
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        const s0 = std.fmt.bufPrint(&num_buf, "{d}", .{data_off}) catch unreachable;
        try hdr.appendSlice(allocator, s0);
        try hdr.append(allocator, ',');
        const s1 = std.fmt.bufPrint(&num_buf, "{d}", .{data_off + byte_len}) catch unreachable;
        try hdr.appendSlice(allocator, s1);
        try hdr.appendSlice(allocator, "]}");
        data_off += byte_len;
    }
    try hdr.append(allocator, '}');
    while ((hdr.items.len % 8) != 0) try hdr.append(allocator, ' ');

    const total_bytes = 8 + hdr.items.len + data_off;
    const out = try allocator.alloc(u8, total_bytes);
    defer allocator.free(out);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);

    var cursor = 8 + hdr.items.len;
    for (tensors) |t| {
        const raw = std.mem.sliceAsBytes(t.data);
        @memcpy(out[cursor .. cursor + raw.len], raw);
        cursor += raw.len;
    }
    try model.writeFileChunked(dir, io, sub_path, out);
}

fn writeSyntheticQwen38HfDir(
    allocator: std.mem.Allocator,
    io: Io,
    dir_path: []const u8,
    host: *const qwen38.Qwen38HostWeights,
) !void {
    try Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const cfg = &host.config;
    const cfg_json = try std.fmt.allocPrint(
        allocator,
        \\{{
        \\  "vocab_size": {d},
        \\  "hidden_size": {d},
        \\  "intermediate_size": {d},
        \\  "num_hidden_layers": {d},
        \\  "rms_norm_eps": {e:.6},
        \\  "tie_word_embeddings": false,
        \\  "max_position_embeddings": {d},
        \\  "num_attention_heads": {d},
        \\  "num_key_value_heads": {d},
        \\  "head_dim": {d},
        \\  "attn_output_gate": true,
        \\  "rope_theta": {d:.1},
        \\  "partial_rotary_factor": {d:.4},
        \\  "linear_num_key_heads": {d},
        \\  "linear_num_value_heads": {d},
        \\  "linear_key_head_dim": {d},
        \\  "linear_value_head_dim": {d},
        \\  "linear_conv_kernel_dim": {d},
        \\  "full_attention_interval": {d},
        \\  "bos_token_id": 0
        \\}}
        \\
    ,
        .{
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
            cfg.rms_norm_eps,
            cfg.max_position_embeddings,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rope_theta,
            cfg.partial_rotary_factor,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            cfg.linear_conv_kernel_dim,
            cfg.full_attention_interval,
        },
    );
    defer allocator.free(cfg_json);
    try model.writeFileChunked(dir, io, "config.json", cfg_json);

    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |s| allocator.free(s);
        owned_names.deinit(allocator);
    }
    var owned_bufs: std.ArrayList([]f32) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }
    var tensors: std.ArrayList(SyntheticStTensor) = .empty;
    defer tensors.deinit(allocator);

    const pushUnfolded = struct {
        fn call(
            alloc: std.mem.Allocator,
            names: *std.ArrayList([]u8),
            bufs: *std.ArrayList([]f32),
            list: *std.ArrayList(SyntheticStTensor),
            name: []u8,
            src: []const f32,
        ) !void {
            try names.append(alloc, name);
            const unfolded = try alloc.alloc(f32, src.len);
            errdefer alloc.free(unfolded);
            for (src, 0..) |v, i| unfolded[i] = v - 1.0;
            try bufs.append(alloc, unfolded);
            try list.append(alloc, .{ .name = name, .dims = .{ src.len, 0, 0, 0 }, .ndim = 1, .data = unfolded });
        }
    }.call;

    const d = cfg.hidden_size;
    const ff = cfg.intermediate_size;
    const conv_dim = cfg.convDim();
    const val_dim = cfg.valueDim();
    const hv = cfg.linear_num_value_heads;
    const dv = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const q_proj_out = cfg.qProjOutDim();
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();

    try tensors.append(allocator, .{ .name = "model.embed_tokens.weight", .dims = .{ cfg.vocab_size, d, 0, 0 }, .ndim = 2, .data = host.embed_tokens });
    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try allocator.dupe(u8, "model.norm.weight"), host.final_norm);
    try tensors.append(allocator, .{ .name = "lm_head.weight", .dims = .{ cfg.vocab_size, d, 0, 0 }, .ndim = 2, .data = host.lmHeadWeights() });

    for (host.layers, 0..) |*hl, li| {
        switch (hl.*) {
            .linear_attention => |*w| {
                try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.input_layernorm.weight", .{li}), w.input_layernorm);
                try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.post_attention_layernorm.weight", .{li}), w.post_attention_layernorm);

                const add2d = struct {
                    fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, r: usize, c: usize, data: []const f32) !void {
                        try names.append(alloc, name);
                        try list.append(alloc, .{ .name = name, .dims = .{ r, c, 0, 0 }, .ndim = 2, .data = data });
                    }
                }.f;
                const add1d = struct {
                    fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, len: usize, data: []const f32) !void {
                        try names.append(alloc, name);
                        try list.append(alloc, .{ .name = name, .dims = .{ len, 0, 0, 0 }, .ndim = 1, .data = data });
                    }
                }.f;

                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.in_proj_qkv.weight", .{li}), conv_dim, d, w.in_proj_qkv);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.in_proj_z.weight", .{li}), val_dim, d, w.in_proj_z);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.in_proj_a.weight", .{li}), hv, d, w.in_proj_a);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.in_proj_b.weight", .{li}), hv, d, w.in_proj_b);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.out_proj.weight", .{li}), d, val_dim, w.out_proj);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.conv1d.weight", .{li}), conv_dim, ck, w.conv1d);
                try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.A_log", .{li}), hv, w.a_log);
                try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.dt_bias", .{li}), hv, w.dt_bias);
                try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.linear_attn.norm.weight", .{li}), dv, w.norm_weight);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, w.mlp_gate);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, w.mlp_up);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, w.mlp_down);
            },
            .full_attention => |*w| {
                try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.input_layernorm.weight", .{li}), w.input_layernorm);
                try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.post_attention_layernorm.weight", .{li}), w.post_attention_layernorm);
                try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.self_attn.q_norm.weight", .{li}), w.q_norm);
                try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.self_attn.k_norm.weight", .{li}), w.k_norm);

                const add2d = struct {
                    fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, r: usize, c: usize, data: []const f32) !void {
                        try names.append(alloc, name);
                        try list.append(alloc, .{ .name = name, .dims = .{ r, c, 0, 0 }, .ndim = 2, .data = data });
                    }
                }.f;

                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.self_attn.q_proj.weight", .{li}), q_proj_out, d, w.q_proj);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, w.k_proj);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, w.v_proj);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, w.o_proj);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, w.mlp_gate);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, w.mlp_up);
                try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, w.mlp_down);
            },
        }
    }

    try writeSyntheticSafetensorsFile(allocator, dir, io, "model.safetensors", tensors.items);
}

test "L2-4: streaming convert-qwen38 --gptq reduces layer output MSE vs RTN and round-trips cleanly with 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Verify CLI `--gptq` flag parsing
    const parsed_cmd = try cli.parseArgs(&.{
        "convert-qwen38",
        "--teacher-dir",
        "dir_a",
        "--out",
        "out.rfrt",
        "--calib-tokens",
        "32",
        "--gptq",
    });
    switch (parsed_cmd) {
        .convert_qwen38 => |o| {
            try testing.expect(o.use_gptq);
            try testing.expectEqual(@as(usize, 32), o.calib_tokens);
        },
        else => return error.UnexpectedCommand,
    }

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cfg = try k256Qwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x1204_6974);
    defer host.deinit();

    // Inject realistic low-rank correlated embeddings (rank 12) so calibration activations have strong
    // cross-channel covariance where Hessian-guided GPTQ strictly outperforms RTN!
    {
        const d = host.config.hidden_size;
        const v = host.config.vocab_size;
        const rank: usize = 12;
        var prng = std.Random.DefaultPrng.init(0x6974_C0DE);
        const rng = prng.random();
        const basis = try allocator.alloc(f32, rank * d);
        defer allocator.free(basis);
        for (basis) |*b| b.* = (rng.float(f32) * 2.0 - 1.0);
        for (0..v) |tok| {
            var z: [rank]f32 = undefined;
            for (&z) |*zv| zv.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
            for (0..d) |c| {
                var acc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.02;
                for (0..rank) |r| acc += z[r] * basis[r * d + c];
                host.embed_tokens[tok * d + c] = acc;
            }
        }
    }

    const teacher_dir = "zig-out/test_l2_4_hf_dir";
    const rtn_path = "zig-out/test_l2_4_rtn.rfrt";
    const gptq_path = "zig-out/test_l2_4_gptq.rfrt";
    defer {
        Io.Dir.cwd().deleteFile(io, rtn_path) catch {};
        Io.Dir.cwd().deleteFile(io, gptq_path) catch {};
        Io.Dir.cwd().deleteTree(io, teacher_dir) catch {};
    }

    try writeSyntheticQwen38HfDir(allocator, io, teacher_dir, &host);

    const rep_rtn = try qwen38.convertQwen38Streaming(
        allocator,
        io,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        teacher_dir,
        rtn_path,
        .{
            .calib_tokens = 32,
            .coarse_layers = 1,
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .embed_f16 = false,
            .include_coarse_enc_layers = false,
            .is_synthetic_fixture = true,
            .use_gptq = false,
            .log_progress = false,
        },
    );
    try testing.expect(rep_rtn.use_hint8);
    try testing.expect(!rep_rtn.use_gptq);

    const rep_gptq = try qwen38.convertQwen38Streaming(
        allocator,
        io,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        teacher_dir,
        gptq_path,
        .{
            .calib_tokens = 32,
            .coarse_layers = 1,
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .embed_f16 = false,
            .include_coarse_enc_layers = false,
            .is_synthetic_fixture = true,
            .use_gptq = true,
            .log_progress = false,
        },
    );
    try testing.expect(rep_gptq.use_hint8);
    try testing.expect(rep_gptq.use_gptq);

    // Measure exact layer-0 input projection (`L0.in_qkv`) output MSE on the calibration tokens:
    // dequantize RTN vs GPTQ weights from both canonical `.rfrt` files and compare against exact FP32!
    const d = host.config.hidden_size;
    const conv_dim = host.config.convDim();
    const t_cal: usize = 32;
    var cal_tokens: [t_cal]u32 = undefined;
    cal_tokens[0] = 0;
    for (1..t_cal) |i| cal_tokens[i] = @intCast((i * 131 + 17) % host.config.vocab_size);

    const x_norm = try allocator.alloc(f32, t_cal * d);
    defer allocator.free(x_norm);
    const in_norm_w = host.layers[0].linear_attention.input_layernorm;
    for (0..t_cal) |ti| {
        const emb = host.embed_tokens[@as(usize, cal_tokens[ti]) * d ..][0..d];
        var sq: f64 = 0.0;
        for (emb) |ev| sq += @as(f64, ev) * @as(f64, ev);
        const inv_r: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(d)) + @as(f64, host.config.rms_norm_eps)));
        for (0..d) |c| x_norm[ti * d + c] = emb[c] * inv_r * in_norm_w[c];
    }

    const readTensorBytesFromQ38p = struct {
        fn call(alloc: std.mem.Allocator, io_ctx: Io, path: []const u8, name: []const u8) ![]u8 {
            var rdr = try qwen38.Q38pReader.open(alloc, io_ctx, path, true);
            defer rdr.deinit();
            const e = rdr.findTensor(name) orelse return error.MissingTensor;
            try testing.expectEqual(qwen38.Q38pDType.hint8_b256, e.dtype);
            const buf = try alloc.alloc(u8, @intCast(e.byte_len));
            errdefer alloc.free(buf);
            const n = try rdr.file.readPositionalAll(io_ctx, buf, rdr.header.data_offset + e.data_offset);
            try testing.expectEqual(buf.len, n);
            return buf;
        }
    }.call;

    const rtn_packed = try readTensorBytesFromQ38p(allocator, io, rtn_path, "L0.in_qkv");
    defer allocator.free(rtn_packed);
    const gptq_packed = try readTensorBytesFromQ38p(allocator, io, gptq_path, "L0.in_qkv");
    defer allocator.free(gptq_packed);

    const w_rtn = try refract.core.quant.dequantHint8B256Cpu(allocator, rtn_packed, conv_dim, d, refract.core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(w_rtn);
    const w_gptq = try refract.core.quant.dequantHint8B256Cpu(allocator, gptq_packed, conv_dim, d, refract.core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(w_gptq);

    const w_ref = host.layers[0].linear_attention.in_proj_qkv;
    var mse_rtn: f64 = 0.0;
    var mse_gptq: f64 = 0.0;
    for (0..t_cal) |ti| {
        const xr = x_norm[ti * d ..][0..d];
        for (0..conv_dim) |r| {
            var yr: f64 = 0.0;
            var y1: f64 = 0.0;
            var y2: f64 = 0.0;
            for (0..d) |c| {
                const xv: f64 = @floatCast(xr[c]);
                yr += xv * @as(f64, w_ref[r * d + c]);
                y1 += xv * @as(f64, w_rtn[r * d + c]);
                y2 += xv * @as(f64, w_gptq[r * d + c]);
            }
            const d1 = y1 - yr;
            const d2 = y2 - yr;
            mse_rtn += d1 * d1;
            mse_gptq += d2 * d2;
        }
    }
    const denom = @as(f64, @floatFromInt(t_cal * conv_dim));
    mse_rtn /= denom;
    mse_gptq /= denom;
    std.debug.print(
        "\n[L2-4] Streaming --gptq vs RTN (L0.in_qkv): mse_rtn={e:.4} mse_gptq={e:.4} ratio={d:.3}x (-{d:.1}% MSE)\n",
        .{ mse_rtn, mse_gptq, mse_gptq / mse_rtn, (1.0 - mse_gptq / mse_rtn) * 100.0 },
    );
    try testing.expect(mse_gptq < mse_rtn);

    // Verify full Metal direct load & forward pass on the GPTQ `.rfrt` checkpoint (0 leaks)
    var loaded_gptq = try qwen38.loadQ38pToMetal(allocator, io, &device, gptq_path, .{
        .verify_checksum = true,
        .load_hybrid_coarse = true,
        .load_mtp = false,
    });
    defer loaded_gptq.deinit();
    try testing.expect(loaded_gptq.weights.w8a8_prefill != null);

    var sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded_gptq.weights, .{
        .max_seq = 64,
        .max_prefill_chunk = 16,
    });
    defer sess.deinit();
    const out_tok = try sess.prefillGreedy(cal_tokens[0..8]);
    try testing.expect(out_tok < host.config.vocab_size);
}
