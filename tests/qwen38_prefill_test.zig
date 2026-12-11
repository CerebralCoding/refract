const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const metal = refract.metal;
const qwen38 = refract.qwen38;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn tinyQwen38Config(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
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
        .max_position_embeddings = 1024,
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

/// Synthetic Qwen3.8 config matching real `d_k = d_v = 128` and `head_dim = 256`
/// so the fast `simdgroup_float8x8` WY-GDN, `head_dim=256` SWA, and `head_dim=256`
/// Vanilla FlashAttention-2 kernels are exercised directly against exact CPU oracles.
fn hd256Qwen38Config(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const layers = try allocator.alloc(qwen38.LayerType, 2);
    layers[0] = .linear_attention;
    layers[1] = .full_attention;
    return .{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 256,
        .intermediate_size = 256,
        .num_hidden_layers = 2,
        .rms_norm_eps = 1e-6,
        .max_position_embeddings = 1024,
        .num_attention_heads = 2,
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
}

fn readPrivateSliceF32(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    slice: metal.BufferSlice,
    elem_count: usize,
) ![]f32 {
    const byte_len = elem_count * @sizeOf(f32);
    var stage = try device.allocShared(byte_len);
    defer stage.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(slice.buffer, slice.offset, &stage, 0, @intCast(byte_len));
    _ = try cmd.commitAndWait(null, "read_tap_hidden");

    const out = try allocator.alloc(f32, elem_count);
    @memcpy(out, (try stage.asSliceConst(f32))[0..elem_count]);
    return out;
}

// ============================================================================
// QWEN38-PREFILL-1: M=256 Batched Prefill Parity vs Sequential M=1 across
//                   T = 17, 64, 256, 300, 520 (Hybrid PHOTON + Vanilla, FP32
//                   <= 1e-4 & hd128/hd256 fast paths + i8 parity, 0 leaks)
// ============================================================================

test "QWEN38-PREFILL-1: M=256 batched prefill parity vs sequential M=1 across T=17,64,256,300,520 (Hybrid PHOTON & Vanilla)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    // 1. General synthetic 4-layer model across all required prompt lengths T = 17, 64, 256, 300, 520
    {
        const cfg = try tinyQwen38Config(allocator);
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xCAFE_1001);
        defer host.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 32,
            .coarse_chunk_size = 16,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 8,
            .indexer_heads = 2,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xCAFE_1002);
        defer coarse_host.deinit();

        var mw_f32 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw_f32.deinit();
        var cw_f32 = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer cw_f32.deinit();

        const max_t: usize = 520;
        const prompt_full = try allocator.alloc(u32, max_t);
        defer allocator.free(prompt_full);
        for (0..max_t) |i| {
            prompt_full[i] = @intCast((i * 13 + 7) % host.config.vocab_size);
        }
        const follow_toks = [_]u32{ 5, 19, 37 };

        const lengths = [_]usize{ 17, 64, 256, 300, 520 };
        for (lengths) |t_len| {
            const prompt = prompt_full[0..t_len];
            const max_seq = t_len + 16;

            // A. Hybrid PHOTON M=256 batched prefill vs sequential M=1 decodeStep
            var hyb_seq = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &mw_f32,
                &cw_f32,
                hcfg,
                max_seq,
                8,
                16,
            );
            defer hyb_seq.deinit();

            var ref_logits: []const f32 = &.{};
            for (prompt) |tok| {
                ref_logits = try hyb_seq.decodeStep(tok);
            }

            var hyb_bat = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &mw_f32,
                &cw_f32,
                hcfg,
                max_seq,
                8,
                256,
            );
            defer hyb_bat.deinit();

            const bat_logits = try hyb_bat.prefill(prompt);
            try testing.expectEqual(t_len, hyb_bat.pos);
            try testing.expect(maxAbsDiff(bat_logits, ref_logits) <= 1e-4);

            // Verify post-prefill state continuity (SWA ring + GDN state + chunk_accum + prefix K/V)
            for (follow_toks) |ft| {
                const l_ref = try hyb_seq.decodeStep(ft);
                const l_bat = try hyb_bat.decodeStep(ft);
                try testing.expect(maxAbsDiff(l_bat, l_ref) <= 1e-4);
            }

            // B. Vanilla Qwen38 M=256 batched prefill (WY enabled) vs sequential M=1 decodeStep
            var van_seq = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_f32, .{
                .max_seq = max_seq,
                .max_prefill_chunk = 16,
                .kv_precision = .f32,
                .use_wy_prefill = false,
            });
            defer van_seq.deinit();

            var van_ref: []const f32 = &.{};
            for (prompt) |tok| {
                van_ref = try van_seq.decodeStep(tok);
            }

            var van_bat = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_f32, .{
                .max_seq = max_seq,
                .max_prefill_chunk = 256,
                .kv_precision = .f32,
                .use_wy_prefill = true,
            });
            defer van_bat.deinit();

            const van_logits = try van_bat.prefill(prompt);
            try testing.expectEqual(t_len, van_bat.pos);
            try testing.expect(maxAbsDiff(van_logits, van_ref) <= 1e-4);

            for (follow_toks) |ft| {
                const l_ref = try van_seq.decodeStep(ft);
                const l_bat = try van_bat.decodeStep(ft);
                try testing.expect(maxAbsDiff(l_bat, l_ref) <= 1e-4);
            }
        }
    }

    // 2. Real Qwen3.8 head dimensions (d_k=d_v=128, head_dim=256) exercising the fast
    //    simdgroup_float8x8 WY-GDN, float4 hd256 SWA, and simdgroup_float8x8 hd256 Vanilla SDPA!
    {
        const cfg256 = try hd256Qwen38Config(allocator);
        var host256 = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg256, 0xCAFE_2002);
        defer host256.deinit();

        const hcfg256 = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 32,
            .coarse_chunk_size = 16,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 16,
            .indexer_heads = 2,
        };
        var coarse256 = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host256.config.hidden_size, hcfg256, 0xCAFE_2003);
        defer coarse256.deinit();

        var mw_f32 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host256, .f32, .private);
        defer mw_f32.deinit();
        var cw_f32 = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse256, .private);
        defer cw_f32.deinit();

        var prompt_buf: [275]u32 = undefined;
        for (0..prompt_buf.len) |i| {
            prompt_buf[i] = @intCast((i * 11 + 3) % host256.config.vocab_size);
        }

        // FP32 Hybrid PHOTON (d_k=d_v=128 WY MMA + hd256 SWA) vs CPU FP64 oracle
        var hyb_cpu = try qwen38.Qwen38HybridPhotonCpu.init(allocator, &host256, &coarse256, hcfg256);
        defer hyb_cpu.deinit();
        const hyb_cpu_logits = try hyb_cpu.prefill(&prompt_buf);

        var hyb_gpu = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw_f32,
            &cw_f32,
            hcfg256,
            320,
            8,
            256,
        );
        defer hyb_gpu.deinit();
        const hyb_gpu_logits = try hyb_gpu.prefill(&prompt_buf);
        try testing.expect(maxAbsDiff(hyb_gpu_logits, hyb_cpu_logits) <= 1e-4);

        const hyb_cpu_next = try hyb_cpu.decodeStep(17);
        const hyb_gpu_next = try hyb_gpu.decodeStep(17);
        try testing.expect(maxAbsDiff(hyb_gpu_next, hyb_cpu_next) <= 1e-4);

        // FP32 Vanilla (d_k=d_v=128 WY MMA + hd256 FlashAttention-2 MMA) vs CPU FP64 oracle
        var van_cpu = try qwen38.Qwen38CpuSession.init(allocator, &host256, 320);
        defer van_cpu.deinit();
        const van_cpu_logits = try van_cpu.prefill(&prompt_buf);

        var van_gpu = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_f32, .{
            .max_seq = 320,
            .max_prefill_chunk = 256,
            .kv_precision = .f32,
            .use_wy_prefill = true,
        });
        defer van_gpu.deinit();
        const van_gpu_logits = try van_gpu.prefill(&prompt_buf);
        try testing.expect(maxAbsDiff(van_gpu_logits, van_cpu_logits) <= 1e-4);

        const van_cpu_next = try van_cpu.decodeStep(17);
        const van_gpu_next = try van_gpu.decodeStep(17);
        try testing.expect(maxAbsDiff(van_gpu_next, van_cpu_next) <= 1e-4);

        // INT8 KV Vanilla hd256 FlashAttention-2 MMA vs sequential M=1 INT8 KV
        var van_kvi8_seq = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_f32, .{
            .max_seq = 320,
            .max_prefill_chunk = 16,
            .kv_precision = .i8,
            .use_wy_prefill = false,
        });
        defer van_kvi8_seq.deinit();
        var kvi8_ref: []const f32 = &.{};
        for (prompt_buf) |tok| kvi8_ref = try van_kvi8_seq.decodeStep(tok);

        var van_kvi8_bat = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_f32, .{
            .max_seq = 320,
            .max_prefill_chunk = 256,
            .kv_precision = .i8,
            .use_wy_prefill = true,
        });
        defer van_kvi8_bat.deinit();
        const kvi8_bat = try van_kvi8_bat.prefill(&prompt_buf);
        try testing.expect(maxAbsDiff(kvi8_bat, kvi8_ref) <= 1e-4);

        // i8-nax16 (W8A16 NAX + fused WY-GDN f16out + fused sigmoid_gate_to_f16) parity <= 5e-3 vs sequential M=1 i8
        var mw_i8 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host256, .i8, .private);
        defer mw_i8.deinit();

        var hyb_i8_seq = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw_i8,
            &cw_f32,
            hcfg256,
            320,
            8,
            16,
        );
        defer hyb_i8_seq.deinit();
        var i8_ref: []const f32 = &.{};
        for (prompt_buf) |tok| i8_ref = try hyb_i8_seq.decodeStep(tok);

        var hyb_i8_bat = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw_i8,
            &cw_f32,
            hcfg256,
            320,
            8,
            256,
        );
        defer hyb_i8_bat.deinit();
        const i8_bat = try hyb_i8_bat.prefill(&prompt_buf);
        try testing.expect(maxAbsDiff(i8_bat, i8_ref) <= 5e-3);
    }
}

// ============================================================================
// QWEN38-PREFILL-2: setHiddenTapLayers ([1, 3]) Exact Verification vs CPU
//                   Oracle During Prefill, Decode, & verifyDraftTokens (0 leaks)
// ============================================================================

test "QWEN38-PREFILL-2: setHiddenTapLayers exact verification vs CPU oracle during prefill, decode, and verifyDraftTokens" {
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
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0xCAFE_3003);
    defer host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 16,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0xCAFE_3004);
    defer coarse_host.deinit();

    var mw_f32 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
    defer mw_f32.deinit();
    var cw_f32 = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
    defer cw_f32.deinit();

    // Non-owning 2-layer prefix view of `host` so CPU oracle gives exact layer-1 hidden state!
    var host_l2 = host;
    host_l2.config.num_hidden_layers = 2;
    host_l2.config.layer_types = host.config.layer_types[0..2];
    host_l2.layers = host.layers[0..2];

    const d = host.config.hidden_size;
    const tap_layers = [_]u16{ 1, 3 };
    const num_taps = tap_layers.len;
    const prefill_toks = [_]u32{ 2, 5, 9, 13, 17, 21, 25, 29, 33, 37 }; // 10 tokens (crosses 2 chunk boundaries!)
    const decode_tok: u32 = 41;
    const verify_toks = [_]u32{ 43, 47, 51, 55, 59 }; // M = 5 (crosses chunk boundary at 12!)

    // A. Vanilla Qwen38MetalSession hidden taps
    {
        var sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_f32, .{
            .max_seq = 64,
            .max_prefill_chunk = 32,
            .kv_precision = .f32,
            .use_wy_prefill = true,
            .max_verify_tokens = 8,
        });
        defer sess.deinit();

        // Disabled by default -> null
        try testing.expect(sess.tappedHiddenSlice(0) == null);
        try testing.expect(sess.tappedHiddenRange(1) == null);
        // Validation guards
        try testing.expectError(error.InvalidConfig, sess.setHiddenTapLayers(&.{4}));
        const too_many = [_]u16{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        try testing.expectError(error.InvalidConfig, sess.setHiddenTapLayers(&too_many));

        try sess.setHiddenTapLayers(&tap_layers);

        var cpu_l2 = try qwen38.Qwen38CpuSession.init(allocator, &host_l2, 64);
        defer cpu_l2.deinit();
        var cpu_l4 = try qwen38.Qwen38CpuSession.init(allocator, &host, 64);
        defer cpu_l4.deinit();

        // 1) Prefill (10 tokens)
        const expected_pf = try allocator.alloc(f32, prefill_toks.len * num_taps * d);
        defer allocator.free(expected_pf);
        for (prefill_toks, 0..) |tok, ti| {
            _ = try cpu_l2.decodeStep(tok);
            _ = try cpu_l4.decodeStep(tok);
            const row_base = ti * num_taps * d;
            @memcpy(expected_pf[row_base .. row_base + d], cpu_l2.hidden);
            @memcpy(expected_pf[row_base + d .. row_base + 2 * d], cpu_l4.hidden);
        }

        _ = try sess.prefill(&prefill_toks);
        const pf_range = sess.tappedHiddenRange(prefill_toks.len).?;
        const got_pf = try readPrivateSliceF32(allocator, &device, pf_range, prefill_toks.len * num_taps * d);
        defer allocator.free(got_pf);
        try testing.expect(maxAbsDiff(got_pf, expected_pf) <= 1e-4);
        try testing.expect(sess.tappedHiddenRange(prefill_toks.len + 1) == null);

        // Spot-check tappedHiddenSlice on final prompt token
        const last_slice = sess.tappedHiddenSlice(prefill_toks.len - 1).?;
        const got_last = try readPrivateSliceF32(allocator, &device, last_slice, num_taps * d);
        defer allocator.free(got_last);
        try testing.expect(maxAbsDiff(got_last, expected_pf[(prefill_toks.len - 1) * num_taps * d ..]) <= 1e-4);

        // 2) Decode (1 token)
        _ = try cpu_l2.decodeStep(decode_tok);
        _ = try cpu_l4.decodeStep(decode_tok);
        const expected_dec = try allocator.alloc(f32, num_taps * d);
        defer allocator.free(expected_dec);
        @memcpy(expected_dec[0..d], cpu_l2.hidden);
        @memcpy(expected_dec[d .. 2 * d], cpu_l4.hidden);

        _ = try sess.decodeStep(decode_tok);
        const dec_slice = sess.tappedHiddenSlice(0).?;
        const got_dec = try readPrivateSliceF32(allocator, &device, dec_slice, num_taps * d);
        defer allocator.free(got_dec);
        try testing.expect(maxAbsDiff(got_dec, expected_dec) <= 1e-4);
        try testing.expect(sess.tappedHiddenSlice(1) == null);

        // 3) verifyDraftTokens (M = 5)
        const expected_ver = try allocator.alloc(f32, verify_toks.len * num_taps * d);
        defer allocator.free(expected_ver);
        for (verify_toks, 0..) |tok, ti| {
            _ = try cpu_l2.decodeStep(tok);
            _ = try cpu_l4.decodeStep(tok);
            const row_base = ti * num_taps * d;
            @memcpy(expected_ver[row_base .. row_base + d], cpu_l2.hidden);
            @memcpy(expected_ver[row_base + d .. row_base + 2 * d], cpu_l4.hidden);
        }

        _ = try sess.verifyDraftTokens(&verify_toks);
        const ver_range = sess.tappedHiddenRange(verify_toks.len).?;
        const got_ver = try readPrivateSliceF32(allocator, &device, ver_range, verify_toks.len * num_taps * d);
        defer allocator.free(got_ver);
        try testing.expect(maxAbsDiff(got_ver, expected_ver) <= 1e-4);

        // Disable tapping -> null again
        try sess.setHiddenTapLayers(&.{});
        try testing.expect(sess.tappedHiddenRange(1) == null);
    }

    // B. Hybrid PHOTON Qwen38HybridPhotonSession hidden taps
    {
        var sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &mw_f32,
            &cw_f32,
            hcfg,
            64,
            8,
            32,
        );
        defer sess.deinit();

        try testing.expect(sess.tappedHiddenSlice(0) == null);
        try testing.expectError(error.InvalidConfig, sess.setHiddenTapLayers(&.{4}));
        // Grow/reconfigure taps cleanly (1 -> 4 -> 2) with zero leaks
        try sess.setHiddenTapLayers(&.{1});
        try sess.setHiddenTapLayers(&.{ 0, 1, 2, 3 });
        try sess.setHiddenTapLayers(&tap_layers);

        var cpu_l2 = try qwen38.Qwen38HybridPhotonCpu.init(allocator, &host_l2, &coarse_host, hcfg);
        defer cpu_l2.deinit();
        var cpu_l4 = try qwen38.Qwen38HybridPhotonCpu.init(allocator, &host, &coarse_host, hcfg);
        defer cpu_l4.deinit();

        // 1) Prefill (10 tokens crossing coarse chunk boundaries!)
        const expected_pf = try allocator.alloc(f32, prefill_toks.len * num_taps * d);
        defer allocator.free(expected_pf);
        for (prefill_toks, 0..) |tok, ti| {
            _ = try cpu_l2.decodeStep(tok);
            _ = try cpu_l4.decodeStep(tok);
            const row_base = ti * num_taps * d;
            @memcpy(expected_pf[row_base .. row_base + d], cpu_l2.hidden);
            @memcpy(expected_pf[row_base + d .. row_base + 2 * d], cpu_l4.hidden);
        }

        _ = try sess.prefill(&prefill_toks);
        const pf_range = sess.tappedHiddenRange(prefill_toks.len).?;
        const got_pf = try readPrivateSliceF32(allocator, &device, pf_range, prefill_toks.len * num_taps * d);
        defer allocator.free(got_pf);
        try testing.expect(maxAbsDiff(got_pf, expected_pf) <= 1e-4);

        // 2) Decode (1 token)
        _ = try cpu_l2.decodeStep(decode_tok);
        _ = try cpu_l4.decodeStep(decode_tok);
        const expected_dec = try allocator.alloc(f32, num_taps * d);
        defer allocator.free(expected_dec);
        @memcpy(expected_dec[0..d], cpu_l2.hidden);
        @memcpy(expected_dec[d .. 2 * d], cpu_l4.hidden);

        _ = try sess.decodeStep(decode_tok);
        const dec_slice = sess.tappedHiddenSlice(0).?;
        const got_dec = try readPrivateSliceF32(allocator, &device, dec_slice, num_taps * d);
        defer allocator.free(got_dec);
        try testing.expect(maxAbsDiff(got_dec, expected_dec) <= 1e-4);

        // 3) verifyDraftTokens (M = 5 crossing coarse chunk boundary!)
        const expected_ver = try allocator.alloc(f32, verify_toks.len * num_taps * d);
        defer allocator.free(expected_ver);
        for (verify_toks, 0..) |tok, ti| {
            _ = try cpu_l2.decodeStep(tok);
            _ = try cpu_l4.decodeStep(tok);
            const row_base = ti * num_taps * d;
            @memcpy(expected_ver[row_base .. row_base + d], cpu_l2.hidden);
            @memcpy(expected_ver[row_base + d .. row_base + 2 * d], cpu_l4.hidden);
        }

        _ = try sess.verifyDraftTokens(&verify_toks);
        const ver_range = sess.tappedHiddenRange(verify_toks.len).?;
        const got_ver = try readPrivateSliceF32(allocator, &device, ver_range, verify_toks.len * num_taps * d);
        defer allocator.free(got_ver);
        try testing.expect(maxAbsDiff(got_ver, expected_ver) <= 1e-4);

        // Verify invalid setHiddenTapLayers calls leave active tap configuration intact
        try testing.expectError(error.InvalidConfig, sess.setHiddenTapLayers(&.{@intCast(cfg.num_hidden_layers)}));
        try testing.expectError(error.InvalidConfig, sess.setHiddenTapLayers(&.{ 0, 1, 2, 3, 0, 1, 2, 3, 0 }));
        try testing.expect(sess.tappedHiddenRange(verify_toks.len) != null);
    }

    // Negative guard regression checks for encodeSwaPrefill & encodeChunkMeansBatch
    {
        var dummy = try device.allocPrivate(256 * @sizeOf(f32));
        defer dummy.deinit();
        const s = metal.BufferSlice.whole(&dummy);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        try testing.expectError(
            error.InvalidThreadgroupSize,
            qwen38_kernels.encodeSwaPrefill(&enc, s, s, s, s, s, s, s, s, 4, 2, 16, 16, 0, 24, 4, 2, 512),
        );
        try testing.expectError(
            error.InvalidThreadgroupSize,
            qwen38_kernels.encodeSwaPrefill(&enc, s, s, s, s, s, s, s, s, 4, 2, 0, 16, 0, 24, 4, 2, 64),
        );
        try testing.expectError(
            error.InvalidThreadgroupSize,
            qwen38_kernels.encodeSwaPrefill(&enc, s, s, s, s, s, s, s, s, 4, 2, 16, 16, 0, 0, 4, 2, 64),
        );
        try testing.expectError(
            error.InvalidThreadgroupSize,
            qwen38_kernels.encodeChunkMeansBatch(&enc, s, s, s, 16, 64, 0, 0, 0, 1, false),
        );
        enc.end();
    }
}

// ============================================================================
// QWEN38-PREFILL-3: Live Qwen/Qwen3.5-0.8B M=256 Prefill Parity (16/16 Greedy
//                   Match vs Sequential) & Prefill Speedup (0 leaks)
// ============================================================================

test "QWEN38-PREFILL-3: live Qwen/Qwen3.5-0.8B M=256 prefill parity (16/16 greedy match) and speedup" {
    const allocator = testing.allocator;
    const io = testing.io;

    const q38p_path = "zig-out/models/qwen35-0.8b-photon-i8.q38p";
    const tok_path = "zig-out/hf-cache/Qwen3.5-0.8B/tokenizer.json";
    std.Io.Dir.cwd().access(io, q38p_path, .{}) catch return error.SkipZigTest;
    std.Io.Dir.cwd().access(io, tok_path, .{}) catch return error.SkipZigTest;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, q38p_path, .{
        .verify_checksum = false,
        .load_hybrid_coarse = true,
        .load_mtp = false,
    });
    defer loaded.deinit();

    const tok_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .limited(32 * 1024 * 1024));
    defer allocator.free(tok_bytes);
    var tok = try refract.model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer tok.deinit();

    const seed_ids = try tok.encode(allocator, "The capital of France is Paris. Gated DeltaNet and sliding-window attention combine O(1) recurrent state with bounded local context. ");
    defer allocator.free(seed_ids);
    try testing.expect(seed_ids.len > 0);

    // Build a 512-token prompt so M=256 runs 2 full macro-chunks vs 32 chunks at M=16.
    const prompt_len: usize = 512;
    const prompt = try allocator.alloc(u32, prompt_len);
    defer allocator.free(prompt);
    for (0..prompt_len) |i| prompt[i] = seed_ids[i % seed_ids.len];

    const gen_len: usize = 16;
    const max_seq: usize = prompt_len + gen_len + 16;
    const cw = &loaded.coarse_weights.?;

    // 1. Hybrid PHOTON: M=16 baseline vs M=256 turbo prefill
    var hyb_m16 = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
        allocator,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        &loaded.weights,
        cw,
        loaded.hcfg,
        max_seq,
        8,
        16,
    );
    defer hyb_m16.deinit();

    // Warm up then time M=16
    _ = try hyb_m16.prefillGreedy(prompt[0..32]);
    try hyb_m16.reset();
    const t0_m16 = metal.profiler.hostTimeNs();
    var m16_toks: [gen_len]u32 = undefined;
    var cur = try hyb_m16.prefillGreedy(prompt);
    const hyb_m16_ns = metal.profiler.hostTimeNs() -| t0_m16;
    m16_toks[0] = cur;
    for (1..gen_len) |i| {
        cur = try hyb_m16.decodeGreedy(cur);
        m16_toks[i] = cur;
    }

    var hyb_m256 = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
        allocator,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        &loaded.weights,
        cw,
        loaded.hcfg,
        max_seq,
        8,
        256,
    );
    defer hyb_m256.deinit();

    _ = try hyb_m256.prefillGreedy(prompt[0..32]);
    try hyb_m256.reset();
    const t0_m256 = metal.profiler.hostTimeNs();
    var m256_toks: [gen_len]u32 = undefined;
    cur = try hyb_m256.prefillGreedy(prompt);
    const hyb_m256_ns = metal.profiler.hostTimeNs() -| t0_m256;
    m256_toks[0] = cur;
    for (1..gen_len) |i| {
        cur = try hyb_m256.decodeGreedy(cur);
        m256_toks[i] = cur;
    }

    var matches: usize = 0;
    for (0..gen_len) |i| {
        if (m16_toks[i] == m256_toks[i]) matches += 1;
    }
    try testing.expectEqual(gen_len, matches);

    // 2. Vanilla M=256 (with hd256 FlashAttention-2 + WY MMA) vs sequential M=1 on 64-token slice
    const van_prompt = prompt[0..64];
    var van_seq = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = 128,
        .max_prefill_chunk = 16,
        .kv_precision = .i8,
        .use_wy_prefill = false,
    });
    defer van_seq.deinit();
    var van_seq_tok: u32 = 0;
    for (van_prompt) |pt| van_seq_tok = try van_seq.decodeGreedy(pt);
    var van_seq_out: [gen_len]u32 = undefined;
    van_seq_out[0] = van_seq_tok;
    for (1..gen_len) |i| {
        van_seq_tok = try van_seq.decodeGreedy(van_seq_tok);
        van_seq_out[i] = van_seq_tok;
    }

    var van_bat = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = 128,
        .max_prefill_chunk = 256,
        .kv_precision = .i8,
        .use_wy_prefill = true,
    });
    defer van_bat.deinit();
    var van_bat_tok = try van_bat.prefillGreedy(van_prompt);
    var van_bat_out: [gen_len]u32 = undefined;
    van_bat_out[0] = van_bat_tok;
    for (1..gen_len) |i| {
        van_bat_tok = try van_bat.decodeGreedy(van_bat_tok);
        van_bat_out[i] = van_bat_tok;
    }
    try testing.expectEqualSlices(u32, &van_seq_out, &van_bat_out);

    const m16_tps = (@as(f64, @floatFromInt(prompt_len)) * 1e9) / @as(f64, @floatFromInt(@max(hyb_m16_ns, 1)));
    const m256_tps = (@as(f64, @floatFromInt(prompt_len)) * 1e9) / @as(f64, @floatFromInt(@max(hyb_m256_ns, 1)));
    const speedup = m256_tps / @max(m16_tps, 1e-6);

    // 3. On-GPU unified single-store HINT8 (`I8-H256-B256F`) prefill + decode check on live Qwen3.5-0.8B (0 leaks!)
    var w8a8_tps: f64 = 0.0;
    var w8a8_matches: usize = 0;
    if (int8_kernels.hasW8A8Nax()) {
        const vram_before_hint8 = device.accounting.totalAllocatedBytes();
        try loaded.weights.prepareW8A8PrefillWeights(&device, &qwen38_kernels);
        const vram_after_hint8 = device.accounting.totalAllocatedBytes();
        // Single-store HINT8 releases original per-row weights in-place (must stay well below 1.15x, not 2x!).
        try testing.expect(@as(f64, @floatFromInt(vram_after_hint8)) / @as(f64, @floatFromInt(vram_before_hint8)) < 1.15);
        var hyb_w8 = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &loaded.weights,
            cw,
            loaded.hcfg,
            max_seq,
            8,
            256,
        );
        defer hyb_w8.deinit();
        _ = try hyb_w8.prefillGreedy(prompt[0..64]);
        try hyb_w8.reset();
        const t0_w8 = metal.profiler.hostTimeNs();
        var w8_toks: [gen_len]u32 = undefined;
        var w8_cur = try hyb_w8.prefillGreedy(prompt);
        const hyb_w8_ns = metal.profiler.hostTimeNs() -| t0_w8;
        w8_toks[0] = w8_cur;
        for (1..gen_len) |i| {
            w8_cur = try hyb_w8.decodeGreedy(w8_cur);
            w8_toks[i] = w8_cur;
        }
        for (0..gen_len) |i| {
            if (w8_toks[i] == m16_toks[i]) w8a8_matches += 1;
        }
        w8a8_tps = (@as(f64, @floatFromInt(prompt_len)) * 1e9) / @as(f64, @floatFromInt(@max(hyb_w8_ns, 1)));
        try testing.expect(w8a8_tps > m16_tps);
    }

    std.debug.print(
        "\n[QWEN38-PREFILL-3 LIVE Qwen3.5-0.8B (T={d})]\n" ++
            "  Hybrid PHOTON M=16: {d:.1} tok/s vs M=256 (W8A16): {d:.1} tok/s ({d:.2}x speedup, {d}/{d} greedy match)\n" ++
            "  Hybrid PHOTON M=256 (W8A8): {d:.1} tok/s ({d}/{d} greedy match vs M=16)\n" ++
            "  Vanilla M=256 vs seq M=1: 16/16 greedy match\n",
        .{ prompt_len, m16_tps, m256_tps, speedup, matches, gen_len, w8a8_tps, w8a8_matches, gen_len },
    );
    try testing.expect(m256_tps > m16_tps);
}
