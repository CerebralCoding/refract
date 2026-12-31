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

    const q38p_path = "zig-out/models/qwen35-0.8b-hint8.rfrt";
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

// ============================================================================
// QWEN38-PERF-P2: Stacked W8A8 NAX Bit-Exact Parity, Deferred Snapshot +
//                 Parallel 48-Layer GDN Rollback Parity, & Live 27B Shape
//                 Micro-Benchmarks (in_proj_bank, qkv_bank, mlp_gate_up_bank,
//                 lm_head M=1..8) with 0 Leaks
// ============================================================================

fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    var s: u64 = seed;
    for (dst) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const bits: u32 = @truncate(s >> 33);
        const u = @as(f32, @floatFromInt(bits)) / @as(f32, @floatFromInt(@as(u32, 0x7FFF_FFFF)));
        v.* = (u * 2.0 - 1.0) * scale;
    }
}

fn timeGpuUs(device: *metal.Device, comptime encodeFn: anytype, ctx: anytype, warmup: usize, iters: usize) !f64 {
    for (0..warmup) |_| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try encodeFn(&enc, ctx);
        enc.end();
        _ = try cmd.commitAndWait(null, "p2_warmup");
    }
    var samples: [16]f64 = undefined;
    const n = @min(iters, samples.len);
    for (0..n) |i| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();
        try encodeFn(&enc, ctx);
        enc.end();
        const sample = try cmd.commitAndWait(null, "p2_bench");
        const ns = if (sample.gpu_timestamps_valid and sample.gpu_duration_ns > 0) sample.gpu_duration_ns else sample.host_submit_to_complete_ns;
        samples[i] = @as(f64, @floatFromInt(ns)) / 1000.0;
    }
    std.mem.sort(f64, samples[0..n], {}, std.sort.asc(f64));
    return samples[n / 2];
}

test "QWEN38-PERF-P2: stacked W8A8 NAX parity, deferred snapshot + parallel rollback parity, and 27B kernel benchmarks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_buffers = device.accounting.live_buffer_count;

    {
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer qwen38_kernels.deinit();
        var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_kernels.deinit();

        // 1. Stacked W8A8 NAX bit-exact parity across M=5 (Narrow), M=73 (Layout-S boundary),
        //    M=256 (Layout-S), unaligned N=48 splits, 2/3/4 slices, and out_mode=0 & 1!
        if (int8_kernels.hasW8A8Nax() and int8_kernels.hasW8A8Stacked()) {
            const Case = struct {
                m: usize,
                k: usize,
                num_slices: usize,
                rows: [4]usize,
            };
            const cases = [_]Case{
                .{ .m = 5, .k = 512, .num_slices = 4, .rows = .{ 384, 384, 48, 48 } },
                .{ .m = 256, .k = 512, .num_slices = 4, .rows = .{ 384, 384, 48, 48 } },
                .{ .m = 5, .k = 256, .num_slices = 4, .rows = .{ 17, 31, 48, 19 } },
                .{ .m = 73, .k = 256, .num_slices = 4, .rows = .{ 17, 31, 48, 19 } },
                .{ .m = 5, .k = 512, .num_slices = 3, .rows = .{ 384, 64, 64, 0 } },
                .{ .m = 256, .k = 512, .num_slices = 3, .rows = .{ 384, 64, 64, 0 } },
                .{ .m = 5, .k = 512, .num_slices = 2, .rows = .{ 512, 512, 0, 0 } },
                .{ .m = 256, .k = 512, .num_slices = 2, .rows = .{ 512, 512, 0, 0 } },
            };

            const seed = metal.int8_kernels.default_hadamard_seed;
            for (cases, 0..) |tc, ci| {
                const k = tc.k;
                const m = tc.m;
                const num_blocks = k / metal.int8_kernels.w8a8_hadamard_block_size;

                const x_host = try allocator.alloc(f32, m * k);
                defer allocator.free(x_host);
                fillDeterministicF32(x_host, 0xA100 +% ci * 17, 0.5);

                var x_f32_buf = try device.allocShared(m * k * @sizeOf(f32));
                defer x_f32_buf.deinit();
                try x_f32_buf.writeSlice(f32, x_host);

                var x_i8_buf = try device.allocPrivate(m * k * @sizeOf(i8));
                defer x_i8_buf.deinit();
                var x_sc_buf = try device.allocPrivate(m * num_blocks * @sizeOf(f32));
                defer x_sc_buf.deinit();

                var packed_arr: [4]metal.int8_kernels.W8A8HadamardMatrix = undefined;
                var packed_ptrs: [4]*const metal.int8_kernels.W8A8HadamardMatrix = undefined;
                var built: usize = 0;
                defer for (0..built) |si| packed_arr[si].deinit();

                var total_n: usize = 0;
                for (0..tc.num_slices) |si| {
                    const n_s = tc.rows[si];
                    total_n += n_s;
                    const w_f32 = try allocator.alloc(f32, n_s * k);
                    defer allocator.free(w_f32);
                    fillDeterministicF32(w_f32, 0xB200 +% ci * 101 +% si * 19, 0.25);
                    packed_arr[si] = try metal.int8_kernels.packWeightsW8A8HadamardB256(allocator, w_f32, n_s, k, seed);
                    packed_ptrs[si] = &packed_arr[si];
                    built += 1;
                }

                var bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, packed_ptrs[0..tc.num_slices], .private);
                defer bank.deinit();

                var ref_outs: [4]metal.Buffer = undefined;
                var stk_outs: [4]metal.Buffer = undefined;
                var outs_built: usize = 0;
                defer for (0..outs_built) |si| {
                    stk_outs[si].deinit();
                    ref_outs[si].deinit();
                };
                for (0..tc.num_slices) |si| {
                    ref_outs[si] = try device.allocShared(m * tc.rows[si] * @sizeOf(f32));
                    stk_outs[si] = try device.allocShared(m * tc.rows[si] * @sizeOf(f32));
                    outs_built += 1;
                }
                var contig_out = try device.allocShared(m * total_n * @sizeOf(f32));
                defer contig_out.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                try int8_kernels.encodeFwhtQuantizeI8B256(
                    &enc,
                    metal.BufferSlice.whole(&x_f32_buf),
                    metal.BufferSlice.whole(&x_i8_buf),
                    metal.BufferSlice.whole(&x_sc_buf),
                    m,
                    k,
                    seed,
                );
                enc.memoryBarrier();

                // Reference: separate W8A8 NAX dispatches
                for (0..tc.num_slices) |si| {
                    const view = bank.sliceAsW8A8(si);
                    try int8_kernels.encodeMatmulI8W8A8HadamardB256(
                        &enc,
                        metal.BufferSlice.whole(&x_i8_buf),
                        metal.BufferSlice.whole(&x_sc_buf),
                        view.weightsSlice(),
                        view.scalesSlice(),
                        null,
                        metal.BufferSlice.whole(&ref_outs[si]),
                        m,
                        view.rows,
                        k,
                    );
                }

                // Stacked multi-output (out_mode = 0)
                try int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
                    &enc,
                    metal.BufferSlice.whole(&x_i8_buf),
                    metal.BufferSlice.whole(&x_sc_buf),
                    metal.BufferSlice.whole(&bank.weights),
                    metal.BufferSlice.whole(&bank.scales),
                    metal.BufferSlice.whole(&stk_outs[0]),
                    if (tc.num_slices > 1) metal.BufferSlice.whole(&stk_outs[1]) else null,
                    if (tc.num_slices > 2) metal.BufferSlice.whole(&stk_outs[2]) else null,
                    if (tc.num_slices > 3) metal.BufferSlice.whole(&stk_outs[3]) else null,
                    m,
                    k,
                    tc.num_slices,
                    bank.slice_rows,
                    bank.scale_elem_offsets,
                    false,
                );

                // Stacked contiguous output (out_mode = 1)
                try int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
                    &enc,
                    metal.BufferSlice.whole(&x_i8_buf),
                    metal.BufferSlice.whole(&x_sc_buf),
                    metal.BufferSlice.whole(&bank.weights),
                    metal.BufferSlice.whole(&bank.scales),
                    metal.BufferSlice.whole(&contig_out),
                    null,
                    null,
                    null,
                    m,
                    k,
                    tc.num_slices,
                    bank.slice_rows,
                    bank.scale_elem_offsets,
                    true,
                );

                enc.end();
                _ = try cmd.commitAndWait(null, "p2_stacked_parity");

                const contig_slice = try contig_out.asSliceConst(f32);
                var col_off: usize = 0;
                for (0..tc.num_slices) |si| {
                    const n_s = tc.rows[si];
                    const r_sl = try ref_outs[si].asSliceConst(f32);
                    const s_sl = try stk_outs[si].asSliceConst(f32);
                    const diff = maxAbsDiff(r_sl, s_sl);
                    try testing.expect(diff <= 1e-5);
                    for (0..m) |row| {
                        const c_row = contig_slice[row * total_n + col_off .. row * total_n + col_off + n_s];
                        const r_row = r_sl[row * n_s .. (row + 1) * n_s];
                        try testing.expect(maxAbsDiff(c_row, r_row) <= 1e-5);
                    }
                    col_off += n_s;
                }
            }
        }

        // 2. Deferred snapshotState() + parallel 48-layer restoreAndReplay 0.0 bit-exact parity
        //    across Hybrid PHOTON (.exact & .coarse) AND Vanilla (with HINT8 stacked W8A8)!
        {
            const cfg256 = try hd256Qwen38Config(allocator);
            var host256 = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg256, 0xCAFE_5501);
            defer host256.deinit();

            const hcfg_exact = qwen38.Qwen38HybridPhotonConfig{
                .recall_mode = .exact,
                .recall_block_size = 16,
                .recall_local_blocks = 1,
                .recall_top_k = 2,
                .swa_window = 32,
                .coarse_chunk_size = 16,
                .prefix_len = 2,
                .coarse_enc_layers = 1,
                .sparse_recall_top_k = 2,
                .indexer_dim = 16,
                .indexer_heads = 2,
            };
            const hcfg_coarse = qwen38.Qwen38HybridPhotonConfig{
                .recall_mode = .coarse,
                .swa_window = 32,
                .coarse_chunk_size = 16,
                .prefix_len = 2,
                .coarse_enc_layers = 1,
                .sparse_recall_top_k = 2,
                .indexer_dim = 16,
                .indexer_heads = 2,
            };
            var coarse256 = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host256.config.hidden_size, hcfg_coarse, 0xCAFE_5502);
            defer coarse256.deinit();

            var mw_i8 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host256, .i8, .private);
            defer mw_i8.deinit();
            if (int8_kernels.hasW8A8Nax()) {
                try mw_i8.prepareW8A8PrefillWeights(&device, &qwen38_kernels);
            }
            var cw_f32 = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse256, .private);
            defer cw_f32.deinit();

            const prompt = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55 };
            const draft = [_]u32{ 2, 4, 6, 8 };
            const follow_tok: u32 = 13;

            // A. Vanilla deferred snapshot + parallel rollback across accept_cnt = 0, 1, 3, 4
            //    (acc_n = 0, 3, 4 are 0.0 ULP bit-exact; acc_n = 1 compares M=4 W8A8 NAX vs M=1 FP32 GEMV <= 2e-3)
            for ([_]usize{ 0, 1, 3, 4 }) |acc_n| {
                var ref = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, .{
                    .max_seq = 64,
                    .max_prefill_chunk = 32,
                    .kv_precision = .f32,
                    .use_wy_prefill = false,
                    .max_verify_tokens = 8,
                });
                defer ref.deinit();
                _ = try ref.prefill(&prompt);
                if (acc_n == 1) {
                    _ = try ref.decodeStep(draft[0]);
                } else if (acc_n > 1) {
                    _ = try ref.verifyDraftTokens(draft[0..acc_n]);
                }
                const ref_logits = try allocator.dupe(f32, try ref.decodeStep(follow_tok));
                defer allocator.free(ref_logits);

                var spec = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, .{
                    .max_seq = 64,
                    .max_prefill_chunk = 32,
                    .kv_precision = .f32,
                    .use_wy_prefill = false,
                    .max_verify_tokens = 8,
                });
                defer spec.deinit();
                _ = try spec.prefill(&prompt);

                // Deferred snapshot: zero GPU sync, pending flag set
                try spec.snapshotState();
                try testing.expect(spec.pending_snapshot_capture);

                // No-op restore while pending (no verify ran yet)
                try spec.restoreStateTo(0);
                try testing.expect(!spec.pending_snapshot_capture);
                try testing.expectEqual(prompt.len, spec.pos);

                // Real speculative verify + parallel rollback
                try spec.snapshotState();
                try testing.expect(spec.pending_snapshot_capture);
                _ = try spec.verifyDraftTokens(&draft);
                try testing.expect(!spec.pending_snapshot_capture);
                try spec.restoreStateTo(acc_n);
                try testing.expectEqual(prompt.len + acc_n, spec.pos);

                const spec_logits = try spec.decodeStep(follow_tok);
                const diff = maxAbsDiff(spec_logits, ref_logits);
                if (acc_n == 1) {
                    try testing.expect(diff <= 2e-3);
                } else if (acc_n == 0 or acc_n == draft.len) {
                    try testing.expectEqual(@as(f32, 0.0), diff);
                } else {
                    try testing.expect(diff <= 1e-5);
                }
            }

            // ExternalQwen38Drafter pattern: snapshotState() -> decodeStep() x3 -> restoreStateTo(0)
            {
                var ref = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, .{
                    .max_seq = 64,
                    .max_prefill_chunk = 32,
                    .kv_precision = .f32,
                    .use_wy_prefill = false,
                });
                defer ref.deinit();
                _ = try ref.prefill(&prompt);
                const ref_logits = try allocator.dupe(f32, try ref.decodeStep(follow_tok));
                defer allocator.free(ref_logits);

                var ext = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, .{
                    .max_seq = 64,
                    .max_prefill_chunk = 32,
                    .kv_precision = .f32,
                    .use_wy_prefill = false,
                });
                defer ext.deinit();
                _ = try ext.prefill(&prompt);
                try ext.snapshotState();
                try testing.expect(ext.pending_snapshot_capture);
                _ = try ext.decodeStep(draft[0]);
                try testing.expect(!ext.pending_snapshot_capture);
                _ = try ext.decodeStep(draft[1]);
                _ = try ext.decodeStep(draft[2]);
                try ext.restoreStateTo(0);
                try testing.expectEqual(prompt.len, ext.pos);
                const got_logits = try ext.decodeStep(follow_tok);
                try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(got_logits, ref_logits));
            }

            // B. Hybrid PHOTON (.exact & .coarse) deferred snapshot + parallel rollback parity
            for ([_]qwen38.Qwen38HybridPhotonConfig{ hcfg_exact, hcfg_coarse }) |hc| {
                for ([_]usize{ 0, 1, 3, 4 }) |acc_n| {
                    var ref = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                        allocator,
                        &device,
                        &photon_kernels,
                        &qwen38_kernels,
                        &int8_kernels,
                        &mw_i8,
                        &cw_f32,
                        hc,
                        64,
                        8,
                        32,
                    );
                    defer ref.deinit();
                    _ = try ref.prefill(&prompt);
                    if (acc_n == 1) {
                        _ = try ref.decodeStep(draft[0]);
                    } else if (acc_n > 1) {
                        _ = try ref.verifyDraftTokens(draft[0..acc_n]);
                    }
                    const ref_logits = try allocator.dupe(f32, try ref.decodeStep(follow_tok));
                    defer allocator.free(ref_logits);

                    var spec = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                        allocator,
                        &device,
                        &photon_kernels,
                        &qwen38_kernels,
                        &int8_kernels,
                        &mw_i8,
                        &cw_f32,
                        hc,
                        64,
                        8,
                        32,
                    );
                    defer spec.deinit();
                    _ = try spec.prefill(&prompt);

                    try spec.snapshotState();
                    try testing.expect(spec.pending_snapshot_capture);
                    try spec.restoreStateTo(0);
                    try testing.expect(!spec.pending_snapshot_capture);

                    try spec.snapshotState();
                    try testing.expect(spec.pending_snapshot_capture);
                    _ = try spec.verifyDraftTokens(&draft);
                    try testing.expect(!spec.pending_snapshot_capture);
                    try spec.restoreStateTo(acc_n);
                    try testing.expectEqual(prompt.len + acc_n, spec.pos);

                    const spec_logits = try spec.decodeStep(follow_tok);
                    const diff = maxAbsDiff(spec_logits, ref_logits);
                    if (acc_n == 1) {
                        try testing.expect(diff <= 2e-3);
                    } else if (acc_n == 0 or acc_n == draft.len) {
                        try testing.expectEqual(@as(f32, 0.0), diff);
                    } else {
                        // Ping-pong WY-16 verify vs sequential state-only replay can differ by a few FP32 ULPs.
                        try testing.expect(diff <= 1e-5);
                    }
                }
            }
        }

        // 3. Live 27B Shape Micro-Benchmarks on Apple M5 Max
        if (int8_kernels.hasW8A8Nax() and int8_kernels.hasW8A8Stacked()) {
            const k_dim: usize = 5120;
            const num_blocks = k_dim / metal.int8_kernels.w8a8_hadamard_block_size;
            const max_m: usize = 512;

            var x_i8 = try device.allocPrivate(max_m * k_dim * @sizeOf(i8));
            defer x_i8.deinit();
            var x_sc = try device.allocPrivate(max_m * num_blocks * @sizeOf(f32));
            defer x_sc.deinit();

            const ShapeBench = struct {
                name: []const u8,
                num_slices: usize,
                rows: [4]usize,
            };
            const shapes = [_]ShapeBench{
                .{ .name = "in_proj_bank [6144,6144,48,48]x5120", .num_slices = 4, .rows = .{ 6144, 6144, 48, 48 } },
                .{ .name = "qkv_bank [12288,1024,1024]x5120", .num_slices = 3, .rows = .{ 12288, 1024, 1024, 0 } },
                .{ .name = "mlp_gate_up_bank [17408,17408]x5120", .num_slices = 2, .rows = .{ 17408, 17408, 0, 0 } },
            };

            std.debug.print("\n[QWEN38-PERF-P2 27B W8A8 STACKED vs UNSTACKED BENCHMARK]\n", .{});
            for (shapes) |sb| {
                var total_n: usize = 0;
                var w_offs: [4]u64 = .{ 0, 0, 0, 0 };
                var s_offs: [4]u64 = .{ 0, 0, 0, 0 };
                var s_elem_offs: [4]usize = .{ 0, 0, 0, 0 };
                var total_w_bytes: usize = 0;
                var total_s_bytes: usize = 0;
                for (0..sb.num_slices) |si| {
                    total_n += sb.rows[si];
                    w_offs[si] = @intCast(total_w_bytes);
                    total_w_bytes += sb.rows[si] * k_dim;
                    const so = std.mem.alignForward(usize, total_s_bytes, 256);
                    s_offs[si] = @intCast(so);
                    s_elem_offs[si] = so / @sizeOf(f32);
                    total_s_bytes = so + num_blocks * sb.rows[si] * @sizeOf(f32);
                }

                var w_buf = try device.allocPrivate(total_w_bytes);
                defer w_buf.deinit();
                var s_buf = try device.allocPrivate(total_s_bytes);
                defer s_buf.deinit();

                var outs: [4]metal.Buffer = undefined;
                var ob: usize = 0;
                defer for (0..ob) |si| outs[si].deinit();
                for (0..sb.num_slices) |si| {
                    outs[si] = try device.allocPrivate(max_m * sb.rows[si] * @sizeOf(f32));
                    ob += 1;
                }

                for ([_]usize{ 5, 256, 512 }) |m| {
                    const Ctx = struct {
                        ik: *const metal.int8_kernels.Int8KernelLib,
                        x_i8: *const metal.Buffer,
                        x_sc: *const metal.Buffer,
                        w: *const metal.Buffer,
                        s: *const metal.Buffer,
                        outs: *const [4]metal.Buffer,
                        m: usize,
                        k: usize,
                        num_slices: usize,
                        rows: [4]usize,
                        w_offs: [4]u64,
                        s_offs: [4]u64,
                        s_elem_offs: [4]usize,
                    };
                    const ctx = Ctx{
                        .ik = &int8_kernels,
                        .x_i8 = &x_i8,
                        .x_sc = &x_sc,
                        .w = &w_buf,
                        .s = &s_buf,
                        .outs = &outs,
                        .m = m,
                        .k = k_dim,
                        .num_slices = sb.num_slices,
                        .rows = sb.rows,
                        .w_offs = w_offs,
                        .s_offs = s_offs,
                        .s_elem_offs = s_elem_offs,
                    };

                    const unstacked_us = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: Ctx) !void {
                            for (0..c.num_slices) |si| {
                                try c.ik.encodeMatmulI8W8A8HadamardB256(
                                    enc,
                                    metal.BufferSlice.whole(c.x_i8),
                                    metal.BufferSlice.whole(c.x_sc),
                                    metal.BufferSlice.at(c.w, c.w_offs[si]),
                                    metal.BufferSlice.at(c.s, c.s_offs[si]),
                                    null,
                                    metal.BufferSlice.whole(&c.outs[si]),
                                    c.m,
                                    c.rows[si],
                                    c.k,
                                );
                            }
                        }
                    }.run, ctx, 2, 7);

                    const stacked_us = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: Ctx) !void {
                            try c.ik.encodeMatmulI8W8A8HadamardB256Stacked4(
                                enc,
                                metal.BufferSlice.whole(c.x_i8),
                                metal.BufferSlice.whole(c.x_sc),
                                metal.BufferSlice.whole(c.w),
                                metal.BufferSlice.whole(c.s),
                                metal.BufferSlice.whole(&c.outs[0]),
                                if (c.num_slices > 1) metal.BufferSlice.whole(&c.outs[1]) else null,
                                if (c.num_slices > 2) metal.BufferSlice.whole(&c.outs[2]) else null,
                                if (c.num_slices > 3) metal.BufferSlice.whole(&c.outs[3]) else null,
                                c.m,
                                c.k,
                                c.num_slices,
                                c.rows,
                                c.s_elem_offs,
                                false,
                            );
                        }
                    }.run, ctx, 2, 7);

                    const ops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(total_n)) * @as(f64, @floatFromInt(k_dim));
                    const tops_un = ops / (unstacked_us * 1e6);
                    const tops_st = ops / (stacked_us * 1e6);
                    std.debug.print(
                        "  {s} M={d:>3}: unstacked={d:>7.1} us ({d:>5.1} TOP/s) -> stacked={d:>7.1} us ({d:>5.1} TOP/s, {d:.2}x)\n",
                        .{ sb.name, m, unstacked_us, tops_un, stacked_us, tops_st, unstacked_us / @max(stacked_us, 0.1) },
                    );
                }
            }
        }

        // 4. Live 27B lm_head (248,320 x 5,120 = 1.27 GB) Benchmark & Parity at M = 1..8
        if (int8_kernels.hasNaxF16()) {
            const vocab: usize = 248320;
            const k_dim: usize = 5120;
            const max_m: usize = 8;

            var w_i8 = try device.allocPrivate(vocab * k_dim * @sizeOf(i8));
            defer w_i8.deinit();
            var w_sc = try device.allocPrivate(vocab * @sizeOf(f32));
            defer w_sc.deinit();
            var x_f32 = try device.allocPrivate(max_m * k_dim * @sizeOf(f32));
            defer x_f32.deinit();
            var x_f16 = try device.allocPrivate(max_m * k_dim * @sizeOf(u16));
            defer x_f16.deinit();
            var out_buf = try device.allocPrivate(max_m * vocab * @sizeOf(f32));
            defer out_buf.deinit();

            const LmCtx = struct {
                ik: *const metal.int8_kernels.Int8KernelLib,
                qk: *const qwen38.Qwen38KernelLib,
                x_f32: *const metal.Buffer,
                x_f16: *const metal.Buffer,
                w_i8: *const metal.Buffer,
                w_sc: *const metal.Buffer,
                out: *const metal.Buffer,
                m: usize,
                n: usize,
                k: usize,
            };

            const m1_ctx = LmCtx{
                .ik = &int8_kernels,
                .qk = &qwen38_kernels,
                .x_f32 = &x_f32,
                .x_f16 = &x_f16,
                .w_i8 = &w_i8,
                .w_sc = &w_sc,
                .out = &out_buf,
                .m = 1,
                .n = vocab,
                .k = k_dim,
            };
            const m1_us = try timeGpuUs(&device, struct {
                fn run(enc: *metal.ComputeEncoder, c: LmCtx) !void {
                    try c.ik.encodeMatvecPerRow(
                        enc,
                        metal.BufferSlice.whole(c.x_f32),
                        metal.BufferSlice.whole(c.w_i8),
                        metal.BufferSlice.whole(c.w_sc),
                        null,
                        metal.BufferSlice.whole(c.out),
                        1,
                        c.n,
                        c.k,
                    );
                }
            }.run, m1_ctx, 2, 7);
            const w_gb = @as(f64, @floatFromInt(vocab * k_dim)) / 1e9;
            std.debug.print(
                "\n[QWEN38-PERF-P2 27B lm_head ({d}x{d} = {d:.2} GB) BENCHMARK]\n" ++
                    "  M=1 matvec_i8_per_row: {d:.1} us ({d:.1} GB/s)\n",
                .{ vocab, k_dim, w_gb, m1_us, w_gb / (m1_us * 1e-6) },
            );

            for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |m| {
                const ctx = LmCtx{
                    .ik = &int8_kernels,
                    .qk = &qwen38_kernels,
                    .x_f32 = &x_f32,
                    .x_f16 = &x_f16,
                    .w_i8 = &w_i8,
                    .w_sc = &w_sc,
                    .out = &out_buf,
                    .m = m,
                    .n = vocab,
                    .k = k_dim,
                };
                const scalar_us = try timeGpuUs(&device, struct {
                    fn run(enc: *metal.ComputeEncoder, c: LmCtx) !void {
                        if (c.m <= 4) {
                            try c.ik.encodeMatvecPerRowSmallM(
                                enc,
                                metal.BufferSlice.whole(c.x_f32),
                                metal.BufferSlice.whole(c.w_i8),
                                metal.BufferSlice.whole(c.w_sc),
                                null,
                                metal.BufferSlice.whole(c.out),
                                c.m,
                                c.n,
                                c.k,
                            );
                        } else {
                            try c.qk.encodeMatvecI8SmallM8(
                                enc,
                                metal.BufferSlice.whole(c.x_f32),
                                metal.BufferSlice.whole(c.w_i8),
                                metal.BufferSlice.whole(c.w_sc),
                                metal.BufferSlice.whole(c.out),
                                c.m,
                                c.n,
                                c.k,
                            );
                        }
                    }
                }.run, ctx, 2, 5);

                const nax_us = try timeGpuUs(&device, struct {
                    fn run(enc: *metal.ComputeEncoder, c: LmCtx) !void {
                        try c.ik.encodeCastF32ToF16(enc, metal.BufferSlice.whole(c.x_f32), metal.BufferSlice.whole(c.x_f16), c.m * c.k);
                        enc.memoryBarrier();
                        try c.ik.encodeMatmulNaxPerRowF16(
                            enc,
                            metal.BufferSlice.whole(c.x_f16),
                            metal.BufferSlice.whole(c.w_i8),
                            metal.BufferSlice.whole(c.w_sc),
                            null,
                            metal.BufferSlice.whole(c.out),
                            c.m,
                            c.n,
                            c.k,
                        );
                    }
                }.run, ctx, 2, 5);

                std.debug.print(
                    "  M={d}: scalar_small_m={d:>7.1} us ({d:>5.1} GB/s) vs nax_f16_m16={d:>7.1} us ({d:>5.1} GB/s, {d:.2}x)\n",
                    .{ m, scalar_us, w_gb / (scalar_us * 1e-6), nax_us, w_gb / (nax_us * 1e-6), scalar_us / @max(nax_us, 0.1) },
                );
            }
        }

        // 5. lm_head W8A16 NAX M=2..7 numerical parity & bounds safety check (N=4096, K=5120)
        if (int8_kernels.hasNaxF16()) {
            const n_chk: usize = 4096;
            const k_chk: usize = 5120;
            const w_f32 = try allocator.alloc(f32, n_chk * k_chk);
            defer allocator.free(w_f32);
            fillDeterministicF32(w_f32, 0xD400, 0.1);
            var qm = try refract.core.quant.quantizeRowWiseI8(allocator, w_f32, n_chk, k_chk);
            defer qm.deinit();
            var w_dev = try metal.int8_kernels.MetalQuantizedMatrixI8.upload(&device, &qm, .private);
            defer w_dev.deinit();

            for ([_]usize{ 2, 3, 4, 5, 7 }) |m_chk| {
                const x_h = try allocator.alloc(f32, m_chk * k_chk);
                defer allocator.free(x_h);
                fillDeterministicF32(x_h, 0xE500 +% m_chk, 0.5);

                var x_f32_b = try device.allocShared(m_chk * k_chk * @sizeOf(f32));
                defer x_f32_b.deinit();
                try x_f32_b.writeSlice(f32, x_h);
                var x_f16_b = try device.allocPrivate(m_chk * k_chk * @sizeOf(u16));
                defer x_f16_b.deinit();
                var ref_b = try device.allocShared(m_chk * n_chk * @sizeOf(f32));
                defer ref_b.deinit();
                var nax_b = try device.allocShared(m_chk * n_chk * @sizeOf(f32));
                defer nax_b.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try int8_kernels.encodeMatvecPerRow(&enc, metal.BufferSlice.whole(&x_f32_b), w_dev.weightsSlice(), w_dev.scalesSlice(), null, metal.BufferSlice.whole(&ref_b), m_chk, n_chk, k_chk);
                try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_f32_b), metal.BufferSlice.whole(&x_f16_b), m_chk * k_chk);
                enc.memoryBarrier();
                try int8_kernels.encodeMatmulNaxPerRowF16(&enc, metal.BufferSlice.whole(&x_f16_b), w_dev.weightsSlice(), w_dev.scalesSlice(), null, metal.BufferSlice.whole(&nax_b), m_chk, n_chk, k_chk);
                enc.end();
                _ = try cmd.commitAndWait(null, "p2_lmhead_nax_parity");

                const diff = maxAbsDiff(try ref_b.asSliceConst(f32), try nax_b.asSliceConst(f32));
                try testing.expect(diff <= 5e-3);
            }
        }

        // 6. Live 27B 48-Layer GDN Rollback Replay Benchmark (Serial 96 dispatches vs Parallel 1 barrier)
        {
            const n_lin: usize = 48;
            const conv_dim: usize = 6144;
            const ck: usize = 4;
            const hk: usize = 16;
            const hv: usize = 48;
            const d_k: usize = 128;
            const d_v: usize = 128;
            const acc_m: usize = 3;
            const m_cap: usize = 8;

            var conv_w = try device.allocPrivate(conv_dim * ck * @sizeOf(f32));
            defer conv_w.deinit();
            var a_log = try device.allocPrivate(hv * @sizeOf(f32));
            defer a_log.deinit();
            var dt_bias = try device.allocPrivate(hv * @sizeOf(f32));
            defer dt_bias.deinit();

            const qkv_stride = std.mem.alignForward(usize, m_cap * conv_dim * @sizeOf(f32), 256);
            var replay_all = try device.allocPrivate(n_lin * qkv_stride);
            defer replay_all.deinit();
            var tmp_single = try device.allocPrivate(m_cap * conv_dim * @sizeOf(f32));
            defer tmp_single.deinit();

            const conv_states = try allocator.alloc(metal.Buffer, n_lin);
            defer allocator.free(conv_states);
            const ssm_states = try allocator.alloc(metal.Buffer, n_lin);
            defer allocator.free(ssm_states);
            const saved_qkv = try allocator.alloc(metal.Buffer, n_lin);
            defer allocator.free(saved_qkv);
            const saved_a = try allocator.alloc(metal.Buffer, n_lin);
            defer allocator.free(saved_a);
            const saved_b = try allocator.alloc(metal.Buffer, n_lin);
            defer allocator.free(saved_b);

            var built: usize = 0;
            defer for (0..built) |i| {
                saved_b[i].deinit();
                saved_a[i].deinit();
                saved_qkv[i].deinit();
                ssm_states[i].deinit();
                conv_states[i].deinit();
            };
            for (0..n_lin) |i| {
                conv_states[i] = try device.allocPrivate(conv_dim * ck * @sizeOf(f32));
                errdefer conv_states[i].deinit();
                ssm_states[i] = try device.allocPrivate(hv * d_k * d_v * @sizeOf(f32));
                errdefer ssm_states[i].deinit();
                saved_qkv[i] = try device.allocPrivate(m_cap * conv_dim * @sizeOf(f32));
                errdefer saved_qkv[i].deinit();
                saved_a[i] = try device.allocPrivate(m_cap * hv * @sizeOf(f32));
                errdefer saved_a[i].deinit();
                saved_b[i] = try device.allocPrivate(m_cap * hv * @sizeOf(f32));
                built += 1;
            }

            var serial_samples: [7]f64 = undefined;
            var parallel_samples: [7]f64 = undefined;
            for (0..9) |it| {
                // Serial baseline (old restoreAndReplay)
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    for (0..n_lin) |i| {
                        try qwen38_kernels.encodeGdnConv1dSilu(&enc, metal.BufferSlice.whole(&saved_qkv[i]), metal.BufferSlice.whole(&conv_w), metal.BufferSlice.whole(&conv_states[i]), metal.BufferSlice.whole(&tmp_single), acc_m, conv_dim, ck);
                        enc.memoryBarrier();
                        try qwen38_kernels.encodeGdnReplayState(&enc, metal.BufferSlice.whole(&tmp_single), metal.BufferSlice.whole(&saved_a[i]), metal.BufferSlice.whole(&saved_b[i]), metal.BufferSlice.whole(&a_log), metal.BufferSlice.whole(&dt_bias), metal.BufferSlice.whole(&ssm_states[i]), acc_m, hk, hv, d_k, d_v, 1e-6);
                        enc.memoryBarrier();
                    }
                    enc.end();
                    const s = try cmd.commitAndWait(null, "p2_gdn_serial");
                    if (it >= 2) {
                        const ns = if (s.gpu_timestamps_valid and s.gpu_duration_ns > 0) s.gpu_duration_ns else s.host_submit_to_complete_ns;
                        serial_samples[it - 2] = @as(f64, @floatFromInt(ns)) / 1000.0;
                    }
                }
                // Parallel concurrent (new restoreAndReplay)
                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    errdefer enc.end();
                    for (0..n_lin) |i| {
                        const dst = metal.BufferSlice.at(&replay_all, @as(u64, @intCast(i * qkv_stride)));
                        try qwen38_kernels.encodeGdnConv1dSilu(&enc, metal.BufferSlice.whole(&saved_qkv[i]), metal.BufferSlice.whole(&conv_w), metal.BufferSlice.whole(&conv_states[i]), dst, acc_m, conv_dim, ck);
                    }
                    enc.memoryBarrier();
                    for (0..n_lin) |i| {
                        const src = metal.BufferSlice.at(&replay_all, @as(u64, @intCast(i * qkv_stride)));
                        try qwen38_kernels.encodeGdnReplayState(&enc, src, metal.BufferSlice.whole(&saved_a[i]), metal.BufferSlice.whole(&saved_b[i]), metal.BufferSlice.whole(&a_log), metal.BufferSlice.whole(&dt_bias), metal.BufferSlice.whole(&ssm_states[i]), acc_m, hk, hv, d_k, d_v, 1e-6);
                    }
                    enc.end();
                    const s = try cmd.commitAndWait(null, "p2_gdn_parallel");
                    if (it >= 2) {
                        const ns = if (s.gpu_timestamps_valid and s.gpu_duration_ns > 0) s.gpu_duration_ns else s.host_submit_to_complete_ns;
                        parallel_samples[it - 2] = @as(f64, @floatFromInt(ns)) / 1000.0;
                    }
                }
            }
            std.mem.sort(f64, &serial_samples, {}, std.sort.asc(f64));
            std.mem.sort(f64, &parallel_samples, {}, std.sort.asc(f64));
            std.debug.print(
                "\n[QWEN38-PERF-P2 27B 48-LAYER GDN ROLLBACK REPLAY (acc=3)]\n" ++
                    "  serial (96 serial dispatches): {d:.1} us -> parallel (1 barrier): {d:.1} us ({d:.2}x speedup)\n",
                .{ serial_samples[3], parallel_samples[3], serial_samples[3] / @max(parallel_samples[3], 0.1) },
            );
        }
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
}

// ============================================================================
// VERIFY-M8-FAST: Register-Tiled M=2..8 Pre-Rotated HINT8 GEMV / AddResidual /
//                 SwiGLU / Stacked Parity vs M=1 Decode + Live M5 Max 27B
//                 Microbenchmarks (GEMV vs Narrow W8A8, SDPA ctx=2636 & 256K,
//                 GDN WY vs Recurrent at M=4,8)
// ============================================================================

test "VERIFY-M8-FAST: M=2..8 pre-rotated HINT8 small-M parity vs M=1 and 27B M5 Max microbenchmarks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const base_buffers = device.accounting.live_buffer_count;
    const seed = metal.int8_kernels.default_hadamard_seed;

    {
        try testing.expect(int8_kernels.hasHint8SmallM());

        // 1. Exact parity of M=2..8 pre-rotated HINT8 GEMV, AddResidual, SwiGLU, Stacked vs M=1!
        {
            const k: usize = 768; // 3 blocks of 256 (odd block count exercises blk_half tail!)
            const n_single: usize = 131; // odd N exercises has_n1=false tail!
            const n_swiglu: usize = 129; // odd N!
            const stack_rows = [_]usize{ 131, 67, 19, 13 }; // odd slice boundaries!
            const num_slices: usize = 4;
            const total_stack_n: usize = 131 + 67 + 19 + 13;

            const w_single_f32 = try allocator.alloc(f32, n_single * k);
            defer allocator.free(w_single_f32);
            fillDeterministicF32(w_single_f32, 0xA101, 0.2);
            var wp_single = try metal.int8_kernels.packWeightsW8A8HadamardB256(allocator, w_single_f32, n_single, k, seed);
            defer wp_single.deinit();
            var w_single = try metal.int8_kernels.MetalW8A8HadamardMatrix.upload(&device, &wp_single, .private);
            defer w_single.deinit();

            const bias_h = try allocator.alloc(f32, n_single);
            defer allocator.free(bias_h);
            fillDeterministicF32(bias_h, 0xA102, 0.3);
            var bias_buf = try device.allocShared(n_single * @sizeOf(f32));
            defer bias_buf.deinit();
            try bias_buf.writeSlice(f32, bias_h);

            const wg_f32 = try allocator.alloc(f32, n_swiglu * k);
            defer allocator.free(wg_f32);
            const wu_f32 = try allocator.alloc(f32, n_swiglu * k);
            defer allocator.free(wu_f32);
            fillDeterministicF32(wg_f32, 0xA201, 0.2);
            fillDeterministicF32(wu_f32, 0xA202, 0.2);
            var wp_g = try metal.int8_kernels.packWeightsW8A8HadamardB256(allocator, wg_f32, n_swiglu, k, seed);
            defer wp_g.deinit();
            var wp_u = try metal.int8_kernels.packWeightsW8A8HadamardB256(allocator, wu_f32, n_swiglu, k, seed);
            defer wp_u.deinit();
            var gu_bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, &.{ &wp_g, &wp_u }, .private);
            defer gu_bank.deinit();

            var stk_packed: [4]metal.int8_kernels.W8A8HadamardMatrix = undefined;
            var stk_built: usize = 0;
            defer for (0..stk_built) |i| stk_packed[i].deinit();
            for (0..num_slices) |si| {
                const wf = try allocator.alloc(f32, stack_rows[si] * k);
                defer allocator.free(wf);
                fillDeterministicF32(wf, 0xA300 +% si * 17, 0.2);
                stk_packed[si] = try metal.int8_kernels.packWeightsW8A8HadamardB256(allocator, wf, stack_rows[si], k, seed);
                stk_built += 1;
            }
            var stk_bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(
                &device,
                &.{ &stk_packed[0], &stk_packed[1], &stk_packed[2], &stk_packed[3] },
                .private,
            );
            defer stk_bank.deinit();

            for ([_]usize{ 2, 3, 4, 5, 7, 8 }) |m| {
                const x_h = try allocator.alloc(f32, m * k);
                defer allocator.free(x_h);
                fillDeterministicF32(x_h, 0xB100 +% m * 13, 0.7);
                const res_h = try allocator.alloc(f32, m * n_single);
                defer allocator.free(res_h);
                fillDeterministicF32(res_h, 0xB200 +% m * 19, 0.5);

                var x_in = try device.allocShared(m * k * @sizeOf(f32));
                defer x_in.deinit();
                try x_in.writeSlice(f32, x_h);
                var x_rot = try device.allocPrivate(m * k * @sizeOf(f32));
                defer x_rot.deinit();
                var res_buf = try device.allocShared(m * n_single * @sizeOf(f32));
                defer res_buf.deinit();
                try res_buf.writeSlice(f32, res_h);

                var ref_gemv = try device.allocShared(m * n_single * @sizeOf(f32));
                defer ref_gemv.deinit();
                var got_gemv = try device.allocShared(m * n_single * @sizeOf(f32));
                defer got_gemv.deinit();
                var ref_add = try device.allocShared(m * n_single * @sizeOf(f32));
                defer ref_add.deinit();
                var got_add = try device.allocShared(m * n_single * @sizeOf(f32));
                defer got_add.deinit();

                var ref_swi = try device.allocShared(m * n_swiglu * @sizeOf(f32));
                defer ref_swi.deinit();
                var got_swi = try device.allocShared(m * n_swiglu * @sizeOf(f32));
                defer got_swi.deinit();

                var ref_stk: [4]metal.Buffer = undefined;
                var got_stk: [4]metal.Buffer = undefined;
                var sb_cnt: usize = 0;
                defer for (0..sb_cnt) |si| {
                    got_stk[si].deinit();
                    ref_stk[si].deinit();
                };
                for (0..num_slices) |si| {
                    ref_stk[si] = try device.allocShared(m * stack_rows[si] * @sizeOf(f32));
                    errdefer ref_stk[si].deinit();
                    got_stk[si] = try device.allocShared(m * stack_rows[si] * @sizeOf(f32));
                    sb_cnt += 1;
                }
                var got_contig = try device.allocShared(m * total_stack_n * @sizeOf(f32));
                defer got_contig.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                try int8_kernels.encodeRotateHint8B256(&enc, metal.BufferSlice.whole(&x_in), metal.BufferSlice.whole(&x_rot), m, k, seed);
                enc.memoryBarrier();

                // Reference: M=1 decode called per row
                for (0..m) |r| {
                    const xr = metal.BufferSlice.at(&x_rot, @intCast(r * k * @sizeOf(f32)));
                    const rn = metal.BufferSlice.at(&res_buf, @intCast(r * n_single * @sizeOf(f32)));
                    try int8_kernels.encodeGemvHint8PreRotated(&enc, xr, w_single.weightsSlice(), w_single.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.at(&ref_gemv, @intCast(r * n_single * @sizeOf(f32))), 1, n_single, k);
                    try int8_kernels.encodeGemvHint8PreRotatedAddResidual(&enc, xr, w_single.weightsSlice(), w_single.scalesSlice(), metal.BufferSlice.whole(&bias_buf), rn, metal.BufferSlice.at(&ref_add, @intCast(r * n_single * @sizeOf(f32))), 1, n_single, k);
                    try gu_bank.encodePreRotatedSwiGlu(&int8_kernels, &enc, xr, metal.BufferSlice.at(&ref_swi, @intCast(r * n_swiglu * @sizeOf(f32))), 1);
                    try stk_bank.encodePreRotatedStacked(
                        &int8_kernels,
                        &enc,
                        xr,
                        metal.BufferSlice.at(&ref_stk[0], @intCast(r * stack_rows[0] * @sizeOf(f32))),
                        metal.BufferSlice.at(&ref_stk[1], @intCast(r * stack_rows[1] * @sizeOf(f32))),
                        metal.BufferSlice.at(&ref_stk[2], @intCast(r * stack_rows[2] * @sizeOf(f32))),
                        metal.BufferSlice.at(&ref_stk[3], @intCast(r * stack_rows[3] * @sizeOf(f32))),
                        1,
                        false,
                    );
                }

                // Small-M batched dispatches
                try int8_kernels.encodeGemvHint8PreRotated(&enc, metal.BufferSlice.whole(&x_rot), w_single.weightsSlice(), w_single.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.whole(&got_gemv), m, n_single, k);
                try int8_kernels.encodeGemvHint8PreRotatedAddResidual(&enc, metal.BufferSlice.whole(&x_rot), w_single.weightsSlice(), w_single.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.whole(&res_buf), metal.BufferSlice.whole(&got_add), m, n_single, k);
                try gu_bank.encodePreRotatedSwiGlu(&int8_kernels, &enc, metal.BufferSlice.whole(&x_rot), metal.BufferSlice.whole(&got_swi), m);
                try stk_bank.encodePreRotatedStacked(
                    &int8_kernels,
                    &enc,
                    metal.BufferSlice.whole(&x_rot),
                    metal.BufferSlice.whole(&got_stk[0]),
                    metal.BufferSlice.whole(&got_stk[1]),
                    metal.BufferSlice.whole(&got_stk[2]),
                    metal.BufferSlice.whole(&got_stk[3]),
                    m,
                    false,
                );
                try stk_bank.encodePreRotatedStacked(
                    &int8_kernels,
                    &enc,
                    metal.BufferSlice.whole(&x_rot),
                    metal.BufferSlice.whole(&got_contig),
                    null,
                    null,
                    null,
                    m,
                    true,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "verify_m8_small_m_parity");

                try testing.expect(maxAbsDiff(try ref_gemv.asSliceConst(f32), try got_gemv.asSliceConst(f32)) <= 1e-5);
                try testing.expect(maxAbsDiff(try ref_add.asSliceConst(f32), try got_add.asSliceConst(f32)) <= 1e-5);
                try testing.expect(maxAbsDiff(try ref_swi.asSliceConst(f32), try got_swi.asSliceConst(f32)) <= 1e-5);

                const contig_sl = try got_contig.asSliceConst(f32);
                var col_off: usize = 0;
                for (0..num_slices) |si| {
                    const ns = stack_rows[si];
                    const r_sl = try ref_stk[si].asSliceConst(f32);
                    const g_sl = try got_stk[si].asSliceConst(f32);
                    try testing.expect(maxAbsDiff(r_sl, g_sl) <= 1e-5);
                    for (0..m) |row| {
                        const c_row = contig_sl[row * total_stack_n + col_off .. row * total_stack_n + col_off + ns];
                        const r_row = r_sl[row * ns .. (row + 1) * ns];
                        try testing.expect(maxAbsDiff(c_row, r_row) <= 1e-5);
                    }
                    col_off += ns;
                }
            }
        }

        // 1b. Exact Parity of Static-Slice Padded-M Narrow W8A8 NAX (`16x32`, `AddResidual`, `Stacked4`)
        if (int8_kernels.hasW8A8Nax() and int8_kernels.hasW8A8NarrowAddResidual()) {
            const alloc = testing.allocator;
            const k: usize = 512;
            const nb = k / metal.int8_kernels.w8a8_hadamard_block_size;
            const n_cases = [_]usize{ 64, 259 };
            for (n_cases) |n_single| {
                const w_f32 = try alloc.alloc(f32, n_single * k);
                defer alloc.free(w_f32);
                const wg_f32 = try alloc.alloc(f32, n_single * k);
                defer alloc.free(wg_f32);
                const wu_f32 = try alloc.alloc(f32, n_single * k);
                defer alloc.free(wu_f32);
                for (w_f32, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 211)) * 0.031) * 0.25;
                for (wg_f32, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 193)) * 0.029) * 0.23;
                for (wu_f32, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i % 179)) * 0.037) * 0.21;

                var w_p = try metal.int8_kernels.packWeightsW8A8HadamardB256(alloc, w_f32, n_single, k, seed);
                defer w_p.deinit();
                var w_m = try metal.int8_kernels.MetalW8A8HadamardMatrix.upload(&device, &w_p, .private);
                defer w_m.deinit();

                var wg_p = try metal.int8_kernels.packWeightsW8A8HadamardB256(alloc, wg_f32, n_single, k, seed);
                defer wg_p.deinit();
                var wu_p = try metal.int8_kernels.packWeightsW8A8HadamardB256(alloc, wu_f32, n_single, k, seed);
                defer wu_p.deinit();
                var gu_bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, &.{ &wg_p, &wu_p }, .private);
                defer gu_bank.deinit();

                var bias_buf = try device.allocShared(n_single * @sizeOf(f32));
                defer bias_buf.deinit();
                for (try bias_buf.asSliceMut(f32), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.13) * 0.07;

                for ([_]usize{ 2, 5, 8, 15, 16, 17 }) |m| {
                    var x_f32 = try device.allocShared(m * k * @sizeOf(f32));
                    defer x_f32.deinit();
                    for (try x_f32.asSliceMut(f32), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 257)) * 0.043 + 0.1) * 0.7;

                    var res_buf = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer res_buf.deinit();
                    for (try res_buf.asSliceMut(f32), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i % 151)) * 0.05) * 0.3;

                    // Exact-sized (unpadded) vs padded (>= alignUp(m,16)) x_i8 to test both static-slice & dynamic-slice paths!
                    const pad_m = std.mem.alignForward(usize, m, 16);
                    var x_i8_exact = try device.allocPrivate(m * k * @sizeOf(i8));
                    defer x_i8_exact.deinit();
                    var x_i8_pad = try device.allocPrivate(pad_m * k * @sizeOf(i8));
                    defer x_i8_pad.deinit();
                    var x_sc = try device.allocPrivate(m * nb * @sizeOf(f32));
                    defer x_sc.deinit();

                    var ref_lin = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer ref_lin.deinit();
                    var got_lin_pad = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer got_lin_pad.deinit();
                    var got_add_exact = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer got_add_exact.deinit();
                    var got_add_pad = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer got_add_pad.deinit();
                    var ref_g = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer ref_g.deinit();
                    var ref_u = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer ref_u.deinit();
                    var got_g_pad = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer got_g_pad.deinit();
                    var got_u_pad = try device.allocShared(m * n_single * @sizeOf(f32));
                    defer got_u_pad.deinit();

                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();

                    try int8_kernels.encodeFwhtQuantizeI8B256(&enc, metal.BufferSlice.whole(&x_f32), metal.BufferSlice.whole(&x_i8_exact), metal.BufferSlice.whole(&x_sc), m, k, seed);
                    try int8_kernels.encodeFwhtQuantizeI8B256(&enc, metal.BufferSlice.whole(&x_f32), metal.BufferSlice.whole(&x_i8_pad), metal.BufferSlice.whole(&x_sc), m, k, seed);
                    enc.memoryBarrier();

                    // Reference: Layout-S on exact x_i8
                    try int8_kernels.encodeMatmulI8W8A8HadamardB256LayoutS(&enc, metal.BufferSlice.whole(&x_i8_exact), metal.BufferSlice.whole(&x_sc), w_m.weightsSlice(), w_m.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.whole(&ref_lin), m, n_single, k);
                    try int8_kernels.encodeMatmulI8W8A8HadamardB256Narrow(&enc, metal.BufferSlice.whole(&x_i8_pad), metal.BufferSlice.whole(&x_sc), w_m.weightsSlice(), w_m.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.whole(&got_lin_pad), m, n_single, k);
                    try int8_kernels.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, metal.BufferSlice.whole(&x_i8_exact), metal.BufferSlice.whole(&x_sc), w_m.weightsSlice(), w_m.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.whole(&res_buf), metal.BufferSlice.whole(&got_add_exact), m, n_single, k);
                    try int8_kernels.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, metal.BufferSlice.whole(&x_i8_pad), metal.BufferSlice.whole(&x_sc), w_m.weightsSlice(), w_m.scalesSlice(), metal.BufferSlice.whole(&bias_buf), metal.BufferSlice.whole(&res_buf), metal.BufferSlice.whole(&got_add_pad), m, n_single, k);

                    try qwen38.gdn_metal.encodeGateUpW8A8Stacked(&int8_kernels, &enc, metal.BufferSlice.whole(&x_i8_exact), metal.BufferSlice.whole(&x_sc), &gu_bank, metal.BufferSlice.whole(&ref_g), metal.BufferSlice.whole(&ref_u), m);
                    try qwen38.gdn_metal.encodeGateUpW8A8Stacked(&int8_kernels, &enc, metal.BufferSlice.whole(&x_i8_pad), metal.BufferSlice.whole(&x_sc), &gu_bank, metal.BufferSlice.whole(&got_g_pad), metal.BufferSlice.whole(&got_u_pad), m);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "verify_m8_narrow_w8a8_parity");

                    const ref_l = try ref_lin.asSliceConst(f32);
                    const res_l = try res_buf.asSliceConst(f32);
                    try testing.expect(maxAbsDiff(ref_l, try got_lin_pad.asSliceConst(f32)) <= 1e-4);

                    const ref_add_cpu = try alloc.alloc(f32, m * n_single);
                    defer alloc.free(ref_add_cpu);
                    for (ref_add_cpu, 0..) |*v, i| v.* = ref_l[i] + res_l[i];
                    try testing.expect(maxAbsDiff(ref_add_cpu, try got_add_exact.asSliceConst(f32)) <= 1e-4);
                    try testing.expect(maxAbsDiff(ref_add_cpu, try got_add_pad.asSliceConst(f32)) <= 1e-4);

                    try testing.expect(maxAbsDiff(try ref_g.asSliceConst(f32), try got_g_pad.asSliceConst(f32)) <= 1e-4);
                    try testing.expect(maxAbsDiff(try ref_u.asSliceConst(f32), try got_u_pad.asSliceConst(f32)) <= 1e-4);
                }
            }
        }

        // 2. Live M5 Max 27B Shape Microbenchmark: Small-M Pre-Rotated HINT8 vs Static-Slice Fused Narrow W8A8!
        if (int8_kernels.hasW8A8Nax() and int8_kernels.hasW8A8NarrowAddResidual()) {
            std.debug.print("\n[VERIFY-M8-FAST 27B PRODUCTION KERNELS (PRE-ROTATED SMALL-M vs STATIC-SLICE FUSED W8A8)]\n", .{});
            const Shape = struct { name: []const u8, n: usize, k: usize };
            for ([_]Shape{
                .{ .name = "mlp_up [17408, 5120]", .n = 17408, .k = 5120 },
                .{ .name = "mlp_down [5120, 17408]", .n = 5120, .k = 17408 },
            }) |sh| {
                const max_m: usize = 16;
                const nb = sh.k / metal.int8_kernels.w8a8_hadamard_block_size;
                var w_buf = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
                defer w_buf.deinit();
                var s_buf = try device.allocPrivate(nb * sh.n * @sizeOf(f32));
                defer s_buf.deinit();
                var x_rot = try device.allocPrivate(8 * sh.k * @sizeOf(f32));
                defer x_rot.deinit();
                var x_i8 = try device.allocPrivate(max_m * sh.k * @sizeOf(i8));
                defer x_i8.deinit();
                var x_sc = try device.allocPrivate(max_m * nb * @sizeOf(f32));
                defer x_sc.deinit();
                var res_buf = try device.allocPrivate(max_m * sh.n * @sizeOf(f32));
                defer res_buf.deinit();
                var out_buf = try device.allocPrivate(max_m * sh.n * @sizeOf(f32));
                defer out_buf.deinit();

                const w_gb = @as(f64, @floatFromInt(sh.n * sh.k)) / 1e9;
                const Ctx = struct {
                    ik: *const metal.int8_kernels.Int8KernelLib,
                    x_rot: *const metal.Buffer,
                    x_i8: *const metal.Buffer,
                    x_sc: *const metal.Buffer,
                    w: *const metal.Buffer,
                    s: *const metal.Buffer,
                    res: *const metal.Buffer,
                    out: *const metal.Buffer,
                    m: usize,
                    n: usize,
                    k: usize,
                };
                for ([_]usize{ 1, 2, 4, 8 }) |m| {
                    const ctx = Ctx{ .ik = &int8_kernels, .x_rot = &x_rot, .x_i8 = &x_i8, .x_sc = &x_sc, .w = &w_buf, .s = &s_buf, .res = &res_buf, .out = &out_buf, .m = m, .n = sh.n, .k = sh.k };
                    const us_small = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: Ctx) !void {
                            try c.ik.encodeGemvHint8PreRotated(enc, metal.BufferSlice.whole(c.x_rot), metal.BufferSlice.whole(c.w), metal.BufferSlice.whole(c.s), null, metal.BufferSlice.whole(c.out), c.m, c.n, c.k);
                        }
                    }.run, ctx, 2, 7);
                    const us_w8 = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: Ctx) !void {
                            try c.ik.encodeMatmulI8W8A8HadamardB256Narrow(enc, metal.BufferSlice.whole(c.x_i8), metal.BufferSlice.whole(c.x_sc), metal.BufferSlice.whole(c.w), metal.BufferSlice.whole(c.s), null, metal.BufferSlice.whole(c.out), c.m, c.n, c.k);
                        }
                    }.run, ctx, 2, 7);
                    const us_w8_res = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: Ctx) !void {
                            try c.ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(enc, metal.BufferSlice.whole(c.x_i8), metal.BufferSlice.whole(c.x_sc), metal.BufferSlice.whole(c.w), metal.BufferSlice.whole(c.s), null, metal.BufferSlice.whole(c.res), metal.BufferSlice.whole(c.out), c.m, c.n, c.k);
                        }
                    }.run, ctx, 2, 7);
                    std.debug.print(
                        "  {s} M={d}: small_m={d:>5.1}us({d:>5.1}GB/s) | w8_narrow={d:>5.1}us({d:>5.1}GB/s) | w8_addres={d:>5.1}us({d:>5.1}GB/s)\n",
                        .{
                            sh.name,   m,
                            us_small,  w_gb / (us_small * 1e-6),
                            us_w8,     w_gb / (us_w8 * 1e-6),
                            us_w8_res, w_gb / (us_w8_res * 1e-6),
                        },
                    );
                }
            }

            // Fused SwiGLU [17408x2, 5120] = 178.3 MB: Pre-Rotated vs Fused W8A8 SwiGLU+FWHT vs W8A8 Stacked+SiluFwht!
            {
                const n: usize = 17408;
                const k: usize = 5120;
                const nb = k / 256;
                const w_gb = @as(f64, @floatFromInt(2 * n * k)) / 1e9;
                var wg = try device.allocPrivate(2 * n * k * @sizeOf(i8));
                defer wg.deinit();
                var sg = try device.allocPrivate(2 * std.mem.alignForward(usize, nb * n * @sizeOf(f32), 256));
                defer sg.deinit();
                var x_rot = try device.allocPrivate(8 * k * @sizeOf(f32));
                defer x_rot.deinit();
                var x_i8 = try device.allocPrivate(16 * k * @sizeOf(i8));
                defer x_i8.deinit();
                var x_sc = try device.allocPrivate(16 * nb * @sizeOf(f32));
                defer x_sc.deinit();
                var out_g = try device.allocPrivate(16 * n * @sizeOf(f32));
                defer out_g.deinit();
                var out_u = try device.allocPrivate(16 * n * @sizeOf(f32));
                defer out_u.deinit();
                var x_down_i8 = try device.allocPrivate(16 * n * @sizeOf(i8));
                defer x_down_i8.deinit();
                var x_down_sc = try device.allocPrivate(16 * (n / 256) * @sizeOf(f32));
                defer x_down_sc.deinit();
                const s_off = std.mem.alignForward(usize, nb * n * @sizeOf(f32), 256);

                const SwiCtx = struct {
                    ik: *const metal.int8_kernels.Int8KernelLib,
                    x_rot: *const metal.Buffer,
                    x_i8: *const metal.Buffer,
                    x_sc: *const metal.Buffer,
                    w: *const metal.Buffer,
                    s: *const metal.Buffer,
                    og: *const metal.Buffer,
                    ou: *const metal.Buffer,
                    xdi8: *const metal.Buffer,
                    xdsc: *const metal.Buffer,
                    m: usize,
                    s_off: usize,
                };
                for ([_]usize{ 1, 4, 8 }) |m| {
                    const ctx = SwiCtx{ .ik = &int8_kernels, .x_rot = &x_rot, .x_i8 = &x_i8, .x_sc = &x_sc, .w = &wg, .s = &sg, .og = &out_g, .ou = &out_u, .xdi8 = &x_down_i8, .xdsc = &x_down_sc, .m = m, .s_off = s_off };
                    const us_swi = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: SwiCtx) !void {
                            try c.ik.encodeGemvHint8PreRotatedSwiGlu(enc, metal.BufferSlice.whole(c.x_rot), metal.BufferSlice.at(c.w, 0), metal.BufferSlice.at(c.s, 0), metal.BufferSlice.at(c.w, n * k), metal.BufferSlice.at(c.s, c.s_off), metal.BufferSlice.whole(c.og), c.m, n, k);
                        }
                    }.run, ctx, 2, 7);
                    const us_w8_stk = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: SwiCtx) !void {
                            try c.ik.encodeMatmulI8W8A8HadamardB256Stacked4(enc, metal.BufferSlice.whole(c.x_i8), metal.BufferSlice.whole(c.x_sc), metal.BufferSlice.whole(c.w), metal.BufferSlice.whole(c.s), metal.BufferSlice.whole(c.og), metal.BufferSlice.whole(c.ou), null, null, c.m, k, 2, .{ n, n, 0, 0 }, .{ 0, c.s_off / @sizeOf(f32), 0, 0 }, false);
                            enc.memoryBarrier();
                            try c.ik.encodeSiluMulFwhtI8B256(enc, metal.BufferSlice.whole(c.og), metal.BufferSlice.whole(c.ou), metal.BufferSlice.whole(c.xdi8), metal.BufferSlice.whole(c.xdsc), c.m, n, metal.int8_kernels.default_hadamard_seed);
                        }
                    }.run, ctx, 2, 7);
                    std.debug.print(
                        "  mlp_swiglu [17408x2, 5120] M={d}: small_m={d:>5.1}us({d:>5.1}GB/s) | w8_stk16x32+silu={d:>5.1}us({d:>5.1}GB/s)\n",
                        .{ m, us_swi, w_gb / (us_swi * 1e-6), us_w8_stk, w_gb / (us_w8_stk * 1e-6) },
                    );
                }
            }
        }

        // 3. Live M5 Max 27B 16-Layer Block-Sparse SDPA Verify Accuracy & Benchmark (ctx=2656 & ctx=262144)!
        {
            const n_heads: usize = 24;
            const n_kv: usize = 4;
            const hd: usize = 256;
            const block_size: usize = 32;
            const local_blocks: usize = 8;
            const top_k: usize = 64;
            const max_sel: usize = 96;

            // 3a. Accuracy check at ctx=2656 (>2048), M=8: prefill_nax I8 vs decode_sdpa I8 on identical selected blocks
            {
                const total_t: usize = 2656;
                const m_ver: usize = 8;
                const max_blocks = total_t / block_size;
                var k_i8 = try device.allocShared(n_kv * total_t * hd * @sizeOf(i8));
                defer k_i8.deinit();
                var v_i8 = try device.allocShared(n_kv * total_t * hd * @sizeOf(i8));
                defer v_i8.deinit();
                var ks = try device.allocShared(n_kv * total_t * @sizeOf(f32));
                defer ks.deinit();
                var vs = try device.allocShared(n_kv * total_t * @sizeOf(f32));
                defer vs.deinit();
                var k_bounds = try device.allocShared(n_kv * max_blocks * hd * 4);
                defer k_bounds.deinit();
                var q_buf = try device.allocShared(m_ver * n_heads * hd * @sizeOf(f32));
                defer q_buf.deinit();
                var score_buf = try device.allocPrivate(m_ver * n_heads * max_blocks * @sizeOf(f32));
                defer score_buf.deinit();
                var sel_buf = try device.allocPrivate(m_ver * n_heads * max_sel * @sizeOf(u32));
                defer sel_buf.deinit();
                var cnt_buf = try device.allocPrivate(m_ver * n_heads * @sizeOf(u32));
                defer cnt_buf.deinit();
                var out_dec = try device.allocShared(m_ver * n_heads * hd * @sizeOf(f32));
                defer out_dec.deinit();
                var out_pref = try device.allocShared(m_ver * n_heads * hd * @sizeOf(f32));
                defer out_pref.deinit();
                var out_splitk = try device.allocShared(m_ver * n_heads * hd * @sizeOf(f32));
                defer out_splitk.deinit();
                var part_out = try device.allocPrivate(m_ver * n_heads * qwen38.gdn_fast_dispatch.SPLIT_KV_PREFILL_SPLITS * hd * @sizeOf(f32));
                defer part_out.deinit();
                var part_ml = try device.allocPrivate(m_ver * n_heads * qwen38.gdn_fast_dispatch.SPLIT_KV_PREFILL_SPLITS * 2 * @sizeOf(f32));
                defer part_ml.deinit();

                for (try k_i8.asSliceMut(i8), 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i % 199)) - 99);
                for (try v_i8.asSliceMut(i8), 0..) |*v, i| v.* = @intCast(@as(i32, @intCast((i * 3) % 199)) - 99);
                for (try ks.asSliceMut(f32), 0..) |*v, i| v.* = 0.008 + 0.002 * @sin(@as(f32, @floatFromInt(i % 97)));
                for (try vs.asSliceMut(f32), 0..) |*v, i| v.* = 0.008 + 0.002 * @cos(@as(f32, @floatFromInt(i % 89)));
                for (try q_buf.asSliceMut(f32), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 251)) * 0.037) * 0.5;
                // Set uniform k_bounds so both paths select all 83 blocks (<= 96) deterministically, isolating causal NAX SDPA accuracy!
                const kb_u16 = try k_bounds.asSliceMut(u16);
                for (0..kb_u16.len / 2) |bi| {
                    kb_u16[2 * bi] = @bitCast(@as(f16, -0.5));
                    kb_u16[2 * bi + 1] = @bitCast(@as(f16, 0.5));
                }

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                try fast_kernels.encodeBlockSparseSelectDecodeRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_bounds), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), m_ver, n_heads, n_kv, hd, total_t - m_ver, block_size, local_blocks, top_k, max_blocks, max_sel);
                enc.memoryBarrier();
                try qwen38_kernels.encodeBlockSparseSdpaDecodeI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks), metal.BufferSlice.whole(&vs), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_dec), m_ver, total_t, n_heads, n_kv, hd, total_t - m_ver, block_size, total_t, max_sel);
                enc.memoryBarrier();

                try fast_kernels.encodeBlockSparseSelectPrefillRadix(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_bounds), metal.BufferSlice.whole(&score_buf), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), m_ver, n_heads, n_kv, hd, total_t - m_ver, block_size, local_blocks, top_k, max_blocks, max_sel);
                enc.memoryBarrier();
                try fast_kernels.encodeBlockSparseSdpaPrefillFastI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks), metal.BufferSlice.whole(&vs), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&out_pref), m_ver, total_t, n_heads, n_kv, hd, total_t - m_ver, block_size, total_t, max_sel);
                enc.memoryBarrier();
                try fast_kernels.encodeBlockSparseSdpaPrefillFastSplitKI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&k_i8), metal.BufferSlice.whole(&v_i8), metal.BufferSlice.whole(&ks), metal.BufferSlice.whole(&vs), metal.BufferSlice.whole(&sel_buf), metal.BufferSlice.whole(&cnt_buf), metal.BufferSlice.whole(&part_out), metal.BufferSlice.whole(&part_ml), metal.BufferSlice.whole(&out_splitk), m_ver, total_t, n_heads, n_kv, hd, total_t - m_ver, block_size, total_t, max_sel, qwen38.gdn_fast_dispatch.SPLIT_KV_PREFILL_SPLITS);
                enc.end();
                _ = try cmd.commitAndWait(null, "verify_m8_sdpa_ctx2656_parity");

                const d_sl = try out_dec.asSliceConst(f32);
                const p_sl = try out_pref.asSliceConst(f32);
                const s_sl = try out_splitk.asSliceConst(f32);
                var dot_sum: f64 = 0.0;
                var na: f64 = 0.0;
                var nb_s: f64 = 0.0;
                for (d_sl, p_sl, s_sl) |a, b, c| {
                    try testing.expect(std.math.isFinite(b));
                    try testing.expect(std.math.isFinite(c));
                    dot_sum += @as(f64, a) * @as(f64, b);
                    na += @as(f64, a) * @as(f64, a);
                    nb_s += @as(f64, b) * @as(f64, b);
                }
                const cos_sdpa = dot_sum / @sqrt(@max(na * nb_s, 1e-18));
                const diff_sdpa = maxAbsDiff(d_sl, p_sl);
                const diff_splitk = maxAbsDiff(p_sl, s_sl);
                std.debug.print("\n[VERIFY-M8-FAST SDPA M=8 ctx=2656 PARITY] cos={d:.6} max_abs_diff={e:.3} splitk_vs_pref={e:.3}\n", .{ cos_sdpa, diff_sdpa, diff_splitk });
                try testing.expect(cos_sdpa >= 0.999);
                try testing.expect(diff_splitk <= 1e-4);
            }

            std.debug.print("\n[VERIFY-M8-FAST 27B 16-LAYER BLOCK-SPARSE SDPA I8 (DECODE vs PREFILL NAX)]\n", .{});
            for ([_]usize{ 2656, 262144 }) |total_t| {
                const max_blocks = total_t / block_size;
                var k_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
                defer k_i8.deinit();
                var v_i8 = try device.allocPrivate(n_kv * total_t * hd * @sizeOf(i8));
                defer v_i8.deinit();
                var ks = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
                defer ks.deinit();
                var vs = try device.allocPrivate(n_kv * total_t * @sizeOf(f32));
                defer vs.deinit();
                var k_bounds = try device.allocPrivate(n_kv * max_blocks * hd * 4);
                defer k_bounds.deinit();
                var q_buf = try device.allocPrivate(16 * n_heads * hd * @sizeOf(f32));
                defer q_buf.deinit();
                var score_buf = try device.allocPrivate(16 * n_heads * max_blocks * @sizeOf(f32));
                defer score_buf.deinit();
                var sel_buf = try device.allocPrivate(16 * n_heads * max_sel * @sizeOf(u32));
                defer sel_buf.deinit();
                var cnt_buf = try device.allocPrivate(16 * n_heads * @sizeOf(u32));
                defer cnt_buf.deinit();
                var out_buf = try device.allocPrivate(16 * n_heads * hd * @sizeOf(f32));
                defer out_buf.deinit();
                var part_out = try device.allocPrivate(16 * n_heads * qwen38.gdn_fast_dispatch.SPLIT_KV_PREFILL_SPLITS * hd * @sizeOf(f32));
                defer part_out.deinit();
                var part_ml = try device.allocPrivate(16 * n_heads * qwen38.gdn_fast_dispatch.SPLIT_KV_PREFILL_SPLITS * 2 * @sizeOf(f32));
                defer part_ml.deinit();

                const SdpaCtx = struct {
                    qk: *const qwen38.Qwen38KernelLib,
                    fk: *const qwen38.Qwen38FastKernelLib,
                    q: *const metal.Buffer,
                    kb: *const metal.Buffer,
                    k_i8: *const metal.Buffer,
                    v_i8: *const metal.Buffer,
                    ks: *const metal.Buffer,
                    vs: *const metal.Buffer,
                    sc: *const metal.Buffer,
                    sel: *const metal.Buffer,
                    cnt: *const metal.Buffer,
                    po: *const metal.Buffer,
                    pml: *const metal.Buffer,
                    out: *const metal.Buffer,
                    m: usize,
                    total_t: usize,
                    max_blocks: usize,
                };
                for ([_]usize{ 2, 4, 8, 16 }) |m| {
                    const ctx = SdpaCtx{
                        .qk = &qwen38_kernels,
                        .fk = &fast_kernels,
                        .q = &q_buf,
                        .kb = &k_bounds,
                        .k_i8 = &k_i8,
                        .v_i8 = &v_i8,
                        .ks = &ks,
                        .vs = &vs,
                        .sc = &score_buf,
                        .sel = &sel_buf,
                        .cnt = &cnt_buf,
                        .po = &part_out,
                        .pml = &part_ml,
                        .out = &out_buf,
                        .m = m,
                        .total_t = total_t,
                        .max_blocks = max_blocks,
                    };
                    const dec_us = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: SdpaCtx) !void {
                            for (0..16) |_| {
                                try c.fk.encodeBlockSparseSelectDecodeRadix(enc, metal.BufferSlice.whole(c.q), metal.BufferSlice.whole(c.kb), metal.BufferSlice.whole(c.sc), metal.BufferSlice.whole(c.sel), metal.BufferSlice.whole(c.cnt), c.m, n_heads, n_kv, hd, c.total_t - c.m, block_size, local_blocks, top_k, c.max_blocks, max_sel);
                                enc.memoryBarrier();
                                try c.qk.encodeBlockSparseSdpaDecodeI8(enc, metal.BufferSlice.whole(c.q), metal.BufferSlice.whole(c.k_i8), metal.BufferSlice.whole(c.v_i8), metal.BufferSlice.whole(c.ks), metal.BufferSlice.whole(c.vs), metal.BufferSlice.whole(c.sel), metal.BufferSlice.whole(c.cnt), metal.BufferSlice.whole(c.out), c.m, c.total_t, n_heads, n_kv, hd, c.total_t - c.m, block_size, c.total_t, max_sel);
                                enc.memoryBarrier();
                            }
                        }
                    }.run, ctx, 1, 5);
                    const pref_us = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: SdpaCtx) !void {
                            for (0..16) |_| {
                                try c.fk.encodeBlockSparseSelectPrefillRadix(enc, metal.BufferSlice.whole(c.q), metal.BufferSlice.whole(c.kb), metal.BufferSlice.whole(c.sc), metal.BufferSlice.whole(c.sel), metal.BufferSlice.whole(c.cnt), c.m, n_heads, n_kv, hd, c.total_t - c.m, block_size, local_blocks, top_k, c.max_blocks, max_sel);
                                enc.memoryBarrier();
                                try c.fk.encodeBlockSparseSdpaPrefillFastI8(enc, metal.BufferSlice.whole(c.q), metal.BufferSlice.whole(c.k_i8), metal.BufferSlice.whole(c.v_i8), metal.BufferSlice.whole(c.ks), metal.BufferSlice.whole(c.vs), metal.BufferSlice.whole(c.sel), metal.BufferSlice.whole(c.cnt), metal.BufferSlice.whole(c.out), c.m, c.total_t, n_heads, n_kv, hd, c.total_t - c.m, block_size, c.total_t, max_sel);
                                enc.memoryBarrier();
                            }
                        }
                    }.run, ctx, 1, 5);
                    const splitk_us = try timeGpuUs(&device, struct {
                        fn run(enc: *metal.ComputeEncoder, c: SdpaCtx) !void {
                            for (0..16) |_| {
                                try c.fk.encodeBlockSparseSelectPrefillRadix(enc, metal.BufferSlice.whole(c.q), metal.BufferSlice.whole(c.kb), metal.BufferSlice.whole(c.sc), metal.BufferSlice.whole(c.sel), metal.BufferSlice.whole(c.cnt), c.m, n_heads, n_kv, hd, c.total_t - c.m, block_size, local_blocks, top_k, c.max_blocks, max_sel);
                                enc.memoryBarrier();
                                try c.fk.encodeBlockSparseSdpaPrefillFastSplitKI8(enc, metal.BufferSlice.whole(c.q), metal.BufferSlice.whole(c.k_i8), metal.BufferSlice.whole(c.v_i8), metal.BufferSlice.whole(c.ks), metal.BufferSlice.whole(c.vs), metal.BufferSlice.whole(c.sel), metal.BufferSlice.whole(c.cnt), metal.BufferSlice.whole(c.po), metal.BufferSlice.whole(c.pml), metal.BufferSlice.whole(c.out), c.m, c.total_t, n_heads, n_kv, hd, c.total_t - c.m, block_size, c.total_t, max_sel, qwen38.gdn_fast_dispatch.SPLIT_KV_PREFILL_SPLITS);
                                enc.memoryBarrier();
                            }
                        }
                    }.run, ctx, 1, 5);
                    std.debug.print(
                        "  ctx={d:>6} M={d:>2} (16L): decode_sdpa={d:>6.2}ms -> prefill_nax={d:>6.2}ms -> splitk8={d:>6.2}ms ({d:.2}x vs dec)\n",
                        .{ total_t, m, dec_us / 1000.0, pref_us / 1000.0, splitk_us / 1000.0, dec_us / @max(splitk_us, 0.1) },
                    );
                }
            }
        }

        // 4. Live M5 Max 27B 48-Layer GDN Recurrent vs WY-16 Benchmark at M = 4, 8!
        {
            const hk: usize = 16;
            const hv: usize = 48;
            const dk: usize = 128;
            const dv: usize = 128;
            const val_dim = hv * dv;
            const conv_dim = 2 * hk * dk + val_dim;
            var qkv = try device.allocPrivate(8 * conv_dim * @sizeOf(f32));
            defer qkv.deinit();
            var z_b = try device.allocPrivate(8 * val_dim * @sizeOf(f32));
            defer z_b.deinit();
            var a_b = try device.allocPrivate(8 * hv * @sizeOf(f32));
            defer a_b.deinit();
            var b_b = try device.allocPrivate(8 * hv * @sizeOf(f32));
            defer b_b.deinit();
            var a_log = try device.allocPrivate(hv * @sizeOf(f32));
            defer a_log.deinit();
            var dt_b = try device.allocPrivate(hv * @sizeOf(f32));
            defer dt_b.deinit();
            var nw = try device.allocPrivate(dv * @sizeOf(f32));
            defer nw.deinit();
            var state = try device.allocPrivate(hv * dk * dv * @sizeOf(f32));
            defer state.deinit();
            var out = try device.allocPrivate(8 * val_dim * @sizeOf(f32));
            defer out.deinit();

            const GdnCtx = struct {
                qk: *const qwen38.Qwen38KernelLib,
                qkv: *const metal.Buffer,
                z: *const metal.Buffer,
                a: *const metal.Buffer,
                b: *const metal.Buffer,
                al: *const metal.Buffer,
                dt: *const metal.Buffer,
                nw: *const metal.Buffer,
                st: *const metal.Buffer,
                out: *const metal.Buffer,
                m: usize,
                use_wy: bool,
            };
            std.debug.print("\n[VERIFY-M8-FAST 27B 48-LAYER GDN RECURRENT vs WY-16]\n", .{});
            for ([_]usize{ 2, 4, 8 }) |m| {
                const ctx_rec = GdnCtx{ .qk = &qwen38_kernels, .qkv = &qkv, .z = &z_b, .a = &a_b, .b = &b_b, .al = &a_log, .dt = &dt_b, .nw = &nw, .st = &state, .out = &out, .m = m, .use_wy = false };
                const ctx_wy = GdnCtx{ .qk = &qwen38_kernels, .qkv = &qkv, .z = &z_b, .a = &a_b, .b = &b_b, .al = &a_log, .dt = &dt_b, .nw = &nw, .st = &state, .out = &out, .m = m, .use_wy = true };
                const rec_us = try timeGpuUs(&device, struct {
                    fn run(enc: *metal.ComputeEncoder, c: GdnCtx) !void {
                        for (0..48) |_| {
                            try c.qk.encodeGdnStepOrPrefill(enc, metal.BufferSlice.whole(c.qkv), metal.BufferSlice.whole(c.z), metal.BufferSlice.whole(c.a), metal.BufferSlice.whole(c.b), metal.BufferSlice.whole(c.al), metal.BufferSlice.whole(c.dt), metal.BufferSlice.whole(c.nw), metal.BufferSlice.whole(c.st), metal.BufferSlice.whole(c.out), c.m, hk, hv, dk, dv, 1e-6, c.use_wy);
                            enc.memoryBarrier();
                        }
                    }
                }.run, ctx_rec, 1, 5);
                const wy_us = try timeGpuUs(&device, struct {
                    fn run(enc: *metal.ComputeEncoder, c: GdnCtx) !void {
                        for (0..48) |_| {
                            try c.qk.encodeGdnStepOrPrefill(enc, metal.BufferSlice.whole(c.qkv), metal.BufferSlice.whole(c.z), metal.BufferSlice.whole(c.a), metal.BufferSlice.whole(c.b), metal.BufferSlice.whole(c.al), metal.BufferSlice.whole(c.dt), metal.BufferSlice.whole(c.nw), metal.BufferSlice.whole(c.st), metal.BufferSlice.whole(c.out), c.m, hk, hv, dk, dv, 1e-6, c.use_wy);
                            enc.memoryBarrier();
                        }
                    }
                }.run, ctx_wy, 1, 5);
                std.debug.print(
                    "  48L GDN M={d}: recurrent={d:>6.2}ms vs wy16={d:>6.2}ms ({d:.2}x)\n",
                    .{ m, rec_us / 1000.0, wy_us / 1000.0, rec_us / @max(wy_us, 0.1) },
                );
            }
        }
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
}

// ============================================================================
// QWEN38-WAVE1: 64-Row GQA-Packed NAX SDPA, Fused W8A8-PC SwiGLU, Fused
//               LM-Head Argmax, Q4-G64 MTP Body, Windowed Coarse-2 + Indirect
//               Early-Exit, & MTP Prompt KV Prefill + Prefix Checkpoint Parity
// ============================================================================

test "QWEN38-WAVE1: GQA64 NAX SDPA, W8A8-PC SwiGLU, Fused LM-Head Argmax, Q4-G64 MTP, & MTP Prompt Prefill Parity" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const base_buffers = device.accounting.live_buffer_count;
    var prng = std.Random.DefaultPrng.init(0x5741_5645_0001);
    const rand = prng.random();

    // 1. 64-row GQA-packed Metal 4 NAX SDPA (gqa=6, hd=256) prefill & split-K verify parity
    if (fast_kernels.hasDenseSdpaGqa64NaxI8()) {
        const n_heads: usize = 24;
        const n_kv: usize = 4;
        const gqa: usize = n_heads / n_kv;
        const hd: usize = 256;
        const rdim: usize = 64;
        const max_seq: usize = 512;
        const kv_len: usize = 320;
        const q_len_pref: usize = 64;
        const q_len_ver: usize = 16;

        const q_raw_h = try allocator.alloc(f32, q_len_pref * n_heads * 2 * hd);
        defer allocator.free(q_raw_h);
        for (q_raw_h) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;
        const qn_h = try allocator.alloc(f32, hd);
        defer allocator.free(qn_h);
        for (qn_h) |*v| v.* = 0.8 + rand.float(f32) * 0.4;

        const k_i8_h = try allocator.alloc(i8, n_kv * max_seq * hd);
        defer allocator.free(k_i8_h);
        const v_i8_h = try allocator.alloc(i8, n_kv * max_seq * hd);
        defer allocator.free(v_i8_h);
        for (k_i8_h) |*x| x.* = @intCast(rand.intRangeAtMost(i32, -100, 100));
        for (v_i8_h) |*x| x.* = @intCast(rand.intRangeAtMost(i32, -100, 100));
        const ks_h = try allocator.alloc(f32, n_kv * max_seq);
        defer allocator.free(ks_h);
        const vs_h = try allocator.alloc(f32, n_kv * max_seq);
        defer allocator.free(vs_h);
        for (ks_h) |*x| x.* = 0.005 + rand.float(f32) * 0.01;
        for (vs_h) |*x| x.* = 0.005 + rand.float(f32) * 0.01;

        var q_raw_b = try device.allocShared(q_raw_h.len * @sizeOf(f32));
        defer q_raw_b.deinit();
        try q_raw_b.writeSlice(f32, q_raw_h);
        var qn_b = try device.allocShared(qn_h.len * @sizeOf(f32));
        defer qn_b.deinit();
        try qn_b.writeSlice(f32, qn_h);
        var k_b = try device.allocShared(k_i8_h.len * @sizeOf(i8));
        defer k_b.deinit();
        try k_b.writeSlice(i8, k_i8_h);
        var v_b = try device.allocShared(v_i8_h.len * @sizeOf(i8));
        defer v_b.deinit();
        try v_b.writeSlice(i8, v_i8_h);
        var ks_b = try device.allocShared(ks_h.len * @sizeOf(f32));
        defer ks_b.deinit();
        try ks_b.writeSlice(f32, ks_h);
        var vs_b = try device.allocShared(vs_h.len * @sizeOf(f32));
        defer vs_b.deinit();
        try vs_b.writeSlice(f32, vs_h);

        var q_f32_b = try device.allocPrivate(q_len_pref * n_heads * hd * @sizeOf(f32));
        defer q_f32_b.deinit();
        const padded_pref = n_kv * std.mem.alignForward(usize, q_len_pref * gqa, 64) * hd;
        var q_f16_b = try device.allocPrivate(padded_pref * @sizeOf(u16));
        defer q_f16_b.deinit();
        var gate_ref_b = try device.allocShared(q_len_pref * n_heads * hd * @sizeOf(f32));
        defer gate_ref_b.deinit();
        var gate_gqa_b = try device.allocShared(q_len_pref * n_heads * hd * @sizeOf(f32));
        defer gate_gqa_b.deinit();
        var out_ref_b = try device.allocShared(q_len_pref * n_heads * hd * @sizeOf(f32));
        defer out_ref_b.deinit();
        var out_gqa_b = try device.allocShared(q_len_pref * n_heads * hd * @sizeOf(f32));
        defer out_gqa_b.deinit();
        var part_out_b = try device.allocPrivate(q_len_ver * 8 * n_heads * hd * @sizeOf(f32));
        defer part_out_b.deinit();
        var part_ml_b = try device.allocPrivate(q_len_ver * 8 * n_heads * 2 * @sizeOf(f32));
        defer part_ml_b.deinit();

        // 1a. Prefill q_len=64, kv_len=320
        {
            const q_pos_off = kv_len - q_len_pref;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try qwen38_kernels.encodeFullQPrep(&enc, metal.BufferSlice.whole(&q_raw_b), metal.BufferSlice.whole(&qn_b), metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&gate_ref_b), q_len_pref, n_heads, hd, rdim, q_pos_off, true, 1e-6, 10_000_000.0, 1.0, 262144, 32.0, 1.0);
            try qwen38_kernels.encodeFullQPrepGqaF16(&enc, metal.BufferSlice.whole(&q_raw_b), metal.BufferSlice.whole(&qn_b), metal.BufferSlice.whole(&q_f16_b), metal.BufferSlice.whole(&gate_gqa_b), q_len_pref, n_heads, n_kv, hd, rdim, q_pos_off, true, 1e-6, 10_000_000.0, 1.0, 262144, 32.0, 1.0);
            enc.memoryBarrier();
            try fast_kernels.encodeDenseSdpaPrefillFastI8(&enc, metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&k_b), metal.BufferSlice.whole(&v_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&out_ref_b), q_len_pref, kv_len, n_heads, n_kv, hd, q_pos_off, 32, max_seq);
            try fast_kernels.encodeDenseSdpaPrefillGqa64NaxI8(&enc, metal.BufferSlice.whole(&q_f16_b), metal.BufferSlice.whole(&k_b), metal.BufferSlice.whole(&v_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&out_gqa_b), q_len_pref, kv_len, n_heads, n_kv, hd, q_pos_off, 32, max_seq);
            enc.end();
            _ = try cmd.commitAndWait(null, "wave1_gqa64_prefill_parity");

            try testing.expect(maxAbsDiff(try gate_ref_b.asSliceConst(f32), try gate_gqa_b.asSliceConst(f32)) == 0.0);
            try testing.expect(maxAbsDiff(try out_ref_b.asSliceConst(f32), try out_gqa_b.asSliceConst(f32)) <= 2e-2);
        }

        // 1b. Split-K Verify q_len=16, kv_len=320, splits=8
        {
            const q_pos_off = kv_len - q_len_ver;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try qwen38_kernels.encodeFullQPrep(&enc, metal.BufferSlice.whole(&q_raw_b), metal.BufferSlice.whole(&qn_b), metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&gate_ref_b), q_len_ver, n_heads, hd, rdim, q_pos_off, true, 1e-6, 10_000_000.0, 1.0, 262144, 32.0, 1.0);
            try qwen38_kernels.encodeFullQPrepGqaF16(&enc, metal.BufferSlice.whole(&q_raw_b), metal.BufferSlice.whole(&qn_b), metal.BufferSlice.whole(&q_f16_b), metal.BufferSlice.whole(&gate_gqa_b), q_len_ver, n_heads, n_kv, hd, rdim, q_pos_off, true, 1e-6, 10_000_000.0, 1.0, 262144, 32.0, 1.0);
            enc.memoryBarrier();
            try fast_kernels.encodeDenseSdpaPrefillFastSplitKI8(&enc, metal.BufferSlice.whole(&q_f32_b), metal.BufferSlice.whole(&k_b), metal.BufferSlice.whole(&v_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&part_out_b), metal.BufferSlice.whole(&part_ml_b), metal.BufferSlice.whole(&out_ref_b), q_len_ver, kv_len, n_heads, n_kv, hd, q_pos_off, 32, max_seq, 8);
            enc.memoryBarrier();
            try fast_kernels.encodeDenseSdpaVerifyGqa64SplitKNaxI8(&enc, metal.BufferSlice.whole(&q_f16_b), metal.BufferSlice.whole(&k_b), metal.BufferSlice.whole(&v_b), metal.BufferSlice.whole(&ks_b), metal.BufferSlice.whole(&vs_b), metal.BufferSlice.whole(&part_out_b), metal.BufferSlice.whole(&part_ml_b), metal.BufferSlice.whole(&out_gqa_b), q_len_ver, kv_len, n_heads, n_kv, hd, q_pos_off, 32, max_seq, 8);
            enc.end();
            _ = try cmd.commitAndWait(null, "wave1_gqa64_verify_parity");

            const n_el = q_len_ver * n_heads * hd;
            const r_sl = (try out_ref_b.asSliceConst(f32))[0..n_el];
            const g_sl = (try out_gqa_b.asSliceConst(f32))[0..n_el];
            try testing.expect(maxAbsDiff(r_sl, g_sl) <= 2e-2);
        }
    }

    // 2. Fused W8A8-PC NAX SwiGLU (Layouts M=64 & Narrow SG4 M=16) exact parity
    if (int8_kernels.hasW8A8Nax() and fast_kernels.hasW8A8PcSwiGluNax()) {
        const n_dim: usize = 512;
        const k_dim: usize = 512;
        for ([_]usize{ 16, 64 }) |m_dim| {
            var x_b = try device.allocShared(m_dim * k_dim * @sizeOf(i8));
            defer x_b.deinit();
            var xs_b = try device.allocShared(m_dim * @sizeOf(f32));
            defer xs_b.deinit();
            var wg_b = try device.allocShared(n_dim * k_dim * @sizeOf(i8));
            defer wg_b.deinit();
            var sg_b = try device.allocShared(n_dim * @sizeOf(f32));
            defer sg_b.deinit();
            var wu_b = try device.allocShared(n_dim * k_dim * @sizeOf(i8));
            defer wu_b.deinit();
            var su_b = try device.allocShared(n_dim * @sizeOf(f32));
            defer su_b.deinit();
            var gate_out_b = try device.allocShared(m_dim * n_dim * @sizeOf(f32));
            defer gate_out_b.deinit();
            var up_out_b = try device.allocShared(m_dim * n_dim * @sizeOf(f32));
            defer up_out_b.deinit();
            var fused_out_b = try device.allocShared(m_dim * n_dim * @sizeOf(f32));
            defer fused_out_b.deinit();

            for (try x_b.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
            for (try xs_b.asSliceMut(f32)) |*v| v.* = 0.004 + rand.float(f32) * 0.008;
            for (try wg_b.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
            for (try sg_b.asSliceMut(f32)) |*v| v.* = 0.004 + rand.float(f32) * 0.008;
            for (try wu_b.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
            for (try su_b.asSliceMut(f32)) |*v| v.* = 0.004 + rand.float(f32) * 0.008;

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try int8_kernels.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_b), metal.BufferSlice.whole(&xs_b), metal.BufferSlice.whole(&wg_b), metal.BufferSlice.whole(&sg_b), null, metal.BufferSlice.whole(&gate_out_b), m_dim, n_dim, k_dim);
            try int8_kernels.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_b), metal.BufferSlice.whole(&xs_b), metal.BufferSlice.whole(&wu_b), metal.BufferSlice.whole(&su_b), null, metal.BufferSlice.whole(&up_out_b), m_dim, n_dim, k_dim);
            try fast_kernels.encodeMatmulI8W8A8PcSwiGlu(&enc, metal.BufferSlice.whole(&x_b), metal.BufferSlice.whole(&xs_b), metal.BufferSlice.whole(&wg_b), metal.BufferSlice.whole(&sg_b), metal.BufferSlice.whole(&wu_b), metal.BufferSlice.whole(&su_b), metal.BufferSlice.whole(&fused_out_b), m_dim, n_dim, k_dim);
            enc.end();
            _ = try cmd.commitAndWait(null, "wave1_w8a8_swiglu_parity");

            const g_sl = try gate_out_b.asSliceConst(f32);
            const u_sl = try up_out_b.asSliceConst(f32);
            const f_sl = try fused_out_b.asSliceConst(f32);
            var max_d: f32 = 0.0;
            for (g_sl, u_sl, f_sl) |gv, uv, fv| {
                const ref = (gv / (1.0 + @exp(-gv))) * uv;
                const d = @abs(ref - fv);
                if (d > max_d) max_d = d;
            }
            try testing.expect(max_d <= 1e-4);
        }
    }

    // 3. Fused Split-K Per-Row INT8 LM Head + Argmax (Small-M M=1,4 & NAX F16 M=8) exact token match
    {
        const vocab: usize = 2048;
        const k_dim: usize = 512;
        const max_m: usize = 8;
        var x_f32_b = try device.allocShared(max_m * k_dim * @sizeOf(f32));
        defer x_f32_b.deinit();
        var x_f16_b = try device.allocPrivate(max_m * k_dim * @sizeOf(u16));
        defer x_f16_b.deinit();
        var w_b = try device.allocShared(vocab * k_dim * @sizeOf(i8));
        defer w_b.deinit();
        var s_b = try device.allocShared(vocab * @sizeOf(f32));
        defer s_b.deinit();
        var logits_b = try device.allocShared(max_m * vocab * @sizeOf(f32));
        defer logits_b.deinit();
        const argmax_blks = @max(metal.photon_kernels.ARGMAX_MAX_BLOCKS, qwen38.gdn_fast_dispatch.LM_HEAD_ARGMAX_MAX_BLOCKS);
        var pvals_b = try device.allocPrivate(max_m * argmax_blks * @sizeOf(f32));
        defer pvals_b.deinit();
        var pidxs_b = try device.allocPrivate(max_m * argmax_blks * @sizeOf(u32));
        defer pidxs_b.deinit();
        var out_ref_b = try device.allocShared(max_m * @sizeOf(u32));
        defer out_ref_b.deinit();
        var out_fused_b = try device.allocShared(max_m * @sizeOf(u32));
        defer out_fused_b.deinit();

        for (try x_f32_b.asSliceMut(f32)) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
        for (try w_b.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -90, 90));
        for (try s_b.asSliceMut(f32)) |*v| v.* = 0.005 + rand.float(f32) * 0.01;

        for ([_]usize{ 1, 4, 8 }) |m_dim| {
            if (m_dim >= 5 and !fast_kernels.hasLmHeadArgmaxNaxF16()) continue;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            if (m_dim >= 5) {
                try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_f32_b), metal.BufferSlice.whole(&x_f16_b), m_dim * k_dim);
                enc.memoryBarrier();
                try int8_kernels.encodeMatmulNaxPerRowF16(&enc, metal.BufferSlice.whole(&x_f16_b), metal.BufferSlice.whole(&w_b), metal.BufferSlice.whole(&s_b), null, metal.BufferSlice.whole(&logits_b), m_dim, vocab, k_dim);
                enc.memoryBarrier();
                try photon_kernels.encodeArgmaxBatched(&enc, metal.BufferSlice.whole(&logits_b), metal.BufferSlice.whole(&pvals_b), metal.BufferSlice.whole(&pidxs_b), metal.BufferSlice.whole(&out_ref_b), m_dim, vocab);
                enc.memoryBarrier();
                try fast_kernels.encodeLmHeadArgmaxNaxF16(&enc, metal.BufferSlice.whole(&x_f16_b), metal.BufferSlice.whole(&w_b), metal.BufferSlice.whole(&s_b), metal.BufferSlice.whole(&pvals_b), metal.BufferSlice.whole(&pidxs_b), metal.BufferSlice.whole(&out_fused_b), m_dim, vocab, k_dim);
            } else {
                try int8_kernels.encodeLinearPerRow(&enc, metal.BufferSlice.whole(&x_f32_b), metal.BufferSlice.whole(&w_b), metal.BufferSlice.whole(&s_b), null, metal.BufferSlice.whole(&logits_b), m_dim, vocab, k_dim);
                enc.memoryBarrier();
                try photon_kernels.encodeArgmaxBatched(&enc, metal.BufferSlice.whole(&logits_b), metal.BufferSlice.whole(&pvals_b), metal.BufferSlice.whole(&pidxs_b), metal.BufferSlice.whole(&out_ref_b), m_dim, vocab);
                enc.memoryBarrier();
                try fast_kernels.encodeLmHeadArgmaxSmallMF32(&enc, metal.BufferSlice.whole(&x_f32_b), metal.BufferSlice.whole(&w_b), metal.BufferSlice.whole(&s_b), metal.BufferSlice.whole(&pvals_b), metal.BufferSlice.whole(&pidxs_b), metal.BufferSlice.whole(&out_fused_b), m_dim, vocab, k_dim);
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "wave1_lm_head_argmax_parity");

            const ref_toks = (try out_ref_b.asSliceConst(u32))[0..m_dim];
            const fused_toks = (try out_fused_b.asSliceConst(u32))[0..m_dim];
            try testing.expectEqualSlices(u32, ref_toks, fused_toks);
        }
    }

    // 4. Q4-G64 MTP body + MTP Prompt KV Prefill + Prefix Checkpoints + Windowed Coarse-2 Indirect Early-Exit
    {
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
            .mtp_num_hidden_layers = 1,
            .tie_word_embeddings = false,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x5741_5645_0002);
        defer host.deinit();
        var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, 0x5741_5645_0003);
        defer mtp_host.deinit();

        var mw_i8 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw_i8.deinit();
        var mtp_mw = try qwen38.MtpMetalWeights.uploadFromHost(allocator, &device, &host.config, &mtp_host, .i8, .private);
        defer mtp_mw.deinit();

        var mtp_ref = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
        defer mtp_ref.deinit();
        try mtp_ref.attachFastKernels(&fast_kernels);
        mtp_ref.use_q4_body = false;

        var mtp_pref = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
        defer mtp_pref.deinit();
        try mtp_pref.attachFastKernels(&fast_kernels);
        mtp_pref.use_q4_body = false;

        const n_pf: usize = 12;
        const pf_toks = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 };
        const d = host.config.hidden_size;
        var h_buf = try device.allocShared((n_pf + 1) * d * @sizeOf(f32));
        defer h_buf.deinit();
        for (try h_buf.asSliceMut(f32)) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.4;

        // Step-by-step reference KV population vs batched `prefillChunkGpu`
        for (0..n_pf) |t| {
            const hs = metal.BufferSlice.at(&h_buf, @intCast(t * d * @sizeOf(f32)));
            try mtp_ref.stepKvOnlyFromGpuHidden(pf_toks[t], hs, t);
        }
        try mtp_pref.prefillChunkGpu(&pf_toks, metal.BufferSlice.whole(&h_buf), 0);
        try testing.expectEqual(n_pf, mtp_pref.pos);

        // Save prefix checkpoint at pos = n_pf, run next step, restore checkpoint, and re-run!
        try testing.expect(try mtp_pref.savePrefixCheckpointAt(0));
        try testing.expectEqual(@as(?usize, n_pf), mtp_pref.prefixCheckpointPosAt(0));

        const next_h = metal.BufferSlice.at(&h_buf, @intCast(n_pf * d * @sizeOf(f32)));
        _ = try mtp_ref.stepFromGpuHidden(51, next_h, n_pf, false);
        _ = try mtp_pref.stepFromGpuHidden(51, next_h, n_pf, false);
        const lg_ref = try allocator.dupe(f32, try mtp_ref.logits_buf.asSliceConst(f32));
        defer allocator.free(lg_ref);
        const lg_pref = try allocator.dupe(f32, try mtp_pref.logits_buf.asSliceConst(f32));
        defer allocator.free(lg_pref);
        // Verify exact FP32 parity on small-M (< nax_f16_min_m) and FP16-NAX parity on batched M=12
        const pref_diff = maxAbsDiff(lg_ref, lg_pref);
        try testing.expect(pref_diff <= 2.5e-2);
        var ref_arg: usize = 0;
        var pref_arg: usize = 0;
        for (1..lg_ref.len) |vi| {
            if (lg_ref[vi] > lg_ref[ref_arg]) ref_arg = vi;
            if (lg_pref[vi] > lg_pref[pref_arg]) pref_arg = vi;
        }
        try testing.expectEqual(ref_arg, pref_arg);

        // Also verify FP32-path prefillChunkGpu (M=3 < nax_f16_min_m=4) matches step-by-step tightly (<= 1e-4)
        {
            var mtp_r3 = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
            defer mtp_r3.deinit();
            try mtp_r3.attachFastKernels(&fast_kernels);
            mtp_r3.use_q4_body = false;

            var mtp_p3 = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
            defer mtp_p3.deinit();
            try mtp_p3.attachFastKernels(&fast_kernels);
            mtp_p3.use_q4_body = false;

            for (0..3) |t| {
                const hs = metal.BufferSlice.at(&h_buf, @intCast(t * d * @sizeOf(f32)));
                try mtp_r3.stepKvOnlyFromGpuHidden(pf_toks[t], hs, t);
            }
            try mtp_p3.prefillChunkGpu(pf_toks[0..3], metal.BufferSlice.whole(&h_buf), 0);
            _ = try mtp_r3.stepFromGpuHidden(51, next_h, 3, false);
            _ = try mtp_p3.stepFromGpuHidden(51, next_h, 3, false);
            try testing.expect(maxAbsDiff(try mtp_r3.logits_buf.asSliceConst(f32), try mtp_p3.logits_buf.asSliceConst(f32)) <= 1e-4);
        }

        try testing.expect(try mtp_pref.restorePrefixCheckpointAt(0));
        try testing.expectEqual(n_pf, mtp_pref.pos);
        _ = try mtp_pref.stepFromGpuHidden(51, next_h, n_pf, false);
        try testing.expect(maxAbsDiff(lg_pref, try mtp_pref.logits_buf.asSliceConst(f32)) <= 1e-5);

        // Q4-G64 body + windowed Coarse-2 + hardware indirect early-exit + fused bridge
        var mtp_q4 = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
        defer mtp_q4.deinit();
        try mtp_q4.attachFastKernels(&fast_kernels);
        try mtp_q4.prefillChunkGpu(&pf_toks, metal.BufferSlice.whole(&h_buf), 0);
        var rng = refract.generation.SplitMix64.init(42);
        const c2_early = (try mtp_q4.draftCoarse2ChainWindowed(
            51,
            next_h,
            n_pf,
            6,
            .{ .mode = .greedy },
            &rng,
            0.9999, // force hardware indirect early-exit after step 0!
            0.9999,
            .{ .prefix_len = 64, .tail_start = 112 },
            null,
        )).?;
        try testing.expectEqual(@as(usize, 1), c2_early.len);
        try testing.expectEqual(n_pf + 1, mtp_q4.pos);

        // Full gated chain (low threshold must NOT falsely early-exit) with fused bridge in the same CB
        const c2_bridge = (try mtp_q4.draftCoarse2ChainWindowed(
            55,
            next_h,
            n_pf + 2,
            4,
            .{ .mode = .greedy },
            &rng,
            1e-6,
            1e-9,
            .{ .prefix_len = 64, .tail_start = 112 },
            .{ .token_id = 53, .hidden = next_h, .rope_pos = n_pf + 1 },
        )).?;
        try testing.expectEqual(@as(usize, 4), c2_bridge.len);
        try testing.expectEqual(n_pf + 2, c2_bridge.saved_pos);
        try testing.expectEqual(n_pf + 6, mtp_q4.pos);
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
}


test "QWEN38-WAVE2: Single-Read M=17..64 NAX, Fused 64x256 Prefill MLP, & Batched Q4-G64 MTP-N Parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
    defer fast_kernels.deinit();

    const base_buffers = device.accounting.live_buffer_count;
    var prng = std.Random.DefaultPrng.init(0x5741_5645_0002);
    const rand = prng.random();

    // 1. Single-Read M=17..96 W8A8-PC NAX (single + residual + stacked4 w/ non-32-aligned 48-row slice)
    if (fast_kernels.hasW8A8PcSingleRead() and int8_kernels.hasW8A8Stacked()) {
        const max_m: usize = 128;
        const k_dim: usize = 512;
        const n_single: usize = 192;
        const s_rows = [4]usize{ 96, 64, 48, 48 }; // matches GDN non-32-aligned a/b=48!
        const tot_rows: usize = 96 + 64 + 48 + 48;
        const s_offs = [4]usize{ 0, 96, 160, 208 };

        var x_i8 = try device.allocShared(max_m * k_dim * @sizeOf(i8));
        defer x_i8.deinit();
        var x_sc = try device.allocShared(max_m * @sizeOf(f32));
        defer x_sc.deinit();
        var w_s = try device.allocShared(n_single * k_dim * @sizeOf(i8));
        defer w_s.deinit();
        var s_s = try device.allocShared(n_single * @sizeOf(f32));
        defer s_s.deinit();
        var res_b = try device.allocShared(max_m * n_single * @sizeOf(f32));
        defer res_b.deinit();
        var out_ref = try device.allocShared(max_m * n_single * @sizeOf(f32));
        defer out_ref.deinit();
        var out_sr = try device.allocShared(max_m * n_single * @sizeOf(f32));
        defer out_sr.deinit();

        var w_stk = try device.allocShared(tot_rows * k_dim * @sizeOf(i8));
        defer w_stk.deinit();
        var s_stk = try device.allocShared(tot_rows * @sizeOf(f32));
        defer s_stk.deinit();
        var r0 = try device.allocShared(max_m * s_rows[0] * @sizeOf(f32));
        defer r0.deinit();
        var r1 = try device.allocShared(max_m * s_rows[1] * @sizeOf(f32));
        defer r1.deinit();
        var r2 = try device.allocShared(max_m * s_rows[2] * @sizeOf(f32));
        defer r2.deinit();
        var r3 = try device.allocShared(max_m * s_rows[3] * @sizeOf(f32));
        defer r3.deinit();
        var t0 = try device.allocShared(max_m * s_rows[0] * @sizeOf(f32));
        defer t0.deinit();
        var t1 = try device.allocShared(max_m * s_rows[1] * @sizeOf(f32));
        defer t1.deinit();
        var t2 = try device.allocShared(max_m * s_rows[2] * @sizeOf(f32));
        defer t2.deinit();
        var t3 = try device.allocShared(max_m * s_rows[3] * @sizeOf(f32));
        defer t3.deinit();

        for (try x_i8.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
        for (try x_sc.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.02;
        for (try w_s.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
        for (try s_s.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.02;
        for (try res_b.asSliceMut(f32)) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;
        for (try w_stk.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -80, 80));
        for (try s_stk.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.02;

        for ([_]usize{ 23, 47, 64, 65, 96 }) |m_dim| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            // Single + residual parity
            try int8_kernels.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_s), metal.BufferSlice.whole(&s_s), null, metal.BufferSlice.whole(&out_ref), m_dim, n_single, k_dim);
            enc.memoryBarrier();
            try photon_kernels.encodeResidualAdd(&enc, metal.BufferSlice.whole(&res_b), metal.BufferSlice.whole(&out_ref), metal.BufferSlice.whole(&out_ref), m_dim * n_single);
            try fast_kernels.encodeMatmulI8W8A8PcSingleRead(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_s), metal.BufferSlice.whole(&s_s), metal.BufferSlice.whole(&res_b), metal.BufferSlice.whole(&out_sr), m_dim, n_single, k_dim);

            // Stacked4 parity
            try int8_kernels.encodeMatmulI8W8A8PcStacked4(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_stk), metal.BufferSlice.whole(&s_stk), metal.BufferSlice.whole(&r0), metal.BufferSlice.whole(&r1), metal.BufferSlice.whole(&r2), metal.BufferSlice.whole(&r3), m_dim, k_dim, 4, s_rows, s_offs, false);
            try fast_kernels.encodeMatmulI8W8A8PcStacked4SingleRead(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&w_stk), metal.BufferSlice.whole(&s_stk), metal.BufferSlice.whole(&t0), metal.BufferSlice.whole(&t1), metal.BufferSlice.whole(&t2), metal.BufferSlice.whole(&t3), m_dim, k_dim, 4, s_rows, s_offs);

            enc.end();
            _ = try cmd.commitAndWait(null, "wave2_sr_nax_parity");

            try testing.expect(maxAbsDiff((try out_ref.asSliceConst(f32))[0 .. m_dim * n_single], (try out_sr.asSliceConst(f32))[0 .. m_dim * n_single]) <= 1e-4);
            try testing.expect(maxAbsDiff((try r0.asSliceConst(f32))[0 .. m_dim * s_rows[0]], (try t0.asSliceConst(f32))[0 .. m_dim * s_rows[0]]) <= 1e-4);
            try testing.expect(maxAbsDiff((try r1.asSliceConst(f32))[0 .. m_dim * s_rows[1]], (try t1.asSliceConst(f32))[0 .. m_dim * s_rows[1]]) <= 1e-4);
            try testing.expect(maxAbsDiff((try r2.asSliceConst(f32))[0 .. m_dim * s_rows[2]], (try t2.asSliceConst(f32))[0 .. m_dim * s_rows[2]]) <= 1e-4);
            try testing.expect(maxAbsDiff((try r3.asSliceConst(f32))[0 .. m_dim * s_rows[3]], (try t3.asSliceConst(f32))[0 .. m_dim * s_rows[3]]) <= 1e-4);
        }
    }

    // 2. Single-Read M=17..64 Fused LM Head + Argmax parity (M=23 and M=45)
    if (fast_kernels.hasLmHeadArgmaxNaxF16()) {
        const vocab: usize = 1024;
        const k_dim: usize = 256;
        const max_m: usize = 64;
        var x_f32 = try device.allocShared(max_m * k_dim * @sizeOf(f32));
        defer x_f32.deinit();
        var x_f16 = try device.allocPrivate(max_m * k_dim * @sizeOf(u16));
        defer x_f16.deinit();
        var w_b = try device.allocShared(vocab * k_dim * @sizeOf(i8));
        defer w_b.deinit();
        var s_b = try device.allocShared(vocab * @sizeOf(f32));
        defer s_b.deinit();
        var lg_b = try device.allocPrivate(max_m * vocab * @sizeOf(f32));
        defer lg_b.deinit();
        var pv = try device.allocPrivate(max_m * qwen38.gdn_fast_dispatch.LM_HEAD_ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        defer pv.deinit();
        var pi = try device.allocPrivate(max_m * qwen38.gdn_fast_dispatch.LM_HEAD_ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        defer pi.deinit();
        var out_ref = try device.allocShared(max_m * @sizeOf(u32));
        defer out_ref.deinit();
        var out_sr = try device.allocShared(max_m * @sizeOf(u32));
        defer out_sr.deinit();

        for (try x_f32.asSliceMut(f32)) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
        for (try w_b.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -90, 90));
        for (try s_b.asSliceMut(f32)) |*v| v.* = 0.005 + rand.float(f32) * 0.01;

        for ([_]usize{ 23, 45 }) |m_dim| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_f32), metal.BufferSlice.whole(&x_f16), m_dim * k_dim);
            enc.memoryBarrier();
            try int8_kernels.encodeMatmulNaxPerRowF16(&enc, metal.BufferSlice.whole(&x_f16), metal.BufferSlice.whole(&w_b), metal.BufferSlice.whole(&s_b), null, metal.BufferSlice.whole(&lg_b), m_dim, vocab, k_dim);
            enc.memoryBarrier();
            try photon_kernels.encodeArgmaxBatched(&enc, metal.BufferSlice.whole(&lg_b), metal.BufferSlice.whole(&pv), metal.BufferSlice.whole(&pi), metal.BufferSlice.whole(&out_ref), m_dim, vocab);
            enc.memoryBarrier();
            try fast_kernels.encodeLmHeadArgmaxNaxF16(&enc, metal.BufferSlice.whole(&x_f16), metal.BufferSlice.whole(&w_b), metal.BufferSlice.whole(&s_b), metal.BufferSlice.whole(&pv), metal.BufferSlice.whole(&pi), metal.BufferSlice.whole(&out_sr), m_dim, vocab, k_dim);
            enc.end();
            _ = try cmd.commitAndWait(null, "wave2_lm_head_sr_parity");
            try testing.expectEqualSlices(u32, (try out_ref.asSliceConst(u32))[0..m_dim], (try out_sr.asSliceConst(u32))[0..m_dim]);
        }
    }

    // 3. Fused Prefill 64x256 MLP Gate+Up+SiLU+FWHT-256+RotAmax parity (M=128, D=256, FF=512)
    if (fast_kernels.hasMlpFused64x256()) {
        const m_dim: usize = 128;
        const d_dim: usize = 256;
        const ff_dim: usize = 512;
        const seed: u32 = 0x1234_5678;

        var x_i8 = try device.allocShared(m_dim * d_dim * @sizeOf(i8));
        defer x_i8.deinit();
        var x_sc = try device.allocShared(m_dim * @sizeOf(f32));
        defer x_sc.deinit();
        var wg = try device.allocShared(ff_dim * d_dim * @sizeOf(i8));
        defer wg.deinit();
        var sg = try device.allocShared(ff_dim * @sizeOf(f32));
        defer sg.deinit();
        var wu = try device.allocShared(ff_dim * d_dim * @sizeOf(i8));
        defer wu.deinit();
        var su = try device.allocShared(ff_dim * @sizeOf(f32));
        defer su.deinit();

        var g_ref = try device.allocPrivate(m_dim * ff_dim * @sizeOf(f32));
        defer g_ref.deinit();
        var u_ref = try device.allocPrivate(m_dim * ff_dim * @sizeOf(f32));
        defer u_ref.deinit();
        var out_i8_ref = try device.allocShared(m_dim * ff_dim * @sizeOf(i8));
        defer out_i8_ref.deinit();
        var out_sc_ref = try device.allocShared(m_dim * @sizeOf(f32));
        defer out_sc_ref.deinit();

        var rot_tmp = try device.allocPrivate(m_dim * ff_dim * @sizeOf(f32));
        defer rot_tmp.deinit();
        var blk_amax = try device.allocPrivate(m_dim * (ff_dim / 256) * @sizeOf(f32));
        defer blk_amax.deinit();
        var out_i8_fus = try device.allocShared(m_dim * ff_dim * @sizeOf(i8));
        defer out_i8_fus.deinit();
        var out_sc_fus = try device.allocShared(m_dim * @sizeOf(f32));
        defer out_sc_fus.deinit();

        for (try x_i8.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -70, 70));
        for (try x_sc.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.02;
        for (try wg.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -70, 70));
        for (try sg.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.02;
        for (try wu.asSliceMut(i8)) |*v| v.* = @intCast(rand.intRangeAtMost(i32, -70, 70));
        for (try su.asSliceMut(f32)) |*v| v.* = 0.01 + rand.float(f32) * 0.02;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();
        try int8_kernels.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&wg), metal.BufferSlice.whole(&sg), null, metal.BufferSlice.whole(&g_ref), m_dim, ff_dim, d_dim);
        try int8_kernels.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&wu), metal.BufferSlice.whole(&su), null, metal.BufferSlice.whole(&u_ref), m_dim, ff_dim, d_dim);
        enc.memoryBarrier();
        try int8_kernels.encodeSiluMulFwhtI8Pc(&enc, metal.BufferSlice.whole(&g_ref), metal.BufferSlice.whole(&u_ref), metal.BufferSlice.whole(&out_i8_ref), metal.BufferSlice.whole(&out_sc_ref), m_dim, ff_dim, seed);
        try fast_kernels.encodeMlpGateUpSiluFwhtI8Pc64x256(&enc, metal.BufferSlice.whole(&x_i8), metal.BufferSlice.whole(&x_sc), metal.BufferSlice.whole(&wg), metal.BufferSlice.whole(&sg), metal.BufferSlice.whole(&wu), metal.BufferSlice.whole(&su), metal.BufferSlice.whole(&rot_tmp), metal.BufferSlice.whole(&blk_amax), metal.BufferSlice.whole(&out_i8_fus), metal.BufferSlice.whole(&out_sc_fus), m_dim, ff_dim, d_dim, seed);
        enc.end();
        _ = try cmd.commitAndWait(null, "wave2_mlp64x256_parity");

        try testing.expect(maxAbsDiff(try out_sc_ref.asSliceConst(f32), try out_sc_fus.asSliceConst(f32)) <= 1e-5);
        const ref_q = try out_i8_ref.asSliceConst(i8);
        const fus_q = try out_i8_fus.asSliceConst(i8);
        for (ref_q, fus_q) |a, b| {
            const diff: u32 = @abs(@as(i32, a) - @as(i32, b));
            try testing.expect(diff <= 1);
        }
    }

    // 4. Batched Q4-G64 MTP-N (B=4, K=4) vs Solo `draftCoarse2ChainWindowed` bit-exact greedy parity!
    {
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
            .mtp_num_hidden_layers = 1,
            .tie_word_embeddings = false,
            .layer_types = layers,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x5741_5645_2001);
        defer host.deinit();
        var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, 0x5741_5645_2002);
        defer mtp_host.deinit();

        var mw_i8 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw_i8.deinit();
        var mtp_mw = try qwen38.MtpMetalWeights.uploadFromHost(allocator, &device, &host.config, &mtp_host, .i8, .private);
        defer mtp_mw.deinit();

        var mtp_solo = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
        defer mtp_solo.deinit();
        try mtp_solo.attachFastKernels(&fast_kernels);

        var mtp_batch = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &mw_i8, &mtp_mw, 128, .i8);
        defer mtp_batch.deinit();
        try mtp_batch.attachFastKernels(&fast_kernels);
        try mtp_batch.shareOptimizedWeightsFrom(&mtp_solo);

        const d = host.config.hidden_size;
        const pf_toks = [_]u32{ 5, 9, 13, 17, 21, 25 };
        var h_buf = try device.allocShared(16 * d * @sizeOf(f32));
        defer h_buf.deinit();
        for (try h_buf.asSliceMut(f32)) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.4;

        // Populate 4 batch slots with different prompt lengths (2, 3, 4, 6) + seed hiddens
        const b_sids = [_]usize{ 0, 1, 2, 3 };
        const stoks = [_][]const u32{ pf_toks[0..2], pf_toks[0..3], pf_toks[0..4], pf_toks[0..6] };
        const srows = [_]usize{ 0, 0, 0, 0 };
        const sropes = [_]usize{ 0, 0, 0, 0 };
        const seed_rows = [_]usize{ 2, 3, 4, 6 };
        try mtp_batch.prefillBatchSlotsKv(&b_sids, &stoks, &h_buf, &srows, &sropes, &b_sids, &seed_rows);

        const anchors = [_]u32{ 31, 37, 41, 47 };
        const base_ropes = [_]usize{ 2, 3, 4, 6 };
        var rngs = [_]refract.generation.SplitMix64{
            refract.generation.SplitMix64.init(1),
            refract.generation.SplitMix64.init(2),
            refract.generation.SplitMix64.init(3),
            refract.generation.SplitMix64.init(4),
        };
        const rng_ptrs = [_]*refract.generation.SplitMix64{ &rngs[0], &rngs[1], &rngs[2], &rngs[3] };
        const samps = [_]refract.generation.SamplingConfig{
            .{ .mode = .greedy },
            .{ .mode = .greedy },
            .{ .mode = .greedy },
            .{ .mode = .greedy },
        };
        const br_toks = [_]?u32{ null, null, null, null };
        const br_ropes = [_]usize{ 0, 0, 0, 0 };
        const win = qwen38.dflash2.DFlash2DraftVocabWindow{ .prefix_len = 64, .tail_start = 112 };
        var b_res: [4]qwen38.drafter.MtpChainDraftResult = undefined;

        try testing.expect(try mtp_batch.draftBatchChain(&b_sids, &anchors, &base_ropes, 4, &samps, &rng_ptrs, win, &br_toks, &br_ropes, &b_res));

        // Compare every batch slot against solo `draftCoarse2ChainWindowed`!
        for (0..4) |bi| {
            mtp_solo.reset();
            try mtp_solo.prefillChunkGpu(stoks[bi], metal.BufferSlice.whole(&h_buf), 0);
            const seed_h = metal.BufferSlice.at(&h_buf, @intCast(seed_rows[bi] * d * @sizeOf(f32)));
            var s_rng = refract.generation.SplitMix64.init(99);
            const solo_r = (try mtp_solo.draftCoarse2ChainWindowed(
                anchors[bi],
                seed_h,
                base_ropes[bi],
                4,
                .{ .mode = .greedy },
                &s_rng,
                0.0,
                0.0,
                win,
                null,
            )).?;
            try testing.expectEqual(@as(usize, 4), b_res[bi].len);
            try testing.expectEqualSlices(u32, solo_r.tokens[0..4], b_res[bi].tokens[0..4]);
        }

        // Also test fused bridge + stochastic sampling in batched MTP!
        const br_sids = [_]usize{ 1, 3 };
        const br_src_rows = [_]usize{ 7, 8 };
        try mtp_batch.saveBatchSlotSeedHiddens(&h_buf, &b_sids, &seed_rows, &br_sids, &br_src_rows);
        const st_samps = [_]refract.generation.SamplingConfig{
            .{ .mode = .stochastic, .temperature = 0.8, .top_p = 0.95 },
            .{ .mode = .greedy },
            .{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.9 },
            .{ .mode = .greedy },
        };
        const br_toks2 = [_]?u32{ null, 53, null, 59 };
        const br_ropes2 = [_]usize{ 0, 7, 0, 10 };
        const next_ropes = [_]usize{ 6, 8, 8, 11 };
        try testing.expect(try mtp_batch.draftBatchChain(&b_sids, &anchors, &next_ropes, 4, &st_samps, &rng_ptrs, win, &br_toks2, &br_ropes2, &b_res));
        try testing.expectEqual(@as(usize, 12), mtp_batch.batchSlotPos(1)); // 3 + 4 + 1(bridge) + 4 = 12
        try testing.expectEqual(@as(usize, 15), mtp_batch.batchSlotPos(3)); // 6 + 4 + 1(bridge) + 4 = 15
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
}
