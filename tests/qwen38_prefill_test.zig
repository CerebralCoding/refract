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
            const draft = [_]u32{ 2, 4, 6, 8, 10 };
            const follow_tok: u32 = 13;

            // A. Vanilla deferred snapshot + parallel rollback across accept_cnt = 0, 1, 3, 5
            for ([_]usize{ 0, 1, 3, 5 }) |acc_n| {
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
                    // Compare against W8A8 verify of 2 tokens restored to 1 so both use W8A8 inputs
                    _ = try ref.verifyDraftTokens(draft[0..2]);
                    try ref.restoreStateTo(1);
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
                try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(spec_logits, ref_logits));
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
                for ([_]usize{ 0, 1, 3, 5 }) |acc_n| {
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
                        _ = try ref.verifyDraftTokens(draft[0..2]);
                        try ref.restoreStateTo(1);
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
                    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(spec_logits, ref_logits));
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
