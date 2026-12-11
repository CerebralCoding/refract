const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const vision = refract.vision;
const qwen38 = refract.qwen38;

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

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn makeSyntheticRgbPattern(allocator: std.mem.Allocator, width: u32, height: u32) !vision.RgbaImage {
    var img = try vision.RgbaImage.initZeroed(allocator, width, height);
    errdefer img.deinit();
    const px = img.pixelsMut();
    for (0..height) |y| {
        for (0..width) |x| {
            const off = (y * @as(usize, width) + x) * 4;
            const checker: u8 = if (((x / 16) + (y / 16)) % 2 == 0) 210 else 45;
            px[off + 0] = @intCast((x * 255) / @max(@as(usize, 1), @as(usize, width - 1)));
            px[off + 1] = @intCast((y * 255) / @max(@as(usize, 1), @as(usize, height - 1)));
            px[off + 2] = checker;
            px[off + 3] = 255;
        }
    }
    return img;
}

// ============================================================================
// Q38VIS-1: Config Parsing, Smart Resize, Bilinear PosEmbed, & 2D RoPE Math
// ============================================================================

test "Q38VIS-1: Qwen3.5-0.8B & Qwen3.8-27B vision config parsing, smart-resize, pos_embed interpolation, and 2D RoPE math" {
    const allocator = testing.allocator;

    // 1. Parse Qwen3.5-0.8B nested config JSON
    const json_08b =
        \\{
        \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
        \\  "vision_start_token_id": 248053,
        \\  "vision_end_token_id": 248054,
        \\  "image_token_id": 248056,
        \\  "video_token_id": 248057,
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "vocab_size": 248320,
        \\    "hidden_size": 1024,
        \\    "intermediate_size": 3584,
        \\    "num_hidden_layers": 24,
        \\    "num_attention_heads": 8,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "attn_output_gate": true,
        \\    "rms_norm_eps": 1e-6,
        \\    "full_attention_interval": 4,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 16,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "rope_parameters": {
        \\      "mrope_interleaved": true,
        \\      "mrope_section": [11, 11, 10],
        \\      "rope_theta": 10000000,
        \\      "partial_rotary_factor": 0.25
        \\    }
        \\  },
        \\  "vision_config": {
        \\    "depth": 12,
        \\    "hidden_size": 768,
        \\    "intermediate_size": 3072,
        \\    "num_heads": 12,
        \\    "in_channels": 3,
        \\    "patch_size": 16,
        \\    "temporal_patch_size": 2,
        \\    "spatial_merge_size": 2,
        \\    "num_position_embeddings": 2304,
        \\    "out_hidden_size": 1024
        \\  }
        \\}
    ;
    var cfg_08b = try qwen38.Qwen38Config.parseJson(allocator, json_08b);
    defer cfg_08b.deinit();

    try testing.expectEqual(@as(u32, 248053), cfg_08b.vision_start_token_id);
    try testing.expectEqual(@as(u32, 248054), cfg_08b.vision_end_token_id);
    try testing.expectEqual(@as(u32, 248056), cfg_08b.image_token_id);
    try testing.expectEqual(@as(u32, 248057), cfg_08b.video_token_id);
    try testing.expectEqual([3]u32{ 11, 11, 10 }, cfg_08b.mrope_section);
    try testing.expect(cfg_08b.mrope_interleaved);
    try testing.expect(cfg_08b.vision.isEnabled());
    try cfg_08b.vision.validate();
    try testing.expectEqual(@as(usize, 12), cfg_08b.vision.depth);
    try testing.expectEqual(@as(usize, 64), cfg_08b.vision.headDim());
    try testing.expectEqual(@as(usize, 48), cfg_08b.vision.gridPerSide());
    try testing.expectEqual(@as(usize, 1536), cfg_08b.vision.patchInputDim());
    try testing.expectEqual(@as(usize, 3072), cfg_08b.vision.mergedHiddenSize());

    // 2. Parse Qwen3.8-27B nested config JSON (non-power-of-2 head_dim = 72!)
    const json_27b =
        \\{
        \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
        \\  "vision_start_token_id": 248053,
        \\  "vision_end_token_id": 248054,
        \\  "image_token_id": 248056,
        \\  "video_token_id": 248057,
        \\  "tie_word_embeddings": false,
        \\  "text_config": {
        \\    "vocab_size": 248320,
        \\    "hidden_size": 5120,
        \\    "intermediate_size": 17408,
        \\    "num_hidden_layers": 64,
        \\    "num_attention_heads": 24,
        \\    "num_key_value_heads": 4,
        \\    "head_dim": 256,
        \\    "attn_output_gate": true,
        \\    "rms_norm_eps": 1e-6,
        \\    "full_attention_interval": 4,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 48,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "rope_parameters": {
        \\      "mrope_interleaved": true,
        \\      "mrope_section": [11, 11, 10],
        \\      "rope_theta": 10000000,
        \\      "partial_rotary_factor": 0.25
        \\    }
        \\  },
        \\  "vision_config": {
        \\    "depth": 27,
        \\    "hidden_size": 1152,
        \\    "intermediate_size": 4304,
        \\    "num_heads": 16,
        \\    "in_channels": 3,
        \\    "patch_size": 16,
        \\    "temporal_patch_size": 2,
        \\    "spatial_merge_size": 2,
        \\    "num_position_embeddings": 2304,
        \\    "out_hidden_size": 5120
        \\  }
        \\}
    ;
    var cfg_27b = try qwen38.Qwen38Config.parseJson(allocator, json_27b);
    defer cfg_27b.deinit();

    try testing.expect(cfg_27b.vision.isEnabled());
    try cfg_27b.vision.validate();
    try testing.expectEqual(@as(usize, 27), cfg_27b.vision.depth);
    try testing.expectEqual(@as(usize, 72), cfg_27b.vision.headDim());
    try testing.expectEqual(@as(usize, 4608), cfg_27b.vision.mergedHiddenSize());
    try testing.expectEqual(@as(usize, 5120), cfg_27b.vision.out_hidden_size);

    // Disabled/invalid VisionMetadata check
    const disabled_v = qwen38.VisionMetadata{};
    try testing.expect(!disabled_v.isEnabled());
    try testing.expectError(error.InvalidConfig, disabled_v.validate());

    // 3. Smart-resize tests (multiples of 32, aspect ratio, min/max pixel clamping)
    const r_down = try qwen38.smartResize(2000, 3000, 32, 256 * 28 * 28, 1024 * 1024);
    try testing.expectEqual(@as(u32, 0), r_down.height % 32);
    try testing.expectEqual(@as(u32, 0), r_down.width % 32);
    try testing.expect(@as(usize, r_down.height) * @as(usize, r_down.width) <= 1024 * 1024);
    try testing.expect(r_down.width > r_down.height);

    const r_up = try qwen38.smartResize(64, 96, 32, 256 * 28 * 28, 1024 * 1024);
    try testing.expectEqual(@as(u32, 0), r_up.height % 32);
    try testing.expectEqual(@as(u32, 0), r_up.width % 32);
    try testing.expect(@as(usize, r_up.height) * @as(usize, r_up.width) >= 256 * 28 * 28);
    try testing.expect(r_up.width > r_up.height);

    const r_exact = try qwen38.smartResize(96, 128, 32, 32 * 32, 1024 * 1024);
    try testing.expectEqual(@as(u32, 96), r_exact.height);
    try testing.expectEqual(@as(u32, 128), r_exact.width);

    try testing.expectError(error.AspectRatioExceeded, qwen38.smartResize(10, 3000, 32, 1024, 1024 * 1024));

    // 4. Exact bilinear `fastPosEmbedInterpolate` check (align_corners=true + 2x2 merge order)
    const test_meta = qwen38.VisionMetadata{
        .depth = 1,
        .hidden_size = 4,
        .intermediate_size = 8,
        .num_heads = 1,
        .in_channels = 3,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16, // 4x4 grid
        .out_hidden_size = 4,
    };
    var pos_table: [16 * 4]f32 = undefined;
    for (0..4) |gr| {
        for (0..4) |gc| {
            const base = (gr * 4 + gc) * 4;
            // Linear function of (gr, gc) -> bilinear interpolation MUST be exact!
            pos_table[base + 0] = @floatFromInt(gr);
            pos_table[base + 1] = @floatFromInt(gc);
            pos_table[base + 2] = @as(f32, @floatFromInt(gr)) * 2.0 + @as(f32, @floatFromInt(gc)) * 3.0;
            pos_table[base + 3] = 1.0;
        }
    }
    var interp_out: [24 * 4]f32 = undefined; // grid_h = 4, grid_w = 6 -> 24 patches
    qwen38.fastPosEmbedInterpolate(&pos_table, test_meta, 4, 6, &interp_out);
    for (0..24) |tok| {
        const rc = qwen38.vision.decodePatchRowCol(tok, 6, 2);
        const exp_h: f32 = @as(f32, @floatFromInt(rc.r)) * 3.0 / 3.0;
        const exp_w: f32 = @as(f32, @floatFromInt(rc.c)) * 3.0 / 5.0;
        const got = interp_out[tok * 4 ..][0..4];
        try testing.expectApproxEqAbs(exp_h, got[0], 1e-5);
        try testing.expectApproxEqAbs(exp_w, got[1], 1e-5);
        try testing.expectApproxEqAbs(exp_h * 2.0 + exp_w * 3.0, got[2], 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 1.0), got[3], 1e-5);
    }

    // 5. Patch extraction normalization & T=2 temporal duplication check
    var img = try vision.RgbaImage.initZeroed(allocator, 32, 32);
    defer img.deinit();
    @memset(img.pixelsMut(), 255); // all white -> (255/255 - 0.5)/0.5 == +1.0
    var pre = try qwen38.extractPatchesDirect(allocator, img.view(), cfg_08b.vision, qwen38.vision.QWEN38_IMAGE_MEAN, qwen38.vision.QWEN38_IMAGE_STD);
    defer pre.deinit();
    try testing.expectEqual(@as(usize, 4), pre.num_patches);
    try testing.expectEqual(@as(usize, 1), pre.num_tokens);
    try testing.expectEqual(@as(usize, 1536), pre.patch_dim);
    for (pre.patches) |v| {
        try testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-6);
    }
}

// ============================================================================
// Q38VIS-2: Synthetic ViT CPU-vs-Metal Full Forward Parity (hd=64 & hd=72)
// ============================================================================

fn runSyntheticParityCase(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    photon_kernels: *const metal.PhotonKernelLib,
    vis_kernels: *const qwen38.Qwen38VisionKernelLib,
    meta: qwen38.VisionMetadata,
    seed: u64,
) !struct { f32_diff: f64, f16_cos: f64, rope_diff: f64 } {
    try meta.validate();

    // Non-square dynamic image: 96 x 128 -> 6 x 8 = 48 patches -> 3 x 4 = 12 merged tokens!
    var img = try makeSyntheticRgbPattern(allocator, 128, 96);
    defer img.deinit();

    var pre = try qwen38.preprocessImageForQwen38(allocator, img.view(), meta, .{
        .min_pixels = 32 * 32,
        .max_pixels = 1024 * 1024,
    });
    defer pre.deinit();
    try testing.expectEqual(@as(u32, 96), pre.resized_height);
    try testing.expectEqual(@as(u32, 128), pre.resized_width);
    try testing.expectEqual(@as(usize, 6), pre.grid_h);
    try testing.expectEqual(@as(usize, 8), pre.grid_w);
    try testing.expectEqual(@as(usize, 48), pre.num_patches);
    try testing.expectEqual(@as(usize, 3), pre.grid_h_merged);
    try testing.expectEqual(@as(usize, 4), pre.grid_w_merged);
    try testing.expectEqual(@as(usize, 12), pre.num_tokens);

    // Verify standalone 2D RoPE GPU kernel parity against CPU oracle
    var rope_diff: f64 = 0.0;
    {
        const n_elems = pre.num_patches * meta.hidden_size;
        const cpu_rope = try allocator.alloc(f32, n_elems);
        defer allocator.free(cpu_rope);
        var prng = std.Random.DefaultPrng.init(seed ^ 0xA5A5);
        const rand = prng.random();
        for (cpu_rope) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

        var gpu_buf = try device.allocShared(n_elems * @sizeOf(f32));
        defer gpu_buf.deinit();
        const gpu_slice = try gpu_buf.asSliceMut(f32);
        @memcpy(gpu_slice[0..n_elems], cpu_rope);

        qwen38.applyVisionRope2dCpu(
            cpu_rope,
            pre.num_patches,
            meta.num_heads,
            meta.headDim(),
            pre.grid_w,
            meta.spatial_merge_size,
            qwen38.vision.QWEN38_VIT_ROPE_THETA,
        );

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try vis_kernels.encodeRope2dInPlace(
                &enc,
                metal.BufferSlice.whole(&gpu_buf),
                pre.num_patches,
                meta.num_heads,
                meta.headDim(),
                pre.grid_w,
                meta.spatial_merge_size,
                qwen38.vision.QWEN38_VIT_ROPE_THETA,
            );
        }
        _ = try cmd.commitAndWait(null, "test_rope_2d");
        rope_diff = maxAbsDiff(cpu_rope, gpu_slice[0..n_elems]);
        try testing.expect(rope_diff <= 1e-5);
    }

    var host_w = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, meta, seed);
    defer host_w.deinit();

    var cpu_res = try qwen38.encodePatchesCpu(allocator, &host_w, &pre);
    defer cpu_res.deinit();
    try testing.expectEqual(@as(usize, 12), cpu_res.num_tokens);
    try testing.expectEqual(meta.out_hidden_size, cpu_res.out_hidden_size);
    try testing.expectEqual(@as(usize, 1), cpu_res.grid_t);
    try testing.expectEqual(@as(usize, 3), cpu_res.grid_h_merged);
    try testing.expectEqual(@as(usize, 4), cpu_res.grid_w_merged);

    // FP32 Metal weights parity (`<= 1e-4`)
    var f32_diff: f64 = 0.0;
    {
        var metal_w_f32 = try qwen38.Qwen38VisionMetalWeights.uploadFromHost(allocator, device, &host_w, .f32, .private);
        defer metal_w_f32.deinit();

        var gpu_res = try qwen38.encodePatchesMetal(allocator, device, photon_kernels, vis_kernels, &metal_w_f32, &pre);
        defer gpu_res.deinit();

        try testing.expectEqual(cpu_res.num_tokens, gpu_res.num_tokens);
        try testing.expectEqual(cpu_res.grid_h_merged, gpu_res.grid_h_merged);
        try testing.expectEqual(cpu_res.grid_w_merged, gpu_res.grid_w_merged);

        f32_diff = maxAbsDiff(cpu_res.embeddings, gpu_res.embeddings);
        try testing.expect(f32_diff <= 1e-4);

        // Also verify direct GPU buffer path + explicit weight release
        var gpu_buf_res = try qwen38.encodePatchesToMetalBuffer(device, photon_kernels, vis_kernels, &metal_w_f32, &pre, .shared);
        defer gpu_buf_res.deinit();
        const direct_slice = try gpu_buf_res.embeddings_buf.asSliceConst(f32);
        try testing.expect(maxAbsDiff(cpu_res.embeddings, direct_slice[0..cpu_res.embeddings.len]) <= 1e-4);

        const released = metal_w_f32.release();
        try testing.expect(released > 0);
        try testing.expectError(
            error.VisionTowerReleased,
            qwen38.encodePatchesMetal(allocator, device, photon_kernels, vis_kernels, &metal_w_f32, &pre),
        );
    }

    // FP16 Metal weights parity (`cos >= 0.9999`)
    var f16_cos: f64 = 0.0;
    {
        var metal_w_f16 = try qwen38.Qwen38VisionMetalWeights.uploadFromHost(allocator, device, &host_w, .f16, .private);
        defer metal_w_f16.deinit();

        var gpu_res = try qwen38.encodePatchesMetal(allocator, device, photon_kernels, vis_kernels, &metal_w_f16, &pre);
        defer gpu_res.deinit();

        f16_cos = cosineSimilarity(cpu_res.embeddings, gpu_res.embeddings);
        try testing.expect(f16_cos >= 0.9999);
    }

    return .{ .f32_diff = f32_diff, .f16_cos = f16_cos, .rope_diff = rope_diff };
}

test "Q38VIS-2: Synthetic ViT CPU-vs-Metal parity for BOTH head_dim=64 (0.8B) and head_dim=72 (27B) on 96x128 non-square image with 0 leaks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
    defer vis_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;

    // Geometry A: head_dim = 64 (Qwen3.5-0.8B geometry)
    const meta_hd64 = qwen38.VisionMetadata{
        .depth = 2,
        .hidden_size = 256,
        .intermediate_size = 512,
        .num_heads = 4, // hd = 64
        .in_channels = 3,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 256, // 16x16
        .out_hidden_size = 384,
    };
    try testing.expectEqual(@as(usize, 64), meta_hd64.headDim());
    const res_64 = try runSyntheticParityCase(allocator, &device, &photon_kernels, &vis_kernels, meta_hd64, 3808);

    // Geometry B: head_dim = 72 (Qwen3.8-27B non-power-of-2 head_dim!)
    const meta_hd72 = qwen38.VisionMetadata{
        .depth = 2,
        .hidden_size = 288,
        .intermediate_size = 576,
        .num_heads = 4, // hd = 72
        .in_channels = 3,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 256, // 16x16
        .out_hidden_size = 384,
    };
    try testing.expectEqual(@as(usize, 72), meta_hd72.headDim());
    const res_72 = try runSyntheticParityCase(allocator, &device, &photon_kernels, &vis_kernels, meta_hd72, 3827);

    std.debug.print(
        "\n[Q38VIS-2 Synthetic 96x128 (48->12 tokens) CPU-vs-Metal Parity]\n" ++
            "  hd=64 (0.8B): F32 max_abs_diff={e:.3} (<=1e-4) | F16 cos={d:.6} (>=0.9999) | RoPE2D diff={e:.3}\n" ++
            "  hd=72 (27B):  F32 max_abs_diff={e:.3} (<=1e-4) | F16 cos={d:.6} (>=0.9999) | RoPE2D diff={e:.3}\n",
        .{ res_64.f32_diff, res_64.f16_cos, res_64.rope_diff, res_72.f32_diff, res_72.f16_cos, res_72.rope_diff },
    );

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// Q38VIS-3: Live Qwen/Qwen3.5-0.8B Safetensors ViT Verification on Metal
// ============================================================================

test "Q38VIS-3: Live Qwen/Qwen3.5-0.8B safetensors ViT tensor shapes, CPU-vs-Metal parity, timing, and 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;
    const cache_rel = "zig-out/hf-cache/Qwen3.5-0.8B";

    var model_dir = std.Io.Dir.cwd().openDir(io, cache_rel, .{}) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer model_dir.close(io);

    // 1. Verify config.json + exact safetensors tensor shapes directly via ShardedSafetensors
    var cfg = try qwen38.Qwen38Config.loadFromDir(allocator, model_dir, io);
    defer cfg.deinit();
    try testing.expect(cfg.vision.isEnabled());
    try testing.expectEqual(@as(u32, 248053), cfg.vision_start_token_id);
    try testing.expectEqual(@as(u32, 248054), cfg.vision_end_token_id);
    try testing.expectEqual(@as(u32, 248056), cfg.image_token_id);
    try testing.expectEqual(@as(u32, 248057), cfg.video_token_id);
    try testing.expectEqual([3]u32{ 11, 11, 10 }, cfg.mrope_section);
    try testing.expect(cfg.mrope_interleaved);
    try testing.expectEqual(@as(usize, 12), cfg.vision.depth);
    try testing.expectEqual(@as(usize, 768), cfg.vision.hidden_size);
    try testing.expectEqual(@as(usize, 12), cfg.vision.num_heads);
    try testing.expectEqual(@as(usize, 64), cfg.vision.headDim());
    try testing.expectEqual(@as(usize, 3072), cfg.vision.intermediate_size);
    try testing.expectEqual(@as(usize, 1024), cfg.vision.out_hidden_size);
    try testing.expectEqual(@as(usize, 2304), cfg.vision.num_position_embeddings);

    var st = try model.ShardedSafetensors.openDir(allocator, model_dir, io);
    defer st.deinit();

    // Verify exact multi-dimensional tensor shapes on the real checkpoint!
    const patch_w_info = st.findTensor("model.visual.patch_embed.proj.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 768, 3, 2, 16, 16 }, patch_w_info.shape);
    const patch_b_info = st.findTensor("model.visual.patch_embed.proj.bias") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{768}, patch_b_info.shape);
    const pos_info = st.findTensor("model.visual.pos_embed.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 2304, 768 }, pos_info.shape);
    const b0_qkv_info = st.findTensor("model.visual.blocks.0.attn.qkv.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 2304, 768 }, b0_qkv_info.shape);
    const b0_proj_info = st.findTensor("model.visual.blocks.0.attn.proj.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 768, 768 }, b0_proj_info.shape);
    const b0_fc1_info = st.findTensor("model.visual.blocks.0.mlp.linear_fc1.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 3072, 768 }, b0_fc1_info.shape);
    const b0_fc2_info = st.findTensor("model.visual.blocks.0.mlp.linear_fc2.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 768, 3072 }, b0_fc2_info.shape);
    const mn_w_info = st.findTensor("model.visual.merger.norm.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{768}, mn_w_info.shape);
    const mfc1_w_info = st.findTensor("model.visual.merger.linear_fc1.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 3072, 3072 }, mfc1_w_info.shape);
    const mfc2_w_info = st.findTensor("model.visual.merger.linear_fc2.weight") orelse return error.MissingTensor;
    try testing.expectEqualSlices(usize, &.{ 1024, 3072 }, mfc2_w_info.shape);

    // Count exact `model.visual.*` tensors loaded (3 + 12*12 + 6 = 153 tensors!)
    var visual_tensor_count: usize = 0;
    var visual_param_count: u64 = 0;
    for (st.shards) |*shard| {
        for (shard.tensors()) |entry| {
            if (std.mem.startsWith(u8, entry.name, "model.visual.")) {
                visual_tensor_count += 1;
                visual_param_count += entry.num_elements;
            }
        }
    }
    try testing.expectEqual(@as(usize, 153), visual_tensor_count);
    try testing.expectEqual(cfg.vision.totalParams(), visual_param_count);

    var host_w = try qwen38.Qwen38VisionHostWeights.loadFromSharded(allocator, cfg.vision, &st);
    defer host_w.deinit();

    // 2. Decode real PNG via native Apple ImageIO (or fallback synthetic RGB pattern)
    const png_path = "zig-out/models/test_pattern_blue_checker.png";
    var pre_small = qwen38.preprocessImageFileForQwen38(allocator, png_path, cfg.vision, .{
        .min_pixels = 32 * 32,
        .max_pixels = 128 * 128,
    }) catch blk: {
        var synth = try makeSyntheticRgbPattern(allocator, 128, 128);
        defer synth.deinit();
        break :blk try qwen38.preprocessImageForQwen38(allocator, synth.view(), cfg.vision, .{
            .min_pixels = 32 * 32,
            .max_pixels = 128 * 128,
        });
    };
    defer pre_small.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
    defer vis_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        // 3. Exact CPU FP64/FP32 oracle vs Metal FP32 & FP16 parity on real weights!
        var cpu_res = try qwen38.encodePatchesCpu(allocator, &host_w, &pre_small);
        defer cpu_res.deinit();

        // Verify embeddings are finite and non-degenerate
        var mean_val: f64 = 0.0;
        var min_val: f32 = std.math.inf(f32);
        var max_val: f32 = -std.math.inf(f32);
        for (cpu_res.embeddings) |v| {
            try testing.expect(std.math.isFinite(v));
            mean_val += v;
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
        }
        mean_val /= @floatFromInt(cpu_res.embeddings.len);
        var var_val: f64 = 0.0;
        for (cpu_res.embeddings) |v| {
            const diff = @as(f64, v) - mean_val;
            var_val += diff * diff;
        }
        const std_val = @sqrt(var_val / @as(f64, @floatFromInt(cpu_res.embeddings.len)));
        try testing.expect(std_val > 0.01);
        try testing.expect(max_val - min_val > 0.1);

        var metal_w_f32 = try qwen38.Qwen38VisionMetalWeights.uploadFromHost(allocator, &device, &host_w, .f32, .private);
        defer metal_w_f32.deinit();
        var gpu_f32 = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &metal_w_f32, &pre_small);
        defer gpu_f32.deinit();
        const diff_f32 = maxAbsDiff(cpu_res.embeddings, gpu_f32.embeddings);
        const cos_f32 = cosineSimilarity(cpu_res.embeddings, gpu_f32.embeddings);
        try testing.expect(diff_f32 <= 2e-4);
        try testing.expect(cos_f32 >= 0.999999);

        var metal_w_f16 = try qwen38.Qwen38VisionMetalWeights.uploadFromHost(allocator, &device, &host_w, .f16, .private);
        defer metal_w_f16.deinit();
        var gpu_f16 = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &metal_w_f16, &pre_small);
        defer gpu_f16.deinit();
        const cos_f16 = cosineSimilarity(cpu_res.embeddings, gpu_f16.embeddings);
        try testing.expect(cos_f16 >= 0.9999);

        // 4. Realistic 384x384 (576 patches -> 144 merged tokens) GPU encode latency benchmark (warmed)
        var pre_384 = qwen38.preprocessImageFileForQwen38(allocator, png_path, cfg.vision, .{
            .min_pixels = 384 * 384,
            .max_pixels = 384 * 384,
        }) catch blk: {
            var synth = try makeSyntheticRgbPattern(allocator, 384, 384);
            defer synth.deinit();
            break :blk try qwen38.preprocessImageForQwen38(allocator, synth.view(), cfg.vision, .{
                .min_pixels = 384 * 384,
                .max_pixels = 384 * 384,
            });
        };
        defer pre_384.deinit();

        // Warmup + timed F16 & F32 encodes
        {
            var w_tmp = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &metal_w_f16, &pre_384);
            w_tmp.deinit();
        }
        const t0_f16 = std.Io.Clock.awake.now(io);
        var bench_f16 = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &metal_w_f16, &pre_384);
        const t1_f16 = std.Io.Clock.awake.now(io);
        defer bench_f16.deinit();
        const f16_wall_ms = @as(f64, @floatFromInt(t0_f16.durationTo(t1_f16).nanoseconds)) * 1e-6;
        const f16_gpu_ms = @as(f64, @floatFromInt(bench_f16.encode_gpu_ns)) * 1e-6;

        const t0_f32 = std.Io.Clock.awake.now(io);
        var bench_f32 = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &metal_w_f32, &pre_384);
        const t1_f32 = std.Io.Clock.awake.now(io);
        defer bench_f32.deinit();
        const f32_wall_ms = @as(f64, @floatFromInt(t0_f32.durationTo(t1_f32).nanoseconds)) * 1e-6;
        const f32_gpu_ms = @as(f64, @floatFromInt(bench_f32.encode_gpu_ns)) * 1e-6;

        std.debug.print(
            "\n[Q38VIS-3 LIVE Qwen/Qwen3.5-0.8B Vision Tower on Apple Silicon Metal]\n" ++
                "  Safetensors: {d} visual tensors, {d} params (exact match to VisionMetadata.totalParams())\n" ++
                "  {d}x{d} ({d}->{d} tokens): F32 max_abs_diff={e:.3} cos={d:.7} | F16 cos={d:.6} | std={d:.4}\n" ++
                "  384x384 ({d}->{d} tokens): F32 {d:.2} ms wall ({d:.2} ms GPU) | F16 {d:.2} ms wall ({d:.2} ms GPU) | F16 weights={d:.1} MiB\n",
            .{
                visual_tensor_count,
                visual_param_count,
                pre_small.resized_width,
                pre_small.resized_height,
                pre_small.num_patches,
                pre_small.num_tokens,
                diff_f32,
                cos_f32,
                cos_f16,
                std_val,
                pre_384.num_patches,
                pre_384.num_tokens,
                f32_wall_ms,
                f32_gpu_ms,
                f16_wall_ms,
                f16_gpu_ms,
                @as(f64, @floatFromInt(metal_w_f16.totalWeightBytes())) / (1024.0 * 1024.0),
            },
        );
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
