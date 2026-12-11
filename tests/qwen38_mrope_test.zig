const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const qwen38 = refract.qwen38;
const gdn_cpu = qwen38.gdn_cpu;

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

// ============================================================================
// Q38VIS-4A: Interleaved 3D M-RoPE CPU-vs-Metal Parity + 1D Collapse + YaRN
// ============================================================================

test "Q38VIS-4A: interleaved 3D M-RoPE [11,11,10] CPU-vs-Metal parity, bit-exact 1D collapse, and YaRN 4x" {
    const allocator = testing.allocator;

    const hd: usize = 256;
    const rdim: usize = 64;
    const half: usize = rdim / 2;
    const section = [3]u32{ 11, 11, 10 };

    // 1. Verify exact interleaved axis counts and indices for [11, 11, 10] (half = 32)
    var cnt_t: usize = 0;
    var cnt_h: usize = 0;
    var cnt_w: usize = 0;
    for (0..half) |i| {
        const sel = gdn_cpu.selectMropePos(i, half, .{ 100, 200, 300 }, section, true);
        if (sel == 100) {
            cnt_t += 1;
            try testing.expectEqual(@as(usize, 0), i % 3);
        } else if (sel == 200) {
            cnt_h += 1;
            try testing.expectEqual(@as(usize, 1), i % 3);
            try testing.expect(i < 33);
        } else if (sel == 300) {
            cnt_w += 1;
            try testing.expectEqual(@as(usize, 2), i % 3);
            try testing.expect(i < 30);
        } else {
            unreachable;
        }
    }
    try testing.expectEqual(@as(usize, 11), cnt_t);
    try testing.expectEqual(@as(usize, 11), cnt_h);
    try testing.expectEqual(@as(usize, 10), cnt_w);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const seq_len: usize = 8;
        const n_heads: usize = 4;
        const total_elems = seq_len * n_heads * hd;
        const rope_theta: f32 = 10_000_000.0;

        var prng = std.Random.DefaultPrng.init(0x38_04A1);
        const rand = prng.random();

        const orig = try allocator.alloc(f32, total_elems);
        defer allocator.free(orig);
        for (orig) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 1.5;

        const cpu_mrope = try allocator.alloc(f32, total_elems);
        defer allocator.free(cpu_mrope);
        const cpu_1d = try allocator.alloc(f32, total_elems);
        defer allocator.free(cpu_1d);

        var gpu_mrope_buf = try device.allocShared(total_elems * @sizeOf(f32));
        defer gpu_mrope_buf.deinit();
        var gpu_1d_buf = try device.allocShared(total_elems * @sizeOf(f32));
        defer gpu_1d_buf.deinit();
        var pos_buf = try device.allocShared(seq_len * 3 * @sizeOf(u32));
        defer pos_buf.deinit();

        // 2. Distinct 3D (T, H, W) positions: interleaved, contiguous, and 1D-section fallback,
        //    tested at BOTH yarn_factor = 1.0 AND yarn_factor = 4.0 (high positions > 256K!).
        const distinct_pos = [seq_len * 3]u32{
            0,  0,  0,
            1,  1,  1,
            2,  2,  2,
            2,  3,  5,
            2,  4,  7,
            5,  12, 19,
            17, 23, 31,
            42, 42, 42,
        };
        const distinct_pos_yarn = [seq_len * 3]u32{
            0,       0,       0,
            1000,    1003,    1007,
            65536,   65540,   65555,
            131072,  131080,  131099,
            262144,  262150,  262170,
            300000,  300011,  300029,
            524288,  524300,  524315,
            1000000, 1000005, 1000012,
        };

        const cases = [_]struct {
            sec: [3]u32,
            interleaved: bool,
            yarn_factor: f32,
            pos_add: usize,
            positions: *const [seq_len * 3]u32,
        }{
            .{ .sec = section, .interleaved = true, .yarn_factor = 1.0, .pos_add = 0, .positions = &distinct_pos },
            .{ .sec = section, .interleaved = false, .yarn_factor = 1.0, .pos_add = 0, .positions = &distinct_pos },
            .{ .sec = .{ 0, 0, 0 }, .interleaved = true, .yarn_factor = 1.0, .pos_add = 5, .positions = &distinct_pos },
            .{ .sec = section, .interleaved = true, .yarn_factor = 4.0, .pos_add = 0, .positions = &distinct_pos_yarn },
        };

        var worst_distinct_diff: f64 = 0.0;
        var worst_yarn_diff: f64 = 0.0;

        for (cases) |tc| {
            @memcpy(cpu_mrope, orig);
            @memcpy((try gpu_mrope_buf.asSliceMut(f32))[0..total_elems], orig);
            @memcpy((try pos_buf.asSliceMut(u32))[0 .. seq_len * 3], tc.positions);

            for (0..seq_len) |s| {
                const tok_off = s * n_heads * hd;
                const pos_thw = [3]usize{
                    tc.pos_add + @as(usize, tc.positions[s * 3 + 0]),
                    tc.pos_add + @as(usize, tc.positions[s * 3 + 1]),
                    tc.pos_add + @as(usize, tc.positions[s * 3 + 2]),
                };
                gdn_cpu.applyPartialMropeYarnInPlace(
                    cpu_mrope[tok_off .. tok_off + n_heads * hd],
                    n_heads,
                    hd,
                    rdim,
                    pos_thw,
                    rope_theta,
                    tc.yarn_factor,
                    262144,
                    32.0,
                    1.0,
                    tc.sec,
                    tc.interleaved,
                );
            }

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try qwen38_kernels.encodeRopePartialMrope(
                    &enc,
                    metal.BufferSlice.whole(&gpu_mrope_buf),
                    metal.BufferSlice.whole(&pos_buf),
                    seq_len,
                    n_heads,
                    hd,
                    rdim,
                    tc.pos_add,
                    rope_theta,
                    tc.yarn_factor,
                    262144,
                    32.0,
                    1.0,
                    tc.sec,
                    tc.interleaved,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "test_mrope_parity");
            }

            const gpu_out = (try gpu_mrope_buf.asSliceConst(f32))[0..total_elems];
            const diff = maxAbsDiff(cpu_mrope, gpu_out);
            if (tc.yarn_factor > 1.0) {
                worst_yarn_diff = @max(worst_yarn_diff, diff);
            } else {
                worst_distinct_diff = @max(worst_distinct_diff, diff);
            }
            try testing.expect(diff <= 1e-5);

            // Verify non-rotary dimensions [rotary_dim .. head_dim) are strictly untouched!
            for (0..seq_len) |s| {
                for (0..n_heads) |h| {
                    const base = (s * n_heads + h) * hd;
                    for (rdim..hd) |d| {
                        try testing.expectEqual(orig[base + d], cpu_mrope[base + d]);
                        try testing.expectEqual(orig[base + d], gpu_out[base + d]);
                    }
                }
            }
        }

        // 3. Bit-exact 1D RoPE collapse when T == H == W (both yarn_factor = 1.0 and yarn_factor = 4.0)
        const collapse_cases = [_]struct { yf: f32, base_pos: usize }{
            .{ .yf = 1.0, .base_pos = 128 },
            .{ .yf = 4.0, .base_pos = 300_000 },
        };
        var worst_collapse_cpu_gpu: f64 = 0.0;

        for (collapse_cases) |cc| {
            const yf = cc.yf;
            const base_1d_pos = cc.base_pos;
            var diag_pos: [seq_len * 3]u32 = undefined;
            for (0..seq_len) |s| {
                const p: u32 = @intCast(base_1d_pos + s);
                diag_pos[s * 3 + 0] = p;
                diag_pos[s * 3 + 1] = p;
                diag_pos[s * 3 + 2] = p;
            }
            @memcpy((try pos_buf.asSliceMut(u32))[0 .. seq_len * 3], &diag_pos);

            @memcpy(cpu_mrope, orig);
            @memcpy(cpu_1d, orig);
            @memcpy((try gpu_mrope_buf.asSliceMut(f32))[0..total_elems], orig);
            @memcpy((try gpu_1d_buf.asSliceMut(f32))[0..total_elems], orig);

            for (0..seq_len) |s| {
                const tok_off = s * n_heads * hd;
                const p = base_1d_pos + s;
                gdn_cpu.applyPartialRopeYarnInPlace(
                    cpu_1d[tok_off .. tok_off + n_heads * hd],
                    n_heads,
                    hd,
                    rdim,
                    p,
                    rope_theta,
                    yf,
                    262144,
                    32.0,
                    1.0,
                );
                gdn_cpu.applyPartialMropeYarnInPlace(
                    cpu_mrope[tok_off .. tok_off + n_heads * hd],
                    n_heads,
                    hd,
                    rdim,
                    .{ p, p, p },
                    rope_theta,
                    yf,
                    262144,
                    32.0,
                    1.0,
                    section,
                    true,
                );
            }
            // CPU 3D M-RoPE vs CPU 1D RoPE: strictly bit-exact (0.0)!
            try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(cpu_1d, cpu_mrope));

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                try qwen38_kernels.encodePartialRopeYarnInPlace(
                    &enc,
                    metal.BufferSlice.whole(&gpu_1d_buf),
                    seq_len,
                    n_heads,
                    hd,
                    rdim,
                    base_1d_pos,
                    rope_theta,
                    yf,
                    262144,
                    32.0,
                    1.0,
                );
                try qwen38_kernels.encodeRopePartialMrope(
                    &enc,
                    metal.BufferSlice.whole(&gpu_mrope_buf),
                    metal.BufferSlice.whole(&pos_buf),
                    seq_len,
                    n_heads,
                    hd,
                    rdim,
                    0,
                    rope_theta,
                    yf,
                    262144,
                    32.0,
                    1.0,
                    section,
                    true,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "test_mrope_1d_collapse");
            }

            const gpu_1d_out = (try gpu_1d_buf.asSliceConst(f32))[0..total_elems];
            const gpu_mrope_out = (try gpu_mrope_buf.asSliceConst(f32))[0..total_elems];
            // GPU 3D M-RoPE vs GPU 1D RoPE: strictly bit-exact (0.0)!
            try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(gpu_1d_out, gpu_mrope_out));
            // GPU 3D M-RoPE vs CPU FP64: <= 1e-5!
            const c_diff = maxAbsDiff(cpu_mrope, gpu_mrope_out);
            worst_collapse_cpu_gpu = @max(worst_collapse_cpu_gpu, c_diff);
            try testing.expect(c_diff <= 1e-5);
        }

        std.debug.print(
            "\n[Q38VIS-4A M-RoPE [11,11,10] hd=256 rdim=64] distinct_3d={e:.3} | yarn4x_1M={e:.3} | 1d_collapse_gpu=0.0 | collapse_cpu_gpu={e:.3}\n",
            .{ worst_distinct_diff, worst_yarn_diff, worst_collapse_cpu_gpu },
        );
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// Q38VIS-4B: expandMultimodalTokens Exact 3D Position & Offset Verification
// ============================================================================

test "Q38VIS-4B: expandMultimodalTokens exact 3D (T,H,W) tuples, next_mrope_pos, and mrope_pos_offset" {
    const allocator = testing.allocator;

    const vis_start: u32 = 50;
    const vis_end: u32 = 51;
    const img_tok: u32 = 52;

    const dummy_emb_a: [6 * 8]f32 = @splat(0.0);
    const dummy_emb_b: [6 * 8]f32 = @splat(0.0);
    const images = [_]gdn_cpu.MultimodalImageSpan{
        .{ .embeddings = &dummy_emb_a, .grid_t = 1, .grid_h_merged = 2, .grid_w_merged = 3 },
        .{ .embeddings = &dummy_emb_b, .grid_t = 1, .grid_h_merged = 3, .grid_w_merged = 2 },
    };

    const prompt = [_]u32{ 10, 11, vis_start, img_tok, vis_end, 12, vis_start, img_tok, vis_end, 13, 14 };
    var expanded = try gdn_cpu.expandMultimodalTokens(allocator, &prompt, img_tok, &images);
    defer expanded.deinit();

    try testing.expectEqual(@as(usize, 21), expanded.tokens.len);
    try testing.expectEqual(@as(usize, 21 * 3), expanded.pos_thw.len);
    try testing.expectEqual(@as(usize, 2), expanded.image_spans.len);
    try testing.expectEqual(@as(usize, 15), expanded.next_mrope_pos);
    try testing.expectEqual(@as(i64, -6), expanded.mropePositionDelta());

    try testing.expectEqual(gdn_cpu.ImageTokenSpan{ .start_token = 3, .num_tokens = 6, .image_index = 0 }, expanded.image_spans[0]);
    try testing.expectEqual(gdn_cpu.ImageTokenSpan{ .start_token = 12, .num_tokens = 6, .image_index = 1 }, expanded.image_spans[1]);

    const expected_pos = [21][3]u32{
        .{ 0, 0, 0 }, // 10
        .{ 1, 1, 1 }, // 11
        .{ 2, 2, 2 }, // <|vision_start|>
        // Image 0 (1 x 2 x 3) starting at cur_pos = 3 -> advances cur_pos by max(1,2,3)=3 to 6
        .{ 3, 3, 3 },
        .{ 3, 3, 4 },
        .{ 3, 3, 5 },
        .{ 3, 4, 3 },
        .{ 3, 4, 4 },
        .{ 3, 4, 5 },
        .{ 6, 6, 6 }, // <|vision_end|>
        .{ 7, 7, 7 }, // 12
        .{ 8, 8, 8 }, // <|vision_start|>
        // Image 1 (1 x 3 x 2) starting at cur_pos = 9 -> advances cur_pos by max(1,3,2)=3 to 12
        .{ 9, 9, 9 },
        .{ 9, 9, 10 },
        .{ 9, 10, 9 },
        .{ 9, 10, 10 },
        .{ 9, 11, 9 },
        .{ 9, 11, 10 },
        .{ 12, 12, 12 }, // <|vision_end|>
        .{ 13, 13, 13 }, // 13
        .{ 14, 14, 14 }, // 14
    };

    for (expected_pos, 0..) |exp, idx| {
        try testing.expectEqual(exp[0], expanded.pos_thw[idx * 3 + 0]);
        try testing.expectEqual(exp[1], expanded.pos_thw[idx * 3 + 1]);
        try testing.expectEqual(exp[2], expanded.pos_thw[idx * 3 + 2]);
    }

    // Multi-temporal span (grid_t = 2, grid_h_merged = 2, grid_w_merged = 3 -> 12 tokens, advances by 3)
    const vid_emb: [12 * 8]f32 = @splat(0.0);
    const vid_imgs = [_]gdn_cpu.MultimodalImageSpan{
        .{ .embeddings = &vid_emb, .grid_t = 2, .grid_h_merged = 2, .grid_w_merged = 3 },
    };
    const vid_prompt = [_]u32{ vis_start, img_tok, vis_end };
    var vid_exp = try gdn_cpu.expandMultimodalTokens(allocator, &vid_prompt, img_tok, &vid_imgs);
    defer vid_exp.deinit();
    try testing.expectEqual(@as(usize, 14), vid_exp.tokens.len);
    try testing.expectEqual(@as(usize, 5), vid_exp.next_mrope_pos);
    try testing.expectEqual(@as(i64, -9), vid_exp.mropePositionDelta());
    // Token 1 (t=0, r=0, c=0) -> (1, 1, 1); Token 7 (t=1, r=0, c=0) -> (2, 1, 1); Token 13 (vis_end) -> (4, 4, 4)
    try testing.expectEqualSlices(u32, &.{ 1, 1, 1 }, vid_exp.pos_thw[1 * 3 .. 2 * 3]);
    try testing.expectEqualSlices(u32, &.{ 2, 1, 1 }, vid_exp.pos_thw[7 * 3 .. 8 * 3]);
    try testing.expectEqualSlices(u32, &.{ 4, 4, 4 }, vid_exp.pos_thw[13 * 3 .. 14 * 3]);

    // Text-only (0 images -> delta == 0)
    const text_only = [_]u32{ 1, 2, 3, 4 };
    var text_exp = try gdn_cpu.expandMultimodalTokens(allocator, &text_only, img_tok, &.{});
    defer text_exp.deinit();
    try testing.expectEqual(@as(usize, 4), text_exp.tokens.len);
    try testing.expectEqual(@as(usize, 4), text_exp.next_mrope_pos);
    try testing.expectEqual(@as(i64, 0), text_exp.mropePositionDelta());

    // Error handling: mismatched image placeholder count & invalid zero grid
    try testing.expectError(error.ImageCountMismatch, gdn_cpu.expandMultimodalTokens(allocator, &prompt, img_tok, images[0..1]));
    const bad_grid = [_]gdn_cpu.MultimodalImageSpan{
        .{ .embeddings = &.{}, .grid_t = 1, .grid_h_merged = 0, .grid_w_merged = 2 },
    };
    try testing.expectError(error.InvalidImageGrid, gdn_cpu.expandMultimodalTokens(allocator, &vid_prompt, img_tok, &bad_grid));
}

// ============================================================================
// Q38VIS-4C: End-to-End Multimodal Prefill + Decode + Speculative Verify/Rollback
//            CPU-vs-Metal Parity on Vanilla & Hybrid PHOTON (Chunk Boundary Crossing!)
// ============================================================================

test "Q38VIS-4C: end-to-end multimodal prefill, decode, and verifyDraftTokens rollback CPU-vs-Metal parity (Vanilla + Hybrid PHOTON)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        // Synthetic Qwen3.8 config exercising exact production rotary & M-RoPE geometry:
        // 4L (3 GDN + 1 full_attention), head_dim = 256, partial_rotary_factor = 0.25 (rotary_dim = 64, half = 32),
        // mrope_section = [11, 11, 10], mrope_interleaved = true, attn_output_gate = true.
        const layer_types = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 4);
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 64,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 512,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 6,
            .linear_key_head_dim = 32,
            .linear_value_head_dim = 32,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .layer_types = layer_types,
            .vision_start_token_id = 58,
            .vision_end_token_id = 59,
            .image_token_id = 60,
            .mrope_section = .{ 11, 11, 10 },
            .mrope_interleaved = true,
        };

        var host_w = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 2026_3840);
        defer host_w.deinit();

        var metal_w = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host_w, .f32, .private);
        defer metal_w.deinit();

        // Build two realistic non-square images whose spans cross BOTH chunk=8 and chunk=16 boundaries,
        // including an entire chunk completely inside image 0 (grid 4x5 = 20 tokens, plus grid 6x4 = 24 tokens)!
        var prng = std.Random.DefaultPrng.init(0x38_04C2);
        const rand = prng.random();
        const d = cfg.hidden_size;

        const img0_tokens: usize = 4 * 5; // 20 tokens
        const img1_tokens: usize = 6 * 4; // 24 tokens
        const img0_emb = try allocator.alloc(f32, img0_tokens * d);
        defer allocator.free(img0_emb);
        const img1_emb = try allocator.alloc(f32, img1_tokens * d);
        defer allocator.free(img1_emb);
        for (img0_emb) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.4;
        for (img1_emb) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.4;

        const images = [_]gdn_cpu.MultimodalImageSpan{
            .{ .embeddings = img0_emb, .grid_t = 1, .grid_h_merged = 4, .grid_w_merged = 5 },
            .{ .embeddings = img1_emb, .grid_t = 1, .grid_h_merged = 6, .grid_w_merged = 4 },
        };

        // 4 leading text + vis_start + img0(20) + vis_end + 3 text + vis_start + img1(24) + vis_end + 4 trailing = 59 tokens!
        // With chunk=16:
        //   chunk 0 [0..16):  5 text + 11 of img0 (crosses into img0!)
        //   chunk 1 [16..32): 9 of img0 + 5 text + 2 of img1 (crosses out of img0 AND into img1!)
        //   chunk 2 [32..48): 16 of img1 (100% pure-image chunk!)
        //   chunk 3 [48..59): 6 of img1 + 5 text (crosses out of img1!)
        const raw_prompt = [_]u32{
            3,  17, 42, 8,                         cfg.vision_start_token_id, cfg.image_token_id,      cfg.vision_end_token_id,
            11, 29, 4,  cfg.vision_start_token_id, cfg.image_token_id,        cfg.vision_end_token_id, 19,
            7,  33, 50,
        };

        var expanded = try gdn_cpu.expandMultimodalTokens(allocator, &raw_prompt, cfg.image_token_id, &images);
        defer expanded.deinit();
        try testing.expectEqual(@as(usize, 59), expanded.tokens.len);
        // next_mrope_pos = 5 + 5(img0) + 5 + 6(img1) + 5 = 26 -> offset = 26 - 59 = -33
        try testing.expectEqual(@as(usize, 26), expanded.next_mrope_pos);
        try testing.expectEqual(@as(i64, -33), expanded.mropePositionDelta());

        var vanilla_worst: f64 = 0.0;
        var hybrid_exact_worst: f64 = 0.0;
        var hybrid_coarse_worst: f64 = 0.0;

        // ----------------------------------------------------------------
        // A. Vanilla Qwen38MetalSession vs Qwen38CpuSession (WY=false & WY=true)
        //    Includes chunk boundaries crossing image spans, DFlash-2 tap layers,
        //    multi-step decode, verifyDraftTokens + restoreStateTo rollback, and reset()!
        // ----------------------------------------------------------------
        inline for ([2]bool{ false, true }) |use_wy| {
            var cpu_sess = try qwen38.Qwen38CpuSession.init(allocator, &host_w, 128);
            defer cpu_sess.deinit();

            var gpu_sess = try qwen38.Qwen38MetalSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &metal_w,
                .{ .max_seq = 128, .max_prefill_chunk = 16, .kv_precision = .f32, .use_wy_prefill = use_wy, .max_verify_tokens = 6 },
            );
            defer gpu_sess.deinit();

            // Enable DFlash-2 style hidden taps across multimodal prefill
            try gpu_sess.setHiddenTapLayers(&.{ 1, 3 });

            const cpu_pref = try cpu_sess.prefillMultimodal(&expanded, &images);
            const gpu_pref = try gpu_sess.prefillMultimodal(&expanded, &images);

            try testing.expectEqual(cpu_sess.pos, gpu_sess.pos);
            try testing.expectEqual(cpu_sess.mrope_pos_offset, gpu_sess.mrope_pos_offset);
            try testing.expectEqual(@as(i64, -33), gpu_sess.mrope_pos_offset);
            try testing.expect(gpu_sess.tappedHiddenRange(11) != null); // last chunk had 11 tokens

            const pref_diff = maxAbsDiff(cpu_pref, gpu_pref);
            vanilla_worst = @max(vanilla_worst, pref_diff);
            try testing.expect(pref_diff <= 1e-4);
            var next_tok = qwen38.argmaxF32(cpu_pref);
            try testing.expectEqual(next_tok, qwen38.argmaxF32(gpu_pref));

            // 4 single-token decode steps after multimodal prefill (uses mrope_pos_offset = -33!)
            for (0..4) |_| {
                const c_logits = try cpu_sess.decodeStep(next_tok);
                const g_logits = try gpu_sess.decodeStep(next_tok);
                const step_diff = maxAbsDiff(c_logits, g_logits);
                vanilla_worst = @max(vanilla_worst, step_diff);
                try testing.expect(step_diff <= 1e-4);
                const c_tok = qwen38.argmaxF32(c_logits);
                const g_tok = qwen38.argmaxF32(g_logits);
                try testing.expectEqual(c_tok, g_tok);
                next_tok = c_tok;
            }

            // Speculative verifyDraftTokens (M=5) + rollback to accepted_count = 2 + continue decoding!
            const draft_batch = [_]u32{ next_tok, 12, 23, 34, 45 };
            const v_logits = try gpu_sess.verifyDraftTokens(&draft_batch);
            const vocab = cfg.vocab_size;

            // Step CPU through the 2 accepted tokens and verify batch logits[0..2] match CPU!
            for (0..2) |k| {
                const c_logits = try cpu_sess.decodeStep(draft_batch[k]);
                const g_row = v_logits[k * vocab .. (k + 1) * vocab];
                const d_v = maxAbsDiff(c_logits, g_row);
                vanilla_worst = @max(vanilla_worst, d_v);
                try testing.expect(d_v <= 1e-4);
                try testing.expectEqual(qwen38.argmaxF32(c_logits), qwen38.argmaxF32(g_row));
            }
            try gpu_sess.restoreStateTo(2);
            try testing.expectEqual(cpu_sess.pos, gpu_sess.pos);
            try testing.expectEqual(@as(i64, -33), gpu_sess.mrope_pos_offset);

            // Continue 4 more decode steps post-rollback to prove GDN + KV + mrope_pos_offset stayed bit-exact!
            var post_tok = qwen38.argmaxF32(v_logits[vocab .. 2 * vocab]);
            for (0..4) |_| {
                const c_logits = try cpu_sess.decodeStep(post_tok);
                const g_logits = try gpu_sess.decodeStep(post_tok);
                const d_p = maxAbsDiff(c_logits, g_logits);
                vanilla_worst = @max(vanilla_worst, d_p);
                try testing.expect(d_p <= 1e-4);
                const c_tok = qwen38.argmaxF32(c_logits);
                const g_tok = qwen38.argmaxF32(g_logits);
                try testing.expectEqual(c_tok, g_tok);
                post_tok = c_tok;
            }

            // Reset clears mrope_pos_offset back to 0 and text-only prefill matches text-only prefillMultimodal!
            cpu_sess.reset();
            gpu_sess.reset();
            try testing.expectEqual(@as(i64, 0), gpu_sess.mrope_pos_offset);
            const text_prompt = [_]u32{ 5, 9, 14, 22, 31, 40 };
            var text_exp = try gdn_cpu.expandMultimodalTokens(allocator, &text_prompt, cfg.image_token_id, &.{});
            defer text_exp.deinit();

            const c_text = try cpu_sess.prefill(&text_prompt);
            const g_text_mm = try gpu_sess.prefillMultimodal(&text_exp, &.{});
            try testing.expect(maxAbsDiff(c_text, g_text_mm) <= 1e-4);
            try testing.expectEqual(qwen38.argmaxF32(c_text), qwen38.argmaxF32(g_text_mm));
        }

        // ----------------------------------------------------------------
        // B. Hybrid PHOTON Qwen38HybridPhotonSession vs Qwen38HybridPhotonCpu
        //    Tested for BOTH `.exact` block-sparse recall AND `.coarse` SWA mode!
        //    Includes chunk boundary crossing inside image spans + decode + verify + rollback!
        // ----------------------------------------------------------------
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, d, .{
            .swa_window = 16,
            .coarse_chunk_size = 8,
            .prefix_len = 2,
        }, 0x38_04C9);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        inline for ([2]qwen38.RecallMode{ .exact, .coarse }) |mode| {
            const hcfg = qwen38.Qwen38HybridPhotonConfig{
                .swa_window = 16,
                .coarse_chunk_size = 8,
                .prefix_len = 2,
                .recall_mode = mode,
                .recall_block_size = 16,
                .recall_local_blocks = 2,
                .recall_top_k = 4,
                .fine_kv_format = .f32,
            };

            var h_cpu = try qwen38.Qwen38HybridPhotonCpu.init(allocator, &host_w, &coarse_host, hcfg);
            defer h_cpu.deinit();

            var h_gpu = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &metal_w,
                &coarse_metal,
                hcfg,
                128,
                6,
                16,
            );
            defer h_gpu.deinit();

            try h_gpu.setHiddenTapLayers(&.{ 1, 3 });

            const c_pref = try h_cpu.prefillMultimodal(&expanded, &images);
            const g_pref = try h_gpu.prefillMultimodal(&expanded, &images);

            try testing.expectEqual(h_cpu.pos, h_gpu.pos);
            try testing.expectEqual(h_cpu.mrope_pos_offset, h_gpu.mrope_pos_offset);
            try testing.expectEqual(@as(i64, -33), h_gpu.mrope_pos_offset);
            try testing.expect(h_gpu.tappedHiddenRange(11) != null);

            const pref_diff = maxAbsDiff(c_pref, g_pref);
            if (mode == .exact) hybrid_exact_worst = @max(hybrid_exact_worst, pref_diff) else hybrid_coarse_worst = @max(hybrid_coarse_worst, pref_diff);
            try testing.expect(pref_diff <= 1e-4);
            var next_tok = qwen38.argmaxF32(c_pref);
            try testing.expectEqual(next_tok, qwen38.argmaxF32(g_pref));

            for (0..4) |_| {
                const c_logits = try h_cpu.decodeStep(next_tok);
                const g_logits = try h_gpu.decodeStep(next_tok);
                const sd = maxAbsDiff(c_logits, g_logits);
                if (mode == .exact) hybrid_exact_worst = @max(hybrid_exact_worst, sd) else hybrid_coarse_worst = @max(hybrid_coarse_worst, sd);
                try testing.expect(sd <= 1e-4);
                const c_tok = qwen38.argmaxF32(c_logits);
                const g_tok = qwen38.argmaxF32(g_logits);
                try testing.expectEqual(c_tok, g_tok);
                next_tok = c_tok;
            }

            // Speculative verifyDraftTokens (M=5) + rollback to accepted_count = 3 + continue!
            const draft_batch = [_]u32{ next_tok, 6, 15, 24, 35 };
            const v_logits = try h_gpu.verifyDraftTokens(&draft_batch);
            const vocab = cfg.vocab_size;

            for (0..3) |k| {
                const c_logits = try h_cpu.decodeStep(draft_batch[k]);
                const g_row = v_logits[k * vocab .. (k + 1) * vocab];
                const vd = maxAbsDiff(c_logits, g_row);
                if (mode == .exact) hybrid_exact_worst = @max(hybrid_exact_worst, vd) else hybrid_coarse_worst = @max(hybrid_coarse_worst, vd);
                try testing.expect(vd <= 1e-4);
                try testing.expectEqual(qwen38.argmaxF32(c_logits), qwen38.argmaxF32(g_row));
            }
            try h_gpu.restoreStateTo(3);
            try testing.expectEqual(h_cpu.pos, h_gpu.pos);
            try testing.expectEqual(@as(i64, -33), h_gpu.mrope_pos_offset);

            var post_tok = qwen38.argmaxF32(v_logits[2 * vocab .. 3 * vocab]);
            for (0..4) |_| {
                const c_logits = try h_cpu.decodeStep(post_tok);
                const g_logits = try h_gpu.decodeStep(post_tok);
                const pd = maxAbsDiff(c_logits, g_logits);
                if (mode == .exact) hybrid_exact_worst = @max(hybrid_exact_worst, pd) else hybrid_coarse_worst = @max(hybrid_coarse_worst, pd);
                try testing.expect(pd <= 1e-4);
                const c_tok = qwen38.argmaxF32(c_logits);
                const g_tok = qwen38.argmaxF32(g_logits);
                try testing.expectEqual(c_tok, g_tok);
                post_tok = c_tok;
            }

            // Verify reset() clears mrope_pos_offset cleanly
            h_cpu.reset();
            try h_gpu.reset();
            try testing.expectEqual(@as(i64, 0), h_gpu.mrope_pos_offset);
        }

        std.debug.print(
            "\n[Q38VIS-4C Multimodal E2E + Verify/Rollback] vanilla_worst={e:.3} | hybrid_exact_worst={e:.3} | hybrid_coarse_worst={e:.3}\n",
            .{ vanilla_worst, hybrid_exact_worst, hybrid_coarse_worst },
        );
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
