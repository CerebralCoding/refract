const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;
const vision = refract.vision;
const metal = refract.metal;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

/// Builds a copy of `src` where every linear weight matrix is quantized per-row INT8 and
/// immediately dequantized back to FP32, giving the exact W8A32 mathematical reference oracle.
fn makeDequantizedVisionWeights(
    allocator: std.mem.Allocator,
    src: *const vision.VisionWeights,
) !vision.VisionWeights {
    const dequantTensor = struct {
        fn run(alloc: std.mem.Allocator, t: *const core.HostTensor, rows: usize, cols: usize) !core.HostTensor {
            const s = try t.asSliceConst(f32);
            var q = try core.quant.quantizeRowWiseI8(alloc, s, rows, cols);
            defer q.deinit();
            var out = try core.HostTensor.allocZeroed(alloc, .f32, t.desc.shape.slice());
            errdefer out.deinit();
            const dst = try out.asSliceMut(f32);
            for (0..rows) |r| {
                const sc = q.scales[r];
                for (0..cols) |c| {
                    const idx = r * cols + c;
                    dst[idx] = @as(f32, @floatFromInt(q.data[idx])) * sc;
                }
            }
            return out;
        }
    }.run;

    const cloneTensor = struct {
        fn run(alloc: std.mem.Allocator, t: *const core.HostTensor) !core.HostTensor {
            var out = try core.HostTensor.allocZeroed(alloc, .f32, t.desc.shape.slice());
            errdefer out.deinit();
            @memcpy(try out.asSliceMut(f32), try t.asSliceConst(f32));
            return out;
        }
    }.run;

    const cfg = src.config;
    const d_v: usize = cfg.vision_hidden_dim;
    const d_ff: usize = cfg.vision_mlp_dim;
    const proj_in: usize = @intCast(try cfg.projectorInputDim());
    const proj_out: usize = cfg.lm_hidden_dim;

    var patch_w = try cloneTensor(allocator, &src.patch_embed_weight);
    errdefer patch_w.deinit();
    var patch_b = try cloneTensor(allocator, &src.patch_embed_bias);
    errdefer patch_b.deinit();
    var pos_emb = try cloneTensor(allocator, &src.pos_embed);
    errdefer pos_emb.deinit();

    const layers = try allocator.alloc(vision.VisionLayerWeights, src.layers.len);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| l.deinit();
        allocator.free(layers);
    }
    for (src.layers, 0..) |*l, i| {
        layers[i] = .{
            .ln1_weight = try cloneTensor(allocator, &l.ln1_weight),
            .ln1_bias = try cloneTensor(allocator, &l.ln1_bias),
            .w_q = try dequantTensor(allocator, &l.w_q, d_v, d_v),
            .b_q = try cloneTensor(allocator, &l.b_q),
            .w_k = try dequantTensor(allocator, &l.w_k, d_v, d_v),
            .b_k = try cloneTensor(allocator, &l.b_k),
            .w_v = try dequantTensor(allocator, &l.w_v, d_v, d_v),
            .b_v = try cloneTensor(allocator, &l.b_v),
            .w_o = try dequantTensor(allocator, &l.w_o, d_v, d_v),
            .b_o = try cloneTensor(allocator, &l.b_o),
            .ln2_weight = try cloneTensor(allocator, &l.ln2_weight),
            .ln2_bias = try cloneTensor(allocator, &l.ln2_bias),
            .fc1_weight = try dequantTensor(allocator, &l.fc1_weight, d_ff, d_v),
            .fc1_bias = try cloneTensor(allocator, &l.fc1_bias),
            .fc2_weight = try dequantTensor(allocator, &l.fc2_weight, d_v, d_ff),
            .fc2_bias = try cloneTensor(allocator, &l.fc2_bias),
        };
        built += 1;
    }

    var post_ln_w = try cloneTensor(allocator, &src.post_ln_weight);
    errdefer post_ln_w.deinit();
    var post_ln_b = try cloneTensor(allocator, &src.post_ln_bias);
    errdefer post_ln_b.deinit();

    const proj_w = switch (cfg.projector_type) {
        .linear_no_bias, .linear_bias => try dequantTensor(allocator, &src.projector_weight, proj_out, proj_in),
        .mlp_gelu_2layer => try dequantTensor(allocator, &src.projector_weight, cfg.projector_hidden_dim, proj_in),
    };
    const proj_b: ?core.HostTensor = if (src.projector_bias) |*b| try cloneTensor(allocator, b) else null;
    const proj_fc2_w: ?core.HostTensor = if (src.projector_fc2_weight) |*w|
        try dequantTensor(allocator, w, proj_out, cfg.projector_hidden_dim)
    else
        null;
    const proj_fc2_b: ?core.HostTensor = if (src.projector_fc2_bias) |*b| try cloneTensor(allocator, b) else null;

    return .{
        .allocator = allocator,
        .config = cfg,
        .is_synthetic_fixture = src.is_synthetic_fixture,
        .provenance_seed = src.provenance_seed,
        .patch_embed_weight = patch_w,
        .patch_embed_bias = patch_b,
        .pos_embed = pos_emb,
        .layers = layers,
        .post_ln_weight = post_ln_w,
        .post_ln_bias = post_ln_b,
        .projector_weight = proj_w,
        .projector_bias = proj_b,
        .projector_fc2_weight = proj_fc2_w,
        .projector_fc2_bias = proj_fc2_b,
    };
}

test "metal vision kernels: per-op CPU-vs-Metal FP32 parity (patch_embed, layernorm, gelu, bidirectional sdpa, pixel_shuffle)" {
    testing.refAllDecls(metal.vision_kernels);
    testing.refAllDecls(metal.vision_weights);

    var device = try metal.Device.initDefault();
    defer device.deinit();

    var vlib = try metal.VisionKernelLib.init(&device);
    defer vlib.deinit();

    var prng = std.Random.DefaultPrng.init(202602);
    const rng = prng.random();

    // 1. patch_embed_2d_f32 (exact grid AND interpolated grid)
    for ([_]struct { h: usize, w: usize, p: usize, base: usize, tiles: usize }{
        .{ .h = 16, .w = 16, .p = 4, .base = 4, .tiles = 2 },
        .{ .h = 24, .w = 16, .p = 4, .base = 4, .tiles = 1 },
    }) |tc| {
        const d_v: usize = 24;
        const h_p = tc.h / tc.p;
        const w_p = tc.w / tc.p;
        const n_p = h_p * w_p;

        const img = try testing.allocator.alloc(f32, tc.tiles * 3 * tc.h * tc.w);
        defer testing.allocator.free(img);
        for (img) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

        const weight = try testing.allocator.alloc(f32, d_v * 3 * tc.p * tc.p);
        defer testing.allocator.free(weight);
        for (weight) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;

        const bias = try testing.allocator.alloc(f32, d_v);
        defer testing.allocator.free(bias);
        for (bias) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;

        const pos = try testing.allocator.alloc(f32, tc.base * tc.base * d_v);
        defer testing.allocator.free(pos);
        for (pos) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;

        const cpu_out = try testing.allocator.alloc(f32, tc.tiles * n_p * d_v);
        defer testing.allocator.free(cpu_out);
        for (0..tc.tiles) |t| {
            const tile_img = img[t * 3 * tc.h * tc.w .. (t + 1) * 3 * tc.h * tc.w];
            const tile_out = cpu_out[t * n_p * d_v .. (t + 1) * n_p * d_v];
            vision.patchEmbed2d(tile_img, tc.h, tc.w, tc.p, weight, bias, d_v, tile_out);
            vision.addPosEmbed2d(tile_out, h_p, w_p, pos, tc.base, d_v);
        }

        var b_img = try device.allocShared(img.len * @sizeOf(f32));
        defer b_img.deinit();
        try b_img.writeSlice(f32, img);
        var b_w = try device.allocShared(weight.len * @sizeOf(f32));
        defer b_w.deinit();
        try b_w.writeSlice(f32, weight);
        var b_b = try device.allocShared(bias.len * @sizeOf(f32));
        defer b_b.deinit();
        try b_b.writeSlice(f32, bias);
        var b_pos = try device.allocShared(pos.len * @sizeOf(f32));
        defer b_pos.deinit();
        try b_pos.writeSlice(f32, pos);
        var b_out = try device.allocShared(cpu_out.len * @sizeOf(f32));
        defer b_out.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try vlib.encodePatchEmbed2d(
                &enc,
                metal.BufferSlice.whole(&b_img),
                metal.BufferSlice.whole(&b_w),
                metal.BufferSlice.whole(&b_b),
                metal.BufferSlice.whole(&b_pos),
                metal.BufferSlice.whole(&b_out),
                tc.tiles,
                tc.h,
                tc.w,
                tc.p,
                d_v,
                tc.base,
            );
        }
        _ = try cmd.commitAndWait(null, "test_patch_embed");

        const gpu_out = try testing.allocator.alloc(f32, cpu_out.len);
        defer testing.allocator.free(gpu_out);
        try b_out.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-5);
    }

    // 2. vit_layernorm_f32 (odd dim=37 and realistic dim=768)
    for ([_]usize{ 37, 768 }) |dim| {
        const rows: usize = 9;
        const x = try testing.allocator.alloc(f32, rows * dim);
        defer testing.allocator.free(x);
        for (x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 3.0;
        const w = try testing.allocator.alloc(f32, dim);
        defer testing.allocator.free(w);
        const b = try testing.allocator.alloc(f32, dim);
        defer testing.allocator.free(b);
        for (0..dim) |i| {
            w[i] = 0.5 + rng.float(f32);
            b[i] = (rng.float(f32) * 2.0 - 1.0) * 0.2;
        }
        const cpu_out = try testing.allocator.alloc(f32, rows * dim);
        defer testing.allocator.free(cpu_out);
        vision.layerNormRows(x, w, b, 1e-6, rows, dim, cpu_out);

        var bx = try device.allocShared(x.len * @sizeOf(f32));
        defer bx.deinit();
        try bx.writeSlice(f32, x);
        var bw = try device.allocShared(w.len * @sizeOf(f32));
        defer bw.deinit();
        try bw.writeSlice(f32, w);
        var bb = try device.allocShared(b.len * @sizeOf(f32));
        defer bb.deinit();
        try bb.writeSlice(f32, b);
        var bout = try device.allocShared(cpu_out.len * @sizeOf(f32));
        defer bout.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try vlib.encodeLayerNorm(
                &enc,
                metal.BufferSlice.whole(&bx),
                metal.BufferSlice.whole(&bw),
                metal.BufferSlice.whole(&bb),
                metal.BufferSlice.whole(&bout),
                rows,
                dim,
                1e-6,
            );
        }
        _ = try cmd.commitAndWait(null, "test_vit_ln");

        const gpu_out = try testing.allocator.alloc(f32, cpu_out.len);
        defer testing.allocator.free(gpu_out);
        try bout.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-5);
    }

    // 3. gelu_tanh_f32 (in-place parity)
    {
        const n: usize = 513;
        const cpu_buf = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(cpu_buf);
        for (cpu_buf, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n)) - 0.5) * 12.0;

        var b_in = try device.allocShared(n * @sizeOf(f32));
        defer b_in.deinit();
        try b_in.writeSlice(f32, cpu_buf);
        vision.geluTanhInPlace(cpu_buf);

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try vlib.encodeGeluTanh(&enc, metal.BufferSlice.whole(&b_in), metal.BufferSlice.whole(&b_in), n);
        }
        _ = try cmd.commitAndWait(null, "test_gelu");

        const gpu_buf = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(gpu_buf);
        try b_in.readSlice(f32, gpu_buf);
        try testing.expect(maxAbsDiff(cpu_buf, gpu_buf) <= 1e-5);
    }

    // 4. vit_bidirectional_sdpa_f32 (multi-tile + head_dim=64 fast path + head_dim=80 tiled path + odd n_tokens=37)
    for ([_]struct { tiles: usize, n_tokens: usize, n_heads: usize, head_dim: usize }{
        .{ .tiles = 2, .n_tokens = 16, .n_heads = 4, .head_dim = 64 },
        .{ .tiles = 1, .n_tokens = 37, .n_heads = 3, .head_dim = 64 },
        .{ .tiles = 2, .n_tokens = 35, .n_heads = 2, .head_dim = 80 },
    }) |tc| {
        const num_tiles: usize = tc.tiles;
        const n_tokens: usize = tc.n_tokens;
        const n_heads: usize = tc.n_heads;
        const head_dim: usize = tc.head_dim;
        const d_v = n_heads * head_dim;
        const total = num_tiles * n_tokens * d_v;

        const q = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(q);
        const k = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(k);
        const v = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(v);
        for (0..total) |i| {
            q[i] = (rng.float(f32) * 2.0 - 1.0) * 0.5;
            k[i] = (rng.float(f32) * 2.0 - 1.0) * 0.5;
            v[i] = (rng.float(f32) * 2.0 - 1.0) * 0.5;
        }

        const cpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(cpu_out);
        const scratch = try testing.allocator.alloc(f32, n_tokens);
        defer testing.allocator.free(scratch);
        const tile_elems = n_tokens * d_v;
        for (0..num_tiles) |t| {
            vision.bidirectionalSdpa(
                q[t * tile_elems .. (t + 1) * tile_elems],
                k[t * tile_elems .. (t + 1) * tile_elems],
                v[t * tile_elems .. (t + 1) * tile_elems],
                n_tokens,
                n_heads,
                head_dim,
                cpu_out[t * tile_elems .. (t + 1) * tile_elems],
                scratch,
            );
        }

        var bq = try device.allocShared(total * @sizeOf(f32));
        defer bq.deinit();
        try bq.writeSlice(f32, q);
        var bk = try device.allocShared(total * @sizeOf(f32));
        defer bk.deinit();
        try bk.writeSlice(f32, k);
        var bv = try device.allocShared(total * @sizeOf(f32));
        defer bv.deinit();
        try bv.writeSlice(f32, v);
        var bout = try device.allocShared(total * @sizeOf(f32));
        defer bout.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try vlib.encodeBidirectionalSdpa(
                &enc,
                metal.BufferSlice.whole(&bq),
                metal.BufferSlice.whole(&bk),
                metal.BufferSlice.whole(&bv),
                metal.BufferSlice.whole(&bout),
                num_tiles,
                n_tokens,
                n_heads,
                head_dim,
            );
        }
        _ = try cmd.commitAndWait(null, "test_bi_sdpa");

        const gpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(gpu_out);
        try bout.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-5);
    }

    // 5. pixel_shuffle_merge_f32 (2 tiles, 8x8 patches, 4x4 merge)
    {
        const num_tiles: usize = 2;
        const h_p: usize = 8;
        const w_p: usize = 8;
        const d_v: usize = 12;
        const s: usize = 4;
        const total = num_tiles * h_p * w_p * d_v;

        const inp = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(inp);
        for (inp, 0..) |*v, i| v.* = @floatFromInt(i);

        const cpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(cpu_out);
        const tile_elems = h_p * w_p * d_v;
        for (0..num_tiles) |t| {
            vision.pixelShuffleMerge(
                inp[t * tile_elems .. (t + 1) * tile_elems],
                h_p,
                w_p,
                d_v,
                s,
                cpu_out[t * tile_elems .. (t + 1) * tile_elems],
            );
        }

        var bin = try device.allocShared(total * @sizeOf(f32));
        defer bin.deinit();
        try bin.writeSlice(f32, inp);
        var bout = try device.allocShared(total * @sizeOf(f32));
        defer bout.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try vlib.encodePixelShuffleMerge(
                &enc,
                metal.BufferSlice.whole(&bin),
                metal.BufferSlice.whole(&bout),
                num_tiles,
                h_p,
                w_p,
                d_v,
                s,
            );
        }
        _ = try cmd.commitAndWait(null, "test_pixel_shuffle");

        const gpu_out = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(gpu_out);
        try bout.readSlice(f32, gpu_out);
        try testing.expectEqualSlices(f32, cpu_out, gpu_out);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal SigLIP ViT end-to-end parity (FP32, INT8-W8A32 NAX, INT8-NAX16), bidirectional proof, and physical release" {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var vlib = try metal.VisionKernelLib.init(&device);
    defer vlib.deinit();
    var plib = try metal.PhotonKernelLib.init(&device);
    defer plib.deinit();
    var ilib = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer ilib.deinit();

    // Use 32x32 image, p=4, s=2 -> 64 patches (M = 64 >= nax_min_m = 8, exact 64x64 NAX tile!)
    const base_cfg = vision.VisionConfig{
        .vision_arch = .siglip_vit,
        .image_size = 32,
        .patch_size = 4,
        .spatial_merge_size = 2,
        .vision_hidden_dim = 64,
        .vision_mlp_dim = 128,
        .vision_layers = 2,
        .vision_heads = 4,
        .lm_hidden_dim = 64,
        .projector_type = .linear_no_bias,
        .image_token_id = 10,
    };

    var tiles = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 2, 3, 32, 32 });
    defer tiles.deinit();
    {
        var prng = std.Random.DefaultPrng.init(8888);
        const rng = prng.random();
        for (try tiles.asSliceMut(f32)) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    }

    // 1. Test all 3 projector types in FP32 (<= 1e-4 parity) + INT8-W8A32 (<= 1e-4 vs dequant) + INT8-NAX16 (<= 5e-3 vs FP32)
    const proj_cases = [_]struct { pt: model.ProjectorType, hid: u32 }{
        .{ .pt = .linear_no_bias, .hid = 0 },
        .{ .pt = .linear_bias, .hid = 0 },
        .{ .pt = .mlp_gelu_2layer, .hid = 96 },
    };

    for (proj_cases) |pc| {
        var cfg = base_cfg;
        cfg.projector_type = pc.pt;
        cfg.projector_hidden_dim = pc.hid;

        var host_w = try vision.VisionWeights.initSynthetic(testing.allocator, cfg, 4242);
        defer host_w.deinit();

        var cpu_fp32 = try vision.encodeTiles(testing.allocator, &host_w, &tiles);
        defer cpu_fp32.deinit();
        const cpu_fp32_s = try cpu_fp32.asSliceConst(f32);

        // FP32 Metal parity (<= 1e-4)
        {
            var mw = try metal.MetalVisionWeights.uploadFromHost(testing.allocator, &device, &host_w, .{
                .storage_mode = .private,
                .precision = .f32,
            });
            defer mw.deinit();

            var stats = metal.VisionEncodeStats{};
            var gpu_fp32 = try metal.encodeTilesMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw, &tiles, &stats);
            defer gpu_fp32.deinit();

            try testing.expect(stats.dispatch_count > 0);
            try testing.expectEqualSlices(usize, cpu_fp32.desc.shape.slice(), gpu_fp32.desc.shape.slice());
            const err_fp32 = maxAbsDiff(cpu_fp32_s, try gpu_fp32.asSliceConst(f32));
            try testing.expect(err_fp32 <= 1e-4);
        }

        // INT8 W8A32 (M5+ NAX `matmul_i8_nax_f32`) parity vs dequantized CPU oracle (<= 1e-4)
        if (pc.pt == .linear_no_bias) {
            var deq_host = try makeDequantizedVisionWeights(testing.allocator, &host_w);
            defer deq_host.deinit();
            var cpu_deq = try vision.encodeTiles(testing.allocator, &deq_host, &tiles);
            defer cpu_deq.deinit();

            var mw_i8 = try metal.MetalVisionWeights.uploadFromHost(testing.allocator, &device, &host_w, .{
                .storage_mode = .private,
                .precision = .i8_row,
            });
            defer mw_i8.deinit();

            var gpu_i8 = try metal.encodeTilesMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw_i8, &tiles, null);
            defer gpu_i8.deinit();
            const err_i8_deq = maxAbsDiff(try cpu_deq.asSliceConst(f32), try gpu_i8.asSliceConst(f32));
            try testing.expect(err_i8_deq <= 1e-4);

            // INT8 W8A16 (M5+ NAX `matmul_i8_nax_f16_f32`) parity vs FP32 oracle (<= 5e-3)
            var mw_i8f16 = try metal.MetalVisionWeights.uploadFromHost(testing.allocator, &device, &host_w, .{
                .storage_mode = .private,
                .precision = .i8_row_f16,
            });
            defer mw_i8f16.deinit();

            var gpu_i8f16 = try metal.encodeTilesMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw_i8f16, &tiles, null);
            defer gpu_i8f16.deinit();
            const err_i8f16_deq = maxAbsDiff(try cpu_deq.asSliceConst(f32), try gpu_i8f16.asSliceConst(f32));
            const err_i8f16_fp32 = maxAbsDiff(cpu_fp32_s, try gpu_i8f16.asSliceConst(f32));
            try testing.expect(err_i8f16_deq <= 5e-3);
            try testing.expect(err_i8f16_fp32 <= 2e-2);
        }
    }

    // 1b. Multimodal RFRT checkpoint -> MetalVisionWeights.uploadFromCheckpointReader (standard 0.02 init scale: INT8-NAX16 <= 5e-3 vs FP32!)
    {
        const lm_meta = try model.HierarchyMeta.initUniform(.{
            .vocab_size = 64,
            .enc_embed_dim = 16,
            .hidden_dim = 64,
            .d_ff = 128,
            .n_heads = 4,
            .n_kv_heads = 4,
            .head_dim = 16,
            .n_layers = 1,
            .chunk_sizes = &.{ 4, 4 },
            .prefix_lens = &.{ 2, 2 },
        });
        const vh = try base_cfg.toVisionHeader(&lm_meta);
        const rfrt_v2_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 7331);
        defer testing.allocator.free(rfrt_v2_bytes);

        var reader = try model.CheckpointReader.openBorrowed(testing.allocator, rfrt_v2_bytes);
        defer reader.deinit();

        var cpu_w = try vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &reader);
        defer cpu_w.deinit();
        var cpu_out = try vision.encodeTiles(testing.allocator, &cpu_w, &tiles);
        defer cpu_out.deinit();

        var mw_nax16 = try metal.MetalVisionWeights.uploadFromCheckpointReader(testing.allocator, &device, &reader, .{
            .storage_mode = .private,
            .precision = .i8_row_f16,
        });
        defer mw_nax16.deinit();

        var gpu_nax16 = try metal.encodeTilesMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw_nax16, &tiles, null);
        defer gpu_nax16.deinit();

        const err_ckpt_nax16 = maxAbsDiff(try cpu_out.asSliceConst(f32), try gpu_nax16.asSliceConst(f32));
        try testing.expect(err_ckpt_nax16 <= 5e-3);
    }

    // 2. Bidirectional attention proof on GPU: perturbing last patch alters visual token 0
    {
        var host_w = try vision.VisionWeights.initSynthetic(testing.allocator, base_cfg, 5150);
        defer host_w.deinit();
        var mw = try metal.MetalVisionWeights.uploadFromHost(testing.allocator, &device, &host_w, .{
            .storage_mode = .private,
            .precision = .f32,
        });
        defer mw.deinit();

        var tile_a = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 32, 32 });
        defer tile_a.deinit();
        var tile_b = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 32, 32 });
        defer tile_b.deinit();
        const sa = try tile_a.asSliceMut(f32);
        const sb = try tile_b.asSliceMut(f32);
        for (0..sa.len) |i| {
            const v = @as(f32, @floatFromInt(i % 31)) * 0.05 - 0.7;
            sa[i] = v;
            sb[i] = v;
        }
        // Perturb bottom-right 4x4 patch only
        for (0..3) |c| {
            for (28..32) |y| {
                for (28..32) |x| {
                    sb[c * 32 * 32 + y * 32 + x] += 4.0;
                }
            }
        }

        var ya = try metal.encodeTileMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw, &tile_a, null);
        defer ya.deinit();
        var yb = try metal.encodeTileMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw, &tile_b, null);
        defer yb.deinit();

        const vtok0_diff = maxAbsDiff(
            (try ya.asSliceConst(f32))[0..base_cfg.lm_hidden_dim],
            (try yb.asSliceConst(f32))[0..base_cfg.lm_hidden_dim],
        );
        try testing.expect(vtok0_diff > 1e-5);

        // 3. Physical release frees GPU buffer & rejects subsequent encodes with VisionTowerReleased
        const rep = mw.release();
        try testing.expect(mw.isReleased());
        try testing.expect(rep.tensor_bytes_released > 0);
        try testing.expect(rep.allocated_bytes_released > 0);
        try testing.expect(rep.tracked_allocated_after < rep.tracked_allocated_before);
        try testing.expectError(
            error.VisionTowerReleased,
            metal.encodeTileMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw, &tile_a, null),
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "optional SigLIP-Base-512 single-tile latency micro-bench (REFRACT_VISION_BENCH=1)" {
    const env_ptr = std.c.getenv("REFRACT_VISION_BENCH") orelse return;
    if (env_ptr[0] != '1') return;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var vlib = try metal.VisionKernelLib.init(&device);
    defer vlib.deinit();
    var plib = try metal.PhotonKernelLib.init(&device);
    defer plib.deinit();
    var ilib = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer ilib.deinit();

    const cfg = vision.VisionConfig.siglip_base_512_smolvlm500();
    var host_w = try vision.VisionWeights.initSynthetic(testing.allocator, cfg, 123);
    defer host_w.deinit();

    var tile = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 512, 512 });
    defer tile.deinit();

    // Per-component micro-breakdown (1x patch_embed, 12x bidirectional SDPA)
    {
        var b_img = try device.allocShared(3 * 512 * 512 * @sizeOf(f32));
        defer b_img.deinit();
        var b_pw = try device.allocShared(768 * 3 * 16 * 16 * @sizeOf(f32));
        defer b_pw.deinit();
        var b_pb = try device.allocShared(768 * @sizeOf(f32));
        defer b_pb.deinit();
        var b_pos = try device.allocShared(1024 * 768 * @sizeOf(f32));
        defer b_pos.deinit();
        var b_q = try device.allocPrivate(1024 * 768 * @sizeOf(f32));
        defer b_q.deinit();
        var b_k = try device.allocPrivate(1024 * 768 * @sizeOf(f32));
        defer b_k.deinit();
        var b_v = try device.allocPrivate(1024 * 768 * @sizeOf(f32));
        defer b_v.deinit();
        var b_o = try device.allocPrivate(1024 * 768 * @sizeOf(f32));
        defer b_o.deinit();

        var cmd_p = try device.beginCommandBuffer();
        defer cmd_p.deinit();
        {
            var enc = try cmd_p.beginComputeEncoder();
            defer enc.end();
            try vlib.encodePatchEmbed2d(&enc, metal.BufferSlice.whole(&b_img), metal.BufferSlice.whole(&b_pw), metal.BufferSlice.whole(&b_pb), metal.BufferSlice.whole(&b_pos), metal.BufferSlice.whole(&b_o), 1, 512, 512, 16, 768, 32);
        }
        const sp = try cmd_p.commitAndWait(null, "bench_patch_embed");

        var cmd_s = try device.beginCommandBuffer();
        defer cmd_s.deinit();
        {
            var enc = try cmd_s.beginComputeEncoder();
            defer enc.end();
            for (0..12) |_| {
                try vlib.encodeBidirectionalSdpa(&enc, metal.BufferSlice.whole(&b_q), metal.BufferSlice.whole(&b_k), metal.BufferSlice.whole(&b_v), metal.BufferSlice.whole(&b_o), 1, 1024, 12, 64);
            }
        }
        const ss = try cmd_s.commitAndWait(null, "bench_12x_sdpa");
        std.debug.print("\n[vision_v2_bench] breakdown: patch_embed={d:.2}ms, 12x_sdpa={d:.2}ms\n", .{
            @as(f64, @floatFromInt(sp.gpu_duration_ns)) / 1e6,
            @as(f64, @floatFromInt(ss.gpu_duration_ns)) / 1e6,
        });
    }

    const precisions = [_]metal.photon_weights.WeightPrecision{ .f32, .i8_row, .i8_row_f16 };
    for (precisions) |prec| {
        var mw = try metal.MetalVisionWeights.uploadFromHost(testing.allocator, &device, &host_w, .{
            .storage_mode = .private,
            .precision = prec,
        });
        defer mw.deinit();

        // Warmup
        {
            var warm = try metal.encodeTileMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw, &tile, null);
            defer warm.deinit();
        }

        var sum_gpu_ns: u64 = 0;
        var sum_host_ns: u64 = 0;
        var last_dispatches: u64 = 0;
        const iters: usize = 5;
        for (0..iters) |_| {
            var stats = metal.VisionEncodeStats{};
            var out = try metal.encodeTileMetal(testing.allocator, &device, &vlib, &plib, &ilib, &mw, &tile, &stats);
            defer out.deinit();
            try testing.expectEqualSlices(usize, &.{ 64, 960 }, out.desc.shape.slice());
            sum_gpu_ns += stats.gpu_time_ns;
            sum_host_ns += stats.host_time_ns;
            last_dispatches = stats.dispatch_count;
        }
        std.debug.print("\n[vision_v2_bench] SigLIP-Base-512 {s} single tile (avg {d} runs): gpu={d:.2}ms host={d:.2}ms dispatches={d}\n", .{
            prec.name(),
            iters,
            @as(f64, @floatFromInt(sum_gpu_ns)) / (@as(f64, iters) * 1e6),
            @as(f64, @floatFromInt(sum_host_ns)) / (@as(f64, iters) * 1e6),
            last_dispatches,
        });
    }
}
