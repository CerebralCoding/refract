const std = @import("std");
const refract = @import("refract");
const core = refract.core;
const metal = refract.metal;
const inkling2 = refract.inkling2;

test "inkling2: native E2M1 / FP8_E4M3 / UE8M0 / BF16 exact bit decode" {
    // E2M1 positive & negative values
    try std.testing.expectEqual(@as(f32, 0.0), core.decodeE2M1(0));
    try std.testing.expectEqual(@as(f32, 0.5), core.decodeE2M1(1));
    try std.testing.expectEqual(@as(f32, 1.5), core.decodeE2M1(3));
    try std.testing.expectEqual(@as(f32, 6.0), core.decodeE2M1(7));
    try std.testing.expectEqual(@as(f32, -0.5), core.decodeE2M1(9));
    try std.testing.expectEqual(@as(f32, -6.0), core.decodeE2M1(15));

    // FP8 E4M3FN: exp=7, mant=0 -> 1.0 (0x38); exp=8, mant=4 -> 3.0 (0x44); exp=15, mant=6 -> 448.0 (0x7E)
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), core.decodeFp8E4M3(0x38), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), core.decodeFp8E4M3(0xB8), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), core.decodeFp8E4M3(0x44), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 448.0), core.decodeFp8E4M3(0x7E), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 512.0), core.decodeFp8E4M3(0x01), 1e-9);
    try std.testing.expectEqual(@as(f32, 0.0), core.decodeFp8E4M3(0x7F)); // NaN -> 0 defensively

    // UE8M0: 127 -> 1.0, 128 -> 2.0, 126 -> 0.5
    try std.testing.expectEqual(@as(f32, 1.0), core.decodeUe8M0(127));
    try std.testing.expectEqual(@as(f32, 2.0), core.decodeUe8M0(128));
    try std.testing.expectEqual(@as(f32, 0.5), core.decodeUe8M0(126));
    try std.testing.expectEqual(@as(f32, 0.0), core.decodeUe8M0(255));

    // BF16 round-trip
    const bf = core.Bf16.fromF32(3.140625);
    try std.testing.expectApproxEqAbs(@as(f32, 3.140625), bf.toF32(), 1e-6);
}

test "inkling2: reject router shapes beyond the GPU expert and reduction limits" {
    var cfg = inkling2.Inkling2Config{ .n_routed_experts = 256, .num_experts_per_tok = 16 };
    try cfg.validate();
    cfg.n_routed_experts = 257;
    try std.testing.expectError(error.InvalidConfig, cfg.validate());
    cfg.n_routed_experts = 128;
    cfg.num_experts_per_tok = 17;
    try std.testing.expectError(error.InvalidConfig, cfg.validate());
}

test "inkling2: Inkling2Config loop schedule and visitInfo invariants" {
    const cfg = inkling2.Inkling2Config{};
    try cfg.validate();
    try std.testing.expectEqual(@as(usize, 48), cfg.totalVisits());

    // Prelude: visits 0..5 -> layers 0..5, pass 0
    for (0..6) |v| {
        const vi = cfg.visitInfo(v);
        try std.testing.expectEqual(v, vi.layer_idx);
        try std.testing.expectEqual(@as(usize, 0), vi.pass_idx);
        try std.testing.expect(!vi.is_loop_restart);
    }
    // Pass 1 restart at visit 18 -> layer 6, pass 1
    const v18 = cfg.visitInfo(18);
    try std.testing.expectEqual(@as(usize, 6), v18.layer_idx);
    try std.testing.expectEqual(@as(usize, 1), v18.pass_idx);
    try std.testing.expect(v18.is_loop_restart);

    // Pass 2 restart at visit 30 -> layer 6, pass 2
    const v30 = cfg.visitInfo(30);
    try std.testing.expectEqual(@as(usize, 6), v30.layer_idx);
    try std.testing.expectEqual(@as(usize, 2), v30.pass_idx);
    try std.testing.expect(v30.is_loop_restart);

    // Coda: visits 42..47 -> layers 18..23, pass 0
    for (0..6) |c| {
        const vi = cfg.visitInfo(42 + c);
        try std.testing.expectEqual(18 + c, vi.layer_idx);
        try std.testing.expectEqual(@as(usize, 0), vi.pass_idx);
        try std.testing.expect(!vi.is_loop_restart);
    }
}

test "inkling2: Metal 4 NVFP4 & MXFP8 MoE kernels match FP64 CPU oracle" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try inkling2.Inkling2KernelLib.init(&device);
    defer kernels.deinit();

    const allocator = std.testing.allocator;
    const M: usize = 2;
    const H: usize = 64;
    const I: usize = 32;
    const E: usize = 4;
    const K: usize = 2;

    var x_host: [M * H]f32 = undefined;
    for (&x_host, 0..) |*v, idx| {
        const si: i32 = @intCast((idx * 17 + 3) % 29);
        v.* = @as(f32, @floatFromInt(si - 14)) * 0.05;
    }
    const exp_ids = [M * K]u32{ 1, 3, 2, 0 };
    const exp_w = [M * K]f32{ 4.8, 3.2, 5.5, 2.5 };

    // --- 1. NVFP4 gate_up_swiglu + down_combine parity ---
    {
        const w13_packed = try allocator.alloc(u8, E * (2 * I) * (H / 2));
        defer allocator.free(w13_packed);
        const w13_scale = try allocator.alloc(u8, E * (2 * I) * (H / 16));
        defer allocator.free(w13_scale);
        const w13_outer = [E]f32{ 0.125, 0.25, 0.1875, 0.3125 };

        const w2_packed = try allocator.alloc(u8, E * H * (I / 2));
        defer allocator.free(w2_packed);
        const w2_scale = try allocator.alloc(u8, E * H * (I / 16));
        defer allocator.free(w2_scale);
        const w2_outer = [E]f32{ 0.2, 0.15, 0.3, 0.1 };

        for (w13_packed, 0..) |*b, idx| b.* = @intCast((idx * 37 + 11) & 0xFF);
        for (w13_scale, 0..) |*b, idx| b.* = @intCast(0x28 + (idx % 24));
        for (w2_packed, 0..) |*b, idx| b.* = @intCast((idx * 53 + 7) & 0xFF);
        for (w2_scale, 0..) |*b, idx| b.* = @intCast(0x28 + (idx % 24));

        var mid_ref: [M * K * I]f32 = undefined;
        for (0..M) |m| {
            const xm = x_host[m * H ..][0..H];
            for (0..K) |s| {
                const e = exp_ids[m * K + s];
                for (0..I) |idx| {
                    const g_row = e * (2 * I) + 2 * idx;
                    const u_row = g_row + 1;
                    const g = inkling2.cpu_oracle.nvfp4DotF64(
                        xm,
                        w13_packed[g_row * (H / 2) ..][0 .. H / 2],
                        w13_scale[g_row * (H / 16) ..][0 .. H / 16],
                        w13_outer[e],
                    );
                    const u = inkling2.cpu_oracle.nvfp4DotF64(
                        xm,
                        w13_packed[u_row * (H / 2) ..][0 .. H / 2],
                        w13_scale[u_row * (H / 16) ..][0 .. H / 16],
                        w13_outer[e],
                    );
                    mid_ref[(m * K + s) * I + idx] = inkling2.cpu_oracle.softcappedSwigluScalar(g, u, 4.0, 25.0);
                }
            }
        }
        var out_ref: [M * H]f32 = @splat(0.0);
        for (0..M) |m| {
            for (0..H) |r| {
                var acc: f64 = 0.0;
                for (0..K) |s| {
                    const e = exp_ids[m * K + s];
                    const w_row = e * H + r;
                    const d = inkling2.cpu_oracle.nvfp4DotF64(
                        mid_ref[(m * K + s) * I ..][0..I],
                        w2_packed[w_row * (I / 2) ..][0 .. I / 2],
                        w2_scale[w_row * (I / 16) ..][0 .. I / 16],
                        w2_outer[e],
                    );
                    acc += @as(f64, d) * @as(f64, exp_w[m * K + s]);
                }
                out_ref[m * H + r] = @floatCast(acc);
            }
        }

        var x_buf = try device.allocShared(x_host.len * 4);
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, &x_host);
        var w13p_buf = try device.allocShared(w13_packed.len);
        defer w13p_buf.deinit();
        try w13p_buf.writeSlice(u8, w13_packed);
        var w13s_buf = try device.allocShared(w13_scale.len);
        defer w13s_buf.deinit();
        try w13s_buf.writeSlice(u8, w13_scale);
        var w13o_buf = try device.allocShared(w13_outer.len * 4);
        defer w13o_buf.deinit();
        try w13o_buf.writeSlice(f32, &w13_outer);
        var w2p_buf = try device.allocShared(w2_packed.len);
        defer w2p_buf.deinit();
        try w2p_buf.writeSlice(u8, w2_packed);
        var w2s_buf = try device.allocShared(w2_scale.len);
        defer w2s_buf.deinit();
        try w2s_buf.writeSlice(u8, w2_scale);
        var w2o_buf = try device.allocShared(w2_outer.len * 4);
        defer w2o_buf.deinit();
        try w2o_buf.writeSlice(f32, &w2_outer);
        var ids_buf = try device.allocShared(exp_ids.len * 4);
        defer ids_buf.deinit();
        try ids_buf.writeSlice(u32, &exp_ids);
        var wts_buf = try device.allocShared(exp_w.len * 4);
        defer wts_buf.deinit();
        try wts_buf.writeSlice(f32, &exp_w);
        var mid_buf = try device.allocShared(M * K * I * 4);
        defer mid_buf.deinit();
        var out_buf = try device.allocShared(M * H * 4);
        defer out_buf.deinit();

        const moe_p = inkling2.metal_kernels.MoeParams{
            .m = M,
            .hidden = H,
            .inter = I,
            .top_k = K,
            .gate_cap = 4.0,
            .up_cap = 25.0,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try enc.dispatchThreadgroups(
            &kernels.nvfp4_moe_gate_up_swiglu,
            .{ (I + 3) / 4, M * K, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &x_buf, .index = 0 },
                .{ .buffer = &w13p_buf, .index = 1 },
                .{ .buffer = &w13s_buf, .index = 2 },
                .{ .buffer = &w13o_buf, .index = 3 },
                .{ .buffer = &ids_buf, .index = 4 },
                .{ .buffer = &mid_buf, .index = 5 },
            },
            &.{metal.BytesBinding.fromValue(inkling2.metal_kernels.MoeParams, &moe_p, 6)},
        );
        try enc.dispatchThreadgroups(
            &kernels.nvfp4_moe_down_combine,
            .{ (H + 3) / 4, M, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &mid_buf, .index = 0 },
                .{ .buffer = &w2p_buf, .index = 1 },
                .{ .buffer = &w2s_buf, .index = 2 },
                .{ .buffer = &w2o_buf, .index = 3 },
                .{ .buffer = &ids_buf, .index = 4 },
                .{ .buffer = &wts_buf, .index = 5 },
                .{ .buffer = &out_buf, .index = 6 },
            },
            &.{metal.BytesBinding.fromValue(inkling2.metal_kernels.MoeParams, &moe_p, 7)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test");

        const gpu_out = try out_buf.asSliceConst(f32);
        for (out_ref, gpu_out) |ref_v, gpu_v| {
            try std.testing.expectApproxEqAbs(ref_v, gpu_v, 1e-4);
        }
    }

    // --- 2. MXFP8 gate_up_swiglu + down_combine parity ---
    {
        const w13_fp8 = try allocator.alloc(u8, E * (2 * I) * H);
        defer allocator.free(w13_fp8);
        const w13_scale = try allocator.alloc(u8, E * (2 * I) * (H / 32));
        defer allocator.free(w13_scale);
        const w2_fp8 = try allocator.alloc(u8, E * H * I);
        defer allocator.free(w2_fp8);
        const w2_scale = try allocator.alloc(u8, E * H * (I / 32));
        defer allocator.free(w2_scale);

        for (w13_fp8, 0..) |*b, idx| {
            const raw: u8 = @intCast((idx * 29 + 5) & 0xFF);
            b.* = if ((raw & 0x7F) == 0x7F) 0x38 else raw;
        }
        for (w13_scale, 0..) |*b, idx| b.* = @intCast(124 + (idx % 5));
        for (w2_fp8, 0..) |*b, idx| {
            const raw: u8 = @intCast((idx * 41 + 9) & 0xFF);
            b.* = if ((raw & 0x7F) == 0x7F) 0x38 else raw;
        }
        for (w2_scale, 0..) |*b, idx| b.* = @intCast(124 + (idx % 5));

        var mid_ref: [M * K * I]f32 = undefined;
        for (0..M) |m| {
            const xm = x_host[m * H ..][0..H];
            for (0..K) |s| {
                const e = exp_ids[m * K + s];
                for (0..I) |idx| {
                    const g_row = e * (2 * I) + 2 * idx;
                    const u_row = g_row + 1;
                    const g = inkling2.cpu_oracle.mxfp8DotF64(
                        xm,
                        w13_fp8[g_row * H ..][0..H],
                        w13_scale[g_row * (H / 32) ..][0 .. H / 32],
                    );
                    const u = inkling2.cpu_oracle.mxfp8DotF64(
                        xm,
                        w13_fp8[u_row * H ..][0..H],
                        w13_scale[u_row * (H / 32) ..][0 .. H / 32],
                    );
                    mid_ref[(m * K + s) * I + idx] = inkling2.cpu_oracle.softcappedSwigluScalar(g, u, 4.0, 25.0);
                }
            }
        }
        var out_ref: [M * H]f32 = @splat(0.0);
        for (0..M) |m| {
            for (0..H) |r| {
                var acc: f64 = 0.0;
                for (0..K) |s| {
                    const e = exp_ids[m * K + s];
                    const w_row = e * H + r;
                    const d = inkling2.cpu_oracle.mxfp8DotF64(
                        mid_ref[(m * K + s) * I ..][0..I],
                        w2_fp8[w_row * I ..][0..I],
                        w2_scale[w_row * (I / 32) ..][0 .. I / 32],
                    );
                    acc += @as(f64, d) * @as(f64, exp_w[m * K + s]);
                }
                out_ref[m * H + r] = @floatCast(acc);
            }
        }

        var x_buf = try device.allocShared(x_host.len * 4);
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, &x_host);
        var w13p_buf = try device.allocShared(w13_fp8.len);
        defer w13p_buf.deinit();
        try w13p_buf.writeSlice(u8, w13_fp8);
        var w13s_buf = try device.allocShared(w13_scale.len);
        defer w13s_buf.deinit();
        try w13s_buf.writeSlice(u8, w13_scale);
        var w2p_buf = try device.allocShared(w2_fp8.len);
        defer w2p_buf.deinit();
        try w2p_buf.writeSlice(u8, w2_fp8);
        var w2s_buf = try device.allocShared(w2_scale.len);
        defer w2s_buf.deinit();
        try w2s_buf.writeSlice(u8, w2_scale);
        var ids_buf = try device.allocShared(exp_ids.len * 4);
        defer ids_buf.deinit();
        try ids_buf.writeSlice(u32, &exp_ids);
        var wts_buf = try device.allocShared(exp_w.len * 4);
        defer wts_buf.deinit();
        try wts_buf.writeSlice(f32, &exp_w);
        var mid_buf = try device.allocShared(M * K * I * 4);
        defer mid_buf.deinit();
        var out_buf = try device.allocShared(M * H * 4);
        defer out_buf.deinit();

        const moe_p = inkling2.metal_kernels.MoeParams{
            .m = M,
            .hidden = H,
            .inter = I,
            .top_k = K,
            .gate_cap = 4.0,
            .up_cap = 25.0,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try enc.dispatchThreadgroups(
            &kernels.mxfp8_moe_gate_up_swiglu,
            .{ (I + 3) / 4, M * K, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &x_buf, .index = 0 },
                .{ .buffer = &w13p_buf, .index = 1 },
                .{ .buffer = &w13s_buf, .index = 2 },
                .{ .buffer = &ids_buf, .index = 3 },
                .{ .buffer = &mid_buf, .index = 4 },
            },
            &.{metal.BytesBinding.fromValue(inkling2.metal_kernels.MoeParams, &moe_p, 5)},
        );
        try enc.dispatchThreadgroups(
            &kernels.mxfp8_moe_down_combine,
            .{ (H + 3) / 4, M, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &mid_buf, .index = 0 },
                .{ .buffer = &w2p_buf, .index = 1 },
                .{ .buffer = &w2s_buf, .index = 2 },
                .{ .buffer = &ids_buf, .index = 3 },
                .{ .buffer = &wts_buf, .index = 4 },
                .{ .buffer = &out_buf, .index = 5 },
            },
            &.{metal.BytesBinding.fromValue(inkling2.metal_kernels.MoeParams, &moe_p, 6)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test");

        const gpu_out = try out_buf.asSliceConst(f32);
        for (out_ref, gpu_out) |ref_v, gpu_v| {
            try std.testing.expectApproxEqRel(ref_v, gpu_v, 1e-4);
        }
    }
}

test "inkling2: fused MoE reduction and batched ShortConv preserve BF16 output and per-slot state" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try inkling2.Inkling2KernelLib.init(&device);
    defer kernels.deinit();
    const mk = inkling2.metal_kernels;
    const H = 2304;
    const K = 8;
    const slots = [_]u32{ 7, 0, 4, 6, 2, 1, 5, 3 };
    const stride = 3 * H + 64;

    var down = try device.allocShared(slots.len * K * H * 2);
    defer down.deinit();
    var expert = try device.allocShared(slots.len * K * 4);
    defer expert.deinit();
    var weight = try device.allocShared(H * 4 * 2);
    defer weight.deinit();
    var residual = try device.allocShared(slots.len * H * 2);
    defer residual.deinit();
    var ids = try device.allocShared(slots.len * 4);
    defer ids.deinit();
    var reduced = try device.allocShared(slots.len * H * 2);
    defer reduced.deinit();
    var ref_state = try device.allocShared(slots.len * stride * 4);
    defer ref_state.deinit();
    var fused_state = try device.allocShared(slots.len * stride * 4);
    defer fused_state.deinit();
    var ref_out = try device.allocShared(slots.len * H * 2);
    defer ref_out.deinit();
    var fused_out = try device.allocShared(slots.len * H * 2);
    defer fused_out.deinit();

    try ids.writeSlice(u32, &slots);
    for ([_]*metal.Buffer{ &down, &weight, &residual }) |buf| {
        for (try buf.asSliceMut(u16), 0..) |*v, i| {
            v.* = core.Bf16.fromF32(@as(f32, @floatFromInt((i * 43) % 127)) * 0.031 - 1.8).bits;
        }
    }
    for (try expert.asSliceMut(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 23 + 1)) * 0.079;
    for (try ref_state.asSliceMut(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 89)) * 0.013 - 0.5;
    @memcpy(try fused_state.asSliceMut(f32), try ref_state.asSliceConst(f32));

    for ([_]usize{ slots.len, 3 }) |m| {
        const moe = mk.MoeParams{ .m = @intCast(m), .hidden = H, .inter = 1152, .top_k = K, .gate_cap = 4, .up_cap = 25 };
        const sc = mk.ShortConvBatchedParams{ .m = @intCast(m), .channels = H, .sconv_slot_stride_elems = stride, .add_residual = 1 };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try enc.dispatchThreads(&kernels.moe_weighted_reduce_bf16_io.?, .{ H / 4, m, 1 }, .{ 256, 1, 1 }, &.{
            .{ .buffer = &down, .index = 0 },
            .{ .buffer = &expert, .index = 1 },
            .{ .buffer = &reduced, .index = 2 },
        }, &.{metal.BytesBinding.fromValue(mk.MoeParams, &moe, 3)});
        enc.memoryBarrier();
        try enc.dispatchThreads(&kernels.short_conv_seq_fused_batched_bf16_io.?, .{ H, m, 1 }, .{ 64, 1, 1 }, &.{
            .{ .buffer = &reduced, .index = 0 },
            .{ .buffer = &ref_state, .index = 1 },
            .{ .buffer = &weight, .index = 2 },
            .{ .buffer = &residual, .index = 3 },
            .{ .buffer = &ref_out, .index = 4 },
            .{ .buffer = &ids, .index = 5 },
        }, &.{metal.BytesBinding.fromValue(mk.ShortConvBatchedParams, &sc, 6)});
        try enc.dispatchThreads(&kernels.moe_reduce8_short_conv_batched_bf16_io.?, .{ H / 4, m, 1 }, .{ 64, 1, 1 }, &.{
            .{ .buffer = &down, .index = 0 },
            .{ .buffer = &fused_state, .index = 1 },
            .{ .buffer = &weight, .index = 2 },
            .{ .buffer = &residual, .index = 3 },
            .{ .buffer = &fused_out, .index = 4 },
            .{ .buffer = &ids, .index = 5 },
            .{ .buffer = &expert, .index = 7 },
        }, &.{metal.BytesBinding.fromValue(mk.ShortConvBatchedParams, &sc, 6)});
        enc.end();
        _ = try cmd.commitAndWait(null, "inkling2_moe_short_conv_parity");
        try std.testing.expectEqualSlices(u16, try ref_out.asSliceConst(u16), try fused_out.asSliceConst(u16));
        try std.testing.expectEqualSlices(u32, try ref_state.asSliceConst(u32), try fused_state.asSliceConst(u32));
    }
}

test "inkling2: Metal 4 BlockAttentionResidual, ShortConv, DynamicShortConv, and Router match CPU oracle" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try inkling2.Inkling2KernelLib.init(&device);
    defer kernels.deinit();

    // 1. BlockAttentionResidual parity
    {
        const dim: usize = 64;
        var b0: [dim]f32 = undefined;
        var b1: [dim]f32 = undefined;
        var part: [dim]f32 = undefined;
        var q: [dim]f32 = undefined;
        for (0..dim) |i| {
            b0[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.05;
            b1[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 64)) - 32)) * 0.04;
            part[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 64)) - 30)) * 0.06;
            q[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 19)) - 9)) * 0.1;
        }
        var b0_n: [dim]f32 = undefined;
        var b1_n: [dim]f32 = undefined;
        inkling2.cpu_oracle.rmsNormRef(&b0, null, 1e-6, &b0_n);
        inkling2.cpu_oracle.rmsNormRef(&b1, null, 1e-6, &b1_n);

        const states = [_][]const f32{ &b0_n, &b1_n, &part };
        var ref_out: [dim]f32 = undefined;
        inkling2.cpu_oracle.blockAttnResidualRef(&states, &q, false, &ref_out);

        var blocks_buf = try device.allocShared(2 * dim * 4);
        defer blocks_buf.deinit();
        const bs = try blocks_buf.asSliceMut(f32);
        @memcpy(bs[0..dim], &b0_n);
        @memcpy(bs[dim .. 2 * dim], &b1_n);

        var part_buf = try device.allocShared(dim * 4);
        defer part_buf.deinit();
        try part_buf.writeSlice(f32, &part);
        var q_buf = try device.allocShared(dim * 4);
        defer q_buf.deinit();
        try q_buf.writeSlice(f32, &q);
        var out_buf = try device.allocShared(dim * 4);
        defer out_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeBlockAttnResidual(&enc, &blocks_buf, 0, &part_buf, 0, &q_buf, 0, &out_buf, 0, .{
            .m = 1,
            .dim = dim,
            .block_stride_elems = dim,
            .num_blocks = 2,
            .has_partial = 1,
            .num_queries = 1,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cmd.commitAndWait(null, "test");

        const gpu_out = try out_buf.asSliceConst(f32);
        for (ref_out, gpu_out) |rv, gv| {
            try std.testing.expectApproxEqAbs(rv, gv, 1e-5);
        }
    }

    // 2. Static & Dynamic ShortConvolution multi-token parity
    {
        const M: usize = 3;
        const H_heads: usize = 2;
        const HD: usize = 16;
        const C: usize = H_heads * HD;

        var x: [M * C]f32 = undefined;
        for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.1;
        var w_bf16: [C * 4]u16 = undefined;
        var w_f32: [C * 4]f32 = undefined;
        for (0..C * 4) |i| {
            const fv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
            w_bf16[i] = core.Bf16.fromF32(fv).bits;
            w_f32[i] = (core.Bf16{ .bits = w_bf16[i] }).toF32();
        }
        var state_ref: [3 * C]f32 = @splat(0.0);
        var out_ref: [M * C]f32 = undefined;
        for (0..M) |m| {
            inkling2.cpu_oracle.shortConvStepRef(x[m * C ..][0..C], &state_ref, &w_f32, C, out_ref[m * C ..][0..C]);
        }

        var x_buf = try device.allocShared(x.len * 4);
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, &x);
        var st_buf = try device.allocShared(3 * C * 4);
        defer st_buf.deinit();
        @memset(try st_buf.asSliceMut(f32), 0.0);
        var w_buf = try device.allocShared(w_bf16.len * 2);
        defer w_buf.deinit();
        try w_buf.writeSlice(u16, &w_bf16);
        var out_buf = try device.allocShared(M * C * 4);
        defer out_buf.deinit();
        var snap_buf = try device.allocShared(M * 3 * C * 4);
        defer snap_buf.deinit();

        const p = inkling2.metal_kernels.ShortConvParams{ .m = M, .channels = C, .save_per_token = 1 };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try enc.dispatchThreads(
            &kernels.short_conv_seq,
            .{ C, 1, 1 },
            .{ C, 1, 1 },
            &.{
                .{ .buffer = &x_buf, .index = 0 },
                .{ .buffer = &st_buf, .index = 1 },
                .{ .buffer = &w_buf, .index = 2 },
                .{ .buffer = &out_buf, .index = 3 },
                .{ .buffer = &snap_buf, .index = 4 },
            },
            &.{metal.BytesBinding.fromValue(inkling2.metal_kernels.ShortConvParams, &p, 5)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test");

        const gpu_out = try out_buf.asSliceConst(f32);
        for (out_ref, gpu_out) |rv, gv| {
            try std.testing.expectApproxEqAbs(rv, gv, 1e-5);
        }
        const gpu_st = try st_buf.asSliceConst(f32);
        for (state_ref, gpu_st) |rv, gv| {
            try std.testing.expectApproxEqAbs(rv, gv, 1e-6);
        }
    }

    // 3. MoE Router Top-K parity
    {
        const E: usize = 128;
        const K: usize = 4;
        const M = 3;
        var logits: [M * E]f32 = @splat(std.math.nan(f32));
        var bias: [E]f32 = undefined;
        for (0..E) |i| {
            logits[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 31)) - 15)) * 0.15;
            bias[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 13)) - 6)) * 0.03;
        }
        logits[E + 96] = 0;
        logits[E + 64] = 0;
        bias[64] = -std.math.floatMax(f32);
        bias[96] = -std.math.floatMax(f32);
        var ref_ids: [M * K]u32 = undefined;
        var ref_w: [M * K]f32 = undefined;
        for (0..M) |i| {
            inkling2.cpu_oracle.routeTopKRef(logits[i * E ..][0..E], &bias, K, 8.0, ref_ids[i * K ..][0..K], ref_w[i * K ..][0..K]);
        }
        try std.testing.expectEqualSlices(u32, &.{ 64, 96, 0, 1, 0, 1, 2, 3 }, ref_ids[K..]);
        try std.testing.expectEqualSlices(f32, &.{ 4, 4, 0, 0, 0, 0, 0, 0 }, ref_w[K..]);

        var l_buf = try device.allocShared(M * E * 4);
        defer l_buf.deinit();
        try l_buf.writeSlice(f32, &logits);
        var b_buf = try device.allocShared(E * 4);
        defer b_buf.deinit();
        try b_buf.writeSlice(f32, &bias);
        var ids_buf = try device.allocShared(M * K * 4);
        defer ids_buf.deinit();
        var w_buf = try device.allocShared(M * K * 4);
        defer w_buf.deinit();

        const rp = inkling2.metal_kernels.RouterParams{ .m = M, .num_experts = E, .top_k = K, .route_scale = 8.0 };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try enc.dispatchThreadgroups(
            &kernels.moe_router_topk,
            .{ M, 1, 1 },
            .{ 32, 1, 1 },
            &.{
                .{ .buffer = &l_buf, .index = 0 },
                .{ .buffer = &b_buf, .index = 1 },
                .{ .buffer = &ids_buf, .index = 2 },
                .{ .buffer = &w_buf, .index = 3 },
            },
            &.{metal.BytesBinding.fromValue(inkling2.metal_kernels.RouterParams, &rp, 4)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test");

        try std.testing.expectEqualSlices(u32, &ref_ids, try ids_buf.asSliceConst(u32));
        for (ref_w, try w_buf.asSliceConst(f32)) |rv, gv| {
            try std.testing.expectApproxEqAbs(rv, gv, 1e-5);
        }
    }
}

test "inkling2: MoE grouping preserves input order across mixed-precision expert chunks" {
    const Params = inkling2.metal_kernels.MoeGroupParams;
    const Meta = inkling2.metal_kernels.MoeChunkMeta;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try inkling2.Inkling2KernelLib.init(&device);
    defer kernels.deinit();
    const experts = 128;
    const k = 8;
    const max_pairs = 63 * k;
    var ids = try device.allocShared(max_pairs * @sizeOf(u32));
    defer ids.deinit();
    var sorted = try device.allocShared(max_pairs * @sizeOf(u32));
    defer sorted.deinit();
    var lo = try device.allocShared(max_pairs * @sizeOf(Meta));
    defer lo.deinit();
    var hi = try device.allocShared(max_pairs * @sizeOf(Meta));
    defer hi.deinit();
    var w13 = try device.allocShared(32);
    defer w13.deinit();
    var w2 = try device.allocShared(32);
    defer w2.deinit();

    // Expert 127 sees every token. Expert 0 always splits into four rows plus a singleton.
    const routes = try ids.asSliceMut(u32);
    for (0..max_pairs) |i| {
        routes[i] = switch (i % k) {
            0 => 127,
            1 => if (i / k < 5) 0 else 1,
            else => @intCast(2 + ((i / k) * 5 + i % k) % 125),
        };
    }
    for ([_]usize{ 5, 8, 9, 32, 63 }) |m| {
        const params = Params{ .m = @intCast(m), .num_experts = experts, .top_k = k, .w13_n_tiles = 288, .w2_n_tiles = 576 };
        var expected: [max_pairs]u32 = undefined;
        var count: usize = 0;
        for (0..experts) |expert| {
            for (routes[0 .. m * k], 0..) |e, mt| {
                if (e == expert) {
                    expected[count] = @intCast(mt);
                    count += 1;
                }
            }
        }
        try std.testing.expectEqual(m * k, count);
        const pipes = [_]?metal.Pipeline{ kernels.moe_group_tokens, kernels.moe_group_tokens_split, kernels.moe_group_tokens_v8, kernels.moe_group_tokens_v8_split };
        for (pipes, 0..) |maybe_pipe, index| {
            const pipe = maybe_pipe orelse continue;
            const off: u32 = @intCast(index % 2);
            for (0..3) |_| {
                @memset(try sorted.asSliceMut(u32), std.math.maxInt(u32));
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                const bindings = [_]metal.BufferBinding{
                    .{ .buffer = &ids, .index = 0 },
                    .{ .buffer = &sorted, .index = 1 },
                    .{ .buffer = &lo, .index = 2 },
                    .{ .buffer = &w13, .index = 3 + off },
                    .{ .buffer = &w2, .index = 4 + off },
                    .{ .buffer = &hi, .index = 3 },
                };
                try enc.dispatchThreadgroups(&pipe, .{ 1, 1, 1 }, .{ 256, 1, 1 }, bindings[0 .. 5 + off], &.{metal.BytesBinding.fromValue(Params, &params, 5 + off)});
                enc.end();
                _ = try cmd.commitAndWait(null, "inkling stable expert chunks");
                try std.testing.expectEqualSlices(u32, expected[0..count], (try sorted.asSliceConst(u32))[0..count]);
            }
        }
    }
}

test "inkling2: native chat formatter and output parser" {
    const allocator = std.testing.allocator;
    const msgs = [_]refract.serve.template.ChatMessage{
        .{ .role = .user, .content = "What is 2+2?" },
    };
    const formatted = try inkling2.chat_format.formatMessages(allocator, &msgs, .{ .reasoning_effort = "low" });
    defer allocator.free(formatted);
    try std.testing.expect(std.mem.indexOf(u8, formatted, "Thinking effort level: 0.2<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, formatted, "<|message_user|><|content_text|>What is 2+2?<|end_message|>") != null);

    const raw = "<|message_model|><|content_thinking|>2+2 is 4.<|end_message|><|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>";
    var parsed = try inkling2.chat_format.parseAssistantOutput(allocator, raw);
    defer parsed.deinit(allocator);
    try std.testing.expectEqualStrings("2+2 is 4.", parsed.reasoning_content);
    try std.testing.expectEqualStrings("4", parsed.content);
    try std.testing.expectEqual(@as(usize, 0), parsed.tool_calls.len);
}

test "inkling2: HINT8 unembed masks forbidden specials before argmax and top-k reductions" {
    const hint8 = inkling2.hint8;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try inkling2.Inkling2KernelLib.init(&device);
    defer kernels.deinit();
    const hk = &kernels.hint8.?;
    const n = 200_058;
    const k = 256;
    const m_max = 17;
    var x = try device.allocShared(m_max * k * 4);
    defer x.deinit();
    var w = try device.allocShared(n * k);
    defer w.deinit();
    var scales = try device.allocShared(n * 4);
    defer scales.deinit();
    const xs = try x.asSliceMut(f32);
    @memset(xs, 0);
    for (0..m_max) |i| xs[i * k] = 16 * hint8.hadamardSignF32(0, hint8.HINT8_SEED);
    const ws = try w.asSliceMut(i8);
    @memset(ws, 0);
    const scale_values = try scales.asSliceMut(f32);
    @memset(scale_values, 1);
    scale_values[199_999] = std.math.nan(f32);
    scale_values[200_055] = std.math.inf(f32);
    // Both winners are in the last tile. Give top-2 a second nonzero tile maximum
    // so the thousands of zero tiles do not trigger the dense tie fallback.
    ws[42 * k] = 6;
    ws[199_998 * k] = 10;
    ws[199_999 * k] = 1;
    ws[200_055 * k] = 1;
    ws[200_056 * k] = 9;
    ws[200_057 * k] = 8;
    ws[200_004 * k] = 7;
    const mat = hint8.Hint8MatrixView{ .weights = &w, .scales = &scales, .rows = n, .cols = k, .is_per_channel = true, .seed = hint8.HINT8_SEED };
    var act = try device.allocShared(m_max * k * 4);
    defer act.deinit();
    const partial_bytes = std.mem.alignForward(usize, m_max * ((n + 63) / 64) * 4, 256);
    var partial = try device.allocShared(3 * partial_bytes);
    defer partial.deinit();
    var ids = try device.allocShared(m_max * 2 * 4);
    defer ids.deinit();
    var vals = try device.allocShared(m_max * 2 * 4);
    defer vals.deinit();
    var flags = try device.allocShared(m_max * 4);
    defer flags.deinit();
    var logits = try device.allocShared(m_max * n * 4);
    defer logits.deinit();
    const rows = try logits.asSliceMut(f32);
    @memset(rows, 0);
    for (0..m_max) |i| {
        rows[i * n + 42] = 6;
        rows[i * n + 199_998] = 10;
        rows[i * n + 199_999] = std.math.nan(f32);
        rows[i * n + 200_055] = std.math.inf(f32);
        rows[i * n + 200_056] = 9;
        rows[i * n + 200_057] = 8;
        rows[i * n + 200_004] = 7;
    }
    for ([_]u32{ 17, 1, 4, 12 }) |m| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        if (m <= 16) {
            hk.encodeHint8LmHeadArgmax(&enc, &x, 0, &act, 0, mat, &partial, 0, &partial, partial_bytes, &partial, 2 * partial_bytes, &ids, 0, &vals, 0, &flags, 0, m, 0, 0);
        } else {
            kernels.encodeArgmaxRows(&enc, &logits, 0, &ids, 0, &vals, 0, &flags, 0, m, n, 0);
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "inkling greedy output mask");
        for (0..m) |i| {
            try std.testing.expectEqual(@as(u32, 0), (try flags.asSliceConst(u32))[i]);
            try std.testing.expectEqual(@as(u32, 200_057), (try ids.asSliceConst(u32))[i]);
            try std.testing.expectEqual(@as(f32, 8), (try vals.asSliceConst(f32))[i]);
        }
        if (m > 1 and m <= 16 and !hk.supports_nax) continue;
        var top_cmd = try device.beginCommandBuffer();
        defer top_cmd.deinit();
        var top_enc = try top_cmd.beginComputeEncoder();
        if (m <= 16) {
            try std.testing.expect(hk.encodeHint8LmHeadTopkSumexp(
                &top_enc,
                &x,
                0,
                &act,
                0,
                mat,
                &logits,
                0,
                &partial,
                0,
                &partial,
                partial_bytes,
                &ids,
                0,
                &vals,
                0,
                &flags,
                0,
                &partial,
                2 * partial_bytes,
                m,
                2,
                1,
                0,
            ));
        } else {
            kernels.encodeTopkSumexpRows(&top_enc, &logits, 0, &ids, 0, &vals, 0, &flags, 0, &partial, 2 * partial_bytes, m, n, 2, 1);
        }
        top_enc.end();
        _ = try top_cmd.commitAndWait(null, "inkling top-k output mask");
        const sum_exp = (try partial.asSliceConst(f32))[2 * partial_bytes / 4 ..];
        const expected = 1.0 + @exp(@as(f32, -1)) + @exp(@as(f32, -2)) + (n - 52 - 3) * @exp(@as(f32, -8));
        for (0..m) |i| {
            try std.testing.expectEqual(@as(u32, 0), (try flags.asSliceConst(u32))[i]);
            try std.testing.expectEqualSlices(u32, &.{ 200_057, 200_004 }, (try ids.asSliceConst(u32))[2 * i ..][0..2]);
            try std.testing.expectEqualSlices(f32, &.{ 8, 7 }, (try vals.asSliceConst(f32))[2 * i ..][0..2]);
            try std.testing.expectApproxEqAbs(expected, sum_exp[i], 4e-3);
        }
    }

    // The same nonfinite values on eligible tokens must still raise the error flag.
    scale_values[200_004] = std.math.nan(f32);
    rows[200_057] = std.math.inf(f32);
    var control_cmd = try device.beginCommandBuffer();
    defer control_cmd.deinit();
    var control = try control_cmd.beginComputeEncoder();
    hk.encodeHint8LmHeadArgmax(&control, &x, 0, &act, 0, mat, &partial, 0, &partial, partial_bytes, &partial, 2 * partial_bytes, &ids, 0, &vals, 0, &flags, 0, 1, 0, 0);
    kernels.encodeArgmaxRows(&control, &logits, 0, &ids, 0, &vals, 0, &flags, 0, 1, n, 1);
    control.end();
    _ = try control_cmd.commitAndWait(null, "inkling unmasked nonfinite logits");
    try std.testing.expectEqualSlices(u32, &.{ 1, 1 }, (try flags.asSliceConst(u32))[0..2]);
}

test "inkling2: Metal 4 HINT8-PC & HINT8-B256 projections and lm_head match CPU oracle at dispatch boundaries" {
    const allocator = std.testing.allocator;
    const hint8 = inkling2.hint8;

    var device = try metal.Device.initDefault();
    defer device.deinit();

    var hk = try hint8.Hint8KernelLib.init(&device);
    defer hk.deinit();

    const K: usize = 512;
    const N: usize = 256;
    const MAX_M: usize = 256;

    var rng = std.Random.DefaultPrng.init(0x5245_4652_0001);
    const rand = rng.random();

    const w_bf16 = try allocator.alloc(u16, N * K);
    defer allocator.free(w_bf16);
    const w_f32 = try allocator.alloc(f32, N * K);
    defer allocator.free(w_f32);
    for (0..N * K) |i| {
        const v = (rand.float(f32) * 2.0 - 1.0) * 0.5;
        const b = core.Bf16.fromF32(v);
        w_bf16[i] = b.bits;
        w_f32[i] = b.toF32();
    }

    // 1. GPU BF16 -> HINT8-PC conversion exact parity vs CPU packer
    const cpu_pc = try hint8.packHint8PcCpu(allocator, w_f32, N, K, hint8.HINT8_SEED);
    defer allocator.free(cpu_pc.weights);
    defer allocator.free(cpu_pc.scales);

    var w_bf16_buf = try device.allocShared(N * K * 2);
    defer w_bf16_buf.deinit();
    try w_bf16_buf.writeSlice(u16, w_bf16);

    var w_pc_buf = try device.allocShared(N * K);
    defer w_pc_buf.deinit();
    var s_pc_buf = try device.allocShared(N * 4);
    defer s_pc_buf.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        hk.encodeConvertBf16ToHint8(&enc, &w_bf16_buf, 0, &w_pc_buf, 0, &s_pc_buf, 0, @intCast(N), @intCast(K), true, hint8.HINT8_SEED);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_convert_hint8_pc");
    }

    const gpu_pc_w = try w_pc_buf.asSliceConst(i8);
    const gpu_pc_s = try s_pc_buf.asSliceConst(f32);
    for (cpu_pc.scales, gpu_pc_s) |cs, gs| {
        try std.testing.expectApproxEqRel(cs, gs, 1e-5);
    }
    var diff_i8_count: usize = 0;
    for (cpu_pc.weights, gpu_pc_w) |cw, gw| {
        const d = @abs(@as(i32, cw) - @as(i32, gw));
        try std.testing.expect(d <= 1);
        if (d != 0) diff_i8_count += 1;
    }
    try std.testing.expect(diff_i8_count * 1000 <= N * K);

    // Also test GPU BF16 -> HINT8-B256 conversion
    const cpu_b256 = try hint8.packHint8B256Cpu(allocator, w_f32, N, K, hint8.HINT8_SEED);
    defer allocator.free(cpu_b256.weights);
    defer allocator.free(cpu_b256.scales);

    var w_b256_buf = try device.allocShared(N * K);
    defer w_b256_buf.deinit();
    var s_b256_buf = try device.allocShared((K / 256) * N * 4);
    defer s_b256_buf.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        hk.encodeConvertBf16ToHint8(&enc, &w_bf16_buf, 0, &w_b256_buf, 0, &s_b256_buf, 0, @intCast(N), @intCast(K), false, hint8.HINT8_SEED);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_convert_hint8_b256");
    }
    for (cpu_b256.scales, try s_b256_buf.asSliceConst(f32)) |cs, gs| {
        try std.testing.expectApproxEqRel(cs, gs, 1e-5);
    }

    // 2. Single-matrix HINT8-PC & HINT8-B256
    const x_all = try allocator.alloc(f32, MAX_M * K);
    defer allocator.free(x_all);
    const x_all_bf16 = try allocator.alloc(u16, MAX_M * K);
    defer allocator.free(x_all_bf16);
    for (0..MAX_M * K) |i| {
        const v = (rand.float(f32) * 2.0 - 1.0) * 1.25;
        const b = core.Bf16.fromF32(v);
        x_all_bf16[i] = b.bits;
        x_all[i] = b.toF32();
    }

    var x_f32_buf = try device.allocShared(MAX_M * K * 4);
    defer x_f32_buf.deinit();
    try x_f32_buf.writeSlice(f32, x_all);

    var x_bf16_buf = try device.allocShared(MAX_M * K * 2);
    defer x_bf16_buf.deinit();
    try x_bf16_buf.writeSlice(u16, x_all_bf16);

    var act_buf = try device.allocShared(@max(MAX_M * K * 4, 16 * K * 2));
    defer act_buf.deinit();
    var act_s_buf = try device.allocShared((K / 256) * MAX_M * 4);
    defer act_s_buf.deinit();
    var out_f32_buf = try device.allocShared(MAX_M * N * 4);
    defer out_f32_buf.deinit();
    var out_bf16_buf = try device.allocShared(MAX_M * N * 2);
    defer out_bf16_buf.deinit();

    const ref_out = try allocator.alloc(f32, MAX_M * N);
    defer allocator.free(ref_out);

    const pc_mat = hint8.Hint8MatrixView{
        .weights = &w_pc_buf,
        .scales = &s_pc_buf,
        .rows = N,
        .cols = K,
        .is_per_channel = true,
        .seed = hint8.HINT8_SEED,
    };
    const b256_mat = hint8.Hint8MatrixView{
        .weights = &w_b256_buf,
        .scales = &s_b256_buf,
        .rows = N,
        .cols = K,
        .is_per_channel = false,
        .seed = hint8.HINT8_SEED,
    };

    const test_ms = [_]usize{ 1, 4, 8, 12, 16, 17, 32, 33, 64, 256 };
    for (test_ms) |m| {
        try hint8.matmulHint8CpuOracle(allocator, x_all[0 .. m * K], gpu_pc_w, gpu_pc_s, ref_out[0 .. m * N], m, N, K, true, hint8.HINT8_SEED, 0.0);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            hk.encodePrepActAuto(&enc, &x_f32_buf, 0, false, &act_buf, 0, &act_s_buf, 0, @intCast(m), @intCast(K), true, hint8.HINT8_SEED);
            enc.memoryBarrier();
            hk.encodeHint8Linear(&enc, &act_buf, 0, &act_s_buf, 0, pc_mat, &out_f32_buf, 0, false, @intCast(m), true, 0.0);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_pc_f32");
        }
        const gpu_out = (try out_f32_buf.asSliceConst(f32))[0 .. m * N];
        const tol: f32 = if (m <= 8) 5e-4 else if (m <= 32) 5e-2 else 0.35;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (ref_out[0 .. m * N], gpu_out) |rv, gv| {
            const err = @abs(rv - gv);
            try std.testing.expect(err < tol or err < @abs(rv) * 0.05);
            sum_sq_err += @as(f64, err) * @as(f64, err);
            sum_sq_ref += @as(f64, rv) * @as(f64, rv);
        }
        const rel_rms = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        const max_rel_rms: f64 = if (m <= 8) 1e-4 else if (m <= 32) 2e-3 else 0.015;
        try std.testing.expect(rel_rms < max_rel_rms);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            hk.encodePrepActAuto(&enc, &x_bf16_buf, 0, true, &act_buf, 0, &act_s_buf, 0, @intCast(m), @intCast(K), true, hint8.HINT8_SEED);
            enc.memoryBarrier();
            hk.encodeHint8Linear(&enc, &act_buf, 0, &act_s_buf, 0, pc_mat, &out_bf16_buf, 0, true, @intCast(m), true, 0.0);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_pc_bf16");
        }
        const gpu_bf16 = (try out_bf16_buf.asSliceConst(u16))[0 .. m * N];
        var bf_sq_err: f64 = 0.0;
        for (ref_out[0 .. m * N], gpu_bf16) |rv, gb| {
            const gv = (core.Bf16{ .bits = gb }).toF32();
            const d = @as(f64, rv - gv);
            bf_sq_err += d * d;
        }
        try std.testing.expect(@sqrt(bf_sq_err / @max(sum_sq_ref, 1e-12)) < 0.02);

        if (m == 1 or m == 8 or m == 12 or m == 64) {
            try hint8.matmulHint8CpuOracle(allocator, x_all[0 .. m * K], try w_b256_buf.asSliceConst(i8), try s_b256_buf.asSliceConst(f32), ref_out[0 .. m * N], m, N, K, false, hint8.HINT8_SEED, 0.0);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            hk.encodePrepActAuto(&enc, &x_f32_buf, 0, false, &act_buf, 0, &act_s_buf, 0, @intCast(m), @intCast(K), false, hint8.HINT8_SEED);
            enc.memoryBarrier();
            hk.encodeHint8Linear(&enc, &act_buf, 0, &act_s_buf, 0, b256_mat, &out_f32_buf, 0, false, @intCast(m), true, 0.0);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_b256_f32");
            const g256 = (try out_f32_buf.asSliceConst(f32))[0 .. m * N];
            var b_err: f64 = 0.0;
            var b_ref: f64 = 0.0;
            for (ref_out[0 .. m * N], g256) |rv, gv| {
                const d = @as(f64, rv - gv);
                b_err += d * d;
                b_ref += @as(f64, rv) * @as(f64, rv);
            }
            try std.testing.expect(@sqrt(b_err / @max(b_ref, 1e-12)) < max_rel_rms);
        }
    }

    // 3. Test Stacked-4 HINT8-PC Bank
    {
        const s_rows = [_]usize{ 96, 32, 96, 24 };
        const plan = hint8.Hint8Bank.planBankOffsets(K, &s_rows, true);
        var bw_buf = try device.allocShared(plan.weight_bytes);
        defer bw_buf.deinit();
        var bs_buf = try device.allocShared(plan.scale_bytes);
        defer bs_buf.deinit();

        const bw_dst = try bw_buf.asSliceMut(i8);
        const bs_dst = try bs_buf.asSliceMut(f32);
        @memset(bs_dst, 0.0);
        var src_r: usize = 0;
        for (s_rows, 0..) |sr, si| {
            @memcpy(bw_dst[@intCast(plan.weight_offsets[si])..][0 .. sr * K], gpu_pc_w[src_r * K ..][0 .. sr * K]);
            @memcpy(bs_dst[plan.scale_elem_offsets[si]..][0..sr], gpu_pc_s[src_r..][0..sr]);
            src_r += sr;
        }

        const bank_view = hint8.Hint8BankView{
            .weights = &bw_buf,
            .scales = &bs_buf,
            .num_slices = 4,
            .cols = K,
            .slice_rows = plan.slice_rows,
            .weight_offsets = plan.weight_offsets,
            .scale_offsets = plan.scale_offsets,
            .scale_elem_offsets = plan.scale_elem_offsets,
            .is_per_channel = true,
            .seed = hint8.HINT8_SEED,
        };

        var o0 = try device.allocShared(MAX_M * s_rows[0] * 4);
        defer o0.deinit();
        var o1 = try device.allocShared(MAX_M * s_rows[1] * 4);
        defer o1.deinit();
        var o2 = try device.allocShared(MAX_M * s_rows[2] * 4);
        defer o2.deinit();
        var o3 = try device.allocShared(MAX_M * s_rows[3] * 4);
        defer o3.deinit();

        const stacked_ms = [_]usize{ 1, 4, 12, 17, 32, 128 };
        for (stacked_ms) |m| {
            try hint8.matmulHint8CpuOracle(allocator, x_all[0 .. m * K], gpu_pc_w[0 .. 248 * K], gpu_pc_s[0..248], ref_out[0 .. m * 248], m, 248, K, true, hint8.HINT8_SEED, 0.0);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            hk.encodePrepActAuto(&enc, &x_f32_buf, 0, false, &act_buf, 0, &act_s_buf, 0, @intCast(m), @intCast(K), true, hint8.HINT8_SEED);
            enc.memoryBarrier();
            hk.encodeHint8Stacked(
                &enc,
                &act_buf,
                0,
                &act_s_buf,
                0,
                bank_view,
                .{
                    .{ .buf = &o0, .offset = 0 },
                    .{ .buf = &o1, .offset = 0 },
                    .{ .buf = &o2, .offset = 0 },
                    .{ .buf = &o3, .offset = 0 },
                },
                false,
                @intCast(m),
                m != 17,
                false,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_stacked4");

            const outs_s = [4][]const f32{
                try o0.asSliceConst(f32),
                try o1.asSliceConst(f32),
                try o2.asSliceConst(f32),
                try o3.asSliceConst(f32),
            };
            var sq_e: f64 = 0.0;
            var sq_r: f64 = 0.0;
            var col_off: usize = 0;
            for (s_rows, 0..) |sr, si| {
                for (0..m) |mi| {
                    for (0..sr) |ci| {
                        const rv = ref_out[mi * 248 + col_off + ci];
                        const gv = outs_s[si][mi * sr + ci];
                        const d = @as(f64, rv - gv);
                        sq_e += d * d;
                        sq_r += @as(f64, rv) * @as(f64, rv);
                    }
                }
                col_off += sr;
            }
            const max_r: f64 = if (m <= 8) 1e-4 else if (m <= 32) 2e-3 else 0.015;
            try std.testing.expect(@sqrt(sq_e / @max(sq_r, 1e-12)) < max_r);
        }

        // 3b. Inline-FWHT m = 1 stacked4 (F32 & BF16-IO) & single-matrix parity
        {
            try hint8.matmulHint8CpuOracle(allocator, x_all[0..K], gpu_pc_w[0 .. 248 * K], gpu_pc_s[0..248], ref_out[0..248], 1, 248, K, true, hint8.HINT8_SEED, 0.0);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            hk.encodeHint8StackedInlineM1(
                &enc,
                &x_f32_buf,
                0,
                bank_view,
                .{
                    .{ .buf = &o0, .offset = 0 },
                    .{ .buf = &o1, .offset = 0 },
                    .{ .buf = &o2, .offset = 0 },
                    .{ .buf = &o3, .offset = 0 },
                },
                false,
                false,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_stacked_inline_m1");

            const outs_s = [4][]const f32{
                try o0.asSliceConst(f32),
                try o1.asSliceConst(f32),
                try o2.asSliceConst(f32),
                try o3.asSliceConst(f32),
            };
            var col_off: usize = 0;
            for (s_rows, 0..) |sr, si| {
                for (0..sr) |ci| {
                    try std.testing.expectApproxEqAbs(ref_out[col_off + ci], outs_s[si][ci], 5e-4);
                }
                col_off += sr;
            }
        }
        {
            try hint8.matmulHint8CpuOracle(allocator, x_all[0..K], gpu_pc_w, gpu_pc_s, ref_out[0..N], 1, N, K, true, hint8.HINT8_SEED, 0.0);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            hk.encodeHint8LinearInlineM1(&enc, &x_bf16_buf, 0, pc_mat, &out_bf16_buf, 0, true, 0.0);
            enc.end();
            _ = try cmd.commitAndWait(null, "test_hint8_inline_m1_bf16");
            const got_bf16 = (try out_bf16_buf.asSliceConst(u16))[0..N];
            var sq_e: f64 = 0.0;
            var sq_r: f64 = 0.0;
            for (0..N) |i| {
                const rv = ref_out[i];
                const gv = @as(f32, @bitCast(@as(u32, got_bf16[i]) << 16));
                const d = @as(f64, rv - gv);
                sq_e += d * d;
                sq_r += @as(f64, rv) * @as(f64, rv);
            }
            try std.testing.expect(@sqrt(sq_e / @max(sq_r, 1e-12)) < 0.01);
        }
    }

    // 3c. Direct test of 16x128 zero-barrier Dual-FP16 NAX kernel
    if (hk.matmul_i8_dualfp16_nax_pc_16x128_f32) |*pipe_16x128| {
        const m: usize = 4;
        const softcap: f32 = 30.0;
        try hint8.matmulHint8CpuOracle(allocator, x_all[0 .. m * K], gpu_pc_w, gpu_pc_s, ref_out[0 .. m * N], m, N, K, true, hint8.HINT8_SEED, softcap);
        const p = hint8.LinearHint8Params{
            .m = m,
            .n = N,
            .k = K,
            .num_blocks = K / 256,
            .flags = 2,
            .seed = hint8.HINT8_SEED,
            .softcap = softcap,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        hk.encodeRotateToDualFp16(&enc, &x_f32_buf, 0, false, &act_buf, 0, m, K, hint8.HINT8_SEED);
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            pipe_16x128,
            .{ (N + 127) / 128, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = &act_buf, .offset = 0, .index = 0 },
                .{ .buffer = pc_mat.weights, .offset = pc_mat.weights_off, .index = 1 },
                .{ .buffer = pc_mat.scales, .offset = pc_mat.scales_off, .index = 2 },
                .{ .buffer = &out_f32_buf, .offset = 0, .index = 3 },
            },
            &.{metal.BytesBinding.fromValue(hint8.LinearHint8Params, &p, 4)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hint8_dualfp16_16x128");
        const got = (try out_f32_buf.asSliceConst(f32))[0 .. m * N];
        for (ref_out[0 .. m * N], got) |rv, gv| {
            try std.testing.expectApproxEqAbs(rv, gv, 5e-4);
        }
    }

    // 4. Test LM Head Argmax (m=1, m=4, m=12) + Softcap (30.0)
    {
        const softcap: f32 = 30.0;
        const num_tgs = (N + 63) / 64;
        var p_vals = try device.allocShared(16 * num_tgs * 4);
        defer p_vals.deinit();
        var p_ids = try device.allocShared(16 * num_tgs * 4);
        defer p_ids.deinit();
        var p_flags = try device.allocShared(16 * num_tgs * 4);
        defer p_flags.deinit();
        var out_ids = try device.allocShared(16 * 4);
        defer out_ids.deinit();
        var out_vals = try device.allocShared(16 * 4);
        defer out_vals.deinit();
        var out_flags = try device.allocShared(16 * 4);
        defer out_flags.deinit();

        const lm_ms = [_]usize{ 1, 4, 12, 17, 32 };
        for (lm_ms) |m| {
            try hint8.matmulHint8CpuOracle(allocator, x_all[0 .. m * K], gpu_pc_w, gpu_pc_s, ref_out[0 .. m * N], m, N, K, true, hint8.HINT8_SEED, softcap);

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                hk.encodeHint8LmHeadLogits(&enc, &x_f32_buf, 0, &act_buf, 0, &act_s_buf, 0, pc_mat, &out_f32_buf, 0, @intCast(m), softcap);
                enc.end();
                _ = try cmd.commitAndWait(null, "test_lm_head_logits_softcap");
            }
            const g_logits = (try out_f32_buf.asSliceConst(f32))[0 .. m * N];
            for (ref_out[0 .. m * N], g_logits) |rv, gv| {
                const tol: f32 = if (m <= 8) 5e-4 else 5e-2;
                try std.testing.expectApproxEqAbs(rv, gv, tol);
            }
            if (m > 16) continue;

            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                hk.encodeHint8LmHeadArgmax(&enc, &x_f32_buf, 0, &act_buf, 0, pc_mat, &p_vals, 0, &p_ids, 0, &p_flags, 0, &out_ids, 0, &out_vals, 0, &out_flags, 0, @intCast(m), 0, softcap);
                enc.end();
                _ = try cmd.commitAndWait(null, "test_lm_head_argmax");
            }
            const g_ids = (try out_ids.asSliceConst(u32))[0..m];
            const g_vals = (try out_vals.asSliceConst(f32))[0..m];
            const g_flags = (try out_flags.asSliceConst(u32))[0..m];
            for (0..m) |mi| {
                var best_v: f32 = -std.math.inf(f32);
                var best_i: u32 = 0;
                for (0..N) |ni| {
                    const v = ref_out[mi * N + ni];
                    if (v > best_v) {
                        best_v = v;
                        best_i = @intCast(ni);
                    }
                }
                try std.testing.expectEqual(@as(u32, 0), g_flags[mi]);
                try std.testing.expectEqual(best_i, g_ids[mi]);
                const v_tol: f32 = if (m <= 8) 5e-4 else 5e-2;
                try std.testing.expectApproxEqAbs(best_v, g_vals[mi], v_tol);
            }
        }
    }

    // 5. Test DFlash2 HINT8-PC Dual-FP16 LM Head Top-K Stage 1 -> Stage 2
    if (hk.lm_head_topk_hint8_pc_dualfp16 != null) {
        const dflash2 = inkling2.dflash2;
        var dfk = try dflash2.DFlash2KernelLib.init(&device);
        defer dfk.deinit();

        const m: usize = 7;
        const tk: usize = 16;
        const num_tgs = (N + 63) / 64;
        try hint8.matmulHint8CpuOracle(allocator, x_all[0 .. m * K], gpu_pc_w, gpu_pc_s, ref_out[0 .. m * N], m, N, K, true, hint8.HINT8_SEED, 0.0);

        var tk_p_vals = try device.allocShared(m * num_tgs * tk * 4);
        defer tk_p_vals.deinit();
        var tk_p_ids = try device.allocShared(m * num_tgs * tk * 4);
        defer tk_p_ids.deinit();
        var tk_out_vals = try device.allocShared(m * tk * 4);
        defer tk_out_vals.deinit();
        var tk_out_ids = try device.allocShared(m * tk * 4);
        defer tk_out_ids.deinit();

        const topk_p = dflash2.UnembedTopKParams{
            .m = m,
            .vocab_size = N,
            .k = K,
            .num_tgs_per_row = @intCast(num_tgs),
            .top_k = tk,
        };
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        hk.encodeRotateToDualFp16(&enc, &x_f32_buf, 0, false, &act_buf, 0, m, K, hint8.HINT8_SEED);
        enc.memoryBarrier();
        hk.encodeHint8LmHeadTopKStage1(&enc, &act_buf, 0, pc_mat, &tk_p_vals, 0, &tk_p_ids, 0, m, tk, true);
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            &dfk.unembed_topk_stage2,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = &tk_p_vals, .index = 0 },
                .{ .buffer = &tk_p_ids, .index = 1 },
                .{ .buffer = &tk_out_vals, .index = 2 },
                .{ .buffer = &tk_out_ids, .index = 3 },
            },
            &.{metal.BytesBinding.fromValue(dflash2.UnembedTopKParams, &topk_p, 4)},
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "test_hint8_lm_head_topk");

        const got_vals = (try tk_out_vals.asSliceConst(f32))[0 .. m * tk];
        const got_ids = (try tk_out_ids.asSliceConst(u32))[0 .. m * tk];
        for (0..m) |mi| {
            var order: [N]usize = undefined;
            for (0..N) |ni| order[ni] = ni;
            const row: []const f32 = ref_out[mi * N ..][0..N];
            std.mem.sort(usize, &order, row, struct {
                fn gt(r: []const f32, a: usize, b: usize) bool {
                    if (r[a] != r[b]) return r[a] > r[b];
                    return a < b;
                }
            }.gt);
            for (0..tk) |rank| {
                try std.testing.expectEqual(@as(u32, @intCast(order[rank])), got_ids[mi * tk + rank]);
                try std.testing.expectApproxEqAbs(row[order[rank]], got_vals[mi * tk + rank], 5e-4);
            }
        }
    }
}

fn geluExactRef(x: f32) f32 {
    const ax: f32 = @abs(x * 0.7071067811865475);
    const t: f32 = 1.0 / (1.0 + 0.3275911 * ax);
    const poly: f32 = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    const erf_v: f32 = (if (x < 0.0) @as(f32, -1.0) else @as(f32, 1.0)) * (1.0 - poly * @exp(-ax * ax));
    return 0.5 * x * (1.0 + erf_v);
}

fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    return dot / (@sqrt(@max(na, 1e-30)) * @sqrt(@max(nb, 1e-30)));
}

test "inkling2: vision HINT8-PC tensor classifier and config eligibility" {
    const hint8 = inkling2.hint8;
    const VisionConfig = inkling2.VisionConfig;

    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.proj_in.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.proj_out.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.22.self_attn.k_proj.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.7.self_attn.v_proj.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.12.self_attn.out_proj.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.3.mlp.c_fc.weight"));
    try std.testing.expect(hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.19.mlp.c_proj.weight"));

    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.embeddings.patch_embedding.weight"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.embeddings.position_embedding"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.embeddings.class_embedding"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.embeddings.cls_position_embedding"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.ln_pre.weight"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.0.ln_1.weight"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.0.self_attn.q_proj.bias"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.visual.backbone.layers.0.ls_1.gamma"));
    try std.testing.expect(!hint8.isVisionLinearReplacedByHint8("model.llm.layers.0.attn.wq_du.weight"));

    try std.testing.expect(hint8.canQuantizeVisionHint8(VisionConfig{}));
    try std.testing.expect(!hint8.canQuantizeVisionHint8(VisionConfig{ .hidden_size = 1152 }));
}

test "inkling2: Metal 4 Vision HINT8-PC W8A8 NAX fused bias+GELU parity across m=1,5,64,257" {
    const allocator = std.testing.allocator;
    const hint8 = inkling2.hint8;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var hk = try hint8.Hint8KernelLib.init(&device);
    defer hk.deinit();
    if (!hk.hasVisionW8A8Nax()) return;

    const N: usize = 384;
    const K: usize = 512;
    var prng = std.Random.DefaultPrng.init(0xA11CE_5501);
    const rnd = prng.random();

    const w_f32 = try allocator.alloc(f32, N * K);
    defer allocator.free(w_f32);
    for (w_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 0.25;

    const bias_bf16 = try allocator.alloc(u16, N);
    defer allocator.free(bias_bf16);
    for (bias_bf16) |*b| b.* = core.Bf16.fromF32((rnd.float(f32) - 0.5) * 0.35).bits;

    const packed_w = try hint8.packHint8PcCpu(allocator, w_f32, N, K, hint8.HINT8_SEED);
    defer allocator.free(packed_w.weights);
    defer allocator.free(packed_w.scales);

    var w_buf = try device.allocShared(N * K);
    defer w_buf.deinit();
    @memcpy(try w_buf.asSliceMut(i8), packed_w.weights);

    var ws_buf = try device.allocShared(N * 4);
    defer ws_buf.deinit();
    @memcpy(try ws_buf.asSliceMut(f32), packed_w.scales);

    var b_buf = try device.allocShared(N * 2);
    defer b_buf.deinit();
    @memcpy(try b_buf.asSliceMut(u16), bias_bf16);

    const view = hint8.Hint8MatrixView{
        .weights = &w_buf,
        .weights_off = 0,
        .scales = &ws_buf,
        .scales_off = 0,
        .rows = N,
        .cols = K,
        .is_per_channel = true,
        .seed = hint8.HINT8_SEED,
    };

    const test_ms = [_]usize{ 1, 5, 64, 257 };
    for (test_ms) |M| {
        const x_f32 = try allocator.alloc(f32, M * K);
        defer allocator.free(x_f32);
        for (x_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 1.4;

        const ref_raw = try allocator.alloc(f32, M * N);
        defer allocator.free(ref_raw);
        try hint8.matmulHint8CpuOracle(allocator, x_f32, packed_w.weights, packed_w.scales, ref_raw, M, N, K, true, hint8.HINT8_SEED, 0.0);

        var x_buf = try device.allocShared(M * K * 4);
        defer x_buf.deinit();
        @memcpy(try x_buf.asSliceMut(f32), x_f32);

        var x_i8 = try device.allocShared(M * K);
        defer x_i8.deinit();
        var x_sc = try device.allocShared(M * 4);
        defer x_sc.deinit();
        var out_buf = try device.allocShared(M * N * 4);
        defer out_buf.deinit();

        for ([_]bool{ false, true }) |with_bias| {
            for ([_]bool{ false, true }) |apply_gelu| {
                const exp_out = try allocator.alloc(f32, M * N);
                defer allocator.free(exp_out);
                for (0..M) |mi| {
                    for (0..N) |ni| {
                        var v = ref_raw[mi * N + ni];
                        if (with_bias) v += (core.Bf16{ .bits = bias_bf16[ni] }).toF32();
                        if (apply_gelu) v = geluExactRef(v);
                        exp_out[mi * N + ni] = v;
                    }
                }

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                hk.encodeFwhtQuantizeI8(&enc, &x_buf, 0, false, &x_i8, 0, &x_sc, 0, @intCast(M), @intCast(K), true, hint8.HINT8_SEED);
                enc.memoryBarrier();
                hk.encodeHint8PrefillW8A8Bg(
                    &enc,
                    &x_i8,
                    0,
                    &x_sc,
                    0,
                    view,
                    if (with_bias) &b_buf else null,
                    0,
                    &out_buf,
                    0,
                    @intCast(M),
                    apply_gelu,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "test_vision_w8a8_bg");

                const got = try out_buf.asSliceConst(f32);
                const cos = cosineSimilarityF32(exp_out, got);
                try std.testing.expect(cos > 0.9998);
            }
        }
    }
}

test "inkling2: Metal 4 VisionEncoder BF16 vs HINT8-PC W8A8 NAX end-to-end parity (2-layer ViT + projector)" {
    const allocator = std.testing.allocator;
    const hint8 = inkling2.hint8;
    const vision = inkling2.vision;
    const weights_mod = inkling2.weights;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try inkling2.Inkling2KernelLib.init(&device);
    defer kernels.deinit();
    const hk = &(kernels.hint8 orelse return);
    if (!hk.hasVisionW8A8Nax()) return;

    const cfg = inkling2.VisionConfig{
        .text_hidden_size = 256,
        .native_patch_size = 4,
        .adapter_merge_size = 2,
        .projection_hidden_dim = 512,
        .hidden_size = 256,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .mlp_ratio = 2.0,
        .posemb_grid_size = 8,
        .layer_norm_eps = 1e-5,
        .rope_theta = 10000.0,
    };
    try cfg.validate();
    try std.testing.expect(hint8.canQuantizeVisionHint8(cfg));

    const H = cfg.hidden_size;
    const VM = cfg.mlpDim();
    const PI = cfg.patchInputDim();
    const MG = cfg.mergedHiddenDim();
    const PH = cfg.projection_hidden_dim;
    const TH = cfg.text_hidden_size;

    var off: usize = 0;
    const allocOff = struct {
        fn f(o: *usize, bytes: usize) usize {
            const cur = (o.* + 63) & ~@as(usize, 63);
            o.* = cur + bytes;
            return cur;
        }
    }.f;

    const patch_off = allocOff(&off, H * PI * 2);
    const pos_off = allocOff(&off, cfg.posemb_grid_size * cfg.posemb_grid_size * H * 2);
    const cls_off = allocOff(&off, H * 2);
    const cls_pos_off = allocOff(&off, H * 2);
    const ln_pre_w_off = allocOff(&off, H * 2);
    const ln_pre_b_off = allocOff(&off, H * 2);
    const proj_in_off = allocOff(&off, PH * MG * 2);
    const proj_out_off = allocOff(&off, TH * PH * 2);

    const vlayers = try allocator.alloc(weights_mod.VisionLayerOffsets, cfg.num_hidden_layers);
    for (0..cfg.num_hidden_layers) |li| {
        vlayers[li] = .{
            .ln1_w = .{ .off = allocOff(&off, H * 2) },
            .ln1_b = .{ .off = allocOff(&off, H * 2) },
            .q_w = .{ .off = allocOff(&off, H * H * 2) },
            .q_b = .{ .off = allocOff(&off, H * 2) },
            .k_w = .{ .off = allocOff(&off, H * H * 2) },
            .k_b = .{ .off = allocOff(&off, H * 2) },
            .v_w = .{ .off = allocOff(&off, H * H * 2) },
            .v_b = .{ .off = allocOff(&off, H * 2) },
            .o_w = .{ .off = allocOff(&off, H * H * 2) },
            .o_b = .{ .off = allocOff(&off, H * 2) },
            .ls1_gamma = .{ .off = allocOff(&off, H * 2) },
            .ln2_w = .{ .off = allocOff(&off, H * 2) },
            .ln2_b = .{ .off = allocOff(&off, H * 2) },
            .fc1_w = .{ .off = allocOff(&off, VM * H * 2) },
            .fc1_b = .{ .off = allocOff(&off, VM * 2) },
            .fc2_w = .{ .off = allocOff(&off, H * VM * 2) },
            .fc2_b = .{ .off = allocOff(&off, H * 2) },
            .ls2_gamma = .{ .off = allocOff(&off, H * 2) },
        };
    }

    const vbuf = try device.allocShared(off);
    var vw = weights_mod.VisionWeights{
        .buf = vbuf,
        .buf_views = &.{},
        .patch_emb_w = .{ .off = patch_off },
        .pos_emb = .{ .off = pos_off },
        .cls_emb = .{ .off = cls_off },
        .cls_pos_emb = .{ .off = cls_pos_off },
        .ln_pre_w = .{ .off = ln_pre_w_off },
        .ln_pre_b = .{ .off = ln_pre_b_off },
        .proj_in_w = .{ .off = proj_in_off },
        .proj_out_w = .{ .off = proj_out_off },
        .layers = vlayers,
        .allocator = allocator,
    };
    defer vw.deinit();

    var prng = std.Random.DefaultPrng.init(0x71510_BEEF);
    const rnd = prng.random();
    const bytes = try vw.buf.?.asBytesMut();
    const fillBf16 = struct {
        fn f(buf: []u8, o: usize, n: usize, r: std.Random, scale: f32, bias_add: f32) void {
            const dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(buf[o .. o + n * 2])));
            for (dst) |*d| d.* = core.Bf16.fromF32((r.float(f32) - 0.5) * 2.0 * scale + bias_add).bits;
        }
    }.f;

    fillBf16(bytes, patch_off, H * PI, rnd, 0.08, 0.0);
    fillBf16(bytes, pos_off, cfg.posemb_grid_size * cfg.posemb_grid_size * H, rnd, 0.05, 0.0);
    fillBf16(bytes, cls_off, H, rnd, 0.05, 0.0);
    fillBf16(bytes, cls_pos_off, H, rnd, 0.05, 0.0);
    fillBf16(bytes, ln_pre_w_off, H, rnd, 0.05, 1.0);
    fillBf16(bytes, ln_pre_b_off, H, rnd, 0.02, 0.0);
    fillBf16(bytes, proj_in_off, PH * MG, rnd, 0.04, 0.0);
    fillBf16(bytes, proj_out_off, TH * PH, rnd, 0.04, 0.0);
    for (vlayers) |L| {
        fillBf16(bytes, L.ln1_w.off, H, rnd, 0.05, 1.0);
        fillBf16(bytes, L.ln1_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.q_w.off, H * H, rnd, 0.06, 0.0);
        fillBf16(bytes, L.q_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.k_w.off, H * H, rnd, 0.06, 0.0);
        fillBf16(bytes, L.k_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.v_w.off, H * H, rnd, 0.06, 0.0);
        fillBf16(bytes, L.v_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.o_w.off, H * H, rnd, 0.06, 0.0);
        fillBf16(bytes, L.o_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.ls1_gamma.off, H, rnd, 0.05, 0.3);
        fillBf16(bytes, L.ln2_w.off, H, rnd, 0.05, 1.0);
        fillBf16(bytes, L.ln2_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.fc1_w.off, VM * H, rnd, 0.05, 0.0);
        fillBf16(bytes, L.fc1_b.off, VM, rnd, 0.02, 0.0);
        fillBf16(bytes, L.fc2_w.off, H * VM, rnd, 0.05, 0.0);
        fillBf16(bytes, L.fc2_b.off, H, rnd, 0.02, 0.0);
        fillBf16(bytes, L.ls2_gamma.off, H, rnd, 0.05, 0.3);
    }

    const grid_h: usize = 8;
    const grid_w: usize = 8;
    const px_w = grid_w * cfg.native_patch_size;
    const px_h = grid_h * cfg.native_patch_size;
    const rgba = try allocator.alloc(u8, px_w * px_h * 4);
    for (0..px_h) |y| {
        for (0..px_w) |x| {
            const p = (y * px_w + x) * 4;
            rgba[p + 0] = @intCast((x * 7 + y * 3) & 255);
            rgba[p + 1] = @intCast((x * 5 + y * 11) & 255);
            rgba[p + 2] = @intCast(((x ^ y) * 13) & 255);
            rgba[p + 3] = 255;
        }
    }
    var prep = vision.PreprocessedImage{
        .allocator = allocator,
        .rgba = rgba,
        .grid_h = grid_h,
        .grid_w = grid_w,
    };
    defer prep.deinit();

    const bf16_emb = try vision.encodeImage(allocator, &device, &kernels, &vw, cfg, &prep);
    defer allocator.free(bf16_emb);

    var h_layers = try allocator.alloc(hint8.VisionHint8LayerOffsets, cfg.num_hidden_layers);
    var wo: usize = 0;
    var so: usize = 0;
    const planM = struct {
        fn add(w_o: *usize, s_o: *usize, r: usize, c: usize) hint8.Hint8MatrixOffsets {
            const w0 = hint8.alignUp(w_o.*, hint8.HINT8_SLICE_ALIGN);
            const s0 = hint8.alignUp(s_o.*, hint8.HINT8_SLICE_ALIGN);
            w_o.* = w0 + r * c;
            s_o.* = s0 + r * 4;
            return .{ .w_off = @intCast(w0), .s_off = @intCast(s0), .rows = r, .cols = c };
        }
    }.add;
    for (0..cfg.num_hidden_layers) |li| {
        h_layers[li] = .{
            .q = planM(&wo, &so, H, H),
            .k = planM(&wo, &so, H, H),
            .v = planM(&wo, &so, H, H),
            .o = planM(&wo, &so, H, H),
            .fc1 = planM(&wo, &so, VM, H),
            .fc2 = planM(&wo, &so, H, VM),
        };
    }
    const h_pi = planM(&wo, &so, PH, MG);
    const h_po = planM(&wo, &so, TH, PH);

    var hw_buf = try metal.Buffer.initWithTier(&device, hint8.alignUp(wo, 256), .private, .long_lived);
    var hs_buf = try metal.Buffer.initWithTier(&device, hint8.alignUp(so, 256), .private, .long_lived);
    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        for (0..cfg.num_hidden_layers) |li| {
            const src = vlayers[li];
            const dst = h_layers[li];
            hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, src.q_w.off, &hw_buf, dst.q.w_off, &hs_buf, dst.q.s_off, @intCast(H), @intCast(H), true, hint8.HINT8_SEED);
            hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, src.k_w.off, &hw_buf, dst.k.w_off, &hs_buf, dst.k.s_off, @intCast(H), @intCast(H), true, hint8.HINT8_SEED);
            hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, src.v_w.off, &hw_buf, dst.v.w_off, &hs_buf, dst.v.s_off, @intCast(H), @intCast(H), true, hint8.HINT8_SEED);
            hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, src.o_w.off, &hw_buf, dst.o.w_off, &hs_buf, dst.o.s_off, @intCast(H), @intCast(H), true, hint8.HINT8_SEED);
            hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, src.fc1_w.off, &hw_buf, dst.fc1.w_off, &hs_buf, dst.fc1.s_off, @intCast(VM), @intCast(H), true, hint8.HINT8_SEED);
            hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, src.fc2_w.off, &hw_buf, dst.fc2.w_off, &hs_buf, dst.fc2.s_off, @intCast(H), @intCast(VM), true, hint8.HINT8_SEED);
        }
        hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, proj_in_off, &hw_buf, h_pi.w_off, &hs_buf, h_pi.s_off, @intCast(PH), @intCast(MG), true, hint8.HINT8_SEED);
        hk.encodeConvertBf16ToHint8(&enc, &vw.buf.?, proj_out_off, &hw_buf, h_po.w_off, &hs_buf, h_po.s_off, @intCast(TH), @intCast(PH), true, hint8.HINT8_SEED);
        enc.end();
        _ = try cmd.commitAndWait(null, "test_quant_vision_synth");
    }

    vw.hint8 = .{
        .allocator = allocator,
        .seed = hint8.HINT8_SEED,
        .owned_weights_buf = hw_buf,
        .owned_scales_buf = hs_buf,
        .zc_buf_idx = null,
        .layers = h_layers,
        .proj_in = h_pi,
        .proj_out = h_po,
    };

    var venc = try vision.VisionEncoder.init(allocator, &device, &kernels, &vw, cfg);
    defer venc.deinit();
    const enc_res = try venc.encodePreprocessed(allocator, &prep);
    defer allocator.free(enc_res.embeds);

    const standalone_emb = try vision.encodeImage(allocator, &device, &kernels, &vw, cfg, &prep);
    defer allocator.free(standalone_emb);

    try std.testing.expectEqual(bf16_emb.len, enc_res.embeds.len);
    try std.testing.expectEqual(bf16_emb.len, standalone_emb.len);
    for (enc_res.embeds, standalone_emb) |a, b| {
        try std.testing.expect(std.math.isFinite(a));
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }
    const cos = cosineSimilarityF32(bf16_emb, enc_res.embeds);
    try std.testing.expect(cos > 0.998);
}
