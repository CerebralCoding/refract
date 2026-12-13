const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

test "metal device probe reports Apple Silicon capabilities" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    try testing.expect(device.info.name().len > 0);
    try testing.expect(device.info.device_count >= 1);
    try testing.expect(device.info.has_unified_memory);
    try testing.expect(device.info.recommended_max_working_set_size > 0);
    try testing.expect(device.info.max_buffer_length > 0);
    try testing.expect(device.info.max_threadgroup_memory_length >= 16384);
    try testing.expect(device.info.highest_apple_family >= 7);
    try testing.expect(device.info.supports_metal3);
}

test "metal buffer storage modes, private access rejection, and byte accounting" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());

    // Zero-length allocation must fail explicitly
    try testing.expectError(error.BufferAllocationFailed, device.allocShared(0));

    {
        var shared = try device.allocShared(4096);
        defer shared.deinit();
        var private = try device.allocPrivate(8192);
        defer private.deinit();

        try testing.expectEqual(@as(usize, 2), device.accounting.live_buffer_count);
        try testing.expectEqual(@as(u64, 4096), device.accounting.logical_shared_bytes);
        try testing.expectEqual(@as(u64, 8192), device.accounting.logical_private_bytes);
        try testing.expect(device.accounting.allocated_shared_bytes >= 4096);
        try testing.expect(device.accounting.allocated_private_bytes >= 8192);

        // Private buffer cannot be CPU-mapped
        try testing.expectError(error.PrivateBufferNotCpuAccessible, private.asBytesMut());
        try testing.expectError(error.PrivateBufferNotCpuAccessible, private.asBytesConst());

        // Tensor descriptor validation against shared buffer
        const ok_desc = try refract.core.TensorDesc.initContiguous(.f32, &.{1024});
        try shared.validateTensor(&ok_desc);
        const too_big = try refract.core.TensorDesc.initContiguous(.f32, &.{1025});
        try testing.expectError(error.BufferTooSmall, shared.validateTensor(&too_big));
    }

    // After defer deinit, live counts return cleanly to zero while peak remains recorded
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
    try testing.expect(device.accounting.peak_allocated_bytes >= 4096 + 8192);
}

test "metal missing kernel function fails explicitly" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    var lib = try device.loadLibraryFromData(refract.metal.probe_metallib_bytes);
    defer lib.deinit();

    try testing.expectError(error.FunctionNotFound, lib.createPipeline("nonexistent_kernel_symbol"));
}

test "metal private buffer blit round-trip parity" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    var profiler = refract.metal.Profiler.init(true);
    const res = try refract.probe.runPrivateBlitRoundTrip(&device, &profiler, 32768);
    try testing.expect(res.verified);
    try testing.expectEqual(@as(usize, 1), profiler.samples().len);
    try testing.expect(res.timing.host_submit_to_complete_ns > 0);
}

test "metal probe vec_add and dot reduction CPU/GPU numerical parity across edge sizes" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    var lib = try device.loadLibraryFromData(refract.metal.probe_metallib_bytes);
    defer lib.deinit();

    var profiler = refract.metal.Profiler.init(true);

    // Cover boundary sizes: 1, sub-SIMD (31), exact SIMD (32), SIMD+1 (33),
    // exact threadgroup (256), multi-threadgroup non-multiple (1027, 65537).
    const sizes = [_]usize{ 1, 31, 32, 33, 256, 1027, 65537 };
    for (sizes) |n| {
        const a = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(b);
        const gpu_out = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(gpu_out);

        refract.probe.fillSyntheticInputs(a, b);

        // Elementwise FP32 add must be exact (0.0 ULP error)
        const add_res = try refract.probe.runVecAddParity(&device, &lib, &profiler, a, b, gpu_out);
        try testing.expectEqual(@as(f64, 0.0), add_res.max_abs_err);
        try testing.expectEqual(@as(u32, 1), add_res.timing.dispatch_count);

        // Batched 2-stage SIMD/threadgroup dot product vs FP64 CPU reference
        const dot_res = try refract.probe.runDotParity(&device, &lib, &profiler, a, b);
        try testing.expectEqual(@as(u32, 2), dot_res.timing.dispatch_count);
        try testing.expect(dot_res.rel_err <= 1e-5);
    }

    // Exact dyadic dot product test (powers of 2: must agree with 0.0 error)
    const exact_a = [_]f32{ 0.5, 1.0, 2.0, -0.25, 4.0, 0.5, -1.0, 2.0 };
    const exact_b = [_]f32{ 2.0, 0.5, 0.25, 4.0, 0.5, 2.0, 1.0, 0.5 };
    const exact_dot = try refract.probe.runDotParity(&device, &lib, &profiler, &exact_a, &exact_b);
    try testing.expectEqual(@as(f64, 4.0), exact_dot.cpu_f64);
    try testing.expectEqual(@as(f32, 4.0), exact_dot.gpu_f32);
    try testing.expectEqual(@as(f64, 0.0), exact_dot.abs_err);

    // Non-dyadic irrational/transcendental FP32 dot product (tests realistic FP32 reduction error)
    const n_nd: usize = 16385;
    const nd_a = try testing.allocator.alloc(f32, n_nd);
    defer testing.allocator.free(nd_a);
    const nd_b = try testing.allocator.alloc(f32, n_nd);
    defer testing.allocator.free(nd_b);
    for (nd_a, nd_b, 0..) |*av, *bv, i| {
        const x: f64 = @as(f64, @floatFromInt(i)) * 0.00137;
        av.* = @floatCast(@sin(x));
        bv.* = @floatCast(@cos(x * 0.73 + 0.21));
    }
    const nd_dot = try refract.probe.runDotParity(&device, &lib, &profiler, nd_a, nd_b);
    try testing.expect(nd_dot.rel_err <= 1e-5);

    // Verify profiler collected all submissions and no buffers leaked
    try testing.expectEqual(@as(usize, sizes.len * 2 + 2), profiler.samples().len);
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}

test "metal bridge stress: 830-dispatch 685-barrier concurrent chain, cross-CB ordering, and deferred buffer release" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    var lib = try device.loadLibraryFromData(refract.metal.probe_metallib_bytes);
    defer lib.deinit();

    var pipe_add = try lib.createPipeline("probe_vec_add_f32");
    defer pipe_add.deinit();

    const driver_before = device.driverCurrentAllocatedBytes();

    const Params = extern struct { count: u32 };
    const n: usize = 256;
    const byte_len: usize = n * @sizeOf(f32);
    const params = Params{ .count = n };

    // 1. Cross-CB async chain test (CB1 -> CB2 -> CB3 on same queue without waiting in between).
    //    Also tests freeing a temporary buffer while CB1 is still open/in-flight (train_kernels pattern).
    {
        var a = try device.allocShared(byte_len);
        defer a.deinit();
        var ones = try device.allocPrivate(byte_len);
        defer ones.deinit();
        var mid1 = try device.allocPrivate(byte_len);
        defer mid1.deinit();
        var mid2 = try device.allocPrivate(byte_len);
        defer mid2.deinit();
        var out = try device.allocShared(byte_len);
        defer out.deinit();

        const a_slice = try a.asSliceMut(f32);
        for (a_slice, 0..) |*v, i| v.* = @floatFromInt(i);

        // Upload `ones` via staging buffer + blit, then run 3 chained CBs without CPU wait.
        var ones_stage = try device.allocShared(byte_len);
        defer ones_stage.deinit();
        @memset(try ones_stage.asSliceMut(f32), 1.0);

        var cb1 = try device.beginCommandBuffer();
        defer cb1.deinit();
        try cb1.encodeBlitCopy(&ones_stage, 0, &ones, 0, byte_len);
        {
            var enc = try cb1.beginComputeEncoderConcurrent();
            defer enc.end();
            // Allocate and immediately free a scratch buffer while CB1 is open (must stay alive until GPU finishes!).
            var ephemeral = try device.allocPrivate(byte_len);
            defer ephemeral.deinit();
            try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &a, .index = 0 },
                .{ .buffer = &ones, .index = 1 },
                .{ .buffer = &ephemeral, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            enc.memoryBarrier();
            try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &ephemeral, .index = 0 },
                .{ .buffer = &ones, .index = 1 },
                .{ .buffer = &mid1, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        try cb1.commit();

        var cb2 = try device.beginCommandBuffer();
        defer cb2.deinit();
        {
            var enc = try cb2.beginComputeEncoderConcurrent();
            defer enc.end();
            try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &mid1, .index = 0 },
                .{ .buffer = &ones, .index = 1 },
                .{ .buffer = &mid2, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        try cb2.commit();

        var cb3 = try device.beginCommandBuffer();
        defer cb3.deinit();
        {
            var enc = try cb3.beginComputeEncoderConcurrent();
            defer enc.end();
            try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &mid2, .index = 0 },
                .{ .buffer = &ones, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        _ = try cb3.commitAndWait(null, "cross_cb_chain");

        const out_slice = try out.asSliceConst(f32);
        for (out_slice, 0..) |v, i| {
            const expected: f32 = @as(f32, @floatFromInt(i)) + 4.0;
            try testing.expectEqual(expected, v);
        }
    }

    // 2. 830-dispatch, 685-barrier, 1024-buffer dispatch-storm correctness & microbenchmark.
    {
        const num_weights: usize = 1024;
        const weights = try testing.allocator.alloc(refract.metal.Buffer, num_weights);
        defer testing.allocator.free(weights);

        var stage = try device.allocShared(byte_len);
        defer stage.deinit();
        @memset(try stage.asSliceMut(f32), 1.0);

        var init_count: usize = 0;
        errdefer for (weights[0..init_count]) |*w| w.deinit();
        for (weights) |*w| {
            w.* = try device.allocPrivate(byte_len);
            init_count += 1;
        }
        defer for (weights) |*w| w.deinit();

        // Populate all 1024 private weight buffers with 1.0 via a single batched blit encoder.
        {
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            errdefer blit.end();
            for (weights) |*w| {
                try blit.copy(&stage, 0, w, 0, byte_len);
            }
            blit.end();
            _ = try cb.commitAndWait(null, "upload_1024_weights");
        }

        var ping = try device.allocShared(byte_len);
        defer ping.deinit();
        var pong = try device.allocShared(byte_len);
        defer pong.deinit();

        // Verify 830-dispatch / 685-barrier concurrent chain across 1024 resident private buffers.
        for (0..3) |_| {
            @memset(try ping.asSliceMut(f32), 0.0);
            @memset(try pong.asSliceMut(f32), 0.0);

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            {
                var enc = try cb.beginComputeEncoderConcurrent();
                defer enc.end();

                var d: usize = 0;
                while (d < 685) : (d += 1) {
                    const src = if ((d & 1) == 0) &ping else &pong;
                    const dst = if ((d & 1) == 0) &pong else &ping;
                    try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                        .{ .buffer = src, .index = 0 },
                        .{ .buffer = &weights[d % num_weights], .index = 1 },
                        .{ .buffer = dst, .index = 2 },
                    }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
                    enc.memoryBarrier();
                }
                var extra: usize = 0;
                while (extra < 145) : (extra += 1) {
                    const w_idx = (685 + extra) % num_weights;
                    try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                        .{ .buffer = &pong, .index = 0 },
                        .{ .buffer = &weights[w_idx], .index = 1 },
                        .{ .buffer = &ping, .index = 2 },
                    }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
                }
            }
            var profiler = refract.metal.Profiler.init(true);
            const sample = try cb.commitAndWait(&profiler, "dispatch_storm_830");
            try testing.expect(sample.gpu_timestamps_valid);
            try testing.expect(sample.gpu_duration_ns > 0);
            const final_vals = try ping.asSliceConst(f32);
            try testing.expectEqual(@as(f32, 686.0), final_vals[0]);
            try testing.expectEqual(@as(f32, 686.0), final_vals[n - 1]);
        }

        // 3. Serial encoder (no explicit memoryBarrier) multi-dispatch chain parity.
        {
            @memset(try ping.asSliceMut(f32), 0.0);
            @memset(try pong.asSliceMut(f32), 0.0);

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            {
                var enc = try cb.beginComputeEncoder();
                defer enc.end();

                var d: usize = 0;
                while (d < 16) : (d += 1) {
                    const src = if ((d & 1) == 0) &ping else &pong;
                    const dst = if ((d & 1) == 0) &pong else &ping;
                    try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                        .{ .buffer = src, .index = 0 },
                        .{ .buffer = &weights[d], .index = 1 },
                        .{ .buffer = dst, .index = 2 },
                    }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
                }
            }
            _ = try cb.commitAndWait(null, "serial_chain_16");
            const final_vals = try ping.asSliceConst(f32);
            try testing.expectEqual(@as(f32, 16.0), final_vals[0]);
            try testing.expectEqual(@as(f32, 16.0), final_vals[n - 1]);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
    const driver_after = device.driverCurrentAllocatedBytes();
    // Allow small internal driver/pool overhead (<= 2 MiB), zero weight/scratch buffer leaks!
    try testing.expect(driver_after <= driver_before + 2 * 1024 * 1024);
}
