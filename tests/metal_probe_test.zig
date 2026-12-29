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

test "metal bridge perf: residency commit-path overhead and PSO compile latency" {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    // 1. Measure PSO compilation latency across PhotonKernelLib (43 kernels, parallel).
    const t_pso0 = refract.metal.profiler.hostTimeNs();
    var photon_lib = try refract.metal.PhotonKernelLib.init(&device);
    const t_pso1 = refract.metal.profiler.hostTimeNs();
    photon_lib.deinit();
    const pso_parallel_ms = @as(f64, @floatFromInt(t_pso1 -| t_pso0)) / 1e6;

    // 2. Measure residency commit-path overhead under a 2 GiB (512 x 4 MiB) weight footprint.
    var probe_lib = try device.loadLibraryFromData(refract.metal.probe_metallib_bytes);
    defer probe_lib.deinit();
    var pipe_add = try probe_lib.createPipeline("probe_vec_add_f32");
    defer pipe_add.deinit();

    const driver_before = device.driverCurrentAllocatedBytes();
    const num_weights: usize = 512;
    const weight_bytes: usize = 4 * 1024 * 1024; // 4 MiB each -> 2 GiB total
    const Params = extern struct { count: u32 };
    const n: usize = 256;
    const scratch_bytes: usize = 64 * 1024;
    const params = Params{ .count = n };
    const iters: usize = 60;

    var steady_commit_us: [iters]f64 = undefined;
    var steady_submit_us: [iters]f64 = undefined;
    var churn_commit_us: [iters]f64 = undefined;
    var churn_submit_us: [iters]f64 = undefined;
    var mono_commit_us: [iters]f64 = undefined;
    var long_commits_after: u64 = 0;
    var trans_commits_after: u64 = 0;

    // A. Measure default two-tier residency (512 x 4 MiB = 2 GiB weights in long_rset).
    {
        const weights = try testing.allocator.alloc(refract.metal.Buffer, num_weights);
        defer testing.allocator.free(weights);
        var init_count: usize = 0;
        errdefer for (weights[0..init_count]) |*w| w.deinit();
        for (weights) |*w| {
            w.* = try device.allocPrivate(weight_bytes);
            init_count += 1;
        }
        defer for (weights) |*w| w.deinit();

        var fixed_in = try device.allocShared(scratch_bytes);
        defer fixed_in.deinit();
        var fixed_out = try device.allocShared(scratch_bytes);
        defer fixed_out.deinit();
        @memset(try fixed_in.asSliceMut(f32), 1.0);

        // Warm up & populate weight buffers with 3.0 via blit so we also verify non-zero GPU reads!
        {
            var w_stage = try device.allocShared(scratch_bytes);
            defer w_stage.deinit();
            @memset(try w_stage.asSliceMut(f32), 3.0);

            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            {
                var blit = try cb.beginBlitEncoder();
                defer blit.end();
                for (weights) |*w| {
                    try blit.copy(&w_stage, 0, w, 0, n * @sizeOf(f32));
                }
            }
            {
                var enc = try cb.beginComputeEncoder();
                defer enc.end();
                try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                    .{ .buffer = &fixed_in, .index = 0 },
                    .{ .buffer = &weights[0], .index = 1 },
                    .{ .buffer = &fixed_out, .index = 2 },
                }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            }
            _ = try cb.commitAndWait(null, "warmup");
            const out_s = try fixed_out.asSliceConst(f32);
            try testing.expectEqual(@as(f32, 4.0), out_s[0]);
            try testing.expectEqual(@as(f32, 4.0), out_s[n - 1]);
        }

        const stats_before_churn = device.queryResidencyStats();
        try testing.expectEqual(@as(u64, num_weights), stats_before_churn.long_lived_alloc_count + stats_before_churn.overflow_alloc_count);

        // Steady-state iterations (no transient alloc/free).
        for (0..iters) |it| {
            var cb = try device.beginCommandBuffer();
            {
                var enc = try cb.beginComputeEncoder();
                defer enc.end();
                try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                    .{ .buffer = &fixed_in, .index = 0 },
                    .{ .buffer = &weights[it % num_weights], .index = 1 },
                    .{ .buffer = &fixed_out, .index = 2 },
                }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            }
            const t_sub0 = refract.metal.profiler.hostTimeNs();
            try cb.commit();
            const t_com1 = refract.metal.profiler.hostTimeNs();
            _ = try cb.wait(null, "residency_steady");
            const t_sub1 = refract.metal.profiler.hostTimeNs();
            cb.deinit();
            steady_commit_us[it] = @as(f64, @floatFromInt(t_com1 -| t_sub0)) / 1e3;
            steady_submit_us[it] = @as(f64, @floatFromInt(t_sub1 -| t_sub0)) / 1e3;
        }

        // Transient churn iterations (alloc + dispatch + free while 2 GiB weights stay in long_rset).
        for (0..iters) |it| {
            var tmp = try device.allocShared(scratch_bytes);
            @memset(try tmp.asSliceMut(f32), 2.0);
            var cb = try device.beginCommandBuffer();
            {
                var enc = try cb.beginComputeEncoder();
                defer enc.end();
                try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                    .{ .buffer = &tmp, .index = 0 },
                    .{ .buffer = &weights[it % num_weights], .index = 1 },
                    .{ .buffer = &fixed_out, .index = 2 },
                }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            }
            const t_sub0 = refract.metal.profiler.hostTimeNs();
            try cb.commit();
            const t_com1 = refract.metal.profiler.hostTimeNs();
            _ = try cb.wait(null, "residency_churn");
            const t_sub1 = refract.metal.profiler.hostTimeNs();
            cb.deinit();
            tmp.deinit();
            churn_commit_us[it] = @as(f64, @floatFromInt(t_com1 -| t_sub0)) / 1e3;
            churn_submit_us[it] = @as(f64, @floatFromInt(t_sub1 -| t_sub0)) / 1e3;
        }
        const out_final = try fixed_out.asSliceConst(f32);
        try testing.expectEqual(@as(f32, 5.0), out_final[0]);
        try testing.expectEqual(@as(f32, 5.0), out_final[n - 1]);

        const stats_after_churn = device.queryResidencyStats();
        // Long-lived weight residency set must NEVER be re-committed by transient scratch churn!
        try testing.expectEqual(stats_before_churn.long_lived_commit_count, stats_after_churn.long_lived_commit_count);
        try testing.expect(stats_after_churn.transient_commit_count > stats_before_churn.transient_commit_count);
        long_commits_after = stats_after_churn.long_lived_commit_count;
        trans_commits_after = stats_after_churn.transient_commit_count;
    }

    // B. Measure monolithic single-set baseline (weights forced into same transient set as churn)
    //    separately so peak memory stays strictly 2 GiB.
    {
        var fixed_in = try device.allocShared(scratch_bytes);
        defer fixed_in.deinit();
        var fixed_out = try device.allocShared(scratch_bytes);
        defer fixed_out.deinit();
        @memset(try fixed_in.asSliceMut(f32), 1.0);

        const mono_weights = try testing.allocator.alloc(refract.metal.Buffer, num_weights);
        defer testing.allocator.free(mono_weights);
        var m_init: usize = 0;
        errdefer for (mono_weights[0..m_init]) |*w| w.deinit();
        for (mono_weights) |*w| {
            w.* = try device.allocBufferWithTier(weight_bytes, .private, .transient);
            m_init += 1;
        }
        defer for (mono_weights) |*w| w.deinit();

        {
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &fixed_in, .index = 0 },
                .{ .buffer = &mono_weights[0], .index = 1 },
                .{ .buffer = &fixed_out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            enc.end();
            _ = try cb.commitAndWait(null, "mono_warmup");
        }

        for (0..iters) |it| {
            var tmp = try device.allocShared(scratch_bytes);
            var cb = try device.beginCommandBuffer();
            {
                var enc = try cb.beginComputeEncoder();
                defer enc.end();
                try enc.dispatchThreads(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                    .{ .buffer = &tmp, .index = 0 },
                    .{ .buffer = &mono_weights[it % num_weights], .index = 1 },
                    .{ .buffer = &fixed_out, .index = 2 },
                }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            }
            const t_sub0 = refract.metal.profiler.hostTimeNs();
            try cb.commit();
            const t_com1 = refract.metal.profiler.hostTimeNs();
            _ = try cb.wait(null, "mono_churn");
            cb.deinit();
            tmp.deinit();
            mono_commit_us[it] = @as(f64, @floatFromInt(t_com1 -| t_sub0)) / 1e3;
        }
    }

    std.mem.sort(f64, &mono_commit_us, {}, std.sort.asc(f64));
    std.mem.sort(f64, &steady_commit_us, {}, std.sort.asc(f64));
    std.mem.sort(f64, &steady_submit_us, {}, std.sort.asc(f64));
    std.mem.sort(f64, &churn_commit_us, {}, std.sort.asc(f64));
    std.mem.sort(f64, &churn_submit_us, {}, std.sort.asc(f64));

    std.debug.print(
        "\n[metal-bridge-bench] pso_43_parallel={d:.2}ms | steady_2GiB: commit_p50={d:.1}us wait_p50={d:.1}us | mono_churn_2GiB: commit_p50={d:.1}us commit_p95={d:.1}us max={d:.1}us | twotier_churn_2GiB(N={d}): commit_p50={d:.1}us commit_p95={d:.1}us max={d:.1}us wait_p50={d:.1}us | long_commits={d} trans_commits={d}\n",
        .{
            pso_parallel_ms,
            steady_commit_us[iters / 2],
            steady_submit_us[iters / 2],
            mono_commit_us[iters / 2],
            mono_commit_us[(iters * 95) / 100],
            mono_commit_us[iters - 1],
            iters,
            churn_commit_us[iters / 2],
            churn_commit_us[(iters * 95) / 100],
            churn_commit_us[iters - 1],
            churn_submit_us[iters / 2],
            long_commits_after,
            trans_commits_after,
        },
    );

    // Verify zero leaks across both accounting and driverCurrentAllocatedBytes()!
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
    const driver_after = device.driverCurrentAllocatedBytes();
    try testing.expect(driver_after <= driver_before + 2 * 1024 * 1024);
    const final_stats = device.queryResidencyStats();
    try testing.expectEqual(@as(u64, 0), final_stats.long_lived_alloc_count);
}

test "metal bridge: two-tier residency keepalive, MTL4Compiler options, and MTL4Archive round-trip" {
    const archive_path: [:0]const u8 = ".zig-cache/refract_test_mtl4_archive.metallib";

    // 1. Test MTL4Compiler with requiredThreadsPerThreadgroup + archive capture & serialization.
    {
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        try dev.enablePipelineArchiveCapture();

        var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
        defer lib.deinit();

        var pipe_req = try lib.createPipelineWithOptions("probe_vec_add_f32", .{
            .required_threads_per_threadgroup = .{ 64, 1, 1 },
            .tg_size_multiple_of_simd = true,
        });
        defer pipe_req.deinit();
        try testing.expect(pipe_req.max_total_threads_per_threadgroup >= 64);

        // Dispatch with exact required threadgroup size (64, 1, 1) and verify exact numerical parity.
        const Params = extern struct { count: u32 };
        const n: usize = 256;
        const bytes: usize = n * @sizeOf(f32);
        const params = Params{ .count = n };

        var a = try dev.allocShared(bytes);
        defer a.deinit();
        var b = try dev.allocShared(bytes);
        defer b.deinit();
        var out = try dev.allocShared(bytes);
        defer out.deinit();
        const a_s = try a.asSliceMut(f32);
        const b_s = try b.asSliceMut(f32);
        for (a_s, b_s, 0..) |*av, *bv, i| {
            av.* = @floatFromInt(i);
            bv.* = 10.0;
        }

        var cb = try dev.beginCommandBuffer();
        defer cb.deinit();
        {
            var enc = try cb.beginComputeEncoder();
            defer enc.end();
            try enc.dispatchThreads(&pipe_req, .{ n, 1, 1 }, .{ 64, 1, 1 }, &.{
                .{ .buffer = &a, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        _ = try cb.commitAndWait(null, "mtl4_required_tg");
        const out_s = try out.asSliceConst(f32);
        for (out_s, 0..) |v, i| {
            try testing.expectEqual(@as(f32, @floatFromInt(i)) + 10.0, v);
        }

        // Also compile PhotonKernelLib (43 kernels) with archive capture enabled, then save archive.
        var photon_lib = try refract.metal.PhotonKernelLib.init(&dev);
        defer photon_lib.deinit();

        try dev.savePipelineArchive(archive_path);
    }
    defer _ = std.c.unlink(archive_path.ptr);

    // 2. Load MTL4Archive on a fresh Device, compile from archive, test explicit residency tiers,
    //    and verify background keepalive thread ticks + shuts down cleanly.
    {
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();

        const driver_before = dev.driverCurrentAllocatedBytes();

        var archive = try dev.loadArchiveFromFile(archive_path);
        defer archive.deinit();
        dev.setLookupArchive(&archive);
        defer dev.setLookupArchive(null);

        const t0 = refract.metal.profiler.hostTimeNs();
        var photon_lib = try refract.metal.PhotonKernelLib.init(&dev);
        const t1 = refract.metal.profiler.hostTimeNs();
        photon_lib.deinit();
        const archive_pso_ms = @as(f64, @floatFromInt(t1 -| t0)) / 1e6;

        // Verify explicit ResidencyTier placement and no-copy long-lived placement under wired pinning.
        {
            const prev_lim = dev.setWiredLimitBytes(dev.queryHostMemory().default_wired_limit_bytes);
            defer _ = dev.setWiredLimitBytes(prev_lim);

            var long_buf = try dev.allocPrivate(2 * 1024 * 1024);
            defer long_buf.deinit();
            var explicit_long = try dev.allocBufferWithTier(4096, .shared, .long_lived);
            defer explicit_long.deinit();
            var explicit_trans = try dev.allocBufferWithTier(2 * 1024 * 1024, .private, .transient);
            defer explicit_trans.deinit();
            var page_mem: [16384]u8 align(16384) = @splat(0x3C);
            var nocopy_buf = try dev.allocSharedNoCopy(@ptrCast(&page_mem), page_mem.len);
            defer nocopy_buf.deinit();

            var stage = try dev.allocShared(4096);
            defer stage.deinit();
            @memset(try stage.asBytesMut(), 0x5A);
            var cb = try dev.beginCommandBuffer();
            defer cb.deinit();
            try cb.encodeBlitCopy(&stage, 0, &long_buf, 0, 4096);
            try cb.encodeBlitCopy(&stage, 0, &explicit_trans, 0, 4096);
            _ = try cb.commitAndWait(null, "commit_long_tier");

            const s0 = dev.queryResidencyStats();
            // long_buf + explicit_long + nocopy_buf = 3 long-lived allocations
            try testing.expectEqual(@as(u64, 3), s0.long_lived_alloc_count);
            try testing.expect(s0.long_lived_commit_count >= 1);

            const ts = std.c.timespec{ .sec = 1, .nsec = 250 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);

            const s1 = dev.queryResidencyStats();
            try testing.expect(s1.keepalive_renew_count >= s0.keepalive_renew_count + 1);
            std.debug.print(
                "\n[metal-bridge-archive] archive_pso_43_parallel={d:.2}ms | keepalive_ticks={d}->{d}\n",
                .{ archive_pso_ms, s0.keepalive_renew_count, s1.keepalive_renew_count },
            );
        }

        try testing.expectEqual(@as(usize, 0), dev.accounting.live_buffer_count);
        const driver_after = dev.driverCurrentAllocatedBytes();
        try testing.expect(driver_after <= driver_before + 2 * 1024 * 1024);
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn fileSizeBytes(path: [:0]const u8) ?usize {
    const f = std.c.fopen(path.ptr, "rb") orelse return null;
    defer _ = std.c.fclose(f);
    var total: usize = 0;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.fread(&buf, 1, buf.len, f);
        total += n;
        if (n < buf.len) break;
    }
    return total;
}

fn writeRawBytes(path: [:0]const u8, bytes: []const u8) bool {
    const f = std.c.fopen(path.ptr, "wb") orelse return false;
    defer _ = std.c.fclose(f);
    return std.c.fwrite(bytes.ptr, 1, bytes.len, f) == bytes.len;
}

fn removeDirRecursive(dir_path: [:0]const u8) void {
    const d = std.c.opendir(dir_path.ptr) orelse return;
    defer _ = std.c.closedir(d);
    while (std.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
        var child_buf: [1024]u8 = undefined;
        const child = std.fmt.bufPrint(child_buf[0 .. child_buf.len - 1], "{s}/{s}", .{ dir_path, name }) catch continue;
        child_buf[child.len] = 0;
        _ = std.c.unlink(child_buf[0..child.len :0].ptr);
    }
    _ = std.c.rmdir(dir_path.ptr);
}

test "metal bridge: persistent MTL4Archive PSO cache hit, corrupt recovery, read-only fallback, and no-cache toggle" {
    const cache_dir: [:0]const u8 = ".zig-cache/refract_test_pso_cache";
    const int8_cache_dir: [:0]const u8 = ".zig-cache/refract_test_pso_cache_int8";
    const disabled_dir: [:0]const u8 = ".zig-cache/refract_test_pso_cache_disabled";
    removeDirRecursive(cache_dir);
    removeDirRecursive(int8_cache_dir);
    removeDirRecursive(disabled_dir);
    defer {
        removeDirRecursive(cache_dir);
        removeDirRecursive(int8_cache_dir);
        removeDirRecursive(disabled_dir);
    }

    // Preserve and restore environment variables on exit.
    const prev_dir_raw = std.c.getenv("REFRACT_PSO_CACHE_DIR");
    var prev_dir_buf: [512]u8 = @splat(0);
    var has_prev_dir = false;
    if (prev_dir_raw) |p| {
        const s = std.mem.span(p);
        if (s.len < prev_dir_buf.len) {
            @memcpy(prev_dir_buf[0..s.len], s);
            prev_dir_buf[s.len] = 0;
            has_prev_dir = true;
        }
    }
    const prev_no_raw = std.c.getenv("REFRACT_NO_PSO_CACHE");
    var prev_no_buf: [64]u8 = @splat(0);
    var has_prev_no = false;
    if (prev_no_raw) |p| {
        const s = std.mem.span(p);
        if (s.len < prev_no_buf.len) {
            @memcpy(prev_no_buf[0..s.len], s);
            prev_no_buf[s.len] = 0;
            has_prev_no = true;
        }
    }
    defer {
        if (has_prev_dir) {
            _ = setenv("REFRACT_PSO_CACHE_DIR", @ptrCast(&prev_dir_buf), 1);
        } else {
            _ = unsetenv("REFRACT_PSO_CACHE_DIR");
        }
        if (has_prev_no) {
            _ = setenv("REFRACT_NO_PSO_CACHE", @ptrCast(&prev_no_buf), 1);
        } else {
            _ = unsetenv("REFRACT_NO_PSO_CACHE");
        }
    }

    _ = unsetenv("REFRACT_NO_PSO_CACHE");
    _ = setenv("REFRACT_PSO_CACHE_DIR", cache_dir.ptr, 1);

    // Compute exact expected cache path for a 4-job probe batch so we can inspect, corrupt, and unlink it.
    var probe_cache_path_buf: [1024]u8 = undefined;
    var probe_cache_path: [:0]const u8 = undefined;
    {
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
        defer lib.deinit();

        var p0: refract.metal.Pipeline = undefined;
        var p1: refract.metal.Pipeline = undefined;
        var p2: refract.metal.Pipeline = undefined;
        var p3: ?refract.metal.Pipeline = null;
        const jobs = [_]refract.metal.Pipeline.ParallelJob{
            .{ .fn_name = "probe_vec_add_f32", .dst_req = &p0 },
            .{ .fn_name = "probe_dot_partial_f32", .dst_req = &p1 },
            .{ .fn_name = "probe_reduce_sum_f32", .dst_req = &p2 },
            .{ .fn_name = "nonexistent_optional_kernel_xyz", .dst_opt = &p3 },
        };
        probe_cache_path = refract.metal.Pipeline.resolvePersistentCachePath(
            &dev,
            &lib,
            &jobs,
            &probe_cache_path_buf,
        ) orelse return error.TestUnexpectedResult;
        _ = std.c.unlink(probe_cache_path.ptr);

        // 1. Cold miss + automatic atomic serialize.
        try refract.metal.Pipeline.initManyParallel(&dev, &lib, &jobs);
        defer {
            p0.deinit();
            p1.deinit();
            p2.deinit();
            if (p3) |*op| op.deinit();
        }
        try testing.expect(p3 == null);
    }
    defer _ = std.c.unlink(probe_cache_path.ptr);

    const serialized_size = fileSizeBytes(probe_cache_path) orelse return error.TestUnexpectedResult;
    try testing.expect(serialized_size > 1024);

    // Capture the first 64 bytes of the valid archive so we can also test truncated-header recovery.
    var trunc_hdr: [64]u8 = @splat(0);
    {
        const f = std.c.fopen(probe_cache_path.ptr, "rb") orelse return error.TestUnexpectedResult;
        defer _ = std.c.fclose(f);
        try testing.expectEqual(@as(usize, 64), std.c.fread(&trunc_hdr, 1, 64, f));
    }

    // 2a. Corrupt-archive recovery (arbitrary garbage bytes): verify silent recovery & repair.
    try testing.expect(writeRawBytes(probe_cache_path, "CORRUPT_MTL4_ARCHIVE_PAYLOAD"));
    try testing.expectEqual(@as(usize, 28), fileSizeBytes(probe_cache_path).?);
    {
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
        defer lib.deinit();

        var p0: refract.metal.Pipeline = undefined;
        var p1: refract.metal.Pipeline = undefined;
        var p2: refract.metal.Pipeline = undefined;
        var p3: ?refract.metal.Pipeline = null;
        const jobs = [_]refract.metal.Pipeline.ParallelJob{
            .{ .fn_name = "probe_vec_add_f32", .dst_req = &p0 },
            .{ .fn_name = "probe_dot_partial_f32", .dst_req = &p1 },
            .{ .fn_name = "probe_reduce_sum_f32", .dst_req = &p2 },
            .{ .fn_name = "nonexistent_optional_kernel_xyz", .dst_opt = &p3 },
        };
        try refract.metal.Pipeline.initManyParallel(&dev, &lib, &jobs);
        defer {
            p0.deinit();
            p1.deinit();
            p2.deinit();
            if (p3) |*op| op.deinit();
        }
        try testing.expect(p3 == null);
        try testing.expect(p0.max_total_threads_per_threadgroup >= 64);
    }
    const repaired_size = fileSizeBytes(probe_cache_path) orelse return error.TestUnexpectedResult;
    try testing.expect(repaired_size > 1024);

    // 2b. Truncated-archive recovery (valid magic header but truncated payload): verify silent recovery & repair.
    try testing.expect(writeRawBytes(probe_cache_path, &trunc_hdr));
    try testing.expectEqual(@as(usize, 64), fileSizeBytes(probe_cache_path).?);
    {
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
        defer lib.deinit();

        var p0: refract.metal.Pipeline = undefined;
        var p1: refract.metal.Pipeline = undefined;
        var p2: refract.metal.Pipeline = undefined;
        var p3: ?refract.metal.Pipeline = null;
        const jobs = [_]refract.metal.Pipeline.ParallelJob{
            .{ .fn_name = "probe_vec_add_f32", .dst_req = &p0 },
            .{ .fn_name = "probe_dot_partial_f32", .dst_req = &p1 },
            .{ .fn_name = "probe_reduce_sum_f32", .dst_req = &p2 },
            .{ .fn_name = "nonexistent_optional_kernel_xyz", .dst_opt = &p3 },
        };
        try refract.metal.Pipeline.initManyParallel(&dev, &lib, &jobs);
        defer {
            p0.deinit();
            p1.deinit();
            p2.deinit();
            if (p3) |*op| op.deinit();
        }
        try testing.expect(p3 == null);
        try testing.expect(p0.max_total_threads_per_threadgroup >= 64);
    }
    try testing.expect((fileSizeBytes(probe_cache_path) orelse 0) > 1024);

    // 2c. Warm hit on the repaired archive + live GPU execution parity check.
    {
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
        defer lib.deinit();

        var p0: refract.metal.Pipeline = undefined;
        var p1: refract.metal.Pipeline = undefined;
        var p2: refract.metal.Pipeline = undefined;
        var p3: ?refract.metal.Pipeline = null;
        const jobs = [_]refract.metal.Pipeline.ParallelJob{
            .{ .fn_name = "probe_vec_add_f32", .dst_req = &p0 },
            .{ .fn_name = "probe_dot_partial_f32", .dst_req = &p1 },
            .{ .fn_name = "probe_reduce_sum_f32", .dst_req = &p2 },
            .{ .fn_name = "nonexistent_optional_kernel_xyz", .dst_opt = &p3 },
        };
        try refract.metal.Pipeline.initManyParallel(&dev, &lib, &jobs);
        defer {
            p0.deinit();
            p1.deinit();
            p2.deinit();
            if (p3) |*op| op.deinit();
        }
        try testing.expect(p3 == null);

        const Params = extern struct { count: u32 };
        const n: usize = 128;
        const bytes: usize = n * @sizeOf(f32);
        const params = Params{ .count = n };
        var a = try dev.allocShared(bytes);
        defer a.deinit();
        var b = try dev.allocShared(bytes);
        defer b.deinit();
        var out = try dev.allocShared(bytes);
        defer out.deinit();
        for (try a.asSliceMut(f32), try b.asSliceMut(f32), 0..) |*av, *bv, i| {
            av.* = @floatFromInt(i);
            bv.* = 7.5;
        }
        var cb = try dev.beginCommandBuffer();
        defer cb.deinit();
        {
            var enc = try cb.beginComputeEncoder();
            defer enc.end();
            try enc.dispatchThreads(&p0, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &a, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        _ = try cb.commitAndWait(null, "warm_archive_parity");
        for (try out.asSliceConst(f32), 0..) |v, i| {
            try testing.expectEqual(@as(f32, @floatFromInt(i)) + 7.5, v);
        }
    }

    // 3. Large real metallib benchmark (Int8KernelLib & Qwen4KernelLib):
    //    measure cold miss + serialize vs fresh-Device warm MTL4Archive hit, and assert 0 leaks!
    var int8_cold_ms: f64 = 0;
    var int8_warm_ms: f64 = 0;
    var qwen4_cold_ms: f64 = 0;
    var qwen4_warm_ms: f64 = 0;
    {
        _ = setenv("REFRACT_PSO_CACHE_DIR", int8_cache_dir.ptr, 1);

        {
            var dev_cold = try refract.metal.Device.initDefault();
            defer dev_cold.deinit();
            const t0 = refract.metal.profiler.hostTimeNs();
            var int8_cold = try refract.metal.int8_kernels.Int8KernelLib.init(&dev_cold);
            const t1 = refract.metal.profiler.hostTimeNs();
            int8_cold.deinit();
            int8_cold_ms = @as(f64, @floatFromInt(t1 -| t0)) / 1e6;

            const tq0 = refract.metal.profiler.hostTimeNs();
            var q4_cold = try refract.qwen4.Qwen4KernelLib.init(&dev_cold);
            const tq1 = refract.metal.profiler.hostTimeNs();
            q4_cold.deinit();
            qwen4_cold_ms = @as(f64, @floatFromInt(tq1 -| tq0)) / 1e6;

            try testing.expectEqual(@as(usize, 0), dev_cold.accounting.live_buffer_count);
        }

        {
            var dev_warm = try refract.metal.Device.initDefault();
            defer dev_warm.deinit();
            const t2 = refract.metal.profiler.hostTimeNs();
            var int8_warm = try refract.metal.int8_kernels.Int8KernelLib.init(&dev_warm);
            const t3 = refract.metal.profiler.hostTimeNs();
            int8_warm.deinit();
            int8_warm_ms = @as(f64, @floatFromInt(t3 -| t2)) / 1e6;

            const tq2 = refract.metal.profiler.hostTimeNs();
            var q4_warm = try refract.qwen4.Qwen4KernelLib.init(&dev_warm);
            const tq3 = refract.metal.profiler.hostTimeNs();
            q4_warm.deinit();
            qwen4_warm_ms = @as(f64, @floatFromInt(tq3 -| tq2)) / 1e6;

            // Verify zero driver allocation growth across repeated warm archive loads (singleton shader heap plateaus).
            const drv_after_warm1 = dev_warm.driverCurrentAllocatedBytes();
            var int8_warm2 = try refract.metal.int8_kernels.Int8KernelLib.init(&dev_warm);
            int8_warm2.deinit();
            var q4_warm2 = try refract.qwen4.Qwen4KernelLib.init(&dev_warm);
            q4_warm2.deinit();
            const drv_after_warm2 = dev_warm.driverCurrentAllocatedBytes();

            try testing.expectEqual(@as(usize, 0), dev_warm.accounting.live_buffer_count);
            try testing.expect(drv_after_warm2 <= drv_after_warm1 + 256 * 1024);
        }
    }

    // 4. Unwritable/read-only cache dir graceful fallback (must succeed with 0 errors).
    {
        _ = setenv("REFRACT_PSO_CACHE_DIR", "/dev/null/refract_unwritable_pso_cache", 1);
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        var photon_lib = try refract.metal.PhotonKernelLib.init(&dev);
        defer photon_lib.deinit();
        try testing.expect(photon_lib.rmsnorm_f32.max_total_threads_per_threadgroup >= 64);
    }

    // 5. REFRACT_NO_PSO_CACHE=1 disables cache path resolution and writes nothing.
    {
        _ = setenv("REFRACT_PSO_CACHE_DIR", disabled_dir.ptr, 1);
        _ = setenv("REFRACT_NO_PSO_CACHE", "1", 1);
        var dev = try refract.metal.Device.initDefault();
        defer dev.deinit();
        var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
        defer lib.deinit();
        var p0: refract.metal.Pipeline = undefined;
        const jobs = [_]refract.metal.Pipeline.ParallelJob{
            .{ .fn_name = "probe_vec_add_f32", .dst_req = &p0 },
        };
        var tmp_buf: [1024]u8 = undefined;
        try testing.expect(refract.metal.Pipeline.resolvePersistentCachePath(&dev, &lib, &jobs, &tmp_buf) == null);
        try refract.metal.Pipeline.initManyParallel(&dev, &lib, &jobs);
        p0.deinit();
    }

    std.debug.print(
        "\n[metal-bridge-pso-cache] int8_lib: cold_miss_serialize={d:.2}ms -> warm_archive_hit={d:.2}ms | qwen4_lib: cold_miss_serialize={d:.2}ms -> warm_archive_hit={d:.2}ms | probe_archive={d}B repaired={d}B\n",
        .{ int8_cold_ms, int8_warm_ms, qwen4_cold_ms, qwen4_warm_ms, serialized_size, repaired_size },
    );
}

test "metal bridge: wired residency cap, unwired overflow dispatch parity, dynamic trim/promote, and headroom prefix budget" {
    var dev = try refract.metal.Device.initDefault();
    defer dev.deinit();

    const host_mem = dev.queryHostMemory();
    try testing.expect(host_mem.total_ram_bytes > 0);
    try testing.expect(host_mem.os_reserve_bytes >= 4 * 1024 * 1024 * 1024);
    try testing.expect(host_mem.default_wired_limit_bytes > 0);
    try testing.expect(host_mem.default_wired_limit_bytes <= dev.info.recommended_max_working_set_size);
    // Default wired limit is 0 (unwired on-demand residency to keep macOS memory pressure low).
    try testing.expectEqual(@as(u64, 0), dev.wiredLimitBytes());

    // Headroom-aware prefix budget scales down when weights leave tight headroom and honors explicit caps.
    const cap_8gib: u64 = 8 * 1024 * 1024 * 1024;
    const tight_weights = host_mem.default_wired_limit_bytes -| (512 * 1024 * 1024);
    const tight_budget = dev.computePrefixCacheBudgetBytes(tight_weights, cap_8gib, null);
    try testing.expect(tight_budget <= 256 * 1024 * 1024);
    try testing.expectEqual(@as(u64, 0), dev.computePrefixCacheBudgetBytes(host_mem.default_wired_limit_bytes, cap_8gib, null));
    try testing.expectEqual(@as(u64, 128 * 1024 * 1024), dev.computePrefixCacheBudgetBytes(tight_weights, cap_8gib, 128 * 1024 * 1024));

    // Set a strict 4 MiB wired cap and allocate 3 x 2 MiB long-lived buffers (6 MiB total):
    // first 2 fit in long_rset (4 MiB), 3rd spills to overflow_rset (2 MiB) and still executes cleanly on GPU.
    const cap_4mib: u64 = 4 * 1024 * 1024;
    const prev_lim = dev.setWiredLimitBytes(cap_4mib);
    defer _ = dev.setWiredLimitBytes(prev_lim);
    try testing.expectEqual(cap_4mib, dev.wiredLimitBytes());

    var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
    defer lib.deinit();
    var pipe = try lib.createPipeline("probe_vec_add_f32");
    defer pipe.deinit();

    const chunk: usize = 2 * 1024 * 1024;
    const n: usize = 256;
    const Params = extern struct { count: u32 };
    const params = Params{ .count = n };

    {
        var w0 = try dev.allocSharedLongLived(chunk);
        defer w0.deinit();
        var w1 = try dev.allocSharedLongLived(chunk);
        defer w1.deinit();
        var overflow_w2 = try dev.allocSharedLongLived(chunk);
        defer overflow_w2.deinit();
        var out = try dev.allocShared(n * @sizeOf(f32));
        defer out.deinit();

        const s0 = try w0.asSliceMut(f32);
        const s2 = try overflow_w2.asSliceMut(f32);
        for (0..n) |i| {
            s0[i] = @floatFromInt(i);
            s2[i] = 7.0;
        }

        // Dispatch using w0 (wired long_rset) + overflow_w2 (unwired overflow_rset) + out (transient_rset).
        var cb = try dev.beginCommandBuffer();
        defer cb.deinit();
        {
            var enc = try cb.beginComputeEncoder();
            defer enc.end();
            try enc.dispatchThreads(&pipe, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &w0, .index = 0 },
                .{ .buffer = &overflow_w2, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        _ = try cb.commitAndWait(null, "wired_overflow_dispatch");

        const out_s = try out.asSliceConst(f32);
        for (out_s, 0..) |v, i| {
            try testing.expectEqual(@as(f32, @floatFromInt(i)) + 7.0, v);
        }

        const st_capped = dev.queryResidencyStats();
        try testing.expectEqual(cap_4mib, st_capped.wired_limit_bytes);
        try testing.expectEqual(@as(u64, 2), st_capped.long_lived_alloc_count);
        try testing.expect(st_capped.long_lived_allocated_bytes <= cap_4mib);
        try testing.expectEqual(@as(u64, 1), st_capped.overflow_alloc_count);
        try testing.expect(st_capped.overflow_allocated_bytes >= chunk);

        // Dynamically lower cap to 0 -> all long-lived buffers move to overflow_rset cleanly.
        _ = dev.setWiredLimitBytes(0);
        const st_zero = dev.queryResidencyStats();
        try testing.expectEqual(@as(u64, 0), st_zero.long_lived_alloc_count);
        try testing.expectEqual(@as(u64, 3), st_zero.overflow_alloc_count);

        // Raise cap to 8 MiB -> all 3 promote back into long_rset.
        _ = dev.setWiredLimitBytes(8 * 1024 * 1024);
        const st_promoted = dev.queryResidencyStats();
        try testing.expectEqual(@as(u64, 3), st_promoted.long_lived_alloc_count);
        try testing.expectEqual(@as(u64, 0), st_promoted.overflow_alloc_count);
    }

    try testing.expectEqual(@as(usize, 0), dev.accounting.live_buffer_count);
    _ = dev.driverCurrentAllocatedBytes();
    const st_end = dev.queryResidencyStats();
    try testing.expectEqual(@as(u64, 0), st_end.long_lived_alloc_count);
    try testing.expectEqual(@as(u64, 0), st_end.overflow_alloc_count);
}

test "metal bridge: reusable command buffer tape replay, in-encoder copy/fill/blitBarrier, and fast dispatches" {
    var dev = try refract.metal.Device.initDefault();
    defer dev.deinit();

    // Preserve Refract's default wired_limit_bytes == 0 unwired residency.
    try testing.expectEqual(@as(u64, 0), dev.wiredLimitBytes());

    var lib = try dev.loadLibraryFromData(refract.metal.probe_metallib_bytes);
    defer lib.deinit();
    var pipe_add = try lib.createPipeline("probe_vec_add_f32");
    defer pipe_add.deinit();

    const driver_before = dev.driverCurrentAllocatedBytes();
    const Params = extern struct { count: u32 };
    const n: usize = 256;
    const bytes: usize = n * @sizeOf(f32);
    const params = Params{ .count = n };

    // 1. One-shot compute encoder: in-encoder fillBuffer + copyBuffer + blitBarrier + dispatch*Fast.
    {
        var a = try dev.allocShared(bytes);
        defer a.deinit();
        var b = try dev.allocShared(bytes);
        defer b.deinit();
        var tmp = try dev.allocPrivate(bytes);
        defer tmp.deinit();
        var out = try dev.allocShared(bytes);
        defer out.deinit();
        var indirect = try dev.allocShared(16);
        defer indirect.deinit();

        const a_s = try a.asSliceMut(f32);
        const b_s = try b.asSliceMut(f32);
        for (0..n) |i| {
            a_s[i] = @floatFromInt(i);
            b_s[i] = 2.5;
        }
        const ind_s = try indirect.asSliceMut(u32);
        ind_s[0] = 1; // 1 threadgroup of 256 threads
        ind_s[1] = 1;
        ind_s[2] = 1;
        ind_s[3] = 0;

        // Exercise explicit residency flush via C ABI.
        refract.metal.c_abi.refract_metal_device_flush_residency(dev.handle);

        var cb = try dev.beginCommandBuffer();
        defer cb.deinit();
        {
            var enc = try cb.beginComputeEncoderConcurrent();
            defer enc.end();

            // Fill `out` with 0xAA first, then overwrite via compute + copy.
            enc.fillBuffer(&out, 0, bytes, 0xAA);
            enc.blitBarrier();

            // tmp = a + b (via dispatchThreadsFast)
            enc.dispatchThreadsFast(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &a, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &tmp, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            enc.blitBarrier();

            // out = copy(tmp)
            enc.copyBuffer(&tmp, 0, &out, 0, bytes);
            enc.blitBarrier();

            // tmp = out + b (via dispatchThreadgroupsIndirectFast) -> a + 2*b
            enc.dispatchThreadgroupsIndirectFast(&pipe_add, &indirect, 0, .{ n, 1, 1 }, &.{
                .{ .buffer = &out, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &tmp, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            enc.executionBarrier();
            enc.memoryBarrier();

            // out = tmp + b (via dispatchThreadgroupsFast) -> a + 3*b
            enc.dispatchThreadgroupsFast(&pipe_add, .{ 1, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &tmp, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }
        _ = try cb.commitAndWait(null, "in_encoder_copy_fill_fast");

        const out_s = try out.asSliceConst(f32);
        for (out_s, 0..) |v, i| {
            try testing.expectEqual(@as(f32, @floatFromInt(i)) + 7.5, v);
        }
    }

    // 2. Reusable command buffer tape: record once (with fillBuffer, copyBuffer, blitBarrier,
    //    dispatchThreadsFast, dispatchThreadgroupsFast, dispatchThreadgroupsIndirectFast),
    //    then replay 5 times with mutated input data and verify exact numerical parity & timing.
    {
        var a = try dev.allocShared(bytes);
        defer a.deinit();
        var b = try dev.allocShared(bytes);
        defer b.deinit();
        var scratch = try dev.allocPrivate(bytes);
        defer scratch.deinit();
        var out = try dev.allocShared(bytes);
        defer out.deinit();
        var zeroed = try dev.allocShared(bytes);
        defer zeroed.deinit();
        var indirect = try dev.allocShared(16);
        defer indirect.deinit();

        const ind_s = try indirect.asSliceMut(u32);
        ind_s[0] = 1;
        ind_s[1] = 1;
        ind_s[2] = 1;
        ind_s[3] = 0;

        var reusable = try refract.metal.CommandBuffer.initReusable(&dev);
        defer reusable.deinit();
        {
            var enc = try reusable.beginComputeEncoderConcurrent();
            defer enc.end();

            // Fill zeroed with 0x00 on every replay.
            enc.fillBuffer(&zeroed, 0, bytes, 0x00);
            enc.blitBarrier();

            // scratch = a + b
            enc.dispatchThreadsFast(&pipe_add, .{ n, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &a, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &scratch, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            enc.memoryBarrier();

            // out = scratch + b (indirect) -> a + 2*b
            enc.dispatchThreadgroupsIndirectFast(&pipe_add, &indirect, 0, .{ n, 1, 1 }, &.{
                .{ .buffer = &scratch, .index = 0 },
                .{ .buffer = &b, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
            enc.blitBarrier();

            // scratch = copy(out) -> a + 2*b
            enc.copyBuffer(&out, 0, &scratch, 0, bytes);
            enc.blitBarrier();

            // out = scratch + zeroed (threadgroups) -> a + 2*b (proves fillBuffer ran before compute)
            enc.dispatchThreadgroupsFast(&pipe_add, .{ 1, 1, 1 }, .{ n, 1, 1 }, &.{
                .{ .buffer = &scratch, .index = 0 },
                .{ .buffer = &zeroed, .index = 1 },
                .{ .buffer = &out, .index = 2 },
            }, &.{refract.metal.BytesBinding.fromValue(Params, &params, 3)});
        }

        var profiler = refract.metal.Profiler.init(true);
        for (0..5) |iter| {
            const base: f32 = @floatFromInt(iter * 10);
            const delta: f32 = @as(f32, @floatFromInt(iter + 1)) * 1.5;
            const a_s = try a.asSliceMut(f32);
            const b_s = try b.asSliceMut(f32);
            const z_s = try zeroed.asSliceMut(f32);
            for (0..n) |i| {
                a_s[i] = base + @as(f32, @floatFromInt(i));
                b_s[i] = delta;
                z_s[i] = 999.0; // Must be overwritten with 0.0 by fillBuffer on replay!
            }

            if (iter == 0) {
                const sample = try reusable.replayAndWait(&profiler, "reusable_replay_timed");
                try testing.expect(sample.gpu_timestamps_valid);
                try testing.expect(sample.gpu_duration_ns > 0);
                try testing.expectEqual(@as(u32, 3), sample.dispatch_count);
            } else {
                _ = try reusable.replayAndWait(null, "reusable_replay_fast");
            }

            const out_s = try out.asSliceConst(f32);
            for (out_s, 0..) |v, i| {
                const expected = base + @as(f32, @floatFromInt(i)) + 2.0 * delta;
                try testing.expectEqual(expected, v);
            }
        }
        try testing.expectEqual(@as(usize, 1), profiler.samples().len);
    }

    try testing.expectEqual(@as(usize, 0), dev.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), dev.accounting.totalAllocatedBytes());
    const driver_after = dev.driverCurrentAllocatedBytes();
    try testing.expect(driver_after <= driver_before + 2 * 1024 * 1024);
}
