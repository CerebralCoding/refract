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
