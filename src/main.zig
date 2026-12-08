const std = @import("std");
const Io = std.Io;
const refract = @import("refract");
const build_options = @import("build_options");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    if (args.len < 2 or std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) {
        try printUsage(out);
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, args[1], "probe")) {
        try runProbeCommand(arena, out);
        try out.flush();
        return;
    }

    try out.print("refract: unsupported command '{s}'\n\n", .{args[1]});
    try printUsage(out);
    try out.flush();
    std.process.exit(2);
}

fn printUsage(out: *Io.Writer) !void {
    try out.print(
        \\Refract ({s}) — Hierarchical Inference Engine for Apple Silicon (Gate G0 Prototype)
        \\
        \\Usage:
        \\  refract probe       Inspect Apple Silicon Metal capabilities and run GPU parity self-test
        \\  refract --help      Show this help message
        \\
    , .{build_options.refract_version});
}

fn formatGiB(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

fn formatUs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1000.0;
}

fn runProbeCommand(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var device = try refract.metal.Device.initDefault();
    defer device.deinit();

    const info = &device.info;

    try out.print("=== Refract Apple Silicon Metal Probe ===\n", .{});
    try out.print("build_version                  : {s}\n", .{build_options.refract_version});
    try out.print("metal_shader_std               : {s}\n", .{build_options.metal_std});
    try out.print("metal_device_name              : {s}\n", .{info.name()});
    try out.print("metal_device_count             : {d}\n", .{info.device_count});
    try out.print("metal_registry_id              : 0x{x}\n", .{info.registry_id});
    try out.print("has_unified_memory             : {}\n", .{info.has_unified_memory});
    try out.print("recommended_max_working_set    : {d} bytes ({d:.2} GiB)\n", .{
        info.recommended_max_working_set_size,
        formatGiB(info.recommended_max_working_set_size),
    });
    try out.print("max_buffer_length              : {d} bytes ({d:.2} GiB)\n", .{
        info.max_buffer_length,
        formatGiB(info.max_buffer_length),
    });
    try out.print("max_threadgroup_memory         : {d} bytes\n", .{info.max_threadgroup_memory_length});
    try out.print("max_threads_per_threadgroup    : ({d}, {d}, {d})\n", .{
        info.max_threads_per_threadgroup[0],
        info.max_threads_per_threadgroup[1],
        info.max_threads_per_threadgroup[2],
    });
    try out.print("highest_apple_gpu_family       : Apple{d}\n", .{info.highest_apple_family});
    try out.print("gpu_families                   : Apple7={} Apple8={} Apple9={} Apple10={} Apple11={}\n", .{
        info.supports_apple7,
        info.supports_apple8,
        info.supports_apple9,
        info.supports_apple10,
        info.supports_apple11,
    });
    try out.print("metal_api_families             : Metal3={} Metal4={}\n", .{
        info.supports_metal3,
        info.supports_metal4,
    });
    try out.print("metal4_runtime_probes          : MTL4CommandQueue={} MTL4Compiler={} MTLTensor={} MTLTensorAttachments={}\n", .{
        info.supports_mtl4_command_queue,
        info.supports_mtl4_compiler,
        info.supports_mtl4_tensor,
        info.supports_mtl4_tensor_attachments,
    });
    try out.print("gpu_timestamp_frequency_hz     : {d}\n", .{info.timestamp_frequency_hz});
    try out.print("supports_bfloat16              : {}\n", .{info.supports_bfloat16});
    try out.print("embedded_probe_metallib_bytes  : {d}\n", .{refract.metal.probe_metallib_bytes.len});

    var profiler = refract.metal.Profiler.init(true);
    const res = try refract.probe.runFullSelfTest(allocator, &device, &profiler);

    try out.print("\n=== Metal Compute & Memory Self-Test (Synthetic Fixture) ===\n", .{});
    try out.print("pipeline_limits                : max_tg={d} simd_width={d}\n", .{
        res.vec_add_pipeline_max_tg,
        res.vec_add_pipeline_simd_width,
    });
    try out.print("vec_add_f32 (N={d})         : max_abs_err={e:.3} host_submit={d:.1}us gpu={d:.1}us (valid={})\n", .{
        res.vec_add_count,
        res.vec_add_max_abs_err,
        formatUs(res.vec_add_timing.host_submit_to_complete_ns),
        formatUs(res.vec_add_timing.gpu_duration_ns),
        res.vec_add_timing.gpu_timestamps_valid,
    });
    try out.print("dot_2stage_f32 (N={d})      : cpu_f64={d:.6} gpu_f32={d:.6} abs_err={e:.3} rel_err={e:.3} dispatches={d} host_submit={d:.1}us gpu={d:.1}us (valid={})\n", .{
        res.dot_count,
        res.dot_cpu_f64,
        res.dot_gpu_f32,
        res.dot_abs_err,
        res.dot_rel_err,
        res.dot_timing.dispatch_count,
        formatUs(res.dot_timing.host_submit_to_complete_ns),
        formatUs(res.dot_timing.gpu_duration_ns),
        res.dot_timing.gpu_timestamps_valid,
    });
    try out.print("private_blit ({d} bytes)   : verified={} host_submit={d:.1}us gpu={d:.1}us (valid={})\n", .{
        res.private_blit_bytes,
        res.private_blit_verified,
        formatUs(res.private_blit_timing.host_submit_to_complete_ns),
        formatUs(res.private_blit_timing.gpu_duration_ns),
        res.private_blit_timing.gpu_timestamps_valid,
    });
    try out.print("tracked_buffer_accounting      : live_buffers={d} live_allocated={d} peak_allocated={d}\n", .{
        device.accounting.live_buffer_count,
        device.accounting.totalAllocatedBytes(),
        res.peak_allocated_bytes,
    });
    try out.print("driver_current_allocated_bytes : before={d} peak={d} after={d}\n", .{
        res.driver_allocated_before,
        res.driver_allocated_peak,
        res.driver_allocated_after,
    });

    const summary = profiler.summary();
    try out.print("profiler_summary               : samples={d} total_dispatches={d} total_host_submit={d:.1}us total_gpu={d:.1}us\n", .{
        summary.sample_count,
        summary.total_dispatches,
        formatUs(summary.total_host_submit_to_complete_ns),
        formatUs(summary.total_gpu_duration_ns),
    });

    const vec_ok = res.vec_add_max_abs_err == 0.0;
    const dot_ok = res.dot_rel_err <= 1e-5;
    const accounting_ok = device.accounting.live_buffer_count == 0 and device.accounting.totalAllocatedBytes() == 0;
    const passed = vec_ok and dot_ok and res.private_blit_verified and accounting_ok;

    try out.print("self_test_status               : {s}\n", .{if (passed) "PASS" else "FAIL"});
    if (!passed) {
        try out.flush();
        std.process.exit(1);
    }
}
