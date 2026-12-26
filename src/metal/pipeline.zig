const std = @import("std");
const core = @import("../core/mod.zig");
const c = @import("c_abi.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const profiler_mod = @import("profiler.zig");

const MetalError = core.MetalError;
const Profiler = profiler_mod.Profiler;
const TimingSample = profiler_mod.TimingSample;

pub const BufferBinding = struct {
    buffer: *const Buffer,
    offset: u64 = 0,
    index: u32,
};

pub const BytesBinding = extern struct {
    ptr: *const anyopaque,
    length: u64,
    index: u32,
    _pad: u32 = 0,

    pub fn fromValue(comptime T: type, value: *const T, index: u32) BytesBinding {
        return .{
            .ptr = @ptrCast(value),
            .length = @sizeOf(T),
            .index = index,
        };
    }
};

comptime {
    if (@sizeOf(BytesBinding) != @sizeOf(c.BytesBinding)) {
        @compileError("BytesBinding ABI size mismatch with c.BytesBinding");
    }
    if (@offsetOf(BytesBinding, "ptr") != @offsetOf(c.BytesBinding, "data") or
        @offsetOf(BytesBinding, "length") != @offsetOf(c.BytesBinding, "length") or
        @offsetOf(BytesBinding, "index") != @offsetOf(c.BytesBinding, "index"))
    {
        @compileError("BytesBinding ABI layout mismatch with c.BytesBinding");
    }
}

pub const Library = struct {
    device: *Device,
    handle: c.LibraryHandle,

    pub fn initFromData(device: *Device, data: []const u8) MetalError!Library {
        if (data.len == 0) return error.LibraryLoadFailed;
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_library_create_from_data(
            device.handle,
            data.ptr,
            data.len,
            &err_buf,
            err_buf.len,
        ) orelse return error.LibraryLoadFailed;
        return .{
            .device = device,
            .handle = handle,
        };
    }

    pub fn initFromFile(device: *Device, path: [:0]const u8) MetalError!Library {
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_library_create_from_file(
            device.handle,
            path.ptr,
            &err_buf,
            err_buf.len,
        ) orelse return error.LibraryLoadFailed;
        return .{
            .device = device,
            .handle = handle,
        };
    }

    pub fn deinit(self: *Library) void {
        if (self.handle == null) return;
        c.refract_metal_library_release(self.handle);
        self.handle = null;
    }

    pub fn createPipeline(self: *const Library, fn_name: [:0]const u8) MetalError!Pipeline {
        return Pipeline.init(self.device, self, fn_name);
    }

    pub fn createPipelineWithOptions(
        self: *const Library,
        fn_name: [:0]const u8,
        options: PipelineOptions,
    ) MetalError!Pipeline {
        return Pipeline.initWithOptions(self.device, self, fn_name, options);
    }
};

pub const Archive = struct {
    handle: c.ArchiveHandle,

    pub fn initFromFile(device: *Device, path: [:0]const u8) MetalError!Archive {
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_archive_load_from_file(
            device.handle,
            path.ptr,
            &err_buf,
            err_buf.len,
        ) orelse return error.LibraryLoadFailed;
        return .{ .handle = handle };
    }

    pub fn deinit(self: *Archive) void {
        if (self.handle == null) return;
        c.refract_metal_archive_release(self.handle);
        self.handle = null;
    }
};

pub const PipelineOptions = struct {
    required_threads_per_threadgroup: ?[3]u64 = null,
    max_total_threads_per_threadgroup: u64 = 0,
    tg_size_multiple_of_simd: bool = false,
    lookup_archive: ?*const Archive = null,

    pub fn toC(self: PipelineOptions) c.PipelineOptions {
        const req = self.required_threads_per_threadgroup orelse [3]u64{ 0, 0, 0 };
        return .{
            .required_tg_x = req[0],
            .required_tg_y = req[1],
            .required_tg_z = req[2],
            .max_total_threads_per_threadgroup = self.max_total_threads_per_threadgroup,
            .tg_size_multiple_of_simd = self.tg_size_multiple_of_simd,
            .lookup_archive = if (self.lookup_archive) |a| a.handle else null,
        };
    }

    pub fn isDefault(self: PipelineOptions) bool {
        return self.required_threads_per_threadgroup == null and
            self.max_total_threads_per_threadgroup == 0 and
            !self.tg_size_multiple_of_simd and
            self.lookup_archive == null;
    }
};

pub const Pipeline = struct {
    handle: c.PipelineHandle,
    max_total_threads_per_threadgroup: u64,
    thread_execution_width: u64,
    static_threadgroup_memory_length: u64,

    pub fn init(device: *Device, library: *const Library, fn_name: [:0]const u8) MetalError!Pipeline {
        return initWithOptions(device, library, fn_name, .{});
    }

    pub fn initWithOptions(
        device: *Device,
        library: *const Library,
        fn_name: [:0]const u8,
        options: PipelineOptions,
    ) MetalError!Pipeline {
        var err_buf: [512]u8 = @splat(0);
        var c_opts = options.toC();
        const handle = c.refract_metal_pipeline_create_with_options(
            device.handle,
            library.handle,
            fn_name.ptr,
            if (options.isDefault()) null else &c_opts,
            &err_buf,
            err_buf.len,
        ) orelse {
            const msg_len = std.mem.indexOfScalar(u8, &err_buf, 0) orelse err_buf.len;
            if (std.mem.indexOf(u8, err_buf[0..msg_len], "not found") != null) {
                return error.FunctionNotFound;
            }
            return error.PipelineCreationFailed;
        };
        errdefer c.refract_metal_pipeline_release(handle);

        var info: c.PipelineInfo = undefined;
        if (!c.refract_metal_pipeline_query_info(handle, &info)) {
            return error.PipelineCreationFailed;
        }

        return .{
            .handle = handle,
            .max_total_threads_per_threadgroup = info.max_total_threads_per_threadgroup,
            .thread_execution_width = info.thread_execution_width,
            .static_threadgroup_memory_length = info.static_threadgroup_memory_length,
        };
    }

    pub fn deinit(self: *Pipeline) void {
        if (self.handle == null) return;
        c.refract_metal_pipeline_release(self.handle);
        self.handle = null;
    }

    pub const ParallelJob = struct {
        fn_name: [:0]const u8,
        dst_req: ?*Pipeline = null,
        dst_opt: ?*?Pipeline = null,
        enabled: bool = true,
        options: PipelineOptions = .{},
    };

    /// Compiles a batch of Metal compute pipelines from `library` concurrently across up to 8
    /// threads. On failure of any required pipeline, every already-created pipeline is released.
    pub fn initManyParallel(
        device: *Device,
        library: *const Library,
        jobs: []const ParallelJob,
    ) MetalError!void {
        if (jobs.len == 0) return;

        // Initialize all optional outputs to null up front so cleanup is always well-defined.
        for (jobs) |job| {
            if (job.dst_opt) |opt_ptr| opt_ptr.* = null;
        }

        const MAX_STACK_JOBS = 512;
        if (jobs.len > MAX_STACK_JOBS or jobs.len < 4) {
            var built: usize = 0;
            errdefer {
                var i: usize = built;
                while (i > 0) {
                    i -= 1;
                    const job = jobs[i];
                    if (job.dst_req) |p| p.deinit();
                    if (job.dst_opt) |opt_p| {
                        if (opt_p.*) |*p| p.deinit();
                        opt_p.* = null;
                    }
                }
            }
            for (jobs) |job| {
                if (job.dst_opt) |opt_p| {
                    opt_p.* = if (job.enabled) Pipeline.initWithOptions(device, library, job.fn_name, job.options) catch null else null;
                } else if (job.dst_req) |req_p| {
                    req_p.* = try Pipeline.initWithOptions(device, library, job.fn_name, job.options);
                }
                built += 1;
            }
            return;
        }

        var created: [MAX_STACK_JOBS]std.atomic.Value(bool) = undefined;
        for (0..jobs.len) |i| created[i] = std.atomic.Value(bool).init(false);

        const Ctx = struct {
            device: *Device,
            library: *const Library,
            jobs: []const ParallelJob,
            created: []std.atomic.Value(bool),
            next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
            err_lock: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
            first_err: ?MetalError = null,

            fn worker(ctx: *@This()) void {
                while (true) {
                    if (ctx.failed.load(.acquire)) return;
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len) return;
                    const job = ctx.jobs[idx];
                    if (job.dst_opt) |opt_p| {
                        if (job.enabled) {
                            if (Pipeline.initWithOptions(ctx.device, ctx.library, job.fn_name, job.options)) |p| {
                                opt_p.* = p;
                                ctx.created[idx].store(true, .release);
                            } else |_| {
                                opt_p.* = null;
                            }
                        } else {
                            opt_p.* = null;
                        }
                    } else if (job.dst_req) |req_p| {
                        const p = Pipeline.initWithOptions(ctx.device, ctx.library, job.fn_name, job.options) catch |err| {
                            while (ctx.err_lock.swap(true, .acquire)) {}
                            if (ctx.first_err == null) ctx.first_err = err;
                            ctx.err_lock.store(false, .release);
                            ctx.failed.store(true, .release);
                            return;
                        };
                        req_p.* = p;
                        ctx.created[idx].store(true, .release);
                    }
                }
            }
        };

        var ctx = Ctx{
            .device = device,
            .library = library,
            .jobs = jobs,
            .created = created[0..jobs.len],
        };

        const n_threads: usize = @min(@as(usize, 8), jobs.len);
        var threads: [8]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch null;
        }
        Ctx.worker(&ctx);
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |t| t.join();
        }

        if (ctx.first_err) |err| {
            for (0..jobs.len) |i| {
                if (!created[i].load(.acquire)) continue;
                const job = jobs[i];
                if (job.dst_req) |p| p.deinit();
                if (job.dst_opt) |opt_p| {
                    if (opt_p.*) |*p| p.deinit();
                    opt_p.* = null;
                }
            }
            return err;
        }
    }
};

pub const CommandQueue = struct {
    device: *Device,
    handle: c.QueueHandle,

    pub fn init(device: *Device) MetalError!CommandQueue {
        const handle = c.refract_metal_queue_create(device.handle) orelse
            return error.CommandQueueCreationFailed;
        return .{
            .device = device,
            .handle = handle,
        };
    }

    pub fn deinit(self: *CommandQueue) void {
        if (self.handle == null) return;
        c.refract_metal_queue_release(self.handle);
        self.handle = null;
    }

    pub fn beginCommandBuffer(self: *const CommandQueue) MetalError!CommandBuffer {
        return CommandBuffer.initOnQueue(self.device, self.handle);
    }
};

pub const ComputeEncoder = struct {
    pub const max_bindings: usize = 31;
    const fast_buf_cap: usize = 24;

    pub const IndirectGate = struct {
        buf: *const Buffer,
        slots: [][4]u32,
        next_slot: usize,
        end_slot: usize,
    };

    cmd: *CommandBuffer,
    handle: c.ComputeEncoderHandle,
    is_concurrent: bool = false,
    indirect_gate: ?IndirectGate = null,

    pub fn setIndirectGate(self: *ComputeEncoder, buf: *Buffer, start_slot: usize, max_slots: usize) MetalError!void {
        const raw = buf.asSliceMut(u32) catch return error.PrivateBufferNotCpuAccessible;
        const total_slots = raw.len / 4;
        if (start_slot + max_slots > total_slots) return error.InvalidBufferBinding;
        const slots_ptr: [*][4]u32 = @ptrCast(@alignCast(raw.ptr));
        self.indirect_gate = .{
            .buf = buf,
            .slots = slots_ptr[0..total_slots],
            .next_slot = start_slot,
            .end_slot = start_slot + max_slots,
        };
    }

    pub fn clearIndirectGate(self: *ComputeEncoder) void {
        self.indirect_gate = null;
    }

    inline fn validateThreadgroup(self: *const ComputeEncoder, pipeline: *const Pipeline, tg: [3]u64) MetalError!void {
        if (tg[0] == 0 or tg[1] == 0 or tg[2] == 0) return error.InvalidThreadgroupSize;
        if (tg[1] == 1 and tg[2] == 1) {
            if (tg[0] > pipeline.max_total_threads_per_threadgroup or
                tg[0] > self.cmd.device.info.max_threads_per_threadgroup[0])
            {
                return error.InvalidThreadgroupSize;
            }
            return;
        }
        const dev_max = self.cmd.device.info.max_threads_per_threadgroup;
        if (tg[0] > dev_max[0] or tg[1] > dev_max[1] or tg[2] > dev_max[2]) {
            return error.InvalidThreadgroupSize;
        }
        const xy = std.math.mul(u64, tg[0], tg[1]) catch return error.InvalidThreadgroupSize;
        const total = std.math.mul(u64, xy, tg[2]) catch return error.InvalidThreadgroupSize;
        if (total > pipeline.max_total_threads_per_threadgroup) {
            return error.InvalidThreadgroupSize;
        }
    }

    inline fn validateAndPackAddrs(
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
        out_addrs: []c.AddressBinding,
    ) MetalError!void {
        if (buffers.len > max_bindings or bytes_bindings.len > max_bindings) {
            return error.InvalidBufferBinding;
        }
        for (buffers, 0..) |b, i| {
            if (b.buffer.handle == null) return error.InvalidBufferBinding;
            if (b.offset >= b.buffer.logical_bytes) return error.InvalidBufferBinding;
            if (b.index >= max_bindings) return error.InvalidBufferBinding;
            out_addrs[i] = .{
                .gpu_address = b.buffer.gpu_address + b.offset,
                .index = b.index,
            };
        }
        for (bytes_bindings) |bb| {
            if (bb.length == 0 or bb.length > 4096) return error.InvalidBufferBinding;
            if (bb.index >= max_bindings) return error.InvalidBufferBinding;
        }
    }

    inline fn bytesBindingsPtr(bytes_bindings: []const BytesBinding) ?[*]const c.BytesBinding {
        return if (bytes_bindings.len > 0) @ptrCast(bytes_bindings.ptr) else null;
    }

    noinline fn dispatchThreadsLarge(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        var c_addrs: [max_bindings]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);
        c.refract_metal_compute_dispatch_threads_addr(
            self.handle,
            pipeline.handle,
            grid[0],
            grid[1],
            grid[2],
            tg[0],
            tg[1],
            tg[2],
            &c_addrs,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    noinline fn dispatchThreadgroupsLarge(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        tg_grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        var c_addrs: [max_bindings]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);
        c.refract_metal_compute_dispatch_threadgroups_addr(
            self.handle,
            pipeline.handle,
            tg_grid[0],
            tg_grid[1],
            tg_grid[2],
            tg[0],
            tg[1],
            tg[2],
            &c_addrs,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    noinline fn dispatchThreadgroupsIndirectLarge(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        indirect_gpu_addr: u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        var c_addrs: [max_bindings]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);
        c.refract_metal_compute_dispatch_threadgroups_indirect_addr(
            self.handle,
            pipeline.handle,
            indirect_gpu_addr,
            tg[0],
            tg[1],
            tg[2],
            &c_addrs,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    pub fn dispatchThreads(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return error.InvalidThreadgroupSize;
        try self.validateThreadgroup(pipeline, tg);

        if (self.indirect_gate) |*gate| {
            if (gate.next_slot >= gate.end_slot) return error.InvalidBufferBinding;
            const slot = gate.next_slot;
            gate.next_slot += 1;
            gate.slots[slot] = .{
                @intCast((grid[0] + tg[0] - 1) / tg[0]),
                @intCast((grid[1] + tg[1] - 1) / tg[1]),
                @intCast((grid[2] + tg[2] - 1) / tg[2]),
                0,
            };
            return self.dispatchThreadgroupsIndirect(
                pipeline,
                gate.buf,
                @as(u64, slot) * 16,
                tg,
                buffers,
                bytes_bindings,
            );
        }

        if (buffers.len > fast_buf_cap) {
            return self.dispatchThreadsLarge(pipeline, grid, tg, buffers, bytes_bindings);
        }
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);

        c.refract_metal_compute_dispatch_threads_addr(
            self.handle,
            pipeline.handle,
            grid[0],
            grid[1],
            grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    pub fn dispatchThreadgroups(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        tg_grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        if (tg_grid[0] == 0 or tg_grid[1] == 0 or tg_grid[2] == 0) return error.InvalidThreadgroupSize;
        try self.validateThreadgroup(pipeline, tg);

        if (self.indirect_gate) |*gate| {
            if (gate.next_slot >= gate.end_slot) return error.InvalidBufferBinding;
            const slot = gate.next_slot;
            gate.next_slot += 1;
            gate.slots[slot] = .{
                @intCast(tg_grid[0]),
                @intCast(tg_grid[1]),
                @intCast(tg_grid[2]),
                0,
            };
            return self.dispatchThreadgroupsIndirect(
                pipeline,
                gate.buf,
                @as(u64, slot) * 16,
                tg,
                buffers,
                bytes_bindings,
            );
        }

        if (buffers.len > fast_buf_cap) {
            return self.dispatchThreadgroupsLarge(pipeline, tg_grid, tg, buffers, bytes_bindings);
        }
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);

        c.refract_metal_compute_dispatch_threadgroups_addr(
            self.handle,
            pipeline.handle,
            tg_grid[0],
            tg_grid[1],
            tg_grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    pub fn dispatchThreadgroupsIndirect(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        indirect_buf: *const Buffer,
        indirect_offset: u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        try self.validateThreadgroup(pipeline, tg);
        const indirect_gpu_addr = indirect_buf.gpu_address + indirect_offset;

        if (buffers.len > fast_buf_cap) {
            return self.dispatchThreadgroupsIndirectLarge(pipeline, indirect_gpu_addr, tg, buffers, bytes_bindings);
        }
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);

        c.refract_metal_compute_dispatch_threadgroups_indirect_addr(
            self.handle,
            pipeline.handle,
            indirect_gpu_addr,
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    /// Inserts a buffer-scope memory barrier (`MTL4VisibilityOptionDevice`) when encoding into a
    /// concurrent compute encoder. No-op for standard serial compute encoders.
    pub fn memoryBarrier(self: *ComputeEncoder) void {
        if (!self.is_concurrent or self.handle == null) return;
        c.refract_metal_compute_memory_barrier(self.handle);
    }

    /// Inserts an execution-only barrier (`MTL4VisibilityOptionNone`, no cache flush) when encoding
    /// into a concurrent compute encoder — suitable for WAR hazards where subsequent dispatches
    /// overwrite previously read buffers. No-op for standard serial compute encoders.
    pub fn executionBarrier(self: *ComputeEncoder) void {
        if (!self.is_concurrent or self.handle == null) return;
        c.refract_metal_compute_execution_barrier(self.handle);
    }

    pub fn end(self: *ComputeEncoder) void {
        if (self.handle == null) return;
        c.refract_metal_compute_end(self.handle);
        self.handle = null;
    }
};

pub const BlitEncoder = struct {
    cmd: *CommandBuffer,
    handle: c.BlitEncoderHandle,

    pub fn copy(
        self: *BlitEncoder,
        src: *const Buffer,
        src_offset: u64,
        dst: *const Buffer,
        dst_offset: u64,
        size: u64,
    ) MetalError!void {
        if (self.handle == null) return error.CommandEncoderCreationFailed;
        if (size == 0) return error.InvalidTransferRange;
        if (src.handle == null or dst.handle == null) return error.InvalidBufferBinding;
        const src_end = std.math.add(u64, src_offset, size) catch return error.InvalidTransferRange;
        const dst_end = std.math.add(u64, dst_offset, size) catch return error.InvalidTransferRange;
        if (src_end > src.logical_bytes or dst_end > dst.logical_bytes) {
            return error.InvalidTransferRange;
        }
        if (!c.refract_metal_blit_copy(self.handle, src.handle, src_offset, dst.handle, dst_offset, size)) {
            return error.CommandEncoderCreationFailed;
        }
    }

    pub fn end(self: *BlitEncoder) void {
        if (self.handle == null) return;
        c.refract_metal_blit_end(self.handle);
        self.handle = null;
    }
};

pub const CommandBuffer = struct {
    device: *Device,
    handle: c.CommandBufferHandle,
    created_ns: u64,
    submit_ns: u64 = 0,
    dispatch_count: u32,
    committed: bool,

    pub fn init(device: *Device) MetalError!CommandBuffer {
        return initOnQueue(device, device.queue);
    }

    pub fn initOnQueue(device: *Device, queue: c.QueueHandle) MetalError!CommandBuffer {
        const start_ns = profiler_mod.hostTimeNs();
        const handle = c.refract_metal_cmd_create(queue) orelse
            return error.CommandBufferCreationFailed;
        return .{
            .device = device,
            .handle = handle,
            .created_ns = start_ns,
            .submit_ns = 0,
            .dispatch_count = 0,
            .committed = false,
        };
    }

    pub fn deinit(self: *CommandBuffer) void {
        if (self.handle == null) return;
        c.refract_metal_cmd_release(self.handle);
        self.handle = null;
    }

    pub fn beginComputeEncoder(self: *CommandBuffer) MetalError!ComputeEncoder {
        const enc = c.refract_metal_cmd_begin_compute(self.handle) orelse
            return error.CommandEncoderCreationFailed;
        return .{
            .cmd = self,
            .handle = enc,
            .is_concurrent = false,
        };
    }

    pub fn beginComputeEncoderConcurrent(self: *CommandBuffer) MetalError!ComputeEncoder {
        const enc = c.refract_metal_cmd_begin_compute_concurrent(self.handle) orelse
            return error.CommandEncoderCreationFailed;
        return .{
            .cmd = self,
            .handle = enc,
            .is_concurrent = true,
        };
    }

    pub fn beginBlitEncoder(self: *CommandBuffer) MetalError!BlitEncoder {
        const enc = c.refract_metal_cmd_begin_blit(self.handle) orelse
            return error.CommandEncoderCreationFailed;
        return .{
            .cmd = self,
            .handle = enc,
        };
    }

    pub fn encodeBlitCopy(
        self: *CommandBuffer,
        src: *const Buffer,
        src_offset: u64,
        dst: *const Buffer,
        dst_offset: u64,
        size: u64,
    ) MetalError!void {
        if (size == 0) return error.InvalidTransferRange;
        const src_end = std.math.add(u64, src_offset, size) catch return error.InvalidTransferRange;
        const dst_end = std.math.add(u64, dst_offset, size) catch return error.InvalidTransferRange;
        if (src_end > src.logical_bytes or dst_end > dst.logical_bytes) {
            return error.InvalidTransferRange;
        }
        if (!c.refract_metal_cmd_encode_blit_copy(self.handle, src.handle, src_offset, dst.handle, dst_offset, size)) {
            return error.CommandEncoderCreationFailed;
        }
    }

    /// Commits this command buffer asynchronously without blocking the host CPU.
    pub fn commit(self: *CommandBuffer) MetalError!void {
        self.submit_ns = profiler_mod.hostTimeNs();
        if (!c.refract_metal_cmd_commit(self.handle)) {
            return error.CommandExecutionFailed;
        }
        self.committed = true;
    }

    /// Commits this command buffer asynchronously with Metal 4 GPU feedback timing enabled.
    pub fn commitWithTiming(self: *CommandBuffer) MetalError!void {
        self.submit_ns = profiler_mod.hostTimeNs();
        if (!c.refract_metal_cmd_commit_with_timing(self.handle)) {
            return error.CommandExecutionFailed;
        }
        self.committed = true;
    }

    /// Waits for a previously `commit()`-ed command buffer to finish and records timing.
    pub fn wait(
        self: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        const encode_ns = self.submit_ns -| self.created_ns;
        const want_timing = if (profiler) |p| p.enabled else false;

        var timing: c.CommandTiming = undefined;
        const ok = c.refract_metal_cmd_wait(
            self.handle,
            if (want_timing) &timing else null,
            null,
            0,
        );
        const complete_ns = profiler_mod.hostTimeNs();

        if (!ok) {
            return error.CommandExecutionFailed;
        }

        const gpu_ns, const gpu_valid, const sched_ns = if (want_timing) blk: {
            const gpu = profiler_mod.secondsDeltaToNs(timing.gpu_start_s, timing.gpu_end_s);
            const sched = profiler_mod.secondsDeltaToNs(timing.kernel_start_s, timing.kernel_end_s);
            break :blk .{ gpu.ns, gpu.valid, sched.ns };
        } else .{ @as(u64, 0), false, @as(u64, 0) };

        const sample = TimingSample{
            .label = label,
            .host_encode_ns = encode_ns,
            .host_submit_to_complete_ns = complete_ns -| self.submit_ns,
            .kernel_schedule_duration_ns = sched_ns,
            .gpu_duration_ns = gpu_ns,
            .dispatch_count = self.dispatch_count,
            .gpu_timestamps_valid = gpu_valid,
        };
        if (profiler) |p| {
            p.record(sample);
        }
        return sample;
    }

    pub fn commitAndWait(
        self: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        const want_timing = if (profiler) |p| p.enabled else false;
        self.submit_ns = profiler_mod.hostTimeNs();
        const encode_ns = self.submit_ns -| self.created_ns;

        var timing: c.CommandTiming = undefined;
        const ok = c.refract_metal_cmd_commit_and_wait(
            self.handle,
            if (want_timing) &timing else null,
            null,
            0,
        );
        const complete_ns = profiler_mod.hostTimeNs();
        self.committed = true;

        if (!ok) {
            return error.CommandExecutionFailed;
        }

        const gpu_ns, const gpu_valid, const sched_ns = if (want_timing) blk: {
            const gpu = profiler_mod.secondsDeltaToNs(timing.gpu_start_s, timing.gpu_end_s);
            const sched = profiler_mod.secondsDeltaToNs(timing.kernel_start_s, timing.kernel_end_s);
            break :blk .{ gpu.ns, gpu.valid, sched.ns };
        } else .{ @as(u64, 0), false, @as(u64, 0) };

        const sample = TimingSample{
            .label = label,
            .host_encode_ns = encode_ns,
            .host_submit_to_complete_ns = complete_ns -| self.submit_ns,
            .kernel_schedule_duration_ns = sched_ns,
            .gpu_duration_ns = gpu_ns,
            .dispatch_count = self.dispatch_count,
            .gpu_timestamps_valid = gpu_valid,
        };
        if (profiler) |p| {
            p.record(sample);
        }
        return sample;
    }
};
