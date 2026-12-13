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

pub const BytesBinding = struct {
    ptr: *const anyopaque,
    length: u64,
    index: u32,

    pub fn fromValue(comptime T: type, value: *const T, index: u32) BytesBinding {
        return .{
            .ptr = @ptrCast(value),
            .length = @sizeOf(T),
            .index = index,
        };
    }
};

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
};

pub const Pipeline = struct {
    handle: c.PipelineHandle,
    max_total_threads_per_threadgroup: u64,
    thread_execution_width: u64,
    static_threadgroup_memory_length: u64,

    pub fn init(device: *Device, library: *const Library, fn_name: [:0]const u8) MetalError!Pipeline {
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_pipeline_create(
            device.handle,
            library.handle,
            fn_name.ptr,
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

    cmd: *CommandBuffer,
    handle: c.ComputeEncoderHandle,
    is_concurrent: bool = false,

    fn validateThreadgroup(self: *const ComputeEncoder, pipeline: *const Pipeline, tg: [3]u64) MetalError!void {
        if (tg[0] == 0 or tg[1] == 0 or tg[2] == 0) return error.InvalidThreadgroupSize;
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

    fn packBindings(
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
        c_bufs: *[max_bindings]c.BufferBinding,
        c_bytes: *[max_bindings]c.BytesBinding,
    ) MetalError!void {
        if (buffers.len > max_bindings or bytes_bindings.len > max_bindings) {
            return error.InvalidBufferBinding;
        }
        for (buffers, 0..) |b, i| {
            if (b.buffer.handle == null) return error.InvalidBufferBinding;
            if (b.offset >= b.buffer.logical_bytes) return error.InvalidBufferBinding;
            c_bufs[i] = .{
                .buffer = b.buffer.handle,
                .gpu_address = b.buffer.gpu_address + b.offset,
                .offset = b.offset,
                .index = b.index,
            };
        }
        for (bytes_bindings, 0..) |bb, i| {
            if (bb.length == 0 or bb.length > 4096) return error.InvalidBufferBinding;
            c_bytes[i] = .{
                .data = bb.ptr,
                .length = bb.length,
                .index = bb.index,
            };
        }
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

        var c_bufs: [max_bindings]c.BufferBinding = undefined;
        var c_bytes: [max_bindings]c.BytesBinding = undefined;
        try packBindings(buffers, bytes_bindings, &c_bufs, &c_bytes);

        c.refract_metal_compute_dispatch_threads(
            self.handle,
            pipeline.handle,
            grid[0],
            grid[1],
            grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_bufs else null,
            buffers.len,
            if (bytes_bindings.len > 0) &c_bytes else null,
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

        var c_bufs: [max_bindings]c.BufferBinding = undefined;
        var c_bytes: [max_bindings]c.BytesBinding = undefined;
        try packBindings(buffers, bytes_bindings, &c_bufs, &c_bytes);

        c.refract_metal_compute_dispatch_threadgroups(
            self.handle,
            pipeline.handle,
            tg_grid[0],
            tg_grid[1],
            tg_grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_bufs else null,
            buffers.len,
            if (bytes_bindings.len > 0) &c_bytes else null,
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

        var c_bufs: [max_bindings]c.BufferBinding = undefined;
        var c_bytes: [max_bindings]c.BytesBinding = undefined;
        try packBindings(buffers, bytes_bindings, &c_bufs, &c_bytes);

        c.refract_metal_compute_dispatch_threadgroups_indirect(
            self.handle,
            pipeline.handle,
            indirect_buf.handle,
            indirect_buf.gpu_address + indirect_offset,
            indirect_offset,
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_bufs else null,
            buffers.len,
            if (bytes_bindings.len > 0) &c_bytes else null,
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    /// Inserts a buffer-scope memory barrier when encoding into a concurrent compute encoder.
    /// No-op for standard serial compute encoders.
    pub fn memoryBarrier(self: *ComputeEncoder) void {
        if (!self.is_concurrent or self.handle == null) return;
        c.refract_metal_compute_memory_barrier(self.handle);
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

    /// Waits for a previously `commit()`-ed command buffer to finish and records timing.
    pub fn wait(
        self: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        const encode_ns = self.submit_ns -| self.created_ns;

        var timing: c.CommandTiming = undefined;
        var err_buf: [512]u8 = @splat(0);
        const ok = c.refract_metal_cmd_wait(self.handle, &timing, &err_buf, err_buf.len);
        const complete_ns = profiler_mod.hostTimeNs();

        if (!ok) {
            return error.CommandExecutionFailed;
        }

        const gpu = profiler_mod.secondsDeltaToNs(timing.gpu_start_s, timing.gpu_end_s);
        const sched = profiler_mod.secondsDeltaToNs(timing.kernel_start_s, timing.kernel_end_s);

        const sample = TimingSample{
            .label = label,
            .host_encode_ns = encode_ns,
            .host_submit_to_complete_ns = complete_ns -| self.submit_ns,
            .kernel_schedule_duration_ns = sched.ns,
            .gpu_duration_ns = gpu.ns,
            .dispatch_count = self.dispatch_count,
            .gpu_timestamps_valid = gpu.valid,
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
        try self.commit();
        return self.wait(profiler, label);
    }
};
