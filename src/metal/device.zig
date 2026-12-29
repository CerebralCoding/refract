const std = @import("std");
const core = @import("../core/mod.zig");
const c = @import("c_abi.zig");
const buffer_mod = @import("buffer.zig");
const pipeline_mod = @import("pipeline.zig");

const MetalError = core.MetalError;

pub const DeviceInfo = struct {
    name_buf: [256]u8,
    name_len: usize,
    registry_id: u64,
    recommended_max_working_set_size: u64,
    max_buffer_length: u64,
    max_threadgroup_memory_length: u64,
    initial_allocated_size: u64,
    max_threads_per_threadgroup: [3]u64,
    timestamp_frequency_hz: u64,
    device_count: u32,
    highest_apple_family: u32,
    has_unified_memory: bool,
    supports_apple7: bool,
    supports_apple8: bool,
    supports_apple9: bool,
    supports_apple10: bool,
    supports_apple11: bool,
    supports_metal3: bool,
    supports_metal4: bool,
    supports_mtl4_command_queue: bool,
    supports_mtl4_compiler: bool,
    supports_mtl4_tensor: bool,
    supports_mtl4_tensor_attachments: bool,
    supports_bfloat16: bool,

    pub fn name(self: *const DeviceInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn fromC(raw: c.DeviceInfo) DeviceInfo {
        const len = std.mem.indexOfScalar(u8, &raw.name, 0) orelse raw.name.len;
        return .{
            .name_buf = raw.name,
            .name_len = len,
            .registry_id = raw.registry_id,
            .recommended_max_working_set_size = raw.recommended_max_working_set_size,
            .max_buffer_length = raw.max_buffer_length,
            .max_threadgroup_memory_length = raw.max_threadgroup_memory_length,
            .initial_allocated_size = raw.current_allocated_size,
            .max_threads_per_threadgroup = .{
                raw.max_threads_per_threadgroup_x,
                raw.max_threads_per_threadgroup_y,
                raw.max_threads_per_threadgroup_z,
            },
            .timestamp_frequency_hz = raw.timestamp_frequency_hz,
            .device_count = raw.device_count,
            .highest_apple_family = raw.highest_apple_family,
            .has_unified_memory = raw.has_unified_memory,
            .supports_apple7 = raw.supports_apple7,
            .supports_apple8 = raw.supports_apple8,
            .supports_apple9 = raw.supports_apple9,
            .supports_apple10 = raw.supports_apple10,
            .supports_apple11 = raw.supports_apple11,
            .supports_metal3 = raw.supports_metal3,
            .supports_metal4 = raw.supports_metal4,
            .supports_mtl4_command_queue = raw.supports_mtl4_command_queue,
            .supports_mtl4_compiler = raw.supports_mtl4_compiler,
            .supports_mtl4_tensor = raw.supports_mtl4_tensor,
            .supports_mtl4_tensor_attachments = raw.supports_mtl4_tensor_attachments,
            .supports_bfloat16 = raw.supports_bfloat16,
        };
    }
};

pub const MemoryAccounting = struct {
    logical_shared_bytes: u64 = 0,
    logical_private_bytes: u64 = 0,
    allocated_shared_bytes: u64 = 0,
    allocated_private_bytes: u64 = 0,
    peak_allocated_bytes: u64 = 0,
    live_buffer_count: usize = 0,

    pub fn totalLogicalBytes(self: MemoryAccounting) u64 {
        return self.logical_shared_bytes + self.logical_private_bytes;
    }

    pub fn totalAllocatedBytes(self: MemoryAccounting) u64 {
        return self.allocated_shared_bytes + self.allocated_private_bytes;
    }
};

/// Owning handle to an Apple Silicon Metal device and primary command queue with live byte accounting.
pub const Device = struct {
    handle: c.DeviceHandle,
    queue: c.QueueHandle,
    info: DeviceInfo,
    accounting: MemoryAccounting,

    pub fn initDefault() MetalError!Device {
        const dev = c.refract_metal_device_create_default() orelse return error.DeviceUnavailable;
        errdefer c.refract_metal_device_release(dev);

        var raw_info: c.DeviceInfo = undefined;
        if (!c.refract_metal_device_query_info(dev, &raw_info)) {
            return error.DeviceUnavailable;
        }

        const queue = c.refract_metal_queue_create(dev) orelse return error.CommandQueueCreationFailed;

        return .{
            .handle = dev,
            .queue = queue,
            .info = DeviceInfo.fromC(raw_info),
            .accounting = .{},
        };
    }

    pub fn deinit(self: *Device) void {
        if (self.queue != null) {
            c.refract_metal_queue_release(self.queue);
            self.queue = null;
        }
        if (self.handle != null) {
            c.refract_metal_device_release(self.handle);
            self.handle = null;
        }
    }

    /// Queries the live Metal driver's `[MTLDevice currentAllocatedSize]` in bytes.
    pub fn driverCurrentAllocatedBytes(self: *const Device) u64 {
        return c.refract_metal_device_current_allocated_size(self.handle);
    }

    pub fn queryResidencyStats(self: *const Device) c.ResidencyStats {
        var stats: c.ResidencyStats = std.mem.zeroes(c.ResidencyStats);
        _ = c.refract_metal_device_query_residency_stats(self.handle, &stats);
        return stats;
    }

    pub fn queryHostMemory(self: *const Device) c.HostMemoryInfo {
        var info: c.HostMemoryInfo = std.mem.zeroes(c.HostMemoryInfo);
        _ = c.refract_metal_device_query_host_memory(self.handle, &info);
        return info;
    }

    pub fn wiredLimitBytes(self: *const Device) u64 {
        return c.refract_metal_device_get_wired_limit(self.handle);
    }

    /// Sets the maximum byte budget wired in `refract.long_lived` (`MTLResidencySet`).
    /// Allocations beyond the limit remain valid on-demand in `refract.long_unwired` without
    /// forcing macOS wired RAM past the cap. Returns the previous limit.
    pub fn setWiredLimitBytes(self: *Device, limit_bytes: u64) u64 {
        return c.refract_metal_device_set_wired_limit(self.handle, limit_bytes);
    }

    pub fn flushResidency(self: *Device) void {
        c.refract_metal_device_flush_residency(self.handle);
    }

    /// Computes a safe prefix-cache GPU byte budget that respects both device working-set limits
    /// and the remaining headroom after subtracting resident model weights.
    pub fn computePrefixCacheBudgetBytes(
        self: *const Device,
        weights_gpu_bytes: u64,
        max_cap_bytes: u64,
        explicit_budget_bytes: ?u64,
    ) u64 {
        if (explicit_budget_bytes) |exp| return exp;
        const min_budget: u64 = 64 * 1024 * 1024;
        const host_mem = self.queryHostMemory();
        const ws_bytes = self.info.recommended_max_working_set_size;
        const ceiling: u64 = if (host_mem.default_wired_limit_bytes > 0)
            host_mem.default_wired_limit_bytes
        else if (ws_bytes > 0)
            (ws_bytes * 85) / 100
        else
            max_cap_bytes;

        const ws_share: u64 = if (ws_bytes > 0) (ws_bytes / 100) * 15 else max_cap_bytes;
        if (ceiling <= weights_gpu_bytes) return 0;
        const headroom = ceiling - weights_gpu_bytes;
        // Reserve at least 256 MiB for active session KV/scratch before caching old prefixes.
        if (headroom <= 256 * 1024 * 1024) return 0;
        const headroom_share = (headroom - 256 * 1024 * 1024) / 3;
        const chosen = @min(@min(ws_share, headroom_share), max_cap_bytes);
        return if (chosen < min_budget) chosen else chosen;
    }

    pub fn allocBuffer(self: *Device, length: usize, mode: buffer_mod.StorageMode) MetalError!buffer_mod.Buffer {
        return buffer_mod.Buffer.init(self, length, mode);
    }

    pub fn allocBufferWithTier(
        self: *Device,
        length: usize,
        mode: buffer_mod.StorageMode,
        tier: buffer_mod.ResidencyTier,
    ) MetalError!buffer_mod.Buffer {
        return buffer_mod.Buffer.initWithTier(self, length, mode, tier);
    }

    pub fn allocShared(self: *Device, length: usize) MetalError!buffer_mod.Buffer {
        return self.allocBuffer(length, .shared);
    }

    pub fn allocSharedLongLived(self: *Device, length: usize) MetalError!buffer_mod.Buffer {
        return self.allocBufferWithTier(length, .shared, .long_lived);
    }

    pub fn allocPrivateTransient(self: *Device, length: usize) MetalError!buffer_mod.Buffer {
        return self.allocBufferWithTier(length, .private, .transient);
    }

    pub fn allocSharedNoCopy(self: *Device, pointer: *anyopaque, length: usize) MetalError!buffer_mod.Buffer {
        return buffer_mod.Buffer.initNoCopy(self, pointer, length);
    }

    pub fn allocPrivate(self: *Device, length: usize) MetalError!buffer_mod.Buffer {
        return self.allocBuffer(length, .private);
    }

    pub fn loadLibraryFromData(self: *Device, data: []const u8) MetalError!pipeline_mod.Library {
        return pipeline_mod.Library.initFromData(self, data);
    }

    pub fn loadLibraryFromFile(self: *Device, path: [:0]const u8) MetalError!pipeline_mod.Library {
        return pipeline_mod.Library.initFromFile(self, path);
    }

    pub fn loadArchiveFromFile(self: *Device, path: [:0]const u8) MetalError!pipeline_mod.Archive {
        return pipeline_mod.Archive.initFromFile(self, path);
    }

    pub fn enablePipelineArchiveCapture(self: *Device) MetalError!void {
        var err_buf: [512]u8 = @splat(0);
        if (!c.refract_metal_device_enable_pipeline_archive_capture(self.handle, &err_buf, err_buf.len)) {
            return error.PipelineCreationFailed;
        }
    }

    pub fn savePipelineArchive(self: *Device, path: [:0]const u8) MetalError!void {
        var err_buf: [512]u8 = @splat(0);
        if (!c.refract_metal_device_save_pipeline_archive(self.handle, path.ptr, &err_buf, err_buf.len)) {
            return error.PipelineCreationFailed;
        }
    }

    pub fn setLookupArchive(self: *Device, archive: ?*const pipeline_mod.Archive) void {
        c.refract_metal_device_set_lookup_archive(
            self.handle,
            if (archive) |a| a.handle else null,
        );
    }

    pub fn beginCommandBuffer(self: *Device) MetalError!pipeline_mod.CommandBuffer {
        return pipeline_mod.CommandBuffer.init(self);
    }

    pub fn beginReusableCommandBuffer(self: *Device) MetalError!pipeline_mod.CommandBuffer {
        return pipeline_mod.CommandBuffer.initReusable(self);
    }

    pub fn createCommandQueue(self: *Device) MetalError!pipeline_mod.CommandQueue {
        return pipeline_mod.CommandQueue.init(self);
    }

    pub fn recordBufferAlloc(self: *Device, mode: buffer_mod.StorageMode, logical: u64, allocated: u64) void {
        switch (mode) {
            .shared => {
                self.accounting.logical_shared_bytes += logical;
                self.accounting.allocated_shared_bytes += allocated;
            },
            .private => {
                self.accounting.logical_private_bytes += logical;
                self.accounting.allocated_private_bytes += allocated;
            },
        }
        self.accounting.live_buffer_count += 1;
        const total = self.accounting.totalAllocatedBytes();
        if (total > self.accounting.peak_allocated_bytes) {
            self.accounting.peak_allocated_bytes = total;
        }
    }

    pub fn recordBufferFree(self: *Device, mode: buffer_mod.StorageMode, logical: u64, allocated: u64) void {
        switch (mode) {
            .shared => {
                self.accounting.logical_shared_bytes -|= logical;
                self.accounting.allocated_shared_bytes -|= allocated;
            },
            .private => {
                self.accounting.logical_private_bytes -|= logical;
                self.accounting.allocated_private_bytes -|= allocated;
            },
        }
        self.accounting.live_buffer_count -|= 1;
    }
};
