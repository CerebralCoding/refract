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
    peak_logical_bytes: u64 = 0,
    scope_peak_allocated_bytes: u64 = 0,
    scope_peak_logical_bytes: u64 = 0,
    live_buffer_count: usize = 0,

    // Atomic mirrors for race-free cross-thread telemetry inspection.
    atomic_logical_bytes: std.atomic.Value(u64) = .init(0),
    atomic_allocated_bytes: std.atomic.Value(u64) = .init(0),
    atomic_peak_allocated_bytes: std.atomic.Value(u64) = .init(0),
    atomic_peak_logical_bytes: std.atomic.Value(u64) = .init(0),
    atomic_scope_peak_allocated_bytes: std.atomic.Value(u64) = .init(0),
    atomic_scope_peak_logical_bytes: std.atomic.Value(u64) = .init(0),
    atomic_live_buffer_count: std.atomic.Value(usize) = .init(0),

    pub fn totalLogicalBytes(self: MemoryAccounting) u64 {
        return self.logical_shared_bytes + self.logical_private_bytes;
    }

    pub fn totalAllocatedBytes(self: MemoryAccounting) u64 {
        return self.allocated_shared_bytes + self.allocated_private_bytes;
    }

    pub fn atomicTotalLogicalBytes(self: *const MemoryAccounting) u64 {
        return self.atomic_logical_bytes.load(.acquire);
    }

    pub fn atomicTotalAllocatedBytes(self: *const MemoryAccounting) u64 {
        return self.atomic_allocated_bytes.load(.acquire);
    }

    pub fn atomicScopePeakAllocatedBytes(self: *const MemoryAccounting) u64 {
        return self.atomic_scope_peak_allocated_bytes.load(.acquire);
    }

    pub fn atomicScopePeakLogicalBytes(self: *const MemoryAccounting) u64 {
        return self.atomic_scope_peak_logical_bytes.load(.acquire);
    }

    pub fn atomicLiveBufferCount(self: *const MemoryAccounting) usize {
        return self.atomic_live_buffer_count.load(.acquire);
    }

    /// Resets the interval/scope high-water marks to the current live totals.
    /// Must be called on the device-owning thread.
    pub fn resetScopePeak(self: *MemoryAccounting) void {
        const cur_alloc = self.totalAllocatedBytes();
        const cur_logic = self.totalLogicalBytes();
        self.scope_peak_allocated_bytes = cur_alloc;
        self.scope_peak_logical_bytes = cur_logic;
        self.atomic_scope_peak_allocated_bytes.store(cur_alloc, .release);
        self.atomic_scope_peak_logical_bytes.store(cur_logic, .release);
    }

    fn updateAtomicMax(slot: *std.atomic.Value(u64), candidate: u64) void {
        var cur = slot.load(.monotonic);
        while (candidate > cur) {
            if (slot.cmpxchgWeak(cur, candidate, .acq_rel, .monotonic)) |actual| {
                cur = actual;
            } else {
                break;
            }
        }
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

    /// Queries the live Metal driver's `[MTLDevice currentAllocatedSize]` in bytes
    /// after reaping completed command buffers and draining deferred releases.
    pub fn driverCurrentAllocatedBytes(self: *const Device) u64 {
        return c.refract_metal_device_current_allocated_size(self.handle);
    }

    /// Lock-free read-only `[MTLDevice currentAllocatedSize]` safe for background polling threads.
    pub fn driverCurrentAllocatedBytesRaw(self: *const Device) u64 {
        return c.refract_metal_device_current_allocated_size_raw(self.handle);
    }

    /// Explicitly reaps completed command buffers, drains deferred buffer releases,
    /// and flushes the residency set at quiet/drain boundaries.
    pub fn drainDeferredReleases(self: *const Device) void {
        c.refract_metal_device_drain_deferred(self.handle);
    }

    pub fn resetAccountingScopePeak(self: *Device) void {
        self.accounting.resetScopePeak();
    }

    pub fn allocBuffer(self: *Device, length: usize, mode: buffer_mod.StorageMode) MetalError!buffer_mod.Buffer {
        return buffer_mod.Buffer.init(self, length, mode);
    }

    pub fn allocShared(self: *Device, length: usize) MetalError!buffer_mod.Buffer {
        return self.allocBuffer(length, .shared);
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

    pub fn beginCommandBuffer(self: *Device) MetalError!pipeline_mod.CommandBuffer {
        return pipeline_mod.CommandBuffer.init(self);
    }

    pub fn createCommandQueue(self: *Device) MetalError!pipeline_mod.CommandQueue {
        return pipeline_mod.CommandQueue.init(self);
    }

    pub fn hostPhysFootprintBytes() u64 {
        return c.refract_metal_host_phys_footprint_bytes();
    }

    pub fn hostResidentBytes() u64 {
        return c.refract_metal_host_resident_bytes();
    }

    pub fn hostMemorySnapshot() c.HostMemorySnapshot {
        var snap: c.HostMemorySnapshot = .{};
        _ = c.refract_metal_host_memory_snapshot(&snap);
        return snap;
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
        const total_alloc = self.accounting.totalAllocatedBytes();
        const total_logic = self.accounting.totalLogicalBytes();
        if (total_alloc > self.accounting.peak_allocated_bytes) {
            self.accounting.peak_allocated_bytes = total_alloc;
        }
        if (total_logic > self.accounting.peak_logical_bytes) {
            self.accounting.peak_logical_bytes = total_logic;
        }
        if (total_alloc > self.accounting.scope_peak_allocated_bytes) {
            self.accounting.scope_peak_allocated_bytes = total_alloc;
        }
        if (total_logic > self.accounting.scope_peak_logical_bytes) {
            self.accounting.scope_peak_logical_bytes = total_logic;
        }
        self.accounting.atomic_logical_bytes.store(total_logic, .release);
        self.accounting.atomic_allocated_bytes.store(total_alloc, .release);
        self.accounting.atomic_live_buffer_count.store(self.accounting.live_buffer_count, .release);
        MemoryAccounting.updateAtomicMax(&self.accounting.atomic_peak_allocated_bytes, total_alloc);
        MemoryAccounting.updateAtomicMax(&self.accounting.atomic_peak_logical_bytes, total_logic);
        MemoryAccounting.updateAtomicMax(&self.accounting.atomic_scope_peak_allocated_bytes, total_alloc);
        MemoryAccounting.updateAtomicMax(&self.accounting.atomic_scope_peak_logical_bytes, total_logic);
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
        self.accounting.atomic_logical_bytes.store(self.accounting.totalLogicalBytes(), .release);
        self.accounting.atomic_allocated_bytes.store(self.accounting.totalAllocatedBytes(), .release);
        self.accounting.atomic_live_buffer_count.store(self.accounting.live_buffer_count, .release);
    }
};
