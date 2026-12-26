const std = @import("std");
const core = @import("../core/mod.zig");
const c = @import("c_abi.zig");
const Device = @import("device.zig").Device;

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const TensorDesc = core.TensorDesc;

pub const StorageMode = enum(u8) {
    shared = 0,
    private = 1,

    pub fn toC(self: StorageMode) c.StorageMode {
        return switch (self) {
            .shared => .shared,
            .private => .private,
        };
    }

    pub fn toDeviceKind(self: StorageMode) core.DeviceKind {
        return switch (self) {
            .shared => .metal_shared,
            .private => .metal_private,
        };
    }
};

pub const ResidencyTier = enum(u8) {
    auto = 0,
    long_lived = 1,
    transient = 2,

    pub fn toC(self: ResidencyTier) c.ResidencyTier {
        return switch (self) {
            .auto => .auto,
            .long_lived => .long_lived,
            .transient => .transient,
        };
    }
};

/// Owning wrapper around a Metal `MTLBuffer` with explicit storage-mode enforcement and byte accounting.
pub const Buffer = struct {
    device: *Device,
    handle: c.BufferHandle,
    storage_mode: StorageMode,
    logical_bytes: u64,
    allocated_bytes: u64,
    gpu_address: u64,
    cpu_ptr: ?[*]u8 = null,

    pub fn init(device: *Device, length: usize, storage_mode: StorageMode) MetalError!Buffer {
        return initWithTier(device, length, storage_mode, .auto);
    }

    pub fn initWithTier(
        device: *Device,
        length: usize,
        storage_mode: StorageMode,
        tier: ResidencyTier,
    ) MetalError!Buffer {
        if (length == 0) return error.BufferAllocationFailed;
        const len_u64: u64 = @intCast(length);
        if (len_u64 > device.info.max_buffer_length) {
            return error.BufferSizeExceedsDeviceMax;
        }

        const handle = c.refract_metal_buffer_create_with_tier(
            device.handle,
            len_u64,
            storage_mode.toC(),
            tier.toC(),
        ) orelse return error.BufferAllocationFailed;

        const logical = c.refract_metal_buffer_length(handle);
        const allocated = c.refract_metal_buffer_allocated_size(handle);
        const gpu_addr = c.refract_metal_buffer_gpu_address(handle);
        const cpu_ptr: ?[*]u8 = if (storage_mode == .shared)
            @ptrCast(c.refract_metal_buffer_contents(handle))
        else
            null;

        device.recordBufferAlloc(storage_mode, logical, allocated);

        return .{
            .device = device,
            .handle = handle,
            .storage_mode = storage_mode,
            .logical_bytes = logical,
            .allocated_bytes = allocated,
            .gpu_address = gpu_addr,
            .cpu_ptr = cpu_ptr,
        };
    }

    /// Creates a zero-copy shared Metal buffer backed by an existing page-aligned host mapping
    /// (e.g. `mmap`ed weights/Engram tables). Caller must keep the host mapping alive until `deinit()`.
    pub fn initNoCopy(device: *Device, pointer: *anyopaque, length: usize) MetalError!Buffer {
        if (length == 0) return error.BufferAllocationFailed;
        const len_u64: u64 = @intCast(length);
        if (len_u64 > device.info.max_buffer_length) {
            return error.BufferSizeExceedsDeviceMax;
        }

        const handle = c.refract_metal_buffer_create_no_copy(device.handle, pointer, len_u64) orelse
            return error.BufferAllocationFailed;

        const logical = c.refract_metal_buffer_length(handle);
        const allocated = c.refract_metal_buffer_allocated_size(handle);
        const gpu_addr = c.refract_metal_buffer_gpu_address(handle);
        const cpu_ptr: ?[*]u8 = @ptrCast(c.refract_metal_buffer_contents(handle) orelse pointer);

        device.recordBufferAlloc(.shared, logical, allocated);

        return .{
            .device = device,
            .handle = handle,
            .storage_mode = .shared,
            .logical_bytes = logical,
            .allocated_bytes = allocated,
            .gpu_address = gpu_addr,
            .cpu_ptr = cpu_ptr,
        };
    }

    pub fn deinit(self: *Buffer) void {
        if (self.handle == null) return;
        c.refract_metal_buffer_release_on_device(self.device.handle, self.handle);
        self.handle = null;
        self.cpu_ptr = null;
        self.device.recordBufferFree(self.storage_mode, self.logical_bytes, self.allocated_bytes);
    }

    pub fn asBytesMut(self: *Buffer) MetalError![]u8 {
        if (self.storage_mode != .shared) return error.PrivateBufferNotCpuAccessible;
        const byte_ptr = self.cpu_ptr orelse blk: {
            const ptr = c.refract_metal_buffer_contents(self.handle) orelse
                return error.PrivateBufferNotCpuAccessible;
            const bp: [*]u8 = @ptrCast(ptr);
            self.cpu_ptr = bp;
            break :blk bp;
        };
        return byte_ptr[0..@intCast(self.logical_bytes)];
    }

    pub fn asBytesConst(self: *const Buffer) MetalError![]const u8 {
        if (self.storage_mode != .shared) return error.PrivateBufferNotCpuAccessible;
        const byte_ptr = self.cpu_ptr orelse blk: {
            const ptr = c.refract_metal_buffer_contents(self.handle) orelse
                return error.PrivateBufferNotCpuAccessible;
            break :blk @as([*]u8, @ptrCast(ptr));
        };
        return byte_ptr[0..@intCast(self.logical_bytes)];
    }

    pub fn asSliceMut(self: *Buffer, comptime T: type) (MetalError || CoreError)![]T {
        const raw = try self.asBytesMut();
        if (raw.len % @sizeOf(T) != 0) return error.BufferTooSmall;
        if (@intFromPtr(raw.ptr) % @alignOf(T) != 0) return error.InvalidAlignment;
        const typed: [*]T = @ptrCast(@alignCast(raw.ptr));
        return typed[0 .. raw.len / @sizeOf(T)];
    }

    pub fn asSliceConst(self: *const Buffer, comptime T: type) (MetalError || CoreError)![]const T {
        const raw = try self.asBytesConst();
        if (raw.len % @sizeOf(T) != 0) return error.BufferTooSmall;
        if (@intFromPtr(raw.ptr) % @alignOf(T) != 0) return error.InvalidAlignment;
        const typed: [*]const T = @ptrCast(@alignCast(raw.ptr));
        return typed[0 .. raw.len / @sizeOf(T)];
    }

    pub fn writeSlice(self: *Buffer, comptime T: type, src: []const T) (MetalError || CoreError)!void {
        const dst = try self.asBytesMut();
        const src_bytes = std.mem.sliceAsBytes(src);
        if (src_bytes.len > dst.len) return error.BufferTooSmall;
        @memcpy(dst[0..src_bytes.len], src_bytes);
    }

    pub fn readSlice(self: *const Buffer, comptime T: type, dst: []T) (MetalError || CoreError)!void {
        const src = try self.asBytesConst();
        const dst_bytes = std.mem.sliceAsBytes(dst);
        if (dst_bytes.len > src.len) return error.BufferTooSmall;
        @memcpy(dst_bytes, src[0..dst_bytes.len]);
    }

    /// Validates that `desc` fits inside this Metal buffer and meets alignment invariants.
    pub fn validateTensor(self: *const Buffer, desc: *const TensorDesc) CoreError!void {
        const base_addr: usize = switch (self.storage_mode) {
            .shared => blk: {
                const ptr = c.refract_metal_buffer_contents(self.handle) orelse return error.NotHostAccessible;
                break :blk @intFromPtr(ptr);
            },
            .private => @intCast(self.gpu_address),
        };
        try desc.validateBacking(base_addr, @intCast(self.logical_bytes));
    }
};
