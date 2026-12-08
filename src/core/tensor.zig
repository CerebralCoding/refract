const std = @import("std");
const errors = @import("errors.zig");
const dtype_mod = @import("dtype.zig");
const shape_mod = @import("shape.zig");

const CoreError = errors.CoreError;
const DType = dtype_mod.DType;
const Shape = shape_mod.Shape;
const Strides = shape_mod.Strides;

pub const DeviceKind = enum(u8) {
    cpu = 0,
    metal_shared = 1,
    metal_private = 2,
};

pub const Ownership = enum(u8) {
    owned = 0,
    borrowed_mut = 1,
    borrowed_const = 2,
};

/// Pure metadata descriptor for a tensor buffer or view.
/// Contains no pointers and is shared across CPU reference code, Metal dispatch, and model IO.
pub const TensorDesc = struct {
    dtype: DType,
    shape: Shape,
    strides: Strides,
    byte_offset: usize,
    alignment: usize,

    pub fn initContiguous(dt: DType, dims: []const usize) CoreError!TensorDesc {
        return initContiguousAligned(dt, dims, dt.recommendedBufferAlignment());
    }

    pub fn initContiguousAligned(dt: DType, dims: []const usize, alignment: usize) CoreError!TensorDesc {
        const shape = try Shape.init(dims);
        const strides = try Strides.rowMajor(shape);
        return initStrided(dt, shape, strides, 0, alignment);
    }

    pub fn initStrided(
        dt: DType,
        shape: Shape,
        strides: Strides,
        byte_offset: usize,
        alignment: usize,
    ) CoreError!TensorDesc {
        if (strides.rank != shape.rank) return error.InvalidStride;
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
        if (alignment < dt.alignment()) return error.InvalidAlignment;
        if (byte_offset % dt.alignment() != 0) return error.InvalidAlignment;

        // Validate span and end-byte offset arithmetic against overflow.
        const span_bytes = try strides.requiredSpanBytes(shape, dt);
        _ = std.math.add(usize, byte_offset, span_bytes) catch return error.ByteSizeOverflow;

        return .{
            .dtype = dt,
            .shape = shape,
            .strides = strides,
            .byte_offset = byte_offset,
            .alignment = alignment,
        };
    }

    pub fn numel(self: *const TensorDesc) CoreError!usize {
        return self.shape.numel();
    }

    pub fn logicalByteSize(self: *const TensorDesc) CoreError!usize {
        return self.shape.byteSize(self.dtype);
    }

    pub fn requiredSpanBytes(self: *const TensorDesc) CoreError!usize {
        return self.strides.requiredSpanBytes(self.shape, self.dtype);
    }

    pub fn requiredBackingBytes(self: *const TensorDesc) CoreError!usize {
        const span = try self.requiredSpanBytes();
        return std.math.add(usize, self.byte_offset, span) catch return error.ByteSizeOverflow;
    }

    pub fn isContiguous(self: *const TensorDesc) bool {
        return self.strides.isRowMajorContiguous(self.shape);
    }

    pub fn isEmpty(self: *const TensorDesc) bool {
        return self.shape.isEmpty();
    }

    pub fn elementByteOffset(self: *const TensorDesc, indices: []const usize) CoreError!usize {
        const elem_off = try self.strides.elementOffset(self.shape, indices);
        const rel_bytes = std.math.mul(usize, elem_off, self.dtype.byteSize()) catch return error.ByteSizeOverflow;
        return std.math.add(usize, self.byte_offset, rel_bytes) catch return error.ByteSizeOverflow;
    }

    /// Validates that a backing buffer with address `base_addr` and length `total_bytes`
    /// satisfies alignment and bounds invariants for this descriptor.
    pub fn validateBacking(self: *const TensorDesc, base_addr: usize, total_bytes: usize) CoreError!void {
        if (self.byte_offset > total_bytes) return error.ByteOffsetOutOfBounds;
        const required = try self.requiredBackingBytes();
        if (required > total_bytes) return error.BufferTooSmall;
        if (!self.isEmpty()) {
            const effective_addr = std.math.add(usize, base_addr, self.byte_offset) catch return error.ByteOffsetOutOfBounds;
            if (effective_addr % self.alignment != 0) return error.InvalidAlignment;
        }
    }

    /// Zero-copy reshape for contiguous tensors with identical total element count.
    pub fn reshape(self: *const TensorDesc, new_dims: []const usize) CoreError!TensorDesc {
        if (!self.isContiguous()) return error.NonContiguous;
        const new_shape = try Shape.init(new_dims);
        if (try self.numel() != try new_shape.numel()) return error.ElementCountMismatch;
        const new_strides = try Strides.rowMajor(new_shape);
        return TensorDesc.initStrided(self.dtype, new_shape, new_strides, self.byte_offset, self.alignment);
    }

    /// Zero-copy axis swap producing a strided view descriptor.
    pub fn transpose(self: *const TensorDesc, axis_a: usize, axis_b: usize) CoreError!TensorDesc {
        if (axis_a >= self.shape.rank or axis_b >= self.shape.rank) return error.InvalidAxis;
        var new_shape = self.shape;
        var new_strides = self.strides;
        std.mem.swap(usize, &new_shape.dims[axis_a], &new_shape.dims[axis_b]);
        std.mem.swap(usize, &new_strides.values[axis_a], &new_strides.values[axis_b]);
        return TensorDesc.initStrided(self.dtype, new_shape, new_strides, self.byte_offset, self.alignment);
    }

    /// Zero-copy slice along `axis` for `[start, start + len)`.
    /// Downgrades guaranteed alignment to natural scalar alignment if `byte_offset` shifts off the prior boundary.
    pub fn sliceAxis(self: *const TensorDesc, axis: usize, start: usize, len: usize) CoreError!TensorDesc {
        if (axis >= self.shape.rank) return error.InvalidAxis;
        const dim_size = self.shape.dims[axis];
        const end = std.math.add(usize, start, len) catch return error.InvalidSliceRange;
        if (end > dim_size) return error.InvalidSliceRange;

        var new_shape = self.shape;
        new_shape.dims[axis] = len;

        const elem_shift = std.math.mul(usize, start, self.strides.values[axis]) catch return error.StrideOverflow;
        const byte_shift = std.math.mul(usize, elem_shift, self.dtype.byteSize()) catch return error.ByteSizeOverflow;
        const new_offset = std.math.add(usize, self.byte_offset, byte_shift) catch return error.ByteSizeOverflow;

        const effective_align: usize = if (new_offset % self.alignment == 0)
            self.alignment
        else
            self.dtype.alignment();

        return TensorDesc.initStrided(self.dtype, new_shape, self.strides, new_offset, effective_align);
    }
};

/// Host-accessible tensor with explicit owned vs borrowed-mut vs borrowed-const storage semantics.
pub const HostTensor = struct {
    pub const default_alignment: std.mem.Alignment = .@"16";

    pub const Storage = union(enum) {
        owned: struct {
            allocator: std.mem.Allocator,
            bytes: []align(default_alignment.toByteUnits()) u8,
        },
        borrowed_mut: []u8,
        borrowed_const: []const u8,
    };

    desc: TensorDesc,
    storage: Storage,

    /// Allocates a zero-initialized contiguous host tensor with 16-byte alignment.
    pub fn allocZeroed(allocator: std.mem.Allocator, dt: DType, dims: []const usize) (CoreError || std.mem.Allocator.Error)!HostTensor {
        const desc = try TensorDesc.initContiguousAligned(dt, dims, default_alignment.toByteUnits());
        const byte_len = try desc.requiredBackingBytes();
        const bytes = try allocator.alignedAlloc(u8, default_alignment, byte_len);
        @memset(bytes, 0);
        return .{
            .desc = desc,
            .storage = .{
                .owned = .{
                    .allocator = allocator,
                    .bytes = bytes,
                },
            },
        };
    }

    /// Creates a non-owning immutable view over a typed host slice.
    pub fn fromSliceConst(comptime T: type, data: []const T, dims: []const usize) CoreError!HostTensor {
        const dt = try DType.fromZigType(T);
        const shape = try Shape.init(dims);
        if (try shape.numel() != data.len) return error.ElementCountMismatch;
        const strides = try Strides.rowMajor(shape);
        const raw = std.mem.sliceAsBytes(data);
        const desc = try TensorDesc.initStrided(dt, shape, strides, 0, @alignOf(T));
        try desc.validateBacking(@intFromPtr(raw.ptr), raw.len);
        return .{
            .desc = desc,
            .storage = .{ .borrowed_const = raw },
        };
    }

    /// Creates a non-owning mutable view over a typed host slice.
    pub fn fromSliceMut(comptime T: type, data: []T, dims: []const usize) CoreError!HostTensor {
        const dt = try DType.fromZigType(T);
        const shape = try Shape.init(dims);
        if (try shape.numel() != data.len) return error.ElementCountMismatch;
        const strides = try Strides.rowMajor(shape);
        const raw = std.mem.sliceAsBytes(data);
        const desc = try TensorDesc.initStrided(dt, shape, strides, 0, @alignOf(T));
        try desc.validateBacking(@intFromPtr(raw.ptr), raw.len);
        return .{
            .desc = desc,
            .storage = .{ .borrowed_mut = raw },
        };
    }

    /// Releases owned memory; safe no-op on borrowed views.
    pub fn deinit(self: *HostTensor) void {
        switch (self.storage) {
            .owned => |owned| {
                owned.allocator.free(owned.bytes);
                self.storage = .{ .borrowed_const = &.{} };
            },
            .borrowed_mut, .borrowed_const => {},
        }
    }

    pub fn ownership(self: *const HostTensor) Ownership {
        return switch (self.storage) {
            .owned => .owned,
            .borrowed_mut => .borrowed_mut,
            .borrowed_const => .borrowed_const,
        };
    }

    pub fn rawBytesConst(self: *const HostTensor) []const u8 {
        return switch (self.storage) {
            .owned => |o| o.bytes,
            .borrowed_mut => |b| b,
            .borrowed_const => |b| b,
        };
    }

    pub fn rawBytesMut(self: *HostTensor) CoreError![]u8 {
        return switch (self.storage) {
            .owned => |o| o.bytes,
            .borrowed_mut => |b| b,
            .borrowed_const => error.ReadOnlyViolation,
        };
    }

    /// Returns a non-owning read-only view of this tensor.
    pub fn viewConst(self: *const HostTensor) HostTensor {
        return .{
            .desc = self.desc,
            .storage = .{ .borrowed_const = self.rawBytesConst() },
        };
    }

    /// Returns a non-owning mutable view; fails with `ReadOnlyViolation` if immutable.
    pub fn viewMut(self: *HostTensor) CoreError!HostTensor {
        return .{
            .desc = self.desc,
            .storage = .{ .borrowed_mut = try self.rawBytesMut() },
        };
    }

    /// Zero-copy non-owning slice along `axis` preserving const/mut permissions.
    pub fn subviewAxis(self: *HostTensor, axis: usize, start: usize, len: usize) CoreError!HostTensor {
        const sub_desc = try self.desc.sliceAxis(axis, start, len);
        const raw = self.rawBytesConst();
        try sub_desc.validateBacking(@intFromPtr(raw.ptr), raw.len);
        return switch (self.storage) {
            .owned => |o| .{ .desc = sub_desc, .storage = .{ .borrowed_mut = o.bytes } },
            .borrowed_mut => |b| .{ .desc = sub_desc, .storage = .{ .borrowed_mut = b } },
            .borrowed_const => |b| .{ .desc = sub_desc, .storage = .{ .borrowed_const = b } },
        };
    }

    /// Typed read-only contiguous slice access.
    pub fn asSliceConst(self: *const HostTensor, comptime T: type) CoreError![]const T {
        const expected = try DType.fromZigType(T);
        if (self.desc.dtype != expected) return error.DTypeMismatch;
        if (!self.desc.isContiguous()) return error.NonContiguous;
        const count = try self.desc.numel();
        if (count == 0) return &.{};
        const raw = self.rawBytesConst();
        const byte_len = try self.desc.logicalByteSize();
        const slice_bytes = raw[self.desc.byte_offset .. self.desc.byte_offset + byte_len];
        if (@intFromPtr(slice_bytes.ptr) % @alignOf(T) != 0) return error.InvalidAlignment;
        const aligned_ptr: [*]const T = @ptrCast(@alignCast(slice_bytes.ptr));
        return aligned_ptr[0..count];
    }

    /// Typed mutable contiguous slice access; fails if immutable or non-contiguous.
    pub fn asSliceMut(self: *HostTensor, comptime T: type) CoreError![]T {
        const expected = try DType.fromZigType(T);
        if (self.desc.dtype != expected) return error.DTypeMismatch;
        if (!self.desc.isContiguous()) return error.NonContiguous;
        const raw = try self.rawBytesMut();
        const count = try self.desc.numel();
        if (count == 0) return &.{};
        const byte_len = try self.desc.logicalByteSize();
        const slice_bytes = raw[self.desc.byte_offset .. self.desc.byte_offset + byte_len];
        if (@intFromPtr(slice_bytes.ptr) % @alignOf(T) != 0) return error.InvalidAlignment;
        const aligned_ptr: [*]T = @ptrCast(@alignCast(slice_bytes.ptr));
        return aligned_ptr[0..count];
    }
};
