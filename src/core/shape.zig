const std = @import("std");
const errors = @import("errors.zig");
const dtype_mod = @import("dtype.zig");

const CoreError = errors.CoreError;
const DType = dtype_mod.DType;

/// Maximum tensor rank supported by the fixed-size ABI descriptor.
pub const MAX_RANK: usize = 8;

/// Rank-bounded tensor shape with overflow-checked element and byte arithmetic.
/// Dimensions may be 0 (explicitly representing empty tensors, e.g., empty prompts).
pub const Shape = struct {
    rank: u8,
    dims: [MAX_RANK]usize,

    pub fn scalar() Shape {
        return .{
            .rank = 0,
            .dims = @splat(0),
        };
    }

    pub fn init(dims_in: []const usize) CoreError!Shape {
        if (dims_in.len > MAX_RANK) return error.UnsupportedRank;

        var shape = Shape{
            .rank = @intCast(dims_in.len),
            .dims = @splat(0),
        };
        for (dims_in, 0..) |d, i| {
            shape.dims[i] = d;
        }

        // Validate element count and row-major suffix products against overflow eagerly.
        _ = try shape.numel();
        _ = try Strides.rowMajor(shape);
        return shape;
    }

    pub fn slice(self: *const Shape) []const usize {
        return self.dims[0..self.rank];
    }

    pub fn dim(self: *const Shape, axis: usize) CoreError!usize {
        if (axis >= self.rank) return error.InvalidAxis;
        return self.dims[axis];
    }

    pub fn isEmpty(self: *const Shape) bool {
        for (self.slice()) |d| {
            if (d == 0) return true;
        }
        return false;
    }

    pub fn eql(self: Shape, other: Shape) bool {
        if (self.rank != other.rank) return false;
        return std.mem.eql(usize, self.slice(), other.slice());
    }

    /// Checked total element count. Rank-0 scalar has 1 element; any zero dim yields 0.
    pub fn numel(self: *const Shape) CoreError!usize {
        if (self.isEmpty()) return 0;
        var prod: usize = 1;
        for (self.slice()) |d| {
            prod = std.math.mul(usize, prod, d) catch return error.ShapeOverflow;
        }
        return prod;
    }

    /// Checked logical byte count for a dense (or block-quantized) tensor of `dt`.
    pub fn byteSize(self: *const Shape, dt: DType) CoreError!usize {
        return dt.tensorByteSize(self.slice());
    }

    /// Right-aligned broadcasting shape compatibility (standard array broadcasting).
    pub fn broadcastWith(self: Shape, other: Shape) CoreError!Shape {
        const out_rank: usize = @max(self.rank, other.rank);
        if (out_rank > MAX_RANK) return error.UnsupportedRank;

        var out_dims: [MAX_RANK]usize = @splat(0);
        var i: usize = 0;
        while (i < out_rank) : (i += 1) {
            const a: usize = if (i < self.rank) self.dims[self.rank - 1 - i] else 1;
            const b: usize = if (i < other.rank) other.dims[other.rank - 1 - i] else 1;

            const merged: usize = if (a == b)
                a
            else if (a == 1)
                b
            else if (b == 1)
                a
            else
                return error.IncompatibleBroadcast;

            out_dims[out_rank - 1 - i] = merged;
        }

        return Shape.init(out_dims[0..out_rank]);
    }
};

/// Element strides corresponding to each axis of a tensor shape.
pub const Strides = struct {
    rank: u8,
    values: [MAX_RANK]usize,

    pub fn scalar() Strides {
        return .{
            .rank = 0,
            .values = @splat(0),
        };
    }

    pub fn fromSlice(values_in: []const usize) CoreError!Strides {
        if (values_in.len > MAX_RANK) return error.UnsupportedRank;
        var s = Strides{
            .rank = @intCast(values_in.len),
            .values = @splat(0),
        };
        for (values_in, 0..) |v, i| {
            s.values[i] = v;
        }
        return s;
    }

    /// Computes canonical row-major (C-contiguous) element strides with overflow checks.
    pub fn rowMajor(shape: Shape) CoreError!Strides {
        var s = Strides{
            .rank = shape.rank,
            .values = @splat(0),
        };
        if (shape.rank == 0) return s;

        var running: usize = 1;
        var idx: usize = shape.rank;
        while (idx > 0) {
            idx -= 1;
            s.values[idx] = running;
            const d = shape.dims[idx];
            if (d == 0) {
                running = 0;
            } else if (running != 0) {
                running = std.math.mul(usize, running, d) catch return error.ShapeOverflow;
            }
        }
        return s;
    }

    pub fn slice(self: *const Strides) []const usize {
        return self.values[0..self.rank];
    }

    pub fn eql(self: Strides, other: Strides) bool {
        if (self.rank != other.rank) return false;
        return std.mem.eql(usize, self.slice(), other.slice());
    }

    /// Returns true if the layout visits all elements in canonical dense row-major order.
    /// Axes of length 1 do not constrain contiguity because their only valid index is 0.
    pub fn isRowMajorContiguous(self: Strides, shape: Shape) bool {
        if (self.rank != shape.rank) return false;
        if (shape.rank == 0 or shape.isEmpty()) return true;

        var expected_stride: usize = 1;
        var idx: usize = shape.rank;
        while (idx > 0) {
            idx -= 1;
            const d = shape.dims[idx];
            if (d == 1) continue;
            if (self.values[idx] != expected_stride) return false;
            expected_stride = std.math.mul(usize, expected_stride, d) catch return false;
        }
        return true;
    }

    /// Checked element offset for multi-dimensional coordinates `indices`.
    pub fn elementOffset(self: Strides, shape: Shape, indices: []const usize) CoreError!usize {
        if (self.rank != shape.rank) return error.InvalidStride;
        if (indices.len != shape.rank) return error.IndexOutOfBounds;

        var offset: usize = 0;
        for (indices, 0..) |coord, axis| {
            if (coord >= shape.dims[axis]) return error.IndexOutOfBounds;
            const term = std.math.mul(usize, coord, self.values[axis]) catch return error.StrideOverflow;
            offset = std.math.add(usize, offset, term) catch return error.StrideOverflow;
        }
        return offset;
    }

    /// Minimum backing element span required to safely address every valid index.
    /// Empty tensors require 0 elements; non-empty tensors require `1 + sum_i (dims[i] - 1) * strides[i]`.
    pub fn requiredSpanElements(self: Strides, shape: Shape) CoreError!usize {
        if (self.rank != shape.rank) return error.InvalidStride;
        if (shape.isEmpty()) return 0;

        var max_index: usize = 0;
        for (0..shape.rank) |axis| {
            const extent = shape.dims[axis] - 1;
            if (extent == 0) continue;
            const term = std.math.mul(usize, extent, self.values[axis]) catch return error.StrideOverflow;
            max_index = std.math.add(usize, max_index, term) catch return error.StrideOverflow;
        }
        return std.math.add(usize, max_index, 1) catch return error.StrideOverflow;
    }

    /// Minimum backing byte span required from the tensor's `byte_offset`.
    pub fn requiredSpanBytes(self: Strides, shape: Shape, dt: DType) CoreError!usize {
        if (dt.isBlockQuantized()) {
            if (self.rank != shape.rank) return error.InvalidStride;
            if (!self.isRowMajorContiguous(shape)) return error.NonContiguous;
            return dt.tensorByteSize(shape.slice());
        }
        const elems = try self.requiredSpanElements(shape);
        return std.math.mul(usize, elems, dt.byteSize()) catch return error.ByteSizeOverflow;
    }

    /// Computes broadcasted strides from `src_shape` to `target_shape` (0-stride along expanded axes).
    pub fn broadcastTo(self: Strides, src_shape: Shape, target_shape: Shape) CoreError!Strides {
        if (self.rank != src_shape.rank) return error.InvalidStride;
        if (src_shape.rank > target_shape.rank) return error.IncompatibleBroadcast;

        var out = Strides{
            .rank = target_shape.rank,
            .values = @splat(0),
        };
        const rank_diff = target_shape.rank - src_shape.rank;
        for (0..target_shape.rank) |axis| {
            if (axis < rank_diff) {
                out.values[axis] = 0;
            } else {
                const src_axis = axis - rank_diff;
                const src_dim = src_shape.dims[src_axis];
                const dst_dim = target_shape.dims[axis];
                if (src_dim == dst_dim) {
                    out.values[axis] = self.values[src_axis];
                } else if (src_dim == 1) {
                    out.values[axis] = 0;
                } else {
                    return error.IncompatibleBroadcast;
                }
            }
        }
        return out;
    }
};
