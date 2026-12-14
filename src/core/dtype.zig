const std = @import("std");
const errors = @import("errors.zig");
const CoreError = errors.CoreError;

/// Deterministic IEEE-like BFloat16 storage container (1 sign, 8 exponent, 7 mantissa bits).
pub const Bf16 = packed struct(u16) {
    bits: u16,

    pub fn fromF32(value: f32) Bf16 {
        const u: u32 = @bitCast(value);
        // Preserve NaN payload (quiet NaN)
        if ((u & 0x7fff_ffff) > 0x7f80_0000) {
            return .{ .bits = @truncate((u >> 16) | 0x0040) };
        }
        // Round to nearest even
        const lsb: u32 = (u >> 16) & 1;
        const rounding_bias: u32 = 0x7fff + lsb;
        const rounded: u32 = u +% rounding_bias;
        return .{ .bits = @truncate(rounded >> 16) };
    }

    pub fn toF32(self: Bf16) f32 {
        const u: u32 = @as(u32, self.bits) << 16;
        return @bitCast(u);
    }
};

/// Canonical tensor element data types supported by the Refract Core Tensor ABI.
pub const DType = enum(u8) {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
    u32 = 3,
    i32 = 4,
    u8 = 5,
    i8 = 6,
    /// Canonical Refract 8.125-bpw HINT8 (`I8-H256-B256F`) 2D weight matrix `[N, K]` (`K % 256 == 0`).
    /// Payload: `[N * K] i8` row-major signed-FWHT rotated weights + `[(K / 256) * N] f32` block-major scales.
    hint8_b256 = 7,
    /// Reserved canonical 4.375-bpw HINT4L (`L4G16-H256-B256F`) 2D weight matrix `[N, K]` (`K % 256 == 0`).
    /// Payload: `[N * (K / 2)] u8` packed 4-bit LUT indices + `[(K / 256) * 16] i8` block LUTs + `[(K / 256) * N] f32` scales.
    hint4l_g16_b256 = 8,
    /// Canonical Refract 8.0-bpw HINT8-PC (`I8-H256-PC`) 2D weight matrix `[N, K]` (`K % 256 == 0`).
    /// Payload: `[N * K] i8` row-major signed-FWHT rotated weights + `[N] f32` per-channel scales.
    hint8_pc = 9,

    pub const recommended_buffer_alignment: usize = 16;
    pub const block_quant_alignment_cols: usize = 256;

    pub fn fromTag(tag: u8) CoreError!DType {
        return switch (tag) {
            0 => .f32,
            1 => .f16,
            2 => .bf16,
            3 => .u32,
            4 => .i32,
            5 => .u8,
            6 => .i8,
            7 => .hint8_b256,
            8 => .hint4l_g16_b256,
            9 => .hint8_pc,
            else => error.UnsupportedDType,
        };
    }

    pub fn fromName(text: []const u8) CoreError!DType {
        if (std.mem.eql(u8, text, "f32")) return .f32;
        if (std.mem.eql(u8, text, "f16")) return .f16;
        if (std.mem.eql(u8, text, "bf16")) return .bf16;
        if (std.mem.eql(u8, text, "u32")) return .u32;
        if (std.mem.eql(u8, text, "i32")) return .i32;
        if (std.mem.eql(u8, text, "u8")) return .u8;
        if (std.mem.eql(u8, text, "i8")) return .i8;
        if (std.mem.eql(u8, text, "hint8_b256")) return .hint8_b256;
        if (std.mem.eql(u8, text, "hint4l_g16_b256")) return .hint4l_g16_b256;
        if (std.mem.eql(u8, text, "hint8_pc")) return .hint8_pc;
        return error.UnsupportedDType;
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .f16 => "f16",
            .bf16 => "bf16",
            .u32 => "u32",
            .i32 => "i32",
            .u8 => "u8",
            .i8 => "i8",
            .hint8_b256 => "hint8_b256",
            .hint4l_g16_b256 => "hint4l_g16_b256",
            .hint8_pc => "hint8_pc",
        };
    }

    /// Scalar element byte size (scalar dtypes `0..6`). For block-quantized dtypes, use `tensorByteSize(dims)`.
    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32, .u32, .i32 => 4,
            .f16, .bf16 => 2,
            .u8, .i8, .hint8_b256, .hint4l_g16_b256, .hint8_pc => 1,
        };
    }

    pub fn bitWidth(self: DType) u16 {
        return @intCast(self.byteSize() * 8);
    }

    /// Minimum natural byte alignment required for safe typed loads/stores.
    /// Block-quantized payloads embed trailing `f32` block scales at 16-byte-aligned offsets, requiring 4-byte alignment.
    pub fn alignment(self: DType) usize {
        return switch (self) {
            .hint8_b256, .hint4l_g16_b256, .hint8_pc => @alignOf(f32),
            else => self.byteSize(),
        };
    }

    /// Alignment recommended for SIMD / Metal buffer base addresses.
    pub fn recommendedBufferAlignment(self: DType) usize {
        return @max(self.alignment(), recommended_buffer_alignment);
    }

    pub fn isFloatingPoint(self: DType) bool {
        return switch (self) {
            .f32, .f16, .bf16 => true,
            .u32, .i32, .u8, .i8, .hint8_b256, .hint4l_g16_b256, .hint8_pc => false,
        };
    }

    pub fn isSignedInteger(self: DType) bool {
        return self == .i32 or self == .i8;
    }

    pub fn isUnsignedInteger(self: DType) bool {
        return self == .u32 or self == .u8;
    }

    pub fn isBlockQuantized(self: DType) bool {
        return self == .hint8_b256 or self == .hint4l_g16_b256 or self == .hint8_pc;
    }

    /// Returns true if `dims` is structurally valid for `self`.
    /// Block-quantized dtypes require 2D `[N, K]` with `N > 0`, `K > 0`, and `K % 256 == 0`.
    pub fn isValidShapeForDType(self: DType, dims: []const usize) bool {
        if (!self.isBlockQuantized()) return true;
        return dims.len == 2 and dims[0] > 0 and dims[1] > 0 and (dims[1] % block_quant_alignment_cols) == 0;
    }

    /// Exact checked serialized payload byte length for a tensor of shape `dims` and dtype `self`.
    pub fn tensorByteSize(self: DType, dims: []const usize) CoreError!usize {
        switch (self) {
            .hint8_b256 => {
                if (!self.isValidShapeForDType(dims)) return error.InvalidShape;
                const rows = dims[0];
                const cols = dims[1];
                const weight_bytes = std.math.mul(usize, rows, cols) catch return error.ByteSizeOverflow;
                const num_blocks = cols / block_quant_alignment_cols;
                const scale_elems = std.math.mul(usize, num_blocks, rows) catch return error.ByteSizeOverflow;
                const scale_bytes = std.math.mul(usize, scale_elems, @sizeOf(f32)) catch return error.ByteSizeOverflow;
                return std.math.add(usize, weight_bytes, scale_bytes) catch return error.ByteSizeOverflow;
            },
            .hint4l_g16_b256 => {
                if (!self.isValidShapeForDType(dims)) return error.InvalidShape;
                const rows = dims[0];
                const cols = dims[1];
                const packed_bytes = std.math.mul(usize, rows, cols / 2) catch return error.ByteSizeOverflow;
                const num_blocks = cols / block_quant_alignment_cols;
                const lut_bytes = std.math.mul(usize, num_blocks, 16) catch return error.ByteSizeOverflow;
                const scale_elems = std.math.mul(usize, num_blocks, rows) catch return error.ByteSizeOverflow;
                const scale_bytes = std.math.mul(usize, scale_elems, @sizeOf(f32)) catch return error.ByteSizeOverflow;
                const packed_plus_lut = std.math.add(usize, packed_bytes, lut_bytes) catch return error.ByteSizeOverflow;
                return std.math.add(usize, packed_plus_lut, scale_bytes) catch return error.ByteSizeOverflow;
            },
            .hint8_pc => {
                if (!self.isValidShapeForDType(dims)) return error.InvalidShape;
                const rows = dims[0];
                const cols = dims[1];
                const weight_bytes = std.math.mul(usize, rows, cols) catch return error.ByteSizeOverflow;
                const scale_bytes = std.math.mul(usize, rows, @sizeOf(f32)) catch return error.ByteSizeOverflow;
                return std.math.add(usize, weight_bytes, scale_bytes) catch return error.ByteSizeOverflow;
            },
            else => {
                for (dims) |d| {
                    if (d == 0) return 0;
                }
                var numel: usize = 1;
                for (dims) |d| {
                    numel = std.math.mul(usize, numel, d) catch return error.ShapeOverflow;
                }
                return std.math.mul(usize, numel, self.byteSize()) catch return error.ByteSizeOverflow;
            },
        }
    }

    pub fn ZigType(comptime self: DType) type {
        return switch (self) {
            .f32 => f32,
            .f16 => f16,
            .bf16 => Bf16,
            .u32 => u32,
            .i32 => i32,
            .u8 => u8,
            .i8 => i8,
            .hint8_b256, .hint4l_g16_b256, .hint8_pc => @compileError("block-quantized DType has no scalar ZigType"),
        };
    }

    pub fn fromZigType(comptime T: type) CoreError!DType {
        return switch (T) {
            f32 => .f32,
            f16 => .f16,
            Bf16 => .bf16,
            u32 => .u32,
            i32 => .i32,
            u8 => .u8,
            i8 => .i8,
            else => error.UnsupportedDType,
        };
    }
};
