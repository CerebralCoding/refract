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

    pub const recommended_buffer_alignment: usize = 16;

    pub fn fromTag(tag: u8) CoreError!DType {
        return switch (tag) {
            0 => .f32,
            1 => .f16,
            2 => .bf16,
            3 => .u32,
            4 => .i32,
            5 => .u8,
            6 => .i8,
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
        };
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32, .u32, .i32 => 4,
            .f16, .bf16 => 2,
            .u8, .i8 => 1,
        };
    }

    pub fn bitWidth(self: DType) u16 {
        return @intCast(self.byteSize() * 8);
    }

    /// Minimum natural scalar byte alignment required for safe typed loads/stores.
    pub fn alignment(self: DType) usize {
        return self.byteSize();
    }

    /// Alignment recommended for SIMD / Metal buffer base addresses.
    pub fn recommendedBufferAlignment(self: DType) usize {
        return @max(self.alignment(), recommended_buffer_alignment);
    }

    pub fn isFloatingPoint(self: DType) bool {
        return switch (self) {
            .f32, .f16, .bf16 => true,
            .u32, .i32, .u8, .i8 => false,
        };
    }

    pub fn isSignedInteger(self: DType) bool {
        return self == .i32 or self == .i8;
    }

    pub fn isUnsignedInteger(self: DType) bool {
        return self == .u32 or self == .u8;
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
