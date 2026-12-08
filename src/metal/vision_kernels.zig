const std = @import("std");
const core = @import("../core/mod.zig");
const Device = @import("device.zig").Device;
const pipeline_mod = @import("pipeline.zig");
const photon_kernels = @import("photon_kernels.zig");

const MetalError = core.MetalError;
const Library = pipeline_mod.Library;
const Pipeline = pipeline_mod.Pipeline;
const ComputeEncoder = pipeline_mod.ComputeEncoder;
const BytesBinding = pipeline_mod.BytesBinding;
const BufferSlice = photon_kernels.BufferSlice;

/// Precompiled Metal library bytes for `kernels/vision_ops.metal`, built by `build.zig`.
pub const vision_ops_metallib_bytes: []const u8 = @embedFile("vision_ops_metallib");

pub const PatchEmbedParams = extern struct {
    h: u32,
    w: u32,
    patch_size: u32,
    d_v: u32,
    h_p: u32,
    w_p: u32,
    base_grid: u32,
    num_tiles: u32,
};

pub const VitLayerNormParams = extern struct {
    rows: u32,
    dim: u32,
    eps: f32,
    _pad: u32 = 0,
};

pub const VitElementwiseParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

pub const VitBiSdpaParams = extern struct {
    num_tiles: u32,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const PixelShuffleParams = extern struct {
    num_tiles: u32,
    h_p: u32,
    w_p: u32,
    d_v: u32,
    merge_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(PatchEmbedParams) == 32);
    std.debug.assert(@sizeOf(VitLayerNormParams) == 16);
    std.debug.assert(@sizeOf(VitElementwiseParams) == 8);
    std.debug.assert(@sizeOf(VitBiSdpaParams) == 32);
    std.debug.assert(@sizeOf(PixelShuffleParams) == 32);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

/// Cached Metal 4 compute pipeline library for SigLIP Vision Transformer primitives.
pub const VisionKernelLib = struct {
    library: Library,
    patch_embed_2d_f32: Pipeline,
    vit_layernorm_f32: Pipeline,
    gelu_tanh_f32: Pipeline,
    vit_bidirectional_sdpa_f32: Pipeline,
    pixel_shuffle_merge_f32: Pipeline,

    pub fn init(device: *Device) MetalError!VisionKernelLib {
        return initFromData(device, vision_ops_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!VisionKernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var patch_embed = try library.createPipeline("patch_embed_2d_f32");
        errdefer patch_embed.deinit();

        var vit_ln = try library.createPipeline("vit_layernorm_f32");
        errdefer vit_ln.deinit();

        var gelu = try library.createPipeline("gelu_tanh_f32");
        errdefer gelu.deinit();

        var bi_sdpa = try library.createPipeline("vit_bidirectional_sdpa_f32");
        errdefer bi_sdpa.deinit();

        var px_shuffle = try library.createPipeline("pixel_shuffle_merge_f32");
        errdefer px_shuffle.deinit();

        return .{
            .library = library,
            .patch_embed_2d_f32 = patch_embed,
            .vit_layernorm_f32 = vit_ln,
            .gelu_tanh_f32 = gelu,
            .vit_bidirectional_sdpa_f32 = bi_sdpa,
            .pixel_shuffle_merge_f32 = px_shuffle,
        };
    }

    pub fn deinit(self: *VisionKernelLib) void {
        self.pixel_shuffle_merge_f32.deinit();
        self.vit_bidirectional_sdpa_f32.deinit();
        self.gelu_tanh_f32.deinit();
        self.vit_layernorm_f32.deinit();
        self.patch_embed_2d_f32.deinit();
        self.library.deinit();
    }

    /// Encodes 2D Conv2d patch embedding (`stride=patch_size`) + bias + learned 2D pos_embed.
    pub fn encodePatchEmbed2d(
        self: *const VisionKernelLib,
        enc: *ComputeEncoder,
        images: BufferSlice,
        weight: BufferSlice,
        bias: BufferSlice,
        pos_embed: BufferSlice,
        out: BufferSlice,
        num_tiles: usize,
        h: usize,
        w: usize,
        patch_size: usize,
        d_v: usize,
        base_grid: usize,
    ) MetalError!void {
        if (num_tiles == 0 or h == 0 or w == 0 or patch_size == 0 or d_v == 0 or base_grid == 0) {
            return error.InvalidThreadgroupSize;
        }
        const h_p = h / patch_size;
        const w_p = w / patch_size;
        const total_patches = num_tiles * h_p * w_p;

        const params = PatchEmbedParams{
            .h = try checkedU32(h),
            .w = try checkedU32(w),
            .patch_size = try checkedU32(patch_size),
            .d_v = try checkedU32(d_v),
            .h_p = try checkedU32(h_p),
            .w_p = try checkedU32(w_p),
            .base_grid = try checkedU32(base_grid),
            .num_tiles = try checkedU32(num_tiles),
        };

        const tg_x: u64 = @min(@as(u64, @intCast(d_v)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(total_patches)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.patch_embed_2d_f32,
            .{ @intCast(d_v), @intCast(total_patches), 1 },
            .{ tg_x, tg_y, 1 },
            &.{ images.binding(0), weight.binding(1), bias.binding(2), pos_embed.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(PatchEmbedParams, &params, 5)},
        );
    }

    /// Encodes row-wise FP32 full LayerNorm (`(x - mean) / sqrt(var + eps) * weight + bias`).
    pub fn encodeLayerNorm(
        self: *const VisionKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        bias: BufferSlice,
        out: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;

        const params = VitLayerNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };

        const simd_w: u64 = @max(@as(u64, 1), self.vit_layernorm_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.vit_layernorm_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.vit_layernorm_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), bias.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(VitLayerNormParams, &params, 4)},
        );
    }

    /// Encodes exact PyTorch tanh-approx GELU (supports in-place when `input == out`).
    pub fn encodeGeluTanh(
        self: *const VisionKernelLib,
        enc: *ComputeEncoder,
        input: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = VitElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(
            @as(u64, @intCast(count)),
            @min(@as(u64, 256), self.gelu_tanh_f32.max_total_threads_per_threadgroup),
        );
        try enc.dispatchThreads(
            &self.gelu_tanh_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ input.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(VitElementwiseParams, &params, 2)},
        );
    }

    /// Encodes full bidirectional (non-causal) multi-head SDPA over `[num_tiles, n_tokens, n_heads, head_dim]`.
    pub fn encodeBidirectionalSdpa(
        self: *const VisionKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        v: BufferSlice,
        out: BufferSlice,
        num_tiles: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_tiles == 0 or n_tokens == 0 or n_heads == 0 or head_dim == 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = VitBiSdpaParams{
            .num_tiles = try checkedU32(num_tiles),
            .n_tokens = try checkedU32(n_tokens),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const simd_w: u64 = @max(@as(u64, 1), self.vit_bidirectional_sdpa_f32.thread_execution_width);
        const q_tile: u64 = if (head_dim <= 64) 32 else if (head_dim <= 256) 8 else 1;
        const grid_y = divCeilU64(@intCast(n_tokens), q_tile);
        try enc.dispatchThreadgroups(
            &self.vit_bidirectional_sdpa_f32,
            .{ @intCast(n_heads), grid_y, @intCast(num_tiles) },
            .{ simd_w * 4, 1, 1 },
            &.{ q.binding(0), k.binding(1), v.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(VitBiSdpaParams, &params, 4)},
        );
    }

    /// Encodes `s x s` spatial pixel-shuffle merge `[num_tiles, H_p, W_p, D_v] -> [num_tiles, N_v, s^2 * D_v]`.
    pub fn encodePixelShuffleMerge(
        self: *const VisionKernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        out: BufferSlice,
        num_tiles: usize,
        h_p: usize,
        w_p: usize,
        d_v: usize,
        merge_size: usize,
    ) MetalError!void {
        if (num_tiles == 0 or h_p == 0 or w_p == 0 or d_v == 0 or merge_size == 0) {
            return error.InvalidThreadgroupSize;
        }
        const s2 = merge_size * merge_size;
        const n_v = (h_p / merge_size) * (w_p / merge_size);
        const total_m = num_tiles * n_v;

        const params = PixelShuffleParams{
            .num_tiles = try checkedU32(num_tiles),
            .h_p = try checkedU32(h_p),
            .w_p = try checkedU32(w_p),
            .d_v = try checkedU32(d_v),
            .merge_size = try checkedU32(merge_size),
        };

        const tg_x: u64 = @min(@as(u64, @intCast(d_v)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(s2)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.pixel_shuffle_merge_f32,
            .{ @intCast(d_v), @intCast(s2), @intCast(total_m) },
            .{ tg_x, tg_y, 1 },
            &.{ tokens.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(PixelShuffleParams, &params, 2)},
        );
    }
};
