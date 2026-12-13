const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const ComputeEncoder = metal.ComputeEncoder;
const BufferSlice = metal.BufferSlice;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalQuantizedMatrixI8 = metal.int8_kernels.MetalQuantizedMatrixI8;
const MetalW8A8HadamardMatrix = metal.int8_kernels.MetalW8A8HadamardMatrix;
const W8A8HadamardMatrix = metal.int8_kernels.W8A8HadamardMatrix;
const Qwen38Error = config_mod.Qwen38Error;

pub const Hint8Error = Qwen38Error || MetalError || CoreError;

const SLICE_ALIGN_BYTES: usize = 256;

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

/// Contiguous stacked HINT8 (`I8-H256-B256F`) weight bank holding 1..4 projections sharing
/// the same input dimension `K` (`[qkv; z; a; b]`, `[q; k; v]`, or `[gate; up]`).
///
/// Storage layout (ZERO duplicate weight or scale bytes):
/// - `weights`: single `[sum(N_i), K]` signed `i8` buffer; every slice starts at a 256B-aligned offset.
/// - `scales`: single buffer holding each slice's block-major `[K/256, N_i]` `f32` scales at 256B-aligned offsets.
///
/// Component views (`sliceAsW8A8`, `sliceAsQuantizedI8`) return non-owning offset slices into
/// this single bank so both single-dispatch stacked decode/verify AND standalone per-matrix callers
/// share the exact same physical GPU memory.
pub const StackedHint8Bank = struct {
    weights: Buffer,
    scales: Buffer,
    num_slices: usize,
    cols: usize,
    num_blocks: usize,
    seed: u32,
    is_per_channel: bool = false,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 },

    /// Allocates private GPU buffers and encodes on-GPU per-row INT8 -> HINT8 packing for 1..4 matrices
    /// into one contiguous stacked bank. Caller commits the command buffer before freeing source buffers.
    pub fn allocAndEncodePackFromI8(
        device: *Device,
        qwen38_kernels: anytype,
        enc: *ComputeEncoder,
        srcs: []const *const MetalQuantizedMatrixI8,
        seed: u32,
    ) Hint8Error!StackedHint8Bank {
        if (srcs.len == 0 or srcs.len > 4) return error.InvalidConfig;
        const b = metal.int8_kernels.w8a8_hadamard_block_size;
        const cols = srcs[0].cols;
        if (cols == 0 or (cols % b) != 0) return error.InvalidConfig;
        const num_blocks = cols / b;

        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        for (srcs, 0..) |src, i| {
            if (src.cols != cols or src.rows == 0 or src.is_hint8) return error.InvalidConfig;
            slice_rows[i] = src.rows;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += src.rows * cols * @sizeOf(i8);

            const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = s_off + num_blocks * src.rows * @sizeOf(f32);
        }

        var w_buf = try device.allocPrivate(total_w_bytes);
        errdefer w_buf.deinit();
        var s_buf = try device.allocPrivate(total_s_bytes);
        errdefer s_buf.deinit();

        for (srcs, 0..) |src, i| {
            try qwen38_kernels.encodePackI8ToW8A8B256(
                enc,
                src.weightsSlice(),
                src.scalesSlice(),
                BufferSlice.at(&w_buf, weight_offsets[i]),
                BufferSlice.at(&s_buf, scale_offsets[i]),
                src.rows,
                cols,
                seed,
            );
        }

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .num_slices = srcs.len,
            .cols = cols,
            .num_blocks = num_blocks,
            .seed = seed,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }

    /// Uploads 1..4 host-packed `W8A8HadamardMatrix` slices into a single stacked HINT8 GPU bank.
    pub fn uploadFromHostPacked(
        device: *Device,
        srcs: []const *const W8A8HadamardMatrix,
        mode: StorageMode,
    ) Hint8Error!StackedHint8Bank {
        if (srcs.len == 0 or srcs.len > 4) return error.InvalidConfig;
        const cols = srcs[0].cols;
        const num_blocks = srcs[0].num_blocks;
        const seed = srcs[0].seed;

        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        for (srcs, 0..) |src, i| {
            if (src.cols != cols or src.rows == 0 or src.seed != seed) return error.InvalidConfig;
            slice_rows[i] = src.rows;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += src.dataBytes();

            const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = s_off + src.scaleBytes();
        }

        var keep_stage = false;
        var w_stage = try device.allocShared(total_w_bytes);
        defer if (!keep_stage) w_stage.deinit();
        var s_stage = try device.allocShared(total_s_bytes);
        defer if (!keep_stage) s_stage.deinit();

        const w_dst = try w_stage.asBytesMut();
        const s_dst = try s_stage.asBytesMut();
        @memset(s_dst, 0);
        for (srcs, 0..) |src, i| {
            const w_off: usize = @intCast(weight_offsets[i]);
            const s_off: usize = @intCast(scale_offsets[i]);
            @memcpy(w_dst[w_off .. w_off + src.dataBytes()], std.mem.sliceAsBytes(src.data));
            @memcpy(s_dst[s_off .. s_off + src.scaleBytes()], std.mem.sliceAsBytes(src.scales));
        }

        if (mode == .shared) {
            keep_stage = true;
            return .{
                .weights = w_stage,
                .scales = s_stage,
                .num_slices = srcs.len,
                .cols = cols,
                .num_blocks = num_blocks,
                .seed = seed,
                .slice_rows = slice_rows,
                .weight_offsets = weight_offsets,
                .scale_offsets = scale_offsets,
                .scale_elem_offsets = scale_elem_offsets,
            };
        }

        var w_priv = try device.allocPrivate(total_w_bytes);
        errdefer w_priv.deinit();
        var s_priv = try device.allocPrivate(total_s_bytes);
        errdefer s_priv.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&w_stage, 0, &w_priv, 0, @intCast(total_w_bytes));
        try cmd.encodeBlitCopy(&s_stage, 0, &s_priv, 0, @intCast(total_s_bytes));
        _ = try cmd.commitAndWait(null, "upload_stacked_hint8_bank");

        return .{
            .weights = w_priv,
            .scales = s_priv,
            .num_slices = srcs.len,
            .cols = cols,
            .num_blocks = num_blocks,
            .seed = seed,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }

    pub fn deinit(self: *StackedHint8Bank) void {
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn byteLen(self: *const StackedHint8Bank) usize {
        return @intCast(self.weights.logical_bytes + self.scales.logical_bytes);
    }

    pub fn totalRows(self: *const StackedHint8Bank) usize {
        var sum: usize = 0;
        for (0..self.num_slices) |i| sum += self.slice_rows[i];
        return sum;
    }

    pub fn sliceAsW8A8(self: *const StackedHint8Bank, idx: usize) MetalW8A8HadamardMatrix {
        std.debug.assert(idx < self.num_slices);
        return .{
            .weights = self.weights,
            .scales = self.scales,
            .rows = self.slice_rows[idx],
            .cols = self.cols,
            .num_blocks = self.num_blocks,
            .seed = self.seed,
            .weights_offset = self.weight_offsets[idx],
            .scales_offset = self.scale_offsets[idx],
            .owns_buffers = false,
            .is_per_channel = self.is_per_channel,
        };
    }

    pub fn sliceAsQuantizedI8(self: *const StackedHint8Bank, idx: usize) MetalQuantizedMatrixI8 {
        const w8 = self.sliceAsW8A8(idx);
        return w8.asHint8QuantizedView();
    }

    /// Single-dispatch stacked pre-rotated HINT8 GEMV across all slices in this bank.
    pub fn encodePreRotatedStacked(
        self: *const StackedHint8Bank,
        int8_kernels: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
        contiguous_out: bool,
    ) MetalError!void {
        if (self.is_per_channel) {
            try int8_kernels.encodeGemvHint8PcPreRotatedStacked(
                enc,
                x_rot,
                BufferSlice.whole(&self.weights),
                BufferSlice.whole(&self.scales),
                out0,
                out1,
                out2,
                out3,
                m,
                self.cols,
                self.num_slices,
                self.slice_rows,
                self.scale_elem_offsets,
                contiguous_out,
            );
            return;
        }
        try int8_kernels.encodeGemvHint8PreRotatedStacked(
            enc,
            x_rot,
            BufferSlice.whole(&self.weights),
            BufferSlice.whole(&self.scales),
            out0,
            out1,
            out2,
            out3,
            m,
            self.cols,
            self.num_slices,
            self.slice_rows,
            self.scale_elem_offsets,
            contiguous_out,
        );
    }

    /// Single-dispatch fused SwiGLU pre-rotated HINT8 GEMV for a 2-slice `[gate; up]` bank.
    pub fn encodePreRotatedSwiGlu(
        self: *const StackedHint8Bank,
        int8_kernels: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        std.debug.assert(self.num_slices == 2 and self.slice_rows[0] == self.slice_rows[1]);
        if (self.is_per_channel) {
            try int8_kernels.encodeGemvHint8PcPreRotatedSwiGlu(
                enc,
                x_rot,
                BufferSlice.at(&self.weights, self.weight_offsets[0]),
                BufferSlice.at(&self.scales, self.scale_offsets[0]),
                BufferSlice.at(&self.weights, self.weight_offsets[1]),
                BufferSlice.at(&self.scales, self.scale_offsets[1]),
                out,
                m,
                self.slice_rows[0],
                self.cols,
            );
            return;
        }
        try int8_kernels.encodeGemvHint8PreRotatedSwiGlu(
            enc,
            x_rot,
            BufferSlice.at(&self.weights, self.weight_offsets[0]),
            BufferSlice.at(&self.scales, self.scale_offsets[0]),
            BufferSlice.at(&self.weights, self.weight_offsets[1]),
            BufferSlice.at(&self.scales, self.scale_offsets[1]),
            out,
            m,
            self.slice_rows[0],
            self.cols,
        );
    }
};

/// Owning unified HINT8 storage for a single GDN layer:
/// - `in_proj_bank`: stacked `[in_proj_qkv; in_proj_z; in_proj_a; in_proj_b]`
/// - `mlp_gate_up_bank`: stacked `[mlp_gate; mlp_up]`
/// - `out_proj`, `mlp_down`: standalone owning HINT8 matrices
pub const Hint8GdnLayerBanks = struct {
    in_proj_bank: StackedHint8Bank,
    out_proj: MetalW8A8HadamardMatrix,
    mlp_gate_up_bank: StackedHint8Bank,
    mlp_down: MetalW8A8HadamardMatrix,

    pub fn deinit(self: *Hint8GdnLayerBanks) void {
        self.mlp_down.deinit();
        self.mlp_gate_up_bank.deinit();
        self.out_proj.deinit();
        self.in_proj_bank.deinit();
    }

    pub fn byteLen(self: *const Hint8GdnLayerBanks) usize {
        return self.in_proj_bank.byteLen() +
            self.out_proj.byteLen() +
            self.mlp_gate_up_bank.byteLen() +
            self.mlp_down.byteLen();
    }
};

/// Owning unified HINT8 storage for a single Full-Attention layer:
/// - `qkv_bank`: stacked `[q_proj; k_proj; v_proj]`
/// - `mlp_gate_up_bank`: stacked `[mlp_gate; mlp_up]`
/// - `o_proj`, `mlp_down`: standalone owning HINT8 matrices
pub const Hint8FullAttnLayerBanks = struct {
    qkv_bank: StackedHint8Bank,
    o_proj: MetalW8A8HadamardMatrix,
    mlp_gate_up_bank: StackedHint8Bank,
    mlp_down: MetalW8A8HadamardMatrix,

    pub fn deinit(self: *Hint8FullAttnLayerBanks) void {
        self.mlp_down.deinit();
        self.mlp_gate_up_bank.deinit();
        self.o_proj.deinit();
        self.qkv_bank.deinit();
    }

    pub fn byteLen(self: *const Hint8FullAttnLayerBanks) usize {
        return self.qkv_bank.byteLen() +
            self.o_proj.byteLen() +
            self.mlp_gate_up_bank.byteLen() +
            self.mlp_down.byteLen();
    }
};

pub const Hint8LayerBanks = union(config_mod.LayerType) {
    linear_attention: Hint8GdnLayerBanks,
    full_attention: Hint8FullAttnLayerBanks,

    pub fn deinit(self: *Hint8LayerBanks) void {
        switch (self.*) {
            .linear_attention => |*b| b.deinit(),
            .full_attention => |*b| b.deinit(),
        }
    }

    pub fn byteLen(self: *const Hint8LayerBanks) usize {
        return switch (self.*) {
            .linear_attention => |*b| b.byteLen(),
            .full_attention => |*b| b.byteLen(),
        };
    }
};

/// Allocates and encodes standalone on-GPU per-row INT8 -> HINT8 packing for one matrix.
pub fn allocAndEncodePackSingleFromI8(
    device: *Device,
    qwen38_kernels: anytype,
    enc: *ComputeEncoder,
    src: *const MetalQuantizedMatrixI8,
    seed: u32,
) Hint8Error!MetalW8A8HadamardMatrix {
    const b = metal.int8_kernels.w8a8_hadamard_block_size;
    if (src.cols == 0 or (src.cols % b) != 0 or src.rows == 0 or src.is_hint8) {
        return error.InvalidConfig;
    }
    const num_blocks = src.cols / b;
    var out_w = try device.allocPrivate(src.rows * src.cols * @sizeOf(i8));
    errdefer out_w.deinit();
    var out_s = try device.allocPrivate(num_blocks * src.rows * @sizeOf(f32));
    errdefer out_s.deinit();
    try qwen38_kernels.encodePackI8ToW8A8B256(
        enc,
        src.weightsSlice(),
        src.scalesSlice(),
        BufferSlice.whole(&out_w),
        BufferSlice.whole(&out_s),
        src.rows,
        src.cols,
        seed,
    );
    return .{
        .weights = out_w,
        .scales = out_s,
        .rows = src.rows,
        .cols = src.cols,
        .num_blocks = num_blocks,
        .seed = seed,
    };
}
