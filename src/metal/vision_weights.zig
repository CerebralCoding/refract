const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const vision = @import("../vision/mod.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const StorageMode = @import("buffer.zig").StorageMode;
const pipeline_mod = @import("pipeline.zig");
const photon_kernels = @import("photon_kernels.zig");
const int8_kernels = @import("int8_kernels.zig");
const photon_weights = @import("photon_weights.zig");
const vision_kernels = @import("vision_kernels.zig");

const ComputeEncoder = pipeline_mod.ComputeEncoder;
const BufferSlice = photon_kernels.BufferSlice;
const PhotonKernelLib = photon_kernels.PhotonKernelLib;
const Int8KernelLib = int8_kernels.Int8KernelLib;
const VisionKernelLib = vision_kernels.VisionKernelLib;
const WeightPrecision = photon_weights.WeightPrecision;
const UploadOptions = photon_weights.UploadOptions;
const MetalLinearWeight = photon_weights.MetalLinearWeight;
const MatrixOffset = photon_weights.MatrixOffset;

pub const VisionMetalError = error{
    VisionTowerReleased,
} || vision.VitError ||
    vision.VisionConfigError ||
    model.ModelIoError ||
    core.MetalError ||
    core.CoreError ||
    std.mem.Allocator.Error;

const SLICE_ALIGN_F32: u64 = 16;
const SLICE_ALIGN_I8: u64 = 64;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn checkedBytes(elems: usize, comptime elem_size: usize) VisionMetalError!u64 {
    const b = std.math.mul(usize, elems, elem_size) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

pub const MetalVisionReleaseReport = struct {
    tensor_bytes_released: u64 = 0,
    fp32_reference_bytes_released: u64 = 0,
    logical_bytes_released: u64 = 0,
    allocated_bytes_released: u64 = 0,
    tracked_allocated_before: u64 = 0,
    tracked_allocated_after: u64 = 0,
    driver_allocated_before: u64 = 0,
    driver_allocated_after: u64 = 0,
};

pub const VisionLayerOffsets = struct {
    ln1_weight: u64,
    ln1_bias: u64,
    w_q: MatrixOffset,
    b_q: u64,
    w_k: MatrixOffset,
    b_k: u64,
    w_v: MatrixOffset,
    b_v: u64,
    w_o: MatrixOffset,
    b_o: u64,
    ln2_weight: u64,
    ln2_bias: u64,
    fc1_weight: MatrixOffset,
    fc1_bias: u64,
    fc2_weight: MatrixOffset,
    fc2_bias: u64,
};

pub const MetalVisionLayerSlices = struct {
    ln1_weight: BufferSlice,
    ln1_bias: BufferSlice,
    w_q: MetalLinearWeight,
    b_q: BufferSlice,
    w_k: MetalLinearWeight,
    b_k: BufferSlice,
    w_v: MetalLinearWeight,
    b_v: BufferSlice,
    w_o: MetalLinearWeight,
    b_o: BufferSlice,
    ln2_weight: BufferSlice,
    ln2_bias: BufferSlice,
    fc1_weight: MetalLinearWeight,
    fc1_bias: BufferSlice,
    fc2_weight: MetalLinearWeight,
    fc2_bias: BufferSlice,
};

const PackPlanner = struct {
    cursor: u64 = 0,
    tensor_bytes: u64 = 0,
    fp32_reference_bytes: u64 = 0,
    slice_align: u64,

    fn reserveF32(self: *PackPlanner, elems: usize) VisionMetalError!u64 {
        const bytes = try checkedBytes(elems, @sizeOf(f32));
        const aligned = alignUp(self.cursor, self.slice_align);
        self.cursor = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.tensor_bytes += bytes;
        self.fp32_reference_bytes += bytes;
        return aligned;
    }

    fn reserveLinear(self: *PackPlanner, rows: usize, cols: usize, precision: WeightPrecision) VisionMetalError!MatrixOffset {
        const elems = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const fp32_bytes = try checkedBytes(elems, @sizeOf(f32));
        self.fp32_reference_bytes += fp32_bytes;

        switch (precision) {
            .f32 => {
                const aligned = alignUp(self.cursor, self.slice_align);
                self.cursor = std.math.add(u64, aligned, fp32_bytes) catch return error.ByteSizeOverflow;
                self.tensor_bytes += fp32_bytes;
                return .{ .data = aligned };
            },
            .i8_row, .i8_row_f16 => {
                const w_bytes = try checkedBytes(elems, @sizeOf(i8));
                const s_bytes = try checkedBytes(rows, @sizeOf(f32));
                const w_off = alignUp(self.cursor, self.slice_align);
                const after_w = std.math.add(u64, w_off, w_bytes) catch return error.ByteSizeOverflow;
                const s_off = alignUp(after_w, self.slice_align);
                self.cursor = std.math.add(u64, s_off, s_bytes) catch return error.ByteSizeOverflow;
                self.tensor_bytes += w_bytes + s_bytes;
                return .{ .data = w_off, .scales = s_off };
            },
        }
    }

    fn totalBytes(self: PackPlanner) usize {
        return @intCast(@max(alignUp(self.cursor, self.slice_align), self.slice_align));
    }
};

fn writeF32Tensor(dst_buf: []u8, offset: u64, tensor: *const core.HostTensor) VisionMetalError!void {
    const src = try tensor.asSliceConst(f32);
    const src_bytes = std.mem.sliceAsBytes(src);
    const off: usize = @intCast(offset);
    @memcpy(dst_buf[off .. off + src_bytes.len], src_bytes);
}

fn writeLinearTensor(
    allocator: std.mem.Allocator,
    dst_buf: []u8,
    mat_off: MatrixOffset,
    tensor: *const core.HostTensor,
    rows: usize,
    cols: usize,
    precision: WeightPrecision,
) VisionMetalError!void {
    switch (precision) {
        .f32 => try writeF32Tensor(dst_buf, mat_off.data, tensor),
        .i8_row, .i8_row_f16 => {
            const src = try tensor.asSliceConst(f32);
            var q = try core.quant.quantizeRowWiseI8(allocator, src, rows, cols);
            defer q.deinit();
            const w_bytes = std.mem.sliceAsBytes(q.data);
            const s_bytes = std.mem.sliceAsBytes(q.scales);
            const w_off: usize = @intCast(mat_off.data);
            const s_off: usize = @intCast(mat_off.scales);
            @memcpy(dst_buf[w_off .. w_off + w_bytes.len], w_bytes);
            @memcpy(dst_buf[s_off .. s_off + s_bytes.len], s_bytes);
        },
    }
}

/// Device-resident Metal weight residency group for the SigLIP Vision Tower + multimodal projector
/// (`WeightGroup.vision_tower = 3`, ADR-0001 §2.5).
/// Supports `.f32`, `.i8_row`, and `.i8_row_f16` (M5+ NAX) linear weights and physical GPU release.
pub const MetalVisionWeights = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: vision.VisionConfig,
    precision: WeightPrecision,
    storage_mode: StorageMode,

    buf: ?Buffer,
    tensor_bytes: u64,
    fp32_reference_bytes: u64,
    released: bool = false,
    bytes_released: u64 = 0,

    patch_embed_weight_off: u64,
    patch_embed_bias_off: u64,
    pos_embed_off: u64,
    layer_offsets: []VisionLayerOffsets,
    post_ln_weight_off: u64,
    post_ln_bias_off: u64,
    projector_weight_off: MatrixOffset,
    projector_bias_off: ?u64 = null,
    projector_fc2_weight_off: ?MatrixOffset = null,
    projector_fc2_bias_off: ?u64 = null,

    pub fn uploadFromHost(
        allocator: std.mem.Allocator,
        device: *Device,
        host: *const vision.VisionWeights,
        options: UploadOptions,
    ) VisionMetalError!MetalVisionWeights {
        try host.config.validate();
        const cfg = host.config;
        const precision = options.precision;
        const slice_align: u64 = if (precision.isQuantizedI8()) SLICE_ALIGN_I8 else SLICE_ALIGN_F32;

        const d_v: usize = cfg.vision_hidden_dim;
        const d_ff: usize = cfg.vision_mlp_dim;
        const p: usize = cfg.patch_size;
        const n_p: usize = std.math.cast(usize, try cfg.numPatches()) orelse return error.IntegerOverflow;
        const proj_in: usize = std.math.cast(usize, try cfg.projectorInputDim()) orelse return error.IntegerOverflow;
        const proj_out: usize = cfg.lm_hidden_dim;

        var planner = PackPlanner{ .slice_align = slice_align };
        const patch_w_off = try planner.reserveF32(d_v * 3 * p * p);
        const patch_b_off = try planner.reserveF32(d_v);
        const pos_off = try planner.reserveF32(n_p * d_v);

        const layer_offsets = try allocator.alloc(VisionLayerOffsets, cfg.vision_layers);
        errdefer allocator.free(layer_offsets);

        for (0..cfg.vision_layers) |i| {
            layer_offsets[i] = .{
                .ln1_weight = try planner.reserveF32(d_v),
                .ln1_bias = try planner.reserveF32(d_v),
                .w_q = try planner.reserveLinear(d_v, d_v, precision),
                .b_q = try planner.reserveF32(d_v),
                .w_k = try planner.reserveLinear(d_v, d_v, precision),
                .b_k = try planner.reserveF32(d_v),
                .w_v = try planner.reserveLinear(d_v, d_v, precision),
                .b_v = try planner.reserveF32(d_v),
                .w_o = try planner.reserveLinear(d_v, d_v, precision),
                .b_o = try planner.reserveF32(d_v),
                .ln2_weight = try planner.reserveF32(d_v),
                .ln2_bias = try planner.reserveF32(d_v),
                .fc1_weight = try planner.reserveLinear(d_ff, d_v, precision),
                .fc1_bias = try planner.reserveF32(d_ff),
                .fc2_weight = try planner.reserveLinear(d_v, d_ff, precision),
                .fc2_bias = try planner.reserveF32(d_v),
            };
        }

        const post_ln_w_off = try planner.reserveF32(d_v);
        const post_ln_b_off = try planner.reserveF32(d_v);

        var proj_w_off: MatrixOffset = undefined;
        var proj_b_off: ?u64 = null;
        var proj_fc2_w_off: ?MatrixOffset = null;
        var proj_fc2_b_off: ?u64 = null;

        switch (cfg.projector_type) {
            .linear_no_bias => {
                proj_w_off = try planner.reserveLinear(proj_out, proj_in, precision);
            },
            .linear_bias => {
                proj_w_off = try planner.reserveLinear(proj_out, proj_in, precision);
                proj_b_off = try planner.reserveF32(proj_out);
            },
            .mlp_gelu_2layer => {
                const proj_hid: usize = cfg.projector_hidden_dim;
                proj_w_off = try planner.reserveLinear(proj_hid, proj_in, precision);
                proj_b_off = try planner.reserveF32(proj_hid);
                proj_fc2_w_off = try planner.reserveLinear(proj_out, proj_hid, precision);
                proj_fc2_b_off = try planner.reserveF32(proj_out);
            },
        }

        const total_bytes = planner.totalBytes();
        var staging = try device.allocShared(total_bytes);
        errdefer staging.deinit();
        const dst_bytes = try staging.asBytesMut();
        @memset(dst_bytes, 0);

        try writeF32Tensor(dst_bytes, patch_w_off, &host.patch_embed_weight);
        try writeF32Tensor(dst_bytes, patch_b_off, &host.patch_embed_bias);
        try writeF32Tensor(dst_bytes, pos_off, &host.pos_embed);

        for (host.layers, 0..) |*layer, i| {
            const off = layer_offsets[i];
            try writeF32Tensor(dst_bytes, off.ln1_weight, &layer.ln1_weight);
            try writeF32Tensor(dst_bytes, off.ln1_bias, &layer.ln1_bias);
            try writeLinearTensor(allocator, dst_bytes, off.w_q, &layer.w_q, d_v, d_v, precision);
            try writeF32Tensor(dst_bytes, off.b_q, &layer.b_q);
            try writeLinearTensor(allocator, dst_bytes, off.w_k, &layer.w_k, d_v, d_v, precision);
            try writeF32Tensor(dst_bytes, off.b_k, &layer.b_k);
            try writeLinearTensor(allocator, dst_bytes, off.w_v, &layer.w_v, d_v, d_v, precision);
            try writeF32Tensor(dst_bytes, off.b_v, &layer.b_v);
            try writeLinearTensor(allocator, dst_bytes, off.w_o, &layer.w_o, d_v, d_v, precision);
            try writeF32Tensor(dst_bytes, off.b_o, &layer.b_o);
            try writeF32Tensor(dst_bytes, off.ln2_weight, &layer.ln2_weight);
            try writeF32Tensor(dst_bytes, off.ln2_bias, &layer.ln2_bias);
            try writeLinearTensor(allocator, dst_bytes, off.fc1_weight, &layer.fc1_weight, d_ff, d_v, precision);
            try writeF32Tensor(dst_bytes, off.fc1_bias, &layer.fc1_bias);
            try writeLinearTensor(allocator, dst_bytes, off.fc2_weight, &layer.fc2_weight, d_v, d_ff, precision);
            try writeF32Tensor(dst_bytes, off.fc2_bias, &layer.fc2_bias);
        }

        try writeF32Tensor(dst_bytes, post_ln_w_off, &host.post_ln_weight);
        try writeF32Tensor(dst_bytes, post_ln_b_off, &host.post_ln_bias);

        switch (cfg.projector_type) {
            .linear_no_bias => {
                try writeLinearTensor(allocator, dst_bytes, proj_w_off, &host.projector_weight, proj_out, proj_in, precision);
            },
            .linear_bias => {
                try writeLinearTensor(allocator, dst_bytes, proj_w_off, &host.projector_weight, proj_out, proj_in, precision);
                try writeF32Tensor(dst_bytes, proj_b_off.?, &(host.projector_bias orelse return error.InvalidVisionConfig));
            },
            .mlp_gelu_2layer => {
                const proj_hid: usize = cfg.projector_hidden_dim;
                try writeLinearTensor(allocator, dst_bytes, proj_w_off, &host.projector_weight, proj_hid, proj_in, precision);
                try writeF32Tensor(dst_bytes, proj_b_off.?, &(host.projector_bias orelse return error.InvalidVisionConfig));
                try writeLinearTensor(allocator, dst_bytes, proj_fc2_w_off.?, &(host.projector_fc2_weight orelse return error.InvalidVisionConfig), proj_out, proj_hid, precision);
                try writeF32Tensor(dst_bytes, proj_fc2_b_off.?, &(host.projector_fc2_bias orelse return error.InvalidVisionConfig));
            },
        }

        const final_buf: Buffer = if (options.storage_mode == .shared)
            staging
        else blk: {
            var priv = try device.allocPrivate(total_bytes);
            errdefer priv.deinit();
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(&staging, 0, &priv, 0, @intCast(total_bytes));
            _ = try cmd.commitAndWait(null, "upload_vision_weights");
            staging.deinit();
            break :blk priv;
        };

        return .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .precision = precision,
            .storage_mode = options.storage_mode,
            .buf = final_buf,
            .tensor_bytes = planner.tensor_bytes,
            .fp32_reference_bytes = planner.fp32_reference_bytes,
            .patch_embed_weight_off = patch_w_off,
            .patch_embed_bias_off = patch_b_off,
            .pos_embed_off = pos_off,
            .layer_offsets = layer_offsets,
            .post_ln_weight_off = post_ln_w_off,
            .post_ln_bias_off = post_ln_b_off,
            .projector_weight_off = proj_w_off,
            .projector_bias_off = proj_b_off,
            .projector_fc2_weight_off = proj_fc2_w_off,
            .projector_fc2_bias_off = proj_fc2_b_off,
        };
    }

    pub fn uploadFromCheckpointReader(
        allocator: std.mem.Allocator,
        device: *Device,
        reader: *const model.CheckpointReader,
        options: UploadOptions,
    ) VisionMetalError!MetalVisionWeights {
        var host = try vision.VisionWeights.loadFromCheckpointReader(allocator, reader);
        defer host.deinit();
        return uploadFromHost(allocator, device, &host, options);
    }

    pub fn deinit(self: *MetalVisionWeights) void {
        if (self.buf) |*b| {
            b.deinit();
            self.buf = null;
        }
        self.allocator.free(self.layer_offsets);
        self.layer_offsets = &.{};
        self.released = true;
    }

    pub fn isReleased(self: *const MetalVisionWeights) bool {
        return self.released or self.buf == null;
    }

    pub fn residentAllocatedBytes(self: *const MetalVisionWeights) u64 {
        return if (self.buf) |*b| b.allocated_bytes else 0;
    }

    pub fn residentLogicalBytes(self: *const MetalVisionWeights) u64 {
        return if (self.buf) |*b| b.logical_bytes else 0;
    }

    /// Physically frees the Metal `vision_tower_group` weight buffer and reports tracked + live driver bytes freed.
    pub fn release(self: *MetalVisionWeights) MetalVisionReleaseReport {
        const tracked_before = self.device.accounting.totalAllocatedBytes();
        const driver_before = self.device.driverCurrentAllocatedBytes();

        if (self.buf == null) {
            self.released = true;
            return .{
                .tracked_allocated_before = tracked_before,
                .tracked_allocated_after = tracked_before,
                .driver_allocated_before = driver_before,
                .driver_allocated_after = driver_before,
            };
        }

        const logical = self.buf.?.logical_bytes;
        const allocated = self.buf.?.allocated_bytes;
        const t_bytes = self.tensor_bytes;
        const fp32_bytes = self.fp32_reference_bytes;

        self.buf.?.deinit();
        self.buf = null;
        self.released = true;
        self.bytes_released += allocated;

        const tracked_after = self.device.accounting.totalAllocatedBytes();
        const driver_after = self.device.driverCurrentAllocatedBytes();

        return .{
            .tensor_bytes_released = t_bytes,
            .fp32_reference_bytes_released = fp32_bytes,
            .logical_bytes_released = logical,
            .allocated_bytes_released = allocated,
            .tracked_allocated_before = tracked_before,
            .tracked_allocated_after = tracked_after,
            .driver_allocated_before = driver_before,
            .driver_allocated_after = driver_after,
        };
    }

    pub fn activeBuffer(self: *const MetalVisionWeights) VisionMetalError!*const Buffer {
        if (self.released) return error.VisionTowerReleased;
        return if (self.buf) |*b| b else error.VisionTowerReleased;
    }

    pub fn layerSlices(self: *const MetalVisionWeights, idx: usize) VisionMetalError!MetalVisionLayerSlices {
        const b = try self.activeBuffer();
        const off = self.layer_offsets[idx];
        return .{
            .ln1_weight = BufferSlice.at(b, off.ln1_weight),
            .ln1_bias = BufferSlice.at(b, off.ln1_bias),
            .w_q = off.w_q.linearWeight(b, self.precision),
            .b_q = BufferSlice.at(b, off.b_q),
            .w_k = off.w_k.linearWeight(b, self.precision),
            .b_k = BufferSlice.at(b, off.b_k),
            .w_v = off.w_v.linearWeight(b, self.precision),
            .b_v = BufferSlice.at(b, off.b_v),
            .w_o = off.w_o.linearWeight(b, self.precision),
            .b_o = BufferSlice.at(b, off.b_o),
            .ln2_weight = BufferSlice.at(b, off.ln2_weight),
            .ln2_bias = BufferSlice.at(b, off.ln2_bias),
            .fc1_weight = off.fc1_weight.linearWeight(b, self.precision),
            .fc1_bias = BufferSlice.at(b, off.fc1_bias),
            .fc2_weight = off.fc2_weight.linearWeight(b, self.precision),
            .fc2_bias = BufferSlice.at(b, off.fc2_bias),
        };
    }
};

const VisionHint8Scratch = struct {
    x_rot: BufferSlice,
    x_i8: BufferSlice,
    x_scales: BufferSlice,
};

fn encodeVisionLinear(
    photon_lib: *const PhotonKernelLib,
    int8_lib: ?*const Int8KernelLib,
    enc: *ComputeEncoder,
    precision: WeightPrecision,
    x: BufferSlice,
    w: MetalLinearWeight,
    bias: ?BufferSlice,
    out: BufferSlice,
    f16_scratch: ?BufferSlice,
    hint8_scratch: ?VisionHint8Scratch,
    m: usize,
    n: usize,
    k: usize,
    dispatches: *u64,
) VisionMetalError!void {
    switch (w) {
        .f32 => |w_f32| {
            try photon_lib.encodeLinear(enc, x, w_f32, bias, out, m, n, k);
            dispatches.* += 1;
        },
        .i8_row => |qw| {
            const lib = int8_lib orelse return error.Metal4Unavailable;
            if (precision == .i8_row_f16 and m >= Int8KernelLib.nax_min_m and lib.hasNaxF16()) {
                const x_f16 = f16_scratch orelse return error.BufferAllocationFailed;
                try lib.encodeCastF32ToF16(enc, x, x_f16, m * k);
                enc.memoryBarrier();
                try lib.encodeMatmulNaxPerRowF16(enc, x_f16, qw.weights, qw.scales, bias, out, m, n, k);
                dispatches.* += 2;
            } else {
                try lib.encodeLinearPerRow(enc, x, qw.weights, qw.scales, bias, out, m, n, k);
                dispatches.* += 1;
            }
        },
        .hint8_b256 => |qw| {
            const lib = int8_lib orelse return error.Metal4Unavailable;
            if (hint8_scratch != null and (k % int8_kernels.w8a8_hadamard_block_size) == 0) {
                const hs = hint8_scratch.?;
                const small_m_max = if (lib.hasW8A8Nax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
                if (m <= small_m_max and lib.hasHint8Decode() and (m == 1 or lib.hasHint8SmallM())) {
                    try lib.encodeRotateHint8B256(enc, x, hs.x_rot, m, k, qw.seed);
                    enc.memoryBarrier();
                    try lib.encodeGemvHint8PreRotated(enc, hs.x_rot, qw.weights, qw.scales, bias, out, m, n, k);
                    dispatches.* += 2;
                    return;
                } else if (m >= 2 and lib.hasW8A8Nax()) {
                    try lib.encodeFwhtQuantizeI8B256(enc, x, hs.x_i8, hs.x_scales, m, k, qw.seed);
                    enc.memoryBarrier();
                    try lib.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, qw.weights, qw.scales, bias, out, m, n, k);
                    dispatches.* += 2;
                    return;
                }
            }
            if (m == 1) {
                try lib.encodeGemvHint8Inline(enc, x, qw.weights, qw.scales, bias, out, 1, n, k, qw.seed);
            } else if (lib.hasHint8InlineNax()) {
                try lib.encodeMatmulI8Hint8Inline(enc, x, qw.weights, qw.scales, bias, out, m, n, k, qw.seed);
            } else {
                try lib.encodeGemvHint8Inline(enc, x, qw.weights, qw.scales, bias, out, m, n, k, qw.seed);
            }
            dispatches.* += 1;
        },
        .hint8_pc => |qw| {
            const lib = int8_lib orelse return error.Metal4Unavailable;
            if (hint8_scratch != null and (k % int8_kernels.w8a8_hadamard_block_size) == 0) {
                const hs = hint8_scratch.?;
                const small_m_max = if (lib.hasW8A8PcNax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
                if (m <= small_m_max and lib.gemv_hint8_pc_prerotated_f32 != null and (m == 1 or lib.gemv_hint8_pc_prerotated_small_m_f32 != null)) {
                    try lib.encodeRotateHint8B256(enc, x, hs.x_rot, m, k, qw.seed);
                    enc.memoryBarrier();
                    try lib.encodeGemvHint8PcPreRotated(enc, hs.x_rot, qw.weights, qw.scales, bias, out, m, n, k);
                    dispatches.* += 2;
                    return;
                } else if (m >= 2 and lib.hasW8A8PcNax()) {
                    try lib.encodeFwhtQuantizeI8Pc(enc, x, hs.x_i8, hs.x_scales, m, k, qw.seed);
                    enc.memoryBarrier();
                    try lib.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, qw.weights, qw.scales, bias, out, m, n, k);
                    dispatches.* += 2;
                    return;
                }
            }
            try lib.encodeLinearHint8Pc(enc, x, qw.weights, qw.scales, bias, out, m, n, k, qw.seed);
            dispatches.* += 1;
        },
    }
}

fn encodeVisionQkv(
    photon_lib: *const PhotonKernelLib,
    int8_lib: ?*const Int8KernelLib,
    enc: *ComputeEncoder,
    precision: WeightPrecision,
    norm_s: BufferSlice,
    layer: MetalVisionLayerSlices,
    q_s: BufferSlice,
    k_s: BufferSlice,
    v_s: BufferSlice,
    f16_s: ?BufferSlice,
    hint8_s: ?VisionHint8Scratch,
    m: usize,
    d_v: usize,
    dispatches: *u64,
) VisionMetalError!void {
    if (int8_lib) |lib| {
        if (precision == .i8_row_f16 and layer.w_q == .i8_row and layer.w_k == .i8_row and layer.w_v == .i8_row and
            m >= Int8KernelLib.nax_min_m and lib.hasNaxF16())
        {
            const x_f16 = f16_s orelse return error.BufferAllocationFailed;
            // Cast FP32 -> FP16 once per layer (saves 2 redundant casts per layer = 54 fewer casts in 27L ViT)
            // and dispatch Q, K, V concurrently.
            try lib.encodeCastF32ToF16(enc, norm_s, x_f16, m * d_v);
            enc.memoryBarrier();
            try lib.encodeMatmulNaxPerRowF16(enc, x_f16, layer.w_q.i8_row.weights, layer.w_q.i8_row.scales, layer.b_q, q_s, m, d_v, d_v);
            try lib.encodeMatmulNaxPerRowF16(enc, x_f16, layer.w_k.i8_row.weights, layer.w_k.i8_row.scales, layer.b_k, k_s, m, d_v, d_v);
            try lib.encodeMatmulNaxPerRowF16(enc, x_f16, layer.w_v.i8_row.weights, layer.w_v.i8_row.scales, layer.b_v, v_s, m, d_v, d_v);
            dispatches.* += 4;
            return;
        }
        if (hint8_s != null and (d_v % int8_kernels.w8a8_hadamard_block_size) == 0) {
            const hs = hint8_s.?;
            if (layer.w_q == .hint8_pc and layer.w_k == .hint8_pc and layer.w_v == .hint8_pc and
                layer.w_q.hint8_pc.seed == layer.w_k.hint8_pc.seed and layer.w_q.hint8_pc.seed == layer.w_v.hint8_pc.seed)
            {
                const seed = layer.w_q.hint8_pc.seed;
                const small_m_max = if (lib.hasW8A8PcNax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
                if (m <= small_m_max and lib.gemv_hint8_pc_prerotated_f32 != null and (m == 1 or lib.gemv_hint8_pc_prerotated_small_m_f32 != null)) {
                    try lib.encodeRotateHint8B256(enc, norm_s, hs.x_rot, m, d_v, seed);
                    enc.memoryBarrier();
                    try lib.encodeGemvHint8PcPreRotated(enc, hs.x_rot, layer.w_q.hint8_pc.weights, layer.w_q.hint8_pc.scales, layer.b_q, q_s, m, d_v, d_v);
                    try lib.encodeGemvHint8PcPreRotated(enc, hs.x_rot, layer.w_k.hint8_pc.weights, layer.w_k.hint8_pc.scales, layer.b_k, k_s, m, d_v, d_v);
                    try lib.encodeGemvHint8PcPreRotated(enc, hs.x_rot, layer.w_v.hint8_pc.weights, layer.w_v.hint8_pc.scales, layer.b_v, v_s, m, d_v, d_v);
                    dispatches.* += 4;
                    return;
                } else if (m >= 2 and lib.hasW8A8PcNax()) {
                    try lib.encodeFwhtQuantizeI8Pc(enc, norm_s, hs.x_i8, hs.x_scales, m, d_v, seed);
                    enc.memoryBarrier();
                    try lib.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, layer.w_q.hint8_pc.weights, layer.w_q.hint8_pc.scales, layer.b_q, q_s, m, d_v, d_v);
                    try lib.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, layer.w_k.hint8_pc.weights, layer.w_k.hint8_pc.scales, layer.b_k, k_s, m, d_v, d_v);
                    try lib.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, layer.w_v.hint8_pc.weights, layer.w_v.hint8_pc.scales, layer.b_v, v_s, m, d_v, d_v);
                    dispatches.* += 4;
                    return;
                }
            } else if (layer.w_q == .hint8_b256 and layer.w_k == .hint8_b256 and layer.w_v == .hint8_b256 and
                layer.w_q.hint8_b256.seed == layer.w_k.hint8_b256.seed and layer.w_q.hint8_b256.seed == layer.w_v.hint8_b256.seed)
            {
                const seed = layer.w_q.hint8_b256.seed;
                const small_m_max = if (lib.hasW8A8Nax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
                if (m <= small_m_max and lib.hasHint8Decode() and (m == 1 or lib.hasHint8SmallM())) {
                    try lib.encodeRotateHint8B256(enc, norm_s, hs.x_rot, m, d_v, seed);
                    enc.memoryBarrier();
                    try lib.encodeGemvHint8PreRotated(enc, hs.x_rot, layer.w_q.hint8_b256.weights, layer.w_q.hint8_b256.scales, layer.b_q, q_s, m, d_v, d_v);
                    try lib.encodeGemvHint8PreRotated(enc, hs.x_rot, layer.w_k.hint8_b256.weights, layer.w_k.hint8_b256.scales, layer.b_k, k_s, m, d_v, d_v);
                    try lib.encodeGemvHint8PreRotated(enc, hs.x_rot, layer.w_v.hint8_b256.weights, layer.w_v.hint8_b256.scales, layer.b_v, v_s, m, d_v, d_v);
                    dispatches.* += 4;
                    return;
                } else if (m >= 2 and lib.hasW8A8Nax()) {
                    try lib.encodeFwhtQuantizeI8B256(enc, norm_s, hs.x_i8, hs.x_scales, m, d_v, seed);
                    enc.memoryBarrier();
                    try lib.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, layer.w_q.hint8_b256.weights, layer.w_q.hint8_b256.scales, layer.b_q, q_s, m, d_v, d_v);
                    try lib.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, layer.w_k.hint8_b256.weights, layer.w_k.hint8_b256.scales, layer.b_k, k_s, m, d_v, d_v);
                    try lib.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, layer.w_v.hint8_b256.weights, layer.w_v.hint8_b256.scales, layer.b_v, v_s, m, d_v, d_v);
                    dispatches.* += 4;
                    return;
                }
            }
        }
    }
    const need_per_proj_barrier = (f16_s != null or hint8_s != null);
    try encodeVisionLinear(photon_lib, int8_lib, enc, precision, norm_s, layer.w_q, layer.b_q, q_s, f16_s, hint8_s, m, d_v, d_v, dispatches);
    if (need_per_proj_barrier) enc.memoryBarrier();
    try encodeVisionLinear(photon_lib, int8_lib, enc, precision, norm_s, layer.w_k, layer.b_k, k_s, f16_s, hint8_s, m, d_v, d_v, dispatches);
    if (need_per_proj_barrier) enc.memoryBarrier();
    try encodeVisionLinear(photon_lib, int8_lib, enc, precision, norm_s, layer.w_v, layer.b_v, v_s, f16_s, hint8_s, m, d_v, d_v, dispatches);
}

pub const VisionEncodeStats = struct {
    dispatch_count: u64 = 0,
    gpu_time_ns: u64 = 0,
    host_time_ns: u64 = 0,
};

/// Encodes a batch of normalized tiles `[T_tiles, 3, H, W]` on GPU inside ONE `MTLCommandBuffer`
/// and ONE `MTLComputeCommandEncoder` (zero per-layer CPU/GPU syncs), writing `[T_tiles * N_v, lm_hidden_dim]`
/// into `out_buf` (which must hold at least `T_tiles * N_v * lm_hidden_dim * 4` bytes).
pub fn encodeTilesIntoBuffer(
    device: *Device,
    vision_lib: *const VisionKernelLib,
    photon_lib: *const PhotonKernelLib,
    int8_lib: ?*const Int8KernelLib,
    weights: *const MetalVisionWeights,
    enc: *ComputeEncoder,
    images_slice: BufferSlice,
    out_slice: BufferSlice,
    num_tiles: usize,
    h: usize,
    w: usize,
    scratch_buf: *const Buffer,
    dispatches: *u64,
) VisionMetalError!void {
    const w_buf = try weights.activeBuffer();
    const cfg = weights.config;
    const p: usize = cfg.patch_size;
    const s: usize = cfg.spatial_merge_size;
    const merge_stride = p * s;
    if (num_tiles == 0 or h < merge_stride or w < merge_stride or h % merge_stride != 0 or w % merge_stride != 0) {
        return error.InvalidInputShape;
    }

    const h_p = h / p;
    const w_p = w / p;
    const n_p = h_p * w_p;
    const total_p = num_tiles * n_p;
    const d_v: usize = cfg.vision_hidden_dim;
    const d_ff: usize = cfg.vision_mlp_dim;
    const n_heads: usize = cfg.vision_heads;
    const head_dim: usize = try cfg.headDim();
    const base_grid: usize = try cfg.gridSize();
    const n_v_per_tile = (h_p / s) * (w_p / s);
    const total_v = num_tiles * n_v_per_tile;
    const proj_in: usize = s * s * d_v;
    const proj_out: usize = cfg.lm_hidden_dim;
    const proj_hid: usize = if (cfg.projector_type == .mlp_gelu_2layer) cfg.projector_hidden_dim else 0;

    const layout = try ScratchLayout.plan(total_p, total_v, d_v, d_ff, proj_in, proj_hid, weights.precision);
    if (scratch_buf.logical_bytes < layout.total_bytes) return error.BufferTooSmall;

    const x_s = BufferSlice.at(scratch_buf, layout.x);
    const norm_s = BufferSlice.at(scratch_buf, layout.norm);
    const q_s = BufferSlice.at(scratch_buf, layout.q);
    const k_s = BufferSlice.at(scratch_buf, layout.k);
    const v_s = BufferSlice.at(scratch_buf, layout.v);
    const ctx_s = BufferSlice.at(scratch_buf, layout.ctx);
    const proj_s = BufferSlice.at(scratch_buf, layout.proj);
    const mlp_s = BufferSlice.at(scratch_buf, layout.mlp);
    const merged_s = BufferSlice.at(scratch_buf, layout.merged);
    const proj_hid_s = BufferSlice.at(scratch_buf, layout.proj_hid);
    const f16_s: ?BufferSlice = if (layout.f16_act) |off| BufferSlice.at(scratch_buf, off) else null;
    const hint8_s: ?VisionHint8Scratch = if (layout.hint8_rot != null and layout.hint8_i8 != null and layout.hint8_scales != null)
        .{
            .x_rot = BufferSlice.at(scratch_buf, layout.hint8_rot.?),
            .x_i8 = BufferSlice.at(scratch_buf, layout.hint8_i8.?),
            .x_scales = BufferSlice.at(scratch_buf, layout.hint8_scales.?),
        }
    else
        null;

    _ = device;

    // 1. 2D Patch Embedding + Learned 2D Positional Embedding
    try vision_lib.encodePatchEmbed2d(
        enc,
        images_slice,
        BufferSlice.at(w_buf, weights.patch_embed_weight_off),
        BufferSlice.at(w_buf, weights.patch_embed_bias_off),
        BufferSlice.at(w_buf, weights.pos_embed_off),
        x_s,
        num_tiles,
        h,
        w,
        p,
        d_v,
        base_grid,
    );
    dispatches.* += 1;
    enc.memoryBarrier();

    // 2. N_v Pre-LayerNorm Bidirectional ViT Encoder Blocks (concurrent-safe explicit barriers)
    for (0..cfg.vision_layers) |li| {
        const layer = try weights.layerSlices(li);

        try vision_lib.encodeLayerNorm(enc, x_s, layer.ln1_weight, layer.ln1_bias, norm_s, total_p, d_v, cfg.norm_eps);
        dispatches.* += 1;
        enc.memoryBarrier();

        try encodeVisionQkv(photon_lib, int8_lib, enc, weights.precision, norm_s, layer, q_s, k_s, v_s, f16_s, hint8_s, total_p, d_v, dispatches);
        enc.memoryBarrier();

        try vision_lib.encodeBidirectionalSdpa(enc, q_s, k_s, v_s, ctx_s, num_tiles, n_p, n_heads, head_dim);
        dispatches.* += 1;
        enc.memoryBarrier();

        try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, ctx_s, layer.w_o, layer.b_o, proj_s, f16_s, hint8_s, total_p, d_v, d_v, dispatches);
        enc.memoryBarrier();
        try photon_lib.encodeResidualAdd(enc, x_s, proj_s, x_s, total_p * d_v);
        dispatches.* += 1;
        enc.memoryBarrier();

        try vision_lib.encodeLayerNorm(enc, x_s, layer.ln2_weight, layer.ln2_bias, norm_s, total_p, d_v, cfg.norm_eps);
        dispatches.* += 1;
        enc.memoryBarrier();

        try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, norm_s, layer.fc1_weight, layer.fc1_bias, mlp_s, f16_s, hint8_s, total_p, d_ff, d_v, dispatches);
        enc.memoryBarrier();
        try vision_lib.encodeGeluTanh(enc, mlp_s, mlp_s, total_p * d_ff);
        dispatches.* += 1;
        enc.memoryBarrier();

        try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, mlp_s, layer.fc2_weight, layer.fc2_bias, proj_s, f16_s, hint8_s, total_p, d_v, d_ff, dispatches);
        enc.memoryBarrier();
        try photon_lib.encodeResidualAdd(enc, x_s, proj_s, x_s, total_p * d_v);
        dispatches.* += 1;
        enc.memoryBarrier();
    }

    // 3. Post-LayerNorm -> norm_s
    try vision_lib.encodeLayerNorm(
        enc,
        x_s,
        BufferSlice.at(w_buf, weights.post_ln_weight_off),
        BufferSlice.at(w_buf, weights.post_ln_bias_off),
        norm_s,
        total_p,
        d_v,
        cfg.norm_eps,
    );
    dispatches.* += 1;
    enc.memoryBarrier();

    // 4. Spatial s x s Pixel-Shuffle Merge -> merged_s
    try vision_lib.encodePixelShuffleMerge(enc, norm_s, merged_s, num_tiles, h_p, w_p, d_v, s);
    dispatches.* += 1;
    enc.memoryBarrier();

    // 5. Multimodal Projector -> out_slice
    const proj_w = weights.projector_weight_off.linearWeight(w_buf, weights.precision);
    switch (cfg.projector_type) {
        .linear_no_bias => {
            try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, merged_s, proj_w, null, out_slice, f16_s, hint8_s, total_v, proj_out, proj_in, dispatches);
        },
        .linear_bias => {
            const b_s = BufferSlice.at(w_buf, weights.projector_bias_off.?);
            try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, merged_s, proj_w, b_s, out_slice, f16_s, hint8_s, total_v, proj_out, proj_in, dispatches);
        },
        .mlp_gelu_2layer => {
            const b1_s = BufferSlice.at(w_buf, weights.projector_bias_off.?);
            const w2 = weights.projector_fc2_weight_off.?.linearWeight(w_buf, weights.precision);
            const b2_s = BufferSlice.at(w_buf, weights.projector_fc2_bias_off.?);
            try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, merged_s, proj_w, b1_s, proj_hid_s, f16_s, hint8_s, total_v, proj_hid, proj_in, dispatches);
            enc.memoryBarrier();
            try vision_lib.encodeGeluTanh(enc, proj_hid_s, proj_hid_s, total_v * proj_hid);
            dispatches.* += 1;
            enc.memoryBarrier();
            try encodeVisionLinear(photon_lib, int8_lib, enc, weights.precision, proj_hid_s, w2, b2_s, out_slice, f16_s, hint8_s, total_v, proj_out, proj_hid, dispatches);
        },
    }
    enc.memoryBarrier();
}

pub const ScratchLayout = struct {
    x: u64,
    norm: u64,
    q: u64,
    k: u64,
    v: u64,
    ctx: u64,
    proj: u64,
    mlp: u64,
    merged: u64,
    proj_hid: u64,
    f16_act: ?u64,
    hint8_rot: ?u64 = null,
    hint8_i8: ?u64 = null,
    hint8_scales: ?u64 = null,
    total_bytes: usize,

    pub fn plan(
        total_p: usize,
        total_v: usize,
        d_v: usize,
        d_ff: usize,
        proj_in: usize,
        proj_hid: usize,
        precision: WeightPrecision,
    ) VisionMetalError!ScratchLayout {
        var cursor: u64 = 0;
        const reserveF32 = struct {
            fn f(cur: *u64, elems: usize) VisionMetalError!u64 {
                const bytes = try checkedBytes(@max(elems, 1), @sizeOf(f32));
                const off = alignUp(cur.*, SLICE_ALIGN_F32);
                cur.* = std.math.add(u64, off, bytes) catch return error.ByteSizeOverflow;
                return off;
            }
        }.f;

        const x = try reserveF32(&cursor, total_p * d_v);
        const norm = try reserveF32(&cursor, total_p * d_v);
        const q = try reserveF32(&cursor, total_p * d_v);
        const k = try reserveF32(&cursor, total_p * d_v);
        const v = try reserveF32(&cursor, total_p * d_v);
        const ctx = try reserveF32(&cursor, total_p * d_v);
        const proj = try reserveF32(&cursor, total_p * d_v);
        const mlp = try reserveF32(&cursor, total_p * d_ff);
        const merged = try reserveF32(&cursor, total_v * proj_in);
        const ph = try reserveF32(&cursor, if (proj_hid > 0) total_v * proj_hid else 1);

        var f16_act: ?u64 = null;
        if (precision == .i8_row_f16) {
            const max_elems = @max(total_p * @max(d_v, d_ff), total_v * @max(proj_in, proj_hid));
            const bytes = try checkedBytes(@max(max_elems, 1), @sizeOf(u16));
            const off = alignUp(cursor, SLICE_ALIGN_F32);
            cursor = std.math.add(u64, off, bytes) catch return error.ByteSizeOverflow;
            f16_act = off;
        }

        var hint8_rot: ?u64 = null;
        var hint8_i8: ?u64 = null;
        var hint8_scales: ?u64 = null;
        if (precision.isQuantizedI8()) {
            const max_dim_p = @max(d_v, d_ff);
            const max_dim_v = @max(proj_in, proj_hid);
            const padded_p = std.mem.alignForward(usize, @max(total_p, 1), 16);
            const padded_v = std.mem.alignForward(usize, @max(total_v, 1), 16);
            const max_elems = @max(total_p * max_dim_p, total_v * max_dim_v);
            const max_i8_elems = @max(padded_p * max_dim_p, padded_v * max_dim_v);
            const max_scale_elems = @max(
                @max(total_p, 1) * @max(max_dim_p / int8_kernels.w8a8_hadamard_block_size, 1),
                @max(total_v, 1) * @max(max_dim_v / int8_kernels.w8a8_hadamard_block_size, 1),
            );
            hint8_rot = try reserveF32(&cursor, max_elems);
            const i8_bytes = try checkedBytes(@max(max_i8_elems, 1), 1);
            const i8_off = alignUp(cursor, SLICE_ALIGN_F32);
            cursor = std.math.add(u64, i8_off, i8_bytes) catch return error.ByteSizeOverflow;
            hint8_i8 = i8_off;
            hint8_scales = try reserveF32(&cursor, max_scale_elems);
        }

        return .{
            .x = x,
            .norm = norm,
            .q = q,
            .k = k,
            .v = v,
            .ctx = ctx,
            .proj = proj,
            .mlp = mlp,
            .merged = merged,
            .proj_hid = ph,
            .f16_act = f16_act,
            .hint8_rot = hint8_rot,
            .hint8_i8 = hint8_i8,
            .hint8_scales = hint8_scales,
            .total_bytes = @intCast(alignUp(cursor, SLICE_ALIGN_F32)),
        };
    }

    pub fn requiredBytesForTiles(cfg: *const vision.VisionConfig, num_tiles: usize, h: usize, w: usize, precision: WeightPrecision) VisionMetalError!usize {
        const p: usize = cfg.patch_size;
        const s: usize = cfg.spatial_merge_size;
        const h_p = h / p;
        const w_p = w / p;
        const total_p = num_tiles * h_p * w_p;
        const total_v = num_tiles * (h_p / s) * (w_p / s);
        const proj_hid: usize = if (cfg.projector_type == .mlp_gelu_2layer) cfg.projector_hidden_dim else 0;
        const layout = try plan(total_p, total_v, cfg.vision_hidden_dim, cfg.vision_mlp_dim, s * s * cfg.vision_hidden_dim, proj_hid, precision);
        return layout.total_bytes;
    }
};

/// End-to-end Metal SigLIP ViT + pixel-shuffle + projector forward pass on `[T_tiles, 3, H, W]`
/// (or `[3, H, W]` via `encodeTileMetal`), executing inside 1 single `MTLCommandBuffer`.
pub fn encodeTilesMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    vision_lib: *const VisionKernelLib,
    photon_lib: *const PhotonKernelLib,
    int8_lib: ?*const Int8KernelLib,
    weights: *const MetalVisionWeights,
    tiles_nchw: *const core.HostTensor,
    stats_out: ?*VisionEncodeStats,
) VisionMetalError!core.HostTensor {
    _ = try weights.activeBuffer();
    if (tiles_nchw.desc.dtype != .f32) return error.InvalidDType;
    if (tiles_nchw.desc.shape.rank != 4 or tiles_nchw.desc.shape.dims[1] != 3) return error.InvalidInputShape;

    const num_tiles = tiles_nchw.desc.shape.dims[0];
    const h = tiles_nchw.desc.shape.dims[2];
    const w = tiles_nchw.desc.shape.dims[3];
    const p: usize = weights.config.patch_size;
    const s: usize = weights.config.spatial_merge_size;
    const merge_stride = p * s;
    if (num_tiles == 0 or h < merge_stride or w < merge_stride or h % merge_stride != 0 or w % merge_stride != 0) {
        return error.InvalidInputShape;
    }

    const total_v = num_tiles * (h / merge_stride) * (w / merge_stride);
    const lm_dim: usize = weights.config.lm_hidden_dim;

    const img_slice = try tiles_nchw.asSliceConst(f32);
    var img_buf = try device.allocShared(img_slice.len * @sizeOf(f32));
    defer img_buf.deinit();
    try img_buf.writeSlice(f32, img_slice);

    const scratch_bytes = try ScratchLayout.requiredBytesForTiles(&weights.config, num_tiles, h, w, weights.precision);
    var scratch_buf = try device.allocPrivate(scratch_bytes);
    defer scratch_buf.deinit();

    var out_buf = try device.allocShared(total_v * lm_dim * @sizeOf(f32));
    defer out_buf.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();

    var dispatches: u64 = 0;
    {
        var enc = try cmd.beginComputeEncoderConcurrent();
        defer enc.end();
        try encodeTilesIntoBuffer(
            device,
            vision_lib,
            photon_lib,
            int8_lib,
            weights,
            &enc,
            BufferSlice.whole(&img_buf),
            BufferSlice.whole(&out_buf),
            num_tiles,
            h,
            w,
            &scratch_buf,
            &dispatches,
        );
    }

    const sample = try cmd.commitAndWait(null, "vision_encode_tiles");
    if (stats_out) |st| {
        st.* = .{
            .dispatch_count = dispatches,
            .gpu_time_ns = sample.gpu_duration_ns,
            .host_time_ns = sample.host_submit_to_complete_ns,
        };
    }

    var out = try core.HostTensor.allocZeroed(allocator, .f32, &.{ total_v, lm_dim });
    errdefer out.deinit();
    const dst = try out.asSliceMut(f32);
    try out_buf.readSlice(f32, dst);
    return out;
}

pub fn encodeTileMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    vision_lib: *const VisionKernelLib,
    photon_lib: *const PhotonKernelLib,
    int8_lib: ?*const Int8KernelLib,
    weights: *const MetalVisionWeights,
    tile_chw: *const core.HostTensor,
    stats_out: ?*VisionEncodeStats,
) VisionMetalError!core.HostTensor {
    if (tile_chw.desc.dtype != .f32) return error.InvalidDType;
    if (tile_chw.desc.shape.rank != 3 or tile_chw.desc.shape.dims[0] != 3) return error.InvalidInputShape;
    const h = tile_chw.desc.shape.dims[1];
    const w = tile_chw.desc.shape.dims[2];
    const data = try tile_chw.asSliceConst(f32);
    var batched = try core.HostTensor.fromSliceConst(f32, data, &.{ 1, 3, h, w });
    defer batched.deinit();
    return encodeTilesMetal(allocator, device, vision_lib, photon_lib, int8_lib, weights, &batched, stats_out);
}
