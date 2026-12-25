const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const vision = @import("../vision/mod.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const pipeline_mod = @import("pipeline.zig");
const profiler_mod = @import("profiler.zig");
const photon_kernels = @import("photon_kernels.zig");
const gdn_kernels = @import("gdn_kernels.zig");
const int8_kernels = @import("int8_kernels.zig");
const vision_kernels = @import("vision_kernels.zig");
const vision_weights = @import("vision_weights.zig");
const photon_weights = @import("photon_weights.zig");

const CommandBuffer = pipeline_mod.CommandBuffer;
const ComputeEncoder = pipeline_mod.ComputeEncoder;
const Profiler = profiler_mod.Profiler;
const TimingSample = profiler_mod.TimingSample;
const BufferSlice = photon_kernels.BufferSlice;
const PhotonKernelLib = photon_kernels.PhotonKernelLib;
const GdnKernelLib = gdn_kernels.GdnKernelLib;
const Int8KernelLib = int8_kernels.Int8KernelLib;
const VisionKernelLib = vision_kernels.VisionKernelLib;
const MetalVisionReleaseReport = vision_weights.MetalVisionReleaseReport;
const TransformerLayerConfig = photon_kernels.TransformerLayerConfig;
const TransformerScratchBuffers = photon_kernels.TransformerScratchBuffers;
const KvCacheBuffers = photon_kernels.KvCacheBuffers;
pub const KvPrecision = photon_kernels.KvPrecision;
const MetalPhotonWeights = photon_weights.MetalPhotonWeights;
const WeightPrecision = photon_weights.WeightPrecision;
const MetalLinearWeight = photon_weights.MetalLinearWeight;
const MetalGdnLayerWeights = photon_weights.MetalGdnLayerWeights;
const MetalChunkerSlices = photon_weights.MetalChunkerSlices;
const MetalConverterSlices = photon_weights.MetalConverterSlices;
const MetalStackSlices = photon_weights.MetalStackSlices;
const MetalTransformerLayerWeights = photon_weights.MetalTransformerLayerWeights;
const MetalWeightsReleaseReport = photon_weights.MetalWeightsReleaseReport;

const PhotonConfig = photon.PhotonConfig;
pub const MAX_LEVELS: usize = generation.MAX_LEVELS;
pub const GenerationMode = generation.GenerationMode;
pub const GenerationCounters = generation.GenerationCounters;
pub const SessionConfig = generation.SessionConfig;
pub const StopReason = generation.StopReason;
pub const StepResult = generation.StepResult;
pub const GenerateOptions = generation.GenerateOptions;
pub const GenerateResult = generation.GenerateResult;

pub const RuntimeError = generation.GenerationError ||
    generation.SamplerError ||
    vision.MultimodalError ||
    vision_weights.VisionMetalError ||
    core.MetalError ||
    core.CoreError ||
    photon.Error ||
    std.mem.Allocator.Error;

const SLICE_ALIGN: u64 = 16;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn checkedFloatBytes(elems: usize) RuntimeError!u64 {
    const b = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

fn checkedHalfBytes(elems: usize) RuntimeError!u64 {
    const b = std.math.mul(usize, elems, @sizeOf(u16)) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

const ArenaPlanner = struct {
    cursor: u64 = 0,

    fn reserveFloats(self: *ArenaPlanner, elems: usize) RuntimeError!u64 {
        const bytes = try checkedFloatBytes(elems);
        const aligned = alignUp(self.cursor, SLICE_ALIGN);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn reserveHalfs(self: *ArenaPlanner, elems: usize) RuntimeError!u64 {
        const bytes = try checkedHalfBytes(elems);
        const aligned = alignUp(self.cursor, SLICE_ALIGN);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn reserveBytes(self: *ArenaPlanner, byte_count: usize) RuntimeError!u64 {
        const bytes: u64 = @intCast(@max(byte_count, 1));
        const aligned = alignUp(self.cursor, SLICE_ALIGN);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn totalBytes(self: ArenaPlanner) usize {
        return @intCast(@max(alignUp(self.cursor, SLICE_ALIGN), SLICE_ALIGN));
    }
};

const TransformerScratchLayout = struct {
    normed: u64,
    q: u64,
    k: u64,
    v: u64,
    attn_ctx: u64,
    sub_out: u64,
    mid: u64,
    ffn_gate: u64,
    ffn_up: u64,
    h_a: u64,
    h_b: u64,
    has_attn_output_gate: bool = false,
    q_gate: u64 = 0,
    attn_gate: u64 = 0,
    has_gdn: bool = false,
    gdn_qkv: u64 = 0,
    gdn_qkv_conv: u64 = 0,
    gdn_z: u64 = 0,
    gdn_a: u64 = 0,
    gdn_b: u64 = 0,
    gdn_out: u64 = 0,
    gdn_tmp_conv: u64 = 0,
    gdn_tmp_ssm: u64 = 0,
    has_splitk: bool = false,
    splitk_max: u64 = 0,
    splitk_sum: u64 = 0,
    splitk_out: u64 = 0,
    splitk_max_splits: usize = 0,

    fn reserve(planner: *ArenaPlanner, cfg: *const PhotonConfig, max_seq: usize) RuntimeError!TransformerScratchLayout {
        return reserveWithSplitK(planner, cfg, max_seq, 0);
    }

    fn reserveWithSplitK(
        planner: *ArenaPlanner,
        cfg: *const PhotonConfig,
        max_seq: usize,
        splitk_max_splits: usize,
    ) RuntimeError!TransformerScratchLayout {
        const seq = @max(max_seq, 1);
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        const normed = try planner.reserveFloats(seq * d);
        const q = try planner.reserveFloats(seq * q_dim);
        const k = try planner.reserveFloats(seq * kv_dim);
        const v = try planner.reserveFloats(seq * kv_dim);
        const attn_ctx = try planner.reserveFloats(seq * q_dim);
        const sub_out = try planner.reserveFloats(seq * d);
        const mid = try planner.reserveFloats(seq * d);
        const ffn_gate = try planner.reserveFloats(seq * ff);
        const ffn_up = try planner.reserveFloats(seq * ff);
        const h_a = try planner.reserveFloats(seq * d);
        const h_b = try planner.reserveFloats(seq * d);

        const has_gate = cfg.has_attn_output_gate;
        const q_gate = if (has_gate) try planner.reserveFloats(seq * cfg.qProjOutDim()) else 0;
        const attn_gate = if (has_gate) try planner.reserveFloats(seq * q_dim) else 0;

        const has_gdn = cfg.has_gdn_layers;
        const conv_dim = if (has_gdn) cfg.gdnConvDim() else 0;
        const val_dim = if (has_gdn) cfg.gdnValueDim() else 0;
        const hv = cfg.linear_num_value_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const gdn_qkv = if (has_gdn) try planner.reserveFloats(seq * conv_dim) else 0;
        const gdn_qkv_conv = if (has_gdn) try planner.reserveFloats(seq * conv_dim) else 0;
        const gdn_z = if (has_gdn) try planner.reserveFloats(seq * val_dim) else 0;
        const gdn_a = if (has_gdn) try planner.reserveFloats(seq * hv) else 0;
        const gdn_b = if (has_gdn) try planner.reserveFloats(seq * hv) else 0;
        const gdn_out = if (has_gdn) try planner.reserveFloats(seq * val_dim) else 0;
        const gdn_tmp_conv = if (has_gdn) try planner.reserveFloats(conv_dim * ck) else 0;
        const gdn_tmp_ssm = if (has_gdn) try planner.reserveFloats(hv * d_k * d_v) else 0;

        const has_splitk = splitk_max_splits > 1;
        const splitk_max = if (has_splitk) try planner.reserveFloats(cfg.n_heads * splitk_max_splits) else 0;
        const splitk_sum = if (has_splitk) try planner.reserveFloats(cfg.n_heads * splitk_max_splits) else 0;
        const splitk_out = if (has_splitk) try planner.reserveFloats(cfg.n_heads * splitk_max_splits * cfg.head_dim) else 0;

        return .{
            .normed = normed,
            .q = q,
            .k = k,
            .v = v,
            .attn_ctx = attn_ctx,
            .sub_out = sub_out,
            .mid = mid,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .h_a = h_a,
            .h_b = h_b,
            .has_attn_output_gate = has_gate,
            .q_gate = q_gate,
            .attn_gate = attn_gate,
            .has_gdn = has_gdn,
            .gdn_qkv = gdn_qkv,
            .gdn_qkv_conv = gdn_qkv_conv,
            .gdn_z = gdn_z,
            .gdn_a = gdn_a,
            .gdn_b = gdn_b,
            .gdn_out = gdn_out,
            .gdn_tmp_conv = gdn_tmp_conv,
            .gdn_tmp_ssm = gdn_tmp_ssm,
            .has_splitk = has_splitk,
            .splitk_max = splitk_max,
            .splitk_sum = splitk_sum,
            .splitk_out = splitk_out,
            .splitk_max_splits = splitk_max_splits,
        };
    }

    fn layerScratch(self: TransformerScratchLayout, buf: *const Buffer) TransformerScratchBuffers {
        return .{
            .normed = BufferSlice.at(buf, self.normed),
            .q = BufferSlice.at(buf, self.q),
            .k = BufferSlice.at(buf, self.k),
            .v = BufferSlice.at(buf, self.v),
            .attn_ctx = BufferSlice.at(buf, self.attn_ctx),
            .sub_out = BufferSlice.at(buf, self.sub_out),
            .mid = BufferSlice.at(buf, self.mid),
            .ffn_gate = BufferSlice.at(buf, self.ffn_gate),
            .ffn_up = BufferSlice.at(buf, self.ffn_up),
            .splitk = if (self.has_splitk) .{
                .partial_max = BufferSlice.at(buf, self.splitk_max),
                .partial_sum = BufferSlice.at(buf, self.splitk_sum),
                .partial_out = BufferSlice.at(buf, self.splitk_out),
                .max_splits = self.splitk_max_splits,
            } else null,
        };
    }

    fn hA(self: TransformerScratchLayout, buf: *const Buffer) BufferSlice {
        return BufferSlice.at(buf, self.h_a);
    }

    fn hB(self: TransformerScratchLayout, buf: *const Buffer) BufferSlice {
        return BufferSlice.at(buf, self.h_b);
    }
};

/// Private GPU KV cache for one PHOTON Transformer stack (`[n_layers, capacity, n_kv_heads, head_dim]`).
/// Tracks active logical length `len <= capacity` and reports logical vs allocated GPU bytes separately.
/// Supports exact FP32 (`.f32`, default) and symmetric per-token-per-head INT8 (`.i8`, ADR-0003).
pub const MetalKvCache = struct {
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
    precision: KvPrecision = .f32,
    layer_bytes: u64,
    v_base_offset: u64,
    scale_layer_bytes: u64 = 0,
    k_scales_offset: u64 = 0,
    v_scales_offset: u64 = 0,
    total_logical_capacity_bytes: u64,
    buf: ?Buffer,

    pub fn init(
        device: *Device,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) RuntimeError!MetalKvCache {
        return initWithPrecision(device, n_layers, n_kv_heads, head_dim, capacity, .f32);
    }

    pub fn initWithPrecision(
        device: *Device,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        precision: KvPrecision,
    ) RuntimeError!MetalKvCache {
        const kv_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.ShapeOverflow;
        const per_layer_elems = std.math.mul(usize, capacity, kv_dim) catch return error.ShapeOverflow;

        if (precision == .f32) {
            const layer_bytes = try checkedFloatBytes(per_layer_elems);
            const k_total_bytes = std.math.mul(u64, @intCast(n_layers), layer_bytes) catch return error.ByteSizeOverflow;
            const v_base_offset = alignUp(k_total_bytes, SLICE_ALIGN);
            const total_logical = std.math.add(u64, v_base_offset, k_total_bytes) catch return error.ByteSizeOverflow;

            var cache = MetalKvCache{
                .n_layers = n_layers,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .capacity = capacity,
                .len = 0,
                .precision = .f32,
                .layer_bytes = layer_bytes,
                .v_base_offset = v_base_offset,
                .scale_layer_bytes = 0,
                .k_scales_offset = 0,
                .v_scales_offset = 0,
                .total_logical_capacity_bytes = total_logical,
                .buf = null,
            };
            try cache.ensureAllocated(device);
            return cache;
        }

        // Symmetric per-token-per-head INT8: `[n_layers, capacity, n_kv_heads, head_dim]` i8 + `[n_layers, capacity, n_kv_heads]` f32 scales
        const raw_q_layer_bytes: u64 = @intCast(per_layer_elems);
        const layer_bytes = if (capacity == 0) 0 else alignUp(raw_q_layer_bytes, SLICE_ALIGN);
        const k_total_bytes = std.math.mul(u64, @intCast(n_layers), layer_bytes) catch return error.ByteSizeOverflow;
        const v_base_offset = alignUp(k_total_bytes, SLICE_ALIGN);
        const k_scales_offset = alignUp(std.math.add(u64, v_base_offset, k_total_bytes) catch return error.ByteSizeOverflow, SLICE_ALIGN);

        const scale_elems = std.math.mul(usize, capacity, n_kv_heads) catch return error.ShapeOverflow;
        const raw_scale_bytes = try checkedFloatBytes(scale_elems);
        const scale_layer_bytes = if (capacity == 0) 0 else alignUp(raw_scale_bytes, SLICE_ALIGN);
        const scales_total = std.math.mul(u64, @intCast(n_layers), scale_layer_bytes) catch return error.ByteSizeOverflow;
        const v_scales_offset = alignUp(std.math.add(u64, k_scales_offset, scales_total) catch return error.ByteSizeOverflow, SLICE_ALIGN);
        const total_logical = std.math.add(u64, v_scales_offset, scales_total) catch return error.ByteSizeOverflow;

        var cache = MetalKvCache{
            .n_layers = n_layers,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .capacity = capacity,
            .len = 0,
            .precision = .i8,
            .layer_bytes = layer_bytes,
            .v_base_offset = v_base_offset,
            .scale_layer_bytes = scale_layer_bytes,
            .k_scales_offset = k_scales_offset,
            .v_scales_offset = v_scales_offset,
            .total_logical_capacity_bytes = total_logical,
            .buf = null,
        };
        try cache.ensureAllocated(device);
        return cache;
    }

    pub fn ensureAllocated(self: *MetalKvCache, device: *Device) RuntimeError!void {
        if (self.capacity == 0 or self.buf != null) return;
        self.buf = try device.allocPrivate(@intCast(self.total_logical_capacity_bytes));
        self.len = 0;
    }

    pub fn release(self: *MetalKvCache) void {
        if (self.buf) |*b| {
            b.deinit();
            self.buf = null;
        }
        self.len = 0;
    }

    pub fn deinit(self: *MetalKvCache) void {
        self.release();
    }

    pub fn reset(self: *MetalKvCache) void {
        self.len = 0;
    }

    pub fn isAllocated(self: *const MetalKvCache) bool {
        return self.buf != null;
    }

    /// Logical byte footprint of active KV entries:
    /// - `.f32`: `2 * n_layers * len * n_kv_heads * head_dim * sizeof(f32)` (PHOTON_SPEC §3.6 & §6.4).
    /// - `.i8`: `2 * n_layers * len * n_kv_heads * (head_dim * sizeof(i8) + sizeof(f32))` (ADR-0003).
    pub fn logicalBytes(self: *const MetalKvCache) u64 {
        const layers_u64: u64 = @intCast(self.n_layers);
        const len_u64: u64 = @intCast(self.len);
        const heads_u64: u64 = @intCast(self.n_kv_heads);
        const hd_u64: u64 = @intCast(self.head_dim);
        return switch (self.precision) {
            .f32 => 2 * layers_u64 * len_u64 * heads_u64 * hd_u64 * @sizeOf(f32),
            .i8 => 2 * layers_u64 * len_u64 * heads_u64 * (hd_u64 * @sizeOf(i8) + @sizeOf(f32)),
        };
    }

    /// Metal `allocatedSize` bytes currently backed on GPU (`0` when released or `capacity == 0`).
    pub fn allocatedBytes(self: *const MetalKvCache) u64 {
        return if (self.buf) |*b| b.allocated_bytes else 0;
    }

    /// Metal `length` (logical buffer size) currently backed on GPU (`0` when released or `capacity == 0`).
    pub fn bufferLogicalBytes(self: *const MetalKvCache) u64 {
        return if (self.buf) |*b| b.logical_bytes else 0;
    }

    pub fn layerBuffers(self: *const MetalKvCache, layer_idx: usize) RuntimeError!KvCacheBuffers {
        std.debug.assert(layer_idx < self.n_layers);
        const b = if (self.buf) |*buf_ref| buf_ref else return error.KvCacheOverflow;
        const off = @as(u64, @intCast(layer_idx)) * self.layer_bytes;
        if (self.precision == .i8) {
            const s_off = @as(u64, @intCast(layer_idx)) * self.scale_layer_bytes;
            return .{
                .k_cache = BufferSlice.at(b, off),
                .v_cache = BufferSlice.at(b, self.v_base_offset + off),
                .max_seq = self.capacity,
                .k_scales = BufferSlice.at(b, self.k_scales_offset + s_off),
                .v_scales = BufferSlice.at(b, self.v_scales_offset + s_off),
                .precision = .i8,
            };
        }
        return .{
            .k_cache = BufferSlice.at(b, off),
            .v_cache = BufferSlice.at(b, self.v_base_offset + off),
            .max_seq = self.capacity,
            .precision = .f32,
        };
    }
};

pub const MetalGdnLayerStateSlices = struct {
    conv_state: BufferSlice,
    ssm_state: BufferSlice,
};

/// Private GPU recurrent GDN state container for one PHOTON stack:
/// stores compact `[conv_state[conv_dim, conv_k], ssm_state[H_v, d_k, d_v]]` ONLY for
/// layers whose bit is set in `gdn_mask` (0 bytes allocated for homogeneous stacks).
pub const MetalGdnStackState = struct {
    n_layers: usize = 0,
    gdn_mask: u64 = 0,
    has_gdn_layers: bool = false,
    conv_elems: usize = 0,
    ssm_elems: usize = 0,
    conv_bytes_aligned: u64 = 0,
    layer_stride_bytes: u64 = 0,
    gdn_layer_count: usize = 0,
    layer_slot: [64]i8 = @splat(-1),
    total_logical_capacity_bytes: u64 = 0,
    buf: ?Buffer = null,
    needs_zero: bool = true,

    pub fn init(
        device: *Device,
        cfg: *const PhotonConfig,
        n_layers: usize,
        gdn_mask: u64,
    ) RuntimeError!MetalGdnStackState {
        var st = MetalGdnStackState{
            .n_layers = n_layers,
            .gdn_mask = gdn_mask,
            .has_gdn_layers = cfg.has_gdn_layers,
        };
        if (!cfg.has_gdn_layers or gdn_mask == 0 or n_layers == 0) return st;

        var count: usize = 0;
        for (0..n_layers) |li| {
            if (li < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(li))) != 0)) {
                st.layer_slot[li] = @intCast(count);
                count += 1;
            }
        }
        if (count == 0) return st;

        const conv_dim = cfg.gdnConvDim();
        const conv_elems = std.math.mul(usize, conv_dim, cfg.linear_conv_kernel_dim) catch return error.ShapeOverflow;
        const ssm_hd = std.math.mul(usize, cfg.linear_key_head_dim, cfg.linear_value_head_dim) catch return error.ShapeOverflow;
        const ssm_elems = std.math.mul(usize, cfg.linear_num_value_heads, ssm_hd) catch return error.ShapeOverflow;
        const conv_bytes_aligned = alignUp(try checkedFloatBytes(conv_elems), SLICE_ALIGN);
        const ssm_bytes_aligned = alignUp(try checkedFloatBytes(ssm_elems), SLICE_ALIGN);
        const layer_stride = std.math.add(u64, conv_bytes_aligned, ssm_bytes_aligned) catch return error.ByteSizeOverflow;
        const total_bytes = std.math.mul(u64, @intCast(count), layer_stride) catch return error.ByteSizeOverflow;

        st.conv_elems = conv_elems;
        st.ssm_elems = ssm_elems;
        st.conv_bytes_aligned = conv_bytes_aligned;
        st.layer_stride_bytes = layer_stride;
        st.gdn_layer_count = count;
        st.total_logical_capacity_bytes = total_bytes;
        try st.ensureAllocated(device);
        return st;
    }

    pub fn ensureAllocated(self: *MetalGdnStackState, device: *Device) RuntimeError!void {
        if (self.gdn_layer_count == 0 or self.buf != null) return;
        self.buf = try device.allocPrivate(@intCast(self.total_logical_capacity_bytes));
        self.needs_zero = true;
    }

    pub fn release(self: *MetalGdnStackState) void {
        if (self.buf) |*b| {
            b.deinit();
            self.buf = null;
        }
        self.needs_zero = true;
    }

    pub fn deinit(self: *MetalGdnStackState) void {
        self.release();
    }

    pub fn reset(self: *MetalGdnStackState) void {
        self.needs_zero = true;
    }

    pub fn allocatedBytes(self: *const MetalGdnStackState) u64 {
        return if (self.buf) |*b| b.allocated_bytes else 0;
    }

    pub fn bufferLogicalBytes(self: *const MetalGdnStackState) u64 {
        return if (self.buf) |*b| b.logical_bytes else 0;
    }

    pub fn layerState(self: *const MetalGdnStackState, layer_idx: usize) RuntimeError!MetalGdnLayerStateSlices {
        std.debug.assert(layer_idx < self.n_layers and layer_idx < 64);
        const slot = self.layer_slot[layer_idx];
        std.debug.assert(slot >= 0);
        const b = if (self.buf) |*buf_ref| buf_ref else return error.KvCacheOverflow;
        const base = @as(u64, @intCast(slot)) * self.layer_stride_bytes;
        return .{
            .conv_state = BufferSlice.at(b, base),
            .ssm_state = BufferSlice.at(b, base + self.conv_bytes_aligned),
        };
    }

    pub fn encodeZeroIfNeeded(
        self: *MetalGdnStackState,
        kernels: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        zero_buf: *const Buffer,
    ) RuntimeError!void {
        if (!self.needs_zero or self.gdn_layer_count == 0) return;
        const b = if (self.buf) |*buf_ref| buf_ref else return error.KvCacheOverflow;
        const z_src = BufferSlice.whole(zero_buf);
        for (0..self.gdn_layer_count) |slot| {
            const base = @as(u64, @intCast(slot)) * self.layer_stride_bytes;
            if (self.conv_elems > 0) {
                try kernels.encodeChunkConcat(enc, z_src, BufferSlice.at(b, base), 1, 1, self.conv_elems, 0);
            }
            if (self.ssm_elems > 0) {
                try kernels.encodeChunkConcat(enc, z_src, BufferSlice.at(b, base + self.conv_bytes_aligned), 1, 1, self.ssm_elems, 0);
            }
        }
        enc.memoryBarrier();
        self.needs_zero = false;
    }
};

fn allocGdnZeroBuffer(device: *Device, cfg: *const PhotonConfig) RuntimeError!Buffer {
    const conv_elems = std.math.mul(usize, cfg.gdnConvDim(), cfg.linear_conv_kernel_dim) catch return error.ShapeOverflow;
    const ssm_hd = std.math.mul(usize, cfg.linear_key_head_dim, cfg.linear_value_head_dim) catch return error.ShapeOverflow;
    const ssm_elems = std.math.mul(usize, cfg.linear_num_value_heads, ssm_hd) catch return error.ShapeOverflow;
    const max_elems = @max(@max(conv_elems, ssm_elems), 1);
    const bytes = try checkedFloatBytes(max_elems);
    var buf = try device.allocShared(@intCast(bytes));
    errdefer buf.deinit();
    @memset(try buf.asBytesMut(), 0);
    return buf;
}

fn encodeZeroFloats(
    kernels: *const PhotonKernelLib,
    enc: *ComputeEncoder,
    zero_buf: *const Buffer,
    dst: BufferSlice,
    elems: usize,
) RuntimeError!void {
    if (elems == 0) return;
    try kernels.encodeChunkConcat(enc, BufferSlice.whole(zero_buf), dst, 1, 1, elems, 0);
    enc.memoryBarrier();
}

pub const MetalGpuStats = struct {
    prefill_command_buffers: u64 = 0,
    decode_command_buffers: u64 = 0,
    max_command_buffers_per_step: u32 = 0,
    total_dispatches: u64 = 0,
    /// Dispatches executing lower-encoder ops (`enc_embed`, `chunker[0..L-2]`, `encoder[0..L-2]`)
    /// during decode steps. MUST remain strictly `0` in `.rec_gen`!
    lower_encoder_decode_dispatches: u64 = 0,
    /// Dispatches executing top-level encoder ops (`chunker[L-1]`, `encoder[L-1]`) during decode steps.
    top_encoder_decode_dispatches: u64 = 0,
    /// Dispatches executing Vision Tower (ViT + projector) ops during multimodal prefill.
    vision_prefill_dispatches: u64 = 0,
    /// Dispatches executing Vision Tower ops during decode steps (MUST remain strictly `0`!).
    vision_decode_dispatches: u64 = 0,
    /// GPU active time spent in Vision Tower encoding + multimodal stream assembly (ns).
    vision_encode_gpu_ns: u64 = 0,
    /// Per-row INT8 linear dispatch breakdown (`0` in `.f32` mode).
    int8_matvec_dispatches: u64 = 0,
    int8_matmul_dispatches: u64 = 0,
    int8_nax_f32_dispatches: u64 = 0,
    int8_nax_f16_dispatches: u64 = 0,
    /// Two-pass Split-K FlashDecoding SDPA activations during `q_len == 1` decode (`kv_len >= 512`).
    splitk_sdpa_dispatches: u64 = 0,
    recall_blocks_materialized: u64 = 0,
    recall_blocks_reused: u64 = 0,
    recall_refreshes_skipped: u64 = 0,
    total_gpu_ns: u64 = 0,
    total_host_encode_ns: u64 = 0,
    total_host_submit_to_complete_ns: u64 = 0,
    valid_gpu_timestamp_samples: u64 = 0,

    pub fn reset(self: *MetalGpuStats) void {
        self.* = .{};
    }
};

pub const MetalMemoryReport = struct {
    enc_kv_logical_bytes: u64,
    enc_kv_allocated_bytes: u64,
    lower_enc_kv_allocated_bytes: u64,
    top_enc_kv_allocated_bytes: u64,
    dec_kv_logical_bytes: u64,
    dec_kv_allocated_bytes: u64,
    weights_logical_bytes: u64,
    weights_allocated_bytes: u64,
    device_tracked_logical_bytes: u64,
    device_tracked_allocated_bytes: u64,
    device_live_buffers: usize,
    driver_current_allocated_bytes: u64,
};

pub const MetalSessionReleaseReport = struct {
    kv_logical_bytes_released: u64 = 0,
    kv_allocated_bytes_released: u64 = 0,
    gdn_state_logical_bytes_released: u64 = 0,
    gdn_state_allocated_bytes_released: u64 = 0,
    open_state_logical_bytes_released: u64 = 0,
    open_state_allocated_bytes_released: u64 = 0,
    tracked_allocated_before: u64 = 0,
    tracked_allocated_after: u64 = 0,
    driver_allocated_before: u64 = 0,
    driver_allocated_after: u64 = 0,

    pub fn totalAllocatedBytesReleased(self: MetalSessionReleaseReport) u64 {
        return self.kv_allocated_bytes_released + self.gdn_state_allocated_bytes_released + self.open_state_allocated_bytes_released;
    }

    pub fn totalLogicalBytesReleased(self: MetalSessionReleaseReport) u64 {
        return self.kv_logical_bytes_released + self.gdn_state_logical_bytes_released + self.open_state_logical_bytes_released;
    }
};

pub const MetalFullReleaseReport = struct {
    session: MetalSessionReleaseReport,
    weights: MetalWeightsReleaseReport,

    pub fn totalAllocatedBytesReleased(self: MetalFullReleaseReport) u64 {
        return self.session.totalAllocatedBytesReleased() + self.weights.allocated_bytes_released;
    }
};

/// Dual Post-Prefill Release report (ADR-0001 §2.5): physically frees BOTH `vision_tower_group`
/// AND `lower_encoder_group` + lower encoder KV caches (`KV^(1..L-1)`).
pub const MetalDualReleaseReport = struct {
    vision: MetalVisionReleaseReport = .{},
    session: MetalSessionReleaseReport = .{},
    weights: MetalWeightsReleaseReport = .{},

    pub fn totalAllocatedBytesReleased(self: MetalDualReleaseReport) u64 {
        return self.vision.allocated_bytes_released +
            self.session.totalAllocatedBytesReleased() +
            self.weights.allocated_bytes_released;
    }

    pub fn driverAllocatedBefore(self: MetalDualReleaseReport) u64 {
        return self.vision.driver_allocated_before;
    }

    pub fn driverAllocatedAfter(self: MetalDualReleaseReport) u64 {
        return self.weights.driver_allocated_after;
    }
};

/// Compact private GPU snapshot of one encoder level's prefix KV cache and outputs
/// for coarse `B`-aligned prefix caching (`src/serve/prefix_cache.zig`).
pub const MetalPrefixLevelSnapshot = struct {
    enc_kv_len: usize,
    kv_precision: KvPrecision,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layer_bytes: u64,
    v_base_offset: u64,
    scale_layer_bytes: u64 = 0,
    k_scales_offset: u64 = 0,
    v_scales_offset: u64 = 0,
    kv_buf: Buffer,
    enc_out_buf: Buffer,

    pub fn deinit(self: *MetalPrefixLevelSnapshot) void {
        self.kv_buf.deinit();
        self.enc_out_buf.deinit();
    }

    pub fn allocatedBytes(self: *const MetalPrefixLevelSnapshot) u64 {
        return self.kv_buf.allocated_bytes + self.enc_out_buf.allocated_bytes;
    }
};

/// Immutable GPU snapshot of a `B`-aligned prompt prefix (`enc_kv[0..L-1]`,
/// `enc_out[0..L-1]`, and optional `indexer_k`), reusable across independent
/// `MetalSession`s via fast GPU-to-GPU blit copies with exact numerical parity.
pub const MetalPrefixSnapshot = struct {
    allocator: std.mem.Allocator,
    prefix_tokens: []u32,
    num_levels: usize,
    meta_stride: usize,
    kv_precision: KvPrecision,
    levels: [MAX_LEVELS]?MetalPrefixLevelSnapshot = @splat(null),
    indexer_k_buf: ?Buffer = null,
    indexer_k_len: usize = 0,
    total_gpu_bytes: u64 = 0,

    pub fn deinit(self: *MetalPrefixSnapshot) void {
        for (0..MAX_LEVELS) |lvl| {
            if (self.levels[lvl]) |*ls| {
                ls.deinit();
                self.levels[lvl] = null;
            }
        }
        if (self.indexer_k_buf) |*b| {
            b.deinit();
            self.indexer_k_buf = null;
        }
        if (self.prefix_tokens.len > 0) {
            self.allocator.free(self.prefix_tokens);
            self.prefix_tokens = &.{};
        }
        self.total_gpu_bytes = 0;
    }
};

fn encodeBlitRestoreKv(
    cmd: *CommandBuffer,
    snap: *const MetalPrefixLevelSnapshot,
    dst: *MetalKvCache,
    q_match: usize,
) RuntimeError!void {
    if (q_match == 0) return;
    std.debug.assert(q_match <= snap.enc_kv_len);
    std.debug.assert(q_match <= dst.capacity);
    std.debug.assert(snap.kv_precision == dst.precision);

    const dst_buf = if (dst.buf) |*b| b else return error.KvCacheOverflow;
    const kv_dim = snap.n_kv_heads * snap.head_dim;

    var blit = try cmd.beginBlitEncoder();
    defer blit.end();

    if (snap.kv_precision == .f32) {
        const active_bytes = try checkedFloatBytes(q_match * kv_dim);
        for (0..snap.n_layers) |li| {
            const li_u64: u64 = @intCast(li);
            try blit.copy(&snap.kv_buf, li_u64 * snap.layer_bytes, dst_buf, li_u64 * dst.layer_bytes, active_bytes);
            try blit.copy(
                &snap.kv_buf,
                snap.v_base_offset + li_u64 * snap.layer_bytes,
                dst_buf,
                dst.v_base_offset + li_u64 * dst.layer_bytes,
                active_bytes,
            );
        }
    } else {
        const active_q_bytes: u64 = @intCast(q_match * kv_dim);
        const active_s_bytes = try checkedFloatBytes(q_match * snap.n_kv_heads);
        for (0..snap.n_layers) |li| {
            const li_u64: u64 = @intCast(li);
            try blit.copy(&snap.kv_buf, li_u64 * snap.layer_bytes, dst_buf, li_u64 * dst.layer_bytes, active_q_bytes);
            try blit.copy(
                &snap.kv_buf,
                snap.v_base_offset + li_u64 * snap.layer_bytes,
                dst_buf,
                dst.v_base_offset + li_u64 * dst.layer_bytes,
                active_q_bytes,
            );
            try blit.copy(
                &snap.kv_buf,
                snap.k_scales_offset + li_u64 * snap.scale_layer_bytes,
                dst_buf,
                dst.k_scales_offset + li_u64 * dst.scale_layer_bytes,
                active_s_bytes,
            );
            try blit.copy(
                &snap.kv_buf,
                snap.v_scales_offset + li_u64 * snap.scale_layer_bytes,
                dst_buf,
                dst.v_scales_offset + li_u64 * dst.scale_layer_bytes,
                active_s_bytes,
            );
        }
    }
    dst.len = q_match;
}

fn allocAndEncodeCaptureSnapshot(
    allocator: std.mem.Allocator,
    device: *Device,
    cmd: *CommandBuffer,
    cfg: *const PhotonConfig,
    cum_strides: *const [MAX_LEVELS + 1]usize,
    prompt_aligned: []const u32,
    enc_kv: []const MetalKvCache,
    enc_out_slices: *const [MAX_LEVELS]BufferSlice,
    indexer_k_buf: ?*const Buffer,
    indexer_k_len: usize,
) RuntimeError!MetalPrefixSnapshot {
    const num_levels = cfg.num_levels;
    const meta_stride = cum_strides[num_levels];
    std.debug.assert(prompt_aligned.len >= meta_stride and prompt_aligned.len % meta_stride == 0);

    const prefix_copy = try allocator.dupe(u32, prompt_aligned);
    var snap = MetalPrefixSnapshot{
        .allocator = allocator,
        .prefix_tokens = prefix_copy,
        .num_levels = num_levels,
        .meta_stride = meta_stride,
        .kv_precision = enc_kv[0].precision,
    };
    errdefer snap.deinit();

    const d_model = cfg.d_model;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;

    var blit = try cmd.beginBlitEncoder();
    defer blit.end();

    for (0..num_levels) |lvl| {
        const q_cap = prompt_aligned.len / cum_strides[lvl + 1];
        const src_kv = &enc_kv[lvl];
        const src_buf = if (src_kv.buf) |*b| b else return error.KvCacheOverflow;
        std.debug.assert(src_kv.len >= q_cap);

        const out_bytes = try checkedFloatBytes(q_cap * d_model);
        var enc_out_buf = try device.allocPrivate(@intCast(out_bytes));
        errdefer enc_out_buf.deinit();
        try blit.copy(enc_out_slices[lvl].buffer, enc_out_slices[lvl].offset, &enc_out_buf, 0, out_bytes);

        const enc_n_layers = cfg.encLayersAt(lvl);
        if (src_kv.precision == .f32) {
            const active_bytes = try checkedFloatBytes(q_cap * kv_dim);
            const layer_bytes = alignUp(active_bytes, SLICE_ALIGN);
            const k_total = std.math.mul(u64, @intCast(enc_n_layers), layer_bytes) catch return error.ByteSizeOverflow;
            const v_base = alignUp(k_total, SLICE_ALIGN);
            const total_bytes = std.math.add(u64, v_base, k_total) catch return error.ByteSizeOverflow;

            var kv_buf = try device.allocPrivate(@intCast(total_bytes));
            errdefer kv_buf.deinit();
            for (0..enc_n_layers) |li| {
                const li_u64: u64 = @intCast(li);
                try blit.copy(src_buf, li_u64 * src_kv.layer_bytes, &kv_buf, li_u64 * layer_bytes, active_bytes);
                try blit.copy(
                    src_buf,
                    src_kv.v_base_offset + li_u64 * src_kv.layer_bytes,
                    &kv_buf,
                    v_base + li_u64 * layer_bytes,
                    active_bytes,
                );
            }
            snap.levels[lvl] = .{
                .enc_kv_len = q_cap,
                .kv_precision = .f32,
                .n_layers = enc_n_layers,
                .n_kv_heads = cfg.n_kv_heads,
                .head_dim = cfg.head_dim,
                .layer_bytes = layer_bytes,
                .v_base_offset = v_base,
                .kv_buf = kv_buf,
                .enc_out_buf = enc_out_buf,
            };
        } else {
            const active_q_bytes: u64 = @intCast(q_cap * kv_dim);
            const layer_bytes = alignUp(active_q_bytes, SLICE_ALIGN);
            const k_total = std.math.mul(u64, @intCast(enc_n_layers), layer_bytes) catch return error.ByteSizeOverflow;
            const v_base = alignUp(k_total, SLICE_ALIGN);
            const k_scales_off = alignUp(std.math.add(u64, v_base, k_total) catch return error.ByteSizeOverflow, SLICE_ALIGN);

            const active_s_bytes = try checkedFloatBytes(q_cap * cfg.n_kv_heads);
            const scale_layer_bytes = alignUp(active_s_bytes, SLICE_ALIGN);
            const s_total = std.math.mul(u64, @intCast(enc_n_layers), scale_layer_bytes) catch return error.ByteSizeOverflow;
            const v_scales_off = alignUp(std.math.add(u64, k_scales_off, s_total) catch return error.ByteSizeOverflow, SLICE_ALIGN);
            const total_bytes = std.math.add(u64, v_scales_off, s_total) catch return error.ByteSizeOverflow;

            var kv_buf = try device.allocPrivate(@intCast(total_bytes));
            errdefer kv_buf.deinit();
            for (0..enc_n_layers) |li| {
                const li_u64: u64 = @intCast(li);
                try blit.copy(src_buf, li_u64 * src_kv.layer_bytes, &kv_buf, li_u64 * layer_bytes, active_q_bytes);
                try blit.copy(
                    src_buf,
                    src_kv.v_base_offset + li_u64 * src_kv.layer_bytes,
                    &kv_buf,
                    v_base + li_u64 * layer_bytes,
                    active_q_bytes,
                );
                try blit.copy(
                    src_buf,
                    src_kv.k_scales_offset + li_u64 * src_kv.scale_layer_bytes,
                    &kv_buf,
                    k_scales_off + li_u64 * scale_layer_bytes,
                    active_s_bytes,
                );
                try blit.copy(
                    src_buf,
                    src_kv.v_scales_offset + li_u64 * src_kv.scale_layer_bytes,
                    &kv_buf,
                    v_scales_off + li_u64 * scale_layer_bytes,
                    active_s_bytes,
                );
            }
            snap.levels[lvl] = .{
                .enc_kv_len = q_cap,
                .kv_precision = .i8,
                .n_layers = enc_n_layers,
                .n_kv_heads = cfg.n_kv_heads,
                .head_dim = cfg.head_dim,
                .layer_bytes = layer_bytes,
                .v_base_offset = v_base,
                .scale_layer_bytes = scale_layer_bytes,
                .k_scales_offset = k_scales_off,
                .v_scales_offset = v_scales_off,
                .kv_buf = kv_buf,
                .enc_out_buf = enc_out_buf,
            };
        }
        snap.total_gpu_bytes += snap.levels[lvl].?.allocatedBytes();
    }

    const q_top = prompt_aligned.len / meta_stride;
    if (indexer_k_buf) |idx_src| {
        if (indexer_k_len >= q_top and q_top > 0) {
            const idx_bytes = try checkedFloatBytes(q_top * @as(usize, @intCast(cfg.lightning_indexer_dim)));
            var idx_dst = try device.allocPrivate(@intCast(idx_bytes));
            errdefer idx_dst.deinit();
            try blit.copy(idx_src, 0, &idx_dst, 0, idx_bytes);
            snap.total_gpu_bytes += idx_dst.allocated_bytes;
            snap.indexer_k_buf = idx_dst;
            snap.indexer_k_len = q_top;
        }
    }

    return snap;
}

const IngestPhase = enum {
    prefill,
    decode,
};

const Hint8Scratch = struct {
    x_rot: BufferSlice,
    x_i8: BufferSlice,
    x_scales: BufferSlice,
    max_elems: usize,
    max_scale_elems: usize,
};

const Hint8ScratchOffsets = struct {
    x_rot: u64 = 0,
    x_i8: u64 = 0,
    x_scales: u64 = 0,
    max_elems: usize = 0,
    max_scale_elems: usize = 0,
    active: bool = false,

    fn reserve(
        planner: *ArenaPlanner,
        has_hint8: bool,
        max_rows: usize,
        max_dim: usize,
        extra_elems: usize,
    ) RuntimeError!Hint8ScratchOffsets {
        if (!has_hint8) return .{};
        const rows = @max(max_rows, 1);
        const dim = @max(max_dim, int8_kernels.w8a8_hadamard_block_size);
        const padded_rows = std.mem.alignForward(usize, rows, 16);
        const max_elems = @max(rows * dim, extra_elems);
        const i8_elems = @max(padded_rows * dim, extra_elems);
        const blocks_per_row = @max(dim / int8_kernels.w8a8_hadamard_block_size, 1);
        const scale_elems = @max(rows * blocks_per_row, (extra_elems + int8_kernels.w8a8_hadamard_block_size - 1) / int8_kernels.w8a8_hadamard_block_size);
        return .{
            .x_rot = try planner.reserveFloats(@max(max_elems, 1)),
            .x_i8 = try planner.reserveBytes(@max(i8_elems, 1)),
            .x_scales = try planner.reserveFloats(@max(scale_elems, 1)),
            .max_elems = max_elems,
            .max_scale_elems = scale_elems,
            .active = true,
        };
    }

    fn bind(self: Hint8ScratchOffsets, buf: *const Buffer) ?Hint8Scratch {
        if (!self.active) return null;
        return .{
            .x_rot = BufferSlice.at(buf, self.x_rot),
            .x_i8 = BufferSlice.at(buf, self.x_i8),
            .x_scales = BufferSlice.at(buf, self.x_scales),
            .max_elems = self.max_elems,
            .max_scale_elems = self.max_scale_elems,
        };
    }
};

const LinearContext = struct {
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib = null,
    gdn: ?*const GdnKernelLib = null,
    gdn_zero_buf: ?*const Buffer = null,
    precision: WeightPrecision = .f32,
    f16_scratch: ?BufferSlice = null,
    hint8_scratch: ?Hint8Scratch = null,
    gpu_stats: ?*MetalGpuStats = null,

    fn useNaxF16(self: LinearContext, m: usize) bool {
        if (self.precision != .i8_row_f16) return false;
        if (m < Int8KernelLib.nax_f16_min_m) return false;
        if (self.f16_scratch == null) return false;
        const ik = self.int8 orelse return false;
        return ik.hasNaxF16();
    }

    fn hint8ScratchFits(self: LinearContext, m: usize, k: usize, per_channel: bool) ?Hint8Scratch {
        const hs = self.hint8_scratch orelse return null;
        if (k == 0 or (k % int8_kernels.w8a8_hadamard_block_size) != 0) return null;
        const elems = std.math.mul(usize, m, k) catch return null;
        if (elems > hs.max_elems) return null;
        const scale_elems = if (per_channel) m else (elems / int8_kernels.w8a8_hadamard_block_size);
        if (scale_elems > hs.max_scale_elems) return null;
        return hs;
    }

    fn encodeLinear(
        self: LinearContext,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: MetalLinearWeight,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) RuntimeError!void {
        if (m == 0 or n == 0) return;
        switch (w) {
            .f32 => |w_f32| {
                try self.kernels.encodeLinear(enc, x, w_f32, bias, out, m, n, k);
            },
            .i8_row => |w_i8| {
                const ik = self.int8 orelse return error.LibraryLoadFailed;
                if (m == 1) {
                    try ik.encodeMatvecPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, 1, n, k);
                    if (self.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
                } else if (self.useNaxF16(m)) {
                    const x_f16 = self.f16_scratch.?;
                    try ik.encodeCastF32ToF16(enc, x, x_f16, m * k);
                    enc.memoryBarrier();
                    try ik.encodeMatmulNaxPerRowF16(enc, x_f16, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 1;
                } else if (m <= 4) {
                    try ik.encodeMatvecPerRowSmallM(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_matmul_dispatches += 1;
                } else if (m >= Int8KernelLib.nax_min_m and ik.hasNax()) {
                    try ik.encodeMatmulNaxPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 1;
                } else {
                    try ik.encodeMatmulPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_matmul_dispatches += 1;
                }
            },
            .hint8_b256 => |w_h8| {
                const ik = self.int8 orelse return error.LibraryLoadFailed;
                if (self.hint8ScratchFits(m, k, false)) |hs| {
                    const small_m_max = if (ik.hasW8A8Nax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
                    if (m <= small_m_max and ik.hasHint8Decode() and (m == 1 or ik.hasHint8SmallM())) {
                        try ik.encodeRotateHint8B256(enc, x, hs.x_rot, m, k, w_h8.seed);
                        enc.memoryBarrier();
                        try ik.encodeGemvHint8PreRotated(enc, hs.x_rot, w_h8.weights, w_h8.scales, bias, out, m, n, k);
                        enc.memoryBarrier();
                        if (self.gpu_stats) |gs| {
                            if (m == 1) gs.int8_matvec_dispatches += 1 else gs.int8_matmul_dispatches += 1;
                        }
                        return;
                    } else if (m >= 2 and ik.hasW8A8Nax()) {
                        try ik.encodeFwhtQuantizeI8B256(enc, x, hs.x_i8, hs.x_scales, m, k, w_h8.seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, w_h8.weights, w_h8.scales, bias, out, m, n, k);
                        enc.memoryBarrier();
                        if (self.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 1;
                        return;
                    }
                }
                if (m == 1) {
                    try ik.encodeGemvHint8Inline(enc, x, w_h8.weights, w_h8.scales, bias, out, 1, n, k, w_h8.seed);
                    if (self.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
                } else if (ik.hasHint8InlineNax()) {
                    try ik.encodeMatmulI8Hint8Inline(enc, x, w_h8.weights, w_h8.scales, bias, out, m, n, k, w_h8.seed);
                    if (self.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 1;
                } else {
                    try ik.encodeGemvHint8Inline(enc, x, w_h8.weights, w_h8.scales, bias, out, m, n, k, w_h8.seed);
                    if (self.gpu_stats) |gs| gs.int8_matmul_dispatches += 1;
                }
            },
            .hint8_pc => |w_h8| {
                const ik = self.int8 orelse return error.LibraryLoadFailed;
                if (self.hint8ScratchFits(m, k, true)) |hs| {
                    const small_m_max = if (ik.hasW8A8PcNax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
                    if (m <= small_m_max and ik.gemv_hint8_pc_prerotated_f32 != null and (m == 1 or ik.gemv_hint8_pc_prerotated_small_m_f32 != null)) {
                        try ik.encodeRotateHint8B256(enc, x, hs.x_rot, m, k, w_h8.seed);
                        enc.memoryBarrier();
                        try ik.encodeGemvHint8PcPreRotated(enc, hs.x_rot, w_h8.weights, w_h8.scales, bias, out, m, n, k);
                        enc.memoryBarrier();
                        if (self.gpu_stats) |gs| {
                            if (m == 1) gs.int8_matvec_dispatches += 1 else gs.int8_matmul_dispatches += 1;
                        }
                        return;
                    } else if (m >= 2 and ik.hasW8A8PcNax()) {
                        try ik.encodeFwhtQuantizeI8Pc(enc, x, hs.x_i8, hs.x_scales, m, k, w_h8.seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, w_h8.weights, w_h8.scales, bias, out, m, n, k);
                        enc.memoryBarrier();
                        if (self.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 1;
                        return;
                    }
                }
                try ik.encodeLinearHint8Pc(enc, x, w_h8.weights, w_h8.scales, bias, out, m, n, k, w_h8.seed);
                if (self.gpu_stats) |gs| {
                    if (m == 1) {
                        gs.int8_matvec_dispatches += 1;
                    } else if (ik.hasHint8PcInlineNax()) {
                        gs.int8_nax_f32_dispatches += 1;
                    } else {
                        gs.int8_matmul_dispatches += 1;
                    }
                }
            },
        }
    }

    fn encodeConverter(
        self: LinearContext,
        enc: *ComputeEncoder,
        latents: BufferSlice,
        conv: MetalConverterSlices,
        out: BufferSlice,
        num_chunks: usize,
        d_in: usize,
        prefix_len: usize,
        d_out: usize,
    ) RuntimeError!void {
        if (num_chunks == 0) return;
        switch (conv.weight) {
            .f32 => |w_f32| {
                try self.kernels.encodeConverterProj(enc, latents, w_f32, conv.bias, out, num_chunks, d_in, prefix_len, d_out);
            },
            .i8_row, .hint8_b256, .hint8_pc => {
                const expanded = std.math.mul(usize, prefix_len, d_out) catch return error.ShapeOverflow;
                try self.encodeLinear(enc, latents, conv.weight, conv.bias, out, num_chunks, expanded, d_in);
            },
        }
    }
};

fn layerIsAllI8Row(w: MetalTransformerLayerWeights) bool {
    return w.layer_kind == .full_attention and
        w.w_q == .i8_row and w.w_k == .i8_row and w.w_v == .i8_row and
        w.w_o == .i8_row and w.w_gate == .i8_row and w.w_up == .i8_row and w.w_down == .i8_row;
}

fn layerIsAllHint8Pc(w: MetalTransformerLayerWeights) bool {
    return w.layer_kind == .full_attention and
        w.w_q == .hint8_pc and w.w_k == .hint8_pc and w.w_v == .hint8_pc and
        w.w_o == .hint8_pc and w.w_gate == .hint8_pc and w.w_up == .hint8_pc and w.w_down == .hint8_pc and
        w.w_q.hint8_pc.seed == w.w_k.hint8_pc.seed and w.w_q.hint8_pc.seed == w.w_v.hint8_pc.seed and
        w.w_gate.hint8_pc.seed == w.w_up.hint8_pc.seed;
}

fn layerIsAllHint8B256(w: MetalTransformerLayerWeights) bool {
    return w.layer_kind == .full_attention and
        w.w_q == .hint8_b256 and w.w_k == .hint8_b256 and w.w_v == .hint8_b256 and
        w.w_o == .hint8_b256 and w.w_gate == .hint8_b256 and w.w_up == .hint8_b256 and w.w_down == .hint8_b256 and
        w.w_q.hint8_b256.seed == w.w_k.hint8_b256.seed and w.w_q.hint8_b256.seed == w.w_v.hint8_b256.seed and
        w.w_gate.hint8_b256.seed == w.w_up.hint8_b256.seed;
}

/// Executes one Gated DeltaNet (`linear_attention`) layer over `seq_len` rows `[seq_len, d_model]`.
/// When `state_opt` is `null`, runs stateless starting from zeroed scratch state (`tmp_conv`/`tmp_ssm`).
fn encodeGdnLayer(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    weights: MetalTransformerLayerWeights,
    normed: BufferSlice,
    qkv_buf: BufferSlice,
    qkv_conv: BufferSlice,
    z_buf: BufferSlice,
    a_buf: BufferSlice,
    b_buf: BufferSlice,
    gdn_out: BufferSlice,
    sub_out: BufferSlice,
    mid: BufferSlice,
    ffn_gate: BufferSlice,
    ffn_up: BufferSlice,
    tmp_conv: BufferSlice,
    tmp_ssm: BufferSlice,
    state_opt: ?MetalGdnLayerStateSlices,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
) RuntimeError!void {
    if (seq_len == 0) return;
    const kernels = lin.kernels;
    const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
    const gdn_w = weights.gdn orelse return error.InvalidInputShape;

    const d = cfg.d_model;
    const ff = cfg.d_ff;
    const conv_dim = cfg.gdnConvDim();
    const val_dim = cfg.gdnValueDim();
    const hk = cfg.linear_num_key_heads;
    const hv = cfg.linear_num_value_heads;
    const d_k = cfg.linear_key_head_dim;
    const d_v = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;

    // 1. Attention RMSNorm
    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, normed, seq_len, d, cfg.norm_eps);
    enc.memoryBarrier();

    // 2. Linear projections: in_proj_qkv, in_proj_z, in_proj_a, in_proj_b
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_qkv, null, qkv_buf, seq_len, conv_dim, d);
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_z, null, z_buf, seq_len, val_dim, d);
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_a, null, a_buf, seq_len, hv, d);
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_b, null, b_buf, seq_len, hv, d);
    enc.memoryBarrier();

    // 3. Select persistent or fresh-zero stateless GDN state
    var conv_state = tmp_conv;
    var ssm_state = tmp_ssm;
    if (state_opt) |st| {
        conv_state = st.conv_state;
        ssm_state = st.ssm_state;
    } else {
        const zero_buf = lin.gdn_zero_buf orelse return error.LibraryLoadFailed;
        try encodeZeroFloats(kernels, enc, zero_buf, tmp_conv, conv_dim * ck);
        try encodeZeroFloats(kernels, enc, zero_buf, tmp_ssm, hv * d_k * d_v);
    }

    // 4. Causal depthwise conv1d + SiLU -> Gated DeltaNet recurrence + gated RMSNorm
    if (seq_len == 1) {
        try gdn_lib.encodeGdnConvStep(enc, qkv_buf, gdn_w.conv1d_weight, conv_state, qkv_conv, conv_dim, ck);
        enc.memoryBarrier();
        try gdn_lib.encodeGdnStep(
            enc,
            qkv_conv,
            z_buf,
            a_buf,
            b_buf,
            gdn_w.a_log,
            gdn_w.dt_bias,
            gdn_w.norm_weight,
            ssm_state,
            gdn_out,
            hk,
            hv,
            d_k,
            d_v,
            cfg.norm_eps,
        );
    } else {
        try gdn_lib.encodeGdnConvPrefill(enc, qkv_buf, gdn_w.conv1d_weight, conv_state, qkv_conv, seq_len, conv_dim, ck);
        enc.memoryBarrier();
        const use_wy = (seq_len >= 32 and d_k == 128 and d_v == 128);
        try gdn_lib.encodeGdnPrefill(
            enc,
            qkv_conv,
            z_buf,
            a_buf,
            b_buf,
            gdn_w.a_log,
            gdn_w.dt_bias,
            gdn_w.norm_weight,
            ssm_state,
            gdn_out,
            seq_len,
            hk,
            hv,
            d_k,
            d_v,
            cfg.norm_eps,
            use_wy,
        );
    }
    enc.memoryBarrier();

    // 5. Output projection + residual + FFN RMSNorm + SwiGLU FFN + residual
    try lin.encodeLinear(enc, gdn_out, gdn_w.out_proj, null, sub_out, seq_len, d, val_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAddRmsNorm(enc, input, sub_out, weights.ffn_norm, mid, normed, seq_len, d, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, normed, weights.w_gate, null, ffn_gate, seq_len, ff, d);
    try lin.encodeLinear(enc, normed, weights.w_up, null, ffn_up, seq_len, ff, d);
    enc.memoryBarrier();

    try kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, seq_len * ff);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, ffn_gate, weights.w_down, null, sub_out, seq_len, d, ff);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, mid, sub_out, out, seq_len * d);
    enc.memoryBarrier();
}

/// Executes one stateless batched-chunk GDN layer over `num_chunks` independent chunks of `chunk_len`
/// rows (`total_rows = num_chunks * chunk_len`): projections and SwiGLU FFN are batched across all
/// `total_rows`, while conv1d + GDN recurrence resets to zero at the start of every chunk `k`.
fn encodeGdnChunkedStatelessLayer(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    weights: MetalTransformerLayerWeights,
    normed: BufferSlice,
    qkv_buf: BufferSlice,
    qkv_conv: BufferSlice,
    z_buf: BufferSlice,
    a_buf: BufferSlice,
    b_buf: BufferSlice,
    gdn_out: BufferSlice,
    sub_out: BufferSlice,
    mid: BufferSlice,
    ffn_gate: BufferSlice,
    ffn_up: BufferSlice,
    tmp_conv: BufferSlice,
    tmp_ssm: BufferSlice,
    input: BufferSlice,
    out: BufferSlice,
    num_chunks: usize,
    chunk_len: usize,
) RuntimeError!void {
    const total_rows = num_chunks * chunk_len;
    if (total_rows == 0) return;
    const kernels = lin.kernels;
    const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
    const zero_buf = lin.gdn_zero_buf orelse return error.LibraryLoadFailed;
    const gdn_w = weights.gdn orelse return error.InvalidInputShape;

    const d = cfg.d_model;
    const ff = cfg.d_ff;
    const conv_dim = cfg.gdnConvDim();
    const val_dim = cfg.gdnValueDim();
    const hk = cfg.linear_num_key_heads;
    const hv = cfg.linear_num_value_heads;
    const d_k = cfg.linear_key_head_dim;
    const d_v = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const conv_state_elems = conv_dim * ck;
    const ssm_state_elems = hv * d_k * d_v;

    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, normed, total_rows, d, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, normed, gdn_w.in_proj_qkv, null, qkv_buf, total_rows, conv_dim, d);
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_z, null, z_buf, total_rows, val_dim, d);
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_a, null, a_buf, total_rows, hv, d);
    try lin.encodeLinear(enc, normed, gdn_w.in_proj_b, null, b_buf, total_rows, hv, d);
    enc.memoryBarrier();

    const use_wy = (chunk_len >= 32 and d_k == 128 and d_v == 128);
    for (0..num_chunks) |ci| {
        const row0 = ci * chunk_len;
        const qkv_off = @as(u64, @intCast(row0 * conv_dim)) * @sizeOf(f32);
        const val_off = @as(u64, @intCast(row0 * val_dim)) * @sizeOf(f32);
        const ab_off = @as(u64, @intCast(row0 * hv)) * @sizeOf(f32);

        try encodeZeroFloats(kernels, enc, zero_buf, tmp_conv, conv_state_elems);
        try encodeZeroFloats(kernels, enc, zero_buf, tmp_ssm, ssm_state_elems);

        const qkv_in_c = BufferSlice.at(qkv_buf.buffer, qkv_buf.offset + qkv_off);
        const qkv_conv_c = BufferSlice.at(qkv_conv.buffer, qkv_conv.offset + qkv_off);
        const z_c = BufferSlice.at(z_buf.buffer, z_buf.offset + val_off);
        const a_c = BufferSlice.at(a_buf.buffer, a_buf.offset + ab_off);
        const b_c = BufferSlice.at(b_buf.buffer, b_buf.offset + ab_off);
        const out_c = BufferSlice.at(gdn_out.buffer, gdn_out.offset + val_off);

        if (chunk_len == 1) {
            try gdn_lib.encodeGdnConvStep(enc, qkv_in_c, gdn_w.conv1d_weight, tmp_conv, qkv_conv_c, conv_dim, ck);
            enc.memoryBarrier();
            try gdn_lib.encodeGdnStep(enc, qkv_conv_c, z_c, a_c, b_c, gdn_w.a_log, gdn_w.dt_bias, gdn_w.norm_weight, tmp_ssm, out_c, hk, hv, d_k, d_v, cfg.norm_eps);
        } else {
            try gdn_lib.encodeGdnConvPrefill(enc, qkv_in_c, gdn_w.conv1d_weight, tmp_conv, qkv_conv_c, chunk_len, conv_dim, ck);
            enc.memoryBarrier();
            try gdn_lib.encodeGdnPrefill(enc, qkv_conv_c, z_c, a_c, b_c, gdn_w.a_log, gdn_w.dt_bias, gdn_w.norm_weight, tmp_ssm, out_c, chunk_len, hk, hv, d_k, d_v, cfg.norm_eps, use_wy);
        }
        enc.memoryBarrier();
    }

    try lin.encodeLinear(enc, gdn_out, gdn_w.out_proj, null, sub_out, total_rows, d, val_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAddRmsNorm(enc, input, sub_out, weights.ffn_norm, mid, normed, total_rows, d, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, normed, weights.w_gate, null, ffn_gate, total_rows, ff, d);
    try lin.encodeLinear(enc, normed, weights.w_up, null, ffn_up, total_rows, ff, d);
    enc.memoryBarrier();

    try kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, total_rows * ff);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, ffn_gate, weights.w_down, null, sub_out, total_rows, d, ff);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, mid, sub_out, out, total_rows * d);
    enc.memoryBarrier();
}

fn encodeCopyFloats(
    kernels: *const PhotonKernelLib,
    enc: *ComputeEncoder,
    src: BufferSlice,
    dst: BufferSlice,
    rows: usize,
    dim: usize,
) RuntimeError!void {
    if (rows == 0 or dim == 0) return;
    try kernels.encodeChunkConcat(enc, src, dst, 1, rows, dim, 0);
    enc.memoryBarrier();
}

fn encodeChunker(
    lin: LinearContext,
    enc: *ComputeEncoder,
    chunker: MetalChunkerSlices,
    input: BufferSlice,
    scratch_normed: BufferSlice,
    out: BufferSlice,
    num_chunks: usize,
    chunk_size: usize,
    d_in: usize,
    d_out: usize,
    norm_eps: f32,
) RuntimeError!void {
    if (num_chunks == 0) return;
    const flat_in = std.math.mul(usize, chunk_size, d_in) catch return error.ShapeOverflow;
    switch (chunker) {
        .concat => {
            std.debug.assert(flat_in == d_out);
            try lin.kernels.encodeChunkConcat(enc, input, out, num_chunks, chunk_size, d_in, 0);
        },
        .rmsnorm_linear => |w| {
            try lin.kernels.encodeRmsNorm(enc, input, w.norm_weight, scratch_normed, num_chunks, flat_in, norm_eps);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, scratch_normed, w.proj_weight, w.proj_bias, out, num_chunks, d_out, flat_in);
        },
        .pos_linear => |w| {
            try lin.kernels.encodeAddRowBroadcast(enc, input, w.pos_emb, scratch_normed, num_chunks, flat_in);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, scratch_normed, w.proj_weight, w.proj_bias, out, num_chunks, d_out, flat_in);
        },
        .linear => |w| {
            try lin.encodeLinear(enc, input, w.proj_weight, w.proj_bias, out, num_chunks, d_out, flat_in);
        },
    }
    enc.memoryBarrier();
}

fn encodeHint8LayerQkv(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    has_attn_output_gate: bool,
    q_gate_slice: ?BufferSlice,
    input: BufferSlice,
    seq_len: usize,
) RuntimeError!bool {
    const ik = lin.int8 orelse return false;
    const is_pc = layerIsAllHint8Pc(weights);
    const is_b256 = !is_pc and layerIsAllHint8B256(weights);
    if (!is_pc and !is_b256) return false;

    const hs = lin.hint8ScratchFits(seq_len, cfg.d_model, is_pc) orelse return false;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = if (has_attn_output_gate) 2 * q_dim else q_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const q_dst = if (has_attn_output_gate) q_gate_slice.? else scratch.q;

    if (is_pc) {
        const seed = weights.w_q.hint8_pc.seed;
        const small_m_max = if (ik.hasW8A8PcNax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
        if (seq_len <= small_m_max and ik.rmsnorm_rotate_hint8_b256_f32 != null and
            ik.gemv_hint8_pc_prerotated_f32 != null and (seq_len == 1 or ik.gemv_hint8_pc_prerotated_small_m_f32 != null))
        {
            try ik.encodeRmsNormRotateHint8B256(enc, input, weights.attn_norm, hs.x_rot, seq_len, cfg.d_model, cfg.norm_eps, seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotated(enc, hs.x_rot, weights.w_q.hint8_pc.weights, weights.w_q.hint8_pc.scales, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
            try ik.encodeGemvHint8PcPreRotated(enc, hs.x_rot, weights.w_k.hint8_pc.weights, weights.w_k.hint8_pc.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
            try ik.encodeGemvHint8PcPreRotated(enc, hs.x_rot, weights.w_v.hint8_pc.weights, weights.w_v.hint8_pc.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
            if (lin.gpu_stats) |gs| {
                if (seq_len == 1) gs.int8_matvec_dispatches += 3 else gs.int8_matmul_dispatches += 3;
            }
            return true;
        }
        if (seq_len >= 2 and ik.hasW8A8PcNax() and ik.rmsnorm_fwht_quantize_i8_pc_f32 != null) {
            try ik.encodeRmsNormFwhtQuantizeI8Pc(enc, input, weights.attn_norm, hs.x_i8, hs.x_scales, seq_len, cfg.d_model, cfg.norm_eps, seed);
            enc.memoryBarrier();
            try ik.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, weights.w_q.hint8_pc.weights, weights.w_q.hint8_pc.scales, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
            try ik.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, weights.w_k.hint8_pc.weights, weights.w_k.hint8_pc.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
            try ik.encodeMatmulI8W8A8Pc(enc, hs.x_i8, hs.x_scales, weights.w_v.hint8_pc.weights, weights.w_v.hint8_pc.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
            if (lin.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 3;
            return true;
        }
    } else {
        const seed = weights.w_q.hint8_b256.seed;
        const small_m_max = if (ik.hasW8A8Nax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
        if (seq_len <= small_m_max and ik.rmsnorm_rotate_hint8_b256_f32 != null and
            ik.hasHint8Decode() and (seq_len == 1 or ik.hasHint8SmallM()))
        {
            try ik.encodeRmsNormRotateHint8B256(enc, input, weights.attn_norm, hs.x_rot, seq_len, cfg.d_model, cfg.norm_eps, seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PreRotated(enc, hs.x_rot, weights.w_q.hint8_b256.weights, weights.w_q.hint8_b256.scales, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
            try ik.encodeGemvHint8PreRotated(enc, hs.x_rot, weights.w_k.hint8_b256.weights, weights.w_k.hint8_b256.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
            try ik.encodeGemvHint8PreRotated(enc, hs.x_rot, weights.w_v.hint8_b256.weights, weights.w_v.hint8_b256.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
            if (lin.gpu_stats) |gs| {
                if (seq_len == 1) gs.int8_matvec_dispatches += 3 else gs.int8_matmul_dispatches += 3;
            }
            return true;
        }
        if (seq_len >= 2 and ik.hasW8A8Nax() and ik.rmsnorm_fwht_quantize_i8_b256_f32 != null) {
            try ik.encodeRmsNormFwhtQuantizeI8B256(enc, input, weights.attn_norm, hs.x_i8, hs.x_scales, seq_len, cfg.d_model, cfg.norm_eps, seed);
            enc.memoryBarrier();
            try ik.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, weights.w_q.hint8_b256.weights, weights.w_q.hint8_b256.scales, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
            try ik.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, weights.w_k.hint8_b256.weights, weights.w_k.hint8_b256.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
            try ik.encodeMatmulI8W8A8HadamardB256(enc, hs.x_i8, hs.x_scales, weights.w_v.hint8_b256.weights, weights.w_v.hint8_b256.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
            if (lin.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 3;
            return true;
        }
    }
    return false;
}

fn encodeHint8LayerTail(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
) RuntimeError!bool {
    const ik = lin.int8 orelse return false;
    const is_pc = layerIsAllHint8Pc(weights);
    const is_b256 = !is_pc and layerIsAllHint8B256(weights);
    if (!is_pc and !is_b256) return false;

    const q_dim = cfg.n_heads * cfg.head_dim;
    const hs_o = lin.hint8ScratchFits(seq_len, q_dim, is_pc) orelse return false;
    const hs_d = lin.hint8ScratchFits(seq_len, cfg.d_model, is_pc) orelse return false;
    const hs_ff = lin.hint8ScratchFits(seq_len, cfg.d_ff, is_pc) orelse return false;
    const kernels = lin.kernels;

    if (is_pc) {
        const small_m_max = if (ik.hasW8A8PcNax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
        if (seq_len <= small_m_max and ik.rmsnorm_rotate_hint8_b256_f32 != null and
            ik.gemv_hint8_pc_prerotated_add_residual_f32 != null and
            ik.gemv_hint8_pc_prerotated_swiglu_f32 != null and
            (seq_len == 1 or (ik.gemv_hint8_pc_prerotated_add_residual_small_m_f32 != null and
                ik.gemv_hint8_pc_prerotated_swiglu_small_m_f32 != null)))
        {
            try ik.encodeRotateHint8B256(enc, scratch.attn_ctx, hs_o.x_rot, seq_len, q_dim, weights.w_o.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, hs_o.x_rot, weights.w_o.hint8_pc.weights, weights.w_o.hint8_pc.scales, null, input, scratch.mid, seq_len, cfg.d_model, q_dim);
            enc.memoryBarrier();
            try ik.encodeRmsNormRotateHint8B256(enc, scratch.mid, weights.ffn_norm, hs_d.x_rot, seq_len, cfg.d_model, cfg.norm_eps, weights.w_gate.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotatedSwiGlu(enc, hs_d.x_rot, weights.w_gate.hint8_pc.weights, weights.w_gate.hint8_pc.scales, weights.w_up.hint8_pc.weights, weights.w_up.hint8_pc.scales, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
            enc.memoryBarrier();
            try ik.encodeRotateHint8B256(enc, scratch.ffn_gate, hs_ff.x_rot, seq_len, cfg.d_ff, weights.w_down.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, hs_ff.x_rot, weights.w_down.hint8_pc.weights, weights.w_down.hint8_pc.scales, null, scratch.mid, out, seq_len, cfg.d_model, cfg.d_ff);
            enc.memoryBarrier();
            if (lin.gpu_stats) |gs| {
                if (seq_len == 1) gs.int8_matvec_dispatches += 3 else gs.int8_matmul_dispatches += 3;
            }
            return true;
        }
        if (seq_len >= 2 and ik.hasW8A8PcNax() and
            ik.residual_add_rmsnorm_fwht_i8_pc_f32 != null and
            ik.silu_mul_fwht_i8_pc_f32 != null)
        {
            try ik.encodeFwhtQuantizeI8Pc(enc, scratch.attn_ctx, hs_o.x_i8, hs_o.x_scales, seq_len, q_dim, weights.w_o.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeMatmulI8W8A8Pc(enc, hs_o.x_i8, hs_o.x_scales, weights.w_o.hint8_pc.weights, weights.w_o.hint8_pc.scales, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
            enc.memoryBarrier();
            try ik.encodeResidualAddRmsNormFwhtI8Pc(enc, input, scratch.sub_out, weights.ffn_norm, scratch.mid, hs_d.x_i8, hs_d.x_scales, seq_len, cfg.d_model, cfg.norm_eps, weights.w_gate.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeMatmulI8W8A8Pc(enc, hs_d.x_i8, hs_d.x_scales, weights.w_gate.hint8_pc.weights, weights.w_gate.hint8_pc.scales, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
            try ik.encodeMatmulI8W8A8Pc(enc, hs_d.x_i8, hs_d.x_scales, weights.w_up.hint8_pc.weights, weights.w_up.hint8_pc.scales, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
            enc.memoryBarrier();
            try ik.encodeSiluMulFwhtI8Pc(enc, scratch.ffn_gate, scratch.ffn_up, hs_ff.x_i8, hs_ff.x_scales, seq_len, cfg.d_ff, weights.w_down.hint8_pc.seed);
            enc.memoryBarrier();
            if (seq_len < 48 and ik.hasW8A8PcNarrowAddResidual()) {
                try ik.encodeMatmulI8W8A8PcNarrowAddResidual(enc, hs_ff.x_i8, hs_ff.x_scales, weights.w_down.hint8_pc.weights, weights.w_down.hint8_pc.scales, null, scratch.mid, out, seq_len, cfg.d_model, cfg.d_ff);
                enc.memoryBarrier();
            } else {
                try ik.encodeMatmulI8W8A8Pc(enc, hs_ff.x_i8, hs_ff.x_scales, weights.w_down.hint8_pc.weights, weights.w_down.hint8_pc.scales, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
                enc.memoryBarrier();
                try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
                enc.memoryBarrier();
            }
            if (lin.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 4;
            return true;
        }
    } else {
        const small_m_max = if (ik.hasW8A8Nax()) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
        if (seq_len <= small_m_max and ik.rmsnorm_rotate_hint8_b256_f32 != null and
            ik.hasHint8Decode() and (seq_len == 1 or ik.hasHint8SmallM()))
        {
            try ik.encodeRotateHint8B256(enc, scratch.attn_ctx, hs_o.x_rot, seq_len, q_dim, weights.w_o.hint8_b256.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PreRotatedAddResidual(enc, hs_o.x_rot, weights.w_o.hint8_b256.weights, weights.w_o.hint8_b256.scales, null, input, scratch.mid, seq_len, cfg.d_model, q_dim);
            enc.memoryBarrier();
            try ik.encodeRmsNormRotateHint8B256(enc, scratch.mid, weights.ffn_norm, hs_d.x_rot, seq_len, cfg.d_model, cfg.norm_eps, weights.w_gate.hint8_b256.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PreRotatedSwiGlu(enc, hs_d.x_rot, weights.w_gate.hint8_b256.weights, weights.w_gate.hint8_b256.scales, weights.w_up.hint8_b256.weights, weights.w_up.hint8_b256.scales, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
            enc.memoryBarrier();
            try ik.encodeRotateHint8B256(enc, scratch.ffn_gate, hs_ff.x_rot, seq_len, cfg.d_ff, weights.w_down.hint8_b256.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PreRotatedAddResidual(enc, hs_ff.x_rot, weights.w_down.hint8_b256.weights, weights.w_down.hint8_b256.scales, null, scratch.mid, out, seq_len, cfg.d_model, cfg.d_ff);
            enc.memoryBarrier();
            if (lin.gpu_stats) |gs| {
                if (seq_len == 1) gs.int8_matvec_dispatches += 3 else gs.int8_matmul_dispatches += 3;
            }
            return true;
        }
        if (seq_len >= 2 and ik.hasW8A8Nax() and
            ik.residual_add_rmsnorm_fwht_i8_b256_f32 != null and
            ik.silu_mul_fwht_i8_b256_f32 != null)
        {
            try ik.encodeFwhtQuantizeI8B256(enc, scratch.attn_ctx, hs_o.x_i8, hs_o.x_scales, seq_len, q_dim, weights.w_o.hint8_b256.seed);
            enc.memoryBarrier();
            try ik.encodeMatmulI8W8A8HadamardB256(enc, hs_o.x_i8, hs_o.x_scales, weights.w_o.hint8_b256.weights, weights.w_o.hint8_b256.scales, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
            enc.memoryBarrier();
            try ik.encodeResidualAddRmsNormFwhtI8B256(enc, input, scratch.sub_out, weights.ffn_norm, scratch.mid, hs_d.x_i8, hs_d.x_scales, seq_len, cfg.d_model, cfg.norm_eps, weights.w_gate.hint8_b256.seed);
            enc.memoryBarrier();
            try ik.encodeMatmulI8W8A8HadamardB256(enc, hs_d.x_i8, hs_d.x_scales, weights.w_gate.hint8_b256.weights, weights.w_gate.hint8_b256.scales, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
            try ik.encodeMatmulI8W8A8HadamardB256(enc, hs_d.x_i8, hs_d.x_scales, weights.w_up.hint8_b256.weights, weights.w_up.hint8_b256.scales, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
            enc.memoryBarrier();
            try ik.encodeSiluMulFwhtI8B256(enc, scratch.ffn_gate, scratch.ffn_up, hs_ff.x_i8, hs_ff.x_scales, seq_len, cfg.d_ff, weights.w_down.hint8_b256.seed);
            enc.memoryBarrier();
            if (seq_len < 64 and ik.hasW8A8NarrowAddResidual()) {
                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(enc, hs_ff.x_i8, hs_ff.x_scales, weights.w_down.hint8_b256.weights, weights.w_down.hint8_b256.scales, null, scratch.mid, out, seq_len, cfg.d_model, cfg.d_ff);
                enc.memoryBarrier();
            } else {
                try ik.encodeMatmulI8W8A8HadamardB256(enc, hs_ff.x_i8, hs_ff.x_scales, weights.w_down.hint8_b256.weights, weights.w_down.hint8_b256.scales, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
                enc.memoryBarrier();
                try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
                enc.memoryBarrier();
            }
            if (lin.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 4;
            return true;
        }
    }
    return false;
}

fn encodeTransformerLayerQuantized(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    has_attn_output_gate: bool,
    q_gate_slice: ?BufferSlice,
    attn_gate_slice: ?BufferSlice,
    kv_cache: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    pos_offset: usize,
    cache_offset: usize,
) RuntimeError!void {
    if (seq_len == 0) return;
    const kernels = lin.kernels;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = if (has_attn_output_gate) 2 * q_dim else q_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const kv_len = std.math.add(usize, cache_offset, seq_len) catch return error.InvalidTransferRange;
    if (kv_len > kv_cache.max_seq) return error.InvalidTransferRange;

    const all_i8_row = !has_attn_output_gate and layerIsAllI8Row(weights) and lin.int8 != null;
    const use_nax_f16 = all_i8_row and lin.useNaxF16(seq_len);

    // 1-4. Attention RMSNorm + Q (or interleaved [Q, Gate]), K, V projections
    if (seq_len == 1 and all_i8_row) {
        const ik = lin.int8.?;
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, 1, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        try ik.encodeMatvecQkvWithBias(
            enc,
            scratch.normed,
            weights.w_q.i8_row.weights,
            weights.w_q.i8_row.scales,
            weights.w_k.i8_row.weights,
            weights.w_k.i8_row.scales,
            weights.w_v.i8_row.weights,
            weights.w_v.i8_row.scales,
            weights.q_bias,
            weights.k_bias,
            weights.v_bias,
            scratch.q,
            scratch.k,
            scratch.v,
            1,
            q_dim,
            kv_dim,
            cfg.d_model,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
    } else if (use_nax_f16) {
        const ik = lin.int8.?;
        const x_f16 = lin.f16_scratch.?;
        try kernels.encodeRmsNormToF16(enc, input, weights.attn_norm, x_f16, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_q.i8_row.weights, weights.w_q.i8_row.scales, weights.q_bias, scratch.q, seq_len, q_dim, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_k.i8_row.weights, weights.w_k.i8_row.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_v.i8_row.weights, weights.w_v.i8_row.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 3;
    } else if (try encodeHint8LayerQkv(lin, enc, cfg, weights, scratch, has_attn_output_gate, q_gate_slice, input, seq_len)) {
        // Fused RMSNorm+FWHT + shared Q/K/V complete
    } else {
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        const q_dst = if (has_attn_output_gate) q_gate_slice.? else scratch.q;
        try lin.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
    }
    enc.memoryBarrier();

    if (has_attn_output_gate) {
        const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
        try gdn_lib.encodeSplitQGate(enc, q_gate_slice.?, scratch.q, attn_gate_slice.?, seq_len, cfg.n_heads, cfg.head_dim);
        enc.memoryBarrier();
    }

    if (weights.q_norm != null or weights.k_norm != null) {
        if (weights.q_norm) |qn| try kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, seq_len * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
        if (weights.k_norm) |kn| try kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, seq_len * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
        enc.memoryBarrier();
    }

    // 5-7. Fused Q/K partial RoPE + GPU-side KV cache append + Causal multi-head / GQA SDPA
    const splitk_splits: usize = if (seq_len == 1)
        if (scratch.splitk) |sk| PhotonKernelLib.splitKNumSplits(@min(kv_len, cache_offset + 1), cfg.n_heads, sk.max_splits) else 1
    else
        1;

    const rope_stride: f32 = if (!cfg.use_rope)
        0.0
    else if (cfg.rope_scaling.kind == .nyquist_stride)
        cfg.rope_scaling.factor
    else
        1.0;

    if (kv_cache.precision == .i8) {
        const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
        const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
        try kernels.encodeRopeQkKvAppendI8Partial(
            enc,
            scratch.q,
            scratch.k,
            scratch.v,
            kv_cache.k_cache,
            kv_cache.v_cache,
            ks,
            vs,
            seq_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            pos_offset,
            cache_offset,
            kv_cache.max_seq,
            cfg.rope_theta,
            rope_stride,
        );
        enc.memoryBarrier();

        if (splitk_splits > 1) {
            try kernels.encodeCausalSdpaSplitKKvI8(
                enc,
                scratch.q,
                kv_cache.k_cache,
                kv_cache.v_cache,
                ks,
                vs,
                scratch.splitk.?,
                scratch.attn_ctx,
                kv_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cache_offset,
                splitk_splits,
            );
            if (lin.gpu_stats) |gs| gs.splitk_sdpa_dispatches += 1;
        } else {
            try kernels.encodeCausalSdpaKvI8(
                enc,
                scratch.q,
                kv_cache.k_cache,
                kv_cache.v_cache,
                ks,
                vs,
                scratch.attn_ctx,
                seq_len,
                kv_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cache_offset,
            );
        }
        enc.memoryBarrier();
    } else {
        try kernels.encodeRopeQkKvAppendPartial(
            enc,
            scratch.q,
            scratch.k,
            scratch.v,
            kv_cache.k_cache,
            kv_cache.v_cache,
            seq_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            pos_offset,
            cache_offset,
            kv_cache.max_seq,
            cfg.rope_theta,
            rope_stride,
        );
        enc.memoryBarrier();

        // 8. Causal multi-head / GQA SDPA (`q_pos_offset = cache_offset` so RoPE `pos_offset` may differ for chunk-k prefixes)
        if (splitk_splits > 1) {
            try kernels.encodeCausalSdpaSplitK(
                enc,
                scratch.q,
                kv_cache.k_cache,
                kv_cache.v_cache,
                scratch.splitk.?,
                scratch.attn_ctx,
                kv_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cache_offset,
                splitk_splits,
            );
            if (lin.gpu_stats) |gs| gs.splitk_sdpa_dispatches += 1;
        } else {
            try kernels.encodeCausalSdpa(
                enc,
                scratch.q,
                kv_cache.k_cache,
                kv_cache.v_cache,
                scratch.attn_ctx,
                seq_len,
                kv_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cache_offset,
            );
        }
        enc.memoryBarrier();
    }

    if (has_attn_output_gate) {
        const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
        try gdn_lib.encodeAttnOutputGate(enc, scratch.attn_ctx, attn_gate_slice.?, seq_len * q_dim);
        enc.memoryBarrier();
    }

    // 9-16. W_o + residual + FFN RMSNorm + SwiGLU + W_down + residual
    if (seq_len == 1 and all_i8_row) {
        const ik = lin.int8.?;
        try ik.encodeMatvecPerRowAddResidual(
            enc,
            scratch.attn_ctx,
            weights.w_o.i8_row.weights,
            weights.w_o.i8_row.scales,
            null,
            input,
            scratch.mid,
            1,
            cfg.d_model,
            q_dim,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
        enc.memoryBarrier();

        try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, 1, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try ik.encodeMatvecSwiGlu(
            enc,
            scratch.normed,
            weights.w_gate.i8_row.weights,
            weights.w_gate.i8_row.scales,
            weights.w_up.i8_row.weights,
            weights.w_up.i8_row.scales,
            scratch.ffn_gate,
            1,
            cfg.d_ff,
            cfg.d_model,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
        enc.memoryBarrier();

        try ik.encodeMatvecPerRowAddResidual(
            enc,
            scratch.ffn_gate,
            weights.w_down.i8_row.weights,
            weights.w_down.i8_row.scales,
            null,
            scratch.mid,
            out,
            1,
            cfg.d_model,
            cfg.d_ff,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
        enc.memoryBarrier();
    } else if (use_nax_f16) {
        const ik = lin.int8.?;
        const x_f16 = lin.f16_scratch.?;
        try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();

        try kernels.encodeResidualAddRmsNormToF16(enc, input, scratch.sub_out, weights.ffn_norm, scratch.mid, x_f16, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_gate.i8_row.weights, weights.w_gate.i8_row.scales, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_up.i8_row.weights, weights.w_up.i8_row.scales, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 2;
        enc.memoryBarrier();

        try kernels.encodeSiluMulToF16(enc, scratch.ffn_gate, scratch.ffn_up, x_f16, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_down.i8_row.weights, weights.w_down.i8_row.scales, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 1;
        enc.memoryBarrier();

        try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
        enc.memoryBarrier();
    } else if (try encodeHint8LayerTail(lin, enc, cfg, weights, scratch, input, out, seq_len)) {
        // Fused HINT8 W_o + Residual+RMSNorm+FWHT + SwiGLU + W_down + Residual complete
    } else {
        try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();

        try kernels.encodeResidualAddRmsNorm(enc, input, scratch.sub_out, weights.ffn_norm, scratch.mid, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try lin.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();

        try kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        try lin.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        enc.memoryBarrier();

        try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
        enc.memoryBarrier();
    }
}

fn encodeTransformerStackWithRope(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: *MetalKvCache,
    gdn_state: ?*MetalGdnStackState,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    nope_mask: u64,
    rope_scaling: photon.RopeScaling,
) RuntimeError!void {
    return encodeTransformerStackAtPosWithRope(
        lin,
        enc,
        cfg,
        stack,
        scratch_layout,
        scratch_buf,
        kv_cache,
        gdn_state,
        input,
        out,
        seq_len,
        kv_cache.len,
        nope_mask,
        rope_scaling,
    );
}

fn encodeTransformerStackAtPosWithRope(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: *MetalKvCache,
    gdn_state: ?*MetalGdnStackState,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    rope_pos_offset: usize,
    nope_mask: u64,
    rope_scaling: photon.RopeScaling,
) RuntimeError!void {
    if (seq_len == 0) return;
    const cache_offset = kv_cache.len;
    const new_len = std.math.add(usize, cache_offset, seq_len) catch return error.KvCacheOverflow;
    if (new_len > kv_cache.capacity) return error.KvCacheOverflow;

    if (gdn_state) |gs| {
        if (gs.gdn_layer_count > 0) {
            const zbuf = lin.gdn_zero_buf orelse return error.LibraryLoadFailed;
            try gs.encodeZeroIfNeeded(lin.kernels, enc, zbuf);
        }
    }

    const stack_layers = stack.layers.len;
    const scratch = scratch_layout.layerScratch(scratch_buf);
    const h_a = scratch_layout.hA(scratch_buf);
    const h_b = scratch_layout.hB(scratch_buf);
    const rotary_dim = cfg.rotaryDim();
    const q_gate_slice: ?BufferSlice = if (scratch_layout.has_attn_output_gate)
        BufferSlice.at(scratch_buf, scratch_layout.q_gate)
    else
        null;
    const attn_gate_slice: ?BufferSlice = if (scratch_layout.has_attn_output_gate)
        BufferSlice.at(scratch_buf, scratch_layout.attn_gate)
    else
        null;

    for (0..stack_layers) |layer_idx| {
        const lw = stack.layerWeights(layer_idx);
        const layer_in = if (layer_idx == 0)
            input
        else if (layer_idx % 2 == 1)
            h_a
        else
            h_b;
        const layer_out = if (layer_idx % 2 == 0) h_a else h_b;

        if (lw.layer_kind == .linear_attention) {
            const st_opt: ?MetalGdnLayerStateSlices = if (gdn_state) |gs|
                try gs.layerState(layer_idx)
            else
                null;
            try encodeGdnLayer(
                lin,
                enc,
                cfg,
                lw,
                scratch.normed,
                BufferSlice.at(scratch_buf, scratch_layout.gdn_qkv),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_qkv_conv),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_z),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_a),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_b),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_out),
                scratch.sub_out,
                scratch.mid,
                scratch.ffn_gate,
                scratch.ffn_up,
                BufferSlice.at(scratch_buf, scratch_layout.gdn_tmp_conv),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_tmp_ssm),
                st_opt,
                layer_in,
                layer_out,
                seq_len,
            );
            continue;
        }

        const use_rope = if (layer_idx < 64) ((nope_mask & (@as(u64, 1) << @intCast(layer_idx))) == 0) else true;
        const layer_cfg = TransformerLayerConfig{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .norm_eps = cfg.norm_eps,
            .rope_theta = cfg.rope_theta,
            .rope_scaling = rope_scaling,
            .use_rope = use_rope,
            .rotary_dim = rotary_dim,
        };
        const kv_bufs = try kv_cache.layerBuffers(layer_idx);
        if (stack.precision == .f32 and !stack.has_hint8 and !cfg.has_attn_output_gate) {
            try lin.kernels.encodeTransformerLayer(
                enc,
                layer_cfg,
                stack.layerBuffers(layer_idx),
                scratch,
                kv_bufs,
                layer_in,
                layer_out,
                seq_len,
                rope_pos_offset,
                cache_offset,
            );
            if (seq_len == 1) {
                if (scratch.splitk) |sk| {
                    if (PhotonKernelLib.splitKNumSplits(@min(new_len, cache_offset + 1), cfg.n_heads, sk.max_splits) > 1) {
                        if (lin.gpu_stats) |gs| gs.splitk_sdpa_dispatches += 1;
                    }
                }
            }
        } else {
            try encodeTransformerLayerQuantized(
                lin,
                enc,
                layer_cfg,
                lw,
                scratch,
                cfg.has_attn_output_gate,
                q_gate_slice,
                attn_gate_slice,
                kv_bufs,
                layer_in,
                layer_out,
                seq_len,
                rope_pos_offset,
                cache_offset,
            );
        }
    }

    const last_h = if (stack_layers % 2 == 1) h_a else h_b;
    try lin.kernels.encodeRmsNorm(enc, last_h, stack.finalNorm(), out, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();
    kv_cache.len = new_len;
}

/// Encodes encoder stack at level `lvl` (applying per-layer NoPE mask, GDN state, and Nyquist-clamped stride RoPE).
fn encodeEncoderStack(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    weights: *const MetalPhotonWeights,
    lvl: usize,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: *MetalKvCache,
    gdn_state: ?*MetalGdnStackState,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
) RuntimeError!void {
    _ = weights;
    if (seq_len == 0) return;
    try encodeTransformerStackWithRope(
        lin,
        enc,
        cfg,
        stack,
        scratch_layout,
        scratch_buf,
        kv_cache,
        gdn_state,
        input,
        out,
        seq_len,
        cfg.enc_nope_mask[lvl],
        cfg.encRopeScalingAt(lvl),
    );
}

/// Materializes `num_blocks` independent `block_len`-token fine blocks through `dec[1]` using
/// block-local causal self-attention and exact original global RoPE positions `block_rope_starts[bi] + b`
/// into `recall_kv` (`[n_layers, num_blocks * block_len, n_kv_heads, head_dim]`, ADR-0006).
fn encodeMaterializeRecallBlocksTail(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    tok_embs: BufferSlice,
    block_rope_starts: BufferSlice,
    num_blocks: usize,
    span_len: usize,
    keep_tail: usize,
    dst_tok_offset: usize,
    recall_kv: *MetalKvCache,
) RuntimeError!void {
    return encodeMaterializeRecallBlocksTailWithSlots(
        lin,
        enc,
        cfg,
        stack,
        scratch_layout,
        scratch_buf,
        tok_embs,
        block_rope_starts,
        null,
        num_blocks,
        span_len,
        keep_tail,
        dst_tok_offset,
        recall_kv,
    );
}

fn encodeMaterializeRecallBlocksTailWithSlots(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    tok_embs: BufferSlice,
    block_rope_starts: BufferSlice,
    dst_slots: ?BufferSlice,
    num_blocks: usize,
    span_len: usize,
    keep_tail: usize,
    dst_tok_offset: usize,
    recall_kv: *MetalKvCache,
) RuntimeError!void {
    const total_rows = num_blocks * span_len;
    const out_rows = num_blocks * keep_tail;
    if (total_rows == 0 or out_rows == 0) {
        if (dst_slots == null and dst_tok_offset == 0) recall_kv.len = 0;
        return;
    }
    if (dst_slots == null and dst_tok_offset + out_rows > recall_kv.capacity) return error.KvCacheOverflow;

    const kernels = lin.kernels;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const rotary_dim = cfg.rotaryDim();
    const has_gate = cfg.has_attn_output_gate;
    const scratch = scratch_layout.layerScratch(scratch_buf);
    const h_a = scratch_layout.hA(scratch_buf);
    const h_b = scratch_layout.hB(scratch_buf);
    const use_nax_f16 = !has_gate and (stack.precision == .i8_row_f16) and !stack.has_hint8 and lin.useNaxF16(total_rows);

    const dec0_layers = stack.layers.len;
    var last_full_layer: ?usize = null;
    for (0..dec0_layers) |li| {
        if (stack.layers[li].layer_kind == .full_attention) last_full_layer = li;
    }
    const stop_layer = last_full_layer orelse {
        if (dst_slots == null) recall_kv.len = dst_tok_offset + out_rows;
        return;
    };

    for (0..stop_layer + 1) |layer_idx| {
        const lw = stack.layerWeights(layer_idx);
        const layer_in = if (layer_idx == 0)
            tok_embs
        else if (layer_idx % 2 == 1)
            h_a
        else
            h_b;
        const layer_out = if (layer_idx % 2 == 0) h_a else h_b;
        const is_last = (layer_idx == stop_layer);

        if (lw.layer_kind == .linear_attention) {
            try encodeGdnChunkedStatelessLayer(
                lin,
                enc,
                cfg,
                lw,
                scratch.normed,
                BufferSlice.at(scratch_buf, scratch_layout.gdn_qkv),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_qkv_conv),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_z),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_a),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_b),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_out),
                scratch.sub_out,
                scratch.mid,
                scratch.ffn_gate,
                scratch.ffn_up,
                BufferSlice.at(scratch_buf, scratch_layout.gdn_tmp_conv),
                BufferSlice.at(scratch_buf, scratch_layout.gdn_tmp_ssm),
                layer_in,
                layer_out,
                num_blocks,
                span_len,
            );
            continue;
        }

        if (use_nax_f16) {
            const ik = lin.int8.?;
            const x_f16 = lin.f16_scratch.?;
            try kernels.encodeRmsNormToF16(enc, layer_in, lw.attn_norm, x_f16, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (!is_last) {
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, scratch.q, total_rows, q_dim, d);
            }
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, scratch.k, total_rows, kv_dim, d);
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, scratch.v, total_rows, kv_dim, d);
            if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += if (is_last) 2 else 3;
        } else {
            try kernels.encodeRmsNorm(enc, layer_in, lw.attn_norm, scratch.normed, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();

            if (!is_last) {
                const q_dst = if (has_gate) BufferSlice.at(scratch_buf, scratch_layout.q_gate) else scratch.q;
                try lin.encodeLinear(enc, scratch.normed, lw.w_q, lw.q_bias, q_dst, total_rows, q_proj_out, d);
            }
            try lin.encodeLinear(enc, scratch.normed, lw.w_k, lw.k_bias, scratch.k, total_rows, kv_dim, d);
            try lin.encodeLinear(enc, scratch.normed, lw.w_v, lw.v_bias, scratch.v, total_rows, kv_dim, d);
        }
        enc.memoryBarrier();

        if (!is_last and has_gate) {
            const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
            try gdn_lib.encodeSplitQGate(
                enc,
                BufferSlice.at(scratch_buf, scratch_layout.q_gate),
                scratch.q,
                BufferSlice.at(scratch_buf, scratch_layout.attn_gate),
                total_rows,
                cfg.n_heads,
                cfg.head_dim,
            );
            enc.memoryBarrier();
        }

        if (lw.q_norm != null or lw.k_norm != null) {
            if (!is_last) {
                if (lw.q_norm) |qn| try kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, total_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            }
            if (lw.k_norm) |kn| try kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, total_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        if (cfg.decLayerUsesRope(0, layer_idx)) {
            if (!is_last) {
                try kernels.encodeRopeBlocksIndexedPartialInPlace(
                    enc,
                    scratch.q,
                    block_rope_starts,
                    num_blocks,
                    span_len,
                    cfg.n_heads,
                    cfg.head_dim,
                    rotary_dim,
                    cfg.rope_theta,
                );
            }
            try kernels.encodeRopeBlocksIndexedPartialInPlace(
                enc,
                scratch.k,
                block_rope_starts,
                num_blocks,
                span_len,
                cfg.n_kv_heads,
                cfg.head_dim,
                rotary_dim,
                cfg.rope_theta,
            );
            enc.memoryBarrier();
        }

        const rkv_bufs = try recall_kv.layerBuffers(layer_idx);
        if (dst_slots) |slots_slice| {
            try kernels.encodeKvCacheAppendStridedTailIndexed(
                enc,
                scratch.k,
                scratch.v,
                rkv_bufs.k_cache,
                rkv_bufs.v_cache,
                slots_slice,
                num_blocks,
                span_len,
                keep_tail,
                cfg.n_kv_heads,
                cfg.head_dim,
                rkv_bufs.max_seq,
            );
        } else if (keep_tail == span_len) {
            try kernels.encodeKvCacheAppend(
                enc,
                scratch.k,
                scratch.v,
                rkv_bufs.k_cache,
                rkv_bufs.v_cache,
                total_rows,
                cfg.n_kv_heads,
                cfg.head_dim,
                dst_tok_offset,
                rkv_bufs.max_seq,
            );
        } else {
            try kernels.encodeKvCacheAppendStridedTail(
                enc,
                scratch.k,
                scratch.v,
                rkv_bufs.k_cache,
                rkv_bufs.v_cache,
                num_blocks,
                span_len,
                keep_tail,
                cfg.n_kv_heads,
                cfg.head_dim,
                dst_tok_offset,
                rkv_bufs.max_seq,
            );
        }
        enc.memoryBarrier();

        if (is_last) continue;

        try kernels.encodeCausalSdpaChunkedPrefix(
            enc,
            scratch.q,
            scratch.k,
            scratch.v,
            scratch.attn_ctx,
            num_blocks,
            span_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
        enc.memoryBarrier();

        if (has_gate) {
            const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
            try gdn_lib.encodeAttnOutputGate(enc, scratch.attn_ctx, BufferSlice.at(scratch_buf, scratch_layout.attn_gate), total_rows * q_dim);
            enc.memoryBarrier();
        }

        try lin.encodeLinear(enc, scratch.attn_ctx, lw.w_o, null, scratch.sub_out, total_rows, d, q_dim);
        enc.memoryBarrier();
        if (use_nax_f16) {
            const ik = lin.int8.?;
            const x_f16 = lin.f16_scratch.?;
            try kernels.encodeResidualAddRmsNormToF16(enc, layer_in, scratch.sub_out, lw.ffn_norm, scratch.mid, x_f16, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, scratch.ffn_gate, total_rows, cfg.d_ff, d);
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, scratch.ffn_up, total_rows, cfg.d_ff, d);
            if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 2;
            enc.memoryBarrier();
            try kernels.encodeSiluMulToF16(enc, scratch.ffn_gate, scratch.ffn_up, x_f16, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, scratch.sub_out, total_rows, d, cfg.d_ff);
            if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 1;
            enc.memoryBarrier();
        } else {
            try kernels.encodeResidualAddRmsNorm(enc, layer_in, scratch.sub_out, lw.ffn_norm, scratch.mid, scratch.normed, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, scratch.normed, lw.w_gate, null, scratch.ffn_gate, total_rows, cfg.d_ff, d);
            try lin.encodeLinear(enc, scratch.normed, lw.w_up, null, scratch.ffn_up, total_rows, cfg.d_ff, d);
            enc.memoryBarrier();
            try kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, scratch.ffn_gate, lw.w_down, null, scratch.sub_out, total_rows, d, cfg.d_ff);
            enc.memoryBarrier();
        }
        try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, layer_out, total_rows * d);
        enc.memoryBarrier();
    }

    if (dst_slots == null) {
        recall_kv.len = dst_tok_offset + out_rows;
    }
}

fn encodeMaterializeContiguousRecallBlocksWithHalo(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    e_dec_slice: BufferSlice,
    halo_embs_slice: BufferSlice,
    block_rope_starts: BufferSlice,
    max_elig: usize,
    meta_size: usize,
    recall_kv: *MetalKvCache,
) RuntimeError!void {
    if (max_elig == 0) {
        recall_kv.len = 0;
        return;
    }
    try encodeMaterializeRecallBlocksTail(
        lin,
        enc,
        cfg,
        stack,
        scratch_layout,
        scratch_buf,
        e_dec_slice,
        block_rope_starts,
        1,
        meta_size,
        meta_size,
        0,
        recall_kv,
    );
    if (max_elig <= 1) return;

    const d_0_dec = cfg.d0Dec();
    const halo_blocks = max_elig - 1;
    const span_len = 2 * meta_size;
    const block_bytes: u64 = @as(u64, @intCast(meta_size * d_0_dec)) * @sizeOf(f32);
    const span_bytes: u64 = block_bytes * 2;
    for (0..halo_blocks) |bi| {
        try encodeCopyFloats(
            lin.kernels,
            enc,
            BufferSlice.at(e_dec_slice.buffer, e_dec_slice.offset + @as(u64, @intCast(bi)) * block_bytes),
            BufferSlice.at(halo_embs_slice.buffer, halo_embs_slice.offset + @as(u64, @intCast(bi)) * span_bytes),
            span_len,
            d_0_dec,
        );
    }
    enc.memoryBarrier();
    try encodeMaterializeRecallBlocksTail(
        lin,
        enc,
        cfg,
        stack,
        scratch_layout,
        scratch_buf,
        halo_embs_slice,
        block_rope_starts,
        halo_blocks,
        span_len,
        meta_size,
        meta_size,
        recall_kv,
    );
}

fn encodeTransformerLayerSwaRecallQuantized(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    has_attn_output_gate: bool,
    q_gate_slice: ?BufferSlice,
    attn_gate_slice: ?BufferSlice,
    pref_kv: KvCacheBuffers,
    recall_kv: ?KvCacheBuffers,
    recall_len: usize,
    ring_kv: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    prefix_len: usize,
    chunk_size: usize,
    swa_window: usize,
    tok_pos: usize,
) RuntimeError!void {
    const kernels = lin.kernels;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = if (has_attn_output_gate) 2 * q_dim else q_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ring_cap = ring_kv.max_seq;
    const use_recall = (recall_len > 0 and recall_kv != null);

    const all_i8_row = !has_attn_output_gate and layerIsAllI8Row(weights) and lin.int8 != null;

    if (seq_len == 1 and all_i8_row) {
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        const ik = lin.int8.?;
        try ik.encodeMatvecQkvWithBias(
            enc,
            scratch.normed,
            weights.w_q.i8_row.weights,
            weights.w_q.i8_row.scales,
            weights.w_k.i8_row.weights,
            weights.w_k.i8_row.scales,
            weights.w_v.i8_row.weights,
            weights.w_v.i8_row.scales,
            weights.q_bias,
            weights.k_bias,
            weights.v_bias,
            scratch.q,
            scratch.k,
            scratch.v,
            1,
            q_dim,
            kv_dim,
            cfg.d_model,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
    } else if (try encodeHint8LayerQkv(lin, enc, cfg, weights, scratch, has_attn_output_gate, q_gate_slice, input, seq_len)) {
        // Fused RMSNorm+FWHT + shared Q/K/V complete
    } else {
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        const q_dst = if (has_attn_output_gate) q_gate_slice.? else scratch.q;
        try lin.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
    }
    enc.memoryBarrier();

    if (has_attn_output_gate) {
        const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
        try gdn_lib.encodeSplitQGate(enc, q_gate_slice.?, scratch.q, attn_gate_slice.?, seq_len, cfg.n_heads, cfg.head_dim);
        enc.memoryBarrier();
    }

    if (weights.q_norm != null or weights.k_norm != null) {
        if (weights.q_norm) |qn| try kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, seq_len * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
        if (weights.k_norm) |kn| try kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, seq_len * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
        enc.memoryBarrier();
    }

    try kernels.encodeRopeQkSwaRingAppendPartial(
        enc,
        scratch.q,
        scratch.k,
        scratch.v,
        ring_kv.k_cache,
        ring_kv.v_cache,
        seq_len,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        tok_pos + prefix_len,
        tok_pos,
        ring_cap,
        cfg.rope_theta,
        if (cfg.use_rope) 1.0 else 0.0,
    );
    enc.memoryBarrier();

    if (use_recall) {
        const rkv = recall_kv.?;
        try kernels.encodeCausalSdpaSwaRecall(
            enc,
            scratch.q,
            pref_kv.k_cache,
            pref_kv.v_cache,
            rkv.k_cache,
            rkv.v_cache,
            ring_kv.k_cache,
            ring_kv.v_cache,
            scratch.attn_ctx,
            seq_len,
            prefix_len,
            recall_len,
            chunk_size,
            swa_window,
            tok_pos,
            ring_cap,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
    } else {
        try kernels.encodeCausalSdpaSwa(
            enc,
            scratch.q,
            pref_kv.k_cache,
            pref_kv.v_cache,
            ring_kv.k_cache,
            ring_kv.v_cache,
            scratch.attn_ctx,
            seq_len,
            prefix_len,
            chunk_size,
            swa_window,
            tok_pos,
            ring_cap,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
    }
    enc.memoryBarrier();

    if (has_attn_output_gate) {
        const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
        try gdn_lib.encodeAttnOutputGate(enc, scratch.attn_ctx, attn_gate_slice.?, seq_len * q_dim);
        enc.memoryBarrier();
    }

    if (seq_len == 1 and all_i8_row) {
        const ik = lin.int8.?;
        try ik.encodeMatvecPerRowAddResidual(
            enc,
            scratch.attn_ctx,
            weights.w_o.i8_row.weights,
            weights.w_o.i8_row.scales,
            null,
            input,
            scratch.mid,
            1,
            cfg.d_model,
            q_dim,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
        enc.memoryBarrier();

        try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, 1, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try ik.encodeMatvecSwiGlu(
            enc,
            scratch.normed,
            weights.w_gate.i8_row.weights,
            weights.w_gate.i8_row.scales,
            weights.w_up.i8_row.weights,
            weights.w_up.i8_row.scales,
            scratch.ffn_gate,
            1,
            cfg.d_ff,
            cfg.d_model,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
        enc.memoryBarrier();

        try ik.encodeMatvecPerRowAddResidual(
            enc,
            scratch.ffn_gate,
            weights.w_down.i8_row.weights,
            weights.w_down.i8_row.scales,
            null,
            scratch.mid,
            out,
            1,
            cfg.d_model,
            cfg.d_ff,
        );
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
        enc.memoryBarrier();
    } else if (try encodeHint8LayerTail(lin, enc, cfg, weights, scratch, input, out, seq_len)) {
        // Fused HINT8 W_o + Residual+RMSNorm+FWHT + SwiGLU + W_down + Residual complete
    } else {
        try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();

        try kernels.encodeResidualAddRmsNorm(enc, input, scratch.sub_out, weights.ffn_norm, scratch.mid, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try lin.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();

        try kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        try lin.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        enc.memoryBarrier();

        try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
        enc.memoryBarrier();
    }
}

/// Scratch layout for batched multi-token split-region SWA prefill / trace in `dec[1]`.
const SwaBatchedScratchLayout = struct {
    h_pref_a: u64,
    h_pref_b: u64,
    h_tok_a: u64,
    h_tok_b: u64,
    normed: u64,
    q_pref: u64,
    k_pref: u64,
    v_pref: u64,
    q_tok: u64,
    k_tok: u64,
    v_tok: u64,
    attn_ctx: u64,
    sub_out: u64,
    mid: u64,
    ffn_gate: u64,
    ffn_up: u64,
    has_attn_output_gate: bool = false,
    q_gate: u64 = 0,
    attn_gate: u64 = 0,
    has_gdn: bool = false,
    gdn_qkv: u64 = 0,
    gdn_qkv_conv: u64 = 0,
    gdn_z: u64 = 0,
    gdn_a: u64 = 0,
    gdn_b: u64 = 0,
    gdn_out: u64 = 0,
    gdn_tmp_conv: u64 = 0,
    gdn_tmp_ssm: u64 = 0,

    fn reserve(
        planner: *ArenaPlanner,
        cfg: *const PhotonConfig,
        total_pref_rows: usize,
        num_tokens: usize,
    ) RuntimeError!SwaBatchedScratchLayout {
        const pref_rows = @max(total_pref_rows, 1);
        const tok_rows = @max(num_tokens, 1);
        const max_rows = @max(pref_rows, tok_rows);
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const has_gate = cfg.has_attn_output_gate;
        const has_gdn = cfg.has_gdn_layers;
        const conv_dim = if (has_gdn) cfg.gdnConvDim() else 0;
        const val_dim = if (has_gdn) cfg.gdnValueDim() else 0;
        const hv = cfg.linear_num_value_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;

        return .{
            .h_pref_a = try planner.reserveFloats(pref_rows * cfg.d_model),
            .h_pref_b = try planner.reserveFloats(pref_rows * cfg.d_model),
            .h_tok_a = try planner.reserveFloats(tok_rows * cfg.d_model),
            .h_tok_b = try planner.reserveFloats(tok_rows * cfg.d_model),
            .normed = try planner.reserveFloats(max_rows * cfg.d_model),
            .q_pref = try planner.reserveFloats(pref_rows * q_dim),
            .k_pref = try planner.reserveFloats(pref_rows * kv_dim),
            .v_pref = try planner.reserveFloats(pref_rows * kv_dim),
            .q_tok = try planner.reserveFloats(tok_rows * q_dim),
            .k_tok = try planner.reserveFloats(tok_rows * kv_dim),
            .v_tok = try planner.reserveFloats(tok_rows * kv_dim),
            .attn_ctx = try planner.reserveFloats(max_rows * q_dim),
            .sub_out = try planner.reserveFloats(max_rows * cfg.d_model),
            .mid = try planner.reserveFloats(max_rows * cfg.d_model),
            .ffn_gate = try planner.reserveFloats(max_rows * cfg.d_ff),
            .ffn_up = try planner.reserveFloats(max_rows * cfg.d_ff),
            .has_attn_output_gate = has_gate,
            .q_gate = if (has_gate) try planner.reserveFloats(max_rows * cfg.qProjOutDim()) else 0,
            .attn_gate = if (has_gate) try planner.reserveFloats(max_rows * q_dim) else 0,
            .has_gdn = has_gdn,
            .gdn_qkv = if (has_gdn) try planner.reserveFloats(max_rows * conv_dim) else 0,
            .gdn_qkv_conv = if (has_gdn) try planner.reserveFloats(max_rows * conv_dim) else 0,
            .gdn_z = if (has_gdn) try planner.reserveFloats(max_rows * val_dim) else 0,
            .gdn_a = if (has_gdn) try planner.reserveFloats(max_rows * hv) else 0,
            .gdn_b = if (has_gdn) try planner.reserveFloats(max_rows * hv) else 0,
            .gdn_out = if (has_gdn) try planner.reserveFloats(max_rows * val_dim) else 0,
            .gdn_tmp_conv = if (has_gdn) try planner.reserveFloats(conv_dim * ck) else 0,
            .gdn_tmp_ssm = if (has_gdn) try planner.reserveFloats(hv * d_k * d_v) else 0,
        };
    }
};

/// Encodes batched `N`-layer split-region SWA `dec[1]` stack over `num_chunks` prefixes + `num_tokens` tokens
/// inside ONE active `ComputeEncoder` (supports `.f32`, `.i8_row`, `.i8_row_f16` M5 NAX, `hint8_b256`, `hint8_pc`,
/// heterogeneous GDN layers, `attn_output_gate`, and partial RoPE).
/// Optionally captures the last chunk's prefix KV into `capture_pref_kv`, the tail `min(num_tokens, W+1)`
/// token KVs into `capture_swa_kv`, and continuous token GDN state into `swa_gdn`.
const MetalPrefillRecallCtx = struct {
    recall_kv: *const MetalKvCache,
    meta_sel_counts: BufferSlice,
    meta_sel_blocks: BufferSlice,
    meta_stride: usize,
    max_k: usize,
};

fn encodeSwaDecoderStackBatchedWithRecall(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    layout: SwaBatchedScratchLayout,
    scratch_buf: *const Buffer,
    prefixes_in: BufferSlice,
    tokens_in: BufferSlice,
    num_chunks: usize,
    r_1: usize,
    c_1: usize,
    num_tokens: usize,
    out_prefix0_last: ?BufferSlice,
    out_tokens: ?BufferSlice,
    capture_pref_kv: ?*MetalKvCache,
    capture_swa_kv: ?*MetalKvCache,
    swa_gdn: ?*MetalGdnStackState,
    recall_ctx: ?MetalPrefillRecallCtx,
) RuntimeError!void {
    return encodeSwaDecoderStackBatchedWithRecallAtOffset(
        lin,
        enc,
        cfg,
        stack,
        layout,
        scratch_buf,
        prefixes_in,
        tokens_in,
        num_chunks,
        r_1,
        c_1,
        num_tokens,
        0,
        0,
        out_prefix0_last,
        out_tokens,
        capture_pref_kv,
        capture_swa_kv,
        swa_gdn,
        recall_ctx,
    );
}

fn encodeSwaDecoderStackBatchedWithRecallAtOffset(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    layout: SwaBatchedScratchLayout,
    scratch_buf: *const Buffer,
    prefixes_in: BufferSlice,
    tokens_in: BufferSlice,
    num_chunks: usize,
    r_1: usize,
    c_1: usize,
    num_tokens: usize,
    start_chunk_idx: usize,
    start_tok_pos: usize,
    out_prefix0_last: ?BufferSlice,
    out_tokens: ?BufferSlice,
    capture_pref_kv: ?*MetalKvCache,
    capture_swa_kv: ?*MetalKvCache,
    swa_gdn: ?*MetalGdnStackState,
    recall_ctx: ?MetalPrefillRecallCtx,
) RuntimeError!void {
    const kernels = lin.kernels;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const rotary_dim = cfg.rotaryDim();
    const has_gate = cfg.has_attn_output_gate;
    const swa_window: usize = cfg.local_swa_window;
    const ring_cap = if (capture_swa_kv) |skv| skv.capacity else swa_window + 1;
    const total_pref_rows = num_chunks * r_1;

    if (swa_gdn) |sg| {
        if (sg.gdn_layer_count > 0) {
            const zbuf = lin.gdn_zero_buf orelse return error.LibraryLoadFailed;
            try sg.encodeZeroIfNeeded(kernels, enc, zbuf);
        }
    }

    const h_pref_a = BufferSlice.at(scratch_buf, layout.h_pref_a);
    const h_pref_b = BufferSlice.at(scratch_buf, layout.h_pref_b);
    const h_tok_a = BufferSlice.at(scratch_buf, layout.h_tok_a);
    const h_tok_b = BufferSlice.at(scratch_buf, layout.h_tok_b);
    const normed = BufferSlice.at(scratch_buf, layout.normed);
    const q_pref = BufferSlice.at(scratch_buf, layout.q_pref);
    const k_pref = BufferSlice.at(scratch_buf, layout.k_pref);
    const v_pref = BufferSlice.at(scratch_buf, layout.v_pref);
    const q_tok = BufferSlice.at(scratch_buf, layout.q_tok);
    const k_tok = BufferSlice.at(scratch_buf, layout.k_tok);
    const v_tok = BufferSlice.at(scratch_buf, layout.v_tok);
    const attn_ctx = BufferSlice.at(scratch_buf, layout.attn_ctx);
    const sub_out = BufferSlice.at(scratch_buf, layout.sub_out);
    const mid = BufferSlice.at(scratch_buf, layout.mid);
    const ffn_gate = BufferSlice.at(scratch_buf, layout.ffn_gate);
    const ffn_up = BufferSlice.at(scratch_buf, layout.ffn_up);

    const use_pref_nax_f16 = !has_gate and (stack.precision == .i8_row_f16) and !stack.has_hint8 and lin.useNaxF16(total_pref_rows);
    const use_tok_nax_f16 = !has_gate and (stack.precision == .i8_row_f16) and !stack.has_hint8 and lin.useNaxF16(num_tokens);

    const dec0_layers = stack.layers.len;
    for (0..dec0_layers) |layer_idx| {
        const lw = stack.layerWeights(layer_idx);
        const pref_in = if (layer_idx == 0) prefixes_in else if (layer_idx % 2 == 1) h_pref_a else h_pref_b;
        const pref_out = if (layer_idx % 2 == 0) h_pref_a else h_pref_b;
        const tok_in = if (layer_idx == 0) tokens_in else if (layer_idx % 2 == 1) h_tok_a else h_tok_b;
        const tok_out = if (layer_idx % 2 == 0) h_tok_a else h_tok_b;

        if (lw.layer_kind == .linear_attention) {
            // 1. Ephemeral prefixes: stateless per chunk (never touches `swa_gdn`).
            try encodeGdnChunkedStatelessLayer(
                lin,
                enc,
                cfg,
                lw,
                normed,
                BufferSlice.at(scratch_buf, layout.gdn_qkv),
                BufferSlice.at(scratch_buf, layout.gdn_qkv_conv),
                BufferSlice.at(scratch_buf, layout.gdn_z),
                BufferSlice.at(scratch_buf, layout.gdn_a),
                BufferSlice.at(scratch_buf, layout.gdn_b),
                BufferSlice.at(scratch_buf, layout.gdn_out),
                sub_out,
                mid,
                ffn_gate,
                ffn_up,
                BufferSlice.at(scratch_buf, layout.gdn_tmp_conv),
                BufferSlice.at(scratch_buf, layout.gdn_tmp_ssm),
                pref_in,
                pref_out,
                num_chunks,
                r_1,
            );
            // 2. Token stream: continuous recurrent GDN state across all tokens (updates `swa_gdn`).
            if (num_tokens > 0) {
                const tok_gdn_state: ?MetalGdnLayerStateSlices = if (swa_gdn) |sg|
                    try sg.layerState(layer_idx)
                else
                    null;
                try encodeGdnLayer(
                    lin,
                    enc,
                    cfg,
                    lw,
                    normed,
                    BufferSlice.at(scratch_buf, layout.gdn_qkv),
                    BufferSlice.at(scratch_buf, layout.gdn_qkv_conv),
                    BufferSlice.at(scratch_buf, layout.gdn_z),
                    BufferSlice.at(scratch_buf, layout.gdn_a),
                    BufferSlice.at(scratch_buf, layout.gdn_b),
                    BufferSlice.at(scratch_buf, layout.gdn_out),
                    sub_out,
                    mid,
                    ffn_gate,
                    ffn_up,
                    BufferSlice.at(scratch_buf, layout.gdn_tmp_conv),
                    BufferSlice.at(scratch_buf, layout.gdn_tmp_ssm),
                    tok_gdn_state,
                    tok_in,
                    tok_out,
                    num_tokens,
                );
            }
            continue;
        }

        const use_rope = cfg.decLayerUsesRope(0, layer_idx);

        // 1. Prefix Q (or [Q, Gate]), K, V + partial RoPE (pos = k * C_1 + r)
        if (use_pref_nax_f16) {
            const ik = lin.int8.?;
            const x_f16 = lin.f16_scratch.?;
            try kernels.encodeRmsNormToF16(enc, pref_in, lw.attn_norm, x_f16, total_pref_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, q_pref, total_pref_rows, q_dim, d);
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, k_pref, total_pref_rows, kv_dim, d);
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, v_pref, total_pref_rows, kv_dim, d);
            if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 3;
        } else {
            try kernels.encodeRmsNorm(enc, pref_in, lw.attn_norm, normed, total_pref_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            const q_dst = if (has_gate) BufferSlice.at(scratch_buf, layout.q_gate) else q_pref;
            try lin.encodeLinear(enc, normed, lw.w_q, lw.q_bias, q_dst, total_pref_rows, q_proj_out, d);
            try lin.encodeLinear(enc, normed, lw.w_k, lw.k_bias, k_pref, total_pref_rows, kv_dim, d);
            try lin.encodeLinear(enc, normed, lw.w_v, lw.v_bias, v_pref, total_pref_rows, kv_dim, d);
        }
        enc.memoryBarrier();

        if (has_gate) {
            const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
            try gdn_lib.encodeSplitQGate(enc, BufferSlice.at(scratch_buf, layout.q_gate), q_pref, BufferSlice.at(scratch_buf, layout.attn_gate), total_pref_rows, cfg.n_heads, cfg.head_dim);
            enc.memoryBarrier();
        }

        if (lw.q_norm != null or lw.k_norm != null) {
            if (lw.q_norm) |qn| try kernels.encodeRmsNorm(enc, q_pref, qn, q_pref, total_pref_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            if (lw.k_norm) |kn| try kernels.encodeRmsNorm(enc, k_pref, kn, k_pref, total_pref_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        if (use_rope) {
            try kernels.encodeRopeChunkedPrefixPartialInPlace(enc, q_pref, num_chunks, r_1, c_1, cfg.n_heads, cfg.head_dim, rotary_dim, cfg.rope_theta, start_chunk_idx);
            try kernels.encodeRopeChunkedPrefixPartialInPlace(enc, k_pref, num_chunks, r_1, c_1, cfg.n_kv_heads, cfg.head_dim, rotary_dim, cfg.rope_theta, start_chunk_idx);
            enc.memoryBarrier();
        }

        // Optional capture of last chunk's prefix KV into `dec_kv[0]`.
        if (capture_pref_kv) |pkv| {
            const pkv_bufs = try pkv.layerBuffers(layer_idx);
            const last_off = @as(u64, @intCast((num_chunks - 1) * r_1 * kv_dim)) * @sizeOf(f32);
            try kernels.encodeKvCacheAppend(
                enc,
                BufferSlice.at(scratch_buf, layout.k_pref + last_off),
                BufferSlice.at(scratch_buf, layout.v_pref + last_off),
                pkv_bufs.k_cache,
                pkv_bufs.v_cache,
                r_1,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                pkv_bufs.max_seq,
            );
            enc.memoryBarrier();
        }

        // 2. Prefix causal self-attention + optional output gate + W_o + residual + FFN
        try kernels.encodeCausalSdpaChunkedPrefix(enc, q_pref, k_pref, v_pref, attn_ctx, num_chunks, r_1, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        enc.memoryBarrier();
        if (has_gate) {
            const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
            try gdn_lib.encodeAttnOutputGate(enc, attn_ctx, BufferSlice.at(scratch_buf, layout.attn_gate), total_pref_rows * q_dim);
            enc.memoryBarrier();
        }
        try lin.encodeLinear(enc, attn_ctx, lw.w_o, null, sub_out, total_pref_rows, d, q_dim);
        enc.memoryBarrier();
        if (use_pref_nax_f16) {
            const ik = lin.int8.?;
            const x_f16 = lin.f16_scratch.?;
            try kernels.encodeResidualAddRmsNormToF16(enc, pref_in, sub_out, lw.ffn_norm, mid, x_f16, total_pref_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, ffn_gate, total_pref_rows, cfg.d_ff, d);
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, ffn_up, total_pref_rows, cfg.d_ff, d);
            if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 2;
            enc.memoryBarrier();
            try kernels.encodeSiluMulToF16(enc, ffn_gate, ffn_up, x_f16, total_pref_rows * cfg.d_ff);
            enc.memoryBarrier();
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, sub_out, total_pref_rows, d, cfg.d_ff);
            if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 1;
            enc.memoryBarrier();
        } else {
            try kernels.encodeResidualAddRmsNorm(enc, pref_in, sub_out, lw.ffn_norm, mid, normed, total_pref_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, normed, lw.w_gate, null, ffn_gate, total_pref_rows, cfg.d_ff, d);
            try lin.encodeLinear(enc, normed, lw.w_up, null, ffn_up, total_pref_rows, cfg.d_ff, d);
            enc.memoryBarrier();
            try kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, total_pref_rows * cfg.d_ff);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, ffn_gate, lw.w_down, null, sub_out, total_pref_rows, d, cfg.d_ff);
            enc.memoryBarrier();
        }
        try kernels.encodeResidualAdd(enc, mid, sub_out, pref_out, total_pref_rows * d);
        enc.memoryBarrier();

        // 3. Token Q (or [Q, Gate]), K, V + partial RoPE (pos = p + R_1) + split-region SWA over [k_pref, k_tok] + W_o + FFN
        if (num_tokens > 0) {
            if (use_tok_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                try kernels.encodeRmsNormToF16(enc, tok_in, lw.attn_norm, x_f16, num_tokens, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, q_tok, num_tokens, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, k_tok, num_tokens, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, v_tok, num_tokens, kv_dim, d);
                if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 3;
            } else {
                try kernels.encodeRmsNorm(enc, tok_in, lw.attn_norm, normed, num_tokens, d, cfg.norm_eps);
                enc.memoryBarrier();
                const q_dst = if (has_gate) BufferSlice.at(scratch_buf, layout.q_gate) else q_tok;
                try lin.encodeLinear(enc, normed, lw.w_q, lw.q_bias, q_dst, num_tokens, q_proj_out, d);
                try lin.encodeLinear(enc, normed, lw.w_k, lw.k_bias, k_tok, num_tokens, kv_dim, d);
                try lin.encodeLinear(enc, normed, lw.w_v, lw.v_bias, v_tok, num_tokens, kv_dim, d);
            }
            enc.memoryBarrier();

            if (has_gate) {
                const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeSplitQGate(enc, BufferSlice.at(scratch_buf, layout.q_gate), q_tok, BufferSlice.at(scratch_buf, layout.attn_gate), num_tokens, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }

            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try kernels.encodeRmsNorm(enc, q_tok, qn, q_tok, num_tokens * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try kernels.encodeRmsNorm(enc, k_tok, kn, k_tok, num_tokens * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }

            if (use_rope) {
                try kernels.encodePartialRopeInPlace(enc, q_tok, num_tokens, cfg.n_heads, cfg.head_dim, rotary_dim, start_tok_pos + r_1, cfg.rope_theta);
                try kernels.encodePartialRopeInPlace(enc, k_tok, num_tokens, cfg.n_kv_heads, cfg.head_dim, rotary_dim, start_tok_pos + r_1, cfg.rope_theta);
                enc.memoryBarrier();
            }

            if (capture_swa_kv) |skv| {
                const skv_bufs = try skv.layerBuffers(layer_idx);
                const tail_start: usize = if (num_tokens > ring_cap) num_tokens - ring_cap else 0;
                const tail_len = num_tokens - tail_start;
                const tail_off = @as(u64, @intCast(tail_start * kv_dim)) * @sizeOf(f32);
                try kernels.encodeKvRingAppend(
                    enc,
                    BufferSlice.at(scratch_buf, layout.k_tok + tail_off),
                    BufferSlice.at(scratch_buf, layout.v_tok + tail_off),
                    skv_bufs.k_cache,
                    skv_bufs.v_cache,
                    tail_len,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_tok_pos + tail_start,
                    ring_cap,
                );
                enc.memoryBarrier();
            }

            if (recall_ctx) |rctx| {
                const rkv_bufs = try rctx.recall_kv.layerBuffers(layer_idx);
                try kernels.encodeCausalSdpaSwaRecallPrefill(
                    enc,
                    q_tok,
                    k_pref,
                    v_pref,
                    rkv_bufs.k_cache,
                    rkv_bufs.v_cache,
                    k_tok,
                    v_tok,
                    rctx.meta_sel_counts,
                    rctx.meta_sel_blocks,
                    attn_ctx,
                    num_tokens,
                    r_1,
                    c_1,
                    rctx.meta_stride,
                    rctx.max_k,
                    swa_window,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            } else {
                try kernels.encodeCausalSdpaSwa(
                    enc,
                    q_tok,
                    k_pref,
                    v_pref,
                    k_tok,
                    v_tok,
                    attn_ctx,
                    num_tokens,
                    r_1,
                    c_1,
                    swa_window,
                    0,
                    0,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            }
            enc.memoryBarrier();

            if (has_gate) {
                const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeAttnOutputGate(enc, attn_ctx, BufferSlice.at(scratch_buf, layout.attn_gate), num_tokens * q_dim);
                enc.memoryBarrier();
            }

            try lin.encodeLinear(enc, attn_ctx, lw.w_o, null, sub_out, num_tokens, d, q_dim);
            enc.memoryBarrier();
            if (use_tok_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                try kernels.encodeResidualAddRmsNormToF16(enc, tok_in, sub_out, lw.ffn_norm, mid, x_f16, num_tokens, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, ffn_gate, num_tokens, cfg.d_ff, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, ffn_up, num_tokens, cfg.d_ff, d);
                if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 2;
                enc.memoryBarrier();
                try kernels.encodeSiluMulToF16(enc, ffn_gate, ffn_up, x_f16, num_tokens * cfg.d_ff);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, sub_out, num_tokens, d, cfg.d_ff);
                if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();
            } else {
                try kernels.encodeResidualAddRmsNorm(enc, tok_in, sub_out, lw.ffn_norm, mid, normed, num_tokens, d, cfg.norm_eps);
                enc.memoryBarrier();
                try lin.encodeLinear(enc, normed, lw.w_gate, null, ffn_gate, num_tokens, cfg.d_ff, d);
                try lin.encodeLinear(enc, normed, lw.w_up, null, ffn_up, num_tokens, cfg.d_ff, d);
                enc.memoryBarrier();
                try kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, num_tokens * cfg.d_ff);
                enc.memoryBarrier();
                try lin.encodeLinear(enc, ffn_gate, lw.w_down, null, sub_out, num_tokens, d, cfg.d_ff);
                enc.memoryBarrier();
            }
            try kernels.encodeResidualAdd(enc, mid, sub_out, tok_out, num_tokens * d);
            enc.memoryBarrier();
        }
    }

    const last_pref_h_off = if (dec0_layers % 2 == 1) layout.h_pref_a else layout.h_pref_b;
    const last_tok_h = if (dec0_layers % 2 == 1) h_tok_a else h_tok_b;
    if (out_prefix0_last) |dst_p0| {
        const p0_off = last_pref_h_off + @as(u64, @intCast((r_1 - 1) * d)) * @sizeOf(f32);
        try kernels.encodeRmsNorm(enc, BufferSlice.at(scratch_buf, p0_off), stack.finalNorm(), dst_p0, 1, d, cfg.norm_eps);
        enc.memoryBarrier();
    }
    if (num_tokens > 0) {
        if (out_tokens) |dst_tok| {
            try kernels.encodeRmsNorm(enc, last_tok_h, stack.finalNorm(), dst_tok, num_tokens, d, cfg.norm_eps);
            enc.memoryBarrier();
        }
    }
}

const StateBufferLayout = struct {
    active_rec_offsets: [MAX_LEVELS]u64,
    active_conv_offsets: [MAX_LEVELS]u64,
    active_token_rec_offset: u64,
    total_bytes: usize,

    fn plan(cfg: *const PhotonConfig) RuntimeError!StateBufferLayout {
        var planner = ArenaPlanner{};
        var rec_offs: [MAX_LEVELS]u64 = @splat(0);
        var conv_offs: [MAX_LEVELS]u64 = @splat(0);

        for (0..cfg.num_levels) |lvl| {
            rec_offs[lvl] = try planner.reserveFloats(cfg.d_model);
        }
        for (0..cfg.num_levels) |lvl| {
            conv_offs[lvl] = try planner.reserveFloats(cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl));
        }
        const token_rec_off = try planner.reserveFloats(cfg.d0Dec());

        return .{
            .active_rec_offsets = rec_offs,
            .active_conv_offsets = conv_offs,
            .active_token_rec_offset = token_rec_off,
            .total_bytes = planner.totalBytes(),
        };
    }
};

const DecodeArenaLayout = struct {
    tf: TransformerScratchLayout,
    agg: u64,
    enc_vec: u64,
    chunk_normed: u64,
    x0_buf: u64,
    local_in: u64,
    local_out: u64,
    step_vec: u64,
    meta_prev_a: u64,
    meta_prev_b: u64,
    meta_combined: u64,
    f16_scratch: u64,
    has_f16_scratch: bool,
    hint8_scratch: Hint8ScratchOffsets = .{},
    recall_emb: u64 = 0,
    has_recall: bool = false,
    indexer_q: u64 = 0,
    has_indexer: bool = false,
    argmax_vals: u64 = 0,
    argmax_idxs: u64 = 0,
    fused_token_recs: u64 = 0,
    total_bytes: usize,

    fn plan(
        cfg: *const PhotonConfig,
        mode: GenerationMode,
        meta_size: usize,
        precision: WeightPrecision,
        has_hint8: bool,
        effective_sparse_recall_k: u32,
    ) RuntimeError!DecodeArenaLayout {
        var max_local_win: usize = 1;
        var max_flat_in: usize = 1;
        for (0..cfg.num_levels) |lvl| {
            const win = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            if (win > max_local_win) max_local_win = win;
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (flat_in > max_flat_in) max_flat_in = flat_in;
        }

        const max_meta_chunks: usize = if (mode == .hier_gen_meta)
            @max(meta_size / cfg.chunk_sizes[0], 1)
        else
            1;
        const recall_max_rows: usize = @as(usize, effective_sparse_recall_k) * 2 * meta_size;
        const max_decode_seq = @max(@max(max_local_win, max_meta_chunks), recall_max_rows);
        const max_tok_chunk = if (mode == .hier_gen_meta) meta_size else cfg.chunk_sizes[0];
        const max_meta_vecs = if (mode == .hier_gen_meta) @max(meta_size, 1) else 1;
        const max_vec_dim = @max(cfg.d_model, cfg.d_0_enc);

        var planner = ArenaPlanner{};
        const tf = try TransformerScratchLayout.reserveWithSplitK(&planner, cfg, max_decode_seq, photon_kernels.SPLITK_MAX_SPLITS);
        const agg = try planner.reserveFloats(max_meta_chunks * cfg.d_model);
        const enc_vec = try planner.reserveFloats(max_meta_chunks * cfg.d_model);
        const chunk_normed = try planner.reserveFloats(max_meta_chunks * max_flat_in);
        const x0_buf = try planner.reserveFloats(max_tok_chunk * cfg.d_0_enc);
        const local_in = try planner.reserveFloats(max_local_win * cfg.d_model);
        const local_out = try planner.reserveFloats(max_local_win * cfg.d_model);
        const step_vec = try planner.reserveFloats(cfg.d_model);

        const meta_prev_a = if (mode == .hier_gen_meta)
            try planner.reserveFloats(max_meta_vecs * max_vec_dim)
        else
            0;
        const meta_prev_b = if (mode == .hier_gen_meta)
            try planner.reserveFloats(max_meta_vecs * max_vec_dim)
        else
            0;
        const meta_combined = if (mode == .hier_gen_meta)
            try planner.reserveFloats(max_meta_vecs * max_vec_dim)
        else
            0;

        const need_f16 = precision == .i8_row_f16;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const max_layer_in = @max(cfg.d_model, @max(q_dim, cfg.d_ff));
        const f16_scratch = if (need_f16) blk: {
            const max_f16_elems = @max(max_decode_seq * max_layer_in, max_meta_chunks * max_flat_in);
            break :blk try planner.reserveHalfs(max_f16_elems);
        } else 0;
        const hint8_scratch = try Hint8ScratchOffsets.reserve(&planner, has_hint8, max_decode_seq, max_layer_in, max_meta_chunks * max_flat_in);

        const d_0_dec = cfg.d0Dec();
        const has_recall = recall_max_rows > 0;
        const recall_emb = if (has_recall) try planner.reserveFloats(recall_max_rows * d_0_dec) else 0;
        const has_indexer = effective_sparse_recall_k > 0;
        const indexer_q = if (has_indexer) try planner.reserveFloats(@intCast(cfg.lightning_indexer_dim)) else 0;
        const argmax_vals = try planner.reserveFloats(photon_kernels.ARGMAX_MAX_BLOCKS);
        const argmax_idxs = try planner.reserveFloats(photon_kernels.ARGMAX_MAX_BLOCKS);
        const fused_token_recs = try planner.reserveFloats(MetalSession.MAX_FUSED_GREEDY_STEPS * d_0_dec);

        return .{
            .tf = tf,
            .agg = agg,
            .enc_vec = enc_vec,
            .chunk_normed = chunk_normed,
            .x0_buf = x0_buf,
            .local_in = local_in,
            .local_out = local_out,
            .step_vec = step_vec,
            .meta_prev_a = meta_prev_a,
            .meta_prev_b = meta_prev_b,
            .meta_combined = meta_combined,
            .f16_scratch = f16_scratch,
            .has_f16_scratch = need_f16,
            .hint8_scratch = hint8_scratch,
            .recall_emb = recall_emb,
            .has_recall = has_recall,
            .indexer_q = indexer_q,
            .has_indexer = has_indexer,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .fused_token_recs = fused_token_recs,
            .total_bytes = planner.totalBytes(),
        };
    }
};

/// Hardware-native Apple Silicon Metal PHOTON inference engine supporting `.hier_gen`,
/// `.hier_gen_meta`, and `.rec_gen` for arbitrary `L >= 1` and uniform/nonuniform `C_l`.
///
/// Key invariants:
/// - Batched command-buffer submission (`1` command buffer per prefill and per decode step, `<= 2`).
/// - Strictly bounded private GPU local decoder KV caches (`<= R_l + C_l - 1`) and persistent
///   private GPU coarse encoder KV caches (`O(T / B)`).
/// - Physical lower-encoder release in `.rec_gen` (`enc_kv[0..L-2]` and `open_enc_states[1..L-1]`
///   freed immediately post-prefill unless `retain_encoder_for_multiturn = true`), with `0`
///   post-prefill lower-encoder GPU dispatches.
pub const MetalSession = struct {
    /// Maximum autoregressive greedy steps fused into ONE Metal CommandBuffer in `generate()`.
    pub const MAX_FUSED_GREEDY_STEPS: usize = 16;

    /// Incremental state for chunked prefill (`beginChunkedPrefill` / `stepPrefillChunk`),
    /// allowing `ConcurrentScheduler` to interleave decode ticks between `B`-aligned prefill chunks.
    pub const ChunkedPrefillState = struct {
        prompt: []u32,
        prompt_tok_buf: ?Buffer = null,
        enc_out_bufs: [MAX_LEVELS]?Buffer = @splat(null),
        q_counts: [MAX_LEVELS + 1]usize = @splat(0),
        r_counts: [MAX_LEVELS]usize = @splat(0),
        q_match: [MAX_LEVELS + 1]usize = @splat(0),
        effective_match_len: usize = 0,
        aligned_len: usize = 0,
        encoded_aligned_tokens: usize = 0,
        capture_prefix_out: ?*?MetalPrefixSnapshot = null,

        pub fn deinit(self: *ChunkedPrefillState, allocator: std.mem.Allocator) void {
            for (0..MAX_LEVELS) |lvl| {
                if (self.enc_out_bufs[lvl]) |*b| {
                    b.deinit();
                    self.enc_out_bufs[lvl] = null;
                }
            }
            if (self.prompt_tok_buf) |*b| {
                b.deinit();
                self.prompt_tok_buf = null;
            }
            if (self.prompt.len > 0) {
                allocator.free(self.prompt);
                self.prompt = &.{};
            }
        }
    };

    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    owned_int8_kernels: ?Int8KernelLib,
    gdn_kernels: ?GdnKernelLib = null,
    gdn_zero_buf: ?Buffer = null,
    owned_vision_kernels: ?VisionKernelLib,
    weights: *const MetalPhotonWeights,
    config: SessionConfig,
    kv_precision: KvPrecision = .f32,
    sampler: generation.Sampler,
    penalty_state: generation.TokenPenaltyState = .{},
    chunked_prefill: ?ChunkedPrefillState = null,
    counters: GenerationCounters,
    profiler: Profiler,
    gpu_stats: MetalGpuStats,

    cum_strides: [MAX_LEVELS + 1]usize,

    // Strictly private GPU KV caches
    enc_kv: []MetalKvCache,
    dec_kv: []MetalKvCache,
    // O(1) bounded private GPU token ring buffer for dec[1] split-region SWA (W + 1 slots)
    swa_kv: MetalKvCache,
    // Private GPU GDN recurrent state buffers (0 bytes allocated for homogeneous stacks)
    enc_gdn: []MetalGdnStackState,
    dec_gdn: []MetalGdnStackState,
    swa_gdn: MetalGdnStackState,
    swa_tokens_written: usize,
    active_dec0_chunk_idx: usize,

    // Optional O(1) ephemeral sparse fine-block recall buffer & raw u32 token history (ADR-0006)
    effective_sparse_recall_k: u32 = 0,
    recall_kv: ?MetalKvCache = null,
    history_tokens: std.ArrayList(u32) = .empty,
    pending_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    pending_recall_count: usize = 0,
    resident_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    resident_recall_count: usize = 0,
    recall_dedup_enabled: bool = true,
    last_used_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    last_used_recall_count: usize = 0,
    recall_kv_dirty: bool = false,
    recall_scores_pending_meta_g: usize = 0,
    recall_scores_readback: ?Buffer = null,
    recall_tok_buf: ?Buffer = null,
    recall_rope_buf: ?Buffer = null,
    recall_dst_slot_buf: ?Buffer = null,
    // Optional O(T/B) private GPU Lightning Indexer key cache (ADR-0007)
    indexer_k_buf: ?Buffer = null,
    indexer_k_len: usize = 0,

    // Host open-token bookkeeping
    open_tokens: []u32,
    open_tokens_len: usize,

    // Private GPU open partial encoder states (`[0]` unused, `[1..L-1]` freed on RecGen release)
    open_enc_states: []?Buffer,
    open_enc_counts: [MAX_LEVELS]usize,

    // Host unencoded meta-context tokens (only allocated in `.hier_gen_meta`)
    meta_pending_tokens: []u32,
    meta_pending_len: usize,

    // Private GPU RecGen bottleneck buffer (`[C_L, bottleneck_dim]`, only allocated in `.rec_gen`)
    open_bottleneck: ?Buffer,
    open_bottleneck_len: usize,

    // Persistent private GPU active states (`active_rec_state`, `active_conv_prefix`, `active_token_rec`)
    state_layout: StateBufferLayout,
    state_buf: Buffer,

    // Persistent private GPU decode scratch arena (zero allocations per `stepToken`)
    decode_layout: DecodeArenaLayout,
    decode_arena: Buffer,

    // Shared staging buffers for fast token upload, GPU argmax token ring, and logits readback
    token_staging: Buffer,
    token_staging_cap: usize,
    greedy_tok_buf: Buffer,
    has_gpu_argmax_tok: bool,
    logits_readback: Buffer,

    // Host Convention-P next-token logits `[V]`
    last_logits: []f32,

    // Optional per-step logit processor (e.g., constrained JSON/tool-call masking)
    logit_processor: ?generation.LogitProcessor = null,
    // Number of prompt tokens served from coarse prefix cache in the most recent prefill
    last_prefill_cached_tokens: usize = 0,

    // Retained token history for explicit counted multi-turn RecGen fallback only
    retained_tokens: std.ArrayList(u32),

    // Residency tracking for RecGen lower-encoder release
    lower_encoders_released: bool,
    lower_encoder_kv_bytes_released: u64,
    lower_encoder_gdn_state_bytes_released: u64 = 0,
    lower_encoder_open_state_bytes_released: u64,

    is_prefilled: bool,
    cancelled: bool,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        weights: *const MetalPhotonWeights,
        config: SessionConfig,
    ) RuntimeError!MetalSession {
        return initWithKvPrecision(allocator, device, kernels, null, weights, config, .f32);
    }

    pub fn initWithInt8Kernels(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        borrowed_int8_kernels: ?*const Int8KernelLib,
        weights: *const MetalPhotonWeights,
        config: SessionConfig,
    ) RuntimeError!MetalSession {
        return initWithKvPrecision(allocator, device, kernels, borrowed_int8_kernels, weights, config, .f32);
    }

    pub fn initWithKvPrecision(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        borrowed_int8_kernels: ?*const Int8KernelLib,
        weights: *const MetalPhotonWeights,
        config: SessionConfig,
        kv_precision: KvPrecision,
    ) RuntimeError!MetalSession {
        const cfg = &weights.config;
        try cfg.validate();

        if (config.mode == .rec_gen and cfg.num_levels == 1 and cfg.d_0_enc != cfg.d0Dec()) {
            return error.RecGenUnsupportedForDimMismatch;
        }
        if (config.eos_token_id) |eos| {
            if (eos >= cfg.vocab_size) return error.InvalidSessionConfig;
        }
        const effective_sparse_recall_k: u32 = if (config.sparse_recall_top_k_override) |ov|
            ov
        else
            cfg.sparse_recall_top_k;
        if (effective_sparse_recall_k > photon.MAX_SPARSE_RECALL_K) return error.InvalidSessionConfig;
        if (config.top_logprobs > generation.MAX_TOP_LOGPROBS) return error.InvalidSessionConfig;
        if (config.top_logprobs > 0 and !config.return_logprobs) return error.InvalidSessionConfig;

        var owned_int8: ?Int8KernelLib = if ((weights.precision.isQuantizedI8() or weights.has_hint8_weights) and borrowed_int8_kernels == null)
            try Int8KernelLib.init(device)
        else
            null;
        errdefer if (owned_int8) |*ik| ik.deinit();

        var owned_gdn: ?GdnKernelLib = if (cfg.isHeterogeneous())
            try GdnKernelLib.init(device)
        else
            null;
        errdefer if (owned_gdn) |*gk| gk.deinit();

        var gdn_zero_buf: ?Buffer = if (cfg.hasAnyGdnLayer())
            try allocGdnZeroBuffer(device, cfg)
        else
            null;
        errdefer if (gdn_zero_buf) |*zb| zb.deinit();

        const sampler = try generation.Sampler.init(config.sampling);
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        var cum_strides: [MAX_LEVELS + 1]usize = @splat(0);
        cum_strides[0] = 1;
        for (1..num_levels + 1) |l| {
            cum_strides[l] = try cfg.cumStride(l);
        }
        const meta_size = cum_strides[num_levels];

        const enc_kv = try allocator.alloc(MetalKvCache, num_levels);
        var enc_init: usize = 0;
        errdefer {
            for (enc_kv[0..enc_init]) |*c| c.deinit();
            allocator.free(enc_kv);
        }
        for (0..num_levels) |lvl| {
            const cap = config.max_context_tokens / cum_strides[lvl + 1];
            enc_kv[lvl] = try MetalKvCache.initWithPrecision(device, cfg.encLayersAt(lvl), cfg.n_kv_heads, cfg.head_dim, cap, kv_precision);
            enc_init += 1;
        }

        const dec_kv = try allocator.alloc(MetalKvCache, num_levels);
        var dec_init: usize = 0;
        errdefer {
            for (dec_kv[0..dec_init]) |*c| c.deinit();
            allocator.free(dec_kv);
        }
        for (0..num_levels) |lvl| {
            const local_cap = if (lvl == 0)
                cfg.prefix_lens[0]
            else
                cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            dec_kv[lvl] = try MetalKvCache.init(device, cfg.decLayersAt(lvl), cfg.n_kv_heads, cfg.head_dim, local_cap);
            dec_init += 1;
        }

        const swa_ring_cap: usize = @as(usize, cfg.local_swa_window) + 1;
        var swa_kv = try MetalKvCache.init(device, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, swa_ring_cap);
        errdefer swa_kv.deinit();

        const enc_gdn = try allocator.alloc(MetalGdnStackState, num_levels);
        var enc_gdn_init: usize = 0;
        errdefer {
            for (enc_gdn[0..enc_gdn_init]) |*g| g.deinit();
            allocator.free(enc_gdn);
        }
        for (0..num_levels) |lvl| {
            enc_gdn[lvl] = try MetalGdnStackState.init(device, cfg, cfg.encLayersAt(lvl), cfg.enc_gdn_mask[lvl]);
            enc_gdn_init += 1;
        }

        const dec_gdn = try allocator.alloc(MetalGdnStackState, num_levels);
        var dec_gdn_init: usize = 0;
        errdefer {
            for (dec_gdn[0..dec_gdn_init]) |*g| g.deinit();
            allocator.free(dec_gdn);
        }
        for (0..num_levels) |lvl| {
            // Level-0 (dec[1]) ephemeral prefixes are stateless and tokens use `swa_gdn`.
            const mask = if (lvl == 0) 0 else cfg.dec_gdn_mask[lvl];
            dec_gdn[lvl] = try MetalGdnStackState.init(device, cfg, cfg.decLayersAt(lvl), mask);
            dec_gdn_init += 1;
        }

        var swa_gdn = try MetalGdnStackState.init(device, cfg, cfg.decLayersAt(0), cfg.dec_gdn_mask[0]);
        errdefer swa_gdn.deinit();

        const recall_cap: usize = @as(usize, effective_sparse_recall_k) * meta_size;
        var recall_kv: ?MetalKvCache = if (recall_cap > 0)
            try MetalKvCache.init(device, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, recall_cap)
        else
            null;
        errdefer if (recall_kv) |*rkv| rkv.deinit();

        var recall_scores_readback: ?Buffer = if (effective_sparse_recall_k > 0 and enc_kv[top_lvl].capacity > 0)
            try device.allocShared(enc_kv[top_lvl].capacity * @sizeOf(f32))
        else
            null;
        errdefer if (recall_scores_readback) |*b| b.deinit();

        var recall_tok_buf: ?Buffer = if (recall_cap > 0)
            try device.allocShared(recall_cap * 2 * @sizeOf(u32))
        else
            null;
        errdefer if (recall_tok_buf) |*b| b.deinit();

        var recall_rope_buf: ?Buffer = if (effective_sparse_recall_k > 0)
            try device.allocShared(@as(usize, effective_sparse_recall_k) * @sizeOf(u32))
        else
            null;
        errdefer if (recall_rope_buf) |*b| b.deinit();

        var recall_dst_slot_buf: ?Buffer = if (effective_sparse_recall_k > 0)
            try device.allocShared(@as(usize, effective_sparse_recall_k) * @sizeOf(u32))
        else
            null;
        errdefer if (recall_dst_slot_buf) |*b| b.deinit();

        var indexer_k_buf: ?Buffer = if (effective_sparse_recall_k > 0 and enc_kv[top_lvl].capacity > 0)
            try device.allocPrivate(enc_kv[top_lvl].capacity * @as(usize, @intCast(cfg.lightning_indexer_dim)) * @sizeOf(f32))
        else
            null;
        errdefer if (indexer_k_buf) |*b| b.deinit();

        const open_tokens = try allocator.alloc(u32, cfg.chunk_sizes[0]);
        errdefer allocator.free(open_tokens);
        @memset(open_tokens, 0);

        const open_enc_states = try allocator.alloc(?Buffer, num_levels);
        var open_enc_init: usize = 0;
        errdefer {
            for (open_enc_states[0..open_enc_init]) |*maybe_b| {
                if (maybe_b.*) |*b| b.deinit();
            }
            allocator.free(open_enc_states);
        }
        for (0..num_levels) |lvl| {
            if (lvl == 0) {
                open_enc_states[lvl] = null;
            } else {
                const bytes = try checkedFloatBytes(cfg.chunk_sizes[lvl] * d_model);
                open_enc_states[lvl] = try device.allocPrivate(@intCast(bytes));
            }
            open_enc_init += 1;
        }

        const meta_pending_tokens: []u32 = if (config.mode == .hier_gen_meta) blk: {
            const buf = try allocator.alloc(u32, meta_size);
            @memset(buf, 0);
            break :blk buf;
        } else &.{};
        errdefer if (meta_pending_tokens.len > 0) allocator.free(meta_pending_tokens);

        const bottleneck_dim: usize = if (num_levels == 1) d_0_dec else d_model;
        var open_bottleneck: ?Buffer = if (config.mode == .rec_gen) blk: {
            const bytes = try checkedFloatBytes(cfg.chunk_sizes[top_lvl] * bottleneck_dim);
            break :blk try device.allocPrivate(@intCast(bytes));
        } else null;
        errdefer if (open_bottleneck) |*b| b.deinit();

        const state_layout = try StateBufferLayout.plan(cfg);
        var state_buf = try device.allocPrivate(state_layout.total_bytes);
        errdefer state_buf.deinit();

        const decode_layout = try DecodeArenaLayout.plan(cfg, config.mode, meta_size, weights.precision, weights.has_hint8_weights, effective_sparse_recall_k);
        var decode_arena = try device.allocPrivate(decode_layout.total_bytes);
        errdefer decode_arena.deinit();

        const token_staging_cap = @max(if (config.mode == .hier_gen_meta) meta_size else cfg.chunk_sizes[0], 64);
        var token_staging = try device.allocShared(token_staging_cap * @sizeOf(u32));
        errdefer token_staging.deinit();

        var greedy_tok_buf = try device.allocShared((MAX_FUSED_GREEDY_STEPS + 1) * @sizeOf(u32));
        errdefer greedy_tok_buf.deinit();
        @memset(try greedy_tok_buf.asSliceMut(u32), 0);

        var logits_readback = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_readback.deinit();

        // Zero-copy Apple Silicon UMA view directly backed by `.shared` `logits_readback`.
        const last_logits = try logits_readback.asSliceMut(f32);
        @memset(last_logits, 0.0);

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .int8_kernels = borrowed_int8_kernels,
            .owned_int8_kernels = owned_int8,
            .gdn_kernels = owned_gdn,
            .gdn_zero_buf = gdn_zero_buf,
            .owned_vision_kernels = null,
            .weights = weights,
            .config = config,
            .kv_precision = kv_precision,
            .sampler = sampler,
            .counters = .{},
            .profiler = Profiler.init(true),
            .gpu_stats = .{},
            .cum_strides = cum_strides,
            .enc_kv = enc_kv,
            .dec_kv = dec_kv,
            .swa_kv = swa_kv,
            .enc_gdn = enc_gdn,
            .dec_gdn = dec_gdn,
            .swa_gdn = swa_gdn,
            .swa_tokens_written = 0,
            .active_dec0_chunk_idx = 0,
            .effective_sparse_recall_k = effective_sparse_recall_k,
            .recall_kv = recall_kv,
            .history_tokens = .empty,
            .pending_recall_blocks = @splat(0),
            .pending_recall_count = 0,
            .resident_recall_blocks = @splat(0),
            .resident_recall_count = 0,
            .recall_dedup_enabled = true,
            .recall_kv_dirty = false,
            .recall_scores_pending_meta_g = 0,
            .recall_scores_readback = recall_scores_readback,
            .recall_tok_buf = recall_tok_buf,
            .recall_rope_buf = recall_rope_buf,
            .recall_dst_slot_buf = recall_dst_slot_buf,
            .indexer_k_buf = indexer_k_buf,
            .indexer_k_len = 0,
            .open_tokens = open_tokens,
            .open_tokens_len = 0,
            .open_enc_states = open_enc_states,
            .open_enc_counts = @splat(0),
            .meta_pending_tokens = meta_pending_tokens,
            .meta_pending_len = 0,
            .open_bottleneck = open_bottleneck,
            .open_bottleneck_len = 0,
            .state_layout = state_layout,
            .state_buf = state_buf,
            .decode_layout = decode_layout,
            .decode_arena = decode_arena,
            .token_staging = token_staging,
            .token_staging_cap = token_staging_cap,
            .greedy_tok_buf = greedy_tok_buf,
            .has_gpu_argmax_tok = false,
            .logits_readback = logits_readback,
            .last_logits = last_logits,
            .retained_tokens = .empty,
            .lower_encoders_released = false,
            .lower_encoder_kv_bytes_released = 0,
            .lower_encoder_open_state_bytes_released = 0,
            .is_prefilled = false,
            .cancelled = false,
        };
    }

    pub fn deinit(self: *MetalSession) void {
        self.deinitChunkedPrefill();
        self.penalty_state.deinit(self.allocator);
        for (self.enc_kv) |*c| c.deinit();
        self.allocator.free(self.enc_kv);

        for (self.dec_kv) |*c| c.deinit();
        self.allocator.free(self.dec_kv);

        self.swa_kv.deinit();
        for (self.enc_gdn) |*g| g.deinit();
        self.allocator.free(self.enc_gdn);
        for (self.dec_gdn) |*g| g.deinit();
        self.allocator.free(self.dec_gdn);
        self.swa_gdn.deinit();
        if (self.gdn_zero_buf) |*zb| zb.deinit();
        if (self.recall_kv) |*rkv| rkv.deinit();
        if (self.recall_scores_readback) |*b| b.deinit();
        if (self.recall_tok_buf) |*b| b.deinit();
        if (self.recall_rope_buf) |*b| b.deinit();
        if (self.recall_dst_slot_buf) |*b| b.deinit();
        if (self.indexer_k_buf) |*b| b.deinit();
        self.history_tokens.deinit(self.allocator);

        self.allocator.free(self.open_tokens);

        for (self.open_enc_states) |*maybe_b| {
            if (maybe_b.*) |*b| b.deinit();
        }
        self.allocator.free(self.open_enc_states);

        if (self.meta_pending_tokens.len > 0) self.allocator.free(self.meta_pending_tokens);
        if (self.open_bottleneck) |*b| b.deinit();

        self.state_buf.deinit();
        self.decode_arena.deinit();
        self.token_staging.deinit();
        self.greedy_tok_buf.deinit();
        self.logits_readback.deinit();

        if (self.owned_int8_kernels) |*ik| ik.deinit();
        if (self.gdn_kernels) |*gk| gk.deinit();
        if (self.owned_vision_kernels) |*vk| vk.deinit();

        self.retained_tokens.deinit(self.allocator);
    }

    fn deinitChunkedPrefill(self: *MetalSession) void {
        if (self.chunked_prefill) |*st| {
            st.deinit(self.allocator);
            self.chunked_prefill = null;
        }
    }

    pub fn isChunkedPrefillActive(self: *const MetalSession) bool {
        return self.chunked_prefill != null;
    }

    /// True iff this session can use the ultra-fast GPU `argmax_f32` path without copying
    /// FP32 logits to host for penalties, stochastic sampling, raw `logprobs`, or logit masking.
    pub fn canUseGpuArgmax(self: *const MetalSession) bool {
        return self.config.sampling.mode == .greedy and
            self.sampler.config.mode == .greedy and
            !self.config.sampling.hasPenalties() and
            !self.sampler.config.hasPenalties() and
            !self.config.return_logprobs and
            self.logit_processor == null;
    }

    fn int8Lib(self: *const MetalSession) ?*const Int8KernelLib {
        if (self.int8_kernels) |k| return k;
        if (self.owned_int8_kernels) |*k| return k;
        return null;
    }

    fn gdnLib(self: *const MetalSession) ?*const GdnKernelLib {
        if (self.gdn_kernels) |*k| return k;
        return null;
    }

    fn gdnZeroBuf(self: *const MetalSession) ?*const Buffer {
        if (self.gdn_zero_buf) |*b| return b;
        return null;
    }

    fn decodeLinearContext(self: *MetalSession) LinearContext {
        return .{
            .kernels = self.kernels,
            .int8 = self.int8Lib(),
            .gdn = self.gdnLib(),
            .gdn_zero_buf = self.gdnZeroBuf(),
            .precision = self.weights.precision,
            .f16_scratch = if (self.decode_layout.has_f16_scratch)
                BufferSlice.at(&self.decode_arena, self.decode_layout.f16_scratch)
            else
                null,
            .hint8_scratch = self.decode_layout.hint8_scratch.bind(&self.decode_arena),
            .gpu_stats = &self.gpu_stats,
        };
    }

    pub fn modelConfig(self: *const MetalSession) *const PhotonConfig {
        return &self.weights.config;
    }

    pub fn cumStride(self: *const MetalSession, level_1based: usize) usize {
        std.debug.assert(level_1based <= self.weights.config.num_levels);
        return self.cum_strides[level_1based];
    }

    fn activeRecSlice(self: *const MetalSession, lvl: usize) BufferSlice {
        return BufferSlice.at(&self.state_buf, self.state_layout.active_rec_offsets[lvl]);
    }

    fn activeConvSlice(self: *const MetalSession, lvl: usize) BufferSlice {
        return BufferSlice.at(&self.state_buf, self.state_layout.active_conv_offsets[lvl]);
    }

    fn activeTokenRecSlice(self: *const MetalSession) BufferSlice {
        return BufferSlice.at(&self.state_buf, self.state_layout.active_token_rec_offset);
    }

    fn recordCommandTiming(self: *MetalSession, sample: TimingSample, is_prefill: bool, cmds_this_op: u32) void {
        if (is_prefill) {
            self.gpu_stats.prefill_command_buffers += 1;
        } else {
            self.gpu_stats.decode_command_buffers += 1;
            if (cmds_this_op > self.gpu_stats.max_command_buffers_per_step) {
                self.gpu_stats.max_command_buffers_per_step = cmds_this_op;
            }
        }
        self.gpu_stats.total_dispatches += sample.dispatch_count;
        self.gpu_stats.total_gpu_ns += sample.gpu_duration_ns;
        self.gpu_stats.total_host_encode_ns += sample.host_encode_ns;
        self.gpu_stats.total_host_submit_to_complete_ns += sample.host_submit_to_complete_ns;
        if (sample.gpu_timestamps_valid) {
            self.gpu_stats.valid_gpu_timestamp_samples += 1;
        }
    }

    /// Physically releases lower-level private GPU encoder KV caches `enc_kv[0..L-2]` and
    /// open encoder state buffers `open_enc_states[1..L-1]` for RecGen (PHOTON_SPEC §5.1 Step 3 & §6.4).
    /// Idempotent and isolated to this session.
    pub fn releaseLowerEncoders(self: *MetalSession) MetalSessionReleaseReport {
        const num_levels = self.weights.config.num_levels;
        const tracked_before = self.device.accounting.totalAllocatedBytes();
        const driver_before = self.device.driverCurrentAllocatedBytes();

        var report = MetalSessionReleaseReport{
            .tracked_allocated_before = tracked_before,
            .tracked_allocated_after = tracked_before,
            .driver_allocated_before = driver_before,
            .driver_allocated_after = driver_before,
        };

        if (num_levels > 1) {
            for (0..num_levels - 1) |lvl| {
                report.kv_logical_bytes_released += self.enc_kv[lvl].bufferLogicalBytes();
                report.kv_allocated_bytes_released += self.enc_kv[lvl].allocatedBytes();
                self.enc_kv[lvl].release();

                report.gdn_state_logical_bytes_released += self.enc_gdn[lvl].bufferLogicalBytes();
                report.gdn_state_allocated_bytes_released += self.enc_gdn[lvl].allocatedBytes();
                self.enc_gdn[lvl].release();
            }
            for (1..num_levels) |lvl| {
                if (self.open_enc_states[lvl]) |*b| {
                    report.open_state_logical_bytes_released += b.logical_bytes;
                    report.open_state_allocated_bytes_released += b.allocated_bytes;
                    b.deinit();
                    self.open_enc_states[lvl] = null;
                }
                self.open_enc_counts[lvl] = 0;
            }
        }

        self.retained_tokens.clearAndFree(self.allocator);
        self.lower_encoders_released = true;
        self.lower_encoder_kv_bytes_released += report.kv_allocated_bytes_released;
        self.lower_encoder_gdn_state_bytes_released += report.gdn_state_allocated_bytes_released;
        self.lower_encoder_open_state_bytes_released += report.open_state_allocated_bytes_released;

        report.tracked_allocated_after = self.device.accounting.totalAllocatedBytes();
        report.driver_allocated_after = self.device.driverCurrentAllocatedBytes();
        return report;
    }

    /// Releases both session-local lower encoder GPU KV caches AND `weights.lower_encoder_group`.
    pub fn releaseLowerEncodersAndWeights(
        self: *MetalSession,
        weights: *MetalPhotonWeights,
    ) MetalFullReleaseReport {
        std.debug.assert(self.weights == weights);
        const sess_rep = self.releaseLowerEncoders();
        const weight_rep = weights.releaseLowerEncoders();
        return .{
            .session = sess_rep,
            .weights = weight_rep,
        };
    }

    /// Dual Post-Prefill Release (ADR-0001 §2.5): physically frees BOTH `vision_tower_group`
    /// AND `lower_encoder_group` + session lower-encoder KV caches (`KV^(1..L-1)`).
    /// Post-release decode runs with `0` vision dispatches and `0` lower-encoder dispatches,
    /// and subsequent image prefill fails explicitly with `error.VisionTowerReleased`.
    pub fn releaseVisionAndLowerEncoders(
        self: *MetalSession,
        weights: *MetalPhotonWeights,
    ) MetalDualReleaseReport {
        std.debug.assert(self.weights == weights);
        const vis_rep = weights.releaseVisionTower();
        const sess_rep = self.releaseLowerEncoders();
        const weight_rep = weights.releaseLowerEncoders();
        return .{
            .vision = vis_rep,
            .session = sess_rep,
            .weights = weight_rep,
        };
    }

    /// Resets all GPU KV caches, open chunk state, sampler RNG, and counters so post-reset
    /// execution matches a freshly constructed session. Re-allocates any GPU buffers released
    /// by `cancel()` or `releaseLowerEncoders()`.
    pub fn reset(self: *MetalSession) RuntimeError!void {
        self.deinitChunkedPrefill();
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;

        for (self.enc_kv) |*c| {
            try c.ensureAllocated(self.device);
            c.reset();
        }
        for (self.dec_kv) |*c| {
            try c.ensureAllocated(self.device);
            c.reset();
        }
        try self.swa_kv.ensureAllocated(self.device);
        self.swa_kv.reset();
        for (self.enc_gdn) |*g| {
            try g.ensureAllocated(self.device);
            g.reset();
        }
        for (self.dec_gdn) |*g| {
            try g.ensureAllocated(self.device);
            g.reset();
        }
        try self.swa_gdn.ensureAllocated(self.device);
        self.swa_gdn.reset();
        if (self.recall_kv) |*rkv| {
            try rkv.ensureAllocated(self.device);
            rkv.reset();
        }
        if (self.effective_sparse_recall_k > 0 and self.enc_kv[num_levels - 1].capacity > 0 and self.indexer_k_buf == null) {
            self.indexer_k_buf = try self.device.allocPrivate(
                self.enc_kv[num_levels - 1].capacity * @as(usize, @intCast(cfg.lightning_indexer_dim)) * @sizeOf(f32),
            );
        }
        self.indexer_k_len = 0;
        self.history_tokens.clearRetainingCapacity();
        self.pending_recall_blocks = @splat(0);
        self.pending_recall_count = 0;
        self.resident_recall_blocks = @splat(0);
        self.resident_recall_count = 0;
        self.last_used_recall_blocks = @splat(0);
        self.last_used_recall_count = 0;
        self.recall_kv_dirty = false;
        self.recall_scores_pending_meta_g = 0;
        self.swa_tokens_written = 0;
        self.active_dec0_chunk_idx = 0;

        @memset(self.open_tokens, 0);
        self.open_tokens_len = 0;

        for (1..num_levels) |lvl| {
            if (self.open_enc_states[lvl] == null) {
                const bytes = try checkedFloatBytes(cfg.chunk_sizes[lvl] * cfg.d_model);
                self.open_enc_states[lvl] = try self.device.allocPrivate(@intCast(bytes));
            }
        }
        self.open_enc_counts = @splat(0);

        if (self.meta_pending_tokens.len > 0) @memset(self.meta_pending_tokens, 0);
        self.meta_pending_len = 0;
        self.open_bottleneck_len = 0;
        self.has_gpu_argmax_tok = false;
        @memset(self.last_logits, 0.0);

        self.retained_tokens.clearRetainingCapacity();
        self.lower_encoders_released = false;
        self.lower_encoder_kv_bytes_released = 0;
        self.lower_encoder_gdn_state_bytes_released = 0;
        self.lower_encoder_open_state_bytes_released = 0;

        self.sampler.reset();
        self.penalty_state.clearRetainingCapacity();
        self.counters.reset();
        self.last_prefill_cached_tokens = 0;
        self.is_prefilled = false;
        self.cancelled = false;
    }

    pub fn setLogitProcessor(self: *MetalSession, processor: ?generation.LogitProcessor) void {
        self.logit_processor = processor;
        if (processor != null) {
            self.has_gpu_argmax_tok = false;
        }
    }

    /// Cancels the session and immediately releases all per-session GPU KV buffers without
    /// affecting any other session (PHOTON_SPEC §6.3).
    pub fn cancel(self: *MetalSession) void {
        self.deinitChunkedPrefill();
        self.cancelled = true;
        self.is_prefilled = false;
        for (self.enc_kv) |*c| c.release();
        for (self.dec_kv) |*c| c.release();
        self.swa_kv.release();
        for (self.enc_gdn) |*g| g.release();
        for (self.dec_gdn) |*g| g.release();
        self.swa_gdn.release();
        if (self.recall_kv) |*rkv| rkv.release();
        if (self.indexer_k_buf) |*b| {
            b.deinit();
            self.indexer_k_buf = null;
        }
        self.indexer_k_len = 0;
        self.history_tokens.clearAndFree(self.allocator);
        self.pending_recall_blocks = @splat(0);
        self.pending_recall_count = 0;
        self.resident_recall_blocks = @splat(0);
        self.resident_recall_count = 0;
        self.last_used_recall_blocks = @splat(0);
        self.last_used_recall_count = 0;
        self.recall_kv_dirty = false;
        self.recall_scores_pending_meta_g = 0;
        self.swa_tokens_written = 0;
        self.active_dec0_chunk_idx = 0;
        self.open_tokens_len = 0;
        self.open_enc_counts = @splat(0);
        self.meta_pending_len = 0;
        self.open_bottleneck_len = 0;
        self.has_gpu_argmax_tok = false;
        self.retained_tokens.clearAndFree(self.allocator);
        self.penalty_state.clearAndFree(self.allocator);
    }

    /// Projects a newly committed top-level encoder state `X_{g-1}^(L)` into the Lightning
    /// Indexer key cache `indexer_k_buf[pos]` and query scratch `indexer_q`, then computes
    /// causal ReLU-dot routing scores into `recall_scores_readback` (ADR-0007).
    fn encodeLightningIndexerTopStep(
        self: *MetalSession,
        enc: *ComputeEncoder,
        top_state: BufferSlice,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        if (self.effective_sparse_recall_k == 0) return;
        const k_buf = &(self.indexer_k_buf orelse return);
        const scores_buf = &(self.recall_scores_readback orelse return);
        const top_lvl = cfg.num_levels - 1;
        const pos = self.indexer_k_len;
        if (pos >= self.enc_kv[top_lvl].capacity) return error.ContextLengthExceeded;

        const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
        const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
        const d_h_idx: usize = d_idx / h_idx;
        const k_dst = BufferSlice.at(k_buf, @as(u64, @intCast(pos * d_idx)) * @sizeOf(f32));
        const q_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.indexer_q);

        try self.kernels.encodeLinear(enc, top_state, self.weights.indexerWK(), null, k_dst, 1, d_idx, cfg.d_model);
        try self.kernels.encodeLinear(enc, top_state, self.weights.indexerWQ(), null, q_dst, 1, d_idx, cfg.d_model);
        enc.memoryBarrier();

        self.indexer_k_len = pos + 1;
        try self.kernels.encodeLightningIndexerScores(
            enc,
            q_dst,
            BufferSlice.whole(k_buf),
            self.weights.indexerWHead(),
            BufferSlice.whole(scores_buf),
            1,
            self.indexer_k_len,
            pos,
            h_idx,
            d_h_idx,
            self.indexer_k_len,
        );
        enc.memoryBarrier();
        self.recall_scores_pending_meta_g = self.indexer_k_len;
    }

    fn encodeGreedyArgmaxToSlot(
        self: *const MetalSession,
        enc: *ComputeEncoder,
        slot: usize,
    ) RuntimeError!void {
        if (!self.canUseGpuArgmax()) return;
        const cfg = &self.weights.config;
        try self.kernels.encodeArgmax(
            enc,
            BufferSlice.whole(&self.logits_readback),
            BufferSlice.at(&self.decode_arena, self.decode_layout.argmax_vals),
            BufferSlice.at(&self.decode_arena, self.decode_layout.argmax_idxs),
            BufferSlice.at(&self.greedy_tok_buf, @as(u64, @intCast(slot)) * @sizeOf(u32)),
            cfg.vocab_size,
        );
        enc.memoryBarrier();
    }

    /// Encodes top-down converter + bounded local decoder prefix prefill from `start_lvl` down to `0`
    /// inside an already-open `ComputeEncoder`, ending with `lm_head` -> `logits_readback`.
    fn encodeCascadeTopDownFrom(
        self: *MetalSession,
        enc: *ComputeEncoder,
        start_lvl: usize,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);

        var lvl_rev: usize = start_lvl + 1;
        while (lvl_rev > 0) {
            lvl_rev -= 1;
            const lvl = lvl_rev;
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);

            if (self.dec_kv[lvl].len > 0) {
                self.counters.dec_kv_resets[lvl] += 1;
            }
            self.dec_kv[lvl].reset();
            if (lvl >= 1) {
                self.dec_gdn[lvl].reset();
            }

            const lin = self.decodeLinearContext();
            const conv = self.weights.converter(lvl);
            const conv_out = self.activeConvSlice(lvl);
            try lin.encodeConverter(
                enc,
                self.activeRecSlice(lvl),
                conv,
                conv_out,
                1,
                d_model,
                r_l,
                d_dec,
            );
            enc.memoryBarrier();
            self.counters.converter_invocations[lvl] += 1;

            if (lvl == 0) {
                const chunk_idx = self.swa_tokens_written / cfg.chunk_sizes[0];
                self.active_dec0_chunk_idx = chunk_idx;
                try encodeTransformerStackAtPosWithRope(
                    lin,
                    enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[0],
                    null,
                    conv_out,
                    local_out_slice,
                    r_l,
                    chunk_idx * cfg.chunk_sizes[0],
                    cfg.dec_nope_mask[0],
                    .{},
                );
                self.counters.decoder_local_steps[0] += @intCast(r_l);
                if (self.swa_tokens_written == 0) {
                    const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_dec)) * @sizeOf(f32);
                    const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);
                    try encodeCopyFloats(self.kernels, enc, last_vec, self.activeTokenRecSlice(), 1, d_0_dec);
                    try lin.encodeLinear(
                        enc,
                        last_vec,
                        self.weights.lmHeadWeight(),
                        null,
                        BufferSlice.whole(&self.logits_readback),
                        1,
                        cfg.vocab_size,
                        d_0_dec,
                    );
                    enc.memoryBarrier();
                    try self.encodeGreedyArgmaxToSlot(enc, 0);
                }
            } else {
                try encodeTransformerStackWithRope(
                    lin,
                    enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    &self.dec_gdn[lvl],
                    conv_out,
                    local_out_slice,
                    r_l,
                    cfg.dec_nope_mask[lvl],
                    .{},
                );
                self.counters.decoder_local_steps[lvl] += @intCast(r_l);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_dec)) * @sizeOf(f32);
                const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);
                try encodeCopyFloats(self.kernels, enc, last_vec, self.activeRecSlice(lvl - 1), 1, d_dec);
            }
        }
    }

    fn finishDecodeStepPostSubmit(self: *MetalSession) RuntimeError!void {
        if (self.recall_scores_pending_meta_g == 0) return;
        const g = self.recall_scores_pending_meta_g;
        self.recall_scores_pending_meta_g = 0;

        if (self.effective_sparse_recall_k == 0) return;
        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        const elig = photon.ops.eligibleRecallBlockCount(g, meta_size, cfg.local_swa_window);
        if (elig == 0) {
            self.pending_recall_count = 0;
            self.resident_recall_count = 0;
            self.recall_kv_dirty = false;
            if (self.recall_kv) |*rkv| rkv.len = 0;
            return;
        }
        const scores_all = try self.recall_scores_readback.?.asSliceConst(f32);
        const k_blk: usize = @intCast(self.effective_sparse_recall_k);
        const n_sel = photon.ops.selectTopKRecallBlocks(
            scores_all[0..g],
            elig,
            k_blk,
            &self.pending_recall_blocks,
        );
        self.pending_recall_count = n_sel;
        self.recall_kv_dirty = (n_sel > 0);
        if (n_sel == 0) {
            self.resident_recall_count = 0;
            if (self.recall_kv) |*rkv| rkv.len = 0;
        }
    }

    pub fn setRecallDedupEnabled(self: *MetalSession, enabled: bool) void {
        self.recall_dedup_enabled = enabled;
        if (!enabled) {
            self.resident_recall_count = 0;
        }
    }

    fn encodeEnsureRecallKvMaterialized(
        self: *MetalSession,
        enc: *ComputeEncoder,
    ) RuntimeError!void {
        if (!self.recall_kv_dirty) return;
        self.recall_kv_dirty = false;

        const rkv = if (self.recall_kv) |*r| r else return;
        const n_sel = self.pending_recall_count;
        if (n_sel == 0) {
            rkv.len = 0;
            self.resident_recall_count = 0;
            return;
        }

        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        const r_1 = cfg.prefix_lens[0];
        const d_0_dec = cfg.d0Dec();
        const total_rows = n_sel * meta_size;

        // Incremental Recall-Slot Dedup Cache: identify which pending blocks are already
        // resident in `recall_kv` slots `0..resident_recall_count-1`, preserve exact
        // ascending slot order (0.0 ULP bit-identical softmax vs full re-materialization),
        // and run `dec[0]` (`H=16` halo + `16` target) ONLY on newly selected block IDs!
        const can_reuse = self.recall_dedup_enabled and
            self.resident_recall_count > 0 and
            rkv.len == self.resident_recall_count * meta_size;

        var reuse_src_slot: [photon.MAX_SPARSE_RECALL_K]?usize = @splat(null);
        var reused_count: usize = 0;
        var moved_count: usize = 0;
        if (can_reuse) {
            for (0..n_sel) |dst_slot| {
                const blk = self.pending_recall_blocks[dst_slot];
                for (0..self.resident_recall_count) |old_slot| {
                    if (self.resident_recall_blocks[old_slot] == blk) {
                        reuse_src_slot[dst_slot] = old_slot;
                        reused_count += 1;
                        if (old_slot != dst_slot) moved_count += 1;
                        break;
                    }
                }
            }
        }
        const new_count = n_sel - reused_count;

        // Fast path: 100% resident in exact same slots -> ZERO GPU dispatches!
        if (new_count == 0 and moved_count == 0) {
            rkv.len = total_rows;
            self.resident_recall_blocks = self.pending_recall_blocks;
            self.resident_recall_count = n_sel;
            self.counters.recall_materializations += 1;
            self.gpu_stats.recall_blocks_reused += @intCast(reused_count);
            self.gpu_stats.recall_refreshes_skipped += 1;
            return;
        }

        // Step A: Rearrange any reused resident slots whose index shifted (`old_slot != dst_slot`)
        // using `decode_layout.tf.{k,v}` as cycle-safe per-layer staging scratch.
        if (moved_count > 0) {
            const kv_dim = cfg.n_kv_heads * cfg.head_dim;
            const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
            const scratch = self.decode_layout.tf.layerScratch(&self.decode_arena);

            for (0..cfg.decLayersAt(0)) |li| {
                const rkv_bufs = try rkv.layerBuffers(li);
                var tmp_idx: usize = 0;
                for (0..n_sel) |dst_slot| {
                    const old_slot = reuse_src_slot[dst_slot] orelse continue;
                    if (old_slot == dst_slot) continue;
                    const src_off = @as(u64, @intCast(old_slot)) * blk_bytes;
                    const tmp_off = @as(u64, @intCast(tmp_idx)) * blk_bytes;
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        BufferSlice.at(rkv_bufs.k_cache.buffer, rkv_bufs.k_cache.offset + src_off),
                        BufferSlice.at(scratch.k.buffer, scratch.k.offset + tmp_off),
                        meta_size,
                        kv_dim,
                    );
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        BufferSlice.at(rkv_bufs.v_cache.buffer, rkv_bufs.v_cache.offset + src_off),
                        BufferSlice.at(scratch.v.buffer, scratch.v.offset + tmp_off),
                        meta_size,
                        kv_dim,
                    );
                    tmp_idx += 1;
                }
                enc.memoryBarrier();

                tmp_idx = 0;
                for (0..n_sel) |dst_slot| {
                    const old_slot = reuse_src_slot[dst_slot] orelse continue;
                    if (old_slot == dst_slot) continue;
                    const tmp_off = @as(u64, @intCast(tmp_idx)) * blk_bytes;
                    const dst_off = @as(u64, @intCast(dst_slot)) * blk_bytes;
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        BufferSlice.at(scratch.k.buffer, scratch.k.offset + tmp_off),
                        BufferSlice.at(rkv_bufs.k_cache.buffer, rkv_bufs.k_cache.offset + dst_off),
                        meta_size,
                        kv_dim,
                    );
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        BufferSlice.at(scratch.v.buffer, scratch.v.offset + tmp_off),
                        BufferSlice.at(rkv_bufs.v_cache.buffer, rkv_bufs.v_cache.offset + dst_off),
                        meta_size,
                        kv_dim,
                    );
                    tmp_idx += 1;
                }
                enc.memoryBarrier();
            }
        }

        // Step B: Materialize ONLY newly selected (non-resident) block IDs via `dec[0]`.
        if (new_count > 0) {
            const tok_dst = try self.recall_tok_buf.?.asSliceMut(u32);
            const rope_dst = try self.recall_rope_buf.?.asSliceMut(u32);
            const dst_slot_arr = try self.recall_dst_slot_buf.?.asSliceMut(u32);

            var has_new_blk0 = false;
            var blk0_dst_slot: usize = 0;
            var new_halo_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
            var new_halo_dst_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
            var n_new_halo: usize = 0;

            for (0..n_sel) |dst_slot| {
                if (reuse_src_slot[dst_slot] != null) continue;
                const blk = self.pending_recall_blocks[dst_slot];
                if (blk == 0) {
                    has_new_blk0 = true;
                    blk0_dst_slot = dst_slot;
                } else {
                    new_halo_blocks[n_new_halo] = blk;
                    new_halo_dst_slots[n_new_halo] = @intCast(dst_slot);
                    n_new_halo += 1;
                }
            }

            var tok_cursor: usize = 0;
            var rope_cursor: usize = 0;

            if (has_new_blk0) {
                @memcpy(tok_dst[0..meta_size], self.history_tokens.items[0..meta_size]);
                rope_dst[0] = @intCast(r_1);
                const emb0 = BufferSlice.at(&self.decode_arena, self.decode_layout.recall_emb);
                try self.kernels.encodeEmbedLookup(
                    enc,
                    BufferSlice.whole(&self.recall_tok_buf.?),
                    self.weights.decEmbed(),
                    emb0,
                    meta_size,
                    cfg.vocab_size,
                    d_0_dec,
                );
                enc.memoryBarrier();
                try encodeMaterializeRecallBlocksTail(
                    self.decodeLinearContext(),
                    enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    emb0,
                    BufferSlice.whole(&self.recall_rope_buf.?),
                    1,
                    meta_size,
                    meta_size,
                    blk0_dst_slot * meta_size,
                    rkv,
                );
                tok_cursor = meta_size;
                rope_cursor = 1;
            }

            if (n_new_halo > 0) {
                const span_len = 2 * meta_size;
                for (0..n_new_halo) |hi| {
                    const m: usize = new_halo_blocks[hi];
                    std.debug.assert(m > 0);
                    const src_start = (m - 1) * meta_size;
                    @memcpy(
                        tok_dst[tok_cursor + hi * span_len .. tok_cursor + (hi + 1) * span_len],
                        self.history_tokens.items[src_start .. src_start + span_len],
                    );
                    rope_dst[rope_cursor + hi] = @intCast(src_start + r_1);
                    dst_slot_arr[hi] = new_halo_dst_slots[hi];
                }
                const emb_h = BufferSlice.at(
                    &self.decode_arena,
                    self.decode_layout.recall_emb + @as(u64, @intCast(tok_cursor * d_0_dec)) * @sizeOf(f32),
                );
                try self.kernels.encodeEmbedLookup(
                    enc,
                    BufferSlice.at(&self.recall_tok_buf.?, @as(u64, @intCast(tok_cursor)) * @sizeOf(u32)),
                    self.weights.decEmbed(),
                    emb_h,
                    n_new_halo * span_len,
                    cfg.vocab_size,
                    d_0_dec,
                );
                enc.memoryBarrier();
                try encodeMaterializeRecallBlocksTailWithSlots(
                    self.decodeLinearContext(),
                    enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    emb_h,
                    BufferSlice.at(&self.recall_rope_buf.?, @as(u64, @intCast(rope_cursor)) * @sizeOf(u32)),
                    BufferSlice.whole(&self.recall_dst_slot_buf.?),
                    n_new_halo,
                    span_len,
                    meta_size,
                    0,
                    rkv,
                );
            }
        } else {
            self.gpu_stats.recall_refreshes_skipped += 1;
        }

        rkv.len = total_rows;
        self.resident_recall_blocks = self.pending_recall_blocks;
        self.resident_recall_count = n_sel;
        self.counters.recall_materializations += 1;
        self.gpu_stats.recall_blocks_materialized += @intCast(new_count);
        self.gpu_stats.recall_blocks_reused += @intCast(reused_count);
    }

    fn encodeStepSwaDec0TokensBatch(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_embs: BufferSlice,
        m: usize,
        out: BufferSlice,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const swa_window: usize = cfg.local_swa_window;
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        std.debug.assert(swa_window > 0 and m >= 1 and self.dec_kv[0].len == r_1);

        if (self.recall_kv_dirty) {
            try self.encodeEnsureRecallKvMaterialized(enc);
        }

        const p = self.swa_tokens_written;
        const skv = &self.swa_kv;
        const recall_len: usize = if (self.recall_kv) |*rkv| rkv.len else 0;
        std.debug.assert(skv.capacity >= swa_window + m);
        const lin = self.decodeLinearContext();
        const stack = self.weights.decoder(0);
        const layer_cfg = TransformerLayerConfig{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .norm_eps = cfg.norm_eps,
            .rope_theta = cfg.rope_theta,
            .rotary_dim = cfg.rotaryDim(),
        };
        if (self.swa_gdn.gdn_layer_count > 0) {
            const zbuf = lin.gdn_zero_buf orelse return error.LibraryLoadFailed;
            try self.swa_gdn.encodeZeroIfNeeded(self.kernels, enc, zbuf);
        }
        const scratch = self.decode_layout.tf.layerScratch(&self.decode_arena);
        const h_a = self.decode_layout.tf.hA(&self.decode_arena);
        const h_b = self.decode_layout.tf.hB(&self.decode_arena);
        const q_gate_slice: ?BufferSlice = if (self.decode_layout.tf.has_attn_output_gate)
            BufferSlice.at(&self.decode_arena, self.decode_layout.tf.q_gate)
        else
            null;
        const attn_gate_slice: ?BufferSlice = if (self.decode_layout.tf.has_attn_output_gate)
            BufferSlice.at(&self.decode_arena, self.decode_layout.tf.attn_gate)
        else
            null;
        const dec0_layers = stack.layers.len;

        for (0..dec0_layers) |layer_idx| {
            const lw = stack.layerWeights(layer_idx);
            const layer_in = if (layer_idx == 0)
                tok_embs
            else if (layer_idx % 2 == 1)
                h_a
            else
                h_b;
            const layer_out = if (layer_idx % 2 == 0) h_a else h_b;

            if (lw.layer_kind == .linear_attention) {
                try encodeGdnLayer(
                    lin,
                    enc,
                    cfg,
                    lw,
                    scratch.normed,
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_qkv),
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_qkv_conv),
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_z),
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_a),
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_b),
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_out),
                    scratch.sub_out,
                    scratch.mid,
                    scratch.ffn_gate,
                    scratch.ffn_up,
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_tmp_conv),
                    BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_tmp_ssm),
                    try self.swa_gdn.layerState(layer_idx),
                    layer_in,
                    layer_out,
                    m,
                );
                continue;
            }

            var layer_cfg_i = layer_cfg;
            layer_cfg_i.use_rope = cfg.decLayerUsesRope(0, layer_idx);
            const pref_bufs = try self.dec_kv[0].layerBuffers(layer_idx);
            const ring_bufs = try skv.layerBuffers(layer_idx);
            const recall_bufs: ?KvCacheBuffers = if (recall_len > 0)
                try self.recall_kv.?.layerBuffers(layer_idx)
            else
                null;
            if (stack.precision == .f32 and !stack.has_hint8 and !cfg.has_attn_output_gate) {
                try self.kernels.encodeTransformerLayerSwaRecallBatch(
                    enc,
                    layer_cfg_i,
                    stack.layerBuffers(layer_idx),
                    scratch,
                    pref_bufs,
                    recall_bufs,
                    recall_len,
                    ring_bufs,
                    layer_in,
                    layer_out,
                    m,
                    r_1,
                    c_1,
                    swa_window,
                    p,
                );
            } else {
                try encodeTransformerLayerSwaRecallQuantized(
                    lin,
                    enc,
                    layer_cfg_i,
                    lw,
                    scratch,
                    cfg.has_attn_output_gate,
                    q_gate_slice,
                    attn_gate_slice,
                    pref_bufs,
                    recall_bufs,
                    recall_len,
                    ring_bufs,
                    layer_in,
                    layer_out,
                    m,
                    r_1,
                    c_1,
                    swa_window,
                    p,
                );
            }
        }

        const last_h = if (dec0_layers % 2 == 1) h_a else h_b;
        try self.kernels.encodeRmsNorm(enc, last_h, stack.finalNorm(), out, m, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
    }

    fn encodeStepSwaDec0Token(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_emb: BufferSlice,
        out: BufferSlice,
    ) RuntimeError!void {
        const swa_window: usize = self.weights.config.local_swa_window;
        const p = self.swa_tokens_written;
        const skv = &self.swa_kv;
        try self.encodeStepSwaDec0TokensBatch(enc, tok_emb, 1, out);
        self.swa_tokens_written = p + 1;
        skv.len = @min(self.swa_tokens_written, swa_window + 1);
        self.counters.decoder_local_steps[0] += 1;
    }

    fn encodeStepLocalDecoder(
        self: *MetalSession,
        enc: *ComputeEncoder,
        lvl: usize,
        input: BufferSlice,
        out: BufferSlice,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        try encodeTransformerStackWithRope(
            self.decodeLinearContext(),
            enc,
            cfg,
            self.weights.decoder(lvl),
            self.decode_layout.tf,
            &self.decode_arena,
            &self.dec_kv[lvl],
            if (lvl >= 1) &self.dec_gdn[lvl] else null,
            input,
            out,
            1,
            cfg.dec_nope_mask[lvl],
            .{},
        );
        self.counters.decoder_local_steps[lvl] += 1;
    }

    /// Arbitrary-length hierarchical GPU prefill under Convention P (PHOTON_SPEC §5.1).
    /// Batches the entire bottom-up encoder prefill AND open-chunk top-down decoder initialization
    /// into ONE Metal command buffer (`<= 2`).
    pub fn prefill(self: *MetalSession, prompt: []const u32) RuntimeError!void {
        return self.prefillCore(prompt, false, null, 0, null);
    }

    /// Prefills `prompt` while optionally restoring an aligned `B`-token prefix from
    /// `matched_prefix` (skipping redundant bottom-up encoder computation on `[0..matched_prefix_len)`)
    /// and/or capturing a new aligned prefix snapshot into `capture_out` inside the SAME CommandBuffer.
    pub fn prefillWithPrefixCache(
        self: *MetalSession,
        prompt: []const u32,
        matched_prefix: ?*const MetalPrefixSnapshot,
        matched_prefix_len: usize,
        capture_out: ?*?MetalPrefixSnapshot,
    ) RuntimeError!void {
        return self.prefillCore(prompt, false, matched_prefix, matched_prefix_len, capture_out);
    }

    /// Multimodal Hybrid Prefill on Apple Silicon Metal (ADR-0001 Path C `injection_level = 1`
    /// default, plus `level_0` and `level_top`).
    /// Runs SigLIP ViT + pixel-shuffle + projector directly into the unified GPU injection stream,
    /// followed by causal PHOTON encoders `F^(1..L)` and open-chunk local decoders `G^(L..1)` +
    /// `lm_head` inside ONE batched `MTLCommandBuffer` (zero per-image CPU readbacks, zero
    /// persistent ViT scratch left resident after return).
    pub fn prefillMultimodal(
        self: *MetalSession,
        segments: []const vision.PromptSegment,
        opts: vision.MultimodalPrefillOptions,
    ) RuntimeError!vision.MultimodalPrefillReport {
        if (self.cancelled) return error.Cancelled;
        const cfg = &self.weights.config;

        var any_image = false;
        for (segments) |seg| {
            if (seg == .image) {
                any_image = true;
                break;
            }
        }
        if (!any_image) {
            var total_text: usize = 0;
            for (segments) |seg| total_text += seg.text.len;
            const flat = try self.allocator.alloc(u32, total_text);
            defer self.allocator.free(flat);
            var pos: usize = 0;
            for (segments) |seg| {
                @memcpy(flat[pos .. pos + seg.text.len], seg.text);
                pos += seg.text.len;
            }
            try self.prefill(flat);
            return .{
                .visual_tokens_injected = 0,
                .text_tokens_ingested = total_text,
                .align_pad_tokens = 0,
                .level1_stream_len = total_text / cfg.chunk_sizes[0],
                .vision_dispatches = 0,
            };
        }

        const vw = if (self.weights.vision_tower_group) |*vg| vg else return error.ModelDoesNotSupportVision;
        if (vw.isReleased()) return error.VisionTowerReleased;

        var plan = try vision.planMultimodalSegments(
            self.allocator,
            cfg,
            &vw.config,
            self.config.max_context_tokens,
            segments,
            opts,
        );
        defer plan.deinit();

        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const c1 = cfg.chunk_sizes[0];
        const inj = plan.injection_level_resolved;

        // Validate encoder weight availability before mutating session state.
        if (plan.items.items.len > 0) {
            _ = try self.weights.encEmbed();
            for (0..num_levels) |lvl| {
                _ = try self.weights.chunker(lvl);
                _ = try self.weights.encoder(lvl);
            }
        }

        // Lazily initialize Metal vision kernel pipelines only when multimodal prefill runs.
        if (self.owned_vision_kernels == null) {
            self.owned_vision_kernels = try VisionKernelLib.init(self.device);
        }
        const vlib = &self.owned_vision_kernels.?;

        try self.reset();
        for (segments) |seg| {
            if (seg == .text and seg.text.len > 0) {
                try self.penalty_state.recordPromptTokens(self.allocator, seg.text);
            }
        }

        const total_pos = plan.q_counts[0];
        const virtual_toks = try vision.buildVirtualLevel0Tokens(self.allocator, cfg, &vw.config, &plan, opts);
        defer if (virtual_toks.len > 0) self.allocator.free(virtual_toks);

        if (self.effective_sparse_recall_k > 0 and virtual_toks.len > 0) {
            try self.history_tokens.appendSlice(self.allocator, virtual_toks);
        }

        var virtual_tok_buf: ?Buffer = if (total_pos > 0) blk: {
            var vb = try self.device.allocShared(total_pos * @sizeOf(u32));
            errdefer vb.deinit();
            try vb.writeSlice(u32, virtual_toks);
            break :blk vb;
        } else null;
        defer if (virtual_tok_buf) |*b| b.deinit();

        const use_swa_prefill = (total_pos > 0) and (inj == 0 or inj == 1);
        var n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        if (use_swa_prefill) {
            n_pref[0] = total_pos;
            for (1..num_levels + 1) |l| {
                n_pref[l] = (total_pos + self.cum_strides[l] - 1) / self.cum_strides[l];
            }
        }
        const meta_size = self.cum_strides[num_levels];
        const use_indexer_recall = (self.effective_sparse_recall_k > 0);
        const prefill_num_metas: usize = if (total_pos > 0) ((total_pos - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = total_pos / meta_size;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and plan.q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, cfg.local_swa_window)
        else
            0;
        const use_recall_prefill = use_swa_prefill and (self.effective_sparse_recall_k > 0) and (prefill_max_elig > 0);
        const capture_top_scores = (self.effective_sparse_recall_k > 0) and (plan.q_counts[num_levels] > 0) and (use_recall_prefill or inj >= 2);

        // Stage all text tokens (items + tail open tokens) into one contiguous shared u32 buffer.
        var total_text_stage: usize = plan.tail_open_tokens.len;
        for (plan.items.items) |it| {
            switch (it) {
                .text_tokens => |toks| total_text_stage += toks.len,
                .image => {},
            }
        }
        const item_tok_offsets = try self.allocator.alloc(usize, plan.items.items.len);
        defer self.allocator.free(item_tok_offsets);

        var tok_buf: ?Buffer = null;
        defer if (tok_buf) |*b| b.deinit();
        var tail_tok_offset: usize = 0;
        if (total_text_stage > 0) {
            const host_toks = try self.allocator.alloc(u32, total_text_stage);
            defer self.allocator.free(host_toks);
            var pos: usize = 0;
            for (plan.items.items, 0..) |it, i| {
                item_tok_offsets[i] = pos;
                switch (it) {
                    .text_tokens => |toks| {
                        @memcpy(host_toks[pos .. pos + toks.len], toks);
                        pos += toks.len;
                    },
                    .image => {},
                }
            }
            tail_tok_offset = pos;
            if (plan.tail_open_tokens.len > 0) {
                @memcpy(host_toks[pos .. pos + plan.tail_open_tokens.len], plan.tail_open_tokens);
                pos += plan.tail_open_tokens.len;
            }
            std.debug.assert(pos == total_text_stage);
            tok_buf = try self.device.allocShared(total_text_stage * @sizeOf(u32));
            try tok_buf.?.writeSlice(u32, host_toks);
        }

        // Stage all image tile tensors into one shared f32 buffer + size single temporary ViT scratch.
        var total_img_floats: usize = 0;
        var max_vit_scratch_bytes: usize = SLICE_ALIGN;
        const item_img_offsets = try self.allocator.alloc(u64, plan.items.items.len);
        defer self.allocator.free(item_img_offsets);

        for (plan.items.items, 0..) |it, i| {
            item_img_offsets[i] = 0;
            switch (it) {
                .text_tokens => {},
                .image => |im| {
                    const img = segments[im.segment_idx].image;
                    const dims = try img.tileDims();
                    const elems = dims.num_tiles * 3 * dims.h * dims.w;
                    item_img_offsets[i] = @as(u64, @intCast(total_img_floats)) * @sizeOf(f32);
                    total_img_floats += elems;
                    const s_bytes = try vision_weights.ScratchLayout.requiredBytesForTiles(&vw.config, dims.num_tiles, dims.h, dims.w, vw.precision);
                    if (s_bytes > max_vit_scratch_bytes) max_vit_scratch_bytes = s_bytes;
                },
            }
        }

        var img_stage_buf = try self.device.allocShared(@max(total_img_floats, 1) * @sizeOf(f32));
        defer img_stage_buf.deinit();
        {
            const img_dst = try img_stage_buf.asSliceMut(f32);
            for (plan.items.items, 0..) |it, i| {
                switch (it) {
                    .text_tokens => {},
                    .image => |im| {
                        const src_f32 = try segments[im.segment_idx].image.tiles_nchw.asSliceConst(f32);
                        const dst_off: usize = @intCast(item_img_offsets[i] / @sizeOf(f32));
                        @memcpy(img_dst[dst_off .. dst_off + src_f32.len], src_f32);
                    },
                }
            }
        }

        var vit_scratch_buf = try self.device.allocPrivate(max_vit_scratch_bytes);
        defer vit_scratch_buf.deinit();

        // Plan ONE temporary private prefill arena covering stream assembly + bottom-up PHOTON encoders + SWA/recall.
        var max_enc_seq: usize = 1;
        for (0..num_levels) |lvl| {
            if (plan.q_counts[lvl + 1] > max_enc_seq) max_enc_seq = plan.q_counts[lvl + 1];
        }
        var max_text_item_toks: usize = 1;
        for (plan.items.items) |it| {
            if (it == .text_tokens and it.text_tokens.len > max_text_item_toks) {
                max_text_item_toks = it.text_tokens.len;
            }
        }
        if (plan.tail_open_tokens.len > max_text_item_toks) {
            max_text_item_toks = plan.tail_open_tokens.len;
        }

        var max_tf_seq: usize = @max(max_enc_seq, max_text_item_toks / c1 + 1);
        var swa_cond_a_off: u64 = 0;
        var swa_cond_b_off: u64 = 0;
        var swa_u_all_off: u64 = 0;
        var swa_e_dec_off: u64 = 0;
        var swa_tok_out_off: u64 = 0;
        var swa_batched_layout: SwaBatchedScratchLayout = undefined;
        var swa_tmp_kv: ?MetalKvCache = null;
        defer if (swa_tmp_kv) |*tkv| tkv.deinit();
        var prefill_idx_q_off: u64 = 0;

        var planner = ArenaPlanner{};
        const prefill_x0_off = try planner.reserveFloats(@max(plan.injection_stream_len, max_text_item_toks) * cfg.d_0_enc);
        const prefill_a1_off = try planner.reserveFloats(@max(plan.q_counts[1], @max(plan.injection_stream_len, max_enc_seq)) * d_model);
        const prefill_agg_off = try planner.reserveFloats(@max(max_enc_seq, max_text_item_toks / c1 + 1) * d_model);

        var max_chunk_norm_elems: usize = 1;
        var prefill_enc_offs: [MAX_LEVELS]u64 = @splat(0);
        for (0..num_levels) |lvl| {
            const nf = @max(plan.q_counts[lvl + 1], max_text_item_toks / self.cum_strides[lvl + 1] + 1);
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const elems = nf * flat_in;
            if (elems > max_chunk_norm_elems) max_chunk_norm_elems = elems;
            prefill_enc_offs[lvl] = try planner.reserveFloats(nf * d_model);
        }
        const prefill_chunk_normed_off = try planner.reserveFloats(max_chunk_norm_elems);

        if (use_swa_prefill) {
            var max_u_elems: usize = n_pref[1] * cfg.prefix_lens[0] * d_0_dec;
            var max_local_hi: usize = 1;
            for (1..num_levels) |lvl| {
                const u_elems = n_pref[lvl + 1] * cfg.prefix_lens[lvl] * d_model;
                if (u_elems > max_u_elems) max_u_elems = u_elems;
                const win = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
                if (win > max_local_hi) max_local_hi = win;
            }
            if (max_local_hi > max_tf_seq) max_tf_seq = max_local_hi;

            swa_cond_a_off = try planner.reserveFloats(n_pref[1] * d_model);
            swa_cond_b_off = try planner.reserveFloats(n_pref[1] * d_model);
            swa_u_all_off = try planner.reserveFloats(max_u_elems);
            swa_e_dec_off = try planner.reserveFloats(total_pos * d_0_dec);
            swa_tok_out_off = try planner.reserveFloats(total_pos * d_0_dec);
            swa_batched_layout = try SwaBatchedScratchLayout.reserve(
                &planner,
                cfg,
                n_pref[1] * cfg.prefix_lens[0],
                total_pos,
            );
            if (num_levels > 1) {
                swa_tmp_kv = try MetalKvCache.init(self.device, cfg.maxStackLayers(), cfg.n_kv_heads, cfg.head_dim, max_local_hi);
            }
        }
        var prefill_halo_emb_off: u64 = 0;
        if (use_recall_prefill) {
            const halo_blocks = if (prefill_max_elig > 1) prefill_max_elig - 1 else 0;
            const recall_mat_rows = @max(meta_size, halo_blocks * 2 * meta_size);
            if (recall_mat_rows > max_tf_seq) max_tf_seq = recall_mat_rows;
            if (halo_blocks > 0) {
                prefill_halo_emb_off = try planner.reserveFloats(halo_blocks * 2 * meta_size * d_0_dec);
            }
        }
        if (capture_top_scores and use_indexer_recall and plan.q_counts[num_levels] > 0) {
            prefill_idx_q_off = try planner.reserveFloats(plan.q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)));
        }
        const prefill_tf = try TransformerScratchLayout.reserve(&planner, cfg, max_tf_seq);

        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        const mm_q_dim = cfg.n_heads * cfg.head_dim;
        const mm_max_layer_in = @max(d_model, @max(mm_q_dim, cfg.d_ff));
        const mm_max_rows_swa: usize = if (use_swa_prefill)
            @max(n_pref[1] * cfg.prefix_lens[0], total_pos)
        else
            0;
        const mm_max_rows = @max(max_tf_seq, mm_max_rows_swa);
        if (self.weights.precision == .i8_row_f16) {
            const max_f16_elems = @max(mm_max_rows * mm_max_layer_in, max_chunk_norm_elems);
            prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
            prefill_has_f16 = true;
        }
        const prefill_hint8 = try Hint8ScratchOffsets.reserve(&planner, self.weights.has_hint8_weights, mm_max_rows, mm_max_layer_in, max_chunk_norm_elems);
        var prefill_arena = try self.device.allocPrivate(planner.totalBytes());
        defer prefill_arena.deinit();

        var prefill_scores_buf: ?Buffer = if (capture_top_scores)
            try self.device.allocShared(plan.q_counts[num_levels] * plan.q_counts[num_levels] * @sizeOf(f32))
        else
            null;
        defer if (prefill_scores_buf) |*b| b.deinit();

        var prefill_recall_kv: ?MetalKvCache = null;
        defer if (prefill_recall_kv) |*rkv| rkv.deinit();
        var prefill_sel_counts_buf: ?Buffer = null;
        defer if (prefill_sel_counts_buf) |*b| b.deinit();
        var prefill_sel_blocks_buf: ?Buffer = null;
        defer if (prefill_sel_blocks_buf) |*b| b.deinit();
        var prefill_rope_buf: ?Buffer = null;
        defer if (prefill_rope_buf) |*b| b.deinit();

        // Host open-token bookkeeping
        const r1 = plan.r_counts[0];
        self.open_tokens_len = r1;
        if (r1 > 0) {
            const tail_start = plan.tail_open_tokens.len - r1;
            @memcpy(self.open_tokens[0..r1], plan.tail_open_tokens[tail_start..]);
            if (self.meta_pending_tokens.len > 0) {
                @memcpy(self.meta_pending_tokens[0..r1], plan.tail_open_tokens[tail_start..]);
            }
        }
        self.meta_pending_len = if (self.meta_pending_tokens.len > 0) r1 else 0;
        for (1..num_levels) |lvl| {
            self.open_enc_counts[lvl] = plan.r_counts[lvl];
        }

        const prefill_lin = LinearContext{
            .kernels = self.kernels,
            .int8 = self.int8Lib(),
            .gdn = self.gdnLib(),
            .gdn_zero_buf = self.gdnZeroBuf(),
            .precision = self.weights.precision,
            .f16_scratch = if (prefill_has_f16) BufferSlice.at(&prefill_arena, prefill_f16_off) else null,
            .hint8_scratch = prefill_hint8.bind(&prefill_arena),
            .gpu_stats = &self.gpu_stats,
        };
        const x0_base_slice = BufferSlice.at(&prefill_arena, prefill_x0_off);
        const a1_base_slice = BufferSlice.at(&prefill_arena, prefill_a1_off);
        const agg_slice = BufferSlice.at(&prefill_arena, prefill_agg_off);
        const chunk_norm_slice = BufferSlice.at(&prefill_arena, prefill_chunk_normed_off);

        // Merged concurrent CB: Vision Tower (SigLIP ViT + 4x4 projector) + modality-aligned stream
        // assembly + Causal PHOTON encoders + decoders (eliminates mid-prefill CPU/GPU sync stall!).
        var vision_dispatches: u64 = 0;
        const vision_encode_gpu_ns: u64 = 0;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        var enc_active = true;
        errdefer if (enc_active) enc.end();

        if (inj == 0) {
            var cursor: usize = 0;
            for (plan.items.items, 0..) |it, i| {
                switch (it) {
                    .text_tokens => |toks| {
                        const dst_off = prefill_x0_off + @as(u64, @intCast(cursor * cfg.d_0_enc)) * @sizeOf(f32);
                        const t_off = @as(u64, @intCast(item_tok_offsets[i])) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&tok_buf.?, t_off),
                            try self.weights.encEmbed(),
                            BufferSlice.at(&prefill_arena, dst_off),
                            toks.len,
                            cfg.vocab_size,
                            cfg.d_0_enc,
                        );
                        cursor += toks.len;
                    },
                    .image => |im| {
                        const img = segments[im.segment_idx].image;
                        const dims = try img.tileDims();
                        const dst_off = prefill_x0_off + @as(u64, @intCast(cursor * cfg.d_0_enc)) * @sizeOf(f32);
                        try vision_weights.encodeTilesIntoBuffer(
                            self.device,
                            vlib,
                            self.kernels,
                            self.int8Lib(),
                            vw,
                            &enc,
                            BufferSlice.at(&img_stage_buf, item_img_offsets[i]),
                            BufferSlice.at(&prefill_arena, dst_off),
                            dims.num_tiles,
                            dims.h,
                            dims.w,
                            &vit_scratch_buf,
                            &vision_dispatches,
                        );
                        cursor += im.visual_tokens;
                    },
                }
            }
            enc.memoryBarrier();
            if (plan.q_counts[1] > 0) {
                try encodeChunker(
                    prefill_lin,
                    &enc,
                    try self.weights.chunker(0),
                    x0_base_slice,
                    chunk_norm_slice,
                    a1_base_slice,
                    plan.q_counts[1],
                    c1,
                    cfg.d_0_enc,
                    d_model,
                    cfg.norm_eps,
                );
                self.counters.chunker_invocations[0] += @intCast(plan.q_counts[1]);
                self.counters.chunker_prefill_invocations[0] += @intCast(plan.q_counts[1]);
            }
        } else if (inj == 1) {
            // Path C (Normative Default): assemble unified A^(1) stream directly
            var cursor: usize = 0;
            for (plan.items.items, 0..) |it, i| {
                switch (it) {
                    .text_tokens => |toks| {
                        const n_chunks = toks.len / c1;
                        const t_off = @as(u64, @intCast(item_tok_offsets[i])) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&tok_buf.?, t_off),
                            try self.weights.encEmbed(),
                            x0_base_slice,
                            toks.len,
                            cfg.vocab_size,
                            cfg.d_0_enc,
                        );
                        enc.memoryBarrier();
                        const dst_off = prefill_a1_off + @as(u64, @intCast(cursor * d_model)) * @sizeOf(f32);
                        try encodeChunker(
                            prefill_lin,
                            &enc,
                            try self.weights.chunker(0),
                            x0_base_slice,
                            chunk_norm_slice,
                            BufferSlice.at(&prefill_arena, dst_off),
                            n_chunks,
                            c1,
                            cfg.d_0_enc,
                            d_model,
                            cfg.norm_eps,
                        );
                        self.counters.chunker_invocations[0] += @intCast(n_chunks);
                        self.counters.chunker_prefill_invocations[0] += @intCast(n_chunks);
                        cursor += n_chunks;
                    },
                    .image => |im| {
                        const img = segments[im.segment_idx].image;
                        const dims = try img.tileDims();
                        const dst_off = prefill_a1_off + @as(u64, @intCast(cursor * d_model)) * @sizeOf(f32);
                        try vision_weights.encodeTilesIntoBuffer(
                            self.device,
                            vlib,
                            self.kernels,
                            self.int8Lib(),
                            vw,
                            &enc,
                            BufferSlice.at(&img_stage_buf, item_img_offsets[i]),
                            BufferSlice.at(&prefill_arena, dst_off),
                            dims.num_tiles,
                            dims.h,
                            dims.w,
                            &vit_scratch_buf,
                            &vision_dispatches,
                        );
                        cursor += im.visual_tokens;
                    },
                }
            }
        } else {
            // Path B: direct top-level A^(L) stream assembly (`inj == num_levels >= 2`)
            var cursor: usize = 0;
            for (plan.items.items, 0..) |it, i| {
                switch (it) {
                    .text_tokens => |toks| {
                        const n_meta = toks.len / self.cum_strides[num_levels];
                        const t_off = @as(u64, @intCast(item_tok_offsets[i])) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&tok_buf.?, t_off),
                            try self.weights.encEmbed(),
                            x0_base_slice,
                            toks.len,
                            cfg.vocab_size,
                            cfg.d_0_enc,
                        );
                        enc.memoryBarrier();
                        var prev_slice = x0_base_slice;
                        var prev_dim = cfg.d_0_enc;
                        var prev_count = toks.len;
                        for (0..top_lvl) |lvl| {
                            const c_l = cfg.chunk_sizes[lvl];
                            const n_chunks = prev_count / c_l;
                            try encodeChunker(
                                prefill_lin,
                                &enc,
                                try self.weights.chunker(lvl),
                                prev_slice,
                                chunk_norm_slice,
                                agg_slice,
                                n_chunks,
                                c_l,
                                prev_dim,
                                d_model,
                                cfg.norm_eps,
                            );
                            self.counters.chunker_invocations[lvl] += @intCast(n_chunks);
                            self.counters.chunker_prefill_invocations[lvl] += @intCast(n_chunks);
                            const enc_out = BufferSlice.at(&prefill_arena, prefill_enc_offs[lvl]);
                            try encodeTransformerStackWithRope(
                                prefill_lin,
                                &enc,
                                cfg,
                                try self.weights.encoder(lvl),
                                prefill_tf,
                                &prefill_arena,
                                &self.enc_kv[lvl],
                                &self.enc_gdn[lvl],
                                agg_slice,
                                enc_out,
                                n_chunks,
                                cfg.enc_nope_mask[lvl],
                                cfg.encRopeScalingAt(lvl),
                            );
                            self.counters.encoder_invocations[lvl] += @intCast(n_chunks);
                            self.counters.enc_prefill_invocations[lvl] += @intCast(n_chunks);
                            self.counters.cache_updates[lvl] += @intCast(n_chunks);
                            prev_slice = enc_out;
                            prev_dim = d_model;
                            prev_count = n_chunks;
                        }
                        const dst_off = prefill_a1_off + @as(u64, @intCast(cursor * d_model)) * @sizeOf(f32);
                        try encodeChunker(
                            prefill_lin,
                            &enc,
                            try self.weights.chunker(top_lvl),
                            prev_slice,
                            chunk_norm_slice,
                            BufferSlice.at(&prefill_arena, dst_off),
                            n_meta,
                            cfg.chunk_sizes[top_lvl],
                            d_model,
                            d_model,
                            cfg.norm_eps,
                        );
                        self.counters.chunker_invocations[top_lvl] += @intCast(n_meta);
                        self.counters.chunker_prefill_invocations[top_lvl] += @intCast(n_meta);
                        cursor += n_meta;
                    },
                    .image => |im| {
                        const img = segments[im.segment_idx].image;
                        const dims = try img.tileDims();
                        const dst_off = prefill_a1_off + @as(u64, @intCast(cursor * d_model)) * @sizeOf(f32);
                        try vision_weights.encodeTilesIntoBuffer(
                            self.device,
                            vlib,
                            self.kernels,
                            self.int8Lib(),
                            vw,
                            &enc,
                            BufferSlice.at(&img_stage_buf, item_img_offsets[i]),
                            BufferSlice.at(&prefill_arena, dst_off),
                            dims.num_tiles,
                            dims.h,
                            dims.w,
                            &vit_scratch_buf,
                            &vision_dispatches,
                        );
                        cursor += im.visual_tokens;
                    },
                }
            }
        }
        enc.memoryBarrier();

        if (inj == 0 or inj == 1) {
            for (0..num_levels) |lvl| {
                const num_full = plan.q_counts[lvl + 1];
                if (num_full == 0) continue;

                const enc_in = if (lvl == 0)
                    a1_base_slice
                else blk: {
                    const c_l = cfg.chunk_sizes[lvl];
                    const prev_out = BufferSlice.at(&prefill_arena, prefill_enc_offs[lvl - 1]);
                    try encodeChunker(
                        prefill_lin,
                        &enc,
                        try self.weights.chunker(lvl),
                        prev_out,
                        chunk_norm_slice,
                        agg_slice,
                        num_full,
                        c_l,
                        d_model,
                        d_model,
                        cfg.norm_eps,
                    );
                    self.counters.chunker_invocations[lvl] += @intCast(num_full);
                    self.counters.chunker_prefill_invocations[lvl] += @intCast(num_full);
                    break :blk agg_slice;
                };

                const enc_out = BufferSlice.at(&prefill_arena, prefill_enc_offs[lvl]);
                try encodeEncoderStack(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights,
                    lvl,
                    try self.weights.encoder(lvl),
                    prefill_tf,
                    &prefill_arena,
                    &self.enc_kv[lvl],
                    &self.enc_gdn[lvl],
                    enc_in,
                    enc_out,
                    num_full,
                );
                if (lvl == top_lvl and use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    try self.kernels.encodeLinear(
                        &enc,
                        enc_out,
                        self.weights.indexerWK(),
                        null,
                        idx_k_slice,
                        num_full,
                        d_idx,
                        d_model,
                    );
                    self.indexer_k_len = num_full;
                    if (prefill_scores_buf != null) {
                        const idx_q_slice = BufferSlice.at(&prefill_arena, prefill_idx_q_off);
                        try self.kernels.encodeLinear(
                            &enc,
                            enc_out,
                            self.weights.indexerWQ(),
                            null,
                            idx_q_slice,
                            num_full,
                            d_idx,
                            d_model,
                        );
                        enc.memoryBarrier();
                        try self.kernels.encodeLightningIndexerScores(
                            &enc,
                            idx_q_slice,
                            idx_k_slice,
                            self.weights.indexerWHead(),
                            BufferSlice.whole(&prefill_scores_buf.?),
                            num_full,
                            num_full,
                            0,
                            h_idx,
                            d_h_idx,
                            num_full,
                        );
                    }
                    enc.memoryBarrier();
                }
                self.counters.encoder_invocations[lvl] += @intCast(num_full);
                self.counters.enc_prefill_invocations[lvl] += @intCast(num_full);
                self.counters.cache_updates[lvl] += @intCast(num_full);
            }

            // Save trailing open partial encoder states at levels 1 .. L - 1
            for (1..num_levels) |lvl| {
                const open_cnt = plan.r_counts[lvl];
                if (open_cnt > 0) {
                    const start_idx = plan.q_counts[lvl + 1] * cfg.chunk_sizes[lvl];
                    const src_off = prefill_enc_offs[lvl - 1] + @as(u64, @intCast(start_idx * d_model)) * @sizeOf(f32);
                    const dst_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(
                        self.kernels,
                        &enc,
                        BufferSlice.at(&prefill_arena, src_off),
                        BufferSlice.whole(dst_buf),
                        open_cnt,
                        d_model,
                    );
                }
            }
        } else {
            // Path B: run top-level causal encoder over A^(L) + optional trailing partial lower states
            const m_top = plan.q_counts[num_levels];
            if (m_top > 0) {
                const top_out = BufferSlice.at(&prefill_arena, prefill_enc_offs[top_lvl]);
                try encodeEncoderStack(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights,
                    top_lvl,
                    try self.weights.encoder(top_lvl),
                    prefill_tf,
                    &prefill_arena,
                    &self.enc_kv[top_lvl],
                    &self.enc_gdn[top_lvl],
                    a1_base_slice,
                    top_out,
                    m_top,
                );
                if (use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    try self.kernels.encodeLinear(
                        &enc,
                        top_out,
                        self.weights.indexerWK(),
                        null,
                        idx_k_slice,
                        m_top,
                        d_idx,
                        d_model,
                    );
                    self.indexer_k_len = m_top;
                    if (prefill_scores_buf != null) {
                        const idx_q_slice = BufferSlice.at(&prefill_arena, prefill_idx_q_off);
                        try self.kernels.encodeLinear(
                            &enc,
                            top_out,
                            self.weights.indexerWQ(),
                            null,
                            idx_q_slice,
                            m_top,
                            d_idx,
                            d_model,
                        );
                        enc.memoryBarrier();
                        try self.kernels.encodeLightningIndexerScores(
                            &enc,
                            idx_q_slice,
                            idx_k_slice,
                            self.weights.indexerWHead(),
                            BufferSlice.whole(&prefill_scores_buf.?),
                            m_top,
                            m_top,
                            0,
                            h_idx,
                            d_h_idx,
                            m_top,
                        );
                    }
                    enc.memoryBarrier();
                }
                self.counters.encoder_invocations[top_lvl] += @intCast(m_top);
                self.counters.enc_prefill_invocations[top_lvl] += @intCast(m_top);
                self.counters.cache_updates[top_lvl] += @intCast(m_top);
            }

            const tail_q1 = plan.tail_open_tokens.len / c1;
            if (tail_q1 > 0) {
                const t_off = @as(u64, @intCast(tail_tok_offset)) * @sizeOf(u32);
                try self.kernels.encodeEmbedLookup(
                    &enc,
                    BufferSlice.at(&tok_buf.?, t_off),
                    try self.weights.encEmbed(),
                    x0_base_slice,
                    tail_q1 * c1,
                    cfg.vocab_size,
                    cfg.d_0_enc,
                );
                enc.memoryBarrier();
                var prev_slice = x0_base_slice;
                var prev_dim = cfg.d_0_enc;
                var prev_count = tail_q1 * c1;
                for (0..top_lvl) |lvl| {
                    const c_l = cfg.chunk_sizes[lvl];
                    const n_chunks = prev_count / c_l;
                    if (n_chunks == 0) break;
                    try encodeChunker(
                        prefill_lin,
                        &enc,
                        try self.weights.chunker(lvl),
                        prev_slice,
                        chunk_norm_slice,
                        agg_slice,
                        n_chunks,
                        c_l,
                        prev_dim,
                        d_model,
                        cfg.norm_eps,
                    );
                    const enc_out = BufferSlice.at(&prefill_arena, prefill_enc_offs[lvl]);
                    try encodeTransformerStackWithRope(
                        prefill_lin,
                        &enc,
                        cfg,
                        try self.weights.encoder(lvl),
                        prefill_tf,
                        &prefill_arena,
                        &self.enc_kv[lvl],
                        &self.enc_gdn[lvl],
                        agg_slice,
                        enc_out,
                        n_chunks,
                        cfg.enc_nope_mask[lvl],
                        cfg.encRopeScalingAt(lvl),
                    );
                    const open_next = n_chunks % cfg.chunk_sizes[lvl + 1];
                    if (open_next > 0) {
                        const start_off = prefill_enc_offs[lvl] + @as(u64, @intCast((n_chunks - open_next) * d_model)) * @sizeOf(f32);
                        const dst_buf = &self.open_enc_states[lvl + 1].?;
                        try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&prefill_arena, start_off), BufferSlice.whole(dst_buf), open_next, d_model);
                    }
                    prev_slice = enc_out;
                    prev_dim = d_model;
                    prev_count = n_chunks;
                }
            }
        }

        // If sparse recall has eligible historical blocks, submit CB 2 now so CPU selects top-K
        // blocks from Lightning Indexer / enc[L] scores, then open CB 3 for materialization + SWA decode.
        var next_n_sel_prefill: usize = 0;
        if (use_recall_prefill) {
            enc.end();
            enc_active = false;
            const sample_enc = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_multimodal_enc_scores");
            self.recordCommandTiming(sample_enc, true, 1);

            const k_blk: usize = @intCast(self.effective_sparse_recall_k);
            const q_top = plan.q_counts[num_levels];
            const scores_f32 = try prefill_scores_buf.?.asSliceConst(f32);

            prefill_sel_counts_buf = try self.device.allocShared(prefill_num_metas * @sizeOf(u32));
            prefill_sel_blocks_buf = try self.device.allocShared(prefill_num_metas * k_blk * @sizeOf(u32));
            prefill_rope_buf = try self.device.allocShared(prefill_max_elig * @sizeOf(u32));

            const sel_counts_u32 = try prefill_sel_counts_buf.?.asSliceMut(u32);
            const sel_blocks_u32 = try prefill_sel_blocks_buf.?.asSliceMut(u32);
            const rope_u32 = try prefill_rope_buf.?.asSliceMut(u32);
            @memset(sel_counts_u32, 0);
            @memset(sel_blocks_u32, 0);

            for (1..prefill_num_metas) |g| {
                const elig = photon.ops.eligibleRecallBlockCount(g, meta_size, cfg.local_swa_window);
                if (elig == 0) continue;
                const score_row = scores_f32[(g - 1) * q_top .. g * q_top];
                const dst = sel_blocks_u32[g * k_blk .. (g + 1) * k_blk];
                sel_counts_u32[g] = @intCast(photon.ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst));
            }

            const next_elig = photon.ops.eligibleRecallBlockCount(prefill_g_next, meta_size, cfg.local_swa_window);
            next_n_sel_prefill = if (prefill_g_next >= 1 and next_elig > 0)
                photon.ops.selectTopKRecallBlocks(
                    scores_f32[(prefill_g_next - 1) * q_top .. prefill_g_next * q_top],
                    next_elig,
                    k_blk,
                    &self.pending_recall_blocks,
                )
            else
                0;
            self.pending_recall_count = next_n_sel_prefill;
            const last_g_mm = prefill_num_metas - 1;
            const last_cnt_mm: usize = sel_counts_u32[last_g_mm];
            self.last_used_recall_count = last_cnt_mm;
            @memcpy(self.last_used_recall_blocks[0..last_cnt_mm], sel_blocks_u32[last_g_mm * k_blk ..][0..last_cnt_mm]);

            const r_1 = cfg.prefix_lens[0];
            for (0..prefill_max_elig) |m| {
                rope_u32[m] = @intCast(m * meta_size + r_1);
            }

            prefill_recall_kv = try MetalKvCache.init(self.device, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, prefill_max_elig * meta_size);

            cmd.deinit();
            cmd = try self.device.beginCommandBuffer();
            enc = try cmd.beginComputeEncoderConcurrent();
            enc_active = true;
        } else if (capture_top_scores) {
            // Path B (`inj >= 2`) with `W > 0` and sparse recall: read back top-level scores now
            // to populate `pending_recall_blocks` and mark `recall_kv_dirty` (matching CPU Path B).
            enc.end();
            enc_active = false;
            const sample_enc = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_multimodal_enc_scores");
            self.recordCommandTiming(sample_enc, true, 1);

            const k_blk: usize = @intCast(self.effective_sparse_recall_k);
            const q_top = plan.q_counts[num_levels];
            const scores_f32 = try prefill_scores_buf.?.asSliceConst(f32);
            const elig = photon.ops.eligibleRecallBlockCount(q_top, meta_size, cfg.local_swa_window);
            const n_sel = if (q_top >= 1 and elig > 0)
                photon.ops.selectTopKRecallBlocks(
                    scores_f32[(q_top - 1) * q_top .. q_top * q_top],
                    elig,
                    k_blk,
                    &self.pending_recall_blocks,
                )
            else
                0;
            self.pending_recall_count = n_sel;
            self.last_used_recall_count = n_sel;
            @memcpy(self.last_used_recall_blocks[0..n_sel], self.pending_recall_blocks[0..n_sel]);
            if (self.recall_kv) |*rkv| {
                rkv.len = n_sel * meta_size;
            }
            self.recall_kv_dirty = (n_sel > 0);

            cmd.deinit();
            cmd = try self.device.beginCommandBuffer();
            enc = try cmd.beginComputeEncoderConcurrent();
            enc_active = true;
        }

        // 2. Open-chunk top-down decoder initialization (l = L .. 1)
        if (plan.q_counts[num_levels] == 0) {
            try encodeCopyFloats(self.kernels, &enc, self.weights.startLatent(), self.activeRecSlice(top_lvl), 1, d_model);
        } else {
            const last_top_off = prefill_enc_offs[top_lvl] + @as(u64, @intCast((plan.q_counts[num_levels] - 1) * d_model)) * @sizeOf(f32);
            try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&prefill_arena, last_top_off), self.activeRecSlice(top_lvl), 1, d_model);
        }

        const local_in_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in);
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);
        const open_tok_stage_off = @as(u64, @intCast(tail_tok_offset + plan.tail_open_tokens.len - r1)) * @sizeOf(u32);

        if (total_pos == 0) {
            try self.encodeCascadeTopDownFrom(&enc, top_lvl);
        } else if (use_swa_prefill) {
            const dec_lin = self.decodeLinearContext();

            // 2a. Open-chunk top-down initialization for levels `L - 1 .. 1`.
            var lvl_rev: usize = num_levels;
            while (lvl_rev > 1) {
                lvl_rev -= 1;
                const lvl = lvl_rev;
                const r_l = cfg.prefix_lens[lvl];
                const d_dec = cfg.decoderDimAt(lvl);
                const open_len = plan.r_counts[lvl];
                const local_len = r_l + open_len;

                const conv_out = self.activeConvSlice(lvl);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(lvl), self.weights.converter(lvl), conv_out, 1, d_model, r_l, d_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[lvl] += 1;

                try encodeCopyFloats(self.kernels, &enc, conv_out, local_in_slice, r_l, d_dec);
                if (open_len > 0) {
                    const hist_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32));
                    const open_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_buf), hist_dst, open_len, d_dec);
                }

                self.dec_gdn[lvl].reset();
                try encodeTransformerStackWithRope(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    &self.dec_gdn[lvl],
                    local_in_slice,
                    local_out_slice,
                    local_len,
                    cfg.dec_nope_mask[lvl],
                    .{},
                );
                self.counters.decoder_local_steps[lvl] += @intCast(local_len);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
            }

            // 2b. Compute all level-1 conditioning latents `cond_l1[0..n_pref[1]]`.
            const n_top_pref = n_pref[num_levels];
            var cond_is_a = true;
            try encodeCopyFloats(self.kernels, &enc, self.weights.startLatent(), BufferSlice.at(&prefill_arena, swa_cond_a_off), 1, d_model);
            if (n_top_pref > 1) {
                const dst_tail = BufferSlice.at(&prefill_arena, swa_cond_a_off + @as(u64, @intCast(d_model)) * @sizeOf(f32));
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&prefill_arena, prefill_enc_offs[top_lvl]), dst_tail, n_top_pref - 1, d_model);
            }

            var d_lvl_rev: usize = num_levels;
            while (d_lvl_rev > 1) {
                d_lvl_rev -= 1;
                const lvl = d_lvl_rev;
                const c_l = cfg.chunk_sizes[lvl];
                const r_l = cfg.prefix_lens[lvl];
                const n_curr = n_pref[lvl + 1];
                const n_child = n_pref[lvl];
                const cur_cond_slice = BufferSlice.at(&prefill_arena, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
                const next_cond_off = if (cond_is_a) swa_cond_b_off else swa_cond_a_off;
                const u_all_slice = BufferSlice.at(&prefill_arena, swa_u_all_off);

                try prefill_lin.encodeConverter(&enc, cur_cond_slice, self.weights.converter(lvl), u_all_slice, n_curr, d_model, r_l, d_model);
                enc.memoryBarrier();

                const tmp_kv = &swa_tmp_kv.?;
                for (0..n_curr) |g0| {
                    const base = g0 * c_l;
                    const m = @min(c_l, n_child - base);
                    const local_win = r_l + m - 1;
                    const pref_g = BufferSlice.at(&prefill_arena, swa_u_all_off + @as(u64, @intCast(g0 * r_l * d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, pref_g, local_in_slice, r_l, d_model);
                    if (m > 1) {
                        const hist_g = BufferSlice.at(&prefill_arena, prefill_enc_offs[lvl - 1] + @as(u64, @intCast(base * d_model)) * @sizeOf(f32));
                        const hist_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in + @as(u64, @intCast(r_l * d_model)) * @sizeOf(f32));
                        try encodeCopyFloats(self.kernels, &enc, hist_g, hist_dst, m - 1, d_model);
                    }
                    tmp_kv.reset();
                    try encodeTransformerStackWithRope(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(lvl),
                        prefill_tf,
                        &prefill_arena,
                        tmp_kv,
                        null,
                        local_in_slice,
                        local_out_slice,
                        local_win,
                        cfg.dec_nope_mask[lvl],
                        .{},
                    );
                    const slice_src = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_model)) * @sizeOf(f32));
                    const slice_dst = BufferSlice.at(&prefill_arena, next_cond_off + @as(u64, @intCast(base * d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, slice_src, slice_dst, m, d_model);
                }
                cond_is_a = !cond_is_a;
            }

            // 2c. Level-0 batched split-region SWA (+ optional sparse recall) prefill over `virtual_toks`.
            const n_pref_1 = n_pref[1];
            const r_1 = cfg.prefix_lens[0];
            const cond_l1 = BufferSlice.at(&prefill_arena, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
            const u_l1_slice = BufferSlice.at(&prefill_arena, swa_u_all_off);
            try prefill_lin.encodeConverter(&enc, cond_l1, self.weights.converter(0), u_l1_slice, n_pref_1, d_model, r_1, d_0_dec);
            enc.memoryBarrier();
            self.counters.converter_invocations[0] += @intCast(n_pref_1);

            const e_dec_slice = BufferSlice.at(&prefill_arena, swa_e_dec_off);
            try self.kernels.encodeEmbedLookup(
                &enc,
                BufferSlice.whole(&virtual_tok_buf.?),
                self.weights.decEmbed(),
                e_dec_slice,
                total_pos,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();

            const tok_out_slice = BufferSlice.at(&prefill_arena, swa_tok_out_off);
            const skv = &self.swa_kv;

            var prefill_recall_ctx: ?MetalPrefillRecallCtx = null;
            if (use_recall_prefill) {
                const prkv = &(prefill_recall_kv.?);
                try encodeMaterializeContiguousRecallBlocksWithHalo(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(0),
                    prefill_tf,
                    &prefill_arena,
                    e_dec_slice,
                    BufferSlice.at(&prefill_arena, prefill_halo_emb_off),
                    BufferSlice.whole(&prefill_rope_buf.?),
                    prefill_max_elig,
                    meta_size,
                    prkv,
                );
                const active_rkv = &(self.recall_kv.?);
                const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                for (0..cfg.decLayersAt(0)) |li| {
                    const src_bufs = try prkv.layerBuffers(li);
                    const dst_bufs = try active_rkv.layerBuffers(li);
                    for (0..next_n_sel_prefill) |bi| {
                        const m: usize = self.pending_recall_blocks[bi];
                        const src_off = @as(u64, @intCast(m)) * blk_bytes;
                        const dst_off = @as(u64, @intCast(bi)) * blk_bytes;
                        try encodeCopyFloats(
                            self.kernels,
                            &enc,
                            BufferSlice.at(src_bufs.k_cache.buffer, src_bufs.k_cache.offset + src_off),
                            BufferSlice.at(dst_bufs.k_cache.buffer, dst_bufs.k_cache.offset + dst_off),
                            meta_size,
                            kv_dim,
                        );
                        try encodeCopyFloats(
                            self.kernels,
                            &enc,
                            BufferSlice.at(src_bufs.v_cache.buffer, src_bufs.v_cache.offset + src_off),
                            BufferSlice.at(dst_bufs.v_cache.buffer, dst_bufs.v_cache.offset + dst_off),
                            meta_size,
                            kv_dim,
                        );
                    }
                }
                active_rkv.len = next_n_sel_prefill * meta_size;
                self.resident_recall_blocks = self.pending_recall_blocks;
                self.resident_recall_count = next_n_sel_prefill;
                self.recall_kv_dirty = false;
                self.counters.recall_materializations += 1;

                prefill_recall_ctx = .{
                    .recall_kv = prkv,
                    .meta_sel_counts = BufferSlice.whole(&prefill_sel_counts_buf.?),
                    .meta_sel_blocks = BufferSlice.whole(&prefill_sel_blocks_buf.?),
                    .meta_stride = meta_size,
                    .max_k = @intCast(self.effective_sparse_recall_k),
                };
            }

            try encodeSwaDecoderStackBatchedWithRecall(
                prefill_lin,
                &enc,
                cfg,
                self.weights.decoder(0),
                swa_batched_layout,
                &prefill_arena,
                u_l1_slice,
                e_dec_slice,
                n_pref_1,
                r_1,
                c1,
                total_pos,
                null,
                tok_out_slice,
                if (r1 > 0) &self.dec_kv[0] else null,
                skv,
                &self.swa_gdn,
                prefill_recall_ctx,
            );
            self.counters.decoder_local_steps[0] += @intCast(n_pref_1 * r_1 + total_pos);

            const last_tok_off = swa_tok_out_off + @as(u64, @intCast((total_pos - 1) * d_0_dec)) * @sizeOf(f32);
            const last_tok_vec = BufferSlice.at(&prefill_arena, last_tok_off);
            try encodeCopyFloats(self.kernels, &enc, last_tok_vec, self.activeTokenRecSlice(), 1, d_0_dec);
            try dec_lin.encodeLinear(
                &enc,
                last_tok_vec,
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(&enc, 0);

            self.swa_tokens_written = total_pos;
            skv.len = @min(total_pos, @as(usize, cfg.local_swa_window) + 1);
            self.active_dec0_chunk_idx = plan.q_counts[1];

            if (r1 > 0) {
                self.dec_kv[0].len = r_1;
                const last_u_off = swa_u_all_off + @as(u64, @intCast((n_pref_1 - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&prefill_arena, last_u_off), self.activeConvSlice(0), r_1, d_0_dec);
            } else {
                const conv_out = self.activeConvSlice(0);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[0] += 1;

                try encodeTransformerStackAtPosWithRope(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[0],
                    null,
                    conv_out,
                    local_out_slice,
                    r_1,
                    plan.q_counts[1] * c1,
                    cfg.dec_nope_mask[0],
                    .{},
                );
                self.counters.decoder_local_steps[0] += @intCast(r_1);
            }
        } else {
            // Path B (`inj >= 2`) with `W > 0`
            const dec_lin = self.decodeLinearContext();
            var lvl_rev: usize = num_levels;
            while (lvl_rev > 1) {
                lvl_rev -= 1;
                const lvl = lvl_rev;
                const r_l = cfg.prefix_lens[lvl];
                const d_dec = cfg.decoderDimAt(lvl);
                const open_len = plan.r_counts[lvl];
                const local_len = r_l + open_len;
                const conv_out = self.activeConvSlice(lvl);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(lvl), self.weights.converter(lvl), conv_out, 1, d_model, r_l, d_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[lvl] += 1;
                try encodeCopyFloats(self.kernels, &enc, conv_out, local_in_slice, r_l, d_dec);
                if (open_len > 0) {
                    const hist_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32));
                    const open_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_buf), hist_dst, open_len, d_dec);
                }
                self.dec_gdn[lvl].reset();
                try encodeTransformerStackWithRope(dec_lin, &enc, cfg, self.weights.decoder(lvl), self.decode_layout.tf, &self.decode_arena, &self.dec_kv[lvl], &self.dec_gdn[lvl], local_in_slice, local_out_slice, local_len, cfg.dec_nope_mask[lvl], .{});
                self.counters.decoder_local_steps[lvl] += @intCast(local_len);
                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
            }
            const r_1 = cfg.prefix_lens[0];
            const conv_out = self.activeConvSlice(0);
            try dec_lin.encodeConverter(&enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
            enc.memoryBarrier();
            self.counters.converter_invocations[0] += 1;
            try encodeTransformerStackAtPosWithRope(dec_lin, &enc, cfg, self.weights.decoder(0), self.decode_layout.tf, &self.decode_arena, &self.dec_kv[0], null, conv_out, local_out_slice, r_1, plan.q_counts[1] * c1, cfg.dec_nope_mask[0], .{});
            self.counters.decoder_local_steps[0] += @intCast(r_1);
            self.active_dec0_chunk_idx = plan.q_counts[1];

            if (r1 > 0) {
                try self.kernels.encodeEmbedLookup(
                    &enc,
                    BufferSlice.at(&tok_buf.?, open_tok_stage_off),
                    self.weights.decEmbed(),
                    local_in_slice,
                    r1,
                    cfg.vocab_size,
                    d_0_dec,
                );
                enc.memoryBarrier();
                for (0..r1) |ti| {
                    const tok_emb = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.local_in + @as(u64, @intCast(ti * d_0_dec)) * @sizeOf(f32),
                    );
                    try self.encodeStepSwaDec0Token(&enc, tok_emb, local_out_slice);
                }
                try encodeCopyFloats(self.kernels, &enc, local_out_slice, self.activeTokenRecSlice(), 1, d_0_dec);
                try dec_lin.encodeLinear(&enc, local_out_slice, self.weights.lmHeadWeight(), null, BufferSlice.whole(&self.logits_readback), 1, cfg.vocab_size, d_0_dec);
                enc.memoryBarrier();
                try self.encodeGreedyArgmaxToSlot(&enc, 0);
            } else {
                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((r_1 - 1) * d_0_dec)) * @sizeOf(f32);
                const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);
                try encodeCopyFloats(self.kernels, &enc, last_vec, self.activeTokenRecSlice(), 1, d_0_dec);
                try dec_lin.encodeLinear(&enc, last_vec, self.weights.lmHeadWeight(), null, BufferSlice.whole(&self.logits_readback), 1, cfg.vocab_size, d_0_dec);
                enc.memoryBarrier();
                try self.encodeGreedyArgmaxToSlot(&enc, 0);
            }
        }

        // 3. Seed RecGen `open_bottleneck` inside the SAME prefill command buffer
        if (self.config.mode == .rec_gen) {
            const bottleneck_buf = &self.open_bottleneck.?;
            if (num_levels == 1) {
                self.open_bottleneck_len = r1;
                if (r1 > 0) {
                    try self.kernels.encodeEmbedLookup(
                        &enc,
                        BufferSlice.at(&tok_buf.?, open_tok_stage_off),
                        try self.weights.encEmbed(),
                        BufferSlice.whole(bottleneck_buf),
                        r1,
                        cfg.vocab_size,
                        cfg.d_0_enc,
                    );
                }
            } else {
                const r_top = plan.r_counts[top_lvl];
                self.open_bottleneck_len = r_top;
                if (r_top > 0) {
                    const open_top = &self.open_enc_states[top_lvl].?;
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_top), BufferSlice.whole(bottleneck_buf), r_top, d_model);
                }
            }
        }

        enc.end();
        enc_active = false;

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_multimodal");
        self.recordCommandTiming(sample, true, 1);
        self.gpu_stats.vision_prefill_dispatches += vision_dispatches;

        // Post-prefill RecGen lower-encoder release unless retained for explicit multi-turn / combined release
        if (self.config.mode == .rec_gen and !self.config.retain_encoder_for_multiturn) {
            _ = self.releaseLowerEncoders();
        }

        self.counters.tokens_ingested = @intCast(plan.q_counts[0]);
        self.counters.tokens_prefilled = @intCast(plan.q_counts[0]);
        self.has_gpu_argmax_tok = self.canUseGpuArgmax();
        self.is_prefilled = true;

        return .{
            .visual_tokens_injected = plan.visual_tokens_total,
            .text_tokens_ingested = plan.text_tokens_total,
            .align_pad_tokens = plan.align_pad_tokens,
            .level1_stream_len = plan.q_counts[1],
            .vision_dispatches = vision_dispatches,
            .vision_encode_gpu_ns = vision_encode_gpu_ns,
        };
    }

    fn prefillCore(
        self: *MetalSession,
        prompt: []const u32,
        preserve_fallback_counters: bool,
        matched_prefix: ?*const MetalPrefixSnapshot,
        matched_prefix_len: usize,
        capture_out: ?*?MetalPrefixSnapshot,
    ) RuntimeError!void {
        if (self.cancelled) return error.Cancelled;
        if (prompt.len > self.config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }

        const cfg = &self.weights.config;
        for (prompt) |tok| {
            if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
        }

        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var r_counts: [MAX_LEVELS]usize = @splat(0);
        q_counts[0] = prompt.len;
        for (0..num_levels) |lvl| {
            q_counts[lvl + 1] = prompt.len / self.cum_strides[lvl + 1];
            r_counts[lvl] = q_counts[lvl] % cfg.chunk_sizes[lvl];
        }

        // Validate encoder weight availability before mutating session state.
        const needs_enc_embed = (q_counts[1] > 0) or (self.config.mode == .rec_gen and num_levels == 1 and r_counts[0] > 0);
        if (needs_enc_embed) {
            _ = try self.weights.encEmbed();
        }
        for (0..num_levels) |lvl| {
            if (q_counts[lvl + 1] > 0) {
                _ = try self.weights.chunker(lvl);
                _ = try self.weights.encoder(lvl);
            }
        }

        const saved_counters = self.counters;
        const saved_sampler_rng = self.sampler.rng;

        const prompt_copy = if (preserve_fallback_counters)
            try self.allocator.dupe(u32, prompt)
        else
            null;
        defer if (prompt_copy) |pc| self.allocator.free(pc);
        const active_prompt = prompt_copy orelse prompt;

        try self.reset();
        if (active_prompt.len > 0) {
            try self.penalty_state.recordPromptTokens(self.allocator, active_prompt);
        }
        if (preserve_fallback_counters) {
            self.sampler.rng = saved_sampler_rng;
            self.counters.tokens_emitted = saved_counters.tokens_emitted;
            self.counters.recgen_bottleneck_updates = saved_counters.recgen_bottleneck_updates;
            self.counters.fallback_reencode_count = saved_counters.fallback_reencode_count;
            self.counters.fallback_to_hiergen_count = saved_counters.fallback_to_hiergen_count;
            self.counters.fallback_reason = saved_counters.fallback_reason;
            self.counters.enc_decode_invocations = saved_counters.enc_decode_invocations;
            self.counters.chunker_decode_invocations = saved_counters.chunker_decode_invocations;
        }

        // Upload prompt tokens into shared staging buffer (temporary if prompt exceeds persistent cap).
        var temp_tok_buf: ?Buffer = null;
        defer if (temp_tok_buf) |*b| b.deinit();
        var prompt_tok_buf: *const Buffer = &self.token_staging;
        if (active_prompt.len > 0) {
            if (active_prompt.len <= self.token_staging_cap) {
                try self.token_staging.writeSlice(u32, active_prompt);
            } else {
                temp_tok_buf = try self.device.allocShared(active_prompt.len * @sizeOf(u32));
                try temp_tok_buf.?.writeSlice(u32, active_prompt);
                prompt_tok_buf = &temp_tok_buf.?;
            }
        }

        // Plan & allocate ONE temporary private prefill scratch arena when q_1 > 0 or SWA prefill runs.
        var prefill_arena: ?Buffer = null;
        defer if (prefill_arena) |*b| b.deinit();

        var prefill_halo_emb_off: u64 = 0;
        var prefill_tf: TransformerScratchLayout = undefined;
        var prefill_x0_off: u64 = 0;
        var prefill_agg_off: u64 = 0;
        var prefill_chunk_normed_off: u64 = 0;
        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        var prefill_hint8 = Hint8ScratchOffsets{};
        var prefill_idx_q_off: u64 = 0;
        var prefill_enc_offs: [MAX_LEVELS]u64 = @splat(0);

        const ENC_PREFILL_CHUNK_ROWS: usize = 2048;
        const RECALL_MAT_BATCH_BLOCKS: usize = 64;

        const use_swa_prefill = active_prompt.len > 0;
        const meta_size = self.cum_strides[num_levels];
        const prefill_num_metas: usize = if (use_swa_prefill) ((active_prompt.len - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = if (use_swa_prefill) active_prompt.len / meta_size else 0;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, cfg.local_swa_window)
        else
            0;
        const use_recall_prefill = prefill_max_elig > 0;
        const use_indexer_recall = self.effective_sparse_recall_k > 0;

        if (self.effective_sparse_recall_k > 0) {
            self.history_tokens.clearRetainingCapacity();
            try self.history_tokens.appendSlice(self.allocator, active_prompt);
        }

        var n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        var tail_start: [MAX_LEVELS + 1]usize = @splat(0);
        var tail_n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        var tail_meta_start: usize = 0;
        var tail_tok_start: usize = 0;
        var tail_tok_len: usize = 0;
        var tail_num_metas: usize = 0;
        if (use_swa_prefill) {
            n_pref[0] = active_prompt.len;
            for (1..num_levels + 1) |l| {
                n_pref[l] = (active_prompt.len + self.cum_strides[l] - 1) / self.cum_strides[l];
            }
            // Exact N-layer SWA receptive field for `swa_kv[T-(W+1)..T-1]` and `last_logits[T-1]`:
            // Layer l depends on at most W prior tokens of layer l-1, so all N layers + final
            // (W+1) ring slots are 100% mathematically identical when starting at a meta-aligned
            // offset `S <= T - (N * W + 1)`.
            const swa_receptive_len = cfg.decLayersAt(0) * @as(usize, cfg.local_swa_window) + 1;
            const dec0_has_gdn = cfg.has_gdn_layers and cfg.dec_gdn_mask[0] != 0;
            tail_meta_start = if (!dec0_has_gdn and active_prompt.len > swa_receptive_len)
                (active_prompt.len - swa_receptive_len) / meta_size
            else
                0;
            tail_tok_start = tail_meta_start * meta_size;
            tail_tok_len = active_prompt.len - tail_tok_start;
            tail_num_metas = prefill_num_metas - tail_meta_start;
            tail_start[0] = tail_tok_start;
            tail_n_pref[0] = tail_tok_len;
            for (1..num_levels + 1) |l| {
                tail_start[l] = tail_tok_start / self.cum_strides[l];
                tail_n_pref[l] = n_pref[l] - tail_start[l];
            }
        }
        const score_q_start: usize = if (use_recall_prefill and tail_meta_start > 0) tail_meta_start - 1 else 0;
        const score_q_len: usize = if (use_recall_prefill) q_counts[num_levels] - score_q_start else 0;

        var swa_cond_a_off: u64 = 0;
        var swa_cond_b_off: u64 = 0;
        var swa_u_all_off: u64 = 0;
        var swa_e_dec_off: u64 = 0;
        var swa_tok_out_off: u64 = 0;
        var swa_batched_layout: SwaBatchedScratchLayout = undefined;
        var swa_tmp_kv: ?MetalKvCache = null;
        defer if (swa_tmp_kv) |*kv| kv.deinit();

        if (q_counts[1] > 0 or use_swa_prefill) {
            var planner = ArenaPlanner{};
            const enc_chunk_cap: usize = if (q_counts[1] > 0) @min(q_counts[1], ENC_PREFILL_CHUNK_ROWS) else 1;
            var max_tf_seq: usize = enc_chunk_cap;
            var max_chunk_norm_elems: usize = 1;

            if (q_counts[1] > 0) {
                prefill_x0_off = try planner.reserveFloats(enc_chunk_cap * cfg.chunk_sizes[0] * cfg.d_0_enc);
                prefill_agg_off = try planner.reserveFloats(enc_chunk_cap * d_model);

                for (0..num_levels) |lvl| {
                    const nf = q_counts[lvl + 1];
                    if (nf == 0) continue;
                    const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
                    const elems: usize = @as(usize, @min(nf, ENC_PREFILL_CHUNK_ROWS)) * flat_in;
                    if (elems > max_chunk_norm_elems) max_chunk_norm_elems = elems;
                    prefill_enc_offs[lvl] = try planner.reserveFloats(nf * d_model);
                }
                prefill_chunk_normed_off = try planner.reserveFloats(max_chunk_norm_elems);
            }

            if (use_swa_prefill) {
                var max_u_elems: usize = tail_n_pref[1] * cfg.prefix_lens[0] * d_0_dec;
                var max_local_hi: usize = 1;
                for (1..num_levels) |lvl| {
                    const u_elems = tail_n_pref[lvl + 1] * cfg.prefix_lens[lvl] * d_model;
                    if (u_elems > max_u_elems) max_u_elems = u_elems;
                    const win = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
                    if (win > max_local_hi) max_local_hi = win;
                }
                if (max_local_hi > max_tf_seq) max_tf_seq = max_local_hi;

                swa_cond_a_off = try planner.reserveFloats(tail_n_pref[1] * d_model);
                swa_cond_b_off = try planner.reserveFloats(tail_n_pref[1] * d_model);
                swa_u_all_off = try planner.reserveFloats(max_u_elems);
                swa_e_dec_off = try planner.reserveFloats(tail_tok_len * d_0_dec);
                swa_tok_out_off = try planner.reserveFloats(tail_tok_len * d_0_dec);
                swa_batched_layout = try SwaBatchedScratchLayout.reserve(
                    &planner,
                    cfg,
                    tail_n_pref[1] * cfg.prefix_lens[0],
                    tail_tok_len,
                );
                if (num_levels > 1) {
                    swa_tmp_kv = try MetalKvCache.init(self.device, cfg.maxStackLayers(), cfg.n_kv_heads, cfg.head_dim, max_local_hi);
                }
            }

            if (use_recall_prefill) {
                const recall_batch_blocks: usize = @min(prefill_max_elig, RECALL_MAT_BATCH_BLOCKS);
                const recall_mat_rows: usize = @max(meta_size, recall_batch_blocks * 2 * meta_size);
                if (recall_mat_rows > max_tf_seq) max_tf_seq = recall_mat_rows;
                prefill_halo_emb_off = try planner.reserveFloats(recall_mat_rows * d_0_dec);
                if (use_indexer_recall and score_q_len > 0) {
                    prefill_idx_q_off = try planner.reserveFloats(score_q_len * @as(usize, @intCast(cfg.lightning_indexer_dim)));
                }
            }
            prefill_tf = try TransformerScratchLayout.reserve(&planner, cfg, max_tf_seq);

            {
                const q_dim = cfg.n_heads * cfg.head_dim;
                const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
                const max_rows_swa: usize = if (use_swa_prefill)
                    @max(tail_n_pref[1] * cfg.prefix_lens[0], tail_tok_len)
                else
                    0;
                const max_rows = @max(max_tf_seq, max_rows_swa);
                if (self.weights.precision == .i8_row_f16) {
                    const max_f16_elems = @max(max_rows * max_layer_in, max_chunk_norm_elems);
                    prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
                    prefill_has_f16 = true;
                }
                prefill_hint8 = try Hint8ScratchOffsets.reserve(&planner, self.weights.has_hint8_weights, max_rows, max_layer_in, max_chunk_norm_elems);
            }

            prefill_arena = try self.device.allocPrivate(planner.totalBytes());
        }

        // Host open-token bookkeeping
        const full_l1_tokens = q_counts[1] * cfg.chunk_sizes[0];
        self.open_tokens_len = r_counts[0];
        if (r_counts[0] > 0) {
            @memcpy(self.open_tokens[0..r_counts[0]], active_prompt[full_l1_tokens..active_prompt.len]);
            if (self.meta_pending_tokens.len > 0) {
                @memcpy(self.meta_pending_tokens[0..r_counts[0]], active_prompt[full_l1_tokens..active_prompt.len]);
            }
        }
        self.meta_pending_len = if (self.meta_pending_tokens.len > 0) r_counts[0] else 0;
        for (1..num_levels) |lvl| {
            self.open_enc_counts[lvl] = r_counts[lvl];
        }

        var prefill_scores_buf: ?Buffer = if (use_recall_prefill)
            try self.device.allocShared(score_q_len * q_counts[num_levels] * @sizeOf(f32))
        else
            null;
        defer if (prefill_scores_buf) |*b| b.deinit();

        var prefill_recall_kv: ?MetalKvCache = null;
        defer if (prefill_recall_kv) |*rkv| rkv.deinit();
        var prefill_sel_counts_buf: ?Buffer = null;
        defer if (prefill_sel_counts_buf) |*b| b.deinit();
        var prefill_sel_blocks_buf: ?Buffer = null;
        defer if (prefill_sel_blocks_buf) |*b| b.deinit();
        var prefill_recall_tok_buf: ?Buffer = null;
        defer if (prefill_recall_tok_buf) |*b| b.deinit();
        var prefill_rope_buf: ?Buffer = null;
        defer if (prefill_rope_buf) |*b| b.deinit();

        var prefill_unique_blocks: []u32 = &.{};
        defer if (prefill_unique_blocks.len > 0) self.allocator.free(prefill_unique_blocks);
        var prefill_pending_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);

        // Validate optional coarse prefix cache match (`B`-aligned, same precision & tokens).
        var effective_match_len: usize = 0;
        var q_match: [MAX_LEVELS + 1]usize = @splat(0);
        if (matched_prefix) |snap| {
            const valid_recall = (!use_indexer_recall) or
                (snap.indexer_k_buf != null and snap.indexer_k_len >= matched_prefix_len / meta_size);
            if (!cfg.hasAnyGdnLayer() and
                matched_prefix_len >= meta_size and
                matched_prefix_len % meta_size == 0 and
                matched_prefix_len <= active_prompt.len and
                matched_prefix_len <= snap.prefix_tokens.len and
                snap.num_levels == num_levels and
                snap.meta_stride == meta_size and
                snap.kv_precision == self.kv_precision and
                valid_recall and
                std.mem.eql(u32, active_prompt[0..matched_prefix_len], snap.prefix_tokens[0..matched_prefix_len]))
            {
                var levels_ok = true;
                for (0..num_levels) |lvl| {
                    if (snap.levels[lvl]) |*ls| {
                        const ql = matched_prefix_len / self.cum_strides[lvl + 1];
                        if (ls.enc_kv_len < ql or ls.kv_precision != self.kv_precision) {
                            levels_ok = false;
                            break;
                        }
                    } else {
                        levels_ok = false;
                        break;
                    }
                }
                if (levels_ok) {
                    effective_match_len = matched_prefix_len;
                    q_match[0] = matched_prefix_len;
                    for (0..num_levels) |lvl| {
                        q_match[lvl + 1] = matched_prefix_len / self.cum_strides[lvl + 1];
                    }
                }
            }
        }
        self.last_prefill_cached_tokens = effective_match_len;

        // Encode prefill in ONE batched CommandBuffer for <= 8K prompts (or TWO when sparse recall
        // has eligible blocks; long >8K prompts flush per encoder chunk to bound CB runtime).
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        // Blit-restore cached coarse prefix state BEFORE opening the compute encoder (zero CPU round-trips).
        if (effective_match_len > 0) {
            const snap = matched_prefix.?;
            const arena_ref = &prefill_arena.?;
            for (0..num_levels) |lvl| {
                const ls = &snap.levels[lvl].?;
                try encodeBlitRestoreKv(&cmd, ls, &self.enc_kv[lvl], q_match[lvl + 1]);
                const out_bytes = try checkedFloatBytes(q_match[lvl + 1] * d_model);
                try cmd.encodeBlitCopy(&ls.enc_out_buf, 0, arena_ref, prefill_enc_offs[lvl], out_bytes);
            }
            if (use_indexer_recall and self.indexer_k_buf != null) {
                const idx_bytes = try checkedFloatBytes(q_match[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)));
                try cmd.encodeBlitCopy(&snap.indexer_k_buf.?, 0, &self.indexer_k_buf.?, 0, idx_bytes);
                self.indexer_k_len = q_match[num_levels];
            }
        }

        var enc = try cmd.beginComputeEncoderConcurrent();
        var enc_active = true;
        errdefer if (enc_active) enc.end();

        // 1. Bottom-up full-chunks-only encoder prefill (l = 1 .. L), chunked at <= ENC_PREFILL_CHUNK_ROWS
        if (q_counts[1] > 0) {
            const arena_ref = &prefill_arena.?;
            const x0_slice = BufferSlice.at(arena_ref, prefill_x0_off);
            const agg_slice = BufferSlice.at(arena_ref, prefill_agg_off);
            const chunk_norm_slice = BufferSlice.at(arena_ref, prefill_chunk_normed_off);
            const prefill_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
                .gdn_zero_buf = self.gdnZeroBuf(),
                .precision = self.weights.precision,
                .f16_scratch = if (prefill_has_f16) BufferSlice.at(arena_ref, prefill_f16_off) else null,
                .hint8_scratch = prefill_hint8.bind(arena_ref),
                .gpu_stats = &self.gpu_stats,
            };

            for (0..num_levels) |lvl| {
                const num_full = q_counts[lvl + 1];
                if (num_full == 0) continue;

                const c_l = cfg.chunk_sizes[lvl];
                const chunker_w = try self.weights.chunker(lvl);
                const encoder_w = try self.weights.encoder(lvl);

                var row_start: usize = q_match[lvl + 1];
                const newly_encoded = num_full - row_start;
                while (row_start < num_full) {
                    const cur_rows: usize = @min(ENC_PREFILL_CHUNK_ROWS, num_full - row_start);
                    if (lvl == 0) {
                        const tok_start_off = @as(u64, @intCast(row_start * c_l)) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(prompt_tok_buf, tok_start_off),
                            try self.weights.encEmbed(),
                            x0_slice,
                            cur_rows * c_l,
                            cfg.vocab_size,
                            cfg.d_0_enc,
                        );
                        enc.memoryBarrier();
                        try encodeChunker(
                            prefill_lin,
                            &enc,
                            chunker_w,
                            x0_slice,
                            chunk_norm_slice,
                            agg_slice,
                            cur_rows,
                            c_l,
                            cfg.d_0_enc,
                            d_model,
                            cfg.norm_eps,
                        );
                    } else {
                        const prev_off = prefill_enc_offs[lvl - 1] + @as(u64, @intCast(row_start * c_l * d_model)) * @sizeOf(f32);
                        try encodeChunker(
                            prefill_lin,
                            &enc,
                            chunker_w,
                            BufferSlice.at(arena_ref, prev_off),
                            chunk_norm_slice,
                            agg_slice,
                            cur_rows,
                            c_l,
                            d_model,
                            d_model,
                            cfg.norm_eps,
                        );
                    }

                    const enc_out_off = prefill_enc_offs[lvl] + @as(u64, @intCast(row_start * d_model)) * @sizeOf(f32);
                    try encodeEncoderStack(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights,
                        lvl,
                        encoder_w,
                        prefill_tf,
                        arena_ref,
                        &self.enc_kv[lvl],
                        &self.enc_gdn[lvl],
                        agg_slice,
                        BufferSlice.at(arena_ref, enc_out_off),
                        cur_rows,
                    );

                    row_start += cur_rows;
                    if (row_start < num_full) {
                        enc.end();
                        enc_active = false;
                        const chunk_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_enc_chunk");
                        self.recordCommandTiming(chunk_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                    }
                }

                self.counters.chunker_invocations[lvl] += @intCast(newly_encoded);
                self.counters.chunker_prefill_invocations[lvl] += @intCast(newly_encoded);

                if (lvl == top_lvl and use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    if (newly_encoded > 0) {
                        const new_src_off = prefill_enc_offs[lvl] + @as(u64, @intCast(q_match[lvl + 1] * d_model)) * @sizeOf(f32);
                        const new_dst_off = @as(u64, @intCast(q_match[lvl + 1] * d_idx)) * @sizeOf(f32);
                        try self.kernels.encodeLinear(
                            &enc,
                            BufferSlice.at(arena_ref, new_src_off),
                            self.weights.indexerWK(),
                            null,
                            BufferSlice.at(&self.indexer_k_buf.?, new_dst_off),
                            newly_encoded,
                            d_idx,
                            d_model,
                        );
                    }
                    self.indexer_k_len = num_full;
                    if (use_recall_prefill and prefill_scores_buf != null and score_q_len > 0) {
                        if (newly_encoded > 0) enc.memoryBarrier();
                        const q_src_off = prefill_enc_offs[lvl] + @as(u64, @intCast(score_q_start * d_model)) * @sizeOf(f32);
                        const idx_q_slice = BufferSlice.at(arena_ref, prefill_idx_q_off);
                        try self.kernels.encodeLinear(
                            &enc,
                            BufferSlice.at(arena_ref, q_src_off),
                            self.weights.indexerWQ(),
                            null,
                            idx_q_slice,
                            score_q_len,
                            d_idx,
                            d_model,
                        );
                        enc.memoryBarrier();
                        try self.kernels.encodeLightningIndexerScores(
                            &enc,
                            idx_q_slice,
                            idx_k_slice,
                            self.weights.indexerWHead(),
                            BufferSlice.whole(&prefill_scores_buf.?),
                            score_q_len,
                            num_full,
                            score_q_start,
                            h_idx,
                            d_h_idx,
                            num_full,
                        );
                    }
                    enc.memoryBarrier();
                }
                self.counters.encoder_invocations[lvl] += @intCast(newly_encoded);
                self.counters.enc_prefill_invocations[lvl] += @intCast(newly_encoded);
                self.counters.cache_updates[lvl] += @intCast(newly_encoded);
            }

            // Save trailing open partial encoder states at levels 1 .. L - 1.
            for (1..num_levels) |lvl| {
                const open_cnt = r_counts[lvl];
                if (open_cnt > 0) {
                    const start_idx = q_counts[lvl + 1] * cfg.chunk_sizes[lvl];
                    const src_off = prefill_enc_offs[lvl - 1] + @as(u64, @intCast(start_idx * d_model)) * @sizeOf(f32);
                    const dst_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(
                        self.kernels,
                        &enc,
                        BufferSlice.at(arena_ref, src_off),
                        BufferSlice.whole(dst_buf),
                        open_cnt,
                        d_model,
                    );
                }
            }
        }

        // If sparse recall has eligible historical blocks, submit CB1 now so CPU can select top-K
        // blocks for the receptive tail + g_next, then materialize ONLY the unique selected blocks.
        var next_n_sel_prefill: usize = 0;
        if (use_recall_prefill) {
            enc.end();
            enc_active = false;
            const sample1 = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_enc_scores");
            self.recordCommandTiming(sample1, true, 1);

            const k_blk: usize = @intCast(self.effective_sparse_recall_k);
            const q_top = q_counts[num_levels];
            const scores_f32 = try prefill_scores_buf.?.asSliceConst(f32);

            prefill_sel_counts_buf = try self.device.allocShared(tail_num_metas * @sizeOf(u32));
            prefill_sel_blocks_buf = try self.device.allocShared(tail_num_metas * k_blk * @sizeOf(u32));

            const sel_counts_u32 = try prefill_sel_counts_buf.?.asSliceMut(u32);
            const sel_blocks_u32 = try prefill_sel_blocks_buf.?.asSliceMut(u32);
            @memset(sel_counts_u32, 0);
            @memset(sel_blocks_u32, 0);

            const used_block = try self.allocator.alloc(bool, prefill_max_elig);
            defer self.allocator.free(used_block);
            @memset(used_block, false);

            for (0..tail_num_metas) |g_local| {
                const g = tail_meta_start + g_local;
                if (g == 0) continue;
                const elig = photon.ops.eligibleRecallBlockCount(g, meta_size, cfg.local_swa_window);
                if (elig == 0) continue;
                const row_idx = g - 1 - score_q_start;
                const score_row = scores_f32[row_idx * q_top .. (row_idx + 1) * q_top];
                const dst = sel_blocks_u32[g_local * k_blk .. (g_local + 1) * k_blk];
                const n_sel = photon.ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst);
                sel_counts_u32[g_local] = @intCast(n_sel);
                for (dst[0..n_sel]) |blk| used_block[blk] = true;
            }

            const next_elig = photon.ops.eligibleRecallBlockCount(prefill_g_next, meta_size, cfg.local_swa_window);
            next_n_sel_prefill = if (prefill_g_next >= 1 and next_elig > 0) blk: {
                const row_idx = prefill_g_next - 1 - score_q_start;
                break :blk photon.ops.selectTopKRecallBlocks(
                    scores_f32[row_idx * q_top .. (row_idx + 1) * q_top],
                    next_elig,
                    k_blk,
                    &self.pending_recall_blocks,
                );
            } else 0;
            self.pending_recall_count = next_n_sel_prefill;
            for (self.pending_recall_blocks[0..next_n_sel_prefill]) |blk| used_block[blk] = true;
            if (tail_num_metas > 0) {
                const last_gl = tail_num_metas - 1;
                const last_cnt: usize = sel_counts_u32[last_gl];
                self.last_used_recall_count = last_cnt;
                @memcpy(self.last_used_recall_blocks[0..last_cnt], sel_blocks_u32[last_gl * k_blk ..][0..last_cnt]);
            } else {
                self.last_used_recall_count = 0;
            }

            const block_to_slot = try self.allocator.alloc(u32, prefill_max_elig);
            defer self.allocator.free(block_to_slot);
            @memset(block_to_slot, 0);

            var n_unique: usize = 0;
            for (used_block) |u| {
                if (u) n_unique += 1;
            }

            if (n_unique > 0) {
                prefill_unique_blocks = try self.allocator.alloc(u32, n_unique);
                var cursor: usize = 0;
                for (0..prefill_max_elig) |m| {
                    if (used_block[m]) {
                        block_to_slot[m] = @intCast(cursor);
                        prefill_unique_blocks[cursor] = @intCast(m);
                        cursor += 1;
                    }
                }

                // Remap local tail selections and pending recall blocks to compact slots `0..n_unique-1`.
                for (0..tail_num_metas) |g_local| {
                    const n_sel: usize = sel_counts_u32[g_local];
                    const dst = sel_blocks_u32[g_local * k_blk .. (g_local + 1) * k_blk];
                    for (0..n_sel) |bi| {
                        dst[bi] = block_to_slot[dst[bi]];
                    }
                }
                for (0..next_n_sel_prefill) |bi| {
                    prefill_pending_slots[bi] = block_to_slot[self.pending_recall_blocks[bi]];
                }

                // Pack raw tokens + RoPE starts for ONLY the unique selected blocks (with H=meta_size halo for m>0).
                const has_blk0 = (prefill_unique_blocks[0] == 0);
                const halo_start: usize = if (has_blk0) 1 else 0;
                const n_halo = n_unique - halo_start;
                const span_len = 2 * meta_size;
                const total_tok_pack = (if (has_blk0) meta_size else 0) + n_halo * span_len;

                prefill_recall_tok_buf = try self.device.allocShared(total_tok_pack * @sizeOf(u32));
                prefill_rope_buf = try self.device.allocShared(n_unique * @sizeOf(u32));
                const tok_pack = try prefill_recall_tok_buf.?.asSliceMut(u32);
                const rope_u32 = try prefill_rope_buf.?.asSliceMut(u32);

                const r_1 = cfg.prefix_lens[0];
                var pack_cursor: usize = 0;
                if (has_blk0) {
                    @memcpy(tok_pack[0..meta_size], active_prompt[0..meta_size]);
                    rope_u32[0] = @intCast(r_1);
                    pack_cursor = meta_size;
                }
                for (0..n_halo) |hi| {
                    const m: usize = prefill_unique_blocks[halo_start + hi];
                    const src_start = (m - 1) * meta_size;
                    @memcpy(
                        tok_pack[pack_cursor + hi * span_len .. pack_cursor + (hi + 1) * span_len],
                        active_prompt[src_start .. src_start + span_len],
                    );
                    rope_u32[halo_start + hi] = @intCast(src_start + r_1);
                }

                prefill_recall_kv = try MetalKvCache.init(self.device, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, n_unique * meta_size);
            }

            cmd.deinit();
            cmd = try self.device.beginCommandBuffer();
            enc = try cmd.beginComputeEncoderConcurrent();
            enc_active = true;
        }

        // 2. Open-chunk top-down decoder initialization (l = L .. 1)
        if (q_counts[num_levels] == 0) {
            try encodeCopyFloats(
                self.kernels,
                &enc,
                self.weights.startLatent(),
                self.activeRecSlice(top_lvl),
                1,
                d_model,
            );
        } else {
            const arena_ref = &prefill_arena.?;
            const last_top_off = prefill_enc_offs[top_lvl] + @as(u64, @intCast((q_counts[num_levels] - 1) * d_model)) * @sizeOf(f32);
            try encodeCopyFloats(
                self.kernels,
                &enc,
                BufferSlice.at(arena_ref, last_top_off),
                self.activeRecSlice(top_lvl),
                1,
                d_model,
            );
        }

        const local_in_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in);
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);

        if (active_prompt.len == 0) {
            try self.encodeCascadeTopDownFrom(&enc, top_lvl);
        } else {
            const arena_ref = &prefill_arena.?;
            const prefill_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
                .gdn_zero_buf = self.gdnZeroBuf(),
                .precision = self.weights.precision,
                .f16_scratch = if (prefill_has_f16) BufferSlice.at(arena_ref, prefill_f16_off) else null,
                .hint8_scratch = prefill_hint8.bind(arena_ref),
                .gpu_stats = &self.gpu_stats,
            };
            const dec_lin = self.decodeLinearContext();

            // 2a. Open-chunk top-down initialization for levels `L - 1 .. 1`.
            var lvl_rev: usize = num_levels;
            while (lvl_rev > 1) {
                lvl_rev -= 1;
                const lvl = lvl_rev;
                const r_l = cfg.prefix_lens[lvl];
                const d_dec = cfg.decoderDimAt(lvl);
                const open_len = r_counts[lvl];
                const local_len = r_l + open_len;

                const conv_out = self.activeConvSlice(lvl);
                try dec_lin.encodeConverter(
                    &enc,
                    self.activeRecSlice(lvl),
                    self.weights.converter(lvl),
                    conv_out,
                    1,
                    d_model,
                    r_l,
                    d_dec,
                );
                enc.memoryBarrier();
                self.counters.converter_invocations[lvl] += 1;

                try encodeCopyFloats(self.kernels, &enc, conv_out, local_in_slice, r_l, d_dec);
                if (open_len > 0) {
                    const hist_dst = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.local_in + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32),
                    );
                    const open_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_buf), hist_dst, open_len, d_dec);
                }

                self.dec_gdn[lvl].reset();
                try encodeTransformerStackWithRope(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    &self.dec_gdn[lvl],
                    local_in_slice,
                    local_out_slice,
                    local_len,
                    cfg.dec_nope_mask[lvl],
                    .{},
                );
                self.counters.decoder_local_steps[lvl] += @intCast(local_len);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
            }

            // 2b. Compute level-1 conditioning latents ONLY for the receptive tail `[tail_start[1] .. n_pref[1])`.
            const tail_n_top = tail_n_pref[num_levels];
            var cond_is_a = true;
            if (tail_meta_start == 0) {
                try encodeCopyFloats(self.kernels, &enc, self.weights.startLatent(), BufferSlice.at(arena_ref, swa_cond_a_off), 1, d_model);
                if (tail_n_top > 1) {
                    const dst_tail = BufferSlice.at(arena_ref, swa_cond_a_off + @as(u64, @intCast(d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, prefill_enc_offs[top_lvl]), dst_tail, tail_n_top - 1, d_model);
                }
            } else {
                const src_top_off = prefill_enc_offs[top_lvl] + @as(u64, @intCast((tail_meta_start - 1) * d_model)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, src_top_off), BufferSlice.at(arena_ref, swa_cond_a_off), tail_n_top, d_model);
            }

            var d_lvl_rev: usize = num_levels;
            while (d_lvl_rev > 1) {
                d_lvl_rev -= 1;
                const lvl = d_lvl_rev;
                const c_l = cfg.chunk_sizes[lvl];
                const r_l = cfg.prefix_lens[lvl];
                const n_curr = tail_n_pref[lvl + 1];
                const n_child = tail_n_pref[lvl];
                const child_global_start = tail_start[lvl];
                const cur_cond_slice = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
                const next_cond_off = if (cond_is_a) swa_cond_b_off else swa_cond_a_off;
                const u_all_slice = BufferSlice.at(arena_ref, swa_u_all_off);

                try prefill_lin.encodeConverter(&enc, cur_cond_slice, self.weights.converter(lvl), u_all_slice, n_curr, d_model, r_l, d_model);
                enc.memoryBarrier();

                const tmp_kv = &swa_tmp_kv.?;
                for (0..n_curr) |g0| {
                    const base = g0 * c_l;
                    const m = @min(c_l, n_child - base);
                    const local_win = r_l + m - 1;
                    const pref_g = BufferSlice.at(arena_ref, swa_u_all_off + @as(u64, @intCast(g0 * r_l * d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, pref_g, local_in_slice, r_l, d_model);
                    if (m > 1) {
                        const hist_g = BufferSlice.at(arena_ref, prefill_enc_offs[lvl - 1] + @as(u64, @intCast((child_global_start + base) * d_model)) * @sizeOf(f32));
                        const hist_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in + @as(u64, @intCast(r_l * d_model)) * @sizeOf(f32));
                        try encodeCopyFloats(self.kernels, &enc, hist_g, hist_dst, m - 1, d_model);
                    }
                    tmp_kv.reset();
                    try encodeTransformerStackWithRope(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(lvl),
                        prefill_tf,
                        arena_ref,
                        tmp_kv,
                        null,
                        local_in_slice,
                        local_out_slice,
                        local_win,
                        cfg.dec_nope_mask[lvl],
                        .{},
                    );
                    const slice_src = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_model)) * @sizeOf(f32));
                    const slice_dst = BufferSlice.at(arena_ref, next_cond_off + @as(u64, @intCast(base * d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, slice_src, slice_dst, m, d_model);
                }
                cond_is_a = !cond_is_a;
            }

            // 2c. Level-0 batched split-region SWA prefill over receptive tail `[tail_tok_start .. T_p)`.
            const tail_n_pref_1 = tail_n_pref[1];
            const tail_chunk1_start = tail_start[1];
            const r_1 = cfg.prefix_lens[0];
            const c_1 = cfg.chunk_sizes[0];
            const cond_l1 = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
            const u_l1_slice = BufferSlice.at(arena_ref, swa_u_all_off);
            try prefill_lin.encodeConverter(&enc, cond_l1, self.weights.converter(0), u_l1_slice, tail_n_pref_1, d_model, r_1, d_0_dec);
            enc.memoryBarrier();
            self.counters.converter_invocations[0] += @intCast(n_pref[1]);

            const e_dec_slice = BufferSlice.at(arena_ref, swa_e_dec_off);
            try self.kernels.encodeEmbedLookup(
                &enc,
                BufferSlice.at(prompt_tok_buf, @as(u64, @intCast(tail_tok_start)) * @sizeOf(u32)),
                self.weights.decEmbed(),
                e_dec_slice,
                tail_tok_len,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();

            const tok_out_slice = BufferSlice.at(arena_ref, swa_tok_out_off);
            const skv = &self.swa_kv;

            var prefill_recall_ctx: ?MetalPrefillRecallCtx = null;
            if (use_recall_prefill) {
                const active_rkv = &(self.recall_kv.?);
                if (prefill_unique_blocks.len > 0) {
                    const prkv = &(prefill_recall_kv.?);
                    const has_blk0 = (prefill_unique_blocks[0] == 0);
                    const halo_start: usize = if (has_blk0) 1 else 0;
                    const n_halo = prefill_unique_blocks.len - halo_start;
                    const span_len = 2 * meta_size;
                    const emb_mat_slice = BufferSlice.at(arena_ref, prefill_halo_emb_off);

                    if (has_blk0) {
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.whole(&prefill_recall_tok_buf.?),
                            self.weights.decEmbed(),
                            emb_mat_slice,
                            meta_size,
                            cfg.vocab_size,
                            d_0_dec,
                        );
                        enc.memoryBarrier();
                        try encodeMaterializeRecallBlocksTail(
                            prefill_lin,
                            &enc,
                            cfg,
                            self.weights.decoder(0),
                            prefill_tf,
                            arena_ref,
                            emb_mat_slice,
                            BufferSlice.whole(&prefill_rope_buf.?),
                            1,
                            meta_size,
                            meta_size,
                            0,
                            prkv,
                        );
                    }

                    var h_off: usize = 0;
                    const base_tok_off: usize = if (has_blk0) meta_size else 0;
                    while (h_off < n_halo) {
                        const b_cnt: usize = @min(RECALL_MAT_BATCH_BLOCKS, n_halo - h_off);
                        const tok_byte_off = @as(u64, @intCast(base_tok_off + h_off * span_len)) * @sizeOf(u32);
                        const rope_byte_off = @as(u64, @intCast(halo_start + h_off)) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&prefill_recall_tok_buf.?, tok_byte_off),
                            self.weights.decEmbed(),
                            emb_mat_slice,
                            b_cnt * span_len,
                            cfg.vocab_size,
                            d_0_dec,
                        );
                        enc.memoryBarrier();
                        try encodeMaterializeRecallBlocksTail(
                            prefill_lin,
                            &enc,
                            cfg,
                            self.weights.decoder(0),
                            prefill_tf,
                            arena_ref,
                            emb_mat_slice,
                            BufferSlice.at(&prefill_rope_buf.?, rope_byte_off),
                            b_cnt,
                            span_len,
                            meta_size,
                            (halo_start + h_off) * meta_size,
                            prkv,
                        );
                        h_off += b_cnt;
                    }

                    // Copy selected blocks for upcoming open meta-context `g_next` into `self.recall_kv`.
                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                    for (0..cfg.decLayersAt(0)) |li| {
                        const src_bufs = try prkv.layerBuffers(li);
                        const dst_bufs = try active_rkv.layerBuffers(li);
                        for (0..next_n_sel_prefill) |bi| {
                            const slot: usize = prefill_pending_slots[bi];
                            const src_off = @as(u64, @intCast(slot)) * blk_bytes;
                            const dst_off = @as(u64, @intCast(bi)) * blk_bytes;
                            try encodeCopyFloats(
                                self.kernels,
                                &enc,
                                BufferSlice.at(src_bufs.k_cache.buffer, src_bufs.k_cache.offset + src_off),
                                BufferSlice.at(dst_bufs.k_cache.buffer, dst_bufs.k_cache.offset + dst_off),
                                meta_size,
                                kv_dim,
                            );
                            try encodeCopyFloats(
                                self.kernels,
                                &enc,
                                BufferSlice.at(src_bufs.v_cache.buffer, src_bufs.v_cache.offset + src_off),
                                BufferSlice.at(dst_bufs.v_cache.buffer, dst_bufs.v_cache.offset + dst_off),
                                meta_size,
                                kv_dim,
                            );
                        }
                    }
                    active_rkv.len = next_n_sel_prefill * meta_size;
                    self.resident_recall_blocks = self.pending_recall_blocks;
                    self.resident_recall_count = next_n_sel_prefill;

                    prefill_recall_ctx = .{
                        .recall_kv = prkv,
                        .meta_sel_counts = BufferSlice.whole(&prefill_sel_counts_buf.?),
                        .meta_sel_blocks = BufferSlice.whole(&prefill_sel_blocks_buf.?),
                        .meta_stride = meta_size,
                        .max_k = @intCast(self.effective_sparse_recall_k),
                    };
                } else {
                    active_rkv.len = 0;
                    self.resident_recall_count = 0;
                }
                self.recall_kv_dirty = false;
                self.counters.recall_materializations += 1;
            }

            try encodeSwaDecoderStackBatchedWithRecallAtOffset(
                prefill_lin,
                &enc,
                cfg,
                self.weights.decoder(0),
                swa_batched_layout,
                arena_ref,
                u_l1_slice,
                e_dec_slice,
                tail_n_pref_1,
                r_1,
                c_1,
                tail_tok_len,
                tail_chunk1_start,
                tail_tok_start,
                null,
                tok_out_slice,
                if (r_counts[0] > 0) &self.dec_kv[0] else null,
                skv,
                &self.swa_gdn,
                prefill_recall_ctx,
            );
            self.counters.decoder_local_steps[0] += @intCast(n_pref[1] * r_1 + active_prompt.len);

            const last_tok_off = swa_tok_out_off + @as(u64, @intCast((tail_tok_len - 1) * d_0_dec)) * @sizeOf(f32);
            const last_tok_vec = BufferSlice.at(arena_ref, last_tok_off);
            try encodeCopyFloats(self.kernels, &enc, last_tok_vec, self.activeTokenRecSlice(), 1, d_0_dec);
            try dec_lin.encodeLinear(
                &enc,
                last_tok_vec,
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(&enc, 0);

            self.swa_tokens_written = active_prompt.len;
            skv.len = @min(active_prompt.len, @as(usize, cfg.local_swa_window) + 1);
            self.active_dec0_chunk_idx = q_counts[1];

            if (r_counts[0] > 0) {
                self.dec_kv[0].len = r_1;
                const last_u_off = swa_u_all_off + @as(u64, @intCast((tail_n_pref_1 - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, last_u_off), self.activeConvSlice(0), r_1, d_0_dec);
            } else {
                // Exact level-1 boundary (`T_p % C_1 == 0`): preload next chunk `U_{q_1}` into `dec_kv[0]`
                // WITHOUT overwriting `swa_kv`, `active_token_rec`, or `logits_readback`.
                const conv_out = self.activeConvSlice(0);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[0] += 1;

                try encodeTransformerStackAtPosWithRope(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[0],
                    null,
                    conv_out,
                    local_out_slice,
                    r_1,
                    q_counts[1] * c_1,
                    cfg.dec_nope_mask[0],
                    .{},
                );
                self.counters.decoder_local_steps[0] += @intCast(r_1);
            }
        }

        // 3. Seed RecGen `open_bottleneck` inside the SAME prefill command buffer.
        if (self.config.mode == .rec_gen) {
            const bottleneck_buf = &self.open_bottleneck.?;
            if (num_levels == 1) {
                self.open_bottleneck_len = r_counts[0];
                if (r_counts[0] > 0) {
                    const tok_off = @as(u64, @intCast(full_l1_tokens)) * @sizeOf(u32);
                    try self.kernels.encodeEmbedLookup(
                        &enc,
                        BufferSlice.at(prompt_tok_buf, tok_off),
                        try self.weights.encEmbed(),
                        BufferSlice.whole(bottleneck_buf),
                        r_counts[0],
                        cfg.vocab_size,
                        cfg.d_0_enc,
                    );
                }
            } else {
                const r_top = r_counts[top_lvl];
                self.open_bottleneck_len = r_top;
                if (r_top > 0) {
                    const open_top = &self.open_enc_states[top_lvl].?;
                    try encodeCopyFloats(
                        self.kernels,
                        &enc,
                        BufferSlice.whole(open_top),
                        BufferSlice.whole(bottleneck_buf),
                        r_top,
                        d_model,
                    );
                }
            }
        }

        enc.end();
        enc_active = false;

        // Optionally capture aligned B-token prefix snapshot via GPU-to-GPU blit on the SAME CommandBuffer.
        var pending_capture: ?MetalPrefixSnapshot = null;
        errdefer if (pending_capture) |*cs| cs.deinit();
        if (capture_out != null and !cfg.hasAnyGdnLayer()) {
            const cap_len = (active_prompt.len / meta_size) * meta_size;
            if (cap_len >= meta_size and prefill_arena != null) {
                var enc_out_slices: [MAX_LEVELS]BufferSlice = undefined;
                for (0..num_levels) |lvl| {
                    enc_out_slices[lvl] = BufferSlice.at(&prefill_arena.?, prefill_enc_offs[lvl]);
                }
                pending_capture = try allocAndEncodeCaptureSnapshot(
                    self.allocator,
                    self.device,
                    &cmd,
                    cfg,
                    &self.cum_strides,
                    active_prompt[0..cap_len],
                    self.enc_kv,
                    &enc_out_slices,
                    if (self.indexer_k_buf) |*b| b else null,
                    self.indexer_k_len,
                );
            }
        }

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill");
        self.recordCommandTiming(sample, true, if (use_recall_prefill) 2 else 1);

        if (capture_out) |out_slot| {
            if (out_slot.*) |*old| old.deinit();
            out_slot.* = pending_capture;
            pending_capture = null;
        }

        // Post-prefill RecGen residency release (PHOTON_SPEC §5.1 Step 3).
        if (self.config.mode == .rec_gen) {
            if (self.config.retain_encoder_for_multiturn) {
                self.retained_tokens.clearRetainingCapacity();
                try self.retained_tokens.appendSlice(self.allocator, active_prompt);
            } else {
                _ = self.releaseLowerEncoders();
            }
        }

        self.counters.tokens_ingested = @intCast(active_prompt.len);
        self.counters.tokens_prefilled = @intCast(active_prompt.len);
        self.has_gpu_argmax_tok = self.canUseGpuArgmax();
        self.is_prefilled = true;
    }

    /// Initializes an incremental chunked prefill session for `tokens` so callers
    /// (such as `ConcurrentScheduler.stepTick`) can interleave `B`-aligned prefill chunks
    /// with active decode ticks without head-of-line latency spikes.
    /// Pair with repeated `stepPrefillChunk(max_chunk_tokens)` calls until it returns `true`.
    pub fn beginChunkedPrefill(
        self: *MetalSession,
        tokens: []const u32,
        prefix_snapshot: ?*const MetalPrefixSnapshot,
        prefix_match_len: usize,
        capture_prefix_out: ?*?MetalPrefixSnapshot,
    ) RuntimeError!void {
        if (self.cancelled) return error.Cancelled;
        if (tokens.len > self.config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }

        const cfg = &self.weights.config;
        for (tokens) |tok| {
            if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
        }

        const num_levels = cfg.num_levels;
        const d_model = cfg.d_model;
        const meta_size = self.cum_strides[num_levels];

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var r_counts: [MAX_LEVELS]usize = @splat(0);
        q_counts[0] = tokens.len;
        for (0..num_levels) |lvl| {
            q_counts[lvl + 1] = tokens.len / self.cum_strides[lvl + 1];
            r_counts[lvl] = q_counts[lvl] % cfg.chunk_sizes[lvl];
        }

        const needs_enc_embed = (q_counts[1] > 0) or (self.config.mode == .rec_gen and num_levels == 1 and r_counts[0] > 0);
        if (needs_enc_embed) {
            _ = try self.weights.encEmbed();
        }
        for (0..num_levels) |lvl| {
            if (q_counts[lvl + 1] > 0) {
                _ = try self.weights.chunker(lvl);
                _ = try self.weights.encoder(lvl);
            }
        }

        const prompt_copy: []u32 = if (tokens.len > 0)
            try self.allocator.dupe(u32, tokens)
        else
            &.{};
        var prompt_owned = prompt_copy.len > 0;
        errdefer if (prompt_owned) self.allocator.free(prompt_copy);

        try self.reset();
        if (prompt_copy.len > 0) {
            try self.penalty_state.recordPromptTokens(self.allocator, prompt_copy);
        }

        var st = ChunkedPrefillState{
            .prompt = prompt_copy,
            .q_counts = q_counts,
            .r_counts = r_counts,
            .aligned_len = q_counts[num_levels] * meta_size,
            .capture_prefix_out = capture_prefix_out,
        };
        prompt_owned = false;
        errdefer st.deinit(self.allocator);

        if (prompt_copy.len > 0) {
            st.prompt_tok_buf = try self.device.allocShared(prompt_copy.len * @sizeOf(u32));
            try st.prompt_tok_buf.?.writeSlice(u32, prompt_copy);
        }

        for (0..num_levels) |lvl| {
            if (q_counts[lvl + 1] > 0) {
                const out_bytes = try checkedFloatBytes(q_counts[lvl + 1] * d_model);
                st.enc_out_bufs[lvl] = try self.device.allocPrivate(@intCast(out_bytes));
            }
        }

        const use_indexer_recall = self.effective_sparse_recall_k > 0;
        if (prefix_snapshot) |snap| {
            const valid_recall = (!use_indexer_recall) or
                (snap.indexer_k_buf != null and snap.indexer_k_len >= prefix_match_len / meta_size);
            if (!cfg.hasAnyGdnLayer() and
                prefix_match_len >= meta_size and
                prefix_match_len % meta_size == 0 and
                prefix_match_len <= prompt_copy.len and
                prefix_match_len <= snap.prefix_tokens.len and
                snap.num_levels == num_levels and
                snap.meta_stride == meta_size and
                snap.kv_precision == self.kv_precision and
                valid_recall and
                std.mem.eql(u32, prompt_copy[0..prefix_match_len], snap.prefix_tokens[0..prefix_match_len]))
            {
                var levels_ok = true;
                for (0..num_levels) |lvl| {
                    if (snap.levels[lvl]) |*ls| {
                        const ql = prefix_match_len / self.cum_strides[lvl + 1];
                        if (ls.enc_kv_len < ql or ls.kv_precision != self.kv_precision) {
                            levels_ok = false;
                            break;
                        }
                    } else {
                        levels_ok = false;
                        break;
                    }
                }
                if (levels_ok) {
                    st.effective_match_len = prefix_match_len;
                    st.q_match[0] = prefix_match_len;
                    for (0..num_levels) |lvl| {
                        st.q_match[lvl + 1] = prefix_match_len / self.cum_strides[lvl + 1];
                    }
                }
            }
        }
        self.last_prefill_cached_tokens = st.effective_match_len;

        // Blit-restore matched coarse prefix state immediately so `prefix_snapshot` is not
        // borrowed across subsequent scheduler ticks.
        if (st.effective_match_len > 0) {
            const snap = prefix_snapshot.?;
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            for (0..num_levels) |lvl| {
                const ls = &snap.levels[lvl].?;
                try encodeBlitRestoreKv(&cmd, ls, &self.enc_kv[lvl], st.q_match[lvl + 1]);
                const out_bytes = try checkedFloatBytes(st.q_match[lvl + 1] * d_model);
                try cmd.encodeBlitCopy(&ls.enc_out_buf, 0, &st.enc_out_bufs[lvl].?, 0, out_bytes);
            }
            if (use_indexer_recall and self.indexer_k_buf != null) {
                const idx_bytes = try checkedFloatBytes(st.q_match[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)));
                try cmd.encodeBlitCopy(&snap.indexer_k_buf.?, 0, &self.indexer_k_buf.?, 0, idx_bytes);
                self.indexer_k_len = st.q_match[num_levels];
            }
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_chunk_prefix_restore");
            self.recordCommandTiming(sample, true, 1);

            if (use_indexer_recall) {
                try self.history_tokens.appendSlice(self.allocator, prompt_copy[0..st.effective_match_len]);
            }
            st.encoded_aligned_tokens = st.effective_match_len;
        }

        self.chunked_prefill = st;
    }

    /// Advances an active chunked prefill by at most `max_chunk_tokens` (rounded down to a
    /// positive multiple of `B = cum_strides[num_levels]`).
    /// Returns `false` when additional chunks remain, or `true` when prefill has finished and
    /// `last_logits` / first-token state is ready (matching monolithic `prefill()` parity).
    pub fn stepPrefillChunk(self: *MetalSession, max_chunk_tokens: usize) RuntimeError!bool {
        if (self.cancelled) return error.Cancelled;
        const st = if (self.chunked_prefill) |*s| s else return error.SessionNotPrefilled;

        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const meta_size = self.cum_strides[num_levels];
        const use_indexer_recall = self.effective_sparse_recall_k > 0;

        const ENC_PREFILL_CHUNK_ROWS: usize = 2048;
        const RECALL_MAT_BATCH_BLOCKS: usize = 64;

        const remaining_aligned = st.aligned_len - st.encoded_aligned_tokens;
        const chunk_toks: usize = if (max_chunk_tokens == 0)
            @max(remaining_aligned, meta_size)
        else if (max_chunk_tokens < meta_size)
            meta_size
        else
            (max_chunk_tokens / meta_size) * meta_size;

        // Intermediate B-aligned encoder chunk: advance enc_kv[0..L-1], enc_out_bufs[0..L-1],
        // indexer_k_buf, and history_tokens without stalling sibling decode streams.
        if (remaining_aligned > chunk_toks) {
            const tok_start = st.encoded_aligned_tokens;
            const tok_end = tok_start + chunk_toks;
            const l0_rows = chunk_toks / cfg.chunk_sizes[0];
            const enc_chunk_cap: usize = @min(l0_rows, ENC_PREFILL_CHUNK_ROWS);

            var planner = ArenaPlanner{};
            const x0_off = try planner.reserveFloats(enc_chunk_cap * cfg.chunk_sizes[0] * cfg.d_0_enc);
            const agg_off = try planner.reserveFloats(enc_chunk_cap * d_model);
            var max_chunk_norm_elems: usize = 1;
            for (0..num_levels) |lvl| {
                const nr = chunk_toks / self.cum_strides[lvl + 1];
                const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
                const elems: usize = @as(usize, @min(nr, ENC_PREFILL_CHUNK_ROWS)) * flat_in;
                if (elems > max_chunk_norm_elems) max_chunk_norm_elems = elems;
            }
            const chunk_normed_off = try planner.reserveFloats(max_chunk_norm_elems);
            const chunk_tf = try TransformerScratchLayout.reserve(&planner, cfg, enc_chunk_cap);
            var f16_off: u64 = 0;
            var has_f16 = false;
            const ch_q_dim = cfg.n_heads * cfg.head_dim;
            const ch_max_layer_in = @max(d_model, @max(ch_q_dim, cfg.d_ff));
            if (self.weights.precision == .i8_row_f16) {
                const max_f16_elems = @max(enc_chunk_cap * ch_max_layer_in, max_chunk_norm_elems);
                f16_off = try planner.reserveHalfs(max_f16_elems);
                has_f16 = true;
            }
            const chunk_hint8 = try Hint8ScratchOffsets.reserve(&planner, self.weights.has_hint8_weights, enc_chunk_cap, ch_max_layer_in, max_chunk_norm_elems);
            var chunk_arena = try self.device.allocPrivate(planner.totalBytes());
            defer chunk_arena.deinit();

            const x0_slice = BufferSlice.at(&chunk_arena, x0_off);
            const agg_slice = BufferSlice.at(&chunk_arena, agg_off);
            const chunk_norm_slice = BufferSlice.at(&chunk_arena, chunk_normed_off);
            const chunk_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
                .gdn_zero_buf = self.gdnZeroBuf(),
                .precision = self.weights.precision,
                .f16_scratch = if (has_f16) BufferSlice.at(&chunk_arena, f16_off) else null,
                .hint8_scratch = chunk_hint8.bind(&chunk_arena),
                .gpu_stats = &self.gpu_stats,
            };

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            var enc_active = true;
            errdefer if (enc_active) enc.end();

            const prompt_tok_buf = &st.prompt_tok_buf.?;
            for (0..num_levels) |lvl| {
                const c_l = cfg.chunk_sizes[lvl];
                const row_begin = tok_start / self.cum_strides[lvl + 1];
                const row_end = tok_end / self.cum_strides[lvl + 1];
                const chunker_w = try self.weights.chunker(lvl);
                const encoder_w = try self.weights.encoder(lvl);
                const enc_out_buf = &st.enc_out_bufs[lvl].?;

                var row_cursor = row_begin;
                while (row_cursor < row_end) {
                    const cur_rows: usize = @min(ENC_PREFILL_CHUNK_ROWS, row_end - row_cursor);
                    if (lvl == 0) {
                        const tok_byte_off = @as(u64, @intCast(row_cursor * c_l)) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(prompt_tok_buf, tok_byte_off),
                            try self.weights.encEmbed(),
                            x0_slice,
                            cur_rows * c_l,
                            cfg.vocab_size,
                            cfg.d_0_enc,
                        );
                        enc.memoryBarrier();
                        try encodeChunker(
                            chunk_lin,
                            &enc,
                            chunker_w,
                            x0_slice,
                            chunk_norm_slice,
                            agg_slice,
                            cur_rows,
                            c_l,
                            cfg.d_0_enc,
                            d_model,
                            cfg.norm_eps,
                        );
                    } else {
                        const prev_buf = &st.enc_out_bufs[lvl - 1].?;
                        const prev_off = @as(u64, @intCast(row_cursor * c_l * d_model)) * @sizeOf(f32);
                        try encodeChunker(
                            chunk_lin,
                            &enc,
                            chunker_w,
                            BufferSlice.at(prev_buf, prev_off),
                            chunk_norm_slice,
                            agg_slice,
                            cur_rows,
                            c_l,
                            d_model,
                            d_model,
                            cfg.norm_eps,
                        );
                    }

                    const out_off = @as(u64, @intCast(row_cursor * d_model)) * @sizeOf(f32);
                    try encodeEncoderStack(
                        chunk_lin,
                        &enc,
                        cfg,
                        self.weights,
                        lvl,
                        encoder_w,
                        chunk_tf,
                        &chunk_arena,
                        &self.enc_kv[lvl],
                        &self.enc_gdn[lvl],
                        agg_slice,
                        BufferSlice.at(enc_out_buf, out_off),
                        cur_rows,
                    );

                    row_cursor += cur_rows;
                    if (row_cursor < row_end) {
                        enc.end();
                        enc_active = false;
                        const sub_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_chunk_enc_sub");
                        self.recordCommandTiming(sub_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                    }
                }

                const delta_rows = row_end - row_begin;
                self.counters.chunker_invocations[lvl] += @intCast(delta_rows);
                self.counters.chunker_prefill_invocations[lvl] += @intCast(delta_rows);
                self.counters.encoder_invocations[lvl] += @intCast(delta_rows);
                self.counters.enc_prefill_invocations[lvl] += @intCast(delta_rows);
                self.counters.cache_updates[lvl] += @intCast(delta_rows);

                if (lvl == top_lvl and use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const src_off = @as(u64, @intCast(row_begin * d_model)) * @sizeOf(f32);
                    const dst_off = @as(u64, @intCast(row_begin * d_idx)) * @sizeOf(f32);
                    try self.kernels.encodeLinear(
                        &enc,
                        BufferSlice.at(enc_out_buf, src_off),
                        self.weights.indexerWK(),
                        null,
                        BufferSlice.at(&self.indexer_k_buf.?, dst_off),
                        delta_rows,
                        d_idx,
                        d_model,
                    );
                    enc.memoryBarrier();
                    self.indexer_k_len = row_end;
                }
            }

            enc.end();
            enc_active = false;

            const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_chunk");
            self.recordCommandTiming(sample, true, 1);

            if (use_indexer_recall) {
                try self.history_tokens.appendSlice(self.allocator, st.prompt[tok_start..tok_end]);
            }
            st.encoded_aligned_tokens = tok_end;
            return false;
        }

        // Final chunk: encode any remaining aligned + non-B-aligned tail tokens, finish
        // Lightning Indexer recall, top-down decoders, SWA dec[0], lm_head, optional prefix
        // snapshot capture, and RecGen lower-encoder release.
        const active_prompt = st.prompt;
        const tok_start = st.encoded_aligned_tokens;
        const q_counts = st.q_counts;
        const r_counts = st.r_counts;

        if (use_indexer_recall and tok_start < active_prompt.len) {
            try self.history_tokens.appendSlice(self.allocator, active_prompt[tok_start..]);
        }

        const use_swa_prefill = active_prompt.len > 0;
        const prefill_num_metas: usize = if (use_swa_prefill) ((active_prompt.len - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = if (use_swa_prefill) active_prompt.len / meta_size else 0;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, cfg.local_swa_window)
        else
            0;
        const use_recall_prefill = prefill_max_elig > 0;

        var n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        var tail_start: [MAX_LEVELS + 1]usize = @splat(0);
        var tail_n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        var tail_meta_start: usize = 0;
        var tail_tok_start: usize = 0;
        var tail_tok_len: usize = 0;
        var tail_num_metas: usize = 0;
        if (use_swa_prefill) {
            n_pref[0] = active_prompt.len;
            for (1..num_levels + 1) |l| {
                n_pref[l] = (active_prompt.len + self.cum_strides[l] - 1) / self.cum_strides[l];
            }
            const swa_receptive_len = cfg.decLayersAt(0) * @as(usize, cfg.local_swa_window) + 1;
            const dec0_has_gdn = cfg.has_gdn_layers and cfg.dec_gdn_mask[0] != 0;
            tail_meta_start = if (!dec0_has_gdn and active_prompt.len > swa_receptive_len)
                (active_prompt.len - swa_receptive_len) / meta_size
            else
                0;
            tail_tok_start = tail_meta_start * meta_size;
            tail_tok_len = active_prompt.len - tail_tok_start;
            tail_num_metas = prefill_num_metas - tail_meta_start;
            tail_start[0] = tail_tok_start;
            tail_n_pref[0] = tail_tok_len;
            for (1..num_levels + 1) |l| {
                tail_start[l] = tail_tok_start / self.cum_strides[l];
                tail_n_pref[l] = n_pref[l] - tail_start[l];
            }
        }
        const score_q_start: usize = if (use_recall_prefill and tail_meta_start > 0) tail_meta_start - 1 else 0;
        const score_q_len: usize = if (use_recall_prefill) q_counts[num_levels] - score_q_start else 0;

        var prefill_arena: ?Buffer = null;
        defer if (prefill_arena) |*b| b.deinit();

        var prefill_halo_emb_off: u64 = 0;
        var prefill_tf: TransformerScratchLayout = undefined;
        var prefill_x0_off: u64 = 0;
        var prefill_agg_off: u64 = 0;
        var prefill_chunk_normed_off: u64 = 0;
        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        var prefill_hint8 = Hint8ScratchOffsets{};
        var prefill_idx_q_off: u64 = 0;
        var swa_cond_a_off: u64 = 0;
        var swa_cond_b_off: u64 = 0;
        var swa_u_all_off: u64 = 0;
        var swa_e_dec_off: u64 = 0;
        var swa_tok_out_off: u64 = 0;
        var swa_batched_layout: SwaBatchedScratchLayout = undefined;
        var swa_tmp_kv: ?MetalKvCache = null;
        defer if (swa_tmp_kv) |*kv| kv.deinit();

        const rem_l0_rows = q_counts[1] - (tok_start / cfg.chunk_sizes[0]);
        if (rem_l0_rows > 0 or use_swa_prefill) {
            var planner = ArenaPlanner{};
            const enc_chunk_cap: usize = if (rem_l0_rows > 0) @min(rem_l0_rows, ENC_PREFILL_CHUNK_ROWS) else 1;
            var max_tf_seq: usize = enc_chunk_cap;
            var max_chunk_norm_elems: usize = 1;

            if (rem_l0_rows > 0) {
                prefill_x0_off = try planner.reserveFloats(enc_chunk_cap * cfg.chunk_sizes[0] * cfg.d_0_enc);
                prefill_agg_off = try planner.reserveFloats(enc_chunk_cap * d_model);
                for (0..num_levels) |lvl| {
                    const row_begin = tok_start / self.cum_strides[lvl + 1];
                    const rem_rows = q_counts[lvl + 1] - row_begin;
                    if (rem_rows == 0) continue;
                    const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
                    const elems: usize = @as(usize, @min(rem_rows, ENC_PREFILL_CHUNK_ROWS)) * flat_in;
                    if (elems > max_chunk_norm_elems) max_chunk_norm_elems = elems;
                }
                prefill_chunk_normed_off = try planner.reserveFloats(max_chunk_norm_elems);
            }

            if (use_swa_prefill) {
                var max_u_elems: usize = tail_n_pref[1] * cfg.prefix_lens[0] * d_0_dec;
                var max_local_hi: usize = 1;
                for (1..num_levels) |lvl| {
                    const u_elems = tail_n_pref[lvl + 1] * cfg.prefix_lens[lvl] * d_model;
                    if (u_elems > max_u_elems) max_u_elems = u_elems;
                    const win = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
                    if (win > max_local_hi) max_local_hi = win;
                }
                if (max_local_hi > max_tf_seq) max_tf_seq = max_local_hi;

                swa_cond_a_off = try planner.reserveFloats(tail_n_pref[1] * d_model);
                swa_cond_b_off = try planner.reserveFloats(tail_n_pref[1] * d_model);
                swa_u_all_off = try planner.reserveFloats(max_u_elems);
                swa_e_dec_off = try planner.reserveFloats(tail_tok_len * d_0_dec);
                swa_tok_out_off = try planner.reserveFloats(tail_tok_len * d_0_dec);
                swa_batched_layout = try SwaBatchedScratchLayout.reserve(
                    &planner,
                    cfg,
                    tail_n_pref[1] * cfg.prefix_lens[0],
                    tail_tok_len,
                );
                if (num_levels > 1) {
                    swa_tmp_kv = try MetalKvCache.init(self.device, cfg.maxStackLayers(), cfg.n_kv_heads, cfg.head_dim, max_local_hi);
                }
            }

            if (use_recall_prefill) {
                const recall_batch_blocks: usize = @min(prefill_max_elig, RECALL_MAT_BATCH_BLOCKS);
                const recall_mat_rows: usize = @max(meta_size, recall_batch_blocks * 2 * meta_size);
                if (recall_mat_rows > max_tf_seq) max_tf_seq = recall_mat_rows;
                prefill_halo_emb_off = try planner.reserveFloats(recall_mat_rows * d_0_dec);
                if (use_indexer_recall and score_q_len > 0) {
                    prefill_idx_q_off = try planner.reserveFloats(score_q_len * @as(usize, @intCast(cfg.lightning_indexer_dim)));
                }
            }
            prefill_tf = try TransformerScratchLayout.reserve(&planner, cfg, max_tf_seq);

            {
                const q_dim = cfg.n_heads * cfg.head_dim;
                const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
                const max_rows_swa: usize = if (use_swa_prefill)
                    @max(tail_n_pref[1] * cfg.prefix_lens[0], tail_tok_len)
                else
                    0;
                const max_rows = @max(max_tf_seq, max_rows_swa);
                if (self.weights.precision == .i8_row_f16) {
                    const max_f16_elems = @max(max_rows * max_layer_in, max_chunk_norm_elems);
                    prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
                    prefill_has_f16 = true;
                }
                prefill_hint8 = try Hint8ScratchOffsets.reserve(&planner, self.weights.has_hint8_weights, max_rows, max_layer_in, max_chunk_norm_elems);
            }

            prefill_arena = try self.device.allocPrivate(planner.totalBytes());
        }

        // Host open-token bookkeeping
        const full_l1_tokens = q_counts[1] * cfg.chunk_sizes[0];
        self.open_tokens_len = r_counts[0];
        if (r_counts[0] > 0) {
            @memcpy(self.open_tokens[0..r_counts[0]], active_prompt[full_l1_tokens..active_prompt.len]);
            if (self.meta_pending_tokens.len > 0) {
                @memcpy(self.meta_pending_tokens[0..r_counts[0]], active_prompt[full_l1_tokens..active_prompt.len]);
            }
        }
        self.meta_pending_len = if (self.meta_pending_tokens.len > 0) r_counts[0] else 0;
        for (1..num_levels) |lvl| {
            self.open_enc_counts[lvl] = r_counts[lvl];
        }

        var prefill_scores_buf: ?Buffer = if (use_recall_prefill)
            try self.device.allocShared(score_q_len * q_counts[num_levels] * @sizeOf(f32))
        else
            null;
        defer if (prefill_scores_buf) |*b| b.deinit();

        var prefill_recall_kv: ?MetalKvCache = null;
        defer if (prefill_recall_kv) |*rkv| rkv.deinit();
        var prefill_sel_counts_buf: ?Buffer = null;
        defer if (prefill_sel_counts_buf) |*b| b.deinit();
        var prefill_sel_blocks_buf: ?Buffer = null;
        defer if (prefill_sel_blocks_buf) |*b| b.deinit();
        var prefill_recall_tok_buf: ?Buffer = null;
        defer if (prefill_recall_tok_buf) |*b| b.deinit();
        var prefill_rope_buf: ?Buffer = null;
        defer if (prefill_rope_buf) |*b| b.deinit();

        var prefill_unique_blocks: []u32 = &.{};
        defer if (prefill_unique_blocks.len > 0) self.allocator.free(prefill_unique_blocks);
        var prefill_pending_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        var enc_active = true;
        errdefer if (enc_active) enc.end();

        // 1. Finish remaining bottom-up encoder chunks + trailing open encoder states + Lightning Indexer scores.
        if (q_counts[1] > 0) {
            const arena_ref = &prefill_arena.?;
            const x0_slice = BufferSlice.at(arena_ref, prefill_x0_off);
            const agg_slice = BufferSlice.at(arena_ref, prefill_agg_off);
            const chunk_norm_slice = BufferSlice.at(arena_ref, prefill_chunk_normed_off);
            const prefill_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
                .gdn_zero_buf = self.gdnZeroBuf(),
                .precision = self.weights.precision,
                .f16_scratch = if (prefill_has_f16) BufferSlice.at(arena_ref, prefill_f16_off) else null,
                .hint8_scratch = prefill_hint8.bind(arena_ref),
                .gpu_stats = &self.gpu_stats,
            };

            for (0..num_levels) |lvl| {
                const num_full = q_counts[lvl + 1];
                if (num_full == 0) continue;

                const c_l = cfg.chunk_sizes[lvl];
                const chunker_w = try self.weights.chunker(lvl);
                const encoder_w = try self.weights.encoder(lvl);
                const enc_out_buf = &st.enc_out_bufs[lvl].?;

                const row_begin = tok_start / self.cum_strides[lvl + 1];
                const newly_encoded = num_full - row_begin;
                var row_cursor = row_begin;
                while (row_cursor < num_full) {
                    const cur_rows: usize = @min(ENC_PREFILL_CHUNK_ROWS, num_full - row_cursor);
                    if (lvl == 0) {
                        const tok_byte_off = @as(u64, @intCast(row_cursor * c_l)) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&st.prompt_tok_buf.?, tok_byte_off),
                            try self.weights.encEmbed(),
                            x0_slice,
                            cur_rows * c_l,
                            cfg.vocab_size,
                            cfg.d_0_enc,
                        );
                        enc.memoryBarrier();
                        try encodeChunker(
                            prefill_lin,
                            &enc,
                            chunker_w,
                            x0_slice,
                            chunk_norm_slice,
                            agg_slice,
                            cur_rows,
                            c_l,
                            cfg.d_0_enc,
                            d_model,
                            cfg.norm_eps,
                        );
                    } else {
                        const prev_buf = &st.enc_out_bufs[lvl - 1].?;
                        const prev_off = @as(u64, @intCast(row_cursor * c_l * d_model)) * @sizeOf(f32);
                        try encodeChunker(
                            prefill_lin,
                            &enc,
                            chunker_w,
                            BufferSlice.at(prev_buf, prev_off),
                            chunk_norm_slice,
                            agg_slice,
                            cur_rows,
                            c_l,
                            d_model,
                            d_model,
                            cfg.norm_eps,
                        );
                    }

                    const out_off = @as(u64, @intCast(row_cursor * d_model)) * @sizeOf(f32);
                    try encodeEncoderStack(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights,
                        lvl,
                        encoder_w,
                        prefill_tf,
                        arena_ref,
                        &self.enc_kv[lvl],
                        &self.enc_gdn[lvl],
                        agg_slice,
                        BufferSlice.at(enc_out_buf, out_off),
                        cur_rows,
                    );

                    row_cursor += cur_rows;
                    if (row_cursor < num_full) {
                        enc.end();
                        enc_active = false;
                        const sub_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_chunk_enc_sub");
                        self.recordCommandTiming(sub_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                    }
                }

                self.counters.chunker_invocations[lvl] += @intCast(newly_encoded);
                self.counters.chunker_prefill_invocations[lvl] += @intCast(newly_encoded);
                self.counters.encoder_invocations[lvl] += @intCast(newly_encoded);
                self.counters.enc_prefill_invocations[lvl] += @intCast(newly_encoded);
                self.counters.cache_updates[lvl] += @intCast(newly_encoded);

                if (lvl == top_lvl and use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    if (newly_encoded > 0) {
                        const new_src_off = @as(u64, @intCast(row_begin * d_model)) * @sizeOf(f32);
                        const new_dst_off = @as(u64, @intCast(row_begin * d_idx)) * @sizeOf(f32);
                        try self.kernels.encodeLinear(
                            &enc,
                            BufferSlice.at(enc_out_buf, new_src_off),
                            self.weights.indexerWK(),
                            null,
                            BufferSlice.at(&self.indexer_k_buf.?, new_dst_off),
                            newly_encoded,
                            d_idx,
                            d_model,
                        );
                    }
                    self.indexer_k_len = num_full;
                    if (use_recall_prefill and prefill_scores_buf != null and score_q_len > 0) {
                        if (newly_encoded > 0) enc.memoryBarrier();
                        const q_src_off = @as(u64, @intCast(score_q_start * d_model)) * @sizeOf(f32);
                        const idx_q_slice = BufferSlice.at(arena_ref, prefill_idx_q_off);
                        try self.kernels.encodeLinear(
                            &enc,
                            BufferSlice.at(enc_out_buf, q_src_off),
                            self.weights.indexerWQ(),
                            null,
                            idx_q_slice,
                            score_q_len,
                            d_idx,
                            d_model,
                        );
                        enc.memoryBarrier();
                        try self.kernels.encodeLightningIndexerScores(
                            &enc,
                            idx_q_slice,
                            idx_k_slice,
                            self.weights.indexerWHead(),
                            BufferSlice.whole(&prefill_scores_buf.?),
                            score_q_len,
                            num_full,
                            score_q_start,
                            h_idx,
                            d_h_idx,
                            num_full,
                        );
                    }
                    enc.memoryBarrier();
                }
            }

            // Save trailing open partial encoder states at levels 1 .. L - 1.
            for (1..num_levels) |lvl| {
                const open_cnt = r_counts[lvl];
                if (open_cnt > 0) {
                    const start_idx = q_counts[lvl + 1] * cfg.chunk_sizes[lvl];
                    const src_off = @as(u64, @intCast(start_idx * d_model)) * @sizeOf(f32);
                    const prev_buf = &st.enc_out_bufs[lvl - 1].?;
                    const dst_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(
                        self.kernels,
                        &enc,
                        BufferSlice.at(prev_buf, src_off),
                        BufferSlice.whole(dst_buf),
                        open_cnt,
                        d_model,
                    );
                }
            }
        }

        // Sparse recall top-K selection if eligible historical blocks exist.
        var next_n_sel_prefill: usize = 0;
        if (use_recall_prefill) {
            enc.end();
            enc_active = false;
            const sample1 = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_chunk_enc_scores");
            self.recordCommandTiming(sample1, true, 1);

            const k_blk: usize = @intCast(self.effective_sparse_recall_k);
            const q_top = q_counts[num_levels];
            const scores_f32 = try prefill_scores_buf.?.asSliceConst(f32);

            prefill_sel_counts_buf = try self.device.allocShared(tail_num_metas * @sizeOf(u32));
            prefill_sel_blocks_buf = try self.device.allocShared(tail_num_metas * k_blk * @sizeOf(u32));

            const sel_counts_u32 = try prefill_sel_counts_buf.?.asSliceMut(u32);
            const sel_blocks_u32 = try prefill_sel_blocks_buf.?.asSliceMut(u32);
            @memset(sel_counts_u32, 0);
            @memset(sel_blocks_u32, 0);

            const used_block = try self.allocator.alloc(bool, prefill_max_elig);
            defer self.allocator.free(used_block);
            @memset(used_block, false);

            for (0..tail_num_metas) |g_local| {
                const g = tail_meta_start + g_local;
                if (g == 0) continue;
                const elig = photon.ops.eligibleRecallBlockCount(g, meta_size, cfg.local_swa_window);
                if (elig == 0) continue;
                const row_idx = g - 1 - score_q_start;
                const score_row = scores_f32[row_idx * q_top .. (row_idx + 1) * q_top];
                const dst = sel_blocks_u32[g_local * k_blk .. (g_local + 1) * k_blk];
                const n_sel = photon.ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst);
                sel_counts_u32[g_local] = @intCast(n_sel);
                for (dst[0..n_sel]) |blk| used_block[blk] = true;
            }

            const next_elig = photon.ops.eligibleRecallBlockCount(prefill_g_next, meta_size, cfg.local_swa_window);
            next_n_sel_prefill = if (prefill_g_next >= 1 and next_elig > 0) blk: {
                const row_idx = prefill_g_next - 1 - score_q_start;
                break :blk photon.ops.selectTopKRecallBlocks(
                    scores_f32[row_idx * q_top .. (row_idx + 1) * q_top],
                    next_elig,
                    k_blk,
                    &self.pending_recall_blocks,
                );
            } else 0;
            self.pending_recall_count = next_n_sel_prefill;
            for (self.pending_recall_blocks[0..next_n_sel_prefill]) |blk| used_block[blk] = true;
            if (tail_num_metas > 0) {
                const last_gl = tail_num_metas - 1;
                const last_cnt: usize = sel_counts_u32[last_gl];
                self.last_used_recall_count = last_cnt;
                @memcpy(self.last_used_recall_blocks[0..last_cnt], sel_blocks_u32[last_gl * k_blk ..][0..last_cnt]);
            } else {
                self.last_used_recall_count = 0;
            }

            const block_to_slot = try self.allocator.alloc(u32, prefill_max_elig);
            defer self.allocator.free(block_to_slot);
            @memset(block_to_slot, 0);

            var n_unique: usize = 0;
            for (used_block) |u| {
                if (u) n_unique += 1;
            }

            if (n_unique > 0) {
                prefill_unique_blocks = try self.allocator.alloc(u32, n_unique);
                var cursor: usize = 0;
                for (0..prefill_max_elig) |m| {
                    if (used_block[m]) {
                        block_to_slot[m] = @intCast(cursor);
                        prefill_unique_blocks[cursor] = @intCast(m);
                        cursor += 1;
                    }
                }

                for (0..tail_num_metas) |g_local| {
                    const n_sel: usize = sel_counts_u32[g_local];
                    const dst = sel_blocks_u32[g_local * k_blk .. (g_local + 1) * k_blk];
                    for (0..n_sel) |bi| {
                        dst[bi] = block_to_slot[dst[bi]];
                    }
                }
                for (0..next_n_sel_prefill) |bi| {
                    prefill_pending_slots[bi] = block_to_slot[self.pending_recall_blocks[bi]];
                }

                const has_blk0 = (prefill_unique_blocks[0] == 0);
                const halo_start: usize = if (has_blk0) 1 else 0;
                const n_halo = n_unique - halo_start;
                const span_len = 2 * meta_size;
                const total_tok_pack = (if (has_blk0) meta_size else 0) + n_halo * span_len;

                prefill_recall_tok_buf = try self.device.allocShared(total_tok_pack * @sizeOf(u32));
                prefill_rope_buf = try self.device.allocShared(n_unique * @sizeOf(u32));
                const tok_pack = try prefill_recall_tok_buf.?.asSliceMut(u32);
                const rope_u32 = try prefill_rope_buf.?.asSliceMut(u32);

                const r_1 = cfg.prefix_lens[0];
                var pack_cursor: usize = 0;
                if (has_blk0) {
                    @memcpy(tok_pack[0..meta_size], active_prompt[0..meta_size]);
                    rope_u32[0] = @intCast(r_1);
                    pack_cursor = meta_size;
                }
                for (0..n_halo) |hi| {
                    const m: usize = prefill_unique_blocks[halo_start + hi];
                    const src_start = (m - 1) * meta_size;
                    @memcpy(
                        tok_pack[pack_cursor + hi * span_len .. pack_cursor + (hi + 1) * span_len],
                        active_prompt[src_start .. src_start + span_len],
                    );
                    rope_u32[halo_start + hi] = @intCast(src_start + r_1);
                }

                prefill_recall_kv = try MetalKvCache.init(self.device, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, n_unique * meta_size);
            }

            cmd.deinit();
            cmd = try self.device.beginCommandBuffer();
            enc = try cmd.beginComputeEncoderConcurrent();
            enc_active = true;
        }

        // 2. Open-chunk top-down decoder initialization (l = L .. 1)
        if (q_counts[num_levels] == 0) {
            try encodeCopyFloats(
                self.kernels,
                &enc,
                self.weights.startLatent(),
                self.activeRecSlice(top_lvl),
                1,
                d_model,
            );
        } else {
            const top_out_buf = &st.enc_out_bufs[top_lvl].?;
            const last_top_off = @as(u64, @intCast((q_counts[num_levels] - 1) * d_model)) * @sizeOf(f32);
            try encodeCopyFloats(
                self.kernels,
                &enc,
                BufferSlice.at(top_out_buf, last_top_off),
                self.activeRecSlice(top_lvl),
                1,
                d_model,
            );
        }

        const local_in_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in);
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);

        if (active_prompt.len == 0) {
            try self.encodeCascadeTopDownFrom(&enc, top_lvl);
        } else {
            const arena_ref = &prefill_arena.?;
            const prompt_tok_buf = &st.prompt_tok_buf.?;
            const prefill_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
                .gdn_zero_buf = self.gdnZeroBuf(),
                .precision = self.weights.precision,
                .f16_scratch = if (prefill_has_f16) BufferSlice.at(arena_ref, prefill_f16_off) else null,
                .hint8_scratch = prefill_hint8.bind(arena_ref),
                .gpu_stats = &self.gpu_stats,
            };
            const dec_lin = self.decodeLinearContext();

            // 2a. Open-chunk top-down initialization for levels `L - 1 .. 1`.
            var lvl_rev: usize = num_levels;
            while (lvl_rev > 1) {
                lvl_rev -= 1;
                const lvl = lvl_rev;
                const r_l = cfg.prefix_lens[lvl];
                const d_dec = cfg.decoderDimAt(lvl);
                const open_len = r_counts[lvl];
                const local_len = r_l + open_len;

                const conv_out = self.activeConvSlice(lvl);
                try dec_lin.encodeConverter(
                    &enc,
                    self.activeRecSlice(lvl),
                    self.weights.converter(lvl),
                    conv_out,
                    1,
                    d_model,
                    r_l,
                    d_dec,
                );
                enc.memoryBarrier();
                self.counters.converter_invocations[lvl] += 1;

                try encodeCopyFloats(self.kernels, &enc, conv_out, local_in_slice, r_l, d_dec);
                if (open_len > 0) {
                    const hist_dst = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.local_in + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32),
                    );
                    const open_buf = &self.open_enc_states[lvl].?;
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_buf), hist_dst, open_len, d_dec);
                }

                self.dec_gdn[lvl].reset();
                try encodeTransformerStackWithRope(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    &self.dec_gdn[lvl],
                    local_in_slice,
                    local_out_slice,
                    local_len,
                    cfg.dec_nope_mask[lvl],
                    .{},
                );
                self.counters.decoder_local_steps[lvl] += @intCast(local_len);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
            }

            // 2b. Compute level-1 conditioning latents for the receptive tail `[tail_start[1] .. n_pref[1])`.
            const tail_n_top = tail_n_pref[num_levels];
            var cond_is_a = true;
            if (tail_meta_start == 0) {
                try encodeCopyFloats(self.kernels, &enc, self.weights.startLatent(), BufferSlice.at(arena_ref, swa_cond_a_off), 1, d_model);
                if (tail_n_top > 1) {
                    const top_out_buf = &st.enc_out_bufs[top_lvl].?;
                    const dst_tail = BufferSlice.at(arena_ref, swa_cond_a_off + @as(u64, @intCast(d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(top_out_buf), dst_tail, tail_n_top - 1, d_model);
                }
            } else {
                const top_out_buf = &st.enc_out_bufs[top_lvl].?;
                const src_top_off = @as(u64, @intCast((tail_meta_start - 1) * d_model)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(top_out_buf, src_top_off), BufferSlice.at(arena_ref, swa_cond_a_off), tail_n_top, d_model);
            }

            var d_lvl_rev: usize = num_levels;
            while (d_lvl_rev > 1) {
                d_lvl_rev -= 1;
                const lvl = d_lvl_rev;
                const c_l = cfg.chunk_sizes[lvl];
                const r_l = cfg.prefix_lens[lvl];
                const n_curr = tail_n_pref[lvl + 1];
                const n_child = tail_n_pref[lvl];
                const child_global_start = tail_start[lvl];
                const cur_cond_slice = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
                const next_cond_off = if (cond_is_a) swa_cond_b_off else swa_cond_a_off;
                const u_all_slice = BufferSlice.at(arena_ref, swa_u_all_off);

                try prefill_lin.encodeConverter(&enc, cur_cond_slice, self.weights.converter(lvl), u_all_slice, n_curr, d_model, r_l, d_model);
                enc.memoryBarrier();

                const tmp_kv = &swa_tmp_kv.?;
                for (0..n_curr) |g0| {
                    const base = g0 * c_l;
                    const m: usize = @min(c_l, n_child - base);
                    const local_win = r_l + m - 1;
                    const pref_g = BufferSlice.at(arena_ref, swa_u_all_off + @as(u64, @intCast(g0 * r_l * d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, pref_g, local_in_slice, r_l, d_model);
                    if (m > 1) {
                        const prev_out_buf = &st.enc_out_bufs[lvl - 1].?;
                        const hist_g = BufferSlice.at(prev_out_buf, @as(u64, @intCast((child_global_start + base) * d_model)) * @sizeOf(f32));
                        const hist_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in + @as(u64, @intCast(r_l * d_model)) * @sizeOf(f32));
                        try encodeCopyFloats(self.kernels, &enc, hist_g, hist_dst, m - 1, d_model);
                    }
                    tmp_kv.reset();
                    try encodeTransformerStackWithRope(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(lvl),
                        prefill_tf,
                        arena_ref,
                        tmp_kv,
                        null,
                        local_in_slice,
                        local_out_slice,
                        local_win,
                        cfg.dec_nope_mask[lvl],
                        .{},
                    );
                    const slice_src = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_model)) * @sizeOf(f32));
                    const slice_dst = BufferSlice.at(arena_ref, next_cond_off + @as(u64, @intCast(base * d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, slice_src, slice_dst, m, d_model);
                }
                cond_is_a = !cond_is_a;
            }

            // 2c. Level-0 batched split-region SWA prefill over receptive tail `[tail_tok_start .. T_p)`.
            const tail_n_pref_1 = tail_n_pref[1];
            const tail_chunk1_start = tail_start[1];
            const r_1 = cfg.prefix_lens[0];
            const c_1 = cfg.chunk_sizes[0];
            const cond_l1 = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
            const u_l1_slice = BufferSlice.at(arena_ref, swa_u_all_off);
            try prefill_lin.encodeConverter(&enc, cond_l1, self.weights.converter(0), u_l1_slice, tail_n_pref_1, d_model, r_1, d_0_dec);
            enc.memoryBarrier();
            self.counters.converter_invocations[0] += @intCast(n_pref[1]);

            const e_dec_slice = BufferSlice.at(arena_ref, swa_e_dec_off);
            try self.kernels.encodeEmbedLookup(
                &enc,
                BufferSlice.at(prompt_tok_buf, @as(u64, @intCast(tail_tok_start)) * @sizeOf(u32)),
                self.weights.decEmbed(),
                e_dec_slice,
                tail_tok_len,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();

            const tok_out_slice = BufferSlice.at(arena_ref, swa_tok_out_off);
            const skv = &self.swa_kv;

            var prefill_recall_ctx: ?MetalPrefillRecallCtx = null;
            if (use_recall_prefill) {
                const active_rkv = &(self.recall_kv.?);
                if (prefill_unique_blocks.len > 0) {
                    const prkv = &(prefill_recall_kv.?);
                    const has_blk0 = (prefill_unique_blocks[0] == 0);
                    const halo_start: usize = if (has_blk0) 1 else 0;
                    const n_halo = prefill_unique_blocks.len - halo_start;
                    const span_len = 2 * meta_size;
                    const emb_mat_slice = BufferSlice.at(arena_ref, prefill_halo_emb_off);

                    if (has_blk0) {
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.whole(&prefill_recall_tok_buf.?),
                            self.weights.decEmbed(),
                            emb_mat_slice,
                            meta_size,
                            cfg.vocab_size,
                            d_0_dec,
                        );
                        enc.memoryBarrier();
                        try encodeMaterializeRecallBlocksTail(
                            prefill_lin,
                            &enc,
                            cfg,
                            self.weights.decoder(0),
                            prefill_tf,
                            arena_ref,
                            emb_mat_slice,
                            BufferSlice.whole(&prefill_rope_buf.?),
                            1,
                            meta_size,
                            meta_size,
                            0,
                            prkv,
                        );
                    }

                    var h_off: usize = 0;
                    const base_tok_off: usize = if (has_blk0) meta_size else 0;
                    while (h_off < n_halo) {
                        const b_cnt: usize = @min(RECALL_MAT_BATCH_BLOCKS, n_halo - h_off);
                        const tok_byte_off = @as(u64, @intCast(base_tok_off + h_off * span_len)) * @sizeOf(u32);
                        const rope_byte_off = @as(u64, @intCast(halo_start + h_off)) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&prefill_recall_tok_buf.?, tok_byte_off),
                            self.weights.decEmbed(),
                            emb_mat_slice,
                            b_cnt * span_len,
                            cfg.vocab_size,
                            d_0_dec,
                        );
                        enc.memoryBarrier();
                        try encodeMaterializeRecallBlocksTail(
                            prefill_lin,
                            &enc,
                            cfg,
                            self.weights.decoder(0),
                            prefill_tf,
                            arena_ref,
                            emb_mat_slice,
                            BufferSlice.at(&prefill_rope_buf.?, rope_byte_off),
                            b_cnt,
                            span_len,
                            meta_size,
                            (halo_start + h_off) * meta_size,
                            prkv,
                        );
                        h_off += b_cnt;
                    }

                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                    for (0..cfg.decLayersAt(0)) |li| {
                        const src_bufs = try prkv.layerBuffers(li);
                        const dst_bufs = try active_rkv.layerBuffers(li);
                        for (0..next_n_sel_prefill) |bi| {
                            const slot: usize = prefill_pending_slots[bi];
                            const src_off = @as(u64, @intCast(slot)) * blk_bytes;
                            const dst_off = @as(u64, @intCast(bi)) * blk_bytes;
                            try encodeCopyFloats(
                                self.kernels,
                                &enc,
                                BufferSlice.at(src_bufs.k_cache.buffer, src_bufs.k_cache.offset + src_off),
                                BufferSlice.at(dst_bufs.k_cache.buffer, dst_bufs.k_cache.offset + dst_off),
                                meta_size,
                                kv_dim,
                            );
                            try encodeCopyFloats(
                                self.kernels,
                                &enc,
                                BufferSlice.at(src_bufs.v_cache.buffer, src_bufs.v_cache.offset + src_off),
                                BufferSlice.at(dst_bufs.v_cache.buffer, dst_bufs.v_cache.offset + dst_off),
                                meta_size,
                                kv_dim,
                            );
                        }
                    }
                    active_rkv.len = next_n_sel_prefill * meta_size;
                    self.resident_recall_blocks = self.pending_recall_blocks;
                    self.resident_recall_count = next_n_sel_prefill;

                    prefill_recall_ctx = .{
                        .recall_kv = prkv,
                        .meta_sel_counts = BufferSlice.whole(&prefill_sel_counts_buf.?),
                        .meta_sel_blocks = BufferSlice.whole(&prefill_sel_blocks_buf.?),
                        .meta_stride = meta_size,
                        .max_k = @intCast(self.effective_sparse_recall_k),
                    };
                } else {
                    active_rkv.len = 0;
                    self.resident_recall_count = 0;
                }
                self.recall_kv_dirty = false;
                self.counters.recall_materializations += 1;
            }

            try encodeSwaDecoderStackBatchedWithRecallAtOffset(
                prefill_lin,
                &enc,
                cfg,
                self.weights.decoder(0),
                swa_batched_layout,
                arena_ref,
                u_l1_slice,
                e_dec_slice,
                tail_n_pref_1,
                r_1,
                c_1,
                tail_tok_len,
                tail_chunk1_start,
                tail_tok_start,
                null,
                tok_out_slice,
                if (r_counts[0] > 0) &self.dec_kv[0] else null,
                skv,
                &self.swa_gdn,
                prefill_recall_ctx,
            );
            self.counters.decoder_local_steps[0] += @intCast(n_pref[1] * r_1 + active_prompt.len);

            const last_tok_off = swa_tok_out_off + @as(u64, @intCast((tail_tok_len - 1) * d_0_dec)) * @sizeOf(f32);
            const last_tok_vec = BufferSlice.at(arena_ref, last_tok_off);
            try encodeCopyFloats(self.kernels, &enc, last_tok_vec, self.activeTokenRecSlice(), 1, d_0_dec);
            try dec_lin.encodeLinear(
                &enc,
                last_tok_vec,
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(&enc, 0);

            self.swa_tokens_written = active_prompt.len;
            skv.len = @min(active_prompt.len, @as(usize, cfg.local_swa_window) + 1);
            self.active_dec0_chunk_idx = q_counts[1];

            if (r_counts[0] > 0) {
                self.dec_kv[0].len = r_1;
                const last_u_off = swa_u_all_off + @as(u64, @intCast((tail_n_pref_1 - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, last_u_off), self.activeConvSlice(0), r_1, d_0_dec);
            } else {
                const conv_out = self.activeConvSlice(0);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[0] += 1;

                try encodeTransformerStackAtPosWithRope(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[0],
                    null,
                    conv_out,
                    local_out_slice,
                    r_1,
                    q_counts[1] * c_1,
                    cfg.dec_nope_mask[0],
                    .{},
                );
                self.counters.decoder_local_steps[0] += @intCast(r_1);
            }
        }

        // 3. Seed RecGen `open_bottleneck` inside the SAME final prefill command buffer.
        if (self.config.mode == .rec_gen) {
            const bottleneck_buf = &self.open_bottleneck.?;
            if (num_levels == 1) {
                self.open_bottleneck_len = r_counts[0];
                if (r_counts[0] > 0) {
                    const tok_off = @as(u64, @intCast(full_l1_tokens)) * @sizeOf(u32);
                    try self.kernels.encodeEmbedLookup(
                        &enc,
                        BufferSlice.at(&st.prompt_tok_buf.?, tok_off),
                        try self.weights.encEmbed(),
                        BufferSlice.whole(bottleneck_buf),
                        r_counts[0],
                        cfg.vocab_size,
                        cfg.d_0_enc,
                    );
                }
            } else {
                const r_top = r_counts[top_lvl];
                self.open_bottleneck_len = r_top;
                if (r_top > 0) {
                    const open_top = &self.open_enc_states[top_lvl].?;
                    try encodeCopyFloats(
                        self.kernels,
                        &enc,
                        BufferSlice.whole(open_top),
                        BufferSlice.whole(bottleneck_buf),
                        r_top,
                        d_model,
                    );
                }
            }
        }

        enc.end();
        enc_active = false;

        // Optionally capture aligned B-token prefix snapshot via GPU-to-GPU blit on the SAME CommandBuffer.
        var pending_capture: ?MetalPrefixSnapshot = null;
        errdefer if (pending_capture) |*cs| cs.deinit();
        if (st.capture_prefix_out != null and !cfg.hasAnyGdnLayer()) {
            const cap_len = st.aligned_len;
            if (cap_len >= meta_size) {
                var enc_out_slices: [MAX_LEVELS]BufferSlice = undefined;
                for (0..num_levels) |lvl| {
                    enc_out_slices[lvl] = BufferSlice.whole(&st.enc_out_bufs[lvl].?);
                }
                pending_capture = try allocAndEncodeCaptureSnapshot(
                    self.allocator,
                    self.device,
                    &cmd,
                    cfg,
                    &self.cum_strides,
                    active_prompt[0..cap_len],
                    self.enc_kv,
                    &enc_out_slices,
                    if (self.indexer_k_buf) |*b| b else null,
                    self.indexer_k_len,
                );
            }
        }

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_chunk_final");
        self.recordCommandTiming(sample, true, if (use_recall_prefill) 2 else 1);

        if (st.capture_prefix_out) |out_slot| {
            if (out_slot.*) |*old| old.deinit();
            out_slot.* = pending_capture;
            pending_capture = null;
        }

        if (self.config.mode == .rec_gen) {
            if (self.config.retain_encoder_for_multiturn) {
                self.retained_tokens.clearRetainingCapacity();
                try self.retained_tokens.appendSlice(self.allocator, active_prompt);
            } else {
                _ = self.releaseLowerEncoders();
            }
        }

        self.counters.tokens_ingested = @intCast(active_prompt.len);
        self.counters.tokens_prefilled = @intCast(active_prompt.len);
        self.has_gpu_argmax_tok = self.canUseGpuArgmax();
        self.is_prefilled = true;
        self.deinitChunkedPrefill();
        return true;
    }

    /// Encodes Eager Teacher-Forced HierGen single-token GPU update into an active `CommandBuffer`/`ComputeEncoder`.
    /// Returns the profiling label for this update path.
    fn encodeIngestTokenEager(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        tok: u32,
        phase: IngestPhase,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const d_0_dec = cfg.d0Dec();

        if (self.effective_sparse_recall_k > 0) {
            try self.history_tokens.append(self.allocator, tok);
        }
        self.open_tokens[self.open_tokens_len] = tok;
        self.open_tokens_len += 1;
        self.counters.tokens_ingested += 1;

        const lin = self.decodeLinearContext();

        {
            const c_0 = cfg.chunk_sizes[0];
            const is_boundary = (self.open_tokens_len == c_0);
            const tok_stage_off: u64 = if (is_boundary) blk: {
                try self.token_staging.writeSlice(u32, self.open_tokens[0..c_0]);
                break :blk @as(u64, @intCast(c_0 - 1)) * @sizeOf(u32);
            } else blk: {
                try self.token_staging.writeSlice(u32, &.{tok});
                break :blk 0;
            };

            const tok_emb = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
            try self.kernels.encodeEmbedLookup(
                enc,
                BufferSlice.at(&self.token_staging, tok_stage_off),
                self.weights.decEmbed(),
                tok_emb,
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeStepSwaDec0Token(enc, tok_emb, self.activeTokenRecSlice());
            try lin.encodeLinear(
                enc,
                self.activeTokenRecSlice(),
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(enc, 0);
            self.has_gpu_argmax_tok = self.canUseGpuArgmax();
            if (!is_boundary) return "hiergen_intra_chunk";
        }

        // Case B: Level-1 chunk boundary — bottom-up cascade + top-down refresh.
        return self.encodeRolloverChunkEager(cmd, enc, phase);
    }

    fn encodeRolloverChunkEager(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        phase: IngestPhase,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const lin = self.decodeLinearContext();
        const c_0 = cfg.chunk_sizes[0];

        const enc_embed_w = try self.weights.encEmbed();
        const chunker_0_w = try self.weights.chunker(0);
        const encoder_0_w = try self.weights.encoder(0);

        const x0_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.x0_buf);
        const agg_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.agg);
        const enc_vec_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.enc_vec);
        const chunk_norm_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.chunk_normed);

        // Level 0 (1-based l = 1)
        {
            const d_before = cmd.dispatch_count;
            try self.kernels.encodeEmbedLookup(
                enc,
                BufferSlice.whole(&self.token_staging),
                enc_embed_w,
                x0_slice,
                c_0,
                cfg.vocab_size,
                cfg.d_0_enc,
            );
            enc.memoryBarrier();
            try encodeChunker(
                lin,
                enc,
                chunker_0_w,
                x0_slice,
                chunk_norm_slice,
                agg_slice,
                1,
                c_0,
                cfg.d_0_enc,
                d_model,
                cfg.norm_eps,
            );
            self.counters.chunker_invocations[0] += 1;
            switch (phase) {
                .prefill => self.counters.chunker_prefill_invocations[0] += 1,
                .decode => self.counters.chunker_decode_invocations[0] += 1,
            }

            try encodeEncoderStack(
                lin,
                enc,
                cfg,
                self.weights,
                0,
                encoder_0_w,
                self.decode_layout.tf,
                &self.decode_arena,
                &self.enc_kv[0],
                &self.enc_gdn[0],
                agg_slice,
                enc_vec_slice,
                1,
            );
            if (top_lvl == 0 and self.effective_sparse_recall_k > 0) {
                try self.encodeLightningIndexerTopStep(enc, enc_vec_slice);
            }
            self.counters.encoder_invocations[0] += 1;
            switch (phase) {
                .prefill => self.counters.enc_prefill_invocations[0] += 1,
                .decode => self.counters.enc_decode_invocations[0] += 1,
            }
            self.counters.cache_updates[0] += 1;
            self.open_tokens_len = 0;

            if (phase == .decode) {
                const delta = cmd.dispatch_count - d_before;
                if (top_lvl == 0) {
                    self.gpu_stats.top_encoder_decode_dispatches += delta;
                } else {
                    self.gpu_stats.lower_encoder_decode_dispatches += delta;
                }
            }
        }

        var max_lvl: usize = 0;
        if (num_levels > 1) {
            const dst_off = @as(u64, @intCast(self.open_enc_counts[1] * d_model)) * @sizeOf(f32);
            try encodeCopyFloats(
                self.kernels,
                enc,
                enc_vec_slice,
                BufferSlice.at(&self.open_enc_states[1].?, dst_off),
                1,
                d_model,
            );
            self.open_enc_counts[1] += 1;

            var lvl: usize = 1;
            while (lvl < num_levels and self.open_enc_counts[lvl] == cfg.chunk_sizes[lvl]) : (lvl += 1) {
                max_lvl = lvl;
                const c_l = cfg.chunk_sizes[lvl];
                const chunker_w = try self.weights.chunker(lvl);
                const encoder_w = try self.weights.encoder(lvl);
                const d_before = cmd.dispatch_count;

                try encodeChunker(
                    lin,
                    enc,
                    chunker_w,
                    BufferSlice.whole(&self.open_enc_states[lvl].?),
                    chunk_norm_slice,
                    agg_slice,
                    1,
                    c_l,
                    d_model,
                    d_model,
                    cfg.norm_eps,
                );
                self.counters.chunker_invocations[lvl] += 1;
                switch (phase) {
                    .prefill => self.counters.chunker_prefill_invocations[lvl] += 1,
                    .decode => self.counters.chunker_decode_invocations[lvl] += 1,
                }

                try encodeEncoderStack(
                    lin,
                    enc,
                    cfg,
                    self.weights,
                    lvl,
                    encoder_w,
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.enc_kv[lvl],
                    &self.enc_gdn[lvl],
                    agg_slice,
                    enc_vec_slice,
                    1,
                );
                if (lvl == top_lvl and self.effective_sparse_recall_k > 0) {
                    try self.encodeLightningIndexerTopStep(enc, enc_vec_slice);
                }
                self.counters.encoder_invocations[lvl] += 1;
                switch (phase) {
                    .prefill => self.counters.enc_prefill_invocations[lvl] += 1,
                    .decode => self.counters.enc_decode_invocations[lvl] += 1,
                }
                self.counters.cache_updates[lvl] += 1;
                self.open_enc_counts[lvl] = 0;

                if (phase == .decode) {
                    const delta = cmd.dispatch_count - d_before;
                    if (lvl == top_lvl) {
                        self.gpu_stats.top_encoder_decode_dispatches += delta;
                    } else {
                        self.gpu_stats.lower_encoder_decode_dispatches += delta;
                    }
                }

                if (lvl + 1 < num_levels) {
                    const next_off = @as(u64, @intCast(self.open_enc_counts[lvl + 1] * d_model)) * @sizeOf(f32);
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        enc_vec_slice,
                        BufferSlice.at(&self.open_enc_states[lvl + 1].?, next_off),
                        1,
                        d_model,
                    );
                    self.open_enc_counts[lvl + 1] += 1;
                }
            }
        }

        // Top-down refresh
        if (max_lvl == top_lvl) {
            try encodeCopyFloats(self.kernels, enc, enc_vec_slice, self.activeRecSlice(top_lvl), 1, d_model);
            try self.encodeCascadeTopDownFrom(enc, top_lvl);
        } else {
            const adv_lvl = max_lvl + 1;
            try self.encodeStepLocalDecoder(enc, adv_lvl, enc_vec_slice, self.activeRecSlice(max_lvl));
            try self.encodeCascadeTopDownFrom(enc, max_lvl);
        }
        return "hiergen_chunk_boundary";
    }

    fn ingestTokenEager(self: *MetalSession, tok: u32, phase: IngestPhase) RuntimeError!void {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var label: []const u8 = "hiergen_intra_chunk";
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            label = try self.encodeIngestTokenEager(&cmd, &enc, tok, phase);
            enc.end();
        }
        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, label);
        self.recordCommandTiming(sample, phase == .prefill, 1);
        try self.finishDecodeStepPostSubmit();
    }

    /// Encodes Formal Appendix B.2 Def. B.2 Meta-Context HierGen single-token update into an active encoder.
    fn encodeIngestTokenMeta(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        tok: u32,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const d_0_dec = cfg.d0Dec();

        if (self.effective_sparse_recall_k > 0) {
            try self.history_tokens.append(self.allocator, tok);
        }
        self.open_tokens[self.open_tokens_len] = tok;
        self.open_tokens_len += 1;
        self.meta_pending_tokens[self.meta_pending_len] = tok;
        self.meta_pending_len += 1;
        self.counters.tokens_ingested += 1;

        const lin = self.decodeLinearContext();

        {
            const is_boundary = (self.open_tokens_len == cfg.chunk_sizes[0]);
            const total_ingested_now: usize = @intCast(self.counters.tokens_ingested);
            const is_meta_boundary = is_boundary and (total_ingested_now % self.cum_strides[num_levels] == 0);
            const tok_stage_off: u64 = if (is_meta_boundary) blk: {
                const pending_n = self.meta_pending_len;
                try self.token_staging.writeSlice(u32, self.meta_pending_tokens[0..pending_n]);
                break :blk @as(u64, @intCast(pending_n - 1)) * @sizeOf(u32);
            } else blk: {
                try self.token_staging.writeSlice(u32, &.{tok});
                break :blk 0;
            };

            const tok_emb = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
            try self.kernels.encodeEmbedLookup(
                enc,
                BufferSlice.at(&self.token_staging, tok_stage_off),
                self.weights.decEmbed(),
                tok_emb,
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeStepSwaDec0Token(enc, tok_emb, self.activeTokenRecSlice());
            try lin.encodeLinear(
                enc,
                self.activeTokenRecSlice(),
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(enc, 0);
            self.has_gpu_argmax_tok = self.canUseGpuArgmax();
            if (!is_boundary) return "hiergen_meta_intra";
        }

        // Level-1 chunk completed.
        return self.encodeRolloverChunkMeta(cmd, enc);
    }

    fn encodeRolloverChunkMeta(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const lin = self.decodeLinearContext();

        self.open_tokens_len = 0;
        const total_ingested: usize = @intCast(self.counters.tokens_ingested);
        var max_lvl: usize = 0;
        for (1..num_levels) |lvl| {
            if (total_ingested % self.cum_strides[lvl + 1] == 0) {
                max_lvl = lvl;
            } else {
                break;
            }
        }

        // Case B1: Intra-meta-context boundary (hat-fed top-down advance, zero encoder calls!).
        if (max_lvl < top_lvl) {
            const adv_lvl = max_lvl + 1;
            const adv_out = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
            try self.encodeStepLocalDecoder(enc, adv_lvl, self.activeRecSlice(max_lvl), adv_out);
            try encodeCopyFloats(self.kernels, enc, adv_out, self.activeRecSlice(max_lvl), 1, d_model);
            try self.encodeCascadeTopDownFrom(enc, max_lvl);
            return "hiergen_meta_hat_step";
        }

        // Case B2: Meta-context boundary (`max_lvl == L - 1`): bottom-up re-encode buffered tokens.
        const pending_n = self.meta_pending_len;
        std.debug.assert(pending_n > 0 and pending_n % cfg.chunk_sizes[0] == 0);

        const enc_embed_w = try self.weights.encEmbed();

        const prev_a = BufferSlice.at(&self.decode_arena, self.decode_layout.meta_prev_a);
        const prev_b = BufferSlice.at(&self.decode_arena, self.decode_layout.meta_prev_b);
        const combined_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.meta_combined);
        const agg_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.agg);
        const chunk_norm_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.chunk_normed);

        const embed_before = cmd.dispatch_count;
        try self.kernels.encodeEmbedLookup(
            enc,
            BufferSlice.whole(&self.token_staging),
            enc_embed_w,
            prev_a,
            pending_n,
            cfg.vocab_size,
            cfg.d_0_enc,
        );
        enc.memoryBarrier();
        if (top_lvl == 0) {
            self.gpu_stats.top_encoder_decode_dispatches += cmd.dispatch_count - embed_before;
        } else {
            self.gpu_stats.lower_encoder_decode_dispatches += cmd.dispatch_count - embed_before;
        }

        var prev_is_a = true;
        var prev_count: usize = pending_n;

        for (0..num_levels) |lvl| {
            const c_l = cfg.chunk_sizes[lvl];
            const in_dim = cfg.chunkerInputDim(lvl);
            const chunker_w = try self.weights.chunker(lvl);
            const encoder_w = try self.weights.encoder(lvl);

            const open_cnt = if (lvl == 0) 0 else self.open_enc_counts[lvl];
            const combined_cnt = open_cnt + prev_count;
            std.debug.assert(combined_cnt > 0 and combined_cnt % c_l == 0);
            const num_chunks = combined_cnt / c_l;

            const cur_prev = if (prev_is_a) prev_a else prev_b;
            const next_dst = if (prev_is_a) prev_b else prev_a;

            const d_before = cmd.dispatch_count;
            const chunker_in: BufferSlice = if (open_cnt == 0)
                cur_prev
            else blk: {
                const open_buf = &self.open_enc_states[lvl].?;
                try encodeCopyFloats(self.kernels, enc, BufferSlice.whole(open_buf), combined_slice, open_cnt, in_dim);
                const tail_off = self.decode_layout.meta_combined + @as(u64, @intCast(open_cnt * in_dim)) * @sizeOf(f32);
                try encodeCopyFloats(
                    self.kernels,
                    enc,
                    cur_prev,
                    BufferSlice.at(&self.decode_arena, tail_off),
                    prev_count,
                    in_dim,
                );
                break :blk combined_slice;
            };
            if (lvl > 0) self.open_enc_counts[lvl] = 0;

            try encodeChunker(
                lin,
                enc,
                chunker_w,
                chunker_in,
                chunk_norm_slice,
                agg_slice,
                num_chunks,
                c_l,
                in_dim,
                d_model,
                cfg.norm_eps,
            );
            self.counters.chunker_invocations[lvl] += @intCast(num_chunks);
            self.counters.chunker_decode_invocations[lvl] += @intCast(num_chunks);

            try encodeEncoderStack(
                lin,
                enc,
                cfg,
                self.weights,
                lvl,
                encoder_w,
                self.decode_layout.tf,
                &self.decode_arena,
                &self.enc_kv[lvl],
                &self.enc_gdn[lvl],
                agg_slice,
                next_dst,
                num_chunks,
            );
            if (lvl == top_lvl and self.effective_sparse_recall_k > 0) {
                try self.encodeLightningIndexerTopStep(enc, next_dst);
            }
            self.counters.encoder_invocations[lvl] += @intCast(num_chunks);
            self.counters.enc_decode_invocations[lvl] += @intCast(num_chunks);
            self.counters.cache_updates[lvl] += @intCast(num_chunks);

            const delta = cmd.dispatch_count - d_before;
            if (lvl == top_lvl) {
                self.gpu_stats.top_encoder_decode_dispatches += delta;
            } else {
                self.gpu_stats.lower_encoder_decode_dispatches += delta;
            }

            prev_is_a = !prev_is_a;
            prev_count = num_chunks;
        }

        std.debug.assert(prev_count == 1);
        self.meta_pending_len = 0;

        const final_vec = if (prev_is_a) prev_a else prev_b;
        try encodeCopyFloats(self.kernels, enc, final_vec, self.activeRecSlice(top_lvl), 1, d_model);
        try self.encodeCascadeTopDownFrom(enc, top_lvl);
        return "hiergen_meta_boundary";
    }

    /// Encodes Sequential-Token `RecGen` single-token update into an active encoder (0 lower-encoder dispatches!).
    fn encodeIngestTokenRecGen(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        tok: u32,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const d_0_dec = cfg.d0Dec();

        if (self.config.retain_encoder_for_multiturn and !self.lower_encoders_released) {
            try self.retained_tokens.append(self.allocator, tok);
        }
        if (self.effective_sparse_recall_k > 0) {
            try self.history_tokens.append(self.allocator, tok);
        }

        self.open_tokens[self.open_tokens_len] = tok;
        self.open_tokens_len += 1;
        self.counters.tokens_ingested += 1;

        const lin = self.decodeLinearContext();
        const bottleneck_buf = &self.open_bottleneck.?;

        // Special case L == 1 (d_0_enc == d_0_dec): level 0 is the top bottleneck level.
        if (num_levels == 1) {
            const c_top = cfg.chunk_sizes[0];
            const b_off = @as(u64, @intCast(self.open_bottleneck_len * d_0_dec)) * @sizeOf(f32);
            self.open_bottleneck_len += 1;

            try self.token_staging.writeSlice(u32, &.{tok});

            try encodeCopyFloats(
                self.kernels,
                enc,
                self.activeTokenRecSlice(),
                BufferSlice.at(bottleneck_buf, b_off),
                1,
                d_0_dec,
            );

            const tok_emb = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
            try self.kernels.encodeEmbedLookup(
                enc,
                BufferSlice.whole(&self.token_staging),
                self.weights.decEmbed(),
                tok_emb,
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeStepSwaDec0Token(enc, tok_emb, self.activeTokenRecSlice());
            try lin.encodeLinear(
                enc,
                self.activeTokenRecSlice(),
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(enc, 0);
            self.has_gpu_argmax_tok = self.canUseGpuArgmax();
            if (self.open_tokens_len < c_top) return "recgen_l1_intra";
            return self.encodeRolloverChunkRecGen(cmd, enc);
        }

        // General L >= 2 RecGen schedule.
        {
            try self.token_staging.writeSlice(u32, &.{tok});

            const tok_emb = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
            try self.kernels.encodeEmbedLookup(
                enc,
                BufferSlice.whole(&self.token_staging),
                self.weights.decEmbed(),
                tok_emb,
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeStepSwaDec0Token(enc, tok_emb, self.activeTokenRecSlice());
            try lin.encodeLinear(
                enc,
                self.activeTokenRecSlice(),
                self.weights.lmHeadWeight(),
                null,
                BufferSlice.whole(&self.logits_readback),
                1,
                cfg.vocab_size,
                d_0_dec,
            );
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(enc, 0);
            self.has_gpu_argmax_tok = self.canUseGpuArgmax();
            if (self.open_tokens_len < cfg.chunk_sizes[0]) return "recgen_intra_chunk";
        }

        return self.encodeRolloverChunkRecGen(cmd, enc);
    }

    fn encodeRolloverChunkRecGen(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const lin = self.decodeLinearContext();
        const bottleneck_buf = &self.open_bottleneck.?;

        if (num_levels == 1) {
            const c_top = cfg.chunk_sizes[0];
            std.debug.assert(self.open_bottleneck_len == c_top);
            self.open_tokens_len = 0;

            const agg_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.agg);
            const chunk_norm_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.chunk_normed);

            const d_before = cmd.dispatch_count;
            try encodeChunker(
                lin,
                enc,
                self.weights.topChunker(),
                BufferSlice.whole(bottleneck_buf),
                chunk_norm_slice,
                agg_slice,
                1,
                c_top,
                d_0_dec,
                d_model,
                cfg.norm_eps,
            );
            self.counters.chunker_invocations[0] += 1;
            self.counters.chunker_decode_invocations[0] += 1;

            try encodeEncoderStack(
                lin,
                enc,
                cfg,
                self.weights,
                0,
                self.weights.topEncoder(),
                self.decode_layout.tf,
                &self.decode_arena,
                &self.enc_kv[0],
                &self.enc_gdn[0],
                agg_slice,
                self.activeRecSlice(0),
                1,
            );
            if (self.effective_sparse_recall_k > 0) {
                try self.encodeLightningIndexerTopStep(enc, self.activeRecSlice(0));
            }
            self.counters.encoder_invocations[0] += 1;
            self.counters.enc_decode_invocations[0] += 1;
            self.counters.cache_updates[0] += 1;
            self.counters.recgen_bottleneck_updates += 1;
            self.gpu_stats.top_encoder_decode_dispatches += cmd.dispatch_count - d_before;

            self.open_bottleneck_len = 0;
            try self.encodeCascadeTopDownFrom(enc, 0);
            return "recgen_l1_boundary";
        }

        // Level-1 chunk boundary — ZERO calls to lower encoders!
        self.open_tokens_len = 0;
        const total_ingested: usize = @intCast(self.counters.tokens_ingested);
        var max_lvl: usize = 0;
        for (1..num_levels) |lvl| {
            if (total_ingested % self.cum_strides[lvl + 1] == 0) {
                max_lvl = lvl;
            } else {
                break;
            }
        }

        if (max_lvl >= top_lvl - 1) {
            const b_off = @as(u64, @intCast(self.open_bottleneck_len * d_model)) * @sizeOf(f32);
            try encodeCopyFloats(
                self.kernels,
                enc,
                self.activeRecSlice(top_lvl - 1),
                BufferSlice.at(bottleneck_buf, b_off),
                1,
                d_model,
            );
            self.open_bottleneck_len += 1;
        }

        if (max_lvl < top_lvl) {
            const adv_lvl = max_lvl + 1;
            const adv_out = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
            try self.encodeStepLocalDecoder(enc, adv_lvl, self.activeRecSlice(max_lvl), adv_out);
            try encodeCopyFloats(self.kernels, enc, adv_out, self.activeRecSlice(max_lvl), 1, d_model);
            try self.encodeCascadeTopDownFrom(enc, max_lvl);
            return "recgen_chunk_boundary";
        }

        const c_top = cfg.chunk_sizes[top_lvl];
        std.debug.assert(self.open_bottleneck_len == c_top);

        const agg_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.agg);
        const chunk_norm_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.chunk_normed);

        const d_before = cmd.dispatch_count;
        try encodeChunker(
            lin,
            enc,
            self.weights.topChunker(),
            BufferSlice.whole(bottleneck_buf),
            chunk_norm_slice,
            agg_slice,
            1,
            c_top,
            d_model,
            d_model,
            cfg.norm_eps,
        );
        self.counters.chunker_invocations[top_lvl] += 1;
        self.counters.chunker_decode_invocations[top_lvl] += 1;

        try encodeEncoderStack(
            lin,
            enc,
            cfg,
            self.weights,
            top_lvl,
            self.weights.topEncoder(),
            self.decode_layout.tf,
            &self.decode_arena,
            &self.enc_kv[top_lvl],
            &self.enc_gdn[top_lvl],
            agg_slice,
            self.activeRecSlice(top_lvl),
            1,
        );
        if (self.effective_sparse_recall_k > 0) {
            try self.encodeLightningIndexerTopStep(enc, self.activeRecSlice(top_lvl));
        }
        self.counters.encoder_invocations[top_lvl] += 1;
        self.counters.enc_decode_invocations[top_lvl] += 1;
        self.counters.cache_updates[top_lvl] += 1;
        self.counters.recgen_bottleneck_updates += 1;
        self.gpu_stats.top_encoder_decode_dispatches += cmd.dispatch_count - d_before;

        self.open_bottleneck_len = 0;
        try self.encodeCascadeTopDownFrom(enc, top_lvl);
        return "recgen_meta_boundary";
    }

    /// Incrementally appends external tokens into an active session without sampling (PHOTON_SPEC §6.2).
    /// - `.rec_gen`: fails explicitly with `error.LowerEncodersReleased` if lower encoders were released
    ///   or `retain_encoder_for_multiturn == false`; otherwise performs a counted fallback re-encode.
    pub fn appendTokens(self: *MetalSession, tokens: []const u32) RuntimeError!void {
        if (self.cancelled) return error.Cancelled;

        const cfg = &self.weights.config;
        const cur_len: usize = @intCast(self.counters.tokens_ingested);
        const new_total = std.math.add(usize, cur_len, tokens.len) catch return error.ContextLengthExceeded;
        if (new_total > self.config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }

        for (tokens) |tok| {
            if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
        }

        if (!self.is_prefilled) {
            return self.prefill(tokens);
        }

        if (self.config.mode == .rec_gen) {
            if (self.lower_encoders_released or self.weights.lowerEncodersReleased() or !self.config.retain_encoder_for_multiturn) {
                return error.LowerEncodersReleased;
            }
            if (tokens.len == 0) return;

            self.counters.fallback_reencode_count += 1;
            self.counters.fallback_to_hiergen_count += 1;
            self.counters.fallback_reason = .multiturn_append;
            self.counters.eos_hit = false;

            try self.retained_tokens.appendSlice(self.allocator, tokens);
            return self.prefillCore(self.retained_tokens.items, true, null, 0, null);
        }

        if (tokens.len == 0) return;

        if (self.config.mode == .hier_gen_meta and self.meta_pending_len > self.open_tokens_len) {
            return error.UnsupportedMode;
        }

        self.counters.eos_hit = false;
        try self.penalty_state.recordPromptTokens(self.allocator, tokens);
        for (tokens) |tok| {
            try self.ingestTokenEager(tok, .prefill);
            self.counters.tokens_prefilled += 1;
            if (self.config.mode == .hier_gen_meta) {
                if (self.open_tokens_len > 0) {
                    @memcpy(
                        self.meta_pending_tokens[0..self.open_tokens_len],
                        self.open_tokens[0..self.open_tokens_len],
                    );
                }
                self.meta_pending_len = self.open_tokens_len;
            }
        }
    }

    pub const PreparedDecodeStep = struct {
        result: StepResult,
        needs_gpu: bool,
    };

    /// Samples the next token from `self.last_logits` and updates EOS/emitted bookkeeping
    /// without submitting a GPU command buffer yet. Paired with `encodePreparedDecodeStep`
    /// so `ConcurrentScheduler` can batch multiple active sessions into ONE Metal `CommandBuffer`.
    pub fn beginDecodeStep(self: *MetalSession) RuntimeError!PreparedDecodeStep {
        if (self.cancelled) return error.Cancelled;
        if (!self.is_prefilled) return error.SessionNotPrefilled;
        if (self.counters.eos_hit) return error.AlreadyStoppedAtEos;
        if (self.counters.tokens_ingested >= self.config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }

        const tok: u32 = if (self.canUseGpuArgmax() and self.has_gpu_argmax_tok) blk: {
            const gpu_tok = (try self.greedy_tok_buf.asSliceConst(u32))[0];
            if (gpu_tok == photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
            break :blk gpu_tok;
        } else try self.sampler.sampleFull(self.allocator, self.last_logits, &self.penalty_state, self.logit_processor);

        const tok_lp: ?generation.TokenLogprob = if (self.config.return_logprobs)
            try generation.computeTokenLogprobs(self.last_logits, tok, self.config.top_logprobs)
        else
            null;

        if (self.logit_processor) |proc| {
            proc.onToken(tok);
        }
        try self.penalty_state.recordGeneratedToken(self.allocator, tok);
        const pos: usize = @intCast(self.counters.tokens_ingested);
        self.counters.tokens_emitted += 1;

        const is_eos = (!self.config.ignore_eos) and
            (if (self.config.eos_token_id) |eos| tok == eos else false);

        if (is_eos) {
            self.counters.eos_hit = true;
            return .{
                .result = .{
                    .token = tok,
                    .is_eos = true,
                    .position = pos,
                    .logprob = tok_lp,
                },
                .needs_gpu = false,
            };
        }

        return .{
            .result = .{
                .token = tok,
                .is_eos = false,
                .position = pos,
                .logprob = tok_lp,
            },
            .needs_gpu = true,
        };
    }

    /// Encodes a prepared non-EOS decode step into caller-provided `cmd`/`enc`.
    /// Returns the dispatch count added by this session and the profiling label.
    pub fn encodePreparedDecodeStep(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        step: PreparedDecodeStep,
    ) RuntimeError!struct { label: []const u8, dispatches: u32 } {
        if (!step.needs_gpu) return .{ .label = "eos", .dispatches = 0 };
        self.last_used_recall_blocks = self.pending_recall_blocks;
        self.last_used_recall_count = self.pending_recall_count;
        const before = cmd.dispatch_count;
        const label = switch (self.config.mode) {
            .hier_gen => try self.encodeIngestTokenEager(cmd, enc, step.result.token, .decode),
            .hier_gen_meta => try self.encodeIngestTokenMeta(cmd, enc, step.result.token),
            .rec_gen => try self.encodeIngestTokenRecGen(cmd, enc, step.result.token),
        };
        return .{ .label = label, .dispatches = cmd.dispatch_count - before };
    }

    /// Records timing attribution for a session whose decode step ran inside a shared batched command buffer.
    pub fn recordBatchedDecodeTiming(
        self: *MetalSession,
        dispatches: u32,
        shared_sample: TimingSample,
        batch_size: usize,
    ) void {
        const denom: u64 = @max(@as(u64, @intCast(batch_size)), 1);
        self.gpu_stats.decode_command_buffers += 1;
        if (1 > self.gpu_stats.max_command_buffers_per_step) {
            self.gpu_stats.max_command_buffers_per_step = 1;
        }
        self.gpu_stats.total_dispatches += dispatches;
        self.gpu_stats.total_gpu_ns += shared_sample.gpu_duration_ns / denom;
        self.gpu_stats.total_host_encode_ns += shared_sample.host_encode_ns / denom;
        self.gpu_stats.total_host_submit_to_complete_ns += shared_sample.host_submit_to_complete_ns / denom;
        if (shared_sample.gpu_timestamps_valid) {
            self.gpu_stats.valid_gpu_timestamp_samples += 1;
        }
        self.finishDecodeStepPostSubmit() catch {};
    }

    /// Executes a single autoregressive decode step from `self.last_logits`.
    pub fn stepToken(self: *MetalSession) RuntimeError!StepResult {
        const prepared = try self.beginDecodeStep();
        if (!prepared.needs_gpu) return prepared.result;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var label: []const u8 = "decode_step";
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            const encoded = try self.encodePreparedDecodeStep(&cmd, &enc, prepared);
            label = encoded.label;
            enc.end();
        }

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, label);
        self.recordCommandTiming(sample, false, 1);
        try self.finishDecodeStepPostSubmit();
        return prepared.result;
    }

    /// Executes a single teacher-forced decode step with an explicit `token` ID (without sampling),
    /// using the exact active decode mode (including `.rec_gen` with released lower encoders).
    pub fn stepForcedToken(self: *MetalSession, token: u32) RuntimeError!StepResult {
        if (self.cancelled) return error.Cancelled;
        if (!self.is_prefilled) return error.SessionNotPrefilled;
        if (token >= self.weights.config.vocab_size) return error.TokenIdOutOfRange;
        if (self.counters.tokens_ingested >= self.config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }

        const pos: usize = @intCast(self.counters.tokens_ingested);
        self.counters.tokens_emitted += 1;
        const prepared = PreparedDecodeStep{
            .result = .{
                .token = token,
                .is_eos = false,
                .position = pos,
            },
            .needs_gpu = true,
        };

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var label: []const u8 = "decode_step";
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            const encoded = try self.encodePreparedDecodeStep(&cmd, &enc, prepared);
            label = encoded.label;
            enc.end();
        }

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, label);
        self.recordCommandTiming(sample, false, 1);
        try self.finishDecodeStepPostSubmit();
        return prepared.result;
    }

    /// Returns the exact historical meta-block indices attended by `dec[1]` when producing `nextLogits()`.
    pub fn activeRecallBlocks(self: *const MetalSession) []const u32 {
        return self.last_used_recall_blocks[0..self.last_used_recall_count];
    }

    const FusedStepSnapshot = struct {
        counters: GenerationCounters,
        swa_tokens_written: usize,
        swa_kv_len: usize,
        active_dec0_chunk_idx: usize,
        open_tokens_len: usize,
        open_bottleneck_len: usize,
        enc_kv_lens: [MAX_LEVELS]usize,
        dec_kv_lens: [MAX_LEVELS]usize,
        indexer_k_len: usize,
        last_used_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32,
        last_used_recall_count: usize,
    };

    fn captureFusedStepSnapshot(self: *const MetalSession) FusedStepSnapshot {
        var enc_lens: [MAX_LEVELS]usize = @splat(0);
        var dec_lens: [MAX_LEVELS]usize = @splat(0);
        for (self.enc_kv, 0..) |c, i| enc_lens[i] = c.len;
        for (self.dec_kv, 0..) |c, i| dec_lens[i] = c.len;
        return .{
            .counters = self.counters,
            .swa_tokens_written = self.swa_tokens_written,
            .swa_kv_len = self.swa_kv.len,
            .active_dec0_chunk_idx = self.active_dec0_chunk_idx,
            .open_tokens_len = self.open_tokens_len,
            .open_bottleneck_len = self.open_bottleneck_len,
            .enc_kv_lens = enc_lens,
            .dec_kv_lens = dec_lens,
            .indexer_k_len = self.indexer_k_len,
            .last_used_recall_blocks = self.last_used_recall_blocks,
            .last_used_recall_count = self.last_used_recall_count,
        };
    }

    fn restoreFusedStepSnapshot(self: *MetalSession, snap: FusedStepSnapshot) void {
        self.counters = snap.counters;
        self.swa_tokens_written = snap.swa_tokens_written;
        self.swa_kv.len = snap.swa_kv_len;
        self.active_dec0_chunk_idx = snap.active_dec0_chunk_idx;
        self.open_tokens_len = snap.open_tokens_len;
        self.open_bottleneck_len = snap.open_bottleneck_len;
        for (self.enc_kv, 0..) |*c, i| c.len = snap.enc_kv_lens[i];
        for (self.dec_kv, 0..) |*c, i| c.len = snap.dec_kv_lens[i];
        self.indexer_k_len = snap.indexer_k_len;
        self.last_used_recall_blocks = snap.last_used_recall_blocks;
        self.last_used_recall_count = snap.last_used_recall_count;
        self.recall_scores_pending_meta_g = 0;
    }

    /// Multi-step fused CommandBuffer greedy decode for `.rec_gen`:
    /// encodes up to `MAX_FUSED_GREEDY_STEPS` (8 when EOS active, 16 when EOS disabled)
    /// consecutive decode steps into ONE Metal CommandBuffer where GPU `argmax_f32` feeds
    /// `greedy_tok_buf` directly between steps. Guarantees 100% bit-identical token sequence,
    /// counters, and post-EOS state (including `nextLogits()`) vs single-step `stepToken()`.
    fn generateFusedGreedyRecGen(
        self: *MetalSession,
        allocator: std.mem.Allocator,
        max_new_tokens: usize,
        emitted: *std.ArrayList(u32),
    ) RuntimeError!StopReason {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const d_0_dec = cfg.d0Dec();
        const c_0 = cfg.chunk_sizes[0];
        const can_hit_eos = (!self.config.ignore_eos) and (self.config.eos_token_id != null);
        const eos_id: u32 = self.config.eos_token_id orelse 0;
        const max_steps_per_cb: usize = if (can_hit_eos) 8 else MAX_FUSED_GREEDY_STEPS;
        const bottleneck_buf = &self.open_bottleneck.?;

        var stop_reason: StopReason = .max_tokens;
        while (emitted.items.len < max_new_tokens) {
            if (self.cancelled) {
                stop_reason = .cancelled;
                break;
            }
            if (self.counters.eos_hit) {
                stop_reason = .eos;
                break;
            }
            if (self.counters.tokens_ingested >= self.config.max_context_tokens) {
                stop_reason = .context_limit;
                break;
            }

            // Read next token `t_0` directly from GPU argmax slot 0 (or CPU fallback if not ready).
            const t_0: u32 = if (self.has_gpu_argmax_tok) blk: {
                const g = (try self.greedy_tok_buf.asSliceConst(u32))[0];
                if (g == photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
                break :blk g;
            } else blk: {
                const cpu_tok = try generation.Sampler.sample(&self.sampler, allocator, self.last_logits);
                (try self.greedy_tok_buf.asSliceMut(u32))[0] = cpu_tok;
                break :blk cpu_tok;
            };

            if (can_hit_eos and t_0 == eos_id) {
                self.counters.tokens_emitted += 1;
                self.counters.eos_hit = true;
                try emitted.append(allocator, t_0);
                stop_reason = .eos;
                break;
            }

            const rem_out = max_new_tokens - emitted.items.len;
            const rem_ctx = self.config.max_context_tokens - @as(usize, @intCast(self.counters.tokens_ingested));
            const planned_steps = @min(max_steps_per_cb, @min(rem_out, rem_ctx));
            std.debug.assert(planned_steps >= 1);

            var snaps: [MAX_FUSED_GREEDY_STEPS]FusedStepSnapshot = undefined;
            var actual_steps: usize = 0;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();

                const lin = self.decodeLinearContext();
                const tok_emb = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);

                for (0..planned_steps) |s| {
                    snaps[s] = self.captureFusedStepSnapshot();
                    self.last_used_recall_blocks = self.pending_recall_blocks;
                    self.last_used_recall_count = self.pending_recall_count;
                    self.counters.tokens_emitted += 1;
                    self.counters.tokens_ingested += 1;
                    self.open_tokens_len += 1;

                    if (num_levels == 1) {
                        const b_off = @as(u64, @intCast(self.open_bottleneck_len * d_0_dec)) * @sizeOf(f32);
                        self.open_bottleneck_len += 1;
                        try encodeCopyFloats(
                            self.kernels,
                            &enc,
                            self.activeTokenRecSlice(),
                            BufferSlice.at(bottleneck_buf, b_off),
                            1,
                            d_0_dec,
                        );
                    }

                    const tok_in_slice = BufferSlice.at(&self.greedy_tok_buf, @as(u64, @intCast(s)) * @sizeOf(u32));
                    try self.kernels.encodeEmbedLookup(
                        &enc,
                        tok_in_slice,
                        self.weights.decEmbed(),
                        tok_emb,
                        1,
                        cfg.vocab_size,
                        d_0_dec,
                    );
                    enc.memoryBarrier();
                    try self.encodeStepSwaDec0Token(&enc, tok_emb, self.activeTokenRecSlice());

                    if (can_hit_eos) {
                        const rec_dst = BufferSlice.at(
                            &self.decode_arena,
                            self.decode_layout.fused_token_recs + @as(u64, @intCast(s * d_0_dec)) * @sizeOf(f32),
                        );
                        try encodeCopyFloats(self.kernels, &enc, self.activeTokenRecSlice(), rec_dst, 1, d_0_dec);
                    }

                    try lin.encodeLinear(
                        &enc,
                        self.activeTokenRecSlice(),
                        self.weights.lmHeadWeight(),
                        null,
                        BufferSlice.whole(&self.logits_readback),
                        1,
                        cfg.vocab_size,
                        d_0_dec,
                    );
                    enc.memoryBarrier();
                    try self.encodeGreedyArgmaxToSlot(&enc, s + 1);

                    if (self.open_tokens_len == c_0) {
                        _ = try self.encodeRolloverChunkRecGen(&cmd, &enc);
                    }

                    actual_steps = s + 1;
                    if (self.recall_scores_pending_meta_g > 0) {
                        break;
                    }
                }
                enc.end();
            }

            const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "recgen_fused_greedy");
            self.recordCommandTiming(sample, false, 1);

            const toks_out = try self.greedy_tok_buf.asSliceConst(u32);
            var open_pos = snaps[0].open_tokens_len;
            var hit_eos = false;
            var eos_step: usize = 0;

            for (0..actual_steps) |s| {
                const tok = toks_out[s];
                if (tok == photon_kernels.ARGMAX_NON_FINITE_SENTINEL) {
                    self.restoreFusedStepSnapshot(snaps[s]);
                    return error.NonFiniteLogits;
                }
                try emitted.append(allocator, tok);
                if (can_hit_eos and tok == eos_id) {
                    hit_eos = true;
                    eos_step = s;
                    break;
                }
                self.open_tokens[open_pos] = tok;
                open_pos += 1;
                if (open_pos == c_0) open_pos = 0;
                if (self.effective_sparse_recall_k > 0) {
                    try self.history_tokens.append(self.allocator, tok);
                }
                if (self.config.retain_encoder_for_multiturn and !self.lower_encoders_released) {
                    try self.retained_tokens.append(self.allocator, tok);
                }
            }

            if (hit_eos) {
                std.debug.assert(eos_step >= 1);
                self.restoreFusedStepSnapshot(snaps[eos_step]);
                self.resident_recall_count = 0;
                self.counters.tokens_emitted += 1;
                self.counters.eos_hit = true;

                // Restore exact `active_token_rec` and `logits_readback` from step `eos_step - 1`
                // so `nextLogits()` and `readActiveTokenRec()` are 100% bit-identical to single-step decode.
                var restore_cmd = try self.device.beginCommandBuffer();
                defer restore_cmd.deinit();
                {
                    var renc = try restore_cmd.beginComputeEncoderConcurrent();
                    errdefer renc.end();
                    const lin = self.decodeLinearContext();
                    const rec_src = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.fused_token_recs + @as(u64, @intCast((eos_step - 1) * d_0_dec)) * @sizeOf(f32),
                    );
                    try encodeCopyFloats(self.kernels, &renc, rec_src, self.activeTokenRecSlice(), 1, d_0_dec);
                    try lin.encodeLinear(
                        &renc,
                        self.activeTokenRecSlice(),
                        self.weights.lmHeadWeight(),
                        null,
                        BufferSlice.whole(&self.logits_readback),
                        1,
                        cfg.vocab_size,
                        d_0_dec,
                    );
                    renc.memoryBarrier();
                    try self.encodeGreedyArgmaxToSlot(&renc, 0);
                    renc.end();
                }
                _ = try PhotonKernelLib.submitAndProfile(&restore_cmd, &self.profiler, "recgen_eos_restore");
                self.has_gpu_argmax_tok = true;
                stop_reason = .eos;
                break;
            }

            std.debug.assert(open_pos == self.open_tokens_len);
            const next_tok = toks_out[actual_steps];
            (try self.greedy_tok_buf.asSliceMut(u32))[0] = next_tok;
            self.has_gpu_argmax_tok = true;
            try self.finishDecodeStepPostSubmit();
        }
        return stop_reason;
    }

    /// Runs multi-step autoregressive generation up to `options.max_new_tokens`, stopping cleanly
    /// on EOS, context limit (`max_context_tokens`), or cancellation.
    pub fn generate(
        self: *MetalSession,
        allocator: std.mem.Allocator,
        options: GenerateOptions,
    ) RuntimeError!GenerateResult {
        if (self.cancelled) return error.Cancelled;
        if (!self.is_prefilled) return error.SessionNotPrefilled;

        const cfg = &self.weights.config;
        const vocab_size = cfg.vocab_size;

        var emitted: std.ArrayList(u32) = .empty;
        errdefer emitted.deinit(allocator);
        try emitted.ensureTotalCapacity(allocator, options.max_new_tokens);

        var captured_logits: std.ArrayList(f32) = .empty;
        errdefer captured_logits.deinit(allocator);
        if (options.capture_pre_sample_logits) {
            try captured_logits.ensureTotalCapacity(allocator, options.max_new_tokens * vocab_size);
        }

        const use_fused_greedy = (self.config.mode == .rec_gen) and
            (!cfg.hasAnyGdnLayer()) and
            self.canUseGpuArgmax() and
            (!options.capture_pre_sample_logits) and
            (options.max_new_tokens >= 2);

        var stop_reason: StopReason = .max_tokens;
        if (use_fused_greedy) {
            stop_reason = try self.generateFusedGreedyRecGen(allocator, options.max_new_tokens, &emitted);
        } else {
            for (0..options.max_new_tokens) |_| {
                if (self.cancelled) {
                    stop_reason = .cancelled;
                    break;
                }
                if (self.counters.eos_hit) {
                    stop_reason = .eos;
                    break;
                }
                if (self.counters.tokens_ingested >= self.config.max_context_tokens) {
                    stop_reason = .context_limit;
                    break;
                }

                if (options.capture_pre_sample_logits) {
                    try captured_logits.appendSlice(allocator, self.last_logits);
                }

                const step = try self.stepToken();
                try emitted.append(allocator, step.token);
                if (step.is_eos) {
                    stop_reason = .eos;
                    break;
                }
            }
        }

        const tokens_owned = try emitted.toOwnedSlice(allocator);
        errdefer allocator.free(tokens_owned);

        const logits_owned: ?[]f32 = if (options.capture_pre_sample_logits)
            try captured_logits.toOwnedSlice(allocator)
        else
            null;

        return .{
            .allocator = allocator,
            .tokens = tokens_owned,
            .stop_reason = stop_reason,
            .pre_sample_logits = logits_owned,
        };
    }

    pub fn nextLogits(self: *const MetalSession) RuntimeError![]const f32 {
        if (self.cancelled) return error.Cancelled;
        if (!self.is_prefilled) return error.SessionNotPrefilled;
        return self.last_logits;
    }

    // --- KV & Memory Accounting (logical, allocated, and driver-resident reported separately) ---

    pub fn encoderKvLen(self: *const MetalSession, lvl: usize) usize {
        std.debug.assert(lvl < self.enc_kv.len);
        return self.enc_kv[lvl].len;
    }

    pub fn decoderKvLen(self: *const MetalSession, lvl: usize) usize {
        std.debug.assert(lvl < self.dec_kv.len);
        return self.dec_kv[lvl].len;
    }

    pub fn totalEncoderKvLogicalBytes(self: *const MetalSession) u64 {
        var total: u64 = 0;
        for (self.enc_kv) |*c| total += c.logicalBytes();
        return total;
    }

    pub fn swaKvLogicalBytes(self: *const MetalSession) u64 {
        return self.swa_kv.logicalBytes();
    }

    pub fn swaKvAllocatedBytes(self: *const MetalSession) u64 {
        return self.swa_kv.allocatedBytes();
    }

    pub fn effectiveSparseRecallK(self: *const MetalSession) u32 {
        return self.effective_sparse_recall_k;
    }

    pub fn indexerRoutingMode(self: *const MetalSession) []const u8 {
        return if (self.effective_sparse_recall_k > 0) "lightning" else "disabled";
    }

    pub fn indexerKvLogicalBytes(self: *const MetalSession) u64 {
        return if (self.indexer_k_buf) |*b| b.logical_bytes else 0;
    }

    pub fn indexerKvAllocatedBytes(self: *const MetalSession) u64 {
        return if (self.indexer_k_buf) |*b| b.allocated_bytes else 0;
    }

    pub fn recallKvLogicalBytes(self: *const MetalSession) u64 {
        return if (self.recall_kv) |*rkv| rkv.logicalBytes() else 0;
    }

    pub fn recallKvAllocatedBytes(self: *const MetalSession) u64 {
        return if (self.recall_kv) |*rkv| rkv.allocatedBytes() else 0;
    }

    pub fn historyTokensBytes(self: *const MetalSession) u64 {
        return @as(u64, @intCast(self.history_tokens.items.len)) * @sizeOf(u32);
    }

    pub fn totalDecoderKvLogicalBytes(self: *const MetalSession) u64 {
        var total: u64 = 0;
        for (self.dec_kv) |*c| total += c.logicalBytes();
        total += self.swa_kv.logicalBytes();
        if (self.recall_kv) |*rkv| total += rkv.logicalBytes();
        return total;
    }

    pub fn totalKvLogicalBytes(self: *const MetalSession) u64 {
        return self.totalEncoderKvLogicalBytes() + self.totalDecoderKvLogicalBytes();
    }

    pub fn totalEncoderKvAllocatedBytes(self: *const MetalSession) u64 {
        var total: u64 = 0;
        for (self.enc_kv) |*c| total += c.allocatedBytes();
        return total;
    }

    pub fn totalDecoderKvAllocatedBytes(self: *const MetalSession) u64 {
        var total: u64 = 0;
        for (self.dec_kv) |*c| total += c.allocatedBytes();
        total += self.swa_kv.allocatedBytes();
        if (self.recall_kv) |*rkv| total += rkv.allocatedBytes();
        return total;
    }

    pub fn totalAllocatedKvBytes(self: *const MetalSession) u64 {
        return self.totalEncoderKvAllocatedBytes() + self.totalDecoderKvAllocatedBytes();
    }

    pub fn lowerEncoderAllocatedKvBytes(self: *const MetalSession) u64 {
        const num_levels = self.weights.config.num_levels;
        if (num_levels <= 1) return 0;
        var total: u64 = 0;
        for (0..num_levels - 1) |lvl| {
            total += self.enc_kv[lvl].allocatedBytes();
        }
        return total;
    }

    pub fn lowerEncoderAllocatedGdnStateBytes(self: *const MetalSession) u64 {
        const num_levels = self.weights.config.num_levels;
        if (num_levels <= 1) return 0;
        var total: u64 = 0;
        for (0..num_levels - 1) |lvl| {
            total += self.enc_gdn[lvl].allocatedBytes();
        }
        return total;
    }

    pub fn memoryReport(self: *const MetalSession) MetalMemoryReport {
        const enc_alloc = self.totalEncoderKvAllocatedBytes();
        const lower_alloc = self.lowerEncoderAllocatedKvBytes();
        return .{
            .enc_kv_logical_bytes = self.totalEncoderKvLogicalBytes(),
            .enc_kv_allocated_bytes = enc_alloc,
            .lower_enc_kv_allocated_bytes = lower_alloc,
            .top_enc_kv_allocated_bytes = enc_alloc - lower_alloc,
            .dec_kv_logical_bytes = self.totalDecoderKvLogicalBytes(),
            .dec_kv_allocated_bytes = self.totalDecoderKvAllocatedBytes(),
            .weights_logical_bytes = self.weights.logicalBytes(),
            .weights_allocated_bytes = self.weights.allocatedBytes(),
            .device_tracked_logical_bytes = self.device.accounting.totalLogicalBytes(),
            .device_tracked_allocated_bytes = self.device.accounting.totalAllocatedBytes(),
            .device_live_buffers = self.device.accounting.live_buffer_count,
            .driver_current_allocated_bytes = self.device.driverCurrentAllocatedBytes(),
        };
    }

    // --- Optional Debug Readback of Private GPU Intermediate States (for Parity Tests) ---

    fn readbackPrivateSlice(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
        src: BufferSlice,
        elems: usize,
    ) RuntimeError![]f32 {
        const out = try allocator.alloc(f32, elems);
        errdefer allocator.free(out);
        if (elems == 0) return out;

        const byte_len = try checkedFloatBytes(elems);
        var staging = try self.device.allocShared(@intCast(byte_len));
        defer staging.deinit();

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(src.buffer, src.offset, &staging, 0, byte_len);
        _ = try cmd.commitAndWait(null, "debug_readback_blit");

        try staging.readSlice(f32, out);
        return out;
    }

    pub fn readActiveConvPrefix(self: *const MetalSession, allocator: std.mem.Allocator, lvl: usize) RuntimeError![]f32 {
        const cfg = &self.weights.config;
        std.debug.assert(lvl < cfg.num_levels);
        return self.readbackPrivateSlice(allocator, self.activeConvSlice(lvl), cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl));
    }

    pub fn readActiveRecState(self: *const MetalSession, allocator: std.mem.Allocator, lvl: usize) RuntimeError![]f32 {
        const cfg = &self.weights.config;
        std.debug.assert(lvl < cfg.num_levels);
        return self.readbackPrivateSlice(allocator, self.activeRecSlice(lvl), cfg.d_model);
    }

    pub fn readActiveTokenRec(self: *const MetalSession, allocator: std.mem.Allocator) RuntimeError![]f32 {
        return self.readbackPrivateSlice(allocator, self.activeTokenRecSlice(), self.weights.config.d0Dec());
    }

    pub fn readActiveBottleneckReconstruction(self: *const MetalSession, allocator: std.mem.Allocator) RuntimeError![]f32 {
        const num_levels = self.weights.config.num_levels;
        return if (num_levels == 1)
            self.readActiveTokenRec(allocator)
        else
            self.readActiveRecState(allocator, num_levels - 2);
    }
};

// ---------------------------------------------------------------------------
// Batched GPU Forward Trace (Direct Intermediate Tensor Parity vs CPU ForwardTrace)
// ---------------------------------------------------------------------------

pub const MetalLevelTrace = struct {
    allocator: std.mem.Allocator,
    agg_summaries: []f32, // [q_l * d_model]
    enc_states: []f32, // [q_l * d_model]
    conv_prefixes: []f32, // [N_l * R_l * d_dec]
    dec_reconstructions: []f32, // [N_{l-1} * d_dec]

    pub fn deinit(self: *MetalLevelTrace) void {
        self.allocator.free(self.agg_summaries);
        self.allocator.free(self.enc_states);
        self.allocator.free(self.conv_prefixes);
        self.allocator.free(self.dec_reconstructions);
    }
};

pub const MetalForwardTrace = struct {
    allocator: std.mem.Allocator,
    levels: []MetalLevelTrace,
    logits: []f32, // [T * V]
    timing: ?TimingSample,

    pub fn deinit(self: *MetalForwardTrace) void {
        for (self.levels) |*lt| lt.deinit();
        self.allocator.free(self.levels);
        self.allocator.free(self.logits);
    }
};

pub const MetalForwardOptions = struct {
    sparse_recall_top_k_override: ?u32 = null,
};

/// Executes a full Convention-P PHOTON forward pass on Apple Silicon Metal in ONE batched
/// `CommandBuffer` (or TWO when sparse fine-block recall has eligible distant blocks) and
/// returns all intermediate GPU streams (`agg_summaries`, `enc_states`, `conv_prefixes`,
/// `dec_reconstructions`, `logits`) for direct parity comparison against CPU `photon.forward`.
pub fn forwardTraceMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    weights: *const MetalPhotonWeights,
    tokens: []const u32,
    profiler: ?*Profiler,
) RuntimeError!MetalForwardTrace {
    return forwardTraceMetalWithOptions(allocator, device, kernels, weights, tokens, profiler, .{});
}

pub fn forwardTraceMetalWithOptions(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    weights: *const MetalPhotonWeights,
    tokens: []const u32,
    profiler: ?*Profiler,
    options: MetalForwardOptions,
) RuntimeError!MetalForwardTrace {
    const cfg = &weights.config;
    try cfg.validate();

    const effective_recall_k: u32 = if (options.sparse_recall_top_k_override) |ov|
        ov
    else
        cfg.sparse_recall_top_k;
    if (effective_recall_k > photon.MAX_SPARSE_RECALL_K) return error.InvalidHyperparameter;

    const seq_len = tokens.len;
    for (tokens) |tok| {
        if (tok >= cfg.vocab_size) return error.TokenIdOutOfRange;
    }

    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
    q_counts[0] = seq_len;
    n_counts[0] = seq_len;
    for (1..num_levels + 1) |l| {
        const stride = try cfg.cumStride(l);
        q_counts[l] = seq_len / stride;
        n_counts[l] = if (seq_len == 0) 0 else (seq_len + stride - 1) / stride;
    }

    const levels_out = try allocator.alloc(MetalLevelTrace, num_levels);
    var lt_init: usize = 0;
    errdefer {
        for (levels_out[0..lt_init]) |*lt| lt.deinit();
        allocator.free(levels_out);
    }
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const agg = try allocator.alloc(f32, q_counts[l] * d_model);
        errdefer allocator.free(agg);
        const enc = try allocator.alloc(f32, q_counts[l] * d_model);
        errdefer allocator.free(enc);
        const conv = try allocator.alloc(f32, n_counts[l] * r_l * d_dec);
        errdefer allocator.free(conv);
        const dec = try allocator.alloc(f32, n_counts[l - 1] * d_dec);
        errdefer allocator.free(dec);

        levels_out[lvl] = .{
            .allocator = allocator,
            .agg_summaries = agg,
            .enc_states = enc,
            .conv_prefixes = conv,
            .dec_reconstructions = dec,
        };
        lt_init += 1;
    }

    const logits_out = try allocator.alloc(f32, seq_len * cfg.vocab_size);
    errdefer allocator.free(logits_out);

    if (seq_len == 0) {
        return .{
            .allocator = allocator,
            .levels = levels_out,
            .logits = logits_out,
            .timing = null,
        };
    }

    // Validate required encoder weights before allocating.
    const enc_embed_w = try weights.encEmbed();
    for (0..num_levels) |lvl| {
        if (q_counts[lvl + 1] > 0) {
            _ = try weights.chunker(lvl);
            _ = try weights.encoder(lvl);
        }
    }

    // Plan one shared trace arena for all outputs so readback needs zero extra blits.
    var out_planner = ArenaPlanner{};
    const x0_off = try out_planner.reserveFloats(seq_len * cfg.d_0_enc);
    const edec_off = try out_planner.reserveFloats(seq_len * d_0_dec);
    const ztop_off = try out_planner.reserveFloats(n_counts[num_levels] * d_model);

    var agg_offs: [MAX_LEVELS]u64 = @splat(0);
    var enc_offs: [MAX_LEVELS]u64 = @splat(0);
    var conv_offs: [MAX_LEVELS]u64 = @splat(0);
    var dec_offs: [MAX_LEVELS]u64 = @splat(0);
    for (0..num_levels) |lvl| {
        const l = lvl + 1;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        if (q_counts[l] > 0) {
            agg_offs[lvl] = try out_planner.reserveFloats(q_counts[l] * d_model);
            enc_offs[lvl] = try out_planner.reserveFloats(q_counts[l] * d_model);
        }
        conv_offs[lvl] = try out_planner.reserveFloats(n_counts[l] * r_l * d_dec);
        dec_offs[lvl] = try out_planner.reserveFloats(n_counts[l - 1] * d_dec);
    }
    const logits_off = try out_planner.reserveFloats(seq_len * cfg.vocab_size);

    var out_buf = try device.allocShared(out_planner.totalBytes());
    defer out_buf.deinit();

    var tok_buf = try device.allocShared(seq_len * @sizeOf(u32));
    defer tok_buf.deinit();
    try tok_buf.writeSlice(u32, tokens);

    // Scratch & temporary private KV caches
    var max_local_win: usize = 1;
    var max_chunk_norm_elems: usize = 1;
    for (0..num_levels) |lvl| {
        const win = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
        if (win > max_local_win) max_local_win = win;
        const nf = q_counts[lvl + 1];
        if (nf > 0) {
            const elems = nf * cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (elems > max_chunk_norm_elems) max_chunk_norm_elems = elems;
        }
    }
    const meta_stride = try cfg.cumStride(num_levels);
    const trace_num_tokens = seq_len - 1;
    const trace_num_metas: usize = if (trace_num_tokens > 0) ((trace_num_tokens - 1) / meta_stride) + 1 else 0;
    const trace_max_elig: usize = if (effective_recall_k > 0 and trace_num_tokens > 0 and q_counts[num_levels] > 0)
        photon.ops.eligibleRecallBlockCount(trace_num_metas - 1, meta_stride, cfg.local_swa_window)
    else
        0;
    const use_trace_recall = trace_max_elig > 0;
    const trace_halo_blocks: usize = if (trace_max_elig > 1) trace_max_elig - 1 else 0;
    const trace_recall_rows: usize = if (use_trace_recall) @max(meta_stride, trace_halo_blocks * 2 * meta_stride) else 0;
    const max_stack_seq = @max(@max(q_counts[1], max_local_win), trace_recall_rows);

    var owned_int8: ?Int8KernelLib = if (weights.precision.isQuantizedI8() or weights.has_hint8_weights)
        try Int8KernelLib.init(device)
    else
        null;
    defer if (owned_int8) |*ik| ik.deinit();

    var owned_gdn: ?GdnKernelLib = if (cfg.isHeterogeneous())
        try GdnKernelLib.init(device)
    else
        null;
    defer if (owned_gdn) |*gk| gk.deinit();

    var trace_gdn_zero_buf: ?Buffer = if (cfg.hasAnyGdnLayer())
        try allocGdnZeroBuffer(device, cfg)
    else
        null;
    defer if (trace_gdn_zero_buf) |*zb| zb.deinit();

    var scratch_planner = ArenaPlanner{};
    const tf_layout = try TransformerScratchLayout.reserve(&scratch_planner, cfg, max_stack_seq);
    const chunk_norm_off = try scratch_planner.reserveFloats(max_chunk_norm_elems);
    const local_in_off = try scratch_planner.reserveFloats(max_local_win * d_model);
    const local_out_off = try scratch_planner.reserveFloats(max_local_win * d_model);
    const swa_trace_layout = try SwaBatchedScratchLayout.reserve(&scratch_planner, cfg, n_counts[1] * cfg.prefix_lens[0], seq_len - 1);
    const trace_idx_q_off: u64 = if (use_trace_recall)
        try scratch_planner.reserveFloats(q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)))
    else
        0;
    const trace_idx_k_off: u64 = if (use_trace_recall)
        try scratch_planner.reserveFloats(q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)))
    else
        0;
    const trace_halo_emb_off: u64 = if (use_trace_recall and trace_halo_blocks > 0)
        try scratch_planner.reserveFloats(trace_halo_blocks * 2 * meta_stride * d_0_dec)
    else
        0;
    const need_f16 = weights.precision == .i8_row_f16;
    const tr_q_dim = cfg.n_heads * cfg.head_dim;
    const tr_max_layer_in = @max(d_model, @max(tr_q_dim, cfg.d_ff));
    const tr_max_conv_in = n_counts[1] * d_model;
    const tr_max_lm_in = seq_len * d_0_dec;
    const tr_max_swa_rows: usize = @max(n_counts[1] * cfg.prefix_lens[0], seq_len - 1);
    const tr_max_rows = @max(max_stack_seq, tr_max_swa_rows);
    const tr_extra_elems = @max(max_chunk_norm_elems, @max(tr_max_conv_in, tr_max_lm_in));
    const f16_scratch_off = if (need_f16) blk: {
        const max_f16_elems = @max(tr_max_rows * tr_max_layer_in, tr_extra_elems);
        break :blk try scratch_planner.reserveHalfs(max_f16_elems);
    } else 0;
    const trace_hint8 = try Hint8ScratchOffsets.reserve(&scratch_planner, weights.has_hint8_weights, tr_max_rows, tr_max_layer_in, tr_extra_elems);

    var scratch_buf = try device.allocPrivate(scratch_planner.totalBytes());
    defer scratch_buf.deinit();

    var shared_kv = try MetalKvCache.init(device, cfg.maxStackLayers(), cfg.n_kv_heads, cfg.head_dim, max_stack_seq);
    defer shared_kv.deinit();

    const trace_lin = LinearContext{
        .kernels = kernels,
        .int8 = if (owned_int8) |*ik| ik else null,
        .gdn = if (owned_gdn) |*gk| gk else null,
        .gdn_zero_buf = if (trace_gdn_zero_buf) |*zb| zb else null,
        .precision = weights.precision,
        .f16_scratch = if (need_f16) BufferSlice.at(&scratch_buf, f16_scratch_off) else null,
        .hint8_scratch = trace_hint8.bind(&scratch_buf),
        .gpu_stats = null,
    };

    var trace_scores_buf: ?Buffer = if (use_trace_recall)
        try device.allocShared(q_counts[num_levels] * q_counts[num_levels] * @sizeOf(f32))
    else
        null;
    defer if (trace_scores_buf) |*b| b.deinit();

    var trace_recall_kv: ?MetalKvCache = null;
    defer if (trace_recall_kv) |*rkv| rkv.deinit();
    var trace_sel_counts_buf: ?Buffer = null;
    defer if (trace_sel_counts_buf) |*b| b.deinit();
    var trace_sel_blocks_buf: ?Buffer = null;
    defer if (trace_sel_blocks_buf) |*b| b.deinit();
    var trace_rope_buf: ?Buffer = null;
    defer if (trace_rope_buf) |*b| b.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    var enc = try cmd.beginComputeEncoder();
    var enc_active = true;
    errdefer if (enc_active) enc.end();

    const x0_slice = BufferSlice.at(&out_buf, x0_off);
    const edec_slice = BufferSlice.at(&out_buf, edec_off);
    const ztop_slice = BufferSlice.at(&out_buf, ztop_off);
    const chunk_norm_slice = BufferSlice.at(&scratch_buf, chunk_norm_off);
    const local_in_slice = BufferSlice.at(&scratch_buf, local_in_off);
    const local_out_slice = BufferSlice.at(&scratch_buf, local_out_off);

    // 1. Token embeddings
    try kernels.encodeEmbedLookup(&enc, BufferSlice.whole(&tok_buf), enc_embed_w, x0_slice, seq_len, cfg.vocab_size, cfg.d_0_enc);
    try kernels.encodeEmbedLookup(&enc, BufferSlice.whole(&tok_buf), weights.decEmbed(), edec_slice, seq_len, cfg.vocab_size, d_0_dec);

    // 2. Bottom-up full-chunks-only encoding
    for (0..num_levels) |lvl| {
        const num_full = q_counts[lvl + 1];
        if (num_full == 0) continue;

        const prev_slice = if (lvl == 0) x0_slice else BufferSlice.at(&out_buf, enc_offs[lvl - 1]);
        const agg_slice = BufferSlice.at(&out_buf, agg_offs[lvl]);
        const enc_slice = BufferSlice.at(&out_buf, enc_offs[lvl]);

        try encodeChunker(
            trace_lin,
            &enc,
            try weights.chunker(lvl),
            prev_slice,
            chunk_norm_slice,
            agg_slice,
            num_full,
            cfg.chunk_sizes[lvl],
            cfg.chunkerInputDim(lvl),
            d_model,
            cfg.norm_eps,
        );

        shared_kv.reset();
        try encodeEncoderStack(
            trace_lin,
            &enc,
            cfg,
            weights,
            lvl,
            try weights.encoder(lvl),
            tf_layout,
            &scratch_buf,
            &shared_kv,
            null,
            agg_slice,
            enc_slice,
            num_full,
        );
        if (lvl == top_lvl and use_trace_recall and trace_scores_buf != null) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const d_h_idx: usize = d_idx / h_idx;
            const idx_q_slice = BufferSlice.at(&scratch_buf, trace_idx_q_off);
            const idx_k_slice = BufferSlice.at(&scratch_buf, trace_idx_k_off);
            try kernels.encodeLinear(&enc, enc_slice, weights.indexerWQ(), null, idx_q_slice, num_full, d_idx, d_model);
            try kernels.encodeLinear(&enc, enc_slice, weights.indexerWK(), null, idx_k_slice, num_full, d_idx, d_model);
            enc.memoryBarrier();
            try kernels.encodeLightningIndexerScores(
                &enc,
                idx_q_slice,
                idx_k_slice,
                weights.indexerWHead(),
                BufferSlice.whole(&trace_scores_buf.?),
                num_full,
                num_full,
                0,
                h_idx,
                d_h_idx,
                num_full,
            );
            enc.memoryBarrier();
        }
    }

    var trace_recall_ctx: ?MetalPrefillRecallCtx = null;
    if (use_trace_recall) {
        enc.end();
        enc_active = false;
        _ = try PhotonKernelLib.submitAndProfile(&cmd, profiler, "forward_trace_enc_scores");

        const k_blk: usize = @intCast(effective_recall_k);
        const q_top = q_counts[num_levels];
        const scores_f32 = try trace_scores_buf.?.asSliceConst(f32);

        trace_sel_counts_buf = try device.allocShared(trace_num_metas * @sizeOf(u32));
        trace_sel_blocks_buf = try device.allocShared(trace_num_metas * k_blk * @sizeOf(u32));
        trace_rope_buf = try device.allocShared(trace_max_elig * @sizeOf(u32));

        const sel_counts_u32 = try trace_sel_counts_buf.?.asSliceMut(u32);
        const sel_blocks_u32 = try trace_sel_blocks_buf.?.asSliceMut(u32);
        const rope_u32 = try trace_rope_buf.?.asSliceMut(u32);
        @memset(sel_counts_u32, 0);
        @memset(sel_blocks_u32, 0);

        for (1..trace_num_metas) |g| {
            const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride, cfg.local_swa_window);
            if (elig == 0) continue;
            const score_row = scores_f32[(g - 1) * q_top .. g * q_top];
            const dst = sel_blocks_u32[g * k_blk .. (g + 1) * k_blk];
            sel_counts_u32[g] = @intCast(photon.ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst));
        }

        const r_1 = cfg.prefix_lens[0];
        for (0..trace_max_elig) |m| {
            rope_u32[m] = @intCast(m * meta_stride + r_1);
        }

        trace_recall_kv = try MetalKvCache.init(device, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, trace_max_elig * meta_stride);

        cmd.deinit();
        cmd = try device.beginCommandBuffer();
        enc = try cmd.beginComputeEncoder();
        enc_active = true;

        try encodeMaterializeContiguousRecallBlocksWithHalo(
            trace_lin,
            &enc,
            cfg,
            weights.decoder(0),
            tf_layout,
            &scratch_buf,
            edec_slice,
            BufferSlice.at(&scratch_buf, trace_halo_emb_off),
            BufferSlice.whole(&trace_rope_buf.?),
            trace_max_elig,
            meta_stride,
            &trace_recall_kv.?,
        );
        trace_recall_ctx = .{
            .recall_kv = &trace_recall_kv.?,
            .meta_sel_counts = BufferSlice.whole(&trace_sel_counts_buf.?),
            .meta_sel_blocks = BufferSlice.whole(&trace_sel_blocks_buf.?),
            .meta_stride = meta_stride,
            .max_k = k_blk,
        };
    }

    // 3. Single causal shift at top level (l = L)
    const n_top = n_counts[num_levels];
    try encodeCopyFloats(kernels, &enc, weights.startLatent(), ztop_slice, 1, d_model);
    if (n_top > 1) {
        const dst_tail = BufferSlice.at(&out_buf, ztop_off + @as(u64, @intCast(d_model)) * @sizeOf(f32));
        try encodeCopyFloats(
            kernels,
            &enc,
            BufferSlice.at(&out_buf, enc_offs[top_lvl]),
            dst_tail,
            n_top - 1,
            d_model,
        );
    }

    // 4. Top-down tree-aligned decoding (l = L .. 1)
    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const l = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const n_curr = n_counts[l];
        const n_child = n_counts[l - 1];

        const cond_slice = if (lvl == top_lvl)
            ztop_slice
        else
            BufferSlice.at(&out_buf, dec_offs[lvl + 1]);
        const conv_slice = BufferSlice.at(&out_buf, conv_offs[lvl]);
        const conv_w = weights.converter(lvl);

        try trace_lin.encodeConverter(
            &enc,
            cond_slice,
            conv_w,
            conv_slice,
            n_curr,
            d_model,
            r_l,
            d_dec,
        );

        const hist_base_off = if (lvl == 0) edec_off else enc_offs[lvl - 1];
        const dec_w = weights.decoder(lvl);

        if (lvl == 0) {
            const num_tokens = seq_len - 1;
            const num_active_chunks: usize = if (num_tokens == 0) 1 else ((num_tokens - 1) / c_l) + 1;
            const dec0_p0 = BufferSlice.at(&out_buf, dec_offs[0]);
            const dec0_toks = BufferSlice.at(&out_buf, dec_offs[0] + @as(u64, @intCast(d_0_dec)) * @sizeOf(f32));
            try encodeSwaDecoderStackBatchedWithRecall(
                trace_lin,
                &enc,
                cfg,
                dec_w,
                swa_trace_layout,
                &scratch_buf,
                conv_slice,
                edec_slice,
                num_active_chunks,
                r_l,
                c_l,
                num_tokens,
                dec0_p0,
                if (num_tokens > 0) dec0_toks else null,
                null,
                null,
                null,
                trace_recall_ctx,
            );
        } else {
            for (0..n_curr) |g0| {
                const base = g0 * c_l;
                const m = @min(c_l, n_child - base);
                const local_win = r_l + m - 1;

                const prefix_g = BufferSlice.at(&out_buf, conv_offs[lvl] + @as(u64, @intCast(g0 * r_l * d_dec)) * @sizeOf(f32));
                try encodeCopyFloats(kernels, &enc, prefix_g, local_in_slice, r_l, d_dec);

                if (m > 1) {
                    const hist_g = BufferSlice.at(&out_buf, hist_base_off + @as(u64, @intCast(base * d_dec)) * @sizeOf(f32));
                    const hist_dst = BufferSlice.at(&scratch_buf, local_in_off + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32));
                    try encodeCopyFloats(kernels, &enc, hist_g, hist_dst, m - 1, d_dec);
                }

                shared_kv.reset();
                try encodeTransformerStackWithRope(
                    trace_lin,
                    &enc,
                    cfg,
                    dec_w,
                    tf_layout,
                    &scratch_buf,
                    &shared_kv,
                    null,
                    local_in_slice,
                    local_out_slice,
                    local_win,
                    cfg.dec_nope_mask[lvl],
                    .{},
                );

                const slice_src = BufferSlice.at(&scratch_buf, local_out_off + @as(u64, @intCast((r_l - 1) * d_dec)) * @sizeOf(f32));
                const slice_dst = BufferSlice.at(&out_buf, dec_offs[lvl] + @as(u64, @intCast(base * d_dec)) * @sizeOf(f32));
                try encodeCopyFloats(kernels, &enc, slice_src, slice_dst, m, d_dec);
            }
        }
    }

    // 5. LM output head: X_hat^(0) [T, D_0_dec] -> logits [T, V]
    try trace_lin.encodeLinear(
        &enc,
        BufferSlice.at(&out_buf, dec_offs[0]),
        weights.lmHeadWeight(),
        null,
        BufferSlice.at(&out_buf, logits_off),
        seq_len,
        cfg.vocab_size,
        d_0_dec,
    );

    enc.end();
    enc_active = false;

    const timing = try PhotonKernelLib.submitAndProfile(&cmd, profiler, "forward_trace_metal");

    const raw = try out_buf.asBytesConst();
    for (0..num_levels) |lvl| {
        const lt = &levels_out[lvl];
        if (lt.agg_summaries.len > 0) {
            const off: usize = @intCast(agg_offs[lvl]);
            @memcpy(std.mem.sliceAsBytes(lt.agg_summaries), raw[off .. off + lt.agg_summaries.len * @sizeOf(f32)]);
        }
        if (lt.enc_states.len > 0) {
            const off: usize = @intCast(enc_offs[lvl]);
            @memcpy(std.mem.sliceAsBytes(lt.enc_states), raw[off .. off + lt.enc_states.len * @sizeOf(f32)]);
        }
        {
            const off: usize = @intCast(conv_offs[lvl]);
            @memcpy(std.mem.sliceAsBytes(lt.conv_prefixes), raw[off .. off + lt.conv_prefixes.len * @sizeOf(f32)]);
        }
        {
            const off: usize = @intCast(dec_offs[lvl]);
            @memcpy(std.mem.sliceAsBytes(lt.dec_reconstructions), raw[off .. off + lt.dec_reconstructions.len * @sizeOf(f32)]);
        }
    }
    {
        const off: usize = @intCast(logits_off);
        @memcpy(std.mem.sliceAsBytes(logits_out), raw[off .. off + logits_out.len * @sizeOf(f32)]);
    }

    return .{
        .allocator = allocator,
        .levels = levels_out,
        .logits = logits_out,
        .timing = timing,
    };
}

// ---------------------------------------------------------------------------
// True Weight-Sharing Batched M = c RecGen Decode Executor (PERF-SPRINT-2)
// ---------------------------------------------------------------------------

const BatchedRecGenArenaLayout = struct {
    tf: TransformerScratchLayout,
    tok_emb: u64,
    token_rec: u64,
    roll_in: u64,
    roll_out: u64,
    roll_bottleneck: u64,
    roll_chunk_normed: u64,
    roll_agg: u64,
    f16_scratch: u64,
    has_f16_scratch: bool,
    hint8_scratch: Hint8ScratchOffsets = .{},
    argmax_vals: u64,
    argmax_idxs: u64,
    max_batch: usize,
    max_rows: usize,
    total_bytes: usize,

    fn plan(
        cfg: *const PhotonConfig,
        max_batch: usize,
        precision: WeightPrecision,
        has_hint8: bool,
    ) RuntimeError!BatchedRecGenArenaLayout {
        const mb = @max(max_batch, 1);
        var max_r: usize = 1;
        var max_flat_top: usize = 1;
        for (0..cfg.num_levels) |lvl| {
            if (cfg.prefix_lens[lvl] > max_r) max_r = cfg.prefix_lens[lvl];
            const flat = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (flat > max_flat_top) max_flat_top = flat;
        }
        const max_rows = std.math.mul(usize, mb, max_r) catch return error.ShapeOverflow;
        const d_0_dec = cfg.d0Dec();

        var planner = ArenaPlanner{};
        const tf = try TransformerScratchLayout.reserve(&planner, cfg, max_rows);
        const tok_emb = try planner.reserveFloats(mb * d_0_dec);
        const token_rec = try planner.reserveFloats(mb * d_0_dec);
        const roll_in = try planner.reserveFloats(max_rows * cfg.d_model);
        const roll_out = try planner.reserveFloats(max_rows * cfg.d_model);
        const roll_bottleneck = try planner.reserveFloats(mb * max_flat_top);
        const roll_chunk_normed = try planner.reserveFloats(mb * max_flat_top);
        const roll_agg = try planner.reserveFloats(mb * cfg.d_model);

        const need_f16 = (precision == .i8_row_f16);
        const q_dim = cfg.n_heads * cfg.head_dim;
        const max_layer_in = @max(cfg.d_model, @max(q_dim, cfg.d_ff));
        const f16_scratch = if (need_f16) blk: {
            const max_f16_elems = @max(max_rows * max_layer_in, mb * max_flat_top);
            break :blk try planner.reserveHalfs(max_f16_elems);
        } else 0;
        const hint8_scratch = try Hint8ScratchOffsets.reserve(&planner, has_hint8, max_rows, max_layer_in, mb * max_flat_top);

        const argmax_vals = try planner.reserveFloats(mb * photon_kernels.ARGMAX_MAX_BLOCKS);
        const argmax_idxs = try planner.reserveFloats(mb * photon_kernels.ARGMAX_MAX_BLOCKS);

        return .{
            .tf = tf,
            .tok_emb = tok_emb,
            .token_rec = token_rec,
            .roll_in = roll_in,
            .roll_out = roll_out,
            .roll_bottleneck = roll_bottleneck,
            .roll_chunk_normed = roll_chunk_normed,
            .roll_agg = roll_agg,
            .f16_scratch = f16_scratch,
            .has_f16_scratch = need_f16,
            .hint8_scratch = hint8_scratch,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .max_batch = mb,
            .max_rows = max_rows,
            .total_bytes = planner.totalBytes(),
        };
    }
};

/// True Weight-Sharing Batched `M = c` `RecGen` Decode Executor for Apple M5 Max NAX.
///
/// Shares read-only `MetalPhotonWeights` across `c` concurrent `MetalSession`s by stacking
/// `[c, D]` activations for every linear projection in `dec[1]`, `lm_head`, and synchronized or
/// staggered chunk rollovers (`dec[2]`, `chunker[2]`, `enc[2]`, `conv[1..2]`, `dec[1..2]` prefix),
/// while executing attention strictly against each session's isolated private KV/SWA/recall caches.
pub const MetalBatchedRecGenExecutor = struct {
    pub const MAX_FUSED_STEPS: usize = 4;

    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const MetalPhotonWeights,
    max_batch: usize,
    layout: BatchedRecGenArenaLayout,
    arena: Buffer,
    tok_ring_buf: Buffer,
    logits_buf: Buffer,
    gpu_stats: MetalGpuStats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        borrowed_int8: ?*const Int8KernelLib,
        weights: *const MetalPhotonWeights,
        max_batch: usize,
    ) RuntimeError!MetalBatchedRecGenExecutor {
        const mb = @max(max_batch, 1);
        const cfg = &weights.config;
        const layout = try BatchedRecGenArenaLayout.plan(cfg, mb, weights.precision, weights.has_hint8_weights);

        var arena = try device.allocPrivate(layout.total_bytes);
        errdefer arena.deinit();

        const tok_ring_elems = (MAX_FUSED_STEPS + 1) * mb;
        var tok_ring_buf = try device.allocShared(tok_ring_elems * @sizeOf(u32));
        errdefer tok_ring_buf.deinit();
        @memset(try tok_ring_buf.asSliceMut(u32), 0);

        const logits_elems = std.math.mul(usize, mb, cfg.vocab_size) catch return error.ShapeOverflow;
        const logits_bytes = try checkedFloatBytes(logits_elems);
        var logits_buf = try device.allocShared(@intCast(logits_bytes));
        errdefer logits_buf.deinit();

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .int8_kernels = borrowed_int8,
            .weights = weights,
            .max_batch = mb,
            .layout = layout,
            .arena = arena,
            .tok_ring_buf = tok_ring_buf,
            .logits_buf = logits_buf,
        };
    }

    pub fn deinit(self: *MetalBatchedRecGenExecutor) void {
        self.logits_buf.deinit();
        self.tok_ring_buf.deinit();
        self.arena.deinit();
    }

    fn linearContext(self: *MetalBatchedRecGenExecutor) LinearContext {
        return .{
            .kernels = self.kernels,
            .int8 = self.int8_kernels,
            .precision = self.weights.precision,
            .f16_scratch = if (self.layout.has_f16_scratch)
                BufferSlice.at(&self.arena, self.layout.f16_scratch)
            else
                null,
            .hint8_scratch = self.layout.hint8_scratch.bind(&self.arena),
            .gpu_stats = &self.gpu_stats,
        };
    }

    fn encodeBatchedSwaDec0(
        self: *MetalBatchedRecGenExecutor,
        enc: *ComputeEncoder,
        sessions: []const *MetalSession,
        tok_embs: BufferSlice,
        out_token_rec: BufferSlice,
        out_f16_direct: bool,
    ) RuntimeError!void {
        const c = sessions.len;
        std.debug.assert(c >= 2 and c <= self.max_batch);
        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const swa_window: usize = cfg.local_swa_window;
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        const stack = self.weights.decoder(0);
        const lin = self.linearContext();
        const use_nax_f16 = (stack.precision == .i8_row_f16) and !stack.has_hint8 and lin.useNaxF16(c);

        const scratch = self.layout.tf.layerScratch(&self.arena);
        const h_a = self.layout.tf.hA(&self.arena);
        const h_b = self.layout.tf.hB(&self.arena);

        // Materialize recall KV for any dirty sessions before layer 0 (disjoint per-session arenas).
        var any_recall_dirty = false;
        for (sessions) |sess| {
            if (sess.recall_kv_dirty) {
                try sess.encodeEnsureRecallKvMaterialized(enc);
                any_recall_dirty = true;
            }
        }
        if (any_recall_dirty) {
            enc.memoryBarrier();
        }

        const dec0_layers = stack.layers.len;
        for (0..dec0_layers) |layer_idx| {
            const lw = stack.layerWeights(layer_idx);
            const dec0_rope_stride: f32 = if (cfg.decLayerUsesRope(0, layer_idx)) 1.0 else 0.0;
            const layer_in = if (layer_idx == 0) tok_embs else if (layer_idx % 2 == 1) h_a else h_b;
            const layer_out = if (layer_idx % 2 == 0) h_a else h_b;

            // 1. Batched Attention Norm + Q, K, V projections (weights read ONCE across c sessions!)
            if (use_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                if (layer_idx == 0) {
                    try self.kernels.encodeRmsNormToF16(enc, layer_in, lw.attn_norm, x_f16, c, d, cfg.norm_eps);
                    enc.memoryBarrier();
                }
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, scratch.q, c, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, scratch.k, c, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, scratch.v, c, kv_dim, d);
                self.gpu_stats.int8_nax_f16_dispatches += 3;
            } else {
                if (layer_idx == 0) {
                    try self.kernels.encodeRmsNorm(enc, layer_in, lw.attn_norm, scratch.normed, c, d, cfg.norm_eps);
                    enc.memoryBarrier();
                }
                try lin.encodeLinear(enc, scratch.normed, lw.w_q, lw.q_bias, scratch.q, c, q_dim, d);
                try lin.encodeLinear(enc, scratch.normed, lw.w_k, lw.k_bias, scratch.k, c, kv_dim, d);
                try lin.encodeLinear(enc, scratch.normed, lw.w_v, lw.v_bias, scratch.v, c, kv_dim, d);
            }
            enc.memoryBarrier();

            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try self.kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, c * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try self.kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, c * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }

            // 2. Concurrent per-session RoPE + SWA ring append (disjoint per-session caches -> 1 barrier!)
            for (sessions, 0..) |sess, b| {
                const p = sess.swa_tokens_written;
                const ring_bufs = try sess.swa_kv.layerBuffers(layer_idx);
                const q_b = BufferSlice.at(&self.arena, self.layout.tf.q + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                const k_b = BufferSlice.at(&self.arena, self.layout.tf.k + @as(u64, @intCast(b * kv_dim)) * @sizeOf(f32));
                const v_b = BufferSlice.at(&self.arena, self.layout.tf.v + @as(u64, @intCast(b * kv_dim)) * @sizeOf(f32));
                try self.kernels.encodeRopeQkSwaRingAppendWithStride(
                    enc,
                    q_b,
                    k_b,
                    v_b,
                    ring_bufs.k_cache,
                    ring_bufs.v_cache,
                    1,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    p + r_1,
                    p,
                    ring_bufs.max_seq,
                    cfg.rope_theta,
                    dec0_rope_stride,
                );
            }
            enc.memoryBarrier();

            // 3. Concurrent per-session SWA (+ optional Recall) SDPA (strictly isolated -> 1 barrier!)
            for (sessions, 0..) |sess, b| {
                const p = sess.swa_tokens_written;
                const pref_bufs = try sess.dec_kv[0].layerBuffers(layer_idx);
                const ring_bufs = try sess.swa_kv.layerBuffers(layer_idx);
                const recall_len: usize = if (sess.recall_kv) |*rkv| rkv.len else 0;
                const q_b = BufferSlice.at(&self.arena, self.layout.tf.q + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                const attn_b = BufferSlice.at(&self.arena, self.layout.tf.attn_ctx + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                if (recall_len > 0) {
                    const rkv_bufs = try sess.recall_kv.?.layerBuffers(layer_idx);
                    try self.kernels.encodeCausalSdpaSwaRecall(
                        enc,
                        q_b,
                        pref_bufs.k_cache,
                        pref_bufs.v_cache,
                        rkv_bufs.k_cache,
                        rkv_bufs.v_cache,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        attn_b,
                        1,
                        r_1,
                        recall_len,
                        c_1,
                        swa_window,
                        p,
                        ring_bufs.max_seq,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                } else {
                    try self.kernels.encodeCausalSdpaSwa(
                        enc,
                        q_b,
                        pref_bufs.k_cache,
                        pref_bufs.v_cache,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        attn_b,
                        1,
                        r_1,
                        c_1,
                        swa_window,
                        p,
                        ring_bufs.max_seq,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                }
            }
            enc.memoryBarrier();

            // 4. Batched W_o + Fused Residual+RMSNorm + Batched SwiGLU + Batched W_down + Fused Next/Final Norm
            if (use_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                try ik.encodeCastF32ToF16(enc, scratch.attn_ctx, x_f16, c * q_dim);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_o.i8_row.weights, lw.w_o.i8_row.scales, null, scratch.sub_out, c, d, q_dim);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();

                try self.kernels.encodeResidualAddRmsNormToF16(enc, layer_in, scratch.sub_out, lw.ffn_norm, scratch.mid, x_f16, c, d, cfg.norm_eps);
                enc.memoryBarrier();

                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, scratch.ffn_gate, c, cfg.d_ff, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, scratch.ffn_up, c, cfg.d_ff, d);
                self.gpu_stats.int8_nax_f16_dispatches += 2;
                enc.memoryBarrier();

                try self.kernels.encodeSiluMulToF16(enc, scratch.ffn_gate, scratch.ffn_up, x_f16, c * cfg.d_ff);
                enc.memoryBarrier();

                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, scratch.sub_out, c, d, cfg.d_ff);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();

                if (layer_idx + 1 < dec0_layers) {
                    const next_lw = stack.layerWeights(layer_idx + 1);
                    try self.kernels.encodeResidualAddRmsNormToF16(enc, scratch.mid, scratch.sub_out, next_lw.attn_norm, layer_out, x_f16, c, d, cfg.norm_eps);
                } else if (out_f16_direct) {
                    try self.kernels.encodeResidualAddRmsNormToF16(enc, scratch.mid, scratch.sub_out, stack.finalNorm(), layer_out, x_f16, c, d, cfg.norm_eps);
                } else {
                    try self.kernels.encodeResidualAddRmsNorm(enc, scratch.mid, scratch.sub_out, stack.finalNorm(), layer_out, out_token_rec, c, d, cfg.norm_eps);
                }
                enc.memoryBarrier();
            } else {
                try lin.encodeLinear(enc, scratch.attn_ctx, lw.w_o, null, scratch.sub_out, c, d, q_dim);
                enc.memoryBarrier();

                try self.kernels.encodeResidualAddRmsNorm(enc, layer_in, scratch.sub_out, lw.ffn_norm, scratch.mid, scratch.normed, c, d, cfg.norm_eps);
                enc.memoryBarrier();

                try lin.encodeLinear(enc, scratch.normed, lw.w_gate, null, scratch.ffn_gate, c, cfg.d_ff, d);
                try lin.encodeLinear(enc, scratch.normed, lw.w_up, null, scratch.ffn_up, c, cfg.d_ff, d);
                enc.memoryBarrier();

                try self.kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, c * cfg.d_ff);
                enc.memoryBarrier();

                try lin.encodeLinear(enc, scratch.ffn_gate, lw.w_down, null, scratch.sub_out, c, d, cfg.d_ff);
                enc.memoryBarrier();

                if (layer_idx + 1 < dec0_layers) {
                    const next_lw = stack.layerWeights(layer_idx + 1);
                    try self.kernels.encodeResidualAddRmsNorm(enc, scratch.mid, scratch.sub_out, next_lw.attn_norm, layer_out, scratch.normed, c, d, cfg.norm_eps);
                } else {
                    try self.kernels.encodeResidualAddRmsNorm(enc, scratch.mid, scratch.sub_out, stack.finalNorm(), layer_out, out_token_rec, c, d, cfg.norm_eps);
                }
                enc.memoryBarrier();
            }
        }

        for (sessions) |sess| {
            sess.swa_tokens_written += 1;
            sess.swa_kv.len = @min(sess.swa_tokens_written, swa_window + 1);
            sess.counters.decoder_local_steps[0] += 1;
        }
    }

    const BatchedStackKvKind = enum {
        enc_top,
        dec_lvl,
    };

    /// Weight-sharing batched Transformer stack across `k >= 2` sessions (`M = k * per_sess_rows`),
    /// sharing all linear projections (`Q, K, V, W_o, W_gate, W_up, W_down`) while keeping each
    /// session's KV cache (`enc_kv[top_lvl]` or `dec_kv[lvl]`) strictly isolated.
    fn encodeBatchedTransformerStack(
        self: *MetalBatchedRecGenExecutor,
        enc: *ComputeEncoder,
        stack: MetalStackSlices,
        sessions: []const *MetalSession,
        input: BufferSlice,
        out: BufferSlice,
        per_sess_rows: usize,
        kv_kind: BatchedStackKvKind,
        lvl: usize,
        skip_final_layer_tail: bool,
    ) RuntimeError!void {
        const k_sess = sessions.len;
        const total_rows = k_sess * per_sess_rows;
        std.debug.assert(k_sess >= 2 and total_rows <= self.layout.max_rows);

        for (sessions) |sess| {
            const kv = if (kv_kind == .enc_top) &sess.enc_kv[lvl] else &sess.dec_kv[lvl];
            const new_len = std.math.add(usize, kv.len, per_sess_rows) catch return error.KvCacheOverflow;
            if (new_len > kv.capacity) return error.KvCacheOverflow;
        }

        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const lin = self.linearContext();
        const use_nax_f16 = (stack.precision == .i8_row_f16) and !stack.has_hint8 and lin.useNaxF16(total_rows);

        const scratch = self.layout.tf.layerScratch(&self.arena);
        const h_a = self.layout.tf.hA(&self.arena);
        const h_b = self.layout.tf.hB(&self.arena);

        const stack_layers = stack.layers.len;
        for (0..stack_layers) |layer_idx| {
            const lw = stack.layerWeights(layer_idx);
            const use_rope = if (kv_kind == .enc_top)
                cfg.encLayerUsesRope(lvl, layer_idx)
            else
                cfg.decLayerUsesRope(lvl, layer_idx);
            const stack_rope_stride: f32 = if (!use_rope)
                0.0
            else if (kv_kind == .enc_top)
                cfg.encRopeStrideAt(lvl)
            else
                1.0;
            const layer_in = if (layer_idx == 0) input else if (layer_idx % 2 == 1) h_a else h_b;
            const layer_out = if (layer_idx % 2 == 0) h_a else h_b;

            if (use_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                if (layer_idx == 0) {
                    try self.kernels.encodeRmsNormToF16(enc, layer_in, lw.attn_norm, x_f16, total_rows, d, cfg.norm_eps);
                    enc.memoryBarrier();
                }
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, scratch.q, total_rows, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, scratch.k, total_rows, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, scratch.v, total_rows, kv_dim, d);
                self.gpu_stats.int8_nax_f16_dispatches += 3;
            } else {
                if (layer_idx == 0) {
                    try self.kernels.encodeRmsNorm(enc, layer_in, lw.attn_norm, scratch.normed, total_rows, d, cfg.norm_eps);
                    enc.memoryBarrier();
                }
                try lin.encodeLinear(enc, scratch.normed, lw.w_q, lw.q_bias, scratch.q, total_rows, q_dim, d);
                try lin.encodeLinear(enc, scratch.normed, lw.w_k, lw.k_bias, scratch.k, total_rows, kv_dim, d);
                try lin.encodeLinear(enc, scratch.normed, lw.w_v, lw.v_bias, scratch.v, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();

            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try self.kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, total_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try self.kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, total_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }

            // Per-session RoPE + KV cache append (all k_sess launched concurrently -> 1 barrier!)
            for (sessions, 0..) |sess, j| {
                const kv = if (kv_kind == .enc_top) &sess.enc_kv[lvl] else &sess.dec_kv[lvl];
                const cache_offset = kv.len;
                const rope_pos_offset: usize = if (kv_kind == .dec_lvl and lvl == 0)
                    (sess.swa_tokens_written / cfg.chunk_sizes[0]) * cfg.chunk_sizes[0]
                else
                    cache_offset;
                const kv_bufs = try kv.layerBuffers(layer_idx);
                const q_j = BufferSlice.at(&self.arena, self.layout.tf.q + @as(u64, @intCast(j * per_sess_rows * q_dim)) * @sizeOf(f32));
                const k_j = BufferSlice.at(&self.arena, self.layout.tf.k + @as(u64, @intCast(j * per_sess_rows * kv_dim)) * @sizeOf(f32));
                const v_j = BufferSlice.at(&self.arena, self.layout.tf.v + @as(u64, @intCast(j * per_sess_rows * kv_dim)) * @sizeOf(f32));

                if (kv_bufs.precision == .i8) {
                    try self.kernels.encodeRopeQkKvAppendI8WithStride(
                        enc,
                        q_j,
                        k_j,
                        v_j,
                        kv_bufs.k_cache,
                        kv_bufs.v_cache,
                        kv_bufs.k_scales.?,
                        kv_bufs.v_scales.?,
                        per_sess_rows,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        rope_pos_offset,
                        cache_offset,
                        kv_bufs.max_seq,
                        cfg.rope_theta,
                        stack_rope_stride,
                    );
                } else {
                    try self.kernels.encodeRopeQkKvAppendWithStride(
                        enc,
                        q_j,
                        k_j,
                        v_j,
                        kv_bufs.k_cache,
                        kv_bufs.v_cache,
                        per_sess_rows,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        rope_pos_offset,
                        cache_offset,
                        kv_bufs.max_seq,
                        cfg.rope_theta,
                        stack_rope_stride,
                    );
                }
            }
            enc.memoryBarrier();

            // For dec[0] prefix prefill during decode (swa_tokens_written > 0), only dec_kv[0]
            // is read by subsequent SWA tokens; the last layer's hidden output is unused.
            if (skip_final_layer_tail and layer_idx + 1 == stack_layers) {
                break;
            }

            // Per-session Causal SDPA (all k_sess launched concurrently -> 1 barrier!)
            for (sessions, 0..) |sess, j| {
                const kv = if (kv_kind == .enc_top) &sess.enc_kv[lvl] else &sess.dec_kv[lvl];
                const cache_offset = kv.len;
                const kv_len = cache_offset + per_sess_rows;
                const kv_bufs = try kv.layerBuffers(layer_idx);
                const q_j = BufferSlice.at(&self.arena, self.layout.tf.q + @as(u64, @intCast(j * per_sess_rows * q_dim)) * @sizeOf(f32));
                const attn_j = BufferSlice.at(&self.arena, self.layout.tf.attn_ctx + @as(u64, @intCast(j * per_sess_rows * q_dim)) * @sizeOf(f32));
                const sess_scratch = sess.decode_layout.tf.layerScratch(&sess.decode_arena);

                const splitk_splits: usize = if (per_sess_rows == 1)
                    if (sess_scratch.splitk) |sk|
                        PhotonKernelLib.splitKNumSplits(@min(kv_len, cache_offset + 1), cfg.n_heads, sk.max_splits)
                    else
                        1
                else
                    1;

                if (kv_bufs.precision == .i8) {
                    if (splitk_splits > 1) {
                        try self.kernels.encodeCausalSdpaSplitKKvI8(
                            enc,
                            q_j,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            kv_bufs.k_scales.?,
                            kv_bufs.v_scales.?,
                            sess_scratch.splitk.?,
                            attn_j,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            cache_offset,
                            splitk_splits,
                        );
                        self.gpu_stats.splitk_sdpa_dispatches += 1;
                    } else {
                        try self.kernels.encodeCausalSdpaKvI8(
                            enc,
                            q_j,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            kv_bufs.k_scales.?,
                            kv_bufs.v_scales.?,
                            attn_j,
                            per_sess_rows,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            cache_offset,
                        );
                    }
                } else {
                    if (splitk_splits > 1) {
                        try self.kernels.encodeCausalSdpaSplitK(
                            enc,
                            q_j,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            sess_scratch.splitk.?,
                            attn_j,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            cache_offset,
                            splitk_splits,
                        );
                        self.gpu_stats.splitk_sdpa_dispatches += 1;
                    } else {
                        try self.kernels.encodeCausalSdpa(
                            enc,
                            q_j,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            attn_j,
                            per_sess_rows,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            cache_offset,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // Batched W_o + Fused Residual+RMSNorm + Batched SwiGLU + Batched W_down + Fused Next/Final Norm
            if (use_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                try ik.encodeCastF32ToF16(enc, scratch.attn_ctx, x_f16, total_rows * q_dim);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_o.i8_row.weights, lw.w_o.i8_row.scales, null, scratch.sub_out, total_rows, d, q_dim);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();

                try self.kernels.encodeResidualAddRmsNormToF16(enc, layer_in, scratch.sub_out, lw.ffn_norm, scratch.mid, x_f16, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();

                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, scratch.ffn_gate, total_rows, cfg.d_ff, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, scratch.ffn_up, total_rows, cfg.d_ff, d);
                self.gpu_stats.int8_nax_f16_dispatches += 2;
                enc.memoryBarrier();

                try self.kernels.encodeSiluMulToF16(enc, scratch.ffn_gate, scratch.ffn_up, x_f16, total_rows * cfg.d_ff);
                enc.memoryBarrier();

                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, scratch.sub_out, total_rows, d, cfg.d_ff);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();

                if (layer_idx + 1 < stack_layers) {
                    const next_lw = stack.layerWeights(layer_idx + 1);
                    try self.kernels.encodeResidualAddRmsNormToF16(enc, scratch.mid, scratch.sub_out, next_lw.attn_norm, layer_out, x_f16, total_rows, d, cfg.norm_eps);
                } else {
                    try self.kernels.encodeResidualAddRmsNorm(enc, scratch.mid, scratch.sub_out, stack.finalNorm(), layer_out, out, total_rows, d, cfg.norm_eps);
                }
                enc.memoryBarrier();
            } else {
                try lin.encodeLinear(enc, scratch.attn_ctx, lw.w_o, null, scratch.sub_out, total_rows, d, q_dim);
                enc.memoryBarrier();

                try self.kernels.encodeResidualAddRmsNorm(enc, layer_in, scratch.sub_out, lw.ffn_norm, scratch.mid, scratch.normed, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();

                try lin.encodeLinear(enc, scratch.normed, lw.w_gate, null, scratch.ffn_gate, total_rows, cfg.d_ff, d);
                try lin.encodeLinear(enc, scratch.normed, lw.w_up, null, scratch.ffn_up, total_rows, cfg.d_ff, d);
                enc.memoryBarrier();

                try self.kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, total_rows * cfg.d_ff);
                enc.memoryBarrier();

                try lin.encodeLinear(enc, scratch.ffn_gate, lw.w_down, null, scratch.sub_out, total_rows, d, cfg.d_ff);
                enc.memoryBarrier();

                if (layer_idx + 1 < stack_layers) {
                    const next_lw = stack.layerWeights(layer_idx + 1);
                    try self.kernels.encodeResidualAddRmsNorm(enc, scratch.mid, scratch.sub_out, next_lw.attn_norm, layer_out, scratch.normed, total_rows, d, cfg.norm_eps);
                } else {
                    try self.kernels.encodeResidualAddRmsNorm(enc, scratch.mid, scratch.sub_out, stack.finalNorm(), layer_out, out, total_rows, d, cfg.norm_eps);
                }
                enc.memoryBarrier();
            }
        }

        for (sessions) |sess| {
            const kv = if (kv_kind == .enc_top) &sess.enc_kv[lvl] else &sess.dec_kv[lvl];
            kv.len += per_sess_rows;
        }
    }

    /// Handles synchronized AND staggered `RecGen` chunk rollovers across `sessions[0..c]`,
    /// batching every stage (`dec[2]`, `chunker[2]`, `enc[2]`, `conv[1..2]`, `dec[1..2]` prefix)
    /// across whatever subset `k <= c` of sessions hit a boundary on this tick.
    fn encodeBatchedRollovers(
        self: *MetalBatchedRecGenExecutor,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        sessions: []const *MetalSession,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const c_0 = cfg.chunk_sizes[0];
        const lin = self.linearContext();

        var roll_sessions: std.ArrayList(*MetalSession) = .empty;
        defer roll_sessions.deinit(self.allocator);
        var roll_max_lvls: std.ArrayList(usize) = .empty;
        defer roll_max_lvls.deinit(self.allocator);

        for (sessions) |sess| {
            if (sess.open_tokens_len == c_0) {
                try roll_sessions.append(self.allocator, sess);
            }
        }
        if (roll_sessions.items.len == 0) return;

        // If only 1 session rolls over on this tick, delegate directly to its fused M=1 rollover!
        if (roll_sessions.items.len == 1) {
            _ = try roll_sessions.items[0].encodeRolloverChunkRecGen(cmd, enc);
            return;
        }

        // L == 1 special case: all rolling sessions advance topChunker -> topEncoder -> conv[0] -> dec[0] prefix.
        if (num_levels == 1) {
            const k_meta = roll_sessions.items.len;
            const c_top = cfg.chunk_sizes[0];
            const flat_elems = c_top * d_0_dec;
            const r_0 = cfg.prefix_lens[0];

            for (roll_sessions.items) |sess| {
                std.debug.assert(sess.open_bottleneck_len == c_top);
                sess.open_tokens_len = 0;
            }

            const d_before = cmd.dispatch_count;
            // Gather open_bottleneck [k_meta, c_top * d_0_dec]
            for (roll_sessions.items, 0..) |sess, j| {
                const dst = BufferSlice.at(&self.arena, self.layout.roll_bottleneck + @as(u64, @intCast(j * flat_elems)) * @sizeOf(f32));
                try self.kernels.encodeChunkConcat(enc, BufferSlice.whole(&sess.open_bottleneck.?), dst, 1, c_top, d_0_dec, 0);
            }
            enc.memoryBarrier();

            const agg_slice = BufferSlice.at(&self.arena, self.layout.roll_agg);
            const chunk_norm = BufferSlice.at(&self.arena, self.layout.roll_chunk_normed);
            try encodeChunker(lin, enc, self.weights.topChunker(), BufferSlice.at(&self.arena, self.layout.roll_bottleneck), chunk_norm, agg_slice, k_meta, c_top, d_0_dec, d_model, cfg.norm_eps);

            const enc_out = BufferSlice.at(&self.arena, self.layout.roll_out);
            try self.encodeBatchedTransformerStack(enc, self.weights.topEncoder(), roll_sessions.items, agg_slice, enc_out, 1, .enc_top, 0, false);

            // Scatter activeRecSlice(0)
            for (roll_sessions.items, 0..) |sess, j| {
                const src = BufferSlice.at(&self.arena, self.layout.roll_out + @as(u64, @intCast(j * d_model)) * @sizeOf(f32));
                try self.kernels.encodeChunkConcat(enc, src, sess.activeRecSlice(0), 1, 1, d_model, 0);
            }
            enc.memoryBarrier();

            for (roll_sessions.items) |sess| {
                if (sess.effective_sparse_recall_k > 0) {
                    try sess.encodeLightningIndexerTopStep(enc, sess.activeRecSlice(0));
                }
                sess.counters.chunker_invocations[0] += 1;
                sess.counters.chunker_decode_invocations[0] += 1;
                sess.counters.encoder_invocations[0] += 1;
                sess.counters.enc_decode_invocations[0] += 1;
                sess.counters.cache_updates[0] += 1;
                sess.counters.recgen_bottleneck_updates += 1;
                sess.open_bottleneck_len = 0;
            }
            const top_disp = cmd.dispatch_count - d_before;
            roll_sessions.items[0].gpu_stats.top_encoder_decode_dispatches += top_disp;

            // Batched conv[0] + dec[0] prefix (R_0 rows per session)
            for (roll_sessions.items) |sess| {
                if (sess.dec_kv[0].len > 0) sess.counters.dec_kv_resets[0] += 1;
                sess.dec_kv[0].reset();
                sess.counters.converter_invocations[0] += 1;
            }
            const conv_out = BufferSlice.at(&self.arena, self.layout.roll_in);
            try lin.encodeConverter(enc, enc_out, self.weights.converter(0), conv_out, k_meta, d_model, r_0, d_0_dec);
            enc.memoryBarrier();
            for (roll_sessions.items, 0..) |sess, j| {
                const src = BufferSlice.at(&self.arena, self.layout.roll_in + @as(u64, @intCast(j * r_0 * d_0_dec)) * @sizeOf(f32));
                try self.kernels.encodeChunkConcat(enc, src, sess.activeConvSlice(0), 1, r_0, d_0_dec, 0);
            }
            enc.memoryBarrier();

            var all_swa_nonzero = true;
            for (roll_sessions.items) |sess| {
                if (sess.swa_tokens_written == 0) all_swa_nonzero = false;
            }
            try self.encodeBatchedTransformerStack(enc, self.weights.decoder(0), roll_sessions.items, conv_out, BufferSlice.at(&self.arena, self.layout.roll_out), r_0, .dec_lvl, 0, all_swa_nonzero);
            for (roll_sessions.items) |sess| {
                sess.active_dec0_chunk_idx = sess.swa_tokens_written / cfg.chunk_sizes[0];
                sess.counters.decoder_local_steps[0] += @intCast(r_0);
            }
            return;
        }

        // General L >= 2 RecGen rollover (handles BOTH synchronized and staggered rollovers!):
        try roll_max_lvls.ensureTotalCapacity(self.allocator, roll_sessions.items.len);
        var any_bottleneck_copy = false;
        for (roll_sessions.items) |sess| {
            sess.open_tokens_len = 0;
            const total_ingested: usize = @intCast(sess.counters.tokens_ingested);
            var max_lvl: usize = 0;
            for (1..num_levels) |lvl| {
                if (total_ingested % sess.cum_strides[lvl + 1] == 0) {
                    max_lvl = lvl;
                } else {
                    break;
                }
            }
            roll_max_lvls.appendAssumeCapacity(max_lvl);
            if (max_lvl >= top_lvl - 1) {
                const b_off = @as(u64, @intCast(sess.open_bottleneck_len * d_model)) * @sizeOf(f32);
                try self.kernels.encodeChunkConcat(enc, sess.activeRecSlice(top_lvl - 1), BufferSlice.at(&sess.open_bottleneck.?, b_off), 1, 1, d_model, 0);
                sess.open_bottleneck_len += 1;
                any_bottleneck_copy = true;
            }
        }
        if (any_bottleneck_copy) {
            enc.memoryBarrier();
        }

        // Group 1: Non-top rollovers (`max_lvl < top_lvl`) — batch `dec[max_lvl + 1]` single-vector step!
        var subset: std.ArrayList(*MetalSession) = .empty;
        defer subset.deinit(self.allocator);
        try subset.ensureTotalCapacity(self.allocator, roll_sessions.items.len);

        for (0..top_lvl) |m_lvl| {
            subset.clearRetainingCapacity();
            for (roll_sessions.items, roll_max_lvls.items) |sess, ml| {
                if (ml == m_lvl) subset.appendAssumeCapacity(sess);
            }
            if (subset.items.len == 0) continue;

            const adv_lvl = m_lvl + 1;
            if (subset.items.len == 1) {
                const sess = subset.items[0];
                const adv_out = BufferSlice.at(&sess.decode_arena, sess.decode_layout.step_vec);
                try sess.encodeStepLocalDecoder(enc, adv_lvl, sess.activeRecSlice(m_lvl), adv_out);
                try encodeCopyFloats(self.kernels, enc, adv_out, sess.activeRecSlice(m_lvl), 1, d_model);
            } else {
                for (subset.items, 0..) |sess, j| {
                    const dst = BufferSlice.at(&self.arena, self.layout.roll_in + @as(u64, @intCast(j * d_model)) * @sizeOf(f32));
                    try self.kernels.encodeChunkConcat(enc, sess.activeRecSlice(m_lvl), dst, 1, 1, d_model, 0);
                }
                enc.memoryBarrier();

                const roll_in = BufferSlice.at(&self.arena, self.layout.roll_in);
                const roll_out = BufferSlice.at(&self.arena, self.layout.roll_out);
                try self.encodeBatchedTransformerStack(enc, self.weights.decoder(adv_lvl), subset.items, roll_in, roll_out, 1, .dec_lvl, adv_lvl, false);

                for (subset.items, 0..) |sess, j| {
                    const src = BufferSlice.at(&self.arena, self.layout.roll_out + @as(u64, @intCast(j * d_model)) * @sizeOf(f32));
                    try self.kernels.encodeChunkConcat(enc, src, sess.activeRecSlice(m_lvl), 1, 1, d_model, 0);
                    sess.counters.decoder_local_steps[adv_lvl] += 1;
                }
                enc.memoryBarrier();
            }
        }

        // Group 2: Top-level meta-boundaries (`max_lvl == top_lvl`) — batch `topChunker` + `topEncoder`!
        subset.clearRetainingCapacity();
        for (roll_sessions.items, roll_max_lvls.items) |sess, ml| {
            if (ml == top_lvl) subset.appendAssumeCapacity(sess);
        }
        if (subset.items.len > 0) {
            const c_top = cfg.chunk_sizes[top_lvl];
            const d_before = cmd.dispatch_count;
            if (subset.items.len == 1) {
                const sess = subset.items[0];
                std.debug.assert(sess.open_bottleneck_len == c_top);
                const sess_lin = sess.decodeLinearContext();
                const agg_slice = BufferSlice.at(&sess.decode_arena, sess.decode_layout.agg);
                const chunk_norm_slice = BufferSlice.at(&sess.decode_arena, sess.decode_layout.chunk_normed);
                try encodeChunker(sess_lin, enc, self.weights.topChunker(), BufferSlice.whole(&sess.open_bottleneck.?), chunk_norm_slice, agg_slice, 1, c_top, d_model, d_model, cfg.norm_eps);
                try encodeEncoderStack(sess_lin, enc, cfg, self.weights, top_lvl, self.weights.topEncoder(), sess.decode_layout.tf, &sess.decode_arena, &sess.enc_kv[top_lvl], &sess.enc_gdn[top_lvl], agg_slice, sess.activeRecSlice(top_lvl), 1);
                if (sess.effective_sparse_recall_k > 0) {
                    try sess.encodeLightningIndexerTopStep(enc, sess.activeRecSlice(top_lvl));
                }
                sess.counters.chunker_invocations[top_lvl] += 1;
                sess.counters.chunker_decode_invocations[top_lvl] += 1;
                sess.counters.encoder_invocations[top_lvl] += 1;
                sess.counters.enc_decode_invocations[top_lvl] += 1;
                sess.counters.cache_updates[top_lvl] += 1;
                sess.counters.recgen_bottleneck_updates += 1;
                sess.gpu_stats.top_encoder_decode_dispatches += cmd.dispatch_count - d_before;
                sess.open_bottleneck_len = 0;
            } else {
                const k_meta = subset.items.len;
                const flat_elems = c_top * d_model;
                for (subset.items, 0..) |sess, j| {
                    std.debug.assert(sess.open_bottleneck_len == c_top);
                    const dst = BufferSlice.at(&self.arena, self.layout.roll_bottleneck + @as(u64, @intCast(j * flat_elems)) * @sizeOf(f32));
                    try self.kernels.encodeChunkConcat(enc, BufferSlice.whole(&sess.open_bottleneck.?), dst, 1, c_top, d_model, 0);
                }
                enc.memoryBarrier();

                const agg_slice = BufferSlice.at(&self.arena, self.layout.roll_agg);
                const chunk_norm = BufferSlice.at(&self.arena, self.layout.roll_chunk_normed);
                try encodeChunker(lin, enc, self.weights.topChunker(), BufferSlice.at(&self.arena, self.layout.roll_bottleneck), chunk_norm, agg_slice, k_meta, c_top, d_model, d_model, cfg.norm_eps);

                const enc_out = BufferSlice.at(&self.arena, self.layout.roll_out);
                try self.encodeBatchedTransformerStack(enc, self.weights.topEncoder(), subset.items, agg_slice, enc_out, 1, .enc_top, top_lvl, false);

                for (subset.items, 0..) |sess, j| {
                    const src = BufferSlice.at(&self.arena, self.layout.roll_out + @as(u64, @intCast(j * d_model)) * @sizeOf(f32));
                    try self.kernels.encodeChunkConcat(enc, src, sess.activeRecSlice(top_lvl), 1, 1, d_model, 0);
                }
                enc.memoryBarrier();

                for (subset.items) |sess| {
                    if (sess.effective_sparse_recall_k > 0) {
                        try sess.encodeLightningIndexerTopStep(enc, sess.activeRecSlice(top_lvl));
                    }
                    sess.counters.chunker_invocations[top_lvl] += 1;
                    sess.counters.chunker_decode_invocations[top_lvl] += 1;
                    sess.counters.encoder_invocations[top_lvl] += 1;
                    sess.counters.enc_decode_invocations[top_lvl] += 1;
                    sess.counters.cache_updates[top_lvl] += 1;
                    sess.counters.recgen_bottleneck_updates += 1;
                    sess.open_bottleneck_len = 0;
                }
                subset.items[0].gpu_stats.top_encoder_decode_dispatches += cmd.dispatch_count - d_before;
            }
        }

        // Group 3: Unified top-down cascade (`lvl = top_lvl` down to `0`) — batch `conv[lvl]` + `dec[lvl]` prefix (`M = k_casc * R_l`)!
        var lvl_rev: usize = num_levels;
        while (lvl_rev > 0) {
            lvl_rev -= 1;
            const lvl = lvl_rev;
            subset.clearRetainingCapacity();
            for (roll_sessions.items, roll_max_lvls.items) |sess, ml| {
                if (ml >= lvl) subset.appendAssumeCapacity(sess);
            }
            if (subset.items.len == 0) continue;

            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);

            if (subset.items.len == 1) {
                const sess = subset.items[0];
                if (sess.dec_kv[lvl].len > 0) sess.counters.dec_kv_resets[lvl] += 1;
                sess.dec_kv[lvl].reset();
                const sess_lin = sess.decodeLinearContext();
                const conv_out = sess.activeConvSlice(lvl);
                try sess_lin.encodeConverter(enc, sess.activeRecSlice(lvl), self.weights.converter(lvl), conv_out, 1, d_model, r_l, d_dec);
                enc.memoryBarrier();
                sess.counters.converter_invocations[lvl] += 1;

                const local_out_slice = BufferSlice.at(&sess.decode_arena, sess.decode_layout.local_out);
                if (lvl == 0) {
                    const chunk_idx = sess.swa_tokens_written / cfg.chunk_sizes[0];
                    sess.active_dec0_chunk_idx = chunk_idx;
                    try encodeTransformerStackAtPosWithRope(sess_lin, enc, cfg, self.weights.decoder(0), sess.decode_layout.tf, &sess.decode_arena, &sess.dec_kv[0], null, conv_out, local_out_slice, r_l, chunk_idx * cfg.chunk_sizes[0], cfg.dec_nope_mask[0], .{});
                    sess.counters.decoder_local_steps[0] += @intCast(r_l);
                } else {
                    sess.dec_gdn[lvl].reset();
                    try encodeTransformerStackWithRope(sess_lin, enc, cfg, self.weights.decoder(lvl), sess.decode_layout.tf, &sess.decode_arena, &sess.dec_kv[lvl], &sess.dec_gdn[lvl], conv_out, local_out_slice, r_l, cfg.dec_nope_mask[lvl], .{});
                    sess.counters.decoder_local_steps[lvl] += @intCast(r_l);
                    const last_vec_off = sess.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_dec)) * @sizeOf(f32);
                    try encodeCopyFloats(self.kernels, enc, BufferSlice.at(&sess.decode_arena, last_vec_off), sess.activeRecSlice(lvl - 1), 1, d_dec);
                }
            } else {
                const k_casc = subset.items.len;
                for (subset.items, 0..) |sess, j| {
                    if (sess.dec_kv[lvl].len > 0) sess.counters.dec_kv_resets[lvl] += 1;
                    sess.dec_kv[lvl].reset();
                    sess.counters.converter_invocations[lvl] += 1;
                    const dst = BufferSlice.at(&self.arena, self.layout.roll_in + @as(u64, @intCast(j * d_model)) * @sizeOf(f32));
                    try self.kernels.encodeChunkConcat(enc, sess.activeRecSlice(lvl), dst, 1, 1, d_model, 0);
                }
                enc.memoryBarrier();

                const conv_in = BufferSlice.at(&self.arena, self.layout.roll_in);
                const conv_out = BufferSlice.at(&self.arena, self.layout.roll_out);
                try lin.encodeConverter(enc, conv_in, self.weights.converter(lvl), conv_out, k_casc, d_model, r_l, d_dec);
                enc.memoryBarrier();

                for (subset.items, 0..) |sess, j| {
                    const src = BufferSlice.at(&self.arena, self.layout.roll_out + @as(u64, @intCast(j * r_l * d_dec)) * @sizeOf(f32));
                    try self.kernels.encodeChunkConcat(enc, src, sess.activeConvSlice(lvl), 1, r_l, d_dec, 0);
                }
                enc.memoryBarrier();

                var all_swa_nonzero = (lvl == 0);
                if (lvl == 0) {
                    for (subset.items) |sess| {
                        if (sess.swa_tokens_written == 0) all_swa_nonzero = false;
                    }
                }
                const dec_out = BufferSlice.at(&self.arena, self.layout.roll_in);
                try self.encodeBatchedTransformerStack(enc, self.weights.decoder(lvl), subset.items, conv_out, dec_out, r_l, .dec_lvl, lvl, all_swa_nonzero);

                if (lvl == 0) {
                    for (subset.items) |sess| {
                        sess.active_dec0_chunk_idx = sess.swa_tokens_written / cfg.chunk_sizes[0];
                        sess.counters.decoder_local_steps[0] += @intCast(r_l);
                    }
                } else {
                    for (subset.items, 0..) |sess, j| {
                        const last_off = self.layout.roll_in + @as(u64, @intCast((j * r_l + (r_l - 1)) * d_dec)) * @sizeOf(f32);
                        try self.kernels.encodeChunkConcat(enc, BufferSlice.at(&self.arena, last_off), sess.activeRecSlice(lvl - 1), 1, 1, d_dec, 0);
                        sess.counters.decoder_local_steps[lvl] += @intCast(r_l);
                    }
                    enc.memoryBarrier();
                }
            }
        }
    }

    /// Encodes one weight-sharing batched `M = c` `RecGen` decode step (`c >= 2`) into `cmd`/`enc`
    /// reading `tok_in_slot` and writing batched GPU `argmax` tokens to `tok_out_slot` (when `run_argmax`).
    fn encodeSingleBatchedStepCore(
        self: *MetalBatchedRecGenExecutor,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        sessions: []const *MetalSession,
        tok_in_slot: usize,
        tok_out_slot: usize,
        run_argmax: bool,
    ) RuntimeError!void {
        const c = sessions.len;
        const cfg = &self.weights.config;
        const d_0_dec = cfg.d0Dec();
        const lin = self.linearContext();
        const lm_head_nax_f16 = (self.weights.precision == .i8_row_f16) and (self.weights.lmHeadWeight() == .i8_row) and lin.useNaxF16(c);
        const direct_f16_head = lm_head_nax_f16 and (cfg.num_levels >= 2) and !self.weights.decoder(0).has_hint8;

        // L == 1: copy each session's previous `active_token_rec` into its `open_bottleneck` before overwriting.
        if (cfg.num_levels == 1) {
            for (sessions) |sess| {
                const b_off = @as(u64, @intCast(sess.open_bottleneck_len * d_0_dec)) * @sizeOf(f32);
                try self.kernels.encodeChunkConcat(enc, sess.activeTokenRecSlice(), BufferSlice.at(&sess.open_bottleneck.?, b_off), 1, 1, d_0_dec, 0);
                sess.open_bottleneck_len += 1;
            }
            enc.memoryBarrier();
        }

        // Step A: Batched dec_embed [c, d_0_dec] + Batched dec[1] layers (M = c weight-sharing!)
        const tok_in_slice = BufferSlice.at(&self.tok_ring_buf, @as(u64, @intCast(tok_in_slot * c)) * @sizeOf(u32));
        const tok_emb = BufferSlice.at(&self.arena, self.layout.tok_emb);
        const token_rec = BufferSlice.at(&self.arena, self.layout.token_rec);
        try self.kernels.encodeEmbedLookup(enc, tok_in_slice, self.weights.decEmbed(), tok_emb, c, cfg.vocab_size, d_0_dec);
        enc.memoryBarrier();

        try self.encodeBatchedSwaDec0(enc, sessions, tok_emb, token_rec, direct_f16_head);

        if (cfg.num_levels == 1) {
            for (sessions, 0..) |sess, b| {
                const src = BufferSlice.at(&self.arena, self.layout.token_rec + @as(u64, @intCast(b * d_0_dec)) * @sizeOf(f32));
                try self.kernels.encodeChunkConcat(enc, src, sess.activeTokenRecSlice(), 1, 1, d_0_dec, 0);
            }
            enc.memoryBarrier();
        }

        // Step B: ONE weight-sharing batched lm_head [c, V] + Batched GPU argmax [c]
        if (direct_f16_head) {
            const ik = lin.int8.?;
            const x_f16 = lin.f16_scratch.?;
            const w_lm = self.weights.lmHeadWeight().i8_row;
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, w_lm.weights, w_lm.scales, null, BufferSlice.whole(&self.logits_buf), c, cfg.vocab_size, d_0_dec);
            self.gpu_stats.int8_nax_f16_dispatches += 1;
        } else {
            try lin.encodeLinear(enc, token_rec, self.weights.lmHeadWeight(), null, BufferSlice.whole(&self.logits_buf), c, cfg.vocab_size, d_0_dec);
        }
        enc.memoryBarrier();

        if (run_argmax) {
            const tok_out_slice = BufferSlice.at(&self.tok_ring_buf, @as(u64, @intCast(tok_out_slot * c)) * @sizeOf(u32));
            try self.kernels.encodeArgmaxBatched(
                enc,
                BufferSlice.whole(&self.logits_buf),
                BufferSlice.at(&self.arena, self.layout.argmax_vals),
                BufferSlice.at(&self.arena, self.layout.argmax_idxs),
                tok_out_slice,
                c,
                cfg.vocab_size,
            );
            enc.memoryBarrier();
        }

        // Step C: Synchronized AND Staggered Chunk Rollovers (`C_1 = 4` / `C_1 * C_2 = 16`)
        try self.encodeBatchedRollovers(cmd, enc, sessions);
    }

    /// Encodes one weight-sharing batched `M = c` `RecGen` decode tick (`c >= 2`) into `cmd`/`enc`.
    /// Caller must call `finishStepPostSubmit` after the CommandBuffer finishes executing.
    pub fn encodeStep(
        self: *MetalBatchedRecGenExecutor,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        sessions: []const *MetalSession,
        tokens: []const u32,
        run_argmax: bool,
    ) RuntimeError!u32 {
        const c = sessions.len;
        std.debug.assert(c >= 2 and c <= self.max_batch and tokens.len == c);

        const tok_ring = try self.tok_ring_buf.asSliceMut(u32);
        for (sessions, tokens, 0..) |sess, tok, b| {
            sess.last_used_recall_blocks = sess.pending_recall_blocks;
            sess.last_used_recall_count = sess.pending_recall_count;
            if (sess.config.retain_encoder_for_multiturn and !sess.lower_encoders_released) {
                try sess.retained_tokens.append(sess.allocator, tok);
            }
            if (sess.effective_sparse_recall_k > 0) {
                try sess.history_tokens.append(sess.allocator, tok);
            }
            sess.open_tokens[sess.open_tokens_len] = tok;
            sess.open_tokens_len += 1;
            sess.counters.tokens_ingested += 1;
            tok_ring[b] = tok;
        }

        const before = cmd.dispatch_count;
        try self.encodeSingleBatchedStepCore(cmd, enc, sessions, 0, 1, run_argmax);
        return cmd.dispatch_count - before;
    }

    /// Finalizes a single batched tick after its CommandBuffer completes: updates GPU argmax tokens,
    /// copies FP32 logits into `sess.last_logits` for sessions requiring logits, and runs Lightning
    /// Indexer top-K selection for any sessions that crossed a meta-boundary.
    pub fn finishStepPostSubmit(
        self: *MetalBatchedRecGenExecutor,
        sessions: []const *MetalSession,
        copy_logits: []const bool,
        ran_argmax: bool,
    ) RuntimeError!void {
        const c = sessions.len;
        const v = self.weights.config.vocab_size;
        const tok_ring = try self.tok_ring_buf.asSliceConst(u32);
        const all_logits = try self.logits_buf.asSliceConst(f32);

        for (sessions, 0..) |sess, b| {
            if (ran_argmax and sess.canUseGpuArgmax()) {
                (try sess.greedy_tok_buf.asSliceMut(u32))[0] = tok_ring[c + b];
                sess.has_gpu_argmax_tok = true;
            } else {
                sess.has_gpu_argmax_tok = false;
            }
            if (copy_logits[b]) {
                @memcpy(sess.last_logits, all_logits[b * v .. (b + 1) * v]);
            }
            try sess.finishDecodeStepPostSubmit();
        }
    }

    /// Multi-step fused CommandBuffer batched greedy `RecGen` decode (`1..MAX_FUSED_STEPS` steps
    /// encoded into ONE Metal CommandBuffer across all `c >= 2` sessions!).
    /// Requires all sessions to be `.rec_gen`, `.greedy`, `!capture_pre_sample_logits`, and EOS-disabled.
    /// Snaps cleanly at any meta-boundary where a session produces pending Lightning Indexer scores.
    /// Returns the actual number of fused steps executed (`1 <= steps <= planned_steps`) and writes
    /// emitted tokens for step `s`, session `b` into `emitted_out[s * c + b]`.
    pub fn executeFusedGreedyBurst(
        self: *MetalBatchedRecGenExecutor,
        profiler: ?*Profiler,
        sessions: []const *MetalSession,
        planned_steps: usize,
        emitted_out: []u32,
    ) RuntimeError!struct { steps: usize, sample: TimingSample } {
        const c = sessions.len;
        const max_steps: usize = @min(planned_steps, MAX_FUSED_STEPS);
        std.debug.assert(c >= 2 and c <= self.max_batch and max_steps >= 1 and emitted_out.len >= max_steps * c);

        const cfg = &self.weights.config;
        const c_0 = cfg.chunk_sizes[0];
        const tok_ring = try self.tok_ring_buf.asSliceMut(u32);

        var open_pos_start = try self.allocator.alloc(usize, c);
        defer self.allocator.free(open_pos_start);

        // Seed slot 0 with each session's current next greedy token.
        for (sessions, 0..) |sess, b| {
            open_pos_start[b] = sess.open_tokens_len;
            const t_0: u32 = if (sess.has_gpu_argmax_tok) blk: {
                const g = (try sess.greedy_tok_buf.asSliceConst(u32))[0];
                if (g == photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
                break :blk g;
            } else try generation.Sampler.sample(&sess.sampler, self.allocator, sess.last_logits);
            tok_ring[b] = t_0;
        }

        var actual_steps: usize = 0;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            for (0..max_steps) |s| {
                for (sessions) |sess| {
                    sess.last_used_recall_blocks = sess.pending_recall_blocks;
                    sess.last_used_recall_count = sess.pending_recall_count;
                    sess.counters.tokens_emitted += 1;
                    sess.counters.tokens_ingested += 1;
                    sess.open_tokens_len += 1;
                }
                try self.encodeSingleBatchedStepCore(&cmd, &enc, sessions, s, s + 1, true);
                actual_steps = s + 1;

                var any_pending_scores = false;
                for (sessions) |sess| {
                    if (sess.recall_scores_pending_meta_g > 0) {
                        any_pending_scores = true;
                        break;
                    }
                }
                if (any_pending_scores) break;
            }
            enc.end();
        }

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, profiler, "scheduler_batched_nax_fused");
        const toks_done = try self.tok_ring_buf.asSliceConst(u32);

        // Validate finite argmax outputs and sync per-session host rings & next GPU token.
        for (0..actual_steps) |s| {
            for (sessions, 0..) |sess, b| {
                const tok = toks_done[s * c + b];
                if (tok == photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
                emitted_out[s * c + b] = tok;
                sess.open_tokens[open_pos_start[b]] = tok;
                open_pos_start[b] += 1;
                if (open_pos_start[b] == c_0) open_pos_start[b] = 0;
                if (sess.effective_sparse_recall_k > 0) {
                    try sess.history_tokens.append(sess.allocator, tok);
                }
                if (sess.config.retain_encoder_for_multiturn and !sess.lower_encoders_released) {
                    try sess.retained_tokens.append(sess.allocator, tok);
                }
            }
        }
        for (sessions, 0..) |sess, b| {
            const next_tok = toks_done[actual_steps * c + b];
            if (next_tok == photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
            (try sess.greedy_tok_buf.asSliceMut(u32))[0] = next_tok;
            sess.has_gpu_argmax_tok = true;
            try sess.finishDecodeStepPostSubmit();
        }

        return .{ .steps = actual_steps, .sample = sample };
    }
};
