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
const MetalChunkerSlices = photon_weights.MetalChunkerSlices;
const MetalConverterSlices = photon_weights.MetalConverterSlices;
const MetalStackSlices = photon_weights.MetalStackSlices;
const MetalMoeLayerWeights = photon_weights.MetalMoeLayerWeights;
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
    moe_topk_ids: u64 = 0,
    moe_topk_weights: u64 = 0,
    moe_hidden: u64 = 0,
    moe_expert_offsets: u64 = 0,
    moe_bucket_slots: u64 = 0,
    moe_expert_out: u64 = 0,
    moe_shared_gate: u64 = 0,
    moe_shared_up: u64 = 0,
    moe_shared_out: u64 = 0,

    fn reserve(planner: *ArenaPlanner, cfg: *const PhotonConfig, max_seq: usize) RuntimeError!TransformerScratchLayout {
        return reserveWithMoESeq(planner, cfg, max_seq, max_seq);
    }

    fn reserveWithMoESeq(planner: *ArenaPlanner, cfg: *const PhotonConfig, max_seq: usize, max_moe_seq_in: usize) RuntimeError!TransformerScratchLayout {
        const seq = @max(max_seq, 1);
        const moe_seq = @max(max_moe_seq_in, 1);
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        var layout = TransformerScratchLayout{
            .normed = try planner.reserveFloats(seq * d),
            .q = try planner.reserveFloats(seq * q_dim),
            .k = try planner.reserveFloats(seq * kv_dim),
            .v = try planner.reserveFloats(seq * kv_dim),
            .attn_ctx = try planner.reserveFloats(seq * q_dim),
            .sub_out = try planner.reserveFloats(seq * d),
            .mid = try planner.reserveFloats(seq * d),
            .ffn_gate = try planner.reserveFloats(seq * ff),
            .ffn_up = try planner.reserveFloats(seq * ff),
            .h_a = try planner.reserveFloats(seq * d),
            .h_b = try planner.reserveFloats(seq * d),
        };
        if (cfg.moe_num_experts > 0) {
            const n_exp: usize = @intCast(cfg.moe_num_experts);
            const top_k: usize = @intCast(cfg.moe_top_k);
            const d_exp: usize = @intCast(cfg.moe_intermediate_size);
            layout.moe_topk_ids = try planner.reserveFloats(moe_seq * top_k);
            layout.moe_topk_weights = try planner.reserveFloats(moe_seq * top_k);
            layout.moe_hidden = try planner.reserveFloats(moe_seq * top_k * d_exp);
            layout.moe_expert_offsets = try planner.reserveFloats(n_exp + 1);
            layout.moe_bucket_slots = try planner.reserveFloats(moe_seq * top_k);
            layout.moe_expert_out = try planner.reserveFloats(moe_seq * top_k * d);
            if (cfg.moe_num_shared_experts > 0) {
                layout.moe_shared_gate = try planner.reserveFloats(moe_seq * d_exp);
                layout.moe_shared_up = try planner.reserveFloats(moe_seq * d_exp);
                layout.moe_shared_out = try planner.reserveFloats(moe_seq * d);
            }
        }
        return layout;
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
    open_state_logical_bytes_released: u64 = 0,
    open_state_allocated_bytes_released: u64 = 0,
    tracked_allocated_before: u64 = 0,
    tracked_allocated_after: u64 = 0,
    driver_allocated_before: u64 = 0,
    driver_allocated_after: u64 = 0,

    pub fn totalAllocatedBytesReleased(self: MetalSessionReleaseReport) u64 {
        return self.kv_allocated_bytes_released + self.open_state_allocated_bytes_released;
    }

    pub fn totalLogicalBytesReleased(self: MetalSessionReleaseReport) u64 {
        return self.kv_logical_bytes_released + self.open_state_logical_bytes_released;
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

const IngestPhase = enum {
    prefill,
    decode,
};

const LinearContext = struct {
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib = null,
    precision: WeightPrecision = .f32,
    f16_scratch: ?BufferSlice = null,
    gpu_stats: ?*MetalGpuStats = null,

    fn useNaxF16(self: LinearContext, m: usize) bool {
        if (self.precision != .i8_row_f16) return false;
        if (m < Int8KernelLib.nax_min_m) return false;
        if (self.f16_scratch == null) return false;
        const ik = self.int8 orelse return false;
        return ik.hasNaxF16();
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
                } else if (m <= 4) {
                    try ik.encodeMatvecPerRowSmallM(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_matmul_dispatches += 1;
                } else if (self.useNaxF16(m)) {
                    const x_f16 = self.f16_scratch.?;
                    try ik.encodeCastF32ToF16(enc, x, x_f16, m * k);
                    enc.memoryBarrier();
                    try ik.encodeMatmulNaxPerRowF16(enc, x_f16, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 1;
                } else if (m >= Int8KernelLib.nax_min_m and ik.hasNax()) {
                    try ik.encodeMatmulNaxPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_nax_f32_dispatches += 1;
                } else {
                    try ik.encodeMatmulPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    if (self.gpu_stats) |gs| gs.int8_matmul_dispatches += 1;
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
            .i8_row => {
                const expanded = std.math.mul(usize, prefix_len, d_out) catch return error.ShapeOverflow;
                try self.encodeLinear(enc, latents, conv.weight, conv.bias, out, num_chunks, expanded, d_in);
            },
        }
    }
};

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

fn encodeMoeFfn(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    moe: MetalMoeLayerWeights,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    normed: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
) RuntimeError!void {
    if (seq_len == 0) return;
    const kernels = lin.kernels;
    const d = cfg.d_model;
    const n_exp: usize = @intCast(cfg.moe_num_experts);
    const top_k: usize = @intCast(cfg.moe_top_k);
    const d_exp: usize = @intCast(cfg.moe_intermediate_size);

    const topk_ids = BufferSlice.at(scratch_buf, scratch_layout.moe_topk_ids);
    const topk_weights = BufferSlice.at(scratch_buf, scratch_layout.moe_topk_weights);
    const moe_hidden = BufferSlice.at(scratch_buf, scratch_layout.moe_hidden);

    // 1. Router logits -> softmax -> deterministic top-k (+ optional renorm), zero CPU/GPU sync!
    try kernels.encodeMoeRouterTopK(enc, normed, moe.router, topk_ids, topk_weights, seq_len, d, n_exp, top_k, cfg.moe_norm_topk_prob);
    enc.memoryBarrier();

    // 2. Routed experts SwiGLU + weighted accumulation
    switch (moe.routed_w_gate) {
        .f32 => {
            try kernels.encodeMoeRoutedGateUpSiluF32(
                enc,
                normed,
                topk_ids,
                moe.routed_w_gate.f32,
                moe.routed_w_up.f32,
                moe_hidden,
                seq_len,
                d,
                d_exp,
                n_exp,
                top_k,
            );
            enc.memoryBarrier();
            try kernels.encodeMoeRoutedDownAccumF32(
                enc,
                moe_hidden,
                topk_ids,
                topk_weights,
                moe.routed_w_down.f32,
                out,
                seq_len,
                d,
                d_exp,
                n_exp,
                top_k,
                false,
            );
            enc.memoryBarrier();
        },
        .i8_row => {
            if (seq_len <= 4) {
                try kernels.encodeMoeRoutedGateUpSiluI8(
                    enc,
                    normed,
                    topk_ids,
                    moe.routed_w_gate.i8_row.weights,
                    moe.routed_w_gate.i8_row.scales,
                    moe.routed_w_up.i8_row.weights,
                    moe.routed_w_up.i8_row.scales,
                    moe_hidden,
                    seq_len,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();
                try kernels.encodeMoeRoutedDownAccumI8(
                    enc,
                    moe_hidden,
                    topk_ids,
                    topk_weights,
                    moe.routed_w_down.i8_row.weights,
                    moe.routed_w_down.i8_row.scales,
                    out,
                    seq_len,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                    false,
                );
                enc.memoryBarrier();
                if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 2;
            } else {
                const expert_offsets = BufferSlice.at(scratch_buf, scratch_layout.moe_expert_offsets);
                const bucket_slots = BufferSlice.at(scratch_buf, scratch_layout.moe_bucket_slots);
                const expert_out = BufferSlice.at(scratch_buf, scratch_layout.moe_expert_out);
                try kernels.encodeMoeBuildExpertBuckets(enc, topk_ids, expert_offsets, bucket_slots, seq_len, n_exp, top_k);
                enc.memoryBarrier();
                try kernels.encodeMoeBucketGateUpSiluI8(
                    enc,
                    normed,
                    expert_offsets,
                    bucket_slots,
                    moe.routed_w_gate.i8_row.weights,
                    moe.routed_w_gate.i8_row.scales,
                    moe.routed_w_up.i8_row.weights,
                    moe.routed_w_up.i8_row.scales,
                    moe_hidden,
                    seq_len,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();
                try kernels.encodeMoeBucketDownI8(
                    enc,
                    moe_hidden,
                    expert_offsets,
                    bucket_slots,
                    moe.routed_w_down.i8_row.weights,
                    moe.routed_w_down.i8_row.scales,
                    expert_out,
                    seq_len,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();
                try kernels.encodeMoeWeightedReduce(enc, expert_out, topk_weights, out, seq_len, d, top_k, false);
                enc.memoryBarrier();
                if (lin.gpu_stats) |gs| gs.int8_matmul_dispatches += 2;
            }
        },
    }

    // 3. Always-active shared expert(s) SwiGLU (uses M5 NAX W8A16 automatically in prefill via lin.encodeLinear!)
    if (moe.shared_w_gate.len > 0) {
        const shared_gate = BufferSlice.at(scratch_buf, scratch_layout.moe_shared_gate);
        const shared_up = BufferSlice.at(scratch_buf, scratch_layout.moe_shared_up);
        const shared_out = BufferSlice.at(scratch_buf, scratch_layout.moe_shared_out);
        for (0..moe.shared_w_gate.len) |s| {
            try lin.encodeLinear(enc, normed, moe.sharedGate(s), null, shared_gate, seq_len, d_exp, d);
            try lin.encodeLinear(enc, normed, moe.sharedUp(s), null, shared_up, seq_len, d_exp, d);
            enc.memoryBarrier();
            try kernels.encodeSiluMul(enc, shared_gate, shared_up, shared_gate, seq_len * d_exp);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, shared_gate, moe.sharedDown(s), null, shared_out, seq_len, d, d_exp);
            enc.memoryBarrier();
            try kernels.encodeResidualAdd(enc, out, shared_out, out, seq_len * d);
            enc.memoryBarrier();
        }
    }
}

fn encodeTransformerLayerMoE(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    weights: MetalTransformerLayerWeights,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    pos_offset: usize,
    cache_offset: usize,
) RuntimeError!void {
    if (seq_len == 0) return;
    const kernels = lin.kernels;
    const scratch = scratch_layout.layerScratch(scratch_buf);
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const kv_len = std.math.add(usize, cache_offset, seq_len) catch return error.InvalidTransferRange;
    if (kv_len > kv_cache.max_seq) return error.InvalidTransferRange;

    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
    try lin.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
    try lin.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
    try kernels.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
    enc.memoryBarrier();

    if (kv_cache.precision == .i8) {
        const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
        const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
        try kernels.encodeKvCacheAppendI8(enc, scratch.k, scratch.v, kv_cache.k_cache, kv_cache.v_cache, ks, vs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache_offset, kv_cache.max_seq);
        enc.memoryBarrier();
        try kernels.encodeCausalSdpaKvI8(enc, scratch.q, kv_cache.k_cache, kv_cache.v_cache, ks, vs, scratch.attn_ctx, seq_len, kv_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cache_offset);
        enc.memoryBarrier();
    } else {
        try kernels.encodeKvCacheAppend(enc, scratch.k, scratch.v, kv_cache.k_cache, kv_cache.v_cache, seq_len, cfg.n_kv_heads, cfg.head_dim, cache_offset, kv_cache.max_seq);
        enc.memoryBarrier();
        try kernels.encodeCausalSdpa(enc, scratch.q, kv_cache.k_cache, kv_cache.v_cache, scratch.attn_ctx, seq_len, kv_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cache_offset);
        enc.memoryBarrier();
    }

    try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try encodeMoeFfn(lin, enc, cfg, weights.moe.?, scratch_layout, scratch_buf, scratch.normed, scratch.sub_out, seq_len);

    try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
    enc.memoryBarrier();
}

fn encodeTransformerLayerSharedKvMoE(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    weights: MetalTransformerLayerWeights,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    rope_pos_offset: usize,
    cache_offset: usize,
) RuntimeError!void {
    const kernels = lin.kernels;
    const scratch = scratch_layout.layerScratch(scratch_buf);
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_len = cache_offset + seq_len;

    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, rope_pos_offset, cfg.rope_theta);
    enc.memoryBarrier();

    if (kv_cache.precision == .i8) {
        const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
        const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
        try kernels.encodeCausalSdpaKvI8(enc, scratch.q, kv_cache.k_cache, kv_cache.v_cache, ks, vs, scratch.attn_ctx, seq_len, kv_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cache_offset);
    } else {
        try kernels.encodeCausalSdpa(enc, scratch.q, kv_cache.k_cache, kv_cache.v_cache, scratch.attn_ctx, seq_len, kv_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cache_offset);
    }
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try encodeMoeFfn(lin, enc, cfg, weights.moe.?, scratch_layout, scratch_buf, scratch.normed, scratch.sub_out, seq_len);

    try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
    enc.memoryBarrier();
}

fn encodeTransformerLayerQuantized(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    kv_cache: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    pos_offset: usize,
    cache_offset: usize,
) RuntimeError!void {
    if (seq_len == 0) return;
    const kernels = lin.kernels;
    const ik = lin.int8 orelse return error.LibraryLoadFailed;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const kv_len = std.math.add(usize, cache_offset, seq_len) catch return error.InvalidTransferRange;
    if (kv_len > kv_cache.max_seq) return error.InvalidTransferRange;

    const use_nax_f16 = lin.useNaxF16(seq_len);

    // 1. Attention RMSNorm
    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    // 2-4. Q, K, V linear projections (shared input cast once for W8A16 NAX; parallel under concurrent encoder)
    if (use_nax_f16) {
        const x_f16 = lin.f16_scratch.?;
        try ik.encodeCastF32ToF16(enc, scratch.normed, x_f16, seq_len * cfg.d_model);
        enc.memoryBarrier();
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_q.i8_row.weights, weights.w_q.i8_row.scales, null, scratch.q, seq_len, q_dim, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_k.i8_row.weights, weights.w_k.i8_row.scales, null, scratch.k, seq_len, kv_dim, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_v.i8_row.weights, weights.w_v.i8_row.scales, null, scratch.v, seq_len, kv_dim, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 3;
    } else {
        try lin.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
    }
    enc.memoryBarrier();

    // 5-6. In-place RoPE on Q and K
    try kernels.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
    try kernels.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
    enc.memoryBarrier();

    // 7-8. GPU-side KV cache append + Causal multi-head / GQA SDPA
    if (kv_cache.precision == .i8) {
        const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
        const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
        try kernels.encodeKvCacheAppendI8(
            enc,
            scratch.k,
            scratch.v,
            kv_cache.k_cache,
            kv_cache.v_cache,
            ks,
            vs,
            seq_len,
            cfg.n_kv_heads,
            cfg.head_dim,
            cache_offset,
            kv_cache.max_seq,
        );
        enc.memoryBarrier();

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
        enc.memoryBarrier();
    } else {
        try kernels.encodeKvCacheAppend(
            enc,
            scratch.k,
            scratch.v,
            kv_cache.k_cache,
            kv_cache.v_cache,
            seq_len,
            cfg.n_kv_heads,
            cfg.head_dim,
            cache_offset,
            kv_cache.max_seq,
        );
        enc.memoryBarrier();

        // 8. Causal multi-head / GQA SDPA (`q_pos_offset = cache_offset` so RoPE `pos_offset` may differ for chunk-k prefixes)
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
        enc.memoryBarrier();
    }

    // 9. Output projection W_o
    try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
    enc.memoryBarrier();

    // 10. Attention residual add: mid = input + sub_out
    try kernels.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
    enc.memoryBarrier();

    // 11. FFN RMSNorm
    try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    // 12-13. SwiGLU Gate and Up projections (shared input cast once for W8A16 NAX; parallel under concurrent encoder)
    if (use_nax_f16) {
        const x_f16 = lin.f16_scratch.?;
        try ik.encodeCastF32ToF16(enc, scratch.normed, x_f16, seq_len * cfg.d_model);
        enc.memoryBarrier();
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_gate.i8_row.weights, weights.w_gate.i8_row.scales, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_up.i8_row.weights, weights.w_up.i8_row.scales, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 2;
    } else {
        try lin.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
    }
    enc.memoryBarrier();

    // 14. SwiGLU gating: ffn_gate = silu(ffn_gate) * ffn_up
    try kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
    enc.memoryBarrier();

    // 15. Down projection W_down
    try lin.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
    enc.memoryBarrier();

    // 16. FFN residual add: out = mid + sub_out
    try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
    enc.memoryBarrier();
}

fn encodeTransformerStack(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: *MetalKvCache,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
) RuntimeError!void {
    return encodeTransformerStackAtPos(
        lin,
        enc,
        cfg,
        stack,
        scratch_layout,
        scratch_buf,
        kv_cache,
        input,
        out,
        seq_len,
        kv_cache.len,
    );
}

fn encodeTransformerStackAtPos(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: *MetalKvCache,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    rope_pos_offset: usize,
) RuntimeError!void {
    if (seq_len == 0) return;
    const cache_offset = kv_cache.len;
    const new_len = std.math.add(usize, cache_offset, seq_len) catch return error.KvCacheOverflow;
    if (new_len > kv_cache.capacity) return error.KvCacheOverflow;

    const layer_cfg = TransformerLayerConfig{
        .d_model = cfg.d_model,
        .d_ff = cfg.d_ff,
        .n_heads = cfg.n_heads,
        .n_kv_heads = cfg.n_kv_heads,
        .head_dim = cfg.head_dim,
        .norm_eps = cfg.norm_eps,
        .rope_theta = cfg.rope_theta,
    };
    const scratch = scratch_layout.layerScratch(scratch_buf);
    const h_a = scratch_layout.hA(scratch_buf);
    const h_b = scratch_layout.hB(scratch_buf);

    for (0..cfg.n_layers) |layer_idx| {
        const layer_in = if (layer_idx == 0)
            input
        else if (layer_idx % 2 == 1)
            h_a
        else
            h_b;
        const layer_out = if (layer_idx % 2 == 0) h_a else h_b;
        const kv_bufs = try kv_cache.layerBuffers(layer_idx);
        if (stack.layers[layer_idx].moe != null) {
            try encodeTransformerLayerMoE(
                lin,
                enc,
                cfg,
                stack.layerWeights(layer_idx),
                scratch_layout,
                scratch_buf,
                kv_bufs,
                layer_in,
                layer_out,
                seq_len,
                rope_pos_offset,
                cache_offset,
            );
        } else if (stack.precision == .f32) {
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
        } else {
            try encodeTransformerLayerQuantized(
                lin,
                enc,
                layer_cfg,
                stack.layerWeights(layer_idx),
                scratch,
                kv_bufs,
                layer_in,
                layer_out,
                seq_len,
                rope_pos_offset,
                cache_offset,
            );
        }
    }

    const last_h = if (cfg.n_layers % 2 == 1) h_a else h_b;
    try lin.kernels.encodeRmsNorm(enc, last_h, stack.finalNorm(), out, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();
    kv_cache.len = new_len;
}

fn encodeTransformerLayerSharedKvQuantized(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    kv_cache: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    rope_pos_offset: usize,
    cache_offset: usize,
) RuntimeError!void {
    const kernels = lin.kernels;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_len = cache_offset + seq_len;

    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, rope_pos_offset, cfg.rope_theta);
    enc.memoryBarrier();

    if (kv_cache.precision == .i8) {
        const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
        const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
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

    try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    const ik = lin.int8.?;
    const use_nax_f16 = lin.precision == .i8_row_f16 and seq_len >= 8 and ik.hasNaxF16();
    if (use_nax_f16) {
        const x_f16 = lin.f16_scratch.?;
        try ik.encodeCastF32ToF16(enc, scratch.normed, x_f16, seq_len * cfg.d_model);
        enc.memoryBarrier();
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_gate.i8_row.weights, weights.w_gate.i8_row.scales, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_up.i8_row.weights, weights.w_up.i8_row.scales, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 2;
    } else {
        try lin.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
    }
    enc.memoryBarrier();

    try kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
    enc.memoryBarrier();
}

/// Encodes encoder stack at level `lvl`, running LPT Recursion-1 shared-KV looping on GPU
/// when `lvl == cfg.num_levels - 1 and cfg.top_encoder_loops > 1` (ADR-0004).
/// Requires `input` and `out` not to alias. Never appends extra KV entries beyond loop 0.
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
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
) RuntimeError!void {
    return encodeEncoderStackWithAvgProbs(
        lin,
        enc,
        cfg,
        weights,
        lvl,
        stack,
        scratch_layout,
        scratch_buf,
        kv_cache,
        input,
        out,
        seq_len,
        null,
    );
}

fn encodeEncoderStackWithAvgProbs(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    weights: *const MetalPhotonWeights,
    lvl: usize,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    kv_cache: *MetalKvCache,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    last_avg_probs_out: ?BufferSlice,
) RuntimeError!void {
    if (seq_len == 0) return;
    const old_len = kv_cache.len;
    const scratch = scratch_layout.layerScratch(scratch_buf);

    if (lvl != cfg.num_levels - 1 or cfg.top_encoder_loops <= 1) {
        try encodeTransformerStack(lin, enc, cfg, stack, scratch_layout, scratch_buf, kv_cache, input, out, seq_len);
        if (last_avg_probs_out) |avg_out| {
            const last_kv = try kv_cache.layerBuffers(cfg.n_layers - 1);
            if (last_kv.precision == .i8) {
                const ks = last_kv.k_scales orelse return error.InvalidTransferRange;
                try lin.kernels.encodeAttnHeadAvgProbsKvI8(
                    enc,
                    scratch.q,
                    last_kv.k_cache,
                    ks,
                    avg_out,
                    seq_len,
                    kv_cache.len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    old_len,
                );
            } else {
                try lin.kernels.encodeAttnHeadAvgProbs(
                    enc,
                    scratch.q,
                    last_kv.k_cache,
                    avg_out,
                    seq_len,
                    kv_cache.len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    old_len,
                );
            }
            enc.memoryBarrier();
        }
        return;
    }

    std.debug.assert(input.buffer != out.buffer or input.offset != out.offset);

    // Loop r = 0: full stack writing KV^(L) at [old_len .. old_len + seq_len) -> h_1 in `out`.
    try encodeTransformerStack(lin, enc, cfg, stack, scratch_layout, scratch_buf, kv_cache, input, out, seq_len);

    const in_alpha = weights.topEncLoopInAlpha().?;
    const out_alpha = weights.topEncLoopOutAlpha().?;

    const layer_cfg = TransformerLayerConfig{
        .d_model = cfg.d_model,
        .d_ff = cfg.d_ff,
        .n_heads = cfg.n_heads,
        .n_kv_heads = cfg.n_kv_heads,
        .head_dim = cfg.head_dim,
        .norm_eps = cfg.norm_eps,
        .rope_theta = cfg.rope_theta,
    };
    const h_a = scratch_layout.hA(scratch_buf);
    const h_b = scratch_layout.hB(scratch_buf);
    const elems = seq_len * cfg.d_model;
    const loops: usize = cfg.top_encoder_loops;

    // Loops r = 1 .. R - 1: read-only shared-KV passes (`kv_cache.len` stays `old_len + seq_len`).
    for (1..loops) |loop_idx| {
        try lin.kernels.encodeLoopMixIn(enc, input, out, in_alpha, h_b, elems);
        enc.memoryBarrier();

        for (0..cfg.n_layers) |layer_idx| {
            const layer_in = if (layer_idx == 0)
                h_b
            else if (layer_idx % 2 == 1)
                h_a
            else
                h_b;
            const layer_out = if (layer_idx % 2 == 0) h_a else h_b;
            const kv_bufs = try kv_cache.layerBuffers(layer_idx);
            if (stack.layers[layer_idx].moe != null) {
                try encodeTransformerLayerSharedKvMoE(
                    lin,
                    enc,
                    cfg,
                    stack.layerWeights(layer_idx),
                    scratch_layout,
                    scratch_buf,
                    kv_bufs,
                    layer_in,
                    layer_out,
                    seq_len,
                    old_len,
                    old_len,
                );
            } else if (stack.precision == .f32) {
                try lin.kernels.encodeTransformerLayerSharedKv(
                    enc,
                    layer_cfg,
                    stack.layerBuffers(layer_idx),
                    scratch,
                    kv_bufs,
                    layer_in,
                    layer_out,
                    seq_len,
                    old_len,
                    old_len,
                );
            } else {
                try encodeTransformerLayerSharedKvQuantized(
                    lin,
                    enc,
                    layer_cfg,
                    stack.layerWeights(layer_idx),
                    scratch,
                    kv_bufs,
                    layer_in,
                    layer_out,
                    seq_len,
                    old_len,
                    old_len,
                );
            }
        }

        if (loop_idx + 1 == loops) {
            if (last_avg_probs_out) |avg_out| {
                const last_kv = try kv_cache.layerBuffers(cfg.n_layers - 1);
                if (last_kv.precision == .i8) {
                    const ks = last_kv.k_scales orelse return error.InvalidTransferRange;
                    try lin.kernels.encodeAttnHeadAvgProbsKvI8(
                        enc,
                        scratch.q,
                        last_kv.k_cache,
                        ks,
                        avg_out,
                        seq_len,
                        kv_cache.len,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        old_len,
                    );
                } else {
                    try lin.kernels.encodeAttnHeadAvgProbs(
                        enc,
                        scratch.q,
                        last_kv.k_cache,
                        avg_out,
                        seq_len,
                        kv_cache.len,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        old_len,
                    );
                }
                enc.memoryBarrier();
            }
        }

        const last_h = if (cfg.n_layers % 2 == 1) h_a else h_b;
        try lin.kernels.encodeRmsNorm(enc, last_h, stack.finalNorm(), scratch.sub_out, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        try lin.kernels.encodeLoopGateOut(enc, out, scratch.sub_out, out_alpha, out, elems);
        enc.memoryBarrier();
    }
}

/// Materializes `num_blocks` independent `block_len`-token fine blocks through `dec[1]` using
/// block-local causal self-attention and exact original global RoPE positions `block_rope_starts[bi] + b`
/// into `recall_kv` (`[n_layers, num_blocks * block_len, n_kv_heads, head_dim]`, ADR-0006).
fn encodeMaterializeRecallBlocks(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: *const PhotonConfig,
    stack: MetalStackSlices,
    scratch_layout: TransformerScratchLayout,
    scratch_buf: *const Buffer,
    tok_embs: BufferSlice,
    block_rope_starts: BufferSlice,
    num_blocks: usize,
    block_len: usize,
    recall_kv: *MetalKvCache,
) RuntimeError!void {
    const total_rows = num_blocks * block_len;
    if (total_rows == 0) {
        recall_kv.len = 0;
        return;
    }
    if (total_rows > recall_kv.capacity) return error.KvCacheOverflow;

    const kernels = lin.kernels;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const scratch = scratch_layout.layerScratch(scratch_buf);
    const h_a = scratch_layout.hA(scratch_buf);
    const h_b = scratch_layout.hB(scratch_buf);

    for (0..cfg.n_layers) |layer_idx| {
        const lw = stack.layerWeights(layer_idx);
        const layer_in = if (layer_idx == 0)
            tok_embs
        else if (layer_idx % 2 == 1)
            h_a
        else
            h_b;
        const layer_out = if (layer_idx % 2 == 0) h_a else h_b;
        const is_last = (layer_idx + 1 == cfg.n_layers);

        try kernels.encodeRmsNorm(enc, layer_in, lw.attn_norm, scratch.normed, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();

        if (!is_last) {
            try lin.encodeLinear(enc, scratch.normed, lw.w_q, null, scratch.q, total_rows, q_dim, d);
        }
        try lin.encodeLinear(enc, scratch.normed, lw.w_k, null, scratch.k, total_rows, kv_dim, d);
        try lin.encodeLinear(enc, scratch.normed, lw.w_v, null, scratch.v, total_rows, kv_dim, d);
        enc.memoryBarrier();

        if (!is_last) {
            try kernels.encodeRopeBlocksIndexedInPlace(
                enc,
                scratch.q,
                block_rope_starts,
                num_blocks,
                block_len,
                cfg.n_heads,
                cfg.head_dim,
                cfg.rope_theta,
            );
        }
        try kernels.encodeRopeBlocksIndexedInPlace(
            enc,
            scratch.k,
            block_rope_starts,
            num_blocks,
            block_len,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rope_theta,
        );
        enc.memoryBarrier();

        const rkv_bufs = try recall_kv.layerBuffers(layer_idx);
        try kernels.encodeKvCacheAppend(
            enc,
            scratch.k,
            scratch.v,
            rkv_bufs.k_cache,
            rkv_bufs.v_cache,
            total_rows,
            cfg.n_kv_heads,
            cfg.head_dim,
            0,
            rkv_bufs.max_seq,
        );
        enc.memoryBarrier();

        if (is_last) continue;

        try kernels.encodeCausalSdpaChunkedPrefix(
            enc,
            scratch.q,
            scratch.k,
            scratch.v,
            scratch.attn_ctx,
            num_blocks,
            block_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
        enc.memoryBarrier();

        try lin.encodeLinear(enc, scratch.attn_ctx, lw.w_o, null, scratch.sub_out, total_rows, d, q_dim);
        enc.memoryBarrier();
        try kernels.encodeResidualAdd(enc, layer_in, scratch.sub_out, scratch.mid, total_rows * d);
        enc.memoryBarrier();

        try kernels.encodeRmsNorm(enc, scratch.mid, lw.ffn_norm, scratch.normed, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, scratch.normed, lw.w_gate, null, scratch.ffn_gate, total_rows, cfg.d_ff, d);
        try lin.encodeLinear(enc, scratch.normed, lw.w_up, null, scratch.ffn_up, total_rows, cfg.d_ff, d);
        enc.memoryBarrier();
        try kernels.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, total_rows * cfg.d_ff);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, scratch.ffn_gate, lw.w_down, null, scratch.sub_out, total_rows, d, cfg.d_ff);
        enc.memoryBarrier();
        try kernels.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, layer_out, total_rows * d);
        enc.memoryBarrier();
    }

    recall_kv.len = total_rows;
}

fn encodeTransformerLayerSwaRecallQuantized(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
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
    if (recall_len == 0 or recall_kv == null) {
        return encodeTransformerLayerSwaQuantized(
            lin,
            enc,
            cfg,
            weights,
            scratch,
            pref_kv,
            ring_kv,
            input,
            out,
            seq_len,
            prefix_len,
            chunk_size,
            swa_window,
            tok_pos,
        );
    }
    const rkv = recall_kv.?;
    const kernels = lin.kernels;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ring_cap = ring_kv.max_seq;

    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
    try lin.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
    try lin.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
    try kernels.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
    enc.memoryBarrier();

    try kernels.encodeKvRingAppend(enc, scratch.k, scratch.v, ring_kv.k_cache, ring_kv.v_cache, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos, ring_cap);
    enc.memoryBarrier();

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
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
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

fn encodeTransformerLayerSwaQuantized(
    lin: LinearContext,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    pref_kv: KvCacheBuffers,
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
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ring_cap = ring_kv.max_seq;

    try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
    try lin.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
    try lin.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
    try kernels.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
    enc.memoryBarrier();

    try kernels.encodeKvRingAppend(enc, scratch.k, scratch.v, ring_kv.k_cache, ring_kv.v_cache, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos, ring_cap);
    enc.memoryBarrier();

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
    enc.memoryBarrier();

    try lin.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
    enc.memoryBarrier();

    try kernels.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
    enc.memoryBarrier();

    try kernels.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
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
        };
    }
};

/// Encodes batched `N`-layer split-region SWA `dec[1]` stack over `num_chunks` prefixes + `num_tokens` tokens
/// inside ONE active `ComputeEncoder` (supports `.f32`, `.i8_row`, `.i8_row_f16` M5 NAX).
/// Optionally captures the last chunk's prefix KV into `capture_pref_kv` and the tail `min(num_tokens, W+1)`
/// token KVs into `capture_swa_kv` (at ring slots `p % (W + 1)`).
const MetalPrefillRecallCtx = struct {
    recall_kv: *const MetalKvCache,
    meta_sel_counts: BufferSlice,
    meta_sel_blocks: BufferSlice,
    meta_stride: usize,
    max_k: usize,
};

fn encodeSwaDecoderStackBatched(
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
) RuntimeError!void {
    return encodeSwaDecoderStackBatchedWithRecall(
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
        out_prefix0_last,
        out_tokens,
        capture_pref_kv,
        capture_swa_kv,
        null,
    );
}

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
    recall_ctx: ?MetalPrefillRecallCtx,
) RuntimeError!void {
    const kernels = lin.kernels;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const swa_window: usize = cfg.local_swa_window;
    const ring_cap = if (capture_swa_kv) |skv| skv.capacity else swa_window + 1;
    const total_pref_rows = num_chunks * r_1;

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

    for (0..cfg.n_layers) |layer_idx| {
        const lw = stack.layerWeights(layer_idx);
        const pref_in = if (layer_idx == 0) prefixes_in else if (layer_idx % 2 == 1) h_pref_a else h_pref_b;
        const pref_out = if (layer_idx % 2 == 0) h_pref_a else h_pref_b;
        const tok_in = if (layer_idx == 0) tokens_in else if (layer_idx % 2 == 1) h_tok_a else h_tok_b;
        const tok_out = if (layer_idx % 2 == 0) h_tok_a else h_tok_b;

        // 1. Prefix Q, K, V + RoPE (pos = k * C_1 + r)
        try kernels.encodeRmsNorm(enc, pref_in, lw.attn_norm, normed, total_pref_rows, d, cfg.norm_eps);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, normed, lw.w_q, null, q_pref, total_pref_rows, q_dim, d);
        try lin.encodeLinear(enc, normed, lw.w_k, null, k_pref, total_pref_rows, kv_dim, d);
        try lin.encodeLinear(enc, normed, lw.w_v, null, v_pref, total_pref_rows, kv_dim, d);
        enc.memoryBarrier();

        try kernels.encodeRopeChunkedPrefixInPlace(enc, q_pref, num_chunks, r_1, c_1, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
        try kernels.encodeRopeChunkedPrefixInPlace(enc, k_pref, num_chunks, r_1, c_1, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
        enc.memoryBarrier();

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

        // 2. Prefix causal self-attention + W_o + residual + FFN
        try kernels.encodeCausalSdpaChunkedPrefix(enc, q_pref, k_pref, v_pref, attn_ctx, num_chunks, r_1, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, attn_ctx, lw.w_o, null, sub_out, total_pref_rows, d, q_dim);
        enc.memoryBarrier();
        try kernels.encodeResidualAdd(enc, pref_in, sub_out, mid, total_pref_rows * d);
        enc.memoryBarrier();

        try kernels.encodeRmsNorm(enc, mid, lw.ffn_norm, normed, total_pref_rows, d, cfg.norm_eps);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, normed, lw.w_gate, null, ffn_gate, total_pref_rows, cfg.d_ff, d);
        try lin.encodeLinear(enc, normed, lw.w_up, null, ffn_up, total_pref_rows, cfg.d_ff, d);
        enc.memoryBarrier();
        try kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, total_pref_rows * cfg.d_ff);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, ffn_gate, lw.w_down, null, sub_out, total_pref_rows, d, cfg.d_ff);
        enc.memoryBarrier();
        try kernels.encodeResidualAdd(enc, mid, sub_out, pref_out, total_pref_rows * d);
        enc.memoryBarrier();

        // 3. Token Q, K, V + RoPE (pos = p + R_1) + split-region SWA over [k_pref, k_tok] + W_o + FFN
        if (num_tokens > 0) {
            try kernels.encodeRmsNorm(enc, tok_in, lw.attn_norm, normed, num_tokens, d, cfg.norm_eps);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, normed, lw.w_q, null, q_tok, num_tokens, q_dim, d);
            try lin.encodeLinear(enc, normed, lw.w_k, null, k_tok, num_tokens, kv_dim, d);
            try lin.encodeLinear(enc, normed, lw.w_v, null, v_tok, num_tokens, kv_dim, d);
            enc.memoryBarrier();

            try kernels.encodeRopeInPlace(enc, q_tok, num_tokens, cfg.n_heads, cfg.head_dim, r_1, cfg.rope_theta);
            try kernels.encodeRopeInPlace(enc, k_tok, num_tokens, cfg.n_kv_heads, cfg.head_dim, r_1, cfg.rope_theta);
            enc.memoryBarrier();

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
                    tail_start,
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

            try lin.encodeLinear(enc, attn_ctx, lw.w_o, null, sub_out, num_tokens, d, q_dim);
            enc.memoryBarrier();
            try kernels.encodeResidualAdd(enc, tok_in, sub_out, mid, num_tokens * d);
            enc.memoryBarrier();

            try kernels.encodeRmsNorm(enc, mid, lw.ffn_norm, normed, num_tokens, d, cfg.norm_eps);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, normed, lw.w_gate, null, ffn_gate, num_tokens, cfg.d_ff, d);
            try lin.encodeLinear(enc, normed, lw.w_up, null, ffn_up, num_tokens, cfg.d_ff, d);
            enc.memoryBarrier();
            try kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, num_tokens * cfg.d_ff);
            enc.memoryBarrier();
            try lin.encodeLinear(enc, ffn_gate, lw.w_down, null, sub_out, num_tokens, d, cfg.d_ff);
            enc.memoryBarrier();
            try kernels.encodeResidualAdd(enc, mid, sub_out, tok_out, num_tokens * d);
            enc.memoryBarrier();
        }
    }

    const last_pref_h_off = if (cfg.n_layers % 2 == 1) layout.h_pref_a else layout.h_pref_b;
    const last_tok_h = if (cfg.n_layers % 2 == 1) h_tok_a else h_tok_b;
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
    mtp_z: u64 = 0,
    mtp_delta: u64 = 0,
    mtp_draft_h: u64 = 0,
    mtp_verify_embs: u64 = 0,
    mtp_verify_h: u64 = 0,
    has_mtp: bool = false,
    recall_emb: u64 = 0,
    has_recall: bool = false,
    indexer_q: u64 = 0,
    has_indexer: bool = false,
    total_bytes: usize,

    fn plan(
        cfg: *const PhotonConfig,
        mode: GenerationMode,
        meta_size: usize,
        precision: WeightPrecision,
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
        const mtp_max_verify: usize = 1 + @as(usize, cfg.mtp_num_heads);
        const recall_max_rows: usize = @as(usize, effective_sparse_recall_k) * meta_size;
        const max_decode_seq = @max(@max(max_local_win, max_meta_chunks), @max(mtp_max_verify, recall_max_rows));
        const max_tok_chunk = if (mode == .hier_gen_meta) meta_size else cfg.chunk_sizes[0];
        const max_meta_vecs = if (mode == .hier_gen_meta) @max(meta_size, 1) else 1;
        const max_vec_dim = @max(cfg.d_model, cfg.d_0_enc);

        var planner = ArenaPlanner{};
        const tf = try TransformerScratchLayout.reserve(&planner, cfg, max_decode_seq);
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
        const f16_scratch = if (need_f16) blk: {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const max_layer_in = @max(cfg.d_model, @max(q_dim, @max(cfg.d_ff, @as(usize, cfg.moe_intermediate_size))));
            const max_f16_elems = @max(max_decode_seq * max_layer_in, max_meta_chunks * max_flat_in);
            break :blk try planner.reserveHalfs(max_f16_elems);
        } else 0;

        const has_mtp = cfg.mtp_num_heads > 0;
        const mtp_k: usize = @intCast(cfg.mtp_num_heads);
        const d_0_dec = cfg.d0Dec();
        const mtp_z = if (has_mtp) try planner.reserveFloats(2 * d_0_dec) else 0;
        const mtp_delta = if (has_mtp) try planner.reserveFloats(mtp_k * d_0_dec) else 0;
        const mtp_draft_h = if (has_mtp) try planner.reserveFloats(mtp_k * d_0_dec) else 0;
        const mtp_verify_embs = if (has_mtp) try planner.reserveFloats((1 + mtp_k) * d_0_dec) else 0;
        const mtp_verify_h = if (has_mtp) try planner.reserveFloats((1 + mtp_k) * d_0_dec) else 0;
        const has_recall = recall_max_rows > 0;
        const recall_emb = if (has_recall) try planner.reserveFloats(recall_max_rows * d_0_dec) else 0;
        const has_indexer = effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0;
        const indexer_q = if (has_indexer) try planner.reserveFloats(@intCast(cfg.lightning_indexer_dim)) else 0;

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
            .mtp_z = mtp_z,
            .mtp_delta = mtp_delta,
            .mtp_draft_h = mtp_draft_h,
            .mtp_verify_embs = mtp_verify_embs,
            .mtp_verify_h = mtp_verify_h,
            .has_mtp = has_mtp,
            .recall_emb = recall_emb,
            .has_recall = has_recall,
            .indexer_q = indexer_q,
            .has_indexer = has_indexer,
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
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    owned_int8_kernels: ?Int8KernelLib,
    owned_vision_kernels: ?VisionKernelLib,
    weights: *const MetalPhotonWeights,
    config: SessionConfig,
    kv_precision: KvPrecision = .f32,
    sampler: generation.Sampler,
    counters: GenerationCounters,
    profiler: Profiler,
    gpu_stats: MetalGpuStats,

    cum_strides: [MAX_LEVELS + 1]usize,

    // Strictly private GPU KV caches
    enc_kv: []MetalKvCache,
    dec_kv: []MetalKvCache,
    // Optional O(1) bounded private GPU token ring buffer for dec[1] split-region SWA (W + 1 slots, ADR-0002)
    swa_kv: ?MetalKvCache,
    swa_tokens_written: usize,
    active_dec0_chunk_idx: usize,

    // Optional O(1) ephemeral sparse fine-block recall buffer & raw u32 token history (ADR-0006)
    effective_sparse_recall_k: u32 = 0,
    recall_kv: ?MetalKvCache = null,
    history_tokens: std.ArrayList(u32) = .empty,
    pending_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    pending_recall_count: usize = 0,
    recall_kv_dirty: bool = false,
    recall_scores_pending_meta_g: usize = 0,
    recall_scores_readback: ?Buffer = null,
    recall_tok_buf: ?Buffer = null,
    recall_rope_buf: ?Buffer = null,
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

    // Shared staging buffers for fast token upload and logits readback
    token_staging: Buffer,
    token_staging_cap: usize,
    logits_readback: Buffer,

    // Optional MTP speculation buffers (allocated strictly when `cfg.mtp_num_heads > 0`, ADR-0005)
    mtp_draft_logits: ?Buffer = null,
    mtp_verify_tokens: ?Buffer = null,
    mtp_verify_argmax: ?Buffer = null,
    mtp_verify_logits: ?Buffer = null,

    // Host Convention-P next-token logits `[V]`
    last_logits: []f32,

    // Retained token history for explicit counted multi-turn RecGen fallback only
    retained_tokens: std.ArrayList(u32),

    // Residency tracking for RecGen lower-encoder release
    lower_encoders_released: bool,
    lower_encoder_kv_bytes_released: u64,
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
        if (effective_sparse_recall_k > 0 and cfg.local_swa_window == 0) return error.InvalidSessionConfig;

        var owned_int8: ?Int8KernelLib = if (weights.precision.isQuantizedI8() and borrowed_int8_kernels == null)
            try Int8KernelLib.init(device)
        else
            null;
        errdefer if (owned_int8) |*ik| ik.deinit();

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
            enc_kv[lvl] = try MetalKvCache.initWithPrecision(device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, cap, kv_precision);
            enc_init += 1;
        }

        const dec_kv = try allocator.alloc(MetalKvCache, num_levels);
        var dec_init: usize = 0;
        errdefer {
            for (dec_kv[0..dec_init]) |*c| c.deinit();
            allocator.free(dec_kv);
        }
        for (0..num_levels) |lvl| {
            const local_cap = if (lvl == 0 and cfg.local_swa_window > 0)
                cfg.prefix_lens[0]
            else
                cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            dec_kv[lvl] = try MetalKvCache.init(device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, local_cap);
            dec_init += 1;
        }

        const swa_ring_cap: usize = @as(usize, cfg.local_swa_window) + 1 + @as(usize, cfg.mtp_num_heads);
        var swa_kv: ?MetalKvCache = if (cfg.local_swa_window > 0)
            try MetalKvCache.init(device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, swa_ring_cap)
        else
            null;
        errdefer if (swa_kv) |*skv| skv.deinit();

        const recall_cap: usize = @as(usize, effective_sparse_recall_k) * meta_size;
        var recall_kv: ?MetalKvCache = if (recall_cap > 0)
            try MetalKvCache.init(device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, recall_cap)
        else
            null;
        errdefer if (recall_kv) |*rkv| rkv.deinit();

        var recall_scores_readback: ?Buffer = if (effective_sparse_recall_k > 0 and enc_kv[top_lvl].capacity > 0)
            try device.allocShared(enc_kv[top_lvl].capacity * @sizeOf(f32))
        else
            null;
        errdefer if (recall_scores_readback) |*b| b.deinit();

        var recall_tok_buf: ?Buffer = if (recall_cap > 0)
            try device.allocShared(recall_cap * @sizeOf(u32))
        else
            null;
        errdefer if (recall_tok_buf) |*b| b.deinit();

        var recall_rope_buf: ?Buffer = if (effective_sparse_recall_k > 0)
            try device.allocShared(@as(usize, effective_sparse_recall_k) * @sizeOf(u32))
        else
            null;
        errdefer if (recall_rope_buf) |*b| b.deinit();

        var indexer_k_buf: ?Buffer = if (effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0 and enc_kv[top_lvl].capacity > 0)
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

        const decode_layout = try DecodeArenaLayout.plan(cfg, config.mode, meta_size, weights.precision, effective_sparse_recall_k);
        var decode_arena = try device.allocPrivate(decode_layout.total_bytes);
        errdefer decode_arena.deinit();

        const token_staging_cap = @max(if (config.mode == .hier_gen_meta) meta_size else cfg.chunk_sizes[0], 64);
        var token_staging = try device.allocShared(token_staging_cap * @sizeOf(u32));
        errdefer token_staging.deinit();

        var logits_readback = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_readback.deinit();

        var mtp_draft_logits: ?Buffer = null;
        var mtp_verify_tokens: ?Buffer = null;
        var mtp_verify_argmax: ?Buffer = null;
        var mtp_verify_logits: ?Buffer = null;
        errdefer if (mtp_draft_logits) |*b| b.deinit();
        errdefer if (mtp_verify_tokens) |*b| b.deinit();
        errdefer if (mtp_verify_argmax) |*b| b.deinit();
        errdefer if (mtp_verify_logits) |*b| b.deinit();
        if (cfg.mtp_num_heads > 0) {
            const k: usize = @intCast(cfg.mtp_num_heads);
            mtp_draft_logits = try device.allocPrivate(k * cfg.vocab_size * @sizeOf(f32));
            mtp_verify_tokens = try device.allocShared((1 + k) * @sizeOf(u32));
            mtp_verify_argmax = try device.allocShared((1 + k) * @sizeOf(u32));
            mtp_verify_logits = try device.allocShared((1 + k) * cfg.vocab_size * @sizeOf(f32));
        }

        // Zero-copy Apple Silicon UMA view directly backed by `.shared` `logits_readback`.
        const last_logits = try logits_readback.asSliceMut(f32);
        @memset(last_logits, 0.0);

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .int8_kernels = borrowed_int8_kernels,
            .owned_int8_kernels = owned_int8,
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
            .swa_tokens_written = 0,
            .active_dec0_chunk_idx = 0,
            .effective_sparse_recall_k = effective_sparse_recall_k,
            .recall_kv = recall_kv,
            .history_tokens = .empty,
            .pending_recall_blocks = @splat(0),
            .pending_recall_count = 0,
            .recall_kv_dirty = false,
            .recall_scores_pending_meta_g = 0,
            .recall_scores_readback = recall_scores_readback,
            .recall_tok_buf = recall_tok_buf,
            .recall_rope_buf = recall_rope_buf,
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
            .logits_readback = logits_readback,
            .mtp_draft_logits = mtp_draft_logits,
            .mtp_verify_tokens = mtp_verify_tokens,
            .mtp_verify_argmax = mtp_verify_argmax,
            .mtp_verify_logits = mtp_verify_logits,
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
        for (self.enc_kv) |*c| c.deinit();
        self.allocator.free(self.enc_kv);

        for (self.dec_kv) |*c| c.deinit();
        self.allocator.free(self.dec_kv);

        if (self.swa_kv) |*skv| skv.deinit();
        if (self.recall_kv) |*rkv| rkv.deinit();
        if (self.recall_scores_readback) |*b| b.deinit();
        if (self.recall_tok_buf) |*b| b.deinit();
        if (self.recall_rope_buf) |*b| b.deinit();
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
        self.logits_readback.deinit();
        if (self.mtp_draft_logits) |*b| b.deinit();
        if (self.mtp_verify_tokens) |*b| b.deinit();
        if (self.mtp_verify_argmax) |*b| b.deinit();
        if (self.mtp_verify_logits) |*b| b.deinit();

        if (self.owned_int8_kernels) |*ik| ik.deinit();
        if (self.owned_vision_kernels) |*vk| vk.deinit();

        self.retained_tokens.deinit(self.allocator);
    }

    fn int8Lib(self: *const MetalSession) ?*const Int8KernelLib {
        if (self.int8_kernels) |k| return k;
        if (self.owned_int8_kernels) |*k| return k;
        return null;
    }

    fn decodeLinearContext(self: *MetalSession) LinearContext {
        return .{
            .kernels = self.kernels,
            .int8 = self.int8Lib(),
            .precision = self.weights.precision,
            .f16_scratch = if (self.decode_layout.has_f16_scratch)
                BufferSlice.at(&self.decode_arena, self.decode_layout.f16_scratch)
            else
                null,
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
        if (self.swa_kv) |*skv| {
            try skv.ensureAllocated(self.device);
            skv.reset();
        }
        if (self.recall_kv) |*rkv| {
            try rkv.ensureAllocated(self.device);
            rkv.reset();
        }
        if (self.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0 and self.enc_kv[num_levels - 1].capacity > 0 and self.indexer_k_buf == null) {
            self.indexer_k_buf = try self.device.allocPrivate(
                self.enc_kv[num_levels - 1].capacity * @as(usize, @intCast(cfg.lightning_indexer_dim)) * @sizeOf(f32),
            );
        }
        self.indexer_k_len = 0;
        self.history_tokens.clearRetainingCapacity();
        self.pending_recall_blocks = @splat(0);
        self.pending_recall_count = 0;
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
        @memset(self.last_logits, 0.0);

        self.retained_tokens.clearRetainingCapacity();
        self.lower_encoders_released = false;
        self.lower_encoder_kv_bytes_released = 0;
        self.lower_encoder_open_state_bytes_released = 0;

        self.sampler.reset();
        self.counters.reset();
        self.is_prefilled = false;
        self.cancelled = false;
    }

    /// Cancels the session and immediately releases all per-session GPU KV buffers without
    /// affecting any other session (PHOTON_SPEC §6.3).
    pub fn cancel(self: *MetalSession) void {
        self.cancelled = true;
        self.is_prefilled = false;
        for (self.enc_kv) |*c| c.release();
        for (self.dec_kv) |*c| c.release();
        if (self.swa_kv) |*skv| skv.release();
        if (self.recall_kv) |*rkv| rkv.release();
        if (self.indexer_k_buf) |*b| {
            b.deinit();
            self.indexer_k_buf = null;
        }
        self.indexer_k_len = 0;
        self.history_tokens.clearAndFree(self.allocator);
        self.pending_recall_blocks = @splat(0);
        self.pending_recall_count = 0;
        self.recall_kv_dirty = false;
        self.recall_scores_pending_meta_g = 0;
        self.swa_tokens_written = 0;
        self.active_dec0_chunk_idx = 0;
        self.open_tokens_len = 0;
        self.open_enc_counts = @splat(0);
        self.meta_pending_len = 0;
        self.open_bottleneck_len = 0;
        self.retained_tokens.clearAndFree(self.allocator);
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
        if (self.effective_sparse_recall_k == 0 or cfg.lightning_indexer_dim == 0) return;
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

        try self.kernels.encodeLinear(enc, top_state, self.weights.indexerWK().?, null, k_dst, 1, d_idx, cfg.d_model);
        try self.kernels.encodeLinear(enc, top_state, self.weights.indexerWQ().?, null, q_dst, 1, d_idx, cfg.d_model);
        enc.memoryBarrier();

        self.indexer_k_len = pos + 1;
        try self.kernels.encodeLightningIndexerScores(
            enc,
            q_dst,
            BufferSlice.whole(k_buf),
            self.weights.indexerWHead().?,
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

            self.dec_kv[lvl].reset();
            self.counters.dec_kv_resets[lvl] += 1;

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

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const chunk_idx = self.swa_tokens_written / cfg.chunk_sizes[0];
                self.active_dec0_chunk_idx = chunk_idx;
                try encodeTransformerStackAtPos(
                    lin,
                    enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[0],
                    conv_out,
                    local_out_slice,
                    r_l,
                    chunk_idx * cfg.chunk_sizes[0],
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
                }
            } else {
                try encodeTransformerStack(
                    lin,
                    enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    conv_out,
                    local_out_slice,
                    r_l,
                );
                self.counters.decoder_local_steps[lvl] += @intCast(r_l);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_dec)) * @sizeOf(f32);
                const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);

                if (lvl > 0) {
                    try encodeCopyFloats(self.kernels, enc, last_vec, self.activeRecSlice(lvl - 1), 1, d_dec);
                } else {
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
                }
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
            if (self.recall_kv) |*rkv| rkv.len = 0;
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
            return;
        }

        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        const r_1 = cfg.prefix_lens[0];
        const d_0_dec = cfg.d0Dec();
        const total_rows = n_sel * meta_size;

        const tok_dst = try self.recall_tok_buf.?.asSliceMut(u32);
        const rope_dst = try self.recall_rope_buf.?.asSliceMut(u32);
        for (0..n_sel) |bi| {
            const m: usize = self.pending_recall_blocks[bi];
            const src_start = m * meta_size;
            @memcpy(tok_dst[bi * meta_size .. (bi + 1) * meta_size], self.history_tokens.items[src_start .. src_start + meta_size]);
            rope_dst[bi] = @intCast(src_start + r_1);
        }

        const recall_emb_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.recall_emb);
        try self.kernels.encodeEmbedLookup(
            enc,
            BufferSlice.whole(&self.recall_tok_buf.?),
            self.weights.decEmbed(),
            recall_emb_slice,
            total_rows,
            cfg.vocab_size,
            d_0_dec,
        );
        enc.memoryBarrier();

        try encodeMaterializeRecallBlocks(
            self.decodeLinearContext(),
            enc,
            cfg,
            self.weights.decoder(0),
            self.decode_layout.tf,
            &self.decode_arena,
            recall_emb_slice,
            BufferSlice.whole(&self.recall_rope_buf.?),
            n_sel,
            meta_size,
            rkv,
        );
        self.counters.recall_materializations += 1;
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
        const skv = &(self.swa_kv.?);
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
        };
        const scratch = self.decode_layout.tf.layerScratch(&self.decode_arena);
        const h_a = self.decode_layout.tf.hA(&self.decode_arena);
        const h_b = self.decode_layout.tf.hB(&self.decode_arena);

        for (0..cfg.n_layers) |layer_idx| {
            const layer_in = if (layer_idx == 0)
                tok_embs
            else if (layer_idx % 2 == 1)
                h_a
            else
                h_b;
            const layer_out = if (layer_idx % 2 == 0) h_a else h_b;
            const pref_bufs = try self.dec_kv[0].layerBuffers(layer_idx);
            const ring_bufs = try skv.layerBuffers(layer_idx);
            const recall_bufs: ?KvCacheBuffers = if (recall_len > 0)
                try self.recall_kv.?.layerBuffers(layer_idx)
            else
                null;
            if (stack.precision == .f32) {
                try self.kernels.encodeTransformerLayerSwaRecallBatch(
                    enc,
                    layer_cfg,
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
                    layer_cfg,
                    stack.layerWeights(layer_idx),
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
            }
        }

        const last_h = if (cfg.n_layers % 2 == 1) h_a else h_b;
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
        const skv = &(self.swa_kv.?);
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
        try encodeTransformerStack(
            self.decodeLinearContext(),
            enc,
            cfg,
            self.weights.decoder(lvl),
            self.decode_layout.tf,
            &self.decode_arena,
            &self.dec_kv[lvl],
            input,
            out,
            1,
        );
        self.counters.decoder_local_steps[lvl] += 1;
    }

    /// Arbitrary-length hierarchical GPU prefill under Convention P (PHOTON_SPEC §5.1).
    /// Batches the entire bottom-up encoder prefill AND open-chunk top-down decoder initialization
    /// into ONE Metal command buffer (`<= 2`).
    pub fn prefill(self: *MetalSession, prompt: []const u32) RuntimeError!void {
        return self.prefillCore(prompt, false);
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

        const total_pos = plan.q_counts[0];
        const need_virtual_tokens = (cfg.local_swa_window > 0) or (self.effective_sparse_recall_k > 0);
        const virtual_toks: []u32 = if (need_virtual_tokens)
            try vision.buildVirtualLevel0Tokens(self.allocator, cfg, &vw.config, &plan, opts)
        else
            &.{};
        defer if (virtual_toks.len > 0) self.allocator.free(virtual_toks);

        if (self.effective_sparse_recall_k > 0 and virtual_toks.len > 0) {
            try self.history_tokens.appendSlice(self.allocator, virtual_toks);
        }

        var virtual_tok_buf: ?Buffer = if (cfg.local_swa_window > 0 and total_pos > 0) blk: {
            var vb = try self.device.allocShared(total_pos * @sizeOf(u32));
            errdefer vb.deinit();
            try vb.writeSlice(u32, virtual_toks);
            break :blk vb;
        } else null;
        defer if (virtual_tok_buf) |*b| b.deinit();

        const use_swa_prefill = (cfg.local_swa_window > 0) and (total_pos > 0) and (inj == 0 or inj == 1);
        var n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        if (use_swa_prefill) {
            n_pref[0] = total_pos;
            for (1..num_levels + 1) |l| {
                n_pref[l] = (total_pos + self.cum_strides[l] - 1) / self.cum_strides[l];
            }
        }
        const meta_size = self.cum_strides[num_levels];
        const use_indexer_recall = (self.effective_sparse_recall_k > 0) and (cfg.lightning_indexer_dim > 0);
        const prefill_num_metas: usize = if (total_pos > 0) ((total_pos - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = total_pos / meta_size;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and plan.q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, cfg.local_swa_window)
        else
            0;
        const use_recall_prefill = use_swa_prefill and (self.effective_sparse_recall_k > 0) and (prefill_max_elig > 0);
        const capture_top_scores = (self.effective_sparse_recall_k > 0) and (plan.q_counts[num_levels] > 0) and (use_recall_prefill or (cfg.local_swa_window > 0 and inj >= 2));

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
                swa_tmp_kv = try MetalKvCache.init(self.device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, max_local_hi);
            }
        }
        if (use_recall_prefill) {
            const recall_mat_rows = prefill_max_elig * meta_size;
            if (recall_mat_rows > max_tf_seq) max_tf_seq = recall_mat_rows;
        }
        if (capture_top_scores and use_indexer_recall and plan.q_counts[num_levels] > 0) {
            prefill_idx_q_off = try planner.reserveFloats(plan.q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)));
        }
        const prefill_tf = try TransformerScratchLayout.reserveWithMoESeq(&planner, cfg, max_tf_seq, @max(plan.q_counts[num_levels], 1));

        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        if (self.weights.precision == .i8_row_f16) {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const max_layer_in = @max(d_model, @max(q_dim, @max(cfg.d_ff, @as(usize, cfg.moe_intermediate_size))));
            const max_rows_swa: usize = if (use_swa_prefill)
                @max(n_pref[1] * cfg.prefix_lens[0], total_pos)
            else
                0;
            const max_rows = @max(max_tf_seq, max_rows_swa);
            const max_f16_elems = @max(max_rows * max_layer_in, max_chunk_norm_elems);
            prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
            prefill_has_f16 = true;
        }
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
            .precision = self.weights.precision,
            .f16_scratch = if (prefill_has_f16) BufferSlice.at(&prefill_arena, prefill_f16_off) else null,
            .gpu_stats = &self.gpu_stats,
        };
        const x0_base_slice = BufferSlice.at(&prefill_arena, prefill_x0_off);
        const a1_base_slice = BufferSlice.at(&prefill_arena, prefill_a1_off);
        const agg_slice = BufferSlice.at(&prefill_arena, prefill_agg_off);
        const chunk_norm_slice = BufferSlice.at(&prefill_arena, prefill_chunk_normed_off);

        // CB 1 (serial): Vision Tower (SigLIP ViT + 4x4 projector) + modality-aligned stream assembly,
        // profiled separately so callers observe exact hardware GPU SigLIP encode latency!
        var vision_dispatches: u64 = 0;
        var vision_encode_gpu_ns: u64 = 0;
        {
            var vis_cmd = try self.device.beginCommandBuffer();
            defer vis_cmd.deinit();
            var enc = try vis_cmd.beginComputeEncoder();
            errdefer enc.end();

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
                                try encodeTransformerStack(
                                    prefill_lin,
                                    &enc,
                                    cfg,
                                    try self.weights.encoder(lvl),
                                    prefill_tf,
                                    &prefill_arena,
                                    &self.enc_kv[lvl],
                                    agg_slice,
                                    enc_out,
                                    n_chunks,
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

            enc.end();
            const vis_sample = try PhotonKernelLib.submitAndProfile(&vis_cmd, &self.profiler, "prefill_vision");
            self.recordCommandTiming(vis_sample, true, 1);
            vision_encode_gpu_ns = if (vis_sample.gpu_duration_ns > 0) vis_sample.gpu_duration_ns else vis_sample.host_submit_to_complete_ns;
            self.gpu_stats.vision_encode_gpu_ns += vision_encode_gpu_ns;
        }

        // CB 2 (concurrent): Causal PHOTON encoders (+ optional Indexer scores), open states,
        // and top-down decoders (with split-region SWA + sparse recall when enabled).
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        var enc_active = true;
        errdefer if (enc_active) enc.end();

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
                const top_scores_slice: ?BufferSlice = if (lvl == top_lvl and prefill_scores_buf != null and !use_indexer_recall)
                    BufferSlice.whole(&prefill_scores_buf.?)
                else
                    null;
                try encodeEncoderStackWithAvgProbs(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights,
                    lvl,
                    try self.weights.encoder(lvl),
                    prefill_tf,
                    &prefill_arena,
                    &self.enc_kv[lvl],
                    enc_in,
                    enc_out,
                    num_full,
                    top_scores_slice,
                );
                if (lvl == top_lvl and use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    try self.kernels.encodeLinear(
                        &enc,
                        enc_out,
                        self.weights.indexerWK().?,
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
                            self.weights.indexerWQ().?,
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
                            self.weights.indexerWHead().?,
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
                if (lvl == top_lvl) {
                    self.counters.recordCoarseMoE(cfg, false);
                }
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
                const top_scores_b: ?BufferSlice = if (prefill_scores_buf != null and !use_indexer_recall)
                    BufferSlice.whole(&prefill_scores_buf.?)
                else
                    null;
                try encodeEncoderStackWithAvgProbs(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights,
                    top_lvl,
                    try self.weights.encoder(top_lvl),
                    prefill_tf,
                    &prefill_arena,
                    &self.enc_kv[top_lvl],
                    a1_base_slice,
                    top_out,
                    m_top,
                    top_scores_b,
                );
                if (use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    try self.kernels.encodeLinear(
                        &enc,
                        top_out,
                        self.weights.indexerWK().?,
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
                            self.weights.indexerWQ().?,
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
                            self.weights.indexerWHead().?,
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
                self.counters.recordCoarseMoE(cfg, false);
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
                    try encodeTransformerStack(
                        prefill_lin,
                        &enc,
                        cfg,
                        try self.weights.encoder(lvl),
                        prefill_tf,
                        &prefill_arena,
                        &self.enc_kv[lvl],
                        agg_slice,
                        enc_out,
                        n_chunks,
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

            const r_1 = cfg.prefix_lens[0];
            for (0..prefill_max_elig) |m| {
                rope_u32[m] = @intCast(m * meta_size + r_1);
            }

            prefill_recall_kv = try MetalKvCache.init(self.device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, prefill_max_elig * meta_size);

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

        if (cfg.local_swa_window > 0) {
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

                    try encodeTransformerStack(
                        dec_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(lvl),
                        self.decode_layout.tf,
                        &self.decode_arena,
                        &self.dec_kv[lvl],
                        local_in_slice,
                        local_out_slice,
                        local_len,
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
                        try encodeTransformerStack(
                            prefill_lin,
                            &enc,
                            cfg,
                            self.weights.decoder(lvl),
                            prefill_tf,
                            &prefill_arena,
                            tmp_kv,
                            local_in_slice,
                            local_out_slice,
                            local_win,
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
                const skv = &(self.swa_kv.?);

                var prefill_recall_ctx: ?MetalPrefillRecallCtx = null;
                if (use_recall_prefill) {
                    const prkv = &(prefill_recall_kv.?);
                    try encodeMaterializeRecallBlocks(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(0),
                        prefill_tf,
                        &prefill_arena,
                        e_dec_slice,
                        BufferSlice.whole(&prefill_rope_buf.?),
                        prefill_max_elig,
                        meta_size,
                        prkv,
                    );
                    const active_rkv = &(self.recall_kv.?);
                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                    for (0..cfg.n_layers) |li| {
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

                    try encodeTransformerStackAtPos(
                        dec_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(0),
                        self.decode_layout.tf,
                        &self.decode_arena,
                        &self.dec_kv[0],
                        conv_out,
                        local_out_slice,
                        r_1,
                        plan.q_counts[1] * c1,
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
                    try encodeTransformerStack(dec_lin, &enc, cfg, self.weights.decoder(lvl), self.decode_layout.tf, &self.decode_arena, &self.dec_kv[lvl], local_in_slice, local_out_slice, local_len);
                    self.counters.decoder_local_steps[lvl] += @intCast(local_len);
                    const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
                }
                const r_1 = cfg.prefix_lens[0];
                const conv_out = self.activeConvSlice(0);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[0] += 1;
                try encodeTransformerStackAtPos(dec_lin, &enc, cfg, self.weights.decoder(0), self.decode_layout.tf, &self.decode_arena, &self.dec_kv[0], conv_out, local_out_slice, r_1, plan.q_counts[1] * c1);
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
                } else {
                    const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((r_1 - 1) * d_0_dec)) * @sizeOf(f32);
                    const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);
                    try encodeCopyFloats(self.kernels, &enc, last_vec, self.activeTokenRecSlice(), 1, d_0_dec);
                    try dec_lin.encodeLinear(&enc, last_vec, self.weights.lmHeadWeight(), null, BufferSlice.whole(&self.logits_readback), 1, cfg.vocab_size, d_0_dec);
                }
            }
        } else {
            var lvl_rev: usize = num_levels;
            while (lvl_rev > 0) {
                lvl_rev -= 1;
                const lvl = lvl_rev;
                const r_l = cfg.prefix_lens[lvl];
                const d_dec = cfg.decoderDimAt(lvl);
                const open_len = plan.r_counts[lvl];
                const local_len = r_l + open_len;

                const dec_lin = self.decodeLinearContext();
                const conv = self.weights.converter(lvl);
                const conv_out = self.activeConvSlice(lvl);
                try dec_lin.encodeConverter(&enc, self.activeRecSlice(lvl), conv, conv_out, 1, d_model, r_l, d_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[lvl] += 1;

                try encodeCopyFloats(self.kernels, &enc, conv_out, local_in_slice, r_l, d_dec);
                if (open_len > 0) {
                    const hist_dst = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.local_in + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32),
                    );
                    if (lvl == 0) {
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(&tok_buf.?, open_tok_stage_off),
                            self.weights.decEmbed(),
                            hist_dst,
                            open_len,
                            cfg.vocab_size,
                            d_0_dec,
                        );
                        enc.memoryBarrier();
                    } else {
                        const open_buf = &self.open_enc_states[lvl].?;
                        try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_buf), hist_dst, open_len, d_dec);
                    }
                }

                try encodeTransformerStack(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    local_in_slice,
                    local_out_slice,
                    local_len,
                );
                self.counters.decoder_local_steps[lvl] += @intCast(local_len);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);
                if (lvl > 0) {
                    try encodeCopyFloats(self.kernels, &enc, last_vec, self.activeRecSlice(lvl - 1), 1, d_dec);
                } else {
                    try encodeCopyFloats(self.kernels, &enc, last_vec, self.activeTokenRecSlice(), 1, d_0_dec);
                    try dec_lin.encodeLinear(
                        &enc,
                        last_vec,
                        self.weights.lmHeadWeight(),
                        null,
                        BufferSlice.whole(&self.logits_readback),
                        1,
                        cfg.vocab_size,
                        d_0_dec,
                    );
                }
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

    fn prefillCore(self: *MetalSession, prompt: []const u32, preserve_fallback_counters: bool) RuntimeError!void {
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

        var prefill_tf: TransformerScratchLayout = undefined;
        var prefill_x0_off: u64 = 0;
        var prefill_agg_off: u64 = 0;
        var prefill_chunk_normed_off: u64 = 0;
        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        var prefill_idx_q_off: u64 = 0;
        var prefill_enc_offs: [MAX_LEVELS]u64 = @splat(0);

        const use_swa_prefill = cfg.local_swa_window > 0 and active_prompt.len > 0;
        const meta_size = self.cum_strides[num_levels];
        const prefill_num_metas: usize = if (use_swa_prefill) ((active_prompt.len - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = if (use_swa_prefill) active_prompt.len / meta_size else 0;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, cfg.local_swa_window)
        else
            0;
        const use_recall_prefill = prefill_max_elig > 0;
        const use_indexer_recall = self.effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0;

        if (self.effective_sparse_recall_k > 0) {
            self.history_tokens.clearRetainingCapacity();
            try self.history_tokens.appendSlice(self.allocator, active_prompt);
        }

        var n_pref: [MAX_LEVELS + 1]usize = @splat(0);
        if (use_swa_prefill) {
            n_pref[0] = active_prompt.len;
            for (1..num_levels + 1) |l| {
                n_pref[l] = (active_prompt.len + self.cum_strides[l] - 1) / self.cum_strides[l];
            }
        }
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
            var max_tf_seq: usize = @max(q_counts[1], 1);
            var max_chunk_norm_elems: usize = 1;

            if (q_counts[1] > 0) {
                const q1 = q_counts[1];
                prefill_x0_off = try planner.reserveFloats(q1 * cfg.chunk_sizes[0] * cfg.d_0_enc);
                prefill_agg_off = try planner.reserveFloats(q1 * d_model);

                for (0..num_levels) |lvl| {
                    const nf = q_counts[lvl + 1];
                    if (nf == 0) continue;
                    const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
                    const elems = nf * flat_in;
                    if (elems > max_chunk_norm_elems) max_chunk_norm_elems = elems;
                    prefill_enc_offs[lvl] = try planner.reserveFloats(nf * d_model);
                }
                prefill_chunk_normed_off = try planner.reserveFloats(max_chunk_norm_elems);
            }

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
                swa_e_dec_off = try planner.reserveFloats(active_prompt.len * d_0_dec);
                swa_tok_out_off = try planner.reserveFloats(active_prompt.len * d_0_dec);
                swa_batched_layout = try SwaBatchedScratchLayout.reserve(
                    &planner,
                    cfg,
                    n_pref[1] * cfg.prefix_lens[0],
                    active_prompt.len,
                );
                if (num_levels > 1) {
                    swa_tmp_kv = try MetalKvCache.init(self.device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, max_local_hi);
                }
            }

            if (use_recall_prefill) {
                const recall_mat_rows = prefill_max_elig * meta_size;
                if (recall_mat_rows > max_tf_seq) max_tf_seq = recall_mat_rows;
                if (use_indexer_recall and q_counts[num_levels] > 0) {
                    prefill_idx_q_off = try planner.reserveFloats(q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)));
                }
            }
            prefill_tf = try TransformerScratchLayout.reserveWithMoESeq(&planner, cfg, max_tf_seq, @max(q_counts[num_levels], 1));

            if (self.weights.precision == .i8_row_f16) {
                const q_dim = cfg.n_heads * cfg.head_dim;
                const max_layer_in = @max(d_model, @max(q_dim, @max(cfg.d_ff, @as(usize, cfg.moe_intermediate_size))));
                const max_rows_swa: usize = if (use_swa_prefill)
                    @max(n_pref[1] * cfg.prefix_lens[0], active_prompt.len)
                else
                    0;
                const max_rows = @max(max_tf_seq, max_rows_swa);
                const max_f16_elems = @max(max_rows * max_layer_in, max_chunk_norm_elems);
                prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
                prefill_has_f16 = true;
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
            try self.device.allocShared(q_counts[num_levels] * q_counts[num_levels] * @sizeOf(f32))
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

        // Encode prefill in ONE batched CommandBuffer (or TWO when sparse recall is active and
        // eligible historical blocks exist: CB1 = encoders + enc[L] score capture, CB2 = recall
        // materialization + top-down 3-region SWA decode).
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        var enc_active = true;
        errdefer if (enc_active) enc.end();

        // 1. Bottom-up full-chunks-only encoder prefill (l = 1 .. L)
        if (q_counts[1] > 0) {
            const arena_ref = &prefill_arena.?;
            const x0_slice = BufferSlice.at(arena_ref, prefill_x0_off);
            const agg_slice = BufferSlice.at(arena_ref, prefill_agg_off);
            const chunk_norm_slice = BufferSlice.at(arena_ref, prefill_chunk_normed_off);
            const prefill_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .precision = self.weights.precision,
                .f16_scratch = if (prefill_has_f16) BufferSlice.at(arena_ref, prefill_f16_off) else null,
                .gpu_stats = &self.gpu_stats,
            };

            for (0..num_levels) |lvl| {
                const num_full = q_counts[lvl + 1];
                if (num_full == 0) continue;

                const c_l = cfg.chunk_sizes[lvl];
                const chunker_w = try self.weights.chunker(lvl);
                const encoder_w = try self.weights.encoder(lvl);

                if (lvl == 0) {
                    const full_tok_count = num_full * c_l;
                    try self.kernels.encodeEmbedLookup(
                        &enc,
                        BufferSlice.whole(prompt_tok_buf),
                        try self.weights.encEmbed(),
                        x0_slice,
                        full_tok_count,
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
                        num_full,
                        c_l,
                        cfg.d_0_enc,
                        d_model,
                        cfg.norm_eps,
                    );
                } else {
                    const prev_out = BufferSlice.at(arena_ref, prefill_enc_offs[lvl - 1]);
                    try encodeChunker(
                        prefill_lin,
                        &enc,
                        chunker_w,
                        prev_out,
                        chunk_norm_slice,
                        agg_slice,
                        num_full,
                        c_l,
                        d_model,
                        d_model,
                        cfg.norm_eps,
                    );
                }
                self.counters.chunker_invocations[lvl] += @intCast(num_full);
                self.counters.chunker_prefill_invocations[lvl] += @intCast(num_full);

                const enc_out_slice = BufferSlice.at(arena_ref, prefill_enc_offs[lvl]);
                const top_scores_slice: ?BufferSlice = if (lvl == top_lvl and prefill_scores_buf != null and !use_indexer_recall)
                    BufferSlice.whole(&prefill_scores_buf.?)
                else
                    null;
                try encodeEncoderStackWithAvgProbs(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights,
                    lvl,
                    encoder_w,
                    prefill_tf,
                    arena_ref,
                    &self.enc_kv[lvl],
                    agg_slice,
                    enc_out_slice,
                    num_full,
                    top_scores_slice,
                );
                if (lvl == top_lvl and use_indexer_recall and self.indexer_k_buf != null) {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const idx_k_slice = BufferSlice.whole(&self.indexer_k_buf.?);
                    try self.kernels.encodeLinear(
                        &enc,
                        enc_out_slice,
                        self.weights.indexerWK().?,
                        null,
                        idx_k_slice,
                        num_full,
                        d_idx,
                        d_model,
                    );
                    self.indexer_k_len = num_full;
                    if (use_recall_prefill and prefill_scores_buf != null) {
                        const idx_q_slice = BufferSlice.at(arena_ref, prefill_idx_q_off);
                        try self.kernels.encodeLinear(
                            &enc,
                            enc_out_slice,
                            self.weights.indexerWQ().?,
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
                            self.weights.indexerWHead().?,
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
                if (lvl == top_lvl) {
                    self.counters.recordCoarseMoE(cfg, false);
                }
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
        // blocks from enc[L]'s causal attention weights, then open CB2 for materialization + decode.
        var next_n_sel_prefill: usize = 0;
        if (use_recall_prefill) {
            enc.end();
            enc_active = false;
            const sample1 = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_enc_scores");
            self.recordCommandTiming(sample1, true, 1);

            const k_blk: usize = @intCast(self.effective_sparse_recall_k);
            const q_top = q_counts[num_levels];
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

            const r_1 = cfg.prefix_lens[0];
            for (0..prefill_max_elig) |m| {
                rope_u32[m] = @intCast(m * meta_size + r_1);
            }

            prefill_recall_kv = try MetalKvCache.init(self.device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, prefill_max_elig * meta_size);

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

        if (cfg.local_swa_window > 0) {
            if (active_prompt.len == 0) {
                try self.encodeCascadeTopDownFrom(&enc, top_lvl);
            } else {
                const arena_ref = &prefill_arena.?;
                const prefill_lin = LinearContext{
                    .kernels = self.kernels,
                    .int8 = self.int8Lib(),
                    .precision = self.weights.precision,
                    .f16_scratch = if (prefill_has_f16) BufferSlice.at(arena_ref, prefill_f16_off) else null,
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

                    try encodeTransformerStack(
                        dec_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(lvl),
                        self.decode_layout.tf,
                        &self.decode_arena,
                        &self.dec_kv[lvl],
                        local_in_slice,
                        local_out_slice,
                        local_len,
                    );
                    self.counters.decoder_local_steps[lvl] += @intCast(local_len);

                    const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
                }

                // 2b. Compute all level-1 conditioning latents `cond_l1[0..n_pref[1]]` covering prompt tokens `0..T_p-1`.
                const n_top_pref = n_pref[num_levels];
                var cond_is_a = true;
                try encodeCopyFloats(self.kernels, &enc, self.weights.startLatent(), BufferSlice.at(arena_ref, swa_cond_a_off), 1, d_model);
                if (n_top_pref > 1) {
                    const dst_tail = BufferSlice.at(arena_ref, swa_cond_a_off + @as(u64, @intCast(d_model)) * @sizeOf(f32));
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, prefill_enc_offs[top_lvl]), dst_tail, n_top_pref - 1, d_model);
                }

                var d_lvl_rev: usize = num_levels;
                while (d_lvl_rev > 1) {
                    d_lvl_rev -= 1;
                    const lvl = d_lvl_rev;
                    const c_l = cfg.chunk_sizes[lvl];
                    const r_l = cfg.prefix_lens[lvl];
                    const n_curr = n_pref[lvl + 1];
                    const n_child = n_pref[lvl];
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
                            const hist_g = BufferSlice.at(arena_ref, prefill_enc_offs[lvl - 1] + @as(u64, @intCast(base * d_model)) * @sizeOf(f32));
                            const hist_dst = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in + @as(u64, @intCast(r_l * d_model)) * @sizeOf(f32));
                            try encodeCopyFloats(self.kernels, &enc, hist_g, hist_dst, m - 1, d_model);
                        }
                        tmp_kv.reset();
                        try encodeTransformerStack(
                            prefill_lin,
                            &enc,
                            cfg,
                            self.weights.decoder(lvl),
                            prefill_tf,
                            arena_ref,
                            tmp_kv,
                            local_in_slice,
                            local_out_slice,
                            local_win,
                        );
                        const slice_src = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out + @as(u64, @intCast((r_l - 1) * d_model)) * @sizeOf(f32));
                        const slice_dst = BufferSlice.at(arena_ref, next_cond_off + @as(u64, @intCast(base * d_model)) * @sizeOf(f32));
                        try encodeCopyFloats(self.kernels, &enc, slice_src, slice_dst, m, d_model);
                    }
                    cond_is_a = !cond_is_a;
                }

                // 2c. Level-0 batched split-region SWA prefill over `U_0..U_{n_pref[1]-1}` + all `T_p` tokens.
                const n_pref_1 = n_pref[1];
                const r_1 = cfg.prefix_lens[0];
                const c_1 = cfg.chunk_sizes[0];
                const cond_l1 = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
                const u_l1_slice = BufferSlice.at(arena_ref, swa_u_all_off);
                try prefill_lin.encodeConverter(&enc, cond_l1, self.weights.converter(0), u_l1_slice, n_pref_1, d_model, r_1, d_0_dec);
                enc.memoryBarrier();
                self.counters.converter_invocations[0] += @intCast(n_pref_1);

                const e_dec_slice = BufferSlice.at(arena_ref, swa_e_dec_off);
                try self.kernels.encodeEmbedLookup(
                    &enc,
                    BufferSlice.whole(prompt_tok_buf),
                    self.weights.decEmbed(),
                    e_dec_slice,
                    active_prompt.len,
                    cfg.vocab_size,
                    d_0_dec,
                );
                enc.memoryBarrier();

                const tok_out_slice = BufferSlice.at(arena_ref, swa_tok_out_off);
                const skv = &(self.swa_kv.?);

                var prefill_recall_ctx: ?MetalPrefillRecallCtx = null;
                if (use_recall_prefill) {
                    const prkv = &(prefill_recall_kv.?);
                    try encodeMaterializeRecallBlocks(
                        prefill_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(0),
                        prefill_tf,
                        arena_ref,
                        e_dec_slice,
                        BufferSlice.whole(&prefill_rope_buf.?),
                        prefill_max_elig,
                        meta_size,
                        prkv,
                    );
                    // Copy selected blocks for upcoming open meta-context `g_next` into `self.recall_kv`.
                    const active_rkv = &(self.recall_kv.?);
                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                    for (0..cfg.n_layers) |li| {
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
                    arena_ref,
                    u_l1_slice,
                    e_dec_slice,
                    n_pref_1,
                    r_1,
                    c_1,
                    active_prompt.len,
                    null,
                    tok_out_slice,
                    if (r_counts[0] > 0) &self.dec_kv[0] else null,
                    skv,
                    prefill_recall_ctx,
                );
                self.counters.decoder_local_steps[0] += @intCast(n_pref_1 * r_1 + active_prompt.len);

                const last_tok_off = swa_tok_out_off + @as(u64, @intCast((active_prompt.len - 1) * d_0_dec)) * @sizeOf(f32);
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

                self.swa_tokens_written = active_prompt.len;
                skv.len = @min(active_prompt.len, @as(usize, cfg.local_swa_window) + 1);
                self.active_dec0_chunk_idx = q_counts[1];

                if (r_counts[0] > 0) {
                    self.dec_kv[0].len = r_1;
                    const last_u_off = swa_u_all_off + @as(u64, @intCast((n_pref_1 - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
                    try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, last_u_off), self.activeConvSlice(0), r_1, d_0_dec);
                } else {
                    // Exact level-1 boundary (`T_p % C_1 == 0`): preload next chunk `U_{q_1}` into `dec_kv[0]`
                    // WITHOUT overwriting `swa_kv`, `active_token_rec`, or `logits_readback`.
                    const conv_out = self.activeConvSlice(0);
                    try dec_lin.encodeConverter(&enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
                    enc.memoryBarrier();
                    self.counters.converter_invocations[0] += 1;

                    try encodeTransformerStackAtPos(
                        dec_lin,
                        &enc,
                        cfg,
                        self.weights.decoder(0),
                        self.decode_layout.tf,
                        &self.decode_arena,
                        &self.dec_kv[0],
                        conv_out,
                        local_out_slice,
                        r_1,
                        q_counts[1] * c_1,
                    );
                    self.counters.decoder_local_steps[0] += @intCast(r_1);
                }
            }
        } else {
            var lvl_rev: usize = num_levels;
            while (lvl_rev > 0) {
                lvl_rev -= 1;
                const lvl = lvl_rev;
                const r_l = cfg.prefix_lens[lvl];
                const d_dec = cfg.decoderDimAt(lvl);
                const open_len = r_counts[lvl];
                const local_len = r_l + open_len;

                const dec_lin = self.decodeLinearContext();
                const conv = self.weights.converter(lvl);
                const conv_out = self.activeConvSlice(lvl);
                try dec_lin.encodeConverter(
                    &enc,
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

                // Assemble `[U^(l); open_history]` inside `local_in`.
                try encodeCopyFloats(self.kernels, &enc, conv_out, local_in_slice, r_l, d_dec);
                if (open_len > 0) {
                    const hist_dst = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.local_in + @as(u64, @intCast(r_l * d_dec)) * @sizeOf(f32),
                    );
                    if (lvl == 0) {
                        const tok_off = @as(u64, @intCast(full_l1_tokens)) * @sizeOf(u32);
                        try self.kernels.encodeEmbedLookup(
                            &enc,
                            BufferSlice.at(prompt_tok_buf, tok_off),
                            self.weights.decEmbed(),
                            hist_dst,
                            open_len,
                            cfg.vocab_size,
                            d_0_dec,
                        );
                        enc.memoryBarrier();
                    } else {
                        const open_buf = &self.open_enc_states[lvl].?;
                        try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(open_buf), hist_dst, open_len, d_dec);
                    }
                }

                try encodeTransformerStack(
                    dec_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(lvl),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.dec_kv[lvl],
                    local_in_slice,
                    local_out_slice,
                    local_len,
                );
                self.counters.decoder_local_steps[lvl] += @intCast(local_len);

                const last_vec_off = self.decode_layout.local_out + @as(u64, @intCast((local_len - 1) * d_dec)) * @sizeOf(f32);
                const last_vec = BufferSlice.at(&self.decode_arena, last_vec_off);
                if (lvl > 0) {
                    try encodeCopyFloats(self.kernels, &enc, last_vec, self.activeRecSlice(lvl - 1), 1, d_dec);
                } else {
                    try encodeCopyFloats(self.kernels, &enc, last_vec, self.activeTokenRecSlice(), 1, d_0_dec);
                    try dec_lin.encodeLinear(
                        &enc,
                        last_vec,
                        self.weights.lmHeadWeight(),
                        null,
                        BufferSlice.whole(&self.logits_readback),
                        1,
                        cfg.vocab_size,
                        d_0_dec,
                    );
                }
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

        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill");
        self.recordCommandTiming(sample, true, if (use_recall_prefill) 2 else 1);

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
        self.is_prefilled = true;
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

        if (cfg.local_swa_window > 0) {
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
            if (!is_boundary) return "hiergen_intra_chunk";
        } else if (self.open_tokens_len < cfg.chunk_sizes[0]) {
            // Case A: Intra-chunk token — advances ONLY local decoder `dec[0]` (zero encoder dispatches!).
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
            try self.encodeStepLocalDecoder(enc, 0, tok_emb, self.activeTokenRecSlice());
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
            return "hiergen_intra_chunk";
        }

        // Case B: Level-1 chunk boundary — bottom-up cascade + top-down refresh.
        return self.encodeRolloverChunkEager(cmd, enc, phase, cfg.local_swa_window == 0);
    }

    fn encodeRolloverChunkEager(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        phase: IngestPhase,
        write_staging: bool,
    ) RuntimeError![]const u8 {
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const lin = self.decodeLinearContext();
        const c_0 = cfg.chunk_sizes[0];
        if (write_staging) {
            try self.token_staging.writeSlice(u32, self.open_tokens[0..c_0]);
        }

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

            const top_scores_l0: ?BufferSlice = if (top_lvl == 0 and self.recall_scores_readback != null and cfg.lightning_indexer_dim == 0)
                BufferSlice.whole(&self.recall_scores_readback.?)
            else
                null;
            try encodeEncoderStackWithAvgProbs(
                lin,
                enc,
                cfg,
                self.weights,
                0,
                encoder_0_w,
                self.decode_layout.tf,
                &self.decode_arena,
                &self.enc_kv[0],
                agg_slice,
                enc_vec_slice,
                1,
                top_scores_l0,
            );
            if (top_scores_l0 != null) {
                self.recall_scores_pending_meta_g = self.enc_kv[0].len;
            } else if (top_lvl == 0 and cfg.lightning_indexer_dim > 0 and self.effective_sparse_recall_k > 0) {
                try self.encodeLightningIndexerTopStep(enc, enc_vec_slice);
            }
            self.counters.encoder_invocations[0] += 1;
            switch (phase) {
                .prefill => self.counters.enc_prefill_invocations[0] += 1,
                .decode => self.counters.enc_decode_invocations[0] += 1,
            }
            if (top_lvl == 0) {
                self.counters.recordCoarseMoE(cfg, phase == .decode);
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

                const top_scores_lvl: ?BufferSlice = if (lvl == top_lvl and self.recall_scores_readback != null and cfg.lightning_indexer_dim == 0)
                    BufferSlice.whole(&self.recall_scores_readback.?)
                else
                    null;
                try encodeEncoderStackWithAvgProbs(
                    lin,
                    enc,
                    cfg,
                    self.weights,
                    lvl,
                    encoder_w,
                    self.decode_layout.tf,
                    &self.decode_arena,
                    &self.enc_kv[lvl],
                    agg_slice,
                    enc_vec_slice,
                    1,
                    top_scores_lvl,
                );
                if (top_scores_lvl != null) {
                    self.recall_scores_pending_meta_g = self.enc_kv[lvl].len;
                } else if (lvl == top_lvl and cfg.lightning_indexer_dim > 0 and self.effective_sparse_recall_k > 0) {
                    try self.encodeLightningIndexerTopStep(enc, enc_vec_slice);
                }
                self.counters.encoder_invocations[lvl] += 1;
                switch (phase) {
                    .prefill => self.counters.enc_prefill_invocations[lvl] += 1,
                    .decode => self.counters.enc_decode_invocations[lvl] += 1,
                }
                if (lvl == top_lvl) {
                    self.counters.recordCoarseMoE(cfg, phase == .decode);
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

        if (cfg.local_swa_window > 0) {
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
            if (!is_boundary) return "hiergen_meta_intra";
        } else if (self.open_tokens_len < cfg.chunk_sizes[0]) {
            // Case A: Intra-chunk token.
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
            try self.encodeStepLocalDecoder(enc, 0, tok_emb, self.activeTokenRecSlice());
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
            return "hiergen_meta_intra";
        }

        // Level-1 chunk completed.
        return self.encodeRolloverChunkMeta(cmd, enc, cfg.local_swa_window == 0);
    }

    fn encodeRolloverChunkMeta(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        write_staging: bool,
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
        if (write_staging) {
            try self.token_staging.writeSlice(u32, self.meta_pending_tokens[0..pending_n]);
        }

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

            const top_scores_meta: ?BufferSlice = if (lvl == top_lvl and self.recall_scores_readback != null and cfg.lightning_indexer_dim == 0)
                BufferSlice.whole(&self.recall_scores_readback.?)
            else
                null;
            try encodeEncoderStackWithAvgProbs(
                lin,
                enc,
                cfg,
                self.weights,
                lvl,
                encoder_w,
                self.decode_layout.tf,
                &self.decode_arena,
                &self.enc_kv[lvl],
                agg_slice,
                next_dst,
                num_chunks,
                top_scores_meta,
            );
            if (top_scores_meta != null) {
                self.recall_scores_pending_meta_g = self.enc_kv[lvl].len;
            } else if (lvl == top_lvl and cfg.lightning_indexer_dim > 0 and self.effective_sparse_recall_k > 0) {
                try self.encodeLightningIndexerTopStep(enc, next_dst);
            }
            self.counters.encoder_invocations[lvl] += @intCast(num_chunks);
            self.counters.enc_decode_invocations[lvl] += @intCast(num_chunks);
            self.counters.cache_updates[lvl] += @intCast(num_chunks);
            if (lvl == top_lvl) {
                self.counters.recordCoarseMoE(cfg, true);
            }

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

            if (cfg.local_swa_window > 0) {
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
                if (self.open_tokens_len < c_top) return "recgen_l1_intra";
            } else if (self.open_tokens_len < c_top) {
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
                try self.encodeStepLocalDecoder(enc, 0, tok_emb, self.activeTokenRecSlice());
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
                return "recgen_l1_intra";
            }

            if (cfg.local_swa_window == 0) {
                try encodeCopyFloats(
                    self.kernels,
                    enc,
                    self.activeTokenRecSlice(),
                    BufferSlice.at(bottleneck_buf, b_off),
                    1,
                    d_0_dec,
                );
            }
            return self.encodeRolloverChunkRecGen(cmd, enc);
        }

        // General L >= 2 RecGen schedule (PHOTON_SPEC §5.3 Step 1).
        if (cfg.local_swa_window > 0) {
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
            if (self.open_tokens_len < cfg.chunk_sizes[0]) return "recgen_intra_chunk";
        } else if (self.open_tokens_len < cfg.chunk_sizes[0]) {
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
            try self.encodeStepLocalDecoder(enc, 0, tok_emb, self.activeTokenRecSlice());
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
            return "recgen_intra_chunk";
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

            const top_scores_rec_l1: ?BufferSlice = if (self.recall_scores_readback != null and cfg.lightning_indexer_dim == 0)
                BufferSlice.whole(&self.recall_scores_readback.?)
            else
                null;
            try encodeEncoderStackWithAvgProbs(
                lin,
                enc,
                cfg,
                self.weights,
                0,
                self.weights.topEncoder(),
                self.decode_layout.tf,
                &self.decode_arena,
                &self.enc_kv[0],
                agg_slice,
                self.activeRecSlice(0),
                1,
                top_scores_rec_l1,
            );
            if (top_scores_rec_l1 != null) {
                self.recall_scores_pending_meta_g = self.enc_kv[0].len;
            } else if (cfg.lightning_indexer_dim > 0 and self.effective_sparse_recall_k > 0) {
                try self.encodeLightningIndexerTopStep(enc, self.activeRecSlice(0));
            }
            self.counters.encoder_invocations[0] += 1;
            self.counters.enc_decode_invocations[0] += 1;
            self.counters.cache_updates[0] += 1;
            self.counters.recgen_bottleneck_updates += 1;
            self.counters.recordCoarseMoE(cfg, true);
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

        const top_scores_rec: ?BufferSlice = if (self.recall_scores_readback != null and cfg.lightning_indexer_dim == 0)
            BufferSlice.whole(&self.recall_scores_readback.?)
        else
            null;
        try encodeEncoderStackWithAvgProbs(
            lin,
            enc,
            cfg,
            self.weights,
            top_lvl,
            self.weights.topEncoder(),
            self.decode_layout.tf,
            &self.decode_arena,
            &self.enc_kv[top_lvl],
            agg_slice,
            self.activeRecSlice(top_lvl),
            1,
            top_scores_rec,
        );
        if (top_scores_rec != null) {
            self.recall_scores_pending_meta_g = self.enc_kv[top_lvl].len;
        } else if (cfg.lightning_indexer_dim > 0 and self.effective_sparse_recall_k > 0) {
            try self.encodeLightningIndexerTopStep(enc, self.activeRecSlice(top_lvl));
        }
        self.counters.encoder_invocations[top_lvl] += 1;
        self.counters.enc_decode_invocations[top_lvl] += 1;
        self.counters.cache_updates[top_lvl] += 1;
        self.counters.recgen_bottleneck_updates += 1;
        self.counters.recordCoarseMoE(cfg, true);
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
            return self.prefillCore(self.retained_tokens.items, true);
        }

        if (tokens.len == 0) return;

        if (self.config.mode == .hier_gen_meta and self.meta_pending_len > self.open_tokens_len) {
            return error.UnsupportedMode;
        }

        self.counters.eos_hit = false;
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

        const tok = try self.sampler.sample(self.allocator, self.last_logits);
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
                },
                .needs_gpu = false,
            };
        }

        return .{
            .result = .{
                .token = tok,
                .is_eos = false,
                .position = pos,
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

    fn flushMtpDeferredState(
        self: *MetalSession,
        h_base_verify_idx: *?usize,
        logits_verify_idx: *?usize,
        cached_next_tok: *?u32,
        pending_rollover: *bool,
        verify_logits_f32: []const f32,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const vocab_size = cfg.vocab_size;
        const d = cfg.d0Dec();

        if (logits_verify_idx.*) |li| {
            @memcpy(self.last_logits, verify_logits_f32[li * vocab_size .. (li + 1) * vocab_size]);
            logits_verify_idx.* = null;
            cached_next_tok.* = null;
        }
        if (h_base_verify_idx.* != null or pending_rollover.*) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                if (h_base_verify_idx.*) |hi| {
                    const src = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.mtp_verify_h + @as(u64, @intCast(hi * d)) * @sizeOf(f32),
                    );
                    try encodeCopyFloats(self.kernels, &enc, src, self.activeTokenRecSlice(), 1, d);
                }
                if (pending_rollover.*) {
                    switch (self.config.mode) {
                        .hier_gen => _ = try self.encodeRolloverChunkEager(&cmd, &enc, .decode, true),
                        .hier_gen_meta => _ = try self.encodeRolloverChunkMeta(&cmd, &enc, true),
                        .rec_gen => _ = try self.encodeRolloverChunkRecGen(&cmd, &enc),
                    }
                }
                enc.end();
            }
            const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "mtp_sync_exit");
            self.recordCommandTiming(sample, false, 1);
            try self.finishDecodeStepPostSubmit();
            h_base_verify_idx.* = null;
            pending_rollover.* = false;
        }
    }

    /// Fused 1-CB lossless parallel MTP self-speculation loop on Apple Silicon Metal (ADR-0005).
    /// Folds any pending chunk rollover + Stage A (batched M=n_draft draft + GPU argmax) +
    /// Stage B (batched M=1+n_draft dec[1] verify + lm_head + GPU argmax) into ONE Metal
    /// CommandBuffer per verify step, with 0 lower-encoder dispatches in RecGen and exact
    /// bit-identical greedy parity to `--no-mtp`.
    fn generateMtpLoop(
        self: *MetalSession,
        allocator: std.mem.Allocator,
        options: GenerateOptions,
        emitted: *std.ArrayList(u32),
        captured_logits: *std.ArrayList(f32),
    ) RuntimeError!StopReason {
        const cfg = &self.weights.config;
        const d = cfg.d0Dec();
        const vocab_size = cfg.vocab_size;
        const c_1 = cfg.chunk_sizes[0];
        const k_heads: usize = @intCast(cfg.mtp_num_heads);

        const draft_logits_buf = &self.mtp_draft_logits.?;
        const verify_tokens_buf = &self.mtp_verify_tokens.?;
        const verify_argmax_buf = &self.mtp_verify_argmax.?;
        const verify_logits_buf = &self.mtp_verify_logits.?;

        const verify_tokens_u32 = try verify_tokens_buf.asSliceMut(u32);
        const verify_argmax_u32 = try verify_argmax_buf.asSliceConst(u32);
        const verify_logits_f32 = try verify_logits_buf.asSliceConst(f32);

        const mtp_z_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.mtp_z);
        const mtp_delta_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.mtp_delta);
        const mtp_draft_h_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.mtp_draft_h);
        const mtp_verify_embs_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.mtp_verify_embs);
        const mtp_verify_h_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.mtp_verify_h);

        var h_base_verify_idx: ?usize = null;
        var logits_verify_idx: ?usize = null;
        var cached_next_tok: ?u32 = null;
        var pending_rollover: bool = false;

        var stop_reason: StopReason = .max_tokens;
        while (emitted.items.len < options.max_new_tokens) {
            if (self.cancelled) {
                stop_reason = .cancelled;
                break;
            }
            if (self.counters.eos_hit) {
                stop_reason = .eos;
                break;
            }
            const cur_ingested: usize = @intCast(self.counters.tokens_ingested);
            if (cur_ingested >= self.config.max_context_tokens) {
                stop_reason = .context_limit;
                break;
            }

            const rem_new = options.max_new_tokens - emitted.items.len;
            const rem_ctx = self.config.max_context_tokens - cur_ingested;
            const max_extra_budget = @min(rem_new - 1, rem_ctx - 1);
            const eff_open_len: usize = if (pending_rollover) 0 else self.open_tokens_len;

            const max_extra_chunk: usize = if (cfg.local_swa_window > 0) blk: {
                const rem_chunk = c_1 - eff_open_len;
                break :blk if (rem_chunk > 1) rem_chunk - 1 else 0;
            } else blk: {
                const free_slots = (c_1 - 1) - eff_open_len;
                break :blk if (free_slots >= 2) free_slots - 1 else 0;
            };

            const n_draft = @min(k_heads, @min(max_extra_budget, max_extra_chunk));
            const can_inline_single_step = (cfg.local_swa_window > 0) and !(self.config.mode == .rec_gen and cfg.num_levels == 1);
            if (n_draft == 0 and !can_inline_single_step) {
                try self.flushMtpDeferredState(
                    &h_base_verify_idx,
                    &logits_verify_idx,
                    &cached_next_tok,
                    &pending_rollover,
                    verify_logits_f32,
                );
                if (options.capture_pre_sample_logits) {
                    try captured_logits.appendSlice(allocator, self.last_logits);
                }
                const step = try self.stepToken();
                try emitted.append(allocator, step.token);
                self.counters.mtp_verify_steps += 1;
                if (step.is_eos) {
                    stop_reason = .eos;
                    break;
                }
                continue;
            }

            // Sample base token `tok_curr` (using GPU-computed argmax when available).
            if (options.capture_pre_sample_logits) {
                const cur_logits = if (logits_verify_idx) |li|
                    verify_logits_f32[li * vocab_size .. (li + 1) * vocab_size]
                else
                    self.last_logits;
                try captured_logits.appendSlice(allocator, cur_logits);
            }
            const tok_curr = if (cached_next_tok) |t| t else try generation.sampleGreedy(self.last_logits);
            self.counters.tokens_emitted += 1;
            try emitted.append(allocator, tok_curr);

            const is_curr_eos = (!self.config.ignore_eos) and
                (if (self.config.eos_token_id) |eos| tok_curr == eos else false);
            if (is_curr_eos) {
                self.counters.eos_hit = true;
                self.counters.mtp_verify_steps += 1;
                stop_reason = .eos;
                break;
            }

            // If sparse recall is active and a pending rollover completes a meta-context boundary,
            // flush the rollover first so enc[L] scores are read back and top-K recall blocks are
            // selected BEFORE Stage B runs dec[1] on the new meta-context.
            if (self.effective_sparse_recall_k > 0 and pending_rollover and (cur_ingested % self.cum_strides[cfg.num_levels] == 0)) {
                try self.flushMtpDeferredState(
                    &h_base_verify_idx,
                    &logits_verify_idx,
                    &cached_next_tok,
                    &pending_rollover,
                    verify_logits_f32,
                );
            }

            // Stage A + Stage B (+ optional folded rollover) in ONE Metal CommandBuffer!
            const m_verify = 1 + n_draft;
            verify_tokens_u32[0] = tok_curr;

            const prev_swa_written = self.swa_tokens_written;
            const prev_dec0_len = self.dec_kv[0].len;
            const lin = self.decodeLinearContext();

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();

                // Optional folded chunk rollover from previous step (W > 0, L >= 2 only).
                if (pending_rollover) {
                    switch (self.config.mode) {
                        .hier_gen => _ = try self.encodeRolloverChunkEager(&cmd, &enc, .decode, true),
                        .hier_gen_meta => _ = try self.encodeRolloverChunkMeta(&cmd, &enc, true),
                        .rec_gen => _ = try self.encodeRolloverChunkRecGen(&cmd, &enc),
                    }
                    enc.memoryBarrier();
                    pending_rollover = false;
                }

                const h_base_slice = if (h_base_verify_idx) |hi|
                    BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.mtp_verify_h + @as(u64, @intCast(hi * d)) * @sizeOf(f32),
                    )
                else
                    self.activeTokenRecSlice();

                // Save `h_base` for L == 1 RecGen open_bottleneck capture before `mtp_verify_h` is overwritten.
                if (self.config.mode == .rec_gen and cfg.num_levels == 1) {
                    const b_off = @as(u64, @intCast(self.open_bottleneck_len * d)) * @sizeOf(f32);
                    try encodeCopyFloats(
                        self.kernels,
                        &enc,
                        h_base_slice,
                        BufferSlice.at(&self.open_bottleneck.?, b_off),
                        1,
                        d,
                    );
                }

                // Stage A: Parallel Prefix-Conditioned Draft (`M = n_draft`, skipped when `n_draft == 0`)
                if (n_draft > 0) {
                    try self.kernels.encodeMtpConcat(&enc, h_base_slice, self.activeConvSlice(0), mtp_z_slice, d);
                    enc.memoryBarrier();

                    for (0..n_draft) |hi| {
                        const delta_row = BufferSlice.at(
                            &self.decode_arena,
                            self.decode_layout.mtp_delta + @as(u64, @intCast(hi * d)) * @sizeOf(f32),
                        );
                        try lin.encodeLinear(&enc, mtp_z_slice, self.weights.mtpHeadProj(hi), null, delta_row, 1, d, 2 * d);
                    }
                    enc.memoryBarrier();

                    try self.kernels.encodeAddRowBroadcast(&enc, mtp_delta_slice, h_base_slice, mtp_delta_slice, n_draft, d);
                    enc.memoryBarrier();

                    try self.kernels.encodeRmsNorm(
                        &enc,
                        mtp_delta_slice,
                        self.weights.decoder(0).finalNorm(),
                        mtp_draft_h_slice,
                        n_draft,
                        d,
                        cfg.norm_eps,
                    );
                    enc.memoryBarrier();

                    try lin.encodeLinear(
                        &enc,
                        mtp_draft_h_slice,
                        self.weights.lmHeadWeight(),
                        null,
                        BufferSlice.whole(draft_logits_buf),
                        n_draft,
                        vocab_size,
                        d,
                    );
                    enc.memoryBarrier();

                    // Write drafted tokens `[d_1 .. d_{n_draft}]` directly into `verify_tokens[1 .. 1 + n_draft]`.
                    try self.kernels.encodeArgmaxRows(
                        &enc,
                        BufferSlice.whole(draft_logits_buf),
                        BufferSlice.whole(verify_tokens_buf),
                        n_draft,
                        vocab_size,
                        1,
                    );
                    enc.memoryBarrier();
                }

                // Stage B: 1-Pass Batched Verify (`M = 1 + n_draft`) through `dec[1]` + `lm_head` + GPU argmax.
                try self.kernels.encodeEmbedLookup(
                    &enc,
                    BufferSlice.whole(verify_tokens_buf),
                    self.weights.decEmbed(),
                    mtp_verify_embs_slice,
                    m_verify,
                    vocab_size,
                    d,
                );
                enc.memoryBarrier();

                if (cfg.local_swa_window > 0) {
                    try self.encodeStepSwaDec0TokensBatch(&enc, mtp_verify_embs_slice, m_verify, mtp_verify_h_slice);
                } else {
                    try encodeTransformerStack(
                        lin,
                        &enc,
                        cfg,
                        self.weights.decoder(0),
                        self.decode_layout.tf,
                        &self.decode_arena,
                        &self.dec_kv[0],
                        mtp_verify_embs_slice,
                        mtp_verify_h_slice,
                        m_verify,
                    );
                }

                try lin.encodeLinear(
                    &enc,
                    mtp_verify_h_slice,
                    self.weights.lmHeadWeight(),
                    null,
                    BufferSlice.whole(verify_logits_buf),
                    m_verify,
                    vocab_size,
                    d,
                );
                enc.memoryBarrier();

                try self.kernels.encodeArgmaxRows(
                    &enc,
                    BufferSlice.whole(verify_logits_buf),
                    BufferSlice.whole(verify_argmax_buf),
                    m_verify,
                    vocab_size,
                    0,
                );
                enc.end();
            }

            const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "mtp_draft_verify");
            self.recordCommandTiming(sample, false, 1);

            // Stage C: Exact lossless acceptance & rollback (reads only `1 + n_draft` u32s!).
            for (0..n_draft) |hi| {
                if (verify_tokens_u32[1 + hi] >= vocab_size) return error.NonFiniteLogits;
            }
            for (0..m_verify) |mi| {
                if (verify_argmax_u32[mi] >= vocab_size) return error.NonFiniteLogits;
            }

            self.counters.mtp_verify_steps += 1;
            self.counters.mtp_draft_tokens += @intCast(n_draft);
            for (0..n_draft) |hi| self.counters.mtp_head_drafts[hi] += 1;

            var n_accepted: usize = 0;
            for (0..n_draft) |j| {
                const v_tok = verify_argmax_u32[j];
                const is_v_eos = (!self.config.ignore_eos) and
                    (if (self.config.eos_token_id) |eos| v_tok == eos else false);
                if (v_tok == verify_tokens_u32[1 + j] and !is_v_eos) {
                    if (options.capture_pre_sample_logits) {
                        try captured_logits.appendSlice(
                            allocator,
                            verify_logits_f32[j * vocab_size .. (j + 1) * vocab_size],
                        );
                    }
                    self.counters.tokens_emitted += 1;
                    try emitted.append(allocator, v_tok);
                    self.counters.mtp_head_accepted[j] += 1;
                    n_accepted += 1;
                } else {
                    break;
                }
            }
            self.counters.mtp_accepted_tokens += @intCast(n_accepted);

            const n_ingested = 1 + n_accepted;
            const last_idx = n_ingested - 1;

            for (0..n_ingested) |i| {
                const tok = verify_tokens_u32[i];
                if (self.config.mode == .rec_gen and self.config.retain_encoder_for_multiturn and !self.lower_encoders_released) {
                    try self.retained_tokens.append(self.allocator, tok);
                }
                if (self.effective_sparse_recall_k > 0) {
                    try self.history_tokens.append(self.allocator, tok);
                }
                self.open_tokens[self.open_tokens_len] = tok;
                self.open_tokens_len += 1;
                if (self.config.mode == .hier_gen_meta) {
                    self.meta_pending_tokens[self.meta_pending_len] = tok;
                    self.meta_pending_len += 1;
                }
                self.counters.tokens_ingested += 1;
            }

            if (cfg.local_swa_window > 0) {
                self.swa_tokens_written = prev_swa_written + n_ingested;
                self.swa_kv.?.len = @min(self.swa_tokens_written, @as(usize, cfg.local_swa_window) + 1);
            } else {
                self.dec_kv[0].len = prev_dec0_len + n_ingested;
            }
            self.counters.decoder_local_steps[0] += @intCast(n_ingested);

            logits_verify_idx = last_idx;
            cached_next_tok = verify_argmax_u32[last_idx];

            if (self.config.mode == .rec_gen and cfg.num_levels == 1) {
                // `open_bottleneck[prev]` already received `h_base` above; copy `verify_h[0..n_accepted]`
                // for accepted draft tokens + sync `activeTokenRecSlice()` + optional rollover.
                const prev_b_len = self.open_bottleneck_len;
                self.open_bottleneck_len = prev_b_len + n_ingested;
                const do_roll = (self.open_tokens_len == c_1);
                var sync_cmd = try self.device.beginCommandBuffer();
                defer sync_cmd.deinit();
                {
                    var sync_enc = try sync_cmd.beginComputeEncoderConcurrent();
                    errdefer sync_enc.end();
                    if (n_accepted > 0) {
                        const b_off = @as(u64, @intCast((prev_b_len + 1) * d)) * @sizeOf(f32);
                        try encodeCopyFloats(
                            self.kernels,
                            &sync_enc,
                            mtp_verify_h_slice,
                            BufferSlice.at(&self.open_bottleneck.?, b_off),
                            n_accepted,
                            d,
                        );
                    }
                    const last_h_src = BufferSlice.at(
                        &self.decode_arena,
                        self.decode_layout.mtp_verify_h + @as(u64, @intCast(last_idx * d)) * @sizeOf(f32),
                    );
                    try encodeCopyFloats(self.kernels, &sync_enc, last_h_src, self.activeTokenRecSlice(), 1, d);
                    if (do_roll) {
                        _ = try self.encodeRolloverChunkRecGen(&sync_cmd, &sync_enc);
                    }
                    sync_enc.end();
                }
                const sync_sample = try PhotonKernelLib.submitAndProfile(&sync_cmd, &self.profiler, "mtp_l1_sync");
                self.recordCommandTiming(sync_sample, false, 1);
                try self.finishDecodeStepPostSubmit();
                h_base_verify_idx = null;
                pending_rollover = false;
            } else {
                h_base_verify_idx = last_idx;
                pending_rollover = (self.open_tokens_len == c_1);
            }
        }

        // Flush final `last_logits`, `active_token_rec`, and any pending rollover before returning.
        try self.flushMtpDeferredState(
            &h_base_verify_idx,
            &logits_verify_idx,
            &cached_next_tok,
            &pending_rollover,
            verify_logits_f32,
        );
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

        var stop_reason: StopReason = .max_tokens;
        const use_mtp = cfg.mtp_num_heads > 0 and
            self.config.enable_mtp and
            self.config.sampling.mode == .greedy;

        if (use_mtp) {
            stop_reason = try self.generateMtpLoop(allocator, options, &emitted, &captured_logits);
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
        return if (self.swa_kv) |*skv| skv.logicalBytes() else 0;
    }

    pub fn swaKvAllocatedBytes(self: *const MetalSession) u64 {
        return if (self.swa_kv) |*skv| skv.allocatedBytes() else 0;
    }

    pub fn effectiveSparseRecallK(self: *const MetalSession) u32 {
        return self.effective_sparse_recall_k;
    }

    pub fn indexerRoutingMode(self: *const MetalSession) []const u8 {
        return if (self.weights.config.lightning_indexer_dim > 0) "lightning" else "enc_attn";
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
        if (self.swa_kv) |*skv| total += skv.logicalBytes();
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
        if (self.swa_kv) |*skv| total += skv.allocatedBytes();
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
    if (effective_recall_k > 0 and cfg.local_swa_window == 0) return error.InvalidHyperparameter;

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
    const trace_max_elig: usize = if (effective_recall_k > 0 and cfg.local_swa_window > 0 and trace_num_tokens > 0 and q_counts[num_levels] > 0)
        photon.ops.eligibleRecallBlockCount(trace_num_metas - 1, meta_stride, cfg.local_swa_window)
    else
        0;
    const use_trace_recall = trace_max_elig > 0;
    const use_trace_indexer = use_trace_recall and cfg.lightning_indexer_dim > 0;
    const max_stack_seq = @max(@max(q_counts[1], max_local_win), if (use_trace_recall) trace_max_elig * meta_stride else 0);

    var owned_int8: ?Int8KernelLib = if (weights.precision.isQuantizedI8())
        try Int8KernelLib.init(device)
    else
        null;
    defer if (owned_int8) |*ik| ik.deinit();

    var scratch_planner = ArenaPlanner{};
    const tf_layout = try TransformerScratchLayout.reserve(&scratch_planner, cfg, max_stack_seq);
    const chunk_norm_off = try scratch_planner.reserveFloats(max_chunk_norm_elems);
    const local_in_off = try scratch_planner.reserveFloats(max_local_win * d_model);
    const local_out_off = try scratch_planner.reserveFloats(max_local_win * d_model);
    const swa_trace_layout: ?SwaBatchedScratchLayout = if (cfg.local_swa_window > 0)
        try SwaBatchedScratchLayout.reserve(&scratch_planner, cfg, n_counts[1] * cfg.prefix_lens[0], seq_len - 1)
    else
        null;
    const trace_idx_q_off: u64 = if (use_trace_indexer)
        try scratch_planner.reserveFloats(q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)))
    else
        0;
    const trace_idx_k_off: u64 = if (use_trace_indexer)
        try scratch_planner.reserveFloats(q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim)))
    else
        0;
    const need_f16 = weights.precision == .i8_row_f16;
    const f16_scratch_off = if (need_f16) blk: {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
        const max_conv_in = n_counts[1] * d_model;
        const max_lm_in = seq_len * d_0_dec;
        const max_swa_rows: usize = if (cfg.local_swa_window > 0) @max(n_counts[1] * cfg.prefix_lens[0], seq_len - 1) else 0;
        const max_f16_elems = @max(
            @max(max_stack_seq, max_swa_rows) * max_layer_in,
            @max(max_chunk_norm_elems, @max(max_conv_in, max_lm_in)),
        );
        break :blk try scratch_planner.reserveHalfs(max_f16_elems);
    } else 0;

    var scratch_buf = try device.allocPrivate(scratch_planner.totalBytes());
    defer scratch_buf.deinit();

    var shared_kv = try MetalKvCache.init(device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, max_stack_seq);
    defer shared_kv.deinit();

    const trace_lin = LinearContext{
        .kernels = kernels,
        .int8 = if (owned_int8) |*ik| ik else null,
        .precision = weights.precision,
        .f16_scratch = if (need_f16) BufferSlice.at(&scratch_buf, f16_scratch_off) else null,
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
        const top_scores_slice: ?BufferSlice = if (lvl == top_lvl and trace_scores_buf != null and !use_trace_indexer)
            BufferSlice.whole(&trace_scores_buf.?)
        else
            null;
        try encodeEncoderStackWithAvgProbs(
            trace_lin,
            &enc,
            cfg,
            weights,
            lvl,
            try weights.encoder(lvl),
            tf_layout,
            &scratch_buf,
            &shared_kv,
            agg_slice,
            enc_slice,
            num_full,
            top_scores_slice,
        );
        if (lvl == top_lvl and use_trace_indexer and trace_scores_buf != null) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const d_h_idx: usize = d_idx / h_idx;
            const idx_q_slice = BufferSlice.at(&scratch_buf, trace_idx_q_off);
            const idx_k_slice = BufferSlice.at(&scratch_buf, trace_idx_k_off);
            try kernels.encodeLinear(&enc, enc_slice, weights.indexerWQ().?, null, idx_q_slice, num_full, d_idx, d_model);
            try kernels.encodeLinear(&enc, enc_slice, weights.indexerWK().?, null, idx_k_slice, num_full, d_idx, d_model);
            enc.memoryBarrier();
            try kernels.encodeLightningIndexerScores(
                &enc,
                idx_q_slice,
                idx_k_slice,
                weights.indexerWHead().?,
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

        trace_recall_kv = try MetalKvCache.init(device, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, trace_max_elig * meta_stride);

        cmd.deinit();
        cmd = try device.beginCommandBuffer();
        enc = try cmd.beginComputeEncoder();
        enc_active = true;

        try encodeMaterializeRecallBlocks(
            trace_lin,
            &enc,
            cfg,
            weights.decoder(0),
            tf_layout,
            &scratch_buf,
            edec_slice,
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

        if (lvl == 0 and cfg.local_swa_window > 0) {
            const num_tokens = seq_len - 1;
            const num_active_chunks: usize = if (num_tokens == 0) 1 else ((num_tokens - 1) / c_l) + 1;
            const dec0_p0 = BufferSlice.at(&out_buf, dec_offs[0]);
            const dec0_toks = BufferSlice.at(&out_buf, dec_offs[0] + @as(u64, @intCast(d_0_dec)) * @sizeOf(f32));
            try encodeSwaDecoderStackBatchedWithRecall(
                trace_lin,
                &enc,
                cfg,
                dec_w,
                swa_trace_layout.?,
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
                try encodeTransformerStack(
                    trace_lin,
                    &enc,
                    cfg,
                    dec_w,
                    tf_layout,
                    &scratch_buf,
                    &shared_kv,
                    local_in_slice,
                    local_out_slice,
                    local_win,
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
