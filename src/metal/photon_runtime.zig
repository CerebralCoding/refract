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
pub const router_p5 = @import("photon_router_p5.zig");
pub const cache_p5 = @import("photon_cache_policy_p5.zig");
const memory_telemetry = @import("memory_telemetry.zig");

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
pub const SparseRouterMode = generation.SparseRouterMode;
pub const Phase5OracleMode = generation.session.Phase5OracleMode;
pub const Phase5PrefillMode = generation.session.Phase5PrefillMode;
pub const Phase5RouterMode = generation.session.Phase5RouterMode;
pub const Phase5CachePolicy = generation.session.Phase5CachePolicy;
pub const Phase6OracleIntervention = generation.session.Phase6OracleIntervention;
pub const OracleAuditState = generation.session.OracleAuditState;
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
    router_p5.RouterError ||
    cache_p5.CachePolicyError ||
    std.mem.Allocator.Error;

pub const SLICE_ALIGN: u64 = 16;
pub const METAL_BUFFER_PAGE_BYTES: u64 = 16 * 1024;
pub const SWA_PREFILL_TILE_TOKENS: usize = 2048;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn checkedAlignUp(val: u64, alignment: u64) RuntimeError!u64 {
    std.debug.assert(alignment > 0 and (alignment & (alignment - 1)) == 0);
    if (val == 0) return 0;
    const added = std.math.add(u64, val, alignment - 1) catch return error.ByteSizeOverflow;
    return added & ~(alignment - 1);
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

/// Checked layout for a `MetalKvCache` buffer, shared identically by both capacity planners
/// and `MetalKvCache.initCompactWithPrecision`.
pub const MetalKvCacheLayout = struct {
    active_layers: usize = 0,
    n_kv_heads: usize = 0,
    head_dim: usize = 0,
    capacity: usize = 0,
    precision: KvPrecision = .f32,
    raw_logical_bytes: u64 = 0,
    layer_bytes: u64 = 0,
    v_base_offset: u64 = 0,
    scale_layer_bytes: u64 = 0,
    k_scales_offset: u64 = 0,
    v_scales_offset: u64 = 0,
    total_logical_capacity_bytes: u64 = 0,
    estimated_allocated_bytes: u64 = 0,

    pub fn compute(
        active_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        precision: KvPrecision,
    ) RuntimeError!MetalKvCacheLayout {
        const kv_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.ShapeOverflow;
        const per_layer_elems = std.math.mul(usize, capacity, kv_dim) catch return error.ShapeOverflow;

        if (active_layers == 0 or capacity == 0 or n_kv_heads == 0 or head_dim == 0) {
            return .{
                .active_layers = active_layers,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .capacity = capacity,
                .precision = precision,
            };
        }

        const active_layers_u64: u64 = @intCast(active_layers);
        if (precision == .f32) {
            const layer_bytes = try checkedFloatBytes(per_layer_elems);
            const k_total_bytes = std.math.mul(u64, active_layers_u64, layer_bytes) catch return error.ByteSizeOverflow;
            const v_base_offset = try checkedAlignUp(k_total_bytes, SLICE_ALIGN);
            const total_logical = std.math.add(u64, v_base_offset, k_total_bytes) catch return error.ByteSizeOverflow;
            const raw_logical = std.math.mul(u64, 2, k_total_bytes) catch return error.ByteSizeOverflow;
            const est_alloc = try checkedAlignUp(total_logical, METAL_BUFFER_PAGE_BYTES);
            return .{
                .active_layers = active_layers,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .capacity = capacity,
                .precision = .f32,
                .raw_logical_bytes = raw_logical,
                .layer_bytes = layer_bytes,
                .v_base_offset = v_base_offset,
                .scale_layer_bytes = 0,
                .k_scales_offset = 0,
                .v_scales_offset = 0,
                .total_logical_capacity_bytes = total_logical,
                .estimated_allocated_bytes = est_alloc,
            };
        }

        // Symmetric per-token-per-head INT8:
        // `[active_layers, capacity, n_kv_heads, head_dim]` i8 + `[active_layers, capacity, n_kv_heads]` f32 scales.
        // Raw unaligned bytes: `M_i8 = 2 * L_a * capacity * H_kv * (d_h + 4)`.
        const raw_q_layer_bytes: u64 = @intCast(per_layer_elems);
        const layer_bytes = try checkedAlignUp(raw_q_layer_bytes, SLICE_ALIGN);
        const k_total_bytes = std.math.mul(u64, active_layers_u64, layer_bytes) catch return error.ByteSizeOverflow;
        const v_base_offset = try checkedAlignUp(k_total_bytes, SLICE_ALIGN);
        const kv_end = std.math.add(u64, v_base_offset, k_total_bytes) catch return error.ByteSizeOverflow;
        const k_scales_offset = try checkedAlignUp(kv_end, SLICE_ALIGN);

        const scale_elems = std.math.mul(usize, capacity, n_kv_heads) catch return error.ShapeOverflow;
        const raw_scale_bytes = try checkedFloatBytes(scale_elems);
        const scale_layer_bytes = try checkedAlignUp(raw_scale_bytes, SLICE_ALIGN);
        const scales_total = std.math.mul(u64, active_layers_u64, scale_layer_bytes) catch return error.ByteSizeOverflow;
        const k_scales_end = std.math.add(u64, k_scales_offset, scales_total) catch return error.ByteSizeOverflow;
        const v_scales_offset = try checkedAlignUp(k_scales_end, SLICE_ALIGN);
        const total_logical = std.math.add(u64, v_scales_offset, scales_total) catch return error.ByteSizeOverflow;

        const raw_q_total = std.math.mul(u64, active_layers_u64, raw_q_layer_bytes) catch return error.ByteSizeOverflow;
        const raw_s_total = std.math.mul(u64, active_layers_u64, raw_scale_bytes) catch return error.ByteSizeOverflow;
        const raw_half = std.math.add(u64, raw_q_total, raw_s_total) catch return error.ByteSizeOverflow;
        const raw_logical = std.math.mul(u64, 2, raw_half) catch return error.ByteSizeOverflow;
        const est_alloc = try checkedAlignUp(total_logical, METAL_BUFFER_PAGE_BYTES);

        return .{
            .active_layers = active_layers,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .capacity = capacity,
            .precision = .i8,
            .raw_logical_bytes = raw_logical,
            .layer_bytes = layer_bytes,
            .v_base_offset = v_base_offset,
            .scale_layer_bytes = scale_layer_bytes,
            .k_scales_offset = k_scales_offset,
            .v_scales_offset = v_scales_offset,
            .total_logical_capacity_bytes = total_logical,
            .estimated_allocated_bytes = est_alloc,
        };
    }
};

/// Input specification for planning the bounded `.compressed_kv_int8` subsystem against a byte cap.
pub const CompressedKvCapSpec = struct {
    active_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    max_ctx_blks: usize,
    max_k_slots: usize,
    max_write_slots: usize,
    cap_bytes: u64,
    max_buffer_length: u64 = std.math.maxInt(u64),
};

/// Complete checked capacity plan for `.compressed_kv_int8` (payload + GPU slot buffers + host directory).
/// Both `MetalSession.init` and capacity tests use this single source of truth.
pub const CompressedKvSubsystemPlan = struct {
    cap_bytes: u64 = 0,
    slot_cap: usize = 0,
    tokens_cap: usize = 0,
    cap_rejected: bool = false,
    kv_layout: MetalKvCacheLayout = .{},
    payload_raw_bytes: u64 = 0,
    payload_logical_bytes: u64 = 0,
    payload_allocated_bytes: u64 = 0,
    src_slots_logical_bytes: u64 = 0,
    dst_slots_logical_bytes: u64 = 0,
    write_slots_logical_bytes: u64 = 0,
    aux_logical_bytes: u64 = 0,
    aux_allocated_bytes: u64 = 0,
    directory_bytes: u64 = 0,
    subsystem_logical_bytes: u64 = 0,
    subsystem_gpu_allocated_bytes: u64 = 0,
    subsystem_allocated_bytes: u64 = 0,
    one_block_payload_raw_bytes: u64 = 0,
    one_block_subsystem_bytes: u64 = 0,
};

pub fn planCompressedKvForSlots(spec: CompressedKvCapSpec, slot_cap: usize) RuntimeError!CompressedKvSubsystemPlan {
    if (slot_cap == 0 or spec.active_layers == 0 or spec.block_size == 0 or spec.n_kv_heads == 0 or spec.head_dim == 0) {
        return .{ .cap_bytes = spec.cap_bytes };
    }
    const tokens_cap = std.math.mul(usize, slot_cap, spec.block_size) catch return error.ShapeOverflow;
    const kv_layout = try MetalKvCacheLayout.compute(
        spec.active_layers,
        spec.n_kv_heads,
        spec.head_dim,
        tokens_cap,
        .i8,
    );
    const max_k_slots = @max(spec.max_k_slots, 1);
    const max_write_slots = @max(spec.max_write_slots, 1);
    const src_logical = std.math.mul(u64, @intCast(max_k_slots), @sizeOf(u32)) catch return error.ByteSizeOverflow;
    const dst_logical = std.math.mul(u64, @intCast(max_k_slots), @sizeOf(u32)) catch return error.ByteSizeOverflow;
    const write_logical = std.math.mul(u64, @intCast(max_write_slots), @sizeOf(u32)) catch return error.ByteSizeOverflow;
    const src_alloc = try checkedAlignUp(src_logical, METAL_BUFFER_PAGE_BYTES);
    const dst_alloc = try checkedAlignUp(dst_logical, METAL_BUFFER_PAGE_BYTES);
    const write_alloc = try checkedAlignUp(write_logical, METAL_BUFFER_PAGE_BYTES);

    const aux_logical_ab = std.math.add(u64, src_logical, dst_logical) catch return error.ByteSizeOverflow;
    const aux_logical = std.math.add(u64, aux_logical_ab, write_logical) catch return error.ByteSizeOverflow;
    const aux_alloc_ab = std.math.add(u64, src_alloc, dst_alloc) catch return error.ByteSizeOverflow;
    const aux_alloc = std.math.add(u64, aux_alloc_ab, write_alloc) catch return error.ByteSizeOverflow;

    const dir_bytes = try CompressedKvBlockIndex.directoryBytesForSlots(slot_cap);
    const sub_logical_gpu = std.math.add(u64, kv_layout.total_logical_capacity_bytes, aux_logical) catch return error.ByteSizeOverflow;
    const sub_logical = std.math.add(u64, sub_logical_gpu, dir_bytes) catch return error.ByteSizeOverflow;
    const sub_gpu_alloc = std.math.add(u64, kv_layout.estimated_allocated_bytes, aux_alloc) catch return error.ByteSizeOverflow;
    const sub_alloc = std.math.add(u64, sub_gpu_alloc, dir_bytes) catch return error.ByteSizeOverflow;

    return .{
        .cap_bytes = spec.cap_bytes,
        .slot_cap = slot_cap,
        .tokens_cap = tokens_cap,
        .cap_rejected = false,
        .kv_layout = kv_layout,
        .payload_raw_bytes = kv_layout.raw_logical_bytes,
        .payload_logical_bytes = kv_layout.total_logical_capacity_bytes,
        .payload_allocated_bytes = kv_layout.estimated_allocated_bytes,
        .src_slots_logical_bytes = src_logical,
        .dst_slots_logical_bytes = dst_logical,
        .write_slots_logical_bytes = write_logical,
        .aux_logical_bytes = aux_logical,
        .aux_allocated_bytes = aux_alloc,
        .directory_bytes = dir_bytes,
        .subsystem_logical_bytes = sub_logical,
        .subsystem_gpu_allocated_bytes = sub_gpu_alloc,
        .subsystem_allocated_bytes = sub_alloc,
    };
}

/// Sizes compressed-KV block capacity `C in [0, spec.max_ctx_blks]` via exact monotonic binary search.
/// Fail-closed: if `cap_bytes == 0` or `C = 1` does not fit within `cap_bytes` (including alignment,
/// 16 KiB Metal page rounding, slot buffers, and directory), returns `slot_cap = 0` with zero bytes allocated.
pub fn planCompressedKvSubsystem(spec: CompressedKvCapSpec) CompressedKvSubsystemPlan {
    var empty = CompressedKvSubsystemPlan{ .cap_bytes = spec.cap_bytes };
    if (spec.active_layers == 0 or spec.block_size == 0 or spec.n_kv_heads == 0 or spec.head_dim == 0 or spec.max_ctx_blks == 0) {
        return empty;
    }

    const one_plan = planCompressedKvForSlots(spec, 1) catch {
        empty.cap_rejected = (spec.cap_bytes > 0);
        return empty;
    };
    empty.one_block_payload_raw_bytes = one_plan.payload_raw_bytes;
    empty.one_block_subsystem_bytes = one_plan.subsystem_allocated_bytes;

    if (spec.cap_bytes == 0) {
        return empty;
    }

    const fits = struct {
        fn check(s: CompressedKvCapSpec, c: usize) bool {
            const p = planCompressedKvForSlots(s, c) catch return false;
            if (p.payload_logical_bytes > s.max_buffer_length) return false;
            if (p.src_slots_logical_bytes > s.max_buffer_length or
                p.dst_slots_logical_bytes > s.max_buffer_length or
                p.write_slots_logical_bytes > s.max_buffer_length)
            {
                return false;
            }
            return p.subsystem_allocated_bytes <= s.cap_bytes;
        }
    }.check;

    if (!fits(spec, 1)) {
        empty.cap_rejected = true;
        return empty;
    }

    var lo: usize = 1;
    var hi: usize = spec.max_ctx_blks;
    if (fits(spec, hi)) {
        lo = hi;
    } else {
        while (lo < hi) {
            const mid = lo + (hi - lo + 1) / 2;
            if (fits(spec, mid)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
    }

    var best = planCompressedKvForSlots(spec, lo) catch unreachable;
    best.one_block_payload_raw_bytes = one_plan.payload_raw_bytes;
    best.one_block_subsystem_bytes = one_plan.subsystem_allocated_bytes;
    return best;
}

/// Private GPU KV cache for one PHOTON Transformer stack (`[active_layers, capacity, n_kv_heads, head_dim]`).
/// Tracks active logical length `len <= capacity` and reports logical vs allocated GPU bytes separately.
/// Supports exact FP32 (`.f32`, default), symmetric per-token-per-head INT8 (`.i8`, ADR-0003),
/// and compact full-attention-only layout when `gdn_mask != 0` (Phase III §6.3: 0 KV slots for GDN layers).
pub const MetalKvCache = struct {
    n_layers: usize,
    active_layers: usize,
    is_compact: bool = false,
    layer_slot: [64]i8 = @splat(-1),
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
        return initCompactWithPrecision(device, n_layers, 0, n_kv_heads, head_dim, capacity, .f32);
    }

    pub fn initCompact(
        device: *Device,
        n_layers: usize,
        gdn_mask: u64,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) RuntimeError!MetalKvCache {
        return initCompactWithPrecision(device, n_layers, gdn_mask, n_kv_heads, head_dim, capacity, .f32);
    }

    pub fn initWithPrecision(
        device: *Device,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        precision: KvPrecision,
    ) RuntimeError!MetalKvCache {
        return initCompactWithPrecision(device, n_layers, 0, n_kv_heads, head_dim, capacity, precision);
    }

    pub fn initCompactWithPrecision(
        device: *Device,
        n_layers: usize,
        gdn_mask: u64,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        precision: KvPrecision,
    ) RuntimeError!MetalKvCache {
        var layer_slot: [64]i8 = @splat(-1);
        var active_layers: usize = n_layers;
        const is_compact = (gdn_mask != 0);
        if (is_compact) {
            active_layers = 0;
            for (0..n_layers) |li| {
                if (li < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(li))) != 0)) {
                    layer_slot[li] = -1;
                } else {
                    if (li < 64) layer_slot[li] = @intCast(active_layers);
                    active_layers += 1;
                }
            }
        }

        const layout = try MetalKvCacheLayout.compute(active_layers, n_kv_heads, head_dim, capacity, precision);

        var cache = MetalKvCache{
            .n_layers = n_layers,
            .active_layers = active_layers,
            .is_compact = is_compact,
            .layer_slot = layer_slot,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .capacity = capacity,
            .len = 0,
            .precision = precision,
            .layer_bytes = layout.layer_bytes,
            .v_base_offset = layout.v_base_offset,
            .scale_layer_bytes = layout.scale_layer_bytes,
            .k_scales_offset = layout.k_scales_offset,
            .v_scales_offset = layout.v_scales_offset,
            .total_logical_capacity_bytes = layout.total_logical_capacity_bytes,
            .buf = null,
        };
        try cache.ensureAllocated(device);
        return cache;
    }

    pub fn ensureAllocated(self: *MetalKvCache, device: *Device) RuntimeError!void {
        if (self.capacity == 0 or self.active_layers == 0 or self.total_logical_capacity_bytes == 0 or self.buf != null) return;
        self.buf = try device.allocPrivate(@intCast(self.total_logical_capacity_bytes));
        self.len = 0;
    }

    pub fn hasLayer(self: *const MetalKvCache, layer_idx: usize) bool {
        if (layer_idx >= self.n_layers) return false;
        if (!self.is_compact) return true;
        return layer_idx < 64 and self.layer_slot[layer_idx] >= 0;
    }

    pub fn slotForLayer(self: *const MetalKvCache, layer_idx: usize) usize {
        std.debug.assert(layer_idx < self.n_layers);
        if (!self.is_compact) return layer_idx;
        std.debug.assert(layer_idx < 64 and self.layer_slot[layer_idx] >= 0);
        return @intCast(self.layer_slot[layer_idx]);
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
        const layers_u64: u64 = @intCast(self.active_layers);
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
        const slot = self.slotForLayer(layer_idx);
        const b = if (self.buf) |*buf_ref| buf_ref else return error.KvCacheOverflow;
        const off = @as(u64, @intCast(slot)) * self.layer_bytes;
        if (self.precision == .i8) {
            const s_off = @as(u64, @intCast(slot)) * self.scale_layer_bytes;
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
    ) RuntimeError!void {
        if (!self.needs_zero or self.gdn_layer_count == 0) return;
        const b = if (self.buf) |*buf_ref| buf_ref else return error.KvCacheOverflow;
        for (0..self.gdn_layer_count) |slot| {
            const base = @as(u64, @intCast(slot)) * self.layer_stride_bytes;
            if (self.conv_elems > 0) {
                try kernels.encodeZeroF32(enc, BufferSlice.at(b, base), self.conv_elems);
            }
            if (self.ssm_elems > 0) {
                try kernels.encodeZeroF32(enc, BufferSlice.at(b, base + self.conv_bytes_aligned), self.ssm_elems);
            }
        }
        enc.memoryBarrier();
        self.needs_zero = false;
    }
};

fn encodeZeroFloats(
    kernels: *const PhotonKernelLib,
    enc: *ComputeEncoder,
    dst: BufferSlice,
    elems: usize,
) RuntimeError!void {
    if (elems == 0) return;
    try kernels.encodeZeroF32(enc, dst, elems);
    enc.memoryBarrier();
}

pub const RecallSlotLoc = union(enum) {
    slot: u32,
    scratch: void,
};

pub const RecallSlotMoveOp = struct {
    src: RecallSlotLoc,
    dst: RecallSlotLoc,
};

/// Computes a cycle-safe sequence of single-block copy operations that rearranges resident recall
/// slots according to `reuse_src_slot[dst] = old_slot` using at most 1 block of scratch.
pub fn planRecallSlotMoves(
    reuse_src_slot: []const ?usize,
    out_ops: []RecallSlotMoveOp,
) usize {
    const n = reuse_src_slot.len;
    std.debug.assert(n <= photon.MAX_SPARSE_RECALL_K);
    var pending: [photon.MAX_SPARSE_RECALL_K]?usize = @splat(null);
    var remaining: usize = 0;
    for (reuse_src_slot, 0..) |src_opt, dst| {
        if (src_opt) |old| {
            if (old != dst) {
                pending[dst] = old;
                remaining += 1;
            }
        }
    }

    var op_count: usize = 0;
    while (remaining > 0) {
        var progressed = false;
        for (0..n) |dst| {
            const src = pending[dst] orelse continue;
            var dst_is_needed = false;
            for (0..n) |other| {
                if (other == dst) continue;
                if (pending[other]) |other_src| {
                    if (other_src == dst) {
                        dst_is_needed = true;
                        break;
                    }
                }
            }
            if (!dst_is_needed) {
                out_ops[op_count] = .{ .src = .{ .slot = @intCast(src) }, .dst = .{ .slot = @intCast(dst) } };
                op_count += 1;
                pending[dst] = null;
                remaining -= 1;
                progressed = true;
            }
        }
        if (progressed) continue;

        var start_dst: usize = 0;
        while (start_dst < n and pending[start_dst] == null) : (start_dst += 1) {}
        std.debug.assert(start_dst < n);

        out_ops[op_count] = .{ .src = .{ .slot = @intCast(start_dst) }, .dst = .scratch };
        op_count += 1;

        var cur = start_dst;
        while (true) {
            const prev = pending[cur].?;
            pending[cur] = null;
            remaining -= 1;
            if (prev == start_dst) {
                out_ops[op_count] = .{ .src = .scratch, .dst = .{ .slot = @intCast(cur) } };
                op_count += 1;
                break;
            }
            out_ops[op_count] = .{ .src = .{ .slot = @intCast(prev) }, .dst = .{ .slot = @intCast(cur) } };
            op_count += 1;
            cur = prev;
        }
    }
    return op_count;
}

/// Returns true iff `config` actually routes via the Lightning Indexer weights/buffers.
/// Query-aware routers (`mean_key_q`, etc.), non-query routers, and P5 extrema routers
/// do not read `indexer_k_buf`, `indexer_q`, or `recall_scores_readback`, so eager
/// allocation of those buffers is skipped.
pub fn usesLightningIndexerForConfig(
    config: generation.SessionConfig,
    effective_sparse_recall_k: u32,
) bool {
    return effective_sparse_recall_k > 0 and
        config.sparse_router_mode == .lightning_indexer and
        !config.p5_router_mode.isExtrema();
}

/// Resolves the effective tiled prefill mode for `MetalSession`.
/// SWA-only (`.sd`, `.ss`) and dense-exact (`.dd`, `.ds`) oracle cells always force
/// `.legacy_swa` regardless of `--p5-prefill-mode`.
pub fn resolveEffectivePrefillMode(
    oracle_mode: Phase5OracleMode,
    prefill_mode: Phase5PrefillMode,
) Phase5PrefillMode {
    if (oracle_mode.usesCausalHierPrefill()) {
        return if (prefill_mode == .legacy_swa) .causal_group_frontier else prefill_mode;
    }
    if (oracle_mode.usesDenseExactPrefill() or oracle_mode.usesSwaOnlyPrefill()) {
        return .legacy_swa;
    }
    return prefill_mode;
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
    /// P2-G6 opt-in 4-region One-Softmax coarse background dispatches and attended unrefined blocks.
    one_softmax_bg_dispatches: u64 = 0,
    one_softmax_bg_chunks_attended: u64 = 0,
    /// P4-G3/G4 opt-in recall & hierarchical background telemetry.
    recall_replayed_tokens: u64 = 0,
    compressed_kv_hits: u64 = 0,
    compressed_kv_misses: u64 = 0,
    compressed_kv_bg_demoted_misses: u64 = 0,
    compressed_kv_fallback_blocks: u64 = 0,
    compressed_kv_evictions: u64 = 0,
    compressed_kv_writes_committed: u64 = 0,
    compressed_kv_writes_skipped_dedup: u64 = 0,
    compressed_kv_writes_skipped_cap: u64 = 0,
    /// P5-G2 causal hierarchical/sparse tiled prefill telemetry.
    p5_causal_prefill_groups: u64 = 0,
    p5_causal_prefill_route_evals: u64 = 0,
    p5_causal_prefill_bg_dispatches: u64 = 0,
    /// P5-G3 extrema upper-bound router & bounded cache retention telemetry.
    p5_router_calls: u64 = 0,
    p5_router_visited_nodes: u64 = 0,
    p5_router_selected_blocks_total: u64 = 0,
    p5_router_bg_nodes_total: u64 = 0,
    p5_router_adaptive_stops: u64 = 0,
    p5_cache_promotions: u64 = 0,
    p5_cache_salience_admissions: u64 = 0,
    total_gpu_ns: u64 = 0,
    total_host_encode_ns: u64 = 0,
    total_host_submit_to_complete_ns: u64 = 0,
    valid_gpu_timestamp_samples: u64 = 0,

    pub fn reset(self: *MetalGpuStats) void {
        self.* = .{};
    }
};

/// Lightweight prefill synchronization and timing breakdown counters on `MetalSession`.
/// Populated during prefill (`prefill()`, `beginChunkedPrefill`/`stepPrefillChunk`, and
/// causal-hierarchical `appendTokens`), readable via `session.prefillProfile()`, and reset on `reset()`.
pub const PrefillProfileCounters = struct {
    command_buffers_submitted: u64 = 0,
    gpu_sync_waits: u64 = 0,
    encoder_rollover_syncs: u64 = 0,
    routing_readback_syncs: u64 = 0,
    other_syncs: u64 = 0,
    total_prefill_ns: u64 = 0,
    gpu_wait_ns: u64 = 0,
    gpu_kernel_ns: u64 = 0,
    cpu_routing_ns: u64 = 0,
    encoder_rollover_ns: u64 = 0,

    pub fn reset(self: *PrefillProfileCounters) void {
        self.* = .{};
    }

    pub fn addFrom(self: *PrefillProfileCounters, other: PrefillProfileCounters) void {
        self.command_buffers_submitted += other.command_buffers_submitted;
        self.gpu_sync_waits += other.gpu_sync_waits;
        self.encoder_rollover_syncs += other.encoder_rollover_syncs;
        self.routing_readback_syncs += other.routing_readback_syncs;
        self.other_syncs += other.other_syncs;
        self.total_prefill_ns += other.total_prefill_ns;
        self.gpu_wait_ns += other.gpu_wait_ns;
        self.gpu_kernel_ns += other.gpu_kernel_ns;
        self.cpu_routing_ns += other.cpu_routing_ns;
        self.encoder_rollover_ns += other.encoder_rollover_ns;
    }

    pub fn gpuUtilization(self: PrefillProfileCounters) f64 {
        if (self.total_prefill_ns == 0) return 0.0;
        return @as(f64, @floatFromInt(self.gpu_kernel_ns)) / @as(f64, @floatFromInt(self.total_prefill_ns));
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
    /// P2-G6 opt-in `O(T/B)` coarse KV summary cache bytes (`0` when `one_softmax_bg_mode == .none`).
    bg_summary_kv_logical_bytes: u64 = 0,
    bg_summary_kv_allocated_bytes: u64 = 0,
    bg_k_minmax_allocated_bytes: u64 = 0,
    oracle_exact_k_allocated_bytes: u64 = 0,
    router_scratch_allocated_bytes: u64 = 0,
    swa_kv_allocated_bytes: u64 = 0,
    recall_kv_allocated_bytes: u64 = 0,
    indexer_k_allocated_bytes: u64 = 0,
    swa_gdn_allocated_bytes: u64 = 0,
    history_tokens_bytes: u64 = 0,
    compressed_kv_allocated_bytes: u64 = 0,
    compressed_kv_cap_bytes: u64 = 0,
    compressed_kv_planned_payload_logical_bytes: u64 = 0,
    compressed_kv_planned_payload_allocated_bytes: u64 = 0,
    compressed_kv_planned_subsystem_bytes: u64 = 0,
    compressed_kv_logical_bytes: u64 = 0,
    compressed_kv_buffer_logical_bytes: u64 = 0,
    compressed_kv_aux_logical_bytes: u64 = 0,
    compressed_kv_aux_allocated_bytes: u64 = 0,
    compressed_kv_directory_bytes: u64 = 0,
    compressed_kv_subsystem_allocated_bytes: u64 = 0,
    compressed_kv_slot_cap: usize = 0,
    compressed_kv_used_slots: usize = 0,
    compressed_kv_residency_blocks: usize = 0,
    compressed_kv_pinned_bytes: u64 = 0,
    compressed_kv_pinned_reserved_bytes: u64 = 0,
    compressed_kv_cap_rejected: bool = false,
    /// P5-G3 extrema summary tree, causal query pool, and bounded cache directory host/GPU bytes (0 when disabled).
    p5_extrema_tree_bytes: u64 = 0,
    p5_query_pool_bytes: u64 = 0,
    p5_cache_directory_bytes: u64 = 0,
    recall_subsystem_total_allocated_bytes: u64 = 0,
};

pub fn p5RouterScoringPolicy(mode: Phase5RouterMode) router_p5.ScoringPolicy {
    return switch (mode) {
        .legacy => .mean_key_centroid,
        .extrema => .single_query_extrema,
        .pool_max_extrema => .pool_max_extrema,
        .pool_lse_extrema => .pool_lse_extrema,
        .two_stage_rerank => .two_stage_rerank,
    };
}

pub fn p5CacheRetentionPolicy(policy: Phase5CachePolicy) cache_p5.RetentionPolicy {
    return switch (policy) {
        .recency_ring => .recency_ring,
        .stratified_coverage => .stratified_coverage,
        .causal_salience_coverage => .causal_salience_coverage,
    };
}

/// Maps a `router_p5.BgFrontierNode(level, node_index)` (fanout = `BG_TREE_FANOUT = 16`)
/// onto the flat slot index inside `bg_summary_kv` (`L0`, `L1`, `L2`, `L3`).
pub fn p5NodeToBgSlot(level: u8, node_index: u32, l1_base: usize, l2_base: usize, l3_base: usize) ?u32 {
    return switch (level) {
        0 => node_index,
        1 => if (l1_base > 0) @intCast(l1_base + node_index) else null,
        2 => if (l2_base > 0) @intCast(l2_base + node_index) else null,
        3 => if (l3_base > 0) @intCast(l3_base + node_index) else null,
        else => null,
    };
}

pub fn p5ExtremaTreeMemoryBytes(tree: *const router_p5.ExtremaSummaryTree) u64 {
    var total: u64 = 0;
    for (tree.levels.items) |*lvl| {
        const nodes: u64 = @intCast(lvl.count);
        // 4 FP32 arrays (`k_min`, `k_max`, `mu_k`, `mu_v`) + 5 u32 metadata arrays per node
        total += nodes * (@as(u64, @intCast(tree.kv_dim)) * 4 * @sizeOf(f32) + 5 * @sizeOf(u32));
    }
    return total;
}

pub fn p5QueryPoolMemoryBytes(pool: *const router_p5.CausalQueryPool) u64 {
    return @as(u64, @intCast(pool.data.len)) * @sizeOf(f32) + @as(u64, @intCast(pool.step_ids.len)) * @sizeOf(u64);
}

fn isQueryAwareRouter(mode: SparseRouterMode) bool {
    return switch (mode) {
        .mean_key_q, .quest_minmax, .quest_hybrid, .candidate_exact_mass_oracle => true,
        else => false,
    };
}

fn routerNeedsMinMax(mode: SparseRouterMode) bool {
    return mode == .quest_minmax or mode == .quest_hybrid;
}

fn routerScoreModeCode(mode: SparseRouterMode) u32 {
    return switch (mode) {
        .mean_key_q => 0,
        .quest_minmax => 1,
        .quest_hybrid => 2,
        .candidate_exact_mass_oracle => 3,
        else => 0,
    };
}

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Deterministic, strictly causal block selector for non-query diagnostic/control router modes:
/// `.recent_eligible`, `.random_eligible`, and `.needle_oracle`.
/// Returns `n_sel <= min(k_blk, elig)` unique block IDs in `[0, elig)` sorted ascending.
pub fn selectBlocksNonQuery(
    mode: SparseRouterMode,
    elig: usize,
    k_blk: usize,
    seed: u64,
    query_key: u64,
    oracle_targets: []const u32,
    dst: []u32,
) usize {
    const n_sel = @min(k_blk, elig);
    if (n_sel == 0) return 0;

    switch (mode) {
        .recent_eligible => {
            const start = elig - n_sel;
            for (0..n_sel) |i| {
                dst[i] = @intCast(start + i);
            }
            return n_sel;
        },
        .random_eligible => {
            var best_h: [photon.MAX_SPARSE_RECALL_K]u64 = @splat(std.math.maxInt(u64));
            var best_b: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
            var cnt: usize = 0;
            const base_seed = seed ^ splitMix64(query_key);
            for (0..elig) |m| {
                const h = splitMix64(base_seed ^ (@as(u64, @intCast(m)) *% 0x9e3779b97f4a7c15));
                if (cnt < n_sel) {
                    best_h[cnt] = h;
                    best_b[cnt] = @intCast(m);
                    cnt += 1;
                } else {
                    var worst_i: usize = 0;
                    var worst_h: u64 = best_h[0];
                    for (1..n_sel) |i| {
                        if (best_h[i] > worst_h) {
                            worst_h = best_h[i];
                            worst_i = i;
                        }
                    }
                    if (h < worst_h) {
                        best_h[worst_i] = h;
                        best_b[worst_i] = @intCast(m);
                    }
                }
            }
            std.mem.sort(u32, best_b[0..cnt], {}, std.sort.asc(u32));
            @memcpy(dst[0..cnt], best_b[0..cnt]);
            return cnt;
        },
        .needle_oracle => {
            var cnt: usize = 0;
            for (oracle_targets) |tb| {
                if (cnt >= n_sel) break;
                if (tb >= elig) continue;
                var dup = false;
                for (dst[0..cnt]) |ex| {
                    if (ex == tb) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[cnt] = tb;
                    cnt += 1;
                }
            }
            // Fill remaining budget up to `n_sel` with most recent non-duplicate eligible blocks.
            var cand: usize = elig;
            while (cnt < n_sel and cand > 0) {
                cand -= 1;
                const b: u32 = @intCast(cand);
                var dup = false;
                for (dst[0..cnt]) |ex| {
                    if (ex == b) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[cnt] = b;
                    cnt += 1;
                }
            }
            std.mem.sort(u32, dst[0..cnt], {}, std.sort.asc(u32));
            return cnt;
        },
        .fixed_trace => {
            var cnt: usize = 0;
            for (oracle_targets) |tb| {
                if (cnt >= n_sel) break;
                if (tb >= elig) continue;
                var dup = false;
                for (dst[0..cnt]) |ex| {
                    if (ex == tb) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[cnt] = tb;
                    cnt += 1;
                }
            }
            std.mem.sort(u32, dst[0..cnt], {}, std.sort.asc(u32));
            return cnt;
        },
        else => return 0,
    }
}

/// Phase IV (P4-G4): Hierarchical background tree branching factor (`L1` = 16 L0 blocks = 256 toks,
/// `L2` = 16 L1 blocks = 256 L0 blocks = 4,096 toks).
pub const BG_TREE_FANOUT: usize = 16;

pub const BgFrontierSummary = struct {
    frontier_len: usize = 0,
    covered_tokens: usize = 0,
    l0_nodes: usize = 0,
    l1_nodes: usize = 0,
    l2_nodes: usize = 0,
    required_len: usize = 0,
    truncated: bool = false,
};

pub const BgDemotionFilterResult = struct {
    resident_count: usize = 0,
    missed_count: usize = 0,
};

/// Partitions routed candidate block IDs `cand_blocks` into currently resident exact blocks
/// (`out_resident_blocks[0..resident_count]` with optional matching cache slots in `out_resident_slots`)
/// and evicted/unresident blocks (`out_missed_blocks[0..missed_count]`) demoted to background summaries.
/// Preserves the order of `cand_blocks`. When `stats` is non-null, increments `compressed_kv_misses`
/// and `compressed_kv_bg_demoted_misses` for every missed block.
pub fn filterResidentForBgDemotion(
    cand_blocks: []const u32,
    p5_cache_dir: ?*cache_p5.HistoricalCacheDirectory,
    ckv_index: ?*const CompressedKvBlockIndex,
    cur_blk: usize,
    out_resident_blocks: []u32,
    out_resident_slots: ?[]u32,
    out_missed_blocks: ?[]u32,
    stats: ?*MetalGpuStats,
) BgDemotionFilterResult {
    var n_res: usize = 0;
    var n_miss: usize = 0;
    for (cand_blocks) |blk| {
        const hit_slot_opt: ?u32 = if (p5_cache_dir) |dir| blk_l: {
            const lres = dir.recordLookup(blk, cur_blk, true);
            break :blk_l if (lres.hit and lres.slot != null) lres.slot.? else null;
        } else if (ckv_index) |idx|
            idx.lookupSlot(blk)
        else
            null;

        if (hit_slot_opt) |slot| {
            if (n_res < out_resident_blocks.len) {
                out_resident_blocks[n_res] = blk;
                if (out_resident_slots) |slots| {
                    if (n_res < slots.len) slots[n_res] = slot;
                }
                n_res += 1;
            }
        } else {
            if (out_missed_blocks) |missed| {
                if (n_miss < missed.len) missed[n_miss] = blk;
            }
            n_miss += 1;
            if (stats) |s| {
                s.compressed_kv_misses += 1;
                s.compressed_kv_bg_demoted_misses += 1;
            }
        }
    }
    return .{
        .resident_count = n_res,
        .missed_count = n_miss,
    };
}

fn sliceContainsU32(haystack: []const u32, needle: u32) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

fn anyInRangeU32(items: []const u32, lo: usize, hi: usize) bool {
    for (items) |v| {
        if (v >= lo and v < hi) return true;
    }
    return false;
}

/// Phase IV/V (P4-G4 / P5-G2): Fail-closed deterministic disjoint hierarchical background frontier builder.
/// Guarantees every unrefined historical block `b in [0, elig_blocks) \ refined_blocks` is covered
/// EXACTLY ONCE by either an L0 leaf (`B` tokens), L1 parent (`16*B` tokens), or L2 grandparent (`256*B` tokens).
/// Fails explicitly with `error.BufferTooSmall` if `out_node_ids` or `out_log_w` cannot hold the entire frontier
/// — NEVER silently drops history or double-counts tokens!
pub fn buildDisjointBgFrontierChecked(
    mode: generation.OneSoftmaxBgMode,
    elig_blocks: usize,
    refined_blocks: []const u32,
    router_scores: ?[]const f32,
    adaptive_top_m: usize,
    l1_base: usize,
    l2_base: usize,
    meta_size: usize,
    bg_log_w_bias: f32,
    out_node_ids: []u32,
    out_log_w: []f32,
) error{BufferTooSmall}!BgFrontierSummary {
    const summary = buildDisjointBgFrontier(
        mode,
        elig_blocks,
        refined_blocks,
        router_scores,
        adaptive_top_m,
        l1_base,
        l2_base,
        meta_size,
        bg_log_w_bias,
        out_node_ids,
        out_log_w,
    );
    if (summary.truncated) return error.BufferTooSmall;
    return summary;
}

/// Phase IV (P4-G4): Deterministic disjoint hierarchical background frontier builder.
/// Guarantees every unrefined historical block `b in [0, elig_blocks) \ refined_blocks` is covered
/// EXACTLY ONCE by either an L0 leaf (`B` tokens), L1 parent (`16*B` tokens), or L2 grandparent (`256*B` tokens).
/// Sets `summary.truncated = true` and records exact `summary.required_len` if output capacity is exceeded;
/// runtime callers MUST use `buildDisjointBgFrontierChecked` so history is NEVER silently dropped.
pub fn buildDisjointBgFrontier(
    mode: generation.OneSoftmaxBgMode,
    elig_blocks: usize,
    refined_blocks: []const u32,
    router_scores: ?[]const f32,
    adaptive_top_m: usize,
    l1_base: usize,
    l2_base: usize,
    meta_size: usize,
    bg_log_w_bias: f32,
    out_node_ids: []u32,
    out_log_w: []f32,
) BgFrontierSummary {
    var summary = BgFrontierSummary{};
    if (elig_blocks == 0 or meta_size == 0) return summary;

    const out_cap = @min(out_node_ids.len, out_log_w.len);
    const log_l0: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(meta_size))))) + bg_log_w_bias;
    const log_l1: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(meta_size * BG_TREE_FANOUT))))) + bg_log_w_bias;
    const log_l2: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(meta_size * BG_TREE_FANOUT * BG_TREE_FANOUT))))) + bg_log_w_bias;

    // For `.hier_adaptive`, select up to `min(adaptive_top_m, 128)` highest-scoring unrefined leaf blocks
    // to keep at fine L0 resolution while summarizing all remaining history via disjoint L1/L2 residual parents!
    var refine_leaf_buf: [128]u32 = @splat(0);
    var n_refine_leaf: usize = 0;
    if (mode == .hier_adaptive and adaptive_top_m > 0) {
        if (router_scores) |scores| {
            const cap_m = @min(@min(adaptive_top_m, refine_leaf_buf.len), elig_blocks);
            var best_sc: [128]f32 = @splat(-std.math.inf(f32));
            const scan_n = @min(elig_blocks, scores.len);
            for (0..scan_n) |b| {
                const bu: u32 = @intCast(b);
                if (sliceContainsU32(refined_blocks, bu)) continue;
                const sc = scores[b];
                if (n_refine_leaf < cap_m) {
                    refine_leaf_buf[n_refine_leaf] = bu;
                    best_sc[n_refine_leaf] = sc;
                    n_refine_leaf += 1;
                } else {
                    var min_i: usize = 0;
                    var min_s: f32 = best_sc[0];
                    for (1..cap_m) |i| {
                        if (best_sc[i] < min_s) {
                            min_s = best_sc[i];
                            min_i = i;
                        }
                    }
                    if (sc > min_s) {
                        refine_leaf_buf[min_i] = bu;
                        best_sc[min_i] = sc;
                    }
                }
            }
        }
    }
    const adaptive_leaves = refine_leaf_buf[0..n_refine_leaf];

    // Flat `.mean` mode: emit every unrefined L0 leaf block [0, elig_blocks) \ refined_blocks.
    if (!mode.isHierarchical()) {
        for (0..elig_blocks) |b| {
            const bu: u32 = @intCast(b);
            if (sliceContainsU32(refined_blocks, bu)) continue;
            summary.required_len += 1;
            if (summary.frontier_len < out_cap) {
                out_node_ids[summary.frontier_len] = bu;
                out_log_w[summary.frontier_len] = log_l0;
                summary.frontier_len += 1;
                summary.l0_nodes += 1;
                summary.covered_tokens += meta_size;
            } else {
                summary.truncated = true;
            }
        }
        return summary;
    }

    const use_l2 = (mode == .hier_l2 or mode == .hier_adaptive) and l2_base > 0;
    const use_l1 = l1_base > 0;
    const l2_span: usize = BG_TREE_FANOUT * BG_TREE_FANOUT; // 256 L0 blocks
    const n_l2_groups = (elig_blocks + l2_span - 1) / l2_span;

    for (0..n_l2_groups) |g| {
        const g_lo = g * l2_span;
        const g_hi = g_lo + l2_span;
        const g_full = (g_hi <= elig_blocks);
        if (use_l2 and g_full and !anyInRangeU32(refined_blocks, g_lo, g_hi) and !anyInRangeU32(adaptive_leaves, g_lo, g_hi)) {
            summary.required_len += 1;
            if (summary.frontier_len < out_cap) {
                out_node_ids[summary.frontier_len] = @intCast(l2_base + g);
                out_log_w[summary.frontier_len] = log_l2;
                summary.frontier_len += 1;
                summary.l2_nodes += 1;
                summary.covered_tokens += l2_span * meta_size;
            } else {
                summary.truncated = true;
            }
            continue;
        }
        // Descend into up to 16 L1 children
        for (0..BG_TREE_FANOUT) |sub_p| {
            const p = g * BG_TREE_FANOUT + sub_p;
            const p_lo = p * BG_TREE_FANOUT;
            if (p_lo >= elig_blocks) break;
            const p_hi = p_lo + BG_TREE_FANOUT;
            const p_full = (p_hi <= elig_blocks);
            if (use_l1 and p_full and !anyInRangeU32(refined_blocks, p_lo, p_hi) and !anyInRangeU32(adaptive_leaves, p_lo, p_hi)) {
                summary.required_len += 1;
                if (summary.frontier_len < out_cap) {
                    out_node_ids[summary.frontier_len] = @intCast(l1_base + p);
                    out_log_w[summary.frontier_len] = log_l1;
                    summary.frontier_len += 1;
                    summary.l1_nodes += 1;
                    summary.covered_tokens += BG_TREE_FANOUT * meta_size;
                } else {
                    summary.truncated = true;
                }
                continue;
            }
            // Descend into L0 leaves
            const b_end = @min(p_hi, elig_blocks);
            for (p_lo..b_end) |b| {
                const bu: u32 = @intCast(b);
                if (sliceContainsU32(refined_blocks, bu)) continue;
                summary.required_len += 1;
                if (summary.frontier_len < out_cap) {
                    out_node_ids[summary.frontier_len] = bu;
                    out_log_w[summary.frontier_len] = log_l0;
                    summary.frontier_len += 1;
                    summary.l0_nodes += 1;
                    summary.covered_tokens += meta_size;
                } else {
                    summary.truncated = true;
                }
            }
        }
    }
    return summary;
}

/// Phase V (P5-G2): Exact causal microgroup boundary arithmetic on the absolute position grid.
/// For any microgroup `g = [a, b)` (`a` anchored on `k * Q`):
///   `h = B * floor(max(0, a - W) / B)`
///   `elig_blocks = h / B` (strictly `< a / B`, already committed before `g`)
///   `completed_blk_begin = a / B`, `completed_blk_end = b / B` (newly completed blocks during `g`).
pub const CausalGroupBounds = struct {
    group_id: usize,
    group_start: usize,
    span_start: usize,
    span_end: usize,
    q_len: usize,
    hist_boundary: usize,
    elig_blocks: usize,
    bridge_len: usize,
    max_local_span: usize,
    completed_blk_begin: usize,
    completed_blk_end: usize,
};

pub fn computeCausalGroupBounds(
    span_start: usize,
    span_end: usize,
    group_q: usize,
    swa_window: usize,
    block_size: usize,
) CausalGroupBounds {
    std.debug.assert(group_q > 0 and span_start < span_end);
    const gid = span_start / group_q;
    const a_group = gid * group_q;
    std.debug.assert(span_end <= a_group + group_q);
    const h: usize = if (block_size > 0 and a_group > swa_window)
        ((a_group - swa_window) / block_size) * block_size
    else
        0;
    const elig: usize = if (block_size > 0) h / block_size else 0;
    const c_beg: usize = if (block_size > 0) span_start / block_size else 0;
    const c_end: usize = if (block_size > 0) span_end / block_size else 0;
    return .{
        .group_id = gid,
        .group_start = a_group,
        .span_start = span_start,
        .span_end = span_end,
        .q_len = span_end - span_start,
        .hist_boundary = h,
        .elig_blocks = elig,
        .bridge_len = span_start - h,
        .max_local_span = span_end - h,
        .completed_blk_begin = c_beg,
        .completed_blk_end = c_end,
    };
}

/// Phase V (P5-G2): Selects disjoint exact recalled blocks in `[0, elig_blocks)`:
/// pinned sink `[0 .. min(pin_sink, elig_blocks, k_blk))` union top-scoring blocks from `[pin .. elig_blocks)`.
/// When `k_blk >= elig_blocks`, selects ALL `[0, elig_blocks)` (all-exact reduction -> zero summaries).
/// Returns count written to `out_exact` (sorted strictly ascending, zero duplicates).
pub fn selectCausalGroupExactBlocks(
    elig_blocks: usize,
    k_blk: usize,
    pin_sink_blocks: usize,
    scores_opt: ?[]const f32,
    out_exact: []u32,
) usize {
    const cap = @min(@min(k_blk, elig_blocks), out_exact.len);
    if (cap == 0) return 0;

    // Fast path: all-exact reduction when recall budget covers all eligible historical blocks.
    if (cap == elig_blocks) {
        for (0..elig_blocks) |b| out_exact[b] = @intCast(b);
        return elig_blocks;
    }

    const pin_n = @min(pin_sink_blocks, cap);
    var cnt: usize = 0;
    for (0..pin_n) |b| {
        out_exact[cnt] = @intCast(b);
        cnt += 1;
    }
    const rem = cap - cnt;
    if (rem == 0) return cnt;

    if (scores_opt) |scores| {
        const scan_end = @min(elig_blocks, scores.len);
        var best_sc: [photon.MAX_SPARSE_RECALL_K]f32 = @splat(-std.math.inf(f32));
        var best_b: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
        var r_cnt: usize = 0;
        for (pin_n..scan_end) |b| {
            const sc = scores[b];
            if (r_cnt < rem) {
                best_sc[r_cnt] = sc;
                best_b[r_cnt] = @intCast(b);
                r_cnt += 1;
            } else {
                var worst_i: usize = 0;
                var worst_s: f32 = best_sc[0];
                for (1..rem) |i| {
                    if (best_sc[i] < worst_s or (best_sc[i] == worst_s and best_b[i] > best_b[worst_i])) {
                        worst_s = best_sc[i];
                        worst_i = i;
                    }
                }
                if (sc > worst_s or (sc == worst_s and @as(u32, @intCast(b)) < best_b[worst_i])) {
                    best_sc[worst_i] = sc;
                    best_b[worst_i] = @intCast(b);
                }
            }
        }
        for (0..r_cnt) |i| {
            out_exact[cnt] = best_b[i];
            cnt += 1;
        }
    } else {
        // Fallback deterministic most-recent eligible blocks in `[pin_n, elig_blocks)`.
        const start = elig_blocks - rem;
        for (0..rem) |i| {
            out_exact[cnt] = @intCast(start + i);
            cnt += 1;
        }
    }
    std.mem.sort(u32, out_exact[0..cnt], {}, std.sort.asc(u32));
    return cnt;
}

/// Deterministic multi-layer consensus top-K block selection by vote count across full-attention layers
/// (pins `[0 .. pin_sink_blocks)`, breaks vote ties by smaller `blk_id`, and returns sorted ascending IDs).
pub fn selectConsensusBlocksByVotes(
    votes: []const u32,
    elig_blocks: usize,
    target_k: usize,
    pin_sink_blocks: usize,
    out_blocks: []u32,
) usize {
    const cap_k = @min(@min(target_k, elig_blocks), out_blocks.len);
    if (cap_k == 0 or elig_blocks == 0) return 0;
    const n_elig = @min(elig_blocks, votes.len);
    var n_sel: usize = 0;
    const pin_n = @min(pin_sink_blocks, cap_k);
    for (0..pin_n) |pi| {
        out_blocks[n_sel] = @intCast(pi);
        n_sel += 1;
    }
    while (n_sel < cap_k) {
        var best_b: ?usize = null;
        var best_v: u32 = 0;
        for (0..n_elig) |b| {
            const bu: u32 = @intCast(b);
            if (sliceContainsU32(out_blocks[0..n_sel], bu)) continue;
            if (votes[b] == 0) continue;
            if (best_b == null or votes[b] > best_v) {
                best_b = b;
                best_v = votes[b];
            }
        }
        const pick = best_b orelse break;
        out_blocks[n_sel] = @intCast(pick);
        n_sel += 1;
    }
    if (n_sel > 1) {
        std.mem.sort(u32, out_blocks[0..n_sel], {}, std.sort.asc(u32));
    }
    return n_sel;
}

/// Result summary for Phase VI P6-G1 required-block equal-K replacement intervention (`FF`/`BF`).
pub const RequiredBlockInterventionResult = struct {
    selected_count: usize = 0,
    injected_count: usize = 0,
    already_selected_count: usize = 0,
    unique_required_count: usize = 0,
    unique_constraint_count: usize = 0,
    budget_infeasible: bool = false,
};

/// Phase VI (P6-G1 `FF`/`BF`): Deterministic, strictly causal required-block equal-K replacement.
/// Starts from the router's selected blocks `ranked_blocks`, preserves pinned sink blocks
/// `[0 .. min(pin_sink_blocks, cap))`, deduplicates `required_blocks`, and replaces ONLY the
/// lowest-ranked non-required, non-pinned blocks with missing required blocks so `selected_count <= cap`.
/// - When `strict_all_required_eligible == true`, FAILS CLOSED with `error.RequiredBlockNotEligible`
///   if ANY `b in required_blocks` has `b >= elig_blocks` (never silently drops or overlaps local/future).
/// - Computes `C_i = unique(R_i U pinned)` without double-counting; if `|C_i| > cap`, sets
///   `budget_infeasible = true` and returns at most `cap` blocks (never exceeds `K`).
/// - Deterministic tie-breaking on evicted non-required blocks: lowest score in `scores_opt` first,
///   ties broken by LARGEST `blk_id` (reverse of router's smaller-`blk_id` tie preference).
pub fn applyRequiredBlockReplaceIntervention(
    ranked_blocks: []const u32,
    scores_opt: ?[]const f32,
    elig_blocks: usize,
    k_blk: usize,
    pin_sink_blocks: usize,
    required_blocks: []const u32,
    strict_all_required_eligible: bool,
    out_blocks: []u32,
) RuntimeError!RequiredBlockInterventionResult {
    const cap = @min(@min(k_blk, elig_blocks), out_blocks.len);
    const pin_n = @min(pin_sink_blocks, elig_blocks);

    // 1. Deduplicate and validate required blocks `R_i`.
    var uniq_req: [photon.MAX_SPARSE_RECALL_K * 2]u32 = @splat(0);
    var n_req: usize = 0;
    for (required_blocks) |rb| {
        if (rb >= elig_blocks) {
            if (strict_all_required_eligible) return error.RequiredBlockNotEligible;
            continue;
        }
        if (sliceContainsU32(uniq_req[0..n_req], rb)) continue;
        if (n_req < uniq_req.len) {
            uniq_req[n_req] = rb;
            n_req += 1;
        }
    }
    if (n_req > 1) {
        std.mem.sort(u32, uniq_req[0..n_req], {}, std.sort.asc(u32));
    }

    // 2. Build unique constraint set `C_i = unique(R_i U pinned)` without double-counting.
    var constraint: [photon.MAX_SPARSE_RECALL_K * 2]u32 = @splat(0);
    var n_constraint: usize = 0;
    for (0..pin_n) |pi| {
        const pu: u32 = @intCast(pi);
        if (n_constraint < constraint.len) {
            constraint[n_constraint] = pu;
            n_constraint += 1;
        }
    }
    for (uniq_req[0..n_req]) |rb| {
        if (sliceContainsU32(constraint[0..n_constraint], rb)) continue;
        if (n_constraint < constraint.len) {
            constraint[n_constraint] = rb;
            n_constraint += 1;
        }
    }

    if (cap == 0) {
        return .{
            .selected_count = 0,
            .unique_required_count = n_req,
            .unique_constraint_count = n_constraint,
            .budget_infeasible = (n_constraint > 0),
        };
    }

    // 3. Budget-infeasible guard (`|C_i| > cap`): NEVER exceed `cap`!
    if (n_constraint > cap) {
        var cnt: usize = 0;
        var inj: usize = 0;
        var already: usize = 0;
        for (constraint[0..cap]) |cb| {
            out_blocks[cnt] = cb;
            cnt += 1;
            if (sliceContainsU32(uniq_req[0..n_req], cb)) {
                if (sliceContainsU32(ranked_blocks, cb)) {
                    already += 1;
                } else {
                    inj += 1;
                }
            }
        }
        if (cnt > 1) std.mem.sort(u32, out_blocks[0..cnt], {}, std.sort.asc(u32));
        return .{
            .selected_count = cnt,
            .injected_count = inj,
            .already_selected_count = already,
            .unique_required_count = n_req,
            .unique_constraint_count = n_constraint,
            .budget_infeasible = true,
        };
    }

    // 4. Seed working set from `ranked_blocks` (deduplicated, `< elig_blocks`, up to `cap`).
    var work: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
    var w_cnt: usize = 0;
    for (ranked_blocks) |b| {
        if (b >= elig_blocks or w_cnt >= cap) continue;
        if (sliceContainsU32(work[0..w_cnt], b)) continue;
        work[w_cnt] = b;
        w_cnt += 1;
    }

    // Helper: pick victim slot in `work[0..w_cnt]` among blocks NOT in `constraint[0..n_constraint]`.
    const pickVictim = struct {
        fn find(
            w: []const u32,
            cset: []const u32,
            scores: ?[]const f32,
        ) ?usize {
            var best_idx: ?usize = null;
            var best_score: f32 = std.math.inf(f32);
            var best_blk: u32 = 0;
            for (w, 0..) |b, idx| {
                if (sliceContainsU32(cset, b)) continue;
                const sc: f32 = if (scores) |s| (if (b < s.len) s[b] else -std.math.inf(f32)) else 0.0;
                const worse = if (best_idx == null)
                    true
                else if (scores != null)
                    (sc < best_score) or (sc == best_score and b > best_blk)
                else
                    (b > best_blk);
                if (worse) {
                    best_idx = idx;
                    best_score = sc;
                    best_blk = b;
                }
            }
            return best_idx;
        }
    }.find;

    // 5. Ensure all constraint blocks (`pinned U R_i`) are present, replacing lowest-ranked
    //    non-constraint blocks at strictly equal `K`.
    var injected: usize = 0;
    var already: usize = 0;
    for (uniq_req[0..n_req]) |rb| {
        if (sliceContainsU32(work[0..w_cnt], rb)) {
            already += 1;
        }
    }
    for (constraint[0..n_constraint]) |cb| {
        if (sliceContainsU32(work[0..w_cnt], cb)) continue;
        if (w_cnt < cap) {
            work[w_cnt] = cb;
            w_cnt += 1;
        } else {
            const victim = pickVictim(work[0..w_cnt], constraint[0..n_constraint], scores_opt) orelse break;
            work[victim] = cb;
        }
        if (sliceContainsU32(uniq_req[0..n_req], cb)) {
            injected += 1;
        }
    }

    if (w_cnt > 1) {
        std.mem.sort(u32, work[0..w_cnt], {}, std.sort.asc(u32));
    }
    @memcpy(out_blocks[0..w_cnt], work[0..w_cnt]);
    return .{
        .selected_count = w_cnt,
        .injected_count = injected,
        .already_selected_count = already,
        .unique_required_count = n_req,
        .unique_constraint_count = n_constraint,
        .budget_infeasible = false,
    };
}

/// Phase V (P5-G2): Exact CPU FP64 online-softmax reference matching `causal_sdpa_group_frontier_f32`.
/// Computes ONE global softmax normalization across:
///   `[ephemeral prefix | exact historical recalls | disjoint bg summaries (with log_w) | bridge + in-group [h, t]]`.
/// Handles huge logits, `-inf`/NaN background weights, empty tiles, and partial tails cleanly.
pub fn cpuCausalGroupFrontierSdpa(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_pref: []const f32,
    v_pref: []const f32,
    k_recall: []const f32,
    v_recall: []const f32,
    k_ring: []const f32,
    v_ring: []const f32,
    k_bg: []const f32,
    v_bg: []const f32,
    bg_log_w: []const f32,
    bg_node_ids: []const u32,
    q_len: usize,
    prefix_len: usize,
    recall_len: usize,
    bg_count: usize,
    chunk_size: usize,
    start_chunk_idx: usize,
    start_tok_pos: usize,
    hist_boundary: usize,
    ring_cap: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, q_len * n_heads * head_dim);
    @memset(out, 0.0);
    if (q_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0) return out;

    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const group_size = n_heads / n_kv_heads;
    const kv_stride = n_kv_heads * head_dim;

    const acc = try allocator.alloc(f64, head_dim);
    defer allocator.free(acc);

    const updateOnline = struct {
        fn run(
            q_row: []const f32,
            k_vec: []const f32,
            v_vec: []const f32,
            sc_scale: f64,
            bias: f64,
            m_ptr: *f64,
            l_ptr: *f64,
            active_ptr: *bool,
            acc_vec: []f64,
        ) void {
            var dot: f64 = 0.0;
            for (q_row, k_vec) |qv, kv| dot += @as(f64, qv) * @as(f64, kv);
            const score = dot * sc_scale + bias;
            if (!std.math.isFinite(score)) return;
            if (!active_ptr.*) {
                m_ptr.* = score;
                l_ptr.* = 1.0;
                for (acc_vec, v_vec) |*a, vv| a.* = vv;
                active_ptr.* = true;
            } else {
                const nm = @max(m_ptr.*, score);
                const rs = @exp(m_ptr.* - nm);
                const w = @exp(score - nm);
                l_ptr.* = l_ptr.* * rs + w;
                for (acc_vec, v_vec) |*a, vv| a.* = a.* * rs + w * @as(f64, vv);
                m_ptr.* = nm;
            }
        }
    }.run;

    for (0..q_len) |q_idx| {
        const p = start_tok_pos + q_idx;
        const pref_chunk = if (prefix_len > 0 and chunk_size > 0) (p / chunk_size) - start_chunk_idx else 0;
        const local_keys: usize = if (p >= hist_boundary) (p - hist_boundary + 1) else 0;

        for (0..n_heads) |h| {
            const kh = h / group_size;
            const q_base = (q_idx * n_heads + h) * head_dim;
            const q_row = q[q_base .. q_base + head_dim];
            const kv_head_off = kh * head_dim;

            var m_i: f64 = -std.math.inf(f64);
            var l_i: f64 = 0.0;
            var active = false;
            @memset(acc, 0.0);

            // Region 1: Ephemeral chunk prefix
            for (0..prefix_len) |r| {
                const kb = (pref_chunk * prefix_len + r) * kv_stride + kv_head_off;
                updateOnline(q_row, k_pref[kb .. kb + head_dim], v_pref[kb .. kb + head_dim], scale, 0.0, &m_i, &l_i, &active, acc);
            }
            // Region 2: Exact historical recalls
            for (0..recall_len) |ri| {
                const kb = ri * kv_stride + kv_head_off;
                updateOnline(q_row, k_recall[kb .. kb + head_dim], v_recall[kb .. kb + head_dim], scale, 0.0, &m_i, &l_i, &active, acc);
            }
            // Region 3: Bridge + in-group causal tokens [hist_boundary, p]
            for (0..local_keys) |li| {
                const pos = hist_boundary + li;
                const slot = if (ring_cap == 0) pos else (pos % ring_cap);
                const kb = slot * kv_stride + kv_head_off;
                updateOnline(q_row, k_ring[kb .. kb + head_dim], v_ring[kb .. kb + head_dim], scale, 0.0, &m_i, &l_i, &active, acc);
            }
            // Region 4: Disjoint background summary frontier
            for (0..bg_count) |fi| {
                const lw = bg_log_w[fi];
                if (!std.math.isFinite(lw) or lw < -1.0e19) continue;
                const node_id: usize = bg_node_ids[fi];
                const kb = node_id * kv_stride + kv_head_off;
                updateOnline(q_row, k_bg[kb .. kb + head_dim], v_bg[kb .. kb + head_dim], scale, @as(f64, lw), &m_i, &l_i, &active, acc);
            }

            if (active and l_i > 0.0) {
                const inv_l = 1.0 / l_i;
                for (0..head_dim) |d| out[q_base + d] = @floatCast(acc[d] * inv_l);
            }
        }
    }
    return out;
}

/// Phase IV/V: Deterministic O(1) slot directory for bounded-memory INT8 historical KV cache.
/// - `slot_cap == 0`: fail-closed empty cache; no block maps to any slot and every lookup is a miss.
/// - `slot_cap == 1`: pins ONLY sink block 0 in slot 0; blocks `b > 0` NEVER overwrite slot 0.
/// - `slot_cap >= 2`: pins sink block 0 in slot 0 and maps `b > 0` to `1 + ((b - 1) mod (slot_cap - 1))`.
/// Tracks per-slot generation and directory epoch so pending GPU writes commit ONLY after command completion
/// and stale writes from reset/cancelled/rolled-back epochs are ignored.
pub const CompressedKvBlockIndex = struct {
    pub const INVALID_SLOT: usize = std.math.maxInt(usize);
    pub const SKIP_SLOT_U32: u32 = std.math.maxInt(u32);
    pub const DIRECTORY_BYTES_PER_SLOT: u64 = @sizeOf(i64) + @sizeOf(u64);

    pub const PendingWrite = struct {
        blk_id: usize,
        slot: u32,
        epoch: u64,
    };

    pub const TileWritePlan = struct {
        writes: usize = 0,
        skipped_dedup: u64 = 0,
        skipped_cap: u64 = 0,
    };

    pub const Snapshot = struct {
        allocator: std.mem.Allocator,
        slot_cap: usize,
        epoch: u64,
        generation: u64,
        used_slots: usize,
        pinned_resident: bool,
        eviction_count: u64,
        slot_block_id: []i64,
        slot_generation: []u64,

        pub fn deinit(self: *Snapshot) void {
            if (self.slot_block_id.len > 0) self.allocator.free(self.slot_block_id);
            if (self.slot_generation.len > 0) self.allocator.free(self.slot_generation);
            self.slot_block_id = &.{};
            self.slot_generation = &.{};
            self.slot_cap = 0;
        }
    };

    allocator: std.mem.Allocator,
    slot_cap: usize,
    epoch: u64 = 1,
    generation: u64 = 0,
    used_slots: usize = 0,
    pinned_resident: bool = false,
    eviction_count: u64 = 0,
    slot_block_id: []i64,
    slot_generation: []u64,

    pub fn directoryBytesForSlots(slot_cap: usize) RuntimeError!u64 {
        if (slot_cap == 0) return 0;
        return std.math.mul(u64, @intCast(slot_cap), DIRECTORY_BYTES_PER_SLOT) catch return error.ByteSizeOverflow;
    }

    pub fn init(allocator: std.mem.Allocator, slot_cap: usize) !CompressedKvBlockIndex {
        if (slot_cap == 0) {
            return .{
                .allocator = allocator,
                .slot_cap = 0,
                .slot_block_id = &.{},
                .slot_generation = &.{},
            };
        }
        const ids = try allocator.alloc(i64, slot_cap);
        errdefer allocator.free(ids);
        const gens = try allocator.alloc(u64, slot_cap);
        @memset(ids, -1);
        @memset(gens, 0);
        return .{
            .allocator = allocator,
            .slot_cap = slot_cap,
            .slot_block_id = ids,
            .slot_generation = gens,
        };
    }

    pub fn deinit(self: *CompressedKvBlockIndex) void {
        if (self.slot_block_id.len > 0) self.allocator.free(self.slot_block_id);
        if (self.slot_generation.len > 0) self.allocator.free(self.slot_generation);
        self.slot_block_id = &.{};
        self.slot_generation = &.{};
        self.slot_cap = 0;
        self.used_slots = 0;
        self.pinned_resident = false;
    }

    pub fn directoryBytes(self: *const CompressedKvBlockIndex) u64 {
        return @as(u64, @intCast(self.slot_block_id.len)) * DIRECTORY_BYTES_PER_SLOT;
    }

    pub fn reset(self: *CompressedKvBlockIndex) void {
        if (self.slot_block_id.len > 0) @memset(self.slot_block_id, -1);
        if (self.slot_generation.len > 0) @memset(self.slot_generation, 0);
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        self.used_slots = 0;
        self.pinned_resident = false;
        self.eviction_count = 0;
    }

    pub fn trySlotForBlock(self: *const CompressedKvBlockIndex, blk_id: usize) ?u32 {
        if (self.slot_cap == 0) return null;
        if (blk_id == 0) return 0;
        if (self.slot_cap == 1) return null;
        return @intCast(1 + ((blk_id - 1) % (self.slot_cap - 1)));
    }

    pub fn slotForBlock(self: *const CompressedKvBlockIndex, blk_id: usize) usize {
        return if (self.trySlotForBlock(blk_id)) |s| @as(usize, s) else INVALID_SLOT;
    }

    pub fn commitSlot(self: *CompressedKvBlockIndex, slot: u32, blk_id: usize) bool {
        const expected = self.trySlotForBlock(blk_id) orelse return false;
        std.debug.assert(expected == slot and slot < self.slot_cap);
        const prev = self.slot_block_id[slot];
        const blk_i64: i64 = @intCast(blk_id);
        var evicted = false;
        if (prev < 0) {
            self.used_slots += 1;
        } else if (prev != blk_i64) {
            self.eviction_count += 1;
            evicted = true;
        }
        self.generation += 1;
        self.slot_block_id[slot] = blk_i64;
        self.slot_generation[slot] = self.generation;
        if (slot == 0 and blk_id == 0) {
            self.pinned_resident = true;
        }
        return evicted;
    }

    pub fn commitPending(self: *CompressedKvBlockIndex, pw: PendingWrite) bool {
        if (pw.epoch != self.epoch) return false;
        return self.commitSlot(pw.slot, pw.blk_id);
    }

    pub fn tryAssignSlot(self: *CompressedKvBlockIndex, blk_id: usize) ?u32 {
        const s = self.trySlotForBlock(blk_id) orelse return null;
        _ = self.commitSlot(s, blk_id);
        return s;
    }

    pub fn assignSlot(self: *CompressedKvBlockIndex, blk_id: usize) usize {
        return if (self.tryAssignSlot(blk_id)) |s| @as(usize, s) else INVALID_SLOT;
    }

    pub fn lookupSlot(self: *const CompressedKvBlockIndex, blk_id: usize) ?u32 {
        const s = self.trySlotForBlock(blk_id) orelse return null;
        if (self.slot_block_id[s] == @as(i64, @intCast(blk_id))) {
            return s;
        }
        return null;
    }

    pub fn slotGeneration(self: *const CompressedKvBlockIndex, slot: u32) u64 {
        if (slot >= self.slot_cap) return 0;
        return self.slot_generation[slot];
    }

    /// Plans unique, race-free destination slot writes for a contiguous tile `[blk_base, blk_base + n_blks)`.
    /// Writes `SKIP_SLOT_U32` for any block outside ring capacity (e.g. `C == 0`, or `C == 1` with `b > 0`)
    /// or superseded by a later block in the SAME tile mapping to the same slot.
    /// Does NOT mutate the directory; appends surviving writes to `out_pending` for post-submit commit.
    pub fn planTileWrites(
        self: *const CompressedKvBlockIndex,
        blk_base: usize,
        n_blks: usize,
        out_dst_slots: []u32,
        out_pending: *std.ArrayList(PendingWrite),
        allocator: std.mem.Allocator,
    ) !TileWritePlan {
        std.debug.assert(out_dst_slots.len >= n_blks);
        var plan = TileWritePlan{};
        if (n_blks == 0) return plan;

        @memset(out_dst_slots[0..n_blks], SKIP_SLOT_U32);
        if (self.slot_cap == 0) {
            plan.skipped_cap = @intCast(n_blks);
            return plan;
        }

        const blk_end = blk_base + n_blks;
        if (self.slot_cap == 1) {
            for (0..n_blks) |bi| {
                const b = blk_base + bi;
                if (b == 0) {
                    out_dst_slots[bi] = 0;
                    try out_pending.append(allocator, .{ .blk_id = 0, .slot = 0, .epoch = self.epoch });
                    plan.writes += 1;
                } else {
                    plan.skipped_cap += 1;
                }
            }
            return plan;
        }

        const ring_cap = self.slot_cap - 1;
        for (0..n_blks) |bi| {
            const b = blk_base + bi;
            if (b == 0) {
                out_dst_slots[bi] = 0;
                try out_pending.append(allocator, .{ .blk_id = 0, .slot = 0, .epoch = self.epoch });
                plan.writes += 1;
                continue;
            }
            // Positive block `b` is superseded within `[blk_base, blk_end)` iff `b + ring_cap < blk_end`.
            if (blk_end - b > ring_cap) {
                plan.skipped_dedup += 1;
                continue;
            }
            const slot: u32 = @intCast(1 + ((b - 1) % ring_cap));
            out_dst_slots[bi] = slot;
            try out_pending.append(allocator, .{ .blk_id = b, .slot = slot, .epoch = self.epoch });
            plan.writes += 1;
        }
        return plan;
    }

    pub fn captureSnapshot(self: *const CompressedKvBlockIndex, allocator: std.mem.Allocator) !Snapshot {
        if (self.slot_cap == 0) {
            return .{
                .allocator = allocator,
                .slot_cap = 0,
                .epoch = self.epoch,
                .generation = self.generation,
                .used_slots = 0,
                .pinned_resident = false,
                .eviction_count = self.eviction_count,
                .slot_block_id = &.{},
                .slot_generation = &.{},
            };
        }
        const ids = try allocator.dupe(i64, self.slot_block_id);
        errdefer allocator.free(ids);
        const gens = try allocator.dupe(u64, self.slot_generation);
        return .{
            .allocator = allocator,
            .slot_cap = self.slot_cap,
            .epoch = self.epoch,
            .generation = self.generation,
            .used_slots = self.used_slots,
            .pinned_resident = self.pinned_resident,
            .eviction_count = self.eviction_count,
            .slot_block_id = ids,
            .slot_generation = gens,
        };
    }

    pub fn restoreSnapshot(self: *CompressedKvBlockIndex, snap: *const Snapshot) RuntimeError!void {
        if (snap.slot_cap != self.slot_cap) return error.InvalidSessionConfig;
        if (self.slot_cap > 0) {
            @memcpy(self.slot_block_id, snap.slot_block_id);
            @memcpy(self.slot_generation, snap.slot_generation);
        }
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        self.generation = snap.generation;
        self.used_slots = snap.used_slots;
        self.pinned_resident = snap.pinned_resident;
        self.eviction_count = snap.eviction_count;
    }
};

pub const RecallKvFidelityReport = struct {
    n_layers_measured: usize = 0,
    n_blocks_measured: usize = 0,
    mean_k_cos: f64 = 0.0,
    mean_v_cos: f64 = 0.0,
    mean_k_rel_l2: f64 = 0.0,
    mean_v_rel_l2: f64 = 0.0,
    min_k_cos: f64 = 1.0,
    min_v_cos: f64 = 1.0,
    max_k_rel_l2: f64 = 0.0,
    max_v_rel_l2: f64 = 0.0,
    has_non_finite: bool = false,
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

/// Full causal GPU + host session snapshot for exact P6-G4 rollback across hybrid GDN +
/// full-attention stacks, hierarchical summaries, bounded caches, and causal microgroup routes.
pub const MetalCausalSessionSnapshot = struct {
    pub const SavedKvCache = struct {
        buf: ?Buffer = null,
        len: usize = 0,
        was_allocated: bool = false,

        fn deinit(self: *SavedKvCache) void {
            if (self.buf) |*b| {
                b.deinit();
                self.buf = null;
            }
            self.len = 0;
            self.was_allocated = false;
        }
    };

    pub const SavedGdnStack = struct {
        buf: ?Buffer = null,
        needs_zero: bool = false,
        was_allocated: bool = false,

        fn deinit(self: *SavedGdnStack) void {
            if (self.buf) |*b| {
                b.deinit();
                self.buf = null;
            }
            self.needs_zero = false;
            self.was_allocated = false;
        }
    };

    pub const SavedExtremaLevel = struct {
        count: usize = 0,
        k_min: []f32 = &.{},
        k_max: []f32 = &.{},
        mu_k: []f32 = &.{},
        mu_v: []f32 = &.{},
        token_counts: []u32 = &.{},
        blk_starts: []u32 = &.{},
        blk_ends: []u32 = &.{},
        tok_starts: []u32 = &.{},
        tok_ends: []u32 = &.{},

        fn deinit(self: *SavedExtremaLevel, allocator: std.mem.Allocator) void {
            if (self.k_min.len > 0) allocator.free(self.k_min);
            if (self.k_max.len > 0) allocator.free(self.k_max);
            if (self.mu_k.len > 0) allocator.free(self.mu_k);
            if (self.mu_v.len > 0) allocator.free(self.mu_v);
            if (self.token_counts.len > 0) allocator.free(self.token_counts);
            if (self.blk_starts.len > 0) allocator.free(self.blk_starts);
            if (self.blk_ends.len > 0) allocator.free(self.blk_ends);
            if (self.tok_starts.len > 0) allocator.free(self.tok_starts);
            if (self.tok_ends.len > 0) allocator.free(self.tok_ends);
            self.* = .{};
        }
    };

    pub const SavedExtremaTree = struct {
        levels: []SavedExtremaLevel = &.{},
        total_tokens: usize = 0,

        fn deinit(self: *SavedExtremaTree, allocator: std.mem.Allocator) void {
            for (self.levels) |*lvl| lvl.deinit(allocator);
            if (self.levels.len > 0) allocator.free(self.levels);
            self.levels = &.{};
            self.total_tokens = 0;
        }
    };

    pub const SavedQueryPool = struct {
        data: []f32 = &.{},
        step_ids: []u64 = &.{},
        write_pos: usize = 0,
        count: usize = 0,
        last_step_id: u64 = 0,
        has_last_step: bool = false,

        fn deinit(self: *SavedQueryPool, allocator: std.mem.Allocator) void {
            if (self.data.len > 0) allocator.free(self.data);
            if (self.step_ids.len > 0) allocator.free(self.step_ids);
            self.* = .{};
        }
    };

    pub const SavedTokenCount = struct {
        tok: u32,
        count: u32,
    };

    allocator: std.mem.Allocator,
    num_levels: usize,
    mode: GenerationMode,
    kv_precision: KvPrecision,
    prefill_mode: Phase5PrefillMode,

    // GPU KV & GDN recurrent state buffers
    enc_kv: []SavedKvCache = &.{},
    dec_kv: []SavedKvCache = &.{},
    swa_kv: SavedKvCache = .{},
    enc_gdn: []SavedGdnStack = &.{},
    dec_gdn: []SavedGdnStack = &.{},
    swa_gdn: SavedGdnStack = .{},
    recall_kv: SavedKvCache = .{},
    bg_summary_kv: SavedKvCache = .{},
    bg_k_minmax: SavedKvCache = .{},
    oracle_exact_k: SavedKvCache = .{},
    compressed_kv_i8: SavedKvCache = .{},

    // Auxiliary GPU state buffers
    indexer_k_buf: ?Buffer = null,
    indexer_k_len: usize = 0,
    bg_log_w_buf: ?Buffer = null,
    bg_frontier_ids: ?Buffer = null,
    p5_layer_bg_log_w: ?Buffer = null,
    p5_layer_bg_node_ids: ?Buffer = null,
    open_enc_states: []?Buffer = &.{},
    open_enc_counts: [MAX_LEVELS]usize = @splat(0),
    open_bottleneck: ?Buffer = null,
    open_bottleneck_len: usize = 0,
    state_buf: ?Buffer = null,
    logits_readback: ?Buffer = null,
    greedy_tok_buf: ?Buffer = null,

    // Host-side mutable router, cache directory, penalty, and session state
    p5_extrema_trees: []?SavedExtremaTree = &.{},
    p5_query_pools: []?SavedQueryPool = &.{},
    p5_cache_dir: ?cache_p5.HistoricalCacheDirectory.Snapshot = null,
    compressed_kv_index: ?CompressedKvBlockIndex.Snapshot = null,
    compressed_kv_write_cursor: usize = 0,
    causal_group_routes: []MetalSession.CausalGroupLayerRoute = &.{},
    causal_routes_invalidated_by_decode: bool = false,
    penalty_prompt_seen: []u32 = &.{},
    penalty_generated_counts: []SavedTokenCount = &.{},
    open_tokens: []u32 = &.{},
    open_tokens_len: usize = 0,
    meta_pending_tokens: []u32 = &.{},
    meta_pending_len: usize = 0,
    history_tokens: []u32 = &.{},
    retained_tokens: []u32 = &.{},
    last_logits: []f32 = &.{},

    counters: GenerationCounters = .{},
    sampler: generation.Sampler = undefined,
    swa_tokens_written: usize = 0,
    active_dec0_chunk_idx: usize = 0,
    bg_blocks_written: usize = 0,
    dec0_prefix_pending: bool = false,
    dec0_prefix_chunk_idx: usize = 0,
    pending_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    pending_recall_count: usize = 0,
    resident_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    resident_recall_count: usize = 0,
    last_used_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    last_used_recall_count: usize = 0,
    recall_kv_dirty: bool = false,
    recall_scores_pending_meta_g: usize = 0,
    router_scores_pending_elig: usize = 0,
    router_refresh_events: u64 = 0,
    last_eligible_blocks: usize = 0,
    p5_decode_pending_step: ?u64 = null,
    p5_decode_pending_blk_commit: ?usize = null,
    p5_pending_salience_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    p5_pending_salience_rkv_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    p5_pending_salience_count: usize = 0,
    fixed_step_trace_cursor: usize = 0,
    p6_perlayer_decode_blocks: [MAX_STATE_PROBE_LAYERS][photon.MAX_SPARSE_RECALL_K]u32 = @splat(@splat(0)),
    p6_perlayer_decode_counts: [MAX_STATE_PROBE_LAYERS]usize = @splat(0),
    p6_perlayer_decode_bg_counts: [MAX_STATE_PROBE_LAYERS]usize = @splat(0),
    p6_perlayer_decode_active: bool = false,
    has_gpu_argmax_tok: bool = false,
    is_prefilled: bool = false,
    lower_encoders_released: bool = false,
    total_gpu_bytes: u64 = 0,

    pub fn deinit(self: *MetalCausalSessionSnapshot) void {
        for (self.enc_kv) |*s| s.deinit();
        if (self.enc_kv.len > 0) self.allocator.free(self.enc_kv);
        for (self.dec_kv) |*s| s.deinit();
        if (self.dec_kv.len > 0) self.allocator.free(self.dec_kv);
        self.swa_kv.deinit();

        for (self.enc_gdn) |*s| s.deinit();
        if (self.enc_gdn.len > 0) self.allocator.free(self.enc_gdn);
        for (self.dec_gdn) |*s| s.deinit();
        if (self.dec_gdn.len > 0) self.allocator.free(self.dec_gdn);
        self.swa_gdn.deinit();

        self.recall_kv.deinit();
        self.bg_summary_kv.deinit();
        self.bg_k_minmax.deinit();
        self.oracle_exact_k.deinit();
        self.compressed_kv_i8.deinit();

        if (self.indexer_k_buf) |*b| b.deinit();
        if (self.bg_log_w_buf) |*b| b.deinit();
        if (self.bg_frontier_ids) |*b| b.deinit();
        if (self.p5_layer_bg_log_w) |*b| b.deinit();
        if (self.p5_layer_bg_node_ids) |*b| b.deinit();
        for (self.open_enc_states) |*maybe_b| {
            if (maybe_b.*) |*b| b.deinit();
        }
        if (self.open_enc_states.len > 0) self.allocator.free(self.open_enc_states);
        if (self.open_bottleneck) |*b| b.deinit();
        if (self.state_buf) |*b| b.deinit();
        if (self.logits_readback) |*b| b.deinit();
        if (self.greedy_tok_buf) |*b| b.deinit();

        for (self.p5_extrema_trees) |*t| {
            if (t.*) |*tree| tree.deinit(self.allocator);
        }
        if (self.p5_extrema_trees.len > 0) self.allocator.free(self.p5_extrema_trees);
        for (self.p5_query_pools) |*p| {
            if (p.*) |*pool| pool.deinit(self.allocator);
        }
        if (self.p5_query_pools.len > 0) self.allocator.free(self.p5_query_pools);
        if (self.p5_cache_dir) |*d| d.deinit();
        if (self.compressed_kv_index) |*idx| idx.deinit();
        if (self.causal_group_routes.len > 0) self.allocator.free(self.causal_group_routes);
        if (self.penalty_prompt_seen.len > 0) self.allocator.free(self.penalty_prompt_seen);
        if (self.penalty_generated_counts.len > 0) self.allocator.free(self.penalty_generated_counts);
        if (self.open_tokens.len > 0) self.allocator.free(self.open_tokens);
        if (self.meta_pending_tokens.len > 0) self.allocator.free(self.meta_pending_tokens);
        if (self.history_tokens.len > 0) self.allocator.free(self.history_tokens);
        if (self.retained_tokens.len > 0) self.allocator.free(self.retained_tokens);
        if (self.last_logits.len > 0) self.allocator.free(self.last_logits);

        self.enc_kv = &.{};
        self.dec_kv = &.{};
        self.enc_gdn = &.{};
        self.dec_gdn = &.{};
        self.open_enc_states = &.{};
        self.p5_extrema_trees = &.{};
        self.p5_query_pools = &.{};
        self.causal_group_routes = &.{};
        self.penalty_prompt_seen = &.{};
        self.penalty_generated_counts = &.{};
        self.open_tokens = &.{};
        self.meta_pending_tokens = &.{};
        self.history_tokens = &.{};
        self.retained_tokens = &.{};
        self.last_logits = &.{};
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

    if (snap.kv_precision == .f32) {
        const active_bytes = try checkedFloatBytes(q_match * kv_dim);
        for (0..dst.active_layers) |li| {
            const li_u64: u64 = @intCast(li);
            try cmd.encodeBlitCopy(&snap.kv_buf, li_u64 * snap.layer_bytes, dst_buf, li_u64 * dst.layer_bytes, active_bytes);
            try cmd.encodeBlitCopy(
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
        for (0..dst.active_layers) |li| {
            const li_u64: u64 = @intCast(li);
            try cmd.encodeBlitCopy(&snap.kv_buf, li_u64 * snap.layer_bytes, dst_buf, li_u64 * dst.layer_bytes, active_q_bytes);
            try cmd.encodeBlitCopy(
                &snap.kv_buf,
                snap.v_base_offset + li_u64 * snap.layer_bytes,
                dst_buf,
                dst.v_base_offset + li_u64 * dst.layer_bytes,
                active_q_bytes,
            );
            try cmd.encodeBlitCopy(
                &snap.kv_buf,
                snap.k_scales_offset + li_u64 * snap.scale_layer_bytes,
                dst_buf,
                dst.k_scales_offset + li_u64 * dst.scale_layer_bytes,
                active_s_bytes,
            );
            try cmd.encodeBlitCopy(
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

    for (0..num_levels) |lvl| {
        const q_cap = prompt_aligned.len / cum_strides[lvl + 1];
        const src_kv = &enc_kv[lvl];
        const src_buf = if (src_kv.buf) |*b| b else return error.KvCacheOverflow;
        std.debug.assert(src_kv.len >= q_cap);

        const out_bytes = try checkedFloatBytes(q_cap * d_model);
        var enc_out_buf = try device.allocPrivate(@intCast(out_bytes));
        errdefer enc_out_buf.deinit();
        try cmd.encodeBlitCopy(enc_out_slices[lvl].buffer, enc_out_slices[lvl].offset, &enc_out_buf, 0, out_bytes);

        const enc_n_layers = src_kv.active_layers;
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
                try cmd.encodeBlitCopy(src_buf, li_u64 * src_kv.layer_bytes, &kv_buf, li_u64 * layer_bytes, active_bytes);
                try cmd.encodeBlitCopy(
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
                try cmd.encodeBlitCopy(src_buf, li_u64 * src_kv.layer_bytes, &kv_buf, li_u64 * layer_bytes, active_q_bytes);
                try cmd.encodeBlitCopy(
                    src_buf,
                    src_kv.v_base_offset + li_u64 * src_kv.layer_bytes,
                    &kv_buf,
                    v_base + li_u64 * layer_bytes,
                    active_q_bytes,
                );
                try cmd.encodeBlitCopy(
                    src_buf,
                    src_kv.k_scales_offset + li_u64 * src_kv.scale_layer_bytes,
                    &kv_buf,
                    k_scales_off + li_u64 * scale_layer_bytes,
                    active_s_bytes,
                );
                try cmd.encodeBlitCopy(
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
            try cmd.encodeBlitCopy(idx_src, 0, &idx_dst, 0, idx_bytes);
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

fn sliceRowOffset(s: BufferSlice, row: usize, stride: usize) BufferSlice {
    return BufferSlice.at(s.buffer, s.offset + @as(u64, @intCast(row * stride)) * @sizeOf(f32));
}

const LinearContext = struct {
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib = null,
    gdn: ?*const GdnKernelLib = null,
    precision: WeightPrecision = .f32,
    f16_scratch: ?BufferSlice = null,
    hint8_x_rot: ?BufferSlice = null,
    hint8_x_rot_elems: usize = 0,
    hint8_x_rot_max_m: usize = 1,
    use_fused_hint8_decode: bool = false,
    gpu_stats: ?*MetalGpuStats = null,

    fn canFusedHint8Pc(self: LinearContext, m: usize, k: usize) bool {
        if (!self.use_fused_hint8_decode or m != 1 or k == 0 or (k % 256) != 0) return false;
        if (self.hint8_x_rot == null or k > self.hint8_x_rot_elems) return false;
        return self.int8 != null;
    }

    fn canFusedHint8PcM(self: LinearContext, m: usize, k: usize) bool {
        if (!self.use_fused_hint8_decode or m == 0 or m > self.hint8_x_rot_max_m or k == 0 or (k % 256) != 0) return false;
        if (self.hint8_x_rot == null or m * k > self.hint8_x_rot_elems) return false;
        return self.int8 != null;
    }

    fn useNaxF16(self: LinearContext, m: usize) bool {
        if (self.precision != .i8_row_f16) return false;
        if (m < Int8KernelLib.nax_f16_min_m) return false;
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
                if (self.canFusedHint8Pc(m, k)) {
                    const x_rot = self.hint8_x_rot.?;
                    try ik.encodeRotateHint8B256(enc, x, x_rot, 1, k, w_h8.seed);
                    enc.memoryBarrier();
                    try ik.encodeGemvHint8PcPreRotated(enc, x_rot, w_h8.weights, w_h8.scales, bias, out, 1, n, k);
                    enc.memoryBarrier();
                    if (self.gpu_stats) |gs| gs.int8_matvec_dispatches += 1;
                } else {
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

    const fused_h8_in = lin.canFusedHint8PcM(seq_len, d) and
        gdn_w.in_proj_qkv == .hint8_pc and gdn_w.in_proj_z == .hint8_pc and
        gdn_w.in_proj_a == .hint8_pc and gdn_w.in_proj_b == .hint8_pc and
        gdn_w.in_proj_qkv.hint8_pc.seed == gdn_w.in_proj_z.hint8_pc.seed and
        gdn_w.in_proj_qkv.hint8_pc.seed == gdn_w.in_proj_a.hint8_pc.seed and
        gdn_w.in_proj_qkv.hint8_pc.seed == gdn_w.in_proj_b.hint8_pc.seed;

    if (fused_h8_in) {
        const ik = lin.int8.?;
        const x_rot = lin.hint8_x_rot.?;
        try ik.encodeRmsNormRotateHint8B256(enc, input, weights.attn_norm, x_rot, seq_len, d, cfg.norm_eps, gdn_w.in_proj_qkv.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_qkv.hint8_pc.weights, gdn_w.in_proj_qkv.hint8_pc.scales, null, qkv_buf, seq_len, conv_dim, d);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_z.hint8_pc.weights, gdn_w.in_proj_z.hint8_pc.scales, null, z_buf, seq_len, val_dim, d);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_a.hint8_pc.weights, gdn_w.in_proj_a.hint8_pc.scales, null, a_buf, seq_len, hv, d);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_b.hint8_pc.weights, gdn_w.in_proj_b.hint8_pc.scales, null, b_buf, seq_len, hv, d);
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 4;
        enc.memoryBarrier();
    } else {
        // 1. Attention RMSNorm
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, normed, seq_len, d, cfg.norm_eps);
        enc.memoryBarrier();

        // 2. Linear projections: in_proj_qkv, in_proj_z, in_proj_a, in_proj_b
        try lin.encodeLinear(enc, normed, gdn_w.in_proj_qkv, null, qkv_buf, seq_len, conv_dim, d);
        try lin.encodeLinear(enc, normed, gdn_w.in_proj_z, null, z_buf, seq_len, val_dim, d);
        try lin.encodeLinear(enc, normed, gdn_w.in_proj_a, null, a_buf, seq_len, hv, d);
        try lin.encodeLinear(enc, normed, gdn_w.in_proj_b, null, b_buf, seq_len, hv, d);
        enc.memoryBarrier();
    }

    // 3. Select persistent or fresh-zero stateless GDN state
    var conv_state = tmp_conv;
    var ssm_state = tmp_ssm;
    if (state_opt) |st| {
        conv_state = st.conv_state;
        ssm_state = st.ssm_state;
    } else {
        try encodeZeroFloats(kernels, enc, tmp_conv, conv_dim * ck);
        try encodeZeroFloats(kernels, enc, tmp_ssm, hv * d_k * d_v);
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
    const fused_h8_tail = lin.canFusedHint8PcM(seq_len, val_dim) and
        lin.canFusedHint8PcM(seq_len, d) and
        lin.canFusedHint8PcM(seq_len, ff) and
        gdn_w.out_proj == .hint8_pc and
        weights.w_gate == .hint8_pc and weights.w_up == .hint8_pc and weights.w_down == .hint8_pc and
        weights.w_gate.hint8_pc.seed == weights.w_up.hint8_pc.seed;

    if (fused_h8_tail) {
        const ik = lin.int8.?;
        const x_rot = lin.hint8_x_rot.?;
        try ik.encodeRotateHint8B256(enc, gdn_out, x_rot, seq_len, val_dim, gdn_w.out_proj.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, gdn_w.out_proj.hint8_pc.weights, gdn_w.out_proj.hint8_pc.scales, null, input, mid, seq_len, d, val_dim);
        enc.memoryBarrier();
        try ik.encodeRmsNormRotateHint8B256(enc, mid, weights.ffn_norm, x_rot, seq_len, d, cfg.norm_eps, weights.w_gate.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedSwiGlu(enc, x_rot, weights.w_gate.hint8_pc.weights, weights.w_gate.hint8_pc.scales, weights.w_up.hint8_pc.weights, weights.w_up.hint8_pc.scales, ffn_gate, seq_len, ff, d);
        enc.memoryBarrier();
        try ik.encodeRotateHint8B256(enc, ffn_gate, x_rot, seq_len, ff, weights.w_down.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, weights.w_down.hint8_pc.weights, weights.w_down.hint8_pc.scales, null, mid, out, seq_len, d, ff);
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
        enc.memoryBarrier();
    } else {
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

        try encodeZeroFloats(kernels, enc, tmp_conv, conv_state_elems);
        try encodeZeroFloats(kernels, enc, tmp_ssm, ssm_state_elems);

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
    } else if (lin.canFusedHint8PcM(seq_len, cfg.d_model) and
        weights.w_q == .hint8_pc and weights.w_k == .hint8_pc and weights.w_v == .hint8_pc and
        weights.w_q.hint8_pc.seed == weights.w_k.hint8_pc.seed and
        weights.w_q.hint8_pc.seed == weights.w_v.hint8_pc.seed)
    {
        const ik = lin.int8.?;
        const x_rot = lin.hint8_x_rot.?;
        const q_dst = if (has_attn_output_gate) q_gate_slice.? else scratch.q;
        try ik.encodeRmsNormRotateHint8B256(enc, input, weights.attn_norm, x_rot, seq_len, cfg.d_model, cfg.norm_eps, weights.w_q.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, weights.w_q.hint8_pc.weights, weights.w_q.hint8_pc.scales, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, weights.w_k.hint8_pc.weights, weights.w_k.hint8_pc.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, weights.w_v.hint8_pc.weights, weights.w_v.hint8_pc.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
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
    const fused_h8_tail = lin.canFusedHint8PcM(seq_len, q_dim) and
        lin.canFusedHint8PcM(seq_len, cfg.d_model) and
        lin.canFusedHint8PcM(seq_len, cfg.d_ff) and
        weights.w_o == .hint8_pc and
        weights.w_gate == .hint8_pc and weights.w_up == .hint8_pc and weights.w_down == .hint8_pc and
        weights.w_gate.hint8_pc.seed == weights.w_up.hint8_pc.seed;

    if (fused_h8_tail) {
        const ik = lin.int8.?;
        const x_rot = lin.hint8_x_rot.?;
        try ik.encodeRotateHint8B256(enc, scratch.attn_ctx, x_rot, seq_len, q_dim, weights.w_o.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, weights.w_o.hint8_pc.weights, weights.w_o.hint8_pc.scales, null, input, scratch.mid, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();
        try ik.encodeRmsNormRotateHint8B256(enc, scratch.mid, weights.ffn_norm, x_rot, seq_len, cfg.d_model, cfg.norm_eps, weights.w_gate.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedSwiGlu(enc, x_rot, weights.w_gate.hint8_pc.weights, weights.w_gate.hint8_pc.scales, weights.w_up.hint8_pc.weights, weights.w_up.hint8_pc.scales, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();
        try ik.encodeRotateHint8B256(enc, scratch.ffn_gate, x_rot, seq_len, cfg.d_ff, weights.w_down.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, weights.w_down.hint8_pc.weights, weights.w_down.hint8_pc.scales, null, scratch.mid, out, seq_len, cfg.d_model, cfg.d_ff);
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
        enc.memoryBarrier();
    } else if (seq_len == 1 and all_i8_row) {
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
            try gs.encodeZeroIfNeeded(lin.kernels, enc);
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

const MetalBgSummaryCtx = struct {
    bg_kv: KvCacheBuffers,
    bg_log_w: BufferSlice,
    bg_node_ids: ?BufferSlice = null,
    bg_count: usize,
};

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
    bg_ctx: ?MetalBgSummaryCtx,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    prefix_len: usize,
    chunk_size: usize,
    swa_window: usize,
    tok_pos: usize,
    g1_attn_ctx_dst: ?BufferSlice,
) RuntimeError!void {
    const kernels = lin.kernels;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = if (has_attn_output_gate) 2 * q_dim else q_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ring_cap = ring_kv.max_seq;
    const use_recall = (recall_len > 0 and recall_kv != null);

    const all_i8_row = !has_attn_output_gate and layerIsAllI8Row(weights) and lin.int8 != null;
    const fused_h8_qkv = lin.canFusedHint8Pc(seq_len, cfg.d_model) and
        weights.w_q == .hint8_pc and weights.w_k == .hint8_pc and weights.w_v == .hint8_pc and
        weights.w_q.hint8_pc.seed == weights.w_k.hint8_pc.seed and
        weights.w_q.hint8_pc.seed == weights.w_v.hint8_pc.seed;

    if (fused_h8_qkv) {
        const ik = lin.int8.?;
        const x_rot = lin.hint8_x_rot.?;
        const q_dst = if (has_attn_output_gate) q_gate_slice.? else scratch.q;
        try ik.encodeRmsNormRotateHint8B256(enc, input, weights.attn_norm, x_rot, 1, cfg.d_model, cfg.norm_eps, weights.w_q.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, weights.w_q.hint8_pc.weights, weights.w_q.hint8_pc.scales, weights.q_bias, q_dst, 1, q_proj_out, cfg.d_model);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, weights.w_k.hint8_pc.weights, weights.w_k.hint8_pc.scales, weights.k_bias, scratch.k, 1, kv_dim, cfg.d_model);
        try ik.encodeGemvHint8PcPreRotated(enc, x_rot, weights.w_v.hint8_pc.weights, weights.w_v.hint8_pc.scales, weights.v_bias, scratch.v, 1, kv_dim, cfg.d_model);
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
    } else {
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        if (seq_len == 1 and all_i8_row) {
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
        } else {
            const q_dst = if (has_attn_output_gate) q_gate_slice.? else scratch.q;
            try lin.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, q_dst, seq_len, q_proj_out, cfg.d_model);
            try lin.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
            try lin.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        }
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

    if (bg_ctx) |bg| {
        const rkv_k = if (use_recall) recall_kv.?.k_cache else ring_kv.k_cache;
        const rkv_v = if (use_recall) recall_kv.?.v_cache else ring_kv.v_cache;
        if (bg.bg_node_ids) |node_ids| {
            try kernels.encodeCausalSdpaSwaRecallBgIndexed(
                enc,
                scratch.q,
                pref_kv.k_cache,
                pref_kv.v_cache,
                rkv_k,
                rkv_v,
                ring_kv.k_cache,
                ring_kv.v_cache,
                bg.bg_kv.k_cache,
                bg.bg_kv.v_cache,
                bg.bg_log_w,
                node_ids,
                scratch.attn_ctx,
                seq_len,
                prefix_len,
                if (use_recall) recall_len else 0,
                bg.bg_count,
                chunk_size,
                swa_window,
                tok_pos,
                ring_cap,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
            );
        } else {
            try kernels.encodeCausalSdpaSwaRecallBg(
                enc,
                scratch.q,
                pref_kv.k_cache,
                pref_kv.v_cache,
                rkv_k,
                rkv_v,
                ring_kv.k_cache,
                ring_kv.v_cache,
                bg.bg_kv.k_cache,
                bg.bg_kv.v_cache,
                bg.bg_log_w,
                scratch.attn_ctx,
                seq_len,
                prefix_len,
                if (use_recall) recall_len else 0,
                bg.bg_count,
                chunk_size,
                swa_window,
                tok_pos,
                ring_cap,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
            );
        }
    } else if (use_recall) {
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

    if (g1_attn_ctx_dst) |dst| {
        try encodeCopyFloats(kernels, enc, scratch.attn_ctx, dst, 1, q_dim);
        enc.memoryBarrier();
    }

    if (has_attn_output_gate) {
        const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
        try gdn_lib.encodeAttnOutputGate(enc, scratch.attn_ctx, attn_gate_slice.?, seq_len * q_dim);
        enc.memoryBarrier();
    }

    const fused_h8_tail = lin.canFusedHint8Pc(seq_len, q_dim) and
        lin.canFusedHint8Pc(seq_len, cfg.d_model) and
        lin.canFusedHint8Pc(seq_len, cfg.d_ff) and
        weights.w_o == .hint8_pc and
        weights.w_gate == .hint8_pc and weights.w_up == .hint8_pc and weights.w_down == .hint8_pc and
        weights.w_gate.hint8_pc.seed == weights.w_up.hint8_pc.seed;

    if (fused_h8_tail) {
        const ik = lin.int8.?;
        const x_rot = lin.hint8_x_rot.?;
        try ik.encodeRotateHint8B256(enc, scratch.attn_ctx, x_rot, 1, q_dim, weights.w_o.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, weights.w_o.hint8_pc.weights, weights.w_o.hint8_pc.scales, null, input, scratch.mid, 1, cfg.d_model, q_dim);
        enc.memoryBarrier();
        try ik.encodeRmsNormRotateHint8B256(enc, scratch.mid, weights.ffn_norm, x_rot, 1, cfg.d_model, cfg.norm_eps, weights.w_gate.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedSwiGlu(enc, x_rot, weights.w_gate.hint8_pc.weights, weights.w_gate.hint8_pc.scales, weights.w_up.hint8_pc.weights, weights.w_up.hint8_pc.scales, scratch.ffn_gate, 1, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();
        try ik.encodeRotateHint8B256(enc, scratch.ffn_gate, x_rot, 1, cfg.d_ff, weights.w_down.hint8_pc.seed);
        enc.memoryBarrier();
        try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, weights.w_down.hint8_pc.weights, weights.w_down.hint8_pc.scales, null, scratch.mid, out, 1, cfg.d_model, cfg.d_ff);
        if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
        enc.memoryBarrier();
    } else if (seq_len == 1 and all_i8_row) {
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
        return reserveWithHalo(planner, cfg, total_pref_rows, num_tokens, 0);
    }

    fn reserveWithHalo(
        planner: *ArenaPlanner,
        cfg: *const PhotonConfig,
        total_pref_rows: usize,
        num_tokens: usize,
        halo_rows: usize,
    ) RuntimeError!SwaBatchedScratchLayout {
        const pref_rows = @max(total_pref_rows, 1);
        const tok_rows = @max(num_tokens, 1);
        const kv_tok_rows = tok_rows + halo_rows;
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
            .k_tok = try planner.reserveFloats(kv_tok_rows * kv_dim),
            .v_tok = try planner.reserveFloats(kv_tok_rows * kv_dim),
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
    capture_bg_kv: ?*MetalKvCache,
    bg_block_size: usize,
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
        capture_bg_kv,
        null,
        null,
        null,
        null,
        0,
        0,
        0,
        bg_block_size,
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
    capture_bg_kv: ?*MetalKvCache,
    capture_bg_minmax_kv: ?*MetalKvCache,
    capture_oracle_k: ?*MetalKvCache,
    capture_compressed_kv: ?*MetalKvCache,
    capture_compressed_dst_slots: ?BufferSlice,
    bg_tree_l1_base: usize,
    bg_tree_l2_base: usize,
    bg_tree_l3_base: usize,
    bg_block_size: usize,
    swa_gdn: ?*MetalGdnStackState,
    recall_ctx: ?MetalPrefillRecallCtx,
) RuntimeError!void {
    return encodeSwaDecoderStackBatchedWithRecallAtOffsetTiled(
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
        start_chunk_idx,
        start_tok_pos,
        0,
        0,
        null,
        out_prefix0_last,
        out_tokens,
        capture_pref_kv,
        capture_swa_kv,
        capture_bg_kv,
        capture_bg_minmax_kv,
        capture_oracle_k,
        capture_compressed_kv,
        capture_compressed_dst_slots,
        bg_tree_l1_base,
        bg_tree_l2_base,
        bg_tree_l3_base,
        bg_block_size,
        swa_gdn,
        recall_ctx,
        false,
        0,
        null,
    );
}

fn encodeSwaDecoderStackBatchedWithRecallAtOffsetTiled(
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
    tile_tok_off: usize,
    halo_len: usize,
    halo_src_swa_kv: ?*const MetalKvCache,
    out_prefix0_last: ?BufferSlice,
    out_tokens: ?BufferSlice,
    capture_pref_kv: ?*MetalKvCache,
    capture_swa_kv: ?*MetalKvCache,
    capture_bg_kv: ?*MetalKvCache,
    capture_bg_minmax_kv: ?*MetalKvCache,
    capture_oracle_k: ?*MetalKvCache,
    capture_compressed_kv: ?*MetalKvCache,
    capture_compressed_dst_slots: ?BufferSlice,
    bg_tree_l1_base: usize,
    bg_tree_l2_base: usize,
    bg_tree_l3_base: usize,
    bg_block_size: usize,
    swa_gdn: ?*MetalGdnStackState,
    recall_ctx: ?MetalPrefillRecallCtx,
    dense_exact_prefill: bool,
    swa_window_override: usize,
    g1_probe_opt: ?*MetalG1StepProbe,
) RuntimeError!void {
    const kernels = lin.kernels;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const rotary_dim = cfg.rotaryDim();
    const has_gate = cfg.has_attn_output_gate;
    const swa_window: usize = if (swa_window_override > 0) swa_window_override else cfg.local_swa_window;
    const ring_cap = if (capture_swa_kv) |skv| skv.capacity else swa_window + 1;
    const total_pref_rows = num_chunks * r_1;
    const halo_bytes = @as(u64, @intCast(halo_len * kv_dim)) * @sizeOf(f32);

    if (swa_gdn) |sg| {
        if (sg.gdn_layer_count > 0) {
            try sg.encodeZeroIfNeeded(kernels, enc);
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
            const k_tok_cur = BufferSlice.at(scratch_buf, layout.k_tok + halo_bytes);
            const v_tok_cur = BufferSlice.at(scratch_buf, layout.v_tok + halo_bytes);
            if (halo_len > 0) {
                const h_skv = halo_src_swa_kv orelse return error.KvCacheOverflow;
                const h_bufs = try h_skv.layerBuffers(layer_idx);
                try kernels.encodeKvRingUnpackHalo(
                    enc,
                    h_bufs.k_cache,
                    h_bufs.v_cache,
                    k_tok,
                    v_tok,
                    halo_len,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_tok_pos - halo_len,
                    h_skv.capacity,
                );
            }
            if (use_tok_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                try kernels.encodeRmsNormToF16(enc, tok_in, lw.attn_norm, x_f16, num_tokens, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, q_tok, num_tokens, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, k_tok_cur, num_tokens, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, v_tok_cur, num_tokens, kv_dim, d);
                if (lin.gpu_stats) |gs| gs.int8_nax_f16_dispatches += 3;
            } else {
                try kernels.encodeRmsNorm(enc, tok_in, lw.attn_norm, normed, num_tokens, d, cfg.norm_eps);
                enc.memoryBarrier();
                const q_dst = if (has_gate) BufferSlice.at(scratch_buf, layout.q_gate) else q_tok;
                try lin.encodeLinear(enc, normed, lw.w_q, lw.q_bias, q_dst, num_tokens, q_proj_out, d);
                try lin.encodeLinear(enc, normed, lw.w_k, lw.k_bias, k_tok_cur, num_tokens, kv_dim, d);
                try lin.encodeLinear(enc, normed, lw.w_v, lw.v_bias, v_tok_cur, num_tokens, kv_dim, d);
            }
            enc.memoryBarrier();

            if (has_gate) {
                const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeSplitQGate(enc, BufferSlice.at(scratch_buf, layout.q_gate), q_tok, BufferSlice.at(scratch_buf, layout.attn_gate), num_tokens, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }

            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try kernels.encodeRmsNorm(enc, q_tok, qn, q_tok, num_tokens * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try kernels.encodeRmsNorm(enc, k_tok_cur, kn, k_tok_cur, num_tokens * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }

            if (use_rope) {
                try kernels.encodePartialRopeInPlace(enc, q_tok, num_tokens, cfg.n_heads, cfg.head_dim, rotary_dim, start_tok_pos + r_1, cfg.rope_theta);
                try kernels.encodePartialRopeInPlace(enc, k_tok_cur, num_tokens, cfg.n_kv_heads, cfg.head_dim, rotary_dim, start_tok_pos + r_1, cfg.rope_theta);
                enc.memoryBarrier();
            }

            if (capture_swa_kv) |skv| {
                const skv_bufs = try skv.layerBuffers(layer_idx);
                const tail_start: usize = if (num_tokens > ring_cap) num_tokens - ring_cap else 0;
                const tail_len = num_tokens - tail_start;
                const tail_off = @as(u64, @intCast(tail_start * kv_dim)) * @sizeOf(f32);
                try kernels.encodeKvRingAppend(
                    enc,
                    BufferSlice.at(scratch_buf, layout.k_tok + halo_bytes + tail_off),
                    BufferSlice.at(scratch_buf, layout.v_tok + halo_bytes + tail_off),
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

            if (capture_bg_kv) |bgkv| {
                if (bg_block_size > 0 and num_tokens >= bg_block_size) {
                    const dst_blk_off = start_tok_pos / bg_block_size;
                    const max_blks = if (bgkv.capacity > dst_blk_off) bgkv.capacity - dst_blk_off else 0;
                    const n_blks = @min(num_tokens / bg_block_size, max_blks);
                    if (n_blks > 0) {
                        const bg_bufs = try bgkv.layerBuffers(layer_idx);
                        if (capture_bg_minmax_kv) |mmkv| {
                            const mm_bufs = try mmkv.layerBuffers(layer_idx);
                            try kernels.encodeSummarizeKvBlocksMinMax(
                                enc,
                                k_tok_cur,
                                v_tok_cur,
                                bg_bufs.k_cache,
                                bg_bufs.v_cache,
                                mm_bufs.k_cache,
                                mm_bufs.v_cache,
                                0,
                                dst_blk_off,
                                n_blks,
                                bg_block_size,
                                0,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                            );
                        } else {
                            try kernels.encodeSummarizeKvBlocks(
                                enc,
                                k_tok_cur,
                                v_tok_cur,
                                bg_bufs.k_cache,
                                bg_bufs.v_cache,
                                0,
                                dst_blk_off,
                                n_blks,
                                bg_block_size,
                                0,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                            );
                        }
                        enc.memoryBarrier();
                        if (bg_tree_l1_base > 0) {
                            const l1_start = dst_blk_off / BG_TREE_FANOUT;
                            const l1_end = (dst_blk_off + n_blks) / BG_TREE_FANOUT;
                            if (l1_end > l1_start) {
                                try kernels.encodeSummarizeKvBlocks(
                                    enc,
                                    bg_bufs.k_cache,
                                    bg_bufs.v_cache,
                                    bg_bufs.k_cache,
                                    bg_bufs.v_cache,
                                    l1_start * BG_TREE_FANOUT,
                                    bg_tree_l1_base + l1_start,
                                    l1_end - l1_start,
                                    BG_TREE_FANOUT,
                                    0,
                                    cfg.n_kv_heads,
                                    cfg.head_dim,
                                );
                                enc.memoryBarrier();
                                const l2_start = l1_start / BG_TREE_FANOUT;
                                const l2_end = l1_end / BG_TREE_FANOUT;
                                if (l2_end > l2_start and bg_tree_l2_base > 0) {
                                    try kernels.encodeSummarizeKvBlocks(
                                        enc,
                                        bg_bufs.k_cache,
                                        bg_bufs.v_cache,
                                        bg_bufs.k_cache,
                                        bg_bufs.v_cache,
                                        bg_tree_l1_base + l2_start * BG_TREE_FANOUT,
                                        bg_tree_l2_base + l2_start,
                                        l2_end - l2_start,
                                        BG_TREE_FANOUT,
                                        0,
                                        cfg.n_kv_heads,
                                        cfg.head_dim,
                                    );
                                    enc.memoryBarrier();
                                    const l3_start = l2_start / BG_TREE_FANOUT;
                                    const l3_end = l2_end / BG_TREE_FANOUT;
                                    if (l3_end > l3_start and bg_tree_l3_base > 0) {
                                        try kernels.encodeSummarizeKvBlocks(
                                            enc,
                                            bg_bufs.k_cache,
                                            bg_bufs.v_cache,
                                            bg_bufs.k_cache,
                                            bg_bufs.v_cache,
                                            bg_tree_l2_base + l3_start * BG_TREE_FANOUT,
                                            bg_tree_l3_base + l3_start,
                                            l3_end - l3_start,
                                            BG_TREE_FANOUT,
                                            0,
                                            cfg.n_kv_heads,
                                            cfg.head_dim,
                                        );
                                        enc.memoryBarrier();
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (capture_compressed_kv) |ckv| {
                if (bg_block_size > 0 and (start_tok_pos % bg_block_size == 0) and capture_compressed_dst_slots != null) {
                    const n_blks = num_tokens / bg_block_size;
                    const slot_cap = ckv.capacity / bg_block_size;
                    if (n_blks > 0 and slot_cap > 0) {
                        const ckv_bufs = try ckv.layerBuffers(layer_idx);
                        try kernels.encodeQuantizeKvBlocksI8Checked(
                            enc,
                            k_tok_cur,
                            v_tok_cur,
                            capture_compressed_dst_slots.?,
                            ckv_bufs.k_cache,
                            ckv_bufs.v_cache,
                            ckv_bufs.k_scales.?,
                            ckv_bufs.v_scales.?,
                            0,
                            n_blks,
                            bg_block_size,
                            0,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            slot_cap,
                        );
                        enc.memoryBarrier();
                    }
                }
            }

            if (capture_oracle_k) |okv| {
                const max_toks = if (okv.capacity > start_tok_pos) okv.capacity - start_tok_pos else 0;
                const copy_toks = @min(num_tokens, max_toks);
                if (copy_toks > 0) {
                    const ok_bufs = try okv.layerBuffers(layer_idx);
                    const dst_off = @as(u64, @intCast(start_tok_pos * kv_dim)) * @sizeOf(f32);
                    try encodeCopyFloats(
                        kernels,
                        enc,
                        k_tok_cur,
                        BufferSlice.at(ok_bufs.k_cache.buffer, ok_bufs.k_cache.offset + dst_off),
                        copy_toks,
                        kv_dim,
                    );
                    try encodeCopyFloats(
                        kernels,
                        enc,
                        v_tok_cur,
                        BufferSlice.at(ok_bufs.v_cache.buffer, ok_bufs.v_cache.offset + dst_off),
                        copy_toks,
                        kv_dim,
                    );
                }
            }

            if (dense_exact_prefill) {
                const okv = capture_oracle_k orelse return error.KvCacheOverflow;
                if (start_tok_pos + num_tokens > okv.capacity) return error.KvCacheOverflow;
                // Ensure newly copied [start_tok_pos .. start_tok_pos + num_tokens) KV rows are visible before dense SDPA.
                enc.memoryBarrier();
                const ok_bufs = try okv.layerBuffers(layer_idx);
                try kernels.encodeCausalSdpaDensePrefixTiled(
                    enc,
                    q_tok,
                    k_pref,
                    v_pref,
                    ok_bufs.k_cache,
                    ok_bufs.v_cache,
                    attn_ctx,
                    num_tokens,
                    r_1,
                    c_1,
                    start_tok_pos,
                    start_chunk_idx,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            } else if (recall_ctx) |rctx| {
                const rkv_bufs = try rctx.recall_kv.layerBuffers(layer_idx);
                try kernels.encodeCausalSdpaSwaRecallPrefillWithHalo(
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
                    tile_tok_off,
                    halo_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            } else {
                try kernels.encodeCausalSdpaSwaWithHalo(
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
                    tile_tok_off,
                    0,
                    halo_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            }
            enc.memoryBarrier();

            if (g1_probe_opt) |g1p| {
                if (g1p.buf) |*gbuf| {
                    if (g1p.slotForLayer(layer_idx)) |sl| {
                        const last_row = num_tokens - 1;
                        const last_pos = start_tok_pos + last_row;
                        const pref_chunk = (last_pos / c_1) - start_chunk_idx;
                        const pref_row_off = @as(u64, @intCast(pref_chunk * r_1 * kv_dim)) * @sizeOf(f32);
                        try encodeCopyFloats(kernels, enc, sliceRowOffset(q_tok, last_row, q_dim), BufferSlice.at(gbuf, sl.q_off), 1, q_dim);
                        try encodeCopyFloats(kernels, enc, BufferSlice.at(scratch_buf, layout.k_pref + pref_row_off), BufferSlice.at(gbuf, sl.k_pref_off), r_1, kv_dim);
                        try encodeCopyFloats(kernels, enc, BufferSlice.at(scratch_buf, layout.v_pref + pref_row_off), BufferSlice.at(gbuf, sl.v_pref_off), r_1, kv_dim);
                        try encodeCopyFloats(kernels, enc, sliceRowOffset(attn_ctx, last_row, q_dim), BufferSlice.at(gbuf, sl.attn_ctx_off), 1, q_dim);
                        enc.memoryBarrier();
                        g1p.captured_step_pos = last_pos;
                        g1p.captured_is_prefill = true;
                        g1p.captured_is_dense = dense_exact_prefill;
                        g1p.captured_hist_boundary = if (dense_exact_prefill) 0 else if (last_pos > swa_window) last_pos - swa_window else 0;
                        g1p.captured_elig_blocks = 0;
                        g1p.captured_layer_selected_counts[sl.slot_idx] = 0;
                        g1p.captured_layer_bg_counts[sl.slot_idx] = 0;
                        g1p.has_capture = true;
                    }
                }
            }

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

pub const DecodeArenaLayout = struct {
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
    recall_emb: u64 = 0,
    has_recall: bool = false,
    recall_max_rows: usize = 0,
    max_decode_seq: usize = 1,
    indexer_q: u64 = 0,
    has_indexer: bool = false,
    argmax_vals: u64 = 0,
    argmax_idxs: u64 = 0,
    fused_token_recs: u64 = 0,
    hint8_x_rot: u64 = 0,
    hint8_x_rot_elems: usize = 0,
    hint8_x_rot_max_m: usize = 1,
    total_bytes: usize,

    pub fn plan(
        cfg: *const PhotonConfig,
        mode: GenerationMode,
        meta_size: usize,
        precision: WeightPrecision,
        effective_sparse_recall_k: u32,
        recall_halo_blocks: u32,
        bounded_recall_replay: bool,
        uses_lightning_indexer: bool,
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
        const hb: usize = @max(@as(usize, recall_halo_blocks), 1);
        const recall_max_rows: usize = if (effective_sparse_recall_k > 0)
            if (bounded_recall_replay)
                (hb + 1) * meta_size
            else
                @max(@as(usize, effective_sparse_recall_k) * 2 * meta_size, (hb + 1) * meta_size)
        else
            0;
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
        const f16_scratch = if (need_f16) blk: {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const max_layer_in = @max(cfg.d_model, @max(q_dim, cfg.d_ff));
            const max_f16_elems = @max(max_decode_seq * max_layer_in, max_meta_chunks * max_flat_in);
            break :blk try planner.reserveHalfs(max_f16_elems);
        } else 0;

        const d_0_dec = cfg.d0Dec();
        const has_recall = recall_max_rows > 0;
        const recall_emb = if (has_recall) try planner.reserveFloats(recall_max_rows * d_0_dec) else 0;
        const has_indexer = uses_lightning_indexer;
        const indexer_q = if (has_indexer) try planner.reserveFloats(@intCast(cfg.lightning_indexer_dim)) else 0;
        const argmax_vals = try planner.reserveFloats(photon_kernels.ARGMAX_MAX_BLOCKS);
        const argmax_idxs = try planner.reserveFloats(photon_kernels.ARGMAX_MAX_BLOCKS);
        const fused_token_recs = try planner.reserveFloats(MetalSession.MAX_FUSED_GREEDY_STEPS * d_0_dec);
        var max_rot_dim: usize = @max(
            @max(cfg.d_model, cfg.d_ff),
            @max(@max(cfg.n_heads * cfg.head_dim, d_0_dec), if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0),
        );
        for (0..cfg.num_levels) |lvl| {
            max_rot_dim = @max(max_rot_dim, cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl));
        }
        const max_fused_m: usize = @max(@as(usize, 2), @min(cfg.prefix_lens[0] + 1, 8));
        const hint8_x_rot_elems = max_fused_m * max_rot_dim;
        const hint8_x_rot = try planner.reserveFloats(hint8_x_rot_elems);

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
            .recall_emb = recall_emb,
            .has_recall = has_recall,
            .recall_max_rows = recall_max_rows,
            .max_decode_seq = max_decode_seq,
            .indexer_q = indexer_q,
            .has_indexer = has_indexer,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .fused_token_recs = fused_token_recs,
            .hint8_x_rot = hint8_x_rot,
            .hint8_x_rot_elems = hint8_x_rot_elems,
            .hint8_x_rot_max_m = max_fused_m,
            .total_bytes = planner.totalBytes(),
        };
    }
};

/// Maximum number of `dec[1]` layers captured simultaneously by `MetalStateProbe`.
pub const MAX_STATE_PROBE_LAYERS: usize = 16;

/// Opt-in zero-overhead (when detached) diagnostic state/activation capture buffer for
/// Phase V §3.3 state fidelity instrumentation during single-token `dec[1]` forward steps.
pub const MetalStateProbe = struct {
    pub const SlotLayout = struct {
        layer_idx: usize = 0,
        is_gdn: bool = false,
        hidden_in_off: u64 = 0,
        gdn_a_off: u64 = 0,
        gdn_b_off: u64 = 0,
        gdn_z_off: u64 = 0,
        gdn_out_off: u64 = 0,
        attn_ctx_off: u64 = 0,
        layer_out_off: u64 = 0,
    };

    d_model: usize = 0,
    q_dim: usize = 0,
    gdn_hv: usize = 0,
    gdn_val_dim: usize = 0,
    n_slots: usize = 0,
    slots: [MAX_STATE_PROBE_LAYERS]SlotLayout = @splat(.{}),
    buf: ?Buffer = null,
    captured_step_pos: usize = 0,
    has_capture: bool = false,

    pub fn init(device: *Device, cfg: *const PhotonConfig, layer_ids: []const usize) RuntimeError!MetalStateProbe {
        var probe = MetalStateProbe{
            .d_model = cfg.d_model,
            .q_dim = cfg.n_heads * cfg.head_dim,
            .gdn_hv = if (cfg.has_gdn_layers) cfg.linear_num_value_heads else 0,
            .gdn_val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0,
        };
        const n_dec0 = cfg.decLayersAt(0);
        const mask = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
        var planner = ArenaPlanner{};

        for (layer_ids) |li| {
            if (li >= n_dec0) continue;
            if (probe.n_slots >= MAX_STATE_PROBE_LAYERS) break;
            // Skip duplicates
            var dup = false;
            for (0..probe.n_slots) |prev| {
                if (probe.slots[prev].layer_idx == li) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            const is_gdn = cfg.has_gdn_layers and li < 64 and ((mask & (@as(u64, 1) << @intCast(li))) != 0);
            var sl = SlotLayout{
                .layer_idx = li,
                .is_gdn = is_gdn,
                .hidden_in_off = try planner.reserveFloats(probe.d_model),
                .layer_out_off = try planner.reserveFloats(probe.d_model),
            };
            if (is_gdn) {
                sl.gdn_a_off = try planner.reserveFloats(probe.gdn_hv);
                sl.gdn_b_off = try planner.reserveFloats(probe.gdn_hv);
                sl.gdn_z_off = try planner.reserveFloats(probe.gdn_val_dim);
                sl.gdn_out_off = try planner.reserveFloats(probe.gdn_val_dim);
            } else {
                sl.attn_ctx_off = try planner.reserveFloats(probe.q_dim);
            }
            probe.slots[probe.n_slots] = sl;
            probe.n_slots += 1;
        }
        if (probe.n_slots > 0) {
            probe.buf = try device.allocShared(planner.totalBytes());
            @memset(try probe.buf.?.asSliceMut(f32), 0.0);
        }
        return probe;
    }

    pub fn deinit(self: *MetalStateProbe) void {
        if (self.buf) |*b| {
            b.deinit();
            self.buf = null;
        }
        self.n_slots = 0;
        self.has_capture = false;
    }

    pub fn slotForLayer(self: *const MetalStateProbe, layer_idx: usize) ?*const SlotLayout {
        for (0..self.n_slots) |i| {
            if (self.slots[i].layer_idx == layer_idx) return &self.slots[i];
        }
        return null;
    }

    fn sliceAt(self: *const MetalStateProbe, byte_off: u64, len: usize) RuntimeError![]const f32 {
        const b = if (self.buf) |*br| br else return &.{};
        const all = try b.asSliceConst(f32);
        const start: usize = @intCast(byte_off / @sizeOf(f32));
        return all[start .. start + len];
    }

    pub fn hiddenIn(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.hidden_in_off, self.d_model);
    }

    pub fn layerOut(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.layer_out_off, self.d_model);
    }

    pub fn gdnA(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.gdn_a_off, self.gdn_hv);
    }

    pub fn gdnB(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.gdn_b_off, self.gdn_hv);
    }

    pub fn gdnZ(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.gdn_z_off, self.gdn_val_dim);
    }

    pub fn gdnOut(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.gdn_out_off, self.gdn_val_dim);
    }

    pub fn attnCtx(self: *const MetalStateProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.attn_ctx_off, self.q_dim);
    }
};

/// Opt-in zero-overhead (when detached) Phase VI (P6-G1) per-step full-attention diagnostic probe.
/// Captures post-RoPE `q_t`, post-RoPE ephemeral chunk prefix `(k_pref, v_pref)`, pre-gate SDPA output
/// `attn_ctx`, and exact per-layer selected blocks / bg frontier counts across ALL full-attention
/// `dec[0]` layers so `phase6_oracle.zig` can compute exact FP64 attention mass (`m_b`, `m_tilde_b`),
/// `Mass@K`, `RealizedMass`, and exact-vs-sparse attention output relative L2 error strictly from
/// the same candidate checkpoint's tensors.
pub const MetalG1StepProbe = struct {
    pub const SlotLayout = struct {
        slot_idx: usize = 0,
        layer_idx: usize = 0,
        q_off: u64 = 0,
        k_pref_off: u64 = 0,
        v_pref_off: u64 = 0,
        attn_ctx_off: u64 = 0,
    };

    n_heads: usize = 0,
    n_kv_heads: usize = 0,
    head_dim: usize = 0,
    prefix_len: usize = 0,
    q_dim: usize = 0,
    kv_dim: usize = 0,
    n_slots: usize = 0,
    slots: [MAX_STATE_PROBE_LAYERS]SlotLayout = @splat(.{}),
    buf: ?Buffer = null,

    captured_step_pos: usize = 0,
    captured_is_prefill: bool = false,
    captured_is_dense: bool = false,
    captured_hist_boundary: usize = 0,
    captured_elig_blocks: usize = 0,
    captured_layer_selected_blocks: [MAX_STATE_PROBE_LAYERS][photon.MAX_SPARSE_RECALL_K]u32 = @splat(@splat(0)),
    captured_layer_selected_counts: [MAX_STATE_PROBE_LAYERS]usize = @splat(0),
    captured_layer_bg_counts: [MAX_STATE_PROBE_LAYERS]usize = @splat(0),
    has_capture: bool = false,

    pub fn initAllFullAttnLayers(device: *Device, cfg: *const PhotonConfig) RuntimeError!MetalG1StepProbe {
        var probe = MetalG1StepProbe{
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .prefix_len = cfg.prefix_lens[0],
            .q_dim = cfg.n_heads * cfg.head_dim,
            .kv_dim = cfg.n_kv_heads * cfg.head_dim,
        };
        const n_dec0 = cfg.decLayersAt(0);
        const mask = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
        var planner = ArenaPlanner{};
        for (0..n_dec0) |li| {
            const is_gdn = cfg.has_gdn_layers and li < 64 and ((mask & (@as(u64, 1) << @intCast(li))) != 0);
            if (is_gdn) continue;
            if (probe.n_slots >= MAX_STATE_PROBE_LAYERS) break;
            const sidx = probe.n_slots;
            probe.slots[sidx] = .{
                .slot_idx = sidx,
                .layer_idx = li,
                .q_off = try planner.reserveFloats(probe.q_dim),
                .k_pref_off = try planner.reserveFloats(@max(probe.prefix_len, 1) * probe.kv_dim),
                .v_pref_off = try planner.reserveFloats(@max(probe.prefix_len, 1) * probe.kv_dim),
                .attn_ctx_off = try planner.reserveFloats(probe.q_dim),
            };
            probe.n_slots += 1;
        }
        if (probe.n_slots > 0) {
            probe.buf = try device.allocShared(planner.totalBytes());
            @memset(try probe.buf.?.asSliceMut(f32), 0.0);
        }
        return probe;
    }

    pub fn deinit(self: *MetalG1StepProbe) void {
        if (self.buf) |*b| {
            b.deinit();
            self.buf = null;
        }
        self.n_slots = 0;
        self.has_capture = false;
    }

    pub fn resetCapture(self: *MetalG1StepProbe) void {
        self.has_capture = false;
        self.captured_step_pos = 0;
        self.captured_is_prefill = false;
        self.captured_is_dense = false;
        self.captured_hist_boundary = 0;
        self.captured_elig_blocks = 0;
        self.captured_layer_selected_counts = @splat(0);
        self.captured_layer_bg_counts = @splat(0);
    }

    pub fn slotForLayer(self: *const MetalG1StepProbe, layer_idx: usize) ?*const SlotLayout {
        for (0..self.n_slots) |i| {
            if (self.slots[i].layer_idx == layer_idx) return &self.slots[i];
        }
        return null;
    }

    fn sliceAt(self: *const MetalG1StepProbe, byte_off: u64, len: usize) RuntimeError![]const f32 {
        const b = if (self.buf) |*br| br else return &.{};
        const all = try b.asSliceConst(f32);
        const start: usize = @intCast(byte_off / @sizeOf(f32));
        return all[start .. start + len];
    }

    pub fn layerQ(self: *const MetalG1StepProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.q_off, self.q_dim);
    }

    pub fn layerKPref(self: *const MetalG1StepProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.k_pref_off, self.prefix_len * self.kv_dim);
    }

    pub fn layerVPref(self: *const MetalG1StepProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.v_pref_off, self.prefix_len * self.kv_dim);
    }

    pub fn layerAttnCtx(self: *const MetalG1StepProbe, slot: *const SlotLayout) RuntimeError![]const f32 {
        return self.sliceAt(slot.attn_ctx_off, self.q_dim);
    }

    pub fn layerSelectedBlocks(self: *const MetalG1StepProbe, slot: *const SlotLayout) []const u32 {
        return self.captured_layer_selected_blocks[slot.slot_idx][0..self.captured_layer_selected_counts[slot.slot_idx]];
    }
};

pub const MetalGdnStateSnapshot = struct {
    allocator: std.mem.Allocator,
    conv_state: []f32, // [conv_dim * conv_kernel_dim]
    ssm_state: []f32, // [H_v * d_k * d_v]

    pub fn deinit(self: *MetalGdnStateSnapshot) void {
        self.allocator.free(self.conv_state);
        self.allocator.free(self.ssm_state);
    }
};

pub const MetalGdnGateParamsSnapshot = struct {
    allocator: std.mem.Allocator,
    a_log: []f32, // [H_v]
    dt_bias: []f32, // [H_v]

    pub fn deinit(self: *MetalGdnGateParamsSnapshot) void {
        self.allocator.free(self.a_log);
        self.allocator.free(self.dt_bias);
    }
};

pub const MetalKvLayerSnapshot = struct {
    allocator: std.mem.Allocator,
    k: []f32, // [count * n_kv_heads * head_dim]
    v: []f32, // [count * n_kv_heads * head_dim]

    pub fn deinit(self: *MetalKvLayerSnapshot) void {
        self.allocator.free(self.k);
        self.allocator.free(self.v);
    }
};

pub const MetalSwaRingSnapshot = struct {
    allocator: std.mem.Allocator,
    k: []f32, // [count * n_kv_heads * head_dim] chronological [start_pos .. start_pos + count)
    v: []f32,
    start_pos: usize,
    count: usize,

    pub fn deinit(self: *MetalSwaRingSnapshot) void {
        self.allocator.free(self.k);
        self.allocator.free(self.v);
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

    /// Persistent per-full-attention-layer route for the currently active absolute microgroup
    /// `g = [group_id * Q, (group_id + 1) * Q)` in P5-G2 causal hierarchical/sparse prefill.
    /// Caching by `group_id` guarantees identical routing across monolithic prefill, arbitrary
    /// chunk sizes (`1, 7, 16, 63, 64`), and streamed `appendTokens`.
    pub const CausalGroupLayerRoute = struct {
        group_id: usize = std.math.maxInt(usize),
        hist_boundary: usize = 0,
        elig_blocks: usize = 0,
        exact_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
        exact_count: usize = 0,
        bg_count: usize = 0,
        bg_unrefined: u64 = 0,
        bg_use_indexed: bool = false,
    };

    /// Incremental state for chunked prefill (`beginChunkedPrefill` / `stepPrefillChunk`),
    /// allowing `ConcurrentScheduler` to interleave decode ticks between `B`-aligned prefill chunks
    /// (or arbitrary chunk sizes in P5-G2 causal hierarchical prefill).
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
        causal_hier_cursor: usize = 0,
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
    prefill_profile: PrefillProfileCounters = .{},
    in_prefill_profile_scope: bool = false,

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

    // Optional P2-G6 / P3-G2 / P4-G3 / P4-G4 One-Softmax Coarse/Hierarchical Background, Query-Aware Router & State-Aware Recall caches
    effective_swa_window: u32 = 0,
    effective_prefill_mode: Phase5PrefillMode = .legacy_swa,
    effective_prefill_group_q: u32 = 0,
    bg_summary_kv: ?MetalKvCache = null,
    bg_k_minmax: ?MetalKvCache = null,
    oracle_exact_k: ?MetalKvCache = null,
    bg_log_w_buf: ?Buffer = null,
    bg_frontier_ids: ?Buffer = null,
    bg_tree_l1_base: usize = 0,
    bg_tree_l2_base: usize = 0,
    bg_tree_l3_base: usize = 0,
    bg_blocks_written: usize = 0,
    // P5-G2: Per-full-attention-layer causal microgroup route cache & race-free shared frontier/slot slices
    causal_group_routes: []CausalGroupLayerRoute = &.{},
    causal_routes_invalidated_by_decode: bool = false,
    p5_layer_bg_log_w: ?Buffer = null,
    p5_layer_bg_node_ids: ?Buffer = null,
    p5_layer_ckv_src_slots: ?Buffer = null,
    p5_layer_ckv_dst_slots: ?Buffer = null,
    p5_layer_bg_stride: usize = 0,
    p5_layer_ckv_stride: usize = 0,
    // P5-G3: Extrema upper-bound summary trees, causal query pools, readback staging, and bounded cache policy directory (0 bytes when disabled).
    p5_extrema_trees: []?router_p5.ExtremaSummaryTree = &.{},
    p5_query_pools: []?router_p5.CausalQueryPool = &.{},
    p5_q_readback: ?Buffer = null,
    p5_blk_readback_k: ?Buffer = null,
    p5_blk_readback_v: ?Buffer = null,
    p5_blk_readback_cap: usize = 0,
    p5_decode_pending_step: ?u64 = null,
    p5_decode_pending_blk_commit: ?usize = null,
    p5_cache_dir: ?cache_p5.HistoricalCacheDirectory = null,
    p5_cache_single_slot_buf: ?Buffer = null,
    p5_pending_salience_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    p5_pending_salience_rkv_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0),
    p5_pending_salience_count: usize = 0,
    compressed_kv_plan: CompressedKvSubsystemPlan = .{},
    compressed_kv_i8: ?MetalKvCache = null,
    compressed_kv_index: ?CompressedKvBlockIndex = null,
    compressed_kv_src_slots: ?Buffer = null,
    compressed_kv_dst_slots: ?Buffer = null,
    compressed_kv_write_slots: ?Buffer = null,
    compressed_kv_write_cursor: usize = 0,
    compressed_kv_pending_commits: std.ArrayList(CompressedKvBlockIndex.PendingWrite) = .empty,
    router_raw_scores: ?Buffer = null,
    router_block_scores: ?Buffer = null,
    router_scores_pending_elig: usize = 0,
    router_refresh_events: u64 = 0,
    last_eligible_blocks: usize = 0,
    // P3-G4: Deferred exact M = (r_1 + 1) coarse-prefix + next-token fused batching state.
    dec0_prefix_pending: bool = false,
    dec0_prefix_chunk_idx: usize = 0,
    // P5-G1: Optional diagnostic activation/gate probe (null in production = zero overhead).
    state_probe: ?*MetalStateProbe = null,
    // P6-G1: Optional exact post-RoPE attention/mass probe, open-loop step-trace cursor, and intervention state (null/0 in production).
    g1_step_probe: ?*MetalG1StepProbe = null,
    fixed_step_trace_cursor: usize = 0,
    last_intervention_result: RequiredBlockInterventionResult = .{},
    p6_perlayer_decode_blocks: [MAX_STATE_PROBE_LAYERS][photon.MAX_SPARSE_RECALL_K]u32 = @splat(@splat(0)),
    p6_perlayer_decode_counts: [MAX_STATE_PROBE_LAYERS]usize = @splat(0),
    p6_perlayer_decode_bg_counts: [MAX_STATE_PROBE_LAYERS]usize = @splat(0),
    p6_perlayer_decode_active: bool = false,
    p6_probe_q_only: bool = false,
    // P6-G0.2: Optional pre-free phase-boundary memory telemetry hook (null in production = zero overhead).
    memory_hook: ?memory_telemetry.MemoryPhaseHook = null,
    active_transient_scratch: [12]?*const Buffer = @splat(null),
    active_transient_staging: [12]?*const Buffer = @splat(null),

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

    pub fn initWithCompressedKvByteCap(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        weights: *const MetalPhotonWeights,
        config: SessionConfig,
        cap_bytes: u64,
    ) RuntimeError!MetalSession {
        return initWithKvPrecisionAndCapBytes(allocator, device, kernels, null, weights, config, .f32, cap_bytes);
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
        return initWithKvPrecisionAndCapBytes(allocator, device, kernels, borrowed_int8_kernels, weights, config, kv_precision, null);
    }

    pub fn initWithKvPrecisionAndCapBytes(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        borrowed_int8_kernels: ?*const Int8KernelLib,
        weights: *const MetalPhotonWeights,
        config: SessionConfig,
        kv_precision: KvPrecision,
        compressed_kv_cap_bytes_override: ?u64,
    ) RuntimeError!MetalSession {
        const cfg = &weights.config;
        try cfg.validate();

        // Decoupled context validation: allocate session caches strictly for `config.max_context_tokens`,
        // while rejecting requests that exceed a nonzero checkpoint maximum (`max_seq_len`).
        if (config.max_context_tokens == 0) return error.InvalidSessionConfig;
        if (weights.checkpoint_max_seq_len != 0 and config.max_context_tokens > weights.checkpoint_max_seq_len) {
            return error.ContextLengthExceeded;
        }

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
        const effective_swa_window: u32 = if (config.local_swa_window_override) |ov| blk: {
            if (cfg.local_swa_window == 0 or ov == 0) return error.InvalidSessionConfig;
            break :blk ov;
        } else cfg.local_swa_window;
        const effective_prefill_mode: Phase5PrefillMode = resolveEffectivePrefillMode(
            config.phase5_oracle_mode,
            config.phase5_prefill_mode,
        );
        const causal_hier_prefill = effective_prefill_mode.isCausalHierarchical();
        if (causal_hier_prefill) {
            if (effective_swa_window == 0) return error.UnsupportedMode;
            if (!Phase5PrefillMode.isValidGroupQ(config.prefill_group_q)) return error.InvalidSessionConfig;
        }
        const effective_prefill_group_q: u32 = switch (effective_prefill_mode) {
            .legacy_swa => 0,
            .causal_row_reference => 1,
            .causal_group_frontier, .causal_group_frontier_boundary_exact => config.prefill_group_q,
        };
        if (config.phase5_oracle_mode != .none and effective_swa_window == 0) return error.UnsupportedMode;
        if (config.phase5_oracle_mode.usesSparseHierDecode() and config.recall_repr_mode.isDiagnosticOracle()) {
            return error.InvalidSessionConfig;
        }
        if (config.p5_router_mode.isExtrema()) {
            if (effective_swa_window == 0) return error.UnsupportedMode;
            if (config.p5_adaptive_k_max > photon.MAX_SPARSE_RECALL_K) return error.InvalidSessionConfig;
            if (config.p5_adaptive_k_max > 0 and config.p5_adaptive_k_min > config.p5_adaptive_k_max) return error.InvalidSessionConfig;
            if (config.p5_query_pool_len == 0 or config.p5_max_visited_nodes == 0) return error.InvalidSessionConfig;
            if (std.math.isNan(config.p5_adaptive_mass_thresh) or config.p5_adaptive_mass_thresh < 0.0 or config.p5_adaptive_mass_thresh >= 1.0) {
                return error.InvalidSessionConfig;
            }
        }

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
            const enc_mask: u64 = if (cfg.has_gdn_layers) cfg.enc_gdn_mask[lvl] else 0;
            enc_kv[lvl] = try MetalKvCache.initCompactWithPrecision(device, cfg.encLayersAt(lvl), enc_mask, cfg.n_kv_heads, cfg.head_dim, cap, kv_precision);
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
            const dec_mask: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[lvl] else 0;
            dec_kv[lvl] = try MetalKvCache.initCompact(device, cfg.decLayersAt(lvl), dec_mask, cfg.n_kv_heads, cfg.head_dim, local_cap);
            dec_init += 1;
        }

        const dec0_gdn_mask: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
        const swa_ring_cap: usize = if (causal_hier_prefill)
            @max(@as(usize, effective_swa_window) + 1, @as(usize, effective_swa_window) + meta_size + @as(usize, effective_prefill_group_q))
        else
            @as(usize, effective_swa_window) + 1;
        var swa_kv = try MetalKvCache.initCompact(device, cfg.decLayersAt(0), dec0_gdn_mask, cfg.n_kv_heads, cfg.head_dim, swa_ring_cap);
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
            try MetalKvCache.initCompact(device, cfg.decLayersAt(0), dec0_gdn_mask, cfg.n_kv_heads, cfg.head_dim, recall_cap)
        else
            null;
        errdefer if (recall_kv) |*rkv| rkv.deinit();

        const need_lightning_indexer = usesLightningIndexerForConfig(config, effective_sparse_recall_k);
        var recall_scores_readback: ?Buffer = if (need_lightning_indexer and enc_kv[top_lvl].capacity > 0)
            try device.allocShared(enc_kv[top_lvl].capacity * @sizeOf(f32))
        else
            null;
        errdefer if (recall_scores_readback) |*b| b.deinit();

        const halo_blocks_eff: usize = @max(@as(usize, config.recall_halo_blocks), 1);
        const recall_tok_cap: usize = if (recall_cap > 0) @max(recall_cap * 2, @as(usize, effective_sparse_recall_k) * (halo_blocks_eff + 1) * meta_size) else 0;
        var recall_tok_buf: ?Buffer = if (recall_tok_cap > 0)
            try device.allocShared(recall_tok_cap * @sizeOf(u32))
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

        var indexer_k_buf: ?Buffer = if (need_lightning_indexer and enc_kv[top_lvl].capacity > 0)
            try device.allocPrivate(enc_kv[top_lvl].capacity * @as(usize, @intCast(cfg.lightning_indexer_dim)) * @sizeOf(f32))
        else
            null;
        errdefer if (indexer_k_buf) |*b| b.deinit();

        const dense_prefill_oracle = config.phase5_oracle_mode.usesDenseExactPrefill();
        const dense_decode_oracle = config.recall_repr_mode == .dense_exact_kv_oracle or
            config.phase5_oracle_mode.usesDenseExactDecode();
        const need_sparse_hier = !dense_decode_oracle or causal_hier_prefill;
        const p5_extrema_active = config.p5_router_mode.isExtrema() and need_sparse_hier and effective_swa_window > 0;
        const p6_exact_decode_oracle = config.phase6_oracle_intervention.needsExactKvCapture();
        const p6_perlayer_decode_oracle = config.phase6_oracle_intervention == .exact_mass_perlayer_lag0;
        const q_aware_router = (effective_sparse_recall_k > 0) and isQueryAwareRouter(config.sparse_router_mode) and need_sparse_hier;
        const need_bg_summary = need_sparse_hier and (config.one_softmax_bg_mode != .none or q_aware_router or causal_hier_prefill or p5_extrema_active or p6_exact_decode_oracle) and effective_swa_window > 0;
        const bg_cap: usize = if (need_bg_summary)
            (config.max_context_tokens / @max(meta_size, 1)) + 2
        else
            0;
        const bg_is_hier = (config.one_softmax_bg_mode.isHierarchical() or causal_hier_prefill or p5_extrema_active) and bg_cap > 0;
        const bg_l1_cap: usize = if (bg_is_hier) (bg_cap + BG_TREE_FANOUT - 1) / BG_TREE_FANOUT + 1 else 0;
        const bg_l2_cap: usize = if (bg_is_hier) (bg_l1_cap + BG_TREE_FANOUT - 1) / BG_TREE_FANOUT + 1 else 0;
        const bg_l3_cap: usize = if (bg_is_hier) (bg_l2_cap + BG_TREE_FANOUT - 1) / BG_TREE_FANOUT + 1 else 0;
        const bg_tree_l1_base: usize = if (bg_is_hier) bg_cap else 0;
        const bg_tree_l2_base: usize = if (bg_is_hier) bg_cap + bg_l1_cap else 0;
        const bg_tree_l3_base: usize = if (bg_is_hier) bg_cap + bg_l1_cap + bg_l2_cap else 0;
        const bg_total_slots: usize = bg_cap + bg_l1_cap + bg_l2_cap + bg_l3_cap;
        var bg_summary_kv: ?MetalKvCache = if (bg_total_slots > 0)
            try MetalKvCache.initCompact(device, cfg.decLayersAt(0), dec0_gdn_mask, cfg.n_kv_heads, cfg.head_dim, bg_total_slots)
        else
            null;
        errdefer if (bg_summary_kv) |*bkv| bkv.deinit();

        var bg_k_minmax: ?MetalKvCache = if (bg_cap > 0 and q_aware_router and routerNeedsMinMax(config.sparse_router_mode))
            try MetalKvCache.initCompact(device, cfg.decLayersAt(0), dec0_gdn_mask, cfg.n_kv_heads, cfg.head_dim, bg_cap)
        else
            null;
        errdefer if (bg_k_minmax) |*mm| mm.deinit();

        const need_oracle_kv = (q_aware_router and config.sparse_router_mode == .candidate_exact_mass_oracle) or
            config.recall_repr_mode.isDiagnosticOracle() or
            dense_prefill_oracle or
            dense_decode_oracle or
            config.capture_exact_kv_diagnostic or
            p6_exact_decode_oracle;
        var oracle_exact_k: ?MetalKvCache = if (need_oracle_kv and effective_swa_window > 0)
            try MetalKvCache.initCompact(device, cfg.decLayersAt(0), dec0_gdn_mask, cfg.n_kv_heads, cfg.head_dim, config.max_context_tokens)
        else
            null;
        errdefer if (oracle_exact_k) |*ok| ok.deinit();

        var bg_log_w_buf: ?Buffer = if (((need_sparse_hier and config.one_softmax_bg_mode != .none) or causal_hier_prefill or p5_extrema_active) and bg_cap > 0)
            try device.allocShared(bg_cap * @sizeOf(f32))
        else
            null;
        errdefer if (bg_log_w_buf) |*b| b.deinit();
        if (bg_log_w_buf) |*b| @memset(try b.asSliceMut(f32), -1.0e30);

        var bg_frontier_ids: ?Buffer = if (bg_is_hier)
            try device.allocShared(bg_cap * @sizeOf(u32))
        else
            null;
        errdefer if (bg_frontier_ids) |*b| b.deinit();
        if (bg_frontier_ids) |*b| @memset(try b.asSliceMut(u32), 0);

        // P5-G2: Per-full-attention-layer causal microgroup route cache & race-free shared frontier/slot slices (0 bytes unless causal_hier_prefill).
        var n_full_dec0_layers: usize = 0;
        for (0..cfg.decLayersAt(0)) |li| {
            if (dec0_gdn_mask == 0 or li >= 64 or ((dec0_gdn_mask & (@as(u64, 1) << @intCast(li))) == 0)) n_full_dec0_layers += 1;
        }
        const causal_group_routes: []CausalGroupLayerRoute = if (causal_hier_prefill) blk: {
            const routes = try allocator.alloc(CausalGroupLayerRoute, cfg.decLayersAt(0));
            @memset(routes, .{});
            break :blk routes;
        } else &.{};
        errdefer if (causal_group_routes.len > 0) allocator.free(causal_group_routes);

        const need_per_layer_bg = causal_hier_prefill or p6_perlayer_decode_oracle;
        const p5_layer_bg_stride: usize = if (need_per_layer_bg) @max(bg_cap, 1) else 0;
        const p5_layer_ckv_stride: usize = if (causal_hier_prefill) @max(@as(usize, effective_sparse_recall_k), 1) else 0;
        var p5_layer_bg_log_w: ?Buffer = if (need_per_layer_bg and n_full_dec0_layers > 0)
            try device.allocShared(n_full_dec0_layers * p5_layer_bg_stride * @sizeOf(f32))
        else
            null;
        errdefer if (p5_layer_bg_log_w) |*b| b.deinit();
        if (p5_layer_bg_log_w) |*b| @memset(try b.asSliceMut(f32), -1.0e30);

        var p5_layer_bg_node_ids: ?Buffer = if (need_per_layer_bg and n_full_dec0_layers > 0)
            try device.allocShared(n_full_dec0_layers * p5_layer_bg_stride * @sizeOf(u32))
        else
            null;
        errdefer if (p5_layer_bg_node_ids) |*b| b.deinit();
        if (p5_layer_bg_node_ids) |*b| @memset(try b.asSliceMut(u32), 0);

        var p5_layer_ckv_src_slots: ?Buffer = if (causal_hier_prefill and n_full_dec0_layers > 0)
            try device.allocShared(n_full_dec0_layers * p5_layer_ckv_stride * @sizeOf(u32))
        else
            null;
        errdefer if (p5_layer_ckv_src_slots) |*b| b.deinit();
        if (p5_layer_ckv_src_slots) |*b| @memset(try b.asSliceMut(u32), 0);

        var p5_layer_ckv_dst_slots: ?Buffer = if (causal_hier_prefill and n_full_dec0_layers > 0)
            try device.allocShared(n_full_dec0_layers * p5_layer_ckv_stride * @sizeOf(u32))
        else
            null;
        errdefer if (p5_layer_ckv_dst_slots) |*b| b.deinit();
        if (p5_layer_ckv_dst_slots) |*b| @memset(try b.asSliceMut(u32), 0);

        // P5-G3: Per-full-attention-layer extrema summary trees, causal query pools, and readback staging (0 bytes when `.legacy`).
        const p5_extrema_trees: []?router_p5.ExtremaSummaryTree = if (p5_extrema_active and n_full_dec0_layers > 0 and meta_size > 0) blk: {
            const arr = try allocator.alloc(?router_p5.ExtremaSummaryTree, cfg.decLayersAt(0));
            @memset(arr, null);
            break :blk arr;
        } else &.{};
        errdefer {
            for (p5_extrema_trees) |*t| {
                if (t.*) |*tree| tree.deinit();
            }
            if (p5_extrema_trees.len > 0) allocator.free(p5_extrema_trees);
        }
        const p5_query_pools: []?router_p5.CausalQueryPool = if (p5_extrema_active and n_full_dec0_layers > 0 and meta_size > 0) blk: {
            const arr = try allocator.alloc(?router_p5.CausalQueryPool, cfg.decLayersAt(0));
            @memset(arr, null);
            break :blk arr;
        } else &.{};
        errdefer {
            for (p5_query_pools) |*p| {
                if (p.*) |*pool| pool.deinit();
            }
            if (p5_query_pools.len > 0) allocator.free(p5_query_pools);
        }
        if (p5_extrema_trees.len > 0) {
            const pool_cap: usize = @max(@as(usize, config.p5_query_pool_len), 1);
            for (0..cfg.decLayersAt(0)) |li| {
                const is_full = (dec0_gdn_mask == 0 or li >= 64 or ((dec0_gdn_mask & (@as(u64, 1) << @intCast(li))) == 0));
                if (!is_full) continue;
                p5_extrema_trees[li] = try router_p5.ExtremaSummaryTree.init(
                    allocator,
                    BG_TREE_FANOUT,
                    meta_size,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
                p5_query_pools[li] = try router_p5.CausalQueryPool.init(
                    allocator,
                    pool_cap,
                    cfg.n_heads,
                    cfg.head_dim,
                );
            }
        }
        const p5_blk_readback_cap: usize = if (p5_extrema_trees.len > 0)
            @max((@as(usize, @max(effective_prefill_group_q, 16)) / @max(meta_size, 1)) + 2, 16)
        else
            0;
        var p5_q_readback: ?Buffer = if (p5_extrema_trees.len > 0)
            try device.allocShared(n_full_dec0_layers * cfg.n_heads * cfg.head_dim * @sizeOf(f32))
        else
            null;
        errdefer if (p5_q_readback) |*b| b.deinit();
        var p5_blk_readback_k: ?Buffer = if (p5_extrema_trees.len > 0)
            try device.allocShared(n_full_dec0_layers * p5_blk_readback_cap * meta_size * cfg.n_kv_heads * cfg.head_dim * @sizeOf(f32))
        else
            null;
        errdefer if (p5_blk_readback_k) |*b| b.deinit();
        var p5_blk_readback_v: ?Buffer = if (p5_extrema_trees.len > 0)
            try device.allocShared(n_full_dec0_layers * p5_blk_readback_cap * meta_size * cfg.n_kv_heads * cfg.head_dim * @sizeOf(f32))
        else
            null;
        errdefer if (p5_blk_readback_v) |*b| b.deinit();

        // Phase IV/V: Bounded-cap per-head-token INT8 historical KV block store sized via ONE checked planner.
        const cap_bytes_requested: u64 = if (compressed_kv_cap_bytes_override) |ov|
            ov
        else
            std.math.mul(u64, @as(u64, config.recall_kv_cache_cap_mib), 1024 * 1024) catch return error.ByteSizeOverflow;

        var compressed_kv_plan = CompressedKvSubsystemPlan{};
        var compressed_kv_i8: ?MetalKvCache = null;
        errdefer if (compressed_kv_i8) |*ckv| ckv.deinit();
        var compressed_kv_index: ?CompressedKvBlockIndex = null;
        errdefer if (compressed_kv_index) |*idx| idx.deinit();
        var compressed_kv_src_slots: ?Buffer = null;
        errdefer if (compressed_kv_src_slots) |*b| b.deinit();
        var compressed_kv_dst_slots: ?Buffer = null;
        errdefer if (compressed_kv_dst_slots) |*b| b.deinit();
        var compressed_kv_write_slots: ?Buffer = null;
        errdefer if (compressed_kv_write_slots) |*b| b.deinit();

        if (need_sparse_hier and config.recall_repr_mode == .compressed_kv_int8 and effective_swa_window > 0 and meta_size > 0) {
            const n_full_l = n_full_dec0_layers;
            const max_ctx_blks: usize = (config.max_context_tokens / meta_size) + 2;
            const max_k_slots: usize = @max(@as(usize, effective_sparse_recall_k), 1);
            const swa_tile_cap: usize = if (meta_size <= SWA_PREFILL_TILE_TOKENS)
                (SWA_PREFILL_TILE_TOKENS / meta_size) * meta_size
            else
                meta_size;
            const max_write_slots: usize = @max((swa_tile_cap / meta_size) + 16, @max((@as(usize, effective_prefill_group_q) / meta_size) + 16, 32));

            const spec = CompressedKvCapSpec{
                .active_layers = n_full_l,
                .n_kv_heads = cfg.n_kv_heads,
                .head_dim = cfg.head_dim,
                .block_size = meta_size,
                .max_ctx_blks = max_ctx_blks,
                .max_k_slots = max_k_slots,
                .max_write_slots = max_write_slots,
                .cap_bytes = cap_bytes_requested,
                .max_buffer_length = device.info.max_buffer_length,
            };
            compressed_kv_plan = planCompressedKvSubsystem(spec);

            if (compressed_kv_plan.slot_cap > 0) {
                compressed_kv_i8 = try MetalKvCache.initCompactWithPrecision(
                    device,
                    cfg.decLayersAt(0),
                    dec0_gdn_mask,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    compressed_kv_plan.tokens_cap,
                    .i8,
                );
                compressed_kv_index = try CompressedKvBlockIndex.init(allocator, compressed_kv_plan.slot_cap);
                compressed_kv_src_slots = try device.allocShared(@intCast(compressed_kv_plan.src_slots_logical_bytes));
                compressed_kv_dst_slots = try device.allocShared(@intCast(compressed_kv_plan.dst_slots_logical_bytes));
                compressed_kv_write_slots = try device.allocShared(@intCast(compressed_kv_plan.write_slots_logical_bytes));

                const actual_sub_alloc = compressed_kv_i8.?.allocatedBytes() +
                    compressed_kv_src_slots.?.allocated_bytes +
                    compressed_kv_dst_slots.?.allocated_bytes +
                    compressed_kv_write_slots.?.allocated_bytes +
                    compressed_kv_index.?.directoryBytes();
                if (actual_sub_alloc > compressed_kv_plan.cap_bytes) {
                    return error.BufferAllocationFailed;
                }
            }
        }

        // P5-G3: Opt-in bounded historical cache retention directory under matched slot/byte cap (0 bytes when `.recency_ring`).
        var p5_cache_dir: ?cache_p5.HistoricalCacheDirectory = null;
        errdefer if (p5_cache_dir) |*d| d.deinit();
        var p5_cache_single_slot_buf: ?Buffer = null;
        errdefer if (p5_cache_single_slot_buf) |*b| b.deinit();
        if (config.p5_cache_policy != .recency_ring and compressed_kv_i8 != null and compressed_kv_plan.slot_cap > 0) {
            const ret_pol = p5CacheRetentionPolicy(config.p5_cache_policy);
            const swa_blks = @max(@as(usize, effective_swa_window) / @max(meta_size, 1), 1);
            const pin_req = @max(@as(usize, config.p5_pin_sink_blocks), 1);
            const budget = cache_p5.CacheBudget.autoPartition(
                ret_pol,
                compressed_kv_plan.slot_cap,
                pin_req,
                swa_blks,
                compressed_kv_plan.one_block_payload_raw_bytes,
            );
            p5_cache_dir = try cache_p5.HistoricalCacheDirectory.init(allocator, .{
                .policy = ret_pol,
                .budget = budget,
            });
            p5_cache_single_slot_buf = try device.allocShared(@sizeOf(u32));
            (try p5_cache_single_slot_buf.?.asSliceMut(u32))[0] = 0;
        }

        var router_raw_scores: ?Buffer = if ((q_aware_router or p6_exact_decode_oracle) and bg_cap > 0)
            try device.allocPrivate(cfg.n_heads * bg_cap * @sizeOf(f32))
        else
            null;
        errdefer if (router_raw_scores) |*b| b.deinit();

        var router_block_scores: ?Buffer = if ((q_aware_router or p6_exact_decode_oracle) and bg_cap > 0)
            try device.allocShared(bg_cap * @sizeOf(f32))
        else
            null;
        errdefer if (router_block_scores) |*b| b.deinit();
        if (router_block_scores) |*b| @memset(try b.asSliceMut(f32), 0.0);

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

        const bounded_recall_replay = (config.recall_repr_mode == .compressed_kv_int8);
        const decode_layout = try DecodeArenaLayout.plan(
            cfg,
            config.mode,
            meta_size,
            weights.precision,
            effective_sparse_recall_k,
            config.recall_halo_blocks,
            bounded_recall_replay,
            need_lightning_indexer,
        );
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
            .effective_swa_window = effective_swa_window,
            .effective_prefill_mode = effective_prefill_mode,
            .effective_prefill_group_q = effective_prefill_group_q,
            .bg_summary_kv = bg_summary_kv,
            .bg_k_minmax = bg_k_minmax,
            .oracle_exact_k = oracle_exact_k,
            .bg_log_w_buf = bg_log_w_buf,
            .bg_frontier_ids = bg_frontier_ids,
            .bg_tree_l1_base = bg_tree_l1_base,
            .bg_tree_l2_base = bg_tree_l2_base,
            .bg_tree_l3_base = bg_tree_l3_base,
            .bg_blocks_written = 0,
            .causal_group_routes = causal_group_routes,
            .p5_layer_bg_log_w = p5_layer_bg_log_w,
            .p5_layer_bg_node_ids = p5_layer_bg_node_ids,
            .p5_layer_ckv_src_slots = p5_layer_ckv_src_slots,
            .p5_layer_ckv_dst_slots = p5_layer_ckv_dst_slots,
            .p5_layer_bg_stride = p5_layer_bg_stride,
            .p5_layer_ckv_stride = p5_layer_ckv_stride,
            .p5_extrema_trees = p5_extrema_trees,
            .p5_query_pools = p5_query_pools,
            .p5_q_readback = p5_q_readback,
            .p5_blk_readback_k = p5_blk_readback_k,
            .p5_blk_readback_v = p5_blk_readback_v,
            .p5_blk_readback_cap = p5_blk_readback_cap,
            .p5_decode_pending_step = null,
            .p5_decode_pending_blk_commit = null,
            .p5_cache_dir = p5_cache_dir,
            .p5_cache_single_slot_buf = p5_cache_single_slot_buf,
            .compressed_kv_plan = compressed_kv_plan,
            .compressed_kv_i8 = compressed_kv_i8,
            .compressed_kv_index = compressed_kv_index,
            .compressed_kv_src_slots = compressed_kv_src_slots,
            .compressed_kv_dst_slots = compressed_kv_dst_slots,
            .compressed_kv_write_slots = compressed_kv_write_slots,
            .compressed_kv_write_cursor = 0,
            .compressed_kv_pending_commits = .empty,
            .router_raw_scores = router_raw_scores,
            .router_block_scores = router_block_scores,
            .router_scores_pending_elig = 0,
            .router_refresh_events = 0,
            .last_eligible_blocks = 0,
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
        if (self.recall_kv) |*rkv| rkv.deinit();
        if (self.recall_scores_readback) |*b| b.deinit();
        if (self.recall_tok_buf) |*b| b.deinit();
        if (self.recall_rope_buf) |*b| b.deinit();
        if (self.recall_dst_slot_buf) |*b| b.deinit();
        if (self.indexer_k_buf) |*b| b.deinit();
        if (self.bg_summary_kv) |*bkv| bkv.deinit();
        if (self.bg_k_minmax) |*mm| mm.deinit();
        if (self.oracle_exact_k) |*ok| ok.deinit();
        if (self.bg_log_w_buf) |*b| b.deinit();
        if (self.bg_frontier_ids) |*b| b.deinit();
        if (self.causal_group_routes.len > 0) self.allocator.free(self.causal_group_routes);
        if (self.p5_layer_bg_log_w) |*b| b.deinit();
        if (self.p5_layer_bg_node_ids) |*b| b.deinit();
        if (self.p5_layer_ckv_src_slots) |*b| b.deinit();
        if (self.p5_layer_ckv_dst_slots) |*b| b.deinit();
        for (self.p5_extrema_trees) |*t| {
            if (t.*) |*tree| tree.deinit();
        }
        if (self.p5_extrema_trees.len > 0) self.allocator.free(self.p5_extrema_trees);
        for (self.p5_query_pools) |*p| {
            if (p.*) |*pool| pool.deinit();
        }
        if (self.p5_query_pools.len > 0) self.allocator.free(self.p5_query_pools);
        if (self.p5_q_readback) |*b| b.deinit();
        if (self.p5_blk_readback_k) |*b| b.deinit();
        if (self.p5_blk_readback_v) |*b| b.deinit();
        if (self.p5_cache_dir) |*d| d.deinit();
        if (self.p5_cache_single_slot_buf) |*b| b.deinit();
        if (self.compressed_kv_i8) |*ckv| ckv.deinit();
        if (self.compressed_kv_index) |*idx| idx.deinit();
        if (self.compressed_kv_src_slots) |*b| b.deinit();
        if (self.compressed_kv_dst_slots) |*b| b.deinit();
        if (self.compressed_kv_write_slots) |*b| b.deinit();
        self.compressed_kv_pending_commits.deinit(self.allocator);
        if (self.router_raw_scores) |*b| b.deinit();
        if (self.router_block_scores) |*b| b.deinit();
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

    fn encodeDecEmbedLookup(
        self: *const MetalSession,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        return self.kernels.encodeEmbedLookupTyped(
            enc,
            tokens,
            self.weights.decEmbed(),
            out,
            seq_len,
            cfg.vocab_size,
            cfg.d0Dec(),
            self.weights.dec_embed_is_bf16,
        );
    }

    pub fn usesLightningIndexer(self: *const MetalSession) bool {
        return usesLightningIndexerForConfig(self.config, self.effective_sparse_recall_k);
    }

    fn decodeLinearContext(self: *MetalSession) LinearContext {
        return .{
            .kernels = self.kernels,
            .int8 = self.int8Lib(),
            .gdn = self.gdnLib(),
            .precision = self.weights.precision,
            .f16_scratch = if (self.decode_layout.has_f16_scratch)
                BufferSlice.at(&self.decode_arena, self.decode_layout.f16_scratch)
            else
                null,
            .hint8_x_rot = BufferSlice.at(&self.decode_arena, self.decode_layout.hint8_x_rot),
            .hint8_x_rot_elems = self.decode_layout.hint8_x_rot_elems,
            .hint8_x_rot_max_m = self.decode_layout.hint8_x_rot_max_m,
            .use_fused_hint8_decode = self.config.use_fused_hint8_decode,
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

    pub fn prefillProfile(self: *const MetalSession) PrefillProfileCounters {
        return self.prefill_profile;
    }

    fn recordPrefillSyncSample(self: *MetalSession, sample: TimingSample) void {
        self.prefill_profile.command_buffers_submitted += 1;
        self.prefill_profile.gpu_sync_waits += 1;
        self.prefill_profile.gpu_wait_ns += sample.host_submit_to_complete_ns;
        if (sample.gpu_timestamps_valid) {
            self.prefill_profile.gpu_kernel_ns += sample.gpu_duration_ns;
        }
        const lbl = sample.label;
        if (std.mem.eql(u8, lbl, "p5_g3_group_q_readback") or
            std.mem.eql(u8, lbl, "p5_g2_layer_route") or
            std.mem.eql(u8, lbl, "prefill_enc_scores") or
            std.mem.eql(u8, lbl, "prefill_chunk_enc_scores") or
            std.mem.eql(u8, lbl, "prefill_qa_probe") or
            std.mem.eql(u8, lbl, "prefill_multimodal_enc_scores"))
        {
            self.prefill_profile.routing_readback_syncs += 1;
        } else if (std.mem.eql(u8, lbl, "p5_g2_enc_roll_sync") or
            std.mem.eql(u8, lbl, "p5_g2_enc_span") or
            std.mem.eql(u8, lbl, "prefill_enc_chunk") or
            std.mem.eql(u8, lbl, "prefill_chunk_enc_sub") or
            std.mem.eql(u8, lbl, "p5_g2_prefill_enc_cond") or
            std.mem.eql(u8, lbl, "prefill_dec_hi_chunk"))
        {
            self.prefill_profile.encoder_rollover_syncs += 1;
        } else {
            self.prefill_profile.other_syncs += 1;
        }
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
        if (self.in_prefill_profile_scope or is_prefill) {
            self.recordPrefillSyncSample(sample);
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
        if (self.usesLightningIndexer() and self.enc_kv[num_levels - 1].capacity > 0 and self.indexer_k_buf == null) {
            self.indexer_k_buf = try self.device.allocPrivate(
                self.enc_kv[num_levels - 1].capacity * @as(usize, @intCast(cfg.lightning_indexer_dim)) * @sizeOf(f32),
            );
        }
        self.indexer_k_len = 0;
        if (self.bg_summary_kv) |*bkv| {
            try bkv.ensureAllocated(self.device);
            bkv.reset();
        }
        if (self.bg_k_minmax) |*mm| {
            try mm.ensureAllocated(self.device);
            mm.reset();
        }
        if (self.oracle_exact_k) |*ok| {
            try ok.ensureAllocated(self.device);
            ok.reset();
        }
        self.discardPendingCompressedKvWrites();
        if (self.compressed_kv_i8) |*ckv| {
            try ckv.ensureAllocated(self.device);
            ckv.reset();
        }
        if (self.compressed_kv_index) |*idx| idx.reset();
        self.bg_blocks_written = 0;
        for (self.causal_group_routes) |*r| r.* = .{};
        self.causal_routes_invalidated_by_decode = false;
        for (self.p5_extrema_trees) |*t| {
            if (t.*) |*tree| tree.reset();
        }
        for (self.p5_query_pools) |*p| {
            if (p.*) |*pool| pool.reset();
        }
        self.p5_decode_pending_step = null;
        self.p5_decode_pending_blk_commit = null;
        if (self.p5_cache_dir) |*d| d.reset();
        self.p5_pending_salience_count = 0;
        self.router_scores_pending_elig = 0;
        self.router_refresh_events = 0;
        self.last_eligible_blocks = 0;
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
        self.dec0_prefix_pending = false;
        self.dec0_prefix_chunk_idx = 0;
        self.fixed_step_trace_cursor = 0;
        self.last_intervention_result = .{};
        self.p6_perlayer_decode_active = false;
        self.p6_perlayer_decode_counts = @splat(0);
        self.p6_perlayer_decode_bg_counts = @splat(0);
        if (self.g1_step_probe) |g1p| g1p.resetCapture();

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
        self.prefill_profile.reset();
        self.in_prefill_profile_scope = false;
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

    fn captureBufferBlit(
        device: *Device,
        cmd: *CommandBuffer,
        src: *const Buffer,
        total_gpu_bytes: *u64,
    ) RuntimeError!Buffer {
        var dst = try device.allocPrivate(@intCast(src.logical_bytes));
        errdefer dst.deinit();
        try cmd.encodeBlitCopy(src, 0, &dst, 0, src.logical_bytes);
        total_gpu_bytes.* += dst.allocated_bytes;
        return dst;
    }

    fn captureKvBlit(
        device: *Device,
        cmd: *CommandBuffer,
        kv: *const MetalKvCache,
        total_gpu_bytes: *u64,
    ) RuntimeError!MetalCausalSessionSnapshot.SavedKvCache {
        if (kv.buf) |*b| {
            return .{
                .buf = try captureBufferBlit(device, cmd, b, total_gpu_bytes),
                .len = kv.len,
                .was_allocated = true,
            };
        }
        return .{ .buf = null, .len = kv.len, .was_allocated = false };
    }

    fn restoreKvBlit(
        device: *Device,
        cmd: *CommandBuffer,
        saved: *const MetalCausalSessionSnapshot.SavedKvCache,
        dst: *MetalKvCache,
    ) RuntimeError!void {
        if (saved.was_allocated) {
            try dst.ensureAllocated(device);
            const src_buf = if (saved.buf) |*b| b else return error.InvalidSessionConfig;
            const dst_buf = if (dst.buf) |*b| b else return error.KvCacheOverflow;
            if (src_buf.logical_bytes != dst_buf.logical_bytes) return error.InvalidSessionConfig;
            try cmd.encodeBlitCopy(src_buf, 0, dst_buf, 0, src_buf.logical_bytes);
            dst.len = saved.len;
        } else {
            dst.release();
            dst.len = saved.len;
        }
    }

    fn captureGdnBlit(
        device: *Device,
        cmd: *CommandBuffer,
        gdn: *const MetalGdnStackState,
        total_gpu_bytes: *u64,
    ) RuntimeError!MetalCausalSessionSnapshot.SavedGdnStack {
        if (gdn.buf) |*b| {
            return .{
                .buf = try captureBufferBlit(device, cmd, b, total_gpu_bytes),
                .needs_zero = gdn.needs_zero,
                .was_allocated = true,
            };
        }
        return .{ .buf = null, .needs_zero = gdn.needs_zero, .was_allocated = false };
    }

    fn restoreGdnBlit(
        device: *Device,
        cmd: *CommandBuffer,
        saved: *const MetalCausalSessionSnapshot.SavedGdnStack,
        dst: *MetalGdnStackState,
    ) RuntimeError!void {
        if (saved.was_allocated) {
            try dst.ensureAllocated(device);
            const src_buf = if (saved.buf) |*b| b else return error.InvalidSessionConfig;
            const dst_buf = if (dst.buf) |*b| b else return error.KvCacheOverflow;
            if (src_buf.logical_bytes != dst_buf.logical_bytes) return error.InvalidSessionConfig;
            try cmd.encodeBlitCopy(src_buf, 0, dst_buf, 0, src_buf.logical_bytes);
            dst.needs_zero = saved.needs_zero;
        } else {
            dst.release();
            dst.needs_zero = saved.needs_zero;
        }
    }

    /// Captures a complete GPU + host causal session snapshot (including hybrid GDN conv/SSM states,
    /// SWA/encoder/decoder KV caches, background trees, extrema router pools, cache directories,
    /// microgroup routes, penalty state, and logits) for exact rollback via `restoreCausalSnapshot`.
    pub fn captureCausalSnapshot(self: *MetalSession, allocator: std.mem.Allocator) RuntimeError!MetalCausalSessionSnapshot {
        if (self.cancelled) return error.Cancelled;
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;

        var snap = MetalCausalSessionSnapshot{
            .allocator = allocator,
            .num_levels = num_levels,
            .mode = self.config.mode,
            .kv_precision = self.kv_precision,
            .prefill_mode = self.effective_prefill_mode,
            .open_enc_counts = self.open_enc_counts,
            .open_bottleneck_len = self.open_bottleneck_len,
            .indexer_k_len = self.indexer_k_len,
            .compressed_kv_write_cursor = self.compressed_kv_write_cursor,
            .causal_routes_invalidated_by_decode = self.causal_routes_invalidated_by_decode,
            .open_tokens_len = self.open_tokens_len,
            .meta_pending_len = self.meta_pending_len,
            .counters = self.counters,
            .sampler = self.sampler,
            .swa_tokens_written = self.swa_tokens_written,
            .active_dec0_chunk_idx = self.active_dec0_chunk_idx,
            .bg_blocks_written = self.bg_blocks_written,
            .dec0_prefix_pending = self.dec0_prefix_pending,
            .dec0_prefix_chunk_idx = self.dec0_prefix_chunk_idx,
            .pending_recall_blocks = self.pending_recall_blocks,
            .pending_recall_count = self.pending_recall_count,
            .resident_recall_blocks = self.resident_recall_blocks,
            .resident_recall_count = self.resident_recall_count,
            .last_used_recall_blocks = self.last_used_recall_blocks,
            .last_used_recall_count = self.last_used_recall_count,
            .recall_kv_dirty = self.recall_kv_dirty,
            .recall_scores_pending_meta_g = self.recall_scores_pending_meta_g,
            .router_scores_pending_elig = self.router_scores_pending_elig,
            .router_refresh_events = self.router_refresh_events,
            .last_eligible_blocks = self.last_eligible_blocks,
            .p5_decode_pending_step = self.p5_decode_pending_step,
            .p5_decode_pending_blk_commit = self.p5_decode_pending_blk_commit,
            .p5_pending_salience_blocks = self.p5_pending_salience_blocks,
            .p5_pending_salience_rkv_slots = self.p5_pending_salience_rkv_slots,
            .p5_pending_salience_count = self.p5_pending_salience_count,
            .fixed_step_trace_cursor = self.fixed_step_trace_cursor,
            .p6_perlayer_decode_blocks = self.p6_perlayer_decode_blocks,
            .p6_perlayer_decode_counts = self.p6_perlayer_decode_counts,
            .p6_perlayer_decode_bg_counts = self.p6_perlayer_decode_bg_counts,
            .p6_perlayer_decode_active = self.p6_perlayer_decode_active,
            .has_gpu_argmax_tok = self.has_gpu_argmax_tok,
            .is_prefilled = self.is_prefilled,
            .lower_encoders_released = self.lower_encoders_released,
        };
        errdefer snap.deinit();

        snap.enc_kv = try allocator.alloc(MetalCausalSessionSnapshot.SavedKvCache, num_levels);
        @memset(snap.enc_kv, .{});
        snap.dec_kv = try allocator.alloc(MetalCausalSessionSnapshot.SavedKvCache, num_levels);
        @memset(snap.dec_kv, .{});
        snap.enc_gdn = try allocator.alloc(MetalCausalSessionSnapshot.SavedGdnStack, num_levels);
        @memset(snap.enc_gdn, .{});
        snap.dec_gdn = try allocator.alloc(MetalCausalSessionSnapshot.SavedGdnStack, num_levels);
        @memset(snap.dec_gdn, .{});
        snap.open_enc_states = try allocator.alloc(?Buffer, num_levels);
        @memset(snap.open_enc_states, null);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        for (0..num_levels) |lvl| {
            snap.enc_kv[lvl] = try captureKvBlit(self.device, &cmd, &self.enc_kv[lvl], &snap.total_gpu_bytes);
            snap.dec_kv[lvl] = try captureKvBlit(self.device, &cmd, &self.dec_kv[lvl], &snap.total_gpu_bytes);
            snap.enc_gdn[lvl] = try captureGdnBlit(self.device, &cmd, &self.enc_gdn[lvl], &snap.total_gpu_bytes);
            snap.dec_gdn[lvl] = try captureGdnBlit(self.device, &cmd, &self.dec_gdn[lvl], &snap.total_gpu_bytes);
            if (self.open_enc_states[lvl]) |*ob| {
                snap.open_enc_states[lvl] = try captureBufferBlit(self.device, &cmd, ob, &snap.total_gpu_bytes);
            }
        }
        snap.swa_kv = try captureKvBlit(self.device, &cmd, &self.swa_kv, &snap.total_gpu_bytes);
        snap.swa_gdn = try captureGdnBlit(self.device, &cmd, &self.swa_gdn, &snap.total_gpu_bytes);
        if (self.recall_kv) |*rkv| snap.recall_kv = try captureKvBlit(self.device, &cmd, rkv, &snap.total_gpu_bytes);
        if (self.bg_summary_kv) |*bkv| snap.bg_summary_kv = try captureKvBlit(self.device, &cmd, bkv, &snap.total_gpu_bytes);
        if (self.bg_k_minmax) |*mm| snap.bg_k_minmax = try captureKvBlit(self.device, &cmd, mm, &snap.total_gpu_bytes);
        if (self.oracle_exact_k) |*ok| snap.oracle_exact_k = try captureKvBlit(self.device, &cmd, ok, &snap.total_gpu_bytes);
        if (self.compressed_kv_i8) |*ckv| snap.compressed_kv_i8 = try captureKvBlit(self.device, &cmd, ckv, &snap.total_gpu_bytes);

        if (self.indexer_k_buf) |*b| snap.indexer_k_buf = try captureBufferBlit(self.device, &cmd, b, &snap.total_gpu_bytes);
        if (self.bg_log_w_buf) |*b| snap.bg_log_w_buf = try captureBufferBlit(self.device, &cmd, b, &snap.total_gpu_bytes);
        if (self.bg_frontier_ids) |*b| snap.bg_frontier_ids = try captureBufferBlit(self.device, &cmd, b, &snap.total_gpu_bytes);
        if (self.p5_layer_bg_log_w) |*b| snap.p5_layer_bg_log_w = try captureBufferBlit(self.device, &cmd, b, &snap.total_gpu_bytes);
        if (self.p5_layer_bg_node_ids) |*b| snap.p5_layer_bg_node_ids = try captureBufferBlit(self.device, &cmd, b, &snap.total_gpu_bytes);
        if (self.open_bottleneck) |*b| snap.open_bottleneck = try captureBufferBlit(self.device, &cmd, b, &snap.total_gpu_bytes);
        snap.state_buf = try captureBufferBlit(self.device, &cmd, &self.state_buf, &snap.total_gpu_bytes);
        snap.logits_readback = try captureBufferBlit(self.device, &cmd, &self.logits_readback, &snap.total_gpu_bytes);
        snap.greedy_tok_buf = try captureBufferBlit(self.device, &cmd, &self.greedy_tok_buf, &snap.total_gpu_bytes);

        _ = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p6_g4_capture_snapshot");

        // Deep-copy host mutable structures
        if (self.p5_extrema_trees.len > 0) {
            snap.p5_extrema_trees = try allocator.alloc(?MetalCausalSessionSnapshot.SavedExtremaTree, self.p5_extrema_trees.len);
            @memset(snap.p5_extrema_trees, null);
            for (self.p5_extrema_trees, 0..) |maybe_t, ti| {
                if (maybe_t) |*tree| {
                    var st = MetalCausalSessionSnapshot.SavedExtremaTree{
                        .levels = try allocator.alloc(MetalCausalSessionSnapshot.SavedExtremaLevel, tree.levels.items.len),
                        .total_tokens = tree.total_tokens,
                    };
                    @memset(st.levels, .{});
                    errdefer st.deinit(allocator);
                    for (tree.levels.items, 0..) |lvl, li| {
                        st.levels[li] = .{
                            .count = lvl.count,
                            .k_min = if (lvl.k_min.items.len > 0) try allocator.dupe(f32, lvl.k_min.items) else &.{},
                            .k_max = if (lvl.k_max.items.len > 0) try allocator.dupe(f32, lvl.k_max.items) else &.{},
                            .mu_k = if (lvl.mu_k.items.len > 0) try allocator.dupe(f32, lvl.mu_k.items) else &.{},
                            .mu_v = if (lvl.mu_v.items.len > 0) try allocator.dupe(f32, lvl.mu_v.items) else &.{},
                            .token_counts = if (lvl.token_counts.items.len > 0) try allocator.dupe(u32, lvl.token_counts.items) else &.{},
                            .blk_starts = if (lvl.blk_starts.items.len > 0) try allocator.dupe(u32, lvl.blk_starts.items) else &.{},
                            .blk_ends = if (lvl.blk_ends.items.len > 0) try allocator.dupe(u32, lvl.blk_ends.items) else &.{},
                            .tok_starts = if (lvl.tok_starts.items.len > 0) try allocator.dupe(u32, lvl.tok_starts.items) else &.{},
                            .tok_ends = if (lvl.tok_ends.items.len > 0) try allocator.dupe(u32, lvl.tok_ends.items) else &.{},
                        };
                    }
                    snap.p5_extrema_trees[ti] = st;
                }
            }
        }
        if (self.p5_query_pools.len > 0) {
            snap.p5_query_pools = try allocator.alloc(?MetalCausalSessionSnapshot.SavedQueryPool, self.p5_query_pools.len);
            @memset(snap.p5_query_pools, null);
            for (self.p5_query_pools, 0..) |maybe_p, pi| {
                if (maybe_p) |*pool| {
                    var sp = MetalCausalSessionSnapshot.SavedQueryPool{
                        .data = if (pool.data.len > 0) try allocator.dupe(f32, pool.data) else &.{},
                        .step_ids = if (pool.step_ids.len > 0) try allocator.dupe(u64, pool.step_ids) else &.{},
                        .write_pos = pool.write_pos,
                        .count = pool.count,
                        .last_step_id = pool.last_step_id,
                        .has_last_step = pool.has_last_step,
                    };
                    errdefer sp.deinit(allocator);
                    snap.p5_query_pools[pi] = sp;
                }
            }
        }
        if (self.p5_cache_dir) |*dir| {
            snap.p5_cache_dir = try dir.captureSnapshot(allocator);
        }
        if (self.compressed_kv_index) |*idx| {
            snap.compressed_kv_index = try idx.captureSnapshot(allocator);
        }
        if (self.causal_group_routes.len > 0) {
            snap.causal_group_routes = try allocator.dupe(CausalGroupLayerRoute, self.causal_group_routes);
        }
        if (self.penalty_state.prompt_seen.count() > 0) {
            const pkeys = try allocator.alloc(u32, self.penalty_state.prompt_seen.count());
            var pi: usize = 0;
            var pit = self.penalty_state.prompt_seen.keyIterator();
            while (pit.next()) |k| : (pi += 1) pkeys[pi] = k.*;
            snap.penalty_prompt_seen = pkeys;
        }
        if (self.penalty_state.generated_counts.count() > 0) {
            const gents = try allocator.alloc(MetalCausalSessionSnapshot.SavedTokenCount, self.penalty_state.generated_counts.count());
            var gi: usize = 0;
            var git = self.penalty_state.generated_counts.iterator();
            while (git.next()) |kv| : (gi += 1) {
                gents[gi] = .{ .tok = kv.key_ptr.*, .count = kv.value_ptr.* };
            }
            snap.penalty_generated_counts = gents;
        }
        if (self.open_tokens.len > 0) snap.open_tokens = try allocator.dupe(u32, self.open_tokens);
        if (self.meta_pending_tokens.len > 0) snap.meta_pending_tokens = try allocator.dupe(u32, self.meta_pending_tokens);
        if (self.history_tokens.items.len > 0) snap.history_tokens = try allocator.dupe(u32, self.history_tokens.items);
        if (self.retained_tokens.items.len > 0) snap.retained_tokens = try allocator.dupe(u32, self.retained_tokens.items);
        if (self.last_logits.len > 0) snap.last_logits = try allocator.dupe(f32, self.last_logits);

        return snap;
    }

    /// Restores full GPU + host session state from a previously captured `MetalCausalSessionSnapshot`,
    /// enabling exact causal rollback across GDN + full-attention + router + cache state.
    pub fn restoreCausalSnapshot(self: *MetalSession, snap: *const MetalCausalSessionSnapshot) RuntimeError!void {
        if (self.cancelled) return error.Cancelled;
        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        if (snap.num_levels != num_levels or
            snap.mode != self.config.mode or
            snap.kv_precision != self.kv_precision or
            snap.prefill_mode != self.effective_prefill_mode or
            snap.causal_group_routes.len != self.causal_group_routes.len or
            snap.p5_extrema_trees.len != self.p5_extrema_trees.len or
            snap.p5_query_pools.len != self.p5_query_pools.len or
            snap.open_tokens.len != self.open_tokens.len or
            snap.meta_pending_tokens.len != self.meta_pending_tokens.len or
            snap.last_logits.len != self.last_logits.len)
        {
            return error.InvalidSessionConfig;
        }

        self.deinitChunkedPrefill();
        self.discardPendingCompressedKvWrites();

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();

        for (0..num_levels) |lvl| {
            try restoreKvBlit(self.device, &cmd, &snap.enc_kv[lvl], &self.enc_kv[lvl]);
            try restoreKvBlit(self.device, &cmd, &snap.dec_kv[lvl], &self.dec_kv[lvl]);
            try restoreGdnBlit(self.device, &cmd, &snap.enc_gdn[lvl], &self.enc_gdn[lvl]);
            try restoreGdnBlit(self.device, &cmd, &snap.dec_gdn[lvl], &self.dec_gdn[lvl]);
            if (snap.open_enc_states[lvl]) |*src_ob| {
                if (self.open_enc_states[lvl] == null) {
                    self.open_enc_states[lvl] = try self.device.allocPrivate(@intCast(src_ob.logical_bytes));
                }
                const dst_ob = &self.open_enc_states[lvl].?;
                if (dst_ob.logical_bytes != src_ob.logical_bytes) return error.InvalidSessionConfig;
                try cmd.encodeBlitCopy(src_ob, 0, dst_ob, 0, src_ob.logical_bytes);
            } else if (self.open_enc_states[lvl]) |*dst_ob| {
                dst_ob.deinit();
                self.open_enc_states[lvl] = null;
            }
        }
        try restoreKvBlit(self.device, &cmd, &snap.swa_kv, &self.swa_kv);
        try restoreGdnBlit(self.device, &cmd, &snap.swa_gdn, &self.swa_gdn);
        if (self.recall_kv) |*rkv| try restoreKvBlit(self.device, &cmd, &snap.recall_kv, rkv);
        if (self.bg_summary_kv) |*bkv| try restoreKvBlit(self.device, &cmd, &snap.bg_summary_kv, bkv);
        if (self.bg_k_minmax) |*mm| try restoreKvBlit(self.device, &cmd, &snap.bg_k_minmax, mm);
        if (self.oracle_exact_k) |*ok| try restoreKvBlit(self.device, &cmd, &snap.oracle_exact_k, ok);
        if (self.compressed_kv_i8) |*ckv| try restoreKvBlit(self.device, &cmd, &snap.compressed_kv_i8, ckv);

        if (snap.indexer_k_buf) |*src| {
            if (self.indexer_k_buf == null) {
                self.indexer_k_buf = try self.device.allocPrivate(@intCast(src.logical_bytes));
            }
            const dst = &self.indexer_k_buf.?;
            if (dst.logical_bytes != src.logical_bytes) return error.InvalidSessionConfig;
            try cmd.encodeBlitCopy(src, 0, dst, 0, src.logical_bytes);
        }
        if (snap.bg_log_w_buf) |*src| {
            if (self.bg_log_w_buf) |*dst| try cmd.encodeBlitCopy(src, 0, dst, 0, src.logical_bytes);
        }
        if (snap.bg_frontier_ids) |*src| {
            if (self.bg_frontier_ids) |*dst| try cmd.encodeBlitCopy(src, 0, dst, 0, src.logical_bytes);
        }
        if (snap.p5_layer_bg_log_w) |*src| {
            if (self.p5_layer_bg_log_w) |*dst| try cmd.encodeBlitCopy(src, 0, dst, 0, src.logical_bytes);
        }
        if (snap.p5_layer_bg_node_ids) |*src| {
            if (self.p5_layer_bg_node_ids) |*dst| try cmd.encodeBlitCopy(src, 0, dst, 0, src.logical_bytes);
        }
        if (snap.open_bottleneck) |*src| {
            if (self.open_bottleneck) |*dst| try cmd.encodeBlitCopy(src, 0, dst, 0, src.logical_bytes);
        }
        if (snap.state_buf) |*src| try cmd.encodeBlitCopy(src, 0, &self.state_buf, 0, src.logical_bytes);
        if (snap.logits_readback) |*src| try cmd.encodeBlitCopy(src, 0, &self.logits_readback, 0, src.logical_bytes);
        if (snap.greedy_tok_buf) |*src| try cmd.encodeBlitCopy(src, 0, &self.greedy_tok_buf, 0, src.logical_bytes);

        _ = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p6_g4_restore_snapshot");

        // Restore host mutable structures
        for (self.p5_extrema_trees, 0..) |*maybe_t, ti| {
            if (maybe_t.*) |*tree| {
                const st = snap.p5_extrema_trees[ti] orelse return error.InvalidSessionConfig;
                tree.reset();
                for (st.levels) |sl| {
                    try tree.levels.append(tree.allocator, .{});
                    const dst_lvl = &tree.levels.items[tree.levels.items.len - 1];
                    dst_lvl.count = sl.count;
                    if (sl.k_min.len > 0) try dst_lvl.k_min.appendSlice(tree.allocator, sl.k_min);
                    if (sl.k_max.len > 0) try dst_lvl.k_max.appendSlice(tree.allocator, sl.k_max);
                    if (sl.mu_k.len > 0) try dst_lvl.mu_k.appendSlice(tree.allocator, sl.mu_k);
                    if (sl.mu_v.len > 0) try dst_lvl.mu_v.appendSlice(tree.allocator, sl.mu_v);
                    if (sl.token_counts.len > 0) try dst_lvl.token_counts.appendSlice(tree.allocator, sl.token_counts);
                    if (sl.blk_starts.len > 0) try dst_lvl.blk_starts.appendSlice(tree.allocator, sl.blk_starts);
                    if (sl.blk_ends.len > 0) try dst_lvl.blk_ends.appendSlice(tree.allocator, sl.blk_ends);
                    if (sl.tok_starts.len > 0) try dst_lvl.tok_starts.appendSlice(tree.allocator, sl.tok_starts);
                    if (sl.tok_ends.len > 0) try dst_lvl.tok_ends.appendSlice(tree.allocator, sl.tok_ends);
                }
                tree.total_tokens = st.total_tokens;
            }
        }
        for (self.p5_query_pools, 0..) |*maybe_p, pi| {
            if (maybe_p.*) |*pool| {
                const sp = snap.p5_query_pools[pi] orelse return error.InvalidSessionConfig;
                if (sp.data.len != pool.data.len or sp.step_ids.len != pool.step_ids.len) return error.InvalidSessionConfig;
                if (pool.data.len > 0) @memcpy(pool.data, sp.data);
                if (pool.step_ids.len > 0) @memcpy(pool.step_ids, sp.step_ids);
                pool.write_pos = sp.write_pos;
                pool.count = sp.count;
                pool.last_step_id = sp.last_step_id;
                pool.has_last_step = sp.has_last_step;
            }
        }
        if (self.p5_cache_dir) |*dir| {
            const sd = if (snap.p5_cache_dir) |*s| s else return error.InvalidSessionConfig;
            try dir.restoreSnapshot(sd);
        }
        if (self.compressed_kv_index) |*idx| {
            const si = if (snap.compressed_kv_index) |*s| s else return error.InvalidSessionConfig;
            try idx.restoreSnapshot(si);
        }
        self.compressed_kv_write_cursor = snap.compressed_kv_write_cursor;
        if (self.causal_group_routes.len > 0) @memcpy(self.causal_group_routes, snap.causal_group_routes);
        self.causal_routes_invalidated_by_decode = snap.causal_routes_invalidated_by_decode;

        self.penalty_state.clearRetainingCapacity();
        for (snap.penalty_prompt_seen) |tok| {
            try self.penalty_state.prompt_seen.put(self.allocator, tok, {});
        }
        for (snap.penalty_generated_counts) |tc| {
            try self.penalty_state.generated_counts.put(self.allocator, tc.tok, tc.count);
        }

        if (self.open_tokens.len > 0) @memcpy(self.open_tokens, snap.open_tokens);
        self.open_tokens_len = snap.open_tokens_len;
        if (self.meta_pending_tokens.len > 0) @memcpy(self.meta_pending_tokens, snap.meta_pending_tokens);
        self.meta_pending_len = snap.meta_pending_len;
        self.open_enc_counts = snap.open_enc_counts;
        self.open_bottleneck_len = snap.open_bottleneck_len;
        self.indexer_k_len = snap.indexer_k_len;

        self.history_tokens.clearRetainingCapacity();
        if (snap.history_tokens.len > 0) try self.history_tokens.appendSlice(self.allocator, snap.history_tokens);
        self.retained_tokens.clearRetainingCapacity();
        if (snap.retained_tokens.len > 0) try self.retained_tokens.appendSlice(self.allocator, snap.retained_tokens);
        if (self.last_logits.len > 0) @memcpy(self.last_logits, snap.last_logits);

        self.counters = snap.counters;
        self.sampler = snap.sampler;
        self.swa_tokens_written = snap.swa_tokens_written;
        self.active_dec0_chunk_idx = snap.active_dec0_chunk_idx;
        self.bg_blocks_written = snap.bg_blocks_written;
        self.dec0_prefix_pending = snap.dec0_prefix_pending;
        self.dec0_prefix_chunk_idx = snap.dec0_prefix_chunk_idx;
        self.pending_recall_blocks = snap.pending_recall_blocks;
        self.pending_recall_count = snap.pending_recall_count;
        self.resident_recall_blocks = snap.resident_recall_blocks;
        self.resident_recall_count = snap.resident_recall_count;
        self.last_used_recall_blocks = snap.last_used_recall_blocks;
        self.last_used_recall_count = snap.last_used_recall_count;
        self.recall_kv_dirty = snap.recall_kv_dirty;
        self.recall_scores_pending_meta_g = snap.recall_scores_pending_meta_g;
        self.router_scores_pending_elig = snap.router_scores_pending_elig;
        self.router_refresh_events = snap.router_refresh_events;
        self.last_eligible_blocks = snap.last_eligible_blocks;
        self.p5_decode_pending_step = snap.p5_decode_pending_step;
        self.p5_decode_pending_blk_commit = snap.p5_decode_pending_blk_commit;
        self.p5_pending_salience_blocks = snap.p5_pending_salience_blocks;
        self.p5_pending_salience_rkv_slots = snap.p5_pending_salience_rkv_slots;
        self.p5_pending_salience_count = snap.p5_pending_salience_count;
        self.fixed_step_trace_cursor = snap.fixed_step_trace_cursor;
        self.p6_perlayer_decode_blocks = snap.p6_perlayer_decode_blocks;
        self.p6_perlayer_decode_counts = snap.p6_perlayer_decode_counts;
        self.p6_perlayer_decode_bg_counts = snap.p6_perlayer_decode_bg_counts;
        self.p6_perlayer_decode_active = snap.p6_perlayer_decode_active;
        self.has_gpu_argmax_tok = snap.has_gpu_argmax_tok;
        self.is_prefilled = snap.is_prefilled;
        self.lower_encoders_released = snap.lower_encoders_released;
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
        if (self.bg_summary_kv) |*bkv| bkv.release();
        if (self.bg_k_minmax) |*mm| mm.release();
        if (self.oracle_exact_k) |*ok| ok.release();
        self.discardPendingCompressedKvWrites();
        if (self.compressed_kv_i8) |*ckv| ckv.release();
        if (self.compressed_kv_index) |*idx| idx.reset();
        self.bg_blocks_written = 0;
        for (self.causal_group_routes) |*r| r.* = .{};
        self.causal_routes_invalidated_by_decode = false;
        for (self.p5_extrema_trees) |*t| {
            if (t.*) |*tree| tree.reset();
        }
        for (self.p5_query_pools) |*p| {
            if (p.*) |*pool| pool.reset();
        }
        self.p5_decode_pending_step = null;
        self.p5_decode_pending_blk_commit = null;
        if (self.p5_cache_dir) |*d| d.reset();
        self.p5_pending_salience_count = 0;
        self.router_scores_pending_elig = 0;
        self.last_eligible_blocks = 0;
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
        self.dec0_prefix_pending = false;
        self.dec0_prefix_chunk_idx = 0;
        self.fixed_step_trace_cursor = 0;
        self.last_intervention_result = .{};
        self.p6_perlayer_decode_active = false;
        self.p6_perlayer_decode_counts = @splat(0);
        self.p6_perlayer_decode_bg_counts = @splat(0);
        if (self.g1_step_probe) |g1p| g1p.resetCapture();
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
                if (self.swa_tokens_written > 0 and self.config.use_fused_hint8_decode and
                    r_l >= 1 and r_l + 1 <= self.decode_layout.hint8_x_rot_max_m and
                    self.weights.decoder(0).has_hint8)
                {
                    // P3-G4: Defer dec[0] prefix prefill to fuse with the next decode token
                    // (`M = r_1 + 1` small-M GEMV reads every dec[0] weight matrix ONCE instead of twice!).
                    self.dec0_prefix_pending = true;
                    self.dec0_prefix_chunk_idx = chunk_idx;
                } else {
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
                }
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

    pub fn minRouterLayerIdx(self: *const MetalSession) usize {
        const n_dec0 = self.weights.config.decLayersAt(0);
        if (n_dec0 == 0) return 0;
        const frac = std.math.clamp(self.config.router_min_layer_frac, 0.0, 1.0);
        const idx: usize = @intFromFloat(@floor(frac * @as(f32, @floatFromInt(n_dec0))));
        return @min(idx, n_dec0 - 1);
    }

    fn selectTopKQueryAware(
        self: *MetalSession,
        mode: generation.SparseRouterMode,
        scores_mut: []f32,
        elig: usize,
        k_blk: usize,
        out_blocks: []u32,
    ) RuntimeError!usize {
        if (elig == 0 or k_blk == 0) return 0;
        if (mode == .candidate_exact_mass_oracle or elig == 1) {
            return photon.ops.selectTopKRecallBlocks(scores_mut[0..elig], elig, k_blk, out_blocks);
        }
        // Causal forward-continuation propagation strictly within eligible completed blocks `0..elig-1`:
        // when block `b - 1` matches the query (e.g., key tag / heading / identifier), its immediate
        // causal continuation block `b` often holds the answer/value across the B=16 boundary.
        // Back-to-front in-place update (`b = elig-1 .. 1`) computes `s_eff[b] = s[b] + gamma * s[b-1]`
        // with zero extra allocation and exact fixed budget `K`.
        const gamma: f32 = 0.85;
        var b: usize = elig - 1;
        while (b >= 1) : (b -= 1) {
            scores_mut[b] += gamma * scores_mut[b - 1];
        }
        _ = self;
        return photon.ops.selectTopKRecallBlocks(scores_mut[0..elig], elig, k_blk, out_blocks);
    }

    fn stageCompressedKvTileWrites(
        self: *MetalSession,
        blk_base: usize,
        n_blks: usize,
    ) RuntimeError!?BufferSlice {
        if (n_blks == 0) return null;
        if (self.compressed_kv_i8 == null or self.compressed_kv_index == null or self.compressed_kv_write_slots == null) {
            if (self.config.recall_repr_mode == .compressed_kv_int8) {
                self.gpu_stats.compressed_kv_writes_skipped_cap += @intCast(n_blks);
            }
            return null;
        }
        const idx = &self.compressed_kv_index.?;
        const ws = try self.compressed_kv_write_slots.?.asSliceMut(u32);
        if (self.compressed_kv_write_cursor + n_blks > ws.len) {
            return error.BufferTooSmall;
        }
        const start_cursor = self.compressed_kv_write_cursor;
        const plan = try idx.planTileWrites(
            blk_base,
            n_blks,
            ws[start_cursor .. start_cursor + n_blks],
            &self.compressed_kv_pending_commits,
            self.allocator,
        );
        self.gpu_stats.compressed_kv_writes_skipped_dedup += plan.skipped_dedup;
        self.gpu_stats.compressed_kv_writes_skipped_cap += plan.skipped_cap;
        if (plan.writes == 0) return null;
        self.compressed_kv_write_cursor = start_cursor + n_blks;
        return BufferSlice.at(&self.compressed_kv_write_slots.?, @as(u64, @intCast(start_cursor)) * @sizeOf(u32));
    }

    fn stageCompressedKvSingleBlockWrite(self: *MetalSession, blk_id: usize) RuntimeError!?BufferSlice {
        return self.stageCompressedKvTileWrites(blk_id, 1);
    }

    fn commitPendingCompressedKvWrites(self: *MetalSession) void {
        if (self.compressed_kv_index) |*idx| {
            const meta_size = self.cum_strides[self.weights.config.num_levels];
            for (self.compressed_kv_pending_commits.items) |pw| {
                if (pw.epoch != idx.epoch) continue;
                const evicted = idx.commitPending(pw);
                self.gpu_stats.compressed_kv_writes_committed += 1;
                if (evicted) self.gpu_stats.compressed_kv_evictions += 1;
            }
            if (self.compressed_kv_i8) |*ckv| {
                ckv.len = idx.used_slots * meta_size;
            }
        }
        self.compressed_kv_pending_commits.clearRetainingCapacity();
        self.compressed_kv_write_cursor = 0;
    }

    fn discardPendingCompressedKvWrites(self: *MetalSession) void {
        self.compressed_kv_pending_commits.clearRetainingCapacity();
        self.compressed_kv_write_cursor = 0;
    }

    pub fn compressedKvDirectory(self: *const MetalSession) ?*const CompressedKvBlockIndex {
        return if (self.compressed_kv_index) |*idx| idx else null;
    }

    pub fn compressedKvPlan(self: *const MetalSession) CompressedKvSubsystemPlan {
        return self.compressed_kv_plan;
    }

    pub fn isDenseExactPrefill(self: *const MetalSession) bool {
        return self.config.phase5_oracle_mode.usesDenseExactPrefill();
    }

    pub fn isDenseExactDecode(self: *const MetalSession) bool {
        return self.config.recall_repr_mode == .dense_exact_kv_oracle or
            self.config.phase5_oracle_mode.usesDenseExactDecode();
    }

    pub fn isCausalHierPrefill(self: *const MetalSession) bool {
        return self.effective_prefill_mode.isCausalHierarchical();
    }

    pub fn effectiveSwaWindow(self: *const MetalSession) u32 {
        return self.effective_swa_window;
    }

    pub fn effectivePrefillMode(self: *const MetalSession) Phase5PrefillMode {
        return self.effective_prefill_mode;
    }

    pub fn effectivePrefillGroupQ(self: *const MetalSession) u32 {
        return self.effective_prefill_group_q;
    }

    pub fn p5RouterActive(self: *const MetalSession) bool {
        return self.p5_extrema_trees.len > 0;
    }

    pub fn p5ExtremaTree(self: *const MetalSession, layer_idx: usize) ?*const router_p5.ExtremaSummaryTree {
        if (layer_idx >= self.p5_extrema_trees.len) return null;
        return if (self.p5_extrema_trees[layer_idx]) |*t| t else null;
    }

    pub fn p5CacheDirectory(self: *const MetalSession) ?*const cache_p5.HistoricalCacheDirectory {
        return if (self.p5_cache_dir) |*d| d else null;
    }

    fn p5EffectiveAdaptiveKMax(self: *const MetalSession) usize {
        const base_k: usize = @intCast(self.effective_sparse_recall_k);
        if (self.config.p5_adaptive_k_max > 0) {
            return @min(@as(usize, self.config.p5_adaptive_k_max), photon.MAX_SPARSE_RECALL_K);
        }
        return base_k;
    }

    fn p5FullLayerOrdinal(self: *const MetalSession, layer_idx: usize) usize {
        const cfg = &self.weights.config;
        const mask: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
        var ord: usize = 0;
        for (0..layer_idx) |li| {
            if (mask == 0 or li >= 64 or ((mask & (@as(u64, 1) << @intCast(li))) == 0)) ord += 1;
        }
        return ord;
    }

    /// GPU-to-GPU blit copy of one compressed INT8 KV slot (`src_slot -> dst_slot`) across all
    /// active full-attention layers when `HistoricalCacheDirectory` promotes a displaced recent block
    /// into the stratified coverage or causal salience tier.
    fn runBlitPromoteCompressedKvSlot(self: *MetalSession, src_slot: u32, dst_slot: u32) RuntimeError!void {
        if (src_slot == dst_slot) return;
        const ckv = if (self.compressed_kv_i8) |*c| c else return;
        const cfg = &self.weights.config;
        const B = self.cum_strides[cfg.num_levels];
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const i8_blk_bytes: u64 = @intCast(B * kv_dim);
        const scale_blk_bytes: u64 = @intCast(B * cfg.n_kv_heads * @sizeOf(f32));
        const src_i8_off = @as(u64, src_slot) * i8_blk_bytes;
        const dst_i8_off = @as(u64, dst_slot) * i8_blk_bytes;
        const src_sc_off = @as(u64, src_slot) * scale_blk_bytes;
        const dst_sc_off = @as(u64, dst_slot) * scale_blk_bytes;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        for (0..cfg.decLayersAt(0)) |li| {
            if (!ckv.hasLayer(li)) continue;
            const bufs = try ckv.layerBuffers(li);
            try cmd.encodeBlitCopy(bufs.k_cache.buffer, bufs.k_cache.offset + src_i8_off, bufs.k_cache.buffer, bufs.k_cache.offset + dst_i8_off, i8_blk_bytes);
            try cmd.encodeBlitCopy(bufs.v_cache.buffer, bufs.v_cache.offset + src_i8_off, bufs.v_cache.buffer, bufs.v_cache.offset + dst_i8_off, i8_blk_bytes);
            if (bufs.k_scales) |ks| {
                try cmd.encodeBlitCopy(ks.buffer, ks.offset + src_sc_off, ks.buffer, ks.offset + dst_sc_off, scale_blk_bytes);
            }
            if (bufs.v_scales) |vs| {
                try cmd.encodeBlitCopy(vs.buffer, vs.offset + src_sc_off, vs.buffer, vs.offset + dst_sc_off, scale_blk_bytes);
            }
        }
        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g3_cache_promote_blit");
        self.recordCommandTiming(sample, false, 1);
    }

    /// Ingests one newly completed block `blk_id` into `p5_cache_dir`, executing a GPU blit promotion
    /// BEFORE returning the target write slot whenever a displaced recent block is promoted to
    /// coverage or salience. Returns the destination slot to quantize `blk_id` into (or `null` if skipped).
    fn planP5CacheSingleBlockIngest(
        self: *MetalSession,
        blk_id: usize,
        step_id: u64,
    ) RuntimeError!?u32 {
        const dir = if (self.p5_cache_dir) |*d| d else return null;
        const cfg = &self.weights.config;
        const B = self.cum_strides[cfg.num_levels];

        // Snapshot the recent-ring slot that may be displaced so we can detect recent -> coverage/salience promotion.
        const rec_cap = dir.rec_end - dir.pin_end;
        var pre_rec_slot: ?u32 = null;
        var pre_displaced_blk: ?usize = null;
        if (rec_cap > 0 and blk_id >= dir.pin_end and dir.lookup(blk_id).hit == false) {
            const rs: u32 = @intCast(dir.pin_end + (dir.recent_cursor % rec_cap));
            pre_rec_slot = rs;
            if (dir.slots[rs].blk_id >= 0) {
                pre_displaced_blk = @intCast(dir.slots[rs].blk_id);
            }
        }

        const res = try dir.ingestBlock(blk_id, step_id);
        if (pre_displaced_blk) |old_blk| {
            if (pre_rec_slot) |old_slot| {
                const after = dir.lookup(old_blk);
                if (after.hit and after.slot != null and after.slot.? != old_slot) {
                    try self.runBlitPromoteCompressedKvSlot(old_slot, after.slot.?);
                    self.gpu_stats.p5_cache_promotions += 1;
                }
            }
        }

        if (res.reason == .already_resident) {
            self.gpu_stats.compressed_kv_writes_skipped_dedup += 1;
            return null;
        }
        if (!res.admitted or res.slot == null) {
            self.gpu_stats.compressed_kv_writes_skipped_cap += 1;
            return null;
        }
        self.gpu_stats.compressed_kv_writes_committed += 1;
        if (res.evicted_blk_id != null) {
            self.gpu_stats.compressed_kv_evictions += 1;
        }
        if (self.compressed_kv_i8) |*ckv| {
            ckv.len = dir.used_slots * B;
        }
        return res.slot.?;
    }

    /// Quantizes ONE freshly materialized block from `recall_kv` (`src_tok_offset`) or `swa_kv` ring
    /// directly into `compressed_kv_i8[dst_slot]` across all active full-attention layers.
    fn quantizeSingleBlockToCompressedKvSlot(
        self: *MetalSession,
        src_kv: *const MetalKvCache,
        src_tok_offset: usize,
        ring_cap: usize,
        dst_slot: u32,
    ) RuntimeError!void {
        const ckv = if (self.compressed_kv_i8) |*c| c else return;
        const slot_buf = if (self.p5_cache_single_slot_buf) |*b| b else return;
        const cfg = &self.weights.config;
        const B = self.cum_strides[cfg.num_levels];
        const slot_cap = ckv.capacity / @max(B, 1);
        if (slot_cap == 0 or dst_slot >= slot_cap) return;

        (try slot_buf.asSliceMut(u32))[0] = dst_slot;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (0..cfg.decLayersAt(0)) |li| {
                if (!ckv.hasLayer(li) or !src_kv.hasLayer(li)) continue;
                const src_bufs = try src_kv.layerBuffers(li);
                const ckv_bufs = try ckv.layerBuffers(li);
                try self.kernels.encodeQuantizeKvBlocksI8Checked(
                    &enc,
                    src_bufs.k_cache,
                    src_bufs.v_cache,
                    BufferSlice.whole(slot_buf),
                    ckv_bufs.k_cache,
                    ckv_bufs.v_cache,
                    ckv_bufs.k_scales.?,
                    ckv_bufs.v_scales.?,
                    src_tok_offset,
                    1,
                    B,
                    ring_cap,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    slot_cap,
                );
            }
            enc.memoryBarrier();
            enc.end();
        }
        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g3_cache_quantize_blk");
        self.recordCommandTiming(sample, false, 1);
    }

    /// Appends `n_blks` completed post-RoPE K/V blocks per full-attention layer from `p5_blk_readback_{k,v}`
    /// into each layer's `ExtremaSummaryTree`.
    fn commitP5ExtremaBlocksFromStaging(self: *MetalSession, n_blks: usize) RuntimeError!void {
        if (n_blks == 0 or self.p5_extrema_trees.len == 0) return;
        const cfg = &self.weights.config;
        const B = self.cum_strides[cfg.num_levels];
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const blk_floats = B * kv_dim;
        const layer_stride = self.p5_blk_readback_cap * blk_floats;
        const k_all = try self.p5_blk_readback_k.?.asSliceConst(f32);
        const v_all = try self.p5_blk_readback_v.?.asSliceConst(f32);

        var full_ord: usize = 0;
        for (0..cfg.decLayersAt(0)) |li| {
            const tree_ptr = if (self.p5_extrema_trees[li]) |*t| t else continue;
            const base = full_ord * layer_stride;
            for (0..n_blks) |bi| {
                const off = base + bi * blk_floats;
                _ = try tree_ptr.appendBlock(k_all[off .. off + blk_floats], v_all[off .. off + blk_floats], B);
            }
            full_ord += 1;
        }
    }

    /// Returns true when `compressed_kv_int8` cache misses should be demoted strictly once to
    /// already-resident background summary nodes instead of invoking 64-layer stateless-halo replay.
    pub fn shouldDemoteCompressedKvMisses(self: *const MetalSession) bool {
        if (self.config.recall_repr_mode != .compressed_kv_int8) return false;
        if (self.config.effectiveCompressedKvMissPolicy() != .demote_to_bg_summary) return false;
        if (self.config.one_softmax_bg_mode == .none) return false;
        if (self.bg_summary_kv == null) return false;
        return true;
    }

    /// Runs `router_p5.refineDisjointFrontier` on layer `layer_idx`'s `ExtremaSummaryTree` + `CausalQueryPool`
    /// over `[0, elig_blocks)` strictly causally at `step_id`, writing sorted exact block IDs (`out_exact`)
    /// and translated disjoint background frontier slots/log-weights (`out_bg_ids`, `out_bg_lw`).
    fn runP5ExtremaRouteForLayer(
        self: *MetalSession,
        layer_idx: usize,
        step_id: u64,
        elig_blocks: usize,
        k_budget: usize,
        pin_sink_blocks: usize,
        out_exact: []u32,
        out_bg_ids: ?[]u32,
        out_bg_lw: ?[]f32,
        demote_misses: bool,
    ) RuntimeError!struct { exact_count: usize, bg_count: usize, result: router_p5.RefinementResult } {
        const tree = &(self.p5_extrema_trees[layer_idx] orelse return error.InvalidSessionConfig);
        const pool = &(self.p5_query_pools[layer_idx] orelse return error.InvalidSessionConfig);
        const eff_elig = @min(elig_blocks, tree.leafCount());
        if (eff_elig == 0) {
            return .{ .exact_count = 0, .bg_count = 0, .result = .{} };
        }

        const cap_k = @min(@min(k_budget, eff_elig), out_exact.len);
        const pin_n = @min(pin_sink_blocks, cap_k);
        var pinned: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
        for (0..pin_n) |pi| pinned[pi] = @intCast(pi);

        const k_max_rem = cap_k - pin_n;
        const k_min_rem = @min(@as(usize, self.config.p5_adaptive_k_min), k_max_rem);

        var ref_exact_buf: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
        const bg_node_cap: usize = if (out_bg_ids) |ids| @max(ids.len, 1) else @max(eff_elig, 1);
        const bg_nodes = try self.allocator.alloc(router_p5.BgFrontierNode, bg_node_cap);
        defer self.allocator.free(bg_nodes);

        const ref_cfg = router_p5.RefinementConfig{
            .policy = p5RouterScoringPolicy(self.config.p5_router_mode),
            .priority_metric = .score,
            .head_agg = .max_head,
            .v_max = @max(@as(usize, self.config.p5_max_visited_nodes), 1),
            .k_min = k_min_rem,
            .k_max = k_max_rem,
            .m_max = @max(@as(usize, self.config.p5_max_bg_nodes), 1),
            .adaptive_mass_threshold = @as(f64, self.config.p5_adaptive_mass_thresh),
            .max_query_step = step_id,
            .bg_log_w_bias = self.config.bg_log_w_bias,
        };

        const res = try router_p5.refineDisjointFrontier(
            self.allocator,
            tree,
            pool,
            eff_elig,
            pinned[0..pin_n],
            ref_cfg,
            ref_exact_buf[0..k_max_rem],
            bg_nodes,
        );

        // Merge pinned sink + refined exact blocks and sort strictly ascending.
        var cand_exact: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
        var cand_count: usize = 0;
        for (0..pin_n) |pi| {
            cand_exact[cand_count] = pinned[pi];
            cand_count += 1;
        }
        for (0..res.selected_exact_blocks) |ri| {
            if (cand_count < cand_exact.len and cand_count < out_exact.len) {
                cand_exact[cand_count] = ref_exact_buf[ri];
                cand_count += 1;
            }
        }
        if (cand_count > 1) {
            std.mem.sort(u32, cand_exact[0..cand_count], {}, std.sort.asc(u32));
        }

        var total_exact: usize = 0;
        var missed_buf: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
        var n_missed: usize = 0;
        if (demote_misses) {
            const meta_size = self.cum_strides[self.weights.config.num_levels];
            const cur_blk = @as(usize, @intCast(step_id)) / @max(meta_size, 1);
            const fres = filterResidentForBgDemotion(
                cand_exact[0..cand_count],
                if (self.p5_cache_dir) |*dir| dir else null,
                if (self.compressed_kv_index) |*idx| idx else null,
                cur_blk,
                out_exact,
                null,
                &missed_buf,
                &self.gpu_stats,
            );
            total_exact = fres.resident_count;
            n_missed = fres.missed_count;
        } else {
            @memcpy(out_exact[0..cand_count], cand_exact[0..cand_count]);
            total_exact = cand_count;
        }

        // Translate emitted disjoint `BgFrontierNode`s to `bg_summary_kv` slot indices,
        // and append L0 summary nodes for any demoted cache-miss blocks so `[0, eff_elig)`
        // remains partitioned STRICTLY ONCE across `resident_exact U bg_frontier`.
        var bg_count: usize = 0;
        if (out_bg_ids != null and out_bg_lw != null) {
            const dst_ids = out_bg_ids.?;
            const dst_lw = out_bg_lw.?;
            const lim = @min(dst_ids.len, dst_lw.len);
            if (res.emitted_bg_nodes + n_missed > lim) return error.BufferTooSmall;
            for (bg_nodes[0..res.emitted_bg_nodes]) |bn| {
                const slot = p5NodeToBgSlot(bn.level, bn.node_index, self.bg_tree_l1_base, self.bg_tree_l2_base, self.bg_tree_l3_base) orelse
                    return error.BufferTooSmall;
                dst_ids[bg_count] = slot;
                dst_lw[bg_count] = bn.log_weight;
                bg_count += 1;
            }
            for (missed_buf[0..n_missed]) |blk| {
                const slot = p5NodeToBgSlot(0, blk, self.bg_tree_l1_base, self.bg_tree_l2_base, self.bg_tree_l3_base) orelse
                    return error.BufferTooSmall;
                const tok_cnt = tree.nodeView(.{ .level = 0, .index = blk }).token_count;
                const log_w: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(@max(tok_cnt, 1)))))) + self.config.bg_log_w_bias;
                dst_ids[bg_count] = slot;
                dst_lw[bg_count] = log_w;
                bg_count += 1;
            }
        }

        self.gpu_stats.p5_router_calls += 1;
        self.gpu_stats.p5_router_visited_nodes += @intCast(res.visited_nodes);
        self.gpu_stats.p5_router_selected_blocks_total += @intCast(total_exact);
        self.gpu_stats.p5_router_bg_nodes_total += @intCast(if (out_bg_ids != null) bg_count else res.emitted_bg_nodes);
        if (res.budget_hit_reason == .adaptive_threshold) {
            self.gpu_stats.p5_router_adaptive_stops += 1;
        }

        return .{ .exact_count = total_exact, .bg_count = bg_count, .result = res };
    }

    /// Runs P5-G3 extrema upper-bound routing across active decode layers (`>= minRouterLayerIdx`)
    /// to select `self.pending_recall_blocks[0..n_sel]` with adaptive-K support.
    fn runP5ExtremaDecodeSelection(self: *MetalSession, step_id: u64, elig_blocks: usize) RuntimeError!void {
        const cfg = &self.weights.config;
        const k_budget = self.p5EffectiveAdaptiveKMax();
        if (elig_blocks == 0 or k_budget == 0) {
            self.pending_recall_count = 0;
            self.recall_kv_dirty = false;
            self.resident_recall_count = 0;
            if (self.recall_kv) |*rkv| rkv.len = 0;
            return;
        }

        const min_l = self.minRouterLayerIdx();
        const votes = try self.allocator.alloc(u32, elig_blocks);
        defer self.allocator.free(votes);
        @memset(votes, 0);

        var max_layer_k: usize = 0;
        var any_layer_routed = false;
        var tmp_exact: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);

        for (0..cfg.decLayersAt(0)) |li| {
            if (li < min_l) continue;
            if (self.p5_extrema_trees[li] == null or self.p5_query_pools[li] == null) continue;
            if (self.p5_query_pools[li].?.activeCount(step_id) == 0) continue;
            const r = try self.runP5ExtremaRouteForLayer(
                li,
                step_id,
                elig_blocks,
                k_budget,
                @intCast(self.config.p5_pin_sink_blocks),
                &tmp_exact,
                null,
                null,
                false,
            );
            any_layer_routed = true;
            if (r.exact_count > max_layer_k) max_layer_k = r.exact_count;
            for (tmp_exact[0..r.exact_count]) |blk| {
                if (blk < elig_blocks) votes[blk] += 1;
            }
        }

        // If minRouterLayerIdx excluded all full-attn layers on tiny test configs, fall back to all full-attn layers.
        if (!any_layer_routed) {
            for (0..cfg.decLayersAt(0)) |li| {
                if (self.p5_extrema_trees[li] == null or self.p5_query_pools[li] == null) continue;
                if (self.p5_query_pools[li].?.activeCount(step_id) == 0) continue;
                const r = try self.runP5ExtremaRouteForLayer(
                    li,
                    step_id,
                    elig_blocks,
                    k_budget,
                    @intCast(self.config.p5_pin_sink_blocks),
                    &tmp_exact,
                    null,
                    null,
                    false,
                );
                if (r.exact_count > max_layer_k) max_layer_k = r.exact_count;
                for (tmp_exact[0..r.exact_count]) |blk| {
                    if (blk < elig_blocks) votes[blk] += 1;
                }
            }
        }

        // Select top `target_k = max_layer_k` blocks by deterministic vote count (tie-broken by smaller blk_id).
        const target_k = @min(max_layer_k, @min(k_budget, elig_blocks));
        const used = try self.allocator.alloc(bool, elig_blocks);
        defer self.allocator.free(used);
        @memset(used, false);

        var n_sel: usize = 0;
        const pin_n = @min(@as(usize, self.config.p5_pin_sink_blocks), target_k);
        for (0..pin_n) |pi| {
            self.pending_recall_blocks[n_sel] = @intCast(pi);
            used[pi] = true;
            n_sel += 1;
        }
        while (n_sel < target_k) {
            var best_b: ?usize = null;
            var best_v: u32 = 0;
            for (0..elig_blocks) |b| {
                if (used[b] or votes[b] == 0) continue;
                if (best_b == null or votes[b] > best_v) {
                    best_b = b;
                    best_v = votes[b];
                }
            }
            const pick = best_b orelse break;
            used[pick] = true;
            self.pending_recall_blocks[n_sel] = @intCast(pick);
            n_sel += 1;
        }
        if (n_sel > 1) {
            std.mem.sort(u32, self.pending_recall_blocks[0..n_sel], {}, std.sort.asc(u32));
        }

        self.pending_recall_count = n_sel;
        self.recall_kv_dirty = (n_sel > 0);
        self.last_eligible_blocks = elig_blocks;
        self.router_refresh_events += 1;
        if (n_sel == 0) {
            self.resident_recall_count = 0;
            if (self.recall_kv) |*rkv| rkv.len = 0;
        }
    }

    /// Builds an extrema-refined disjoint background summary frontier for decode step `step_id`
    /// covering `[0, elig_blocks) \ refined` STRICTLY ONCE.
    fn buildP5ExtremaDecodeBgFrontier(
        self: *MetalSession,
        step_id: u64,
        elig_blocks: usize,
        refined: []const u32,
        out_node_ids: []u32,
        out_log_w: []f32,
    ) RuntimeError!BgFrontierSummary {
        const cfg = &self.weights.config;
        // Pick the deepest full-attention layer whose query pool has an active causal query.
        var rep_layer: ?usize = null;
        for (0..cfg.decLayersAt(0)) |li| {
            if (self.p5_extrema_trees[li] != null and self.p5_query_pools[li] != null) {
                if (self.p5_query_pools[li].?.activeCount(step_id) > 0 and self.p5_extrema_trees[li].?.leafCount() >= elig_blocks) {
                    rep_layer = li;
                }
            }
        }
        const li = rep_layer orelse {
            return try buildDisjointBgFrontierChecked(
                self.config.one_softmax_bg_mode,
                elig_blocks,
                refined,
                null,
                @intCast(self.config.bg_adaptive_top_m),
                self.bg_tree_l1_base,
                self.bg_tree_l2_base,
                self.cum_strides[cfg.num_levels],
                self.config.bg_log_w_bias,
                out_node_ids,
                out_log_w,
            );
        };
        const tree = &self.p5_extrema_trees[li].?;
        const pool = &self.p5_query_pools[li].?;
        const lim = @min(out_node_ids.len, out_log_w.len);
        const bg_nodes = try self.allocator.alloc(router_p5.BgFrontierNode, @max(lim, 1));
        defer self.allocator.free(bg_nodes);

        const res = try router_p5.refineDisjointFrontier(
            self.allocator,
            tree,
            pool,
            elig_blocks,
            refined,
            .{
                .policy = p5RouterScoringPolicy(self.config.p5_router_mode),
                .priority_metric = .score,
                .head_agg = .max_head,
                .v_max = @max(@as(usize, self.config.p5_max_visited_nodes), 1),
                .k_min = 0,
                .k_max = 0,
                .m_max = @max(@as(usize, self.config.p5_max_bg_nodes), 1),
                .adaptive_mass_threshold = 0.0,
                .max_query_step = step_id,
                .bg_log_w_bias = self.config.bg_log_w_bias,
                .refine_bg_after_k_max = true,
            },
            &.{},
            bg_nodes,
        );
        if (res.emitted_bg_nodes > lim) return error.BufferTooSmall;
        var summary = BgFrontierSummary{
            .frontier_len = res.emitted_bg_nodes,
            .required_len = res.emitted_bg_nodes,
            .covered_tokens = res.covered_eligible_tokens,
            .truncated = false,
        };
        for (bg_nodes[0..res.emitted_bg_nodes], 0..) |bn, idx| {
            const slot = p5NodeToBgSlot(bn.level, bn.node_index, self.bg_tree_l1_base, self.bg_tree_l2_base, self.bg_tree_l3_base) orelse
                return error.BufferTooSmall;
            out_node_ids[idx] = slot;
            out_log_w[idx] = bn.log_weight;
            switch (bn.level) {
                0 => summary.l0_nodes += 1,
                1 => summary.l1_nodes += 1,
                else => summary.l2_nodes += 1,
            }
        }
        return summary;
    }

    pub fn attachStateProbe(self: *MetalSession, probe: ?*MetalStateProbe) void {
        self.state_probe = probe;
    }

    pub fn attachG1StepProbe(self: *MetalSession, probe: ?*MetalG1StepProbe) void {
        self.g1_step_probe = probe;
    }

    /// Attaches an optional zero-overhead pre-free memory telemetry hook (`null` disables).
    pub fn attachMemoryHook(self: *MetalSession, hook: ?memory_telemetry.MemoryPhaseHook) void {
        self.memory_hook = hook;
    }

    fn pushTransientBuf(slots: *[12]?*const Buffer, buf: *const Buffer) ?usize {
        for (slots, 0..) |*slot, i| {
            if (slot.* == null) {
                slot.* = buf;
                return i;
            }
        }
        return null;
    }

    fn popTransientBuf(slots: *[12]?*const Buffer, idx_opt: ?usize) void {
        if (idx_opt) |idx| {
            slots[idx] = null;
        }
    }

    fn emitMemoryPhase(self: *const MetalSession, phase: memory_telemetry.PhasePoint) void {
        const hook = self.memory_hook orelse return;
        var scratch_list: [12]*const Buffer = undefined;
        var n_scratch: usize = 0;
        for (self.active_transient_scratch) |b_opt| {
            if (b_opt) |b| {
                scratch_list[n_scratch] = b;
                n_scratch += 1;
            }
        }
        var staging_list: [12]*const Buffer = undefined;
        var n_staging: usize = 0;
        for (self.active_transient_staging) |b_opt| {
            if (b_opt) |b| {
                staging_list[n_staging] = b;
                n_staging += 1;
            }
        }
        hook.emit(phase, scratch_list[0..n_scratch], staging_list[0..n_staging]);
    }

    /// Returns the live runtime diagnostic/oracle audit state derived directly from
    /// `self.config` and attached GPU probes (never hardcoded literals).
    pub fn oracleAuditState(self: *const MetalSession) OracleAuditState {
        return self.config.oracleAuditState(self.g1_step_probe != null, self.state_probe != null);
    }

    /// Returns the most recent `required_block_replace` intervention summary (`FF`/`BF`).
    pub fn lastInterventionResult(self: *const MetalSession) RequiredBlockInterventionResult {
        return self.last_intervention_result;
    }

    fn finishDecodeStepPostSubmit(self: *MetalSession) RuntimeError!void {
        self.p6_perlayer_decode_active = false;
        self.commitPendingCompressedKvWrites();
        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];

        // P5-G3: Commit newly completed decode block to extrema trees & bounded cache directory (with GPU promotion blit).
        if (self.p5_decode_pending_blk_commit) |blk_id| {
            self.p5_decode_pending_blk_commit = null;
            if (self.p5RouterActive()) {
                try self.commitP5ExtremaBlocksFromStaging(1);
            }
            if (self.p5_cache_dir != null) {
                const step_for_blk: u64 = self.p5_decode_pending_step orelse @intCast(if (self.swa_tokens_written > 0) self.swa_tokens_written - 1 else 0);
                if (try self.planP5CacheSingleBlockIngest(blk_id, step_for_blk)) |dst_slot| {
                    try self.quantizeSingleBlockToCompressedKvSlot(&self.swa_kv, blk_id * meta_size, self.swa_kv.capacity, dst_slot);
                }
            }
        }

        // P5-G3: Quantize any miss-admitted causal salience blocks directly from `recall_kv` into `compressed_kv_i8`.
        if (self.p5_pending_salience_count > 0) {
            const cnt = self.p5_pending_salience_count;
            self.p5_pending_salience_count = 0;
            if (self.p5_cache_dir) |*dir| {
                if (dir.config.policy == .causal_salience_coverage and self.recall_kv != null) {
                    const step_id: u64 = self.p5_decode_pending_step orelse @intCast(if (self.swa_tokens_written > 0) self.swa_tokens_written - 1 else 0);
                    for (0..cnt) |si| {
                        const blk: usize = self.p5_pending_salience_blocks[si];
                        const rkv_slot: usize = self.p5_pending_salience_rkv_slots[si];
                        const sres = dir.recordCausalSalience(step_id, blk, 1.0, true) catch continue;
                        if (sres.admitted_on_miss and sres.slot != null) {
                            try self.quantizeSingleBlockToCompressedKvSlot(&self.recall_kv.?, rkv_slot * meta_size, 0, sres.slot.?);
                            self.gpu_stats.p5_cache_salience_admissions += 1;
                            if (self.compressed_kv_i8) |*ckv| ckv.len = dir.used_slots * meta_size;
                        }
                    }
                }
            }
        }

        // P5-G3: Push live post-RoPE decode queries into per-layer causal query pools and run extrema router if due.
        const pending_p5_step = self.p5_decode_pending_step;
        self.p5_decode_pending_step = null;
        if (self.p5RouterActive() and pending_p5_step != null and self.p5_q_readback != null) {
            const step_id = pending_p5_step.?;
            const q_dim = cfg.n_heads * cfg.head_dim;
            const q_all = try self.p5_q_readback.?.asSliceConst(f32);
            var full_ord: usize = 0;
            for (0..cfg.decLayersAt(0)) |li| {
                const pool_ptr = if (self.p5_query_pools[li]) |*pl| pl else continue;
                const off = full_ord * q_dim;
                try pool_ptr.push(step_id, q_all[off .. off + q_dim]);
                full_ord += 1;
            }
            if (!self.isDenseExactDecode() and self.effective_sparse_recall_k > 0 and self.bg_blocks_written > 0) {
                self.recall_scores_pending_meta_g = 0;
                self.router_scores_pending_elig = 0;
                const elig_raw = photon.ops.eligibleRecallBlockCount(self.swa_tokens_written / meta_size, meta_size, self.effective_swa_window);
                const elig = @min(elig_raw, self.bg_blocks_written);
                const interval: usize = @max(@as(usize, self.config.router_refresh_interval), 1);
                if (elig > 0 and ((self.resident_recall_count == 0 and self.router_refresh_events == 0) or (self.swa_tokens_written % interval == 0))) {
                    try self.runP5ExtremaDecodeSelection(step_id, elig);
                    if (self.config.phase6_oracle_intervention == .required_block_replace and self.config.oracle_required_blocks.len > 0) {
                        var replaced_p5: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                        const ires_p5 = try applyRequiredBlockReplaceIntervention(
                            self.pending_recall_blocks[0..self.pending_recall_count],
                            null,
                            elig,
                            self.p5EffectiveAdaptiveKMax(),
                            @intCast(self.config.p5_pin_sink_blocks),
                            self.config.oracle_required_blocks,
                            self.config.oracle_strict_required_eligibility,
                            &replaced_p5,
                        );
                        self.last_intervention_result = ires_p5;
                        @memcpy(self.pending_recall_blocks[0..ires_p5.selected_count], replaced_p5[0..ires_p5.selected_count]);
                        self.pending_recall_count = ires_p5.selected_count;
                        self.recall_kv_dirty = (ires_p5.selected_count > 0);
                    }
                }
                return;
            }
        }

        if (self.isDenseExactDecode()) {
            self.recall_scores_pending_meta_g = 0;
            self.router_scores_pending_elig = 0;
            self.recall_kv_dirty = false;
            return;
        }
        if (self.effective_sparse_recall_k == 0) return;
        const k_blk: usize = @intCast(self.effective_sparse_recall_k);
        const mode = self.config.sparse_router_mode;

        if (isQueryAwareRouter(mode)) {
            self.recall_scores_pending_meta_g = 0;
            if (self.router_scores_pending_elig == 0) return;
            const elig = self.router_scores_pending_elig;
            self.router_scores_pending_elig = 0;
            self.last_eligible_blocks = elig;
            self.router_refresh_events += 1;

            const scores_all = try self.router_block_scores.?.asSliceMut(f32);
            var n_sel = try self.selectTopKQueryAware(
                mode,
                scores_all,
                elig,
                k_blk,
                &self.pending_recall_blocks,
            );
            if (self.config.phase6_oracle_intervention == .required_block_replace and self.config.oracle_required_blocks.len > 0) {
                var replaced: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                const ires = try applyRequiredBlockReplaceIntervention(
                    self.pending_recall_blocks[0..n_sel],
                    scores_all[0..elig],
                    elig,
                    k_blk,
                    @intCast(self.config.p5_pin_sink_blocks),
                    self.config.oracle_required_blocks,
                    self.config.oracle_strict_required_eligibility,
                    &replaced,
                );
                self.last_intervention_result = ires;
                @memcpy(self.pending_recall_blocks[0..ires.selected_count], replaced[0..ires.selected_count]);
                n_sel = ires.selected_count;
            }
            self.pending_recall_count = n_sel;
            self.recall_kv_dirty = (n_sel > 0);
            if (n_sel == 0) {
                self.resident_recall_count = 0;
                if (self.recall_kv) |*rkv| rkv.len = 0;
            }
            return;
        }

        if (mode != .lightning_indexer) {
            self.recall_scores_pending_meta_g = 0;
            const g_now = self.swa_tokens_written / meta_size;
            const elig = photon.ops.eligibleRecallBlockCount(g_now, meta_size, self.effective_swa_window);
            self.last_eligible_blocks = elig;
            if (elig == 0) {
                self.pending_recall_count = 0;
                self.resident_recall_count = 0;
                self.recall_kv_dirty = false;
                if (self.recall_kv) |*rkv| rkv.len = 0;
                return;
            }
            const interval: usize = @max(@as(usize, self.config.router_refresh_interval), 1);
            if ((self.resident_recall_count == 0 and self.router_refresh_events == 0) or (self.swa_tokens_written % interval == 0)) {
                const targets_slice = if (mode == .fixed_trace) self.config.fixed_recall_blocks else self.config.oracle_target_blocks;
                const n_sel = selectBlocksNonQuery(
                    mode,
                    elig,
                    k_blk,
                    self.config.router_seed,
                    @intCast(self.swa_tokens_written),
                    targets_slice,
                    &self.pending_recall_blocks,
                );
                self.pending_recall_count = n_sel;
                self.recall_kv_dirty = (n_sel > 0);
                self.router_refresh_events += 1;
                if (n_sel == 0) {
                    self.resident_recall_count = 0;
                    if (self.recall_kv) |*rkv| rkv.len = 0;
                }
            }
            return;
        }

        if (self.recall_scores_pending_meta_g == 0) return;
        const g = self.recall_scores_pending_meta_g;
        self.recall_scores_pending_meta_g = 0;

        const elig = photon.ops.eligibleRecallBlockCount(g, meta_size, self.effective_swa_window);
        self.last_eligible_blocks = elig;
        if (elig == 0) {
            self.pending_recall_count = 0;
            self.resident_recall_count = 0;
            self.recall_kv_dirty = false;
            if (self.recall_kv) |*rkv| rkv.len = 0;
            return;
        }
        const scores_all = try self.recall_scores_readback.?.asSliceConst(f32);
        const n_sel = photon.ops.selectTopKRecallBlocks(
            scores_all[0..g],
            elig,
            k_blk,
            &self.pending_recall_blocks,
        );
        self.pending_recall_count = n_sel;
        self.recall_kv_dirty = (n_sel > 0);
        self.router_refresh_events += 1;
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
        var n_sel = self.pending_recall_count;
        if (n_sel == 0) {
            rkv.len = 0;
            self.resident_recall_count = 0;
            return;
        }

        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        const r_1 = cfg.prefix_lens[0];
        const d_0_dec = cfg.d0Dec();

        // Incremental Recall-Slot Dedup Cache: identify which pending blocks are already
        // resident in `recall_kv` slots `0..resident_recall_count-1`, preserve exact
        // ascending slot order (0.0 ULP bit-identical softmax vs full re-materialization),
        // and run `dec[0]` (`H=16` halo + `16` target) ONLY on newly selected block IDs!
        const can_reuse = self.recall_dedup_enabled and
            self.resident_recall_count > 0 and
            rkv.len == self.resident_recall_count * meta_size;

        // Under `.demote_to_bg_summary`, check residency BEFORE materialization and BEFORE the caller
        // builds the disjoint background frontier so evicted blocks stay covered strictly once in
        // `bg_summary_kv` with ZERO stateless-halo 64-layer replays!
        const demote_misses = self.shouldDemoteCompressedKvMisses();
        var prefetched_ckv_slots: [photon.MAX_SPARSE_RECALL_K]?u32 = @splat(null);
        if (demote_misses) {
            var exact_fast_match = can_reuse and n_sel == self.resident_recall_count;
            if (exact_fast_match) {
                for (0..n_sel) |si| {
                    if (self.pending_recall_blocks[si] != self.resident_recall_blocks[si]) {
                        exact_fast_match = false;
                        break;
                    }
                }
            }
            if (!exact_fast_match) {
                var kept_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                var n_kept: usize = 0;
                const cur_blk = self.swa_tokens_written / @max(meta_size, 1);
                for (0..n_sel) |pi| {
                    const blk = self.pending_recall_blocks[pi];
                    var already_in_rkv = false;
                    if (can_reuse) {
                        for (0..self.resident_recall_count) |old_slot| {
                            if (self.resident_recall_blocks[old_slot] == blk) {
                                already_in_rkv = true;
                                break;
                            }
                        }
                    }
                    if (already_in_rkv) {
                        kept_blocks[n_kept] = blk;
                        prefetched_ckv_slots[n_kept] = null;
                        n_kept += 1;
                    } else {
                        var one_cand = [_]u32{blk};
                        var one_res: [1]u32 = undefined;
                        var one_slot: [1]u32 = undefined;
                        const fres = filterResidentForBgDemotion(
                            &one_cand,
                            if (self.p5_cache_dir) |*dir| dir else null,
                            if (self.compressed_kv_index) |*idx| idx else null,
                            cur_blk,
                            &one_res,
                            &one_slot,
                            null,
                            &self.gpu_stats,
                        );
                        if (fres.resident_count == 1) {
                            kept_blocks[n_kept] = one_res[0];
                            prefetched_ckv_slots[n_kept] = one_slot[0];
                            n_kept += 1;
                        }
                    }
                }
                @memcpy(self.pending_recall_blocks[0..n_kept], kept_blocks[0..n_kept]);
                self.pending_recall_count = n_kept;
                n_sel = n_kept;
                if (n_sel == 0) {
                    rkv.len = 0;
                    self.resident_recall_count = 0;
                    return;
                }
            }
        }
        const total_rows = n_sel * meta_size;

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

            if (moved_count * meta_size <= self.decode_layout.max_decode_seq) {
                for (0..cfg.decLayersAt(0)) |li| {
                    if (!rkv.hasLayer(li)) continue;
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
            } else {
                var move_ops: [2 * photon.MAX_SPARSE_RECALL_K]RecallSlotMoveOp = undefined;
                const n_ops = planRecallSlotMoves(reuse_src_slot[0..n_sel], &move_ops);
                for (0..cfg.decLayersAt(0)) |li| {
                    if (!rkv.hasLayer(li)) continue;
                    const rkv_bufs = try rkv.layerBuffers(li);
                    for (move_ops[0..n_ops]) |op| {
                        const k_src = switch (op.src) {
                            .slot => |s| BufferSlice.at(rkv_bufs.k_cache.buffer, rkv_bufs.k_cache.offset + @as(u64, s) * blk_bytes),
                            .scratch => scratch.k,
                        };
                        const v_src = switch (op.src) {
                            .slot => |s| BufferSlice.at(rkv_bufs.v_cache.buffer, rkv_bufs.v_cache.offset + @as(u64, s) * blk_bytes),
                            .scratch => scratch.v,
                        };
                        const k_dst = switch (op.dst) {
                            .slot => |d| BufferSlice.at(rkv_bufs.k_cache.buffer, rkv_bufs.k_cache.offset + @as(u64, d) * blk_bytes),
                            .scratch => scratch.k,
                        };
                        const v_dst = switch (op.dst) {
                            .slot => |d| BufferSlice.at(rkv_bufs.v_cache.buffer, rkv_bufs.v_cache.offset + @as(u64, d) * blk_bytes),
                            .scratch => scratch.v,
                        };
                        try encodeCopyFloats(self.kernels, enc, k_src, k_dst, meta_size, kv_dim);
                        try encodeCopyFloats(self.kernels, enc, v_src, v_dst, meta_size, kv_dim);
                        enc.memoryBarrier();
                    }
                }
            }
        }

        // Step B: Materialize ONLY newly selected (non-resident) block IDs according to `recall_repr_mode`.
        if (new_count > 0) {
            const repr_mode = self.config.recall_repr_mode;
            if (repr_mode == .exact_kv_oracle and self.oracle_exact_k != null) {
                // Diagnostic Mode C/D: Copy exact stored candidate post-RoPE K & V directly from `oracle_exact_k`!
                const okv = &self.oracle_exact_k.?;
                const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                for (0..cfg.decLayersAt(0)) |li| {
                    if (!rkv.hasLayer(li) or !okv.hasLayer(li)) continue;
                    const src_bufs = try okv.layerBuffers(li);
                    const dst_bufs = try rkv.layerBuffers(li);
                    for (0..n_sel) |dst_slot| {
                        if (reuse_src_slot[dst_slot] != null) continue;
                        const blk: usize = self.pending_recall_blocks[dst_slot];
                        if ((blk + 1) * meta_size > okv.capacity) continue;
                        const src_off = @as(u64, @intCast(blk)) * blk_bytes;
                        const dst_off = @as(u64, @intCast(dst_slot)) * blk_bytes;
                        try encodeCopyFloats(
                            self.kernels,
                            enc,
                            BufferSlice.at(src_bufs.k_cache.buffer, src_bufs.k_cache.offset + src_off),
                            BufferSlice.at(dst_bufs.k_cache.buffer, dst_bufs.k_cache.offset + dst_off),
                            meta_size,
                            kv_dim,
                        );
                        try encodeCopyFloats(
                            self.kernels,
                            enc,
                            BufferSlice.at(src_bufs.v_cache.buffer, src_bufs.v_cache.offset + src_off),
                            BufferSlice.at(dst_bufs.v_cache.buffer, dst_bufs.v_cache.offset + dst_off),
                            meta_size,
                            kv_dim,
                        );
                    }
                    enc.memoryBarrier();
                }
            } else {
                // Partition newly selected blocks into compressed-INT8 cache hits vs stateless-halo fallback misses.
                var fallback_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                var fallback_dst_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                var n_fallback: usize = 0;

                if (repr_mode == .compressed_kv_int8 and self.compressed_kv_i8 != null and (self.p5_cache_dir != null or self.compressed_kv_index != null)) {
                    const src_slots = try self.compressed_kv_src_slots.?.asSliceMut(u32);
                    const dst_slots_i8 = try self.compressed_kv_dst_slots.?.asSliceMut(u32);
                    var n_hits: usize = 0;
                    const cur_blk = self.swa_tokens_written / @max(meta_size, 1);
                    const cur_step_u64: u64 = @intCast(self.swa_tokens_written);
                    for (0..n_sel) |dst_slot| {
                        if (reuse_src_slot[dst_slot] != null) continue;
                        const blk = self.pending_recall_blocks[dst_slot];
                        const hit_slot_opt: ?u32 = if (demote_misses) blk_d: {
                            if (prefetched_ckv_slots[dst_slot]) |pslot| {
                                if (self.p5_cache_dir) |*dir| {
                                    _ = dir.recordCausalSalience(cur_step_u64, blk, 1.0, false) catch {};
                                }
                                break :blk_d pslot;
                            }
                            break :blk_d null;
                        } else if (self.p5_cache_dir) |*dir| blk_l: {
                            const lres = dir.recordLookup(blk, cur_blk, true);
                            if (lres.hit and lres.slot != null) {
                                _ = dir.recordCausalSalience(cur_step_u64, blk, 1.0, false) catch {};
                                break :blk_l lres.slot.?;
                            }
                            break :blk_l null;
                        } else self.compressed_kv_index.?.lookupSlot(blk);

                        if (hit_slot_opt) |cslot| {
                            src_slots[n_hits] = cslot;
                            dst_slots_i8[n_hits] = @intCast(dst_slot);
                            n_hits += 1;
                            self.gpu_stats.compressed_kv_hits += 1;
                        } else if (!demote_misses) {
                            fallback_blocks[n_fallback] = blk;
                            fallback_dst_slots[n_fallback] = @intCast(dst_slot);
                            n_fallback += 1;
                            self.gpu_stats.compressed_kv_misses += 1;
                            self.gpu_stats.compressed_kv_fallback_blocks += 1;
                            if (self.p5_cache_dir != null and self.p5_pending_salience_count < photon.MAX_SPARSE_RECALL_K) {
                                self.p5_pending_salience_blocks[self.p5_pending_salience_count] = blk;
                                self.p5_pending_salience_rkv_slots[self.p5_pending_salience_count] = @intCast(dst_slot);
                                self.p5_pending_salience_count += 1;
                            }
                        }
                    }
                    if (n_hits > 0) {
                        const ckv = &self.compressed_kv_i8.?;
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (!rkv.hasLayer(li) or !ckv.hasLayer(li)) continue;
                            const ckv_bufs = try ckv.layerBuffers(li);
                            const rkv_bufs = try rkv.layerBuffers(li);
                            try self.kernels.encodeDequantizeKvBlocksI8ToF32(
                                enc,
                                ckv_bufs.k_cache,
                                ckv_bufs.v_cache,
                                ckv_bufs.k_scales.?,
                                ckv_bufs.v_scales.?,
                                BufferSlice.whole(&self.compressed_kv_src_slots.?),
                                BufferSlice.whole(&self.compressed_kv_dst_slots.?),
                                rkv_bufs.k_cache,
                                rkv_bufs.v_cache,
                                n_hits,
                                meta_size,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else if (!demote_misses) {
                    for (0..n_sel) |dst_slot| {
                        if (reuse_src_slot[dst_slot] != null) continue;
                        fallback_blocks[n_fallback] = self.pending_recall_blocks[dst_slot];
                        fallback_dst_slots[n_fallback] = @intCast(dst_slot);
                        n_fallback += 1;
                        if (repr_mode == .compressed_kv_int8) {
                            self.gpu_stats.compressed_kv_misses += 1;
                            self.gpu_stats.compressed_kv_fallback_blocks += 1;
                        }
                    }
                }

                if (n_fallback > 0) {
                    const tok_dst = try self.recall_tok_buf.?.asSliceMut(u32);
                    const rope_dst = try self.recall_rope_buf.?.asSliceMut(u32);
                    const dst_slot_arr = try self.recall_dst_slot_buf.?.asSliceMut(u32);
                    const halo_blks: usize = @max(@as(usize, self.config.recall_halo_blocks), 1);
                    const batch_rows_needed: usize = n_fallback * 2 * meta_size;

                    if (halo_blks == 1 and batch_rows_needed <= self.decode_layout.recall_max_rows) {
                        // Fast batched Phase III path (`H = B = 16`, 100% bit-identical to canonical).
                        var has_new_blk0 = false;
                        var blk0_dst_slot: usize = 0;
                        var new_halo_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                        var new_halo_dst_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                        var n_new_halo: usize = 0;

                        for (0..n_fallback) |fi| {
                            const blk = fallback_blocks[fi];
                            const dst_slot = fallback_dst_slots[fi];
                            if (blk == 0) {
                                has_new_blk0 = true;
                                blk0_dst_slot = dst_slot;
                            } else {
                                new_halo_blocks[n_new_halo] = blk;
                                new_halo_dst_slots[n_new_halo] = dst_slot;
                                n_new_halo += 1;
                            }
                        }

                        var tok_cursor: usize = 0;
                        var rope_cursor: usize = 0;

                        if (has_new_blk0) {
                            @memcpy(tok_dst[0..meta_size], self.history_tokens.items[0..meta_size]);
                            rope_dst[0] = @intCast(r_1);
                            const emb0 = BufferSlice.at(&self.decode_arena, self.decode_layout.recall_emb);
                            try self.encodeDecEmbedLookup(
                                enc,
                                BufferSlice.whole(&self.recall_tok_buf.?),
                                emb0,
                                meta_size,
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
                            self.gpu_stats.recall_replayed_tokens += @intCast(meta_size);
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
                            try self.encodeDecEmbedLookup(
                                enc,
                                BufferSlice.at(&self.recall_tok_buf.?, @as(u64, @intCast(tok_cursor)) * @sizeOf(u32)),
                                emb_h,
                                n_new_halo * span_len,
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
                            self.gpu_stats.recall_replayed_tokens += @intCast(n_new_halo * span_len);
                        }
                    } else {
                        // Phase IV (P4-G3): Configurable extended causal halo (`H = halo_blks * B`, e.g. 32..256),
                        // using non-overlapping slices of `recall_tok_buf` and `recall_rope_buf` so multiple blocks
                        // encoded in one CommandBuffer have zero host-write race!
                        var tok_off: usize = 0;
                        for (0..n_fallback) |fi| {
                            const m: usize = fallback_blocks[fi];
                            const dst_slot: usize = fallback_dst_slots[fi];
                            const avail_h = @min(m, halo_blks);
                            const span_len = (avail_h + 1) * meta_size;
                            const src_start = (m - avail_h) * meta_size;
                            @memcpy(tok_dst[tok_off .. tok_off + span_len], self.history_tokens.items[src_start .. src_start + span_len]);
                            rope_dst[fi] = @intCast(src_start + r_1);
                            const emb_b = BufferSlice.at(&self.decode_arena, self.decode_layout.recall_emb);
                            try self.encodeDecEmbedLookup(
                                enc,
                                BufferSlice.at(&self.recall_tok_buf.?, @as(u64, @intCast(tok_off)) * @sizeOf(u32)),
                                emb_b,
                                span_len,
                            );
                            enc.memoryBarrier();
                            try encodeMaterializeRecallBlocksTail(
                                self.decodeLinearContext(),
                                enc,
                                cfg,
                                self.weights.decoder(0),
                                self.decode_layout.tf,
                                &self.decode_arena,
                                emb_b,
                                BufferSlice.at(&self.recall_rope_buf.?, @as(u64, @intCast(fi)) * @sizeOf(u32)),
                                1,
                                span_len,
                                meta_size,
                                dst_slot * meta_size,
                                rkv,
                            );
                            self.gpu_stats.recall_replayed_tokens += @intCast(span_len);
                            tok_off += span_len;
                        }
                    }
                }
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

    fn encodeFlushPendingDec0Prefix(
        self: *MetalSession,
        enc: *ComputeEncoder,
    ) RuntimeError!void {
        if (!self.dec0_prefix_pending) return;
        const cfg = &self.weights.config;
        const r_1 = cfg.prefix_lens[0];
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);
        try encodeTransformerStackAtPosWithRope(
            self.decodeLinearContext(),
            enc,
            cfg,
            self.weights.decoder(0),
            self.decode_layout.tf,
            &self.decode_arena,
            &self.dec_kv[0],
            null,
            self.activeConvSlice(0),
            local_out_slice,
            r_1,
            self.dec0_prefix_chunk_idx * cfg.chunk_sizes[0],
            cfg.dec_nope_mask[0],
            .{},
        );
        self.counters.decoder_local_steps[0] += @intCast(r_1);
        self.dec0_prefix_pending = false;
    }

    /// P3-G4: Exact deferred `M = r_1 + 1` fused prefix + decode-token pass through `dec[0]`.
    /// Rows `0 .. r_1 - 1` compute the chunk's coarse prefix `conv_out` (stateless GDN, populating
    /// `dec_kv[0]` at full-attention layers), while row `r_1` simultaneously computes the next
    /// decode token (stateful `swa_gdn`, attending to `dec_kv[0]` + `recall_kv` + `swa_kv`).
    /// Every HINT8-PC weight matrix in `dec[0]` is read ONCE across all `r_1 + 1` rows via
    /// `gemv_hint8_pc_prerotated_*_small_m_f32`, eliminating the redundant chunk-boundary weight sweep.
    fn encodeStepSwaDec0DeferredPrefixFused(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_emb: BufferSlice,
        out: BufferSlice,
        score_query_elig: usize,
        disable_recall_and_bg: bool,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const swa_window: usize = self.effective_swa_window;
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        const bm: usize = r_1 + 1;
        const d = cfg.d_model;
        const ff = cfg.d_ff;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = if (cfg.has_attn_output_gate) 2 * q_dim else q_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const hk = cfg.linear_num_key_heads;
        const hv = cfg.linear_num_value_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;

        const p = self.swa_tokens_written;
        const skv = &self.swa_kv;
        const dense_exact_mode = !disable_recall_and_bg and
            self.isDenseExactDecode() and
            self.oracle_exact_k != null;
        if (!disable_recall_and_bg and !dense_exact_mode and self.recall_kv_dirty) {
            try self.encodeEnsureRecallKvMaterialized(enc);
        }
        const recall_len: usize = if (dense_exact_mode)
            (if (p > swa_window) @min(p - swa_window, self.oracle_exact_k.?.len) else 0)
        else if (!disable_recall_and_bg)
            (if (self.recall_kv) |*rkv| rkv.len else 0)
        else
            0;
        const lin = self.decodeLinearContext();
        const ik = lin.int8 orelse return error.LibraryLoadFailed;
        const x_rot = lin.hint8_x_rot orelse return error.LibraryLoadFailed;
        const stack = self.weights.decoder(0);
        if (self.swa_gdn.gdn_layer_count > 0) {
            try self.swa_gdn.encodeZeroIfNeeded(self.kernels, enc);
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
        const gdn_qkv = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_qkv);
        const gdn_qkv_conv = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_qkv_conv);
        const gdn_z = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_z);
        const gdn_a = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_a);
        const gdn_b = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_b);
        const gdn_out = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_out);
        const tmp_conv = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_tmp_conv);
        const tmp_ssm = BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_tmp_ssm);

        // Assemble [conv_out (r_1 rows); tok_emb (1 row)] into `local_in`
        const batch_in = BufferSlice.at(&self.decode_arena, self.decode_layout.local_in);
        try encodeCopyFloats(self.kernels, enc, self.activeConvSlice(0), batch_in, r_1, d);
        try encodeCopyFloats(self.kernels, enc, tok_emb, sliceRowOffset(batch_in, r_1, d), 1, d);
        enc.memoryBarrier();

        const dec0_layers = stack.layers.len;
        const min_router_layer = self.minRouterLayerIdx();

        var step_ckv_slot_slice: ?BufferSlice = null;
        if (!disable_recall_and_bg) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            if (meta_stride > 0 and skv.capacity >= meta_stride and ((p + 1) % meta_stride == 0)) {
                if (self.p5_cache_dir != null or self.p5RouterActive()) {
                    self.p5_decode_pending_blk_commit = p / meta_stride;
                }
                if (self.p5_cache_dir == null) {
                    step_ckv_slot_slice = try self.stageCompressedKvSingleBlockWrite(p / meta_stride);
                }
            }
        }
        if (!disable_recall_and_bg and self.p5RouterActive()) {
            self.p5_decode_pending_step = @intCast(p);
        }

        if (score_query_elig > 0 and self.router_block_scores != null) {
            const rbs = try self.router_block_scores.?.asSliceMut(f32);
            @memset(rbs[0..score_query_elig], 0.0);
        }

        var bg_count_step: usize = 0;
        var bg_unrefined_step: u64 = 0;
        var bg_use_indexed_step = false;
        if (!disable_recall_and_bg and !dense_exact_mode and self.config.one_softmax_bg_mode != .none and self.bg_summary_kv != null and self.bg_log_w_buf != null and self.bg_blocks_written > 0) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            const elig_raw = photon.ops.eligibleRecallBlockCount(p / meta_stride, meta_stride, swa_window);
            const bg_cnt = @min(elig_raw, self.bg_blocks_written);
            if (bg_cnt > 0) {
                const lw_slice = try self.bg_log_w_buf.?.asSliceMut(f32);
                if (self.config.one_softmax_bg_mode.isHierarchical() and self.bg_frontier_ids != null) {
                    const node_ids = try self.bg_frontier_ids.?.asSliceMut(u32);
                    const refined: []const u32 = if (recall_len > 0) self.resident_recall_blocks[0..self.resident_recall_count] else &.{};
                    const rscores: ?[]const f32 = if (self.router_block_scores) |*rb| try rb.asSliceConst(f32) else null;
                    const fsum = if (self.p5RouterActive())
                        try self.buildP5ExtremaDecodeBgFrontier(@intCast(p), bg_cnt, refined, node_ids, lw_slice)
                    else
                        try buildDisjointBgFrontierChecked(
                            self.config.one_softmax_bg_mode,
                            bg_cnt,
                            refined,
                            rscores,
                            @intCast(self.config.bg_adaptive_top_m),
                            self.bg_tree_l1_base,
                            self.bg_tree_l2_base,
                            meta_stride,
                            self.config.bg_log_w_bias,
                            node_ids,
                            lw_slice,
                        );
                    if (fsum.frontier_len > 0) {
                        bg_count_step = fsum.frontier_len;
                        bg_unrefined_step = @intCast(fsum.frontier_len);
                        bg_use_indexed_step = true;
                    }
                } else {
                    const log_b: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(meta_stride))))) + self.config.bg_log_w_bias;
                    for (0..bg_cnt) |bi| lw_slice[bi] = log_b;
                    if (recall_len > 0) {
                        for (self.resident_recall_blocks[0..self.resident_recall_count]) |rb| {
                            if (rb < bg_cnt) lw_slice[rb] = -1.0e30;
                        }
                    }
                    var unrefined: u64 = 0;
                    for (0..bg_cnt) |bi| {
                        if (lw_slice[bi] > -1.0e19) unrefined += 1;
                    }
                    if (unrefined > 0) {
                        bg_count_step = bg_cnt;
                        bg_unrefined_step = unrefined;
                    }
                }
            }
        }

        for (0..dec0_layers) |layer_idx| {
            const lw = stack.layerWeights(layer_idx);
            const layer_in = if (layer_idx == 0)
                batch_in
            else if (layer_idx % 2 == 1)
                h_a
            else
                h_b;
            const layer_out = if (layer_idx % 2 == 0) h_a else h_b;

            if (lw.layer_kind == .linear_attention) {
                const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
                const gdn_w = lw.gdn orelse return error.InvalidInputShape;
                const st = try self.swa_gdn.layerState(layer_idx);

                // 1. Batched M = r_1 + 1 RMSNorm+FWHT + 4 input projections (ONE weight sweep!)
                try ik.encodeRmsNormRotateHint8B256(enc, layer_in, lw.attn_norm, x_rot, bm, d, cfg.norm_eps, gdn_w.in_proj_qkv.hint8_pc.seed);
                enc.memoryBarrier();
                try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_qkv.hint8_pc.weights, gdn_w.in_proj_qkv.hint8_pc.scales, null, gdn_qkv, bm, conv_dim, d);
                try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_z.hint8_pc.weights, gdn_w.in_proj_z.hint8_pc.scales, null, gdn_z, bm, val_dim, d);
                try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_a.hint8_pc.weights, gdn_w.in_proj_a.hint8_pc.scales, null, gdn_a, bm, hv, d);
                try ik.encodeGemvHint8PcPreRotated(enc, x_rot, gdn_w.in_proj_b.hint8_pc.weights, gdn_w.in_proj_b.hint8_pc.scales, null, gdn_b, bm, hv, d);
                // Zero stateless scratch states in parallel with projections!
                try encodeZeroFloats(self.kernels, enc, tmp_conv, conv_dim * ck);
                try encodeZeroFloats(self.kernels, enc, tmp_ssm, hv * d_k * d_v);
                if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 4;
                enc.memoryBarrier();

                // 2. Conv1d: prefix rows 0..r_1-1 (stateless) + token row r_1 (stateful) in parallel!
                if (r_1 == 1) {
                    try gdn_lib.encodeGdnConvStep(enc, gdn_qkv, gdn_w.conv1d_weight, tmp_conv, gdn_qkv_conv, conv_dim, ck);
                } else {
                    try gdn_lib.encodeGdnConvPrefill(enc, gdn_qkv, gdn_w.conv1d_weight, tmp_conv, gdn_qkv_conv, r_1, conv_dim, ck);
                }
                try gdn_lib.encodeGdnConvStep(
                    enc,
                    sliceRowOffset(gdn_qkv, r_1, conv_dim),
                    gdn_w.conv1d_weight,
                    st.conv_state,
                    sliceRowOffset(gdn_qkv_conv, r_1, conv_dim),
                    conv_dim,
                    ck,
                );
                enc.memoryBarrier();

                // 3. GDN recurrence: prefix rows 0..r_1-1 (stateless) + token row r_1 (stateful) in parallel!
                if (r_1 == 1) {
                    try gdn_lib.encodeGdnStep(enc, gdn_qkv_conv, gdn_z, gdn_a, gdn_b, gdn_w.a_log, gdn_w.dt_bias, gdn_w.norm_weight, tmp_ssm, gdn_out, hk, hv, d_k, d_v, cfg.norm_eps);
                } else {
                    try gdn_lib.encodeGdnPrefill(enc, gdn_qkv_conv, gdn_z, gdn_a, gdn_b, gdn_w.a_log, gdn_w.dt_bias, gdn_w.norm_weight, tmp_ssm, gdn_out, r_1, hk, hv, d_k, d_v, cfg.norm_eps, false);
                }
                try gdn_lib.encodeGdnStep(
                    enc,
                    sliceRowOffset(gdn_qkv_conv, r_1, conv_dim),
                    sliceRowOffset(gdn_z, r_1, val_dim),
                    sliceRowOffset(gdn_a, r_1, hv),
                    sliceRowOffset(gdn_b, r_1, hv),
                    gdn_w.a_log,
                    gdn_w.dt_bias,
                    gdn_w.norm_weight,
                    st.ssm_state,
                    sliceRowOffset(gdn_out, r_1, val_dim),
                    hk,
                    hv,
                    d_k,
                    d_v,
                    cfg.norm_eps,
                );
                enc.memoryBarrier();

                // 4. Batched M = r_1 + 1 out_proj + residual + FFN RMSNorm + SwiGLU + w_down + residual (ONE weight sweep!)
                try ik.encodeRotateHint8B256(enc, gdn_out, x_rot, bm, val_dim, gdn_w.out_proj.hint8_pc.seed);
                enc.memoryBarrier();
                try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, gdn_w.out_proj.hint8_pc.weights, gdn_w.out_proj.hint8_pc.scales, null, layer_in, scratch.mid, bm, d, val_dim);
                enc.memoryBarrier();
                try ik.encodeRmsNormRotateHint8B256(enc, scratch.mid, lw.ffn_norm, x_rot, bm, d, cfg.norm_eps, lw.w_gate.hint8_pc.seed);
                enc.memoryBarrier();
                try ik.encodeGemvHint8PcPreRotatedSwiGlu(enc, x_rot, lw.w_gate.hint8_pc.weights, lw.w_gate.hint8_pc.scales, lw.w_up.hint8_pc.weights, lw.w_up.hint8_pc.scales, scratch.ffn_gate, bm, ff, d);
                enc.memoryBarrier();
                try ik.encodeRotateHint8B256(enc, scratch.ffn_gate, x_rot, bm, ff, lw.w_down.hint8_pc.seed);
                enc.memoryBarrier();
                try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, lw.w_down.hint8_pc.weights, lw.w_down.hint8_pc.scales, null, scratch.mid, layer_out, bm, d, ff);
                if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
                enc.memoryBarrier();
                if (!disable_recall_and_bg) {
                    if (self.state_probe) |probe| {
                        if (probe.buf) |*pbuf| {
                            if (probe.slotForLayer(layer_idx)) |sl| {
                                try encodeCopyFloats(self.kernels, enc, sliceRowOffset(layer_in, r_1, d), BufferSlice.at(pbuf, sl.hidden_in_off), 1, d);
                                try encodeCopyFloats(self.kernels, enc, sliceRowOffset(gdn_a, r_1, hv), BufferSlice.at(pbuf, sl.gdn_a_off), 1, hv);
                                try encodeCopyFloats(self.kernels, enc, sliceRowOffset(gdn_b, r_1, hv), BufferSlice.at(pbuf, sl.gdn_b_off), 1, hv);
                                try encodeCopyFloats(self.kernels, enc, sliceRowOffset(gdn_z, r_1, val_dim), BufferSlice.at(pbuf, sl.gdn_z_off), 1, val_dim);
                                try encodeCopyFloats(self.kernels, enc, sliceRowOffset(gdn_out, r_1, val_dim), BufferSlice.at(pbuf, sl.gdn_out_off), 1, val_dim);
                                try encodeCopyFloats(self.kernels, enc, sliceRowOffset(layer_out, r_1, d), BufferSlice.at(pbuf, sl.layer_out_off), 1, d);
                                enc.memoryBarrier();
                                probe.captured_step_pos = p;
                                probe.has_capture = true;
                            }
                        }
                    }
                }
                continue;
            }

            // Full-attention layer:
            const use_rope = cfg.decLayerUsesRope(0, layer_idx);
            const rope_stride: f32 = if (use_rope) 1.0 else 0.0;
            const pref_bufs = try self.dec_kv[0].layerBuffers(layer_idx);
            const ring_bufs = try skv.layerBuffers(layer_idx);
            const recall_bufs: ?KvCacheBuffers = if (recall_len > 0)
                (if (dense_exact_mode)
                    try self.oracle_exact_k.?.layerBuffers(layer_idx)
                else
                    try self.recall_kv.?.layerBuffers(layer_idx))
            else
                null;

            // 1. Batched M = r_1 + 1 RMSNorm+FWHT + Q/K/V (ONE weight sweep!)
            const q_dst = if (cfg.has_attn_output_gate) q_gate_slice.? else scratch.q;
            try ik.encodeRmsNormRotateHint8B256(enc, layer_in, lw.attn_norm, x_rot, bm, d, cfg.norm_eps, lw.w_q.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotated(enc, x_rot, lw.w_q.hint8_pc.weights, lw.w_q.hint8_pc.scales, lw.q_bias, q_dst, bm, q_proj_out, d);
            try ik.encodeGemvHint8PcPreRotated(enc, x_rot, lw.w_k.hint8_pc.weights, lw.w_k.hint8_pc.scales, lw.k_bias, scratch.k, bm, kv_dim, d);
            try ik.encodeGemvHint8PcPreRotated(enc, x_rot, lw.w_v.hint8_pc.weights, lw.w_v.hint8_pc.scales, lw.v_bias, scratch.v, bm, kv_dim, d);
            if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
            enc.memoryBarrier();

            if (cfg.has_attn_output_gate) {
                const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeSplitQGate(enc, q_gate_slice.?, scratch.q, attn_gate_slice.?, bm, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }
            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try self.kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, bm * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try self.kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, bm * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }

            // 2. RoPE + KV append for prefix (0..r_1-1 -> dec_kv[0]) AND token (r_1 -> swa_kv) in parallel!
            const q_tok = sliceRowOffset(scratch.q, r_1, q_dim);
            const k_tok = sliceRowOffset(scratch.k, r_1, kv_dim);
            const v_tok = sliceRowOffset(scratch.v, r_1, kv_dim);
            const ctx_tok = sliceRowOffset(scratch.attn_ctx, r_1, q_dim);

            try self.kernels.encodeRopeQkKvAppendPartial(
                enc,
                scratch.q,
                scratch.k,
                scratch.v,
                pref_bufs.k_cache,
                pref_bufs.v_cache,
                r_1,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rotaryDim(),
                self.dec0_prefix_chunk_idx * c_1,
                0,
                pref_bufs.max_seq,
                cfg.rope_theta,
                rope_stride,
            );
            try self.kernels.encodeRopeQkSwaRingAppendPartial(
                enc,
                q_tok,
                k_tok,
                v_tok,
                ring_bufs.k_cache,
                ring_bufs.v_cache,
                1,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rotaryDim(),
                p + r_1,
                p,
                skv.capacity,
                cfg.rope_theta,
                rope_stride,
            );
            enc.memoryBarrier();

            // 3. SDPA: prefix rows 0..r_1-1 (self-attn over dec_kv[0]) + token row r_1 (SWA+Recall+Bg reading dec_kv[0])!
            try self.kernels.encodeCausalSdpa(
                enc,
                scratch.q,
                pref_bufs.k_cache,
                pref_bufs.v_cache,
                scratch.attn_ctx,
                r_1,
                r_1,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
            );
            if (bg_count_step > 0) {
                const bg_kv = try self.bg_summary_kv.?.layerBuffers(layer_idx);
                const rkv_k = if (recall_bufs != null) recall_bufs.?.k_cache else ring_bufs.k_cache;
                const rkv_v = if (recall_bufs != null) recall_bufs.?.v_cache else ring_bufs.v_cache;
                if (bg_use_indexed_step) {
                    try self.kernels.encodeCausalSdpaSwaRecallBgIndexed(
                        enc,
                        q_tok,
                        pref_bufs.k_cache,
                        pref_bufs.v_cache,
                        rkv_k,
                        rkv_v,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        bg_kv.k_cache,
                        bg_kv.v_cache,
                        BufferSlice.whole(&self.bg_log_w_buf.?),
                        BufferSlice.whole(&self.bg_frontier_ids.?),
                        ctx_tok,
                        1,
                        r_1,
                        recall_len,
                        bg_count_step,
                        c_1,
                        swa_window,
                        p,
                        skv.capacity,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                } else {
                    try self.kernels.encodeCausalSdpaSwaRecallBg(
                        enc,
                        q_tok,
                        pref_bufs.k_cache,
                        pref_bufs.v_cache,
                        rkv_k,
                        rkv_v,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        bg_kv.k_cache,
                        bg_kv.v_cache,
                        BufferSlice.whole(&self.bg_log_w_buf.?),
                        ctx_tok,
                        1,
                        r_1,
                        recall_len,
                        bg_count_step,
                        c_1,
                        swa_window,
                        p,
                        skv.capacity,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                }
                self.gpu_stats.one_softmax_bg_dispatches += 1;
                self.gpu_stats.one_softmax_bg_chunks_attended += bg_unrefined_step;
            } else if (recall_bufs) |rkv| {
                try self.kernels.encodeCausalSdpaSwaRecall(
                    enc,
                    q_tok,
                    pref_bufs.k_cache,
                    pref_bufs.v_cache,
                    rkv.k_cache,
                    rkv.v_cache,
                    ring_bufs.k_cache,
                    ring_bufs.v_cache,
                    ctx_tok,
                    1,
                    r_1,
                    recall_len,
                    c_1,
                    swa_window,
                    p,
                    skv.capacity,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            } else {
                try self.kernels.encodeCausalSdpaSwa(
                    enc,
                    q_tok,
                    pref_bufs.k_cache,
                    pref_bufs.v_cache,
                    ring_bufs.k_cache,
                    ring_bufs.v_cache,
                    ctx_tok,
                    1,
                    r_1,
                    c_1,
                    swa_window,
                    p,
                    skv.capacity,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            }
            enc.memoryBarrier();

            if (!disable_recall_and_bg) {
                if (self.g1_step_probe) |g1p| {
                    if (g1p.buf) |*gbuf| {
                        if (g1p.slotForLayer(layer_idx)) |sl| {
                            try encodeCopyFloats(self.kernels, enc, q_tok, BufferSlice.at(gbuf, sl.q_off), 1, q_dim);
                            try encodeCopyFloats(self.kernels, enc, pref_bufs.k_cache, BufferSlice.at(gbuf, sl.k_pref_off), r_1, kv_dim);
                            try encodeCopyFloats(self.kernels, enc, pref_bufs.v_cache, BufferSlice.at(gbuf, sl.v_pref_off), r_1, kv_dim);
                            try encodeCopyFloats(self.kernels, enc, ctx_tok, BufferSlice.at(gbuf, sl.attn_ctx_off), 1, q_dim);
                            enc.memoryBarrier();
                            const meta_s = self.cum_strides[cfg.num_levels];
                            const elig_s = if (meta_s > 0) @min(photon.ops.eligibleRecallBlockCount(p / meta_s, meta_s, swa_window), self.bg_blocks_written) else 0;
                            g1p.captured_step_pos = p;
                            g1p.captured_is_prefill = false;
                            g1p.captured_is_dense = dense_exact_mode;
                            g1p.captured_hist_boundary = elig_s * meta_s;
                            g1p.captured_elig_blocks = elig_s;
                            const n_res = if (recall_len > 0 and !dense_exact_mode) self.resident_recall_count else 0;
                            if (n_res > 0) {
                                @memcpy(g1p.captured_layer_selected_blocks[sl.slot_idx][0..n_res], self.resident_recall_blocks[0..n_res]);
                            }
                            g1p.captured_layer_selected_counts[sl.slot_idx] = n_res;
                            g1p.captured_layer_bg_counts[sl.slot_idx] = bg_count_step;
                            g1p.has_capture = true;
                        }
                    }
                }
            }

            // 4. Batched M = r_1 + 1 attn_output_gate + w_o + residual + FFN RMSNorm + SwiGLU + w_down + residual (ONE weight sweep!)
            if (cfg.has_attn_output_gate) {
                const gdn_lib = lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeAttnOutputGate(enc, scratch.attn_ctx, attn_gate_slice.?, bm * q_dim);
                enc.memoryBarrier();
            }
            try ik.encodeRotateHint8B256(enc, scratch.attn_ctx, x_rot, bm, q_dim, lw.w_o.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, lw.w_o.hint8_pc.weights, lw.w_o.hint8_pc.scales, null, layer_in, scratch.mid, bm, d, q_dim);
            enc.memoryBarrier();
            try ik.encodeRmsNormRotateHint8B256(enc, scratch.mid, lw.ffn_norm, x_rot, bm, d, cfg.norm_eps, lw.w_gate.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotatedSwiGlu(enc, x_rot, lw.w_gate.hint8_pc.weights, lw.w_gate.hint8_pc.scales, lw.w_up.hint8_pc.weights, lw.w_up.hint8_pc.scales, scratch.ffn_gate, bm, ff, d);
            enc.memoryBarrier();
            try ik.encodeRotateHint8B256(enc, scratch.ffn_gate, x_rot, bm, ff, lw.w_down.hint8_pc.seed);
            enc.memoryBarrier();
            try ik.encodeGemvHint8PcPreRotatedAddResidual(enc, x_rot, lw.w_down.hint8_pc.weights, lw.w_down.hint8_pc.scales, null, scratch.mid, layer_out, bm, d, ff);
            if (lin.gpu_stats) |gs| gs.int8_matvec_dispatches += 3;
            enc.memoryBarrier();
            if (!disable_recall_and_bg) {
                if (self.state_probe) |probe| {
                    if (probe.buf) |*pbuf| {
                        if (probe.slotForLayer(layer_idx)) |sl| {
                            try encodeCopyFloats(self.kernels, enc, sliceRowOffset(layer_in, r_1, d), BufferSlice.at(pbuf, sl.hidden_in_off), 1, d);
                            try encodeCopyFloats(self.kernels, enc, ctx_tok, BufferSlice.at(pbuf, sl.attn_ctx_off), 1, q_dim);
                            try encodeCopyFloats(self.kernels, enc, sliceRowOffset(layer_out, r_1, d), BufferSlice.at(pbuf, sl.layer_out_off), 1, d);
                            enc.memoryBarrier();
                            probe.captured_step_pos = p;
                            probe.has_capture = true;
                        }
                    }
                }
            }

            // 5. Query-aware router scoring, P5-G3 query/block staging, oracle K capture, and block summary for token row r_1
            if ((!disable_recall_and_bg or score_query_elig > 0) and self.p5RouterActive() and self.p5_q_readback != null) {
                const ord = self.p5FullLayerOrdinal(layer_idx);
                const q_dst_off = @as(u64, @intCast(ord * q_dim)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, enc, q_tok, BufferSlice.at(&self.p5_q_readback.?, q_dst_off), 1, q_dim);
                const meta_stride = self.cum_strides[cfg.num_levels];
                if (!disable_recall_and_bg and meta_stride > 0 and ((p + 1) % meta_stride == 0) and self.p5_blk_readback_k != null and self.p5_blk_readback_v != null) {
                    const blk_id = p / meta_stride;
                    const dst_off = @as(u64, @intCast(ord * self.p5_blk_readback_cap * meta_stride * kv_dim)) * @sizeOf(f32);
                    try self.kernels.encodeKvRingUnpackHalo(
                        enc,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        BufferSlice.at(&self.p5_blk_readback_k.?, dst_off),
                        BufferSlice.at(&self.p5_blk_readback_v.?, dst_off),
                        meta_stride,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        blk_id * meta_stride,
                        skv.capacity,
                    );
                }
            }
            if (score_query_elig > 0 and layer_idx >= min_router_layer and self.router_raw_scores != null and self.router_block_scores != null and self.bg_summary_kv != null) {
                const mode = self.config.sparse_router_mode;
                const mode_code = routerScoreModeCode(mode);
                const bg_bufs = try self.bg_summary_kv.?.layerBuffers(layer_idx);
                const k_a_slice = switch (mode) {
                    .candidate_exact_mass_oracle => (try self.oracle_exact_k.?.layerBuffers(layer_idx)).k_cache,
                    .quest_minmax, .quest_hybrid => (try self.bg_k_minmax.?.layerBuffers(layer_idx)).k_cache,
                    else => bg_bufs.k_cache,
                };
                const k_b_slice = switch (mode) {
                    .quest_minmax, .quest_hybrid => (try self.bg_k_minmax.?.layerBuffers(layer_idx)).v_cache,
                    else => k_a_slice,
                };
                const lw_score: f32 = if (mode == .candidate_exact_mass_oracle) 1.0 else -1.0;
                try self.kernels.encodeScoreBlocksQueryAware(
                    enc,
                    q_tok,
                    k_a_slice,
                    k_b_slice,
                    BufferSlice.whole(&self.router_raw_scores.?),
                    BufferSlice.whole(&self.router_block_scores.?),
                    score_query_elig,
                    self.cum_strides[cfg.num_levels],
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    mode_code,
                    self.config.router_hybrid_alpha,
                    self.config.router_inv_temp,
                    lw_score,
                    true,
                );
            }
            if (!disable_recall_and_bg and self.oracle_exact_k != null and p < self.oracle_exact_k.?.capacity) {
                const ok_bufs = try self.oracle_exact_k.?.layerBuffers(layer_idx);
                const src_ring_off = @as(u64, @intCast((p % skv.capacity) * kv_dim)) * @sizeOf(f32);
                const dst_off = @as(u64, @intCast(p * kv_dim)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, enc, BufferSlice.at(ring_bufs.k_cache.buffer, ring_bufs.k_cache.offset + src_ring_off), BufferSlice.at(ok_bufs.k_cache.buffer, ok_bufs.k_cache.offset + dst_off), 1, kv_dim);
                try encodeCopyFloats(self.kernels, enc, BufferSlice.at(ring_bufs.v_cache.buffer, ring_bufs.v_cache.offset + src_ring_off), BufferSlice.at(ok_bufs.v_cache.buffer, ok_bufs.v_cache.offset + dst_off), 1, kv_dim);
            }
            if (!disable_recall_and_bg and self.bg_summary_kv != null) {
                const meta_stride = self.cum_strides[cfg.num_levels];
                if (meta_stride > 0 and ((p + 1) % meta_stride == 0)) {
                    const blk_id = p / meta_stride;
                    const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else self.bg_summary_kv.?.capacity;
                    if (blk_id < l0_cap) {
                        const bg_bufs = try self.bg_summary_kv.?.layerBuffers(layer_idx);
                        if (self.bg_k_minmax) |*mm| {
                            const mm_bufs = try mm.layerBuffers(layer_idx);
                            try self.kernels.encodeSummarizeKvBlocksMinMax(enc, ring_bufs.k_cache, ring_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, mm_bufs.k_cache, mm_bufs.v_cache, blk_id * meta_stride, blk_id, 1, meta_stride, skv.capacity, cfg.n_kv_heads, cfg.head_dim);
                        } else {
                            try self.kernels.encodeSummarizeKvBlocks(enc, ring_bufs.k_cache, ring_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, blk_id * meta_stride, blk_id, 1, meta_stride, skv.capacity, cfg.n_kv_heads, cfg.head_dim);
                        }
                        enc.memoryBarrier();
                        if (self.bg_tree_l1_base > 0 and ((blk_id + 1) % BG_TREE_FANOUT == 0)) {
                            const l1_id = blk_id / BG_TREE_FANOUT;
                            try self.kernels.encodeSummarizeKvBlocks(enc, bg_bufs.k_cache, bg_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, l1_id * BG_TREE_FANOUT, self.bg_tree_l1_base + l1_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                            enc.memoryBarrier();
                            if (self.bg_tree_l2_base > 0 and ((l1_id + 1) % BG_TREE_FANOUT == 0)) {
                                const l2_id = l1_id / BG_TREE_FANOUT;
                                try self.kernels.encodeSummarizeKvBlocks(enc, bg_bufs.k_cache, bg_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, self.bg_tree_l1_base + l2_id * BG_TREE_FANOUT, self.bg_tree_l2_base + l2_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                enc.memoryBarrier();
                                if (self.bg_tree_l3_base > 0 and ((l2_id + 1) % BG_TREE_FANOUT == 0)) {
                                    const l3_id = l2_id / BG_TREE_FANOUT;
                                    try self.kernels.encodeSummarizeKvBlocks(enc, bg_bufs.k_cache, bg_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, self.bg_tree_l2_base + l3_id * BG_TREE_FANOUT, self.bg_tree_l3_base + l3_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                    enc.memoryBarrier();
                                }
                            }
                        }
                    }
                }
            }
            if (step_ckv_slot_slice) |slot_slice| {
                const meta_stride = self.cum_strides[cfg.num_levels];
                const blk_id = p / meta_stride;
                const ckv = &self.compressed_kv_i8.?;
                const ckv_bufs = try ckv.layerBuffers(layer_idx);
                try self.kernels.encodeQuantizeKvBlocksI8Checked(
                    enc,
                    ring_bufs.k_cache,
                    ring_bufs.v_cache,
                    slot_slice,
                    ckv_bufs.k_cache,
                    ckv_bufs.v_cache,
                    ckv_bufs.k_scales.?,
                    ckv_bufs.v_scales.?,
                    blk_id * meta_stride,
                    1,
                    meta_stride,
                    skv.capacity,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    self.compressed_kv_index.?.slot_cap,
                );
                enc.memoryBarrier();
            }
        }

        if (!disable_recall_and_bg and self.bg_summary_kv != null) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            if (meta_stride > 0 and ((p + 1) % meta_stride == 0)) {
                const blk_id = p / meta_stride;
                const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else self.bg_summary_kv.?.capacity;
                if (blk_id < l0_cap) {
                    self.bg_blocks_written = @max(self.bg_blocks_written, blk_id + 1);
                    self.bg_summary_kv.?.len = self.bg_blocks_written;
                    if (self.bg_k_minmax) |*mm| mm.len = self.bg_blocks_written;
                }
            }
        }
        if (!disable_recall_and_bg and self.oracle_exact_k != null) {
            self.oracle_exact_k.?.len = @min(p + 1, self.oracle_exact_k.?.capacity);
        }

        self.dec_kv[0].len = r_1;
        self.dec0_prefix_pending = false;
        self.counters.decoder_local_steps[0] += @intCast(r_1);

        const last_h = if (dec0_layers % 2 == 1) h_a else h_b;
        try self.kernels.encodeRmsNorm(enc, sliceRowOffset(last_h, r_1, d), stack.finalNorm(), out, 1, d, cfg.norm_eps);
        enc.memoryBarrier();
    }

    fn encodeStepSwaDec0TokensBatch(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_embs: BufferSlice,
        m: usize,
        out: BufferSlice,
    ) RuntimeError!void {
        return self.encodeStepSwaDec0TokensBatchEx(enc, tok_embs, m, out, 0, false);
    }

    fn encodeStepSwaDec0TokensBatchEx(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_embs: BufferSlice,
        m: usize,
        out: BufferSlice,
        score_query_elig: usize,
        disable_recall_and_bg: bool,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const swa_window: usize = self.effective_swa_window;
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        if (self.dec0_prefix_pending) {
            const bm = r_1 + 1;
            const lin_chk = self.decodeLinearContext();
            const q_dim = cfg.n_heads * cfg.head_dim;
            const val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else cfg.d_model;
            const can_fuse = m == 1 and !self.p6_perlayer_decode_active and !self.p6_probe_q_only and self.dec_kv[0].precision == .f32 and
                self.weights.decoder(0).has_hint8 and
                lin_chk.canFusedHint8PcM(bm, cfg.d_model) and
                lin_chk.canFusedHint8PcM(bm, cfg.d_ff) and
                lin_chk.canFusedHint8PcM(bm, q_dim) and
                lin_chk.canFusedHint8PcM(bm, val_dim);
            if (can_fuse) {
                return self.encodeStepSwaDec0DeferredPrefixFused(enc, tok_embs, out, score_query_elig, disable_recall_and_bg);
            }
            try self.encodeFlushPendingDec0Prefix(enc);
        }
        std.debug.assert(swa_window > 0 and m >= 1 and self.dec_kv[0].len == r_1);

        const p = self.swa_tokens_written;
        const skv = &self.swa_kv;
        const dense_exact_mode = !disable_recall_and_bg and
            self.isDenseExactDecode() and
            self.oracle_exact_k != null;
        if (!disable_recall_and_bg and !dense_exact_mode and self.recall_kv_dirty) {
            try self.encodeEnsureRecallKvMaterialized(enc);
        }
        const recall_len: usize = if (dense_exact_mode)
            (if (p > swa_window) @min(p - swa_window, self.oracle_exact_k.?.len) else 0)
        else if (!disable_recall_and_bg)
            (if (self.recall_kv) |*rkv| rkv.len else 0)
        else
            0;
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
            try self.swa_gdn.encodeZeroIfNeeded(self.kernels, enc);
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
        const min_router_layer = self.minRouterLayerIdx();

        if (score_query_elig > 0 and self.router_block_scores != null) {
            const rbs = try self.router_block_scores.?.asSliceMut(f32);
            @memset(rbs[0..score_query_elig], 0.0);
        }

        var step_ckv_slot_slice: ?BufferSlice = null;
        if (!disable_recall_and_bg and m == 1) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            if (meta_stride > 0 and skv.capacity >= meta_stride and ((p + 1) % meta_stride == 0)) {
                if (self.p5_cache_dir != null or self.p5RouterActive()) {
                    self.p5_decode_pending_blk_commit = p / meta_stride;
                }
                if (self.p5_cache_dir == null) {
                    step_ckv_slot_slice = try self.stageCompressedKvSingleBlockWrite(p / meta_stride);
                }
            }
        }
        if (!disable_recall_and_bg and m == 1 and self.p5RouterActive()) {
            self.p5_decode_pending_step = @intCast(p);
        }

        // P2-G6 / P3-G3 / P4-G4: Populate flat or disjoint hierarchical background frontier once per decode step.
        var bg_count_step: usize = 0;
        var bg_unrefined_step: u64 = 0;
        var bg_use_indexed_step = false;
        if (!disable_recall_and_bg and !dense_exact_mode and self.config.one_softmax_bg_mode != .none and m == 1 and self.bg_summary_kv != null and self.bg_log_w_buf != null and self.bg_blocks_written > 0) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            const elig_raw = photon.ops.eligibleRecallBlockCount(p / meta_stride, meta_stride, swa_window);
            const bg_cnt = @min(elig_raw, self.bg_blocks_written);
            if (bg_cnt > 0) {
                const lw_slice = try self.bg_log_w_buf.?.asSliceMut(f32);
                if (self.config.one_softmax_bg_mode.isHierarchical() and self.bg_frontier_ids != null) {
                    const node_ids = try self.bg_frontier_ids.?.asSliceMut(u32);
                    const refined: []const u32 = if (recall_len > 0) self.resident_recall_blocks[0..self.resident_recall_count] else &.{};
                    const rscores: ?[]const f32 = if (self.router_block_scores) |*rb| try rb.asSliceConst(f32) else null;
                    const fsum = if (self.p5RouterActive())
                        try self.buildP5ExtremaDecodeBgFrontier(@intCast(p), bg_cnt, refined, node_ids, lw_slice)
                    else
                        try buildDisjointBgFrontierChecked(
                            self.config.one_softmax_bg_mode,
                            bg_cnt,
                            refined,
                            rscores,
                            @intCast(self.config.bg_adaptive_top_m),
                            self.bg_tree_l1_base,
                            self.bg_tree_l2_base,
                            meta_stride,
                            self.config.bg_log_w_bias,
                            node_ids,
                            lw_slice,
                        );
                    if (fsum.frontier_len > 0) {
                        bg_count_step = fsum.frontier_len;
                        bg_unrefined_step = @intCast(fsum.frontier_len);
                        bg_use_indexed_step = true;
                    }
                } else {
                    const log_b: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(meta_stride))))) + self.config.bg_log_w_bias;
                    for (0..bg_cnt) |bi| lw_slice[bi] = log_b;
                    if (recall_len > 0) {
                        for (self.resident_recall_blocks[0..self.resident_recall_count]) |rb| {
                            if (rb < bg_cnt) lw_slice[rb] = -1.0e30;
                        }
                    }
                    var unrefined: u64 = 0;
                    for (0..bg_cnt) |bi| {
                        if (lw_slice[bi] > -1.0e19) unrefined += 1;
                    }
                    if (unrefined > 0) {
                        bg_count_step = bg_cnt;
                        bg_unrefined_step = unrefined;
                    }
                }
            }
        }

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
                if (!disable_recall_and_bg and m == 1) {
                    if (self.state_probe) |probe| {
                        if (probe.buf) |*pbuf| {
                            if (probe.slotForLayer(layer_idx)) |sl| {
                                try encodeCopyFloats(self.kernels, enc, layer_in, BufferSlice.at(pbuf, sl.hidden_in_off), 1, cfg.d_model);
                                try encodeCopyFloats(self.kernels, enc, BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_a), BufferSlice.at(pbuf, sl.gdn_a_off), 1, cfg.linear_num_value_heads);
                                try encodeCopyFloats(self.kernels, enc, BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_b), BufferSlice.at(pbuf, sl.gdn_b_off), 1, cfg.linear_num_value_heads);
                                try encodeCopyFloats(self.kernels, enc, BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_z), BufferSlice.at(pbuf, sl.gdn_z_off), 1, cfg.gdnValueDim());
                                try encodeCopyFloats(self.kernels, enc, BufferSlice.at(&self.decode_arena, self.decode_layout.tf.gdn_out), BufferSlice.at(pbuf, sl.gdn_out_off), 1, cfg.gdnValueDim());
                                try encodeCopyFloats(self.kernels, enc, layer_out, BufferSlice.at(pbuf, sl.layer_out_off), 1, cfg.d_model);
                                enc.memoryBarrier();
                                probe.captured_step_pos = p;
                                probe.has_capture = true;
                            }
                        }
                    }
                }
                continue;
            }

            var layer_cfg_i = layer_cfg;
            layer_cfg_i.use_rope = cfg.decLayerUsesRope(0, layer_idx);
            const pref_bufs = try self.dec_kv[0].layerBuffers(layer_idx);
            const ring_bufs = try skv.layerBuffers(layer_idx);
            var recall_len_layer = recall_len;
            var recall_bufs: ?KvCacheBuffers = if (recall_len > 0)
                (if (dense_exact_mode)
                    try self.oracle_exact_k.?.layerBuffers(layer_idx)
                else
                    try self.recall_kv.?.layerBuffers(layer_idx))
            else
                null;
            var bg_ctx_opt: ?MetalBgSummaryCtx = null;
            var bg_count_layer = bg_count_step;
            if (self.p6_perlayer_decode_active and !disable_recall_and_bg and m == 1 and !dense_exact_mode and self.oracle_exact_k != null and self.recall_kv != null) {
                const ord_pl = self.p5FullLayerOrdinal(layer_idx);
                if (ord_pl < MAX_STATE_PROBE_LAYERS) {
                    const meta_pl = self.cum_strides[cfg.num_levels];
                    const n_pl = self.p6_perlayer_decode_counts[ord_pl];
                    recall_len_layer = n_pl * meta_pl;
                    if (n_pl > 0) {
                        const okv = &self.oracle_exact_k.?;
                        const rkv = &self.recall_kv.?;
                        const ok_bufs = try okv.layerBuffers(layer_idx);
                        const rkv_bufs = try rkv.layerBuffers(layer_idx);
                        const kv_dim_pl = cfg.n_kv_heads * cfg.head_dim;
                        const blk_bytes = @as(u64, @intCast(meta_pl * kv_dim_pl)) * @sizeOf(f32);
                        for (0..n_pl) |dst_slot| {
                            const blk: usize = self.p6_perlayer_decode_blocks[ord_pl][dst_slot];
                            if ((blk + 1) * meta_pl > okv.capacity) continue;
                            const src_off = @as(u64, @intCast(blk)) * blk_bytes;
                            const dst_off = @as(u64, @intCast(dst_slot)) * blk_bytes;
                            try encodeCopyFloats(self.kernels, enc, BufferSlice.at(ok_bufs.k_cache.buffer, ok_bufs.k_cache.offset + src_off), BufferSlice.at(rkv_bufs.k_cache.buffer, rkv_bufs.k_cache.offset + dst_off), meta_pl, kv_dim_pl);
                            try encodeCopyFloats(self.kernels, enc, BufferSlice.at(ok_bufs.v_cache.buffer, ok_bufs.v_cache.offset + src_off), BufferSlice.at(rkv_bufs.v_cache.buffer, rkv_bufs.v_cache.offset + dst_off), meta_pl, kv_dim_pl);
                        }
                        enc.memoryBarrier();
                        recall_bufs = rkv_bufs;
                    } else {
                        recall_bufs = null;
                    }
                    bg_count_layer = self.p6_perlayer_decode_bg_counts[ord_pl];
                    if (bg_count_layer > 0 and self.bg_summary_kv != null and self.p5_layer_bg_log_w != null and self.p5_layer_bg_node_ids != null) {
                        const b_stride = self.p5_layer_bg_stride;
                        bg_ctx_opt = .{
                            .bg_kv = try self.bg_summary_kv.?.layerBuffers(layer_idx),
                            .bg_log_w = BufferSlice.at(&self.p5_layer_bg_log_w.?, @as(u64, @intCast(ord_pl * b_stride)) * @sizeOf(f32)),
                            .bg_node_ids = BufferSlice.at(&self.p5_layer_bg_node_ids.?, @as(u64, @intCast(ord_pl * b_stride)) * @sizeOf(u32)),
                            .bg_count = bg_count_layer,
                        };
                        self.gpu_stats.one_softmax_bg_dispatches += 1;
                        self.gpu_stats.one_softmax_bg_chunks_attended += @intCast(bg_count_layer);
                    }
                }
            } else if (bg_count_step > 0) {
                bg_ctx_opt = .{
                    .bg_kv = try self.bg_summary_kv.?.layerBuffers(layer_idx),
                    .bg_log_w = BufferSlice.whole(&self.bg_log_w_buf.?),
                    .bg_node_ids = if (bg_use_indexed_step) BufferSlice.whole(&self.bg_frontier_ids.?) else null,
                    .bg_count = bg_count_step,
                };
                self.gpu_stats.one_softmax_bg_dispatches += 1;
                self.gpu_stats.one_softmax_bg_chunks_attended += bg_unrefined_step;
            }
            const g1_slot_opt: ?*const MetalG1StepProbe.SlotLayout = if (!disable_recall_and_bg and m == 1)
                (if (self.g1_step_probe) |g1p| (if (g1p.buf != null) g1p.slotForLayer(layer_idx) else null) else null)
            else
                null;
            const g1_ctx_dst: ?BufferSlice = if (g1_slot_opt) |sl|
                BufferSlice.at(&self.g1_step_probe.?.buf.?, sl.attn_ctx_off)
            else
                null;
            if (stack.precision == .f32 and !stack.has_hint8 and !cfg.has_attn_output_gate and bg_ctx_opt == null) {
                try self.kernels.encodeTransformerLayerSwaRecallBatch(
                    enc,
                    layer_cfg_i,
                    stack.layerBuffers(layer_idx),
                    scratch,
                    pref_bufs,
                    recall_bufs,
                    recall_len_layer,
                    ring_bufs,
                    layer_in,
                    layer_out,
                    m,
                    r_1,
                    c_1,
                    swa_window,
                    p,
                );
                if (g1_ctx_dst) |dst| {
                    try encodeCopyFloats(self.kernels, enc, scratch.attn_ctx, dst, 1, cfg.n_heads * cfg.head_dim);
                    enc.memoryBarrier();
                }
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
                    recall_len_layer,
                    ring_bufs,
                    bg_ctx_opt,
                    layer_in,
                    layer_out,
                    m,
                    r_1,
                    c_1,
                    swa_window,
                    p,
                    g1_ctx_dst,
                );
            }
            if (self.p6_probe_q_only and m == 1) {
                if (self.g1_step_probe) |g1p| {
                    if (g1p.buf) |*gbuf| {
                        if (g1p.slotForLayer(layer_idx)) |sl| {
                            try encodeCopyFloats(self.kernels, enc, scratch.q, BufferSlice.at(gbuf, sl.q_off), 1, cfg.n_heads * cfg.head_dim);
                            enc.memoryBarrier();
                        }
                    }
                }
            }
            if (g1_slot_opt) |sl| {
                const g1p = self.g1_step_probe.?;
                const gbuf = &g1p.buf.?;
                const kv_dim_g1 = cfg.n_kv_heads * cfg.head_dim;
                try encodeCopyFloats(self.kernels, enc, scratch.q, BufferSlice.at(gbuf, sl.q_off), 1, cfg.n_heads * cfg.head_dim);
                try encodeCopyFloats(self.kernels, enc, pref_bufs.k_cache, BufferSlice.at(gbuf, sl.k_pref_off), r_1, kv_dim_g1);
                try encodeCopyFloats(self.kernels, enc, pref_bufs.v_cache, BufferSlice.at(gbuf, sl.v_pref_off), r_1, kv_dim_g1);
                enc.memoryBarrier();
                const meta_s = self.cum_strides[cfg.num_levels];
                const elig_s = if (meta_s > 0) @min(photon.ops.eligibleRecallBlockCount(p / meta_s, meta_s, swa_window), self.bg_blocks_written) else 0;
                g1p.captured_step_pos = p;
                g1p.captured_is_prefill = false;
                g1p.captured_is_dense = dense_exact_mode;
                g1p.captured_hist_boundary = elig_s * meta_s;
                g1p.captured_elig_blocks = elig_s;
                if (self.p6_perlayer_decode_active and sl.slot_idx < MAX_STATE_PROBE_LAYERS) {
                    const n_pl = self.p6_perlayer_decode_counts[sl.slot_idx];
                    if (n_pl > 0) {
                        @memcpy(g1p.captured_layer_selected_blocks[sl.slot_idx][0..n_pl], self.p6_perlayer_decode_blocks[sl.slot_idx][0..n_pl]);
                    }
                    g1p.captured_layer_selected_counts[sl.slot_idx] = n_pl;
                    g1p.captured_layer_bg_counts[sl.slot_idx] = bg_count_layer;
                } else {
                    const n_res = if (recall_len_layer > 0 and !dense_exact_mode) self.resident_recall_count else 0;
                    if (n_res > 0) {
                        @memcpy(g1p.captured_layer_selected_blocks[sl.slot_idx][0..n_res], self.resident_recall_blocks[0..n_res]);
                    }
                    g1p.captured_layer_selected_counts[sl.slot_idx] = n_res;
                    g1p.captured_layer_bg_counts[sl.slot_idx] = bg_count_layer;
                }
                g1p.has_capture = true;
            }
            if (!disable_recall_and_bg and m == 1) {
                if (self.state_probe) |probe| {
                    if (probe.buf) |*pbuf| {
                        if (probe.slotForLayer(layer_idx)) |sl| {
                            try encodeCopyFloats(self.kernels, enc, layer_in, BufferSlice.at(pbuf, sl.hidden_in_off), 1, cfg.d_model);
                            try encodeCopyFloats(self.kernels, enc, scratch.attn_ctx, BufferSlice.at(pbuf, sl.attn_ctx_off), 1, cfg.n_heads * cfg.head_dim);
                            try encodeCopyFloats(self.kernels, enc, layer_out, BufferSlice.at(pbuf, sl.layer_out_off), 1, cfg.d_model);
                            enc.memoryBarrier();
                            probe.captured_step_pos = p;
                            probe.has_capture = true;
                        }
                    }
                }
            }
            // P3-G2 / P5-G3: Query-aware candidate-space block scoring & P5-G3 query/block staging using live post-RoPE `scratch.q`.
            if ((!disable_recall_and_bg or score_query_elig > 0) and m == 1 and self.p5RouterActive() and self.p5_q_readback != null) {
                const q_dim_s = cfg.n_heads * cfg.head_dim;
                const kv_dim_s = cfg.n_kv_heads * cfg.head_dim;
                const ord = self.p5FullLayerOrdinal(layer_idx);
                const q_dst_off = @as(u64, @intCast(ord * q_dim_s)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, enc, scratch.q, BufferSlice.at(&self.p5_q_readback.?, q_dst_off), 1, q_dim_s);
                const meta_stride = self.cum_strides[cfg.num_levels];
                if (!disable_recall_and_bg and meta_stride > 0 and ((p + 1) % meta_stride == 0) and self.p5_blk_readback_k != null and self.p5_blk_readback_v != null) {
                    const blk_id = p / meta_stride;
                    const dst_off = @as(u64, @intCast(ord * self.p5_blk_readback_cap * meta_stride * kv_dim_s)) * @sizeOf(f32);
                    try self.kernels.encodeKvRingUnpackHalo(
                        enc,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        BufferSlice.at(&self.p5_blk_readback_k.?, dst_off),
                        BufferSlice.at(&self.p5_blk_readback_v.?, dst_off),
                        meta_stride,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        blk_id * meta_stride,
                        skv.capacity,
                    );
                }
            }
            if (score_query_elig > 0 and m == 1 and layer_idx >= min_router_layer and self.router_raw_scores != null and self.router_block_scores != null and self.bg_summary_kv != null) {
                const mode = self.config.sparse_router_mode;
                const mode_code = routerScoreModeCode(mode);
                const bg_bufs = try self.bg_summary_kv.?.layerBuffers(layer_idx);
                const k_a_slice = switch (mode) {
                    .candidate_exact_mass_oracle => (try self.oracle_exact_k.?.layerBuffers(layer_idx)).k_cache,
                    .quest_minmax, .quest_hybrid => (try self.bg_k_minmax.?.layerBuffers(layer_idx)).k_cache,
                    else => bg_bufs.k_cache,
                };
                const k_b_slice = switch (mode) {
                    .quest_minmax, .quest_hybrid => (try self.bg_k_minmax.?.layerBuffers(layer_idx)).v_cache,
                    else => k_a_slice,
                };
                // Concentration-weighted `p^2` (`layer_weight = -1.0`) amplifies sharp retrieval heads
                // over diffuse/sink heads for causal routers while keeping exact linear mass (`+1.0`) for the oracle.
                const lw_score: f32 = if (mode == .candidate_exact_mass_oracle) 1.0 else -1.0;
                try self.kernels.encodeScoreBlocksQueryAware(
                    enc,
                    scratch.q,
                    k_a_slice,
                    k_b_slice,
                    BufferSlice.whole(&self.router_raw_scores.?),
                    BufferSlice.whole(&self.router_block_scores.?),
                    score_query_elig,
                    self.cum_strides[cfg.num_levels],
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    mode_code,
                    self.config.router_hybrid_alpha,
                    self.config.router_inv_temp,
                    lw_score,
                    true,
                );
            }

            // P3-G1 / P4-G3: Record exact post-RoPE candidate `k` AND `v` from `ring_bufs` into `oracle_exact_k` during diagnostic oracle runs.
            if (!disable_recall_and_bg and m == 1 and self.oracle_exact_k != null) {
                if (p < self.oracle_exact_k.?.capacity) {
                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const ok_bufs = try self.oracle_exact_k.?.layerBuffers(layer_idx);
                    const src_ring_off = @as(u64, @intCast((p % skv.capacity) * kv_dim)) * @sizeOf(f32);
                    const dst_off = @as(u64, @intCast(p * kv_dim)) * @sizeOf(f32);
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        BufferSlice.at(ring_bufs.k_cache.buffer, ring_bufs.k_cache.offset + src_ring_off),
                        BufferSlice.at(ok_bufs.k_cache.buffer, ok_bufs.k_cache.offset + dst_off),
                        1,
                        kv_dim,
                    );
                    try encodeCopyFloats(
                        self.kernels,
                        enc,
                        BufferSlice.at(ring_bufs.v_cache.buffer, ring_bufs.v_cache.offset + src_ring_off),
                        BufferSlice.at(ok_bufs.v_cache.buffer, ok_bufs.v_cache.offset + dst_off),
                        1,
                        kv_dim,
                    );
                }
            }

            // P2-G6 / P3-G2 / P4-G4: Whenever token `p` completes a meta-block of size `B = meta_stride`,
            // summarize all `B` post-RoPE KV slots directly from `swa_kv` ring BEFORE eviction!
            if (!disable_recall_and_bg and m == 1 and self.bg_summary_kv != null) {
                const meta_stride = self.cum_strides[cfg.num_levels];
                if (meta_stride > 0 and ((p + 1) % meta_stride == 0)) {
                    const blk_id = p / meta_stride;
                    const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else self.bg_summary_kv.?.capacity;
                    if (blk_id < l0_cap) {
                        const bg_bufs = try self.bg_summary_kv.?.layerBuffers(layer_idx);
                        if (self.bg_k_minmax) |*mm| {
                            const mm_bufs = try mm.layerBuffers(layer_idx);
                            try self.kernels.encodeSummarizeKvBlocksMinMax(
                                enc,
                                ring_bufs.k_cache,
                                ring_bufs.v_cache,
                                bg_bufs.k_cache,
                                bg_bufs.v_cache,
                                mm_bufs.k_cache,
                                mm_bufs.v_cache,
                                blk_id * meta_stride,
                                blk_id,
                                1,
                                meta_stride,
                                skv.capacity,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                            );
                        } else {
                            try self.kernels.encodeSummarizeKvBlocks(
                                enc,
                                ring_bufs.k_cache,
                                ring_bufs.v_cache,
                                bg_bufs.k_cache,
                                bg_bufs.v_cache,
                                blk_id * meta_stride,
                                blk_id,
                                1,
                                meta_stride,
                                skv.capacity,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                            );
                        }
                        enc.memoryBarrier();
                        if (self.bg_tree_l1_base > 0 and ((blk_id + 1) % BG_TREE_FANOUT == 0)) {
                            const l1_id = blk_id / BG_TREE_FANOUT;
                            try self.kernels.encodeSummarizeKvBlocks(enc, bg_bufs.k_cache, bg_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, l1_id * BG_TREE_FANOUT, self.bg_tree_l1_base + l1_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                            enc.memoryBarrier();
                            if (self.bg_tree_l2_base > 0 and ((l1_id + 1) % BG_TREE_FANOUT == 0)) {
                                const l2_id = l1_id / BG_TREE_FANOUT;
                                try self.kernels.encodeSummarizeKvBlocks(enc, bg_bufs.k_cache, bg_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, self.bg_tree_l1_base + l2_id * BG_TREE_FANOUT, self.bg_tree_l2_base + l2_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                enc.memoryBarrier();
                                if (self.bg_tree_l3_base > 0 and ((l2_id + 1) % BG_TREE_FANOUT == 0)) {
                                    const l3_id = l2_id / BG_TREE_FANOUT;
                                    try self.kernels.encodeSummarizeKvBlocks(enc, bg_bufs.k_cache, bg_bufs.v_cache, bg_bufs.k_cache, bg_bufs.v_cache, self.bg_tree_l2_base + l3_id * BG_TREE_FANOUT, self.bg_tree_l3_base + l3_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                    enc.memoryBarrier();
                                }
                            }
                        }
                    }
                }
            }
            if (step_ckv_slot_slice) |slot_slice| {
                const meta_stride = self.cum_strides[cfg.num_levels];
                const blk_id = p / meta_stride;
                const ckv = &self.compressed_kv_i8.?;
                const ckv_bufs = try ckv.layerBuffers(layer_idx);
                try self.kernels.encodeQuantizeKvBlocksI8Checked(
                    enc,
                    ring_bufs.k_cache,
                    ring_bufs.v_cache,
                    slot_slice,
                    ckv_bufs.k_cache,
                    ckv_bufs.v_cache,
                    ckv_bufs.k_scales.?,
                    ckv_bufs.v_scales.?,
                    blk_id * meta_stride,
                    1,
                    meta_stride,
                    skv.capacity,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    self.compressed_kv_index.?.slot_cap,
                );
                enc.memoryBarrier();
            }
        }
        if (!disable_recall_and_bg and m == 1 and self.bg_summary_kv != null) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            if (meta_stride > 0 and ((p + 1) % meta_stride == 0)) {
                const blk_id = p / meta_stride;
                const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else self.bg_summary_kv.?.capacity;
                if (blk_id < l0_cap) {
                    self.bg_blocks_written = @max(self.bg_blocks_written, blk_id + 1);
                    self.bg_summary_kv.?.len = self.bg_blocks_written;
                    if (self.bg_k_minmax) |*mm| mm.len = self.bg_blocks_written;
                }
            }
        }
        if (!disable_recall_and_bg and m == 1 and self.oracle_exact_k != null) {
            self.oracle_exact_k.?.len = @min(p + 1, self.oracle_exact_k.?.capacity);
        }

        const last_h = if (dec0_layers % 2 == 1) h_a else h_b;
        try self.kernels.encodeRmsNorm(enc, last_h, stack.finalNorm(), out, m, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
    }

    fn encodeStepSwaDec0TokenEx(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_emb: BufferSlice,
        out: BufferSlice,
        score_query_elig: usize,
        disable_recall_and_bg: bool,
    ) RuntimeError!void {
        const swa_window: usize = self.effective_swa_window;
        const p = self.swa_tokens_written;
        const skv = &self.swa_kv;
        try self.encodeStepSwaDec0TokensBatchEx(enc, tok_emb, 1, out, score_query_elig, disable_recall_and_bg);
        self.swa_tokens_written = p + 1;
        skv.len = @min(self.swa_tokens_written, swa_window + 1);
        self.counters.decoder_local_steps[0] += 1;
    }

    fn encodeStepSwaDec0Token(
        self: *MetalSession,
        enc: *ComputeEncoder,
        tok_emb: BufferSlice,
        out: BufferSlice,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        var score_elig: usize = 0;
        if (self.effective_sparse_recall_k > 0 and !self.isDenseExactDecode() and isQueryAwareRouter(self.config.sparse_router_mode) and self.bg_blocks_written > 0) {
            const meta_stride = self.cum_strides[cfg.num_levels];
            const elig_raw = photon.ops.eligibleRecallBlockCount(self.swa_tokens_written / meta_stride, meta_stride, self.effective_swa_window);
            const elig = @min(elig_raw, self.bg_blocks_written);
            const interval: usize = @max(@as(usize, self.config.router_refresh_interval), 1);
            if (elig > 0 and (self.resident_recall_count == 0 or (self.swa_tokens_written % interval == 0))) {
                score_elig = elig;
                self.router_scores_pending_elig = elig;
            }
        }
        try self.encodeStepSwaDec0TokenEx(enc, tok_emb, out, score_elig, false);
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

    /// Top-down converter + local decoder cascade for levels `start_lvl .. 1` ONLY (stops before `dec[0]`),
    /// leaving `activeRecSlice(0)` holding the next level-1 conditioning vector without mutating `dec_kv[0]` or `lm_head`.
    fn encodeCascadeTopDownAboveDec0(
        self: *MetalSession,
        enc: *ComputeEncoder,
        start_lvl: usize,
    ) RuntimeError!void {
        const cfg = &self.weights.config;
        const d_model = cfg.d_model;
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);
        const lin = self.decodeLinearContext();

        var lvl_rev: usize = start_lvl + 1;
        while (lvl_rev > 1) {
            lvl_rev -= 1;
            const lvl = lvl_rev;
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);

            if (self.dec_kv[lvl].len > 0) {
                self.counters.dec_kv_resets[lvl] += 1;
            }
            self.dec_kv[lvl].reset();
            self.dec_gdn[lvl].reset();

            const conv = self.weights.converter(lvl);
            const conv_out = self.activeConvSlice(lvl);
            try lin.encodeConverter(enc, self.activeRecSlice(lvl), conv, conv_out, 1, d_model, r_l, d_dec);
            enc.memoryBarrier();
            self.counters.converter_invocations[lvl] += 1;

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
            try encodeCopyFloats(self.kernels, enc, BufferSlice.at(&self.decode_arena, last_vec_off), self.activeRecSlice(lvl - 1), 1, d_dec);
        }
    }

    /// Initializes `activeRecSlice(0)` (and `dec_kv[1..L-1]`/`dec_gdn[1..L-1]`) from `startLatent`
    /// at token position 0 for incremental P5-G2 chunked prefill.
    fn initCausalHierStartState(self: *MetalSession) RuntimeError!void {
        const cfg = &self.weights.config;
        const top_lvl = cfg.num_levels - 1;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try encodeCopyFloats(self.kernels, &enc, self.weights.startLatent(), self.activeRecSlice(top_lvl), 1, cfg.d_model);
            if (top_lvl >= 1) {
                try self.encodeCascadeTopDownAboveDec0(&enc, top_lvl);
            }
            enc.end();
        }
        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_init_start");
        self.recordCommandTiming(sample, true, 1);
    }

    /// Bottom-up encoder rollover + top-down `dec[L-1..1]` refresh ONLY (never touches `dec[0]` or `lm_head`).
    /// Used by `ingestCausalHierSpan` so arbitrary chunk sizes (`1, 7, 16, 63, 64`) and `appendTokens`
    /// advance coarse conditioning vectors identically to monolithic `prefillCore`.
    fn encodeRolloverChunkEncodersOnly(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        phase: IngestPhase,
    ) RuntimeError!void {
        return self.encodeRolloverChunkEncodersOnlyFromSlice(cmd, enc, BufferSlice.whole(&self.token_staging), phase);
    }

    fn encodeRolloverChunkEncodersOnlyFromSlice(
        self: *MetalSession,
        cmd: *CommandBuffer,
        enc: *ComputeEncoder,
        tok_slice: BufferSlice,
        phase: IngestPhase,
    ) RuntimeError!void {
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

        {
            const d_before = cmd.dispatch_count;
            try self.kernels.encodeEmbedLookup(
                enc,
                tok_slice,
                enc_embed_w,
                x0_slice,
                c_0,
                cfg.vocab_size,
                cfg.d_0_enc,
            );
            enc.memoryBarrier();
            try encodeChunker(lin, enc, chunker_0_w, x0_slice, chunk_norm_slice, agg_slice, 1, c_0, cfg.d_0_enc, d_model, cfg.norm_eps);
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
            try encodeCopyFloats(self.kernels, enc, enc_vec_slice, BufferSlice.at(&self.open_enc_states[1].?, dst_off), 1, d_model);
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
                    try encodeCopyFloats(self.kernels, enc, enc_vec_slice, BufferSlice.at(&self.open_enc_states[lvl + 1].?, next_off), 1, d_model);
                    self.open_enc_counts[lvl + 1] += 1;
                }
            }
        }

        if (max_lvl == top_lvl) {
            try encodeCopyFloats(self.kernels, enc, enc_vec_slice, self.activeRecSlice(top_lvl), 1, d_model);
            if (top_lvl >= 1) {
                try self.encodeCascadeTopDownAboveDec0(enc, top_lvl);
            }
        } else {
            const adv_lvl = max_lvl + 1;
            try self.encodeStepLocalDecoder(enc, adv_lvl, enc_vec_slice, self.activeRecSlice(max_lvl));
            if (max_lvl >= 1) {
                try self.encodeCascadeTopDownAboveDec0(enc, max_lvl);
            }
        }
    }

    /// Materializes `fallback_blocks[0..n_fallback]` into `recall_kv` at `fallback_dst_slots[0..n_fallback]`
    /// using stateless-halo replay. Caller must ensure `recall_tok_buf`/`recall_rope_buf`/`recall_dst_slot_buf`
    /// are not actively read by an earlier in-flight command in `enc`.
    fn encodeStatelessHaloFallbackBlocks(
        self: *MetalSession,
        enc: *ComputeEncoder,
        fallback_blocks: []const u32,
        fallback_dst_slots: []const u32,
    ) RuntimeError!void {
        const n_fallback = fallback_blocks.len;
        if (n_fallback == 0) return;
        const rkv = if (self.recall_kv) |*r| r else return;
        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        const r_1 = cfg.prefix_lens[0];
        const d_0_dec = cfg.d0Dec();

        const tok_dst = try self.recall_tok_buf.?.asSliceMut(u32);
        const rope_dst = try self.recall_rope_buf.?.asSliceMut(u32);
        const dst_slot_arr = try self.recall_dst_slot_buf.?.asSliceMut(u32);
        const halo_blks: usize = @max(@as(usize, self.config.recall_halo_blocks), 1);
        const batch_rows_needed: usize = n_fallback * 2 * meta_size;

        if (halo_blks == 1 and batch_rows_needed <= self.decode_layout.recall_max_rows) {
            var has_blk0 = false;
            var blk0_dst_slot: usize = 0;
            var halo_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
            var halo_dst_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
            var n_halo: usize = 0;
            for (0..n_fallback) |fi| {
                const blk = fallback_blocks[fi];
                const dslot = fallback_dst_slots[fi];
                if (blk == 0) {
                    has_blk0 = true;
                    blk0_dst_slot = dslot;
                } else {
                    halo_blocks[n_halo] = blk;
                    halo_dst_slots[n_halo] = dslot;
                    n_halo += 1;
                }
            }
            var tok_cursor: usize = 0;
            var rope_cursor: usize = 0;
            if (has_blk0) {
                @memcpy(tok_dst[0..meta_size], self.history_tokens.items[0..meta_size]);
                rope_dst[0] = @intCast(r_1);
                const emb0 = BufferSlice.at(&self.decode_arena, self.decode_layout.recall_emb);
                try self.encodeDecEmbedLookup(enc, BufferSlice.whole(&self.recall_tok_buf.?), emb0, meta_size);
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
                self.gpu_stats.recall_replayed_tokens += @intCast(meta_size);
                tok_cursor = meta_size;
                rope_cursor = 1;
            }
            if (n_halo > 0) {
                const span_len = 2 * meta_size;
                for (0..n_halo) |hi| {
                    const m_blk: usize = halo_blocks[hi];
                    const src_start = (m_blk - 1) * meta_size;
                    @memcpy(
                        tok_dst[tok_cursor + hi * span_len .. tok_cursor + (hi + 1) * span_len],
                        self.history_tokens.items[src_start .. src_start + span_len],
                    );
                    rope_dst[rope_cursor + hi] = @intCast(src_start + r_1);
                    dst_slot_arr[hi] = halo_dst_slots[hi];
                }
                const emb_h = BufferSlice.at(
                    &self.decode_arena,
                    self.decode_layout.recall_emb + @as(u64, @intCast(tok_cursor * d_0_dec)) * @sizeOf(f32),
                );
                try self.encodeDecEmbedLookup(
                    enc,
                    BufferSlice.at(&self.recall_tok_buf.?, @as(u64, @intCast(tok_cursor)) * @sizeOf(u32)),
                    emb_h,
                    n_halo * span_len,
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
                    n_halo,
                    span_len,
                    meta_size,
                    0,
                    rkv,
                );
                self.gpu_stats.recall_replayed_tokens += @intCast(n_halo * span_len);
            }
        } else {
            var tok_off: usize = 0;
            for (0..n_fallback) |fi| {
                const m_blk: usize = fallback_blocks[fi];
                const dslot: usize = fallback_dst_slots[fi];
                const avail_h = @min(m_blk, halo_blks);
                const span_len = (avail_h + 1) * meta_size;
                const src_start = (m_blk - avail_h) * meta_size;
                @memcpy(tok_dst[tok_off .. tok_off + span_len], self.history_tokens.items[src_start .. src_start + span_len]);
                rope_dst[fi] = @intCast(src_start + r_1);
                const emb_b = BufferSlice.at(&self.decode_arena, self.decode_layout.recall_emb);
                try self.encodeDecEmbedLookup(
                    enc,
                    BufferSlice.at(&self.recall_tok_buf.?, @as(u64, @intCast(tok_off)) * @sizeOf(u32)),
                    emb_b,
                    span_len,
                );
                enc.memoryBarrier();
                try encodeMaterializeRecallBlocksTail(
                    self.decodeLinearContext(),
                    enc,
                    cfg,
                    self.weights.decoder(0),
                    self.decode_layout.tf,
                    &self.decode_arena,
                    emb_b,
                    BufferSlice.at(&self.recall_rope_buf.?, @as(u64, @intCast(fi)) * @sizeOf(u32)),
                    1,
                    span_len,
                    meta_size,
                    dslot * meta_size,
                    rkv,
                );
                self.gpu_stats.recall_replayed_tokens += @intCast(span_len);
                tok_off += span_len;
            }
        }
    }

    /// Phase V (P5-G2): Executes ONE strictly causal microgroup subspan `[span_start, span_start + tokens.len)`
    /// lying strictly inside absolute microgroup `g = [group_id * Q, (group_id + 1) * Q)`.
    ///
    /// Guarantees:
    /// - Strictly causal routing ONCE at `a_group = group_id * Q` using ONLY row `a_group`'s query `q_a`
    ///   and THIS layer's already-committed summaries over `[0, h)` (reused verbatim on sub-group continuations).
    /// - Disjoint partition `[0, h) = pinned/routed exact recalls U disjoint bg summary frontier` (fail-closed).
    /// - ONE global FP32 online-softmax pass (`causal_sdpa_group_frontier_f32`) across all 4 key regions.
    /// - GDN state + causal conv advanced strictly ONCE per token per layer.
    /// - Newly completed blocks `[span_start / B, span_end / B)` committed AFTER consumption (disjoint from `[0, h)`).
    fn runCausalHierDec0Subspan(
        self: *MetalSession,
        tokens: []const u32,
        span_start: usize,
        cond_l1_buf: BufferSlice,
        cond_chunk_base: usize,
        is_final_subspan: bool,
        exact_token_route: bool,
    ) RuntimeError!void {
        const m = tokens.len;
        if (m == 0) return;
        if (exact_token_route) std.debug.assert(m == 1);

        const cfg = &self.weights.config;
        const Q: usize = @intCast(self.effective_prefill_group_q);
        std.debug.assert(Q >= 1);
        const eff_q: usize = if (exact_token_route) 1 else Q;
        const group_id = span_start / eff_q;
        const a_group = group_id * eff_q;
        const b_group = a_group + eff_q;
        const span_end = span_start + m;
        std.debug.assert(span_start >= a_group and span_end <= b_group);
        std.debug.assert(span_start == self.swa_tokens_written);

        const W: usize = self.effective_swa_window;
        const B: usize = self.cum_strides[cfg.num_levels];
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const rotary_dim = cfg.rotaryDim();
        const has_gate = cfg.has_attn_output_gate;
        const stack = self.weights.decoder(0);
        const dec0_layers = stack.layers.len;

        const bounds = computeCausalGroupBounds(span_start, span_end, eff_q, W, B);
        const h = bounds.hist_boundary;
        const elig_blocks = @min(bounds.elig_blocks, if (self.bg_summary_kv != null) self.bg_blocks_written else bounds.elig_blocks);

        const chunk_start = span_start / c_1;
        const chunk_end_incl = (span_end - 1) / c_1;
        const num_chunks = chunk_end_incl - chunk_start + 1;
        const total_pref_rows = num_chunks * r_1;

        const blk_begin: usize = if (B > 0) span_start / B else 0;
        const blk_end: usize = if (B > 0) span_end / B else 0;
        const n_new_blks: usize = blk_end - blk_begin;

        // Upload subspan tokens into shared staging buffer (or temp shared buffer if m > token_staging_cap).
        var temp_sub_tok_buf: ?Buffer = null;
        defer if (temp_sub_tok_buf) |*tb| tb.deinit();
        var temp_sub_tok_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, temp_sub_tok_slot);
        var sub_tok_buf: *const Buffer = &self.token_staging;
        if (m <= self.token_staging_cap) {
            try self.token_staging.writeSlice(u32, tokens);
        } else {
            temp_sub_tok_buf = try self.device.allocShared(m * @sizeOf(u32));
            if (self.memory_hook != null) {
                temp_sub_tok_slot = pushTransientBuf(&self.active_transient_staging, &temp_sub_tok_buf.?);
            }
            try temp_sub_tok_buf.?.writeSlice(u32, tokens);
            sub_tok_buf = &temp_sub_tok_buf.?;
        }

        // Plan compact private scratch arena for this microgroup subspan (halo = 0: kernel reads ring directly).
        var planner = ArenaPlanner{};
        const u_l1_off = try planner.reserveFloats(total_pref_rows * d_0_dec);
        const e_dec_off = try planner.reserveFloats(m * d_0_dec);
        const layout = try SwaBatchedScratchLayout.reserveWithHalo(&planner, cfg, total_pref_rows, m, 0);
        var f16_off: u64 = 0;
        var has_f16 = false;
        if (self.weights.precision == .i8_row_f16) {
            const max_in = @max(d, @max(q_dim, cfg.d_ff));
            const max_rows = @max(total_pref_rows, m);
            f16_off = try planner.reserveHalfs(max_rows * max_in);
            has_f16 = true;
        }
        var sub_arena = try self.device.allocPrivate(planner.totalBytes());
        defer sub_arena.deinit();
        const sub_arena_slot = if (self.memory_hook != null) pushTransientBuf(&self.active_transient_scratch, &sub_arena) else null;
        defer popTransientBuf(&self.active_transient_scratch, sub_arena_slot);

        const u_l1_slice = BufferSlice.at(&sub_arena, u_l1_off);
        const e_dec_slice = BufferSlice.at(&sub_arena, e_dec_off);
        const h_pref_a = BufferSlice.at(&sub_arena, layout.h_pref_a);
        const h_pref_b = BufferSlice.at(&sub_arena, layout.h_pref_b);
        const h_tok_a = BufferSlice.at(&sub_arena, layout.h_tok_a);
        const h_tok_b = BufferSlice.at(&sub_arena, layout.h_tok_b);
        const normed = BufferSlice.at(&sub_arena, layout.normed);
        const q_pref = BufferSlice.at(&sub_arena, layout.q_pref);
        const k_pref = BufferSlice.at(&sub_arena, layout.k_pref);
        const v_pref = BufferSlice.at(&sub_arena, layout.v_pref);
        const q_tok = BufferSlice.at(&sub_arena, layout.q_tok);
        const k_tok = BufferSlice.at(&sub_arena, layout.k_tok);
        const v_tok = BufferSlice.at(&sub_arena, layout.v_tok);
        const attn_ctx = BufferSlice.at(&sub_arena, layout.attn_ctx);
        const sub_out = BufferSlice.at(&sub_arena, layout.sub_out);
        const mid = BufferSlice.at(&sub_arena, layout.mid);
        const ffn_gate = BufferSlice.at(&sub_arena, layout.ffn_gate);
        const ffn_up = BufferSlice.at(&sub_arena, layout.ffn_up);

        const sub_lin = LinearContext{
            .kernels = self.kernels,
            .int8 = self.int8Lib(),
            .gdn = self.gdnLib(),
            .precision = self.weights.precision,
            .f16_scratch = if (has_f16) BufferSlice.at(&sub_arena, f16_off) else null,
            .gpu_stats = &self.gpu_stats,
        };
        const use_pref_nax_f16 = !has_gate and (stack.precision == .i8_row_f16) and !stack.has_hint8 and sub_lin.useNaxF16(total_pref_rows);
        const use_tok_nax_f16 = !has_gate and (stack.precision == .i8_row_f16) and !stack.has_hint8 and sub_lin.useNaxF16(m);

        // Stage compressed-KV slot allocations for newly completed blocks ONCE before the layer loop.
        // When `p5_cache_dir` is active, promotion blits & quantization run cleanly post-CB from intact `swa_kv`.
        errdefer self.discardPendingCompressedKvWrites();
        const span_ckv_write_slots: ?BufferSlice = if (n_new_blks > 0 and self.p5_cache_dir == null)
            try self.stageCompressedKvTileWrites(blk_begin, n_new_blks)
        else
            null;

        if (span_start == a_group) {
            self.gpu_stats.p5_causal_prefill_groups += 1;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        var enc_active = true;
        errdefer if (enc_active) enc.end();

        if (self.swa_gdn.gdn_layer_count > 0) {
            try self.swa_gdn.encodeZeroIfNeeded(self.kernels, &enc);
        }

        // Convert conditioning vectors for chunks `[chunk_start .. chunk_start + num_chunks)` and embed tokens.
        const cond_slice = sliceRowOffset(cond_l1_buf, chunk_start - cond_chunk_base, d);
        try sub_lin.encodeConverter(&enc, cond_slice, self.weights.converter(0), u_l1_slice, num_chunks, d, r_1, d_0_dec);
        self.counters.converter_invocations[0] += @intCast(num_chunks);
        try self.encodeDecEmbedLookup(&enc, BufferSlice.whole(sub_tok_buf), e_dec_slice, m);
        enc.memoryBarrier();

        const skv = &self.swa_kv;
        const ring_cap = skv.capacity;
        const bg_stride = self.p5_layer_bg_stride;
        const ckv_stride = self.p5_layer_ckv_stride;
        const k_blk: usize = @intCast(self.effective_sparse_recall_k);

        // When `exact_token_route == true`, allocate isolated per-layer frontier buffers for this single
        // 1-token step so mid-group `self.causal_group_routes` and `self.p5_layer_bg_*` stay intact
        // for any subsequent `appendTokens` continuation inside the same microgroup!
        var n_full_layers: usize = 0;
        for (0..dec0_layers) |li| {
            if (stack.layerWeights(li).layer_kind != .linear_attention) n_full_layers += 1;
        }
        const use_isolated_bg = exact_token_route and elig_blocks > 0 and n_full_layers > 0 and
            self.config.one_softmax_bg_mode != .none and
            self.p5_layer_bg_node_ids != null and self.p5_layer_bg_log_w != null;
        const active_bg_stride: usize = if (use_isolated_bg) @max(elig_blocks, 1) else bg_stride;
        var exact_bg_ids_buf: ?Buffer = if (use_isolated_bg)
            try self.device.allocShared(n_full_layers * active_bg_stride * @sizeOf(u32))
        else
            null;
        defer if (exact_bg_ids_buf) |*b| b.deinit();
        const exact_bg_ids_slot = if (self.memory_hook != null and exact_bg_ids_buf != null)
            pushTransientBuf(&self.active_transient_staging, &exact_bg_ids_buf.?)
        else
            null;
        defer popTransientBuf(&self.active_transient_staging, exact_bg_ids_slot);
        var exact_bg_lw_buf: ?Buffer = if (use_isolated_bg)
            try self.device.allocShared(n_full_layers * active_bg_stride * @sizeOf(f32))
        else
            null;
        defer if (exact_bg_lw_buf) |*b| b.deinit();
        const exact_bg_lw_slot = if (self.memory_hook != null and exact_bg_lw_buf != null)
            pushTransientBuf(&self.active_transient_staging, &exact_bg_lw_buf.?)
        else
            null;
        defer popTransientBuf(&self.active_transient_staging, exact_bg_lw_slot);
        if (exact_bg_ids_buf) |*b| @memset(try b.asSliceMut(u32), 0);
        if (exact_bg_lw_buf) |*b| @memset(try b.asSliceMut(f32), -1.0e30);
        if (span_start == a_group or is_final_subspan) {
            self.emitMemoryPhase(.prefill_high_water_tile);
        }
        const active_bg_ids_ptr: ?*Buffer = if (exact_bg_ids_buf) |*b| b else if (self.p5_layer_bg_node_ids) |*b| b else null;
        const active_bg_lw_ptr: ?*Buffer = if (exact_bg_lw_buf) |*b| b else if (self.p5_layer_bg_log_w) |*b| b else null;

        // Multi-layer consensus accumulators for boundary-exact final prompt token `T - 1` (`activeRecallBlocks()` + decode seed).
        // Strict `.causal_group_frontier` (`exact_token_route == false`) reuses the absolute group route without boundary special-casing.
        const min_router_layer = self.minRouterLayerIdx();
        const rmode_cfg = self.config.sparse_router_mode;
        const track_consensus = exact_token_route and is_final_subspan and elig_blocks > 0 and k_blk > 0;
        const use_p5_consensus = track_consensus and self.p5RouterActive();
        const use_qscore_consensus = track_consensus and !self.p5RouterActive() and isQueryAwareRouter(rmode_cfg);

        var consensus_scores_min: ?[]f32 = if (use_qscore_consensus) try self.allocator.alloc(f32, elig_blocks) else null;
        defer if (consensus_scores_min) |s| self.allocator.free(s);
        if (consensus_scores_min) |s| @memset(s, 0.0);
        var consensus_scores_all: ?[]f32 = if (use_qscore_consensus) try self.allocator.alloc(f32, elig_blocks) else null;
        defer if (consensus_scores_all) |s| self.allocator.free(s);
        if (consensus_scores_all) |s| @memset(s, 0.0);
        var qscore_min_layers: usize = 0;
        var qscore_all_layers: usize = 0;

        var consensus_votes_min: ?[]u32 = if (use_p5_consensus) try self.allocator.alloc(u32, elig_blocks) else null;
        defer if (consensus_votes_min) |v| self.allocator.free(v);
        if (consensus_votes_min) |v| @memset(v, 0);
        var consensus_votes_all: ?[]u32 = if (use_p5_consensus) try self.allocator.alloc(u32, elig_blocks) else null;
        defer if (consensus_votes_all) |v| self.allocator.free(v);
        if (consensus_votes_all) |v| @memset(v, 0);
        var p5_min_max_k: usize = 0;
        var p5_all_max_k: usize = 0;
        var p5_min_layers: usize = 0;
        var p5_all_layers: usize = 0;

        var full_layer_ord: usize = 0;
        var last_full_layer_idx: ?usize = null;
        var last_final_route: CausalGroupLayerRoute = .{};

        for (0..dec0_layers) |layer_idx| {
            const lw = stack.layerWeights(layer_idx);
            const pref_in = if (layer_idx == 0) u_l1_slice else if (layer_idx % 2 == 1) h_pref_a else h_pref_b;
            const pref_out = if (layer_idx % 2 == 0) h_pref_a else h_pref_b;
            const tok_in = if (layer_idx == 0) e_dec_slice else if (layer_idx % 2 == 1) h_tok_a else h_tok_b;
            const tok_out = if (layer_idx % 2 == 0) h_tok_a else h_tok_b;

            if (lw.layer_kind == .linear_attention) {
                try encodeGdnChunkedStatelessLayer(
                    sub_lin,
                    &enc,
                    cfg,
                    lw,
                    normed,
                    BufferSlice.at(&sub_arena, layout.gdn_qkv),
                    BufferSlice.at(&sub_arena, layout.gdn_qkv_conv),
                    BufferSlice.at(&sub_arena, layout.gdn_z),
                    BufferSlice.at(&sub_arena, layout.gdn_a),
                    BufferSlice.at(&sub_arena, layout.gdn_b),
                    BufferSlice.at(&sub_arena, layout.gdn_out),
                    sub_out,
                    mid,
                    ffn_gate,
                    ffn_up,
                    BufferSlice.at(&sub_arena, layout.gdn_tmp_conv),
                    BufferSlice.at(&sub_arena, layout.gdn_tmp_ssm),
                    pref_in,
                    pref_out,
                    num_chunks,
                    r_1,
                );
                try encodeGdnLayer(
                    sub_lin,
                    &enc,
                    cfg,
                    lw,
                    normed,
                    BufferSlice.at(&sub_arena, layout.gdn_qkv),
                    BufferSlice.at(&sub_arena, layout.gdn_qkv_conv),
                    BufferSlice.at(&sub_arena, layout.gdn_z),
                    BufferSlice.at(&sub_arena, layout.gdn_a),
                    BufferSlice.at(&sub_arena, layout.gdn_b),
                    BufferSlice.at(&sub_arena, layout.gdn_out),
                    sub_out,
                    mid,
                    ffn_gate,
                    ffn_up,
                    BufferSlice.at(&sub_arena, layout.gdn_tmp_conv),
                    BufferSlice.at(&sub_arena, layout.gdn_tmp_ssm),
                    try self.swa_gdn.layerState(layer_idx),
                    tok_in,
                    tok_out,
                    m,
                );
                if (is_final_subspan) {
                    if (self.state_probe) |probe| {
                        if (probe.buf) |*pbuf| {
                            if (probe.slotForLayer(layer_idx)) |sl| {
                                const last_row = m - 1;
                                const hv = cfg.linear_num_value_heads;
                                const val_dim = cfg.gdnValueDim();
                                try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(tok_in, last_row, d), BufferSlice.at(pbuf, sl.hidden_in_off), 1, d);
                                try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(BufferSlice.at(&sub_arena, layout.gdn_a), last_row, hv), BufferSlice.at(pbuf, sl.gdn_a_off), 1, hv);
                                try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(BufferSlice.at(&sub_arena, layout.gdn_b), last_row, hv), BufferSlice.at(pbuf, sl.gdn_b_off), 1, hv);
                                try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(BufferSlice.at(&sub_arena, layout.gdn_z), last_row, val_dim), BufferSlice.at(pbuf, sl.gdn_z_off), 1, val_dim);
                                try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(BufferSlice.at(&sub_arena, layout.gdn_out), last_row, val_dim), BufferSlice.at(pbuf, sl.gdn_out_off), 1, val_dim);
                                try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(tok_out, last_row, d), BufferSlice.at(pbuf, sl.layer_out_off), 1, d);
                                enc.memoryBarrier();
                                probe.captured_step_pos = span_end - 1;
                                probe.has_capture = true;
                            }
                        }
                    }
                }
                continue;
            }

            const cur_full_ord = full_layer_ord;
            full_layer_ord += 1;
            last_full_layer_idx = layer_idx;
            const use_rope = cfg.decLayerUsesRope(0, layer_idx);

            // 1. Ephemeral prefix stream: Q/K/V + RoPE + optional dec_kv[0] capture + causal self-attn + FFN
            if (use_pref_nax_f16) {
                const ik = sub_lin.int8.?;
                const x_f16 = sub_lin.f16_scratch.?;
                try self.kernels.encodeRmsNormToF16(&enc, pref_in, lw.attn_norm, x_f16, total_pref_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, q_pref, total_pref_rows, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, k_pref, total_pref_rows, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, v_pref, total_pref_rows, kv_dim, d);
                self.gpu_stats.int8_nax_f16_dispatches += 3;
            } else {
                try self.kernels.encodeRmsNorm(&enc, pref_in, lw.attn_norm, normed, total_pref_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                const q_dst = if (has_gate) BufferSlice.at(&sub_arena, layout.q_gate) else q_pref;
                try sub_lin.encodeLinear(&enc, normed, lw.w_q, lw.q_bias, q_dst, total_pref_rows, q_proj_out, d);
                try sub_lin.encodeLinear(&enc, normed, lw.w_k, lw.k_bias, k_pref, total_pref_rows, kv_dim, d);
                try sub_lin.encodeLinear(&enc, normed, lw.w_v, lw.v_bias, v_pref, total_pref_rows, kv_dim, d);
            }
            enc.memoryBarrier();

            if (has_gate) {
                const gdn_lib = sub_lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeSplitQGate(&enc, BufferSlice.at(&sub_arena, layout.q_gate), q_pref, BufferSlice.at(&sub_arena, layout.attn_gate), total_pref_rows, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }
            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try self.kernels.encodeRmsNorm(&enc, q_pref, qn, q_pref, total_pref_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try self.kernels.encodeRmsNorm(&enc, k_pref, kn, k_pref, total_pref_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }
            if (use_rope) {
                try self.kernels.encodeRopeChunkedPrefixPartialInPlace(&enc, q_pref, num_chunks, r_1, c_1, cfg.n_heads, cfg.head_dim, rotary_dim, cfg.rope_theta, chunk_start);
                try self.kernels.encodeRopeChunkedPrefixPartialInPlace(&enc, k_pref, num_chunks, r_1, c_1, cfg.n_kv_heads, cfg.head_dim, rotary_dim, cfg.rope_theta, chunk_start);
                enc.memoryBarrier();
            }

            if (is_final_subspan and (span_end % c_1) > 0) {
                const pkv_bufs = try self.dec_kv[0].layerBuffers(layer_idx);
                const last_off = @as(u64, @intCast((num_chunks - 1) * r_1 * kv_dim)) * @sizeOf(f32);
                try self.kernels.encodeKvCacheAppend(
                    &enc,
                    BufferSlice.at(&sub_arena, layout.k_pref + last_off),
                    BufferSlice.at(&sub_arena, layout.v_pref + last_off),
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

            try self.kernels.encodeCausalSdpaChunkedPrefix(&enc, q_pref, k_pref, v_pref, attn_ctx, num_chunks, r_1, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
            enc.memoryBarrier();
            if (has_gate) {
                const gdn_lib = sub_lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeAttnOutputGate(&enc, attn_ctx, BufferSlice.at(&sub_arena, layout.attn_gate), total_pref_rows * q_dim);
                enc.memoryBarrier();
            }
            try sub_lin.encodeLinear(&enc, attn_ctx, lw.w_o, null, sub_out, total_pref_rows, d, q_dim);
            enc.memoryBarrier();
            if (use_pref_nax_f16) {
                const ik = sub_lin.int8.?;
                const x_f16 = sub_lin.f16_scratch.?;
                try self.kernels.encodeResidualAddRmsNormToF16(&enc, pref_in, sub_out, lw.ffn_norm, mid, x_f16, total_pref_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, ffn_gate, total_pref_rows, cfg.d_ff, d);
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, ffn_up, total_pref_rows, cfg.d_ff, d);
                self.gpu_stats.int8_nax_f16_dispatches += 2;
                enc.memoryBarrier();
                try self.kernels.encodeSiluMulToF16(&enc, ffn_gate, ffn_up, x_f16, total_pref_rows * cfg.d_ff);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, sub_out, total_pref_rows, d, cfg.d_ff);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();
            } else {
                try self.kernels.encodeResidualAddRmsNorm(&enc, pref_in, sub_out, lw.ffn_norm, mid, normed, total_pref_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                try sub_lin.encodeLinear(&enc, normed, lw.w_gate, null, ffn_gate, total_pref_rows, cfg.d_ff, d);
                try sub_lin.encodeLinear(&enc, normed, lw.w_up, null, ffn_up, total_pref_rows, cfg.d_ff, d);
                enc.memoryBarrier();
                try self.kernels.encodeSiluMul(&enc, ffn_gate, ffn_up, ffn_gate, total_pref_rows * cfg.d_ff);
                enc.memoryBarrier();
                try sub_lin.encodeLinear(&enc, ffn_gate, lw.w_down, null, sub_out, total_pref_rows, d, cfg.d_ff);
                enc.memoryBarrier();
            }
            try self.kernels.encodeResidualAdd(&enc, mid, sub_out, pref_out, total_pref_rows * d);
            enc.memoryBarrier();

            // 2. Token stream: Q/K/V + RoPE + swa_kv ring append + optional oracle_exact_k capture
            if (use_tok_nax_f16) {
                const ik = sub_lin.int8.?;
                const x_f16 = sub_lin.f16_scratch.?;
                try self.kernels.encodeRmsNormToF16(&enc, tok_in, lw.attn_norm, x_f16, m, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, q_tok, m, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, k_tok, m, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, v_tok, m, kv_dim, d);
                self.gpu_stats.int8_nax_f16_dispatches += 3;
            } else {
                try self.kernels.encodeRmsNorm(&enc, tok_in, lw.attn_norm, normed, m, d, cfg.norm_eps);
                enc.memoryBarrier();
                const q_dst = if (has_gate) BufferSlice.at(&sub_arena, layout.q_gate) else q_tok;
                try sub_lin.encodeLinear(&enc, normed, lw.w_q, lw.q_bias, q_dst, m, q_proj_out, d);
                try sub_lin.encodeLinear(&enc, normed, lw.w_k, lw.k_bias, k_tok, m, kv_dim, d);
                try sub_lin.encodeLinear(&enc, normed, lw.w_v, lw.v_bias, v_tok, m, kv_dim, d);
            }
            enc.memoryBarrier();

            if (has_gate) {
                const gdn_lib = sub_lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeSplitQGate(&enc, BufferSlice.at(&sub_arena, layout.q_gate), q_tok, BufferSlice.at(&sub_arena, layout.attn_gate), m, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }
            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try self.kernels.encodeRmsNorm(&enc, q_tok, qn, q_tok, m * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try self.kernels.encodeRmsNorm(&enc, k_tok, kn, k_tok, m * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }
            if (use_rope) {
                try self.kernels.encodePartialRopeInPlace(&enc, q_tok, m, cfg.n_heads, cfg.head_dim, rotary_dim, span_start + r_1, cfg.rope_theta);
                try self.kernels.encodePartialRopeInPlace(&enc, k_tok, m, cfg.n_kv_heads, cfg.head_dim, rotary_dim, span_start + r_1, cfg.rope_theta);
                enc.memoryBarrier();
            }

            const ring_bufs = try skv.layerBuffers(layer_idx);
            try self.kernels.encodeKvRingAppend(&enc, k_tok, v_tok, ring_bufs.k_cache, ring_bufs.v_cache, m, cfg.n_kv_heads, cfg.head_dim, span_start, ring_cap);
            if (self.oracle_exact_k) |*okv| {
                const max_toks = if (okv.capacity > span_start) okv.capacity - span_start else 0;
                const copy_toks = @min(m, max_toks);
                if (copy_toks > 0) {
                    const ok_bufs = try okv.layerBuffers(layer_idx);
                    const dst_off = @as(u64, @intCast(span_start * kv_dim)) * @sizeOf(f32);
                    try encodeCopyFloats(self.kernels, &enc, k_tok, BufferSlice.at(ok_bufs.k_cache.buffer, ok_bufs.k_cache.offset + dst_off), copy_toks, kv_dim);
                    try encodeCopyFloats(self.kernels, &enc, v_tok, BufferSlice.at(ok_bufs.v_cache.buffer, ok_bufs.v_cache.offset + dst_off), copy_toks, kv_dim);
                }
            }
            enc.memoryBarrier();

            // 3. Strictly causal per-layer routing at group start `a_group` (reused verbatim on sub-group continuations),
            //    or exact 1-token routing on `q_{T-1}` when `exact_token_route == true`,
            //    or strictly causal turn-start routing on `q_{span_start}` when post-decode `appendTokens`
            //    enters mid-microgroup (`causal_routes_invalidated_by_decode == true`).
            var exact_local_route = CausalGroupLayerRoute{};
            const route: *CausalGroupLayerRoute = if (exact_token_route)
                &exact_local_route
            else
                &self.causal_group_routes[layer_idx];
            const post_decode_midgroup = self.causal_routes_invalidated_by_decode and !exact_token_route;
            const is_route_anchor = (span_start == a_group) or post_decode_midgroup;
            const route_needs_refresh = (route.group_id != group_id) or post_decode_midgroup;
            const query_step_pos: usize = if (post_decode_midgroup) span_start else a_group;
            if (self.p5RouterActive() and is_route_anchor and self.p5_q_readback != null and self.p5_query_pools[layer_idx] != null) {
                // Copy ONLY row 0 of `q_tok` (`q_{query_step_pos}`, NEVER later rows!) to shared readback and warm causal query pool.
                const q_dst_off = @as(u64, @intCast(cur_full_ord * q_dim)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, q_tok, BufferSlice.at(&self.p5_q_readback.?, q_dst_off), 1, q_dim);
                enc.end();
                enc_active = false;
                const q_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g3_group_q_readback");
                self.recordCommandTiming(q_sample, true, 1);
                cmd.deinit();
                cmd = try self.device.beginCommandBuffer();
                enc = try cmd.beginComputeEncoderConcurrent();
                enc_active = true;

                const p5_cpu_t0 = profiler_mod.hostTimeNs();
                defer if (self.in_prefill_profile_scope) {
                    self.prefill_profile.cpu_routing_ns += profiler_mod.hostTimeNs() -| p5_cpu_t0;
                };

                const q_all = try self.p5_q_readback.?.asSliceConst(f32);
                const q_a_slice = q_all[cur_full_ord * q_dim ..][0..q_dim];
                try self.p5_query_pools[layer_idx].?.push(@intCast(query_step_pos), q_a_slice);

                if (elig_blocks > 0 and route_needs_refresh) {
                    route.* = .{
                        .group_id = group_id,
                        .hist_boundary = h,
                        .elig_blocks = elig_blocks,
                    };
                    const eff_k_max = self.p5EffectiveAdaptiveKMax();
                    const want_bg = (self.config.one_softmax_bg_mode != .none and active_bg_ids_ptr != null and active_bg_lw_ptr != null);
                    const layer_ids_opt: ?[]u32 = if (want_bg) (try active_bg_ids_ptr.?.asSliceMut(u32))[cur_full_ord * active_bg_stride ..][0..active_bg_stride] else null;
                    const layer_lw_opt: ?[]f32 = if (want_bg) (try active_bg_lw_ptr.?.asSliceMut(f32))[cur_full_ord * active_bg_stride ..][0..active_bg_stride] else null;
                    const do_p5_replace = is_final_subspan and
                        self.config.phase6_oracle_intervention == .required_block_replace and
                        self.config.oracle_required_blocks.len > 0 and
                        eff_k_max > 0;
                    const p5_r = try self.runP5ExtremaRouteForLayer(
                        layer_idx,
                        @intCast(query_step_pos),
                        elig_blocks,
                        eff_k_max,
                        @intCast(self.config.p5_pin_sink_blocks),
                        &route.exact_blocks,
                        if (do_p5_replace) null else layer_ids_opt,
                        if (do_p5_replace) null else layer_lw_opt,
                        if (do_p5_replace) false else self.shouldDemoteCompressedKvMisses(),
                    );
                    route.exact_count = p5_r.exact_count;
                    if (do_p5_replace) {
                        var replaced_p5p: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                        const ires_p5p = try applyRequiredBlockReplaceIntervention(
                            route.exact_blocks[0..route.exact_count],
                            null,
                            elig_blocks,
                            eff_k_max,
                            @intCast(self.config.p5_pin_sink_blocks),
                            self.config.oracle_required_blocks,
                            self.config.oracle_strict_required_eligibility,
                            &replaced_p5p,
                        );
                        self.last_intervention_result = ires_p5p;
                        @memcpy(route.exact_blocks[0..ires_p5p.selected_count], replaced_p5p[0..ires_p5p.selected_count]);
                        route.exact_count = ires_p5p.selected_count;
                        if (self.shouldDemoteCompressedKvMisses() and route.exact_count > 0) {
                            var filtered_p5p: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                            const cur_blk = span_start / @max(B, 1);
                            const fres = filterResidentForBgDemotion(
                                route.exact_blocks[0..route.exact_count],
                                if (self.p5_cache_dir) |*dir| dir else null,
                                if (self.compressed_kv_index) |*idx| idx else null,
                                cur_blk,
                                &filtered_p5p,
                                null,
                                null,
                                &self.gpu_stats,
                            );
                            @memcpy(route.exact_blocks[0..fres.resident_count], filtered_p5p[0..fres.resident_count]);
                            route.exact_count = fres.resident_count;
                        }
                        if (want_bg) {
                            const fsum = try buildDisjointBgFrontierChecked(
                                self.config.one_softmax_bg_mode,
                                elig_blocks,
                                route.exact_blocks[0..route.exact_count],
                                null,
                                @intCast(self.config.bg_adaptive_top_m),
                                self.bg_tree_l1_base,
                                self.bg_tree_l2_base,
                                B,
                                self.config.bg_log_w_bias,
                                layer_ids_opt.?,
                                layer_lw_opt.?,
                            );
                            route.bg_count = fsum.frontier_len;
                            route.bg_unrefined = @intCast(fsum.frontier_len);
                            route.bg_use_indexed = (fsum.frontier_len > 0);
                        } else {
                            route.bg_count = 0;
                            route.bg_unrefined = 0;
                            route.bg_use_indexed = false;
                        }
                    } else {
                        route.bg_count = p5_r.bg_count;
                        route.bg_unrefined = @intCast(p5_r.bg_count);
                        route.bg_use_indexed = (p5_r.bg_count > 0);
                    }
                    self.gpu_stats.p5_causal_prefill_route_evals += 1;
                    if (use_p5_consensus) {
                        for (route.exact_blocks[0..route.exact_count]) |blk| {
                            if (blk < elig_blocks) consensus_votes_all.?[blk] += 1;
                        }
                        if (route.exact_count > p5_all_max_k) p5_all_max_k = route.exact_count;
                        p5_all_layers += 1;
                        if (layer_idx >= min_router_layer) {
                            for (route.exact_blocks[0..route.exact_count]) |blk| {
                                if (blk < elig_blocks) consensus_votes_min.?[blk] += 1;
                            }
                            if (route.exact_count > p5_min_max_k) p5_min_max_k = route.exact_count;
                            p5_min_layers += 1;
                        }
                    }
                }
            } else if (elig_blocks > 0 and route_needs_refresh) {
                std.debug.assert(is_route_anchor);
                var cpu_rt_t0 = profiler_mod.hostTimeNs();
                defer if (self.in_prefill_profile_scope) {
                    self.prefill_profile.cpu_routing_ns += profiler_mod.hostTimeNs() -| cpu_rt_t0;
                };
                route.* = .{
                    .group_id = group_id,
                    .hist_boundary = h,
                    .elig_blocks = elig_blocks,
                };
                var scores_opt: ?[]const f32 = null;
                const rmode = self.config.sparse_router_mode;
                if (k_blk > 0 or self.config.one_softmax_bg_mode == .hier_adaptive) {
                    if (isQueryAwareRouter(rmode) and self.router_raw_scores != null and self.router_block_scores != null and self.bg_summary_kv != null) {
                        const mode_code = routerScoreModeCode(rmode);
                        const bg_bufs_r = try self.bg_summary_kv.?.layerBuffers(layer_idx);
                        const k_a_slice = switch (rmode) {
                            .candidate_exact_mass_oracle => (try self.oracle_exact_k.?.layerBuffers(layer_idx)).k_cache,
                            .quest_minmax, .quest_hybrid => (try self.bg_k_minmax.?.layerBuffers(layer_idx)).k_cache,
                            else => bg_bufs_r.k_cache,
                        };
                        const k_b_slice = switch (rmode) {
                            .quest_minmax, .quest_hybrid => (try self.bg_k_minmax.?.layerBuffers(layer_idx)).v_cache,
                            else => k_a_slice,
                        };
                        const lw_score: f32 = if (rmode == .candidate_exact_mass_oracle) 1.0 else -1.0;
                        // Row 0 of `q_tok` is strictly `q_a` (NEVER rows a+1 .. b-1)!
                        try self.kernels.encodeScoreBlocksQueryAware(
                            &enc,
                            q_tok,
                            k_a_slice,
                            k_b_slice,
                            BufferSlice.whole(&self.router_raw_scores.?),
                            BufferSlice.whole(&self.router_block_scores.?),
                            elig_blocks,
                            B,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            mode_code,
                            self.config.router_hybrid_alpha,
                            self.config.router_inv_temp,
                            lw_score,
                            false,
                        );
                        enc.end();
                        enc_active = false;
                        const r_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_layer_route");
                        self.recordCommandTiming(r_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                        cpu_rt_t0 = profiler_mod.hostTimeNs();

                        const rbs = try self.router_block_scores.?.asSliceMut(f32);
                        if (rmode != .candidate_exact_mass_oracle and elig_blocks > 1) {
                            const gamma: f32 = 0.85;
                            var bi: usize = elig_blocks - 1;
                            while (bi >= 1) : (bi -= 1) {
                                rbs[bi] += gamma * rbs[bi - 1];
                            }
                        }
                        if (use_qscore_consensus) {
                            for (0..elig_blocks) |bi| consensus_scores_all.?[bi] += rbs[bi];
                            qscore_all_layers += 1;
                            if (layer_idx >= min_router_layer) {
                                for (0..elig_blocks) |bi| consensus_scores_min.?[bi] += rbs[bi];
                                qscore_min_layers += 1;
                            }
                        }
                        scores_opt = rbs[0..elig_blocks];
                        route.exact_count = selectCausalGroupExactBlocks(
                            elig_blocks,
                            k_blk,
                            @intCast(self.config.p5_pin_sink_blocks),
                            rbs[0..elig_blocks],
                            &route.exact_blocks,
                        );
                    } else if (k_blk > 0) {
                        if (k_blk >= elig_blocks) {
                            route.exact_count = selectCausalGroupExactBlocks(elig_blocks, k_blk, @intCast(self.config.p5_pin_sink_blocks), null, &route.exact_blocks);
                        } else {
                            const targets_slice: []const u32 = if (rmode == .fixed_trace) blk_ft: {
                                if (is_final_subspan) {
                                    if (self.config.fixed_step_trace) |fst| {
                                        if (fst.len > 0) break :blk_ft fst[0];
                                    }
                                }
                                break :blk_ft self.config.fixed_recall_blocks;
                            } else self.config.oracle_target_blocks;
                            const nonq_mode: generation.SparseRouterMode = if (rmode == .lightning_indexer) .recent_eligible else rmode;
                            route.exact_count = selectBlocksNonQuery(
                                nonq_mode,
                                elig_blocks,
                                k_blk,
                                self.config.router_seed,
                                @intCast(group_id),
                                targets_slice,
                                &route.exact_blocks,
                            );
                        }
                    }
                }

                // Phase VI (P6-G1 `FF`/`BF`): equal-K required-block replacement strictly on query boundary
                // (`is_final_subspan`); earlier prefill microgroups stay unmodified on the exact `FM`/`BM` trajectory.
                if (is_final_subspan and self.config.phase6_oracle_intervention == .required_block_replace and self.config.oracle_required_blocks.len > 0 and k_blk > 0) {
                    var replaced: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                    const ires = try applyRequiredBlockReplaceIntervention(
                        route.exact_blocks[0..route.exact_count],
                        scores_opt,
                        elig_blocks,
                        k_blk,
                        @intCast(self.config.p5_pin_sink_blocks),
                        self.config.oracle_required_blocks,
                        self.config.oracle_strict_required_eligibility,
                        &replaced,
                    );
                    self.last_intervention_result = ires;
                    @memcpy(route.exact_blocks[0..ires.selected_count], replaced[0..ires.selected_count]);
                    route.exact_count = ires.selected_count;
                }

                // Under `.demote_to_bg_summary`, filter routed candidates to resident exact blocks BEFORE
                // building the disjoint background frontier so every evicted block is covered strictly once
                // by its resident summary in `bg_summary_kv` with ZERO stateless-halo replays!
                if (self.shouldDemoteCompressedKvMisses() and route.exact_count > 0) {
                    var filtered_exact: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                    const cur_blk = span_start / @max(B, 1);
                    const fres = filterResidentForBgDemotion(
                        route.exact_blocks[0..route.exact_count],
                        if (self.p5_cache_dir) |*dir| dir else null,
                        if (self.compressed_kv_index) |*idx| idx else null,
                        cur_blk,
                        &filtered_exact,
                        null,
                        null,
                        &self.gpu_stats,
                    );
                    @memcpy(route.exact_blocks[0..fres.resident_count], filtered_exact[0..fres.resident_count]);
                    route.exact_count = fres.resident_count;
                }

                // Build disjoint background summary frontier covering `[0, elig_blocks) \ exact_blocks` STRICTLY ONCE.
                if (self.config.one_softmax_bg_mode != .none and active_bg_ids_ptr != null and active_bg_lw_ptr != null) {
                    const all_ids = try active_bg_ids_ptr.?.asSliceMut(u32);
                    const all_lw = try active_bg_lw_ptr.?.asSliceMut(f32);
                    const layer_ids = all_ids[cur_full_ord * active_bg_stride ..][0..active_bg_stride];
                    const layer_lw = all_lw[cur_full_ord * active_bg_stride ..][0..active_bg_stride];
                    const fsum = try buildDisjointBgFrontierChecked(
                        self.config.one_softmax_bg_mode,
                        elig_blocks,
                        route.exact_blocks[0..route.exact_count],
                        scores_opt,
                        @intCast(self.config.bg_adaptive_top_m),
                        self.bg_tree_l1_base,
                        self.bg_tree_l2_base,
                        B,
                        self.config.bg_log_w_bias,
                        layer_ids,
                        layer_lw,
                    );
                    route.bg_count = fsum.frontier_len;
                    route.bg_unrefined = @intCast(fsum.frontier_len);
                    route.bg_use_indexed = (fsum.frontier_len > 0);
                }
                self.gpu_stats.p5_causal_prefill_route_evals += 1;
            } else if (self.shouldDemoteCompressedKvMisses() and elig_blocks > 0 and route.group_id == group_id and route.exact_count > 0) {
                const ev_cpu_t0 = profiler_mod.hostTimeNs();
                defer if (self.in_prefill_profile_scope) {
                    self.prefill_profile.cpu_routing_ns += profiler_mod.hostTimeNs() -| ev_cpu_t0;
                };
                // Sub-group continuation guard: if a mid-group block commit evicted any block in
                // `route.exact_blocks`, demote it strictly once into this layer's bg frontier.
                var any_evicted = false;
                for (route.exact_blocks[0..route.exact_count]) |blk| {
                    const still_res = if (self.p5_cache_dir) |*dir|
                        dir.lookup(blk).hit
                    else if (self.compressed_kv_index) |*idx|
                        idx.lookupSlot(blk) != null
                    else
                        false;
                    if (!still_res) {
                        any_evicted = true;
                        break;
                    }
                }
                if (any_evicted) {
                    var filtered_exact: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                    var missed_buf: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                    const cur_blk = span_start / @max(B, 1);
                    const fres = filterResidentForBgDemotion(
                        route.exact_blocks[0..route.exact_count],
                        if (self.p5_cache_dir) |*dir| dir else null,
                        if (self.compressed_kv_index) |*idx| idx else null,
                        cur_blk,
                        &filtered_exact,
                        null,
                        &missed_buf,
                        &self.gpu_stats,
                    );
                    @memcpy(route.exact_blocks[0..fres.resident_count], filtered_exact[0..fres.resident_count]);
                    route.exact_count = fres.resident_count;
                    if (fres.missed_count > 0 and active_bg_ids_ptr != null and active_bg_lw_ptr != null) {
                        const all_ids = try active_bg_ids_ptr.?.asSliceMut(u32);
                        const all_lw = try active_bg_lw_ptr.?.asSliceMut(f32);
                        const layer_ids = all_ids[cur_full_ord * active_bg_stride ..][0..active_bg_stride];
                        const layer_lw = all_lw[cur_full_ord * active_bg_stride ..][0..active_bg_stride];
                        const log_l0: f32 = @as(f32, @floatCast(@log(@as(f64, @floatFromInt(B))))) + self.config.bg_log_w_bias;
                        if (route.bg_count + fres.missed_count > active_bg_stride) return error.BufferTooSmall;
                        for (missed_buf[0..fres.missed_count]) |blk| {
                            layer_ids[route.bg_count] = blk;
                            layer_lw[route.bg_count] = log_l0;
                            route.bg_count += 1;
                        }
                        route.bg_unrefined = @intCast(route.bg_count);
                        route.bg_use_indexed = (route.bg_count > 0);
                    }
                }
            }
            if (is_final_subspan) {
                last_final_route = route.*;
            }

            // 4. Materialize THIS layer's exact historical recalls into `recall_kv[layer_idx]`.
            var recall_len_layer: usize = 0;
            if (elig_blocks > 0 and route.exact_count > 0 and self.recall_kv != null) {
                const n_exact = route.exact_count;
                recall_len_layer = n_exact * B;
                const rkv = &self.recall_kv.?;
                const rkv_bufs = try rkv.layerBuffers(layer_idx);
                const repr_mode = self.config.recall_repr_mode;

                if (repr_mode == .exact_kv_oracle and self.oracle_exact_k != null) {
                    const okv = &self.oracle_exact_k.?;
                    const ok_bufs = try okv.layerBuffers(layer_idx);
                    const blk_bytes = @as(u64, @intCast(B * kv_dim)) * @sizeOf(f32);
                    for (0..n_exact) |dst_slot| {
                        const blk: usize = route.exact_blocks[dst_slot];
                        if ((blk + 1) * B > okv.capacity) continue;
                        const src_off = @as(u64, @intCast(blk)) * blk_bytes;
                        const dst_off = @as(u64, @intCast(dst_slot)) * blk_bytes;
                        try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(ok_bufs.k_cache.buffer, ok_bufs.k_cache.offset + src_off), BufferSlice.at(rkv_bufs.k_cache.buffer, rkv_bufs.k_cache.offset + dst_off), B, kv_dim);
                        try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(ok_bufs.v_cache.buffer, ok_bufs.v_cache.offset + src_off), BufferSlice.at(rkv_bufs.v_cache.buffer, rkv_bufs.v_cache.offset + dst_off), B, kv_dim);
                    }
                    enc.memoryBarrier();
                } else {
                    var fallback_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                    var fallback_dst_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                    var n_fallback: usize = 0;

                    const demote_mode = self.shouldDemoteCompressedKvMisses();
                    if (repr_mode == .compressed_kv_int8 and self.compressed_kv_i8 != null and (self.p5_cache_dir != null or self.compressed_kv_index != null) and self.p5_layer_ckv_src_slots != null and self.p5_layer_ckv_dst_slots != null) {
                        const all_src = try self.p5_layer_ckv_src_slots.?.asSliceMut(u32);
                        const all_dst = try self.p5_layer_ckv_dst_slots.?.asSliceMut(u32);
                        const src_slots = all_src[cur_full_ord * ckv_stride ..][0..ckv_stride];
                        const dst_slots_i8 = all_dst[cur_full_ord * ckv_stride ..][0..ckv_stride];
                        var n_hits: usize = 0;
                        const cur_blk = span_start / @max(B, 1);
                        const cur_step_u64: u64 = @intCast(span_start);
                        for (0..n_exact) |dst_slot| {
                            const blk = route.exact_blocks[dst_slot];
                            const hit_slot_opt: ?u32 = if (self.p5_cache_dir) |*dir| blk_l: {
                                // Under demote_mode, residency lookup was already recorded in Step 3.
                                const lres = if (demote_mode) dir.lookup(blk) else dir.recordLookup(blk, cur_blk, true);
                                if (lres.hit and lres.slot != null) {
                                    _ = dir.recordCausalSalience(cur_step_u64, blk, 1.0, false) catch {};
                                    break :blk_l lres.slot.?;
                                }
                                break :blk_l null;
                            } else self.compressed_kv_index.?.lookupSlot(blk);

                            if (hit_slot_opt) |cslot| {
                                src_slots[n_hits] = cslot;
                                dst_slots_i8[n_hits] = @intCast(dst_slot);
                                n_hits += 1;
                                self.gpu_stats.compressed_kv_hits += 1;
                            } else if (!demote_mode) {
                                fallback_blocks[n_fallback] = blk;
                                fallback_dst_slots[n_fallback] = @intCast(dst_slot);
                                n_fallback += 1;
                                self.gpu_stats.compressed_kv_misses += 1;
                                self.gpu_stats.compressed_kv_fallback_blocks += 1;
                            }
                        }
                        if (n_hits > 0) {
                            const ckv = &self.compressed_kv_i8.?;
                            const ckv_bufs = try ckv.layerBuffers(layer_idx);
                            const slot_byte_off = @as(u64, @intCast(cur_full_ord * ckv_stride)) * @sizeOf(u32);
                            try self.kernels.encodeDequantizeKvBlocksI8ToF32(
                                &enc,
                                ckv_bufs.k_cache,
                                ckv_bufs.v_cache,
                                ckv_bufs.k_scales.?,
                                ckv_bufs.v_scales.?,
                                BufferSlice.at(&self.p5_layer_ckv_src_slots.?, slot_byte_off),
                                BufferSlice.at(&self.p5_layer_ckv_dst_slots.?, slot_byte_off),
                                rkv_bufs.k_cache,
                                rkv_bufs.v_cache,
                                n_hits,
                                B,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                            );
                            enc.memoryBarrier();
                        }
                    } else if (!demote_mode) {
                        for (0..n_exact) |dst_slot| {
                            fallback_blocks[n_fallback] = route.exact_blocks[dst_slot];
                            fallback_dst_slots[n_fallback] = @intCast(dst_slot);
                            n_fallback += 1;
                            if (repr_mode == .compressed_kv_int8) {
                                self.gpu_stats.compressed_kv_misses += 1;
                                self.gpu_stats.compressed_kv_fallback_blocks += 1;
                            }
                        }
                    }

                    if (n_fallback > 0) {
                        // Flush current CB before mutating shared `recall_tok_buf` so earlier layers have zero host-write race.
                        enc.end();
                        enc_active = false;
                        const fb_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_fb_flush");
                        self.recordCommandTiming(fb_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                        try self.encodeStatelessHaloFallbackBlocks(&enc, fallback_blocks[0..n_fallback], fallback_dst_slots[0..n_fallback]);
                        // P5-G3: If causal salience policy is active, admit missed blocks after materialization!
                        if (self.p5_cache_dir) |*dir| {
                            if (dir.config.policy == .causal_salience_coverage and self.compressed_kv_i8 != null) {
                                enc.end();
                                enc_active = false;
                                const fbm_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g3_fb_salience_sync");
                                self.recordCommandTiming(fbm_sample, true, 1);
                                cmd.deinit();
                                const cur_step_u64: u64 = @intCast(span_start);
                                for (0..n_fallback) |fi| {
                                    const sres = dir.recordCausalSalience(cur_step_u64, fallback_blocks[fi], 1.0, true) catch continue;
                                    if (sres.admitted_on_miss and sres.slot != null) {
                                        try self.quantizeSingleBlockToCompressedKvSlot(&self.recall_kv.?, @as(usize, fallback_dst_slots[fi]) * B, 0, sres.slot.?);
                                        self.gpu_stats.p5_cache_salience_admissions += 1;
                                        self.compressed_kv_i8.?.len = dir.used_slots * B;
                                    }
                                }
                                cmd = try self.device.beginCommandBuffer();
                                enc = try cmd.beginComputeEncoderConcurrent();
                                enc_active = true;
                            }
                        }
                    }
                }
            }

            // 5. ONE global FP32 online-softmax pass across all 4 causal key regions!
            const bg_kv_bufs = try self.bg_summary_kv.?.layerBuffers(layer_idx);
            const rkv_k = if (recall_len_layer > 0) (try self.recall_kv.?.layerBuffers(layer_idx)).k_cache else ring_bufs.k_cache;
            const rkv_v = if (recall_len_layer > 0) (try self.recall_kv.?.layerBuffers(layer_idx)).v_cache else ring_bufs.v_cache;
            const bg_cnt_layer: usize = if (elig_blocks > 0) route.bg_count else 0;
            const layer_lw_slice = BufferSlice.at(active_bg_lw_ptr.?, @as(u64, @intCast(cur_full_ord * active_bg_stride)) * @sizeOf(f32));
            const layer_ids_slice = BufferSlice.at(active_bg_ids_ptr.?, @as(u64, @intCast(cur_full_ord * active_bg_stride)) * @sizeOf(u32));

            try self.kernels.encodeCausalSdpaGroupFrontier(
                &enc,
                q_tok,
                k_pref,
                v_pref,
                rkv_k,
                rkv_v,
                ring_bufs.k_cache,
                ring_bufs.v_cache,
                bg_kv_bufs.k_cache,
                bg_kv_bufs.v_cache,
                layer_lw_slice,
                layer_ids_slice,
                attn_ctx,
                m,
                r_1,
                recall_len_layer,
                bg_cnt_layer,
                c_1,
                chunk_start,
                span_start,
                h,
                ring_cap,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
            );
            enc.memoryBarrier();
            if (bg_cnt_layer > 0) {
                self.gpu_stats.p5_causal_prefill_bg_dispatches += 1;
                self.gpu_stats.one_softmax_bg_dispatches += 1;
                self.gpu_stats.one_softmax_bg_chunks_attended += route.bg_unrefined;
            }

            if (is_final_subspan) {
                if (self.g1_step_probe) |g1p| {
                    if (g1p.buf) |*gbuf| {
                        if (g1p.slotForLayer(layer_idx)) |sl| {
                            const last_row = m - 1;
                            const last_pos = span_end - 1;
                            const pref_chunk = (last_pos / c_1) - chunk_start;
                            const pref_row_off = @as(u64, @intCast(pref_chunk * r_1 * kv_dim)) * @sizeOf(f32);
                            try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(q_tok, last_row, q_dim), BufferSlice.at(gbuf, sl.q_off), 1, q_dim);
                            try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&sub_arena, layout.k_pref + pref_row_off), BufferSlice.at(gbuf, sl.k_pref_off), r_1, kv_dim);
                            try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&sub_arena, layout.v_pref + pref_row_off), BufferSlice.at(gbuf, sl.v_pref_off), r_1, kv_dim);
                            try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(attn_ctx, last_row, q_dim), BufferSlice.at(gbuf, sl.attn_ctx_off), 1, q_dim);
                            enc.memoryBarrier();
                            g1p.captured_step_pos = last_pos;
                            g1p.captured_is_prefill = true;
                            g1p.captured_is_dense = false;
                            g1p.captured_hist_boundary = h;
                            g1p.captured_elig_blocks = elig_blocks;
                            if (route.exact_count > 0) {
                                @memcpy(g1p.captured_layer_selected_blocks[sl.slot_idx][0..route.exact_count], route.exact_blocks[0..route.exact_count]);
                            }
                            g1p.captured_layer_selected_counts[sl.slot_idx] = route.exact_count;
                            g1p.captured_layer_bg_counts[sl.slot_idx] = bg_cnt_layer;
                            g1p.has_capture = true;
                        }
                    }
                }
            }

            // 6. Output gate + W_o + residual + FFN
            if (has_gate) {
                const gdn_lib = sub_lin.gdn orelse return error.LibraryLoadFailed;
                try gdn_lib.encodeAttnOutputGate(&enc, attn_ctx, BufferSlice.at(&sub_arena, layout.attn_gate), m * q_dim);
                enc.memoryBarrier();
            }
            try sub_lin.encodeLinear(&enc, attn_ctx, lw.w_o, null, sub_out, m, d, q_dim);
            enc.memoryBarrier();
            if (use_tok_nax_f16) {
                const ik = sub_lin.int8.?;
                const x_f16 = sub_lin.f16_scratch.?;
                try self.kernels.encodeResidualAddRmsNormToF16(&enc, tok_in, sub_out, lw.ffn_norm, mid, x_f16, m, d, cfg.norm_eps);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, ffn_gate, m, cfg.d_ff, d);
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, ffn_up, m, cfg.d_ff, d);
                self.gpu_stats.int8_nax_f16_dispatches += 2;
                enc.memoryBarrier();
                try self.kernels.encodeSiluMulToF16(&enc, ffn_gate, ffn_up, x_f16, m * cfg.d_ff);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(&enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, sub_out, m, d, cfg.d_ff);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();
            } else {
                try self.kernels.encodeResidualAddRmsNorm(&enc, tok_in, sub_out, lw.ffn_norm, mid, normed, m, d, cfg.norm_eps);
                enc.memoryBarrier();
                try sub_lin.encodeLinear(&enc, normed, lw.w_gate, null, ffn_gate, m, cfg.d_ff, d);
                try sub_lin.encodeLinear(&enc, normed, lw.w_up, null, ffn_up, m, cfg.d_ff, d);
                enc.memoryBarrier();
                try self.kernels.encodeSiluMul(&enc, ffn_gate, ffn_up, ffn_gate, m * cfg.d_ff);
                enc.memoryBarrier();
                try sub_lin.encodeLinear(&enc, ffn_gate, lw.w_down, null, sub_out, m, d, cfg.d_ff);
                enc.memoryBarrier();
            }
            try self.kernels.encodeResidualAdd(&enc, mid, sub_out, tok_out, m * d);
            enc.memoryBarrier();

            if (is_final_subspan) {
                if (self.state_probe) |probe| {
                    if (probe.buf) |*pbuf| {
                        if (probe.slotForLayer(layer_idx)) |sl| {
                            const last_row = m - 1;
                            try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(tok_in, last_row, d), BufferSlice.at(pbuf, sl.hidden_in_off), 1, d);
                            try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(attn_ctx, last_row, q_dim), BufferSlice.at(pbuf, sl.attn_ctx_off), 1, q_dim);
                            try encodeCopyFloats(self.kernels, &enc, sliceRowOffset(tok_out, last_row, d), BufferSlice.at(pbuf, sl.layer_out_off), 1, d);
                            enc.memoryBarrier();
                            probe.captured_step_pos = span_end - 1;
                            probe.has_capture = true;
                        }
                    }
                }
            }

            // 7. Commit newly completed blocks `[blk_begin, blk_end)` for THIS layer AFTER consumption (strictly disjoint from `[0, h)`!).
            if (n_new_blks > 0) {
                const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else self.bg_summary_kv.?.capacity;
                if (blk_begin < l0_cap) {
                    const commit_blks = @min(n_new_blks, l0_cap - blk_begin);
                    if (self.bg_k_minmax) |*mm| {
                        const mm_bufs = try mm.layerBuffers(layer_idx);
                        try self.kernels.encodeSummarizeKvBlocksMinMax(
                            &enc,
                            ring_bufs.k_cache,
                            ring_bufs.v_cache,
                            bg_kv_bufs.k_cache,
                            bg_kv_bufs.v_cache,
                            mm_bufs.k_cache,
                            mm_bufs.v_cache,
                            blk_begin * B,
                            blk_begin,
                            commit_blks,
                            B,
                            ring_cap,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                        );
                    } else {
                        try self.kernels.encodeSummarizeKvBlocks(
                            &enc,
                            ring_bufs.k_cache,
                            ring_bufs.v_cache,
                            bg_kv_bufs.k_cache,
                            bg_kv_bufs.v_cache,
                            blk_begin * B,
                            blk_begin,
                            commit_blks,
                            B,
                            ring_cap,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                        );
                    }
                    enc.memoryBarrier();
                    if (self.bg_tree_l1_base > 0) {
                        for (blk_begin..blk_begin + commit_blks) |blk_id| {
                            if ((blk_id + 1) % BG_TREE_FANOUT == 0) {
                                const l1_id = blk_id / BG_TREE_FANOUT;
                                try self.kernels.encodeSummarizeKvBlocks(&enc, bg_kv_bufs.k_cache, bg_kv_bufs.v_cache, bg_kv_bufs.k_cache, bg_kv_bufs.v_cache, l1_id * BG_TREE_FANOUT, self.bg_tree_l1_base + l1_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                enc.memoryBarrier();
                                if (self.bg_tree_l2_base > 0 and ((l1_id + 1) % BG_TREE_FANOUT == 0)) {
                                    const l2_id = l1_id / BG_TREE_FANOUT;
                                    try self.kernels.encodeSummarizeKvBlocks(&enc, bg_kv_bufs.k_cache, bg_kv_bufs.v_cache, bg_kv_bufs.k_cache, bg_kv_bufs.v_cache, self.bg_tree_l1_base + l2_id * BG_TREE_FANOUT, self.bg_tree_l2_base + l2_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                    enc.memoryBarrier();
                                    if (self.bg_tree_l3_base > 0 and ((l2_id + 1) % BG_TREE_FANOUT == 0)) {
                                        const l3_id = l2_id / BG_TREE_FANOUT;
                                        try self.kernels.encodeSummarizeKvBlocks(&enc, bg_kv_bufs.k_cache, bg_kv_bufs.v_cache, bg_kv_bufs.k_cache, bg_kv_bufs.v_cache, self.bg_tree_l2_base + l3_id * BG_TREE_FANOUT, self.bg_tree_l3_base + l3_id, 1, BG_TREE_FANOUT, 0, cfg.n_kv_heads, cfg.head_dim);
                                        enc.memoryBarrier();
                                    }
                                }
                            }
                        }
                    }
                }
                if (span_ckv_write_slots) |slot_slice| {
                    const ckv = &self.compressed_kv_i8.?;
                    const ckv_bufs = try ckv.layerBuffers(layer_idx);
                    try self.kernels.encodeQuantizeKvBlocksI8Checked(
                        &enc,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        slot_slice,
                        ckv_bufs.k_cache,
                        ckv_bufs.v_cache,
                        ckv_bufs.k_scales.?,
                        ckv_bufs.v_scales.?,
                        blk_begin * B,
                        n_new_blks,
                        B,
                        ring_cap,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        self.compressed_kv_index.?.slot_cap,
                    );
                    enc.memoryBarrier();
                }
                if (self.p5RouterActive() and self.p5_blk_readback_k != null and self.p5_blk_readback_v != null and n_new_blks <= self.p5_blk_readback_cap) {
                    const dst_off = @as(u64, @intCast(cur_full_ord * self.p5_blk_readback_cap * B * kv_dim)) * @sizeOf(f32);
                    try self.kernels.encodeKvRingUnpackHalo(
                        &enc,
                        ring_bufs.k_cache,
                        ring_bufs.v_cache,
                        BufferSlice.at(&self.p5_blk_readback_k.?, dst_off),
                        BufferSlice.at(&self.p5_blk_readback_v.?, dst_off),
                        n_new_blks * B,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        blk_begin * B,
                        ring_cap,
                    );
                    enc.memoryBarrier();
                }
            }
        }

        if (is_final_subspan) {
            const last_h = if (dec0_layers % 2 == 1) h_tok_a else h_tok_b;
            const dec_lin = self.decodeLinearContext();
            try self.kernels.encodeRmsNorm(&enc, sliceRowOffset(last_h, m - 1, d), stack.finalNorm(), self.activeTokenRecSlice(), 1, d, cfg.norm_eps);
            enc.memoryBarrier();
            try dec_lin.encodeLinear(&enc, self.activeTokenRecSlice(), self.weights.lmHeadWeight(), null, BufferSlice.whole(&self.logits_readback), 1, cfg.vocab_size, d_0_dec);
            enc.memoryBarrier();
            try self.encodeGreedyArgmaxToSlot(&enc, 0);
            if ((span_end % c_1) > 0) {
                self.dec_kv[0].len = r_1;
                const last_u_off = u_l1_off + @as(u64, @intCast((num_chunks - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(&sub_arena, last_u_off), self.activeConvSlice(0), r_1, d_0_dec);
            }
        }

        enc.end();
        enc_active = false;
        const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_causal_group");
        self.recordCommandTiming(sample, true, 1);
        self.commitPendingCompressedKvWrites();

        // P5-G3: Commit newly completed post-RoPE blocks into per-layer extrema trees & bounded cache policy directory.
        if (n_new_blks > 0) {
            if (self.p5RouterActive() and n_new_blks <= self.p5_blk_readback_cap) {
                const tree_t0 = profiler_mod.hostTimeNs();
                try self.commitP5ExtremaBlocksFromStaging(n_new_blks);
                if (self.in_prefill_profile_scope) {
                    self.prefill_profile.cpu_routing_ns += profiler_mod.hostTimeNs() -| tree_t0;
                }
            }
            if (self.p5_cache_dir != null) {
                for (blk_begin..blk_end) |blk_id| {
                    const blk_step: u64 = @intCast((blk_id + 1) * B - 1);
                    if (try self.planP5CacheSingleBlockIngest(blk_id, blk_step)) |dst_slot| {
                        try self.quantizeSingleBlockToCompressedKvSlot(&self.swa_kv, blk_id * B, ring_cap, dst_slot);
                    }
                }
            }
        }

        self.swa_tokens_written = span_end;
        skv.len = @min(span_end, W + 1);
        self.active_dec0_chunk_idx = span_end / c_1;
        self.counters.decoder_local_steps[0] += @intCast(total_pref_rows + m);
        if (n_new_blks > 0 and self.bg_summary_kv != null) {
            const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else self.bg_summary_kv.?.capacity;
            self.bg_blocks_written = @min(@max(self.bg_blocks_written, blk_end), l0_cap);
            self.bg_summary_kv.?.len = self.bg_blocks_written;
            if (self.bg_k_minmax) |*mm| mm.len = self.bg_blocks_written;
        }
        if (self.oracle_exact_k) |*ok| {
            ok.len = @min(span_end, ok.capacity);
        }

        if (is_final_subspan) {
            const fin_cpu_t0 = profiler_mod.hostTimeNs();
            defer if (self.in_prefill_profile_scope) {
                self.prefill_profile.cpu_routing_ns += profiler_mod.hostTimeNs() -| fin_cpu_t0;
            };
            if (last_full_layer_idx != null and elig_blocks > 0) {
                var final_blocks: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                var final_count: usize = 0;
                if (use_qscore_consensus and (qscore_min_layers > 0 or qscore_all_layers > 0)) {
                    const c_scores = if (qscore_min_layers > 0) consensus_scores_min.? else consensus_scores_all.?;
                    final_count = selectCausalGroupExactBlocks(
                        elig_blocks,
                        k_blk,
                        @intCast(self.config.p5_pin_sink_blocks),
                        c_scores,
                        &final_blocks,
                    );
                    if (self.config.phase6_oracle_intervention == .required_block_replace and self.config.oracle_required_blocks.len > 0) {
                        var replaced_c: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                        const ires_c = try applyRequiredBlockReplaceIntervention(
                            final_blocks[0..final_count],
                            c_scores[0..elig_blocks],
                            elig_blocks,
                            k_blk,
                            @intCast(self.config.p5_pin_sink_blocks),
                            self.config.oracle_required_blocks,
                            self.config.oracle_strict_required_eligibility,
                            &replaced_c,
                        );
                        self.last_intervention_result = ires_c;
                        @memcpy(final_blocks[0..ires_c.selected_count], replaced_c[0..ires_c.selected_count]);
                        final_count = ires_c.selected_count;
                    }
                } else if (use_p5_consensus and (p5_min_layers > 0 or p5_all_layers > 0)) {
                    const c_votes = if (p5_min_layers > 0) consensus_votes_min.? else consensus_votes_all.?;
                    const target_k = @min(
                        if (p5_min_layers > 0) p5_min_max_k else p5_all_max_k,
                        @min(self.p5EffectiveAdaptiveKMax(), elig_blocks),
                    );
                    final_count = selectConsensusBlocksByVotes(
                        c_votes,
                        elig_blocks,
                        target_k,
                        @intCast(self.config.p5_pin_sink_blocks),
                        &final_blocks,
                    );
                    if (self.config.phase6_oracle_intervention == .required_block_replace and self.config.oracle_required_blocks.len > 0 and target_k > 0) {
                        const vote_scores = try self.allocator.alloc(f32, elig_blocks);
                        defer self.allocator.free(vote_scores);
                        for (0..elig_blocks) |bi| vote_scores[bi] = @floatFromInt(c_votes[bi]);
                        var replaced_p5c: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);
                        const ires_p5c = try applyRequiredBlockReplaceIntervention(
                            final_blocks[0..final_count],
                            vote_scores,
                            elig_blocks,
                            target_k,
                            @intCast(self.config.p5_pin_sink_blocks),
                            self.config.oracle_required_blocks,
                            self.config.oracle_strict_required_eligibility,
                            &replaced_p5c,
                        );
                        self.last_intervention_result = ires_p5c;
                        @memcpy(final_blocks[0..ires_p5c.selected_count], replaced_p5c[0..ires_p5c.selected_count]);
                        final_count = ires_p5c.selected_count;
                    }
                } else if (last_final_route.group_id == group_id) {
                    final_blocks = last_final_route.exact_blocks;
                    final_count = last_final_route.exact_count;
                }

                // Pure residency filter (zero extra stats increments) so `activeRecallBlocks()`
                // never reports evicted blocks as exact KV under `.demote_to_bg_summary`.
                if (self.shouldDemoteCompressedKvMisses() and final_count > 0) {
                    var res_cnt: usize = 0;
                    for (final_blocks[0..final_count]) |blk| {
                        const is_res = if (self.p5_cache_dir) |*dir|
                            dir.lookup(blk).hit
                        else if (self.compressed_kv_index) |*idx|
                            idx.lookupSlot(blk) != null
                        else
                            false;
                        if (is_res) {
                            final_blocks[res_cnt] = blk;
                            res_cnt += 1;
                        }
                    }
                    final_count = res_cnt;
                }

                self.last_used_recall_blocks = final_blocks;
                self.last_used_recall_count = final_count;
                self.last_eligible_blocks = elig_blocks;
                if (self.config.sparse_router_mode == .fixed_trace and self.config.fixed_step_trace != null) {
                    self.fixed_step_trace_cursor = 1;
                }
                if (!self.isDenseExactDecode()) {
                    self.pending_recall_blocks = final_blocks;
                    self.pending_recall_count = final_count;
                    self.resident_recall_count = 0;
                    self.recall_kv_dirty = (final_count > 0);
                }
            } else {
                self.last_used_recall_count = 0;
                self.last_eligible_blocks = 0;
                if (!self.isDenseExactDecode()) {
                    self.pending_recall_count = 0;
                    self.resident_recall_count = 0;
                    self.recall_kv_dirty = false;
                }
            }
            self.emitMemoryPhase(.prefill_high_water_tile);
        }
        if (!exact_token_route) {
            self.causal_routes_invalidated_by_decode = false;
        }
    }

    /// Preloads the active open chunk's `dec_kv[0]` prefix when ending on an exact `c_1` boundary,
    /// without touching `swa_kv`, `activeTokenRecSlice`, or `logits_readback`.
    fn preloadDec0PrefixBoundary(self: *MetalSession, enc: *ComputeEncoder) RuntimeError!void {
        const cfg = &self.weights.config;
        const r_1 = cfg.prefix_lens[0];
        const c_1 = cfg.chunk_sizes[0];
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const dec_lin = self.decodeLinearContext();
        const local_out_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);

        self.dec_kv[0].reset();
        const conv_out = self.activeConvSlice(0);
        try dec_lin.encodeConverter(enc, self.activeRecSlice(0), self.weights.converter(0), conv_out, 1, d_model, r_1, d_0_dec);
        enc.memoryBarrier();
        self.counters.converter_invocations[0] += 1;

        try encodeTransformerStackAtPosWithRope(
            dec_lin,
            enc,
            cfg,
            self.weights.decoder(0),
            self.decode_layout.tf,
            &self.decode_arena,
            &self.dec_kv[0],
            null,
            conv_out,
            local_out_slice,
            r_1,
            self.active_dec0_chunk_idx * c_1,
            cfg.dec_nope_mask[0],
            .{},
        );
        self.counters.decoder_local_steps[0] += @intCast(r_1);
    }

    /// Incrementally ingests an arbitrary-length span `tokens` under P5-G2 causal hierarchical prefill.
    /// Splits at absolute `k * Q` microgroup boundaries and advances encoders + `dec[L-1..1]` strictly
    /// causally, guaranteeing parity across monolithic `prefill`, arbitrary `stepPrefillChunk(1/7/16/63/64)`,
    /// and streamed `.hier_gen` `appendTokens`.
    fn ingestCausalHierSpan(
        self: *MetalSession,
        tokens: []const u32,
        phase: IngestPhase,
        finalize_logits: bool,
    ) RuntimeError!void {
        if (tokens.len == 0) return;
        const cfg = &self.weights.config;
        const c_1 = cfg.chunk_sizes[0];
        const d_model = cfg.d_model;
        const Q: usize = @intCast(self.effective_prefill_group_q);

        const pos0 = self.swa_tokens_written;
        const pos1 = pos0 + tokens.len;
        const c_start = pos0 / c_1;
        const c_end_incl = (pos1 - 1) / c_1;
        const n_chunks = c_end_incl - c_start + 1;

        const r0 = self.open_tokens_len;
        const total_avail = r0 + tokens.len;
        const k_full = total_avail / c_1;
        const new_r0 = total_avail % c_1;

        // Validate lower-encoder weights fail-closed BEFORE mutating any session state.
        if (k_full > 0) {
            _ = try self.weights.encEmbed();
            _ = try self.weights.chunker(0);
            _ = try self.weights.encoder(0);
            if (cfg.num_levels > 1) {
                var rem_units = k_full;
                for (1..cfg.num_levels) |lvl| {
                    const tot_l = self.open_enc_counts[lvl] + rem_units;
                    const full_l = tot_l / cfg.chunk_sizes[lvl];
                    if (full_l > 0) {
                        _ = try self.weights.chunker(lvl);
                        _ = try self.weights.encoder(lvl);
                    }
                    rem_units = full_l;
                }
            }
        }

        if (self.effective_sparse_recall_k > 0) {
            try self.history_tokens.appendSlice(self.allocator, tokens);
        }

        // 1. Collect `cond_l1` for all chunks `[c_start .. c_end_incl]` while batching all `k_full`
        //    completed `c_1` rollovers into O(1) Metal CommandBuffers (`MAX_ROLLOVERS_PER_CB = 2048`)
        //    with explicit `memoryBarrier()` between consecutive rollovers and zero per-chunk sync waits.
        var span_cond_buf = try self.device.allocPrivate(n_chunks * d_model * @sizeOf(f32));
        defer span_cond_buf.deinit();
        const span_cond_slot = if (self.memory_hook != null) pushTransientBuf(&self.active_transient_scratch, &span_cond_buf) else null;
        defer popTransientBuf(&self.active_transient_scratch, span_cond_slot);

        {
            var span_tok_buf: ?Buffer = null;
            defer if (span_tok_buf) |*b| b.deinit();
            var span_tok_slot: ?usize = null;
            defer popTransientBuf(&self.active_transient_staging, span_tok_slot);

            var roll_tok_buf: *const Buffer = &self.token_staging;
            if (k_full > 0) {
                const n_full_toks = k_full * c_1;
                if (n_full_toks <= self.token_staging_cap) {
                    const dst = try self.token_staging.asSliceMut(u32);
                    if (r0 > 0) @memcpy(dst[0..r0], self.open_tokens[0..r0]);
                    @memcpy(dst[r0..n_full_toks], tokens[0 .. n_full_toks - r0]);
                } else {
                    span_tok_buf = try self.device.allocShared(n_full_toks * @sizeOf(u32));
                    if (self.memory_hook != null) {
                        span_tok_slot = pushTransientBuf(&self.active_transient_staging, &span_tok_buf.?);
                    }
                    const dst = try span_tok_buf.?.asSliceMut(u32);
                    if (r0 > 0) @memcpy(dst[0..r0], self.open_tokens[0..r0]);
                    @memcpy(dst[r0..n_full_toks], tokens[0 .. n_full_toks - r0]);
                    roll_tok_buf = &span_tok_buf.?;
                }
            }

            if (phase == .prefill) {
                self.emitMemoryPhase(.prefill_alloc);
            }

            const roll_t0 = profiler_mod.hostTimeNs();
            defer if (self.in_prefill_profile_scope) {
                self.prefill_profile.encoder_rollover_ns += profiler_mod.hostTimeNs() -| roll_t0;
            };
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            var enc_active = true;
            errdefer if (enc_active) enc.end();

            // Record initial chunk `c_start`'s conditioning vector from `activeRecSlice(0)`.
            try encodeCopyFloats(self.kernels, &enc, self.activeRecSlice(0), BufferSlice.whole(&span_cond_buf), 1, d_model);
            var cur_chunk = c_start;

            const MAX_ROLLOVERS_PER_CB: usize = 2048;
            for (0..k_full) |ri| {
                if (ri > 0 and (ri % MAX_ROLLOVERS_PER_CB) == 0) {
                    enc.end();
                    enc_active = false;
                    const batch_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_enc_roll_sync");
                    self.recordCommandTiming(batch_sample, phase == .prefill, 1);
                    cmd.deinit();
                    cmd = try self.device.beginCommandBuffer();
                    enc = try cmd.beginComputeEncoderConcurrent();
                    enc_active = true;
                }
                enc.memoryBarrier();
                const tok_off = @as(u64, @intCast(ri * c_1)) * @sizeOf(u32);
                try self.encodeRolloverChunkEncodersOnlyFromSlice(&cmd, &enc, BufferSlice.at(roll_tok_buf, tok_off), phase);
                cur_chunk += 1;
                if (cur_chunk <= c_end_incl) {
                    enc.memoryBarrier();
                    const dst_off = @as(u64, @intCast((cur_chunk - c_start) * d_model)) * @sizeOf(f32);
                    try encodeCopyFloats(self.kernels, &enc, self.activeRecSlice(0), BufferSlice.at(&span_cond_buf, dst_off), 1, d_model);
                }
            }

            if (k_full == 0) {
                @memcpy(self.open_tokens[r0 .. r0 + tokens.len], tokens);
            } else if (new_r0 > 0) {
                @memcpy(self.open_tokens[0..new_r0], tokens[tokens.len - new_r0 ..]);
            }
            self.open_tokens_len = new_r0;
            self.counters.tokens_ingested += @intCast(tokens.len);

            enc.end();
            enc_active = false;
            const end_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_enc_span");
            self.recordCommandTiming(end_sample, phase == .prefill, 1);
        }

        // 2. Run `dec[0]` in strictly causal absolute microgroup subspans `[cur, min(body_end, (cur/Q + 1)*Q))`.
        //    Only `.causal_group_frontier_boundary_exact` runs token `pos1 - 1` as an isolated exact-query step;
        //    strict `.causal_group_frontier` uses the absolute group-start frontier on every token including `T-1`.
        const split_final_exact = finalize_logits and self.effective_prefill_mode.usesBoundaryExactFinalToken();
        const body_end: usize = if (split_final_exact) pos1 - 1 else pos1;
        var cur = pos0;
        while (cur < body_end) {
            const g_end = ((cur / Q) + 1) * Q;
            const sub_end = @min(body_end, g_end);
            const is_last_sub = finalize_logits and !split_final_exact and (sub_end == pos1);
            try self.runCausalHierDec0Subspan(
                tokens[cur - pos0 .. sub_end - pos0],
                cur,
                BufferSlice.whole(&span_cond_buf),
                c_start,
                is_last_sub,
                false,
            );
            cur = sub_end;
        }
        if (split_final_exact) {
            const last_pos = pos1 - 1;
            try self.runCausalHierDec0Subspan(
                tokens[last_pos - pos0 .. pos1 - pos0],
                last_pos,
                BufferSlice.whole(&span_cond_buf),
                c_start,
                true,
                true,
            );
        }

        // 3. If finalizing on an exact `c_1` boundary, preload next chunk's `dec_kv[0]` prefix.
        if (finalize_logits) {
            self.dec0_prefix_pending = false;
        }
        if (finalize_logits and (pos1 % c_1 == 0)) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try self.preloadDec0PrefixBoundary(&enc);
                enc.end();
            }
            const p_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_dec0_boundary");
            self.recordCommandTiming(p_sample, phase == .prefill, 1);
        }
        if (phase == .prefill and finalize_logits) {
            self.emitMemoryPhase(.post_prefill_pre_release);
        }
    }

    /// Arbitrary-length hierarchical GPU prefill under Convention P (PHOTON_SPEC §5.1).
    /// Batches the entire bottom-up encoder prefill AND open-chunk top-down decoder initialization
    /// into ONE Metal command buffer (`<= 2`).
    pub fn prefill(self: *MetalSession, prompt: []const u32) RuntimeError!void {
        const rmode = self.config.sparse_router_mode;
        if (self.config.phase5_oracle_mode == .none and !self.isCausalHierPrefill() and
            self.effective_sparse_recall_k > 0 and ((isQueryAwareRouter(rmode) and rmode != .candidate_exact_mass_oracle) or rmode == .fixed_trace) and
            self.config.mode == .rec_gen and self.effective_swa_window > 0 and prompt.len > self.effective_swa_window + 32)
        {
            const tail: usize = 8;
            try self.prefillCore(prompt[0 .. prompt.len - tail], false, null, 0, null);
            const saved_interval = self.config.router_refresh_interval;
            self.config.router_refresh_interval = 1_000_000;
            defer self.config.router_refresh_interval = saved_interval;
            for (prompt[prompt.len - tail ..]) |tok| {
                _ = try self.stepForcedToken(tok);
            }
            return;
        }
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
        const use_indexer_recall = self.usesLightningIndexer();
        const prefill_num_metas: usize = if (total_pos > 0) ((total_pos - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = total_pos / meta_size;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and plan.q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, cfg.local_swa_window)
        else
            0;
        const use_recall_prefill = use_swa_prefill and use_indexer_recall and (prefill_max_elig > 0);
        const capture_top_scores = use_indexer_recall and (plan.q_counts[num_levels] > 0) and (use_recall_prefill or inj >= 2);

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
        if (self.weights.precision == .i8_row_f16) {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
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
            .gdn = self.gdnLib(),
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

            const dec0_mask_mm: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
            prefill_recall_kv = try MetalKvCache.initCompact(self.device, cfg.decLayersAt(0), dec0_mask_mm, cfg.n_kv_heads, cfg.head_dim, prefill_max_elig * meta_size);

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
            try self.encodeDecEmbedLookup(
                &enc,
                BufferSlice.whole(&virtual_tok_buf.?),
                e_dec_slice,
                total_pos,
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
                    if (!prkv.hasLayer(li)) continue;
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
                if (self.bg_summary_kv != null) &self.bg_summary_kv.? else null,
                meta_size,
                &self.swa_gdn,
                prefill_recall_ctx,
            );
            if (self.bg_summary_kv) |*bgkv| {
                if (meta_size > 0) {
                    const written = @min(total_pos / meta_size, bgkv.capacity);
                    self.bg_blocks_written = written;
                    bgkv.len = written;
                }
            }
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
                try self.encodeDecEmbedLookup(
                    &enc,
                    BufferSlice.at(&tok_buf.?, open_tok_stage_off),
                    local_in_slice,
                    r1,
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
        self.commitPendingCompressedKvWrites();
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
        errdefer self.discardPendingCompressedKvWrites();
        const prefill_prof_t0 = profiler_mod.hostTimeNs();
        self.in_prefill_profile_scope = true;
        defer {
            self.in_prefill_profile_scope = false;
            self.prefill_profile.total_prefill_ns += profiler_mod.hostTimeNs() -| prefill_prof_t0;
        }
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
        var temp_tok_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, temp_tok_slot);
        var prompt_tok_buf: *const Buffer = &self.token_staging;
        if (active_prompt.len > 0) {
            if (active_prompt.len <= self.token_staging_cap) {
                try self.token_staging.writeSlice(u32, active_prompt);
            } else {
                temp_tok_buf = try self.device.allocShared(active_prompt.len * @sizeOf(u32));
                if (self.memory_hook != null) {
                    temp_tok_slot = pushTransientBuf(&self.active_transient_staging, &temp_tok_buf.?);
                }
                try temp_tok_buf.?.writeSlice(u32, active_prompt);
                prompt_tok_buf = &temp_tok_buf.?;
            }
        }

        // Plan & allocate ONE temporary private prefill scratch arena when q_1 > 0 or SWA prefill runs.
        var prefill_arena: ?Buffer = null;
        defer if (prefill_arena) |*b| b.deinit();
        var prefill_arena_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_scratch, prefill_arena_slot);

        var prefill_halo_emb_off: u64 = 0;
        var prefill_tf: TransformerScratchLayout = undefined;
        var prefill_x0_off: u64 = 0;
        var prefill_agg_off: u64 = 0;
        var prefill_chunk_normed_off: u64 = 0;
        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        var prefill_idx_q_off: u64 = 0;
        var prefill_enc_offs: [MAX_LEVELS]u64 = @splat(0);

        const ENC_PREFILL_CHUNK_ROWS: usize = 2048;
        const RECALL_MAT_BATCH_BLOCKS: usize = 64;

        const use_swa_prefill = active_prompt.len > 0;
        const meta_size = self.cum_strides[num_levels];
        const base_swa_tile_cap: usize = if (meta_size > 0 and meta_size <= SWA_PREFILL_TILE_TOKENS)
            (SWA_PREFILL_TILE_TOKENS / meta_size) * meta_size
        else
            @max(meta_size, SWA_PREFILL_TILE_TOKENS);
        const p5_legacy_needs_ring_sync = !self.isCausalHierPrefill() and (self.p5RouterActive() or self.p5_cache_dir != null);
        const swa_tile_cap: usize = if (p5_legacy_needs_ring_sync and meta_size > 0) blk_tc: {
            var cap_t = @min(base_swa_tile_cap, @max((@as(usize, self.effective_swa_window) / meta_size) * meta_size, meta_size));
            if (self.p5RouterActive() and self.p5_blk_readback_cap > 0) {
                cap_t = @min(cap_t, self.p5_blk_readback_cap * meta_size);
            }
            break :blk_tc cap_t;
        } else base_swa_tile_cap;
        const p5_mode = self.config.phase5_oracle_mode;
        const causal_hier_prefill = self.isCausalHierPrefill();
        const dense_prefill_oracle = p5_mode.usesDenseExactPrefill();
        const dense_decode_oracle = self.isDenseExactDecode();
        const router_mode = self.config.sparse_router_mode;
        const q_aware_mode = (self.effective_sparse_recall_k > 0) and (isQueryAwareRouter(router_mode) or self.p5RouterActive()) and !dense_decode_oracle;
        const prefill_num_metas: usize = if (use_swa_prefill) ((active_prompt.len - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = if (use_swa_prefill) active_prompt.len / meta_size else 0;
        const elig_last_tok: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0)
            photon.ops.eligibleRecallBlockCount((active_prompt.len - 1) / meta_size, meta_size, self.effective_swa_window)
        else
            0;
        const use_p5_two_stage = !causal_hier_prefill and p5_mode != .none and active_prompt.len >= 2;
        const use_p4_two_stage_recall = !causal_hier_prefill and (self.config.recall_repr_mode != .stateless_halo or
            self.config.recall_halo_blocks > 1 or
            router_mode == .fixed_trace or
            router_mode == .needle_oracle) and
            active_prompt.len >= 2 and
            (elig_last_tok > 0 or self.config.recall_repr_mode == .dense_exact_kv_oracle);
        const use_query_aware_probe = !causal_hier_prefill and ((q_aware_mode and active_prompt.len >= 2 and elig_last_tok > 0 and self.bg_summary_kv != null) or use_p4_two_stage_recall or use_p5_two_stage);
        const prefill_max_elig: usize = if (!causal_hier_prefill and use_swa_prefill and self.effective_sparse_recall_k > 0 and !use_query_aware_probe and !q_aware_mode and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, self.effective_swa_window)
        else
            0;
        const use_recall_prefill = prefill_max_elig > 0;
        const use_indexer_recall = self.usesLightningIndexer();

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
            const swa_receptive_len = cfg.decLayersAt(0) * @as(usize, self.effective_swa_window) + 1;
            const dec0_has_gdn = cfg.has_gdn_layers and cfg.dec_gdn_mask[0] != 0;
            tail_meta_start = if (!causal_hier_prefill and self.config.phase5_oracle_mode == .none and !dec0_has_gdn and self.bg_summary_kv == null and self.compressed_kv_i8 == null and self.oracle_exact_k == null and self.config.one_softmax_bg_mode == .none and active_prompt.len > swa_receptive_len)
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
        var swa_tmp_kv_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_scratch, swa_tmp_kv_slot);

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
                const swa_tile_toks: usize = @min(tail_tok_len, swa_tile_cap);
                const swa_tile_chunks_cap: usize = @min(
                    tail_n_pref[1],
                    ((swa_tile_toks + cfg.chunk_sizes[0] - 1) / cfg.chunk_sizes[0]) + 1,
                );
                const swa_halo_cap: usize = if (tail_tok_len > swa_tile_cap) @as(usize, self.effective_swa_window) else 0;
                var max_u_elems: usize = swa_tile_chunks_cap * cfg.prefix_lens[0] * d_0_dec;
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
                swa_e_dec_off = try planner.reserveFloats(swa_tile_toks * d_0_dec);
                swa_tok_out_off = try planner.reserveFloats(swa_tile_toks * d_0_dec);
                swa_batched_layout = try SwaBatchedScratchLayout.reserveWithHalo(
                    &planner,
                    cfg,
                    swa_tile_chunks_cap * cfg.prefix_lens[0],
                    swa_tile_toks,
                    swa_halo_cap,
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

            if (self.weights.precision == .i8_row_f16) {
                const q_dim = cfg.n_heads * cfg.head_dim;
                const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
                const max_rows_swa: usize = if (use_swa_prefill) blk: {
                    const swa_tile_toks: usize = @min(tail_tok_len, swa_tile_cap);
                    const swa_tile_chunks_cap: usize = @min(
                        tail_n_pref[1],
                        ((swa_tile_toks + cfg.chunk_sizes[0] - 1) / cfg.chunk_sizes[0]) + 1,
                    );
                    break :blk @max(swa_tile_chunks_cap * cfg.prefix_lens[0], swa_tile_toks);
                } else 0;
                const max_rows = @max(max_tf_seq, max_rows_swa);
                const max_f16_elems = @max(max_rows * max_layer_in, max_chunk_norm_elems);
                prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
                prefill_has_f16 = true;
            }

            prefill_arena = try self.device.allocPrivate(planner.totalBytes());
            if (self.memory_hook != null) {
                prefill_arena_slot = pushTransientBuf(&self.active_transient_scratch, &prefill_arena.?);
                if (swa_tmp_kv) |*kv| {
                    if (kv.buf) |*kvb| {
                        swa_tmp_kv_slot = pushTransientBuf(&self.active_transient_scratch, kvb);
                    }
                }
            }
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

        var prefill_scores_buf: ?Buffer = if (use_recall_prefill and use_indexer_recall)
            try self.device.allocShared(score_q_len * q_counts[num_levels] * @sizeOf(f32))
        else
            null;
        defer if (prefill_scores_buf) |*b| b.deinit();
        const prefill_scores_slot = if (self.memory_hook != null and prefill_scores_buf != null)
            pushTransientBuf(&self.active_transient_staging, &prefill_scores_buf.?)
        else
            null;
        defer popTransientBuf(&self.active_transient_staging, prefill_scores_slot);

        var prefill_recall_kv: ?MetalKvCache = null;
        defer if (prefill_recall_kv) |*rkv| rkv.deinit();
        var prefill_recall_kv_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_scratch, prefill_recall_kv_slot);
        var prefill_sel_counts_buf: ?Buffer = null;
        defer if (prefill_sel_counts_buf) |*b| b.deinit();
        var prefill_sel_counts_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_sel_counts_slot);
        var prefill_sel_blocks_buf: ?Buffer = null;
        defer if (prefill_sel_blocks_buf) |*b| b.deinit();
        var prefill_sel_blocks_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_sel_blocks_slot);
        var prefill_recall_tok_buf: ?Buffer = null;
        defer if (prefill_recall_tok_buf) |*b| b.deinit();
        var prefill_recall_tok_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_recall_tok_slot);
        var prefill_rope_buf: ?Buffer = null;
        defer if (prefill_rope_buf) |*b| b.deinit();
        var prefill_rope_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_rope_slot);

        self.emitMemoryPhase(.prefill_alloc);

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
        const enc_roll_t0 = profiler_mod.hostTimeNs();
        if (q_counts[1] > 0) {
            const arena_ref = &prefill_arena.?;
            const x0_slice = BufferSlice.at(arena_ref, prefill_x0_off);
            const agg_slice = BufferSlice.at(arena_ref, prefill_agg_off);
            const chunk_norm_slice = BufferSlice.at(arena_ref, prefill_chunk_normed_off);
            const prefill_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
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
                    } else if (use_query_aware_probe and !dense_decode_oracle and elig_last_tok > 0 and self.recall_scores_readback != null and self.decode_layout.has_indexer) {
                        const g_last = (active_prompt.len - 1) / meta_size;
                        if (g_last >= 1 and g_last <= num_full) {
                            if (newly_encoded > 0) enc.memoryBarrier();
                            const q_src_off = prefill_enc_offs[lvl] + @as(u64, @intCast((g_last - 1) * d_model)) * @sizeOf(f32);
                            const idx_q_slice = BufferSlice.at(&self.decode_arena, self.decode_layout.indexer_q);
                            try self.kernels.encodeLinear(
                                &enc,
                                BufferSlice.at(arena_ref, q_src_off),
                                self.weights.indexerWQ(),
                                null,
                                idx_q_slice,
                                1,
                                d_idx,
                                d_model,
                            );
                            enc.memoryBarrier();
                            try self.kernels.encodeLightningIndexerScores(
                                &enc,
                                idx_q_slice,
                                idx_k_slice,
                                self.weights.indexerWHead(),
                                BufferSlice.whole(&self.recall_scores_readback.?),
                                1,
                                g_last,
                                g_last - 1,
                                h_idx,
                                d_h_idx,
                                g_last,
                            );
                        }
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
        if (!causal_hier_prefill) {
            self.prefill_profile.encoder_rollover_ns += profiler_mod.hostTimeNs() -| enc_roll_t0;
        }

        // If sparse recall has eligible historical blocks, submit CB1 now so CPU can select top-K
        // blocks for the receptive tail + g_next, then materialize ONLY the unique selected blocks.
        var next_n_sel_prefill: usize = 0;
        if (use_recall_prefill) {
            if (router_mode == .lightning_indexer) {
                enc.end();
                enc_active = false;
                const sample1 = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_enc_scores");
                self.recordCommandTiming(sample1, true, 1);
            }

            const k_blk: usize = @intCast(self.effective_sparse_recall_k);
            const q_top = q_counts[num_levels];
            const scores_f32: []const f32 = if (router_mode == .lightning_indexer)
                try prefill_scores_buf.?.asSliceConst(f32)
            else
                &.{};

            prefill_sel_counts_buf = try self.device.allocShared(tail_num_metas * @sizeOf(u32));
            prefill_sel_blocks_buf = try self.device.allocShared(tail_num_metas * k_blk * @sizeOf(u32));
            if (self.memory_hook != null) {
                prefill_sel_counts_slot = pushTransientBuf(&self.active_transient_staging, &prefill_sel_counts_buf.?);
                prefill_sel_blocks_slot = pushTransientBuf(&self.active_transient_staging, &prefill_sel_blocks_buf.?);
            }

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
                const dst = sel_blocks_u32[g_local * k_blk .. (g_local + 1) * k_blk];
                const n_sel = if (router_mode == .lightning_indexer) blk: {
                    const row_idx = g - 1 - score_q_start;
                    const score_row = scores_f32[row_idx * q_top .. (row_idx + 1) * q_top];
                    break :blk photon.ops.selectTopKRecallBlocks(score_row, elig, k_blk, dst);
                } else selectBlocksNonQuery(
                    router_mode,
                    elig,
                    k_blk,
                    self.config.router_seed,
                    @intCast(g),
                    self.config.oracle_target_blocks,
                    dst,
                );
                sel_counts_u32[g_local] = @intCast(n_sel);
                for (dst[0..n_sel]) |blk| used_block[blk] = true;
            }

            const next_elig = photon.ops.eligibleRecallBlockCount(prefill_g_next, meta_size, cfg.local_swa_window);
            self.last_eligible_blocks = next_elig;
            next_n_sel_prefill = if (prefill_g_next >= 1 and next_elig > 0) blk: {
                if (router_mode == .lightning_indexer) {
                    const row_idx = prefill_g_next - 1 - score_q_start;
                    break :blk photon.ops.selectTopKRecallBlocks(
                        scores_f32[row_idx * q_top .. (row_idx + 1) * q_top],
                        next_elig,
                        k_blk,
                        &self.pending_recall_blocks,
                    );
                } else {
                    break :blk selectBlocksNonQuery(
                        router_mode,
                        next_elig,
                        k_blk,
                        self.config.router_seed,
                        @intCast(prefill_g_next),
                        self.config.oracle_target_blocks,
                        &self.pending_recall_blocks,
                    );
                }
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
                if (self.memory_hook != null) {
                    prefill_recall_tok_slot = pushTransientBuf(&self.active_transient_staging, &prefill_recall_tok_buf.?);
                    prefill_rope_slot = pushTransientBuf(&self.active_transient_staging, &prefill_rope_buf.?);
                }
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

                const dec0_mask_pr: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
                prefill_recall_kv = try MetalKvCache.initCompact(self.device, cfg.decLayersAt(0), dec0_mask_pr, cfg.n_kv_heads, cfg.head_dim, n_unique * meta_size);
                if (self.memory_hook != null) {
                    if (prefill_recall_kv.?.buf) |*prb| {
                        prefill_recall_kv_slot = pushTransientBuf(&self.active_transient_scratch, prb);
                    }
                    self.emitMemoryPhase(.prefill_high_water_tile);
                }
            }

            if (router_mode == .lightning_indexer) {
                cmd.deinit();
                cmd = try self.device.beginCommandBuffer();
                enc = try cmd.beginComputeEncoderConcurrent();
                enc_active = true;
            }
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
                    if (g0 > 0 and (g0 % 512) == 0 and g0 + 1 < n_curr) {
                        enc.end();
                        enc_active = false;
                        const dec_hi_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_dec_hi_chunk");
                        self.recordCommandTiming(dec_hi_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                    }
                }
                cond_is_a = !cond_is_a;
            }

            // 2c. Level-0 tiled split-region SWA prefill over receptive tail `[tail_tok_start .. T_p)`.
            // Tiling at `swa_tile_cap` (2048 tokens) with an exact `W`-token post-RoPE ring halo bounds
            // prefill scratch to O(tile_cap) even at 128K-256K context and prevents GPU watchdog timeouts.
            const tail_n_pref_1 = tail_n_pref[1];
            const tail_chunk1_start = tail_start[1];
            const r_1 = cfg.prefix_lens[0];
            const c_1 = cfg.chunk_sizes[0];
            const cond_l1 = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
            const u_l1_slice = BufferSlice.at(arena_ref, swa_u_all_off);
            const e_dec_slice = BufferSlice.at(arena_ref, swa_e_dec_off);
            const tok_out_slice = BufferSlice.at(arena_ref, swa_tok_out_off);
            const skv = &self.swa_kv;

            if (causal_hier_prefill) {
                // P5-G2: Submit batched encoders + `dec[L-1..1]` (`cond_l1` ready on GPU),
                // then execute strictly causal absolute microgroups `[a, b)` of length `Q`.
                enc.end();
                enc_active = false;
                const enc_cond_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_prefill_enc_cond");
                self.recordCommandTiming(enc_cond_sample, true, 1);
                self.prefill_profile.encoder_rollover_ns += profiler_mod.hostTimeNs() -| enc_roll_t0;
                cmd.deinit();

                const group_q: usize = @intCast(self.effective_prefill_group_q);
                const split_final_exact = self.effective_prefill_mode.usesBoundaryExactFinalToken();
                const body_end: usize = if (split_final_exact)
                    (if (active_prompt.len >= 2) active_prompt.len - 1 else 0)
                else
                    active_prompt.len;
                var g_cur: usize = 0;
                while (g_cur < body_end) {
                    const g_next = @min(body_end, g_cur + group_q);
                    try self.runCausalHierDec0Subspan(
                        active_prompt[g_cur..g_next],
                        g_cur,
                        cond_l1,
                        0,
                        !split_final_exact and (g_next == active_prompt.len),
                        false,
                    );
                    g_cur = g_next;
                }
                if (split_final_exact and active_prompt.len >= 1) {
                    const last_pos = active_prompt.len - 1;
                    try self.runCausalHierDec0Subspan(
                        active_prompt[last_pos .. last_pos + 1],
                        last_pos,
                        cond_l1,
                        0,
                        true,
                        true,
                    );
                }

                cmd = try self.device.beginCommandBuffer();
                enc = try cmd.beginComputeEncoderConcurrent();
                enc_active = true;
                if (r_counts[0] == 0) {
                    try self.preloadDec0PrefixBoundary(&enc);
                }
            } else {
            self.counters.converter_invocations[0] += @intCast(n_pref[1]);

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
                        try self.encodeDecEmbedLookup(
                            &enc,
                            BufferSlice.whole(&prefill_recall_tok_buf.?),
                            emb_mat_slice,
                            meta_size,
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
                        try self.encodeDecEmbedLookup(
                            &enc,
                            BufferSlice.at(&prefill_recall_tok_buf.?, tok_byte_off),
                            emb_mat_slice,
                            b_cnt * span_len,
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
                        if (h_off < n_halo and ((h_off / RECALL_MAT_BATCH_BLOCKS) % 8) == 0) {
                            enc.end();
                            enc_active = false;
                            const rmat_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_recall_mat_chunk");
                            self.recordCommandTiming(rmat_sample, true, 1);
                            cmd.deinit();
                            cmd = try self.device.beginCommandBuffer();
                            enc = try cmd.beginComputeEncoderConcurrent();
                            enc_active = true;
                        }
                    }

                    // Copy selected blocks for upcoming open meta-context `g_next` into `self.recall_kv`.
                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                    for (0..cfg.decLayersAt(0)) |li| {
                        if (!prkv.hasLayer(li)) continue;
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

            const total_batched_toks: usize = if (use_query_aware_probe) tail_tok_len - 1 else tail_tok_len;
            var last_tile_len: usize = 0;
            var last_tile_n_chunks: usize = 0;
            var tile_tok_off: usize = 0;
            while (tile_tok_off < total_batched_toks) {
                const tile_len: usize = @min(swa_tile_cap, total_batched_toks - tile_tok_off);
                const is_last_tile = (tile_tok_off + tile_len == total_batched_toks);
                const tile_chunk_off = tile_tok_off / c_1;
                const tile_n_chunks: usize = if (is_last_tile)
                    (tail_n_pref_1 - tile_chunk_off)
                else
                    (tile_len + c_1 - 1) / c_1;
                const tile_halo: usize = if (dense_prefill_oracle) 0 else @min(tile_tok_off, @as(usize, self.effective_swa_window));

                const cond_tile = sliceRowOffset(cond_l1, tile_chunk_off, d_model);
                try prefill_lin.encodeConverter(&enc, cond_tile, self.weights.converter(0), u_l1_slice, tile_n_chunks, d_model, r_1, d_0_dec);
                enc.memoryBarrier();

                try self.encodeDecEmbedLookup(
                    &enc,
                    BufferSlice.at(prompt_tok_buf, @as(u64, @intCast(tail_tok_start + tile_tok_off)) * @sizeOf(u32)),
                    e_dec_slice,
                    tile_len,
                );
                enc.memoryBarrier();

                var tile_ckv_slots: ?BufferSlice = null;
                var tile_blk_base: usize = 0;
                var tile_n_blks: usize = 0;
                if (meta_size > 0) {
                    const t_start_pos = tail_tok_start + tile_tok_off;
                    if (t_start_pos % meta_size == 0) {
                        const n_blks_tile = tile_len / meta_size;
                        if (n_blks_tile > 0) {
                            tile_blk_base = t_start_pos / meta_size;
                            tile_n_blks = n_blks_tile;
                            if (self.p5_cache_dir == null) {
                                tile_ckv_slots = try self.stageCompressedKvTileWrites(tile_blk_base, n_blks_tile);
                            }
                        }
                    }
                }

                try encodeSwaDecoderStackBatchedWithRecallAtOffsetTiled(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(0),
                    swa_batched_layout,
                    arena_ref,
                    u_l1_slice,
                    e_dec_slice,
                    tile_n_chunks,
                    r_1,
                    c_1,
                    tile_len,
                    tail_chunk1_start + tile_chunk_off,
                    tail_tok_start + tile_tok_off,
                    tile_tok_off,
                    tile_halo,
                    if (tile_halo > 0) skv else null,
                    null,
                    if (!use_query_aware_probe and is_last_tile) tok_out_slice else null,
                    if (is_last_tile and (use_query_aware_probe or r_counts[0] > 0)) &self.dec_kv[0] else null,
                    skv,
                    if (self.bg_summary_kv != null) &self.bg_summary_kv.? else null,
                    if (self.bg_k_minmax != null) &self.bg_k_minmax.? else null,
                    if (self.oracle_exact_k != null) &self.oracle_exact_k.? else null,
                    if (tile_ckv_slots != null) &self.compressed_kv_i8.? else null,
                    tile_ckv_slots,
                    self.bg_tree_l1_base,
                    self.bg_tree_l2_base,
                    self.bg_tree_l3_base,
                    meta_size,
                    &self.swa_gdn,
                    if (use_query_aware_probe) null else prefill_recall_ctx,
                    dense_prefill_oracle,
                    self.effective_swa_window,
                    if (is_last_tile and !use_query_aware_probe) self.g1_step_probe else null,
                );

                last_tile_len = tile_len;
                last_tile_n_chunks = tile_n_chunks;
                tile_tok_off += tile_len;

                if (!is_last_tile or (p5_legacy_needs_ring_sync and tile_n_blks > 0)) {
                    if (self.p5RouterActive() and tile_n_blks > 0 and tile_n_blks <= self.p5_blk_readback_cap and self.p5_blk_readback_k != null and self.p5_blk_readback_v != null) {
                        const kv_dim_t = cfg.n_kv_heads * cfg.head_dim;
                        var ord_t: usize = 0;
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (!skv.hasLayer(li)) continue;
                            const rbufs = try skv.layerBuffers(li);
                            const dst_off = @as(u64, @intCast(ord_t * self.p5_blk_readback_cap * meta_size * kv_dim_t)) * @sizeOf(f32);
                            try self.kernels.encodeKvRingUnpackHalo(
                                &enc,
                                rbufs.k_cache,
                                rbufs.v_cache,
                                BufferSlice.at(&self.p5_blk_readback_k.?, dst_off),
                                BufferSlice.at(&self.p5_blk_readback_v.?, dst_off),
                                tile_n_blks * meta_size,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                                tile_blk_base * meta_size,
                                skv.capacity,
                            );
                            ord_t += 1;
                        }
                        enc.memoryBarrier();
                    }
                    enc.end();
                    enc_active = false;
                    const tile_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_swa_tile");
                    self.recordCommandTiming(tile_sample, true, 1);
                    self.commitPendingCompressedKvWrites();
                    cmd.deinit();

                    if (self.p5RouterActive() and tile_n_blks > 0 and tile_n_blks <= self.p5_blk_readback_cap) {
                        try self.commitP5ExtremaBlocksFromStaging(tile_n_blks);
                    }
                    if (self.p5_cache_dir != null and tile_n_blks > 0) {
                        for (tile_blk_base .. tile_blk_base + tile_n_blks) |blk_id| {
                            const blk_step: u64 = @intCast((blk_id + 1) * meta_size - 1);
                            if (try self.planP5CacheSingleBlockIngest(blk_id, blk_step)) |dst_slot| {
                                try self.quantizeSingleBlockToCompressedKvSlot(skv, blk_id * meta_size, skv.capacity, dst_slot);
                            }
                        }
                    }

                    cmd = try self.device.beginCommandBuffer();
                    enc = try cmd.beginComputeEncoderConcurrent();
                    enc_active = true;
                }
            }

            if (use_query_aware_probe) {
                // P3-G2 / P4-G3: Strictly causal 2/3-stage prefill for final prompt token `T_p - 1`
                // so Stage 1 (`0 .. T_p - 2`) is 100% bit-identical across Modes A, B, C, D, E & state-aware recall!
                self.swa_tokens_written = active_prompt.len - 1;
                skv.len = @min(self.swa_tokens_written, @as(usize, self.effective_swa_window) + 1);
                self.dec_kv[0].len = r_1;
                if (self.bg_summary_kv) |*bgkv| {
                    if (meta_size > 0) {
                        const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else bgkv.capacity;
                        const written = @min(self.swa_tokens_written / meta_size, l0_cap);
                        self.bg_blocks_written = written;
                        bgkv.len = written;
                        if (self.bg_k_minmax) |*mm| mm.len = written;
                    }
                }
                if (self.oracle_exact_k) |*ok| {
                    ok.len = @min(self.swa_tokens_written, ok.capacity);
                }

                // Submit Stage 1 (`0 .. T_p - 2`).
                enc.end();
                enc_active = false;
                const s1_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_qa_stage1");
                self.recordCommandTiming(s1_sample, true, 1);
                self.commitPendingCompressedKvWrites();
                cmd.deinit();

                const last_tok_emb = e_dec_slice;
                const elig_probe = if (self.bg_summary_kv != null) @min(elig_last_tok, self.bg_blocks_written) else elig_last_tok;
                var gdn_backup_buf: ?Buffer = null;
                defer if (gdn_backup_buf) |*gb| gb.deinit();
                var gdn_backup_slot: ?usize = null;
                defer popTransientBuf(&self.active_transient_scratch, gdn_backup_slot);

                if (!dense_decode_oracle and q_aware_mode and elig_probe > 0 and (self.p5RouterActive() or self.router_block_scores != null)) {
                    // Stage 2: Causal query probe on final prompt token `T_p - 1` (preserves pre-`T_p-1` GDN state).
                    cmd = try self.device.beginCommandBuffer();
                    if (self.swa_gdn.buf) |*sgb| {
                        gdn_backup_buf = try self.device.allocPrivate(@intCast(sgb.logical_bytes));
                        if (self.memory_hook != null) {
                            gdn_backup_slot = pushTransientBuf(&self.active_transient_scratch, &gdn_backup_buf.?);
                        }
                        try cmd.encodeBlitCopy(sgb, 0, &gdn_backup_buf.?, 0, sgb.logical_bytes);
                    }
                    self.emitMemoryPhase(.prefill_high_water_tile);
                    enc = try cmd.beginComputeEncoderConcurrent();
                    enc_active = true;
                    try self.encodeDecEmbedLookup(
                        &enc,
                        BufferSlice.at(prompt_tok_buf, @as(u64, @intCast(active_prompt.len - 1)) * @sizeOf(u32)),
                        last_tok_emb,
                        1,
                    );
                    enc.memoryBarrier();
                    try self.encodeStepSwaDec0TokensBatchEx(&enc, last_tok_emb, 1, self.activeTokenRecSlice(), elig_probe, true);
                    enc.end();
                    enc_active = false;
                    const s2_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_qa_probe");
                    self.recordCommandTiming(s2_sample, true, 1);
                    cmd.deinit();

                    if (self.p5RouterActive() and self.p5_q_readback != null) {
                        const q_dim_p = cfg.n_heads * cfg.head_dim;
                        const q_all = try self.p5_q_readback.?.asSliceConst(f32);
                        const probe_step: u64 = @intCast(active_prompt.len - 1);
                        var ord_p: usize = 0;
                        for (0..cfg.decLayersAt(0)) |li| {
                            const pool_ptr = if (self.p5_query_pools[li]) |*pl| pl else continue;
                            const off = ord_p * q_dim_p;
                            try pool_ptr.push(probe_step, q_all[off .. off + q_dim_p]);
                            ord_p += 1;
                        }
                        try self.runP5ExtremaDecodeSelection(probe_step, elig_probe);
                    } else {
                        const k_blk: usize = @intCast(self.effective_sparse_recall_k);
                        const rbs = try self.router_block_scores.?.asSliceMut(f32);
                        const n_sel = try self.selectTopKQueryAware(
                            router_mode,
                            rbs,
                            elig_probe,
                            k_blk,
                            &self.pending_recall_blocks,
                        );
                        self.pending_recall_count = n_sel;
                        self.recall_kv_dirty = (n_sel > 0);
                        self.last_eligible_blocks = elig_probe;
                        self.router_refresh_events += 1;
                        if (n_sel == 0) {
                            self.resident_recall_count = 0;
                            if (self.recall_kv) |*rkv| rkv.len = 0;
                        }
                    }
                } else if (!dense_decode_oracle and self.effective_sparse_recall_k > 0 and elig_probe > 0) {
                    const k_blk: usize = @intCast(self.effective_sparse_recall_k);
                    const n_sel = if (router_mode == .lightning_indexer and self.recall_scores_readback != null) blk: {
                        const g_last = (active_prompt.len - 1) / meta_size;
                        const scores_all = try self.recall_scores_readback.?.asSliceConst(f32);
                        break :blk if (g_last > 0 and g_last <= scores_all.len)
                            photon.ops.selectTopKRecallBlocks(
                                scores_all[0..g_last],
                                elig_probe,
                                k_blk,
                                &self.pending_recall_blocks,
                            )
                        else
                            0;
                    } else blk: {
                        // Non-query selection (`needle_oracle`, `fixed_trace`, `recent_eligible`, `random_eligible`):
                        const targets_slice = if (router_mode == .fixed_trace) self.config.fixed_recall_blocks else self.config.oracle_target_blocks;
                        break :blk selectBlocksNonQuery(
                            router_mode,
                            elig_probe,
                            k_blk,
                            self.config.router_seed,
                            @intCast(self.swa_tokens_written),
                            targets_slice,
                            &self.pending_recall_blocks,
                        );
                    };
                    self.pending_recall_count = n_sel;
                    self.recall_kv_dirty = (n_sel > 0);
                    self.last_eligible_blocks = elig_probe;
                    self.router_refresh_events += 1;
                    if (n_sel == 0) {
                        self.resident_recall_count = 0;
                        if (self.recall_kv) |*rkv| rkv.len = 0;
                    }
                } else {
                    self.pending_recall_count = 0;
                    self.recall_kv_dirty = false;
                    self.resident_recall_count = 0;
                    self.last_eligible_blocks = if (dense_decode_oracle) 0 else elig_probe;
                    if (self.recall_kv) |*rkv| rkv.len = 0;
                }

                // Stage 3: Restore pre-`T_p-1` GDN state (if probed), materialize selected `recall_kv`, and run final token `T_p - 1`.
                cmd = try self.device.beginCommandBuffer();
                if (gdn_backup_buf) |*gb| {
                    const sgb = &self.swa_gdn.buf.?;
                    try cmd.encodeBlitCopy(gb, 0, sgb, 0, sgb.logical_bytes);
                }
                enc = try cmd.beginComputeEncoderConcurrent();
                enc_active = true;
                if (gdn_backup_buf == null) {
                    try self.encodeDecEmbedLookup(
                        &enc,
                        BufferSlice.at(prompt_tok_buf, @as(u64, @intCast(active_prompt.len - 1)) * @sizeOf(u32)),
                        last_tok_emb,
                        1,
                    );
                    enc.memoryBarrier();
                }
                try self.encodeStepSwaDec0TokenEx(&enc, last_tok_emb, self.activeTokenRecSlice(), 0, false);
                if (dense_decode_oracle) {
                    if (self.g1_step_probe) |g1p| g1p.captured_is_prefill = true;
                }
                self.last_used_recall_blocks = self.resident_recall_blocks;
                self.last_used_recall_count = self.resident_recall_count;
                self.counters.decoder_local_steps[0] += @intCast(n_pref[1] * r_1 + (active_prompt.len - 1));
                try dec_lin.encodeLinear(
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
                try self.encodeGreedyArgmaxToSlot(&enc, 0);
                self.active_dec0_chunk_idx = q_counts[1];
            } else {
                if (self.bg_summary_kv) |*bgkv| {
                    if (meta_size > 0) {
                        const l0_cap = if (self.bg_tree_l1_base > 0) self.bg_tree_l1_base else bgkv.capacity;
                        const written = @min(active_prompt.len / meta_size, l0_cap);
                        self.bg_blocks_written = written;
                        bgkv.len = written;
                        if (self.bg_k_minmax) |*mm| mm.len = written;
                    }
                }
                if (self.oracle_exact_k) |*ok| {
                    ok.len = @min(active_prompt.len, ok.capacity);
                }
                self.counters.decoder_local_steps[0] += @intCast(n_pref[1] * r_1 + active_prompt.len);

                const last_tok_off = swa_tok_out_off + @as(u64, @intCast((last_tile_len - 1) * d_0_dec)) * @sizeOf(f32);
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
                skv.len = @min(active_prompt.len, @as(usize, self.effective_swa_window) + 1);
                self.active_dec0_chunk_idx = q_counts[1];
            }

            if (r_counts[0] > 0) {
                self.dec_kv[0].len = r_1;
                const last_u_off = swa_u_all_off + @as(u64, @intCast((last_tile_n_chunks - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
                try encodeCopyFloats(self.kernels, &enc, BufferSlice.at(arena_ref, last_u_off), self.activeConvSlice(0), r_1, d_0_dec);
            } else {
                // Exact level-1 boundary (`T_p % C_1 == 0`): preload next chunk `U_{q_1}` into `dec_kv[0]`
                // WITHOUT overwriting `swa_kv`, `active_token_rec`, or `logits_readback`.
                self.dec_kv[0].reset();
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
        self.commitPendingCompressedKvWrites();
        // P5-G3: Commit any final-token block/salience updates staged by Stage 3 of legacy two-stage prefill.
        if (self.p5_decode_pending_blk_commit) |blk_id| {
            self.p5_decode_pending_blk_commit = null;
            if (self.p5RouterActive()) {
                try self.commitP5ExtremaBlocksFromStaging(1);
            }
            if (self.p5_cache_dir != null) {
                const blk_step: u64 = @intCast(if (active_prompt.len > 0) active_prompt.len - 1 else 0);
                if (try self.planP5CacheSingleBlockIngest(blk_id, blk_step)) |dst_slot| {
                    try self.quantizeSingleBlockToCompressedKvSlot(&self.swa_kv, blk_id * meta_size, self.swa_kv.capacity, dst_slot);
                }
            }
        }
        self.p5_decode_pending_step = null;
        self.p5_pending_salience_count = 0;

        if (capture_out) |out_slot| {
            if (out_slot.*) |*old| old.deinit();
            out_slot.* = pending_capture;
            pending_capture = null;
        }

        // Sample pre-release & pre-free high-water strictly BEFORE lower-encoder release and `defer` frees.
        self.emitMemoryPhase(.post_prefill_pre_release);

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
        if (self.config.phase5_oracle_mode != .none and !self.isCausalHierPrefill()) return error.UnsupportedMode;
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
        const begin_prof_t0 = profiler_mod.hostTimeNs();
        self.in_prefill_profile_scope = true;
        defer {
            self.in_prefill_profile_scope = false;
            self.prefill_profile.total_prefill_ns += profiler_mod.hostTimeNs() -| begin_prof_t0;
        }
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

        const track_history_tokens = self.effective_sparse_recall_k > 0;
        const use_indexer_recall = self.usesLightningIndexer();
        if (prefix_snapshot) |snap| {
            const valid_recall = (!use_indexer_recall) or
                (snap.indexer_k_buf != null and snap.indexer_k_len >= prefix_match_len / meta_size);
            if (!cfg.hasAnyGdnLayer() and
                !self.isCausalHierPrefill() and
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

            if (track_history_tokens) {
                try self.history_tokens.appendSlice(self.allocator, prompt_copy[0..st.effective_match_len]);
            }
            st.encoded_aligned_tokens = st.effective_match_len;
        }

        if (self.isCausalHierPrefill() and st.effective_match_len == 0) {
            try self.initCausalHierStartState();
        }
        self.chunked_prefill = st;
    }

    /// Advances an active chunked prefill by at most `max_chunk_tokens` (rounded down to a
    /// positive multiple of `B = cum_strides[num_levels]` in legacy mode, or arbitrary `>= 1` in P5-G2).
    /// Returns `false` when additional chunks remain, or `true` when prefill has finished and
    /// `last_logits` / first-token state is ready (matching monolithic `prefill()` parity).
    pub fn stepPrefillChunk(self: *MetalSession, max_chunk_tokens: usize) RuntimeError!bool {
        if (self.cancelled) return error.Cancelled;
        const st = if (self.chunked_prefill) |*s| s else return error.SessionNotPrefilled;
        const step_prof_t0 = profiler_mod.hostTimeNs();
        self.in_prefill_profile_scope = true;
        defer {
            self.in_prefill_profile_scope = false;
            self.prefill_profile.total_prefill_ns += profiler_mod.hostTimeNs() -| step_prof_t0;
        }

        const cfg = &self.weights.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const meta_size = self.cum_strides[num_levels];

        if (self.isCausalHierPrefill()) {
            const active_prompt = st.prompt;
            if (active_prompt.len == 0) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    errdefer enc.end();
                    try self.encodeCascadeTopDownFrom(&enc, top_lvl);
                    enc.end();
                }
                const sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_chunk_empty");
                self.recordCommandTiming(sample, true, 1);
                self.counters.tokens_ingested = 0;
                self.counters.tokens_prefilled = 0;
                self.has_gpu_argmax_tok = self.canUseGpuArgmax();
                self.is_prefilled = true;
                self.deinitChunkedPrefill();
                return true;
            }
            const cur = st.causal_hier_cursor;
            const step_len: usize = if (max_chunk_tokens == 0)
                active_prompt.len - cur
            else
                @min(max_chunk_tokens, active_prompt.len - cur);
            const next = cur + step_len;
            const is_done = (next == active_prompt.len);
            try self.ingestCausalHierSpan(active_prompt[cur..next], .prefill, is_done);
            self.counters.tokens_prefilled += @intCast(step_len);
            st.causal_hier_cursor = next;
            if (!is_done) return false;

            if (self.config.mode == .rec_gen) {
                const bottleneck_buf = &self.open_bottleneck.?;
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    errdefer enc.end();
                    if (num_levels == 1) {
                        const r0 = self.open_tokens_len;
                        self.open_bottleneck_len = r0;
                        if (r0 > 0) {
                            try self.token_staging.writeSlice(u32, self.open_tokens[0..r0]);
                            try self.kernels.encodeEmbedLookup(
                                &enc,
                                BufferSlice.whole(&self.token_staging),
                                try self.weights.encEmbed(),
                                BufferSlice.whole(bottleneck_buf),
                                r0,
                                cfg.vocab_size,
                                cfg.d_0_enc,
                            );
                        }
                    } else {
                        const r_top = self.open_enc_counts[top_lvl];
                        self.open_bottleneck_len = r_top;
                        if (r_top > 0) {
                            try encodeCopyFloats(self.kernels, &enc, BufferSlice.whole(&self.open_enc_states[top_lvl].?), BufferSlice.whole(bottleneck_buf), r_top, d_model);
                        }
                    }
                    enc.end();
                }
                const rsample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "p5_g2_chunk_recgen_seed");
                self.recordCommandTiming(rsample, true, 1);
                if (self.config.retain_encoder_for_multiturn) {
                    self.retained_tokens.clearRetainingCapacity();
                    try self.retained_tokens.appendSlice(self.allocator, active_prompt);
                } else {
                    _ = self.releaseLowerEncoders();
                }
            }

            self.has_gpu_argmax_tok = self.canUseGpuArgmax();
            self.is_prefilled = true;
            self.deinitChunkedPrefill();
            return true;
        }
        const track_history_tokens = self.effective_sparse_recall_k > 0;
        const use_indexer_recall = self.usesLightningIndexer();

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
            if (self.weights.precision == .i8_row_f16) {
                const q_dim = cfg.n_heads * cfg.head_dim;
                const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
                const max_f16_elems = @max(enc_chunk_cap * max_layer_in, max_chunk_norm_elems);
                f16_off = try planner.reserveHalfs(max_f16_elems);
                has_f16 = true;
            }
            var chunk_arena = try self.device.allocPrivate(planner.totalBytes());
            defer chunk_arena.deinit();
            const chunk_arena_slot = if (self.memory_hook != null) pushTransientBuf(&self.active_transient_scratch, &chunk_arena) else null;
            defer popTransientBuf(&self.active_transient_scratch, chunk_arena_slot);
            self.emitMemoryPhase(.prefill_high_water_tile);

            const x0_slice = BufferSlice.at(&chunk_arena, x0_off);
            const agg_slice = BufferSlice.at(&chunk_arena, agg_off);
            const chunk_norm_slice = BufferSlice.at(&chunk_arena, chunk_normed_off);
            const chunk_lin = LinearContext{
                .kernels = self.kernels,
                .int8 = self.int8Lib(),
                .gdn = self.gdnLib(),
                .precision = self.weights.precision,
                .f16_scratch = if (has_f16) BufferSlice.at(&chunk_arena, f16_off) else null,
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

            if (track_history_tokens) {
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

        if (track_history_tokens and tok_start < active_prompt.len) {
            try self.history_tokens.appendSlice(self.allocator, active_prompt[tok_start..]);
        }

        const use_swa_prefill = active_prompt.len > 0;
        const base_swa_tile_cap: usize = if (meta_size > 0 and meta_size <= SWA_PREFILL_TILE_TOKENS)
            (SWA_PREFILL_TILE_TOKENS / meta_size) * meta_size
        else
            @max(meta_size, SWA_PREFILL_TILE_TOKENS);
        const p5_legacy_needs_ring_sync = self.p5RouterActive() or self.p5_cache_dir != null;
        const swa_tile_cap: usize = if (p5_legacy_needs_ring_sync and meta_size > 0) blk_tc: {
            var cap_t = @min(base_swa_tile_cap, @max((@as(usize, self.effective_swa_window) / meta_size) * meta_size, meta_size));
            if (self.p5RouterActive() and self.p5_blk_readback_cap > 0) {
                cap_t = @min(cap_t, self.p5_blk_readback_cap * meta_size);
            }
            break :blk_tc cap_t;
        } else base_swa_tile_cap;
        const prefill_num_metas: usize = if (use_swa_prefill) ((active_prompt.len - 1) / meta_size) + 1 else 0;
        const prefill_g_next: usize = if (use_swa_prefill) active_prompt.len / meta_size else 0;
        const prefill_max_elig: usize = if (use_swa_prefill and self.effective_sparse_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(@max(prefill_num_metas - 1, prefill_g_next), meta_size, self.effective_swa_window)
        else
            0;
        const use_recall_prefill = prefill_max_elig > 0 and use_indexer_recall;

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
            const swa_receptive_len = cfg.decLayersAt(0) * @as(usize, self.effective_swa_window) + 1;
            const dec0_has_gdn = cfg.has_gdn_layers and cfg.dec_gdn_mask[0] != 0;
            tail_meta_start = if (self.config.phase5_oracle_mode == .none and !dec0_has_gdn and self.bg_summary_kv == null and self.compressed_kv_i8 == null and self.oracle_exact_k == null and self.config.one_softmax_bg_mode == .none and active_prompt.len > swa_receptive_len)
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
        var prefill_arena_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_scratch, prefill_arena_slot);

        var prefill_halo_emb_off: u64 = 0;
        var prefill_tf: TransformerScratchLayout = undefined;
        var prefill_x0_off: u64 = 0;
        var prefill_agg_off: u64 = 0;
        var prefill_chunk_normed_off: u64 = 0;
        var prefill_f16_off: u64 = 0;
        var prefill_has_f16 = false;
        var prefill_idx_q_off: u64 = 0;
        var swa_cond_a_off: u64 = 0;
        var swa_cond_b_off: u64 = 0;
        var swa_u_all_off: u64 = 0;
        var swa_e_dec_off: u64 = 0;
        var swa_tok_out_off: u64 = 0;
        var swa_batched_layout: SwaBatchedScratchLayout = undefined;
        var swa_tmp_kv: ?MetalKvCache = null;
        defer if (swa_tmp_kv) |*kv| kv.deinit();
        var swa_tmp_kv_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_scratch, swa_tmp_kv_slot);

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
                const swa_tile_toks: usize = @min(tail_tok_len, swa_tile_cap);
                const swa_tile_chunks_cap: usize = @min(
                    tail_n_pref[1],
                    ((swa_tile_toks + cfg.chunk_sizes[0] - 1) / cfg.chunk_sizes[0]) + 1,
                );
                const swa_halo_cap: usize = if (tail_tok_len > swa_tile_cap) @as(usize, self.effective_swa_window) else 0;
                var max_u_elems: usize = swa_tile_chunks_cap * cfg.prefix_lens[0] * d_0_dec;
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
                swa_e_dec_off = try planner.reserveFloats(swa_tile_toks * d_0_dec);
                swa_tok_out_off = try planner.reserveFloats(swa_tile_toks * d_0_dec);
                swa_batched_layout = try SwaBatchedScratchLayout.reserveWithHalo(
                    &planner,
                    cfg,
                    swa_tile_chunks_cap * cfg.prefix_lens[0],
                    swa_tile_toks,
                    swa_halo_cap,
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

            if (self.weights.precision == .i8_row_f16) {
                const q_dim = cfg.n_heads * cfg.head_dim;
                const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
                const max_rows_swa: usize = if (use_swa_prefill) blk: {
                    const swa_tile_toks: usize = @min(tail_tok_len, swa_tile_cap);
                    const swa_tile_chunks_cap: usize = @min(
                        tail_n_pref[1],
                        ((swa_tile_toks + cfg.chunk_sizes[0] - 1) / cfg.chunk_sizes[0]) + 1,
                    );
                    break :blk @max(swa_tile_chunks_cap * cfg.prefix_lens[0], swa_tile_toks);
                } else 0;
                const max_rows = @max(max_tf_seq, max_rows_swa);
                const max_f16_elems = @max(max_rows * max_layer_in, max_chunk_norm_elems);
                prefill_f16_off = try planner.reserveHalfs(max_f16_elems);
                prefill_has_f16 = true;
            }

            prefill_arena = try self.device.allocPrivate(planner.totalBytes());
            if (self.memory_hook != null) {
                prefill_arena_slot = pushTransientBuf(&self.active_transient_scratch, &prefill_arena.?);
                if (swa_tmp_kv) |*kv| {
                    if (kv.buf) |*kvb| {
                        swa_tmp_kv_slot = pushTransientBuf(&self.active_transient_scratch, kvb);
                    }
                }
            }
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

        var prefill_scores_buf: ?Buffer = if (use_recall_prefill and use_indexer_recall)
            try self.device.allocShared(score_q_len * q_counts[num_levels] * @sizeOf(f32))
        else
            null;
        defer if (prefill_scores_buf) |*b| b.deinit();
        const prefill_scores_slot = if (self.memory_hook != null and prefill_scores_buf != null)
            pushTransientBuf(&self.active_transient_staging, &prefill_scores_buf.?)
        else
            null;
        defer popTransientBuf(&self.active_transient_staging, prefill_scores_slot);

        var prefill_recall_kv: ?MetalKvCache = null;
        defer if (prefill_recall_kv) |*rkv| rkv.deinit();
        var prefill_recall_kv_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_scratch, prefill_recall_kv_slot);
        var prefill_sel_counts_buf: ?Buffer = null;
        defer if (prefill_sel_counts_buf) |*b| b.deinit();
        var prefill_sel_counts_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_sel_counts_slot);
        var prefill_sel_blocks_buf: ?Buffer = null;
        defer if (prefill_sel_blocks_buf) |*b| b.deinit();
        var prefill_sel_blocks_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_sel_blocks_slot);
        var prefill_recall_tok_buf: ?Buffer = null;
        defer if (prefill_recall_tok_buf) |*b| b.deinit();
        var prefill_recall_tok_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_recall_tok_slot);
        var prefill_rope_buf: ?Buffer = null;
        defer if (prefill_rope_buf) |*b| b.deinit();
        var prefill_rope_slot: ?usize = null;
        defer popTransientBuf(&self.active_transient_staging, prefill_rope_slot);

        self.emitMemoryPhase(.prefill_alloc);

        var prefill_unique_blocks: []u32 = &.{};
        defer if (prefill_unique_blocks.len > 0) self.allocator.free(prefill_unique_blocks);
        var prefill_pending_slots: [photon.MAX_SPARSE_RECALL_K]u32 = @splat(0);

        errdefer self.discardPendingCompressedKvWrites();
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
            if (self.memory_hook != null) {
                prefill_sel_counts_slot = pushTransientBuf(&self.active_transient_staging, &prefill_sel_counts_buf.?);
                prefill_sel_blocks_slot = pushTransientBuf(&self.active_transient_staging, &prefill_sel_blocks_buf.?);
            }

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
                if (self.memory_hook != null) {
                    prefill_recall_tok_slot = pushTransientBuf(&self.active_transient_staging, &prefill_recall_tok_buf.?);
                    prefill_rope_slot = pushTransientBuf(&self.active_transient_staging, &prefill_rope_buf.?);
                }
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

                const dec0_mask_cp: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
                prefill_recall_kv = try MetalKvCache.initCompact(self.device, cfg.decLayersAt(0), dec0_mask_cp, cfg.n_kv_heads, cfg.head_dim, n_unique * meta_size);
                if (self.memory_hook != null) {
                    if (prefill_recall_kv.?.buf) |*prb| {
                        prefill_recall_kv_slot = pushTransientBuf(&self.active_transient_scratch, prb);
                    }
                    self.emitMemoryPhase(.prefill_high_water_tile);
                }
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
                    if (g0 > 0 and (g0 % 512) == 0 and g0 + 1 < n_curr) {
                        enc.end();
                        enc_active = false;
                        const dec_hi_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_dec_hi_chunk");
                        self.recordCommandTiming(dec_hi_sample, true, 1);
                        cmd.deinit();
                        cmd = try self.device.beginCommandBuffer();
                        enc = try cmd.beginComputeEncoderConcurrent();
                        enc_active = true;
                    }
                }
                cond_is_a = !cond_is_a;
            }

            // 2c. Level-0 tiled split-region SWA prefill over receptive tail `[tail_tok_start .. T_p)`.
            // Tiling at `swa_tile_cap` (2048 tokens) with an exact `W`-token post-RoPE ring halo bounds
            // prefill scratch to O(tile_cap) even at 128K-256K context and prevents GPU watchdog timeouts.
            const tail_n_pref_1 = tail_n_pref[1];
            const tail_chunk1_start = tail_start[1];
            const r_1 = cfg.prefix_lens[0];
            const c_1 = cfg.chunk_sizes[0];
            const cond_l1 = BufferSlice.at(arena_ref, if (cond_is_a) swa_cond_a_off else swa_cond_b_off);
            const u_l1_slice = BufferSlice.at(arena_ref, swa_u_all_off);
            const e_dec_slice = BufferSlice.at(arena_ref, swa_e_dec_off);
            const tok_out_slice = BufferSlice.at(arena_ref, swa_tok_out_off);
            const skv = &self.swa_kv;
            self.counters.converter_invocations[0] += @intCast(n_pref[1]);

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
                        try self.encodeDecEmbedLookup(
                            &enc,
                            BufferSlice.whole(&prefill_recall_tok_buf.?),
                            emb_mat_slice,
                            meta_size,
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
                        try self.encodeDecEmbedLookup(
                            &enc,
                            BufferSlice.at(&prefill_recall_tok_buf.?, tok_byte_off),
                            emb_mat_slice,
                            b_cnt * span_len,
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
                        if (h_off < n_halo and ((h_off / RECALL_MAT_BATCH_BLOCKS) % 8) == 0) {
                            enc.end();
                            enc_active = false;
                            const rmat_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_recall_mat_chunk");
                            self.recordCommandTiming(rmat_sample, true, 1);
                            cmd.deinit();
                            cmd = try self.device.beginCommandBuffer();
                            enc = try cmd.beginComputeEncoderConcurrent();
                            enc_active = true;
                        }
                    }

                    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    const blk_bytes = @as(u64, @intCast(meta_size * kv_dim)) * @sizeOf(f32);
                    for (0..cfg.decLayersAt(0)) |li| {
                        if (!prkv.hasLayer(li)) continue;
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

            var last_tile_len: usize = 0;
            var last_tile_n_chunks: usize = 0;
            var tile_tok_off: usize = 0;
            while (tile_tok_off < tail_tok_len) {
                const tile_len: usize = @min(swa_tile_cap, tail_tok_len - tile_tok_off);
                const is_last_tile = (tile_tok_off + tile_len == tail_tok_len);
                const tile_chunk_off = tile_tok_off / c_1;
                const tile_n_chunks: usize = if (is_last_tile)
                    (tail_n_pref_1 - tile_chunk_off)
                else
                    (tile_len + c_1 - 1) / c_1;
                const tile_halo: usize = @min(tile_tok_off, @as(usize, self.effective_swa_window));

                const cond_tile = sliceRowOffset(cond_l1, tile_chunk_off, d_model);
                try prefill_lin.encodeConverter(&enc, cond_tile, self.weights.converter(0), u_l1_slice, tile_n_chunks, d_model, r_1, d_0_dec);
                enc.memoryBarrier();

                try self.encodeDecEmbedLookup(
                    &enc,
                    BufferSlice.at(prompt_tok_buf, @as(u64, @intCast(tail_tok_start + tile_tok_off)) * @sizeOf(u32)),
                    e_dec_slice,
                    tile_len,
                );
                enc.memoryBarrier();

                var tile_ckv_slots: ?BufferSlice = null;
                var tile_blk_base: usize = 0;
                var tile_n_blks: usize = 0;
                if (meta_size > 0) {
                    const t_start_pos = tail_tok_start + tile_tok_off;
                    if (t_start_pos % meta_size == 0) {
                        const n_blks_tile = tile_len / meta_size;
                        if (n_blks_tile > 0) {
                            tile_blk_base = t_start_pos / meta_size;
                            tile_n_blks = n_blks_tile;
                            if (self.p5_cache_dir == null) {
                                tile_ckv_slots = try self.stageCompressedKvTileWrites(tile_blk_base, n_blks_tile);
                            }
                        }
                    }
                }

                try encodeSwaDecoderStackBatchedWithRecallAtOffsetTiled(
                    prefill_lin,
                    &enc,
                    cfg,
                    self.weights.decoder(0),
                    swa_batched_layout,
                    arena_ref,
                    u_l1_slice,
                    e_dec_slice,
                    tile_n_chunks,
                    r_1,
                    c_1,
                    tile_len,
                    tail_chunk1_start + tile_chunk_off,
                    tail_tok_start + tile_tok_off,
                    tile_tok_off,
                    tile_halo,
                    if (tile_halo > 0) skv else null,
                    null,
                    if (is_last_tile) tok_out_slice else null,
                    if (is_last_tile and r_counts[0] > 0) &self.dec_kv[0] else null,
                    skv,
                    if (self.bg_summary_kv != null) &self.bg_summary_kv.? else null,
                    if (self.bg_k_minmax != null) &self.bg_k_minmax.? else null,
                    if (self.oracle_exact_k != null) &self.oracle_exact_k.? else null,
                    if (tile_ckv_slots != null) &self.compressed_kv_i8.? else null,
                    tile_ckv_slots,
                    self.bg_tree_l1_base,
                    self.bg_tree_l2_base,
                    self.bg_tree_l3_base,
                    meta_size,
                    &self.swa_gdn,
                    prefill_recall_ctx,
                    false,
                    self.effective_swa_window,
                    null,
                );

                last_tile_len = tile_len;
                last_tile_n_chunks = tile_n_chunks;
                tile_tok_off += tile_len;

                if (!is_last_tile or (p5_legacy_needs_ring_sync and tile_n_blks > 0)) {
                    if (self.p5RouterActive() and tile_n_blks > 0 and tile_n_blks <= self.p5_blk_readback_cap and self.p5_blk_readback_k != null and self.p5_blk_readback_v != null) {
                        const kv_dim_t = cfg.n_kv_heads * cfg.head_dim;
                        var ord_t: usize = 0;
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (!skv.hasLayer(li)) continue;
                            const rbufs = try skv.layerBuffers(li);
                            const dst_off = @as(u64, @intCast(ord_t * self.p5_blk_readback_cap * meta_size * kv_dim_t)) * @sizeOf(f32);
                            try self.kernels.encodeKvRingUnpackHalo(
                                &enc,
                                rbufs.k_cache,
                                rbufs.v_cache,
                                BufferSlice.at(&self.p5_blk_readback_k.?, dst_off),
                                BufferSlice.at(&self.p5_blk_readback_v.?, dst_off),
                                tile_n_blks * meta_size,
                                cfg.n_kv_heads,
                                cfg.head_dim,
                                tile_blk_base * meta_size,
                                skv.capacity,
                            );
                            ord_t += 1;
                        }
                        enc.memoryBarrier();
                    }
                    enc.end();
                    enc_active = false;
                    const tile_sample = try PhotonKernelLib.submitAndProfile(&cmd, &self.profiler, "prefill_swa_tile");
                    self.recordCommandTiming(tile_sample, true, 1);
                    self.commitPendingCompressedKvWrites();
                    cmd.deinit();

                    if (self.p5RouterActive() and tile_n_blks > 0 and tile_n_blks <= self.p5_blk_readback_cap) {
                        try self.commitP5ExtremaBlocksFromStaging(tile_n_blks);
                    }
                    if (self.p5_cache_dir != null and tile_n_blks > 0) {
                        for (tile_blk_base .. tile_blk_base + tile_n_blks) |blk_id| {
                            const blk_step: u64 = @intCast((blk_id + 1) * meta_size - 1);
                            if (try self.planP5CacheSingleBlockIngest(blk_id, blk_step)) |dst_slot| {
                                try self.quantizeSingleBlockToCompressedKvSlot(skv, blk_id * meta_size, skv.capacity, dst_slot);
                            }
                        }
                    }

                    cmd = try self.device.beginCommandBuffer();
                    enc = try cmd.beginComputeEncoderConcurrent();
                    enc_active = true;
                }
            }
            if (self.bg_summary_kv) |*bgkv| {
                if (meta_size > 0) {
                    const written = @min(active_prompt.len / meta_size, bgkv.capacity);
                    self.bg_blocks_written = written;
                    bgkv.len = written;
                }
            }
            self.counters.decoder_local_steps[0] += @intCast(n_pref[1] * r_1 + active_prompt.len);

            const last_tok_off = swa_tok_out_off + @as(u64, @intCast((last_tile_len - 1) * d_0_dec)) * @sizeOf(f32);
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
            skv.len = @min(active_prompt.len, @as(usize, self.effective_swa_window) + 1);
            self.active_dec0_chunk_idx = q_counts[1];

            if (r_counts[0] > 0) {
                self.dec_kv[0].len = r_1;
                const last_u_off = swa_u_all_off + @as(u64, @intCast((last_tile_n_chunks - 1) * r_1 * d_0_dec)) * @sizeOf(f32);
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
        self.commitPendingCompressedKvWrites();

        if (st.capture_prefix_out) |out_slot| {
            if (out_slot.*) |*old| old.deinit();
            out_slot.* = pending_capture;
            pending_capture = null;
        }

        // Sample pre-release & pre-free high-water strictly BEFORE lower-encoder release and `defer` frees.
        self.emitMemoryPhase(.post_prefill_pre_release);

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
        if (phase == .decode) {
            self.causal_routes_invalidated_by_decode = true;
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
            try self.encodeDecEmbedLookup(
                enc,
                BufferSlice.at(&self.token_staging, tok_stage_off),
                tok_emb,
                1,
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
        self.causal_routes_invalidated_by_decode = true;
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
            try self.encodeDecEmbedLookup(
                enc,
                BufferSlice.at(&self.token_staging, tok_stage_off),
                tok_emb,
                1,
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
        self.causal_routes_invalidated_by_decode = true;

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
            try self.encodeDecEmbedLookup(
                enc,
                BufferSlice.whole(&self.token_staging),
                tok_emb,
                1,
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
            try self.encodeDecEmbedLookup(
                enc,
                BufferSlice.whole(&self.token_staging),
                tok_emb,
                1,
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

        if (self.lower_encoders_released or self.weights.lowerEncodersReleased()) {
            return error.LowerEncodersReleased;
        }

        if (self.config.mode == .hier_gen_meta and self.meta_pending_len > self.open_tokens_len) {
            return error.UnsupportedMode;
        }

        self.counters.eos_hit = false;
        try self.penalty_state.recordPromptTokens(self.allocator, tokens);
        if (self.config.mode == .hier_gen and self.isCausalHierPrefill()) {
            const app_prof_t0 = profiler_mod.hostTimeNs();
            self.in_prefill_profile_scope = true;
            defer {
                self.in_prefill_profile_scope = false;
                self.prefill_profile.total_prefill_ns += profiler_mod.hostTimeNs() -| app_prof_t0;
            }
            try self.ingestCausalHierSpan(tokens, .prefill, true);
            self.counters.tokens_prefilled += @intCast(tokens.len);
            self.has_gpu_argmax_tok = self.canUseGpuArgmax();
            return;
        }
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

    /// Phase VI (P6-G1) opt-in pre-step hook for open-loop `fixed_step_trace` replay and
    /// 0-lag exact-mass decode oracles (`exact_mass_shared_lag0`, `exact_mass_perlayer_lag0`).
    /// Zero overhead when inactive (`sparse_router_mode != .fixed_trace` and `phase6_oracle_intervention == .none`).
    fn preparePhase6DecodeStep(self: *MetalSession, tok: u32) RuntimeError!void {
        if (self.isDenseExactDecode() or self.effective_sparse_recall_k == 0) return;
        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        if (meta_size == 0) return;
        const p = self.swa_tokens_written;
        const elig_raw = photon.ops.eligibleRecallBlockCount(p / meta_size, meta_size, self.effective_swa_window);
        const elig = if (self.bg_summary_kv != null) @min(elig_raw, self.bg_blocks_written) else elig_raw;
        const k_blk: usize = @intCast(self.effective_sparse_recall_k);

        // 1. Open-loop multi-step fixed trace replay.
        if (self.config.sparse_router_mode == .fixed_trace) {
            if (self.config.fixed_step_trace) |fst| {
                if (fst.len > 0 and elig > 0) {
                    const idx = @min(self.fixed_step_trace_cursor, fst.len - 1);
                    const n_sel = selectBlocksNonQuery(
                        .fixed_trace,
                        elig,
                        k_blk,
                        self.config.router_seed,
                        @intCast(p),
                        fst[idx],
                        &self.pending_recall_blocks,
                    );
                    self.pending_recall_count = n_sel;
                    self.recall_kv_dirty = (n_sel > 0);
                    self.last_eligible_blocks = elig;
                    self.fixed_step_trace_cursor += 1;
                    if (n_sel == 0) {
                        self.resident_recall_count = 0;
                        if (self.recall_kv) |*rkv| rkv.len = 0;
                    }
                }
            }
            return;
        }

        const interv = self.config.phase6_oracle_intervention;
        if (!interv.needsExactKvCapture()) return;
        if (elig == 0 or self.oracle_exact_k == null or self.router_raw_scores == null or self.router_block_scores == null) return;

        // Flush any deferred prefix cleanly before the GDN-preserving 0-lag probe.
        if (self.dec0_prefix_pending) {
            var fcmd = try self.device.beginCommandBuffer();
            defer fcmd.deinit();
            {
                var fenc = try fcmd.beginComputeEncoderConcurrent();
                errdefer fenc.end();
                try self.encodeFlushPendingDec0Prefix(&fenc);
                fenc.end();
            }
            _ = try PhotonKernelLib.submitAndProfile(&fcmd, &self.profiler, "p6_g1_lag0_flush_prefix");
        }

        // Back up GDN state so the probe never mutates recurrent state.
        var gdn_backup: ?Buffer = null;
        defer if (gdn_backup) |*gb| gb.deinit();
        if (self.swa_gdn.buf) |*sgb| {
            gdn_backup = try self.device.allocPrivate(@intCast(sgb.logical_bytes));
        }

        try self.token_staging.writeSlice(u32, &.{tok});
        const tok_emb = BufferSlice.at(&self.decode_arena, self.decode_layout.step_vec);
        const probe_dummy_out = BufferSlice.at(&self.decode_arena, self.decode_layout.local_out);

        if (interv == .exact_mass_shared_lag0) {
            const saved_rmode = self.config.sparse_router_mode;
            self.config.sparse_router_mode = .candidate_exact_mass_oracle;
            defer self.config.sparse_router_mode = saved_rmode;

            var pcmd = try self.device.beginCommandBuffer();
            defer pcmd.deinit();
            if (gdn_backup) |*gb| {
                try pcmd.encodeBlitCopy(&self.swa_gdn.buf.?, 0, gb, 0, self.swa_gdn.buf.?.logical_bytes);
            }
            {
                var penc = try pcmd.beginComputeEncoderConcurrent();
                errdefer penc.end();
                try self.encodeDecEmbedLookup(&penc, BufferSlice.whole(&self.token_staging), tok_emb, 1);
                penc.memoryBarrier();
                try self.encodeStepSwaDec0TokensBatchEx(&penc, tok_emb, 1, probe_dummy_out, elig, true);
                penc.end();
            }
            if (gdn_backup) |*gb| {
                try pcmd.encodeBlitCopy(gb, 0, &self.swa_gdn.buf.?, 0, self.swa_gdn.buf.?.logical_bytes);
            }
            _ = try PhotonKernelLib.submitAndProfile(&pcmd, &self.profiler, "p6_g1_exact_mass_shared_lag0");

            const scores = try self.router_block_scores.?.asSliceMut(f32);
            const n_sel = selectCausalGroupExactBlocks(
                elig,
                k_blk,
                @intCast(self.config.p5_pin_sink_blocks),
                scores[0..elig],
                &self.pending_recall_blocks,
            );
            self.pending_recall_count = n_sel;
            self.recall_kv_dirty = (n_sel > 0);
            self.last_eligible_blocks = elig;
            self.router_refresh_events += 1;
            if (n_sel == 0) {
                self.resident_recall_count = 0;
                if (self.recall_kv) |*rkv| rkv.len = 0;
            }
            return;
        }

        // `.exact_mass_perlayer_lag0`: probe exact post-RoPE `q_t` per full-attention layer
        // with `disable_recall_and_bg = true` and `p6_probe_q_only = true` (zero side effects on
        // `bg_summary_kv`, `compressed_kv_i8`, `oracle_exact_k`, `p5_decode_pending_*`, `activeTokenRecSlice`,
        // or `swa_gdn`), score each layer independently against `oracle_exact_k[li]` (`mode=3`), and
        // prebuild per-layer exact block sets + per-layer disjoint bg frontiers before the real decode CB.
        var tmp_probe = try MetalG1StepProbe.initAllFullAttnLayers(self.device, cfg);
        defer tmp_probe.deinit();
        const saved_probe = self.g1_step_probe;
        self.g1_step_probe = &tmp_probe;
        self.p6_probe_q_only = true;
        defer {
            self.p6_probe_q_only = false;
            self.g1_step_probe = saved_probe;
        }

        {
            var pcmd = try self.device.beginCommandBuffer();
            defer pcmd.deinit();
            if (gdn_backup) |*gb| {
                try pcmd.encodeBlitCopy(&self.swa_gdn.buf.?, 0, gb, 0, self.swa_gdn.buf.?.logical_bytes);
            }
            {
                var penc = try pcmd.beginComputeEncoderConcurrent();
                errdefer penc.end();
                try self.encodeDecEmbedLookup(&penc, BufferSlice.whole(&self.token_staging), tok_emb, 1);
                penc.memoryBarrier();
                try self.encodeStepSwaDec0TokensBatchEx(&penc, tok_emb, 1, probe_dummy_out, 0, true);
                penc.end();
            }
            if (gdn_backup) |*gb| {
                try pcmd.encodeBlitCopy(gb, 0, &self.swa_gdn.buf.?, 0, self.swa_gdn.buf.?.logical_bytes);
            }
            _ = try PhotonKernelLib.submitAndProfile(&pcmd, &self.profiler, "p6_g1_exact_mass_perlayer_qprobe");
        }
        self.p6_probe_q_only = false;
        self.g1_step_probe = saved_probe;

        const gbuf = if (tmp_probe.buf) |*b| b else return;
        const okv = &self.oracle_exact_k.?;
        const want_bg = self.config.one_softmax_bg_mode != .none and
            self.p5_layer_bg_node_ids != null and self.p5_layer_bg_log_w != null;
        const b_stride = self.p5_layer_bg_stride;

        for (0..tmp_probe.n_slots) |si| {
            const sl = &tmp_probe.slots[si];
            const ok_bufs = try okv.layerBuffers(sl.layer_idx);
            var scmd = try self.device.beginCommandBuffer();
            defer scmd.deinit();
            {
                var senc = try scmd.beginComputeEncoderConcurrent();
                errdefer senc.end();
                try self.kernels.encodeScoreBlocksQueryAware(
                    &senc,
                    BufferSlice.at(gbuf, sl.q_off),
                    ok_bufs.k_cache,
                    ok_bufs.k_cache,
                    BufferSlice.whole(&self.router_raw_scores.?),
                    BufferSlice.whole(&self.router_block_scores.?),
                    elig,
                    meta_size,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    3, // candidate_exact_mass_oracle
                    self.config.router_hybrid_alpha,
                    self.config.router_inv_temp,
                    1.0,
                    false,
                );
                senc.end();
            }
            _ = try PhotonKernelLib.submitAndProfile(&scmd, &self.profiler, "p6_g1_exact_mass_perlayer_score");

            const rbs = try self.router_block_scores.?.asSliceConst(f32);
            const n_sel = selectCausalGroupExactBlocks(
                elig,
                k_blk,
                @intCast(self.config.p5_pin_sink_blocks),
                rbs[0..elig],
                &self.p6_perlayer_decode_blocks[si],
            );
            self.p6_perlayer_decode_counts[si] = n_sel;
            if (want_bg) {
                const all_ids = try self.p5_layer_bg_node_ids.?.asSliceMut(u32);
                const all_lw = try self.p5_layer_bg_log_w.?.asSliceMut(f32);
                const l_ids = all_ids[si * b_stride ..][0..b_stride];
                const l_lw = all_lw[si * b_stride ..][0..b_stride];
                const fsum = try buildDisjointBgFrontierChecked(
                    self.config.one_softmax_bg_mode,
                    elig,
                    self.p6_perlayer_decode_blocks[si][0..n_sel],
                    rbs[0..elig],
                    @intCast(self.config.bg_adaptive_top_m),
                    self.bg_tree_l1_base,
                    self.bg_tree_l2_base,
                    meta_size,
                    self.config.bg_log_w_bias,
                    l_ids,
                    l_lw,
                );
                self.p6_perlayer_decode_bg_counts[si] = fsum.frontier_len;
            } else {
                self.p6_perlayer_decode_bg_counts[si] = 0;
            }
        }
        self.p6_perlayer_decode_active = true;
        self.last_eligible_blocks = elig;
        self.router_refresh_events += 1;
        if (tmp_probe.n_slots > 0) {
            const last_s = tmp_probe.n_slots - 1;
            const n_last = self.p6_perlayer_decode_counts[last_s];
            if (n_last > 0) {
                @memcpy(self.pending_recall_blocks[0..n_last], self.p6_perlayer_decode_blocks[last_s][0..n_last]);
            }
            self.pending_recall_count = n_last;
            self.recall_kv_dirty = false;
        }
    }

    /// Executes a single autoregressive decode step from `self.last_logits`.
    pub fn stepToken(self: *MetalSession) RuntimeError!StepResult {
        const prepared = try self.beginDecodeStep();
        if (!prepared.needs_gpu) return prepared.result;
        try self.preparePhase6DecodeStep(prepared.result.token);

        errdefer self.discardPendingCompressedKvWrites();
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
        try self.preparePhase6DecodeStep(token);

        errdefer self.discardPendingCompressedKvWrites();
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
                    try self.encodeDecEmbedLookup(
                        &enc,
                        tok_in_slice,
                        tok_emb,
                        1,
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
            (self.config.phase5_oracle_mode == .none) and
            (self.state_probe == null) and
            (!cfg.hasAnyGdnLayer()) and
            (self.compressed_kv_i8 == null) and
            (self.config.sparse_router_mode == .lightning_indexer) and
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
        if (self.effective_sparse_recall_k == 0) return "disabled";
        return @tagName(self.config.sparse_router_mode);
    }

    pub fn lastEligibleBlocks(self: *const MetalSession) usize {
        return self.last_eligible_blocks;
    }

    pub fn routerRefreshEvents(self: *const MetalSession) u64 {
        return self.router_refresh_events;
    }

    pub fn lastRouterBlockScores(self: *const MetalSession) RuntimeError![]const f32 {
        if (self.last_eligible_blocks == 0) return &.{};
        switch (self.config.sparse_router_mode) {
            .recent_eligible, .random_eligible, .needle_oracle => return &.{},
            else => {},
        }
        if (self.router_block_scores) |*b| {
            const s = try b.asSliceConst(f32);
            return s[0..@min(self.last_eligible_blocks, s.len)];
        }
        if (self.recall_scores_readback) |*b| {
            const s = try b.asSliceConst(f32);
            return s[0..@min(self.last_eligible_blocks, s.len)];
        }
        return &.{};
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
        const bg_alloc = if (self.bg_summary_kv) |*bkv| bkv.allocatedBytes() else 0;
        const bg_mm_alloc = if (self.bg_k_minmax) |*mm| mm.allocatedBytes() else 0;
        const router_scratch_alloc = (if (self.router_raw_scores) |*b| b.allocated_bytes else 0) +
            (if (self.router_block_scores) |*b| b.allocated_bytes else 0) +
            (if (self.p5_layer_bg_log_w) |*b| b.allocated_bytes else 0) +
            (if (self.p5_layer_bg_node_ids) |*b| b.allocated_bytes else 0) +
            (if (self.p5_layer_ckv_src_slots) |*b| b.allocated_bytes else 0) +
            (if (self.p5_layer_ckv_dst_slots) |*b| b.allocated_bytes else 0);
        const recall_kv_alloc = if (self.recall_kv) |*rkv| rkv.allocatedBytes() else 0;
        const indexer_k_alloc = if (self.indexer_k_buf) |*ib| ib.allocated_bytes else 0;

        const ckv_alloc = if (self.compressed_kv_i8) |*ckv| ckv.allocatedBytes() else 0;
        const ckv_logical = if (self.compressed_kv_i8) |*ckv| ckv.logicalBytes() else 0;
        const ckv_buf_logical = if (self.compressed_kv_i8) |*ckv| ckv.bufferLogicalBytes() else 0;
        const ckv_aux_logical = (if (self.compressed_kv_src_slots) |*b| b.logical_bytes else 0) +
            (if (self.compressed_kv_dst_slots) |*b| b.logical_bytes else 0) +
            (if (self.compressed_kv_write_slots) |*b| b.logical_bytes else 0);
        const ckv_aux_alloc = (if (self.compressed_kv_src_slots) |*b| b.allocated_bytes else 0) +
            (if (self.compressed_kv_dst_slots) |*b| b.allocated_bytes else 0) +
            (if (self.compressed_kv_write_slots) |*b| b.allocated_bytes else 0);
        const ckv_dir_bytes = if (self.compressed_kv_index) |*idx| idx.directoryBytes() else 0;
        const ckv_sub_alloc = ckv_alloc + ckv_aux_alloc + ckv_dir_bytes;
        const ckv_slot_cap = if (self.compressed_kv_index) |*idx| idx.slot_cap else 0;
        const ckv_used_slots = if (self.compressed_kv_index) |*idx| idx.used_slots else 0;
        const ckv_pinned_res = if (self.compressed_kv_index) |*idx| idx.pinned_resident else false;
        const ckv_pinned_bytes: u64 = if (ckv_pinned_res) self.compressed_kv_plan.one_block_payload_raw_bytes else 0;
        const ckv_pinned_reserved: u64 = if (ckv_slot_cap > 0) self.compressed_kv_plan.one_block_payload_raw_bytes else 0;
        var p5_extrema_bytes: u64 = 0;
        for (self.p5_extrema_trees) |*t_opt| {
            if (t_opt.*) |*t| p5_extrema_bytes += p5ExtremaTreeMemoryBytes(t);
        }
        if (self.p5_blk_readback_k) |*b| p5_extrema_bytes += b.allocated_bytes;
        if (self.p5_blk_readback_v) |*b| p5_extrema_bytes += b.allocated_bytes;

        var p5_qpool_bytes: u64 = 0;
        for (self.p5_query_pools) |*p_opt| {
            if (p_opt.*) |*p| p5_qpool_bytes += p5QueryPoolMemoryBytes(p);
        }
        if (self.p5_q_readback) |*b| p5_qpool_bytes += b.allocated_bytes;

        const p5_cache_dir_bytes: u64 = (if (self.p5_cache_dir) |*d| d.directoryBytes() else 0) +
            (if (self.p5_cache_single_slot_buf) |*b| b.allocated_bytes else 0);
        const recall_sub_total = recall_kv_alloc + bg_alloc + bg_mm_alloc + router_scratch_alloc + indexer_k_alloc + ckv_sub_alloc + p5_extrema_bytes + p5_qpool_bytes + p5_cache_dir_bytes;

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
            .bg_summary_kv_logical_bytes = if (self.bg_summary_kv) |*bkv| bkv.logicalBytes() else 0,
            .bg_summary_kv_allocated_bytes = bg_alloc,
            .bg_k_minmax_allocated_bytes = bg_mm_alloc,
            .oracle_exact_k_allocated_bytes = if (self.oracle_exact_k) |*ok| ok.allocatedBytes() else 0,
            .router_scratch_allocated_bytes = router_scratch_alloc,
            .swa_kv_allocated_bytes = self.swa_kv.allocatedBytes(),
            .recall_kv_allocated_bytes = recall_kv_alloc,
            .indexer_k_allocated_bytes = indexer_k_alloc,
            .swa_gdn_allocated_bytes = self.swa_gdn.allocatedBytes(),
            .history_tokens_bytes = @as(u64, @intCast(self.history_tokens.items.len)) * @sizeOf(u32),
            .compressed_kv_allocated_bytes = ckv_alloc,
            .compressed_kv_cap_bytes = self.compressed_kv_plan.cap_bytes,
            .compressed_kv_planned_payload_logical_bytes = self.compressed_kv_plan.payload_logical_bytes,
            .compressed_kv_planned_payload_allocated_bytes = self.compressed_kv_plan.payload_allocated_bytes,
            .compressed_kv_planned_subsystem_bytes = self.compressed_kv_plan.subsystem_allocated_bytes,
            .compressed_kv_logical_bytes = ckv_logical,
            .compressed_kv_buffer_logical_bytes = ckv_buf_logical,
            .compressed_kv_aux_logical_bytes = ckv_aux_logical,
            .compressed_kv_aux_allocated_bytes = ckv_aux_alloc,
            .compressed_kv_directory_bytes = ckv_dir_bytes,
            .compressed_kv_subsystem_allocated_bytes = ckv_sub_alloc,
            .compressed_kv_slot_cap = ckv_slot_cap,
            .compressed_kv_used_slots = ckv_used_slots,
            .compressed_kv_residency_blocks = ckv_used_slots,
            .compressed_kv_pinned_bytes = ckv_pinned_bytes,
            .compressed_kv_pinned_reserved_bytes = ckv_pinned_reserved,
            .compressed_kv_cap_rejected = self.compressed_kv_plan.cap_rejected,
            .p5_extrema_tree_bytes = p5_extrema_bytes,
            .p5_query_pool_bytes = p5_qpool_bytes,
            .p5_cache_directory_bytes = p5_cache_dir_bytes,
            .recall_subsystem_total_allocated_bytes = recall_sub_total,
        };
    }

    /// Phase IV (P4-G3): Diagnostic helper comparing materialized `recall_kv` vs `oracle_exact_k`
    /// on the exact `resident_recall_blocks` across all full-attention layers.
    pub fn measureRecallKvFidelityVsExactOracle(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
    ) RuntimeError!RecallKvFidelityReport {
        const rkv = if (self.recall_kv) |*r| r else return .{};
        const okv = if (self.oracle_exact_k) |*o| o else return .{};
        const n_sel = self.resident_recall_count;
        if (n_sel == 0) return .{};

        const cfg = &self.weights.config;
        const meta_size = self.cum_strides[cfg.num_levels];
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const blk_elems = meta_size * kv_dim;
        const blk_bytes = @as(u64, @intCast(blk_elems)) * @sizeOf(f32);

        var rep = RecallKvFidelityReport{
            .n_blocks_measured = n_sel,
            .min_k_cos = 1.0,
            .min_v_cos = 1.0,
        };
        var sum_kc: f64 = 0.0;
        var sum_vc: f64 = 0.0;
        var sum_kl2: f64 = 0.0;
        var sum_vl2: f64 = 0.0;

        for (0..cfg.decLayersAt(0)) |li| {
            if (!rkv.hasLayer(li) or !okv.hasLayer(li)) continue;
            const rbufs = try rkv.layerBuffers(li);
            const obufs = try okv.layerBuffers(li);

            var l_k_dot: f64 = 0.0;
            var l_k_rn: f64 = 0.0;
            var l_k_on: f64 = 0.0;
            var l_k_diff: f64 = 0.0;
            var l_v_dot: f64 = 0.0;
            var l_v_rn: f64 = 0.0;
            var l_v_on: f64 = 0.0;
            var l_v_diff: f64 = 0.0;

            for (0..n_sel) |slot| {
                const blk: usize = self.resident_recall_blocks[slot];
                if ((blk + 1) * meta_size > okv.capacity) continue;
                const r_off = @as(u64, @intCast(slot)) * blk_bytes;
                const o_off = @as(u64, @intCast(blk)) * blk_bytes;

                const rk = try self.readbackPrivateSlice(allocator, BufferSlice.at(rbufs.k_cache.buffer, rbufs.k_cache.offset + r_off), blk_elems);
                defer allocator.free(rk);
                const ok = try self.readbackPrivateSlice(allocator, BufferSlice.at(obufs.k_cache.buffer, obufs.k_cache.offset + o_off), blk_elems);
                defer allocator.free(ok);
                const rv = try self.readbackPrivateSlice(allocator, BufferSlice.at(rbufs.v_cache.buffer, rbufs.v_cache.offset + r_off), blk_elems);
                defer allocator.free(rv);
                const ov = try self.readbackPrivateSlice(allocator, BufferSlice.at(obufs.v_cache.buffer, obufs.v_cache.offset + o_off), blk_elems);
                defer allocator.free(ov);

                for (0..blk_elems) |i| {
                    const rkf: f64 = rk[i];
                    const okf: f64 = ok[i];
                    const rvf: f64 = rv[i];
                    const ovf: f64 = ov[i];
                    if (!std.math.isFinite(rkf) or !std.math.isFinite(okf) or !std.math.isFinite(rvf) or !std.math.isFinite(ovf)) {
                        rep.has_non_finite = true;
                    }
                    const dk = rkf - okf;
                    l_k_dot += rkf * okf;
                    l_k_rn += rkf * rkf;
                    l_k_on += okf * okf;
                    l_k_diff += dk * dk;

                    const dv = rvf - ovf;
                    l_v_dot += rvf * ovf;
                    l_v_rn += rvf * rvf;
                    l_v_on += ovf * ovf;
                    l_v_diff += dv * dv;
                }
            }
            const kc = l_k_dot / @max(@sqrt(l_k_rn * l_k_on), 1e-12);
            const vc = l_v_dot / @max(@sqrt(l_v_rn * l_v_on), 1e-12);
            const kl2 = @sqrt(l_k_diff / @max(l_k_on, 1e-12));
            const vl2 = @sqrt(l_v_diff / @max(l_v_on, 1e-12));
            if (!std.math.isFinite(kc) or !std.math.isFinite(vc) or !std.math.isFinite(kl2) or !std.math.isFinite(vl2)) {
                rep.has_non_finite = true;
            }
            sum_kc += kc;
            sum_vc += vc;
            sum_kl2 += kl2;
            sum_vl2 += vl2;
            if (kc < rep.min_k_cos) rep.min_k_cos = kc;
            if (vc < rep.min_v_cos) rep.min_v_cos = vc;
            if (kl2 > rep.max_k_rel_l2) rep.max_k_rel_l2 = kl2;
            if (vl2 > rep.max_v_rel_l2) rep.max_v_rel_l2 = vl2;
            rep.n_layers_measured += 1;
        }
        if (rep.n_layers_measured > 0) {
            const nl: f64 = @floatFromInt(rep.n_layers_measured);
            rep.mean_k_cos = sum_kc / nl;
            rep.mean_v_cos = sum_vc / nl;
            rep.mean_k_rel_l2 = sum_kl2 / nl;
            rep.mean_v_rel_l2 = sum_vl2 / nl;
        }
        return rep;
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

    /// P5-G1 diagnostic readback of persistent GDN `conv_state` and `ssm_state` (`S_t`) for `dec[1]` layer `layer_idx`.
    pub fn readSwaGdnLayerState(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
        layer_idx: usize,
    ) RuntimeError!MetalGdnStateSnapshot {
        const slices = try self.swa_gdn.layerState(layer_idx);
        const conv = try self.readbackPrivateSlice(allocator, slices.conv_state, self.swa_gdn.conv_elems);
        errdefer allocator.free(conv);
        const ssm = try self.readbackPrivateSlice(allocator, slices.ssm_state, self.swa_gdn.ssm_elems);
        return .{ .allocator = allocator, .conv_state = conv, .ssm_state = ssm };
    }

    /// P5-G1 diagnostic readback of Qwen3.8 GDN gate parameters (`a_log`, `dt_bias`) for `dec[1]` layer `layer_idx`.
    pub fn readGdnLayerGateParams(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
        layer_idx: usize,
    ) RuntimeError!MetalGdnGateParamsSnapshot {
        const cfg = &self.weights.config;
        const lw = self.weights.decoder(0).layerWeights(layer_idx);
        const gdn_w = lw.gdn orelse return error.InvalidInputShape;
        const hv = cfg.linear_num_value_heads;
        const a_log = try self.readbackPrivateSlice(allocator, gdn_w.a_log, hv);
        errdefer allocator.free(a_log);
        const dt_bias = try self.readbackPrivateSlice(allocator, gdn_w.dt_bias, hv);
        return .{ .allocator = allocator, .a_log = a_log, .dt_bias = dt_bias };
    }

    /// P5-G1 diagnostic readback of retained exact candidate K/V rows `[start_pos .. start_pos + count)`
    /// from `oracle_exact_k` for full-attention `dec[1]` layer `layer_idx`.
    pub fn readOracleExactKvLayer(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
        layer_idx: usize,
        start_pos: usize,
        count: usize,
    ) RuntimeError!MetalKvLayerSnapshot {
        const okv = if (self.oracle_exact_k) |*o| o else return error.KvCacheOverflow;
        if (!okv.hasLayer(layer_idx) or start_pos + count > okv.capacity) return error.KvCacheOverflow;
        const cfg = &self.weights.config;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const bufs = try okv.layerBuffers(layer_idx);
        const byte_off = @as(u64, @intCast(start_pos * kv_dim)) * @sizeOf(f32);
        const elems = count * kv_dim;
        const k = try self.readbackPrivateSlice(allocator, BufferSlice.at(bufs.k_cache.buffer, bufs.k_cache.offset + byte_off), elems);
        errdefer allocator.free(k);
        const v = try self.readbackPrivateSlice(allocator, BufferSlice.at(bufs.v_cache.buffer, bufs.v_cache.offset + byte_off), elems);
        return .{ .allocator = allocator, .k = k, .v = v };
    }

    /// P5-G1 diagnostic readback of active SWA ring K/V rows in chronological order `[start_pos .. start_pos + count)`.
    pub fn readSwaRingKvLayer(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
        layer_idx: usize,
    ) RuntimeError!MetalSwaRingSnapshot {
        const skv = &self.swa_kv;
        if (!skv.hasLayer(layer_idx)) return error.KvCacheOverflow;
        const cfg = &self.weights.config;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const count = @min(self.swa_tokens_written, skv.capacity);
        const start_pos = self.swa_tokens_written - count;
        if (count == 0) {
            return .{
                .allocator = allocator,
                .k = try allocator.alloc(f32, 0),
                .v = try allocator.alloc(f32, 0),
                .start_pos = 0,
                .count = 0,
            };
        }
        const bufs = try skv.layerBuffers(layer_idx);
        const raw_k = try self.readbackPrivateSlice(allocator, bufs.k_cache, skv.capacity * kv_dim);
        defer allocator.free(raw_k);
        const raw_v = try self.readbackPrivateSlice(allocator, bufs.v_cache, skv.capacity * kv_dim);
        defer allocator.free(raw_v);

        const k_out = try allocator.alloc(f32, count * kv_dim);
        errdefer allocator.free(k_out);
        const v_out = try allocator.alloc(f32, count * kv_dim);
        for (0..count) |i| {
            const slot = (start_pos + i) % skv.capacity;
            @memcpy(k_out[i * kv_dim .. (i + 1) * kv_dim], raw_k[slot * kv_dim .. (slot + 1) * kv_dim]);
            @memcpy(v_out[i * kv_dim .. (i + 1) * kv_dim], raw_v[slot * kv_dim .. (slot + 1) * kv_dim]);
        }
        return .{
            .allocator = allocator,
            .k = k_out,
            .v = v_out,
            .start_pos = start_pos,
            .count = count,
        };
    }

    /// P5-G1 diagnostic readback of encoder KV rows `[start_pos .. start_pos + count)` at level `lvl` (FP32 KV).
    pub fn readEncKvLayer(
        self: *const MetalSession,
        allocator: std.mem.Allocator,
        lvl: usize,
        layer_idx: usize,
        start_pos: usize,
        count: usize,
    ) RuntimeError!MetalKvLayerSnapshot {
        if (lvl >= self.enc_kv.len) return error.KvCacheOverflow;
        const ekv = &self.enc_kv[lvl];
        if (!ekv.isAllocated() or ekv.precision != .f32 or !ekv.hasLayer(layer_idx) or start_pos + count > ekv.capacity) {
            return error.KvCacheOverflow;
        }
        const cfg = &self.weights.config;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const bufs = try ekv.layerBuffers(layer_idx);
        const byte_off = @as(u64, @intCast(start_pos * kv_dim)) * @sizeOf(f32);
        const elems = count * kv_dim;
        const k = try self.readbackPrivateSlice(allocator, BufferSlice.at(bufs.k_cache.buffer, bufs.k_cache.offset + byte_off), elems);
        errdefer allocator.free(k);
        const v = try self.readbackPrivateSlice(allocator, BufferSlice.at(bufs.v_cache.buffer, bufs.v_cache.offset + byte_off), elems);
        return .{ .allocator = allocator, .k = k, .v = v };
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
    const f16_scratch_off = if (need_f16) blk: {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const max_layer_in = @max(d_model, @max(q_dim, cfg.d_ff));
        const max_conv_in = n_counts[1] * d_model;
        const max_lm_in = seq_len * d_0_dec;
        const max_swa_rows: usize = @max(n_counts[1] * cfg.prefix_lens[0], seq_len - 1);
        const max_f16_elems = @max(
            @max(max_stack_seq, max_swa_rows) * max_layer_in,
            @max(max_chunk_norm_elems, @max(max_conv_in, max_lm_in)),
        );
        break :blk try scratch_planner.reserveHalfs(max_f16_elems);
    } else 0;

    var scratch_buf = try device.allocPrivate(scratch_planner.totalBytes());
    defer scratch_buf.deinit();

    var shared_kv = try MetalKvCache.init(device, cfg.maxStackLayers(), cfg.n_kv_heads, cfg.head_dim, max_stack_seq);
    defer shared_kv.deinit();

    const trace_lin = LinearContext{
        .kernels = kernels,
        .int8 = if (owned_int8) |*ik| ik else null,
        .gdn = if (owned_gdn) |*gk| gk else null,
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
    try kernels.encodeEmbedLookupTyped(&enc, BufferSlice.whole(&tok_buf), weights.decEmbed(), edec_slice, seq_len, cfg.vocab_size, d_0_dec, weights.dec_embed_is_bf16);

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

        const dec0_mask_tr: u64 = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
        trace_recall_kv = try MetalKvCache.initCompact(device, cfg.decLayersAt(0), dec0_mask_tr, cfg.n_kv_heads, cfg.head_dim, trace_max_elig * meta_stride);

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
                0,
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
    argmax_vals: u64,
    argmax_idxs: u64,
    max_batch: usize,
    max_rows: usize,
    total_bytes: usize,

    fn plan(
        cfg: *const PhotonConfig,
        max_batch: usize,
        precision: WeightPrecision,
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
        const f16_scratch = if (need_f16) blk: {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const max_layer_in = @max(cfg.d_model, @max(q_dim, cfg.d_ff));
            const max_f16_elems = @max(max_rows * max_layer_in, mb * max_flat_top);
            break :blk try planner.reserveHalfs(max_f16_elems);
        } else 0;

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
        const layout = try BatchedRecGenArenaLayout.plan(cfg, mb, weights.precision);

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
        try self.kernels.encodeEmbedLookupTyped(enc, tok_in_slice, self.weights.decEmbed(), tok_emb, c, cfg.vocab_size, d_0_dec, self.weights.dec_embed_is_bf16);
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
