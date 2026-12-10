const std = @import("std");
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const metal = refract.metal;
const generation = refract.generation;
const conversion = refract.conversion;

const Device = metal.Device;
const Buffer = metal.Buffer;
const ComputeEncoder = metal.ComputeEncoder;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalKvCache = metal.MetalKvCache;
const KvCacheBuffers = metal.KvCacheBuffers;
const KvPrecision = metal.KvPrecision;
const WeightPrecision = metal.photon_weights.WeightPrecision;
const MetalLinearWeight = metal.photon_weights.MetalLinearWeight;
const MatrixOffset = metal.photon_weights.MatrixOffset;
const LayerOffsets = metal.photon_weights.LayerOffsets;
const MetalTransformerLayerWeights = metal.photon_weights.MetalTransformerLayerWeights;
const TransformerScratchBuffers = metal.TransformerScratchBuffers;
const TransformerLayerConfig = metal.TransformerLayerConfig;
const SplitKScratchBuffers = metal.SplitKScratchBuffers;
const SPLITK_MAX_SPLITS = metal.SPLITK_MAX_SPLITS;
const SafetensorsFile = model.SafetensorsFile;
const ShardedSafetensors = model.ShardedSafetensors;
const TeacherConfig = conversion.TeacherConfig;
const TeacherWeights = conversion.TeacherWeights;
const TeacherKvCache = conversion.TeacherKvCache;
const NeedleTrial = conversion.metal_distill.NeedleTrial;

const SLICE_ALIGN_F32: u64 = 16;
const SLICE_ALIGN_I8: u64 = 64;
pub const PREFILL_CHUNK_TOKENS: usize = 512;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn sliceAlignFor(precision: WeightPrecision) u64 {
    return if (precision.isQuantizedI8()) SLICE_ALIGN_I8 else SLICE_ALIGN_F32;
}

const WeightLayoutBuilder = struct {
    precision: WeightPrecision,
    slice_align: u64,
    cursor: u64 = 0,
    tensor_bytes: u64 = 0,
    fp32_reference_bytes: u64 = 0,
    linear_fp32_bytes: u64 = 0,
    linear_quantized_bytes: u64 = 0,
    quantized_matrix_count: usize = 0,

    fn init(precision: WeightPrecision) WeightLayoutBuilder {
        return .{
            .precision = precision,
            .slice_align = sliceAlignFor(precision),
        };
    }

    fn reserveRaw(self: *WeightLayoutBuilder, bytes: u64) !u64 {
        const aligned = alignUp(self.cursor, self.slice_align);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn reserveF32(self: *WeightLayoutBuilder, elems: usize) !u64 {
        const bytes: u64 = @intCast(std.math.mul(usize, elems, @sizeOf(f32)) catch return error.ByteSizeOverflow);
        const off = try self.reserveRaw(bytes);
        self.tensor_bytes += bytes;
        self.fp32_reference_bytes += bytes;
        return off;
    }

    fn reserveLinear(self: *WeightLayoutBuilder, rows: usize, cols: usize) !MatrixOffset {
        const elems = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const fp32_bytes: u64 = @intCast(std.math.mul(usize, elems, @sizeOf(f32)) catch return error.ByteSizeOverflow);
        if (!self.precision.isQuantizedI8()) {
            const data_off = try self.reserveRaw(fp32_bytes);
            self.tensor_bytes += fp32_bytes;
            self.fp32_reference_bytes += fp32_bytes;
            return .{ .data = data_off, .scales = 0 };
        }
        const i8_bytes: u64 = @intCast(elems);
        const scale_bytes: u64 = @intCast(std.math.mul(usize, rows, @sizeOf(f32)) catch return error.ByteSizeOverflow);
        const data_off = try self.reserveRaw(i8_bytes);
        const scale_off = try self.reserveRaw(scale_bytes);
        const q_bytes = i8_bytes + scale_bytes;
        self.tensor_bytes += q_bytes;
        self.fp32_reference_bytes += fp32_bytes;
        self.linear_fp32_bytes += fp32_bytes;
        self.linear_quantized_bytes += q_bytes;
        self.quantized_matrix_count += 1;
        return .{ .data = data_off, .scales = scale_off };
    }

    fn totalBytes(self: WeightLayoutBuilder) usize {
        return @intCast(@max(alignUp(self.cursor, self.slice_align), self.slice_align));
    }
};

fn writeF32SliceAt(dst_bytes: []u8, offset: u64, values: []const f32) !void {
    const src = std.mem.sliceAsBytes(values);
    const off: usize = @intCast(offset);
    if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[off .. off + src.len], src);
}

fn writeLinearF32At(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offset: MatrixOffset,
    precision: WeightPrecision,
    values: []const f32,
    rows: usize,
    cols: usize,
) !void {
    if (!precision.isQuantizedI8()) {
        return writeF32SliceAt(dst_bytes, offset.data, values);
    }
    var q = try core.quant.quantizeRowWiseI8(allocator, values, rows, cols);
    defer q.deinit();

    const data_src = std.mem.sliceAsBytes(q.data);
    const data_off: usize = @intCast(offset.data);
    if (data_off + data_src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[data_off .. data_off + data_src.len], data_src);

    const scale_src = std.mem.sliceAsBytes(q.scales);
    const scale_off: usize = @intCast(offset.scales);
    if (scale_off + scale_src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[scale_off .. scale_off + scale_src.len], scale_src);
}

fn loadSafetensorsCheckedF32(
    sf: anytype,
    name: []const u8,
    expected_shape: []const usize,
    scratch_f32: []f32,
) ![]const f32 {
    const info = sf.findTensor(name) orelse return error.TensorNotFound;
    if (info.shape.len != expected_shape.len) return error.ShapeMismatch;
    var expected_numel: usize = 1;
    for (info.shape, expected_shape) |actual, expected| {
        if (actual != expected) return error.ShapeMismatch;
        expected_numel *= expected;
    }
    if (expected_numel > scratch_f32.len) return error.BufferTooSmall;
    const dst = scratch_f32[0..expected_numel];
    try sf.copyTensorAsF32(name, dst);
    return dst;
}

fn fmtLayerName(buf: *[128]u8, comptime fmt: []const u8, layer_idx: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{layer_idx}) catch unreachable;
}

/// GPU-resident flat `LlamaForCausalLM` weights (benchmark-only).
/// Supports exact FP32 (`.f32`) and symmetric per-row INT8 (`.i8_row`, `.i8_row_f16` / `i8-nax16`),
/// using the exact same weight layout and quantization scheme as `MetalPhotonWeights`.
pub const VanillaMetalWeights = struct {
    allocator: std.mem.Allocator,
    config: TeacherConfig,
    precision: WeightPrecision,
    buf: Buffer,
    embed_offset: u64,
    lm_head_offset: MatrixOffset,
    layers: []LayerOffsets,
    final_norm_offset: u64,
    tensor_bytes: u64,
    fp32_reference_bytes: u64,
    linear_fp32_bytes: u64,
    linear_quantized_bytes: u64,
    quantized_matrix_count: usize,

    const Plan = struct {
        builder: WeightLayoutBuilder,
        embed_offset: u64,
        lm_head_offset: MatrixOffset,
        layers: []LayerOffsets,
        final_norm_offset: u64,

        fn init(allocator: std.mem.Allocator, cfg: *const TeacherConfig, precision: WeightPrecision) !Plan {
            var b = WeightLayoutBuilder.init(precision);
            const d = cfg.d_model;
            const q_dim = cfg.n_heads * cfg.head_dim;
            const kv_dim = cfg.n_kv_heads * cfg.head_dim;
            const ff = cfg.d_ff;

            const embed_offset = try b.reserveF32(cfg.vocab_size * d);
            const layers = try allocator.alloc(LayerOffsets, cfg.n_layers);
            errdefer allocator.free(layers);

            for (layers) |*lo| {
                lo.* = .{
                    .attn_norm = try b.reserveF32(d),
                    .w_q = try b.reserveLinear(q_dim, d),
                    .w_k = try b.reserveLinear(kv_dim, d),
                    .w_v = try b.reserveLinear(kv_dim, d),
                    .w_o = try b.reserveLinear(d, q_dim),
                    .q_bias = if (cfg.has_qkv_bias) try b.reserveF32(q_dim) else null,
                    .k_bias = if (cfg.has_qkv_bias) try b.reserveF32(kv_dim) else null,
                    .v_bias = if (cfg.has_qkv_bias) try b.reserveF32(kv_dim) else null,
                    .q_norm = if (cfg.has_qk_norm) try b.reserveF32(cfg.head_dim) else null,
                    .k_norm = if (cfg.has_qk_norm) try b.reserveF32(cfg.head_dim) else null,
                    .ffn_norm = try b.reserveF32(d),
                    .w_gate = try b.reserveLinear(ff, d),
                    .w_up = try b.reserveLinear(ff, d),
                    .w_down = try b.reserveLinear(d, ff),
                };
            }
            const final_norm_offset = try b.reserveF32(d);
            // In FP32 with tied embeddings, share the exact embed_tokens slice; in INT8, store
            // per-row quantized lm_head alongside FP32 embed_tokens (identical to MetalPhotonWeights).
            const lm_head_offset: MatrixOffset = if (!precision.isQuantizedI8() and cfg.tie_word_embeddings)
                .{ .data = embed_offset, .scales = 0 }
            else
                try b.reserveLinear(cfg.vocab_size, d);

            return .{
                .builder = b,
                .embed_offset = embed_offset,
                .lm_head_offset = lm_head_offset,
                .layers = layers,
                .final_norm_offset = final_norm_offset,
            };
        }
    };

    pub fn uploadFromDir(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: *Device,
        dir_path: []const u8,
        precision: WeightPrecision,
    ) !VanillaMetalWeights {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);

        const cfg_bytes = try dir.readFileAlloc(io, "config.json", allocator, .unlimited);
        defer allocator.free(cfg_bytes);
        const cfg = try TeacherConfig.parseConfigJson(allocator, cfg_bytes);

        var ssf = try ShardedSafetensors.openDir(allocator, dir, io);
        defer ssf.deinit();

        return uploadFromShardedSafetensors(allocator, device, &ssf, cfg, precision);
    }

    pub fn uploadFromSafetensors(
        allocator: std.mem.Allocator,
        device: *Device,
        sf: *const SafetensorsFile,
        cfg: TeacherConfig,
        precision: WeightPrecision,
    ) !VanillaMetalWeights {
        return uploadFromStore(allocator, device, sf, cfg, precision);
    }

    pub fn uploadFromShardedSafetensors(
        allocator: std.mem.Allocator,
        device: *Device,
        ssf: *const ShardedSafetensors,
        cfg: TeacherConfig,
        precision: WeightPrecision,
    ) !VanillaMetalWeights {
        return uploadFromStore(allocator, device, ssf, cfg, precision);
    }

    fn uploadFromStore(
        allocator: std.mem.Allocator,
        device: *Device,
        sf: anytype,
        raw_cfg: TeacherConfig,
        precision: WeightPrecision,
    ) !VanillaMetalWeights {
        var cfg = raw_cfg;
        cfg.resolveOptionalAttentionFromStore(sf);
        try cfg.validate();
        const plan = try Plan.init(allocator, &cfg, precision);
        errdefer allocator.free(plan.layers);

        const total_bytes = plan.builder.totalBytes();
        var staging = try device.allocShared(total_bytes);
        defer staging.deinit();
        const dst_bytes = try staging.asBytesMut();
        @memset(dst_bytes, 0);

        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;
        const max_elems = @max(cfg.vocab_size * d, @max(ff * d, q_dim * d));
        const tmp_f32 = try allocator.alloc(f32, max_elems);
        defer allocator.free(tmp_f32);

        // Embeddings (FP32) + tied/untied lm_head
        const emb_vals = try loadSafetensorsCheckedF32(sf, "model.embed_tokens.weight", &.{ cfg.vocab_size, d }, tmp_f32);
        try writeF32SliceAt(dst_bytes, plan.embed_offset, emb_vals);
        if (precision.isQuantizedI8() or !cfg.tie_word_embeddings) {
            if (!cfg.tie_word_embeddings and sf.findTensor("lm_head.weight") != null) {
                const head_vals = try loadSafetensorsCheckedF32(sf, "lm_head.weight", &.{ cfg.vocab_size, d }, tmp_f32);
                try writeLinearF32At(allocator, dst_bytes, plan.lm_head_offset, precision, head_vals, cfg.vocab_size, d);
            } else {
                try writeLinearF32At(allocator, dst_bytes, plan.lm_head_offset, precision, emb_vals, cfg.vocab_size, d);
            }
        }

        // Final RMSNorm
        const fnorm_vals = try loadSafetensorsCheckedF32(sf, "model.norm.weight", &.{d}, tmp_f32);
        try writeF32SliceAt(dst_bytes, plan.final_norm_offset, fnorm_vals);

        // Transformer layers
        var name_buf: [128]u8 = undefined;
        for (plan.layers, 0..) |lo, i| {
            const an = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.input_layernorm.weight", i), &.{d}, tmp_f32);
            try writeF32SliceAt(dst_bytes, lo.attn_norm, an);

            const wq = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.q_proj.weight", i), &.{ q_dim, d }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_q, precision, wq, q_dim, d);

            const wk = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.k_proj.weight", i), &.{ kv_dim, d }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_k, precision, wk, kv_dim, d);

            const wv = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.v_proj.weight", i), &.{ kv_dim, d }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_v, precision, wv, kv_dim, d);

            const wo = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.o_proj.weight", i), &.{ d, q_dim }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_o, precision, wo, d, q_dim);

            if (lo.q_bias) |off| {
                const bq = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.q_proj.bias", i), &.{q_dim}, tmp_f32);
                try writeF32SliceAt(dst_bytes, off, bq);
            }
            if (lo.k_bias) |off| {
                const bk = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.k_proj.bias", i), &.{kv_dim}, tmp_f32);
                try writeF32SliceAt(dst_bytes, off, bk);
            }
            if (lo.v_bias) |off| {
                const bv = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.v_proj.bias", i), &.{kv_dim}, tmp_f32);
                try writeF32SliceAt(dst_bytes, off, bv);
            }
            if (lo.q_norm) |off| {
                const qn = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.q_norm.weight", i), &.{cfg.head_dim}, tmp_f32);
                try writeF32SliceAt(dst_bytes, off, qn);
            }
            if (lo.k_norm) |off| {
                const kn = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.self_attn.k_norm.weight", i), &.{cfg.head_dim}, tmp_f32);
                try writeF32SliceAt(dst_bytes, off, kn);
            }

            const fn_w = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.post_attention_layernorm.weight", i), &.{d}, tmp_f32);
            try writeF32SliceAt(dst_bytes, lo.ffn_norm, fn_w);

            const wg = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.mlp.gate_proj.weight", i), &.{ ff, d }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_gate, precision, wg, ff, d);

            const wu = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.mlp.up_proj.weight", i), &.{ ff, d }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_up, precision, wu, ff, d);

            const wd = try loadSafetensorsCheckedF32(sf, fmtLayerName(&name_buf, "model.layers.{d}.mlp.down_proj.weight", i), &.{ d, ff }, tmp_f32);
            try writeLinearF32At(allocator, dst_bytes, lo.w_down, precision, wd, d, ff);
        }

        var priv = try device.allocPrivate(total_bytes);
        errdefer priv.deinit();
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&staging, 0, &priv, 0, staging.logical_bytes);
        _ = try cmd.commitAndWait(null, "vanilla_upload_weights");

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .buf = priv,
            .embed_offset = plan.embed_offset,
            .lm_head_offset = plan.lm_head_offset,
            .layers = plan.layers,
            .final_norm_offset = plan.final_norm_offset,
            .tensor_bytes = plan.builder.tensor_bytes,
            .fp32_reference_bytes = plan.builder.fp32_reference_bytes,
            .linear_fp32_bytes = plan.builder.linear_fp32_bytes,
            .linear_quantized_bytes = plan.builder.linear_quantized_bytes,
            .quantized_matrix_count = plan.builder.quantized_matrix_count,
        };
    }

    pub fn uploadFromTeacherWeights(
        allocator: std.mem.Allocator,
        device: *Device,
        tw: *const TeacherWeights,
        precision: WeightPrecision,
    ) !VanillaMetalWeights {
        const cfg = tw.config;
        const plan = try Plan.init(allocator, &cfg, precision);
        errdefer allocator.free(plan.layers);

        const total_bytes = plan.builder.totalBytes();
        var staging = try device.allocShared(total_bytes);
        defer staging.deinit();
        const dst_bytes = try staging.asBytesMut();
        @memset(dst_bytes, 0);

        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        try writeF32SliceAt(dst_bytes, plan.embed_offset, try tw.embed_tokens.asSliceConst(f32));
        if (precision.isQuantizedI8() or !cfg.tie_word_embeddings) {
            try writeLinearF32At(
                allocator,
                dst_bytes,
                plan.lm_head_offset,
                precision,
                try tw.lmHeadTensor().asSliceConst(f32),
                cfg.vocab_size,
                d,
            );
        }
        try writeF32SliceAt(dst_bytes, plan.final_norm_offset, try tw.final_norm.asSliceConst(f32));

        for (tw.layers, plan.layers) |*layer, lo| {
            try writeF32SliceAt(dst_bytes, lo.attn_norm, try layer.attn_norm.asSliceConst(f32));
            try writeLinearF32At(allocator, dst_bytes, lo.w_q, precision, try layer.w_q.asSliceConst(f32), q_dim, d);
            try writeLinearF32At(allocator, dst_bytes, lo.w_k, precision, try layer.w_k.asSliceConst(f32), kv_dim, d);
            try writeLinearF32At(allocator, dst_bytes, lo.w_v, precision, try layer.w_v.asSliceConst(f32), kv_dim, d);
            try writeLinearF32At(allocator, dst_bytes, lo.w_o, precision, try layer.w_o.asSliceConst(f32), d, q_dim);
            if (lo.q_bias) |off| try writeF32SliceAt(dst_bytes, off, try layer.q_bias.?.asSliceConst(f32));
            if (lo.k_bias) |off| try writeF32SliceAt(dst_bytes, off, try layer.k_bias.?.asSliceConst(f32));
            if (lo.v_bias) |off| try writeF32SliceAt(dst_bytes, off, try layer.v_bias.?.asSliceConst(f32));
            if (lo.q_norm) |off| try writeF32SliceAt(dst_bytes, off, try layer.q_norm.?.asSliceConst(f32));
            if (lo.k_norm) |off| try writeF32SliceAt(dst_bytes, off, try layer.k_norm.?.asSliceConst(f32));
            try writeF32SliceAt(dst_bytes, lo.ffn_norm, try layer.ffn_norm.asSliceConst(f32));
            try writeLinearF32At(allocator, dst_bytes, lo.w_gate, precision, try layer.w_gate.asSliceConst(f32), ff, d);
            try writeLinearF32At(allocator, dst_bytes, lo.w_up, precision, try layer.w_up.asSliceConst(f32), ff, d);
            try writeLinearF32At(allocator, dst_bytes, lo.w_down, precision, try layer.w_down.asSliceConst(f32), d, ff);
        }

        var priv = try device.allocPrivate(total_bytes);
        errdefer priv.deinit();
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&staging, 0, &priv, 0, staging.logical_bytes);
        _ = try cmd.commitAndWait(null, "vanilla_upload_weights");

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .buf = priv,
            .embed_offset = plan.embed_offset,
            .lm_head_offset = plan.lm_head_offset,
            .layers = plan.layers,
            .final_norm_offset = plan.final_norm_offset,
            .tensor_bytes = plan.builder.tensor_bytes,
            .fp32_reference_bytes = plan.builder.fp32_reference_bytes,
            .linear_fp32_bytes = plan.builder.linear_fp32_bytes,
            .linear_quantized_bytes = plan.builder.linear_quantized_bytes,
            .quantized_matrix_count = plan.builder.quantized_matrix_count,
        };
    }

    pub fn deinit(self: *VanillaMetalWeights) void {
        self.buf.deinit();
        self.allocator.free(self.layers);
    }

    pub fn embedTokens(self: *const VanillaMetalWeights) BufferSlice {
        return BufferSlice.at(&self.buf, self.embed_offset);
    }

    pub fn finalNorm(self: *const VanillaMetalWeights) BufferSlice {
        return BufferSlice.at(&self.buf, self.final_norm_offset);
    }

    pub fn lmHead(self: *const VanillaMetalWeights) MetalLinearWeight {
        return self.lm_head_offset.linearWeight(&self.buf, self.precision);
    }

    pub fn layerWeights(self: *const VanillaMetalWeights, idx: usize) MetalTransformerLayerWeights {
        const lo = self.layers[idx];
        return .{
            .attn_norm = BufferSlice.at(&self.buf, lo.attn_norm),
            .w_q = lo.w_q.linearWeight(&self.buf, self.precision),
            .w_k = lo.w_k.linearWeight(&self.buf, self.precision),
            .w_v = lo.w_v.linearWeight(&self.buf, self.precision),
            .w_o = lo.w_o.linearWeight(&self.buf, self.precision),
            .q_bias = if (lo.q_bias) |o| BufferSlice.at(&self.buf, o) else null,
            .k_bias = if (lo.k_bias) |o| BufferSlice.at(&self.buf, o) else null,
            .v_bias = if (lo.v_bias) |o| BufferSlice.at(&self.buf, o) else null,
            .q_norm = if (lo.q_norm) |o| BufferSlice.at(&self.buf, o) else null,
            .k_norm = if (lo.k_norm) |o| BufferSlice.at(&self.buf, o) else null,
            .ffn_norm = BufferSlice.at(&self.buf, lo.ffn_norm),
            .w_gate = lo.w_gate.linearWeight(&self.buf, self.precision),
            .w_up = lo.w_up.linearWeight(&self.buf, self.precision),
            .w_down = lo.w_down.linearWeight(&self.buf, self.precision),
        };
    }
};

// ---------------------------------------------------------------------------
// Arena Planner & Linear Dispatch (Exact Match to Refract MetalSession)
// ---------------------------------------------------------------------------

const ArenaPlanner = struct {
    cursor: u64 = 0,

    fn reserveFloats(self: *ArenaPlanner, elems: usize) !u64 {
        const bytes: u64 = @intCast(std.math.mul(usize, elems, @sizeOf(f32)) catch return error.ByteSizeOverflow);
        const aligned = alignUp(self.cursor, SLICE_ALIGN_F32);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn reserveHalfs(self: *ArenaPlanner, elems: usize) !u64 {
        const bytes: u64 = @intCast(std.math.mul(usize, elems, @sizeOf(u16)) catch return error.ByteSizeOverflow);
        const aligned = alignUp(self.cursor, SLICE_ALIGN_F32);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn totalBytes(self: ArenaPlanner) usize {
        return @intCast(@max(alignUp(self.cursor, SLICE_ALIGN_F32), SLICE_ALIGN_F32));
    }
};

const VanillaScratchLayout = struct {
    h_in: u64,
    h_a: u64,
    h_b: u64,
    normed: u64,
    q: u64,
    k: u64,
    v: u64,
    attn_ctx: u64,
    sub_out: u64,
    mid: u64,
    ffn_gate: u64,
    ffn_up: u64,
    f16_scratch: u64,
    has_f16: bool,
    splitk_max: u64 = 0,
    splitk_sum: u64 = 0,
    splitk_out: u64 = 0,
    splitk_max_splits: usize = 0,
    has_splitk: bool = false,

    fn reserve(planner: *ArenaPlanner, cfg: *const TeacherConfig, max_seq: usize, need_f16: bool, splitk_max_splits: usize) !VanillaScratchLayout {
        const seq = @max(max_seq, 1);
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        const h_in = try planner.reserveFloats(seq * d);
        const h_a = try planner.reserveFloats(seq * d);
        const h_b = try planner.reserveFloats(seq * d);
        const normed = try planner.reserveFloats(seq * d);
        const q = try planner.reserveFloats(seq * q_dim);
        const k = try planner.reserveFloats(seq * kv_dim);
        const v = try planner.reserveFloats(seq * kv_dim);
        const attn_ctx = try planner.reserveFloats(seq * q_dim);
        const sub_out = try planner.reserveFloats(seq * d);
        const mid = try planner.reserveFloats(seq * d);
        const ffn_gate = try planner.reserveFloats(seq * ff);
        const ffn_up = try planner.reserveFloats(seq * ff);
        const f16_scratch = if (need_f16)
            try planner.reserveHalfs(seq * @max(d, @max(q_dim, ff)))
        else
            0;
        const has_splitk = splitk_max_splits > 1;
        const splitk_max = if (has_splitk) try planner.reserveFloats(cfg.n_heads * splitk_max_splits) else 0;
        const splitk_sum = if (has_splitk) try planner.reserveFloats(cfg.n_heads * splitk_max_splits) else 0;
        const splitk_out = if (has_splitk) try planner.reserveFloats(cfg.n_heads * splitk_max_splits * cfg.head_dim) else 0;

        return .{
            .h_in = h_in,
            .h_a = h_a,
            .h_b = h_b,
            .normed = normed,
            .q = q,
            .k = k,
            .v = v,
            .attn_ctx = attn_ctx,
            .sub_out = sub_out,
            .mid = mid,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .f16_scratch = f16_scratch,
            .has_f16 = need_f16,
            .splitk_max = splitk_max,
            .splitk_sum = splitk_sum,
            .splitk_out = splitk_out,
            .splitk_max_splits = splitk_max_splits,
            .has_splitk = has_splitk,
        };
    }

    fn layerScratch(self: VanillaScratchLayout, buf: *const Buffer) TransformerScratchBuffers {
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
};

pub const VanillaGpuStats = struct {
    prefill_command_buffers: u64 = 0,
    decode_command_buffers: u64 = 0,
    total_dispatches: u64 = 0,
    int8_matvec_dispatches: u64 = 0,
    int8_matmul_dispatches: u64 = 0,
    int8_nax_f32_dispatches: u64 = 0,
    int8_nax_f16_dispatches: u64 = 0,
    splitk_sdpa_dispatches: u64 = 0,
    prefill_gpu_ns: u64 = 0,
    decode_gpu_ns: u64 = 0,
    total_host_submit_ns: u64 = 0,

    pub fn reset(self: *VanillaGpuStats) void {
        self.* = .{};
    }
};

const LinearCtx = struct {
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib,
    precision: WeightPrecision,
    f16_scratch: ?BufferSlice,
    stats: *VanillaGpuStats,

    fn useNaxF16(self: LinearCtx, m: usize) bool {
        if (self.precision != .i8_row_f16) return false;
        if (m < Int8KernelLib.nax_f16_min_m) return false;
        if (self.f16_scratch == null) return false;
        const ik = self.int8 orelse return false;
        return ik.hasNaxF16();
    }

    fn encodeLinear(
        self: LinearCtx,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: MetalLinearWeight,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) !void {
        if (m == 0 or n == 0) return;
        switch (w) {
            .f32 => |w_f32| {
                try self.kernels.encodeLinear(enc, x, w_f32, bias, out, m, n, k);
            },
            .i8_row => |w_i8| {
                const ik = self.int8 orelse return error.LibraryLoadFailed;
                if (m == 1) {
                    try ik.encodeMatvecPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, 1, n, k);
                    self.stats.int8_matvec_dispatches += 1;
                } else if (self.useNaxF16(m)) {
                    const x_f16 = self.f16_scratch.?;
                    try ik.encodeCastF32ToF16(enc, x, x_f16, m * k);
                    enc.memoryBarrier();
                    try ik.encodeMatmulNaxPerRowF16(enc, x_f16, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    self.stats.int8_nax_f16_dispatches += 1;
                } else if (m <= 4) {
                    try ik.encodeMatvecPerRowSmallM(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    self.stats.int8_matmul_dispatches += 1;
                } else if (m >= Int8KernelLib.nax_min_m and ik.hasNax()) {
                    try ik.encodeMatmulNaxPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    self.stats.int8_nax_f32_dispatches += 1;
                } else {
                    try ik.encodeMatmulPerRow(enc, x, w_i8.weights, w_i8.scales, bias, out, m, n, k);
                    self.stats.int8_matmul_dispatches += 1;
                }
            },
        }
    }
};

fn encodeVanillaLayer(
    lin: LinearCtx,
    enc: *ComputeEncoder,
    cfg: TransformerLayerConfig,
    apply_rope: bool,
    weights: MetalTransformerLayerWeights,
    scratch: TransformerScratchBuffers,
    kv_cache: KvCacheBuffers,
    input: BufferSlice,
    out: BufferSlice,
    seq_len: usize,
    pos_offset: usize,
    cache_offset: usize,
) !void {
    if (seq_len == 0) return;
    const kernels = lin.kernels;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const kv_len = cache_offset + seq_len;
    if (kv_len > kv_cache.max_seq) return error.KvCacheOverflow;

    const use_nax_f16 = lin.useNaxF16(seq_len);
    const is_i8_m1 = (seq_len == 1) and (lin.precision.isQuantizedI8());

    // 1-4. Attention RMSNorm + Q, K, V projections
    if (is_i8_m1) {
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
        lin.stats.int8_matvec_dispatches += 1;
    } else if (use_nax_f16) {
        const ik = lin.int8.?;
        const x_f16 = lin.f16_scratch.?;
        try kernels.encodeRmsNormToF16(enc, input, weights.attn_norm, x_f16, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_q.i8_row.weights, weights.w_q.i8_row.scales, weights.q_bias, scratch.q, seq_len, q_dim, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_k.i8_row.weights, weights.w_k.i8_row.scales, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_v.i8_row.weights, weights.w_v.i8_row.scales, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        lin.stats.int8_nax_f16_dispatches += 3;
    } else {
        try kernels.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();
        try lin.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, scratch.q, seq_len, q_dim, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try lin.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
    }
    enc.memoryBarrier();

    if (weights.q_norm != null or weights.k_norm != null) {
        if (weights.q_norm) |qn| try kernels.encodeRmsNorm(enc, scratch.q, qn, scratch.q, seq_len * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
        if (weights.k_norm) |kn| try kernels.encodeRmsNorm(enc, scratch.k, kn, scratch.k, seq_len * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
        enc.memoryBarrier();
    }

    // 5-8. Fused Q/K RoPE + KV cache append + Causal GQA/MHA SDPA (shared Split-K FlashDecoding when q_len == 1, kv_len >= 512)
    const splitk_splits: usize = if (seq_len == 1)
        if (scratch.splitk) |sk| PhotonKernelLib.splitKNumSplits(@min(kv_len, cache_offset + 1), cfg.n_heads, sk.max_splits) else 1
    else
        1;

    if (apply_rope and cfg.rope_scaling.isScaled()) {
        try kernels.encodeRopeScaledInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_scaling);
        try kernels.encodeRopeScaledInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_scaling);
        enc.memoryBarrier();
    }
    const fused_unscaled_rope = apply_rope and !cfg.rope_scaling.isScaled();

    if (kv_cache.precision == .i8) {
        const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
        const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
        if (fused_unscaled_rope) {
            try kernels.encodeRopeQkKvAppendI8(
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
                pos_offset,
                cache_offset,
                kv_cache.max_seq,
                cfg.rope_theta,
            );
        } else {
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
        }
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
            lin.stats.splitk_sdpa_dispatches += 1;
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
        if (fused_unscaled_rope) {
            try kernels.encodeRopeQkKvAppend(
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
                pos_offset,
                cache_offset,
                kv_cache.max_seq,
                cfg.rope_theta,
            );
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
        }
        enc.memoryBarrier();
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
            lin.stats.splitk_sdpa_dispatches += 1;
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

    // 9-16. W_o + residual + FFN RMSNorm + SwiGLU + W_down + residual
    if (is_i8_m1) {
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
        lin.stats.int8_matvec_dispatches += 1;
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
        lin.stats.int8_matvec_dispatches += 1;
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
        lin.stats.int8_matvec_dispatches += 1;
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
        lin.stats.int8_nax_f16_dispatches += 2;
        enc.memoryBarrier();

        try kernels.encodeSiluMulToF16(enc, scratch.ffn_gate, scratch.ffn_up, x_f16, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        try ik.encodeMatmulNaxPerRowF16(enc, x_f16, weights.w_down.i8_row.weights, weights.w_down.i8_row.scales, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        lin.stats.int8_nax_f16_dispatches += 1;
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

/// Benchmark-only flat vanilla `LlamaForCausalLM` Metal session with identical optimizations
/// to Refract's `MetalSession`: `MTLDispatchTypeConcurrent`, fused command buffers,
/// `i8-nax16` M5 NAX GEMM + `matvec_i8_per_row_f32` decode, `kv-i8` / `kv-f32`, zero-copy UMA logits,
/// and transient prefill scratch freed before steady-state decode.
pub const VanillaMetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib,
    weights: *const VanillaMetalWeights,
    max_seq: usize,
    kv_cache: MetalKvCache,
    decode_layout: VanillaScratchLayout,
    decode_arena: Buffer,
    step_tok_buf: Buffer,
    logits_readback: Buffer,
    sampler: generation.Sampler,
    gpu_stats: VanillaGpuStats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const PhotonKernelLib,
        int8: ?*const Int8KernelLib,
        weights: *const VanillaMetalWeights,
        max_seq: usize,
        kv_precision: KvPrecision,
        sampling_cfg: generation.SamplingConfig,
    ) !VanillaMetalSession {
        const cfg = &weights.config;
        var kv_cache = try MetalKvCache.initWithPrecision(
            device,
            cfg.n_layers,
            cfg.n_kv_heads,
            cfg.head_dim,
            max_seq,
            kv_precision,
        );
        errdefer kv_cache.deinit();

        var dec_planner = ArenaPlanner{};
        const decode_layout = try VanillaScratchLayout.reserve(&dec_planner, cfg, 1, false, SPLITK_MAX_SPLITS);
        var decode_arena = try device.allocPrivate(dec_planner.totalBytes());
        errdefer decode_arena.deinit();

        var step_tok_buf = try device.allocShared(@sizeOf(u32));
        errdefer step_tok_buf.deinit();

        var logits_readback = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_readback.deinit();

        const sampler = try generation.Sampler.init(sampling_cfg);

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .int8 = int8,
            .weights = weights,
            .max_seq = max_seq,
            .kv_cache = kv_cache,
            .decode_layout = decode_layout,
            .decode_arena = decode_arena,
            .step_tok_buf = step_tok_buf,
            .logits_readback = logits_readback,
            .sampler = sampler,
        };
    }

    pub fn deinit(self: *VanillaMetalSession) void {
        self.logits_readback.deinit();
        self.step_tok_buf.deinit();
        self.decode_arena.deinit();
        self.kv_cache.deinit();
    }

    pub fn lastLogits(self: *const VanillaMetalSession) ![]const f32 {
        return (try self.logits_readback.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Prefills `prompt` in chunks of `PREFILL_CHUNK_TOKENS` using transient prefill scratch
    /// (freed on return so steady-state decode residency holds zero prefill scratch), populating
    /// `lastLogits()` with the final prompt position's next-token logits.
    pub fn prefill(self: *VanillaMetalSession, prompt: []const u32) !void {
        if (prompt.len == 0) return error.InsufficientTokens;
        if (prompt.len > self.max_seq) return error.KvCacheOverflow;

        self.kv_cache.reset();
        self.gpu_stats.reset();
        self.sampler.reset();

        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const chunk_cap: usize = @min(prompt.len, PREFILL_CHUNK_TOKENS);
        const need_f16 = (self.weights.precision == .i8_row_f16 and chunk_cap >= Int8KernelLib.nax_min_m and self.int8 != null and self.int8.?.hasNaxF16());

        var pre_planner = ArenaPlanner{};
        const pre_layout = try VanillaScratchLayout.reserve(&pre_planner, cfg, chunk_cap, need_f16, 0);
        var pre_arena = try self.device.allocPrivate(pre_planner.totalBytes());
        defer pre_arena.deinit();

        var tok_buf = try self.device.allocShared(prompt.len * @sizeOf(u32));
        defer tok_buf.deinit();
        try tok_buf.writeSlice(u32, prompt);

        const layer_cfg = TransformerLayerConfig{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .norm_eps = cfg.norm_eps,
            .rope_theta = cfg.rope_theta,
            .rope_scaling = cfg.rope_scaling,
        };
        const scratch = pre_layout.layerScratch(&pre_arena);
        const h_in = BufferSlice.at(&pre_arena, pre_layout.h_in);
        const h_a = BufferSlice.at(&pre_arena, pre_layout.h_a);
        const h_b = BufferSlice.at(&pre_arena, pre_layout.h_b);
        const lin = LinearCtx{
            .kernels = self.kernels,
            .int8 = self.int8,
            .precision = self.weights.precision,
            .f16_scratch = if (pre_layout.has_f16) BufferSlice.at(&pre_arena, pre_layout.f16_scratch) else null,
            .stats = &self.gpu_stats,
        };

        var start: usize = 0;
        while (start < prompt.len) {
            // Bound per-CB attention work at >32K context to stay well below macOS GPU watchdog
            // while keeping >= 8 Q-blocks per head (72..256 TGs >= 40 Apple M5 Max GPU cores).
            const cur_cap: usize = if (start >= 32768)
                @min(chunk_cap, @as(usize, 256))
            else
                chunk_cap;
            const cur_len: usize = @min(cur_cap, prompt.len - start);
            const is_last_chunk = (start + cur_len == prompt.len);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();

                try self.kernels.encodeEmbedLookup(
                    &enc,
                    BufferSlice.at(&tok_buf, @as(u64, @intCast(start)) * @sizeOf(u32)),
                    self.weights.embedTokens(),
                    h_in,
                    cur_len,
                    cfg.vocab_size,
                    d,
                );
                enc.memoryBarrier();

                for (0..cfg.n_layers) |li| {
                    const layer_in = if (li == 0) h_in else if (li % 2 == 1) h_a else h_b;
                    const layer_out = if (li % 2 == 0) h_a else h_b;
                    const kv_bufs = try self.kv_cache.layerBuffers(li);
                    try encodeVanillaLayer(
                        lin,
                        &enc,
                        layer_cfg,
                        cfg.layerUsesRope(li),
                        self.weights.layerWeights(li),
                        scratch,
                        kv_bufs,
                        layer_in,
                        layer_out,
                        cur_len,
                        start,
                        start,
                    );
                }

                if (is_last_chunk) {
                    const last_h_base = if (cfg.n_layers % 2 == 1) pre_layout.h_a else pre_layout.h_b;
                    const last_row_off = last_h_base + @as(u64, @intCast((cur_len - 1) * d)) * @sizeOf(f32);
                    try self.kernels.encodeRmsNorm(
                        &enc,
                        BufferSlice.at(&pre_arena, last_row_off),
                        self.weights.finalNorm(),
                        scratch.normed,
                        1,
                        d,
                        cfg.norm_eps,
                    );
                    enc.memoryBarrier();
                    try lin.encodeLinear(
                        &enc,
                        scratch.normed,
                        self.weights.lmHead(),
                        null,
                        BufferSlice.whole(&self.logits_readback),
                        1,
                        cfg.vocab_size,
                        d,
                    );
                    enc.memoryBarrier();
                }

                enc.end();
            }

            const sample = try cmd.commitAndWait(null, "vanilla_prefill");
            self.gpu_stats.prefill_command_buffers += 1;
            self.gpu_stats.total_dispatches += sample.dispatch_count;
            self.gpu_stats.prefill_gpu_ns += sample.gpu_duration_ns;
            self.gpu_stats.total_host_submit_ns += sample.host_submit_to_complete_ns;

            self.kv_cache.len = start + cur_len;
            start += cur_len;
        }
    }

    /// Samples next token from `lastLogits()`, then executes 1 batched concurrent Metal decode
    /// step for that token (exact same contract as `MetalSession.stepToken()`).
    pub fn stepToken(self: *VanillaMetalSession) !u32 {
        const logits = try self.lastLogits();
        const next_tok = try self.sampler.sample(self.allocator, logits);
        try self.ingestSingleToken(next_tok);
        return next_tok;
    }

    /// Encodes a single-token decode step into a caller-provided concurrent `ComputeEncoder`
    /// (for apples-to-apples multi-queue concurrent benchmarking against `MetalSession`).
    pub fn encodeIngestSingleToken(
        self: *VanillaMetalSession,
        enc: *ComputeEncoder,
        token: u32,
    ) !void {
        if (self.kv_cache.len >= self.max_seq) return error.KvCacheOverflow;
        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const pos = self.kv_cache.len;

        const tok_slice = try self.step_tok_buf.asSliceMut(u32);
        tok_slice[0] = token;

        const layer_cfg = TransformerLayerConfig{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .norm_eps = cfg.norm_eps,
            .rope_theta = cfg.rope_theta,
            .rope_scaling = cfg.rope_scaling,
        };
        const scratch = self.decode_layout.layerScratch(&self.decode_arena);
        const h_in = BufferSlice.at(&self.decode_arena, self.decode_layout.h_in);
        const h_a = BufferSlice.at(&self.decode_arena, self.decode_layout.h_a);
        const h_b = BufferSlice.at(&self.decode_arena, self.decode_layout.h_b);
        const lin = LinearCtx{
            .kernels = self.kernels,
            .int8 = self.int8,
            .precision = self.weights.precision,
            .f16_scratch = null,
            .stats = &self.gpu_stats,
        };

        try self.kernels.encodeEmbedLookup(
            enc,
            BufferSlice.whole(&self.step_tok_buf),
            self.weights.embedTokens(),
            h_in,
            1,
            cfg.vocab_size,
            d,
        );
        enc.memoryBarrier();

        for (0..cfg.n_layers) |li| {
            const layer_in = if (li == 0) h_in else if (li % 2 == 1) h_a else h_b;
            const layer_out = if (li % 2 == 0) h_a else h_b;
            const kv_bufs = try self.kv_cache.layerBuffers(li);
            try encodeVanillaLayer(
                lin,
                enc,
                layer_cfg,
                cfg.layerUsesRope(li),
                self.weights.layerWeights(li),
                scratch,
                kv_bufs,
                layer_in,
                layer_out,
                1,
                pos,
                pos,
            );
        }

        const last_h = if (cfg.n_layers % 2 == 1) h_a else h_b;
        try self.kernels.encodeRmsNorm(enc, last_h, self.weights.finalNorm(), scratch.normed, 1, d, cfg.norm_eps);
        enc.memoryBarrier();
        try lin.encodeLinear(
            enc,
            scratch.normed,
            self.weights.lmHead(),
            null,
            BufferSlice.whole(&self.logits_readback),
            1,
            cfg.vocab_size,
            d,
        );
        enc.memoryBarrier();
        self.kv_cache.len = pos + 1;
    }

    /// Feeds one token into the KV cache and updates `lastLogits()` in 1 concurrent Metal CB.
    pub fn ingestSingleToken(self: *VanillaMetalSession, token: u32) !void {
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodeIngestSingleToken(&enc, token);
            enc.end();
        }

        const sample = try cmd.commitAndWait(null, "vanilla_decode");
        self.gpu_stats.decode_command_buffers += 1;
        self.gpu_stats.total_dispatches += sample.dispatch_count;
        self.gpu_stats.decode_gpu_ns += sample.gpu_duration_ns;
        self.gpu_stats.total_host_submit_ns += sample.host_submit_to_complete_ns;
    }

    /// Evaluates exact FP32 next-token NLL / PPL over packed `windows` on Metal GPU
    /// (same `p = 1..win.len-1` targets as `evalTeacherTokenNll` & PHOTON Convention P).
    pub fn evalWindowsPplMetal(
        self: *VanillaMetalSession,
        windows: []const []const u32,
    ) !struct { token_nll: f64, perplexity: f64, total_targets: usize } {
        if (windows.len == 0) return .{ .token_nll = 0.0, .perplexity = 1.0, .total_targets = 0 };
        var max_win: usize = 0;
        for (windows) |w| max_win = @max(max_win, w.len);
        if (max_win > self.max_seq) return error.KvCacheOverflow;

        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const v = cfg.vocab_size;
        const chunk_cap: usize = @min(max_win, PREFILL_CHUNK_TOKENS);

        var eval_planner = ArenaPlanner{};
        const eval_layout = try VanillaScratchLayout.reserve(&eval_planner, cfg, chunk_cap, false, 0);
        var eval_arena = try self.device.allocPrivate(eval_planner.totalBytes());
        defer eval_arena.deinit();

        var tok_buf = try self.device.allocShared(chunk_cap * @sizeOf(u32));
        defer tok_buf.deinit();

        var logits_buf = try self.device.allocShared(chunk_cap * v * @sizeOf(f32));
        defer logits_buf.deinit();

        const layer_cfg = TransformerLayerConfig{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .norm_eps = cfg.norm_eps,
            .rope_theta = cfg.rope_theta,
            .rope_scaling = cfg.rope_scaling,
        };
        const scratch = eval_layout.layerScratch(&eval_arena);
        const h_in = BufferSlice.at(&eval_arena, eval_layout.h_in);
        const h_a = BufferSlice.at(&eval_arena, eval_layout.h_a);
        const h_b = BufferSlice.at(&eval_arena, eval_layout.h_b);
        var dummy_stats = VanillaGpuStats{};
        const lin = LinearCtx{
            .kernels = self.kernels,
            .int8 = self.int8,
            .precision = self.weights.precision,
            .f16_scratch = null,
            .stats = &dummy_stats,
        };

        var total_nll: f64 = 0.0;
        var total_targets: usize = 0;

        for (windows) |win| {
            if (win.len < 2) continue;
            self.kv_cache.reset();
            var offset: usize = 0;
            while (offset < win.len) {
                const chunk_len: usize = @min(chunk_cap, win.len - offset);
                const tok_mut = try tok_buf.asSliceMut(u32);
                @memcpy(tok_mut[0..chunk_len], win[offset .. offset + chunk_len]);

                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    errdefer enc.end();

                    try self.kernels.encodeEmbedLookup(&enc, BufferSlice.whole(&tok_buf), self.weights.embedTokens(), h_in, chunk_len, v, d);
                    enc.memoryBarrier();

                    for (0..cfg.n_layers) |li| {
                        const layer_in = if (li == 0) h_in else if (li % 2 == 1) h_a else h_b;
                        const layer_out = if (li % 2 == 0) h_a else h_b;
                        const kv_bufs = try self.kv_cache.layerBuffers(li);
                        try encodeVanillaLayer(lin, &enc, layer_cfg, cfg.layerUsesRope(li), self.weights.layerWeights(li), scratch, kv_bufs, layer_in, layer_out, chunk_len, offset, offset);
                    }

                    const last_h = if (cfg.n_layers % 2 == 1) h_a else h_b;
                    try self.kernels.encodeRmsNorm(&enc, last_h, self.weights.finalNorm(), scratch.normed, chunk_len, d, cfg.norm_eps);
                    enc.memoryBarrier();
                    try lin.encodeLinear(&enc, scratch.normed, self.weights.lmHead(), null, BufferSlice.whole(&logits_buf), chunk_len, v, d);
                    enc.memoryBarrier();

                    enc.end();
                }
                _ = try cmd.commitAndWait(null, "vanilla_eval_ppl");
                self.kv_cache.len = offset + chunk_len;

                const all_logits = try logits_buf.asSliceConst(f32);
                for (0..chunk_len) |ci| {
                    const next_pos = offset + ci + 1;
                    if (next_pos >= win.len) break;
                    const target = win[next_pos];
                    const row = all_logits[ci * v ..][0..v];
                    var max_val: f32 = -std.math.inf(f32);
                    for (row) |val| {
                        if (val > max_val) max_val = val;
                    }
                    var sum_exp: f64 = 0.0;
                    for (row) |val| sum_exp += @exp(@as(f64, @floatCast(val - max_val)));
                    total_nll += @as(f64, @floatCast(max_val)) + @log(sum_exp) - @as(f64, @floatCast(row[target]));
                    total_targets += 1;
                }
                offset += chunk_len;
            }
        }

        const mean_nll = if (total_targets > 0) total_nll / @as(f64, @floatFromInt(total_targets)) else 0.0;
        return .{
            .token_nll = mean_nll,
            .perplexity = @exp(mean_nll),
            .total_targets = total_targets,
        };
    }

    /// Evaluates the exact same 64-trial distant verbatim Needle-in-a-Haystack probe (`dist 303..406`)
    /// in exact FP32 on Metal GPU, matching `evalNeedleTrialsMetal` target conditioning 1-to-1.
    pub fn evalNeedleMetal(
        self: *VanillaMetalSession,
        trials: []const NeedleTrial,
    ) !struct {
        num_trials: usize,
        total_answer_tokens: usize,
        needle_nll: f64,
        needle_ppl: f64,
        token_exact_acc: f64,
        full_exact_acc: f64,
        min_distance: usize,
        max_distance: usize,
        mean_distance: f64,
    } {
        if (trials.len == 0) {
            return .{
                .num_trials = 0,
                .total_answer_tokens = 0,
                .needle_nll = 0.0,
                .needle_ppl = 1.0,
                .token_exact_acc = 0.0,
                .full_exact_acc = 0.0,
                .min_distance = 0,
                .max_distance = 0,
                .mean_distance = 0.0,
            };
        }
        var max_len: usize = 0;
        for (trials) |tr| max_len = @max(max_len, tr.tokens.len);
        if (max_len > self.max_seq) return error.KvCacheOverflow;

        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const v = cfg.vocab_size;

        var eval_planner = ArenaPlanner{};
        const eval_layout = try VanillaScratchLayout.reserve(&eval_planner, cfg, max_len, false, 0);
        var eval_arena = try self.device.allocPrivate(eval_planner.totalBytes());
        defer eval_arena.deinit();

        var tok_buf = try self.device.allocShared(max_len * @sizeOf(u32));
        defer tok_buf.deinit();

        var logits_buf = try self.device.allocShared(max_len * v * @sizeOf(f32));
        defer logits_buf.deinit();

        const layer_cfg = TransformerLayerConfig{
            .d_model = cfg.d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .norm_eps = cfg.norm_eps,
            .rope_theta = cfg.rope_theta,
            .rope_scaling = cfg.rope_scaling,
        };
        const scratch = eval_layout.layerScratch(&eval_arena);
        const h_in = BufferSlice.at(&eval_arena, eval_layout.h_in);
        const h_a = BufferSlice.at(&eval_arena, eval_layout.h_a);
        const h_b = BufferSlice.at(&eval_arena, eval_layout.h_b);
        var dummy_stats = VanillaGpuStats{};
        const lin = LinearCtx{
            .kernels = self.kernels,
            .int8 = self.int8,
            .precision = self.weights.precision,
            .f16_scratch = null,
            .stats = &dummy_stats,
        };

        var total_nll: f64 = 0.0;
        var total_answer_tokens: usize = 0;
        var token_matches: usize = 0;
        var full_matches: usize = 0;
        var min_dist: usize = std.math.maxInt(usize);
        var max_dist: usize = 0;
        var sum_dist: usize = 0;

        for (trials) |tr| {
            self.kv_cache.reset();
            const seq_len = tr.tokens.len;
            const tok_mut = try tok_buf.asSliceMut(u32);
            @memcpy(tok_mut[0..seq_len], tr.tokens);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();

                try self.kernels.encodeEmbedLookup(&enc, BufferSlice.whole(&tok_buf), self.weights.embedTokens(), h_in, seq_len, v, d);
                enc.memoryBarrier();

                for (0..cfg.n_layers) |li| {
                    const layer_in = if (li == 0) h_in else if (li % 2 == 1) h_a else h_b;
                    const layer_out = if (li % 2 == 0) h_a else h_b;
                    const kv_bufs = try self.kv_cache.layerBuffers(li);
                    try encodeVanillaLayer(lin, &enc, layer_cfg, cfg.layerUsesRope(li), self.weights.layerWeights(li), scratch, kv_bufs, layer_in, layer_out, seq_len, 0, 0);
                }

                const last_h = if (cfg.n_layers % 2 == 1) h_a else h_b;
                try self.kernels.encodeRmsNorm(&enc, last_h, self.weights.finalNorm(), scratch.normed, seq_len, d, cfg.norm_eps);
                enc.memoryBarrier();
                try lin.encodeLinear(&enc, scratch.normed, self.weights.lmHead(), null, BufferSlice.whole(&logits_buf), seq_len, v, d);
                enc.memoryBarrier();

                enc.end();
            }
            _ = try cmd.commitAndWait(null, "vanilla_eval_needle");

            if (tr.distance < min_dist) min_dist = tr.distance;
            if (tr.distance > max_dist) max_dist = tr.distance;
            sum_dist += tr.distance;

            const all_logits = try logits_buf.asSliceConst(f32);
            var all_exact = true;
            for (0..tr.answer_len) |j| {
                // Standard causal LM: logits[p - 1] predicts tokens[p] conditioned on tokens[0..p-1].
                const tgt_pos = tr.answer_start + j;
                const tgt_tok = tr.tokens[tgt_pos];
                const row = all_logits[(tgt_pos - 1) * v ..][0..v];

                var max_val: f32 = -std.math.inf(f32);
                var argmax_id: u32 = 0;
                for (row, 0..) |val, vi| {
                    if (val > max_val) {
                        max_val = val;
                        argmax_id = @intCast(vi);
                    }
                }
                var sum_exp: f64 = 0.0;
                for (row) |val| sum_exp += @exp(@as(f64, @floatCast(val - max_val)));
                const log_p = @as(f64, @floatCast(row[tgt_tok] - max_val)) - @log(sum_exp);
                total_nll += -log_p;
                total_answer_tokens += 1;
                if (argmax_id == tgt_tok) {
                    token_matches += 1;
                } else {
                    all_exact = false;
                }
            }
            if (all_exact and tr.answer_len > 0) full_matches += 1;
        }

        const mean_nll = if (total_answer_tokens > 0) total_nll / @as(f64, @floatFromInt(total_answer_tokens)) else 0.0;
        return .{
            .num_trials = trials.len,
            .total_answer_tokens = total_answer_tokens,
            .needle_nll = mean_nll,
            .needle_ppl = @exp(mean_nll),
            .token_exact_acc = if (total_answer_tokens > 0) @as(f64, @floatFromInt(token_matches)) / @as(f64, @floatFromInt(total_answer_tokens)) else 0.0,
            .full_exact_acc = @as(f64, @floatFromInt(full_matches)) / @as(f64, @floatFromInt(trials.len)),
            .min_distance = min_dist,
            .max_distance = max_dist,
            .mean_distance = @as(f64, @floatFromInt(sum_dist)) / @as(f64, @floatFromInt(trials.len)),
        };
    }
};

// ---------------------------------------------------------------------------
// Mandatory CPU (LlamaTeacher) vs Metal FP32 Parity Gate
// ---------------------------------------------------------------------------

pub const ParityGateResult = struct {
    model_name: []const u8,
    prompt_tokens: usize,
    decode_tokens: usize,
    prefill_max_abs_diff: f64,
    decode_max_abs_diff: f64,
    overall_max_abs_diff: f64,
    tokens_matched: usize,
    all_tokens_identical: bool,
    splitk_sdpa_dispatches: u64,
    live_buffers_after_teardown: usize,
    passed: bool,
};

fn maxAbsDiffF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var m: f64 = 0.0;
    for (a, b) |x, y| {
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > m) m = d;
    }
    return m;
}

/// Runs exact FP32 CPU (`src/conversion/teacher.zig`) vs Metal FP32 (`VanillaMetalSession`)
/// parity gate over `prompt_tokens` + `decode_steps` greedy autoregressive steps.
pub fn verifyCpuVsMetalParity(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: *Device,
    kernels: *const PhotonKernelLib,
    model_name: []const u8,
    hf_dir: []const u8,
    prompt_tokens: []const u32,
    decode_steps: usize,
    max_tol: f64,
) !ParityGateResult {
    const live_before = device.accounting.live_buffer_count;
    const num_threads = conversion.teacher.defaultThreadCount(16);

    var tw = try TeacherWeights.loadFromDir(allocator, io, hf_dir);
    defer tw.deinit();

    var prefill_err: f64 = 0.0;
    var decode_err: f64 = 0.0;
    var matched: usize = 0;
    var splitk_dispatches: u64 = 0;

    {
        var gpu_w = try VanillaMetalWeights.uploadFromTeacherWeights(allocator, device, &tw, .f32);
        defer gpu_w.deinit();

        const cap = prompt_tokens.len + decode_steps + 4;
        var cpu_kv = try TeacherKvCache.init(allocator, &tw.config, cap);
        defer cpu_kv.deinit();
        const cpu_logits = try allocator.alloc(f32, tw.config.vocab_size);
        defer allocator.free(cpu_logits);

        var gpu_sess = try VanillaMetalSession.init(allocator, device, kernels, null, &gpu_w, cap, .f32, .{ .mode = .greedy });
        defer gpu_sess.deinit();

        try conversion.teacher.teacherCachedStep(allocator, &tw, &cpu_kv, prompt_tokens, cpu_logits, num_threads);
        try gpu_sess.prefill(prompt_tokens);

        prefill_err = maxAbsDiffF32(cpu_logits, try gpu_sess.lastLogits());

        for (0..decode_steps) |step_idx| {
            const cpu_tok = try generation.sampleGreedy(cpu_logits);
            const gpu_tok = try generation.sampleGreedy(try gpu_sess.lastLogits());
            if (cpu_tok == gpu_tok) matched += 1;

            if (step_idx + 1 < decode_steps) {
                try conversion.teacher.teacherCachedStep(allocator, &tw, &cpu_kv, &.{cpu_tok}, cpu_logits, num_threads);
                try gpu_sess.ingestSingleToken(gpu_tok);
                const err_step = maxAbsDiffF32(cpu_logits, try gpu_sess.lastLogits());
                if (err_step > decode_err) decode_err = err_step;
            }
        }
        splitk_dispatches = gpu_sess.gpu_stats.splitk_sdpa_dispatches;
    }

    const live_after = device.accounting.live_buffer_count;
    const leaked = live_after -| live_before;
    const overall = @max(prefill_err, decode_err);
    const all_ok = (matched == decode_steps);
    const passed = (overall <= max_tol) and all_ok and (leaked == 0);

    return .{
        .model_name = model_name,
        .prompt_tokens = prompt_tokens.len,
        .decode_tokens = decode_steps,
        .prefill_max_abs_diff = prefill_err,
        .decode_max_abs_diff = decode_err,
        .overall_max_abs_diff = overall,
        .tokens_matched = matched,
        .all_tokens_identical = all_ok,
        .splitk_sdpa_dispatches = splitk_dispatches,
        .live_buffers_after_teardown = leaked,
        .passed = passed,
    };
}

// ---------------------------------------------------------------------------
// Fair Batched M = c NAX + Split-K Vanilla Baseline (Benchmark-Only)
// ---------------------------------------------------------------------------

const VanillaBatchScratchLayout = struct {
    h_in: u64,
    h_a: u64,
    h_b: u64,
    normed: u64,
    q: u64,
    k: u64,
    v: u64,
    attn_ctx: u64,
    sub_out: u64,
    mid: u64,
    ffn_gate: u64,
    ffn_up: u64,
    f16_scratch: u64,
    has_f16: bool,
    argmax_vals: u64,
    argmax_idxs: u64,
    total_bytes: usize,

    fn plan(cfg: *const TeacherConfig, max_batch: usize, need_f16: bool) !VanillaBatchScratchLayout {
        const mb = @max(max_batch, 1);
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        var planner = ArenaPlanner{};
        const h_in = try planner.reserveFloats(mb * d);
        const h_a = try planner.reserveFloats(mb * d);
        const h_b = try planner.reserveFloats(mb * d);
        const normed = try planner.reserveFloats(mb * d);
        const q = try planner.reserveFloats(mb * q_dim);
        const k = try planner.reserveFloats(mb * kv_dim);
        const v = try planner.reserveFloats(mb * kv_dim);
        const attn_ctx = try planner.reserveFloats(mb * q_dim);
        const sub_out = try planner.reserveFloats(mb * d);
        const mid = try planner.reserveFloats(mb * d);
        const ffn_gate = try planner.reserveFloats(mb * ff);
        const ffn_up = try planner.reserveFloats(mb * ff);
        const f16_scratch = if (need_f16)
            try planner.reserveHalfs(mb * @max(d, @max(q_dim, ff)))
        else
            0;
        const argmax_vals = try planner.reserveFloats(mb * metal.photon_kernels.ARGMAX_MAX_BLOCKS);
        const argmax_idxs = try planner.reserveFloats(mb * metal.photon_kernels.ARGMAX_MAX_BLOCKS);

        return .{
            .h_in = h_in,
            .h_a = h_a,
            .h_b = h_b,
            .normed = normed,
            .q = q,
            .k = k,
            .v = v,
            .attn_ctx = attn_ctx,
            .sub_out = sub_out,
            .mid = mid,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .f16_scratch = f16_scratch,
            .has_f16 = need_f16,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .total_bytes = planner.totalBytes(),
        };
    }
};

/// Fair batched `M = c` NAX + Split-K FlashDecoding runner for flat Vanilla `LlamaForCausalLM`
/// (benchmark-only). Uses the exact same `M = c` W8A16 NAX (`16x64`/`32x64`/`64x64`), `small_m`,
/// fused `residual_add_rmsnorm[_to_f16]`, fused `silu_mul_f32_to_f16`, fused `rope_qk_kv_append[_i8]`,
/// Split-K FlashDecoding (`kv_len >= 512`), and batched GPU `argmax_f32` as `MetalBatchedRecGenExecutor`.
pub const VanillaMetalBatch = struct {
    pub const MAX_FUSED_STEPS: usize = 4;

    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib,
    weights: *const VanillaMetalWeights,
    max_batch: usize,
    layout: VanillaBatchScratchLayout,
    arena: Buffer,
    tok_ring_buf: Buffer,
    logits_buf: Buffer,
    gpu_stats: VanillaGpuStats = .{},

    pub fn init(
        device: *Device,
        kernels: *const PhotonKernelLib,
        int8: ?*const Int8KernelLib,
        weights: *const VanillaMetalWeights,
        max_batch: usize,
    ) !VanillaMetalBatch {
        const mb = @max(max_batch, 1);
        const cfg = &weights.config;
        const need_f16 = (weights.precision == .i8_row_f16);
        const layout = try VanillaBatchScratchLayout.plan(cfg, mb, need_f16);

        var arena = try device.allocPrivate(layout.total_bytes);
        errdefer arena.deinit();

        var tok_ring_buf = try device.allocShared((MAX_FUSED_STEPS + 1) * mb * @sizeOf(u32));
        errdefer tok_ring_buf.deinit();
        @memset(try tok_ring_buf.asSliceMut(u32), 0);

        const logits_elems = std.math.mul(usize, mb, cfg.vocab_size) catch return error.ShapeOverflow;
        var logits_buf = try device.allocShared(logits_elems * @sizeOf(f32));
        errdefer logits_buf.deinit();

        return .{
            .device = device,
            .kernels = kernels,
            .int8 = int8,
            .weights = weights,
            .max_batch = mb,
            .layout = layout,
            .arena = arena,
            .tok_ring_buf = tok_ring_buf,
            .logits_buf = logits_buf,
        };
    }

    pub fn deinit(self: *VanillaMetalBatch) void {
        self.logits_buf.deinit();
        self.tok_ring_buf.deinit();
        self.arena.deinit();
    }

    fn encodeBatchedStepCore(
        self: *VanillaMetalBatch,
        enc: *ComputeEncoder,
        sessions: []const *VanillaMetalSession,
        tok_in_slot: usize,
        tok_out_slot: usize,
        run_argmax: bool,
    ) !void {
        const c = sessions.len;
        std.debug.assert(c >= 2 and c <= self.max_batch);
        const cfg = &self.weights.config;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        for (sessions) |sess| {
            if (sess.kv_cache.len >= sess.max_seq) return error.KvCacheOverflow;
        }

        const lin = LinearCtx{
            .kernels = self.kernels,
            .int8 = self.int8,
            .precision = self.weights.precision,
            .f16_scratch = if (self.layout.has_f16) BufferSlice.at(&self.arena, self.layout.f16_scratch) else null,
            .stats = &self.gpu_stats,
        };
        const use_nax_f16 = lin.useNaxF16(c);

        const h_in = BufferSlice.at(&self.arena, self.layout.h_in);
        const h_a = BufferSlice.at(&self.arena, self.layout.h_a);
        const h_b = BufferSlice.at(&self.arena, self.layout.h_b);
        const normed = BufferSlice.at(&self.arena, self.layout.normed);
        const q_all = BufferSlice.at(&self.arena, self.layout.q);
        const k_all = BufferSlice.at(&self.arena, self.layout.k);
        const v_all = BufferSlice.at(&self.arena, self.layout.v);
        const attn_all = BufferSlice.at(&self.arena, self.layout.attn_ctx);
        const sub_out = BufferSlice.at(&self.arena, self.layout.sub_out);
        const mid = BufferSlice.at(&self.arena, self.layout.mid);
        const ffn_gate = BufferSlice.at(&self.arena, self.layout.ffn_gate);
        const ffn_up = BufferSlice.at(&self.arena, self.layout.ffn_up);

        const tok_in_slice = BufferSlice.at(&self.tok_ring_buf, @as(u64, @intCast(tok_in_slot * c)) * @sizeOf(u32));
        try self.kernels.encodeEmbedLookup(enc, tok_in_slice, self.weights.embedTokens(), h_in, c, cfg.vocab_size, d);
        enc.memoryBarrier();

        for (0..cfg.n_layers) |li| {
            const lw = self.weights.layerWeights(li);
            const layer_in = if (li == 0) h_in else if (li % 2 == 1) h_a else h_b;
            const layer_out = if (li % 2 == 0) h_a else h_b;

            // 1. Batched Attn Norm + Q, K, V (weight-sharing M = c)
            if (use_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                if (li == 0) {
                    try self.kernels.encodeRmsNormToF16(enc, layer_in, lw.attn_norm, x_f16, c, d, cfg.norm_eps);
                    enc.memoryBarrier();
                }
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_q.i8_row.weights, lw.w_q.i8_row.scales, lw.q_bias, q_all, c, q_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_k.i8_row.weights, lw.w_k.i8_row.scales, lw.k_bias, k_all, c, kv_dim, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_v.i8_row.weights, lw.w_v.i8_row.scales, lw.v_bias, v_all, c, kv_dim, d);
                self.gpu_stats.int8_nax_f16_dispatches += 3;
            } else {
                if (li == 0) {
                    try self.kernels.encodeRmsNorm(enc, layer_in, lw.attn_norm, normed, c, d, cfg.norm_eps);
                    enc.memoryBarrier();
                }
                try lin.encodeLinear(enc, normed, lw.w_q, lw.q_bias, q_all, c, q_dim, d);
                try lin.encodeLinear(enc, normed, lw.w_k, lw.k_bias, k_all, c, kv_dim, d);
                try lin.encodeLinear(enc, normed, lw.w_v, lw.v_bias, v_all, c, kv_dim, d);
            }
            enc.memoryBarrier();

            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| try self.kernels.encodeRmsNorm(enc, q_all, qn, q_all, c * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                if (lw.k_norm) |kn| try self.kernels.encodeRmsNorm(enc, k_all, kn, k_all, c * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                enc.memoryBarrier();
            }

            // 2. Concurrent per-session RoPE (skipped on NoPE layers) + KV cache append
            const apply_rope = cfg.layerUsesRope(li);
            const scaled_rope = apply_rope and cfg.rope_scaling.isScaled();
            if (scaled_rope) {
                for (sessions, 0..) |sess, b| {
                    const pos = sess.kv_cache.len;
                    const q_b = BufferSlice.at(&self.arena, self.layout.q + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                    const k_b = BufferSlice.at(&self.arena, self.layout.k + @as(u64, @intCast(b * kv_dim)) * @sizeOf(f32));
                    try self.kernels.encodeRopeScaledInPlace(enc, q_b, 1, cfg.n_heads, cfg.head_dim, pos, cfg.rope_theta, cfg.rope_scaling);
                    try self.kernels.encodeRopeScaledInPlace(enc, k_b, 1, cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_theta, cfg.rope_scaling);
                }
                enc.memoryBarrier();
            }
            const fused_unscaled_rope = apply_rope and !scaled_rope;
            for (sessions, 0..) |sess, b| {
                const pos = sess.kv_cache.len;
                const kv_bufs = try sess.kv_cache.layerBuffers(li);
                const q_b = BufferSlice.at(&self.arena, self.layout.q + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                const k_b = BufferSlice.at(&self.arena, self.layout.k + @as(u64, @intCast(b * kv_dim)) * @sizeOf(f32));
                const v_b = BufferSlice.at(&self.arena, self.layout.v + @as(u64, @intCast(b * kv_dim)) * @sizeOf(f32));

                if (kv_bufs.precision == .i8) {
                    if (fused_unscaled_rope) {
                        try self.kernels.encodeRopeQkKvAppendI8(
                            enc,
                            q_b,
                            k_b,
                            v_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            kv_bufs.k_scales.?,
                            kv_bufs.v_scales.?,
                            1,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                            pos,
                            kv_bufs.max_seq,
                            cfg.rope_theta,
                        );
                    } else {
                        try self.kernels.encodeKvCacheAppendI8(
                            enc,
                            k_b,
                            v_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            kv_bufs.k_scales.?,
                            kv_bufs.v_scales.?,
                            1,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                            kv_bufs.max_seq,
                        );
                    }
                } else {
                    if (fused_unscaled_rope) {
                        try self.kernels.encodeRopeQkKvAppend(
                            enc,
                            q_b,
                            k_b,
                            v_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            1,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                            pos,
                            kv_bufs.max_seq,
                            cfg.rope_theta,
                        );
                    } else {
                        try self.kernels.encodeKvCacheAppend(
                            enc,
                            k_b,
                            v_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            1,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                            kv_bufs.max_seq,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // 3. Concurrent per-session Split-K FlashDecoding / Causal SDPA
            for (sessions, 0..) |sess, b| {
                const pos = sess.kv_cache.len;
                const kv_len = pos + 1;
                const kv_bufs = try sess.kv_cache.layerBuffers(li);
                const q_b = BufferSlice.at(&self.arena, self.layout.q + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                const attn_b = BufferSlice.at(&self.arena, self.layout.attn_ctx + @as(u64, @intCast(b * q_dim)) * @sizeOf(f32));
                const sess_scratch = sess.decode_layout.layerScratch(&sess.decode_arena);

                const splitk_splits: usize = if (sess_scratch.splitk) |sk|
                    PhotonKernelLib.splitKNumSplits(kv_len, cfg.n_heads, sk.max_splits)
                else
                    1;

                if (kv_bufs.precision == .i8) {
                    if (splitk_splits > 1) {
                        try self.kernels.encodeCausalSdpaSplitKKvI8(
                            enc,
                            q_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            kv_bufs.k_scales.?,
                            kv_bufs.v_scales.?,
                            sess_scratch.splitk.?,
                            attn_b,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                            splitk_splits,
                        );
                        self.gpu_stats.splitk_sdpa_dispatches += 1;
                    } else {
                        try self.kernels.encodeCausalSdpaKvI8(
                            enc,
                            q_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            kv_bufs.k_scales.?,
                            kv_bufs.v_scales.?,
                            attn_b,
                            1,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                        );
                    }
                } else {
                    if (splitk_splits > 1) {
                        try self.kernels.encodeCausalSdpaSplitK(
                            enc,
                            q_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            sess_scratch.splitk.?,
                            attn_b,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                            splitk_splits,
                        );
                        self.gpu_stats.splitk_sdpa_dispatches += 1;
                    } else {
                        try self.kernels.encodeCausalSdpa(
                            enc,
                            q_b,
                            kv_bufs.k_cache,
                            kv_bufs.v_cache,
                            attn_b,
                            1,
                            kv_len,
                            cfg.n_heads,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            pos,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // 4. Batched W_o + Fused Residual+RMSNorm + Batched SwiGLU + Batched W_down + Next/Final Norm
            if (use_nax_f16) {
                const ik = lin.int8.?;
                const x_f16 = lin.f16_scratch.?;
                try ik.encodeCastF32ToF16(enc, attn_all, x_f16, c * q_dim);
                enc.memoryBarrier();
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_o.i8_row.weights, lw.w_o.i8_row.scales, null, sub_out, c, d, q_dim);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();

                try self.kernels.encodeResidualAddRmsNormToF16(enc, layer_in, sub_out, lw.ffn_norm, mid, x_f16, c, d, cfg.norm_eps);
                enc.memoryBarrier();

                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_gate.i8_row.weights, lw.w_gate.i8_row.scales, null, ffn_gate, c, cfg.d_ff, d);
                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_up.i8_row.weights, lw.w_up.i8_row.scales, null, ffn_up, c, cfg.d_ff, d);
                self.gpu_stats.int8_nax_f16_dispatches += 2;
                enc.memoryBarrier();

                try self.kernels.encodeSiluMulToF16(enc, ffn_gate, ffn_up, x_f16, c * cfg.d_ff);
                enc.memoryBarrier();

                try ik.encodeMatmulNaxPerRowF16(enc, x_f16, lw.w_down.i8_row.weights, lw.w_down.i8_row.scales, null, sub_out, c, d, cfg.d_ff);
                self.gpu_stats.int8_nax_f16_dispatches += 1;
                enc.memoryBarrier();

                if (li + 1 < cfg.n_layers) {
                    const next_lw = self.weights.layerWeights(li + 1);
                    try self.kernels.encodeResidualAddRmsNormToF16(enc, mid, sub_out, next_lw.attn_norm, layer_out, x_f16, c, d, cfg.norm_eps);
                } else {
                    try self.kernels.encodeResidualAddRmsNormToF16(enc, mid, sub_out, self.weights.finalNorm(), layer_out, x_f16, c, d, cfg.norm_eps);
                }
                enc.memoryBarrier();
            } else {
                try lin.encodeLinear(enc, attn_all, lw.w_o, null, sub_out, c, d, q_dim);
                enc.memoryBarrier();

                try self.kernels.encodeResidualAddRmsNorm(enc, layer_in, sub_out, lw.ffn_norm, mid, normed, c, d, cfg.norm_eps);
                enc.memoryBarrier();

                try lin.encodeLinear(enc, normed, lw.w_gate, null, ffn_gate, c, cfg.d_ff, d);
                try lin.encodeLinear(enc, normed, lw.w_up, null, ffn_up, c, cfg.d_ff, d);
                enc.memoryBarrier();

                try self.kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, c * cfg.d_ff);
                enc.memoryBarrier();

                try lin.encodeLinear(enc, ffn_gate, lw.w_down, null, sub_out, c, d, cfg.d_ff);
                enc.memoryBarrier();

                if (li + 1 < cfg.n_layers) {
                    const next_lw = self.weights.layerWeights(li + 1);
                    try self.kernels.encodeResidualAddRmsNorm(enc, mid, sub_out, next_lw.attn_norm, layer_out, normed, c, d, cfg.norm_eps);
                } else {
                    try self.kernels.encodeResidualAddRmsNorm(enc, mid, sub_out, self.weights.finalNorm(), layer_out, normed, c, d, cfg.norm_eps);
                }
                enc.memoryBarrier();
            }
        }

        // 5. ONE weight-sharing batched lm_head [c, V] + Batched GPU argmax [c]
        if (use_nax_f16) {
            const ik = lin.int8.?;
            const x_f16 = lin.f16_scratch.?;
            const w_lm = self.weights.lmHead().i8_row;
            try ik.encodeMatmulNaxPerRowF16(enc, x_f16, w_lm.weights, w_lm.scales, null, BufferSlice.whole(&self.logits_buf), c, cfg.vocab_size, d);
            self.gpu_stats.int8_nax_f16_dispatches += 1;
        } else {
            try lin.encodeLinear(enc, normed, self.weights.lmHead(), null, BufferSlice.whole(&self.logits_buf), c, cfg.vocab_size, d);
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

        for (sessions) |sess| {
            sess.kv_cache.len += 1;
        }
    }

    /// Executes one weight-sharing batched `M = c` Vanilla decode tick across `sessions[0..c]`.
    /// When `sync_logits` is true, copies each session's `[V]` logits into `sess.logits_readback`.
    /// Writes the next GPU argmax tokens into `next_tokens_out[0..c]` when provided.
    pub fn stepSessions(
        self: *VanillaMetalBatch,
        sessions: []const *VanillaMetalSession,
        tokens: []const u32,
        sync_logits: bool,
        next_tokens_out: ?[]u32,
    ) !void {
        const c = sessions.len;
        std.debug.assert(c >= 1 and c <= self.max_batch and tokens.len == c);

        if (c == 1) {
            try sessions[0].ingestSingleToken(tokens[0]);
            if (next_tokens_out) |out| {
                out[0] = try generation.sampleGreedy(try sessions[0].lastLogits());
            }
            return;
        }

        const tok_ring = try self.tok_ring_buf.asSliceMut(u32);
        @memcpy(tok_ring[0..c], tokens);
        const run_argmax = (next_tokens_out != null);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodeBatchedStepCore(&enc, sessions, 0, 1, run_argmax);
            enc.end();
        }

        const sample = try cmd.commitAndWait(null, "vanilla_batch_decode");
        self.gpu_stats.decode_command_buffers += 1;
        self.gpu_stats.total_dispatches += sample.dispatch_count;
        self.gpu_stats.decode_gpu_ns += sample.gpu_duration_ns;
        self.gpu_stats.total_host_submit_ns += sample.host_submit_to_complete_ns;

        if (sync_logits) {
            const v = self.weights.config.vocab_size;
            const all_logits = try self.logits_buf.asSliceConst(f32);
            for (sessions, 0..) |sess, b| {
                const dst = try sess.logits_readback.asSliceMut(f32);
                @memcpy(dst[0..v], all_logits[b * v .. (b + 1) * v]);
            }
        }
        if (next_tokens_out) |out| {
            const toks_done = try self.tok_ring_buf.asSliceConst(u32);
            for (0..c) |b| {
                if (toks_done[c + b] == metal.photon_kernels.ARGMAX_NON_FINITE_SENTINEL) {
                    return error.NonFiniteLogits;
                }
                out[b] = toks_done[c + b];
            }
        }
    }

    /// Executes `steps` (`1..MAX_FUSED_STEPS`) consecutive greedy batched `M = c` Vanilla decode
    /// steps inside ONE Metal CommandBuffer (apples-to-apples with `MetalBatchedRecGenExecutor.executeFusedGreedyBurst`).
    pub fn stepFusedGreedyBurst(
        self: *VanillaMetalBatch,
        sessions: []const *VanillaMetalSession,
        initial_tokens: []const u32,
        steps: usize,
        emitted_out: []u32,
        next_tokens_out: []u32,
    ) !void {
        const c = sessions.len;
        const n_steps = @min(steps, MAX_FUSED_STEPS);
        std.debug.assert(c >= 2 and c <= self.max_batch and n_steps >= 1);

        const tok_ring = try self.tok_ring_buf.asSliceMut(u32);
        @memcpy(tok_ring[0..c], initial_tokens);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (0..n_steps) |s| {
                try self.encodeBatchedStepCore(&enc, sessions, s, s + 1, true);
            }
            enc.end();
        }

        const sample = try cmd.commitAndWait(null, "vanilla_batch_fused_decode");
        self.gpu_stats.decode_command_buffers += 1;
        self.gpu_stats.total_dispatches += sample.dispatch_count;
        self.gpu_stats.decode_gpu_ns += sample.gpu_duration_ns;
        self.gpu_stats.total_host_submit_ns += sample.host_submit_to_complete_ns;

        const toks_done = try self.tok_ring_buf.asSliceConst(u32);
        for (0..n_steps) |s| {
            for (0..c) |b| {
                const tok = toks_done[s * c + b];
                if (tok == metal.photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
                emitted_out[s * c + b] = tok;
            }
        }
        for (0..c) |b| {
            const nt = toks_done[n_steps * c + b];
            if (nt == metal.photon_kernels.ARGMAX_NON_FINITE_SENTINEL) return error.NonFiniteLogits;
            next_tokens_out[b] = nt;
        }
    }
};

pub const BatchedVanillaParityResult = struct {
    concurrency: usize,
    decode_steps: usize,
    max_abs_diff: f64,
    tokens_matched: usize,
    total_tokens: usize,
    live_buffers_after_teardown: usize,
    passed: bool,
};

/// Verifies exact FP32 parity (`<= max_tol`, `100%` greedy token match, `live_buffer_count == 0`)
/// between `VanillaMetalBatch` (`c = 4` mixed prompt lengths) and solo `VanillaMetalSession`.
pub fn verifyBatchedVsSoloParity(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const PhotonKernelLib,
    int8: ?*const Int8KernelLib,
    weights: *const VanillaMetalWeights,
    prompts: []const []const u32,
    decode_steps: usize,
    kv_precision: KvPrecision,
    max_tol: f64,
) !BatchedVanillaParityResult {
    const c = prompts.len;
    std.debug.assert(c >= 2);
    const live_before = device.accounting.live_buffer_count;

    var max_p: usize = 0;
    for (prompts) |p| max_p = @max(max_p, p.len);
    const cap = max_p + decode_steps + 8;

    const solo_tokens = try allocator.alloc([]u32, c);
    defer {
        for (solo_tokens) |s| allocator.free(s);
        allocator.free(solo_tokens);
    }
    const solo_logits = try allocator.alloc([]f32, c);
    defer {
        for (solo_logits) |l| allocator.free(l);
        allocator.free(solo_logits);
    }

    const v = weights.config.vocab_size;

    // 1. Run each prompt solo.
    for (prompts, 0..) |p, b| {
        var solo = try VanillaMetalSession.init(allocator, device, kernels, int8, weights, cap, kv_precision, .{ .mode = .greedy });
        defer solo.deinit();
        try solo.prefill(p);

        solo_tokens[b] = try allocator.alloc(u32, decode_steps);
        solo_logits[b] = try allocator.alloc(f32, decode_steps * v);
        for (0..decode_steps) |s| {
            const lg = try solo.lastLogits();
            @memcpy(solo_logits[b][s * v .. (s + 1) * v], lg);
            solo_tokens[b][s] = try solo.stepToken();
        }
    }

    // 2. Run all `c` prompts batched via `VanillaMetalBatch`.
    var max_diff: f64 = 0.0;
    var matched: usize = 0;
    {
        const sess_arr = try allocator.alloc(VanillaMetalSession, c);
        var sess_init: usize = 0;
        defer {
            for (sess_arr[0..sess_init]) |*s| s.deinit();
            allocator.free(sess_arr);
        }
        const sess_ptrs = try allocator.alloc(*VanillaMetalSession, c);
        defer allocator.free(sess_ptrs);

        for (prompts, 0..) |p, b| {
            sess_arr[b] = try VanillaMetalSession.init(allocator, device, kernels, int8, weights, cap, kv_precision, .{ .mode = .greedy });
            sess_init += 1;
            sess_ptrs[b] = &sess_arr[b];
            try sess_arr[b].prefill(p);
        }

        var batch = try VanillaMetalBatch.init(device, kernels, int8, weights, c);
        defer batch.deinit();

        const cur_toks = try allocator.alloc(u32, c);
        defer allocator.free(cur_toks);
        const next_toks = try allocator.alloc(u32, c);
        defer allocator.free(next_toks);

        for (0..decode_steps) |s| {
            for (0..c) |b| {
                const lg = try sess_arr[b].lastLogits();
                const d = maxAbsDiffF32(solo_logits[b][s * v .. (s + 1) * v], lg);
                if (d > max_diff) max_diff = d;
                cur_toks[b] = try generation.sampleGreedy(lg);
                if (cur_toks[b] == solo_tokens[b][s]) matched += 1;
            }
            try batch.stepSessions(sess_ptrs, cur_toks, true, next_toks);
            // Verify GPU batched argmax agrees 100% with CPU sampleGreedy on synced logits!
            for (0..c) |b| {
                const cpu_next = try generation.sampleGreedy(try sess_arr[b].lastLogits());
                if (next_toks[b] != cpu_next) return error.ArgmaxMismatch;
            }
        }
    }

    const leaked = device.accounting.live_buffer_count -| live_before;
    const total = c * decode_steps;
    return .{
        .concurrency = c,
        .decode_steps = decode_steps,
        .max_abs_diff = max_diff,
        .tokens_matched = matched,
        .total_tokens = total,
        .live_buffers_after_teardown = leaked,
        .passed = (max_diff <= max_tol) and (matched == total) and (leaked == 0),
    };
}
