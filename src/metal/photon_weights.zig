const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const StorageMode = @import("buffer.zig").StorageMode;
const photon_kernels = @import("photon_kernels.zig");

const BufferSlice = photon_kernels.BufferSlice;
const TransformerLayerBuffers = photon_kernels.TransformerLayerBuffers;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;

pub const WeightsError = error{
    LowerEncodersReleased,
} || core.MetalError ||
    core.CoreError ||
    photon.Error ||
    generation.WeightsIoError ||
    model.ValidateError ||
    std.mem.Allocator.Error;

/// Alignment for packed tensor slices inside Metal weight buffers (matches TENSOR_ABI §2.1).
const SLICE_ALIGN: u64 = 16;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn checkedBytes(elems: usize) WeightsError!u64 {
    const b = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

pub const UploadOptions = struct {
    /// Target Metal storage mode for weight residency buffers (default `.private` GPU-resident).
    storage_mode: StorageMode = .private,
};

pub const MetalWeightsReleaseReport = struct {
    /// Exact sum of logical FP32 tensor bytes freed from `lower_encoder_group`.
    tensor_bytes_released: u64 = 0,
    /// Metal buffer logical byte length freed (`MTLBuffer.length`).
    logical_bytes_released: u64 = 0,
    /// Metal buffer allocated byte size freed (`MTLBuffer.allocatedSize`).
    allocated_bytes_released: u64 = 0,
    /// Tracked `Device.accounting.totalAllocatedBytes()` immediately before release.
    tracked_allocated_before: u64 = 0,
    /// Tracked `Device.accounting.totalAllocatedBytes()` immediately after release.
    tracked_allocated_after: u64 = 0,
    /// Live `[MTLDevice currentAllocatedSize]` immediately before release.
    driver_allocated_before: u64 = 0,
    /// Live `[MTLDevice currentAllocatedSize]` immediately after release.
    driver_allocated_after: u64 = 0,
};

pub const MetalChunkerSlices = union(enum) {
    concat: void,
    rmsnorm_linear: struct {
        norm_weight: BufferSlice,
        proj_weight: BufferSlice,
        proj_bias: BufferSlice,
    },
    pos_linear: struct {
        pos_emb: BufferSlice,
        proj_weight: BufferSlice,
        proj_bias: BufferSlice,
    },
    linear: struct {
        proj_weight: BufferSlice,
        proj_bias: BufferSlice,
    },
};

pub const MetalConverterSlices = struct {
    weight: BufferSlice,
    bias: BufferSlice,
};

pub const MetalStackSlices = struct {
    buffer: *const Buffer,
    layers: []const LayerOffsets,
    final_norm_offset: u64,

    pub fn layerBuffers(self: MetalStackSlices, layer_idx: usize) TransformerLayerBuffers {
        const off = self.layers[layer_idx];
        return .{
            .attn_norm = BufferSlice.at(self.buffer, off.attn_norm),
            .w_q = BufferSlice.at(self.buffer, off.w_q),
            .w_k = BufferSlice.at(self.buffer, off.w_k),
            .w_v = BufferSlice.at(self.buffer, off.w_v),
            .w_o = BufferSlice.at(self.buffer, off.w_o),
            .ffn_norm = BufferSlice.at(self.buffer, off.ffn_norm),
            .w_gate = BufferSlice.at(self.buffer, off.w_gate),
            .w_up = BufferSlice.at(self.buffer, off.w_up),
            .w_down = BufferSlice.at(self.buffer, off.w_down),
        };
    }

    pub fn finalNorm(self: MetalStackSlices) BufferSlice {
        return BufferSlice.at(self.buffer, self.final_norm_offset);
    }
};

pub const LayerOffsets = struct {
    attn_norm: u64,
    w_q: u64,
    w_k: u64,
    w_v: u64,
    w_o: u64,
    ffn_norm: u64,
    w_gate: u64,
    w_up: u64,
    w_down: u64,
};

const StackOffsets = struct {
    layers: []LayerOffsets,
    final_norm: u64,

    fn deinit(self: *StackOffsets, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
    }
};

const ChunkerOffsets = union(enum) {
    concat: void,
    rmsnorm_linear: struct {
        norm_weight: u64,
        proj_weight: u64,
        proj_bias: u64,
    },
    pos_linear: struct {
        pos_emb: u64,
        proj_weight: u64,
        proj_bias: u64,
    },
    linear: struct {
        proj_weight: u64,
        proj_bias: u64,
    },

    fn slices(self: ChunkerOffsets, buf: *const Buffer) MetalChunkerSlices {
        return switch (self) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => |o| .{ .rmsnorm_linear = .{
                .norm_weight = BufferSlice.at(buf, o.norm_weight),
                .proj_weight = BufferSlice.at(buf, o.proj_weight),
                .proj_bias = BufferSlice.at(buf, o.proj_bias),
            } },
            .pos_linear => |o| .{ .pos_linear = .{
                .pos_emb = BufferSlice.at(buf, o.pos_emb),
                .proj_weight = BufferSlice.at(buf, o.proj_weight),
                .proj_bias = BufferSlice.at(buf, o.proj_bias),
            } },
            .linear => |o| .{ .linear = .{
                .proj_weight = BufferSlice.at(buf, o.proj_weight),
                .proj_bias = BufferSlice.at(buf, o.proj_bias),
            } },
        };
    }
};

const ConverterOffsets = struct {
    weight: u64,
    bias: u64,
};

const GroupBuilder = struct {
    cursor: u64 = 0,
    tensor_bytes: u64 = 0,

    fn reserve(self: *GroupBuilder, elems: usize) WeightsError!u64 {
        const bytes = try checkedBytes(elems);
        const aligned = alignUp(self.cursor, SLICE_ALIGN);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        self.tensor_bytes += bytes;
        return aligned;
    }

    fn reserveStack(self: *GroupBuilder, allocator: std.mem.Allocator, cfg: *const PhotonConfig) WeightsError!StackOffsets {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        const layers = try allocator.alloc(LayerOffsets, cfg.n_layers);
        errdefer allocator.free(layers);

        for (layers) |*layer| {
            layer.* = .{
                .attn_norm = try self.reserve(d),
                .w_q = try self.reserve(q_dim * d),
                .w_k = try self.reserve(kv_dim * d),
                .w_v = try self.reserve(kv_dim * d),
                .w_o = try self.reserve(d * q_dim),
                .ffn_norm = try self.reserve(d),
                .w_gate = try self.reserve(ff * d),
                .w_up = try self.reserve(ff * d),
                .w_down = try self.reserve(d * ff),
            };
        }
        const final_norm = try self.reserve(d);
        return .{
            .layers = layers,
            .final_norm = final_norm,
        };
    }

    fn reserveChunker(self: *GroupBuilder, cfg: *const PhotonConfig, lvl: usize) WeightsError!ChunkerOffsets {
        const c_l = cfg.chunk_sizes[lvl];
        const d_in = cfg.chunkerInputDim(lvl);
        const d_out = cfg.d_model;
        const flat_in = c_l * d_in;

        return switch (cfg.chunkerTypeAt(lvl)) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => .{ .rmsnorm_linear = .{
                .norm_weight = try self.reserve(flat_in),
                .proj_weight = try self.reserve(d_out * flat_in),
                .proj_bias = try self.reserve(d_out),
            } },
            .pos_linear => .{ .pos_linear = .{
                .pos_emb = try self.reserve(c_l * d_in),
                .proj_weight = try self.reserve(d_out * flat_in),
                .proj_bias = try self.reserve(d_out),
            } },
            .linear => .{ .linear = .{
                .proj_weight = try self.reserve(d_out * flat_in),
                .proj_bias = try self.reserve(d_out),
            } },
        };
    }

    fn reserveConverter(self: *GroupBuilder, cfg: *const PhotonConfig, lvl: usize) WeightsError!ConverterOffsets {
        const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
        return .{
            .weight = try self.reserve(expanded * cfg.d_model),
            .bias = try self.reserve(expanded),
        };
    }

    fn totalLogicalBytes(self: GroupBuilder) usize {
        return @intCast(@max(alignUp(self.cursor, SLICE_ALIGN), SLICE_ALIGN));
    }
};

fn writeHostTensorAt(dst_bytes: []u8, offset: u64, tensor: *const core.HostTensor) WeightsError!void {
    const src = tensor.rawBytesConst();
    const off: usize = @intCast(offset);
    if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[off .. off + src.len], src);
}

fn writeStackFromPhoton(
    dst_bytes: []u8,
    offsets: *const StackOffsets,
    stack: *const photon.TransformerStackWeights,
) WeightsError!void {
    for (stack.layers, offsets.layers) |*layer, lo| {
        try writeHostTensorAt(dst_bytes, lo.attn_norm, &layer.attn_norm);
        try writeHostTensorAt(dst_bytes, lo.w_q, &layer.w_q);
        try writeHostTensorAt(dst_bytes, lo.w_k, &layer.w_k);
        try writeHostTensorAt(dst_bytes, lo.w_v, &layer.w_v);
        try writeHostTensorAt(dst_bytes, lo.w_o, &layer.w_o);
        try writeHostTensorAt(dst_bytes, lo.ffn_norm, &layer.ffn_norm);
        try writeHostTensorAt(dst_bytes, lo.w_gate, &layer.w_gate);
        try writeHostTensorAt(dst_bytes, lo.w_up, &layer.w_up);
        try writeHostTensorAt(dst_bytes, lo.w_down, &layer.w_down);
    }
    try writeHostTensorAt(dst_bytes, offsets.final_norm, &stack.final_norm);
}

fn writeChunkerFromPhoton(
    dst_bytes: []u8,
    offsets: ChunkerOffsets,
    chunker: *const photon.ChunkerWeights,
) WeightsError!void {
    switch (offsets) {
        .concat => {},
        .rmsnorm_linear => |o| {
            const w = chunker.rmsnorm_linear;
            try writeHostTensorAt(dst_bytes, o.norm_weight, &w.norm_weight);
            try writeHostTensorAt(dst_bytes, o.proj_weight, &w.proj_weight);
            try writeHostTensorAt(dst_bytes, o.proj_bias, &w.proj_bias);
        },
        .pos_linear => |o| {
            const w = chunker.pos_linear;
            try writeHostTensorAt(dst_bytes, o.pos_emb, &w.pos_emb);
            try writeHostTensorAt(dst_bytes, o.proj_weight, &w.proj_weight);
            try writeHostTensorAt(dst_bytes, o.proj_bias, &w.proj_bias);
        },
        .linear => |o| {
            const w = chunker.linear;
            try writeHostTensorAt(dst_bytes, o.proj_weight, &w.proj_weight);
            try writeHostTensorAt(dst_bytes, o.proj_bias, &w.proj_bias);
        },
    }
}

fn writeReaderTensorAt(
    dst_bytes: []u8,
    offset: u64,
    reader: *const model.CheckpointReader,
    comptime fmt: []const u8,
    args: anytype,
    expected_shape: []const usize,
) WeightsError!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;

    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32) return error.TensorDTypeMismatch;
    const expected = try core.Shape.init(expected_shape);
    if (!entry.shape.eql(expected)) return error.TensorShapeMismatch;

    const src = try reader.tensorBytes(name);
    const off: usize = @intCast(offset);
    if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[off .. off + src.len], src);
}

fn writeStackFromReader(
    dst_bytes: []u8,
    offsets: *const StackOffsets,
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    l1: usize,
    comptime role: []const u8,
) WeightsError!void {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;

    for (offsets.layers, 0..) |lo, i| {
        try writeReaderTensorAt(dst_bytes, lo.attn_norm, reader, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &.{d});
        try writeReaderTensorAt(dst_bytes, lo.w_q, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, &.{ q_dim, d });
        try writeReaderTensorAt(dst_bytes, lo.w_k, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, &.{ kv_dim, d });
        try writeReaderTensorAt(dst_bytes, lo.w_v, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, &.{ kv_dim, d });
        try writeReaderTensorAt(dst_bytes, lo.w_o, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, &.{ d, q_dim });
        try writeReaderTensorAt(dst_bytes, lo.ffn_norm, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &.{d});
        try writeReaderTensorAt(dst_bytes, lo.w_gate, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, &.{ ff, d });
        try writeReaderTensorAt(dst_bytes, lo.w_up, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, &.{ ff, d });
        try writeReaderTensorAt(dst_bytes, lo.w_down, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, &.{ d, ff });
    }
    try writeReaderTensorAt(dst_bytes, offsets.final_norm, reader, "level.{d}." ++ role ++ ".final_norm.weight", .{l1}, &.{d});
}

fn writeChunkerFromReader(
    dst_bytes: []u8,
    offsets: ChunkerOffsets,
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    lvl: usize,
) WeightsError!void {
    const l1 = lvl + 1;
    const c_l = cfg.chunk_sizes[lvl];
    const d_in = cfg.chunkerInputDim(lvl);
    const d_out = cfg.d_model;
    const flat_in = c_l * d_in;

    switch (offsets) {
        .concat => {},
        .rmsnorm_linear => |o| {
            try writeReaderTensorAt(dst_bytes, o.norm_weight, reader, "level.{d}.chunker.norm.weight", .{l1}, &.{flat_in});
            try writeReaderTensorAt(dst_bytes, o.proj_weight, reader, "level.{d}.chunker.proj.weight", .{l1}, &.{ d_out, flat_in });
            try writeReaderTensorAt(dst_bytes, o.proj_bias, reader, "level.{d}.chunker.proj.bias", .{l1}, &.{d_out});
        },
        .pos_linear => |o| {
            try writeReaderTensorAt(dst_bytes, o.pos_emb, reader, "level.{d}.chunker.pos_emb", .{l1}, &.{ c_l, d_in });
            try writeReaderTensorAt(dst_bytes, o.proj_weight, reader, "level.{d}.chunker.proj.weight", .{l1}, &.{ d_out, flat_in });
            try writeReaderTensorAt(dst_bytes, o.proj_bias, reader, "level.{d}.chunker.proj.bias", .{l1}, &.{d_out});
        },
        .linear => |o| {
            try writeReaderTensorAt(dst_bytes, o.proj_weight, reader, "level.{d}.chunker.proj.weight", .{l1}, &.{ d_out, flat_in });
            try writeReaderTensorAt(dst_bytes, o.proj_bias, reader, "level.{d}.chunker.proj.bias", .{l1}, &.{d_out});
        },
    }
}

fn finalizeGroupBuffer(
    device: *Device,
    staging: *Buffer,
    storage_mode: StorageMode,
) WeightsError!Buffer {
    if (storage_mode == .shared) {
        const out = staging.*;
        staging.handle = null; // transfer ownership
        return out;
    }

    var private_buf = try device.allocPrivate(@intCast(staging.logical_bytes));
    errdefer private_buf.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(staging, 0, &private_buf, 0, staging.logical_bytes);
    _ = try cmd.commitAndWait(null, "upload_weights_blit");
    return private_buf;
}

/// GPU-resident PHOTON weight container split into two explicit Metal residency groups (PHOTON_SPEC §6.5):
/// - `lower_encoder_group`: `enc_embed`, `chunker[0..L-2]`, `encoder[0..L-2]`
/// - `core_decode_group`: `chunker[L-1]`, `encoder[L-1]`, `converter[0..L-1]`, `decoder[0..L-1]`,
///   `dec_embed`, `lm_head`, `start_latent`
///
/// Calling `releaseLowerEncoders()` physically releases the Metal `MTLBuffer` backing
/// `lower_encoder_group` (setting its handle to `null`), making accidental GPU access to lower
/// encoder weights structurally impossible and measurably reducing Metal GPU memory residency.
pub const MetalPhotonWeights = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: PhotonConfig,
    storage_mode: StorageMode,
    is_synthetic_fixture: bool,

    // Residency Group 1 (releasable for RecGen): enc_embed, chunker[0..L-2], encoder[0..L-2]
    lower_encoder_buf: ?Buffer,
    enc_embed_offset: u64,
    lower_chunker_offsets: []ChunkerOffsets, // length L - 1
    lower_encoder_offsets: []StackOffsets, // length L - 1

    // Residency Group 2 (always resident): top chunker/encoder, all converters/decoders, dec_embed, lm_head, start_latent
    core_decode_buf: Buffer,
    top_chunker_offset: ChunkerOffsets,
    top_encoder_offset: StackOffsets,
    converter_offsets: []ConverterOffsets, // length L
    decoder_offsets: []StackOffsets, // length L
    dec_embed_offset: u64,
    lm_head_offset: u64,
    start_latent_offset: u64,

    // Exact byte accounting
    lower_encoder_tensor_bytes: u64,
    core_decode_tensor_bytes: u64,
    lower_encoder_bytes_released: u64,
    lower_encoder_tensor_bytes_released: u64,
    lower_encoders_released: bool,

    const LayoutPlan = struct {
        lower_builder: GroupBuilder,
        core_builder: GroupBuilder,
        enc_embed_offset: u64,
        lower_chunker_offsets: []ChunkerOffsets,
        lower_encoder_offsets: []StackOffsets,
        top_chunker_offset: ChunkerOffsets,
        top_encoder_offset: StackOffsets,
        converter_offsets: []ConverterOffsets,
        decoder_offsets: []StackOffsets,
        dec_embed_offset: u64,
        lm_head_offset: u64,
        start_latent_offset: u64,

        fn init(allocator: std.mem.Allocator, cfg: *const PhotonConfig) WeightsError!LayoutPlan {
            const num_levels = cfg.num_levels;
            const top_lvl = num_levels - 1;

            var lower = GroupBuilder{};
            var core_b = GroupBuilder{};

            // Lower encoder group: enc_embed + chunker[0..L-2] + encoder[0..L-2]
            const enc_embed_offset = try lower.reserve(cfg.vocab_size * cfg.d_0_enc);

            const lower_chunkers = try allocator.alloc(ChunkerOffsets, top_lvl);
            errdefer allocator.free(lower_chunkers);

            const lower_encoders = try allocator.alloc(StackOffsets, top_lvl);
            var le_init: usize = 0;
            errdefer {
                for (lower_encoders[0..le_init]) |*s| s.deinit(allocator);
                allocator.free(lower_encoders);
            }

            for (0..top_lvl) |lvl| {
                lower_chunkers[lvl] = try lower.reserveChunker(cfg, lvl);
                lower_encoders[lvl] = try lower.reserveStack(allocator, cfg);
                le_init += 1;
            }

            // Core decode group: top chunker/encoder, all converters/decoders, dec_embed, lm_head, start_latent
            const top_chunker_offset = try core_b.reserveChunker(cfg, top_lvl);
            var top_encoder_offset = try core_b.reserveStack(allocator, cfg);
            errdefer top_encoder_offset.deinit(allocator);

            const converters = try allocator.alloc(ConverterOffsets, num_levels);
            errdefer allocator.free(converters);

            const decoders = try allocator.alloc(StackOffsets, num_levels);
            var dec_init: usize = 0;
            errdefer {
                for (decoders[0..dec_init]) |*s| s.deinit(allocator);
                allocator.free(decoders);
            }

            for (0..num_levels) |lvl| {
                converters[lvl] = try core_b.reserveConverter(cfg, lvl);
                decoders[lvl] = try core_b.reserveStack(allocator, cfg);
                dec_init += 1;
            }

            const dec_embed_offset = try core_b.reserve(cfg.vocab_size * cfg.d0Dec());
            const lm_head_offset = try core_b.reserve(cfg.vocab_size * cfg.d0Dec());
            // Always allocate a `[d_model]` slot for start_latent (zero-filled when `.zeros`).
            const start_latent_offset = try core_b.reserve(cfg.d_model);

            return .{
                .lower_builder = lower,
                .core_builder = core_b,
                .enc_embed_offset = enc_embed_offset,
                .lower_chunker_offsets = lower_chunkers,
                .lower_encoder_offsets = lower_encoders,
                .top_chunker_offset = top_chunker_offset,
                .top_encoder_offset = top_encoder_offset,
                .converter_offsets = converters,
                .decoder_offsets = decoders,
                .dec_embed_offset = dec_embed_offset,
                .lm_head_offset = lm_head_offset,
                .start_latent_offset = start_latent_offset,
            };
        }

        fn deinit(self: *LayoutPlan, allocator: std.mem.Allocator) void {
            allocator.free(self.lower_chunker_offsets);
            for (self.lower_encoder_offsets) |*s| s.deinit(allocator);
            allocator.free(self.lower_encoder_offsets);
            self.top_encoder_offset.deinit(allocator);
            allocator.free(self.converter_offsets);
            for (self.decoder_offsets) |*s| s.deinit(allocator);
            allocator.free(self.decoder_offsets);
        }
    };

    /// Uploads in-memory FP32 `photon.PhotonWeights` into explicit Metal residency groups.
    pub fn uploadFromPhotonWeights(
        allocator: std.mem.Allocator,
        device: *Device,
        src: *const PhotonWeights,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        try src.config.validate();
        const cfg = src.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;

        var plan = try LayoutPlan.init(allocator, &cfg);
        errdefer plan.deinit(allocator);

        var lower_staging = try device.allocShared(plan.lower_builder.totalLogicalBytes());
        defer lower_staging.deinit();
        const lower_bytes = try lower_staging.asBytesMut();
        @memset(lower_bytes, 0);

        try writeHostTensorAt(lower_bytes, plan.enc_embed_offset, &src.enc_embed);
        for (0..top_lvl) |lvl| {
            try writeChunkerFromPhoton(lower_bytes, plan.lower_chunker_offsets[lvl], &src.levels[lvl].chunker);
            try writeStackFromPhoton(lower_bytes, &plan.lower_encoder_offsets[lvl], &src.levels[lvl].encoder);
        }

        var core_staging = try device.allocShared(plan.core_builder.totalLogicalBytes());
        defer core_staging.deinit();
        const core_bytes = try core_staging.asBytesMut();
        @memset(core_bytes, 0);

        try writeChunkerFromPhoton(core_bytes, plan.top_chunker_offset, &src.levels[top_lvl].chunker);
        try writeStackFromPhoton(core_bytes, &plan.top_encoder_offset, &src.levels[top_lvl].encoder);
        for (0..num_levels) |lvl| {
            try writeHostTensorAt(core_bytes, plan.converter_offsets[lvl].weight, &src.levels[lvl].converter.weight);
            try writeHostTensorAt(core_bytes, plan.converter_offsets[lvl].bias, &src.levels[lvl].converter.bias);
            try writeStackFromPhoton(core_bytes, &plan.decoder_offsets[lvl], &src.levels[lvl].decoder);
        }
        try writeHostTensorAt(core_bytes, plan.dec_embed_offset, &src.dec_embed);
        try writeHostTensorAt(core_bytes, plan.lm_head_offset, &src.lm_head);
        if (src.start_latent) |*sl| {
            try writeHostTensorAt(core_bytes, plan.start_latent_offset, sl);
        }

        var lower_buf = try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
        errdefer lower_buf.deinit();
        var core_buf = try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
        errdefer core_buf.deinit();

        const core_tensor_bytes = if (cfg.start_latent_mode == .zeros)
            plan.core_builder.tensor_bytes - try checkedBytes(cfg.d_model)
        else
            plan.core_builder.tensor_bytes;

        return .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .storage_mode = options.storage_mode,
            .is_synthetic_fixture = src.is_synthetic_fixture,
            .lower_encoder_buf = lower_buf,
            .enc_embed_offset = plan.enc_embed_offset,
            .lower_chunker_offsets = plan.lower_chunker_offsets,
            .lower_encoder_offsets = plan.lower_encoder_offsets,
            .core_decode_buf = core_buf,
            .top_chunker_offset = plan.top_chunker_offset,
            .top_encoder_offset = plan.top_encoder_offset,
            .converter_offsets = plan.converter_offsets,
            .decoder_offsets = plan.decoder_offsets,
            .dec_embed_offset = plan.dec_embed_offset,
            .lm_head_offset = plan.lm_head_offset,
            .start_latent_offset = plan.start_latent_offset,
            .lower_encoder_tensor_bytes = plan.lower_builder.tensor_bytes,
            .core_decode_tensor_bytes = core_tensor_bytes,
            .lower_encoder_bytes_released = 0,
            .lower_encoder_tensor_bytes_released = 0,
            .lower_encoders_released = false,
        };
    }

    /// Streams and validates tensors directly from an `RFRT` v1 `CheckpointReader` into Metal
    /// residency groups without materializing an intermediate host `PhotonWeights` copy.
    pub fn uploadFromCheckpointReader(
        allocator: std.mem.Allocator,
        device: *Device,
        reader: *const model.CheckpointReader,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        const meta = reader.meta();
        const cfg = try generation.metaToConfig(meta);
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        var plan = try LayoutPlan.init(allocator, &cfg);
        errdefer plan.deinit(allocator);

        var lower_staging = try device.allocShared(plan.lower_builder.totalLogicalBytes());
        defer lower_staging.deinit();
        const lower_bytes = try lower_staging.asBytesMut();
        @memset(lower_bytes, 0);

        try writeReaderTensorAt(lower_bytes, plan.enc_embed_offset, reader, "enc_embed.weight", .{}, &.{ cfg.vocab_size, cfg.d_0_enc });
        for (0..top_lvl) |lvl| {
            try writeChunkerFromReader(lower_bytes, plan.lower_chunker_offsets[lvl], reader, &cfg, lvl);
            try writeStackFromReader(lower_bytes, &plan.lower_encoder_offsets[lvl], reader, &cfg, lvl + 1, "encoder");
        }

        var core_staging = try device.allocShared(plan.core_builder.totalLogicalBytes());
        defer core_staging.deinit();
        const core_bytes = try core_staging.asBytesMut();
        @memset(core_bytes, 0);

        try writeChunkerFromReader(core_bytes, plan.top_chunker_offset, reader, &cfg, top_lvl);
        try writeStackFromReader(core_bytes, &plan.top_encoder_offset, reader, &cfg, top_lvl + 1, "encoder");
        for (0..num_levels) |lvl| {
            const l1 = lvl + 1;
            const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            try writeReaderTensorAt(core_bytes, plan.converter_offsets[lvl].weight, reader, "level.{d}.converter.weight", .{l1}, &.{ expanded, d_model });
            try writeReaderTensorAt(core_bytes, plan.converter_offsets[lvl].bias, reader, "level.{d}.converter.bias", .{l1}, &.{expanded});
            try writeStackFromReader(core_bytes, &plan.decoder_offsets[lvl], reader, &cfg, l1, "decoder");
        }
        try writeReaderTensorAt(core_bytes, plan.dec_embed_offset, reader, "dec_embed.weight", .{}, &.{ cfg.vocab_size, d_0_dec });
        try writeReaderTensorAt(core_bytes, plan.lm_head_offset, reader, "lm_head.weight", .{}, &.{ cfg.vocab_size, d_0_dec });
        if (cfg.start_latent_mode == .learned) {
            try writeReaderTensorAt(core_bytes, plan.start_latent_offset, reader, "start_latent", .{}, &.{d_model});
        }

        const expected_core_tensor_bytes = if (cfg.start_latent_mode == .zeros)
            plan.core_builder.tensor_bytes - try checkedBytes(d_model)
        else
            plan.core_builder.tensor_bytes;
        const expected_total_params = (plan.lower_builder.tensor_bytes + expected_core_tensor_bytes) / @sizeOf(f32);
        if (expected_total_params != reader.totalParameters()) {
            return error.ParameterCountMismatch;
        }

        var lower_buf = try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
        errdefer lower_buf.deinit();
        var core_buf = try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
        errdefer core_buf.deinit();

        return .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .storage_mode = options.storage_mode,
            .is_synthetic_fixture = reader.provenance().is_synthetic_fixture,
            .lower_encoder_buf = lower_buf,
            .enc_embed_offset = plan.enc_embed_offset,
            .lower_chunker_offsets = plan.lower_chunker_offsets,
            .lower_encoder_offsets = plan.lower_encoder_offsets,
            .core_decode_buf = core_buf,
            .top_chunker_offset = plan.top_chunker_offset,
            .top_encoder_offset = plan.top_encoder_offset,
            .converter_offsets = plan.converter_offsets,
            .decoder_offsets = plan.decoder_offsets,
            .dec_embed_offset = plan.dec_embed_offset,
            .lm_head_offset = plan.lm_head_offset,
            .start_latent_offset = plan.start_latent_offset,
            .lower_encoder_tensor_bytes = plan.lower_builder.tensor_bytes,
            .core_decode_tensor_bytes = expected_core_tensor_bytes,
            .lower_encoder_bytes_released = 0,
            .lower_encoder_tensor_bytes_released = 0,
            .lower_encoders_released = false,
        };
    }

    /// Convenience helper: opens a validated `RFRT` v1 byte buffer and uploads directly to Metal.
    pub fn uploadFromCheckpointBytes(
        allocator: std.mem.Allocator,
        device: *Device,
        bytes: []const u8,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
        defer reader.deinit();
        return uploadFromCheckpointReader(allocator, device, &reader, options);
    }

    pub fn deinit(self: *MetalPhotonWeights) void {
        if (self.lower_encoder_buf) |*buf| {
            buf.deinit();
            self.lower_encoder_buf = null;
        }
        self.core_decode_buf.deinit();

        self.allocator.free(self.lower_chunker_offsets);
        for (self.lower_encoder_offsets) |*s| s.deinit(self.allocator);
        self.allocator.free(self.lower_encoder_offsets);

        self.top_encoder_offset.deinit(self.allocator);
        self.allocator.free(self.converter_offsets);
        for (self.decoder_offsets) |*s| s.deinit(self.allocator);
        self.allocator.free(self.decoder_offsets);
    }

    /// Physically releases the Metal buffer backing `lower_encoder_group` (`enc_embed`,
    /// `chunker[0..L-2]`, `encoder[0..L-2]`), setting its handle to `null`, recording exact
    /// released byte counts, and capturing both tracked and live Metal driver residency.
    /// Idempotent: subsequent calls report `0` newly released bytes.
    pub fn releaseLowerEncoders(self: *MetalPhotonWeights) MetalWeightsReleaseReport {
        const tracked_before = self.device.accounting.totalAllocatedBytes();
        const driver_before = self.device.driverCurrentAllocatedBytes();

        var report = MetalWeightsReleaseReport{
            .tracked_allocated_before = tracked_before,
            .tracked_allocated_after = tracked_before,
            .driver_allocated_before = driver_before,
            .driver_allocated_after = driver_before,
        };

        if (self.lower_encoder_buf) |*buf| {
            report.tensor_bytes_released = self.lower_encoder_tensor_bytes;
            report.logical_bytes_released = buf.logical_bytes;
            report.allocated_bytes_released = buf.allocated_bytes;

            buf.deinit();
            self.lower_encoder_buf = null;

            self.lower_encoder_bytes_released += report.allocated_bytes_released;
            self.lower_encoder_tensor_bytes_released += report.tensor_bytes_released;
            self.lower_encoder_tensor_bytes = 0;
        }

        self.lower_encoders_released = true;
        report.tracked_allocated_after = self.device.accounting.totalAllocatedBytes();
        report.driver_allocated_after = self.device.driverCurrentAllocatedBytes();
        return report;
    }

    pub fn lowerEncodersReleased(self: *const MetalPhotonWeights) bool {
        return self.lower_encoders_released or self.lower_encoder_buf == null;
    }

    /// Currently resident Metal `allocatedSize` bytes owned by `lower_encoder_group` (`0` after release).
    pub fn lowerEncoderAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        return if (self.lower_encoder_buf) |*b| b.allocated_bytes else 0;
    }

    /// Currently resident Metal `allocatedSize` bytes owned by `core_decode_group`.
    pub fn coreDecodeAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        return self.core_decode_buf.allocated_bytes;
    }

    /// Total tracked Metal `allocatedSize` bytes currently held by this weight container.
    pub fn allocatedBytes(self: *const MetalPhotonWeights) u64 {
        return self.lowerEncoderAllocatedBytes() + self.coreDecodeAllocatedBytes();
    }

    /// Total Metal `length` (logical buffer size) bytes currently held by this weight container.
    pub fn logicalBytes(self: *const MetalPhotonWeights) u64 {
        const lower_len: u64 = if (self.lower_encoder_buf) |*b| b.logical_bytes else 0;
        return lower_len + self.core_decode_buf.logical_bytes;
    }

    /// Exact logical FP32 tensor bytes currently resident across live groups.
    pub fn tensorBytes(self: *const MetalPhotonWeights) u64 {
        return self.lower_encoder_tensor_bytes + self.core_decode_tensor_bytes;
    }

    /// Live Metal driver residency `[MTLDevice currentAllocatedSize]`.
    pub fn driverCurrentAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        return self.device.driverCurrentAllocatedBytes();
    }

    // --- Typed BufferSlice accessors (structurally reject lower-encoder access after release) ---

    pub fn encEmbed(self: *const MetalPhotonWeights) error{LowerEncodersReleased}!BufferSlice {
        const buf = if (self.lower_encoder_buf) |*b| b else return error.LowerEncodersReleased;
        return BufferSlice.at(buf, self.enc_embed_offset);
    }

    pub fn chunker(self: *const MetalPhotonWeights, lvl: usize) error{LowerEncodersReleased}!MetalChunkerSlices {
        const top_lvl = self.config.num_levels - 1;
        std.debug.assert(lvl <= top_lvl);
        if (lvl == top_lvl) return self.topChunker();
        const buf = if (self.lower_encoder_buf) |*b| b else return error.LowerEncodersReleased;
        return self.lower_chunker_offsets[lvl].slices(buf);
    }

    pub fn encoder(self: *const MetalPhotonWeights, lvl: usize) error{LowerEncodersReleased}!MetalStackSlices {
        const top_lvl = self.config.num_levels - 1;
        std.debug.assert(lvl <= top_lvl);
        if (lvl == top_lvl) return self.topEncoder();
        const buf = if (self.lower_encoder_buf) |*b| b else return error.LowerEncodersReleased;
        const stack = &self.lower_encoder_offsets[lvl];
        return .{
            .buffer = buf,
            .layers = stack.layers,
            .final_norm_offset = stack.final_norm,
        };
    }

    pub fn topChunker(self: *const MetalPhotonWeights) MetalChunkerSlices {
        return self.top_chunker_offset.slices(&self.core_decode_buf);
    }

    pub fn topEncoder(self: *const MetalPhotonWeights) MetalStackSlices {
        return .{
            .buffer = &self.core_decode_buf,
            .layers = self.top_encoder_offset.layers,
            .final_norm_offset = self.top_encoder_offset.final_norm,
        };
    }

    pub fn converter(self: *const MetalPhotonWeights, lvl: usize) MetalConverterSlices {
        const o = self.converter_offsets[lvl];
        return .{
            .weight = BufferSlice.at(&self.core_decode_buf, o.weight),
            .bias = BufferSlice.at(&self.core_decode_buf, o.bias),
        };
    }

    pub fn decoder(self: *const MetalPhotonWeights, lvl: usize) MetalStackSlices {
        const stack = &self.decoder_offsets[lvl];
        return .{
            .buffer = &self.core_decode_buf,
            .layers = stack.layers,
            .final_norm_offset = stack.final_norm,
        };
    }

    pub fn decEmbed(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.dec_embed_offset);
    }

    pub fn lmHead(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.lm_head_offset);
    }

    pub fn startLatent(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.start_latent_offset);
    }
};
