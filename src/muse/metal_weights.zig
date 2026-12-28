const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const rfrt_io = @import("rfrt_io.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const MetalError = core.MetalError;
const MuseConfig = config_mod.MuseConfig;
const MuseHostWeights = config_mod.MuseHostWeights;
const Hint8HostMatrix = config_mod.Hint8HostMatrix;
const AffineG64HostMatrix = config_mod.AffineG64HostMatrix;
const MuseRfrtFile = rfrt_io.MuseRfrtFile;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;
const HINT8_SEED = config_mod.HINT8_SEED;

const SLICE_ALIGN_BYTES: usize = 256;

pub const BufferOwnership = enum {
    separate,
    shared_weight_buf,
};

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn allocSharedCopy(device: *Device, bytes: []const u8) MetalError!Buffer {
    var buf = try device.allocShared(bytes.len);
    errdefer buf.deinit();
    const dst = try buf.asBytesMut();
    @memcpy(dst[0..bytes.len], bytes);
    return buf;
}

fn preadAll(fd: std.posix.fd_t, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), dst.len - done);
        const rc = std.c.pread(fd, dst[done..].ptr, want, @intCast(offset + done));
        if (rc <= 0) return error.TruncatedFile;
        done += @intCast(rc);
    }
}

/// Device-resident Affine-U8 Group-64 lookup table for `embed_tokens`.
pub const MetalAffineG64Weight = struct {
    rows: usize,
    cols: usize,
    weight: Buffer, // [rows, cols] u8
    scales: Buffer, // [rows, cols/64] bf16
    biases: Buffer, // [rows, cols/64] bf16
    weight_offset: u64 = 0,
    scales_offset: u64 = 0,
    biases_offset: u64 = 0,
    weight_bytes: u64 = 0,
    scales_bytes: u64 = 0,
    biases_bytes: u64 = 0,
    ownership: BufferOwnership = .separate,

    pub fn deinit(self: *MetalAffineG64Weight) void {
        switch (self.ownership) {
            .separate => {
                self.biases.deinit();
                self.scales.deinit();
                self.weight.deinit();
            },
            .shared_weight_buf => self.weight.deinit(),
        }
    }

    pub fn gpuBytes(self: *const MetalAffineG64Weight) u64 {
        return switch (self.ownership) {
            .separate => self.weight.logical_bytes + self.scales.logical_bytes + self.biases.logical_bytes,
            .shared_weight_buf => self.weight_bytes + self.scales_bytes + self.biases_bytes,
        };
    }

    pub fn weightsSlice(self: *const MetalAffineG64Weight) BufferSlice {
        return BufferSlice.at(&self.weight, self.weight_offset);
    }

    pub fn scalesSlice(self: *const MetalAffineG64Weight) BufferSlice {
        return BufferSlice.at(&self.scales, self.scales_offset);
    }

    pub fn biasesSlice(self: *const MetalAffineG64Weight) BufferSlice {
        return BufferSlice.at(&self.biases, self.biases_offset);
    }

    pub fn uploadFromHost(device: *Device, mat: *const AffineG64HostMatrix) MetalError!MetalAffineG64Weight {
        var w = try allocSharedCopy(device, mat.weight);
        errdefer w.deinit();
        var s = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.scales));
        errdefer s.deinit();
        const b = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.biases));
        return .{ .rows = mat.rows, .cols = mat.cols, .weight = w, .scales = s, .biases = b };
    }

    pub fn loadFromRfrt(device: *Device, rfrt: *MuseRfrtFile, base_name: []const u8, rows: usize, cols: usize) !MetalAffineG64Weight {
        const groups = cols / config_mod.AFFINE_GROUP_SIZE;
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        const we = try rfrt.require(std.fmt.bufPrint(&b0, "{s}.weight", .{base_name}) catch return error.CorruptTensorTable);
        const se = try rfrt.require(std.fmt.bufPrint(&b1, "{s}.scales", .{base_name}) catch return error.CorruptTensorTable);
        const be = try rfrt.require(std.fmt.bufPrint(&b2, "{s}.biases", .{base_name}) catch return error.CorruptTensorTable);
        if (we.byte_len != rows * cols or se.byte_len != rows * groups * 2 or be.byte_len != rows * groups * 2) {
            return error.TensorShapeMismatch;
        }
        var w = try device.allocShared(@intCast(we.byte_len));
        errdefer w.deinit();
        try rfrt.readEntryInto(we, try w.asBytesMut());

        var s = try device.allocShared(@intCast(se.byte_len));
        errdefer s.deinit();
        try rfrt.readEntryInto(se, try s.asBytesMut());

        var b = try device.allocShared(@intCast(be.byte_len));
        errdefer b.deinit();
        try rfrt.readEntryInto(be, try b.asBytesMut());

        return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .biases = b };
    }
};

/// Contiguous stacked HINT8-PC weight bank holding 1..4 projections sharing input dim `K`.
pub const StackedHint8Bank = struct {
    weights: Buffer,
    scales: Buffer,
    num_slices: usize,
    cols: usize,
    seed: u32 = HINT8_SEED,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 },

    pub fn deinit(self: *StackedHint8Bank) void {
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn gpuBytes(self: *const StackedHint8Bank) u64 {
        return self.weights.logical_bytes + self.scales.logical_bytes;
    }

    pub fn weightsSlice(self: *const StackedHint8Bank) BufferSlice {
        return BufferSlice.whole(&self.weights);
    }

    pub fn scalesSlice(self: *const StackedHint8Bank) BufferSlice {
        return BufferSlice.whole(&self.scales);
    }

    pub fn sliceWeightSlice(self: *const StackedHint8Bank, idx: usize) BufferSlice {
        return BufferSlice.at(&self.weights, self.weight_offsets[idx]);
    }

    pub fn sliceScaleSlice(self: *const StackedHint8Bank, idx: usize) BufferSlice {
        return BufferSlice.at(&self.scales, self.scale_offsets[idx]);
    }

    pub fn uploadFromHost(device: *Device, srcs: []const *const Hint8HostMatrix) MetalError!StackedHint8Bank {
        std.debug.assert(srcs.len > 0 and srcs.len <= 4);
        const cols = srcs[0].cols;
        const seed = srcs[0].seed;

        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        for (srcs, 0..) |src, i| {
            std.debug.assert(src.cols == cols);
            slice_rows[i] = src.rows;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += src.rows * cols;

            const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = s_off + src.rows * @sizeOf(f32);
        }

        var w_buf = try device.allocShared(total_w_bytes);
        errdefer w_buf.deinit();
        var s_buf = try device.allocShared(total_s_bytes);
        errdefer s_buf.deinit();

        const w_dst = try w_buf.asBytesMut();
        const s_dst = try s_buf.asBytesMut();
        @memset(s_dst, 0);
        for (srcs, 0..) |src, i| {
            const w_off: usize = @intCast(weight_offsets[i]);
            const s_off: usize = @intCast(scale_offsets[i]);
            const w_src = std.mem.sliceAsBytes(src.weight);
            const s_src = std.mem.sliceAsBytes(src.scales);
            @memcpy(w_dst[w_off .. w_off + w_src.len], w_src);
            @memcpy(s_dst[s_off .. s_off + s_src.len], s_src);
        }

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .num_slices = srcs.len,
            .cols = cols,
            .seed = seed,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }

    pub fn loadFromRfrt(
        device: *Device,
        rfrt: *MuseRfrtFile,
        base_names: []const []const u8,
        rows_list: []const usize,
        cols: usize,
    ) !StackedHint8Bank {
        std.debug.assert(base_names.len > 0 and base_names.len <= 4 and base_names.len == rows_list.len);
        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };
        var w_entries: [4]*const rfrt_io.MuseTensorEntry = undefined;
        var s_entries: [4]*const rfrt_io.MuseTensorEntry = undefined;

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        var nb: [128]u8 = undefined;
        for (base_names, 0..) |bn, i| {
            const r = rows_list[i];
            const we = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.weight", .{bn}) catch return error.CorruptTensorTable);
            const se = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.scales", .{bn}) catch return error.CorruptTensorTable);
            if (we.dtype != .i8 or se.dtype != .f32) return error.TensorDTypeMismatch;
            if (we.byte_len != r * cols or se.byte_len != r * @sizeOf(f32)) return error.TensorShapeMismatch;
            w_entries[i] = we;
            s_entries[i] = se;

            slice_rows[i] = r;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += r * cols;

            const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = s_off + r * @sizeOf(f32);
        }

        var w_buf = try device.allocShared(total_w_bytes);
        errdefer w_buf.deinit();
        var s_buf = try device.allocShared(total_s_bytes);
        errdefer s_buf.deinit();

        const w_dst = try w_buf.asBytesMut();
        const s_dst = try s_buf.asBytesMut();
        @memset(s_dst, 0);
        for (0..base_names.len) |i| {
            const w_off: usize = @intCast(weight_offsets[i]);
            const s_off: usize = @intCast(scale_offsets[i]);
            try rfrt.readEntryInto(w_entries[i], w_dst[w_off .. w_off + @as(usize, @intCast(w_entries[i].byte_len))]);
            try rfrt.readEntryInto(s_entries[i], s_dst[s_off .. s_off + @as(usize, @intCast(s_entries[i].byte_len))]);
        }

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .num_slices = base_names.len,
            .cols = cols,
            .seed = HINT8_SEED,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }
};

/// Single device-resident HINT8-PC matrix.
pub const MetalHint8Weight = struct {
    rows: usize,
    cols: usize,
    weight: Buffer, // [rows, cols] i8
    scales: Buffer, // [rows] f32
    seed: u32 = HINT8_SEED,
    weight_offset: u64 = 0,
    scales_offset: u64 = 0,
    weight_bytes: u64 = 0,
    scales_bytes: u64 = 0,
    ownership: BufferOwnership = .separate,

    pub fn deinit(self: *MetalHint8Weight) void {
        switch (self.ownership) {
            .separate => {
                self.scales.deinit();
                self.weight.deinit();
            },
            .shared_weight_buf => self.weight.deinit(),
        }
    }

    pub fn gpuBytes(self: *const MetalHint8Weight) u64 {
        return switch (self.ownership) {
            .separate => self.weight.logical_bytes + self.scales.logical_bytes,
            .shared_weight_buf => self.weight_bytes + self.scales_bytes,
        };
    }

    pub fn weightsSlice(self: *const MetalHint8Weight) BufferSlice {
        return BufferSlice.at(&self.weight, self.weight_offset);
    }

    pub fn scalesSlice(self: *const MetalHint8Weight) BufferSlice {
        return BufferSlice.at(&self.scales, self.scales_offset);
    }

    /// Zero-VRAM-duplication non-owning view for sharing `lm_head` with `DFlash2MetalSession`.
    pub fn asLinearWeightView(self: *const MetalHint8Weight) qwen38.gdn_metal.MetalLinearWeight {
        return .{
            .i8 = .{
                .weights = self.weight,
                .scales = self.scales,
                .rows = self.rows,
                .cols = self.cols,
                .scheme = .per_row,
                .group_size = self.cols,
                .num_groups_per_row = 1,
                .weights_offset = self.weight_offset,
                .scales_offset = self.scales_offset,
                .owns_buffers = false,
                .is_hint8 = true,
                .hint8_seed = self.seed,
            },
        };
    }

    pub fn uploadFromHost(device: *Device, mat: *const Hint8HostMatrix) MetalError!MetalHint8Weight {
        var w = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.weight));
        errdefer w.deinit();
        const s = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.scales));
        return .{ .rows = mat.rows, .cols = mat.cols, .weight = w, .scales = s, .seed = mat.seed };
    }

    pub fn loadFromRfrt(device: *Device, rfrt: *MuseRfrtFile, base_name: []const u8, rows: usize, cols: usize) !MetalHint8Weight {
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        const we = try rfrt.require(std.fmt.bufPrint(&b0, "{s}.weight", .{base_name}) catch return error.CorruptTensorTable);
        const se = try rfrt.require(std.fmt.bufPrint(&b1, "{s}.scales", .{base_name}) catch return error.CorruptTensorTable);
        if (we.dtype != .i8 or se.dtype != .f32) return error.TensorDTypeMismatch;
        if (we.byte_len != rows * cols or se.byte_len != rows * @sizeOf(f32)) return error.TensorShapeMismatch;

        var w = try device.allocShared(@intCast(we.byte_len));
        errdefer w.deinit();
        try rfrt.readEntryInto(we, try w.asBytesMut());

        var s = try device.allocShared(@intCast(se.byte_len));
        errdefer s.deinit();
        try rfrt.readEntryInto(se, try s.asBytesMut());

        return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .seed = HINT8_SEED };
    }
};

fn loadF32Buf(device: *Device, rfrt: *MuseRfrtFile, name: []const u8, expected_elems: usize) !Buffer {
    const e = try rfrt.require(name);
    if (e.dtype != .f32) return error.TensorDTypeMismatch;
    if (e.byte_len != expected_elems * @sizeOf(f32)) return error.TensorShapeMismatch;
    var buf = try device.allocShared(@intCast(e.byte_len));
    errdefer buf.deinit();
    try rfrt.readEntryInto(e, try buf.asBytesMut());
    return buf;
}

fn loadF16Buf(device: *Device, rfrt: *MuseRfrtFile, name: []const u8, expected_elems: usize) !Buffer {
    const e = try rfrt.require(name);
    if (e.dtype != .f16) return error.TensorDTypeMismatch;
    if (e.byte_len != expected_elems * @sizeOf(f16)) return error.TensorShapeMismatch;
    var buf = try device.allocShared(@intCast(e.byte_len));
    errdefer buf.deinit();
    try rfrt.readEntryInto(e, try buf.asBytesMut());
    return buf;
}

pub const MuseLayerMetalWeights = struct {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    pre_feedforward_layernorm: Buffer,
    post_feedforward_layernorm: Buffer,
    qkvg_bank: StackedHint8Bank, // [q_proj, k_proj, v_proj, gate_proj]
    o_proj: MetalHint8Weight,
    mlp_gate_up_bank: StackedHint8Bank, // [mlp.gate_proj, mlp.up_proj]
    mlp_down_proj: MetalHint8Weight,

    pub fn deinit(self: *MuseLayerMetalWeights) void {
        self.mlp_down_proj.deinit();
        self.mlp_gate_up_bank.deinit();
        self.o_proj.deinit();
        self.qkvg_bank.deinit();
        self.post_feedforward_layernorm.deinit();
        self.pre_feedforward_layernorm.deinit();
        self.post_attention_layernorm.deinit();
        self.input_layernorm.deinit();
    }

    pub fn gpuBytes(self: *const MuseLayerMetalWeights) u64 {
        return self.input_layernorm.logical_bytes +
            self.post_attention_layernorm.logical_bytes +
            self.pre_feedforward_layernorm.logical_bytes +
            self.post_feedforward_layernorm.logical_bytes +
            self.qkvg_bank.gpuBytes() +
            self.o_proj.gpuBytes() +
            self.mlp_gate_up_bank.gpuBytes() +
            self.mlp_down_proj.gpuBytes();
    }
};

pub const MuseVisionLayerMetalWeights = struct {
    norm1_w: Buffer,
    norm1_b: Buffer,
    norm2_w: Buffer,
    norm2_b: Buffer,
    qkv_bank: StackedHint8Bank, // [q_proj, k_proj, v_proj]
    q_bias: Buffer,
    k_bias: Buffer,
    v_bias: Buffer,
    o_proj: MetalHint8Weight,
    o_bias: Buffer,
    fc1: MetalHint8Weight,
    fc1_bias: Buffer,
    fc2: MetalHint8Weight,
    fc2_bias: Buffer,

    pub fn deinit(self: *MuseVisionLayerMetalWeights) void {
        self.fc2_bias.deinit();
        self.fc2.deinit();
        self.fc1_bias.deinit();
        self.fc1.deinit();
        self.o_bias.deinit();
        self.o_proj.deinit();
        self.v_bias.deinit();
        self.k_bias.deinit();
        self.q_bias.deinit();
        self.qkv_bank.deinit();
        self.norm2_b.deinit();
        self.norm2_w.deinit();
        self.norm1_b.deinit();
        self.norm1_w.deinit();
    }

    pub fn gpuBytes(self: *const MuseVisionLayerMetalWeights) u64 {
        return self.norm1_w.logical_bytes + self.norm1_b.logical_bytes +
            self.norm2_w.logical_bytes + self.norm2_b.logical_bytes +
            self.qkv_bank.gpuBytes() +
            self.q_bias.logical_bytes + self.k_bias.logical_bytes + self.v_bias.logical_bytes +
            self.o_proj.gpuBytes() + self.o_bias.logical_bytes +
            self.fc1.gpuBytes() + self.fc1_bias.logical_bytes +
            self.fc2.gpuBytes() + self.fc2_bias.logical_bytes;
    }
};

pub const MuseVisionMetalWeights = struct {
    patch_embedding: Buffer, // f16 [dv, patch_in]
    position_embedding_table: Buffer, // f16 [max_pos, dv]
    ln_pre_w: Buffer,
    ln_pre_b: Buffer,
    ln_post_w: Buffer,
    ln_post_b: Buffer,
    layers: []MuseVisionLayerMetalWeights,
    adapter_fc1: MetalHint8Weight,
    adapter_fc2: MetalHint8Weight,
    vision_projection: MetalHint8Weight,

    pub fn deinit(self: *MuseVisionMetalWeights, allocator: std.mem.Allocator) void {
        self.vision_projection.deinit();
        self.adapter_fc2.deinit();
        self.adapter_fc1.deinit();
        for (self.layers) |*l| l.deinit();
        allocator.free(self.layers);
        self.ln_post_b.deinit();
        self.ln_post_w.deinit();
        self.ln_pre_b.deinit();
        self.ln_pre_w.deinit();
        self.position_embedding_table.deinit();
        self.patch_embedding.deinit();
    }

    pub fn gpuBytes(self: *const MuseVisionMetalWeights) u64 {
        var total: u64 = self.patch_embedding.logical_bytes +
            self.position_embedding_table.logical_bytes +
            self.ln_pre_w.logical_bytes + self.ln_pre_b.logical_bytes +
            self.ln_post_w.logical_bytes + self.ln_post_b.logical_bytes +
            self.adapter_fc1.gpuBytes() + self.adapter_fc2.gpuBytes() + self.vision_projection.gpuBytes();
        for (self.layers) |*l| total += l.gpuBytes();
        return total;
    }
};

pub const MuseMetalWeights = struct {
    allocator: std.mem.Allocator,
    config: MuseConfig,
    embed_tokens: MetalAffineG64Weight,
    final_norm: Buffer,
    lm_head: MetalHint8Weight,
    layers: []MuseLayerMetalWeights,
    vision: ?MuseVisionMetalWeights = null,
    dflash2: ?qwen38.dflash2.DFlash2MetalWeights = null,
    zone0_mmap: ?[]align(std.heap.page_size_min) u8 = null,

    pub fn deinit(self: *MuseMetalWeights) void {
        if (self.dflash2) |*df| df.deinit();
        if (self.vision) |*v| v.deinit(self.allocator);
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.lm_head.deinit();
        self.final_norm.deinit();
        self.embed_tokens.deinit();
        self.config.deinit();
        if (self.zone0_mmap) |zm| {
            std.posix.munmap(zm);
            self.zone0_mmap = null;
        }
    }

    pub fn gpuBytes(self: *const MuseMetalWeights) u64 {
        var total: u64 = self.embed_tokens.gpuBytes() + self.final_norm.logical_bytes + self.lm_head.gpuBytes();
        for (self.layers) |*l| total += l.gpuBytes();
        if (self.vision) |*v| total += v.gpuBytes();
        if (self.dflash2) |*df| total += df.gpuByteLen();
        return total;
    }

    pub fn uploadFromHost(allocator: std.mem.Allocator, device: *Device, host: *const MuseHostWeights) !MuseMetalWeights {
        var cfg = try host.config.clone(allocator);
        errdefer cfg.deinit();

        var embed = try MetalAffineG64Weight.uploadFromHost(device, &host.embed_tokens);
        errdefer embed.deinit();
        var final_norm = try allocSharedCopy(device, std.mem.sliceAsBytes(host.final_norm));
        errdefer final_norm.deinit();
        var lm_head = try MetalHint8Weight.uploadFromHost(device, &host.lm_head);
        errdefer lm_head.deinit();

        const layers = try allocator.alloc(MuseLayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit();
            allocator.free(layers);
        }

        for (host.layers, 0..) |*hl, li| {
            var in_ln = try allocSharedCopy(device, std.mem.sliceAsBytes(hl.input_layernorm));
            errdefer in_ln.deinit();
            var post_attn_ln = try allocSharedCopy(device, std.mem.sliceAsBytes(hl.post_attention_layernorm));
            errdefer post_attn_ln.deinit();
            var pre_ffn_ln = try allocSharedCopy(device, std.mem.sliceAsBytes(hl.pre_feedforward_layernorm));
            errdefer pre_ffn_ln.deinit();
            var post_ffn_ln = try allocSharedCopy(device, std.mem.sliceAsBytes(hl.post_feedforward_layernorm));
            errdefer post_ffn_ln.deinit();

            var qkvg = try StackedHint8Bank.uploadFromHost(device, &.{ &hl.q_proj, &hl.k_proj, &hl.v_proj, &hl.gate_proj });
            errdefer qkvg.deinit();
            var op = try MetalHint8Weight.uploadFromHost(device, &hl.o_proj);
            errdefer op.deinit();
            var mgu = try StackedHint8Bank.uploadFromHost(device, &.{ &hl.mlp_gate_proj, &hl.mlp_up_proj });
            errdefer mgu.deinit();
            var mdp = try MetalHint8Weight.uploadFromHost(device, &hl.mlp_down_proj);
            errdefer mdp.deinit();

            layers[li] = .{
                .input_layernorm = in_ln,
                .post_attention_layernorm = post_attn_ln,
                .pre_feedforward_layernorm = pre_ffn_ln,
                .post_feedforward_layernorm = post_ffn_ln,
                .qkvg_bank = qkvg,
                .o_proj = op,
                .mlp_gate_up_bank = mgu,
                .mlp_down_proj = mdp,
            };
            built += 1;
        }

        var vision_opt: ?MuseVisionMetalWeights = null;
        errdefer if (vision_opt) |*v| v.deinit(allocator);
        if (host.vision) |*hv| {
            var pe = try allocSharedCopy(device, std.mem.sliceAsBytes(hv.patch_embedding));
            errdefer pe.deinit();
            var pos = try allocSharedCopy(device, std.mem.sliceAsBytes(hv.position_embedding_table));
            errdefer pos.deinit();
            var lpre_w = try allocSharedCopy(device, std.mem.sliceAsBytes(hv.ln_pre_w));
            errdefer lpre_w.deinit();
            var lpre_b = try allocSharedCopy(device, std.mem.sliceAsBytes(hv.ln_pre_b));
            errdefer lpre_b.deinit();
            var lpost_w = try allocSharedCopy(device, std.mem.sliceAsBytes(hv.ln_post_w));
            errdefer lpost_w.deinit();
            var lpost_b = try allocSharedCopy(device, std.mem.sliceAsBytes(hv.ln_post_b));
            errdefer lpost_b.deinit();

            const vlayers = try allocator.alloc(MuseVisionLayerMetalWeights, hv.layers.len);
            var vbuilt: usize = 0;
            errdefer {
                for (vlayers[0..vbuilt]) |*vl| vl.deinit();
                allocator.free(vlayers);
            }
            for (hv.layers, 0..) |*hvl, vli| {
                var n1w = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.norm1_w));
                errdefer n1w.deinit();
                var n1b = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.norm1_b));
                errdefer n1b.deinit();
                var n2w = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.norm2_w));
                errdefer n2w.deinit();
                var n2b = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.norm2_b));
                errdefer n2b.deinit();
                var qkv = try StackedHint8Bank.uploadFromHost(device, &.{ &hvl.q_proj, &hvl.k_proj, &hvl.v_proj });
                errdefer qkv.deinit();
                var vqb = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.q_bias));
                errdefer vqb.deinit();
                var vkb = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.k_bias));
                errdefer vkb.deinit();
                var vvb = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.v_bias));
                errdefer vvb.deinit();
                var vo = try MetalHint8Weight.uploadFromHost(device, &hvl.o_proj);
                errdefer vo.deinit();
                var vob = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.o_bias));
                errdefer vob.deinit();
                var fc1 = try MetalHint8Weight.uploadFromHost(device, &hvl.fc1);
                errdefer fc1.deinit();
                var fc1b = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.fc1_bias));
                errdefer fc1b.deinit();
                var fc2 = try MetalHint8Weight.uploadFromHost(device, &hvl.fc2);
                errdefer fc2.deinit();
                var fc2b = try allocSharedCopy(device, std.mem.sliceAsBytes(hvl.fc2_bias));
                errdefer fc2b.deinit();

                vlayers[vli] = .{
                    .norm1_w = n1w,
                    .norm1_b = n1b,
                    .norm2_w = n2w,
                    .norm2_b = n2b,
                    .qkv_bank = qkv,
                    .q_bias = vqb,
                    .k_bias = vkb,
                    .v_bias = vvb,
                    .o_proj = vo,
                    .o_bias = vob,
                    .fc1 = fc1,
                    .fc1_bias = fc1b,
                    .fc2 = fc2,
                    .fc2_bias = fc2b,
                };
                vbuilt += 1;
            }
            var afc1 = try MetalHint8Weight.uploadFromHost(device, &hv.adapter_fc1);
            errdefer afc1.deinit();
            var afc2 = try MetalHint8Weight.uploadFromHost(device, &hv.adapter_fc2);
            errdefer afc2.deinit();
            const vproj = try MetalHint8Weight.uploadFromHost(device, &hv.vision_projection);

            vision_opt = .{
                .patch_embedding = pe,
                .position_embedding_table = pos,
                .ln_pre_w = lpre_w,
                .ln_pre_b = lpre_b,
                .ln_post_w = lpost_w,
                .ln_post_b = lpost_b,
                .layers = vlayers,
                .adapter_fc1 = afc1,
                .adapter_fc2 = afc2,
                .vision_projection = vproj,
            };
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .vision = vision_opt,
            .dflash2 = null,
        };
    }

    pub fn loadFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        rfrt: *MuseRfrtFile,
        load_vision: bool,
        load_dflash2: bool,
    ) !MuseMetalWeights {
        var cfg = try rfrt.header.config.clone(allocator);
        errdefer cfg.deinit();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        // Zero-copy mmap Zone 0 for warm startup (~3-5x faster!): non-stacked weights bind tight
        // page-aligned `allocSharedNoCopy` sub-buffers directly into `zone0_mmap` while stacked banks
        // stream from `zone0_mmap` (or `pread` fallback when mmap is unavailable).
        var zone0_mmap: ?[]align(std.heap.page_size_min) u8 = null;
        errdefer if (zone0_mmap) |zm| std.posix.munmap(zm);
        var zone0_base: u64 = 0;

        {
            var z0_min: u64 = std.math.maxInt(u64);
            var z0_max: u64 = 0;
            for (rfrt.entries) |*e| {
                if (e.byte_len == 0) continue;
                z0_min = @min(z0_min, e.data_offset);
                z0_max = @max(z0_max, e.data_offset + e.byte_len);
            }
            if (z0_min < z0_max) {
                const page_size: u64 = std.heap.pageSize();
                const aligned_base: u64 = z0_min & ~(page_size - 1);
                const raw_span: u64 = z0_max - aligned_base;
                const map_len_u64: u64 = std.mem.alignForward(u64, raw_span, page_size);
                if (map_len_u64 > 0) {
                    const map_len: usize = @intCast(map_len_u64);
                    if (std.posix.mmap(
                        null,
                        map_len,
                        .{ .READ = true, .WRITE = true },
                        .{ .TYPE = .PRIVATE },
                        rfrt.file.handle,
                        @intCast(aligned_base),
                    )) |raw_map| {
                        zone0_mmap = raw_map;
                        zone0_base = aligned_base;
                    } else |_| {}
                }
            }
        }

        const ReadJob = struct {
            file_offset: u64,
            dst_ptr: [*]u8,
            byte_len: usize,
        };
        var jobs: std.ArrayList(ReadJob) = .empty;
        defer jobs.deinit(allocator);

        const Loader = struct {
            alloc: std.mem.Allocator,
            dev: *Device,
            file: *const MuseRfrtFile,
            jobs: *std.ArrayList(ReadJob),
            zone0_mmap: ?[]align(std.heap.page_size_min) u8 = null,
            zone0_base: u64 = 0,

            const SubBuf = struct {
                buf: Buffer,
                base_file_offset: u64,
            };

            fn allocZone0SubBuf(self: *const @This(), min_off: u64, max_end: u64) ?SubBuf {
                const zm = self.zone0_mmap orelse return null;
                if (min_off < self.zone0_base or max_end <= min_off) return null;
                const rel_start = min_off - self.zone0_base;
                const rel_end = max_end - self.zone0_base;
                if (rel_end > zm.len) return null;
                const page_size: u64 = std.heap.pageSize();
                const aligned_rel_start = rel_start & ~(page_size - 1);
                const aligned_rel_end = std.mem.alignForward(u64, rel_end, page_size);
                if (aligned_rel_end > zm.len) return null;
                const sub_len = aligned_rel_end - aligned_rel_start;
                if (sub_len == 0 or sub_len > self.dev.info.max_buffer_length) return null;
                const sub_ptr = zm.ptr + @as(usize, @intCast(aligned_rel_start));
                const buf = self.dev.allocSharedNoCopy(@constCast(sub_ptr), @intCast(sub_len)) catch return null;
                return .{
                    .buf = buf,
                    .base_file_offset = self.zone0_base + aligned_rel_start,
                };
            }

            fn queueBuf(self: *@This(), name: []const u8, expected_dtype: rfrt_io.MuseDType, expected_bytes: usize) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != expected_dtype) return error.TensorDTypeMismatch;
                if (e.byte_len != expected_bytes) return error.TensorShapeMismatch;
                var buf = try self.dev.allocSharedLongLived(@intCast(e.byte_len));
                errdefer buf.deinit();
                const dst = try buf.asBytesMut();
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = dst.ptr,
                    .byte_len = dst.len,
                });
                return buf;
            }

            fn queueF32(self: *@This(), name: []const u8, expected_elems: usize) !Buffer {
                return self.queueBuf(name, .f32, expected_elems * @sizeOf(f32));
            }

            fn queueF16(self: *@This(), name: []const u8, expected_elems: usize) !Buffer {
                return self.queueBuf(name, .f16, expected_elems * @sizeOf(f16));
            }

            fn queueAffine(self: *@This(), base_name: []const u8, rows: usize, cols: usize) !MetalAffineG64Weight {
                const groups = cols / config_mod.AFFINE_GROUP_SIZE;
                var b0: [128]u8 = undefined;
                var b1: [128]u8 = undefined;
                var b2: [128]u8 = undefined;
                const we = try self.file.require(std.fmt.bufPrint(&b0, "{s}.weight", .{base_name}) catch return error.CorruptTensorTable);
                const se = try self.file.require(std.fmt.bufPrint(&b1, "{s}.scales", .{base_name}) catch return error.CorruptTensorTable);
                const be = try self.file.require(std.fmt.bufPrint(&b2, "{s}.biases", .{base_name}) catch return error.CorruptTensorTable);
                if (we.byte_len != rows * cols or se.byte_len != rows * groups * 2 or be.byte_len != rows * groups * 2) {
                    return error.TensorShapeMismatch;
                }
                const min_off = @min(we.data_offset, @min(se.data_offset, be.data_offset));
                const max_end = @max(we.data_offset + we.byte_len, @max(se.data_offset + se.byte_len, be.data_offset + be.byte_len));
                if (self.allocZone0SubBuf(min_off, max_end)) |sb| {
                    return .{
                        .rows = rows,
                        .cols = cols,
                        .weight = sb.buf,
                        .scales = sb.buf,
                        .biases = sb.buf,
                        .weight_offset = we.data_offset - sb.base_file_offset,
                        .scales_offset = se.data_offset - sb.base_file_offset,
                        .biases_offset = be.data_offset - sb.base_file_offset,
                        .weight_bytes = we.byte_len,
                        .scales_bytes = se.byte_len,
                        .biases_bytes = be.byte_len,
                        .ownership = .shared_weight_buf,
                    };
                }
                var w = try self.dev.allocSharedLongLived(@intCast(we.byte_len));
                errdefer w.deinit();
                try self.jobs.append(self.alloc, .{ .file_offset = we.data_offset, .dst_ptr = (try w.asBytesMut()).ptr, .byte_len = @intCast(we.byte_len) });
                var s = try self.dev.allocSharedLongLived(@intCast(se.byte_len));
                errdefer s.deinit();
                try self.jobs.append(self.alloc, .{ .file_offset = se.data_offset, .dst_ptr = (try s.asBytesMut()).ptr, .byte_len = @intCast(se.byte_len) });
                var b = try self.dev.allocSharedLongLived(@intCast(be.byte_len));
                errdefer b.deinit();
                try self.jobs.append(self.alloc, .{ .file_offset = be.data_offset, .dst_ptr = (try b.asBytesMut()).ptr, .byte_len = @intCast(be.byte_len) });
                return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .biases = b };
            }

            fn queueHint8(self: *@This(), base_name: []const u8, rows: usize, cols: usize) !MetalHint8Weight {
                var b0: [128]u8 = undefined;
                var b1: [128]u8 = undefined;
                const we = try self.file.require(std.fmt.bufPrint(&b0, "{s}.weight", .{base_name}) catch return error.CorruptTensorTable);
                const se = try self.file.require(std.fmt.bufPrint(&b1, "{s}.scales", .{base_name}) catch return error.CorruptTensorTable);
                if (we.dtype != .i8 or se.dtype != .f32) return error.TensorDTypeMismatch;
                if (we.byte_len != rows * cols or se.byte_len != rows * @sizeOf(f32)) return error.TensorShapeMismatch;
                const min_off = @min(we.data_offset, se.data_offset);
                const max_end = @max(we.data_offset + we.byte_len, se.data_offset + se.byte_len);
                if (self.allocZone0SubBuf(min_off, max_end)) |sb| {
                    return .{
                        .rows = rows,
                        .cols = cols,
                        .weight = sb.buf,
                        .scales = sb.buf,
                        .seed = HINT8_SEED,
                        .weight_offset = we.data_offset - sb.base_file_offset,
                        .scales_offset = se.data_offset - sb.base_file_offset,
                        .weight_bytes = we.byte_len,
                        .scales_bytes = se.byte_len,
                        .ownership = .shared_weight_buf,
                    };
                }
                var w = try self.dev.allocSharedLongLived(@intCast(we.byte_len));
                errdefer w.deinit();
                try self.jobs.append(self.alloc, .{ .file_offset = we.data_offset, .dst_ptr = (try w.asBytesMut()).ptr, .byte_len = @intCast(we.byte_len) });
                var s = try self.dev.allocSharedLongLived(@intCast(se.byte_len));
                errdefer s.deinit();
                try self.jobs.append(self.alloc, .{ .file_offset = se.data_offset, .dst_ptr = (try s.asBytesMut()).ptr, .byte_len = @intCast(se.byte_len) });
                return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .seed = HINT8_SEED };
            }

            fn queueStackedHint8(self: *@This(), base_names: []const []const u8, rows_list: []const usize, cols: usize) !StackedHint8Bank {
                std.debug.assert(base_names.len > 0 and base_names.len <= 4 and base_names.len == rows_list.len);
                var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
                var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
                var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
                var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };
                var w_entries: [4]*const rfrt_io.MuseTensorEntry = undefined;
                var s_entries: [4]*const rfrt_io.MuseTensorEntry = undefined;

                var total_w_bytes: usize = 0;
                var total_s_bytes: usize = 0;
                var nb: [128]u8 = undefined;
                for (base_names, 0..) |bn, i| {
                    const r = rows_list[i];
                    const we = try self.file.require(std.fmt.bufPrint(&nb, "{s}.weight", .{bn}) catch return error.CorruptTensorTable);
                    const se = try self.file.require(std.fmt.bufPrint(&nb, "{s}.scales", .{bn}) catch return error.CorruptTensorTable);
                    if (we.dtype != .i8 or se.dtype != .f32) return error.TensorDTypeMismatch;
                    if (we.byte_len != r * cols or se.byte_len != r * @sizeOf(f32)) return error.TensorShapeMismatch;
                    w_entries[i] = we;
                    s_entries[i] = se;

                    slice_rows[i] = r;
                    weight_offsets[i] = @intCast(total_w_bytes);
                    total_w_bytes += r * cols;

                    const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
                    scale_offsets[i] = @intCast(s_off);
                    scale_elem_offsets[i] = s_off / @sizeOf(f32);
                    total_s_bytes = s_off + r * @sizeOf(f32);
                }

                var w_buf = try self.dev.allocSharedLongLived(total_w_bytes);
                errdefer w_buf.deinit();
                var s_buf = try self.dev.allocSharedLongLived(total_s_bytes);
                errdefer s_buf.deinit();

                const w_dst = try w_buf.asBytesMut();
                const s_dst = try s_buf.asBytesMut();
                @memset(s_dst, 0);
                for (0..base_names.len) |i| {
                    const w_off: usize = @intCast(weight_offsets[i]);
                    const s_off: usize = @intCast(scale_offsets[i]);
                    try self.jobs.append(self.alloc, .{
                        .file_offset = w_entries[i].data_offset,
                        .dst_ptr = w_dst[w_off..].ptr,
                        .byte_len = @intCast(w_entries[i].byte_len),
                    });
                    try self.jobs.append(self.alloc, .{
                        .file_offset = s_entries[i].data_offset,
                        .dst_ptr = s_dst[s_off..].ptr,
                        .byte_len = @intCast(s_entries[i].byte_len),
                    });
                }

                return .{
                    .weights = w_buf,
                    .scales = s_buf,
                    .num_slices = base_names.len,
                    .cols = cols,
                    .seed = HINT8_SEED,
                    .slice_rows = slice_rows,
                    .weight_offsets = weight_offsets,
                    .scale_offsets = scale_offsets,
                    .scale_elem_offsets = scale_elem_offsets,
                };
            }
        };

        var loader = Loader{
            .alloc = allocator,
            .dev = device,
            .file = rfrt,
            .jobs = &jobs,
            .zone0_mmap = zone0_mmap,
            .zone0_base = zone0_base,
        };

        var embed = try loader.queueAffine("model.language_model.embed_tokens", cfg.vocab_size, d);
        errdefer embed.deinit();
        var final_norm = try loader.queueF32("model.language_model.norm.weight", d);
        errdefer final_norm.deinit();
        var lm_head = try loader.queueHint8("lm_head", cfg.vocab_size, d);
        errdefer lm_head.deinit();

        const layers = try allocator.alloc(MuseLayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit();
            allocator.free(layers);
        }

        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        var b3: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var in_ln = try loader.queueF32(std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, d);
            errdefer in_ln.deinit();
            var post_attn_ln = try loader.queueF32(std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, d);
            errdefer post_attn_ln.deinit();
            var pre_ffn_ln = try loader.queueF32(std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}) catch unreachable, d);
            errdefer pre_ffn_ln.deinit();
            var post_ffn_ln = try loader.queueF32(std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}) catch unreachable, d);
            errdefer post_ffn_ln.deinit();

            const nq = std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.self_attn.q_proj", .{li}) catch unreachable;
            const nk = std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.self_attn.k_proj", .{li}) catch unreachable;
            const nv = std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.self_attn.v_proj", .{li}) catch unreachable;
            const ng = std.fmt.bufPrint(&b3, "model.language_model.layers.{d}.self_attn.gate_proj", .{li}) catch unreachable;
            var qkvg = try loader.queueStackedHint8(&.{ nq, nk, nv, ng }, &.{ q_dim, kv_dim, kv_dim, q_dim }, d);
            errdefer qkvg.deinit();

            var op = try loader.queueHint8(std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.self_attn.o_proj", .{li}) catch unreachable, d, q_dim);
            errdefer op.deinit();

            const nmg = std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.mlp.gate_proj", .{li}) catch unreachable;
            const nmu = std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.mlp.up_proj", .{li}) catch unreachable;
            var mgu = try loader.queueStackedHint8(&.{ nmg, nmu }, &.{ ff, ff }, d);
            errdefer mgu.deinit();

            var mdp = try loader.queueHint8(std.fmt.bufPrint(&b0, "model.language_model.layers.{d}.mlp.down_proj", .{li}) catch unreachable, d, ff);
            errdefer mdp.deinit();

            layers[li] = .{
                .input_layernorm = in_ln,
                .post_attention_layernorm = post_attn_ln,
                .pre_feedforward_layernorm = pre_ffn_ln,
                .post_feedforward_layernorm = post_ffn_ln,
                .qkvg_bank = qkvg,
                .o_proj = op,
                .mlp_gate_up_bank = mgu,
                .mlp_down_proj = mdp,
            };
            built += 1;
        }

        var vision_opt: ?MuseVisionMetalWeights = null;
        errdefer if (vision_opt) |*v| v.deinit(allocator);
        if (load_vision and rfrt.header.hasVision()) {
            const vc = cfg.vision_config;
            const dv = vc.hidden_size;
            const dff_v = vc.intermediate_size;
            var pe = try loader.queueF16("model.vision_tower.patch_embedder.patch_embedding.weight", dv * vc.patchInputDim());
            errdefer pe.deinit();
            var pos = try loader.queueF16("model.vision_tower.patch_embedder.position_embedding_table.weight", vc.max_position_embeddings * dv);
            errdefer pos.deinit();
            var lpre_w = try loader.queueF32("model.vision_tower.ln_pre.weight", dv);
            errdefer lpre_w.deinit();
            var lpre_b = try loader.queueF32("model.vision_tower.ln_pre.bias", dv);
            errdefer lpre_b.deinit();
            var lpost_w = try loader.queueF32("model.vision_tower.ln_post.weight", dv);
            errdefer lpost_w.deinit();
            var lpost_b = try loader.queueF32("model.vision_tower.ln_post.bias", dv);
            errdefer lpost_b.deinit();

            const vlayers = try allocator.alloc(MuseVisionLayerMetalWeights, vc.num_hidden_layers);
            var vbuilt: usize = 0;
            errdefer {
                for (vlayers[0..vbuilt]) |*vl| vl.deinit();
                allocator.free(vlayers);
            }
            for (0..vc.num_hidden_layers) |vli| {
                var n1w = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.norm1.weight", .{vli}) catch unreachable, dv);
                errdefer n1w.deinit();
                var n1b = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.norm1.bias", .{vli}) catch unreachable, dv);
                errdefer n1b.deinit();
                var n2w = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.norm2.weight", .{vli}) catch unreachable, dv);
                errdefer n2w.deinit();
                var n2b = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.norm2.bias", .{vli}) catch unreachable, dv);
                errdefer n2b.deinit();
                const vnq = std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.attn.q_proj", .{vli}) catch unreachable;
                const vnk = std.fmt.bufPrint(&b1, "model.vision_tower.layers.{d}.attn.k_proj", .{vli}) catch unreachable;
                const vnv = std.fmt.bufPrint(&b2, "model.vision_tower.layers.{d}.attn.v_proj", .{vli}) catch unreachable;
                var vqkv = try loader.queueStackedHint8(&.{ vnq, vnk, vnv }, &.{ dv, dv, dv }, dv);
                errdefer vqkv.deinit();
                var vqb = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{vli}) catch unreachable, dv);
                errdefer vqb.deinit();
                var vkb = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{vli}) catch unreachable, dv);
                errdefer vkb.deinit();
                var vvb = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{vli}) catch unreachable, dv);
                errdefer vvb.deinit();
                var vo = try loader.queueHint8(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.attn.proj", .{vli}) catch unreachable, dv, dv);
                errdefer vo.deinit();
                var vob = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.attn.proj.bias", .{vli}) catch unreachable, dv);
                errdefer vob.deinit();
                var fc1 = try loader.queueHint8(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.mlp.fc1", .{vli}) catch unreachable, dff_v, dv);
                errdefer fc1.deinit();
                var fc1b = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{vli}) catch unreachable, dff_v);
                errdefer fc1b.deinit();
                var fc2 = try loader.queueHint8(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.mlp.fc2", .{vli}) catch unreachable, dv, dff_v);
                errdefer fc2.deinit();
                var fc2b = try loader.queueF32(std.fmt.bufPrint(&b0, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{vli}) catch unreachable, dv);
                errdefer fc2b.deinit();

                vlayers[vli] = .{
                    .norm1_w = n1w,
                    .norm1_b = n1b,
                    .norm2_w = n2w,
                    .norm2_b = n2b,
                    .qkv_bank = vqkv,
                    .q_bias = vqb,
                    .k_bias = vkb,
                    .v_bias = vvb,
                    .o_proj = vo,
                    .o_bias = vob,
                    .fc1 = fc1,
                    .fc1_bias = fc1b,
                    .fc2 = fc2,
                    .fc2_bias = fc2b,
                };
                vbuilt += 1;
            }
            var afc1 = try loader.queueHint8("model.vision_adapter.fc1", vc.projector_hidden_size, vc.out_hidden_size);
            errdefer afc1.deinit();
            var afc2 = try loader.queueHint8("model.vision_adapter.fc2", vc.projector_hidden_size, vc.projector_hidden_size);
            errdefer afc2.deinit();
            const vproj = try loader.queueHint8("model.vision_projection", d, vc.projector_hidden_size);

            vision_opt = .{
                .patch_embedding = pe,
                .position_embedding_table = pos,
                .ln_pre_w = lpre_w,
                .ln_pre_b = lpre_b,
                .ln_post_w = lpost_w,
                .ln_post_b = lpost_b,
                .layers = vlayers,
                .adapter_fc1 = afc1,
                .adapter_fc2 = afc2,
                .vision_projection = vproj,
            };
        }

        // Sort read jobs by ascending file offset for sequential NVMe / buffer-cache streaming,
        // then execute across 8 parallel worker threads overlapped with optional embedded DFlash-2 loading!
        std.mem.sort(ReadJob, jobs.items, {}, struct {
            fn lessThan(_: void, a: ReadJob, b: ReadJob) bool {
                return a.file_offset < b.file_offset;
            }
        }.lessThan);

        const DfResult = anyerror!qwen38.dflash2.DFlash2MetalWeights;
        var df_res: ?DfResult = null;
        const DfLoader = struct {
            fn run(a: std.mem.Allocator, dev: *Device, rf: *MuseRfrtFile, out: *?DfResult) void {
                out.* = qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(a, dev, rf, .shared);
            }
        };
        const want_df = load_dflash2 and rfrt.header.hasDFlash2();
        const t_df = if (want_df) std.Thread.spawn(.{}, DfLoader.run, .{ allocator, device, rfrt, &df_res }) catch null else null;

        var next_job = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const WorkerCtx = struct {
            fd: std.posix.fd_t,
            zone0_mmap: ?[]align(std.heap.page_size_min) u8,
            zone0_base: u64,
            jobs: []const ReadJob,
            next_job: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(ctx: *@This()) void {
                while (true) {
                    const idx = ctx.next_job.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len) break;
                    if (ctx.failed.load(.monotonic)) break;
                    const job = ctx.jobs[idx];
                    if (ctx.zone0_mmap) |zm| {
                        if (job.file_offset >= ctx.zone0_base) {
                            const rel: usize = @intCast(job.file_offset - ctx.zone0_base);
                            if (rel + job.byte_len <= zm.len) {
                                @memcpy(job.dst_ptr[0..job.byte_len], zm[rel .. rel + job.byte_len]);
                                // Drop strictly interior copied pages from zone0_mmap so stacked weights
                                // do not stay double-resident alongside their allocShared Metal copies.
                                const page_sz = std.heap.pageSize();
                                const adv_start = std.mem.alignForward(usize, rel, page_sz);
                                const adv_end = (rel + job.byte_len) & ~(page_sz - 1);
                                if (adv_end > adv_start) {
                                    _ = std.c.madvise(
                                        @ptrCast(@alignCast(zm.ptr + adv_start)),
                                        adv_end - adv_start,
                                        std.c.MADV.DONTNEED,
                                    );
                                }
                                continue;
                            }
                        }
                    }
                    preadAll(ctx.fd, job.file_offset, job.dst_ptr[0..job.byte_len]) catch {
                        ctx.failed.store(true, .monotonic);
                        return;
                    };
                }
            }
        };
        var wctx = WorkerCtx{
            .fd = rfrt.file.handle,
            .zone0_mmap = zone0_mmap,
            .zone0_base = zone0_base,
            .jobs = jobs.items,
            .next_job = &next_job,
            .failed = &failed,
        };
        if (jobs.items.len > 0) {
            const n_threads: usize = @min(@as(usize, 8), jobs.items.len);
            var threads: [8]?std.Thread = @splat(null);
            for (0..n_threads - 1) |ti| {
                threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx}) catch null;
            }
            WorkerCtx.run(&wctx);
            for (0..n_threads - 1) |ti| {
                if (threads[ti]) |t| t.join();
            }
        }
        if (t_df) |t| t.join() else if (want_df) DfLoader.run(allocator, device, rfrt, &df_res);

        if (failed.load(.monotonic)) {
            if (df_res) |r| {
                if (r) |*ok| {
                    var tmp = ok.*;
                    tmp.deinit();
                } else |_| {}
            }
            return error.TruncatedFile;
        }

        var df_opt: ?qwen38.dflash2.DFlash2MetalWeights = null;
        errdefer if (df_opt) |*df| df.deinit();
        if (want_df) {
            df_opt = try df_res.?;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .vision = vision_opt,
            .dflash2 = df_opt,
            .zone0_mmap = zone0_mmap,
        };
    }
};
