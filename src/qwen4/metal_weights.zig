const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const turbonax_hint = @import("turbonax_hint.zig");
const rfrt_io = @import("rfrt_io.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const MetalError = core.MetalError;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4HostWeights = config_mod.Qwen4HostWeights;
const AffineG64HostMatrix = config_mod.AffineG64HostMatrix;
const Hint8HostMatrix = config_mod.Hint8HostMatrix;
const Q4RfrtFile = rfrt_io.Q4RfrtFile;
const Qwen4EngramMmap = rfrt_io.Qwen4EngramMmap;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;
const HINT8_SEED = config_mod.HINT8_SEED;

pub const BufferOwnership = enum {
    separate,
    shared_weight_buf,
};

/// Device-resident Affine-U8 Group-64 lookup table (used ONLY for `embed_tokens` row lookups).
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
};

const SLICE_ALIGN_BYTES: usize = 256;

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

/// Contiguous stacked HINT8 (`I8-H256-B256F`) weight bank holding 1..4 projections sharing
/// the same input dimension `K` (`[qkv; z; b; a]`, `[q; k; v; idx_qk]`, `[sh_gate; sh_up]`, `[ple_k; ple_v]`).
/// ZERO duplicate bytes, ZERO `.rfrt` on-disk change (`pread` reads each tensor directly into its slice offset!).
pub const StackedHint8Bank = struct {
    weights: Buffer,
    scales: Buffer,
    num_slices: usize,
    cols: usize,
    num_blocks: usize,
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
        const num_blocks = cols / HINT8_BLOCK_SIZE;
        const seed = srcs[0].seed;

        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        for (srcs, 0..) |src, i| {
            std.debug.assert(src.num_experts == 1 and src.cols == cols);
            slice_rows[i] = src.rows_per_expert;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += src.rows_per_expert * cols * @sizeOf(i8);

            const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = s_off + src.rows_per_expert * @sizeOf(f32);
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
            .num_blocks = num_blocks,
            .seed = seed,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }
};

/// Canonical device-resident Qwen4 HINT8-B256 weight matrix (dense `num_experts=1` or MoE `num_experts=E`):
/// - `weight`: `[num_experts * rows_per_expert, cols]` signed `i8`
/// - `scales`: `[num_experts, cols / 256, rows_per_expert]` FP32 (per-expert block-major!)
pub const MetalHint8Weight = struct {
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    weight: Buffer,
    scales: Buffer,
    weight_offset: u64 = 0,
    scales_offset: u64 = 0,
    weight_bytes: u64 = 0,
    scales_bytes: u64 = 0,
    ownership: BufferOwnership = .separate,
    seed: u32 = HINT8_SEED,

    pub fn totalRows(self: *const MetalHint8Weight) usize {
        return self.num_experts * self.rows_per_expert;
    }

    pub fn numBlocks(self: *const MetalHint8Weight) usize {
        return self.cols / HINT8_BLOCK_SIZE;
    }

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

    /// Returns a non-owning `qwen38.MetalLinearWeight` view for sharing this HINT8 weight
    /// (e.g. `lm_head`) with `DFlash2MetalSession` with zero VRAM duplication.
    pub fn asLinearWeightView(self: *const MetalHint8Weight) qwen38.gdn_metal.MetalLinearWeight {
        std.debug.assert(self.num_experts == 1);
        return .{
            .i8 = .{
                .weights = self.weight,
                .scales = self.scales,
                .rows = self.rows_per_expert,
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
        return .{
            .num_experts = mat.num_experts,
            .rows_per_expert = mat.rows_per_expert,
            .cols = mat.cols,
            .weight = w,
            .scales = s,
            .seed = mat.seed,
        };
    }

    /// Uploads a dense (`num_experts == 1`) HINT8 matrix padded to `padded_rows` (>= `mat.rows_per_expert`)
    /// so W8A8 NAX `SG_N=64` tiles hit 100% interior fast paths.
    pub fn uploadFromHostPadded(device: *Device, mat: *const Hint8HostMatrix, padded_rows: usize) MetalError!MetalHint8Weight {
        std.debug.assert(mat.num_experts == 1 and padded_rows >= mat.rows_per_expert);
        if (padded_rows == mat.rows_per_expert) return uploadFromHost(device, mat);

        var w = try device.allocShared(padded_rows * mat.cols * @sizeOf(i8));
        errdefer w.deinit();
        const w_dst = try w.asBytesMut();
        const w_src = std.mem.sliceAsBytes(mat.weight);
        @memcpy(w_dst[0..w_src.len], w_src);
        @memset(w_dst[w_src.len..], 0);

        var s = try device.allocShared(padded_rows * @sizeOf(f32));
        errdefer s.deinit();
        const s_bytes = try s.asBytesMut();
        const s_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, s_bytes));
        @memset(s_dst, 0);
        @memcpy(s_dst[0..mat.rows_per_expert], mat.scales[0..mat.rows_per_expert]);

        return .{
            .num_experts = 1,
            .rows_per_expert = padded_rows,
            .cols = mat.cols,
            .weight = w,
            .scales = s,
            .seed = mat.seed,
        };
    }
};

/// Device-resident upstream TurboNAX packed HINT2 / HINT3–HINT6 weight matrix (`b256-plane`):
/// - `weight` : `[num_experts * rows_per_expert, cols * bits / 8]` `u8`
/// - `mscales`: `[num_experts * rows_per_expert, (cols / 256) * M_B]` `u8` (`M_B = 20` for HINT2, `16` for HINT3–HINT6)
/// - `scales` : `[num_experts * rows_per_expert, cols / 256]` (3D experts) or `[cols / 256, rows_per_expert]` (2D trunk) FP32
pub const MetalHintPackedWeight = struct {
    width: turbonax_hint.HintWidth,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    weight: Buffer,
    mscales: Buffer,
    scales: Buffer,

    pub fn totalRows(self: *const MetalHintPackedWeight) usize {
        return self.num_experts * self.rows_per_expert;
    }

    pub fn deinit(self: *MetalHintPackedWeight) void {
        self.scales.deinit();
        self.mscales.deinit();
        self.weight.deinit();
    }

    pub fn gpuBytes(self: *const MetalHintPackedWeight) u64 {
        return self.weight.logical_bytes + self.mscales.logical_bytes + self.scales.logical_bytes;
    }

    pub fn weightsSlice(self: *const MetalHintPackedWeight) BufferSlice {
        return BufferSlice.whole(&self.weight);
    }

    pub fn mscalesSlice(self: *const MetalHintPackedWeight) BufferSlice {
        return BufferSlice.whole(&self.mscales);
    }

    pub fn scalesSlice(self: *const MetalHintPackedWeight) BufferSlice {
        return BufferSlice.whole(&self.scales);
    }

    pub fn uploadFromHost(
        device: *Device,
        width: turbonax_hint.HintWidth,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        w_bytes: []const u8,
        ms_bytes: []const u8,
        scales_f32: []const f32,
    ) MetalError!MetalHintPackedWeight {
        if (!width.isPacked() or num_experts == 0 or rows_per_expert == 0 or cols < 256 or (cols % 256) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const total_rows = num_experts * rows_per_expert;
        const exp_w = total_rows * @as(usize, width.weightBytesPerRow(@intCast(cols)));
        const exp_ms = total_rows * @as(usize, width.mscalesBytesPerRow(@intCast(cols)));
        const exp_s = total_rows * (cols / 256);
        if (w_bytes.len != exp_w or ms_bytes.len != exp_ms or scales_f32.len != exp_s) {
            return error.InvalidThreadgroupSize;
        }
        var w = try allocSharedCopy(device, w_bytes);
        errdefer w.deinit();
        var ms = try allocSharedCopy(device, ms_bytes);
        errdefer ms.deinit();
        const s = try allocSharedCopy(device, std.mem.sliceAsBytes(scales_f32));
        return .{
            .width = width,
            .num_experts = num_experts,
            .rows_per_expert = rows_per_expert,
            .cols = cols,
            .weight = w,
            .mscales = ms,
            .scales = s,
        };
    }

    /// Unpacks this HINT2 / HINT3–HINT6 weight matrix losslessly to `[totalRows(), cols] i8`
    /// through the upstream `turbonax_nax_int8` KGDAG kernel group (`encodeHint4v2Unpack`).
    pub fn encodeUnpackToI8(
        self: *const MetalHintPackedWeight,
        enc: *metal.ComputeEncoder,
        kgdag: *turbonax_hint.TurboNaxKgdagRuntime,
        dst_i8: BufferSlice,
        grid_blocks_cap: u32,
    ) turbonax_hint.KgdagError!void {
        const fmt = self.width.toTurboNaxFormat() orelse return error.InvalidDType;
        const rows: i32 = @intCast(self.totalRows());
        const k: i32 = @intCast(self.cols);
        const w_last: i32 = @intCast(self.width.weightBytesPerRow(@intCast(self.cols)));
        const ms_last: i32 = @intCast(self.width.mscalesBytesPerRow(@intCast(self.cols)));
        const w_t = try turbonax_hint.tensorFromRefractSlice(self.weightsSlice(), &.{ rows, w_last }, .uint8);
        const ms_t = try turbonax_hint.tensorFromRefractSlice(self.mscalesSlice(), &.{ rows, ms_last }, .uint8);
        const q_t = try turbonax_hint.tensorFromRefractSlice(dst_i8, &.{ rows, k }, .int8);
        _ = try kgdag.encodeHintUnpackIntoRefract(enc, .{
            .format = fmt,
            .w_pack = w_t,
            .m_scales = ms_t,
            .q_out = q_t,
            .total_rows = @intCast(self.totalRows()),
            .k_dim = @intCast(self.cols),
            .grid_blocks = grid_blocks_cap,
        });
    }
};

pub const MetalHcWeights = struct {
    hc_norm: Buffer, // [hc_dim] bf16
    down: MetalHint8Weight, // padded to multiple of 64 rows for 100% interior W8A8 NAX tiles
    logical_down_rows: usize, // unpadded logical rows (`hc_lowrank + (use_combine ? hc_count : 0)`)
    up: MetalHint8Weight,
    use_combine: bool,

    pub fn deinit(self: *MetalHcWeights) void {
        self.up.deinit();
        self.down.deinit();
        self.hc_norm.deinit();
    }

    pub fn gpuBytes(self: *const MetalHcWeights) u64 {
        return self.hc_norm.logical_bytes + self.down.gpuBytes() + self.up.gpuBytes();
    }
};

pub const MetalGdnWeights = struct {
    in_proj_bank: StackedHint8Bank, // [in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]
    conv1d_weight: Buffer, // [conv_dim, K] f32
    dt_bias: Buffer, // [n_v] f32
    a_log: Buffer, // [n_v] f32
    norm_weight: Buffer, // [dv] f32
    out_proj: MetalHint8Weight,

    pub fn deinit(self: *MetalGdnWeights) void {
        self.out_proj.deinit();
        self.norm_weight.deinit();
        self.a_log.deinit();
        self.dt_bias.deinit();
        self.conv1d_weight.deinit();
        self.in_proj_bank.deinit();
    }

    pub fn gpuBytes(self: *const MetalGdnWeights) u64 {
        return self.in_proj_bank.gpuBytes() + self.conv1d_weight.logical_bytes + self.dt_bias.logical_bytes +
            self.a_log.logical_bytes + self.norm_weight.logical_bytes + self.out_proj.gpuBytes();
    }
};

pub const MetalQsaWeights = struct {
    qkv_idx_bank: StackedHint8Bank, // [q_proj; k_proj; v_proj; indexer_qk_proj]
    o_proj: MetalHint8Weight,
    q_norm: Buffer, // [hd] bf16
    k_norm: Buffer, // [hd] bf16
    indexer_q_norm: Buffer, // [idx_hd] bf16
    indexer_k_norm: Buffer, // [idx_hd] bf16

    pub fn deinit(self: *MetalQsaWeights) void {
        self.indexer_k_norm.deinit();
        self.indexer_q_norm.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.qkv_idx_bank.deinit();
    }

    pub fn gpuBytes(self: *const MetalQsaWeights) u64 {
        return self.qkv_idx_bank.gpuBytes() + self.o_proj.gpuBytes() + self.q_norm.logical_bytes +
            self.k_norm.logical_bytes + self.indexer_q_norm.logical_bytes + self.indexer_k_norm.logical_bytes;
    }
};

pub const MetalMoeWeights = struct {
    router_gate: Buffer, // [num_experts, D] bf16
    experts_gate: MetalHint8Weight, // [E, moe_ff, D] HINT8-B256
    experts_up: MetalHint8Weight, // [E, moe_ff, D] HINT8-B256
    experts_down: MetalHint8Weight, // [E, D, moe_ff] HINT8-B256
    shared_gate_up_bank: StackedHint8Bank, // [shared_gate; shared_up]
    shared_down: MetalHint8Weight, // [D, shared_ff]
    shared_expert_gate: Buffer, // [D] bf16

    pub fn deinit(self: *MetalMoeWeights) void {
        self.shared_expert_gate.deinit();
        self.shared_down.deinit();
        self.shared_gate_up_bank.deinit();
        self.experts_down.deinit();
        self.experts_up.deinit();
        self.experts_gate.deinit();
        self.router_gate.deinit();
    }

    pub fn gpuBytes(self: *const MetalMoeWeights) u64 {
        return self.router_gate.logical_bytes + self.experts_gate.gpuBytes() + self.experts_up.gpuBytes() +
            self.experts_down.gpuBytes() + self.shared_gate_up_bank.gpuBytes() +
            self.shared_down.gpuBytes() + self.shared_expert_gate.logical_bytes;
    }
};

pub const MetalPleWeights = struct {
    kv_bank: StackedHint8Bank, // [key_proj; value_proj]
    norm_key: Buffer, // [hc_dim] bf16
    norm_query: Buffer, // [hc_dim] bf16
    norm_conv: Buffer, // [hc_dim] bf16
    conv1d_weight: Buffer, // [hc_dim, ple_conv_kernel_size] bf16

    pub fn deinit(self: *MetalPleWeights) void {
        self.conv1d_weight.deinit();
        self.norm_conv.deinit();
        self.norm_query.deinit();
        self.norm_key.deinit();
        self.kv_bank.deinit();
    }

    pub fn gpuBytes(self: *const MetalPleWeights) u64 {
        return self.kv_bank.gpuBytes() + self.norm_key.logical_bytes +
            self.norm_query.logical_bytes + self.norm_conv.logical_bytes + self.conv1d_weight.logical_bytes;
    }
};

pub const MetalLayerAttnWeights = union(config_mod.LayerType) {
    linear_attention: MetalGdnWeights,
    full_attention: MetalQsaWeights,

    pub fn deinit(self: *MetalLayerAttnWeights) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*a| a.deinit(),
        }
    }

    pub fn gpuBytes(self: *const MetalLayerAttnWeights) u64 {
        return switch (self.*) {
            .linear_attention => |*g| g.gpuBytes(),
            .full_attention => |*a| a.gpuBytes(),
        };
    }
};

pub const MetalLayerWeights = struct {
    attn_hc: MetalHcWeights,
    attn: MetalLayerAttnWeights,
    mlp_hc: MetalHcWeights,
    moe: MetalMoeWeights,

    pub fn deinit(self: *MetalLayerWeights) void {
        self.moe.deinit();
        self.mlp_hc.deinit();
        self.attn.deinit();
        self.attn_hc.deinit();
    }

    pub fn gpuBytes(self: *const MetalLayerWeights) u64 {
        return self.attn_hc.gpuBytes() + self.attn.gpuBytes() + self.mlp_hc.gpuBytes() + self.moe.gpuBytes();
    }
};

/// Device-resident 4-bit Affine Group-64 (`Q4-G64`) weight matrix in the rotated HINT8-PC domain:
/// - `weight`: `[num_experts * rows_per_expert, cols / 2]` `u8` (2 nibbles/byte: lo = even, hi = odd)
/// - `sb`: `[num_experts * rows_per_expert, cols / 64]` `half2` (4 bytes: scale, bias)
pub const MetalQ4G64Weight = struct {
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    weight: Buffer,
    sb: Buffer,
    seed: u32 = HINT8_SEED,

    pub fn totalRows(self: *const MetalQ4G64Weight) usize {
        return self.num_experts * self.rows_per_expert;
    }

    pub fn deinit(self: *MetalQ4G64Weight) void {
        self.sb.deinit();
        self.weight.deinit();
    }

    pub fn gpuBytes(self: *const MetalQ4G64Weight) u64 {
        return self.weight.logical_bytes + self.sb.logical_bytes;
    }

    pub fn weightsSlice(self: *const MetalQ4G64Weight) BufferSlice {
        return BufferSlice.whole(&self.weight);
    }

    pub fn sbSlice(self: *const MetalQ4G64Weight) BufferSlice {
        return BufferSlice.whole(&self.sb);
    }

    pub fn allocEmpty(
        device: *Device,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        seed: u32,
    ) MetalError!MetalQ4G64Weight {
        if (num_experts == 0 or rows_per_expert == 0 or cols == 0 or (cols % 64) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const total_rows = num_experts * rows_per_expert;
        var w = try device.allocPrivate(total_rows * (cols / 2));
        errdefer w.deinit();
        const sb = try device.allocPrivate(total_rows * (cols / 64) * 4);
        return .{
            .num_experts = num_experts,
            .rows_per_expert = rows_per_expert,
            .cols = cols,
            .weight = w,
            .sb = sb,
            .seed = seed,
        };
    }

    pub fn encodeFromHint8(
        self: *const MetalQ4G64Weight,
        enc: *metal.ComputeEncoder,
        kernels: *const @import("metal_kernels.zig").Qwen4KernelLib,
        src: *const MetalHint8Weight,
    ) MetalError!void {
        try kernels.encodeHint8ToQ4G64(
            enc,
            src.weightsSlice(),
            src.scalesSlice(),
            self.weightsSlice(),
            self.sbSlice(),
            self.totalRows(),
            self.cols,
        );
    }
};

/// Contiguous stacked 4-bit Affine Group-64 (`Q4-G64`) weight bank holding 1..4 projections sharing `K`.
pub const StackedQ4G64Bank = struct {
    weights: Buffer,
    sb: Buffer,
    num_slices: usize,
    cols: usize,
    groups: usize,
    seed: u32 = HINT8_SEED,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    sb_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    sb_elem_offsets: [4]usize = .{ 0, 0, 0, 0 },

    pub fn deinit(self: *StackedQ4G64Bank) void {
        self.sb.deinit();
        self.weights.deinit();
    }

    pub fn gpuBytes(self: *const StackedQ4G64Bank) u64 {
        return self.weights.logical_bytes + self.sb.logical_bytes;
    }

    pub fn weightsSlice(self: *const StackedQ4G64Bank) BufferSlice {
        return BufferSlice.whole(&self.weights);
    }

    pub fn sbSlice(self: *const StackedQ4G64Bank) BufferSlice {
        return BufferSlice.whole(&self.sb);
    }

    pub fn sliceWeightSlice(self: *const StackedQ4G64Bank, idx: usize) BufferSlice {
        return BufferSlice.at(&self.weights, self.weight_offsets[idx]);
    }

    pub fn sliceSbSlice(self: *const StackedQ4G64Bank, idx: usize) BufferSlice {
        return BufferSlice.at(&self.sb, self.sb_offsets[idx]);
    }

    pub fn allocEmptyLike(device: *Device, src: *const StackedHint8Bank) MetalError!StackedQ4G64Bank {
        if (src.num_slices == 0 or src.num_slices > 4 or src.cols == 0 or (src.cols % 64) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const cols = src.cols;
        const groups = cols / 64;
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var sb_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var sb_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_sb_bytes: usize = 0;
        for (0..src.num_slices) |i| {
            const r = src.slice_rows[i];
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += r * (cols / 2);

            const sb_off = alignUp(total_sb_bytes, SLICE_ALIGN_BYTES);
            sb_offsets[i] = @intCast(sb_off);
            sb_elem_offsets[i] = sb_off / 4; // half2 is 4 bytes
            total_sb_bytes = sb_off + r * groups * 4;
        }

        var w_buf = try device.allocPrivate(total_w_bytes);
        errdefer w_buf.deinit();
        const sb_buf = try device.allocPrivate(total_sb_bytes);

        return .{
            .weights = w_buf,
            .sb = sb_buf,
            .num_slices = src.num_slices,
            .cols = cols,
            .groups = groups,
            .seed = src.seed,
            .slice_rows = src.slice_rows,
            .weight_offsets = weight_offsets,
            .sb_offsets = sb_offsets,
            .sb_elem_offsets = sb_elem_offsets,
        };
    }

    pub fn encodeFromHint8Bank(
        self: *const StackedQ4G64Bank,
        enc: *metal.ComputeEncoder,
        kernels: *const @import("metal_kernels.zig").Qwen4KernelLib,
        src: *const StackedHint8Bank,
    ) MetalError!void {
        for (0..self.num_slices) |i| {
            try kernels.encodeHint8ToQ4G64(
                enc,
                src.sliceWeightSlice(i),
                src.sliceScaleSlice(i),
                self.sliceWeightSlice(i),
                self.sliceSbSlice(i),
                self.slice_rows[i],
                self.cols,
            );
        }
    }
};

pub const MetalHcQ4Weights = struct {
    hc_norm: Buffer, // [hc_dim] bf16
    down: MetalQ4G64Weight, // [logical_down_rows, hc_dim]
    logical_down_rows: usize,
    up: MetalQ4G64Weight, // [hc_dim, hc_lowrank]
    use_combine: bool,

    pub fn deinit(self: *MetalHcQ4Weights) void {
        self.up.deinit();
        self.down.deinit();
        self.hc_norm.deinit();
    }

    pub fn gpuBytes(self: *const MetalHcQ4Weights) u64 {
        return self.hc_norm.logical_bytes + self.down.gpuBytes() + self.up.gpuBytes();
    }
};

pub const MetalMtpHint8Body = struct {
    fc_embedding: MetalHint8Weight, // [D, D]
    fc_hidden: MetalHint8Weight, // [D, D]
    layer: MetalLayerWeights, // full_attention + MoE
    hc_mixer: MetalHcWeights, // use_combine=false

    pub fn deinit(self: *MetalMtpHint8Body) void {
        self.hc_mixer.deinit();
        self.layer.deinit();
        self.fc_hidden.deinit();
        self.fc_embedding.deinit();
    }

    pub fn gpuBytes(self: *const MetalMtpHint8Body) u64 {
        return self.fc_embedding.gpuBytes() + self.fc_hidden.gpuBytes() + self.layer.gpuBytes() + self.hc_mixer.gpuBytes();
    }
};

pub const MetalMtpQ4Body = struct {
    fc_embedding: MetalQ4G64Weight, // [D, D]
    fc_hidden: MetalQ4G64Weight, // [D, D]
    attn_hc: MetalHcQ4Weights,
    qkv_idx_bank: StackedQ4G64Bank, // [q_proj; k_proj; v_proj; idx_qk]
    o_proj: MetalQ4G64Weight, // [D, qDim]
    q_norm: Buffer, // [hd] bf16
    k_norm: Buffer, // [hd] bf16
    indexer_q_norm: Buffer, // [idx_hd] bf16
    indexer_k_norm: Buffer, // [idx_hd] bf16
    mlp_hc: MetalHcQ4Weights,
    router_gate: Buffer, // [num_experts, D] bf16
    experts_gate: MetalQ4G64Weight, // [E, moe_ff, D]
    experts_up: MetalQ4G64Weight, // [E, moe_ff, D]
    experts_down: MetalQ4G64Weight, // [E, D, moe_ff]
    shared_gate_up_bank: StackedQ4G64Bank, // [shared_gate; shared_up]
    shared_down: MetalQ4G64Weight, // [D, shared_ff]
    shared_expert_gate: Buffer, // [D] bf16
    hc_mixer: MetalHcQ4Weights, // use_combine=false

    pub fn deinit(self: *MetalMtpQ4Body) void {
        self.hc_mixer.deinit();
        self.shared_expert_gate.deinit();
        self.shared_down.deinit();
        self.shared_gate_up_bank.deinit();
        self.experts_down.deinit();
        self.experts_up.deinit();
        self.experts_gate.deinit();
        self.router_gate.deinit();
        self.mlp_hc.deinit();
        self.indexer_k_norm.deinit();
        self.indexer_q_norm.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.qkv_idx_bank.deinit();
        self.attn_hc.deinit();
        self.fc_hidden.deinit();
        self.fc_embedding.deinit();
    }

    pub fn gpuBytes(self: *const MetalMtpQ4Body) u64 {
        return self.fc_embedding.gpuBytes() +
            self.fc_hidden.gpuBytes() +
            self.attn_hc.gpuBytes() +
            self.qkv_idx_bank.gpuBytes() +
            self.o_proj.gpuBytes() +
            self.q_norm.logical_bytes +
            self.k_norm.logical_bytes +
            self.indexer_q_norm.logical_bytes +
            self.indexer_k_norm.logical_bytes +
            self.mlp_hc.gpuBytes() +
            self.router_gate.logical_bytes +
            self.experts_gate.gpuBytes() +
            self.experts_up.gpuBytes() +
            self.experts_down.gpuBytes() +
            self.shared_gate_up_bank.gpuBytes() +
            self.shared_down.gpuBytes() +
            self.shared_expert_gate.logical_bytes +
            self.hc_mixer.gpuBytes();
    }
};

pub const MetalMtpBody = union(enum) {
    hint8: MetalMtpHint8Body,
    q4_g64: MetalMtpQ4Body,

    pub fn deinit(self: *MetalMtpBody) void {
        switch (self.*) {
            .hint8 => |*h| h.deinit(),
            .q4_g64 => |*q| q.deinit(),
        }
    }

    pub fn gpuBytes(self: *const MetalMtpBody) u64 {
        return switch (self.*) {
            .hint8 => |*h| h.gpuBytes(),
            .q4_g64 => |*q| q.gpuBytes(),
        };
    }
};

pub const MetalMtpWeights = struct {
    pre_fc_norm_embedding: Buffer, // [D] bf16
    pre_fc_norm_hidden: Buffer, // [hc_dim] bf16
    body: MetalMtpBody,

    pub fn isQ4(self: *const MetalMtpWeights) bool {
        return self.body == .q4_g64;
    }

    /// On-the-fly GPU conversion of all MTP linear, HC, & MoE expert HINT8-PC weights to Affine Q4-G64
    /// in a single concurrent CommandBuffer, immediately freeing all 8-bit MTP linear/HC/MoE buffers.
    pub fn compressToQ4(
        self: *MetalMtpWeights,
        device: *Device,
        kernels: *const @import("metal_kernels.zig").Qwen4KernelLib,
    ) MetalError!void {
        if (self.body == .q4_g64) return;
        const h8 = &self.body.hint8;
        if (h8.layer.attn != .full_attention) return error.InvalidThreadgroupSize;
        const qsa = &h8.layer.attn.full_attention;
        const moe = &h8.layer.moe;
        const attn_hc = &h8.layer.attn_hc;
        const mlp_hc = &h8.layer.mlp_hc;
        const mix_hc = &h8.hc_mixer;

        var q_fc_emb = try MetalQ4G64Weight.allocEmpty(device, 1, h8.fc_embedding.rows_per_expert, h8.fc_embedding.cols, h8.fc_embedding.seed);
        errdefer q_fc_emb.deinit();
        var q_fc_hid = try MetalQ4G64Weight.allocEmpty(device, 1, h8.fc_hidden.rows_per_expert, h8.fc_hidden.cols, h8.fc_hidden.seed);
        errdefer q_fc_hid.deinit();
        var q_attn_down = try MetalQ4G64Weight.allocEmpty(device, 1, attn_hc.logical_down_rows, attn_hc.down.cols, attn_hc.down.seed);
        errdefer q_attn_down.deinit();
        var q_attn_up = try MetalQ4G64Weight.allocEmpty(device, 1, attn_hc.up.rows_per_expert, attn_hc.up.cols, attn_hc.up.seed);
        errdefer q_attn_up.deinit();
        var q_qkv = try StackedQ4G64Bank.allocEmptyLike(device, &qsa.qkv_idx_bank);
        errdefer q_qkv.deinit();
        var q_o = try MetalQ4G64Weight.allocEmpty(device, 1, qsa.o_proj.rows_per_expert, qsa.o_proj.cols, qsa.o_proj.seed);
        errdefer q_o.deinit();
        var q_mlp_down = try MetalQ4G64Weight.allocEmpty(device, 1, mlp_hc.logical_down_rows, mlp_hc.down.cols, mlp_hc.down.seed);
        errdefer q_mlp_down.deinit();
        var q_mlp_up = try MetalQ4G64Weight.allocEmpty(device, 1, mlp_hc.up.rows_per_expert, mlp_hc.up.cols, mlp_hc.up.seed);
        errdefer q_mlp_up.deinit();
        var q_eg = try MetalQ4G64Weight.allocEmpty(device, moe.experts_gate.num_experts, moe.experts_gate.rows_per_expert, moe.experts_gate.cols, moe.experts_gate.seed);
        errdefer q_eg.deinit();
        var q_eu = try MetalQ4G64Weight.allocEmpty(device, moe.experts_up.num_experts, moe.experts_up.rows_per_expert, moe.experts_up.cols, moe.experts_up.seed);
        errdefer q_eu.deinit();
        var q_ed = try MetalQ4G64Weight.allocEmpty(device, moe.experts_down.num_experts, moe.experts_down.rows_per_expert, moe.experts_down.cols, moe.experts_down.seed);
        errdefer q_ed.deinit();
        var q_sh_gu = try StackedQ4G64Bank.allocEmptyLike(device, &moe.shared_gate_up_bank);
        errdefer q_sh_gu.deinit();
        var q_sh_dn = try MetalQ4G64Weight.allocEmpty(device, 1, moe.shared_down.rows_per_expert, moe.shared_down.cols, moe.shared_down.seed);
        errdefer q_sh_dn.deinit();
        var q_mix_down = try MetalQ4G64Weight.allocEmpty(device, 1, mix_hc.logical_down_rows, mix_hc.down.cols, mix_hc.down.seed);
        errdefer q_mix_down.deinit();
        var q_mix_up = try MetalQ4G64Weight.allocEmpty(device, 1, mix_hc.up.rows_per_expert, mix_hc.up.cols, mix_hc.up.seed);
        errdefer q_mix_up.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try q_fc_emb.encodeFromHint8(&enc, kernels, &h8.fc_embedding);
                try q_fc_hid.encodeFromHint8(&enc, kernels, &h8.fc_hidden);
                try q_attn_down.encodeFromHint8(&enc, kernels, &attn_hc.down);
                try q_attn_up.encodeFromHint8(&enc, kernels, &attn_hc.up);
                try q_qkv.encodeFromHint8Bank(&enc, kernels, &qsa.qkv_idx_bank);
                try q_o.encodeFromHint8(&enc, kernels, &qsa.o_proj);
                try q_mlp_down.encodeFromHint8(&enc, kernels, &mlp_hc.down);
                try q_mlp_up.encodeFromHint8(&enc, kernels, &mlp_hc.up);
                try q_eg.encodeFromHint8(&enc, kernels, &moe.experts_gate);
                try q_eu.encodeFromHint8(&enc, kernels, &moe.experts_up);
                try q_ed.encodeFromHint8(&enc, kernels, &moe.experts_down);
                try q_sh_gu.encodeFromHint8Bank(&enc, kernels, &moe.shared_gate_up_bank);
                try q_sh_dn.encodeFromHint8(&enc, kernels, &moe.shared_down);
                try q_mix_down.encodeFromHint8(&enc, kernels, &mix_hc.down);
                try q_mix_up.encodeFromHint8(&enc, kernels, &mix_hc.up);
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "qwen4_compress_mtp_q4_g64");
        }

        const kept_attn_norm = attn_hc.hc_norm;
        const kept_attn_lrows = attn_hc.logical_down_rows;
        const kept_attn_comb = attn_hc.use_combine;
        const kept_q_norm = qsa.q_norm;
        const kept_k_norm = qsa.k_norm;
        const kept_idx_qn = qsa.indexer_q_norm;
        const kept_idx_kn = qsa.indexer_k_norm;
        const kept_mlp_norm = mlp_hc.hc_norm;
        const kept_mlp_lrows = mlp_hc.logical_down_rows;
        const kept_mlp_comb = mlp_hc.use_combine;
        const kept_router_gate = moe.router_gate;
        const kept_sh_egate = moe.shared_expert_gate;
        const kept_mix_norm = mix_hc.hc_norm;
        const kept_mix_lrows = mix_hc.logical_down_rows;
        const kept_mix_comb = mix_hc.use_combine;

        mix_hc.up.deinit();
        mix_hc.down.deinit();
        moe.shared_down.deinit();
        moe.shared_gate_up_bank.deinit();
        moe.experts_down.deinit();
        moe.experts_up.deinit();
        moe.experts_gate.deinit();
        mlp_hc.up.deinit();
        mlp_hc.down.deinit();
        qsa.o_proj.deinit();
        qsa.qkv_idx_bank.deinit();
        attn_hc.up.deinit();
        attn_hc.down.deinit();
        h8.fc_hidden.deinit();
        h8.fc_embedding.deinit();

        self.body = .{ .q4_g64 = .{
            .fc_embedding = q_fc_emb,
            .fc_hidden = q_fc_hid,
            .attn_hc = .{
                .hc_norm = kept_attn_norm,
                .down = q_attn_down,
                .logical_down_rows = kept_attn_lrows,
                .up = q_attn_up,
                .use_combine = kept_attn_comb,
            },
            .qkv_idx_bank = q_qkv,
            .o_proj = q_o,
            .q_norm = kept_q_norm,
            .k_norm = kept_k_norm,
            .indexer_q_norm = kept_idx_qn,
            .indexer_k_norm = kept_idx_kn,
            .mlp_hc = .{
                .hc_norm = kept_mlp_norm,
                .down = q_mlp_down,
                .logical_down_rows = kept_mlp_lrows,
                .up = q_mlp_up,
                .use_combine = kept_mlp_comb,
            },
            .router_gate = kept_router_gate,
            .experts_gate = q_eg,
            .experts_up = q_eu,
            .experts_down = q_ed,
            .shared_gate_up_bank = q_sh_gu,
            .shared_down = q_sh_dn,
            .shared_expert_gate = kept_sh_egate,
            .hc_mixer = .{
                .hc_norm = kept_mix_norm,
                .down = q_mix_down,
                .logical_down_rows = kept_mix_lrows,
                .up = q_mix_up,
                .use_combine = kept_mix_comb,
            },
        } };
    }

    pub fn deinit(self: *MetalMtpWeights) void {
        self.body.deinit();
        self.pre_fc_norm_hidden.deinit();
        self.pre_fc_norm_embedding.deinit();
    }

    pub fn gpuBytes(self: *const MetalMtpWeights) u64 {
        return self.pre_fc_norm_embedding.logical_bytes +
            self.pre_fc_norm_hidden.logical_bytes +
            self.body.gpuBytes();
    }
};

pub const MetalCoarse2LmHead = struct {
    coarse_w: Buffer, // [vocab_size, d / 4] u8 (4 x 2-bit packed)
    coarse_sb: Buffer, // [vocab_size, d / 64] half2 (scale, bias)
    vocab_size: usize,
    d: usize,

    pub fn buildFromHint8(
        device: *Device,
        kernels: *const @import("metal_kernels.zig").Qwen4KernelLib,
        lm_head: *const MetalHint8Weight,
    ) MetalError!MetalCoarse2LmHead {
        const vocab_size = lm_head.rows_per_expert;
        const d = lm_head.cols;
        if (vocab_size == 0 or d == 0 or (d % 64) != 0) return error.InvalidThreadgroupSize;
        var cw = try device.allocPrivate(vocab_size * (d / 4));
        errdefer cw.deinit();
        var csb = try device.allocPrivate(vocab_size * (d / 64) * 4);
        errdefer csb.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try kernels.encodeHint8ToCoarse2G64(
                &enc,
                lm_head.weightsSlice(),
                lm_head.scalesSlice(),
                metal.BufferSlice.whole(&cw),
                metal.BufferSlice.whole(&csb),
                vocab_size,
                d,
            );
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_build_coarse2_lm_head");
        return .{
            .coarse_w = cw,
            .coarse_sb = csb,
            .vocab_size = vocab_size,
            .d = d,
        };
    }

    pub fn gpuBytes(self: *const MetalCoarse2LmHead) u64 {
        return self.coarse_w.logical_bytes + self.coarse_sb.logical_bytes;
    }

    pub fn deinit(self: *MetalCoarse2LmHead) void {
        self.coarse_sb.deinit();
        self.coarse_w.deinit();
    }
};

// The session can move during initialization. Workers only retain the stable layer allocation.
const ExpertPrefetch = struct {
    layers: []const MetalLayerWeights,
    next: std.atomic.Value(usize) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    threads: [4]?std.Thread = @splat(null),

    fn start(allocator: std.mem.Allocator, layers: []const MetalLayerWeights) ?*ExpertPrefetch {
        if (layers.len == 0 or layers[0].moe.experts_gate.weight_bytes < 16 * 1024 * 1024) return null;
        const self = allocator.create(ExpertPrefetch) catch return null;
        self.* = .{ .layers = layers };
        for (&self.threads) |*thread| thread.* = std.Thread.spawn(.{}, run, .{self}) catch break;
        return self;
    }

    fn run(self: *ExpertPrefetch) void {
        const page = std.heap.pageSize();
        const chunk = 16 * 1024 * 1024;
        while (!self.stop.load(.acquire)) {
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.layers.len * 3) break;
            const moe = &self.layers[i / 3].moe;
            const expert = switch (i % 3) {
                0 => &moe.experts_gate,
                1 => &moe.experts_up,
                else => &moe.experts_down,
            };
            if (expert.ownership != .shared_weight_buf) continue;
            const data = expert.weight.asBytesConst() catch continue;
            var off: usize = 0;
            while (off < data.len) : (off += chunk) {
                if (self.stop.load(.acquire)) return;
                const end = @min(off + chunk, data.len);
                _ = std.c.madvise(@ptrCast(@alignCast(@constCast(data.ptr + off))), end - off, std.c.MADV.WILLNEED);
                var p = off;
                while (p < end) : (p += page) {
                    const byte: *const volatile u8 = &data[p];
                    _ = byte.*;
                }
            }
        }
    }

    fn deinit(self: *ExpertPrefetch, allocator: std.mem.Allocator) void {
        self.stop.store(true, .release);
        for (self.threads) |thread| if (thread) |t| t.join();
        allocator.destroy(self);
    }
};

pub const Qwen4MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen4Config,
    embed_tokens: MetalAffineG64Weight,
    layers: []MetalLayerWeights,
    ple: ?MetalPleWeights = null,
    hc_mixer: MetalHcWeights,
    lm_head: ?MetalHint8Weight = null,
    mtp: ?MetalMtpWeights = null,
    mtp_coarse_lm_head: ?MetalCoarse2LmHead = null,
    vision: ?qwen38.vision.Qwen38VisionMetalWeights = null,

    // Zero-copy mmap backing for Zone 0 read-only GPU weights (`embed_tokens`, MoE experts, dense projections, `lm_head`).
    // Individual weight tensors hold page-aligned `allocSharedNoCopy` sub-buffers pointing into `zone0_mmap`.
    zone0_mmap: ?[]align(std.heap.page_size_min) u8 = null,
    zone0_warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    expert_prefetch: ?*ExpertPrefetch = null,

    // Engram lookup source: either zero-copy GPU buffer + mmap of `.rfrt` Zone 1 OR host pointer for synthetic tests.
    engram_gpu_buf: ?Buffer = null,
    engram_mmap: ?Qwen4EngramMmap = null,
    engram_rfrt: ?Q4RfrtFile = null,
    engram_host_tables: ?[]const AffineG64HostMatrix = null,
    engram_hash_spec: ?config_mod.EngramHashSpec = null,

    pub fn deinit(self: *Qwen4MetalWeights) void {
        self.zone0_warm_stop.store(true, .release);
        if (self.expert_prefetch) |prefetch| prefetch.deinit(self.allocator);
        // Release no-copy GPU buffers BEFORE `munmap` in `engram_mmap.deinit()` / `zone0_mmap`!
        if (self.engram_gpu_buf) |*b| b.deinit();
        if (self.engram_mmap) |*m| m.deinit();
        if (self.engram_rfrt) |*f| f.deinit();
        if (self.vision) |*v| v.deinit();
        if (self.mtp_coarse_lm_head) |*c| c.deinit();
        if (self.mtp) |*m| m.deinit();
        if (self.lm_head) |*lm| lm.deinit();
        self.hc_mixer.deinit();
        if (self.ple) |*p| p.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.embed_tokens.deinit();
        if (self.zone0_mmap) |zm| {
            std.posix.munmap(zm);
            self.zone0_mmap = null;
        }
        self.config.deinit();
    }

    pub fn hasGpuEngram(self: *const Qwen4MetalWeights) bool {
        return self.engram_gpu_buf != null and self.engram_mmap != null;
    }

    pub fn ensureMtpCoarseLmHead(
        self: *Qwen4MetalWeights,
        device: *Device,
        kernels: *const @import("metal_kernels.zig").Qwen4KernelLib,
    ) !void {
        if (self.mtp_coarse_lm_head != null) return;
        if (self.mtp == null) return;
        const lm = &(self.lm_head orelse return);
        if ((lm.cols % 64) != 0) return;
        self.mtp_coarse_lm_head = try MetalCoarse2LmHead.buildFromHint8(device, kernels, lm);
    }

    pub fn compressMtpToQ4(
        self: *Qwen4MetalWeights,
        device: *Device,
        kernels: *const @import("metal_kernels.zig").Qwen4KernelLib,
    ) !void {
        if (self.mtp) |*m| {
            try m.compressToQ4(device, kernels);
        }
    }

    pub fn gpuBytes(self: *const Qwen4MetalWeights) u64 {
        var total: u64 = self.embed_tokens.gpuBytes() + self.hc_mixer.gpuBytes();
        for (self.layers) |*l| total += l.gpuBytes();
        if (self.ple) |*p| total += p.gpuBytes();
        if (self.lm_head) |*lm| total += lm.gpuBytes();
        if (self.mtp) |*m| total += m.gpuBytes();
        if (self.mtp_coarse_lm_head) |*c| total += c.gpuBytes();
        if (self.vision) |*v| total += v.totalWeightBytes();
        return total;
    }

    pub fn hashEngramBatchToRowIds(
        self: *const Qwen4MetalWeights,
        tokens: []const u32,
        prev_tokens: []u32,
        out_row_ids: []u32,
    ) void {
        if (self.engram_mmap) |*mm| {
            mm.hashBatchToRowIds(tokens, prev_tokens, out_row_ids);
        }
    }

    /// Looks up Engram N-gram embeddings for `tokens` into `out_f32` (`[tokens.len * ple_embed_dim]`),
    /// advancing `prev_tokens` in place (works for both mmap `.rfrt` and synthetic host tables!).
    pub fn lookupEngramBatch(
        self: *const Qwen4MetalWeights,
        tokens: []const u32,
        prev_tokens: []u32,
        out_f32: []f32,
    ) void {
        if (self.engram_mmap) |*mm| {
            mm.lookupBatch(tokens, prev_tokens, out_f32);
            return;
        }
        if (self.engram_host_tables) |tables| {
            const spec = self.engram_hash_spec.?;
            const n_heads = spec.ngram_heads;
            const hdim = self.config.ngramHeadDim();
            const ple_dim = n_heads * hdim;
            const hist_len = spec.ngram_size - 1;
            var rows: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
            for (tokens, 0..) |tok, ti| {
                spec.hashStep(tok, prev_tokens, rows[0..n_heads]);
                for (0..hist_len - 1) |i| prev_tokens[i] = prev_tokens[i + 1];
                prev_tokens[hist_len - 1] = tok;
                const dst_tok = out_f32[ti * ple_dim ..][0..ple_dim];
                for (0..n_heads) |h| {
                    tables[h].dequantizeRow(@intCast(rows[h]), dst_tok[h * hdim ..][0..hdim]);
                }
            }
        }
    }

    /// Uploads synthetic `Qwen4HostWeights` directly to Metal unified memory (used by parity tests).
    pub fn uploadFromHost(allocator: std.mem.Allocator, device: *Device, host: *const Qwen4HostWeights) !Qwen4MetalWeights {
        var cfg = try host.config.clone(allocator);
        errdefer cfg.deinit();

        var embed = try MetalAffineG64Weight.uploadFromHost(device, &host.embed_tokens);
        errdefer embed.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        for (host.layers, 0..) |*hl, li| {
            layers[li] = try uploadLayerFromHost(device, hl);
            built += 1;
        }

        var ple: ?MetalPleWeights = null;
        errdefer if (ple) |*p| p.deinit();
        if (host.ple) |*hp| {
            var kv_bank = try StackedHint8Bank.uploadFromHost(device, &.{ &hp.key_proj, &hp.value_proj });
            errdefer kv_bank.deinit();
            var nk = try allocSharedBf16FromF32(device, hp.norm_key);
            errdefer nk.deinit();
            var nq = try allocSharedBf16FromF32(device, hp.norm_query);
            errdefer nq.deinit();
            var nc = try allocSharedBf16FromF32(device, hp.norm_conv);
            errdefer nc.deinit();
            const cw = try allocSharedBf16FromF32(device, hp.conv1d_weight);
            ple = .{
                .kv_bank = kv_bank,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try uploadHcFromHost(device, &host.hc_mixer);
        errdefer hc_mixer.deinit();

        var lm_head: ?MetalHint8Weight = null;
        errdefer if (lm_head) |*lm| lm.deinit();
        if (host.lm_head) |*hlm| {
            lm_head = try MetalHint8Weight.uploadFromHost(device, hlm);
        }

        var mtp: ?MetalMtpWeights = null;
        errdefer if (mtp) |*m| m.deinit();
        if (host.mtp) |*hm| {
            var pne = try allocSharedBf16FromF32(device, hm.pre_fc_norm_embedding);
            errdefer pne.deinit();
            var pnh = try allocSharedBf16FromF32(device, hm.pre_fc_norm_hidden);
            errdefer pnh.deinit();
            var fe = try MetalHint8Weight.uploadFromHost(device, &hm.fc_embedding);
            errdefer fe.deinit();
            var fh = try MetalHint8Weight.uploadFromHost(device, &hm.fc_hidden);
            errdefer fh.deinit();
            var ml = try uploadLayerFromHost(device, &hm.layer);
            errdefer ml.deinit();
            const mm = try uploadHcFromHost(device, &hm.hc_mixer);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .body = .{ .hint8 = .{
                    .fc_embedding = fe,
                    .fc_hidden = fh,
                    .layer = ml,
                    .hc_mixer = mm,
                } },
            };
        }

        var vis: ?qwen38.vision.Qwen38VisionMetalWeights = null;
        errdefer if (vis) |*v| v.deinit();
        if (host.vision) |*hv| {
            vis = try qwen38.vision.Qwen38VisionMetalWeights.uploadFromHost(allocator, device, hv, .f16, .shared);
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .vision = vis,
            .engram_host_tables = if (host.ple) |*hp| hp.tables else null,
            .engram_hash_spec = if (cfg.has_ple) config_mod.EngramHashSpec.init(&cfg, 0) else null,
        };
    }

    pub const MtpLoadPolicy = enum {
        always,
        only_if_no_dflash2,
        never,
    };

    pub const LoadOptions = struct {
        mtp_policy: MtpLoadPolicy = .always,
    };

    /// Loads a `qwen4-moe` HINT8-B256 `.rfrt` checkpoint directly into Metal unified memory using
    /// 8 parallel `pread` workers for Zone 0 (GPU weights + optional 27-layer Vision tower)
    /// and zero-copy `mmap` for Zone 1 (CPU Engram tables).
    pub fn loadFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
    ) !Qwen4MetalWeights {
        return loadFromRfrtWithOpts(allocator, device, dir, io, rfrt_path, .{});
    }

    pub fn loadFromRfrtWithOpts(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        opts: LoadOptions,
    ) !Qwen4MetalWeights {
        var rfrt = try Q4RfrtFile.open(allocator, dir, io, rfrt_path);
        errdefer rfrt.deinit();

        var cfg = try rfrt.header.config.clone(allocator);
        errdefer cfg.deinit();

        // Zero-copy mmap Zone 0 (read-only GPU weights). Individual read-only tensors bind tight,
        // page-aligned `allocSharedNoCopy` sub-buffers into this mapping so Metal only wires the
        // pages actually referenced by each command buffer (avoiding a 34+ GiB synchronous wire-up
        // during startup MTP coarse-LM-head prep).
        var zone0_mmap: ?[]align(std.heap.page_size_min) u8 = null;
        errdefer if (zone0_mmap) |zm| std.posix.munmap(zm);
        var zone0_base: u64 = 0;

        {
            var z0_min: u64 = std.math.maxInt(u64);
            var z0_max: u64 = 0;
            for (rfrt.entries) |*e| {
                if (e.residency != .gpu or e.byte_len == 0) continue;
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
            convert_bf16_to_f32: bool = false,
            dst_f32_ptr: ?[*]f32 = null,
        };
        var jobs: std.ArrayList(ReadJob) = .empty;
        defer jobs.deinit(allocator);

        const Loader = struct {
            alloc: std.mem.Allocator,
            dev: *Device,
            file: *const Q4RfrtFile,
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

            fn queueBuf(self: *@This(), name: []const u8, expected_dtype: rfrt_io.Q4DType) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != expected_dtype) return error.TensorDTypeMismatch;
                var buf = try self.dev.allocSharedLongLived(@intCast(e.byte_len));
                errdefer buf.deinit();
                const slice = try buf.asBytesMut();
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = slice.ptr,
                    .byte_len = slice.len,
                });
                return buf;
            }

            fn queueIntoPtr(self: *@This(), name: []const u8, expected_dtype: rfrt_io.Q4DType, dst_bytes: []u8, dst_off: u64) !void {
                const e = try self.file.require(name);
                if (e.dtype != expected_dtype) return error.TensorDTypeMismatch;
                const off: usize = @intCast(dst_off);
                const len: usize = @intCast(e.byte_len);
                if (off + len > dst_bytes.len) return error.TensorShapeMismatch;
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = dst_bytes[off..].ptr,
                    .byte_len = len,
                });
            }

            fn queueBf16AsF32(self: *@This(), name: []const u8) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != .bf16) return error.TensorDTypeMismatch;
                const numel: usize = @intCast(e.byte_len / 2);
                var buf = try self.dev.allocSharedLongLived(numel * @sizeOf(f32));
                errdefer buf.deinit();
                const f32_slice = try buf.asSliceMut(f32);
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = @ptrCast(f32_slice.ptr),
                    .byte_len = @intCast(e.byte_len),
                    .convert_bf16_to_f32 = true,
                    .dst_f32_ptr = f32_slice.ptr,
                });
                return buf;
            }

            fn queueAffine(self: *@This(), prefix: []const u8, rows: usize, cols: usize) !MetalAffineG64Weight {
                var nb: [128]u8 = undefined;
                const we = try self.file.require(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable);
                if (we.dtype != .u8) return error.TensorDTypeMismatch;
                const se = try self.file.require(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable);
                if (se.dtype != .bf16) return error.TensorDTypeMismatch;
                const be = try self.file.require(std.fmt.bufPrint(&nb, "{s}.biases", .{prefix}) catch unreachable);
                if (be.dtype != .bf16) return error.TensorDTypeMismatch;

                if (we.residency == .gpu and se.residency == .gpu and be.residency == .gpu) {
                    const min_off = @min(we.data_offset, @min(se.data_offset, be.data_offset));
                    const max_end = @max(
                        we.data_offset + we.byte_len,
                        @max(se.data_offset + se.byte_len, be.data_offset + be.byte_len),
                    );
                    const sum_bytes = we.byte_len + se.byte_len + be.byte_len;
                    if (max_end - min_off <= sum_bytes + 64 * 1024) {
                        if (self.allocZone0SubBuf(min_off, max_end)) |sub| {
                            return .{
                                .rows = rows,
                                .cols = cols,
                                .weight = sub.buf,
                                .scales = sub.buf,
                                .biases = sub.buf,
                                .weight_offset = we.data_offset - sub.base_file_offset,
                                .scales_offset = se.data_offset - sub.base_file_offset,
                                .biases_offset = be.data_offset - sub.base_file_offset,
                                .weight_bytes = we.byte_len,
                                .scales_bytes = se.byte_len,
                                .biases_bytes = be.byte_len,
                                .ownership = .shared_weight_buf,
                            };
                        }
                    }
                }

                var w = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable, .u8);
                errdefer w.deinit();
                var s = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable, .bf16);
                errdefer s.deinit();
                const b = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.biases", .{prefix}) catch unreachable, .bf16);
                return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .biases = b };
            }

            fn queueHint8(self: *@This(), prefix: []const u8, num_experts: usize, rows_per_expert: usize, cols: usize) !MetalHint8Weight {
                var nb: [128]u8 = undefined;
                const we = try self.file.require(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable);
                if (we.dtype != .i8) return error.TensorDTypeMismatch;
                const se = try self.file.require(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable);
                if (se.dtype != .f32) return error.TensorDTypeMismatch;

                if (we.residency == .gpu and se.residency == .gpu) {
                    const min_off = @min(we.data_offset, se.data_offset);
                    const max_end = @max(we.data_offset + we.byte_len, se.data_offset + se.byte_len);
                    const sum_bytes = we.byte_len + se.byte_len;
                    if (max_end - min_off <= sum_bytes + 64 * 1024) {
                        if (self.allocZone0SubBuf(min_off, max_end)) |sub| {
                            return .{
                                .num_experts = num_experts,
                                .rows_per_expert = rows_per_expert,
                                .cols = cols,
                                .weight = sub.buf,
                                .scales = sub.buf,
                                .weight_offset = we.data_offset - sub.base_file_offset,
                                .scales_offset = se.data_offset - sub.base_file_offset,
                                .weight_bytes = we.byte_len,
                                .scales_bytes = se.byte_len,
                                .ownership = .shared_weight_buf,
                            };
                        }
                    }
                }

                var w = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable, .i8);
                errdefer w.deinit();
                const s = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable, .f32);
                return .{
                    .num_experts = num_experts,
                    .rows_per_expert = rows_per_expert,
                    .cols = cols,
                    .weight = w,
                    .scales = s,
                };
            }

            fn queueHint8Padded(self: *@This(), prefix: []const u8, logical_rows: usize, padded_rows: usize, cols: usize) !MetalHint8Weight {
                if (padded_rows == logical_rows) {
                    return self.queueHint8(prefix, 1, logical_rows, cols);
                }
                var nb: [128]u8 = undefined;
                const w_name = std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable;
                const we = try self.file.require(w_name);
                if (we.dtype != .i8) return error.TensorDTypeMismatch;
                if (we.byte_len != logical_rows * cols) return error.TensorShapeMismatch;

                var w_buf = try self.dev.allocSharedLongLived(padded_rows * cols);
                errdefer w_buf.deinit();
                const w_bytes = try w_buf.asBytesMut();
                @memset(w_bytes[logical_rows * cols ..], 0);
                try self.jobs.append(self.alloc, .{
                    .file_offset = we.data_offset,
                    .dst_ptr = w_bytes.ptr,
                    .byte_len = @intCast(we.byte_len),
                });

                const s_name = std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable;
                const se = try self.file.require(s_name);
                if (se.dtype != .f32) return error.TensorDTypeMismatch;
                if (se.byte_len != logical_rows * @sizeOf(f32)) return error.TensorShapeMismatch;

                var s_buf = try self.dev.allocSharedLongLived(padded_rows * @sizeOf(f32));
                errdefer s_buf.deinit();
                const s_f32 = try s_buf.asSliceMut(f32);
                @memset(s_f32[logical_rows..], 0.0);
                try self.jobs.append(self.alloc, .{
                    .file_offset = se.data_offset,
                    .dst_ptr = @ptrCast(s_f32.ptr),
                    .byte_len = @intCast(se.byte_len),
                });

                return .{
                    .num_experts = 1,
                    .rows_per_expert = padded_rows,
                    .cols = cols,
                    .weight = w_buf,
                    .scales = s_buf,
                };
            }

            fn queueStackedHint8(self: *@This(), prefixes: []const []const u8, rows_list: []const usize, cols: usize) !StackedHint8Bank {
                std.debug.assert(prefixes.len > 0 and prefixes.len <= 4 and prefixes.len == rows_list.len);
                const num_blocks = cols / HINT8_BLOCK_SIZE;
                var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
                var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
                var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
                var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

                var total_w_bytes: usize = 0;
                var total_s_bytes: usize = 0;
                for (rows_list, 0..) |r, i| {
                    slice_rows[i] = r;
                    weight_offsets[i] = @intCast(total_w_bytes);
                    total_w_bytes += r * cols * @sizeOf(i8);

                    const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
                    scale_offsets[i] = @intCast(s_off);
                    scale_elem_offsets[i] = s_off / @sizeOf(f32);
                    total_s_bytes = s_off + r * @sizeOf(f32);
                }

                var w_buf = try self.dev.allocSharedLongLived(total_w_bytes);
                errdefer w_buf.deinit();
                var s_buf = try self.dev.allocSharedLongLived(total_s_bytes);
                errdefer s_buf.deinit();

                const w_bytes = try w_buf.asBytesMut();
                const s_bytes = try s_buf.asBytesMut();
                @memset(s_bytes, 0);

                var nb: [128]u8 = undefined;
                for (prefixes, 0..) |pfx, i| {
                    try self.queueIntoPtr(std.fmt.bufPrint(&nb, "{s}.weight", .{pfx}) catch unreachable, .i8, w_bytes, weight_offsets[i]);
                    try self.queueIntoPtr(std.fmt.bufPrint(&nb, "{s}.scales", .{pfx}) catch unreachable, .f32, s_bytes, scale_offsets[i]);
                }

                return .{
                    .weights = w_buf,
                    .scales = s_buf,
                    .num_slices = prefixes.len,
                    .cols = cols,
                    .num_blocks = num_blocks,
                    .slice_rows = slice_rows,
                    .weight_offsets = weight_offsets,
                    .scale_offsets = scale_offsets,
                    .scale_elem_offsets = scale_elem_offsets,
                };
            }

            fn queueHc(self: *@This(), prefix: []const u8, c: *const Qwen4Config, use_combine: bool) !MetalHcWeights {
                var nb: [128]u8 = undefined;
                const hc_dim = c.hcDim();
                const down_rows = c.hc_lowrank + (if (use_combine) c.hc_count else 0);
                const padded_down_rows = alignUp(down_rows, 64);
                var norm = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.hc_norm", .{prefix}) catch unreachable, .bf16);
                errdefer norm.deinit();
                var down = try self.queueHint8Padded(std.fmt.bufPrint(&nb, "{s}.down", .{prefix}) catch unreachable, down_rows, padded_down_rows, hc_dim);
                errdefer down.deinit();
                const up = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.up", .{prefix}) catch unreachable, 1, hc_dim, c.hc_lowrank);
                return .{
                    .hc_norm = norm,
                    .down = down,
                    .logical_down_rows = down_rows,
                    .up = up,
                    .use_combine = use_combine,
                };
            }

            fn queueLayer(self: *@This(), prefix: []const u8, c: *const Qwen4Config, lt: config_mod.LayerType) !MetalLayerWeights {
                var nb: [128]u8 = undefined;
                const d = c.hidden_size;
                var attn_hc = try self.queueHc(std.fmt.bufPrint(&nb, "{s}.attn_hc", .{prefix}) catch unreachable, c, true);
                errdefer attn_hc.deinit();

                var attn: MetalLayerAttnWeights = switch (lt) {
                    .linear_attention => blk: {
                        var p0: [128]u8 = undefined;
                        var p1: [128]u8 = undefined;
                        var p2: [128]u8 = undefined;
                        var p3: [128]u8 = undefined;
                        const s0 = std.fmt.bufPrint(&p0, "{s}.gdn.qkv", .{prefix}) catch unreachable;
                        const s1 = std.fmt.bufPrint(&p1, "{s}.gdn.z", .{prefix}) catch unreachable;
                        const s2 = std.fmt.bufPrint(&p2, "{s}.gdn.b", .{prefix}) catch unreachable;
                        const s3 = std.fmt.bufPrint(&p3, "{s}.gdn.a", .{prefix}) catch unreachable;
                        var in_bank = try self.queueStackedHint8(
                            &.{ s0, s1, s2, s3 },
                            &.{ c.gdnConvDim(), c.gdnValueDim(), c.linear_num_value_heads, c.linear_num_value_heads },
                            d,
                        );
                        errdefer in_bank.deinit();
                        var conv1d = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.conv1d", .{prefix}) catch unreachable);
                        errdefer conv1d.deinit();
                        var dt_bias = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.dt_bias", .{prefix}) catch unreachable);
                        errdefer dt_bias.deinit();
                        var a_log = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.a_log", .{prefix}) catch unreachable);
                        errdefer a_log.deinit();
                        var norm = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.norm", .{prefix}) catch unreachable);
                        errdefer norm.deinit();
                        const out = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.gdn.out", .{prefix}) catch unreachable, 1, d, c.gdnValueDim());
                        break :blk .{ .linear_attention = .{
                            .in_proj_bank = in_bank,
                            .conv1d_weight = conv1d,
                            .dt_bias = dt_bias,
                            .a_log = a_log,
                            .norm_weight = norm,
                            .out_proj = out,
                        } };
                    },
                    .full_attention => blk: {
                        var p0: [128]u8 = undefined;
                        var p1: [128]u8 = undefined;
                        var p2: [128]u8 = undefined;
                        var p3: [128]u8 = undefined;
                        const s0 = std.fmt.bufPrint(&p0, "{s}.attn.q", .{prefix}) catch unreachable;
                        const s1 = std.fmt.bufPrint(&p1, "{s}.attn.k", .{prefix}) catch unreachable;
                        const s2 = std.fmt.bufPrint(&p2, "{s}.attn.v", .{prefix}) catch unreachable;
                        const s3 = std.fmt.bufPrint(&p3, "{s}.attn.idx_qk", .{prefix}) catch unreachable;
                        var qkv_bank = try self.queueStackedHint8(
                            &.{ s0, s1, s2, s3 },
                            &.{ c.qProjOutDim(), c.kvDim(), c.kvDim(), c.indexerProjOutDim() },
                            d,
                        );
                        errdefer qkv_bank.deinit();
                        var o = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.attn.o", .{prefix}) catch unreachable, 1, d, c.qDim());
                        errdefer o.deinit();
                        var qn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.q_norm", .{prefix}) catch unreachable, .bf16);
                        errdefer qn.deinit();
                        var kn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.k_norm", .{prefix}) catch unreachable, .bf16);
                        errdefer kn.deinit();
                        var iqn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.idx_qn", .{prefix}) catch unreachable, .bf16);
                        errdefer iqn.deinit();
                        const ikn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.idx_kn", .{prefix}) catch unreachable, .bf16);
                        break :blk .{ .full_attention = .{
                            .qkv_idx_bank = qkv_bank,
                            .o_proj = o,
                            .q_norm = qn,
                            .k_norm = kn,
                            .indexer_q_norm = iqn,
                            .indexer_k_norm = ikn,
                        } };
                    },
                };
                errdefer attn.deinit();

                var mlp_hc = try self.queueHc(std.fmt.bufPrint(&nb, "{s}.mlp_hc", .{prefix}) catch unreachable, c, true);
                errdefer mlp_hc.deinit();

                var gate = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.moe.gate", .{prefix}) catch unreachable, .bf16);
                errdefer gate.deinit();
                var eg = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate", .{prefix}) catch unreachable, c.num_experts, c.moe_intermediate_size, d);
                errdefer eg.deinit();
                var eu = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.exp_up", .{prefix}) catch unreachable, c.num_experts, c.moe_intermediate_size, d);
                errdefer eu.deinit();
                var ed = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.exp_down", .{prefix}) catch unreachable, c.num_experts, d, c.moe_intermediate_size);
                errdefer ed.deinit();

                var sp0: [128]u8 = undefined;
                var sp1: [128]u8 = undefined;
                const sh_g = std.fmt.bufPrint(&sp0, "{s}.moe.sh_gate", .{prefix}) catch unreachable;
                const sh_u = std.fmt.bufPrint(&sp1, "{s}.moe.sh_up", .{prefix}) catch unreachable;
                var sh_gu = try self.queueStackedHint8(
                    &.{ sh_g, sh_u },
                    &.{ c.shared_expert_intermediate_size, c.shared_expert_intermediate_size },
                    d,
                );
                errdefer sh_gu.deinit();
                var sd = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.sh_down", .{prefix}) catch unreachable, 1, d, c.shared_expert_intermediate_size);
                errdefer sd.deinit();
                const seg = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.moe.sh_egate", .{prefix}) catch unreachable, .bf16);

                return .{
                    .attn_hc = attn_hc,
                    .attn = attn,
                    .mlp_hc = mlp_hc,
                    .moe = .{
                        .router_gate = gate,
                        .experts_gate = eg,
                        .experts_up = eu,
                        .experts_down = ed,
                        .shared_gate_up_bank = sh_gu,
                        .shared_down = sd,
                        .shared_expert_gate = seg,
                    },
                };
            }
        };

        var loader = Loader{
            .alloc = allocator,
            .dev = device,
            .file = &rfrt,
            .jobs = &jobs,
            .zone0_mmap = zone0_mmap,
            .zone0_base = zone0_base,
        };

        var embed = try loader.queueAffine("embed_tokens", cfg.vocab_size, cfg.hidden_size);
        errdefer embed.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        var pfx_buf: [32]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const pfx = std.fmt.bufPrint(&pfx_buf, "L{d}", .{li}) catch unreachable;
            layers[li] = try loader.queueLayer(pfx, &cfg, cfg.layer_types[li]);
            built += 1;
        }

        var ple: ?MetalPleWeights = null;
        errdefer if (ple) |*p| p.deinit();
        if (cfg.has_ple) {
            var kv_bank = try loader.queueStackedHint8(
                &.{ "ple.key_proj", "ple.value_proj" },
                &.{ cfg.hcDim(), cfg.hidden_size },
                cfg.ple_embed_dim,
            );
            errdefer kv_bank.deinit();
            var nk = try loader.queueBuf("ple.norm_key", .bf16);
            errdefer nk.deinit();
            var nq = try loader.queueBuf("ple.norm_query", .bf16);
            errdefer nq.deinit();
            var nc = try loader.queueBuf("ple.norm_conv", .bf16);
            errdefer nc.deinit();
            const cw = try loader.queueBuf("ple.conv1d", .bf16);
            ple = .{
                .kv_bank = kv_bank,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try loader.queueHc("hc_mixer", &cfg, false);
        errdefer hc_mixer.deinit();

        var lm_head: ?MetalHint8Weight = null;
        errdefer if (lm_head) |*lm| lm.deinit();
        if (!cfg.tie_word_embeddings) {
            lm_head = try loader.queueHint8("lm_head", 1, cfg.vocab_size, cfg.hidden_size);
        }

        var mtp: ?MetalMtpWeights = null;
        errdefer if (mtp) |*m| m.deinit();
        const want_mtp = switch (opts.mtp_policy) {
            .always => true,
            .only_if_no_dflash2 => !cfg.has_dflash2,
            .never => false,
        };
        if (want_mtp and cfg.has_mtp and rfrt.find("mtp.pre_fc_norm_emb") != null) {
            var pne = try loader.queueBuf("mtp.pre_fc_norm_emb", .bf16);
            errdefer pne.deinit();
            var pnh = try loader.queueBuf("mtp.pre_fc_norm_hid", .bf16);
            errdefer pnh.deinit();
            var fe = try loader.queueHint8("mtp.fc_emb", 1, cfg.hidden_size, cfg.hidden_size);
            errdefer fe.deinit();
            var fh = try loader.queueHint8("mtp.fc_hid", 1, cfg.hidden_size, cfg.hidden_size);
            errdefer fh.deinit();
            var ml = try loader.queueLayer("mtp.L0", &cfg, .full_attention);
            errdefer ml.deinit();
            const mm = try loader.queueHc("mtp.hc_mixer", &cfg, false);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .body = .{ .hint8 = .{
                    .fc_embedding = fe,
                    .fc_hidden = fh,
                    .layer = ml,
                    .hc_mixer = mm,
                } },
            };
        }

        var vis: ?qwen38.vision.Qwen38VisionMetalWeights = null;
        errdefer if (vis) |*v| v.deinit();
        if (cfg.has_vision and rfrt.find("vision.patch_embed.w") != null) {
            var vw = try qwen38.vision.Qwen38VisionMetalWeights.allocEmptyShared(allocator, device, cfg.vision_config, .f16);
            errdefer vw.deinit();
            const vbytes = try vw.buf.?.asBytesMut();

            try loader.queueIntoPtr("vision.patch_embed.w", .f16, vbytes, vw.patch_embed_weight_off);
            try loader.queueIntoPtr("vision.patch_embed.b", .f32, vbytes, vw.patch_embed_bias_off);
            try loader.queueIntoPtr("vision.pos_embed", .f32, vbytes, vw.pos_embed_off);
            var vb: [128]u8 = undefined;
            for (vw.block_offsets, 0..) |off, bi| {
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, .f32, vbytes, off.norm1_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, .f32, vbytes, off.norm1_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, .f16, vbytes, off.qkv_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, .f32, vbytes, off.qkv_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, .f16, vbytes, off.proj_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, .f32, vbytes, off.proj_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, .f32, vbytes, off.norm2_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, .f32, vbytes, off.norm2_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, .f16, vbytes, off.fc1_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, .f32, vbytes, off.fc1_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, .f16, vbytes, off.fc2_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, .f32, vbytes, off.fc2_bias);
            }
            try loader.queueIntoPtr("vision.merger.norm.w", .f32, vbytes, vw.merger_norm_weight_off);
            try loader.queueIntoPtr("vision.merger.norm.b", .f32, vbytes, vw.merger_norm_bias_off);
            try loader.queueIntoPtr("vision.merger.fc1.w", .f16, vbytes, vw.merger_fc1_weight_off);
            try loader.queueIntoPtr("vision.merger.fc1.b", .f32, vbytes, vw.merger_fc1_bias_off);
            try loader.queueIntoPtr("vision.merger.fc2.w", .f16, vbytes, vw.merger_fc2_weight_off);
            try loader.queueIntoPtr("vision.merger.fc2.b", .f32, vbytes, vw.merger_fc2_bias_off);
            vis = vw;
        }

        // Execute remaining copy/conversion jobs (stacked/padded/vision/norm buffers) across 8 parallel threads!
        // When Zone 0 is mmap'd, copies come straight from `zone0_mmap` with zero `pread` syscalls.
        var next_job = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const WorkerCtx = struct {
            fd: std.posix.fd_t,
            jobs: []const ReadJob,
            next_job: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),
            zone0_map: ?[]align(std.heap.page_size_min) u8 = null,
            zone0_base: u64 = 0,

            fn dropCopiedInteriorPages(zm: []align(std.heap.page_size_min) u8, rel: usize, byte_len: usize) void {
                const page_sz = std.heap.pageSize();
                const adv_start = std.mem.alignForward(usize, rel, page_sz);
                const adv_end = (rel + byte_len) & ~(page_sz - 1);
                if (adv_end > adv_start) {
                    _ = std.c.madvise(
                        @ptrCast(@alignCast(zm.ptr + adv_start)),
                        adv_end - adv_start,
                        std.c.MADV.DONTNEED,
                    );
                }
            }

            fn run(ctx: *@This()) void {
                while (true) {
                    const idx = ctx.next_job.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len) break;
                    if (ctx.failed.load(.monotonic)) break;
                    const job = ctx.jobs[idx];
                    var mapped_rel: usize = 0;
                    const mapped_src: ?[]const u8 = if (ctx.zone0_map) |zm| blk: {
                        if (job.file_offset >= ctx.zone0_base) {
                            const rel: usize = @intCast(job.file_offset - ctx.zone0_base);
                            if (rel + job.byte_len <= zm.len) {
                                mapped_rel = rel;
                                break :blk zm[rel .. rel + job.byte_len];
                            }
                        }
                        break :blk null;
                    } else null;

                    if (job.convert_bf16_to_f32) {
                        const f32_ptr = job.dst_f32_ptr.?;
                        const numel = job.byte_len / 2;
                        if (mapped_src) |ms| {
                            const src_u16: [*]const u16 = @ptrCast(@alignCast(ms.ptr));
                            for (0..numel) |i| {
                                f32_ptr[i] = config_mod.bf16ToF32(src_u16[i]);
                            }
                            if (ctx.zone0_map) |zm| dropCopiedInteriorPages(zm, mapped_rel, job.byte_len);
                        } else {
                            const dst_bytes: [*]u8 = @ptrCast(f32_ptr);
                            const tmp_slice = dst_bytes[job.byte_len .. job.byte_len * 2];
                            preadAll(ctx.fd, job.file_offset, tmp_slice) catch {
                                ctx.failed.store(true, .monotonic);
                                return;
                            };
                            const src_u16: [*]const u16 = @ptrCast(@alignCast(tmp_slice.ptr));
                            for (0..numel) |i| {
                                f32_ptr[i] = config_mod.bf16ToF32(src_u16[i]);
                            }
                        }
                    } else if (mapped_src) |ms| {
                        @memcpy(job.dst_ptr[0..job.byte_len], ms);
                        if (ctx.zone0_map) |zm| dropCopiedInteriorPages(zm, mapped_rel, job.byte_len);
                    } else {
                        preadAll(ctx.fd, job.file_offset, job.dst_ptr[0..job.byte_len]) catch {
                            ctx.failed.store(true, .monotonic);
                            return;
                        };
                    }
                }
            }
        };

        var wctx = WorkerCtx{
            .fd = rfrt.file.handle,
            .jobs = jobs.items,
            .next_job = &next_job,
            .failed = &failed,
            .zone0_map = if (zone0_mmap) |zm| zm else null,
            .zone0_base = zone0_base,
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
            if (failed.load(.monotonic)) return error.TruncatedFile;
        }

        // Zone 1 (Engram tables): CPU mmap + automatic zero-copy GPU buffer when UMA working set has >= 24 GiB headroom!
        var engram_mmap: ?Qwen4EngramMmap = null;
        errdefer if (engram_mmap) |*m| m.deinit();
        var engram_gpu_buf: ?Buffer = null;
        errdefer if (engram_gpu_buf) |*b| b.deinit();
        const wired_lim = device.wiredLimitBytes();
        const effective_cap = if (wired_lim > 0)
            @min(device.info.recommended_max_working_set_size, wired_lim)
        else
            device.info.recommended_max_working_set_size;
        const headroom_bytes: u64 = 24 * 1024 * 1024 * 1024;
        if (cfg.has_ple) {
            engram_mmap = try Qwen4EngramMmap.init(&rfrt);
            const mm = &engram_mmap.?;
            var base_gpu_bytes: u64 = embed.gpuBytes() + hc_mixer.gpuBytes();
            for (layers) |*l| base_gpu_bytes += l.gpuBytes();
            if (ple) |*p| base_gpu_bytes += p.gpuBytes();
            if (lm_head) |*lm| base_gpu_bytes += lm.gpuBytes();
            if (mtp) |*m| base_gpu_bytes += m.gpuBytes();
            if (vis) |*v| base_gpu_bytes += v.totalWeightBytes();
            const engram_bytes: u64 = @intCast(mm.mapping.len);
            if (engram_bytes <= device.info.max_buffer_length and
                effective_cap >= base_gpu_bytes +| engram_bytes +| headroom_bytes)
            {
                engram_gpu_buf = device.allocSharedNoCopy(@constCast(mm.mapping.ptr), mm.mapping.len) catch null;
                if (engram_gpu_buf != null) {
                    // Metal wires the entire mapping, unlike sparse CPU lookups.
                    _ = std.c.madvise(@constCast(mm.mapping.ptr), mm.mapping.len, std.c.MADV.NORMAL);
                }
            }
        }

        // Avoid competing with the synchronous copy jobs for disk bandwidth.
        const prefetch = if (zone0_mmap != null and effective_cap >= zone0_mmap.?.len +| headroom_bytes)
            ExpertPrefetch.start(allocator, layers)
        else
            null;
        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .vision = vis,
            .zone0_mmap = zone0_mmap,
            .expert_prefetch = prefetch,
            .engram_gpu_buf = engram_gpu_buf,
            .engram_mmap = engram_mmap,
            .engram_rfrt = if (cfg.has_ple) rfrt else blk: {
                rfrt.deinit();
                break :blk null;
            },
            .engram_hash_spec = if (cfg.has_ple) config_mod.EngramHashSpec.init(&cfg, 0) else null,
        };
    }
};

fn preadAll(fd: std.posix.fd_t, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), dst.len - done);
        const rc = std.c.pread(fd, dst[done..].ptr, want, @intCast(offset + done));
        if (rc <= 0) return error.TruncatedFile;
        done += @intCast(rc);
    }
}

fn allocSharedCopy(device: *Device, src: []const u8) MetalError!Buffer {
    var buf = try device.allocShared(src.len);
    errdefer buf.deinit();
    const dst = try buf.asBytesMut();
    @memcpy(dst, src);
    return buf;
}

fn allocSharedBf16FromF32(device: *Device, src: []const f32) MetalError!Buffer {
    var buf = try device.allocShared(src.len * @sizeOf(u16));
    errdefer buf.deinit();
    const dst_bytes = try buf.asBytesMut();
    const dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst_bytes));
    for (src, 0..) |v, i| dst[i] = config_mod.f32ToBf16(v);
    return buf;
}

fn uploadHcFromHost(device: *Device, hc: *const config_mod.HcHostWeights) MetalError!MetalHcWeights {
    var norm = try allocSharedBf16FromF32(device, hc.hc_norm);
    errdefer norm.deinit();
    const logical_down = hc.input_mix_weight_down.rows_per_expert;
    const padded_down = alignUp(logical_down, 64);
    var down = try MetalHint8Weight.uploadFromHostPadded(device, &hc.input_mix_weight_down, padded_down);
    errdefer down.deinit();
    const up = try MetalHint8Weight.uploadFromHost(device, &hc.input_mix_weight_up);
    return .{
        .hc_norm = norm,
        .down = down,
        .logical_down_rows = logical_down,
        .up = up,
        .use_combine = hc.use_combine,
    };
}

fn uploadLayerFromHost(device: *Device, hl: *const config_mod.Qwen4LayerHostWeights) MetalError!MetalLayerWeights {
    var attn_hc = try uploadHcFromHost(device, &hl.attn_hc);
    errdefer attn_hc.deinit();

    var attn: MetalLayerAttnWeights = switch (hl.attn) {
        .linear_attention => |*gw| blk: {
            var in_bank = try StackedHint8Bank.uploadFromHost(device, &.{
                &gw.in_proj_qkv,
                &gw.in_proj_z,
                &gw.in_proj_b,
                &gw.in_proj_a,
            });
            errdefer in_bank.deinit();
            var conv1d = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.conv1d_weight));
            errdefer conv1d.deinit();
            var dt_bias = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.dt_bias));
            errdefer dt_bias.deinit();
            var a_log = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.a_log));
            errdefer a_log.deinit();
            var norm = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.norm_weight));
            errdefer norm.deinit();
            const out = try MetalHint8Weight.uploadFromHost(device, &gw.out_proj);
            break :blk .{ .linear_attention = .{
                .in_proj_bank = in_bank,
                .conv1d_weight = conv1d,
                .dt_bias = dt_bias,
                .a_log = a_log,
                .norm_weight = norm,
                .out_proj = out,
            } };
        },
        .full_attention => |*aw| blk: {
            var qkv_bank = try StackedHint8Bank.uploadFromHost(device, &.{
                &aw.q_proj,
                &aw.k_proj,
                &aw.v_proj,
                &aw.indexer_qk_proj,
            });
            errdefer qkv_bank.deinit();
            var o = try MetalHint8Weight.uploadFromHost(device, &aw.o_proj);
            errdefer o.deinit();
            var qn = try allocSharedBf16FromF32(device, aw.q_norm);
            errdefer qn.deinit();
            var kn = try allocSharedBf16FromF32(device, aw.k_norm);
            errdefer kn.deinit();
            var iqn = try allocSharedBf16FromF32(device, aw.indexer_q_norm);
            errdefer iqn.deinit();
            const ikn = try allocSharedBf16FromF32(device, aw.indexer_k_norm);
            break :blk .{ .full_attention = .{
                .qkv_idx_bank = qkv_bank,
                .o_proj = o,
                .q_norm = qn,
                .k_norm = kn,
                .indexer_q_norm = iqn,
                .indexer_k_norm = ikn,
            } };
        },
    };
    errdefer attn.deinit();

    var mlp_hc = try uploadHcFromHost(device, &hl.mlp_hc);
    errdefer mlp_hc.deinit();

    var gate = try allocSharedBf16FromF32(device, hl.moe.router_gate);
    errdefer gate.deinit();
    var eg = try MetalHint8Weight.uploadFromHost(device, &hl.moe.experts_gate);
    errdefer eg.deinit();
    var eu = try MetalHint8Weight.uploadFromHost(device, &hl.moe.experts_up);
    errdefer eu.deinit();
    var ed = try MetalHint8Weight.uploadFromHost(device, &hl.moe.experts_down);
    errdefer ed.deinit();
    var sh_gu = try StackedHint8Bank.uploadFromHost(device, &.{ &hl.moe.shared_gate, &hl.moe.shared_up });
    errdefer sh_gu.deinit();
    var sd = try MetalHint8Weight.uploadFromHost(device, &hl.moe.shared_down);
    errdefer sd.deinit();
    const seg = try allocSharedBf16FromF32(device, hl.moe.shared_expert_gate);

    return .{
        .attn_hc = attn_hc,
        .attn = attn,
        .mlp_hc = mlp_hc,
        .moe = .{
            .router_gate = gate,
            .experts_gate = eg,
            .experts_up = eu,
            .experts_down = ed,
            .shared_gate_up_bank = sh_gu,
            .shared_down = sd,
            .shared_expert_gate = seg,
        },
    };
}
