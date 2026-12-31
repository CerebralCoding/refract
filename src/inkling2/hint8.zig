const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const config_mod = @import("config.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BufferBinding = metal.BufferBinding;
const BytesBinding = metal.BytesBinding;
const MetalError = core.MetalError;
const Inkling2Config = config_mod.Inkling2Config;

pub const INKLING2_HINT8_METALLIB_BYTES: []const u8 = @embedFile("inkling2_hint8_metallib");

pub const HINT8_SEED: u32 = 0x5245_4652;
pub const HINT8_BLOCK_SIZE: usize = 256;
pub const HINT8_SLICE_ALIGN: usize = 256;

pub fn activationBytesPerColumn(max_m: usize, supports_nax: bool) usize {
    if (!supports_nax) return max_m * @sizeOf(f32);
    const padded_rows: usize = if (max_m <= 16) 16 else 32;
    return @max(max_m, padded_rows * @sizeOf(f16));
}

/// Dense weight quantization mode for Inkling-2 (`--quant`).
pub const DenseQuantMode = enum(u8) {
    bf16 = 0,
    hint8_pc = 1,
    hint8_b256 = 2,

    pub fn parse(s: []const u8) ?DenseQuantMode {
        if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "none")) return .bf16;
        if (std.mem.eql(u8, s, "hint8") or std.mem.eql(u8, s, "hint8-pc") or std.mem.eql(u8, s, "hint8_pc")) return .hint8_pc;
        if (std.mem.eql(u8, s, "hint8-b256") or std.mem.eql(u8, s, "hint8_b256")) return .hint8_b256;
        return null;
    }

    pub fn name(self: DenseQuantMode) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .hint8_pc => "hint8-pc",
            .hint8_b256 => "hint8-b256",
        };
    }

    pub fn isHint8(self: DenseQuantMode) bool {
        return self != .bf16;
    }

    pub fn isPerChannel(self: DenseQuantMode) bool {
        return self == .hint8_pc;
    }
};

// ---------------------------------------------------------------------------
// Metal 4 Parameter ABIs (matching kernels/hint8.metal)
// ---------------------------------------------------------------------------

pub const ConvertHint8Params = extern struct {
    rows: u32,
    cols: u32,
    num_blocks: u32,
    seed: u32 = HINT8_SEED,
};

pub const LinearHint8Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_blocks: u32,
    flags: u32 = 0, // bit 0: has_bias, bit 1: x_padded_m16
    seed: u32 = HINT8_SEED,
    softcap: f32 = 0.0,
    _pad0: u32 = 0,
};

pub const StackedHint8Params = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    num_slices: u32,
    slice_rows: [4]u32,
    scale_offsets: [4]u32,
    flags: u32 = 0, // bit 0: contiguous_out, bit 1: padded input, bit 2: BF16 output
    seed: u32 = HINT8_SEED,
    softcap: f32 = 0,
    _pad1: u32 = 0,
};

pub const LmHeadArgmaxHint8Params = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    num_blocks: u32,
    num_tgs_per_row: u32,
    flags: u32 = 0,
    out_tok_offset: u32 = 0,
    softcap: f32 = 0.0,
    mask: config_mod.OutputTokenMask = .{},
};

pub const LmHeadTopkStatsHint8Params = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    num_tiles_n: u32,
    flags: u32 = 0,
    inv_temp: f32 = 1.0,
    softcap: f32 = 0.0,
    mask: config_mod.OutputTokenMask = .{},
    suppressed_logit: f32 = config_mod.OutputTokenMask.suppressed_logit,
};

pub const LmHeadTopkFromTilesStatsHint8Params = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_tiles_n: u32,
    tile_n: u32,
    inv_temp: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const LmHeadTopKHint8Params = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    num_tgs_per_row: u32,
    top_k: u32,
    flags: u32 = 0,
};

pub const VisionLnFwhtParams = extern struct {
    n_tokens: u32,
    dim: u32,
    num_blocks: u32,
    seed: u32 = HINT8_SEED,
    eps: f32 = 1e-5,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const VisionQkvRopeParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    m_pad: u32,
    grid_w: u32,
    flags: u32 = 1,
    neg_log2_theta_div16: f32,
    inv_freq_step: f32,
};

pub const VisionSdpaHmParams = extern struct {
    n_tokens: u32,
    n_tokens_pad: u32,
    num_heads: u32,
    head_dim: u32,
};

pub const VisionMergeLsFwhtParams = extern struct {
    grid_h: u32,
    grid_w: u32,
    merge: u32,
    hidden: u32,
    num_blocks: u32,
    seed: u32 = HINT8_SEED,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(ConvertHint8Params) == 16);
    std.debug.assert(@sizeOf(LinearHint8Params) == 32);
    std.debug.assert(@sizeOf(StackedHint8Params) == 64);
    std.debug.assert(@sizeOf(LmHeadArgmaxHint8Params) == 44);
    std.debug.assert(@sizeOf(LmHeadTopkStatsHint8Params) == 44);
    std.debug.assert(@sizeOf(LmHeadTopkFromTilesStatsHint8Params) == 32);
    std.debug.assert(@sizeOf(VisionLnFwhtParams) == 32);
    std.debug.assert(@sizeOf(VisionQkvRopeParams) == 32);
    std.debug.assert(@sizeOf(VisionSdpaHmParams) == 16);
    std.debug.assert(@sizeOf(VisionMergeLsFwhtParams) == 32);
}

// ---------------------------------------------------------------------------
// CPU Reference Math & Oracle Helpers (exact parity with kernels/hint8.metal)
// ---------------------------------------------------------------------------

pub fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

pub fn hadamardSignF32(col: u32, seed: u32) f32 {
    var h: u32 = (col ^ seed) *% 0x9E37_79B1;
    h ^= h >> 16;
    h *%= 0x85EB_CA6B;
    h ^= h >> 13;
    return if ((h & 1) != 0) -1.0 else 1.0;
}

pub fn fwht256InPlace(buf: *[HINT8_BLOCK_SIZE]f32) void {
    var half: usize = 1;
    while (half < HINT8_BLOCK_SIZE) : (half <<= 1) {
        const step = half << 1;
        var base: usize = 0;
        while (base < HINT8_BLOCK_SIZE) : (base += step) {
            for (0..half) |j| {
                const a = buf[base + j];
                const b = buf[base + j + half];
                buf[base + j] = a + b;
                buf[base + j + half] = a - b;
            }
        }
    }
    for (buf) |*v| v.* *= 0.0625;
}

pub fn roundToNearestEvenI8(x: f32) i8 {
    const r = @round(x);
    // Match IEEE-754 rint (ties to even)
    const diff = x - @floor(x);
    var v: f32 = r;
    if (diff == 0.5) {
        const fl = @floor(x);
        const fl_i: i64 = @intFromFloat(fl);
        v = if ((fl_i & 1) == 0) fl else fl + 1.0;
    }
    const clamped = std.math.clamp(v, -127.0, 127.0);
    return @intFromFloat(clamped);
}

pub fn safeInvScaleI8(amax: f32) f32 {
    if (amax > 0.0 and std.math.isFinite(amax)) {
        return 127.0 / @max(amax, 1e-20);
    }
    return 0.0;
}

/// CPU reference HINT8-PC packer (`[rows, cols]` f32 -> `i8 [rows, cols]` + `f32 [rows]`).
pub fn packHint8PcCpu(
    allocator: std.mem.Allocator,
    src_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) !struct { weights: []i8, scales: []f32 } {
    std.debug.assert(cols % HINT8_BLOCK_SIZE == 0);
    std.debug.assert(src_f32.len == rows * cols);
    const num_blocks = cols / HINT8_BLOCK_SIZE;
    const weights = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(weights);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const rot = try allocator.alloc(f32, cols);
    defer allocator.free(rot);

    var blk: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..rows) |r| {
        const base = r * cols;
        var amax: f32 = 0.0;
        for (0..num_blocks) |g| {
            const cb = g * HINT8_BLOCK_SIZE;
            for (0..HINT8_BLOCK_SIZE) |j| {
                blk[j] = src_f32[base + cb + j] * hadamardSignF32(@intCast(cb + j), seed);
            }
            fwht256InPlace(&blk);
            for (0..HINT8_BLOCK_SIZE) |j| {
                rot[cb + j] = blk[j];
                amax = @max(amax, @abs(blk[j]));
            }
        }
        const scale: f32 = if (amax > 0.0 and std.math.isFinite(amax)) amax / 127.0 else 0.0;
        const inv = safeInvScaleI8(amax);
        scales[r] = scale;
        for (0..cols) |c| {
            weights[base + c] = roundToNearestEvenI8(rot[c] * inv);
        }
    }
    return .{ .weights = weights, .scales = scales };
}

/// CPU reference HINT8-B256 packer (`[rows, cols]` f32 -> `i8 [rows, cols]` + block-major `f32 [cols/256, rows]`).
pub fn packHint8B256Cpu(
    allocator: std.mem.Allocator,
    src_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) !struct { weights: []i8, scales: []f32 } {
    std.debug.assert(cols % HINT8_BLOCK_SIZE == 0);
    std.debug.assert(src_f32.len == rows * cols);
    const num_blocks = cols / HINT8_BLOCK_SIZE;
    const weights = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(weights);
    const scales = try allocator.alloc(f32, num_blocks * rows);
    errdefer allocator.free(scales);

    var blk: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..rows) |r| {
        const base = r * cols;
        for (0..num_blocks) |g| {
            const cb = g * HINT8_BLOCK_SIZE;
            for (0..HINT8_BLOCK_SIZE) |j| {
                blk[j] = src_f32[base + cb + j] * hadamardSignF32(@intCast(cb + j), seed);
            }
            fwht256InPlace(&blk);
            var amax: f32 = 0.0;
            for (blk) |v| amax = @max(amax, @abs(v));
            const scale: f32 = if (amax > 0.0 and std.math.isFinite(amax)) amax / 127.0 else 0.0;
            const inv = safeInvScaleI8(amax);
            scales[g * rows + r] = scale;
            for (0..HINT8_BLOCK_SIZE) |j| {
                weights[base + cb + j] = roundToNearestEvenI8(blk[j] * inv);
            }
        }
    }
    return .{ .weights = weights, .scales = scales };
}

/// Exact FP64 CPU reference for `Y = X @ dequant(W_hint8)^T` (with optional `softcap * tanh(v / softcap)`).
pub fn matmulHint8CpuOracle(
    allocator: std.mem.Allocator,
    x_f32: []const f32,
    w_i8: []const i8,
    w_scales: []const f32,
    out_f32: []f32,
    m: usize,
    n: usize,
    k: usize,
    is_per_channel: bool,
    seed: u32,
    softcap: f32,
) !void {
    std.debug.assert(k % HINT8_BLOCK_SIZE == 0);
    const num_blocks = k / HINT8_BLOCK_SIZE;
    const x_rot = try allocator.alloc(f32, m * k);
    defer allocator.free(x_rot);

    var blk: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..m) |mi| {
        for (0..num_blocks) |g| {
            const cb = g * HINT8_BLOCK_SIZE;
            for (0..HINT8_BLOCK_SIZE) |j| {
                blk[j] = x_f32[mi * k + cb + j] * hadamardSignF32(@intCast(cb + j), seed);
            }
            fwht256InPlace(&blk);
            @memcpy(x_rot[mi * k + cb ..][0..HINT8_BLOCK_SIZE], &blk);
        }
    }

    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: f64 = 0.0;
            if (is_per_channel) {
                for (0..k) |ki| {
                    acc += @as(f64, x_rot[mi * k + ki]) * @as(f64, @floatFromInt(w_i8[ni * k + ki]));
                }
                acc *= @as(f64, w_scales[ni]);
            } else {
                for (0..num_blocks) |g| {
                    const cb = g * HINT8_BLOCK_SIZE;
                    var blk_acc: f64 = 0.0;
                    for (0..HINT8_BLOCK_SIZE) |j| {
                        blk_acc += @as(f64, x_rot[mi * k + cb + j]) * @as(f64, @floatFromInt(w_i8[ni * k + cb + j]));
                    }
                    acc += blk_acc * @as(f64, w_scales[g * n + ni]);
                }
            }
            var val: f32 = @floatCast(acc);
            if (softcap > 0.0) {
                val = softcap * std.math.tanh(val / softcap);
            }
            out_f32[mi * n + ni] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// Reusable Buffer / Bank / Matrix Views (shared by target trunk, DFlash2, DSpark)
// ---------------------------------------------------------------------------

pub const BufSlice = struct {
    buf: *const Buffer,
    offset: u64 = 0,
};

pub const Hint8MatrixView = struct {
    weights: *const Buffer,
    weights_off: u64 = 0,
    scales: *const Buffer,
    scales_off: u64 = 0,
    rows: usize,
    cols: usize,
    is_per_channel: bool = true,
    seed: u32 = HINT8_SEED,

    pub fn numBlocks(self: Hint8MatrixView) usize {
        return self.cols / HINT8_BLOCK_SIZE;
    }
};

pub const Hint8BankView = struct {
    weights: *const Buffer,
    weights_off: u64 = 0,
    scales: *const Buffer,
    scales_off: u64 = 0,
    num_slices: usize,
    cols: usize,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_elem_offsets: [4]u32 = .{ 0, 0, 0, 0 },
    is_per_channel: bool = true,
    seed: u32 = HINT8_SEED,

    pub fn totalRows(self: Hint8BankView) usize {
        var s: usize = 0;
        for (0..self.num_slices) |i| s += self.slice_rows[i];
        return s;
    }

    pub fn numBlocks(self: Hint8BankView) usize {
        return self.cols / HINT8_BLOCK_SIZE;
    }

    pub fn sliceView(self: Hint8BankView, idx: usize) Hint8MatrixView {
        std.debug.assert(idx < self.num_slices);
        return .{
            .weights = self.weights,
            .weights_off = self.weights_off + self.weight_offsets[idx],
            .scales = self.scales,
            .scales_off = self.scales_off + self.scale_offsets[idx],
            .rows = self.slice_rows[idx],
            .cols = self.cols,
            .is_per_channel = self.is_per_channel,
            .seed = self.seed,
        };
    }
};

/// Standalone owning stacked HINT8 bank (1..4 slices sharing `K`), reusable by DFlash2 & DSpark.
pub const Hint8Bank = struct {
    weights: Buffer,
    scales: Buffer,
    num_slices: usize,
    cols: usize,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_elem_offsets: [4]u32 = .{ 0, 0, 0, 0 },
    is_per_channel: bool = true,
    seed: u32 = HINT8_SEED,

    pub fn planBankOffsets(
        cols: usize,
        rows: []const usize,
        is_per_channel: bool,
    ) struct {
        weight_bytes: usize,
        scale_bytes: usize,
        slice_rows: [4]usize,
        weight_offsets: [4]u64,
        scale_offsets: [4]u64,
        scale_elem_offsets: [4]u32,
    } {
        std.debug.assert(rows.len >= 1 and rows.len <= 4);
        std.debug.assert(cols % HINT8_BLOCK_SIZE == 0);
        const num_blocks = cols / HINT8_BLOCK_SIZE;
        var sr: [4]usize = .{ 0, 0, 0, 0 };
        var wo: [4]u64 = .{ 0, 0, 0, 0 };
        var so: [4]u64 = .{ 0, 0, 0, 0 };
        var seo: [4]u32 = .{ 0, 0, 0, 0 };

        var w_off: usize = 0;
        var s_off: usize = 0;
        for (rows, 0..) |r, i| {
            sr[i] = r;
            wo[i] = @intCast(w_off);
            w_off += r * cols; // cols % 256 == 0 => every slice weight offset is 256B-aligned!

            s_off = alignUp(s_off, HINT8_SLICE_ALIGN);
            so[i] = @intCast(s_off);
            seo[i] = @intCast(s_off / @sizeOf(f32));
            const s_elems = if (is_per_channel) r else num_blocks * r;
            s_off += s_elems * @sizeOf(f32);
        }
        return .{
            .weight_bytes = w_off,
            .scale_bytes = alignUp(s_off, HINT8_SLICE_ALIGN),
            .slice_rows = sr,
            .weight_offsets = wo,
            .scale_offsets = so,
            .scale_elem_offsets = seo,
        };
    }

    pub fn view(self: *const Hint8Bank) Hint8BankView {
        return .{
            .weights = &self.weights,
            .weights_off = 0,
            .scales = &self.scales,
            .scales_off = 0,
            .num_slices = self.num_slices,
            .cols = self.cols,
            .slice_rows = self.slice_rows,
            .weight_offsets = self.weight_offsets,
            .scale_offsets = self.scale_offsets,
            .scale_elem_offsets = self.scale_elem_offsets,
            .is_per_channel = self.is_per_channel,
            .seed = self.seed,
        };
    }

    pub fn deinit(self: *Hint8Bank) void {
        self.scales.deinit();
        self.weights.deinit();
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Inkling-2-Mini Compact Consolidated HINT8 Weights
// ---------------------------------------------------------------------------

pub const Hint8MatrixOffsets = struct {
    w_off: u64 = 0,
    s_off: u64 = 0,
    rows: usize = 0,
    cols: usize = 0,
};

pub const Hint8BankOffsets = struct {
    w_off: u64 = 0,
    s_off: u64 = 0,
    num_slices: usize = 0,
    cols: usize = 0,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_elem_offsets: [4]u32 = .{ 0, 0, 0, 0 },
};

pub const Hint8LayerBanks = struct {
    /// Stacked `[q_proj(3072); r_proj(384); gate_proj(3072); sink_proj(24)]`, `K = hidden_size`
    qrg_bank: Hint8BankOffsets,
    /// Stacked `[k_proj(1024); v_proj(1024)]`, `K = hidden_size`
    kv_bank: Hint8BankOffsets,
    /// Standalone `o_proj [hidden_size, q_dim]`, `K = q_dim`
    o_proj: Hint8MatrixOffsets,
};

pub const VisionHint8LayerOffsets = struct {
    q: Hint8MatrixOffsets,
    k: Hint8MatrixOffsets,
    v: Hint8MatrixOffsets,
    o: Hint8MatrixOffsets,
    fc1: Hint8MatrixOffsets,
    fc2: Hint8MatrixOffsets,
};

pub const VisionHint8Weights = struct {
    allocator: std.mem.Allocator,
    seed: u32 = HINT8_SEED,

    /// Owning consolidated `.private` buffers when GPU-quantized at load time; `null` when zero-copy mapped.
    owned_weights_buf: ?Buffer = null,
    owned_scales_buf: ?Buffer = null,
    /// When `owned_*_buf == null`, identifies the zero-copy shard buffer inside `VisionWeights.buf_views`.
    zc_buf_idx: ?u16 = null,

    layers: []VisionHint8LayerOffsets,
    proj_in: Hint8MatrixOffsets,
    proj_out: Hint8MatrixOffsets,

    pub fn totalOwnedBytes(self: *const VisionHint8Weights) u64 {
        var total: u64 = 0;
        if (self.owned_weights_buf) |*b| total += b.logical_bytes;
        if (self.owned_scales_buf) |*b| total += b.logical_bytes;
        return total;
    }

    pub fn matrixView(self: *const VisionHint8Weights, mo: Hint8MatrixOffsets, buf_views: []const Buffer) Hint8MatrixView {
        const w_buf: *const Buffer = if (self.owned_weights_buf) |*b| b else &buf_views[self.zc_buf_idx.?];
        const s_buf: *const Buffer = if (self.owned_scales_buf) |*b| b else &buf_views[self.zc_buf_idx.?];
        return .{
            .weights = w_buf,
            .weights_off = mo.w_off,
            .scales = s_buf,
            .scales_off = mo.s_off,
            .rows = mo.rows,
            .cols = mo.cols,
            .is_per_channel = true,
            .seed = self.seed,
        };
    }

    pub fn deinit(self: *VisionHint8Weights) void {
        if (self.owned_scales_buf) |*b| b.deinit();
        if (self.owned_weights_buf) |*b| b.deinit();
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

pub const Inkling2Hint8Weights = struct {
    allocator: std.mem.Allocator,
    mode: DenseQuantMode,
    seed: u32 = HINT8_SEED,

    /// Owning consolidated buffers when GPU-quantized at load time; `null` when zero-copy mapped!
    owned_weights_buf: ?Buffer = null,
    owned_scales_buf: ?Buffer = null,
    /// When `owned_*_buf == null`, identifies the zero-copy shard buffer (`0 = trunk_buf`, `>=2 = shard_bufs[idx-2]`).
    zc_buf_idx: ?u16 = null,

    layers: []Hint8LayerBanks,
    unembed: Hint8MatrixOffsets,

    pub fn isPerChannel(self: *const Inkling2Hint8Weights) bool {
        return self.mode == .hint8_pc;
    }

    pub fn totalOwnedBytes(self: *const Inkling2Hint8Weights) u64 {
        var total: u64 = 0;
        if (self.owned_weights_buf) |*b| total += b.logical_bytes;
        if (self.owned_scales_buf) |*b| total += b.logical_bytes;
        return total;
    }

    pub fn weightsBuf(self: *const Inkling2Hint8Weights, trunk_buf: *const Buffer, shard_bufs: []const Buffer) *const Buffer {
        if (self.owned_weights_buf) |*b| return b;
        const idx = self.zc_buf_idx.?;
        return if (idx == 0) trunk_buf else &shard_bufs[idx - 2];
    }

    pub fn scalesBuf(self: *const Inkling2Hint8Weights, trunk_buf: *const Buffer, shard_bufs: []const Buffer) *const Buffer {
        if (self.owned_scales_buf) |*b| return b;
        const idx = self.zc_buf_idx.?;
        return if (idx == 0) trunk_buf else &shard_bufs[idx - 2];
    }

    pub fn bankView(
        self: *const Inkling2Hint8Weights,
        bo: Hint8BankOffsets,
        trunk_buf: *const Buffer,
        shard_bufs: []const Buffer,
    ) Hint8BankView {
        return .{
            .weights = self.weightsBuf(trunk_buf, shard_bufs),
            .weights_off = bo.w_off,
            .scales = self.scalesBuf(trunk_buf, shard_bufs),
            .scales_off = bo.s_off,
            .num_slices = bo.num_slices,
            .cols = bo.cols,
            .slice_rows = bo.slice_rows,
            .weight_offsets = bo.weight_offsets,
            .scale_offsets = bo.scale_offsets,
            .scale_elem_offsets = bo.scale_elem_offsets,
            .is_per_channel = self.isPerChannel(),
            .seed = self.seed,
        };
    }

    pub fn matrixView(
        self: *const Inkling2Hint8Weights,
        mo: Hint8MatrixOffsets,
        trunk_buf: *const Buffer,
        shard_bufs: []const Buffer,
    ) Hint8MatrixView {
        return .{
            .weights = self.weightsBuf(trunk_buf, shard_bufs),
            .weights_off = mo.w_off,
            .scales = self.scalesBuf(trunk_buf, shard_bufs),
            .scales_off = mo.s_off,
            .rows = mo.rows,
            .cols = mo.cols,
            .is_per_channel = self.isPerChannel(),
            .seed = self.seed,
        };
    }

    pub fn deinit(self: *Inkling2Hint8Weights) void {
        if (self.owned_scales_buf) |*b| b.deinit();
        if (self.owned_weights_buf) |*b| b.deinit();
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Dedicated Metal 4 HINT8 Kernel Library
// ---------------------------------------------------------------------------

pub const Hint8KernelLib = struct {
    lib: Library,
    supports_nax: bool,

    // Weight conversion
    convert_bf16_to_hint8_pc: Pipeline,
    convert_bf16_to_hint8_b256: Pipeline,
    convert_hint8_pc_to_q4_0: Pipeline,
    convert_hint8_b256_to_q4_0: Pipeline,

    // Activation prep
    rotate_hint8_f32: Pipeline,
    rotate_hint8_bf16: Pipeline,
    rotate_hint8_dualfp16_f32: Pipeline,
    rotate_hint8_dualfp16_bf16: Pipeline,
    rotate_hint8_f16_f32: Pipeline,
    rotate_hint8_f16_bf16: Pipeline,
    fwht_quantize_i8_pc_f32: Pipeline,
    fwht_quantize_i8_pc_bf16: Pipeline,
    fwht_quantize_i8_b256_f32: Pipeline,
    fwht_quantize_i8_b256_bf16: Pipeline,

    // m = 1 W8A32 GEMV
    gemv_hint8_pc_prerotated_f32: Pipeline,
    gemv_hint8_pc_prerotated_bf16out: Pipeline,
    gemv_hint8_b256_prerotated_f32: Pipeline,
    gemv_hint8_b256_prerotated_bf16out: Pipeline,
    gemv_hint8_pc_prerotated_stacked_f32: Pipeline,
    gemv_hint8_pc_prerotated_stacked_bf16out: Pipeline,
    gemv_hint8_b256_prerotated_stacked_f32: Pipeline,
    gemv_hint8_b256_prerotated_stacked_bf16out: Pipeline,

    // m = 1 Inline-FWHT 4-row/SG W8A32 GEMV (0 global rotate/barrier)
    gemv_hint8_pc_inline_m1_bf16_io: Pipeline,
    gemv_hint8_pc_inline_m1_f32: Pipeline,
    gemv_hint8_pc_inline_m1_stacked_bf16_io: Pipeline,
    gemv_hint8_pc_inline_m1_stacked_f32: Pipeline,

    // m = 1..8 Dual-FP16 NAX
    matmul_i8_dualfp16_nax_pc_16x128_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_16x32_sg8_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_16x32_sg8_bf16out: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_16x32_sg4_bf16out: ?Pipeline = null,
    matmul_i8_dualfp16_nax_b256_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_b256_16x32_sg4_bf16out: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_bf16out: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_bf16out: ?Pipeline = null,
    matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_bf16out: ?Pipeline = null,

    // m = 9..32 FP16-in NAX
    matmul_i8_hint8_pc_f16in_32x32_sg4: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_16x32_sg8_f32: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_16x32_sg8_bf16out: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_16x32_sg4_bf16out: ?Pipeline = null,
    matmul_i8_hint8_b256_f16in_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_hint8_b256_f16in_16x32_sg4_bf16out: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_f32: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_bf16out: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_bf16out: ?Pipeline = null,
    matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_f32: ?Pipeline = null,
    matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_bf16out: ?Pipeline = null,

    // Prefill W8A8 NAX (B256 above 16 rows, per-channel above 32).
    matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_bf16out: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_bf16out: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_bf16out: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_bf16out: ?Pipeline = null,
    matmul_i8_w8a8_nax_b256_layouts_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_b256_layouts_bf16out: ?Pipeline = null,
    matmul_i8_w8a8_nax_b256_layouts_stacked4_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_b256_layouts_stacked4_bf16out: ?Pipeline = null,

    // High-M Vision / Prefill HINT8-PC W8A8 NAX with fused BF16 bias + exact GELU
    matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16: ?Pipeline = null,
    matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16: ?Pipeline = null,

    // Fused Vision ViT Turbo kernels (LN+FWHT, LS+LN+FWHT, LS+Merge+FWHT, QKV+RoPE+HM-FP16, HM-FP16 FlashAttn)
    vision_layernorm_fwht_i8_f32: ?Pipeline = null,
    vision_ls_add_layernorm_fwht_i8_bf16proj: ?Pipeline = null,
    vision_ls_add_merge_fwht_i8_bf16proj: ?Pipeline = null,
    vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8: ?Pipeline = null,
    vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4: ?Pipeline = null,
    vision_sdpa_flash_nax_hm_f16: ?Pipeline = null,

    // LM Head Argmax & TopK-Stats
    lm_head_argmax_hint8_pc_m1: Pipeline,
    lm_head_argmax_hint8_pc_inline_m1: Pipeline,
    lm_head_argmax_hint8_b256_m1: Pipeline,
    lm_head_argmax_hint8_stage2: Pipeline,
    lm_head_topk_stats_m1_hint8_pc: Pipeline,
    lm_head_topk_from_tiles_stats_hint8: Pipeline,
    lm_head_argmax_hint8_pc_dualfp16: ?Pipeline = null,
    lm_head_argmax_hint8_pc_dualfp16_16x128: ?Pipeline = null,
    lm_head_argmax_hint8_pc_f16in: ?Pipeline = null,
    lm_head_argmax_hint8_b256_dualfp16: ?Pipeline = null,
    lm_head_argmax_hint8_b256_f16in: ?Pipeline = null,
    lm_head_topk_stats_dualfp16_hint8_pc: ?Pipeline = null,
    lm_head_topk_stats_f16in_hint8_pc: ?Pipeline = null,
    lm_head_topk_hint8_pc_dualfp16: ?Pipeline = null,

    pub fn init(device: *Device) MetalError!Hint8KernelLib {
        var lib = try device.loadLibraryFromData(INKLING2_HINT8_METALLIB_BYTES);
        errdefer lib.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var self: Hint8KernelLib = undefined;
        self.lib = lib;
        self.supports_nax = hw_nax;

        const opt_128 = metal.pipeline.PipelineOptions{ .max_total_threads_per_threadgroup = 128, .tg_size_multiple_of_simd = true };
        const opt_256 = metal.pipeline.PipelineOptions{ .max_total_threads_per_threadgroup = 256, .tg_size_multiple_of_simd = true };

        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "convert_bf16_to_hint8_pc", .dst_req = &self.convert_bf16_to_hint8_pc, .options = opt_128 },
            .{ .fn_name = "convert_bf16_to_hint8_b256", .dst_req = &self.convert_bf16_to_hint8_b256, .options = opt_128 },
            .{ .fn_name = "convert_hint8_pc_to_q4_0", .dst_req = &self.convert_hint8_pc_to_q4_0, .options = opt_128 },
            .{ .fn_name = "convert_hint8_b256_to_q4_0", .dst_req = &self.convert_hint8_b256_to_q4_0, .options = opt_128 },
            .{ .fn_name = "rotate_hint8_f32", .dst_req = &self.rotate_hint8_f32, .options = opt_128 },
            .{ .fn_name = "rotate_hint8_bf16", .dst_req = &self.rotate_hint8_bf16, .options = opt_128 },
            .{ .fn_name = "rotate_hint8_dualfp16_f32", .dst_req = &self.rotate_hint8_dualfp16_f32, .options = opt_128 },
            .{ .fn_name = "rotate_hint8_dualfp16_bf16", .dst_req = &self.rotate_hint8_dualfp16_bf16, .options = opt_128 },
            .{ .fn_name = "rotate_hint8_f16_f32", .dst_req = &self.rotate_hint8_f16_f32, .options = opt_128 },
            .{ .fn_name = "rotate_hint8_f16_bf16", .dst_req = &self.rotate_hint8_f16_bf16, .options = opt_128 },
            .{ .fn_name = "fwht_quantize_i8_pc_f32", .dst_req = &self.fwht_quantize_i8_pc_f32, .options = opt_256 },
            .{ .fn_name = "fwht_quantize_i8_pc_bf16", .dst_req = &self.fwht_quantize_i8_pc_bf16, .options = opt_256 },
            .{ .fn_name = "fwht_quantize_i8_b256_f32", .dst_req = &self.fwht_quantize_i8_b256_f32, .options = opt_128 },
            .{ .fn_name = "fwht_quantize_i8_b256_bf16", .dst_req = &self.fwht_quantize_i8_b256_bf16, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_f32", .dst_req = &self.gemv_hint8_pc_prerotated_f32, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_bf16out", .dst_req = &self.gemv_hint8_pc_prerotated_bf16out, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_b256_prerotated_f32", .dst_req = &self.gemv_hint8_b256_prerotated_f32, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_b256_prerotated_bf16out", .dst_req = &self.gemv_hint8_b256_prerotated_bf16out, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_stacked_f32", .dst_req = &self.gemv_hint8_pc_prerotated_stacked_f32, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_stacked_bf16out", .dst_req = &self.gemv_hint8_pc_prerotated_stacked_bf16out, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_b256_prerotated_stacked_f32", .dst_req = &self.gemv_hint8_b256_prerotated_stacked_f32, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_b256_prerotated_stacked_bf16out", .dst_req = &self.gemv_hint8_b256_prerotated_stacked_bf16out, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_inline_m1_bf16_io", .dst_req = &self.gemv_hint8_pc_inline_m1_bf16_io, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_inline_m1_f32", .dst_req = &self.gemv_hint8_pc_inline_m1_f32, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_inline_m1_stacked_bf16_io", .dst_req = &self.gemv_hint8_pc_inline_m1_stacked_bf16_io, .options = opt_128 },
            .{ .fn_name = "gemv_hint8_pc_inline_m1_stacked_f32", .dst_req = &self.gemv_hint8_pc_inline_m1_stacked_f32, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_pc_m1", .dst_req = &self.lm_head_argmax_hint8_pc_m1, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_pc_inline_m1", .dst_req = &self.lm_head_argmax_hint8_pc_inline_m1, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_b256_m1", .dst_req = &self.lm_head_argmax_hint8_b256_m1, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_stage2", .dst_req = &self.lm_head_argmax_hint8_stage2, .options = opt_256 },
            .{ .fn_name = "lm_head_topk_stats_m1_hint8_pc", .dst_req = &self.lm_head_topk_stats_m1_hint8_pc, .options = opt_128 },
            .{ .fn_name = "lm_head_topk_from_tiles_stats_hint8", .dst_req = &self.lm_head_topk_from_tiles_stats_hint8, .options = opt_256 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x128_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x128_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_sg8_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_sg8_bf16out", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_sg8_bf16out, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_b256_16x32_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_b256_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_b256_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_dualfp16_nax_b256_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_bf16out", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_bf16out, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_16x32_sg8_f32", .dst_opt = &self.matmul_i8_hint8_pc_f16in_16x32_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_16x32_sg8_bf16out", .dst_opt = &self.matmul_i8_hint8_pc_f16in_16x32_sg8_bf16out, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_32x32_sg4", .dst_opt = &self.matmul_i8_hint8_pc_f16in_32x32_sg4, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_16x32_sg4_f32", .dst_opt = &self.matmul_i8_hint8_pc_f16in_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_hint8_pc_f16in_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_b256_f16in_16x32_sg4_f32", .dst_opt = &self.matmul_i8_hint8_b256_f16in_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_b256_f16in_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_hint8_b256_f16in_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_f32", .dst_opt = &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_bf16out", .dst_opt = &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_bf16out, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_f32", .dst_opt = &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_f32", .dst_opt = &self.matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_bf16out", .dst_opt = &self.matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_bf16out", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_bf16out, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_bf16out", .dst_opt = &self.matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_bf16out", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_bf16out, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_bf16out", .dst_opt = &self.matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_layouts_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_layouts_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_layouts_bf16out", .dst_opt = &self.matmul_i8_w8a8_nax_b256_layouts_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_layouts_stacked4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_layouts_stacked4_bf16out", .dst_opt = &self.matmul_i8_w8a8_nax_b256_layouts_stacked4_bf16out, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_pc_dualfp16", .dst_opt = &self.lm_head_argmax_hint8_pc_dualfp16, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "lm_head_argmax_hint8_pc_dualfp16_16x128", .dst_opt = &self.lm_head_argmax_hint8_pc_dualfp16_16x128, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_pc_f16in", .dst_opt = &self.lm_head_argmax_hint8_pc_f16in, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "lm_head_argmax_hint8_b256_dualfp16", .dst_opt = &self.lm_head_argmax_hint8_b256_dualfp16, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "lm_head_argmax_hint8_b256_f16in", .dst_opt = &self.lm_head_argmax_hint8_b256_f16in, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "lm_head_topk_stats_dualfp16_hint8_pc", .dst_opt = &self.lm_head_topk_stats_dualfp16_hint8_pc, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "lm_head_topk_stats_f16in_hint8_pc", .dst_opt = &self.lm_head_topk_stats_f16in_hint8_pc, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "lm_head_topk_hint8_pc_dualfp16", .dst_opt = &self.lm_head_topk_hint8_pc_dualfp16, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "vision_layernorm_fwht_i8_f32", .dst_opt = &self.vision_layernorm_fwht_i8_f32, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "vision_ls_add_layernorm_fwht_i8_bf16proj", .dst_opt = &self.vision_ls_add_layernorm_fwht_i8_bf16proj, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "vision_ls_add_merge_fwht_i8_bf16proj", .dst_opt = &self.vision_ls_add_merge_fwht_i8_bf16proj, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8", .dst_opt = &self.vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8, .enabled = hw_nax, .options = opt_256 },
            .{ .fn_name = "vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4", .dst_opt = &self.vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4, .enabled = hw_nax, .options = opt_128 },
            .{ .fn_name = "vision_sdpa_flash_nax_hm_f16", .dst_opt = &self.vision_sdpa_flash_nax_hm_f16, .enabled = hw_nax, .options = opt_128 },
        };
        try Pipeline.initManyParallel(device, &self.lib, &jobs);
        return self;
    }

    pub fn deinit(self: *Hint8KernelLib) void {
        self.convert_bf16_to_hint8_pc.deinit();
        self.convert_bf16_to_hint8_b256.deinit();
        self.convert_hint8_pc_to_q4_0.deinit();
        self.convert_hint8_b256_to_q4_0.deinit();
        self.rotate_hint8_f32.deinit();
        self.rotate_hint8_bf16.deinit();
        self.rotate_hint8_dualfp16_f32.deinit();
        self.rotate_hint8_dualfp16_bf16.deinit();
        self.rotate_hint8_f16_f32.deinit();
        self.rotate_hint8_f16_bf16.deinit();
        self.fwht_quantize_i8_pc_f32.deinit();
        self.fwht_quantize_i8_pc_bf16.deinit();
        self.fwht_quantize_i8_b256_f32.deinit();
        self.fwht_quantize_i8_b256_bf16.deinit();
        self.gemv_hint8_pc_prerotated_f32.deinit();
        self.gemv_hint8_pc_prerotated_bf16out.deinit();
        self.gemv_hint8_b256_prerotated_f32.deinit();
        self.gemv_hint8_b256_prerotated_bf16out.deinit();
        self.gemv_hint8_pc_prerotated_stacked_f32.deinit();
        self.gemv_hint8_pc_prerotated_stacked_bf16out.deinit();
        self.gemv_hint8_b256_prerotated_stacked_f32.deinit();
        self.gemv_hint8_b256_prerotated_stacked_bf16out.deinit();
        self.gemv_hint8_pc_inline_m1_bf16_io.deinit();
        self.gemv_hint8_pc_inline_m1_f32.deinit();
        self.gemv_hint8_pc_inline_m1_stacked_bf16_io.deinit();
        self.gemv_hint8_pc_inline_m1_stacked_f32.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x128_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_sg8_bf16out) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_b256_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_b256_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_bf16out) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_16x32_sg8_bf16out) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_32x32_sg4) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_hint8_b256_f16in_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_b256_f16in_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_bf16out) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_layouts_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_layouts_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_layouts_stacked4_bf16out) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16) |*p| p.deinit();
        if (self.vision_layernorm_fwht_i8_f32) |*p| p.deinit();
        if (self.vision_ls_add_layernorm_fwht_i8_bf16proj) |*p| p.deinit();
        if (self.vision_ls_add_merge_fwht_i8_bf16proj) |*p| p.deinit();
        if (self.vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8) |*p| p.deinit();
        if (self.vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4) |*p| p.deinit();
        if (self.vision_sdpa_flash_nax_hm_f16) |*p| p.deinit();
        self.lm_head_argmax_hint8_pc_m1.deinit();
        self.lm_head_argmax_hint8_pc_inline_m1.deinit();
        self.lm_head_argmax_hint8_b256_m1.deinit();
        self.lm_head_argmax_hint8_stage2.deinit();
        self.lm_head_topk_stats_m1_hint8_pc.deinit();
        self.lm_head_topk_from_tiles_stats_hint8.deinit();
        if (self.lm_head_argmax_hint8_pc_dualfp16) |*p| p.deinit();
        if (self.lm_head_argmax_hint8_pc_dualfp16_16x128) |*p| p.deinit();
        if (self.lm_head_argmax_hint8_pc_f16in) |*p| p.deinit();
        if (self.lm_head_argmax_hint8_b256_dualfp16) |*p| p.deinit();
        if (self.lm_head_argmax_hint8_b256_f16in) |*p| p.deinit();
        if (self.lm_head_topk_stats_dualfp16_hint8_pc) |*p| p.deinit();
        if (self.lm_head_topk_stats_f16in_hint8_pc) |*p| p.deinit();
        if (self.lm_head_topk_hint8_pc_dualfp16) |*p| p.deinit();
        self.lib.deinit();
        self.* = undefined;
    }

    // ---- Weight Conversion ----

    pub fn encodeConvertBf16ToHint8(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_bf16: *const Buffer,
        src_off: u64,
        dst_i8: *const Buffer,
        dst_i8_off: u64,
        dst_scales: *const Buffer,
        dst_scales_off: u64,
        rows: u32,
        cols: u32,
        is_per_channel: bool,
        seed: u32,
    ) void {
        const num_blocks = cols / @as(u32, HINT8_BLOCK_SIZE);
        const p = ConvertHint8Params{ .rows = rows, .cols = cols, .num_blocks = num_blocks, .seed = seed };
        const bufs = [_]BufferBinding{
            .{ .buffer = src_bf16, .offset = src_off, .index = 0 },
            .{ .buffer = dst_i8, .offset = dst_i8_off, .index = 1 },
            .{ .buffer = dst_scales, .offset = dst_scales_off, .index = 2 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(ConvertHint8Params, &p, 3)};
        if (is_per_channel) {
            enc.dispatchThreadgroupsFast(&self.convert_bf16_to_hint8_pc, .{ (rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        } else {
            enc.dispatchThreadgroupsFast(&self.convert_bf16_to_hint8_b256, .{ num_blocks, (rows + 3) / 4, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    pub fn encodeConvertHint8ToQ4_0(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        mat: Hint8MatrixView,
        q4_packed: *const Buffer,
        q4_packed_off: u64,
        q4_scales: *const Buffer,
        q4_scales_off: u64,
    ) void {
        const rows: u32 = @intCast(mat.rows);
        const cols: u32 = @intCast(mat.cols);
        const p = ConvertHint8Params{
            .rows = rows,
            .cols = cols,
            .num_blocks = cols / @as(u32, HINT8_BLOCK_SIZE),
            .seed = mat.seed,
        };
        const pipe = if (mat.is_per_channel) &self.convert_hint8_pc_to_q4_0 else &self.convert_hint8_b256_to_q4_0;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (rows + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 0 },
                .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 1 },
                .{ .buffer = q4_packed, .offset = q4_packed_off, .index = 2 },
                .{ .buffer = q4_scales, .offset = q4_scales_off, .index = 3 },
            },
            &.{BytesBinding.fromValue(ConvertHint8Params, &p, 4)},
        );
    }

    // ---- Activation Prep (3-Regime Auto + Explicit Helpers) ----

    pub fn encodeRotateToF32(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        src_is_bf16: bool,
        dst_f32: *const Buffer,
        dst_off: u64,
        m: u32,
        k: u32,
        seed: u32,
    ) void {
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);
        const p = LinearHint8Params{ .m = m, .n = 0, .k = k, .num_blocks = nb, .seed = seed };
        const pipe = if (src_is_bf16) &self.rotate_hint8_bf16 else &self.rotate_hint8_f32;
        const sg_per_tg: u32 = if (m == 1) 1 else @min(m, 4);
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ nb, (m + sg_per_tg - 1) / sg_per_tg, 1 },
            .{ sg_per_tg * 32, 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = dst_f32, .offset = dst_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(LinearHint8Params, &p, 2)},
        );
    }

    pub fn encodeRotateToDualFp16(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        src_is_bf16: bool,
        dst_dual: *const Buffer,
        dst_off: u64,
        m: u32,
        k: u32,
        seed: u32,
    ) void {
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);
        const p = LinearHint8Params{ .m = m, .n = 0, .k = k, .num_blocks = nb, .seed = seed };
        const pipe = if (src_is_bf16) &self.rotate_hint8_dualfp16_bf16 else &self.rotate_hint8_dualfp16_f32;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ nb, m, 1 },
            .{ 32, 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = dst_dual, .offset = dst_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(LinearHint8Params, &p, 2)},
        );
    }

    pub fn encodeRotateToF16(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        src_is_bf16: bool,
        dst_f16: *const Buffer,
        dst_off: u64,
        m: u32,
        k: u32,
        seed: u32,
    ) void {
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);
        const p = LinearHint8Params{ .m = m, .n = 0, .k = k, .num_blocks = nb, .seed = seed };
        const pipe = if (src_is_bf16) &self.rotate_hint8_f16_bf16 else &self.rotate_hint8_f16_f32;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ nb, m, 1 },
            .{ 32, 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = dst_f16, .offset = dst_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(LinearHint8Params, &p, 2)},
        );
    }

    pub fn encodeFwhtQuantizeI8(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        src_is_bf16: bool,
        dst_i8: *const Buffer,
        dst_i8_off: u64,
        dst_scales: *const Buffer,
        dst_scales_off: u64,
        m: u32,
        k: u32,
        is_per_channel: bool,
        seed: u32,
    ) void {
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);
        const p = LinearHint8Params{ .m = m, .n = 0, .k = k, .num_blocks = nb, .seed = seed };
        const bufs = [_]BufferBinding{
            .{ .buffer = src_buf, .offset = src_off, .index = 0 },
            .{ .buffer = dst_i8, .offset = dst_i8_off, .index = 1 },
            .{ .buffer = dst_scales, .offset = dst_scales_off, .index = 2 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearHint8Params, &p, 3)};
        if (is_per_channel) {
            const pipe = if (src_is_bf16) &self.fwht_quantize_i8_pc_bf16 else &self.fwht_quantize_i8_pc_f32;
            const sgs: u32 = @min(nb, 8);
            enc.dispatchThreadgroupsFast(pipe, .{ m, 1, 1 }, .{ sgs * 32, 1, 1 }, &bufs, &bytes);
        } else {
            const pipe = if (src_is_bf16) &self.fwht_quantize_i8_b256_bf16 else &self.fwht_quantize_i8_b256_f32;
            const sg_per_tg: u32 = @min(m, 4);
            enc.dispatchThreadgroupsFast(pipe, .{ nb, (m + sg_per_tg - 1) / sg_per_tg, 1 }, .{ sg_per_tg * 32, 1, 1 }, &bufs, &bytes);
        }
    }

    /// Auto activation prep matching `encodeHint8Linear` / `encodeHint8Stacked`:
    /// - `m == 1` (or non-NAX): rotate -> F32 `[m, k]`
    /// - `m == 2..8` (NAX): rotate + Dual-FP16 -> `half [2*m, k]`
    /// - `m == 9..32` PC or `9..16` B256 (NAX): rotate -> `half [m, k]`
    /// - Larger chunks (NAX): rotate + INT8 quant -> `int8 [m, k]` + `f32` scales
    pub fn encodePrepActAuto(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        src_is_bf16: bool,
        dst_act_buf: *const Buffer,
        dst_act_off: u64,
        dst_scales_buf: *const Buffer,
        dst_scales_off: u64,
        m: u32,
        k: u32,
        is_per_channel: bool,
        seed: u32,
    ) void {
        if (m == 1 or !self.supports_nax) {
            self.encodeRotateToF32(enc, src_buf, src_off, src_is_bf16, dst_act_buf, dst_act_off, m, k, seed);
        } else if (m <= 8) {
            self.encodeRotateToDualFp16(enc, src_buf, src_off, src_is_bf16, dst_act_buf, dst_act_off, m, k, seed);
        } else if (m <= 16 or self.useF16M32(m, is_per_channel)) {
            self.encodeRotateToF16(enc, src_buf, src_off, src_is_bf16, dst_act_buf, dst_act_off, m, k, seed);
        } else {
            self.encodeFwhtQuantizeI8(enc, src_buf, src_off, src_is_bf16, dst_act_buf, dst_act_off, dst_scales_buf, dst_scales_off, m, k, is_per_channel, seed);
        }
    }

    pub fn useF16M32(self: *const Hint8KernelLib, m: u32, per_channel: bool) bool {
        return per_channel and m > 16 and m <= 32 and self.supports_nax and
            self.matmul_i8_hint8_pc_f16in_32x32_sg4 != null;
    }

    // ---- High-M Vision / Prefill HINT8-PC W8A8 NAX Encoder with Fused BF16 Bias + Exact GELU ----

    pub fn hasVisionW8A8Nax(self: *const Hint8KernelLib) bool {
        return self.supports_nax and
            self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32 != null and
            self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32 != null;
    }

    pub fn hasVisionTurboNax(self: *const Hint8KernelLib) bool {
        return self.hasVisionW8A8Nax() and
            self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16 != null and
            self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16 != null and
            self.vision_layernorm_fwht_i8_f32 != null and
            self.vision_ls_add_layernorm_fwht_i8_bf16proj != null and
            self.vision_ls_add_merge_fwht_i8_bf16proj != null and
            self.vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8 != null and
            self.vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4 != null and
            self.vision_sdpa_flash_nax_hm_f16 != null;
    }

    pub fn encodeHint8PrefillW8A8BgBf16(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_i8_buf: *const Buffer,
        x_i8_off: u64,
        x_scales_buf: *const Buffer,
        x_scales_off: u64,
        mat: Hint8MatrixView,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        out_bf16_buf: *const Buffer,
        out_bf16_off: u64,
        m: u32,
        apply_gelu: bool,
    ) void {
        std.debug.assert(mat.is_per_channel);
        const n: u32 = @intCast(mat.rows);
        const k: u32 = @intCast(mat.cols);
        const flags: u32 = (if (bias_buf != null) @as(u32, 1) else 0) | (if (apply_gelu) @as(u32, 4) else 0);
        const p = LinearHint8Params{
            .m = m,
            .n = n,
            .k = k,
            .num_blocks = k / @as(u32, HINT8_BLOCK_SIZE),
            .flags = flags,
            .seed = mat.seed,
        };
        const b_buf = bias_buf orelse mat.weights;
        const b_off = if (bias_buf != null) bias_off else 0;
        const bufs = [_]BufferBinding{
            .{ .buffer = x_i8_buf, .offset = x_i8_off, .index = 0 },
            .{ .buffer = x_scales_buf, .offset = x_scales_off, .index = 1 },
            .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 2 },
            .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 3 },
            .{ .buffer = b_buf, .offset = b_off, .index = 4 },
            .{ .buffer = out_bf16_buf, .offset = out_bf16_off, .index = 5 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearHint8Params, &p, 6)};
        const tiles_x = (n + 127) / 128;
        if (m >= 65) {
            enc.dispatchThreadgroupsFast(&self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16.?, .{ tiles_x, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, &bufs, &bytes);
        } else {
            enc.dispatchThreadgroupsFast(&self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16.?, .{ tiles_x, (m + 63) / 64, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    pub fn encodeVisionLnFwhtI8(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        ln_w_buf: *const Buffer,
        ln_w_off: u64,
        ln_b_buf: *const Buffer,
        ln_b_off: u64,
        out_i8_buf: *const Buffer,
        out_i8_off: u64,
        out_scales_buf: *const Buffer,
        out_scales_off: u64,
        n_tokens: u32,
        dim: u32,
        eps: f32,
        seed: u32,
    ) void {
        const nb = dim / @as(u32, HINT8_BLOCK_SIZE);
        const sgs: u32 = @min(nb, 8);
        const p = VisionLnFwhtParams{
            .n_tokens = n_tokens,
            .dim = dim,
            .num_blocks = nb,
            .seed = seed,
            .eps = eps,
        };
        enc.dispatchThreadgroupsFast(
            &self.vision_layernorm_fwht_i8_f32.?,
            .{ n_tokens, 1, 1 },
            .{ sgs * 32, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = ln_w_buf, .offset = ln_w_off, .index = 1 },
                .{ .buffer = ln_b_buf, .offset = ln_b_off, .index = 2 },
                .{ .buffer = out_i8_buf, .offset = out_i8_off, .index = 3 },
                .{ .buffer = out_scales_buf, .offset = out_scales_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(VisionLnFwhtParams, &p, 5)},
        );
    }

    pub fn encodeVisionLsAddLnFwhtI8(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        hidden_buf: *const Buffer,
        hidden_off: u64,
        proj_buf: *const Buffer,
        proj_off: u64,
        ls_gamma_buf: *const Buffer,
        ls_gamma_off: u64,
        ln_w_buf: *const Buffer,
        ln_w_off: u64,
        ln_b_buf: *const Buffer,
        ln_b_off: u64,
        out_i8_buf: *const Buffer,
        out_i8_off: u64,
        out_scales_buf: *const Buffer,
        out_scales_off: u64,
        n_tokens: u32,
        dim: u32,
        eps: f32,
        seed: u32,
    ) void {
        const nb = dim / @as(u32, HINT8_BLOCK_SIZE);
        const sgs: u32 = @min(nb, 8);
        const p = VisionLnFwhtParams{
            .n_tokens = n_tokens,
            .dim = dim,
            .num_blocks = nb,
            .seed = seed,
            .eps = eps,
        };
        enc.dispatchThreadgroupsFast(
            &self.vision_ls_add_layernorm_fwht_i8_bf16proj.?,
            .{ n_tokens, 1, 1 },
            .{ sgs * 32, 1, 1 },
            &.{
                .{ .buffer = hidden_buf, .offset = hidden_off, .index = 0 },
                .{ .buffer = proj_buf, .offset = proj_off, .index = 1 },
                .{ .buffer = ls_gamma_buf, .offset = ls_gamma_off, .index = 2 },
                .{ .buffer = ln_w_buf, .offset = ln_w_off, .index = 3 },
                .{ .buffer = ln_b_buf, .offset = ln_b_off, .index = 4 },
                .{ .buffer = out_i8_buf, .offset = out_i8_off, .index = 5 },
                .{ .buffer = out_scales_buf, .offset = out_scales_off, .index = 6 },
            },
            &.{BytesBinding.fromValue(VisionLnFwhtParams, &p, 7)},
        );
    }

    pub fn encodeVisionLsAddMergeFwhtI8(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        hidden_buf: *const Buffer,
        hidden_off: u64,
        proj_buf: *const Buffer,
        proj_off: u64,
        ls_gamma_buf: *const Buffer,
        ls_gamma_off: u64,
        out_i8_buf: *const Buffer,
        out_i8_off: u64,
        out_scales_buf: *const Buffer,
        out_scales_off: u64,
        grid_h: u32,
        grid_w: u32,
        merge: u32,
        hidden: u32,
        seed: u32,
    ) void {
        const n_vis_toks = (grid_h / merge) * (grid_w / merge);
        const nb = (merge * merge * hidden) / @as(u32, HINT8_BLOCK_SIZE);
        const sgs: u32 = @min(nb, 8);
        const p = VisionMergeLsFwhtParams{
            .grid_h = grid_h,
            .grid_w = grid_w,
            .merge = merge,
            .hidden = hidden,
            .num_blocks = nb,
            .seed = seed,
        };
        enc.dispatchThreadgroupsFast(
            &self.vision_ls_add_merge_fwht_i8_bf16proj.?,
            .{ n_vis_toks, 1, 1 },
            .{ sgs * 32, 1, 1 },
            &.{
                .{ .buffer = hidden_buf, .offset = hidden_off, .index = 0 },
                .{ .buffer = proj_buf, .offset = proj_off, .index = 1 },
                .{ .buffer = ls_gamma_buf, .offset = ls_gamma_off, .index = 2 },
                .{ .buffer = out_i8_buf, .offset = out_i8_off, .index = 3 },
                .{ .buffer = out_scales_buf, .offset = out_scales_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(VisionMergeLsFwhtParams, &p, 5)},
        );
    }

    pub fn encodeVisionQkvRopeHmF16(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_i8_buf: *const Buffer,
        x_i8_off: u64,
        x_scales_buf: *const Buffer,
        x_scales_off: u64,
        q_mat: Hint8MatrixView,
        q_b_buf: *const Buffer,
        q_b_off: u64,
        k_mat: Hint8MatrixView,
        k_b_buf: *const Buffer,
        k_b_off: u64,
        v_mat: Hint8MatrixView,
        v_b_buf: *const Buffer,
        v_b_off: u64,
        q_hm_buf: *const Buffer,
        q_hm_off: u64,
        k_hm_buf: *const Buffer,
        k_hm_off: u64,
        v_hm_buf: *const Buffer,
        v_hm_off: u64,
        m: u32,
        m_pad: u32,
        grid_w: u32,
        rope_theta: f32,
    ) void {
        const n: u32 = @intCast(q_mat.rows);
        const k: u32 = @intCast(q_mat.cols);
        const neg_log2_div16: f32 = -@log2(rope_theta) / 16.0;
        const p = VisionQkvRopeParams{
            .m = m,
            .n = n,
            .k = k,
            .m_pad = m_pad,
            .grid_w = grid_w,
            .flags = 1 | 8, // bias + x_padded_m32
            .neg_log2_theta_div16 = neg_log2_div16,
            .inv_freq_step = std.math.exp2(neg_log2_div16),
        };
        const bufs = [_]BufferBinding{
            .{ .buffer = x_i8_buf, .offset = x_i8_off, .index = 0 },
            .{ .buffer = x_scales_buf, .offset = x_scales_off, .index = 1 },
            .{ .buffer = q_mat.weights, .offset = q_mat.weights_off, .index = 2 },
            .{ .buffer = q_mat.scales, .offset = q_mat.scales_off, .index = 3 },
            .{ .buffer = q_b_buf, .offset = q_b_off, .index = 4 },
            .{ .buffer = k_mat.weights, .offset = k_mat.weights_off, .index = 5 },
            .{ .buffer = k_mat.scales, .offset = k_mat.scales_off, .index = 6 },
            .{ .buffer = k_b_buf, .offset = k_b_off, .index = 7 },
            .{ .buffer = v_mat.weights, .offset = v_mat.weights_off, .index = 8 },
            .{ .buffer = v_mat.scales, .offset = v_mat.scales_off, .index = 9 },
            .{ .buffer = v_b_buf, .offset = v_b_off, .index = 10 },
            .{ .buffer = q_hm_buf, .offset = q_hm_off, .index = 11 },
            .{ .buffer = k_hm_buf, .offset = k_hm_off, .index = 12 },
            .{ .buffer = v_hm_buf, .offset = v_hm_off, .index = 13 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(VisionQkvRopeParams, &p, 14)};
        const tiles_x = (n + 127) / 128;
        if (m >= 65) {
            enc.dispatchThreadgroupsFast(&self.vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8.?, .{ tiles_x, (m + 127) / 128, 3 }, .{ 256, 1, 1 }, &bufs, &bytes);
        } else {
            enc.dispatchThreadgroupsFast(&self.vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4.?, .{ tiles_x, (m + 63) / 64, 3 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    pub fn encodeVisionSdpaFlashHmF16(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        q_hm_buf: *const Buffer,
        q_hm_off: u64,
        k_hm_buf: *const Buffer,
        k_hm_off: u64,
        v_hm_buf: *const Buffer,
        v_hm_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        n_tokens: u32,
        n_tokens_pad: u32,
        num_heads: u32,
    ) void {
        const p = VisionSdpaHmParams{
            .n_tokens = n_tokens,
            .n_tokens_pad = n_tokens_pad,
            .num_heads = num_heads,
            .head_dim = 64,
        };
        enc.dispatchThreadgroupsFast(
            &self.vision_sdpa_flash_nax_hm_f16.?,
            .{ num_heads, (n_tokens + 63) / 64, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = q_hm_buf, .offset = q_hm_off, .index = 0 },
                .{ .buffer = k_hm_buf, .offset = k_hm_off, .index = 1 },
                .{ .buffer = v_hm_buf, .offset = v_hm_off, .index = 2 },
                .{ .buffer = out_buf, .offset = out_off, .index = 3 },
            },
            &.{BytesBinding.fromValue(VisionSdpaHmParams, &p, 4)},
        );
    }

    pub fn encodeHint8PrefillW8A8Bg(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_i8_buf: *const Buffer,
        x_i8_off: u64,
        x_scales_buf: *const Buffer,
        x_scales_off: u64,
        mat: Hint8MatrixView,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        apply_gelu: bool,
    ) void {
        std.debug.assert(mat.is_per_channel);
        const n: u32 = @intCast(mat.rows);
        const k: u32 = @intCast(mat.cols);
        const flags: u32 = (if (bias_buf != null) @as(u32, 1) else 0) | (if (apply_gelu) @as(u32, 4) else 0);
        const p = LinearHint8Params{
            .m = m,
            .n = n,
            .k = k,
            .num_blocks = k / @as(u32, HINT8_BLOCK_SIZE),
            .flags = flags,
            .seed = mat.seed,
        };
        const b_buf = bias_buf orelse mat.weights;
        const b_off = if (bias_buf != null) bias_off else 0;
        const bufs = [_]BufferBinding{
            .{ .buffer = x_i8_buf, .offset = x_i8_off, .index = 0 },
            .{ .buffer = x_scales_buf, .offset = x_scales_off, .index = 1 },
            .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 2 },
            .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 3 },
            .{ .buffer = b_buf, .offset = b_off, .index = 4 },
            .{ .buffer = out_buf, .offset = out_off, .index = 5 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearHint8Params, &p, 6)};
        const tiles_x = (n + 127) / 128;
        if (m >= 65) {
            enc.dispatchThreadgroupsFast(&self.matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32.?, .{ tiles_x, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, &bufs, &bytes);
        } else {
            enc.dispatchThreadgroupsFast(&self.matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32.?, .{ tiles_x, (m + 63) / 64, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    // ---- Explicit Dual-FP16 NAX Encoders (m = 1..8, reusable by DFlash2 & DSpark) ----

    pub fn encodeHint8DualFp16(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_dual_buf: *const Buffer,
        x_dual_off: u64,
        mat: Hint8MatrixView,
        out_buf: *const Buffer,
        out_off: u64,
        out_is_bf16: bool,
        m: u32,
        x_padded_m16: bool,
        softcap: f32,
    ) void {
        const n: u32 = @intCast(mat.rows);
        const k: u32 = @intCast(mat.cols);
        const p = LinearHint8Params{
            .m = m,
            .n = n,
            .k = k,
            .num_blocks = k / @as(u32, HINT8_BLOCK_SIZE),
            .flags = if (x_padded_m16) 2 else 0,
            .seed = mat.seed,
            .softcap = softcap,
        };
        const bufs = [_]BufferBinding{
            .{ .buffer = x_dual_buf, .offset = x_dual_off, .index = 0 },
            .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 1 },
            .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 2 },
            .{ .buffer = out_buf, .offset = out_off, .index = 3 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearHint8Params, &p, 4)};
        const tiles_n = (n + 31) / 32;
        if (mat.is_per_channel) {
            // 4-SG (4 KB TG SRAM after in-register Dual-FP16 combine) beats 8-SG across all Inkling-2-Mini projections
            // (exact K/64 divisibility for K=2304/3072 + 2x higher TG occupancy).
            const pipe = if (out_is_bf16) &self.matmul_i8_dualfp16_nax_pc_16x32_sg4_bf16out.? else &self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32.?;
            enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        } else {
            const pipe = if (out_is_bf16) &self.matmul_i8_dualfp16_nax_b256_16x32_sg4_bf16out.? else &self.matmul_i8_dualfp16_nax_b256_16x32_sg4_f32.?;
            enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    pub fn encodeHint8DualFp16Stacked(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_dual_buf: *const Buffer,
        x_dual_off: u64,
        bank: Hint8BankView,
        outs: [4]BufSlice,
        out_is_bf16: bool,
        m: u32,
        x_padded_m16: bool,
        contiguous_out: bool,
    ) void {
        const total_n: u32 = @intCast(bank.totalRows());
        const k: u32 = @intCast(bank.cols);
        const p = StackedHint8Params{
            .m = m,
            .k = k,
            .num_blocks = k / @as(u32, HINT8_BLOCK_SIZE),
            .num_slices = @intCast(bank.num_slices),
            .slice_rows = .{
                @intCast(bank.slice_rows[0]),
                @intCast(bank.slice_rows[1]),
                @intCast(bank.slice_rows[2]),
                @intCast(bank.slice_rows[3]),
            },
            .scale_offsets = bank.scale_elem_offsets,
            .flags = (if (contiguous_out) @as(u32, 1) else 0) | (if (x_padded_m16) @as(u32, 2) else 0),
            .seed = bank.seed,
        };
        const bufs = [_]BufferBinding{
            .{ .buffer = x_dual_buf, .offset = x_dual_off, .index = 0 },
            .{ .buffer = bank.weights, .offset = bank.weights_off, .index = 1 },
            .{ .buffer = bank.scales, .offset = bank.scales_off, .index = 2 },
            .{ .buffer = outs[0].buf, .offset = outs[0].offset, .index = 3 },
            .{ .buffer = outs[1].buf, .offset = outs[1].offset, .index = 4 },
            .{ .buffer = outs[2].buf, .offset = outs[2].offset, .index = 5 },
            .{ .buffer = outs[3].buf, .offset = outs[3].offset, .index = 6 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(StackedHint8Params, &p, 7)};
        const tiles_n = (total_n + 31) / 32;
        if (bank.is_per_channel) {
            // 4-SG (4 KB TG SRAM) avoids K=2304 4.5-tile SG imbalance and boosts occupancy on kv_bank & qrg_bank.
            const pipe = if (out_is_bf16) &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_bf16out.? else &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32.?;
            enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        } else {
            const pipe = if (out_is_bf16) &self.matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_bf16out.? else &self.matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_f32.?;
            enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    // ---- Ultra-Fast M = 1 Inline-FWHT 4-Row/SG W8A32 Encoders (0 global rotate/barrier!) ----

    pub fn encodeHint8LinearInlineM1(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        mat: Hint8MatrixView,
        out_buf: *const Buffer,
        out_off: u64,
        io_is_bf16: bool,
        softcap: f32,
    ) void {
        std.debug.assert(mat.is_per_channel);
        const n: u32 = @intCast(mat.rows);
        const k: u32 = @intCast(mat.cols);
        const p = LinearHint8Params{
            .m = 1,
            .n = n,
            .k = k,
            .num_blocks = k / @as(u32, HINT8_BLOCK_SIZE),
            .seed = mat.seed,
            .softcap = softcap,
        };
        const pipe = if (io_is_bf16) &self.gemv_hint8_pc_inline_m1_bf16_io else &self.gemv_hint8_pc_inline_m1_f32;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (n + 15) / 16, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 1 },
                .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 2 },
                .{ .buffer = out_buf, .offset = out_off, .index = 3 },
            },
            &.{BytesBinding.fromValue(LinearHint8Params, &p, 4)},
        );
    }

    pub fn encodeHint8StackedInlineM1(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        bank: Hint8BankView,
        outs: [4]BufSlice,
        io_is_bf16: bool,
        contiguous_out: bool,
    ) void {
        std.debug.assert(bank.is_per_channel);
        const total_n: u32 = @intCast(bank.totalRows());
        const k: u32 = @intCast(bank.cols);
        const p = StackedHint8Params{
            .m = 1,
            .k = k,
            .num_blocks = k / @as(u32, HINT8_BLOCK_SIZE),
            .num_slices = @intCast(bank.num_slices),
            .slice_rows = .{
                @intCast(bank.slice_rows[0]),
                @intCast(bank.slice_rows[1]),
                @intCast(bank.slice_rows[2]),
                @intCast(bank.slice_rows[3]),
            },
            .scale_offsets = bank.scale_elem_offsets,
            .flags = if (contiguous_out) 1 else 0,
            .seed = bank.seed,
        };
        const pipe = if (io_is_bf16) &self.gemv_hint8_pc_inline_m1_stacked_bf16_io else &self.gemv_hint8_pc_inline_m1_stacked_f32;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (total_n + 15) / 16, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = bank.weights, .offset = bank.weights_off, .index = 1 },
                .{ .buffer = bank.scales, .offset = bank.scales_off, .index = 2 },
                .{ .buffer = outs[0].buf, .offset = outs[0].offset, .index = 3 },
                .{ .buffer = outs[1].buf, .offset = outs[1].offset, .index = 4 },
                .{ .buffer = outs[2].buf, .offset = outs[2].offset, .index = 5 },
                .{ .buffer = outs[3].buf, .offset = outs[3].offset, .index = 6 },
            },
            &.{BytesBinding.fromValue(StackedHint8Params, &p, 7)},
        );
    }

    fn encodeF16M32(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        act_buf: *const Buffer,
        act_off: u64,
        bank: Hint8BankView,
        outs: [4]BufSlice,
        out_is_bf16: bool,
        m: u32,
        padded: bool,
        contiguous_out: bool,
        softcap: f32,
    ) void {
        const padded_m32 = padded and act_off + 32 * bank.cols * @sizeOf(f16) <= act_buf.logical_bytes;
        var p = StackedHint8Params{
            .m = m,
            .k = @intCast(bank.cols),
            .num_blocks = @intCast(bank.numBlocks()),
            .num_slices = @intCast(bank.num_slices),
            .slice_rows = @splat(0),
            .scale_offsets = bank.scale_elem_offsets,
            .flags = @as(u32, @intFromBool(contiguous_out)) | (@as(u32, @intFromBool(padded_m32)) << 1) | (@as(u32, @intFromBool(out_is_bf16)) << 2),
            .softcap = softcap,
        };
        for (0..bank.num_slices) |i| p.slice_rows[i] = @intCast(bank.slice_rows[i]);
        enc.dispatchThreadgroupsFast(
            &self.matmul_i8_hint8_pc_f16in_32x32_sg4.?,
            .{ (bank.totalRows() + 31) / 32, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = act_buf, .offset = act_off, .index = 0 },
                .{ .buffer = bank.weights, .offset = bank.weights_off, .index = 1 },
                .{ .buffer = bank.scales, .offset = bank.scales_off, .index = 2 },
                .{ .buffer = outs[0].buf, .offset = outs[0].offset, .index = 3 },
                .{ .buffer = outs[1].buf, .offset = outs[1].offset, .index = 4 },
                .{ .buffer = outs[2].buf, .offset = outs[2].offset, .index = 5 },
                .{ .buffer = outs[3].buf, .offset = outs[3].offset, .index = 6 },
            },
            &.{BytesBinding.fromValue(StackedHint8Params, &p, 7)},
        );
    }

    pub fn encodeHint8Linear(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        act_buf: *const Buffer,
        act_off: u64,
        act_scales_buf: *const Buffer,
        act_scales_off: u64,
        mat: Hint8MatrixView,
        out_buf: *const Buffer,
        out_off: u64,
        out_is_bf16: bool,
        m: u32,
        x_padded_m16: bool,
        softcap: f32,
    ) void {
        const n: u32 = @intCast(mat.rows);
        const k: u32 = @intCast(mat.cols);
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);

        if (m == 1 or !self.supports_nax) {
            const p = LinearHint8Params{ .m = m, .n = n, .k = k, .num_blocks = nb, .seed = mat.seed, .softcap = softcap };
            const pipe = if (mat.is_per_channel)
                (if (out_is_bf16) &self.gemv_hint8_pc_prerotated_bf16out else &self.gemv_hint8_pc_prerotated_f32)
            else
                (if (out_is_bf16) &self.gemv_hint8_b256_prerotated_bf16out else &self.gemv_hint8_b256_prerotated_f32);
            const rows_per_tg: u32 = if (mat.is_per_channel) 4 else 8;
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ (n + rows_per_tg - 1) / rows_per_tg, m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = act_buf, .offset = act_off, .index = 0 },
                    .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 1 },
                    .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 2 },
                    .{ .buffer = out_buf, .offset = out_off, .index = 3 },
                },
                &.{BytesBinding.fromValue(LinearHint8Params, &p, 4)},
            );
            return;
        }

        if (m <= 8) {
            self.encodeHint8DualFp16(enc, act_buf, act_off, mat, out_buf, out_off, out_is_bf16, m, x_padded_m16, softcap);
            return;
        }

        if (m <= 16) {
            const p = LinearHint8Params{
                .m = m,
                .n = n,
                .k = k,
                .num_blocks = nb,
                .flags = if (x_padded_m16) 2 else 0,
                .seed = mat.seed,
                .softcap = softcap,
            };
            const bufs = [_]BufferBinding{
                .{ .buffer = act_buf, .offset = act_off, .index = 0 },
                .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 1 },
                .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 2 },
                .{ .buffer = out_buf, .offset = out_off, .index = 3 },
            };
            const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearHint8Params, &p, 4)};
            const tiles_n = (n + 31) / 32;
            if (mat.is_per_channel) {
                const use_sg8 = (n <= 4096 and (k % 512) == 0);
                const pipe = if (use_sg8)
                    (if (out_is_bf16) &self.matmul_i8_hint8_pc_f16in_16x32_sg8_bf16out.? else &self.matmul_i8_hint8_pc_f16in_16x32_sg8_f32.?)
                else
                    (if (out_is_bf16) &self.matmul_i8_hint8_pc_f16in_16x32_sg4_bf16out.? else &self.matmul_i8_hint8_pc_f16in_16x32_sg4_f32.?);
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ if (use_sg8) @as(u64, 256) else 128, 1, 1 }, &bufs, &bytes);
            } else {
                const pipe = if (out_is_bf16) &self.matmul_i8_hint8_b256_f16in_16x32_sg4_bf16out.? else &self.matmul_i8_hint8_b256_f16in_16x32_sg4_f32.?;
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
            }
            return;
        }

        if (self.useF16M32(m, mat.is_per_channel)) {
            const out = BufSlice{ .buf = out_buf, .offset = out_off };
            self.encodeF16M32(enc, act_buf, act_off, .{
                .weights = mat.weights,
                .weights_off = mat.weights_off,
                .scales = mat.scales,
                .scales_off = mat.scales_off,
                .num_slices = 1,
                .cols = mat.cols,
                .slice_rows = .{ mat.rows, 0, 0, 0 },
            }, @splat(out), out_is_bf16, m, x_padded_m16, true, softcap);
            return;
        }

        // Prefill W8A8 NAX
        const p = LinearHint8Params{ .m = m, .n = n, .k = k, .num_blocks = nb, .seed = mat.seed, .softcap = softcap };
        const bufs = [_]BufferBinding{
            .{ .buffer = act_buf, .offset = act_off, .index = 0 },
            .{ .buffer = act_scales_buf, .offset = act_scales_off, .index = 1 },
            .{ .buffer = mat.weights, .offset = mat.weights_off, .index = 2 },
            .{ .buffer = mat.scales, .offset = mat.scales_off, .index = 3 },
            .{ .buffer = out_buf, .offset = out_off, .index = 4 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearHint8Params, &p, 5)};
        const tiles_x = (n + 127) / 128;
        if (mat.is_per_channel) {
            if (m >= 65) {
                const pipe = if (out_is_bf16) &self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_bf16out.? else &self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32.?;
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_x, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, &bufs, &bytes);
            } else {
                const pipe = if (out_is_bf16) &self.matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_bf16out.? else &self.matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_f32.?;
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_x, (m + 63) / 64, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
            }
        } else {
            const pipe = if (out_is_bf16) &self.matmul_i8_w8a8_nax_b256_layouts_bf16out.? else &self.matmul_i8_w8a8_nax_b256_layouts_f32.?;
            enc.dispatchThreadgroupsFast(pipe, .{ tiles_x, (m + 63) / 64, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    pub fn encodeHint8Stacked(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        act_buf: *const Buffer,
        act_off: u64,
        act_scales_buf: *const Buffer,
        act_scales_off: u64,
        bank: Hint8BankView,
        outs: [4]BufSlice,
        out_is_bf16: bool,
        m: u32,
        x_padded_m16: bool,
        contiguous_out: bool,
    ) void {
        const total_n: u32 = @intCast(bank.totalRows());
        const k: u32 = @intCast(bank.cols);
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);

        if (m == 1 or !self.supports_nax) {
            const p = StackedHint8Params{
                .m = m,
                .k = k,
                .num_blocks = nb,
                .num_slices = @intCast(bank.num_slices),
                .slice_rows = .{
                    @intCast(bank.slice_rows[0]),
                    @intCast(bank.slice_rows[1]),
                    @intCast(bank.slice_rows[2]),
                    @intCast(bank.slice_rows[3]),
                },
                .scale_offsets = bank.scale_elem_offsets,
                .flags = if (contiguous_out) 1 else 0,
                .seed = bank.seed,
            };
            const pipe = if (bank.is_per_channel)
                (if (out_is_bf16) &self.gemv_hint8_pc_prerotated_stacked_bf16out else &self.gemv_hint8_pc_prerotated_stacked_f32)
            else
                (if (out_is_bf16) &self.gemv_hint8_b256_prerotated_stacked_bf16out else &self.gemv_hint8_b256_prerotated_stacked_f32);
            const rows_per_tg: u32 = if (bank.is_per_channel) 4 else 8;
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ (total_n + rows_per_tg - 1) / rows_per_tg, m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = act_buf, .offset = act_off, .index = 0 },
                    .{ .buffer = bank.weights, .offset = bank.weights_off, .index = 1 },
                    .{ .buffer = bank.scales, .offset = bank.scales_off, .index = 2 },
                    .{ .buffer = outs[0].buf, .offset = outs[0].offset, .index = 3 },
                    .{ .buffer = outs[1].buf, .offset = outs[1].offset, .index = 4 },
                    .{ .buffer = outs[2].buf, .offset = outs[2].offset, .index = 5 },
                    .{ .buffer = outs[3].buf, .offset = outs[3].offset, .index = 6 },
                },
                &.{BytesBinding.fromValue(StackedHint8Params, &p, 7)},
            );
            return;
        }

        if (m <= 8) {
            self.encodeHint8DualFp16Stacked(enc, act_buf, act_off, bank, outs, out_is_bf16, m, x_padded_m16, contiguous_out);
            return;
        }

        if (m <= 16) {
            const p = StackedHint8Params{
                .m = m,
                .k = k,
                .num_blocks = nb,
                .num_slices = @intCast(bank.num_slices),
                .slice_rows = .{
                    @intCast(bank.slice_rows[0]),
                    @intCast(bank.slice_rows[1]),
                    @intCast(bank.slice_rows[2]),
                    @intCast(bank.slice_rows[3]),
                },
                .scale_offsets = bank.scale_elem_offsets,
                .flags = (if (contiguous_out) @as(u32, 1) else 0) | (if (x_padded_m16) @as(u32, 2) else 0),
                .seed = bank.seed,
            };
            const bufs = [_]BufferBinding{
                .{ .buffer = act_buf, .offset = act_off, .index = 0 },
                .{ .buffer = bank.weights, .offset = bank.weights_off, .index = 1 },
                .{ .buffer = bank.scales, .offset = bank.scales_off, .index = 2 },
                .{ .buffer = outs[0].buf, .offset = outs[0].offset, .index = 3 },
                .{ .buffer = outs[1].buf, .offset = outs[1].offset, .index = 4 },
                .{ .buffer = outs[2].buf, .offset = outs[2].offset, .index = 5 },
                .{ .buffer = outs[3].buf, .offset = outs[3].offset, .index = 6 },
            };
            const bytes = [_]BytesBinding{BytesBinding.fromValue(StackedHint8Params, &p, 7)};
            const tiles_n = (total_n + 31) / 32;
            if (bank.is_per_channel) {
                const use_sg8 = (total_n <= 4096 and (k % 512) == 0);
                const pipe = if (use_sg8)
                    (if (out_is_bf16) &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_bf16out.? else &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_f32.?)
                else
                    (if (out_is_bf16) &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_bf16out.? else &self.matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_f32.?);
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ if (use_sg8) @as(u64, 256) else 128, 1, 1 }, &bufs, &bytes);
            } else {
                const pipe = if (out_is_bf16) &self.matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_bf16out.? else &self.matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_f32.?;
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_n, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
            }
            return;
        }

        if (self.useF16M32(m, bank.is_per_channel)) {
            self.encodeF16M32(enc, act_buf, act_off, bank, outs, out_is_bf16, m, x_padded_m16, contiguous_out, 0);
            return;
        }

        // Prefill W8A8 NAX Stacked4
        const p = StackedHint8Params{
            .m = m,
            .k = k,
            .num_blocks = nb,
            .num_slices = @intCast(bank.num_slices),
            .slice_rows = .{
                @intCast(bank.slice_rows[0]),
                @intCast(bank.slice_rows[1]),
                @intCast(bank.slice_rows[2]),
                @intCast(bank.slice_rows[3]),
            },
            .scale_offsets = bank.scale_elem_offsets,
            .flags = if (contiguous_out) 1 else 0,
            .seed = bank.seed,
        };
        const bufs = [_]BufferBinding{
            .{ .buffer = act_buf, .offset = act_off, .index = 0 },
            .{ .buffer = act_scales_buf, .offset = act_scales_off, .index = 1 },
            .{ .buffer = bank.weights, .offset = bank.weights_off, .index = 2 },
            .{ .buffer = bank.scales, .offset = bank.scales_off, .index = 3 },
            .{ .buffer = outs[0].buf, .offset = outs[0].offset, .index = 4 },
            .{ .buffer = outs[1].buf, .offset = outs[1].offset, .index = 5 },
            .{ .buffer = outs[2].buf, .offset = outs[2].offset, .index = 6 },
            .{ .buffer = outs[3].buf, .offset = outs[3].offset, .index = 7 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(StackedHint8Params, &p, 8)};
        const tiles_x = (total_n + 127) / 128;
        if (bank.is_per_channel) {
            if (m >= 65) {
                const pipe = if (out_is_bf16) &self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_bf16out.? else &self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32.?;
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_x, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, &bufs, &bytes);
            } else {
                const pipe = if (out_is_bf16) &self.matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_bf16out.? else &self.matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_f32.?;
                enc.dispatchThreadgroupsFast(pipe, .{ tiles_x, (m + 63) / 64, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
            }
        } else {
            const pipe = if (out_is_bf16) &self.matmul_i8_w8a8_nax_b256_layouts_stacked4_bf16out.? else &self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32.?;
            enc.dispatchThreadgroupsFast(pipe, .{ tiles_x, (m + 63) / 64, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
        }
    }

    // ---- LM Head Encoders (Argmax, Logits, TopK-Stats — reusable by DFlash2 & DSpark) ----

    pub fn encodeHint8LmHeadArgmax(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_f32_buf: *const Buffer,
        x_f32_off: u64,
        scratch_act_buf: *const Buffer,
        scratch_act_off: u64,
        unembed: Hint8MatrixView,
        partial_vals: *const Buffer,
        pv_off: u64,
        partial_ids: *const Buffer,
        pi_off: u64,
        partial_flags: *const Buffer,
        pf_off: u64,
        out_ids: *const Buffer,
        oi_off: u64,
        out_vals: *const Buffer,
        ov_off: u64,
        out_flags: *const Buffer,
        of_off: u64,
        m: u32,
        out_tok_offset: u32,
        softcap: f32,
    ) void {
        const vocab_size: u32 = @intCast(unembed.rows);
        const k: u32 = @intCast(unembed.cols);
        const nb = k / @as(u32, HINT8_BLOCK_SIZE);

        const use_dual_16x128 = false;
        const num_tgs = (vocab_size + 63) / 64;

        // 1. Rotate x_f32 -> scratch_act
        if (m == 1 or !self.supports_nax) {
            self.encodeRotateToF32(enc, x_f32_buf, x_f32_off, false, scratch_act_buf, scratch_act_off, m, k, unembed.seed);
        } else if (m <= 8) {
            self.encodeRotateToDualFp16(enc, x_f32_buf, x_f32_off, false, scratch_act_buf, scratch_act_off, m, k, unembed.seed);
        } else {
            self.encodeRotateToF16(enc, x_f32_buf, x_f32_off, false, scratch_act_buf, scratch_act_off, m, k, unembed.seed);
        }
        enc.memoryBarrier();

        // 2. Stage-1 Argmax (128 vocab rows/TG on Dual-FP16 16x128, 64 rows/TG otherwise)
        const p = LmHeadArgmaxHint8Params{
            .m = m,
            .vocab_size = vocab_size,
            .k = k,
            .num_blocks = nb,
            .num_tgs_per_row = num_tgs,
            .flags = 2, // scratch_act is always >= 16 * k * 2 bytes
            .out_tok_offset = out_tok_offset,
            .softcap = softcap,
        };
        const s1_bufs = [_]BufferBinding{
            .{ .buffer = scratch_act_buf, .offset = scratch_act_off, .index = 0 },
            .{ .buffer = unembed.weights, .offset = unembed.weights_off, .index = 1 },
            .{ .buffer = unembed.scales, .offset = unembed.scales_off, .index = 2 },
            .{ .buffer = partial_vals, .offset = pv_off, .index = 3 },
            .{ .buffer = partial_ids, .offset = pi_off, .index = 4 },
            .{ .buffer = partial_flags, .offset = pf_off, .index = 5 },
        };
        const s1_bytes = [_]BytesBinding{BytesBinding.fromValue(LmHeadArgmaxHint8Params, &p, 6)};

        if (m == 1 or !self.supports_nax) {
            const pipe = if (unembed.is_per_channel) &self.lm_head_argmax_hint8_pc_m1 else &self.lm_head_argmax_hint8_b256_m1;
            enc.dispatchThreadgroupsFast(pipe, .{ num_tgs, m, 1 }, .{ 128, 1, 1 }, &s1_bufs, &s1_bytes);
        } else if (m <= 8) {
            if (use_dual_16x128) {
                enc.dispatchThreadgroupsFast(&self.lm_head_argmax_hint8_pc_dualfp16_16x128.?, .{ num_tgs, 1, 1 }, .{ 128, 1, 1 }, &s1_bufs, &s1_bytes);
            } else if (unembed.is_per_channel) {
                enc.dispatchThreadgroupsFast(&self.lm_head_argmax_hint8_pc_dualfp16.?, .{ num_tgs, 1, 1 }, .{ 256, 1, 1 }, &s1_bufs, &s1_bytes);
            } else {
                enc.dispatchThreadgroupsFast(&self.lm_head_argmax_hint8_b256_dualfp16.?, .{ num_tgs, 1, 1 }, .{ 128, 1, 1 }, &s1_bufs, &s1_bytes);
            }
        } else {
            if (unembed.is_per_channel) {
                enc.dispatchThreadgroupsFast(&self.lm_head_argmax_hint8_pc_f16in.?, .{ num_tgs, 1, 1 }, .{ 256, 1, 1 }, &s1_bufs, &s1_bytes);
            } else {
                enc.dispatchThreadgroupsFast(&self.lm_head_argmax_hint8_b256_f16in.?, .{ num_tgs, 1, 1 }, .{ 128, 1, 1 }, &s1_bufs, &s1_bytes);
            }
        }
        enc.memoryBarrier();

        // 3. Stage-2 Reduction (+ optional softcap on winning value)
        enc.dispatchThreadgroupsFast(
            &self.lm_head_argmax_hint8_stage2,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = partial_vals, .offset = pv_off, .index = 0 },
                .{ .buffer = partial_ids, .offset = pi_off, .index = 1 },
                .{ .buffer = partial_flags, .offset = pf_off, .index = 2 },
                .{ .buffer = out_ids, .offset = oi_off, .index = 3 },
                .{ .buffer = out_vals, .offset = ov_off, .index = 4 },
                .{ .buffer = out_flags, .offset = of_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(LmHeadArgmaxHint8Params, &p, 6)},
        );
    }

    pub fn encodeHint8LmHeadLogits(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_f32_buf: *const Buffer,
        x_f32_off: u64,
        scratch_act_buf: *const Buffer,
        scratch_act_off: u64,
        scratch_scales_buf: *const Buffer,
        scratch_scales_off: u64,
        unembed: Hint8MatrixView,
        logits_buf: *const Buffer,
        logits_off: u64,
        m: u32,
        softcap: f32,
    ) void {
        const k: u32 = @intCast(unembed.cols);
        self.encodePrepActAuto(
            enc,
            x_f32_buf,
            x_f32_off,
            false,
            scratch_act_buf,
            scratch_act_off,
            scratch_scales_buf,
            scratch_scales_off,
            m,
            k,
            unembed.is_per_channel,
            unembed.seed,
        );
        enc.memoryBarrier();
        self.encodeHint8Linear(
            enc,
            scratch_act_buf,
            scratch_act_off,
            scratch_scales_buf,
            scratch_scales_off,
            unembed,
            logits_buf,
            logits_off,
            false,
            m,
            true,
            softcap,
        );
    }

    pub fn encodeHint8LmHeadTopkStats(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_dual_buf: *const Buffer,
        x_dual_off: u64,
        unembed: Hint8MatrixView,
        logits_buf: *const Buffer,
        logits_off: u64,
        tile_max: *const Buffer,
        tm_off: u64,
        tile_sum_exp: *const Buffer,
        tse_off: u64,
        m: u32,
        inv_temp: f32,
        softcap: f32,
    ) void {
        const vocab_size: u32 = @intCast(unembed.rows);
        const k: u32 = @intCast(unembed.cols);
        const num_tiles_n = (vocab_size + 63) / 64;
        const p = LmHeadTopkStatsHint8Params{
            .m = m,
            .vocab_size = vocab_size,
            .k = k,
            .num_tiles_n = num_tiles_n,
            .flags = 2,
            .inv_temp = inv_temp,
            .softcap = softcap,
        };
        enc.dispatchThreadgroupsFast(
            &self.lm_head_topk_stats_dualfp16_hint8_pc.?,
            .{ num_tiles_n, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_dual_buf, .offset = x_dual_off, .index = 0 },
                .{ .buffer = unembed.weights, .offset = unembed.weights_off, .index = 1 },
                .{ .buffer = unembed.scales, .offset = unembed.scales_off, .index = 2 },
                .{ .buffer = logits_buf, .offset = logits_off, .index = 3 },
                .{ .buffer = tile_max, .offset = tm_off, .index = 4 },
                .{ .buffer = tile_sum_exp, .offset = tse_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(LmHeadTopkStatsHint8Params, &p, 6)},
        );
    }

    /// Fused creative HINT8-PC LM Head + Softcap + Tile-Max/SumExp + Stage-2 Tile-Skipping Bitonic Top-K.
    /// Reuses caller's `tile_max_buf`/`tile_sum_exp_buf` (`m * ceil(vocab_size / 64)` f32s each, e.g.
    /// `unembed_partial_vals`/`unembed_partial_ids`) with zero extra scratch. Returns `false` if unsupported
    /// (B256, `m == 0`, `m > 16`, `top_k == 0`, `top_k > 128`, or non-NAX for `m > 1`).
    pub fn encodeHint8LmHeadTopkSumexp(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_f32_buf: *const Buffer,
        x_f32_off: u64,
        scratch_act_buf: *const Buffer,
        scratch_act_off: u64,
        unembed: Hint8MatrixView,
        logits_buf: *const Buffer,
        logits_off: u64,
        tile_max_buf: *const Buffer,
        tile_max_off: u64,
        tile_sum_exp_buf: *const Buffer,
        tile_sum_exp_off: u64,
        topk_ids_buf: *const Buffer,
        topk_ids_off: u64,
        topk_vals_buf: *const Buffer,
        topk_vals_off: u64,
        topk_flags_buf: *const Buffer,
        topk_flags_off: u64,
        topk_sum_exp_buf: *const Buffer,
        topk_sum_exp_off: u64,
        m: u32,
        top_k: u32,
        inv_temp: f32,
        softcap: f32,
    ) bool {
        if (!unembed.is_per_channel or m == 0 or m > 16 or top_k == 0 or top_k > 128) return false;
        if (m > 1 and !self.supports_nax) return false;

        const vocab_size: u32 = @intCast(unembed.rows);
        const k: u32 = @intCast(unembed.cols);
        const num_tiles_n = (vocab_size + 63) / 64;

        // 1. Rotate x_f32 -> scratch_act
        if (m == 1) {
            self.encodeRotateToF32(enc, x_f32_buf, x_f32_off, false, scratch_act_buf, scratch_act_off, m, k, unembed.seed);
        } else if (m <= 8) {
            self.encodeRotateToDualFp16(enc, x_f32_buf, x_f32_off, false, scratch_act_buf, scratch_act_off, m, k, unembed.seed);
        } else {
            self.encodeRotateToF16(enc, x_f32_buf, x_f32_off, false, scratch_act_buf, scratch_act_off, m, k, unembed.seed);
        }
        enc.memoryBarrier();

        // 2. Stage-1 Fused LM Head + Softcap + Tile-Max + Tile-SumExp (64 cols/TG)
        const s1_p = LmHeadTopkStatsHint8Params{
            .m = m,
            .vocab_size = vocab_size,
            .k = k,
            .num_tiles_n = num_tiles_n,
            .flags = 2,
            .inv_temp = inv_temp,
            .softcap = softcap,
        };
        const s1_bufs = [_]BufferBinding{
            .{ .buffer = scratch_act_buf, .offset = scratch_act_off, .index = 0 },
            .{ .buffer = unembed.weights, .offset = unembed.weights_off, .index = 1 },
            .{ .buffer = unembed.scales, .offset = unembed.scales_off, .index = 2 },
            .{ .buffer = logits_buf, .offset = logits_off, .index = 3 },
            .{ .buffer = tile_max_buf, .offset = tile_max_off, .index = 4 },
            .{ .buffer = tile_sum_exp_buf, .offset = tile_sum_exp_off, .index = 5 },
        };
        const s1_bytes = [_]BytesBinding{BytesBinding.fromValue(LmHeadTopkStatsHint8Params, &s1_p, 6)};

        if (m == 1) {
            enc.dispatchThreadgroupsFast(&self.lm_head_topk_stats_m1_hint8_pc, .{ num_tiles_n, m, 1 }, .{ 128, 1, 1 }, &s1_bufs, &s1_bytes);
        } else if (m <= 8) {
            enc.dispatchThreadgroupsFast(&self.lm_head_topk_stats_dualfp16_hint8_pc.?, .{ num_tiles_n, 1, 1 }, .{ 256, 1, 1 }, &s1_bufs, &s1_bytes);
        } else {
            enc.dispatchThreadgroupsFast(&self.lm_head_topk_stats_f16in_hint8_pc.?, .{ num_tiles_n, 1, 1 }, .{ 256, 1, 1 }, &s1_bufs, &s1_bytes);
        }
        enc.memoryBarrier();

        // 3. Stage-2 Exact Tile-Skipping Bitonic Top-K + Sum-Exp
        const s2_p = LmHeadTopkFromTilesStatsHint8Params{
            .m = m,
            .vocab_size = vocab_size,
            .top_k = top_k,
            .num_tiles_n = num_tiles_n,
            .tile_n = 64,
            .inv_temp = inv_temp,
        };
        enc.dispatchThreadgroupsFast(
            &self.lm_head_topk_from_tiles_stats_hint8,
            .{ 1, m, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = logits_buf, .offset = logits_off, .index = 0 },
                .{ .buffer = tile_max_buf, .offset = tile_max_off, .index = 1 },
                .{ .buffer = tile_sum_exp_buf, .offset = tile_sum_exp_off, .index = 2 },
                .{ .buffer = topk_ids_buf, .offset = topk_ids_off, .index = 3 },
                .{ .buffer = topk_vals_buf, .offset = topk_vals_off, .index = 4 },
                .{ .buffer = topk_flags_buf, .offset = topk_flags_off, .index = 5 },
                .{ .buffer = topk_sum_exp_buf, .offset = topk_sum_exp_off, .index = 6 },
            },
            &.{BytesBinding.fromValue(LmHeadTopkFromTilesStatsHint8Params, &s2_p, 7)},
        );
        return true;
    }

    /// Parallel multi-row (`m = 1..8`) Dual-FP16 HINT8-PC LM Head Top-K Stage 1 (shares target's
    /// HINT8-PC unembed directly for DFlash2 with 0 extra unembed VRAM!).
    pub fn encodeHint8LmHeadTopKStage1(
        self: *const Hint8KernelLib,
        enc: *ComputeEncoder,
        x_dual_buf: *const Buffer,
        x_dual_off: u64,
        unembed: Hint8MatrixView,
        partial_vals: *const Buffer,
        pv_off: u64,
        partial_ids: *const Buffer,
        pi_off: u64,
        m: u32,
        top_k: u32,
        x_padded_m16: bool,
    ) void {
        const vocab_size: u32 = @intCast(unembed.rows);
        const k: u32 = @intCast(unembed.cols);
        const num_tgs = (vocab_size + 63) / 64;
        const p = LmHeadTopKHint8Params{
            .m = m,
            .vocab_size = vocab_size,
            .k = k,
            .num_tgs_per_row = num_tgs,
            .top_k = top_k,
            .flags = if (x_padded_m16) 2 else 0,
        };
        enc.dispatchThreadgroupsFast(
            &self.lm_head_topk_hint8_pc_dualfp16.?,
            .{ num_tgs, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_dual_buf, .offset = x_dual_off, .index = 0 },
                .{ .buffer = unembed.weights, .offset = unembed.weights_off, .index = 1 },
                .{ .buffer = unembed.scales, .offset = unembed.scales_off, .index = 2 },
                .{ .buffer = partial_vals, .offset = pv_off, .index = 3 },
                .{ .buffer = partial_ids, .offset = pi_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(LmHeadTopKHint8Params, &p, 5)},
        );
    }
};

// ---------------------------------------------------------------------------
// Load-Time Streaming GPU Quantization from Official BF16 Safetensors
// (Memory-disciplined: stages through small transient buffer + madvise MADV_DONTNEED)
// ---------------------------------------------------------------------------

pub fn isReplacedByHint8(name: []const u8) bool {
    if (std.mem.eql(u8, name, "model.llm.unembed.weight")) return true;
    if (!std.mem.startsWith(u8, name, "model.llm.layers.")) return false;
    return std.mem.endsWith(u8, name, ".attn.wq_du.weight") or
        std.mem.endsWith(u8, name, ".attn.wk_dv.weight") or
        std.mem.endsWith(u8, name, ".attn.wv_dv.weight") or
        std.mem.endsWith(u8, name, ".attn.wr_du.weight") or
        std.mem.endsWith(u8, name, ".attn.wo_ud.weight") or
        std.mem.endsWith(u8, name, ".attn.gate_attn.weight") or
        std.mem.endsWith(u8, name, ".attn.attn_sink_proj.weight");
}

/// Advises the OS to drop clean file-backed mmap pages for `[start, end)` inside `mapped`
/// (shrinking conservatively inward to whole pages so neighboring tensors are never touched).
pub fn adviseDontNeedRange(mapped: []align(std.heap.page_size_min) u8, start: usize, end: usize) void {
    const page_sz = std.heap.pageSize();
    const p_start = alignUp(start, page_sz);
    const p_end = end & ~(page_sz - 1);
    if (p_end > p_start and p_end <= mapped.len) {
        _ = std.c.madvise(@ptrCast(@alignCast(mapped.ptr + p_start)), p_end - p_start, std.c.MADV.DONTNEED);
    }
}

/// GPU-quantizes all `K % 256 == 0` dense attention projections (24 layers) + `unembed`
/// directly from `sharded` into 2 compact `.private` GPU buffers (`owned_weights_buf`, `owned_scales_buf`)
/// using a small 128 MiB transient staging buffer and `madvise(MADV_DONTNEED)` on replaced source pages.
pub fn quantizeFromBf16Sharded(
    allocator: std.mem.Allocator,
    device: *Device,
    hint8_kernels: *const Hint8KernelLib,
    cfg: *const Inkling2Config,
    sharded: *const model.ShardedSafetensors,
    mode: DenseQuantMode,
    seed: u32,
) !Inkling2Hint8Weights {
    std.debug.assert(mode.isHint8());
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const R = cfg.relDim();
    const n_heads = cfg.num_attention_heads;
    const V_unpad = cfg.unpadded_vocab_size;
    const n_layers = cfg.num_hidden_layers;
    const is_pc = mode.isPerChannel();

    if (H % HINT8_BLOCK_SIZE != 0 or Q % HINT8_BLOCK_SIZE != 0) {
        return error.UnsupportedQuantization;
    }

    const layers = try allocator.alloc(Hint8LayerBanks, n_layers);
    errdefer allocator.free(layers);

    // 1. Plan exact 256B-aligned offsets in consolidated weight & scale buffers
    var w_off: usize = 0;
    var s_off: usize = 0;

    for (0..n_layers) |li| {
        // qrg_bank = [q_proj, r_proj, gate_proj, sink_proj], K = H
        const qrg_rows = [_]usize{ Q, R, Q, n_heads };
        const qrg_p = Hint8Bank.planBankOffsets(H, &qrg_rows, is_pc);
        w_off = alignUp(w_off, HINT8_SLICE_ALIGN);
        s_off = alignUp(s_off, HINT8_SLICE_ALIGN);
        const qrg_bank = Hint8BankOffsets{
            .w_off = @intCast(w_off),
            .s_off = @intCast(s_off),
            .num_slices = 4,
            .cols = H,
            .slice_rows = qrg_p.slice_rows,
            .weight_offsets = qrg_p.weight_offsets,
            .scale_offsets = qrg_p.scale_offsets,
            .scale_elem_offsets = qrg_p.scale_elem_offsets,
        };
        w_off += qrg_p.weight_bytes;
        s_off += qrg_p.scale_bytes;

        // kv_bank = [k_proj, v_proj], K = H
        const kv_rows = [_]usize{ KV, KV };
        const kv_p = Hint8Bank.planBankOffsets(H, &kv_rows, is_pc);
        w_off = alignUp(w_off, HINT8_SLICE_ALIGN);
        s_off = alignUp(s_off, HINT8_SLICE_ALIGN);
        const kv_bank = Hint8BankOffsets{
            .w_off = @intCast(w_off),
            .s_off = @intCast(s_off),
            .num_slices = 2,
            .cols = H,
            .slice_rows = kv_p.slice_rows,
            .weight_offsets = kv_p.weight_offsets,
            .scale_offsets = kv_p.scale_offsets,
            .scale_elem_offsets = kv_p.scale_elem_offsets,
        };
        w_off += kv_p.weight_bytes;
        s_off += kv_p.scale_bytes;

        // o_proj [H, Q], K = Q
        w_off = alignUp(w_off, HINT8_SLICE_ALIGN);
        s_off = alignUp(s_off, HINT8_SLICE_ALIGN);
        const o_proj = Hint8MatrixOffsets{
            .w_off = @intCast(w_off),
            .s_off = @intCast(s_off),
            .rows = H,
            .cols = Q,
        };
        w_off += H * Q;
        s_off += (if (is_pc) H else (Q / HINT8_BLOCK_SIZE) * H) * @sizeOf(f32);

        layers[li] = .{
            .qrg_bank = qrg_bank,
            .kv_bank = kv_bank,
            .o_proj = o_proj,
        };
    }

    // unembed [V_unpad, H], K = H
    w_off = alignUp(w_off, HINT8_SLICE_ALIGN);
    s_off = alignUp(s_off, HINT8_SLICE_ALIGN);
    const unembed = Hint8MatrixOffsets{
        .w_off = @intCast(w_off),
        .s_off = @intCast(s_off),
        .rows = V_unpad,
        .cols = H,
    };
    w_off += V_unpad * H;
    s_off += (if (is_pc) V_unpad else (H / HINT8_BLOCK_SIZE) * V_unpad) * @sizeOf(f32);

    var w_buf = try Buffer.initWithTier(device, @max(alignUp(w_off, 256), 256), .private, .long_lived);
    errdefer w_buf.deinit();
    var s_buf = try Buffer.initWithTier(device, @max(alignUp(s_off, 256), 256), .private, .long_lived);
    errdefer s_buf.deinit();

    // Small transient staging buffer (<= 128 MiB) so we never wire 2.22 GB of BF16 pages!
    const layer_bf16_bytes = (Q + R + Q + n_heads + KV + KV) * H * 2 + H * Q * 2;
    const stage_bytes: usize = @max(alignUp(layer_bf16_bytes, 4096), 64 * 1024 * 1024);
    var stage_buf = try Buffer.initWithTier(device, stage_bytes, .shared, .transient);
    defer stage_buf.deinit();
    const stage_slice = try stage_buf.asBytesMut();

    var name_buf: [192]u8 = undefined;

    // 2. Quantize all 24 layers (1 layer per small CB, immediately advising MADV_DONTNEED on source pages)
    for (0..n_layers) |li| {
        const L = &layers[li];
        const q_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wq_du.weight", .{li}) catch unreachable;
        const q_raw = sharded.tensorBytes(q_name) catch return error.MissingWeight;
        const r_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wr_du.weight", .{li}) catch unreachable;
        const r_raw = sharded.tensorBytes(r_name) catch return error.MissingWeight;
        const g_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}) catch unreachable;
        const g_raw = sharded.tensorBytes(g_name) catch return error.MissingWeight;
        const sk_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}) catch unreachable;
        const sk_raw = sharded.tensorBytes(sk_name) catch return error.MissingWeight;
        const k_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}) catch unreachable;
        const k_raw = sharded.tensorBytes(k_name) catch return error.MissingWeight;
        const v_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}) catch unreachable;
        const v_raw = sharded.tensorBytes(v_name) catch return error.MissingWeight;
        const o_name = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}) catch unreachable;
        const o_raw = sharded.tensorBytes(o_name) catch return error.MissingWeight;

        const raws = [_][]const u8{ q_raw, r_raw, g_raw, sk_raw, k_raw, v_raw, o_raw };
        var st_offs: [7]usize = undefined;
        var cur: usize = 0;
        for (raws, 0..) |raw, idx| {
            cur = alignUp(cur, 64);
            st_offs[idx] = cur;
            @memcpy(stage_slice[cur .. cur + raw.len], raw);
            cur += raw.len;
        }

        // Drop source mmap pages immediately after copying into transient stage
        const tnames = [_][]const u8{
            "attn.wq_du.weight",
            "attn.wr_du.weight",
            "attn.gate_attn.weight",
            "attn.attn_sink_proj.weight",
            "attn.wk_dv.weight",
            "attn.wv_dv.weight",
            "attn.wo_ud.weight",
        };
        for (tnames) |tn| {
            const full = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.{s}", .{ li, tn }) catch unreachable;
            if (sharded.locateTensor(full)) |loc| {
                if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                    adviseDontNeedRange(mapped, loc.file_offset, loc.file_offset + loc.byte_len);
                }
            } else |_| {}
        }

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        // qrg_bank slices 0..3
        inline for (0..4) |si| {
            hint8_kernels.encodeConvertBf16ToHint8(
                &enc,
                &stage_buf,
                @intCast(st_offs[si]),
                &w_buf,
                L.qrg_bank.w_off + L.qrg_bank.weight_offsets[si],
                &s_buf,
                L.qrg_bank.s_off + L.qrg_bank.scale_offsets[si],
                @intCast(L.qrg_bank.slice_rows[si]),
                @intCast(H),
                is_pc,
                seed,
            );
        }
        // kv_bank slices 0..1
        inline for (0..2) |si| {
            hint8_kernels.encodeConvertBf16ToHint8(
                &enc,
                &stage_buf,
                @intCast(st_offs[4 + si]),
                &w_buf,
                L.kv_bank.w_off + L.kv_bank.weight_offsets[si],
                &s_buf,
                L.kv_bank.s_off + L.kv_bank.scale_offsets[si],
                @intCast(L.kv_bank.slice_rows[si]),
                @intCast(H),
                is_pc,
                seed,
            );
        }
        // o_proj
        hint8_kernels.encodeConvertBf16ToHint8(
            &enc,
            &stage_buf,
            @intCast(st_offs[6]),
            &w_buf,
            L.o_proj.w_off,
            &s_buf,
            L.o_proj.s_off,
            @intCast(H),
            @intCast(Q),
            is_pc,
            seed,
        );

        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_quant_layer");
    }

    // 3. Stream-quantize `unembed` in row chunks fitting inside `stage_bytes`
    {
        const u_raw = sharded.tensorBytes("model.llm.unembed.weight") catch return error.MissingWeight;
        const row_bf16_bytes = H * 2;
        const chunk_rows_max = @max(@as(usize, 1), stage_bytes / row_bf16_bytes);
        if (is_pc) {
            var row_start: usize = 0;
            while (row_start < V_unpad) {
                const chunk_rows = @min(chunk_rows_max, V_unpad - row_start);
                const src_byte_start = row_start * row_bf16_bytes;
                const src_byte_len = chunk_rows * row_bf16_bytes;
                @memcpy(stage_slice[0..src_byte_len], u_raw[src_byte_start .. src_byte_start + src_byte_len]);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                hint8_kernels.encodeConvertBf16ToHint8(
                    &enc,
                    &stage_buf,
                    0,
                    &w_buf,
                    unembed.w_off + @as(u64, @intCast(row_start * H)),
                    &s_buf,
                    unembed.s_off + @as(u64, @intCast(row_start * @sizeOf(f32))),
                    @intCast(chunk_rows),
                    @intCast(H),
                    true,
                    seed,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "hint8_quant_unembed");

                if (sharded.locateTensor("model.llm.unembed.weight")) |loc| {
                    if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                        adviseDontNeedRange(mapped, loc.file_offset + src_byte_start, loc.file_offset + src_byte_start + src_byte_len);
                    }
                } else |_| {}
                row_start += chunk_rows;
            }
        } else {
            // B256 scales are block-major `[num_blocks, V_unpad]`: convert chunks into temp scale buffer or scatter per block
            const num_blocks = H / HINT8_BLOCK_SIZE;
            var tmp_s = try Buffer.initWithTier(device, num_blocks * chunk_rows_max * @sizeOf(f32), .shared, .transient);
            defer tmp_s.deinit();
            var full_s_stage = try Buffer.initWithTier(device, num_blocks * V_unpad * @sizeOf(f32), .shared, .transient);
            defer full_s_stage.deinit();
            const full_s_f32 = try full_s_stage.asSliceMut(f32);

            var row_start: usize = 0;
            while (row_start < V_unpad) {
                const chunk_rows = @min(chunk_rows_max, V_unpad - row_start);
                const src_byte_start = row_start * row_bf16_bytes;
                const src_byte_len = chunk_rows * row_bf16_bytes;
                @memcpy(stage_slice[0..src_byte_len], u_raw[src_byte_start .. src_byte_start + src_byte_len]);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                hint8_kernels.encodeConvertBf16ToHint8(
                    &enc,
                    &stage_buf,
                    0,
                    &w_buf,
                    unembed.w_off + @as(u64, @intCast(row_start * H)),
                    &tmp_s,
                    0,
                    @intCast(chunk_rows),
                    @intCast(H),
                    false,
                    seed,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "hint8_quant_unembed_b256");

                const tmp_f32 = try tmp_s.asSliceConst(f32);
                for (0..num_blocks) |b| {
                    @memcpy(full_s_f32[b * V_unpad + row_start ..][0..chunk_rows], tmp_f32[b * chunk_rows ..][0..chunk_rows]);
                }

                if (sharded.locateTensor("model.llm.unembed.weight")) |loc| {
                    if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                        adviseDontNeedRange(mapped, loc.file_offset + src_byte_start, loc.file_offset + src_byte_start + src_byte_len);
                    }
                } else |_| {}
                row_start += chunk_rows;
            }
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(&full_s_stage, 0, &s_buf, unembed.s_off, @intCast(num_blocks * V_unpad * @sizeOf(f32)));
            _ = try cmd.commitAndWait(null, "hint8_upload_unembed_b256_scales");
        }
    }

    return .{
        .allocator = allocator,
        .mode = mode,
        .seed = seed,
        .owned_weights_buf = w_buf,
        .owned_scales_buf = s_buf,
        .zc_buf_idx = null,
        .layers = layers,
        .unembed = unembed,
    };
}

// ---------------------------------------------------------------------------
// Load-Time Streaming GPU Quantization for Vision Tower (`inkling2_vision`)
// ---------------------------------------------------------------------------

pub const HINT8_CKPT_VIS_PROJ_IN_W_NAME = "model.visual.proj_in_hint8.weight";
pub const HINT8_CKPT_VIS_PROJ_IN_S_NAME = "model.visual.proj_in_hint8.scale";
pub const HINT8_CKPT_VIS_PROJ_OUT_W_NAME = "model.visual.proj_out_hint8.weight";
pub const HINT8_CKPT_VIS_PROJ_OUT_S_NAME = "model.visual.proj_out_hint8.scale";

pub fn isVisionLinearReplacedByHint8(name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "model.visual.")) return false;
    if (std.mem.eql(u8, name, "model.visual.proj_in.weight")) return true;
    if (std.mem.eql(u8, name, "model.visual.proj_out.weight")) return true;
    return std.mem.endsWith(u8, name, ".self_attn.q_proj.weight") or
        std.mem.endsWith(u8, name, ".self_attn.k_proj.weight") or
        std.mem.endsWith(u8, name, ".self_attn.v_proj.weight") or
        std.mem.endsWith(u8, name, ".self_attn.out_proj.weight") or
        std.mem.endsWith(u8, name, ".mlp.c_fc.weight") or
        std.mem.endsWith(u8, name, ".mlp.c_proj.weight");
}

pub fn canQuantizeVisionHint8(vc: config_mod.VisionConfig) bool {
    const H = vc.hidden_size;
    const VM = vc.mlpDim();
    const MG = vc.mergedHiddenDim();
    const PH = vc.projection_hidden_dim;
    return (H >= HINT8_BLOCK_SIZE and (H % HINT8_BLOCK_SIZE) == 0) and
        (VM >= HINT8_BLOCK_SIZE and (VM % HINT8_BLOCK_SIZE) == 0) and
        (MG >= HINT8_BLOCK_SIZE and (MG % HINT8_BLOCK_SIZE) == 0) and
        (PH >= HINT8_BLOCK_SIZE and (PH % HINT8_BLOCK_SIZE) == 0);
}

pub fn checkpointHasVisionHint8(sharded: *const model.ShardedSafetensors) bool {
    return sharded.findTensor(HINT8_CKPT_VIS_PROJ_IN_W_NAME) != null and
        sharded.findTensor(HINT8_CKPT_VIS_PROJ_IN_S_NAME) != null and
        sharded.findTensor(HINT8_CKPT_VIS_PROJ_OUT_W_NAME) != null and
        sharded.findTensor(HINT8_CKPT_VIS_PROJ_OUT_S_NAME) != null;
}

/// GPU-quantizes all 2D `inkling2_vision` ViT + projector linear weights (`q/k/v/out`, `fc1/fc2`,
/// `proj_in`, `proj_out`) to `HINT8-PC` via a compact `.transient` staging buffer + immediate
/// `madvise(MADV_DONTNEED)` on replaced BF16 mmap pages. Keeps `patch_embedding`, `pos_emb`,
/// `cls_emb`, norms, biases, and `ls_1/ls_2` in BF16.
pub fn quantizeVisionFromBf16Sharded(
    allocator: std.mem.Allocator,
    device: *Device,
    hint8_kernels: *const Hint8KernelLib,
    vc: config_mod.VisionConfig,
    sharded: *const model.ShardedSafetensors,
    seed: u32,
) !VisionHint8Weights {
    if (!canQuantizeVisionHint8(vc)) return error.UnsupportedQuantization;
    const H = vc.hidden_size;
    const VM = vc.mlpDim();
    const MG = vc.mergedHiddenDim();
    const PH = vc.projection_hidden_dim;
    const TH = vc.text_hidden_size;

    const layers = try allocator.alloc(VisionHint8LayerOffsets, vc.num_hidden_layers);
    errdefer allocator.free(layers);

    var w_off: usize = 0;
    var s_off: usize = 0;
    const PlanMat = struct {
        w_off: *usize,
        s_off: *usize,
        fn add(self: @This(), rows: usize, cols: usize) Hint8MatrixOffsets {
            const wo = alignUp(self.w_off.*, HINT8_SLICE_ALIGN);
            const so = alignUp(self.s_off.*, HINT8_SLICE_ALIGN);
            self.w_off.* = wo + rows * cols;
            self.s_off.* = so + rows * @sizeOf(f32);
            return .{ .w_off = @intCast(wo), .s_off = @intCast(so), .rows = rows, .cols = cols };
        }
    };
    const pm = PlanMat{ .w_off = &w_off, .s_off = &s_off };

    for (0..vc.num_hidden_layers) |li| {
        layers[li] = .{
            .q = pm.add(H, H),
            .k = pm.add(H, H),
            .v = pm.add(H, H),
            .o = pm.add(H, H),
            .fc1 = pm.add(VM, H),
            .fc2 = pm.add(H, VM),
        };
    }
    const proj_in = pm.add(PH, MG);
    const proj_out = pm.add(TH, PH);

    var w_buf = try Buffer.initWithTier(device, @max(alignUp(w_off, 256), 256), .private, .long_lived);
    errdefer w_buf.deinit();
    var s_buf = try Buffer.initWithTier(device, @max(alignUp(s_off, 256), 256), .private, .long_lived);
    errdefer s_buf.deinit();

    // Compact transient staging buffer (<= 64 MiB: fits 2 ViT layers or proj_in + proj_out)
    const layer_bf16_bytes = alignUp(4 * H * H * 2 + 2 * VM * H * 2 + 6 * 64, 4096);
    const proj_bf16_bytes = alignUp(PH * MG * 2 + TH * PH * 2 + 128, 4096);
    const stage_bytes = @max(layer_bf16_bytes, proj_bf16_bytes);
    var stage_buf = try Buffer.initWithTier(device, stage_bytes, .shared, .transient);
    defer stage_buf.deinit();
    const stage_slice = try stage_buf.asBytesMut();

    var name_buf: [192]u8 = undefined;
    const suffixes = [_][]const u8{
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.out_proj.weight",
        "mlp.c_fc.weight",
        "mlp.c_proj.weight",
    };

    for (0..vc.num_hidden_layers) |li| {
        const L = &layers[li];
        const mats = [_]Hint8MatrixOffsets{ L.q, L.k, L.v, L.o, L.fc1, L.fc2 };
        var st_offs: [6]usize = undefined;
        var cur: usize = 0;
        for (suffixes, mats, 0..) |sfx, mat, idx| {
            const full = std.fmt.bufPrint(&name_buf, "model.visual.backbone.layers.{d}.{s}", .{ li, sfx }) catch unreachable;
            const raw = sharded.tensorBytes(full) catch return error.MissingWeight;
            if (raw.len != mat.rows * mat.cols * 2) return error.WeightShapeMismatch;
            cur = alignUp(cur, 64);
            st_offs[idx] = cur;
            @memcpy(stage_slice[cur .. cur + raw.len], raw);
            cur += raw.len;
            if (sharded.locateTensor(full)) |loc| {
                if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                    adviseDontNeedRange(mapped, loc.file_offset, loc.file_offset + loc.byte_len);
                }
            } else |_| {}
        }

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        for (mats, 0..) |mat, idx| {
            hint8_kernels.encodeConvertBf16ToHint8(
                &enc,
                &stage_buf,
                @intCast(st_offs[idx]),
                &w_buf,
                mat.w_off,
                &s_buf,
                mat.s_off,
                @intCast(mat.rows),
                @intCast(mat.cols),
                true,
                seed,
            );
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_quant_vision_layer");
    }

    // Quantize 2-layer projector (proj_in + proj_out) in 1 CB
    {
        const pi_raw = sharded.tensorBytes("model.visual.proj_in.weight") catch return error.MissingWeight;
        const po_raw = sharded.tensorBytes("model.visual.proj_out.weight") catch return error.MissingWeight;
        if (pi_raw.len != PH * MG * 2 or po_raw.len != TH * PH * 2) return error.WeightShapeMismatch;

        const pi_st: usize = 0;
        @memcpy(stage_slice[pi_st .. pi_st + pi_raw.len], pi_raw);
        const po_st = alignUp(pi_raw.len, 64);
        @memcpy(stage_slice[po_st .. po_st + po_raw.len], po_raw);

        for ([_][]const u8{ "model.visual.proj_in.weight", "model.visual.proj_out.weight" }) |pn| {
            if (sharded.locateTensor(pn)) |loc| {
                if (sharded.shards[loc.shard_idx].mmapSlice()) |mapped| {
                    adviseDontNeedRange(mapped, loc.file_offset, loc.file_offset + loc.byte_len);
                }
            } else |_| {}
        }

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        hint8_kernels.encodeConvertBf16ToHint8(&enc, &stage_buf, @intCast(pi_st), &w_buf, proj_in.w_off, &s_buf, proj_in.s_off, @intCast(PH), @intCast(MG), true, seed);
        hint8_kernels.encodeConvertBf16ToHint8(&enc, &stage_buf, @intCast(po_st), &w_buf, proj_out.w_off, &s_buf, proj_out.s_off, @intCast(TH), @intCast(PH), true, seed);
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_quant_vision_proj");
    }

    return .{
        .allocator = allocator,
        .seed = seed,
        .owned_weights_buf = w_buf,
        .owned_scales_buf = s_buf,
        .zc_buf_idx = null,
        .layers = layers,
        .proj_in = proj_in,
        .proj_out = proj_out,
    };
}

// ---------------------------------------------------------------------------
// Offline 64B/256B-Aligned Zero-Copy HINT8 Safetensors Checkpoint Writer
// ---------------------------------------------------------------------------

pub const HINT8_CKPT_UNEMBED_W_NAME = "model.llm.unembed_hint8.weight";
pub const HINT8_CKPT_UNEMBED_S_NAME = "model.llm.unembed_hint8.scale";

pub fn checkpointHasHint8(sharded: *const model.ShardedSafetensors) ?DenseQuantMode {
    const info = sharded.findTensor(HINT8_CKPT_UNEMBED_S_NAME) orelse return null;
    if (info.shape.len == 2) return .hint8_b256;
    return .hint8_pc;
}

const OutTensorEntry = struct {
    name: []const u8,
    owned_name: bool = false,
    dtype: model.safetensors.DType,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    ndim: usize = 0,
    data_start: usize = 0,
    data_end: usize = 0,
    src_kind: enum { verbatim_shard, hint8_weights, hint8_scales, vis_hint8_weights, vis_hint8_scales },
    src_offset: usize = 0,
    byte_len: usize = 0,
};

fn writeAllPosix(fd: std.posix.fd_t, data: []const u8) !void {
    var written: usize = 0;
    while (written < data.len) {
        const chunk = @min(data.len - written, 64 * 1024 * 1024);
        const rc = std.c.write(fd, data.ptr + written, chunk);
        if (rc < 0) {
            const err = std.posix.errno(rc);
            if (err == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        written += @intCast(rc);
    }
}

/// Converts an official `thinkingmachines/Inkling-2-Mini` checkpoint directory into a 64B/256B-aligned
/// zero-copy `HINT8` checkpoint directory (`model.safetensors` + metadata/tokenizer/mtp files)
/// that loads in <300 ms with zero load-time quantization and ~1.5-1.8 GB smaller footprint.
pub fn convertCheckpointToHint8(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_dir: []const u8,
    mode: DenseQuantMode,
    include_vision: bool,
) !void {
    if (!mode.isHint8()) return error.InvalidConfig;
    const cfg = try Inkling2Config.parseFromDir(allocator, dir, io, src_dir);

    var hint8_kernels = try Hint8KernelLib.init(device);
    defer hint8_kernels.deinit();

    const index_path = try std.fs.path.join(allocator, &.{ src_dir, "model.safetensors.index.json" });
    defer allocator.free(index_path);
    var sharded = blk: {
        if (model.ShardedSafetensors.openIndexFile(allocator, dir, io, index_path)) |s| {
            break :blk s;
        } else |_| {
            const single_path = try std.fs.path.join(allocator, &.{ src_dir, "model.safetensors" });
            defer allocator.free(single_path);
            break :blk try model.ShardedSafetensors.openSingleFile(allocator, dir, io, single_path);
        }
    };
    defer sharded.deinit();

    std.debug.print("Quantizing Inkling-2-Mini dense projections to {s} on GPU...\n", .{mode.name()});
    var h8 = try quantizeFromBf16Sharded(allocator, device, &hint8_kernels, &cfg, &sharded, mode, HINT8_SEED);
    defer h8.deinit();

    const quant_vision = include_vision and cfg.has_vision and
        canQuantizeVisionHint8(cfg.vision) and
        sharded.findTensor("model.visual.proj_in.weight") != null;

    var vh8: ?VisionHint8Weights = null;
    defer if (vh8) |*v| v.deinit();
    if (quant_vision) {
        std.debug.print("Quantizing Inkling-2-Mini vision tower (140 linears) to HINT8-PC on GPU...\n", .{});
        vh8 = try quantizeVisionFromBf16Sharded(allocator, device, &hint8_kernels, cfg.vision, &sharded, HINT8_SEED);
    }

    // Blit private HINT8 weight & scale buffers back to shared staging for disk write
    const w_total: usize = @intCast(h8.owned_weights_buf.?.logical_bytes);
    const s_total: usize = @intCast(h8.owned_scales_buf.?.logical_bytes);
    var w_host = try Buffer.initWithTier(device, w_total, .shared, .transient);
    defer w_host.deinit();
    var s_host = try Buffer.initWithTier(device, s_total, .shared, .transient);
    defer s_host.deinit();

    var vw_host: ?Buffer = null;
    defer if (vw_host) |*b| b.deinit();
    var vs_host: ?Buffer = null;
    defer if (vs_host) |*b| b.deinit();
    if (vh8) |*v| {
        vw_host = try Buffer.initWithTier(device, @intCast(v.owned_weights_buf.?.logical_bytes), .shared, .transient);
        vs_host = try Buffer.initWithTier(device, @intCast(v.owned_scales_buf.?.logical_bytes), .shared, .transient);
    }

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&h8.owned_weights_buf.?, 0, &w_host, 0, @intCast(w_total));
        try cmd.encodeBlitCopy(&h8.owned_scales_buf.?, 0, &s_host, 0, @intCast(s_total));
        if (vh8) |*v| {
            try cmd.encodeBlitCopy(&v.owned_weights_buf.?, 0, &vw_host.?, 0, v.owned_weights_buf.?.logical_bytes);
            try cmd.encodeBlitCopy(&v.owned_scales_buf.?, 0, &vs_host.?, 0, v.owned_scales_buf.?.logical_bytes);
        }
        _ = try cmd.commitAndWait(null, "hint8_readback_for_save");
    }
    const w_bytes = try w_host.asBytesConst();
    const s_bytes = try s_host.asBytesConst();
    const vw_bytes: []const u8 = if (vw_host) |*b| try b.asBytesConst() else &.{};
    const vs_bytes: []const u8 = if (vs_host) |*b| try b.asBytesConst() else &.{};

    try dir.createDirPath(io, out_dir);

    // Build output tensor table: verbatim non-replaced tensors + 256B-aligned HINT8 banks
    var entries: std.ArrayList(OutTensorEntry) = .empty;
    defer {
        for (entries.items) |e| {
            if (e.owned_name) allocator.free(e.name);
        }
        entries.deinit(allocator);
    }

    // Collect verbatim tensors (sorted by name for deterministic output)
    var verbatim_names: std.ArrayList([]const u8) = .empty;
    defer verbatim_names.deinit(allocator);
    for (sharded.shards) |*sh| {
        for (sh.entries) |te| {
            if (isReplacedByHint8(te.name)) continue;
            if (!include_vision and std.mem.startsWith(u8, te.name, "model.visual.")) continue;
            if (quant_vision and isVisionLinearReplacedByHint8(te.name)) continue;
            try verbatim_names.append(allocator, te.name);
        }
    }
    std.mem.sort([]const u8, verbatim_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var cur_off: usize = 0;
    for (verbatim_names.items) |tname| {
        const info = sharded.findTensor(tname).?;
        cur_off = alignUp(cur_off, 64);
        var e = OutTensorEntry{
            .name = info.name,
            .owned_name = false,
            .dtype = info.dtype,
            .ndim = info.shape.len,
            .data_start = cur_off,
            .data_end = cur_off + info.byteLen(),
            .src_kind = .verbatim_shard,
            .byte_len = info.byteLen(),
        };
        for (info.shape, 0..) |d, di| e.shape[di] = d;
        cur_off = e.data_end;
        try entries.append(allocator, e);
    }

    // Add HINT8 stacked banks & unembed (256B-aligned)
    const H = cfg.hidden_size;
    const Q = cfg.qDim();
    const is_pc = mode.isPerChannel();
    for (0..cfg.num_hidden_layers) |li| {
        const L = &h8.layers[li];
        // qrg_bank
        {
            const total_r = L.qrg_bank.slice_rows[0] + L.qrg_bank.slice_rows[1] + L.qrg_bank.slice_rows[2] + L.qrg_bank.slice_rows[3];
            const w_len = total_r * H;
            cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
            try entries.append(allocator, .{
                .name = try std.fmt.allocPrint(allocator, "model.llm.layers.{d}.attn.qrg_hint8.weight", .{li}),
                .owned_name = true,
                .dtype = .i8,
                .shape = .{ total_r, H, 0, 0 },
                .ndim = 2,
                .data_start = cur_off,
                .data_end = cur_off + w_len,
                .src_kind = .hint8_weights,
                .src_offset = @intCast(L.qrg_bank.w_off),
                .byte_len = w_len,
            });
            cur_off += w_len;

            const qrg_p = Hint8Bank.planBankOffsets(H, L.qrg_bank.slice_rows[0..4], is_pc);
            cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
            try entries.append(allocator, .{
                .name = try std.fmt.allocPrint(allocator, "model.llm.layers.{d}.attn.qrg_hint8.scale", .{li}),
                .owned_name = true,
                .dtype = .f32,
                .shape = .{ qrg_p.scale_bytes / 4, 0, 0, 0 },
                .ndim = 1,
                .data_start = cur_off,
                .data_end = cur_off + qrg_p.scale_bytes,
                .src_kind = .hint8_scales,
                .src_offset = @intCast(L.qrg_bank.s_off),
                .byte_len = qrg_p.scale_bytes,
            });
            cur_off += qrg_p.scale_bytes;
        }
        // kv_bank
        {
            const total_r = L.kv_bank.slice_rows[0] + L.kv_bank.slice_rows[1];
            const w_len = total_r * H;
            cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
            try entries.append(allocator, .{
                .name = try std.fmt.allocPrint(allocator, "model.llm.layers.{d}.attn.kv_hint8.weight", .{li}),
                .owned_name = true,
                .dtype = .i8,
                .shape = .{ total_r, H, 0, 0 },
                .ndim = 2,
                .data_start = cur_off,
                .data_end = cur_off + w_len,
                .src_kind = .hint8_weights,
                .src_offset = @intCast(L.kv_bank.w_off),
                .byte_len = w_len,
            });
            cur_off += w_len;

            const kv_p = Hint8Bank.planBankOffsets(H, L.kv_bank.slice_rows[0..2], is_pc);
            cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
            try entries.append(allocator, .{
                .name = try std.fmt.allocPrint(allocator, "model.llm.layers.{d}.attn.kv_hint8.scale", .{li}),
                .owned_name = true,
                .dtype = .f32,
                .shape = .{ kv_p.scale_bytes / 4, 0, 0, 0 },
                .ndim = 1,
                .data_start = cur_off,
                .data_end = cur_off + kv_p.scale_bytes,
                .src_kind = .hint8_scales,
                .src_offset = @intCast(L.kv_bank.s_off),
                .byte_len = kv_p.scale_bytes,
            });
            cur_off += kv_p.scale_bytes;
        }
        // o_proj
        {
            const w_len = H * Q;
            cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
            try entries.append(allocator, .{
                .name = try std.fmt.allocPrint(allocator, "model.llm.layers.{d}.attn.o_hint8.weight", .{li}),
                .owned_name = true,
                .dtype = .i8,
                .shape = .{ H, Q, 0, 0 },
                .ndim = 2,
                .data_start = cur_off,
                .data_end = cur_off + w_len,
                .src_kind = .hint8_weights,
                .src_offset = @intCast(L.o_proj.w_off),
                .byte_len = w_len,
            });
            cur_off += w_len;

            const s_elems = if (is_pc) H else (Q / HINT8_BLOCK_SIZE) * H;
            const s_len = s_elems * 4;
            cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
            try entries.append(allocator, .{
                .name = try std.fmt.allocPrint(allocator, "model.llm.layers.{d}.attn.o_hint8.scale", .{li}),
                .owned_name = true,
                .dtype = .f32,
                .shape = if (is_pc) .{ H, 0, 0, 0 } else .{ Q / HINT8_BLOCK_SIZE, H, 0, 0 },
                .ndim = if (is_pc) 1 else 2,
                .data_start = cur_off,
                .data_end = cur_off + s_len,
                .src_kind = .hint8_scales,
                .src_offset = @intCast(L.o_proj.s_off),
                .byte_len = s_len,
            });
            cur_off += s_len;
        }
    }
    // unembed
    {
        const V = cfg.unpadded_vocab_size;
        const w_len = V * H;
        cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
        try entries.append(allocator, .{
            .name = HINT8_CKPT_UNEMBED_W_NAME,
            .owned_name = false,
            .dtype = .i8,
            .shape = .{ V, H, 0, 0 },
            .ndim = 2,
            .data_start = cur_off,
            .data_end = cur_off + w_len,
            .src_kind = .hint8_weights,
            .src_offset = @intCast(h8.unembed.w_off),
            .byte_len = w_len,
        });
        cur_off += w_len;

        const s_elems = if (is_pc) V else (H / HINT8_BLOCK_SIZE) * V;
        const s_len = s_elems * 4;
        cur_off = alignUp(cur_off, HINT8_SLICE_ALIGN);
        try entries.append(allocator, .{
            .name = HINT8_CKPT_UNEMBED_S_NAME,
            .owned_name = false,
            .dtype = .f32,
            .shape = if (is_pc) .{ V, 0, 0, 0 } else .{ H / HINT8_BLOCK_SIZE, V, 0, 0 },
            .ndim = if (is_pc) 1 else 2,
            .data_start = cur_off,
            .data_end = cur_off + s_len,
            .src_kind = .hint8_scales,
            .src_offset = @intCast(h8.unembed.s_off),
            .byte_len = s_len,
        });
        cur_off += s_len;
    }

    // Add HINT8-PC Vision Tower matrices (256B-aligned)
    if (vh8) |*v| {
        const appendVisMat = struct {
            fn add(
                alloc: std.mem.Allocator,
                list: *std.ArrayList(OutTensorEntry),
                off: *usize,
                w_name: []const u8,
                s_name: []const u8,
                owned_names: bool,
                mat: Hint8MatrixOffsets,
            ) !void {
                const w_len = mat.rows * mat.cols;
                off.* = alignUp(off.*, HINT8_SLICE_ALIGN);
                try list.append(alloc, .{
                    .name = w_name,
                    .owned_name = owned_names,
                    .dtype = .i8,
                    .shape = .{ mat.rows, mat.cols, 0, 0 },
                    .ndim = 2,
                    .data_start = off.*,
                    .data_end = off.* + w_len,
                    .src_kind = .vis_hint8_weights,
                    .src_offset = @intCast(mat.w_off),
                    .byte_len = w_len,
                });
                off.* += w_len;

                const s_len = mat.rows * 4;
                off.* = alignUp(off.*, HINT8_SLICE_ALIGN);
                try list.append(alloc, .{
                    .name = s_name,
                    .owned_name = owned_names,
                    .dtype = .f32,
                    .shape = .{ mat.rows, 0, 0, 0 },
                    .ndim = 1,
                    .data_start = off.*,
                    .data_end = off.* + s_len,
                    .src_kind = .vis_hint8_scales,
                    .src_offset = @intCast(mat.s_off),
                    .byte_len = s_len,
                });
                off.* += s_len;
            }
        }.add;

        const vis_tags = [_][]const u8{
            "self_attn.q_hint8",
            "self_attn.k_hint8",
            "self_attn.v_hint8",
            "self_attn.o_hint8",
            "mlp.fc1_hint8",
            "mlp.fc2_hint8",
        };
        for (v.layers, 0..) |vl, li| {
            const mats = [_]Hint8MatrixOffsets{ vl.q, vl.k, vl.v, vl.o, vl.fc1, vl.fc2 };
            for (vis_tags, mats) |tag, mat| {
                const wn = try std.fmt.allocPrint(allocator, "model.visual.backbone.layers.{d}.{s}.weight", .{ li, tag });
                const sn = try std.fmt.allocPrint(allocator, "model.visual.backbone.layers.{d}.{s}.scale", .{ li, tag });
                try appendVisMat(allocator, &entries, &cur_off, wn, sn, true, mat);
            }
        }
        try appendVisMat(allocator, &entries, &cur_off, HINT8_CKPT_VIS_PROJ_IN_W_NAME, HINT8_CKPT_VIS_PROJ_IN_S_NAME, false, v.proj_in);
        try appendVisMat(allocator, &entries, &cur_off, HINT8_CKPT_VIS_PROJ_OUT_W_NAME, HINT8_CKPT_VIS_PROJ_OUT_S_NAME, false, v.proj_out);
    }

    // Serialize JSON header padded with spaces so `8 + header.len` is 256B-aligned!
    var header_buf: std.ArrayList(u8) = .empty;
    defer header_buf.deinit(allocator);
    try header_buf.appendSlice(allocator, "{\"__metadata__\":{\"format\":\"refract_inkling2_hint8\",\"hint8_mode\":\"");
    try header_buf.appendSlice(allocator, mode.name());
    try header_buf.appendSlice(allocator, "\",\"hint8_seed\":\"0x52454652\"");
    if (quant_vision) {
        try header_buf.appendSlice(allocator, ",\"vision_hint8\":\"hint8-pc\"");
    }
    try header_buf.append(allocator, '}');

    var tmp_num: [256]u8 = undefined;
    for (entries.items) |e| {
        try header_buf.appendSlice(allocator, ",\"");
        try header_buf.appendSlice(allocator, e.name);
        try header_buf.appendSlice(allocator, "\":{\"dtype\":\"");
        try header_buf.appendSlice(allocator, e.dtype.name());
        try header_buf.appendSlice(allocator, "\",\"shape\":[");
        for (0..e.ndim) |di| {
            if (di > 0) try header_buf.append(allocator, ',');
            const s = std.fmt.bufPrint(&tmp_num, "{d}", .{e.shape[di]}) catch unreachable;
            try header_buf.appendSlice(allocator, s);
        }
        const offs = std.fmt.bufPrint(&tmp_num, "],\"data_offsets\":[{d},{d}]}}", .{ e.data_start, e.data_end }) catch unreachable;
        try header_buf.appendSlice(allocator, offs);
    }
    try header_buf.append(allocator, '}');
    while ((8 + header_buf.items.len) % HINT8_SLICE_ALIGN != 0) {
        try header_buf.append(allocator, ' ');
    }

    // Write `model.safetensors` sequentially
    const out_sf_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
    defer allocator.free(out_sf_path);
    var out_file = try dir.createFile(io, out_sf_path, .{ .truncate = true });
    defer out_file.close(io);

    var hdr_len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_le, @intCast(header_buf.items.len), .little);
    try writeAllPosix(out_file.handle, &hdr_len_le);
    try writeAllPosix(out_file.handle, header_buf.items);

    const zero_pad: [HINT8_SLICE_ALIGN]u8 = @splat(0);
    var written_payload: usize = 0;
    for (entries.items) |e| {
        if (e.data_start > written_payload) {
            const pad = e.data_start - written_payload;
            try writeAllPosix(out_file.handle, zero_pad[0..pad]);
            written_payload += pad;
        }
        const src_data: []const u8 = switch (e.src_kind) {
            .verbatim_shard => try sharded.tensorBytes(e.name),
            .hint8_weights => w_bytes[e.src_offset .. e.src_offset + e.byte_len],
            .hint8_scales => s_bytes[e.src_offset .. e.src_offset + e.byte_len],
            .vis_hint8_weights => vw_bytes[e.src_offset .. e.src_offset + e.byte_len],
            .vis_hint8_scales => vs_bytes[e.src_offset .. e.src_offset + e.byte_len],
        };
        try writeAllPosix(out_file.handle, src_data);
        written_payload += src_data.len;
    }

    // Copy companion config/tokenizer/drafter files
    const companion_files = [_][]const u8{
        "config.json",
        "hf_quant_config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "processor_config.json",
        "mtp.safetensors",
    };
    for (companion_files) |fname| {
        const sp = try std.fs.path.join(allocator, &.{ src_dir, fname });
        defer allocator.free(sp);
        const dp = try std.fs.path.join(allocator, &.{ out_dir, fname });
        defer allocator.free(dp);
        dir.copyFile(sp, dir, dp, io, .{}) catch {};
    }

    const total_file_bytes = 8 + header_buf.items.len + written_payload;
    std.debug.print(
        "Wrote 256B-aligned zero-copy {s} checkpoint to {s}: {d:.2} GiB ({d} tensors, vision_hint8={})\n",
        .{
            mode.name(),
            out_sf_path,
            @as(f64, @floatFromInt(total_file_bytes)) / (1024.0 * 1024.0 * 1024.0),
            entries.items.len,
            quant_vision,
        },
    );
}
