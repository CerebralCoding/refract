const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const reference = @import("../reference/mod.zig");
const training = @import("../training/mod.zig");
const teacher = @import("teacher.zig");
const conv_init = @import("init.zig");
const calibrate = @import("calibrate.zig");

const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const Profiler = metal.Profiler;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const LossConfig = photon.LossConfig;
const MAX_LEVELS = photon.MAX_LEVELS;
const StackConfig = training.StackConfig;
const DeterministicRng = reference.DeterministicRng;
const TeacherConfig = teacher.TeacherConfig;
const TeacherWeights = teacher.TeacherWeights;
const TrainableMask = calibrate.TrainableMask;
const MaskedGrads = calibrate.MaskedGrads;
const TeacherDistillCache = calibrate.TeacherDistillCache;
const DistillLossConfig = calibrate.DistillLossConfig;
const StepLossMetrics = calibrate.StepLossMetrics;
const HiddenAlignLossConfig = calibrate.HiddenAlignLossConfig;
const HiddenAlignMetrics = calibrate.HiddenAlignMetrics;

pub const Error = calibrate.Error || MetalError || error{
    EmptyBatch,
    MismatchedSequenceLength,
    UnsupportedBatchMask,
    TeacherShapeMismatch,
};

pub const TrainPrecision = enum {
    bf16_nax,
    f32,

    pub fn parse(text: []const u8) ?TrainPrecision {
        if (std.mem.eql(u8, text, "bf16-nax")) return .bf16_nax;
        if (std.mem.eql(u8, text, "f32")) return .f32;
        return null;
    }

    pub fn name(self: TrainPrecision) []const u8 {
        return switch (self) {
            .bf16_nax => "bf16-nax",
            .f32 => "f32",
        };
    }

    pub fn resolve(requested: TrainPrecision, train_kernels: *const TrainKernelLib) TrainPrecision {
        return switch (requested) {
            .f32 => .f32,
            .bf16_nax => if (train_kernels.hasBf16Nax()) .bf16_nax else .f32,
        };
    }
};

pub const KlMode = enum {
    topk64,
    full,

    pub fn parse(text: []const u8) ?KlMode {
        if (std.mem.eql(u8, text, "topk64")) return .topk64;
        if (std.mem.eql(u8, text, "full")) return .full;
        return null;
    }

    pub fn name(self: KlMode) []const u8 {
        return switch (self) {
            .topk64 => "topk64",
            .full => "full",
        };
    }
};

pub const TeacherTapSpec = struct {
    tap_e1: ?usize = null,
    tap_e2: ?usize = null,
    tap_d2: ?usize = null,
    /// When true, applies unit-weight RMSNorm to intermediate taps (`e1/e2/d2`) so they match
    /// PHOTON intermediate stack `final_norm = 1.0` outputs. When false, exports raw residual streams
    /// (used for closed-form Ridge regression adapter init onto pre-layer hidden manifolds).
    norm_intermediate_taps: bool = true,
};

pub const TeacherHiddenBatch = struct {
    h_final: SharedView, // [B * T, D] post-final_norm, pre-lm_head
    h_e1: ?SharedView = null,
    h_e2: ?SharedView = null,
    h_d2: ?SharedView = null,
};

pub const TeacherTopKBatch = struct {
    ids: SharedU32View, // [B * (T - 1) * top_k]
    probs: SharedView, // [B * (T - 1) * top_k]
    top_k: usize,
    block_attn: ?SharedView = null, // [B, num_metas, num_metas]
    block_attn_metas: usize = 0,
};

pub const TeacherLogitsBlockAttnBatch = struct {
    logits: SharedView, // [B * T, V]
    block_attn: ?SharedView = null, // [B, num_metas, num_metas]
    block_attn_metas: usize = 0,
};

const ALIGN_BYTES: usize = 64;
const MAX_GRAD_NORM_TGS_PER_TENSOR: usize = 32;

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const rc = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (rc != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn divCeil(num: usize, den: usize) usize {
    return (num + den - 1) / den;
}

// ---------------------------------------------------------------------------
// Unified-Memory Shared Views & Bump Arena
// ---------------------------------------------------------------------------

pub const SharedView = struct {
    slice: BufferSlice,
    data: []f32,
};

pub const SharedU32View = struct {
    slice: BufferSlice,
    data: []u32,
};

pub const SharedU16View = struct {
    slice: BufferSlice,
    data: []u16,
};

const SharedArena = struct {
    allocator: std.mem.Allocator,
    buf: ?*Buffer = null,
    base_bytes: []u8 = &.{},
    capacity: usize = 0,
    cursor: usize = 0,

    fn init(allocator: std.mem.Allocator) SharedArena {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *SharedArena) void {
        if (self.buf) |b| {
            b.deinit();
            self.allocator.destroy(b);
            self.buf = null;
        }
        self.base_bytes = &.{};
        self.capacity = 0;
        self.cursor = 0;
    }

    fn ensureCapacity(self: *SharedArena, device: *Device, needed_bytes: usize) (MetalError || core.CoreError || std.mem.Allocator.Error)!void {
        const req = @max(alignUp(needed_bytes, ALIGN_BYTES), ALIGN_BYTES);
        if (self.buf != null and self.capacity >= req) {
            self.cursor = 0;
            return;
        }
        if (self.buf) |b| {
            b.deinit();
            self.allocator.destroy(b);
            self.buf = null;
        }
        const b = try self.allocator.create(Buffer);
        errdefer self.allocator.destroy(b);
        b.* = try device.allocShared(req);
        errdefer b.deinit();
        const raw = try b.asBytesMut();
        self.buf = b;
        self.base_bytes = raw;
        self.capacity = req;
        self.cursor = 0;
    }

    fn reset(self: *SharedArena) void {
        self.cursor = 0;
    }

    fn allocFloats(self: *SharedArena, count: usize) SharedView {
        const byte_len = @max(count * @sizeOf(f32), @sizeOf(f32));
        const off = alignUp(self.cursor, ALIGN_BYTES);
        const end = off + byte_len;
        std.debug.assert(end <= self.capacity);
        self.cursor = end;
        const ptr: [*]f32 = @ptrCast(@alignCast(self.base_bytes.ptr + off));
        return .{
            .slice = BufferSlice.at(self.buf.?, @intCast(off)),
            .data = ptr[0..count],
        };
    }

    fn allocU32s(self: *SharedArena, count: usize) SharedU32View {
        const byte_len = @max(count * @sizeOf(u32), @sizeOf(u32));
        const off = alignUp(self.cursor, ALIGN_BYTES);
        const end = off + byte_len;
        std.debug.assert(end <= self.capacity);
        self.cursor = end;
        const ptr: [*]u32 = @ptrCast(@alignCast(self.base_bytes.ptr + off));
        return .{
            .slice = BufferSlice.at(self.buf.?, @intCast(off)),
            .data = ptr[0..count],
        };
    }

    fn allocU16s(self: *SharedArena, count: usize) SharedU16View {
        const byte_len = @max(count * @sizeOf(u16), @sizeOf(u16));
        const off = alignUp(self.cursor, ALIGN_BYTES);
        const end = off + byte_len;
        std.debug.assert(end <= self.capacity);
        self.cursor = end;
        const ptr: [*]u16 = @ptrCast(@alignCast(self.base_bytes.ptr + off));
        return .{
            .slice = BufferSlice.at(self.buf.?, @intCast(off)),
            .data = ptr[0..count],
        };
    }

    fn sizeFloats(cursor: *usize, count: usize) void {
        const byte_len = @max(count * @sizeOf(f32), @sizeOf(f32));
        cursor.* = alignUp(cursor.*, ALIGN_BYTES) + byte_len;
    }

    fn sizeU32s(cursor: *usize, count: usize) void {
        const byte_len = @max(count * @sizeOf(u32), @sizeOf(u32));
        cursor.* = alignUp(cursor.*, ALIGN_BYTES) + byte_len;
    }

    fn sizeU16s(cursor: *usize, count: usize) void {
        const byte_len = @max(count * @sizeOf(u16), @sizeOf(u16));
        cursor.* = alignUp(cursor.*, ALIGN_BYTES) + byte_len;
    }
};

// ---------------------------------------------------------------------------
// Dense Teacher Metal GPU Forward Runner (All 30/32 Layers + LM Head in 1 CB)
// ---------------------------------------------------------------------------

const MetalMoeLayerViews = struct {
    router: SharedView, // [E, D]
    routed_w_gate: SharedView, // [E * D_exp, D]
    routed_w_up: SharedView, // [E * D_exp, D]
    routed_w_down: SharedView, // [E * D, D_exp]
    shared_w_gate: []SharedView, // [S], each [D_exp, D]
    shared_w_up: []SharedView, // [S], each [D_exp, D]
    shared_w_down: []SharedView, // [S], each [D, D_exp]
};

const MetalMoeLayerBf16Views = struct {
    shared_w_gate: []SharedU16View,
    shared_w_up: []SharedU16View,
    shared_w_down: []SharedU16View,
};

const MetalLayerViews = struct {
    attn_norm: SharedView,
    w_q: SharedView,
    w_k: SharedView,
    w_v: SharedView,
    w_o: SharedView,
    ffn_norm: SharedView,
    w_gate: SharedView,
    w_up: SharedView,
    w_down: SharedView,
    moe: ?MetalMoeLayerViews = null,
};

const MetalLayerBf16Views = struct {
    w_q: SharedU16View,
    w_k: SharedU16View,
    w_v: SharedU16View,
    w_o: SharedU16View,
    w_gate: SharedU16View,
    w_up: SharedU16View,
    w_down: SharedU16View,
    moe: ?MetalMoeLayerBf16Views = null,
};

pub const MetalTeacherRunner = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    precision: TrainPrecision,
    config: TeacherConfig,
    weight_arena: SharedArena,
    bf16_weight_arena: SharedArena,
    act_arena: SharedArena,
    embed_tokens: SharedView,
    lm_head: SharedView,
    lm_head_bf16: ?SharedU16View,
    layers: []MetalLayerViews,
    layers_bf16: ?[]MetalLayerBf16Views,
    final_norm: SharedView,
    ones_norm: SharedView,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        profiler: ?*Profiler,
        weights: *const TeacherWeights,
    ) Error!MetalTeacherRunner {
        return initWithPrecision(allocator, device, train_kernels, photon_kernels, profiler, weights, .f32);
    }

    pub fn initWithPrecision(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        profiler: ?*Profiler,
        weights: *const TeacherWeights,
        requested_precision: TrainPrecision,
    ) Error!MetalTeacherRunner {
        const cfg = weights.config;
        try cfg.validate();
        const precision = TrainPrecision.resolve(requested_precision, train_kernels);

        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        var total_bytes: usize = 0;
        SharedArena.sizeFloats(&total_bytes, cfg.vocab_size * d); // embed_tokens
        if (!cfg.tie_word_embeddings) {
            SharedArena.sizeFloats(&total_bytes, cfg.vocab_size * d); // untied lm_head
        }
        for (0..cfg.n_layers) |_| {
            SharedArena.sizeFloats(&total_bytes, d);
            SharedArena.sizeFloats(&total_bytes, q_dim * d);
            SharedArena.sizeFloats(&total_bytes, kv_dim * d);
            SharedArena.sizeFloats(&total_bytes, kv_dim * d);
            SharedArena.sizeFloats(&total_bytes, d * q_dim);
            SharedArena.sizeFloats(&total_bytes, d);
            SharedArena.sizeFloats(&total_bytes, cfg.d_ff * d);
            SharedArena.sizeFloats(&total_bytes, cfg.d_ff * d);
            SharedArena.sizeFloats(&total_bytes, d * cfg.d_ff);
        }
        SharedArena.sizeFloats(&total_bytes, d); // final_norm
        SharedArena.sizeFloats(&total_bytes, d); // ones_norm (unit RMSNorm for intermediate taps)

        var weight_arena = SharedArena.init(allocator);
        errdefer weight_arena.deinit();
        try weight_arena.ensureCapacity(device, total_bytes);

        const embed_tokens = weight_arena.allocFloats(cfg.vocab_size * d);
        @memcpy(embed_tokens.data, try weights.embed_tokens.asSliceConst(f32));

        const lm_head = if (!cfg.tie_word_embeddings) blk: {
            const v = weight_arena.allocFloats(cfg.vocab_size * d);
            @memcpy(v.data, try weights.lmHeadTensor().asSliceConst(f32));
            break :blk v;
        } else embed_tokens;

        const layers = try allocator.alloc(MetalLayerViews, cfg.n_layers);
        errdefer allocator.free(layers);

        for (layers, weights.layers) |*dl, *sl| {
            dl.* = .{
                .attn_norm = weight_arena.allocFloats(d),
                .w_q = weight_arena.allocFloats(q_dim * d),
                .w_k = weight_arena.allocFloats(kv_dim * d),
                .w_v = weight_arena.allocFloats(kv_dim * d),
                .w_o = weight_arena.allocFloats(d * q_dim),
                .ffn_norm = weight_arena.allocFloats(d),
                .w_gate = weight_arena.allocFloats(cfg.d_ff * d),
                .w_up = weight_arena.allocFloats(cfg.d_ff * d),
                .w_down = weight_arena.allocFloats(d * cfg.d_ff),
            };
            @memcpy(dl.attn_norm.data, try sl.attn_norm.asSliceConst(f32));
            @memcpy(dl.w_q.data, try sl.w_q.asSliceConst(f32));
            @memcpy(dl.w_k.data, try sl.w_k.asSliceConst(f32));
            @memcpy(dl.w_v.data, try sl.w_v.asSliceConst(f32));
            @memcpy(dl.w_o.data, try sl.w_o.asSliceConst(f32));
            @memcpy(dl.ffn_norm.data, try sl.ffn_norm.asSliceConst(f32));
            @memcpy(dl.w_gate.data, try sl.w_gate.asSliceConst(f32));
            @memcpy(dl.w_up.data, try sl.w_up.asSliceConst(f32));
            @memcpy(dl.w_down.data, try sl.w_down.asSliceConst(f32));
        }

        const final_norm = weight_arena.allocFloats(d);
        @memcpy(final_norm.data, try weights.final_norm.asSliceConst(f32));
        const ones_norm = weight_arena.allocFloats(d);
        @memset(ones_norm.data, 1.0);

        var bf16_weight_arena = SharedArena.init(allocator);
        errdefer bf16_weight_arena.deinit();
        var lm_head_bf16: ?SharedU16View = null;
        var layers_bf16: ?[]MetalLayerBf16Views = null;
        errdefer if (layers_bf16) |lb| allocator.free(lb);

        if (precision == .bf16_nax) {
            var bf16_bytes: usize = 0;
            SharedArena.sizeU16s(&bf16_bytes, cfg.vocab_size * d); // lm_head_bf16
            for (0..cfg.n_layers) |_| {
                SharedArena.sizeU16s(&bf16_bytes, q_dim * d);
                SharedArena.sizeU16s(&bf16_bytes, kv_dim * d);
                SharedArena.sizeU16s(&bf16_bytes, kv_dim * d);
                SharedArena.sizeU16s(&bf16_bytes, d * q_dim);
                SharedArena.sizeU16s(&bf16_bytes, cfg.d_ff * d);
                SharedArena.sizeU16s(&bf16_bytes, cfg.d_ff * d);
                SharedArena.sizeU16s(&bf16_bytes, d * cfg.d_ff);
            }
            try bf16_weight_arena.ensureCapacity(device, bf16_bytes);

            lm_head_bf16 = bf16_weight_arena.allocU16s(cfg.vocab_size * d);
            const lb = try allocator.alloc(MetalLayerBf16Views, cfg.n_layers);
            layers_bf16 = lb;

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            try train_kernels.encodeCastF32ToBf16(&enc, lm_head.slice, lm_head_bf16.?.slice, lm_head.data.len);
            for (lb, layers) |*dl_bf16, *dl| {
                dl_bf16.* = .{
                    .w_q = bf16_weight_arena.allocU16s(q_dim * d),
                    .w_k = bf16_weight_arena.allocU16s(kv_dim * d),
                    .w_v = bf16_weight_arena.allocU16s(kv_dim * d),
                    .w_o = bf16_weight_arena.allocU16s(d * q_dim),
                    .w_gate = bf16_weight_arena.allocU16s(cfg.d_ff * d),
                    .w_up = bf16_weight_arena.allocU16s(cfg.d_ff * d),
                    .w_down = bf16_weight_arena.allocU16s(d * cfg.d_ff),
                };
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_q.slice, dl_bf16.w_q.slice, dl.w_q.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_k.slice, dl_bf16.w_k.slice, dl.w_k.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_v.slice, dl_bf16.w_v.slice, dl.w_v.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_o.slice, dl_bf16.w_o.slice, dl.w_o.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_gate.slice, dl_bf16.w_gate.slice, dl.w_gate.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_up.slice, dl_bf16.w_up.slice, dl.w_up.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, dl.w_down.slice, dl_bf16.w_down.slice, dl.w_down.data.len);
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "teacher_bf16_shadow_init");
        }

        return .{
            .allocator = allocator,
            .device = device,
            .train_kernels = train_kernels,
            .photon_kernels = photon_kernels,
            .profiler = profiler,
            .precision = precision,
            .config = cfg,
            .weight_arena = weight_arena,
            .bf16_weight_arena = bf16_weight_arena,
            .act_arena = SharedArena.init(allocator),
            .embed_tokens = embed_tokens,
            .lm_head = lm_head,
            .lm_head_bf16 = lm_head_bf16,
            .layers = layers,
            .layers_bf16 = layers_bf16,
            .final_norm = final_norm,
            .ones_norm = ones_norm,
        };
    }

    pub fn deinit(self: *MetalTeacherRunner) void {
        if (self.layers_bf16) |lb| self.allocator.free(lb);
        self.allocator.free(self.layers);
        self.act_arena.deinit();
        self.bf16_weight_arena.deinit();
        self.weight_arena.deinit();
    }

    fn ensureActArenaEx(
        self: *MetalTeacherRunner,
        batch_size: usize,
        seq_len: usize,
        need_logits: bool,
        num_hidden_taps: usize,
        topk_extract: usize,
    ) Error!void {
        return self.ensureActArenaFull(batch_size, seq_len, need_logits, num_hidden_taps, topk_extract, 0);
    }

    fn ensureActArenaFull(
        self: *MetalTeacherRunner,
        batch_size: usize,
        seq_len: usize,
        need_logits: bool,
        num_hidden_taps: usize,
        topk_extract: usize,
        block_attn_stride: usize,
    ) Error!void {
        const cfg = &self.config;
        const total_rows = batch_size * seq_len;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        var bytes: usize = 0;
        SharedArena.sizeFloats(&bytes, total_rows * d); // h
        SharedArena.sizeFloats(&bytes, total_rows * d); // normed
        SharedArena.sizeFloats(&bytes, total_rows); // dummy inv_rms
        SharedArena.sizeFloats(&bytes, total_rows * q_dim); // q
        SharedArena.sizeFloats(&bytes, total_rows * kv_dim); // k
        SharedArena.sizeFloats(&bytes, total_rows * kv_dim); // v
        SharedArena.sizeFloats(&bytes, total_rows * q_dim); // ctx
        SharedArena.sizeFloats(&bytes, total_rows * d); // sub_out
        SharedArena.sizeFloats(&bytes, total_rows * cfg.d_ff); // gate
        SharedArena.sizeFloats(&bytes, total_rows * cfg.d_ff); // up
        SharedArena.sizeFloats(&bytes, total_rows * cfg.d_ff); // ffn_hidden
        if (need_logits) {
            SharedArena.sizeFloats(&bytes, total_rows * cfg.vocab_size); // logits
        }
        for (0..num_hidden_taps) |_| {
            SharedArena.sizeFloats(&bytes, total_rows * d);
        }
        if (topk_extract > 0 and seq_len >= 2) {
            const out_elems = batch_size * (seq_len - 1) * topk_extract;
            SharedArena.sizeU32s(&bytes, out_elems);
            SharedArena.sizeFloats(&bytes, out_elems);
        }
        if (block_attn_stride > 0 and seq_len >= block_attn_stride) {
            const num_metas = (seq_len + block_attn_stride - 1) / block_attn_stride;
            const tri_per_head = seq_len * (seq_len + 1) / 2;
            SharedArena.sizeFloats(&bytes, batch_size * cfg.n_heads * tri_per_head); // reusable single-layer attn_probs
            SharedArena.sizeFloats(&bytes, batch_size * num_metas * num_metas); // reduced block_attn
        }
        if (self.precision == .bf16_nax) {
            SharedArena.sizeU16s(&bytes, total_rows * @max(d, @max(q_dim, cfg.d_ff))); // act_bf16
        }
        try self.act_arena.ensureCapacity(self.device, bytes + 4096);
    }

    fn isBlockAttnSampledLayer(li: usize, n_layers: usize) bool {
        if (n_layers <= 4) return true;
        return li == (n_layers / 2) or
            li == ((5 * n_layers) / 8) or
            li == ((3 * n_layers) / 4) or
            li == (n_layers - 1);
    }

    fn countBlockAttnSampledLayers(n_layers: usize) usize {
        var c: usize = 0;
        for (0..n_layers) |li| {
            if (isBlockAttnSampledLayer(li, n_layers)) c += 1;
        }
        return @max(c, 1);
    }

    fn ensureActArena(self: *MetalTeacherRunner, batch_size: usize, seq_len: usize, need_logits: bool) Error!void {
        return self.ensureActArenaEx(batch_size, seq_len, need_logits, 0, 0);
    }

    /// Runs the full dense teacher forward pass on Metal GPU in ONE CommandBuffer!
    /// Returns a unified-memory `SharedView` of `logits [B * T, V]` valid until the next call.
    pub fn forwardBatchLogits(
        self: *MetalTeacherRunner,
        batch_tokens: []const []const u32,
    ) Error!SharedView {
        const res = try self.forwardBatchLogitsWithBlockAttn(batch_tokens, 0);
        return res.logits;
    }

    /// Runs dense teacher forward pass and optionally reduces causal attention probabilities across
    /// mid-to-late teacher layers into block-level distributions `[B, num_metas, num_metas]` (ADR-0007).
    pub fn forwardBatchLogitsWithBlockAttn(
        self: *MetalTeacherRunner,
        batch_tokens: []const []const u32,
        block_attn_stride: usize,
    ) Error!TeacherLogitsBlockAttnBatch {
        if (batch_tokens.len == 0) return error.EmptyBatch;
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        for (batch_tokens[1..]) |t| {
            if (t.len != seq_len) return error.MismatchedSequenceLength;
        }
        const total_rows = batch_size * seq_len;
        const cfg = &self.config;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const capture_ba = block_attn_stride > 0 and seq_len >= block_attn_stride;
        const ba_metas: usize = if (capture_ba) (seq_len + block_attn_stride - 1) / block_attn_stride else 0;

        try self.ensureActArenaFull(batch_size, seq_len, true, 0, 0, if (capture_ba) block_attn_stride else 0);
        self.act_arena.reset();

        const h = self.act_arena.allocFloats(total_rows * d);
        const normed = self.act_arena.allocFloats(total_rows * d);
        const dummy_inv_rms = self.act_arena.allocFloats(total_rows);
        const q_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const k_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const v_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const ctx_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const sub_out = self.act_arena.allocFloats(total_rows * d);
        const gate = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const up = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const ffn_hidden = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const logits = self.act_arena.allocFloats(total_rows * cfg.vocab_size);
        const attn_probs_tmp: ?SharedView = if (capture_ba)
            self.act_arena.allocFloats(batch_size * cfg.n_heads * (seq_len * (seq_len + 1) / 2))
        else
            null;
        const block_attn_out: ?SharedView = if (capture_ba)
            self.act_arena.allocFloats(batch_size * ba_metas * ba_metas)
        else
            null;
        const act_bf16: ?SharedU16View = if (self.precision == .bf16_nax)
            self.act_arena.allocU16s(total_rows * @max(d, @max(q_dim, cfg.d_ff)))
        else
            null;

        for (batch_tokens, 0..) |toks, b| {
            try photon.ops.embedLookup(
                toks,
                self.embed_tokens.data,
                cfg.vocab_size,
                d,
                h.data[b * seq_len * d ..][0 .. seq_len * d],
            );
        }

        const n_sampled_ba = countBlockAttnSampledLayers(self.layers.len);
        const ba_weight: f32 = 1.0 / @as(f32, @floatFromInt(cfg.n_heads * n_sampled_ba));
        var ba_started = false;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (self.layers, 0..) |*lw, li| {
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.attn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, batch_size, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            try self.train_kernels.encodeBatchedRope(&enc, k_buf.slice, batch_size, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            enc.memoryBarrier();
            const sample_this_layer = capture_ba and isBlockAttnSampledLayer(li, self.layers.len);
            try self.train_kernels.encodeBatchedCausalAttnFwd(
                &enc,
                q_buf.slice,
                k_buf.slice,
                v_buf.slice,
                ctx_buf.slice,
                if (sample_this_layer) attn_probs_tmp.?.slice else null,
                batch_size,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
            );
            enc.memoryBarrier();
            if (sample_this_layer) {
                try self.train_kernels.encodeTeacherBlockAttnReduce(
                    &enc,
                    attn_probs_tmp.?.slice,
                    block_attn_out.?.slice,
                    batch_size,
                    seq_len,
                    cfg.n_heads,
                    block_attn_stride,
                    ba_metas,
                    ba_started,
                    ba_weight,
                );
                ba_started = true;
                enc.memoryBarrier();
            }
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.ffn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            }
            enc.memoryBarrier();
            try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
        }

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, self.final_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();
        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.lm_head_bf16.?.slice, null, logits.slice, total_rows, cfg.vocab_size, d);
        } else {
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.lm_head.slice, null, logits.slice, total_rows, cfg.vocab_size, d);
        }

        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "teacher_fwd_batch");
        return .{
            .logits = logits,
            .block_attn = block_attn_out,
            .block_attn_metas = ba_metas,
        };
    }

    /// Runs the full dense teacher forward pass + `lm_head` + GPU `topk_extract_f32` in ONE CommandBuffer!
    /// Extracts Convention-P packed top-K teacher IDs & temperature-scaled softmax probabilities directly
    /// on GPU (`[B*(T-1), K]`) with zero CPU readback of `[B*T, V]` logits.
    pub fn forwardBatchTopK(
        self: *MetalTeacherRunner,
        batch_tokens: []const []const u32,
        top_k_req: usize,
        temperature: f32,
    ) Error!TeacherTopKBatch {
        return self.forwardBatchTopKWithBlockAttn(batch_tokens, top_k_req, temperature, 0);
    }

    pub fn forwardBatchTopKWithBlockAttn(
        self: *MetalTeacherRunner,
        batch_tokens: []const []const u32,
        top_k_req: usize,
        temperature: f32,
        block_attn_stride: usize,
    ) Error!TeacherTopKBatch {
        if (batch_tokens.len == 0) return error.EmptyBatch;
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        if (seq_len < 2) return error.InsufficientTokens;
        for (batch_tokens[1..]) |t| {
            if (t.len != seq_len) return error.MismatchedSequenceLength;
        }
        const total_rows = batch_size * seq_len;
        const cfg = &self.config;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const top_k = @min(top_k_req, @min(@as(usize, 64), cfg.vocab_size));
        const capture_ba = block_attn_stride > 0 and seq_len >= block_attn_stride;
        const ba_metas: usize = if (capture_ba) (seq_len + block_attn_stride - 1) / block_attn_stride else 0;

        try self.ensureActArenaFull(batch_size, seq_len, true, 0, top_k, if (capture_ba) block_attn_stride else 0);
        self.act_arena.reset();

        const h = self.act_arena.allocFloats(total_rows * d);
        const normed = self.act_arena.allocFloats(total_rows * d);
        const dummy_inv_rms = self.act_arena.allocFloats(total_rows);
        const q_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const k_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const v_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const ctx_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const sub_out = self.act_arena.allocFloats(total_rows * d);
        const gate = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const up = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const ffn_hidden = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const logits = self.act_arena.allocFloats(total_rows * cfg.vocab_size);
        const topk_elems = batch_size * (seq_len - 1) * top_k;
        const out_ids = self.act_arena.allocU32s(topk_elems);
        const out_probs = self.act_arena.allocFloats(topk_elems);
        const attn_probs_tmp: ?SharedView = if (capture_ba)
            self.act_arena.allocFloats(batch_size * cfg.n_heads * (seq_len * (seq_len + 1) / 2))
        else
            null;
        const block_attn_out: ?SharedView = if (capture_ba)
            self.act_arena.allocFloats(batch_size * ba_metas * ba_metas)
        else
            null;
        const act_bf16: ?SharedU16View = if (self.precision == .bf16_nax)
            self.act_arena.allocU16s(total_rows * @max(d, @max(q_dim, cfg.d_ff)))
        else
            null;

        for (batch_tokens, 0..) |toks, b| {
            try photon.ops.embedLookup(
                toks,
                self.embed_tokens.data,
                cfg.vocab_size,
                d,
                h.data[b * seq_len * d ..][0 .. seq_len * d],
            );
        }

        const n_sampled_ba = countBlockAttnSampledLayers(self.layers.len);
        const ba_weight: f32 = 1.0 / @as(f32, @floatFromInt(cfg.n_heads * n_sampled_ba));
        var ba_started = false;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (self.layers, 0..) |*lw, li| {
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.attn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, batch_size, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            try self.train_kernels.encodeBatchedRope(&enc, k_buf.slice, batch_size, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            enc.memoryBarrier();
            const sample_this_layer = capture_ba and isBlockAttnSampledLayer(li, self.layers.len);
            try self.train_kernels.encodeBatchedCausalAttnFwd(
                &enc,
                q_buf.slice,
                k_buf.slice,
                v_buf.slice,
                ctx_buf.slice,
                if (sample_this_layer) attn_probs_tmp.?.slice else null,
                batch_size,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
            );
            enc.memoryBarrier();
            if (sample_this_layer) {
                try self.train_kernels.encodeTeacherBlockAttnReduce(
                    &enc,
                    attn_probs_tmp.?.slice,
                    block_attn_out.?.slice,
                    batch_size,
                    seq_len,
                    cfg.n_heads,
                    block_attn_stride,
                    ba_metas,
                    ba_started,
                    ba_weight,
                );
                ba_started = true;
                enc.memoryBarrier();
            }
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.ffn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            }
            enc.memoryBarrier();
            try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
        }

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, self.final_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();
        if (self.precision == .bf16_nax) {
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.lm_head_bf16.?.slice, null, logits.slice, total_rows, cfg.vocab_size, d);
        } else {
            try self.train_kernels.encodeMatmul(&enc, normed.slice, self.lm_head.slice, null, logits.slice, total_rows, cfg.vocab_size, d);
        }
        enc.memoryBarrier();

        try self.train_kernels.encodeTopKExtract(
            &enc,
            logits.slice,
            out_ids.slice,
            out_probs.slice,
            batch_size,
            seq_len,
            cfg.vocab_size,
            top_k,
            true,
            true,
            1.0 / temperature,
        );

        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "teacher_fwd_topk");
        return .{
            .ids = out_ids,
            .probs = out_probs,
            .top_k = top_k,
            .block_attn = block_attn_out,
            .block_attn_metas = ba_metas,
        };
    }

    /// Runs the dense teacher forward pass in ONE BF16-NAX + Flash-SDPA CommandBuffer and exports
    /// intermediate stack taps (`H_t[e1]`, `H_t[e2]`, `H_t[d2]`) plus final pre-`lm_head` hidden states
    /// (`H_t[final] = RMSNorm(h_last, final_norm)`), SKIPPING `[B*T, 49152]` `lm_head` completely!
    pub fn forwardBatchHiddenStates(
        self: *MetalTeacherRunner,
        batch_tokens: []const []const u32,
        taps: TeacherTapSpec,
    ) Error!TeacherHiddenBatch {
        if (batch_tokens.len == 0) return error.EmptyBatch;
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        for (batch_tokens[1..]) |t| {
            if (t.len != seq_len) return error.MismatchedSequenceLength;
        }
        const total_rows = batch_size * seq_len;
        const cfg = &self.config;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        var num_taps: usize = 1; // h_final
        if (taps.tap_e1 != null) num_taps += 1;
        if (taps.tap_e2 != null) num_taps += 1;
        if (taps.tap_d2 != null) num_taps += 1;

        try self.ensureActArenaEx(batch_size, seq_len, false, num_taps, 0);
        self.act_arena.reset();

        const h = self.act_arena.allocFloats(total_rows * d);
        const normed = self.act_arena.allocFloats(total_rows * d);
        const dummy_inv_rms = self.act_arena.allocFloats(total_rows);
        const q_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const k_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const v_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const ctx_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const sub_out = self.act_arena.allocFloats(total_rows * d);
        const gate = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const up = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const ffn_hidden = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const h_final = self.act_arena.allocFloats(total_rows * d);
        const h_e1: ?SharedView = if (taps.tap_e1 != null) self.act_arena.allocFloats(total_rows * d) else null;
        const h_e2: ?SharedView = if (taps.tap_e2 != null) self.act_arena.allocFloats(total_rows * d) else null;
        const h_d2: ?SharedView = if (taps.tap_d2 != null) self.act_arena.allocFloats(total_rows * d) else null;
        const act_bf16: ?SharedU16View = if (self.precision == .bf16_nax)
            self.act_arena.allocU16s(total_rows * @max(d, @max(q_dim, cfg.d_ff)))
        else
            null;

        for (batch_tokens, 0..) |toks, b| {
            try photon.ops.embedLookup(
                toks,
                self.embed_tokens.data,
                cfg.vocab_size,
                d,
                h.data[b * seq_len * d ..][0 .. seq_len * d],
            );
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (self.layers, 0..) |*lw, li| {
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.attn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, batch_size, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            try self.train_kernels.encodeBatchedRope(&enc, k_buf.slice, batch_size, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedCausalAttnFwd(&enc, q_buf.slice, k_buf.slice, v_buf.slice, ctx_buf.slice, null, batch_size, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.ffn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            }
            enc.memoryBarrier();
            try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            }
            enc.memoryBarrier();

            // Capture raw residual stream directly inside residual_add_save when !norm_intermediate_taps
            var raw_save: ?BufferSlice = null;
            if (!taps.norm_intermediate_taps) {
                if (taps.tap_e1 != null and taps.tap_e1.? == li) {
                    raw_save = h_e1.?.slice;
                } else if (taps.tap_e2 != null and taps.tap_e2.? == li) {
                    raw_save = h_e2.?.slice;
                } else if (taps.tap_d2 != null and taps.tap_d2.? == li) {
                    raw_save = h_d2.?.slice;
                }
            }
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, raw_save, total_rows * d);
            enc.memoryBarrier();

            if (taps.norm_intermediate_taps) {
                var did_norm_tap = false;
                if (taps.tap_e1 != null and taps.tap_e1.? == li) {
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, self.ones_norm.slice, h_e1.?.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
                    did_norm_tap = true;
                }
                if (taps.tap_e2 != null and taps.tap_e2.? == li) {
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, self.ones_norm.slice, h_e2.?.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
                    did_norm_tap = true;
                }
                if (taps.tap_d2 != null and taps.tap_d2.? == li) {
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, self.ones_norm.slice, h_d2.?.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
                    did_norm_tap = true;
                }
                if (did_norm_tap) enc.memoryBarrier();
            }
        }

        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, self.final_norm.slice, h_final.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "teacher_fwd_hidden");

        // Handle rare alias case when !norm_intermediate_taps and two taps specify the same layer
        if (!taps.norm_intermediate_taps) {
            if (taps.tap_e1 != null and taps.tap_e2 != null and taps.tap_e1.? == taps.tap_e2.?) {
                @memcpy(h_e2.?.data, h_e1.?.data);
            }
            if (taps.tap_d2 != null) {
                if (taps.tap_e1 != null and taps.tap_e1.? == taps.tap_d2.?) {
                    @memcpy(h_d2.?.data, h_e1.?.data);
                } else if (taps.tap_e2 != null and taps.tap_e2.? == taps.tap_d2.?) {
                    @memcpy(h_d2.?.data, h_e2.?.data);
                }
            }
        }

        return .{
            .h_final = h_final,
            .h_e1 = h_e1,
            .h_e2 = h_e2,
            .h_d2 = h_d2,
        };
    }

    /// Computes empirical mean hidden state of `capture_layer_idx` on Metal GPU across `windows`.
    pub fn computeEmpiricalLayerMeanMetal(
        self: *MetalTeacherRunner,
        windows: []const []const u32,
        capture_layer_idx: usize,
    ) Error![]f32 {
        const cfg = &self.config;
        const d = cfg.d_model;
        const out = try self.allocator.alloc(f32, d);
        if (windows.len == 0) {
            @memset(out, 0.02);
            return out;
        }
        errdefer self.allocator.free(out);

        const batch_size = windows.len;
        const seq_len = windows[0].len;
        const total_rows = batch_size * seq_len;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        try self.ensureActArena(batch_size, seq_len, false);
        self.act_arena.reset();

        const h = self.act_arena.allocFloats(total_rows * d);
        const normed = self.act_arena.allocFloats(total_rows * d);
        const dummy_inv_rms = self.act_arena.allocFloats(total_rows);
        const q_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const k_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const v_buf = self.act_arena.allocFloats(total_rows * kv_dim);
        const ctx_buf = self.act_arena.allocFloats(total_rows * q_dim);
        const sub_out = self.act_arena.allocFloats(total_rows * d);
        const gate = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const up = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const ffn_hidden = self.act_arena.allocFloats(total_rows * cfg.d_ff);
        const act_bf16: ?SharedU16View = if (self.precision == .bf16_nax)
            self.act_arena.allocU16s(total_rows * @max(d, @max(q_dim, cfg.d_ff)))
        else
            null;

        for (windows, 0..) |toks, b| {
            try photon.ops.embedLookup(toks, self.embed_tokens.data, cfg.vocab_size, d, h.data[b * seq_len * d ..][0 .. seq_len * d]);
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        const n_run = @min(capture_layer_idx + 1, self.layers.len);
        for (self.layers[0..n_run], 0..) |*lw, li| {
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.attn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, batch_size, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            try self.train_kernels.encodeBatchedRope(&enc, k_buf.slice, batch_size, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedCausalAttnFwd(&enc, q_buf.slice, k_buf.slice, v_buf.slice, ctx_buf.slice, null, batch_size, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h.slice, lw.ffn_norm.slice, normed.slice, dummy_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
            }
            enc.memoryBarrier();
            try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            if (self.precision == .bf16_nax) {
                const lb = &self.layers_bf16.?[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
        }
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "teacher_layer_mean");

        const acc = try self.allocator.alloc(f64, d);
        defer self.allocator.free(acc);
        @memset(acc, 0.0);
        for (0..total_rows) |r| {
            const row = h.data[r * d ..][0..d];
            for (0..d) |j| acc[j] += @as(f64, @floatCast(row[j]));
        }
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(total_rows));
        for (0..d) |j| out[j] = @floatCast(acc[j] * inv);
        return out;
    }

    /// Evaluates exact teacher token-only NLL & PPL on Metal GPU across `windows` (matching Convention P targets `1..T-1`).
    pub fn evalTeacherTokenNllMetal(
        self: *MetalTeacherRunner,
        windows: []const []const u32,
        eval_batch_size: usize,
    ) Error!training.EvalMetrics {
        if (windows.len == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const v = self.config.vocab_size;
        const bs = @max(eval_batch_size, 1);
        var total_nll: f64 = 0.0;
        var total_targets: usize = 0;

        var idx: usize = 0;
        while (idx < windows.len) {
            const end = @min(idx + bs, windows.len);
            const slice = windows[idx..end];
            const seq_len = slice[0].len;
            const logits = try self.forwardBatchLogits(slice);

            for (slice, 0..) |win, b| {
                for (1..seq_len) |p| {
                    const target = win[p];
                    const row = logits.data[(b * seq_len + (p - 1)) * v ..][0..v];
                    var max_val: f32 = -std.math.inf(f32);
                    for (row) |val| {
                        if (val > max_val) max_val = val;
                    }
                    var sum_exp: f64 = 0.0;
                    for (row) |val| sum_exp += @exp(@as(f64, @floatCast(val - max_val)));
                    total_nll += @as(f64, @floatCast(max_val)) + @log(sum_exp) - @as(f64, @floatCast(row[target]));
                    total_targets += 1;
                }
            }
            idx = end;
        }

        if (total_targets == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
        return .{
            .token_nll = mean_nll,
            .perplexity = @exp(mean_nll),
            .rec_loss = 0.0,
            .total_targets = total_targets,
        };
    }
};

// ---------------------------------------------------------------------------
// Packed PHOTON Parameter + Gradient Unified-Memory Arena
// ---------------------------------------------------------------------------

const MetalStackViews = struct {
    layers: []MetalLayerViews,
    final_norm: SharedView,
};

const MetalStackBf16Views = struct {
    layers: []MetalLayerBf16Views,
};

const MetalChunkerViews = union(photon.ChunkerType) {
    concat: void,
    rmsnorm_linear: struct {
        norm_weight: SharedView,
        proj_weight: SharedView,
        proj_bias: SharedView,
    },
    pos_linear: struct {
        pos_emb: SharedView,
        proj_weight: SharedView,
        proj_bias: SharedView,
    },
    linear: struct {
        proj_weight: SharedView,
        proj_bias: SharedView,
    },
};

const MetalConverterViews = struct {
    weight: SharedView,
    bias: SharedView,
};

const MetalLevelViews = struct {
    chunker: MetalChunkerViews,
    encoder: MetalStackViews,
    converter: MetalConverterViews,
    decoder: MetalStackViews,
};

const MetalLevelBf16Views = struct {
    chunker_proj_weight: ?SharedU16View,
    encoder: MetalStackBf16Views,
    converter_weight: SharedU16View,
    decoder: MetalStackBf16Views,
};

const MetalModelViews = struct {
    enc_embed: SharedView,
    dec_embed: SharedView,
    lm_head: SharedView,
    start_latent: ?SharedView,
    top_enc_loop_in_alpha: ?SharedView = null,
    top_enc_loop_out_alpha: ?SharedView = null,
    indexer_w_q: ?SharedView = null,
    indexer_w_k: ?SharedView = null,
    indexer_w_head: ?SharedView = null,
    levels: []MetalLevelViews,
};

const MetalModelBf16Views = struct {
    lm_head: SharedU16View,
    levels: []MetalLevelBf16Views,
};

const MetalDiffParamEntry = struct {
    param: SharedView,
    grad: SharedView,
    m: SharedView,
    v: SharedView,
    bf16_shadow: ?SharedU16View,
    decay: bool,
    lr_scale: f32,
};

const MetalParamArena = struct {
    allocator: std.mem.Allocator,
    config: PhotonConfig,
    param_arena: SharedArena,
    grad_arena: SharedArena,
    bf16_arena: SharedArena,
    w: MetalModelViews,
    g: MetalModelViews,
    w_bf16: ?MetalModelBf16Views,

    fn calcTotalBytes(cfg: *const PhotonConfig) usize {
        var cursor: usize = 0;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        SharedArena.sizeFloats(&cursor, cfg.vocab_size * cfg.d_0_enc);
        SharedArena.sizeFloats(&cursor, cfg.vocab_size * d_0_dec);
        SharedArena.sizeFloats(&cursor, cfg.vocab_size * d_0_dec);
        if (cfg.start_latent_mode == .learned) {
            SharedArena.sizeFloats(&cursor, d);
        }
        if (cfg.top_encoder_loops > 1) {
            SharedArena.sizeFloats(&cursor, 1);
            SharedArena.sizeFloats(&cursor, 1);
        }
        if (cfg.lightning_indexer_dim > 0) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            SharedArena.sizeFloats(&cursor, d_idx * d);
            SharedArena.sizeFloats(&cursor, d_idx * d);
            SharedArena.sizeFloats(&cursor, h_idx);
        }

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            switch (cfg.chunkerTypeAt(lvl)) {
                .concat => {},
                .rmsnorm_linear => {
                    SharedArena.sizeFloats(&cursor, flat_in);
                    SharedArena.sizeFloats(&cursor, d * flat_in);
                    SharedArena.sizeFloats(&cursor, d);
                },
                .pos_linear => {
                    SharedArena.sizeFloats(&cursor, flat_in);
                    SharedArena.sizeFloats(&cursor, d * flat_in);
                    SharedArena.sizeFloats(&cursor, d);
                },
                .linear => {
                    SharedArena.sizeFloats(&cursor, d * flat_in);
                    SharedArena.sizeFloats(&cursor, d);
                },
            }

            for (0..2) |stack_idx| {
                const is_top_enc_moe = (stack_idx == 0) and (lvl + 1 == cfg.num_levels) and cfg.hasCoarseMoE();
                for (0..cfg.n_layers) |_| {
                    SharedArena.sizeFloats(&cursor, d);
                    SharedArena.sizeFloats(&cursor, q_dim * d);
                    SharedArena.sizeFloats(&cursor, kv_dim * d);
                    SharedArena.sizeFloats(&cursor, kv_dim * d);
                    SharedArena.sizeFloats(&cursor, d * q_dim);
                    SharedArena.sizeFloats(&cursor, d);
                    if (is_top_enc_moe) {
                        const n_exp: usize = @intCast(cfg.moe_num_experts);
                        const n_sh: usize = @intCast(cfg.moe_num_shared_experts);
                        const d_exp: usize = @intCast(cfg.moe_intermediate_size);
                        SharedArena.sizeFloats(&cursor, n_exp * d);
                        SharedArena.sizeFloats(&cursor, n_exp * d_exp * d);
                        SharedArena.sizeFloats(&cursor, n_exp * d_exp * d);
                        SharedArena.sizeFloats(&cursor, n_exp * d * d_exp);
                        for (0..n_sh) |_| {
                            SharedArena.sizeFloats(&cursor, d_exp * d);
                            SharedArena.sizeFloats(&cursor, d_exp * d);
                            SharedArena.sizeFloats(&cursor, d * d_exp);
                        }
                    } else {
                        SharedArena.sizeFloats(&cursor, cfg.d_ff * d);
                        SharedArena.sizeFloats(&cursor, cfg.d_ff * d);
                        SharedArena.sizeFloats(&cursor, d * cfg.d_ff);
                    }
                }
                SharedArena.sizeFloats(&cursor, d);
            }

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            SharedArena.sizeFloats(&cursor, conv_out * d);
            SharedArena.sizeFloats(&cursor, conv_out);
        }
        return cursor;
    }

    fn allocViews(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        arena: *SharedArena,
    ) std.mem.Allocator.Error!MetalModelViews {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        const enc_embed = arena.allocFloats(cfg.vocab_size * cfg.d_0_enc);
        const dec_embed = arena.allocFloats(cfg.vocab_size * d_0_dec);
        const lm_head = arena.allocFloats(cfg.vocab_size * d_0_dec);
        const start_latent: ?SharedView = if (cfg.start_latent_mode == .learned)
            arena.allocFloats(d)
        else
            null;
        const top_enc_loop_in_alpha: ?SharedView = if (cfg.top_encoder_loops > 1)
            arena.allocFloats(1)
        else
            null;
        const top_enc_loop_out_alpha: ?SharedView = if (cfg.top_encoder_loops > 1)
            arena.allocFloats(1)
        else
            null;
        const indexer_w_q: ?SharedView = if (cfg.lightning_indexer_dim > 0)
            arena.allocFloats(@as(usize, @intCast(cfg.lightning_indexer_dim)) * d)
        else
            null;
        const indexer_w_k: ?SharedView = if (cfg.lightning_indexer_dim > 0)
            arena.allocFloats(@as(usize, @intCast(cfg.lightning_indexer_dim)) * d)
        else
            null;
        const indexer_w_head: ?SharedView = if (cfg.lightning_indexer_dim > 0)
            arena.allocFloats(@intCast(cfg.lightning_indexer_heads))
        else
            null;

        const levels = try allocator.alloc(MetalLevelViews, cfg.num_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                for (lv.encoder.layers) |*lay| {
                    if (lay.moe) |m| {
                        allocator.free(m.shared_w_gate);
                        allocator.free(m.shared_w_up);
                        allocator.free(m.shared_w_down);
                    }
                }
                allocator.free(lv.encoder.layers);
                allocator.free(lv.decoder.layers);
            }
            allocator.free(levels);
        }

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const chunker: MetalChunkerViews = switch (cfg.chunkerTypeAt(lvl)) {
                .concat => .concat,
                .rmsnorm_linear => .{ .rmsnorm_linear = .{
                    .norm_weight = arena.allocFloats(flat_in),
                    .proj_weight = arena.allocFloats(d * flat_in),
                    .proj_bias = arena.allocFloats(d),
                } },
                .pos_linear => .{ .pos_linear = .{
                    .pos_emb = arena.allocFloats(flat_in),
                    .proj_weight = arena.allocFloats(d * flat_in),
                    .proj_bias = arena.allocFloats(d),
                } },
                .linear => .{ .linear = .{
                    .proj_weight = arena.allocFloats(d * flat_in),
                    .proj_bias = arena.allocFloats(d),
                } },
            };

            const enc_layers = try allocator.alloc(MetalLayerViews, cfg.n_layers);
            var enc_init: usize = 0;
            errdefer {
                for (enc_layers[0..enc_init]) |*lay| {
                    if (lay.moe) |m| {
                        allocator.free(m.shared_w_gate);
                        allocator.free(m.shared_w_up);
                        allocator.free(m.shared_w_down);
                    }
                }
                allocator.free(enc_layers);
            }
            const is_top_enc_moe = (lvl + 1 == cfg.num_levels) and cfg.hasCoarseMoE();
            const empty_view = SharedView{ .slice = BufferSlice.at(arena.buf.?, 0), .data = &.{} };
            for (enc_layers) |*l| {
                if (is_top_enc_moe) {
                    const n_exp: usize = @intCast(cfg.moe_num_experts);
                    const n_sh: usize = @intCast(cfg.moe_num_shared_experts);
                    const d_exp: usize = @intCast(cfg.moe_intermediate_size);
                    const sh_g = try allocator.alloc(SharedView, n_sh);
                    errdefer allocator.free(sh_g);
                    const sh_u = try allocator.alloc(SharedView, n_sh);
                    errdefer allocator.free(sh_u);
                    const sh_d = try allocator.alloc(SharedView, n_sh);
                    errdefer allocator.free(sh_d);
                    const attn_norm = arena.allocFloats(d);
                    const w_q = arena.allocFloats(q_dim * d);
                    const w_k = arena.allocFloats(kv_dim * d);
                    const w_v = arena.allocFloats(kv_dim * d);
                    const w_o = arena.allocFloats(d * q_dim);
                    const ffn_norm = arena.allocFloats(d);
                    const router = arena.allocFloats(n_exp * d);
                    const r_gate = arena.allocFloats(n_exp * d_exp * d);
                    const r_up = arena.allocFloats(n_exp * d_exp * d);
                    const r_down = arena.allocFloats(n_exp * d * d_exp);
                    for (0..n_sh) |si| {
                        sh_g[si] = arena.allocFloats(d_exp * d);
                        sh_u[si] = arena.allocFloats(d_exp * d);
                        sh_d[si] = arena.allocFloats(d * d_exp);
                    }
                    l.* = .{
                        .attn_norm = attn_norm,
                        .w_q = w_q,
                        .w_k = w_k,
                        .w_v = w_v,
                        .w_o = w_o,
                        .ffn_norm = ffn_norm,
                        .w_gate = empty_view,
                        .w_up = empty_view,
                        .w_down = empty_view,
                        .moe = .{
                            .router = router,
                            .routed_w_gate = r_gate,
                            .routed_w_up = r_up,
                            .routed_w_down = r_down,
                            .shared_w_gate = sh_g,
                            .shared_w_up = sh_u,
                            .shared_w_down = sh_d,
                        },
                    };
                } else {
                    l.* = .{
                        .attn_norm = arena.allocFloats(d),
                        .w_q = arena.allocFloats(q_dim * d),
                        .w_k = arena.allocFloats(kv_dim * d),
                        .w_v = arena.allocFloats(kv_dim * d),
                        .w_o = arena.allocFloats(d * q_dim),
                        .ffn_norm = arena.allocFloats(d),
                        .w_gate = arena.allocFloats(cfg.d_ff * d),
                        .w_up = arena.allocFloats(cfg.d_ff * d),
                        .w_down = arena.allocFloats(d * cfg.d_ff),
                        .moe = null,
                    };
                }
                enc_init += 1;
            }
            const enc_final_norm = arena.allocFloats(d);

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            const converter = MetalConverterViews{
                .weight = arena.allocFloats(conv_out * d),
                .bias = arena.allocFloats(conv_out),
            };

            const dec_layers = try allocator.alloc(MetalLayerViews, cfg.n_layers);
            errdefer allocator.free(dec_layers);
            for (dec_layers) |*l| {
                l.* = .{
                    .attn_norm = arena.allocFloats(d),
                    .w_q = arena.allocFloats(q_dim * d),
                    .w_k = arena.allocFloats(kv_dim * d),
                    .w_v = arena.allocFloats(kv_dim * d),
                    .w_o = arena.allocFloats(d * q_dim),
                    .ffn_norm = arena.allocFloats(d),
                    .w_gate = arena.allocFloats(cfg.d_ff * d),
                    .w_up = arena.allocFloats(cfg.d_ff * d),
                    .w_down = arena.allocFloats(d * cfg.d_ff),
                };
            }
            const dec_final_norm = arena.allocFloats(d);

            levels[lvl] = .{
                .chunker = chunker,
                .encoder = .{ .layers = enc_layers, .final_norm = enc_final_norm },
                .converter = converter,
                .decoder = .{ .layers = dec_layers, .final_norm = dec_final_norm },
            };
            init_lvls += 1;
        }

        return .{
            .enc_embed = enc_embed,
            .dec_embed = dec_embed,
            .lm_head = lm_head,
            .start_latent = start_latent,
            .top_enc_loop_in_alpha = top_enc_loop_in_alpha,
            .top_enc_loop_out_alpha = top_enc_loop_out_alpha,
            .indexer_w_q = indexer_w_q,
            .indexer_w_k = indexer_w_k,
            .indexer_w_head = indexer_w_head,
            .levels = levels,
        };
    }

    fn freeViews(allocator: std.mem.Allocator, mv: *MetalModelViews) void {
        for (mv.levels) |*lv| {
            for (lv.encoder.layers) |*lay| {
                if (lay.moe) |m| {
                    allocator.free(m.shared_w_gate);
                    allocator.free(m.shared_w_up);
                    allocator.free(m.shared_w_down);
                }
            }
            allocator.free(lv.encoder.layers);
            allocator.free(lv.decoder.layers);
        }
        allocator.free(mv.levels);
    }

    fn calcTotalBf16Bytes(cfg: *const PhotonConfig) usize {
        var cursor: usize = 0;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        SharedArena.sizeU16s(&cursor, cfg.vocab_size * d_0_dec); // lm_head

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (cfg.chunkerTypeAt(lvl) != .concat) {
                SharedArena.sizeU16s(&cursor, d * flat_in);
            }
            for (0..2) |stack_idx| {
                const is_top_enc_moe = (stack_idx == 0) and (lvl + 1 == cfg.num_levels) and cfg.hasCoarseMoE();
                for (0..cfg.n_layers) |_| {
                    SharedArena.sizeU16s(&cursor, q_dim * d);
                    SharedArena.sizeU16s(&cursor, kv_dim * d);
                    SharedArena.sizeU16s(&cursor, kv_dim * d);
                    SharedArena.sizeU16s(&cursor, d * q_dim);
                    if (is_top_enc_moe) {
                        const n_sh: usize = @intCast(cfg.moe_num_shared_experts);
                        const d_exp: usize = @intCast(cfg.moe_intermediate_size);
                        for (0..n_sh) |_| {
                            SharedArena.sizeU16s(&cursor, d_exp * d);
                            SharedArena.sizeU16s(&cursor, d_exp * d);
                            SharedArena.sizeU16s(&cursor, d * d_exp);
                        }
                    } else {
                        SharedArena.sizeU16s(&cursor, cfg.d_ff * d);
                        SharedArena.sizeU16s(&cursor, cfg.d_ff * d);
                        SharedArena.sizeU16s(&cursor, d * cfg.d_ff);
                    }
                }
            }
            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            SharedArena.sizeU16s(&cursor, conv_out * d);
        }
        return cursor;
    }

    fn allocBf16Views(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        arena: *SharedArena,
    ) std.mem.Allocator.Error!MetalModelBf16Views {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        const lm_head = arena.allocU16s(cfg.vocab_size * d_0_dec);
        const levels = try allocator.alloc(MetalLevelBf16Views, cfg.num_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                for (lv.encoder.layers) |*lay| {
                    if (lay.moe) |m| {
                        allocator.free(m.shared_w_gate);
                        allocator.free(m.shared_w_up);
                        allocator.free(m.shared_w_down);
                    }
                }
                allocator.free(lv.encoder.layers);
                allocator.free(lv.decoder.layers);
            }
            allocator.free(levels);
        }

        const empty_u16 = SharedU16View{ .slice = BufferSlice.at(arena.buf.?, 0), .data = &.{} };
        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const chunker_proj: ?SharedU16View = if (cfg.chunkerTypeAt(lvl) != .concat)
                arena.allocU16s(d * flat_in)
            else
                null;

            const enc_layers = try allocator.alloc(MetalLayerBf16Views, cfg.n_layers);
            var enc_init: usize = 0;
            errdefer {
                for (enc_layers[0..enc_init]) |*lay| {
                    if (lay.moe) |m| {
                        allocator.free(m.shared_w_gate);
                        allocator.free(m.shared_w_up);
                        allocator.free(m.shared_w_down);
                    }
                }
                allocator.free(enc_layers);
            }
            const is_top_enc_moe = (lvl + 1 == cfg.num_levels) and cfg.hasCoarseMoE();
            for (enc_layers) |*l| {
                if (is_top_enc_moe) {
                    const n_sh: usize = @intCast(cfg.moe_num_shared_experts);
                    const d_exp: usize = @intCast(cfg.moe_intermediate_size);
                    const sh_g = try allocator.alloc(SharedU16View, n_sh);
                    errdefer allocator.free(sh_g);
                    const sh_u = try allocator.alloc(SharedU16View, n_sh);
                    errdefer allocator.free(sh_u);
                    const sh_d = try allocator.alloc(SharedU16View, n_sh);
                    errdefer allocator.free(sh_d);
                    const w_q = arena.allocU16s(q_dim * d);
                    const w_k = arena.allocU16s(kv_dim * d);
                    const w_v = arena.allocU16s(kv_dim * d);
                    const w_o = arena.allocU16s(d * q_dim);
                    for (0..n_sh) |si| {
                        sh_g[si] = arena.allocU16s(d_exp * d);
                        sh_u[si] = arena.allocU16s(d_exp * d);
                        sh_d[si] = arena.allocU16s(d * d_exp);
                    }
                    l.* = .{
                        .w_q = w_q,
                        .w_k = w_k,
                        .w_v = w_v,
                        .w_o = w_o,
                        .w_gate = empty_u16,
                        .w_up = empty_u16,
                        .w_down = empty_u16,
                        .moe = .{
                            .shared_w_gate = sh_g,
                            .shared_w_up = sh_u,
                            .shared_w_down = sh_d,
                        },
                    };
                } else {
                    l.* = .{
                        .w_q = arena.allocU16s(q_dim * d),
                        .w_k = arena.allocU16s(kv_dim * d),
                        .w_v = arena.allocU16s(kv_dim * d),
                        .w_o = arena.allocU16s(d * q_dim),
                        .w_gate = arena.allocU16s(cfg.d_ff * d),
                        .w_up = arena.allocU16s(cfg.d_ff * d),
                        .w_down = arena.allocU16s(d * cfg.d_ff),
                        .moe = null,
                    };
                }
                enc_init += 1;
            }

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            const converter_weight = arena.allocU16s(conv_out * d);

            const dec_layers = try allocator.alloc(MetalLayerBf16Views, cfg.n_layers);
            errdefer allocator.free(dec_layers);
            for (dec_layers) |*l| {
                l.* = .{
                    .w_q = arena.allocU16s(q_dim * d),
                    .w_k = arena.allocU16s(kv_dim * d),
                    .w_v = arena.allocU16s(kv_dim * d),
                    .w_o = arena.allocU16s(d * q_dim),
                    .w_gate = arena.allocU16s(cfg.d_ff * d),
                    .w_up = arena.allocU16s(cfg.d_ff * d),
                    .w_down = arena.allocU16s(d * cfg.d_ff),
                };
            }

            levels[lvl] = .{
                .chunker_proj_weight = chunker_proj,
                .encoder = .{ .layers = enc_layers },
                .converter_weight = converter_weight,
                .decoder = .{ .layers = dec_layers },
            };
            init_lvls += 1;
        }

        return .{
            .lm_head = lm_head,
            .levels = levels,
        };
    }

    fn freeBf16Views(allocator: std.mem.Allocator, mv: *MetalModelBf16Views) void {
        for (mv.levels) |*lv| {
            for (lv.encoder.layers) |*lay| {
                if (lay.moe) |m| {
                    allocator.free(m.shared_w_gate);
                    allocator.free(m.shared_w_up);
                    allocator.free(m.shared_w_down);
                }
            }
            allocator.free(lv.encoder.layers);
            allocator.free(lv.decoder.layers);
        }
        allocator.free(mv.levels);
    }

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: PhotonConfig, enable_bf16: bool) Error!MetalParamArena {
        const total_bytes = calcTotalBytes(&cfg);

        var param_arena = SharedArena.init(allocator);
        errdefer param_arena.deinit();
        try param_arena.ensureCapacity(device, total_bytes);

        var grad_arena = SharedArena.init(allocator);
        errdefer grad_arena.deinit();
        try grad_arena.ensureCapacity(device, total_bytes);
        @memset(grad_arena.base_bytes, 0);

        var bf16_arena = SharedArena.init(allocator);
        errdefer bf16_arena.deinit();
        if (enable_bf16) {
            try bf16_arena.ensureCapacity(device, calcTotalBf16Bytes(&cfg));
        }

        var w = try allocViews(allocator, &cfg, &param_arena);
        errdefer freeViews(allocator, &w);
        var g = try allocViews(allocator, &cfg, &grad_arena);
        errdefer freeViews(allocator, &g);
        var w_bf16: ?MetalModelBf16Views = if (enable_bf16)
            try allocBf16Views(allocator, &cfg, &bf16_arena)
        else
            null;
        errdefer if (w_bf16) |*b| freeBf16Views(allocator, b);

        return .{
            .allocator = allocator,
            .config = cfg,
            .param_arena = param_arena,
            .grad_arena = grad_arena,
            .bf16_arena = bf16_arena,
            .w = w,
            .g = g,
            .w_bf16 = w_bf16,
        };
    }

    fn deinit(self: *MetalParamArena) void {
        if (self.w_bf16) |*b| freeBf16Views(self.allocator, b);
        freeViews(self.allocator, &self.g);
        freeViews(self.allocator, &self.w);
        self.bf16_arena.deinit();
        self.grad_arena.deinit();
        self.param_arena.deinit();
    }

    pub fn syncAllBf16Shadows(
        self: *const MetalParamArena,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
    ) Error!void {
        const wb = self.w_bf16 orelse return;
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        try train_kernels.encodeCastF32ToBf16(&enc, self.w.lm_head.slice, wb.lm_head.slice, self.w.lm_head.data.len);
        for (self.w.levels, wb.levels) |*wl, *bl| {
            switch (wl.chunker) {
                .concat => {},
                .rmsnorm_linear => |wc| try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len),
                .pos_linear => |wc| try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len),
                .linear => |wc| try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len),
            }
            for (wl.encoder.layers, bl.encoder.layers) |*lay, *blay| {
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                if (lay.moe) |*wm| {
                    const bm = &(blay.moe.?);
                    for (wm.shared_w_gate, bm.shared_w_gate) |sg, bg| {
                        try train_kernels.encodeCastF32ToBf16(&enc, sg.slice, bg.slice, sg.data.len);
                    }
                    for (wm.shared_w_up, bm.shared_w_up) |su, bu| {
                        try train_kernels.encodeCastF32ToBf16(&enc, su.slice, bu.slice, su.data.len);
                    }
                    for (wm.shared_w_down, bm.shared_w_down) |sd, bd| {
                        try train_kernels.encodeCastF32ToBf16(&enc, sd.slice, bd.slice, sd.data.len);
                    }
                } else {
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_gate.slice, blay.w_gate.slice, lay.w_gate.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_up.slice, blay.w_up.slice, lay.w_up.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_down.slice, blay.w_down.slice, lay.w_down.data.len);
                }
            }
            try train_kernels.encodeCastF32ToBf16(&enc, wl.converter.weight.slice, bl.converter_weight.slice, wl.converter.weight.data.len);
            for (wl.decoder.layers, bl.decoder.layers) |*lay, *blay| {
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_gate.slice, blay.w_gate.slice, lay.w_gate.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_up.slice, blay.w_up.slice, lay.w_up.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_down.slice, blay.w_down.slice, lay.w_down.data.len);
            }
        }
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
    }

    pub fn zeroAllGrads(self: *MetalParamArena) void {
        @memset(self.grad_arena.base_bytes, 0);
    }

    pub fn uploadWeights(self: *MetalParamArena, weights: *const PhotonWeights) photon.Error!void {
        @memcpy(self.w.enc_embed.data, try weights.enc_embed.asSliceConst(f32));
        @memcpy(self.w.dec_embed.data, try weights.dec_embed.asSliceConst(f32));
        @memcpy(self.w.lm_head.data, try weights.lm_head.asSliceConst(f32));
        if (self.w.start_latent) |sl| {
            @memcpy(sl.data, try weights.start_latent.?.asSliceConst(f32));
        }
        if (self.w.top_enc_loop_in_alpha) |v| {
            @memcpy(v.data, try weights.top_enc_loop_in_alpha.?.asSliceConst(f32));
        }
        if (self.w.top_enc_loop_out_alpha) |v| {
            @memcpy(v.data, try weights.top_enc_loop_out_alpha.?.asSliceConst(f32));
        }
        if (self.w.indexer_w_q) |v| {
            @memcpy(v.data, try weights.indexer_w_q.?.asSliceConst(f32));
        }
        if (self.w.indexer_w_k) |v| {
            @memcpy(v.data, try weights.indexer_w_k.?.asSliceConst(f32));
        }
        if (self.w.indexer_w_head) |v| {
            @memcpy(v.data, try weights.indexer_w_head.?.asSliceConst(f32));
        }
        for (self.w.levels, weights.levels) |*dst_l, *src_l| {
            switch (dst_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |dc| {
                    const sc = &src_l.chunker.rmsnorm_linear;
                    @memcpy(dc.norm_weight.data, try sc.norm_weight.asSliceConst(f32));
                    @memcpy(dc.proj_weight.data, try sc.proj_weight.asSliceConst(f32));
                    @memcpy(dc.proj_bias.data, try sc.proj_bias.asSliceConst(f32));
                },
                .pos_linear => |dc| {
                    const sc = &src_l.chunker.pos_linear;
                    @memcpy(dc.pos_emb.data, try sc.pos_emb.asSliceConst(f32));
                    @memcpy(dc.proj_weight.data, try sc.proj_weight.asSliceConst(f32));
                    @memcpy(dc.proj_bias.data, try sc.proj_bias.asSliceConst(f32));
                },
                .linear => |dc| {
                    const sc = &src_l.chunker.linear;
                    @memcpy(dc.proj_weight.data, try sc.proj_weight.asSliceConst(f32));
                    @memcpy(dc.proj_bias.data, try sc.proj_bias.asSliceConst(f32));
                },
            }
            for (dst_l.encoder.layers, src_l.encoder.layers) |dl, *sl| {
                @memcpy(dl.attn_norm.data, try sl.attn_norm.asSliceConst(f32));
                @memcpy(dl.w_q.data, try sl.w_q.asSliceConst(f32));
                @memcpy(dl.w_k.data, try sl.w_k.asSliceConst(f32));
                @memcpy(dl.w_v.data, try sl.w_v.asSliceConst(f32));
                @memcpy(dl.w_o.data, try sl.w_o.asSliceConst(f32));
                @memcpy(dl.ffn_norm.data, try sl.ffn_norm.asSliceConst(f32));
                if (dl.moe) |dm| {
                    const sm = &(sl.moe.?);
                    @memcpy(dm.router.data, try sm.router.asSliceConst(f32));
                    const d_exp: usize = @intCast(self.config.moe_intermediate_size);
                    const d_m = self.config.d_model;
                    const gu_stride = d_exp * d_m;
                    const dn_stride = d_m * d_exp;
                    for (sm.experts, 0..) |*ex, ei| {
                        @memcpy(dm.routed_w_gate.data[ei * gu_stride ..][0..gu_stride], try ex.w_gate.asSliceConst(f32));
                        @memcpy(dm.routed_w_up.data[ei * gu_stride ..][0..gu_stride], try ex.w_up.asSliceConst(f32));
                        @memcpy(dm.routed_w_down.data[ei * dn_stride ..][0..dn_stride], try ex.w_down.asSliceConst(f32));
                    }
                    for (sm.shared_experts, 0..) |*sh, si| {
                        @memcpy(dm.shared_w_gate[si].data, try sh.w_gate.asSliceConst(f32));
                        @memcpy(dm.shared_w_up[si].data, try sh.w_up.asSliceConst(f32));
                        @memcpy(dm.shared_w_down[si].data, try sh.w_down.asSliceConst(f32));
                    }
                } else {
                    @memcpy(dl.w_gate.data, try sl.w_gate.asSliceConst(f32));
                    @memcpy(dl.w_up.data, try sl.w_up.asSliceConst(f32));
                    @memcpy(dl.w_down.data, try sl.w_down.asSliceConst(f32));
                }
            }
            @memcpy(dst_l.encoder.final_norm.data, try src_l.encoder.final_norm.asSliceConst(f32));
            @memcpy(dst_l.converter.weight.data, try src_l.converter.weight.asSliceConst(f32));
            @memcpy(dst_l.converter.bias.data, try src_l.converter.bias.asSliceConst(f32));
            for (dst_l.decoder.layers, src_l.decoder.layers) |dl, *sl| {
                @memcpy(dl.attn_norm.data, try sl.attn_norm.asSliceConst(f32));
                @memcpy(dl.w_q.data, try sl.w_q.asSliceConst(f32));
                @memcpy(dl.w_k.data, try sl.w_k.asSliceConst(f32));
                @memcpy(dl.w_v.data, try sl.w_v.asSliceConst(f32));
                @memcpy(dl.w_o.data, try sl.w_o.asSliceConst(f32));
                @memcpy(dl.ffn_norm.data, try sl.ffn_norm.asSliceConst(f32));
                @memcpy(dl.w_gate.data, try sl.w_gate.asSliceConst(f32));
                @memcpy(dl.w_up.data, try sl.w_up.asSliceConst(f32));
                @memcpy(dl.w_down.data, try sl.w_down.asSliceConst(f32));
            }
            @memcpy(dst_l.decoder.final_norm.data, try src_l.decoder.final_norm.asSliceConst(f32));
        }
    }

    pub fn downloadWeights(self: *const MetalParamArena, dst: *PhotonWeights) photon.Error!void {
        @memcpy(try dst.enc_embed.asSliceMut(f32), self.w.enc_embed.data);
        @memcpy(try dst.dec_embed.asSliceMut(f32), self.w.dec_embed.data);
        @memcpy(try dst.lm_head.asSliceMut(f32), self.w.lm_head.data);
        if (self.w.start_latent) |sl| {
            @memcpy(try dst.start_latent.?.asSliceMut(f32), sl.data);
        }
        if (self.w.top_enc_loop_in_alpha) |v| {
            @memcpy(try dst.top_enc_loop_in_alpha.?.asSliceMut(f32), v.data);
        }
        if (self.w.top_enc_loop_out_alpha) |v| {
            @memcpy(try dst.top_enc_loop_out_alpha.?.asSliceMut(f32), v.data);
        }
        if (self.w.indexer_w_q) |v| {
            @memcpy(try dst.indexer_w_q.?.asSliceMut(f32), v.data);
        }
        if (self.w.indexer_w_k) |v| {
            @memcpy(try dst.indexer_w_k.?.asSliceMut(f32), v.data);
        }
        if (self.w.indexer_w_head) |v| {
            @memcpy(try dst.indexer_w_head.?.asSliceMut(f32), v.data);
        }
        for (self.w.levels, dst.levels) |*src_l, *dst_l| {
            switch (src_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |sc| {
                    const dc = &dst_l.chunker.rmsnorm_linear;
                    @memcpy(try dc.norm_weight.asSliceMut(f32), sc.norm_weight.data);
                    @memcpy(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data);
                    @memcpy(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data);
                },
                .pos_linear => |sc| {
                    const dc = &dst_l.chunker.pos_linear;
                    @memcpy(try dc.pos_emb.asSliceMut(f32), sc.pos_emb.data);
                    @memcpy(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data);
                    @memcpy(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data);
                },
                .linear => |sc| {
                    const dc = &dst_l.chunker.linear;
                    @memcpy(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data);
                    @memcpy(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data);
                },
            }
            for (src_l.encoder.layers, dst_l.encoder.layers) |sl, *dl| {
                @memcpy(try dl.attn_norm.asSliceMut(f32), sl.attn_norm.data);
                @memcpy(try dl.w_q.asSliceMut(f32), sl.w_q.data);
                @memcpy(try dl.w_k.asSliceMut(f32), sl.w_k.data);
                @memcpy(try dl.w_v.asSliceMut(f32), sl.w_v.data);
                @memcpy(try dl.w_o.asSliceMut(f32), sl.w_o.data);
                @memcpy(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm.data);
                if (sl.moe) |sm| {
                    const dm = &(dl.moe.?);
                    @memcpy(try dm.router.asSliceMut(f32), sm.router.data);
                    const d_exp: usize = @intCast(self.config.moe_intermediate_size);
                    const d_m = self.config.d_model;
                    const gu_stride = d_exp * d_m;
                    const dn_stride = d_m * d_exp;
                    for (dm.experts, 0..) |*ex, ei| {
                        @memcpy(try ex.w_gate.asSliceMut(f32), sm.routed_w_gate.data[ei * gu_stride ..][0..gu_stride]);
                        @memcpy(try ex.w_up.asSliceMut(f32), sm.routed_w_up.data[ei * gu_stride ..][0..gu_stride]);
                        @memcpy(try ex.w_down.asSliceMut(f32), sm.routed_w_down.data[ei * dn_stride ..][0..dn_stride]);
                    }
                    for (dm.shared_experts, 0..) |*sh, si| {
                        @memcpy(try sh.w_gate.asSliceMut(f32), sm.shared_w_gate[si].data);
                        @memcpy(try sh.w_up.asSliceMut(f32), sm.shared_w_up[si].data);
                        @memcpy(try sh.w_down.asSliceMut(f32), sm.shared_w_down[si].data);
                    }
                } else {
                    @memcpy(try dl.w_gate.asSliceMut(f32), sl.w_gate.data);
                    @memcpy(try dl.w_up.asSliceMut(f32), sl.w_up.data);
                    @memcpy(try dl.w_down.asSliceMut(f32), sl.w_down.data);
                }
            }
            @memcpy(try dst_l.encoder.final_norm.asSliceMut(f32), src_l.encoder.final_norm.data);
            @memcpy(try dst_l.converter.weight.asSliceMut(f32), src_l.converter.weight.data);
            @memcpy(try dst_l.converter.bias.asSliceMut(f32), src_l.converter.bias.data);
            for (src_l.decoder.layers, dst_l.decoder.layers) |sl, *dl| {
                @memcpy(try dl.attn_norm.asSliceMut(f32), sl.attn_norm.data);
                @memcpy(try dl.w_q.asSliceMut(f32), sl.w_q.data);
                @memcpy(try dl.w_k.asSliceMut(f32), sl.w_k.data);
                @memcpy(try dl.w_v.asSliceMut(f32), sl.w_v.data);
                @memcpy(try dl.w_o.asSliceMut(f32), sl.w_o.data);
                @memcpy(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm.data);
                @memcpy(try dl.w_gate.asSliceMut(f32), sl.w_gate.data);
                @memcpy(try dl.w_up.asSliceMut(f32), sl.w_up.data);
                @memcpy(try dl.w_down.asSliceMut(f32), sl.w_down.data);
            }
            @memcpy(try dst_l.decoder.final_norm.asSliceMut(f32), src_l.decoder.final_norm.data);
        }
    }

    /// Downloads all gradient tensors into a full `PhotonWeights` container (for exact parity testing,
    /// including verifying that frozen layers have exact `0.0` gradients).
    pub fn downloadAllGrads(self: *const MetalParamArena, dst: *PhotonWeights) photon.Error!void {
        @memcpy(try dst.enc_embed.asSliceMut(f32), self.g.enc_embed.data);
        @memcpy(try dst.dec_embed.asSliceMut(f32), self.g.dec_embed.data);
        @memcpy(try dst.lm_head.asSliceMut(f32), self.g.lm_head.data);
        if (self.g.start_latent) |sl| {
            @memcpy(try dst.start_latent.?.asSliceMut(f32), sl.data);
        }
        if (self.g.top_enc_loop_in_alpha) |v| {
            @memcpy(try dst.top_enc_loop_in_alpha.?.asSliceMut(f32), v.data);
        }
        if (self.g.top_enc_loop_out_alpha) |v| {
            @memcpy(try dst.top_enc_loop_out_alpha.?.asSliceMut(f32), v.data);
        }
        if (self.g.indexer_w_q) |v| {
            @memcpy(try dst.indexer_w_q.?.asSliceMut(f32), v.data);
        }
        if (self.g.indexer_w_k) |v| {
            @memcpy(try dst.indexer_w_k.?.asSliceMut(f32), v.data);
        }
        if (self.g.indexer_w_head) |v| {
            @memcpy(try dst.indexer_w_head.?.asSliceMut(f32), v.data);
        }
        for (self.g.levels, dst.levels) |*src_l, *dst_l| {
            switch (src_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |sc| {
                    const dc = &dst_l.chunker.rmsnorm_linear;
                    @memcpy(try dc.norm_weight.asSliceMut(f32), sc.norm_weight.data);
                    @memcpy(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data);
                    @memcpy(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data);
                },
                .pos_linear => |sc| {
                    const dc = &dst_l.chunker.pos_linear;
                    @memcpy(try dc.pos_emb.asSliceMut(f32), sc.pos_emb.data);
                    @memcpy(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data);
                    @memcpy(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data);
                },
                .linear => |sc| {
                    const dc = &dst_l.chunker.linear;
                    @memcpy(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data);
                    @memcpy(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data);
                },
            }
            for (src_l.encoder.layers, dst_l.encoder.layers) |sl, *dl| {
                @memcpy(try dl.attn_norm.asSliceMut(f32), sl.attn_norm.data);
                @memcpy(try dl.w_q.asSliceMut(f32), sl.w_q.data);
                @memcpy(try dl.w_k.asSliceMut(f32), sl.w_k.data);
                @memcpy(try dl.w_v.asSliceMut(f32), sl.w_v.data);
                @memcpy(try dl.w_o.asSliceMut(f32), sl.w_o.data);
                @memcpy(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm.data);
                if (sl.moe) |sm| {
                    const dm = &(dl.moe.?);
                    @memcpy(try dm.router.asSliceMut(f32), sm.router.data);
                    const d_exp: usize = @intCast(self.config.moe_intermediate_size);
                    const d_m = self.config.d_model;
                    const gu_stride = d_exp * d_m;
                    const dn_stride = d_m * d_exp;
                    for (dm.experts, 0..) |*ex, ei| {
                        @memcpy(try ex.w_gate.asSliceMut(f32), sm.routed_w_gate.data[ei * gu_stride ..][0..gu_stride]);
                        @memcpy(try ex.w_up.asSliceMut(f32), sm.routed_w_up.data[ei * gu_stride ..][0..gu_stride]);
                        @memcpy(try ex.w_down.asSliceMut(f32), sm.routed_w_down.data[ei * dn_stride ..][0..dn_stride]);
                    }
                    for (dm.shared_experts, 0..) |*sh, si| {
                        @memcpy(try sh.w_gate.asSliceMut(f32), sm.shared_w_gate[si].data);
                        @memcpy(try sh.w_up.asSliceMut(f32), sm.shared_w_up[si].data);
                        @memcpy(try sh.w_down.asSliceMut(f32), sm.shared_w_down[si].data);
                    }
                } else {
                    @memcpy(try dl.w_gate.asSliceMut(f32), sl.w_gate.data);
                    @memcpy(try dl.w_up.asSliceMut(f32), sl.w_up.data);
                    @memcpy(try dl.w_down.asSliceMut(f32), sl.w_down.data);
                }
            }
            @memcpy(try dst_l.encoder.final_norm.asSliceMut(f32), src_l.encoder.final_norm.data);
            @memcpy(try dst_l.converter.weight.asSliceMut(f32), src_l.converter.weight.data);
            @memcpy(try dst_l.converter.bias.asSliceMut(f32), src_l.converter.bias.data);
            for (src_l.decoder.layers, dst_l.decoder.layers) |sl, *dl| {
                @memcpy(try dl.attn_norm.asSliceMut(f32), sl.attn_norm.data);
                @memcpy(try dl.w_q.asSliceMut(f32), sl.w_q.data);
                @memcpy(try dl.w_k.asSliceMut(f32), sl.w_k.data);
                @memcpy(try dl.w_v.asSliceMut(f32), sl.w_v.data);
                @memcpy(try dl.w_o.asSliceMut(f32), sl.w_o.data);
                @memcpy(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm.data);
                @memcpy(try dl.w_gate.asSliceMut(f32), sl.w_gate.data);
                @memcpy(try dl.w_up.asSliceMut(f32), sl.w_up.data);
                @memcpy(try dl.w_down.asSliceMut(f32), sl.w_down.data);
            }
            @memcpy(try dst_l.decoder.final_norm.asSliceMut(f32), src_l.decoder.final_norm.data);
        }
    }
};

// ---------------------------------------------------------------------------
// GPU Differential-LR AdamW Optimizer (Allocates State ONLY for Trainable Mask)
// ---------------------------------------------------------------------------

const MetalDiffAdamW = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    profiler: ?*Profiler,
    config: training.AdamWConfig,
    m_arena: SharedArena,
    v_arena: SharedArena,
    partial_arena: SharedArena,
    entries: []MetalDiffParamEntry,
    partial_sums: SharedView,
    step_count: usize,

    fn appendEntry(
        allocator: std.mem.Allocator,
        list: *std.ArrayList(MetalDiffParamEntry),
        m_arena: *SharedArena,
        v_arena: *SharedArena,
        p: SharedView,
        g: SharedView,
        bf16_shadow: ?SharedU16View,
        decay: bool,
        lr_scale: f32,
    ) std.mem.Allocator.Error!void {
        try list.append(allocator, .{
            .param = p,
            .grad = g,
            .m = m_arena.allocFloats(p.data.len),
            .v = v_arena.allocFloats(p.data.len),
            .bf16_shadow = bf16_shadow,
            .decay = decay,
            .lr_scale = lr_scale,
        });
    }

    fn sizeLayer(cursor: *usize, wl: *const MetalLayerViews) void {
        SharedArena.sizeFloats(cursor, wl.attn_norm.data.len);
        SharedArena.sizeFloats(cursor, wl.w_q.data.len);
        SharedArena.sizeFloats(cursor, wl.w_k.data.len);
        SharedArena.sizeFloats(cursor, wl.w_v.data.len);
        SharedArena.sizeFloats(cursor, wl.w_o.data.len);
        SharedArena.sizeFloats(cursor, wl.ffn_norm.data.len);
        if (wl.moe) |m| {
            SharedArena.sizeFloats(cursor, m.router.data.len);
            SharedArena.sizeFloats(cursor, m.routed_w_gate.data.len);
            SharedArena.sizeFloats(cursor, m.routed_w_up.data.len);
            SharedArena.sizeFloats(cursor, m.routed_w_down.data.len);
            for (m.shared_w_gate) |sg| SharedArena.sizeFloats(cursor, sg.data.len);
            for (m.shared_w_up) |su| SharedArena.sizeFloats(cursor, su.data.len);
            for (m.shared_w_down) |sd| SharedArena.sizeFloats(cursor, sd.data.len);
        } else {
            SharedArena.sizeFloats(cursor, wl.w_gate.data.len);
            SharedArena.sizeFloats(cursor, wl.w_up.data.len);
            SharedArena.sizeFloats(cursor, wl.w_down.data.len);
        }
    }

    fn appendLayer(
        allocator: std.mem.Allocator,
        list: *std.ArrayList(MetalDiffParamEntry),
        m_arena: *SharedArena,
        v_arena: *SharedArena,
        wl: *const MetalLayerViews,
        gl: *const MetalLayerViews,
        bl: ?*const MetalLayerBf16Views,
        lr_scale: f32,
        moe_lr_scale: f32,
    ) std.mem.Allocator.Error!void {
        try appendEntry(allocator, list, m_arena, v_arena, wl.attn_norm, gl.attn_norm, null, false, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_q, gl.w_q, if (bl) |b| b.w_q else null, true, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_k, gl.w_k, if (bl) |b| b.w_k else null, true, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_v, gl.w_v, if (bl) |b| b.w_v else null, true, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_o, gl.w_o, if (bl) |b| b.w_o else null, true, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.ffn_norm, gl.ffn_norm, null, false, lr_scale);
        if (wl.moe) |wm| {
            const gm = gl.moe.?;
            const bm_opt: ?*const MetalMoeLayerBf16Views = if (bl) |b| (if (b.moe) |*bm| bm else null) else null;
            try appendEntry(allocator, list, m_arena, v_arena, wm.router, gm.router, null, true, moe_lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wm.routed_w_gate, gm.routed_w_gate, null, true, moe_lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wm.routed_w_up, gm.routed_w_up, null, true, moe_lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wm.routed_w_down, gm.routed_w_down, null, true, moe_lr_scale);
            for (wm.shared_w_gate, gm.shared_w_gate, 0..) |sg, gg, si| {
                try appendEntry(allocator, list, m_arena, v_arena, sg, gg, if (bm_opt) |bm| bm.shared_w_gate[si] else null, true, moe_lr_scale);
            }
            for (wm.shared_w_up, gm.shared_w_up, 0..) |su, gu, si| {
                try appendEntry(allocator, list, m_arena, v_arena, su, gu, if (bm_opt) |bm| bm.shared_w_up[si] else null, true, moe_lr_scale);
            }
            for (wm.shared_w_down, gm.shared_w_down, 0..) |sd, gd, si| {
                try appendEntry(allocator, list, m_arena, v_arena, sd, gd, if (bm_opt) |bm| bm.shared_w_down[si] else null, true, moe_lr_scale);
            }
        } else {
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_gate, gl.w_gate, if (bl) |b| b.w_gate else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_up, gl.w_up, if (bl) |b| b.w_up else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_down, gl.w_down, if (bl) |b| b.w_down else null, true, lr_scale);
        }
    }

    fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
        params: *const MetalParamArena,
        mask: *const TrainableMask,
        backbone_lr_scale: f32,
        vocab_lr_scale: f32,
        loop_lr_scale: f32,
        indexer_lr_scale: f32,
        moe_lr_scale: f32,
        config: training.AdamWConfig,
    ) Error!MetalDiffAdamW {
        var state_bytes: usize = 0;
        if (mask.enc_embed) SharedArena.sizeFloats(&state_bytes, params.w.enc_embed.data.len);
        if (mask.dec_embed) SharedArena.sizeFloats(&state_bytes, params.w.dec_embed.data.len);
        if (mask.lm_head) SharedArena.sizeFloats(&state_bytes, params.w.lm_head.data.len);
        if (mask.start_latent) {
            if (params.w.start_latent) |sl| SharedArena.sizeFloats(&state_bytes, sl.data.len);
        }
        if (mask.top_enc_loop) {
            if (params.w.top_enc_loop_in_alpha) |v| SharedArena.sizeFloats(&state_bytes, v.data.len);
            if (params.w.top_enc_loop_out_alpha) |v| SharedArena.sizeFloats(&state_bytes, v.data.len);
        }
        if (mask.lightning_indexer) {
            if (params.w.indexer_w_q) |v| SharedArena.sizeFloats(&state_bytes, v.data.len);
            if (params.w.indexer_w_k) |v| SharedArena.sizeFloats(&state_bytes, v.data.len);
            if (params.w.indexer_w_head) |v| SharedArena.sizeFloats(&state_bytes, v.data.len);
        }
        for (params.w.levels, 0..) |*wl, lvl| {
            if (mask.chunker[lvl]) {
                switch (wl.chunker) {
                    .concat => {},
                    .rmsnorm_linear => |wc| {
                        SharedArena.sizeFloats(&state_bytes, wc.norm_weight.data.len);
                        SharedArena.sizeFloats(&state_bytes, wc.proj_weight.data.len);
                        SharedArena.sizeFloats(&state_bytes, wc.proj_bias.data.len);
                    },
                    .pos_linear => |wc| {
                        SharedArena.sizeFloats(&state_bytes, wc.pos_emb.data.len);
                        SharedArena.sizeFloats(&state_bytes, wc.proj_weight.data.len);
                        SharedArena.sizeFloats(&state_bytes, wc.proj_bias.data.len);
                    },
                    .linear => |wc| {
                        SharedArena.sizeFloats(&state_bytes, wc.proj_weight.data.len);
                        SharedArena.sizeFloats(&state_bytes, wc.proj_bias.data.len);
                    },
                }
            }
            for (wl.encoder.layers, 0..) |*lay, li| {
                if (mask.isEncLayerTrainable(lvl, li)) sizeLayer(&state_bytes, lay);
            }
            if (mask.enc_final_norm[lvl]) SharedArena.sizeFloats(&state_bytes, wl.encoder.final_norm.data.len);
            if (mask.converter[lvl]) {
                SharedArena.sizeFloats(&state_bytes, wl.converter.weight.data.len);
                SharedArena.sizeFloats(&state_bytes, wl.converter.bias.data.len);
            }
            for (wl.decoder.layers, 0..) |*lay, li| {
                if (mask.isDecLayerTrainable(lvl, li)) sizeLayer(&state_bytes, lay);
            }
            if (mask.dec_final_norm[lvl]) SharedArena.sizeFloats(&state_bytes, wl.decoder.final_norm.data.len);
        }

        if (state_bytes == 0) return error.NoTrainableParameters;

        var m_arena = SharedArena.init(allocator);
        errdefer m_arena.deinit();
        try m_arena.ensureCapacity(device, state_bytes);
        @memset(m_arena.base_bytes, 0);

        var v_arena = SharedArena.init(allocator);
        errdefer v_arena.deinit();
        try v_arena.ensureCapacity(device, state_bytes);
        @memset(v_arena.base_bytes, 0);

        var list: std.ArrayList(MetalDiffParamEntry) = .empty;
        errdefer list.deinit(allocator);

        const wb_opt = params.w_bf16;
        if (mask.enc_embed) try appendEntry(allocator, &list, &m_arena, &v_arena, params.w.enc_embed, params.g.enc_embed, null, true, 1.0);
        if (mask.dec_embed) try appendEntry(allocator, &list, &m_arena, &v_arena, params.w.dec_embed, params.g.dec_embed, null, true, vocab_lr_scale);
        if (mask.lm_head) try appendEntry(allocator, &list, &m_arena, &v_arena, params.w.lm_head, params.g.lm_head, if (wb_opt) |wb| wb.lm_head else null, true, vocab_lr_scale);
        if (mask.start_latent) {
            if (params.w.start_latent) |sl| {
                try appendEntry(allocator, &list, &m_arena, &v_arena, sl, params.g.start_latent.?, null, false, 1.0);
            }
        }
        if (mask.top_enc_loop) {
            if (params.w.top_enc_loop_in_alpha) |v| {
                try appendEntry(allocator, &list, &m_arena, &v_arena, v, params.g.top_enc_loop_in_alpha.?, null, false, loop_lr_scale);
            }
            if (params.w.top_enc_loop_out_alpha) |v| {
                try appendEntry(allocator, &list, &m_arena, &v_arena, v, params.g.top_enc_loop_out_alpha.?, null, false, loop_lr_scale);
            }
        }
        if (mask.lightning_indexer) {
            if (params.w.indexer_w_q) |v| {
                try appendEntry(allocator, &list, &m_arena, &v_arena, v, params.g.indexer_w_q.?, null, true, indexer_lr_scale);
            }
            if (params.w.indexer_w_k) |v| {
                try appendEntry(allocator, &list, &m_arena, &v_arena, v, params.g.indexer_w_k.?, null, true, indexer_lr_scale);
            }
            if (params.w.indexer_w_head) |v| {
                try appendEntry(allocator, &list, &m_arena, &v_arena, v, params.g.indexer_w_head.?, null, false, indexer_lr_scale);
            }
        }
        for (params.w.levels, params.g.levels, 0..) |*wl, *gl, lvl| {
            const bl_opt: ?*const MetalLevelBf16Views = if (wb_opt) |*wb| &wb.levels[lvl] else null;
            if (mask.chunker[lvl]) {
                const proj_bf16: ?SharedU16View = if (bl_opt) |bl| bl.chunker_proj_weight else null;
                switch (wl.chunker) {
                    .concat => {},
                    .rmsnorm_linear => |wc| {
                        const gc = gl.chunker.rmsnorm_linear;
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.norm_weight, gc.norm_weight, null, false, 1.0);
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.proj_weight, gc.proj_weight, proj_bf16, true, 1.0);
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.proj_bias, gc.proj_bias, null, false, 1.0);
                    },
                    .pos_linear => |wc| {
                        const gc = gl.chunker.pos_linear;
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.pos_emb, gc.pos_emb, null, false, 1.0);
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.proj_weight, gc.proj_weight, proj_bf16, true, 1.0);
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.proj_bias, gc.proj_bias, null, false, 1.0);
                    },
                    .linear => |wc| {
                        const gc = gl.chunker.linear;
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.proj_weight, gc.proj_weight, proj_bf16, true, 1.0);
                        try appendEntry(allocator, &list, &m_arena, &v_arena, wc.proj_bias, gc.proj_bias, null, false, 1.0);
                    },
                }
            }
            for (wl.encoder.layers, gl.encoder.layers, 0..) |*w_lay, *g_lay, li| {
                if (mask.isEncLayerTrainable(lvl, li)) {
                    const b_lay: ?*const MetalLayerBf16Views = if (bl_opt) |bl| &bl.encoder.layers[li] else null;
                    try appendLayer(allocator, &list, &m_arena, &v_arena, w_lay, g_lay, b_lay, backbone_lr_scale, moe_lr_scale);
                }
            }
            if (mask.enc_final_norm[lvl]) {
                try appendEntry(allocator, &list, &m_arena, &v_arena, wl.encoder.final_norm, gl.encoder.final_norm, null, false, 1.0);
            }
            if (mask.converter[lvl]) {
                const conv_bf16: ?SharedU16View = if (bl_opt) |bl| bl.converter_weight else null;
                try appendEntry(allocator, &list, &m_arena, &v_arena, wl.converter.weight, gl.converter.weight, conv_bf16, true, 1.0);
                try appendEntry(allocator, &list, &m_arena, &v_arena, wl.converter.bias, gl.converter.bias, null, false, 1.0);
            }
            for (wl.decoder.layers, gl.decoder.layers, 0..) |*w_lay, *g_lay, li| {
                if (mask.isDecLayerTrainable(lvl, li)) {
                    const b_lay: ?*const MetalLayerBf16Views = if (bl_opt) |bl| &bl.decoder.layers[li] else null;
                    try appendLayer(allocator, &list, &m_arena, &v_arena, w_lay, g_lay, b_lay, backbone_lr_scale, moe_lr_scale);
                }
            }
            if (mask.dec_final_norm[lvl]) {
                try appendEntry(allocator, &list, &m_arena, &v_arena, wl.decoder.final_norm, gl.decoder.final_norm, null, false, 1.0);
            }
        }

        const entries = try list.toOwnedSlice(allocator);
        errdefer allocator.free(entries);

        var total_partials: usize = 0;
        for (entries) |e| {
            total_partials += @max(1, @min(divCeil(e.param.data.len, 256), MAX_GRAD_NORM_TGS_PER_TENSOR));
        }

        var partial_arena = SharedArena.init(allocator);
        errdefer partial_arena.deinit();
        try partial_arena.ensureCapacity(device, total_partials * @sizeOf(f32) + 256);
        const partial_sums = partial_arena.allocFloats(total_partials);

        return .{
            .allocator = allocator,
            .device = device,
            .train_kernels = train_kernels,
            .profiler = profiler,
            .config = config,
            .m_arena = m_arena,
            .v_arena = v_arena,
            .partial_arena = partial_arena,
            .entries = entries,
            .partial_sums = partial_sums,
            .step_count = 0,
        };
    }

    fn deinit(self: *MetalDiffAdamW) void {
        self.allocator.free(self.entries);
        self.partial_arena.deinit();
        self.v_arena.deinit();
        self.m_arena.deinit();
    }

    fn step(self: *MetalDiffAdamW, zero_grads_after: bool) Error!struct { lr: f32, grad_norm: f64 } {
        self.step_count += 1;

        // 1. GPU gradient L2 norm partial reduction across all trainable tensors in 1 concurrent CB.
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            var off: usize = 0;
            for (self.entries) |e| {
                const n_tgs = @max(1, @min(divCeil(e.param.data.len, 256), MAX_GRAD_NORM_TGS_PER_TENSOR));
                const dst_slice = BufferSlice.at(self.partial_sums.slice.buffer, self.partial_sums.slice.offset + @as(u64, @intCast(off * @sizeOf(f32))));
                try self.train_kernels.encodeGradNormSq(&enc, e.grad.slice, dst_slice, e.param.data.len, n_tgs);
                off += n_tgs;
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_grad_norm");
        }

        var sum_sq: f64 = 0.0;
        for (self.partial_sums.data) |v| {
            sum_sq += @as(f64, @floatCast(v));
        }
        const grad_norm = @sqrt(sum_sq);
        const clip_scale: f32 = if (self.config.grad_clip_norm > 0.0 and grad_norm > @as(f64, @floatCast(self.config.grad_clip_norm)))
            @floatCast(@as(f64, @floatCast(self.config.grad_clip_norm)) / grad_norm)
        else
            1.0;

        const base_lr = self.config.lrAtStep(self.step_count);
        const b1 = self.config.beta1;
        const b2 = self.config.beta2;
        const t_f: f64 = @floatFromInt(self.step_count);
        const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @floatCast(b1), t_f)));
        const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @floatCast(b2), t_f)));

        // 2. GPU decoupled AdamW update (+ optional fused grad zeroing + in-CB BF16 shadow refresh) across all trainable tensors.
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            var has_bf16_shadows = false;
            for (self.entries) |e| {
                const lr = base_lr * e.lr_scale;
                const wd: f32 = if (e.decay) self.config.weight_decay else 0.0;
                try self.train_kernels.encodeAdamWStep(
                    &enc,
                    e.param.slice,
                    e.grad.slice,
                    e.m.slice,
                    e.v.slice,
                    e.param.data.len,
                    lr,
                    b1,
                    b2,
                    inv_bc1,
                    inv_bc2,
                    self.config.eps,
                    wd,
                    clip_scale,
                    zero_grads_after,
                );
                if (e.bf16_shadow != null) has_bf16_shadows = true;
            }
            if (has_bf16_shadows) {
                enc.memoryBarrier();
                for (self.entries) |e| {
                    if (e.bf16_shadow) |shadow| {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, e.param.slice, shadow.slice, e.param.data.len);
                    }
                }
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_adamw");
        }

        return .{ .lr = base_lr, .grad_norm = grad_norm };
    }
};

// ---------------------------------------------------------------------------
// Batched Activation Cache (Zero Per-Step Metal Allocations, Full-Stack 1-CB)
// ---------------------------------------------------------------------------

const BatchedMoeLayerCache = struct {
    logits: SharedView, // [M, E]
    probs: SharedView, // [M, E]
    topk_ids: SharedU32View, // [M, K]
    topk_weights: SharedView, // [M, K]
    topk_prob_sum: SharedView, // [M]
    expert_frac: SharedView, // [E]
    expert_offsets: SharedU32View, // [E + 1]
    bucket_slots: SharedU32View, // [M * K]
    stats_out: SharedView, // [2] -> [lb_loss, entropy]
    gate: SharedView, // [M * K, D_exp]
    up: SharedView, // [M * K, D_exp]
    hidden: SharedView, // [M * K, D_exp]
    expert_out: SharedView, // [M * K, D]
    num_shared: usize,
    shared_gate: [photon.MAX_MOE_SHARED_EXPERTS]SharedView = undefined,
    shared_up: [photon.MAX_MOE_SHARED_EXPERTS]SharedView = undefined,
    shared_hidden: [photon.MAX_MOE_SHARED_EXPERTS]SharedView = undefined,
    shared_tmp: SharedView, // [M, D]
};

const BatchedLayerCache = struct {
    h_in: SharedView,
    attn_inv_rms: SharedView,
    attn_normed: SharedView,
    q_rot: SharedView,
    k_rot: SharedView,
    v_buf: SharedView,
    attn_probs: SharedView,
    ctx_buf: SharedView,
    h_mid: SharedView,
    ffn_inv_rms: SharedView,
    ffn_normed: SharedView,
    gate: SharedView,
    up: SharedView,
    ffn_hidden: SharedView,
    moe: ?BatchedMoeLayerCache = null,
};

const SwaAttnShape = struct {
    num_chunks: usize,
    prefix_len: usize,
    chunk_size: usize,
    num_tokens: usize,
    swa_window: usize,
    recall_max_keys: usize = 0,

    fn seqRows(self: SwaAttnShape) usize {
        return self.num_chunks * self.prefix_len + self.num_tokens;
    }

    fn probsPerHead(self: SwaAttnShape) usize {
        return self.seqRows() * (self.prefix_len + self.recall_max_keys + self.swa_window + 1);
    }
};

const RecallRopeShape = struct {
    num_seqs: usize,
    num_blocks: usize,
    block_len: usize,
    rope_base: usize,
};

const SwaRecallMeta = struct {
    meta_stride: usize,
    num_metas: usize,
    max_k: usize,
    max_elig_blocks: usize,
    recall_cache: *const BatchedStackCache,
    meta_sel_counts: SharedU32View,
    meta_sel_blocks: SharedU32View,
};

const BatchedStackCache = struct {
    num_seqs: usize,
    seq_len: usize,
    pos_offset: usize,
    swa_shape: ?SwaAttnShape = null,
    recall_rope_shape: ?RecallRopeShape = null,
    layers: []BatchedLayerCache,
    h_final_in: SharedView,
    final_inv_rms: SharedView,
};

const BatchedChunkerCache = struct {
    num_chunks: usize,
    flat_in: usize,
    packed_in: ?SharedView = null,
    aux: ?SharedView = null,
    inv_rms: ?SharedView = null,
};

const BatchedLoopedEncCache = struct {
    allocator: std.mem.Allocator,
    loop_caches: []BatchedStackCache, // length R - 1 (loops r = 1 .. R - 1)
    h_states: []SharedView, // length R - 1 (h_1 .. h_{R-1})
    enc_outs: []SharedView, // length R - 1 (enc_out_1 .. enc_out_{R-1})
    in_alpha: f32,
    out_alpha: f32,

    fn deinit(self: *BatchedLoopedEncCache) void {
        self.allocator.free(self.loop_caches);
        self.allocator.free(self.h_states);
        self.allocator.free(self.enc_outs);
    }
};

const BatchedLevelCache = struct {
    agg_summaries: SharedView,
    enc_states: SharedView,
    chunker_cache: BatchedChunkerCache,
    enc_stack_cache: ?BatchedStackCache,
    enc_loop_cache: ?BatchedLoopedEncCache = null,
    conv_prefixes: SharedView,
    dec_reconstructions: SharedView,
    dec_full_cache: ?BatchedStackCache,
    dec_tail_cache: ?BatchedStackCache,
    dec_full_in: ?SharedView,
    dec_full_out: ?SharedView,
    dec_tail_in: ?SharedView,
    dec_tail_out: ?SharedView,
};

fn sizeStackCache(cursor: *usize, cfg: StackConfig, num_seqs: usize, seq_len: usize) void {
    return sizeStackCacheWithSwaAndMoE(cursor, cfg, num_seqs, seq_len, null, null);
}

fn sizeStackCacheWithSwa(cursor: *usize, cfg: StackConfig, num_seqs: usize, seq_len: usize, swa_shape: ?SwaAttnShape) void {
    return sizeStackCacheWithSwaAndMoE(cursor, cfg, num_seqs, seq_len, swa_shape, null);
}

fn sizeStackCacheWithSwaAndMoE(
    cursor: *usize,
    cfg: StackConfig,
    num_seqs: usize,
    seq_len: usize,
    swa_shape: ?SwaAttnShape,
    moe_cfg: ?*const PhotonConfig,
) void {
    const total_rows = num_seqs * seq_len;
    if (total_rows == 0) return;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const probs_per_head = if (swa_shape) |sw| sw.probsPerHead() else seq_len * (seq_len + 1) / 2;

    for (0..cfg.n_layers) |_| {
        SharedArena.sizeFloats(cursor, total_rows * d); // h_in
        SharedArena.sizeFloats(cursor, total_rows); // attn_inv_rms
        SharedArena.sizeFloats(cursor, total_rows * d); // attn_normed
        SharedArena.sizeFloats(cursor, total_rows * q_dim); // q_rot
        SharedArena.sizeFloats(cursor, total_rows * kv_dim); // k_rot
        SharedArena.sizeFloats(cursor, total_rows * kv_dim); // v_buf
        SharedArena.sizeFloats(cursor, num_seqs * cfg.n_heads * probs_per_head); // attn_probs
        SharedArena.sizeFloats(cursor, total_rows * q_dim); // ctx_buf
        SharedArena.sizeFloats(cursor, total_rows * d); // h_mid
        SharedArena.sizeFloats(cursor, total_rows); // ffn_inv_rms
        SharedArena.sizeFloats(cursor, total_rows * d); // ffn_normed
        if (moe_cfg) |mc| {
            const n_exp: usize = @intCast(mc.moe_num_experts);
            const top_k: usize = @intCast(mc.moe_top_k);
            const n_sh: usize = @intCast(mc.moe_num_shared_experts);
            const d_exp: usize = @intCast(mc.moe_intermediate_size);
            SharedArena.sizeFloats(cursor, total_rows * n_exp); // logits
            SharedArena.sizeFloats(cursor, total_rows * n_exp); // probs
            SharedArena.sizeU32s(cursor, total_rows * top_k); // topk_ids
            SharedArena.sizeFloats(cursor, total_rows * top_k); // topk_weights
            SharedArena.sizeFloats(cursor, total_rows); // topk_prob_sum
            SharedArena.sizeFloats(cursor, n_exp); // expert_frac
            SharedArena.sizeU32s(cursor, n_exp + 1); // expert_offsets
            SharedArena.sizeU32s(cursor, total_rows * top_k); // bucket_slots
            SharedArena.sizeFloats(cursor, 2); // stats_out
            SharedArena.sizeFloats(cursor, total_rows * top_k * d_exp); // gate
            SharedArena.sizeFloats(cursor, total_rows * top_k * d_exp); // up
            SharedArena.sizeFloats(cursor, total_rows * top_k * d_exp); // hidden
            SharedArena.sizeFloats(cursor, total_rows * top_k * d); // expert_out
            for (0..n_sh) |_| {
                SharedArena.sizeFloats(cursor, total_rows * d_exp); // shared_gate
                SharedArena.sizeFloats(cursor, total_rows * d_exp); // shared_up
                SharedArena.sizeFloats(cursor, total_rows * d_exp); // shared_hidden
            }
            SharedArena.sizeFloats(cursor, total_rows * d); // shared_tmp
        } else {
            SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // gate
            SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // up
            SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // ffn_hidden
        }
    }
    SharedArena.sizeFloats(cursor, total_rows * d); // h_final_in
    SharedArena.sizeFloats(cursor, total_rows); // final_inv_rms
}

pub const DistillTargetSource = union(enum) {
    none: void,
    topk_cache: struct {
        /// `[B * (T - 1) * top_k]`
        ids: []const u32,
        /// `[B * (T - 1) * top_k]`
        probs: []const f32,
        top_k: usize,
    },
    online_teacher_logits: BufferSlice, // `[B * T, V]` on GPU directly from MetalTeacherRunner
    online_teacher_topk: struct {
        ids: BufferSlice, // `[B * (T - 1) * top_k]` on GPU directly from MetalTeacherRunner.forwardBatchTopK
        probs: BufferSlice, // `[B * (T - 1) * top_k]` on GPU
        top_k: usize,
    },
};

pub const NeedleSupervisionTarget = struct {
    answer_meta_start: usize,
    answer_meta_end: usize,
    needle_block_start: usize,
    needle_block_end: usize,
};

pub const DistillStepOptions = struct {
    /// When true (and `num_levels >= 2`), runs a stop-grad top-level probe to obtain `X_hat^(L-1)`
    /// and feeds it into `chunker[L]` instead of `X^(L-1)` (1-step RecGen scheduled rollout, ADR-0003).
    use_scheduled_rollout: bool = false,
    /// When true and EMA lower encoder is initialized, compares `X_hat^(l-1)` against `X_ema^(l-1)`.
    use_ema_target: bool = false,
    /// Diagnostic ablation: zeroes `conv[1]` output (`U_k^(1)`) during eval (`do_backward == false`).
    zero_coarse_prefix_lvl0: bool = false,
    /// Optional runtime override for sparse fine-block recall `K` (`null` uses `config.sparse_recall_top_k`, ADR-0006).
    sparse_recall_top_k_override: ?u32 = null,
    /// Optional per-window needle supervision targets for Lightning Indexer exact block CE (ADR-0007).
    needle_targets: ?[]const ?NeedleSupervisionTarget = null,
    /// Optional dense teacher block-aggregated attention `[B, M_t, M_t]` for Lightning Indexer prose KL (ADR-0007).
    teacher_block_attn: ?[]const f32 = null,
    teacher_block_attn_metas: usize = 0,
    /// Weight on Lightning Indexer exact needle CE loss (`0.0` = disabled).
    indexer_loss_weight: f32 = 0.0,
    /// Weight on Lightning Indexer dense teacher block-attention KL loss (`0.0` = disabled).
    indexer_prose_loss_weight: f32 = 0.0,
    /// Softmax temperature `tau_idx` for Lightning Indexer supervision losses (default `1.0`).
    indexer_tau: f32 = 1.0,
    /// Gradient scale applied to `dX^(L)` flowing back from Lightning Indexer into `enc[L]` (default `1.0`).
    indexer_enc_grad_scale: f32 = 1.0,
};

const EmaLowerLevelViews = struct {
    chunker: MetalChunkerViews,
    encoder: MetalStackViews,
    chunker_proj_bf16: ?SharedU16View = null,
    encoder_bf16: ?MetalStackBf16Views = null,
};

const EmaLowerEncoder = struct {
    allocator: std.mem.Allocator,
    weight_arena: SharedArena,
    bf16_arena: SharedArena,
    enc_embed: SharedView,
    levels: []EmaLowerLevelViews,
    has_bf16: bool,

    fn initFromParams(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
        cfg: *const PhotonConfig,
        params: *const MetalParamArena,
        enable_bf16: bool,
    ) Error!EmaLowerEncoder {
        const lower_levels = if (cfg.num_levels > 1) cfg.num_levels - 1 else 0;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        var f32_bytes: usize = 0;
        SharedArena.sizeFloats(&f32_bytes, cfg.vocab_size * cfg.d_0_enc);
        for (0..lower_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            switch (cfg.chunkerTypeAt(lvl)) {
                .concat => {},
                .rmsnorm_linear => {
                    SharedArena.sizeFloats(&f32_bytes, flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d * flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d);
                },
                .pos_linear => {
                    SharedArena.sizeFloats(&f32_bytes, flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d * flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d);
                },
                .linear => {
                    SharedArena.sizeFloats(&f32_bytes, d * flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d);
                },
            }
            for (0..cfg.n_layers) |_| {
                SharedArena.sizeFloats(&f32_bytes, d);
                SharedArena.sizeFloats(&f32_bytes, q_dim * d);
                SharedArena.sizeFloats(&f32_bytes, kv_dim * d);
                SharedArena.sizeFloats(&f32_bytes, kv_dim * d);
                SharedArena.sizeFloats(&f32_bytes, d * q_dim);
                SharedArena.sizeFloats(&f32_bytes, d);
                SharedArena.sizeFloats(&f32_bytes, cfg.d_ff * d);
                SharedArena.sizeFloats(&f32_bytes, cfg.d_ff * d);
                SharedArena.sizeFloats(&f32_bytes, d * cfg.d_ff);
            }
            SharedArena.sizeFloats(&f32_bytes, d);
        }

        var weight_arena = SharedArena.init(allocator);
        errdefer weight_arena.deinit();
        try weight_arena.ensureCapacity(device, f32_bytes + 4096);

        var bf16_arena = SharedArena.init(allocator);
        errdefer bf16_arena.deinit();
        if (enable_bf16 and lower_levels > 0) {
            var bf16_bytes: usize = 0;
            for (0..lower_levels) |lvl| {
                const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
                if (cfg.chunkerTypeAt(lvl) != .concat) {
                    SharedArena.sizeU16s(&bf16_bytes, d * flat_in);
                }
                for (0..cfg.n_layers) |_| {
                    SharedArena.sizeU16s(&bf16_bytes, q_dim * d);
                    SharedArena.sizeU16s(&bf16_bytes, kv_dim * d);
                    SharedArena.sizeU16s(&bf16_bytes, kv_dim * d);
                    SharedArena.sizeU16s(&bf16_bytes, d * q_dim);
                    SharedArena.sizeU16s(&bf16_bytes, cfg.d_ff * d);
                    SharedArena.sizeU16s(&bf16_bytes, cfg.d_ff * d);
                    SharedArena.sizeU16s(&bf16_bytes, d * cfg.d_ff);
                }
            }
            try bf16_arena.ensureCapacity(device, bf16_bytes + 4096);
        }

        const enc_embed = weight_arena.allocFloats(cfg.vocab_size * cfg.d_0_enc);
        @memcpy(enc_embed.data, params.w.enc_embed.data);

        const levels = try allocator.alloc(EmaLowerLevelViews, lower_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                allocator.free(lv.encoder.layers);
                if (lv.encoder_bf16) |eb| allocator.free(eb.layers);
            }
            allocator.free(levels);
        }

        for (0..lower_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const src_l = &params.w.levels[lvl];
            const chunker: MetalChunkerViews = switch (cfg.chunkerTypeAt(lvl)) {
                .concat => .concat,
                .rmsnorm_linear => blk: {
                    const dst = MetalChunkerViews{ .rmsnorm_linear = .{
                        .norm_weight = weight_arena.allocFloats(flat_in),
                        .proj_weight = weight_arena.allocFloats(d * flat_in),
                        .proj_bias = weight_arena.allocFloats(d),
                    } };
                    @memcpy(dst.rmsnorm_linear.norm_weight.data, src_l.chunker.rmsnorm_linear.norm_weight.data);
                    @memcpy(dst.rmsnorm_linear.proj_weight.data, src_l.chunker.rmsnorm_linear.proj_weight.data);
                    @memcpy(dst.rmsnorm_linear.proj_bias.data, src_l.chunker.rmsnorm_linear.proj_bias.data);
                    break :blk dst;
                },
                .pos_linear => blk: {
                    const dst = MetalChunkerViews{ .pos_linear = .{
                        .pos_emb = weight_arena.allocFloats(flat_in),
                        .proj_weight = weight_arena.allocFloats(d * flat_in),
                        .proj_bias = weight_arena.allocFloats(d),
                    } };
                    @memcpy(dst.pos_linear.pos_emb.data, src_l.chunker.pos_linear.pos_emb.data);
                    @memcpy(dst.pos_linear.proj_weight.data, src_l.chunker.pos_linear.proj_weight.data);
                    @memcpy(dst.pos_linear.proj_bias.data, src_l.chunker.pos_linear.proj_bias.data);
                    break :blk dst;
                },
                .linear => blk: {
                    const dst = MetalChunkerViews{ .linear = .{
                        .proj_weight = weight_arena.allocFloats(d * flat_in),
                        .proj_bias = weight_arena.allocFloats(d),
                    } };
                    @memcpy(dst.linear.proj_weight.data, src_l.chunker.linear.proj_weight.data);
                    @memcpy(dst.linear.proj_bias.data, src_l.chunker.linear.proj_bias.data);
                    break :blk dst;
                },
            };

            const enc_layers = try allocator.alloc(MetalLayerViews, cfg.n_layers);
            errdefer allocator.free(enc_layers);
            for (enc_layers, src_l.encoder.layers) |*dl, sl| {
                dl.* = .{
                    .attn_norm = weight_arena.allocFloats(d),
                    .w_q = weight_arena.allocFloats(q_dim * d),
                    .w_k = weight_arena.allocFloats(kv_dim * d),
                    .w_v = weight_arena.allocFloats(kv_dim * d),
                    .w_o = weight_arena.allocFloats(d * q_dim),
                    .ffn_norm = weight_arena.allocFloats(d),
                    .w_gate = weight_arena.allocFloats(cfg.d_ff * d),
                    .w_up = weight_arena.allocFloats(cfg.d_ff * d),
                    .w_down = weight_arena.allocFloats(d * cfg.d_ff),
                };
                @memcpy(dl.attn_norm.data, sl.attn_norm.data);
                @memcpy(dl.w_q.data, sl.w_q.data);
                @memcpy(dl.w_k.data, sl.w_k.data);
                @memcpy(dl.w_v.data, sl.w_v.data);
                @memcpy(dl.w_o.data, sl.w_o.data);
                @memcpy(dl.ffn_norm.data, sl.ffn_norm.data);
                @memcpy(dl.w_gate.data, sl.w_gate.data);
                @memcpy(dl.w_up.data, sl.w_up.data);
                @memcpy(dl.w_down.data, sl.w_down.data);
            }
            const enc_final = weight_arena.allocFloats(d);
            @memcpy(enc_final.data, src_l.encoder.final_norm.data);

            var c_bf16: ?SharedU16View = null;
            var e_bf16: ?MetalStackBf16Views = null;
            if (enable_bf16) {
                if (cfg.chunkerTypeAt(lvl) != .concat) {
                    c_bf16 = bf16_arena.allocU16s(d * flat_in);
                }
                const bl = try allocator.alloc(MetalLayerBf16Views, cfg.n_layers);
                for (bl) |*b| {
                    b.* = .{
                        .w_q = bf16_arena.allocU16s(q_dim * d),
                        .w_k = bf16_arena.allocU16s(kv_dim * d),
                        .w_v = bf16_arena.allocU16s(kv_dim * d),
                        .w_o = bf16_arena.allocU16s(d * q_dim),
                        .w_gate = bf16_arena.allocU16s(cfg.d_ff * d),
                        .w_up = bf16_arena.allocU16s(cfg.d_ff * d),
                        .w_down = bf16_arena.allocU16s(d * cfg.d_ff),
                    };
                }
                e_bf16 = .{ .layers = bl };
            }

            levels[lvl] = .{
                .chunker = chunker,
                .encoder = .{ .layers = enc_layers, .final_norm = enc_final },
                .chunker_proj_bf16 = c_bf16,
                .encoder_bf16 = e_bf16,
            };
            init_lvls += 1;
        }

        var self = EmaLowerEncoder{
            .allocator = allocator,
            .weight_arena = weight_arena,
            .bf16_arena = bf16_arena,
            .enc_embed = enc_embed,
            .levels = levels,
            .has_bf16 = enable_bf16 and lower_levels > 0,
        };
        if (self.has_bf16) {
            try self.syncBf16(device, train_kernels, profiler);
        }
        return self;
    }

    fn deinit(self: *EmaLowerEncoder) void {
        for (self.levels) |*lv| {
            self.allocator.free(lv.encoder.layers);
            if (lv.encoder_bf16) |eb| self.allocator.free(eb.layers);
        }
        self.allocator.free(self.levels);
        self.bf16_arena.deinit();
        self.weight_arena.deinit();
    }

    fn blendSlice(dst: []f32, src: []const f32, decay: f32) void {
        const one_minus = 1.0 - decay;
        const Vec = @Vector(8, f32);
        const vd: Vec = @splat(decay);
        const vom: Vec = @splat(one_minus);
        var i: usize = 0;
        const vec_end = dst.len - (dst.len % 8);
        while (i < vec_end) : (i += 8) {
            const a: Vec = dst[i..][0..8].*;
            const b: Vec = src[i..][0..8].*;
            dst[i..][0..8].* = a * vd + b * vom;
        }
        while (i < dst.len) : (i += 1) {
            dst[i] = dst[i] * decay + src[i] * one_minus;
        }
    }

    fn syncBf16(
        self: *EmaLowerEncoder,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
    ) MetalError!void {
        if (!self.has_bf16 or self.levels.len == 0) return;
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        for (self.levels) |*lv| {
            if (lv.chunker_proj_bf16) |cb| {
                const w_slice = switch (lv.chunker) {
                    .concat => unreachable,
                    .rmsnorm_linear => |c| c.proj_weight,
                    .pos_linear => |c| c.proj_weight,
                    .linear => |c| c.proj_weight,
                };
                try train_kernels.encodeCastF32ToBf16(&enc, w_slice.slice, cb.slice, w_slice.data.len);
            }
            if (lv.encoder_bf16) |eb| {
                for (lv.encoder.layers, eb.layers) |lay, blay| {
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_gate.slice, blay.w_gate.slice, lay.w_gate.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_up.slice, blay.w_up.slice, lay.w_up.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_down.slice, blay.w_down.slice, lay.w_down.data.len);
                }
            }
        }
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_ema_bf16_sync");
    }

    fn updateFromParams(
        self: *EmaLowerEncoder,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
        params: *const MetalParamArena,
        decay: f32,
    ) MetalError!void {
        blendSlice(self.enc_embed.data, params.w.enc_embed.data, decay);
        for (self.levels, 0..) |*dl, lvl| {
            const sl = &params.w.levels[lvl];
            switch (dl.chunker) {
                .concat => {},
                .rmsnorm_linear => |dc| {
                    const sc = sl.chunker.rmsnorm_linear;
                    blendSlice(dc.norm_weight.data, sc.norm_weight.data, decay);
                    blendSlice(dc.proj_weight.data, sc.proj_weight.data, decay);
                    blendSlice(dc.proj_bias.data, sc.proj_bias.data, decay);
                },
                .pos_linear => |dc| {
                    const sc = sl.chunker.pos_linear;
                    blendSlice(dc.pos_emb.data, sc.pos_emb.data, decay);
                    blendSlice(dc.proj_weight.data, sc.proj_weight.data, decay);
                    blendSlice(dc.proj_bias.data, sc.proj_bias.data, decay);
                },
                .linear => |dc| {
                    const sc = sl.chunker.linear;
                    blendSlice(dc.proj_weight.data, sc.proj_weight.data, decay);
                    blendSlice(dc.proj_bias.data, sc.proj_bias.data, decay);
                },
            }
            for (dl.encoder.layers, sl.encoder.layers) |dlay, slay| {
                blendSlice(dlay.attn_norm.data, slay.attn_norm.data, decay);
                blendSlice(dlay.w_q.data, slay.w_q.data, decay);
                blendSlice(dlay.w_k.data, slay.w_k.data, decay);
                blendSlice(dlay.w_v.data, slay.w_v.data, decay);
                blendSlice(dlay.w_o.data, slay.w_o.data, decay);
                blendSlice(dlay.ffn_norm.data, slay.ffn_norm.data, decay);
                blendSlice(dlay.w_gate.data, slay.w_gate.data, decay);
                blendSlice(dlay.w_up.data, slay.w_up.data, decay);
                blendSlice(dlay.w_down.data, slay.w_down.data, decay);
            }
            blendSlice(dl.encoder.final_norm.data, sl.encoder.final_norm.data, decay);
        }
        if (self.has_bf16) {
            try self.syncBf16(device, train_kernels, profiler);
        }
    }
};

// ---------------------------------------------------------------------------
// Metal GPU Distillation Engine (Masked Full-Stack 1-CB Student + GPU Loss)
// ---------------------------------------------------------------------------

pub const MetalDistillEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    precision: TrainPrecision,
    config: PhotonConfig,
    params: MetalParamArena,
    act_arena: SharedArena,
    scratch_arena: SharedArena,
    probe_arena: SharedArena,
    moe_scratch_arena: SharedArena,
    active_moe_alpha_lb: f32 = 0.0,
    last_moe_lb_loss: f64 = 0.0,
    last_moe_entropy: f64 = 0.0,
    ema_lower: ?EmaLowerEncoder,
    layer_cache_pool: std.ArrayList(BatchedLayerCache),
    last_logits_view: ?SharedView = null,
    last_recall_sel_counts: ?SharedU32View = null,
    last_recall_sel_blocks: ?SharedU32View = null,
    last_recall_num_metas: usize = 0,
    last_recall_max_k: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        profiler: ?*Profiler,
        cfg: PhotonConfig,
    ) Error!MetalDistillEngine {
        return initWithPrecision(allocator, device, train_kernels, photon_kernels, profiler, cfg, .f32);
    }

    pub fn initWithPrecision(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        profiler: ?*Profiler,
        cfg: PhotonConfig,
        requested_precision: TrainPrecision,
    ) Error!MetalDistillEngine {
        try cfg.validate();
        const precision = TrainPrecision.resolve(requested_precision, train_kernels);
        var params = try MetalParamArena.init(allocator, device, cfg, precision == .bf16_nax);
        errdefer params.deinit();

        return .{
            .allocator = allocator,
            .device = device,
            .train_kernels = train_kernels,
            .photon_kernels = photon_kernels,
            .profiler = profiler,
            .precision = precision,
            .config = cfg,
            .params = params,
            .act_arena = SharedArena.init(allocator),
            .scratch_arena = SharedArena.init(allocator),
            .probe_arena = SharedArena.init(allocator),
            .moe_scratch_arena = SharedArena.init(allocator),
            .ema_lower = null,
            .layer_cache_pool = .empty,
        };
    }

    pub fn initEmaLowerEncoder(self: *MetalDistillEngine) Error!void {
        if (self.config.num_levels < 2) return;
        if (self.ema_lower) |*e| {
            e.deinit();
            self.ema_lower = null;
        }
        self.ema_lower = try EmaLowerEncoder.initFromParams(
            self.allocator,
            self.device,
            self.train_kernels,
            self.profiler,
            &self.config,
            &self.params,
            self.precision == .bf16_nax and self.params.w_bf16 != null,
        );
    }

    pub fn updateEmaLowerEncoder(self: *MetalDistillEngine, decay: f32) Error!void {
        if (self.ema_lower) |*e| {
            try e.updateFromParams(self.device, self.train_kernels, self.profiler, &self.params, decay);
        }
    }

    pub fn uploadWeights(self: *MetalDistillEngine, weights: *const PhotonWeights) Error!void {
        try self.params.uploadWeights(weights);
        if (self.precision == .bf16_nax) {
            try self.params.syncAllBf16Shadows(self.device, self.train_kernels, self.profiler);
        }
    }

    pub fn deinit(self: *MetalDistillEngine) void {
        if (self.ema_lower) |*e| e.deinit();
        self.layer_cache_pool.deinit(self.allocator);
        self.moe_scratch_arena.deinit();
        self.probe_arena.deinit();
        self.scratch_arena.deinit();
        self.act_arena.deinit();
        self.params.deinit();
    }

    /// Runs a no-grad Transformer stack forward pass in ONE CommandBuffer using caller-supplied
    /// scratch buffers (zero `act_arena` or `layer_cache_pool` allocations).
    fn batchedStackForwardNoGradGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        out: SharedView,
        h_buf: SharedView,
        normed: SharedView,
        inv_rms: SharedView,
        q_buf: SharedView,
        k_buf: SharedView,
        v_buf: SharedView,
        ctx_buf: SharedView,
        sub_out: SharedView,
        gate: SharedView,
        up: SharedView,
        ffn_hidden: SharedView,
        act_bf16: ?SharedU16View,
    ) Error!void {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        @memcpy(h_buf.data[0 .. total_rows * d], input.data[0 .. total_rows * d]);

        const use_bf16 = (self.precision == .bf16_nax and stack_bf16 != null and act_bf16 != null);
        const has_moe_stack = (cfg.n_layers > 0 and stack_w.layers[0].moe != null);
        var moe_logits: SharedView = undefined;
        var moe_probs: SharedView = undefined;
        var moe_topk_ids: SharedU32View = undefined;
        var moe_topk_weights: SharedView = undefined;
        var moe_topk_prob_sum: SharedView = undefined;
        var moe_gate: SharedView = undefined;
        var moe_up: SharedView = undefined;
        var moe_hidden: SharedView = undefined;
        var moe_expert_out: SharedView = undefined;
        var moe_sh_gate: SharedView = undefined;
        var moe_sh_up: SharedView = undefined;
        var moe_sh_hidden: SharedView = undefined;
        var moe_sh_tmp: SharedView = undefined;
        if (has_moe_stack) {
            const n_exp: usize = @intCast(self.config.moe_num_experts);
            const top_k: usize = @intCast(self.config.moe_top_k);
            const d_exp: usize = @intCast(self.config.moe_intermediate_size);
            var m_bytes: usize = 0;
            SharedArena.sizeFloats(&m_bytes, total_rows * n_exp); // logits
            SharedArena.sizeFloats(&m_bytes, total_rows * n_exp); // probs
            SharedArena.sizeU32s(&m_bytes, total_rows * top_k); // topk_ids
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k); // topk_weights
            SharedArena.sizeFloats(&m_bytes, total_rows); // topk_prob_sum
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d_exp); // gate
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d_exp); // up
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d_exp); // hidden
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d); // expert_out
            SharedArena.sizeFloats(&m_bytes, total_rows * d_exp); // sh_gate
            SharedArena.sizeFloats(&m_bytes, total_rows * d_exp); // sh_up
            SharedArena.sizeFloats(&m_bytes, total_rows * d_exp); // sh_hidden
            SharedArena.sizeFloats(&m_bytes, total_rows * d); // sh_tmp
            try self.moe_scratch_arena.ensureCapacity(self.device, m_bytes + 4096);
            self.moe_scratch_arena.reset();
            moe_logits = self.moe_scratch_arena.allocFloats(total_rows * n_exp);
            moe_probs = self.moe_scratch_arena.allocFloats(total_rows * n_exp);
            moe_topk_ids = self.moe_scratch_arena.allocU32s(total_rows * top_k);
            moe_topk_weights = self.moe_scratch_arena.allocFloats(total_rows * top_k);
            moe_topk_prob_sum = self.moe_scratch_arena.allocFloats(total_rows);
            moe_gate = self.moe_scratch_arena.allocFloats(total_rows * top_k * d_exp);
            moe_up = self.moe_scratch_arena.allocFloats(total_rows * top_k * d_exp);
            moe_hidden = self.moe_scratch_arena.allocFloats(total_rows * top_k * d_exp);
            moe_expert_out = self.moe_scratch_arena.allocFloats(total_rows * top_k * d);
            moe_sh_gate = self.moe_scratch_arena.allocFloats(total_rows * d_exp);
            moe_sh_up = self.moe_scratch_arena.allocFloats(total_rows * d_exp);
            moe_sh_hidden = self.moe_scratch_arena.allocFloats(total_rows * d_exp);
            moe_sh_tmp = self.moe_scratch_arena.allocFloats(total_rows * d);
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (0..cfg.n_layers) |li| {
            const lw = &stack_w.layers[li];
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, lw.attn_norm.slice, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (use_bf16) {
                const lb = &stack_bf16.?.layers[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            } else {
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_k.slice, null, k_buf.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_v.slice, null, v_buf.slice, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
            try self.train_kernels.encodeBatchedRope(&enc, k_buf.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
            enc.memoryBarrier();
            try self.train_kernels.encodeBatchedCausalAttnFwd(&enc, q_buf.slice, k_buf.slice, v_buf.slice, ctx_buf.slice, null, num_seqs, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
            enc.memoryBarrier();
            if (use_bf16) {
                const lb = &stack_bf16.?.layers[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, lw.ffn_norm.slice, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (lw.moe) |moe_w| {
                const n_exp: usize = @intCast(self.config.moe_num_experts);
                const top_k: usize = @intCast(self.config.moe_top_k);
                const d_exp: usize = @intCast(self.config.moe_intermediate_size);
                try self.train_kernels.encodeMatmul(&enc, normed.slice, moe_w.router.slice, null, moe_logits.slice, total_rows, n_exp, d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMoeTrainRouterSoftmaxTopK(
                    &enc,
                    moe_logits.slice,
                    moe_probs.slice,
                    moe_topk_ids.slice,
                    moe_topk_weights.slice,
                    moe_topk_prob_sum.slice,
                    total_rows,
                    n_exp,
                    top_k,
                    self.config.moe_norm_topk_prob,
                );
                enc.memoryBarrier();
                try self.train_kernels.encodeMoeTrainRoutedGateUp(
                    &enc,
                    normed.slice,
                    moe_topk_ids.slice,
                    moe_w.routed_w_gate.slice,
                    moe_w.routed_w_up.slice,
                    moe_gate.slice,
                    moe_up.slice,
                    moe_hidden.slice,
                    total_rows,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();
                try self.train_kernels.encodeMoeTrainRoutedDown(
                    &enc,
                    moe_hidden.slice,
                    moe_topk_ids.slice,
                    moe_topk_weights.slice,
                    moe_w.routed_w_down.slice,
                    moe_expert_out.slice,
                    sub_out.slice,
                    total_rows,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();
                for (0..moe_w.shared_w_gate.len) |si| {
                    if (use_bf16) {
                        const bm = &(stack_bf16.?.layers[li].moe.?);
                        const ab = act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, bm.shared_w_gate[si].slice, null, moe_sh_gate.slice, total_rows, d_exp, d);
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, bm.shared_w_up[si].slice, null, moe_sh_up.slice, total_rows, d_exp, d);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, normed.slice, moe_w.shared_w_gate[si].slice, null, moe_sh_gate.slice, total_rows, d_exp, d);
                        try self.train_kernels.encodeMatmul(&enc, normed.slice, moe_w.shared_w_up[si].slice, null, moe_sh_up.slice, total_rows, d_exp, d);
                    }
                    enc.memoryBarrier();
                    try self.photon_kernels.encodeSiluMul(&enc, moe_sh_gate.slice, moe_sh_up.slice, moe_sh_hidden.slice, total_rows * d_exp);
                    enc.memoryBarrier();
                    if (use_bf16) {
                        const bm = &(stack_bf16.?.layers[li].moe.?);
                        const ab = act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, moe_sh_hidden.slice, ab, total_rows * d_exp);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, bm.shared_w_down[si].slice, null, moe_sh_tmp.slice, total_rows, d, d_exp);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, moe_sh_hidden.slice, moe_w.shared_w_down[si].slice, null, moe_sh_tmp.slice, total_rows, d, d_exp);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeResidualAddSave(&enc, sub_out.slice, moe_sh_tmp.slice, null, total_rows * d);
                    enc.memoryBarrier();
                }
            } else {
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
                }
                enc.memoryBarrier();
                try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                }
                enc.memoryBarrier();
            }
            try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
            enc.memoryBarrier();
        }
        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, stack_w.final_norm.slice, out.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_stack");
    }

    /// Runs a no-grad looped top coarse encoder (`R > 1`) with LPT Recursion-1 shared KV in `probe_arena`.
    fn batchedLoopedTopEncoderForwardNoGradGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        top_loops: u32,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        out: SharedView,
        h_buf: SharedView,
        normed: SharedView,
        inv_rms: SharedView,
        q_buf: SharedView,
        k_shared: []SharedView,
        v_shared: []SharedView,
        ctx_buf: SharedView,
        sub_out: SharedView,
        gate: SharedView,
        up: SharedView,
        ffn_hidden: SharedView,
        loop_enc_out: SharedView,
        act_bf16: ?SharedU16View,
    ) Error!void {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const elems = total_rows * d;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const use_bf16 = (self.precision == .bf16_nax and stack_bf16 != null and act_bf16 != null);

        const in_alpha = self.params.w.top_enc_loop_in_alpha.?.data[0];
        const out_alpha = self.params.w.top_enc_loop_out_alpha.?.data[0];
        const g_in = photon.ops.sigmoid(in_alpha);
        const g_out = std.math.tanh(out_alpha);

        // Loop r = 0: full stack saving per-layer rotated K_0 and V_0 into k_shared[li]/v_shared[li] -> out (h_1).
        @memcpy(h_buf.data[0..elems], input.data[0..elems]);
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..cfg.n_layers) |li| {
                const lw = &stack_w.layers[li];
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, lw.attn_norm.slice, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, k_shared[li].slice, total_rows, kv_dim, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, v_shared[li].slice, total_rows, kv_dim, d);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_k.slice, null, k_shared[li].slice, total_rows, kv_dim, d);
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_v.slice, null, v_shared[li].slice, total_rows, kv_dim, d);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                try self.train_kernels.encodeBatchedRope(&enc, k_shared[li].slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                enc.memoryBarrier();
                try self.train_kernels.encodeBatchedCausalAttnFwd(&enc, q_buf.slice, k_shared[li].slice, v_shared[li].slice, ctx_buf.slice, null, num_seqs, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, lw.ffn_norm.slice, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
                }
                enc.memoryBarrier();
                try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
                enc.memoryBarrier();
            }
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, stack_w.final_norm.slice, out.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_loop0");
        }

        // Loops r = 1 .. R - 1: LPT shared-KV passes reading k_shared[li]/v_shared[li] read-only.
        const one_minus_gin = 1.0 - g_in;
        for (1..top_loops) |_| {
            for (0..elems) |i| {
                h_buf.data[i] = one_minus_gin * input.data[i] + g_in * out.data[i];
            }
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..cfg.n_layers) |li| {
                const lw = &stack_w.layers[li];
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, lw.attn_norm.slice, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_q.slice, null, q_buf.slice, total_rows, q_dim, d);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeBatchedRope(&enc, q_buf.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                enc.memoryBarrier();
                try self.train_kernels.encodeBatchedCausalAttnFwd(&enc, q_buf.slice, k_shared[li].slice, v_shared[li].slice, ctx_buf.slice, null, num_seqs, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, ctx_buf.slice, ab, total_rows * q_dim);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, lw.ffn_norm.slice, normed.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_gate.slice, null, gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, lw.w_up.slice, null, up.slice, total_rows, cfg.d_ff, d);
                }
                enc.memoryBarrier();
                try self.photon_kernels.encodeSiluMul(&enc, gate.slice, up.slice, ffn_hidden.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeResidualAddSave(&enc, h_buf.slice, sub_out.slice, null, total_rows * d);
                enc.memoryBarrier();
            }
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, stack_w.final_norm.slice, loop_enc_out.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_loop_sharedkv");

            for (0..elems) |i| {
                out.data[i] = out.data[i] + g_out * (loop_enc_out.data[i] - out.data[i]);
            }
        }
    }

    fn runChunkerNoGradGpu(
        self: *MetalDistillEngine,
        chunker: MetalChunkerViews,
        chunker_proj_bf16: ?SharedU16View,
        packed_in: SharedView,
        aux_buf: SharedView,
        inv_rms_buf: SharedView,
        out: SharedView,
        total_chunks: usize,
        flat_in: usize,
        d_model: usize,
        norm_eps: f32,
        act_bf16: ?SharedU16View,
    ) Error!void {
        const use_bf16 = (self.precision == .bf16_nax and chunker_proj_bf16 != null and act_bf16 != null);
        switch (chunker) {
            .concat => {
                @memcpy(out.data[0 .. total_chunks * d_model], packed_in.data[0 .. total_chunks * flat_in]);
            },
            .rmsnorm_linear => |cw| {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, packed_in.slice, cw.norm_weight.slice, aux_buf.slice, inv_rms_buf.slice, total_chunks, flat_in, norm_eps);
                enc.memoryBarrier();
                if (use_bf16) {
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, aux_buf.slice, ab, total_chunks * flat_in);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, chunker_proj_bf16.?.slice, cw.proj_bias.slice, out.slice, total_chunks, d_model, flat_in);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, aux_buf.slice, cw.proj_weight.slice, cw.proj_bias.slice, out.slice, total_chunks, d_model, flat_in);
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_chunker");
            },
            .pos_linear => |cw| {
                for (0..total_chunks) |g| {
                    const base = g * flat_in;
                    for (0..flat_in) |k| aux_buf.data[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                }
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, aux_buf.slice, ab, total_chunks * flat_in);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, chunker_proj_bf16.?.slice, cw.proj_bias.slice, out.slice, total_chunks, d_model, flat_in);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, aux_buf.slice, cw.proj_weight.slice, cw.proj_bias.slice, out.slice, total_chunks, d_model, flat_in);
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_chunker");
            },
            .linear => |cw| {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, packed_in.slice, ab, total_chunks * flat_in);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, chunker_proj_bf16.?.slice, cw.proj_bias.slice, out.slice, total_chunks, d_model, flat_in);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, packed_in.slice, cw.proj_weight.slice, cw.proj_bias.slice, out.slice, total_chunks, d_model, flat_in);
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_chunker");
            },
        }
    }

    fn allocLayerCaches(self: *MetalDistillEngine, n_layers: usize) std.mem.Allocator.Error![]BatchedLayerCache {
        const start = self.layer_cache_pool.items.len;
        try self.layer_cache_pool.resize(self.allocator, start + n_layers);
        return self.layer_cache_pool.items[start .. start + n_layers];
    }

    /// Runs an ENTIRE PHOTON Transformer stack forward (all layers + final norm) in ONE CommandBuffer on GPU!
    fn batchedStackForwardGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        out: SharedView,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
        save_probs: bool,
    ) Error!BatchedStackCache {
        return self.batchedStackForwardGpuWithSwa(cfg, stack_w, stack_bf16, input, num_seqs, seq_len, pos_offset, null, out, sub_out, act_bf16, save_probs);
    }

    fn batchedStackForwardGpuWithSwa(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        swa_shape: ?SwaAttnShape,
        out: SharedView,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
        save_probs: bool,
    ) Error!BatchedStackCache {
        return self.batchedStackForwardGpuInternal(cfg, stack_w, stack_bf16, input, num_seqs, seq_len, pos_offset, swa_shape, null, null, null, out, sub_out, act_bf16, save_probs);
    }

    fn batchedStackForwardGpuInternal(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        swa_shape: ?SwaAttnShape,
        swa_recall_meta: ?SwaRecallMeta,
        recall_rope_shape: ?RecallRopeShape,
        shared_kv_source: ?*const BatchedStackCache,
        out: SharedView,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
        save_probs: bool,
    ) Error!BatchedStackCache {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const probs_per_head = if (swa_shape) |sw| sw.probsPerHead() else seq_len * (seq_len + 1) / 2;

        const layers = try self.allocLayerCaches(cfg.n_layers);
        const empty_act = SharedView{ .slice = BufferSlice.at(self.act_arena.buf.?, 0), .data = &.{} };
        for (layers, 0..) |*lc, li| {
            const is_moe_layer = (stack_w.layers[li].moe != null);
            var moe_cache: ?BatchedMoeLayerCache = null;
            if (is_moe_layer) {
                const n_exp: usize = @intCast(self.config.moe_num_experts);
                const top_k: usize = @intCast(self.config.moe_top_k);
                const n_sh: usize = @intCast(self.config.moe_num_shared_experts);
                const d_exp: usize = @intCast(self.config.moe_intermediate_size);
                var mc = BatchedMoeLayerCache{
                    .logits = self.act_arena.allocFloats(total_rows * n_exp),
                    .probs = self.act_arena.allocFloats(total_rows * n_exp),
                    .topk_ids = self.act_arena.allocU32s(total_rows * top_k),
                    .topk_weights = self.act_arena.allocFloats(total_rows * top_k),
                    .topk_prob_sum = self.act_arena.allocFloats(total_rows),
                    .expert_frac = self.act_arena.allocFloats(n_exp),
                    .expert_offsets = self.act_arena.allocU32s(n_exp + 1),
                    .bucket_slots = self.act_arena.allocU32s(total_rows * top_k),
                    .stats_out = self.act_arena.allocFloats(2),
                    .gate = self.act_arena.allocFloats(total_rows * top_k * d_exp),
                    .up = self.act_arena.allocFloats(total_rows * top_k * d_exp),
                    .hidden = self.act_arena.allocFloats(total_rows * top_k * d_exp),
                    .expert_out = self.act_arena.allocFloats(total_rows * top_k * d),
                    .num_shared = n_sh,
                    .shared_tmp = undefined,
                };
                for (0..n_sh) |si| {
                    mc.shared_gate[si] = self.act_arena.allocFloats(total_rows * d_exp);
                    mc.shared_up[si] = self.act_arena.allocFloats(total_rows * d_exp);
                    mc.shared_hidden[si] = self.act_arena.allocFloats(total_rows * d_exp);
                }
                mc.shared_tmp = self.act_arena.allocFloats(total_rows * d);
                moe_cache = mc;
            }
            lc.* = .{
                .h_in = self.act_arena.allocFloats(total_rows * d),
                .attn_inv_rms = self.act_arena.allocFloats(total_rows),
                .attn_normed = self.act_arena.allocFloats(total_rows * d),
                .q_rot = self.act_arena.allocFloats(total_rows * q_dim),
                .k_rot = if (shared_kv_source) |src| src.layers[li].k_rot else self.act_arena.allocFloats(total_rows * kv_dim),
                .v_buf = if (shared_kv_source) |src| src.layers[li].v_buf else self.act_arena.allocFloats(total_rows * kv_dim),
                .attn_probs = self.act_arena.allocFloats(if (save_probs) num_seqs * cfg.n_heads * probs_per_head else 1),
                .ctx_buf = self.act_arena.allocFloats(total_rows * q_dim),
                .h_mid = self.act_arena.allocFloats(total_rows * d),
                .ffn_inv_rms = self.act_arena.allocFloats(total_rows),
                .ffn_normed = self.act_arena.allocFloats(total_rows * d),
                .gate = if (is_moe_layer) empty_act else self.act_arena.allocFloats(total_rows * cfg.d_ff),
                .up = if (is_moe_layer) empty_act else self.act_arena.allocFloats(total_rows * cfg.d_ff),
                .ffn_hidden = if (is_moe_layer) empty_act else self.act_arena.allocFloats(total_rows * cfg.d_ff),
                .moe = moe_cache,
            };
        }
        const h_final_in = self.act_arena.allocFloats(total_rows * d);
        const final_inv_rms = self.act_arena.allocFloats(total_rows);

        @memcpy(h_final_in.data, input.data);
        @memcpy(layers[0].h_in.data, input.data);

        const use_bf16 = (self.precision == .bf16_nax and stack_bf16 != null and act_bf16 != null);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (0..cfg.n_layers) |li| {
            const lw = &stack_w.layers[li];
            const lc = &layers[li];

            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, lw.attn_norm.slice, lc.attn_normed.slice, lc.attn_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (use_bf16) {
                const lb = &stack_bf16.?.layers[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, lc.attn_normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_q.slice, null, lc.q_rot.slice, total_rows, q_dim, d);
                if (shared_kv_source == null) {
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_k.slice, null, lc.k_rot.slice, total_rows, kv_dim, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_v.slice, null, lc.v_buf.slice, total_rows, kv_dim, d);
                }
            } else {
                try self.train_kernels.encodeMatmul(&enc, lc.attn_normed.slice, lw.w_q.slice, null, lc.q_rot.slice, total_rows, q_dim, d);
                if (shared_kv_source == null) {
                    try self.train_kernels.encodeMatmul(&enc, lc.attn_normed.slice, lw.w_k.slice, null, lc.k_rot.slice, total_rows, kv_dim, d);
                    try self.train_kernels.encodeMatmul(&enc, lc.attn_normed.slice, lw.w_v.slice, null, lc.v_buf.slice, total_rows, kv_dim, d);
                }
            }
            enc.memoryBarrier();
            if (swa_shape) |sw| {
                try self.train_kernels.encodeBatchedSwaRope(&enc, lc.q_rot.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_heads, cfg.head_dim, cfg.rope_theta, true);
                if (shared_kv_source == null) {
                    try self.train_kernels.encodeBatchedSwaRope(&enc, lc.k_rot.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, true);
                }
                enc.memoryBarrier();
                if (swa_recall_meta) |rm| {
                    try self.train_kernels.encodeBatchedSwaRecallAttnFwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        rm.recall_cache.layers[li].k_rot.slice,
                        rm.recall_cache.layers[li].v_buf.slice,
                        rm.meta_sel_counts.slice,
                        rm.meta_sel_blocks.slice,
                        lc.ctx_buf.slice,
                        if (save_probs) lc.attn_probs.slice else null,
                        num_seqs,
                        sw.num_chunks,
                        sw.prefix_len,
                        sw.chunk_size,
                        sw.num_tokens,
                        sw.swa_window,
                        rm.meta_stride,
                        rm.num_metas,
                        rm.max_k,
                        rm.max_elig_blocks,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                } else {
                    try self.train_kernels.encodeBatchedSwaPrefixAttnFwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        lc.ctx_buf.slice,
                        if (save_probs) lc.attn_probs.slice else null,
                        num_seqs,
                        sw.num_chunks,
                        sw.prefix_len,
                        sw.chunk_size,
                        sw.num_tokens,
                        sw.swa_window,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                }
            } else {
                if (recall_rope_shape) |rr| {
                    try self.train_kernels.encodeBatchedRecallBlockRope(&enc, lc.q_rot.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.rope_base, cfg.n_heads, cfg.head_dim, cfg.rope_theta, true);
                    if (shared_kv_source == null) {
                        try self.train_kernels.encodeBatchedRecallBlockRope(&enc, lc.k_rot.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.rope_base, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, true);
                    }
                } else {
                    try self.train_kernels.encodeBatchedRope(&enc, lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                    if (shared_kv_source == null) {
                        try self.train_kernels.encodeBatchedRope(&enc, lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                    }
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeBatchedCausalAttnFwd(
                    &enc,
                    lc.q_rot.slice,
                    lc.k_rot.slice,
                    lc.v_buf.slice,
                    lc.ctx_buf.slice,
                    if (save_probs) lc.attn_probs.slice else null,
                    num_seqs,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            }
            enc.memoryBarrier();
            if (use_bf16) {
                const lb = &stack_bf16.?.layers[li];
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(&enc, lc.ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, lc.h_mid.slice, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, lw.ffn_norm.slice, lc.ffn_normed.slice, lc.ffn_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            if (lw.moe) |moe_w| {
                const mc = &(lc.moe.?);
                const n_exp: usize = @intCast(self.config.moe_num_experts);
                const top_k: usize = @intCast(self.config.moe_top_k);
                const d_exp: usize = @intCast(self.config.moe_intermediate_size);

                try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, moe_w.router.slice, null, mc.logits.slice, total_rows, n_exp, d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMoeTrainRouterSoftmaxTopK(
                    &enc,
                    mc.logits.slice,
                    mc.probs.slice,
                    mc.topk_ids.slice,
                    mc.topk_weights.slice,
                    mc.topk_prob_sum.slice,
                    total_rows,
                    n_exp,
                    top_k,
                    self.config.moe_norm_topk_prob,
                );
                enc.memoryBarrier();
                try self.train_kernels.encodeMoeTrainRouterStatsBuckets(
                    &enc,
                    mc.probs.slice,
                    mc.topk_ids.slice,
                    mc.expert_frac.slice,
                    mc.expert_offsets.slice,
                    mc.bucket_slots.slice,
                    mc.stats_out.slice,
                    total_rows,
                    n_exp,
                    top_k,
                );
                try self.train_kernels.encodeMoeTrainRoutedGateUp(
                    &enc,
                    lc.ffn_normed.slice,
                    mc.topk_ids.slice,
                    moe_w.routed_w_gate.slice,
                    moe_w.routed_w_up.slice,
                    mc.gate.slice,
                    mc.up.slice,
                    mc.hidden.slice,
                    total_rows,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();
                try self.train_kernels.encodeMoeTrainRoutedDown(
                    &enc,
                    mc.hidden.slice,
                    mc.topk_ids.slice,
                    mc.topk_weights.slice,
                    moe_w.routed_w_down.slice,
                    mc.expert_out.slice,
                    sub_out.slice,
                    total_rows,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                enc.memoryBarrier();

                for (0..mc.num_shared) |si| {
                    if (use_bf16) {
                        const bm = &(stack_bf16.?.layers[li].moe.?);
                        const ab = act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ffn_normed.slice, ab, total_rows * d);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, bm.shared_w_gate[si].slice, null, mc.shared_gate[si].slice, total_rows, d_exp, d);
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, bm.shared_w_up[si].slice, null, mc.shared_up[si].slice, total_rows, d_exp, d);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, moe_w.shared_w_gate[si].slice, null, mc.shared_gate[si].slice, total_rows, d_exp, d);
                        try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, moe_w.shared_w_up[si].slice, null, mc.shared_up[si].slice, total_rows, d_exp, d);
                    }
                    enc.memoryBarrier();
                    try self.photon_kernels.encodeSiluMul(&enc, mc.shared_gate[si].slice, mc.shared_up[si].slice, mc.shared_hidden[si].slice, total_rows * d_exp);
                    enc.memoryBarrier();
                    if (use_bf16) {
                        const bm = &(stack_bf16.?.layers[li].moe.?);
                        const ab = act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, mc.shared_hidden[si].slice, ab, total_rows * d_exp);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, bm.shared_w_down[si].slice, null, mc.shared_tmp.slice, total_rows, d, d_exp);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, mc.shared_hidden[si].slice, moe_w.shared_w_down[si].slice, null, mc.shared_tmp.slice, total_rows, d, d_exp);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeResidualAddSave(&enc, sub_out.slice, mc.shared_tmp.slice, null, total_rows * d);
                    enc.memoryBarrier();
                }
            } else {
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ffn_normed.slice, ab, total_rows * d);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_gate.slice, null, lc.gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_up.slice, null, lc.up.slice, total_rows, cfg.d_ff, d);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, lw.w_gate.slice, null, lc.gate.slice, total_rows, cfg.d_ff, d);
                    try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, lw.w_up.slice, null, lc.up.slice, total_rows, cfg.d_ff, d);
                }
                enc.memoryBarrier();
                try self.photon_kernels.encodeSiluMul(&enc, lc.gate.slice, lc.up.slice, lc.ffn_hidden.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ab = act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ffn_hidden.slice, ab, total_rows * cfg.d_ff);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                } else {
                    try self.train_kernels.encodeMatmul(&enc, lc.ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                }
                enc.memoryBarrier();
            }

            if (li + 1 < cfg.n_layers) {
                try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, layers[li + 1].h_in.slice, total_rows * d);
                enc.memoryBarrier();
            } else {
                try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, null, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, stack_w.final_norm.slice, out.slice, final_inv_rms.slice, total_rows, d, cfg.norm_eps);
            }
        }

        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_stack");

        return .{
            .num_seqs = num_seqs,
            .seq_len = seq_len,
            .pos_offset = pos_offset,
            .swa_shape = swa_shape,
            .recall_rope_shape = recall_rope_shape,
            .layers = layers,
            .h_final_in = h_final_in,
            .final_inv_rms = final_inv_rms,
        };
    }

    /// Runs an ENTIRE PHOTON Transformer stack backward in ONE CommandBuffer on GPU,
    /// strictly skipping ALL weight-gradient kernels for frozen layers (`(layer_mask & (1 << li)) == 0`)!
    fn batchedStackBackwardGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_g: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        layer_mask: u64,
        final_norm_trainable: bool,
        cache: *const BatchedStackCache,
        d_out: SharedView,
        d_input_accum: SharedView,
        dh: SharedView,
        d_ffn_hidden: SharedView,
        d_gate: SharedView,
        d_up: SharedView,
        d_normed: SharedView,
        d_ctx: SharedView,
        dot_pd_scratch: SharedView,
        dq: SharedView,
        dk: SharedView,
        dv: SharedView,
        bf16_a: ?SharedU16View,
        bf16_b: ?SharedU16View,
        bf16_c: ?SharedU16View,
        bf16_x: ?SharedU16View,
    ) Error!void {
        return self.batchedStackBackwardGpuInternal(
            cfg,
            stack_w,
            stack_g,
            stack_bf16,
            layer_mask,
            final_norm_trainable,
            cache,
            false,
            null,
            null,
            null,
            null,
            null,
            null,
            null,
            d_out,
            d_input_accum,
            dh,
            d_ffn_hidden,
            d_gate,
            d_up,
            d_normed,
            d_ctx,
            dot_pd_scratch,
            dq,
            dk,
            dv,
            bf16_a,
            bf16_b,
            bf16_c,
            bf16_x,
        );
    }

    fn batchedStackBackwardGpuInternal(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_g: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        layer_mask: u64,
        final_norm_trainable: bool,
        cache: *const BatchedStackCache,
        is_shared_kv_loop: bool,
        dk_shared_accum_out: ?[]const SharedView,
        dv_shared_accum_out: ?[]const SharedView,
        extra_dk_in: ?[]const SharedView,
        extra_dv_in: ?[]const SharedView,
        swa_recall_meta: ?SwaRecallMeta,
        d_recall_k_out: ?[]const SharedView,
        d_recall_v_out: ?[]const SharedView,
        d_out: SharedView,
        d_input_accum: SharedView,
        dh: SharedView,
        d_ffn_hidden: SharedView,
        d_gate: SharedView,
        d_up: SharedView,
        d_normed: SharedView,
        d_ctx: SharedView,
        dot_pd_scratch: SharedView,
        dq: SharedView,
        dk: SharedView,
        dv: SharedView,
        bf16_a: ?SharedU16View,
        bf16_b: ?SharedU16View,
        bf16_c: ?SharedU16View,
        bf16_x: ?SharedU16View,
    ) Error!void {
        const num_seqs = cache.num_seqs;
        const seq_len = cache.seq_len;
        const total_rows = num_seqs * seq_len;
        if (total_rows == 0) return;

        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const use_bf16 = (self.precision == .bf16_nax and stack_bf16 != null and bf16_a != null and bf16_b != null and bf16_c != null and bf16_x != null);
        const has_moe_stack = (cfg.n_layers > 0 and stack_w.layers[0].moe != null);
        var moe_d_logits: SharedView = undefined;
        var moe_d_expert_out: SharedView = undefined;
        var moe_d_hidden: SharedView = undefined;
        var moe_d_gate: SharedView = undefined;
        var moe_d_up: SharedView = undefined;
        var moe_d_sh_hidden: SharedView = undefined;
        var moe_d_sh_gate: SharedView = undefined;
        var moe_d_sh_up: SharedView = undefined;
        if (has_moe_stack) {
            const n_exp: usize = @intCast(self.config.moe_num_experts);
            const top_k: usize = @intCast(self.config.moe_top_k);
            const d_exp: usize = @intCast(self.config.moe_intermediate_size);
            var m_bytes: usize = 0;
            SharedArena.sizeFloats(&m_bytes, total_rows * n_exp); // d_logits
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d); // d_expert_out
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d_exp); // d_hidden
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d_exp); // d_gate
            SharedArena.sizeFloats(&m_bytes, total_rows * top_k * d_exp); // d_up
            SharedArena.sizeFloats(&m_bytes, total_rows * d_exp); // d_sh_hidden
            SharedArena.sizeFloats(&m_bytes, total_rows * d_exp); // d_sh_gate
            SharedArena.sizeFloats(&m_bytes, total_rows * d_exp); // d_sh_up
            try self.moe_scratch_arena.ensureCapacity(self.device, m_bytes + 4096);
            self.moe_scratch_arena.reset();
            moe_d_logits = self.moe_scratch_arena.allocFloats(total_rows * n_exp);
            moe_d_expert_out = self.moe_scratch_arena.allocFloats(total_rows * top_k * d);
            moe_d_hidden = self.moe_scratch_arena.allocFloats(total_rows * top_k * d_exp);
            moe_d_gate = self.moe_scratch_arena.allocFloats(total_rows * top_k * d_exp);
            moe_d_up = self.moe_scratch_arena.allocFloats(total_rows * top_k * d_exp);
            moe_d_sh_hidden = self.moe_scratch_arena.allocFloats(total_rows * d_exp);
            moe_d_sh_gate = self.moe_scratch_arena.allocFloats(total_rows * d_exp);
            moe_d_sh_up = self.moe_scratch_arena.allocFloats(total_rows * d_exp);
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        // Final RMSNorm backward
        try self.train_kernels.encodeRmsNormBwdOptionalWeight(
            &enc,
            cache.h_final_in.slice,
            stack_w.final_norm.slice,
            cache.final_inv_rms.slice,
            d_out.slice,
            dh.slice,
            if (final_norm_trainable) stack_g.final_norm.slice else null,
            total_rows,
            d,
            false,
            true,
        );
        enc.memoryBarrier();

        var li: usize = cfg.n_layers;
        while (li > 0) {
            li -= 1;
            const lw = &stack_w.layers[li];
            const lg = &stack_g.layers[li];
            const lc = &cache.layers[li];
            const trainable = (li < 64) and ((layer_mask & (@as(u64, 1) << @intCast(li))) != 0);

            // FFN backward: MoE or dense W_down -> SwiGLU -> W_gate + W_up -> ffn_norm
            if (lw.moe) |moe_w| {
                const moe_g = lg.moe.?;
                const mc = &(lc.moe.?);
                const n_exp: usize = @intCast(self.config.moe_num_experts);
                const top_k: usize = @intCast(self.config.moe_top_k);
                const d_exp: usize = @intCast(self.config.moe_intermediate_size);
                const lb_grad_scale: f32 = if (self.active_moe_alpha_lb > 0.0 and total_rows > 0)
                    (self.active_moe_alpha_lb / @as(f32, @floatFromInt(cfg.n_layers))) *
                        (@as(f32, @floatFromInt(n_exp)) / @as(f32, @floatFromInt(total_rows)))
                else
                    0.0;

                // 1. Router backward -> d_expert_out & d_logits
                try self.train_kernels.encodeMoeTrainRouterBwd(
                    &enc,
                    dh.slice,
                    mc.expert_out.slice,
                    mc.probs.slice,
                    mc.topk_ids.slice,
                    mc.topk_weights.slice,
                    mc.topk_prob_sum.slice,
                    mc.expert_frac.slice,
                    moe_d_expert_out.slice,
                    moe_d_logits.slice,
                    total_rows,
                    d,
                    n_exp,
                    top_k,
                    self.config.moe_norm_topk_prob,
                    lb_grad_scale,
                );
                enc.memoryBarrier();

                // 2. Router dX (overwrites d_normed) + dW_router + routed W_down dX & dW
                try self.train_kernels.encodeMatmulGradX(&enc, moe_d_logits.slice, moe_w.router.slice, d_normed.slice, total_rows, n_exp, d, false);
                if (trainable) {
                    try self.train_kernels.encodeMatmulGradW(&enc, moe_d_logits.slice, lc.ffn_normed.slice, moe_g.router.slice, total_rows, n_exp, d, true);
                }
                try self.train_kernels.encodeMoeTrainRoutedDownDx(
                    &enc,
                    moe_d_expert_out.slice,
                    mc.topk_ids.slice,
                    moe_w.routed_w_down.slice,
                    moe_d_hidden.slice,
                    total_rows,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                if (trainable) {
                    try self.train_kernels.encodeMoeTrainRoutedDownDw(
                        &enc,
                        moe_d_expert_out.slice,
                        mc.hidden.slice,
                        mc.expert_offsets.slice,
                        mc.bucket_slots.slice,
                        moe_g.routed_w_down.slice,
                        total_rows,
                        d,
                        d_exp,
                        n_exp,
                        top_k,
                    );
                }
                enc.memoryBarrier();

                // 3. Routed SwiGLU backward
                try self.train_kernels.encodeSiluMulBwd(&enc, mc.gate.slice, mc.up.slice, moe_d_hidden.slice, moe_d_gate.slice, moe_d_up.slice, total_rows * top_k * d_exp);
                enc.memoryBarrier();

                // 4. Routed W_gate & W_up dX (accumulates into d_normed) + dW
                try self.train_kernels.encodeMoeTrainRoutedGateUpDx(
                    &enc,
                    moe_d_gate.slice,
                    moe_d_up.slice,
                    mc.topk_ids.slice,
                    moe_w.routed_w_gate.slice,
                    moe_w.routed_w_up.slice,
                    d_normed.slice,
                    total_rows,
                    d,
                    d_exp,
                    n_exp,
                    top_k,
                );
                if (trainable) {
                    try self.train_kernels.encodeMoeTrainRoutedGateUpDw(
                        &enc,
                        moe_d_gate.slice,
                        moe_d_up.slice,
                        lc.ffn_normed.slice,
                        mc.expert_offsets.slice,
                        mc.bucket_slots.slice,
                        moe_g.routed_w_gate.slice,
                        moe_g.routed_w_up.slice,
                        total_rows,
                        d,
                        d_exp,
                        n_exp,
                        top_k,
                    );
                }
                enc.memoryBarrier();

                // 5. Shared experts backward (accumulating into d_normed)
                for (0..mc.num_shared) |si| {
                    if (use_bf16) {
                        const bm = &(stack_bf16.?.layers[li].moe.?);
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, dh.slice, ba, total_rows * d);
                        if (trainable) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, mc.shared_hidden[si].slice, bx, total_rows * d_exp);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, bm.shared_w_down[si].slice, moe_d_sh_hidden.slice, total_rows, d, d_exp, false);
                        if (trainable) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, moe_g.shared_w_down[si].slice, total_rows, d, d_exp, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, moe_w.shared_w_down[si].slice, moe_d_sh_hidden.slice, total_rows, d, d_exp, false);
                        if (trainable) {
                            try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, mc.shared_hidden[si].slice, moe_g.shared_w_down[si].slice, total_rows, d, d_exp, true);
                        }
                    }
                    enc.memoryBarrier();

                    try self.train_kernels.encodeSiluMulBwd(&enc, mc.shared_gate[si].slice, mc.shared_up[si].slice, moe_d_sh_hidden.slice, moe_d_sh_gate.slice, moe_d_sh_up.slice, total_rows * d_exp);
                    enc.memoryBarrier();

                    if (use_bf16) {
                        const bm = &(stack_bf16.?.layers[li].moe.?);
                        const ba = bf16_a.?.slice;
                        const bb = bf16_b.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, moe_d_sh_gate.slice, ba, total_rows * d_exp);
                        try self.train_kernels.encodeCastF32ToBf16(&enc, moe_d_sh_up.slice, bb, total_rows * d_exp);
                        if (trainable) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ffn_normed.slice, bx, total_rows * d);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, bm.shared_w_gate[si].slice, d_normed.slice, total_rows, d_exp, d, true);
                        if (trainable) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, moe_g.shared_w_gate[si].slice, total_rows, d_exp, d, true);
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bb, bx, moe_g.shared_w_up[si].slice, total_rows, d_exp, d, true);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bb, bm.shared_w_up[si].slice, d_normed.slice, total_rows, d_exp, d, true);
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, moe_d_sh_gate.slice, moe_w.shared_w_gate[si].slice, d_normed.slice, total_rows, d_exp, d, true);
                        if (trainable) {
                            try self.train_kernels.encodeMatmulGradW(&enc, moe_d_sh_gate.slice, lc.ffn_normed.slice, moe_g.shared_w_gate[si].slice, total_rows, d_exp, d, true);
                            try self.train_kernels.encodeMatmulGradW(&enc, moe_d_sh_up.slice, lc.ffn_normed.slice, moe_g.shared_w_up[si].slice, total_rows, d_exp, d, true);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradX(&enc, moe_d_sh_up.slice, moe_w.shared_w_up[si].slice, d_normed.slice, total_rows, d_exp, d, true);
                    }
                    enc.memoryBarrier();
                }
            } else {
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ba = bf16_a.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, dh.slice, ba, total_rows * d);
                    if (trainable) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ffn_hidden.slice, bx, total_rows * cfg.d_ff);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, lb.w_down.slice, d_ffn_hidden.slice, total_rows, d, cfg.d_ff, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, lg.w_down.slice, total_rows, d, cfg.d_ff, true);
                    }
                } else {
                    try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, lw.w_down.slice, d_ffn_hidden.slice, total_rows, d, cfg.d_ff, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, lc.ffn_hidden.slice, lg.w_down.slice, total_rows, d, cfg.d_ff, true);
                    }
                }
                enc.memoryBarrier();

                try self.train_kernels.encodeSiluMulBwd(&enc, lc.gate.slice, lc.up.slice, d_ffn_hidden.slice, d_gate.slice, d_up.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();

                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ba = bf16_a.?.slice;
                    const bb = bf16_b.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, d_gate.slice, ba, total_rows * cfg.d_ff);
                    try self.train_kernels.encodeCastF32ToBf16(&enc, d_up.slice, bb, total_rows * cfg.d_ff);
                    if (trainable) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ffn_normed.slice, bx, total_rows * d);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, lb.w_gate.slice, d_normed.slice, total_rows, cfg.d_ff, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, lg.w_gate.slice, total_rows, cfg.d_ff, d, true);
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bb, bx, lg.w_up.slice, total_rows, cfg.d_ff, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bb, lb.w_up.slice, d_normed.slice, total_rows, cfg.d_ff, d, true);
                } else {
                    try self.train_kernels.encodeMatmulGradX(&enc, d_gate.slice, lw.w_gate.slice, d_normed.slice, total_rows, cfg.d_ff, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradW(&enc, d_gate.slice, lc.ffn_normed.slice, lg.w_gate.slice, total_rows, cfg.d_ff, d, true);
                        try self.train_kernels.encodeMatmulGradW(&enc, d_up.slice, lc.ffn_normed.slice, lg.w_up.slice, total_rows, cfg.d_ff, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradX(&enc, d_up.slice, lw.w_up.slice, d_normed.slice, total_rows, cfg.d_ff, d, true);
                }
                enc.memoryBarrier();
            }

            try self.train_kernels.encodeRmsNormBwdOptionalWeight(
                &enc,
                lc.h_mid.slice,
                lw.ffn_norm.slice,
                lc.ffn_inv_rms.slice,
                d_normed.slice,
                dh.slice,
                if (trainable) lg.ffn_norm.slice else null,
                total_rows,
                d,
                true,
                true,
            );
            enc.memoryBarrier();

            // Attention sublayer backward: W_o -> GPU Causal Attn Bwd -> RoPE Bwd -> W_q/k/v -> attn_norm
            if (use_bf16) {
                const lb = &stack_bf16.?.layers[li];
                const ba = bf16_a.?.slice;
                const bx = bf16_x.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, dh.slice, ba, total_rows * d);
                if (trainable) {
                    try self.train_kernels.encodeCastF32ToBf16(&enc, lc.ctx_buf.slice, bx, total_rows * q_dim);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, lb.w_o.slice, d_ctx.slice, total_rows, d, q_dim, false);
                if (trainable) {
                    try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, lg.w_o.slice, total_rows, d, q_dim, true);
                }
            } else {
                try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, lw.w_o.slice, d_ctx.slice, total_rows, d, q_dim, false);
                if (trainable) {
                    try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, lc.ctx_buf.slice, lg.w_o.slice, total_rows, d, q_dim, true);
                }
            }
            enc.memoryBarrier();

            if (cache.swa_shape) |sw| {
                if (swa_recall_meta) |rm| {
                    try self.train_kernels.encodeBatchedSwaRecallAttnBwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        rm.recall_cache.layers[li].k_rot.slice,
                        rm.recall_cache.layers[li].v_buf.slice,
                        rm.meta_sel_counts.slice,
                        rm.meta_sel_blocks.slice,
                        lc.attn_probs.slice,
                        lc.ctx_buf.slice,
                        d_ctx.slice,
                        dot_pd_scratch.slice,
                        dq.slice,
                        dk.slice,
                        dv.slice,
                        d_recall_k_out.?[li].slice,
                        d_recall_v_out.?[li].slice,
                        num_seqs,
                        sw.num_chunks,
                        sw.prefix_len,
                        sw.chunk_size,
                        sw.num_tokens,
                        sw.swa_window,
                        rm.meta_stride,
                        rm.num_metas,
                        rm.max_k,
                        rm.max_elig_blocks,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                } else {
                    try self.train_kernels.encodeBatchedSwaPrefixAttnBwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        lc.attn_probs.slice,
                        lc.ctx_buf.slice,
                        d_ctx.slice,
                        dot_pd_scratch.slice,
                        dq.slice,
                        dk.slice,
                        dv.slice,
                        num_seqs,
                        sw.num_chunks,
                        sw.prefix_len,
                        sw.chunk_size,
                        sw.num_tokens,
                        sw.swa_window,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                }
                enc.memoryBarrier();

                try self.train_kernels.encodeBatchedSwaRope(&enc, dq.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_heads, cfg.head_dim, cfg.rope_theta, false);
                try self.train_kernels.encodeBatchedSwaRope(&enc, dk.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, false);
            } else {
                try self.train_kernels.encodeBatchedCausalAttnBwd(
                    &enc,
                    lc.q_rot.slice,
                    lc.k_rot.slice,
                    lc.v_buf.slice,
                    lc.attn_probs.slice,
                    lc.ctx_buf.slice,
                    d_ctx.slice,
                    dot_pd_scratch.slice,
                    dq.slice,
                    dk.slice,
                    dv.slice,
                    num_seqs,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
                enc.memoryBarrier();

                if (is_shared_kv_loop) {
                    try self.train_kernels.encodeBatchedRope(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                    try self.train_kernels.encodeResidualAddSave(&enc, dk_shared_accum_out.?[li].slice, dk.slice, null, total_rows * kv_dim);
                    try self.train_kernels.encodeResidualAddSave(&enc, dv_shared_accum_out.?[li].slice, dv.slice, null, total_rows * kv_dim);
                } else {
                    if (extra_dk_in) |edk| {
                        try self.train_kernels.encodeResidualAddSave(&enc, dk.slice, edk[li].slice, null, total_rows * kv_dim);
                        try self.train_kernels.encodeResidualAddSave(&enc, dv.slice, extra_dv_in.?[li].slice, null, total_rows * kv_dim);
                        enc.memoryBarrier();
                    }
                    if (cache.recall_rope_shape) |rr| {
                        try self.train_kernels.encodeBatchedRecallBlockRope(&enc, dq.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.rope_base, cfg.n_heads, cfg.head_dim, cfg.rope_theta, false);
                        try self.train_kernels.encodeBatchedRecallBlockRope(&enc, dk.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.rope_base, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, false);
                    } else {
                        try self.train_kernels.encodeBatchedRope(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                        try self.train_kernels.encodeBatchedRope(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                    }
                }
            }
            enc.memoryBarrier();

            if (is_shared_kv_loop) {
                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ba = bf16_a.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, dq.slice, ba, total_rows * q_dim);
                    if (trainable) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, lc.attn_normed.slice, bx, total_rows * d);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, lb.w_q.slice, d_normed.slice, total_rows, q_dim, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, lg.w_q.slice, total_rows, q_dim, d, true);
                    }
                } else {
                    try self.train_kernels.encodeMatmulGradX(&enc, dq.slice, lw.w_q.slice, d_normed.slice, total_rows, q_dim, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradW(&enc, dq.slice, lc.attn_normed.slice, lg.w_q.slice, total_rows, q_dim, d, true);
                    }
                }
            } else if (use_bf16) {
                const lb = &stack_bf16.?.layers[li];
                const ba = bf16_a.?.slice;
                const bb = bf16_b.?.slice;
                const bc = bf16_c.?.slice;
                const bx = bf16_x.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, dq.slice, ba, total_rows * q_dim);
                try self.train_kernels.encodeCastF32ToBf16(&enc, dk.slice, bb, total_rows * kv_dim);
                try self.train_kernels.encodeCastF32ToBf16(&enc, dv.slice, bc, total_rows * kv_dim);
                if (trainable) {
                    try self.train_kernels.encodeCastF32ToBf16(&enc, lc.attn_normed.slice, bx, total_rows * d);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, lb.w_q.slice, d_normed.slice, total_rows, q_dim, d, false);
                if (trainable) {
                    try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, lg.w_q.slice, total_rows, q_dim, d, true);
                    try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bb, bx, lg.w_k.slice, total_rows, kv_dim, d, true);
                    try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bc, bx, lg.w_v.slice, total_rows, kv_dim, d, true);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bb, lb.w_k.slice, d_normed.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bc, lb.w_v.slice, d_normed.slice, total_rows, kv_dim, d, true);
            } else {
                try self.train_kernels.encodeMatmulGradX(&enc, dq.slice, lw.w_q.slice, d_normed.slice, total_rows, q_dim, d, false);
                if (trainable) {
                    try self.train_kernels.encodeMatmulGradW(&enc, dq.slice, lc.attn_normed.slice, lg.w_q.slice, total_rows, q_dim, d, true);
                    try self.train_kernels.encodeMatmulGradW(&enc, dk.slice, lc.attn_normed.slice, lg.w_k.slice, total_rows, kv_dim, d, true);
                    try self.train_kernels.encodeMatmulGradW(&enc, dv.slice, lc.attn_normed.slice, lg.w_v.slice, total_rows, kv_dim, d, true);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradX(&enc, dk.slice, lw.w_k.slice, d_normed.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradX(&enc, dv.slice, lw.w_v.slice, d_normed.slice, total_rows, kv_dim, d, true);
            }
            enc.memoryBarrier();

            try self.train_kernels.encodeRmsNormBwdOptionalWeight(
                &enc,
                lc.h_in.slice,
                lw.attn_norm.slice,
                lc.attn_inv_rms.slice,
                d_normed.slice,
                dh.slice,
                if (trainable) lg.attn_norm.slice else null,
                total_rows,
                d,
                true,
                true,
            );
            enc.memoryBarrier();
        }

        try self.train_kernels.encodeResidualAddSave(&enc, d_input_accum.slice, dh.slice, null, total_rows * d);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_stack");
    }

    fn batchedLoopedTopEncoderForwardGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        top_loops: u32,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        h0: SharedView,
        num_seqs: usize,
        seq_len: usize,
        out: SharedView,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
        save_probs: bool,
        loop0_cache_out: *?BatchedStackCache,
    ) Error!BatchedLoopedEncCache {
        const loops: usize = top_loops;
        std.debug.assert(loops > 1);
        const elems = num_seqs * seq_len * cfg.d_model;
        const in_alpha = self.params.w.top_enc_loop_in_alpha.?.data[0];
        const out_alpha = self.params.w.top_enc_loop_out_alpha.?.data[0];
        const g_in = photon.ops.sigmoid(in_alpha);
        const g_out = std.math.tanh(out_alpha);

        const h_cur = self.act_arena.allocFloats(elems);
        const x_in = self.act_arena.allocFloats(elems);

        loop0_cache_out.* = try self.batchedStackForwardGpu(
            cfg,
            stack_w,
            stack_bf16,
            h0,
            num_seqs,
            seq_len,
            0,
            h_cur,
            sub_out,
            act_bf16,
            save_probs,
        );
        const loop0_ptr = &(loop0_cache_out.*.?);

        const extra_loops = loops - 1;
        const loop_caches = try self.allocator.alloc(BatchedStackCache, extra_loops);
        errdefer self.allocator.free(loop_caches);
        const h_states = try self.allocator.alloc(SharedView, extra_loops);
        errdefer self.allocator.free(h_states);
        const enc_outs = try self.allocator.alloc(SharedView, extra_loops);
        errdefer self.allocator.free(enc_outs);

        const one_minus_gin = 1.0 - g_in;
        for (0..extra_loops) |idx| {
            const h_r = self.act_arena.allocFloats(elems);
            @memcpy(h_r.data, h_cur.data);
            h_states[idx] = h_r;

            for (0..elems) |i| {
                x_in.data[i] = one_minus_gin * h0.data[i] + g_in * h_r.data[i];
            }

            const enc_r = self.act_arena.allocFloats(elems);
            enc_outs[idx] = enc_r;

            loop_caches[idx] = try self.batchedStackForwardGpuInternal(
                cfg,
                stack_w,
                stack_bf16,
                x_in,
                num_seqs,
                seq_len,
                0,
                null,
                null,
                null,
                loop0_ptr,
                enc_r,
                sub_out,
                act_bf16,
                save_probs,
            );

            for (0..elems) |i| {
                h_cur.data[i] = h_r.data[i] + g_out * (enc_r.data[i] - h_r.data[i]);
            }
        }

        @memcpy(out.data, h_cur.data);
        return .{
            .allocator = self.allocator,
            .loop_caches = loop_caches,
            .h_states = h_states,
            .enc_outs = enc_outs,
            .in_alpha = in_alpha,
            .out_alpha = out_alpha,
        };
    }

    fn batchedLoopedTopEncoderBackwardGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_g: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        layer_mask: u64,
        final_norm_trainable: bool,
        loop_params_trainable: bool,
        h0: SharedView,
        loop0_cache: *const BatchedStackCache,
        loop_cache: *const BatchedLoopedEncCache,
        d_out: SharedView,
        d_input_accum: SharedView,
        dh: SharedView,
        d_ffn_hidden: SharedView,
        d_gate: SharedView,
        d_up: SharedView,
        d_normed: SharedView,
        d_ctx: SharedView,
        dot_pd_scratch: SharedView,
        dq: SharedView,
        dk: SharedView,
        dv: SharedView,
        bf16_a: ?SharedU16View,
        bf16_b: ?SharedU16View,
        bf16_c: ?SharedU16View,
        bf16_x: ?SharedU16View,
    ) Error!void {
        const total_rows = loop0_cache.num_seqs * loop0_cache.seq_len;
        if (total_rows == 0) return;

        const elems = total_rows * cfg.d_model;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const g_in = photon.ops.sigmoid(loop_cache.in_alpha);
        const g_out = std.math.tanh(loop_cache.out_alpha);

        const d_h = self.act_arena.allocFloats(elems);
        @memcpy(d_h.data, d_out.data);
        const d_enc_out_r = self.act_arena.allocFloats(elems);
        const d_x_in_r = self.act_arena.allocFloats(elems);
        const d_h0_accum = self.act_arena.allocFloats(elems);
        @memset(d_h0_accum.data, 0.0);

        const dk_shared_accum = try self.allocator.alloc(SharedView, cfg.n_layers);
        defer self.allocator.free(dk_shared_accum);
        const dv_shared_accum = try self.allocator.alloc(SharedView, cfg.n_layers);
        defer self.allocator.free(dv_shared_accum);
        for (0..cfg.n_layers) |li| {
            dk_shared_accum[li] = self.act_arena.allocFloats(total_rows * kv_dim);
            @memset(dk_shared_accum[li].data, 0.0);
            dv_shared_accum[li] = self.act_arena.allocFloats(total_rows * kv_dim);
            @memset(dv_shared_accum[li].data, 0.0);
        }

        var d_g_in: f64 = 0.0;
        var d_g_out: f64 = 0.0;
        const one_minus_gin = 1.0 - g_in;
        const one_minus_gout = 1.0 - g_out;

        var idx_rev: usize = loop_cache.loop_caches.len;
        while (idx_rev > 0) {
            idx_rev -= 1;
            const h_r = loop_cache.h_states[idx_rev];
            const enc_out_r = loop_cache.enc_outs[idx_rev];

            for (0..elems) |i| {
                const dh_v = d_h.data[i];
                d_g_out += @as(f64, @floatCast(enc_out_r.data[i] - h_r.data[i])) * @as(f64, @floatCast(dh_v));
                d_enc_out_r.data[i] = g_out * dh_v;
                d_h.data[i] = one_minus_gout * dh_v;
            }

            @memset(d_x_in_r.data, 0.0);
            try self.batchedStackBackwardGpuInternal(
                cfg,
                stack_w,
                stack_g,
                stack_bf16,
                layer_mask,
                final_norm_trainable,
                &loop_cache.loop_caches[idx_rev],
                true,
                dk_shared_accum,
                dv_shared_accum,
                null,
                null,
                null,
                null,
                null,
                d_enc_out_r,
                d_x_in_r,
                dh,
                d_ffn_hidden,
                d_gate,
                d_up,
                d_normed,
                d_ctx,
                dot_pd_scratch,
                dq,
                dk,
                dv,
                bf16_a,
                bf16_b,
                bf16_c,
                bf16_x,
            );

            for (0..elems) |i| {
                const dx_v = d_x_in_r.data[i];
                d_g_in += @as(f64, @floatCast(h_r.data[i] - h0.data[i])) * @as(f64, @floatCast(dx_v));
                d_h0_accum.data[i] += one_minus_gin * dx_v;
                d_h.data[i] += g_in * dx_v;
            }
        }

        try self.batchedStackBackwardGpuInternal(
            cfg,
            stack_w,
            stack_g,
            stack_bf16,
            layer_mask,
            final_norm_trainable,
            loop0_cache,
            false,
            null,
            null,
            dk_shared_accum,
            dv_shared_accum,
            null,
            null,
            null,
            d_h,
            d_input_accum,
            dh,
            d_ffn_hidden,
            d_gate,
            d_up,
            d_normed,
            d_ctx,
            dot_pd_scratch,
            dq,
            dk,
            dv,
            bf16_a,
            bf16_b,
            bf16_c,
            bf16_x,
        );
        for (0..elems) |i| d_input_accum.data[i] += d_h0_accum.data[i];

        if (loop_params_trainable) {
            if (self.params.g.top_enc_loop_in_alpha) |gia| {
                const g_in_f64: f64 = @floatCast(g_in);
                gia.data[0] += @floatCast(d_g_in * g_in_f64 * (1.0 - g_in_f64));
            }
            if (self.params.g.top_enc_loop_out_alpha) |goa| {
                const g_out_f64: f64 = @floatCast(g_out);
                goa.data[0] += @floatCast(d_g_out * (1.0 - g_out_f64 * g_out_f64));
            }
        }
    }

    const ArenaByteSizes = struct { act_bytes: usize, scratch_bytes: usize };

    fn computeRequiredArenaBytes(
        cfg: *const PhotonConfig,
        batch_size: usize,
        seq_len: usize,
        top_k: usize,
        enable_bf16: bool,
        include_lm_head: bool,
    ) photon.Error!ArenaByteSizes {
        return computeRequiredArenaBytesWithRecall(cfg, batch_size, seq_len, top_k, enable_bf16, include_lm_head, cfg.sparse_recall_top_k);
    }

    fn computeRequiredArenaBytesWithRecall(
        cfg: *const PhotonConfig,
        batch_size: usize,
        seq_len: usize,
        top_k: usize,
        enable_bf16: bool,
        include_lm_head: bool,
        effective_recall_k: u32,
    ) photon.Error!ArenaByteSizes {
        const num_levels = cfg.num_levels;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const vocab_size = cfg.vocab_size;
        const stack_cfg = StackConfig.fromPhoton(cfg);

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
        q_counts[0] = seq_len;
        n_counts[0] = seq_len;
        for (1..num_levels + 1) |l| {
            const stride = try cfg.cumStride(l);
            q_counts[l] = seq_len / stride;
            n_counts[l] = (seq_len + stride - 1) / stride;
        }

        var act: usize = 0;
        SharedArena.sizeFloats(&act, batch_size * seq_len * cfg.d_0_enc); // enc_token_inputs
        SharedArena.sizeFloats(&act, batch_size * seq_len * d_0_dec); // dec_token_inputs
        SharedArena.sizeFloats(&act, batch_size * n_counts[num_levels] * d_model); // top_shifted_latents
        if (include_lm_head) {
            SharedArena.sizeFloats(&act, batch_size * seq_len * vocab_size); // logits
            SharedArena.sizeFloats(&act, batch_size * seq_len * vocab_size); // d_logits
        }
        SharedArena.sizeU32s(&act, batch_size * seq_len); // flat_tokens
        SharedArena.sizeFloats(&act, batch_size * seq_len); // row_nll / row_mse
        SharedArena.sizeFloats(&act, batch_size * seq_len); // row_kl / row_cos
        if (top_k > 0) {
            SharedArena.sizeU32s(&act, batch_size * (seq_len - 1) * top_k); // distill_ids
            SharedArena.sizeFloats(&act, batch_size * (seq_len - 1) * top_k); // distill_probs
        }
        SharedArena.sizeFloats(&act, batch_size * seq_len * cfg.d_0_enc); // d_enc_token_inputs
        SharedArena.sizeFloats(&act, batch_size * seq_len * d_0_dec); // d_dec_token_inputs
        SharedArena.sizeFloats(&act, batch_size * n_counts[num_levels] * d_model); // d_top_shifted_latents
        if (cfg.lightning_indexer_dim > 0 and q_counts[num_levels] > 0) {
            const idx_elems = batch_size * q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim));
            SharedArena.sizeFloats(&act, idx_elems); // idx_q
            SharedArena.sizeFloats(&act, idx_elems); // idx_k
            SharedArena.sizeFloats(&act, idx_elems); // d_idx_q
            SharedArena.sizeFloats(&act, idx_elems); // d_idx_k
        }

        var max_stack_rows: usize = 0;
        var max_chunk_flat: usize = 0;
        var max_conv_u: usize = 0;

        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const q_l = q_counts[l];
            const n_l = n_counts[l];
            const n_child = n_counts[l - 1];
            const flat_in = c_l * cfg.chunkerInputDim(lvl);

            SharedArena.sizeFloats(&act, batch_size * q_l * d_model); // agg_summaries
            SharedArena.sizeFloats(&act, batch_size * q_l * d_model); // enc_states
            SharedArena.sizeFloats(&act, batch_size * n_l * r_l * d_dec); // conv_prefixes
            SharedArena.sizeFloats(&act, batch_size * n_child * d_dec); // dec_reconstructions
            SharedArena.sizeFloats(&act, batch_size * n_child * d_dec); // d_dec_recs
            SharedArena.sizeFloats(&act, batch_size * q_l * d_model); // d_enc_states

            if (batch_size * n_l * r_l * d_dec > max_conv_u) max_conv_u = batch_size * n_l * r_l * d_dec;

            if (q_l > 0) {
                const total_chunks = batch_size * q_l;
                if (total_chunks * flat_in > max_chunk_flat) max_chunk_flat = total_chunks * flat_in;
                SharedArena.sizeFloats(&act, total_chunks * flat_in); // packed_in
                switch (cfg.chunkerTypeAt(lvl)) {
                    .concat => {},
                    .rmsnorm_linear => {
                        SharedArena.sizeFloats(&act, total_chunks * flat_in);
                        SharedArena.sizeFloats(&act, total_chunks);
                    },
                    .pos_linear => {
                        SharedArena.sizeFloats(&act, total_chunks * flat_in);
                    },
                    .linear => {},
                }
                const enc_moe_cfg: ?*const PhotonConfig = if (lvl == num_levels - 1 and cfg.hasCoarseMoE()) cfg else null;
                sizeStackCacheWithSwaAndMoE(&act, stack_cfg, batch_size, q_l, null, enc_moe_cfg);
                if (lvl == num_levels - 1 and cfg.top_encoder_loops > 1) {
                    const extra_loops: usize = cfg.top_encoder_loops - 1;
                    const kv_dim_top = cfg.n_kv_heads * cfg.head_dim;
                    // Forward h_cur + x_in + extra_loops * (h_r + enc_out_r + stack_cache)
                    SharedArena.sizeFloats(&act, total_chunks * d_model); // h_cur
                    SharedArena.sizeFloats(&act, total_chunks * d_model); // x_in
                    for (0..extra_loops) |_| {
                        SharedArena.sizeFloats(&act, total_chunks * d_model); // h_r
                        SharedArena.sizeFloats(&act, total_chunks * d_model); // enc_out_r
                        sizeStackCacheWithSwaAndMoE(&act, stack_cfg, batch_size, q_l, null, enc_moe_cfg);
                    }
                    // Backward d_h, d_enc_out_r, d_x_in_r, d_h0_accum + shared dK/dV accumulators
                    SharedArena.sizeFloats(&act, total_chunks * d_model);
                    SharedArena.sizeFloats(&act, total_chunks * d_model);
                    SharedArena.sizeFloats(&act, total_chunks * d_model);
                    SharedArena.sizeFloats(&act, total_chunks * d_model);
                    for (0..cfg.n_layers) |_| {
                        SharedArena.sizeFloats(&act, total_chunks * kv_dim_top);
                        SharedArena.sizeFloats(&act, total_chunks * kv_dim_top);
                    }
                }
                if (total_chunks > max_stack_rows) max_stack_rows = total_chunks;
            }

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const meta_stride = try cfg.cumStride(num_levels);
                const num_metas = ((num_tokens - 1) / meta_stride) + 1;
                const max_elig = if (effective_recall_k > 0 and q_counts[num_levels] > 0)
                    photon.ops.eligibleRecallBlockCount(num_metas - 1, meta_stride, cfg.local_swa_window)
                else
                    0;
                const sw = SwaAttnShape{
                    .num_chunks = num_active_chunks,
                    .prefix_len = r_l,
                    .chunk_size = c_l,
                    .num_tokens = num_tokens,
                    .swa_window = cfg.local_swa_window,
                    .recall_max_keys = if (max_elig > 0) @as(usize, effective_recall_k) * meta_stride else 0,
                };
                const seq_rows = sw.seqRows();
                const rows = batch_size * seq_rows;
                SharedArena.sizeFloats(&act, rows * d_dec);
                SharedArena.sizeFloats(&act, rows * d_dec);
                sizeStackCacheWithSwa(&act, stack_cfg, batch_size, seq_rows, sw);
                if (rows > max_stack_rows) max_stack_rows = rows;
                if (max_elig > 0) {
                    const recall_rows = batch_size * max_elig * meta_stride;
                    const kv_dim_r = cfg.n_kv_heads * cfg.head_dim;
                    SharedArena.sizeU32s(&act, batch_size * num_metas);
                    SharedArena.sizeU32s(&act, batch_size * num_metas * @as(usize, effective_recall_k));
                    SharedArena.sizeFloats(&act, recall_rows * d_dec); // recall_embs
                    SharedArena.sizeFloats(&act, recall_rows * d_dec); // recall_out
                    SharedArena.sizeFloats(&act, recall_rows * d_dec); // recall_d_out
                    SharedArena.sizeFloats(&act, recall_rows * d_dec); // recall_d_in
                    sizeStackCache(&act, stack_cfg, batch_size * max_elig, meta_stride);
                    for (0..cfg.n_layers) |_| {
                        SharedArena.sizeFloats(&act, recall_rows * kv_dim_r);
                        SharedArena.sizeFloats(&act, recall_rows * kv_dim_r);
                    }
                    if (recall_rows > max_stack_rows) max_stack_rows = recall_rows;
                }
            } else {
                const full_chunks = n_child / c_l;
                const tail_m = n_child - full_chunks * c_l;
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const rows = batch_size * full_chunks * local_len;
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    sizeStackCache(&act, stack_cfg, batch_size * full_chunks, local_len);
                    if (rows > max_stack_rows) max_stack_rows = rows;
                }
                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const rows = batch_size * local_len;
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    sizeStackCache(&act, stack_cfg, batch_size, local_len);
                    if (rows > max_stack_rows) max_stack_rows = rows;
                }
            }
        }

        var scr: usize = 0;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        SharedArena.sizeFloats(&scr, max_stack_rows * d_model); // sub_out / dh
        SharedArena.sizeFloats(&scr, max_stack_rows * cfg.d_ff); // d_ffn_hidden
        SharedArena.sizeFloats(&scr, max_stack_rows * cfg.d_ff); // d_gate
        SharedArena.sizeFloats(&scr, max_stack_rows * cfg.d_ff); // d_up
        SharedArena.sizeFloats(&scr, max_stack_rows * d_model); // d_normed
        SharedArena.sizeFloats(&scr, max_stack_rows * q_dim); // d_ctx
        SharedArena.sizeFloats(&scr, max_stack_rows * cfg.n_heads); // dot_pd_scratch
        SharedArena.sizeFloats(&scr, max_stack_rows * q_dim); // dq
        SharedArena.sizeFloats(&scr, max_stack_rows * kv_dim); // dk
        SharedArena.sizeFloats(&scr, max_stack_rows * kv_dim); // dv
        SharedArena.sizeFloats(&scr, max_stack_rows * d_model); // d_local_out
        SharedArena.sizeFloats(&scr, max_stack_rows * d_model); // d_local_in
        SharedArena.sizeFloats(&scr, @max(max_conv_u, max_chunk_flat)); // d_u / d_chunk_aux
        SharedArena.sizeFloats(&scr, @max(max_chunk_flat, max_stack_rows * d_model)); // d_chunk_in / d_agg
        if (enable_bf16) {
            const max_ff_dim = @max(cfg.d_ff, @as(usize, @intCast(cfg.moe_intermediate_size)));
            const max_act_a = @max(max_stack_rows * @max(d_model, @max(q_dim, max_ff_dim)), @max(max_conv_u, max_chunk_flat));
            const max_act_b = max_stack_rows * @max(d_model, @max(kv_dim, max_ff_dim));
            const max_act_c = max_stack_rows * @max(d_model, kv_dim);
            const max_act_x = @max(max_act_a, batch_size * seq_len * d_0_dec);
            SharedArena.sizeU16s(&scr, max_act_a); // bf16_a
            SharedArena.sizeU16s(&scr, max_act_b); // bf16_b
            SharedArena.sizeU16s(&scr, max_act_c); // bf16_c
            SharedArena.sizeU16s(&scr, max_act_x); // bf16_x
            if (include_lm_head) {
                SharedArena.sizeU16s(&scr, batch_size * seq_len * vocab_size); // bf16_d_logits
            }
        }

        return .{ .act_bytes = act + 4096, .scratch_bytes = scr + 4096 };
    }

    /// Runs a batched Metal GPU masked PHOTON forward (and optionally backward) pass with
    /// combined token CE + teacher KL (either top-K cache or online full-vocab GPU teacher logits) + `alpha * L_rec`.
    /// Frozen tensors under `mask` are strictly untouched (exact `0.0` gradients) and skip `dW` compute.
    pub fn forwardBackwardBatchDistill(
        self: *MetalDistillEngine,
        batch_tokens: []const []const u32,
        mask: *const TrainableMask,
        distill_src: DistillTargetSource,
        cfg_loss: DistillLossConfig,
        loss_scale: f32,
        do_backward: bool,
    ) Error!StepLossMetrics {
        return self.forwardBackwardBatchDistillEx(
            batch_tokens,
            mask,
            distill_src,
            cfg_loss,
            loss_scale,
            do_backward,
            .{},
        );
    }

    pub fn forwardBackwardBatchDistillEx(
        self: *MetalDistillEngine,
        batch_tokens: []const []const u32,
        mask: *const TrainableMask,
        distill_src: DistillTargetSource,
        cfg_loss: DistillLossConfig,
        loss_scale: f32,
        do_backward: bool,
        step_opts: DistillStepOptions,
    ) Error!StepLossMetrics {
        if (batch_tokens.len == 0) return error.EmptyBatch;
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        if (seq_len < 2) return error.InsufficientTokens;
        for (batch_tokens[1..]) |toks| {
            if (toks.len != seq_len) return error.MismatchedSequenceLength;
        }

        const cfg = &self.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const vocab_size = cfg.vocab_size;
        const stack_cfg = StackConfig.fromPhoton(cfg);

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
        q_counts[0] = seq_len;
        n_counts[0] = seq_len;
        for (1..num_levels + 1) |l| {
            const stride = try cfg.cumStride(l);
            q_counts[l] = seq_len / stride;
            n_counts[l] = (seq_len + stride - 1) / stride;
        }

        const effective_recall_k: u32 = step_opts.sparse_recall_top_k_override orelse cfg.sparse_recall_top_k;
        const meta_stride_top = try cfg.cumStride(num_levels);
        const recall_num_metas = ((seq_len - 2) / meta_stride_top) + 1;
        const recall_max_elig: usize = if (cfg.local_swa_window > 0 and effective_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(recall_num_metas - 1, meta_stride_top, cfg.local_swa_window)
        else
            0;
        const use_sparse_recall = recall_max_elig > 0;

        const top_k_alloc: usize = switch (distill_src) {
            .topk_cache => |tc| tc.top_k,
            else => 0,
        };
        const use_bf16 = (self.precision == .bf16_nax and self.params.w_bf16 != null);
        const sizes = try computeRequiredArenaBytesWithRecall(cfg, batch_size, seq_len, top_k_alloc, use_bf16, true, effective_recall_k);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes);
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + @as(usize, cfg.top_encoder_loops) + 1) * cfg.n_layers);
        self.last_logits_view = null;
        self.last_recall_sel_counts = null;
        self.last_recall_sel_blocks = null;
        self.last_recall_num_metas = 0;
        self.last_recall_max_k = 0;
        self.active_moe_alpha_lb = if (do_backward) cfg_loss.moe_alpha_lb else 0.0;
        self.last_moe_lb_loss = 0.0;
        self.last_moe_entropy = 0.0;

        // 1. Embeddings into unified memory
        const enc_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
        const dec_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * d_0_dec);
        const flat_tokens = self.act_arena.allocU32s(batch_size * seq_len);
        for (batch_tokens, 0..) |toks, b| {
            @memcpy(flat_tokens.data[b * seq_len ..][0..seq_len], toks);
            try photon.ops.embedLookup(
                toks,
                self.params.w.enc_embed.data,
                vocab_size,
                cfg.d_0_enc,
                enc_token_inputs.data[b * seq_len * cfg.d_0_enc ..][0 .. seq_len * cfg.d_0_enc],
            );
            try photon.ops.embedLookup(
                toks,
                self.params.w.dec_embed.data,
                vocab_size,
                d_0_dec,
                dec_token_inputs.data[b * seq_len * d_0_dec ..][0 .. seq_len * d_0_dec],
            );
        }

        // Scratch for forward sub_out (+ optional BF16 activation staging)
        self.scratch_arena.reset();
        var max_stack_rows: usize = 0;
        var max_fwd_chunk_flat: usize = 0;
        var max_fwd_conv_in: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const n_child = n_counts[l - 1];
            const q_l = q_counts[l];
            if (batch_size * q_l > max_stack_rows) max_stack_rows = batch_size * q_l;
            const c_flat = batch_size * q_l * c_l * cfg.chunkerInputDim(lvl);
            if (c_flat > max_fwd_chunk_flat) max_fwd_chunk_flat = c_flat;
            const conv_in = batch_size * n_counts[l] * d_model;
            if (conv_in > max_fwd_conv_in) max_fwd_conv_in = conv_in;
            const full_chunks = n_child / c_l;
            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
                if (use_sparse_recall) {
                    const rr = batch_size * recall_max_elig * meta_stride_top;
                    if (rr > max_stack_rows) max_stack_rows = rr;
                }
            } else {
                if (full_chunks > 0) {
                    const r = batch_size * full_chunks * (r_l + c_l - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
                const tail_m = n_child - full_chunks * c_l;
                if (tail_m > 0) {
                    const r = batch_size * (r_l + tail_m - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
            }
        }
        const fwd_sub_out = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_dim_f = cfg.n_heads * cfg.head_dim;
            const max_ff_f = @max(cfg.d_ff, @as(usize, @intCast(cfg.moe_intermediate_size)));
            const max_elems = @max(
                max_stack_rows * @max(d_model, @max(q_dim_f, max_ff_f)),
                @max(max_fwd_chunk_flat, @max(max_fwd_conv_in, batch_size * seq_len * d_0_dec)),
            );
            break :blk self.scratch_arena.allocU16s(max_elems);
        } else null;

        var level_caches: [MAX_LEVELS]BatchedLevelCache = undefined;
        var lc_loop_init: usize = 0;
        defer {
            for (0..lc_loop_init) |li| {
                if (level_caches[li].enc_loop_cache) |*elc| elc.deinit();
            }
        }
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const q_l = q_counts[l];
            const n_l = n_counts[l];
            const n_child = n_counts[l - 1];

            level_caches[lvl] = .{
                .agg_summaries = self.act_arena.allocFloats(batch_size * q_l * d_model),
                .enc_states = self.act_arena.allocFloats(batch_size * q_l * d_model),
                .chunker_cache = .{ .num_chunks = 0, .flat_in = 0 },
                .enc_stack_cache = null,
                .enc_loop_cache = null,
                .conv_prefixes = self.act_arena.allocFloats(batch_size * n_l * r_l * d_dec),
                .dec_reconstructions = self.act_arena.allocFloats(batch_size * n_child * d_dec),
                .dec_full_cache = null,
                .dec_tail_cache = null,
                .dec_full_in = null,
                .dec_full_out = null,
                .dec_tail_in = null,
                .dec_tail_out = null,
            };
            lc_loop_init += 1;
        }

        const scheduled_active = step_opts.use_scheduled_rollout and num_levels >= 2 and q_counts[num_levels] > 0;
        const ema_active = step_opts.use_ema_target and self.ema_lower != null and num_levels >= 2 and cfg_loss.loss_cfg.rec_loss_mode == .jepa_smooth_l1;

        var scheduled_top_in: ?SharedView = null;
        var ema_enc_states: [MAX_LEVELS]?SharedView = @splat(null);
        var ema_token_inputs: ?SharedView = null;

        // Optional probe_arena sizing for 1-step RecGen scheduled rollout &/or JEPA EMA lower encoder
        var probe_h: SharedView = undefined;
        var probe_normed: SharedView = undefined;
        var probe_inv_rms: SharedView = undefined;
        var probe_q: SharedView = undefined;
        var probe_k: SharedView = undefined;
        var probe_v: SharedView = undefined;
        var probe_ctx: SharedView = undefined;
        var probe_sub_out: SharedView = undefined;
        var probe_gate: SharedView = undefined;
        var probe_up: SharedView = undefined;
        var probe_ffn: SharedView = undefined;
        var probe_packed: SharedView = undefined;
        var probe_aux: SharedView = undefined;
        var probe_agg: SharedView = undefined;
        var probe_act_bf16: ?SharedU16View = null;

        if (scheduled_active or ema_active) {
            const q_dim_p = cfg.n_heads * cfg.head_dim;
            const kv_dim_p = cfg.n_kv_heads * cfg.head_dim;
            var max_p_rows: usize = 1;
            var max_p_flat: usize = 1;
            if (scheduled_active) {
                const c_top = cfg.chunk_sizes[top_lvl];
                const r_top = cfg.prefix_lens[top_lvl];
                const n_child_top = n_counts[top_lvl];
                const full_top = n_child_top / c_top;
                const tail_top = n_child_top - full_top * c_top;
                max_p_rows = @max(max_p_rows, batch_size * q_counts[num_levels]);
                if (full_top > 0) max_p_rows = @max(max_p_rows, batch_size * full_top * (r_top + c_top - 1));
                if (tail_top > 0) max_p_rows = @max(max_p_rows, batch_size * (r_top + tail_top - 1));
                max_p_flat = @max(max_p_flat, batch_size * q_counts[num_levels] * c_top * cfg.chunkerInputDim(top_lvl));
            }
            if (ema_active) {
                for (0..num_levels - 1) |elvl| {
                    max_p_rows = @max(max_p_rows, batch_size * q_counts[elvl + 1]);
                    max_p_flat = @max(max_p_flat, batch_size * q_counts[elvl + 1] * cfg.chunk_sizes[elvl] * cfg.chunkerInputDim(elvl));
                }
            }

            var p_bytes: usize = 0;
            if (scheduled_active) {
                SharedArena.sizeFloats(&p_bytes, batch_size * n_counts[top_lvl] * d_model); // scheduled_top_in (x_hat_probe)
                SharedArena.sizeFloats(&p_bytes, batch_size * q_counts[num_levels] * d_model); // probe_enc_top
                SharedArena.sizeFloats(&p_bytes, batch_size * n_counts[num_levels] * d_model); // probe_top_shifted
                SharedArena.sizeFloats(&p_bytes, batch_size * n_counts[num_levels] * cfg.prefix_lens[top_lvl] * d_model); // probe_conv_top
                SharedArena.sizeFloats(&p_bytes, max_p_rows * d_model); // probe_dec_in
                SharedArena.sizeFloats(&p_bytes, max_p_rows * d_model); // probe_dec_out
                if (cfg.top_encoder_loops > 1) {
                    const top_rows_p = batch_size * q_counts[num_levels];
                    SharedArena.sizeFloats(&p_bytes, top_rows_p * d_model); // probe_loop_enc_out
                    for (0..cfg.n_layers) |_| {
                        SharedArena.sizeFloats(&p_bytes, top_rows_p * kv_dim_p);
                        SharedArena.sizeFloats(&p_bytes, top_rows_p * kv_dim_p);
                    }
                }
            }
            if (ema_active) {
                SharedArena.sizeFloats(&p_bytes, batch_size * seq_len * cfg.d_0_enc); // ema_token_inputs
                for (0..num_levels - 1) |elvl| {
                    SharedArena.sizeFloats(&p_bytes, batch_size * q_counts[elvl + 1] * d_model);
                }
            }
            SharedArena.sizeFloats(&p_bytes, max_p_rows * d_model); // probe_h
            SharedArena.sizeFloats(&p_bytes, max_p_rows * d_model); // probe_normed
            SharedArena.sizeFloats(&p_bytes, @max(max_p_rows, batch_size * q_counts[1])); // probe_inv_rms
            SharedArena.sizeFloats(&p_bytes, max_p_rows * q_dim_p); // probe_q
            SharedArena.sizeFloats(&p_bytes, max_p_rows * kv_dim_p); // probe_k
            SharedArena.sizeFloats(&p_bytes, max_p_rows * kv_dim_p); // probe_v
            SharedArena.sizeFloats(&p_bytes, max_p_rows * q_dim_p); // probe_ctx
            SharedArena.sizeFloats(&p_bytes, max_p_rows * d_model); // probe_sub_out
            SharedArena.sizeFloats(&p_bytes, max_p_rows * cfg.d_ff); // probe_gate
            SharedArena.sizeFloats(&p_bytes, max_p_rows * cfg.d_ff); // probe_up
            SharedArena.sizeFloats(&p_bytes, max_p_rows * cfg.d_ff); // probe_ffn
            SharedArena.sizeFloats(&p_bytes, max_p_flat); // probe_packed
            SharedArena.sizeFloats(&p_bytes, max_p_flat); // probe_aux
            SharedArena.sizeFloats(&p_bytes, max_p_rows * d_model); // probe_agg
            if (use_bf16) {
                const max_p_bf16 = @max(max_p_rows * @max(d_model, @max(q_dim_p, cfg.d_ff)), max_p_flat);
                SharedArena.sizeU16s(&p_bytes, max_p_bf16);
            }
            try self.probe_arena.ensureCapacity(self.device, p_bytes + 4096);
            self.probe_arena.reset();

            if (scheduled_active) {
                scheduled_top_in = self.probe_arena.allocFloats(batch_size * n_counts[top_lvl] * d_model);
            }
            if (ema_active) {
                ema_token_inputs = self.probe_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
                for (0..num_levels - 1) |elvl| {
                    ema_enc_states[elvl] = self.probe_arena.allocFloats(batch_size * q_counts[elvl + 1] * d_model);
                }
            }
            probe_h = self.probe_arena.allocFloats(max_p_rows * d_model);
            probe_normed = self.probe_arena.allocFloats(max_p_rows * d_model);
            probe_inv_rms = self.probe_arena.allocFloats(@max(max_p_rows, batch_size * q_counts[1]));
            probe_q = self.probe_arena.allocFloats(max_p_rows * q_dim_p);
            probe_k = self.probe_arena.allocFloats(max_p_rows * kv_dim_p);
            probe_v = self.probe_arena.allocFloats(max_p_rows * kv_dim_p);
            probe_ctx = self.probe_arena.allocFloats(max_p_rows * q_dim_p);
            probe_sub_out = self.probe_arena.allocFloats(max_p_rows * d_model);
            probe_gate = self.probe_arena.allocFloats(max_p_rows * cfg.d_ff);
            probe_up = self.probe_arena.allocFloats(max_p_rows * cfg.d_ff);
            probe_ffn = self.probe_arena.allocFloats(max_p_rows * cfg.d_ff);
            probe_packed = self.probe_arena.allocFloats(max_p_flat);
            probe_aux = self.probe_arena.allocFloats(max_p_flat);
            probe_agg = self.probe_arena.allocFloats(max_p_rows * d_model);
            if (use_bf16) {
                const max_p_bf16 = @max(max_p_rows * @max(d_model, @max(q_dim_p, cfg.d_ff)), max_p_flat);
                probe_act_bf16 = self.probe_arena.allocU16s(max_p_bf16);
            }

            if (ema_active) {
                const ema = &self.ema_lower.?;
                const ema_tok = ema_token_inputs.?;
                for (batch_tokens, 0..) |toks, b| {
                    try photon.ops.embedLookup(
                        toks,
                        ema.enc_embed.data,
                        vocab_size,
                        cfg.d_0_enc,
                        ema_tok.data[b * seq_len * cfg.d_0_enc ..][0 .. seq_len * cfg.d_0_enc],
                    );
                }
                for (0..num_levels - 1) |elvl| {
                    const el = elvl + 1;
                    const q_el = q_counts[el];
                    if (q_el == 0) continue;
                    const c_el = cfg.chunk_sizes[elvl];
                    const d_in_el = cfg.chunkerInputDim(elvl);
                    const flat_el = c_el * d_in_el;
                    const prev_q_el = q_counts[el - 1];
                    const tot_c_el = batch_size * q_el;
                    const prev_src: SharedView = if (elvl == 0) ema_tok else ema_enc_states[elvl - 1].?;
                    if (prev_q_el == q_el * c_el) {
                        @memcpy(probe_packed.data[0 .. tot_c_el * flat_el], prev_src.data[0 .. tot_c_el * flat_el]);
                    } else {
                        const prev_seq_f = prev_q_el * d_in_el;
                        const used_seq_f = q_el * flat_el;
                        for (0..batch_size) |b| {
                            @memcpy(
                                probe_packed.data[b * used_seq_f ..][0..used_seq_f],
                                prev_src.data[b * prev_seq_f ..][0..used_seq_f],
                            );
                        }
                    }
                    try self.runChunkerNoGradGpu(
                        ema.levels[elvl].chunker,
                        ema.levels[elvl].chunker_proj_bf16,
                        probe_packed,
                        probe_aux,
                        probe_inv_rms,
                        probe_agg,
                        tot_c_el,
                        flat_el,
                        d_model,
                        cfg.norm_eps,
                        probe_act_bf16,
                    );
                    try self.batchedStackForwardNoGradGpu(
                        stack_cfg,
                        &ema.levels[elvl].encoder,
                        if (ema.levels[elvl].encoder_bf16) |*eb| eb else null,
                        probe_agg,
                        batch_size,
                        q_el,
                        0,
                        ema_enc_states[elvl].?,
                        probe_h,
                        probe_normed,
                        probe_inv_rms,
                        probe_q,
                        probe_k,
                        probe_v,
                        probe_ctx,
                        probe_sub_out,
                        probe_gate,
                        probe_up,
                        probe_ffn,
                        probe_act_bf16,
                    );
                }
            }
        }

        // 2. Bottom-up encoding
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const q_l = q_counts[l];
            if (q_l == 0) continue;

            // Optional 1-step RecGen scheduled latent rollout probe right before top-level chunker[L] (ADR-0003)
            if (scheduled_active and lvl == top_lvl) {
                const c_top = cfg.chunk_sizes[top_lvl];
                const r_top = cfg.prefix_lens[top_lvl];
                const d_in_top = cfg.chunkerInputDim(top_lvl);
                const flat_top = c_top * d_in_top;
                const prev_q_top = q_counts[top_lvl];
                const tot_c_top = batch_size * q_l;
                const n_top_p = n_counts[num_levels];
                const n_child_top = n_counts[top_lvl];

                const probe_enc_top = self.probe_arena.allocFloats(batch_size * q_l * d_model);
                const probe_top_shifted = self.probe_arena.allocFloats(batch_size * n_top_p * d_model);
                const probe_conv_top = self.probe_arena.allocFloats(batch_size * n_top_p * r_top * d_model);
                const max_dec_rows_p = blk_p: {
                    const full_p = n_child_top / c_top;
                    const tail_p = n_child_top - full_p * c_top;
                    var mr: usize = 1;
                    if (full_p > 0) mr = @max(mr, batch_size * full_p * (r_top + c_top - 1));
                    if (tail_p > 0) mr = @max(mr, batch_size * (r_top + tail_p - 1));
                    break :blk_p mr;
                };
                const probe_dec_in = self.probe_arena.allocFloats(max_dec_rows_p * d_model);
                const probe_dec_out = self.probe_arena.allocFloats(max_dec_rows_p * d_model);

                const clean_prev = level_caches[top_lvl - 1].enc_states;
                if (prev_q_top == q_l * c_top) {
                    @memcpy(probe_packed.data[0 .. tot_c_top * flat_top], clean_prev.data[0 .. tot_c_top * flat_top]);
                } else {
                    const prev_seq_f = prev_q_top * d_in_top;
                    const used_seq_f = q_l * flat_top;
                    for (0..batch_size) |b| {
                        @memcpy(
                            probe_packed.data[b * used_seq_f ..][0..used_seq_f],
                            clean_prev.data[b * prev_seq_f ..][0..used_seq_f],
                        );
                    }
                }
                try self.runChunkerNoGradGpu(
                    self.params.w.levels[top_lvl].chunker,
                    if (use_bf16) self.params.w_bf16.?.levels[top_lvl].chunker_proj_weight else null,
                    probe_packed,
                    probe_aux,
                    probe_inv_rms,
                    probe_agg,
                    tot_c_top,
                    flat_top,
                    d_model,
                    cfg.norm_eps,
                    probe_act_bf16,
                );
                if (cfg.top_encoder_loops > 1) {
                    const top_rows_p = batch_size * q_l;
                    const kv_dim_p = cfg.n_kv_heads * cfg.head_dim;
                    const probe_loop_enc_out = self.probe_arena.allocFloats(top_rows_p * d_model);
                    const probe_k_shared = try self.allocator.alloc(SharedView, cfg.n_layers);
                    defer self.allocator.free(probe_k_shared);
                    const probe_v_shared = try self.allocator.alloc(SharedView, cfg.n_layers);
                    defer self.allocator.free(probe_v_shared);
                    for (0..cfg.n_layers) |li| {
                        probe_k_shared[li] = self.probe_arena.allocFloats(top_rows_p * kv_dim_p);
                        probe_v_shared[li] = self.probe_arena.allocFloats(top_rows_p * kv_dim_p);
                    }
                    try self.batchedLoopedTopEncoderForwardNoGradGpu(
                        stack_cfg,
                        cfg.top_encoder_loops,
                        &self.params.w.levels[top_lvl].encoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[top_lvl].encoder else null,
                        probe_agg,
                        batch_size,
                        q_l,
                        0,
                        probe_enc_top,
                        probe_h,
                        probe_normed,
                        probe_inv_rms,
                        probe_q,
                        probe_k_shared,
                        probe_v_shared,
                        probe_ctx,
                        probe_sub_out,
                        probe_gate,
                        probe_up,
                        probe_ffn,
                        probe_loop_enc_out,
                        probe_act_bf16,
                    );
                } else {
                    try self.batchedStackForwardNoGradGpu(
                        stack_cfg,
                        &self.params.w.levels[top_lvl].encoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[top_lvl].encoder else null,
                        probe_agg,
                        batch_size,
                        q_l,
                        0,
                        probe_enc_top,
                        probe_h,
                        probe_normed,
                        probe_inv_rms,
                        probe_q,
                        probe_k,
                        probe_v,
                        probe_ctx,
                        probe_sub_out,
                        probe_gate,
                        probe_up,
                        probe_ffn,
                        probe_act_bf16,
                    );
                }
                for (0..batch_size) |b| {
                    const dst = probe_top_shifted.data[b * n_top_p * d_model ..][0 .. n_top_p * d_model];
                    if (self.params.w.start_latent) |sl| {
                        @memcpy(dst[0..d_model], sl.data);
                    } else {
                        @memset(dst[0..d_model], 0.0);
                    }
                    if (n_top_p > 1) {
                        const src = probe_enc_top.data[b * q_l * d_model ..][0 .. (n_top_p - 1) * d_model];
                        @memcpy(dst[d_model .. n_top_p * d_model], src);
                    }
                }
                {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = probe_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, probe_top_shifted.slice, ab, batch_size * n_top_p * d_model);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(
                            &enc,
                            ab,
                            self.params.w_bf16.?.levels[top_lvl].converter_weight.slice,
                            self.params.w.levels[top_lvl].converter.bias.slice,
                            probe_conv_top.slice,
                            batch_size * n_top_p,
                            r_top * d_model,
                            d_model,
                        );
                    } else {
                        try self.train_kernels.encodeMatmul(
                            &enc,
                            probe_top_shifted.slice,
                            self.params.w.levels[top_lvl].converter.weight.slice,
                            self.params.w.levels[top_lvl].converter.bias.slice,
                            probe_conv_top.slice,
                            batch_size * n_top_p,
                            r_top * d_model,
                            d_model,
                        );
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_sched_probe_conv");
                }
                const full_p = n_child_top / c_top;
                const tail_p = n_child_top - full_p * c_top;
                const x_hat_out = scheduled_top_in.?;
                const start_off_p = (r_top - 1) * d_model;
                if (full_p > 0) {
                    const local_len = r_top + c_top - 1;
                    const tot_ch = batch_size * full_p;
                    for (0..batch_size) |b| {
                        for (0..full_p) |g0| {
                            const ci = b * full_p + g0;
                            const dst = probe_dec_in.data[ci * local_len * d_model ..][0 .. local_len * d_model];
                            const conv_idx = b * n_top_p + g0;
                            @memcpy(dst[0 .. r_top * d_model], probe_conv_top.data[conv_idx * r_top * d_model ..][0 .. r_top * d_model]);
                            if (c_top > 1) {
                                const base = b * prev_q_top + g0 * c_top;
                                @memcpy(dst[r_top * d_model .. local_len * d_model], clean_prev.data[base * d_model .. (base + c_top - 1) * d_model]);
                            }
                        }
                    }
                    try self.batchedStackForwardNoGradGpu(
                        stack_cfg,
                        &self.params.w.levels[top_lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[top_lvl].decoder else null,
                        probe_dec_in,
                        tot_ch,
                        local_len,
                        0,
                        probe_dec_out,
                        probe_h,
                        probe_normed,
                        probe_inv_rms,
                        probe_q,
                        probe_k,
                        probe_v,
                        probe_ctx,
                        probe_sub_out,
                        probe_gate,
                        probe_up,
                        probe_ffn,
                        probe_act_bf16,
                    );
                    for (0..batch_size) |b| {
                        for (0..full_p) |g0| {
                            const ci = b * full_p + g0;
                            const src = probe_dec_out.data[ci * local_len * d_model + start_off_p ..][0 .. c_top * d_model];
                            const dst_base = (b * n_child_top + g0 * c_top) * d_model;
                            @memcpy(x_hat_out.data[dst_base..][0 .. c_top * d_model], src);
                        }
                    }
                }
                if (tail_p > 0) {
                    const local_len = r_top + tail_p - 1;
                    const g0 = full_p;
                    for (0..batch_size) |b| {
                        const dst = probe_dec_in.data[b * local_len * d_model ..][0 .. local_len * d_model];
                        const conv_idx = b * n_top_p + g0;
                        @memcpy(dst[0 .. r_top * d_model], probe_conv_top.data[conv_idx * r_top * d_model ..][0 .. r_top * d_model]);
                        if (tail_p > 1) {
                            const base = b * prev_q_top + g0 * c_top;
                            @memcpy(dst[r_top * d_model .. local_len * d_model], clean_prev.data[base * d_model .. (base + tail_p - 1) * d_model]);
                        }
                    }
                    try self.batchedStackForwardNoGradGpu(
                        stack_cfg,
                        &self.params.w.levels[top_lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[top_lvl].decoder else null,
                        probe_dec_in,
                        batch_size,
                        local_len,
                        0,
                        probe_dec_out,
                        probe_h,
                        probe_normed,
                        probe_inv_rms,
                        probe_q,
                        probe_k,
                        probe_v,
                        probe_ctx,
                        probe_sub_out,
                        probe_gate,
                        probe_up,
                        probe_ffn,
                        probe_act_bf16,
                    );
                    for (0..batch_size) |b| {
                        const src = probe_dec_out.data[b * local_len * d_model + start_off_p ..][0 .. tail_p * d_model];
                        const dst_base = (b * n_child_top + g0 * c_top) * d_model;
                        @memcpy(x_hat_out.data[dst_base..][0 .. tail_p * d_model], src);
                    }
                }
            }

            const c_l = cfg.chunk_sizes[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const prev_q = if (scheduled_active and lvl == top_lvl) n_counts[top_lvl] else q_counts[l - 1];
            const total_chunks = batch_size * q_l;

            const prev_enc: SharedView = if (lvl == 0)
                enc_token_inputs
            else if (scheduled_active and lvl == top_lvl)
                scheduled_top_in.?
            else
                level_caches[lvl - 1].enc_states;
            const packed_in = self.act_arena.allocFloats(total_chunks * flat_in);
            const is_contiguous = (prev_q == q_l * c_l);
            if (is_contiguous) {
                @memcpy(packed_in.data, prev_enc.data[0 .. total_chunks * flat_in]);
            } else {
                const prev_seq_floats = prev_q * d_in;
                const used_seq_floats = q_l * flat_in;
                for (0..batch_size) |b| {
                    @memcpy(
                        packed_in.data[b * used_seq_floats ..][0..used_seq_floats],
                        prev_enc.data[b * prev_seq_floats ..][0..used_seq_floats],
                    );
                }
            }

            var c_cache = BatchedChunkerCache{
                .num_chunks = total_chunks,
                .flat_in = flat_in,
                .packed_in = packed_in,
            };

            switch (self.params.w.levels[lvl].chunker) {
                .concat => {
                    @memcpy(level_caches[lvl].agg_summaries.data, packed_in.data);
                },
                .rmsnorm_linear => |cw| {
                    const normed = self.act_arena.allocFloats(total_chunks * flat_in);
                    const inv_rms = self.act_arena.allocFloats(total_chunks);
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, packed_in.slice, cw.norm_weight.slice, normed.slice, inv_rms.slice, total_chunks, flat_in, cfg.norm_eps);
                    enc.memoryBarrier();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, normed.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_chunker");
                    c_cache.aux = normed;
                    c_cache.inv_rms = inv_rms;
                },
                .pos_linear => |cw| {
                    const shifted = self.act_arena.allocFloats(total_chunks * flat_in);
                    for (0..total_chunks) |g| {
                        const base = g * flat_in;
                        for (0..flat_in) |k| shifted.data[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                    }
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, shifted.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, shifted.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_chunker");
                    c_cache.aux = shifted;
                },
                .linear => |cw| {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, packed_in.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, packed_in.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_chunker");
                },
            }
            level_caches[lvl].chunker_cache = c_cache;

            const save_enc_probs = do_backward or (lvl == top_lvl and use_sparse_recall and cfg.lightning_indexer_dim == 0);
            if (lvl == top_lvl and cfg.top_encoder_loops > 1) {
                level_caches[lvl].enc_loop_cache = try self.batchedLoopedTopEncoderForwardGpu(
                    stack_cfg,
                    cfg.top_encoder_loops,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    level_caches[lvl].agg_summaries,
                    batch_size,
                    q_l,
                    level_caches[lvl].enc_states,
                    fwd_sub_out,
                    fwd_act_bf16,
                    save_enc_probs,
                    &level_caches[lvl].enc_stack_cache,
                );
            } else {
                level_caches[lvl].enc_stack_cache = try self.batchedStackForwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    level_caches[lvl].agg_summaries,
                    batch_size,
                    q_l,
                    0,
                    level_caches[lvl].enc_states,
                    fwd_sub_out,
                    fwd_act_bf16,
                    save_enc_probs,
                );
            }
        }

        // 3. Top-level causal shift
        const n_top = n_counts[num_levels];
        const q_top = q_counts[num_levels];
        const top_shifted_latents = self.act_arena.allocFloats(batch_size * n_top * d_model);
        for (0..batch_size) |b| {
            const dst = top_shifted_latents.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (self.params.w.start_latent) |sl| {
                @memcpy(dst[0..d_model], sl.data);
            } else {
                @memset(dst[0..d_model], 0.0);
            }
            if (n_top > 1) {
                const src = level_caches[top_lvl].enc_states.data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                @memcpy(dst[d_model .. n_top * d_model], src);
            }
        }

        // 3b. Optional Lightning Indexer projections (Q_idx, K_idx) & supervision (ADR-0007)
        const use_lightning_indexer = cfg.lightning_indexer_dim > 0 and q_top > 0;
        var idx_q_view: ?SharedView = null;
        var idx_k_view: ?SharedView = null;
        var d_idx_q_view: ?SharedView = null;
        var d_idx_k_view: ?SharedView = null;
        var idx_has_grad = false;
        var idx_needle_loss_mean: f64 = 0.0;
        var idx_prose_loss_mean: f64 = 0.0;
        var idx_needle_hit_rate: f64 = 0.0;
        var idx_needle_count: usize = 0;

        if (use_lightning_indexer) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const total_top = batch_size * q_top;
            const iq = self.act_arena.allocFloats(total_top * d_idx);
            const ik = self.act_arena.allocFloats(total_top * d_idx);
            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_q.?.slice, null, iq.slice, total_top, d_idx, d_model);
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_k.?.slice, null, ik.slice, total_top, d_idx, d_model);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_indexer");
            }
            idx_q_view = iq;
            idx_k_view = ik;
            if (do_backward and (step_opts.indexer_loss_weight > 0.0 or step_opts.indexer_prose_loss_weight > 0.0)) {
                const diq = self.act_arena.allocFloats(total_top * d_idx);
                const dik = self.act_arena.allocFloats(total_top * d_idx);
                @memset(diq.data, 0.0);
                @memset(dik.data, 0.0);
                d_idx_q_view = diq;
                d_idx_k_view = dik;
            }
        }

        // Compute Lightning Indexer supervision losses & gradients (needle CE + dense teacher prose KL)
        if (use_lightning_indexer and cfg.local_swa_window > 0 and (step_opts.indexer_loss_weight > 0.0 or step_opts.indexer_prose_loss_weight > 0.0)) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const d_h_idx: usize = d_idx / h_idx;
            const scale_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_h_idx)));
            const tau_idx: f32 = if (step_opts.indexer_tau > 0.0) step_opts.indexer_tau else 1.0;
            const inv_tau_idx: f32 = 1.0 / tau_idx;
            const iq_data = idx_q_view.?.data;
            const ik_data = idx_k_view.?.data;
            const wh_data = self.params.w.indexer_w_head.?.data;
            const k_blk_eval: usize = @intCast(@max(effective_recall_k, 1));

            // Pass 1: count supervised needle rows and prose rows so loss denominators are exact
            var n_needle_rows: usize = 0;
            var n_prose_rows: usize = 0;
            for (0..batch_size) |b| {
                const nt_opt: ?NeedleSupervisionTarget = if (step_opts.needle_targets) |nts| nts[b] else null;
                for (1..recall_num_metas) |g| {
                    const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride_top, cfg.local_swa_window);
                    if (elig == 0) continue;
                    var is_needle_row = false;
                    if (nt_opt) |nt| {
                        if (g >= nt.answer_meta_start and g <= nt.answer_meta_end and nt.needle_block_start < elig) {
                            is_needle_row = true;
                            if (step_opts.indexer_loss_weight > 0.0) n_needle_rows += 1;
                        }
                    }
                    if (!is_needle_row and step_opts.indexer_prose_loss_weight > 0.0 and step_opts.teacher_block_attn != null and elig >= 2 and g < step_opts.teacher_block_attn_metas) {
                        const m_t = step_opts.teacher_block_attn_metas;
                        const t_row = step_opts.teacher_block_attn.?[(b * m_t + g) * m_t ..][0..elig];
                        var s_t: f64 = 0.0;
                        for (t_row) |tv| s_t += @as(f64, @floatCast(tv));
                        if (s_t > 1e-12) n_prose_rows += 1;
                    }
                }
            }

            if (n_needle_rows > 0 or n_prose_rows > 0) {
                const score_row = try self.allocator.alloc(f32, q_top);
                defer self.allocator.free(score_row);
                const prob_row = try self.allocator.alloc(f32, q_top);
                defer self.allocator.free(prob_row);
                const tgt_row = try self.allocator.alloc(f32, q_top);
                defer self.allocator.free(tgt_row);
                const tmp_sel = try self.allocator.alloc(u32, k_blk_eval);
                defer self.allocator.free(tmp_sel);

                var needle_loss_sum: f64 = 0.0;
                var prose_loss_sum: f64 = 0.0;
                var needle_hits: usize = 0;

                for (0..batch_size) |b| {
                    const nt_opt: ?NeedleSupervisionTarget = if (step_opts.needle_targets) |nts| nts[b] else null;
                    for (1..recall_num_metas) |g| {
                        const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride_top, cfg.local_swa_window);
                        if (elig == 0) continue;

                        var is_needle_row = false;
                        var n_blk_s: usize = 0;
                        var n_blk_e: usize = 0;
                        if (nt_opt) |nt| {
                            if (g >= nt.answer_meta_start and g <= nt.answer_meta_end and nt.needle_block_start < elig) {
                                is_needle_row = true;
                                n_blk_s = nt.needle_block_start;
                                n_blk_e = @min(nt.needle_block_end, elig - 1);
                            }
                        }

                        const do_needle = is_needle_row and step_opts.indexer_loss_weight > 0.0 and n_needle_rows > 0;
                        var do_prose = false;
                        var t_sum: f64 = 0.0;
                        if (!is_needle_row and step_opts.indexer_prose_loss_weight > 0.0 and n_prose_rows > 0 and step_opts.teacher_block_attn != null and elig >= 2 and g < step_opts.teacher_block_attn_metas) {
                            const m_t = step_opts.teacher_block_attn_metas;
                            const t_row = step_opts.teacher_block_attn.?[(b * m_t + g) * m_t ..][0..elig];
                            for (t_row) |tv| t_sum += @as(f64, @floatCast(tv));
                            if (t_sum > 1e-12) do_prose = true;
                        }
                        if (!do_needle and !do_prose) continue;

                        const q_pos = g - 1;
                        const q_vec = iq_data[(b * q_top + q_pos) * d_idx ..][0..d_idx];
                        const k_seq = ik_data[b * q_top * d_idx ..][0 .. q_top * d_idx];
                        photon.ops.lightningIndexerScoresRow(q_vec, k_seq, wh_data, elig, h_idx, d_h_idx, score_row[0..elig]);

                        // Softmax(score_row / tau_idx)
                        var max_s: f32 = -std.math.inf(f32);
                        for (score_row[0..elig]) |sv| {
                            const x = sv * inv_tau_idx;
                            if (x > max_s) max_s = x;
                        }
                        var sum_e: f64 = 0.0;
                        for (0..elig) |m| {
                            const e = @exp(@as(f64, @floatCast(score_row[m] * inv_tau_idx - max_s)));
                            prob_row[m] = @floatCast(e);
                            sum_e += e;
                        }
                        const inv_sum_e: f64 = 1.0 / sum_e;
                        const log_z: f64 = @as(f64, @floatCast(max_s)) + @log(sum_e);
                        for (0..elig) |m| prob_row[m] = @floatCast(@as(f64, @floatCast(prob_row[m])) * inv_sum_e);

                        @memset(tgt_row[0..elig], 0.0);
                        var row_weight: f32 = 0.0;
                        if (do_needle) {
                            const n_pos = n_blk_e - n_blk_s + 1;
                            const inv_pos: f32 = 1.0 / @as(f32, @floatFromInt(n_pos));
                            var row_ce: f64 = 0.0;
                            for (n_blk_s..n_blk_e + 1) |m| {
                                tgt_row[m] = inv_pos;
                                const log_p = @as(f64, @floatCast(score_row[m] * inv_tau_idx)) - log_z;
                                row_ce += -@as(f64, @floatCast(inv_pos)) * log_p;
                            }
                            needle_loss_sum += row_ce;
                            row_weight = step_opts.indexer_loss_weight / @as(f32, @floatFromInt(n_needle_rows));

                            const n_sel = photon.ops.selectTopKRecallBlocks(score_row[0..elig], elig, k_blk_eval, tmp_sel);
                            var hit = false;
                            for (tmp_sel[0..n_sel]) |sel_m| {
                                if (sel_m >= n_blk_s and sel_m <= n_blk_e) {
                                    hit = true;
                                    break;
                                }
                            }
                            if (hit) needle_hits += 1;
                        } else {
                            const m_t = step_opts.teacher_block_attn_metas;
                            const t_row = step_opts.teacher_block_attn.?[(b * m_t + g) * m_t ..][0..elig];
                            const inv_t: f64 = 1.0 / t_sum;
                            var row_kl: f64 = 0.0;
                            for (0..elig) |m| {
                                const pt = @as(f64, @floatCast(t_row[m])) * inv_t;
                                tgt_row[m] = @floatCast(pt);
                                if (pt > 1e-12) {
                                    const log_p = @as(f64, @floatCast(score_row[m] * inv_tau_idx)) - log_z;
                                    row_kl += pt * (@log(pt) - log_p);
                                }
                            }
                            prose_loss_sum += row_kl;
                            row_weight = step_opts.indexer_prose_loss_weight / @as(f32, @floatFromInt(n_prose_rows));
                        }

                        if (do_backward and d_idx_q_view != null and d_idx_k_view != null) {
                            idx_has_grad = true;
                            const diq_row = d_idx_q_view.?.data[(b * q_top + q_pos) * d_idx ..][0..d_idx];
                            const dik_seq = d_idx_k_view.?.data[b * q_top * d_idx ..][0 .. q_top * d_idx];
                            const g_wh: ?[]f32 = if (mask.lightning_indexer) self.params.g.indexer_w_head.?.data else null;

                            for (0..elig) |m| {
                                const g_score: f32 = row_weight * (prob_row[m] - tgt_row[m]) * inv_tau_idx;
                                if (g_score == 0.0) continue;
                                const k_vec = k_seq[m * d_idx ..][0..d_idx];
                                const dik_row = dik_seq[m * d_idx ..][0..d_idx];
                                for (0..h_idx) |hd| {
                                    const h_off = hd * d_h_idx;
                                    var dot: f32 = 0.0;
                                    for (0..d_h_idx) |dd| dot += q_vec[h_off + dd] * k_vec[h_off + dd];
                                    const scaled = dot * scale_idx;
                                    if (scaled > 0.0) {
                                        if (g_wh) |gw| gw[hd] += g_score * scaled;
                                        const coeff = g_score * wh_data[hd] * scale_idx;
                                        for (0..d_h_idx) |dd| {
                                            diq_row[h_off + dd] += coeff * k_vec[h_off + dd];
                                            dik_row[h_off + dd] += coeff * q_vec[h_off + dd];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (n_needle_rows > 0) {
                    idx_needle_loss_mean = needle_loss_sum / @as(f64, @floatFromInt(n_needle_rows));
                    idx_needle_hit_rate = @as(f64, @floatFromInt(needle_hits)) / @as(f64, @floatFromInt(n_needle_rows));
                    idx_needle_count = n_needle_rows;
                }
                if (n_prose_rows > 0) {
                    idx_prose_loss_mean = prose_loss_sum / @as(f64, @floatFromInt(n_prose_rows));
                }
            }
        }

        var recall_mat_cache: ?BatchedStackCache = null;
        var recall_meta_opt: ?SwaRecallMeta = null;

        // 4. Top-down tree-aligned recursive decoding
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

            const cond_latents: SharedView = if (lvl == top_lvl)
                top_shifted_latents
            else
                level_caches[lvl + 1].dec_reconstructions;

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ab = fwd_act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, cond_latents.slice, ab, batch_size * n_curr * d_model);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(
                        &enc,
                        ab,
                        self.params.w_bf16.?.levels[lvl].converter_weight.slice,
                        self.params.w.levels[lvl].converter.bias.slice,
                        level_caches[lvl].conv_prefixes.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                    );
                } else {
                    try self.train_kernels.encodeMatmul(
                        &enc,
                        cond_latents.slice,
                        self.params.w.levels[lvl].converter.weight.slice,
                        self.params.w.levels[lvl].converter.bias.slice,
                        level_caches[lvl].conv_prefixes.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                    );
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_converter");
            }

            if (step_opts.zero_coarse_prefix_lvl0 and lvl == 0) {
                @memset(level_caches[0].conv_prefixes.data, 0.0);
            }

            const hist_stream: SharedView = if (lvl == 0) dec_token_inputs else level_caches[lvl - 1].enc_states;
            const hist_seq_len = if (lvl == 0) seq_len else q_counts[l - 1];
            const full_chunks = n_child / c_l;
            const tail_m = n_child - full_chunks * c_l;

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const k_blk: usize = @intCast(effective_recall_k);
                const sw = SwaAttnShape{
                    .num_chunks = num_active_chunks,
                    .prefix_len = r_l,
                    .chunk_size = c_l,
                    .num_tokens = num_tokens,
                    .swa_window = cfg.local_swa_window,
                    .recall_max_keys = if (use_sparse_recall) k_blk * meta_stride_top else 0,
                };
                const pref_rows = num_active_chunks * r_l;
                const seq_rows = sw.seqRows();
                const dec_in = self.act_arena.allocFloats(batch_size * seq_rows * d_dec);
                const dec_out = self.act_arena.allocFloats(batch_size * seq_rows * d_dec);

                for (0..batch_size) |b| {
                    const dst = dec_in.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const conv_src = level_caches[0].conv_prefixes.data[b * n_curr * r_l * d_dec ..][0 .. pref_rows * d_dec];
                    @memcpy(dst[0 .. pref_rows * d_dec], conv_src);
                    const tok_src = dec_token_inputs.data[b * seq_len * d_dec ..][0 .. num_tokens * d_dec];
                    @memcpy(dst[pref_rows * d_dec .. seq_rows * d_dec], tok_src);
                }

                if (use_sparse_recall) {
                    const sel_counts = self.act_arena.allocU32s(batch_size * recall_num_metas);
                    const sel_blocks = self.act_arena.allocU32s(batch_size * recall_num_metas * k_blk);
                    @memset(sel_counts.data, 0);
                    @memset(sel_blocks.data, 0);

                    const avg_row = try self.allocator.alloc(f32, q_top);
                    defer self.allocator.free(avg_row);

                    if (use_lightning_indexer) {
                        const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                        const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                        const d_h_idx: usize = d_idx / h_idx;
                        const iq_data = idx_q_view.?.data;
                        const ik_data = idx_k_view.?.data;
                        const wh_data = self.params.w.indexer_w_head.?.data;
                        for (0..batch_size) |b| {
                            const k_seq = ik_data[b * q_top * d_idx ..][0 .. q_top * d_idx];
                            for (1..recall_num_metas) |g| {
                                const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride_top, cfg.local_swa_window);
                                if (elig == 0) continue;
                                const q_pos = g - 1;
                                const q_vec = iq_data[(b * q_top + q_pos) * d_idx ..][0..d_idx];
                                photon.ops.lightningIndexerScoresRow(q_vec, k_seq, wh_data, elig, h_idx, d_h_idx, avg_row[0..elig]);
                                const dst_blk = sel_blocks.data[(b * recall_num_metas + g) * k_blk ..][0..k_blk];
                                sel_counts.data[b * recall_num_metas + g] = @intCast(
                                    photon.ops.selectTopKRecallBlocks(avg_row[0..elig], elig, k_blk, dst_blk),
                                );
                            }
                        }
                    } else {
                        const enc_last_probs: []const f32 = if (level_caches[top_lvl].enc_loop_cache) |*elc|
                            elc.loop_caches[elc.loop_caches.len - 1].layers[cfg.n_layers - 1].attn_probs.data
                        else
                            level_caches[top_lvl].enc_stack_cache.?.layers[cfg.n_layers - 1].attn_probs.data;
                        const tri_per_head = q_top * (q_top + 1) / 2;
                        const inv_heads: f32 = 1.0 / @as(f32, @floatFromInt(cfg.n_heads));

                        for (0..batch_size) |b| {
                            for (1..recall_num_metas) |g| {
                                const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride_top, cfg.local_swa_window);
                                if (elig == 0) continue;
                                const q_pos = g - 1;
                                const row_tri_off = q_pos * (q_pos + 1) / 2;
                                @memset(avg_row[0..elig], 0.0);
                                for (0..cfg.n_heads) |hd| {
                                    const head_base = (b * cfg.n_heads + hd) * tri_per_head + row_tri_off;
                                    for (0..elig) |m| {
                                        avg_row[m] += enc_last_probs[head_base + m];
                                    }
                                }
                                for (0..elig) |m| avg_row[m] *= inv_heads;
                                const dst_blk = sel_blocks.data[(b * recall_num_metas + g) * k_blk ..][0..k_blk];
                                sel_counts.data[b * recall_num_metas + g] = @intCast(
                                    photon.ops.selectTopKRecallBlocks(avg_row[0..elig], elig, k_blk, dst_blk),
                                );
                            }
                        }
                    }

                    const recall_seq_rows = recall_max_elig * meta_stride_top;
                    const recall_embs = self.act_arena.allocFloats(batch_size * recall_seq_rows * d_dec);
                    const recall_out = self.act_arena.allocFloats(batch_size * recall_seq_rows * d_dec);
                    for (0..batch_size) |b| {
                        @memcpy(
                            recall_embs.data[b * recall_seq_rows * d_dec ..][0 .. recall_seq_rows * d_dec],
                            dec_token_inputs.data[b * seq_len * d_dec ..][0 .. recall_seq_rows * d_dec],
                        );
                    }

                    recall_mat_cache = try self.batchedStackForwardGpuInternal(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        recall_embs,
                        batch_size * recall_max_elig,
                        meta_stride_top,
                        0,
                        null,
                        null,
                        RecallRopeShape{
                            .num_seqs = batch_size,
                            .num_blocks = recall_max_elig,
                            .block_len = meta_stride_top,
                            .rope_base = r_l,
                        },
                        null,
                        recall_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        do_backward,
                    );
                    recall_meta_opt = .{
                        .meta_stride = meta_stride_top,
                        .num_metas = recall_num_metas,
                        .max_k = k_blk,
                        .max_elig_blocks = recall_max_elig,
                        .recall_cache = &recall_mat_cache.?,
                        .meta_sel_counts = sel_counts,
                        .meta_sel_blocks = sel_blocks,
                    };
                    self.last_recall_sel_counts = sel_counts;
                    self.last_recall_sel_blocks = sel_blocks;
                    self.last_recall_num_metas = recall_num_metas;
                    self.last_recall_max_k = k_blk;
                }

                level_caches[0].dec_full_in = dec_in;
                level_caches[0].dec_full_out = dec_out;
                level_caches[0].dec_full_cache = try self.batchedStackForwardGpuInternal(
                    stack_cfg,
                    &self.params.w.levels[0].decoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                    dec_in,
                    batch_size,
                    seq_rows,
                    0,
                    sw,
                    recall_meta_opt,
                    null,
                    null,
                    dec_out,
                    fwd_sub_out,
                    fwd_act_bf16,
                    do_backward,
                );

                for (0..batch_size) |b| {
                    const src = dec_out.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const dst = level_caches[0].dec_reconstructions.data[b * seq_len * d_dec ..][0 .. seq_len * d_dec];
                    @memcpy(dst[0..d_dec], src[(r_l - 1) * d_dec .. r_l * d_dec]);
                    @memcpy(dst[d_dec .. seq_len * d_dec], src[pref_rows * d_dec .. seq_rows * d_dec]);
                }
            } else {
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const total_chunks = batch_size * full_chunks;
                    const dec_in = self.act_arena.allocFloats(total_chunks * local_len * d_dec);
                    const dec_out = self.act_arena.allocFloats(total_chunks * local_len * d_dec);

                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const dst = dec_in.data[chunk_idx * local_len * d_dec ..][0 .. local_len * d_dec];
                            const conv_idx = b * n_curr + g0;
                            const prefix_g = level_caches[lvl].conv_prefixes.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec];
                            @memcpy(dst[0 .. r_l * d_dec], prefix_g);
                            if (c_l > 1) {
                                const base = b * hist_seq_len + g0 * c_l;
                                @memcpy(
                                    dst[r_l * d_dec .. local_len * d_dec],
                                    hist_stream.data[base * d_dec .. (base + c_l - 1) * d_dec],
                                );
                            }
                        }
                    }

                    level_caches[lvl].dec_full_in = dec_in;
                    level_caches[lvl].dec_full_out = dec_out;
                    level_caches[lvl].dec_full_cache = try self.batchedStackForwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        dec_in,
                        total_chunks,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        do_backward,
                    );

                    const start_off = (r_l - 1) * d_dec;
                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const src = dec_out.data[chunk_idx * local_len * d_dec + start_off ..][0 .. c_l * d_dec];
                            const dst_base = (b * n_child + g0 * c_l) * d_dec;
                            @memcpy(level_caches[lvl].dec_reconstructions.data[dst_base..][0 .. c_l * d_dec], src);
                        }
                    }
                }

                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const dec_in = self.act_arena.allocFloats(batch_size * local_len * d_dec);
                    const dec_out = self.act_arena.allocFloats(batch_size * local_len * d_dec);
                    const g0 = full_chunks;

                    for (0..batch_size) |b| {
                        const dst = dec_in.data[b * local_len * d_dec ..][0 .. local_len * d_dec];
                        const conv_idx = b * n_curr + g0;
                        const prefix_g = level_caches[lvl].conv_prefixes.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec];
                        @memcpy(dst[0 .. r_l * d_dec], prefix_g);
                        if (tail_m > 1) {
                            const base = b * hist_seq_len + g0 * c_l;
                            @memcpy(
                                dst[r_l * d_dec .. local_len * d_dec],
                                hist_stream.data[base * d_dec .. (base + tail_m - 1) * d_dec],
                            );
                        }
                    }

                    level_caches[lvl].dec_tail_in = dec_in;
                    level_caches[lvl].dec_tail_out = dec_out;
                    level_caches[lvl].dec_tail_cache = try self.batchedStackForwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        dec_in,
                        batch_size,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        do_backward,
                    );

                    const start_off = (r_l - 1) * d_dec;
                    for (0..batch_size) |b| {
                        const src = dec_out.data[b * local_len * d_dec + start_off ..][0 .. tail_m * d_dec];
                        const dst_base = (b * n_child + g0 * c_l) * d_dec;
                        @memcpy(level_caches[lvl].dec_reconstructions.data[dst_base..][0 .. tail_m * d_dec], src);
                    }
                }
            }
        }

        // 5. Fused GPU LM Head + Softmax + CE + KL Loss & d_logits in ONE CommandBuffer!
        const logits = self.act_arena.allocFloats(batch_size * seq_len * vocab_size);
        self.last_logits_view = logits;
        const d_logits = self.act_arena.allocFloats(if (do_backward) batch_size * seq_len * vocab_size else 1);
        const row_nll = self.act_arena.allocFloats(batch_size * seq_len);
        const row_kl = self.act_arena.allocFloats(batch_size * seq_len);

        const use_kl = switch (distill_src) {
            .none => false,
            .topk_cache => |tc| cfg_loss.lambda_kl > 0.0 and tc.top_k > 0,
            .online_teacher_logits => cfg_loss.lambda_kl > 0.0,
            .online_teacher_topk => |tk| cfg_loss.lambda_kl > 0.0 and tk.top_k > 0,
        };
        const eff_ce: f32 = if (use_kl) cfg_loss.lambda_ce else 1.0;
        const eff_kl: f32 = if (use_kl) cfg_loss.lambda_kl else 0.0;
        const tau: f32 = cfg_loss.temperature;
        const inv_tau: f32 = 1.0 / tau;
        const num_targets_per_seq = seq_len - 1;
        const inv_num_targets: f32 = 1.0 / @as(f32, @floatFromInt(num_targets_per_seq));
        const scale_ce: f32 = loss_scale * inv_num_targets * eff_ce;
        const scale_kl: f32 = loss_scale * inv_num_targets * eff_kl * tau;

        var gpu_ids_slice: ?BufferSlice = null;
        var gpu_probs_slice: ?BufferSlice = null;
        var effective_top_k: usize = top_k_alloc;
        switch (distill_src) {
            .topk_cache => |tc| {
                if (tc.top_k > 0) {
                    const ids_v = self.act_arena.allocU32s(batch_size * num_targets_per_seq * tc.top_k);
                    const probs_v = self.act_arena.allocFloats(batch_size * num_targets_per_seq * tc.top_k);
                    @memcpy(ids_v.data, tc.ids);
                    @memcpy(probs_v.data, tc.probs);
                    gpu_ids_slice = ids_v.slice;
                    gpu_probs_slice = probs_v.slice;
                }
            },
            .online_teacher_topk => |tk| {
                gpu_ids_slice = tk.ids;
                gpu_probs_slice = tk.probs;
                effective_top_k = tk.top_k;
            },
            else => {},
        }

        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            if (use_bf16) {
                const ab = fwd_act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, level_caches[0].dec_reconstructions.slice, ab, batch_size * seq_len * d_0_dec);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(
                    &enc,
                    ab,
                    self.params.w_bf16.?.lm_head.slice,
                    null,
                    logits.slice,
                    batch_size * seq_len,
                    vocab_size,
                    d_0_dec,
                );
            } else {
                try self.train_kernels.encodeMatmul(
                    &enc,
                    level_caches[0].dec_reconstructions.slice,
                    self.params.w.lm_head.slice,
                    null,
                    logits.slice,
                    batch_size * seq_len,
                    vocab_size,
                    d_0_dec,
                );
            }
            enc.memoryBarrier();

            switch (distill_src) {
                .online_teacher_logits => |t_logits_slice| {
                    try self.train_kernels.encodeCrossEntropyFullKl(
                        &enc,
                        logits.slice,
                        flat_tokens.slice,
                        t_logits_slice,
                        d_logits.slice,
                        row_nll.slice,
                        row_kl.slice,
                        batch_size,
                        seq_len,
                        seq_len,
                        vocab_size,
                        do_backward,
                        scale_ce,
                        scale_kl,
                        inv_tau,
                    );
                },
                else => {
                    try self.train_kernels.encodeCrossEntropyTopKKl(
                        &enc,
                        logits.slice,
                        flat_tokens.slice,
                        gpu_ids_slice,
                        gpu_probs_slice,
                        d_logits.slice,
                        row_nll.slice,
                        row_kl.slice,
                        batch_size,
                        seq_len,
                        seq_len,
                        vocab_size,
                        effective_top_k,
                        do_backward,
                        scale_ce,
                        scale_kl,
                        inv_tau,
                    );
                },
            }

            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_lm_head_loss");
        }

        // Reduce tiny [B * T] scalar row_nll & row_kl on CPU (only ~1-2K floats!)
        var nll_sum: f64 = 0.0;
        var kl_sum: f64 = 0.0;
        for (0..batch_size) |b| {
            for (1..seq_len) |p| {
                const idx = b * seq_len + p;
                nll_sum += @as(f64, @floatCast(row_nll.data[idx]));
                kl_sum += @as(f64, @floatCast(row_kl.data[idx]));
            }
        }
        const total_targets = batch_size * num_targets_per_seq;
        const mean_nll = nll_sum / @as(f64, @floatFromInt(total_targets));
        const mean_kl = kl_sum / @as(f64, @floatFromInt(total_targets));

        // 6. Recursive Consistency Loss L_rec
        var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
        var rec_loss: f64 = 0.0;
        const start_lvl: usize = if (cfg_loss.loss_cfg.rec_loss_include_token_level) 0 else 1;
        var active_levels: usize = 0;

        for (start_lvl..num_levels) |lvl| {
            const unit_stride = try cfg.cumStride(lvl);
            const num_valid_units = seq_len / unit_stride;
            per_level_chunks[lvl] = num_valid_units;
            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_stride = n_counts[lvl] * d;
            const tgt_stride = (if (lvl == 0) seq_len else q_counts[lvl]) * d;
            const pred_all = level_caches[lvl].dec_reconstructions.data;
            const tgt_all: []const f32 = if (lvl == 0)
                (if (ema_active and ema_token_inputs != null) ema_token_inputs.?.data else enc_token_inputs.data)
            else if (ema_active and ema_enc_states[lvl - 1] != null)
                ema_enc_states[lvl - 1].?.data
            else
                level_caches[lvl - 1].enc_states.data;

            var batch_dist_sum: f64 = 0.0;
            for (0..batch_size) |b| {
                const pred_b = pred_all[b * pred_stride ..];
                const tgt_b = tgt_all[b * tgt_stride ..];
                var dist_sum: f64 = 0.0;
                for (0..num_valid_units) |k| {
                    dist_sum += @as(f64, @floatCast(photon.loss.recUnitLoss(
                        pred_b[k * d ..][0..d],
                        tgt_b[k * d ..][0..d],
                        cfg_loss.loss_cfg,
                    )));
                }
                batch_dist_sum += dist_sum / @as(f64, @floatFromInt(num_valid_units));
            }
            rec_loss += batch_dist_sum / @as(f64, @floatFromInt(batch_size));
            active_levels += 1;
        }
        if (active_levels > 0) rec_loss /= @as(f64, @floatFromInt(active_levels));

        var moe_lb_loss_mean: f64 = 0.0;
        var moe_entropy_mean: f64 = 0.0;
        if (cfg.hasCoarseMoE()) {
            if (level_caches[top_lvl].enc_stack_cache) |*esc| {
                var lb_acc: f64 = 0.0;
                var ent_acc: f64 = 0.0;
                var n_moe: usize = 0;
                for (esc.layers) |*lay_c| {
                    if (lay_c.moe) |*mc| {
                        lb_acc += @as(f64, @floatCast(mc.stats_out.data[0]));
                        ent_acc += @as(f64, @floatCast(mc.stats_out.data[1]));
                        n_moe += 1;
                    }
                }
                if (n_moe > 0) {
                    moe_lb_loss_mean = lb_acc / @as(f64, @floatFromInt(n_moe));
                    moe_entropy_mean = ent_acc / @as(f64, @floatFromInt(n_moe));
                }
            }
        }
        self.last_moe_lb_loss = moe_lb_loss_mean;
        self.last_moe_entropy = moe_entropy_mean;

        if (!do_backward) {
            return .{
                .token_nll = mean_nll,
                .kl_loss = mean_kl,
                .rec_loss = rec_loss,
                .valid_targets = total_targets,
                .indexer_needle_loss = idx_needle_loss_mean,
                .indexer_prose_loss = idx_prose_loss_mean,
                .indexer_needle_hit = idx_needle_hit_rate,
                .indexer_needle_count = idx_needle_count,
                .moe_lb_loss = moe_lb_loss_mean,
                .moe_entropy = moe_entropy_mean,
            };
        }

        // -------------------------------------------------------------------
        // Reverse-Mode Masked Backward Pass (100% GPU GEMMs + Attention + Norms)
        // -------------------------------------------------------------------

        const d_enc_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
        const d_dec_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * d_0_dec);
        const d_top_shifted_latents = self.act_arena.allocFloats(batch_size * n_top * d_model);
        @memset(d_enc_token_inputs.data, 0.0);
        @memset(d_dec_token_inputs.data, 0.0);
        @memset(d_top_shifted_latents.data, 0.0);

        var d_dec_recs: [MAX_LEVELS]SharedView = undefined;
        var d_enc_states: [MAX_LEVELS]SharedView = undefined;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const d_dec = cfg.decoderDimAt(lvl);
            d_dec_recs[lvl] = self.act_arena.allocFloats(batch_size * n_counts[l - 1] * d_dec);
            d_enc_states[lvl] = self.act_arena.allocFloats(batch_size * q_counts[l] * d_model);
            @memset(d_dec_recs[lvl].data, 0.0);
            @memset(d_enc_states[lvl].data, 0.0);
        }

        self.scratch_arena.reset();
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const dh = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const d_ffn_hidden = self.scratch_arena.allocFloats(max_stack_rows * cfg.d_ff);
        const d_gate = self.scratch_arena.allocFloats(max_stack_rows * cfg.d_ff);
        const d_up = self.scratch_arena.allocFloats(max_stack_rows * cfg.d_ff);
        const d_normed = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const d_ctx = self.scratch_arena.allocFloats(max_stack_rows * q_dim);
        const dot_pd_scratch = self.scratch_arena.allocFloats(max_stack_rows * cfg.n_heads);
        const dq = self.scratch_arena.allocFloats(max_stack_rows * q_dim);
        const dk = self.scratch_arena.allocFloats(max_stack_rows * kv_dim);
        const dv = self.scratch_arena.allocFloats(max_stack_rows * kv_dim);
        const d_local_out = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const d_local_in = self.scratch_arena.allocFloats(max_stack_rows * d_model);

        var max_conv_u: usize = 0;
        var max_chunk_flat: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const u_sz = batch_size * n_counts[l] * cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            if (u_sz > max_conv_u) max_conv_u = u_sz;
            const c_sz = batch_size * q_counts[l] * cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (c_sz > max_chunk_flat) max_chunk_flat = c_sz;
        }
        const d_u_buf = self.scratch_arena.allocFloats(@max(max_conv_u, max_chunk_flat));
        const d_chunk_in_buf = self.scratch_arena.allocFloats(@max(max_chunk_flat, max_stack_rows * d_model));
        const max_ff_b = @max(cfg.d_ff, @as(usize, @intCast(cfg.moe_intermediate_size)));
        const bf16_a: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(max_stack_rows * @max(d_model, @max(q_dim, max_ff_b)), @max(max_conv_u, max_chunk_flat)))
        else
            null;
        const bf16_b: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * @max(d_model, @max(kv_dim, max_ff_b)))
        else
            null;
        const bf16_c: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * @max(d_model, kv_dim))
        else
            null;
        const bf16_x: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(@max(max_stack_rows * @max(d_model, @max(q_dim, max_ff_b)), @max(max_conv_u, max_chunk_flat)), batch_size * seq_len * d_0_dec))
        else
            null;
        const bf16_d_logits: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(batch_size * seq_len * vocab_size)
        else
            null;

        // B1. LM head backward (skips massive [49152, D] dW GEMM when mask.lm_head == false!)
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            if (use_bf16) {
                const b_dl = bf16_d_logits.?.slice;
                const b_x = bf16_x.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, d_logits.slice, b_dl, batch_size * seq_len * vocab_size);
                if (mask.lm_head) {
                    try self.train_kernels.encodeCastF32ToBf16(&enc, level_caches[0].dec_reconstructions.slice, b_x, batch_size * seq_len * d_0_dec);
                }
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradXBf16Nax(
                    &enc,
                    b_dl,
                    self.params.w_bf16.?.lm_head.slice,
                    d_dec_recs[0].slice,
                    batch_size * seq_len,
                    vocab_size,
                    d_0_dec,
                    true,
                );
                if (mask.lm_head) {
                    try self.train_kernels.encodeMatmulGradWBf16Nax(
                        &enc,
                        b_dl,
                        b_x,
                        self.params.g.lm_head.slice,
                        batch_size * seq_len,
                        vocab_size,
                        d_0_dec,
                        true,
                    );
                }
            } else {
                try self.train_kernels.encodeMatmulGradX(
                    &enc,
                    d_logits.slice,
                    self.params.w.lm_head.slice,
                    d_dec_recs[0].slice,
                    batch_size * seq_len,
                    vocab_size,
                    d_0_dec,
                    true,
                );
                if (mask.lm_head) {
                    try self.train_kernels.encodeMatmulGradW(
                        &enc,
                        d_logits.slice,
                        level_caches[0].dec_reconstructions.slice,
                        self.params.g.lm_head.slice,
                        batch_size * seq_len,
                        vocab_size,
                        d_0_dec,
                        true,
                    );
                }
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_lm_head");
        }

        // B2. Recursive consistency loss L_rec backward
        if (cfg_loss.loss_cfg.alpha > 0.0 and active_levels > 0) {
            const inv_active = 1.0 / @as(f32, @floatFromInt(active_levels));
            for (start_lvl..num_levels) |lvl| {
                const num_valid_units = per_level_chunks[lvl];
                if (num_valid_units == 0) continue;

                const d = cfg.decoderDimAt(lvl);
                const pred_stride = n_counts[lvl] * d;
                const tgt_stride = (if (lvl == 0) seq_len else q_counts[lvl]) * d;
                const pred_all = level_caches[lvl].dec_reconstructions.data;
                const tgt_all: []const f32 = if (lvl == 0)
                    (if (ema_active and ema_token_inputs != null) ema_token_inputs.?.data else enc_token_inputs.data)
                else if (ema_active and ema_enc_states[lvl - 1] != null)
                    ema_enc_states[lvl - 1].?.data
                else
                    level_caches[lvl - 1].enc_states.data;
                const d_tgt_all: ?[]f32 = if (cfg_loss.loss_cfg.stop_grad_target or ema_active)
                    null
                else if (lvl == 0)
                    d_enc_token_inputs.data
                else
                    d_enc_states[lvl - 1].data;

                const w_rec = loss_scale * cfg_loss.loss_cfg.alpha * inv_active / @as(f32, @floatFromInt(num_valid_units));
                for (0..batch_size) |b| {
                    const pred_b = pred_all[b * pred_stride ..];
                    const tgt_b = tgt_all[b * tgt_stride ..];
                    const d_pred_b = d_dec_recs[lvl].data[b * pred_stride ..];
                    const d_tgt_b: ?[]f32 = if (d_tgt_all) |dt| dt[b * tgt_stride ..] else null;
                    for (0..num_valid_units) |k| {
                        training.autograd.recUnitLossBackward(
                            pred_b[k * d ..][0..d],
                            tgt_b[k * d ..][0..d],
                            cfg_loss.loss_cfg,
                            w_rec,
                            d_pred_b[k * d ..][0..d],
                            if (d_tgt_b) |dt| dt[k * d ..][0..d] else null,
                        );
                    }
                }
            }
        }

        // B3. Top-down decoder backward (`lvl = 0 .. L - 1`)
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const n_curr = n_counts[l];
            const n_child = n_counts[l - 1];
            const full_chunks = n_child / c_l;
            const tail_m = n_child - full_chunks * c_l;

            const u_len = batch_size * n_curr * r_l * d_dec;
            const d_u = SharedView{ .slice = d_u_buf.slice, .data = d_u_buf.data[0..u_len] };
            @memset(d_u.data, 0.0);

            const d_hist_stream: []f32 = if (lvl == 0) d_dec_token_inputs.data else d_enc_states[lvl - 1].data;
            const hist_seq_len = if (lvl == 0) seq_len else q_counts[l - 1];
            const start_off = (r_l - 1) * d_dec;

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const cache_swa = &level_caches[0].dec_full_cache.?;
                const sw = cache_swa.swa_shape.?;
                const pref_rows = sw.num_chunks * sw.prefix_len;
                const seq_rows = sw.seqRows();
                const total_floats = batch_size * seq_rows * d_dec;
                const d_lo = SharedView{ .slice = d_local_out.slice, .data = d_local_out.data[0..total_floats] };
                const d_li = SharedView{ .slice = d_local_in.slice, .data = d_local_in.data[0..total_floats] };
                @memset(d_lo.data, 0.0);
                @memset(d_li.data, 0.0);

                for (0..batch_size) |b| {
                    const dst = d_lo.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const src = d_dec_recs[0].data[b * seq_len * d_dec ..][0 .. seq_len * d_dec];
                    @memcpy(dst[(r_l - 1) * d_dec .. r_l * d_dec], src[0..d_dec]);
                    @memcpy(dst[pref_rows * d_dec .. seq_rows * d_dec], src[d_dec .. seq_len * d_dec]);
                }

                if (recall_meta_opt) |rm| {
                    const recall_rows = batch_size * rm.max_elig_blocks * rm.meta_stride;
                    const kv_dim_r = cfg.n_kv_heads * cfg.head_dim;
                    const d_recall_k = try self.allocator.alloc(SharedView, cfg.n_layers);
                    defer self.allocator.free(d_recall_k);
                    const d_recall_v = try self.allocator.alloc(SharedView, cfg.n_layers);
                    defer self.allocator.free(d_recall_v);
                    for (0..cfg.n_layers) |li| {
                        d_recall_k[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        d_recall_v[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                    }

                    try self.batchedStackBackwardGpuInternal(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        mask.dec_final_norm[0],
                        cache_swa,
                        false,
                        null,
                        null,
                        null,
                        null,
                        rm,
                        d_recall_k,
                        d_recall_v,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    // Backprop d_recall_k, d_recall_v through the dec[1] materializer stack into dec[1] weights & dec_embed!
                    const recall_d_out = self.act_arena.allocFloats(recall_rows * d_dec);
                    const recall_d_in = self.act_arena.allocFloats(recall_rows * d_dec);
                    @memset(recall_d_out.data, 0.0);
                    @memset(recall_d_in.data, 0.0);

                    try self.batchedStackBackwardGpuInternal(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        false,
                        rm.recall_cache,
                        false,
                        null,
                        null,
                        d_recall_k,
                        d_recall_v,
                        null,
                        null,
                        null,
                        recall_d_out,
                        recall_d_in,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    const recall_seq_rows = rm.max_elig_blocks * rm.meta_stride;
                    for (0..batch_size) |b| {
                        const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. recall_seq_rows * d_dec];
                        const src_rec = recall_d_in.data[b * recall_seq_rows * d_dec ..][0 .. recall_seq_rows * d_dec];
                        for (dst_tok, src_rec) |*dv_e, sv_e| dv_e.* += sv_e;
                    }
                } else {
                    try self.batchedStackBackwardGpu(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        mask.dec_final_norm[0],
                        cache_swa,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );
                }

                for (0..batch_size) |b| {
                    const src_li = d_li.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    @memcpy(d_u.data[b * n_curr * r_l * d_dec ..][0 .. pref_rows * d_dec], src_li[0 .. pref_rows * d_dec]);
                    const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. sw.num_tokens * d_dec];
                    const src_tok = src_li[pref_rows * d_dec .. seq_rows * d_dec];
                    for (dst_tok, src_tok) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            } else {
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const total_chunks = batch_size * full_chunks;
                    const total_floats = total_chunks * local_len * d_dec;
                    const d_lo = SharedView{ .slice = d_local_out.slice, .data = d_local_out.data[0..total_floats] };
                    const d_li = SharedView{ .slice = d_local_in.slice, .data = d_local_in.data[0..total_floats] };
                    @memset(d_lo.data, 0.0);
                    @memset(d_li.data, 0.0);

                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const dst = d_lo.data[chunk_idx * local_len * d_dec + start_off ..][0 .. c_l * d_dec];
                            const src_base = (b * n_child + g0 * c_l) * d_dec;
                            @memcpy(dst, d_dec_recs[lvl].data[src_base..][0 .. c_l * d_dec]);
                        }
                    }

                    try self.batchedStackBackwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        &self.params.g.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        mask.dec_layer_mask[lvl],
                        mask.dec_final_norm[lvl],
                        &level_caches[lvl].dec_full_cache.?,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const src_li = d_li.data[chunk_idx * local_len * d_dec ..][0 .. local_len * d_dec];
                            const conv_idx = b * n_curr + g0;
                            @memcpy(d_u.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec], src_li[0 .. r_l * d_dec]);
                            if (c_l > 1) {
                                const dst_base = (b * hist_seq_len + g0 * c_l) * d_dec;
                                const dst_hist = d_hist_stream[dst_base..][0 .. (c_l - 1) * d_dec];
                                const src_hist = src_li[r_l * d_dec .. local_len * d_dec];
                                for (dst_hist, src_hist) |*dv_e, sv_e| dv_e.* += sv_e;
                            }
                        }
                    }
                }

                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const total_floats = batch_size * local_len * d_dec;
                    const d_lo = SharedView{ .slice = d_local_out.slice, .data = d_local_out.data[0..total_floats] };
                    const d_li = SharedView{ .slice = d_local_in.slice, .data = d_local_in.data[0..total_floats] };
                    @memset(d_lo.data, 0.0);
                    @memset(d_li.data, 0.0);
                    const g0 = full_chunks;

                    for (0..batch_size) |b| {
                        const dst = d_lo.data[b * local_len * d_dec + start_off ..][0 .. tail_m * d_dec];
                        const src_base = (b * n_child + g0 * c_l) * d_dec;
                        @memcpy(dst, d_dec_recs[lvl].data[src_base..][0 .. tail_m * d_dec]);
                    }

                    try self.batchedStackBackwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        &self.params.g.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        mask.dec_layer_mask[lvl],
                        mask.dec_final_norm[lvl],
                        &level_caches[lvl].dec_tail_cache.?,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    for (0..batch_size) |b| {
                        const src_li = d_li.data[b * local_len * d_dec ..][0 .. local_len * d_dec];
                        const conv_idx = b * n_curr + g0;
                        @memcpy(d_u.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec], src_li[0 .. r_l * d_dec]);
                        if (tail_m > 1) {
                            const dst_base = (b * hist_seq_len + g0 * c_l) * d_dec;
                            const dst_hist = d_hist_stream[dst_base..][0 .. (tail_m - 1) * d_dec];
                            const src_hist = src_li[r_l * d_dec .. local_len * d_dec];
                            for (dst_hist, src_hist) |*dv_e, sv_e| dv_e.* += sv_e;
                        }
                    }
                }
            }

            const cond_latents: SharedView = if (lvl == top_lvl) top_shifted_latents else level_caches[lvl + 1].dec_reconstructions;
            const d_cond_accum: SharedView = if (lvl == top_lvl) d_top_shifted_latents else d_dec_recs[lvl + 1];

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ba = bf16_a.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, d_u.slice, ba, batch_size * n_curr * r_l * d_dec);
                    if (mask.converter[lvl]) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, cond_latents.slice, bx, batch_size * n_curr * d_model);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(
                        &enc,
                        ba,
                        self.params.w_bf16.?.levels[lvl].converter_weight.slice,
                        d_cond_accum.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                        true,
                    );
                    if (mask.converter[lvl]) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(
                            &enc,
                            ba,
                            bx,
                            self.params.g.levels[lvl].converter.weight.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            d_model,
                            true,
                        );
                        try self.train_kernels.encodeBiasGrad(
                            &enc,
                            d_u.slice,
                            self.params.g.levels[lvl].converter.bias.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            true,
                        );
                    }
                } else {
                    try self.train_kernels.encodeMatmulGradX(
                        &enc,
                        d_u.slice,
                        self.params.w.levels[lvl].converter.weight.slice,
                        d_cond_accum.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                        true,
                    );
                    if (mask.converter[lvl]) {
                        try self.train_kernels.encodeMatmulGradW(
                            &enc,
                            d_u.slice,
                            cond_latents.slice,
                            self.params.g.levels[lvl].converter.weight.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            d_model,
                            true,
                        );
                        try self.train_kernels.encodeBiasGrad(
                            &enc,
                            d_u.slice,
                            self.params.g.levels[lvl].converter.bias.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            true,
                        );
                    }
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_converter");
            }
        }

        // B4. Top-level shift backward
        for (0..batch_size) |b| {
            const src = d_top_shifted_latents.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (mask.start_latent) {
                if (self.params.g.start_latent) |g_sl| {
                    for (0..d_model) |i| g_sl.data[i] += src[i];
                }
            }
            if (n_top > 1) {
                const dst = d_enc_states[top_lvl].data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                for (0..(n_top - 1) * d_model) |i| dst[i] += src[d_model + i];
            }
        }

        // B4b. Lightning Indexer projection backward (dW_q, dW_k, and optional dX^(L) -> d_enc_states[top_lvl])
        if (idx_has_grad and d_idx_q_view != null and d_idx_k_view != null) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const total_top = batch_size * q_top;
            const diq = d_idx_q_view.?;
            const dik = d_idx_k_view.?;

            if (mask.lightning_indexer) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try self.train_kernels.encodeMatmulGradW(&enc, diq.slice, level_caches[top_lvl].enc_states.slice, self.params.g.indexer_w_q.?.slice, total_top, d_idx, d_model, true);
                try self.train_kernels.encodeMatmulGradW(&enc, dik.slice, level_caches[top_lvl].enc_states.slice, self.params.g.indexer_w_k.?.slice, total_top, d_idx, d_model, true);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_indexer_dw");
            }
            if (step_opts.indexer_enc_grad_scale > 0.0) {
                if (step_opts.indexer_enc_grad_scale != 1.0) {
                    for (diq.data) |*v| v.* *= step_opts.indexer_enc_grad_scale;
                    for (dik.data) |*v| v.* *= step_opts.indexer_enc_grad_scale;
                }
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try self.train_kernels.encodeMatmulGradX(&enc, diq.slice, self.params.w.indexer_w_q.?.slice, d_enc_states[top_lvl].slice, total_top, d_idx, d_model, true);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradX(&enc, dik.slice, self.params.w.indexer_w_k.?.slice, d_enc_states[top_lvl].slice, total_top, d_idx, d_model, true);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_indexer_dx");
            }
        }

        // B5. Bottom-up encoder backward (`lvl = L - 1 .. 0`)
        var enc_lvl_rev: usize = num_levels;
        while (enc_lvl_rev > 0) {
            enc_lvl_rev -= 1;
            const lvl = enc_lvl_rev;
            const l = lvl + 1;
            const q_l = q_counts[l];
            if (q_l == 0) continue;

            const c_l = cfg.chunk_sizes[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const total_chunks = batch_size * q_l;
            const prev_q = q_counts[l - 1];

            const d_agg = SharedView{
                .slice = d_local_out.slice,
                .data = d_local_out.data[0 .. total_chunks * d_model],
            };
            @memset(d_agg.data, 0.0);

            if (lvl == top_lvl and cfg.top_encoder_loops > 1) {
                try self.batchedLoopedTopEncoderBackwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    &self.params.g.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    mask.enc_layer_mask[lvl],
                    mask.enc_final_norm[lvl],
                    mask.top_enc_loop,
                    level_caches[lvl].agg_summaries,
                    &level_caches[lvl].enc_stack_cache.?,
                    &level_caches[lvl].enc_loop_cache.?,
                    d_enc_states[lvl],
                    d_agg,
                    dh,
                    d_ffn_hidden,
                    d_gate,
                    d_up,
                    d_normed,
                    d_ctx,
                    dot_pd_scratch,
                    dq,
                    dk,
                    dv,
                    bf16_a,
                    bf16_b,
                    bf16_c,
                    bf16_x,
                );
            } else {
                try self.batchedStackBackwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    &self.params.g.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    mask.enc_layer_mask[lvl],
                    mask.enc_final_norm[lvl],
                    &level_caches[lvl].enc_stack_cache.?,
                    d_enc_states[lvl],
                    d_agg,
                    dh,
                    d_ffn_hidden,
                    d_gate,
                    d_up,
                    d_normed,
                    d_ctx,
                    dot_pd_scratch,
                    dq,
                    dk,
                    dv,
                    bf16_a,
                    bf16_b,
                    bf16_c,
                    bf16_x,
                );
            }

            const d_prev_enc: SharedView = if (lvl == 0) d_enc_token_inputs else d_enc_states[lvl - 1];
            const c_cache = &level_caches[lvl].chunker_cache;
            const d_chunk_in = SharedView{
                .slice = d_chunk_in_buf.slice,
                .data = d_chunk_in_buf.data[0 .. total_chunks * flat_in],
            };
            @memset(d_chunk_in.data, 0.0);

            const chunk_train = mask.chunker[lvl];
            switch (self.params.w.levels[lvl].chunker) {
                .concat => {
                    @memcpy(d_chunk_in.data, d_agg.data);
                },
                .rmsnorm_linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.rmsnorm_linear;
                    const d_c_normed = SharedView{
                        .slice = d_u_buf.slice,
                        .data = d_u_buf.data[0 .. total_chunks * flat_in],
                    };
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_agg.slice, ba, total_chunks * d_model);
                        if (chunk_train) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, c_cache.aux.?.slice, bx, total_chunks * flat_in);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, d_c_normed.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_c_normed.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.aux.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeRmsNormBwdOptionalWeight(
                        &enc,
                        c_cache.packed_in.?.slice,
                        cw.norm_weight.slice,
                        c_cache.inv_rms.?.slice,
                        d_c_normed.slice,
                        d_chunk_in.slice,
                        if (chunk_train) cg.norm_weight.slice else null,
                        total_chunks,
                        flat_in,
                        false,
                        true,
                    );
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_chunker");
                },
                .pos_linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.pos_linear;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_agg.slice, ba, total_chunks * d_model);
                        if (chunk_train) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, c_cache.aux.?.slice, bx, total_chunks * flat_in);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.aux.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_chunker");
                    if (chunk_train) {
                        for (0..total_chunks) |g| {
                            const base = g * flat_in;
                            for (0..flat_in) |k| cg.pos_emb.data[k] += d_chunk_in.data[base + k];
                        }
                    }
                },
                .linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.linear;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_agg.slice, ba, total_chunks * d_model);
                        if (chunk_train) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, c_cache.packed_in.?.slice, bx, total_chunks * flat_in);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.packed_in.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_bwd_chunker");
                },
            }

            // Skip propagating into lower encoder states when `chunker[top_lvl]` consumed stop-grad `X_hat^(L-1)`.
            if (!(scheduled_active and lvl == top_lvl)) {
                const is_contiguous = (prev_q == q_l * c_l);
                if (is_contiguous) {
                    for (d_prev_enc.data[0 .. total_chunks * flat_in], d_chunk_in.data) |*dv_e, sv_e| dv_e.* += sv_e;
                } else {
                    const prev_seq_floats = prev_q * d_in;
                    const used_seq_floats = q_l * flat_in;
                    for (0..batch_size) |b| {
                        const dst = d_prev_enc.data[b * prev_seq_floats ..][0..used_seq_floats];
                        const src = d_chunk_in.data[b * used_seq_floats ..][0..used_seq_floats];
                        for (dst, src) |*dv_e, sv_e| dv_e.* += sv_e;
                    }
                }
            }
        }

        // B6. Masked embedding lookup backward directly on unified memory
        if (mask.enc_embed) {
            const g_enc_emb = self.params.g.enc_embed.data;
            for (batch_tokens, 0..) |toks, b| {
                for (toks, 0..) |tok, p| {
                    const row_idx = b * seq_len + p;
                    const enc_dst = g_enc_emb[@as(usize, tok) * cfg.d_0_enc ..][0..cfg.d_0_enc];
                    const enc_src = d_enc_token_inputs.data[row_idx * cfg.d_0_enc ..][0..cfg.d_0_enc];
                    for (enc_dst, enc_src) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            }
        }
        if (mask.dec_embed) {
            const g_dec_emb = self.params.g.dec_embed.data;
            for (batch_tokens, 0..) |toks, b| {
                for (toks, 0..) |tok, p| {
                    const row_idx = b * seq_len + p;
                    const dec_dst = g_dec_emb[@as(usize, tok) * d_0_dec ..][0..d_0_dec];
                    const dec_src = d_dec_token_inputs.data[row_idx * d_0_dec ..][0..d_0_dec];
                    for (dec_dst, dec_src) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            }
        }

        return .{
            .token_nll = mean_nll,
            .kl_loss = mean_kl,
            .rec_loss = rec_loss,
            .valid_targets = total_targets,
            .indexer_needle_loss = idx_needle_loss_mean,
            .indexer_prose_loss = idx_prose_loss_mean,
            .indexer_needle_hit = idx_needle_hit_rate,
            .indexer_needle_count = idx_needle_count,
            .moe_lb_loss = moe_lb_loss_mean,
            .moe_entropy = moe_entropy_mean,
        };
    }

    /// Evaluates held-out token-only NLL, PPL (`exp(token_nll)`), and `L_rec` on Metal GPU.
    pub fn evalWindowsMetal(
        self: *MetalDistillEngine,
        windows: []const []const u32,
        loss_cfg: LossConfig,
        eval_batch_size: usize,
    ) Error!training.EvalMetrics {
        return self.evalWindowsMetalWithOptions(windows, loss_cfg, eval_batch_size, false);
    }

    /// Evaluates held-out token-only NLL, PPL, and `L_rec` with optional coarse-prefix ablation (`conv[1]` zeroed).
    pub fn evalWindowsMetalWithOptions(
        self: *MetalDistillEngine,
        windows: []const []const u32,
        loss_cfg: LossConfig,
        eval_batch_size: usize,
        zero_coarse_prefix_lvl0: bool,
    ) Error!training.EvalMetrics {
        return self.evalWindowsMetalWithRecall(windows, loss_cfg, eval_batch_size, zero_coarse_prefix_lvl0, null);
    }

    pub fn evalWindowsMetalWithRecall(
        self: *MetalDistillEngine,
        windows: []const []const u32,
        loss_cfg: LossConfig,
        eval_batch_size: usize,
        zero_coarse_prefix_lvl0: bool,
        sparse_recall_k_override: ?u32,
    ) Error!training.EvalMetrics {
        if (windows.len == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const bs = @max(eval_batch_size, 1);
        const dummy_mask = TrainableMask{};
        const d_cfg = DistillLossConfig{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .temperature = 1.0,
            .loss_cfg = loss_cfg,
        };

        var total_nll: f64 = 0.0;
        var total_rec: f64 = 0.0;
        var total_moe_lb: f64 = 0.0;
        var total_moe_ent: f64 = 0.0;
        var total_targets: usize = 0;

        var idx: usize = 0;
        while (idx < windows.len) {
            const end = @min(idx + bs, windows.len);
            const slice = windows[idx..end];
            const res = try self.forwardBackwardBatchDistillEx(
                slice,
                &dummy_mask,
                .none,
                d_cfg,
                0.0,
                false,
                .{
                    .zero_coarse_prefix_lvl0 = zero_coarse_prefix_lvl0,
                    .sparse_recall_top_k_override = sparse_recall_k_override,
                },
            );
            const w_f: f64 = @floatFromInt(res.valid_targets);
            const b_f: f64 = @floatFromInt(slice.len);
            total_nll += res.token_nll * w_f;
            total_rec += res.rec_loss * b_f;
            total_moe_lb += res.moe_lb_loss * b_f;
            total_moe_ent += res.moe_entropy * b_f;
            total_targets += res.valid_targets;
            idx = end;
        }
        self.last_moe_lb_loss = total_moe_lb / @as(f64, @floatFromInt(windows.len));
        self.last_moe_entropy = total_moe_ent / @as(f64, @floatFromInt(windows.len));

        if (total_targets == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
        return .{
            .token_nll = mean_nll,
            .perplexity = @exp(mean_nll),
            .rec_loss = total_rec / @as(f64, @floatFromInt(windows.len)),
            .total_targets = total_targets,
        };
    }

    /// Stage-0 MOHAWK-style direct teacher hidden-state alignment forward + backward on Metal GPU!
    /// Matches `dec[1]` pre-`lm_head` hidden states onto `teacher_h.h_final` (Convention P: `p` vs `p-1`)
    /// plus optional chunk-boundary intermediate stack taps (`enc[1]`, `enc[2]`, `dec[2]`) + `alpha * L_rec`.
    /// Completely SKIPS `[B*T, 49152]` `lm_head` forward, 49K softmax/KL, and `lm_head` backward!
    pub fn forwardBackwardBatchHiddenAlign(
        self: *MetalDistillEngine,
        batch_tokens: []const []const u32,
        mask: *const TrainableMask,
        teacher_h: TeacherHiddenBatch,
        cfg_loss: HiddenAlignLossConfig,
        loss_scale: f32,
        do_backward: bool,
    ) Error!HiddenAlignMetrics {
        if (batch_tokens.len == 0) return error.EmptyBatch;
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        if (seq_len < 2) return error.InsufficientTokens;
        for (batch_tokens[1..]) |toks| {
            if (toks.len != seq_len) return error.MismatchedSequenceLength;
        }

        const cfg = &self.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const vocab_size = cfg.vocab_size;
        const stack_cfg = StackConfig.fromPhoton(cfg);

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
        q_counts[0] = seq_len;
        n_counts[0] = seq_len;
        for (1..num_levels + 1) |l| {
            const stride = try cfg.cumStride(l);
            q_counts[l] = seq_len / stride;
            n_counts[l] = (seq_len + stride - 1) / stride;
        }

        const use_bf16 = (self.precision == .bf16_nax and self.params.w_bf16 != null);
        const effective_recall_k: u32 = cfg.sparse_recall_top_k;
        const meta_stride_top = try cfg.cumStride(num_levels);
        const recall_num_metas = ((seq_len - 2) / meta_stride_top) + 1;
        const recall_max_elig: usize = if (cfg.local_swa_window > 0 and effective_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(recall_num_metas - 1, meta_stride_top, cfg.local_swa_window)
        else
            0;
        const use_sparse_recall = recall_max_elig > 0;

        // include_lm_head = false -> ZERO logits / d_logits / bf16_d_logits GPU memory!
        const sizes = try computeRequiredArenaBytes(cfg, batch_size, seq_len, 0, use_bf16, false);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes + 4 * batch_size * seq_len * @sizeOf(f32));
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + @as(usize, cfg.top_encoder_loops) + 1) * cfg.n_layers);

        // 1. Embeddings into unified memory
        const enc_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
        const dec_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * d_0_dec);
        for (batch_tokens, 0..) |toks, b| {
            try photon.ops.embedLookup(
                toks,
                self.params.w.enc_embed.data,
                vocab_size,
                cfg.d_0_enc,
                enc_token_inputs.data[b * seq_len * cfg.d_0_enc ..][0 .. seq_len * cfg.d_0_enc],
            );
            try photon.ops.embedLookup(
                toks,
                self.params.w.dec_embed.data,
                vocab_size,
                d_0_dec,
                dec_token_inputs.data[b * seq_len * d_0_dec ..][0 .. seq_len * d_0_dec],
            );
        }

        self.scratch_arena.reset();
        var max_stack_rows: usize = 0;
        var max_fwd_chunk_flat: usize = 0;
        var max_fwd_conv_in: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const n_child = n_counts[l - 1];
            const q_l = q_counts[l];
            if (batch_size * q_l > max_stack_rows) max_stack_rows = batch_size * q_l;
            const c_flat = batch_size * q_l * c_l * cfg.chunkerInputDim(lvl);
            if (c_flat > max_fwd_chunk_flat) max_fwd_chunk_flat = c_flat;
            const conv_in = batch_size * n_counts[l] * d_model;
            if (conv_in > max_fwd_conv_in) max_fwd_conv_in = conv_in;
            const full_chunks = n_child / c_l;
            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
                if (use_sparse_recall) {
                    const rr = batch_size * recall_max_elig * meta_stride_top;
                    if (rr > max_stack_rows) max_stack_rows = rr;
                }
            } else {
                if (full_chunks > 0) {
                    const r = batch_size * full_chunks * (r_l + c_l - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
                const tail_m = n_child - full_chunks * c_l;
                if (tail_m > 0) {
                    const r = batch_size * (r_l + tail_m - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
            }
        }
        const fwd_sub_out = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_dim_f = cfg.n_heads * cfg.head_dim;
            const max_ff_f = @max(cfg.d_ff, @as(usize, @intCast(cfg.moe_intermediate_size)));
            const max_elems = @max(
                max_stack_rows * @max(d_model, @max(q_dim_f, max_ff_f)),
                @max(max_fwd_chunk_flat, @max(max_fwd_conv_in, batch_size * seq_len * d_0_dec)),
            );
            break :blk self.scratch_arena.allocU16s(max_elems);
        } else null;

        var level_caches: [MAX_LEVELS]BatchedLevelCache = undefined;
        var lc_loop_init: usize = 0;
        defer {
            for (0..lc_loop_init) |li| {
                if (level_caches[li].enc_loop_cache) |*elc| elc.deinit();
            }
        }
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const q_l = q_counts[l];
            const n_l = n_counts[l];
            const n_child = n_counts[l - 1];

            level_caches[lvl] = .{
                .agg_summaries = self.act_arena.allocFloats(batch_size * q_l * d_model),
                .enc_states = self.act_arena.allocFloats(batch_size * q_l * d_model),
                .chunker_cache = .{ .num_chunks = 0, .flat_in = 0 },
                .enc_stack_cache = null,
                .enc_loop_cache = null,
                .conv_prefixes = self.act_arena.allocFloats(batch_size * n_l * r_l * d_dec),
                .dec_reconstructions = self.act_arena.allocFloats(batch_size * n_child * d_dec),
                .dec_full_cache = null,
                .dec_tail_cache = null,
                .dec_full_in = null,
                .dec_full_out = null,
                .dec_tail_in = null,
                .dec_tail_out = null,
            };
            lc_loop_init += 1;
        }

        // 2. Bottom-up encoding
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const q_l = q_counts[l];
            if (q_l == 0) continue;

            const c_l = cfg.chunk_sizes[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const prev_q = q_counts[l - 1];
            const total_chunks = batch_size * q_l;

            const prev_enc: SharedView = if (lvl == 0) enc_token_inputs else level_caches[lvl - 1].enc_states;
            const packed_in = self.act_arena.allocFloats(total_chunks * flat_in);
            const is_contiguous = (prev_q == q_l * c_l);
            if (is_contiguous) {
                @memcpy(packed_in.data, prev_enc.data[0 .. total_chunks * flat_in]);
            } else {
                const prev_seq_floats = prev_q * d_in;
                const used_seq_floats = q_l * flat_in;
                for (0..batch_size) |b| {
                    @memcpy(
                        packed_in.data[b * used_seq_floats ..][0..used_seq_floats],
                        prev_enc.data[b * prev_seq_floats ..][0..used_seq_floats],
                    );
                }
            }

            var c_cache = BatchedChunkerCache{
                .num_chunks = total_chunks,
                .flat_in = flat_in,
                .packed_in = packed_in,
            };

            switch (self.params.w.levels[lvl].chunker) {
                .concat => {
                    @memcpy(level_caches[lvl].agg_summaries.data, packed_in.data);
                },
                .rmsnorm_linear => |cw| {
                    const normed = self.act_arena.allocFloats(total_chunks * flat_in);
                    const inv_rms = self.act_arena.allocFloats(total_chunks);
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, packed_in.slice, cw.norm_weight.slice, normed.slice, inv_rms.slice, total_chunks, flat_in, cfg.norm_eps);
                    enc.memoryBarrier();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, normed.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_fwd_chunker");
                    c_cache.aux = normed;
                    c_cache.inv_rms = inv_rms;
                },
                .pos_linear => |cw| {
                    const shifted = self.act_arena.allocFloats(total_chunks * flat_in);
                    for (0..total_chunks) |g| {
                        const base = g * flat_in;
                        for (0..flat_in) |k| shifted.data[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                    }
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, shifted.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, shifted.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_fwd_chunker");
                    c_cache.aux = shifted;
                },
                .linear => |cw| {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, packed_in.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, packed_in.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_fwd_chunker");
                },
            }
            level_caches[lvl].chunker_cache = c_cache;

            const save_enc_probs = do_backward or (lvl == top_lvl and use_sparse_recall and cfg.lightning_indexer_dim == 0);
            if (lvl == top_lvl and cfg.top_encoder_loops > 1) {
                level_caches[lvl].enc_loop_cache = try self.batchedLoopedTopEncoderForwardGpu(
                    stack_cfg,
                    cfg.top_encoder_loops,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    level_caches[lvl].agg_summaries,
                    batch_size,
                    q_l,
                    level_caches[lvl].enc_states,
                    fwd_sub_out,
                    fwd_act_bf16,
                    save_enc_probs,
                    &level_caches[lvl].enc_stack_cache,
                );
            } else {
                level_caches[lvl].enc_stack_cache = try self.batchedStackForwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    level_caches[lvl].agg_summaries,
                    batch_size,
                    q_l,
                    0,
                    level_caches[lvl].enc_states,
                    fwd_sub_out,
                    fwd_act_bf16,
                    save_enc_probs,
                );
            }
        }

        // 3. Top-level causal shift
        const n_top = n_counts[num_levels];
        const q_top = q_counts[num_levels];
        const top_shifted_latents = self.act_arena.allocFloats(batch_size * n_top * d_model);
        for (0..batch_size) |b| {
            const dst = top_shifted_latents.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (self.params.w.start_latent) |sl| {
                @memcpy(dst[0..d_model], sl.data);
            } else {
                @memset(dst[0..d_model], 0.0);
            }
            if (n_top > 1) {
                const src = level_caches[top_lvl].enc_states.data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                @memcpy(dst[d_model .. n_top * d_model], src);
            }
        }

        // 3b. Optional Lightning Indexer projections (Q_idx, K_idx) for Stage-0 routing (ADR-0007)
        const use_lightning_indexer = cfg.lightning_indexer_dim > 0 and q_top > 0;
        var idx_q_view: ?SharedView = null;
        var idx_k_view: ?SharedView = null;
        if (use_lightning_indexer) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const total_top = batch_size * q_top;
            const iq = self.act_arena.allocFloats(total_top * d_idx);
            const ik = self.act_arena.allocFloats(total_top * d_idx);
            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_q.?.slice, null, iq.slice, total_top, d_idx, d_model);
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_k.?.slice, null, ik.slice, total_top, d_idx, d_model);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_fwd_indexer");
            }
            idx_q_view = iq;
            idx_k_view = ik;
        }

        var recall_mat_cache: ?BatchedStackCache = null;
        var recall_meta_opt: ?SwaRecallMeta = null;

        // 4. Top-down tree-aligned recursive decoding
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

            const cond_latents: SharedView = if (lvl == top_lvl)
                top_shifted_latents
            else
                level_caches[lvl + 1].dec_reconstructions;

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ab = fwd_act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, cond_latents.slice, ab, batch_size * n_curr * d_model);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(
                        &enc,
                        ab,
                        self.params.w_bf16.?.levels[lvl].converter_weight.slice,
                        self.params.w.levels[lvl].converter.bias.slice,
                        level_caches[lvl].conv_prefixes.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                    );
                } else {
                    try self.train_kernels.encodeMatmul(
                        &enc,
                        cond_latents.slice,
                        self.params.w.levels[lvl].converter.weight.slice,
                        self.params.w.levels[lvl].converter.bias.slice,
                        level_caches[lvl].conv_prefixes.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                    );
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_fwd_converter");
            }

            const hist_stream: SharedView = if (lvl == 0) dec_token_inputs else level_caches[lvl - 1].enc_states;
            const hist_seq_len = if (lvl == 0) seq_len else q_counts[l - 1];
            const full_chunks = n_child / c_l;
            const tail_m = n_child - full_chunks * c_l;

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const k_blk: usize = @intCast(effective_recall_k);
                const sw = SwaAttnShape{
                    .num_chunks = num_active_chunks,
                    .prefix_len = r_l,
                    .chunk_size = c_l,
                    .num_tokens = num_tokens,
                    .swa_window = cfg.local_swa_window,
                    .recall_max_keys = if (use_sparse_recall) k_blk * meta_stride_top else 0,
                };
                const pref_rows = num_active_chunks * r_l;
                const seq_rows = sw.seqRows();
                const dec_in = self.act_arena.allocFloats(batch_size * seq_rows * d_dec);
                const dec_out = self.act_arena.allocFloats(batch_size * seq_rows * d_dec);

                for (0..batch_size) |b| {
                    const dst = dec_in.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const conv_src = level_caches[0].conv_prefixes.data[b * n_curr * r_l * d_dec ..][0 .. pref_rows * d_dec];
                    @memcpy(dst[0 .. pref_rows * d_dec], conv_src);
                    const tok_src = dec_token_inputs.data[b * seq_len * d_dec ..][0 .. num_tokens * d_dec];
                    @memcpy(dst[pref_rows * d_dec .. seq_rows * d_dec], tok_src);
                }

                if (use_sparse_recall) {
                    const sel_counts = self.act_arena.allocU32s(batch_size * recall_num_metas);
                    const sel_blocks = self.act_arena.allocU32s(batch_size * recall_num_metas * k_blk);
                    @memset(sel_counts.data, 0);
                    @memset(sel_blocks.data, 0);

                    const avg_row = try self.allocator.alloc(f32, q_top);
                    defer self.allocator.free(avg_row);

                    if (use_lightning_indexer) {
                        const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                        const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                        const d_h_idx: usize = d_idx / h_idx;
                        const iq_data = idx_q_view.?.data;
                        const ik_data = idx_k_view.?.data;
                        const wh_data = self.params.w.indexer_w_head.?.data;
                        for (0..batch_size) |b| {
                            const k_seq = ik_data[b * q_top * d_idx ..][0 .. q_top * d_idx];
                            for (1..recall_num_metas) |g| {
                                const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride_top, cfg.local_swa_window);
                                if (elig == 0) continue;
                                const q_pos = g - 1;
                                const q_vec = iq_data[(b * q_top + q_pos) * d_idx ..][0..d_idx];
                                photon.ops.lightningIndexerScoresRow(q_vec, k_seq, wh_data, elig, h_idx, d_h_idx, avg_row[0..elig]);
                                const dst_blk = sel_blocks.data[(b * recall_num_metas + g) * k_blk ..][0..k_blk];
                                sel_counts.data[b * recall_num_metas + g] = @intCast(
                                    photon.ops.selectTopKRecallBlocks(avg_row[0..elig], elig, k_blk, dst_blk),
                                );
                            }
                        }
                    } else {
                        const enc_last_probs: []const f32 = if (level_caches[top_lvl].enc_loop_cache) |*elc|
                            elc.loop_caches[elc.loop_caches.len - 1].layers[cfg.n_layers - 1].attn_probs.data
                        else
                            level_caches[top_lvl].enc_stack_cache.?.layers[cfg.n_layers - 1].attn_probs.data;
                        const tri_per_head = q_top * (q_top + 1) / 2;
                        const inv_heads: f32 = 1.0 / @as(f32, @floatFromInt(cfg.n_heads));

                        for (0..batch_size) |b| {
                            for (1..recall_num_metas) |g| {
                                const elig = photon.ops.eligibleRecallBlockCount(g, meta_stride_top, cfg.local_swa_window);
                                if (elig == 0) continue;
                                const q_pos = g - 1;
                                const row_tri_off = q_pos * (q_pos + 1) / 2;
                                @memset(avg_row[0..elig], 0.0);
                                for (0..cfg.n_heads) |hd| {
                                    const head_base = (b * cfg.n_heads + hd) * tri_per_head + row_tri_off;
                                    for (0..elig) |m| {
                                        avg_row[m] += enc_last_probs[head_base + m];
                                    }
                                }
                                for (0..elig) |m| avg_row[m] *= inv_heads;
                                const dst_blk = sel_blocks.data[(b * recall_num_metas + g) * k_blk ..][0..k_blk];
                                sel_counts.data[b * recall_num_metas + g] = @intCast(
                                    photon.ops.selectTopKRecallBlocks(avg_row[0..elig], elig, k_blk, dst_blk),
                                );
                            }
                        }
                    }

                    const recall_seq_rows = recall_max_elig * meta_stride_top;
                    const recall_embs = self.act_arena.allocFloats(batch_size * recall_seq_rows * d_dec);
                    const recall_out = self.act_arena.allocFloats(batch_size * recall_seq_rows * d_dec);
                    for (0..batch_size) |b| {
                        @memcpy(
                            recall_embs.data[b * recall_seq_rows * d_dec ..][0 .. recall_seq_rows * d_dec],
                            dec_token_inputs.data[b * seq_len * d_dec ..][0 .. recall_seq_rows * d_dec],
                        );
                    }

                    recall_mat_cache = try self.batchedStackForwardGpuInternal(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        recall_embs,
                        batch_size * recall_max_elig,
                        meta_stride_top,
                        0,
                        null,
                        null,
                        RecallRopeShape{
                            .num_seqs = batch_size,
                            .num_blocks = recall_max_elig,
                            .block_len = meta_stride_top,
                            .rope_base = r_l,
                        },
                        null,
                        recall_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        do_backward,
                    );
                    recall_meta_opt = .{
                        .meta_stride = meta_stride_top,
                        .num_metas = recall_num_metas,
                        .max_k = k_blk,
                        .max_elig_blocks = recall_max_elig,
                        .recall_cache = &recall_mat_cache.?,
                        .meta_sel_counts = sel_counts,
                        .meta_sel_blocks = sel_blocks,
                    };
                    self.last_recall_sel_counts = sel_counts;
                    self.last_recall_sel_blocks = sel_blocks;
                    self.last_recall_num_metas = recall_num_metas;
                    self.last_recall_max_k = k_blk;
                }

                level_caches[0].dec_full_in = dec_in;
                level_caches[0].dec_full_out = dec_out;
                level_caches[0].dec_full_cache = try self.batchedStackForwardGpuInternal(
                    stack_cfg,
                    &self.params.w.levels[0].decoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                    dec_in,
                    batch_size,
                    seq_rows,
                    0,
                    sw,
                    recall_meta_opt,
                    null,
                    null,
                    dec_out,
                    fwd_sub_out,
                    fwd_act_bf16,
                    do_backward,
                );

                for (0..batch_size) |b| {
                    const src = dec_out.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const dst = level_caches[0].dec_reconstructions.data[b * seq_len * d_dec ..][0 .. seq_len * d_dec];
                    @memcpy(dst[0..d_dec], src[(r_l - 1) * d_dec .. r_l * d_dec]);
                    @memcpy(dst[d_dec .. seq_len * d_dec], src[pref_rows * d_dec .. seq_rows * d_dec]);
                }
            } else {
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const total_chunks = batch_size * full_chunks;
                    const dec_in = self.act_arena.allocFloats(total_chunks * local_len * d_dec);
                    const dec_out = self.act_arena.allocFloats(total_chunks * local_len * d_dec);

                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const dst = dec_in.data[chunk_idx * local_len * d_dec ..][0 .. local_len * d_dec];
                            const conv_idx = b * n_curr + g0;
                            const prefix_g = level_caches[lvl].conv_prefixes.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec];
                            @memcpy(dst[0 .. r_l * d_dec], prefix_g);
                            if (c_l > 1) {
                                const base = b * hist_seq_len + g0 * c_l;
                                @memcpy(
                                    dst[r_l * d_dec .. local_len * d_dec],
                                    hist_stream.data[base * d_dec .. (base + c_l - 1) * d_dec],
                                );
                            }
                        }
                    }

                    level_caches[lvl].dec_full_in = dec_in;
                    level_caches[lvl].dec_full_out = dec_out;
                    level_caches[lvl].dec_full_cache = try self.batchedStackForwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        dec_in,
                        total_chunks,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        do_backward,
                    );

                    const start_off = (r_l - 1) * d_dec;
                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const src = dec_out.data[chunk_idx * local_len * d_dec + start_off ..][0 .. c_l * d_dec];
                            const dst_base = (b * n_child + g0 * c_l) * d_dec;
                            @memcpy(level_caches[lvl].dec_reconstructions.data[dst_base..][0 .. c_l * d_dec], src);
                        }
                    }
                }

                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const dec_in = self.act_arena.allocFloats(batch_size * local_len * d_dec);
                    const dec_out = self.act_arena.allocFloats(batch_size * local_len * d_dec);
                    const g0 = full_chunks;

                    for (0..batch_size) |b| {
                        const dst = dec_in.data[b * local_len * d_dec ..][0 .. local_len * d_dec];
                        const conv_idx = b * n_curr + g0;
                        const prefix_g = level_caches[lvl].conv_prefixes.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec];
                        @memcpy(dst[0 .. r_l * d_dec], prefix_g);
                        if (tail_m > 1) {
                            const base = b * hist_seq_len + g0 * c_l;
                            @memcpy(
                                dst[r_l * d_dec .. local_len * d_dec],
                                hist_stream.data[base * d_dec .. (base + tail_m - 1) * d_dec],
                            );
                        }
                    }

                    level_caches[lvl].dec_tail_in = dec_in;
                    level_caches[lvl].dec_tail_out = dec_out;
                    level_caches[lvl].dec_tail_cache = try self.batchedStackForwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        dec_in,
                        batch_size,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        do_backward,
                    );

                    const start_off = (r_l - 1) * d_dec;
                    for (0..batch_size) |b| {
                        const src = dec_out.data[b * local_len * d_dec + start_off ..][0 .. tail_m * d_dec];
                        const dst_base = (b * n_child + g0 * c_l) * d_dec;
                        @memcpy(level_caches[lvl].dec_reconstructions.data[dst_base..][0 .. tail_m * d_dec], src);
                    }
                }
            }
        }

        // 5. Allocate gradient accumulators + GPU hidden-state alignment loss (NO lm_head!)
        const d_enc_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
        const d_dec_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * d_0_dec);
        const d_top_shifted_latents = self.act_arena.allocFloats(batch_size * n_top * d_model);
        @memset(d_enc_token_inputs.data, 0.0);
        @memset(d_dec_token_inputs.data, 0.0);
        @memset(d_top_shifted_latents.data, 0.0);

        var d_dec_recs: [MAX_LEVELS]SharedView = undefined;
        var d_enc_states: [MAX_LEVELS]SharedView = undefined;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const d_dec = cfg.decoderDimAt(lvl);
            d_dec_recs[lvl] = self.act_arena.allocFloats(batch_size * n_counts[l - 1] * d_dec);
            d_enc_states[lvl] = self.act_arena.allocFloats(batch_size * q_counts[l] * d_model);
            @memset(d_dec_recs[lvl].data, 0.0);
            @memset(d_enc_states[lvl].data, 0.0);
        }

        const row_mse_final = self.act_arena.allocFloats(batch_size * seq_len);
        const row_cos_final = self.act_arena.allocFloats(batch_size * seq_len);
        const row_mse_e1 = self.act_arena.allocFloats(@max(batch_size * q_counts[1], 1));
        const row_cos_e1 = self.act_arena.allocFloats(@max(batch_size * q_counts[1], 1));
        const row_mse_e2 = self.act_arena.allocFloats(if (num_levels >= 2) @max(batch_size * q_counts[2], 1) else 1);
        const row_cos_e2 = self.act_arena.allocFloats(if (num_levels >= 2) @max(batch_size * q_counts[2], 1) else 1);
        const row_mse_d2 = self.act_arena.allocFloats(if (num_levels >= 2) @max(batch_size * n_counts[1], 1) else 1);
        const row_cos_d2 = self.act_arena.allocFloats(if (num_levels >= 2) @max(batch_size * n_counts[1], 1) else 1);

        const num_targets_per_seq = seq_len - 1;
        const primary_grad_scale: f32 = loss_scale / @as(f32, @floatFromInt(num_targets_per_seq));

        const use_e1 = (teacher_h.h_e1 != null and cfg_loss.aux_enc1_weight > 0.0 and q_counts[1] > 0);
        const use_e2 = (num_levels >= 2 and teacher_h.h_e2 != null and cfg_loss.aux_enc2_weight > 0.0 and q_counts[2] > 0);
        const use_d2 = (num_levels >= 2 and teacher_h.h_d2 != null and cfg_loss.aux_dec2_weight > 0.0 and n_counts[1] > 1);

        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            // Primary dec[1] vs H_t[final] (Convention P: p in 1..T-1 vs t_pos = p - 1)
            try self.train_kernels.encodeHiddenMseCosineLoss(
                &enc,
                level_caches[0].dec_reconstructions.slice,
                teacher_h.h_final.slice,
                d_dec_recs[0].slice,
                row_mse_final.slice,
                row_cos_final.slice,
                batch_size,
                seq_len,
                seq_len,
                seq_len,
                1,
                1,
                -1,
                d_0_dec,
                cfg_loss.w_mse,
                cfg_loss.w_cos,
                primary_grad_scale,
                cfg_loss.eps,
                do_backward,
                false,
            );

            // Intermediate enc[1] vs H_t[e1] at chunk ends (g+1)*C_1 - 1
            if (use_e1) {
                const c1 = cfg.chunk_sizes[0];
                const sc = loss_scale * cfg_loss.aux_enc1_weight / @as(f32, @floatFromInt(q_counts[1]));
                try self.train_kernels.encodeHiddenMseCosineLoss(
                    &enc,
                    level_caches[0].enc_states.slice,
                    teacher_h.h_e1.?.slice,
                    d_enc_states[0].slice,
                    row_mse_e1.slice,
                    row_cos_e1.slice,
                    batch_size,
                    q_counts[1],
                    seq_len,
                    q_counts[1],
                    0,
                    c1,
                    @as(i32, @intCast(c1)) - 1,
                    d_model,
                    cfg_loss.aux_w_mse,
                    cfg_loss.aux_w_cos,
                    sc,
                    cfg_loss.eps,
                    do_backward,
                    true,
                );
            }

            // Intermediate enc[2] vs H_t[e2] at meta-chunk ends (g+1)*C_1*C_2 - 1
            if (use_e2) {
                const stride2 = cfg.chunk_sizes[0] * cfg.chunk_sizes[1];
                const sc = loss_scale * cfg_loss.aux_enc2_weight / @as(f32, @floatFromInt(q_counts[2]));
                try self.train_kernels.encodeHiddenMseCosineLoss(
                    &enc,
                    level_caches[1].enc_states.slice,
                    teacher_h.h_e2.?.slice,
                    d_enc_states[1].slice,
                    row_mse_e2.slice,
                    row_cos_e2.slice,
                    batch_size,
                    q_counts[2],
                    seq_len,
                    q_counts[2],
                    0,
                    stride2,
                    @as(i32, @intCast(stride2)) - 1,
                    d_model,
                    cfg_loss.aux_w_mse,
                    cfg_loss.aux_w_cos,
                    sc,
                    cfg_loss.eps,
                    do_backward,
                    true,
                );
            }

            // Intermediate dec[2] vs H_t[d2] at g*C_1 - 1 (start_pos = 1, strictly causal!)
            if (use_d2) {
                const c1 = cfg.chunk_sizes[0];
                const sc = loss_scale * cfg_loss.aux_dec2_weight / @as(f32, @floatFromInt(n_counts[1] - 1));
                try self.train_kernels.encodeHiddenMseCosineLoss(
                    &enc,
                    level_caches[1].dec_reconstructions.slice,
                    teacher_h.h_d2.?.slice,
                    d_dec_recs[1].slice,
                    row_mse_d2.slice,
                    row_cos_d2.slice,
                    batch_size,
                    n_counts[1],
                    seq_len,
                    n_counts[1],
                    1,
                    c1,
                    -1,
                    d_model,
                    cfg_loss.aux_w_mse,
                    cfg_loss.aux_w_cos,
                    sc,
                    cfg_loss.eps,
                    do_backward,
                    true,
                );
            }

            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_hidden_loss");
        }

        // Reduce tiny scalar per-row MSE & cosine distance on CPU
        var mse_sum: f64 = 0.0;
        var cos_sum: f64 = 0.0;
        for (0..batch_size) |b| {
            for (1..seq_len) |p| {
                const idx = b * seq_len + p;
                mse_sum += @as(f64, @floatCast(row_mse_final.data[idx]));
                cos_sum += @as(f64, @floatCast(row_cos_final.data[idx]));
            }
        }
        const total_targets = batch_size * num_targets_per_seq;
        const final_mse = mse_sum / @as(f64, @floatFromInt(total_targets));
        const final_cos_dist = cos_sum / @as(f64, @floatFromInt(total_targets));

        var aux_loss: f64 = 0.0;
        if (use_e1) {
            var s: f64 = 0.0;
            const n = batch_size * q_counts[1];
            for (0..n) |i| {
                s += @as(f64, @floatCast(cfg_loss.aux_w_mse)) * @as(f64, @floatCast(row_mse_e1.data[i])) +
                    @as(f64, @floatCast(cfg_loss.aux_w_cos)) * @as(f64, @floatCast(row_cos_e1.data[i]));
            }
            aux_loss += @as(f64, @floatCast(cfg_loss.aux_enc1_weight)) * (s / @as(f64, @floatFromInt(n)));
        }
        if (use_e2) {
            var s: f64 = 0.0;
            const n = batch_size * q_counts[2];
            for (0..n) |i| {
                s += @as(f64, @floatCast(cfg_loss.aux_w_mse)) * @as(f64, @floatCast(row_mse_e2.data[i])) +
                    @as(f64, @floatCast(cfg_loss.aux_w_cos)) * @as(f64, @floatCast(row_cos_e2.data[i]));
            }
            aux_loss += @as(f64, @floatCast(cfg_loss.aux_enc2_weight)) * (s / @as(f64, @floatFromInt(n)));
        }
        if (use_d2) {
            var s: f64 = 0.0;
            const n1 = n_counts[1];
            for (0..batch_size) |b| {
                for (1..n1) |g| {
                    const i = b * n1 + g;
                    s += @as(f64, @floatCast(cfg_loss.aux_w_mse)) * @as(f64, @floatCast(row_mse_d2.data[i])) +
                        @as(f64, @floatCast(cfg_loss.aux_w_cos)) * @as(f64, @floatCast(row_cos_d2.data[i]));
                }
            }
            aux_loss += @as(f64, @floatCast(cfg_loss.aux_dec2_weight)) * (s / @as(f64, @floatFromInt(batch_size * (n1 - 1))));
        }

        // 6. Recursive Consistency Loss L_rec
        var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
        var rec_loss: f64 = 0.0;
        const start_lvl: usize = if (cfg_loss.loss_cfg.rec_loss_include_token_level) 0 else 1;
        var active_levels: usize = 0;

        for (start_lvl..num_levels) |lvl| {
            const unit_stride = try cfg.cumStride(lvl);
            const num_valid_units = seq_len / unit_stride;
            per_level_chunks[lvl] = num_valid_units;
            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_stride = n_counts[lvl] * d;
            const tgt_stride = (if (lvl == 0) seq_len else q_counts[lvl]) * d;
            const pred_all = level_caches[lvl].dec_reconstructions.data;
            const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs.data else level_caches[lvl - 1].enc_states.data;

            var batch_dist_sum: f64 = 0.0;
            for (0..batch_size) |b| {
                const pred_b = pred_all[b * pred_stride ..];
                const tgt_b = tgt_all[b * tgt_stride ..];
                var dist_sum: f64 = 0.0;
                for (0..num_valid_units) |k| {
                    dist_sum += @as(f64, @floatCast(photon.loss.recUnitLoss(
                        pred_b[k * d ..][0..d],
                        tgt_b[k * d ..][0..d],
                        cfg_loss.loss_cfg,
                    )));
                }
                batch_dist_sum += dist_sum / @as(f64, @floatFromInt(num_valid_units));
            }
            rec_loss += batch_dist_sum / @as(f64, @floatFromInt(batch_size));
            active_levels += 1;
        }
        if (active_levels > 0) rec_loss /= @as(f64, @floatFromInt(active_levels));

        const total_loss = @as(f64, @floatCast(cfg_loss.w_mse)) * final_mse +
            @as(f64, @floatCast(cfg_loss.w_cos)) * final_cos_dist +
            aux_loss +
            @as(f64, @floatCast(cfg_loss.loss_cfg.alpha)) * rec_loss;

        if (!do_backward) {
            return .{
                .final_mse = final_mse,
                .final_cos_dist = final_cos_dist,
                .aux_loss = aux_loss,
                .rec_loss = rec_loss,
                .total_loss = total_loss,
                .valid_targets = total_targets,
            };
        }

        // B2. L_rec backward (accumulating into d_dec_recs[lvl])
        if (cfg_loss.loss_cfg.alpha > 0.0 and active_levels > 0) {
            const inv_active = 1.0 / @as(f32, @floatFromInt(active_levels));
            for (start_lvl..num_levels) |lvl| {
                const num_valid_units = per_level_chunks[lvl];
                if (num_valid_units == 0) continue;

                const d = cfg.decoderDimAt(lvl);
                const pred_stride = n_counts[lvl] * d;
                const tgt_stride = (if (lvl == 0) seq_len else q_counts[lvl]) * d;
                const pred_all = level_caches[lvl].dec_reconstructions.data;
                const tgt_all: []const f32 = if (lvl == 0) enc_token_inputs.data else level_caches[lvl - 1].enc_states.data;
                const d_tgt_all: ?[]f32 = if (cfg_loss.loss_cfg.stop_grad_target)
                    null
                else if (lvl == 0)
                    d_enc_token_inputs.data
                else
                    d_enc_states[lvl - 1].data;

                const w_rec = loss_scale * cfg_loss.loss_cfg.alpha * inv_active / @as(f32, @floatFromInt(num_valid_units));
                for (0..batch_size) |b| {
                    const pred_b = pred_all[b * pred_stride ..];
                    const tgt_b = tgt_all[b * tgt_stride ..];
                    const d_pred_b = d_dec_recs[lvl].data[b * pred_stride ..];
                    const d_tgt_b: ?[]f32 = if (d_tgt_all) |dt| dt[b * tgt_stride ..] else null;
                    for (0..num_valid_units) |k| {
                        training.autograd.recUnitLossBackward(
                            pred_b[k * d ..][0..d],
                            tgt_b[k * d ..][0..d],
                            cfg_loss.loss_cfg,
                            w_rec,
                            d_pred_b[k * d ..][0..d],
                            if (d_tgt_b) |dt| dt[k * d ..][0..d] else null,
                        );
                    }
                }
            }
        }

        // Allocate backward scratch (ZERO bf16_d_logits!)
        self.scratch_arena.reset();
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const dh = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const d_ffn_hidden = self.scratch_arena.allocFloats(max_stack_rows * cfg.d_ff);
        const d_gate = self.scratch_arena.allocFloats(max_stack_rows * cfg.d_ff);
        const d_up = self.scratch_arena.allocFloats(max_stack_rows * cfg.d_ff);
        const d_normed = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const d_ctx = self.scratch_arena.allocFloats(max_stack_rows * q_dim);
        const dot_pd_scratch = self.scratch_arena.allocFloats(max_stack_rows * cfg.n_heads);
        const dq = self.scratch_arena.allocFloats(max_stack_rows * q_dim);
        const dk = self.scratch_arena.allocFloats(max_stack_rows * kv_dim);
        const dv = self.scratch_arena.allocFloats(max_stack_rows * kv_dim);
        const d_local_out = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const d_local_in = self.scratch_arena.allocFloats(max_stack_rows * d_model);

        var max_conv_u: usize = 0;
        var max_chunk_flat: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const u_sz = batch_size * n_counts[l] * cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            if (u_sz > max_conv_u) max_conv_u = u_sz;
            const c_sz = batch_size * q_counts[l] * cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (c_sz > max_chunk_flat) max_chunk_flat = c_sz;
        }
        const d_u_buf = self.scratch_arena.allocFloats(@max(max_conv_u, max_chunk_flat));
        const d_chunk_in_buf = self.scratch_arena.allocFloats(@max(max_chunk_flat, max_stack_rows * d_model));
        const max_ff_b = @max(cfg.d_ff, @as(usize, @intCast(cfg.moe_intermediate_size)));
        const bf16_a: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(max_stack_rows * @max(d_model, @max(q_dim, max_ff_b)), @max(max_conv_u, max_chunk_flat)))
        else
            null;
        const bf16_b: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * @max(d_model, @max(kv_dim, max_ff_b)))
        else
            null;
        const bf16_c: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * @max(d_model, kv_dim))
        else
            null;
        const bf16_x: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(@max(max_stack_rows * @max(d_model, @max(q_dim, max_ff_b)), @max(max_conv_u, max_chunk_flat)), batch_size * seq_len * d_0_dec))
        else
            null;

        // B3. Top-down decoder backward (`lvl = 0 .. L - 1`)
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const n_curr = n_counts[l];
            const n_child = n_counts[l - 1];
            const full_chunks = n_child / c_l;
            const tail_m = n_child - full_chunks * c_l;

            const u_len = batch_size * n_curr * r_l * d_dec;
            const d_u = SharedView{ .slice = d_u_buf.slice, .data = d_u_buf.data[0..u_len] };
            @memset(d_u.data, 0.0);

            const d_hist_stream: []f32 = if (lvl == 0) d_dec_token_inputs.data else d_enc_states[lvl - 1].data;
            const hist_seq_len = if (lvl == 0) seq_len else q_counts[l - 1];
            const start_off = (r_l - 1) * d_dec;

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const cache_swa = &level_caches[0].dec_full_cache.?;
                const sw = cache_swa.swa_shape.?;
                const pref_rows = sw.num_chunks * sw.prefix_len;
                const seq_rows = sw.seqRows();
                const total_floats = batch_size * seq_rows * d_dec;
                const d_lo = SharedView{ .slice = d_local_out.slice, .data = d_local_out.data[0..total_floats] };
                const d_li = SharedView{ .slice = d_local_in.slice, .data = d_local_in.data[0..total_floats] };
                @memset(d_lo.data, 0.0);
                @memset(d_li.data, 0.0);

                for (0..batch_size) |b| {
                    const dst = d_lo.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const src = d_dec_recs[0].data[b * seq_len * d_dec ..][0 .. seq_len * d_dec];
                    @memcpy(dst[(r_l - 1) * d_dec .. r_l * d_dec], src[0..d_dec]);
                    @memcpy(dst[pref_rows * d_dec .. seq_rows * d_dec], src[d_dec .. seq_len * d_dec]);
                }

                if (recall_meta_opt) |rm| {
                    const recall_rows = batch_size * rm.max_elig_blocks * rm.meta_stride;
                    const kv_dim_r = cfg.n_kv_heads * cfg.head_dim;
                    const d_recall_k = try self.allocator.alloc(SharedView, cfg.n_layers);
                    defer self.allocator.free(d_recall_k);
                    const d_recall_v = try self.allocator.alloc(SharedView, cfg.n_layers);
                    defer self.allocator.free(d_recall_v);
                    for (0..cfg.n_layers) |li| {
                        d_recall_k[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        d_recall_v[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                    }

                    try self.batchedStackBackwardGpuInternal(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        mask.dec_final_norm[0],
                        cache_swa,
                        false,
                        null,
                        null,
                        null,
                        null,
                        rm,
                        d_recall_k,
                        d_recall_v,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    // Backprop d_recall_k, d_recall_v through the dec[1] materializer stack into dec[1] weights & dec_embed!
                    const recall_d_out = self.act_arena.allocFloats(recall_rows * d_dec);
                    const recall_d_in = self.act_arena.allocFloats(recall_rows * d_dec);
                    @memset(recall_d_out.data, 0.0);
                    @memset(recall_d_in.data, 0.0);

                    try self.batchedStackBackwardGpuInternal(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        false,
                        rm.recall_cache,
                        false,
                        null,
                        null,
                        d_recall_k,
                        d_recall_v,
                        null,
                        null,
                        null,
                        recall_d_out,
                        recall_d_in,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    const recall_seq_rows = rm.max_elig_blocks * rm.meta_stride;
                    for (0..batch_size) |b| {
                        const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. recall_seq_rows * d_dec];
                        const src_rec = recall_d_in.data[b * recall_seq_rows * d_dec ..][0 .. recall_seq_rows * d_dec];
                        for (dst_tok, src_rec) |*dv_e, sv_e| dv_e.* += sv_e;
                    }
                } else {
                    try self.batchedStackBackwardGpu(
                        stack_cfg,
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        mask.dec_final_norm[0],
                        cache_swa,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );
                }

                for (0..batch_size) |b| {
                    const src_li = d_li.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    @memcpy(d_u.data[b * n_curr * r_l * d_dec ..][0 .. pref_rows * d_dec], src_li[0 .. pref_rows * d_dec]);
                    const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. sw.num_tokens * d_dec];
                    const src_tok = src_li[pref_rows * d_dec .. seq_rows * d_dec];
                    for (dst_tok, src_tok) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            } else {
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const total_chunks = batch_size * full_chunks;
                    const total_floats = total_chunks * local_len * d_dec;
                    const d_lo = SharedView{ .slice = d_local_out.slice, .data = d_local_out.data[0..total_floats] };
                    const d_li = SharedView{ .slice = d_local_in.slice, .data = d_local_in.data[0..total_floats] };
                    @memset(d_lo.data, 0.0);
                    @memset(d_li.data, 0.0);

                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const dst = d_lo.data[chunk_idx * local_len * d_dec + start_off ..][0 .. c_l * d_dec];
                            const src_base = (b * n_child + g0 * c_l) * d_dec;
                            @memcpy(dst, d_dec_recs[lvl].data[src_base..][0 .. c_l * d_dec]);
                        }
                    }

                    try self.batchedStackBackwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        &self.params.g.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        mask.dec_layer_mask[lvl],
                        mask.dec_final_norm[lvl],
                        &level_caches[lvl].dec_full_cache.?,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const src_li = d_li.data[chunk_idx * local_len * d_dec ..][0 .. local_len * d_dec];
                            const conv_idx = b * n_curr + g0;
                            @memcpy(d_u.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec], src_li[0 .. r_l * d_dec]);
                            if (c_l > 1) {
                                const dst_base = (b * hist_seq_len + g0 * c_l) * d_dec;
                                const dst_hist = d_hist_stream[dst_base..][0 .. (c_l - 1) * d_dec];
                                const src_hist = src_li[r_l * d_dec .. local_len * d_dec];
                                for (dst_hist, src_hist) |*dv_e, sv_e| dv_e.* += sv_e;
                            }
                        }
                    }
                }

                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const total_floats = batch_size * local_len * d_dec;
                    const d_lo = SharedView{ .slice = d_local_out.slice, .data = d_local_out.data[0..total_floats] };
                    const d_li = SharedView{ .slice = d_local_in.slice, .data = d_local_in.data[0..total_floats] };
                    @memset(d_lo.data, 0.0);
                    @memset(d_li.data, 0.0);
                    const g0 = full_chunks;

                    for (0..batch_size) |b| {
                        const dst = d_lo.data[b * local_len * d_dec + start_off ..][0 .. tail_m * d_dec];
                        const src_base = (b * n_child + g0 * c_l) * d_dec;
                        @memcpy(dst, d_dec_recs[lvl].data[src_base..][0 .. tail_m * d_dec]);
                    }

                    try self.batchedStackBackwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        &self.params.g.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        mask.dec_layer_mask[lvl],
                        mask.dec_final_norm[lvl],
                        &level_caches[lvl].dec_tail_cache.?,
                        d_lo,
                        d_li,
                        dh,
                        d_ffn_hidden,
                        d_gate,
                        d_up,
                        d_normed,
                        d_ctx,
                        dot_pd_scratch,
                        dq,
                        dk,
                        dv,
                        bf16_a,
                        bf16_b,
                        bf16_c,
                        bf16_x,
                    );

                    for (0..batch_size) |b| {
                        const src_li = d_li.data[b * local_len * d_dec ..][0 .. local_len * d_dec];
                        const conv_idx = b * n_curr + g0;
                        @memcpy(d_u.data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec], src_li[0 .. r_l * d_dec]);
                        if (tail_m > 1) {
                            const dst_base = (b * hist_seq_len + g0 * c_l) * d_dec;
                            const dst_hist = d_hist_stream[dst_base..][0 .. (tail_m - 1) * d_dec];
                            const src_hist = src_li[r_l * d_dec .. local_len * d_dec];
                            for (dst_hist, src_hist) |*dv_e, sv_e| dv_e.* += sv_e;
                        }
                    }
                }
            }

            const cond_latents: SharedView = if (lvl == top_lvl) top_shifted_latents else level_caches[lvl + 1].dec_reconstructions;
            const d_cond_accum: SharedView = if (lvl == top_lvl) d_top_shifted_latents else d_dec_recs[lvl + 1];

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ba = bf16_a.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, d_u.slice, ba, batch_size * n_curr * r_l * d_dec);
                    if (mask.converter[lvl]) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, cond_latents.slice, bx, batch_size * n_curr * d_model);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(
                        &enc,
                        ba,
                        self.params.w_bf16.?.levels[lvl].converter_weight.slice,
                        d_cond_accum.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                        true,
                    );
                    if (mask.converter[lvl]) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(
                            &enc,
                            ba,
                            bx,
                            self.params.g.levels[lvl].converter.weight.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            d_model,
                            true,
                        );
                        try self.train_kernels.encodeBiasGrad(
                            &enc,
                            d_u.slice,
                            self.params.g.levels[lvl].converter.bias.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            true,
                        );
                    }
                } else {
                    try self.train_kernels.encodeMatmulGradX(
                        &enc,
                        d_u.slice,
                        self.params.w.levels[lvl].converter.weight.slice,
                        d_cond_accum.slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                        true,
                    );
                    if (mask.converter[lvl]) {
                        try self.train_kernels.encodeMatmulGradW(
                            &enc,
                            d_u.slice,
                            cond_latents.slice,
                            self.params.g.levels[lvl].converter.weight.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            d_model,
                            true,
                        );
                        try self.train_kernels.encodeBiasGrad(
                            &enc,
                            d_u.slice,
                            self.params.g.levels[lvl].converter.bias.slice,
                            batch_size * n_curr,
                            r_l * d_dec,
                            true,
                        );
                    }
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_bwd_converter");
            }
        }

        // B4. Top-level shift backward
        for (0..batch_size) |b| {
            const src = d_top_shifted_latents.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (mask.start_latent) {
                if (self.params.g.start_latent) |g_sl| {
                    for (0..d_model) |i| g_sl.data[i] += src[i];
                }
            }
            if (n_top > 1) {
                const dst = d_enc_states[top_lvl].data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                for (0..(n_top - 1) * d_model) |i| dst[i] += src[d_model + i];
            }
        }

        // B5. Bottom-up encoder backward (`lvl = L - 1 .. 0`)
        var enc_lvl_rev: usize = num_levels;
        while (enc_lvl_rev > 0) {
            enc_lvl_rev -= 1;
            const lvl = enc_lvl_rev;
            const l = lvl + 1;
            const q_l = q_counts[l];
            if (q_l == 0) continue;

            const c_l = cfg.chunk_sizes[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const total_chunks = batch_size * q_l;
            const prev_q = q_counts[l - 1];

            const d_agg = SharedView{
                .slice = d_local_out.slice,
                .data = d_local_out.data[0 .. total_chunks * d_model],
            };
            @memset(d_agg.data, 0.0);

            if (lvl == top_lvl and cfg.top_encoder_loops > 1) {
                try self.batchedLoopedTopEncoderBackwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    &self.params.g.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    mask.enc_layer_mask[lvl],
                    mask.enc_final_norm[lvl],
                    mask.top_enc_loop,
                    level_caches[lvl].agg_summaries,
                    &level_caches[lvl].enc_stack_cache.?,
                    &level_caches[lvl].enc_loop_cache.?,
                    d_enc_states[lvl],
                    d_agg,
                    dh,
                    d_ffn_hidden,
                    d_gate,
                    d_up,
                    d_normed,
                    d_ctx,
                    dot_pd_scratch,
                    dq,
                    dk,
                    dv,
                    bf16_a,
                    bf16_b,
                    bf16_c,
                    bf16_x,
                );
            } else {
                try self.batchedStackBackwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    &self.params.g.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    mask.enc_layer_mask[lvl],
                    mask.enc_final_norm[lvl],
                    &level_caches[lvl].enc_stack_cache.?,
                    d_enc_states[lvl],
                    d_agg,
                    dh,
                    d_ffn_hidden,
                    d_gate,
                    d_up,
                    d_normed,
                    d_ctx,
                    dot_pd_scratch,
                    dq,
                    dk,
                    dv,
                    bf16_a,
                    bf16_b,
                    bf16_c,
                    bf16_x,
                );
            }

            const d_prev_enc: SharedView = if (lvl == 0) d_enc_token_inputs else d_enc_states[lvl - 1];
            const c_cache = &level_caches[lvl].chunker_cache;
            const d_chunk_in = SharedView{
                .slice = d_chunk_in_buf.slice,
                .data = d_chunk_in_buf.data[0 .. total_chunks * flat_in],
            };
            @memset(d_chunk_in.data, 0.0);

            const chunk_train = mask.chunker[lvl];
            switch (self.params.w.levels[lvl].chunker) {
                .concat => {
                    @memcpy(d_chunk_in.data, d_agg.data);
                },
                .rmsnorm_linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.rmsnorm_linear;
                    const d_c_normed = SharedView{
                        .slice = d_u_buf.slice,
                        .data = d_u_buf.data[0 .. total_chunks * flat_in],
                    };
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_agg.slice, ba, total_chunks * d_model);
                        if (chunk_train) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, c_cache.aux.?.slice, bx, total_chunks * flat_in);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, d_c_normed.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_c_normed.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.aux.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeRmsNormBwdOptionalWeight(
                        &enc,
                        c_cache.packed_in.?.slice,
                        cw.norm_weight.slice,
                        c_cache.inv_rms.?.slice,
                        d_c_normed.slice,
                        d_chunk_in.slice,
                        if (chunk_train) cg.norm_weight.slice else null,
                        total_chunks,
                        flat_in,
                        false,
                        true,
                    );
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_bwd_chunker");
                },
                .pos_linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.pos_linear;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_agg.slice, ba, total_chunks * d_model);
                        if (chunk_train) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, c_cache.aux.?.slice, bx, total_chunks * flat_in);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.aux.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_bwd_chunker");
                    if (chunk_train) {
                        for (0..total_chunks) |g| {
                            const base = g * flat_in;
                            for (0..flat_in) |k| cg.pos_emb.data[k] += d_chunk_in.data[base + k];
                        }
                    }
                },
                .linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.linear;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ba = bf16_a.?.slice;
                        const bx = bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_agg.slice, ba, total_chunks * d_model);
                        if (chunk_train) {
                            try self.train_kernels.encodeCastF32ToBf16(&enc, c_cache.packed_in.?.slice, bx, total_chunks * flat_in);
                        }
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    } else {
                        try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                        if (chunk_train) {
                            try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.packed_in.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                            try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                        }
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_bwd_chunker");
                },
            }

            const is_contiguous = (prev_q == q_l * c_l);
            if (is_contiguous) {
                for (d_prev_enc.data[0 .. total_chunks * flat_in], d_chunk_in.data) |*dv_e, sv_e| dv_e.* += sv_e;
            } else {
                const prev_seq_floats = prev_q * d_in;
                const used_seq_floats = q_l * flat_in;
                for (0..batch_size) |b| {
                    const dst = d_prev_enc.data[b * prev_seq_floats ..][0..used_seq_floats];
                    const src = d_chunk_in.data[b * used_seq_floats ..][0..used_seq_floats];
                    for (dst, src) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            }
        }

        // B6. Masked embedding lookup backward directly on unified memory
        if (mask.enc_embed) {
            const g_enc_emb = self.params.g.enc_embed.data;
            for (batch_tokens, 0..) |toks, b| {
                for (toks, 0..) |tok, p| {
                    const row_idx = b * seq_len + p;
                    const enc_dst = g_enc_emb[@as(usize, tok) * cfg.d_0_enc ..][0..cfg.d_0_enc];
                    const enc_src = d_enc_token_inputs.data[row_idx * cfg.d_0_enc ..][0..cfg.d_0_enc];
                    for (enc_dst, enc_src) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            }
        }
        if (mask.dec_embed) {
            const g_dec_emb = self.params.g.dec_embed.data;
            for (batch_tokens, 0..) |toks, b| {
                for (toks, 0..) |tok, p| {
                    const row_idx = b * seq_len + p;
                    const dec_dst = g_dec_emb[@as(usize, tok) * d_0_dec ..][0..d_0_dec];
                    const dec_src = d_dec_token_inputs.data[row_idx * d_0_dec ..][0..d_0_dec];
                    for (dec_dst, dec_src) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            }
        }

        return .{
            .final_mse = final_mse,
            .final_cos_dist = final_cos_dist,
            .aux_loss = aux_loss,
            .rec_loss = rec_loss,
            .total_loss = total_loss,
            .valid_targets = total_targets,
        };
    }

    /// Runs a lightweight forward pass through `enc[1..L]` (and `conv[2]->dec[2]` when `stop_after_dec2`)
    /// to extract empirical adapter input tensors for closed-form Ridge regression initialization.
    fn collectBatchAdapterInputs(
        self: *MetalDistillEngine,
        batch_tokens: []const []const u32,
        stage: enum { enc1_chunk2_in, enc_top_out, conv1_in },
        out_rows: []f32,
        out_start_latent_sum: ?[]f64,
        out_start_latent_count: ?*usize,
    ) Error!void {
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        const cfg = &self.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const stack_cfg = StackConfig.fromPhoton(cfg);

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
        q_counts[0] = seq_len;
        n_counts[0] = seq_len;
        for (1..num_levels + 1) |l| {
            const stride = try cfg.cumStride(l);
            q_counts[l] = seq_len / stride;
            n_counts[l] = (seq_len + stride - 1) / stride;
        }

        const use_bf16 = (self.precision == .bf16_nax and self.params.w_bf16 != null);
        const sizes = try computeRequiredArenaBytes(cfg, batch_size, seq_len, 0, use_bf16, false);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes);
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.scratch_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + @as(usize, cfg.top_encoder_loops)) * cfg.n_layers);

        const enc_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
        for (batch_tokens, 0..) |toks, b| {
            try photon.ops.embedLookup(
                toks,
                self.params.w.enc_embed.data,
                cfg.vocab_size,
                cfg.d_0_enc,
                enc_token_inputs.data[b * seq_len * cfg.d_0_enc ..][0 .. seq_len * cfg.d_0_enc],
            );
        }

        var max_stack_rows: usize = 0;
        var max_fwd_chunk_flat: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const n_child = n_counts[l - 1];
            const q_l = q_counts[l];
            if (batch_size * q_l > max_stack_rows) max_stack_rows = batch_size * q_l;
            const c_flat = batch_size * q_l * c_l * cfg.chunkerInputDim(lvl);
            if (c_flat > max_fwd_chunk_flat) max_fwd_chunk_flat = c_flat;
            const full_chunks = n_child / c_l;
            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
            } else {
                if (full_chunks > 0) {
                    const r = batch_size * full_chunks * (r_l + c_l - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
                const tail_m = n_child - full_chunks * c_l;
                if (tail_m > 0) {
                    const r = batch_size * (r_l + tail_m - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
            }
        }
        const fwd_sub_out = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_dim_f = cfg.n_heads * cfg.head_dim;
            const max_elems = @max(max_stack_rows * @max(d_model, @max(q_dim_f, cfg.d_ff)), max_fwd_chunk_flat);
            break :blk self.scratch_arena.allocU16s(max_elems);
        } else null;

        var enc_states: [MAX_LEVELS]SharedView = undefined;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const q_l = q_counts[l];
            const c_l = cfg.chunk_sizes[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const total_chunks = batch_size * q_l;

            const agg = self.act_arena.allocFloats(total_chunks * d_model);
            enc_states[lvl] = self.act_arena.allocFloats(total_chunks * d_model);
            const prev_enc: SharedView = if (lvl == 0) enc_token_inputs else enc_states[lvl - 1];
            const packed_in = self.act_arena.allocFloats(total_chunks * flat_in);
            const prev_q = q_counts[l - 1];
            if (prev_q == q_l * c_l) {
                @memcpy(packed_in.data, prev_enc.data[0 .. total_chunks * flat_in]);
            } else {
                const prev_seq_floats = prev_q * d_in;
                const used_seq_floats = q_l * flat_in;
                for (0..batch_size) |b| {
                    @memcpy(
                        packed_in.data[b * used_seq_floats ..][0..used_seq_floats],
                        prev_enc.data[b * prev_seq_floats ..][0..used_seq_floats],
                    );
                }
            }

            if (stage == .enc1_chunk2_in and lvl == 1) {
                switch (self.params.w.levels[1].chunker) {
                    .rmsnorm_linear => |cw| {
                        const normed = self.act_arena.allocFloats(total_chunks * flat_in);
                        const inv_rms = self.act_arena.allocFloats(total_chunks);
                        var cmd = try self.device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        try self.train_kernels.encodeRmsNormFwdTrain(&enc, packed_in.slice, cw.norm_weight.slice, normed.slice, inv_rms.slice, total_chunks, flat_in, cfg.norm_eps);
                        enc.end();
                        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "ridge_chunk2_norm");
                        @memcpy(out_rows, normed.data);
                    },
                    .pos_linear => |cw| {
                        for (0..total_chunks) |g| {
                            const base = g * flat_in;
                            for (0..flat_in) |k| out_rows[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                        }
                    },
                    .linear => @memcpy(out_rows, packed_in.data),
                    .concat => @memcpy(out_rows, packed_in.data),
                }
                return;
            }

            switch (self.params.w.levels[lvl].chunker) {
                .concat => @memcpy(agg.data, packed_in.data),
                .rmsnorm_linear => |cw| {
                    const normed = self.act_arena.allocFloats(total_chunks * flat_in);
                    const inv_rms = self.act_arena.allocFloats(total_chunks);
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, packed_in.slice, cw.norm_weight.slice, normed.slice, inv_rms.slice, total_chunks, flat_in, cfg.norm_eps);
                    enc.memoryBarrier();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, normed.slice, cw.proj_weight.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "ridge_fwd_chunker");
                },
                .pos_linear => |cw| {
                    const shifted = self.act_arena.allocFloats(total_chunks * flat_in);
                    for (0..total_chunks) |g| {
                        const base = g * flat_in;
                        for (0..flat_in) |k| shifted.data[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                    }
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeMatmul(&enc, shifted.slice, cw.proj_weight.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "ridge_fwd_chunker");
                },
                .linear => |cw| {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeMatmul(&enc, packed_in.slice, cw.proj_weight.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "ridge_fwd_chunker");
                },
            }

            if (lvl == top_lvl and cfg.top_encoder_loops > 1) {
                var tmp_loop0: ?BatchedStackCache = null;
                var tmp_loop = try self.batchedLoopedTopEncoderForwardGpu(
                    stack_cfg,
                    cfg.top_encoder_loops,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    agg,
                    batch_size,
                    q_l,
                    enc_states[lvl],
                    fwd_sub_out,
                    fwd_act_bf16,
                    false,
                    &tmp_loop0,
                );
                tmp_loop.deinit();
            } else {
                _ = try self.batchedStackForwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    agg,
                    batch_size,
                    q_l,
                    0,
                    enc_states[lvl],
                    fwd_sub_out,
                    fwd_act_bf16,
                    false,
                );
            }
        }

        if (out_start_latent_sum) |sl_sum| {
            const top_q = q_counts[num_levels];
            const top_data = enc_states[top_lvl].data;
            for (0..batch_size * top_q) |r| {
                const row = top_data[r * d_model ..][0..d_model];
                for (0..d_model) |j| sl_sum[j] += @floatCast(row[j]);
            }
            if (out_start_latent_count) |cnt| cnt.* += batch_size * top_q;
        }

        if (stage == .enc_top_out) {
            const n_top = n_counts[num_levels];
            const q_top = q_counts[num_levels];
            const rows_per_seq = n_top - 1;
            for (0..batch_size) |b| {
                const src = enc_states[top_lvl].data[b * q_top * d_model ..][0 .. rows_per_seq * d_model];
                @memcpy(out_rows[b * rows_per_seq * d_model ..][0 .. rows_per_seq * d_model], src);
            }
            return;
        }

        // stage == .conv1_in
        if (num_levels == 1) {
            const n_1 = n_counts[1];
            const q_1 = q_counts[1];
            const rows_per_seq = n_1 - 1;
            for (0..batch_size) |b| {
                const src = enc_states[0].data[b * q_1 * d_model ..][0 .. rows_per_seq * d_model];
                @memcpy(out_rows[b * rows_per_seq * d_model ..][0 .. rows_per_seq * d_model], src);
            }
            return;
        }

        // L == 2: run top-level shift -> conv[2] -> dec[2] to get exact dec_reconstructions[1]
        const n_top = n_counts[num_levels];
        const q_top = q_counts[num_levels];
        const top_shifted = self.act_arena.allocFloats(batch_size * n_top * d_model);
        for (0..batch_size) |b| {
            const dst = top_shifted.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (self.params.w.start_latent) |sl| {
                @memcpy(dst[0..d_model], sl.data);
            } else {
                @memset(dst[0..d_model], 0.0);
            }
            if (n_top > 1) {
                const src = enc_states[top_lvl].data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                @memcpy(dst[d_model .. n_top * d_model], src);
            }
        }

        const lvl: usize = 1;
        const c_2 = cfg.chunk_sizes[lvl];
        const r_2 = cfg.prefix_lens[lvl];
        const n_curr = n_counts[2];
        const n_child = n_counts[1];
        const conv_prefixes = self.act_arena.allocFloats(batch_size * n_curr * r_2 * d_model);
        const dec2_recs = self.act_arena.allocFloats(batch_size * n_child * d_model);

        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            if (use_bf16) {
                const ab = fwd_act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, top_shifted.slice, ab, batch_size * n_curr * d_model);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].converter_weight.slice, self.params.w.levels[lvl].converter.bias.slice, conv_prefixes.slice, batch_size * n_curr, r_2 * d_model, d_model);
            } else {
                try self.train_kernels.encodeMatmul(&enc, top_shifted.slice, self.params.w.levels[lvl].converter.weight.slice, self.params.w.levels[lvl].converter.bias.slice, conv_prefixes.slice, batch_size * n_curr, r_2 * d_model, d_model);
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "ridge_fwd_conv2");
        }

        const hist_stream = enc_states[0];
        const hist_seq_len = q_counts[1];
        const full_chunks = n_child / c_2;
        const tail_m = n_child - full_chunks * c_2;
        const start_off = (r_2 - 1) * d_model;

        if (full_chunks > 0) {
            const local_len = r_2 + c_2 - 1;
            const total_chunks = batch_size * full_chunks;
            const dec_in = self.act_arena.allocFloats(total_chunks * local_len * d_model);
            const dec_out = self.act_arena.allocFloats(total_chunks * local_len * d_model);
            for (0..batch_size) |b| {
                for (0..full_chunks) |g0| {
                    const chunk_idx = b * full_chunks + g0;
                    const dst = dec_in.data[chunk_idx * local_len * d_model ..][0 .. local_len * d_model];
                    const conv_idx = b * n_curr + g0;
                    @memcpy(dst[0 .. r_2 * d_model], conv_prefixes.data[conv_idx * r_2 * d_model ..][0 .. r_2 * d_model]);
                    if (c_2 > 1) {
                        const base = b * hist_seq_len + g0 * c_2;
                        @memcpy(dst[r_2 * d_model .. local_len * d_model], hist_stream.data[base * d_model .. (base + c_2 - 1) * d_model]);
                    }
                }
            }
            _ = try self.batchedStackForwardGpu(
                stack_cfg,
                &self.params.w.levels[lvl].decoder,
                if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                dec_in,
                total_chunks,
                local_len,
                0,
                dec_out,
                fwd_sub_out,
                fwd_act_bf16,
                false,
            );
            for (0..batch_size) |b| {
                for (0..full_chunks) |g0| {
                    const chunk_idx = b * full_chunks + g0;
                    const src = dec_out.data[chunk_idx * local_len * d_model + start_off ..][0 .. c_2 * d_model];
                    const dst_base = (b * n_child + g0 * c_2) * d_model;
                    @memcpy(dec2_recs.data[dst_base..][0 .. c_2 * d_model], src);
                }
            }
        }
        if (tail_m > 0) {
            const local_len = r_2 + tail_m - 1;
            const dec_in = self.act_arena.allocFloats(batch_size * local_len * d_model);
            const dec_out = self.act_arena.allocFloats(batch_size * local_len * d_model);
            const g0 = full_chunks;
            for (0..batch_size) |b| {
                const dst = dec_in.data[b * local_len * d_model ..][0 .. local_len * d_model];
                const conv_idx = b * n_curr + g0;
                @memcpy(dst[0 .. r_2 * d_model], conv_prefixes.data[conv_idx * r_2 * d_model ..][0 .. r_2 * d_model]);
                if (tail_m > 1) {
                    const base = b * hist_seq_len + g0 * c_2;
                    @memcpy(dst[r_2 * d_model .. local_len * d_model], hist_stream.data[base * d_model .. (base + tail_m - 1) * d_model]);
                }
            }
            _ = try self.batchedStackForwardGpu(
                stack_cfg,
                &self.params.w.levels[lvl].decoder,
                if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                dec_in,
                batch_size,
                local_len,
                0,
                dec_out,
                fwd_sub_out,
                fwd_act_bf16,
                false,
            );
            for (0..batch_size) |b| {
                const src = dec_out.data[b * local_len * d_model + start_off ..][0 .. tail_m * d_model];
                const dst_base = (b * n_child + g0 * c_2) * d_model;
                @memcpy(dec2_recs.data[dst_base..][0 .. tail_m * d_model], src);
            }
        }

        // Copy `dec2_recs[b, 1..n_child-1]` (all chunks with prior causal history!)
        const rows_per_seq = n_child - 1;
        for (0..batch_size) |b| {
            const src = dec2_recs.data[(b * n_child + 1) * d_model ..][0 .. rows_per_seq * d_model];
            @memcpy(out_rows[b * rows_per_seq * d_model ..][0 .. rows_per_seq * d_model], src);
        }
    }

    pub const MtpBaseFeatures = struct {
        h_base: SharedView, // [batch_size, seq_len, d_0_dec]
        u_chunks: SharedView, // [batch_size, n_chunks_1, r_1, d_0_dec]
        base_top_ids: SharedU32View, // [batch_size, seq_len, top_k]
        base_top_probs: SharedView, // [batch_size, seq_len, top_k]
        n_chunks_1: usize,
        top_k: usize,
    };

    /// Runs the frozen base PHOTON forward pass (`no-grad`) and extracts exact
    /// `dec[1]` hidden states `h_base [B, T, D]`, coarse chunk prefixes `U_k^(1) [B, n_1, R_1, D]`,
    /// and normalized base-model Top-K probabilities (`T = 1.0`) for MTP head self-distillation.
    pub fn forwardBaseForMtp(
        self: *MetalDistillEngine,
        batch_tokens: []const []const u32,
        top_k: usize,
    ) Error!MtpBaseFeatures {
        const cfg = &self.config;
        const batch_size = batch_tokens.len;
        if (batch_size == 0) return error.EmptyBatch;
        const seq_len = batch_tokens[0].len;
        if (seq_len < 2) return error.InsufficientTokens;
        for (batch_tokens) |toks| {
            if (toks.len != seq_len) return error.MismatchedSequenceLength;
        }

        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const vocab_size = cfg.vocab_size;
        const eff_top_k = @min(@max(top_k, 1), @min(@as(usize, 64), vocab_size));

        var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
        var n_counts: [MAX_LEVELS + 1]usize = @splat(0);
        q_counts[0] = seq_len;
        n_counts[0] = seq_len;
        for (0..num_levels) |lvl| {
            const c = cfg.chunk_sizes[lvl];
            q_counts[lvl + 1] = q_counts[lvl] / c;
            n_counts[lvl + 1] = (n_counts[lvl] + c - 1) / c;
        }

        const use_bf16 = (self.precision == .bf16_nax and self.params.w_bf16 != null);
        const sizes = try computeRequiredArenaBytes(cfg, batch_size, seq_len, eff_top_k, use_bf16, true);
        const extra_topk_bytes = batch_size * seq_len * eff_top_k * (@sizeOf(u32) + @sizeOf(f32)) + 4096;
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes + extra_topk_bytes);
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.scratch_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + @as(usize, cfg.top_encoder_loops)) * cfg.n_layers);

        const enc_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * cfg.d_0_enc);
        const dec_token_inputs = self.act_arena.allocFloats(batch_size * seq_len * d_0_dec);
        for (batch_tokens, 0..) |toks, b| {
            try photon.ops.embedLookup(
                toks,
                self.params.w.enc_embed.data,
                vocab_size,
                cfg.d_0_enc,
                enc_token_inputs.data[b * seq_len * cfg.d_0_enc ..][0 .. seq_len * cfg.d_0_enc],
            );
            try photon.ops.embedLookup(
                toks,
                self.params.w.dec_embed.data,
                vocab_size,
                d_0_dec,
                dec_token_inputs.data[b * seq_len * d_0_dec ..][0 .. seq_len * d_0_dec],
            );
        }

        var max_stack_rows: usize = batch_size * seq_len;
        var max_fwd_chunk_flat: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const n_child = n_counts[l - 1];
            const q_l = q_counts[l];
            if (batch_size * q_l > max_stack_rows) max_stack_rows = batch_size * q_l;
            const c_flat = batch_size * q_l * c_l * cfg.chunkerInputDim(lvl);
            if (c_flat > max_fwd_chunk_flat) max_fwd_chunk_flat = c_flat;
            const full_chunks = n_child / c_l;
            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
            } else {
                if (full_chunks > 0) {
                    const r = batch_size * full_chunks * (r_l + c_l - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
                const tail_m = n_child - full_chunks * c_l;
                if (tail_m > 0) {
                    const r = batch_size * (r_l + tail_m - 1);
                    if (r > max_stack_rows) max_stack_rows = r;
                }
            }
        }
        const fwd_sub_out = self.scratch_arena.allocFloats(max_stack_rows * d_model);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_dim_f = cfg.n_heads * cfg.head_dim;
            const max_elems = @max(max_stack_rows * @max(d_model, @max(q_dim_f, cfg.d_ff)), max_fwd_chunk_flat);
            break :blk self.scratch_arena.allocU16s(max_elems);
        } else null;

        const stack_cfg = StackConfig{
            .d_model = d_model,
            .d_ff = cfg.d_ff,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .n_layers = cfg.n_layers,
            .rope_theta = cfg.rope_theta,
            .norm_eps = cfg.norm_eps,
        };

        var enc_states: [MAX_LEVELS]SharedView = undefined;
        var conv_prefixes: [MAX_LEVELS]SharedView = undefined;
        var dec_reconstructions: [MAX_LEVELS]SharedView = undefined;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const r_l = cfg.prefix_lens[lvl];
            const d_dec = cfg.decoderDimAt(lvl);
            const q_l = q_counts[l];
            const n_l = n_counts[l];
            const n_child = n_counts[l - 1];
            enc_states[lvl] = self.act_arena.allocFloats(batch_size * q_l * d_model);
            conv_prefixes[lvl] = self.act_arena.allocFloats(batch_size * n_l * r_l * d_dec);
            dec_reconstructions[lvl] = self.act_arena.allocFloats(batch_size * n_child * d_dec);
        }

        // 1. Bottom-up encoding
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const q_l = q_counts[l];
            if (q_l == 0) continue;
            const c_l = cfg.chunk_sizes[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const total_chunks = batch_size * q_l;

            const agg = self.act_arena.allocFloats(total_chunks * d_model);
            const prev_enc: SharedView = if (lvl == 0) enc_token_inputs else enc_states[lvl - 1];
            const packed_in = self.act_arena.allocFloats(total_chunks * flat_in);
            const prev_q = q_counts[l - 1];
            if (prev_q == q_l * c_l) {
                @memcpy(packed_in.data, prev_enc.data[0 .. total_chunks * flat_in]);
            } else {
                const prev_seq_floats = prev_q * d_in;
                const used_seq_floats = q_l * flat_in;
                for (0..batch_size) |b| {
                    @memcpy(
                        packed_in.data[b * used_seq_floats ..][0..used_seq_floats],
                        prev_enc.data[b * prev_seq_floats ..][0..used_seq_floats],
                    );
                }
            }

            switch (self.params.w.levels[lvl].chunker) {
                .concat => @memcpy(agg.data, packed_in.data),
                .rmsnorm_linear => |cw| {
                    const normed = self.act_arena.allocFloats(total_chunks * flat_in);
                    const inv_rms = self.act_arena.allocFloats(total_chunks);
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeRmsNormFwdTrain(&enc, packed_in.slice, cw.norm_weight.slice, normed.slice, inv_rms.slice, total_chunks, flat_in, cfg.norm_eps);
                    enc.memoryBarrier();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, normed.slice, cw.proj_weight.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "mtp_base_chunker");
                },
                .pos_linear => |cw| {
                    const shifted = self.act_arena.allocFloats(total_chunks * flat_in);
                    for (0..total_chunks) |g| {
                        const base = g * flat_in;
                        for (0..flat_in) |k| shifted.data[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                    }
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, shifted.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, shifted.slice, cw.proj_weight.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "mtp_base_chunker");
                },
                .linear => |cw| {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (use_bf16) {
                        const ab = fwd_act_bf16.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, packed_in.slice, ab, total_chunks * flat_in);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab, self.params.w_bf16.?.levels[lvl].chunker_proj_weight.?.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    } else {
                        try self.train_kernels.encodeMatmul(&enc, packed_in.slice, cw.proj_weight.slice, cw.proj_bias.slice, agg.slice, total_chunks, d_model, flat_in);
                    }
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "mtp_base_chunker");
                },
            }

            if (lvl == top_lvl and cfg.top_encoder_loops > 1) {
                var enc_sc: ?BatchedStackCache = null;
                var elc = try self.batchedLoopedTopEncoderForwardGpu(
                    stack_cfg,
                    cfg.top_encoder_loops,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    agg,
                    batch_size,
                    q_l,
                    enc_states[lvl],
                    fwd_sub_out,
                    fwd_act_bf16,
                    false,
                    &enc_sc,
                );
                elc.deinit();
            } else {
                _ = try self.batchedStackForwardGpu(
                    stack_cfg,
                    &self.params.w.levels[lvl].encoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                    agg,
                    batch_size,
                    q_l,
                    0,
                    enc_states[lvl],
                    fwd_sub_out,
                    fwd_act_bf16,
                    false,
                );
            }
        }

        // 2. Top-level causal shift
        const n_top = n_counts[num_levels];
        const q_top = q_counts[num_levels];
        const top_shifted = self.act_arena.allocFloats(batch_size * n_top * d_model);
        for (0..batch_size) |b| {
            const dst = top_shifted.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (self.params.w.start_latent) |sl| {
                @memcpy(dst[0..d_model], sl.data);
            } else {
                @memset(dst[0..d_model], 0.0);
            }
            if (n_top > 1) {
                const src = enc_states[top_lvl].data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                @memcpy(dst[d_model .. n_top * d_model], src);
            }
        }

        // 3. Top-down decoding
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
            const cond_latents: SharedView = if (lvl == top_lvl) top_shifted else dec_reconstructions[lvl + 1];

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (use_bf16) {
                    const ab = fwd_act_bf16.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, cond_latents.slice, ab, batch_size * n_curr * d_model);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(
                        &enc,
                        ab,
                        self.params.w_bf16.?.levels[lvl].converter_weight.slice,
                        self.params.w.levels[lvl].converter.bias.slice,
                        conv_prefixes[lvl].slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                    );
                } else {
                    try self.train_kernels.encodeMatmul(
                        &enc,
                        cond_latents.slice,
                        self.params.w.levels[lvl].converter.weight.slice,
                        self.params.w.levels[lvl].converter.bias.slice,
                        conv_prefixes[lvl].slice,
                        batch_size * n_curr,
                        r_l * d_dec,
                        d_model,
                    );
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "mtp_base_converter");
            }

            const hist_stream: SharedView = if (lvl == 0) dec_token_inputs else enc_states[lvl - 1];
            const hist_seq_len = if (lvl == 0) seq_len else q_counts[l - 1];
            const full_chunks = n_child / c_l;
            const tail_m = n_child - full_chunks * c_l;

            if (lvl == 0 and cfg.local_swa_window > 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const sw = SwaAttnShape{
                    .num_chunks = num_active_chunks,
                    .prefix_len = r_l,
                    .chunk_size = c_l,
                    .num_tokens = num_tokens,
                    .swa_window = cfg.local_swa_window,
                };
                const pref_rows = num_active_chunks * r_l;
                const seq_rows = sw.seqRows();
                const dec_in = self.act_arena.allocFloats(batch_size * seq_rows * d_dec);
                const dec_out = self.act_arena.allocFloats(batch_size * seq_rows * d_dec);
                for (0..batch_size) |b| {
                    const dst = dec_in.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const conv_src = conv_prefixes[0].data[b * n_curr * r_l * d_dec ..][0 .. pref_rows * d_dec];
                    @memcpy(dst[0 .. pref_rows * d_dec], conv_src);
                    const tok_src = dec_token_inputs.data[b * seq_len * d_dec ..][0 .. num_tokens * d_dec];
                    @memcpy(dst[pref_rows * d_dec .. seq_rows * d_dec], tok_src);
                }
                _ = try self.batchedStackForwardGpuWithSwa(
                    stack_cfg,
                    &self.params.w.levels[0].decoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                    dec_in,
                    batch_size,
                    seq_rows,
                    0,
                    sw,
                    dec_out,
                    fwd_sub_out,
                    fwd_act_bf16,
                    false,
                );
                for (0..batch_size) |b| {
                    const src = dec_out.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const dst = dec_reconstructions[0].data[b * seq_len * d_dec ..][0 .. seq_len * d_dec];
                    @memcpy(dst[0..d_dec], src[(r_l - 1) * d_dec .. r_l * d_dec]);
                    @memcpy(dst[d_dec .. seq_len * d_dec], src[pref_rows * d_dec .. seq_rows * d_dec]);
                }
            } else {
                const start_off = (r_l - 1) * d_dec;
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const total_chunks = batch_size * full_chunks;
                    const dec_in = self.act_arena.allocFloats(total_chunks * local_len * d_dec);
                    const dec_out = self.act_arena.allocFloats(total_chunks * local_len * d_dec);
                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const dst = dec_in.data[chunk_idx * local_len * d_dec ..][0 .. local_len * d_dec];
                            const conv_idx = b * n_curr + g0;
                            @memcpy(dst[0 .. r_l * d_dec], conv_prefixes[lvl].data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec]);
                            if (c_l > 1) {
                                const base = b * hist_seq_len + g0 * c_l;
                                @memcpy(dst[r_l * d_dec .. local_len * d_dec], hist_stream.data[base * d_dec .. (base + c_l - 1) * d_dec]);
                            }
                        }
                    }
                    _ = try self.batchedStackForwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        dec_in,
                        total_chunks,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        false,
                    );
                    for (0..batch_size) |b| {
                        for (0..full_chunks) |g0| {
                            const chunk_idx = b * full_chunks + g0;
                            const src = dec_out.data[chunk_idx * local_len * d_dec + start_off ..][0 .. c_l * d_dec];
                            const dst_base = (b * n_child + g0 * c_l) * d_dec;
                            @memcpy(dec_reconstructions[lvl].data[dst_base..][0 .. c_l * d_dec], src);
                        }
                    }
                }
                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const dec_in = self.act_arena.allocFloats(batch_size * local_len * d_dec);
                    const dec_out = self.act_arena.allocFloats(batch_size * local_len * d_dec);
                    const g0 = full_chunks;
                    for (0..batch_size) |b| {
                        const dst = dec_in.data[b * local_len * d_dec ..][0 .. local_len * d_dec];
                        const conv_idx = b * n_curr + g0;
                        @memcpy(dst[0 .. r_l * d_dec], conv_prefixes[lvl].data[conv_idx * r_l * d_dec ..][0 .. r_l * d_dec]);
                        if (tail_m > 1) {
                            const base = b * hist_seq_len + g0 * c_l;
                            @memcpy(dst[r_l * d_dec .. local_len * d_dec], hist_stream.data[base * d_dec .. (base + tail_m - 1) * d_dec]);
                        }
                    }
                    _ = try self.batchedStackForwardGpu(
                        stack_cfg,
                        &self.params.w.levels[lvl].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[lvl].decoder else null,
                        dec_in,
                        batch_size,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
                        fwd_act_bf16,
                        false,
                    );
                    for (0..batch_size) |b| {
                        const src = dec_out.data[b * local_len * d_dec + start_off ..][0 .. tail_m * d_dec];
                        const dst_base = (b * n_child + g0 * c_l) * d_dec;
                        @memcpy(dec_reconstructions[lvl].data[dst_base..][0 .. tail_m * d_dec], src);
                    }
                }
            }
        }

        // 4. Frozen base `lm_head` + exact `topk_extract_f32` (`T = 1.0`) in ONE CommandBuffer!
        const logits = self.act_arena.allocFloats(batch_size * seq_len * vocab_size);
        const top_ids = self.act_arena.allocU32s(batch_size * seq_len * eff_top_k);
        const top_probs = self.act_arena.allocFloats(batch_size * seq_len * eff_top_k);
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            if (use_bf16) {
                const ab = fwd_act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, dec_reconstructions[0].slice, ab, batch_size * seq_len * d_0_dec);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(
                    &enc,
                    ab,
                    self.params.w_bf16.?.lm_head.slice,
                    null,
                    logits.slice,
                    batch_size * seq_len,
                    vocab_size,
                    d_0_dec,
                );
            } else {
                try self.train_kernels.encodeMatmul(
                    &enc,
                    dec_reconstructions[0].slice,
                    self.params.w.lm_head.slice,
                    null,
                    logits.slice,
                    batch_size * seq_len,
                    vocab_size,
                    d_0_dec,
                );
            }
            enc.memoryBarrier();
            try self.train_kernels.encodeTopKExtract(
                &enc,
                logits.slice,
                top_ids.slice,
                top_probs.slice,
                batch_size,
                seq_len,
                vocab_size,
                eff_top_k,
                false,
                true,
                1.0,
            );
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "mtp_base_lm_topk");
        }

        return .{
            .h_base = dec_reconstructions[0],
            .u_chunks = conv_prefixes[0],
            .base_top_ids = top_ids,
            .base_top_probs = top_probs,
            .n_chunks_1 = n_counts[1],
            .top_k = eff_top_k,
        };
    }
};

// ---------------------------------------------------------------------------
// High-Level Metal GPU Distillation Loop (Supports Online GPU Teacher & Top-K Cache)
// ---------------------------------------------------------------------------

pub const MetalDistillConfig = struct {
    steps: usize = 120,
    batch_size: usize = 16,
    seed: u64 = 42,
    adapter_lr: f32 = 1e-3,
    min_lr: f32 = 1e-4,
    backbone_lr_scale: f32 = 0.1,
    vocab_lr_scale: f32 = 0.15,
    loop_lr_scale: f32 = 10.0,
    indexer_lr_scale: f32 = 5.0,
    moe_lr_scale: f32 = 1.0,
    indexer_loss_weight: f32 = 0.0,
    indexer_prose_loss_weight: f32 = 0.0,
    indexer_tau: f32 = 1.0,
    indexer_enc_grad_scale: f32 = 1.0,
    /// Optional 1-to-1 per-window needle supervision metadata matching `train_windows` (ADR-0007).
    needle_targets: ?[]const ?NeedleSupervisionTarget = null,
    weight_decay: f32 = 0.01,
    grad_clip_norm: f32 = 1.0,
    warmup_steps: usize = 20,
    distill: DistillLossConfig = .{},
    log_every: usize = 20,
    /// If > 0, evaluates held-out validation PPL on GPU every `eval_every` steps!
    eval_every: usize = 0,
    eval_batch_size: usize = 8,
    precision: TrainPrecision = .f32,
    kl_mode: KlMode = .full,
    /// Probability `p in [0, 1]` of 1-step RecGen scheduled latent rollout (`X_hat^(L-1) -> chunker[L]`, ADR-0003).
    rec_scheduled_p: f32 = 0.0,
};

/// Runs Metal GPU-accelerated masked distillation on `weights` in-place.
/// Accepts EITHER `teacher_runner` (exact full-vocab online GPU teacher KL — zero cache!)
/// OR `distill_cache` (precomputed top-K teacher targets) OR neither (pure token CE + L_rec).
pub fn calibratePhotonMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    weights: *PhotonWeights,
    mask: TrainableMask,
    train_windows: []const []const u32,
    teacher_runner: ?*MetalTeacherRunner,
    distill_cache: ?*const TeacherDistillCache,
    val_windows: []const []const u32,
    cfg: MetalDistillConfig,
    log_writer: ?*std.Io.Writer,
) Error!calibrate.CalibrateSummary {
    if (train_windows.len == 0) return error.EmptyCorpus;
    const trainable_params = mask.countTrainableParams(weights);
    if (trainable_params == 0) return error.NoTrainableParameters;

    var engine = try MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, profiler, weights.config, cfg.precision);
    defer engine.deinit();
    try engine.uploadWeights(weights);
    engine.params.zeroAllGrads();
    const use_ema = cfg.distill.loss_cfg.rec_loss_mode == .jepa_smooth_l1 and
        cfg.distill.loss_cfg.rec_ema_decay > 0.0 and
        weights.config.num_levels >= 2;
    if (use_ema) {
        try engine.initEmaLowerEncoder();
    }

    const adamw_cfg = training.AdamWConfig{
        .lr = cfg.adapter_lr,
        .min_lr = cfg.min_lr,
        .beta1 = 0.9,
        .beta2 = 0.95,
        .eps = 1e-8,
        .weight_decay = cfg.weight_decay,
        .grad_clip_norm = cfg.grad_clip_norm,
        .warmup_steps = @min(cfg.warmup_steps, @max(cfg.steps / 5, 1)),
        .total_steps = cfg.steps,
    };
    var opt = try MetalDiffAdamW.init(
        allocator,
        device,
        train_kernels,
        profiler,
        &engine.params,
        &mask,
        cfg.backbone_lr_scale,
        cfg.vocab_lr_scale,
        cfg.loop_lr_scale,
        cfg.indexer_lr_scale,
        cfg.moe_lr_scale,
        adamw_cfg,
    );
    defer opt.deinit();

    const batch_windows = try allocator.alloc([]const u32, cfg.batch_size);
    defer allocator.free(batch_windows);
    const batch_indices = try allocator.alloc(usize, cfg.batch_size);
    defer allocator.free(batch_indices);
    const batch_needle_targets: []?NeedleSupervisionTarget = if (cfg.needle_targets != null)
        try allocator.alloc(?NeedleSupervisionTarget, cfg.batch_size)
    else
        &.{};
    defer if (batch_needle_targets.len > 0) allocator.free(batch_needle_targets);
    const meta_stride_top = try weights.config.cumStride(weights.config.num_levels);
    const want_teacher_block_attn = weights.config.lightning_indexer_dim > 0 and cfg.indexer_prose_loss_weight > 0.0 and teacher_runner != null;

    const seq_len = train_windows[0].len;
    const top_k = if (distill_cache) |dc| dc.top_k else 0;
    const batch_ids: []u32 = if (teacher_runner == null and distill_cache != null and top_k > 0)
        try allocator.alloc(u32, cfg.batch_size * (seq_len - 1) * top_k)
    else
        &.{};
    defer if (batch_ids.len > 0) allocator.free(batch_ids);
    const batch_probs: []f32 = if (teacher_runner == null and distill_cache != null and top_k > 0)
        try allocator.alloc(f32, cfg.batch_size * (seq_len - 1) * top_k)
    else
        &.{};
    defer if (batch_probs.len > 0) allocator.free(batch_probs);

    var rng = DeterministicRng.init(cfg.seed);
    const inv_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size));

    const start_ns = nowNs();
    var initial_nll: f64 = 0.0;
    var final_nll: f64 = 0.0;
    var initial_kl: f64 = 0.0;
    var final_kl: f64 = 0.0;
    var initial_rec: f64 = 0.0;
    var final_rec: f64 = 0.0;
    var tokens_processed: u64 = 0;

    for (0..cfg.steps) |step_idx| {
        for (0..cfg.batch_size) |bi| {
            const wi: usize = @intCast(rng.nextU64() % train_windows.len);
            batch_indices[bi] = wi;
            batch_windows[bi] = train_windows[wi];
            if (cfg.needle_targets) |nts| {
                batch_needle_targets[bi] = nts[wi];
            }
        }

        var teacher_ba_slice: ?[]const f32 = null;
        var teacher_ba_metas: usize = 0;
        const ba_stride: usize = if (want_teacher_block_attn) meta_stride_top else 0;

        const distill_src: DistillTargetSource = if (teacher_runner != null and (cfg.distill.lambda_kl > 0.0 or want_teacher_block_attn)) blk: {
            if (cfg.kl_mode == .topk64) {
                const tk = try teacher_runner.?.forwardBatchTopKWithBlockAttn(batch_windows, calibrate.DISTILL_TOP_K, cfg.distill.temperature, ba_stride);
                if (tk.block_attn) |ba| {
                    teacher_ba_slice = ba.data;
                    teacher_ba_metas = tk.block_attn_metas;
                }
                break :blk if (cfg.distill.lambda_kl > 0.0)
                    .{ .online_teacher_topk = .{ .ids = tk.ids.slice, .probs = tk.probs.slice, .top_k = tk.top_k } }
                else
                    .none;
            } else {
                const tl = try teacher_runner.?.forwardBatchLogitsWithBlockAttn(batch_windows, ba_stride);
                if (tl.block_attn) |ba| {
                    teacher_ba_slice = ba.data;
                    teacher_ba_metas = tl.block_attn_metas;
                }
                break :blk if (cfg.distill.lambda_kl > 0.0)
                    .{ .online_teacher_logits = tl.logits.slice }
                else
                    .none;
            }
        } else if (distill_cache != null and top_k > 0 and cfg.distill.lambda_kl > 0.0) blk: {
            const dc = distill_cache.?;
            const stride = (seq_len - 1) * top_k;
            for (0..cfg.batch_size) |bi| {
                const wi = batch_indices[bi];
                @memcpy(batch_ids[bi * stride ..][0..stride], dc.windowIds(wi));
                @memcpy(batch_probs[bi * stride ..][0..stride], dc.windowProbs(wi));
            }
            break :blk .{ .topk_cache = .{ .ids = batch_ids, .probs = batch_probs, .top_k = top_k } };
        } else .none;

        const use_sched = if (cfg.rec_scheduled_p > 0.0 and weights.config.num_levels >= 2) blk_s: {
            const roll_u: f32 = @as(f32, @floatFromInt(rng.nextU64() >> 40)) / 16777216.0;
            break :blk_s roll_u < cfg.rec_scheduled_p;
        } else false;

        const res = try engine.forwardBackwardBatchDistillEx(
            batch_windows,
            &mask,
            distill_src,
            cfg.distill,
            inv_batch,
            true,
            .{
                .use_scheduled_rollout = use_sched,
                .use_ema_target = use_ema,
                .needle_targets = if (batch_needle_targets.len > 0) batch_needle_targets else null,
                .teacher_block_attn = teacher_ba_slice,
                .teacher_block_attn_metas = teacher_ba_metas,
                .indexer_loss_weight = cfg.indexer_loss_weight,
                .indexer_prose_loss_weight = cfg.indexer_prose_loss_weight,
                .indexer_tau = cfg.indexer_tau,
                .indexer_enc_grad_scale = cfg.indexer_enc_grad_scale,
            },
        );
        tokens_processed += @intCast(res.valid_targets);

        const opt_res = try opt.step(true);
        if (use_ema) {
            try engine.updateEmaLowerEncoder(cfg.distill.loss_cfg.rec_ema_decay);
        }

        if (step_idx == 0) {
            initial_nll = res.token_nll;
            initial_kl = res.kl_loss;
            initial_rec = res.rec_loss;
        }
        final_nll = res.token_nll;
        final_kl = res.kl_loss;
        final_rec = res.rec_loss;

        const do_log = cfg.log_every > 0 and ((step_idx + 1) % cfg.log_every == 0 or step_idx == 0 or step_idx + 1 == cfg.steps);
        const do_val = cfg.eval_every > 0 and ((step_idx + 1) % cfg.eval_every == 0) and (step_idx + 1 < cfg.steps);

        if (log_writer) |lw| {
            if (do_log or do_val) {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(tokens_processed)) / elapsed_s else 0.0;
                if (do_val) {
                    const mid_val = try engine.evalWindowsMetal(val_windows, cfg.distill.loss_cfg, cfg.eval_batch_size);
                    if (weights.config.hasCoarseMoE()) {
                        const max_ent = @log(@as(f64, @floatFromInt(weights.config.moe_num_experts)));
                        lw.print("  step {d:4}/{d} ({d:8} tok) | train_nll={d:.4} kl={d:.4} l_rec={d:.4} moe_lb={d:.3} moe_ent={d:.3}/{d:.3} | VAL_NLL={d:.4} VAL_PPL={d:.2} VAL_LREC={d:.4} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                            step_idx + 1,
                            cfg.steps,
                            tokens_processed,
                            res.token_nll,
                            res.kl_loss,
                            res.rec_loss,
                            res.moe_lb_loss,
                            res.moe_entropy,
                            max_ent,
                            mid_val.token_nll,
                            mid_val.perplexity,
                            mid_val.rec_loss,
                            opt_res.lr,
                            opt_res.grad_norm,
                            elapsed_s,
                            tps,
                        }) catch {};
                    } else if (weights.config.lightning_indexer_dim > 0) {
                        lw.print("  step {d:4}/{d} ({d:8} tok) | train_nll={d:.4} kl={d:.4} l_rec={d:.4} idx_n={d:.4} idx_p={d:.4} idx_hit={d:.0}%({d}) | VAL_NLL={d:.4} VAL_PPL={d:.2} VAL_LREC={d:.4} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                            step_idx + 1,
                            cfg.steps,
                            tokens_processed,
                            res.token_nll,
                            res.kl_loss,
                            res.rec_loss,
                            res.indexer_needle_loss,
                            res.indexer_prose_loss,
                            res.indexer_needle_hit * 100.0,
                            res.indexer_needle_count,
                            mid_val.token_nll,
                            mid_val.perplexity,
                            mid_val.rec_loss,
                            opt_res.lr,
                            opt_res.grad_norm,
                            elapsed_s,
                            tps,
                        }) catch {};
                    } else {
                        lw.print("  step {d:4}/{d} ({d:8} tok) | train_nll={d:.4} kl={d:.4} l_rec={d:.4} | VAL_NLL={d:.4} VAL_PPL={d:.2} VAL_LREC={d:.4} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                            step_idx + 1,
                            cfg.steps,
                            tokens_processed,
                            res.token_nll,
                            res.kl_loss,
                            res.rec_loss,
                            mid_val.token_nll,
                            mid_val.perplexity,
                            mid_val.rec_loss,
                            opt_res.lr,
                            opt_res.grad_norm,
                            elapsed_s,
                            tps,
                        }) catch {};
                    }
                } else {
                    if (weights.config.hasCoarseMoE()) {
                        const max_ent = @log(@as(f64, @floatFromInt(weights.config.moe_num_experts)));
                        lw.print("  step {d:4}/{d} ({d:8} tok) | nll={d:.4} ppl={d:.2} kl={d:.4} l_rec={d:.4} moe_lb={d:.3} moe_ent={d:.3}/{d:.3} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                            step_idx + 1,
                            cfg.steps,
                            tokens_processed,
                            res.token_nll,
                            @exp(res.token_nll),
                            res.kl_loss,
                            res.rec_loss,
                            res.moe_lb_loss,
                            res.moe_entropy,
                            max_ent,
                            opt_res.lr,
                            opt_res.grad_norm,
                            elapsed_s,
                            tps,
                        }) catch {};
                    } else if (weights.config.lightning_indexer_dim > 0) {
                        lw.print("  step {d:4}/{d} ({d:8} tok) | nll={d:.4} ppl={d:.2} kl={d:.4} l_rec={d:.4} idx_n={d:.4} idx_p={d:.4} idx_hit={d:.0}%({d}) | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                            step_idx + 1,
                            cfg.steps,
                            tokens_processed,
                            res.token_nll,
                            @exp(res.token_nll),
                            res.kl_loss,
                            res.rec_loss,
                            res.indexer_needle_loss,
                            res.indexer_prose_loss,
                            res.indexer_needle_hit * 100.0,
                            res.indexer_needle_count,
                            opt_res.lr,
                            opt_res.grad_norm,
                            elapsed_s,
                            tps,
                        }) catch {};
                    } else {
                        lw.print("  step {d:4}/{d} ({d:8} tok) | nll={d:.4} ppl={d:.2} kl={d:.4} l_rec={d:.4} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                            step_idx + 1,
                            cfg.steps,
                            tokens_processed,
                            res.token_nll,
                            @exp(res.token_nll),
                            res.kl_loss,
                            res.rec_loss,
                            opt_res.lr,
                            opt_res.grad_norm,
                            elapsed_s,
                            tps,
                        }) catch {};
                    }
                }
                lw.flush() catch {};
            }
        }
    }

    if (cfg.steps > 0) {
        weights.is_synthetic_fixture = false;
    }
    const elapsed_ns = nowNs() -| start_ns;
    const val_eval = try engine.evalWindowsMetal(val_windows, cfg.distill.loss_cfg, cfg.eval_batch_size);
    try engine.params.downloadWeights(weights);

    return .{
        .steps_run = cfg.steps,
        .trainable_params = trainable_params,
        .total_params = weights.totalParams(),
        .tokens_processed = tokens_processed,
        .elapsed_ns = elapsed_ns,
        .initial_step_nll = initial_nll,
        .final_step_nll = final_nll,
        .initial_step_kl = initial_kl,
        .final_step_kl = final_kl,
        .initial_step_rec = initial_rec,
        .final_step_rec = final_rec,
        .val_eval = val_eval,
    };
}

/// Standalone single-step Metal GPU masked forward+backward entrypoint for strict CPU-vs-Metal gradient parity testing.
/// Downloads ALL parameter gradients into `all_grads_out` (including frozen tensors so callers can assert exact `0.0`).
pub fn photonForwardBackwardDistillMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    weights: *const PhotonWeights,
    mask: *const TrainableMask,
    all_grads_out: *PhotonWeights,
    tokens: []const u32,
    distill_ids: ?[]const u32,
    distill_probs: ?[]const f32,
    distill_top_k: usize,
    cfg_loss: DistillLossConfig,
    loss_scale: f32,
) Error!StepLossMetrics {
    return photonForwardBackwardDistillMetalWithPrecision(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        weights,
        mask,
        all_grads_out,
        tokens,
        distill_ids,
        distill_probs,
        distill_top_k,
        cfg_loss,
        loss_scale,
        .f32,
    );
}

/// Precision-selectable single-step Metal GPU masked forward+backward entrypoint (`f32` or `bf16-nax`).
pub fn photonForwardBackwardDistillMetalWithPrecision(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    weights: *const PhotonWeights,
    mask: *const TrainableMask,
    all_grads_out: *PhotonWeights,
    tokens: []const u32,
    distill_ids: ?[]const u32,
    distill_probs: ?[]const f32,
    distill_top_k: usize,
    cfg_loss: DistillLossConfig,
    loss_scale: f32,
    precision: TrainPrecision,
) Error!StepLossMetrics {
    var engine = try MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, precision);
    defer engine.deinit();

    try engine.uploadWeights(weights);
    engine.params.zeroAllGrads();

    const batch = [_][]const u32{tokens};
    const src: DistillTargetSource = if (distill_ids != null and distill_probs != null and distill_top_k > 0)
        .{ .topk_cache = .{ .ids = distill_ids.?, .probs = distill_probs.?, .top_k = distill_top_k } }
    else
        .none;

    const res = try engine.forwardBackwardBatchDistill(&batch, mask, src, cfg_loss, loss_scale, true);
    try engine.params.downloadAllGrads(all_grads_out);
    return res;
}

/// Standalone single-step Metal GPU forward+backward entrypoint with Lightning Indexer supervision
/// (`step_opts`) for exact finite-difference gradient verification (ADR-0007).
pub fn photonForwardBackwardIndexerMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    weights: *const PhotonWeights,
    mask: *const TrainableMask,
    all_grads_out: *PhotonWeights,
    batch_tokens: []const []const u32,
    cfg_loss: DistillLossConfig,
    loss_scale: f32,
    step_opts: DistillStepOptions,
) Error!StepLossMetrics {
    var engine = try MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, .f32);
    defer engine.deinit();

    try engine.uploadWeights(weights);
    engine.params.zeroAllGrads();

    const res = try engine.forwardBackwardBatchDistillEx(batch_tokens, mask, .none, cfg_loss, loss_scale, true, step_opts);
    try engine.params.downloadAllGrads(all_grads_out);
    return res;
}

// ---------------------------------------------------------------------------
// Stage-0 Direct Teacher Hidden-State Alignment Loop & Parity Entrypoint
// ---------------------------------------------------------------------------

pub const Stage0Config = struct {
    steps: usize = 400,
    batch_size: usize = 32,
    seed: u64 = 42,
    adapter_lr: f32 = 1.5e-3,
    min_lr: f32 = 1.5e-4,
    backbone_lr_scale: f32 = 0.25,
    loop_lr_scale: f32 = 10.0,
    weight_decay: f32 = 0.01,
    grad_clip_norm: f32 = 1.0,
    warmup_steps: usize = 40,
    loss: HiddenAlignLossConfig = .{},
    tap_spec: TeacherTapSpec = .{},
    log_every: usize = 40,
    eval_every: usize = 100,
    eval_batch_size: usize = 8,
    precision: TrainPrecision = .bf16_nax,
};

pub const Stage0Summary = struct {
    steps_run: usize,
    trainable_params: u64,
    total_params: u64,
    tokens_processed: u64,
    elapsed_ns: u64,
    initial_mse: f64,
    final_mse: f64,
    initial_cos_dist: f64,
    final_cos_dist: f64,
    initial_rec: f64,
    final_rec: f64,
    val_eval: training.EvalMetrics,
};

/// Runs Stage-0 MOHAWK-style direct teacher hidden-state alignment on Metal GPU,
/// matching `dec[1]` pre-`lm_head` hidden states onto `H_t[final]` + optional intermediate stack taps + `alpha * L_rec`,
/// completely skipping `[B*T, 49152]` `lm_head` forward/backward and 49K softmax!
pub fn calibrateStage0HiddenMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    weights: *PhotonWeights,
    mask: TrainableMask,
    train_windows: []const []const u32,
    teacher_runner: *MetalTeacherRunner,
    val_windows: []const []const u32,
    cfg: Stage0Config,
    log_writer: ?*std.Io.Writer,
) Error!Stage0Summary {
    if (train_windows.len == 0) return error.EmptyCorpus;
    const trainable_params = mask.countTrainableParams(weights);
    if (trainable_params == 0) return error.NoTrainableParameters;

    var engine = try MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, profiler, weights.config, cfg.precision);
    defer engine.deinit();
    try engine.uploadWeights(weights);
    engine.params.zeroAllGrads();

    const adamw_cfg = training.AdamWConfig{
        .lr = cfg.adapter_lr,
        .min_lr = cfg.min_lr,
        .beta1 = 0.9,
        .beta2 = 0.95,
        .eps = 1e-8,
        .weight_decay = cfg.weight_decay,
        .grad_clip_norm = cfg.grad_clip_norm,
        .warmup_steps = @min(cfg.warmup_steps, @max(cfg.steps / 5, 1)),
        .total_steps = cfg.steps,
    };
    var opt = try MetalDiffAdamW.init(
        allocator,
        device,
        train_kernels,
        profiler,
        &engine.params,
        &mask,
        cfg.backbone_lr_scale,
        0.0,
        cfg.loop_lr_scale,
        1.0,
        1.0,
        adamw_cfg,
    );
    defer opt.deinit();

    const batch_windows = try allocator.alloc([]const u32, cfg.batch_size);
    defer allocator.free(batch_windows);

    var rng = DeterministicRng.init(cfg.seed);
    const inv_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size));

    const start_ns = nowNs();
    var initial_mse: f64 = 0.0;
    var final_mse: f64 = 0.0;
    var initial_cos: f64 = 0.0;
    var final_cos: f64 = 0.0;
    var initial_rec: f64 = 0.0;
    var final_rec: f64 = 0.0;
    var tokens_processed: u64 = 0;

    for (0..cfg.steps) |step_idx| {
        for (0..cfg.batch_size) |bi| {
            const wi: usize = @intCast(rng.nextU64() % train_windows.len);
            batch_windows[bi] = train_windows[wi];
        }

        const t_h = try teacher_runner.forwardBatchHiddenStates(batch_windows, cfg.tap_spec);
        const res = try engine.forwardBackwardBatchHiddenAlign(
            batch_windows,
            &mask,
            t_h,
            cfg.loss,
            inv_batch,
            true,
        );
        tokens_processed += @intCast(res.valid_targets);

        const opt_res = try opt.step(true);

        if (step_idx == 0) {
            initial_mse = res.final_mse;
            initial_cos = res.final_cos_dist;
            initial_rec = res.rec_loss;
        }
        final_mse = res.final_mse;
        final_cos = res.final_cos_dist;
        final_rec = res.rec_loss;

        const do_log = cfg.log_every > 0 and ((step_idx + 1) % cfg.log_every == 0 or step_idx == 0 or step_idx + 1 == cfg.steps);
        const do_val = cfg.eval_every > 0 and ((step_idx + 1) % cfg.eval_every == 0) and (step_idx + 1 < cfg.steps);

        if (log_writer) |lw| {
            if (do_log or do_val) {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(tokens_processed)) / elapsed_s else 0.0;
                if (do_val) {
                    const mid_val = try engine.evalWindowsMetal(val_windows, cfg.loss.loss_cfg, cfg.eval_batch_size);
                    lw.print("  [S0] step {d:4}/{d} ({d:8} tok) | mse={d:.4} cos_d={d:.4} aux={d:.4} l_rec={d:.4} | VAL_NLL={d:.4} VAL_PPL={d:.2} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                        step_idx + 1,
                        cfg.steps,
                        tokens_processed,
                        res.final_mse,
                        res.final_cos_dist,
                        res.aux_loss,
                        res.rec_loss,
                        mid_val.token_nll,
                        mid_val.perplexity,
                        opt_res.lr,
                        opt_res.grad_norm,
                        elapsed_s,
                        tps,
                    }) catch {};
                } else {
                    lw.print("  [S0] step {d:4}/{d} ({d:8} tok) | mse={d:.4} cos_d={d:.4} aux={d:.4} l_rec={d:.4} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                        step_idx + 1,
                        cfg.steps,
                        tokens_processed,
                        res.final_mse,
                        res.final_cos_dist,
                        res.aux_loss,
                        res.rec_loss,
                        opt_res.lr,
                        opt_res.grad_norm,
                        elapsed_s,
                        tps,
                    }) catch {};
                }
                lw.flush() catch {};
            }
        }
    }

    if (cfg.steps > 0) {
        weights.is_synthetic_fixture = false;
    }
    const elapsed_ns = nowNs() -| start_ns;
    const val_eval = try engine.evalWindowsMetal(val_windows, cfg.loss.loss_cfg, cfg.eval_batch_size);
    try engine.params.downloadWeights(weights);

    return .{
        .steps_run = cfg.steps,
        .trainable_params = trainable_params,
        .total_params = weights.totalParams(),
        .tokens_processed = tokens_processed,
        .elapsed_ns = elapsed_ns,
        .initial_mse = initial_mse,
        .final_mse = final_mse,
        .initial_cos_dist = initial_cos,
        .final_cos_dist = final_cos,
        .initial_rec = initial_rec,
        .final_rec = final_rec,
        .val_eval = val_eval,
    };
}

/// Single-sequence Stage-0 Metal GPU forward+backward entrypoint for strict CPU-vs-Metal gradient parity testing.
pub fn photonForwardBackwardHiddenAlignMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    weights: *const PhotonWeights,
    mask: *const TrainableMask,
    all_grads_out: *PhotonWeights,
    tokens: []const u32,
    teacher_h_final: []const f32,
    teacher_h_e1: ?[]const f32,
    teacher_h_e2: ?[]const f32,
    teacher_h_d2: ?[]const f32,
    cfg_loss: HiddenAlignLossConfig,
    loss_scale: f32,
) Error!HiddenAlignMetrics {
    var engine = try MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, .f32);
    defer engine.deinit();
    try engine.uploadWeights(weights);
    engine.params.zeroAllGrads();

    // Stage teacher hidden states into a temporary shared arena
    var t_arena = SharedArena.init(allocator);
    defer t_arena.deinit();
    var bytes: usize = 0;
    SharedArena.sizeFloats(&bytes, teacher_h_final.len);
    if (teacher_h_e1) |s| SharedArena.sizeFloats(&bytes, s.len);
    if (teacher_h_e2) |s| SharedArena.sizeFloats(&bytes, s.len);
    if (teacher_h_d2) |s| SharedArena.sizeFloats(&bytes, s.len);
    try t_arena.ensureCapacity(device, bytes + 256);

    const v_final = t_arena.allocFloats(teacher_h_final.len);
    @memcpy(v_final.data, teacher_h_final);
    const v_e1: ?SharedView = if (teacher_h_e1) |s| blk: {
        const v = t_arena.allocFloats(s.len);
        @memcpy(v.data, s);
        break :blk v;
    } else null;
    const v_e2: ?SharedView = if (teacher_h_e2) |s| blk: {
        const v = t_arena.allocFloats(s.len);
        @memcpy(v.data, s);
        break :blk v;
    } else null;
    const v_d2: ?SharedView = if (teacher_h_d2) |s| blk: {
        const v = t_arena.allocFloats(s.len);
        @memcpy(v.data, s);
        break :blk v;
    } else null;

    const batch = [_][]const u32{tokens};
    const res = try engine.forwardBackwardBatchHiddenAlign(
        &batch,
        mask,
        .{ .h_final = v_final, .h_e1 = v_e1, .h_e2 = v_e2, .h_d2 = v_d2 },
        cfg_loss,
        loss_scale,
        true,
    );
    try engine.params.downloadAllGrads(all_grads_out);
    return res;
}

// ---------------------------------------------------------------------------
// Closed-Form FP64 Cholesky Ridge Regression Adapter Init (`--ridge-init`)
// ---------------------------------------------------------------------------

pub const RidgeInitReport = struct {
    num_windows: usize,
    chunker2_metrics: ?conv_init.RidgeSolveMetrics = null,
    conv2_metrics: ?conv_init.RidgeSolveMetrics = null,
    conv1_metrics: conv_init.RidgeSolveMetrics,
    elapsed_ns: u64,
};

/// Initializes PHOTON adapters (`chunker[2]` for `L=2`, `conv[2]` for `L=2`, `conv[1]` for `L=1/2`, and `start_latent`)
/// onto the dense teacher's empirical hidden-state manifold BEFORE Step 1 of SGD using exact closed-form FP64
/// Cholesky Ridge Regression `(X_c^T X_c + lambda * I)^-1 X_c^T Y_c` over `cal_windows`.
pub fn ridgeInitAdaptersMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    teacher_runner: *MetalTeacherRunner,
    weights: *PhotonWeights,
    mapping: conv_init.LayerMapping,
    cal_windows: []const []const u32,
    lambda_rel: f64,
    precision: TrainPrecision,
    log_writer: ?*std.Io.Writer,
) Error!RidgeInitReport {
    if (cal_windows.len == 0) return error.EmptyCorpus;
    const t_start = nowNs();
    const cfg = &weights.config;
    const num_levels = cfg.num_levels;
    const d = cfg.d_model;
    const seq_len = cal_windows[0].len;
    const n_win = cal_windows.len;
    const cal_batch: usize = @min(n_win, 16);

    const c1 = cfg.chunk_sizes[0];
    const r1 = cfg.prefix_lens[0];
    const n1 = (seq_len + c1 - 1) / c1;
    const c2: usize = if (num_levels >= 2) cfg.chunk_sizes[1] else 1;
    const r2: usize = if (num_levels >= 2) cfg.prefix_lens[1] else 1;
    const stride2 = c1 * c2;
    const q2: usize = if (num_levels >= 2) seq_len / stride2 else 0;
    const n2: usize = if (num_levels >= 2) (seq_len + stride2 - 1) / stride2 else 0;

    // 1. Collect exact teacher pre-layer hidden states across `cal_windows` in batches
    const tap_before_enc2: ?usize = if (num_levels >= 2 and mapping.enc2_layers[0] > 0) mapping.enc2_layers[0] - 1 else null;
    const tap_before_dec2: ?usize = if (num_levels >= 2 and mapping.dec2_layers[0] > 0) mapping.dec2_layers[0] - 1 else null;
    const tap_before_dec1: usize = if (mapping.dec1_layers[0] > 0)
        mapping.dec1_layers[0] - 1
    else if (num_levels >= 2)
        mapping.dec2LastTeacherLayer()
    else
        mapping.enc1LastTeacherLayer();

    const y_chunk2: []f32 = if (num_levels >= 2 and q2 > 0) try allocator.alloc(f32, n_win * q2 * d) else &.{};
    defer if (y_chunk2.len > 0) allocator.free(y_chunk2);
    const y_conv2: []f32 = if (num_levels >= 2 and n2 > 1) try allocator.alloc(f32, n_win * (n2 - 1) * r2 * d) else &.{};
    defer if (y_conv2.len > 0) allocator.free(y_conv2);
    const y_conv1: []f32 = if (n1 > 1) try allocator.alloc(f32, n_win * (n1 - 1) * r1 * d) else &.{};
    defer if (y_conv1.len > 0) allocator.free(y_conv1);

    const taps = TeacherTapSpec{
        .tap_e1 = tap_before_enc2,
        .tap_e2 = tap_before_dec2,
        .tap_d2 = tap_before_dec1,
        .norm_intermediate_taps = false,
    };

    var w_off: usize = 0;
    while (w_off < n_win) {
        const w_end = @min(w_off + cal_batch, n_win);
        const slice = cal_windows[w_off..w_end];
        const t_h = try teacher_runner.forwardBatchHiddenStates(slice, taps);

        for (0..slice.len) |b| {
            const wi = w_off + b;
            if (num_levels >= 2 and q2 > 0 and t_h.h_e1 != null) {
                const h_b = t_h.h_e1.?.data[b * seq_len * d ..][0 .. seq_len * d];
                for (0..q2) |g| {
                    const t_pos = (g + 1) * stride2 - 1;
                    @memcpy(y_chunk2[(wi * q2 + g) * d ..][0..d], h_b[t_pos * d ..][0..d]);
                }
            }
            if (num_levels >= 2 and n2 > 1 and t_h.h_e2 != null) {
                const h_b = t_h.h_e2.?.data[b * seq_len * d ..][0 .. seq_len * d];
                for (1..n2) |g| {
                    const dst_row = y_conv2[(wi * (n2 - 1) + (g - 1)) * r2 * d ..][0 .. r2 * d];
                    for (0..r2) |r| {
                        const base_pos = g * stride2;
                        const t_pos = if (base_pos + r >= r2) base_pos + r - r2 else 0;
                        @memcpy(dst_row[r * d ..][0..d], h_b[t_pos * d ..][0..d]);
                    }
                }
            }
            if (n1 > 1 and t_h.h_d2 != null) {
                const h_b = t_h.h_d2.?.data[b * seq_len * d ..][0 .. seq_len * d];
                for (1..n1) |g| {
                    const dst_row = y_conv1[(wi * (n1 - 1) + (g - 1)) * r1 * d ..][0 .. r1 * d];
                    for (0..r1) |r| {
                        const base_pos = g * c1;
                        const t_pos = if (base_pos + r >= r1) base_pos + r - r1 else 0;
                        @memcpy(dst_row[r * d ..][0..d], h_b[t_pos * d ..][0..d]);
                    }
                }
            }
        }
        w_off = w_end;
    }

    var engine = try MetalDistillEngine.initWithPrecision(allocator, device, train_kernels, photon_kernels, null, weights.config, precision);
    defer engine.deinit();
    try engine.uploadWeights(weights);

    var chunker2_metrics: ?conv_init.RidgeSolveMetrics = null;
    var conv2_metrics: ?conv_init.RidgeSolveMetrics = null;

    // 2. Fit `chunker[2]` (`L == 2` only)
    if (num_levels >= 2 and q2 > 0 and cfg.chunkerTypeAt(1) != .concat) {
        const flat_in = c2 * d;
        const x_chunk2 = try allocator.alloc(f32, n_win * q2 * flat_in);
        defer allocator.free(x_chunk2);

        w_off = 0;
        while (w_off < n_win) {
            const w_end = @min(w_off + cal_batch, n_win);
            const slice = cal_windows[w_off..w_end];
            try engine.collectBatchAdapterInputs(
                slice,
                .enc1_chunk2_in,
                x_chunk2[w_off * q2 * flat_in .. w_end * q2 * flat_in],
                null,
                null,
            );
            w_off = w_end;
        }

        const proj_w: []f32 = switch (weights.levels[1].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .linear => |*cw| try cw.proj_weight.asSliceMut(f32),
            .concat => unreachable,
        };
        const proj_b: []f32 = switch (weights.levels[1].chunker) {
            .rmsnorm_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .pos_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .linear => |*cw| try cw.proj_bias.asSliceMut(f32),
            .concat => unreachable,
        };

        chunker2_metrics = try conv_init.solveRidgeRegression(
            allocator,
            x_chunk2,
            y_chunk2,
            n_win * q2,
            flat_in,
            d,
            lambda_rel,
            proj_w,
            proj_b,
        );
        try engine.uploadWeights(weights);
    }

    // 3. Fit `conv[2]` (`L == 2`) & update `start_latent` to empirical mean of top encoder output
    if (num_levels >= 2 and n2 > 1) {
        const x_conv2 = try allocator.alloc(f32, n_win * (n2 - 1) * d);
        defer allocator.free(x_conv2);
        const sl_sum = try allocator.alloc(f64, d);
        defer allocator.free(sl_sum);
        @memset(sl_sum, 0.0);
        var sl_cnt: usize = 0;

        w_off = 0;
        while (w_off < n_win) {
            const w_end = @min(w_off + cal_batch, n_win);
            const slice = cal_windows[w_off..w_end];
            try engine.collectBatchAdapterInputs(
                slice,
                .enc_top_out,
                x_conv2[w_off * (n2 - 1) * d .. w_end * (n2 - 1) * d],
                sl_sum,
                &sl_cnt,
            );
            w_off = w_end;
        }

        if (weights.start_latent) |*sl| {
            if (sl_cnt > 0) {
                const sl_s = try sl.asSliceMut(f32);
                const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(sl_cnt));
                for (0..d) |j| sl_s[j] = @floatCast(sl_sum[j] * inv_c);
            }
        }

        conv2_metrics = try conv_init.solveRidgeRegression(
            allocator,
            x_conv2,
            y_conv2,
            n_win * (n2 - 1),
            d,
            r2 * d,
            lambda_rel,
            try weights.levels[1].converter.weight.asSliceMut(f32),
            try weights.levels[1].converter.bias.asSliceMut(f32),
        );
        try engine.uploadWeights(weights);
    }

    // 4. Fit `conv[1]` (`L == 1` & `L == 2`)
    var conv1_metrics = conv_init.RidgeSolveMetrics{ .lambda_eff = 0.0, .mse_before_centered = 0.0, .mse_after = 0.0 };
    if (n1 > 1) {
        const x_conv1 = try allocator.alloc(f32, n_win * (n1 - 1) * d);
        defer allocator.free(x_conv1);
        const sl_sum: ?[]f64 = if (num_levels == 1) try allocator.alloc(f64, d) else null;
        defer if (sl_sum) |s| allocator.free(s);
        if (sl_sum) |s| @memset(s, 0.0);
        var sl_cnt: usize = 0;

        w_off = 0;
        while (w_off < n_win) {
            const w_end = @min(w_off + cal_batch, n_win);
            const slice = cal_windows[w_off..w_end];
            try engine.collectBatchAdapterInputs(
                slice,
                .conv1_in,
                x_conv1[w_off * (n1 - 1) * d .. w_end * (n1 - 1) * d],
                sl_sum,
                if (num_levels == 1) &sl_cnt else null,
            );
            w_off = w_end;
        }

        if (num_levels == 1) {
            if (weights.start_latent) |*sl| {
                if (sl_cnt > 0) {
                    const sl_s = try sl.asSliceMut(f32);
                    const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(sl_cnt));
                    for (0..d) |j| sl_s[j] = @floatCast(sl_sum.?[j] * inv_c);
                }
            }
        }

        conv1_metrics = try conv_init.solveRidgeRegression(
            allocator,
            x_conv1,
            y_conv1,
            n_win * (n1 - 1),
            d,
            r1 * d,
            lambda_rel,
            try weights.levels[0].converter.weight.asSliceMut(f32),
            try weights.levels[0].converter.bias.asSliceMut(f32),
        );
    }

    const elapsed_ns = nowNs() -| t_start;
    if (log_writer) |lw| {
        lw.print("  [Ridge Init] {d} windows ({d:.2}s): ", .{ n_win, @as(f64, @floatFromInt(elapsed_ns)) * 1e-9 }) catch {};
        if (chunker2_metrics) |cm| {
            lw.print("chunker[2] mse {d:.4}->{d:.4} | ", .{ cm.mse_before_centered, cm.mse_after }) catch {};
        }
        if (conv2_metrics) |cm| {
            lw.print("conv[2] mse {d:.4}->{d:.4} | ", .{ cm.mse_before_centered, cm.mse_after }) catch {};
        }
        lw.print("conv[1] mse {d:.4}->{d:.4}\n", .{ conv1_metrics.mse_before_centered, conv1_metrics.mse_after }) catch {};
        lw.flush() catch {};
    }

    return .{
        .num_windows = n_win,
        .chunker2_metrics = chunker2_metrics,
        .conv2_metrics = conv2_metrics,
        .conv1_metrics = conv1_metrics,
        .elapsed_ns = elapsed_ns,
    };
}

/// Fast Apple Silicon Metal rollout drift audit (`HierGen` vs `RecGen` over long horizons `192+` tokens)
/// using exact FP32 `MetalSession`s and identical KL / bottleneck cosine formulas as CPU `measureRolloutDrift`.
pub fn measureRolloutDriftMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    weights: *const PhotonWeights,
    prompt: []const u32,
    ref_mode: generation.GenerationMode,
    cmp_mode: generation.GenerationMode,
    steps: usize,
    sampling: generation.SamplingConfig,
) !generation.DriftMetrics {
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, device, weights, .{});
    defer gpu_w.deinit();

    const max_ctx = prompt.len + steps + 16;
    var ref_sess = try metal.MetalSession.init(allocator, device, photon_kernels, &gpu_w, .{
        .mode = ref_mode,
        .max_context_tokens = max_ctx,
        .sampling = sampling,
    });
    defer ref_sess.deinit();

    var cmp_sess = try metal.MetalSession.init(allocator, device, photon_kernels, &gpu_w, .{
        .mode = cmp_mode,
        .max_context_tokens = max_ctx,
        .sampling = sampling,
    });
    defer cmp_sess.deinit();

    try ref_sess.prefill(prompt);
    try cmp_sess.prefill(prompt);

    if (steps == 0) {
        return .{
            .steps = 0,
            .max_logit_abs_diff = 0.0,
            .mean_logit_abs_diff = 0.0,
            .mean_kl_divergence = 0.0,
            .max_kl_divergence = 0.0,
            .mean_rec_cosine_similarity = 1.0,
            .min_rec_cosine_similarity = 1.0,
            .mean_rec_cosine_distance = 0.0,
            .token_agreement_rate = 1.0,
            .matching_tokens = 0,
            .first_token_divergence_step = null,
        };
    }

    var max_abs_diff: f32 = 0.0;
    var sum_abs_diff: f64 = 0.0;
    var total_logit_elems: usize = 0;

    var sum_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;

    var sum_cos: f64 = 0.0;
    var min_cos: f64 = std.math.inf(f64);

    var matching: usize = 0;
    var first_div: ?usize = null;

    for (0..steps) |s| {
        const ref_logits = try ref_sess.nextLogits();
        const cmp_logits = try cmp_sess.nextLogits();

        for (ref_logits, cmp_logits) |rl, cl| {
            const d = @abs(rl - cl);
            if (d > max_abs_diff) max_abs_diff = d;
            sum_abs_diff += @as(f64, @floatCast(d));
        }
        total_logit_elems += ref_logits.len;

        const kl = generation.recgen.computeLogitKl(ref_logits, cmp_logits);
        sum_kl += kl;
        if (kl > max_kl) max_kl = kl;

        const ref_rec = try ref_sess.readActiveBottleneckReconstruction(allocator);
        defer allocator.free(ref_rec);
        const cmp_rec = try cmp_sess.readActiveBottleneckReconstruction(allocator);
        defer allocator.free(cmp_rec);
        const cos = generation.recgen.computeCosineSimilarity(ref_rec, cmp_rec);
        sum_cos += cos;
        if (cos < min_cos) min_cos = cos;

        const ref_step = try ref_sess.stepToken();
        const cmp_step = try cmp_sess.stepToken();

        if (ref_step.token == cmp_step.token) {
            matching += 1;
        } else if (first_div == null) {
            first_div = s;
        }
    }

    const steps_f: f64 = @floatFromInt(steps);
    const mean_cos = sum_cos / steps_f;

    return .{
        .steps = steps,
        .max_logit_abs_diff = max_abs_diff,
        .mean_logit_abs_diff = @floatCast(sum_abs_diff / @as(f64, @floatFromInt(total_logit_elems))),
        .mean_kl_divergence = sum_kl / steps_f,
        .max_kl_divergence = max_kl,
        .mean_rec_cosine_similarity = mean_cos,
        .min_rec_cosine_similarity = min_cos,
        .mean_rec_cosine_distance = 1.0 - mean_cos,
        .token_agreement_rate = @as(f64, @floatFromInt(matching)) / steps_f,
        .matching_tokens = matching,
        .first_token_divergence_step = first_div,
    };
}

// ---------------------------------------------------------------------------
// Frozen-Backbone Parallel MTP Head Trainer (`ADR-0005`)
//   Trains ONLY `mtp.head.{0..K-1}.proj` (`[D, 2*D]`) against frozen base PHOTON
//   hidden states `h_base`, coarse chunk prefix `U_k^(1)[0]`, frozen `dec[1].final_norm`,
//   and frozen `lm_head` using CE + base-model Top-K self-distillation KL (`T = 1.0`).
//   Guarantees `frozen_max_delta == 0.0` across 100% of base PHOTON parameters!
// ---------------------------------------------------------------------------

pub const MtpTrainConfig = struct {
    steps: usize = 1200,
    batch_size: usize = 16,
    eval_batch_size: usize = 8,
    seed: u64 = 42,
    lr: f32 = 3e-3,
    min_lr: f32 = 1e-4,
    warmup_steps: usize = 50,
    weight_decay: f32 = 0.01,
    grad_clip: f32 = 1.0,
    lambda_ce: f32 = 0.2,
    lambda_kl: f32 = 0.8,
    top_k: usize = 64,
    log_every: usize = 100,
    eval_every: usize = 300,
    precision: TrainPrecision = .bf16_nax,
};

pub const MtpEvalMetrics = struct {
    num_heads: usize = 0,
    head_nll: [photon.MAX_MTP_HEADS]f64 = @splat(0.0),
    head_kl: [photon.MAX_MTP_HEADS]f64 = @splat(0.0),
    head_match_rate: [photon.MAX_MTP_HEADS]f64 = @splat(0.0),
    head_rows: [photon.MAX_MTP_HEADS]u64 = @splat(0),
    /// Exact greedy prefix expected tokens/step starting at chunk boundary `m = 0`:
    /// `1 + P(h0) + P(h0 & h1) + ...`
    chunk_start_expected_tau: f64 = 1.0,
};

pub const MtpTrainSummary = struct {
    steps_run: usize,
    tokens_processed: u64,
    initial_eval: MtpEvalMetrics,
    final_eval: MtpEvalMetrics,
    elapsed_ns: u64,
    effective_precision: TrainPrecision,
};

fn computeMtpLr(step: usize, cfg: MtpTrainConfig) f32 {
    if (cfg.warmup_steps > 0 and step < cfg.warmup_steps) {
        const frac: f32 = @as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(cfg.warmup_steps));
        return cfg.lr * frac;
    }
    if (cfg.steps <= cfg.warmup_steps) return cfg.lr;
    const progress: f64 = @as(f64, @floatFromInt(step - cfg.warmup_steps)) / @as(f64, @floatFromInt(cfg.steps - cfg.warmup_steps));
    const clamped = @min(@max(progress, 0.0), 1.0);
    const cos_decay: f64 = 0.5 * (1.0 + @cos(std.math.pi * clamped));
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * @as(f32, @floatCast(cos_decay));
}

pub fn trainMtpHeadsMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    weights: *PhotonWeights,
    train_windows: []const []const u32,
    val_windows: []const []const u32,
    train_cfg: MtpTrainConfig,
    log_writer: ?*std.Io.Writer,
) Error!MtpTrainSummary {
    const cfg = &weights.config;
    const num_heads: usize = cfg.mtp_num_heads;
    if (num_heads == 0 or num_heads > photon.MAX_MTP_HEADS) return error.InvalidHyperparameter;
    if (train_windows.len == 0 or val_windows.len == 0) return error.EmptyBatch;
    const mtp_projs = weights.mtp_head_projs orelse return error.TensorNotFound;
    if (mtp_projs.len != num_heads) return error.ShapeMismatch;

    const d_0_dec = cfg.d0Dec();
    const in_dim = 2 * d_0_dec;
    const proj_elems = d_0_dec * in_dim;
    const vocab_size = cfg.vocab_size;
    const c_1 = cfg.chunk_sizes[0];
    const r_1 = cfg.prefix_lens[0];
    const eff_top_k = @min(@max(train_cfg.top_k, 1), @min(@as(usize, 64), vocab_size));

    const t_start = nowNs();

    // Base frozen PHOTON engine (ONLY ever runs `forwardBaseForMtp`, NEVER mutates base weights!)
    var engine = try MetalDistillEngine.initWithPrecision(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        profiler,
        cfg.*,
        train_cfg.precision,
    );
    defer engine.deinit();
    try engine.uploadWeights(weights);

    const effective_precision = engine.precision;
    const use_bf16 = (effective_precision == .bf16_nax and engine.params.w_bf16 != null);

    // Allocate GPU buffers ONLY for the K lightweight MTP head projections + AdamW states
    var mtp_w: [photon.MAX_MTP_HEADS]?Buffer = @splat(null);
    var mtp_w_bf16: [photon.MAX_MTP_HEADS]?Buffer = @splat(null);
    var mtp_g: [photon.MAX_MTP_HEADS]?Buffer = @splat(null);
    var mtp_m: [photon.MAX_MTP_HEADS]?Buffer = @splat(null);
    var mtp_v: [photon.MAX_MTP_HEADS]?Buffer = @splat(null);
    defer {
        for (0..num_heads) |h| {
            if (mtp_v[h]) |*b| b.deinit();
            if (mtp_m[h]) |*b| b.deinit();
            if (mtp_g[h]) |*b| b.deinit();
            if (mtp_w_bf16[h]) |*b| b.deinit();
            if (mtp_w[h]) |*b| b.deinit();
        }
    }

    for (0..num_heads) |h| {
        const w_src = try mtp_projs[h].asSliceConst(f32);
        mtp_w[h] = try device.allocBuffer(proj_elems * @sizeOf(f32), .shared);
        @memcpy(try mtp_w[h].?.asSliceMut(f32), w_src);

        mtp_g[h] = try device.allocBuffer(proj_elems * @sizeOf(f32), .shared);
        @memset(try mtp_g[h].?.asSliceMut(f32), 0.0);
        mtp_m[h] = try device.allocBuffer(proj_elems * @sizeOf(f32), .shared);
        @memset(try mtp_m[h].?.asSliceMut(f32), 0.0);
        mtp_v[h] = try device.allocBuffer(proj_elems * @sizeOf(f32), .shared);
        @memset(try mtp_v[h].?.asSliceMut(f32), 0.0);

        if (use_bf16) {
            mtp_w_bf16[h] = try device.allocBuffer(proj_elems * @sizeOf(u16), .shared);
        }
    }

    // Cast initial MTP weights to BF16 if BF16-NAX is active
    if (use_bf16) {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        for (0..num_heads) |h| {
            try train_kernels.encodeCastF32ToBf16(
                &enc,
                BufferSlice.whole(&mtp_w[h].?),
                BufferSlice.whole(&mtp_w_bf16[h].?),
                proj_elems,
            );
        }
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "mtp_init_cast_bf16");
    }

    // Determine max rows across train & val batches (bounded strictly by `B * seq_len`)
    const train_bs = @min(train_cfg.batch_size, train_windows.len);
    const eval_bs = @min(train_cfg.eval_batch_size, val_windows.len);
    const max_seq_len = @max(train_windows[0].len, val_windows[0].len);
    const max_rows = @max(train_bs * train_windows[0].len, eval_bs * val_windows[0].len);
    _ = max_seq_len;

    // Reusable MTP scratch buffers (freed cleanly on exit -> live_buffer_count == 0)
    var z_buf = try device.allocBuffer(max_rows * in_dim * @sizeOf(f32), .shared);
    defer z_buf.deinit();
    var h_buf = try device.allocBuffer(max_rows * d_0_dec * @sizeOf(f32), .shared);
    defer h_buf.deinit();
    var delta_h_buf = try device.allocBuffer(max_rows * d_0_dec * @sizeOf(f32), .shared);
    defer delta_h_buf.deinit();
    var h_draft_buf = try device.allocBuffer(max_rows * d_0_dec * @sizeOf(f32), .shared);
    defer h_draft_buf.deinit();
    var inv_rms_buf = try device.allocBuffer(max_rows * @sizeOf(f32), .shared);
    defer inv_rms_buf.deinit();
    var mtp_logits_buf = try device.allocBuffer(max_rows * vocab_size * @sizeOf(f32), .shared);
    defer mtp_logits_buf.deinit();
    var d_logits_buf = try device.allocBuffer(max_rows * vocab_size * @sizeOf(f32), .shared);
    defer d_logits_buf.deinit();
    var d_h_draft_buf = try device.allocBuffer(max_rows * d_0_dec * @sizeOf(f32), .shared);
    defer d_h_draft_buf.deinit();
    var d_pre_norm_buf = try device.allocBuffer(max_rows * d_0_dec * @sizeOf(f32), .shared);
    defer d_pre_norm_buf.deinit();
    var tgt_buf = try device.allocBuffer(max_rows * @sizeOf(u32), .shared);
    defer tgt_buf.deinit();
    var top_ids_buf = try device.allocBuffer(max_rows * eff_top_k * @sizeOf(u32), .shared);
    defer top_ids_buf.deinit();
    var top_probs_buf = try device.allocBuffer(max_rows * eff_top_k * @sizeOf(f32), .shared);
    defer top_probs_buf.deinit();
    var row_nll_buf = try device.allocBuffer(max_rows * @sizeOf(f32), .shared);
    defer row_nll_buf.deinit();
    var row_kl_buf = try device.allocBuffer(max_rows * @sizeOf(f32), .shared);
    defer row_kl_buf.deinit();
    var row_match_buf = try device.allocBuffer(max_rows * @sizeOf(u32), .shared);
    defer row_match_buf.deinit();

    var act_bf16_a: ?Buffer = if (use_bf16)
        try device.allocBuffer(max_rows * @max(in_dim, vocab_size) * @sizeOf(u16), .shared)
    else
        null;
    defer if (act_bf16_a) |*b| b.deinit();
    var act_bf16_b: ?Buffer = if (use_bf16)
        try device.allocBuffer(max_rows * in_dim * @sizeOf(u16), .shared)
    else
        null;
    defer if (act_bf16_b) |*b| b.deinit();

    const HeadStepStats = struct {
        nll_sum: f64 = 0.0,
        kl_sum: f64 = 0.0,
        matches: u64 = 0,
        rows: u64 = 0,
    };

    const runHeadOnBatch = struct {
        fn exec(
            dev: *Device,
            tk: *const TrainKernelLib,
            prof: ?*Profiler,
            eng: *const MetalDistillEngine,
            feats: MetalDistillEngine.MtpBaseFeatures,
            batch_wins: []const []const u32,
            head_idx: usize,
            w_buf: *const Buffer,
            w_bf16_opt: ?*const Buffer,
            g_buf: *const Buffer,
            z_b: *Buffer,
            h_b: *Buffer,
            dh_b: *Buffer,
            hd_b: *Buffer,
            irms_b: *Buffer,
            ml_b: *Buffer,
            dl_b: *Buffer,
            dhd_b: *Buffer,
            dpn_b: *Buffer,
            t_b: *Buffer,
            tid_b: *Buffer,
            tpr_b: *Buffer,
            rnll_b: *Buffer,
            rkl_b: *Buffer,
            rmat_b: *Buffer,
            bf16_a: ?*Buffer,
            bf16_b: ?*Buffer,
            do_backward: bool,
            lambda_ce: f32,
            lambda_kl: f32,
            chunk_start_mask_out: ?[]u8,
            chunk_start_slots_out: ?[]usize,
        ) Error!HeadStepStats {
            const c1 = eng.config.chunk_sizes[0];
            const r1 = eng.config.prefix_lens[0];
            const d_dec = eng.config.d0Dec();
            const v_sz = eng.config.vocab_size;
            const delta = head_idx + 1;
            const seq_len = batch_wins[0].len;
            const topk = feats.top_k;

            const z_s = try z_b.asSliceMut(f32);
            const h_s = try h_b.asSliceMut(f32);
            const tgt_s = try t_b.asSliceMut(u32);
            const tid_s = try tid_b.asSliceMut(u32);
            const tpr_s = try tpr_b.asSliceMut(f32);

            var n_rows: usize = 0;
            var cs_idx: usize = 0;
            for (batch_wins, 0..) |toks, b| {
                const h_seq = feats.h_base.data[b * seq_len * d_dec ..];
                const u_seq = feats.u_chunks.data[b * feats.n_chunks_1 * r1 * d_dec ..];
                const ids_seq = feats.base_top_ids.data[b * seq_len * topk ..];
                const probs_seq = feats.base_top_probs.data[b * seq_len * topk ..];

                var p: usize = 1;
                while (p + delta < seq_len) : (p += 1) {
                    const m = p % c1;
                    if (m + delta >= c1) continue;
                    const k_chunk = p / c1;
                    const h_row = h_seq[p * d_dec ..][0..d_dec];
                    const u_row = u_seq[k_chunk * r1 * d_dec ..][0..d_dec];

                    @memcpy(z_s[n_rows * 2 * d_dec ..][0..d_dec], h_row);
                    @memcpy(z_s[n_rows * 2 * d_dec + d_dec ..][0..d_dec], u_row);
                    @memcpy(h_s[n_rows * d_dec ..][0..d_dec], h_row);
                    tgt_s[n_rows] = toks[p + delta];
                    @memcpy(tid_s[n_rows * topk ..][0..topk], ids_seq[(p + delta) * topk ..][0..topk]);
                    @memcpy(tpr_s[n_rows * topk ..][0..topk], probs_seq[(p + delta) * topk ..][0..topk]);

                    if (m == 0 and p + c1 <= seq_len) {
                        if (chunk_start_slots_out) |slots| {
                            if (cs_idx < slots.len) slots[cs_idx] = n_rows;
                            cs_idx += 1;
                        }
                    }
                    n_rows += 1;
                }
            }
            if (n_rows == 0) return .{};

            const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_rows));
            const scale_ce: f32 = inv_n * lambda_ce;
            const scale_kl: f32 = inv_n * lambda_kl;
            const use_nax = (w_bf16_opt != null and bf16_a != null and bf16_b != null and eng.params.w_bf16 != null);

            var cmd = try dev.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            // 1. delta_h = Z @ W_proj^T
            if (use_nax) {
                const ba = BufferSlice.whole(bf16_a.?);
                try tk.encodeCastF32ToBf16(&enc, BufferSlice.whole(z_b), ba, n_rows * 2 * d_dec);
                enc.memoryBarrier();
                try tk.encodeMatmulBf16Nax(&enc, ba, BufferSlice.whole(w_bf16_opt.?), null, BufferSlice.whole(dh_b), n_rows, d_dec, 2 * d_dec);
            } else {
                try tk.encodeMatmul(&enc, BufferSlice.whole(z_b), BufferSlice.whole(w_buf), null, BufferSlice.whole(dh_b), n_rows, d_dec, 2 * d_dec);
            }
            enc.memoryBarrier();

            // 2. pre_norm = h_base + delta_h (in-place in h_b)
            try tk.encodeResidualAddSave(&enc, BufferSlice.whole(h_b), BufferSlice.whole(dh_b), null, n_rows * d_dec);
            enc.memoryBarrier();

            // 3. h_draft = RMSNorm(pre_norm, frozen dec[0].final_norm)
            try tk.encodeRmsNormFwdTrain(
                &enc,
                BufferSlice.whole(h_b),
                eng.params.w.levels[0].decoder.final_norm.slice,
                BufferSlice.whole(hd_b),
                BufferSlice.whole(irms_b),
                n_rows,
                d_dec,
                eng.config.norm_eps,
            );
            enc.memoryBarrier();

            // 4. mtp_logits = h_draft @ frozen_lm_head^T
            if (use_nax) {
                const ba = BufferSlice.whole(bf16_a.?);
                try tk.encodeCastF32ToBf16(&enc, BufferSlice.whole(hd_b), ba, n_rows * d_dec);
                enc.memoryBarrier();
                try tk.encodeMatmulBf16Nax(&enc, ba, eng.params.w_bf16.?.lm_head.slice, null, BufferSlice.whole(ml_b), n_rows, v_sz, d_dec);
            } else {
                try tk.encodeMatmul(&enc, BufferSlice.whole(hd_b), eng.params.w.lm_head.slice, null, BufferSlice.whole(ml_b), n_rows, v_sz, d_dec);
            }
            enc.memoryBarrier();

            // 5. Dense-row CE + Base-Model Top-K KL + Greedy Match Count
            try tk.encodeMtpCeTopkKl(
                &enc,
                BufferSlice.whole(ml_b),
                BufferSlice.whole(t_b),
                BufferSlice.whole(tid_b),
                BufferSlice.whole(tpr_b),
                BufferSlice.whole(dl_b),
                BufferSlice.whole(rnll_b),
                BufferSlice.whole(rkl_b),
                BufferSlice.whole(rmat_b),
                n_rows,
                v_sz,
                topk,
                do_backward,
                scale_ce,
                scale_kl,
            );

            if (do_backward) {
                enc.memoryBarrier();
                // 6. d_h_draft = d_logits @ frozen_lm_head
                if (use_nax) {
                    const ba = BufferSlice.whole(bf16_a.?);
                    try tk.encodeCastF32ToBf16(&enc, BufferSlice.whole(dl_b), ba, n_rows * v_sz);
                    enc.memoryBarrier();
                    try tk.encodeMatmulGradXBf16Nax(&enc, ba, eng.params.w_bf16.?.lm_head.slice, BufferSlice.whole(dhd_b), n_rows, v_sz, d_dec, false);
                } else {
                    try tk.encodeMatmulGradX(&enc, BufferSlice.whole(dl_b), eng.params.w.lm_head.slice, BufferSlice.whole(dhd_b), n_rows, v_sz, d_dec, false);
                }
                enc.memoryBarrier();

                // 7. d_pre_norm = RMSNormBwdDx(pre_norm, frozen dec[0].final_norm, inv_rms, d_h_draft)
                try tk.encodeRmsNormBwdOptionalWeight(
                    &enc,
                    BufferSlice.whole(h_b),
                    eng.params.w.levels[0].decoder.final_norm.slice,
                    BufferSlice.whole(irms_b),
                    BufferSlice.whole(dhd_b),
                    BufferSlice.whole(dpn_b),
                    null,
                    n_rows,
                    d_dec,
                    false,
                    false,
                );
                enc.memoryBarrier();

                // 8. dW_proj = d_pre_norm^T @ Z
                if (use_nax) {
                    const ba = BufferSlice.whole(bf16_a.?);
                    const bb = BufferSlice.whole(bf16_b.?);
                    try tk.encodeCastF32ToBf16(&enc, BufferSlice.whole(dpn_b), ba, n_rows * d_dec);
                    try tk.encodeCastF32ToBf16(&enc, BufferSlice.whole(z_b), bb, n_rows * 2 * d_dec);
                    enc.memoryBarrier();
                    try tk.encodeMatmulGradWBf16Nax(&enc, ba, bb, BufferSlice.whole(g_buf), n_rows, d_dec, 2 * d_dec, false);
                } else {
                    try tk.encodeMatmulGradW(&enc, BufferSlice.whole(dpn_b), BufferSlice.whole(z_b), BufferSlice.whole(g_buf), n_rows, d_dec, 2 * d_dec, false);
                }
            }

            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, prof, if (do_backward) "mtp_head_fwd_bwd" else "mtp_head_eval");

            const rnll = try rnll_b.asSliceConst(f32);
            const rkl = try rkl_b.asSliceConst(f32);
            const rmat = try rmat_b.asSliceConst(u32);
            var st = HeadStepStats{ .rows = n_rows };
            for (0..n_rows) |r| {
                st.nll_sum += @floatCast(rnll[r]);
                st.kl_sum += @floatCast(rkl[r]);
                st.matches += rmat[r];
            }
            if (chunk_start_mask_out) |mask| {
                if (chunk_start_slots_out) |slots| {
                    for (0..cs_idx) |ci| {
                        if (rmat[slots[ci]] == 0) mask[ci] = 0;
                    }
                }
            }
            return st;
        }
    }.exec;

    const evalMtpHeads = struct {
        fn run(
            alloc: std.mem.Allocator,
            dev: *Device,
            tk: *const TrainKernelLib,
            prof: ?*Profiler,
            eng: *MetalDistillEngine,
            wins: []const []const u32,
            bs: usize,
            k_heads: usize,
            topk: usize,
            w_arr: *[photon.MAX_MTP_HEADS]?Buffer,
            wb_arr: *[photon.MAX_MTP_HEADS]?Buffer,
            g_arr: *[photon.MAX_MTP_HEADS]?Buffer,
            z_b: *Buffer,
            h_b: *Buffer,
            dh_b: *Buffer,
            hd_b: *Buffer,
            irms_b: *Buffer,
            ml_b: *Buffer,
            dl_b: *Buffer,
            dhd_b: *Buffer,
            dpn_b: *Buffer,
            t_b: *Buffer,
            tid_b: *Buffer,
            tpr_b: *Buffer,
            rnll_b: *Buffer,
            rkl_b: *Buffer,
            rmat_b: *Buffer,
            bf16_a: ?*Buffer,
            bf16_b: ?*Buffer,
        ) Error!MtpEvalMetrics {
            var res = MtpEvalMetrics{ .num_heads = k_heads };
            var nll_sums: [photon.MAX_MTP_HEADS]f64 = @splat(0.0);
            var kl_sums: [photon.MAX_MTP_HEADS]f64 = @splat(0.0);
            var match_sums: [photon.MAX_MTP_HEADS]u64 = @splat(0);
            var total_cs_chunks: u64 = 0;
            var cs_prefix_accepted: u64 = 0;

            const c1 = eng.config.chunk_sizes[0];
            const max_cs_per_batch = bs * ((wins[0].len + c1 - 1) / c1);
            const cs_alive = try alloc.alloc(u8, max_cs_per_batch);
            defer alloc.free(cs_alive);
            const cs_slots = try alloc.alloc(usize, max_cs_per_batch);
            defer alloc.free(cs_slots);

            var off: usize = 0;
            while (off < wins.len) {
                const end = @min(off + bs, wins.len);
                const slice = wins[off..end];
                const feats = try eng.forwardBaseForMtp(slice, topk);

                // Count full chunk-start positions `p = k*C_1` (`p >= C_1` and `p + C_1 <= seq_len`)
                var n_cs: usize = 0;
                for (slice) |toks| {
                    var p: usize = c1;
                    while (p + c1 <= toks.len) : (p += c1) {
                        n_cs += 1;
                    }
                }
                @memset(cs_alive[0..n_cs], 1);
                total_cs_chunks += n_cs;

                for (0..k_heads) |h| {
                    const st = try runHeadOnBatch(
                        dev,
                        tk,
                        prof,
                        eng,
                        feats,
                        slice,
                        h,
                        &w_arr[h].?,
                        if (wb_arr[h]) |*b| b else null,
                        &g_arr[h].?,
                        z_b,
                        h_b,
                        dh_b,
                        hd_b,
                        irms_b,
                        ml_b,
                        dl_b,
                        dhd_b,
                        dpn_b,
                        t_b,
                        tid_b,
                        tpr_b,
                        rnll_b,
                        rkl_b,
                        rmat_b,
                        bf16_a,
                        bf16_b,
                        false,
                        0.0,
                        0.0,
                        cs_alive[0..n_cs],
                        cs_slots[0..n_cs],
                    );
                    nll_sums[h] += st.nll_sum;
                    kl_sums[h] += st.kl_sum;
                    match_sums[h] += st.matches;
                    res.head_rows[h] += st.rows;
                    if (h + 1 < c1) {
                        for (0..n_cs) |ci| {
                            if (cs_alive[ci] != 0) cs_prefix_accepted += 1;
                        }
                    }
                }
                off = end;
            }

            for (0..k_heads) |h| {
                if (res.head_rows[h] > 0) {
                    const denom: f64 = @floatFromInt(res.head_rows[h]);
                    res.head_nll[h] = nll_sums[h] / denom;
                    res.head_kl[h] = kl_sums[h] / denom;
                    res.head_match_rate[h] = @as(f64, @floatFromInt(match_sums[h])) / denom;
                }
            }
            if (total_cs_chunks > 0) {
                res.chunk_start_expected_tau = 1.0 + @as(f64, @floatFromInt(cs_prefix_accepted)) / @as(f64, @floatFromInt(total_cs_chunks));
            }
            return res;
        }
    }.run;

    const initial_eval = try evalMtpHeads(
        allocator,
        device,
        train_kernels,
        profiler,
        &engine,
        val_windows,
        eval_bs,
        num_heads,
        eff_top_k,
        &mtp_w,
        &mtp_w_bf16,
        &mtp_g,
        &z_buf,
        &h_buf,
        &delta_h_buf,
        &h_draft_buf,
        &inv_rms_buf,
        &mtp_logits_buf,
        &d_logits_buf,
        &d_h_draft_buf,
        &d_pre_norm_buf,
        &tgt_buf,
        &top_ids_buf,
        &top_probs_buf,
        &row_nll_buf,
        &row_kl_buf,
        &row_match_buf,
        if (act_bf16_a) |*b| b else null,
        if (act_bf16_b) |*b| b else null,
    );

    if (log_writer) |lw| {
        lw.print("  [MTP step    0] val_tau={d:.3} |", .{initial_eval.chunk_start_expected_tau}) catch {};
        for (0..num_heads) |h| {
            lw.print(" +{d}: match={d:.1}% kl={d:.3}", .{ h + 1, initial_eval.head_match_rate[h] * 100.0, initial_eval.head_kl[h] }) catch {};
        }
        lw.print("\n", .{}) catch {};
        lw.flush() catch {};
    }

    var prng = std.Random.DefaultPrng.init(train_cfg.seed);
    const rng = prng.random();
    const batch_buf = try allocator.alloc([]const u32, train_bs);
    defer allocator.free(batch_buf);

    var tokens_processed: u64 = 0;
    const beta1: f32 = 0.9;
    const beta2: f32 = 0.999;
    const adam_eps: f32 = 1e-8;
    var b1_pow: f64 = 1.0;
    var b2_pow: f64 = 1.0;
    const log_every = if (train_cfg.log_every > 0) train_cfg.log_every else @max(train_cfg.steps / 10, 1);
    const eval_every = if (train_cfg.eval_every > 0) train_cfg.eval_every else @max(train_cfg.steps / 4, 1);

    for (0..train_cfg.steps) |step| {
        for (0..train_bs) |bi| {
            batch_buf[bi] = train_windows[rng.intRangeLessThan(usize, 0, train_windows.len)];
            tokens_processed += batch_buf[bi].len - 1;
        }

        const feats = try engine.forwardBaseForMtp(batch_buf, eff_top_k);
        var step_stats: [photon.MAX_MTP_HEADS]HeadStepStats = @splat(.{});

        for (0..num_heads) |h| {
            step_stats[h] = try runHeadOnBatch(
                device,
                train_kernels,
                profiler,
                &engine,
                feats,
                batch_buf,
                h,
                &mtp_w[h].?,
                if (mtp_w_bf16[h]) |*b| b else null,
                &mtp_g[h].?,
                &z_buf,
                &h_buf,
                &delta_h_buf,
                &h_draft_buf,
                &inv_rms_buf,
                &mtp_logits_buf,
                &d_logits_buf,
                &d_h_draft_buf,
                &d_pre_norm_buf,
                &tgt_buf,
                &top_ids_buf,
                &top_probs_buf,
                &row_nll_buf,
                &row_kl_buf,
                &row_match_buf,
                if (act_bf16_a) |*b| b else null,
                if (act_bf16_b) |*b| b else null,
                true,
                train_cfg.lambda_ce,
                train_cfg.lambda_kl,
                null,
                null,
            );
        }

        // Global L2 gradient norm & clip across all K MTP heads
        var grad_norm_sq: f64 = 0.0;
        for (0..num_heads) |h| {
            const g_s = try mtp_g[h].?.asSliceConst(f32);
            for (g_s) |v| {
                const vf: f64 = @floatCast(v);
                grad_norm_sq += vf * vf;
            }
        }
        const grad_norm: f32 = @floatCast(@sqrt(grad_norm_sq));
        const clip_scale: f32 = if (train_cfg.grad_clip > 0.0 and grad_norm > train_cfg.grad_clip)
            train_cfg.grad_clip / grad_norm
        else
            1.0;

        b1_pow *= @as(f64, beta1);
        b2_pow *= @as(f64, beta2);
        const inv_bc1: f32 = @floatCast(1.0 / (1.0 - b1_pow));
        const inv_bc2: f32 = @floatCast(1.0 / (1.0 - b2_pow));
        const lr = computeMtpLr(step, train_cfg);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..num_heads) |h| {
                try train_kernels.encodeAdamWStep(
                    &enc,
                    BufferSlice.whole(&mtp_w[h].?),
                    BufferSlice.whole(&mtp_g[h].?),
                    BufferSlice.whole(&mtp_m[h].?),
                    BufferSlice.whole(&mtp_v[h].?),
                    proj_elems,
                    lr,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    adam_eps,
                    train_cfg.weight_decay,
                    clip_scale,
                    true,
                );
            }
            if (use_bf16) {
                enc.memoryBarrier();
                for (0..num_heads) |h| {
                    try train_kernels.encodeCastF32ToBf16(
                        &enc,
                        BufferSlice.whole(&mtp_w[h].?),
                        BufferSlice.whole(&mtp_w_bf16[h].?),
                        proj_elems,
                    );
                }
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "mtp_adamw_step");
        }

        const step1 = step + 1;
        if (log_writer) |lw| {
            if (step1 == 1 or step1 % log_every == 0 or step1 == train_cfg.steps) {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| t_start)) * 1e-9;
                lw.print("  [MTP step {d:4}/{d}] lr={d:.5} gnorm={d:.3} ({d:.1}s) |", .{
                    step1,
                    train_cfg.steps,
                    lr,
                    grad_norm,
                    elapsed_s,
                }) catch {};
                for (0..num_heads) |h| {
                    const denom: f64 = if (step_stats[h].rows > 0) @floatFromInt(step_stats[h].rows) else 1.0;
                    const kl = step_stats[h].kl_sum / denom;
                    const mr = 100.0 * @as(f64, @floatFromInt(step_stats[h].matches)) / denom;
                    lw.print(" +{d}:{d:.1}%({d:.2})", .{ h + 1, mr, kl }) catch {};
                }
                lw.print("\n", .{}) catch {};
                lw.flush() catch {};
            }
            if (step1 < train_cfg.steps and step1 % eval_every == 0) {
                const mid_eval = try evalMtpHeads(
                    allocator,
                    device,
                    train_kernels,
                    profiler,
                    &engine,
                    val_windows,
                    eval_bs,
                    num_heads,
                    eff_top_k,
                    &mtp_w,
                    &mtp_w_bf16,
                    &mtp_g,
                    &z_buf,
                    &h_buf,
                    &delta_h_buf,
                    &h_draft_buf,
                    &inv_rms_buf,
                    &mtp_logits_buf,
                    &d_logits_buf,
                    &d_h_draft_buf,
                    &d_pre_norm_buf,
                    &tgt_buf,
                    &top_ids_buf,
                    &top_probs_buf,
                    &row_nll_buf,
                    &row_kl_buf,
                    &row_match_buf,
                    if (act_bf16_a) |*b| b else null,
                    if (act_bf16_b) |*b| b else null,
                );
                lw.print("  [MTP eval {d:4}/{d}] val_tau={d:.3} |", .{ step1, train_cfg.steps, mid_eval.chunk_start_expected_tau }) catch {};
                for (0..num_heads) |h| {
                    lw.print(" +{d}: match={d:.1}% kl={d:.3}", .{ h + 1, mid_eval.head_match_rate[h] * 100.0, mid_eval.head_kl[h] }) catch {};
                }
                lw.print("\n", .{}) catch {};
                lw.flush() catch {};
            }
        }
    }

    // Download ONLY the K trained MTP head projections back into `weights.mtp_head_projs`
    // (100% of base PHOTON tensors in `weights` are NEVER written -> guaranteed `0.0` delta!)
    for (0..num_heads) |h| {
        const w_dst = try mtp_projs[h].asSliceMut(f32);
        @memcpy(w_dst, try mtp_w[h].?.asSliceConst(f32));
    }

    const final_eval = try evalMtpHeads(
        allocator,
        device,
        train_kernels,
        profiler,
        &engine,
        val_windows,
        eval_bs,
        num_heads,
        eff_top_k,
        &mtp_w,
        &mtp_w_bf16,
        &mtp_g,
        &z_buf,
        &h_buf,
        &delta_h_buf,
        &h_draft_buf,
        &inv_rms_buf,
        &mtp_logits_buf,
        &d_logits_buf,
        &d_h_draft_buf,
        &d_pre_norm_buf,
        &tgt_buf,
        &top_ids_buf,
        &top_probs_buf,
        &row_nll_buf,
        &row_kl_buf,
        &row_match_buf,
        if (act_bf16_a) |*b| b else null,
        if (act_bf16_b) |*b| b else null,
    );

    if (log_writer) |lw| {
        lw.print("  [MTP final    ] val_tau={d:.3} |", .{final_eval.chunk_start_expected_tau}) catch {};
        for (0..num_heads) |h| {
            lw.print(" +{d}: match={d:.1}% kl={d:.3} nll={d:.3}", .{
                h + 1,
                final_eval.head_match_rate[h] * 100.0,
                final_eval.head_kl[h],
                final_eval.head_nll[h],
            }) catch {};
        }
        lw.print("\n", .{}) catch {};
        lw.flush() catch {};
    }

    _ = c_1;
    _ = r_1;
    return .{
        .steps_run = train_cfg.steps,
        .tokens_processed = tokens_processed,
        .initial_eval = initial_eval,
        .final_eval = final_eval,
        .elapsed_ns = nowNs() -| t_start,
        .effective_precision = effective_precision,
    };
}

// ---------------------------------------------------------------------------
// Exact Verbatim Needle-in-a-Haystack / Long-Range Key-Value Copy Benchmark
// & Synthetic Training Mix (ADR-0006, strictly beyond SWA window W = 128)
// ---------------------------------------------------------------------------

pub const NeedleTrial = struct {
    tokens: []u32,
    needle_code_start: usize,
    needle_code_len: usize,
    answer_start: usize,
    answer_len: usize,
    distance: usize,
};

pub const NeedleTrialSet = struct {
    allocator: std.mem.Allocator,
    trials: []NeedleTrial,

    pub fn deinit(self: *NeedleTrialSet) void {
        for (self.trials) |t| self.allocator.free(t.tokens);
        self.allocator.free(self.trials);
    }
};

pub const NeedleEvalMetrics = struct {
    num_trials: usize,
    total_answer_tokens: usize,
    needle_nll: f64,
    needle_ppl: f64,
    token_exact_acc: f64,
    full_exact_acc: f64,
    routing_hit_rate: f64,
    min_distance: usize,
    max_distance: usize,
    mean_distance: f64,
};

const NEEDLE_TRAIN_TAGS = [_][]const u8{
    "RecordTag",
    "TokenRef",
    "EntryKey",
    "FileCode",
    "NodeId",
    "PortPin",
    "SlotRef",
    "UnitTag",
};

const NEEDLE_EVAL_TAGS = [_][]const u8{
    "VaultKey",
    "BeaconId",
    "CipherTag",
    "ArchiveCode",
    "SectorPin",
    "RelayMark",
    "EchoSeal",
    "OrbitCode",
};

const NEEDLE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

fn sampleAlphanumCode(rng: *DeterministicRng, out_buf: *[6]u8) []const u8 {
    for (0..6) |i| {
        const idx: usize = @intCast(rng.nextU64() % NEEDLE_ALPHABET.len);
        out_buf[i] = NEEDLE_ALPHABET[idx];
    }
    return out_buf[0..6];
}

/// Builds deterministic long-range verbatim key-value copy windows (`distance = 256..400 >> W = 128`)
/// using `haystack_tokens` as distractor filler.
/// - `is_eval = false`: uses disjoint training tag namespace & training seed.
/// - `is_eval = true`: uses disjoint held-out eval tag namespace & held-out seed.
pub fn buildNeedleTrials(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    haystack_tokens: []const u32,
    num_trials: usize,
    seq_len: usize,
    seed: u64,
    is_eval: bool,
) !NeedleTrialSet {
    if (seq_len < 384 or haystack_tokens.len < seq_len) return error.InsufficientTokens;

    const tags: []const []const u8 = if (is_eval) &NEEDLE_EVAL_TAGS else &NEEDLE_TRAIN_TAGS;
    const trials = try allocator.alloc(NeedleTrial, num_trials);
    var init_count: usize = 0;
    errdefer {
        for (trials[0..init_count]) |t| allocator.free(t.tokens);
        allocator.free(trials);
    }

    var rng = DeterministicRng.init(seed);
    const end_toks = try tok.encode(allocator, ".\n");
    defer allocator.free(end_toks);

    for (0..num_trials) |ti| {
        const win = try allocator.alloc(u32, seq_len);
        errdefer allocator.free(win);

        // Fill entire window from contiguous haystack slice.
        const max_hay_start = haystack_tokens.len - seq_len;
        const hay_start: usize = if (max_hay_start > 0) @intCast(rng.nextU64() % max_hay_start) else 0;
        @memcpy(win, haystack_tokens[hay_start .. hay_start + seq_len]);

        // Pick distinct target tag & distractor tag + distinct 6-char alphanumeric passcodes.
        const t_tag_idx: usize = @intCast(rng.nextU64() % tags.len);
        const d_tag_idx: usize = (t_tag_idx + 1 + @as(usize, @intCast(rng.nextU64() % (tags.len - 1)))) % tags.len;
        var t_code_buf: [6]u8 = undefined;
        var d_code_buf: [6]u8 = undefined;
        const t_code = sampleAlphanumCode(&rng, &t_code_buf);
        const d_code = sampleAlphanumCode(&rng, &d_code_buf);

        var buf_stmt: [128]u8 = undefined;
        var buf_dist: [128]u8 = undefined;
        var buf_query: [192]u8 = undefined;
        var buf_tcode: [16]u8 = undefined;
        var buf_dcode: [16]u8 = undefined;

        const stmt_pre_txt = std.fmt.bufPrint(&buf_stmt, "\nRemember the record: {s} is", .{tags[t_tag_idx]}) catch unreachable;
        const dist_pre_txt = std.fmt.bufPrint(&buf_dist, "\nRemember the record: {s} is", .{tags[d_tag_idx]}) catch unreachable;
        // Include `{s}` >= 16 tokens before `answer_start` so `enc[L]` has causally
        // encoded the queried key before the meta-context boundary at `answer_start`.
        const query_pre_txt = std.fmt.bufPrint(&buf_query, "\nLookup {s}: retrieve the exact code recorded earlier in this document for {s}. The value is", .{ tags[t_tag_idx], tags[t_tag_idx] }) catch unreachable;
        const t_code_txt = std.fmt.bufPrint(&buf_tcode, " {s}", .{t_code}) catch unreachable;
        const d_code_txt = std.fmt.bufPrint(&buf_dcode, " {s}", .{d_code}) catch unreachable;

        const stmt_pre_toks = try tok.encode(allocator, stmt_pre_txt);
        defer allocator.free(stmt_pre_toks);
        const dist_pre_toks = try tok.encode(allocator, dist_pre_txt);
        defer allocator.free(dist_pre_toks);
        const query_pre_toks = try tok.encode(allocator, query_pre_txt);
        defer allocator.free(query_pre_toks);
        const t_code_toks = try tok.encode(allocator, t_code_txt);
        defer allocator.free(t_code_toks);
        const d_code_toks = try tok.encode(allocator, d_code_txt);
        defer allocator.free(d_code_toks);

        // Place target needle at pos in [16..64] (strictly outside SWA when queried near 384..464!)
        const needle_pos: usize = 16 + @as(usize, @intCast(rng.nextU64() % 49));
        var cur = needle_pos;
        @memcpy(win[cur .. cur + stmt_pre_toks.len], stmt_pre_toks);
        cur += stmt_pre_toks.len;
        const needle_code_start = cur;
        @memcpy(win[cur .. cur + t_code_toks.len], t_code_toks);
        cur += t_code_toks.len;
        @memcpy(win[cur .. cur + end_toks.len], end_toks);
        const needle_end = cur + end_toks.len;

        // Place distractor needle at pos in [128..208] so retrieval must distinguish keys.
        const dist_pos: usize = @max(needle_end + 16, 128 + @as(usize, @intCast(rng.nextU64() % 65)));
        const dist_total = dist_pre_toks.len + d_code_toks.len + end_toks.len;
        if (dist_pos + dist_total < seq_len - 160) {
            var dc = dist_pos;
            @memcpy(win[dc .. dc + dist_pre_toks.len], dist_pre_toks);
            dc += dist_pre_toks.len;
            @memcpy(win[dc .. dc + d_code_toks.len], d_code_toks);
            dc += d_code_toks.len;
            @memcpy(win[dc .. dc + end_toks.len], end_toks);
        }

        // Place query at pos ensuring distance = answer_start - needle_end in [256..400] (>> W=128)
        const query_total = query_pre_toks.len + t_code_toks.len + end_toks.len;
        const min_query_pos = @max(needle_end + 256, 352);
        const max_query_pos = @min(needle_end + 384, seq_len - query_total - 4);
        const query_pos: usize = if (max_query_pos > min_query_pos)
            min_query_pos + @as(usize, @intCast(rng.nextU64() % (max_query_pos - min_query_pos + 1)))
        else
            min_query_pos;

        var qc = query_pos;
        @memcpy(win[qc .. qc + query_pre_toks.len], query_pre_toks);
        qc += query_pre_toks.len;
        const answer_start = qc;
        @memcpy(win[qc .. qc + t_code_toks.len], t_code_toks);
        qc += t_code_toks.len;
        @memcpy(win[qc .. qc + end_toks.len], end_toks);

        trials[ti] = .{
            .tokens = win,
            .needle_code_start = needle_code_start,
            .needle_code_len = t_code_toks.len,
            .answer_start = answer_start,
            .answer_len = t_code_toks.len,
            .distance = answer_start - needle_end,
        };
        init_count += 1;
    }

    return .{
        .allocator = allocator,
        .trials = trials,
    };
}

/// Evaluates Exact Verbatim Needle-in-a-Haystack / Key-Value Copy accuracy, NLL, and `enc[L]` routing hit rate on GPU.
pub fn evalNeedleTrialsMetal(
    engine: *MetalDistillEngine,
    trials: []const NeedleTrial,
    eval_batch_size: usize,
    sparse_recall_k_override: ?u32,
) Error!NeedleEvalMetrics {
    if (trials.len == 0) {
        return .{
            .num_trials = 0,
            .total_answer_tokens = 0,
            .needle_nll = 0.0,
            .needle_ppl = 1.0,
            .token_exact_acc = 0.0,
            .full_exact_acc = 0.0,
            .routing_hit_rate = 0.0,
            .min_distance = 0,
            .max_distance = 0,
            .mean_distance = 0.0,
        };
    }

    const bs = @max(eval_batch_size, 1);
    const vocab_size = engine.config.vocab_size;
    const meta_stride = try engine.config.cumStride(engine.config.num_levels);
    const dummy_mask = TrainableMask{};
    const d_cfg = DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
    };

    const batch_slices = try engine.allocator.alloc([]const u32, bs);
    defer engine.allocator.free(batch_slices);

    var total_nll: f64 = 0.0;
    var total_answer_tokens: usize = 0;
    var token_matches: usize = 0;
    var full_matches: usize = 0;
    var routing_hits: usize = 0;
    var min_dist: usize = std.math.maxInt(usize);
    var max_dist: usize = 0;
    var sum_dist: usize = 0;

    var idx: usize = 0;
    while (idx < trials.len) {
        const end = @min(idx + bs, trials.len);
        const cur_bs = end - idx;
        for (0..cur_bs) |bi| {
            batch_slices[bi] = trials[idx + bi].tokens;
        }
        _ = try engine.forwardBackwardBatchDistillEx(
            batch_slices[0..cur_bs],
            &dummy_mask,
            .none,
            d_cfg,
            0.0,
            false,
            .{ .sparse_recall_top_k_override = sparse_recall_k_override },
        );

        const logits_all = engine.last_logits_view.?.data;
        const seq_len = trials[idx].tokens.len;
        const sel_counts_opt = engine.last_recall_sel_counts;
        const sel_blocks_opt = engine.last_recall_sel_blocks;
        const num_metas = engine.last_recall_num_metas;
        const max_k = engine.last_recall_max_k;

        for (0..cur_bs) |bi| {
            const tr = trials[idx + bi];
            if (tr.distance < min_dist) min_dist = tr.distance;
            if (tr.distance > max_dist) max_dist = tr.distance;
            sum_dist += tr.distance;

            var all_exact = true;
            for (0..tr.answer_len) |j| {
                // Under Convention P, logits[p] predicts tokens[p] (conditioned on tokens[0..p-1]).
                const pos_pred = tr.answer_start + j;
                const tgt_tok = tr.tokens[tr.answer_start + j];
                const row = logits_all[(bi * seq_len + pos_pred) * vocab_size ..][0..vocab_size];

                var max_val: f32 = -std.math.inf(f32);
                var argmax_id: u32 = 0;
                for (row, 0..) |v, vi| {
                    if (v > max_val) {
                        max_val = v;
                        argmax_id = @intCast(vi);
                    }
                }
                var sum_exp: f64 = 0.0;
                for (row) |v| {
                    sum_exp += @exp(@as(f64, @floatCast(v - max_val)));
                }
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

            // Check whether enc[L] routed ANY block overlapping the target needle code at `answer_start`'s meta-context.
            if (sel_counts_opt != null and sel_blocks_opt != null and max_k > 0) {
                const q_meta = tr.answer_start / meta_stride;
                const n_blk_start = tr.needle_code_start / meta_stride;
                const n_blk_end = (tr.needle_code_start + tr.needle_code_len - 1) / meta_stride;
                if (q_meta < num_metas) {
                    const sel_k = sel_counts_opt.?.data[bi * num_metas + q_meta];
                    const blk_slice = sel_blocks_opt.?.data[(bi * num_metas + q_meta) * max_k ..][0..sel_k];
                    var hit = false;
                    for (blk_slice) |m| {
                        if (m >= n_blk_start and m <= n_blk_end) {
                            hit = true;
                            break;
                        }
                    }
                    if (hit) routing_hits += 1;
                }
            }
        }
        idx = end;
    }

    const mean_nll = if (total_answer_tokens > 0) total_nll / @as(f64, @floatFromInt(total_answer_tokens)) else 0.0;
    return .{
        .num_trials = trials.len,
        .total_answer_tokens = total_answer_tokens,
        .needle_nll = mean_nll,
        .needle_ppl = @exp(mean_nll),
        .token_exact_acc = if (total_answer_tokens > 0) @as(f64, @floatFromInt(token_matches)) / @as(f64, @floatFromInt(total_answer_tokens)) else 0.0,
        .full_exact_acc = @as(f64, @floatFromInt(full_matches)) / @as(f64, @floatFromInt(trials.len)),
        .routing_hit_rate = @as(f64, @floatFromInt(routing_hits)) / @as(f64, @floatFromInt(trials.len)),
        .min_distance = min_dist,
        .max_distance = max_dist,
        .mean_distance = @as(f64, @floatFromInt(sum_dist)) / @as(f64, @floatFromInt(trials.len)),
    };
}
