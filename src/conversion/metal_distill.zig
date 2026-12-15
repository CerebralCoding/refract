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
const lora = @import("lora.zig");
const wsp = @import("wsp.zig");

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

pub const Error = calibrate.Error || MetalError || lora.LoraError || wsp.WspError ||
    std.Io.Dir.OpenError || std.Io.File.OpenError || std.Io.File.ReadPositionalError ||
    std.Io.Dir.ReadFileAllocError || std.Io.Dir.CreateDirPathError || error{
    EmptyBatch,
    MismatchedSequenceLength,
    UnsupportedBatchMask,
    TeacherShapeMismatch,
    InvalidGradAccumSteps,
    MissingIoForCheckpointing,
    IncompatibleTrainingState,
    CorruptTrainingState,
    TrainingStateChecksumMismatch,
    CheckpointIoFailed,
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
        if (std.mem.eql(u8, text, "topk64") or std.mem.eql(u8, text, "topk")) return .topk64;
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

const MetalGdnLayerViews = struct {
    in_proj_qkv: SharedView, // [conv_dim, D]
    in_proj_z: SharedView, // [val_dim, D]
    in_proj_b: SharedView, // [hv, D]
    in_proj_a: SharedView, // [hv, D]
    conv1d_weight: SharedView, // [conv_dim, ck]
    a_log: SharedView, // [hv]
    dt_bias: SharedView, // [hv]
    norm_weight: SharedView, // [dv]
    out_proj: SharedView, // [D, val_dim]
};

const MetalGdnLayerBf16Views = struct {
    in_proj_qkv: SharedU16View,
    in_proj_z: SharedU16View,
    in_proj_b: SharedU16View,
    in_proj_a: SharedU16View,
    out_proj: SharedU16View,
};

const MetalLayerViews = struct {
    layer_kind: photon.weights.LayerKind = .full_attention,
    attn_norm: SharedView,
    w_q: SharedView,
    w_k: SharedView,
    w_v: SharedView,
    w_o: SharedView,
    q_bias: ?SharedView = null,
    k_bias: ?SharedView = null,
    v_bias: ?SharedView = null,
    q_norm: ?SharedView = null,
    k_norm: ?SharedView = null,
    gdn: ?MetalGdnLayerViews = null,
    ffn_norm: SharedView,
    w_gate: SharedView,
    w_up: SharedView,
    w_down: SharedView,
};

const MetalLayerBf16Views = struct {
    layer_kind: photon.weights.LayerKind = .full_attention,
    w_q: SharedU16View,
    w_k: SharedU16View,
    w_v: SharedU16View,
    w_o: SharedU16View,
    gdn: ?MetalGdnLayerBf16Views = null,
    w_gate: SharedU16View,
    w_up: SharedU16View,
    w_down: SharedU16View,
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
        const use_bf16_only_2d = (precision == .bf16_nax);

        var total_bytes: usize = 0;
        SharedArena.sizeFloats(&total_bytes, cfg.vocab_size * d); // embed_tokens
        if (!use_bf16_only_2d and !cfg.tie_word_embeddings) {
            SharedArena.sizeFloats(&total_bytes, cfg.vocab_size * d); // untied lm_head
        }
        for (0..cfg.n_layers) |_| {
            SharedArena.sizeFloats(&total_bytes, d); // attn_norm
            if (!use_bf16_only_2d) {
                SharedArena.sizeFloats(&total_bytes, q_dim * d);
                SharedArena.sizeFloats(&total_bytes, kv_dim * d);
                SharedArena.sizeFloats(&total_bytes, kv_dim * d);
                SharedArena.sizeFloats(&total_bytes, d * q_dim);
            }
            if (cfg.has_qkv_bias) {
                SharedArena.sizeFloats(&total_bytes, q_dim);
                SharedArena.sizeFloats(&total_bytes, kv_dim);
                SharedArena.sizeFloats(&total_bytes, kv_dim);
            }
            if (cfg.has_qk_norm) {
                SharedArena.sizeFloats(&total_bytes, cfg.head_dim);
                SharedArena.sizeFloats(&total_bytes, cfg.head_dim);
            }
            SharedArena.sizeFloats(&total_bytes, d); // ffn_norm
            if (!use_bf16_only_2d) {
                SharedArena.sizeFloats(&total_bytes, cfg.d_ff * d);
                SharedArena.sizeFloats(&total_bytes, cfg.d_ff * d);
                SharedArena.sizeFloats(&total_bytes, d * cfg.d_ff);
            }
        }
        SharedArena.sizeFloats(&total_bytes, d); // final_norm
        SharedArena.sizeFloats(&total_bytes, d); // ones_norm (unit RMSNorm for intermediate taps)

        var weight_arena = SharedArena.init(allocator);
        errdefer weight_arena.deinit();
        try weight_arena.ensureCapacity(device, total_bytes);

        const embed_tokens = weight_arena.allocFloats(cfg.vocab_size * d);
        @memcpy(embed_tokens.data, try weights.embed_tokens.asSliceConst(f32));

        const lm_head = if (!use_bf16_only_2d and !cfg.tie_word_embeddings) blk: {
            const v = weight_arena.allocFloats(cfg.vocab_size * d);
            @memcpy(v.data, try weights.lmHeadTensor().asSliceConst(f32));
            break :blk v;
        } else embed_tokens;

        const layers = try allocator.alloc(MetalLayerViews, cfg.n_layers);
        errdefer allocator.free(layers);

        const final_norm = weight_arena.allocFloats(d);
        @memcpy(final_norm.data, try weights.final_norm.asSliceConst(f32));
        const ones_norm = weight_arena.allocFloats(d);
        @memset(ones_norm.data, 1.0);

        for (layers, weights.layers) |*dl, *sl| {
            const qb: ?SharedView = if (cfg.has_qkv_bias) weight_arena.allocFloats(q_dim) else null;
            const kb: ?SharedView = if (cfg.has_qkv_bias) weight_arena.allocFloats(kv_dim) else null;
            const vb: ?SharedView = if (cfg.has_qkv_bias) weight_arena.allocFloats(kv_dim) else null;
            const qn: ?SharedView = if (cfg.has_qk_norm) weight_arena.allocFloats(cfg.head_dim) else null;
            const kn: ?SharedView = if (cfg.has_qk_norm) weight_arena.allocFloats(cfg.head_dim) else null;
            if (qb) |v| @memcpy(v.data, try sl.q_bias.?.asSliceConst(f32));
            if (kb) |v| @memcpy(v.data, try sl.k_bias.?.asSliceConst(f32));
            if (vb) |v| @memcpy(v.data, try sl.v_bias.?.asSliceConst(f32));
            if (qn) |v| @memcpy(v.data, try sl.q_norm.?.asSliceConst(f32));
            if (kn) |v| @memcpy(v.data, try sl.k_norm.?.asSliceConst(f32));

            if (use_bf16_only_2d) {
                dl.* = .{
                    .attn_norm = weight_arena.allocFloats(d),
                    .w_q = ones_norm,
                    .w_k = ones_norm,
                    .w_v = ones_norm,
                    .w_o = ones_norm,
                    .q_bias = qb,
                    .k_bias = kb,
                    .v_bias = vb,
                    .q_norm = qn,
                    .k_norm = kn,
                    .ffn_norm = weight_arena.allocFloats(d),
                    .w_gate = ones_norm,
                    .w_up = ones_norm,
                    .w_down = ones_norm,
                };
                @memcpy(dl.attn_norm.data, try sl.attn_norm.asSliceConst(f32));
                @memcpy(dl.ffn_norm.data, try sl.ffn_norm.asSliceConst(f32));
            } else {
                dl.* = .{
                    .attn_norm = weight_arena.allocFloats(d),
                    .w_q = weight_arena.allocFloats(q_dim * d),
                    .w_k = weight_arena.allocFloats(kv_dim * d),
                    .w_v = weight_arena.allocFloats(kv_dim * d),
                    .w_o = weight_arena.allocFloats(d * q_dim),
                    .q_bias = qb,
                    .k_bias = kb,
                    .v_bias = vb,
                    .q_norm = qn,
                    .k_norm = kn,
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
        }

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

            // Stream FP32 -> BF16 through a transient staging arena (freed on return)
            // so steady-state MetalTeacherRunner holds zero redundant FP32 2D weight copies.
            var layer_stage_bytes: usize = 0;
            SharedArena.sizeFloats(&layer_stage_bytes, q_dim * d);
            SharedArena.sizeFloats(&layer_stage_bytes, kv_dim * d);
            SharedArena.sizeFloats(&layer_stage_bytes, kv_dim * d);
            SharedArena.sizeFloats(&layer_stage_bytes, d * q_dim);
            SharedArena.sizeFloats(&layer_stage_bytes, cfg.d_ff * d);
            SharedArena.sizeFloats(&layer_stage_bytes, cfg.d_ff * d);
            SharedArena.sizeFloats(&layer_stage_bytes, d * cfg.d_ff);
            var lm_stage_bytes: usize = 0;
            SharedArena.sizeFloats(&lm_stage_bytes, cfg.vocab_size * d);

            var staging = SharedArena.init(allocator);
            defer staging.deinit();
            try staging.ensureCapacity(device, @max(layer_stage_bytes, lm_stage_bytes));

            // 1. Cast lm_head directly (reuse embed_tokens when tied to skip extra copy).
            {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                if (cfg.tie_word_embeddings) {
                    try train_kernels.encodeCastF32ToBf16(&enc, embed_tokens.slice, lm_head_bf16.?.slice, cfg.vocab_size * d);
                } else {
                    staging.reset();
                    const s_lm = staging.allocFloats(cfg.vocab_size * d);
                    @memcpy(s_lm.data, try weights.lmHeadTensor().asSliceConst(f32));
                    try train_kernels.encodeCastF32ToBf16(&enc, s_lm.slice, lm_head_bf16.?.slice, cfg.vocab_size * d);
                }
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "teacher_bf16_lm_head_init");
            }

            // 2. Cast each layer's 7 matrices in one staging pass per layer.
            for (lb, weights.layers) |*dl_bf16, *sl| {
                dl_bf16.* = .{
                    .w_q = bf16_weight_arena.allocU16s(q_dim * d),
                    .w_k = bf16_weight_arena.allocU16s(kv_dim * d),
                    .w_v = bf16_weight_arena.allocU16s(kv_dim * d),
                    .w_o = bf16_weight_arena.allocU16s(d * q_dim),
                    .w_gate = bf16_weight_arena.allocU16s(cfg.d_ff * d),
                    .w_up = bf16_weight_arena.allocU16s(cfg.d_ff * d),
                    .w_down = bf16_weight_arena.allocU16s(d * cfg.d_ff),
                };
                staging.reset();
                const sq = staging.allocFloats(q_dim * d);
                const sk = staging.allocFloats(kv_dim * d);
                const sv = staging.allocFloats(kv_dim * d);
                const so = staging.allocFloats(d * q_dim);
                const sg = staging.allocFloats(cfg.d_ff * d);
                const su = staging.allocFloats(cfg.d_ff * d);
                const sd = staging.allocFloats(d * cfg.d_ff);
                @memcpy(sq.data, try sl.w_q.asSliceConst(f32));
                @memcpy(sk.data, try sl.w_k.asSliceConst(f32));
                @memcpy(sv.data, try sl.w_v.asSliceConst(f32));
                @memcpy(so.data, try sl.w_o.asSliceConst(f32));
                @memcpy(sg.data, try sl.w_gate.asSliceConst(f32));
                @memcpy(su.data, try sl.w_up.asSliceConst(f32));
                @memcpy(sd.data, try sl.w_down.asSliceConst(f32));

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try train_kernels.encodeCastF32ToBf16(&enc, sq.slice, dl_bf16.w_q.slice, sq.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, sk.slice, dl_bf16.w_k.slice, sk.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, sv.slice, dl_bf16.w_v.slice, sv.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, so.slice, dl_bf16.w_o.slice, so.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, sg.slice, dl_bf16.w_gate.slice, sg.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, su.slice, dl_bf16.w_up.slice, su.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, sd.slice, dl_bf16.w_down.slice, sd.data.len);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "teacher_bf16_layer_init");
            }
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
        const TEACHER_TOPK_CHUNK_ROWS: usize = 512;
        if (need_logits) {
            const logit_rows = if (topk_extract > 0 and total_rows > TEACHER_TOPK_CHUNK_ROWS)
                TEACHER_TOPK_CHUNK_ROWS
            else
                total_rows;
            SharedArena.sizeFloats(&bytes, logit_rows * cfg.vocab_size); // logits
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

    fn encodeTeacherQkvAndRope(
        self: *const MetalTeacherRunner,
        enc: *metal.ComputeEncoder,
        lw: *const MetalLayerViews,
        li: usize,
        normed: SharedView,
        q_buf: SharedView,
        k_buf: SharedView,
        v_buf: SharedView,
        act_bf16: ?SharedU16View,
        batch_size: usize,
        seq_len: usize,
    ) MetalError!void {
        const cfg = &self.config;
        const total_rows = batch_size * seq_len;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const qb: ?BufferSlice = if (lw.q_bias) |b| b.slice else null;
        const kb: ?BufferSlice = if (lw.k_bias) |b| b.slice else null;
        const vb: ?BufferSlice = if (lw.v_bias) |b| b.slice else null;

        if (self.precision == .bf16_nax) {
            const lb = &self.layers_bf16.?[li];
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(enc, normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_q.slice, qb, q_buf.slice, total_rows, q_dim, d);
            try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_k.slice, kb, k_buf.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_v.slice, vb, v_buf.slice, total_rows, kv_dim, d);
        } else {
            try self.train_kernels.encodeMatmul(enc, normed.slice, lw.w_q.slice, qb, q_buf.slice, total_rows, q_dim, d);
            try self.train_kernels.encodeMatmul(enc, normed.slice, lw.w_k.slice, kb, k_buf.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmul(enc, normed.slice, lw.w_v.slice, vb, v_buf.slice, total_rows, kv_dim, d);
        }
        enc.memoryBarrier();

        if (lw.q_norm != null or lw.k_norm != null) {
            if (lw.q_norm) |qn| try self.photon_kernels.encodeRmsNorm(enc, q_buf.slice, qn.slice, q_buf.slice, total_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            if (lw.k_norm) |kn| try self.photon_kernels.encodeRmsNorm(enc, k_buf.slice, kn.slice, k_buf.slice, total_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        if (cfg.layerUsesRope(li)) {
            if (cfg.rope_scaling.isScaled()) {
                for (0..batch_size) |b| {
                    const q_b = BufferSlice.at(q_buf.slice.buffer, q_buf.slice.offset + @as(u64, @intCast(b * seq_len * q_dim * @sizeOf(f32))));
                    const k_b = BufferSlice.at(k_buf.slice.buffer, k_buf.slice.offset + @as(u64, @intCast(b * seq_len * kv_dim * @sizeOf(f32))));
                    try self.photon_kernels.encodeRopeScaledInPlace(enc, q_b, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_scaling);
                    try self.photon_kernels.encodeRopeScaledInPlace(enc, k_b, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, cfg.rope_scaling);
                }
            } else {
                try self.train_kernels.encodeBatchedRope(enc, q_buf.slice, batch_size, seq_len, cfg.n_heads, cfg.head_dim, 0, cfg.rope_theta, true);
                try self.train_kernels.encodeBatchedRope(enc, k_buf.slice, batch_size, seq_len, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta, true);
            }
            enc.memoryBarrier();
        }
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
            try self.encodeTeacherQkvAndRope(&enc, lw, li, normed, q_buf, k_buf, v_buf, act_bf16, batch_size, seq_len);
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
        const top_k: usize = @min(top_k_req, @min(@as(usize, 64), cfg.vocab_size));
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
        const TEACHER_TOPK_CHUNK_ROWS: usize = 512;
        const use_chunked_topk = (total_rows > TEACHER_TOPK_CHUNK_ROWS);
        const logits_rows = if (use_chunked_topk) TEACHER_TOPK_CHUNK_ROWS else total_rows;
        const logits = self.act_arena.allocFloats(logits_rows * cfg.vocab_size);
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
            try self.encodeTeacherQkvAndRope(&enc, lw, li, normed, q_buf, k_buf, v_buf, act_bf16, batch_size, seq_len);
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
        if (!use_chunked_topk) {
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
        } else {
            if (self.precision == .bf16_nax) {
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(&enc, normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
            }
            const valid_pos = seq_len - 1;
            for (0..batch_size) |bi| {
                var pos_start: usize = 0;
                while (pos_start < valid_pos) {
                    const chunk: usize = @min(TEACHER_TOPK_CHUNK_ROWS, valid_pos - pos_start);
                    const src_row = bi * seq_len + pos_start;
                    if (self.precision == .bf16_nax) {
                        const ab = act_bf16.?.slice;
                        const ab_sub = BufferSlice.at(ab.buffer, ab.offset + @as(u64, @intCast(src_row * d * @sizeOf(u16))));
                        try self.train_kernels.encodeMatmulBf16Nax(&enc, ab_sub, self.lm_head_bf16.?.slice, null, logits.slice, chunk, cfg.vocab_size, d);
                    } else {
                        const norm_sub = BufferSlice.at(normed.slice.buffer, normed.slice.offset + @as(u64, @intCast(src_row * d * @sizeOf(f32))));
                        try self.train_kernels.encodeMatmul(&enc, norm_sub, self.lm_head.slice, null, logits.slice, chunk, cfg.vocab_size, d);
                    }
                    enc.memoryBarrier();

                    const out_elem_off = (bi * valid_pos + pos_start) * top_k;
                    const ids_sub = BufferSlice.at(out_ids.slice.buffer, out_ids.slice.offset + @as(u64, @intCast(out_elem_off * @sizeOf(u32))));
                    const probs_sub = BufferSlice.at(out_probs.slice.buffer, out_probs.slice.offset + @as(u64, @intCast(out_elem_off * @sizeOf(f32))));
                    try self.train_kernels.encodeTopKExtract(
                        &enc,
                        logits.slice,
                        ids_sub,
                        probs_sub,
                        1,
                        chunk,
                        cfg.vocab_size,
                        top_k,
                        false,
                        true,
                        1.0 / temperature,
                    );
                    enc.memoryBarrier();
                    pos_start += chunk;
                }
            }
        }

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
            try self.encodeTeacherQkvAndRope(&enc, lw, li, normed, q_buf, k_buf, v_buf, act_bf16, batch_size, seq_len);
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
            try self.encodeTeacherQkvAndRope(&enc, lw, li, normed, q_buf, k_buf, v_buf, act_bf16, batch_size, seq_len);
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
    indexer_w_q: SharedView,
    indexer_w_k: SharedView,
    indexer_w_head: SharedView,
    levels: []MetalLevelViews,
};

const MetalModelBf16Views = struct {
    dec_embed: ?SharedU16View = null,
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

pub const ParamArenaMemoryStats = struct {
    param_bytes: usize,
    grad_bytes: usize,
    bf16_bytes: usize,
    full_param_bytes: usize,
    full_grad_bytes: usize,

    pub fn totalBytes(self: ParamArenaMemoryStats) usize {
        return self.param_bytes + self.grad_bytes + self.bf16_bytes;
    }

    pub fn fullTotalBytes(self: ParamArenaMemoryStats) usize {
        return self.full_param_bytes + self.full_grad_bytes + self.bf16_bytes;
    }
};

const MetalParamArena = struct {
    allocator: std.mem.Allocator,
    config: PhotonConfig,
    trainable_mask: ?TrainableMask = null,
    omit_frozen_f32_2d: bool = false,
    full_param_bytes: usize = 0,
    param_arena: SharedArena,
    grad_arena: SharedArena,
    bf16_arena: SharedArena,
    w: MetalModelViews,
    g: MetalModelViews,
    w_bf16: ?MetalModelBf16Views,

    fn calcTotalBytes(cfg: *const PhotonConfig) usize {
        return calcMaskedBytes(cfg, null, false);
    }

    fn layerIsGdn(cfg: *const PhotonConfig, stack_idx: usize, lvl: usize, li: usize) bool {
        return if (stack_idx == 0) cfg.encLayerIsGdn(lvl, li) else cfg.decLayerIsGdn(lvl, li);
    }

    fn calcMaskedBytes(cfg: *const PhotonConfig, mask_opt: ?*const TrainableMask, only_trainable: bool) usize {
        var cursor: usize = 0;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const hv = cfg.linear_num_value_heads;
        const dv = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;

        SharedArena.sizeFloats(&cursor, 1); // shared 1-float sentinel for omitted frozen views

        if (!only_trainable or mask_opt == null or mask_opt.?.enc_embed) {
            SharedArena.sizeFloats(&cursor, cfg.vocab_size * cfg.d_0_enc);
        }
        if (mask_opt == null or mask_opt.?.dec_embed) {
            SharedArena.sizeFloats(&cursor, cfg.vocab_size * d_0_dec);
        }
        const lm_head_alloc = if (only_trainable)
            (mask_opt == null or mask_opt.?.lm_head)
        else
            (mask_opt == null or mask_opt.?.lm_head);
        if (lm_head_alloc) {
            SharedArena.sizeFloats(&cursor, cfg.vocab_size * d_0_dec);
        }
        if (cfg.start_latent_mode == .learned) {
            if (!only_trainable or mask_opt == null or mask_opt.?.start_latent) {
                SharedArena.sizeFloats(&cursor, d);
            }
        }
        if (!only_trainable or mask_opt == null or mask_opt.?.lightning_indexer) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            SharedArena.sizeFloats(&cursor, d_idx * d);
            SharedArena.sizeFloats(&cursor, d_idx * d);
            SharedArena.sizeFloats(&cursor, h_idx);
        }

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const ch_train = (mask_opt == null or mask_opt.?.chunker[lvl]);
            switch (cfg.chunkerTypeAt(lvl)) {
                .concat => {},
                .rmsnorm_linear => {
                    if (!only_trainable or ch_train) SharedArena.sizeFloats(&cursor, flat_in);
                    if (ch_train) SharedArena.sizeFloats(&cursor, d * flat_in);
                    if (!only_trainable or ch_train) SharedArena.sizeFloats(&cursor, d);
                },
                .pos_linear => {
                    if (!only_trainable or ch_train) SharedArena.sizeFloats(&cursor, flat_in);
                    if (ch_train) SharedArena.sizeFloats(&cursor, d * flat_in);
                    if (!only_trainable or ch_train) SharedArena.sizeFloats(&cursor, d);
                },
                .linear => {
                    if (ch_train) SharedArena.sizeFloats(&cursor, d * flat_in);
                    if (!only_trainable or ch_train) SharedArena.sizeFloats(&cursor, d);
                },
            }

            for (0..2) |stack_idx| {
                const n_l = if (stack_idx == 0) cfg.encLayersAt(lvl) else cfg.decLayersAt(lvl);
                for (0..n_l) |li| {
                    const lay_train = if (mask_opt) |m|
                        (if (stack_idx == 0) m.isEncLayerTrainable(lvl, li) else m.isDecLayerTrainable(lvl, li))
                    else
                        true;
                    const alloc_1d = (!only_trainable or lay_train);
                    if (alloc_1d) SharedArena.sizeFloats(&cursor, d); // attn_norm
                    if (layerIsGdn(cfg, stack_idx, lvl, li)) {
                        if (lay_train) {
                            SharedArena.sizeFloats(&cursor, conv_dim * d); // in_proj_qkv
                            SharedArena.sizeFloats(&cursor, val_dim * d); // in_proj_z
                            SharedArena.sizeFloats(&cursor, hv * d); // in_proj_b
                            SharedArena.sizeFloats(&cursor, hv * d); // in_proj_a
                            SharedArena.sizeFloats(&cursor, d * val_dim); // out_proj
                        }
                        if (alloc_1d) {
                            SharedArena.sizeFloats(&cursor, conv_dim * ck); // conv1d_weight
                            SharedArena.sizeFloats(&cursor, hv); // a_log
                            SharedArena.sizeFloats(&cursor, hv); // dt_bias
                            SharedArena.sizeFloats(&cursor, dv); // norm_weight
                        }
                    } else {
                        if (lay_train) {
                            SharedArena.sizeFloats(&cursor, q_proj_out * d);
                            SharedArena.sizeFloats(&cursor, kv_dim * d);
                            SharedArena.sizeFloats(&cursor, kv_dim * d);
                            SharedArena.sizeFloats(&cursor, d * q_dim);
                        }
                        if (cfg.has_qkv_bias and alloc_1d) {
                            SharedArena.sizeFloats(&cursor, q_proj_out);
                            SharedArena.sizeFloats(&cursor, kv_dim);
                            SharedArena.sizeFloats(&cursor, kv_dim);
                        }
                        if (cfg.has_qk_norm and alloc_1d) {
                            SharedArena.sizeFloats(&cursor, cfg.head_dim);
                            SharedArena.sizeFloats(&cursor, cfg.head_dim);
                        }
                    }
                    if (alloc_1d) SharedArena.sizeFloats(&cursor, d); // ffn_norm
                    if (lay_train) {
                        SharedArena.sizeFloats(&cursor, cfg.d_ff * d);
                        SharedArena.sizeFloats(&cursor, cfg.d_ff * d);
                        SharedArena.sizeFloats(&cursor, d * cfg.d_ff);
                    }
                }
                const fn_train = if (mask_opt) |m|
                    (if (stack_idx == 0) m.enc_final_norm[lvl] else m.dec_final_norm[lvl])
                else
                    true;
                if (!only_trainable or fn_train) SharedArena.sizeFloats(&cursor, d);
            }

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            const conv_train = (mask_opt == null or mask_opt.?.converter[lvl]);
            if (conv_train) SharedArena.sizeFloats(&cursor, conv_out * d);
            if (!only_trainable or conv_train) SharedArena.sizeFloats(&cursor, conv_out);
        }
        return cursor;
    }

    fn allocLayerViewsMasked(
        cfg: *const PhotonConfig,
        arena: *SharedArena,
        sentinel: SharedView,
        is_gdn: bool,
        lay_train: bool,
        only_trainable: bool,
    ) MetalLayerViews {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const alloc_1d = (!only_trainable or lay_train);

        if (is_gdn) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hv = cfg.linear_num_value_heads;
            const dv = cfg.linear_value_head_dim;
            const ck = cfg.linear_conv_kernel_dim;
            return .{
                .layer_kind = .linear_attention,
                .attn_norm = if (alloc_1d) arena.allocFloats(d) else sentinel,
                .w_q = sentinel,
                .w_k = sentinel,
                .w_v = sentinel,
                .w_o = sentinel,
                .q_bias = null,
                .k_bias = null,
                .v_bias = null,
                .q_norm = null,
                .k_norm = null,
                .gdn = .{
                    .in_proj_qkv = if (lay_train) arena.allocFloats(conv_dim * d) else sentinel,
                    .in_proj_z = if (lay_train) arena.allocFloats(val_dim * d) else sentinel,
                    .in_proj_b = if (lay_train) arena.allocFloats(hv * d) else sentinel,
                    .in_proj_a = if (lay_train) arena.allocFloats(hv * d) else sentinel,
                    .conv1d_weight = if (alloc_1d) arena.allocFloats(conv_dim * ck) else sentinel,
                    .a_log = if (alloc_1d) arena.allocFloats(hv) else sentinel,
                    .dt_bias = if (alloc_1d) arena.allocFloats(hv) else sentinel,
                    .norm_weight = if (alloc_1d) arena.allocFloats(dv) else sentinel,
                    .out_proj = if (lay_train) arena.allocFloats(d * val_dim) else sentinel,
                },
                .ffn_norm = if (alloc_1d) arena.allocFloats(d) else sentinel,
                .w_gate = if (lay_train) arena.allocFloats(cfg.d_ff * d) else sentinel,
                .w_up = if (lay_train) arena.allocFloats(cfg.d_ff * d) else sentinel,
                .w_down = if (lay_train) arena.allocFloats(d * cfg.d_ff) else sentinel,
            };
        }

        return .{
            .layer_kind = .full_attention,
            .attn_norm = if (alloc_1d) arena.allocFloats(d) else sentinel,
            .w_q = if (lay_train) arena.allocFloats(q_proj_out * d) else sentinel,
            .w_k = if (lay_train) arena.allocFloats(kv_dim * d) else sentinel,
            .w_v = if (lay_train) arena.allocFloats(kv_dim * d) else sentinel,
            .w_o = if (lay_train) arena.allocFloats(d * q_dim) else sentinel,
            .q_bias = if (cfg.has_qkv_bias) (if (alloc_1d) arena.allocFloats(q_proj_out) else sentinel) else null,
            .k_bias = if (cfg.has_qkv_bias) (if (alloc_1d) arena.allocFloats(kv_dim) else sentinel) else null,
            .v_bias = if (cfg.has_qkv_bias) (if (alloc_1d) arena.allocFloats(kv_dim) else sentinel) else null,
            .q_norm = if (cfg.has_qk_norm) (if (alloc_1d) arena.allocFloats(cfg.head_dim) else sentinel) else null,
            .k_norm = if (cfg.has_qk_norm) (if (alloc_1d) arena.allocFloats(cfg.head_dim) else sentinel) else null,
            .gdn = null,
            .ffn_norm = if (alloc_1d) arena.allocFloats(d) else sentinel,
            .w_gate = if (lay_train) arena.allocFloats(cfg.d_ff * d) else sentinel,
            .w_up = if (lay_train) arena.allocFloats(cfg.d_ff * d) else sentinel,
            .w_down = if (lay_train) arena.allocFloats(d * cfg.d_ff) else sentinel,
        };
    }

    fn allocViewsMasked(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        arena: *SharedArena,
        mask_opt: ?*const TrainableMask,
        only_trainable: bool,
    ) std.mem.Allocator.Error!MetalModelViews {
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        const sentinel = arena.allocFloats(1);
        sentinel.data[0] = 0.0;

        const enc_embed = if (!only_trainable or mask_opt == null or mask_opt.?.enc_embed)
            arena.allocFloats(cfg.vocab_size * cfg.d_0_enc)
        else
            sentinel;
        const dec_embed = if (mask_opt == null or mask_opt.?.dec_embed)
            arena.allocFloats(cfg.vocab_size * d_0_dec)
        else
            sentinel;
        const lm_head = if (mask_opt == null or mask_opt.?.lm_head)
            arena.allocFloats(cfg.vocab_size * d_0_dec)
        else
            sentinel;
        const start_latent: ?SharedView = if (cfg.start_latent_mode == .learned)
            (if (!only_trainable or mask_opt == null or mask_opt.?.start_latent) arena.allocFloats(d) else sentinel)
        else
            null;
        const idx_alloc = (!only_trainable or mask_opt == null or mask_opt.?.lightning_indexer);
        const indexer_w_q = if (idx_alloc) arena.allocFloats(@as(usize, @intCast(cfg.lightning_indexer_dim)) * d) else sentinel;
        const indexer_w_k = if (idx_alloc) arena.allocFloats(@as(usize, @intCast(cfg.lightning_indexer_dim)) * d) else sentinel;
        const indexer_w_head = if (idx_alloc) arena.allocFloats(@intCast(cfg.lightning_indexer_heads)) else sentinel;

        const levels = try allocator.alloc(MetalLevelViews, cfg.num_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                allocator.free(lv.encoder.layers);
                allocator.free(lv.decoder.layers);
            }
            allocator.free(levels);
        }

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const ch_train = (mask_opt == null or mask_opt.?.chunker[lvl]);
            const chunker: MetalChunkerViews = switch (cfg.chunkerTypeAt(lvl)) {
                .concat => .concat,
                .rmsnorm_linear => .{ .rmsnorm_linear = .{
                    .norm_weight = if (!only_trainable or ch_train) arena.allocFloats(flat_in) else sentinel,
                    .proj_weight = if (ch_train) arena.allocFloats(d * flat_in) else sentinel,
                    .proj_bias = if (!only_trainable or ch_train) arena.allocFloats(d) else sentinel,
                } },
                .pos_linear => .{ .pos_linear = .{
                    .pos_emb = if (!only_trainable or ch_train) arena.allocFloats(flat_in) else sentinel,
                    .proj_weight = if (ch_train) arena.allocFloats(d * flat_in) else sentinel,
                    .proj_bias = if (!only_trainable or ch_train) arena.allocFloats(d) else sentinel,
                } },
                .linear => .{ .linear = .{
                    .proj_weight = if (ch_train) arena.allocFloats(d * flat_in) else sentinel,
                    .proj_bias = if (!only_trainable or ch_train) arena.allocFloats(d) else sentinel,
                } },
            };

            const enc_layers = try allocator.alloc(MetalLayerViews, cfg.encLayersAt(lvl));
            errdefer allocator.free(enc_layers);
            for (enc_layers, 0..) |*l, li| {
                const lay_train = (mask_opt == null or mask_opt.?.isEncLayerTrainable(lvl, li));
                l.* = allocLayerViewsMasked(cfg, arena, sentinel, cfg.encLayerIsGdn(lvl, li), lay_train, only_trainable);
            }
            const enc_final_norm = if (!only_trainable or mask_opt == null or mask_opt.?.enc_final_norm[lvl])
                arena.allocFloats(d)
            else
                sentinel;

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            const conv_train = (mask_opt == null or mask_opt.?.converter[lvl]);
            const converter = MetalConverterViews{
                .weight = if (conv_train) arena.allocFloats(conv_out * d) else sentinel,
                .bias = if (!only_trainable or conv_train) arena.allocFloats(conv_out) else sentinel,
            };

            const dec_layers = try allocator.alloc(MetalLayerViews, cfg.decLayersAt(lvl));
            errdefer allocator.free(dec_layers);
            for (dec_layers, 0..) |*l, li| {
                const lay_train = (mask_opt == null or mask_opt.?.isDecLayerTrainable(lvl, li));
                l.* = allocLayerViewsMasked(cfg, arena, sentinel, cfg.decLayerIsGdn(lvl, li), lay_train, only_trainable);
            }
            const dec_final_norm = if (!only_trainable or mask_opt == null or mask_opt.?.dec_final_norm[lvl])
                arena.allocFloats(d)
            else
                sentinel;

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
            .indexer_w_q = indexer_w_q,
            .indexer_w_k = indexer_w_k,
            .indexer_w_head = indexer_w_head,
            .levels = levels,
        };
    }

    fn freeViews(allocator: std.mem.Allocator, mv: *MetalModelViews) void {
        for (mv.levels) |*lv| {
            allocator.free(lv.encoder.layers);
            allocator.free(lv.decoder.layers);
        }
        allocator.free(mv.levels);
    }

    fn calcTotalBf16Bytes(cfg: *const PhotonConfig, include_dec_embed: bool) usize {
        var cursor: usize = 0;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const hv = cfg.linear_num_value_heads;

        SharedArena.sizeU16s(&cursor, 1); // sentinel
        if (include_dec_embed) {
            SharedArena.sizeU16s(&cursor, cfg.vocab_size * d_0_dec); // frozen dec_embed
        }
        SharedArena.sizeU16s(&cursor, cfg.vocab_size * d_0_dec); // lm_head

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            if (cfg.chunkerTypeAt(lvl) != .concat) {
                SharedArena.sizeU16s(&cursor, d * flat_in);
            }
            for (0..2) |stack_idx| {
                const n_l = if (stack_idx == 0) cfg.encLayersAt(lvl) else cfg.decLayersAt(lvl);
                for (0..n_l) |li| {
                    if (layerIsGdn(cfg, stack_idx, lvl, li)) {
                        SharedArena.sizeU16s(&cursor, conv_dim * d);
                        SharedArena.sizeU16s(&cursor, val_dim * d);
                        SharedArena.sizeU16s(&cursor, hv * d);
                        SharedArena.sizeU16s(&cursor, hv * d);
                        SharedArena.sizeU16s(&cursor, d * val_dim);
                    } else {
                        SharedArena.sizeU16s(&cursor, q_proj_out * d);
                        SharedArena.sizeU16s(&cursor, kv_dim * d);
                        SharedArena.sizeU16s(&cursor, kv_dim * d);
                        SharedArena.sizeU16s(&cursor, d * q_dim);
                    }
                    SharedArena.sizeU16s(&cursor, cfg.d_ff * d);
                    SharedArena.sizeU16s(&cursor, cfg.d_ff * d);
                    SharedArena.sizeU16s(&cursor, d * cfg.d_ff);
                }
            }
            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            SharedArena.sizeU16s(&cursor, conv_out * d);
        }
        return cursor;
    }

    fn allocBf16LayerViews(cfg: *const PhotonConfig, arena: *SharedArena, sentinel: SharedU16View, is_gdn: bool) MetalLayerBf16Views {
        const d = cfg.d_model;
        if (is_gdn) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hv = cfg.linear_num_value_heads;
            return .{
                .layer_kind = .linear_attention,
                .w_q = sentinel,
                .w_k = sentinel,
                .w_v = sentinel,
                .w_o = sentinel,
                .gdn = .{
                    .in_proj_qkv = arena.allocU16s(conv_dim * d),
                    .in_proj_z = arena.allocU16s(val_dim * d),
                    .in_proj_b = arena.allocU16s(hv * d),
                    .in_proj_a = arena.allocU16s(hv * d),
                    .out_proj = arena.allocU16s(d * val_dim),
                },
                .w_gate = arena.allocU16s(cfg.d_ff * d),
                .w_up = arena.allocU16s(cfg.d_ff * d),
                .w_down = arena.allocU16s(d * cfg.d_ff),
            };
        }
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        return .{
            .layer_kind = .full_attention,
            .w_q = arena.allocU16s(q_proj_out * d),
            .w_k = arena.allocU16s(kv_dim * d),
            .w_v = arena.allocU16s(kv_dim * d),
            .w_o = arena.allocU16s(d * q_dim),
            .gdn = null,
            .w_gate = arena.allocU16s(cfg.d_ff * d),
            .w_up = arena.allocU16s(cfg.d_ff * d),
            .w_down = arena.allocU16s(d * cfg.d_ff),
        };
    }

    fn allocBf16Views(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        arena: *SharedArena,
        include_dec_embed: bool,
    ) std.mem.Allocator.Error!MetalModelBf16Views {
        const d = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        const sentinel = arena.allocU16s(1);
        sentinel.data[0] = 0;

        const dec_embed: ?SharedU16View = if (include_dec_embed) arena.allocU16s(cfg.vocab_size * d_0_dec) else null;
        const lm_head = arena.allocU16s(cfg.vocab_size * d_0_dec);
        const levels = try allocator.alloc(MetalLevelBf16Views, cfg.num_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                allocator.free(lv.encoder.layers);
                allocator.free(lv.decoder.layers);
            }
            allocator.free(levels);
        }

        for (0..cfg.num_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const chunker_proj: ?SharedU16View = if (cfg.chunkerTypeAt(lvl) != .concat)
                arena.allocU16s(d * flat_in)
            else
                null;

            const enc_layers = try allocator.alloc(MetalLayerBf16Views, cfg.encLayersAt(lvl));
            errdefer allocator.free(enc_layers);
            for (enc_layers, 0..) |*l, li| {
                l.* = allocBf16LayerViews(cfg, arena, sentinel, cfg.encLayerIsGdn(lvl, li));
            }

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            const converter_weight = arena.allocU16s(conv_out * d);

            const dec_layers = try allocator.alloc(MetalLayerBf16Views, cfg.decLayersAt(lvl));
            errdefer allocator.free(dec_layers);
            for (dec_layers, 0..) |*l, li| {
                l.* = allocBf16LayerViews(cfg, arena, sentinel, cfg.decLayerIsGdn(lvl, li));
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
            .dec_embed = dec_embed,
            .lm_head = lm_head,
            .levels = levels,
        };
    }

    fn freeBf16Views(allocator: std.mem.Allocator, mv: *MetalModelBf16Views) void {
        for (mv.levels) |*lv| {
            allocator.free(lv.encoder.layers);
            allocator.free(lv.decoder.layers);
        }
        allocator.free(mv.levels);
    }

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: PhotonConfig, enable_bf16: bool) Error!MetalParamArena {
        return initWithMask(allocator, device, cfg, enable_bf16, null);
    }

    fn initWithMask(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: PhotonConfig,
        enable_bf16: bool,
        trainable_mask: ?*const TrainableMask,
    ) Error!MetalParamArena {
        const full_bytes = calcTotalBytes(&cfg);
        const omit_frozen_f32_2d = enable_bf16 and (trainable_mask != null);
        const bf16_dec_embed = omit_frozen_f32_2d and !trainable_mask.?.dec_embed;
        const param_bytes = calcMaskedBytes(&cfg, if (omit_frozen_f32_2d) trainable_mask else null, false);
        const grad_bytes = calcMaskedBytes(&cfg, trainable_mask, true);

        var param_arena = SharedArena.init(allocator);
        errdefer param_arena.deinit();
        try param_arena.ensureCapacity(device, param_bytes);

        var grad_arena = SharedArena.init(allocator);
        errdefer grad_arena.deinit();
        try grad_arena.ensureCapacity(device, grad_bytes);
        @memset(grad_arena.base_bytes, 0);

        var bf16_arena = SharedArena.init(allocator);
        errdefer bf16_arena.deinit();
        if (enable_bf16) {
            try bf16_arena.ensureCapacity(device, calcTotalBf16Bytes(&cfg, bf16_dec_embed));
        }

        var w = try allocViewsMasked(allocator, &cfg, &param_arena, if (omit_frozen_f32_2d) trainable_mask else null, false);
        errdefer freeViews(allocator, &w);
        var g = try allocViewsMasked(allocator, &cfg, &grad_arena, trainable_mask, true);
        errdefer freeViews(allocator, &g);
        var w_bf16: ?MetalModelBf16Views = if (enable_bf16)
            try allocBf16Views(allocator, &cfg, &bf16_arena, bf16_dec_embed)
        else
            null;
        errdefer if (w_bf16) |*b| freeBf16Views(allocator, b);

        return .{
            .allocator = allocator,
            .config = cfg,
            .trainable_mask = if (trainable_mask) |m| m.* else null,
            .omit_frozen_f32_2d = omit_frozen_f32_2d,
            .full_param_bytes = full_bytes,
            .param_arena = param_arena,
            .grad_arena = grad_arena,
            .bf16_arena = bf16_arena,
            .w = w,
            .g = g,
            .w_bf16 = w_bf16,
        };
    }

    pub fn embedLookupDec(self: *const MetalParamArena, tokens: []const u32, out: []f32) photon.Error!void {
        const vocab_size = self.config.vocab_size;
        const d_0_dec = self.config.d0Dec();
        if (self.w.dec_embed.data.len == vocab_size * d_0_dec) {
            try photon.ops.embedLookup(tokens, self.w.dec_embed.data, vocab_size, d_0_dec, out);
            return;
        }
        const bf_tbl = self.w_bf16.?.dec_embed.?.data;
        std.debug.assert(bf_tbl.len == vocab_size * d_0_dec);
        std.debug.assert(out.len == tokens.len * d_0_dec);
        for (tokens, 0..) |tok, ti| {
            if (tok >= vocab_size) return error.TokenIdOutOfRange;
            const src = bf_tbl[@as(usize, tok) * d_0_dec ..][0..d_0_dec];
            const dst = out[ti * d_0_dec ..][0..d_0_dec];
            for (src, dst) |b16, *fv| {
                fv.* = @bitCast(@as(u32, b16) << 16);
            }
        }
    }

    pub fn memoryStats(self: *const MetalParamArena) ParamArenaMemoryStats {
        return .{
            .param_bytes = self.param_arena.capacity,
            .grad_bytes = self.grad_arena.capacity,
            .bf16_bytes = self.bf16_arena.capacity,
            .full_param_bytes = self.full_param_bytes,
            .full_grad_bytes = self.full_param_bytes,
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

    fn copyIfAllocated(dst: SharedView, src: []const f32) void {
        if (dst.data.len == src.len) {
            @memcpy(dst.data, src);
        }
    }

    fn downloadIfAllocated(dst: []f32, src: SharedView) void {
        if (src.data.len == dst.len) {
            @memcpy(dst, src.data);
        }
    }

    fn downloadGradOrZero(dst: []f32, src: SharedView) void {
        if (src.data.len == dst.len) {
            @memcpy(dst, src.data);
        } else {
            @memset(dst, 0.0);
        }
    }

    fn castHostTensorToBf16(
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
        staging: *SharedArena,
        src: *const core.HostTensor,
        dst_bf16: SharedU16View,
    ) Error!void {
        const vals = try src.asSliceConst(f32);
        try staging.ensureCapacity(device, vals.len * @sizeOf(f32) + ALIGN_BYTES);
        staging.reset();
        const s_view = staging.allocFloats(vals.len);
        @memcpy(s_view.data, vals);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try train_kernels.encodeCastF32ToBf16(&enc, s_view.slice, dst_bf16.slice, vals.len);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_stream_frozen_bf16");
    }

    pub fn uploadWeightsAndSyncBf16(
        self: *MetalParamArena,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
        weights: *const PhotonWeights,
    ) Error!void {
        try self.uploadWeights(weights);
        const wb = self.w_bf16 orelse return;
        if (!self.omit_frozen_f32_2d) {
            try self.syncAllBf16Shadows(device, train_kernels, profiler);
            return;
        }

        // Sync trainable 2D weights from param_arena in 1 CB, and stream frozen 2D weights
        // directly from host PhotonWeights into bf16_arena via a transient staging arena!
        var staging = SharedArena.init(self.allocator);
        defer staging.deinit();

        if (wb.dec_embed) |dec_bf16| {
            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &weights.dec_embed, dec_bf16);
        }

        if (self.w.lm_head.data.len == wb.lm_head.data.len) {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try train_kernels.encodeCastF32ToBf16(&enc, self.w.lm_head.slice, wb.lm_head.slice, wb.lm_head.data.len);
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
        } else {
            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &weights.lm_head, wb.lm_head);
        }

        for (self.w.levels, wb.levels, weights.levels) |*wl, *bl, *src_l| {
            switch (wl.chunker) {
                .concat => {},
                .rmsnorm_linear => |wc| {
                    if (wc.proj_weight.data.len == bl.chunker_proj_weight.?.data.len) {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len);
                        enc.end();
                        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
                    } else {
                        try castHostTensorToBf16(device, train_kernels, profiler, &staging, &src_l.chunker.rmsnorm_linear.proj_weight, bl.chunker_proj_weight.?);
                    }
                },
                .pos_linear => |wc| {
                    if (wc.proj_weight.data.len == bl.chunker_proj_weight.?.data.len) {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len);
                        enc.end();
                        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
                    } else {
                        try castHostTensorToBf16(device, train_kernels, profiler, &staging, &src_l.chunker.pos_linear.proj_weight, bl.chunker_proj_weight.?);
                    }
                },
                .linear => |wc| {
                    if (wc.proj_weight.data.len == bl.chunker_proj_weight.?.data.len) {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len);
                        enc.end();
                        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
                    } else {
                        try castHostTensorToBf16(device, train_kernels, profiler, &staging, &src_l.chunker.linear.proj_weight, bl.chunker_proj_weight.?);
                    }
                },
            }

            if (wl.converter.weight.data.len == bl.converter_weight.data.len) {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try train_kernels.encodeCastF32ToBf16(&enc, wl.converter.weight.slice, bl.converter_weight.slice, wl.converter.weight.data.len);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
            } else {
                try castHostTensorToBf16(device, train_kernels, profiler, &staging, &src_l.converter.weight, bl.converter_weight);
            }

            const stack_pairs = .{
                .{ wl.encoder.layers, bl.encoder.layers, src_l.encoder.layers },
                .{ wl.decoder.layers, bl.decoder.layers, src_l.decoder.layers },
            };
            inline for (stack_pairs) |sp| {
                for (sp[0], sp[1], sp[2]) |*lay, *blay, *slay| {
                    const has_f32 = (lay.w_gate.data.len == blay.w_gate.data.len);
                    if (has_f32) {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        if (lay.layer_kind == .linear_attention) {
                            const gl = &lay.gdn.?;
                            const gbl = &blay.gdn.?;
                            try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_qkv.slice, gbl.in_proj_qkv.slice, gl.in_proj_qkv.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_z.slice, gbl.in_proj_z.slice, gl.in_proj_z.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_b.slice, gbl.in_proj_b.slice, gl.in_proj_b.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_a.slice, gbl.in_proj_a.slice, gl.in_proj_a.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, gl.out_proj.slice, gbl.out_proj.slice, gl.out_proj.data.len);
                        } else {
                            try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                            try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                        }
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_gate.slice, blay.w_gate.slice, lay.w_gate.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_up.slice, blay.w_up.slice, lay.w_up.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_down.slice, blay.w_down.slice, lay.w_down.data.len);
                        enc.end();
                        _ = try TrainKernelLib.submitAndProfile(&cmd, profiler, "distill_sync_bf16_shadows");
                    } else {
                        if (lay.layer_kind == .linear_attention) {
                            const sg = &slay.gdn.?;
                            const gbl = &blay.gdn.?;
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &sg.in_proj_qkv, gbl.in_proj_qkv);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &sg.in_proj_z, gbl.in_proj_z);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &sg.in_proj_b, gbl.in_proj_b);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &sg.in_proj_a, gbl.in_proj_a);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &sg.out_proj, gbl.out_proj);
                        } else {
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_q, blay.w_q);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_k, blay.w_k);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_v, blay.w_v);
                            try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_o, blay.w_o);
                        }
                        try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_gate, blay.w_gate);
                        try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_up, blay.w_up);
                        try castHostTensorToBf16(device, train_kernels, profiler, &staging, &slay.w_down, blay.w_down);
                    }
                }
            }
        }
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

        if (self.w.lm_head.data.len == wb.lm_head.data.len) {
            try train_kernels.encodeCastF32ToBf16(&enc, self.w.lm_head.slice, wb.lm_head.slice, self.w.lm_head.data.len);
        }
        for (self.w.levels, wb.levels) |*wl, *bl| {
            switch (wl.chunker) {
                .concat => {},
                .rmsnorm_linear => |wc| if (wc.proj_weight.data.len == bl.chunker_proj_weight.?.data.len) try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len),
                .pos_linear => |wc| if (wc.proj_weight.data.len == bl.chunker_proj_weight.?.data.len) try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len),
                .linear => |wc| if (wc.proj_weight.data.len == bl.chunker_proj_weight.?.data.len) try train_kernels.encodeCastF32ToBf16(&enc, wc.proj_weight.slice, bl.chunker_proj_weight.?.slice, wc.proj_weight.data.len),
            }
            for (wl.encoder.layers, bl.encoder.layers) |*lay, *blay| {
                if (lay.w_gate.data.len != blay.w_gate.data.len) continue;
                if (lay.layer_kind == .linear_attention) {
                    const gl = &lay.gdn.?;
                    const gbl = &blay.gdn.?;
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_qkv.slice, gbl.in_proj_qkv.slice, gl.in_proj_qkv.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_z.slice, gbl.in_proj_z.slice, gl.in_proj_z.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_b.slice, gbl.in_proj_b.slice, gl.in_proj_b.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_a.slice, gbl.in_proj_a.slice, gl.in_proj_a.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.out_proj.slice, gbl.out_proj.slice, gl.out_proj.data.len);
                } else {
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                }
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_gate.slice, blay.w_gate.slice, lay.w_gate.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_up.slice, blay.w_up.slice, lay.w_up.data.len);
                try train_kernels.encodeCastF32ToBf16(&enc, lay.w_down.slice, blay.w_down.slice, lay.w_down.data.len);
            }
            if (wl.converter.weight.data.len == bl.converter_weight.data.len) {
                try train_kernels.encodeCastF32ToBf16(&enc, wl.converter.weight.slice, bl.converter_weight.slice, wl.converter.weight.data.len);
            }
            for (wl.decoder.layers, bl.decoder.layers) |*lay, *blay| {
                if (lay.w_gate.data.len != blay.w_gate.data.len) continue;
                if (lay.layer_kind == .linear_attention) {
                    const gl = &lay.gdn.?;
                    const gbl = &blay.gdn.?;
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_qkv.slice, gbl.in_proj_qkv.slice, gl.in_proj_qkv.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_z.slice, gbl.in_proj_z.slice, gl.in_proj_z.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_b.slice, gbl.in_proj_b.slice, gl.in_proj_b.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.in_proj_a.slice, gbl.in_proj_a.slice, gl.in_proj_a.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, gl.out_proj.slice, gbl.out_proj.slice, gl.out_proj.data.len);
                } else {
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                    try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                }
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
        copyIfAllocated(self.w.enc_embed, try weights.enc_embed.asSliceConst(f32));
        copyIfAllocated(self.w.dec_embed, try weights.dec_embed.asSliceConst(f32));
        copyIfAllocated(self.w.lm_head, try weights.lm_head.asSliceConst(f32));
        if (self.w.start_latent) |sl| {
            copyIfAllocated(sl, try weights.start_latent.?.asSliceConst(f32));
        }
        copyIfAllocated(self.w.indexer_w_q, try weights.indexer_w_q.asSliceConst(f32));
        copyIfAllocated(self.w.indexer_w_k, try weights.indexer_w_k.asSliceConst(f32));
        copyIfAllocated(self.w.indexer_w_head, try weights.indexer_w_head.asSliceConst(f32));
        for (self.w.levels, weights.levels) |*dst_l, *src_l| {
            switch (dst_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |dc| {
                    const sc = &src_l.chunker.rmsnorm_linear;
                    copyIfAllocated(dc.norm_weight, try sc.norm_weight.asSliceConst(f32));
                    copyIfAllocated(dc.proj_weight, try sc.proj_weight.asSliceConst(f32));
                    copyIfAllocated(dc.proj_bias, try sc.proj_bias.asSliceConst(f32));
                },
                .pos_linear => |dc| {
                    const sc = &src_l.chunker.pos_linear;
                    copyIfAllocated(dc.pos_emb, try sc.pos_emb.asSliceConst(f32));
                    copyIfAllocated(dc.proj_weight, try sc.proj_weight.asSliceConst(f32));
                    copyIfAllocated(dc.proj_bias, try sc.proj_bias.asSliceConst(f32));
                },
                .linear => |dc| {
                    const sc = &src_l.chunker.linear;
                    copyIfAllocated(dc.proj_weight, try sc.proj_weight.asSliceConst(f32));
                    copyIfAllocated(dc.proj_bias, try sc.proj_bias.asSliceConst(f32));
                },
            }
            for (dst_l.encoder.layers, src_l.encoder.layers) |dl, *sl| {
                copyIfAllocated(dl.attn_norm, try sl.attn_norm.asSliceConst(f32));
                if (dl.layer_kind == .linear_attention) {
                    const dg = &dl.gdn.?;
                    const sg = &sl.gdn.?;
                    copyIfAllocated(dg.in_proj_qkv, try sg.in_proj_qkv.asSliceConst(f32));
                    copyIfAllocated(dg.in_proj_z, try sg.in_proj_z.asSliceConst(f32));
                    copyIfAllocated(dg.in_proj_b, try sg.in_proj_b.asSliceConst(f32));
                    copyIfAllocated(dg.in_proj_a, try sg.in_proj_a.asSliceConst(f32));
                    copyIfAllocated(dg.conv1d_weight, try sg.conv1d_weight.asSliceConst(f32));
                    copyIfAllocated(dg.a_log, try sg.a_log.asSliceConst(f32));
                    copyIfAllocated(dg.dt_bias, try sg.dt_bias.asSliceConst(f32));
                    copyIfAllocated(dg.norm_weight, try sg.norm_weight.asSliceConst(f32));
                    copyIfAllocated(dg.out_proj, try sg.out_proj.asSliceConst(f32));
                } else {
                    copyIfAllocated(dl.w_q, try sl.w_q.asSliceConst(f32));
                    copyIfAllocated(dl.w_k, try sl.w_k.asSliceConst(f32));
                    copyIfAllocated(dl.w_v, try sl.w_v.asSliceConst(f32));
                    copyIfAllocated(dl.w_o, try sl.w_o.asSliceConst(f32));
                    if (dl.q_bias) |v| copyIfAllocated(v, try sl.q_bias.?.asSliceConst(f32));
                    if (dl.k_bias) |v| copyIfAllocated(v, try sl.k_bias.?.asSliceConst(f32));
                    if (dl.v_bias) |v| copyIfAllocated(v, try sl.v_bias.?.asSliceConst(f32));
                    if (dl.q_norm) |v| copyIfAllocated(v, try sl.q_norm.?.asSliceConst(f32));
                    if (dl.k_norm) |v| copyIfAllocated(v, try sl.k_norm.?.asSliceConst(f32));
                }
                copyIfAllocated(dl.ffn_norm, try sl.ffn_norm.asSliceConst(f32));
                copyIfAllocated(dl.w_gate, try sl.w_gate.asSliceConst(f32));
                copyIfAllocated(dl.w_up, try sl.w_up.asSliceConst(f32));
                copyIfAllocated(dl.w_down, try sl.w_down.asSliceConst(f32));
            }
            copyIfAllocated(dst_l.encoder.final_norm, try src_l.encoder.final_norm.asSliceConst(f32));
            copyIfAllocated(dst_l.converter.weight, try src_l.converter.weight.asSliceConst(f32));
            copyIfAllocated(dst_l.converter.bias, try src_l.converter.bias.asSliceConst(f32));
            for (dst_l.decoder.layers, src_l.decoder.layers) |dl, *sl| {
                copyIfAllocated(dl.attn_norm, try sl.attn_norm.asSliceConst(f32));
                if (dl.layer_kind == .linear_attention) {
                    const dg = &dl.gdn.?;
                    const sg = &sl.gdn.?;
                    copyIfAllocated(dg.in_proj_qkv, try sg.in_proj_qkv.asSliceConst(f32));
                    copyIfAllocated(dg.in_proj_z, try sg.in_proj_z.asSliceConst(f32));
                    copyIfAllocated(dg.in_proj_b, try sg.in_proj_b.asSliceConst(f32));
                    copyIfAllocated(dg.in_proj_a, try sg.in_proj_a.asSliceConst(f32));
                    copyIfAllocated(dg.conv1d_weight, try sg.conv1d_weight.asSliceConst(f32));
                    copyIfAllocated(dg.a_log, try sg.a_log.asSliceConst(f32));
                    copyIfAllocated(dg.dt_bias, try sg.dt_bias.asSliceConst(f32));
                    copyIfAllocated(dg.norm_weight, try sg.norm_weight.asSliceConst(f32));
                    copyIfAllocated(dg.out_proj, try sg.out_proj.asSliceConst(f32));
                } else {
                    copyIfAllocated(dl.w_q, try sl.w_q.asSliceConst(f32));
                    copyIfAllocated(dl.w_k, try sl.w_k.asSliceConst(f32));
                    copyIfAllocated(dl.w_v, try sl.w_v.asSliceConst(f32));
                    copyIfAllocated(dl.w_o, try sl.w_o.asSliceConst(f32));
                    if (dl.q_bias) |v| copyIfAllocated(v, try sl.q_bias.?.asSliceConst(f32));
                    if (dl.k_bias) |v| copyIfAllocated(v, try sl.k_bias.?.asSliceConst(f32));
                    if (dl.v_bias) |v| copyIfAllocated(v, try sl.v_bias.?.asSliceConst(f32));
                    if (dl.q_norm) |v| copyIfAllocated(v, try sl.q_norm.?.asSliceConst(f32));
                    if (dl.k_norm) |v| copyIfAllocated(v, try sl.k_norm.?.asSliceConst(f32));
                }
                copyIfAllocated(dl.ffn_norm, try sl.ffn_norm.asSliceConst(f32));
                copyIfAllocated(dl.w_gate, try sl.w_gate.asSliceConst(f32));
                copyIfAllocated(dl.w_up, try sl.w_up.asSliceConst(f32));
                copyIfAllocated(dl.w_down, try sl.w_down.asSliceConst(f32));
            }
            copyIfAllocated(dst_l.decoder.final_norm, try src_l.decoder.final_norm.asSliceConst(f32));
        }
    }

    pub fn downloadWeights(self: *const MetalParamArena, dst: *PhotonWeights) photon.Error!void {
        downloadIfAllocated(try dst.enc_embed.asSliceMut(f32), self.w.enc_embed);
        downloadIfAllocated(try dst.dec_embed.asSliceMut(f32), self.w.dec_embed);
        downloadIfAllocated(try dst.lm_head.asSliceMut(f32), self.w.lm_head);
        if (self.w.start_latent) |sl| {
            downloadIfAllocated(try dst.start_latent.?.asSliceMut(f32), sl);
        }
        downloadIfAllocated(try dst.indexer_w_q.asSliceMut(f32), self.w.indexer_w_q);
        downloadIfAllocated(try dst.indexer_w_k.asSliceMut(f32), self.w.indexer_w_k);
        downloadIfAllocated(try dst.indexer_w_head.asSliceMut(f32), self.w.indexer_w_head);
        for (self.w.levels, dst.levels) |*src_l, *dst_l| {
            switch (src_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |sc| {
                    const dc = &dst_l.chunker.rmsnorm_linear;
                    downloadIfAllocated(try dc.norm_weight.asSliceMut(f32), sc.norm_weight);
                    downloadIfAllocated(try dc.proj_weight.asSliceMut(f32), sc.proj_weight);
                    downloadIfAllocated(try dc.proj_bias.asSliceMut(f32), sc.proj_bias);
                },
                .pos_linear => |sc| {
                    const dc = &dst_l.chunker.pos_linear;
                    downloadIfAllocated(try dc.pos_emb.asSliceMut(f32), sc.pos_emb);
                    downloadIfAllocated(try dc.proj_weight.asSliceMut(f32), sc.proj_weight);
                    downloadIfAllocated(try dc.proj_bias.asSliceMut(f32), sc.proj_bias);
                },
                .linear => |sc| {
                    const dc = &dst_l.chunker.linear;
                    downloadIfAllocated(try dc.proj_weight.asSliceMut(f32), sc.proj_weight);
                    downloadIfAllocated(try dc.proj_bias.asSliceMut(f32), sc.proj_bias);
                },
            }
            for (src_l.encoder.layers, dst_l.encoder.layers) |sl, *dl| {
                downloadIfAllocated(try dl.attn_norm.asSliceMut(f32), sl.attn_norm);
                if (sl.layer_kind == .linear_attention) {
                    const sg = &sl.gdn.?;
                    const dg = &dl.gdn.?;
                    downloadIfAllocated(try dg.in_proj_qkv.asSliceMut(f32), sg.in_proj_qkv);
                    downloadIfAllocated(try dg.in_proj_z.asSliceMut(f32), sg.in_proj_z);
                    downloadIfAllocated(try dg.in_proj_b.asSliceMut(f32), sg.in_proj_b);
                    downloadIfAllocated(try dg.in_proj_a.asSliceMut(f32), sg.in_proj_a);
                    downloadIfAllocated(try dg.conv1d_weight.asSliceMut(f32), sg.conv1d_weight);
                    downloadIfAllocated(try dg.a_log.asSliceMut(f32), sg.a_log);
                    downloadIfAllocated(try dg.dt_bias.asSliceMut(f32), sg.dt_bias);
                    downloadIfAllocated(try dg.norm_weight.asSliceMut(f32), sg.norm_weight);
                    downloadIfAllocated(try dg.out_proj.asSliceMut(f32), sg.out_proj);
                } else {
                    downloadIfAllocated(try dl.w_q.asSliceMut(f32), sl.w_q);
                    downloadIfAllocated(try dl.w_k.asSliceMut(f32), sl.w_k);
                    downloadIfAllocated(try dl.w_v.asSliceMut(f32), sl.w_v);
                    downloadIfAllocated(try dl.w_o.asSliceMut(f32), sl.w_o);
                    if (sl.q_bias) |v| downloadIfAllocated(try dl.q_bias.?.asSliceMut(f32), v);
                    if (sl.k_bias) |v| downloadIfAllocated(try dl.k_bias.?.asSliceMut(f32), v);
                    if (sl.v_bias) |v| downloadIfAllocated(try dl.v_bias.?.asSliceMut(f32), v);
                    if (sl.q_norm) |v| downloadIfAllocated(try dl.q_norm.?.asSliceMut(f32), v);
                    if (sl.k_norm) |v| downloadIfAllocated(try dl.k_norm.?.asSliceMut(f32), v);
                }
                downloadIfAllocated(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm);
                downloadIfAllocated(try dl.w_gate.asSliceMut(f32), sl.w_gate);
                downloadIfAllocated(try dl.w_up.asSliceMut(f32), sl.w_up);
                downloadIfAllocated(try dl.w_down.asSliceMut(f32), sl.w_down);
            }
            downloadIfAllocated(try dst_l.encoder.final_norm.asSliceMut(f32), src_l.encoder.final_norm);
            downloadIfAllocated(try dst_l.converter.weight.asSliceMut(f32), src_l.converter.weight);
            downloadIfAllocated(try dst_l.converter.bias.asSliceMut(f32), src_l.converter.bias);
            for (src_l.decoder.layers, dst_l.decoder.layers) |sl, *dl| {
                downloadIfAllocated(try dl.attn_norm.asSliceMut(f32), sl.attn_norm);
                if (sl.layer_kind == .linear_attention) {
                    const sg = &sl.gdn.?;
                    const dg = &dl.gdn.?;
                    downloadIfAllocated(try dg.in_proj_qkv.asSliceMut(f32), sg.in_proj_qkv);
                    downloadIfAllocated(try dg.in_proj_z.asSliceMut(f32), sg.in_proj_z);
                    downloadIfAllocated(try dg.in_proj_b.asSliceMut(f32), sg.in_proj_b);
                    downloadIfAllocated(try dg.in_proj_a.asSliceMut(f32), sg.in_proj_a);
                    downloadIfAllocated(try dg.conv1d_weight.asSliceMut(f32), sg.conv1d_weight);
                    downloadIfAllocated(try dg.a_log.asSliceMut(f32), sg.a_log);
                    downloadIfAllocated(try dg.dt_bias.asSliceMut(f32), sg.dt_bias);
                    downloadIfAllocated(try dg.norm_weight.asSliceMut(f32), sg.norm_weight);
                    downloadIfAllocated(try dg.out_proj.asSliceMut(f32), sg.out_proj);
                } else {
                    downloadIfAllocated(try dl.w_q.asSliceMut(f32), sl.w_q);
                    downloadIfAllocated(try dl.w_k.asSliceMut(f32), sl.w_k);
                    downloadIfAllocated(try dl.w_v.asSliceMut(f32), sl.w_v);
                    downloadIfAllocated(try dl.w_o.asSliceMut(f32), sl.w_o);
                    if (sl.q_bias) |v| downloadIfAllocated(try dl.q_bias.?.asSliceMut(f32), v);
                    if (sl.k_bias) |v| downloadIfAllocated(try dl.k_bias.?.asSliceMut(f32), v);
                    if (sl.v_bias) |v| downloadIfAllocated(try dl.v_bias.?.asSliceMut(f32), v);
                    if (sl.q_norm) |v| downloadIfAllocated(try dl.q_norm.?.asSliceMut(f32), v);
                    if (sl.k_norm) |v| downloadIfAllocated(try dl.k_norm.?.asSliceMut(f32), v);
                }
                downloadIfAllocated(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm);
                downloadIfAllocated(try dl.w_gate.asSliceMut(f32), sl.w_gate);
                downloadIfAllocated(try dl.w_up.asSliceMut(f32), sl.w_up);
                downloadIfAllocated(try dl.w_down.asSliceMut(f32), sl.w_down);
            }
            downloadIfAllocated(try dst_l.decoder.final_norm.asSliceMut(f32), src_l.decoder.final_norm);
        }
    }

    /// Downloads all gradient tensors into a full `PhotonWeights` container (for exact parity testing,
    /// including verifying that frozen layers have exact `0.0` gradients).
    pub fn downloadAllGrads(self: *const MetalParamArena, dst: *PhotonWeights) photon.Error!void {
        downloadGradOrZero(try dst.enc_embed.asSliceMut(f32), self.g.enc_embed);
        downloadGradOrZero(try dst.dec_embed.asSliceMut(f32), self.g.dec_embed);
        downloadGradOrZero(try dst.lm_head.asSliceMut(f32), self.g.lm_head);
        if (self.g.start_latent) |sl| {
            downloadGradOrZero(try dst.start_latent.?.asSliceMut(f32), sl);
        }
        downloadGradOrZero(try dst.indexer_w_q.asSliceMut(f32), self.g.indexer_w_q);
        downloadGradOrZero(try dst.indexer_w_k.asSliceMut(f32), self.g.indexer_w_k);
        downloadGradOrZero(try dst.indexer_w_head.asSliceMut(f32), self.g.indexer_w_head);
        for (self.g.levels, dst.levels) |*src_l, *dst_l| {
            switch (src_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |sc| {
                    const dc = &dst_l.chunker.rmsnorm_linear;
                    downloadGradOrZero(try dc.norm_weight.asSliceMut(f32), sc.norm_weight);
                    downloadGradOrZero(try dc.proj_weight.asSliceMut(f32), sc.proj_weight);
                    downloadGradOrZero(try dc.proj_bias.asSliceMut(f32), sc.proj_bias);
                },
                .pos_linear => |sc| {
                    const dc = &dst_l.chunker.pos_linear;
                    downloadGradOrZero(try dc.pos_emb.asSliceMut(f32), sc.pos_emb);
                    downloadGradOrZero(try dc.proj_weight.asSliceMut(f32), sc.proj_weight);
                    downloadGradOrZero(try dc.proj_bias.asSliceMut(f32), sc.proj_bias);
                },
                .linear => |sc| {
                    const dc = &dst_l.chunker.linear;
                    downloadGradOrZero(try dc.proj_weight.asSliceMut(f32), sc.proj_weight);
                    downloadGradOrZero(try dc.proj_bias.asSliceMut(f32), sc.proj_bias);
                },
            }
            for (src_l.encoder.layers, dst_l.encoder.layers) |sl, *dl| {
                downloadGradOrZero(try dl.attn_norm.asSliceMut(f32), sl.attn_norm);
                if (sl.layer_kind == .linear_attention) {
                    const sg = &sl.gdn.?;
                    const dg = &dl.gdn.?;
                    downloadGradOrZero(try dg.in_proj_qkv.asSliceMut(f32), sg.in_proj_qkv);
                    downloadGradOrZero(try dg.in_proj_z.asSliceMut(f32), sg.in_proj_z);
                    downloadGradOrZero(try dg.in_proj_b.asSliceMut(f32), sg.in_proj_b);
                    downloadGradOrZero(try dg.in_proj_a.asSliceMut(f32), sg.in_proj_a);
                    downloadGradOrZero(try dg.conv1d_weight.asSliceMut(f32), sg.conv1d_weight);
                    downloadGradOrZero(try dg.a_log.asSliceMut(f32), sg.a_log);
                    downloadGradOrZero(try dg.dt_bias.asSliceMut(f32), sg.dt_bias);
                    downloadGradOrZero(try dg.norm_weight.asSliceMut(f32), sg.norm_weight);
                    downloadGradOrZero(try dg.out_proj.asSliceMut(f32), sg.out_proj);
                } else {
                    downloadGradOrZero(try dl.w_q.asSliceMut(f32), sl.w_q);
                    downloadGradOrZero(try dl.w_k.asSliceMut(f32), sl.w_k);
                    downloadGradOrZero(try dl.w_v.asSliceMut(f32), sl.w_v);
                    downloadGradOrZero(try dl.w_o.asSliceMut(f32), sl.w_o);
                    if (sl.q_bias) |v| downloadGradOrZero(try dl.q_bias.?.asSliceMut(f32), v);
                    if (sl.k_bias) |v| downloadGradOrZero(try dl.k_bias.?.asSliceMut(f32), v);
                    if (sl.v_bias) |v| downloadGradOrZero(try dl.v_bias.?.asSliceMut(f32), v);
                    if (sl.q_norm) |v| downloadGradOrZero(try dl.q_norm.?.asSliceMut(f32), v);
                    if (sl.k_norm) |v| downloadGradOrZero(try dl.k_norm.?.asSliceMut(f32), v);
                }
                downloadGradOrZero(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm);
                downloadGradOrZero(try dl.w_gate.asSliceMut(f32), sl.w_gate);
                downloadGradOrZero(try dl.w_up.asSliceMut(f32), sl.w_up);
                downloadGradOrZero(try dl.w_down.asSliceMut(f32), sl.w_down);
            }
            downloadGradOrZero(try dst_l.encoder.final_norm.asSliceMut(f32), src_l.encoder.final_norm);
            downloadGradOrZero(try dst_l.converter.weight.asSliceMut(f32), src_l.converter.weight);
            downloadGradOrZero(try dst_l.converter.bias.asSliceMut(f32), src_l.converter.bias);
            for (src_l.decoder.layers, dst_l.decoder.layers) |sl, *dl| {
                downloadGradOrZero(try dl.attn_norm.asSliceMut(f32), sl.attn_norm);
                if (sl.layer_kind == .linear_attention) {
                    const sg = &sl.gdn.?;
                    const dg = &dl.gdn.?;
                    downloadGradOrZero(try dg.in_proj_qkv.asSliceMut(f32), sg.in_proj_qkv);
                    downloadGradOrZero(try dg.in_proj_z.asSliceMut(f32), sg.in_proj_z);
                    downloadGradOrZero(try dg.in_proj_b.asSliceMut(f32), sg.in_proj_b);
                    downloadGradOrZero(try dg.in_proj_a.asSliceMut(f32), sg.in_proj_a);
                    downloadGradOrZero(try dg.conv1d_weight.asSliceMut(f32), sg.conv1d_weight);
                    downloadGradOrZero(try dg.a_log.asSliceMut(f32), sg.a_log);
                    downloadGradOrZero(try dg.dt_bias.asSliceMut(f32), sg.dt_bias);
                    downloadGradOrZero(try dg.norm_weight.asSliceMut(f32), sg.norm_weight);
                    downloadGradOrZero(try dg.out_proj.asSliceMut(f32), sg.out_proj);
                } else {
                    downloadGradOrZero(try dl.w_q.asSliceMut(f32), sl.w_q);
                    downloadGradOrZero(try dl.w_k.asSliceMut(f32), sl.w_k);
                    downloadGradOrZero(try dl.w_v.asSliceMut(f32), sl.w_v);
                    downloadGradOrZero(try dl.w_o.asSliceMut(f32), sl.w_o);
                    if (sl.q_bias) |v| downloadGradOrZero(try dl.q_bias.?.asSliceMut(f32), v);
                    if (sl.k_bias) |v| downloadGradOrZero(try dl.k_bias.?.asSliceMut(f32), v);
                    if (sl.v_bias) |v| downloadGradOrZero(try dl.v_bias.?.asSliceMut(f32), v);
                    if (sl.q_norm) |v| downloadGradOrZero(try dl.q_norm.?.asSliceMut(f32), v);
                    if (sl.k_norm) |v| downloadGradOrZero(try dl.k_norm.?.asSliceMut(f32), v);
                }
                downloadGradOrZero(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm);
                downloadGradOrZero(try dl.w_gate.asSliceMut(f32), sl.w_gate);
                downloadGradOrZero(try dl.w_up.asSliceMut(f32), sl.w_up);
                downloadGradOrZero(try dl.w_down.asSliceMut(f32), sl.w_down);
            }
            downloadGradOrZero(try dst_l.decoder.final_norm.asSliceMut(f32), src_l.decoder.final_norm);
        }
    }
};

// ---------------------------------------------------------------------------
// GPU Differential-LR AdamW Optimizer (Allocates State ONLY for Trainable Mask)
// ---------------------------------------------------------------------------

pub const MetalDiffAdamW = struct {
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
        if (wl.layer_kind == .linear_attention) {
            const gl = &wl.gdn.?;
            SharedArena.sizeFloats(cursor, gl.in_proj_qkv.data.len);
            SharedArena.sizeFloats(cursor, gl.in_proj_z.data.len);
            SharedArena.sizeFloats(cursor, gl.in_proj_b.data.len);
            SharedArena.sizeFloats(cursor, gl.in_proj_a.data.len);
            SharedArena.sizeFloats(cursor, gl.conv1d_weight.data.len);
            SharedArena.sizeFloats(cursor, gl.a_log.data.len);
            SharedArena.sizeFloats(cursor, gl.dt_bias.data.len);
            SharedArena.sizeFloats(cursor, gl.norm_weight.data.len);
            SharedArena.sizeFloats(cursor, gl.out_proj.data.len);
        } else {
            SharedArena.sizeFloats(cursor, wl.w_q.data.len);
            SharedArena.sizeFloats(cursor, wl.w_k.data.len);
            SharedArena.sizeFloats(cursor, wl.w_v.data.len);
            SharedArena.sizeFloats(cursor, wl.w_o.data.len);
            if (wl.q_bias) |v| SharedArena.sizeFloats(cursor, v.data.len);
            if (wl.k_bias) |v| SharedArena.sizeFloats(cursor, v.data.len);
            if (wl.v_bias) |v| SharedArena.sizeFloats(cursor, v.data.len);
            if (wl.q_norm) |v| SharedArena.sizeFloats(cursor, v.data.len);
            if (wl.k_norm) |v| SharedArena.sizeFloats(cursor, v.data.len);
        }
        SharedArena.sizeFloats(cursor, wl.ffn_norm.data.len);
        SharedArena.sizeFloats(cursor, wl.w_gate.data.len);
        SharedArena.sizeFloats(cursor, wl.w_up.data.len);
        SharedArena.sizeFloats(cursor, wl.w_down.data.len);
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
    ) std.mem.Allocator.Error!void {
        try appendEntry(allocator, list, m_arena, v_arena, wl.attn_norm, gl.attn_norm, null, false, lr_scale);
        if (wl.layer_kind == .linear_attention) {
            const wg = &wl.gdn.?;
            const gg = &gl.gdn.?;
            const bg: ?*const MetalGdnLayerBf16Views = if (bl) |b| &b.gdn.? else null;
            try appendEntry(allocator, list, m_arena, v_arena, wg.in_proj_qkv, gg.in_proj_qkv, if (bg) |b| b.in_proj_qkv else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.in_proj_z, gg.in_proj_z, if (bg) |b| b.in_proj_z else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.in_proj_b, gg.in_proj_b, if (bg) |b| b.in_proj_b else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.in_proj_a, gg.in_proj_a, if (bg) |b| b.in_proj_a else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.conv1d_weight, gg.conv1d_weight, null, false, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.a_log, gg.a_log, null, false, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.dt_bias, gg.dt_bias, null, false, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.norm_weight, gg.norm_weight, null, false, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wg.out_proj, gg.out_proj, if (bg) |b| b.out_proj else null, true, lr_scale);
        } else {
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_q, gl.w_q, if (bl) |b| b.w_q else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_k, gl.w_k, if (bl) |b| b.w_k else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_v, gl.w_v, if (bl) |b| b.w_v else null, true, lr_scale);
            try appendEntry(allocator, list, m_arena, v_arena, wl.w_o, gl.w_o, if (bl) |b| b.w_o else null, true, lr_scale);
            if (wl.q_bias) |v| try appendEntry(allocator, list, m_arena, v_arena, v, gl.q_bias.?, null, false, lr_scale);
            if (wl.k_bias) |v| try appendEntry(allocator, list, m_arena, v_arena, v, gl.k_bias.?, null, false, lr_scale);
            if (wl.v_bias) |v| try appendEntry(allocator, list, m_arena, v_arena, v, gl.v_bias.?, null, false, lr_scale);
            if (wl.q_norm) |v| try appendEntry(allocator, list, m_arena, v_arena, v, gl.q_norm.?, null, false, lr_scale);
            if (wl.k_norm) |v| try appendEntry(allocator, list, m_arena, v_arena, v, gl.k_norm.?, null, false, lr_scale);
        }
        try appendEntry(allocator, list, m_arena, v_arena, wl.ffn_norm, gl.ffn_norm, null, false, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_gate, gl.w_gate, if (bl) |b| b.w_gate else null, true, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_up, gl.w_up, if (bl) |b| b.w_up else null, true, lr_scale);
        try appendEntry(allocator, list, m_arena, v_arena, wl.w_down, gl.w_down, if (bl) |b| b.w_down else null, true, lr_scale);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        profiler: ?*Profiler,
        params: *const MetalParamArena,
        mask: *const TrainableMask,
        backbone_lr_scale: f32,
        vocab_lr_scale: f32,
        indexer_lr_scale: f32,
        config: training.AdamWConfig,
    ) Error!MetalDiffAdamW {
        var state_bytes: usize = 0;
        if (mask.enc_embed) SharedArena.sizeFloats(&state_bytes, params.w.enc_embed.data.len);
        if (mask.dec_embed) SharedArena.sizeFloats(&state_bytes, params.w.dec_embed.data.len);
        if (mask.lm_head) SharedArena.sizeFloats(&state_bytes, params.w.lm_head.data.len);
        if (mask.start_latent) {
            if (params.w.start_latent) |sl| SharedArena.sizeFloats(&state_bytes, sl.data.len);
        }
        if (mask.lightning_indexer) {
            SharedArena.sizeFloats(&state_bytes, params.w.indexer_w_q.data.len);
            SharedArena.sizeFloats(&state_bytes, params.w.indexer_w_k.data.len);
            SharedArena.sizeFloats(&state_bytes, params.w.indexer_w_head.data.len);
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
        if (mask.lightning_indexer) {
            try appendEntry(allocator, &list, &m_arena, &v_arena, params.w.indexer_w_q, params.g.indexer_w_q, null, true, indexer_lr_scale);
            try appendEntry(allocator, &list, &m_arena, &v_arena, params.w.indexer_w_k, params.g.indexer_w_k, null, true, indexer_lr_scale);
            try appendEntry(allocator, &list, &m_arena, &v_arena, params.w.indexer_w_head, params.g.indexer_w_head, null, false, indexer_lr_scale);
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
                    try appendLayer(allocator, &list, &m_arena, &v_arena, w_lay, g_lay, b_lay, backbone_lr_scale);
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
                    try appendLayer(allocator, &list, &m_arena, &v_arena, w_lay, g_lay, b_lay, backbone_lr_scale);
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

    pub fn deinit(self: *MetalDiffAdamW) void {
        self.allocator.free(self.entries);
        self.partial_arena.deinit();
        self.v_arena.deinit();
        self.m_arena.deinit();
    }

    pub fn step(self: *MetalDiffAdamW, zero_grads_after: bool) Error!struct { lr: f32, grad_norm: f64 } {
        self.step_count += 1;

        // 1. GPU gradient L2 norm partial reduction across all trainable tensors in 1 concurrent CB.
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            var off: usize = 0;
            for (self.entries) |e| {
                const n_tgs: usize = @max(1, @min(divCeil(e.param.data.len, 256), MAX_GRAD_NORM_TGS_PER_TENSOR));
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

const MAX_GDN_BWD_SEQS: usize = 16;

const BatchedGdnLayerCache = struct {
    qkv_raw: SharedView, // [total_rows, conv_dim]
    conv_pre: SharedView, // [total_rows, conv_dim]
    qkv_silu: SharedView, // [total_rows, conv_dim]
    z_buf: SharedView, // [total_rows, val_dim]
    a_buf: SharedView, // [total_rows, hv]
    b_buf: SharedView, // [total_rows, hv]
    g_buf: SharedView, // [total_rows, hv]
    beta_buf: SharedView, // [total_rows, hv]
    o_buf: SharedView, // [total_rows, val_dim]
    gdn_inv_rms: SharedView, // [total_rows * hv]
    gdn_normed: SharedView, // [total_rows, val_dim]
    s_ckpt: SharedView, // [ckpt_elems] (or 1-float sentinel)
};

const GdnBwdScratch = struct {
    d_gdn_normed: SharedView, // [max_rows, val_dim]
    d_o: SharedView, // [max_rows, val_dim]
    d_z: SharedView, // [max_rows, val_dim]
    d_qkv_silu: SharedView, // [max_rows, conv_dim]
    d_qkv_raw: SharedView, // [max_rows, conv_dim]
    d_g: SharedView, // [max_rows, hv]
    d_beta: SharedView, // [max_rows, hv]
    d_a: SharedView, // [max_rows, hv]
    d_b: SharedView, // [max_rows, hv]
    state_scratch: SharedView, // [MAX_GDN_BWD_SEQS * hv * 8 * dk * dv]
    zero_s_ckpt: SharedView, // [MAX_GDN_BWD_SEQS * hv * dk * dv] (always zeroed)
    dq_hat_scratch: SharedView, // [max_rows * hv * dk]
    dk_hat_scratch: SharedView, // [max_rows * hv * dk]
};

const BatchedLayerCache = struct {
    layer_kind: photon.weights.LayerKind = .full_attention,
    h_in: SharedView,
    attn_inv_rms: SharedView,
    attn_normed: SharedView,
    q_rot: SharedView,
    k_rot: SharedView,
    v_buf: SharedView,
    q_pre_norm: ?SharedView = null,
    q_inv_rms: ?SharedView = null,
    k_pre_norm: ?SharedView = null,
    k_inv_rms: ?SharedView = null,
    attn_gate: ?SharedView = null,
    ctx_raw: ?SharedView = null,
    attn_probs: SharedView,
    ctx_buf: SharedView,
    gdn: ?BatchedGdnLayerCache = null,
    h_mid: SharedView,
    ffn_inv_rms: SharedView,
    ffn_normed: SharedView,
    gate: SharedView,
    up: SharedView,
    ffn_hidden: SharedView,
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
    block_stride: usize,
    rope_base: usize,
};

const SwaRecallMeta = struct {
    meta_stride: usize,
    num_metas: usize,
    max_k: usize,
    max_elig_blocks: usize,
    recall_k: []const SharedView,
    recall_v: []const SharedView,
    meta_sel_counts: SharedU32View,
    meta_sel_blocks: SharedU32View,
};

const RecallMaterializeState = struct {
    meta_stride: usize,
    max_elig_blocks: usize,
    compact_k: []SharedView,
    compact_v: []SharedView,
    blk0_cache: ?BatchedStackCache = null,
    halo_cache: ?BatchedStackCache = null,
};

const BatchedStackCache = struct {
    num_seqs: usize,
    seq_len: usize,
    pos_offset: usize,
    swa_shape: ?SwaAttnShape = null,
    recall_rope_shape: ?RecallRopeShape = null,
    checkpointed: bool = false,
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

const BatchedLevelCache = struct {
    agg_summaries: SharedView,
    enc_states: SharedView,
    chunker_cache: BatchedChunkerCache,
    enc_stack_cache: ?BatchedStackCache,
    conv_prefixes: SharedView,
    dec_reconstructions: SharedView,
    dec_full_cache: ?BatchedStackCache,
    dec_tail_cache: ?BatchedStackCache,
    dec_full_in: ?SharedView,
    dec_full_out: ?SharedView,
    dec_tail_in: ?SharedView,
    dec_tail_out: ?SharedView,
};

fn gdnCkptElemsForStack(
    cfg: StackConfig,
    num_seqs: usize,
    seq_len: usize,
    swa_shape: ?SwaAttnShape,
) usize {
    if (!cfg.has_gdn_layers) return 0;
    const cs = TrainKernelLib.gdn_default_chunk_size;
    const hv = cfg.linear_num_value_heads;
    const dk = cfg.linear_key_head_dim;
    const dv = cfg.linear_value_head_dim;
    if (swa_shape) |sw| {
        const pref = if (sw.prefix_len > cs)
            num_seqs * TrainKernelLib.gdnRecurrenceCkptElems(sw.num_chunks, sw.prefix_len, hv, dk, dv, cs)
        else
            0;
        const tok = if (sw.num_tokens > cs)
            num_seqs * TrainKernelLib.gdnRecurrenceCkptElems(1, sw.num_tokens, hv, dk, dv, cs)
        else
            0;
        return pref + tok;
    }
    if (seq_len <= cs) return 0;
    return TrainKernelLib.gdnRecurrenceCkptElems(num_seqs, seq_len, hv, dk, dv, cs);
}

fn sizeSingleLayerCache(
    cursor: *usize,
    cfg: StackConfig,
    num_seqs: usize,
    seq_len: usize,
    swa_shape: ?SwaAttnShape,
    save_probs: bool,
    is_gdn: bool,
) void {
    const total_rows = num_seqs * seq_len;
    if (total_rows == 0) return;
    const d = cfg.d_model;

    SharedArena.sizeFloats(cursor, total_rows * d); // h_in
    SharedArena.sizeFloats(cursor, total_rows); // attn_inv_rms
    SharedArena.sizeFloats(cursor, total_rows * d); // attn_normed
    if (is_gdn) {
        const conv_dim = cfg.gdnConvDim();
        const val_dim = cfg.gdnValueDim();
        const hv = cfg.linear_num_value_heads;
        const ckpt_elems = if (save_probs) gdnCkptElemsForStack(cfg, num_seqs, seq_len, swa_shape) else 0;
        SharedArena.sizeFloats(cursor, total_rows * conv_dim); // qkv_raw
        SharedArena.sizeFloats(cursor, total_rows * conv_dim); // conv_pre
        SharedArena.sizeFloats(cursor, total_rows * conv_dim); // qkv_silu
        SharedArena.sizeFloats(cursor, total_rows * val_dim); // z_buf
        SharedArena.sizeFloats(cursor, total_rows * hv); // a_buf
        SharedArena.sizeFloats(cursor, total_rows * hv); // b_buf
        SharedArena.sizeFloats(cursor, total_rows * hv); // g_buf
        SharedArena.sizeFloats(cursor, total_rows * hv); // beta_buf
        SharedArena.sizeFloats(cursor, total_rows * val_dim); // o_buf
        SharedArena.sizeFloats(cursor, total_rows * hv); // gdn_inv_rms
        SharedArena.sizeFloats(cursor, total_rows * val_dim); // gdn_normed
        SharedArena.sizeFloats(cursor, @max(ckpt_elems, 1)); // s_ckpt
    } else {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const probs_per_head = if (swa_shape) |sw| sw.probsPerHead() else seq_len * (seq_len + 1) / 2;
        SharedArena.sizeFloats(cursor, total_rows * q_dim); // q_rot
        SharedArena.sizeFloats(cursor, total_rows * kv_dim); // k_rot
        SharedArena.sizeFloats(cursor, total_rows * kv_dim); // v_buf
        if (cfg.has_qk_norm) {
            SharedArena.sizeFloats(cursor, total_rows * q_dim); // q_pre_norm
            SharedArena.sizeFloats(cursor, total_rows * cfg.n_heads); // q_inv_rms
            SharedArena.sizeFloats(cursor, total_rows * kv_dim); // k_pre_norm
            SharedArena.sizeFloats(cursor, total_rows * cfg.n_kv_heads); // k_inv_rms
        }
        if (cfg.has_attn_output_gate) {
            SharedArena.sizeFloats(cursor, total_rows * q_dim); // attn_gate
            SharedArena.sizeFloats(cursor, total_rows * q_dim); // ctx_raw
        }
        SharedArena.sizeFloats(cursor, if (save_probs) num_seqs * cfg.n_heads * probs_per_head else 1); // attn_probs
        SharedArena.sizeFloats(cursor, total_rows * q_dim); // ctx_buf
    }
    SharedArena.sizeFloats(cursor, total_rows * d); // h_mid
    SharedArena.sizeFloats(cursor, total_rows); // ffn_inv_rms
    SharedArena.sizeFloats(cursor, total_rows * d); // ffn_normed
    SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // gate
    SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // up
    SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // ffn_hidden
}

fn sizeStackCache(cursor: *usize, cfg: StackConfig, num_seqs: usize, seq_len: usize) void {
    return sizeStackCacheWithSwa(cursor, cfg, num_seqs, seq_len, null, false, true);
}

fn sizeStackCacheEx(cursor: *usize, cfg: StackConfig, num_seqs: usize, seq_len: usize, checkpointed: bool, save_layer_h_in: bool) void {
    return sizeStackCacheWithSwa(cursor, cfg, num_seqs, seq_len, null, checkpointed, save_layer_h_in);
}

fn sizeStackCacheWithSwa(
    cursor: *usize,
    cfg: StackConfig,
    num_seqs: usize,
    seq_len: usize,
    swa_shape: ?SwaAttnShape,
    checkpointed: bool,
    save_layer_h_in: bool,
) void {
    const total_rows = num_seqs * seq_len;
    if (total_rows == 0) return;
    const d = cfg.d_model;

    if (checkpointed) {
        if (save_layer_h_in) {
            for (0..cfg.n_layers) |_| {
                SharedArena.sizeFloats(cursor, total_rows * d); // h_in
            }
        } else {
            SharedArena.sizeFloats(cursor, 1); // dummy h_in
        }
    } else {
        for (0..cfg.n_layers) |li| {
            sizeSingleLayerCache(cursor, cfg, num_seqs, seq_len, swa_shape, save_layer_h_in, cfg.layerIsGdn(li));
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

pub const NeedleSupervisionSpan = struct {
    answer_meta_start: usize = 0,
    answer_meta_end: usize = 0,
    needle_block_start: usize = 0,
    needle_block_end: usize = 0,
    answer_tok_start: usize = 0,
    answer_tok_end: usize = 0,
};

pub const NeedleSupervisionTarget = struct {
    answer_meta_start: usize,
    answer_meta_end: usize,
    needle_block_start: usize,
    needle_block_end: usize,
    answer_tok_start: usize = 0,
    answer_tok_end: usize = 0,
    has_second_span: bool = false,
    second_span: NeedleSupervisionSpan = .{},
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
    /// Optional per-token CE/KL loss multiplier on verbatim needle answer spans (`1.0` = unweighted).
    needle_answer_weight: f32 = 1.0,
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
    /// Maximum token rows per LM-head + CE/KL vocabulary chunk (`0` = unchunked).
    /// Bounds peak logit / d_logits UMA memory to `O(logit_chunk_rows * vocab_size)` even at `T=4096, V=152K`.
    logit_chunk_rows: usize = DEFAULT_LOGIT_CHUNK_ROWS,
    /// When true, materializes the full `[B*T, V]` `last_logits_view` (used by `evalNeedleRecall`).
    retain_full_logits: bool = false,
    /// Optional per-window mean NLL output slice (`[batch_size]`, populated on `do_backward == false` evals).
    out_per_window_nll: ?[]f64 = null,
    /// Optional final `dec[0]` pre-`lm_head` hidden states (`[batch_size * (seq_len - 1) * d_0_dec]`) for streamed KL eval.
    out_dec0_hidden: ?[]f32 = null,
    /// When true, stores only per-layer inputs `h_in` in `act_arena` and recomputes each layer's
    /// forward intermediates on the fly in backward (`~15x` lower activation UMA, bit-exact gradients).
    grad_checkpoint: bool = false,
    /// When true, computes sparse-recall `compact_k/v` under no-grad (zero `blk0`/`halo` cache,
    /// skips redundant second backward pass through the `dec[1]` halo materializer; Lightning Indexer
    /// supervision and main `dec[1]` attention query gradients remain active).
    detach_recall_kv: bool = false,
};

pub const DEFAULT_LOGIT_CHUNK_ROWS: usize = 256;

const EmaLowerLevelViews = struct {
    chunker: MetalChunkerViews,
    encoder: MetalStackViews,
    chunker_proj_bf16: ?SharedU16View = null,
    encoder_bf16: ?MetalStackBf16Views = null,
    chunker_proj_has_f32: bool = false,
    enc_layer_has_f32: []bool = &.{},
};

const EmaLowerEncoder = struct {
    allocator: std.mem.Allocator,
    weight_arena: SharedArena,
    bf16_arena: SharedArena,
    enc_embed: SharedView,
    levels: []EmaLowerLevelViews,
    has_bf16: bool,

    fn chunkerHasFullF32(src_chunker: MetalChunkerViews, full_len: usize) bool {
        return switch (src_chunker) {
            .concat => false,
            .rmsnorm_linear => |sc| sc.proj_weight.data.len == full_len,
            .pos_linear => |sc| sc.proj_weight.data.len == full_len,
            .linear => |sc| sc.proj_weight.data.len == full_len,
        };
    }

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
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const hv = cfg.linear_num_value_heads;
        const dv = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;

        var f32_bytes: usize = 0;
        SharedArena.sizeFloats(&f32_bytes, 1); // sentinel for omitted frozen 2D weights
        SharedArena.sizeFloats(&f32_bytes, cfg.vocab_size * cfg.d_0_enc);
        for (0..lower_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const src_l = &params.w.levels[lvl];
            const ch_has_f32 = chunkerHasFullF32(src_l.chunker, d * flat_in);
            switch (cfg.chunkerTypeAt(lvl)) {
                .concat => {},
                .rmsnorm_linear => {
                    SharedArena.sizeFloats(&f32_bytes, flat_in);
                    if (ch_has_f32) SharedArena.sizeFloats(&f32_bytes, d * flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d);
                },
                .pos_linear => {
                    SharedArena.sizeFloats(&f32_bytes, flat_in);
                    if (ch_has_f32) SharedArena.sizeFloats(&f32_bytes, d * flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d);
                },
                .linear => {
                    if (ch_has_f32) SharedArena.sizeFloats(&f32_bytes, d * flat_in);
                    SharedArena.sizeFloats(&f32_bytes, d);
                },
            }
            for (src_l.encoder.layers) |sl| {
                const lay_has_f32 = (sl.w_gate.data.len == cfg.d_ff * d);
                SharedArena.sizeFloats(&f32_bytes, d);
                if (sl.layer_kind == .linear_attention) {
                    if (lay_has_f32) {
                        SharedArena.sizeFloats(&f32_bytes, conv_dim * d);
                        SharedArena.sizeFloats(&f32_bytes, val_dim * d);
                        SharedArena.sizeFloats(&f32_bytes, hv * d);
                        SharedArena.sizeFloats(&f32_bytes, hv * d);
                        SharedArena.sizeFloats(&f32_bytes, d * val_dim);
                    }
                    SharedArena.sizeFloats(&f32_bytes, conv_dim * ck);
                    SharedArena.sizeFloats(&f32_bytes, hv);
                    SharedArena.sizeFloats(&f32_bytes, hv);
                    SharedArena.sizeFloats(&f32_bytes, dv);
                } else {
                    if (lay_has_f32) {
                        SharedArena.sizeFloats(&f32_bytes, q_proj_out * d);
                        SharedArena.sizeFloats(&f32_bytes, kv_dim * d);
                        SharedArena.sizeFloats(&f32_bytes, kv_dim * d);
                        SharedArena.sizeFloats(&f32_bytes, d * q_dim);
                    }
                    if (cfg.has_qkv_bias) {
                        SharedArena.sizeFloats(&f32_bytes, q_proj_out);
                        SharedArena.sizeFloats(&f32_bytes, kv_dim);
                        SharedArena.sizeFloats(&f32_bytes, kv_dim);
                    }
                    if (cfg.has_qk_norm) {
                        SharedArena.sizeFloats(&f32_bytes, cfg.head_dim);
                        SharedArena.sizeFloats(&f32_bytes, cfg.head_dim);
                    }
                }
                SharedArena.sizeFloats(&f32_bytes, d);
                if (lay_has_f32) {
                    SharedArena.sizeFloats(&f32_bytes, cfg.d_ff * d);
                    SharedArena.sizeFloats(&f32_bytes, cfg.d_ff * d);
                    SharedArena.sizeFloats(&f32_bytes, d * cfg.d_ff);
                }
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
            SharedArena.sizeU16s(&bf16_bytes, 1); // sentinel
            for (0..lower_levels) |lvl| {
                const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
                if (cfg.chunkerTypeAt(lvl) != .concat) {
                    SharedArena.sizeU16s(&bf16_bytes, d * flat_in);
                }
                for (0..cfg.encLayersAt(lvl)) |li| {
                    if (cfg.encLayerIsGdn(lvl, li)) {
                        SharedArena.sizeU16s(&bf16_bytes, conv_dim * d);
                        SharedArena.sizeU16s(&bf16_bytes, val_dim * d);
                        SharedArena.sizeU16s(&bf16_bytes, hv * d);
                        SharedArena.sizeU16s(&bf16_bytes, hv * d);
                        SharedArena.sizeU16s(&bf16_bytes, d * val_dim);
                    } else {
                        SharedArena.sizeU16s(&bf16_bytes, q_proj_out * d);
                        SharedArena.sizeU16s(&bf16_bytes, kv_dim * d);
                        SharedArena.sizeU16s(&bf16_bytes, kv_dim * d);
                        SharedArena.sizeU16s(&bf16_bytes, d * q_dim);
                    }
                    SharedArena.sizeU16s(&bf16_bytes, cfg.d_ff * d);
                    SharedArena.sizeU16s(&bf16_bytes, cfg.d_ff * d);
                    SharedArena.sizeU16s(&bf16_bytes, d * cfg.d_ff);
                }
            }
            try bf16_arena.ensureCapacity(device, bf16_bytes + 4096);
        }

        const sentinel = weight_arena.allocFloats(1);
        sentinel.data[0] = 0.0;
        const bf16_sentinel: SharedU16View = if (enable_bf16 and lower_levels > 0) bf16_arena.allocU16s(1) else undefined;

        const enc_embed = weight_arena.allocFloats(cfg.vocab_size * cfg.d_0_enc);
        @memcpy(enc_embed.data, params.w.enc_embed.data);

        const levels = try allocator.alloc(EmaLowerLevelViews, lower_levels);
        var init_lvls: usize = 0;
        errdefer {
            for (levels[0..init_lvls]) |*lv| {
                allocator.free(lv.encoder.layers);
                allocator.free(lv.enc_layer_has_f32);
                if (lv.encoder_bf16) |eb| allocator.free(eb.layers);
            }
            allocator.free(levels);
        }

        for (0..lower_levels) |lvl| {
            const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
            const src_l = &params.w.levels[lvl];
            const ch_has_f32 = chunkerHasFullF32(src_l.chunker, d * flat_in);
            const chunker: MetalChunkerViews = switch (cfg.chunkerTypeAt(lvl)) {
                .concat => .concat,
                .rmsnorm_linear => blk: {
                    const dst = MetalChunkerViews{ .rmsnorm_linear = .{
                        .norm_weight = weight_arena.allocFloats(flat_in),
                        .proj_weight = if (ch_has_f32) weight_arena.allocFloats(d * flat_in) else sentinel,
                        .proj_bias = weight_arena.allocFloats(d),
                    } };
                    @memcpy(dst.rmsnorm_linear.norm_weight.data, src_l.chunker.rmsnorm_linear.norm_weight.data);
                    if (ch_has_f32) @memcpy(dst.rmsnorm_linear.proj_weight.data, src_l.chunker.rmsnorm_linear.proj_weight.data);
                    @memcpy(dst.rmsnorm_linear.proj_bias.data, src_l.chunker.rmsnorm_linear.proj_bias.data);
                    break :blk dst;
                },
                .pos_linear => blk: {
                    const dst = MetalChunkerViews{ .pos_linear = .{
                        .pos_emb = weight_arena.allocFloats(flat_in),
                        .proj_weight = if (ch_has_f32) weight_arena.allocFloats(d * flat_in) else sentinel,
                        .proj_bias = weight_arena.allocFloats(d),
                    } };
                    @memcpy(dst.pos_linear.pos_emb.data, src_l.chunker.pos_linear.pos_emb.data);
                    if (ch_has_f32) @memcpy(dst.pos_linear.proj_weight.data, src_l.chunker.pos_linear.proj_weight.data);
                    @memcpy(dst.pos_linear.proj_bias.data, src_l.chunker.pos_linear.proj_bias.data);
                    break :blk dst;
                },
                .linear => blk: {
                    const dst = MetalChunkerViews{ .linear = .{
                        .proj_weight = if (ch_has_f32) weight_arena.allocFloats(d * flat_in) else sentinel,
                        .proj_bias = weight_arena.allocFloats(d),
                    } };
                    if (ch_has_f32) @memcpy(dst.linear.proj_weight.data, src_l.chunker.linear.proj_weight.data);
                    @memcpy(dst.linear.proj_bias.data, src_l.chunker.linear.proj_bias.data);
                    break :blk dst;
                },
            };

            const enc_layers = try allocator.alloc(MetalLayerViews, cfg.encLayersAt(lvl));
            errdefer allocator.free(enc_layers);
            const enc_layer_has_f32 = try allocator.alloc(bool, cfg.encLayersAt(lvl));
            errdefer allocator.free(enc_layer_has_f32);

            for (enc_layers, src_l.encoder.layers, 0..) |*dl, sl, li| {
                const lay_has_f32 = (sl.w_gate.data.len == cfg.d_ff * d);
                enc_layer_has_f32[li] = lay_has_f32;
                if (sl.layer_kind == .linear_attention) {
                    const sg = &sl.gdn.?;
                    dl.* = .{
                        .layer_kind = .linear_attention,
                        .attn_norm = weight_arena.allocFloats(d),
                        .w_q = sentinel,
                        .w_k = sentinel,
                        .w_v = sentinel,
                        .w_o = sentinel,
                        .gdn = .{
                            .in_proj_qkv = if (lay_has_f32) weight_arena.allocFloats(conv_dim * d) else sentinel,
                            .in_proj_z = if (lay_has_f32) weight_arena.allocFloats(val_dim * d) else sentinel,
                            .in_proj_b = if (lay_has_f32) weight_arena.allocFloats(hv * d) else sentinel,
                            .in_proj_a = if (lay_has_f32) weight_arena.allocFloats(hv * d) else sentinel,
                            .conv1d_weight = weight_arena.allocFloats(conv_dim * ck),
                            .a_log = weight_arena.allocFloats(hv),
                            .dt_bias = weight_arena.allocFloats(hv),
                            .norm_weight = weight_arena.allocFloats(dv),
                            .out_proj = if (lay_has_f32) weight_arena.allocFloats(d * val_dim) else sentinel,
                        },
                        .ffn_norm = weight_arena.allocFloats(d),
                        .w_gate = if (lay_has_f32) weight_arena.allocFloats(cfg.d_ff * d) else sentinel,
                        .w_up = if (lay_has_f32) weight_arena.allocFloats(cfg.d_ff * d) else sentinel,
                        .w_down = if (lay_has_f32) weight_arena.allocFloats(d * cfg.d_ff) else sentinel,
                    };
                    @memcpy(dl.attn_norm.data, sl.attn_norm.data);
                    const dg = &dl.gdn.?;
                    if (lay_has_f32) {
                        @memcpy(dg.in_proj_qkv.data, sg.in_proj_qkv.data);
                        @memcpy(dg.in_proj_z.data, sg.in_proj_z.data);
                        @memcpy(dg.in_proj_b.data, sg.in_proj_b.data);
                        @memcpy(dg.in_proj_a.data, sg.in_proj_a.data);
                        @memcpy(dg.out_proj.data, sg.out_proj.data);
                    }
                    @memcpy(dg.conv1d_weight.data, sg.conv1d_weight.data);
                    @memcpy(dg.a_log.data, sg.a_log.data);
                    @memcpy(dg.dt_bias.data, sg.dt_bias.data);
                    @memcpy(dg.norm_weight.data, sg.norm_weight.data);
                } else {
                    dl.* = .{
                        .layer_kind = .full_attention,
                        .attn_norm = weight_arena.allocFloats(d),
                        .w_q = if (lay_has_f32) weight_arena.allocFloats(q_proj_out * d) else sentinel,
                        .w_k = if (lay_has_f32) weight_arena.allocFloats(kv_dim * d) else sentinel,
                        .w_v = if (lay_has_f32) weight_arena.allocFloats(kv_dim * d) else sentinel,
                        .w_o = if (lay_has_f32) weight_arena.allocFloats(d * q_dim) else sentinel,
                        .q_bias = if (cfg.has_qkv_bias) weight_arena.allocFloats(q_proj_out) else null,
                        .k_bias = if (cfg.has_qkv_bias) weight_arena.allocFloats(kv_dim) else null,
                        .v_bias = if (cfg.has_qkv_bias) weight_arena.allocFloats(kv_dim) else null,
                        .q_norm = if (cfg.has_qk_norm) weight_arena.allocFloats(cfg.head_dim) else null,
                        .k_norm = if (cfg.has_qk_norm) weight_arena.allocFloats(cfg.head_dim) else null,
                        .gdn = null,
                        .ffn_norm = weight_arena.allocFloats(d),
                        .w_gate = if (lay_has_f32) weight_arena.allocFloats(cfg.d_ff * d) else sentinel,
                        .w_up = if (lay_has_f32) weight_arena.allocFloats(cfg.d_ff * d) else sentinel,
                        .w_down = if (lay_has_f32) weight_arena.allocFloats(d * cfg.d_ff) else sentinel,
                    };
                    @memcpy(dl.attn_norm.data, sl.attn_norm.data);
                    if (lay_has_f32) {
                        @memcpy(dl.w_q.data, sl.w_q.data);
                        @memcpy(dl.w_k.data, sl.w_k.data);
                        @memcpy(dl.w_v.data, sl.w_v.data);
                        @memcpy(dl.w_o.data, sl.w_o.data);
                    }
                    if (dl.q_bias) |v| @memcpy(v.data, sl.q_bias.?.data);
                    if (dl.k_bias) |v| @memcpy(v.data, sl.k_bias.?.data);
                    if (dl.v_bias) |v| @memcpy(v.data, sl.v_bias.?.data);
                    if (dl.q_norm) |v| @memcpy(v.data, sl.q_norm.?.data);
                    if (dl.k_norm) |v| @memcpy(v.data, sl.k_norm.?.data);
                }
                @memcpy(dl.ffn_norm.data, sl.ffn_norm.data);
                if (lay_has_f32) {
                    @memcpy(dl.w_gate.data, sl.w_gate.data);
                    @memcpy(dl.w_up.data, sl.w_up.data);
                    @memcpy(dl.w_down.data, sl.w_down.data);
                }
            }
            const enc_final = weight_arena.allocFloats(d);
            @memcpy(enc_final.data, src_l.encoder.final_norm.data);

            var c_bf16: ?SharedU16View = null;
            var e_bf16: ?MetalStackBf16Views = null;
            if (enable_bf16) {
                const src_bl = if (params.w_bf16) |*wb| &wb.levels[lvl] else null;
                if (cfg.chunkerTypeAt(lvl) != .concat) {
                    const cb = bf16_arena.allocU16s(d * flat_in);
                    if (!ch_has_f32) {
                        @memcpy(cb.data, src_bl.?.chunker_proj_weight.?.data);
                    }
                    c_bf16 = cb;
                }
                const bl = try allocator.alloc(MetalLayerBf16Views, cfg.encLayersAt(lvl));
                for (bl, 0..) |*b, li| {
                    b.* = MetalParamArena.allocBf16LayerViews(cfg, &bf16_arena, bf16_sentinel, cfg.encLayerIsGdn(lvl, li));
                    if (!enc_layer_has_f32[li]) {
                        const sb = &src_bl.?.encoder.layers[li];
                        if (b.layer_kind == .linear_attention) {
                            const db = &b.gdn.?;
                            const sbg = &sb.gdn.?;
                            @memcpy(db.in_proj_qkv.data, sbg.in_proj_qkv.data);
                            @memcpy(db.in_proj_z.data, sbg.in_proj_z.data);
                            @memcpy(db.in_proj_b.data, sbg.in_proj_b.data);
                            @memcpy(db.in_proj_a.data, sbg.in_proj_a.data);
                            @memcpy(db.out_proj.data, sbg.out_proj.data);
                        } else {
                            @memcpy(b.w_q.data, sb.w_q.data);
                            @memcpy(b.w_k.data, sb.w_k.data);
                            @memcpy(b.w_v.data, sb.w_v.data);
                            @memcpy(b.w_o.data, sb.w_o.data);
                        }
                        @memcpy(b.w_gate.data, sb.w_gate.data);
                        @memcpy(b.w_up.data, sb.w_up.data);
                        @memcpy(b.w_down.data, sb.w_down.data);
                    }
                }
                e_bf16 = .{ .layers = bl };
            }

            levels[lvl] = .{
                .chunker = chunker,
                .encoder = .{ .layers = enc_layers, .final_norm = enc_final },
                .chunker_proj_bf16 = c_bf16,
                .encoder_bf16 = e_bf16,
                .chunker_proj_has_f32 = ch_has_f32,
                .enc_layer_has_f32 = enc_layer_has_f32,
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
            self.allocator.free(lv.enc_layer_has_f32);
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
        var any_cast = false;
        for (self.levels) |*lv| {
            if (lv.chunker_proj_bf16 != null and lv.chunker_proj_has_f32) {
                any_cast = true;
                break;
            }
            if (lv.encoder_bf16 != null) {
                for (lv.enc_layer_has_f32) |has_f32| {
                    if (has_f32) {
                        any_cast = true;
                        break;
                    }
                }
                if (any_cast) break;
            }
        }
        if (!any_cast) return;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        for (self.levels) |*lv| {
            if (lv.chunker_proj_bf16) |cb| {
                if (lv.chunker_proj_has_f32) {
                    const w_slice = switch (lv.chunker) {
                        .concat => unreachable,
                        .rmsnorm_linear => |c| c.proj_weight,
                        .pos_linear => |c| c.proj_weight,
                        .linear => |c| c.proj_weight,
                    };
                    try train_kernels.encodeCastF32ToBf16(&enc, w_slice.slice, cb.slice, w_slice.data.len);
                }
            }
            if (lv.encoder_bf16) |eb| {
                for (lv.encoder.layers, eb.layers, lv.enc_layer_has_f32) |lay, blay, has_f32| {
                    if (!has_f32) continue;
                    if (lay.layer_kind == .linear_attention) {
                        const lg = &lay.gdn.?;
                        const bg = &blay.gdn.?;
                        try train_kernels.encodeCastF32ToBf16(&enc, lg.in_proj_qkv.slice, bg.in_proj_qkv.slice, lg.in_proj_qkv.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lg.in_proj_z.slice, bg.in_proj_z.slice, lg.in_proj_z.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lg.in_proj_b.slice, bg.in_proj_b.slice, lg.in_proj_b.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lg.in_proj_a.slice, bg.in_proj_a.slice, lg.in_proj_a.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lg.out_proj.slice, bg.out_proj.slice, lg.out_proj.data.len);
                    } else {
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_q.slice, blay.w_q.slice, lay.w_q.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_k.slice, blay.w_k.slice, lay.w_k.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_v.slice, blay.w_v.slice, lay.w_v.data.len);
                        try train_kernels.encodeCastF32ToBf16(&enc, lay.w_o.slice, blay.w_o.slice, lay.w_o.data.len);
                    }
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
                    if (dl.chunker_proj_has_f32) blendSlice(dc.proj_weight.data, sc.proj_weight.data, decay);
                    blendSlice(dc.proj_bias.data, sc.proj_bias.data, decay);
                },
                .pos_linear => |dc| {
                    const sc = sl.chunker.pos_linear;
                    blendSlice(dc.pos_emb.data, sc.pos_emb.data, decay);
                    if (dl.chunker_proj_has_f32) blendSlice(dc.proj_weight.data, sc.proj_weight.data, decay);
                    blendSlice(dc.proj_bias.data, sc.proj_bias.data, decay);
                },
                .linear => |dc| {
                    const sc = sl.chunker.linear;
                    if (dl.chunker_proj_has_f32) blendSlice(dc.proj_weight.data, sc.proj_weight.data, decay);
                    blendSlice(dc.proj_bias.data, sc.proj_bias.data, decay);
                },
            }
            for (dl.encoder.layers, sl.encoder.layers, dl.enc_layer_has_f32) |dlay, slay, has_f32| {
                blendSlice(dlay.attn_norm.data, slay.attn_norm.data, decay);
                if (dlay.layer_kind == .linear_attention) {
                    const dg = &dlay.gdn.?;
                    const sg = &slay.gdn.?;
                    if (has_f32) {
                        blendSlice(dg.in_proj_qkv.data, sg.in_proj_qkv.data, decay);
                        blendSlice(dg.in_proj_z.data, sg.in_proj_z.data, decay);
                        blendSlice(dg.in_proj_b.data, sg.in_proj_b.data, decay);
                        blendSlice(dg.in_proj_a.data, sg.in_proj_a.data, decay);
                        blendSlice(dg.out_proj.data, sg.out_proj.data, decay);
                    }
                    blendSlice(dg.conv1d_weight.data, sg.conv1d_weight.data, decay);
                    blendSlice(dg.a_log.data, sg.a_log.data, decay);
                    blendSlice(dg.dt_bias.data, sg.dt_bias.data, decay);
                    blendSlice(dg.norm_weight.data, sg.norm_weight.data, decay);
                } else {
                    if (has_f32) {
                        blendSlice(dlay.w_q.data, slay.w_q.data, decay);
                        blendSlice(dlay.w_k.data, slay.w_k.data, decay);
                        blendSlice(dlay.w_v.data, slay.w_v.data, decay);
                        blendSlice(dlay.w_o.data, slay.w_o.data, decay);
                    }
                    if (dlay.q_bias) |v| blendSlice(v.data, slay.q_bias.?.data, decay);
                    if (dlay.k_bias) |v| blendSlice(v.data, slay.k_bias.?.data, decay);
                    if (dlay.v_bias) |v| blendSlice(v.data, slay.v_bias.?.data, decay);
                    if (dlay.q_norm) |v| blendSlice(v.data, slay.q_norm.?.data, decay);
                    if (dlay.k_norm) |v| blendSlice(v.data, slay.k_norm.?.data, decay);
                }
                blendSlice(dlay.ffn_norm.data, slay.ffn_norm.data, decay);
                if (has_f32) {
                    blendSlice(dlay.w_gate.data, slay.w_gate.data, decay);
                    blendSlice(dlay.w_up.data, slay.w_up.data, decay);
                    blendSlice(dlay.w_down.data, slay.w_down.data, decay);
                }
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
    recompute_arena: SharedArena,
    probe_arena: SharedArena,
    ema_lower: ?EmaLowerEncoder,
    layer_cache_pool: std.ArrayList(BatchedLayerCache),
    last_logits_view: ?SharedView = null,
    last_logit_alloc_rows: usize = 0,
    dk_pre_scratch: ?SharedView = null,
    q_gate_scratch: ?SharedView = null,
    d_attn_gate_scratch: ?SharedView = null,
    d_ctx_raw_scratch: ?SharedView = null,
    gdn_bwd_scratch: ?GdnBwdScratch = null,
    last_recall_sel_counts: ?SharedU32View = null,
    last_recall_sel_blocks: ?SharedU32View = null,
    last_recall_num_metas: usize = 0,
    last_recall_max_k: usize = 0,
    lora_state: ?*lora.MetalLoRAState = null,
    checkpoint_activations: bool = false,
    save_layer_h_in: bool = true,

    fn findLoRAStack(self: *const MetalDistillEngine, stack_w: *const MetalStackViews) ?*const lora.LoRAStackViews {
        const ls = self.lora_state orelse return null;
        for (self.params.w.levels, 0..) |*lv, lvl| {
            if (stack_w == &lv.encoder) return &ls.levels[lvl].encoder;
            if (stack_w == &lv.decoder) return &ls.levels[lvl].decoder;
        }
        return null;
    }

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
        return initWithPrecisionAndMask(allocator, device, train_kernels, photon_kernels, profiler, cfg, requested_precision, null);
    }

    /// Initializes a `MetalDistillEngine` with optional `trainable_mask` memory pruning:
    /// frozen tensors skip gradient arena allocation and (in `bf16_nax`) skip FP32 master copies of 2D weights.
    pub fn initWithPrecisionAndMask(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        profiler: ?*Profiler,
        cfg: PhotonConfig,
        requested_precision: TrainPrecision,
        trainable_mask: ?*const TrainableMask,
    ) Error!MetalDistillEngine {
        try cfg.validate();
        const precision = TrainPrecision.resolve(requested_precision, train_kernels);
        var params = try MetalParamArena.initWithMask(allocator, device, cfg, precision == .bf16_nax, trainable_mask);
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
            .recompute_arena = SharedArena.init(allocator),
            .probe_arena = SharedArena.init(allocator),
            .ema_lower = null,
            .layer_cache_pool = .empty,
        };
    }

    pub fn paramMemoryStats(self: *const MetalDistillEngine) ParamArenaMemoryStats {
        return self.params.memoryStats();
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
        if (self.precision == .bf16_nax) {
            try self.params.uploadWeightsAndSyncBf16(self.device, self.train_kernels, self.profiler, weights);
        } else {
            try self.params.uploadWeights(weights);
        }
    }

    pub fn deinit(self: *MetalDistillEngine) void {
        if (self.ema_lower) |*e| e.deinit();
        self.layer_cache_pool.deinit(self.allocator);
        self.probe_arena.deinit();
        self.recompute_arena.deinit();
        self.scratch_arena.deinit();
        self.act_arena.deinit();
        self.params.deinit();
    }

    fn sizeHeteroScratch(cursor: *usize, cfg: *const PhotonConfig, max_rows: usize, include_bwd: bool) void {
        if (max_rows == 0) return;
        const q_dim = cfg.n_heads * cfg.head_dim;
        if (cfg.has_attn_output_gate) {
            SharedArena.sizeFloats(cursor, max_rows * 2 * q_dim); // q_gate_scratch
            if (include_bwd) {
                SharedArena.sizeFloats(cursor, max_rows * q_dim); // d_attn_gate_scratch
                SharedArena.sizeFloats(cursor, max_rows * q_dim); // d_ctx_raw_scratch
            }
        }
        if (cfg.has_gdn_layers and include_bwd) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hv = cfg.linear_num_value_heads;
            const dk = cfg.linear_key_head_dim;
            const dv = cfg.linear_value_head_dim;
            SharedArena.sizeFloats(cursor, max_rows * val_dim); // d_gdn_normed
            SharedArena.sizeFloats(cursor, max_rows * val_dim); // d_o
            SharedArena.sizeFloats(cursor, max_rows * val_dim); // d_z
            SharedArena.sizeFloats(cursor, max_rows * conv_dim); // d_qkv_silu
            SharedArena.sizeFloats(cursor, max_rows * conv_dim); // d_qkv_raw
            SharedArena.sizeFloats(cursor, max_rows * hv); // d_g
            SharedArena.sizeFloats(cursor, max_rows * hv); // d_beta
            SharedArena.sizeFloats(cursor, max_rows * hv); // d_a
            SharedArena.sizeFloats(cursor, max_rows * hv); // d_b
            SharedArena.sizeFloats(cursor, TrainKernelLib.gdnRecurrenceBwdStateScratchElems(MAX_GDN_BWD_SEQS, hv, dk, dv, TrainKernelLib.gdn_default_chunk_size)); // state_scratch
            SharedArena.sizeFloats(cursor, MAX_GDN_BWD_SEQS * hv * dk * dv); // zero_s_ckpt
            SharedArena.sizeFloats(cursor, max_rows * hv * dk); // dq_hat_scratch
            SharedArena.sizeFloats(cursor, max_rows * hv * dk); // dk_hat_scratch
        }
    }

    fn allocHeteroScratchFromArena(self: *MetalDistillEngine, arena: *SharedArena, max_rows: usize, include_bwd: bool) void {
        const cfg = &self.config;
        const q_dim = cfg.n_heads * cfg.head_dim;
        if (cfg.has_attn_output_gate and max_rows > 0) {
            self.q_gate_scratch = arena.allocFloats(max_rows * 2 * q_dim);
            if (include_bwd) {
                self.d_attn_gate_scratch = arena.allocFloats(max_rows * q_dim);
                self.d_ctx_raw_scratch = arena.allocFloats(max_rows * q_dim);
            } else {
                self.d_attn_gate_scratch = null;
                self.d_ctx_raw_scratch = null;
            }
        } else {
            self.q_gate_scratch = null;
            self.d_attn_gate_scratch = null;
            self.d_ctx_raw_scratch = null;
        }
        if (cfg.has_gdn_layers and include_bwd and max_rows > 0) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hv = cfg.linear_num_value_heads;
            const dk = cfg.linear_key_head_dim;
            const dv = cfg.linear_value_head_dim;
            const zero_ckpt = arena.allocFloats(MAX_GDN_BWD_SEQS * hv * dk * dv);
            @memset(zero_ckpt.data, 0.0);
            self.gdn_bwd_scratch = .{
                .d_gdn_normed = arena.allocFloats(max_rows * val_dim),
                .d_o = arena.allocFloats(max_rows * val_dim),
                .d_z = arena.allocFloats(max_rows * val_dim),
                .d_qkv_silu = arena.allocFloats(max_rows * conv_dim),
                .d_qkv_raw = arena.allocFloats(max_rows * conv_dim),
                .d_g = arena.allocFloats(max_rows * hv),
                .d_beta = arena.allocFloats(max_rows * hv),
                .d_a = arena.allocFloats(max_rows * hv),
                .d_b = arena.allocFloats(max_rows * hv),
                .state_scratch = arena.allocFloats(TrainKernelLib.gdnRecurrenceBwdStateScratchElems(MAX_GDN_BWD_SEQS, hv, dk, dv, TrainKernelLib.gdn_default_chunk_size)),
                .zero_s_ckpt = zero_ckpt,
                .dq_hat_scratch = arena.allocFloats(max_rows * hv * dk),
                .dk_hat_scratch = arena.allocFloats(max_rows * hv * dk),
            };
        } else {
            self.gdn_bwd_scratch = null;
        }
    }

    fn sliceAtFloats(base: BufferSlice, elem_offset: usize) BufferSlice {
        return BufferSlice.at(base.buffer, base.offset + @as(u64, @intCast(elem_offset * @sizeOf(f32))));
    }

    /// Runs a no-grad Transformer stack forward pass in ONE CommandBuffer using `recompute_arena`
    /// (zero `act_arena` or `layer_cache_pool` allocations; supports full heterogeneous GDN + gated partial-RoPE).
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
        _ = normed;
        _ = q_buf;
        _ = k_buf;
        _ = v_buf;
        _ = ctx_buf;
        _ = gate;
        _ = up;
        _ = ffn_hidden;
        const total_rows = num_seqs * seq_len;
        if (total_rows == 0) return;
        const d = cfg.d_model;
        @memcpy(h_buf.data[0 .. total_rows * d], input.data[0 .. total_rows * d]);

        var work_bytes: usize = 0;
        const has_full = cfg.hasAnyFullAttnLayer();
        const has_gdn = cfg.hasAnyGdnLayer();
        if (has_full) sizeSingleLayerCache(&work_bytes, cfg, num_seqs, seq_len, null, false, false);
        if (has_gdn) sizeSingleLayerCache(&work_bytes, cfg, num_seqs, seq_len, null, false, true);
        if (cfg.has_attn_output_gate) SharedArena.sizeFloats(&work_bytes, total_rows * cfg.qProjOutDim());
        try self.recompute_arena.ensureCapacity(self.device, work_bytes + 4096);
        self.recompute_arena.reset();

        const work_full: BatchedLayerCache = if (has_full)
            allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, null, false, false)
        else
            undefined;
        const work_gdn: BatchedLayerCache = if (has_gdn)
            allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, null, false, true)
        else
            undefined;
        const prev_q_gate = self.q_gate_scratch;
        if (cfg.has_attn_output_gate) {
            self.q_gate_scratch = self.recompute_arena.allocFloats(total_rows * cfg.qProjOutDim());
        }
        defer self.q_gate_scratch = prev_q_gate;

        const lora_stack = self.findLoRAStack(stack_w);
        if (lora_stack != null) try self.lora_state.?.ensureScratch(total_rows);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (0..cfg.n_layers) |li| {
            const lw = &stack_w.layers[li];
            const lb_opt: ?*const MetalLayerBf16Views = if (stack_bf16) |sb| &sb.layers[li] else null;
            const ll_opt: ?*const lora.LoRALayerViews = if (lora_stack) |ls| &ls.layers[li] else null;
            const lc_dst: *const BatchedLayerCache = if (cfg.layerIsGdn(li)) &work_gdn else &work_full;
            try self.encodeSingleLayerForward(
                &enc,
                cfg,
                lw,
                lb_opt,
                ll_opt,
                li,
                h_buf,
                lc_dst,
                num_seqs,
                seq_len,
                pos_offset,
                null,
                null,
                null,
                sub_out,
                act_bf16,
                false,
                true,
                null,
            );
        }
        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_buf.slice, stack_w.final_norm.slice, out.slice, inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_nograd_stack");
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
        return self.batchedStackForwardGpuInternal(cfg, stack_w, stack_bf16, input, num_seqs, seq_len, pos_offset, swa_shape, null, null, out, sub_out, act_bf16, save_probs);
    }

    fn allocSingleLayerCacheFromArena(
        arena: *SharedArena,
        cfg: StackConfig,
        num_seqs: usize,
        seq_len: usize,
        swa_shape: ?SwaAttnShape,
        save_probs: bool,
        is_gdn: bool,
    ) BatchedLayerCache {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const h_in = arena.allocFloats(total_rows * d);
        const attn_inv_rms = arena.allocFloats(total_rows);
        const attn_normed = arena.allocFloats(total_rows * d);

        if (is_gdn) {
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hv = cfg.linear_num_value_heads;
            const ckpt_elems = if (save_probs) gdnCkptElemsForStack(cfg, num_seqs, seq_len, swa_shape) else 0;
            const gdn_cache = BatchedGdnLayerCache{
                .qkv_raw = arena.allocFloats(total_rows * conv_dim),
                .conv_pre = arena.allocFloats(total_rows * conv_dim),
                .qkv_silu = arena.allocFloats(total_rows * conv_dim),
                .z_buf = arena.allocFloats(total_rows * val_dim),
                .a_buf = arena.allocFloats(total_rows * hv),
                .b_buf = arena.allocFloats(total_rows * hv),
                .g_buf = arena.allocFloats(total_rows * hv),
                .beta_buf = arena.allocFloats(total_rows * hv),
                .o_buf = arena.allocFloats(total_rows * val_dim),
                .gdn_inv_rms = arena.allocFloats(total_rows * hv),
                .gdn_normed = arena.allocFloats(total_rows * val_dim),
                .s_ckpt = arena.allocFloats(@max(ckpt_elems, 1)),
            };
            return .{
                .layer_kind = .linear_attention,
                .h_in = h_in,
                .attn_inv_rms = attn_inv_rms,
                .attn_normed = attn_normed,
                .q_rot = undefined,
                .k_rot = undefined,
                .v_buf = undefined,
                .q_pre_norm = null,
                .q_inv_rms = null,
                .k_pre_norm = null,
                .k_inv_rms = null,
                .attn_gate = null,
                .ctx_raw = null,
                .attn_probs = undefined,
                .ctx_buf = undefined,
                .gdn = gdn_cache,
                .h_mid = arena.allocFloats(total_rows * d),
                .ffn_inv_rms = arena.allocFloats(total_rows),
                .ffn_normed = arena.allocFloats(total_rows * d),
                .gate = arena.allocFloats(total_rows * cfg.d_ff),
                .up = arena.allocFloats(total_rows * cfg.d_ff),
                .ffn_hidden = arena.allocFloats(total_rows * cfg.d_ff),
            };
        }

        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const probs_per_head = if (swa_shape) |sw| sw.probsPerHead() else seq_len * (seq_len + 1) / 2;
        return .{
            .layer_kind = .full_attention,
            .h_in = h_in,
            .attn_inv_rms = attn_inv_rms,
            .attn_normed = attn_normed,
            .q_rot = arena.allocFloats(total_rows * q_dim),
            .k_rot = arena.allocFloats(total_rows * kv_dim),
            .v_buf = arena.allocFloats(total_rows * kv_dim),
            .q_pre_norm = if (cfg.has_qk_norm) arena.allocFloats(total_rows * q_dim) else null,
            .q_inv_rms = if (cfg.has_qk_norm) arena.allocFloats(total_rows * cfg.n_heads) else null,
            .k_pre_norm = if (cfg.has_qk_norm) arena.allocFloats(total_rows * kv_dim) else null,
            .k_inv_rms = if (cfg.has_qk_norm) arena.allocFloats(total_rows * cfg.n_kv_heads) else null,
            .attn_gate = if (cfg.has_attn_output_gate) arena.allocFloats(total_rows * q_dim) else null,
            .ctx_raw = if (cfg.has_attn_output_gate) arena.allocFloats(total_rows * q_dim) else null,
            .attn_probs = arena.allocFloats(if (save_probs) num_seqs * cfg.n_heads * probs_per_head else 1),
            .ctx_buf = arena.allocFloats(total_rows * q_dim),
            .gdn = null,
            .h_mid = arena.allocFloats(total_rows * d),
            .ffn_inv_rms = arena.allocFloats(total_rows),
            .ffn_normed = arena.allocFloats(total_rows * d),
            .gate = arena.allocFloats(total_rows * cfg.d_ff),
            .up = arena.allocFloats(total_rows * cfg.d_ff),
            .ffn_hidden = arena.allocFloats(total_rows * cfg.d_ff),
        };
    }

    fn encodeSingleLayerForward(
        self: *MetalDistillEngine,
        enc: *metal.ComputeEncoder,
        cfg: StackConfig,
        lw: *const MetalLayerViews,
        lb_opt: ?*const MetalLayerBf16Views,
        ll_opt: ?*const lora.LoRALayerViews,
        li: usize,
        h_inout: SharedView,
        lc: *const BatchedLayerCache,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        swa_shape: ?SwaAttnShape,
        swa_recall_meta: ?SwaRecallMeta,
        recall_rope_shape: ?RecallRopeShape,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
        save_probs: bool,
        run_w_down: bool,
        save_next_h_in: ?SharedView,
    ) Error!void {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const use_bf16 = (self.precision == .bf16_nax and lb_opt != null and act_bf16 != null);

        try self.train_kernels.encodeRmsNormFwdTrain(enc, h_inout.slice, lw.attn_norm.slice, lc.attn_normed.slice, lc.attn_inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();

        if (lw.layer_kind == .linear_attention) {
            const gw = &lw.gdn.?;
            const glc = &lc.gdn.?;
            const conv_dim = cfg.gdnConvDim();
            const val_dim = cfg.gdnValueDim();
            const hk = cfg.linear_num_key_heads;
            const hv = cfg.linear_num_value_heads;
            const dk = cfg.linear_key_head_dim;
            const dv = cfg.linear_value_head_dim;
            const ck = cfg.linear_conv_kernel_dim;
            const cs = TrainKernelLib.gdn_default_chunk_size;

            if (use_bf16) {
                const gb = &lb_opt.?.gdn.?;
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(enc, lc.attn_normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, gb.in_proj_qkv.slice, null, glc.qkv_raw.slice, total_rows, conv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, gb.in_proj_z.slice, null, glc.z_buf.slice, total_rows, val_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, gb.in_proj_a.slice, null, glc.a_buf.slice, total_rows, hv, d);
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, gb.in_proj_b.slice, null, glc.b_buf.slice, total_rows, hv, d);
            } else {
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, gw.in_proj_qkv.slice, null, glc.qkv_raw.slice, total_rows, conv_dim, d);
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, gw.in_proj_z.slice, null, glc.z_buf.slice, total_rows, val_dim, d);
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, gw.in_proj_a.slice, null, glc.a_buf.slice, total_rows, hv, d);
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, gw.in_proj_b.slice, null, glc.b_buf.slice, total_rows, hv, d);
            }
            enc.memoryBarrier();
            if (ll_opt) |ll| {
                const ls = self.lora_state.?;
                try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.in_proj_qkv.?, lc.attn_normed.slice, glc.qkv_raw.slice, total_rows);
                try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.in_proj_z.?, lc.attn_normed.slice, glc.z_buf.slice, total_rows);
            }

            try self.train_kernels.encodeGdnGatePrepFwd(enc, glc.a_buf.slice, glc.b_buf.slice, gw.a_log.slice, gw.dt_bias.slice, glc.g_buf.slice, glc.beta_buf.slice, total_rows, hv);

            if (swa_shape) |sw| {
                const pref_rows = sw.num_chunks * sw.prefix_len;
                const seq_rows = sw.seqRows();
                for (0..num_seqs) |b| {
                    const p_row = b * seq_rows;
                    try self.train_kernels.encodeGdnConv1dSiluFwd(
                        enc,
                        sliceAtFloats(glc.qkv_raw.slice, p_row * conv_dim),
                        gw.conv1d_weight.slice,
                        sliceAtFloats(glc.qkv_silu.slice, p_row * conv_dim),
                        sliceAtFloats(glc.conv_pre.slice, p_row * conv_dim),
                        sw.num_chunks,
                        sw.prefix_len,
                        conv_dim,
                        ck,
                    );
                    if (sw.num_tokens > 0) {
                        const t_row = p_row + pref_rows;
                        try self.train_kernels.encodeGdnConv1dSiluFwd(
                            enc,
                            sliceAtFloats(glc.qkv_raw.slice, t_row * conv_dim),
                            gw.conv1d_weight.slice,
                            sliceAtFloats(glc.qkv_silu.slice, t_row * conv_dim),
                            sliceAtFloats(glc.conv_pre.slice, t_row * conv_dim),
                            1,
                            sw.num_tokens,
                            conv_dim,
                            ck,
                        );
                    }
                }
                enc.memoryBarrier();

                const need_pref_ckpt = save_probs and (sw.prefix_len > cs);
                const need_tok_ckpt = save_probs and (sw.num_tokens > cs);
                const pref_ckpt_per_seq = if (need_pref_ckpt) TrainKernelLib.gdnRecurrenceCkptElems(sw.num_chunks, sw.prefix_len, hv, dk, dv, cs) else 0;
                const tok_ckpt_per_seq = if (need_tok_ckpt) TrainKernelLib.gdnRecurrenceCkptElems(1, sw.num_tokens, hv, dk, dv, cs) else 0;
                const tok_ckpt_base = num_seqs * pref_ckpt_per_seq;
                for (0..num_seqs) |b| {
                    const p_row = b * seq_rows;
                    try self.train_kernels.encodeGdnRecurrenceFwd(
                        enc,
                        sliceAtFloats(glc.qkv_silu.slice, p_row * conv_dim),
                        sliceAtFloats(glc.g_buf.slice, p_row * hv),
                        sliceAtFloats(glc.beta_buf.slice, p_row * hv),
                        sliceAtFloats(glc.o_buf.slice, p_row * val_dim),
                        if (need_pref_ckpt) sliceAtFloats(glc.s_ckpt.slice, b * pref_ckpt_per_seq) else null,
                        sw.num_chunks,
                        sw.prefix_len,
                        hk,
                        hv,
                        dk,
                        dv,
                        cs,
                        1e-6,
                    );
                    if (sw.num_tokens > 0) {
                        const t_row = p_row + pref_rows;
                        try self.train_kernels.encodeGdnRecurrenceFwd(
                            enc,
                            sliceAtFloats(glc.qkv_silu.slice, t_row * conv_dim),
                            sliceAtFloats(glc.g_buf.slice, t_row * hv),
                            sliceAtFloats(glc.beta_buf.slice, t_row * hv),
                            sliceAtFloats(glc.o_buf.slice, t_row * val_dim),
                            if (need_tok_ckpt) sliceAtFloats(glc.s_ckpt.slice, tok_ckpt_base + b * tok_ckpt_per_seq) else null,
                            1,
                            sw.num_tokens,
                            hk,
                            hv,
                            dk,
                            dv,
                            cs,
                            1e-6,
                        );
                    }
                }
            } else {
                try self.train_kernels.encodeGdnConv1dSiluFwd(enc, glc.qkv_raw.slice, gw.conv1d_weight.slice, glc.qkv_silu.slice, glc.conv_pre.slice, num_seqs, seq_len, conv_dim, ck);
                enc.memoryBarrier();
                const need_ckpt = save_probs and (seq_len > cs);
                try self.train_kernels.encodeGdnRecurrenceFwd(
                    enc,
                    glc.qkv_silu.slice,
                    glc.g_buf.slice,
                    glc.beta_buf.slice,
                    glc.o_buf.slice,
                    if (need_ckpt) glc.s_ckpt.slice else null,
                    num_seqs,
                    seq_len,
                    hk,
                    hv,
                    dk,
                    dv,
                    cs,
                    1e-6,
                );
            }
            enc.memoryBarrier();

            try self.train_kernels.encodeGdnGatedRmsNormFwd(enc, glc.o_buf.slice, glc.z_buf.slice, gw.norm_weight.slice, glc.gdn_normed.slice, glc.gdn_inv_rms.slice, total_rows * hv, dv, cfg.norm_eps);
            enc.memoryBarrier();

            if (use_bf16) {
                const gb = &lb_opt.?.gdn.?;
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(enc, glc.gdn_normed.slice, ab, total_rows * val_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, gb.out_proj.slice, null, sub_out.slice, total_rows, d, val_dim);
            } else {
                try self.train_kernels.encodeMatmul(enc, glc.gdn_normed.slice, gw.out_proj.slice, null, sub_out.slice, total_rows, d, val_dim);
            }
            enc.memoryBarrier();
            if (ll_opt) |ll| {
                try self.lora_state.?.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.out_proj.?, glc.gdn_normed.slice, sub_out.slice, total_rows);
            }
        } else {
            const q_dim = cfg.n_heads * cfg.head_dim;
            const q_proj_out_dim = cfg.qProjOutDim();
            const kv_dim = cfg.n_kv_heads * cfg.head_dim;
            const qb: ?BufferSlice = if (lw.q_bias) |b| b.slice else null;
            const kb: ?BufferSlice = if (lw.k_bias) |b| b.slice else null;
            const vb: ?BufferSlice = if (lw.v_bias) |b| b.slice else null;
            const q_split_dst = if (lw.q_norm != null) lc.q_pre_norm.?.slice else lc.q_rot.slice;
            const q_matmul_dst = if (cfg.has_attn_output_gate) self.q_gate_scratch.?.slice else q_split_dst;
            const k_proj_out = if (lw.k_norm != null) lc.k_pre_norm.?.slice else lc.k_rot.slice;

            if (use_bf16) {
                const lb = lb_opt.?;
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(enc, lc.attn_normed.slice, ab, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_q.slice, qb, q_matmul_dst, total_rows, q_proj_out_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_k.slice, kb, k_proj_out, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_v.slice, vb, lc.v_buf.slice, total_rows, kv_dim, d);
            } else {
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, lw.w_q.slice, qb, q_matmul_dst, total_rows, q_proj_out_dim, d);
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, lw.w_k.slice, kb, k_proj_out, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(enc, lc.attn_normed.slice, lw.w_v.slice, vb, lc.v_buf.slice, total_rows, kv_dim, d);
            }
            enc.memoryBarrier();
            if (ll_opt) |ll| {
                const ls = self.lora_state.?;
                try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_q, lc.attn_normed.slice, q_matmul_dst, total_rows);
                try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_k, lc.attn_normed.slice, k_proj_out, total_rows);
                try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_v, lc.attn_normed.slice, lc.v_buf.slice, total_rows);
            }
            if (cfg.has_attn_output_gate) {
                try self.train_kernels.encodeSplitQGate(enc, q_matmul_dst, q_split_dst, lc.attn_gate.?.slice, total_rows, cfg.n_heads, cfg.head_dim);
                enc.memoryBarrier();
            }
            if (lw.q_norm != null or lw.k_norm != null) {
                if (lw.q_norm) |qn| {
                    try self.train_kernels.encodeRmsNormFwdTrain(enc, lc.q_pre_norm.?.slice, qn.slice, lc.q_rot.slice, lc.q_inv_rms.?.slice, total_rows * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
                }
                if (lw.k_norm) |kn| {
                    try self.train_kernels.encodeRmsNormFwdTrain(enc, lc.k_pre_norm.?.slice, kn.slice, lc.k_rot.slice, lc.k_inv_rms.?.slice, total_rows * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
                }
                enc.memoryBarrier();
            }
            const sdpa_dst = if (cfg.has_attn_output_gate) lc.ctx_raw.?.slice else lc.ctx_buf.slice;
            if (swa_shape) |sw| {
                if (cfg.layerUsesRope(li)) {
                    if (cfg.usesPartialRope()) {
                        const rdim = cfg.effectiveRotaryDim();
                        try self.train_kernels.encodeBatchedSwaPartialRope(enc, lc.q_rot.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_heads, cfg.head_dim, rdim, cfg.rope_theta, true);
                        try self.train_kernels.encodeBatchedSwaPartialRope(enc, lc.k_rot.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, rdim, cfg.rope_theta, true);
                    } else {
                        try self.train_kernels.encodeBatchedSwaRope(enc, lc.q_rot.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_heads, cfg.head_dim, cfg.rope_theta, true);
                        try self.train_kernels.encodeBatchedSwaRope(enc, lc.k_rot.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, true);
                    }
                    enc.memoryBarrier();
                }
                if (swa_recall_meta) |rm| {
                    try self.train_kernels.encodeBatchedSwaRecallAttnFwd(
                        enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        rm.recall_k[li].slice,
                        rm.recall_v[li].slice,
                        rm.meta_sel_counts.slice,
                        rm.meta_sel_blocks.slice,
                        sdpa_dst,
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
                        enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        sdpa_dst,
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
                if (cfg.layerUsesRope(li)) {
                    if (recall_rope_shape) |rr| {
                        if (cfg.usesPartialRope()) {
                            const rdim = cfg.effectiveRotaryDim();
                            try self.train_kernels.encodeBatchedRecallBlockPartialRope(enc, lc.q_rot.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_heads, cfg.head_dim, rdim, cfg.rope_theta, true);
                            try self.train_kernels.encodeBatchedRecallBlockPartialRope(enc, lc.k_rot.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_kv_heads, cfg.head_dim, rdim, cfg.rope_theta, true);
                        } else {
                            try self.train_kernels.encodeBatchedRecallBlockRope(enc, lc.q_rot.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_heads, cfg.head_dim, cfg.rope_theta, true);
                            try self.train_kernels.encodeBatchedRecallBlockRope(enc, lc.k_rot.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, true);
                        }
                    } else if (cfg.rope_stride > 1.0) {
                        try self.photon_kernels.encodeBatchedRopeStride(enc, lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                        try self.photon_kernels.encodeBatchedRopeStride(enc, lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                    } else if (cfg.usesPartialRope()) {
                        const rdim = cfg.effectiveRotaryDim();
                        try self.train_kernels.encodeBatchedPartialRope(enc, lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, rdim, pos_offset, cfg.rope_theta, true);
                        try self.train_kernels.encodeBatchedPartialRope(enc, lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, rdim, pos_offset, cfg.rope_theta, true);
                    } else {
                        try self.train_kernels.encodeBatchedRope(enc, lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                        try self.train_kernels.encodeBatchedRope(enc, lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                    }
                    enc.memoryBarrier();
                }
                try self.train_kernels.encodeBatchedCausalAttnFwd(
                    enc,
                    lc.q_rot.slice,
                    lc.k_rot.slice,
                    lc.v_buf.slice,
                    sdpa_dst,
                    if (save_probs) lc.attn_probs.slice else null,
                    num_seqs,
                    seq_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                );
            }
            enc.memoryBarrier();
            if (cfg.has_attn_output_gate) {
                try self.train_kernels.encodeAttnOutputGateFwd(enc, lc.ctx_raw.?.slice, lc.attn_gate.?.slice, lc.ctx_buf.slice, total_rows * q_dim);
                enc.memoryBarrier();
            }
            if (use_bf16) {
                const lb = lb_opt.?;
                const ab = act_bf16.?.slice;
                try self.train_kernels.encodeCastF32ToBf16(enc, lc.ctx_buf.slice, ab, total_rows * q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            } else {
                try self.train_kernels.encodeMatmul(enc, lc.ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            }
            enc.memoryBarrier();
            if (ll_opt) |ll| {
                try self.lora_state.?.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_o, lc.ctx_buf.slice, sub_out.slice, total_rows);
            }
        }
        if (run_w_down) {
            try self.train_kernels.encodeResidualAddSave(enc, h_inout.slice, sub_out.slice, lc.h_mid.slice, total_rows * d);
        } else {
            try self.photon_kernels.encodeResidualAdd(enc, h_inout.slice, sub_out.slice, lc.h_mid.slice, total_rows * d);
        }
        enc.memoryBarrier();
        const h_after_attn = if (run_w_down) h_inout.slice else lc.h_mid.slice;
        try self.train_kernels.encodeRmsNormFwdTrain(enc, h_after_attn, lw.ffn_norm.slice, lc.ffn_normed.slice, lc.ffn_inv_rms.slice, total_rows, d, cfg.norm_eps);
        enc.memoryBarrier();
        if (use_bf16) {
            const lb = lb_opt.?;
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(enc, lc.ffn_normed.slice, ab, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_gate.slice, null, lc.gate.slice, total_rows, cfg.d_ff, d);
            try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_up.slice, null, lc.up.slice, total_rows, cfg.d_ff, d);
        } else {
            try self.train_kernels.encodeMatmul(enc, lc.ffn_normed.slice, lw.w_gate.slice, null, lc.gate.slice, total_rows, cfg.d_ff, d);
            try self.train_kernels.encodeMatmul(enc, lc.ffn_normed.slice, lw.w_up.slice, null, lc.up.slice, total_rows, cfg.d_ff, d);
        }
        enc.memoryBarrier();
        if (ll_opt) |ll| {
            const ls = self.lora_state.?;
            try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_gate, lc.ffn_normed.slice, lc.gate.slice, total_rows);
            try ls.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_up, lc.ffn_normed.slice, lc.up.slice, total_rows);
        }
        try self.photon_kernels.encodeSiluMul(enc, lc.gate.slice, lc.up.slice, lc.ffn_hidden.slice, total_rows * cfg.d_ff);
        enc.memoryBarrier();
        if (!run_w_down) return;

        if (use_bf16) {
            const lb = lb_opt.?;
            const ab = act_bf16.?.slice;
            try self.train_kernels.encodeCastF32ToBf16(enc, lc.ffn_hidden.slice, ab, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmulBf16Nax(enc, ab, lb.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
        } else {
            try self.train_kernels.encodeMatmul(enc, lc.ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
        }
        enc.memoryBarrier();
        if (ll_opt) |ll| {
            try self.lora_state.?.encodeForwardAdd(enc, self.train_kernels, self.photon_kernels, &ll.w_down, lc.ffn_hidden.slice, sub_out.slice, total_rows);
        }
        try self.train_kernels.encodeResidualAddSave(enc, h_inout.slice, sub_out.slice, if (save_next_h_in) |sn| sn.slice else null, total_rows * d);
        enc.memoryBarrier();
    }

    /// Runs a no-grad Transformer stack forward pass in ONE CommandBuffer using `recompute_arena`
    /// and captures ONLY per-layer post-RoPE `k_rot` and `v_buf` into caller-provided `out_k[li]` / `out_v[li]`
    /// slices (zero `act_arena` layer caches, ~40x smaller than full `BatchedStackCache`).
    fn batchedStackForwardNoGradCaptureKvGpu(
        self: *MetalDistillEngine,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_bf16: ?*const MetalStackBf16Views,
        input_host: []const f32,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        recall_rope_shape: ?RecallRopeShape,
        out_k: []SharedView,
        out_v: []SharedView,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
    ) Error!void {
        const total_rows = num_seqs * seq_len;
        if (total_rows == 0) return;
        const d = cfg.d_model;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const has_full = cfg.hasAnyFullAttnLayer();
        const has_gdn = cfg.hasAnyGdnLayer();

        var needed: usize = 0;
        SharedArena.sizeFloats(&needed, total_rows * d); // h_buf
        if (has_full) sizeSingleLayerCache(&needed, cfg, num_seqs, seq_len, null, false, false);
        if (has_gdn) sizeSingleLayerCache(&needed, cfg, num_seqs, seq_len, null, false, true);
        if (cfg.has_attn_output_gate) SharedArena.sizeFloats(&needed, total_rows * cfg.qProjOutDim());
        SharedArena.sizeFloats(&needed, 1); // dummy sentinel for GDN layer slots
        for (0..cfg.n_layers) |li| {
            if (!cfg.layerIsGdn(li)) {
                SharedArena.sizeFloats(&needed, total_rows * kv_dim); // k_rot[li]
                SharedArena.sizeFloats(&needed, total_rows * kv_dim); // v_buf[li]
            }
        }
        try self.recompute_arena.ensureCapacity(self.device, needed + 4096);
        self.recompute_arena.reset();

        const h_buf = self.recompute_arena.allocFloats(total_rows * d);
        @memcpy(h_buf.data, input_host[0 .. total_rows * d]);

        var work_full: BatchedLayerCache = if (has_full)
            allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, null, false, false)
        else
            undefined;
        var work_gdn: BatchedLayerCache = if (has_gdn)
            allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, null, false, true)
        else
            undefined;
        const prev_q_gate = self.q_gate_scratch;
        if (cfg.has_attn_output_gate) {
            self.q_gate_scratch = self.recompute_arena.allocFloats(total_rows * cfg.qProjOutDim());
        }
        defer self.q_gate_scratch = prev_q_gate;

        const dummy_kv = self.recompute_arena.allocFloats(1);
        for (0..cfg.n_layers) |li| {
            if (cfg.layerIsGdn(li)) {
                out_k[li] = dummy_kv;
                out_v[li] = dummy_kv;
            } else {
                out_k[li] = self.recompute_arena.allocFloats(total_rows * kv_dim);
                out_v[li] = self.recompute_arena.allocFloats(total_rows * kv_dim);
            }
        }

        const lora_stack = self.findLoRAStack(stack_w);
        if (lora_stack != null) try self.lora_state.?.ensureScratch(total_rows);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (0..cfg.n_layers) |li| {
            const lw = &stack_w.layers[li];
            const lb_opt: ?*const MetalLayerBf16Views = if (stack_bf16) |sb| &sb.layers[li] else null;
            const ll_opt: ?*const lora.LoRALayerViews = if (lora_stack) |ls| &ls.layers[li] else null;
            const lc_ptr: *BatchedLayerCache = if (lw.layer_kind == .linear_attention) blk: {
                work_gdn.h_in = h_buf;
                break :blk &work_gdn;
            } else blk: {
                work_full.h_in = h_buf;
                work_full.k_rot = out_k[li];
                work_full.v_buf = out_v[li];
                break :blk &work_full;
            };
            try self.encodeSingleLayerForward(
                &enc,
                cfg,
                lw,
                lb_opt,
                ll_opt,
                li,
                h_buf,
                lc_ptr,
                num_seqs,
                seq_len,
                pos_offset,
                null,
                null,
                recall_rope_shape,
                sub_out,
                act_bf16,
                false,
                true,
                null,
            );
        }

        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_recall_kv_nograd");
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
        out: SharedView,
        sub_out: SharedView,
        act_bf16: ?SharedU16View,
        save_probs: bool,
    ) Error!BatchedStackCache {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const checkpointed = self.checkpoint_activations;
        const save_h_in = self.save_layer_h_in;

        const layers = try self.allocLayerCaches(cfg.n_layers);
        var work_full: BatchedLayerCache = undefined;
        var work_gdn: BatchedLayerCache = undefined;
        if (checkpointed) {
            const has_full = cfg.hasAnyFullAttnLayer();
            const has_gdn = cfg.hasAnyGdnLayer();
            var work_bytes: usize = 0;
            if (has_full) sizeSingleLayerCache(&work_bytes, cfg, num_seqs, seq_len, swa_shape, false, false);
            if (has_gdn) sizeSingleLayerCache(&work_bytes, cfg, num_seqs, seq_len, swa_shape, false, true);
            try self.recompute_arena.ensureCapacity(self.device, work_bytes + 4096);
            self.recompute_arena.reset();
            if (has_full) work_full = allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, swa_shape, false, false);
            if (has_gdn) work_gdn = allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, swa_shape, false, true);

            const dummy_h_in = if (!save_h_in) self.act_arena.allocFloats(1) else undefined;
            for (layers, 0..) |*lc, li| {
                const is_gdn = cfg.layerIsGdn(li);
                lc.* = if (is_gdn) work_gdn else work_full;
                lc.h_in = if (save_h_in) self.act_arena.allocFloats(total_rows * d) else dummy_h_in;
            }
        } else {
            for (layers, 0..) |*lc, li| {
                lc.* = allocSingleLayerCacheFromArena(&self.act_arena, cfg, num_seqs, seq_len, swa_shape, save_probs, cfg.layerIsGdn(li));
            }
        }
        const h_final_in = self.act_arena.allocFloats(total_rows * d);
        const final_inv_rms = self.act_arena.allocFloats(total_rows);

        @memcpy(h_final_in.data, input.data);
        if (!checkpointed or save_h_in) {
            @memcpy(layers[0].h_in.data, input.data);
        }

        const lora_stack = self.findLoRAStack(stack_w);
        if (lora_stack != null) try self.lora_state.?.ensureScratch(total_rows);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        for (0..cfg.n_layers) |li| {
            const lw = &stack_w.layers[li];
            const lb_opt: ?*const MetalLayerBf16Views = if (stack_bf16) |sb| &sb.layers[li] else null;
            const ll_opt: ?*const lora.LoRALayerViews = if (lora_stack) |ls| &ls.layers[li] else null;
            const lc_dst: *const BatchedLayerCache = if (checkpointed)
                (if (lw.layer_kind == .linear_attention) &work_gdn else &work_full)
            else
                &layers[li];
            const save_next: ?SharedView = if (li + 1 < cfg.n_layers and (!checkpointed or save_h_in)) layers[li + 1].h_in else null;

            try self.encodeSingleLayerForward(
                &enc,
                cfg,
                lw,
                lb_opt,
                ll_opt,
                li,
                h_final_in,
                lc_dst,
                num_seqs,
                seq_len,
                pos_offset,
                swa_shape,
                swa_recall_meta,
                recall_rope_shape,
                sub_out,
                act_bf16,
                if (checkpointed) false else save_probs,
                true,
                save_next,
            );
        }
        try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, stack_w.final_norm.slice, out.slice, final_inv_rms.slice, total_rows, d, cfg.norm_eps);

        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_fwd_stack");

        return .{
            .num_seqs = num_seqs,
            .seq_len = seq_len,
            .pos_offset = pos_offset,
            .swa_shape = swa_shape,
            .recall_rope_shape = recall_rope_shape,
            .checkpointed = checkpointed,
            .layers = layers,
            .h_final_in = h_final_in,
            .final_inv_rms = final_inv_rms,
        };
    }

    fn encodeGdnRecurrenceBwdChunked(
        self: *MetalDistillEngine,
        enc: *metal.ComputeEncoder,
        gscr: *const GdnBwdScratch,
        qkv_silu: BufferSlice,
        g_in: BufferSlice,
        beta_in: BufferSlice,
        s_ckpt_opt: ?BufferSlice,
        d_o: BufferSlice,
        d_qkv_silu: BufferSlice,
        d_g: BufferSlice,
        d_beta: BufferSlice,
        sub_num_seqs: usize,
        sub_seq_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        cs: usize,
    ) Error!void {
        if (sub_num_seqs == 0 or sub_seq_len == 0) return;
        const conv_dim = 2 * hk * dk + hv * dv;
        const val_dim = hv * dv;
        const ckpt_per_seq = TrainKernelLib.gdnRecurrenceCkptElems(1, sub_seq_len, hv, dk, dv, cs);
        var seq_start: usize = 0;
        while (seq_start < sub_num_seqs) {
            const take = @min(MAX_GDN_BWD_SEQS, sub_num_seqs - seq_start);
            const row_off = seq_start * sub_seq_len;
            const ckpt_slice = if (s_ckpt_opt) |sc| sliceAtFloats(sc, seq_start * ckpt_per_seq) else gscr.zero_s_ckpt.slice;
            try self.train_kernels.encodeGdnRecurrenceBwd(
                enc,
                sliceAtFloats(qkv_silu, row_off * conv_dim),
                sliceAtFloats(g_in, row_off * hv),
                sliceAtFloats(beta_in, row_off * hv),
                ckpt_slice,
                sliceAtFloats(d_o, row_off * val_dim),
                gscr.state_scratch.slice,
                gscr.dq_hat_scratch.slice,
                gscr.dk_hat_scratch.slice,
                sliceAtFloats(d_qkv_silu, row_off * conv_dim),
                sliceAtFloats(d_g, row_off * hv),
                sliceAtFloats(d_beta, row_off * hv),
                take,
                sub_seq_len,
                hk,
                hv,
                dk,
                dv,
                cs,
                1e-6,
            );
            enc.memoryBarrier();
            seq_start += take;
        }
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
        const lora_stack = self.findLoRAStack(stack_w);
        if (lora_stack != null) try self.lora_state.?.ensureScratch(total_rows);

        var work_full: BatchedLayerCache = undefined;
        var work_gdn: BatchedLayerCache = undefined;
        var recompute_sub_out: SharedView = undefined;
        if (cache.checkpointed) {
            const has_full = cfg.hasAnyFullAttnLayer();
            const has_gdn = cfg.hasAnyGdnLayer();
            var work_bytes: usize = 0;
            if (has_full) sizeSingleLayerCache(&work_bytes, cfg, num_seqs, seq_len, cache.swa_shape, true, false);
            if (has_gdn) sizeSingleLayerCache(&work_bytes, cfg, num_seqs, seq_len, cache.swa_shape, true, true);
            SharedArena.sizeFloats(&work_bytes, total_rows * d); // recompute_sub_out
            try self.recompute_arena.ensureCapacity(self.device, work_bytes + 4096);
            self.recompute_arena.reset();
            if (has_full) work_full = allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, cache.swa_shape, true, false);
            if (has_gdn) work_gdn = allocSingleLayerCacheFromArena(&self.recompute_arena, cfg, num_seqs, seq_len, cache.swa_shape, true, true);
            recompute_sub_out = self.recompute_arena.allocFloats(total_rows * d);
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
            const lc_saved = &cache.layers[li];
            const ll_opt: ?*const lora.LoRALayerViews = if (lora_stack) |ls| &ls.layers[li] else null;
            const trainable = (li < 64) and ((layer_mask & (@as(u64, 1) << @intCast(li))) != 0);

            if (cache.checkpointed) {
                const lb_opt: ?*const MetalLayerBf16Views = if (stack_bf16) |sb| &sb.layers[li] else null;
                const work_ptr: *BatchedLayerCache = if (lw.layer_kind == .linear_attention) &work_gdn else &work_full;
                work_ptr.h_in = lc_saved.h_in;
                try self.encodeSingleLayerForward(
                    &enc,
                    cfg,
                    lw,
                    lb_opt,
                    ll_opt,
                    li,
                    lc_saved.h_in,
                    work_ptr,
                    num_seqs,
                    seq_len,
                    cache.pos_offset,
                    cache.swa_shape,
                    swa_recall_meta,
                    cache.recall_rope_shape,
                    recompute_sub_out,
                    bf16_a,
                    true,
                    false,
                    null,
                );
            }
            const lc: *const BatchedLayerCache = if (cache.checkpointed)
                (if (lw.layer_kind == .linear_attention) &work_gdn else &work_full)
            else
                lc_saved;

            // FFN backward: dense W_down -> SwiGLU -> W_gate + W_up -> ffn_norm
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
            if (ll_opt) |ll| {
                try self.lora_state.?.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_down, lc.ffn_hidden.slice, dh.slice, d_ffn_hidden.slice, total_rows);
            }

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
            if (ll_opt) |ll| {
                const ls = self.lora_state.?;
                try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_gate, lc.ffn_normed.slice, d_gate.slice, d_normed.slice, total_rows);
                try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_up, lc.ffn_normed.slice, d_up.slice, d_normed.slice, total_rows);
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

            // Sublayer backward: EITHER GDN linear attention OR Full Attention (with optional output gate + partial RoPE)
            if (lw.layer_kind == .linear_attention) {
                const gw = &lw.gdn.?;
                const gg = &lg.gdn.?;
                const glc = &lc.gdn.?;
                const gscr = &self.gdn_bwd_scratch.?;
                const conv_dim = cfg.gdnConvDim();
                const val_dim = cfg.gdnValueDim();
                const hk = cfg.linear_num_key_heads;
                const hv = cfg.linear_num_value_heads;
                const gdn_dk = cfg.linear_key_head_dim;
                const gdn_dv = cfg.linear_value_head_dim;
                const ck = cfg.linear_conv_kernel_dim;
                const cs = TrainKernelLib.gdn_default_chunk_size;

                // 1. out_proj backward: dh [total_rows, d] -> d_gdn_normed [total_rows, val_dim]
                if (use_bf16) {
                    const gb = &stack_bf16.?.layers[li].gdn.?;
                    const ba = bf16_a.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, dh.slice, ba, total_rows * d);
                    if (trainable) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, glc.gdn_normed.slice, bx, total_rows * val_dim);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, gb.out_proj.slice, gscr.d_gdn_normed.slice, total_rows, d, val_dim, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, gg.out_proj.slice, total_rows, d, val_dim, true);
                    }
                } else {
                    try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, gw.out_proj.slice, gscr.d_gdn_normed.slice, total_rows, d, val_dim, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, glc.gdn_normed.slice, gg.out_proj.slice, total_rows, d, val_dim, true);
                    }
                }
                enc.memoryBarrier();
                if (ll_opt) |ll| {
                    try self.lora_state.?.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.out_proj.?, glc.gdn_normed.slice, dh.slice, gscr.d_gdn_normed.slice, total_rows);
                }

                // 2. Gated RMSNorm backward: d_gdn_normed -> d_o, d_z (+ optional d_norm_weight)
                try self.train_kernels.encodeGdnGatedRmsNormBwd(
                    &enc,
                    glc.o_buf.slice,
                    glc.z_buf.slice,
                    gw.norm_weight.slice,
                    glc.gdn_inv_rms.slice,
                    gscr.d_gdn_normed.slice,
                    gscr.d_o.slice,
                    gscr.d_z.slice,
                    if (trainable) gg.norm_weight.slice else null,
                    total_rows * hv,
                    gdn_dv,
                    false,
                    true,
                );
                enc.memoryBarrier();

                // 3. DeltaNet Recurrence backward (chunked over MAX_GDN_BWD_SEQS) + Conv1D+SiLU backward
                if (cache.swa_shape) |sw| {
                    const pref_rows = sw.num_chunks * sw.prefix_len;
                    const seq_rows = sw.seqRows();
                    const need_pref_ckpt = sw.prefix_len > cs;
                    const need_tok_ckpt = sw.num_tokens > cs;
                    const pref_ckpt_per_seq = if (need_pref_ckpt) TrainKernelLib.gdnRecurrenceCkptElems(sw.num_chunks, sw.prefix_len, hv, gdn_dk, gdn_dv, cs) else 0;
                    const tok_ckpt_per_seq = if (need_tok_ckpt) TrainKernelLib.gdnRecurrenceCkptElems(1, sw.num_tokens, hv, gdn_dk, gdn_dv, cs) else 0;
                    const tok_ckpt_base = num_seqs * pref_ckpt_per_seq;
                    for (0..num_seqs) |b| {
                        const p_row = b * seq_rows;
                        try self.encodeGdnRecurrenceBwdChunked(
                            &enc,
                            gscr,
                            sliceAtFloats(glc.qkv_silu.slice, p_row * conv_dim),
                            sliceAtFloats(glc.g_buf.slice, p_row * hv),
                            sliceAtFloats(glc.beta_buf.slice, p_row * hv),
                            if (need_pref_ckpt) sliceAtFloats(glc.s_ckpt.slice, b * pref_ckpt_per_seq) else null,
                            sliceAtFloats(gscr.d_o.slice, p_row * val_dim),
                            sliceAtFloats(gscr.d_qkv_silu.slice, p_row * conv_dim),
                            sliceAtFloats(gscr.d_g.slice, p_row * hv),
                            sliceAtFloats(gscr.d_beta.slice, p_row * hv),
                            sw.num_chunks,
                            sw.prefix_len,
                            hk,
                            hv,
                            gdn_dk,
                            gdn_dv,
                            cs,
                        );
                        if (sw.num_tokens > 0) {
                            const t_row = p_row + pref_rows;
                            try self.encodeGdnRecurrenceBwdChunked(
                                &enc,
                                gscr,
                                sliceAtFloats(glc.qkv_silu.slice, t_row * conv_dim),
                                sliceAtFloats(glc.g_buf.slice, t_row * hv),
                                sliceAtFloats(glc.beta_buf.slice, t_row * hv),
                                if (need_tok_ckpt) sliceAtFloats(glc.s_ckpt.slice, tok_ckpt_base + b * tok_ckpt_per_seq) else null,
                                sliceAtFloats(gscr.d_o.slice, t_row * val_dim),
                                sliceAtFloats(gscr.d_qkv_silu.slice, t_row * conv_dim),
                                sliceAtFloats(gscr.d_g.slice, t_row * hv),
                                sliceAtFloats(gscr.d_beta.slice, t_row * hv),
                                1,
                                sw.num_tokens,
                                hk,
                                hv,
                                gdn_dk,
                                gdn_dv,
                                cs,
                            );
                        }
                    }

                    for (0..num_seqs) |b| {
                        const p_row = b * seq_rows;
                        try self.train_kernels.encodeGdnConv1dSiluBwd(
                            &enc,
                            sliceAtFloats(glc.qkv_raw.slice, p_row * conv_dim),
                            sliceAtFloats(glc.conv_pre.slice, p_row * conv_dim),
                            gw.conv1d_weight.slice,
                            sliceAtFloats(gscr.d_qkv_silu.slice, p_row * conv_dim),
                            sliceAtFloats(gscr.d_qkv_raw.slice, p_row * conv_dim),
                            if (trainable) gg.conv1d_weight.slice else null,
                            sw.num_chunks,
                            sw.prefix_len,
                            conv_dim,
                            ck,
                            false,
                            true,
                        );
                        if (trainable) enc.memoryBarrier();
                        if (sw.num_tokens > 0) {
                            const t_row = p_row + pref_rows;
                            try self.train_kernels.encodeGdnConv1dSiluBwd(
                                &enc,
                                sliceAtFloats(glc.qkv_raw.slice, t_row * conv_dim),
                                sliceAtFloats(glc.conv_pre.slice, t_row * conv_dim),
                                gw.conv1d_weight.slice,
                                sliceAtFloats(gscr.d_qkv_silu.slice, t_row * conv_dim),
                                sliceAtFloats(gscr.d_qkv_raw.slice, t_row * conv_dim),
                                if (trainable) gg.conv1d_weight.slice else null,
                                1,
                                sw.num_tokens,
                                conv_dim,
                                ck,
                                false,
                                true,
                            );
                            if (trainable) enc.memoryBarrier();
                        }
                    }
                } else {
                    try self.encodeGdnRecurrenceBwdChunked(
                        &enc,
                        gscr,
                        glc.qkv_silu.slice,
                        glc.g_buf.slice,
                        glc.beta_buf.slice,
                        if (seq_len > cs) glc.s_ckpt.slice else null,
                        gscr.d_o.slice,
                        gscr.d_qkv_silu.slice,
                        gscr.d_g.slice,
                        gscr.d_beta.slice,
                        num_seqs,
                        seq_len,
                        hk,
                        hv,
                        gdn_dk,
                        gdn_dv,
                        cs,
                    );
                    try self.train_kernels.encodeGdnConv1dSiluBwd(
                        &enc,
                        glc.qkv_raw.slice,
                        glc.conv_pre.slice,
                        gw.conv1d_weight.slice,
                        gscr.d_qkv_silu.slice,
                        gscr.d_qkv_raw.slice,
                        if (trainable) gg.conv1d_weight.slice else null,
                        num_seqs,
                        seq_len,
                        conv_dim,
                        ck,
                        false,
                        true,
                    );
                }

                // 4. Gate prep backward: (d_g, d_beta) -> (d_a, d_b, optional d_a_log, d_dt_bias)
                try self.train_kernels.encodeGdnGatePrepBwd(
                    &enc,
                    glc.a_buf.slice,
                    glc.b_buf.slice,
                    gw.a_log.slice,
                    gw.dt_bias.slice,
                    gscr.d_g.slice,
                    gscr.d_beta.slice,
                    gscr.d_a.slice,
                    gscr.d_b.slice,
                    if (trainable) gg.a_log.slice else null,
                    if (trainable) gg.dt_bias.slice else null,
                    total_rows,
                    hv,
                    false,
                    true,
                );
                enc.memoryBarrier();

                // 5. Four GDN input projections backward -> d_normed
                if (use_bf16) {
                    const gb = &stack_bf16.?.layers[li].gdn.?;
                    const ba = bf16_a.?.slice;
                    const bb = bf16_b.?.slice;
                    const bc = bf16_c.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, gscr.d_qkv_raw.slice, ba, total_rows * conv_dim);
                    try self.train_kernels.encodeCastF32ToBf16(&enc, gscr.d_z.slice, bb, total_rows * val_dim);
                    try self.train_kernels.encodeCastF32ToBf16(&enc, gscr.d_a.slice, bc, total_rows * hv);
                    if (trainable) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, lc.attn_normed.slice, bx, total_rows * d);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, gb.in_proj_qkv.slice, d_normed.slice, total_rows, conv_dim, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, gg.in_proj_qkv.slice, total_rows, conv_dim, d, true);
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bb, bx, gg.in_proj_z.slice, total_rows, val_dim, d, true);
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bc, bx, gg.in_proj_a.slice, total_rows, hv, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bb, gb.in_proj_z.slice, d_normed.slice, total_rows, val_dim, d, true);
                    try self.train_kernels.encodeCastF32ToBf16(&enc, gscr.d_b.slice, ba, total_rows * hv);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bc, gb.in_proj_a.slice, d_normed.slice, total_rows, hv, d, true);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, gg.in_proj_b.slice, total_rows, hv, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, gb.in_proj_b.slice, d_normed.slice, total_rows, hv, d, true);
                } else {
                    try self.train_kernels.encodeMatmulGradX(&enc, gscr.d_qkv_raw.slice, gw.in_proj_qkv.slice, d_normed.slice, total_rows, conv_dim, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradW(&enc, gscr.d_qkv_raw.slice, lc.attn_normed.slice, gg.in_proj_qkv.slice, total_rows, conv_dim, d, true);
                        try self.train_kernels.encodeMatmulGradW(&enc, gscr.d_z.slice, lc.attn_normed.slice, gg.in_proj_z.slice, total_rows, val_dim, d, true);
                        try self.train_kernels.encodeMatmulGradW(&enc, gscr.d_a.slice, lc.attn_normed.slice, gg.in_proj_a.slice, total_rows, hv, d, true);
                        try self.train_kernels.encodeMatmulGradW(&enc, gscr.d_b.slice, lc.attn_normed.slice, gg.in_proj_b.slice, total_rows, hv, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradX(&enc, gscr.d_z.slice, gw.in_proj_z.slice, d_normed.slice, total_rows, val_dim, d, true);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradX(&enc, gscr.d_a.slice, gw.in_proj_a.slice, d_normed.slice, total_rows, hv, d, true);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradX(&enc, gscr.d_b.slice, gw.in_proj_b.slice, d_normed.slice, total_rows, hv, d, true);
                }
                enc.memoryBarrier();
                if (ll_opt) |ll| {
                    const ls = self.lora_state.?;
                    try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.in_proj_qkv.?, lc.attn_normed.slice, gscr.d_qkv_raw.slice, d_normed.slice, total_rows);
                    try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.in_proj_z.?, lc.attn_normed.slice, gscr.d_z.slice, d_normed.slice, total_rows);
                }
            } else {
                const q_proj_out_dim = cfg.qProjOutDim();

                // Full Attention sublayer backward: W_o -> [Output Gate] -> SDPA Bwd -> [Partial] RoPE Bwd -> [QK-Norm] -> [Merge dQ/dGate] -> W_q/k/v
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
                if (ll_opt) |ll| {
                    try self.lora_state.?.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_o, lc.ctx_buf.slice, dh.slice, d_ctx.slice, total_rows);
                }

                const sdpa_ctx_slice = if (cfg.has_attn_output_gate) lc.ctx_raw.?.slice else lc.ctx_buf.slice;
                const sdpa_d_ctx_slice = if (cfg.has_attn_output_gate) self.d_ctx_raw_scratch.?.slice else d_ctx.slice;
                if (cfg.has_attn_output_gate) {
                    try self.train_kernels.encodeAttnOutputGateBwd(
                        &enc,
                        d_ctx.slice,
                        lc.ctx_raw.?.slice,
                        lc.attn_gate.?.slice,
                        sdpa_d_ctx_slice,
                        self.d_attn_gate_scratch.?.slice,
                        total_rows * q_dim,
                    );
                    enc.memoryBarrier();
                }

                if (cache.swa_shape) |sw| {
                    if (swa_recall_meta) |rm| {
                        try self.train_kernels.encodeBatchedSwaRecallAttnBwd(
                            &enc,
                            lc.q_rot.slice,
                            lc.k_rot.slice,
                            lc.v_buf.slice,
                            rm.recall_k[li].slice,
                            rm.recall_v[li].slice,
                            rm.meta_sel_counts.slice,
                            rm.meta_sel_blocks.slice,
                            lc.attn_probs.slice,
                            sdpa_ctx_slice,
                            sdpa_d_ctx_slice,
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
                            sdpa_ctx_slice,
                            sdpa_d_ctx_slice,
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

                    if (cfg.layerUsesRope(li)) {
                        if (cfg.usesPartialRope()) {
                            const rdim = cfg.effectiveRotaryDim();
                            try self.train_kernels.encodeBatchedSwaPartialRope(&enc, dq.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_heads, cfg.head_dim, rdim, cfg.rope_theta, false);
                            try self.train_kernels.encodeBatchedSwaPartialRope(&enc, dk.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, rdim, cfg.rope_theta, false);
                        } else {
                            try self.train_kernels.encodeBatchedSwaRope(&enc, dq.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_heads, cfg.head_dim, cfg.rope_theta, false);
                            try self.train_kernels.encodeBatchedSwaRope(&enc, dk.slice, num_seqs, sw.num_chunks, sw.prefix_len, sw.chunk_size, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, false);
                        }
                    }
                } else {
                    try self.train_kernels.encodeBatchedCausalAttnBwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        lc.attn_probs.slice,
                        sdpa_ctx_slice,
                        sdpa_d_ctx_slice,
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

                    if (extra_dk_in) |edk| {
                        try self.train_kernels.encodeResidualAddSave(&enc, dk.slice, edk[li].slice, null, total_rows * kv_dim);
                        try self.train_kernels.encodeResidualAddSave(&enc, dv.slice, extra_dv_in.?[li].slice, null, total_rows * kv_dim);
                        enc.memoryBarrier();
                    }
                    if (cfg.layerUsesRope(li)) {
                        if (cache.recall_rope_shape) |rr| {
                            if (cfg.usesPartialRope()) {
                                const rdim = cfg.effectiveRotaryDim();
                                try self.train_kernels.encodeBatchedRecallBlockPartialRope(&enc, dq.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_heads, cfg.head_dim, rdim, cfg.rope_theta, false);
                                try self.train_kernels.encodeBatchedRecallBlockPartialRope(&enc, dk.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_kv_heads, cfg.head_dim, rdim, cfg.rope_theta, false);
                            } else {
                                try self.train_kernels.encodeBatchedRecallBlockRope(&enc, dq.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_heads, cfg.head_dim, cfg.rope_theta, false);
                                try self.train_kernels.encodeBatchedRecallBlockRope(&enc, dk.slice, rr.num_seqs, rr.num_blocks, rr.block_len, rr.block_stride, rr.rope_base, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, false);
                            }
                        } else if (cfg.rope_stride > 1.0) {
                            try self.photon_kernels.encodeBatchedRopeStride(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride, -1.0);
                            try self.photon_kernels.encodeBatchedRopeStride(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride, -1.0);
                        } else if (cfg.usesPartialRope()) {
                            const rdim = cfg.effectiveRotaryDim();
                            try self.train_kernels.encodeBatchedPartialRope(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, rdim, cache.pos_offset, cfg.rope_theta, false);
                            try self.train_kernels.encodeBatchedPartialRope(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, rdim, cache.pos_offset, cfg.rope_theta, false);
                        } else {
                            try self.train_kernels.encodeBatchedRope(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                            try self.train_kernels.encodeBatchedRope(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                        }
                    }
                }
                enc.memoryBarrier();

                // Optional per-head QK-RMSNorm backward (right after inverse RoPE, before Q/K linear backward).
                // `d_ctx` is dead here (`total_rows * q_dim`), so reuse it for `dq_pre`; use `dk_pre_scratch` for `dk_pre`.
                const dq_pre_merge = if (lw.q_norm != null) d_ctx else dq;
                const dk_proj = if (lw.k_norm != null) self.dk_pre_scratch.? else dk;
                if (lw.q_norm != null or lw.k_norm != null) {
                    if (lw.q_norm) |qn| {
                        try self.train_kernels.encodeRmsNormBwdOptionalWeight(
                            &enc,
                            lc.q_pre_norm.?.slice,
                            qn.slice,
                            lc.q_inv_rms.?.slice,
                            dq.slice,
                            dq_pre_merge.slice,
                            if (trainable) lg.q_norm.?.slice else null,
                            total_rows * cfg.n_heads,
                            cfg.head_dim,
                            false,
                            true,
                        );
                    }
                    if (lw.k_norm) |kn| {
                        try self.train_kernels.encodeRmsNormBwdOptionalWeight(
                            &enc,
                            lc.k_pre_norm.?.slice,
                            kn.slice,
                            lc.k_inv_rms.?.slice,
                            dk.slice,
                            dk_proj.slice,
                            if (trainable) lg.k_norm.?.slice else null,
                            total_rows * cfg.n_kv_heads,
                            cfg.head_dim,
                            false,
                            true,
                        );
                    }
                    enc.memoryBarrier();
                }

                const dq_proj = if (cfg.has_attn_output_gate) self.q_gate_scratch.? else dq_pre_merge;
                if (cfg.has_attn_output_gate) {
                    try self.train_kernels.encodeMergeDqDgate(
                        &enc,
                        dq_pre_merge.slice,
                        self.d_attn_gate_scratch.?.slice,
                        dq_proj.slice,
                        total_rows,
                        cfg.n_heads,
                        cfg.head_dim,
                    );
                    enc.memoryBarrier();
                }

                if (trainable and lw.q_bias != null) {
                    try self.train_kernels.encodeBiasGrad(&enc, dq_proj.slice, lg.q_bias.?.slice, total_rows, q_proj_out_dim, true);
                    try self.train_kernels.encodeBiasGrad(&enc, dk_proj.slice, lg.k_bias.?.slice, total_rows, kv_dim, true);
                    try self.train_kernels.encodeBiasGrad(&enc, dv.slice, lg.v_bias.?.slice, total_rows, kv_dim, true);
                }

                if (use_bf16) {
                    const lb = &stack_bf16.?.layers[li];
                    const ba = bf16_a.?.slice;
                    const bb = bf16_b.?.slice;
                    const bc = bf16_c.?.slice;
                    const bx = bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, dq_proj.slice, ba, total_rows * q_proj_out_dim);
                    try self.train_kernels.encodeCastF32ToBf16(&enc, dk_proj.slice, bb, total_rows * kv_dim);
                    try self.train_kernels.encodeCastF32ToBf16(&enc, dv.slice, bc, total_rows * kv_dim);
                    if (trainable) {
                        try self.train_kernels.encodeCastF32ToBf16(&enc, lc.attn_normed.slice, bx, total_rows * d);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, ba, lb.w_q.slice, d_normed.slice, total_rows, q_proj_out_dim, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, ba, bx, lg.w_q.slice, total_rows, q_proj_out_dim, d, true);
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bb, bx, lg.w_k.slice, total_rows, kv_dim, d, true);
                        try self.train_kernels.encodeMatmulGradWBf16Nax(&enc, bc, bx, lg.w_v.slice, total_rows, kv_dim, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bb, lb.w_k.slice, d_normed.slice, total_rows, kv_dim, d, true);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradXBf16Nax(&enc, bc, lb.w_v.slice, d_normed.slice, total_rows, kv_dim, d, true);
                } else {
                    try self.train_kernels.encodeMatmulGradX(&enc, dq_proj.slice, lw.w_q.slice, d_normed.slice, total_rows, q_proj_out_dim, d, false);
                    if (trainable) {
                        try self.train_kernels.encodeMatmulGradW(&enc, dq_proj.slice, lc.attn_normed.slice, lg.w_q.slice, total_rows, q_proj_out_dim, d, true);
                        try self.train_kernels.encodeMatmulGradW(&enc, dk_proj.slice, lc.attn_normed.slice, lg.w_k.slice, total_rows, kv_dim, d, true);
                        try self.train_kernels.encodeMatmulGradW(&enc, dv.slice, lc.attn_normed.slice, lg.w_v.slice, total_rows, kv_dim, d, true);
                    }
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradX(&enc, dk_proj.slice, lw.w_k.slice, d_normed.slice, total_rows, kv_dim, d, true);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulGradX(&enc, dv.slice, lw.w_v.slice, d_normed.slice, total_rows, kv_dim, d, true);
                }
                enc.memoryBarrier();
                if (ll_opt) |ll| {
                    const ls = self.lora_state.?;
                    try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_q, lc.attn_normed.slice, dq_proj.slice, d_normed.slice, total_rows);
                    try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_k, lc.attn_normed.slice, dk_proj.slice, d_normed.slice, total_rows);
                    try ls.encodeBackward(&enc, self.train_kernels, self.photon_kernels, &ll.w_v, lc.attn_normed.slice, dv.slice, d_normed.slice, total_rows);
                }
            }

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

    pub const ArenaByteSizes = struct { act_bytes: usize, scratch_bytes: usize };

    pub const TrainingMemoryEstimate = struct {
        param_bytes: u64,
        grad_bytes: u64,
        bf16_bytes: u64,
        adamw_bytes: u64,
        lora_bytes: u64,
        lora_params: u64,
        act_bytes: u64,
        scratch_bytes: u64,
        recompute_bytes: u64,

        pub fn totalBytes(self: TrainingMemoryEstimate) u64 {
            return self.param_bytes + self.grad_bytes + self.bf16_bytes +
                self.adamw_bytes + self.lora_bytes + self.act_bytes +
                self.scratch_bytes + self.recompute_bytes;
        }
    };

    /// Computes exact GPU UMA byte budget for a heterogeneous or dense PHOTON training run
    /// without allocating any GPU buffers (used by 27B memory verification and CLI pre-flight).
    pub fn estimateTrainingMemoryBytes(
        cfg: *const PhotonConfig,
        mask_opt: ?*const TrainableMask,
        precision: TrainPrecision,
        lora_cfg: lora.LoRAConfig,
        batch_size: usize,
        seq_len: usize,
        top_k: usize,
        effective_recall_k: u32,
        logit_chunk_rows: usize,
        grad_checkpoint: bool,
        detach_recall_kv: bool,
    ) photon.Error!TrainingMemoryEstimate {
        const omit_frozen = (precision == .bf16_nax and mask_opt != null);
        const param_bytes: usize = if (omit_frozen)
            MetalParamArena.calcMaskedBytes(cfg, mask_opt, true)
        else
            MetalParamArena.calcMaskedBytes(cfg, null, false);
        const grad_bytes: usize = MetalParamArena.calcMaskedBytes(cfg, mask_opt, true);
        const include_bf16_dec_embed = omit_frozen and !mask_opt.?.dec_embed;
        const bf16_bytes: usize = if (precision == .bf16_nax) MetalParamArena.calcTotalBf16Bytes(cfg, include_bf16_dec_embed) else 0;
        // MetalDiffAdamW allocates m_arena and v_arena for every trainable tensor (upper-bounded by grad_bytes each).
        const adamw_bytes: u64 = @as(u64, @intCast(grad_bytes)) * 2;
        const lora_est = lora.MetalLoRAState.estimateGpuBytes(cfg.*, lora_cfg);
        const arenas = try computeRequiredArenaBytesWithRecall(
            cfg,
            batch_size,
            seq_len,
            top_k,
            precision == .bf16_nax,
            true,
            effective_recall_k,
            logit_chunk_rows,
            true,
            grad_checkpoint,
            detach_recall_kv,
        );

        // Compute worst-case single-layer recompute_arena size when grad_checkpoint is active.
        var max_recompute: usize = 0;
        if (grad_checkpoint) {
            const c0 = cfg.chunk_sizes[0];
            const r0 = cfg.prefix_lens[0];
            const num_tokens = seq_len - 1;
            const num_active_chunks = ((num_tokens - 1) / c0) + 1;
            const meta_stride = try cfg.cumStride(cfg.num_levels);
            const num_metas = ((num_tokens - 1) / meta_stride) + 1;
            const max_elig = if (effective_recall_k > 0 and (seq_len / meta_stride) > 0)
                photon.ops.eligibleRecallBlockCount(num_metas - 1, meta_stride, cfg.local_swa_window)
            else
                0;
            const sw = SwaAttnShape{
                .num_chunks = num_active_chunks,
                .prefix_len = r0,
                .chunk_size = c0,
                .num_tokens = num_tokens,
                .swa_window = cfg.local_swa_window,
                .recall_max_keys = if (max_elig > 0) @as(usize, effective_recall_k) * meta_stride else 0,
            };
            const dec0_cfg = StackConfig.fromPhotonDecoder(cfg, 0);
            var rb: usize = 0;
            if (dec0_cfg.hasAnyFullAttnLayer()) sizeSingleLayerCache(&rb, dec0_cfg, batch_size, sw.seqRows(), sw, true, false);
            if (dec0_cfg.hasAnyGdnLayer()) sizeSingleLayerCache(&rb, dec0_cfg, batch_size, sw.seqRows(), sw, true, true);
            SharedArena.sizeFloats(&rb, batch_size * sw.seqRows() * dec0_cfg.d_model);
            max_recompute = rb + 4096;
        }

        return .{
            .param_bytes = @intCast(param_bytes),
            .grad_bytes = @intCast(grad_bytes),
            .bf16_bytes = @intCast(bf16_bytes),
            .adamw_bytes = adamw_bytes,
            .lora_bytes = lora_est.total_bytes,
            .lora_params = lora_est.total_params,
            .act_bytes = @intCast(arenas.act_bytes),
            .scratch_bytes = @intCast(arenas.scratch_bytes),
            .recompute_bytes = @intCast(max_recompute),
        };
    }

    pub fn computeRequiredArenaBytes(
        cfg: *const PhotonConfig,
        batch_size: usize,
        seq_len: usize,
        top_k: usize,
        enable_bf16: bool,
        include_lm_head: bool,
    ) photon.Error!ArenaByteSizes {
        return computeRequiredArenaBytesWithRecall(cfg, batch_size, seq_len, top_k, enable_bf16, include_lm_head, cfg.sparse_recall_top_k, batch_size * seq_len, true, false, false);
    }

    pub fn computeRequiredArenaBytesWithRecall(
        cfg: *const PhotonConfig,
        batch_size: usize,
        seq_len: usize,
        top_k: usize,
        enable_bf16: bool,
        include_lm_head: bool,
        effective_recall_k: u32,
        logit_chunk_rows: usize,
        do_backward: bool,
        grad_checkpoint: bool,
        detach_recall_kv: bool,
    ) photon.Error!ArenaByteSizes {
        const num_levels = cfg.num_levels;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const vocab_size = cfg.vocab_size;
        const total_tok_rows = batch_size * seq_len;
        const eff_logit_rows = if (logit_chunk_rows == 0 or logit_chunk_rows >= total_tok_rows) total_tok_rows else logit_chunk_rows;
        const ckpt = grad_checkpoint or !do_backward;
        const detach_rec = detach_recall_kv or !do_backward;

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
            SharedArena.sizeFloats(&act, eff_logit_rows * vocab_size); // logits (chunked)
            SharedArena.sizeFloats(&act, if (do_backward) eff_logit_rows * vocab_size else 1); // d_logits (chunked)
        }
        SharedArena.sizeU32s(&act, batch_size * seq_len); // flat_tokens
        SharedArena.sizeFloats(&act, batch_size * seq_len); // row_nll / row_mse
        SharedArena.sizeFloats(&act, batch_size * seq_len); // row_kl / row_cos
        SharedArena.sizeFloats(&act, batch_size * seq_len); // row_weights
        if (top_k > 0) {
            SharedArena.sizeU32s(&act, batch_size * (seq_len - 1) * top_k); // distill_ids
            SharedArena.sizeFloats(&act, batch_size * (seq_len - 1) * top_k); // distill_probs
        }
        if (do_backward) {
            SharedArena.sizeFloats(&act, batch_size * seq_len * cfg.d_0_enc); // d_enc_token_inputs
            SharedArena.sizeFloats(&act, batch_size * seq_len * d_0_dec); // d_dec_token_inputs
            SharedArena.sizeFloats(&act, batch_size * n_counts[num_levels] * d_model); // d_top_shifted_latents
        }
        if (q_counts[num_levels] > 0) {
            const idx_elems = batch_size * q_counts[num_levels] * @as(usize, @intCast(cfg.lightning_indexer_dim));
            SharedArena.sizeFloats(&act, idx_elems); // idx_q
            SharedArena.sizeFloats(&act, idx_elems); // idx_k
            if (do_backward) {
                SharedArena.sizeFloats(&act, idx_elems); // d_idx_q
                SharedArena.sizeFloats(&act, idx_elems); // d_idx_k
            }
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
            if (do_backward) {
                SharedArena.sizeFloats(&act, batch_size * n_child * d_dec); // d_dec_recs
                SharedArena.sizeFloats(&act, batch_size * q_l * d_model); // d_enc_states
            }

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
                sizeStackCacheEx(&act, StackConfig.fromPhotonEncoder(cfg, lvl), batch_size, q_l, ckpt, do_backward);
                if (total_chunks > max_stack_rows) max_stack_rows = total_chunks;
            }

            if (lvl == 0) {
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
                const dec0_cfg = StackConfig.fromPhotonDecoder(cfg, 0);
                sizeStackCacheWithSwa(&act, dec0_cfg, batch_size, seq_rows, sw, ckpt, do_backward);
                if (rows > max_stack_rows) max_stack_rows = rows;
                if (max_elig > 0) {
                    const recall_rows = batch_size * max_elig * meta_stride;
                    const kv_dim_r = cfg.n_kv_heads * cfg.head_dim;
                    SharedArena.sizeU32s(&act, batch_size * num_metas);
                    SharedArena.sizeU32s(&act, batch_size * num_metas * @as(usize, effective_recall_k));
                    const blk0_rows = batch_size * meta_stride;
                    const halo_blocks = if (max_elig > 1) max_elig - 1 else 0;
                    const halo_rows = batch_size * halo_blocks * 2 * meta_stride;
                    for (0..cfg.decLayersAt(0)) |li| {
                        if (cfg.decLayerIsGdn(0, li)) {
                            SharedArena.sizeFloats(&act, 1);
                            SharedArena.sizeFloats(&act, 1);
                        } else {
                            SharedArena.sizeFloats(&act, recall_rows * kv_dim_r); // compact K
                            SharedArena.sizeFloats(&act, recall_rows * kv_dim_r); // compact V
                        }
                    }
                    if (!detach_rec) {
                        SharedArena.sizeFloats(&act, blk0_rows * d_dec);
                        SharedArena.sizeFloats(&act, blk0_rows * d_dec);
                        SharedArena.sizeFloats(&act, blk0_rows * d_dec);
                        SharedArena.sizeFloats(&act, blk0_rows * d_dec);
                        sizeStackCache(&act, dec0_cfg, batch_size, meta_stride);
                        if (halo_blocks > 0) {
                            SharedArena.sizeFloats(&act, halo_rows * d_dec);
                            SharedArena.sizeFloats(&act, halo_rows * d_dec);
                            SharedArena.sizeFloats(&act, halo_rows * d_dec);
                            SharedArena.sizeFloats(&act, halo_rows * d_dec);
                            sizeStackCache(&act, dec0_cfg, batch_size * halo_blocks, 2 * meta_stride);
                        }
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) {
                                SharedArena.sizeFloats(&act, 1);
                                SharedArena.sizeFloats(&act, 1);
                                SharedArena.sizeFloats(&act, 1);
                                SharedArena.sizeFloats(&act, 1);
                                if (halo_blocks > 0) {
                                    SharedArena.sizeFloats(&act, 1);
                                    SharedArena.sizeFloats(&act, 1);
                                }
                            } else {
                                SharedArena.sizeFloats(&act, recall_rows * kv_dim_r); // d_recall_k
                                SharedArena.sizeFloats(&act, recall_rows * kv_dim_r); // d_recall_v
                                SharedArena.sizeFloats(&act, blk0_rows * kv_dim_r); // d_blk0_k
                                SharedArena.sizeFloats(&act, blk0_rows * kv_dim_r); // d_blk0_v
                                if (halo_blocks > 0) {
                                    SharedArena.sizeFloats(&act, halo_rows * kv_dim_r); // d_halo_k
                                    SharedArena.sizeFloats(&act, halo_rows * kv_dim_r); // d_halo_v
                                }
                            }
                        }
                    } else if (do_backward) {
                        // Single reusable 1-layer discard slice for d_recall_k/v when detached!
                        SharedArena.sizeFloats(&act, recall_rows * kv_dim_r);
                        SharedArena.sizeFloats(&act, recall_rows * kv_dim_r);
                    }
                    if (blk0_rows > max_stack_rows) max_stack_rows = blk0_rows;
                    if (halo_rows > max_stack_rows) max_stack_rows = halo_rows;
                }
            } else {
                const full_chunks = n_child / c_l;
                const tail_m = n_child - full_chunks * c_l;
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const rows = batch_size * full_chunks * local_len;
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    sizeStackCacheEx(&act, StackConfig.fromPhotonDecoder(cfg, lvl), batch_size * full_chunks, local_len, ckpt, do_backward);
                    if (rows > max_stack_rows) max_stack_rows = rows;
                }
                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const rows = batch_size * local_len;
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    SharedArena.sizeFloats(&act, rows * d_dec);
                    sizeStackCacheEx(&act, StackConfig.fromPhotonDecoder(cfg, lvl), batch_size, local_len, ckpt, do_backward);
                    if (rows > max_stack_rows) max_stack_rows = rows;
                }
            }
        }

        var scr: usize = 0;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const gdn_conv = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const gdn_val = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const gdn_hv = if (cfg.has_gdn_layers) cfg.linear_num_value_heads else 0;
        const max_proj_a = @max(d_model, @max(q_proj_out, @max(cfg.d_ff, @max(gdn_conv, gdn_val))));
        const max_proj_b = @max(d_model, @max(kv_dim, @max(cfg.d_ff, gdn_val)));
        const max_proj_c = @max(d_model, @max(kv_dim, gdn_hv));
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
        if (cfg.has_qk_norm) {
            SharedArena.sizeFloats(&scr, max_stack_rows * kv_dim); // dk_pre_scratch
        }
        SharedArena.sizeFloats(&scr, max_stack_rows * d_model); // d_local_out
        SharedArena.sizeFloats(&scr, max_stack_rows * d_model); // d_local_in
        SharedArena.sizeFloats(&scr, @max(max_conv_u, max_chunk_flat)); // d_u / d_chunk_aux
        SharedArena.sizeFloats(&scr, @max(max_chunk_flat, max_stack_rows * d_model)); // d_chunk_in / d_agg
        sizeHeteroScratch(&scr, cfg, max_stack_rows, do_backward);
        if (enable_bf16) {
            const max_act_a = @max(max_stack_rows * max_proj_a, @max(max_conv_u, max_chunk_flat));
            const max_act_b = max_stack_rows * max_proj_b;
            const max_act_c = max_stack_rows * max_proj_c;
            const max_act_x = @max(max_act_a, batch_size * seq_len * d_0_dec);
            SharedArena.sizeU16s(&scr, max_act_a); // bf16_a
            SharedArena.sizeU16s(&scr, max_act_b); // bf16_b
            SharedArena.sizeU16s(&scr, max_act_c); // bf16_c
            SharedArena.sizeU16s(&scr, max_act_x); // bf16_x
            if (include_lm_head) {
                SharedArena.sizeU16s(&scr, eff_logit_rows * vocab_size); // bf16_d_logits (chunked)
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
        const recall_max_elig: usize = if (effective_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(recall_num_metas - 1, meta_stride_top, cfg.local_swa_window)
        else
            0;
        const use_sparse_recall = recall_max_elig > 0;

        const top_k_alloc: usize = switch (distill_src) {
            .topk_cache => |tc| tc.top_k,
            else => 0,
        };
        const total_tok_rows = batch_size * seq_len;
        const logit_chunk_rows: usize = if (step_opts.retain_full_logits or step_opts.logit_chunk_rows == 0 or step_opts.logit_chunk_rows >= total_tok_rows)
            total_tok_rows
        else
            step_opts.logit_chunk_rows;
        const use_bf16 = (self.precision == .bf16_nax and self.params.w_bf16 != null);
        const detach_recall = step_opts.detach_recall_kv or !do_backward;
        const use_ckpt = step_opts.grad_checkpoint or !do_backward;
        self.checkpoint_activations = use_ckpt;
        self.save_layer_h_in = do_backward;
        defer {
            self.checkpoint_activations = false;
            self.save_layer_h_in = true;
        }
        const sizes = try computeRequiredArenaBytesWithRecall(cfg, batch_size, seq_len, top_k_alloc, use_bf16, true, effective_recall_k, logit_chunk_rows, do_backward, use_ckpt, detach_recall);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes);
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + 2) * cfg.maxStackLayers());
        self.last_logits_view = null;
        self.last_logit_alloc_rows = logit_chunk_rows;
        self.dk_pre_scratch = null;
        self.last_recall_sel_counts = null;
        self.last_recall_sel_blocks = null;
        self.last_recall_num_metas = 0;
        self.last_recall_max_k = 0;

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
            try self.params.embedLookupDec(
                toks,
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
            if (lvl == 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
                if (use_sparse_recall) {
                    const rr = @max(batch_size * meta_stride_top, batch_size * (if (recall_max_elig > 1) recall_max_elig - 1 else 0) * 2 * meta_stride_top);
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
        self.allocHeteroScratchFromArena(&self.scratch_arena, max_stack_rows, false);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_proj_f = cfg.qProjOutDim();
            const gdn_w_f = if (cfg.has_gdn_layers) @max(cfg.gdnConvDim(), cfg.gdnValueDim()) else 0;
            const max_w_f = @max(d_model, @max(q_proj_f, @max(cfg.d_ff, gdn_w_f)));
            const max_elems = @max(
                max_stack_rows * max_w_f,
                @max(max_fwd_chunk_flat, @max(max_fwd_conv_in, batch_size * seq_len * d_0_dec)),
            );
            break :blk self.scratch_arena.allocU16s(max_elems);
        } else null;

        var level_caches: [MAX_LEVELS]BatchedLevelCache = undefined;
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
                .conv_prefixes = self.act_arena.allocFloats(batch_size * n_l * r_l * d_dec),
                .dec_reconstructions = self.act_arena.allocFloats(batch_size * n_child * d_dec),
                .dec_full_cache = null,
                .dec_tail_cache = null,
                .dec_full_in = null,
                .dec_full_out = null,
                .dec_tail_in = null,
                .dec_tail_out = null,
            };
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
                const max_p_w = @max(d_model, @max(cfg.qProjOutDim(), @max(cfg.d_ff, if (cfg.has_gdn_layers) @max(cfg.gdnConvDim(), cfg.gdnValueDim()) else 0)));
                const max_p_bf16 = @max(max_p_rows * max_p_w, max_p_flat);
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
                const max_p_w = @max(d_model, @max(cfg.qProjOutDim(), @max(cfg.d_ff, if (cfg.has_gdn_layers) @max(cfg.gdnConvDim(), cfg.gdnValueDim()) else 0)));
                const max_p_bf16 = @max(max_p_rows * max_p_w, max_p_flat);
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
                        StackConfig.fromPhotonEncoder(cfg, elvl),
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
                try self.batchedStackForwardNoGradGpu(
                    StackConfig.fromPhotonEncoder(cfg, top_lvl),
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
                        StackConfig.fromPhotonDecoder(cfg, top_lvl),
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
                        StackConfig.fromPhotonDecoder(cfg, top_lvl),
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

            level_caches[lvl].enc_stack_cache = try self.batchedStackForwardGpu(
                StackConfig.fromPhotonEncoder(cfg, lvl),
                &self.params.w.levels[lvl].encoder,
                if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                level_caches[lvl].agg_summaries,
                batch_size,
                q_l,
                0,
                level_caches[lvl].enc_states,
                fwd_sub_out,
                fwd_act_bf16,
                do_backward,
            );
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

        // 3b. Lightning Indexer projections (Q_idx, K_idx) & supervision
        const use_lightning_indexer = q_top > 0;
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
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_q.slice, null, iq.slice, total_top, d_idx, d_model);
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_k.slice, null, ik.slice, total_top, d_idx, d_model);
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
        if (use_lightning_indexer and (step_opts.indexer_loss_weight > 0.0 or step_opts.indexer_prose_loss_weight > 0.0)) {
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const d_h_idx: usize = d_idx / h_idx;
            const scale_idx: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_h_idx)));
            const tau_idx: f32 = if (step_opts.indexer_tau > 0.0) step_opts.indexer_tau else 1.0;
            const inv_tau_idx: f32 = 1.0 / tau_idx;
            const iq_data = idx_q_view.?.data;
            const ik_data = idx_k_view.?.data;
            const wh_data = self.params.w.indexer_w_head.data;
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
                        const m_start = if (nt.has_second_span) @min(nt.answer_meta_start, nt.second_span.answer_meta_start) else nt.answer_meta_start;
                        const m_end = if (nt.has_second_span) @max(nt.answer_meta_end, nt.second_span.answer_meta_end) else nt.answer_meta_end;
                        const has_valid_blk = (nt.needle_block_start < elig) or (nt.has_second_span and nt.second_span.needle_block_start < elig);
                        if (g >= m_start and g <= m_end and has_valid_blk) {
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
                        var has_s1 = false;
                        var n_blk1_s: usize = 0;
                        var n_blk1_e: usize = 0;
                        var has_s2 = false;
                        var n_blk2_s: usize = 0;
                        var n_blk2_e: usize = 0;
                        if (nt_opt) |nt| {
                            const m_start = if (nt.has_second_span) @min(nt.answer_meta_start, nt.second_span.answer_meta_start) else nt.answer_meta_start;
                            const m_end = if (nt.has_second_span) @max(nt.answer_meta_end, nt.second_span.answer_meta_end) else nt.answer_meta_end;
                            if (g >= m_start and g <= m_end) {
                                if (nt.needle_block_start < elig) {
                                    has_s1 = true;
                                    n_blk1_s = nt.needle_block_start;
                                    n_blk1_e = @min(nt.needle_block_end, elig - 1);
                                }
                                if (nt.has_second_span and nt.second_span.needle_block_start < elig) {
                                    has_s2 = true;
                                    n_blk2_s = nt.second_span.needle_block_start;
                                    n_blk2_e = @min(nt.second_span.needle_block_end, elig - 1);
                                }
                                is_needle_row = has_s1 or has_s2;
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
                            var n_pos: usize = 0;
                            for (0..elig) |m| {
                                const in1 = has_s1 and (m >= n_blk1_s and m <= n_blk1_e);
                                const in2 = has_s2 and (m >= n_blk2_s and m <= n_blk2_e);
                                if (in1 or in2) n_pos += 1;
                            }
                            const inv_pos: f32 = 1.0 / @as(f32, @floatFromInt(n_pos));
                            var row_ce: f64 = 0.0;
                            for (0..elig) |m| {
                                const in1 = has_s1 and (m >= n_blk1_s and m <= n_blk1_e);
                                const in2 = has_s2 and (m >= n_blk2_s and m <= n_blk2_e);
                                if (in1 or in2) {
                                    tgt_row[m] = inv_pos;
                                    const log_p = @as(f64, @floatCast(score_row[m] * inv_tau_idx)) - log_z;
                                    row_ce += -@as(f64, @floatCast(inv_pos)) * log_p;
                                }
                            }
                            needle_loss_sum += row_ce;
                            row_weight = step_opts.indexer_loss_weight / @as(f32, @floatFromInt(n_needle_rows));

                            const n_sel = photon.ops.selectTopKRecallBlocks(score_row[0..elig], elig, k_blk_eval, tmp_sel);
                            var hit1 = !has_s1;
                            var hit2 = !has_s2;
                            for (tmp_sel[0..n_sel]) |sel_m| {
                                if (has_s1 and sel_m >= n_blk1_s and sel_m <= n_blk1_e) hit1 = true;
                                if (has_s2 and sel_m >= n_blk2_s and sel_m <= n_blk2_e) hit2 = true;
                            }
                            if (hit1 and hit2) needle_hits += 1;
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
                            const g_wh: ?[]f32 = if (mask.lightning_indexer) self.params.g.indexer_w_head.data else null;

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

        var recall_mat_state: ?RecallMaterializeState = null;
        defer if (recall_mat_state) |rms| {
            self.allocator.free(rms.compact_k);
            self.allocator.free(rms.compact_v);
        };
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

            if (lvl == 0) {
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

                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const iq_data = idx_q_view.?.data;
                    const ik_data = idx_k_view.?.data;
                    const wh_data = self.params.w.indexer_w_head.data;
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

                    const kv_dim_r = cfg.n_kv_heads * cfg.head_dim;
                    const compact_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    errdefer self.allocator.free(compact_k);
                    const compact_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    errdefer self.allocator.free(compact_v);
                    const recall_rows = batch_size * recall_max_elig * meta_stride_top;
                    const blk_elems = meta_stride_top * kv_dim_r;
                    for (0..cfg.decLayersAt(0)) |li| {
                        if (cfg.decLayerIsGdn(0, li)) {
                            compact_k[li] = self.act_arena.allocFloats(1);
                            compact_v[li] = self.act_arena.allocFloats(1);
                        } else {
                            compact_k[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                            compact_v[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        }
                    }

                    const halo_blocks = if (recall_max_elig > 1) recall_max_elig - 1 else 0;
                    const span_len = 2 * meta_stride_top;
                    var blk0_cache_opt: ?BatchedStackCache = null;
                    var halo_cache_opt: ?BatchedStackCache = null;

                    if (detach_recall) {
                        const tmp_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(tmp_k);
                        const tmp_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(tmp_v);

                        const blk0_host = try self.allocator.alloc(f32, batch_size * meta_stride_top * d_dec);
                        defer self.allocator.free(blk0_host);
                        for (0..batch_size) |b| {
                            @memcpy(
                                blk0_host[b * meta_stride_top * d_dec ..][0 .. meta_stride_top * d_dec],
                                dec_token_inputs.data[b * seq_len * d_dec ..][0 .. meta_stride_top * d_dec],
                            );
                        }
                        try self.batchedStackForwardNoGradCaptureKvGpu(
                            StackConfig.fromPhotonDecoder(cfg, 0),
                            &self.params.w.levels[0].decoder,
                            if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                            blk0_host,
                            batch_size,
                            meta_stride_top,
                            r_l,
                            null,
                            tmp_k,
                            tmp_v,
                            fwd_sub_out,
                            fwd_act_bf16,
                        );
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) continue;
                            for (0..batch_size) |b| {
                                const dst0 = (b * recall_max_elig) * blk_elems;
                                @memcpy(compact_k[li].data[dst0..][0..blk_elems], tmp_k[li].data[b * blk_elems ..][0..blk_elems]);
                                @memcpy(compact_v[li].data[dst0..][0..blk_elems], tmp_v[li].data[b * blk_elems ..][0..blk_elems]);
                            }
                        }

                        if (halo_blocks > 0) {
                            const halo_host = try self.allocator.alloc(f32, batch_size * halo_blocks * span_len * d_dec);
                            defer self.allocator.free(halo_host);
                            for (0..batch_size) |b| {
                                for (0..halo_blocks) |bi| {
                                    const dst_off = (b * halo_blocks + bi) * span_len * d_dec;
                                    const src_off = (b * seq_len + bi * meta_stride_top) * d_dec;
                                    @memcpy(
                                        halo_host[dst_off .. dst_off + span_len * d_dec],
                                        dec_token_inputs.data[src_off .. src_off + span_len * d_dec],
                                    );
                                }
                            }
                            try self.batchedStackForwardNoGradCaptureKvGpu(
                                StackConfig.fromPhotonDecoder(cfg, 0),
                                &self.params.w.levels[0].decoder,
                                if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                                halo_host,
                                batch_size * halo_blocks,
                                span_len,
                                0,
                                RecallRopeShape{
                                    .num_seqs = batch_size,
                                    .num_blocks = halo_blocks,
                                    .block_len = span_len,
                                    .block_stride = meta_stride_top,
                                    .rope_base = r_l,
                                },
                                tmp_k,
                                tmp_v,
                                fwd_sub_out,
                                fwd_act_bf16,
                            );
                            for (0..cfg.decLayersAt(0)) |li| {
                                if (cfg.decLayerIsGdn(0, li)) continue;
                                for (0..batch_size) |b| {
                                    for (0..halo_blocks) |bi| {
                                        const dst_m = (b * recall_max_elig + (bi + 1)) * blk_elems;
                                        const src_m = ((b * halo_blocks + bi) * 2 + 1) * blk_elems;
                                        @memcpy(compact_k[li].data[dst_m..][0..blk_elems], tmp_k[li].data[src_m..][0..blk_elems]);
                                        @memcpy(compact_v[li].data[dst_m..][0..blk_elems], tmp_v[li].data[src_m..][0..blk_elems]);
                                    }
                                }
                            }
                        }
                    } else {
                        const prev_ckpt = self.checkpoint_activations;
                        self.checkpoint_activations = false;
                        defer self.checkpoint_activations = prev_ckpt;

                        const blk0_embs = self.act_arena.allocFloats(batch_size * meta_stride_top * d_dec);
                        const blk0_out = self.act_arena.allocFloats(batch_size * meta_stride_top * d_dec);
                        for (0..batch_size) |b| {
                            @memcpy(
                                blk0_embs.data[b * meta_stride_top * d_dec ..][0 .. meta_stride_top * d_dec],
                                dec_token_inputs.data[b * seq_len * d_dec ..][0 .. meta_stride_top * d_dec],
                            );
                        }
                        const blk0_cache = try self.batchedStackForwardGpuInternal(
                            StackConfig.fromPhotonDecoder(cfg, 0),
                            &self.params.w.levels[0].decoder,
                            if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                            blk0_embs,
                            batch_size,
                            meta_stride_top,
                            r_l,
                            null,
                            null,
                            null,
                            blk0_out,
                            fwd_sub_out,
                            fwd_act_bf16,
                            do_backward,
                        );
                        blk0_cache_opt = blk0_cache;

                        if (halo_blocks > 0) {
                            const halo_embs = self.act_arena.allocFloats(batch_size * halo_blocks * span_len * d_dec);
                            const halo_out = self.act_arena.allocFloats(batch_size * halo_blocks * span_len * d_dec);
                            for (0..batch_size) |b| {
                                for (0..halo_blocks) |bi| {
                                    const dst_off = (b * halo_blocks + bi) * span_len * d_dec;
                                    const src_off = (b * seq_len + bi * meta_stride_top) * d_dec;
                                    @memcpy(
                                        halo_embs.data[dst_off .. dst_off + span_len * d_dec],
                                        dec_token_inputs.data[src_off .. src_off + span_len * d_dec],
                                    );
                                }
                            }
                            halo_cache_opt = try self.batchedStackForwardGpuInternal(
                                StackConfig.fromPhotonDecoder(cfg, 0),
                                &self.params.w.levels[0].decoder,
                                if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                                halo_embs,
                                batch_size * halo_blocks,
                                span_len,
                                0,
                                null,
                                null,
                                RecallRopeShape{
                                    .num_seqs = batch_size,
                                    .num_blocks = halo_blocks,
                                    .block_len = span_len,
                                    .block_stride = meta_stride_top,
                                    .rope_base = r_l,
                                },
                                halo_out,
                                fwd_sub_out,
                                fwd_act_bf16,
                                do_backward,
                            );
                        }

                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) continue;
                            for (0..batch_size) |b| {
                                const dst0 = (b * recall_max_elig) * blk_elems;
                                @memcpy(compact_k[li].data[dst0..][0..blk_elems], blk0_cache.layers[li].k_rot.data[b * blk_elems ..][0..blk_elems]);
                                @memcpy(compact_v[li].data[dst0..][0..blk_elems], blk0_cache.layers[li].v_buf.data[b * blk_elems ..][0..blk_elems]);
                                if (halo_cache_opt) |hc| {
                                    for (0..halo_blocks) |bi| {
                                        const dst_m = (b * recall_max_elig + (bi + 1)) * blk_elems;
                                        const src_m = ((b * halo_blocks + bi) * 2 + 1) * blk_elems;
                                        @memcpy(compact_k[li].data[dst_m..][0..blk_elems], hc.layers[li].k_rot.data[src_m..][0..blk_elems]);
                                        @memcpy(compact_v[li].data[dst_m..][0..blk_elems], hc.layers[li].v_buf.data[src_m..][0..blk_elems]);
                                    }
                                }
                            }
                        }
                    }

                    recall_mat_state = .{
                        .meta_stride = meta_stride_top,
                        .max_elig_blocks = recall_max_elig,
                        .compact_k = compact_k,
                        .compact_v = compact_v,
                        .blk0_cache = blk0_cache_opt,
                        .halo_cache = halo_cache_opt,
                    };
                    recall_meta_opt = .{
                        .meta_stride = meta_stride_top,
                        .num_metas = recall_num_metas,
                        .max_k = k_blk,
                        .max_elig_blocks = recall_max_elig,
                        .recall_k = recall_mat_state.?.compact_k,
                        .recall_v = recall_mat_state.?.compact_v,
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
                    StackConfig.fromPhotonDecoder(cfg, 0),
                    &self.params.w.levels[0].decoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                    dec_in,
                    batch_size,
                    seq_rows,
                    0,
                    sw,
                    recall_meta_opt,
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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

        // 5. Chunked GPU LM Head + Softmax + CE + KL Loss & LM Head Backward!
        //    Bounds peak logit / d_logits UMA memory to `O(logit_chunk_rows * vocab_size)` even at `T=4096, V=152K`.
        const logits = self.act_arena.allocFloats(logit_chunk_rows * vocab_size);
        self.last_logits_view = if (logit_chunk_rows == total_tok_rows) logits else null;
        const d_logits = self.act_arena.allocFloats(if (do_backward) logit_chunk_rows * vocab_size else 1);
        const row_nll = self.act_arena.allocFloats(total_tok_rows);
        const row_kl = self.act_arena.allocFloats(total_tok_rows);
        const row_weights_view = self.act_arena.allocFloats(total_tok_rows);
        var d_dec_recs: [MAX_LEVELS]SharedView = undefined;
        if (do_backward) {
            d_dec_recs[0] = self.act_arena.allocFloats(total_tok_rows * d_0_dec);
            @memset(d_dec_recs[0].data, 0.0);
        }
        var use_row_weights = false;
        if (step_opts.needle_answer_weight != 1.0 and step_opts.needle_targets != null) {
            @memset(row_weights_view.data, 1.0);
            const nts = step_opts.needle_targets.?;
            for (0..batch_size) |b| {
                if (nts[b]) |nt| {
                    if (nt.answer_tok_end > nt.answer_tok_start) {
                        const s1 = @max(nt.answer_tok_start, @as(usize, 1));
                        const e1 = @min(nt.answer_tok_end, seq_len);
                        for (s1..e1) |p| {
                            row_weights_view.data[b * seq_len + p] = step_opts.needle_answer_weight;
                            use_row_weights = true;
                        }
                    }
                    if (nt.has_second_span and nt.second_span.answer_tok_end > nt.second_span.answer_tok_start) {
                        const s2 = @max(nt.second_span.answer_tok_start, @as(usize, 1));
                        const e2 = @min(nt.second_span.answer_tok_end, seq_len);
                        for (s2..e2) |p| {
                            row_weights_view.data[b * seq_len + p] = step_opts.needle_answer_weight;
                            use_row_weights = true;
                        }
                    }
                }
            }
        }
        const row_weights_slice: ?BufferSlice = if (use_row_weights) row_weights_view.slice else null;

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
            self.scratch_arena.reset();
            const lm_bf16_x: ?SharedU16View = if (use_bf16) self.scratch_arena.allocU16s(logit_chunk_rows * d_0_dec) else null;
            const lm_bf16_dl: ?SharedU16View = if (use_bf16 and do_backward) self.scratch_arena.allocU16s(logit_chunk_rows * vocab_size) else null;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            var c_start: usize = 0;
            while (c_start < total_tok_rows) {
                const c_len = @min(logit_chunk_rows, total_tok_rows - c_start);
                const x_sub = BufferSlice.at(
                    level_caches[0].dec_reconstructions.slice.buffer,
                    level_caches[0].dec_reconstructions.slice.offset + @as(u64, @intCast(c_start * d_0_dec * @sizeOf(f32))),
                );

                if (use_bf16) {
                    const bx = lm_bf16_x.?.slice;
                    try self.train_kernels.encodeCastF32ToBf16(&enc, x_sub, bx, c_len * d_0_dec);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeMatmulBf16Nax(
                        &enc,
                        bx,
                        self.params.w_bf16.?.lm_head.slice,
                        null,
                        logits.slice,
                        c_len,
                        vocab_size,
                        d_0_dec,
                    );
                } else {
                    try self.train_kernels.encodeMatmul(
                        &enc,
                        x_sub,
                        self.params.w.lm_head.slice,
                        null,
                        logits.slice,
                        c_len,
                        vocab_size,
                        d_0_dec,
                    );
                }
                enc.memoryBarrier();

                switch (distill_src) {
                    .online_teacher_logits => |t_logits_slice| {
                        try self.train_kernels.encodeCrossEntropyFullKlChunked(
                            &enc,
                            logits.slice,
                            flat_tokens.slice,
                            t_logits_slice,
                            d_logits.slice,
                            row_nll.slice,
                            row_kl.slice,
                            row_weights_slice,
                            batch_size,
                            seq_len,
                            seq_len,
                            vocab_size,
                            do_backward,
                            scale_ce,
                            scale_kl,
                            inv_tau,
                            c_start,
                            c_len,
                        );
                    },
                    else => {
                        try self.train_kernels.encodeCrossEntropyTopKKlChunked(
                            &enc,
                            logits.slice,
                            flat_tokens.slice,
                            gpu_ids_slice,
                            gpu_probs_slice,
                            d_logits.slice,
                            row_nll.slice,
                            row_kl.slice,
                            row_weights_slice,
                            batch_size,
                            seq_len,
                            seq_len,
                            vocab_size,
                            effective_top_k,
                            do_backward,
                            scale_ce,
                            scale_kl,
                            inv_tau,
                            c_start,
                            c_len,
                        );
                    },
                }

                if (do_backward) {
                    enc.memoryBarrier();
                    const dx_sub = BufferSlice.at(
                        d_dec_recs[0].slice.buffer,
                        d_dec_recs[0].slice.offset + @as(u64, @intCast(c_start * d_0_dec * @sizeOf(f32))),
                    );
                    if (use_bf16) {
                        const b_dl = lm_bf16_dl.?.slice;
                        const bx = lm_bf16_x.?.slice;
                        try self.train_kernels.encodeCastF32ToBf16(&enc, d_logits.slice, b_dl, c_len * vocab_size);
                        enc.memoryBarrier();
                        try self.train_kernels.encodeMatmulGradXBf16Nax(
                            &enc,
                            b_dl,
                            self.params.w_bf16.?.lm_head.slice,
                            dx_sub,
                            c_len,
                            vocab_size,
                            d_0_dec,
                            true,
                        );
                        if (mask.lm_head) {
                            try self.train_kernels.encodeMatmulGradWBf16Nax(
                                &enc,
                                b_dl,
                                bx,
                                self.params.g.lm_head.slice,
                                c_len,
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
                            dx_sub,
                            c_len,
                            vocab_size,
                            d_0_dec,
                            true,
                        );
                        if (mask.lm_head) {
                            try self.train_kernels.encodeMatmulGradW(
                                &enc,
                                d_logits.slice,
                                x_sub,
                                self.params.g.lm_head.slice,
                                c_len,
                                vocab_size,
                                d_0_dec,
                                true,
                            );
                        }
                    }
                }
                if (c_start + c_len < total_tok_rows) {
                    enc.memoryBarrier();
                }
                c_start += c_len;
            }

            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "distill_lm_head_loss");
        }

        // Reduce tiny [B * T] scalar row_nll & row_kl on CPU (only ~1-2K floats!)
        var nll_sum: f64 = 0.0;
        var kl_sum: f64 = 0.0;
        for (0..batch_size) |b| {
            var win_nll_sum: f64 = 0.0;
            for (1..seq_len) |p| {
                const idx = b * seq_len + p;
                const w: f64 = if (use_row_weights) @as(f64, @floatCast(row_weights_view.data[idx])) else 1.0;
                const rn = w * @as(f64, @floatCast(row_nll.data[idx]));
                nll_sum += rn;
                win_nll_sum += rn;
                kl_sum += w * @as(f64, @floatCast(row_kl.data[idx]));
                if (step_opts.out_dec0_hidden) |h_dst| {
                    const dst_row = b * num_targets_per_seq + (p - 1);
                    const src_row = b * seq_len + p;
                    @memcpy(h_dst[dst_row * d_0_dec ..][0..d_0_dec], level_caches[0].dec_reconstructions.data[src_row * d_0_dec ..][0..d_0_dec]);
                }
            }
            if (step_opts.out_per_window_nll) |wn_dst| {
                wn_dst[b] = win_nll_sum / @as(f64, @floatFromInt(num_targets_per_seq));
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

        var d_enc_states: [MAX_LEVELS]SharedView = undefined;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const d_dec = cfg.decoderDimAt(lvl);
            if (lvl > 0) {
                d_dec_recs[lvl] = self.act_arena.allocFloats(batch_size * n_counts[l - 1] * d_dec);
                @memset(d_dec_recs[lvl].data, 0.0);
            }
            d_enc_states[lvl] = self.act_arena.allocFloats(batch_size * q_counts[l] * d_model);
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
        self.dk_pre_scratch = if (cfg.has_qk_norm) self.scratch_arena.allocFloats(max_stack_rows * kv_dim) else null;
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
        self.allocHeteroScratchFromArena(&self.scratch_arena, max_stack_rows, true);
        const q_proj_out_b = cfg.qProjOutDim();
        const gdn_conv_b = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const gdn_val_b = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const gdn_hv_b = if (cfg.has_gdn_layers) cfg.linear_num_value_heads else 0;
        const max_proj_a_b = @max(d_model, @max(q_proj_out_b, @max(cfg.d_ff, @max(gdn_conv_b, gdn_val_b))));
        const max_proj_b_b = @max(d_model, @max(kv_dim, @max(cfg.d_ff, gdn_val_b)));
        const max_proj_c_b = @max(d_model, @max(kv_dim, gdn_hv_b));
        const bf16_a: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(max_stack_rows * max_proj_a_b, @max(max_conv_u, max_chunk_flat)))
        else
            null;
        const bf16_b: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * max_proj_b_b)
        else
            null;
        const bf16_c: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * max_proj_c_b)
        else
            null;
        const bf16_x: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(@max(max_stack_rows * max_proj_a_b, @max(max_conv_u, max_chunk_flat)), batch_size * seq_len * d_0_dec))
        else
            null;

        // B2. Recursive consistency loss L_rec backward (B1 LM head backward already fused into chunked Section 5!)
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

            if (lvl == 0) {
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
                    const d_recall_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    defer self.allocator.free(d_recall_k);
                    const d_recall_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    defer self.allocator.free(d_recall_v);
                    if (detach_recall) {
                        const discard_k = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        const discard_v = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        for (0..cfg.decLayersAt(0)) |li| {
                            d_recall_k[li] = discard_k;
                            d_recall_v[li] = discard_v;
                        }
                    } else {
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) {
                                d_recall_k[li] = self.act_arena.allocFloats(1);
                                d_recall_v[li] = self.act_arena.allocFloats(1);
                            } else {
                                d_recall_k[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                                d_recall_v[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                            }
                        }
                    }

                    try self.batchedStackBackwardGpuInternal(
                        StackConfig.fromPhotonDecoder(cfg, 0),
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        mask.dec_final_norm[0],
                        cache_swa,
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

                    // Backprop d_recall_k, d_recall_v through the dec[1] materializer stack unless detached!
                    if (!detach_recall) {
                        const rms = &(recall_mat_state.?);
                        const blk_elems = rm.meta_stride * kv_dim_r;
                        const blk0_rows = batch_size * rm.meta_stride;
                        const d_blk0_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(d_blk0_k);
                        const d_blk0_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(d_blk0_v);
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) {
                                d_blk0_k[li] = self.act_arena.allocFloats(1);
                                d_blk0_v[li] = self.act_arena.allocFloats(1);
                                continue;
                            }
                            d_blk0_k[li] = self.act_arena.allocFloats(blk0_rows * kv_dim_r);
                            d_blk0_v[li] = self.act_arena.allocFloats(blk0_rows * kv_dim_r);
                            for (0..batch_size) |b| {
                                const src0 = (b * rm.max_elig_blocks) * blk_elems;
                                @memcpy(d_blk0_k[li].data[b * blk_elems ..][0..blk_elems], d_recall_k[li].data[src0..][0..blk_elems]);
                                @memcpy(d_blk0_v[li].data[b * blk_elems ..][0..blk_elems], d_recall_v[li].data[src0..][0..blk_elems]);
                            }
                        }
                        const blk0_d_out = self.act_arena.allocFloats(blk0_rows * d_dec);
                        const blk0_d_in = self.act_arena.allocFloats(blk0_rows * d_dec);
                        @memset(blk0_d_out.data, 0.0);
                        @memset(blk0_d_in.data, 0.0);
                        try self.batchedStackBackwardGpuInternal(
                            StackConfig.fromPhotonDecoder(cfg, 0),
                            &self.params.w.levels[0].decoder,
                            &self.params.g.levels[0].decoder,
                            if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                            mask.dec_layer_mask[0],
                            false,
                            &(rms.blk0_cache.?),
                            d_blk0_k,
                            d_blk0_v,
                            null,
                            null,
                            null,
                            blk0_d_out,
                            blk0_d_in,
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
                            const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. rm.meta_stride * d_dec];
                            const src_rec = blk0_d_in.data[b * rm.meta_stride * d_dec ..][0 .. rm.meta_stride * d_dec];
                            for (dst_tok, src_rec) |*dv_e, sv_e| dv_e.* += sv_e;
                        }
                        if (rms.halo_cache) |*hc| {
                            const halo_blocks = rm.max_elig_blocks - 1;
                            const span_len = 2 * rm.meta_stride;
                            const halo_rows = batch_size * halo_blocks * span_len;
                            const d_halo_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                            defer self.allocator.free(d_halo_k);
                            const d_halo_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                            defer self.allocator.free(d_halo_v);
                            for (0..cfg.decLayersAt(0)) |li| {
                                if (cfg.decLayerIsGdn(0, li)) {
                                    d_halo_k[li] = self.act_arena.allocFloats(1);
                                    d_halo_v[li] = self.act_arena.allocFloats(1);
                                    continue;
                                }
                                d_halo_k[li] = self.act_arena.allocFloats(halo_rows * kv_dim_r);
                                d_halo_v[li] = self.act_arena.allocFloats(halo_rows * kv_dim_r);
                                @memset(d_halo_k[li].data, 0.0);
                                @memset(d_halo_v[li].data, 0.0);
                                for (0..batch_size) |b| {
                                    for (0..halo_blocks) |bi| {
                                        const src_m = (b * rm.max_elig_blocks + (bi + 1)) * blk_elems;
                                        const dst_m = ((b * halo_blocks + bi) * 2 + 1) * blk_elems;
                                        @memcpy(d_halo_k[li].data[dst_m..][0..blk_elems], d_recall_k[li].data[src_m..][0..blk_elems]);
                                        @memcpy(d_halo_v[li].data[dst_m..][0..blk_elems], d_recall_v[li].data[src_m..][0..blk_elems]);
                                    }
                                }
                            }
                            const halo_d_out = self.act_arena.allocFloats(halo_rows * d_dec);
                            const halo_d_in = self.act_arena.allocFloats(halo_rows * d_dec);
                            @memset(halo_d_out.data, 0.0);
                            @memset(halo_d_in.data, 0.0);
                            try self.batchedStackBackwardGpuInternal(
                                StackConfig.fromPhotonDecoder(cfg, 0),
                                &self.params.w.levels[0].decoder,
                                &self.params.g.levels[0].decoder,
                                if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                                mask.dec_layer_mask[0],
                                false,
                                hc,
                                d_halo_k,
                                d_halo_v,
                                null,
                                null,
                                null,
                                halo_d_out,
                                halo_d_in,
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
                                for (0..halo_blocks) |bi| {
                                    const src_off = (b * halo_blocks + bi) * span_len * d_dec;
                                    const dst_off = (b * seq_len + bi * rm.meta_stride) * d_dec;
                                    const dst_tok = d_dec_token_inputs.data[dst_off .. dst_off + span_len * d_dec];
                                    const src_rec = halo_d_in.data[src_off .. src_off + span_len * d_dec];
                                    for (dst_tok, src_rec) |*dv_e, sv_e| dv_e.* += sv_e;
                                }
                            }
                        }
                    }
                } else {
                    try self.batchedStackBackwardGpu(
                        StackConfig.fromPhotonDecoder(cfg, 0),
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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
                try self.train_kernels.encodeMatmulGradW(&enc, diq.slice, level_caches[top_lvl].enc_states.slice, self.params.g.indexer_w_q.slice, total_top, d_idx, d_model, true);
                try self.train_kernels.encodeMatmulGradW(&enc, dik.slice, level_caches[top_lvl].enc_states.slice, self.params.g.indexer_w_k.slice, total_top, d_idx, d_model, true);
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
                try self.train_kernels.encodeMatmulGradX(&enc, diq.slice, self.params.w.indexer_w_q.slice, d_enc_states[top_lvl].slice, total_top, d_idx, d_model, true);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmulGradX(&enc, dik.slice, self.params.w.indexer_w_k.slice, d_enc_states[top_lvl].slice, total_top, d_idx, d_model, true);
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

            try self.batchedStackBackwardGpu(
                StackConfig.fromPhotonEncoder(cfg, lvl),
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
            total_targets += res.valid_targets;
            idx = end;
        }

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

    pub const DetailedEvalResult = struct {
        token_nll: f64,
        perplexity: f64,
        rec_loss: f64,
        total_targets: usize,
    };

    /// Evaluates held-out windows on Metal GPU with per-window NLL recording and optional
    /// final `dec[0]` hidden state capture (for memory-bounded streamed exact KL & top-k evaluation).
    pub fn evalWindowsMetalDetailed(
        self: *MetalDistillEngine,
        windows: []const []const u32,
        loss_cfg: LossConfig,
        eval_batch_size: usize,
        zero_coarse_prefix_lvl0: bool,
        sparse_recall_k_override: ?u32,
        per_window_nll_out: ?[]f64,
        dec0_hidden_out: ?[]f32,
    ) Error!DetailedEvalResult {
        if (windows.len == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const bs = @max(eval_batch_size, 1);
        const seq_len = windows[0].len;
        const targets_per_win = seq_len - 1;
        const d_0_dec = self.config.d0Dec();
        const dummy_mask = TrainableMask{};
        const d_cfg = DistillLossConfig{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .temperature = 1.0,
            .loss_cfg = loss_cfg,
        };

        var total_nll: f64 = 0.0;
        var total_rec: f64 = 0.0;
        var total_targets: usize = 0;

        var idx: usize = 0;
        while (idx < windows.len) {
            const end = @min(idx + bs, windows.len);
            const slice = windows[idx..end];
            const wn_sub: ?[]f64 = if (per_window_nll_out) |pwn| pwn[idx..end] else null;
            const h_sub: ?[]f32 = if (dec0_hidden_out) |hd|
                hd[idx * targets_per_win * d_0_dec .. end * targets_per_win * d_0_dec]
            else
                null;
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
                    .out_per_window_nll = wn_sub,
                    .out_dec0_hidden = h_sub,
                },
            );
            const w_f: f64 = @floatFromInt(res.valid_targets);
            const b_f: f64 = @floatFromInt(slice.len);
            total_nll += res.token_nll * w_f;
            total_rec += res.rec_loss * b_f;
            total_targets += res.valid_targets;
            idx = end;
        }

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
        const recall_max_elig: usize = if (effective_recall_k > 0 and q_counts[num_levels] > 0)
            photon.ops.eligibleRecallBlockCount(recall_num_metas - 1, meta_stride_top, cfg.local_swa_window)
        else
            0;
        const use_sparse_recall = recall_max_elig > 0;

        // include_lm_head = false -> ZERO logits / d_logits / bf16_d_logits GPU memory!
        const detach_recall = !do_backward;
        const use_ckpt = !do_backward;
        self.checkpoint_activations = use_ckpt;
        self.save_layer_h_in = do_backward;
        defer {
            self.checkpoint_activations = false;
            self.save_layer_h_in = true;
        }
        const sizes = try computeRequiredArenaBytesWithRecall(cfg, batch_size, seq_len, 0, use_bf16, false, effective_recall_k, batch_size * seq_len, do_backward, use_ckpt, detach_recall);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes + 4 * batch_size * seq_len * @sizeOf(f32));
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + 2) * cfg.maxStackLayers());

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
            try self.params.embedLookupDec(
                toks,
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
            if (lvl == 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
                if (use_sparse_recall) {
                    const rr = @max(batch_size * meta_stride_top, batch_size * (if (recall_max_elig > 1) recall_max_elig - 1 else 0) * 2 * meta_stride_top);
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
        self.allocHeteroScratchFromArena(&self.scratch_arena, max_stack_rows, false);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_proj_f = cfg.qProjOutDim();
            const gdn_w_f = if (cfg.has_gdn_layers) @max(cfg.gdnConvDim(), cfg.gdnValueDim()) else 0;
            const max_w_f = @max(d_model, @max(q_proj_f, @max(cfg.d_ff, gdn_w_f)));
            const max_elems = @max(
                max_stack_rows * max_w_f,
                @max(max_fwd_chunk_flat, @max(max_fwd_conv_in, batch_size * seq_len * d_0_dec)),
            );
            break :blk self.scratch_arena.allocU16s(max_elems);
        } else null;

        var level_caches: [MAX_LEVELS]BatchedLevelCache = undefined;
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
                .conv_prefixes = self.act_arena.allocFloats(batch_size * n_l * r_l * d_dec),
                .dec_reconstructions = self.act_arena.allocFloats(batch_size * n_child * d_dec),
                .dec_full_cache = null,
                .dec_tail_cache = null,
                .dec_full_in = null,
                .dec_full_out = null,
                .dec_tail_in = null,
                .dec_tail_out = null,
            };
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

            level_caches[lvl].enc_stack_cache = try self.batchedStackForwardGpu(
                StackConfig.fromPhotonEncoder(cfg, lvl),
                &self.params.w.levels[lvl].encoder,
                if (use_bf16) &self.params.w_bf16.?.levels[lvl].encoder else null,
                level_caches[lvl].agg_summaries,
                batch_size,
                q_l,
                0,
                level_caches[lvl].enc_states,
                fwd_sub_out,
                fwd_act_bf16,
                do_backward,
            );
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

        // 3b. Lightning Indexer projections (Q_idx, K_idx) for Stage-0 routing
        const use_lightning_indexer = q_top > 0;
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
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_q.slice, null, iq.slice, total_top, d_idx, d_model);
                try self.train_kernels.encodeMatmul(&enc, level_caches[top_lvl].enc_states.slice, self.params.w.indexer_w_k.slice, null, ik.slice, total_top, d_idx, d_model);
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "stage0_fwd_indexer");
            }
            idx_q_view = iq;
            idx_k_view = ik;
        }

        var recall_mat_state: ?RecallMaterializeState = null;
        defer if (recall_mat_state) |rms| {
            self.allocator.free(rms.compact_k);
            self.allocator.free(rms.compact_v);
        };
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

            if (lvl == 0) {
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

                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    const d_h_idx: usize = d_idx / h_idx;
                    const iq_data = idx_q_view.?.data;
                    const ik_data = idx_k_view.?.data;
                    const wh_data = self.params.w.indexer_w_head.data;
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

                    const kv_dim_r = cfg.n_kv_heads * cfg.head_dim;
                    const compact_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    errdefer self.allocator.free(compact_k);
                    const compact_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    errdefer self.allocator.free(compact_v);
                    const recall_rows = batch_size * recall_max_elig * meta_stride_top;
                    const blk_elems = meta_stride_top * kv_dim_r;
                    for (0..cfg.decLayersAt(0)) |li| {
                        if (cfg.decLayerIsGdn(0, li)) {
                            compact_k[li] = self.act_arena.allocFloats(1);
                            compact_v[li] = self.act_arena.allocFloats(1);
                        } else {
                            compact_k[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                            compact_v[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        }
                    }

                    const halo_blocks = if (recall_max_elig > 1) recall_max_elig - 1 else 0;
                    const span_len = 2 * meta_stride_top;
                    var blk0_cache_opt: ?BatchedStackCache = null;
                    var halo_cache_opt: ?BatchedStackCache = null;

                    if (detach_recall) {
                        const tmp_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(tmp_k);
                        const tmp_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(tmp_v);

                        const blk0_host = try self.allocator.alloc(f32, batch_size * meta_stride_top * d_dec);
                        defer self.allocator.free(blk0_host);
                        for (0..batch_size) |b| {
                            @memcpy(
                                blk0_host[b * meta_stride_top * d_dec ..][0 .. meta_stride_top * d_dec],
                                dec_token_inputs.data[b * seq_len * d_dec ..][0 .. meta_stride_top * d_dec],
                            );
                        }
                        try self.batchedStackForwardNoGradCaptureKvGpu(
                            StackConfig.fromPhotonDecoder(cfg, 0),
                            &self.params.w.levels[0].decoder,
                            if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                            blk0_host,
                            batch_size,
                            meta_stride_top,
                            r_l,
                            null,
                            tmp_k,
                            tmp_v,
                            fwd_sub_out,
                            fwd_act_bf16,
                        );
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) continue;
                            for (0..batch_size) |b| {
                                const dst0 = (b * recall_max_elig) * blk_elems;
                                @memcpy(compact_k[li].data[dst0..][0..blk_elems], tmp_k[li].data[b * blk_elems ..][0..blk_elems]);
                                @memcpy(compact_v[li].data[dst0..][0..blk_elems], tmp_v[li].data[b * blk_elems ..][0..blk_elems]);
                            }
                        }

                        if (halo_blocks > 0) {
                            const halo_host = try self.allocator.alloc(f32, batch_size * halo_blocks * span_len * d_dec);
                            defer self.allocator.free(halo_host);
                            for (0..batch_size) |b| {
                                for (0..halo_blocks) |bi| {
                                    const dst_off = (b * halo_blocks + bi) * span_len * d_dec;
                                    const src_off = (b * seq_len + bi * meta_stride_top) * d_dec;
                                    @memcpy(
                                        halo_host[dst_off .. dst_off + span_len * d_dec],
                                        dec_token_inputs.data[src_off .. src_off + span_len * d_dec],
                                    );
                                }
                            }
                            try self.batchedStackForwardNoGradCaptureKvGpu(
                                StackConfig.fromPhotonDecoder(cfg, 0),
                                &self.params.w.levels[0].decoder,
                                if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                                halo_host,
                                batch_size * halo_blocks,
                                span_len,
                                0,
                                RecallRopeShape{
                                    .num_seqs = batch_size,
                                    .num_blocks = halo_blocks,
                                    .block_len = span_len,
                                    .block_stride = meta_stride_top,
                                    .rope_base = r_l,
                                },
                                tmp_k,
                                tmp_v,
                                fwd_sub_out,
                                fwd_act_bf16,
                            );
                            for (0..cfg.decLayersAt(0)) |li| {
                                if (cfg.decLayerIsGdn(0, li)) continue;
                                for (0..batch_size) |b| {
                                    for (0..halo_blocks) |bi| {
                                        const dst_m = (b * recall_max_elig + (bi + 1)) * blk_elems;
                                        const src_m = ((b * halo_blocks + bi) * 2 + 1) * blk_elems;
                                        @memcpy(compact_k[li].data[dst_m..][0..blk_elems], tmp_k[li].data[src_m..][0..blk_elems]);
                                        @memcpy(compact_v[li].data[dst_m..][0..blk_elems], tmp_v[li].data[src_m..][0..blk_elems]);
                                    }
                                }
                            }
                        }
                    } else {
                        const prev_ckpt = self.checkpoint_activations;
                        self.checkpoint_activations = false;
                        defer self.checkpoint_activations = prev_ckpt;

                        const blk0_embs = self.act_arena.allocFloats(batch_size * meta_stride_top * d_dec);
                        const blk0_out = self.act_arena.allocFloats(batch_size * meta_stride_top * d_dec);
                        for (0..batch_size) |b| {
                            @memcpy(
                                blk0_embs.data[b * meta_stride_top * d_dec ..][0 .. meta_stride_top * d_dec],
                                dec_token_inputs.data[b * seq_len * d_dec ..][0 .. meta_stride_top * d_dec],
                            );
                        }
                        const blk0_cache = try self.batchedStackForwardGpuInternal(
                            StackConfig.fromPhotonDecoder(cfg, 0),
                            &self.params.w.levels[0].decoder,
                            if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                            blk0_embs,
                            batch_size,
                            meta_stride_top,
                            r_l,
                            null,
                            null,
                            null,
                            blk0_out,
                            fwd_sub_out,
                            fwd_act_bf16,
                            do_backward,
                        );
                        blk0_cache_opt = blk0_cache;

                        if (halo_blocks > 0) {
                            const halo_embs = self.act_arena.allocFloats(batch_size * halo_blocks * span_len * d_dec);
                            const halo_out = self.act_arena.allocFloats(batch_size * halo_blocks * span_len * d_dec);
                            for (0..batch_size) |b| {
                                for (0..halo_blocks) |bi| {
                                    const dst_off = (b * halo_blocks + bi) * span_len * d_dec;
                                    const src_off = (b * seq_len + bi * meta_stride_top) * d_dec;
                                    @memcpy(
                                        halo_embs.data[dst_off .. dst_off + span_len * d_dec],
                                        dec_token_inputs.data[src_off .. src_off + span_len * d_dec],
                                    );
                                }
                            }
                            halo_cache_opt = try self.batchedStackForwardGpuInternal(
                                StackConfig.fromPhotonDecoder(cfg, 0),
                                &self.params.w.levels[0].decoder,
                                if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                                halo_embs,
                                batch_size * halo_blocks,
                                span_len,
                                0,
                                null,
                                null,
                                RecallRopeShape{
                                    .num_seqs = batch_size,
                                    .num_blocks = halo_blocks,
                                    .block_len = span_len,
                                    .block_stride = meta_stride_top,
                                    .rope_base = r_l,
                                },
                                halo_out,
                                fwd_sub_out,
                                fwd_act_bf16,
                                do_backward,
                            );
                        }

                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) continue;
                            for (0..batch_size) |b| {
                                const dst0 = (b * recall_max_elig) * blk_elems;
                                @memcpy(compact_k[li].data[dst0..][0..blk_elems], blk0_cache.layers[li].k_rot.data[b * blk_elems ..][0..blk_elems]);
                                @memcpy(compact_v[li].data[dst0..][0..blk_elems], blk0_cache.layers[li].v_buf.data[b * blk_elems ..][0..blk_elems]);
                                if (halo_cache_opt) |hc| {
                                    for (0..halo_blocks) |bi| {
                                        const dst_m = (b * recall_max_elig + (bi + 1)) * blk_elems;
                                        const src_m = ((b * halo_blocks + bi) * 2 + 1) * blk_elems;
                                        @memcpy(compact_k[li].data[dst_m..][0..blk_elems], hc.layers[li].k_rot.data[src_m..][0..blk_elems]);
                                        @memcpy(compact_v[li].data[dst_m..][0..blk_elems], hc.layers[li].v_buf.data[src_m..][0..blk_elems]);
                                    }
                                }
                            }
                        }
                    }

                    recall_mat_state = .{
                        .meta_stride = meta_stride_top,
                        .max_elig_blocks = recall_max_elig,
                        .compact_k = compact_k,
                        .compact_v = compact_v,
                        .blk0_cache = blk0_cache_opt,
                        .halo_cache = halo_cache_opt,
                    };
                    recall_meta_opt = .{
                        .meta_stride = meta_stride_top,
                        .num_metas = recall_num_metas,
                        .max_k = k_blk,
                        .max_elig_blocks = recall_max_elig,
                        .recall_k = recall_mat_state.?.compact_k,
                        .recall_v = recall_mat_state.?.compact_v,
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
                    StackConfig.fromPhotonDecoder(cfg, 0),
                    &self.params.w.levels[0].decoder,
                    if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                    dec_in,
                    batch_size,
                    seq_rows,
                    0,
                    sw,
                    recall_meta_opt,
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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
        self.dk_pre_scratch = if (cfg.has_qk_norm) self.scratch_arena.allocFloats(max_stack_rows * kv_dim) else null;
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
        self.allocHeteroScratchFromArena(&self.scratch_arena, max_stack_rows, true);
        const q_proj_out_b = cfg.qProjOutDim();
        const gdn_conv_b = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const gdn_val_b = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const gdn_hv_b = if (cfg.has_gdn_layers) cfg.linear_num_value_heads else 0;
        const max_proj_a_b = @max(d_model, @max(q_proj_out_b, @max(cfg.d_ff, @max(gdn_conv_b, gdn_val_b))));
        const max_proj_b_b = @max(d_model, @max(kv_dim, @max(cfg.d_ff, gdn_val_b)));
        const max_proj_c_b = @max(d_model, @max(kv_dim, gdn_hv_b));
        const bf16_a: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(max_stack_rows * max_proj_a_b, @max(max_conv_u, max_chunk_flat)))
        else
            null;
        const bf16_b: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * max_proj_b_b)
        else
            null;
        const bf16_c: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(max_stack_rows * max_proj_c_b)
        else
            null;
        const bf16_x: ?SharedU16View = if (use_bf16)
            self.scratch_arena.allocU16s(@max(@max(max_stack_rows * max_proj_a_b, @max(max_conv_u, max_chunk_flat)), batch_size * seq_len * d_0_dec))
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

            if (lvl == 0) {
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
                    const d_recall_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    defer self.allocator.free(d_recall_k);
                    const d_recall_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                    defer self.allocator.free(d_recall_v);
                    if (detach_recall) {
                        const discard_k = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        const discard_v = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                        for (0..cfg.decLayersAt(0)) |li| {
                            d_recall_k[li] = discard_k;
                            d_recall_v[li] = discard_v;
                        }
                    } else {
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) {
                                d_recall_k[li] = self.act_arena.allocFloats(1);
                                d_recall_v[li] = self.act_arena.allocFloats(1);
                            } else {
                                d_recall_k[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                                d_recall_v[li] = self.act_arena.allocFloats(recall_rows * kv_dim_r);
                            }
                        }
                    }

                    try self.batchedStackBackwardGpuInternal(
                        StackConfig.fromPhotonDecoder(cfg, 0),
                        &self.params.w.levels[0].decoder,
                        &self.params.g.levels[0].decoder,
                        if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                        mask.dec_layer_mask[0],
                        mask.dec_final_norm[0],
                        cache_swa,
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

                    // Backprop d_recall_k, d_recall_v through the dec[1] materializer stack unless detached!
                    if (!detach_recall) {
                        const rms = &(recall_mat_state.?);
                        const blk_elems = rm.meta_stride * kv_dim_r;
                        const blk0_rows = batch_size * rm.meta_stride;
                        const d_blk0_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(d_blk0_k);
                        const d_blk0_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                        defer self.allocator.free(d_blk0_v);
                        for (0..cfg.decLayersAt(0)) |li| {
                            if (cfg.decLayerIsGdn(0, li)) {
                                d_blk0_k[li] = self.act_arena.allocFloats(1);
                                d_blk0_v[li] = self.act_arena.allocFloats(1);
                                continue;
                            }
                            d_blk0_k[li] = self.act_arena.allocFloats(blk0_rows * kv_dim_r);
                            d_blk0_v[li] = self.act_arena.allocFloats(blk0_rows * kv_dim_r);
                            for (0..batch_size) |b| {
                                const src0 = (b * rm.max_elig_blocks) * blk_elems;
                                @memcpy(d_blk0_k[li].data[b * blk_elems ..][0..blk_elems], d_recall_k[li].data[src0..][0..blk_elems]);
                                @memcpy(d_blk0_v[li].data[b * blk_elems ..][0..blk_elems], d_recall_v[li].data[src0..][0..blk_elems]);
                            }
                        }
                        const blk0_d_out = self.act_arena.allocFloats(blk0_rows * d_dec);
                        const blk0_d_in = self.act_arena.allocFloats(blk0_rows * d_dec);
                        @memset(blk0_d_out.data, 0.0);
                        @memset(blk0_d_in.data, 0.0);
                        try self.batchedStackBackwardGpuInternal(
                            StackConfig.fromPhotonDecoder(cfg, 0),
                            &self.params.w.levels[0].decoder,
                            &self.params.g.levels[0].decoder,
                            if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                            mask.dec_layer_mask[0],
                            false,
                            &(rms.blk0_cache.?),
                            d_blk0_k,
                            d_blk0_v,
                            null,
                            null,
                            null,
                            blk0_d_out,
                            blk0_d_in,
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
                            const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. rm.meta_stride * d_dec];
                            const src_rec = blk0_d_in.data[b * rm.meta_stride * d_dec ..][0 .. rm.meta_stride * d_dec];
                            for (dst_tok, src_rec) |*dv_e, sv_e| dv_e.* += sv_e;
                        }
                        if (rms.halo_cache) |*hc| {
                            const halo_blocks = rm.max_elig_blocks - 1;
                            const span_len = 2 * rm.meta_stride;
                            const halo_rows = batch_size * halo_blocks * span_len;
                            const d_halo_k = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                            defer self.allocator.free(d_halo_k);
                            const d_halo_v = try self.allocator.alloc(SharedView, cfg.decLayersAt(0));
                            defer self.allocator.free(d_halo_v);
                            for (0..cfg.decLayersAt(0)) |li| {
                                if (cfg.decLayerIsGdn(0, li)) {
                                    d_halo_k[li] = self.act_arena.allocFloats(1);
                                    d_halo_v[li] = self.act_arena.allocFloats(1);
                                    continue;
                                }
                                d_halo_k[li] = self.act_arena.allocFloats(halo_rows * kv_dim_r);
                                d_halo_v[li] = self.act_arena.allocFloats(halo_rows * kv_dim_r);
                                @memset(d_halo_k[li].data, 0.0);
                                @memset(d_halo_v[li].data, 0.0);
                                for (0..batch_size) |b| {
                                    for (0..halo_blocks) |bi| {
                                        const src_m = (b * rm.max_elig_blocks + (bi + 1)) * blk_elems;
                                        const dst_m = ((b * halo_blocks + bi) * 2 + 1) * blk_elems;
                                        @memcpy(d_halo_k[li].data[dst_m..][0..blk_elems], d_recall_k[li].data[src_m..][0..blk_elems]);
                                        @memcpy(d_halo_v[li].data[dst_m..][0..blk_elems], d_recall_v[li].data[src_m..][0..blk_elems]);
                                    }
                                }
                            }
                            const halo_d_out = self.act_arena.allocFloats(halo_rows * d_dec);
                            const halo_d_in = self.act_arena.allocFloats(halo_rows * d_dec);
                            @memset(halo_d_out.data, 0.0);
                            @memset(halo_d_in.data, 0.0);
                            try self.batchedStackBackwardGpuInternal(
                                StackConfig.fromPhotonDecoder(cfg, 0),
                                &self.params.w.levels[0].decoder,
                                &self.params.g.levels[0].decoder,
                                if (use_bf16) &self.params.w_bf16.?.levels[0].decoder else null,
                                mask.dec_layer_mask[0],
                                false,
                                hc,
                                d_halo_k,
                                d_halo_v,
                                null,
                                null,
                                null,
                                halo_d_out,
                                halo_d_in,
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
                                for (0..halo_blocks) |bi| {
                                    const src_off = (b * halo_blocks + bi) * span_len * d_dec;
                                    const dst_off = (b * seq_len + bi * rm.meta_stride) * d_dec;
                                    const dst_tok = d_dec_token_inputs.data[dst_off .. dst_off + span_len * d_dec];
                                    const src_rec = halo_d_in.data[src_off .. src_off + span_len * d_dec];
                                    for (dst_tok, src_rec) |*dv_e, sv_e| dv_e.* += sv_e;
                                }
                            }
                        }
                    }
                } else {
                    try self.batchedStackBackwardGpu(
                        StackConfig.fromPhotonDecoder(cfg, 0),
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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
                        StackConfig.fromPhotonDecoder(cfg, lvl),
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

            try self.batchedStackBackwardGpu(
                StackConfig.fromPhotonEncoder(cfg, lvl),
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
    pub fn collectBatchAdapterInputs(
        self: *MetalDistillEngine,
        batch_tokens: []const []const u32,
        stage: enum { enc1_chunk2_in, enc_top_out, conv1_in, recgen_l1_pair },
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
        self.checkpoint_activations = true;
        self.save_layer_h_in = false;
        defer {
            self.checkpoint_activations = false;
            self.save_layer_h_in = true;
        }
        const sizes = try computeRequiredArenaBytesWithRecall(cfg, batch_size, seq_len, 0, use_bf16, false, 0, 1, false, true, true);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes);
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.scratch_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, (num_levels * 3 + 1) * cfg.maxStackLayers());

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
            if (lvl == 0) {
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
        self.allocHeteroScratchFromArena(&self.scratch_arena, max_stack_rows, false);
        const fwd_act_bf16: ?SharedU16View = if (use_bf16) blk: {
            const q_proj_f = cfg.qProjOutDim();
            const gdn_w_f = if (cfg.has_gdn_layers) @max(cfg.gdnConvDim(), cfg.gdnValueDim()) else 0;
            const max_w_f = @max(d_model, @max(q_proj_f, @max(cfg.d_ff, gdn_w_f)));
            const max_elems = @max(max_stack_rows * max_w_f, max_fwd_chunk_flat);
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

            _ = try self.batchedStackForwardGpu(
                StackConfig.fromPhotonEncoder(cfg, lvl),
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
                StackConfig.fromPhotonDecoder(cfg, lvl),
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
                StackConfig.fromPhotonDecoder(cfg, lvl),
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

        if (stage == .recgen_l1_pair) {
            const q_1 = q_counts[1];
            const half = batch_size * q_1 * d_model;
            @memcpy(out_rows[0..half], enc_states[0].data[0..half]);
            for (0..batch_size) |b| {
                const src = dec2_recs.data[b * n_child * d_model ..][0 .. q_1 * d_model];
                @memcpy(out_rows[half + b * q_1 * d_model ..][0 .. q_1 * d_model], src);
            }
            return;
        }

        // Copy `dec2_recs[b, 1..n_child-1]` (all chunks with prior causal history!)
        const rows_per_seq = n_child - 1;
        for (0..batch_size) |b| {
            const src = dec2_recs.data[(b * n_child + 1) * d_model ..][0 .. rows_per_seq * d_model];
            @memcpy(out_rows[b * rows_per_seq * d_model ..][0 .. rows_per_seq * d_model], src);
        }
    }

    /// Updates the top-level (`num_levels - 1`) chunker projection weight & bias in both FP32 and BF16 GPU views.
    pub fn updateTopChunkerWeights(
        self: *MetalDistillEngine,
        proj_weight: []const f32,
        proj_bias: []const f32,
    ) Error!void {
        const top_lvl = self.config.num_levels - 1;
        const lb_lvl_opt = if (self.params.w_bf16) |*wb| &wb.levels[top_lvl] else null;
        switch (self.params.w.levels[top_lvl].chunker) {
            .rmsnorm_linear => |cw| {
                try copyHostF32ToViews(proj_weight, cw.proj_weight, if (lb_lvl_opt) |lb| lb.chunker_proj_weight else null);
                try copyHostF32ToViews(proj_bias, cw.proj_bias, null);
            },
            .pos_linear => |cw| {
                try copyHostF32ToViews(proj_weight, cw.proj_weight, if (lb_lvl_opt) |lb| lb.chunker_proj_weight else null);
                try copyHostF32ToViews(proj_bias, cw.proj_bias, null);
            },
            .linear => |cw| {
                try copyHostF32ToViews(proj_weight, cw.proj_weight, if (lb_lvl_opt) |lb| lb.chunker_proj_weight else null);
                try copyHostF32ToViews(proj_bias, cw.proj_bias, null);
            },
            .concat => return error.UnsupportedOperation,
        }
    }

    /// Updates a specific `dec[1]` (level 0 decoder) layer's FFN `w_down` weights in both FP32 and BF16 GPU views.
    /// Used by strictly gradient-free analytical macro-block compilation (Phase II P2-G3/P2-G5).
    pub fn updateDec1LayerWDown(
        self: *MetalDistillEngine,
        layer_idx: usize,
        w_down: []const f32,
    ) Error!void {
        const layers = self.params.w.levels[0].decoder.layers;
        if (layer_idx >= layers.len) return error.ShapeMismatch;
        const bf16_view: ?SharedU16View = if (self.params.w_bf16) |*wb|
            wb.levels[0].decoder.layers[layer_idx].w_down
        else
            null;
        try copyHostF32ToViews(w_down, layers[layer_idx].w_down, bf16_view);
    }

    /// Streams backbone weights 1 layer at a time from a HuggingFace safetensors directory directly into
    /// GPU `bf16_arena` (and FP32 1D/trainable tensors) WITHOUT allocating a host FP32 `PhotonWeights`,
    /// alongside compact host adapter weights (`enc_embed`, chunkers, converters, `start_latent`, indexer).
    pub fn uploadStreamingFromSafetensors(
        self: *MetalDistillEngine,
        io: std.Io,
        backbone_spec: StreamingBackboneSpec,
        adapters: StreamingAdapterWeights,
    ) Error!void {
        const cfg = &self.config;
        if (adapters.levels.len != cfg.num_levels) return error.ShapeMismatch;

        var stream = wsp.StreamingSafetensors.openDirPath(self.allocator, io, backbone_spec.hf_dir) catch return error.CheckpointIoFailed;
        defer stream.deinit();

        const prefix: []const u8 = if (backbone_spec.layer_prefix.len > 0)
            backbone_spec.layer_prefix
        else if (stream.findTensor("model.language_model.embed_tokens.weight") != null)
            "model.language_model."
        else
            "model.";

        var name_buf: [256]u8 = undefined;

        // 1. Compact host adapters: enc_embed, start_latent, Lightning Indexer
        if (adapters.enc_embed.len != self.params.w.enc_embed.data.len) return error.ShapeMismatch;
        @memcpy(self.params.w.enc_embed.data, adapters.enc_embed);

        if (self.params.w.start_latent) |sl| {
            if (adapters.start_latent) |src| {
                if (src.len != sl.data.len) return error.ShapeMismatch;
                @memcpy(sl.data, src);
            } else {
                @memset(sl.data, 0.0);
            }
        }
        if (adapters.indexer_w_q.len != self.params.w.indexer_w_q.data.len or
            adapters.indexer_w_k.len != self.params.w.indexer_w_k.data.len or
            adapters.indexer_w_head.len != self.params.w.indexer_w_head.data.len)
        {
            return error.ShapeMismatch;
        }
        @memcpy(self.params.w.indexer_w_q.data, adapters.indexer_w_q);
        @memcpy(self.params.w.indexer_w_k.data, adapters.indexer_w_k);
        @memcpy(self.params.w.indexer_w_head.data, adapters.indexer_w_head);

        // 2. Streaming dec_embed & lm_head directly from safetensors into GPU unified memory
        const emb_key = std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{prefix}) catch return error.TensorNotFound;
        const dec_emb_elems = cfg.vocab_size * cfg.d0Dec();
        try streamLoadHfTensor(
            self.allocator,
            &stream,
            emb_key,
            self.params.w.dec_embed,
            if (self.params.w_bf16) |*b| b.dec_embed else null,
            dec_emb_elems,
            false,
        );

        var lm_key_buf: [256]u8 = undefined;
        const lm_key: []const u8 = if (stream.findTensor("lm_head.weight") != null)
            "lm_head.weight"
        else blk: {
            const pref_lm = std.fmt.bufPrint(&lm_key_buf, "{s}lm_head.weight", .{prefix}) catch return error.TensorNotFound;
            break :blk if (stream.findTensor(pref_lm) != null) pref_lm else emb_key;
        };
        try streamLoadHfTensor(
            self.allocator,
            &stream,
            lm_key,
            self.params.w.lm_head,
            if (self.params.w_bf16) |*b| b.lm_head else null,
            dec_emb_elems,
            false,
        );

        // 3. Per-level adapters + 1-layer-at-a-time backbone streaming for encoders & decoders
        const norm_key = std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{prefix}) catch return error.TensorNotFound;
        for (0..cfg.num_levels) |lvl| {
            const la = &adapters.levels[lvl];
            const lw_lvl = &self.params.w.levels[lvl];
            const lb_lvl_opt: ?*MetalLevelBf16Views = if (self.params.w_bf16) |*b| &b.levels[lvl] else null;

            switch (lw_lvl.chunker) {
                .concat => {},
                .rmsnorm_linear => |cw| {
                    const nw = la.chunker_norm_weight orelse return error.ShapeMismatch;
                    const pw = la.chunker_proj_weight orelse return error.ShapeMismatch;
                    const pb = la.chunker_proj_bias orelse return error.ShapeMismatch;
                    if (nw.len != cw.norm_weight.data.len or pb.len != cw.proj_bias.data.len) return error.ShapeMismatch;
                    @memcpy(cw.norm_weight.data, nw);
                    @memcpy(cw.proj_bias.data, pb);
                    try copyHostF32ToViews(pw, cw.proj_weight, if (lb_lvl_opt) |lb| lb.chunker_proj_weight else null);
                },
                .pos_linear => |cw| {
                    const pe = la.chunker_pos_emb orelse return error.ShapeMismatch;
                    const pw = la.chunker_proj_weight orelse return error.ShapeMismatch;
                    const pb = la.chunker_proj_bias orelse return error.ShapeMismatch;
                    if (pe.len != cw.pos_emb.data.len or pb.len != cw.proj_bias.data.len) return error.ShapeMismatch;
                    @memcpy(cw.pos_emb.data, pe);
                    @memcpy(cw.proj_bias.data, pb);
                    try copyHostF32ToViews(pw, cw.proj_weight, if (lb_lvl_opt) |lb| lb.chunker_proj_weight else null);
                },
                .linear => |cw| {
                    const pw = la.chunker_proj_weight orelse return error.ShapeMismatch;
                    const pb = la.chunker_proj_bias orelse return error.ShapeMismatch;
                    if (pb.len != cw.proj_bias.data.len) return error.ShapeMismatch;
                    @memcpy(cw.proj_bias.data, pb);
                    try copyHostF32ToViews(pw, cw.proj_weight, if (lb_lvl_opt) |lb| lb.chunker_proj_weight else null);
                },
            }

            if (la.converter_bias.len != lw_lvl.converter.bias.data.len) return error.ShapeMismatch;
            @memcpy(lw_lvl.converter.bias.data, la.converter_bias);
            try copyHostF32ToViews(la.converter_weight, lw_lvl.converter.weight, if (lb_lvl_opt) |lb| lb.converter_weight else null);

            try streamUploadStackFromHf(
                self.allocator,
                &stream,
                cfg,
                prefix,
                backbone_spec.fold_plus_one_norms,
                norm_key,
                backbone_spec.enc_teacher_layers[lvl],
                la.enc_final_norm,
                &lw_lvl.encoder,
                if (lb_lvl_opt) |lb| &lb.encoder else null,
            );
            try streamUploadStackFromHf(
                self.allocator,
                &stream,
                cfg,
                prefix,
                backbone_spec.fold_plus_one_norms,
                norm_key,
                backbone_spec.dec_teacher_layers[lvl],
                la.dec_final_norm,
                &lw_lvl.decoder,
                if (lb_lvl_opt) |lb| &lb.decoder else null,
            );
        }

        self.params.zeroAllGrads();
    }

    /// Streams the trained model 1 tensor at a time (in <= 64 MiB row chunks) directly to disk as a
    /// canonical, SHA-256-verified `RFRT v1` `"photon-hierarchical"` checkpoint:
    /// - Reads FP32 master copy when resident, or dequantizes GPU `bf16_arena` on-the-fly for frozen 2D weights.
    /// - Folds attached LoRA adapters (`W += (alpha / r) * B @ A`) on-the-fly if `self.lora_state != null`.
    /// - Packs every `model.schema.isHint8EligibleTensor` 2D projection via `core.quant.packHint8PcCpu` into `DType.hint8_pc`.
    /// - Keeps peak host RAM `< 128 MiB` even for 27B models!
    pub fn exportHint8PcStreaming(
        self: *const MetalDistillEngine,
        allocator: std.mem.Allocator,
        io: std.Io,
        out_path: []const u8,
        provenance_seed: u64,
        max_seq_len: u32,
        hint8_seed: u32,
    ) Error!StreamingExportSummary {
        const cfg = &self.config;
        const meta = generation.configToMeta(cfg, max_seq_len) catch return error.CheckpointIoFailed;
        var manifest = model.schema.generateExpectedManifest(allocator, &meta) catch return error.CheckpointIoFailed;
        defer manifest.deinit();

        const sources = try self.collectStreamingTensorSources(allocator, &manifest);
        defer allocator.free(sources);

        const count = manifest.tensors.len;
        const out_dtypes = try allocator.alloc(core.DType, count);
        defer allocator.free(out_dtypes);
        const out_byte_sizes = try allocator.alloc(u64, count);
        defer allocator.free(out_byte_sizes);
        const rel_offsets = try allocator.alloc(u64, count);
        defer allocator.free(rel_offsets);

        var table_size: u64 = 0;
        var payload_size: u64 = 0;
        var total_params: u64 = 0;
        var hint8_pc_tensors: usize = 0;

        for (manifest.tensors, 0..) |*exp, i| {
            const use_hint8_pc = model.schema.isHint8EligibleTensor(exp.name(), exp.shape);
            const dt: core.DType = if (use_hint8_pc) .hint8_pc else exp.dtype;
            if (use_hint8_pc) hint8_pc_tensors += 1;
            const byte_len_usize = dt.tensorByteSize(exp.shape.slice()) catch return error.CheckpointIoFailed;
            const byte_len: u64 = @intCast(byte_len_usize);
            const numel = exp.shape.numel() catch return error.CheckpointIoFailed;
            total_params += @intCast(numel);

            out_dtypes[i] = dt;
            out_byte_sizes[i] = byte_len;

            const entry_bytes: u64 = 8 + @as(u64, exp.shape.rank) * 8 + 16 + @as(u64, exp.name().len);
            table_size += entry_bytes;
            rel_offsets[i] = payload_size;
            payload_size = model.schema.alignUpU64(payload_size + byte_len, model.schema.PAYLOAD_ALIGNMENT) catch return error.CheckpointIoFailed;
        }

        const has_nope_mask = meta.hasAnyNopeMask();
        const has_hetero = meta.isHeterogeneous();
        const meta_offset: u64 = model.schema.FIXED_HEADER_SIZE;
        const lm_meta_size: u64 = model.schema.META_BASE_SIZE + @as(u64, meta.num_levels) * model.schema.LEVEL_META_SIZE;
        const nope_meta_size: u64 = if (has_nope_mask) @as(u64, meta.num_levels) * model.schema.NOPE_MASK_PER_LEVEL_BYTES else 0;
        const hetero_meta_size: u64 = if (has_hetero)
            model.schema.HETERO_HEADER_SIZE + @as(u64, meta.num_levels) * model.schema.GDN_MASK_PER_LEVEL_BYTES
        else
            0;
        const meta_size: u64 = lm_meta_size + nope_meta_size + hetero_meta_size;
        const table_offset: u64 = meta_offset + meta_size;
        const table_end: u64 = table_offset + table_size;
        const payload_offset: u64 = model.schema.alignUpU64(table_end, model.schema.PAYLOAD_ALIGNMENT) catch return error.CheckpointIoFailed;
        const total_size_u64: u64 = payload_offset + payload_size + model.schema.SHA256_SIZE;

        // Build compact header + metadata + tensor directory + pre-payload alignment padding (< 1 MiB)
        const prefix_len: usize = @intCast(payload_offset);
        const prefix_buf = try allocator.alloc(u8, prefix_len);
        defer allocator.free(prefix_buf);
        @memset(prefix_buf, 0);

        // Section A: Fixed File Header (128 bytes)
        @memcpy(prefix_buf[0..4], &model.schema.MAGIC);
        rftsWriteU32(prefix_buf[4..8], model.schema.FORMAT_VERSION);
        var flags: u32 = 0;
        if (meta.has_qkv_bias) flags |= model.schema.FLAG_HAS_QKV_BIAS;
        if (meta.has_qk_norm) flags |= model.schema.FLAG_HAS_QK_NORM;
        if (has_nope_mask) flags |= model.schema.FLAG_HAS_NOPE_MASK;
        if (meta.use_stride_rope) flags |= model.schema.FLAG_HAS_STRIDE_ROPE;
        if (hint8_pc_tensors > 0) flags |= model.schema.FLAG_HAS_HINT8_WEIGHTS;
        if (has_hetero) flags |= model.schema.FLAG_HAS_HETEROGENEOUS_LAYERS;
        rftsWriteU32(prefix_buf[8..12], flags);
        rftsWriteU32(prefix_buf[12..16], model.schema.FIXED_HEADER_SIZE);
        @memcpy(prefix_buf[16 .. 16 + model.schema.ARCH_TAG.len], model.schema.ARCH_TAG);
        const spec_ver = model.DEFAULT_SPEC_VERSION;
        @memcpy(prefix_buf[48 .. 48 + spec_ver.len], spec_ver);
        rftsWriteU64(prefix_buf[64..72], provenance_seed);
        rftsWriteU64(prefix_buf[72..80], meta_offset);
        rftsWriteU64(prefix_buf[80..88], meta_size);
        rftsWriteU64(prefix_buf[88..96], table_offset);
        rftsWriteU64(prefix_buf[96..104], table_size);
        rftsWriteU64(prefix_buf[104..112], payload_offset);
        rftsWriteU64(prefix_buf[112..120], payload_size);
        rftsWriteU32(prefix_buf[120..124], @intCast(count));
        rftsWriteU32(prefix_buf[124..128], model.schema.PAYLOAD_ALIGNMENT);

        // Section B: Hierarchy Metadata
        const moff: usize = @intCast(meta_offset);
        rftsWriteU32(prefix_buf[moff + 0 ..][0..4], meta.num_levels);
        rftsWriteU32(prefix_buf[moff + 4 ..][0..4], meta.vocab_size);
        rftsWriteU32(prefix_buf[moff + 8 ..][0..4], meta.enc_embed_dim);
        rftsWriteU32(prefix_buf[moff + 12 ..][0..4], meta.dec_embed_dim);
        rftsWriteU32(prefix_buf[moff + 16 ..][0..4], meta.max_seq_len);
        rftsWriteU32(prefix_buf[moff + 20 ..][0..4], @bitCast(meta.rope_theta));
        rftsWriteU32(prefix_buf[moff + 24 ..][0..4], @bitCast(meta.norm_eps));
        prefix_buf[moff + 28] = @intFromEnum(meta.start_latent_mode);
        prefix_buf[moff + 29] = @intFromEnum(meta.dtype);
        prefix_buf[moff + 30] = 0; // non-synthetic trained export
        prefix_buf[moff + 31] = 0;
        rftsWriteU32(prefix_buf[moff + 32 ..][0..4], meta.local_swa_window);
        rftsWriteU32(prefix_buf[moff + 36 ..][0..4], meta.sparse_recall_top_k);
        rftsWriteU32(prefix_buf[moff + 40 ..][0..4], meta.lightning_indexer_dim);
        rftsWriteU32(prefix_buf[moff + 44 ..][0..4], meta.lightning_indexer_heads);

        for (0..meta.num_levels) |lvl| {
            const lm = meta.levels[lvl];
            const loff = moff + model.schema.META_BASE_SIZE + lvl * model.schema.LEVEL_META_SIZE;
            rftsWriteU32(prefix_buf[loff + 0 ..][0..4], lm.chunk_size);
            rftsWriteU32(prefix_buf[loff + 4 ..][0..4], lm.prefix_len);
            rftsWriteU32(prefix_buf[loff + 8 ..][0..4], lm.hidden_dim);
            rftsWriteU32(prefix_buf[loff + 12 ..][0..4], lm.d_ff);
            rftsWriteU32(prefix_buf[loff + 16 ..][0..4], lm.n_heads);
            rftsWriteU32(prefix_buf[loff + 20 ..][0..4], lm.n_kv_heads);
            rftsWriteU32(prefix_buf[loff + 24 ..][0..4], lm.head_dim);
            rftsWriteU32(prefix_buf[loff + 28 ..][0..4], lm.enc_layers);
            rftsWriteU32(prefix_buf[loff + 32 ..][0..4], lm.dec_layers);
            prefix_buf[loff + 36] = @intFromEnum(lm.chunker_type);
        }

        if (has_nope_mask) {
            const noff_base = moff + @as(usize, @intCast(lm_meta_size));
            for (0..meta.num_levels) |lvl| {
                const noff = noff_base + lvl * model.schema.NOPE_MASK_PER_LEVEL_BYTES;
                rftsWriteU64(prefix_buf[noff + 0 ..][0..8], meta.levels[lvl].enc_nope_mask);
                rftsWriteU64(prefix_buf[noff + 8 ..][0..8], meta.levels[lvl].dec_nope_mask);
            }
        }

        if (has_hetero) {
            const hoff = moff + @as(usize, @intCast(lm_meta_size + nope_meta_size));
            prefix_buf[hoff + 0] = if (meta.has_attn_output_gate) 1 else 0;
            prefix_buf[hoff + 1] = if (meta.has_gdn_layers) 1 else 0;
            rftsWriteU32(prefix_buf[hoff + 4 ..][0..4], @bitCast(meta.partial_rotary_factor));
            rftsWriteU32(prefix_buf[hoff + 8 ..][0..4], meta.linear_num_key_heads);
            rftsWriteU32(prefix_buf[hoff + 12 ..][0..4], meta.linear_num_value_heads);
            rftsWriteU32(prefix_buf[hoff + 16 ..][0..4], meta.linear_key_head_dim);
            rftsWriteU32(prefix_buf[hoff + 20 ..][0..4], meta.linear_value_head_dim);
            rftsWriteU32(prefix_buf[hoff + 24 ..][0..4], meta.linear_conv_kernel_dim);
            const mask_base = hoff + model.schema.HETERO_HEADER_SIZE;
            for (0..meta.num_levels) |lvl| {
                const mask_off = mask_base + lvl * model.schema.GDN_MASK_PER_LEVEL_BYTES;
                rftsWriteU64(prefix_buf[mask_off + 0 ..][0..8], meta.levels[lvl].enc_gdn_mask);
                rftsWriteU64(prefix_buf[mask_off + 8 ..][0..8], meta.levels[lvl].dec_gdn_mask);
            }
        }

        // Section C: Tensor Directory Table
        var t_cur: usize = @intCast(table_offset);
        for (manifest.tensors, 0..) |*exp, i| {
            const nm = exp.name();
            std.mem.writeInt(u16, prefix_buf[t_cur..][0..2], @intCast(nm.len), .little);
            prefix_buf[t_cur + 2] = @intFromEnum(out_dtypes[i]);
            prefix_buf[t_cur + 3] = exp.shape.rank;
            rftsWriteU32(prefix_buf[t_cur + 4 ..][0..4], 0);
            t_cur += 8;
            for (exp.shape.slice()) |dim_v| {
                rftsWriteU64(prefix_buf[t_cur..][0..8], @intCast(dim_v));
                t_cur += 8;
            }
            rftsWriteU64(prefix_buf[t_cur..][0..8], rel_offsets[i]);
            rftsWriteU64(prefix_buf[t_cur + 8 ..][0..8], out_byte_sizes[i]);
            t_cur += 16;
            @memcpy(prefix_buf[t_cur .. t_cur + nm.len], nm);
            t_cur += nm.len;
        }
        std.debug.assert(t_cur == @as(usize, @intCast(table_end)));

        // Open atomic temp file and stream Header + Tensors + SHA-256 Trailer
        if (std.fs.path.dirname(out_path)) |parent| {
            if (parent.len > 0) {
                std.Io.Dir.cwd().createDirPath(io, parent) catch return error.CheckpointIoFailed;
            }
        }
        const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{out_path});
        defer allocator.free(tmp_path);

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var file_off: u64 = 0;
        const zero_pad: [model.schema.PAYLOAD_ALIGNMENT]u8 = @splat(0);

        // Single reusable FP32 row-chunk buffer (<= 64 MiB peak host RAM even at 27B!)
        const max_chunk_floats: usize = 16 * 1024 * 1024;
        var chunk_f32: []f32 = &.{};
        defer if (chunk_f32.len > 0) allocator.free(chunk_f32);

        {
            var file = std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true }) catch return error.CheckpointIoFailed;
            errdefer {
                file.close(io);
                std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
            }

            try writePositionalAndHash(file, io, &file_off, &hasher, prefix_buf);

            for (manifest.tensors, 0..) |*exp, i| {
                const src = sources[i];
                const dt = out_dtypes[i];
                const rows = src.rows;
                const cols = src.cols;
                const numel = rows * cols;
                const has_f32_master = (src.f32_data.len == numel);

                if (dt == .hint8_pc) {
                    const rows_per_chunk = @max(@as(usize, 1), @min(rows, max_chunk_floats / @max(cols, 1)));
                    const need_floats = rows_per_chunk * cols;
                    if (chunk_f32.len < need_floats) {
                        if (chunk_f32.len > 0) allocator.free(chunk_f32);
                        chunk_f32 = try allocator.alloc(f32, need_floats);
                    }
                    const scales_bytes = try allocator.alloc(u8, rows * @sizeOf(f32));
                    defer allocator.free(scales_bytes);

                    var r_start: usize = 0;
                    while (r_start < rows) {
                        const r_take = @min(rows_per_chunk, rows - r_start);
                        const elem_off = r_start * cols;
                        const elem_take = r_take * cols;
                        const dst_chunk = chunk_f32[0..elem_take];
                        if (has_f32_master) {
                            @memcpy(dst_chunk, src.f32_data[elem_off .. elem_off + elem_take]);
                        } else {
                            const bsrc = src.bf16_data.?[elem_off .. elem_off + elem_take];
                            for (bsrc, dst_chunk) |bv, *fv| fv.* = bf16ToF32Local(bv);
                        }
                        if (src.lora_proj) |lp| {
                            const ls = self.lora_state.?;
                            lora.MetalLoRAState.foldProjRowsIntoSlice(dst_chunk, r_start, r_take, lp, @intCast(ls.lora_cfg.rank), ls.scale);
                        }
                        const packed_chunk = core.quant.packHint8PcCpu(allocator, dst_chunk, r_take, cols, hint8_seed) catch return error.CheckpointIoFailed;
                        defer allocator.free(packed_chunk);
                        try writePositionalAndHash(file, io, &file_off, &hasher, packed_chunk[0..elem_take]);
                        @memcpy(scales_bytes[r_start * 4 .. (r_start + r_take) * 4], packed_chunk[elem_take .. elem_take + r_take * 4]);
                        r_start += r_take;
                    }
                    try writePositionalAndHash(file, io, &file_off, &hasher, scales_bytes);
                } else {
                    if (has_f32_master and src.lora_proj == null) {
                        try writePositionalAndHash(file, io, &file_off, &hasher, std.mem.sliceAsBytes(src.f32_data));
                    } else {
                        const rows_per_chunk = @max(@as(usize, 1), @min(rows, max_chunk_floats / @max(cols, 1)));
                        const need_floats = rows_per_chunk * cols;
                        if (chunk_f32.len < need_floats) {
                            if (chunk_f32.len > 0) allocator.free(chunk_f32);
                            chunk_f32 = try allocator.alloc(f32, need_floats);
                        }
                        var r_start: usize = 0;
                        while (r_start < rows) {
                            const r_take = @min(rows_per_chunk, rows - r_start);
                            const elem_off = r_start * cols;
                            const elem_take = r_take * cols;
                            const dst_chunk = chunk_f32[0..elem_take];
                            if (has_f32_master) {
                                @memcpy(dst_chunk, src.f32_data[elem_off .. elem_off + elem_take]);
                            } else {
                                const bsrc = src.bf16_data.?[elem_off .. elem_off + elem_take];
                                for (bsrc, dst_chunk) |bv, *fv| fv.* = bf16ToF32Local(bv);
                            }
                            if (src.lora_proj) |lp| {
                                const ls = self.lora_state.?;
                                lora.MetalLoRAState.foldProjRowsIntoSlice(dst_chunk, r_start, r_take, lp, @intCast(ls.lora_cfg.rank), ls.scale);
                            }
                            try writePositionalAndHash(file, io, &file_off, &hasher, std.mem.sliceAsBytes(dst_chunk));
                            r_start += r_take;
                        }
                    }
                }

                // Pad payload to 64-byte alignment matching CheckpointWriter
                const aligned_len = model.schema.alignUpU64(out_byte_sizes[i], model.schema.PAYLOAD_ALIGNMENT) catch return error.CheckpointIoFailed;
                const pad_bytes: usize = @intCast(aligned_len - out_byte_sizes[i]);
                if (pad_bytes > 0) {
                    try writePositionalAndHash(file, io, &file_off, &hasher, zero_pad[0..pad_bytes]);
                }
                _ = exp;
            }

            var sha256: [32]u8 = undefined;
            hasher.final(&sha256);
            try writeBytesPositionalChunked(file, io, &file_off, &sha256);
            std.debug.assert(file_off == total_size_u64);
            file.sync(io) catch return error.CheckpointIoFailed;
            file.close(io);

            std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), out_path, io) catch return error.CheckpointIoFailed;
            return .{
                .byte_size = file_off,
                .total_params = total_params,
                .hint8_pc_tensors = hint8_pc_tensors,
                .sha256 = sha256,
            };
        }
    }

    const StreamingTensorSource = struct {
        f32_data: []const f32,
        bf16_data: ?[]const u16 = null,
        lora_proj: ?*const lora.LoRAProjViews = null,
        rows: usize,
        cols: usize,
    };

    fn appendStackSources(
        list: *std.ArrayList(StreamingTensorSource),
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        d: usize,
        stack_w: *const MetalStackViews,
        stack_bf16_opt: ?*const MetalStackBf16Views,
        stack_lora_opt: ?*const lora.LoRAStackViews,
    ) Error!void {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const gdn_conv = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const gdn_val = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const gdn_hv = cfg.linear_num_value_heads;
        const gdn_dv = cfg.linear_value_head_dim;
        const gdn_ck = cfg.linear_conv_kernel_dim;

        for (stack_w.layers, 0..) |*lw, li| {
            const lb_opt: ?*const MetalLayerBf16Views = if (stack_bf16_opt) |sb| &sb.layers[li] else null;
            const ll_opt: ?*const lora.LoRALayerViews = if (stack_lora_opt) |sl| &sl.layers[li] else null;

            try list.append(allocator, .{ .f32_data = lw.attn_norm.data, .rows = 1, .cols = d });
            if (lw.layer_kind == .linear_attention) {
                const gw = &lw.gdn.?;
                const gb_opt: ?*const MetalGdnLayerBf16Views = if (lb_opt) |lb| &lb.gdn.? else null;
                try list.append(allocator, .{ .f32_data = gw.in_proj_qkv.data, .bf16_data = if (gb_opt) |gb| gb.in_proj_qkv.data else null, .lora_proj = if (ll_opt) |ll| &ll.in_proj_qkv.? else null, .rows = gdn_conv, .cols = d });
                try list.append(allocator, .{ .f32_data = gw.in_proj_z.data, .bf16_data = if (gb_opt) |gb| gb.in_proj_z.data else null, .lora_proj = if (ll_opt) |ll| &ll.in_proj_z.? else null, .rows = gdn_val, .cols = d });
                try list.append(allocator, .{ .f32_data = gw.in_proj_b.data, .bf16_data = if (gb_opt) |gb| gb.in_proj_b.data else null, .rows = gdn_hv, .cols = d });
                try list.append(allocator, .{ .f32_data = gw.in_proj_a.data, .bf16_data = if (gb_opt) |gb| gb.in_proj_a.data else null, .rows = gdn_hv, .cols = d });
                try list.append(allocator, .{ .f32_data = gw.conv1d_weight.data, .rows = gdn_conv, .cols = gdn_ck });
                try list.append(allocator, .{ .f32_data = gw.a_log.data, .rows = 1, .cols = gdn_hv });
                try list.append(allocator, .{ .f32_data = gw.dt_bias.data, .rows = 1, .cols = gdn_hv });
                try list.append(allocator, .{ .f32_data = gw.norm_weight.data, .rows = 1, .cols = gdn_dv });
                try list.append(allocator, .{ .f32_data = gw.out_proj.data, .bf16_data = if (gb_opt) |gb| gb.out_proj.data else null, .lora_proj = if (ll_opt) |ll| &ll.out_proj.? else null, .rows = d, .cols = gdn_val });
            } else {
                try list.append(allocator, .{ .f32_data = lw.w_q.data, .bf16_data = if (lb_opt) |lb| lb.w_q.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_q else null, .rows = q_proj_out, .cols = d });
                try list.append(allocator, .{ .f32_data = lw.w_k.data, .bf16_data = if (lb_opt) |lb| lb.w_k.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_k else null, .rows = kv_dim, .cols = d });
                try list.append(allocator, .{ .f32_data = lw.w_v.data, .bf16_data = if (lb_opt) |lb| lb.w_v.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_v else null, .rows = kv_dim, .cols = d });
                try list.append(allocator, .{ .f32_data = lw.w_o.data, .bf16_data = if (lb_opt) |lb| lb.w_o.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_o else null, .rows = d, .cols = q_dim });
                if (lw.q_bias) |qb| try list.append(allocator, .{ .f32_data = qb.data, .rows = 1, .cols = q_proj_out });
                if (lw.k_bias) |kb| try list.append(allocator, .{ .f32_data = kb.data, .rows = 1, .cols = kv_dim });
                if (lw.v_bias) |vb| try list.append(allocator, .{ .f32_data = vb.data, .rows = 1, .cols = kv_dim });
                if (lw.q_norm) |qn| try list.append(allocator, .{ .f32_data = qn.data, .rows = 1, .cols = cfg.head_dim });
                if (lw.k_norm) |kn| try list.append(allocator, .{ .f32_data = kn.data, .rows = 1, .cols = cfg.head_dim });
            }
            try list.append(allocator, .{ .f32_data = lw.ffn_norm.data, .rows = 1, .cols = d });
            try list.append(allocator, .{ .f32_data = lw.w_gate.data, .bf16_data = if (lb_opt) |lb| lb.w_gate.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_gate else null, .rows = cfg.d_ff, .cols = d });
            try list.append(allocator, .{ .f32_data = lw.w_up.data, .bf16_data = if (lb_opt) |lb| lb.w_up.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_up else null, .rows = cfg.d_ff, .cols = d });
            try list.append(allocator, .{ .f32_data = lw.w_down.data, .bf16_data = if (lb_opt) |lb| lb.w_down.data else null, .lora_proj = if (ll_opt) |ll| &ll.w_down else null, .rows = d, .cols = cfg.d_ff });
        }
        try list.append(allocator, .{ .f32_data = stack_w.final_norm.data, .rows = 1, .cols = d });
    }

    fn collectStreamingTensorSources(
        self: *const MetalDistillEngine,
        allocator: std.mem.Allocator,
        manifest: *const model.ExpectedManifest,
    ) Error![]StreamingTensorSource {
        const cfg = &self.config;
        const w = &self.params.w;
        const wb_opt: ?*const MetalModelBf16Views = if (self.params.w_bf16) |*b| b else null;
        const ls_opt = self.lora_state;

        var list: std.ArrayList(StreamingTensorSource) = .empty;
        errdefer list.deinit(allocator);
        try list.ensureTotalCapacity(allocator, manifest.tensors.len);

        const d_0_dec = cfg.d0Dec();
        try list.append(allocator, .{ .f32_data = w.enc_embed.data, .rows = cfg.vocab_size, .cols = cfg.d_0_enc });
        try list.append(allocator, .{
            .f32_data = w.dec_embed.data,
            .bf16_data = if (wb_opt) |wb| if (wb.dec_embed) |de| de.data else null else null,
            .rows = cfg.vocab_size,
            .cols = d_0_dec,
        });
        try list.append(allocator, .{
            .f32_data = w.lm_head.data,
            .bf16_data = if (wb_opt) |wb| wb.lm_head.data else null,
            .rows = cfg.vocab_size,
            .cols = d_0_dec,
        });
        if (w.start_latent) |sl| {
            try list.append(allocator, .{ .f32_data = sl.data, .rows = 1, .cols = cfg.d_model });
        }
        try list.append(allocator, .{ .f32_data = w.indexer_w_q.data, .rows = @intCast(cfg.lightning_indexer_dim), .cols = cfg.d_model });
        try list.append(allocator, .{ .f32_data = w.indexer_w_k.data, .rows = @intCast(cfg.lightning_indexer_dim), .cols = cfg.d_model });
        try list.append(allocator, .{ .f32_data = w.indexer_w_head.data, .rows = 1, .cols = @intCast(cfg.lightning_indexer_heads) });

        for (0..cfg.num_levels) |lvl| {
            const lw = &w.levels[lvl];
            const lb_opt: ?*const MetalLevelBf16Views = if (wb_opt) |wb| &wb.levels[lvl] else null;
            const ll_opt: ?*const lora.LoRALevelViews = if (ls_opt) |ls| &ls.levels[lvl] else null;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const d_in = cfg.chunkerInputDim(lvl);
            const flat_in = c_l * d_in;
            const d_dec = cfg.decoderDimAt(lvl);

            switch (lw.chunker) {
                .concat => {},
                .rmsnorm_linear => |cw| {
                    try list.append(allocator, .{ .f32_data = cw.norm_weight.data, .rows = 1, .cols = flat_in });
                    try list.append(allocator, .{ .f32_data = cw.proj_weight.data, .bf16_data = if (lb_opt) |lb| if (lb.chunker_proj_weight) |cp| cp.data else null else null, .rows = cfg.d_model, .cols = flat_in });
                    try list.append(allocator, .{ .f32_data = cw.proj_bias.data, .rows = 1, .cols = cfg.d_model });
                },
                .pos_linear => |cw| {
                    try list.append(allocator, .{ .f32_data = cw.pos_emb.data, .rows = c_l, .cols = d_in });
                    try list.append(allocator, .{ .f32_data = cw.proj_weight.data, .bf16_data = if (lb_opt) |lb| if (lb.chunker_proj_weight) |cp| cp.data else null else null, .rows = cfg.d_model, .cols = flat_in });
                    try list.append(allocator, .{ .f32_data = cw.proj_bias.data, .rows = 1, .cols = cfg.d_model });
                },
                .linear => |cw| {
                    try list.append(allocator, .{ .f32_data = cw.proj_weight.data, .bf16_data = if (lb_opt) |lb| if (lb.chunker_proj_weight) |cp| cp.data else null else null, .rows = cfg.d_model, .cols = flat_in });
                    try list.append(allocator, .{ .f32_data = cw.proj_bias.data, .rows = 1, .cols = cfg.d_model });
                },
            }

            try appendStackSources(
                &list,
                allocator,
                cfg,
                cfg.d_model,
                &lw.encoder,
                if (lb_opt) |lb| &lb.encoder else null,
                if (ll_opt) |ll| &ll.encoder else null,
            );

            try list.append(allocator, .{
                .f32_data = lw.converter.weight.data,
                .bf16_data = if (lb_opt) |lb| lb.converter_weight.data else null,
                .rows = r_l * d_dec,
                .cols = cfg.d_model,
            });
            try list.append(allocator, .{ .f32_data = lw.converter.bias.data, .rows = 1, .cols = r_l * d_dec });

            try appendStackSources(
                &list,
                allocator,
                cfg,
                d_dec,
                &lw.decoder,
                if (lb_opt) |lb| &lb.decoder else null,
                if (ll_opt) |ll| &ll.decoder else null,
            );
        }

        if (list.items.len != manifest.tensors.len) return error.CheckpointIoFailed;
        for (list.items, manifest.tensors) |src, *exp| {
            const expected_n = exp.shape.numel() catch return error.CheckpointIoFailed;
            if (src.rows * src.cols != expected_n) return error.CheckpointIoFailed;
            if (src.f32_data.len != expected_n and (src.bf16_data == null or src.bf16_data.?.len != expected_n)) {
                return error.CheckpointIoFailed;
            }
        }
        return list.toOwnedSlice(allocator);
    }
};

// ---------------------------------------------------------------------------
// Zero-Host-FP32 BF16 Streaming Init & Streaming LoRA-Fold HINT8-PC Export
// ---------------------------------------------------------------------------

pub const StreamingBackboneSpec = struct {
    hf_dir: []const u8,
    layer_prefix: []const u8 = "model.", // e.g. "model.language_model." or "model."
    fold_plus_one_norms: bool = true,
    enc_teacher_layers: [photon.MAX_LEVELS][]const usize = @splat(&.{}),
    dec_teacher_layers: [photon.MAX_LEVELS][]const usize = @splat(&.{}),
};

pub const StreamingLevelAdapters = struct {
    chunker_norm_weight: ?[]const f32 = null,
    chunker_pos_emb: ?[]const f32 = null,
    chunker_proj_weight: ?[]const f32 = null,
    chunker_proj_bias: ?[]const f32 = null,
    converter_weight: []const f32,
    converter_bias: []const f32,
    enc_final_norm: ?[]const f32 = null,
    dec_final_norm: ?[]const f32 = null,
};

pub const StreamingAdapterWeights = struct {
    enc_embed: []const f32,
    start_latent: ?[]const f32 = null,
    indexer_w_q: []const f32,
    indexer_w_k: []const f32,
    indexer_w_head: []const f32,
    levels: []const StreamingLevelAdapters,
};

pub const StreamingExportSummary = struct {
    byte_size: u64,
    total_params: u64,
    hint8_pc_tensors: usize,
    sha256: [32]u8,
};

inline fn f32ToBf16Local(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

inline fn bf16ToF32Local(val: u16) f32 {
    return @bitCast(@as(u32, val) << 16);
}

fn copyHostF32ToViews(src: []const f32, f32_dst: SharedView, bf16_dst_opt: ?SharedU16View) Error!void {
    if (f32_dst.data.len == src.len) {
        @memcpy(f32_dst.data, src);
    }
    if (bf16_dst_opt) |bd| {
        if (bd.data.len != src.len) return error.ShapeMismatch;
        for (src, bd.data) |v, *b| b.* = f32ToBf16Local(v);
    } else if (f32_dst.data.len != src.len) {
        return error.ShapeMismatch;
    }
}

fn streamLoadHfTensor(
    allocator: std.mem.Allocator,
    stream: *const wsp.StreamingSafetensors,
    name: []const u8,
    f32_dst: SharedView,
    bf16_dst_opt: ?SharedU16View,
    expected_elems: usize,
    fold_plus_one: bool,
) Error!void {
    const loc = stream.findTensor(name) orelse return error.TensorNotFound;
    if (loc.num_elements != expected_elems) return error.ShapeMismatch;
    if (expected_elems == 0) return;

    const has_f32 = (f32_dst.data.len == expected_elems);
    const has_bf16 = (bf16_dst_opt != null and bf16_dst_opt.?.data.len == expected_elems);
    if (!has_f32 and !has_bf16) return error.ShapeMismatch;

    if (has_f32) {
        stream.readTensorAsF32(name, f32_dst.data) catch return error.CheckpointIoFailed;
        if (fold_plus_one) {
            for (f32_dst.data) |*v| v.* += 1.0;
        }
        if (has_bf16) {
            const bd = bf16_dst_opt.?.data;
            for (f32_dst.data, bd) |v, *b| b.* = f32ToBf16Local(v);
        }
        return;
    }

    // Zero-Host-FP32 fast path: frozen 2D weight lives ONLY in GPU bf16_arena!
    const bd = bf16_dst_opt.?.data;
    if (loc.dtype == .bf16 and !fold_plus_one) {
        const file = stream.shard_files[loc.shard_idx];
        const dst_bytes = std.mem.sliceAsBytes(bd);
        const chunk_max: usize = 64 * 1024 * 1024;
        var done: usize = 0;
        while (done < dst_bytes.len) {
            const take = @min(chunk_max, dst_bytes.len - done);
            const n = try file.readPositionalAll(stream.io, dst_bytes[done .. done + take], loc.file_offset + @as(u64, @intCast(done)));
            if (n != take) return error.CheckpointIoFailed;
            done += take;
        }
        return;
    }

    // Streaming chunk conversion for F16/F32 safetensors or +1 norm folding (<= 8 MiB host scratch)
    const chunk_elems: usize = 2 * 1024 * 1024;
    const f32_chunk = try allocator.alloc(f32, @min(expected_elems, chunk_elems));
    defer allocator.free(f32_chunk);
    var done: usize = 0;
    while (done < expected_elems) {
        const take = @min(chunk_elems, expected_elems - done);
        stream.readTensorSliceAsF32(name, done, f32_chunk[0..take]) catch return error.CheckpointIoFailed;
        if (fold_plus_one) {
            for (f32_chunk[0..take], bd[done .. done + take]) |v, *b| b.* = f32ToBf16Local(v + 1.0);
        } else {
            for (f32_chunk[0..take], bd[done .. done + take]) |v, *b| b.* = f32ToBf16Local(v);
        }
        done += take;
    }
}

fn streamUploadStackFromHf(
    allocator: std.mem.Allocator,
    stream: *const wsp.StreamingSafetensors,
    cfg: *const PhotonConfig,
    prefix: []const u8,
    fold_plus_one_norms: bool,
    norm_key: []const u8,
    teacher_layers: []const usize,
    final_norm_override: ?[]const f32,
    stack_w: *MetalStackViews,
    stack_bf16_opt: ?*MetalStackBf16Views,
) Error!void {
    if (teacher_layers.len != stack_w.layers.len) return error.ShapeMismatch;
    const d = stack_w.final_norm.data.len;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const gdn_conv = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
    const gdn_val = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
    const gdn_hv = cfg.linear_num_value_heads;
    const gdn_dv = cfg.linear_value_head_dim;
    const gdn_ck = cfg.linear_conv_kernel_dim;

    var key_buf: [256]u8 = undefined;
    for (stack_w.layers, 0..) |*lw, li| {
        const tl = teacher_layers[li];
        const lb_opt: ?*MetalLayerBf16Views = if (stack_bf16_opt) |sb| &sb.layers[li] else null;

        try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.attn_norm, null, d, fold_plus_one_norms);
        try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.ffn_norm, null, d, fold_plus_one_norms);

        try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_gate, if (lb_opt) |lb| lb.w_gate else null, cfg.d_ff * d, false);
        try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_up, if (lb_opt) |lb| lb.w_up else null, cfg.d_ff * d, false);
        try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_down, if (lb_opt) |lb| lb.w_down else null, d * cfg.d_ff, false);

        if (lw.layer_kind == .linear_attention) {
            const gw = &lw.gdn.?;
            const gb_opt: ?*MetalGdnLayerBf16Views = if (lb_opt) |lb| &lb.gdn.? else null;
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.in_proj_qkv, if (gb_opt) |gb| gb.in_proj_qkv else null, gdn_conv * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.in_proj_z, if (gb_opt) |gb| gb.in_proj_z else null, gdn_val * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.in_proj_b, if (gb_opt) |gb| gb.in_proj_b else null, gdn_hv * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.in_proj_a, if (gb_opt) |gb| gb.in_proj_a else null, gdn_hv * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.out_proj, if (gb_opt) |gb| gb.out_proj else null, d * gdn_val, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.conv1d_weight, null, gdn_conv * gdn_ck, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.A_log", .{ prefix, tl }) catch return error.TensorNotFound, gw.a_log, null, gdn_hv, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, tl }) catch return error.TensorNotFound, gw.dt_bias, null, gdn_hv, false);
            // CRITICAL: Qwen3.5/3.8 linear_attn.norm.weight uses standard RMSNorm (NO +1 fold!).
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, tl }) catch return error.TensorNotFound, gw.norm_weight, null, gdn_dv, false);
        } else {
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_q, if (lb_opt) |lb| lb.w_q else null, q_proj_out * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_k, if (lb_opt) |lb| lb.w_k else null, kv_dim * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_v, if (lb_opt) |lb| lb.w_v else null, kv_dim * d, false);
            try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, tl }) catch return error.TensorNotFound, lw.w_o, if (lb_opt) |lb| lb.w_o else null, d * q_dim, false);
            if (lw.q_bias) |qb| {
                const k = std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.q_proj.bias", .{ prefix, tl }) catch return error.TensorNotFound;
                if (stream.findTensor(k) != null) try streamLoadHfTensor(allocator, stream, k, qb, null, q_proj_out, false) else @memset(qb.data, 0.0);
            }
            if (lw.k_bias) |kb| {
                const k = std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.k_proj.bias", .{ prefix, tl }) catch return error.TensorNotFound;
                if (stream.findTensor(k) != null) try streamLoadHfTensor(allocator, stream, k, kb, null, kv_dim, false) else @memset(kb.data, 0.0);
            }
            if (lw.v_bias) |vb| {
                const k = std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.v_proj.bias", .{ prefix, tl }) catch return error.TensorNotFound;
                if (stream.findTensor(k) != null) try streamLoadHfTensor(allocator, stream, k, vb, null, kv_dim, false) else @memset(vb.data, 0.0);
            }
            if (lw.q_norm) |qn| {
                try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, tl }) catch return error.TensorNotFound, qn, null, cfg.head_dim, fold_plus_one_norms);
            }
            if (lw.k_norm) |kn| {
                try streamLoadHfTensor(allocator, stream, std.fmt.bufPrint(&key_buf, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, tl }) catch return error.TensorNotFound, kn, null, cfg.head_dim, fold_plus_one_norms);
            }
        }
    }

    if (final_norm_override) |fn_ovr| {
        if (fn_ovr.len != d) return error.ShapeMismatch;
        @memcpy(stack_w.final_norm.data, fn_ovr);
    } else {
        try streamLoadHfTensor(allocator, stream, norm_key, stack_w.final_norm, null, d, fold_plus_one_norms);
    }
}

fn writePositionalAndHash(
    file: std.Io.File,
    io: std.Io,
    offset: *u64,
    hasher: *std.crypto.hash.sha2.Sha256,
    bytes: []const u8,
) Error!void {
    if (bytes.len == 0) return;
    hasher.update(bytes);
    try writeBytesPositionalChunked(file, io, offset, bytes);
}

// ---------------------------------------------------------------------------
// Resumable Training State Sidecar (`RFTS` v1) & Atomic Checkpointing
// ---------------------------------------------------------------------------

pub const RFTS_MAGIC: [4]u8 = .{ 'R', 'F', 'T', 'S' };
pub const RFTS_VERSION: u32 = 1;
pub const RFTS_HEADER_BYTES: usize = 128;
pub const RFTS_TRAILER_BYTES: usize = 32;

fn rftsWriteU32(dst: []u8, val: u32) void {
    std.mem.writeInt(u32, dst[0..4], val, .little);
}

fn rftsWriteU64(dst: []u8, val: u64) void {
    std.mem.writeInt(u64, dst[0..8], val, .little);
}

fn rftsReadU32(src: []const u8) u32 {
    return std.mem.readInt(u32, src[0..4], .little);
}

fn rftsReadU64(src: []const u8) u64 {
    return std.mem.readInt(u64, src[0..8], .little);
}

fn writeBytesPositionalChunked(file: std.Io.File, io: std.Io, offset: *u64, bytes: []const u8) Error!void {
    const chunk_max: usize = 64 * 1024 * 1024;
    var sent: usize = 0;
    while (sent < bytes.len) {
        const take: usize = @min(bytes.len - sent, chunk_max);
        file.writePositionalAll(io, bytes[sent .. sent + take], offset.*) catch return error.CheckpointIoFailed;
        sent += take;
        offset.* += @intCast(take);
    }
}

fn readBytesPositionalChunked(file: std.Io.File, io: std.Io, offset: *u64, dst: []u8) Error!void {
    const chunk_max: usize = 64 * 1024 * 1024;
    var got: usize = 0;
    while (got < dst.len) {
        const take: usize = @min(dst.len - got, chunk_max);
        const n = file.readPositionalAll(io, dst[got .. got + take], offset.*) catch return error.CheckpointIoFailed;
        if (n != take) return error.CorruptTrainingState;
        got += take;
        offset.* += @intCast(take);
    }
}

fn computeTrainingLayoutHash(
    cfg: *const PhotonConfig,
    opt: *const MetalDiffAdamW,
    ema_bytes: u64,
    lora_w_bytes: u64,
) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf8: [8]u8 = undefined;
    var buf4: [4]u8 = undefined;

    const scalars = [_]u64{
        @intCast(cfg.num_levels),
        @intCast(cfg.vocab_size),
        @intCast(cfg.d_0_enc),
        @intCast(cfg.d_model),
        @intCast(cfg.d0Dec()),
        @intCast(cfg.d_ff),
        @intCast(cfg.n_heads),
        @intCast(cfg.n_kv_heads),
        @intCast(cfg.head_dim),
        @intCast(opt.entries.len),
        @intCast(opt.m_arena.cursor),
        @intCast(opt.v_arena.cursor),
        ema_bytes,
        lora_w_bytes,
    };
    for (scalars) |v| {
        std.mem.writeInt(u64, &buf8, v, .little);
        hasher.update(&buf8);
    }
    for (0..cfg.num_levels) |lvl| {
        const lvals = [_]u64{
            @intCast(cfg.chunk_sizes[lvl]),
            @intCast(cfg.prefix_lens[lvl]),
            @intCast(cfg.encLayersAt(lvl)),
            @intCast(cfg.decLayersAt(lvl)),
        };
        for (lvals) |v| {
            std.mem.writeInt(u64, &buf8, v, .little);
            hasher.update(&buf8);
        }
    }
    if (cfg.isHeterogeneous()) {
        const hetero_vals = [_]u64{
            if (cfg.has_attn_output_gate) 1 else 0,
            @as(u32, @bitCast(cfg.partial_rotary_factor)),
            if (cfg.has_gdn_layers) 1 else 0,
            @intCast(cfg.linear_num_key_heads),
            @intCast(cfg.linear_num_value_heads),
            @intCast(cfg.linear_key_head_dim),
            @intCast(cfg.linear_value_head_dim),
            @intCast(cfg.linear_conv_kernel_dim),
        };
        for (hetero_vals) |v| {
            std.mem.writeInt(u64, &buf8, v, .little);
            hasher.update(&buf8);
        }
        for (0..cfg.num_levels) |lvl| {
            std.mem.writeInt(u64, &buf8, cfg.enc_gdn_mask[lvl], .little);
            hasher.update(&buf8);
            std.mem.writeInt(u64, &buf8, cfg.dec_gdn_mask[lvl], .little);
            hasher.update(&buf8);
        }
    }
    for (opt.entries) |e| {
        std.mem.writeInt(u64, &buf8, @intCast(e.param.data.len), .little);
        hasher.update(&buf8);
        std.mem.writeInt(u32, &buf4, @bitCast(e.lr_scale), .little);
        hasher.update(&buf4);
        const dflag = [_]u8{if (e.decay) 1 else 0};
        hasher.update(&dflag);
    }
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

const TrainingScalarState = struct {
    step_count: usize,
    total_steps: usize,
    tokens_processed: u64,
    rng_state: u64,
    dataset_cursor: u64,
    best_val_nll: f64,
};

fn saveAtomicBytesFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, bytes: []const u8) Error!void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) {
            std.Io.Dir.cwd().createDirPath(io, parent) catch return error.CheckpointIoFailed;
        }
    }
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{path});
    defer allocator.free(tmp_path);

    {
        var file = std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true }) catch return error.CheckpointIoFailed;
        errdefer {
            file.close(io);
            std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        }
        var off: u64 = 0;
        try writeBytesPositionalChunked(file, io, &off, bytes);
        file.sync(io) catch return error.CheckpointIoFailed;
        file.close(io);
    }
    std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io) catch return error.CheckpointIoFailed;
}

fn saveAtomicRfrtCheckpoint(
    allocator: std.mem.Allocator,
    io: std.Io,
    weights: *const PhotonWeights,
    path: []const u8,
    provenance_seed: u64,
    max_seq_len: u32,
) Error!void {
    const bytes = generation.saveWeightsToBytes(allocator, weights, .{
        .provenance_seed = provenance_seed,
        .max_seq_len = max_seq_len,
    }) catch return error.CheckpointIoFailed;
    defer allocator.free(bytes);

    var reader = model.CheckpointReader.openBorrowed(allocator, bytes) catch return error.CheckpointIoFailed;
    reader.deinit();

    try saveAtomicBytesFile(allocator, io, path, bytes);
}

fn saveTrainingStateAtomic(
    allocator: std.mem.Allocator,
    io: std.Io,
    state_path: []const u8,
    cfg: *const PhotonConfig,
    opt: *const MetalDiffAdamW,
    ema_opt: ?*const EmaLowerEncoder,
    lora_opt: ?*const lora.MetalLoRAState,
    scalars: TrainingScalarState,
) Error!void {
    const m_slice: []const u8 = opt.m_arena.base_bytes[0..opt.m_arena.cursor];
    const v_slice: []const u8 = opt.v_arena.base_bytes[0..opt.v_arena.cursor];
    const ema_slice: []const u8 = if (ema_opt) |e| e.weight_arena.base_bytes[0..e.weight_arena.cursor] else &.{};
    const lora_slices = if (lora_opt) |ls| ls.stateByteSlices() else lora.MetalLoRAState.StateBytesConst{};

    const layout_hash = computeTrainingLayoutHash(cfg, opt, @intCast(ema_slice.len), @intCast(lora_slices.w.len));

    var header: [RFTS_HEADER_BYTES]u8 = @splat(0);
    @memcpy(header[0..4], &RFTS_MAGIC);
    rftsWriteU32(header[4..8], RFTS_VERSION);
    rftsWriteU64(header[8..16], @intCast(scalars.step_count));
    rftsWriteU64(header[16..24], @intCast(scalars.total_steps));
    rftsWriteU64(header[24..32], scalars.tokens_processed);
    rftsWriteU64(header[32..40], scalars.rng_state);
    rftsWriteU64(header[40..48], scalars.dataset_cursor);
    rftsWriteU64(header[48..56], @bitCast(scalars.best_val_nll));
    rftsWriteU64(header[56..64], @intCast(m_slice.len));
    rftsWriteU64(header[64..72], @intCast(v_slice.len));
    rftsWriteU64(header[72..80], @intCast(ema_slice.len));
    rftsWriteU64(header[80..88], @intCast(lora_slices.w.len));
    rftsWriteU64(header[88..96], 0);
    @memcpy(header[96..128], &layout_hash);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(&header);
    hasher.update(m_slice);
    hasher.update(v_slice);
    hasher.update(ema_slice);
    hasher.update(lora_slices.w);
    hasher.update(lora_slices.m);
    hasher.update(lora_slices.v);
    var trailer: [RFTS_TRAILER_BYTES]u8 = undefined;
    hasher.final(&trailer);

    if (std.fs.path.dirname(state_path)) |parent| {
        if (parent.len > 0) {
            std.Io.Dir.cwd().createDirPath(io, parent) catch return error.CheckpointIoFailed;
        }
    }
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{state_path});
    defer allocator.free(tmp_path);

    {
        var file = std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true }) catch return error.CheckpointIoFailed;
        errdefer {
            file.close(io);
            std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        }
        var off: u64 = 0;
        try writeBytesPositionalChunked(file, io, &off, &header);
        try writeBytesPositionalChunked(file, io, &off, m_slice);
        try writeBytesPositionalChunked(file, io, &off, v_slice);
        try writeBytesPositionalChunked(file, io, &off, ema_slice);
        try writeBytesPositionalChunked(file, io, &off, lora_slices.w);
        try writeBytesPositionalChunked(file, io, &off, lora_slices.m);
        try writeBytesPositionalChunked(file, io, &off, lora_slices.v);
        try writeBytesPositionalChunked(file, io, &off, &trailer);
        file.sync(io) catch return error.CheckpointIoFailed;
        file.close(io);
    }
    std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), state_path, io) catch return error.CheckpointIoFailed;
}

fn loadTrainingStateFile(
    io: std.Io,
    state_path: []const u8,
    cfg: *const PhotonConfig,
    opt: *MetalDiffAdamW,
    ema_opt: ?*EmaLowerEncoder,
    lora_opt: ?*lora.MetalLoRAState,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    profiler: ?*Profiler,
) Error!TrainingScalarState {
    var file = std.Io.Dir.cwd().openFile(io, state_path, .{ .mode = .read_only }) catch return error.CheckpointIoFailed;
    defer file.close(io);

    const stat = file.stat(io) catch return error.CheckpointIoFailed;
    if (stat.size < RFTS_HEADER_BYTES + RFTS_TRAILER_BYTES) return error.CorruptTrainingState;

    var off: u64 = 0;
    var header: [RFTS_HEADER_BYTES]u8 = undefined;
    try readBytesPositionalChunked(file, io, &off, &header);

    if (!std.mem.eql(u8, header[0..4], &RFTS_MAGIC)) return error.CorruptTrainingState;
    if (rftsReadU32(header[4..8]) != RFTS_VERSION) return error.CorruptTrainingState;

    const step_count: usize = @intCast(rftsReadU64(header[8..16]));
    const total_steps: usize = @intCast(rftsReadU64(header[16..24]));
    const tokens_processed = rftsReadU64(header[24..32]);
    const rng_state = rftsReadU64(header[32..40]);
    const dataset_cursor = rftsReadU64(header[40..48]);
    const best_val_nll: f64 = @bitCast(rftsReadU64(header[48..56]));
    const m_bytes = rftsReadU64(header[56..64]);
    const v_bytes = rftsReadU64(header[64..72]);
    const ema_bytes = rftsReadU64(header[72..80]);
    const lora_w_bytes = rftsReadU64(header[80..88]);
    const reserved = rftsReadU64(header[88..96]);
    if (reserved != 0) return error.CorruptTrainingState;

    const m_dst: []u8 = opt.m_arena.base_bytes[0..opt.m_arena.cursor];
    const v_dst: []u8 = opt.v_arena.base_bytes[0..opt.v_arena.cursor];
    const ema_dst: []u8 = if (ema_opt) |e| e.weight_arena.base_bytes[0..e.weight_arena.cursor] else &.{};
    const lora_dst = if (lora_opt) |ls| ls.stateByteSlicesMut() else lora.MetalLoRAState.StateBytesMut{};

    const expected_layout_hash = computeTrainingLayoutHash(cfg, opt, @intCast(ema_dst.len), @intCast(lora_dst.w.len));
    if (!std.mem.eql(u8, header[96..128], &expected_layout_hash) or
        m_bytes != m_dst.len or v_bytes != v_dst.len or
        ema_bytes != ema_dst.len or lora_w_bytes != lora_dst.w.len)
    {
        return error.IncompatibleTrainingState;
    }

    const expected_size: u64 = RFTS_HEADER_BYTES + m_bytes + v_bytes + ema_bytes +
        @as(u64, @intCast(lora_dst.w.len + lora_dst.m.len + lora_dst.v.len)) + RFTS_TRAILER_BYTES;
    if (stat.size != expected_size) return error.CorruptTrainingState;

    try readBytesPositionalChunked(file, io, &off, m_dst);
    try readBytesPositionalChunked(file, io, &off, v_dst);
    try readBytesPositionalChunked(file, io, &off, ema_dst);
    try readBytesPositionalChunked(file, io, &off, lora_dst.w);
    try readBytesPositionalChunked(file, io, &off, lora_dst.m);
    try readBytesPositionalChunked(file, io, &off, lora_dst.v);

    var expected_trailer: [RFTS_TRAILER_BYTES]u8 = undefined;
    try readBytesPositionalChunked(file, io, &off, &expected_trailer);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(&header);
    hasher.update(m_dst);
    hasher.update(v_dst);
    hasher.update(ema_dst);
    hasher.update(lora_dst.w);
    hasher.update(lora_dst.m);
    hasher.update(lora_dst.v);
    var actual_trailer: [RFTS_TRAILER_BYTES]u8 = undefined;
    hasher.final(&actual_trailer);
    if (!std.mem.eql(u8, &actual_trailer, &expected_trailer)) {
        return error.TrainingStateChecksumMismatch;
    }

    if (ema_opt) |e| {
        try e.syncBf16(device, train_kernels, profiler);
    }

    return .{
        .step_count = step_count,
        .total_steps = total_steps,
        .tokens_processed = tokens_processed,
        .rng_state = rng_state,
        .dataset_cursor = dataset_cursor,
        .best_val_nll = best_val_nll,
    };
}

// ---------------------------------------------------------------------------
// High-Level Metal GPU Distillation Loop (Supports Online GPU Teacher & Top-K Cache)
// ---------------------------------------------------------------------------

pub const MetalDistillConfig = struct {
    steps: usize = 120,
    batch_size: usize = 16,
    /// Number of gradient-accumulation microbatches per optimizer step (`>= 1`).
    /// Effective batch size = `batch_size * grad_accum_steps` windows.
    grad_accum_steps: usize = 1,
    seed: u64 = 42,
    adapter_lr: f32 = 1e-3,
    min_lr: f32 = 1e-4,
    backbone_lr_scale: f32 = 0.1,
    vocab_lr_scale: f32 = 0.15,
    indexer_lr_scale: f32 = 5.0,
    indexer_loss_weight: f32 = 0.0,
    indexer_prose_loss_weight: f32 = 0.0,
    indexer_tau: f32 = 1.0,
    indexer_enc_grad_scale: f32 = 1.0,
    /// Optional 1-to-1 per-window needle supervision metadata matching `train_windows` (ADR-0007).
    needle_targets: ?[]const ?NeedleSupervisionTarget = null,
    /// Per-token CE/KL loss multiplier on verbatim needle answer spans (`1.0` = unweighted).
    needle_answer_weight: f32 = 1.0,
    weight_decay: f32 = 0.01,
    grad_clip_norm: f32 = 1.0,
    warmup_steps: usize = 20,
    /// Optional total-step horizon for cosine LR decay (`0` defaults to `steps`).
    lr_total_steps: usize = 0,
    distill: DistillLossConfig = .{},
    log_every: usize = 20,
    /// If > 0, evaluates held-out validation PPL on GPU every `eval_every` steps!
    eval_every: usize = 0,
    eval_batch_size: usize = 8,
    precision: TrainPrecision = .f32,
    kl_mode: KlMode = .full,
    /// Top-K size (`1..64`) when `kl_mode == .topk64` (default: `calibrate.DISTILL_TOP_K = 64`).
    kl_topk: usize = calibrate.DISTILL_TOP_K,
    /// Probability `p in [0, 1]` of 1-step RecGen scheduled latent rollout (`X_hat^(L-1) -> chunker[L]`, ADR-0003).
    rec_scheduled_p: f32 = 0.0,
    /// Optional Frozen-Backbone Rank-R LoRA config (`rank == 0` disables LoRA; folded back into `weights` on exit!).
    lora_cfg: lora.LoRAConfig = .{},
    /// Optional disk-backed Offline Teacher Top-K Cache (`RFTK` v1) — zero co-resident teacher UMA!
    offline_topk_cache: ?*lora.OfflineTopKCacheReader = null,
    /// Optional zero-copy `mmap` binary token shard dataset (`TokenShardDataset`).
    /// When set, `train_windows` may be empty and microbatches stream directly via epoch-shuffled cursors.
    train_dataset: ?*const training.TokenShardDataset = null,
    /// Sequence length for `train_dataset` windows (`0` falls back to `train_windows[0].len`).
    dataset_seq_len: usize = 0,
    /// Stride for `train_dataset` windows (`0` = non-overlapping `dataset_seq_len`).
    dataset_stride: usize = 0,
    /// Periodic atomic checkpoint cadence in optimizer steps (`0` disables mid-run saves).
    save_every: usize = 0,
    /// Target `.rfrt` path for periodic (and final) atomic checkpointing; sidecar state saves to `<path>.state`.
    checkpoint_path: ?[]const u8 = null,
    /// Optional `.rfrt` path updated atomically whenever mid-run `eval_every` improves validation NLL.
    save_best_path: ?[]const u8 = null,
    /// Optional `RFTS` v1 sidecar path to restore AdamW moments, step count, RNG, EMA, and dataset cursor.
    resume_state_path: ?[]const u8 = null,
    /// Required when any of `checkpoint_path`, `save_best_path`, or `resume_state_path` is set.
    io: ?std.Io = null,
    /// Provenance seed written into periodic/best `.rfrt` checkpoints.
    provenance_seed: u64 = 0,
    /// `max_seq_len` header field written into periodic/best `.rfrt` checkpoints.
    checkpoint_max_seq_len: u32 = 0,
    /// Per-layer activation checkpointing (`~15x` lower activation UMA, exact gradients).
    grad_checkpoint: bool = false,
    /// Stop-grad sparse-recall KV materialization (skips second `dec[1]` halo backward pass + cache).
    detach_recall_kv: bool = false,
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
    if (cfg.grad_accum_steps == 0) return error.InvalidGradAccumSteps;
    if (cfg.train_dataset == null and train_windows.len == 0) return error.EmptyCorpus;
    if ((cfg.checkpoint_path != null or cfg.save_best_path != null or cfg.resume_state_path != null) and cfg.io == null) {
        return error.MissingIoForCheckpointing;
    }

    const seq_len: usize = if (cfg.train_dataset != null)
        (if (cfg.dataset_seq_len >= 2) cfg.dataset_seq_len else if (train_windows.len > 0) train_windows[0].len else return error.InsufficientTokens)
    else
        train_windows[0].len;
    const ds_stride: usize = if (cfg.dataset_stride > 0) cfg.dataset_stride else seq_len;
    const ds_total_windows: u64 = if (cfg.train_dataset) |ds| blk_dw: {
        const tw = ds.totalWindows(seq_len, ds_stride);
        if (tw == 0) return error.EmptyCorpus;
        break :blk_dw tw;
    } else 0;

    var lora_state_opt: ?lora.MetalLoRAState = if (cfg.lora_cfg.isEnabled())
        try lora.MetalLoRAState.init(allocator, device, weights.config, cfg.lora_cfg)
    else
        null;
    defer if (lora_state_opt) |*ls| ls.deinit();

    const base_trainable = mask.countTrainableParams(weights);
    const lora_trainable: u64 = if (lora_state_opt) |*ls| ls.total_params else 0;
    const trainable_params = base_trainable + lora_trainable;
    if (trainable_params == 0) return error.NoTrainableParameters;

    var engine = try MetalDistillEngine.initWithPrecisionAndMask(allocator, device, train_kernels, photon_kernels, profiler, weights.config, cfg.precision, &mask);
    defer engine.deinit();
    if (lora_state_opt) |*ls| {
        engine.lora_state = ls;
    }
    if (log_writer) |lw| {
        const ms = engine.paramMemoryStats();
        if (ms.totalBytes() < ms.fullTotalBytes()) {
            lw.print("  GPU param/grad/bf16 memory: {d:.1} MiB (saved {d:.1} MiB vs full {d:.1} MiB via masked frozen backbone)\n", .{
                @as(f64, @floatFromInt(ms.totalBytes())) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ms.fullTotalBytes() - ms.totalBytes())) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ms.fullTotalBytes())) / (1024.0 * 1024.0),
            }) catch {};
        }
        if (lora_state_opt) |*ls| {
            lw.print("  Frozen-Backbone LoRA (r={d}, alpha={d:.1}, scale={d:.3}): +{d} params ({d:.1} MiB GPU W+G+AdamW)\n", .{
                cfg.lora_cfg.rank,
                cfg.lora_cfg.alpha,
                ls.scale,
                ls.total_params,
                @as(f64, @floatFromInt(ls.totalGpuBytes())) / (1024.0 * 1024.0),
            }) catch {};
        }
        lw.flush() catch {};
    }
    try engine.uploadWeights(weights);
    engine.params.zeroAllGrads();
    const use_ema = cfg.distill.loss_cfg.rec_loss_mode == .jepa_smooth_l1 and
        cfg.distill.loss_cfg.rec_ema_decay > 0.0 and
        weights.config.num_levels >= 2;
    if (use_ema) {
        try engine.initEmaLowerEncoder();
    }

    const effective_total_steps: usize = @max(cfg.lr_total_steps, cfg.steps);
    const adamw_cfg = training.AdamWConfig{
        .lr = cfg.adapter_lr,
        .min_lr = cfg.min_lr,
        .beta1 = 0.9,
        .beta2 = 0.95,
        .eps = 1e-8,
        .weight_decay = cfg.weight_decay,
        .grad_clip_norm = cfg.grad_clip_norm,
        .warmup_steps = @min(cfg.warmup_steps, @max(effective_total_steps / 5, 1)),
        .total_steps = effective_total_steps,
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
        cfg.indexer_lr_scale,
        adamw_cfg,
    );
    defer opt.deinit();

    var rng = DeterministicRng.init(cfg.seed);
    var tokens_processed: u64 = 0;
    var dataset_cursor: u64 = 0;
    var best_val_nll: f64 = std.math.inf(f64);

    if (cfg.resume_state_path) |sp| {
        const loaded_state = try loadTrainingStateFile(
            cfg.io.?,
            sp,
            &weights.config,
            &opt,
            if (engine.ema_lower != null) &engine.ema_lower.? else null,
            if (lora_state_opt != null) &lora_state_opt.? else null,
            device,
            train_kernels,
            profiler,
        );
        opt.step_count = loaded_state.step_count;
        if (cfg.lr_total_steps == 0 and loaded_state.total_steps >= cfg.steps) {
            opt.config.total_steps = loaded_state.total_steps;
            opt.config.warmup_steps = @min(cfg.warmup_steps, @max(loaded_state.total_steps / 5, 1));
        }
        tokens_processed = loaded_state.tokens_processed;
        rng.state = loaded_state.rng_state;
        dataset_cursor = loaded_state.dataset_cursor;
        best_val_nll = loaded_state.best_val_nll;
        if (log_writer) |lw| {
            lw.print("  Resumed RFTS state from {s}: step={d}/{d} tokens={d} cursor={d} best_val_nll={d:.4}\n", .{
                sp,
                opt.step_count,
                cfg.steps,
                tokens_processed,
                dataset_cursor,
                best_val_nll,
            }) catch {};
            lw.flush() catch {};
        }
    }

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
    const want_teacher_block_attn = cfg.indexer_prose_loss_weight > 0.0 and teacher_runner != null;

    const top_k: usize = if (cfg.offline_topk_cache) |oc|
        @intCast(oc.header.top_k)
    else if (distill_cache) |dc|
        dc.top_k
    else
        0;
    const use_host_topk_buf = (teacher_runner == null and (cfg.offline_topk_cache != null or distill_cache != null) and top_k > 0);
    const batch_ids: []u32 = if (use_host_topk_buf)
        try allocator.alloc(u32, cfg.batch_size * (seq_len - 1) * top_k)
    else
        &.{};
    defer if (batch_ids.len > 0) allocator.free(batch_ids);
    const batch_probs: []f32 = if (use_host_topk_buf)
        try allocator.alloc(f32, cfg.batch_size * (seq_len - 1) * top_k)
    else
        &.{};
    defer if (batch_probs.len > 0) allocator.free(batch_probs);

    const inv_accum: f32 = 1.0 / @as(f32, @floatFromInt(cfg.grad_accum_steps));
    const inv_eff_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size * cfg.grad_accum_steps));
    const ckpt_state_path: ?[]u8 = if (cfg.checkpoint_path) |cp|
        try std.fmt.allocPrint(allocator, "{s}.state", .{cp})
    else
        null;
    defer if (ckpt_state_path) |p| allocator.free(p);
    const best_state_path: ?[]u8 = if (cfg.save_best_path) |bp|
        try std.fmt.allocPrint(allocator, "{s}.state", .{bp})
    else
        null;
    defer if (best_state_path) |p| allocator.free(p);

    const start_ns = nowNs();
    const start_step: usize = opt.step_count;
    const start_tokens: u64 = tokens_processed;
    var steps_executed: usize = 0;
    var initial_nll: f64 = 0.0;
    var final_nll: f64 = 0.0;
    var initial_kl: f64 = 0.0;
    var final_kl: f64 = 0.0;
    var initial_rec: f64 = 0.0;
    var final_rec: f64 = 0.0;

    var step_idx: usize = start_step;
    while (step_idx < cfg.steps) : (step_idx += 1) {
        var step_nll_sum: f64 = 0.0;
        var step_kl_sum: f64 = 0.0;
        var step_rec_sum: f64 = 0.0;
        var step_idx_n_sum: f64 = 0.0;
        var step_idx_p_sum: f64 = 0.0;
        var step_idx_hit_sum: f64 = 0.0;
        var step_idx_cnt_sum: usize = 0;

        for (0..cfg.grad_accum_steps) |_| {
            for (0..cfg.batch_size) |bi| {
                if (cfg.train_dataset) |ds| {
                    const wi_u64 = training.permutedWindowIndex(dataset_cursor, ds_total_windows, cfg.seed);
                    dataset_cursor += 1;
                    batch_indices[bi] = @intCast(wi_u64);
                    batch_windows[bi] = ds.windowSlice(wi_u64, seq_len, ds_stride) catch return error.EmptyCorpus;
                } else {
                    const wi: usize = @intCast(rng.nextU64() % train_windows.len);
                    batch_indices[bi] = wi;
                    batch_windows[bi] = train_windows[wi];
                    if (cfg.needle_targets) |nts| {
                        batch_needle_targets[bi] = nts[wi];
                    }
                }
            }

            var teacher_ba_slice: ?[]const f32 = null;
            var teacher_ba_metas: usize = 0;
            const ba_stride: usize = if (want_teacher_block_attn) meta_stride_top else 0;

            const distill_src: DistillTargetSource = if (teacher_runner != null and (cfg.distill.lambda_kl > 0.0 or want_teacher_block_attn)) blk: {
                if (cfg.kl_mode == .topk64) {
                    const tk = try teacher_runner.?.forwardBatchTopKWithBlockAttn(batch_windows, cfg.kl_topk, cfg.distill.temperature, ba_stride);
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
            } else if (cfg.offline_topk_cache != null and top_k > 0 and cfg.distill.lambda_kl > 0.0) blk: {
                try cfg.offline_topk_cache.?.readWindowBatch(batch_indices, batch_ids, batch_probs);
                break :blk .{ .topk_cache = .{ .ids = batch_ids, .probs = batch_probs, .top_k = top_k } };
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
                inv_eff_batch,
                true,
                .{
                    .use_scheduled_rollout = use_sched,
                    .use_ema_target = use_ema,
                    .needle_targets = if (batch_needle_targets.len > 0) batch_needle_targets else null,
                    .needle_answer_weight = cfg.needle_answer_weight,
                    .teacher_block_attn = teacher_ba_slice,
                    .teacher_block_attn_metas = teacher_ba_metas,
                    .indexer_loss_weight = cfg.indexer_loss_weight * inv_accum,
                    .indexer_prose_loss_weight = cfg.indexer_prose_loss_weight * inv_accum,
                    .indexer_tau = cfg.indexer_tau,
                    .indexer_enc_grad_scale = cfg.indexer_enc_grad_scale,
                    .grad_checkpoint = cfg.grad_checkpoint,
                    .detach_recall_kv = cfg.detach_recall_kv,
                },
            );
            tokens_processed += @intCast(res.valid_targets);
            step_nll_sum += res.token_nll;
            step_kl_sum += res.kl_loss;
            step_rec_sum += res.rec_loss;
            step_idx_n_sum += res.indexer_needle_loss;
            step_idx_p_sum += res.indexer_prose_loss;
            step_idx_hit_sum += res.indexer_needle_hit * @as(f64, @floatFromInt(res.indexer_needle_count));
            step_idx_cnt_sum += res.indexer_needle_count;
        }

        const opt_res = try opt.step(true);
        if (lora_state_opt) |*ls| {
            const l_norm = @sqrt(ls.gradNormSq());
            const l_clip: f32 = if (cfg.grad_clip_norm > 0.0 and l_norm > @as(f64, cfg.grad_clip_norm))
                @floatCast(@as(f64, cfg.grad_clip_norm) / l_norm)
            else
                1.0;
            const step_f: f64 = @floatFromInt(opt.step_count);
            const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, opt.config.beta1), step_f)));
            const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, opt.config.beta2), step_f)));
            try ls.stepAdamW(train_kernels, opt_res.lr, opt.config.beta1, opt.config.beta2, inv_bc1, inv_bc2, opt.config.eps, cfg.weight_decay, l_clip);
        }
        if (use_ema) {
            try engine.updateEmaLowerEncoder(cfg.distill.loss_cfg.rec_ema_decay);
        }

        const inv_accum_f64: f64 = 1.0 / @as(f64, @floatFromInt(cfg.grad_accum_steps));
        const step_nll = step_nll_sum * inv_accum_f64;
        const step_kl = step_kl_sum * inv_accum_f64;
        const step_rec = step_rec_sum * inv_accum_f64;
        const step_idx_n = step_idx_n_sum * inv_accum_f64;
        const step_idx_p = step_idx_p_sum * inv_accum_f64;
        const step_idx_hit = if (step_idx_cnt_sum > 0) step_idx_hit_sum / @as(f64, @floatFromInt(step_idx_cnt_sum)) else 0.0;

        if (steps_executed == 0) {
            initial_nll = step_nll;
            initial_kl = step_kl;
            initial_rec = step_rec;
        }
        final_nll = step_nll;
        final_kl = step_kl;
        final_rec = step_rec;
        steps_executed += 1;

        const do_log = cfg.log_every > 0 and ((step_idx + 1) % cfg.log_every == 0 or step_idx == start_step or step_idx + 1 == cfg.steps);
        const do_val = cfg.eval_every > 0 and ((step_idx + 1) % cfg.eval_every == 0) and (step_idx + 1 < cfg.steps);
        const do_save = cfg.save_every > 0 and cfg.checkpoint_path != null and ((step_idx + 1) % cfg.save_every == 0) and (step_idx + 1 < cfg.steps);

        if (do_val) {
            const mid_val = try engine.evalWindowsMetal(val_windows, cfg.distill.loss_cfg, cfg.eval_batch_size);
            const is_new_best = mid_val.token_nll < best_val_nll;
            if (is_new_best) {
                best_val_nll = mid_val.token_nll;
                if (cfg.save_best_path) |bp| {
                    weights.is_synthetic_fixture = false;
                    try engine.params.downloadWeights(weights);
                    try saveAtomicRfrtCheckpoint(allocator, cfg.io.?, weights, bp, cfg.provenance_seed, cfg.checkpoint_max_seq_len);
                    try saveTrainingStateAtomic(
                        allocator,
                        cfg.io.?,
                        best_state_path.?,
                        &weights.config,
                        &opt,
                        if (engine.ema_lower != null) &engine.ema_lower.? else null,
                        if (lora_state_opt != null) &lora_state_opt.? else null,
                        .{
                            .step_count = opt.step_count,
                            .total_steps = opt.config.total_steps,
                            .tokens_processed = tokens_processed,
                            .rng_state = rng.state,
                            .dataset_cursor = dataset_cursor,
                            .best_val_nll = best_val_nll,
                        },
                    );
                }
            }
            if (log_writer) |lw| {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const run_toks = tokens_processed -| start_tokens;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(run_toks)) / elapsed_s else 0.0;
                lw.print("  step {d:4}/{d} ({d:8} tok) | train_nll={d:.4} kl={d:.4} l_rec={d:.4} idx_n={d:.4} idx_p={d:.4} idx_hit={d:.0}%({d}) | VAL_NLL={d:.4} VAL_PPL={d:.2} VAL_LREC={d:.4}{s} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                    step_idx + 1,
                    cfg.steps,
                    tokens_processed,
                    step_nll,
                    step_kl,
                    step_rec,
                    step_idx_n,
                    step_idx_p,
                    step_idx_hit * 100.0,
                    step_idx_cnt_sum,
                    mid_val.token_nll,
                    mid_val.perplexity,
                    mid_val.rec_loss,
                    if (is_new_best and cfg.save_best_path != null) " [BEST]" else "",
                    opt_res.lr,
                    opt_res.grad_norm,
                    elapsed_s,
                    tps,
                }) catch {};
                lw.flush() catch {};
            }
        } else if (do_log) {
            if (log_writer) |lw| {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const run_toks = tokens_processed -| start_tokens;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(run_toks)) / elapsed_s else 0.0;
                lw.print("  step {d:4}/{d} ({d:8} tok) | nll={d:.4} ppl={d:.2} kl={d:.4} l_rec={d:.4} idx_n={d:.4} idx_p={d:.4} idx_hit={d:.0}%({d}) | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                    step_idx + 1,
                    cfg.steps,
                    tokens_processed,
                    step_nll,
                    @exp(step_nll),
                    step_kl,
                    step_rec,
                    step_idx_n,
                    step_idx_p,
                    step_idx_hit * 100.0,
                    step_idx_cnt_sum,
                    opt_res.lr,
                    opt_res.grad_norm,
                    elapsed_s,
                    tps,
                }) catch {};
                lw.flush() catch {};
            }
        }

        if (do_save) {
            weights.is_synthetic_fixture = false;
            try engine.params.downloadWeights(weights);
            try saveAtomicRfrtCheckpoint(allocator, cfg.io.?, weights, cfg.checkpoint_path.?, cfg.provenance_seed, cfg.checkpoint_max_seq_len);
            try saveTrainingStateAtomic(
                allocator,
                cfg.io.?,
                ckpt_state_path.?,
                &weights.config,
                &opt,
                if (engine.ema_lower != null) &engine.ema_lower.? else null,
                if (lora_state_opt != null) &lora_state_opt.? else null,
                .{
                    .step_count = opt.step_count,
                    .total_steps = opt.config.total_steps,
                    .tokens_processed = tokens_processed,
                    .rng_state = rng.state,
                    .dataset_cursor = dataset_cursor,
                    .best_val_nll = best_val_nll,
                },
            );
            if (log_writer) |lw| {
                lw.print("  [checkpoint] saved atomic {s} + .state at step {d}/{d}\n", .{ cfg.checkpoint_path.?, step_idx + 1, cfg.steps }) catch {};
                lw.flush() catch {};
            }
        }
    }

    if (steps_executed > 0) {
        weights.is_synthetic_fixture = false;
    }
    const elapsed_ns = nowNs() -| start_ns;
    if (log_writer) |lw| {
        const mb: f64 = 1024.0 * 1024.0;
        lw.print("  GPU arenas: act={d:.1} MiB scratch={d:.1} MiB recompute={d:.1} MiB probe={d:.1} MiB adamw={d:.1} MiB driver_live={d:.2} GiB peak_acct={d:.2} GiB (ckpt={} detach_recall={})\n", .{
            @as(f64, @floatFromInt(engine.act_arena.capacity)) / mb,
            @as(f64, @floatFromInt(engine.scratch_arena.capacity)) / mb,
            @as(f64, @floatFromInt(engine.recompute_arena.capacity)) / mb,
            @as(f64, @floatFromInt(engine.probe_arena.capacity)) / mb,
            @as(f64, @floatFromInt(opt.m_arena.capacity + opt.v_arena.capacity)) / mb,
            @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * mb),
            @as(f64, @floatFromInt(device.accounting.peak_allocated_bytes)) / (1024.0 * mb),
            cfg.grad_checkpoint,
            cfg.detach_recall_kv,
        }) catch {};
        lw.flush() catch {};
    }
    const val_eval = try engine.evalWindowsMetal(val_windows, cfg.distill.loss_cfg, cfg.eval_batch_size);
    if (val_eval.token_nll < best_val_nll) {
        best_val_nll = val_eval.token_nll;
    }
    try engine.params.downloadWeights(weights);

    if (cfg.checkpoint_path) |cp| {
        try saveAtomicRfrtCheckpoint(allocator, cfg.io.?, weights, cp, cfg.provenance_seed, cfg.checkpoint_max_seq_len);
        try saveTrainingStateAtomic(
            allocator,
            cfg.io.?,
            ckpt_state_path.?,
            &weights.config,
            &opt,
            if (engine.ema_lower != null) &engine.ema_lower.? else null,
            if (lora_state_opt != null) &lora_state_opt.? else null,
            .{
                .step_count = opt.step_count,
                .total_steps = opt.config.total_steps,
                .tokens_processed = tokens_processed,
                .rng_state = rng.state,
                .dataset_cursor = dataset_cursor,
                .best_val_nll = best_val_nll,
            },
        );
    }

    if (lora_state_opt) |*ls| {
        try ls.foldIntoPhotonWeights(weights);
    }

    return .{
        .steps_run = steps_executed,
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

/// Zero-host-FP32 streaming Stage B calibration loop running directly on a pre-uploaded
/// `MetalDistillEngine` (populated via `uploadStreamingFromSafetensors`).
/// Never allocates a host FP32 `PhotonWeights`; periodic and best checkpoints stream
/// LoRA-folded `HINT8-PC` `RFRT v1` weights alongside atomic `RFTS v1` training state.
pub fn calibratePhotonMetalStreaming(
    allocator: std.mem.Allocator,
    engine: *MetalDistillEngine,
    mask: TrainableMask,
    train_windows: []const []const u32,
    val_windows: []const []const u32,
    cfg: MetalDistillConfig,
    log_writer: ?*std.Io.Writer,
) Error!calibrate.CalibrateSummary {
    if (cfg.grad_accum_steps == 0) return error.InvalidGradAccumSteps;
    if (cfg.train_dataset == null and train_windows.len == 0) return error.EmptyCorpus;
    if ((cfg.checkpoint_path != null or cfg.save_best_path != null or cfg.resume_state_path != null) and cfg.io == null) {
        return error.MissingIoForCheckpointing;
    }

    const seq_len: usize = if (cfg.train_dataset != null)
        (if (cfg.dataset_seq_len >= 2) cfg.dataset_seq_len else if (train_windows.len > 0) train_windows[0].len else return error.InsufficientTokens)
    else
        train_windows[0].len;
    const ds_stride: usize = if (cfg.dataset_stride > 0) cfg.dataset_stride else seq_len;
    const ds_total_windows: u64 = if (cfg.train_dataset) |ds| blk_dw: {
        const tw = ds.totalWindows(seq_len, ds_stride);
        if (tw == 0) return error.EmptyCorpus;
        break :blk_dw tw;
    } else 0;

    const total_params: u64 = (try photon.param_count.compute(&engine.config)).total;
    const lora_trainable: u64 = if (engine.lora_state) |ls| ls.total_params else 0;

    engine.params.zeroAllGrads();
    const use_ema = cfg.distill.loss_cfg.rec_loss_mode == .jepa_smooth_l1 and
        cfg.distill.loss_cfg.rec_ema_decay > 0.0 and
        engine.config.num_levels >= 2;
    if (use_ema) {
        try engine.initEmaLowerEncoder();
    }

    const effective_total_steps: usize = @max(cfg.lr_total_steps, cfg.steps);
    const adamw_cfg = training.AdamWConfig{
        .lr = cfg.adapter_lr,
        .min_lr = cfg.min_lr,
        .beta1 = 0.9,
        .beta2 = 0.95,
        .eps = 1e-8,
        .weight_decay = cfg.weight_decay,
        .grad_clip_norm = cfg.grad_clip_norm,
        .warmup_steps = @min(cfg.warmup_steps, @max(effective_total_steps / 5, 1)),
        .total_steps = effective_total_steps,
    };
    var opt = try MetalDiffAdamW.init(
        allocator,
        engine.device,
        engine.train_kernels,
        engine.profiler,
        &engine.params,
        &mask,
        cfg.backbone_lr_scale,
        cfg.vocab_lr_scale,
        cfg.indexer_lr_scale,
        adamw_cfg,
    );
    defer opt.deinit();

    var base_trainable: u64 = 0;
    for (opt.entries) |e| base_trainable += @intCast(e.param.data.len);
    const trainable_params = base_trainable + lora_trainable;

    if (log_writer) |lw| {
        const ms = engine.paramMemoryStats();
        lw.print("  [Streaming 27B] GPU param/grad/bf16={d:.2} GiB (bf16={d:.2} GiB, param={d:.2} GiB, grad={d:.2} GiB, adamw={d:.2} GiB)\n", .{
            @as(f64, @floatFromInt(ms.totalBytes())) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.bf16_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.param_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.grad_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(opt.m_arena.capacity + opt.v_arena.capacity)) / (1024.0 * 1024.0 * 1024.0),
        }) catch {};
        if (engine.lora_state) |ls| {
            lw.print("  [Streaming 27B] Frozen-Backbone LoRA (r={d}, alpha={d:.1}, scale={d:.3}): +{d} params ({d:.2} GiB GPU W+G+AdamW)\n", .{
                cfg.lora_cfg.rank,
                cfg.lora_cfg.alpha,
                ls.scale,
                ls.total_params,
                @as(f64, @floatFromInt(ls.totalGpuBytes())) / (1024.0 * 1024.0 * 1024.0),
            }) catch {};
        }
        lw.flush() catch {};
    }

    var rng = DeterministicRng.init(cfg.seed);
    var tokens_processed: u64 = 0;
    var dataset_cursor: u64 = 0;
    var best_val_nll: f64 = std.math.inf(f64);

    if (cfg.resume_state_path) |sp| {
        const loaded_state = try loadTrainingStateFile(
            cfg.io.?,
            sp,
            &engine.config,
            &opt,
            if (engine.ema_lower != null) &engine.ema_lower.? else null,
            engine.lora_state,
            engine.device,
            engine.train_kernels,
            engine.profiler,
        );
        opt.step_count = loaded_state.step_count;
        if (cfg.lr_total_steps == 0 and loaded_state.total_steps >= cfg.steps) {
            opt.config.total_steps = loaded_state.total_steps;
            opt.config.warmup_steps = @min(cfg.warmup_steps, @max(loaded_state.total_steps / 5, 1));
        }
        tokens_processed = loaded_state.tokens_processed;
        rng.state = loaded_state.rng_state;
        dataset_cursor = loaded_state.dataset_cursor;
        best_val_nll = loaded_state.best_val_nll;
    }

    const batch_windows = try allocator.alloc([]const u32, cfg.batch_size);
    defer allocator.free(batch_windows);
    const batch_indices = try allocator.alloc(usize, cfg.batch_size);
    defer allocator.free(batch_indices);

    const top_k: usize = if (cfg.offline_topk_cache) |oc| @intCast(oc.header.top_k) else 0;
    const use_host_topk_buf = (cfg.offline_topk_cache != null and top_k > 0);
    const batch_ids: []u32 = if (use_host_topk_buf)
        try allocator.alloc(u32, cfg.batch_size * (seq_len - 1) * top_k)
    else
        &.{};
    defer if (batch_ids.len > 0) allocator.free(batch_ids);
    const batch_probs: []f32 = if (use_host_topk_buf)
        try allocator.alloc(f32, cfg.batch_size * (seq_len - 1) * top_k)
    else
        &.{};
    defer if (batch_probs.len > 0) allocator.free(batch_probs);

    const inv_eff_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size * cfg.grad_accum_steps));
    const ckpt_state_path: ?[]u8 = if (cfg.checkpoint_path) |cp|
        try std.fmt.allocPrint(allocator, "{s}.state", .{cp})
    else
        null;
    defer if (ckpt_state_path) |p| allocator.free(p);
    const best_state_path: ?[]u8 = if (cfg.save_best_path) |bp|
        try std.fmt.allocPrint(allocator, "{s}.state", .{bp})
    else
        null;
    defer if (best_state_path) |p| allocator.free(p);

    const start_ns = nowNs();
    const start_step: usize = opt.step_count;
    const start_tokens: u64 = tokens_processed;
    var steps_executed: usize = 0;
    var initial_nll: f64 = 0.0;
    var final_nll: f64 = 0.0;
    var initial_kl: f64 = 0.0;
    var final_kl: f64 = 0.0;
    var initial_rec: f64 = 0.0;
    var final_rec: f64 = 0.0;

    var step_idx: usize = start_step;
    while (step_idx < cfg.steps) : (step_idx += 1) {
        var step_nll_sum: f64 = 0.0;
        var step_kl_sum: f64 = 0.0;
        var step_rec_sum: f64 = 0.0;

        for (0..cfg.grad_accum_steps) |_| {
            for (0..cfg.batch_size) |bi| {
                if (cfg.train_dataset) |ds| {
                    const wi_u64 = training.permutedWindowIndex(dataset_cursor, ds_total_windows, cfg.seed);
                    dataset_cursor += 1;
                    batch_indices[bi] = @intCast(wi_u64);
                    batch_windows[bi] = ds.windowSlice(wi_u64, seq_len, ds_stride) catch return error.EmptyCorpus;
                } else {
                    const wi: usize = @intCast(rng.nextU64() % train_windows.len);
                    batch_indices[bi] = wi;
                    batch_windows[bi] = train_windows[wi];
                }
            }

            const distill_src: DistillTargetSource = if (cfg.offline_topk_cache != null and top_k > 0 and cfg.distill.lambda_kl > 0.0) blk: {
                try cfg.offline_topk_cache.?.readWindowBatch(batch_indices, batch_ids, batch_probs);
                break :blk .{ .topk_cache = .{ .ids = batch_ids, .probs = batch_probs, .top_k = top_k } };
            } else .none;

            const use_sched = if (cfg.rec_scheduled_p > 0.0 and engine.config.num_levels >= 2) blk_s: {
                const roll_u: f32 = @as(f32, @floatFromInt(rng.nextU64() >> 40)) / 16777216.0;
                break :blk_s roll_u < cfg.rec_scheduled_p;
            } else false;

            const res = try engine.forwardBackwardBatchDistillEx(
                batch_windows,
                &mask,
                distill_src,
                cfg.distill,
                inv_eff_batch,
                true,
                .{
                    .use_scheduled_rollout = use_sched,
                    .use_ema_target = use_ema,
                    .grad_checkpoint = cfg.grad_checkpoint,
                    .detach_recall_kv = cfg.detach_recall_kv,
                },
            );
            tokens_processed += @intCast(res.valid_targets);
            step_nll_sum += res.token_nll;
            step_kl_sum += res.kl_loss;
            step_rec_sum += res.rec_loss;
        }

        const opt_res = try opt.step(true);
        if (engine.lora_state) |ls| {
            const l_norm = @sqrt(ls.gradNormSq());
            const l_clip: f32 = if (cfg.grad_clip_norm > 0.0 and l_norm > @as(f64, cfg.grad_clip_norm))
                @floatCast(@as(f64, cfg.grad_clip_norm) / l_norm)
            else
                1.0;
            const step_f: f64 = @floatFromInt(opt.step_count);
            const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, opt.config.beta1), step_f)));
            const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, opt.config.beta2), step_f)));
            try ls.stepAdamW(engine.train_kernels, opt_res.lr, opt.config.beta1, opt.config.beta2, inv_bc1, inv_bc2, opt.config.eps, cfg.weight_decay, l_clip);
        }
        if (use_ema) {
            try engine.updateEmaLowerEncoder(cfg.distill.loss_cfg.rec_ema_decay);
        }

        const inv_accum_f64: f64 = 1.0 / @as(f64, @floatFromInt(cfg.grad_accum_steps));
        const step_nll = step_nll_sum * inv_accum_f64;
        const step_kl = step_kl_sum * inv_accum_f64;
        const step_rec = step_rec_sum * inv_accum_f64;

        if (steps_executed == 0) {
            initial_nll = step_nll;
            initial_kl = step_kl;
            initial_rec = step_rec;
        }
        final_nll = step_nll;
        final_kl = step_kl;
        final_rec = step_rec;
        steps_executed += 1;

        const do_log = cfg.log_every > 0 and ((step_idx + 1) % cfg.log_every == 0 or step_idx == start_step or step_idx + 1 == cfg.steps);
        const do_val = cfg.eval_every > 0 and val_windows.len > 0 and ((step_idx + 1) % cfg.eval_every == 0) and (step_idx + 1 < cfg.steps);
        const do_save = cfg.save_every > 0 and cfg.checkpoint_path != null and ((step_idx + 1) % cfg.save_every == 0) and (step_idx + 1 < cfg.steps);

        if (do_val) {
            const mid_val = try engine.evalWindowsMetal(val_windows, cfg.distill.loss_cfg, cfg.eval_batch_size);
            const is_new_best = mid_val.token_nll < best_val_nll;
            if (is_new_best) {
                best_val_nll = mid_val.token_nll;
                if (cfg.save_best_path) |bp| {
                    _ = try engine.exportHint8PcStreaming(allocator, cfg.io.?, bp, cfg.provenance_seed, cfg.checkpoint_max_seq_len, core.quant.HINT8_DEFAULT_SEED);
                    try saveTrainingStateAtomic(
                        allocator,
                        cfg.io.?,
                        best_state_path.?,
                        &engine.config,
                        &opt,
                        if (engine.ema_lower != null) &engine.ema_lower.? else null,
                        engine.lora_state,
                        .{
                            .step_count = opt.step_count,
                            .total_steps = opt.config.total_steps,
                            .tokens_processed = tokens_processed,
                            .rng_state = rng.state,
                            .dataset_cursor = dataset_cursor,
                            .best_val_nll = best_val_nll,
                        },
                    );
                }
            }
            if (log_writer) |lw| {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const run_toks = tokens_processed -| start_tokens;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(run_toks)) / elapsed_s else 0.0;
                lw.print("  step {d:4}/{d} ({d:8} tok) | train_nll={d:.4} kl={d:.4} l_rec={d:.4} | VAL_NLL={d:.4} VAL_PPL={d:.2} VAL_LREC={d:.4}{s} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                    step_idx + 1,
                    cfg.steps,
                    tokens_processed,
                    step_nll,
                    step_kl,
                    step_rec,
                    mid_val.token_nll,
                    mid_val.perplexity,
                    mid_val.rec_loss,
                    if (is_new_best and cfg.save_best_path != null) " [BEST]" else "",
                    opt_res.lr,
                    opt_res.grad_norm,
                    elapsed_s,
                    tps,
                }) catch {};
                lw.flush() catch {};
            }
        } else if (do_log) {
            if (log_writer) |lw| {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const run_toks = tokens_processed -| start_tokens;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(run_toks)) / elapsed_s else 0.0;
                lw.print("  step {d:4}/{d} ({d:8} tok) | nll={d:.4} ppl={d:.2} kl={d:.4} l_rec={d:.4} | lr={d:.5} gnorm={d:.2} | {d:.1}s ({d:.0} tok/s)\n", .{
                    step_idx + 1,
                    cfg.steps,
                    tokens_processed,
                    step_nll,
                    @exp(step_nll),
                    step_kl,
                    step_rec,
                    opt_res.lr,
                    opt_res.grad_norm,
                    elapsed_s,
                    tps,
                }) catch {};
                lw.flush() catch {};
            }
        }

        if (do_save) {
            _ = try engine.exportHint8PcStreaming(allocator, cfg.io.?, cfg.checkpoint_path.?, cfg.provenance_seed, cfg.checkpoint_max_seq_len, core.quant.HINT8_DEFAULT_SEED);
            try saveTrainingStateAtomic(
                allocator,
                cfg.io.?,
                ckpt_state_path.?,
                &engine.config,
                &opt,
                if (engine.ema_lower != null) &engine.ema_lower.? else null,
                engine.lora_state,
                .{
                    .step_count = opt.step_count,
                    .total_steps = opt.config.total_steps,
                    .tokens_processed = tokens_processed,
                    .rng_state = rng.state,
                    .dataset_cursor = dataset_cursor,
                    .best_val_nll = best_val_nll,
                },
            );
            if (log_writer) |lw| {
                lw.print("  [checkpoint] saved streaming HINT8-PC {s} + .state at step {d}/{d}\n", .{ cfg.checkpoint_path.?, step_idx + 1, cfg.steps }) catch {};
                lw.flush() catch {};
            }
        }
    }

    const elapsed_ns = nowNs() -| start_ns;
    const val_eval: training.EvalMetrics = if (val_windows.len > 0)
        try engine.evalWindowsMetal(val_windows, cfg.distill.loss_cfg, cfg.eval_batch_size)
    else
        .{ .token_nll = final_nll, .perplexity = @exp(final_nll), .rec_loss = final_rec, .total_targets = 0 };

    if (cfg.checkpoint_path) |cp| {
        _ = try engine.exportHint8PcStreaming(allocator, cfg.io.?, cp, cfg.provenance_seed, cfg.checkpoint_max_seq_len, core.quant.HINT8_DEFAULT_SEED);
        try saveTrainingStateAtomic(
            allocator,
            cfg.io.?,
            ckpt_state_path.?,
            &engine.config,
            &opt,
            if (engine.ema_lower != null) &engine.ema_lower.? else null,
            engine.lora_state,
            .{
                .step_count = opt.step_count,
                .total_steps = opt.config.total_steps,
                .tokens_processed = tokens_processed,
                .rng_state = rng.state,
                .dataset_cursor = dataset_cursor,
                .best_val_nll = @min(best_val_nll, val_eval.token_nll),
            },
        );
    }

    return .{
        .steps_run = steps_executed,
        .trainable_params = trainable_params,
        .total_params = total_params,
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

    var engine = try MetalDistillEngine.initWithPrecisionAndMask(allocator, device, train_kernels, photon_kernels, profiler, weights.config, cfg.precision, &mask);
    defer engine.deinit();
    if (log_writer) |lw| {
        const ms = engine.paramMemoryStats();
        if (ms.totalBytes() < ms.fullTotalBytes()) {
            lw.print("  GPU param/grad/bf16 memory: {d:.1} MiB (saved {d:.1} MiB vs full {d:.1} MiB via masked frozen backbone)\n", .{
                @as(f64, @floatFromInt(ms.totalBytes())) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ms.fullTotalBytes() - ms.totalBytes())) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ms.fullTotalBytes())) / (1024.0 * 1024.0),
            }) catch {};
            lw.flush() catch {};
        }
    }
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

    // 1. Collect exact teacher pre-layer hidden states across `cal_windows` in batches.
    // Latent Bug #1 fix: when `dec1_layers[0] == 0` (`.unet`, `.asymmetric`, `.full_dec1`), the
    // input to `dec[1]` layer 0 is raw `dec_embed` (pre-layer 0), NOT `dec2LastTeacherLayer()`.
    const tap_before_enc2: ?usize = if (num_levels >= 2 and mapping.enc2_layers[0] > 0) mapping.enc2_layers[0] - 1 else null;
    const tap_before_dec2: ?usize = if (num_levels >= 2 and mapping.dec2_layers[0] > 0) mapping.dec2_layers[0] - 1 else null;
    const tap_before_dec1: ?usize = if (mapping.dec1_layers[0] > 0)
        mapping.dec1_layers[0] - 1
    else
        null;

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
    const dec_embed_slice = try weights.dec_embed.asSliceConst(f32);

    var w_off: usize = 0;
    while (w_off < n_win) {
        const w_end = @min(w_off + cal_batch, n_win);
        const slice = cal_windows[w_off..w_end];
        const t_h = try teacher_runner.forwardBatchHiddenStates(slice, taps);

        for (0..slice.len) |b| {
            const wi = w_off + b;
            if (num_levels >= 2 and q2 > 0) {
                if (t_h.h_e1) |he1| {
                    const h_b = he1.data[b * seq_len * d ..][0 .. seq_len * d];
                    for (0..q2) |g| {
                        const t_pos = (g + 1) * stride2 - 1;
                        @memcpy(y_chunk2[(wi * q2 + g) * d ..][0..d], h_b[t_pos * d ..][0..d]);
                    }
                } else {
                    for (0..q2) |g| {
                        const t_pos = (g + 1) * stride2 - 1;
                        const tok: usize = @intCast(slice[b][t_pos]);
                        @memcpy(y_chunk2[(wi * q2 + g) * d ..][0..d], dec_embed_slice[tok * d ..][0..d]);
                    }
                }
            }
            if (num_levels >= 2 and n2 > 1) {
                if (t_h.h_e2) |he2| {
                    const h_b = he2.data[b * seq_len * d ..][0 .. seq_len * d];
                    for (1..n2) |g| {
                        const dst_row = y_conv2[(wi * (n2 - 1) + (g - 1)) * r2 * d ..][0 .. r2 * d];
                        for (0..r2) |r| {
                            const base_pos = g * stride2;
                            const t_pos = if (base_pos + r >= r2) base_pos + r - r2 else 0;
                            @memcpy(dst_row[r * d ..][0..d], h_b[t_pos * d ..][0..d]);
                        }
                    }
                } else {
                    for (1..n2) |g| {
                        const dst_row = y_conv2[(wi * (n2 - 1) + (g - 1)) * r2 * d ..][0 .. r2 * d];
                        for (0..r2) |r| {
                            const base_pos = g * stride2;
                            const t_pos = if (base_pos + r >= r2) base_pos + r - r2 else 0;
                            const tok: usize = @intCast(slice[b][t_pos]);
                            @memcpy(dst_row[r * d ..][0..d], dec_embed_slice[tok * d ..][0..d]);
                        }
                    }
                }
            }
            if (n1 > 1) {
                if (t_h.h_d2) |hd2| {
                    const h_b = hd2.data[b * seq_len * d ..][0 .. seq_len * d];
                    for (1..n1) |g| {
                        const dst_row = y_conv1[(wi * (n1 - 1) + (g - 1)) * r1 * d ..][0 .. r1 * d];
                        for (0..r1) |r| {
                            const base_pos = g * c1;
                            const t_pos = if (base_pos + r >= r1) base_pos + r - r1 else 0;
                            @memcpy(dst_row[r * d ..][0..d], h_b[t_pos * d ..][0..d]);
                        }
                    }
                } else {
                    for (1..n1) |g| {
                        const dst_row = y_conv1[(wi * (n1 - 1) + (g - 1)) * r1 * d ..][0 .. r1 * d];
                        for (0..r1) |r| {
                            const base_pos = g * c1;
                            const t_pos = if (base_pos + r >= r1) base_pos + r - r1 else 0;
                            const tok: usize = @intCast(slice[b][t_pos]);
                            @memcpy(dst_row[r * d ..][0..d], dec_embed_slice[tok * d ..][0..d]);
                        }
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

pub const NEEDLE_TRAIN_TAGS = [_][]const u8{
    "RecordTag",
    "TokenRef",
    "EntryKey",
    "FileCode",
    "NodeId",
    "PortPin",
    "SlotRef",
    "UnitTag",
};

pub const NEEDLE_EVAL_TAGS = [_][]const u8{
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

/// Evaluates Exact Verbatim Needle-in-a-Haystack / Key-Value Copy accuracy, NLL, and Lightning Indexer routing hit rate on GPU.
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
            .{ .sparse_recall_top_k_override = sparse_recall_k_override, .retain_full_logits = true },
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

// ---------------------------------------------------------------------------
// Tier 2 Long-Context NIAH Depth-Grid (1K..8K x 10%..90%) & 2-Fact Multi-Needle
// ---------------------------------------------------------------------------

pub const NiahTrial = struct {
    tokens: []u32,
    seq_len: usize,
    target_depth_pct: usize,
    actual_depth_pct: f64,
    needle_code_start: usize,
    needle_code_len: usize,
    answer_start: usize,
    answer_len: usize,
    distance: usize,
};

pub const NiahTrialSet = struct {
    allocator: std.mem.Allocator,
    trials: []NiahTrial,

    pub fn deinit(self: *NiahTrialSet) void {
        for (self.trials) |t| self.allocator.free(t.tokens);
        self.allocator.free(self.trials);
    }
};

pub const MultiNeedleTrial = struct {
    tokens: []u32,
    seq_len: usize,
    needle1_code_start: usize,
    needle1_code_len: usize,
    needle2_code_start: usize,
    needle2_code_len: usize,
    answer1_start: usize,
    answer1_len: usize,
    answer2_start: usize,
    answer2_len: usize,
    distance1: usize,
    distance2: usize,
};

pub const MultiNeedleTrialSet = struct {
    allocator: std.mem.Allocator,
    trials: []MultiNeedleTrial,

    pub fn deinit(self: *MultiNeedleTrialSet) void {
        for (self.trials) |t| self.allocator.free(t.tokens);
        self.allocator.free(self.trials);
    }
};

/// Builds deterministic long-context single-needle trials at a specified `target_depth_pct`
/// (`10, 30, 50, 70, 90`) with 1 distractor key, guaranteeing `distance >= max(swa_window + 32, 160)`
/// and `needle_code` strictly inside eligible recall blocks (`m < eligibleRecallBlockCount`).
/// `is_eval = true` uses strictly disjoint `NEEDLE_EVAL_TAGS`; `is_eval = false` uses `NEEDLE_TRAIN_TAGS`.
pub fn buildNiahDepthTrials(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    haystack_tokens: []const u32,
    seq_len: usize,
    target_depth_pct: usize,
    num_trials: usize,
    swa_window: u32,
    meta_stride: usize,
    seed: u64,
    is_eval: bool,
) !NiahTrialSet {
    if (seq_len < 512 or haystack_tokens.len < seq_len or meta_stride == 0) return error.InsufficientTokens;

    const tags: []const []const u8 = if (is_eval) &NEEDLE_EVAL_TAGS else &NEEDLE_TRAIN_TAGS;
    const trials = try allocator.alloc(NiahTrial, num_trials);
    var init_count: usize = 0;
    errdefer {
        for (trials[0..init_count]) |t| allocator.free(t.tokens);
        allocator.free(trials);
    }

    var rng = DeterministicRng.init(seed);
    const end_toks = try tok.encode(allocator, ".\n");
    defer allocator.free(end_toks);

    const min_dist_req: usize = @max(@as(usize, swa_window) + 32, 160);

    for (0..num_trials) |ti| {
        const win = try allocator.alloc(u32, seq_len);
        errdefer allocator.free(win);

        const max_hay_start = haystack_tokens.len - seq_len;
        const hay_start: usize = if (max_hay_start > 0) @intCast(rng.nextU64() % max_hay_start) else 0;
        @memcpy(win, haystack_tokens[hay_start .. hay_start + seq_len]);

        const t_tag_idx: usize = @intCast(rng.nextU64() % tags.len);
        const d_tag_idx: usize = (t_tag_idx + 1 + @as(usize, @intCast(rng.nextU64() % (tags.len - 1)))) % tags.len;
        var t_code_buf: [6]u8 = undefined;
        var d_code_buf: [6]u8 = undefined;
        const t_code = sampleAlphanumCode(&rng, &t_code_buf);
        var d_code = sampleAlphanumCode(&rng, &d_code_buf);
        while (std.mem.eql(u8, t_code, d_code)) {
            d_code = sampleAlphanumCode(&rng, &d_code_buf);
        }

        var buf_stmt: [128]u8 = undefined;
        var buf_dist: [128]u8 = undefined;
        var buf_query: [192]u8 = undefined;
        var buf_tcode: [16]u8 = undefined;
        var buf_dcode: [16]u8 = undefined;

        const stmt_pre_txt = std.fmt.bufPrint(&buf_stmt, "\nRemember the record: {s} is", .{tags[t_tag_idx]}) catch unreachable;
        const dist_pre_txt = std.fmt.bufPrint(&buf_dist, "\nRemember the record: {s} is", .{tags[d_tag_idx]}) catch unreachable;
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

        const needle_total = stmt_pre_toks.len + t_code_toks.len + end_toks.len;
        const dist_total = dist_pre_toks.len + d_code_toks.len + end_toks.len;
        const query_total = query_pre_toks.len + t_code_toks.len + end_toks.len;

        const query_pos = seq_len - query_total - 2;
        const answer_start = query_pos + query_pre_toks.len;

        // Enforce strict SWA exclusion and Lightning Indexer block eligibility for the entire needle code.
        const q_meta = (answer_start - 1) / meta_stride;
        const elig = photon.ops.eligibleRecallBlockCount(q_meta, meta_stride, swa_window);
        const max_code_end_by_elig = elig * meta_stride;
        const max_needle_end_by_dist = answer_start -| min_dist_req;
        const max_needle_end = @min(max_code_end_by_elig, max_needle_end_by_dist);
        if (max_needle_end <= 16 + needle_total) return error.InsufficientTokens;

        const max_needle_pos = max_needle_end - needle_total;
        const raw_target_pos = (seq_len * target_depth_pct) / 100;
        const jitter_span: usize = @min(@as(usize, 16), max_needle_pos -| 16);
        const jitter: isize = if (jitter_span > 0)
            @as(isize, @intCast(rng.nextU64() % (jitter_span + 1))) - @as(isize, @intCast(jitter_span / 2))
        else
            0;
        const clamped_center = @min(@max(raw_target_pos, @as(usize, 16)), max_needle_pos);
        const jittered_i: isize = @as(isize, @intCast(clamped_center)) + jitter;
        const needle_pos: usize = @intCast(@min(@max(jittered_i, @as(isize, 16)), @as(isize, @intCast(max_needle_pos))));

        var cur = needle_pos;
        @memcpy(win[cur .. cur + stmt_pre_toks.len], stmt_pre_toks);
        cur += stmt_pre_toks.len;
        const needle_code_start = cur;
        @memcpy(win[cur .. cur + t_code_toks.len], t_code_toks);
        cur += t_code_toks.len;
        @memcpy(win[cur .. cur + end_toks.len], end_toks);
        const needle_end = cur + end_toks.len;

        // Place distractor key-value strictly non-overlapping and well beyond W=128.
        if (max_needle_end > dist_total + 48) {
            const dist_max_pos = max_needle_end - dist_total;
            const d_pos: usize = if (needle_pos > max_needle_pos / 2) blk_d: {
                const hi = needle_pos -| (dist_total + 32);
                const lo: usize = 16;
                break :blk_d if (hi > lo) lo + @as(usize, @intCast(rng.nextU64() % (hi - lo))) else lo;
            } else blk_d: {
                const lo = @min(needle_end + 48, dist_max_pos);
                const hi = dist_max_pos;
                break :blk_d if (hi > lo) lo + @as(usize, @intCast(rng.nextU64() % (hi - lo))) else lo;
            };
            const overlaps = (d_pos < needle_end + 8) and (d_pos + dist_total + 8 > needle_pos);
            if (!overlaps and d_pos + dist_total <= max_needle_end) {
                var dc = d_pos;
                @memcpy(win[dc .. dc + dist_pre_toks.len], dist_pre_toks);
                dc += dist_pre_toks.len;
                @memcpy(win[dc .. dc + d_code_toks.len], d_code_toks);
                dc += d_code_toks.len;
                @memcpy(win[dc .. dc + end_toks.len], end_toks);
            }
        }

        var qc = query_pos;
        @memcpy(win[qc .. qc + query_pre_toks.len], query_pre_toks);
        qc += query_pre_toks.len;
        @memcpy(win[qc .. qc + t_code_toks.len], t_code_toks);
        qc += t_code_toks.len;
        @memcpy(win[qc .. qc + end_toks.len], end_toks);

        trials[ti] = .{
            .tokens = win,
            .seq_len = seq_len,
            .target_depth_pct = target_depth_pct,
            .actual_depth_pct = (@as(f64, @floatFromInt(needle_pos)) / @as(f64, @floatFromInt(seq_len))) * 100.0,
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

/// Builds deterministic 2-fact Multi-Needle trials placing Fact 1 at ~20% depth,
/// Distractor at ~42% depth, and Fact 2 at ~65% depth (all strictly distinct tags & codes,
/// all strictly beyond `W = swa_window`), querying BOTH facts simultaneously at the end.
pub fn buildMultiNeedleTrials(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    haystack_tokens: []const u32,
    seq_len: usize,
    num_trials: usize,
    swa_window: u32,
    meta_stride: usize,
    seed: u64,
    is_eval: bool,
) !MultiNeedleTrialSet {
    if (seq_len < 1024 or haystack_tokens.len < seq_len or meta_stride == 0) return error.InsufficientTokens;

    const tags: []const []const u8 = if (is_eval) &NEEDLE_EVAL_TAGS else &NEEDLE_TRAIN_TAGS;
    if (tags.len < 3) return error.InvalidHyperparameter;

    const trials = try allocator.alloc(MultiNeedleTrial, num_trials);
    var init_count: usize = 0;
    errdefer {
        for (trials[0..init_count]) |t| allocator.free(t.tokens);
        allocator.free(trials);
    }

    var rng = DeterministicRng.init(seed);
    const end_toks = try tok.encode(allocator, ".\n");
    defer allocator.free(end_toks);

    const min_dist_req: usize = @max(@as(usize, swa_window) + 32, 160);

    for (0..num_trials) |ti| {
        const win = try allocator.alloc(u32, seq_len);
        errdefer allocator.free(win);

        const max_hay_start = haystack_tokens.len - seq_len;
        const hay_start: usize = if (max_hay_start > 0) @intCast(rng.nextU64() % max_hay_start) else 0;
        @memcpy(win, haystack_tokens[hay_start .. hay_start + seq_len]);

        // Pick 3 strictly distinct tags & 3 strictly distinct 6-char codes.
        const t1_idx: usize = @intCast(rng.nextU64() % tags.len);
        const t2_idx: usize = (t1_idx + 1 + @as(usize, @intCast(rng.nextU64() % (tags.len - 1)))) % tags.len;
        var d_idx: usize = @intCast(rng.nextU64() % tags.len);
        while (d_idx == t1_idx or d_idx == t2_idx) {
            d_idx = (d_idx + 1) % tags.len;
        }

        var c1_buf: [6]u8 = undefined;
        var c2_buf: [6]u8 = undefined;
        var cd_buf: [6]u8 = undefined;
        const c1 = sampleAlphanumCode(&rng, &c1_buf);
        var c2 = sampleAlphanumCode(&rng, &c2_buf);
        while (std.mem.eql(u8, c2, c1)) c2 = sampleAlphanumCode(&rng, &c2_buf);
        var cd = sampleAlphanumCode(&rng, &cd_buf);
        while (std.mem.eql(u8, cd, c1) or std.mem.eql(u8, cd, c2)) cd = sampleAlphanumCode(&rng, &cd_buf);

        var buf_s1: [128]u8 = undefined;
        var buf_s2: [128]u8 = undefined;
        var buf_sd: [128]u8 = undefined;
        var buf_q1: [256]u8 = undefined;
        var buf_q2: [128]u8 = undefined;
        var buf_c1: [16]u8 = undefined;
        var buf_c2: [16]u8 = undefined;
        var buf_cd: [16]u8 = undefined;

        const s1_txt = std.fmt.bufPrint(&buf_s1, "\nRemember the record: {s} is", .{tags[t1_idx]}) catch unreachable;
        const s2_txt = std.fmt.bufPrint(&buf_s2, "\nRemember the record: {s} is", .{tags[t2_idx]}) catch unreachable;
        const sd_txt = std.fmt.bufPrint(&buf_sd, "\nRemember the record: {s} is", .{tags[d_idx]}) catch unreachable;
        const q1_txt = std.fmt.bufPrint(&buf_q1, "\nLookup {s} and {s}: retrieve both exact codes recorded earlier in this document for {s} and {s}. The value for {s} is", .{ tags[t1_idx], tags[t2_idx], tags[t1_idx], tags[t2_idx], tags[t1_idx] }) catch unreachable;
        const q2_txt = std.fmt.bufPrint(&buf_q2, " and the value for {s} is", .{tags[t2_idx]}) catch unreachable;
        const c1_txt = std.fmt.bufPrint(&buf_c1, " {s}", .{c1}) catch unreachable;
        const c2_txt = std.fmt.bufPrint(&buf_c2, " {s}", .{c2}) catch unreachable;
        const cd_txt = std.fmt.bufPrint(&buf_cd, " {s}", .{cd}) catch unreachable;

        const s1_toks = try tok.encode(allocator, s1_txt);
        defer allocator.free(s1_toks);
        const s2_toks = try tok.encode(allocator, s2_txt);
        defer allocator.free(s2_toks);
        const sd_toks = try tok.encode(allocator, sd_txt);
        defer allocator.free(sd_toks);
        const q1_toks = try tok.encode(allocator, q1_txt);
        defer allocator.free(q1_toks);
        const q2_toks = try tok.encode(allocator, q2_txt);
        defer allocator.free(q2_toks);
        const c1_toks = try tok.encode(allocator, c1_txt);
        defer allocator.free(c1_toks);
        const c2_toks = try tok.encode(allocator, c2_txt);
        defer allocator.free(c2_toks);
        const cd_toks = try tok.encode(allocator, cd_txt);
        defer allocator.free(cd_toks);

        const n1_total = s1_toks.len + c1_toks.len + end_toks.len;
        const n2_total = s2_toks.len + c2_toks.len + end_toks.len;
        const nd_total = sd_toks.len + cd_toks.len + end_toks.len;
        const q_total = q1_toks.len + c1_toks.len + q2_toks.len + c2_toks.len + end_toks.len;

        const query_pos = seq_len - q_total - 2;
        const answer1_start = query_pos + q1_toks.len;
        const answer2_start = answer1_start + c1_toks.len + q2_toks.len;

        const q1_meta = (answer1_start - 1) / meta_stride;
        const elig1 = photon.ops.eligibleRecallBlockCount(q1_meta, meta_stride, swa_window);
        const max_fact_end = @min(elig1 * meta_stride, answer1_start -| min_dist_req);

        const jitter1: usize = @intCast(rng.nextU64() % 33);
        const jitterd: usize = @intCast(rng.nextU64() % 33);
        const jitter2: usize = @intCast(rng.nextU64() % 33);

        const pos1 = @min(@max((seq_len * 20) / 100 + jitter1 -| 16, @as(usize, 16)), max_fact_end -| (n1_total + n2_total + nd_total + 128));
        const posd = @max(pos1 + n1_total + 32, (seq_len * 42) / 100 + jitterd -| 16);
        const pos2 = @min(@max(posd + nd_total + 32, (seq_len * 65) / 100 + jitter2 -| 16), max_fact_end -| n2_total);
        if (pos2 + n2_total > max_fact_end) return error.InsufficientTokens;

        // Write Fact 1
        var p1 = pos1;
        @memcpy(win[p1 .. p1 + s1_toks.len], s1_toks);
        p1 += s1_toks.len;
        const n1_code_start = p1;
        @memcpy(win[p1 .. p1 + c1_toks.len], c1_toks);
        p1 += c1_toks.len;
        @memcpy(win[p1 .. p1 + end_toks.len], end_toks);
        const n1_end = p1 + end_toks.len;

        // Write Distractor
        var pd = posd;
        @memcpy(win[pd .. pd + sd_toks.len], sd_toks);
        pd += sd_toks.len;
        @memcpy(win[pd .. pd + cd_toks.len], cd_toks);
        pd += cd_toks.len;
        @memcpy(win[pd .. pd + end_toks.len], end_toks);

        // Write Fact 2
        var p2 = pos2;
        @memcpy(win[p2 .. p2 + s2_toks.len], s2_toks);
        p2 += s2_toks.len;
        const n2_code_start = p2;
        @memcpy(win[p2 .. p2 + c2_toks.len], c2_toks);
        p2 += c2_toks.len;
        @memcpy(win[p2 .. p2 + end_toks.len], end_toks);
        const n2_end = p2 + end_toks.len;

        // Write Joint 2-Fact Query
        var qc = query_pos;
        @memcpy(win[qc .. qc + q1_toks.len], q1_toks);
        qc += q1_toks.len;
        @memcpy(win[qc .. qc + c1_toks.len], c1_toks);
        qc += c1_toks.len;
        @memcpy(win[qc .. qc + q2_toks.len], q2_toks);
        qc += q2_toks.len;
        @memcpy(win[qc .. qc + c2_toks.len], c2_toks);
        qc += c2_toks.len;
        @memcpy(win[qc .. qc + end_toks.len], end_toks);

        trials[ti] = .{
            .tokens = win,
            .seq_len = seq_len,
            .needle1_code_start = n1_code_start,
            .needle1_code_len = c1_toks.len,
            .needle2_code_start = n2_code_start,
            .needle2_code_len = c2_toks.len,
            .answer1_start = answer1_start,
            .answer1_len = c1_toks.len,
            .answer2_start = answer2_start,
            .answer2_len = c2_toks.len,
            .distance1 = answer1_start - n1_end,
            .distance2 = answer2_start - n2_end,
        };
        init_count += 1;
    }

    return .{
        .allocator = allocator,
        .trials = trials,
    };
}

// ---------------------------------------------------------------------------
// Multi-Turn ChatML + XML Tool-Calling Distillation Mix (Strictly Disjoint from Eval)
// ---------------------------------------------------------------------------

pub const CHAT_TRAIN_TOOLS = [_][]const u8{
    "query_inventory",
    "convert_units",
    "schedule_meeting",
    "lookup_flight",
    "search_catalog",
    "calculate_tax",
    "fetch_metrics",
    "summarize_ticket",
};

/// Held-out eval tool names strictly disjoint from `CHAT_TRAIN_TOOLS` and `NEEDLE_EVAL_TAGS`.
pub const CHAT_EVAL_TOOLS = [_][]const u8{
    "get_weather",
    "run_sql_query",
    "check_stock_price",
    "send_email",
    "translate_text",
    "book_hotel",
    "get_exchange_rate",
    "read_sensor",
};

pub const ChatDistillWindowSet = struct {
    allocator: std.mem.Allocator,
    windows: [][]u32,

    pub fn deinit(self: *ChatDistillWindowSet) void {
        for (self.windows) |w| self.allocator.free(w);
        self.allocator.free(self.windows);
    }
};

const CHAT_CITIES = [_][]const u8{
    "Denver",
    "Seattle",
    "Austin",
    "Boston",
    "Chicago",
    "Portland",
    "Zurich",
    "Toronto",
    "Osaka",
    "Lisbon",
};

const CHAT_ITEMS = [_][]const u8{
    "optical_switch",
    "copper_cable",
    "thermal_paste",
    "rack_mount_kit",
    "power_supply",
    "nvme_enclosure",
    "fiber_transceiver",
    "cooling_fan",
};

const CHAT_SERVICES = [_][]const u8{
    "billing_api",
    "ingest_worker",
    "cache_proxy",
    "search_index",
    "auth_gateway",
    "queue_broker",
};

const CHAT_QA_TOPICS = [_]struct { q: []const u8, a: []const u8 }{
    .{
        .q = "Summarize why sliding-window attention reduces KV cache memory in one sentence.",
        .a = "Sliding-window attention bounds the active key-value cache to a fixed local horizon W rather than growing linearly with sequence length.",
    },
    .{
        .q = "Explain the difference between throughput and latency for token generation.",
        .a = "Latency measures the time to produce a single response or first token, whereas throughput measures total tokens generated per second across all active requests.",
    },
    .{
        .q = "Give three practical tips for writing deterministic unit tests in systems code.",
        .a = "1. Seed all pseudorandom generators explicitly. 2. Avoid wall-clock timing assertions in correctness checks. 3. Isolate filesystem state inside temporary directories.",
    },
    .{
        .q = "Why is grouped-query attention used in modern language models?",
        .a = "Grouped-query attention shares each key-value head across multiple query heads, cutting KV cache bandwidth and memory footprint while preserving attention quality.",
    },
    .{
        .q = "What is the role of RMSNorm compared to LayerNorm?",
        .a = "RMSNorm normalizes activations by their root-mean-square without subtracting the mean, achieving comparable training stability with less compute and memory traffic.",
    },
    .{
        .q = "List two advantages of BF16 over FP16 during neural network training.",
        .a = "BF16 keeps the full 8-bit dynamic range of FP32 so it avoids gradient underflow and loss scaling, while still halving tensor memory bandwidth.",
    },
    .{
        .q = "How does temperature affect softmax sampling?",
        .a = "Lower temperatures sharpen the probability distribution toward high-logit tokens, while higher temperatures flatten it and increase output diversity.",
    },
    .{
        .q = "Why do sharded safetensors checkpoints include an index JSON file?",
        .a = "The index file maps every tensor name to its shard filename so loaders can validate completeness and locate tensors without scanning every shard blindly.",
    },
};

fn appendChatConversation(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    rng: *DeterministicRng,
    family: usize,
) std.mem.Allocator.Error!void {
    const city_a = CHAT_CITIES[@intCast(rng.nextU64() % CHAT_CITIES.len)];
    const city_b = CHAT_CITIES[@intCast(rng.nextU64() % CHAT_CITIES.len)];
    const item = CHAT_ITEMS[@intCast(rng.nextU64() % CHAT_ITEMS.len)];
    const svc = CHAT_SERVICES[@intCast(rng.nextU64() % CHAT_SERVICES.len)];
    const n1: u32 = @intCast(10 + (rng.nextU64() % 90));
    const n2: u32 = @intCast(2 + (rng.nextU64() % 19));
    const ticket_id: u32 = @intCast(1000 + (rng.nextU64() % 9000));

    switch (family % 4) {
        0 => {
            // Direct concise ChatML Q&A (/no_think)
            const qa1 = CHAT_QA_TOPICS[@intCast(rng.nextU64() % CHAT_QA_TOPICS.len)];
            const qa2 = CHAT_QA_TOPICS[@intCast(rng.nextU64() % CHAT_QA_TOPICS.len)];
            try out.print(allocator,
                \\<|im_start|>system
                \\Reasoning Mode: /no_think
                \\You are a concise, accurate AI assistant.<|im_end|>
                \\<|im_start|>user
                \\{s}<|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\{s}<|im_end|>
                \\<|im_start|>user
                \\{s}<|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\{s}<|im_end|>
                \\
            , .{ qa1.q, qa1.a, qa2.q, qa2.a });
        },
        1 => {
            // Single XML tool call + tool_response + grounded final answer
            const tool_pick = rng.nextU64() % 4;
            if (tool_pick == 0) {
                try out.print(allocator,
                    \\<|im_start|>system
                    \\Reasoning Mode: /no_think
                    \\You may call one or more functions to assist with the user query.
                    \\<tools>
                    \\{{"name": "query_inventory", "description": "Check warehouse stock for a part SKU", "parameters": {{"sku": "string", "warehouse": "string"}}}}
                    \\</tools>
                    \\For each function call, return a json object within <tool_call></tool_call> XML tags.<|im_end|>
                    \\<|im_start|>user
                    \\How many units of {s} are currently available in {s}?<|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\<tool_call>
                    \\{{"name": "query_inventory", "arguments": {{"sku": "{s}", "warehouse": "{s}"}}}}
                    \\</tool_call><|im_end|>
                    \\<|im_start|>user
                    \\<tool_response>
                    \\{{"sku": "{s}", "warehouse": "{s}", "in_stock": {d}, "reserved": {d}}}
                    \\</tool_response><|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\There are {d} units of {s} in stock in {s} ({d} currently reserved).<|im_end|>
                    \\
                , .{ item, city_a, item, city_a, item, city_a, n1, n2, n1, item, city_a, n2 });
            } else if (tool_pick == 1) {
                const km: u32 = n1 * 5;
                const miles: u32 = (km * 621) / 1000;
                try out.print(allocator,
                    \\<|im_start|>system
                    \\Reasoning Mode: /no_think
                    \\<tools>
                    \\{{"name": "convert_units", "description": "Convert numeric value between physical units", "parameters": {{"value": "number", "from": "string", "to": "string"}}}}
                    \\</tools><|im_end|>
                    \\<|im_start|>user
                    \\Convert {d} kilometers to miles.<|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\<tool_call>
                    \\{{"name": "convert_units", "arguments": {{"value": {d}, "from": "km", "to": "mi"}}}}
                    \\</tool_call><|im_end|>
                    \\<|im_start|>user
                    \\<tool_response>
                    \\{{"value": {d}, "unit": "mi"}}
                    \\</tool_response><|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\{d} kilometers is approximately {d} miles.<|im_end|>
                    \\
                , .{ km, km, miles, km, miles });
            } else if (tool_pick == 2) {
                const tax = (n1 * n2) / 10;
                const total = n1 * 10 + tax;
                try out.print(allocator,
                    \\<|im_start|>system
                    \\Reasoning Mode: /no_think
                    \\<tools>
                    \\{{"name": "calculate_tax", "description": "Compute regional sales tax for an invoice subtotal", "parameters": {{"subtotal": "number", "region": "string"}}}}
                    \\</tools><|im_end|>
                    \\<|im_start|>user
                    \\Calculate the tax on a subtotal of {d} in {s}.<|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\<tool_call>
                    \\{{"name": "calculate_tax", "arguments": {{"subtotal": {d}, "region": "{s}"}}}}
                    \\</tool_call><|im_end|>
                    \\<|im_start|>user
                    \\<tool_response>
                    \\{{"tax": {d}, "total": {d}}}
                    \\</tool_response><|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\For a subtotal of {d} in {s}, the tax is {d} and the total is {d}.<|im_end|>
                    \\
                , .{ n1 * 10, city_a, n1 * 10, city_a, tax, total, n1 * 10, city_a, tax, total });
            } else {
                try out.print(allocator,
                    \\<|im_start|>system
                    \\Reasoning Mode: /no_think
                    \\<tools>
                    \\{{"name": "fetch_metrics", "description": "Fetch p99 latency and error rate for an internal service", "parameters": {{"service": "string", "window_min": "integer"}}}}
                    \\</tools><|im_end|>
                    \\<|im_start|>user
                    \\Check the latency metrics for {s} over the last {d} minutes.<|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\<tool_call>
                    \\{{"name": "fetch_metrics", "arguments": {{"service": "{s}", "window_min": {d}}}}}
                    \\</tool_call><|im_end|>
                    \\<|im_start|>user
                    \\<tool_response>
                    \\{{"service": "{s}", "p99_ms": {d}, "error_pct": 0.02}}
                    \\</tool_response><|im_end|>
                    \\<|im_start|>assistant
                    \\<think>
                    \\
                    \\</think>
                    \\Over the last {d} minutes, {s} reported a p99 latency of {d} ms with a 0.02% error rate.<|im_end|>
                    \\
                , .{ svc, n2 * 5, svc, n2 * 5, svc, n1, n2 * 5, svc, n1 });
            }
        },
        2 => {
            // Multi-turn chained tool-calling session (2 distinct tools + follow-up synthesis)
            try out.print(allocator,
                \\<|im_start|>system
                \\Reasoning Mode: /no_think
                \\<tools>
                \\{{"name": "lookup_flight", "description": "Look up direct flight status", "parameters": {{"origin": "string", "destination": "string"}}}}
                \\{{"name": "schedule_meeting", "description": "Book a calendar slot", "parameters": {{"title": "string", "duration_min": "integer"}}}}
                \\{{"name": "search_catalog", "description": "Search equipment catalog", "parameters": {{"query": "string"}}}}
                \\{{"name": "summarize_ticket", "description": "Load support ticket summary", "parameters": {{"ticket_id": "integer"}}}}
                \\</tools><|im_end|>
                \\<|im_start|>user
                \\Check flight status from {s} to {s} and look up support ticket {d}.<|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\<tool_call>
                \\{{"name": "lookup_flight", "arguments": {{"origin": "{s}", "destination": "{s}"}}}}
                \\</tool_call><|im_end|>
                \\<|im_start|>user
                \\<tool_response>
                \\{{"flight": "RF-{d}", "status": "on_time", "gate": "B{d}"}}
                \\</tool_response><|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\<tool_call>
                \\{{"name": "summarize_ticket", "arguments": {{"ticket_id": {d}}}}}
                \\</tool_call><|im_end|>
                \\<|im_start|>user
                \\<tool_response>
                \\{{"ticket_id": {d}, "priority": "high", "component": "{s}"}}
                \\</tool_response><|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\Flight RF-{d} from {s} to {s} is on time at gate B{d}. Ticket {d} is high priority for component {s}.<|im_end|>
                \\<|im_start|>user
                \\Great, schedule a {d}-minute triage review for it.<|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\<tool_call>
                \\{{"name": "schedule_meeting", "arguments": {{"title": "Ticket {d} Triage", "duration_min": {d}}}}}
                \\</tool_call><|im_end|>
                \\<|im_start|>user
                \\<tool_response>
                \\{{"booked": true, "slot": "14:00 UTC"}}
                \\</tool_response><|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\
                \\</think>
                \\Scheduled the {d}-minute Ticket {d} Triage review for 14:00 UTC.<|im_end|>
                \\
            , .{
                city_a,
                city_b,
                ticket_id,
                city_a,
                city_b,
                n1 + 200,
                n2,
                ticket_id,
                ticket_id,
                svc,
                n1 + 200,
                city_a,
                city_b,
                n2,
                ticket_id,
                svc,
                n2 * 5,
                ticket_id,
                n2 * 5,
                n2 * 5,
                ticket_id,
            });
        },
        else => {
            // /think step-by-step arithmetic reasoning + concise solution + <|im_end|>
            const prod = n1 * n2;
            const total = prod + n2;
            try out.print(allocator,
                \\<|im_start|>system
                \\Reasoning Mode: /think
                \\Solve the problem step by step inside <think> tags, then give the final answer.<|im_end|>
                \\<|im_start|>user
                \\A rack holds {d} servers per cabinet across {d} full cabinets, plus {d} spare servers in staging. How many servers are there in total?<|im_end|>
                \\<|im_start|>assistant
                \\<think>
                \\Each cabinet holds {d} servers and there are {d} cabinets, so {d} * {d} = {d} servers in cabinets.
                \\Adding {d} spare servers gives {d} + {d} = {d} servers in total.
                \\</think>
                \\There are {d} servers in total.<|im_end|>
                \\
            , .{ n1, n2, n2, n1, n2, n1, n2, prod, n2, prod, n2, total, total });
        },
    }
}

/// Generates `num_windows` deterministic packed multi-turn ChatML + XML tool-calling training
/// windows of exact length `seq_len` (strictly disjoint from `CHAT_EVAL_TOOLS` and `NEEDLE_EVAL_TAGS`)
/// so the frozen `SmolLM3-3B` teacher distills exact `<|im_end|>` stopping, assistant formatting,
/// and `<tool_call>` JSON generation.
pub fn buildChatToolWindows(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    num_windows: usize,
    seq_len: usize,
    seed: u64,
) !ChatDistillWindowSet {
    if (seq_len < 16) return error.InsufficientTokens;

    const windows = try allocator.alloc([]u32, num_windows);
    var init_count: usize = 0;
    errdefer {
        for (windows[0..init_count]) |w| allocator.free(w);
        allocator.free(windows);
    }

    var rng = DeterministicRng.init(seed);
    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(allocator);
    var tok_accum: std.ArrayList(u32) = .empty;
    defer tok_accum.deinit(allocator);

    for (0..num_windows) |wi| {
        tok_accum.clearRetainingCapacity();
        var turn_idx: usize = wi;
        while (tok_accum.items.len < seq_len) : (turn_idx += 1) {
            text_buf.clearRetainingCapacity();
            try appendChatConversation(allocator, &text_buf, &rng, turn_idx);
            const encoded = try tok.encode(allocator, text_buf.items);
            defer allocator.free(encoded);
            if (encoded.len == 0) return error.InsufficientTokens;
            try tok_accum.appendSlice(allocator, encoded);
        }

        const win = try allocator.alloc(u32, seq_len);
        @memcpy(win, tok_accum.items[0..seq_len]);
        windows[wi] = win;
        init_count += 1;
    }

    return .{
        .allocator = allocator,
        .windows = windows,
    };
}
