const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const reference = @import("../reference/mod.zig");
const autograd = @import("autograd.zig");
const corpus = @import("corpus.zig");
const trainer = @import("trainer.zig");

const HostTensor = core.HostTensor;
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
const LossResult = photon.LossResult;
const MAX_LEVELS = photon.MAX_LEVELS;
const StackConfig = autograd.StackConfig;
const ParamGradSlice = autograd.ParamGradSlice;
const AdamW = trainer.AdamW;
const AdamWConfig = trainer.AdamWConfig;
const EvalMetrics = trainer.EvalMetrics;
const TrainConfig = trainer.TrainConfig;
const TrainSummary = trainer.TrainSummary;
const DeterministicRng = reference.DeterministicRng;

pub const Error = photon.Error || MetalError || error{
    EmptyBatch,
    MismatchedSequenceLength,
    UnsupportedBatchMask,
    HttpFetchFailed,
    EmptyCorpus,
    InvalidCorpusJson,
};

const VEC_LEN: usize = 8;
const VecF32 = @Vector(VEC_LEN, f32);
const ALIGN_BYTES: usize = 64;

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const rc = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (rc != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

// ---------------------------------------------------------------------------
// Unified-Memory Shared Views & Bump Arena
// ---------------------------------------------------------------------------

pub const SharedView = struct {
    slice: BufferSlice,
    data: []f32,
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

    fn sizeFloats(cursor: *usize, count: usize) void {
        const byte_len = @max(count * @sizeOf(f32), @sizeOf(f32));
        cursor.* = alignUp(cursor.*, ALIGN_BYTES) + byte_len;
    }
};

// ---------------------------------------------------------------------------
// Packed Parameter + Gradient Unified-Memory Arena (2 Metal Buffers Total)
// ---------------------------------------------------------------------------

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
};

const MetalStackViews = struct {
    layers: []MetalLayerViews,
    final_norm: SharedView,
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

const MetalModelViews = struct {
    enc_embed: SharedView,
    dec_embed: SharedView,
    lm_head: SharedView,
    start_latent: ?SharedView,
    levels: []MetalLevelViews,
};

const MetalParamArena = struct {
    allocator: std.mem.Allocator,
    config: PhotonConfig,
    param_arena: SharedArena,
    grad_arena: SharedArena,
    w: MetalModelViews,
    g: MetalModelViews,
    pairs: []ParamGradSlice,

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

            // Encoder + Decoder stacks
            const stack_layer_counts = [2]usize{ cfg.encLayersAt(lvl), cfg.decLayersAt(lvl) };
            for (stack_layer_counts) |n_sl| {
                for (0..n_sl) |_| {
                    SharedArena.sizeFloats(&cursor, d);
                    SharedArena.sizeFloats(&cursor, q_dim * d);
                    SharedArena.sizeFloats(&cursor, kv_dim * d);
                    SharedArena.sizeFloats(&cursor, kv_dim * d);
                    SharedArena.sizeFloats(&cursor, d * q_dim);
                    SharedArena.sizeFloats(&cursor, d);
                    SharedArena.sizeFloats(&cursor, cfg.d_ff * d);
                    SharedArena.sizeFloats(&cursor, cfg.d_ff * d);
                    SharedArena.sizeFloats(&cursor, d * cfg.d_ff);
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

            const enc_layers = try allocator.alloc(MetalLayerViews, cfg.encLayersAt(lvl));
            errdefer allocator.free(enc_layers);
            for (enc_layers) |*l| {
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
            const enc_final_norm = arena.allocFloats(d);

            const conv_out = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
            const converter = MetalConverterViews{
                .weight = arena.allocFloats(conv_out * d),
                .bias = arena.allocFloats(conv_out),
            };

            const dec_layers = try allocator.alloc(MetalLayerViews, cfg.decLayersAt(lvl));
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

    fn appendStackPairs(
        allocator: std.mem.Allocator,
        list: *std.ArrayList(ParamGradSlice),
        ws: *const MetalStackViews,
        gs: *const MetalStackViews,
        comptime prefix: []const u8,
    ) std.mem.Allocator.Error!void {
        for (ws.layers, gs.layers) |wl, gl| {
            try list.append(allocator, .{ .param = wl.attn_norm.data, .grad = gl.attn_norm.data, .decay = false, .name = prefix ++ ".attn_norm" });
            try list.append(allocator, .{ .param = wl.w_q.data, .grad = gl.w_q.data, .decay = true, .name = prefix ++ ".w_q" });
            try list.append(allocator, .{ .param = wl.w_k.data, .grad = gl.w_k.data, .decay = true, .name = prefix ++ ".w_k" });
            try list.append(allocator, .{ .param = wl.w_v.data, .grad = gl.w_v.data, .decay = true, .name = prefix ++ ".w_v" });
            try list.append(allocator, .{ .param = wl.w_o.data, .grad = gl.w_o.data, .decay = true, .name = prefix ++ ".w_o" });
            try list.append(allocator, .{ .param = wl.ffn_norm.data, .grad = gl.ffn_norm.data, .decay = false, .name = prefix ++ ".ffn_norm" });
            try list.append(allocator, .{ .param = wl.w_gate.data, .grad = gl.w_gate.data, .decay = true, .name = prefix ++ ".w_gate" });
            try list.append(allocator, .{ .param = wl.w_up.data, .grad = gl.w_up.data, .decay = true, .name = prefix ++ ".w_up" });
            try list.append(allocator, .{ .param = wl.w_down.data, .grad = gl.w_down.data, .decay = true, .name = prefix ++ ".w_down" });
        }
        try list.append(allocator, .{ .param = ws.final_norm.data, .grad = gs.final_norm.data, .decay = false, .name = prefix ++ ".final_norm" });
    }

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: PhotonConfig) Error!MetalParamArena {
        const total_bytes = calcTotalBytes(&cfg);

        var param_arena = SharedArena.init(allocator);
        errdefer param_arena.deinit();
        try param_arena.ensureCapacity(device, total_bytes);

        var grad_arena = SharedArena.init(allocator);
        errdefer grad_arena.deinit();
        try grad_arena.ensureCapacity(device, total_bytes);

        var w = try allocViews(allocator, &cfg, &param_arena);
        errdefer freeViews(allocator, &w);
        var g = try allocViews(allocator, &cfg, &grad_arena);
        errdefer freeViews(allocator, &g);

        var list: std.ArrayList(ParamGradSlice) = .empty;
        errdefer list.deinit(allocator);

        try list.append(allocator, .{ .param = w.enc_embed.data, .grad = g.enc_embed.data, .decay = true, .name = "enc_embed" });
        try list.append(allocator, .{ .param = w.dec_embed.data, .grad = g.dec_embed.data, .decay = true, .name = "dec_embed" });
        try list.append(allocator, .{ .param = w.lm_head.data, .grad = g.lm_head.data, .decay = true, .name = "lm_head" });
        if (w.start_latent) |wsl| {
            try list.append(allocator, .{ .param = wsl.data, .grad = g.start_latent.?.data, .decay = false, .name = "start_latent" });
        }

        for (w.levels, g.levels) |*wl, *gl| {
            switch (wl.chunker) {
                .concat => {},
                .rmsnorm_linear => |wc| {
                    const gc = gl.chunker.rmsnorm_linear;
                    try list.append(allocator, .{ .param = wc.norm_weight.data, .grad = gc.norm_weight.data, .decay = false, .name = "chunker.norm" });
                    try list.append(allocator, .{ .param = wc.proj_weight.data, .grad = gc.proj_weight.data, .decay = true, .name = "chunker.proj_weight" });
                    try list.append(allocator, .{ .param = wc.proj_bias.data, .grad = gc.proj_bias.data, .decay = false, .name = "chunker.proj_bias" });
                },
                .pos_linear => |wc| {
                    const gc = gl.chunker.pos_linear;
                    try list.append(allocator, .{ .param = wc.pos_emb.data, .grad = gc.pos_emb.data, .decay = false, .name = "chunker.pos_emb" });
                    try list.append(allocator, .{ .param = wc.proj_weight.data, .grad = gc.proj_weight.data, .decay = true, .name = "chunker.proj_weight" });
                    try list.append(allocator, .{ .param = wc.proj_bias.data, .grad = gc.proj_bias.data, .decay = false, .name = "chunker.proj_bias" });
                },
                .linear => |wc| {
                    const gc = gl.chunker.linear;
                    try list.append(allocator, .{ .param = wc.proj_weight.data, .grad = gc.proj_weight.data, .decay = true, .name = "chunker.proj_weight" });
                    try list.append(allocator, .{ .param = wc.proj_bias.data, .grad = gc.proj_bias.data, .decay = false, .name = "chunker.proj_bias" });
                },
            }
            try appendStackPairs(allocator, &list, &wl.encoder, &gl.encoder, "encoder");
            try list.append(allocator, .{ .param = wl.converter.weight.data, .grad = gl.converter.weight.data, .decay = true, .name = "converter.weight" });
            try list.append(allocator, .{ .param = wl.converter.bias.data, .grad = gl.converter.bias.data, .decay = false, .name = "converter.bias" });
            try appendStackPairs(allocator, &list, &wl.decoder, &gl.decoder, "decoder");
        }

        const pairs = try list.toOwnedSlice(allocator);
        return .{
            .allocator = allocator,
            .config = cfg,
            .param_arena = param_arena,
            .grad_arena = grad_arena,
            .w = w,
            .g = g,
            .pairs = pairs,
        };
    }

    fn deinit(self: *MetalParamArena) void {
        self.allocator.free(self.pairs);
        freeViews(self.allocator, &self.g);
        freeViews(self.allocator, &self.w);
        self.grad_arena.deinit();
        self.param_arena.deinit();
    }

    pub fn zeroGrads(self: *MetalParamArena) void {
        @memset(self.grad_arena.base_bytes, 0);
    }

    pub fn uploadWeights(self: *MetalParamArena, weights: *const PhotonWeights) photon.Error!void {
        @memcpy(self.w.enc_embed.data, try weights.enc_embed.asSliceConst(f32));
        @memcpy(self.w.dec_embed.data, try weights.dec_embed.asSliceConst(f32));
        @memcpy(self.w.lm_head.data, try weights.lm_head.asSliceConst(f32));
        if (self.w.start_latent) |sl| {
            @memcpy(sl.data, try weights.start_latent.?.asSliceConst(f32));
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
                @memcpy(dl.w_gate.data, try sl.w_gate.asSliceConst(f32));
                @memcpy(dl.w_up.data, try sl.w_up.asSliceConst(f32));
                @memcpy(dl.w_down.data, try sl.w_down.asSliceConst(f32));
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

    fn copyModelViewsToHost(src: *const MetalModelViews, dst: *PhotonWeights, accumulate: bool) photon.Error!void {
        const transfer = struct {
            fn apply(d: []f32, s: []const f32, acc: bool) void {
                if (acc) {
                    for (d, s) |*dv, sv| dv.* += sv;
                } else {
                    @memcpy(d, s);
                }
            }
        }.apply;

        transfer(try dst.enc_embed.asSliceMut(f32), src.enc_embed.data, accumulate);
        transfer(try dst.dec_embed.asSliceMut(f32), src.dec_embed.data, accumulate);
        transfer(try dst.lm_head.asSliceMut(f32), src.lm_head.data, accumulate);
        if (src.start_latent) |sl| {
            transfer(try dst.start_latent.?.asSliceMut(f32), sl.data, accumulate);
        }
        for (src.levels, dst.levels) |*src_l, *dst_l| {
            switch (src_l.chunker) {
                .concat => {},
                .rmsnorm_linear => |sc| {
                    const dc = &dst_l.chunker.rmsnorm_linear;
                    transfer(try dc.norm_weight.asSliceMut(f32), sc.norm_weight.data, accumulate);
                    transfer(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data, accumulate);
                    transfer(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data, accumulate);
                },
                .pos_linear => |sc| {
                    const dc = &dst_l.chunker.pos_linear;
                    transfer(try dc.pos_emb.asSliceMut(f32), sc.pos_emb.data, accumulate);
                    transfer(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data, accumulate);
                    transfer(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data, accumulate);
                },
                .linear => |sc| {
                    const dc = &dst_l.chunker.linear;
                    transfer(try dc.proj_weight.asSliceMut(f32), sc.proj_weight.data, accumulate);
                    transfer(try dc.proj_bias.asSliceMut(f32), sc.proj_bias.data, accumulate);
                },
            }
            for (src_l.encoder.layers, dst_l.encoder.layers) |sl, *dl| {
                transfer(try dl.attn_norm.asSliceMut(f32), sl.attn_norm.data, accumulate);
                transfer(try dl.w_q.asSliceMut(f32), sl.w_q.data, accumulate);
                transfer(try dl.w_k.asSliceMut(f32), sl.w_k.data, accumulate);
                transfer(try dl.w_v.asSliceMut(f32), sl.w_v.data, accumulate);
                transfer(try dl.w_o.asSliceMut(f32), sl.w_o.data, accumulate);
                transfer(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm.data, accumulate);
                transfer(try dl.w_gate.asSliceMut(f32), sl.w_gate.data, accumulate);
                transfer(try dl.w_up.asSliceMut(f32), sl.w_up.data, accumulate);
                transfer(try dl.w_down.asSliceMut(f32), sl.w_down.data, accumulate);
            }
            transfer(try dst_l.encoder.final_norm.asSliceMut(f32), src_l.encoder.final_norm.data, accumulate);
            transfer(try dst_l.converter.weight.asSliceMut(f32), src_l.converter.weight.data, accumulate);
            transfer(try dst_l.converter.bias.asSliceMut(f32), src_l.converter.bias.data, accumulate);
            for (src_l.decoder.layers, dst_l.decoder.layers) |sl, *dl| {
                transfer(try dl.attn_norm.asSliceMut(f32), sl.attn_norm.data, accumulate);
                transfer(try dl.w_q.asSliceMut(f32), sl.w_q.data, accumulate);
                transfer(try dl.w_k.asSliceMut(f32), sl.w_k.data, accumulate);
                transfer(try dl.w_v.asSliceMut(f32), sl.w_v.data, accumulate);
                transfer(try dl.w_o.asSliceMut(f32), sl.w_o.data, accumulate);
                transfer(try dl.ffn_norm.asSliceMut(f32), sl.ffn_norm.data, accumulate);
                transfer(try dl.w_gate.asSliceMut(f32), sl.w_gate.data, accumulate);
                transfer(try dl.w_up.asSliceMut(f32), sl.w_up.data, accumulate);
                transfer(try dl.w_down.asSliceMut(f32), sl.w_down.data, accumulate);
            }
            transfer(try dst_l.decoder.final_norm.asSliceMut(f32), src_l.decoder.final_norm.data, accumulate);
        }
    }

    pub fn downloadWeights(self: *const MetalParamArena, dst: *PhotonWeights) photon.Error!void {
        try copyModelViewsToHost(&self.w, dst, false);
    }

    pub fn accumulateGradsToHost(self: *const MetalParamArena, dst: *PhotonWeights) photon.Error!void {
        try copyModelViewsToHost(&self.g, dst, true);
    }
};

// ---------------------------------------------------------------------------
// SIMD CPU Causal Multi-Head / GQA Attention Forward & Backward
// (Operates directly on .shared unified-memory activation slices)
// ---------------------------------------------------------------------------

fn dotSimd(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    const vec_end = n - (n % VEC_LEN);
    var vacc: VecF32 = @splat(0.0);
    var j: usize = 0;
    while (j < vec_end) : (j += VEC_LEN) {
        const va: VecF32 = a[j..][0..VEC_LEN].*;
        const vb: VecF32 = b[j..][0..VEC_LEN].*;
        vacc = @mulAdd(VecF32, va, vb, vacc);
    }
    var acc: f32 = @reduce(.Add, vacc);
    while (j < n) : (j += 1) {
        acc += a[j] * b[j];
    }
    return acc;
}

fn axpySimd(dst: []f32, src: []const f32, alpha: f32) void {
    const n = dst.len;
    const vec_end = n - (n % VEC_LEN);
    const valpha: VecF32 = @splat(alpha);
    var j: usize = 0;
    while (j < vec_end) : (j += VEC_LEN) {
        const vd: VecF32 = dst[j..][0..VEC_LEN].*;
        const vs: VecF32 = src[j..][0..VEC_LEN].*;
        dst[j..][0..VEC_LEN].* = @mulAdd(VecF32, valpha, vs, vd);
    }
    while (j < n) : (j += 1) {
        dst[j] += alpha * src[j];
    }
}

fn batchedCausalAttentionForward(
    cfg: StackConfig,
    num_seqs: usize,
    seq_len: usize,
    q_rot: []const f32,
    k_rot: []const f32,
    v_buf: []const f32,
    attn_probs: []f32,
    ctx_buf: []f32,
    scores_scratch: []f32,
) void {
    const n_heads = cfg.n_heads;
    const n_kv_heads = cfg.n_kv_heads;
    const head_dim = cfg.head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;
    const q_stride = seq_len * n_heads * head_dim;
    const kv_stride = seq_len * n_kv_heads * head_dim;
    const prob_stride = n_heads * tri_len;

    for (0..num_seqs) |s_idx| {
        const q_seq = q_rot[s_idx * q_stride ..][0..q_stride];
        const k_seq = k_rot[s_idx * kv_stride ..][0..kv_stride];
        const v_seq = v_buf[s_idx * kv_stride ..][0..kv_stride];
        const ctx_seq = ctx_buf[s_idx * q_stride ..][0..q_stride];
        const prob_seq = attn_probs[s_idx * prob_stride ..][0..prob_stride];

        for (0..seq_len) |q_pos| {
            const row_off = q_pos * (q_pos + 1) / 2;
            for (0..n_heads) |head| {
                const kv_h = head / group_size;
                const q_vec = q_seq[(q_pos * n_heads + head) * head_dim ..][0..head_dim];

                var max_score: f32 = -std.math.inf(f32);
                for (0..q_pos + 1) |k_pos| {
                    const k_vec = k_seq[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    const s = dotSimd(q_vec, k_vec) * scale;
                    scores_scratch[k_pos] = s;
                    if (s > max_score) max_score = s;
                }

                var sum_exp: f32 = 0.0;
                for (0..q_pos + 1) |k_pos| {
                    const e = @exp(scores_scratch[k_pos] - max_score);
                    scores_scratch[k_pos] = e;
                    sum_exp += e;
                }
                const inv_sum = 1.0 / sum_exp;
                const probs_row = prob_seq[head * tri_len + row_off ..][0 .. q_pos + 1];
                const out_head = ctx_seq[(q_pos * n_heads + head) * head_dim ..][0..head_dim];
                @memset(out_head, 0.0);

                for (0..q_pos + 1) |k_pos| {
                    const prob = scores_scratch[k_pos] * inv_sum;
                    probs_row[k_pos] = prob;
                    const v_vec = v_seq[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    axpySimd(out_head, v_vec, prob);
                }
            }
        }
    }
}

fn batchedCausalAttentionBackward(
    cfg: StackConfig,
    num_seqs: usize,
    seq_len: usize,
    q_rot: []const f32,
    k_rot: []const f32,
    v_buf: []const f32,
    attn_probs: []const f32,
    d_ctx: []const f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    d_prob_scratch: []f32,
) void {
    const n_heads = cfg.n_heads;
    const n_kv_heads = cfg.n_kv_heads;
    const head_dim = cfg.head_dim;
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;
    const q_stride = seq_len * n_heads * head_dim;
    const kv_stride = seq_len * n_kv_heads * head_dim;
    const prob_stride = n_heads * tri_len;

    @memset(dq, 0.0);
    @memset(dk, 0.0);
    @memset(dv, 0.0);

    for (0..num_seqs) |s_idx| {
        const q_seq = q_rot[s_idx * q_stride ..][0..q_stride];
        const k_seq = k_rot[s_idx * kv_stride ..][0..kv_stride];
        const v_seq = v_buf[s_idx * kv_stride ..][0..kv_stride];
        const dctx_seq = d_ctx[s_idx * q_stride ..][0..q_stride];
        const prob_seq = attn_probs[s_idx * prob_stride ..][0..prob_stride];
        const dq_seq = dq[s_idx * q_stride ..][0..q_stride];
        const dk_seq = dk[s_idx * kv_stride ..][0..kv_stride];
        const dv_seq = dv[s_idx * kv_stride ..][0..kv_stride];

        for (0..seq_len) |q_pos| {
            const row_off = q_pos * (q_pos + 1) / 2;
            for (0..n_heads) |head| {
                const kv_h = head / group_size;
                const d_out_head = dctx_seq[(q_pos * n_heads + head) * head_dim ..][0..head_dim];
                const probs_row = prob_seq[head * tri_len + row_off ..][0 .. q_pos + 1];

                var dot_pd: f32 = 0.0;
                for (0..q_pos + 1) |k_pos| {
                    const prob = probs_row[k_pos];
                    const v_vec = v_seq[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    const dv_vec = dv_seq[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    const dp = dotSimd(d_out_head, v_vec);
                    axpySimd(dv_vec, d_out_head, prob);
                    d_prob_scratch[k_pos] = dp;
                    dot_pd += prob * dp;
                }

                const q_vec = q_seq[(q_pos * n_heads + head) * head_dim ..][0..head_dim];
                const dq_vec = dq_seq[(q_pos * n_heads + head) * head_dim ..][0..head_dim];
                for (0..q_pos + 1) |k_pos| {
                    const d_score = probs_row[k_pos] * (d_prob_scratch[k_pos] - dot_pd) * scale;
                    const k_vec = k_seq[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    const dk_vec = dk_seq[(k_pos * n_kv_heads + kv_h) * head_dim ..][0..head_dim];
                    axpySimd(dq_vec, k_vec, d_score);
                    axpySimd(dk_vec, q_vec, d_score);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Batched Metal Activation Cache (Zero Per-Step Metal Allocations)
// ---------------------------------------------------------------------------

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
};

const BatchedStackCache = struct {
    num_seqs: usize,
    seq_len: usize,
    pos_offset: usize,
    swa: ?autograd.SwaShape = null,
    used_gpu_attn: bool = false,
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

fn sizeStackCacheWithSwa(cursor: *usize, cfg: StackConfig, num_seqs: usize, seq_len: usize, swa_opt: ?autograd.SwaShape) void {
    const total_rows = num_seqs * seq_len;
    if (total_rows == 0) return;
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const probs_per_seq = if (swa_opt) |sw|
        cfg.n_heads * seq_len * (sw.r_1 + sw.swa_window + 1)
    else
        cfg.n_heads * (seq_len * (seq_len + 1) / 2);

    for (0..cfg.n_layers) |_| {
        SharedArena.sizeFloats(cursor, total_rows * d); // h_in
        SharedArena.sizeFloats(cursor, total_rows); // attn_inv_rms
        SharedArena.sizeFloats(cursor, total_rows * d); // attn_normed
        SharedArena.sizeFloats(cursor, total_rows * q_dim); // q_rot
        SharedArena.sizeFloats(cursor, total_rows * kv_dim); // k_rot
        SharedArena.sizeFloats(cursor, total_rows * kv_dim); // v_buf
        SharedArena.sizeFloats(cursor, num_seqs * probs_per_seq); // attn_probs
        SharedArena.sizeFloats(cursor, total_rows * q_dim); // ctx_buf
        SharedArena.sizeFloats(cursor, total_rows * d); // h_mid
        SharedArena.sizeFloats(cursor, total_rows); // ffn_inv_rms
        SharedArena.sizeFloats(cursor, total_rows * d); // ffn_normed
        SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // gate
        SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // up
        SharedArena.sizeFloats(cursor, total_rows * cfg.d_ff); // ffn_hidden
    }
    SharedArena.sizeFloats(cursor, total_rows * d); // h_final_in
    SharedArena.sizeFloats(cursor, total_rows); // final_inv_rms
}

fn sizeStackCache(cursor: *usize, cfg: StackConfig, num_seqs: usize, seq_len: usize) void {
    sizeStackCacheWithSwa(cursor, cfg, num_seqs, seq_len, null);
}

// ---------------------------------------------------------------------------
// Metal-Accelerated PHOTON Trainer (Persistent Unified-Memory Workspace)
// ---------------------------------------------------------------------------

pub const MetalPhotonTrainer = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    config: PhotonConfig,
    params: MetalParamArena,
    act_arena: SharedArena,
    scratch_arena: SharedArena,
    layer_cache_pool: std.ArrayList(BatchedLayerCache),
    scores_scratch: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        train_kernels: *const TrainKernelLib,
        photon_kernels: *const PhotonKernelLib,
        profiler: ?*Profiler,
        cfg: PhotonConfig,
    ) Error!MetalPhotonTrainer {
        try cfg.validate();
        var params = try MetalParamArena.init(allocator, device, cfg);
        errdefer params.deinit();

        return .{
            .allocator = allocator,
            .device = device,
            .train_kernels = train_kernels,
            .photon_kernels = photon_kernels,
            .profiler = profiler,
            .config = cfg,
            .params = params,
            .act_arena = SharedArena.init(allocator),
            .scratch_arena = SharedArena.init(allocator),
            .layer_cache_pool = .empty,
            .scores_scratch = &.{},
        };
    }

    pub fn deinit(self: *MetalPhotonTrainer) void {
        if (self.scores_scratch.len > 0) self.allocator.free(self.scores_scratch);
        self.layer_cache_pool.deinit(self.allocator);
        self.scratch_arena.deinit();
        self.act_arena.deinit();
        self.params.deinit();
    }

    fn ensureScoresScratch(self: *MetalPhotonTrainer, len: usize) std.mem.Allocator.Error!void {
        if (self.scores_scratch.len >= len) return;
        if (self.scores_scratch.len > 0) self.allocator.free(self.scores_scratch);
        self.scores_scratch = try self.allocator.alloc(f32, len);
    }

    fn allocLayerCaches(self: *MetalPhotonTrainer, n_layers: usize) std.mem.Allocator.Error![]BatchedLayerCache {
        const start = self.layer_cache_pool.items.len;
        try self.layer_cache_pool.resize(self.allocator, start + n_layers);
        return self.layer_cache_pool.items[start .. start + n_layers];
    }

    fn batchedStackForward(
        self: *MetalPhotonTrainer,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        out: SharedView,
        sub_out: SharedView,
    ) Error!BatchedStackCache {
        return self.batchedStackForwardEx(cfg, stack_w, input, num_seqs, seq_len, pos_offset, null, out, sub_out);
    }

    fn canUseGpuAttention(self: *const MetalPhotonTrainer, cfg: StackConfig, swa_opt: ?autograd.SwaShape) bool {
        if (cfg.n_heads == 0 or cfg.n_kv_heads == 0 or cfg.head_dim == 0 or (cfg.n_heads % cfg.n_kv_heads) != 0) {
            return false;
        }
        if (swa_opt != null) {
            if ((cfg.head_dim % 2) != 0) return false;
            return self.train_kernels.batched_swa_prefix_attn_fwd_f32.thread_execution_width == 32 and
                self.train_kernels.batched_swa_prefix_attn_bwd_dq_f32.thread_execution_width == 32 and
                self.train_kernels.batched_swa_prefix_attn_bwd_dkv_f32.thread_execution_width == 32;
        }
        return self.train_kernels.batched_causal_attn_fwd_f32.thread_execution_width == 32 and
            self.train_kernels.batched_causal_attn_bwd_dq_f32.thread_execution_width == 32 and
            self.train_kernels.batched_causal_attn_bwd_dkv_f32.thread_execution_width == 32;
    }

    fn batchedStackForwardEx(
        self: *MetalPhotonTrainer,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        input: SharedView,
        num_seqs: usize,
        seq_len: usize,
        pos_offset: usize,
        swa_opt: ?autograd.SwaShape,
        out: SharedView,
        sub_out: SharedView,
    ) Error!BatchedStackCache {
        const total_rows = num_seqs * seq_len;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const use_gpu_attn = self.canUseGpuAttention(cfg, swa_opt);
        const probs_per_seq = if (swa_opt) |sw|
            cfg.n_heads * seq_len * (sw.r_1 + sw.swa_window + 1)
        else
            cfg.n_heads * (seq_len * (seq_len + 1) / 2);

        const layers = try self.allocLayerCaches(cfg.n_layers);
        for (layers) |*lc| {
            lc.* = .{
                .h_in = self.act_arena.allocFloats(total_rows * d),
                .attn_inv_rms = self.act_arena.allocFloats(total_rows),
                .attn_normed = self.act_arena.allocFloats(total_rows * d),
                .q_rot = self.act_arena.allocFloats(total_rows * q_dim),
                .k_rot = self.act_arena.allocFloats(total_rows * kv_dim),
                .v_buf = self.act_arena.allocFloats(total_rows * kv_dim),
                .attn_probs = self.act_arena.allocFloats(num_seqs * probs_per_seq),
                .ctx_buf = self.act_arena.allocFloats(total_rows * q_dim),
                .h_mid = self.act_arena.allocFloats(total_rows * d),
                .ffn_inv_rms = self.act_arena.allocFloats(total_rows),
                .ffn_normed = self.act_arena.allocFloats(total_rows * d),
                .gate = self.act_arena.allocFloats(total_rows * cfg.d_ff),
                .up = self.act_arena.allocFloats(total_rows * cfg.d_ff),
                .ffn_hidden = self.act_arena.allocFloats(total_rows * cfg.d_ff),
            };
        }
        const h_final_in = self.act_arena.allocFloats(total_rows * d);
        const final_inv_rms = self.act_arena.allocFloats(total_rows);

        @memcpy(h_final_in.data, input.data);
        @memcpy(layers[0].h_in.data, input.data);

        if (use_gpu_attn) {
            // Fuse the ENTIRE stack forward (all layers + GPU Causal/SWA attention + final RMSNorm)
            // into ONE CommandBuffer with zero inter-layer CPU-GPU sync stalls!
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            for (0..cfg.n_layers) |li| {
                const lw = &stack_w.layers[li];
                const lc = &layers[li];

                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, lw.attn_norm.slice, lc.attn_normed.slice, lc.attn_inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmul(&enc, lc.attn_normed.slice, lw.w_q.slice, null, lc.q_rot.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, lc.attn_normed.slice, lw.w_k.slice, null, lc.k_rot.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, lc.attn_normed.slice, lw.w_v.slice, null, lc.v_buf.slice, total_rows, kv_dim, d);
                enc.memoryBarrier();

                if (swa_opt) |sw| {
                    if (cfg.layerUsesRope(li)) {
                        try self.train_kernels.encodeBatchedSwaRope(&enc, lc.q_rot.slice, num_seqs, sw.num_chunks, sw.r_1, sw.c_1, sw.num_tokens, cfg.n_heads, cfg.head_dim, cfg.rope_theta, true);
                        try self.train_kernels.encodeBatchedSwaRope(&enc, lc.k_rot.slice, num_seqs, sw.num_chunks, sw.r_1, sw.c_1, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, true);
                        enc.memoryBarrier();
                    }
                    try self.train_kernels.encodeBatchedSwaPrefixAttnFwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        lc.ctx_buf.slice,
                        lc.attn_probs.slice,
                        num_seqs,
                        sw.num_chunks,
                        sw.r_1,
                        sw.c_1,
                        sw.num_tokens,
                        sw.swa_window,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                } else {
                    if (cfg.layerUsesRope(li)) {
                        if (cfg.rope_stride > 1.0) {
                            try self.photon_kernels.encodeBatchedRopeStride(&enc, lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                            try self.photon_kernels.encodeBatchedRopeStride(&enc, lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                        } else {
                            try self.train_kernels.encodeBatchedRope(&enc, lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                            try self.train_kernels.encodeBatchedRope(&enc, lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                        }
                        enc.memoryBarrier();
                    }
                    try self.train_kernels.encodeBatchedCausalAttnFwd(
                        &enc,
                        lc.q_rot.slice,
                        lc.k_rot.slice,
                        lc.v_buf.slice,
                        lc.ctx_buf.slice,
                        lc.attn_probs.slice,
                        num_seqs,
                        seq_len,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                }
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmul(&enc, lc.ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
                enc.memoryBarrier();
                try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, lc.h_mid.slice, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, lw.ffn_norm.slice, lc.ffn_normed.slice, lc.ffn_inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, lw.w_gate.slice, null, lc.gate.slice, total_rows, cfg.d_ff, d);
                try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, lw.w_up.slice, null, lc.up.slice, total_rows, cfg.d_ff, d);
                enc.memoryBarrier();
                try self.photon_kernels.encodeSiluMul(&enc, lc.gate.slice, lc.up.slice, lc.ffn_hidden.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmul(&enc, lc.ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
                enc.memoryBarrier();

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
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_stack");

            return .{
                .num_seqs = num_seqs,
                .seq_len = seq_len,
                .pos_offset = pos_offset,
                .swa = swa_opt,
                .used_gpu_attn = true,
                .layers = layers,
                .h_final_in = h_final_in,
                .final_inv_rms = final_inv_rms,
            };
        }

        // CPU fallback for unsupported GPU attention edge cases.
        const scores_len = if (swa_opt) |sw| sw.maxKeys() else seq_len;
        const cpu_probs_per_seq = if (swa_opt) |sw| cfg.n_heads * seq_len * sw.maxKeys() else probs_per_seq;
        try self.ensureScoresScratch(scores_len);

        // Encode layer 0 pre-attention (RMSNorm -> Q/K/V -> RoPE)
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            const lw0 = &stack_w.layers[0];
            const lc0 = &layers[0];

            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, lw0.attn_norm.slice, lc0.attn_normed.slice, lc0.attn_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmul(&enc, lc0.attn_normed.slice, lw0.w_q.slice, null, lc0.q_rot.slice, total_rows, q_dim, d);
            try self.train_kernels.encodeMatmul(&enc, lc0.attn_normed.slice, lw0.w_k.slice, null, lc0.k_rot.slice, total_rows, kv_dim, d);
            try self.train_kernels.encodeMatmul(&enc, lc0.attn_normed.slice, lw0.w_v.slice, null, lc0.v_buf.slice, total_rows, kv_dim, d);
            if (swa_opt == null and cfg.layerUsesRope(0)) {
                enc.memoryBarrier();
                if (cfg.rope_stride > 1.0) {
                    try self.photon_kernels.encodeBatchedRopeStride(&enc, lc0.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                    try self.photon_kernels.encodeBatchedRopeStride(&enc, lc0.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                } else {
                    try self.train_kernels.encodeBatchedRope(&enc, lc0.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                    try self.train_kernels.encodeBatchedRope(&enc, lc0.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                }
            }
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_pre_attn");
        }

        for (0..cfg.n_layers) |li| {
            const lw = &stack_w.layers[li];
            const lc = &layers[li];

            if (swa_opt) |sw| {
                const q_stride = seq_len * q_dim;
                const kv_stride = seq_len * kv_dim;
                for (0..num_seqs) |s_idx| {
                    const q_s = lc.q_rot.data[s_idx * q_stride ..][0..q_stride];
                    const k_s = lc.k_rot.data[s_idx * kv_stride ..][0..kv_stride];
                    const v_s = lc.v_buf.data[s_idx * kv_stride ..][0..kv_stride];
                    const p_s = lc.attn_probs.data[s_idx * cpu_probs_per_seq ..][0..cpu_probs_per_seq];
                    const c_s = lc.ctx_buf.data[s_idx * q_stride ..][0..q_stride];
                    if (cfg.layerUsesRope(li)) {
                        autograd.applySwaRopeForwardInPlace(q_s, sw, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
                        autograd.applySwaRopeForwardInPlace(k_s, sw, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
                    }
                    autograd.swaAttentionForward(cfg, sw, q_s, k_s, v_s, p_s, c_s, self.scores_scratch[0..scores_len]);
                }
            } else {
                // CPU SIMD causal attention directly over unified-memory buffers
                batchedCausalAttentionForward(
                    cfg,
                    num_seqs,
                    seq_len,
                    lc.q_rot.data,
                    lc.k_rot.data,
                    lc.v_buf.data,
                    lc.attn_probs.data,
                    lc.ctx_buf.data,
                    self.scores_scratch[0..seq_len],
                );
            }

            // Fuse O-proj + FFN + next layer's pre-attention (or final RMSNorm) into ONE CommandBuffer!
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            try self.train_kernels.encodeMatmul(&enc, lc.ctx_buf.slice, lw.w_o.slice, null, sub_out.slice, total_rows, d, q_dim);
            enc.memoryBarrier();
            try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, lc.h_mid.slice, total_rows * d);
            enc.memoryBarrier();
            try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, lw.ffn_norm.slice, lc.ffn_normed.slice, lc.ffn_inv_rms.slice, total_rows, d, cfg.norm_eps);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, lw.w_gate.slice, null, lc.gate.slice, total_rows, cfg.d_ff, d);
            try self.train_kernels.encodeMatmul(&enc, lc.ffn_normed.slice, lw.w_up.slice, null, lc.up.slice, total_rows, cfg.d_ff, d);
            enc.memoryBarrier();
            try self.photon_kernels.encodeSiluMul(&enc, lc.gate.slice, lc.up.slice, lc.ffn_hidden.slice, total_rows * cfg.d_ff);
            enc.memoryBarrier();
            try self.train_kernels.encodeMatmul(&enc, lc.ffn_hidden.slice, lw.w_down.slice, null, sub_out.slice, total_rows, d, cfg.d_ff);
            enc.memoryBarrier();

            if (li + 1 < cfg.n_layers) {
                const next_lw = &stack_w.layers[li + 1];
                const next_lc = &layers[li + 1];
                try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, next_lc.h_in.slice, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, next_lw.attn_norm.slice, next_lc.attn_normed.slice, next_lc.attn_inv_rms.slice, total_rows, d, cfg.norm_eps);
                enc.memoryBarrier();
                try self.train_kernels.encodeMatmul(&enc, next_lc.attn_normed.slice, next_lw.w_q.slice, null, next_lc.q_rot.slice, total_rows, q_dim, d);
                try self.train_kernels.encodeMatmul(&enc, next_lc.attn_normed.slice, next_lw.w_k.slice, null, next_lc.k_rot.slice, total_rows, kv_dim, d);
                try self.train_kernels.encodeMatmul(&enc, next_lc.attn_normed.slice, next_lw.w_v.slice, null, next_lc.v_buf.slice, total_rows, kv_dim, d);
                if (swa_opt == null and cfg.layerUsesRope(li + 1)) {
                    enc.memoryBarrier();
                    if (cfg.rope_stride > 1.0) {
                        try self.photon_kernels.encodeBatchedRopeStride(&enc, next_lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                        try self.photon_kernels.encodeBatchedRopeStride(&enc, next_lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, cfg.rope_stride, 1.0);
                    } else {
                        try self.train_kernels.encodeBatchedRope(&enc, next_lc.q_rot.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                        try self.train_kernels.encodeBatchedRope(&enc, next_lc.k_rot.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta, true);
                    }
                }
            } else {
                try self.train_kernels.encodeResidualAddSave(&enc, h_final_in.slice, sub_out.slice, null, total_rows * d);
                enc.memoryBarrier();
                try self.train_kernels.encodeRmsNormFwdTrain(&enc, h_final_in.slice, stack_w.final_norm.slice, out.slice, final_inv_rms.slice, total_rows, d, cfg.norm_eps);
            }

            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_layer");
        }

        return .{
            .num_seqs = num_seqs,
            .seq_len = seq_len,
            .pos_offset = pos_offset,
            .swa = swa_opt,
            .used_gpu_attn = false,
            .layers = layers,
            .h_final_in = h_final_in,
            .final_inv_rms = final_inv_rms,
        };
    }

    fn batchedStackBackward(
        self: *MetalPhotonTrainer,
        cfg: StackConfig,
        stack_w: *const MetalStackViews,
        stack_g: *const MetalStackViews,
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
    ) Error!void {
        const num_seqs = cache.num_seqs;
        const seq_len = cache.seq_len;
        const total_rows = num_seqs * seq_len;
        if (total_rows == 0) return;

        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;

        if (cache.used_gpu_attn) {
            // Fuse the ENTIRE stack backward (final RMSNorm bwd + all layers + GPU Causal/SWA attn bwd)
            // into ONE CommandBuffer with zero inter-layer CPU-GPU sync stalls!
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            var li: usize = cfg.n_layers;
            while (li > 0) {
                li -= 1;
                const lw = &stack_w.layers[li];
                const lg = &stack_g.layers[li];
                const lc = &cache.layers[li];

                if (li + 1 == cfg.n_layers) {
                    try self.train_kernels.encodeRmsNormBwd(
                        &enc,
                        cache.h_final_in.slice,
                        stack_w.final_norm.slice,
                        cache.final_inv_rms.slice,
                        d_out.slice,
                        dh.slice,
                        stack_g.final_norm.slice,
                        total_rows,
                        d,
                        false,
                        true,
                    );
                    enc.memoryBarrier();
                }

                // FFN backward: W_down -> SwiGLU -> W_gate + W_up -> ffn_norm -> W_o
                try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, lw.w_down.slice, d_ffn_hidden.slice, total_rows, d, cfg.d_ff, false);
                try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, lc.ffn_hidden.slice, lg.w_down.slice, total_rows, d, cfg.d_ff, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeSiluMulBwd(&enc, lc.gate.slice, lc.up.slice, d_ffn_hidden.slice, d_gate.slice, d_up.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, d_gate.slice, lw.w_gate.slice, d_normed.slice, total_rows, cfg.d_ff, d, false);
                try self.train_kernels.encodeMatmulGradW(&enc, d_gate.slice, lc.ffn_normed.slice, lg.w_gate.slice, total_rows, cfg.d_ff, d, true);
                try self.train_kernels.encodeMatmulGradW(&enc, d_up.slice, lc.ffn_normed.slice, lg.w_up.slice, total_rows, cfg.d_ff, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, d_up.slice, lw.w_up.slice, d_normed.slice, total_rows, cfg.d_ff, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeRmsNormBwd(
                    &enc,
                    lc.h_mid.slice,
                    lw.ffn_norm.slice,
                    lc.ffn_inv_rms.slice,
                    d_normed.slice,
                    dh.slice,
                    lg.ffn_norm.slice,
                    total_rows,
                    d,
                    true,
                    true,
                );
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, lw.w_o.slice, d_ctx.slice, total_rows, d, q_dim, false);
                try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, lc.ctx_buf.slice, lg.w_o.slice, total_rows, d, q_dim, true);
                enc.memoryBarrier();

                // GPU Causal / SWA attention backward + inverse RoPE
                if (cache.swa) |sw| {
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
                        sw.r_1,
                        sw.c_1,
                        sw.num_tokens,
                        sw.swa_window,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    );
                    enc.memoryBarrier();
                    if (cfg.layerUsesRope(li)) {
                        try self.train_kernels.encodeBatchedSwaRope(&enc, dq.slice, num_seqs, sw.num_chunks, sw.r_1, sw.c_1, sw.num_tokens, cfg.n_heads, cfg.head_dim, cfg.rope_theta, false);
                        try self.train_kernels.encodeBatchedSwaRope(&enc, dk.slice, num_seqs, sw.num_chunks, sw.r_1, sw.c_1, sw.num_tokens, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, false);
                        enc.memoryBarrier();
                    }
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
                    if (cfg.layerUsesRope(li)) {
                        if (cfg.rope_stride > 1.0) {
                            try self.photon_kernels.encodeBatchedRopeStride(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride, -1.0);
                            try self.photon_kernels.encodeBatchedRopeStride(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride, -1.0);
                        } else {
                            try self.train_kernels.encodeBatchedRope(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                            try self.train_kernels.encodeBatchedRope(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                        }
                        enc.memoryBarrier();
                    }
                }

                try self.train_kernels.encodeMatmulGradX(&enc, dq.slice, lw.w_q.slice, d_normed.slice, total_rows, q_dim, d, false);
                try self.train_kernels.encodeMatmulGradW(&enc, dq.slice, lc.attn_normed.slice, lg.w_q.slice, total_rows, q_dim, d, true);
                try self.train_kernels.encodeMatmulGradW(&enc, dk.slice, lc.attn_normed.slice, lg.w_k.slice, total_rows, kv_dim, d, true);
                try self.train_kernels.encodeMatmulGradW(&enc, dv.slice, lc.attn_normed.slice, lg.w_v.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, dk.slice, lw.w_k.slice, d_normed.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, dv.slice, lw.w_v.slice, d_normed.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeRmsNormBwd(
                    &enc,
                    lc.h_in.slice,
                    lw.attn_norm.slice,
                    lc.attn_inv_rms.slice,
                    d_normed.slice,
                    dh.slice,
                    lg.attn_norm.slice,
                    total_rows,
                    d,
                    true,
                    true,
                );
                enc.memoryBarrier();

                if (li == 0) {
                    try self.train_kernels.encodeResidualAddSave(&enc, d_input_accum.slice, dh.slice, null, total_rows * d);
                }
            }

            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_stack");
            return;
        }

        // CPU fallback for unsupported GPU attention edge cases.
        const scores_len = if (cache.swa) |sw| sw.maxKeys() else seq_len;
        try self.ensureScoresScratch(scores_len);

        // Begin first CommandBuffer with final RMSNorm backward + top layer FFN & W_o backward
        var li: usize = cfg.n_layers;
        while (li > 0) {
            li -= 1;
            const lw = &stack_w.layers[li];
            const lg = &stack_g.layers[li];
            const lc = &cache.layers[li];

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();

                if (li + 1 == cfg.n_layers) {
                    try self.train_kernels.encodeRmsNormBwd(
                        &enc,
                        cache.h_final_in.slice,
                        stack_w.final_norm.slice,
                        cache.final_inv_rms.slice,
                        d_out.slice,
                        dh.slice,
                        stack_g.final_norm.slice,
                        total_rows,
                        d,
                        false,
                        true,
                    );
                    enc.memoryBarrier();
                }

                // FFN backward: W_down -> SwiGLU -> W_gate + W_up -> ffn_norm -> W_o
                try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, lw.w_down.slice, d_ffn_hidden.slice, total_rows, d, cfg.d_ff, false);
                try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, lc.ffn_hidden.slice, lg.w_down.slice, total_rows, d, cfg.d_ff, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeSiluMulBwd(&enc, lc.gate.slice, lc.up.slice, d_ffn_hidden.slice, d_gate.slice, d_up.slice, total_rows * cfg.d_ff);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, d_gate.slice, lw.w_gate.slice, d_normed.slice, total_rows, cfg.d_ff, d, false);
                try self.train_kernels.encodeMatmulGradW(&enc, d_gate.slice, lc.ffn_normed.slice, lg.w_gate.slice, total_rows, cfg.d_ff, d, true);
                try self.train_kernels.encodeMatmulGradW(&enc, d_up.slice, lc.ffn_normed.slice, lg.w_up.slice, total_rows, cfg.d_ff, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, d_up.slice, lw.w_up.slice, d_normed.slice, total_rows, cfg.d_ff, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeRmsNormBwd(
                    &enc,
                    lc.h_mid.slice,
                    lw.ffn_norm.slice,
                    lc.ffn_inv_rms.slice,
                    d_normed.slice,
                    dh.slice,
                    lg.ffn_norm.slice,
                    total_rows,
                    d,
                    true,
                    true,
                );
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, dh.slice, lw.w_o.slice, d_ctx.slice, total_rows, d, q_dim, false);
                try self.train_kernels.encodeMatmulGradW(&enc, dh.slice, lc.ctx_buf.slice, lg.w_o.slice, total_rows, d, q_dim, true);

                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_ffn_wo");
            }

            if (cache.swa) |sw| {
                const q_stride = seq_len * q_dim;
                const kv_stride = seq_len * kv_dim;
                const probs_per_seq = cfg.n_heads * seq_len * sw.maxKeys();
                @memset(dq.data[0 .. total_rows * q_dim], 0.0);
                @memset(dk.data[0 .. total_rows * kv_dim], 0.0);
                @memset(dv.data[0 .. total_rows * kv_dim], 0.0);
                for (0..num_seqs) |s_idx| {
                    const q_s = lc.q_rot.data[s_idx * q_stride ..][0..q_stride];
                    const k_s = lc.k_rot.data[s_idx * kv_stride ..][0..kv_stride];
                    const v_s = lc.v_buf.data[s_idx * kv_stride ..][0..kv_stride];
                    const p_s = lc.attn_probs.data[s_idx * probs_per_seq ..][0..probs_per_seq];
                    const dctx_s = d_ctx.data[s_idx * q_stride ..][0..q_stride];
                    const dq_s = dq.data[s_idx * q_stride ..][0..q_stride];
                    const dk_s = dk.data[s_idx * kv_stride ..][0..kv_stride];
                    const dv_s = dv.data[s_idx * kv_stride ..][0..kv_stride];
                    autograd.swaAttentionBackward(cfg, sw, q_s, k_s, v_s, p_s, dctx_s, dq_s, dk_s, dv_s, self.scores_scratch[0..scores_len]);
                    if (cfg.layerUsesRope(li)) {
                        autograd.applySwaRopeBackwardInPlace(dq_s, sw, cfg.n_heads, cfg.head_dim, cfg.rope_theta);
                        autograd.applySwaRopeBackwardInPlace(dk_s, sw, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
                    }
                }
            } else {
                // CPU SIMD causal attention backward
                batchedCausalAttentionBackward(
                    cfg,
                    num_seqs,
                    seq_len,
                    lc.q_rot.data,
                    lc.k_rot.data,
                    lc.v_buf.data,
                    lc.attn_probs.data,
                    d_ctx.data[0 .. total_rows * q_dim],
                    dq.data[0 .. total_rows * q_dim],
                    dk.data[0 .. total_rows * kv_dim],
                    dv.data[0 .. total_rows * kv_dim],
                    self.scores_scratch[0..seq_len],
                );
            }

            // RoPE backward + Q/K/V backward + attn_norm backward (+ final d_input_accum if li == 0)
            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();

                if (cache.swa == null and cfg.layerUsesRope(li)) {
                    if (cfg.rope_stride > 1.0) {
                        try self.photon_kernels.encodeBatchedRopeStride(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride, -1.0);
                        try self.photon_kernels.encodeBatchedRopeStride(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, cfg.rope_stride, -1.0);
                    } else {
                        try self.train_kernels.encodeBatchedRope(&enc, dq.slice, num_seqs, seq_len, cfg.n_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                        try self.train_kernels.encodeBatchedRope(&enc, dk.slice, num_seqs, seq_len, cfg.n_kv_heads, cfg.head_dim, cache.pos_offset, cfg.rope_theta, false);
                    }
                    enc.memoryBarrier();
                }

                try self.train_kernels.encodeMatmulGradX(&enc, dq.slice, lw.w_q.slice, d_normed.slice, total_rows, q_dim, d, false);
                try self.train_kernels.encodeMatmulGradW(&enc, dq.slice, lc.attn_normed.slice, lg.w_q.slice, total_rows, q_dim, d, true);
                try self.train_kernels.encodeMatmulGradW(&enc, dk.slice, lc.attn_normed.slice, lg.w_k.slice, total_rows, kv_dim, d, true);
                try self.train_kernels.encodeMatmulGradW(&enc, dv.slice, lc.attn_normed.slice, lg.w_v.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, dk.slice, lw.w_k.slice, d_normed.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeMatmulGradX(&enc, dv.slice, lw.w_v.slice, d_normed.slice, total_rows, kv_dim, d, true);
                enc.memoryBarrier();

                try self.train_kernels.encodeRmsNormBwd(
                    &enc,
                    lc.h_in.slice,
                    lw.attn_norm.slice,
                    lc.attn_inv_rms.slice,
                    d_normed.slice,
                    dh.slice,
                    lg.attn_norm.slice,
                    total_rows,
                    d,
                    true,
                    true,
                );

                if (li == 0) {
                    enc.memoryBarrier();
                    try self.train_kernels.encodeResidualAddSave(&enc, d_input_accum.slice, dh.slice, null, total_rows * d);
                }

                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_qkv");
            }
        }
    }

    fn computeRequiredArenaBytes(
        cfg: *const PhotonConfig,
        batch_size: usize,
        seq_len: usize,
    ) photon.Error!struct { act_bytes: usize, scratch_bytes: usize } {
        const num_levels = cfg.num_levels;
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

        var act: usize = 0;
        SharedArena.sizeFloats(&act, batch_size * seq_len * cfg.d_0_enc); // enc_token_inputs
        SharedArena.sizeFloats(&act, batch_size * seq_len * d_0_dec); // dec_token_inputs
        SharedArena.sizeFloats(&act, batch_size * n_counts[num_levels] * d_model); // top_shifted_latents
        SharedArena.sizeFloats(&act, batch_size * seq_len * vocab_size); // logits
        SharedArena.sizeFloats(&act, batch_size * seq_len * vocab_size); // d_logits
        SharedArena.sizeFloats(&act, batch_size * seq_len * cfg.d_0_enc); // d_enc_token_inputs
        SharedArena.sizeFloats(&act, batch_size * seq_len * d_0_dec); // d_dec_token_inputs
        SharedArena.sizeFloats(&act, batch_size * n_counts[num_levels] * d_model); // d_top_shifted_latents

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
                SharedArena.sizeFloats(&act, total_chunks * flat_in); // packed_in (always reserve)
                switch (cfg.chunkerTypeAt(lvl)) {
                    .concat => {},
                    .rmsnorm_linear => {
                        SharedArena.sizeFloats(&act, total_chunks * flat_in); // aux normed
                        SharedArena.sizeFloats(&act, total_chunks); // inv_rms
                    },
                    .pos_linear => {
                        SharedArena.sizeFloats(&act, total_chunks * flat_in); // aux shifted
                    },
                    .linear => {},
                }
                sizeStackCache(&act, StackConfig.fromPhotonEncoder(cfg, lvl), batch_size, q_l);
                if (total_chunks > max_stack_rows) max_stack_rows = total_chunks;
            }

            if (lvl == 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const sw = autograd.SwaShape{
                    .num_chunks = num_active_chunks,
                    .r_1 = r_l,
                    .c_1 = c_l,
                    .num_tokens = num_tokens,
                    .swa_window = cfg.local_swa_window,
                };
                const seq_rows = sw.seqRows();
                const rows = batch_size * seq_rows;
                SharedArena.sizeFloats(&act, rows * d_dec); // dec_full_in
                SharedArena.sizeFloats(&act, rows * d_dec); // dec_full_out
                sizeStackCacheWithSwa(&act, StackConfig.fromPhotonDecoder(cfg, 0), batch_size, seq_rows, sw);
                if (rows > max_stack_rows) max_stack_rows = rows;
            } else {
                const full_chunks = n_child / c_l;
                const tail_m = n_child - full_chunks * c_l;
                const dec_sc = StackConfig.fromPhotonDecoder(cfg, lvl);
                if (full_chunks > 0) {
                    const local_len = r_l + c_l - 1;
                    const rows = batch_size * full_chunks * local_len;
                    SharedArena.sizeFloats(&act, rows * d_dec); // dec_full_in
                    SharedArena.sizeFloats(&act, rows * d_dec); // dec_full_out
                    sizeStackCache(&act, dec_sc, batch_size * full_chunks, local_len);
                    if (rows > max_stack_rows) max_stack_rows = rows;
                }
                if (tail_m > 0) {
                    const local_len = r_l + tail_m - 1;
                    const rows = batch_size * local_len;
                    SharedArena.sizeFloats(&act, rows * d_dec); // dec_tail_in
                    SharedArena.sizeFloats(&act, rows * d_dec); // dec_tail_out
                    sizeStackCache(&act, dec_sc, batch_size, local_len);
                    if (rows > max_stack_rows) max_stack_rows = rows;
                }
            }
        }

        // Scratch arena for forward/backward temporary tensors (reused across stacks/levels)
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

        return .{ .act_bytes = act + 4096, .scratch_bytes = scr + 4096 };
    }

    /// Runs a batched Metal-accelerated PHOTON forward (and optionally backward) pass over
    /// `batch_tokens` (all of equal length `seq_len`), accumulating gradients into `self.params.g`.
    /// When `do_backward == false`, computes exact token NLL / PPL / L_rec without running backward.
    pub fn forwardBackwardBatch(
        self: *MetalPhotonTrainer,
        batch_tokens: []const []const u32,
        valid_mask_single: ?[]const bool,
        loss_cfg: LossConfig,
        loss_scale: f32,
        do_backward: bool,
    ) Error!LossResult {
        if (batch_tokens.len == 0) return error.EmptyBatch;
        const batch_size = batch_tokens.len;
        const seq_len = batch_tokens[0].len;
        for (batch_tokens[1..]) |toks| {
            if (toks.len != seq_len) return error.MismatchedSequenceLength;
        }
        if (valid_mask_single != null and batch_size != 1) {
            return error.UnsupportedBatchMask;
        }

        const cfg = &self.config;
        if (!std.math.isFinite(loss_cfg.alpha) or loss_cfg.alpha < 0.0) {
            return error.InvalidLossWeight;
        }
        if (!std.math.isFinite(loss_cfg.rec_eps) or loss_cfg.rec_eps <= 0.0) {
            return error.InvalidHyperparameter;
        }
        if (loss_cfg.rec_loss_include_token_level and cfg.d_0_enc != cfg.d0Dec()) {
            return error.IncompatibleRecLossDims;
        }

        const valid_len = try photon.forward.validateRightPaddingMask(seq_len, valid_mask_single);
        if (valid_len < 2) return error.InsufficientTokensForLoss;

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

        const sizes = try computeRequiredArenaBytes(cfg, batch_size, seq_len);
        try self.act_arena.ensureCapacity(self.device, sizes.act_bytes);
        try self.scratch_arena.ensureCapacity(self.device, sizes.scratch_bytes);
        self.act_arena.reset();
        self.layer_cache_pool.clearRetainingCapacity();
        try self.layer_cache_pool.ensureTotalCapacity(self.allocator, num_levels * 3 * cfg.maxStackLayers());

        // 1. Embeddings on CPU directly into unified memory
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

        // Scratch view for forward sub_out
        self.scratch_arena.reset();
        var max_stack_rows: usize = 0;
        for (0..num_levels) |lvl| {
            const l = lvl + 1;
            const c_l = cfg.chunk_sizes[lvl];
            const r_l = cfg.prefix_lens[lvl];
            const n_child = n_counts[l - 1];
            const q_l = q_counts[l];
            if (batch_size * q_l > max_stack_rows) max_stack_rows = batch_size * q_l;
            if (lvl == 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const r = batch_size * (num_active_chunks * r_l + num_tokens);
                if (r > max_stack_rows) max_stack_rows = r;
            } else {
                const full_chunks = n_child / c_l;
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

        // 2. Per-level forward caches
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

        // 3. Bottom-up full-chunks-only encoding (l = 1 .. L)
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
                    try self.train_kernels.encodeMatmul(&enc, normed.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_chunker");
                    c_cache.aux = normed;
                    c_cache.inv_rms = inv_rms;
                },
                .pos_linear => |cw| {
                    const shifted = self.act_arena.allocFloats(total_chunks * flat_in);
                    for (0..total_chunks) |g| {
                        const base = g * flat_in;
                        for (0..flat_in) |k| {
                            shifted.data[base + k] = packed_in.data[base + k] + cw.pos_emb.data[k];
                        }
                    }
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try self.train_kernels.encodeMatmul(&enc, shifted.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_chunker");
                    c_cache.aux = shifted;
                },
                .linear => |cw| {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    try self.train_kernels.encodeMatmul(&enc, packed_in.slice, cw.proj_weight.slice, cw.proj_bias.slice, level_caches[lvl].agg_summaries.slice, total_chunks, d_model, flat_in);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_chunker");
                },
            }
            level_caches[lvl].chunker_cache = c_cache;

            level_caches[lvl].enc_stack_cache = try self.batchedStackForward(
                StackConfig.fromPhotonEncoder(cfg, lvl),
                &self.params.w.levels[lvl].encoder,
                level_caches[lvl].agg_summaries,
                batch_size,
                q_l,
                0,
                level_caches[lvl].enc_states,
                fwd_sub_out,
            );
        }

        // 4. Single causal shift at top level (l = L) for each sequence in batch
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

        // 5. Top-down tree-aligned recursive decoding (l = L .. 1)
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

            // Batched converter projection across all `batch_size * n_curr` chunks
            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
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
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_converter");
            }

            if (lvl == 0) {
                const num_tokens = seq_len - 1;
                const num_active_chunks = ((num_tokens - 1) / c_l) + 1;
                const sw = autograd.SwaShape{
                    .num_chunks = num_active_chunks,
                    .r_1 = r_l,
                    .c_1 = c_l,
                    .num_tokens = num_tokens,
                    .swa_window = cfg.local_swa_window,
                };
                const pref_rows = sw.prefRows();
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

                level_caches[0].dec_full_in = dec_in;
                level_caches[0].dec_full_out = dec_out;
                level_caches[0].dec_full_cache = try self.batchedStackForwardEx(
                    StackConfig.fromPhotonDecoder(cfg, 0),
                    &self.params.w.levels[0].decoder,
                    dec_in,
                    batch_size,
                    seq_rows,
                    0,
                    sw,
                    dec_out,
                    fwd_sub_out,
                );

                for (0..batch_size) |b| {
                    const src = dec_out.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    const dst = level_caches[0].dec_reconstructions.data[b * seq_len * d_dec ..][0 .. seq_len * d_dec];
                    @memcpy(dst[0..d_dec], src[(r_l - 1) * d_dec .. r_l * d_dec]);
                    @memcpy(dst[d_dec .. seq_len * d_dec], src[pref_rows * d_dec .. seq_rows * d_dec]);
                }
            } else {
                const hist_stream: SharedView = level_caches[lvl - 1].enc_states;
                const hist_seq_len = q_counts[l - 1];

                const full_chunks = n_child / c_l;
                const tail_m = n_child - full_chunks * c_l;

                // 5a. All full-size local chunks (`batch_size * full_chunks` sequences of length `r_l + c_l - 1`) in ONE batched stack!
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
                    level_caches[lvl].dec_full_cache = try self.batchedStackForward(
                        StackConfig.fromPhotonDecoder(cfg, lvl),
                        &self.params.w.levels[lvl].decoder,
                        dec_in,
                        total_chunks,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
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

                // 5b. Optional partial tail chunk (`tail_m < c_l`, only when `n_child % c_l != 0`)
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
                    level_caches[lvl].dec_tail_cache = try self.batchedStackForward(
                        StackConfig.fromPhotonDecoder(cfg, lvl),
                        &self.params.w.levels[lvl].decoder,
                        dec_in,
                        batch_size,
                        local_len,
                        0,
                        dec_out,
                        fwd_sub_out,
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

        // 6. Batched LM head logits `[B * T, V]`
        const logits = self.act_arena.allocFloats(batch_size * seq_len * vocab_size);
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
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
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_fwd_lm_head");
        }

        // 7. Token NLL + exact d_logits
        const d_logits = self.act_arena.allocFloats(batch_size * seq_len * vocab_size);
        if (do_backward) @memset(d_logits.data, 0.0);

        const num_targets_per_seq = valid_len - 1;
        const inv_num_targets: f32 = 1.0 / @as(f32, @floatFromInt(num_targets_per_seq));
        const token_grad_scale: f32 = loss_scale * inv_num_targets;
        var total_nll_sum: f64 = 0.0;

        for (batch_tokens, 0..) |toks, b| {
            var seq_nll: f32 = 0.0;
            for (1..valid_len) |p| {
                const target = toks[p];
                const row_idx = b * seq_len + p;
                const row = logits.data[row_idx * vocab_size ..][0..vocab_size];

                var max_val: f32 = -std.math.inf(f32);
                for (row) |v| {
                    if (v > max_val) max_val = v;
                }
                var sum_exp: f32 = 0.0;
                if (do_backward) {
                    const d_row = d_logits.data[row_idx * vocab_size ..][0..vocab_size];
                    for (0..vocab_size) |v| {
                        const e = @exp(row[v] - max_val);
                        d_row[v] = e;
                        sum_exp += e;
                    }
                    const log_sum_exp = max_val + @log(sum_exp);
                    seq_nll += log_sum_exp - row[target];

                    const inv_sum = 1.0 / sum_exp;
                    for (0..vocab_size) |v| {
                        const prob = d_row[v] * inv_sum;
                        d_row[v] = (prob - @as(f32, if (v == target) 1.0 else 0.0)) * token_grad_scale;
                    }
                } else {
                    for (0..vocab_size) |v| {
                        sum_exp += @exp(row[v] - max_val);
                    }
                    seq_nll += (max_val + @log(sum_exp)) - row[target];
                }
            }
            total_nll_sum += @as(f64, @floatCast(seq_nll * inv_num_targets));
        }

        const mean_token_nll: f32 = @floatCast(total_nll_sum / @as(f64, @floatFromInt(batch_size)));
        const perplexity = @exp(mean_token_nll);

        // 8. Recursive Consistency Loss L_rec (PHOTON_SPEC §7.1 Eq. 1)
        var per_level_rec: [MAX_LEVELS]f32 = @splat(0.0);
        var per_level_chunks: [MAX_LEVELS]usize = @splat(0);
        var rec_loss: f32 = 0.0;

        const start_lvl: usize = if (loss_cfg.rec_loss_include_token_level) 0 else 1;
        var active_levels_with_data: usize = 0;
        var rec_level_sum: f64 = 0.0;

        for (start_lvl..num_levels) |lvl| {
            const unit_stride = try cfg.cumStride(lvl);
            const num_valid_units = valid_len / unit_stride;
            per_level_chunks[lvl] = num_valid_units;
            if (num_valid_units == 0) continue;

            const d = cfg.decoderDimAt(lvl);
            const pred_stride = n_counts[lvl] * d;
            const tgt_stride = (if (lvl == 0) seq_len else q_counts[lvl]) * d;
            const pred_all = level_caches[lvl].dec_reconstructions.data;
            const tgt_all: []const f32 = if (lvl == 0)
                enc_token_inputs.data
            else
                level_caches[lvl - 1].enc_states.data;

            var batch_dist_sum: f64 = 0.0;
            for (0..batch_size) |b| {
                const pred_b = pred_all[b * pred_stride ..];
                const tgt_b = tgt_all[b * tgt_stride ..];
                var dist_sum: f32 = 0.0;
                for (0..num_valid_units) |k| {
                    dist_sum += photon.loss.cosineDistance(
                        pred_b[k * d ..][0..d],
                        tgt_b[k * d ..][0..d],
                        loss_cfg.rec_eps,
                    );
                }
                batch_dist_sum += @as(f64, @floatCast(dist_sum / @as(f32, @floatFromInt(num_valid_units))));
            }
            const lvl_mean: f32 = @floatCast(batch_dist_sum / @as(f64, @floatFromInt(batch_size)));
            per_level_rec[lvl] = lvl_mean;
            rec_level_sum += @as(f64, @floatCast(lvl_mean));
            active_levels_with_data += 1;
        }

        if (active_levels_with_data > 0) {
            rec_loss = @floatCast(rec_level_sum / @as(f64, @floatFromInt(active_levels_with_data)));
        }

        const total_loss = mean_token_nll + loss_cfg.alpha * rec_loss;

        if (!do_backward) {
            return .{
                .token_nll = mean_token_nll,
                .perplexity = perplexity,
                .rec_loss = rec_loss,
                .total_loss = total_loss,
                .valid_token_targets = batch_size * num_targets_per_seq,
                .per_level_rec_loss = per_level_rec,
                .per_level_valid_chunks = per_level_chunks,
                .stop_grad_target = loss_cfg.stop_grad_target,
            };
        }

        // -------------------------------------------------------------------
        // Reverse-Mode Backward Pass (Metal GEMMs + Unified-Memory Exact Ops)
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

        // Allocate backward scratch views once from scratch_arena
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

        // B1. LM head backward -> `d_dec_recs[0]` and `params.g.lm_head`
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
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
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_lm_head");
        }

        // B2. Recursive consistency loss backward (if alpha > 0)
        if (loss_cfg.alpha > 0.0 and active_levels_with_data > 0) {
            const inv_active = 1.0 / @as(f32, @floatFromInt(active_levels_with_data));
            for (start_lvl..num_levels) |lvl| {
                const num_valid_units = per_level_chunks[lvl];
                if (num_valid_units == 0) continue;

                const d = cfg.decoderDimAt(lvl);
                const pred_stride = n_counts[lvl] * d;
                const tgt_stride = (if (lvl == 0) seq_len else q_counts[lvl]) * d;
                const pred_all = level_caches[lvl].dec_reconstructions.data;
                const tgt_all: []const f32 = if (lvl == 0)
                    enc_token_inputs.data
                else
                    level_caches[lvl - 1].enc_states.data;
                const d_tgt_all: ?[]f32 = if (loss_cfg.stop_grad_target)
                    null
                else if (lvl == 0)
                    d_enc_token_inputs.data
                else
                    d_enc_states[lvl - 1].data;

                const w_rec = loss_scale * loss_cfg.alpha * inv_active / @as(f32, @floatFromInt(num_valid_units));
                for (0..batch_size) |b| {
                    const pred_b = pred_all[b * pred_stride ..];
                    const tgt_b = tgt_all[b * tgt_stride ..];
                    const d_pred_b = d_dec_recs[lvl].data[b * pred_stride ..];
                    const d_tgt_b: ?[]f32 = if (d_tgt_all) |dt| dt[b * tgt_stride ..] else null;
                    for (0..num_valid_units) |k| {
                        autograd.cosineDistanceBackward(
                            pred_b[k * d ..][0..d],
                            tgt_b[k * d ..][0..d],
                            loss_cfg.rec_eps,
                            w_rec,
                            d_pred_b[k * d ..][0..d],
                            if (d_tgt_b) |dt| dt[k * d ..][0..d] else null,
                        );
                    }
                }
            }
        }

        // B3. Top-down decoder backward — bottom-up `lvl = 0 .. L - 1`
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

            if (lvl == 0) {
                const cache_swa = &level_caches[0].dec_full_cache.?;
                const sw = cache_swa.swa.?;
                const pref_rows = sw.prefRows();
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

                try self.batchedStackBackward(
                    StackConfig.fromPhotonDecoder(cfg, 0),
                    &self.params.w.levels[0].decoder,
                    &self.params.g.levels[0].decoder,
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
                );

                for (0..batch_size) |b| {
                    const src_li = d_li.data[b * seq_rows * d_dec ..][0 .. seq_rows * d_dec];
                    @memcpy(d_u.data[b * n_curr * r_l * d_dec ..][0 .. pref_rows * d_dec], src_li[0 .. pref_rows * d_dec]);
                    const dst_tok = d_dec_token_inputs.data[b * seq_len * d_dec ..][0 .. sw.num_tokens * d_dec];
                    const src_tok = src_li[pref_rows * d_dec .. seq_rows * d_dec];
                    for (dst_tok, src_tok) |*dv_e, sv_e| dv_e.* += sv_e;
                }
            } else {
                const d_hist_stream: []f32 = d_enc_states[lvl - 1].data;
                const hist_seq_len = q_counts[l - 1];
                const start_off = (r_l - 1) * d_dec;

                // B3a. Full chunks batched decoder backward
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

                    try self.batchedStackBackward(
                        StackConfig.fromPhotonDecoder(cfg, lvl),
                        &self.params.w.levels[lvl].decoder,
                        &self.params.g.levels[lvl].decoder,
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

                // B3b. Tail chunk decoder backward (if partial)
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

                    try self.batchedStackBackward(
                        StackConfig.fromPhotonDecoder(cfg, lvl),
                        &self.params.w.levels[lvl].decoder,
                        &self.params.g.levels[lvl].decoder,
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

            // Converter backward -> accumulates into `d_top_shifted_latents` or `d_dec_recs[lvl + 1]`
            const cond_latents: SharedView = if (lvl == top_lvl)
                top_shifted_latents
            else
                level_caches[lvl + 1].dec_reconstructions;
            const d_cond_accum: SharedView = if (lvl == top_lvl)
                d_top_shifted_latents
            else
                d_dec_recs[lvl + 1];

            {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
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
                enc.end();
                _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_converter");
            }
        }

        // B4. Top-level shift backward
        for (0..batch_size) |b| {
            const src = d_top_shifted_latents.data[b * n_top * d_model ..][0 .. n_top * d_model];
            if (self.params.g.start_latent) |g_sl| {
                for (0..d_model) |i| g_sl.data[i] += src[i];
            }
            if (n_top > 1) {
                const dst = d_enc_states[top_lvl].data[b * q_top * d_model ..][0 .. (n_top - 1) * d_model];
                for (0..(n_top - 1) * d_model) |i| dst[i] += src[d_model + i];
            }
        }

        // B5. Bottom-up encoder backward — top-down `lvl = L - 1 .. 0`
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

            try self.batchedStackBackward(
                StackConfig.fromPhotonEncoder(cfg, lvl),
                &self.params.w.levels[lvl].encoder,
                &self.params.g.levels[lvl].encoder,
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
            );

            // Chunker backward
            const d_prev_enc: SharedView = if (lvl == 0) d_enc_token_inputs else d_enc_states[lvl - 1];
            const c_cache = &level_caches[lvl].chunker_cache;
            const d_chunk_in = SharedView{
                .slice = d_chunk_in_buf.slice,
                .data = d_chunk_in_buf.data[0 .. total_chunks * flat_in],
            };
            @memset(d_chunk_in.data, 0.0);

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
                    try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_c_normed.slice, total_chunks, d_model, flat_in, false);
                    try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.aux.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                    try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                    enc.memoryBarrier();
                    try self.train_kernels.encodeRmsNormBwd(
                        &enc,
                        c_cache.packed_in.?.slice,
                        cw.norm_weight.slice,
                        c_cache.inv_rms.?.slice,
                        d_c_normed.slice,
                        d_chunk_in.slice,
                        cg.norm_weight.slice,
                        total_chunks,
                        flat_in,
                        false,
                        true,
                    );
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_chunker");
                },
                .pos_linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.pos_linear;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                    try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.aux.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                    try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_chunker");
                    for (0..total_chunks) |g| {
                        const base = g * flat_in;
                        for (0..flat_in) |k| {
                            cg.pos_emb.data[k] += d_chunk_in.data[base + k];
                        }
                    }
                },
                .linear => |cw| {
                    const cg = self.params.g.levels[lvl].chunker.linear;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    try self.train_kernels.encodeMatmulGradX(&enc, d_agg.slice, cw.proj_weight.slice, d_chunk_in.slice, total_chunks, d_model, flat_in, false);
                    try self.train_kernels.encodeMatmulGradW(&enc, d_agg.slice, c_cache.packed_in.?.slice, cg.proj_weight.slice, total_chunks, d_model, flat_in, true);
                    try self.train_kernels.encodeBiasGrad(&enc, d_agg.slice, cg.proj_bias.slice, total_chunks, d_model, true);
                    enc.end();
                    _ = try TrainKernelLib.submitAndProfile(&cmd, self.profiler, "train_bwd_chunker");
                },
            }

            // Unpack & accumulate `d_chunk_in` into `d_prev_enc`
            const is_contiguous = (prev_q == q_l * c_l);
            if (is_contiguous) {
                for (d_prev_enc.data[0 .. total_chunks * flat_in], d_chunk_in.data) |*dv_e, sv_e| {
                    dv_e.* += sv_e;
                }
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

        // B6. Embedding lookup backward directly on unified memory
        const g_enc_emb = self.params.g.enc_embed.data;
        const g_dec_emb = self.params.g.dec_embed.data;
        for (batch_tokens, 0..) |toks, b| {
            for (toks, 0..) |tok, p| {
                const row_idx = b * seq_len + p;
                const enc_dst = g_enc_emb[@as(usize, tok) * cfg.d_0_enc ..][0..cfg.d_0_enc];
                const enc_src = d_enc_token_inputs.data[row_idx * cfg.d_0_enc ..][0..cfg.d_0_enc];
                for (enc_dst, enc_src) |*dv_e, sv_e| dv_e.* += sv_e;

                const dec_dst = g_dec_emb[@as(usize, tok) * d_0_dec ..][0..d_0_dec];
                const dec_src = d_dec_token_inputs.data[row_idx * d_0_dec ..][0..d_0_dec];
                for (dec_dst, dec_src) |*dv_e, sv_e| dv_e.* += sv_e;
            }
        }

        return .{
            .token_nll = mean_token_nll,
            .perplexity = perplexity,
            .rec_loss = rec_loss,
            .total_loss = total_loss,
            .valid_token_targets = batch_size * num_targets_per_seq,
            .per_level_rec_loss = per_level_rec,
            .per_level_valid_chunks = per_level_chunks,
            .stop_grad_target = loss_cfg.stop_grad_target,
        };
    }

    /// Evaluates token-only NLL, PPL (`exp(token_nll)`), and `L_rec` over `windows` in GPU batches.
    pub fn evalWindowsMetal(
        self: *MetalPhotonTrainer,
        windows: []const []const u32,
        loss_cfg: LossConfig,
        eval_batch_size: usize,
    ) Error!EvalMetrics {
        if (windows.len == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const bs = @max(eval_batch_size, 1);
        var total_nll: f64 = 0.0;
        var total_rec: f64 = 0.0;
        var total_targets: usize = 0;

        var idx: usize = 0;
        while (idx < windows.len) {
            const end = @min(idx + bs, windows.len);
            const slice = windows[idx..end];
            const res = try self.forwardBackwardBatch(slice, null, loss_cfg, 0.0, false);
            const w_f: f64 = @floatFromInt(res.valid_token_targets);
            total_nll += @as(f64, @floatCast(res.token_nll)) * w_f;
            total_rec += @as(f64, @floatCast(res.rec_loss)) * @as(f64, @floatFromInt(slice.len));
            total_targets += res.valid_token_targets;
            idx = end;
        }

        if (total_targets == 0) {
            return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
        }
        const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
        const mean_rec = total_rec / @as(f64, @floatFromInt(windows.len));
        return .{
            .token_nll = mean_nll,
            .perplexity = @exp(mean_nll),
            .rec_loss = mean_rec,
            .total_targets = total_targets,
        };
    }
};

// ---------------------------------------------------------------------------
// Standalone Drop-In Forward+Backward Parity Entrypoint & Full Metal Training Loop
// ---------------------------------------------------------------------------

/// Drop-in Metal-accelerated equivalent of `autograd.photonForwardBackward`.
/// Accumulates exact reverse-mode gradients into `grads` and frees all temporary Metal buffers.
pub fn photonForwardBackwardMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    weights: *const PhotonWeights,
    grads: *PhotonWeights,
    tokens: []const u32,
    valid_mask: ?[]const bool,
    loss_cfg: LossConfig,
    loss_scale: f32,
) Error!LossResult {
    var mt = try MetalPhotonTrainer.init(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        profiler,
        weights.config,
    );
    defer mt.deinit();

    try mt.params.uploadWeights(weights);
    mt.params.zeroGrads();
    const batch = [_][]const u32{tokens};
    const res = try mt.forwardBackwardBatch(&batch, valid_mask, loss_cfg, loss_scale, true);
    try mt.params.accumulateGradsToHost(grads);
    return res;
}

pub const MetalTrainLogFn = *const fn (
    ctx: ?*anyopaque,
    step: usize,
    total_steps: usize,
    step_nll: f64,
    step_rec: f64,
    lr: f32,
    elapsed_s: f64,
    tok_per_s: f64,
) void;

pub const MetalTrainOptions = struct {
    train_cfg: TrainConfig,
    log_every: usize = 0,
    log_fn: ?MetalTrainLogFn = null,
    log_ctx: ?*anyopaque = null,
};

/// Trains `weights` in-place using Metal GPU-accelerated batched forward+backward and unified-memory AdamW.
/// Marks `weights.is_synthetic_fixture = false` once at least one gradient update has been applied.
pub fn trainPhotonMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    profiler: ?*Profiler,
    weights: *PhotonWeights,
    train_tokens: []const u32,
    train_eval_windows: []const []const u32,
    val_eval_windows: []const []const u32,
    opts: MetalTrainOptions,
) Error!TrainSummary {
    const cfg = opts.train_cfg;

    var mt = try MetalPhotonTrainer.init(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        profiler,
        weights.config,
    );
    defer mt.deinit();

    try mt.params.uploadWeights(weights);

    var adamw_cfg = cfg.adamw;
    adamw_cfg.total_steps = cfg.steps;
    var opt = try AdamW.init(allocator, mt.params.pairs, adamw_cfg);
    defer opt.deinit();

    const batch_windows = try allocator.alloc([]const u32, cfg.batch_size);
    defer allocator.free(batch_windows);

    var rng = DeterministicRng.init(cfg.seed);
    const inv_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size));

    const start_ns = nowNs();
    var initial_step_nll: f64 = 0.0;
    var final_step_nll: f64 = 0.0;
    var tokens_processed: u64 = 0;

    for (0..cfg.steps) |s| {
        mt.params.zeroGrads();
        for (0..cfg.batch_size) |b| {
            batch_windows[b] = corpus.sampleWindow(train_tokens, cfg.seq_len, &rng);
        }

        const res = try mt.forwardBackwardBatch(batch_windows, null, cfg.loss_cfg, inv_batch, true);
        tokens_processed += @intCast(res.valid_token_targets);

        const step_info = opt.step(mt.params.pairs);
        const step_nll: f64 = @floatCast(res.token_nll);
        if (s == 0) initial_step_nll = step_nll;
        final_step_nll = step_nll;

        if (opts.log_fn) |log_cb| {
            if (opts.log_every > 0 and ((s + 1) % opts.log_every == 0 or s == 0 or s + 1 == cfg.steps)) {
                const elapsed_s = @as(f64, @floatFromInt(nowNs() -| start_ns)) * 1e-9;
                const tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(tokens_processed)) / elapsed_s else 0.0;
                log_cb(opts.log_ctx, s + 1, cfg.steps, step_nll, @floatCast(res.rec_loss), step_info.lr, elapsed_s, tps);
            }
        }
    }

    if (cfg.steps > 0) {
        weights.is_synthetic_fixture = false;
    }
    const elapsed_ns = nowNs() -| start_ns;

    const train_eval = try mt.evalWindowsMetal(train_eval_windows, cfg.loss_cfg, cfg.batch_size);
    const val_eval = try mt.evalWindowsMetal(val_eval_windows, cfg.loss_cfg, cfg.batch_size);

    try mt.params.downloadWeights(weights);

    return .{
        .steps_run = cfg.steps,
        .tokens_processed = tokens_processed,
        .elapsed_ns = elapsed_ns,
        .initial_step_nll = initial_step_nll,
        .final_step_nll = final_step_nll,
        .train_eval = train_eval,
        .val_eval = val_eval,
    };
}

// ---------------------------------------------------------------------------
// Pure-Zig WikiText-2 (Salesforce/wikitext wikitext-2-raw-v1) HF Datasets Fetcher & Byte Loader
// ---------------------------------------------------------------------------

fn fileExists(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) bool {
    var f = dir.openFile(io, sub_path, .{}) catch return false;
    f.close(io);
    return true;
}

/// Fetches `num_pages` (100 rows/page) of `Salesforce/wikitext` (`wikitext-2-raw-v1`, CC-BY-SA-3.0)
/// via the Hugging Face Datasets Server JSON API into `cache_dir` using pure Zig `std.http.Client`.
/// Skips pages that already exist on disk.
pub fn fetchWikiText2Split(
    allocator: std.mem.Allocator,
    io: std.Io,
    cache_dir: []const u8,
    split_name: []const u8,
    file_prefix: []const u8,
    num_pages: usize,
) !usize {
    try std.Io.Dir.cwd().createDirPath(io, cache_dir);
    var dir = try std.Io.Dir.cwd().openDir(io, cache_dir, .{});
    defer dir.close(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var fetched: usize = 0;
    for (0..num_pages) |page| {
        const offset = page * 100;
        const fname = try std.fmt.allocPrint(allocator, "{s}_{d:0>4}.json", .{ file_prefix, offset });
        defer allocator.free(fname);

        if (fileExists(io, dir, fname)) continue;

        const url = try std.fmt.allocPrint(
            allocator,
            "https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split={s}&offset={d}&length=100",
            .{ split_name, offset },
        );
        defer allocator.free(url);

        var body: std.Io.Writer.Allocating = .init(allocator);
        defer body.deinit();

        const res = client.fetch(.{
            .location = .{ .url = url },
            .response_writer = &body.writer,
        }) catch return error.HttpFetchFailed;

        if (res.status != .ok) return error.HttpFetchFailed;
        const payload = body.written();
        if (payload.len < 16) return error.HttpFetchFailed;

        try dir.writeFile(io, .{ .sub_path = fname, .data = payload });
        fetched += 1;
    }

    return fetched;
}

fn strLessThan(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Loads all `<file_prefix>*.json` WikiText-2 HF Datasets Server pages from `corpus_dir`,
/// concatenates non-empty `rows[i].row.text` passages cleanly, and returns ByteTokenizer IDs.
pub fn loadWikiText2ByteSplit(
    allocator: std.mem.Allocator,
    io: std.Io,
    corpus_dir: []const u8,
    file_prefix: []const u8,
) ![]u32 {
    var dir = try std.Io.Dir.cwd().openDir(io, corpus_dir, .{ .iterate = true });
    defer dir.close(io);

    var filenames: std.ArrayList([]u8) = .empty;
    defer {
        for (filenames.items) |name| allocator.free(name);
        filenames.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.startsWith(u8, entry.name, file_prefix)) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;
        try filenames.append(allocator, try allocator.dupe(u8, entry.name));
    }

    if (filenames.items.len == 0) return error.EmptyCorpus;
    std.mem.sort([]u8, filenames.items, {}, strLessThan);

    var raw_text: std.ArrayList(u8) = .empty;
    defer raw_text.deinit(allocator);

    for (filenames.items) |fname| {
        const bytes = try dir.readFileAlloc(io, fname, allocator, .unlimited);
        defer allocator.free(bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidCorpusJson,
        };
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidCorpusJson,
        };
        const rows_val = root.get("rows") orelse return error.InvalidCorpusJson;
        const rows_arr = switch (rows_val) {
            .array => |a| a,
            else => return error.InvalidCorpusJson,
        };

        for (rows_arr.items) |item| {
            const item_obj = switch (item) {
                .object => |o| o,
                else => continue,
            };
            const row_val = item_obj.get("row") orelse continue;
            const row_obj = switch (row_val) {
                .object => |o| o,
                else => continue,
            };
            const text_val = row_obj.get("text") orelse continue;
            const text = switch (text_val) {
                .string => |s| s,
                else => continue,
            };
            const trimmed = std.mem.trim(u8, text, " \t\r\n");
            if (trimmed.len == 0) continue;

            try raw_text.appendSlice(allocator, text);
            if (text[text.len - 1] != '\n') {
                try raw_text.append(allocator, '\n');
            }
        }
    }

    if (raw_text.items.len < 2) return error.EmptyCorpus;
    return corpus.encodeText(allocator, raw_text.items);
}
