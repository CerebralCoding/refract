const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const config_mod = @import("config.zig");

pub const VisionConfig = config_mod.VisionConfig;
pub const VisionConfigError = config_mod.VisionConfigError;

pub const VitError = error{
    InvalidVisionConfig,
    InvalidInputShape,
    InvalidDType,
    IntegerOverflow,
    UnsupportedCheckpointDType,
};

pub const SQRT_2_OVER_PI: f32 = @floatCast(@sqrt(2.0 / std.math.pi));
pub const GELU_TANH_COEFF: f32 = 0.044715;

/// Owned FP32 weights for one SigLIP ViT encoder block.
pub const VisionLayerWeights = struct {
    ln1_weight: core.HostTensor, // [D_v]
    ln1_bias: core.HostTensor, // [D_v]
    w_q: core.HostTensor, // [D_v, D_v]
    b_q: core.HostTensor, // [D_v]
    w_k: core.HostTensor, // [D_v, D_v]
    b_k: core.HostTensor, // [D_v]
    w_v: core.HostTensor, // [D_v, D_v]
    b_v: core.HostTensor, // [D_v]
    w_o: core.HostTensor, // [D_v, D_v]
    b_o: core.HostTensor, // [D_v]
    ln2_weight: core.HostTensor, // [D_v]
    ln2_bias: core.HostTensor, // [D_v]
    fc1_weight: core.HostTensor, // [d_ff_v, D_v]
    fc1_bias: core.HostTensor, // [d_ff_v]
    fc2_weight: core.HostTensor, // [D_v, d_ff_v]
    fc2_bias: core.HostTensor, // [D_v]

    pub fn deinit(self: *VisionLayerWeights) void {
        self.ln1_weight.deinit();
        self.ln1_bias.deinit();
        self.w_q.deinit();
        self.b_q.deinit();
        self.w_k.deinit();
        self.b_k.deinit();
        self.w_v.deinit();
        self.b_v.deinit();
        self.w_o.deinit();
        self.b_o.deinit();
        self.ln2_weight.deinit();
        self.ln2_bias.deinit();
        self.fc1_weight.deinit();
        self.fc1_bias.deinit();
        self.fc2_weight.deinit();
        self.fc2_bias.deinit();
    }
};

/// Owned FP32 weights for the SigLIP Vision Transformer + multimodal projector.
pub const VisionWeights = struct {
    allocator: std.mem.Allocator,
    config: VisionConfig,
    is_synthetic_fixture: bool,
    provenance_seed: u64,

    patch_embed_weight: core.HostTensor, // [D_v, 3, P, P]
    patch_embed_bias: core.HostTensor, // [D_v]
    pos_embed: core.HostTensor, // [N_p, D_v]
    layers: []VisionLayerWeights, // [vision_layers]
    post_ln_weight: core.HostTensor, // [D_v]
    post_ln_bias: core.HostTensor, // [D_v]

    // Linear projector: projector_weight [D_out, D_in], optional projector_bias [D_out]
    // 2-layer GELU MLP projector: projector_weight [D_hid, D_in], projector_bias [D_hid],
    //   projector_fc2_weight [D_out, D_hid], projector_fc2_bias [D_out]
    projector_weight: core.HostTensor,
    projector_bias: ?core.HostTensor = null,
    projector_fc2_weight: ?core.HostTensor = null,
    projector_fc2_bias: ?core.HostTensor = null,

    pub const InitError = VitError || VisionConfigError || core.CoreError || std.mem.Allocator.Error;

    pub fn deinit(self: *VisionWeights) void {
        self.patch_embed_weight.deinit();
        self.patch_embed_bias.deinit();
        self.pos_embed.deinit();
        for (self.layers) |*layer| layer.deinit();
        self.allocator.free(self.layers);
        self.layers = &.{};
        self.post_ln_weight.deinit();
        self.post_ln_bias.deinit();
        self.projector_weight.deinit();
        if (self.projector_bias) |*b| b.deinit();
        if (self.projector_fc2_weight) |*w| w.deinit();
        if (self.projector_fc2_bias) |*b| b.deinit();
    }

    fn allocFilled(
        allocator: std.mem.Allocator,
        dims: []const usize,
        rng: std.Random,
        scale: f32,
    ) InitError!core.HostTensor {
        var t = try core.HostTensor.allocZeroed(allocator, .f32, dims);
        errdefer t.deinit();
        const dst = try t.asSliceMut(f32);
        for (dst) |*v| {
            v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
        }
        return t;
    }

    fn allocConst(
        allocator: std.mem.Allocator,
        dims: []const usize,
        val: f32,
    ) InitError!core.HostTensor {
        var t = try core.HostTensor.allocZeroed(allocator, .f32, dims);
        errdefer t.deinit();
        const dst = try t.asSliceMut(f32);
        @memset(dst, val);
        return t;
    }

    /// Deterministically generates seeded synthetic FP32 VisionWeights (`is_synthetic_fixture = true`).
    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        config: VisionConfig,
        seed: u64,
    ) InitError!VisionWeights {
        try config.validate();
        const d_v: usize = config.vision_hidden_dim;
        const d_ff: usize = config.vision_mlp_dim;
        const p: usize = config.patch_size;
        const n_p: usize = std.math.cast(usize, try config.numPatches()) orelse return error.IntegerOverflow;
        const proj_in: usize = std.math.cast(usize, try config.projectorInputDim()) orelse return error.IntegerOverflow;
        const proj_out: usize = config.lm_hidden_dim;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const w_scale: f32 = 0.08;
        const b_scale: f32 = 0.02;

        var patch_w = try allocFilled(allocator, &.{ d_v, 3, p, p }, rng, w_scale);
        errdefer patch_w.deinit();
        var patch_b = try allocFilled(allocator, &.{d_v}, rng, b_scale);
        errdefer patch_b.deinit();
        var pos_emb = try allocFilled(allocator, &.{ n_p, d_v }, rng, b_scale);
        errdefer pos_emb.deinit();

        const layers = try allocator.alloc(VisionLayerWeights, config.vision_layers);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |*l| l.deinit();
            allocator.free(layers);
        }

        for (0..config.vision_layers) |i| {
            var ln1_w = try allocConst(allocator, &.{d_v}, 1.0);
            errdefer ln1_w.deinit();
            var ln1_b = try allocConst(allocator, &.{d_v}, 0.0);
            errdefer ln1_b.deinit();
            var w_q = try allocFilled(allocator, &.{ d_v, d_v }, rng, w_scale);
            errdefer w_q.deinit();
            var b_q = try allocFilled(allocator, &.{d_v}, rng, b_scale);
            errdefer b_q.deinit();
            var w_k = try allocFilled(allocator, &.{ d_v, d_v }, rng, w_scale);
            errdefer w_k.deinit();
            var b_k = try allocFilled(allocator, &.{d_v}, rng, b_scale);
            errdefer b_k.deinit();
            var w_v = try allocFilled(allocator, &.{ d_v, d_v }, rng, w_scale);
            errdefer w_v.deinit();
            var b_v = try allocFilled(allocator, &.{d_v}, rng, b_scale);
            errdefer b_v.deinit();
            var w_o = try allocFilled(allocator, &.{ d_v, d_v }, rng, w_scale);
            errdefer w_o.deinit();
            var b_o = try allocFilled(allocator, &.{d_v}, rng, b_scale);
            errdefer b_o.deinit();
            var ln2_w = try allocConst(allocator, &.{d_v}, 1.0);
            errdefer ln2_w.deinit();
            var ln2_b = try allocConst(allocator, &.{d_v}, 0.0);
            errdefer ln2_b.deinit();
            var fc1_w = try allocFilled(allocator, &.{ d_ff, d_v }, rng, w_scale);
            errdefer fc1_w.deinit();
            var fc1_b = try allocFilled(allocator, &.{d_ff}, rng, b_scale);
            errdefer fc1_b.deinit();
            var fc2_w = try allocFilled(allocator, &.{ d_v, d_ff }, rng, w_scale);
            errdefer fc2_w.deinit();
            var fc2_b = try allocFilled(allocator, &.{d_v}, rng, b_scale);
            errdefer fc2_b.deinit();

            layers[i] = .{
                .ln1_weight = ln1_w,
                .ln1_bias = ln1_b,
                .w_q = w_q,
                .b_q = b_q,
                .w_k = w_k,
                .b_k = b_k,
                .w_v = w_v,
                .b_v = b_v,
                .w_o = w_o,
                .b_o = b_o,
                .ln2_weight = ln2_w,
                .ln2_bias = ln2_b,
                .fc1_weight = fc1_w,
                .fc1_bias = fc1_b,
                .fc2_weight = fc2_w,
                .fc2_bias = fc2_b,
            };
            built_layers += 1;
        }

        var post_ln_w = try allocConst(allocator, &.{d_v}, 1.0);
        errdefer post_ln_w.deinit();
        var post_ln_b = try allocConst(allocator, &.{d_v}, 0.0);
        errdefer post_ln_b.deinit();

        var proj_w: core.HostTensor = undefined;
        var proj_b: ?core.HostTensor = null;
        var proj_fc2_w: ?core.HostTensor = null;
        var proj_fc2_b: ?core.HostTensor = null;

        switch (config.projector_type) {
            .linear_no_bias => {
                proj_w = try allocFilled(allocator, &.{ proj_out, proj_in }, rng, w_scale);
            },
            .linear_bias => {
                proj_w = try allocFilled(allocator, &.{ proj_out, proj_in }, rng, w_scale);
                errdefer proj_w.deinit();
                proj_b = try allocFilled(allocator, &.{proj_out}, rng, b_scale);
            },
            .mlp_gelu_2layer => {
                const proj_hid: usize = config.projector_hidden_dim;
                proj_w = try allocFilled(allocator, &.{ proj_hid, proj_in }, rng, w_scale);
                errdefer proj_w.deinit();
                proj_b = try allocFilled(allocator, &.{proj_hid}, rng, b_scale);
                errdefer if (proj_b) |*b| b.deinit();
                proj_fc2_w = try allocFilled(allocator, &.{ proj_out, proj_hid }, rng, w_scale);
                errdefer if (proj_fc2_w) |*w| w.deinit();
                proj_fc2_b = try allocFilled(allocator, &.{proj_out}, rng, b_scale);
            },
        }

        return .{
            .allocator = allocator,
            .config = config,
            .is_synthetic_fixture = true,
            .provenance_seed = seed,
            .patch_embed_weight = patch_w,
            .patch_embed_bias = patch_b,
            .pos_embed = pos_emb,
            .layers = layers,
            .post_ln_weight = post_ln_w,
            .post_ln_bias = post_ln_b,
            .projector_weight = proj_w,
            .projector_bias = proj_b,
            .projector_fc2_weight = proj_fc2_w,
            .projector_fc2_bias = proj_fc2_b,
        };
    }

    /// Stages all FP32 vision tensors directly into an RFRT v2 `CheckpointWriter` (zero-copy).
    /// `self` must remain alive until `writer.writeToOwnedBytes(...)` completes.
    pub fn stageToCheckpointWriter(
        self: *const VisionWeights,
        writer: *model.CheckpointWriter,
    ) (model.ModelIoError || core.CoreError || VitError)!void {
        if (writer.meta.dtype != .f32) return error.UnsupportedCheckpointDType;

        try writer.addHostTensor("vision.patch_embed.weight", &self.patch_embed_weight);
        try writer.addHostTensor("vision.patch_embed.bias", &self.patch_embed_bias);
        try writer.addHostTensor("vision.pos_embed.weight", &self.pos_embed);

        var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
        for (self.layers, 0..) |*layer, i| {
            const l_specs = [_]struct { suffix: []const u8, tensor: *const core.HostTensor }{
                .{ .suffix = "ln1.weight", .tensor = &layer.ln1_weight },
                .{ .suffix = "ln1.bias", .tensor = &layer.ln1_bias },
                .{ .suffix = "attn.w_q", .tensor = &layer.w_q },
                .{ .suffix = "attn.b_q", .tensor = &layer.b_q },
                .{ .suffix = "attn.w_k", .tensor = &layer.w_k },
                .{ .suffix = "attn.b_k", .tensor = &layer.b_k },
                .{ .suffix = "attn.w_v", .tensor = &layer.w_v },
                .{ .suffix = "attn.b_v", .tensor = &layer.b_v },
                .{ .suffix = "attn.w_o", .tensor = &layer.w_o },
                .{ .suffix = "attn.b_o", .tensor = &layer.b_o },
                .{ .suffix = "ln2.weight", .tensor = &layer.ln2_weight },
                .{ .suffix = "ln2.bias", .tensor = &layer.ln2_bias },
                .{ .suffix = "mlp.fc1.weight", .tensor = &layer.fc1_weight },
                .{ .suffix = "mlp.fc1.bias", .tensor = &layer.fc1_bias },
                .{ .suffix = "mlp.fc2.weight", .tensor = &layer.fc2_weight },
                .{ .suffix = "mlp.fc2.bias", .tensor = &layer.fc2_bias },
            };
            for (l_specs) |sp| {
                const name = std.fmt.bufPrint(&name_buf, "vision.layers.{d}.{s}", .{ i, sp.suffix }) catch return error.InvalidTensorName;
                try writer.addHostTensor(name, sp.tensor);
            }
        }

        try writer.addHostTensor("vision.post_ln.weight", &self.post_ln_weight);
        try writer.addHostTensor("vision.post_ln.bias", &self.post_ln_bias);

        switch (self.config.projector_type) {
            .linear_no_bias => {
                try writer.addHostTensor("vision.projector.weight", &self.projector_weight);
            },
            .linear_bias => {
                try writer.addHostTensor("vision.projector.weight", &self.projector_weight);
                try writer.addHostTensor("vision.projector.bias", &(self.projector_bias orelse return error.MissingTensor));
            },
            .mlp_gelu_2layer => {
                try writer.addHostTensor("vision.projector.fc1.weight", &self.projector_weight);
                try writer.addHostTensor("vision.projector.fc1.bias", &(self.projector_bias orelse return error.MissingTensor));
                try writer.addHostTensor("vision.projector.fc2.weight", &(self.projector_fc2_weight orelse return error.MissingTensor));
                try writer.addHostTensor("vision.projector.fc2.bias", &(self.projector_fc2_bias orelse return error.MissingTensor));
            },
        }
    }

    fn loadTensorAsF32(
        allocator: std.mem.Allocator,
        reader: *const model.CheckpointReader,
        name: []const u8,
    ) (model.ModelIoError || core.CoreError || std.mem.Allocator.Error)!core.HostTensor {
        const entry = reader.findEntry(name) orelse return error.TensorNotFound;
        if (entry.group != .vision_tower) return error.UnexpectedTensor;

        var out = try core.HostTensor.allocZeroed(allocator, .f32, entry.shape.slice());
        errdefer out.deinit();
        const dst = try out.asSliceMut(f32);

        switch (entry.dtype) {
            .f32 => {
                const src = try reader.tensorSlice(f32, name);
                @memcpy(dst, src);
            },
            .f16 => {
                const src = try reader.tensorSlice(f16, name);
                for (src, 0..) |v, i| dst[i] = @floatCast(v);
            },
            .bf16 => {
                const src = try reader.tensorSlice(core.Bf16, name);
                for (src, 0..) |v, i| dst[i] = v.toF32();
            },
            else => return error.TensorDTypeMismatch,
        }
        return out;
    }

    /// Loads `VisionWeights` (converting `f32`/`f16`/`bf16` to FP32) from a validated RFRT v2 reader.
    /// Fails with `error.ModelDoesNotSupportVision` on text-only checkpoints.
    pub fn loadFromCheckpointReader(
        allocator: std.mem.Allocator,
        reader: *const model.CheckpointReader,
    ) (model.ModelIoError || VisionConfigError || core.CoreError || std.mem.Allocator.Error)!VisionWeights {
        const vh = try reader.requireVision();
        const cfg = try VisionConfig.fromVisionHeader(vh, reader.meta());

        var patch_w = try loadTensorAsF32(allocator, reader, "vision.patch_embed.weight");
        errdefer patch_w.deinit();
        var patch_b = try loadTensorAsF32(allocator, reader, "vision.patch_embed.bias");
        errdefer patch_b.deinit();
        var pos_emb = try loadTensorAsF32(allocator, reader, "vision.pos_embed.weight");
        errdefer pos_emb.deinit();

        const layers = try allocator.alloc(VisionLayerWeights, cfg.vision_layers);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |*l| l.deinit();
            allocator.free(layers);
        }

        var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
        for (0..cfg.vision_layers) |i| {
            var ln1_w = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.ln1.weight", .{i}) catch unreachable);
            errdefer ln1_w.deinit();
            var ln1_b = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.ln1.bias", .{i}) catch unreachable);
            errdefer ln1_b.deinit();
            var w_q = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.w_q", .{i}) catch unreachable);
            errdefer w_q.deinit();
            var b_q = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.b_q", .{i}) catch unreachable);
            errdefer b_q.deinit();
            var w_k = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.w_k", .{i}) catch unreachable);
            errdefer w_k.deinit();
            var b_k = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.b_k", .{i}) catch unreachable);
            errdefer b_k.deinit();
            var w_v = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.w_v", .{i}) catch unreachable);
            errdefer w_v.deinit();
            var b_v = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.b_v", .{i}) catch unreachable);
            errdefer b_v.deinit();
            var w_o = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.w_o", .{i}) catch unreachable);
            errdefer w_o.deinit();
            var b_o = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.attn.b_o", .{i}) catch unreachable);
            errdefer b_o.deinit();
            var ln2_w = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.ln2.weight", .{i}) catch unreachable);
            errdefer ln2_w.deinit();
            var ln2_b = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.ln2.bias", .{i}) catch unreachable);
            errdefer ln2_b.deinit();
            var fc1_w = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.mlp.fc1.weight", .{i}) catch unreachable);
            errdefer fc1_w.deinit();
            var fc1_b = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.mlp.fc1.bias", .{i}) catch unreachable);
            errdefer fc1_b.deinit();
            var fc2_w = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.mlp.fc2.weight", .{i}) catch unreachable);
            errdefer fc2_w.deinit();
            var fc2_b = try loadTensorAsF32(allocator, reader, std.fmt.bufPrint(&name_buf, "vision.layers.{d}.mlp.fc2.bias", .{i}) catch unreachable);
            errdefer fc2_b.deinit();

            layers[i] = .{
                .ln1_weight = ln1_w,
                .ln1_bias = ln1_b,
                .w_q = w_q,
                .b_q = b_q,
                .w_k = w_k,
                .b_k = b_k,
                .w_v = w_v,
                .b_v = b_v,
                .w_o = w_o,
                .b_o = b_o,
                .ln2_weight = ln2_w,
                .ln2_bias = ln2_b,
                .fc1_weight = fc1_w,
                .fc1_bias = fc1_b,
                .fc2_weight = fc2_w,
                .fc2_bias = fc2_b,
            };
            built_layers += 1;
        }

        var post_ln_w = try loadTensorAsF32(allocator, reader, "vision.post_ln.weight");
        errdefer post_ln_w.deinit();
        var post_ln_b = try loadTensorAsF32(allocator, reader, "vision.post_ln.bias");
        errdefer post_ln_b.deinit();

        var proj_w: core.HostTensor = undefined;
        var proj_b: ?core.HostTensor = null;
        var proj_fc2_w: ?core.HostTensor = null;
        var proj_fc2_b: ?core.HostTensor = null;

        switch (cfg.projector_type) {
            .linear_no_bias => {
                proj_w = try loadTensorAsF32(allocator, reader, "vision.projector.weight");
            },
            .linear_bias => {
                proj_w = try loadTensorAsF32(allocator, reader, "vision.projector.weight");
                errdefer proj_w.deinit();
                proj_b = try loadTensorAsF32(allocator, reader, "vision.projector.bias");
            },
            .mlp_gelu_2layer => {
                proj_w = try loadTensorAsF32(allocator, reader, "vision.projector.fc1.weight");
                errdefer proj_w.deinit();
                proj_b = try loadTensorAsF32(allocator, reader, "vision.projector.fc1.bias");
                errdefer if (proj_b) |*b| b.deinit();
                proj_fc2_w = try loadTensorAsF32(allocator, reader, "vision.projector.fc2.weight");
                errdefer if (proj_fc2_w) |*w| w.deinit();
                proj_fc2_b = try loadTensorAsF32(allocator, reader, "vision.projector.fc2.bias");
            },
        }

        const prov = reader.provenance();
        return .{
            .allocator = allocator,
            .config = cfg,
            .is_synthetic_fixture = prov.is_synthetic_fixture,
            .provenance_seed = prov.seed,
            .patch_embed_weight = patch_w,
            .patch_embed_bias = patch_b,
            .pos_embed = pos_emb,
            .layers = layers,
            .post_ln_weight = post_ln_w,
            .post_ln_bias = post_ln_b,
            .projector_weight = proj_w,
            .projector_bias = proj_b,
            .projector_fc2_weight = proj_fc2_w,
            .projector_fc2_bias = proj_fc2_b,
        };
    }
};

// --- Exact Deterministic FP32 SigLIP ViT Reference Operators ---

/// Standard pre-LayerNorm (mean + variance + eps + affine weight/bias) on one row of length `dim`.
pub fn layerNormVec(x: []const f32, weight: []const f32, bias: []const f32, eps: f32, out: []f32) void {
    const d = x.len;
    std.debug.assert(weight.len == d and bias.len == d and out.len == d and d > 0);

    var sum: f32 = 0.0;
    for (x) |v| sum += v;
    const mean = sum / @as(f32, @floatFromInt(d));

    var var_sum: f32 = 0.0;
    for (x) |v| {
        const diff = v - mean;
        var_sum += diff * diff;
    }
    const variance = var_sum / @as(f32, @floatFromInt(d));
    const inv_std = 1.0 / @sqrt(variance + eps);

    for (0..d) |i| {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

pub fn layerNormRows(
    x: []const f32,
    weight: []const f32,
    bias: []const f32,
    eps: f32,
    rows: usize,
    dim: usize,
    out: []f32,
) void {
    std.debug.assert(x.len == rows * dim and out.len == rows * dim);
    for (0..rows) |r| {
        const off = r * dim;
        layerNormVec(x[off .. off + dim], weight, bias, eps, out[off .. off + dim]);
    }
}

/// Exact PyTorch `gelu_pytorch_tanh`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub fn geluTanhScalar(x: f32) f32 {
    const inner = SQRT_2_OVER_PI * (x + GELU_TANH_COEFF * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

pub fn geluTanhInPlace(data: []f32) void {
    for (data) |*v| {
        v.* = geluTanhScalar(v.*);
    }
}

/// Deterministic FP32 linear projection: `out = x @ weight^T (+ bias)`.
pub fn linearRows(
    x: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: []f32,
) void {
    std.debug.assert(x.len == rows * in_dim);
    std.debug.assert(weight.len == out_dim * in_dim);
    std.debug.assert(out.len == rows * out_dim);
    if (bias) |b| std.debug.assert(b.len == out_dim);

    for (0..rows) |r| {
        const x_row = x[r * in_dim .. (r + 1) * in_dim];
        const out_row = out[r * out_dim .. (r + 1) * out_dim];
        for (0..out_dim) |o| {
            const w_row = weight[o * in_dim .. (o + 1) * in_dim];
            var acc: f32 = if (bias) |b| b[o] else 0.0;
            for (0..in_dim) |k| {
                acc += x_row[k] * w_row[k];
            }
            out_row[o] = acc;
        }
    }
}

/// 2D non-overlapping Conv2d patch embedding (`stride = patch_size`, `padding = 0`).
/// `image_chw`: `[3, H, W]`, `weight`: `[D_v, 3, P, P]`, `bias`: `[D_v]`, `out`: `[H_p * W_p, D_v]`.
pub fn patchEmbed2d(
    image_chw: []const f32,
    h: usize,
    w: usize,
    patch_size: usize,
    weight: []const f32,
    bias: []const f32,
    d_v: usize,
    out: []f32,
) void {
    const h_p = h / patch_size;
    const w_p = w / patch_size;
    const plane = h * w;
    const kernel_c_stride = patch_size * patch_size;
    const kernel_d_stride = 3 * kernel_c_stride;
    std.debug.assert(image_chw.len == 3 * plane);
    std.debug.assert(weight.len == d_v * kernel_d_stride);
    std.debug.assert(bias.len == d_v);
    std.debug.assert(out.len == h_p * w_p * d_v);

    for (0..h_p) |py| {
        for (0..w_p) |px| {
            const p_idx = py * w_p + px;
            const out_row = out[p_idx * d_v .. (p_idx + 1) * d_v];
            for (0..d_v) |d| {
                var acc: f32 = bias[d];
                const w_d_base = d * kernel_d_stride;
                for (0..3) |c| {
                    const img_c_base = c * plane;
                    const w_c_base = w_d_base + c * kernel_c_stride;
                    for (0..patch_size) |ky| {
                        const iy = py * patch_size + ky;
                        const img_row = img_c_base + iy * w + px * patch_size;
                        const w_row = w_c_base + ky * patch_size;
                        for (0..patch_size) |kx| {
                            acc += image_chw[img_row + kx] * weight[w_row + kx];
                        }
                    }
                }
                out_row[d] = acc;
            }
        }
    }
}

/// Adds learned 2D positional embeddings to `tokens` `[h_p * w_p, d_v]`.
/// Uses exact elementwise add when `(h_p, w_p) == (base_grid, base_grid)`, and deterministic
/// bilinear interpolation (`align_corners=false`) when input resolution differs.
pub fn addPosEmbed2d(
    tokens: []f32,
    h_p: usize,
    w_p: usize,
    pos_embed: []const f32,
    base_grid: usize,
    d_v: usize,
) void {
    const n_p = h_p * w_p;
    std.debug.assert(tokens.len == n_p * d_v);
    std.debug.assert(pos_embed.len == base_grid * base_grid * d_v);

    if (h_p == base_grid and w_p == base_grid) {
        for (0..tokens.len) |i| {
            tokens[i] += pos_embed[i];
        }
        return;
    }

    const bg_f: f64 = @floatFromInt(base_grid);
    const hp_f: f64 = @floatFromInt(h_p);
    const wp_f: f64 = @floatFromInt(w_p);
    const max_coord: f64 = @floatFromInt(base_grid - 1);

    for (0..h_p) |ty| {
        const sy_raw = (@as(f64, @floatFromInt(ty)) + 0.5) * (bg_f / hp_f) - 0.5;
        const sy = std.math.clamp(sy_raw, 0.0, max_coord);
        const y0: usize = @intFromFloat(@floor(sy));
        const y1: usize = @min(y0 + 1, base_grid - 1);
        const wy: f32 = @floatCast(sy - @as(f64, @floatFromInt(y0)));
        const wy0: f32 = 1.0 - wy;

        for (0..w_p) |tx| {
            const sx_raw = (@as(f64, @floatFromInt(tx)) + 0.5) * (bg_f / wp_f) - 0.5;
            const sx = std.math.clamp(sx_raw, 0.0, max_coord);
            const x0: usize = @intFromFloat(@floor(sx));
            const x1: usize = @min(x0 + 1, base_grid - 1);
            const wx: f32 = @floatCast(sx - @as(f64, @floatFromInt(x0)));
            const wx0: f32 = 1.0 - wx;

            const off00 = (y0 * base_grid + x0) * d_v;
            const off01 = (y0 * base_grid + x1) * d_v;
            const off10 = (y1 * base_grid + x0) * d_v;
            const off11 = (y1 * base_grid + x1) * d_v;
            const dst_off = (ty * w_p + tx) * d_v;

            for (0..d_v) |d| {
                const top = pos_embed[off00 + d] * wx0 + pos_embed[off01 + d] * wx;
                const bot = pos_embed[off10 + d] * wx0 + pos_embed[off11 + d] * wx;
                tokens[dst_off + d] += top * wy0 + bot * wy;
            }
        }
    }
}

/// Full bidirectional (non-causal) multi-head scaled dot-product attention.
/// `q`, `k`, `v`, `out`: `[n_tokens, n_heads * head_dim]`, `score_scratch`: `[n_tokens]`.
pub fn bidirectionalSdpa(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    out: []f32,
    score_scratch: []f32,
) void {
    const d_v = n_heads * head_dim;
    std.debug.assert(q.len == n_tokens * d_v);
    std.debug.assert(k.len == n_tokens * d_v);
    std.debug.assert(v.len == n_tokens * d_v);
    std.debug.assert(out.len == n_tokens * d_v);
    std.debug.assert(score_scratch.len >= n_tokens);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const scores = score_scratch[0..n_tokens];

    for (0..n_heads) |hd| {
        const h_off = hd * head_dim;
        for (0..n_tokens) |qi| {
            const q_vec = q[qi * d_v + h_off .. qi * d_v + h_off + head_dim];

            var max_score: f32 = -std.math.inf(f32);
            for (0..n_tokens) |ki| {
                const k_vec = k[ki * d_v + h_off .. ki * d_v + h_off + head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |di| {
                    dot += q_vec[di] * k_vec[di];
                }
                const s = dot * scale;
                scores[ki] = s;
                if (s > max_score) max_score = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..n_tokens) |ki| {
                const e = @exp(scores[ki] - max_score);
                scores[ki] = e;
                sum_exp += e;
            }
            const inv_sum: f32 = 1.0 / sum_exp;

            const o_vec = out[qi * d_v + h_off .. qi * d_v + h_off + head_dim];
            @memset(o_vec, 0.0);
            for (0..n_tokens) |ki| {
                const prob = scores[ki] * inv_sum;
                const v_vec = v[ki * d_v + h_off .. ki * d_v + h_off + head_dim];
                for (0..head_dim) |di| {
                    o_vec[di] += prob * v_vec[di];
                }
            }
        }
    }
}

/// Spatial `s x s` pixel-shuffle merger matching Idefics3 / SmolVLM & ADR-0001 §5.1.
/// Input: `[h_p * w_p, d_v]` -> Output: `[(h_p / s) * (w_p / s), s * s * d_v]`
/// with row-major sub-patch channel order `(sh, sw, d)`.
pub fn pixelShuffleMerge(
    tokens: []const f32,
    h_p: usize,
    w_p: usize,
    d_v: usize,
    merge_size: usize,
    out: []f32,
) void {
    std.debug.assert(merge_size >= 1 and h_p % merge_size == 0 and w_p % merge_size == 0);
    const h_m = h_p / merge_size;
    const w_m = w_p / merge_size;
    const out_dim = merge_size * merge_size * d_v;
    std.debug.assert(tokens.len == h_p * w_p * d_v);
    std.debug.assert(out.len == h_m * w_m * out_dim);

    for (0..h_m) |my| {
        for (0..w_m) |mx| {
            const dst_tok = (my * w_m + mx) * out_dim;
            for (0..merge_size) |sh| {
                const py = my * merge_size + sh;
                for (0..merge_size) |sw| {
                    const px = mx * merge_size + sw;
                    const src_off = (py * w_p + px) * d_v;
                    const sub_off = dst_tok + (sh * merge_size + sw) * d_v;
                    @memcpy(out[sub_off .. sub_off + d_v], tokens[src_off .. src_off + d_v]);
                }
            }
        }
    }
}

/// Applies the multimodal projector (`linear_no_bias`, `linear_bias`, or `mlp_gelu_2layer`).
pub fn projectVisualTokens(
    allocator: std.mem.Allocator,
    weights: *const VisionWeights,
    merged: []const f32,
    n_visual_tokens: usize,
) (VitError || VisionConfigError || core.CoreError || std.mem.Allocator.Error)!core.HostTensor {
    const proj_in: usize = std.math.cast(usize, try weights.config.projectorInputDim()) orelse return error.IntegerOverflow;
    const proj_out: usize = weights.config.lm_hidden_dim;
    if (merged.len != n_visual_tokens * proj_in) return error.InvalidInputShape;

    var out = try core.HostTensor.allocZeroed(allocator, .f32, &.{ n_visual_tokens, proj_out });
    errdefer out.deinit();
    const dst = try out.asSliceMut(f32);

    switch (weights.config.projector_type) {
        .linear_no_bias => {
            const w = try weights.projector_weight.asSliceConst(f32);
            linearRows(merged, w, null, n_visual_tokens, proj_in, proj_out, dst);
        },
        .linear_bias => {
            const w = try weights.projector_weight.asSliceConst(f32);
            const b = try (weights.projector_bias orelse return error.InvalidVisionConfig).asSliceConst(f32);
            linearRows(merged, w, b, n_visual_tokens, proj_in, proj_out, dst);
        },
        .mlp_gelu_2layer => {
            const proj_hid: usize = weights.config.projector_hidden_dim;
            const w1 = try weights.projector_weight.asSliceConst(f32);
            const b1 = try (weights.projector_bias orelse return error.InvalidVisionConfig).asSliceConst(f32);
            const w2 = try (weights.projector_fc2_weight orelse return error.InvalidVisionConfig).asSliceConst(f32);
            const b2 = try (weights.projector_fc2_bias orelse return error.InvalidVisionConfig).asSliceConst(f32);

            const hid = try allocator.alloc(f32, n_visual_tokens * proj_hid);
            defer allocator.free(hid);
            linearRows(merged, w1, b1, n_visual_tokens, proj_in, proj_hid, hid);
            geluTanhInPlace(hid);
            linearRows(hid, w2, b2, n_visual_tokens, proj_hid, proj_out, dst);
        },
    }

    return out;
}

/// Intermediate FP32 trace outputs for golden reproducibility and Gate V2 kernel-level parity.
pub const VitTileTrace = struct {
    post_patch_pos: core.HostTensor, // [N_p, D_v]
    post_ln: core.HostTensor, // [N_p, D_v]
    merged: core.HostTensor, // [N_v, s*s*D_v]
    projected: core.HostTensor, // [N_v, lm_hidden_dim]

    pub fn deinit(self: *VitTileTrace) void {
        self.post_patch_pos.deinit();
        self.post_ln.deinit();
        self.merged.deinit();
        self.projected.deinit();
    }
};

fn encodeTileSliceWithTrace(
    allocator: std.mem.Allocator,
    weights: *const VisionWeights,
    image_chw: []const f32,
    h: usize,
    w: usize,
) (VitError || VisionConfigError || core.CoreError || std.mem.Allocator.Error)!VitTileTrace {
    try weights.config.validate();
    const p: usize = weights.config.patch_size;
    const s: usize = weights.config.spatial_merge_size;
    const merge_stride = p * s;
    if (h < merge_stride or w < merge_stride or h % merge_stride != 0 or w % merge_stride != 0) {
        return error.InvalidInputShape;
    }

    const h_p = h / p;
    const w_p = w / p;
    const n_p = h_p * w_p;
    const d_v: usize = weights.config.vision_hidden_dim;
    const d_ff: usize = weights.config.vision_mlp_dim;
    const n_heads: usize = weights.config.vision_heads;
    const head_dim: usize = try weights.config.headDim();
    const base_grid: usize = try weights.config.gridSize();
    const eps = weights.config.norm_eps;

    var post_patch_pos = try core.HostTensor.allocZeroed(allocator, .f32, &.{ n_p, d_v });
    errdefer post_patch_pos.deinit();

    // 1. 2D patch embedding + learned 2D positional embedding
    const x_init = try post_patch_pos.asSliceMut(f32);
    patchEmbed2d(
        image_chw,
        h,
        w,
        p,
        try weights.patch_embed_weight.asSliceConst(f32),
        try weights.patch_embed_bias.asSliceConst(f32),
        d_v,
        x_init,
    );
    addPosEmbed2d(x_init, h_p, w_p, try weights.pos_embed.asSliceConst(f32), base_grid, d_v);

    // Working buffers
    const x = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(x);
    @memcpy(x, x_init);

    const norm_buf = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(norm_buf);
    const q_buf = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(ctx_buf);
    const proj_buf = try allocator.alloc(f32, n_p * d_v);
    defer allocator.free(proj_buf);
    const mlp_buf = try allocator.alloc(f32, n_p * d_ff);
    defer allocator.free(mlp_buf);
    const score_scratch = try allocator.alloc(f32, n_p);
    defer allocator.free(score_scratch);

    // 2. N_v Pre-LayerNorm bidirectional Transformer encoder blocks
    for (weights.layers) |*layer| {
        layerNormRows(
            x,
            try layer.ln1_weight.asSliceConst(f32),
            try layer.ln1_bias.asSliceConst(f32),
            eps,
            n_p,
            d_v,
            norm_buf,
        );

        linearRows(norm_buf, try layer.w_q.asSliceConst(f32), try layer.b_q.asSliceConst(f32), n_p, d_v, d_v, q_buf);
        linearRows(norm_buf, try layer.w_k.asSliceConst(f32), try layer.b_k.asSliceConst(f32), n_p, d_v, d_v, k_buf);
        linearRows(norm_buf, try layer.w_v.asSliceConst(f32), try layer.b_v.asSliceConst(f32), n_p, d_v, d_v, v_buf);

        bidirectionalSdpa(q_buf, k_buf, v_buf, n_p, n_heads, head_dim, ctx_buf, score_scratch);

        linearRows(ctx_buf, try layer.w_o.asSliceConst(f32), try layer.b_o.asSliceConst(f32), n_p, d_v, d_v, proj_buf);
        for (0..x.len) |idx| x[idx] += proj_buf[idx];

        layerNormRows(
            x,
            try layer.ln2_weight.asSliceConst(f32),
            try layer.ln2_bias.asSliceConst(f32),
            eps,
            n_p,
            d_v,
            norm_buf,
        );
        linearRows(norm_buf, try layer.fc1_weight.asSliceConst(f32), try layer.fc1_bias.asSliceConst(f32), n_p, d_v, d_ff, mlp_buf);
        geluTanhInPlace(mlp_buf);
        linearRows(mlp_buf, try layer.fc2_weight.asSliceConst(f32), try layer.fc2_bias.asSliceConst(f32), n_p, d_ff, d_v, proj_buf);
        for (0..x.len) |idx| x[idx] += proj_buf[idx];
    }

    // 3. Post-LayerNorm
    var post_ln = try core.HostTensor.allocZeroed(allocator, .f32, &.{ n_p, d_v });
    errdefer post_ln.deinit();
    const post_ln_slice = try post_ln.asSliceMut(f32);
    layerNormRows(
        x,
        try weights.post_ln_weight.asSliceConst(f32),
        try weights.post_ln_bias.asSliceConst(f32),
        eps,
        n_p,
        d_v,
        post_ln_slice,
    );

    // 4. Spatial s x s pixel-shuffle merger
    const n_v = (h_p / s) * (w_p / s);
    const proj_in = s * s * d_v;
    var merged = try core.HostTensor.allocZeroed(allocator, .f32, &.{ n_v, proj_in });
    errdefer merged.deinit();
    const merged_slice = try merged.asSliceMut(f32);
    pixelShuffleMerge(post_ln_slice, h_p, w_p, d_v, s, merged_slice);

    // 5. Multimodal projector
    var projected = try projectVisualTokens(allocator, weights, merged_slice, n_v);
    errdefer projected.deinit();

    return .{
        .post_patch_pos = post_patch_pos,
        .post_ln = post_ln,
        .merged = merged,
        .projected = projected,
    };
}

/// Runs the full FP32 SigLIP ViT CPU Reference Oracle on a single normalized tile `[3, H, W]`
/// and returns intermediate + final tensors.
pub fn encodeTileWithTrace(
    allocator: std.mem.Allocator,
    weights: *const VisionWeights,
    tile_chw: *const core.HostTensor,
) (VitError || VisionConfigError || core.CoreError || std.mem.Allocator.Error)!VitTileTrace {
    if (tile_chw.desc.dtype != .f32) return error.InvalidDType;
    if (tile_chw.desc.shape.rank != 3 or tile_chw.desc.shape.dims[0] != 3) return error.InvalidInputShape;
    const h = tile_chw.desc.shape.dims[1];
    const w = tile_chw.desc.shape.dims[2];
    const data = try tile_chw.asSliceConst(f32);
    return encodeTileSliceWithTrace(allocator, weights, data, h, w);
}

/// Runs the full FP32 SigLIP ViT CPU Reference Oracle on a single normalized tile `[3, H, W]`,
/// returning projected visual tokens `[N_visual_tokens, lm_hidden_dim]`.
pub fn encodeTile(
    allocator: std.mem.Allocator,
    weights: *const VisionWeights,
    tile_chw: *const core.HostTensor,
) (VitError || VisionConfigError || core.CoreError || std.mem.Allocator.Error)!core.HostTensor {
    var trace = try encodeTileWithTrace(allocator, weights, tile_chw);
    trace.post_patch_pos.deinit();
    trace.post_ln.deinit();
    trace.merged.deinit();
    return trace.projected;
}

/// Encodes a batch of normalized tiles `[T_tiles, 3, H, W]` strictly independently (block-diagonal
/// across tiles; tile `a` never attends to tile `b`), returning `[T_tiles * N_v, lm_hidden_dim]`.
pub fn encodeTiles(
    allocator: std.mem.Allocator,
    weights: *const VisionWeights,
    tiles_nchw: *const core.HostTensor,
) (VitError || VisionConfigError || core.CoreError || std.mem.Allocator.Error)!core.HostTensor {
    if (tiles_nchw.desc.dtype != .f32) return error.InvalidDType;
    if (tiles_nchw.desc.shape.rank != 4 or tiles_nchw.desc.shape.dims[1] != 3) return error.InvalidInputShape;

    const num_tiles = tiles_nchw.desc.shape.dims[0];
    const h = tiles_nchw.desc.shape.dims[2];
    const w = tiles_nchw.desc.shape.dims[3];
    if (num_tiles == 0) return error.InvalidInputShape;

    const p: usize = weights.config.patch_size;
    const s: usize = weights.config.spatial_merge_size;
    const merge_stride = p * s;
    if (h < merge_stride or w < merge_stride or h % merge_stride != 0 or w % merge_stride != 0) {
        return error.InvalidInputShape;
    }

    const n_v_per_tile = (h / merge_stride) * (w / merge_stride);
    const lm_dim: usize = weights.config.lm_hidden_dim;
    const total_tokens = std.math.mul(usize, num_tiles, n_v_per_tile) catch return error.IntegerOverflow;

    var out = try core.HostTensor.allocZeroed(allocator, .f32, &.{ total_tokens, lm_dim });
    errdefer out.deinit();
    const dst = try out.asSliceMut(f32);

    const src_all = try tiles_nchw.asSliceConst(f32);
    const tile_in_elems = 3 * h * w;
    const tile_out_elems = n_v_per_tile * lm_dim;

    for (0..num_tiles) |t| {
        const tile_slice = src_all[t * tile_in_elems .. (t + 1) * tile_in_elems];
        var trace = try encodeTileSliceWithTrace(allocator, weights, tile_slice, h, w);
        defer trace.deinit();
        const proj_slice = try trace.projected.asSliceConst(f32);
        @memcpy(dst[t * tile_out_elems .. (t + 1) * tile_out_elems], proj_slice);
    }

    return out;
}
