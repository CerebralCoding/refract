const std = @import("std");
const core = @import("../core/mod.zig");
const config_mod = @import("config.zig");

const HostTensor = core.HostTensor;
const PhotonConfig = config_mod.PhotonConfig;
const Error = config_mod.Error;

fn cloneHostTensor(allocator: std.mem.Allocator, src: *const HostTensor) Error!HostTensor {
    var dst = try HostTensor.allocZeroed(allocator, src.desc.dtype, src.desc.shape.slice());
    errdefer dst.deinit();
    const src_bytes = src.rawBytesConst();
    const dst_bytes = try dst.rawBytesMut();
    @memcpy(dst_bytes, src_bytes);
    return dst;
}

pub const MoeExpertWeights = struct {
    w_gate: HostTensor, // [D_exp, D]
    w_up: HostTensor, // [D_exp, D]
    w_down: HostTensor, // [D, D_exp]

    pub fn allocZeroed(allocator: std.mem.Allocator, d_model: usize, d_exp: usize) Error!MoeExpertWeights {
        var w_gate = try HostTensor.allocZeroed(allocator, .f32, &.{ d_exp, d_model });
        errdefer w_gate.deinit();
        var w_up = try HostTensor.allocZeroed(allocator, .f32, &.{ d_exp, d_model });
        errdefer w_up.deinit();
        var w_down = try HostTensor.allocZeroed(allocator, .f32, &.{ d_model, d_exp });
        errdefer w_down.deinit();
        return .{ .w_gate = w_gate, .w_up = w_up, .w_down = w_down };
    }

    pub fn clone(self: *const MoeExpertWeights, allocator: std.mem.Allocator) Error!MoeExpertWeights {
        var w_gate = try cloneHostTensor(allocator, &self.w_gate);
        errdefer w_gate.deinit();
        var w_up = try cloneHostTensor(allocator, &self.w_up);
        errdefer w_up.deinit();
        var w_down = try cloneHostTensor(allocator, &self.w_down);
        errdefer w_down.deinit();
        return .{ .w_gate = w_gate, .w_up = w_up, .w_down = w_down };
    }

    pub fn deinit(self: *MoeExpertWeights) void {
        self.w_gate.deinit();
        self.w_up.deinit();
        self.w_down.deinit();
    }

    pub fn totalParams(self: *const MoeExpertWeights) u64 {
        return @as(u64, @intCast(self.w_gate.desc.numel() catch unreachable)) +
            @as(u64, @intCast(self.w_up.desc.numel() catch unreachable)) +
            @as(u64, @intCast(self.w_down.desc.numel() catch unreachable));
    }
};

pub const MoeLayerWeights = struct {
    allocator: std.mem.Allocator,
    router: HostTensor, // [E, D]
    experts: []MoeExpertWeights, // length E
    shared_experts: []MoeExpertWeights, // length S

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!MoeLayerWeights {
        const d = cfg.d_model;
        const n_exp: usize = @intCast(cfg.moe_num_experts);
        const n_shared: usize = @intCast(cfg.moe_num_shared_experts);
        const d_exp: usize = @intCast(cfg.moe_intermediate_size);

        var router = try HostTensor.allocZeroed(allocator, .f32, &.{ n_exp, d });
        errdefer router.deinit();

        const experts = try allocator.alloc(MoeExpertWeights, n_exp);
        var exp_init: usize = 0;
        errdefer {
            for (experts[0..exp_init]) |*e| e.deinit();
            allocator.free(experts);
        }
        for (experts) |*e| {
            e.* = try MoeExpertWeights.allocZeroed(allocator, d, d_exp);
            exp_init += 1;
        }

        const shared_experts = try allocator.alloc(MoeExpertWeights, n_shared);
        var sh_init: usize = 0;
        errdefer {
            for (shared_experts[0..sh_init]) |*s| s.deinit();
            allocator.free(shared_experts);
        }
        for (shared_experts) |*s| {
            s.* = try MoeExpertWeights.allocZeroed(allocator, d, d_exp);
            sh_init += 1;
        }

        return .{
            .allocator = allocator,
            .router = router,
            .experts = experts,
            .shared_experts = shared_experts,
        };
    }

    pub fn clone(self: *const MoeLayerWeights, allocator: std.mem.Allocator) Error!MoeLayerWeights {
        var router = try cloneHostTensor(allocator, &self.router);
        errdefer router.deinit();

        const experts = try allocator.alloc(MoeExpertWeights, self.experts.len);
        var exp_init: usize = 0;
        errdefer {
            for (experts[0..exp_init]) |*e| e.deinit();
            allocator.free(experts);
        }
        for (self.experts, 0..) |*src_e, i| {
            experts[i] = try src_e.clone(allocator);
            exp_init += 1;
        }

        const shared_experts = try allocator.alloc(MoeExpertWeights, self.shared_experts.len);
        var sh_init: usize = 0;
        errdefer {
            for (shared_experts[0..sh_init]) |*s| s.deinit();
            allocator.free(shared_experts);
        }
        for (self.shared_experts, 0..) |*src_s, i| {
            shared_experts[i] = try src_s.clone(allocator);
            sh_init += 1;
        }

        return .{
            .allocator = allocator,
            .router = router,
            .experts = experts,
            .shared_experts = shared_experts,
        };
    }

    pub fn deinit(self: *MoeLayerWeights) void {
        self.router.deinit();
        for (self.experts) |*e| e.deinit();
        self.allocator.free(self.experts);
        for (self.shared_experts) |*s| s.deinit();
        self.allocator.free(self.shared_experts);
    }

    pub fn totalParams(self: *const MoeLayerWeights) u64 {
        var sum: u64 = @intCast(self.router.desc.numel() catch unreachable);
        for (self.experts) |*e| sum += e.totalParams();
        for (self.shared_experts) |*s| sum += s.totalParams();
        return sum;
    }
};

pub const TransformerLayerWeights = struct {
    attn_norm: HostTensor, // [D]
    w_q: HostTensor, // [n_heads * head_dim, D]
    w_k: HostTensor, // [n_kv_heads * head_dim, D]
    w_v: HostTensor, // [n_kv_heads * head_dim, D]
    w_o: HostTensor, // [D, n_heads * head_dim]
    ffn_norm: HostTensor, // [D]
    w_gate: HostTensor, // [d_ff, D] (or [0, 0] when moe != null)
    w_up: HostTensor, // [d_ff, D] (or [0, 0] when moe != null)
    w_down: HostTensor, // [D, d_ff] (or [0, 0] when moe != null)
    moe: ?MoeLayerWeights = null,

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!TransformerLayerWeights {
        return allocZeroedWithMoE(allocator, cfg, false);
    }

    pub fn allocZeroedWithMoE(allocator: std.mem.Allocator, cfg: *const PhotonConfig, use_moe: bool) Error!TransformerLayerWeights {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        var attn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
        errdefer attn_norm.deinit();
        var w_q = try HostTensor.allocZeroed(allocator, .f32, &.{ q_dim, d });
        errdefer w_q.deinit();
        var w_k = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, d });
        errdefer w_k.deinit();
        var w_v = try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, d });
        errdefer w_v.deinit();
        var w_o = try HostTensor.allocZeroed(allocator, .f32, &.{ d, q_dim });
        errdefer w_o.deinit();
        var ffn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
        errdefer ffn_norm.deinit();

        const is_moe = use_moe and cfg.moe_num_experts > 0;
        var w_gate = try HostTensor.allocZeroed(allocator, .f32, if (is_moe) &.{ 0, 0 } else &.{ ff, d });
        errdefer w_gate.deinit();
        var w_up = try HostTensor.allocZeroed(allocator, .f32, if (is_moe) &.{ 0, 0 } else &.{ ff, d });
        errdefer w_up.deinit();
        var w_down = try HostTensor.allocZeroed(allocator, .f32, if (is_moe) &.{ 0, 0 } else &.{ d, ff });
        errdefer w_down.deinit();
        var moe: ?MoeLayerWeights = if (is_moe) try MoeLayerWeights.allocZeroed(allocator, cfg) else null;
        errdefer if (moe) |*m| m.deinit();

        return .{
            .attn_norm = attn_norm,
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_o = w_o,
            .ffn_norm = ffn_norm,
            .w_gate = w_gate,
            .w_up = w_up,
            .w_down = w_down,
            .moe = moe,
        };
    }

    pub fn clone(self: *const TransformerLayerWeights, allocator: std.mem.Allocator) Error!TransformerLayerWeights {
        var attn_norm = try cloneHostTensor(allocator, &self.attn_norm);
        errdefer attn_norm.deinit();
        var w_q = try cloneHostTensor(allocator, &self.w_q);
        errdefer w_q.deinit();
        var w_k = try cloneHostTensor(allocator, &self.w_k);
        errdefer w_k.deinit();
        var w_v = try cloneHostTensor(allocator, &self.w_v);
        errdefer w_v.deinit();
        var w_o = try cloneHostTensor(allocator, &self.w_o);
        errdefer w_o.deinit();
        var ffn_norm = try cloneHostTensor(allocator, &self.ffn_norm);
        errdefer ffn_norm.deinit();
        var w_gate = try cloneHostTensor(allocator, &self.w_gate);
        errdefer w_gate.deinit();
        var w_up = try cloneHostTensor(allocator, &self.w_up);
        errdefer w_up.deinit();
        var w_down = try cloneHostTensor(allocator, &self.w_down);
        errdefer w_down.deinit();
        var moe: ?MoeLayerWeights = if (self.moe) |*m| try m.clone(allocator) else null;
        errdefer if (moe) |*m| m.deinit();

        return .{
            .attn_norm = attn_norm,
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_o = w_o,
            .ffn_norm = ffn_norm,
            .w_gate = w_gate,
            .w_up = w_up,
            .w_down = w_down,
            .moe = moe,
        };
    }

    pub fn deinit(self: *TransformerLayerWeights) void {
        self.attn_norm.deinit();
        self.w_q.deinit();
        self.w_k.deinit();
        self.w_v.deinit();
        self.w_o.deinit();
        self.ffn_norm.deinit();
        self.w_gate.deinit();
        self.w_up.deinit();
        self.w_down.deinit();
        if (self.moe) |*m| {
            m.deinit();
            self.moe = null;
        }
    }

    pub fn totalParams(self: *const TransformerLayerWeights) u64 {
        const tensors = [_]*const HostTensor{
            &self.attn_norm,
            &self.w_q,
            &self.w_k,
            &self.w_v,
            &self.w_o,
            &self.ffn_norm,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
        };
        var sum: u64 = 0;
        for (tensors) |t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        if (self.moe) |*m| {
            sum += m.totalParams();
        }
        return sum;
    }
};

pub const TransformerStackWeights = struct {
    allocator: std.mem.Allocator,
    layers: []TransformerLayerWeights,
    final_norm: HostTensor, // [D]

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!TransformerStackWeights {
        return allocZeroedWithMoE(allocator, cfg, false);
    }

    pub fn allocZeroedWithMoE(allocator: std.mem.Allocator, cfg: *const PhotonConfig, use_moe: bool) Error!TransformerStackWeights {
        const layers = try allocator.alloc(TransformerLayerWeights, cfg.n_layers);
        var initialized: usize = 0;
        errdefer {
            for (layers[0..initialized]) |*layer| layer.deinit();
            allocator.free(layers);
        }

        for (layers) |*layer| {
            layer.* = try TransformerLayerWeights.allocZeroedWithMoE(allocator, cfg, use_moe);
            initialized += 1;
        }

        var final_norm = try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model});
        errdefer final_norm.deinit();

        return .{
            .allocator = allocator,
            .layers = layers,
            .final_norm = final_norm,
        };
    }

    pub fn clone(self: *const TransformerStackWeights, allocator: std.mem.Allocator) Error!TransformerStackWeights {
        const layers = try allocator.alloc(TransformerLayerWeights, self.layers.len);
        var initialized: usize = 0;
        errdefer {
            for (layers[0..initialized]) |*layer| layer.deinit();
            allocator.free(layers);
        }

        for (self.layers, 0..) |*src_layer, i| {
            layers[i] = try src_layer.clone(allocator);
            initialized += 1;
        }

        var final_norm = try cloneHostTensor(allocator, &self.final_norm);
        errdefer final_norm.deinit();

        return .{
            .allocator = allocator,
            .layers = layers,
            .final_norm = final_norm,
        };
    }

    pub fn deinit(self: *TransformerStackWeights) void {
        for (self.layers) |*layer| layer.deinit();
        self.allocator.free(self.layers);
        self.final_norm.deinit();
    }

    pub fn totalParams(self: *const TransformerStackWeights) u64 {
        var sum: u64 = @intCast(self.final_norm.desc.numel() catch unreachable);
        for (self.layers) |*layer| {
            sum += layer.totalParams();
        }
        return sum;
    }
};

pub const ChunkerWeights = union(enum) {
    concat: void,
    rmsnorm_linear: struct {
        norm_weight: HostTensor, // [C_l * D_in]
        proj_weight: HostTensor, // [D_out, C_l * D_in]
        proj_bias: HostTensor, // [D_out]
    },
    pos_linear: struct {
        pos_emb: HostTensor, // [C_l, D_in]
        proj_weight: HostTensor, // [D_out, C_l * D_in]
        proj_bias: HostTensor, // [D_out]
    },
    linear: struct {
        proj_weight: HostTensor, // [D_out, C_l * D_in]
        proj_bias: HostTensor, // [D_out]
    },

    pub fn allocZeroed(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        lvl: usize,
    ) Error!ChunkerWeights {
        const c_l = cfg.chunk_sizes[lvl];
        const d_in = cfg.chunkerInputDim(lvl);
        const d_out = cfg.d_model;
        const flat_in = c_l * d_in;

        return switch (cfg.chunkerTypeAt(lvl)) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => blk: {
                var norm_weight = try HostTensor.allocZeroed(allocator, .f32, &.{flat_in});
                errdefer norm_weight.deinit();
                var proj_weight = try HostTensor.allocZeroed(allocator, .f32, &.{ d_out, flat_in });
                errdefer proj_weight.deinit();
                var proj_bias = try HostTensor.allocZeroed(allocator, .f32, &.{d_out});
                errdefer proj_bias.deinit();
                break :blk .{ .rmsnorm_linear = .{
                    .norm_weight = norm_weight,
                    .proj_weight = proj_weight,
                    .proj_bias = proj_bias,
                } };
            },
            .pos_linear => blk: {
                var pos_emb = try HostTensor.allocZeroed(allocator, .f32, &.{ c_l, d_in });
                errdefer pos_emb.deinit();
                var proj_weight = try HostTensor.allocZeroed(allocator, .f32, &.{ d_out, flat_in });
                errdefer proj_weight.deinit();
                var proj_bias = try HostTensor.allocZeroed(allocator, .f32, &.{d_out});
                errdefer proj_bias.deinit();
                break :blk .{ .pos_linear = .{
                    .pos_emb = pos_emb,
                    .proj_weight = proj_weight,
                    .proj_bias = proj_bias,
                } };
            },
            .linear => blk: {
                var proj_weight = try HostTensor.allocZeroed(allocator, .f32, &.{ d_out, flat_in });
                errdefer proj_weight.deinit();
                var proj_bias = try HostTensor.allocZeroed(allocator, .f32, &.{d_out});
                errdefer proj_bias.deinit();
                break :blk .{ .linear = .{
                    .proj_weight = proj_weight,
                    .proj_bias = proj_bias,
                } };
            },
        };
    }

    pub fn clone(self: *const ChunkerWeights, allocator: std.mem.Allocator) Error!ChunkerWeights {
        return switch (self.*) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => |*w| blk: {
                var norm_weight = try cloneHostTensor(allocator, &w.norm_weight);
                errdefer norm_weight.deinit();
                var proj_weight = try cloneHostTensor(allocator, &w.proj_weight);
                errdefer proj_weight.deinit();
                var proj_bias = try cloneHostTensor(allocator, &w.proj_bias);
                errdefer proj_bias.deinit();
                break :blk .{ .rmsnorm_linear = .{
                    .norm_weight = norm_weight,
                    .proj_weight = proj_weight,
                    .proj_bias = proj_bias,
                } };
            },
            .pos_linear => |*w| blk: {
                var pos_emb = try cloneHostTensor(allocator, &w.pos_emb);
                errdefer pos_emb.deinit();
                var proj_weight = try cloneHostTensor(allocator, &w.proj_weight);
                errdefer proj_weight.deinit();
                var proj_bias = try cloneHostTensor(allocator, &w.proj_bias);
                errdefer proj_bias.deinit();
                break :blk .{ .pos_linear = .{
                    .pos_emb = pos_emb,
                    .proj_weight = proj_weight,
                    .proj_bias = proj_bias,
                } };
            },
            .linear => |*w| blk: {
                var proj_weight = try cloneHostTensor(allocator, &w.proj_weight);
                errdefer proj_weight.deinit();
                var proj_bias = try cloneHostTensor(allocator, &w.proj_bias);
                errdefer proj_bias.deinit();
                break :blk .{ .linear = .{
                    .proj_weight = proj_weight,
                    .proj_bias = proj_bias,
                } };
            },
        };
    }

    pub fn deinit(self: *ChunkerWeights) void {
        switch (self.*) {
            .concat => {},
            .rmsnorm_linear => |*w| {
                w.norm_weight.deinit();
                w.proj_weight.deinit();
                w.proj_bias.deinit();
            },
            .pos_linear => |*w| {
                w.pos_emb.deinit();
                w.proj_weight.deinit();
                w.proj_bias.deinit();
            },
            .linear => |*w| {
                w.proj_weight.deinit();
                w.proj_bias.deinit();
            },
        }
    }

    pub fn totalParams(self: *const ChunkerWeights) u64 {
        return switch (self.*) {
            .concat => 0,
            .rmsnorm_linear => |*w| @as(u64, @intCast(w.norm_weight.desc.numel() catch unreachable)) +
                @as(u64, @intCast(w.proj_weight.desc.numel() catch unreachable)) +
                @as(u64, @intCast(w.proj_bias.desc.numel() catch unreachable)),
            .pos_linear => |*w| @as(u64, @intCast(w.pos_emb.desc.numel() catch unreachable)) +
                @as(u64, @intCast(w.proj_weight.desc.numel() catch unreachable)) +
                @as(u64, @intCast(w.proj_bias.desc.numel() catch unreachable)),
            .linear => |*w| @as(u64, @intCast(w.proj_weight.desc.numel() catch unreachable)) +
                @as(u64, @intCast(w.proj_bias.desc.numel() catch unreachable)),
        };
    }
};

pub const ConverterWeights = struct {
    weight: HostTensor, // [R_l * D_{l-1_dec}, D_l]
    bias: HostTensor, // [R_l * D_{l-1_dec}]

    pub fn allocZeroed(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        lvl: usize,
    ) Error!ConverterWeights {
        const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
        var weight = try HostTensor.allocZeroed(allocator, .f32, &.{ expanded, cfg.d_model });
        errdefer weight.deinit();
        var bias = try HostTensor.allocZeroed(allocator, .f32, &.{expanded});
        errdefer bias.deinit();
        return .{ .weight = weight, .bias = bias };
    }

    pub fn clone(self: *const ConverterWeights, allocator: std.mem.Allocator) Error!ConverterWeights {
        var weight = try cloneHostTensor(allocator, &self.weight);
        errdefer weight.deinit();
        var bias = try cloneHostTensor(allocator, &self.bias);
        errdefer bias.deinit();
        return .{ .weight = weight, .bias = bias };
    }

    pub fn deinit(self: *ConverterWeights) void {
        self.weight.deinit();
        self.bias.deinit();
    }

    pub fn totalParams(self: *const ConverterWeights) u64 {
        return @as(u64, @intCast(self.weight.desc.numel() catch unreachable)) +
            @as(u64, @intCast(self.bias.desc.numel() catch unreachable));
    }
};

pub const LevelWeights = struct {
    chunker: ChunkerWeights,
    encoder: TransformerStackWeights,
    converter: ConverterWeights,
    decoder: TransformerStackWeights,

    pub fn allocZeroed(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        lvl: usize,
    ) Error!LevelWeights {
        var chunker = try ChunkerWeights.allocZeroed(allocator, cfg, lvl);
        errdefer chunker.deinit();
        const is_top_moe = (lvl + 1 == cfg.num_levels and cfg.moe_num_experts > 0);
        var encoder = try TransformerStackWeights.allocZeroedWithMoE(allocator, cfg, is_top_moe);
        errdefer encoder.deinit();
        var converter = try ConverterWeights.allocZeroed(allocator, cfg, lvl);
        errdefer converter.deinit();
        var decoder = try TransformerStackWeights.allocZeroed(allocator, cfg);
        errdefer decoder.deinit();
        return .{
            .chunker = chunker,
            .encoder = encoder,
            .converter = converter,
            .decoder = decoder,
        };
    }

    pub fn clone(self: *const LevelWeights, allocator: std.mem.Allocator) Error!LevelWeights {
        var chunker = try self.chunker.clone(allocator);
        errdefer chunker.deinit();
        var encoder = try self.encoder.clone(allocator);
        errdefer encoder.deinit();
        var converter = try self.converter.clone(allocator);
        errdefer converter.deinit();
        var decoder = try self.decoder.clone(allocator);
        errdefer decoder.deinit();
        return .{
            .chunker = chunker,
            .encoder = encoder,
            .converter = converter,
            .decoder = decoder,
        };
    }

    pub fn deinit(self: *LevelWeights) void {
        self.chunker.deinit();
        self.encoder.deinit();
        self.converter.deinit();
        self.decoder.deinit();
    }

    pub fn totalParams(self: *const LevelWeights) u64 {
        return self.chunker.totalParams() +
            self.encoder.totalParams() +
            self.converter.totalParams() +
            self.decoder.totalParams();
    }
};

/// Owned FP32 parameter container for arbitrary hierarchy depth `L >= 1`.
/// Strictly separates encoder token embeddings, decoder token embeddings, LM head,
/// start latent, and per-level chunker / encoder / converter / decoder weights.
pub const PhotonWeights = struct {
    allocator: std.mem.Allocator,
    config: PhotonConfig,
    /// Provenance flag (Mandate §2): synthetic fixtures are explicitly marked.
    is_synthetic_fixture: bool = false,

    enc_embed: HostTensor, // [V, D_0_enc]
    dec_embed: HostTensor, // [V, D_0_dec] (untied)
    lm_head: HostTensor, // [V, D_0_dec] (untied)
    start_latent: ?HostTensor, // [D_L] when start_latent_mode == .learned
    top_enc_loop_in_alpha: ?HostTensor = null, // [1] when top_encoder_loops > 1 (init 0 -> sigmoid=0.5)
    top_enc_loop_out_alpha: ?HostTensor = null, // [1] when top_encoder_loops > 1 (init 0 -> tanh=0.0)
    /// Optional parallel MTP projection matrices `[D_0_dec, 2 * D_0_dec]` for `i in 0..mtp_num_heads` (ADR-0005).
    mtp_head_projs: ?[]HostTensor = null,
    /// Optional trainable Lightning Indexer weights (ADR-0007): present iff `lightning_indexer_dim > 0`.
    indexer_w_q: ?HostTensor = null, // [D_idx, D_L]
    indexer_w_k: ?HostTensor = null, // [D_idx, D_L]
    indexer_w_head: ?HostTensor = null, // [H_idx]
    levels: []LevelWeights, // length L (0-based lvl = l - 1)

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: PhotonConfig) Error!PhotonWeights {
        try cfg.validate();

        var enc_embed = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d_0_enc });
        errdefer enc_embed.deinit();
        var dec_embed = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d0Dec() });
        errdefer dec_embed.deinit();
        var lm_head = try HostTensor.allocZeroed(allocator, .f32, &.{ cfg.vocab_size, cfg.d0Dec() });
        errdefer lm_head.deinit();

        var start_latent: ?HostTensor = switch (cfg.start_latent_mode) {
            .learned => try HostTensor.allocZeroed(allocator, .f32, &.{cfg.d_model}),
            .zeros => null,
        };
        errdefer if (start_latent) |*sl| sl.deinit();

        var top_enc_loop_in_alpha: ?HostTensor = if (cfg.top_encoder_loops > 1)
            try HostTensor.allocZeroed(allocator, .f32, &.{1})
        else
            null;
        errdefer if (top_enc_loop_in_alpha) |*t| t.deinit();

        var top_enc_loop_out_alpha: ?HostTensor = if (cfg.top_encoder_loops > 1)
            try HostTensor.allocZeroed(allocator, .f32, &.{1})
        else
            null;
        errdefer if (top_enc_loop_out_alpha) |*t| t.deinit();

        const mtp_head_projs: ?[]HostTensor = if (cfg.mtp_num_heads > 0) blk: {
            const k: usize = @intCast(cfg.mtp_num_heads);
            const projs = try allocator.alloc(HostTensor, k);
            var mtp_init: usize = 0;
            errdefer {
                for (projs[0..mtp_init]) |*p| p.deinit();
                allocator.free(projs);
            }
            const d_dec = cfg.d0Dec();
            for (projs) |*p| {
                p.* = try HostTensor.allocZeroed(allocator, .f32, &.{ d_dec, 2 * d_dec });
                mtp_init += 1;
            }
            break :blk projs;
        } else null;
        errdefer if (mtp_head_projs) |projs| {
            for (projs) |*p| p.deinit();
            allocator.free(projs);
        };

        var indexer_w_q: ?HostTensor = if (cfg.lightning_indexer_dim > 0)
            try HostTensor.allocZeroed(allocator, .f32, &.{ @as(usize, cfg.lightning_indexer_dim), cfg.d_model })
        else
            null;
        errdefer if (indexer_w_q) |*t| t.deinit();

        var indexer_w_k: ?HostTensor = if (cfg.lightning_indexer_dim > 0)
            try HostTensor.allocZeroed(allocator, .f32, &.{ @as(usize, cfg.lightning_indexer_dim), cfg.d_model })
        else
            null;
        errdefer if (indexer_w_k) |*t| t.deinit();

        var indexer_w_head: ?HostTensor = if (cfg.lightning_indexer_dim > 0) blk: {
            var h_t = try HostTensor.allocZeroed(allocator, .f32, &.{@as(usize, cfg.lightning_indexer_heads)});
            const init_val: f32 = 1.0 / @as(f32, @floatFromInt(cfg.lightning_indexer_heads));
            @memset(h_t.asSliceMut(f32) catch unreachable, init_val);
            break :blk h_t;
        } else null;
        errdefer if (indexer_w_head) |*t| t.deinit();

        const levels = try allocator.alloc(LevelWeights, cfg.num_levels);
        var initialized: usize = 0;
        errdefer {
            for (levels[0..initialized]) |*lw| lw.deinit();
            allocator.free(levels);
        }
        for (levels, 0..) |*lw, lvl| {
            lw.* = try LevelWeights.allocZeroed(allocator, &cfg, lvl);
            initialized += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .is_synthetic_fixture = false,
            .enc_embed = enc_embed,
            .dec_embed = dec_embed,
            .lm_head = lm_head,
            .start_latent = start_latent,
            .top_enc_loop_in_alpha = top_enc_loop_in_alpha,
            .top_enc_loop_out_alpha = top_enc_loop_out_alpha,
            .mtp_head_projs = mtp_head_projs,
            .indexer_w_q = indexer_w_q,
            .indexer_w_k = indexer_w_k,
            .indexer_w_head = indexer_w_head,
            .levels = levels,
        };
    }

    pub fn clone(self: *const PhotonWeights, allocator: std.mem.Allocator) Error!PhotonWeights {
        var enc_embed = try cloneHostTensor(allocator, &self.enc_embed);
        errdefer enc_embed.deinit();
        var dec_embed = try cloneHostTensor(allocator, &self.dec_embed);
        errdefer dec_embed.deinit();
        var lm_head = try cloneHostTensor(allocator, &self.lm_head);
        errdefer lm_head.deinit();

        var start_latent: ?HostTensor = if (self.start_latent) |*sl|
            try cloneHostTensor(allocator, sl)
        else
            null;
        errdefer if (start_latent) |*sl| sl.deinit();

        var top_enc_loop_in_alpha: ?HostTensor = if (self.top_enc_loop_in_alpha) |*t|
            try cloneHostTensor(allocator, t)
        else
            null;
        errdefer if (top_enc_loop_in_alpha) |*t| t.deinit();

        var top_enc_loop_out_alpha: ?HostTensor = if (self.top_enc_loop_out_alpha) |*t|
            try cloneHostTensor(allocator, t)
        else
            null;
        errdefer if (top_enc_loop_out_alpha) |*t| t.deinit();

        const mtp_head_projs: ?[]HostTensor = if (self.mtp_head_projs) |src_projs| blk: {
            const projs = try allocator.alloc(HostTensor, src_projs.len);
            var mtp_init: usize = 0;
            errdefer {
                for (projs[0..mtp_init]) |*p| p.deinit();
                allocator.free(projs);
            }
            for (src_projs, 0..) |*src_p, i| {
                projs[i] = try cloneHostTensor(allocator, src_p);
                mtp_init += 1;
            }
            break :blk projs;
        } else null;
        errdefer if (mtp_head_projs) |projs| {
            for (projs) |*p| p.deinit();
            allocator.free(projs);
        };

        var indexer_w_q: ?HostTensor = if (self.indexer_w_q) |*t|
            try cloneHostTensor(allocator, t)
        else
            null;
        errdefer if (indexer_w_q) |*t| t.deinit();

        var indexer_w_k: ?HostTensor = if (self.indexer_w_k) |*t|
            try cloneHostTensor(allocator, t)
        else
            null;
        errdefer if (indexer_w_k) |*t| t.deinit();

        var indexer_w_head: ?HostTensor = if (self.indexer_w_head) |*t|
            try cloneHostTensor(allocator, t)
        else
            null;
        errdefer if (indexer_w_head) |*t| t.deinit();

        const levels = try allocator.alloc(LevelWeights, self.levels.len);
        var initialized: usize = 0;
        errdefer {
            for (levels[0..initialized]) |*lw| lw.deinit();
            allocator.free(levels);
        }
        for (self.levels, 0..) |*src_lw, i| {
            levels[i] = try src_lw.clone(allocator);
            initialized += 1;
        }

        return .{
            .allocator = allocator,
            .config = self.config,
            .is_synthetic_fixture = self.is_synthetic_fixture,
            .enc_embed = enc_embed,
            .dec_embed = dec_embed,
            .lm_head = lm_head,
            .start_latent = start_latent,
            .top_enc_loop_in_alpha = top_enc_loop_in_alpha,
            .top_enc_loop_out_alpha = top_enc_loop_out_alpha,
            .mtp_head_projs = mtp_head_projs,
            .indexer_w_q = indexer_w_q,
            .indexer_w_k = indexer_w_k,
            .indexer_w_head = indexer_w_head,
            .levels = levels,
        };
    }

    pub fn deinit(self: *PhotonWeights) void {
        self.enc_embed.deinit();
        self.dec_embed.deinit();
        self.lm_head.deinit();
        if (self.start_latent) |*sl| sl.deinit();
        if (self.top_enc_loop_in_alpha) |*t| t.deinit();
        if (self.top_enc_loop_out_alpha) |*t| t.deinit();
        if (self.mtp_head_projs) |projs| {
            for (projs) |*p| p.deinit();
            self.allocator.free(projs);
        }
        if (self.indexer_w_q) |*t| t.deinit();
        if (self.indexer_w_k) |*t| t.deinit();
        if (self.indexer_w_head) |*t| t.deinit();
        for (self.levels) |*lw| lw.deinit();
        self.allocator.free(self.levels);
    }

    pub fn totalParams(self: *const PhotonWeights) u64 {
        var sum: u64 = 0;
        sum += @intCast(self.enc_embed.desc.numel() catch unreachable);
        sum += @intCast(self.dec_embed.desc.numel() catch unreachable);
        sum += @intCast(self.lm_head.desc.numel() catch unreachable);
        if (self.start_latent) |*sl| {
            sum += @intCast(sl.desc.numel() catch unreachable);
        }
        if (self.top_enc_loop_in_alpha) |*t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        if (self.top_enc_loop_out_alpha) |*t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        if (self.mtp_head_projs) |projs| {
            for (projs) |*p| {
                sum += @intCast(p.desc.numel() catch unreachable);
            }
        }
        if (self.indexer_w_q) |*t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        if (self.indexer_w_k) |*t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        if (self.indexer_w_head) |*t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        for (self.levels) |*lw| {
            sum += lw.totalParams();
        }
        return sum;
    }
};
