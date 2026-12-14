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

pub const LayerKind = enum(u8) {
    full_attention = 0,
    linear_attention = 1,
};

pub const GdnLayerWeights = struct {
    in_proj_qkv: HostTensor, // [conv_dim, D]
    in_proj_z: HostTensor, // [value_dim, D]
    in_proj_b: HostTensor, // [num_v_heads, D]
    in_proj_a: HostTensor, // [num_v_heads, D]
    conv1d_weight: HostTensor, // [conv_dim, conv_k]
    a_log: HostTensor, // [num_v_heads]
    dt_bias: HostTensor, // [num_v_heads]
    norm_weight: HostTensor, // [value_head_dim]
    out_proj: HostTensor, // [D, value_dim]

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!GdnLayerWeights {
        const d = cfg.d_model;
        const conv_dim = cfg.gdnConvDim();
        const val_dim = cfg.gdnValueDim();
        const hv = cfg.linear_num_value_heads;
        const dv = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;

        var in_proj_qkv = try HostTensor.allocZeroed(allocator, .f32, &.{ conv_dim, d });
        errdefer in_proj_qkv.deinit();
        var in_proj_z = try HostTensor.allocZeroed(allocator, .f32, &.{ val_dim, d });
        errdefer in_proj_z.deinit();
        var in_proj_b = try HostTensor.allocZeroed(allocator, .f32, &.{ hv, d });
        errdefer in_proj_b.deinit();
        var in_proj_a = try HostTensor.allocZeroed(allocator, .f32, &.{ hv, d });
        errdefer in_proj_a.deinit();
        var conv1d_weight = try HostTensor.allocZeroed(allocator, .f32, &.{ conv_dim, ck });
        errdefer conv1d_weight.deinit();
        var a_log = try HostTensor.allocZeroed(allocator, .f32, &.{hv});
        errdefer a_log.deinit();
        var dt_bias = try HostTensor.allocZeroed(allocator, .f32, &.{hv});
        errdefer dt_bias.deinit();
        var norm_weight = try HostTensor.allocZeroed(allocator, .f32, &.{dv});
        errdefer norm_weight.deinit();
        var out_proj = try HostTensor.allocZeroed(allocator, .f32, &.{ d, val_dim });
        errdefer out_proj.deinit();

        return .{
            .in_proj_qkv = in_proj_qkv,
            .in_proj_z = in_proj_z,
            .in_proj_b = in_proj_b,
            .in_proj_a = in_proj_a,
            .conv1d_weight = conv1d_weight,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .norm_weight = norm_weight,
            .out_proj = out_proj,
        };
    }

    pub fn clone(self: *const GdnLayerWeights, allocator: std.mem.Allocator) Error!GdnLayerWeights {
        var in_proj_qkv = try cloneHostTensor(allocator, &self.in_proj_qkv);
        errdefer in_proj_qkv.deinit();
        var in_proj_z = try cloneHostTensor(allocator, &self.in_proj_z);
        errdefer in_proj_z.deinit();
        var in_proj_b = try cloneHostTensor(allocator, &self.in_proj_b);
        errdefer in_proj_b.deinit();
        var in_proj_a = try cloneHostTensor(allocator, &self.in_proj_a);
        errdefer in_proj_a.deinit();
        var conv1d_weight = try cloneHostTensor(allocator, &self.conv1d_weight);
        errdefer conv1d_weight.deinit();
        var a_log = try cloneHostTensor(allocator, &self.a_log);
        errdefer a_log.deinit();
        var dt_bias = try cloneHostTensor(allocator, &self.dt_bias);
        errdefer dt_bias.deinit();
        var norm_weight = try cloneHostTensor(allocator, &self.norm_weight);
        errdefer norm_weight.deinit();
        var out_proj = try cloneHostTensor(allocator, &self.out_proj);
        errdefer out_proj.deinit();

        return .{
            .in_proj_qkv = in_proj_qkv,
            .in_proj_z = in_proj_z,
            .in_proj_b = in_proj_b,
            .in_proj_a = in_proj_a,
            .conv1d_weight = conv1d_weight,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .norm_weight = norm_weight,
            .out_proj = out_proj,
        };
    }

    pub fn deinit(self: *GdnLayerWeights) void {
        self.in_proj_qkv.deinit();
        self.in_proj_z.deinit();
        self.in_proj_b.deinit();
        self.in_proj_a.deinit();
        self.conv1d_weight.deinit();
        self.a_log.deinit();
        self.dt_bias.deinit();
        self.norm_weight.deinit();
        self.out_proj.deinit();
    }

    pub fn totalParams(self: *const GdnLayerWeights) u64 {
        const tensors = [_]*const HostTensor{
            &self.in_proj_qkv,
            &self.in_proj_z,
            &self.in_proj_b,
            &self.in_proj_a,
            &self.conv1d_weight,
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
            &self.out_proj,
        };
        var sum: u64 = 0;
        for (tensors) |t| {
            sum += @intCast(t.desc.numel() catch unreachable);
        }
        return sum;
    }
};

pub const TransformerLayerWeights = struct {
    layer_kind: LayerKind = .full_attention,
    attn_norm: HostTensor, // [D]
    w_q: HostTensor, // [qProjOutDim, D] for full_attention; [0, 0] for linear_attention
    w_k: HostTensor, // [n_kv_heads * head_dim, D] for full_attention; [0, 0] for linear_attention
    w_v: HostTensor, // [n_kv_heads * head_dim, D] for full_attention; [0, 0] for linear_attention
    w_o: HostTensor, // [D, n_heads * head_dim] for full_attention; [0, 0] for linear_attention
    q_bias: ?HostTensor = null, // [qProjOutDim] when has_qkv_bias (full_attention only)
    k_bias: ?HostTensor = null, // [n_kv_heads * head_dim] when has_qkv_bias (full_attention only)
    v_bias: ?HostTensor = null, // [n_kv_heads * head_dim] when has_qkv_bias (full_attention only)
    q_norm: ?HostTensor = null, // [head_dim] when has_qk_norm (full_attention only)
    k_norm: ?HostTensor = null, // [head_dim] when has_qk_norm (full_attention only)
    gdn: ?GdnLayerWeights = null, // populated when layer_kind == .linear_attention
    ffn_norm: HostTensor, // [D]
    w_gate: HostTensor, // [d_ff, D]
    w_up: HostTensor, // [d_ff, D]
    w_down: HostTensor, // [D, d_ff]

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!TransformerLayerWeights {
        return allocZeroedWithKind(allocator, cfg, .full_attention);
    }

    pub fn allocZeroedWithKind(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        kind: LayerKind,
    ) Error!TransformerLayerWeights {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;

        var attn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
        errdefer attn_norm.deinit();

        var w_q = if (kind == .full_attention)
            try HostTensor.allocZeroed(allocator, .f32, &.{ q_proj_out, d })
        else
            try HostTensor.allocZeroed(allocator, .f32, &.{ 0, 0 });
        errdefer w_q.deinit();
        var w_k = if (kind == .full_attention)
            try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, d })
        else
            try HostTensor.allocZeroed(allocator, .f32, &.{ 0, 0 });
        errdefer w_k.deinit();
        var w_v = if (kind == .full_attention)
            try HostTensor.allocZeroed(allocator, .f32, &.{ kv_dim, d })
        else
            try HostTensor.allocZeroed(allocator, .f32, &.{ 0, 0 });
        errdefer w_v.deinit();
        var w_o = if (kind == .full_attention)
            try HostTensor.allocZeroed(allocator, .f32, &.{ d, q_dim })
        else
            try HostTensor.allocZeroed(allocator, .f32, &.{ 0, 0 });
        errdefer w_o.deinit();

        var q_bias: ?HostTensor = if (kind == .full_attention and cfg.has_qkv_bias)
            try HostTensor.allocZeroed(allocator, .f32, &.{q_proj_out})
        else
            null;
        errdefer if (q_bias) |*t| t.deinit();
        var k_bias: ?HostTensor = if (kind == .full_attention and cfg.has_qkv_bias)
            try HostTensor.allocZeroed(allocator, .f32, &.{kv_dim})
        else
            null;
        errdefer if (k_bias) |*t| t.deinit();
        var v_bias: ?HostTensor = if (kind == .full_attention and cfg.has_qkv_bias)
            try HostTensor.allocZeroed(allocator, .f32, &.{kv_dim})
        else
            null;
        errdefer if (v_bias) |*t| t.deinit();
        var q_norm: ?HostTensor = if (kind == .full_attention and cfg.has_qk_norm)
            try HostTensor.allocZeroed(allocator, .f32, &.{cfg.head_dim})
        else
            null;
        errdefer if (q_norm) |*t| t.deinit();
        var k_norm: ?HostTensor = if (kind == .full_attention and cfg.has_qk_norm)
            try HostTensor.allocZeroed(allocator, .f32, &.{cfg.head_dim})
        else
            null;
        errdefer if (k_norm) |*t| t.deinit();

        var gdn: ?GdnLayerWeights = if (kind == .linear_attention)
            try GdnLayerWeights.allocZeroed(allocator, cfg)
        else
            null;
        errdefer if (gdn) |*g| g.deinit();

        var ffn_norm = try HostTensor.allocZeroed(allocator, .f32, &.{d});
        errdefer ffn_norm.deinit();
        var w_gate = try HostTensor.allocZeroed(allocator, .f32, &.{ ff, d });
        errdefer w_gate.deinit();
        var w_up = try HostTensor.allocZeroed(allocator, .f32, &.{ ff, d });
        errdefer w_up.deinit();
        var w_down = try HostTensor.allocZeroed(allocator, .f32, &.{ d, ff });
        errdefer w_down.deinit();

        return .{
            .layer_kind = kind,
            .attn_norm = attn_norm,
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_o = w_o,
            .q_bias = q_bias,
            .k_bias = k_bias,
            .v_bias = v_bias,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .gdn = gdn,
            .ffn_norm = ffn_norm,
            .w_gate = w_gate,
            .w_up = w_up,
            .w_down = w_down,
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
        var q_bias: ?HostTensor = if (self.q_bias) |*t| try cloneHostTensor(allocator, t) else null;
        errdefer if (q_bias) |*t| t.deinit();
        var k_bias: ?HostTensor = if (self.k_bias) |*t| try cloneHostTensor(allocator, t) else null;
        errdefer if (k_bias) |*t| t.deinit();
        var v_bias: ?HostTensor = if (self.v_bias) |*t| try cloneHostTensor(allocator, t) else null;
        errdefer if (v_bias) |*t| t.deinit();
        var q_norm: ?HostTensor = if (self.q_norm) |*t| try cloneHostTensor(allocator, t) else null;
        errdefer if (q_norm) |*t| t.deinit();
        var k_norm: ?HostTensor = if (self.k_norm) |*t| try cloneHostTensor(allocator, t) else null;
        errdefer if (k_norm) |*t| t.deinit();
        var gdn: ?GdnLayerWeights = if (self.gdn) |*g| try g.clone(allocator) else null;
        errdefer if (gdn) |*g| g.deinit();
        var ffn_norm = try cloneHostTensor(allocator, &self.ffn_norm);
        errdefer ffn_norm.deinit();
        var w_gate = try cloneHostTensor(allocator, &self.w_gate);
        errdefer w_gate.deinit();
        var w_up = try cloneHostTensor(allocator, &self.w_up);
        errdefer w_up.deinit();
        var w_down = try cloneHostTensor(allocator, &self.w_down);
        errdefer w_down.deinit();

        return .{
            .layer_kind = self.layer_kind,
            .attn_norm = attn_norm,
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_o = w_o,
            .q_bias = q_bias,
            .k_bias = k_bias,
            .v_bias = v_bias,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .gdn = gdn,
            .ffn_norm = ffn_norm,
            .w_gate = w_gate,
            .w_up = w_up,
            .w_down = w_down,
        };
    }

    pub fn deinit(self: *TransformerLayerWeights) void {
        self.attn_norm.deinit();
        self.w_q.deinit();
        self.w_k.deinit();
        self.w_v.deinit();
        self.w_o.deinit();
        if (self.q_bias) |*t| t.deinit();
        if (self.k_bias) |*t| t.deinit();
        if (self.v_bias) |*t| t.deinit();
        if (self.q_norm) |*t| t.deinit();
        if (self.k_norm) |*t| t.deinit();
        if (self.gdn) |*g| g.deinit();
        self.ffn_norm.deinit();
        self.w_gate.deinit();
        self.w_up.deinit();
        self.w_down.deinit();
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
        if (self.q_bias) |*t| sum += @intCast(t.desc.numel() catch unreachable);
        if (self.k_bias) |*t| sum += @intCast(t.desc.numel() catch unreachable);
        if (self.v_bias) |*t| sum += @intCast(t.desc.numel() catch unreachable);
        if (self.q_norm) |*t| sum += @intCast(t.desc.numel() catch unreachable);
        if (self.k_norm) |*t| sum += @intCast(t.desc.numel() catch unreachable);
        if (self.gdn) |*g| sum += g.totalParams();
        return sum;
    }
};

pub const TransformerStackWeights = struct {
    allocator: std.mem.Allocator,
    layers: []TransformerLayerWeights,
    final_norm: HostTensor, // [D]

    pub fn allocZeroed(allocator: std.mem.Allocator, cfg: *const PhotonConfig) Error!TransformerStackWeights {
        return allocZeroedWithLayersAndMask(allocator, cfg, cfg.n_layers, 0);
    }

    pub fn allocZeroedWithLayers(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        n_layers: usize,
    ) Error!TransformerStackWeights {
        return allocZeroedWithLayersAndMask(allocator, cfg, n_layers, 0);
    }

    pub fn allocZeroedWithLayersAndMask(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        n_layers: usize,
        gdn_mask: u64,
    ) Error!TransformerStackWeights {
        const layers = try allocator.alloc(TransformerLayerWeights, n_layers);
        var initialized: usize = 0;
        errdefer {
            for (layers[0..initialized]) |*layer| layer.deinit();
            allocator.free(layers);
        }

        for (layers, 0..) |*layer, li| {
            const is_gdn = cfg.has_gdn_layers and li < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(li))) != 0);
            const kind: LayerKind = if (is_gdn) .linear_attention else .full_attention;
            layer.* = try TransformerLayerWeights.allocZeroedWithKind(allocator, cfg, kind);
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
        var encoder = try TransformerStackWeights.allocZeroedWithLayersAndMask(
            allocator,
            cfg,
            cfg.encLayersAt(lvl),
            cfg.enc_gdn_mask[lvl],
        );
        errdefer encoder.deinit();
        var converter = try ConverterWeights.allocZeroed(allocator, cfg, lvl);
        errdefer converter.deinit();
        var decoder = try TransformerStackWeights.allocZeroedWithLayersAndMask(
            allocator,
            cfg,
            cfg.decLayersAt(lvl),
            cfg.dec_gdn_mask[lvl],
        );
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
    /// Trainable Lightning Indexer weights (always required in core_decode_group).
    indexer_w_q: HostTensor, // [D_idx, D_L]
    indexer_w_k: HostTensor, // [D_idx, D_L]
    indexer_w_head: HostTensor, // [H_idx]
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

        var indexer_w_q = try HostTensor.allocZeroed(allocator, .f32, &.{ @as(usize, cfg.lightning_indexer_dim), cfg.d_model });
        errdefer indexer_w_q.deinit();

        var indexer_w_k = try HostTensor.allocZeroed(allocator, .f32, &.{ @as(usize, cfg.lightning_indexer_dim), cfg.d_model });
        errdefer indexer_w_k.deinit();

        var indexer_w_head = try HostTensor.allocZeroed(allocator, .f32, &.{@as(usize, cfg.lightning_indexer_heads)});
        errdefer indexer_w_head.deinit();
        const init_val: f32 = 1.0 / @as(f32, @floatFromInt(cfg.lightning_indexer_heads));
        @memset(indexer_w_head.asSliceMut(f32) catch unreachable, init_val);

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

        var indexer_w_q = try cloneHostTensor(allocator, &self.indexer_w_q);
        errdefer indexer_w_q.deinit();

        var indexer_w_k = try cloneHostTensor(allocator, &self.indexer_w_k);
        errdefer indexer_w_k.deinit();

        var indexer_w_head = try cloneHostTensor(allocator, &self.indexer_w_head);
        errdefer indexer_w_head.deinit();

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
        self.indexer_w_q.deinit();
        self.indexer_w_k.deinit();
        self.indexer_w_head.deinit();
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
        sum += @intCast(self.indexer_w_q.desc.numel() catch unreachable);
        sum += @intCast(self.indexer_w_k.desc.numel() catch unreachable);
        sum += @intCast(self.indexer_w_head.desc.numel() catch unreachable);
        for (self.levels) |*lw| {
            sum += lw.totalParams();
        }
        return sum;
    }
};
