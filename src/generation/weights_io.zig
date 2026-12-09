const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");

pub const WeightsIoError = error{
    UnsupportedCheckpointDType,
    IncompatibleHierarchyConfig,
    DimensionExceedsU32,
};

pub const Error = WeightsIoError ||
    model.ValidateError ||
    photon.Error ||
    core.CoreError ||
    std.mem.Allocator.Error;

pub const SaveOptions = struct {
    /// Deterministic provenance seed written into the RFRT v1 header.
    provenance_seed: u64 = 0,
    /// Optional `max_seq_len` recorded in Section B (`0` = runtime-chosen).
    max_seq_len: u32 = 0,
    /// Specification version tag written into the RFRT v1 header.
    spec_version: []const u8 = model.DEFAULT_SPEC_VERSION,
};

pub const LoadedWeights = struct {
    weights: photon.PhotonWeights,
    provenance: model.Provenance,
    sha256: [model.SHA256_SIZE]u8,
    max_seq_len: u32,

    pub fn deinit(self: *LoadedWeights) void {
        self.weights.deinit();
    }
};

fn toModelChunkerType(ct: photon.ChunkerType) model.ChunkerType {
    return switch (ct) {
        .concat => .concat,
        .rmsnorm_linear => .rmsnorm_linear,
        .pos_linear => .pos_linear,
        .linear => .linear,
    };
}

fn toPhotonChunkerType(ct: model.ChunkerType) photon.ChunkerType {
    return switch (ct) {
        .concat => .concat,
        .rmsnorm_linear => .rmsnorm_linear,
        .pos_linear => .pos_linear,
        .linear => .linear,
    };
}

fn toModelStartLatentMode(m: photon.StartLatentMode) model.StartLatentMode {
    return switch (m) {
        .learned => .learned,
        .zeros => .zeros,
    };
}

fn toPhotonStartLatentMode(m: model.StartLatentMode) photon.StartLatentMode {
    return switch (m) {
        .learned => .learned,
        .zeros => .zeros,
    };
}

fn castU32(val: usize) WeightsIoError!u32 {
    return std.math.cast(u32, val) orelse error.DimensionExceedsU32;
}

/// Converts a validated `photon.PhotonConfig` into a canonical `model.HierarchyMeta` (FP32).
pub fn configToMeta(cfg: *const photon.PhotonConfig, max_seq_len: u32) Error!model.HierarchyMeta {
    try cfg.validate();

    var chunk_sizes: [photon.MAX_LEVELS]u32 = @splat(0);
    var prefix_lens: [photon.MAX_LEVELS]u32 = @splat(0);
    var chunker_types: [photon.MAX_LEVELS]model.ChunkerType = @splat(.concat);

    for (0..cfg.num_levels) |lvl| {
        chunk_sizes[lvl] = try castU32(cfg.chunk_sizes[lvl]);
        prefix_lens[lvl] = try castU32(cfg.prefix_lens[lvl]);
        chunker_types[lvl] = toModelChunkerType(cfg.chunkerTypeAt(lvl));
    }

    return model.HierarchyMeta.initUniform(.{
        .vocab_size = try castU32(cfg.vocab_size),
        .enc_embed_dim = try castU32(cfg.d_0_enc),
        .hidden_dim = try castU32(cfg.d_model),
        .dec_embed_dim = try castU32(cfg.d0Dec()),
        .d_ff = try castU32(cfg.d_ff),
        .n_heads = try castU32(cfg.n_heads),
        .n_kv_heads = try castU32(cfg.n_kv_heads),
        .head_dim = try castU32(cfg.head_dim),
        .n_layers = try castU32(cfg.n_layers),
        .chunk_sizes = chunk_sizes[0..cfg.num_levels],
        .prefix_lens = prefix_lens[0..cfg.num_levels],
        .chunker_types = chunker_types[0..cfg.num_levels],
        .max_seq_len = max_seq_len,
        .rope_theta = cfg.rope_theta,
        .norm_eps = cfg.norm_eps,
        .start_latent_mode = toModelStartLatentMode(cfg.start_latent_mode),
        .dtype = .f32,
        .local_swa_window = cfg.local_swa_window,
        .top_encoder_loops = cfg.top_encoder_loops,
        .mtp_num_heads = cfg.mtp_num_heads,
        .sparse_recall_top_k = cfg.sparse_recall_top_k,
        .lightning_indexer_dim = cfg.lightning_indexer_dim,
        .lightning_indexer_heads = cfg.lightning_indexer_heads,
        .moe_num_experts = cfg.moe_num_experts,
        .moe_top_k = cfg.moe_top_k,
        .moe_num_shared_experts = cfg.moe_num_shared_experts,
        .moe_intermediate_size = cfg.moe_intermediate_size,
        .moe_norm_topk_prob = cfg.moe_norm_topk_prob,
    });
}

/// Converts a validated FP32 `model.HierarchyMeta` into a `photon.PhotonConfig`,
/// strictly rejecting non-FP32 dtypes or non-uniform stack parameters unsupported by the FP32 oracle.
pub fn metaToConfig(meta: *const model.HierarchyMeta) Error!photon.PhotonConfig {
    try meta.validate();
    if (meta.dtype != .f32) return error.UnsupportedCheckpointDType;

    const num_levels: usize = meta.num_levels;
    if (num_levels == 0 or num_levels > photon.MAX_LEVELS) {
        return error.IncompatibleHierarchyConfig;
    }

    const l0 = meta.levels[0];
    if (meta.dec_embed_dim != l0.hidden_dim) return error.IncompatibleHierarchyConfig;
    if (l0.enc_layers != l0.dec_layers) return error.IncompatibleHierarchyConfig;

    var chunk_sizes: [photon.MAX_LEVELS]usize = @splat(0);
    var prefix_lens: [photon.MAX_LEVELS]usize = @splat(0);
    const higher_chunker_type: photon.ChunkerType = if (num_levels >= 2)
        toPhotonChunkerType(meta.levels[1].chunker_type)
    else
        .rmsnorm_linear;

    for (0..num_levels) |lvl| {
        const lm = meta.levels[lvl];
        if (lm.hidden_dim != l0.hidden_dim or
            lm.d_ff != l0.d_ff or
            lm.n_heads != l0.n_heads or
            lm.n_kv_heads != l0.n_kv_heads or
            lm.head_dim != l0.head_dim or
            lm.enc_layers != l0.enc_layers or
            lm.dec_layers != l0.dec_layers)
        {
            return error.IncompatibleHierarchyConfig;
        }
        if (lvl >= 1 and toPhotonChunkerType(lm.chunker_type) != higher_chunker_type) {
            return error.IncompatibleHierarchyConfig;
        }
        chunk_sizes[lvl] = lm.chunk_size;
        prefix_lens[lvl] = lm.prefix_len;
    }

    return photon.PhotonConfig.initLevels(
        chunk_sizes[0..num_levels],
        prefix_lens[0..num_levels],
        .{
            .vocab_size = meta.vocab_size,
            .d_0_enc = meta.enc_embed_dim,
            .d_model = l0.hidden_dim,
            .d_0_dec = meta.dec_embed_dim,
            .d_ff = l0.d_ff,
            .n_heads = l0.n_heads,
            .n_kv_heads = l0.n_kv_heads,
            .head_dim = l0.head_dim,
            .n_layers = l0.enc_layers,
            .rope_theta = meta.rope_theta,
            .norm_eps = meta.norm_eps,
            .level1_chunker_type = toPhotonChunkerType(l0.chunker_type),
            .chunker_type = higher_chunker_type,
            .start_latent_mode = toPhotonStartLatentMode(meta.start_latent_mode),
            .local_swa_window = meta.local_swa_window,
            .top_encoder_loops = meta.top_encoder_loops,
            .mtp_num_heads = meta.mtp_num_heads,
            .sparse_recall_top_k = meta.sparse_recall_top_k,
            .lightning_indexer_dim = meta.lightning_indexer_dim,
            .lightning_indexer_heads = meta.lightning_indexer_heads,
            .moe_num_experts = meta.moe_num_experts,
            .moe_top_k = meta.moe_top_k,
            .moe_num_shared_experts = meta.moe_num_shared_experts,
            .moe_intermediate_size = meta.moe_intermediate_size,
            .moe_norm_topk_prob = meta.moe_norm_topk_prob,
        },
    );
}

fn stageNamedTensor(
    writer: *model.CheckpointWriter,
    comptime fmt: []const u8,
    args: anytype,
    tensor: *const core.HostTensor,
) (model.ModelIoError || core.CoreError)!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const tmp_name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;
    // Resolve canonical persistent name slice owned by `writer.manifest` so staged metadata never dangles.
    const idx = writer.expected_index.get(tmp_name) orelse return error.UnexpectedTensor;
    const canonical_name = writer.manifest.tensors[idx].name();
    try writer.addHostTensor(canonical_name, tensor);
}

fn stageStack(
    writer: *model.CheckpointWriter,
    l1: usize,
    comptime role: []const u8,
    stack: *const photon.TransformerStackWeights,
) (model.ModelIoError || core.CoreError)!void {
    for (stack.layers, 0..) |*layer, i| {
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &layer.attn_norm);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, &layer.w_q);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, &layer.w_k);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, &layer.w_v);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, &layer.w_o);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &layer.ffn_norm);
        if (layer.moe) |*moe| {
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.router.weight", .{ l1, i }, &moe.router);
            for (moe.experts, 0..) |*exp_w, e| {
                try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_gate", .{ l1, i, e }, &exp_w.w_gate);
                try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_up", .{ l1, i, e }, &exp_w.w_up);
                try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_down", .{ l1, i, e }, &exp_w.w_down);
            }
            for (moe.shared_experts, 0..) |*sh_w, s| {
                try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_gate", .{ l1, i, s }, &sh_w.w_gate);
                try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_up", .{ l1, i, s }, &sh_w.w_up);
                try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_down", .{ l1, i, s }, &sh_w.w_down);
            }
        } else {
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, &layer.w_gate);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, &layer.w_up);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, &layer.w_down);
        }
    }
    try stageNamedTensor(writer, "level.{d}." ++ role ++ ".final_norm.weight", .{l1}, &stack.final_norm);
}

/// Stages all tensors from `weights` into `writer` with zero layout transposition.
/// Every tensor shape, dtype, and canonical name is strictly verified by `CheckpointWriter`.
pub fn populateWriter(writer: *model.CheckpointWriter, weights: *const photon.PhotonWeights) Error!void {
    try weights.config.validate();

    try stageNamedTensor(writer, "enc_embed.weight", .{}, &weights.enc_embed);
    try stageNamedTensor(writer, "dec_embed.weight", .{}, &weights.dec_embed);
    try stageNamedTensor(writer, "lm_head.weight", .{}, &weights.lm_head);
    if (weights.start_latent) |*sl| {
        try stageNamedTensor(writer, "start_latent", .{}, sl);
    }
    if (weights.config.top_encoder_loops > 1) {
        const in_a = &(weights.top_enc_loop_in_alpha orelse return error.MissingTensor);
        const out_a = &(weights.top_enc_loop_out_alpha orelse return error.MissingTensor);
        try stageNamedTensor(writer, "top_enc_loop.in_alpha", .{}, in_a);
        try stageNamedTensor(writer, "top_enc_loop.out_alpha", .{}, out_a);
    }
    if (weights.config.mtp_num_heads > 0) {
        const projs = weights.mtp_head_projs orelse return error.MissingTensor;
        if (projs.len != weights.config.mtp_num_heads) return error.MissingTensor;
        for (projs, 0..) |*proj, head_i| {
            try stageNamedTensor(writer, "mtp.head.{d}.proj", .{head_i}, proj);
        }
    }
    if (weights.config.lightning_indexer_dim > 0) {
        const w_q = &(weights.indexer_w_q orelse return error.MissingTensor);
        const w_k = &(weights.indexer_w_k orelse return error.MissingTensor);
        const w_head = &(weights.indexer_w_head orelse return error.MissingTensor);
        try stageNamedTensor(writer, "indexer.w_q", .{}, w_q);
        try stageNamedTensor(writer, "indexer.w_k", .{}, w_k);
        try stageNamedTensor(writer, "indexer.w_head", .{}, w_head);
    }

    for (weights.levels, 0..) |*lvl_w, lvl| {
        const l1 = lvl + 1;
        switch (lvl_w.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                try stageNamedTensor(writer, "level.{d}.chunker.norm.weight", .{l1}, &cw.norm_weight);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
            .pos_linear => |*cw| {
                try stageNamedTensor(writer, "level.{d}.chunker.pos_emb", .{l1}, &cw.pos_emb);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
            .linear => |*cw| {
                try stageNamedTensor(writer, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
        }

        try stageStack(writer, l1, "encoder", &lvl_w.encoder);
        try stageNamedTensor(writer, "level.{d}.converter.weight", .{l1}, &lvl_w.converter.weight);
        try stageNamedTensor(writer, "level.{d}.converter.bias", .{l1}, &lvl_w.converter.bias);
        try stageStack(writer, l1, "decoder", &lvl_w.decoder);
    }
}

/// Serializes `photon.PhotonWeights` into a 64-byte aligned, SHA-256-protected RFRT v1 checkpoint buffer,
/// propagating `weights.is_synthetic_fixture` faithfully into checkpoint provenance.
pub fn saveWeightsToBytes(
    allocator: std.mem.Allocator,
    weights: *const photon.PhotonWeights,
    options: SaveOptions,
) Error![]align(model.PAYLOAD_ALIGNMENT) u8 {
    const meta = try configToMeta(&weights.config, options.max_seq_len);
    const provenance = try model.Provenance.init(
        weights.is_synthetic_fixture,
        options.provenance_seed,
        options.spec_version,
    );

    var writer = try model.CheckpointWriter.init(allocator, meta, provenance);
    defer writer.deinit();

    try populateWriter(&writer, weights);
    return writer.writeToOwnedBytes(allocator);
}

/// Serializes `photon.PhotonWeights` directly to an RFRT v1 checkpoint file.
pub fn saveWeightsToFile(
    allocator: std.mem.Allocator,
    weights: *const photon.PhotonWeights,
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
    options: SaveOptions,
) (Error || std.Io.Dir.WriteFileError)!void {
    const bytes = try saveWeightsToBytes(allocator, weights, options);
    defer allocator.free(bytes);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = bytes });
}

fn copyNamedTensor(
    reader: *const model.CheckpointReader,
    comptime fmt: []const u8,
    args: anytype,
    dst: *core.HostTensor,
) (model.ModelIoError || core.CoreError)!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;

    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    if (entry.dtype != dst.desc.dtype) return error.TensorDTypeMismatch;
    if (!entry.shape.eql(dst.desc.shape)) return error.TensorShapeMismatch;

    const src_bytes = try reader.tensorBytes(name);
    const dst_bytes = try dst.rawBytesMut();
    if (src_bytes.len != dst_bytes.len) return error.TensorByteSizeMismatch;
    @memcpy(dst_bytes, src_bytes);
}

fn loadStack(
    reader: *const model.CheckpointReader,
    l1: usize,
    comptime role: []const u8,
    stack: *photon.TransformerStackWeights,
) (model.ModelIoError || core.CoreError)!void {
    for (stack.layers, 0..) |*layer, i| {
        try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &layer.attn_norm);
        try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, &layer.w_q);
        try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, &layer.w_k);
        try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, &layer.w_v);
        try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, &layer.w_o);
        try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &layer.ffn_norm);
        if (layer.moe) |*moe| {
            try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.router.weight", .{ l1, i }, &moe.router);
            for (moe.experts, 0..) |*exp_w, e| {
                try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_gate", .{ l1, i, e }, &exp_w.w_gate);
                try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_up", .{ l1, i, e }, &exp_w.w_up);
                try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_down", .{ l1, i, e }, &exp_w.w_down);
            }
            for (moe.shared_experts, 0..) |*sh_w, s| {
                try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_gate", .{ l1, i, s }, &sh_w.w_gate);
                try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_up", .{ l1, i, s }, &sh_w.w_up);
                try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_down", .{ l1, i, s }, &sh_w.w_down);
            }
        } else {
            try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, &layer.w_gate);
            try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, &layer.w_up);
            try copyNamedTensor(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, &layer.w_down);
        }
    }
    try copyNamedTensor(reader, "level.{d}." ++ role ++ ".final_norm.weight", .{l1}, &stack.final_norm);
}

/// Loads `photon.PhotonWeights` from a validated `model.CheckpointReader` with zero layout transposition
/// and explicit synthetic-fixture provenance propagation.
pub fn loadWeightsFromReader(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
) Error!LoadedWeights {
    const meta = reader.meta();
    const cfg = try metaToConfig(meta);

    var weights = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer weights.deinit();

    const prov = reader.provenance();
    weights.is_synthetic_fixture = prov.is_synthetic_fixture;

    try copyNamedTensor(reader, "enc_embed.weight", .{}, &weights.enc_embed);
    try copyNamedTensor(reader, "dec_embed.weight", .{}, &weights.dec_embed);
    try copyNamedTensor(reader, "lm_head.weight", .{}, &weights.lm_head);
    if (weights.start_latent) |*sl| {
        try copyNamedTensor(reader, "start_latent", .{}, sl);
    }
    if (weights.top_enc_loop_in_alpha) |*in_a| {
        try copyNamedTensor(reader, "top_enc_loop.in_alpha", .{}, in_a);
    }
    if (weights.top_enc_loop_out_alpha) |*out_a| {
        try copyNamedTensor(reader, "top_enc_loop.out_alpha", .{}, out_a);
    }
    if (weights.mtp_head_projs) |projs| {
        for (projs, 0..) |*proj, head_i| {
            try copyNamedTensor(reader, "mtp.head.{d}.proj", .{head_i}, proj);
        }
    }
    if (weights.indexer_w_q) |*w_q| {
        try copyNamedTensor(reader, "indexer.w_q", .{}, w_q);
    }
    if (weights.indexer_w_k) |*w_k| {
        try copyNamedTensor(reader, "indexer.w_k", .{}, w_k);
    }
    if (weights.indexer_w_head) |*w_head| {
        try copyNamedTensor(reader, "indexer.w_head", .{}, w_head);
    }

    for (weights.levels, 0..) |*lvl_w, lvl| {
        const l1 = lvl + 1;
        switch (lvl_w.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                try copyNamedTensor(reader, "level.{d}.chunker.norm.weight", .{l1}, &cw.norm_weight);
                try copyNamedTensor(reader, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try copyNamedTensor(reader, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
            .pos_linear => |*cw| {
                try copyNamedTensor(reader, "level.{d}.chunker.pos_emb", .{l1}, &cw.pos_emb);
                try copyNamedTensor(reader, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try copyNamedTensor(reader, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
            .linear => |*cw| {
                try copyNamedTensor(reader, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try copyNamedTensor(reader, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
        }

        try loadStack(reader, l1, "encoder", &lvl_w.encoder);
        try copyNamedTensor(reader, "level.{d}.converter.weight", .{l1}, &lvl_w.converter.weight);
        try copyNamedTensor(reader, "level.{d}.converter.bias", .{l1}, &lvl_w.converter.bias);
        try loadStack(reader, l1, "decoder", &lvl_w.decoder);
    }

    const expected_lm_params = try meta.totalParameters();
    if (weights.totalParams() != expected_lm_params) {
        return error.ParameterCountMismatch;
    }

    return .{
        .weights = weights,
        .provenance = prov,
        .sha256 = reader.sha256(),
        .max_seq_len = meta.max_seq_len,
    };
}

/// Validates raw RFRT v1 bytes and materializes `LoadedWeights`.
pub fn loadWeightsFromBytes(allocator: std.mem.Allocator, bytes: []const u8) Error!LoadedWeights {
    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();
    return loadWeightsFromReader(allocator, &reader);
}

/// Loads and validates an RFRT v1 checkpoint file into `LoadedWeights`.
pub fn loadWeightsFromFile(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
) (Error || std.Io.Dir.ReadFileAllocError)!LoadedWeights {
    var reader = try model.CheckpointReader.openFile(allocator, dir, io, sub_path);
    defer reader.deinit();
    return loadWeightsFromReader(allocator, &reader);
}
