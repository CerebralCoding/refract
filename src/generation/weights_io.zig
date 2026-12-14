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

pub const Hint8Format = enum(u8) {
    b256 = 0,
    pc = 1,
};

pub const SaveOptions = struct {
    /// Deterministic provenance seed written into the RFRT header.
    provenance_seed: u64 = 0,
    /// Optional `max_seq_len` recorded in Section B (`0` = runtime-chosen).
    max_seq_len: u32 = 0,
    /// Specification version tag written into the RFRT header.
    spec_version: []const u8 = model.DEFAULT_SPEC_VERSION,
    /// When true, packs all `isHint8EligibleTensor` 2D linear projections (`K % 256 == 0`)
    /// into canonical on-disk HINT8 (`FLAG_HAS_HINT8_WEIGHTS`).
    quantize_hint8: bool = false,
    /// Selects `hint8_b256` (block scales) vs `hint8_pc` (per-channel scales) when `quantize_hint8 == true`.
    hint8_format: Hint8Format = .b256,
    /// Deterministic Hadamard sign seed for HINT8 export.
    hint8_seed: u32 = core.quant.HINT8_DEFAULT_SEED,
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
    var enc_layers: [photon.MAX_LEVELS]u32 = @splat(0);
    var dec_layers: [photon.MAX_LEVELS]u32 = @splat(0);
    var enc_nope: [photon.MAX_LEVELS]u64 = @splat(0);
    var dec_nope: [photon.MAX_LEVELS]u64 = @splat(0);
    var enc_gdn: [photon.MAX_LEVELS]u64 = @splat(0);
    var dec_gdn: [photon.MAX_LEVELS]u64 = @splat(0);

    for (0..cfg.num_levels) |lvl| {
        chunk_sizes[lvl] = try castU32(cfg.chunk_sizes[lvl]);
        prefix_lens[lvl] = try castU32(cfg.prefix_lens[lvl]);
        chunker_types[lvl] = toModelChunkerType(cfg.chunkerTypeAt(lvl));
        enc_layers[lvl] = try castU32(cfg.encLayersAt(lvl));
        dec_layers[lvl] = try castU32(cfg.decLayersAt(lvl));
        enc_nope[lvl] = cfg.enc_nope_mask[lvl];
        dec_nope[lvl] = cfg.dec_nope_mask[lvl];
        enc_gdn[lvl] = cfg.enc_gdn_mask[lvl];
        dec_gdn[lvl] = cfg.dec_gdn_mask[lvl];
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
        .n_layers = enc_layers[0],
        .enc_layers_per_level = enc_layers[0..cfg.num_levels],
        .dec_layers_per_level = dec_layers[0..cfg.num_levels],
        .enc_nope_masks = enc_nope[0..cfg.num_levels],
        .dec_nope_masks = dec_nope[0..cfg.num_levels],
        .use_stride_rope = cfg.use_stride_rope,
        .chunk_sizes = chunk_sizes[0..cfg.num_levels],
        .prefix_lens = prefix_lens[0..cfg.num_levels],
        .chunker_types = chunker_types[0..cfg.num_levels],
        .max_seq_len = max_seq_len,
        .rope_theta = cfg.rope_theta,
        .norm_eps = cfg.norm_eps,
        .start_latent_mode = toModelStartLatentMode(cfg.start_latent_mode),
        .dtype = .f32,
        .local_swa_window = cfg.local_swa_window,
        .sparse_recall_top_k = cfg.sparse_recall_top_k,
        .lightning_indexer_dim = cfg.lightning_indexer_dim,
        .lightning_indexer_heads = cfg.lightning_indexer_heads,
        .has_qkv_bias = cfg.has_qkv_bias,
        .has_qk_norm = cfg.has_qk_norm,
        .has_attn_output_gate = cfg.has_attn_output_gate,
        .partial_rotary_factor = cfg.partial_rotary_factor,
        .has_gdn_layers = cfg.has_gdn_layers,
        .linear_num_key_heads = try castU32(cfg.linear_num_key_heads),
        .linear_num_value_heads = try castU32(cfg.linear_num_value_heads),
        .linear_key_head_dim = try castU32(cfg.linear_key_head_dim),
        .linear_value_head_dim = try castU32(cfg.linear_value_head_dim),
        .linear_conv_kernel_dim = try castU32(cfg.linear_conv_kernel_dim),
        .enc_gdn_masks = enc_gdn[0..cfg.num_levels],
        .dec_gdn_masks = dec_gdn[0..cfg.num_levels],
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

    var chunk_sizes: [photon.MAX_LEVELS]usize = @splat(0);
    var prefix_lens: [photon.MAX_LEVELS]usize = @splat(0);
    var enc_layers: [photon.MAX_LEVELS]usize = @splat(0);
    var dec_layers: [photon.MAX_LEVELS]usize = @splat(0);
    var enc_nope: [photon.MAX_LEVELS]u64 = @splat(0);
    var dec_nope: [photon.MAX_LEVELS]u64 = @splat(0);
    var enc_gdn: [photon.MAX_LEVELS]u64 = @splat(0);
    var dec_gdn: [photon.MAX_LEVELS]u64 = @splat(0);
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
            lm.head_dim != l0.head_dim)
        {
            return error.IncompatibleHierarchyConfig;
        }
        if (lvl >= 1 and toPhotonChunkerType(lm.chunker_type) != higher_chunker_type) {
            return error.IncompatibleHierarchyConfig;
        }
        chunk_sizes[lvl] = lm.chunk_size;
        prefix_lens[lvl] = lm.prefix_len;
        enc_layers[lvl] = lm.enc_layers;
        dec_layers[lvl] = lm.dec_layers;
        enc_nope[lvl] = lm.enc_nope_mask;
        dec_nope[lvl] = lm.dec_nope_mask;
        enc_gdn[lvl] = lm.enc_gdn_mask;
        dec_gdn[lvl] = lm.dec_gdn_mask;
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
            .n_layers = l0.dec_layers,
            .enc_layers = enc_layers[0..num_levels],
            .dec_layers = dec_layers[0..num_levels],
            .enc_nope_mask = enc_nope[0..num_levels],
            .dec_nope_mask = dec_nope[0..num_levels],
            .use_stride_rope = meta.use_stride_rope,
            .rope_theta = meta.rope_theta,
            .norm_eps = meta.norm_eps,
            .level1_chunker_type = toPhotonChunkerType(l0.chunker_type),
            .chunker_type = higher_chunker_type,
            .start_latent_mode = toPhotonStartLatentMode(meta.start_latent_mode),
            .local_swa_window = meta.local_swa_window,
            .sparse_recall_top_k = meta.sparse_recall_top_k,
            .lightning_indexer_dim = meta.lightning_indexer_dim,
            .lightning_indexer_heads = meta.lightning_indexer_heads,
            .has_qkv_bias = meta.has_qkv_bias,
            .has_qk_norm = meta.has_qk_norm,
            .has_attn_output_gate = meta.has_attn_output_gate,
            .partial_rotary_factor = meta.partial_rotary_factor,
            .has_gdn_layers = meta.has_gdn_layers,
            .enc_gdn_mask = enc_gdn[0..num_levels],
            .dec_gdn_mask = dec_gdn[0..num_levels],
            .linear_num_key_heads = meta.linear_num_key_heads,
            .linear_num_value_heads = meta.linear_num_value_heads,
            .linear_key_head_dim = meta.linear_key_head_dim,
            .linear_value_head_dim = meta.linear_value_head_dim,
            .linear_conv_kernel_dim = meta.linear_conv_kernel_dim,
        },
    );
}

fn stageNamedTensor(
    writer: *model.CheckpointWriter,
    comptime fmt: []const u8,
    args: anytype,
    tensor: *const core.HostTensor,
    hint8_allocator: ?std.mem.Allocator,
    hint8_owned: ?*std.ArrayList([]u8),
    hint8_format: Hint8Format,
    hint8_seed: u32,
) (model.ModelIoError || core.CoreError || std.mem.Allocator.Error)!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const tmp_name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;
    // Resolve canonical persistent name slice owned by `writer.manifest` so staged metadata never dangles.
    const idx = writer.expected_index.get(tmp_name) orelse return error.UnexpectedTensor;
    const canonical_name = writer.manifest.tensors[idx].name();

    if (hint8_allocator) |alloc| {
        if (tensor.desc.dtype == .f32 and model.schema.isHint8EligibleTensor(canonical_name, tensor.desc.shape)) {
            const dims = tensor.desc.shape.slice();
            const rows = dims[0];
            const cols = dims[1];
            const src_f32 = try tensor.asSliceConst(f32);
            const packed_bytes = switch (hint8_format) {
                .b256 => try core.quant.packHint8B256Cpu(alloc, src_f32, rows, cols, hint8_seed),
                .pc => try core.quant.packHint8PcCpu(alloc, src_f32, rows, cols, hint8_seed),
            };
            errdefer alloc.free(packed_bytes);
            try hint8_owned.?.append(alloc, packed_bytes);
            const td = switch (hint8_format) {
                .b256 => try model.TensorData.fromHint8Bytes(canonical_name, rows, cols, packed_bytes),
                .pc => try model.TensorData.fromHint8PcBytes(canonical_name, rows, cols, packed_bytes),
            };
            try writer.addTensor(td);
            return;
        }
    }
    try writer.addHostTensor(canonical_name, tensor);
}

fn stageStack(
    writer: *model.CheckpointWriter,
    l1: usize,
    comptime role: []const u8,
    stack: *const photon.TransformerStackWeights,
    hint8_allocator: ?std.mem.Allocator,
    hint8_owned: ?*std.ArrayList([]u8),
    hint8_format: Hint8Format,
    hint8_seed: u32,
) (model.ModelIoError || core.CoreError || std.mem.Allocator.Error)!void {
    for (stack.layers, 0..) |*layer, i| {
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &layer.attn_norm, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        if (layer.layer_kind == .linear_attention) {
            const gdn = &layer.gdn.?;
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_qkv", .{ l1, i }, &gdn.in_proj_qkv, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_z", .{ l1, i }, &gdn.in_proj_z, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_b", .{ l1, i }, &gdn.in_proj_b, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_a", .{ l1, i }, &gdn.in_proj_a, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.conv1d.weight", .{ l1, i }, &gdn.conv1d_weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.a_log", .{ l1, i }, &gdn.a_log, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.dt_bias", .{ l1, i }, &gdn.dt_bias, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.norm.weight", .{ l1, i }, &gdn.norm_weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.gdn.out_proj", .{ l1, i }, &gdn.out_proj, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        } else {
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, &layer.w_q, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, &layer.w_k, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, &layer.w_v, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, &layer.w_o, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            if (layer.q_bias) |*t| try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.q_bias", .{ l1, i }, t, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            if (layer.k_bias) |*t| try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.k_bias", .{ l1, i }, t, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            if (layer.v_bias) |*t| try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.v_bias", .{ l1, i }, t, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            if (layer.q_norm) |*t| try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.q_norm", .{ l1, i }, t, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            if (layer.k_norm) |*t| try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.attn.k_norm", .{ l1, i }, t, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        }
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &layer.ffn_norm, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, &layer.w_gate, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, &layer.w_up, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        try stageNamedTensor(writer, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, &layer.w_down, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    }
    try stageNamedTensor(writer, "level.{d}." ++ role ++ ".final_norm.weight", .{l1}, &stack.final_norm, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
}

fn populateWriterInternal(
    writer: *model.CheckpointWriter,
    weights: *const photon.PhotonWeights,
    hint8_allocator: ?std.mem.Allocator,
    hint8_owned: ?*std.ArrayList([]u8),
    hint8_format: Hint8Format,
    hint8_seed: u32,
) Error!void {
    try weights.config.validate();

    try stageNamedTensor(writer, "enc_embed.weight", .{}, &weights.enc_embed, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    try stageNamedTensor(writer, "dec_embed.weight", .{}, &weights.dec_embed, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    try stageNamedTensor(writer, "lm_head.weight", .{}, &weights.lm_head, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    if (weights.start_latent) |*sl| {
        try stageNamedTensor(writer, "start_latent", .{}, sl, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    }
    try stageNamedTensor(writer, "indexer.w_q", .{}, &weights.indexer_w_q, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    try stageNamedTensor(writer, "indexer.w_k", .{}, &weights.indexer_w_k, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    try stageNamedTensor(writer, "indexer.w_head", .{}, &weights.indexer_w_head, hint8_allocator, hint8_owned, hint8_format, hint8_seed);

    for (weights.levels, 0..) |*lvl_w, lvl| {
        const l1 = lvl + 1;
        switch (lvl_w.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                try stageNamedTensor(writer, "level.{d}.chunker.norm.weight", .{l1}, &cw.norm_weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            },
            .pos_linear => |*cw| {
                try stageNamedTensor(writer, "level.{d}.chunker.pos_emb", .{l1}, &cw.pos_emb, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            },
            .linear => |*cw| {
                try stageNamedTensor(writer, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
                try stageNamedTensor(writer, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
            },
        }

        try stageStack(writer, l1, "encoder", &lvl_w.encoder, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        try stageNamedTensor(writer, "level.{d}.converter.weight", .{l1}, &lvl_w.converter.weight, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        try stageNamedTensor(writer, "level.{d}.converter.bias", .{l1}, &lvl_w.converter.bias, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
        try stageStack(writer, l1, "decoder", &lvl_w.decoder, hint8_allocator, hint8_owned, hint8_format, hint8_seed);
    }
}

/// Stages all tensors from `weights` into `writer` with zero layout transposition.
/// Every tensor shape, dtype, and canonical name is strictly verified by `CheckpointWriter`.
pub fn populateWriter(writer: *model.CheckpointWriter, weights: *const photon.PhotonWeights) Error!void {
    try populateWriterInternal(writer, weights, null, null, .b256, core.quant.HINT8_DEFAULT_SEED);
}

/// Serializes `photon.PhotonWeights` into a 64-byte aligned, SHA-256-protected RFRT checkpoint buffer,
/// propagating `weights.is_synthetic_fixture` faithfully into checkpoint provenance.
/// When `options.quantize_hint8` is true, eligible 2D linear projections (`K % 256 == 0`) are packed as
/// `hint8_b256` or `hint8_pc` according to `options.hint8_format`.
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

    var hint8_owned: std.ArrayList([]u8) = .empty;
    defer {
        for (hint8_owned.items) |buf| allocator.free(buf);
        hint8_owned.deinit(allocator);
    }

    if (options.quantize_hint8) {
        try populateWriterInternal(&writer, weights, allocator, &hint8_owned, options.hint8_format, options.hint8_seed);
    } else {
        try populateWriterInternal(&writer, weights, null, null, options.hint8_format, options.hint8_seed);
    }
    return writer.writeToOwnedBytes(allocator);
}

/// Serializes `photon.PhotonWeights` directly to an RFRT checkpoint file.
pub fn saveWeightsToFile(
    allocator: std.mem.Allocator,
    weights: *const photon.PhotonWeights,
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
    options: SaveOptions,
) (Error || model.WriteFileChunkedError)!void {
    const bytes = try saveWeightsToBytes(allocator, weights, options);
    defer allocator.free(bytes);
    try model.writeFileChunked(dir, io, sub_path, bytes);
}

fn copyNamedTensor(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    comptime fmt: []const u8,
    args: anytype,
    dst: *core.HostTensor,
) (model.ModelIoError || core.CoreError || std.mem.Allocator.Error)!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;

    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    if (!entry.shape.eql(dst.desc.shape)) return error.TensorShapeMismatch;

    const src_bytes = try reader.tensorBytes(name);
    if (entry.dtype == dst.desc.dtype) {
        const dst_bytes = try dst.rawBytesMut();
        if (src_bytes.len != dst_bytes.len) return error.TensorByteSizeMismatch;
        @memcpy(dst_bytes, src_bytes);
        return;
    }

    if (dst.desc.dtype == .f32 and (entry.dtype == .hint8_pc or entry.dtype == .hint8_b256)) {
        const dims = entry.shape.slice();
        if (dims.len != 2) return error.TensorShapeMismatch;
        const rows = dims[0];
        const cols = dims[1];
        const deq = switch (entry.dtype) {
            .hint8_pc => try core.quant.dequantHint8PcCpu(allocator, src_bytes, rows, cols, core.quant.HINT8_DEFAULT_SEED),
            .hint8_b256 => try core.quant.dequantHint8B256Cpu(allocator, src_bytes, rows, cols, core.quant.HINT8_DEFAULT_SEED),
            else => unreachable,
        };
        defer allocator.free(deq);
        const dst_f32 = try dst.asSliceMut(f32);
        if (dst_f32.len != deq.len) return error.TensorByteSizeMismatch;
        @memcpy(dst_f32, deq);
        return;
    }

    return error.TensorDTypeMismatch;
}

fn loadStack(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    l1: usize,
    comptime role: []const u8,
    stack: *photon.TransformerStackWeights,
) (model.ModelIoError || core.CoreError || std.mem.Allocator.Error)!void {
    for (stack.layers, 0..) |*layer, i| {
        try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &layer.attn_norm);
        if (layer.layer_kind == .linear_attention) {
            const gdn = &layer.gdn.?;
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_qkv", .{ l1, i }, &gdn.in_proj_qkv);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_z", .{ l1, i }, &gdn.in_proj_z);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_b", .{ l1, i }, &gdn.in_proj_b);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_a", .{ l1, i }, &gdn.in_proj_a);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.conv1d.weight", .{ l1, i }, &gdn.conv1d_weight);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.a_log", .{ l1, i }, &gdn.a_log);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.dt_bias", .{ l1, i }, &gdn.dt_bias);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.norm.weight", .{ l1, i }, &gdn.norm_weight);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.out_proj", .{ l1, i }, &gdn.out_proj);
        } else {
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, &layer.w_q);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, &layer.w_k);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, &layer.w_v);
            try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, &layer.w_o);
            if (layer.q_bias) |*t| try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.q_bias", .{ l1, i }, t);
            if (layer.k_bias) |*t| try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.k_bias", .{ l1, i }, t);
            if (layer.v_bias) |*t| try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.v_bias", .{ l1, i }, t);
            if (layer.q_norm) |*t| try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.q_norm", .{ l1, i }, t);
            if (layer.k_norm) |*t| try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.k_norm", .{ l1, i }, t);
        }
        try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &layer.ffn_norm);
        try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, &layer.w_gate);
        try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, &layer.w_up);
        try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, &layer.w_down);
    }
    try copyNamedTensor(allocator, reader, "level.{d}." ++ role ++ ".final_norm.weight", .{l1}, &stack.final_norm);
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

    try copyNamedTensor(allocator, reader, "enc_embed.weight", .{}, &weights.enc_embed);
    try copyNamedTensor(allocator, reader, "dec_embed.weight", .{}, &weights.dec_embed);
    try copyNamedTensor(allocator, reader, "lm_head.weight", .{}, &weights.lm_head);
    if (weights.start_latent) |*sl| {
        try copyNamedTensor(allocator, reader, "start_latent", .{}, sl);
    }
    try copyNamedTensor(allocator, reader, "indexer.w_q", .{}, &weights.indexer_w_q);
    try copyNamedTensor(allocator, reader, "indexer.w_k", .{}, &weights.indexer_w_k);
    try copyNamedTensor(allocator, reader, "indexer.w_head", .{}, &weights.indexer_w_head);

    for (weights.levels, 0..) |*lvl_w, lvl| {
        const l1 = lvl + 1;
        switch (lvl_w.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.norm.weight", .{l1}, &cw.norm_weight);
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
            .pos_linear => |*cw| {
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.pos_emb", .{l1}, &cw.pos_emb);
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
            .linear => |*cw| {
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.proj.weight", .{l1}, &cw.proj_weight);
                try copyNamedTensor(allocator, reader, "level.{d}.chunker.proj.bias", .{l1}, &cw.proj_bias);
            },
        }

        try loadStack(allocator, reader, l1, "encoder", &lvl_w.encoder);
        try copyNamedTensor(allocator, reader, "level.{d}.converter.weight", .{l1}, &lvl_w.converter.weight);
        try copyNamedTensor(allocator, reader, "level.{d}.converter.bias", .{l1}, &lvl_w.converter.bias);
        try loadStack(allocator, reader, l1, "decoder", &lvl_w.decoder);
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

/// Validates raw RFRT bytes and materializes `LoadedWeights`.
pub fn loadWeightsFromBytes(allocator: std.mem.Allocator, bytes: []const u8) Error!LoadedWeights {
    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();
    return loadWeightsFromReader(allocator, &reader);
}

/// Loads and validates an RFRT checkpoint file into `LoadedWeights`.
pub fn loadWeightsFromFile(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
) (Error || model.ReadFileChunkedError)!LoadedWeights {
    var reader = try model.CheckpointReader.openFile(allocator, dir, io, sub_path);
    defer reader.deinit();
    return loadWeightsFromReader(allocator, &reader);
}
