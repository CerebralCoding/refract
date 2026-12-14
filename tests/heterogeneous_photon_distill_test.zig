const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const metal = refract.metal;
const photon = refract.photon;
const generation = refract.generation;
const conversion = refract.conversion;
const qwen38 = refract.qwen38;

const MetalDistillEngine = conversion.metal_distill.MetalDistillEngine;
const MetalDiffAdamW = conversion.metal_distill.MetalDiffAdamW;
const StreamingBackboneSpec = conversion.metal_distill.StreamingBackboneSpec;
const StreamingLevelAdapters = conversion.metal_distill.StreamingLevelAdapters;
const StreamingAdapterWeights = conversion.metal_distill.StreamingAdapterWeights;
const TrainableMask = conversion.TrainableMask;
const DistillLossConfig = conversion.DistillLossConfig;
const lora = conversion.lora;

fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn fillTensorDeterministic(rng: std.Random, t: *core.HostTensor, scale: f32) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    for (slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

fn fillNormDeterministic(rng: std.Random, t: *core.HostTensor) void {
    const slice = t.asSliceMut(f32) catch unreachable;
    for (slice) |*v| v.* = 1.0 + (rng.float(f32) * 2.0 - 1.0) * 0.12;
}

fn tinyHeteroL2Config() photon.PhotonConfig {
    const mask4 = photon.PhotonConfig.periodicGdnMask(4, 4); // [GDN, GDN, GDN, Full]
    return photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 4,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.5, // rotary_dim = 4 < head_dim = 8
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 4,
        .linear_value_head_dim = 4,
        .linear_conv_kernel_dim = 4,
    }) catch unreachable;
}

fn initDeterministicHeteroWeights(
    allocator: std.mem.Allocator,
    cfg: photon.PhotonConfig,
    seed: u64,
) !photon.PhotonWeights {
    var w = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    fillTensorDeterministic(rng, &w.enc_embed, 0.18);
    fillTensorDeterministic(rng, &w.dec_embed, 0.18);
    fillTensorDeterministic(rng, &w.lm_head, 0.12);
    if (w.start_latent) |*sl| fillTensorDeterministic(rng, sl, 0.12);
    fillTensorDeterministic(rng, &w.indexer_w_q, 0.15);
    fillTensorDeterministic(rng, &w.indexer_w_k, 0.15);
    fillTensorDeterministic(rng, &w.indexer_w_head, 0.25);

    const fillStack = struct {
        fn run(r: std.Random, stack: *photon.TransformerStackWeights) void {
            fillNormDeterministic(r, &stack.final_norm);
            for (stack.layers) |*layer| {
                fillNormDeterministic(r, &layer.attn_norm);
                fillNormDeterministic(r, &layer.ffn_norm);
                fillTensorDeterministic(r, &layer.w_gate, 0.15);
                fillTensorDeterministic(r, &layer.w_up, 0.15);
                fillTensorDeterministic(r, &layer.w_down, 0.15);
                if (layer.layer_kind == .linear_attention) {
                    const gdn = &layer.gdn.?;
                    fillTensorDeterministic(r, &gdn.in_proj_qkv, 0.15);
                    fillTensorDeterministic(r, &gdn.in_proj_z, 0.15);
                    fillTensorDeterministic(r, &gdn.in_proj_b, 0.15);
                    fillTensorDeterministic(r, &gdn.in_proj_a, 0.15);
                    fillTensorDeterministic(r, &gdn.conv1d_weight, 0.2);
                    const alog = gdn.a_log.asSliceMut(f32) catch unreachable;
                    for (alog) |*v| v.* = -1.0 + r.float(f32) * 0.6;
                    fillTensorDeterministic(r, &gdn.dt_bias, 0.3);
                    fillNormDeterministic(r, &gdn.norm_weight);
                    fillTensorDeterministic(r, &gdn.out_proj, 0.15);
                } else {
                    fillTensorDeterministic(r, &layer.w_q, 0.15);
                    fillTensorDeterministic(r, &layer.w_k, 0.15);
                    fillTensorDeterministic(r, &layer.w_v, 0.15);
                    fillTensorDeterministic(r, &layer.w_o, 0.15);
                    if (layer.q_bias) |*b| fillTensorDeterministic(r, b, 0.05);
                    if (layer.k_bias) |*b| fillTensorDeterministic(r, b, 0.05);
                    if (layer.v_bias) |*b| fillTensorDeterministic(r, b, 0.05);
                    if (layer.q_norm) |*qn| fillNormDeterministic(r, qn);
                    if (layer.k_norm) |*kn| fillNormDeterministic(r, kn);
                }
            }
        }
    };

    for (w.levels) |*lvl| {
        switch (lvl.chunker) {
            .concat => {},
            .rmsnorm_linear => |*c| {
                fillNormDeterministic(rng, &c.norm_weight);
                fillTensorDeterministic(rng, &c.proj_weight, 0.15);
                fillTensorDeterministic(rng, &c.proj_bias, 0.04);
            },
            .pos_linear => |*c| {
                fillTensorDeterministic(rng, &c.pos_emb, 0.1);
                fillTensorDeterministic(rng, &c.proj_weight, 0.15);
                fillTensorDeterministic(rng, &c.proj_bias, 0.04);
            },
            .linear => |*c| {
                fillTensorDeterministic(rng, &c.proj_weight, 0.15);
                fillTensorDeterministic(rng, &c.proj_bias, 0.04);
            },
        }
        fillStack.run(rng, &lvl.encoder);
        fillTensorDeterministic(rng, &lvl.converter.weight, 0.15);
        fillTensorDeterministic(rng, &lvl.converter.bias, 0.04);
        fillStack.run(rng, &lvl.decoder);
    }

    return w;
}

fn maxWeightDiffHetero(a: *const photon.PhotonWeights, b: *const photon.PhotonWeights) !f32 {
    var max_d: f32 = 0.0;
    const cmp = struct {
        fn sliceDiff(xs: []const f32, ys: []const f32) f32 {
            var m: f32 = 0.0;
            for (xs, ys) |x, y| {
                const d = @abs(x - y);
                if (d > m) m = d;
            }
            return m;
        }
        fn tensorDiff(ta: *const core.HostTensor, tb: *const core.HostTensor) !f32 {
            return sliceDiff(try ta.asSliceConst(f32), try tb.asSliceConst(f32));
        }
        fn stackDiff(sa: *const photon.TransformerStackWeights, sb: *const photon.TransformerStackWeights) !f32 {
            var m: f32 = try tensorDiff(&sa.final_norm, &sb.final_norm);
            for (sa.layers, sb.layers) |*la, *lb| {
                m = @max(m, try tensorDiff(&la.attn_norm, &lb.attn_norm));
                if (la.layer_kind == .linear_attention) {
                    const ga = &la.gdn.?;
                    const gb = &lb.gdn.?;
                    m = @max(m, try tensorDiff(&ga.in_proj_qkv, &gb.in_proj_qkv));
                    m = @max(m, try tensorDiff(&ga.in_proj_z, &gb.in_proj_z));
                    m = @max(m, try tensorDiff(&ga.in_proj_b, &gb.in_proj_b));
                    m = @max(m, try tensorDiff(&ga.in_proj_a, &gb.in_proj_a));
                    m = @max(m, try tensorDiff(&ga.conv1d_weight, &gb.conv1d_weight));
                    m = @max(m, try tensorDiff(&ga.a_log, &gb.a_log));
                    m = @max(m, try tensorDiff(&ga.dt_bias, &gb.dt_bias));
                    m = @max(m, try tensorDiff(&ga.norm_weight, &gb.norm_weight));
                    m = @max(m, try tensorDiff(&ga.out_proj, &gb.out_proj));
                } else {
                    m = @max(m, try tensorDiff(&la.w_q, &lb.w_q));
                    m = @max(m, try tensorDiff(&la.w_k, &lb.w_k));
                    m = @max(m, try tensorDiff(&la.w_v, &lb.w_v));
                    m = @max(m, try tensorDiff(&la.w_o, &lb.w_o));
                    if (la.q_norm) |*qn| m = @max(m, try tensorDiff(qn, &lb.q_norm.?));
                    if (la.k_norm) |*kn| m = @max(m, try tensorDiff(kn, &lb.k_norm.?));
                }
                m = @max(m, try tensorDiff(&la.ffn_norm, &lb.ffn_norm));
                m = @max(m, try tensorDiff(&la.w_gate, &lb.w_gate));
                m = @max(m, try tensorDiff(&la.w_up, &lb.w_up));
                m = @max(m, try tensorDiff(&la.w_down, &lb.w_down));
            }
            return m;
        }
    };

    max_d = @max(max_d, try cmp.tensorDiff(&a.enc_embed, &b.enc_embed));
    max_d = @max(max_d, try cmp.tensorDiff(&a.dec_embed, &b.dec_embed));
    max_d = @max(max_d, try cmp.tensorDiff(&a.lm_head, &b.lm_head));
    if (a.start_latent) |*sla| max_d = @max(max_d, try cmp.tensorDiff(sla, &b.start_latent.?));
    max_d = @max(max_d, try cmp.tensorDiff(&a.indexer_w_q, &b.indexer_w_q));
    max_d = @max(max_d, try cmp.tensorDiff(&a.indexer_w_k, &b.indexer_w_k));
    max_d = @max(max_d, try cmp.tensorDiff(&a.indexer_w_head, &b.indexer_w_head));
    for (a.levels, b.levels) |*la, *lb| {
        switch (la.chunker) {
            .concat => {},
            .rmsnorm_linear => |*ca| {
                const cb = &lb.chunker.rmsnorm_linear;
                max_d = @max(max_d, try cmp.tensorDiff(&ca.norm_weight, &cb.norm_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_weight, &cb.proj_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_bias, &cb.proj_bias));
            },
            .pos_linear => |*ca| {
                const cb = &lb.chunker.pos_linear;
                max_d = @max(max_d, try cmp.tensorDiff(&ca.pos_emb, &cb.pos_emb));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_weight, &cb.proj_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_bias, &cb.proj_bias));
            },
            .linear => |*ca| {
                const cb = &lb.chunker.linear;
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_weight, &cb.proj_weight));
                max_d = @max(max_d, try cmp.tensorDiff(&ca.proj_bias, &cb.proj_bias));
            },
        }
        max_d = @max(max_d, try cmp.stackDiff(&la.encoder, &lb.encoder));
        max_d = @max(max_d, try cmp.tensorDiff(&la.converter.weight, &lb.converter.weight));
        max_d = @max(max_d, try cmp.tensorDiff(&la.converter.bias, &lb.converter.bias));
        max_d = @max(max_d, try cmp.stackDiff(&la.decoder, &lb.decoder));
    }
    return max_d;
}

/// Minimal synthetic BF16 safetensors file writer for streaming upload & Qwen3.8 cache tests.
const SyntheticStTensor = struct {
    name: []const u8,
    shape: []const usize,
    bf16_data: []const u16,
};

fn writeSyntheticBf16SafetensorsFile(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    tensors: []const SyntheticStTensor,
) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');

    var data_offset: usize = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(allocator, ',');
        const byte_len = t.bf16_data.len * @sizeOf(u16);
        try hdr.print(allocator, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{t.name});
        for (t.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(allocator, ',');
            try hdr.print(allocator, "{d}", .{d});
        }
        try hdr.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ data_offset, data_offset + byte_len });
        data_offset += byte_len;
    }
    try hdr.append(allocator, '}');
    while ((hdr.items.len % 8) != 0) try hdr.append(allocator, ' ');

    var file = try Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);

    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
    var off: u64 = 0;
    try file.writePositionalAll(io, &len_buf, off);
    off += 8;
    try file.writePositionalAll(io, hdr.items, off);
    off += @intCast(hdr.items.len);

    for (tensors) |t| {
        const bytes = std.mem.sliceAsBytes(t.bf16_data);
        try file.writePositionalAll(io, bytes, off);
        off += @intCast(bytes.len);
    }
}

fn allocBf16Rand(allocator: std.mem.Allocator, rng: std.Random, n: usize, scale: f32) ![]u16 {
    const out = try allocator.alloc(u16, n);
    for (out) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
    return out;
}

fn allocBf16Range(allocator: std.mem.Allocator, rng: std.Random, n: usize, lo: f32, hi: f32) ![]u16 {
    const out = try allocator.alloc(u16, n);
    for (out) |*v| v.* = f32ToBf16(lo + rng.float(f32) * (hi - lo));
    return out;
}

fn writeSyntheticQwen38Bf16Dir(
    allocator: std.mem.Allocator,
    io: Io,
    dir_path: []const u8,
    d_model: usize,
    d_ff: usize,
    vocab_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    ck: usize,
    num_layers: usize,
    partial_rotary_factor: f32,
    seed: u64,
) !void {
    try Io.Dir.cwd().createDirPath(io, dir_path);

    // Build nested text_config JSON matching Qwen3.5 / Qwen3.8 HuggingFace layout
    var cfg_json: std.ArrayList(u8) = .empty;
    defer cfg_json.deinit(allocator);
    const half_rot: usize = @intFromFloat(@round(@as(f32, @floatFromInt(head_dim)) * partial_rotary_factor / 2.0));
    const sec0 = half_rot / 3;
    const sec1 = half_rot / 3;
    const sec2 = half_rot - sec0 - sec1;

    try cfg_json.print(allocator,
        \\{{
        \\  "model_type": "qwen3_5",
        \\  "text_config": {{
        \\    "model_type": "qwen3_5_text",
        \\    "vocab_size": {d},
        \\    "hidden_size": {d},
        \\    "intermediate_size": {d},
        \\    "num_hidden_layers": {d},
        \\    "num_attention_heads": {d},
        \\    "num_key_value_heads": {d},
        \\    "head_dim": {d},
        \\    "rms_norm_eps": 1e-6,
        \\    "tie_word_embeddings": false,
        \\    "attn_output_gate": true,
        \\    "linear_num_key_heads": {d},
        \\    "linear_num_value_heads": {d},
        \\    "linear_key_head_dim": {d},
        \\    "linear_value_head_dim": {d},
        \\    "linear_conv_kernel_dim": {d},
        \\    "rope_parameters": {{
        \\      "rope_theta": 10000000.0,
        \\      "partial_rotary_factor": {d:.4},
        \\      "mrope_section": [{d}, {d}, {d}],
        \\      "mrope_interleaved": true
        \\    }},
        \\    "layer_types": [
    , .{
        vocab_size, d_model, d_ff, num_layers, n_heads, n_kv_heads, head_dim,
        hk, hv, dk, dv, ck, partial_rotary_factor, sec0, sec1, sec2,
    });
    for (0..num_layers) |li| {
        if (li > 0) try cfg_json.appendSlice(allocator, ", ");
        if ((li + 1) % 4 == 0) {
            try cfg_json.appendSlice(allocator, "\"full_attention\"");
        } else {
            try cfg_json.appendSlice(allocator, "\"linear_attention\"");
        }
    }
    try cfg_json.appendSlice(allocator, "]\n  }\n}\n");

    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(cfg_path);
    {
        var f = try Io.Dir.cwd().createFile(io, cfg_path, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, cfg_json.items, 0);
    }

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }
    var owned_shapes: std.ArrayList([]usize) = .empty;
    defer {
        for (owned_shapes.items) |s| allocator.free(s);
        owned_shapes.deinit(allocator);
    }
    var owned_data: std.ArrayList([]u16) = .empty;
    defer {
        for (owned_data.items) |d| allocator.free(d);
        owned_data.deinit(allocator);
    }
    var entries: std.ArrayList(SyntheticStTensor) = .empty;
    defer entries.deinit(allocator);

    const addTensor = struct {
        fn push(
            alloc: std.mem.Allocator,
            names: *std.ArrayList([]u8),
            shapes: *std.ArrayList([]usize),
            datas: *std.ArrayList([]u16),
            ents: *std.ArrayList(SyntheticStTensor),
            name: []const u8,
            dims: []const usize,
            vals: []u16,
        ) !void {
            const n_dup = try alloc.dupe(u8, name);
            errdefer alloc.free(n_dup);
            const s_dup = try alloc.dupe(usize, dims);
            errdefer alloc.free(s_dup);
            try names.append(alloc, n_dup);
            try shapes.append(alloc, s_dup);
            try datas.append(alloc, vals);
            try ents.append(alloc, .{ .name = n_dup, .shape = s_dup, .bf16_data = vals });
        }
    }.push;

    const prefix = "model.language_model.";
    const q_dim = n_heads * head_dim;
    const q_proj_out = 2 * q_dim;
    const kv_dim = n_kv_heads * head_dim;
    const conv_dim = 2 * hk * dk + hv * dv;
    const val_dim = hv * dv;

    var kbuf: [256]u8 = undefined;
    try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}embed_tokens.weight", .{prefix}) catch unreachable, &.{ vocab_size, d_model }, try allocBf16Rand(allocator, rng, vocab_size * d_model, 0.16));
    // HF stores zero-centered norm weight w_raw (runtime folds 1.0 + w_raw)!
    try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}norm.weight", .{prefix}) catch unreachable, &.{d_model}, try allocBf16Rand(allocator, rng, d_model, 0.1));
    try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, "lm_head.weight", &.{ vocab_size, d_model }, try allocBf16Rand(allocator, rng, vocab_size * d_model, 0.12));

    for (0..num_layers) |li| {
        const is_full = ((li + 1) % 4 == 0);
        try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }) catch unreachable, &.{d_model}, try allocBf16Rand(allocator, rng, d_model, 0.1));
        try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }) catch unreachable, &.{d_model}, try allocBf16Rand(allocator, rng, d_model, 0.1));
        try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }) catch unreachable, &.{ d_ff, d_model }, try allocBf16Rand(allocator, rng, d_ff * d_model, 0.08));
        try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }) catch unreachable, &.{ d_ff, d_model }, try allocBf16Rand(allocator, rng, d_ff * d_model, 0.08));
        try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }) catch unreachable, &.{ d_model, d_ff }, try allocBf16Rand(allocator, rng, d_model * d_ff, 0.08));

        if (!is_full) {
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, li }) catch unreachable, &.{ conv_dim, d_model }, try allocBf16Rand(allocator, rng, conv_dim * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, li }) catch unreachable, &.{ val_dim, d_model }, try allocBf16Rand(allocator, rng, val_dim * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, li }) catch unreachable, &.{ hv, d_model }, try allocBf16Rand(allocator, rng, hv * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, li }) catch unreachable, &.{ hv, d_model }, try allocBf16Rand(allocator, rng, hv * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, li }) catch unreachable, &.{ d_model, val_dim }, try allocBf16Rand(allocator, rng, d_model * val_dim, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, li }) catch unreachable, &.{ conv_dim, 1, ck }, try allocBf16Rand(allocator, rng, conv_dim * ck, 0.18));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.A_log", .{ prefix, li }) catch unreachable, &.{hv}, try allocBf16Range(allocator, rng, hv, -1.2, -0.3));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, li }) catch unreachable, &.{hv}, try allocBf16Rand(allocator, rng, hv, 0.25));
            // Standard RMSNorm (NOT zero-centered!): centered around 1.0 directly!
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, li }) catch unreachable, &.{dv}, try allocBf16Range(allocator, rng, dv, 0.9, 1.1));
        } else {
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }) catch unreachable, &.{ q_proj_out, d_model }, try allocBf16Rand(allocator, rng, q_proj_out * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }) catch unreachable, &.{ kv_dim, d_model }, try allocBf16Rand(allocator, rng, kv_dim * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }) catch unreachable, &.{ kv_dim, d_model }, try allocBf16Rand(allocator, rng, kv_dim * d_model, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }) catch unreachable, &.{ d_model, q_dim }, try allocBf16Rand(allocator, rng, d_model * q_dim, 0.08));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, li }) catch unreachable, &.{head_dim}, try allocBf16Rand(allocator, rng, head_dim, 0.1));
            try addTensor(allocator, &owned_names, &owned_shapes, &owned_data, &entries, std.fmt.bufPrint(&kbuf, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, li }) catch unreachable, &.{head_dim}, try allocBf16Rand(allocator, rng, head_dim, 0.1));
        }
    }

    const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(st_path);
    try writeSyntheticBf16SafetensorsFile(allocator, io, st_path, entries.items);
}

test "HETERO-DISTILL-1: Heterogeneous L=2 [GDN,GDN,GDN,Full] Metal forward parity, grad-checkpoint parity, finite-diff, and LoRA training" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_k = try metal.TrainKernelLib.init(&device);
    defer train_k.deinit();
    var photon_k = try metal.PhotonKernelLib.init(&device);
    defer photon_k.deinit();

    const cfg = tinyHeteroL2Config();
    var weights = try initDeterministicHeteroWeights(allocator, cfg, 0xA1B2_C3D4);
    defer weights.deinit();

    // Test seq_len = 40 so dec[1] token stream > 32 (exercises multi-chunk GDN s_ckpt AND SWA sparse recall!)
    var tokens_40: [40]u32 = undefined;
    for (&tokens_40, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % cfg.vocab_size);
    const batch = [_][]const u32{&tokens_40};

    // 1. Exact forward parity: MetalDistillEngine vs CPU photon.forward.forward
    var cpu_out = try photon.forward.forward(allocator, &weights, &tokens_40, .{ .capture_trace = true });
    defer cpu_out.deinit();
    const cpu_loss = try photon.loss.computeLossFromOutput(&weights.config, &cpu_out, &tokens_40, null, .{ .alpha = 0.25 });

    var engine = try MetalDistillEngine.initWithPrecision(allocator, &device, &train_k, &photon_k, null, cfg, .f32);
    defer engine.deinit();
    try engine.uploadWeights(&weights);
    engine.params.zeroAllGrads();

    const all_mask = TrainableMask.phase2FullBackbone(&cfg, true);
    const loss_cfg = DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
        .loss_cfg = .{ .alpha = 0.25 },
    };

    const fwd_res = try engine.forwardBackwardBatchDistillEx(&batch, &all_mask, .none, loss_cfg, 1.0, false, .{
        .retain_full_logits = true,
    });
    const gpu_logits = engine.last_logits_view.?.data;
    const cpu_logits = try cpu_out.logits.asSliceConst(f32);
    try testing.expectEqual(cpu_logits.len, gpu_logits.len);

    var max_logit_diff: f32 = 0.0;
    for (cpu_logits, gpu_logits) |c, g| {
        const d = @abs(c - g);
        if (d > max_logit_diff) max_logit_diff = d;
    }
    try testing.expect(max_logit_diff < 2e-3);
    try testing.expect(@abs(fwd_res.token_nll - @as(f64, cpu_loss.token_nll)) < 2e-4);
    try testing.expect(@abs(fwd_res.rec_loss - @as(f64, cpu_loss.rec_loss)) < 2e-4);

    // 2. Exact --grad-checkpoint=true vs grad_checkpoint=false gradient parity across ALL heterogeneous tensors
    var grads_unckpt = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer grads_unckpt.deinit();
    var grads_ckpt = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer grads_ckpt.deinit();

    engine.params.zeroAllGrads();
    _ = try engine.forwardBackwardBatchDistillEx(&batch, &all_mask, .none, loss_cfg, 1.0, true, .{
        .grad_checkpoint = false,
        .detach_recall_kv = false,
    });
    try engine.params.downloadAllGrads(&grads_unckpt);

    engine.params.zeroAllGrads();
    _ = try engine.forwardBackwardBatchDistillEx(&batch, &all_mask, .none, loss_cfg, 1.0, true, .{
        .grad_checkpoint = true,
        .detach_recall_kv = false,
    });
    try engine.params.downloadAllGrads(&grads_ckpt);

    const ckpt_grad_diff = try maxWeightDiffHetero(&grads_unckpt, &grads_ckpt);
    try testing.expect(ckpt_grad_diff < 2e-4);

    // 3. Finite-difference gradient check on GDN (a_log, conv1d, in_proj_qkv) & gated Full-Attn (w_q gate half)!
    const eps: f32 = 2e-3;
    const checkParamFd = struct {
        fn check(
            eng: *MetalDistillEngine,
            w_host: *photon.PhotonWeights,
            g_ref: *const photon.PhotonWeights,
            b_toks: []const []const u32,
            m: *const TrainableMask,
            lc: DistillLossConfig,
            target_slice: []f32,
            grad_slice: []const f32,
            idx: usize,
            e: f32,
        ) !void {
            _ = g_ref;
            const orig = target_slice[idx];
            target_slice[idx] = orig + e;
            try eng.uploadWeights(w_host);
            const r_plus = try eng.forwardBackwardBatchDistillEx(b_toks, m, .none, lc, 1.0, false, .{});
            const l_plus = r_plus.token_nll + @as(f64, lc.loss_cfg.alpha) * r_plus.rec_loss;

            target_slice[idx] = orig - e;
            try eng.uploadWeights(w_host);
            const r_minus = try eng.forwardBackwardBatchDistillEx(b_toks, m, .none, lc, 1.0, false, .{});
            const l_minus = r_minus.token_nll + @as(f64, lc.loss_cfg.alpha) * r_minus.rec_loss;

            target_slice[idx] = orig;
            const fd: f64 = (l_plus - l_minus) / (2.0 * @as(f64, e));
            const ana: f64 = @floatCast(grad_slice[idx]);
            const err_abs = @abs(fd - ana);
            const scale = @max(@max(@abs(fd), @abs(ana)), 1e-3);
            try testing.expect(err_abs / scale < 5e-2 or err_abs < 5e-4);
        }
    }.check;

    // GDN layer 0 in dec[1]: a_log[1], conv1d_weight[3], in_proj_qkv[5]
    try checkParamFd(&engine, &weights, &grads_unckpt, &batch, &all_mask, loss_cfg, try weights.levels[0].decoder.layers[0].gdn.?.a_log.asSliceMut(f32), try grads_unckpt.levels[0].decoder.layers[0].gdn.?.a_log.asSliceConst(f32), 1, eps);
    try checkParamFd(&engine, &weights, &grads_unckpt, &batch, &all_mask, loss_cfg, try weights.levels[0].decoder.layers[0].gdn.?.conv1d_weight.asSliceMut(f32), try grads_unckpt.levels[0].decoder.layers[0].gdn.?.conv1d_weight.asSliceConst(f32), 3, eps);
    try checkParamFd(&engine, &weights, &grads_unckpt, &batch, &all_mask, loss_cfg, try weights.levels[0].decoder.layers[0].gdn.?.in_proj_qkv.asSliceMut(f32), try grads_unckpt.levels[0].decoder.layers[0].gdn.?.in_proj_qkv.asSliceConst(f32), 5, eps);
    // Gated Full-Attn layer 3 in dec[1]: w_q gate half (row >= head_dim inside head 0)
    const gate_row_idx = cfg.head_dim * cfg.d_model + 2;
    try checkParamFd(&engine, &weights, &grads_unckpt, &batch, &all_mask, loss_cfg, try weights.levels[0].decoder.layers[3].w_q.asSliceMut(f32), try grads_unckpt.levels[0].decoder.layers[3].w_q.asSliceConst(f32), gate_row_idx, eps);

    // 4. Frozen-backbone BF16-NAX + Heterogeneous LoRA + grad_checkpoint training loss strictly decreases!
    const adapter_mask = TrainableMask.armBAdaptersOnly(&cfg);
    var bf16_engine = try MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_k, &photon_k, null, cfg, .bf16_nax, &adapter_mask);
    defer bf16_engine.deinit();

    var lora_state = try lora.MetalLoRAState.init(allocator, &device, cfg, .{ .rank = 4, .alpha = 8.0, .seed = 123 });
    defer lora_state.deinit();
    bf16_engine.lora_state = &lora_state;
    try bf16_engine.uploadWeights(&weights);
    bf16_engine.params.zeroAllGrads();

    var opt = try MetalDiffAdamW.init(allocator, &device, &train_k, null, &bf16_engine.params, &adapter_mask, 0.1, 0.1, 1.0, .{
        .lr = 3e-3,
        .min_lr = 1e-3,
        .weight_decay = 0.0,
        .grad_clip_norm = 1.0,
        .warmup_steps = 1,
        .total_steps = 12,
    });
    defer opt.deinit();

    var first_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;
    for (0..12) |step| {
        const res = try bf16_engine.forwardBackwardBatchDistillEx(&batch, &adapter_mask, .none, loss_cfg, 1.0, true, .{
            .grad_checkpoint = true,
            .detach_recall_kv = true,
        });
        const total = res.token_nll + 0.25 * res.rec_loss;
        if (step == 0) first_loss = total;
        last_loss = total;

        const opt_res = try opt.step(true);
        const l_norm = @sqrt(lora_state.gradNormSq());
        const l_clip: f32 = if (l_norm > 1.0) @floatCast(1.0 / l_norm) else 1.0;
        const step_f: f64 = @floatFromInt(opt.step_count);
        const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, step_f)));
        const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.95, step_f)));
        try lora_state.stepAdamW(&train_k, opt_res.lr, 0.9, 0.95, inv_bc1, inv_bc2, 1e-8, 0.0, l_clip);
    }
    try testing.expect(std.math.isFinite(last_loss));
    try testing.expect(last_loss < first_loss * 0.85);
}

test "HETERO-DISTILL-2: Zero-Host-FP32 uploadStreamingFromSafetensors + LoRA training + exportHint8PcStreaming" {
    const allocator = testing.allocator;
    const io = testing.io;

    const tmp_dir = "zig-out/test-hetero-distill-2";
    defer Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    const hf_dir = tmp_dir ++ "/hf_qwen38_bf16";
    const out_rfrt = tmp_dir ++ "/exported_hint8_pc.rfrt";

    // d_model = 256 (K % 256 == 0) so ALL 2D linear projections pack into canonical HINT8-PC!
    const mask4 = photon.PhotonConfig.periodicGdnMask(4, 4);
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 64,
        .d_model = 256,
        .d_ff = 256,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 64,
        .enc_layers = &.{ 4, 4 },
        .dec_layers = &.{ 4, 4 },
        .rope_theta = 10_000_000.0,
        .norm_eps = 1e-6,
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
        .has_qk_norm = true,
        .has_attn_output_gate = true,
        .partial_rotary_factor = 0.25,
        .has_gdn_layers = true,
        .enc_gdn_mask = &.{ mask4, mask4 },
        .dec_gdn_mask = &.{ mask4, mask4 },
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .linear_conv_kernel_dim = 4,
    });

    try writeSyntheticQwen38Bf16Dir(allocator, io, hf_dir, 256, 256, 32, 4, 2, 64, 2, 4, 64, 64, 4, 4, 0.25, 0xCAFE_0002);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_k = try metal.TrainKernelLib.init(&device);
    defer train_k.deinit();
    var photon_k = try metal.PhotonKernelLib.init(&device);
    defer photon_k.deinit();

    const mask = TrainableMask.armBAdaptersOnly(&cfg);
    var engine = try MetalDistillEngine.initWithPrecisionAndMask(allocator, &device, &train_k, &photon_k, null, cfg, .bf16_nax, &mask);
    defer engine.deinit();

    // Verify zero-host-FP32 / frozen-2D omission on GPU: frozen dec_embed, lm_head, and backbone 2D matrices have 1-float FP32 sentinels!
    try testing.expectEqual(@as(usize, 1), engine.params.w.dec_embed.data.len);
    try testing.expect(engine.params.w_bf16.?.dec_embed != null);
    try testing.expectEqual(cfg.vocab_size * cfg.d_model, engine.params.w_bf16.?.dec_embed.?.data.len);
    try testing.expectEqual(@as(usize, 1), engine.params.w.lm_head.data.len);
    try testing.expectEqual(@as(usize, 1), engine.params.w.levels[0].decoder.layers[0].gdn.?.in_proj_qkv.data.len);
    try testing.expectEqual(@as(usize, 1), engine.params.w.levels[0].decoder.layers[3].w_q.data.len);

    // Compact host adapter weights ONLY (NEVER allocates PhotonWeights!)
    var prng = std.Random.DefaultPrng.init(0x55AA_1234);
    const rng = prng.random();
    const allocF32Rand = struct {
        fn f(a: std.mem.Allocator, r: std.Random, n: usize, sc: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * sc;
            return buf;
        }
    }.f;

    const enc_embed = try allocF32Rand(allocator, rng, cfg.vocab_size * cfg.d_0_enc, 0.1);
    defer allocator.free(enc_embed);
    const start_latent = try allocF32Rand(allocator, rng, cfg.d_model, 0.05);
    defer allocator.free(start_latent);
    const idx_wq = try allocF32Rand(allocator, rng, @as(usize, cfg.lightning_indexer_dim) * cfg.d_model, 0.05);
    defer allocator.free(idx_wq);
    const idx_wk = try allocF32Rand(allocator, rng, @as(usize, cfg.lightning_indexer_dim) * cfg.d_model, 0.05);
    defer allocator.free(idx_wk);
    const idx_wh = try allocF32Rand(allocator, rng, @as(usize, cfg.lightning_indexer_heads), 0.1);
    defer allocator.free(idx_wh);

    const flat0 = cfg.chunk_sizes[0] * cfg.chunkerInputDim(0);
    const flat1 = cfg.chunk_sizes[1] * cfg.chunkerInputDim(1);
    const c0_norm = try allocator.alloc(f32, flat0);
    defer allocator.free(c0_norm);
    @memset(c0_norm, 1.0);
    const c0_proj = try allocF32Rand(allocator, rng, cfg.d_model * flat0, 0.05);
    defer allocator.free(c0_proj);
    const c0_bias = try allocator.alloc(f32, cfg.d_model);
    defer allocator.free(c0_bias);
    @memset(c0_bias, 0.0);

    const c1_norm = try allocator.alloc(f32, flat1);
    defer allocator.free(c1_norm);
    @memset(c1_norm, 1.0);
    const c1_proj = try allocF32Rand(allocator, rng, cfg.d_model * flat1, 0.05);
    defer allocator.free(c1_proj);
    const c1_bias = try allocator.alloc(f32, cfg.d_model);
    defer allocator.free(c1_bias);
    @memset(c1_bias, 0.0);

    const conv0_w = try allocF32Rand(allocator, rng, cfg.prefix_lens[0] * cfg.d_model * cfg.d_model, 0.05);
    defer allocator.free(conv0_w);
    const conv0_b = try allocator.alloc(f32, cfg.prefix_lens[0] * cfg.d_model);
    defer allocator.free(conv0_b);
    @memset(conv0_b, 0.0);

    const conv1_w = try allocF32Rand(allocator, rng, cfg.prefix_lens[1] * cfg.d_model * cfg.d_model, 0.05);
    defer allocator.free(conv1_w);
    const conv1_b = try allocator.alloc(f32, cfg.prefix_lens[1] * cfg.d_model);
    defer allocator.free(conv1_b);
    @memset(conv1_b, 0.0);

    const lvl_adapters = [_]StreamingLevelAdapters{
        .{
            .chunker_norm_weight = if (cfg.chunkerTypeAt(0) == .rmsnorm_linear) c0_norm else null,
            .chunker_proj_weight = if (cfg.chunkerTypeAt(0) != .concat) c0_proj else null,
            .chunker_proj_bias = if (cfg.chunkerTypeAt(0) != .concat) c0_bias else null,
            .converter_weight = conv0_w,
            .converter_bias = conv0_b,
        },
        .{
            .chunker_norm_weight = if (cfg.chunkerTypeAt(1) == .rmsnorm_linear) c1_norm else null,
            .chunker_proj_weight = if (cfg.chunkerTypeAt(1) != .concat) c1_proj else null,
            .chunker_proj_bias = if (cfg.chunkerTypeAt(1) != .concat) c1_bias else null,
            .converter_weight = conv1_w,
            .converter_bias = conv1_b,
        },
    };
    const layer_map = [_]usize{ 0, 1, 2, 3 };
    var enc_map: [photon.MAX_LEVELS][]const usize = @splat(&.{});
    var dec_map: [photon.MAX_LEVELS][]const usize = @splat(&.{});
    enc_map[0] = &layer_map;
    enc_map[1] = &layer_map;
    dec_map[0] = &layer_map;
    dec_map[1] = &layer_map;

    try engine.uploadStreamingFromSafetensors(io, .{
        .hf_dir = hf_dir,
        .layer_prefix = "model.language_model.",
        .fold_plus_one_norms = true,
        .enc_teacher_layers = enc_map,
        .dec_teacher_layers = dec_map,
    }, .{
        .enc_embed = enc_embed,
        .start_latent = start_latent,
        .indexer_w_q = idx_wq,
        .indexer_w_k = idx_wk,
        .indexer_w_head = idx_wh,
        .levels = &lvl_adapters,
    });

    // Attach LoRA(r=4) and run 6 training steps
    var lora_state = try lora.MetalLoRAState.init(allocator, &device, cfg, .{ .rank = 4, .alpha = 8.0, .seed = 77 });
    defer lora_state.deinit();
    engine.lora_state = &lora_state;

    var opt = try MetalDiffAdamW.init(allocator, &device, &train_k, null, &engine.params, &mask, 0.1, 0.1, 1.0, .{
        .lr = 2e-3,
        .min_lr = 1e-3,
        .weight_decay = 0.0,
        .grad_clip_norm = 1.0,
        .warmup_steps = 1,
        .total_steps = 6,
    });
    defer opt.deinit();

    var toks: [16]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % cfg.vocab_size);
    const batch = [_][]const u32{&toks};
    const lcfg = DistillLossConfig{ .lambda_ce = 1.0, .lambda_kl = 0.0, .loss_cfg = .{ .alpha = 0.1 } };

    var loss0: f64 = 0.0;
    var loss_end: f64 = 0.0;
    for (0..6) |step| {
        const res = try engine.forwardBackwardBatchDistillEx(&batch, &mask, .none, lcfg, 1.0, true, .{
            .grad_checkpoint = true,
            .detach_recall_kv = true,
        });
        if (step == 0) loss0 = res.token_nll;
        loss_end = res.token_nll;
        const opt_res = try opt.step(true);
        const l_norm = @sqrt(lora_state.gradNormSq());
        const l_clip: f32 = if (l_norm > 1.0) @floatCast(1.0 / l_norm) else 1.0;
        const step_f: f64 = @floatFromInt(opt.step_count);
        const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, step_f)));
        const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.95, step_f)));
        try lora_state.stepAdamW(&train_k, opt_res.lr, 0.9, 0.95, inv_bc1, inv_bc2, 1e-8, 0.0, l_clip);
    }
    try testing.expect(loss_end < loss0);

    // Stream LoRA-fold + HINT8-PC export directly to RFRT v1 checkpoint
    const summary = try engine.exportHint8PcStreaming(allocator, io, out_rfrt, 0x1234_5678, 2048, core.quant.HINT8_DEFAULT_SEED);
    try testing.expect(summary.hint8_pc_tensors > 0);
    try testing.expect(summary.byte_size > 0);

    // Strictly validate exported RFRT v1 checkpoint via CheckpointReader.openFile (SHA-256 + manifest + flags)!
    var reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, out_rfrt);
    defer reader.deinit();
    try testing.expectEqualSlices(u8, &summary.sha256, &reader.sha256());
    try testing.expect((reader.validated.header.flags & model.schema.FLAG_HAS_HETEROGENEOUS_LAYERS) != 0);
    try testing.expect((reader.validated.header.flags & model.schema.FLAG_HAS_HINT8_WEIGHTS) != 0);

    // Verify specific GDN and Full-Attn 2D projections are stored as DType.hint8_pc
    const gdn_qkv_entry = reader.findEntry("level.1.decoder.layers.0.gdn.in_proj_qkv").?;
    try testing.expectEqual(core.DType.hint8_pc, gdn_qkv_entry.dtype);
    const full_wq_entry = reader.findEntry("level.1.decoder.layers.3.attn.w_q").?;
    try testing.expectEqual(core.DType.hint8_pc, full_wq_entry.dtype);

    // Round-trip load via generation.loadWeightsFromReader and verify dequantized weights are finite & non-zero
    var loaded = try generation.loadWeightsFromReader(allocator, &reader);
    defer loaded.deinit();
    const wq_loaded = try loaded.weights.levels[0].decoder.layers[3].w_q.asSliceConst(f32);
    var sum_abs: f64 = 0.0;
    for (wq_loaded) |v| {
        try testing.expect(std.math.isFinite(v));
        sum_abs += @abs(v);
    }
    try testing.expect(sum_abs > 1.0);
}

test "HETERO-DISTILL-3: generateOfflineTopKCacheQwen38Streaming matches CPU Qwen3.8 teacher top-K logits" {
    const allocator = testing.allocator;
    const io = testing.io;

    const tmp_dir = "zig-out/test-hetero-distill-3";
    defer Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    const hf_dir = tmp_dir ++ "/hf_qwen38";
    const rftk_path = tmp_dir ++ "/teacher_topk.rftk";

    try writeSyntheticQwen38Bf16Dir(allocator, io, hf_dir, 64, 128, 64, 4, 2, 16, 2, 4, 16, 16, 4, 4, 0.5, 0xBEEF_0003);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_k = try metal.TrainKernelLib.init(&device);
    defer train_k.deinit();
    var photon_k = try metal.PhotonKernelLib.init(&device);
    defer photon_k.deinit();
    var gdn_k = try metal.GdnKernelLib.init(&device);
    defer gdn_k.deinit();

    const win0 = [_]u32{ 1, 5, 12, 3, 27, 44, 9, 18, 61, 2, 35, 14 };
    const win1 = [_]u32{ 8, 22, 4, 55, 19, 0, 31, 47, 11, 29, 6, 40 };
    const windows = [_][]const u32{ &win0, &win1 };
    const top_k: usize = 8;
    const temp: f32 = 1.0;

    try lora.generateOfflineTopKCacheQwen38Streaming(
        allocator,
        io,
        &device,
        &train_k,
        &photon_k,
        &gdn_k,
        hf_dir,
        &windows,
        top_k,
        temp,
        .bf16_nax,
        rftk_path,
        null,
    );

    // Read back RFTK v1 cache
    var cache = try lora.OfflineTopKCacheReader.open(allocator, io, rftk_path, 64, 12, top_k);
    defer cache.deinit();
    try testing.expectEqual(@as(u64, 2), cache.header.num_windows);

    const n_pos = 12 - 1;
    const cache_ids = try allocator.alloc(u32, 2 * n_pos * top_k);
    defer allocator.free(cache_ids);
    const cache_probs = try allocator.alloc(f32, 2 * n_pos * top_k);
    defer allocator.free(cache_probs);
    const batch_idx = [_]usize{ 0, 1 };
    try cache.readWindowBatch(&batch_idx, cache_ids, cache_probs);

    // Compute exact CPU reference logits via qwen38.Qwen38CpuSession
    const cfg_path = hf_dir ++ "/config.json";
    const cfg_bytes = try Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(1024 * 1024));
    defer allocator.free(cfg_bytes);
    var q_cfg = try qwen38.Qwen38Config.parseJson(allocator, cfg_bytes);
    var q_cfg_owned = true;
    defer if (q_cfg_owned) q_cfg.deinit();
    var st = try model.ShardedSafetensors.openSingleFile(allocator, Io.Dir.cwd(), io, hf_dir ++ "/model.safetensors");
    defer st.deinit();
    var host_w = try qwen38.Qwen38HostWeights.loadFromSharded(allocator, q_cfg, &st);
    q_cfg_owned = false;
    defer host_w.deinit();
    var cpu_sess = try qwen38.Qwen38CpuSession.init(allocator, &host_w, 32);
    defer cpu_sess.deinit();

    var max_prob_diff: f32 = 0.0;
    var top1_matches: usize = 0;
    const total_rows = 2 * n_pos;
    for (windows, 0..) |win, wi| {
        cpu_sess.reset();
        for (0..n_pos) |t| {
            const logits = try cpu_sess.decodeStep(win[t]);
            const cpu_top1 = qwen38.argmaxF32(logits);
            const row = wi * n_pos + t;
            const gpu_ids_row = cache_ids[row * top_k ..][0..top_k];
            const gpu_probs_row = cache_probs[row * top_k ..][0..top_k];
            if (gpu_ids_row[0] == cpu_top1) top1_matches += 1;

            // encodeTopKExtract outputs top-K softmax probabilities renormalized over the top-K set (sum == 1.0)!
            var max_tk: f32 = -std.math.inf(f32);
            for (gpu_ids_row) |tid| {
                if (logits[tid] > max_tk) max_tk = logits[tid];
            }
            var sum_e: f64 = 0.0;
            var cpu_tk_probs: [top_k]f32 = undefined;
            for (gpu_ids_row, 0..) |tid, k| {
                const e = @exp(@as(f64, logits[tid] - max_tk));
                cpu_tk_probs[k] = @floatCast(e);
                sum_e += e;
            }
            for (0..top_k) |k| {
                const ref_p: f32 = @floatCast(@as(f64, cpu_tk_probs[k]) / sum_e);
                const d = @abs(gpu_probs_row[k] - ref_p);
                if (d > max_prob_diff) max_prob_diff = d;
            }
        }
    }

    try testing.expect(max_prob_diff < 2e-2);
    try testing.expectEqual(total_rows, top1_matches);
}

test "HETERO-DISTILL-4: Exact 27B memory accounting on PhotonConfig.qwen38_27B_photon_asymmetric() fits < 80 GiB" {
    const cfg_27b = photon.PhotonConfig.qwen38_27B_photon_asymmetric();
    const mask = TrainableMask.armBAdaptersOnly(&cfg_27b);
    const lora_cfg = lora.LoRAConfig{ .rank = 16, .alpha = 32.0 };

    const est = try MetalDistillEngine.estimateTrainingMemoryBytes(
        &cfg_27b,
        &mask,
        .bf16_nax,
        lora_cfg,
        1,
        2048,
        64,
        cfg_27b.sparse_recall_top_k,
        256,
        true, // grad_checkpoint
        true, // detach_recall_kv
    );

    const gib: u64 = 1024 * 1024 * 1024;
    const total_bytes = est.totalBytes();
    std.debug.print(
        "\n[27B Memory Accounting] param={d:.2} GiB grad={d:.2} GiB bf16={d:.2} GiB adamw={d:.2} GiB lora={d:.2} GiB ({d} params) act={d:.2} GiB scratch={d:.2} GiB recompute={d:.2} GiB => TOTAL={d:.2} GiB\n",
        .{
            @as(f64, @floatFromInt(est.param_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(est.grad_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(est.bf16_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(est.adamw_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(est.lora_bytes)) / @as(f64, @floatFromInt(gib)),
            est.lora_params,
            @as(f64, @floatFromInt(est.act_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(est.scratch_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(est.recompute_bytes)) / @as(f64, @floatFromInt(gib)),
            @as(f64, @floatFromInt(total_bytes)) / @as(f64, @floatFromInt(gib)),
        },
    );

    try testing.expect(est.bf16_bytes > 45 * gib);
    try testing.expect(est.bf16_bytes < 58 * gib);
    try testing.expect(est.lora_params > 100_000_000);
    try testing.expect(total_bytes < 80 * gib);
}
