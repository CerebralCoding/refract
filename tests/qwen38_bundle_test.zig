const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const refract = @import("refract");

const metal = refract.metal;
const vision = refract.vision;
const generation = refract.generation;
const qwen38 = refract.qwen38;
const qio = qwen38.q38p_io;
const dflash2 = qwen38.dflash2;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn makeSyntheticRgbPattern(allocator: std.mem.Allocator, width: u32, height: u32) !vision.RgbaImage {
    var img = try vision.RgbaImage.initZeroed(allocator, width, height);
    errdefer img.deinit();
    const px = img.pixelsMut();
    for (0..height) |y| {
        for (0..width) |x| {
            const off = (y * @as(usize, width) + x) * 4;
            const checker: u8 = if (((x / 16) + (y / 16)) % 2 == 0) 210 else 45;
            px[off + 0] = @intCast((x * 255) / @max(@as(usize, 1), @as(usize, width - 1)));
            px[off + 1] = @intCast((y * 255) / @max(@as(usize, 1), @as(usize, height - 1)));
            px[off + 2] = checker;
            px[off + 3] = 255;
        }
    }
    return img;
}

fn syntheticBundleLlmConfig(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const lt = try allocator.alloc(qwen38.LayerType, 2);
    lt[0] = .linear_attention;
    lt[1] = .full_attention;
    return .{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 2,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 256,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = lt,
        .mtp_num_hidden_layers = 0,
        .vision = syntheticVisionMetaHd72(32),
        .vision_start_token_id = 58,
        .vision_end_token_id = 59,
        .image_token_id = 60,
        .video_token_id = 61,
        .mrope_section = .{ 11, 11, 10 },
        .mrope_interleaved = true,
    };
}

fn syntheticVisionMetaHd72(out_hidden_size: usize) qwen38.VisionMetadata {
    return .{
        .depth = 2,
        .hidden_size = 144, // 2 heads * 72 head_dim (non-power-of-2 Qwen3.8-27B head_dim!)
        .intermediate_size = 288,
        .num_heads = 2,
        .in_channels = 3,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16, // 4x4 grid
        .out_hidden_size = out_hidden_size,
    };
}

fn syntheticDFlash2Config() dflash2.DFlash2Config {
    return .{
        .vocab_size = 64,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .sliding_window = 8,
        .num_target_layers = 2,
        .block_size = 8,
        .conv_group_size = 16,
        .conv_kernel_size = 2,
        .mask_token_id = 63,
        .selector_rank = 16,
        .selector_top_k = 8,
        .num_target_taps = 2,
        .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
    };
}

const SyntheticStTensor = struct {
    name: []const u8,
    dims: [5]usize = .{ 0, 0, 0, 0, 0 },
    ndim: usize,
    data: []const f32,
};

fn writeSyntheticSafetensorsFile(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    filename: []const u8,
    tensors: []const SyntheticStTensor,
) !void {
    var hdr_buf: std.ArrayList(u8) = .empty;
    defer hdr_buf.deinit(allocator);
    try hdr_buf.append(allocator, '{');

    var byte_off: usize = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr_buf.append(allocator, ',');
        const byte_len = t.data.len * @sizeOf(f32);
        const start = byte_off;
        const end = byte_off + byte_len;
        byte_off = end;

        var shape_buf: [128]u8 = undefined;
        var sw = std.Io.Writer.fixed(&shape_buf);
        try sw.writeByte('[');
        for (0..t.ndim) |di| {
            if (di > 0) try sw.writeByte(',');
            try sw.print("{d}", .{t.dims[di]});
        }
        try sw.writeByte(']');

        const entry_str = try std.fmt.allocPrint(
            allocator,
            "\"{s}\":{{\"dtype\":\"F32\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}",
            .{ t.name, sw.buffered(), start, end },
        );
        defer allocator.free(entry_str);
        try hdr_buf.appendSlice(allocator, entry_str);
    }
    try hdr_buf.append(allocator, '}');

    var file = try dir.createFile(io, filename, .{ .truncate = true });
    defer file.close(io);

    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, @intCast(hdr_buf.items.len), .little);
    var pos: u64 = 0;
    try file.writePositionalAll(io, &hdr_len_bytes, pos);
    pos += 8;
    try file.writePositionalAll(io, hdr_buf.items, pos);
    pos += hdr_buf.items.len;
    for (tensors) |t| {
        const raw = std.mem.sliceAsBytes(t.data);
        try file.writePositionalAll(io, raw, pos);
        pos += raw.len;
    }
}

fn writeSyntheticHfBundleDirs(
    allocator: std.mem.Allocator,
    io: Io,
    teacher_dir: []const u8,
    draft_dir: []const u8,
    llm_host: *const qwen38.Qwen38HostWeights,
    vis_host: *const qwen38.Qwen38VisionHostWeights,
    df_host: *const dflash2.DFlash2HostWeights,
    omit_last_vision_tensor: bool,
) !void {
    try Io.Dir.cwd().createDirPath(io, teacher_dir);
    try Io.Dir.cwd().createDirPath(io, draft_dir);

    // 1. Teacher dir (`config.json` + `model.safetensors` with LLM + Vision)
    {
        var dir = try Io.Dir.cwd().openDir(io, teacher_dir, .{});
        defer dir.close(io);

        const cfg = &llm_host.config;
        const vm = vis_host.config;
        const cfg_json = try std.fmt.allocPrint(
            allocator,
            \\{{
            \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
            \\  "vision_start_token_id": {d},
            \\  "vision_end_token_id": {d},
            \\  "image_token_id": {d},
            \\  "video_token_id": {d},
            \\  "tie_word_embeddings": false,
            \\  "text_config": {{
            \\    "vocab_size": {d},
            \\    "hidden_size": {d},
            \\    "intermediate_size": {d},
            \\    "num_hidden_layers": {d},
            \\    "rms_norm_eps": 1e-6,
            \\    "max_position_embeddings": {d},
            \\    "num_attention_heads": {d},
            \\    "num_key_value_heads": {d},
            \\    "head_dim": {d},
            \\    "attn_output_gate": true,
            \\    "rope_parameters": {{
            \\      "rope_theta": 10000000.0,
            \\      "partial_rotary_factor": 0.25,
            \\      "mrope_section": [{d}, {d}, {d}],
            \\      "mrope_interleaved": true
            \\    }},
            \\    "linear_num_key_heads": {d},
            \\    "linear_num_value_heads": {d},
            \\    "linear_key_head_dim": {d},
            \\    "linear_value_head_dim": {d},
            \\    "linear_conv_kernel_dim": {d},
            \\    "full_attention_interval": {d},
            \\    "layer_types": ["linear_attention", "full_attention"]
            \\  }},
            \\  "vision_config": {{
            \\    "depth": {d},
            \\    "hidden_size": {d},
            \\    "intermediate_size": {d},
            \\    "num_heads": {d},
            \\    "in_channels": {d},
            \\    "patch_size": {d},
            \\    "temporal_patch_size": {d},
            \\    "spatial_merge_size": {d},
            \\    "num_position_embeddings": {d},
            \\    "out_hidden_size": {d}
            \\  }}
            \\}}
        ,
            .{
                cfg.vision_start_token_id,
                cfg.vision_end_token_id,
                cfg.image_token_id,
                cfg.video_token_id,
                cfg.vocab_size,
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.mrope_section[0],
                cfg.mrope_section[1],
                cfg.mrope_section[2],
                cfg.linear_num_key_heads,
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
                cfg.linear_conv_kernel_dim,
                cfg.full_attention_interval,
                vm.depth,
                vm.hidden_size,
                vm.intermediate_size,
                vm.num_heads,
                vm.in_channels,
                vm.patch_size,
                vm.temporal_patch_size,
                vm.spatial_merge_size,
                vm.num_position_embeddings,
                vm.out_hidden_size,
            },
        );
        defer allocator.free(cfg_json);
        {
            var cf = try dir.createFile(io, "config.json", .{ .truncate = true });
            defer cf.close(io);
            try cf.writePositionalAll(io, cfg_json, 0);
        }

        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |s| allocator.free(s);
            owned_names.deinit(allocator);
        }
        var owned_bufs: std.ArrayList([]f32) = .empty;
        defer {
            for (owned_bufs.items) |b| allocator.free(b);
            owned_bufs.deinit(allocator);
        }
        var tensors: std.ArrayList(SyntheticStTensor) = .empty;
        defer tensors.deinit(allocator);

        const pushUnfolded = struct {
            fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]f32), list: *std.ArrayList(SyntheticStTensor), name: []u8, src: []const f32) !void {
                try names.append(alloc, name);
                const u = try alloc.alloc(f32, src.len);
                errdefer alloc.free(u);
                for (src, 0..) |v, i| u[i] = v - 1.0;
                try bufs.append(alloc, u);
                try list.append(alloc, .{ .name = name, .dims = .{ src.len, 0, 0, 0, 0 }, .ndim = 1, .data = u });
            }
        }.f;
        const add1d = struct {
            fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, d0: usize, data: []const f32) !void {
                try names.append(alloc, name);
                try list.append(alloc, .{ .name = name, .dims = .{ d0, 0, 0, 0, 0 }, .ndim = 1, .data = data });
            }
        }.f;
        const add2d = struct {
            fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, r: usize, c: usize, data: []const f32) !void {
                try names.append(alloc, name);
                try list.append(alloc, .{ .name = name, .dims = .{ r, c, 0, 0, 0 }, .ndim = 2, .data = data });
            }
        }.f;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const dv = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        try tensors.append(allocator, .{ .name = "model.language_model.embed_tokens.weight", .dims = .{ cfg.vocab_size, d, 0, 0, 0 }, .ndim = 2, .data = llm_host.embed_tokens });
        try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try allocator.dupe(u8, "model.language_model.norm.weight"), llm_host.final_norm);
        try tensors.append(allocator, .{ .name = "lm_head.weight", .dims = .{ cfg.vocab_size, d, 0, 0, 0 }, .ndim = 2, .data = llm_host.lmHeadWeights() });

        for (llm_host.layers, 0..) |*hl, li| {
            switch (hl.*) {
                .linear_attention => |*w| {
                    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.input_layernorm.weight", .{li}), w.input_layernorm);
                    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}), w.post_attention_layernorm);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{li}), conv_dim, d, w.in_proj_qkv);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{li}), val_dim, d, w.in_proj_z);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{li}), hv, d, w.in_proj_a);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{li}), hv, d, w.in_proj_b);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{li}), d, val_dim, w.out_proj);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{li}), conv_dim, ck, w.conv1d);
                    try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.A_log", .{li}), hv, w.a_log);
                    try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.dt_bias", .{li}), hv, w.dt_bias);
                    try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.linear_attn.norm.weight", .{li}), dv, w.norm_weight);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, w.mlp_gate);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, w.mlp_up);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, w.mlp_down);
                },
                .full_attention => |*w| {
                    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.input_layernorm.weight", .{li}), w.input_layernorm);
                    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}), w.post_attention_layernorm);
                    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{li}), w.q_norm);
                    try pushUnfolded(allocator, &owned_names, &owned_bufs, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{li}), w.k_norm);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{li}), q_proj_out, d, w.q_proj);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, w.k_proj);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, w.v_proj);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, w.o_proj);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, w.mlp_gate);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, w.mlp_up);
                    try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, w.mlp_down);
                },
            }
        }

        // Vision tensors (with exact 5D patch_embed.proj.weight matching real HF checkpoints!)
        const vd = vm.hidden_size;
        const vff = vm.intermediate_size;
        const vmd = vm.mergedHiddenSize();
        const vod = vm.out_hidden_size;
        try tensors.append(allocator, .{
            .name = "model.visual.patch_embed.proj.weight",
            .dims = .{ vd, vm.in_channels, vm.temporal_patch_size, vm.patch_size, vm.patch_size },
            .ndim = 5,
            .data = vis_host.patch_embed_weight,
        });
        try tensors.append(allocator, .{ .name = "model.visual.patch_embed.proj.bias", .dims = .{ vd, 0, 0, 0, 0 }, .ndim = 1, .data = vis_host.patch_embed_bias });
        try tensors.append(allocator, .{ .name = "model.visual.pos_embed.weight", .dims = .{ vm.num_position_embeddings, vd, 0, 0, 0 }, .ndim = 2, .data = vis_host.pos_embed });
        for (vis_host.blocks, 0..) |*blk, bi| {
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.norm1.weight", .{bi}), vd, blk.norm1_weight);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.norm1.bias", .{bi}), vd, blk.norm1_bias);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.attn.qkv.weight", .{bi}), 3 * vd, vd, blk.qkv_weight);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.attn.qkv.bias", .{bi}), 3 * vd, blk.qkv_bias);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.attn.proj.weight", .{bi}), vd, vd, blk.proj_weight);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.attn.proj.bias", .{bi}), vd, blk.proj_bias);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.norm2.weight", .{bi}), vd, blk.norm2_weight);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.norm2.bias", .{bi}), vd, blk.norm2_bias);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{bi}), vff, vd, blk.fc1_weight);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{bi}), vff, blk.fc1_bias);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{bi}), vd, vff, blk.fc2_weight);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{bi}), vd, blk.fc2_bias);
        }
        try tensors.append(allocator, .{ .name = "model.visual.merger.norm.weight", .dims = .{ vd, 0, 0, 0, 0 }, .ndim = 1, .data = vis_host.merger_norm_weight });
        try tensors.append(allocator, .{ .name = "model.visual.merger.norm.bias", .dims = .{ vd, 0, 0, 0, 0 }, .ndim = 1, .data = vis_host.merger_norm_bias });
        try tensors.append(allocator, .{ .name = "model.visual.merger.linear_fc1.weight", .dims = .{ vmd, vmd, 0, 0, 0 }, .ndim = 2, .data = vis_host.merger_fc1_weight });
        try tensors.append(allocator, .{ .name = "model.visual.merger.linear_fc1.bias", .dims = .{ vmd, 0, 0, 0, 0 }, .ndim = 1, .data = vis_host.merger_fc1_bias });
        try tensors.append(allocator, .{ .name = "model.visual.merger.linear_fc2.weight", .dims = .{ vod, vmd, 0, 0, 0 }, .ndim = 2, .data = vis_host.merger_fc2_weight });
        if (!omit_last_vision_tensor) {
            try tensors.append(allocator, .{ .name = "model.visual.merger.linear_fc2.bias", .dims = .{ vod, 0, 0, 0, 0 }, .ndim = 1, .data = vis_host.merger_fc2_bias });
        }

        try writeSyntheticSafetensorsFile(allocator, dir, io, "model.safetensors", tensors.items);
    }

    // 2. DFlash-2 dir (`config.json` + `model.safetensors`)
    {
        var dir = try Io.Dir.cwd().openDir(io, draft_dir, .{});
        defer dir.close(io);

        const dfc = df_host.config;
        const df_json = try std.fmt.allocPrint(
            allocator,
            \\{{
            \\  "vocab_size": {d},
            \\  "hidden_size": {d},
            \\  "intermediate_size": {d},
            \\  "num_hidden_layers": {d},
            \\  "num_attention_heads": {d},
            \\  "num_key_value_heads": {d},
            \\  "head_dim": {d},
            \\  "rms_norm_eps": 1e-6,
            \\  "rope_theta": 10000000.0,
            \\  "sliding_window": {d},
            \\  "num_target_layers": {d},
            \\  "dflash_config": {{
            \\    "block_size": {d},
            \\    "conv_group_size": {d},
            \\    "conv_kernel_size": {d},
            \\    "mask_token_id": {d},
            \\    "selector_rank": {d},
            \\    "selector_top_k": {d},
            \\    "target_layer_ids": [{d}, {d}]
            \\  }}
            \\}}
        ,
            .{
                dfc.vocab_size,
                dfc.hidden_size,
                dfc.intermediate_size,
                dfc.num_hidden_layers,
                dfc.num_attention_heads,
                dfc.num_key_value_heads,
                dfc.head_dim,
                dfc.sliding_window,
                dfc.num_target_layers,
                dfc.block_size,
                dfc.conv_group_size,
                dfc.conv_kernel_size,
                dfc.mask_token_id,
                dfc.selector_rank,
                dfc.selector_top_k,
                dfc.target_layer_ids[0],
                dfc.target_layer_ids[1],
            },
        );
        defer allocator.free(df_json);
        {
            var cf = try dir.createFile(io, "config.json", .{ .truncate = true });
            defer cf.close(io);
            try cf.writePositionalAll(io, df_json, 0);
        }

        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |s| allocator.free(s);
            owned_names.deinit(allocator);
        }
        var tensors: std.ArrayList(SyntheticStTensor) = .empty;
        defer tensors.deinit(allocator);

        const add1d = struct {
            fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, d0: usize, data: []const f32) !void {
                try names.append(alloc, name);
                try list.append(alloc, .{ .name = name, .dims = .{ d0, 0, 0, 0, 0 }, .ndim = 1, .data = data });
            }
        }.f;
        const add2d = struct {
            fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, r: usize, c: usize, data: []const f32) !void {
                try names.append(alloc, name);
                try list.append(alloc, .{ .name = name, .dims = .{ r, c, 0, 0, 0 }, .ndim = 2, .data = data });
            }
        }.f;
        const add3d = struct {
            fn f(alloc: std.mem.Allocator, names: *std.ArrayList([]u8), list: *std.ArrayList(SyntheticStTensor), name: []u8, d0: usize, d1: usize, d2: usize, data: []const f32) !void {
                try names.append(alloc, name);
                try list.append(alloc, .{ .name = name, .dims = .{ d0, d1, d2, 0, 0 }, .ndim = 3, .data = data });
            }
        }.f;

        const d = dfc.hidden_size;
        const ff = dfc.intermediate_size;
        const q_dim = dfc.qDim();
        const kv_dim = dfc.kvDim();
        const hd = dfc.head_dim;
        const r = dfc.selector_rank;
        const cproj = dfc.convProjOutDim();

        try tensors.append(allocator, .{ .name = "fc.weight", .dims = .{ d, dfc.fcInDim(), 0, 0, 0 }, .ndim = 2, .data = df_host.fc });
        try tensors.append(allocator, .{ .name = "hidden_norm.weight", .dims = .{ d, 0, 0, 0, 0 }, .ndim = 1, .data = df_host.hidden_norm });
        try tensors.append(allocator, .{ .name = "norm.weight", .dims = .{ d, 0, 0, 0, 0 }, .ndim = 1, .data = df_host.norm });
        try tensors.append(allocator, .{ .name = "candidate_selector.hidden_projection.weight", .dims = .{ r, d, 0, 0, 0 }, .ndim = 2, .data = df_host.selector_hidden_proj });
        try tensors.append(allocator, .{ .name = "candidate_selector.predecessor_codebook", .dims = .{ dfc.vocab_size, r, 0, 0, 0 }, .ndim = 2, .data = df_host.predecessor_codebook });
        try tensors.append(allocator, .{ .name = "candidate_selector.successor_codebook", .dims = .{ dfc.vocab_size, r, 0, 0, 0 }, .ndim = 2, .data = df_host.successor_codebook });

        for (df_host.layers, 0..) |*lw, li| {
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.input_layernorm.weight", .{li}), d, lw.input_layernorm);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.post_attention_layernorm.weight", .{li}), d, lw.post_attention_layernorm);
            try add3d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.attention_conv.base_kernel", .{li}), 2, 2, d, lw.attn_conv_base);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, lw.attn_conv_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, lw.q_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, lw.k_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, lw.v_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, lw.o_proj);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.q_norm.weight", .{li}), hd, lw.q_norm);
            try add1d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.self_attn.k_norm.weight", .{li}), hd, lw.k_norm);
            try add3d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.mlp_conv.base_kernel", .{li}), 2, 2, d, lw.mlp_conv_base);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, lw.mlp_conv_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, lw.gate_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.mlp.up_proj.weight", .{li}), ff, d, lw.up_proj);
            try add2d(allocator, &owned_names, &tensors, try std.fmt.allocPrint(allocator, "layers.{d}.mlp.down_proj.weight", .{li}), d, ff, lw.down_proj);
        }

        try writeSyntheticSafetensorsFile(allocator, dir, io, "model.safetensors", tensors.items);
    }
}

fn patchHeaderAndRehash(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    new_flags: u32,
) !void {
    var f = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
    defer f.close(io);
    const flen = try f.length(io);
    const buf = try allocator.alloc(u8, @intCast(flen));
    defer allocator.free(buf);
    _ = try f.readPositionalAll(io, buf, 0);

    std.mem.writeInt(u32, buf[8..12], new_flags, .little);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - qio.Q38P_TRAILER_BYTES], &digest, .{});
    @memcpy(buf[buf.len - qio.Q38P_TRAILER_BYTES ..], &digest);
    try f.writePositionalAll(io, buf, 0);
}

// ============================================================================
// Q38VIS-5A: Full All-in-One `.rfrt` Bundle Round-Trip (LLM + Vision hd=72 + DFlash-2)
// ============================================================================

test "Q38VIS-5A: all-in-one .rfrt bundle round-trip (LLM + Vision hd=72 + DFlash-2) F16/F32 & streaming conversion parity with 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    try testing.expectEqual(@as(usize, 512), qio.Q38P_META_BYTES);
    try testing.expectEqual(@as(usize, 640), qio.Q38P_HEADER_BYTES);
    try testing.expectEqual(@as(usize, 0), qio.Q38P_HEADER_BYTES % @as(usize, @intCast(qio.Q38P_ALIGN)));

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
    defer vis_kernels.deinit();
    var df_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer df_kernels.deinit();

    const llm_cfg = try syntheticBundleLlmConfig(allocator);
    var llm_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, llm_cfg, 0xB01D_0001);
    defer llm_host.deinit();

    const vis_meta = syntheticVisionMetaHd72(llm_host.config.hidden_size);
    var vis_host = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, vis_meta, 0xB01D_0002);
    defer vis_host.deinit();

    const df_cfg = syntheticDFlash2Config();
    var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xB01D_0003);
    defer df_host.deinit();

    // Prepare non-square image & CPU Vision oracle
    var img = try makeSyntheticRgbPattern(allocator, 128, 96);
    defer img.deinit();
    var pre = try qwen38.preprocessImageForQwen38(allocator, img.view(), vis_meta, .{
        .min_pixels = 32 * 32,
        .max_pixels = 1024 * 1024,
    });
    defer pre.deinit();
    var vis_cpu = try qwen38.encodePatchesCpu(allocator, &vis_host, &pre);
    defer vis_cpu.deinit();

    // Prepare DFlash-2 CPU oracle + direct target shared embed/lm_head
    var rng = generation.SplitMix64.init(0xB01D_0004);
    const target_embed = try allocator.alloc(f32, df_cfg.vocab_size * df_cfg.hidden_size);
    defer allocator.free(target_embed);
    const target_lm_head = try allocator.alloc(f32, df_cfg.vocab_size * df_cfg.hidden_size);
    defer allocator.free(target_lm_head);
    for (target_embed) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
    for (target_lm_head) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.20);

    var target_embed_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, target_embed, .private);
    defer target_embed_gpu.deinit();
    var target_lm_head_gpu = try qwen38.gdn_metal.MetalLinearWeight.upload(
        allocator,
        &device,
        target_lm_head,
        df_cfg.vocab_size,
        df_cfg.hidden_size,
        .f32,
        .private,
    );
    defer target_lm_head_gpu.deinit();
    const target_shared = dflash2.TargetSharedRef{
        .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
        .lm_head = &target_lm_head_gpu,
    };

    const taps = try allocator.alloc(f32, 4 * df_cfg.fcInDim());
    defer allocator.free(taps);
    for (taps) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.30);

    var df_cpu = try dflash2.DFlash2CpuSession.init(allocator, &df_host);
    defer df_cpu.deinit();
    try df_cpu.ingestTargetContext(taps, 4, false);
    const cpu_draft = try df_cpu.draftStep(7, target_embed, target_lm_head, null, null);

    // Direct I8 reference for F16 -> I8 auto-precision comparison
    var direct_df_i8 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .i8, .private);
    defer direct_df_i8.deinit();
    var direct_i8_sess = try dflash2.DFlash2MetalSession.init(
        allocator,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        &df_kernels,
        &direct_df_i8,
        .{},
    );
    defer direct_i8_sess.deinit();
    try direct_i8_sess.ingestTargetContextHost(taps, 4, false);
    _ = try direct_i8_sess.draftStep(7, target_shared, null, null);
    const direct_i8_hidden = try direct_i8_sess.finalHiddenConst();

    // 1. FP16 Bundle Round-Trip
    {
        const bundle_f16_path = "zig-out/test_q38vis_5a_bundle_f16.rfrt";
        defer Io.Dir.cwd().deleteFile(io, bundle_f16_path) catch {};

        const summary = try qio.saveHostToQ38pBundle(
            allocator,
            io,
            bundle_f16_path,
            &llm_host,
            null,
            null,
            &vis_host,
            &df_host,
            .{},
            .{
                .embed_f16 = true,
                .is_synthetic_fixture = true,
                .use_hint8 = false,
                .vision_f16 = true,
                .drafter_f16 = true,
            },
        );
        try testing.expect(summary.total_bytes > qio.Q38P_HEADER_BYTES + qio.Q38P_TRAILER_BYTES);

        var reader = try qio.Q38pReader.open(allocator, io, bundle_f16_path, true);
        defer reader.deinit();
        try testing.expect(reader.header.hasVision());
        try testing.expect(reader.header.hasDrafter());

        var decoded_cfg = try reader.header.toQwen38Config(allocator, reader.layer_types);
        defer decoded_cfg.deinit();
        try testing.expect(decoded_cfg.vision.isEnabled());
        try testing.expectEqual(vis_meta.depth, decoded_cfg.vision.depth);
        try testing.expectEqual(vis_meta.hidden_size, decoded_cfg.vision.hidden_size);
        try testing.expectEqual(@as(usize, 72), decoded_cfg.vision.headDim());
        try testing.expectEqual(vis_meta.out_hidden_size, decoded_cfg.vision.out_hidden_size);
        try testing.expectEqual(@as(u32, 58), decoded_cfg.vision_start_token_id);
        try testing.expectEqual(@as(u32, 59), decoded_cfg.vision_end_token_id);
        try testing.expectEqual(@as(u32, 60), decoded_cfg.image_token_id);
        try testing.expectEqual(@as(u32, 61), decoded_cfg.video_token_id);
        try testing.expectEqual([3]u32{ 11, 11, 10 }, decoded_cfg.mrope_section);
        try testing.expect(decoded_cfg.mrope_interleaved);

        const decoded_df = reader.header.toDFlash2Config() orelse return error.InvalidConfig;
        try testing.expectEqual(df_cfg.vocab_size, decoded_df.vocab_size);
        try testing.expectEqual(df_cfg.hidden_size, decoded_df.hidden_size);
        try testing.expectEqual(df_cfg.intermediate_size, decoded_df.intermediate_size);
        try testing.expectEqual(df_cfg.num_hidden_layers, decoded_df.num_hidden_layers);
        try testing.expectEqual(df_cfg.block_size, decoded_df.block_size);
        try testing.expectEqual(df_cfg.selector_rank, decoded_df.selector_rank);
        try testing.expectEqual(df_cfg.selector_top_k, decoded_df.selector_top_k);
        try testing.expectEqual(df_cfg.num_target_taps, decoded_df.num_target_taps);
        try testing.expectEqualSlices(usize, df_cfg.targetLayers(), decoded_df.targetLayers());

        // Load F16 bundle with drafter_precision = .f32 -> verify Vision F16 (cos >= 0.9999) + DFlash-2 vs CPU (<= 1e-3)
        var loaded_f32_df = try qio.loadQ38pToMetal(allocator, io, &device, bundle_f16_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = true,
            .load_drafter = true,
            .drafter_precision = .f32,
        });
        defer loaded_f32_df.deinit();

        try testing.expect(loaded_f32_df.vision_weights != null);
        try testing.expect(loaded_f32_df.dflash2_weights != null);
        try testing.expect(loaded_f32_df.dflash2_config != null);
        try testing.expectEqual(qwen38.vision.Qwen38VisionWeightPrecision.f16, loaded_f32_df.vision_weights.?.precision);

        var vis_gpu_f16 = try qwen38.encodePatchesMetal(
            allocator,
            &device,
            &photon_kernels,
            &vis_kernels,
            &loaded_f32_df.vision_weights.?,
            &pre,
        );
        defer vis_gpu_f16.deinit();
        try testing.expect(cosineSimilarity(vis_cpu.embeddings, vis_gpu_f16.embeddings) >= 0.9999);

        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &df_kernels,
            &loaded_f32_df.dflash2_weights.?,
            .{},
        );
        defer df_sess.deinit();
        try df_sess.ingestTargetContextHost(taps, 4, false);
        const gpu_draft_f16 = try df_sess.draftStep(7, target_shared, null, null);
        try testing.expect(maxAbsDiff(df_cpu.final_hidden, try df_sess.finalHiddenConst()) <= 1e-3);
        try testing.expectEqualSlices(u32, cpu_draft.slice(), gpu_draft_f16.slice());

        // Load F16 bundle with default auto-precision (.i8) -> verify high-cosine parity vs direct FP32->i8 weights
        var loaded_i8_df = try qio.loadQ38pToMetal(allocator, io, &device, bundle_f16_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = true,
        });
        defer loaded_i8_df.deinit();
        try testing.expectEqual(qwen38.WeightPrecision.i8, loaded_i8_df.dflash2_weights.?.precision);

        var df_i8_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &df_kernels,
            &loaded_i8_df.dflash2_weights.?,
            .{},
        );
        defer df_i8_sess.deinit();
        try df_i8_sess.ingestTargetContextHost(taps, 4, false);
        _ = try df_i8_sess.draftStep(7, target_shared, null, null);
        try testing.expect(cosineSimilarity(direct_i8_hidden, try df_i8_sess.finalHiddenConst()) >= 0.9999);
    }

    // 2. FP32 Bundle Round-Trip (exact <= 1e-4 parity for BOTH Vision hd=72 AND DFlash-2 F32 + I8!)
    {
        const bundle_f32_path = "zig-out/test_q38vis_5a_bundle_f32.rfrt";
        defer Io.Dir.cwd().deleteFile(io, bundle_f32_path) catch {};

        _ = try qio.saveHostToQ38pBundle(
            allocator,
            io,
            bundle_f32_path,
            &llm_host,
            null,
            null,
            &vis_host,
            &df_host,
            .{},
            .{
                .embed_f16 = false,
                .is_synthetic_fixture = true,
                .use_hint8 = false,
                .vision_f16 = false,
                .drafter_f16 = false,
            },
        );

        var loaded = try qio.loadQ38pToMetal(allocator, io, &device, bundle_f32_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = true,
            .load_drafter = true,
        });
        defer loaded.deinit();

        try testing.expectEqual(qwen38.vision.Qwen38VisionWeightPrecision.f32, loaded.vision_weights.?.precision);
        try testing.expectEqual(qwen38.WeightPrecision.f32, loaded.dflash2_weights.?.precision);

        var vis_gpu_f32 = try qwen38.encodePatchesMetal(
            allocator,
            &device,
            &photon_kernels,
            &vis_kernels,
            &loaded.vision_weights.?,
            &pre,
        );
        defer vis_gpu_f32.deinit();
        try testing.expect(maxAbsDiff(vis_cpu.embeddings, vis_gpu_f32.embeddings) <= 1e-4);

        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &df_kernels,
            &loaded.dflash2_weights.?,
            .{},
        );
        defer df_sess.deinit();
        try df_sess.ingestTargetContextHost(taps, 4, false);
        const gpu_draft = try df_sess.draftStep(7, target_shared, null, null);
        try testing.expect(maxAbsDiff(df_cpu.final_hidden, try df_sess.finalHiddenConst()) <= 1e-4);
        try testing.expectEqualSlices(u32, cpu_draft.slice(), gpu_draft.slice());

        // Exact I8 round-trip identity from FP32 bundle (proves streaming I8 quantizer matches uploadFromHost!)
        var loaded_i8_exact = try qio.loadQ38pToMetal(allocator, io, &device, bundle_f32_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = true,
            .drafter_precision = .i8,
        });
        defer loaded_i8_exact.deinit();
        var df_i8_exact_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &df_kernels,
            &loaded_i8_exact.dflash2_weights.?,
            .{},
        );
        defer df_i8_exact_sess.deinit();
        try df_i8_exact_sess.ingestTargetContextHost(taps, 4, false);
        _ = try df_i8_exact_sess.draftStep(7, target_shared, null, null);
        try testing.expect(maxAbsDiff(direct_i8_hidden, try df_i8_exact_sess.finalHiddenConst()) <= 1e-4);
    }

    // 3. Streaming HF `convertQwen38Streaming` end-to-end with embedded Vision + `--draft-dir`
    {
        const teacher_dir = "zig-out/test_q38vis_5a_hf_teacher";
        const draft_dir = "zig-out/test_q38vis_5a_hf_draft";
        const out_rfrt = "zig-out/test_q38vis_5a_converted.rfrt";
        defer {
            Io.Dir.cwd().deleteFile(io, out_rfrt) catch {};
            Io.Dir.cwd().deleteTree(io, teacher_dir) catch {};
            Io.Dir.cwd().deleteTree(io, draft_dir) catch {};
        }

        try writeSyntheticHfBundleDirs(allocator, io, teacher_dir, draft_dir, &llm_host, &vis_host, &df_host, false);

        const rep = try qwen38.convertQwen38Streaming(
            allocator,
            io,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            teacher_dir,
            out_rfrt,
            .{
                .calib_tokens = 0,
                .coarse_layers = 1,
                .swa_window = 8,
                .coarse_chunk_size = 4,
                .prefix_len = 2,
                .embed_f16 = true,
                .include_coarse_enc_layers = false,
                .is_synthetic_fixture = true,
                .include_vision = true,
                .draft_dir = draft_dir,
                .use_hint8 = false,
                .log_progress = false,
            },
        );
        try testing.expect(rep.embedded_vision);
        try testing.expectEqual(@as(usize, 9 + 12 * vis_meta.depth), rep.vision_tensors);
        try testing.expect(rep.vision_bytes > 0);
        try testing.expect(rep.embedded_drafter);
        try testing.expectEqual(df_cfg.expectedTensorCount(), rep.drafter_tensors);
        try testing.expect(rep.drafter_bytes > 0);

        var loaded = try qio.loadQ38pToMetal(allocator, io, &device, out_rfrt, .{
            .verify_checksum = true,
            .load_hybrid_coarse = true,
            .load_mtp = false,
            .load_vision = true,
            .load_drafter = true,
            .drafter_precision = .f32,
        });
        defer loaded.deinit();

        try testing.expect(loaded.header.hasVision());
        try testing.expect(loaded.header.hasDrafter());

        var vis_gpu = try qwen38.encodePatchesMetal(
            allocator,
            &device,
            &photon_kernels,
            &vis_kernels,
            &loaded.vision_weights.?,
            &pre,
        );
        defer vis_gpu.deinit();
        try testing.expect(cosineSimilarity(vis_cpu.embeddings, vis_gpu.embeddings) >= 0.9999);

        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &df_kernels,
            &loaded.dflash2_weights.?,
            .{},
        );
        defer df_sess.deinit();
        try df_sess.ingestTargetContextHost(taps, 4, false);
        const conv_draft = try df_sess.draftStep(7, target_shared, null, null);
        try testing.expect(maxAbsDiff(df_cpu.final_hidden, try df_sess.finalHiddenConst()) <= 1e-3);
        try testing.expectEqualSlices(u32, cpu_draft.slice(), conv_draft.slice());

        // Missing required vision tensor must fail explicitly!
        const bad_teacher_dir = "zig-out/test_q38vis_5a_hf_bad_vis";
        const bad_out_rfrt = "zig-out/test_q38vis_5a_bad_vis.rfrt";
        defer {
            Io.Dir.cwd().deleteFile(io, bad_out_rfrt) catch {};
            Io.Dir.cwd().deleteTree(io, bad_teacher_dir) catch {};
        }
        try writeSyntheticHfBundleDirs(allocator, io, bad_teacher_dir, draft_dir, &llm_host, &vis_host, &df_host, true);
        try testing.expectError(
            error.MissingTensor,
            qwen38.convertQwen38Streaming(
                allocator,
                io,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                bad_teacher_dir,
                bad_out_rfrt,
                .{
                    .calib_tokens = 0,
                    .coarse_layers = 1,
                    .swa_window = 8,
                    .coarse_chunk_size = 4,
                    .prefix_len = 2,
                    .include_coarse_enc_layers = false,
                    .is_synthetic_fixture = true,
                    .include_vision = true,
                    .use_hint8 = false,
                    .log_progress = false,
                },
            ),
        );
    }
}

// ============================================================================
// Q38VIS-5B: Strict Anti-Spoofing Negative Tests (Vision & DFlash-2 Flags vs Tensors)
// ============================================================================

test "Q38VIS-5B: anti-spoofing rejects mismatched FLAG_Q38P_HAS_VISION and FLAG_Q38P_HAS_DRAFTER with CorruptHeader" {
    const allocator = testing.allocator;
    const io = testing.io;

    const llm_cfg = try syntheticBundleLlmConfig(allocator);
    var llm_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, llm_cfg, 0xB01D_5B01);
    defer llm_host.deinit();

    const vis_meta = syntheticVisionMetaHd72(llm_host.config.hidden_size);
    var vis_host = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, vis_meta, 0xB01D_5B02);
    defer vis_host.deinit();

    const df_cfg = syntheticDFlash2Config();
    var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xB01D_5B03);
    defer df_host.deinit();

    // Case 1a: FLAG_Q38P_HAS_VISION set with valid vision metadata, but ZERO `model.visual.*` tensors
    {
        const p = "zig-out/test_q38vis_5b_vis_flag_no_tensors.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, p, &llm_host.config, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_HAS_VISION, &.{});
        defer w.deinit();
        try w.addTensorSpec("dummy", .f32, &.{4});
        try w.beginData();
        const z: [4]f32 = .{ 1, 2, 3, 4 };
        try w.writeF32Tensor("dummy", &z);
        _ = try w.finish();

        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p, true));
    }

    // Case 1b: FLAG_Q38P_HAS_VISION patched onto text-only checkpoint (zeroed vision metadata + zero tensors)
    {
        const p = "zig-out/test_q38vis_5b_vis_flag_patched.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p) catch {};
        _ = try qio.saveHostToQ38p(allocator, io, p, &llm_host, null, null, .{}, .{
            .is_synthetic_fixture = true,
            .use_hint8 = false,
        });
        try patchHeaderAndRehash(allocator, io, p, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_EMBED_F16 | qio.FLAG_Q38P_HAS_VISION);
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p, true));
    }

    // Case 2: `model.visual.*` tensors present, but FLAG_Q38P_HAS_VISION cleared!
    {
        const p = "zig-out/test_q38vis_5b_vis_tensors_no_flag.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p) catch {};
        _ = try qio.saveHostToQ38pBundle(allocator, io, p, &llm_host, null, null, &vis_host, null, .{}, .{
            .is_synthetic_fixture = true,
            .use_hint8 = false,
            .vision_f16 = true,
        });
        // Clear FLAG_Q38P_HAS_VISION and recompute valid SHA-256
        try patchHeaderAndRehash(allocator, io, p, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_EMBED_F16);
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p, true));
    }

    // Case 3a: FLAG_Q38P_HAS_DRAFTER set with valid drafter metadata, but ZERO `dflash2.*` tensors
    {
        const p = "zig-out/test_q38vis_5b_df_flag_no_tensors.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, p, &llm_host.config, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE, &.{});
        defer w.deinit();
        try w.setDFlash2Config(df_cfg);
        try w.addTensorSpec("dummy", .f32, &.{4});
        try w.beginData();
        const z: [4]f32 = .{ 1, 2, 3, 4 };
        try w.writeF32Tensor("dummy", &z);
        _ = try w.finish();

        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p, true));
    }

    // Case 3b: FLAG_Q38P_HAS_DRAFTER patched onto text-only checkpoint (zeroed drafter metadata + zero tensors)
    {
        const p = "zig-out/test_q38vis_5b_df_flag_patched.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p) catch {};
        _ = try qio.saveHostToQ38p(allocator, io, p, &llm_host, null, null, .{}, .{
            .is_synthetic_fixture = true,
            .use_hint8 = false,
        });
        try patchHeaderAndRehash(allocator, io, p, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_EMBED_F16 | qio.FLAG_Q38P_HAS_DRAFTER);
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p, true));
    }

    // Case 4: `dflash2.*` tensors present, but FLAG_Q38P_HAS_DRAFTER cleared!
    {
        const p = "zig-out/test_q38vis_5b_df_tensors_no_flag.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p) catch {};
        _ = try qio.saveHostToQ38pBundle(allocator, io, p, &llm_host, null, null, null, &df_host, .{}, .{
            .is_synthetic_fixture = true,
            .use_hint8 = false,
            .drafter_f16 = true,
        });
        // Clear FLAG_Q38P_HAS_DRAFTER and recompute valid SHA-256
        try patchHeaderAndRehash(allocator, io, p, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_EMBED_F16);
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p, true));
    }

    // Case 5: Partial / extra spoofed `model.visual.*` tensor count rejected by `Q38pReader.open`
    {
        // Partial (only 1 vision tensor when 9 + 12*depth expected)
        const p_partial = "zig-out/test_q38vis_5b_vis_partial.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p_partial) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, p_partial, &llm_host.config, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_HAS_VISION, &.{});
        defer w.deinit();
        try w.addTensorSpec("model.visual.patch_embed.proj.bias", .f32, &.{vis_meta.hidden_size});
        try w.beginData();
        const zeros = try allocator.alloc(f32, vis_meta.hidden_size);
        defer allocator.free(zeros);
        @memset(zeros, 0.0);
        try w.writeF32Tensor("model.visual.patch_embed.proj.bias", zeros);
        _ = try w.finish();
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p_partial, true));
    }
    {
        // Extra spoofed `model.visual.extra` tensor appended on top of valid vision tensors
        const p_extra = "zig-out/test_q38vis_5b_vis_extra.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p_extra) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, p_extra, &llm_host.config, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_HAS_VISION, &.{});
        defer w.deinit();
        try qio.registerVisionSpecs(&w, vis_meta, .f16);
        try w.addTensorSpec("model.visual.extra_spoof", .f32, &.{4});
        try w.beginData();
        for (w.entries.items) |*e| {
            const z = try allocator.alloc(u8, @intCast(e.byte_len));
            defer allocator.free(z);
            @memset(z, 0);
            try w.writeTensorBytes(e.name(), z);
        }
        _ = try w.finish();
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p_extra, true));
    }

    // Case 6: Partial / extra spoofed `dflash2.*` tensor count rejected by `Q38pReader.open`
    {
        const p_partial = "zig-out/test_q38vis_5b_df_partial.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p_partial) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, p_partial, &llm_host.config, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE, &.{});
        defer w.deinit();
        try w.setDFlash2Config(df_cfg);
        try w.addTensorSpec("dflash2.norm.weight", .f32, &.{df_cfg.hidden_size});
        try w.beginData();
        const zeros = try allocator.alloc(f32, df_cfg.hidden_size);
        defer allocator.free(zeros);
        @memset(zeros, 0.0);
        try w.writeF32Tensor("dflash2.norm.weight", zeros);
        _ = try w.finish();
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p_partial, true));
    }
    {
        const p_extra = "zig-out/test_q38vis_5b_df_extra.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p_extra) catch {};
        var w = try qio.Q38pStreamWriter.create(allocator, io, p_extra, &llm_host.config, .{}, qio.FLAG_Q38P_SYNTHETIC_FIXTURE, &.{});
        defer w.deinit();
        try w.setDFlash2Config(df_cfg);
        try qio.registerDFlash2Specs(&w, df_cfg, .f16);
        try w.addTensorSpec("dflash2.extra_spoof", .f32, &.{4});
        try w.beginData();
        for (w.entries.items) |*e| {
            const z = try allocator.alloc(u8, @intCast(e.byte_len));
            defer allocator.free(z);
            @memset(z, 0);
            try w.writeTensorBytes(e.name(), z);
        }
        _ = try w.finish();
        try testing.expectError(error.CorruptHeader, qio.Q38pReader.open(allocator, io, p_extra, true));
    }

    // Case 7: Invalid DFlash-2 header consistency (hidden_size, num_target_layers, OOB tap layer id)
    {
        const base_hdr = qio.Q38pHeader{
            .flags = qio.FLAG_Q38P_SYNTHETIC_FIXTURE | qio.FLAG_Q38P_HAS_DRAFTER,
            .vocab_size = 64,
            .hidden_size = 32,
            .intermediate_size = 64,
            .num_hidden_layers = 2,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 256,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .attn_output_gate = 1,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 8,
            .linear_value_head_dim = 8,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .mtp_num_hidden_layers = 0,
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 8,
            .indexer_heads = 2,
            .coarse_kv_precision = 0,
            .num_tensors = 0,
            .selected_coarse_count = 0,
            .dflash2_hidden_size = 32,
            .dflash2_intermediate_size = 64,
            .dflash2_num_hidden_layers = 2,
            .dflash2_num_attention_heads = 4,
            .dflash2_num_key_value_heads = 2,
            .dflash2_head_dim = 16,
            .dflash2_rms_norm_eps = 1e-6,
            .dflash2_rope_theta = 10_000_000.0,
            .dflash2_sliding_window = 8,
            .dflash2_num_target_layers = 2,
            .dflash2_block_size = 8,
            .dflash2_conv_group_size = 16,
            .dflash2_conv_kernel_size = 2,
            .dflash2_mask_token_id = 63,
            .dflash2_selector_rank = 16,
            .dflash2_selector_top_k = 8,
            .dflash2_num_target_taps = 2,
            .dflash2_target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
            .table_offset = qio.Q38P_HEADER_BYTES + 64,
            .data_offset = qio.Q38P_HEADER_BYTES + 64,
            .total_data_bytes = 0,
        };
        const ok_raw = base_hdr.encode();
        _ = try qio.Q38pHeader.decode(&ok_raw);

        var bad_h = base_hdr;
        bad_h.dflash2_hidden_size = 64;
        const raw_h = bad_h.encode();
        try testing.expectError(error.CorruptHeader, qio.Q38pHeader.decode(&raw_h));

        var bad_nl = base_hdr;
        bad_nl.dflash2_num_target_layers = 4;
        const raw_nl = bad_nl.encode();
        try testing.expectError(error.CorruptHeader, qio.Q38pHeader.decode(&raw_nl));

        var bad_tap = base_hdr;
        bad_tap.dflash2_target_layer_ids[1] = 2; // >= num_hidden_layers (2)!
        const raw_tap = bad_tap.encode();
        try testing.expectError(error.CorruptHeader, qio.Q38pHeader.decode(&raw_tap));
    }

    // Case 8: Non-finite FP16 conversion rejection (`NaN`, `+inf`, `-inf` -> `error.NonFiniteWeight`)
    {
        var out_bits: [2]u16 = undefined;
        try testing.expectError(error.NonFiniteWeight, qio.f32SliceToF16Bits(&.{ 1.0, std.math.nan(f32) }, &out_bits));
        try testing.expectError(error.NonFiniteWeight, qio.f32SliceToF16Bits(&.{ 1.0, std.math.inf(f32) }, &out_bits));
        try testing.expectError(error.NonFiniteWeight, qio.f32SliceToF16Bits(&.{ -std.math.inf(f32), 0.0 }, &out_bits));

        // Finite out-of-range magnitudes still clamp cleanly to [-65504.0, 65504.0]
        try qio.f32SliceToF16Bits(&.{ 100_000.0, -100_000.0 }, &out_bits);
        try testing.expectEqual(@as(f16, 65504.0), @as(f16, @bitCast(out_bits[0])));
        try testing.expectEqual(@as(f16, -65504.0), @as(f16, @bitCast(out_bits[1])));

        // End-to-end save rejects NaN inside vision weights
        const saved_val = vis_host.patch_embed_weight[0];
        vis_host.patch_embed_weight[0] = std.math.nan(f32);
        defer vis_host.patch_embed_weight[0] = saved_val;
        const p_nan = "zig-out/test_q38vis_5b_nan_vis.rfrt";
        defer Io.Dir.cwd().deleteFile(io, p_nan) catch {};
        try testing.expectError(
            error.NonFiniteWeight,
            qio.saveHostToQ38pBundle(allocator, io, p_nan, &llm_host, null, null, &vis_host, null, .{}, .{
                .is_synthetic_fixture = true,
                .use_hint8 = false,
                .vision_f16 = true,
            }),
        );
    }
}

// ============================================================================
// Q38VIS-5C: Selective Skipping (`load_vision = false`, `load_drafter = false`)
// ============================================================================

test "Q38VIS-5C: LoadQ38pOptions skips vision and drafter cleanly (null, zero leaked Metal buffers)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }

    const llm_cfg = try syntheticBundleLlmConfig(allocator);
    var llm_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, llm_cfg, 0xB01D_5C01);
    defer llm_host.deinit();

    const vis_meta = syntheticVisionMetaHd72(llm_host.config.hidden_size);
    var vis_host = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, vis_meta, 0xB01D_5C02);
    defer vis_host.deinit();

    const df_cfg = syntheticDFlash2Config();
    var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xB01D_5C03);
    defer df_host.deinit();

    const bundle_path = "zig-out/test_q38vis_5c_selective.rfrt";
    defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};

    _ = try qio.saveHostToQ38pBundle(allocator, io, bundle_path, &llm_host, null, null, &vis_host, &df_host, .{}, .{
        .embed_f16 = true,
        .is_synthetic_fixture = true,
        .use_hint8 = false,
        .vision_f16 = true,
        .drafter_f16 = true,
    });

    // 1. Skip BOTH vision & drafter
    {
        var loaded = try qio.loadQ38pToMetal(allocator, io, &device, bundle_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = false,
        });
        defer loaded.deinit();

        try testing.expect(loaded.header.hasVision());
        try testing.expect(loaded.header.hasDrafter());
        try testing.expect(loaded.vision_weights == null);
        try testing.expect(loaded.dflash2_weights == null);
        try testing.expect(loaded.dflash2_config == null);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);

    // 2. Load ONLY vision (skip drafter)
    {
        var loaded = try qio.loadQ38pToMetal(allocator, io, &device, bundle_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = true,
            .load_drafter = false,
        });
        defer loaded.deinit();

        try testing.expect(loaded.vision_weights != null);
        try testing.expect(loaded.dflash2_weights == null);
        try testing.expect(loaded.dflash2_config == null);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);

    // 3. Load ONLY drafter (skip vision)
    {
        var loaded = try qio.loadQ38pToMetal(allocator, io, &device, bundle_path, .{
            .verify_checksum = true,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = true,
        });
        defer loaded.deinit();

        try testing.expect(loaded.vision_weights == null);
        try testing.expect(loaded.dflash2_weights != null);
        try testing.expect(loaded.dflash2_config != null);
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn expectSharedPrivateBufferBytesEqual(
    device: *metal.Device,
    shared_buf: *const metal.Buffer,
    private_buf: *const metal.Buffer,
) !void {
    try testing.expectEqual(metal.StorageMode.shared, shared_buf.storage_mode);
    try testing.expectEqual(metal.StorageMode.private, private_buf.storage_mode);
    try testing.expectEqual(private_buf.logical_bytes, shared_buf.logical_bytes);

    const n: usize = @intCast(private_buf.logical_bytes);
    var readback = try device.allocShared(n);
    defer readback.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(private_buf, 0, &readback, 0, private_buf.logical_bytes);
    _ = try cmd.commitAndWait(null, "test_fast_load_readback");

    const a = try shared_buf.asBytesConst();
    const b = try readback.asBytesConst();
    try testing.expectEqualSlices(u8, b, a);
}

fn expectLinearI8BuffersEqual(
    device: *metal.Device,
    shared_w: *const qwen38.gdn_metal.MetalLinearWeight,
    private_w: *const qwen38.gdn_metal.MetalLinearWeight,
) !void {
    try expectSharedPrivateBufferBytesEqual(device, &shared_w.i8.weights, &private_w.i8.weights);
    try expectSharedPrivateBufferBytesEqual(device, &shared_w.i8.scales, &private_w.i8.scales);
}

fn syntheticHint8BundleLlmConfig(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const lt = try allocator.alloc(qwen38.LayerType, 2);
    lt[0] = .linear_attention;
    lt[1] = .full_attention;
    return .{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 256,
        .intermediate_size = 256,
        .num_hidden_layers = 2,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 256,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .attn_output_gate = true,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = 4,
        .linear_num_value_heads = 8,
        .linear_key_head_dim = 32,
        .linear_value_head_dim = 32,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = lt,
        .mtp_num_hidden_layers = 1,
        .vision = syntheticVisionMetaHd72(256),
        .vision_start_token_id = 58,
        .vision_end_token_id = 59,
        .image_token_id = 60,
        .video_token_id = 61,
        .mrope_section = .{ 11, 11, 10 },
        .mrope_interleaved = true,
    };
}

fn syntheticDFlash2Config256() dflash2.DFlash2Config {
    return .{
        .vocab_size = 64,
        .hidden_size = 256,
        .intermediate_size = 256,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .sliding_window = 8,
        .num_target_layers = 2,
        .block_size = 8,
        .conv_group_size = 32,
        .conv_kernel_size = 2,
        .mask_token_id = 63,
        .selector_rank = 16,
        .selector_top_k = 8,
        .num_target_taps = 2,
        .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
    };
}

// ============================================================================
// FAST-LOAD-1: Parallel .shared loadQ38pToMetal Bit-Identity & CLI Checksum Flags
// ============================================================================

test "FAST-LOAD-1: parallel .shared loadQ38pToMetal is 0.0 bit-identical to .private on full HINT8 + Coarse + MTP + Vision + DFlash-2 bundle with 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;
    const cli = refract.cli;

    // 1. CLI checksum flags: default off (fast boot), opt-in `--verify-checksum`, no obsolete `--skip-checksum`.
    {
        const s_def = try cli.parseArgs(&.{ "serve", "--model", "m.rfrt" });
        try testing.expect(!s_def.serve.verify_checksum);
        const s_ver = try cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--verify-checksum" });
        try testing.expect(s_ver.serve.verify_checksum);
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--skip-checksum" }));

        const g_def = try cli.parseArgs(&.{ "generate-qwen38", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi" });
        try testing.expect(!g_def.generate_qwen38.verify_checksum);
        const g_ver = try cli.parseArgs(&.{ "generate-qwen38", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--verify-checksum" });
        try testing.expect(g_ver.generate_qwen38.verify_checksum);
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "generate-qwen38", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--skip-checksum" }));

        const b_def = try cli.parseArgs(&.{ "bench-qwen38", "--model", "m.rfrt", "--tokenizer", "t.json" });
        try testing.expect(!b_def.bench_qwen38.verify_checksum);
        const b_ver = try cli.parseArgs(&.{ "bench-qwen38", "--model", "m.rfrt", "--tokenizer", "t.json", "--verify-checksum" });
        try testing.expect(b_ver.bench_qwen38.verify_checksum);
        try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "bench-qwen38", "--model", "m.rfrt", "--tokenizer", "t.json", "--skip-checksum" }));
    }

    // 2. Default LoadQ38pOptions.storage_mode must be `.shared`.
    const default_opts: qio.LoadQ38pOptions = .{};
    try testing.expectEqual(metal.StorageMode.shared, default_opts.storage_mode);

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
    defer vis_kernels.deinit();
    var df_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer df_kernels.deinit();

    const llm_cfg = try syntheticHint8BundleLlmConfig(allocator);
    try testing.expect(qio.canUseHint8Backbone(&llm_cfg));
    var llm_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, llm_cfg, 0xFA57_0001);
    defer llm_host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 8,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, llm_host.config.hidden_size, hcfg, 0xFA57_0002);
    defer coarse_host.deinit();

    var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &llm_host.config, 0xFA57_0003);
    defer mtp_host.deinit();

    const vis_meta = syntheticVisionMetaHd72(llm_host.config.hidden_size);
    var vis_host = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, vis_meta, 0xFA57_0004);
    defer vis_host.deinit();

    const df_cfg = syntheticDFlash2Config256();
    var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xFA57_0005);
    defer df_host.deinit();

    const bundle_path = "zig-out/test_fast_load_full_bundle.rfrt";
    defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};

    _ = try qio.saveHostToQ38pBundle(
        allocator,
        io,
        bundle_path,
        &llm_host,
        &coarse_host,
        &mtp_host,
        &vis_host,
        &df_host,
        hcfg,
        .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
            .use_hint8 = true,
            .vision_f16 = true,
            .drafter_f16 = true,
        },
    );

    // Load via default parallel `.shared` path and explicit `.private` path.
    var loaded_shared = try qio.loadQ38pToMetal(allocator, io, &device, bundle_path, .{
        .verify_checksum = true,
        .load_hybrid_coarse = true,
        .load_mtp = true,
        .load_vision = true,
        .load_drafter = true,
    });
    defer loaded_shared.deinit();

    var loaded_private = try qio.loadQ38pToMetal(allocator, io, &device, bundle_path, .{
        .verify_checksum = true,
        .load_hybrid_coarse = true,
        .load_mtp = true,
        .load_vision = true,
        .load_drafter = true,
        .storage_mode = .private,
    });
    defer loaded_private.deinit();

    // Verify raw buffer byte-for-byte identity across backbone, HINT8 banks, coarse, MTP, and vision.
    try expectSharedPrivateBufferBytesEqual(&device, &loaded_shared.weights.embed_tokens, &loaded_private.weights.embed_tokens);
    try expectSharedPrivateBufferBytesEqual(&device, &loaded_shared.weights.final_norm, &loaded_private.weights.final_norm);
    try expectLinearI8BuffersEqual(&device, &loaded_shared.weights.lm_head.?, &loaded_private.weights.lm_head.?);

    try testing.expect(loaded_shared.weights.w8a8_prefill != null);
    try testing.expect(loaded_private.weights.w8a8_prefill != null);
    const sh_banks = loaded_shared.weights.w8a8_prefill.?.banks;
    const pr_banks = loaded_private.weights.w8a8_prefill.?.banks;
    try testing.expectEqual(pr_banks.len, sh_banks.len);
    for (sh_banks, pr_banks) |*sb, *pb| {
        switch (sb.*) {
            .linear_attention => |*sl| {
                const pl = &pb.linear_attention;
                try expectSharedPrivateBufferBytesEqual(&device, &sl.in_proj_bank.weights, &pl.in_proj_bank.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.in_proj_bank.scales, &pl.in_proj_bank.scales);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.out_proj.weights, &pl.out_proj.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.out_proj.scales, &pl.out_proj.scales);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.mlp_gate_up_bank.weights, &pl.mlp_gate_up_bank.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.mlp_gate_up_bank.scales, &pl.mlp_gate_up_bank.scales);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.mlp_down.weights, &pl.mlp_down.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sl.mlp_down.scales, &pl.mlp_down.scales);
            },
            .full_attention => |*sf| {
                const pf = &pb.full_attention;
                try expectSharedPrivateBufferBytesEqual(&device, &sf.qkv_bank.weights, &pf.qkv_bank.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.qkv_bank.scales, &pf.qkv_bank.scales);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.o_proj.weights, &pf.o_proj.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.o_proj.scales, &pf.o_proj.scales);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.mlp_gate_up_bank.weights, &pf.mlp_gate_up_bank.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.mlp_gate_up_bank.scales, &pf.mlp_gate_up_bank.scales);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.mlp_down.weights, &pf.mlp_down.weights);
                try expectSharedPrivateBufferBytesEqual(&device, &sf.mlp_down.scales, &pf.mlp_down.scales);
            },
        }
    }

    const sh_c = &loaded_shared.coarse_weights.?;
    const pr_c = &loaded_private.coarse_weights.?;
    try expectLinearI8BuffersEqual(&device, &sh_c.converter_w, &pr_c.converter_w);
    try expectSharedPrivateBufferBytesEqual(&device, &sh_c.converter_b, &pr_c.converter_b);
    try expectSharedPrivateBufferBytesEqual(&device, &sh_c.enc_norm, &pr_c.enc_norm);
    try expectLinearI8BuffersEqual(&device, &sh_c.enc_proj, &pr_c.enc_proj);
    try expectSharedPrivateBufferBytesEqual(&device, &sh_c.idx_w_q, &pr_c.idx_w_q);
    try expectSharedPrivateBufferBytesEqual(&device, &sh_c.idx_w_k, &pr_c.idx_w_k);
    try expectSharedPrivateBufferBytesEqual(&device, &sh_c.idx_w_head, &pr_c.idx_w_head);

    const sh_m = &loaded_shared.mtp_weights.?;
    const pr_m = &loaded_private.mtp_weights.?;
    try expectSharedPrivateBufferBytesEqual(&device, &sh_m.pre_fc_norm_embedding, &pr_m.pre_fc_norm_embedding);
    try expectLinearI8BuffersEqual(&device, &sh_m.fc, &pr_m.fc);
    try expectLinearI8BuffersEqual(&device, &sh_m.layer0.q_proj, &pr_m.layer0.q_proj);
    try expectLinearI8BuffersEqual(&device, &sh_m.layer0.mlp_down, &pr_m.layer0.mlp_down);

    try expectSharedPrivateBufferBytesEqual(&device, &loaded_shared.vision_weights.?.buf.?, &loaded_private.vision_weights.?.buf.?);

    // Forward pass bit-identity: LLM Hybrid PHOTON prefill + decode logits.
    {
        var sh_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &loaded_shared.weights,
            &loaded_shared.coarse_weights.?,
            loaded_shared.hcfg,
            64,
            4,
        );
        defer sh_sess.deinit();

        var pr_sess = try qwen38.Qwen38HybridPhotonSession.initDirect(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &loaded_private.weights,
            &loaded_private.coarse_weights.?,
            loaded_private.hcfg,
            64,
            4,
        );
        defer pr_sess.deinit();

        const prompt = [_]u32{ 1, 5, 12, 7, 3 };
        const sh_logits0 = try sh_sess.prefill(&prompt);
        const pr_logits0 = try pr_sess.prefill(&prompt);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(sh_logits0, pr_logits0));

        const sh_logits1 = try sh_sess.decodeStep(9);
        const pr_logits1 = try pr_sess.decodeStep(9);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(sh_logits1, pr_logits1));
    }

    // Forward pass bit-identity: Vision tower.
    {
        var img = try makeSyntheticRgbPattern(allocator, 128, 96);
        defer img.deinit();
        var pre = try qwen38.preprocessImageForQwen38(allocator, img.view(), vis_meta, .{
            .min_pixels = 32 * 32,
            .max_pixels = 1024 * 1024,
        });
        defer pre.deinit();

        var sh_vis = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &loaded_shared.vision_weights.?, &pre);
        defer sh_vis.deinit();
        var pr_vis = try qwen38.encodePatchesMetal(allocator, &device, &photon_kernels, &vis_kernels, &loaded_private.vision_weights.?, &pre);
        defer pr_vis.deinit();
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(sh_vis.embeddings, pr_vis.embeddings));
    }

    // Forward pass bit-identity: DFlash-2 drafter.
    {
        var rng = generation.SplitMix64.init(0xFA57_0006);
        const taps = try allocator.alloc(f32, 4 * df_cfg.fcInDim());
        defer allocator.free(taps);
        for (taps) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);

        const sh_target = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f16 = metal.BufferSlice.whole(&loaded_shared.weights.embed_tokens) },
            .lm_head = &loaded_shared.weights.lm_head.?,
        };
        const pr_target = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f16 = metal.BufferSlice.whole(&loaded_private.weights.embed_tokens) },
            .lm_head = &loaded_private.weights.lm_head.?,
        };

        var sh_df = try dflash2.DFlash2MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &df_kernels, &loaded_shared.dflash2_weights.?, .{});
        defer sh_df.deinit();
        var pr_df = try dflash2.DFlash2MetalSession.init(allocator, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &df_kernels, &loaded_private.dflash2_weights.?, .{});
        defer pr_df.deinit();

        try sh_df.ingestTargetContextHost(taps, 4, false);
        try pr_df.ingestTargetContextHost(taps, 4, false);
        const sh_draft = try sh_df.draftStep(7, sh_target, null, null);
        const pr_draft = try pr_df.draftStep(7, pr_target, null, null);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(try sh_df.finalHiddenConst(), try pr_df.finalHiddenConst()));
        try testing.expectEqualSlices(u32, pr_draft.slice(), sh_draft.slice());
    }
}

// ============================================================================
// FAST-LOAD-2: StorageMode.shared vs .private GEMV Bandwidth Parity Micro-Check
// ============================================================================

test "FAST-LOAD-2: StorageMode.shared HINT8 GEMV bandwidth matches .private on Apple Silicon unified memory" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    // Qwen3.8-27B MLP projection shape (17408 x 5120 = 89.1 MiB weights, well beyond L2 cache).
    const n: usize = 17408;
    const k: usize = 5120;
    const num_blocks: usize = k / metal.int8_kernels.w8a8_hadamard_block_size;
    const w_bytes: usize = n * k;
    const s_elems: usize = n * num_blocks;
    const s_bytes: usize = s_elems * @sizeOf(f32);
    const total_moved_bytes: f64 = @floatFromInt(w_bytes + s_bytes + (k + n) * @sizeOf(f32));

    var w_shared = try device.allocShared(w_bytes);
    defer w_shared.deinit();
    var s_shared = try device.allocShared(s_bytes);
    defer s_shared.deinit();

    // Deterministic non-trivial weight/scale pattern.
    const w_raw = try w_shared.asBytesMut();
    for (w_raw, 0..) |*b, idx| {
        b.* = @truncate((idx *% 131) ^ (idx >> 7));
    }
    const s_raw = try s_shared.asSliceMut(f32);
    for (s_raw, 0..) |*v, idx| {
        v.* = 0.005 + @as(f32, @floatFromInt(idx % 17)) * 0.001;
    }

    // Mirror exact same bytes into `.private` buffers.
    var w_private = try device.allocPrivate(w_bytes);
    defer w_private.deinit();
    var s_private = try device.allocPrivate(s_bytes);
    defer s_private.deinit();
    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&w_shared, 0, &w_private, 0, @intCast(w_bytes));
        try cmd.encodeBlitCopy(&s_shared, 0, &s_private, 0, @intCast(s_bytes));
        _ = try cmd.commitAndWait(null, "fast_load_bw_setup");
    }

    var x_buf = try device.allocShared(k * @sizeOf(f32));
    defer x_buf.deinit();
    const x_slice = try x_buf.asSliceMut(f32);
    for (x_slice, 0..) |*v, idx| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 19)) - 9)) * 0.05;
    }

    var out_shared = try device.allocShared(n * @sizeOf(f32));
    defer out_shared.deinit();
    var out_private = try device.allocShared(n * @sizeOf(f32));
    defer out_private.deinit();

    const use_hint8 = int8_kernels.gemv_hint8_prerotated_f32 != null;
    const Runner = struct {
        fn bench(
            dev: *metal.Device,
            kernels: *const metal.int8_kernels.Int8KernelLib,
            hint8: bool,
            x: *const metal.Buffer,
            w: *const metal.Buffer,
            s: *const metal.Buffer,
            out: *const metal.Buffer,
            rows: usize,
            cols: usize,
        ) !u64 {
            const warmup_iters: usize = 4;
            const bench_iters: usize = 16;
            const trials: usize = 3;

            // Warmup
            {
                var cmd = try dev.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                for (0..warmup_iters) |_| {
                    if (hint8) {
                        try kernels.encodeGemvHint8PreRotated(&enc, metal.BufferSlice.whole(x), metal.BufferSlice.whole(w), metal.BufferSlice.whole(s), null, metal.BufferSlice.whole(out), 1, rows, cols);
                    } else {
                        try kernels.encodeMatvecPerRow(&enc, metal.BufferSlice.whole(x), metal.BufferSlice.whole(w), metal.BufferSlice.whole(s), null, metal.BufferSlice.whole(out), 1, rows, cols);
                    }
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "fast_load_bw_warmup");
            }

            var best_ns: u64 = std.math.maxInt(u64);
            for (0..trials) |_| {
                var cmd = try dev.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                for (0..bench_iters) |_| {
                    if (hint8) {
                        try kernels.encodeGemvHint8PreRotated(&enc, metal.BufferSlice.whole(x), metal.BufferSlice.whole(w), metal.BufferSlice.whole(s), null, metal.BufferSlice.whole(out), 1, rows, cols);
                    } else {
                        try kernels.encodeMatvecPerRow(&enc, metal.BufferSlice.whole(x), metal.BufferSlice.whole(w), metal.BufferSlice.whole(s), null, metal.BufferSlice.whole(out), 1, rows, cols);
                    }
                }
                enc.end();
                const t0 = metal.profiler.hostTimeNs();
                _ = try cmd.commitAndWait(null, "fast_load_bw_trial");
                const dt = metal.profiler.hostTimeNs() -| t0;
                if (dt > 0 and dt < best_ns) best_ns = dt;
            }
            return best_ns;
        }
    };

    // Interleave to eliminate thermal/clock ordering bias.
    const priv_ns = try Runner.bench(&device, &int8_kernels, use_hint8, &x_buf, &w_private, &s_private, &out_private, n, k);
    const shared_ns = try Runner.bench(&device, &int8_kernels, use_hint8, &x_buf, &w_shared, &s_shared, &out_shared, n, k);

    const out_s = try allocator.alloc(f32, n);
    defer allocator.free(out_s);
    const out_p = try allocator.alloc(f32, n);
    defer allocator.free(out_p);
    try out_shared.readSlice(f32, out_s);
    try out_private.readSlice(f32, out_p);
    try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(out_s, out_p));

    const batch_bytes = total_moved_bytes * 16.0;
    const priv_gb_s = batch_bytes / @as(f64, @floatFromInt(priv_ns));
    const shared_gb_s = batch_bytes / @as(f64, @floatFromInt(shared_ns));
    std.debug.print(
        "\n[FAST-LOAD-2] GEMV ({s}, {d}x{d}): shared={d:.1} GB/s vs private={d:.1} GB/s (ratio={d:.3}x)\n",
        .{ if (use_hint8) "hint8" else "i8", n, k, shared_gb_s, priv_gb_s, shared_gb_s / priv_gb_s },
    );
    try testing.expect(shared_gb_s >= priv_gb_s * 0.85);
}
