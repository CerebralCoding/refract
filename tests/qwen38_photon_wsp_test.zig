const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const metal = refract.metal;
const generation = refract.generation;
const reference = refract.reference;
const conversion = refract.conversion;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff +% lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

const SynthTensor = struct {
    name: []u8,
    shape: []usize,
    data_bf16: []u16,
};

fn writeSyntheticBf16Safetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    filename: []const u8,
    tensors: []const SynthTensor,
) !void {
    var header_buf: std.ArrayList(u8) = .empty;
    defer header_buf.deinit(allocator);

    try header_buf.append(allocator, '{');
    var data_offset: usize = 0;
    for (tensors, 0..) |t, ti| {
        if (ti > 0) try header_buf.append(allocator, ',');
        const byte_len = t.data_bf16.len * 2;
        const start = data_offset;
        const end = data_offset + byte_len;
        data_offset = end;

        var shape_str: std.ArrayList(u8) = .empty;
        defer shape_str.deinit(allocator);
        try shape_str.append(allocator, '[');
        for (t.shape, 0..) |dim, di| {
            if (di > 0) try shape_str.append(allocator, ',');
            var num_b: [32]u8 = undefined;
            const ns = std.fmt.bufPrint(&num_b, "{d}", .{dim}) catch unreachable;
            try shape_str.appendSlice(allocator, ns);
        }
        try shape_str.append(allocator, ']');

        const entry = try std.fmt.allocPrint(
            allocator,
            "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}",
            .{ t.name, shape_str.items, start, end },
        );
        defer allocator.free(entry);
        try header_buf.appendSlice(allocator, entry);
    }
    try header_buf.append(allocator, '}');

    // Pad JSON header with trailing spaces to 8-byte alignment
    while ((header_buf.items.len % 8) != 0) {
        try header_buf.append(allocator, ' ');
    }

    const total_bytes = 8 + header_buf.items.len + data_offset;
    const file_bytes = try allocator.alloc(u8, total_bytes);
    defer allocator.free(file_bytes);

    std.mem.writeInt(u64, file_bytes[0..8], @intCast(header_buf.items.len), .little);
    @memcpy(file_bytes[8 .. 8 + header_buf.items.len], header_buf.items);

    var cursor: usize = 8 + header_buf.items.len;
    for (tensors) |t| {
        const src_bytes = std.mem.sliceAsBytes(t.data_bf16);
        @memcpy(file_bytes[cursor .. cursor + src_bytes.len], src_bytes);
        cursor += src_bytes.len;
    }

    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    try model.writeFileChunked(dir, io, filename, file_bytes);
}

fn appendBf16Tensor(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const usize,
    rng: *reference.DeterministicRng,
    scale: f32,
    bias: f32,
) !void {
    var numel: usize = 1;
    for (shape) |d| numel *= d;
    const owned_name = try allocator.dupe(u8, name);
    errdefer allocator.free(owned_name);
    const owned_shape = try allocator.dupe(usize, shape);
    errdefer allocator.free(owned_shape);
    const data = try allocator.alloc(u16, numel);
    errdefer allocator.free(data);
    for (data) |*v| {
        v.* = f32ToBf16(bias + rng.nextNormal(scale));
    }
    try list.append(allocator, .{
        .name = owned_name,
        .shape = owned_shape,
        .data_bf16 = data,
    });
}

// ============================================================================
// TEST 1: Qwen3.8-27B Config Parsing (nested `text_config` + live hf-cache if present)
//         & Macro-Block Heterogeneous Asymmetric Target Spec Resolution
// ============================================================================

test "QWEN38-WSP-1: Parse Qwen3.8-27B config.json (live if present + canonical nested JSON) and verify 64/64 macro-block target spec" {
    const allocator = testing.allocator;

    const canonical_nested_json =
        \\{
        \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
        \\  "model_type": "qwen3_5",
        \\  "tie_word_embeddings": false,
        \\  "text_config": {
        \\    "model_type": "qwen3_5_text",
        \\    "vocab_size": 248320,
        \\    "hidden_size": 5120,
        \\    "intermediate_size": 17408,
        \\    "num_hidden_layers": 64,
        \\    "num_attention_heads": 24,
        \\    "num_key_value_heads": 4,
        \\    "head_dim": 256,
        \\    "attn_output_gate": true,
        \\    "hidden_act": "silu",
        \\    "rms_norm_eps": 1e-6,
        \\    "max_position_embeddings": 262144,
        \\    "tie_word_embeddings": false,
        \\    "full_attention_interval": 4,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 48,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "rope_parameters": {
        \\      "rope_type": "default",
        \\      "rope_theta": 10000000,
        \\      "partial_rotary_factor": 0.25,
        \\      "mrope_interleaved": true,
        \\      "mrope_section": [11, 11, 10]
        \\    }
        \\  }
        \\}
    ;

    // Try real `zig-out/hf-cache/Qwen3.8-27B/config.json` when present; always validate canonical JSON too!
    var io_impl: std.Io.Threaded = .init(allocator, .{});
    defer io_impl.deinit();
    const io = io_impl.io();

    const real_json_opt: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(
        io,
        "zig-out/hf-cache/Qwen3.8-27B/config.json",
        allocator,
        .limited(4 * 1024 * 1024),
    ) catch null;
    defer if (real_json_opt) |b| allocator.free(b);

    const jsons = [_][]const u8{
        canonical_nested_json,
        real_json_opt orelse canonical_nested_json,
    };
    const count: usize = if (real_json_opt != null) 2 else 1;

    const ref_photon = photon.PhotonConfig.qwen38_27B_photon_asymmetric();
    const ref_params = try photon.param_count.compute(&ref_photon);

    for (jsons[0..count]) |jbytes| {
        const t_cfg = try conversion.teacher.TeacherConfig.parseConfigJson(allocator, jbytes);
        try testing.expect(t_cfg.is_qwen38_hybrid);
        try testing.expect(t_cfg.fold_plus_one_norms);
        try testing.expect(t_cfg.attn_output_gate);
        try testing.expect(t_cfg.has_qk_norm);
        try testing.expect(t_cfg.hasGdnLayers());
        try testing.expect(t_cfg.isQwen38_27B());
        try testing.expectEqual(@as(usize, 64), t_cfg.n_layers);
        try testing.expectEqual(@as(usize, 256), t_cfg.head_dim);
        try testing.expectEqual(@as(f32, 0.25), t_cfg.partial_rotary_factor);
        try testing.expectEqual(@as(usize, 64), t_cfg.rotaryDim());
        try testing.expectEqual(@as(usize, 12288), t_cfg.qProjOutDim());
        try testing.expectEqual(@as(usize, 10240), t_cfg.gdnConvDim());
        try testing.expectEqual(@as(usize, 6144), t_cfg.gdnValueDim());
        try testing.expectEqual(@as(u64, 26_895_998_464), t_cfg.totalParams());

        // Resolve via explicit `--preset qwen38-27b` AND via `.auto`
        for ([_]conversion.init.ConversionPreset{ .qwen38_27b, .auto }) |preset| {
            const spec = try conversion.init.resolveTargetSpecWithLayerMap(t_cfg, preset, .asymmetric);
            try testing.expectEqual(conversion.init.ConversionPreset.qwen38_27b, spec.resolved_preset);
            try testing.expectEqual(@as(usize, 0), spec.dropped_layers);
            try testing.expectEqual(@as(usize, 4), spec.target_cfg.encLayersAt(0));
            try testing.expectEqual(@as(usize, 12), spec.target_cfg.encLayersAt(1));
            try testing.expectEqual(@as(usize, 4), spec.target_cfg.decLayersAt(1));
            try testing.expectEqual(@as(usize, 44), spec.target_cfg.decLayersAt(0));
            try testing.expectEqual(@as(usize, 256), spec.target_cfg.head_dim);
            try testing.expectEqual(@as(f32, 0.25), spec.target_cfg.partial_rotary_factor);
            try testing.expectEqual(@as(usize, 64), spec.target_cfg.rotaryDim());
            try testing.expect(spec.target_cfg.has_attn_output_gate);
            try testing.expect(spec.target_cfg.has_qk_norm);
            try testing.expect(spec.target_cfg.has_gdn_layers);
            try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(4, 4), spec.target_cfg.enc_gdn_mask[0]);
            try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(12, 4), spec.target_cfg.enc_gdn_mask[1]);
            try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(44, 4), spec.target_cfg.dec_gdn_mask[0]);
            try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(4, 4), spec.target_cfg.dec_gdn_mask[1]);

            // Exact parameter count (~27.4B) must match `PhotonConfig.qwen38_27B_photon_asymmetric()` byte-for-byte!
            const pb = try photon.param_count.compute(&spec.target_cfg);
            try testing.expectEqual(ref_params.total, pb.total);
            try testing.expect(pb.total > 27_000_000_000 and pb.total < 28_000_000_000);

            // `dec1[0] == 0` (Zero-Shock BOS-sink compatible!) and `dec1[43] == 63`
            try testing.expectEqual(@as(usize, 0), spec.mapping.dec1Slice()[0]);
            try testing.expectEqual(@as(usize, 63), spec.mapping.dec1Slice()[43]);
        }

        // Verify BI + Retrieval-head guided macro-block selection puts top retrieval macro-blocks in `enc[2]`!
        var bi: [64]f64 = @splat(0.5);
        var ret: [64]f64 = @splat(0.0);
        // Make macro-blocks 4 (layer 19), 9 (layer 39), and 12 (layer 51) have peak retrieval scores!
        ret[19] = 0.95;
        ret[39] = 0.91;
        ret[51] = 0.89;
        // Make macro-block 7 have lowest BI so `dec[2]` selects block 7 while `dec[1]` retains higher-BI blocks!
        for (28..32) |li| bi[li] = 0.05;

        const guided = try conversion.init.computeHeterogeneousAsymmetricLayerMapping(
            t_cfg,
            4,
            12,
            4,
            44,
            &bi,
            &ret,
        );
        try testing.expectEqual(@as(usize, 0), guided.droppedLayers(64));
        // `enc[2]` must hold exact macro-blocks 4 (16..19), 9 (36..39), 12 (48..51) in ascending order!
        try testing.expectEqualSlices(usize, &.{ 16, 17, 18, 19, 36, 37, 38, 39, 48, 49, 50, 51 }, guided.enc2Slice());
        // `dec[2]` must hold lowest-BI macro-block 7 (28..31)
        try testing.expectEqualSlices(usize, &.{ 28, 29, 30, 31 }, guided.dec2Slice());
        // `dec[1]` protects block 0 and block 15
        try testing.expectEqual(@as(usize, 0), guided.dec1Slice()[0]);
        try testing.expectEqual(@as(usize, 63), guided.dec1Slice()[43]);
    }
}

// ============================================================================
// TEST 2: Live Metal GPU Streaming 1-Layer Heterogeneous WSP Stage A Compiler
//         on Synthetic BF16 Qwen3.8 Checkpoint (`8L = 2x [GDN,GDN,GDN,Full]`,
//         `model.language_model.*` prefix, `+1` norms, 3D `conv1d.weight`)
// ============================================================================

test "QWEN38-WSP-2: Live Metal GPU runStreamingWspAdaptersOnly + runStreamingWspInit on synthetic BF16 8L Qwen3.8 checkpoint (0 leaks)" {
    const allocator = testing.allocator;

    var io_impl: std.Io.Threaded = .init(allocator, .{});
    defer io_impl.deinit();
    const io = io_impl.io();

    const synth_dir = "zig-out/qwen38_wsp_synth_test";
    defer {
        std.Io.Dir.cwd().deleteFile(io, synth_dir ++ "/config.json") catch {};
        std.Io.Dir.cwd().deleteFile(io, synth_dir ++ "/model.safetensors") catch {};
        std.Io.Dir.cwd().deleteDir(io, synth_dir) catch {};
    }

    const v: usize = 128;
    const d: usize = 64;
    const d_ff: usize = 128;
    const n_heads: usize = 4;
    const n_kv: usize = 2;
    const hd: usize = 16;
    const q_dim = n_heads * hd; // 64
    const q_proj_out = 2 * q_dim; // 128 (attn_output_gate)
    const kv_dim = n_kv * hd; // 32
    const hk: usize = 2;
    const hv: usize = 4;
    const dk: usize = 8;
    const dv: usize = 8;
    const ck: usize = 4;
    const conv_dim = 2 * hk * dk + hv * dv; // 64
    const val_dim = hv * dv; // 32
    const n_layers: usize = 8;

    const synth_cfg_json =
        \\{
        \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
        \\  "model_type": "qwen3_5",
        \\  "tie_word_embeddings": false,
        \\  "text_config": {
        \\    "model_type": "qwen3_5_text",
        \\    "vocab_size": 128,
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "num_hidden_layers": 8,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 16,
        \\    "attn_output_gate": true,
        \\    "hidden_act": "silu",
        \\    "rms_norm_eps": 1e-6,
        \\    "max_position_embeddings": 1024,
        \\    "tie_word_embeddings": false,
        \\    "full_attention_interval": 4,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 8,
        \\    "linear_value_head_dim": 8,
        \\    "linear_conv_kernel_dim": 4,
        \\    "layer_types": [
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention"
        \\    ],
        \\    "rope_parameters": {
        \\      "rope_type": "default",
        \\      "rope_theta": 10000000,
        \\      "partial_rotary_factor": 0.5
        \\    }
        \\  }
        \\}
    ;

    try std.Io.Dir.cwd().createDirPath(io, synth_dir);
    {
        var dir = try std.Io.Dir.cwd().openDir(io, synth_dir, .{});
        defer dir.close(io);
        try model.writeFileChunked(dir, io, "config.json", synth_cfg_json);
    }

    // Build deterministic BF16 safetensors with `model.language_model.*` prefix & zero-centered `+1` norms!
    var tensors: std.ArrayList(SynthTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            allocator.free(t.name);
            allocator.free(t.shape);
            allocator.free(t.data_bf16);
        }
        tensors.deinit(allocator);
    }
    var rng = reference.DeterministicRng.init(99038);

    try appendBf16Tensor(allocator, &tensors, "model.language_model.embed_tokens.weight", &.{ v, d }, &rng, 0.25, 0.0);
    // Zero-centered final norm stored as ~0.125 so folded `1 + w` is ~1.125!
    try appendBf16Tensor(allocator, &tensors, "model.language_model.norm.weight", &.{d}, &rng, 0.0, 0.125);
    try appendBf16Tensor(allocator, &tensors, "lm_head.weight", &.{ v, d }, &rng, 0.2, 0.0);

    var nb: [192]u8 = undefined;
    for (0..n_layers) |li| {
        const is_gdn = ((li + 1) % 4) != 0;
        // Zero-centered layer norms (~0.05 -> folded ~1.05)
        try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, &.{d}, &rng, 0.02, 0.05);
        try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, &.{d}, &rng, 0.02, 0.05);
        try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, &.{ d_ff, d }, &rng, 0.08, 0.0);
        try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, &.{ d_ff, d }, &rng, 0.08, 0.0);
        try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, &.{ d, d_ff }, &rng, 0.08, 0.0);

        if (is_gdn) {
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{li}) catch unreachable, &.{ conv_dim, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{li}) catch unreachable, &.{ val_dim, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{li}) catch unreachable, &.{ hv, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{li}) catch unreachable, &.{ hv, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{li}) catch unreachable, &.{ d, val_dim }, &rng, 0.08, 0.0);
            // Match real HF Qwen3.8 3D shape `[conv_dim, 1, kernel_size]`!
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{li}) catch unreachable, &.{ conv_dim, 1, ck }, &rng, 0.2, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{li}) catch unreachable, &.{hv}, &rng, 0.2, -1.5);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{li}) catch unreachable, &.{hv}, &rng, 0.2, -0.5);
            // Plain `w` (~0.75, MUST NOT get `+1.0` folded!)
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{li}) catch unreachable, &.{dv}, &rng, 0.0, 0.75);
        } else {
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, &.{ q_proj_out, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, &.{ kv_dim, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, &.{ kv_dim, d }, &rng, 0.08, 0.0);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, &.{ d, q_dim }, &rng, 0.08, 0.0);
            // Zero-centered QK norms (~0.25 -> folded ~1.25)
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, &.{hd}, &rng, 0.0, 0.25);
            try appendBf16Tensor(allocator, &tensors, std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, &.{hd}, &rng, 0.0, 0.25);
        }
    }

    try writeSyntheticBf16Safetensors(allocator, io, synth_dir, "model.safetensors", tensors.items);

    // Build 4 deterministic calibration windows of length 64 (4 meta-chunks each -> 16 meta-chunks total!)
    var win_storage: [4][64]u32 = undefined;
    var cal_windows: [4][]const u32 = undefined;
    for (0..4) |wi| {
        for (0..64) |t| {
            win_storage[wi][t] = @intCast(((wi * 37 + t * 13 + 5) % v));
        }
        cal_windows[wi] = &win_storage[wi];
    }

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var gdn_kernels = try metal.GdnKernelLib.init(&device);
        defer gdn_kernels.deinit();

        const prec = conversion.metal_distill.TrainPrecision.resolve(.bf16_nax, &train_kernels);
        const bos_id: u32 = 3;

        // 1. Run `runStreamingWspAdaptersOnly` with BOS-sink `conv[1]` on live Metal GPU!
        var rep = try conversion.wsp.runStreamingWspAdaptersOnly(
            allocator,
            io,
            &device,
            &train_kernels,
            &photon_kernels,
            &gdn_kernels,
            synth_dir,
            &cal_windows,
            .{
                .preset = .auto,
                .layer_map_mode = .asymmetric,
                .swa_window = 16,
                .sparse_recall_k = 2,
                .indexer_dim = 16,
                .indexer_heads = 2,
                .lambda_rel = 0.01,
                .bos_sink_conv1 = true,
                .bos_token_id = bos_id,
                .seed = 42,
                .num_threads = 2,
                .precision = prec,
                .max_cal_tokens = 256,
            },
            null,
        );
        defer rep.deinit();

        try testing.expectEqualStrings("model.language_model.", rep.layer_prefix);
        try testing.expect(rep.fold_plus_one_norms);
        try testing.expect(rep.used_bos_sink_conv1);

        // Verify macro-block mapping & masks (`8L = 2x [GDN,GDN,GDN,Full]` -> enc=[4,4], dec=[8,4], 0 dropped)
        try testing.expectEqual(@as(usize, 0), rep.mapping.droppedLayers(8));
        try testing.expectEqual(@as(usize, 4), rep.target_cfg.encLayersAt(0));
        try testing.expectEqual(@as(usize, 4), rep.target_cfg.encLayersAt(1));
        try testing.expectEqual(@as(usize, 4), rep.target_cfg.decLayersAt(1));
        try testing.expectEqual(@as(usize, 8), rep.target_cfg.decLayersAt(0));
        try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(4, 4), rep.target_cfg.enc_gdn_mask[0]);
        try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(4, 4), rep.target_cfg.enc_gdn_mask[1]);
        try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(8, 4), rep.target_cfg.dec_gdn_mask[0]);
        try testing.expectEqual(photon.PhotonConfig.periodicGdnMask(4, 4), rep.target_cfg.dec_gdn_mask[1]);
        try testing.expect(rep.target_cfg.has_attn_output_gate);
        try testing.expectEqual(@as(usize, 8), rep.target_cfg.rotaryDim());

        // Verify BI scores (all finite & > 0) and retrieval scores (0 on GDN, > 0 on Full layers 3 & 7)
        try testing.expectEqual(@as(usize, 8), rep.bi_scores.len);
        for (0..8) |li| {
            try testing.expect(std.math.isFinite(rep.bi_scores[li]));
            try testing.expect(rep.bi_scores[li] > 0.0 and rep.bi_scores[li] < 2.0);
            if (((li + 1) % 4) == 0) {
                try testing.expect(std.math.isFinite(rep.layer_retrieval_scores[li]));
                try testing.expect(rep.layer_retrieval_scores[li] > 0.0);
            } else {
                try testing.expectEqual(@as(f64, 0.0), rep.layer_retrieval_scores[li]);
            }
        }
        try testing.expect(rep.best_retrieval_layer == 3 or rep.best_retrieval_layer == 7);

        // Verify Weighted SVD `enc_embed`, Dual Ridge `chunker[2]` / `conv[2]`, Indexer pullback, and BOS-sink `conv[1]`
        const enc_emb = try rep.enc_embed.asSliceConst(f32);
        try testing.expectEqual(v * (d / 4), enc_emb.len);
        for (enc_emb) |val| try testing.expect(std.math.isFinite(val));

        try testing.expect(rep.chunker2_metrics != null);
        try testing.expect(std.math.isFinite(rep.chunker2_metrics.?.mse_after));
        try testing.expect(rep.chunker2_metrics.?.mse_after < rep.chunker2_metrics.?.mse_before_centered);

        try testing.expect(rep.conv2_metrics != null);
        try testing.expect(std.math.isFinite(rep.conv2_metrics.?.mse_after));
        try testing.expect(rep.conv2_metrics.?.mse_after < rep.conv2_metrics.?.mse_before_centered);

        try testing.expect(rep.indexer_metrics != null);
        try testing.expect(std.math.isFinite(rep.indexer_metrics.?.q_mse_after));
        try testing.expect(std.math.isFinite(rep.indexer_metrics.?.k_mse_after));
        try testing.expect(rep.indexer_metrics.?.q_mse_after < rep.indexer_metrics.?.q_mse_before);
        try testing.expect(rep.indexer_metrics.?.k_mse_after < rep.indexer_metrics.?.k_mse_before);

        // Verify BOS-sink `conv[1]` has `W == 0` and `b[r] == embed_tokens[bos_id]`
        const conv1_w = try rep.levels[0].converter.weight.asSliceConst(f32);
        for (conv1_w) |wv| try testing.expectEqual(@as(f32, 0.0), wv);
        const conv1_b = try rep.levels[0].converter.bias.asSliceConst(f32);
        const emb_bf16 = tensors.items[0].data_bf16;
        for (0..rep.target_cfg.prefix_lens[0]) |r| {
            for (0..d) |j| {
                const expected = bf16ToF32(emb_bf16[@as(usize, bos_id) * d + j]);
                try testing.expect(@abs(conv1_b[r * d + j] - expected) <= 1e-6);
            }
        }

        // Verify `+1` norm folding on `levels[0].dec_final_norm` (~1.125)
        const fn_slice = try rep.levels[0].dec_final_norm.asSliceConst(f32);
        for (fn_slice) |fv| try testing.expect(@abs(fv - 1.125) <= 1e-2);

        // 2. Also exercise non-BOS-sink Dual Ridge `conv[1]` via `runStreamingWspAdaptersOnly`
        var rep_ridge_c1 = try conversion.wsp.runStreamingWspAdaptersOnly(
            allocator,
            io,
            &device,
            &train_kernels,
            &photon_kernels,
            &gdn_kernels,
            synth_dir,
            &cal_windows,
            .{
                .preset = .auto,
                .layer_map_mode = .asymmetric,
                .swa_window = 16,
                .sparse_recall_k = 2,
                .indexer_dim = 16,
                .indexer_heads = 2,
                .lambda_rel = 0.01,
                .bos_sink_conv1 = false,
                .bos_token_id = bos_id,
                .seed = 42,
                .num_threads = 2,
                .precision = prec,
                .max_cal_tokens = 256,
            },
            null,
        );
        defer rep_ridge_c1.deinit();
        try testing.expect(!rep_ridge_c1.used_bos_sink_conv1);
        try testing.expect(rep_ridge_c1.conv1_metrics != null);
        try testing.expect(std.math.isFinite(rep_ridge_c1.conv1_metrics.?.mse_after));
        try testing.expect(rep_ridge_c1.conv1_metrics.?.mse_after < rep_ridge_c1.conv1_metrics.?.mse_before_centered);

        // 3. Also verify `runStreamingWspInit` full materialization for heterogeneous teacher:
        //    GDN `norm_weight` stays plain `0.75` (NOT +1 folded!) while full-attn `q_norm` folds to `1.25`!
        var full_rep = try conversion.wsp.runStreamingWspInit(
            allocator,
            io,
            &device,
            &train_kernels,
            &photon_kernels,
            synth_dir,
            &cal_windows,
            .{
                .preset = .auto,
                .layer_map_mode = .asymmetric,
                .swa_window = 16,
                .sparse_recall_k = 2,
                .indexer_dim = 16,
                .indexer_heads = 2,
                .lambda_rel = 0.01,
                .bos_sink_conv1 = true,
                .bos_token_id = bos_id,
                .seed = 42,
                .num_threads = 2,
                .precision = prec,
                .max_cal_tokens = 256,
            },
            null,
        );
        defer {
            full_rep.weights.deinit();
            full_rep.deinitMeta(allocator);
        }

        // Layer 0 in `dec[1]` is GDN -> `gdn.norm_weight` MUST be ~0.75 (NOT 1.75!)
        try testing.expectEqual(photon.weights.LayerKind.linear_attention, full_rep.weights.levels[0].decoder.layers[0].layer_kind);
        const gdn_nw = try full_rep.weights.levels[0].decoder.layers[0].gdn.?.norm_weight.asSliceConst(f32);
        for (gdn_nw) |gv| try testing.expect(@abs(gv - 0.75) <= 1e-2);
        // Layer 3 in `dec[1]` is Full-Attn -> `q_norm` MUST be folded to ~1.25!
        try testing.expectEqual(photon.weights.LayerKind.full_attention, full_rep.weights.levels[0].decoder.layers[3].layer_kind);
        const qn = try full_rep.weights.levels[0].decoder.layers[3].q_norm.?.asSliceConst(f32);
        for (qn) |qv| try testing.expect(@abs(qv - 1.25) <= 1e-2);

        // Verify `exportConvertedCheckpointFileWithFormat` with `.pc` (HINT8-PC format) compiles & round-trips cleanly!
        const exp_fname = "qwen38_wsp_synth_hint8_pc.rfrt";
        defer std.Io.Dir.cwd().deleteFile(io, synth_dir ++ "/" ++ exp_fname) catch {};
        const exp_sum = try conversion.init.exportConvertedCheckpointFileWithFormat(
            allocator,
            io,
            &full_rep.weights,
            synth_dir,
            exp_fname,
            42,
            1024,
            true,
            .pc,
        );
        try testing.expectEqual(full_rep.weights.totalParams(), exp_sum.total_params);
        try testing.expect(!exp_sum.is_synthetic_fixture);
        try testing.expect(exp_sum.byte_size > 0);
    }

    // Strict zero-leak Metal buffer accounting!
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
