const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;
const vision = refract.vision;

fn writeU16Le(buf: []u8, off: usize, v: u16) void {
    std.mem.writeInt(u16, buf[off..][0..2], v, .little);
}

fn writeU32Le(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

fn writeU64Le(buf: []u8, off: usize, v: u64) void {
    std.mem.writeInt(u64, buf[off..][0..8], v, .little);
}

fn writeU32Be(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .big);
}

/// Pure-Zig minimal uncompressed RGB PNG encoder (zero external deps, zero binary fixtures).
fn encodeMinimalRgbPng(
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    rgb: []const u8,
) ![]u8 {
    std.debug.assert(rgb.len == @as(usize, width) * @as(usize, height) * 3);

    // Raw PNG scanlines: each row prefixed by filter byte 0x00 (None)
    const row_bytes: usize = 1 + @as(usize, width) * 3;
    const raw_len: usize = row_bytes * @as(usize, height);
    const raw = try allocator.alloc(u8, raw_len);
    defer allocator.free(raw);

    for (0..height) |y| {
        raw[y * row_bytes] = 0;
        const src_off = y * @as(usize, width) * 3;
        @memcpy(raw[y * row_bytes + 1 .. (y + 1) * row_bytes], rgb[src_off .. src_off + @as(usize, width) * 3]);
    }

    // Wrap raw scanlines in valid zlib stream using uncompressed DEFLATE stored block(s) (max 65535 bytes).
    std.debug.assert(raw_len <= 65535);
    const zlib_len: usize = 2 + 5 + raw_len + 4;
    const zlib_buf = try allocator.alloc(u8, zlib_len);
    defer allocator.free(zlib_buf);

    zlib_buf[0] = 0x78; // CMF: deflate, 32K window
    zlib_buf[1] = 0x01; // FLG: FCHECK makes (0x7801 % 31 == 0), no dict
    zlib_buf[2] = 0x01; // BFINAL=1, BTYPE=00 (stored)
    const len16: u16 = @intCast(raw_len);
    std.mem.writeInt(u16, zlib_buf[3..5], len16, .little);
    std.mem.writeInt(u16, zlib_buf[5..7], ~len16, .little);
    @memcpy(zlib_buf[7 .. 7 + raw_len], raw);

    writeU32Be(zlib_buf, 7 + raw_len, std.hash.Adler32.hash(raw));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    // PNG signature
    try out.appendSlice(allocator, &[_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A });

    // IHDR chunk (13 bytes): width, height, bit_depth=8, color_type=2 (RGB), comp=0, filter=0, interlace=0
    var ihdr: [13]u8 = undefined;
    writeU32Be(&ihdr, 0, width);
    writeU32Be(&ihdr, 4, height);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(allocator, &out, "IHDR", &ihdr);

    // IDAT chunk
    try appendPngChunk(allocator, &out, "IDAT", zlib_buf);

    // IEND chunk
    try appendPngChunk(allocator, &out, "IEND", &.{});

    return out.toOwnedSlice(allocator);
}

fn appendPngChunk(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    chunk_type: *const [4]u8,
    data: []const u8,
) !void {
    var len_be: [4]u8 = undefined;
    writeU32Be(&len_be, 0, @intCast(data.len));
    try out.appendSlice(allocator, &len_be);
    try out.appendSlice(allocator, chunk_type);
    try out.appendSlice(allocator, data);

    var crc = std.hash.Crc32.init();
    crc.update(chunk_type);
    crc.update(data);
    var crc_be: [4]u8 = undefined;
    writeU32Be(&crc_be, 0, crc.final());
    try out.appendSlice(allocator, &crc_be);
}

fn serializeVisionHeader(dst: []u8, vh: model.VisionHeader) void {
    @memset(dst[0..model.VISION_HEADER_SIZE], 0);
    writeU32Le(dst, 0, @backingInt(vh.vision_arch));
    writeU32Le(dst, 4, vh.image_size);
    writeU32Le(dst, 8, vh.patch_size);
    writeU32Le(dst, 12, vh.spatial_merge_size);
    writeU32Le(dst, 16, vh.vision_hidden_dim);
    writeU32Le(dst, 20, vh.vision_layers);
    writeU32Le(dst, 24, vh.vision_heads);
    writeU32Le(dst, 28, vh.vision_mlp_dim);
    writeU32Le(dst, 32, vh.image_token_id);
    writeU32Le(dst, 36, @bitCast(vh.vision_norm_eps));
    dst[40] = @backingInt(vh.projector_type);
    dst[41] = vh.injection_level;
    dst[42] = @backingInt(vh.vision_pos_mode);
    dst[43] = vh.num_channels;
    writeU32Le(dst, 44, vh.projector_hidden_dim);
    writeU32Le(dst, 48, @bitCast(vh.image_mean[0]));
    writeU32Le(dst, 52, @bitCast(vh.image_mean[1]));
    writeU32Le(dst, 56, @bitCast(vh.image_mean[2]));
    writeU32Le(dst, 60, @bitCast(vh.image_std[0]));
    writeU32Le(dst, 64, @bitCast(vh.image_std[1]));
    writeU32Le(dst, 68, @bitCast(vh.image_std[2]));
    writeU32Le(dst, 72, vh.vision_start_token_id);
    writeU32Le(dst, 76, vh.vision_end_token_id);
}

const RawEntry = struct {
    name: []const u8,
    dtype_tag: u8,
    dims: []const u64,
    payload_rel_offset: u64,
    byte_size: u64,
};

const RawUnifiedOpts = struct {
    version: u32 = model.FORMAT_VERSION,
    flags: u32 = model.FLAG_HAS_VISION_TOWER,
    is_synthetic_fixture: bool = true,
    vision_bytes: ?[model.VISION_HEADER_SIZE]u8 = null,
    entries: []const RawEntry,
};

fn buildRawCheckpoint(
    allocator: std.mem.Allocator,
    meta: model.HierarchyMeta,
    opts: RawUnifiedOpts,
) ![]align(64) u8 {
    var table_size: u64 = 0;
    var max_end: u64 = 0;
    for (opts.entries) |e| {
        table_size += 8 + @as(u64, e.dims.len) * 8 + 16 + e.name.len;
        const end = std.math.add(u64, e.payload_rel_offset, e.byte_size) catch 0;
        if (end > max_end) max_end = end;
    }

    const meta_offset: u64 = model.FIXED_HEADER_SIZE;
    const lm_meta_size: u64 = model.schema.META_BASE_SIZE + @as(u64, meta.num_levels) * model.schema.LEVEL_META_SIZE;
    const meta_size: u64 = lm_meta_size + (if (opts.vision_bytes != null) @as(u64, model.VISION_HEADER_SIZE) else 0);
    const table_offset = meta_offset + meta_size;
    const payload_offset = try model.schema.alignUpU64(table_offset + table_size, model.PAYLOAD_ALIGNMENT);
    const payload_size = try model.schema.alignUpU64(max_end, model.PAYLOAD_ALIGNMENT);
    const trailer_offset = payload_offset + payload_size;
    const total_size: usize = @intCast(trailer_offset + model.SHA256_SIZE);

    const out = try allocator.alignedAlloc(u8, .@"64", total_size);
    @memset(out, 0);

    @memcpy(out[0..4], &model.MAGIC);
    writeU32Le(out, 4, opts.version);
    writeU32Le(out, 8, opts.flags);
    writeU32Le(out, 12, model.FIXED_HEADER_SIZE);
    @memcpy(out[16 .. 16 + model.ARCH_TAG.len], model.ARCH_TAG);
    @memcpy(out[48 .. 48 + model.DEFAULT_SPEC_VERSION.len], model.DEFAULT_SPEC_VERSION);
    writeU64Le(out, 64, 4242);
    writeU64Le(out, 72, meta_offset);
    writeU64Le(out, 80, meta_size);
    writeU64Le(out, 88, table_offset);
    writeU64Le(out, 96, table_size);
    writeU64Le(out, 104, payload_offset);
    writeU64Le(out, 112, payload_size);
    writeU32Le(out, 120, @intCast(opts.entries.len));
    writeU32Le(out, 124, model.PAYLOAD_ALIGNMENT);

    const moff: usize = @intCast(meta_offset);
    writeU32Le(out, moff + 0, meta.num_levels);
    writeU32Le(out, moff + 4, meta.vocab_size);
    writeU32Le(out, moff + 8, meta.enc_embed_dim);
    writeU32Le(out, moff + 12, meta.dec_embed_dim);
    writeU32Le(out, moff + 16, meta.max_seq_len);
    writeU32Le(out, moff + 20, @bitCast(meta.rope_theta));
    writeU32Le(out, moff + 24, @bitCast(meta.norm_eps));
    out[moff + 28] = @backingInt(meta.start_latent_mode);
    out[moff + 29] = @backingInt(meta.dtype);
    out[moff + 30] = if (opts.is_synthetic_fixture) 1 else 0;
    out[moff + 31] = 0;
    writeU32Le(out, moff + 32, meta.local_swa_window);
    writeU32Le(out, moff + 36, meta.sparse_recall_top_k);
    writeU32Le(out, moff + 40, meta.lightning_indexer_dim);
    writeU32Le(out, moff + 44, meta.lightning_indexer_heads);

    for (0..meta.num_levels) |lvl| {
        const lm = meta.levels[lvl];
        const loff = moff + model.schema.META_BASE_SIZE + lvl * model.schema.LEVEL_META_SIZE;
        writeU32Le(out, loff + 0, lm.chunk_size);
        writeU32Le(out, loff + 4, lm.prefix_len);
        writeU32Le(out, loff + 8, lm.hidden_dim);
        writeU32Le(out, loff + 12, lm.d_ff);
        writeU32Le(out, loff + 16, lm.n_heads);
        writeU32Le(out, loff + 20, lm.n_kv_heads);
        writeU32Le(out, loff + 24, lm.head_dim);
        writeU32Le(out, loff + 28, lm.enc_layers);
        writeU32Le(out, loff + 32, lm.dec_layers);
        out[loff + 36] = @backingInt(lm.chunker_type);
    }

    if (opts.vision_bytes) |vb| {
        const voff = moff + @as(usize, @intCast(lm_meta_size));
        @memcpy(out[voff .. voff + model.VISION_HEADER_SIZE], &vb);
    }

    var cursor: usize = @intCast(table_offset);
    for (opts.entries) |e| {
        writeU16Le(out, cursor, @intCast(e.name.len));
        out[cursor + 2] = e.dtype_tag;
        out[cursor + 3] = @intCast(e.dims.len);
        writeU32Le(out, cursor + 4, 0);
        cursor += 8;
        for (e.dims) |d| {
            writeU64Le(out, cursor, d);
            cursor += 8;
        }
        writeU64Le(out, cursor, e.payload_rel_offset);
        writeU64Le(out, cursor + 8, e.byte_size);
        cursor += 16;
        @memcpy(out[cursor .. cursor + e.name.len], e.name);
        cursor += e.name.len;
    }

    const t_off: usize = @intCast(trailer_offset);
    const digest = model.computeTrailerSha256(out[0..t_off]);
    @memcpy(out[t_off .. t_off + model.SHA256_SIZE], &digest);
    return out;
}

fn manifestToRawEntries(
    allocator: std.mem.Allocator,
    manifest: *const model.ExpectedManifest,
    dims_storage: *std.ArrayList(u64),
) ![]RawEntry {
    const raw = try allocator.alloc(RawEntry, manifest.tensors.len);
    var rel_off: u64 = 0;

    var total_dims: usize = 0;
    for (manifest.tensors) |*t| total_dims += t.shape.rank;
    try dims_storage.ensureTotalCapacity(allocator, total_dims);

    for (manifest.tensors, 0..) |*t, i| {
        const start_dim = dims_storage.items.len;
        for (t.shape.slice()) |d| {
            dims_storage.appendAssumeCapacity(@intCast(d));
        }
        const byte_size: u64 = @intCast(try t.byteSize());
        raw[i] = .{
            .name = t.name(),
            .dtype_tag = @backingInt(t.dtype),
            .dims = dims_storage.items[start_dim .. start_dim + t.shape.rank],
            .payload_rel_offset = rel_off,
            .byte_size = byte_size,
        };
        rel_off = try model.schema.alignUpU64(rel_off + byte_size, model.PAYLOAD_ALIGNMENT);
    }
    return raw;
}

test "VisionConfig exact parameter accounting matches SigLIP-Base-512, SmolVLM-256M, and SmolVLM-500M" {
    testing.refAllDecls(vision);
    testing.refAllDecls(vision.config);
    testing.refAllDecls(vision.image_io);
    testing.refAllDecls(vision.vit_cpu);

    // 1. SmolVLM-256M + SmolPHOTON-256M-L2-U7
    const cfg256 = vision.VisionConfig.siglip_base_512_smolvlm256();
    const lm256 = vision.smolPhoton256LmMeta();
    try cfg256.validateForMeta(&lm256);

    try testing.expectEqual(@as(u32, 32), try cfg256.gridSize());
    try testing.expectEqual(@as(u64, 1024), try cfg256.numPatches());
    try testing.expectEqual(@as(u32, 8), try cfg256.mergedGridSize());
    try testing.expectEqual(@as(u64, 64), try cfg256.numVisualTokens());
    try testing.expectEqual(@as(u32, 64), try cfg256.headDim());
    try testing.expectEqual(@as(u64, 12_288), try cfg256.projectorInputDim());
    try testing.expectEqual(@as(usize, 198), try cfg256.expectedTensorCount());

    const sum256 = try cfg256.multimodalParamSummary(&lm256);
    try testing.expectEqual(@as(u64, 86_433_024), sum256.vision_tower_params);
    try testing.expectEqual(@as(u64, 7_077_888), sum256.projector_params);
    try testing.expectEqual(@as(u64, 93_510_912), sum256.vision_total_params);
    try testing.expectEqual(@as(u64, 165_799_300), sum256.lm_total_params);
    try testing.expectEqual(@as(u64, 259_310_212), sum256.multimodal_total_params);
    try testing.expectEqual(@as(usize, 198), sum256.vision_tensor_count);

    // Cross-check manifest parameter total against closed-form formula for 256M
    const vh256 = try cfg256.toVisionHeader(&lm256);
    var manifest256 = try model.generateExpectedManifestWithVision(testing.allocator, &lm256, &vh256);
    defer manifest256.deinit();
    try testing.expectEqual(sum256.multimodal_total_params, try manifest256.totalParameters());
    try testing.expectEqual(sum256.total_tensor_count, manifest256.tensors.len);

    // 2. SmolVLM-500M + SmolPHOTON-500M-L2-U8
    const cfg500 = vision.VisionConfig.siglip_base_512_smolvlm500();
    const lm500 = vision.smolPhoton500LmMeta();
    try cfg500.validateForMeta(&lm500);

    const sum500 = try cfg500.multimodalParamSummary(&lm500);
    try testing.expectEqual(@as(u64, 86_433_024), sum500.vision_tower_params);
    try testing.expectEqual(@as(u64, 11_796_480), sum500.projector_params);
    try testing.expectEqual(@as(u64, 98_229_504), sum500.vision_total_params);
    try testing.expectEqual(@as(u64, 428_711_044), sum500.lm_total_params);
    try testing.expectEqual(@as(u64, 526_940_548), sum500.multimodal_total_params);
    try testing.expectEqual(@as(usize, 198), sum500.vision_tensor_count);

    const vh500 = try cfg500.toVisionHeader(&lm500);
    var manifest500 = try model.generateExpectedManifestWithVision(testing.allocator, &lm500, &vh500);
    defer manifest500.deinit();
    try testing.expectEqual(sum500.multimodal_total_params, try manifest500.totalParameters());

    // 3. Tiny deterministic presets match manifest exact totals
    const tiny_cfg = vision.VisionConfig.tinyDeterministic();
    const tiny_lm = model.HierarchyMeta.tinyL2Uniform();
    const tiny_sum = try tiny_cfg.multimodalParamSummary(&tiny_lm);
    const tiny_vh = try tiny_cfg.toVisionHeader(&tiny_lm);
    var tiny_manifest = try model.generateExpectedManifestWithVision(testing.allocator, &tiny_lm, &tiny_vh);
    defer tiny_manifest.deinit();
    try testing.expectEqual(tiny_sum.multimodal_total_params, try tiny_manifest.totalParameters());
    try testing.expectEqual(@as(usize, 2 + 1 + 2 * 16 + 2 + 1), tiny_sum.vision_tensor_count);

    // 4. Negative VisionConfig validation checks
    {
        var bad = cfg256;
        bad.vision_arch = .qwen25_vit;
        try testing.expectError(error.InvalidVisionConfig, bad.validate());
    }
    {
        var bad = cfg256;
        bad.vision_pos_mode = .rope_2d;
        try testing.expectError(error.InvalidVisionConfig, bad.validate());
    }
    {
        var bad = cfg256;
        bad.image_size = 500; // not divisible by 16*4=64
        try testing.expectError(error.InvalidVisionConfig, bad.validate());
    }
    {
        var bad = cfg256;
        bad.image_std = .{ 0.5, 0.0, 0.5 };
        try testing.expectError(error.InvalidVisionConfig, bad.validate());
    }
    {
        var bad = cfg256;
        bad.lm_hidden_dim = 512; // disagrees with lm256 D_1 = 576
        try testing.expectError(error.InvalidVisionConfig, bad.validateForMeta(&lm256));
    }
}

test "SigLIP ViT CPU oracle: bidirectional attention proof and cross-tile isolation" {
    const cfg = vision.VisionConfig.tinyDeterministic();
    var weights = try vision.VisionWeights.initSynthetic(testing.allocator, cfg, 1337);
    defer weights.deinit();
    try testing.expect(weights.is_synthetic_fixture);
    try testing.expectEqual(@as(u64, 1337), weights.provenance_seed);

    const h: usize = cfg.image_size; // 16
    const w: usize = cfg.image_size; // 16
    var tile_a = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, h, w });
    defer tile_a.deinit();
    var tile_b = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, h, w });
    defer tile_b.deinit();

    // Fill deterministic image gradient
    const a_data = try tile_a.asSliceMut(f32);
    const b_data = try tile_b.asSliceMut(f32);
    for (0..3) |c| {
        for (0..h) |y| {
            for (0..w) |x| {
                const idx = c * h * w + y * w + x;
                const val: f32 = (@as(f32, @floatFromInt(y * w + x)) / 255.0) * 2.0 - 1.0 + @as(f32, @floatFromInt(c)) * 0.15;
                a_data[idx] = val;
                b_data[idx] = val;
            }
        }
    }

    // Perturb ONLY the LAST patch (py=3, px=3 => y in 12..16, x in 12..16)
    for (0..3) |c| {
        for (12..16) |y| {
            for (12..16) |x| {
                b_data[c * h * w + y * w + x] += 3.5;
            }
        }
    }

    var trace_a = try vision.encodeTileWithTrace(testing.allocator, &weights, &tile_a);
    defer trace_a.deinit();
    var trace_b = try vision.encodeTileWithTrace(testing.allocator, &weights, &tile_b);
    defer trace_b.deinit();

    const d_v: usize = cfg.vision_hidden_dim;
    const lm_dim: usize = cfg.lm_hidden_dim;

    // 1. Before attention (post_patch_pos): patch 0 is STRICTLY unchanged (0.0 diff), last patch (15) changes.
    const pp_a = try trace_a.post_patch_pos.asSliceConst(f32);
    const pp_b = try trace_b.post_patch_pos.asSliceConst(f32);
    var patch0_pre_diff: f32 = 0.0;
    for (0..d_v) |d| {
        patch0_pre_diff = @max(patch0_pre_diff, @abs(pp_a[d] - pp_b[d]));
    }
    try testing.expectEqual(@as(f32, 0.0), patch0_pre_diff);

    var last_patch_pre_diff: f32 = 0.0;
    for (0..d_v) |d| {
        last_patch_pre_diff = @max(last_patch_pre_diff, @abs(pp_a[15 * d_v + d] - pp_b[15 * d_v + d]));
    }
    try testing.expect(last_patch_pre_diff > 1e-3);

    // 2. After bidirectional ViT layers (post_ln): patch 0 MUST change (opposite of causal LM!).
    const pl_a = try trace_a.post_ln.asSliceConst(f32);
    const pl_b = try trace_b.post_ln.asSliceConst(f32);
    var patch0_post_diff: f32 = 0.0;
    for (0..d_v) |d| {
        patch0_post_diff = @max(patch0_post_diff, @abs(pl_a[d] - pl_b[d]));
    }
    try testing.expect(patch0_post_diff > 1e-4);

    // 3. Visual token 0 (projected) MUST also reflect the perturbation in the bottom-right patch.
    const proj_a = try trace_a.projected.asSliceConst(f32);
    const proj_b = try trace_b.projected.asSliceConst(f32);
    var vtok0_diff: f32 = 0.0;
    for (0..lm_dim) |d| {
        vtok0_diff = @max(vtok0_diff, @abs(proj_a[d] - proj_b[d]));
    }
    try testing.expect(vtok0_diff > 1e-5);

    // 4. Cross-tile block-diagonal isolation: perturbing tile 1 MUST leave tile 0 bit-identical!
    var batch1 = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 2, 3, h, w });
    defer batch1.deinit();
    var batch2 = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 2, 3, h, w });
    defer batch2.deinit();
    const tile_elems = 3 * h * w;
    const b1_slice = try batch1.asSliceMut(f32);
    const b2_slice = try batch2.asSliceMut(f32);
    @memcpy(b1_slice[0..tile_elems], a_data);
    @memcpy(b1_slice[tile_elems .. 2 * tile_elems], a_data);
    @memcpy(b2_slice[0..tile_elems], a_data);
    @memcpy(b2_slice[tile_elems .. 2 * tile_elems], b_data);

    var out1 = try vision.encodeTiles(testing.allocator, &weights, &batch1);
    defer out1.deinit();
    var out2 = try vision.encodeTiles(testing.allocator, &weights, &batch2);
    defer out2.deinit();

    try testing.expectEqualSlices(usize, &.{ 8, lm_dim }, out1.desc.shape.slice());
    const o1 = try out1.asSliceConst(f32);
    const o2 = try out2.asSliceConst(f32);
    try testing.expectEqualSlices(f32, o1[0 .. 4 * lm_dim], o2[0 .. 4 * lm_dim]);
    try testing.expect(!std.mem.eql(f32, o1[4 * lm_dim .. 8 * lm_dim], o2[4 * lm_dim .. 8 * lm_dim]));

    // 5. Resolution-interpolated pos_embed check (32x32 input on 16x16 base config -> 16 visual tokens)
    var tile_hi = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 32, 32 });
    defer tile_hi.deinit();
    const hi_slice = try tile_hi.asSliceMut(f32);
    for (hi_slice, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 29)) * 0.05 - 0.5;
    var out_hi = try vision.encodeTile(testing.allocator, &weights, &tile_hi);
    defer out_hi.deinit();
    try testing.expectEqualSlices(usize, &.{ 16, lm_dim }, out_hi.desc.shape.slice());
    for (try out_hi.asSliceConst(f32)) |v| try testing.expect(std.math.isFinite(v));
}

test "Spatial pixel-shuffle exact indices, projector variants, and deterministic golden reproducibility" {
    // 1. Analytic 2x2 pixel-shuffle verification on 4x4 patch grid, D_v = 3
    // Encode each patch (py, px) channel d as: py * 1000 + px * 100 + d
    const h_p: usize = 4;
    const w_p: usize = 4;
    const d_v: usize = 3;
    const s: usize = 2;
    var tokens: [h_p * w_p * d_v]f32 = undefined;
    for (0..h_p) |py| {
        for (0..w_p) |px| {
            for (0..d_v) |d| {
                tokens[(py * w_p + px) * d_v + d] = @floatFromInt(py * 1000 + px * 100 + d);
            }
        }
    }

    var merged: [4 * (s * s * d_v)]f32 = undefined;
    vision.pixelShuffleMerge(&tokens, h_p, w_p, d_v, s, &merged);

    // Verify every single merged token (my, mx), sub-patch (sh, sw), channel d
    for (0..2) |my| {
        for (0..2) |mx| {
            const tok_base = (my * 2 + mx) * (s * s * d_v);
            for (0..s) |sh| {
                for (0..s) |sw| {
                    const py = my * s + sh;
                    const px = mx * s + sw;
                    for (0..d_v) |d| {
                        const got = merged[tok_base + (sh * s + sw) * d_v + d];
                        const expected: f32 = @floatFromInt(py * 1000 + px * 100 + d);
                        try testing.expectEqual(expected, got);
                    }
                }
            }
        }
    }

    // 2. Exact tanh-GELU and LayerNorm spot checks
    try testing.expectApproxEqAbs(@as(f32, 0.0), vision.geluTanhScalar(0.0), 1e-7);
    try testing.expectApproxEqAbs(@as(f32, 0.84119199), vision.geluTanhScalar(1.0), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -0.15880801), vision.geluTanhScalar(-1.0), 1e-6);

    const ln_in = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const ln_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const ln_b = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    var ln_out: [4]f32 = undefined;
    vision.layerNormVec(&ln_in, &ln_w, &ln_b, 1e-6, &ln_out);
    // mean=2.5, var=1.25, std=sqrt(1.250001)=1.1180344
    try testing.expectApproxEqAbs(@as(f32, -1.3416402), ln_out[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.3416402), ln_out[3], 1e-5);

    // 3. Deterministic golden reproducibility across independent VisionWeights instances & all 3 projector types
    const proj_types = [_]struct { pt: model.ProjectorType, hid: u32 }{
        .{ .pt = .linear_no_bias, .hid = 0 },
        .{ .pt = .linear_bias, .hid = 0 },
        .{ .pt = .mlp_gelu_2layer, .hid = 24 },
    };

    var tile = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 16, 16 });
    defer tile.deinit();
    const tile_slice = try tile.asSliceMut(f32);
    for (tile_slice, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.1 - 0.8;

    for (proj_types) |pc| {
        var cfg = vision.VisionConfig.tinyDeterministic();
        cfg.projector_type = pc.pt;
        cfg.projector_hidden_dim = pc.hid;

        var w1 = try vision.VisionWeights.initSynthetic(testing.allocator, cfg, 9001);
        defer w1.deinit();
        var w2 = try vision.VisionWeights.initSynthetic(testing.allocator, cfg, 9001);
        defer w2.deinit();

        var y1 = try vision.encodeTile(testing.allocator, &w1, &tile);
        defer y1.deinit();
        var y2 = try vision.encodeTile(testing.allocator, &w2, &tile);
        defer y2.deinit();

        try testing.expectEqualSlices(usize, &.{ 4, cfg.lm_hidden_dim }, y1.desc.shape.slice());
        try testing.expectEqualSlices(f32, try y1.asSliceConst(f32), try y2.asSliceConst(f32));
        for (try y1.asSliceConst(f32)) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "Native Apple ImageIO/CoreGraphics PNG decode, resize, normalize, tiling, and error handling" {
    // 1. Construct a 4x3 RGB PNG purely in Zig memory (zero binary fixtures on disk!)
    const w: u32 = 4;
    const h: u32 = 3;
    const rgb = [_]u8{
        // Row 0
        255, 0,  0,  0,   255, 0,  0,  0,   255, 255, 255, 255,
        // Row 1
        0,   0,  0,  128, 64,  32, 16, 200, 90,  240, 120, 60,
        // Row 2
        10,  20, 30, 40,  50,  60, 70, 80,  90,  100, 150, 200,
    };

    const png_bytes = try encodeMinimalRgbPng(testing.allocator, w, h, &rgb);
    defer testing.allocator.free(png_bytes);

    // 2. Decode from memory via native Apple ImageIO / CoreGraphics
    var decoded = try vision.decodeMemory(png_bytes, 1024);
    defer decoded.deinit();

    try testing.expectEqual(w, decoded.width);
    try testing.expectEqual(h, decoded.height);
    for (0..h) |y| {
        for (0..w) |x| {
            const px = decoded.pixelAt(@intCast(x), @intCast(y));
            const off = (y * w + x) * 3;
            try testing.expectEqual(rgb[off + 0], px[0]);
            try testing.expectEqual(rgb[off + 1], px[1]);
            try testing.expectEqual(rgb[off + 2], px[2]);
        }
    }

    // 3. Also verify decodeFile round-trip via temporary file
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "probe.png", .data = png_bytes });
    const abs_path = try tmp.dir.realPathFileAlloc(testing.io, "probe.png", testing.allocator);
    defer testing.allocator.free(abs_path);

    var decoded_file = try vision.decodeFile(abs_path, 1024);
    defer decoded_file.deinit();
    try testing.expectEqual(w, decoded_file.width);
    try testing.expectEqual(h, decoded_file.height);
    try testing.expectEqualSlices(u8, decoded.pixelsConst(), decoded_file.pixelsConst());

    // 4. Verify pure-Zig deterministic bilinear resize & planar CHW normalization
    var resized = try vision.resizeRgba8Bilinear(testing.allocator, decoded.view(), 16, 16);
    defer resized.deinit();
    try testing.expectEqual(@as(u32, 16), resized.width);
    try testing.expectEqual(@as(u32, 16), resized.height);

    // Normalization formula verification on decoded 4x3 image directly
    const mean = [3]f32{ 0.5, 0.5, 0.5 };
    const std_dev = [3]f32{ 0.5, 0.5, 0.5 };
    var norm = try vision.normalizeToPlanarChw(testing.allocator, decoded.view(), mean, std_dev);
    defer norm.deinit();
    try testing.expectEqualSlices(usize, &.{ 3, h, w }, norm.desc.shape.slice());

    const norm_f32 = try norm.asSliceConst(f32);
    const plane = @as(usize, w) * @as(usize, h);
    // Pixel (0, 0) is (255, 0, 0) -> (+1.0, -1.0, -1.0)
    try testing.expectApproxEqAbs(@as(f32, 1.0), norm_f32[0 * plane + 0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -1.0), norm_f32[1 * plane + 0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -1.0), norm_f32[2 * plane + 0], 1e-6);
    // Pixel (1, 1) is (128, 64, 32)
    const idx11 = 1 * w + 1;
    try testing.expectApproxEqAbs((128.0 / 255.0 - 0.5) / 0.5, norm_f32[0 * plane + idx11], 1e-6);
    try testing.expectApproxEqAbs((64.0 / 255.0 - 0.5) / 0.5, norm_f32[1 * plane + idx11], 1e-6);
    try testing.expectApproxEqAbs((32.0 / 255.0 - 0.5) / 0.5, norm_f32[2 * plane + idx11], 1e-6);

    // 5. Verify SmolVLM multi-tile splitting + end-to-end ViT encoding
    var wide = try vision.RgbaImage.initZeroed(testing.allocator, 40, 20);
    defer wide.deinit();
    const wide_px = wide.pixelsMut();
    for (0..wide_px.len) |i| wide_px[i] = @intCast((i * 17) % 256);

    var tiled = try vision.tileImage(testing.allocator, wide.view(), .{
        .tile_size = 16,
        .max_tiles = 4,
        .include_global = true,
    });
    defer tiled.deinit();
    // 2:1 aspect ratio -> 1x2 grid + 1 global thumbnail = 3 tiles
    try testing.expectEqual(@as(u32, 1), tiled.grid_rows);
    try testing.expectEqual(@as(u32, 2), tiled.grid_cols);
    try testing.expect(tiled.has_global_tile);
    try testing.expectEqual(@as(usize, 3), tiled.tiles.len);

    var batch_chw = try tiled.normalizeToBatchChw(testing.allocator, mean, std_dev);
    defer batch_chw.deinit();
    try testing.expectEqualSlices(usize, &.{ 3, 3, 16, 16 }, batch_chw.desc.shape.slice());

    const cfg = vision.VisionConfig.tinyDeterministic();
    var weights = try vision.VisionWeights.initSynthetic(testing.allocator, cfg, 77);
    defer weights.deinit();
    var encoded = try vision.encodeTiles(testing.allocator, &weights, &batch_chw);
    defer encoded.deinit();
    try testing.expectEqualSlices(usize, &.{ 12, cfg.lm_hidden_dim }, encoded.desc.shape.slice());

    // 6. Negative tests: corrupt, truncated, empty, oversized, and missing file
    try testing.expectError(error.CorruptImageData, vision.decodeMemory(&.{}, 1024));
    const truncated = png_bytes[0 .. png_bytes.len - 18];
    try testing.expectError(error.CorruptImageData, vision.decodeMemory(truncated, 1024));
    const bogus_res = vision.decodeMemory("NOT_A_VALID_IMAGE_STREAM_1234567890", 1024);
    try testing.expect(bogus_res == error.UnsupportedFormat or bogus_res == error.CorruptImageData);
    try testing.expectError(error.ImageDimensionsExceeded, vision.decodeMemory(png_bytes, 2));
    try testing.expectError(error.FileNotFound, vision.decodeFile("/nonexistent/refract/missing_image_v1.png", 1024));
}

test "RFRT text-only and multimodal round-trip with VisionWeights" {
    const lm_meta = model.HierarchyMeta.tinyL2Uniform();
    const vis_cfg = vision.VisionConfig.tinyDeterministic();
    const vh = try vis_cfg.toVisionHeader(&lm_meta);

    // 1. Text-only RFRT checkpoint fails requireVision()
    const text_bytes = try model.serializeSyntheticFixture(testing.allocator, lm_meta, 501);
    defer testing.allocator.free(text_bytes);
    var text_reader = try model.CheckpointReader.openBorrowed(testing.allocator, text_bytes);
    defer text_reader.deinit();
    try testing.expectEqual(model.FORMAT_VERSION, text_reader.formatVersion());
    try testing.expect(!text_reader.hasVision());
    try testing.expect(text_reader.visionHeader() == null);
    try testing.expectError(error.ModelDoesNotSupportVision, text_reader.requireVision());
    try testing.expectError(error.ModelDoesNotSupportVision, vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &text_reader));

    // 2. Text-only checkpoint via serializeSyntheticFixtureWithVision(..., null)
    const text_null_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, null, 502);
    defer testing.allocator.free(text_null_bytes);
    var text_null_reader = try model.CheckpointReader.openBorrowed(testing.allocator, text_null_bytes);
    defer text_null_reader.deinit();
    try testing.expectEqual(model.FORMAT_VERSION, text_null_reader.formatVersion());
    try testing.expect(!text_null_reader.hasVision());
    try testing.expectError(error.ModelDoesNotSupportVision, text_null_reader.requireVision());

    // 3. Full multimodal RFRT round-trip: stage LM + VisionWeights -> write -> read -> reload -> bit-identical ViT!
    var src_vision = try vision.VisionWeights.initSynthetic(testing.allocator, vis_cfg, 2026);
    defer src_vision.deinit();

    var writer = try model.CheckpointWriter.initWithVision(
        testing.allocator,
        lm_meta,
        vh,
        model.Provenance.syntheticFixture(2026),
    );
    defer writer.deinit();

    // Reuse LM tensors from text_reader
    for (text_reader.entries()) |entry| {
        var hv = try text_reader.tensorHostView(entry.name);
        defer hv.deinit();
        try writer.addHostTensor(entry.name, &hv);
    }
    try src_vision.stageToCheckpointWriter(&writer);

    const mm_bytes = try writer.writeToOwnedBytes(testing.allocator);
    defer testing.allocator.free(mm_bytes);

    var mm_reader = try model.CheckpointReader.openBorrowed(testing.allocator, mm_bytes);
    defer mm_reader.deinit();

    try testing.expectEqual(model.FORMAT_VERSION, mm_reader.formatVersion());
    try testing.expect(mm_reader.hasVision());
    try testing.expect(mm_reader.visionHeader().?.eql(vh));

    const summary = try vis_cfg.multimodalParamSummary(&lm_meta);
    try testing.expectEqual(summary.multimodal_total_params, mm_reader.totalParameters());
    try testing.expectEqual(summary.total_tensor_count, mm_reader.tensorCount());

    // Verify strict WeightGroup.vision_tower isolation!
    var vision_group_count: usize = 0;
    for (mm_reader.entries()) |entry| {
        const is_vision_name = std.mem.startsWith(u8, entry.name, "vision.");
        if (is_vision_name) {
            try testing.expectEqual(model.WeightGroup.vision_tower, entry.group);
            vision_group_count += 1;
        } else {
            try testing.expect(entry.group != .vision_tower);
        }
    }
    try testing.expectEqual(summary.vision_tensor_count, vision_group_count);

    // Reload VisionWeights and prove bit-identical ViT output
    var loaded_vision = try vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &mm_reader);
    defer loaded_vision.deinit();
    try testing.expect(loaded_vision.config.eql(vis_cfg));

    var tile = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 16, 16 });
    defer tile.deinit();
    const ts = try tile.asSliceMut(f32);
    for (ts, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 23)) * 0.08 - 0.9;

    var y_src = try vision.encodeTile(testing.allocator, &src_vision, &tile);
    defer y_src.deinit();
    var y_loaded = try vision.encodeTile(testing.allocator, &loaded_vision, &tile);
    defer y_loaded.deinit();
    try testing.expectEqualSlices(f32, try y_src.asSliceConst(f32), try y_loaded.asSliceConst(f32));

    // 4. Verify BF16 multimodal synthetic fixture + injection_level = .level_0 and .level_top round-trips
    for ([_]vision.InjectionLevel{ .level_0, .level_1, .level_top }) |inj| {
        var bf16_lm = model.HierarchyMeta.tinyL2ExactRec();
        bf16_lm.dtype = .bf16;
        var bf16_cfg = vision.VisionConfig.tinyExactRec();
        bf16_cfg.injection_level = inj;
        bf16_cfg.lm_hidden_dim = if (inj == .level_0) bf16_lm.enc_embed_dim else bf16_lm.levels[0].hidden_dim;
        const bf16_vh = try bf16_cfg.toVisionHeader(&bf16_lm);

        const bf16_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, bf16_lm, bf16_vh, 303);
        defer testing.allocator.free(bf16_bytes);

        var bf16_reader = try model.CheckpointReader.openBorrowed(testing.allocator, bf16_bytes);
        defer bf16_reader.deinit();

        var bf16_vis = try vision.VisionWeights.loadFromCheckpointReader(testing.allocator, &bf16_reader);
        defer bf16_vis.deinit();
        try testing.expectEqual(bf16_cfg.lm_hidden_dim, bf16_vis.config.lm_hidden_dim);
    }
}

test "RFRT strict anti-spoofing: all vision guards verified negatively" {
    const lm_meta = model.HierarchyMeta.tinyL2ExactRec();
    const vis_cfg = vision.VisionConfig.tinyExactRec();
    const vh = try vis_cfg.toVisionHeader(&lm_meta);

    var vh_bytes: [model.VISION_HEADER_SIZE]u8 = undefined;
    serializeVisionHeader(&vh_bytes, vh);

    var mm_manifest = try model.generateExpectedManifestWithVision(testing.allocator, &lm_meta, &vh);
    defer mm_manifest.deinit();
    var mm_dims: std.ArrayList(u64) = .empty;
    defer mm_dims.deinit(testing.allocator);
    const mm_entries = try manifestToRawEntries(testing.allocator, &mm_manifest, &mm_dims);
    defer testing.allocator.free(mm_entries);

    var lm_manifest = try model.generateExpectedManifest(testing.allocator, &lm_meta);
    defer lm_manifest.deinit();
    var lm_dims: std.ArrayList(u64) = .empty;
    defer lm_dims.deinit(testing.allocator);
    const lm_entries = try manifestToRawEntries(testing.allocator, &lm_manifest, &lm_dims);
    defer testing.allocator.free(lm_entries);

    // Guard 1: Unsupported version (2) -> UnsupportedFormatVersion; unsupported flag bit -> UnsupportedFlags
    {
        const bad_ver = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .version = 2,
            .flags = model.FLAG_HAS_VISION_TOWER,
            .vision_bytes = vh_bytes,
            .entries = mm_entries,
        });
        defer testing.allocator.free(bad_ver);
        try testing.expectError(error.UnsupportedFormatVersion, model.validateBytes(testing.allocator, bad_ver));

        const bad_flag = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .version = model.FORMAT_VERSION,
            .flags = model.FLAG_HAS_VISION_TOWER | (1 << 6),
            .vision_bytes = vh_bytes,
            .entries = mm_entries,
        });
        defer testing.allocator.free(bad_flag);
        try testing.expectError(error.UnsupportedFlags, model.validateBytes(testing.allocator, bad_flag));
    }

    // Guard 2: VisionHeader required iff FLAG_HAS_VISION_TOWER + zeroed reserved bytes
    {
        // Flag set, VisionHeader missing
        const missing_vh = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .flags = model.FLAG_HAS_VISION_TOWER,
            .vision_bytes = null,
            .entries = mm_entries,
        });
        defer testing.allocator.free(missing_vh);
        try testing.expectError(error.InvalidMetadataSize, model.validateBytes(testing.allocator, missing_vh));

        // Flag clear, VisionHeader smuggled
        const smuggled_vh = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .flags = 0,
            .vision_bytes = vh_bytes,
            .entries = lm_entries,
        });
        defer testing.allocator.free(smuggled_vh);
        try testing.expectError(error.InvalidMetadataSize, model.validateBytes(testing.allocator, smuggled_vh));

        // Non-zero byte inside VisionHeader.reserved[80..96]
        var bad_pad = vh_bytes;
        bad_pad[95] = 0x01;
        const pad_buf = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .vision_bytes = bad_pad,
            .entries = mm_entries,
        });
        defer testing.allocator.free(pad_buf);
        try testing.expectError(error.NonZeroPadding, model.validateBytes(testing.allocator, pad_buf));
    }

    // Guard 3: VisionHeader dimension & consistency guards (injection_level, image_token_id, projector output dim)
    {
        // injection_level > num_levels (3 > 2)
        var bad_inj = vh;
        bad_inj.injection_level = 3;
        var vb: [model.VISION_HEADER_SIZE]u8 = undefined;
        serializeVisionHeader(&vb, bad_inj);
        const buf = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .vision_bytes = vb,
            .entries = mm_entries,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.InvalidVisionConfig, model.validateBytes(testing.allocator, buf));
    }
    {
        // image_token_id >= vocab_size
        var bad_tok = vh;
        bad_tok.image_token_id = lm_meta.vocab_size;
        var vb: [model.VISION_HEADER_SIZE]u8 = undefined;
        serializeVisionHeader(&vb, bad_tok);
        const buf = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .vision_bytes = vb,
            .entries = mm_entries,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.InvalidVisionConfig, model.validateBytes(testing.allocator, buf));
    }
    {
        // Projector output rows mismatch targetInjectionDim(injection_level = 1) = D_1 (16 -> 8)
        const bad_proj = try testing.allocator.alloc(RawEntry, mm_entries.len);
        defer testing.allocator.free(bad_proj);
        @memcpy(bad_proj, mm_entries);
        const last_idx = bad_proj.len - 1;
        try testing.expectEqualStrings("vision.projector.weight", bad_proj[last_idx].name);
        const wrong_dims = [_]u64{ 8, bad_proj[last_idx].dims[1] };
        bad_proj[last_idx].dims = &wrong_dims;
        bad_proj[last_idx].byte_size = 8 * bad_proj[last_idx].dims[1] * 4;
        const buf = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .vision_bytes = vh_bytes,
            .entries = bad_proj,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.TensorShapeMismatch, model.validateBytes(testing.allocator, buf));
    }

    // Guard 4: Stray vision.* tensor on text-only checkpoint -> UnexpectedTensor
    {
        var extra = try testing.allocator.alloc(RawEntry, lm_entries.len + 1);
        defer testing.allocator.free(extra);
        @memcpy(extra[0..lm_entries.len], lm_entries);
        const last = lm_entries[lm_entries.len - 1];
        const next_off = try model.schema.alignUpU64(last.payload_rel_offset + last.byte_size, model.PAYLOAD_ALIGNMENT);
        const d = [_]u64{8};
        extra[lm_entries.len] = .{
            .name = "vision.patch_embed.bias",
            .dtype_tag = @backingInt(core.DType.f32),
            .dims = &d,
            .payload_rel_offset = next_off,
            .byte_size = 8 * 4,
        };
        const buf = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .flags = 0,
            .vision_bytes = null,
            .entries = extra,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.UnexpectedTensor, model.validateBytes(testing.allocator, buf));
    }

    // Guard 5: Missing vision tensor, extra vision tensor, and 1-bit flip in VisionHeader / vision payload
    {
        // Drop last tensor (vision.projector.weight)
        const missing_buf = try buildRawCheckpoint(testing.allocator, lm_meta, .{
            .vision_bytes = vh_bytes,
            .entries = mm_entries[0 .. mm_entries.len - 1],
        });
        defer testing.allocator.free(missing_buf);
        try testing.expectError(error.MissingTensor, model.validateBytes(testing.allocator, missing_buf));

        // 1-bit corruption inside VisionHeader -> ChecksumMismatch
        const valid_mm = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 808);
        defer testing.allocator.free(valid_mm);
        const flip_vh = try testing.allocator.dupe(u8, valid_mm);
        defer testing.allocator.free(flip_vh);
        // Flip a bit in image_mean[0] (stays finite, so fails strictly on SHA-256!)
        const vh_base: usize = model.FIXED_HEADER_SIZE + model.schema.META_BASE_SIZE + lm_meta.num_levels * model.schema.LEVEL_META_SIZE;
        flip_vh[vh_base + 48] ^= 0x01;
        try testing.expectError(error.ChecksumMismatch, model.validateBytes(testing.allocator, flip_vh));

        // 1-bit corruption inside vision payload -> ChecksumMismatch
        const flip_payload = try testing.allocator.dupe(u8, valid_mm);
        defer testing.allocator.free(flip_payload);
        flip_payload[flip_payload.len - model.SHA256_SIZE - 8] ^= 0x01;
        try testing.expectError(error.ChecksumMismatch, model.validateBytes(testing.allocator, flip_payload));
    }
}
