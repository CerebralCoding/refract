const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;

const RawEntrySpec = struct {
    name: []const u8,
    dtype_tag: u8,
    dims: []const u64,
    payload_rel_offset: u64,
    byte_size: u64,
};

const RawBuildOptions = struct {
    magic: [4]u8 = model.MAGIC,
    version: u32 = model.FORMAT_VERSION,
    flags: u32 = 0,
    is_synthetic_fixture: bool = true,
    arch_tag: []const u8 = model.ARCH_TAG,
    spec_version: []const u8 = model.DEFAULT_SPEC_VERSION,
    seed: u64 = 12345,
    payload_size_override: ?u64 = null,
    payload_alignment: u32 = model.PAYLOAD_ALIGNMENT,
    entries: []const RawEntrySpec,
    recompute_sha256: bool = true,
};

fn writeU16Le(buf: []u8, off: usize, v: u16) void {
    std.mem.writeInt(u16, buf[off..][0..2], v, .little);
}

fn writeU32Le(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

fn writeU64Le(buf: []u8, off: usize, v: u64) void {
    std.mem.writeInt(u64, buf[off..][0..8], v, .little);
}

/// Constructs a raw RFRT container with arbitrary custom table/header fields and a valid SHA-256
/// trailer so negative tests prove structural/anti-spoofing rejection independent of checksums.
fn buildRawCheckpoint(
    allocator: std.mem.Allocator,
    meta: model.HierarchyMeta,
    opts: RawBuildOptions,
) ![]align(64) u8 {
    var table_size: u64 = 0;
    var max_end: u64 = 0;
    for (opts.entries) |e| {
        table_size += 8 + @as(u64, e.dims.len) * 8 + 16 + e.name.len;
        const end = std.math.add(u64, e.payload_rel_offset, e.byte_size) catch 0;
        if (end > max_end) max_end = end;
    }

    const meta_offset: u64 = model.FIXED_HEADER_SIZE;
    const meta_size: u64 = model.schema.META_BASE_SIZE + @as(u64, meta.num_levels) * model.schema.LEVEL_META_SIZE;
    const table_offset = meta_offset + meta_size;
    const payload_offset = try model.schema.alignUpU64(table_offset + table_size, model.PAYLOAD_ALIGNMENT);
    const payload_size = opts.payload_size_override orelse try model.schema.alignUpU64(max_end, model.PAYLOAD_ALIGNMENT);
    const trailer_offset = payload_offset + payload_size;
    const total_size: usize = @intCast(trailer_offset + model.SHA256_SIZE);

    const out = try allocator.alignedAlloc(u8, .@"64", total_size);
    @memset(out, 0);

    // Header
    @memcpy(out[0..4], &opts.magic);
    writeU32Le(out, 4, opts.version);
    writeU32Le(out, 8, opts.flags);
    writeU32Le(out, 12, model.FIXED_HEADER_SIZE);
    const arch_len: usize = @min(opts.arch_tag.len, model.schema.ARCH_TAG_FIELD_LEN);
    @memcpy(out[16 .. 16 + arch_len], opts.arch_tag[0..arch_len]);
    const spec_len: usize = @min(opts.spec_version.len, model.schema.SPEC_VERSION_FIELD_LEN);
    @memcpy(out[48 .. 48 + spec_len], opts.spec_version[0..spec_len]);
    writeU64Le(out, 64, opts.seed);
    writeU64Le(out, 72, meta_offset);
    writeU64Le(out, 80, meta_size);
    writeU64Le(out, 88, table_offset);
    writeU64Le(out, 96, table_size);
    writeU64Le(out, 104, payload_offset);
    writeU64Le(out, 112, payload_size);
    writeU32Le(out, 120, @intCast(opts.entries.len));
    writeU32Le(out, 124, opts.payload_alignment);

    // Metadata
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

    // Table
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

    if (opts.recompute_sha256) {
        const t_off: usize = @intCast(trailer_offset);
        const digest = model.computeTrailerSha256(out[0..t_off]);
        @memcpy(out[t_off .. t_off + model.SHA256_SIZE], &digest);
    }

    return out;
}

fn manifestToRawEntries(
    allocator: std.mem.Allocator,
    manifest: *const model.ExpectedManifest,
    dims_storage: *std.ArrayList(u64),
) ![]RawEntrySpec {
    const raw = try allocator.alloc(RawEntrySpec, manifest.tensors.len);
    var rel_off: u64 = 0;

    // Pre-size dims_storage so slices stay stable.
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

test "exact parameter counts and canonical manifests match PHOTON_SPEC §8.2 and §8.3" {
    const cases = [_]struct {
        meta: model.HierarchyMeta,
        expected_params: u64,
        expected_meta_ctx: u64,
    }{
        .{ .meta = model.HierarchyMeta.tinyL1(), .expected_params = 49_060, .expected_meta_ctx = 4 },
        .{ .meta = model.HierarchyMeta.tinyL2Uniform(), .expected_params = 96_708, .expected_meta_ctx = 16 },
        .{ .meta = model.HierarchyMeta.tinyL2Nonuniform(), .expected_params = 95_108, .expected_meta_ctx = 6 },
        .{ .meta = model.HierarchyMeta.tinyL3Nonuniform(), .expected_params = 73_732, .expected_meta_ctx = 12 },
        .{ .meta = model.HierarchyMeta.tinyL2ExactRec(), .expected_params = 13_634, .expected_meta_ctx = 4 },
        .{ .meta = model.HierarchyMeta.published600M(.zeros), .expected_params = 646_825_092, .expected_meta_ctx = 16 },
        .{ .meta = model.HierarchyMeta.published600M(.learned), .expected_params = 646_826_756, .expected_meta_ctx = 16 },
        .{ .meta = model.HierarchyMeta.published900M(.zeros), .expected_params = 907_621_124, .expected_meta_ctx = 16 },
        .{ .meta = model.HierarchyMeta.published900M(.learned), .expected_params = 907_622_916, .expected_meta_ctx = 16 },
        .{ .meta = model.HierarchyMeta.published1_2B(.zeros), .expected_params = 1_230_023_044, .expected_meta_ctx = 16 },
        .{ .meta = model.HierarchyMeta.published1_2B(.learned), .expected_params = 1_230_024_964, .expected_meta_ctx = 16 },
    };

    for (cases) |c| {
        try c.meta.validate();
        try testing.expectEqual(c.expected_meta_ctx, try c.meta.metaContextSize());
        try testing.expectEqual(c.expected_params, try c.meta.totalParameters());

        var manifest = try model.generateExpectedManifest(testing.allocator, &c.meta);
        defer manifest.deinit();
        try testing.expectEqual(c.expected_params, try manifest.totalParameters());
        try testing.expectEqual(try c.meta.expectedTensorCount(), manifest.tensors.len);
    }

    // Verify pos_linear and linear chunker variants produce exact expected parameter deltas.
    const pos_meta = try model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 8,
        .hidden_dim = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{ 2, 2 },
        .prefix_lens = &.{ 2, 2 },
        .chunker_types = &.{ .concat, .pos_linear },
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
    });
    // pos_linear has identical param count to rmsnorm_linear (4D^2+5D -> C_2*D_1*D_2 + C_2*D_1 + D_2)
    try testing.expectEqual(@as(u64, 13_634), try pos_meta.totalParameters());

    const linear_meta = try model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 8,
        .hidden_dim = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{ 2, 2 },
        .prefix_lens = &.{ 2, 2 },
        .chunker_types = &.{ .concat, .linear },
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
    });
    // linear omits the C_2 * D_1 = 32 norm/pos parameters
    try testing.expectEqual(@as(u64, 13_634 - 32), try linear_meta.totalParameters());
}

test "round-trip serialization and deserialization for L=1, L=2, L=3, and nonuniform C=(2,3)" {
    const configs = [_]struct {
        name: []const u8,
        meta: model.HierarchyMeta,
        seed: u64,
    }{
        .{ .name = "tiny_l1.rfrt", .meta = model.HierarchyMeta.tinyL1(), .seed = 101 },
        .{ .name = "tiny_l2_uniform.rfrt", .meta = model.HierarchyMeta.tinyL2Uniform(), .seed = 202 },
        .{ .name = "tiny_l2_nonuniform.rfrt", .meta = model.HierarchyMeta.tinyL2Nonuniform(), .seed = 303 },
        .{ .name = "tiny_l3_nonuniform.rfrt", .meta = model.HierarchyMeta.tinyL3Nonuniform(), .seed = 404 },
    };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    for (configs) |cfg| {
        const bytes_a = try model.serializeSyntheticFixture(testing.allocator, cfg.meta, cfg.seed);
        defer testing.allocator.free(bytes_a);

        // Determinism: identical seed produces byte-identical checkpoint.
        const bytes_b = try model.serializeSyntheticFixture(testing.allocator, cfg.meta, cfg.seed);
        defer testing.allocator.free(bytes_b);
        try testing.expectEqualSlices(u8, bytes_a, bytes_b);

        // Zero-copy borrowed read
        var reader_mem = try model.CheckpointReader.openBorrowed(testing.allocator, bytes_a);
        defer reader_mem.deinit();

        try testing.expect(reader_mem.meta().eql(&cfg.meta));
        try testing.expect(reader_mem.provenance().is_synthetic_fixture);
        try testing.expectEqual(cfg.seed, reader_mem.provenance().seed);
        try testing.expectEqualStrings(model.DEFAULT_SPEC_VERSION, reader_mem.provenance().specVersion());
        try testing.expectEqual(try cfg.meta.totalParameters(), reader_mem.totalParameters());

        // Write to disk and reload via openFile (64-byte aligned)
        try tmp.dir.writeFile(testing.io, .{ .sub_path = cfg.name, .data = bytes_a });
        var reader_file = try model.CheckpointReader.openFile(testing.allocator, tmp.dir, testing.io, cfg.name);
        defer reader_file.deinit();

        try testing.expectEqualSlices(u8, &reader_mem.sha256(), &reader_file.sha256());
        try testing.expectEqual(reader_mem.tensorCount(), reader_file.tensorCount());

        // Verify every tensor is 64-byte aligned, zero-copy, and matches between memory and file reads.
        for (reader_mem.entries()) |entry| {
            const slice_mem = try reader_mem.tensorSlice(f32, entry.name);
            const slice_file = try reader_file.tensorSlice(f32, entry.name);
            try testing.expectEqual(@as(usize, 0), @intFromPtr(slice_mem.ptr) % model.PAYLOAD_ALIGNMENT);
            try testing.expectEqual(@as(usize, 0), @intFromPtr(slice_file.ptr) % model.PAYLOAD_ALIGNMENT);
            try testing.expectEqualSlices(f32, slice_mem, slice_file);

            var host_view = try reader_file.tensorHostView(entry.name);
            defer host_view.deinit();
            try testing.expectEqual(core.Ownership.borrowed_const, host_view.ownership());
            try testing.expectEqual(@as(usize, model.PAYLOAD_ALIGNMENT), host_view.desc.alignment);
            const host_f32 = try host_view.asSliceConst(f32);
            try testing.expectEqual(@intFromPtr(slice_file.ptr), @intFromPtr(host_f32.ptr));
        }

        // Verify key hierarchy-specific tensor names exist and are distinct.
        try testing.expect(reader_file.findEntry("enc_embed.weight") != null);
        try testing.expect(reader_file.findEntry("dec_embed.weight") != null);
        try testing.expect(reader_file.findEntry("lm_head.weight") != null);
        try testing.expect(reader_file.findEntry("start_latent") != null);
        try testing.expect(reader_file.findEntry("level.1.encoder.final_norm.weight") != null);
        try testing.expect(reader_file.findEntry("level.1.converter.weight") != null);
        try testing.expect(reader_file.findEntry("level.1.decoder.final_norm.weight") != null);
        if (cfg.meta.num_levels >= 2) {
            try testing.expect(reader_file.findEntry("level.2.chunker.norm.weight") != null);
            try testing.expect(reader_file.findEntry("level.2.encoder.final_norm.weight") != null);
            try testing.expect(reader_file.findEntry("level.2.decoder.final_norm.weight") != null);
        }
        if (cfg.meta.num_levels >= 3) {
            try testing.expect(reader_file.findEntry("level.3.chunker.proj.weight") != null);
            try testing.expect(reader_file.findEntry("level.3.converter.bias") != null);
        }
    }
}

test "CheckpointWriter canonical ordering, f16/bf16 dtypes, and start_latent_mode=zeros" {
    // BF16 with start_latent_mode = .zeros
    var meta = model.HierarchyMeta.tinyL2ExactRec();
    meta.dtype = .bf16;
    meta.start_latent_mode = .zeros;

    const fixture_bytes = try model.serializeSyntheticFixture(testing.allocator, meta, 777);
    defer testing.allocator.free(fixture_bytes);

    var r = try model.CheckpointReader.openBorrowed(testing.allocator, fixture_bytes);
    defer r.deinit();
    try testing.expect(r.findEntry("start_latent") == null);
    const emb_bf16 = try r.tensorSlice(core.Bf16, "enc_embed.weight");
    try testing.expectEqual(@as(usize, 32 * 8), emb_bf16.len);
    try testing.expectError(error.DTypeMismatch, r.tensorSlice(f32, "enc_embed.weight"));

    // Verify adding tensors in reverse order produces byte-identical output and works with writeToFile.
    var rev_writer = try model.CheckpointWriter.init(testing.allocator, meta, model.Provenance.syntheticFixture(777));
    defer rev_writer.deinit();
    var idx = r.entries().len;
    while (idx > 0) {
        idx -= 1;
        const e = r.entries()[idx];
        var hv = try r.tensorHostView(e.name);
        defer hv.deinit();
        try rev_writer.addHostTensor(e.name, &hv);
    }
    const rev_bytes = try rev_writer.writeToOwnedBytes(testing.allocator);
    defer testing.allocator.free(rev_bytes);
    try testing.expectEqualSlices(u8, fixture_bytes, rev_bytes);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try rev_writer.writeToFile(testing.allocator, tmp.dir, testing.io, "rev_bf16.rfrt");
    var r_file = try model.CheckpointReader.openFile(testing.allocator, tmp.dir, testing.io, "rev_bf16.rfrt");
    defer r_file.deinit();
    try testing.expectEqualSlices(u8, &r.sha256(), &r_file.sha256());

    // Verify WeightGroup residency assignment matches PHOTON_SPEC.md §6.5.
    try testing.expectEqual(model.WeightGroup.lower_encoder, r_file.findEntry("enc_embed.weight").?.group);
    try testing.expectEqual(model.WeightGroup.lower_encoder, r_file.findEntry("level.1.encoder.final_norm.weight").?.group);
    try testing.expectEqual(model.WeightGroup.top_encoder, r_file.findEntry("level.2.chunker.norm.weight").?.group);
    try testing.expectEqual(model.WeightGroup.top_encoder, r_file.findEntry("level.2.encoder.final_norm.weight").?.group);
    try testing.expectEqual(model.WeightGroup.decoder_and_head, r_file.findEntry("level.2.converter.weight").?.group);
    try testing.expectEqual(model.WeightGroup.decoder_and_head, r_file.findEntry("dec_embed.weight").?.group);
    try testing.expectEqual(model.WeightGroup.decoder_and_head, r_file.findEntry("lm_head.weight").?.group);

    // F16 round-trip via openCopy
    var meta_f16 = model.HierarchyMeta.tinyL1();
    meta_f16.dtype = .f16;
    const f16_bytes = try model.serializeSyntheticFixture(testing.allocator, meta_f16, 888);
    defer testing.allocator.free(f16_bytes);

    var r16 = try model.CheckpointReader.openCopy(testing.allocator, f16_bytes);
    defer r16.deinit();
    try testing.expectEqual(model.WeightGroup.top_encoder, r16.findEntry("enc_embed.weight").?.group);
    const norm_f16 = try r16.tensorSlice(f16, "level.1.encoder.final_norm.weight");
    try testing.expectEqual(@as(f16, 1.0), norm_f16[0]);
}

test "negative tests: anti-spoofing (GGUF, bad magic, plain Transformer arch, unsupported version)" {
    const meta = model.HierarchyMeta.tinyL2ExactRec();
    const valid = try model.serializeSyntheticFixture(testing.allocator, meta, 42);
    defer testing.allocator.free(valid);

    // 1. GGUF magic spoofing
    {
        const gguf_buf = try testing.allocator.dupe(u8, valid);
        defer testing.allocator.free(gguf_buf);
        @memcpy(gguf_buf[0..4], "GGUF");
        try testing.expectError(error.UnsupportedFormatGguf, model.validateBytes(testing.allocator, gguf_buf));
    }

    // Minimal GGUF header
    try testing.expectError(error.UnsupportedFormatGguf, model.validateBytes(testing.allocator, "GGUF\x03\x00\x00\x00"));

    // 2. Unknown magic
    {
        const bad_magic = try testing.allocator.dupe(u8, valid);
        defer testing.allocator.free(bad_magic);
        @memcpy(bad_magic[0..4], "FAKE");
        try testing.expectError(error.InvalidMagic, model.validateBytes(testing.allocator, bad_magic));
    }

    // 3. Unsupported version (only FORMAT_VERSION = 1 is supported)
    {
        const bad_ver = try testing.allocator.dupe(u8, valid);
        defer testing.allocator.free(bad_ver);
        writeU32Le(bad_ver, 4, 2);
        try testing.expectError(error.UnsupportedFormatVersion, model.validateBytes(testing.allocator, bad_ver));

        writeU32Le(bad_ver, 4, 3);
        try testing.expectError(error.UnsupportedFormatVersion, model.validateBytes(testing.allocator, bad_ver));

        writeU32Le(bad_ver, 4, 0);
        try testing.expectError(error.UnsupportedFormatVersion, model.validateBytes(testing.allocator, bad_ver));
    }

    // 4. Plain Transformer architecture tag spoofing (even with valid SHA-256!)
    var manifest = try model.generateExpectedManifest(testing.allocator, &meta);
    defer manifest.deinit();
    var dims_storage: std.ArrayList(u64) = .empty;
    defer dims_storage.deinit(testing.allocator);
    const raw_entries = try manifestToRawEntries(testing.allocator, &manifest, &dims_storage);
    defer testing.allocator.free(raw_entries);

    for ([_][]const u8{ "llama", "transformer", "qwen3", "photon-hierarchical-fake" }) |bad_arch| {
        const spoofed = try buildRawCheckpoint(testing.allocator, meta, .{
            .arch_tag = bad_arch,
            .entries = raw_entries,
        });
        defer testing.allocator.free(spoofed);
        try testing.expectError(error.UnsupportedArchitecture, model.validateBytes(testing.allocator, spoofed));
    }
}

test "negative tests: missing, extra, duplicate, wrong shape, and wrong dtype tensors" {
    const meta = model.HierarchyMeta.tinyL2ExactRec();
    var manifest = try model.generateExpectedManifest(testing.allocator, &meta);
    defer manifest.deinit();

    var dims_storage: std.ArrayList(u64) = .empty;
    defer dims_storage.deinit(testing.allocator);
    const base_entries = try manifestToRawEntries(testing.allocator, &manifest, &dims_storage);
    defer testing.allocator.free(base_entries);

    // 1. Missing tensor (drop last tensor, valid SHA-256)
    {
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{
            .entries = base_entries[0 .. base_entries.len - 1],
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.MissingTensor, model.validateBytes(testing.allocator, buf));

        // Writer also rejects missing tensors
        var writer = try model.CheckpointWriter.init(testing.allocator, meta, model.Provenance.syntheticFixture(1));
        defer writer.deinit();
        try testing.expectError(error.MissingTensor, writer.writeToOwnedBytes(testing.allocator));
    }

    // 2. Unexpected extra tensor (append bogus tensor, valid SHA-256)
    {
        var extra = try testing.allocator.alloc(RawEntrySpec, base_entries.len + 1);
        defer testing.allocator.free(extra);
        @memcpy(extra[0..base_entries.len], base_entries);
        const last = base_entries[base_entries.len - 1];
        const next_off = try model.schema.alignUpU64(last.payload_rel_offset + last.byte_size, model.PAYLOAD_ALIGNMENT);
        const extra_dims = [_]u64{16};
        extra[base_entries.len] = .{
            .name = "bogus.extra.weight",
            .dtype_tag = @backingInt(core.DType.f32),
            .dims = &extra_dims,
            .payload_rel_offset = next_off,
            .byte_size = 16 * 4,
        };
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = extra });
        defer testing.allocator.free(buf);
        try testing.expectError(error.UnexpectedTensor, model.validateBytes(testing.allocator, buf));

        var writer = try model.CheckpointWriter.init(testing.allocator, meta, model.Provenance.syntheticFixture(1));
        defer writer.deinit();
        const vals: [16]f32 = @splat(0.0);
        try testing.expectError(error.UnexpectedTensor, writer.addTypedSlice(f32, "bogus.extra.weight", &.{16}, &vals));
    }

    // 3. Duplicate tensor name (valid SHA-256)
    {
        var dup = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(dup);
        @memcpy(dup, base_entries);
        dup[1].name = dup[0].name;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = dup });
        defer testing.allocator.free(buf);
        try testing.expectError(error.DuplicateTensor, model.validateBytes(testing.allocator, buf));
    }

    // 4. Wrong shape (enc_embed.weight [32, 8] -> [32, 4], with matching byte_size and valid SHA-256)
    {
        var bad_shape = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(bad_shape);
        @memcpy(bad_shape, base_entries);
        const wrong_dims = [_]u64{ 32, 4 };
        bad_shape[0].dims = &wrong_dims;
        bad_shape[0].byte_size = 32 * 4 * 4;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = bad_shape });
        defer testing.allocator.free(buf);
        try testing.expectError(error.TensorShapeMismatch, model.validateBytes(testing.allocator, buf));
    }

    // 5. Wrong dtype (enc_embed.weight f16 instead of f32, with matching byte_size and valid SHA-256)
    {
        var bad_dt = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(bad_dt);
        @memcpy(bad_dt, base_entries);
        bad_dt[0].dtype_tag = @backingInt(core.DType.f16);
        bad_dt[0].byte_size = 32 * 8 * 2;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = bad_dt });
        defer testing.allocator.free(buf);
        try testing.expectError(error.TensorDTypeMismatch, model.validateBytes(testing.allocator, buf));

        // Unknown dtype tag (99)
        bad_dt[0].dtype_tag = 99;
        const buf_unknown = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = bad_dt });
        defer testing.allocator.free(buf_unknown);
        try testing.expectError(error.UnsupportedDType, model.validateBytes(testing.allocator, buf_unknown));
    }
}

test "negative tests: overflow, unaligned offset, overlapping payload, truncation, and 1-bit corruption" {
    const meta = model.HierarchyMeta.tinyL2ExactRec();
    var manifest = try model.generateExpectedManifest(testing.allocator, &meta);
    defer manifest.deinit();

    var dims_storage: std.ArrayList(u64) = .empty;
    defer dims_storage.deinit(testing.allocator);
    const base_entries = try manifestToRawEntries(testing.allocator, &manifest, &dims_storage);
    defer testing.allocator.free(base_entries);

    // 1. Integer overflow in tensor dimensions ([1<<62, 1<<62])
    {
        var ovf = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(ovf);
        @memcpy(ovf, base_entries);
        const huge_dims = [_]u64{ @as(u64, 1) << 62, @as(u64, 1) << 62 };
        ovf[0].dims = &huge_dims;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = ovf });
        defer testing.allocator.free(buf);
        try testing.expectError(error.IntegerOverflow, model.validateBytes(testing.allocator, buf));
    }

    // 2. Integer overflow in header section size (payload_offset + payload_size overflows u64)
    {
        const valid = try model.serializeSyntheticFixture(testing.allocator, meta, 99);
        defer testing.allocator.free(valid);
        const mutated = try testing.allocator.dupe(u8, valid);
        defer testing.allocator.free(mutated);
        // Set payload_size to max aligned u64 -> payload_offset + payload_size overflows!
        writeU64Le(mutated, 112, std.math.maxInt(u64) & ~@as(u64, 63));
        try testing.expectError(error.IntegerOverflow, model.validateBytes(testing.allocator, mutated));
    }

    // 3. Integer overflow in tensor payload_rel_offset + byte_size
    {
        var ovf_off = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(ovf_off);
        @memcpy(ovf_off, base_entries);
        ovf_off[0].payload_rel_offset = std.math.maxInt(u64) - 63; // multiple of 64, + byte_size overflows u64
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{
            .entries = ovf_off,
            .payload_size_override = 65536,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.IntegerOverflow, model.validateBytes(testing.allocator, buf));
    }

    // 4. Unaligned tensor offset (rel_offset = 4, not multiple of 64)
    {
        var unaligned = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(unaligned);
        @memcpy(unaligned, base_entries);
        unaligned[0].payload_rel_offset = 4;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{
            .entries = unaligned,
            .payload_size_override = 65536,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.UnalignedTensorOffset, model.validateBytes(testing.allocator, buf));
    }

    // 5. Overlapping payload regions (entry[1] starts at same offset as entry[0])
    {
        var overlap = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(overlap);
        @memcpy(overlap, base_entries);
        overlap[1].payload_rel_offset = overlap[0].payload_rel_offset;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = overlap });
        defer testing.allocator.free(buf);
        try testing.expectError(error.OverlappingTensorData, model.validateBytes(testing.allocator, buf));
    }

    // 6. Out-of-bounds tensor payload
    {
        var oob = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(oob);
        @memcpy(oob, base_entries);
        oob[base_entries.len - 1].payload_rel_offset += 1024;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{
            .entries = oob,
            .payload_size_override = 64,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.TensorOutOfBounds, model.validateBytes(testing.allocator, buf));
    }

    // 7. Truncated file & trailing garbage & 1-bit payload/checksum corruption
    {
        const valid = try model.serializeSyntheticFixture(testing.allocator, meta, 55);
        defer testing.allocator.free(valid);

        // Truncated by 1 byte, half file, mid-header
        try testing.expectError(error.TruncatedFile, model.validateBytes(testing.allocator, valid[0 .. valid.len - 1]));
        try testing.expectError(error.TruncatedFile, model.validateBytes(testing.allocator, valid[0 .. valid.len / 2]));
        try testing.expectError(error.TruncatedFile, model.validateBytes(testing.allocator, valid[0..32]));

        // Trailing garbage
        const oversized = try testing.allocator.alloc(u8, valid.len + 1);
        defer testing.allocator.free(oversized);
        @memcpy(oversized[0..valid.len], valid);
        oversized[valid.len] = 0;
        try testing.expectError(error.TrailingData, model.validateBytes(testing.allocator, oversized));

        // 1-bit flip inside tensor payload -> ChecksumMismatch
        const corrupt_payload = try testing.allocator.dupe(u8, valid);
        defer testing.allocator.free(corrupt_payload);
        const payload_offset = std.mem.readInt(u64, corrupt_payload[104..112], .little);
        corrupt_payload[@intCast(payload_offset + 7)] ^= 0x01;
        try testing.expectError(error.ChecksumMismatch, model.validateBytes(testing.allocator, corrupt_payload));

        // 1-bit flip inside SHA-256 trailer -> ChecksumMismatch
        const corrupt_trailer = try testing.allocator.dupe(u8, valid);
        defer testing.allocator.free(corrupt_trailer);
        corrupt_trailer[corrupt_trailer.len - 1] ^= 0x80;
        try testing.expectError(error.ChecksumMismatch, model.validateBytes(testing.allocator, corrupt_trailer));
    }
}

test "negative tests: invalid hierarchy metadata rejected explicitly" {
    // Odd head_dim
    try testing.expectError(error.InvalidHierarchyConfig, model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 8,
        .hidden_dim = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 7,
        .n_layers = 1,
        .chunk_sizes = &.{2},
        .prefix_lens = &.{2},
    }));

    // n_heads not divisible by n_kv_heads
    try testing.expectError(error.InvalidHierarchyConfig, model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 8,
        .hidden_dim = 24,
        .d_ff = 32,
        .n_heads = 3,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{3},
        .prefix_lens = &.{2},
    }));

    // concat chunker dimension mismatch (C_1 * D_0_enc != D_1)
    try testing.expectError(error.InvalidHierarchyConfig, model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 6,
        .hidden_dim = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{2},
        .prefix_lens = &.{2},
    }));

    // Non-floating-point weight dtype rejected
    try testing.expectError(error.InvalidHierarchyConfig, model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 8,
        .hidden_dim = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{2},
        .prefix_lens = &.{2},
        .dtype = .u32,
    }));

    // Non-positive rope_theta rejected
    try testing.expectError(error.InvalidHierarchyConfig, model.HierarchyMeta.initUniform(.{
        .vocab_size = 32,
        .enc_embed_dim = 8,
        .hidden_dim = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunk_sizes = &.{2},
        .prefix_lens = &.{2},
        .rope_theta = 0.0,
    }));
}

test "ByteTokenizer round-trip, empty input, special tokens, and out-of-range rejection" {
    var tok = model.Tokenizer.byteTokenizer();
    defer tok.deinit();

    try testing.expectEqual(@as(u32, 259), tok.vocabSize());
    try testing.expectEqual(@as(?u32, 256), tok.padId());
    try testing.expectEqual(@as(?u32, 257), tok.bosId());
    try testing.expectEqual(@as(?u32, 258), tok.eosId());

    // Empty input
    const empty_ids = try tok.encode(testing.allocator, "");
    defer testing.allocator.free(empty_ids);
    try testing.expectEqual(@as(usize, 0), empty_ids.len);
    const empty_text = try tok.decode(testing.allocator, empty_ids);
    defer testing.allocator.free(empty_text);
    try testing.expectEqual(@as(usize, 0), empty_text.len);

    // Empty input with BOS + EOS
    const bos_eos = try tok.encodeWithOptions(testing.allocator, "", .{ .add_bos = true, .add_eos = true });
    defer testing.allocator.free(bos_eos);
    try testing.expectEqualSlices(u32, &.{ 257, 258 }, bos_eos);
    const decoded_skip = try tok.decode(testing.allocator, bos_eos);
    defer testing.allocator.free(decoded_skip);
    try testing.expectEqual(@as(usize, 0), decoded_skip.len);
    const decoded_raw = try tok.decodeWithOptions(testing.allocator, bos_eos, .{ .skip_special_tokens = false });
    defer testing.allocator.free(decoded_raw);
    try testing.expectEqualStrings("<bos><eos>", decoded_raw);

    // Full 0x00..0xFF byte bijection round-trip
    var all_bytes: [256]u8 = undefined;
    for (&all_bytes, 0..) |*b, i| b.* = @intCast(i);
    const ids_all = try tok.encodeWithOptions(testing.allocator, &all_bytes, .{ .add_bos = true, .add_eos = true });
    defer testing.allocator.free(ids_all);
    try testing.expectEqual(@as(usize, 258), ids_all.len);
    const roundtrip_all = try tok.decode(testing.allocator, ids_all);
    defer testing.allocator.free(roundtrip_all);
    try testing.expectEqualSlices(u8, &all_bytes, roundtrip_all);

    // UTF-8 round-trip
    const utf8_sample = "Refract PHOTON: 階層モデル λ=0.3";
    const utf8_ids = try tok.encode(testing.allocator, utf8_sample);
    defer testing.allocator.free(utf8_ids);
    const utf8_out = try tok.decode(testing.allocator, utf8_ids);
    defer testing.allocator.free(utf8_out);
    try testing.expectEqualStrings(utf8_sample, utf8_out);

    // Out-of-range token IDs rejected cleanly
    try testing.expectError(error.TokenIdOutOfRange, tok.decode(testing.allocator, &.{ 65, 259 }));
    try testing.expectError(error.TokenIdOutOfRange, tok.decode(testing.allocator, &.{std.math.maxInt(u32)}));
}

test "TableTokenizer round-trip, longest-match, special tokens, and strict error handling" {
    const vocab = [_][]const u8{
        "<pad>", // 0
        "<bos>", // 1
        "<eos>", // 2
        " ", // 3
        "ph", // 4
        "photon", // 5
        "o", // 6
        "n", // 7
        "t", // 8
        "refract", // 9
    };

    var tok = try model.Tokenizer.tableTokenizer(testing.allocator, &vocab, .{
        .pad_id = 0,
        .bos_id = 1,
        .eos_id = 2,
    });
    defer tok.deinit();

    try testing.expectEqual(@as(u32, 10), tok.vocabSize());
    try testing.expectEqual(@as(?u32, 0), tok.padId());
    try testing.expectEqual(@as(?u32, 1), tok.bosId());
    try testing.expectEqual(@as(?u32, 2), tok.eosId());

    // Empty input
    const empty_ids = try tok.encode(testing.allocator, "");
    defer testing.allocator.free(empty_ids);
    try testing.expectEqual(@as(usize, 0), empty_ids.len);

    // Greedy longest-match prefers "photon" (5) over "ph" (4) + "o" + "t" + "o" + "n"
    const ids = try tok.encodeWithOptions(testing.allocator, "photon refract ph", .{ .add_bos = true, .add_eos = true });
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{ 1, 5, 3, 9, 3, 4, 2 }, ids);

    const decoded = try tok.decode(testing.allocator, ids);
    defer testing.allocator.free(decoded);
    try testing.expectEqualStrings("photon refract ph", decoded);

    const decoded_with_specials = try tok.decodeWithOptions(testing.allocator, ids, .{ .skip_special_tokens = false });
    defer testing.allocator.free(decoded_with_specials);
    try testing.expectEqualStrings("<bos>photon refract ph<eos>", decoded_with_specials);

    // Unknown token rejected
    try testing.expectError(error.UnknownToken, tok.encode(testing.allocator, "photon xyz"));

    // Out-of-range IDs rejected
    try testing.expectError(error.TokenIdOutOfRange, tok.decode(testing.allocator, &.{ 5, 10 }));
    try testing.expectError(error.TokenIdOutOfRange, tok.decode(testing.allocator, &.{999}));

    // Constructor validation checks
    try testing.expectError(error.EmptyVocabulary, model.TableTokenizer.init(testing.allocator, &.{}, .{}));
    try testing.expectError(error.EmptyTokenPiece, model.TableTokenizer.init(testing.allocator, &.{ "a", "" }, .{}));
    try testing.expectError(error.DuplicateToken, model.TableTokenizer.init(testing.allocator, &.{ "a", "a" }, .{}));
    try testing.expectError(error.InvalidSpecialTokenId, model.TableTokenizer.init(testing.allocator, &.{ "a", "b" }, .{ .bos_id = 2 }));
    try testing.expectError(error.DuplicateSpecialTokenId, model.TableTokenizer.init(testing.allocator, &.{ "a", "b" }, .{ .bos_id = 0, .eos_id = 0 }));

    // Missing special token on encode
    var no_special_tok = try model.TableTokenizer.init(testing.allocator, &.{ "a", "b" }, .{});
    defer no_special_tok.deinit();
    try testing.expectError(error.MissingSpecialToken, no_special_tok.encodeWithOptions(testing.allocator, "a", .{ .add_bos = true }));
}

test "negative tests: unsupported flags, mismatched tensor byte_size, and refAllDecls" {
    testing.refAllDecls(model);
    testing.refAllDecls(model.schema);
    testing.refAllDecls(model.validate);
    testing.refAllDecls(model.checkpoint);
    testing.refAllDecls(model.tokenizer);

    const meta = model.HierarchyMeta.tinyL2ExactRec();
    var manifest = try model.generateExpectedManifest(testing.allocator, &meta);
    defer manifest.deinit();

    var dims_storage: std.ArrayList(u64) = .empty;
    defer dims_storage.deinit(testing.allocator);
    const base_entries = try manifestToRawEntries(testing.allocator, &manifest, &dims_storage);
    defer testing.allocator.free(base_entries);

    // Unsupported reserved header flag bits (bits 7..31)
    {
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{
            .flags = 0x0000_0080,
            .entries = base_entries,
        });
        defer testing.allocator.free(buf);
        try testing.expectError(error.UnsupportedFlags, model.validateBytes(testing.allocator, buf));
    }

    // Tensor byte_size disagrees with shape * dtype
    {
        var bad_sz = try testing.allocator.alloc(RawEntrySpec, base_entries.len);
        defer testing.allocator.free(bad_sz);
        @memcpy(bad_sz, base_entries);
        bad_sz[0].byte_size += 4;
        const buf = try buildRawCheckpoint(testing.allocator, meta, .{ .entries = bad_sz });
        defer testing.allocator.free(buf);
        try testing.expectError(error.TensorByteSizeMismatch, model.validateBytes(testing.allocator, buf));
    }
}

fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = @as(f64, x);
        const yf: f64 = @as(f64, y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom == 0.0) return 1.0;
    return dot / denom;
}

fn buildTinyHint8Meta() model.HierarchyMeta {
    return model.HierarchyMeta.initUniform(.{
        .vocab_size = 64,
        .enc_embed_dim = 64,
        .hidden_dim = 256,
        .d_ff = 256,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 64,
        .n_layers = 1,
        .chunk_sizes = &.{4},
        .prefix_lens = &.{2},
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
    }) catch unreachable;
}

fn repackRfrtToHint8(
    allocator: std.mem.Allocator,
    fp32_bytes: []const u8,
    seed: u32,
) ![]align(model.PAYLOAD_ALIGNMENT) u8 {
    var reader = try model.CheckpointReader.openBorrowed(allocator, fp32_bytes);
    defer reader.deinit();

    var writer = try model.CheckpointWriter.init(allocator, reader.meta().*, reader.provenance());
    defer writer.deinit();

    var owned_hint8: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_hint8.items) |buf| allocator.free(buf);
        owned_hint8.deinit(allocator);
    }

    for (reader.entries()) |entry| {
        if (model.isHint8EligibleTensor(entry.name, entry.shape)) {
            const rows = entry.shape.dims[0];
            const cols = entry.shape.dims[1];
            const w_f32 = try reader.tensorSlice(f32, entry.name);
            const packed_h8 = try core.quant.packHint8B256Cpu(allocator, w_f32, rows, cols, seed);
            try owned_hint8.append(allocator, packed_h8);
            const td = try model.TensorData.fromHint8Bytes(entry.name, rows, cols, packed_h8);
            try writer.addTensor(td);
        } else {
            const raw = try reader.tensorBytes(entry.name);
            try writer.addTensor(.{
                .name = entry.name,
                .dtype = entry.dtype,
                .shape = entry.shape,
                .bytes = raw,
            });
        }
    }

    return writer.writeToOwnedBytes(allocator);
}

test "RFRT-HINT8-1: canonical DType sizing, CPU pack/dequant round-trip, and bit-exact parity with int8_kernels" {
    const allocator = testing.allocator;
    const int8 = refract.metal.int8_kernels;

    // 1. Canonical seed & DType metadata contract
    try testing.expectEqual(int8.default_hadamard_seed, core.quant.HINT8_DEFAULT_SEED);
    try testing.expectEqual(@as(usize, 256), core.quant.HINT8_BLOCK_SIZE);

    try testing.expectEqual(core.DType.hint8_b256, try core.DType.fromTag(7));
    try testing.expectEqual(core.DType.hint4l_g16_b256, try core.DType.fromTag(8));
    try testing.expectEqual(core.DType.hint8_b256, try core.DType.fromName("hint8_b256"));
    try testing.expectEqual(core.DType.hint4l_g16_b256, try core.DType.fromName("hint4l_g16_b256"));
    try testing.expectEqualStrings("hint8_b256", core.DType.hint8_b256.name());
    try testing.expectEqualStrings("hint4l_g16_b256", core.DType.hint4l_g16_b256.name());

    try testing.expect(core.DType.hint8_b256.isBlockQuantized());
    try testing.expect(core.DType.hint4l_g16_b256.isBlockQuantized());
    try testing.expect(!core.DType.f32.isBlockQuantized());
    try testing.expect(!core.DType.i8.isBlockQuantized());

    try testing.expect(core.DType.hint8_b256.isValidShapeForDType(&.{ 32, 256 }));
    try testing.expect(core.DType.hint8_b256.isValidShapeForDType(&.{ 64, 512 }));
    try testing.expect(!core.DType.hint8_b256.isValidShapeForDType(&.{256}));
    try testing.expect(!core.DType.hint8_b256.isValidShapeForDType(&.{ 32, 128 }));
    try testing.expect(!core.DType.hint8_b256.isValidShapeForDType(&.{ 0, 256 }));
    try testing.expect(!core.DType.hint8_b256.isValidShapeForDType(&.{ 1, 32, 256 }));

    // Exact byte formulas:
    // HINT8 [N=64, K=512]: 64*512 + (512/256)*64*4 = 32768 + 512 = 33280
    try testing.expectEqual(@as(usize, 32768), try core.quant.hint8WeightBytes(64, 512));
    try testing.expectEqual(@as(usize, 512), try core.quant.hint8ScaleBytes(64, 512));
    try testing.expectEqual(@as(usize, 33280), try core.quant.hint8TotalBytes(64, 512));
    try testing.expectEqual(@as(usize, 33280), try core.DType.hint8_b256.tensorByteSize(&.{ 64, 512 }));

    // HINT4L [N=64, K=512]: 64*(512/2) + (512/256)*16 + (512/256)*64*4 = 16384 + 32 + 512 = 16928
    try testing.expectEqual(@as(usize, 16928), try core.DType.hint4l_g16_b256.tensorByteSize(&.{ 64, 512 }));
    try testing.expectError(error.InvalidShape, core.DType.hint8_b256.tensorByteSize(&.{ 64, 300 }));
    try testing.expectError(error.InvalidShape, core.DType.hint4l_g16_b256.tensorByteSize(&.{ 64, 300 }));

    // 2. Pack <-> Dequant round-trip accuracy (cos > 0.9995) + bit-exact parity with int8_kernels
    const rows: usize = 48;
    const cols: usize = 512;
    const weights = try allocator.alloc(f32, rows * cols);
    defer allocator.free(weights);

    var prng = std.Random.DefaultPrng.init(0xC0DE_7818);
    const rng = prng.random();
    for (weights, 0..) |*w, i| {
        const base = (rng.float(f32) * 2.0 - 1.0) * 0.25;
        // Inject heavy-tailed outliers to test Hadamard rotation smoothing
        w.* = if (i % 97 == 0) base * 12.0 else base;
    }
    // Include an all-zero row and a subnormal row to verify NaN/Inf safety
    @memset(weights[0..cols], 0.0);
    for (weights[cols .. 2 * cols]) |*w| w.* = 1e-30;

    const packed_cpu = try core.quant.packHint8B256Cpu(allocator, weights, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(packed_cpu);

    const w_bytes = try core.quant.hint8WeightBytes(rows, cols);
    const s_bytes = try core.quant.hint8ScaleBytes(rows, cols);
    try testing.expectEqual(w_bytes + s_bytes, packed_cpu.len);

    // Bit-exact comparison on normal rows against `metal.int8_kernels.packWeightsW8A8HadamardB256`
    var ref_packed = try int8.packWeightsW8A8HadamardB256(
        allocator,
        weights[2 * cols ..],
        rows - 2,
        cols,
        int8.default_hadamard_seed,
    );
    defer ref_packed.deinit();

    const cpu_normal = try core.quant.packHint8B256Cpu(
        allocator,
        weights[2 * cols ..],
        rows - 2,
        cols,
        core.quant.HINT8_DEFAULT_SEED,
    );
    defer allocator.free(cpu_normal);

    const normal_w_bytes = (rows - 2) * cols;
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_packed.data), cpu_normal[0..normal_w_bytes]);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_packed.scales), cpu_normal[normal_w_bytes..]);

    // Round-trip dequantization accuracy & NaN-free zero/subnormal rows
    const deq = try core.quant.dequantHint8B256Cpu(allocator, packed_cpu, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(deq);

    for (deq) |v| try testing.expect(std.math.isFinite(v));
    for (deq[0..cols]) |v| try testing.expectEqual(@as(f32, 0.0), v);

    const cos = cosineSimilarityF32(weights[2 * cols ..], deq[2 * cols ..]);
    try testing.expect(cos > 0.9995);
}

test "RFRT-HINT8-2: packHint8B256GptqCpu reduces correlated activation MSE (< 0.6x RTN) and handles singular Hessian" {
    const allocator = testing.allocator;
    const rows: usize = 64;
    const cols: usize = 512;
    const n_calib: usize = 128;
    const B = core.quant.HINT8_BLOCK_SIZE;
    const num_blocks = cols / B;

    var prng = std.Random.DefaultPrng.init(0x6974_7102);
    const rng = prng.random();

    // Generate realistic low-rank correlated calibration activations X [n_calib, cols]
    // (rank-16 latent factors + small isotropic noise -> strongly correlated covariance)
    const latent_rank: usize = 16;
    const basis = try allocator.alloc(f32, latent_rank * cols);
    defer allocator.free(basis);
    for (basis) |*v| v.* = (rng.float(f32) * 2.0 - 1.0);

    const x_calib = try allocator.alloc(f32, n_calib * cols);
    defer allocator.free(x_calib);
    for (0..n_calib) |s| {
        var z: [latent_rank]f32 = undefined;
        for (&z) |*zv| zv.* = (rng.float(f32) * 2.0 - 1.0) * 2.5;
        for (0..cols) |c| {
            var acc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.05;
            for (0..latent_rank) |l| {
                acc += z[l] * basis[l * cols + c];
            }
            x_calib[s * cols + c] = acc;
        }
    }

    // Generate dense FP32 weight matrix W [rows, cols]
    const weights = try allocator.alloc(f32, rows * cols);
    defer allocator.free(weights);
    for (weights) |*w| w.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;

    // Accumulate exact per-256-block rotated Hessians H_g = (X_rot_g)^T X_rot_g / n_calib
    const hessians = try allocator.alloc(f64, num_blocks * B * B);
    defer allocator.free(hessians);
    @memset(hessians, 0.0);

    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_calib));
    var x_rot: [B]f32 = undefined;
    for (0..n_calib) |s| {
        for (0..num_blocks) |g| {
            const col_base = g * B;
            const src_ptr: *const [B]f32 = x_calib[s * cols + col_base ..][0..B];
            core.quant.rotateHint8BlockForward(src_ptr, &x_rot, col_base, core.quant.HINT8_DEFAULT_SEED);
            const h_blk = hessians[g * B * B .. (g + 1) * B * B];
            for (0..B) |i| {
                const xi: f64 = @as(f64, x_rot[i]) * inv_n;
                const h_row = h_blk[i * B ..][0..B];
                for (i..B) |j| {
                    h_row[j] += xi * @as(f64, x_rot[j]);
                }
            }
        }
    }
    // Mirror upper triangle into lower triangle
    for (0..num_blocks) |g| {
        const h_blk = hessians[g * B * B .. (g + 1) * B * B];
        for (0..B) |i| {
            for (i + 1..B) |j| {
                h_blk[j * B + i] = h_blk[i * B + j];
            }
        }
    }

    const packed_rtn = try core.quant.packHint8B256Cpu(allocator, weights, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(packed_rtn);
    const packed_gptq = try core.quant.packHint8B256GptqCpu(allocator, weights, hessians, rows, cols, core.quant.HINT8_DEFAULT_SEED, 0.01);
    defer allocator.free(packed_gptq);

    const w_rtn = try core.quant.dequantHint8B256Cpu(allocator, packed_rtn, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(w_rtn);
    const w_gptq = try core.quant.dequantHint8B256Cpu(allocator, packed_gptq, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(w_gptq);

    var mse_rtn: f64 = 0.0;
    var mse_gptq: f64 = 0.0;
    for (0..n_calib) |s| {
        const x_row = x_calib[s * cols .. (s + 1) * cols];
        for (0..rows) |r| {
            const off = r * cols;
            var y_ref: f64 = 0.0;
            var y_rtn: f64 = 0.0;
            var y_gptq: f64 = 0.0;
            for (0..cols) |c| {
                const xv: f64 = @as(f64, x_row[c]);
                y_ref += xv * @as(f64, weights[off + c]);
                y_rtn += xv * @as(f64, w_rtn[off + c]);
                y_gptq += xv * @as(f64, w_gptq[off + c]);
            }
            const d_rtn = y_rtn - y_ref;
            const d_gptq = y_gptq - y_ref;
            mse_rtn += d_rtn * d_rtn;
            mse_gptq += d_gptq * d_gptq;
        }
    }

    try testing.expect(mse_rtn > 0.0);
    try testing.expect(std.math.isFinite(mse_gptq));
    const mse_ratio = mse_gptq / mse_rtn;
    const reduction_pct = (1.0 - mse_ratio) * 100.0;
    std.debug.print(
        "\n[RFRT-HINT8-2] GPTQ vs RTN (K={d}, N={d}): mse_rtn={e:.4} mse_gptq={e:.4} ratio={d:.3}x (-{d:.1}% MSE)\n",
        .{ cols, rows, mse_rtn, mse_gptq, mse_ratio, reduction_pct },
    );
    try testing.expect(mse_gptq < 0.6 * mse_rtn);

    // Singular / zero Hessian must fall back cleanly to RTN with 0 NaN/Inf
    const zero_h = try allocator.alloc(f64, num_blocks * B * B);
    defer allocator.free(zero_h);
    @memset(zero_h, 0.0);

    const packed_zero_h = try core.quant.packHint8B256GptqCpu(allocator, weights, zero_h, rows, cols, core.quant.HINT8_DEFAULT_SEED, 0.01);
    defer allocator.free(packed_zero_h);
    try testing.expectEqualSlices(u8, packed_rtn, packed_zero_h);

    // Rank-1 singular Hessian (only first entry nonzero) must also produce finite weights
    zero_h[0] = 1.0;
    const packed_rank1 = try core.quant.packHint8B256GptqCpu(allocator, weights, zero_h, rows, cols, core.quant.HINT8_DEFAULT_SEED, 0.01);
    defer allocator.free(packed_rank1);
    const deq_rank1 = try core.quant.dequantHint8B256Cpu(allocator, packed_rank1, rows, cols, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(deq_rank1);
    for (deq_rank1) |v| try testing.expect(std.math.isFinite(v));
}

test "RFRT-HINT8-3: unified RFRT v1 hint8_b256 round-trip, negative guards, and peekRfrtArchKind" {
    const allocator = testing.allocator;
    const meta = buildTinyHint8Meta();

    const fp32_bytes = try model.serializeSyntheticFixture(allocator, meta, 2026);
    defer allocator.free(fp32_bytes);

    // 1. peekRfrtArchKind distinguishes photon-hierarchical vs qwen38-hybrid-photon and rejects invalid headers
    try testing.expectEqual(model.RfrtArchKind.photon_hierarchical, try model.peekRfrtArchKind(fp32_bytes));
    try testing.expectEqual(model.RfrtArchKind.photon_hierarchical, try model.peekRfrtArchKind(fp32_bytes[0..48]));

    var q38_hdr: [48]u8 = @splat(0);
    @memcpy(q38_hdr[0..4], &model.MAGIC);
    writeU32Le(&q38_hdr, 4, model.FORMAT_VERSION);
    @memcpy(q38_hdr[16 .. 16 + model.ARCH_TAG_QWEN38_HYBRID.len], model.ARCH_TAG_QWEN38_HYBRID);
    try testing.expectEqual(model.RfrtArchKind.qwen38_hybrid_photon, try model.peekRfrtArchKind(&q38_hdr));

    try testing.expectError(error.UnsupportedFormatGguf, model.peekRfrtArchKind("GGUF\x03\x00\x00\x00"));
    try testing.expectError(error.InvalidMagic, model.peekRfrtArchKind("NOPE\x01\x00\x00\x00"));
    try testing.expectError(error.TruncatedFile, model.peekRfrtArchKind(fp32_bytes[0..32]));
    var bad_ver_hdr = q38_hdr;
    writeU32Le(&bad_ver_hdr, 4, 2);
    try testing.expectError(error.UnsupportedFormatVersion, model.peekRfrtArchKind(&bad_ver_hdr));
    var bad_arch_hdr = q38_hdr;
    @memcpy(bad_arch_hdr[16..24], "unknown\x00");
    try testing.expectError(error.UnsupportedArchitecture, model.peekRfrtArchKind(&bad_arch_hdr));

    // 2. Write / read / validate round-trip with canonical hint8_b256 2D linear weights
    const hint8_bytes = try repackRfrtToHint8(allocator, fp32_bytes, core.quant.HINT8_DEFAULT_SEED);
    defer allocator.free(hint8_bytes);

    try testing.expect(hint8_bytes.len < fp32_bytes.len);

    var reader = try model.CheckpointReader.openBorrowed(allocator, hint8_bytes);
    defer reader.deinit();

    try testing.expectEqual(model.FORMAT_VERSION, reader.formatVersion());
    try testing.expect(reader.hasHint8Weights());
    try testing.expect((reader.flags() & model.FLAG_HAS_HINT8_WEIGHTS) != 0);
    try testing.expectEqual(try meta.totalParameters(), reader.totalParameters());

    // Embeddings/norms/indexer stayed f32; 2D K=256 linear projections are hint8_b256
    try testing.expectEqual(core.DType.f32, reader.findEntry("enc_embed.weight").?.dtype);
    try testing.expectEqual(core.DType.f32, reader.findEntry("dec_embed.weight").?.dtype);
    try testing.expectEqual(core.DType.f32, reader.findEntry("level.1.encoder.layers.0.attn_norm.weight").?.dtype);
    try testing.expectEqual(core.DType.hint8_b256, reader.findEntry("level.1.encoder.layers.0.attn.w_q").?.dtype);
    try testing.expectEqual(core.DType.hint8_b256, reader.findEntry("level.1.decoder.layers.0.ffn.w_down").?.dtype);
    try testing.expectEqual(core.DType.hint8_b256, reader.findEntry("lm_head.weight").?.dtype);

    const wq_entry = reader.findEntry("level.1.encoder.layers.0.attn.w_q").?;
    try testing.expectEqual(
        @as(u64, @intCast(try core.DType.hint8_b256.tensorByteSize(&.{ 256, 256 }))),
        wq_entry.byte_size,
    );

    // 3. Negative guards: malformed/truncated byte_size, non-256-aligned shape, and hint8 on non-linear embedding
    var manifest = try model.generateExpectedManifest(allocator, &meta);
    defer manifest.deinit();
    var dims_storage: std.ArrayList(u64) = .empty;
    defer dims_storage.deinit(allocator);
    const base_entries = try manifestToRawEntries(allocator, &manifest, &dims_storage);
    defer allocator.free(base_entries);

    // 3a. Truncated hint8 byte_size on w_q -> TensorByteSizeMismatch
    {
        var bad = try allocator.alloc(RawEntrySpec, base_entries.len);
        defer allocator.free(bad);
        @memcpy(bad, base_entries);
        var wq_idx: usize = 0;
        for (bad, 0..) |e, i| {
            if (std.mem.eql(u8, e.name, "level.1.encoder.layers.0.attn.w_q")) {
                wq_idx = i;
                break;
            }
        }
        bad[wq_idx].dtype_tag = @backingInt(core.DType.hint8_b256);
        bad[wq_idx].byte_size = @as(u64, @intCast(try core.quant.hint8TotalBytes(256, 256))) - 16;
        const buf = try buildRawCheckpoint(allocator, meta, .{
            .flags = model.FLAG_HAS_HINT8_WEIGHTS,
            .entries = bad,
        });
        defer allocator.free(buf);
        try testing.expectError(error.TensorByteSizeMismatch, model.validateBytes(allocator, buf));
    }

    // 3b. Non-256-aligned hint8_b256 tensor (K=64 on enc_embed.weight) -> InvalidShape
    {
        var bad = try allocator.alloc(RawEntrySpec, base_entries.len);
        defer allocator.free(bad);
        @memcpy(bad, base_entries);
        bad[0].dtype_tag = @backingInt(core.DType.hint8_b256);
        const buf = try buildRawCheckpoint(allocator, meta, .{
            .flags = model.FLAG_HAS_HINT8_WEIGHTS,
            .entries = bad,
        });
        defer allocator.free(buf);
        try testing.expectError(error.InvalidShape, model.validateBytes(allocator, buf));
    }

    // 3c. Valid K=256 hint8_b256 placed on dec_embed.weight (embedding, not a linear projection) -> TensorDTypeMismatch
    {
        var bad = try allocator.alloc(RawEntrySpec, base_entries.len);
        defer allocator.free(bad);
        @memcpy(bad, base_entries);
        var emb_idx: usize = 0;
        for (bad, 0..) |e, i| {
            if (std.mem.eql(u8, e.name, "dec_embed.weight")) {
                emb_idx = i;
                break;
            }
        }
        bad[emb_idx].dtype_tag = @backingInt(core.DType.hint8_b256);
        bad[emb_idx].byte_size = @intCast(try core.quant.hint8TotalBytes(64, 256));
        const buf = try buildRawCheckpoint(allocator, meta, .{
            .flags = model.FLAG_HAS_HINT8_WEIGHTS,
            .entries = bad,
        });
        defer allocator.free(buf);
        try testing.expectError(error.TensorDTypeMismatch, model.validateBytes(allocator, buf));
    }

    // 3d. Spoofed FLAG_HAS_HINT8_WEIGHTS mismatch: flag set on all-FP32 checkpoint -> InvalidHeader
    {
        const spoof_set = try allocator.dupe(u8, fp32_bytes);
        defer allocator.free(spoof_set);
        writeU32Le(spoof_set, 8, model.FLAG_HAS_HINT8_WEIGHTS);
        const t_off = spoof_set.len - model.SHA256_SIZE;
        const digest = model.computeTrailerSha256(spoof_set[0..t_off]);
        @memcpy(spoof_set[t_off..], &digest);
        try testing.expectError(error.InvalidHeader, model.validateBytes(allocator, spoof_set));
    }

    // 3e. Spoofed FLAG_HAS_HINT8_WEIGHTS mismatch: flag cleared on HINT8 checkpoint -> InvalidHeader
    {
        const spoof_clr = try allocator.dupe(u8, hint8_bytes);
        defer allocator.free(spoof_clr);
        writeU32Le(spoof_clr, 8, 0);
        const t_off = spoof_clr.len - model.SHA256_SIZE;
        const digest = model.computeTrailerSha256(spoof_clr[0..t_off]);
        @memcpy(spoof_clr[t_off..], &digest);
        try testing.expectError(error.InvalidHeader, model.validateBytes(allocator, spoof_clr));
    }
}

test "RFRT-HINT8-4: live Metal MetalPhotonWeights direct zero-repack HINT8 load, forward parity, and 0 leaks" {
    const allocator = testing.allocator;
    const metal = refract.metal;

    var device = try metal.Device.initDefault();
    defer device.deinit();

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const meta = buildTinyHint8Meta();
        const fp32_rfrt = try model.serializeSyntheticFixture(allocator, meta, 4242);
        defer allocator.free(fp32_rfrt);

        const hint8_rfrt = try repackRfrtToHint8(allocator, fp32_rfrt, core.quant.HINT8_DEFAULT_SEED);
        defer allocator.free(hint8_rfrt);

        var fp32_weights = try metal.MetalPhotonWeights.uploadFromCheckpointBytes(allocator, &device, fp32_rfrt, .{
            .storage_mode = .private,
            .precision = .f32,
        });
        defer fp32_weights.deinit();

        var hint8_weights = try metal.MetalPhotonWeights.uploadFromCheckpointBytes(allocator, &device, hint8_rfrt, .{
            .storage_mode = .private,
            .precision = .f32,
        });
        defer hint8_weights.deinit();

        try testing.expect(!fp32_weights.has_hint8_weights);
        try testing.expect(hint8_weights.has_hint8_weights);
        try testing.expect(hint8_weights.quantized_matrix_count >= 16);
        try testing.expect(hint8_weights.tensorBytes() < fp32_weights.tensorBytes());
        try testing.expect(hint8_weights.lmHeadWeight() == .hint8_b256);

        // Verify direct zero-repack standalone helper as well
        var reader = try model.CheckpointReader.openBorrowed(allocator, hint8_rfrt);
        defer reader.deinit();
        const wq_bytes = try reader.tensorBytes("level.1.encoder.layers.0.attn.w_q");
        var direct_q = try metal.photon_weights.uploadHint8MatrixDirect(
            &device,
            wq_bytes,
            256,
            256,
            core.quant.HINT8_DEFAULT_SEED,
            .private,
        );
        defer direct_q.deinit();
        try testing.expect(direct_q.is_hint8);
        try testing.expectEqual(core.quant.HINT8_DEFAULT_SEED, direct_q.hint8_seed);

        // 1. Full forward pass parity (FP32 reference vs direct-loaded HINT8 Metal weights)
        const tokens = [_]u32{ 1, 5, 12, 3, 7, 19, 2, 11 };
        var trace_fp32 = try metal.forwardTraceMetal(allocator, &device, &kernels, &fp32_weights, &tokens, null);
        defer trace_fp32.deinit();

        var trace_h8 = try metal.forwardTraceMetal(allocator, &device, &kernels, &hint8_weights, &tokens, null);
        defer trace_h8.deinit();

        try testing.expectEqual(trace_fp32.logits.len, trace_h8.logits.len);
        for (trace_h8.logits) |v| try testing.expect(std.math.isFinite(v));

        const fwd_cos = cosineSimilarityF32(trace_fp32.logits, trace_h8.logits);
        try testing.expect(fwd_cos > 0.995);

        // 2. Live MetalSession prefill (M > 1) + decode step (M == 1) parity
        const sess_cfg = refract.generation.SessionConfig{
            .max_context_tokens = 32,
            .mode = .hier_gen,
        };
        var sess_fp32 = try metal.MetalSession.init(allocator, &device, &kernels, &fp32_weights, sess_cfg);
        defer sess_fp32.deinit();
        var sess_h8 = try metal.MetalSession.init(allocator, &device, &kernels, &hint8_weights, sess_cfg);
        defer sess_h8.deinit();

        try sess_fp32.prefill(&tokens);
        try sess_h8.prefill(&tokens);

        const step_fp32 = try sess_fp32.stepToken();
        const step_h8 = try sess_h8.stepToken();
        try testing.expect(step_h8.token < meta.vocab_size);
        try testing.expectEqual(step_fp32.token, step_h8.token);
        const logits_fp32 = try sess_fp32.nextLogits();
        const logits_h8 = try sess_h8.nextLogits();
        const dec_cos = cosineSimilarityF32(logits_fp32, logits_h8);
        try testing.expect(dec_cos > 0.995);
        std.debug.print(
            "\n[RFRT-HINT8-4] Live Metal direct HINT8 load: fwd_cos={d:.6} decode_cos={d:.6} q_mats={d} tensor_bytes={d} vs fp32={d}\n",
            .{ fwd_cos, dec_cos, hint8_weights.quantized_matrix_count, hint8_weights.tensorBytes(), fp32_weights.tensorBytes() },
        );
    }

    // Strict 0-leak check across all Metal buffers
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "RFRT v1 native non-BF16 dtypes, decode helpers, HeaderFlags, 256B payload alignment, and inkling2-loop arch_tag" {
    // 1. First-class native non-BF16 DType / TensorDtype parity
    try testing.expectEqual(core.DType, model.TensorDtype);
    try testing.expectEqual(core.DType.fp8_e4m3, try core.DType.fromTag(10));
    try testing.expectEqual(core.DType.fp8_ue8m0, try core.DType.fromTag(11));
    try testing.expectEqual(core.DType.fp4_e2m1_packed, try core.DType.fromTag(12));
    try testing.expectError(error.UnsupportedDType, core.DType.fromTag(13));

    try testing.expectEqual(core.DType.fp8_e4m3, try core.DType.fromName("fp8_e4m3"));
    try testing.expectEqual(core.DType.fp8_e4m3, try core.DType.fromName("f8_e4m3"));
    try testing.expectEqual(core.DType.fp8_ue8m0, try core.DType.fromName("fp8_ue8m0"));
    try testing.expectEqual(core.DType.fp8_ue8m0, try core.DType.fromName("ue8m0"));
    try testing.expectEqual(core.DType.fp4_e2m1_packed, try core.DType.fromName("fp4_e2m1_packed"));
    try testing.expectEqual(core.DType.fp4_e2m1_packed, try core.DType.fromName("nvfp4_packed"));

    try testing.expectEqualStrings("fp8_e4m3", core.DType.fp8_e4m3.name());
    try testing.expectEqualStrings("fp8_ue8m0", core.DType.fp8_ue8m0.name());
    try testing.expectEqualStrings("fp4_e2m1_packed", core.DType.fp4_e2m1_packed.name());

    for ([_]core.DType{ .fp8_e4m3, .fp8_ue8m0, .fp4_e2m1_packed }) |dt| {
        try testing.expectEqual(@as(usize, 1), dt.byteSize());
        try testing.expectEqual(@as(usize, 1), dt.alignment());
        try testing.expectEqual(@as(usize, 16), dt.recommendedBufferAlignment());
        try testing.expect(dt.isNativeQuant());
        try testing.expect(!dt.isBlockQuantized());
        try testing.expect(!dt.isFloatingPoint());
    }
    try testing.expect(!core.DType.bf16.isNativeQuant());
    try testing.expect(!core.DType.hint8_pc.isNativeQuant());
    try testing.expect(core.DType.fp4_e2m1_packed.isPackedSubByte());
    try testing.expectEqual(@as(usize, 2), core.DType.fp4_e2m1_packed.elementsPerStorageUnit());
    try testing.expectEqual(@as(usize, 1), core.DType.fp8_e4m3.elementsPerStorageUnit());

    // Exact Inkling-2-Mini 3D expert tensor byte sizes (packed-byte dims convention matching safetensors)
    try testing.expectEqual(@as(usize, 128 * 2304 * 1152), try core.DType.fp4_e2m1_packed.tensorByteSize(&.{ 128, 2304, 1152 }));
    try testing.expectEqual(@as(usize, 128 * 2304 * 144), try core.DType.fp8_e4m3.tensorByteSize(&.{ 128, 2304, 144 }));
    try testing.expectEqual(@as(usize, 128 * 2304 * 2304), try core.DType.fp8_e4m3.tensorByteSize(&.{ 128, 2304, 2304 }));
    try testing.expectEqual(@as(usize, 128 * 2304 * 72), try core.DType.fp8_ue8m0.tensorByteSize(&.{ 128, 2304, 72 }));

    // 2. Native E2M1 / FP8 E4M3 / UE8M0 decode helpers
    try testing.expectEqual(@as(f32, 0.0), core.decodeE2M1(0x0));
    try testing.expectEqual(@as(f32, 0.5), core.decodeE2M1(0x1));
    try testing.expectEqual(@as(f32, 6.0), core.decodeE2M1(0x7));
    try testing.expectEqual(@as(f32, -6.0), core.decodeE2M1(0xF));
    try testing.expectEqual(@as(f32, 1.0), core.decodeFp8E4M3(0x38)); // exp=7, mant=0 -> 1.0
    try testing.expectEqual(@as(f32, -1.5), core.decodeFp8E4M3(0xBC)); // sign=1, exp=7, mant=4 -> -1.5
    try testing.expectEqual(@as(f32, 448.0), core.decodeFp8E4M3(0x7E)); // max finite E4M3FN
    try testing.expectEqual(@as(f32, 0.0), core.decodeFp8E4M3(0x7F)); // NaN -> 0.0
    try testing.expectEqual(@as(f32, 0.0), core.decodeFp8E4M3(0xFF)); // -NaN -> 0.0
    try testing.expectEqual(@as(f32, 1.0 / 512.0), core.decodeFp8E4M3(0x01)); // min positive subnormal
    try testing.expectEqual(@as(f32, 1.0), core.decodeUe8M0(127));
    try testing.expectEqual(@as(f32, 2.0), core.decodeUe8M0(128));
    try testing.expectEqual(@as(f32, 0.5), core.decodeUe8M0(126));
    try testing.expectEqual(@as(f32, 0.0), core.decodeUe8M0(0xFF));
    try testing.expect(core.decodeUe8M0(0) > 0.0);

    // 3. RFRT v1 arch_tag "inkling2-loop", HeaderFlags, and alignment helpers
    try testing.expectEqual(@as(u32, 1), model.FORMAT_VERSION);
    try testing.expectEqual(@as(usize, 64), model.PAYLOAD_ALIGNMENT);
    try testing.expectEqual(@as(usize, 256), model.PAYLOAD_ALIGNMENT_256);
    try testing.expect(model.isSupportedPayloadAlignment(64));
    try testing.expect(model.isSupportedPayloadAlignment(256));
    try testing.expect(!model.isSupportedPayloadAlignment(128));
    try testing.expect(!model.isSupportedPayloadAlignment(32));
    try testing.expectEqual(@as(u64, 256), try model.alignUp256(1));
    try testing.expectEqual(@as(u64, 256), try model.alignUp256(256));
    try testing.expectEqual(@as(u64, 512), try model.alignUp256(257));
    try testing.expectEqual(model.FLAG_HYBRID_NATIVE_QUANT, model.HeaderFlags.HYBRID_NATIVE_QUANT);
    try testing.expectEqual(model.FLAG_PAYLOAD_ALIGN_256, model.HeaderFlags.PAYLOAD_ALIGN_256);
    try testing.expectEqual(@as(u32, 0), model.KNOWN_FLAGS_MASK & model.HeaderFlags.CONTAINER_SHARED_MASK);

    var ink_hdr: [48]u8 = @splat(0);
    @memcpy(ink_hdr[0..4], &model.MAGIC);
    writeU32Le(&ink_hdr, 4, model.FORMAT_VERSION);
    @memcpy(ink_hdr[16 .. 16 + model.ARCH_TAG_INKLING2_LOOP.len], model.ARCH_TAG_INKLING2_LOOP);
    try testing.expectEqual(model.RfrtArchKind.inkling2_loop, try model.peekRfrtArchKind(&ink_hdr));

    // 4. 256-byte payload alignment validation in unified RFRT v1 container
    const meta = model.HierarchyMeta.tinyL2ExactRec();
    var manifest = try model.generateExpectedManifest(testing.allocator, &meta);
    defer manifest.deinit();

    var dims_storage: std.ArrayList(u64) = .empty;
    defer dims_storage.deinit(testing.allocator);
    const raw_entries = try testing.allocator.alloc(RawEntrySpec, manifest.tensors.len);
    defer testing.allocator.free(raw_entries);

    var total_dims: usize = 0;
    for (manifest.tensors) |*t| total_dims += t.shape.rank;
    try dims_storage.ensureTotalCapacity(testing.allocator, total_dims);

    var rel_off: u64 = 0;
    var table_size: u64 = 0;
    for (manifest.tensors, 0..) |*t, i| {
        const start_dim = dims_storage.items.len;
        for (t.shape.slice()) |d| dims_storage.appendAssumeCapacity(@intCast(d));
        const byte_size: u64 = @intCast(try t.byteSize());
        raw_entries[i] = .{
            .name = t.name(),
            .dtype_tag = @backingInt(t.dtype),
            .dims = dims_storage.items[start_dim .. start_dim + t.shape.rank],
            .payload_rel_offset = rel_off,
            .byte_size = byte_size,
        };
        table_size += 8 + @as(u64, t.shape.rank) * 8 + 16 + t.name().len;
        rel_off = try model.alignUp256(rel_off + byte_size);
    }

    const meta_offset: u64 = model.FIXED_HEADER_SIZE;
    const meta_size: u64 = model.META_BASE_SIZE + @as(u64, meta.num_levels) * model.LEVEL_META_SIZE;
    const table_offset = meta_offset + meta_size;
    const payload_offset = try model.alignUp256(table_offset + table_size);
    const payload_size = rel_off;
    const trailer_offset = payload_offset + payload_size;
    const buf256 = try testing.allocator.alignedAlloc(u8, .@"64", @intCast(trailer_offset + model.SHA256_SIZE));
    defer testing.allocator.free(buf256);
    @memset(buf256, 0);

    @memcpy(buf256[0..4], &model.MAGIC);
    writeU32Le(buf256, 4, model.FORMAT_VERSION);
    writeU32Le(buf256, 8, 0);
    writeU32Le(buf256, 12, model.FIXED_HEADER_SIZE);
    @memcpy(buf256[16 .. 16 + model.ARCH_TAG.len], model.ARCH_TAG);
    @memcpy(buf256[48 .. 48 + model.DEFAULT_SPEC_VERSION.len], model.DEFAULT_SPEC_VERSION);
    writeU64Le(buf256, 64, 777);
    writeU64Le(buf256, 72, meta_offset);
    writeU64Le(buf256, 80, meta_size);
    writeU64Le(buf256, 88, table_offset);
    writeU64Le(buf256, 96, table_size);
    writeU64Le(buf256, 104, payload_offset);
    writeU64Le(buf256, 112, payload_size);
    writeU32Le(buf256, 120, @intCast(raw_entries.len));
    writeU32Le(buf256, 124, model.PAYLOAD_ALIGNMENT_256);

    const moff: usize = @intCast(meta_offset);
    writeU32Le(buf256, moff + 0, meta.num_levels);
    writeU32Le(buf256, moff + 4, meta.vocab_size);
    writeU32Le(buf256, moff + 8, meta.enc_embed_dim);
    writeU32Le(buf256, moff + 12, meta.dec_embed_dim);
    writeU32Le(buf256, moff + 16, meta.max_seq_len);
    writeU32Le(buf256, moff + 20, @bitCast(meta.rope_theta));
    writeU32Le(buf256, moff + 24, @bitCast(meta.norm_eps));
    buf256[moff + 28] = @backingInt(meta.start_latent_mode);
    buf256[moff + 29] = @backingInt(meta.dtype);
    buf256[moff + 30] = 1;
    writeU32Le(buf256, moff + 32, meta.local_swa_window);
    writeU32Le(buf256, moff + 36, meta.sparse_recall_top_k);
    writeU32Le(buf256, moff + 40, meta.lightning_indexer_dim);
    writeU32Le(buf256, moff + 44, meta.lightning_indexer_heads);
    for (0..meta.num_levels) |lvl| {
        const lm = meta.levels[lvl];
        const loff = moff + model.META_BASE_SIZE + lvl * model.LEVEL_META_SIZE;
        writeU32Le(buf256, loff + 0, lm.chunk_size);
        writeU32Le(buf256, loff + 4, lm.prefix_len);
        writeU32Le(buf256, loff + 8, lm.hidden_dim);
        writeU32Le(buf256, loff + 12, lm.d_ff);
        writeU32Le(buf256, loff + 16, lm.n_heads);
        writeU32Le(buf256, loff + 20, lm.n_kv_heads);
        writeU32Le(buf256, loff + 24, lm.head_dim);
        writeU32Le(buf256, loff + 28, lm.enc_layers);
        writeU32Le(buf256, loff + 32, lm.dec_layers);
        buf256[loff + 36] = @backingInt(lm.chunker_type);
    }

    var cursor: usize = @intCast(table_offset);
    for (raw_entries) |e| {
        writeU16Le(buf256, cursor, @intCast(e.name.len));
        buf256[cursor + 2] = e.dtype_tag;
        buf256[cursor + 3] = @intCast(e.dims.len);
        writeU32Le(buf256, cursor + 4, 0);
        cursor += 8;
        for (e.dims) |d| {
            writeU64Le(buf256, cursor, d);
            cursor += 8;
        }
        writeU64Le(buf256, cursor, e.payload_rel_offset);
        writeU64Le(buf256, cursor + 8, e.byte_size);
        cursor += 16;
        @memcpy(buf256[cursor .. cursor + e.name.len], e.name);
        cursor += e.name.len;
    }

    const digest256 = model.computeTrailerSha256(buf256[0..@intCast(trailer_offset)]);
    @memcpy(buf256[@intCast(trailer_offset)..][0..model.SHA256_SIZE], &digest256);

    var validated = try model.validateBytes(testing.allocator, buf256);
    defer validated.deinit();
    try testing.expectEqual(@as(u32, 256), validated.header.payload_alignment);
    for (validated.entries) |e| {
        try testing.expectEqual(@as(u64, 0), e.payload_rel_offset % 256);
        try testing.expectEqual(@as(usize, 256), e.desc.alignment);
    }

    // Unsupported alignment (128) must be rejected with error.InvalidAlignment.
    const bad_align = try testing.allocator.dupe(u8, buf256);
    defer testing.allocator.free(bad_align);
    writeU32Le(bad_align, 124, 128);
    try testing.expectError(error.InvalidAlignment, model.validateBytes(testing.allocator, bad_align));

    // 5. Safetensors F8_E4M3 / F8_E5M2 / U16 / U64 support and F8_E4M3 -> F32 decode
    try testing.expectEqual(model.SafetensorsDType.f8_e4m3, try model.SafetensorsDType.fromSafetensorsName("F8_E4M3"));
    try testing.expectEqual(model.SafetensorsDType.f8_e5m2, try model.SafetensorsDType.fromSafetensorsName("F8_E5M2"));
    try testing.expectEqual(model.SafetensorsDType.u16, try model.SafetensorsDType.fromSafetensorsName("U16"));
    try testing.expectEqual(model.SafetensorsDType.u64, try model.SafetensorsDType.fromSafetensorsName("U64"));

    const hdr_json = "{\"s\": {\"dtype\": \"F8_E4M3\", \"shape\": [2], \"data_offsets\": [0, 2]}}";
    const st_bytes = try testing.allocator.alloc(u8, 8 + hdr_json.len + 2);
    defer testing.allocator.free(st_bytes);
    writeU64Le(st_bytes, 0, hdr_json.len);
    @memcpy(st_bytes[8 .. 8 + hdr_json.len], hdr_json);
    st_bytes[8 + hdr_json.len] = 0x38; // 1.0
    st_bytes[8 + hdr_json.len + 1] = 0xBC; // -1.5

    var sf = try model.SafetensorsFile.openBorrowed(testing.allocator, st_bytes);
    defer sf.deinit();
    try testing.expectEqual(@as(usize, 8 + hdr_json.len), try sf.tensorFileOffset("s"));
    var decoded: [2]f32 = undefined;
    try sf.copyTensorAsF32("s", &decoded);
    try testing.expectEqual(@as(f32, 1.0), decoded[0]);
    try testing.expectEqual(@as(f32, -1.5), decoded[1]);
}
