const std = @import("std");
const core = @import("../core/mod.zig");
const schema = @import("schema.zig");

pub const ModelIoError = schema.ModelIoError;
pub const HierarchyMeta = schema.HierarchyMeta;
pub const LevelMeta = schema.LevelMeta;
pub const Provenance = schema.Provenance;
pub const TensorEntry = schema.TensorEntry;

pub const FixedHeader = struct {
    format_version: u32,
    flags: u32,
    header_size: u32,
    provenance: Provenance,
    meta_offset: u64,
    meta_size: u64,
    table_offset: u64,
    table_size: u64,
    payload_offset: u64,
    payload_size: u64,
    tensor_count: u32,
    payload_alignment: u32,
};

pub const ValidatedCheckpoint = struct {
    allocator: std.mem.Allocator,
    header: FixedHeader,
    meta: HierarchyMeta,
    vision: ?schema.VisionHeader = null,
    entries: []TensorEntry,
    payload_offset: usize,
    payload_size: usize,
    sha256: [schema.SHA256_SIZE]u8,
    total_parameters: u64,

    pub fn deinit(self: *ValidatedCheckpoint) void {
        self.allocator.free(self.entries);
        self.entries = &.{};
    }
};

pub const ValidateError = ModelIoError || core.CoreError || std.mem.Allocator.Error;

const MIN_TENSOR_ENTRY_BYTES: usize = 2 + 1 + 1 + 4 + 8 + 8 + 1;

pub fn computeTrailerSha256(bytes_without_trailer: []const u8) [schema.SHA256_SIZE]u8 {
    var digest: [schema.SHA256_SIZE]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes_without_trailer, &digest, .{});
    return digest;
}

fn readU16Le(bytes: []const u8, offset: usize) u16 {
    return std.mem.readInt(u16, bytes[offset..][0..2], .little);
}

fn readU32Le(bytes: []const u8, offset: usize) u32 {
    return std.mem.readInt(u32, bytes[offset..][0..4], .little);
}

fn readU64Le(bytes: []const u8, offset: usize) u64 {
    return std.mem.readInt(u64, bytes[offset..][0..8], .little);
}

fn checkAllZero(slice: []const u8) bool {
    for (slice) |b| {
        if (b != 0) return false;
    }
    return true;
}

fn parseArchTag(field: *const [schema.ARCH_TAG_FIELD_LEN]u8) ModelIoError!void {
    const tag = schema.ARCH_TAG;
    if (!std.mem.eql(u8, field[0..tag.len], tag)) {
        return error.UnsupportedArchitecture;
    }
    if (!checkAllZero(field[tag.len..])) {
        return error.UnsupportedArchitecture;
    }
}

fn parseSpecVersion(field: *const [schema.SPEC_VERSION_FIELD_LEN]u8, is_synthetic: bool, seed: u64) ModelIoError!Provenance {
    var len: usize = 0;
    while (len < field.len and field[len] != 0) : (len += 1) {}
    if (len == 0) return error.InvalidMetadata;
    if (!checkAllZero(field[len..])) return error.InvalidMetadata;
    return Provenance.init(is_synthetic, seed, field[0..len]);
}

fn parseFixedHeader(bytes: []const u8) ModelIoError!FixedHeader {
    if (bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], &schema.GGUF_MAGIC)) {
        return error.UnsupportedFormatGguf;
    }
    if (bytes.len < 4) return error.TruncatedFile;
    if (!std.mem.eql(u8, bytes[0..4], &schema.MAGIC)) {
        return error.InvalidMagic;
    }
    if (bytes.len < 8) return error.TruncatedFile;

    const format_version = readU32Le(bytes, 4);
    if (format_version != schema.FORMAT_VERSION_V1 and format_version != schema.FORMAT_VERSION_V2) {
        return error.UnsupportedFormatVersion;
    }
    if (bytes.len < schema.FIXED_HEADER_SIZE + schema.SHA256_SIZE) {
        return error.TruncatedFile;
    }

    const flags = readU32Le(bytes, 8);
    const allowed_flags: u32 = switch (format_version) {
        schema.FORMAT_VERSION_V1 => schema.KNOWN_FLAGS_MASK_V1,
        schema.FORMAT_VERSION_V2 => schema.KNOWN_FLAGS_MASK_V2,
        else => unreachable,
    };
    if ((flags & ~allowed_flags) != 0) {
        return error.UnsupportedFlags;
    }

    const header_size = readU32Le(bytes, 12);
    if (header_size != schema.FIXED_HEADER_SIZE) {
        return error.InvalidHeader;
    }

    try parseArchTag(bytes[16..48]);

    const is_synthetic = (flags & schema.FLAG_IS_SYNTHETIC_FIXTURE) != 0;
    const provenance_seed = readU64Le(bytes, 64);
    const provenance = try parseSpecVersion(bytes[48..64], is_synthetic, provenance_seed);

    const meta_offset = readU64Le(bytes, 72);
    const meta_size = readU64Le(bytes, 80);
    const table_offset = readU64Le(bytes, 88);
    const table_size = readU64Le(bytes, 96);
    const payload_offset = readU64Le(bytes, 104);
    const payload_size = readU64Le(bytes, 112);
    const tensor_count = readU32Le(bytes, 120);
    const payload_alignment = readU32Le(bytes, 124);

    if (payload_alignment != schema.PAYLOAD_ALIGNMENT) {
        return error.InvalidAlignment;
    }
    if (meta_offset != schema.FIXED_HEADER_SIZE) {
        return error.InvalidHeader;
    }

    const meta_end = std.math.add(u64, meta_offset, meta_size) catch return error.IntegerOverflow;
    if (table_offset != meta_end) {
        return error.InvalidHeader;
    }

    const table_end = std.math.add(u64, table_offset, table_size) catch return error.IntegerOverflow;
    const expected_payload_offset = try schema.alignUpU64(table_end, schema.PAYLOAD_ALIGNMENT);
    if (payload_offset % schema.PAYLOAD_ALIGNMENT != 0) {
        return error.InvalidAlignment;
    }
    if (payload_offset != expected_payload_offset) {
        return error.InvalidHeader;
    }
    if (payload_size % schema.PAYLOAD_ALIGNMENT != 0) {
        return error.InvalidAlignment;
    }

    const trailer_offset = std.math.add(u64, payload_offset, payload_size) catch return error.IntegerOverflow;
    const expected_total_size = std.math.add(u64, trailer_offset, schema.SHA256_SIZE) catch return error.IntegerOverflow;

    const total_usize = std.math.cast(usize, expected_total_size) orelse return error.IntegerOverflow;
    if (bytes.len < total_usize) return error.TruncatedFile;
    if (bytes.len > total_usize) return error.TrailingData;

    const table_end_usize: usize = @intCast(table_end);
    const payload_offset_usize: usize = @intCast(payload_offset);
    if (!checkAllZero(bytes[table_end_usize..payload_offset_usize])) {
        return error.NonZeroPadding;
    }

    return .{
        .format_version = format_version,
        .flags = flags,
        .header_size = header_size,
        .provenance = provenance,
        .meta_offset = meta_offset,
        .meta_size = meta_size,
        .table_offset = table_offset,
        .table_size = table_size,
        .payload_offset = payload_offset,
        .payload_size = payload_size,
        .tensor_count = tensor_count,
        .payload_alignment = payload_alignment,
    };
}

fn parseVisionHeader(v_bytes: []const u8, meta: *const HierarchyMeta) ModelIoError!schema.VisionHeader {
    if (v_bytes.len != schema.VISION_HEADER_SIZE) {
        return error.InvalidMetadataSize;
    }
    if (!checkAllZero(v_bytes[80..96])) {
        return error.NonZeroPadding;
    }

    const vh = schema.VisionHeader{
        .vision_arch = try schema.VisionArch.fromTag(readU32Le(v_bytes, 0)),
        .image_size = readU32Le(v_bytes, 4),
        .patch_size = readU32Le(v_bytes, 8),
        .spatial_merge_size = readU32Le(v_bytes, 12),
        .vision_hidden_dim = readU32Le(v_bytes, 16),
        .vision_layers = readU32Le(v_bytes, 20),
        .vision_heads = readU32Le(v_bytes, 24),
        .vision_mlp_dim = readU32Le(v_bytes, 28),
        .image_token_id = readU32Le(v_bytes, 32),
        .vision_norm_eps = @bitCast(readU32Le(v_bytes, 36)),
        .projector_type = try schema.ProjectorType.fromTag(v_bytes[40]),
        .injection_level = v_bytes[41],
        .vision_pos_mode = try schema.VisionPosMode.fromTag(v_bytes[42]),
        .num_channels = v_bytes[43],
        .projector_hidden_dim = readU32Le(v_bytes, 44),
        .image_mean = .{
            @bitCast(readU32Le(v_bytes, 48)),
            @bitCast(readU32Le(v_bytes, 52)),
            @bitCast(readU32Le(v_bytes, 56)),
        },
        .image_std = .{
            @bitCast(readU32Le(v_bytes, 60)),
            @bitCast(readU32Le(v_bytes, 64)),
            @bitCast(readU32Le(v_bytes, 68)),
        },
        .vision_start_token_id = readU32Le(v_bytes, 72),
        .vision_end_token_id = readU32Le(v_bytes, 76),
    };
    try vh.validateForMeta(meta);
    return vh;
}

const ParsedMeta = struct {
    meta: HierarchyMeta,
    vision: ?schema.VisionHeader,
};

fn parseHierarchyMeta(
    meta_bytes: []const u8,
    has_vision: bool,
    has_swa_flag: bool,
    has_loop_flag: bool,
    has_mtp_flag: bool,
    has_sparse_recall_flag: bool,
    has_lightning_indexer_flag: bool,
    has_coarse_moe_flag: bool,
) ModelIoError!ParsedMeta {
    if (meta_bytes.len < schema.META_BASE_SIZE) {
        return error.InvalidMetadataSize;
    }

    const num_levels = readU32Le(meta_bytes, 0);
    const vocab_size = readU32Le(meta_bytes, 4);
    const enc_embed_dim = readU32Le(meta_bytes, 8);
    const dec_embed_dim = readU32Le(meta_bytes, 12);
    const max_seq_len = readU32Le(meta_bytes, 16);
    const rope_theta: f32 = @bitCast(readU32Le(meta_bytes, 20));
    const norm_eps: f32 = @bitCast(readU32Le(meta_bytes, 24));
    const start_latent_mode = try schema.StartLatentMode.fromTag(meta_bytes[28]);
    const dtype = core.DType.fromTag(meta_bytes[29]) catch return error.InvalidMetadata;
    const raw_mtp_heads: u32 = readU16Le(meta_bytes, 30);
    const local_swa_window = readU32Le(meta_bytes, 32);
    const raw_top_loops = readU32Le(meta_bytes, 36);
    if (has_mtp_flag) {
        if (raw_mtp_heads == 0) return error.UnsupportedFlags;
    } else {
        if (raw_mtp_heads != 0) return error.InvalidMetadata;
    }
    if (has_swa_flag) {
        if (local_swa_window == 0) return error.UnsupportedFlags;
    } else {
        if (local_swa_window != 0) return error.InvalidMetadata;
    }
    if (has_loop_flag) {
        if (raw_top_loops < 2) return error.UnsupportedFlags;
    } else {
        if (raw_top_loops != 0) return error.InvalidMetadata;
    }
    const top_encoder_loops: u32 = if (has_loop_flag) raw_top_loops else 1;
    const mtp_num_heads: u32 = if (has_mtp_flag) raw_mtp_heads else 0;

    if (num_levels == 0 or num_levels > schema.MAX_LEVELS) {
        return error.InvalidHierarchyConfig;
    }

    const lm_meta_size = schema.META_BASE_SIZE + @as(usize, num_levels) * schema.LEVEL_META_SIZE;
    const vision_end = lm_meta_size + (if (has_vision) schema.VISION_HEADER_SIZE else 0);
    const indexer_end = vision_end + (if (has_lightning_indexer_flag) schema.INDEXER_HEADER_SIZE else 0);
    const expected_meta_size = indexer_end + (if (has_coarse_moe_flag) schema.COARSE_MOE_HEADER_SIZE else 0);
    if (meta_bytes.len != expected_meta_size) {
        return error.InvalidMetadataSize;
    }

    var meta = HierarchyMeta{
        .num_levels = num_levels,
        .vocab_size = vocab_size,
        .enc_embed_dim = enc_embed_dim,
        .dec_embed_dim = dec_embed_dim,
        .max_seq_len = max_seq_len,
        .rope_theta = rope_theta,
        .norm_eps = norm_eps,
        .start_latent_mode = start_latent_mode,
        .dtype = dtype,
        .local_swa_window = local_swa_window,
        .top_encoder_loops = top_encoder_loops,
        .mtp_num_heads = mtp_num_heads,
        .levels = @splat(HierarchyMeta.zeroLevel()),
    };

    for (0..num_levels) |lvl| {
        const off = schema.META_BASE_SIZE + lvl * schema.LEVEL_META_SIZE;
        const rec = meta_bytes[off .. off + schema.LEVEL_META_SIZE];
        const chunker_type = try schema.ChunkerType.fromTag(rec[36]);
        if (lvl == 0) {
            if (rec[37] != 0) return error.InvalidMetadata;
            const raw_sparse_k: u32 = readU16Le(rec, 38);
            if (has_sparse_recall_flag) {
                if (raw_sparse_k == 0) return error.UnsupportedFlags;
                meta.sparse_recall_top_k = raw_sparse_k;
            } else {
                if (raw_sparse_k != 0) return error.InvalidMetadata;
            }
        } else {
            if (!checkAllZero(rec[37..40])) return error.InvalidMetadata;
        }

        meta.levels[lvl] = .{
            .chunk_size = readU32Le(rec, 0),
            .prefix_len = readU32Le(rec, 4),
            .hidden_dim = readU32Le(rec, 8),
            .d_ff = readU32Le(rec, 12),
            .n_heads = readU32Le(rec, 16),
            .n_kv_heads = readU32Le(rec, 20),
            .head_dim = readU32Le(rec, 24),
            .enc_layers = readU32Le(rec, 28),
            .dec_layers = readU32Le(rec, 32),
            .chunker_type = chunker_type,
        };
    }

    if (has_lightning_indexer_flag) {
        const idx_bytes = meta_bytes[vision_end..indexer_end];
        if (!checkAllZero(idx_bytes[4..8])) return error.NonZeroPadding;
        const raw_idx_dim: u32 = readU16Le(idx_bytes, 0);
        const raw_idx_heads: u32 = readU16Le(idx_bytes, 2);
        if (raw_idx_dim == 0 or raw_idx_heads == 0) return error.UnsupportedFlags;
        meta.lightning_indexer_dim = raw_idx_dim;
        meta.lightning_indexer_heads = raw_idx_heads;
    }

    if (has_coarse_moe_flag) {
        const moe_bytes = meta_bytes[indexer_end..expected_meta_size];
        if (!checkAllZero(moe_bytes[17..24])) return error.NonZeroPadding;
        const moe_hdr = schema.CoarseMoEHeader{
            .moe_num_experts = readU32Le(moe_bytes, 0),
            .moe_top_k = readU32Le(moe_bytes, 4),
            .moe_num_shared_experts = readU32Le(moe_bytes, 8),
            .moe_intermediate_size = readU32Le(moe_bytes, 12),
            .moe_norm_topk_prob = moe_bytes[16],
        };
        if (moe_hdr.moe_num_experts == 0) return error.UnsupportedFlags;
        try moe_hdr.validate();
        meta.moe_num_experts = moe_hdr.moe_num_experts;
        meta.moe_top_k = moe_hdr.moe_top_k;
        meta.moe_num_shared_experts = moe_hdr.moe_num_shared_experts;
        meta.moe_intermediate_size = moe_hdr.moe_intermediate_size;
        meta.moe_norm_topk_prob = (moe_hdr.moe_norm_topk_prob != 0);
    }

    try meta.validate();
    const vision: ?schema.VisionHeader = if (has_vision)
        try parseVisionHeader(meta_bytes[lm_meta_size..vision_end], &meta)
    else
        null;

    return .{
        .meta = meta,
        .vision = vision,
    };
}

const PayloadRange = struct {
    start: u64,
    end: u64,

    fn lessThan(_: void, a: PayloadRange, b: PayloadRange) bool {
        if (a.start != b.start) return a.start < b.start;
        return a.end < b.end;
    }
};

fn validateTensorName(name: []const u8) ModelIoError!void {
    if (name.len == 0 or name.len > schema.MAX_TENSOR_NAME_LEN) {
        return error.InvalidTensorName;
    }
    for (name) |c| {
        if (c < 0x21 or c > 0x7E) return error.InvalidTensorName;
    }
}

/// Strictly validates a complete RFRT v1 or RFRT v2 checkpoint buffer.
/// All TensorEntry.name slices borrow directly from `bytes`.
pub fn validateBytes(allocator: std.mem.Allocator, bytes: []const u8) ValidateError!ValidatedCheckpoint {
    const header = try parseFixedHeader(bytes);
    const has_vision = (header.flags & schema.FLAG_HAS_VISION_TOWER) != 0;
    const has_swa_flag = (header.flags & schema.FLAG_HAS_SWA_WINDOW) != 0;
    const has_loop_flag = (header.flags & schema.FLAG_HAS_LOOPED_TOP_ENCODER) != 0;
    const has_mtp_flag = (header.flags & schema.FLAG_HAS_MTP_HEADS) != 0;
    const has_sparse_recall_flag = (header.flags & schema.FLAG_HAS_SPARSE_RECALL) != 0;
    const has_lightning_indexer_flag = (header.flags & schema.FLAG_HAS_LIGHTNING_INDEXER) != 0;
    const has_coarse_moe_flag = (header.flags & schema.FLAG_HAS_COARSE_MOE) != 0;

    const meta_start: usize = @intCast(header.meta_offset);
    const meta_end: usize = @intCast(header.meta_offset + header.meta_size);
    const parsed_meta = try parseHierarchyMeta(bytes[meta_start..meta_end], has_vision, has_swa_flag, has_loop_flag, has_mtp_flag, has_sparse_recall_flag, has_lightning_indexer_flag, has_coarse_moe_flag);
    const meta = parsed_meta.meta;
    const vision = parsed_meta.vision;

    const table_start: usize = @intCast(header.table_offset);
    const table_end: usize = @intCast(header.table_offset + header.table_size);
    const table_bytes = bytes[table_start..table_end];

    const tensor_count: usize = header.tensor_count;
    // Prevent malicious header tensor_count from triggering huge allocations before bounds checks.
    if (tensor_count > table_bytes.len / MIN_TENSOR_ENTRY_BYTES) {
        return error.TruncatedTable;
    }

    const entries = try allocator.alloc(TensorEntry, tensor_count);
    errdefer allocator.free(entries);

    var ranges = try allocator.alloc(PayloadRange, tensor_count);
    defer allocator.free(ranges);

    var seen_names = std.StringHashMap(void).init(allocator);
    defer seen_names.deinit();
    try seen_names.ensureTotalCapacity(@intCast(tensor_count));

    var cursor: usize = 0;
    for (0..tensor_count) |i| {
        if (table_bytes.len - cursor < 8) return error.TruncatedTable;

        const name_len: usize = readU16Le(table_bytes, cursor);
        const dtype_tag = table_bytes[cursor + 2];
        const rank: usize = table_bytes[cursor + 3];
        const reserved = readU32Le(table_bytes, cursor + 4);
        cursor += 8;

        if (reserved != 0) return error.InvalidTensorEntry;
        if (name_len == 0 or name_len > schema.MAX_TENSOR_NAME_LEN) return error.InvalidTensorName;
        if (rank > core.MAX_RANK) return error.UnsupportedRank;

        const dtype = try core.DType.fromTag(dtype_tag);

        const dims_bytes = rank * 8;
        const tail_bytes = std.math.add(usize, dims_bytes + 16, name_len) catch return error.IntegerOverflow;
        if (table_bytes.len - cursor < tail_bytes) return error.TruncatedTable;

        var dims: [core.MAX_RANK]usize = @splat(0);
        for (0..rank) |r| {
            const raw_d = readU64Le(table_bytes, cursor + r * 8);
            dims[r] = std.math.cast(usize, raw_d) orelse return error.IntegerOverflow;
        }
        cursor += dims_bytes;

        const payload_rel_offset = readU64Le(table_bytes, cursor);
        const byte_size = readU64Le(table_bytes, cursor + 8);
        cursor += 16;

        const name = table_bytes[cursor .. cursor + name_len];
        cursor += name_len;
        try validateTensorName(name);

        const shape = core.Shape.init(dims[0..rank]) catch |err| switch (err) {
            error.ShapeOverflow, error.ByteSizeOverflow, error.StrideOverflow => return error.IntegerOverflow,
            else => return err,
        };
        const computed_bytes_usize = shape.byteSize(dtype) catch |err| switch (err) {
            error.ShapeOverflow, error.ByteSizeOverflow, error.StrideOverflow => return error.IntegerOverflow,
            else => return err,
        };
        const computed_bytes: u64 = @intCast(computed_bytes_usize);
        if (byte_size != computed_bytes) {
            return error.TensorByteSizeMismatch;
        }

        if (payload_rel_offset % schema.PAYLOAD_ALIGNMENT != 0) {
            return error.UnalignedTensorOffset;
        }
        const rel_end = std.math.add(u64, payload_rel_offset, byte_size) catch return error.IntegerOverflow;
        if (rel_end > header.payload_size) {
            return error.TensorOutOfBounds;
        }

        const gop = try seen_names.getOrPut(name);
        if (gop.found_existing) {
            return error.DuplicateTensor;
        }

        const desc = core.TensorDesc.initContiguousAligned(dtype, dims[0..rank], schema.PAYLOAD_ALIGNMENT) catch |err| switch (err) {
            error.ShapeOverflow, error.ByteSizeOverflow, error.StrideOverflow => return error.IntegerOverflow,
            else => return err,
        };

        entries[i] = .{
            .name = name,
            .dtype = dtype,
            .shape = shape,
            .desc = desc,
            .payload_rel_offset = payload_rel_offset,
            .byte_size = byte_size,
            .group = .decoder_and_head, // Populated from canonical manifest below
        };
        ranges[i] = .{
            .start = payload_rel_offset,
            .end = rel_end,
        };
    }

    if (cursor != table_bytes.len) {
        return error.InvalidTableSize;
    }

    // Reject overlapping payload regions via O(N log N) interval sweep.
    std.mem.sort(PayloadRange, ranges, {}, PayloadRange.lessThan);
    for (1..ranges.len) |i| {
        if (ranges[i].start < ranges[i - 1].end) {
            return error.OverlappingTensorData;
        }
    }

    // Cross-check exact equivalence with canonical PHOTON (+ optional vision) manifest.
    var manifest = try schema.generateExpectedManifestWithVision(
        allocator,
        &meta,
        if (vision) |*vh| vh else null,
    );
    defer manifest.deinit();

    var expected_map = std.StringHashMap(usize).init(allocator);
    defer expected_map.deinit();
    try expected_map.ensureTotalCapacity(@intCast(manifest.tensors.len));
    for (manifest.tensors, 0..) |*exp, idx| {
        try expected_map.putNoClobber(exp.name(), idx);
    }

    const matched = try allocator.alloc(bool, manifest.tensors.len);
    defer allocator.free(matched);
    @memset(matched, false);

    var actual_total_params: u64 = 0;
    for (entries) |*entry| {
        if (!has_vision and std.mem.startsWith(u8, entry.name, "vision.")) {
            return error.UnexpectedTensor;
        }
        const exp_idx = expected_map.get(entry.name) orelse return error.UnexpectedTensor;
        const exp = &manifest.tensors[exp_idx];
        if (entry.dtype != exp.dtype) return error.TensorDTypeMismatch;
        if (!entry.shape.eql(exp.shape)) return error.TensorShapeMismatch;
        entry.group = exp.group;
        matched[exp_idx] = true;

        const elem_count = entry.shape.numel() catch return error.IntegerOverflow;
        actual_total_params = std.math.add(u64, actual_total_params, @intCast(elem_count)) catch return error.IntegerOverflow;
    }

    for (matched) |is_present| {
        if (!is_present) return error.MissingTensor;
    }

    var expected_total_params = try meta.totalParameters();
    if (vision) |*vh| {
        const vision_params = try vh.totalParameters(&meta);
        expected_total_params = std.math.add(u64, expected_total_params, vision_params) catch return error.IntegerOverflow;
    }
    if (actual_total_params != expected_total_params) {
        return error.ParameterCountMismatch;
    }

    // Whole-file SHA-256 verification (Header + Metadata + VisionHeader + Table + Padding + Payload).
    const trailer_offset: usize = @intCast(header.payload_offset + header.payload_size);
    const computed_digest = computeTrailerSha256(bytes[0..trailer_offset]);
    const stored_digest = bytes[trailer_offset .. trailer_offset + schema.SHA256_SIZE];
    if (!std.crypto.timing_safe.eql([schema.SHA256_SIZE]u8, computed_digest, stored_digest[0..schema.SHA256_SIZE].*)) {
        return error.ChecksumMismatch;
    }

    return .{
        .allocator = allocator,
        .header = header,
        .meta = meta,
        .vision = vision,
        .entries = entries,
        .payload_offset = @intCast(header.payload_offset),
        .payload_size = @intCast(header.payload_size),
        .sha256 = computed_digest,
        .total_parameters = actual_total_params,
    };
}
