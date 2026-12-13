const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const vision_io = @import("../vision/image_io.zig");
const config_mod = @import("config.zig");

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;

pub const VisionMetadata = config_mod.VisionMetadata;
pub const Qwen38Config = config_mod.Qwen38Config;
pub const Qwen38Error = config_mod.Qwen38Error;
pub const RgbaImageView = vision_io.RgbaImageView;

extern "c" fn erf(x: f64) f64;

pub const QWEN38_VIT_LAYER_NORM_EPS: f32 = 1e-6;
pub const QWEN38_VIT_ROPE_THETA: f32 = 10_000.0;
pub const QWEN38_IMAGE_MEAN: [3]f32 = .{ 0.5, 0.5, 0.5 };
pub const QWEN38_IMAGE_STD: [3]f32 = .{ 0.5, 0.5, 0.5 };
pub const DEFAULT_MIN_PIXELS: usize = 256 * 28 * 28;
pub const DEFAULT_MAX_PIXELS: usize = 1024 * 1024;
pub const MAX_ASPECT_RATIO: f64 = 200.0;

const SQRT_2_OVER_PI_F64: f64 = @sqrt(2.0 / std.math.pi);
const GELU_TANH_COEFF_F64: f64 = 0.044715;
const INV_SQRT2_F64: f64 = 1.0 / @sqrt(2.0);

pub const VisionError = error{
    InvalidVisionConfig,
    InvalidImageDimensions,
    AspectRatioExceeded,
    VisionTowerReleased,
} || Qwen38Error || vision_io.ImageIoError || MetalError || CoreError || std.mem.Allocator.Error;

// ============================================================================
// Image Preprocessing: Smart Resize + 2x2 Spatial-Merge Patch Extraction
// ============================================================================

pub const SmartResizeOptions = struct {
    min_pixels: usize = DEFAULT_MIN_PIXELS,
    max_pixels: usize = DEFAULT_MAX_PIXELS,
    mean: [3]f32 = QWEN38_IMAGE_MEAN,
    std_dev: [3]f32 = QWEN38_IMAGE_STD,
};

pub const SmartResizeResult = struct {
    height: u32,
    width: u32,
};

/// Computes aspect-ratio-preserving `(target_h, target_w)` rounded to multiples of `factor`
/// (`patch_size * spatial_merge_size = 32`), clamped to `[min_pixels, max_pixels]`.
pub fn smartResize(
    height: u32,
    width: u32,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) VisionError!SmartResizeResult {
    if (height == 0 or width == 0 or factor == 0) return error.InvalidImageDimensions;
    if (max_pixels > 0 and min_pixels > max_pixels) return error.InvalidVisionConfig;

    const h_f: f64 = @floatFromInt(height);
    const w_f: f64 = @floatFromInt(width);
    const ratio: f64 = @max(h_f, w_f) / @min(h_f, w_f);
    if (ratio > MAX_ASPECT_RATIO) return error.AspectRatioExceeded;

    const fac_f: f64 = @floatFromInt(factor);
    var h_bar: usize = @max(factor, @as(usize, @intFromFloat(@round(h_f / fac_f))) * factor);
    var w_bar: usize = @max(factor, @as(usize, @intFromFloat(@round(w_f / fac_f))) * factor);

    const area_bar = std.math.mul(usize, h_bar, w_bar) catch return error.InvalidImageDimensions;
    if (max_pixels > 0 and area_bar > max_pixels) {
        const beta = @sqrt((h_f * w_f) / @as(f64, @floatFromInt(max_pixels)));
        const h_scaled: usize = @intFromFloat(@floor(h_f / beta / fac_f));
        const w_scaled: usize = @intFromFloat(@floor(w_f / beta / fac_f));
        h_bar = @max(factor, h_scaled * factor);
        w_bar = @max(factor, w_scaled * factor);
    } else if (min_pixels > 0 and area_bar < min_pixels) {
        const beta = @sqrt(@as(f64, @floatFromInt(min_pixels)) / (h_f * w_f));
        const h_scaled: usize = @intFromFloat(@ceil(h_f * beta / fac_f));
        const w_scaled: usize = @intFromFloat(@ceil(w_f * beta / fac_f));
        h_bar = @max(factor, h_scaled * factor);
        w_bar = @max(factor, w_scaled * factor);
    }

    const out_h = std.math.cast(u32, h_bar) orelse return error.InvalidImageDimensions;
    const out_w = std.math.cast(u32, w_bar) orelse return error.InvalidImageDimensions;
    return .{ .height = out_h, .width = out_w };
}

pub const PreprocessedImage = struct {
    allocator: std.mem.Allocator,
    /// `[num_patches, in_channels * temporal_patch_size * patch_size * patch_size]`
    /// emitted in exact `spatial_merge_size x spatial_merge_size` block order `(br, bc, mr, mc)`.
    patches: []f32,
    resized_height: u32,
    resized_width: u32,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    grid_h_merged: usize,
    grid_w_merged: usize,
    num_patches: usize,
    num_tokens: usize,
    patch_dim: usize,

    pub fn deinit(self: *PreprocessedImage) void {
        self.allocator.free(self.patches);
        self.patches = &.{};
    }
};

/// Smart-resizes an RGBA8 image, normalizes RGB with `(px/255 - mean) / std`, and packs
/// patches in Qwen3.5/Qwen3.8 `2x2` spatial-merge order `[num_patches, 3 * T * P * P]`.
pub fn preprocessImageForQwen38(
    allocator: std.mem.Allocator,
    src: RgbaImageView,
    meta: VisionMetadata,
    opts: SmartResizeOptions,
) VisionError!PreprocessedImage {
    try meta.validate();
    try src.validate();
    for (0..3) |c| {
        if (!std.math.isFinite(opts.mean[c]) or !std.math.isFinite(opts.std_dev[c]) or opts.std_dev[c] <= 0.0) {
            return error.InvalidNormalization;
        }
    }

    const factor = meta.spatialFactor();
    const target = try smartResize(src.height, src.width, factor, opts.min_pixels, opts.max_pixels);

    var resized_owned: ?vision_io.RgbaImage = null;
    defer if (resized_owned) |*img| img.deinit();

    const img_view: RgbaImageView = if (src.width == target.width and src.height == target.height)
        src
    else blk: {
        resized_owned = try vision_io.resizeRgba8Bilinear(allocator, src, target.width, target.height);
        break :blk resized_owned.?.view();
    };

    return extractPatchesDirect(allocator, img_view, meta, opts.mean, opts.std_dev);
}

/// Extracts patches directly from an already-factor-aligned RGBA8 image without resizing.
pub fn extractPatchesDirect(
    allocator: std.mem.Allocator,
    img: RgbaImageView,
    meta: VisionMetadata,
    mean: [3]f32,
    std_dev: [3]f32,
) VisionError!PreprocessedImage {
    try meta.validate();
    try img.validate();

    const p = meta.patch_size;
    const tp = meta.temporal_patch_size;
    const m = meta.spatial_merge_size;
    const factor = p * m;

    const h: usize = img.height;
    const w: usize = img.width;
    if (h < factor or w < factor or (h % factor) != 0 or (w % factor) != 0) {
        return error.InvalidImageDimensions;
    }

    const grid_h = h / p;
    const grid_w = w / p;
    const grid_h_merged = grid_h / m;
    const grid_w_merged = grid_w / m;
    const num_patches = grid_h * grid_w;
    const num_tokens = grid_h_merged * grid_w_merged;
    const patch_dim = meta.patchInputDim();

    const total_elems = std.math.mul(usize, num_patches, patch_dim) catch return error.InvalidImageDimensions;
    const patches = try allocator.alloc(f32, total_elems);
    errdefer allocator.free(patches);

    const inv255: f32 = 1.0 / 255.0;
    const p2 = p * p;
    const tp_p2 = tp * p2;

    var lut: [3][256]f32 = undefined;
    for (0..3) |ch| {
        const mean_c = mean[ch];
        const inv_std_c = 1.0 / std_dev[ch];
        for (0..256) |v| {
            lut[ch][v] = (@as(f32, @floatFromInt(v)) * inv255 - mean_c) * inv_std_c;
        }
    }

    var tok_idx: usize = 0;
    for (0..grid_h_merged) |br| {
        for (0..grid_w_merged) |bc| {
            for (0..m) |mr| {
                for (0..m) |mc| {
                    const pr = br * m + mr;
                    const pc = bc * m + mc;
                    const dst_patch = patches[tok_idx * patch_dim .. (tok_idx + 1) * patch_dim];
                    const dst_r = dst_patch[0..p2];
                    const dst_g = dst_patch[tp_p2 .. tp_p2 + p2];
                    const dst_b = dst_patch[2 * tp_p2 .. 2 * tp_p2 + p2];
                    const y0 = pr * p;
                    const x0 = pc * p;

                    for (0..p) |ph| {
                        const row_pix = (y0 + ph) * w + x0;
                        const sp_row = ph * p;
                        for (0..p) |pw| {
                            const rgba_off = (row_pix + pw) * 4;
                            const sp = sp_row + pw;
                            dst_r[sp] = lut[0][img.rgba_pixels[rgba_off + 0]];
                            dst_g[sp] = lut[1][img.rgba_pixels[rgba_off + 1]];
                            dst_b[sp] = lut[2][img.rgba_pixels[rgba_off + 2]];
                        }
                    }
                    // Still image: contiguous memcpy across `temporal_patch_size` (`T = 2`).
                    if (tp > 1) {
                        for (0..3) |ch| {
                            const ch_base = ch * tp_p2;
                            const src_plane = dst_patch[ch_base .. ch_base + p2];
                            for (1..tp) |t| {
                                @memcpy(dst_patch[ch_base + t * p2 .. ch_base + (t + 1) * p2], src_plane);
                            }
                        }
                    }
                    tok_idx += 1;
                }
            }
        }
    }
    std.debug.assert(tok_idx == num_patches);

    return .{
        .allocator = allocator,
        .patches = patches,
        .resized_height = img.height,
        .resized_width = img.width,
        .grid_t = 1,
        .grid_h = grid_h,
        .grid_w = grid_w,
        .grid_h_merged = grid_h_merged,
        .grid_w_merged = grid_w_merged,
        .num_patches = num_patches,
        .num_tokens = num_tokens,
        .patch_dim = patch_dim,
    };
}

/// Decodes PNG/JPEG/HEIC/WebP bytes via native Apple ImageIO and preprocesses for Qwen3.5/Qwen3.8 ViT.
pub fn preprocessImageBytesForQwen38(
    allocator: std.mem.Allocator,
    encoded_bytes: []const u8,
    meta: VisionMetadata,
    opts: SmartResizeOptions,
) VisionError!PreprocessedImage {
    var img = try vision_io.decodeMemory(encoded_bytes, vision_io.DEFAULT_MAX_DIM);
    defer img.deinit();
    return preprocessImageForQwen38(allocator, img.view(), meta, opts);
}

/// Decodes an image file via native Apple ImageIO and preprocesses for Qwen3.5/Qwen3.8 ViT.
pub fn preprocessImageFileForQwen38(
    allocator: std.mem.Allocator,
    path: []const u8,
    meta: VisionMetadata,
    opts: SmartResizeOptions,
) VisionError!PreprocessedImage {
    var img = try vision_io.decodeFile(path, vision_io.DEFAULT_MAX_DIM);
    defer img.deinit();
    return preprocessImageForQwen38(allocator, img.view(), meta, opts);
}

// ============================================================================
// Exact Host Weights & Safetensors Loader (`model.visual.*`)
// ============================================================================

pub const Qwen38VisionBlockWeights = struct {
    norm1_weight: []f32, // [D_vis]
    norm1_bias: []f32, // [D_vis]
    qkv_weight: []f32, // [3 * D_vis, D_vis]
    qkv_bias: []f32, // [3 * D_vis]
    proj_weight: []f32, // [D_vis, D_vis]
    proj_bias: []f32, // [D_vis]
    norm2_weight: []f32, // [D_vis]
    norm2_bias: []f32, // [D_vis]
    fc1_weight: []f32, // [intermediate_size, D_vis]
    fc1_bias: []f32, // [intermediate_size]
    fc2_weight: []f32, // [D_vis, intermediate_size]
    fc2_bias: []f32, // [D_vis]

    pub fn deinit(self: *Qwen38VisionBlockWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.norm1_weight);
        allocator.free(self.norm1_bias);
        allocator.free(self.qkv_weight);
        allocator.free(self.qkv_bias);
        allocator.free(self.proj_weight);
        allocator.free(self.proj_bias);
        allocator.free(self.norm2_weight);
        allocator.free(self.norm2_bias);
        allocator.free(self.fc1_weight);
        allocator.free(self.fc1_bias);
        allocator.free(self.fc2_weight);
        allocator.free(self.fc2_bias);
    }
};

/// Decoded FP32 host weights for `Qwen3_5VisionModel` (`Qwen3.5-0.8B` & `Qwen3.8-27B`).
pub const Qwen38VisionHostWeights = struct {
    allocator: std.mem.Allocator,
    config: VisionMetadata,

    patch_embed_weight: []f32, // [D_vis, 3 * T * P * P]
    patch_embed_bias: []f32, // [D_vis]
    pos_embed: []f32, // [num_position_embeddings, D_vis]
    blocks: []Qwen38VisionBlockWeights, // [depth]

    merger_norm_weight: []f32, // [D_vis]
    merger_norm_bias: []f32, // [D_vis]
    merger_fc1_weight: []f32, // [merged_d, merged_d]
    merger_fc1_bias: []f32, // [merged_d]
    merger_fc2_weight: []f32, // [out_hidden_size, merged_d]
    merger_fc2_bias: []f32, // [out_hidden_size]

    pub fn deinit(self: *Qwen38VisionHostWeights) void {
        for (self.blocks) |*b| b.deinit(self.allocator);
        self.allocator.free(self.blocks);
        self.blocks = &.{};
        self.allocator.free(self.patch_embed_weight);
        self.allocator.free(self.patch_embed_bias);
        self.allocator.free(self.pos_embed);
        self.allocator.free(self.merger_norm_weight);
        self.allocator.free(self.merger_norm_bias);
        self.allocator.free(self.merger_fc1_weight);
        self.allocator.free(self.merger_fc1_bias);
        self.allocator.free(self.merger_fc2_weight);
        self.allocator.free(self.merger_fc2_bias);
    }

    /// Loads `model.visual.*` from an HF directory (`config.json` + safetensors).
    pub fn loadFromSafetensorsDir(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
    ) (VisionError || model.ShardedSafetensors.OpenDirError)!Qwen38VisionHostWeights {
        var cfg = try Qwen38Config.loadFromDir(allocator, dir, io);
        defer cfg.deinit();
        if (!cfg.vision.isEnabled()) return error.InvalidVisionConfig;

        var st = try model.ShardedSafetensors.openDir(allocator, dir, io);
        defer st.deinit();

        return loadFromSharded(allocator, cfg.vision, &st);
    }

    /// Loads and strictly shape-checks all `model.visual.*` tensors from an already-opened `ShardedSafetensors`.
    pub fn loadFromSharded(
        allocator: std.mem.Allocator,
        meta: VisionMetadata,
        st: *const model.ShardedSafetensors,
    ) VisionError!Qwen38VisionHostWeights {
        try meta.validate();

        const prefix: []const u8 = if (st.findTensor("model.visual.patch_embed.proj.weight") != null)
            "model.visual."
        else if (st.findTensor("visual.patch_embed.proj.weight") != null)
            "visual."
        else
            return error.MissingTensor;

        const d = meta.hidden_size;
        const ff = meta.intermediate_size;
        const merged_d = meta.mergedHiddenSize();
        const out_d = meta.out_hidden_size;
        const patch_in = meta.patchInputDim();

        var name_buf: [256]u8 = undefined;

        const patch_w_name = std.fmt.bufPrint(&name_buf, "{s}patch_embed.proj.weight", .{prefix}) catch return error.InvalidConfig;
        const patch_w_info = st.findTensor(patch_w_name) orelse return error.MissingTensor;
        const valid_patch_shape = (patch_w_info.shape.len == 5 and
            patch_w_info.shape[0] == d and
            patch_w_info.shape[1] == meta.in_channels and
            patch_w_info.shape[2] == meta.temporal_patch_size and
            patch_w_info.shape[3] == meta.patch_size and
            patch_w_info.shape[4] == meta.patch_size) or
            (patch_w_info.shape.len == 2 and patch_w_info.shape[0] == d and patch_w_info.shape[1] == patch_in);
        if (!valid_patch_shape) return error.TensorShapeMismatch;
        const patch_embed_weight = try loadTensorF32Checked(allocator, st, patch_w_name, d * patch_in);
        errdefer allocator.free(patch_embed_weight);

        const patch_b_name = std.fmt.bufPrint(&name_buf, "{s}patch_embed.proj.bias", .{prefix}) catch return error.InvalidConfig;
        const patch_embed_bias = try loadTensorShape1D(allocator, st, patch_b_name, d);
        errdefer allocator.free(patch_embed_bias);

        const pos_name = std.fmt.bufPrint(&name_buf, "{s}pos_embed.weight", .{prefix}) catch return error.InvalidConfig;
        const pos_embed = try loadTensorShape2D(allocator, st, pos_name, meta.num_position_embeddings, d);
        errdefer allocator.free(pos_embed);

        const blocks = try allocator.alloc(Qwen38VisionBlockWeights, meta.depth);
        var loaded_blocks: usize = 0;
        errdefer {
            for (blocks[0..loaded_blocks]) |*b| b.deinit(allocator);
            allocator.free(blocks);
        }

        for (0..meta.depth) |bi| {
            const norm1_w = try loadBlockTensor1D(allocator, st, prefix, bi, "norm1.weight", d);
            errdefer allocator.free(norm1_w);
            const norm1_b = try loadBlockTensor1D(allocator, st, prefix, bi, "norm1.bias", d);
            errdefer allocator.free(norm1_b);
            const qkv_w = try loadBlockTensor2D(allocator, st, prefix, bi, "attn.qkv.weight", 3 * d, d);
            errdefer allocator.free(qkv_w);
            const qkv_b = try loadBlockTensor1D(allocator, st, prefix, bi, "attn.qkv.bias", 3 * d);
            errdefer allocator.free(qkv_b);
            const proj_w = try loadBlockTensor2D(allocator, st, prefix, bi, "attn.proj.weight", d, d);
            errdefer allocator.free(proj_w);
            const proj_b = try loadBlockTensor1D(allocator, st, prefix, bi, "attn.proj.bias", d);
            errdefer allocator.free(proj_b);
            const norm2_w = try loadBlockTensor1D(allocator, st, prefix, bi, "norm2.weight", d);
            errdefer allocator.free(norm2_w);
            const norm2_b = try loadBlockTensor1D(allocator, st, prefix, bi, "norm2.bias", d);
            errdefer allocator.free(norm2_b);
            const fc1_w = try loadBlockTensor2D(allocator, st, prefix, bi, "mlp.linear_fc1.weight", ff, d);
            errdefer allocator.free(fc1_w);
            const fc1_b = try loadBlockTensor1D(allocator, st, prefix, bi, "mlp.linear_fc1.bias", ff);
            errdefer allocator.free(fc1_b);
            const fc2_w = try loadBlockTensor2D(allocator, st, prefix, bi, "mlp.linear_fc2.weight", d, ff);
            errdefer allocator.free(fc2_w);
            const fc2_b = try loadBlockTensor1D(allocator, st, prefix, bi, "mlp.linear_fc2.bias", d);

            blocks[bi] = .{
                .norm1_weight = norm1_w,
                .norm1_bias = norm1_b,
                .qkv_weight = qkv_w,
                .qkv_bias = qkv_b,
                .proj_weight = proj_w,
                .proj_bias = proj_b,
                .norm2_weight = norm2_w,
                .norm2_bias = norm2_b,
                .fc1_weight = fc1_w,
                .fc1_bias = fc1_b,
                .fc2_weight = fc2_w,
                .fc2_bias = fc2_b,
            };
            loaded_blocks += 1;
        }

        const mn_w_name = std.fmt.bufPrint(&name_buf, "{s}merger.norm.weight", .{prefix}) catch return error.InvalidConfig;
        const merger_norm_weight = try loadTensorShape1D(allocator, st, mn_w_name, d);
        errdefer allocator.free(merger_norm_weight);

        const mn_b_name = std.fmt.bufPrint(&name_buf, "{s}merger.norm.bias", .{prefix}) catch return error.InvalidConfig;
        const merger_norm_bias = try loadTensorShape1D(allocator, st, mn_b_name, d);
        errdefer allocator.free(merger_norm_bias);

        const mfc1_w_name = std.fmt.bufPrint(&name_buf, "{s}merger.linear_fc1.weight", .{prefix}) catch return error.InvalidConfig;
        const merger_fc1_weight = try loadTensorShape2D(allocator, st, mfc1_w_name, merged_d, merged_d);
        errdefer allocator.free(merger_fc1_weight);

        const mfc1_b_name = std.fmt.bufPrint(&name_buf, "{s}merger.linear_fc1.bias", .{prefix}) catch return error.InvalidConfig;
        const merger_fc1_bias = try loadTensorShape1D(allocator, st, mfc1_b_name, merged_d);
        errdefer allocator.free(merger_fc1_bias);

        const mfc2_w_name = std.fmt.bufPrint(&name_buf, "{s}merger.linear_fc2.weight", .{prefix}) catch return error.InvalidConfig;
        const merger_fc2_weight = try loadTensorShape2D(allocator, st, mfc2_w_name, out_d, merged_d);
        errdefer allocator.free(merger_fc2_weight);

        const mfc2_b_name = std.fmt.bufPrint(&name_buf, "{s}merger.linear_fc2.bias", .{prefix}) catch return error.InvalidConfig;
        const merger_fc2_bias = try loadTensorShape1D(allocator, st, mfc2_b_name, out_d);

        return .{
            .allocator = allocator,
            .config = meta,
            .patch_embed_weight = patch_embed_weight,
            .patch_embed_bias = patch_embed_bias,
            .pos_embed = pos_embed,
            .blocks = blocks,
            .merger_norm_weight = merger_norm_weight,
            .merger_norm_bias = merger_norm_bias,
            .merger_fc1_weight = merger_fc1_weight,
            .merger_fc1_bias = merger_fc1_bias,
            .merger_fc2_weight = merger_fc2_weight,
            .merger_fc2_bias = merger_fc2_bias,
        };
    }

    /// Deterministic seeded synthetic ViT generator supporting arbitrary `head_dim` (64, 72, etc.).
    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        meta: VisionMetadata,
        seed: u64,
    ) VisionError!Qwen38VisionHostWeights {
        try meta.validate();
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

        const d = meta.hidden_size;
        const ff = meta.intermediate_size;
        const merged_d = meta.mergedHiddenSize();
        const out_d = meta.out_hidden_size;
        const patch_in = meta.patchInputDim();

        const scale_patch: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(patch_in)));
        const scale_d: f32 = 0.30 / @sqrt(@as(f32, @floatFromInt(d)));
        const scale_ff: f32 = 0.30 / @sqrt(@as(f32, @floatFromInt(ff)));
        const scale_m: f32 = 0.25 / @sqrt(@as(f32, @floatFromInt(merged_d)));

        const patch_embed_weight = try allocRand(allocator, rand, d * patch_in, scale_patch);
        errdefer allocator.free(patch_embed_weight);
        const patch_embed_bias = try allocRand(allocator, rand, d, 0.05);
        errdefer allocator.free(patch_embed_bias);
        const pos_embed = try allocRand(allocator, rand, meta.num_position_embeddings * d, 0.08);
        errdefer allocator.free(pos_embed);

        const blocks = try allocator.alloc(Qwen38VisionBlockWeights, meta.depth);
        var built: usize = 0;
        errdefer {
            for (blocks[0..built]) |*b| b.deinit(allocator);
            allocator.free(blocks);
        }

        for (0..meta.depth) |bi| {
            const norm1_w = try allocNormWeight(allocator, rand, d);
            errdefer allocator.free(norm1_w);
            const norm1_b = try allocRand(allocator, rand, d, 0.03);
            errdefer allocator.free(norm1_b);
            const qkv_w = try allocRand(allocator, rand, 3 * d * d, scale_d);
            errdefer allocator.free(qkv_w);
            const qkv_b = try allocRand(allocator, rand, 3 * d, 0.04);
            errdefer allocator.free(qkv_b);
            const proj_w = try allocRand(allocator, rand, d * d, scale_d);
            errdefer allocator.free(proj_w);
            const proj_b = try allocRand(allocator, rand, d, 0.03);
            errdefer allocator.free(proj_b);
            const norm2_w = try allocNormWeight(allocator, rand, d);
            errdefer allocator.free(norm2_w);
            const norm2_b = try allocRand(allocator, rand, d, 0.03);
            errdefer allocator.free(norm2_b);
            const fc1_w = try allocRand(allocator, rand, ff * d, scale_d);
            errdefer allocator.free(fc1_w);
            const fc1_b = try allocRand(allocator, rand, ff, 0.04);
            errdefer allocator.free(fc1_b);
            const fc2_w = try allocRand(allocator, rand, d * ff, scale_ff);
            errdefer allocator.free(fc2_w);
            const fc2_b = try allocRand(allocator, rand, d, 0.03);

            blocks[bi] = .{
                .norm1_weight = norm1_w,
                .norm1_bias = norm1_b,
                .qkv_weight = qkv_w,
                .qkv_bias = qkv_b,
                .proj_weight = proj_w,
                .proj_bias = proj_b,
                .norm2_weight = norm2_w,
                .norm2_bias = norm2_b,
                .fc1_weight = fc1_w,
                .fc1_bias = fc1_b,
                .fc2_weight = fc2_w,
                .fc2_bias = fc2_b,
            };
            built += 1;
        }

        const merger_norm_weight = try allocNormWeight(allocator, rand, d);
        errdefer allocator.free(merger_norm_weight);
        const merger_norm_bias = try allocRand(allocator, rand, d, 0.03);
        errdefer allocator.free(merger_norm_bias);
        const merger_fc1_weight = try allocRand(allocator, rand, merged_d * merged_d, scale_m);
        errdefer allocator.free(merger_fc1_weight);
        const merger_fc1_bias = try allocRand(allocator, rand, merged_d, 0.03);
        errdefer allocator.free(merger_fc1_bias);
        const merger_fc2_weight = try allocRand(allocator, rand, out_d * merged_d, scale_m);
        errdefer allocator.free(merger_fc2_weight);
        const merger_fc2_bias = try allocRand(allocator, rand, out_d, 0.03);

        return .{
            .allocator = allocator,
            .config = meta,
            .patch_embed_weight = patch_embed_weight,
            .patch_embed_bias = patch_embed_bias,
            .pos_embed = pos_embed,
            .blocks = blocks,
            .merger_norm_weight = merger_norm_weight,
            .merger_norm_bias = merger_norm_bias,
            .merger_fc1_weight = merger_fc1_weight,
            .merger_fc1_bias = merger_fc1_bias,
            .merger_fc2_weight = merger_fc2_weight,
            .merger_fc2_bias = merger_fc2_bias,
        };
    }
};

fn loadTensorF32Checked(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    name: []const u8,
    expected_len: usize,
) VisionError![]f32 {
    const info = st.findTensor(name) orelse return error.MissingTensor;
    if (info.num_elements != expected_len) return error.TensorShapeMismatch;
    const out = try allocator.alloc(f32, expected_len);
    errdefer allocator.free(out);
    try st.copyTensorAsF32(name, out);
    return out;
}

fn loadTensorShape1D(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    name: []const u8,
    dim0: usize,
) VisionError![]f32 {
    const info = st.findTensor(name) orelse return error.MissingTensor;
    if (info.shape.len != 1 or info.shape[0] != dim0) return error.TensorShapeMismatch;
    return loadTensorF32Checked(allocator, st, name, dim0);
}

fn loadTensorShape2D(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    name: []const u8,
    dim0: usize,
    dim1: usize,
) VisionError![]f32 {
    const info = st.findTensor(name) orelse return error.MissingTensor;
    if (info.shape.len != 2 or info.shape[0] != dim0 or info.shape[1] != dim1) return error.TensorShapeMismatch;
    return loadTensorF32Checked(allocator, st, name, dim0 * dim1);
}

fn loadBlockTensor1D(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    prefix: []const u8,
    block_idx: usize,
    suffix: []const u8,
    dim0: usize,
) VisionError![]f32 {
    var buf: [256]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}blocks.{d}.{s}", .{ prefix, block_idx, suffix }) catch return error.InvalidConfig;
    return loadTensorShape1D(allocator, st, name, dim0);
}

fn loadBlockTensor2D(
    allocator: std.mem.Allocator,
    st: *const model.ShardedSafetensors,
    prefix: []const u8,
    block_idx: usize,
    suffix: []const u8,
    dim0: usize,
    dim1: usize,
) VisionError![]f32 {
    var buf: [256]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}blocks.{d}.{s}", .{ prefix, block_idx, suffix }) catch return error.InvalidConfig;
    return loadTensorShape2D(allocator, st, name, dim0, dim1);
}

fn allocRand(allocator: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    }
    return out;
}

fn allocNormWeight(allocator: std.mem.Allocator, rand: std.Random, n: usize) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*v| {
        v.* = 1.0 + (rand.float(f32) * 2.0 - 1.0) * 0.15;
    }
    return out;
}

// ============================================================================
// Encoded Image Output Contracts (Host FP32 & GPU Metal Buffer)
// ============================================================================

/// Host FP32 encoded visual token sequence + merged grid metadata for 3D M-RoPE.
pub const EncodedImageResult = struct {
    allocator: std.mem.Allocator,
    /// `[num_tokens, out_hidden_size]` FP32 visual embeddings ready to inject into LM.
    embeddings: []f32,
    grid_t: usize,
    grid_h_merged: usize,
    grid_w_merged: usize,
    num_tokens: usize,
    out_hidden_size: usize,
    encode_gpu_ns: u64 = 0,

    pub fn deinit(self: *EncodedImageResult) void {
        self.allocator.free(self.embeddings);
        self.embeddings = &.{};
    }
};

/// GPU-resident encoded visual token sequence (`metal.Buffer` holding `[num_tokens, out_hidden_size]` FP32).
pub const EncodedImageMetalResult = struct {
    embeddings_buf: Buffer,
    grid_t: usize,
    grid_h_merged: usize,
    grid_w_merged: usize,
    num_tokens: usize,
    out_hidden_size: usize,
    encode_gpu_ns: u64 = 0,

    pub fn deinit(self: *EncodedImageMetalResult) void {
        self.embeddings_buf.deinit();
    }
};

// ============================================================================
// Exact FP64/FP32 CPU Reference Oracle (`Qwen3_5VisionModel`)
// ============================================================================

pub fn decodePatchRowCol(tok: usize, grid_w: usize, merge_size: usize) struct { r: usize, c: usize } {
    const s2 = merge_size * merge_size;
    const w_m = grid_w / merge_size;
    const blk = tok / s2;
    const sub = tok % s2;
    const br = blk / w_m;
    const bc = blk % w_m;
    const mr = sub / merge_size;
    const mc = sub % merge_size;
    return .{
        .r = br * merge_size + mr,
        .c = bc * merge_size + mc,
    };
}

/// Exact `fast_pos_embed_interpolate` (`align_corners=true`) in 2x2 spatial-merge order.
/// Writes `[grid_h * grid_w, D_vis]` into `out`.
pub fn fastPosEmbedInterpolate(
    pos_embed: []const f32,
    meta: VisionMetadata,
    grid_h: usize,
    grid_w: usize,
    out: []f32,
) void {
    const d = meta.hidden_size;
    const side = meta.gridPerSide();
    const num_patches = grid_h * grid_w;
    std.debug.assert(pos_embed.len == side * side * d);
    std.debug.assert(out.len == num_patches * d);

    const max_coord: f64 = @floatFromInt(side - 1);
    for (0..num_patches) |tok| {
        const rc = decodePatchRowCol(tok, grid_w, meta.spatial_merge_size);
        const h_idx: f64 = if (grid_h > 1)
            @as(f64, @floatFromInt(rc.r)) * max_coord / @as(f64, @floatFromInt(grid_h - 1))
        else
            0.0;
        const w_idx: f64 = if (grid_w > 1)
            @as(f64, @floatFromInt(rc.c)) * max_coord / @as(f64, @floatFromInt(grid_w - 1))
        else
            0.0;

        const h0: usize = @intFromFloat(@floor(h_idx));
        const w0: usize = @intFromFloat(@floor(w_idx));
        const h1: usize = @min(h0 + 1, side - 1);
        const w1: usize = @min(w0 + 1, side - 1);
        const dh: f64 = h_idx - @as(f64, @floatFromInt(h0));
        const dw: f64 = w_idx - @as(f64, @floatFromInt(w0));

        const w00 = (1.0 - dh) * (1.0 - dw);
        const w01 = (1.0 - dh) * dw;
        const w10 = dh * (1.0 - dw);
        const w11 = dh * dw;

        const r00 = pos_embed[(h0 * side + w0) * d ..][0..d];
        const r01 = pos_embed[(h0 * side + w1) * d ..][0..d];
        const r10 = pos_embed[(h1 * side + w0) * d ..][0..d];
        const r11 = pos_embed[(h1 * side + w1) * d ..][0..d];
        const dst = out[tok * d ..][0..d];

        for (0..d) |i| {
            const val = w00 * @as(f64, r00[i]) +
                w01 * @as(f64, r01[i]) +
                w10 * @as(f64, r10[i]) +
                w11 * @as(f64, r11[i]);
            dst[i] = @floatCast(val);
        }
    }
}

/// Applies exact 2D Vision RoPE in-place on `data[num_patches, n_heads, head_dim]`.
/// `half_hd = head_dim / 2`, `freq_dim = half_hd / 2`:
/// `angles[0..freq_dim) = r * inv_freq[k]`, `angles[freq_dim..half_hd) = c * inv_freq[k]`.
pub fn applyVisionRope2dCpu(
    data: []f32,
    num_patches: usize,
    n_heads: usize,
    head_dim: usize,
    grid_w: usize,
    merge_size: usize,
    rope_theta: f32,
) void {
    const half_hd = head_dim / 2;
    const freq_dim = half_hd / 2;
    const d_vis = n_heads * head_dim;
    const theta: f64 = @floatCast(rope_theta);
    const half_hd_f: f64 = @floatFromInt(half_hd);

    var inv_freq_buf: [128]f64 = undefined;
    std.debug.assert(freq_dim <= inv_freq_buf.len);
    for (0..freq_dim) |k| {
        const exp_val = @as(f64, @floatFromInt(2 * k)) / half_hd_f;
        inv_freq_buf[k] = 1.0 / std.math.pow(f64, theta, exp_val);
    }

    for (0..num_patches) |tok| {
        const rc = decodePatchRowCol(tok, grid_w, merge_size);
        const r_f: f64 = @floatFromInt(rc.r);
        const c_f: f64 = @floatFromInt(rc.c);

        for (0..n_heads) |h| {
            const base = tok * d_vis + h * head_dim;
            for (0..half_hd) |pair| {
                const angle = if (pair < freq_dim)
                    r_f * inv_freq_buf[pair]
                else
                    c_f * inv_freq_buf[pair - freq_dim];
                const ca = @cos(angle);
                const sa = @sin(angle);
                const x0: f64 = data[base + pair];
                const x1: f64 = data[base + pair + half_hd];
                data[base + pair] = @floatCast(x0 * ca - x1 * sa);
                data[base + pair + half_hd] = @floatCast(x0 * sa + x1 * ca);
            }
        }
    }
}

fn cpuLayerNormRows(
    x: []const f32,
    weight: []const f32,
    bias: []const f32,
    out: []f32,
    rows: usize,
    dim: usize,
    eps: f32,
) void {
    const dim_f: f64 = @floatFromInt(dim);
    const eps_f: f64 = @floatCast(eps);
    for (0..rows) |r| {
        const x_row = x[r * dim ..][0..dim];
        const o_row = out[r * dim ..][0..dim];
        var sum: f64 = 0.0;
        for (x_row) |v| sum += @as(f64, v);
        const mean = sum / dim_f;
        var var_sum: f64 = 0.0;
        for (x_row) |v| {
            const diff = @as(f64, v) - mean;
            var_sum += diff * diff;
        }
        const inv_std = 1.0 / @sqrt(var_sum / dim_f + eps_f);
        for (0..dim) |d| {
            const norm = (@as(f64, x_row[d]) - mean) * inv_std;
            o_row[d] = @floatCast(norm * @as(f64, weight[d]) + @as(f64, bias[d]));
        }
    }
}

fn cpuLinear(
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    for (0..m) |mi| {
        const x_row = x[mi * k ..][0..k];
        const o_row = out[mi * n ..][0..n];
        for (0..n) |ni| {
            const w_row = w[ni * k ..][0..k];
            var acc: f64 = if (bias) |b| @as(f64, b[ni]) else 0.0;
            for (0..k) |ki| {
                acc += @as(f64, x_row[ki]) * @as(f64, w_row[ki]);
            }
            o_row[ni] = @floatCast(acc);
        }
    }
}

fn cpuGeluTanhInPlace(data: []f32) void {
    for (data) |*v| {
        const x: f64 = v.*;
        const inner = SQRT_2_OVER_PI_F64 * (x + GELU_TANH_COEFF_F64 * x * x * x);
        v.* = @floatCast(0.5 * x * (1.0 + std.math.tanh(inner)));
    }
}

fn cpuGeluExactInPlace(data: []f32) void {
    for (data) |*v| {
        const x: f64 = v.*;
        v.* = @floatCast(0.5 * x * (1.0 + erf(x * INV_SQRT2_F64)));
    }
}

/// Runs the exact FP64-accumulated CPU reference oracle for `Qwen3_5VisionModel` on preprocessed patches.
pub fn encodePatchesCpu(
    allocator: std.mem.Allocator,
    weights: *const Qwen38VisionHostWeights,
    pre: *const PreprocessedImage,
) VisionError!EncodedImageResult {
    const meta = weights.config;
    try meta.validate();

    const n = pre.num_patches;
    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const n_heads = meta.num_heads;
    const hd = meta.headDim();
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const num_tokens = pre.num_tokens;

    if (pre.patch_dim != meta.patchInputDim() or pre.patches.len != n * pre.patch_dim) {
        return error.InvalidImageDimensions;
    }

    const hidden = try allocator.alloc(f32, n * d);
    defer allocator.free(hidden);
    const pos_interp = try allocator.alloc(f32, n * d);
    defer allocator.free(pos_interp);
    const normed = try allocator.alloc(f32, n * d);
    defer allocator.free(normed);
    const qkv = try allocator.alloc(f32, n * 3 * d);
    defer allocator.free(qkv);
    const q = try allocator.alloc(f32, n * d);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, n * d);
    defer allocator.free(k);
    const v = try allocator.alloc(f32, n * d);
    defer allocator.free(v);
    const attn_out = try allocator.alloc(f32, n * d);
    defer allocator.free(attn_out);
    const proj_out = try allocator.alloc(f32, n * d);
    defer allocator.free(proj_out);
    const mlp_mid = try allocator.alloc(f32, n * ff);
    defer allocator.free(mlp_mid);
    const scores = try allocator.alloc(f64, n);
    defer allocator.free(scores);

    // 1. Patch embedding linear projection + bilinear 2D pos_embed add
    cpuLinear(pre.patches, weights.patch_embed_weight, weights.patch_embed_bias, hidden, n, d, pre.patch_dim);
    fastPosEmbedInterpolate(weights.pos_embed, meta, pre.grid_h, pre.grid_w, pos_interp);
    for (0..n * d) |i| {
        hidden[i] += pos_interp[i];
    }

    const attn_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    // 2. Depth ViT blocks
    for (weights.blocks) |*blk| {
        cpuLayerNormRows(hidden, blk.norm1_weight, blk.norm1_bias, normed, n, d, QWEN38_VIT_LAYER_NORM_EPS);
        cpuLinear(normed, blk.qkv_weight, blk.qkv_bias, qkv, n, 3 * d, d);

        // Unpack [N, 3, H, hd] -> Q, K, V [N, H, hd]
        for (0..n) |tok| {
            const src_base = tok * 3 * d;
            const dst_base = tok * d;
            @memcpy(q[dst_base .. dst_base + d], qkv[src_base .. src_base + d]);
            @memcpy(k[dst_base .. dst_base + d], qkv[src_base + d .. src_base + 2 * d]);
            @memcpy(v[dst_base .. dst_base + d], qkv[src_base + 2 * d .. src_base + 3 * d]);
        }

        // 2D Vision RoPE on Q and K
        applyVisionRope2dCpu(q, n, n_heads, hd, pre.grid_w, meta.spatial_merge_size, QWEN38_VIT_ROPE_THETA);
        applyVisionRope2dCpu(k, n, n_heads, hd, pre.grid_w, meta.spatial_merge_size, QWEN38_VIT_ROPE_THETA);

        // Exact bidirectional multi-head SDPA
        for (0..n_heads) |h| {
            const h_off = h * hd;
            for (0..n) |qi| {
                const q_vec = q[qi * d + h_off ..][0..hd];
                var max_s: f64 = -std.math.inf(f64);
                for (0..n) |ki| {
                    const k_vec = k[ki * d + h_off ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |di| dot += @as(f64, q_vec[di]) * @as(f64, k_vec[di]);
                    const s = dot * attn_scale;
                    scores[ki] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_exp: f64 = 0.0;
                for (0..n) |ki| {
                    const w_i = @exp(scores[ki] - max_s);
                    scores[ki] = w_i;
                    sum_exp += w_i;
                }
                const inv_sum = 1.0 / sum_exp;
                const o_vec = attn_out[qi * d + h_off ..][0..hd];
                for (0..hd) |di| {
                    var acc: f64 = 0.0;
                    for (0..n) |ki| {
                        acc += scores[ki] * @as(f64, v[ki * d + h_off + di]);
                    }
                    o_vec[di] = @floatCast(acc * inv_sum);
                }
            }
        }

        // Output projection + residual
        cpuLinear(attn_out, blk.proj_weight, blk.proj_bias, proj_out, n, d, d);
        for (0..n * d) |i| hidden[i] += proj_out[i];

        // MLP: LayerNorm -> linear_fc1 -> gelu_pytorch_tanh -> linear_fc2 -> residual
        cpuLayerNormRows(hidden, blk.norm2_weight, blk.norm2_bias, normed, n, d, QWEN38_VIT_LAYER_NORM_EPS);
        cpuLinear(normed, blk.fc1_weight, blk.fc1_bias, mlp_mid, n, ff, d);
        cpuGeluTanhInPlace(mlp_mid);
        cpuLinear(mlp_mid, blk.fc2_weight, blk.fc2_bias, proj_out, n, d, ff);
        for (0..n * d) |i| hidden[i] += proj_out[i];
    }

    // 3. Patch Merger: pre-shuffle LayerNorm([N, D_vis]) -> zero-copy view [N/4, 4*D_vis]
    //    -> linear_fc1 -> exact nn.GELU() -> linear_fc2 -> [N/4, out_hidden_size]
    cpuLayerNormRows(hidden, weights.merger_norm_weight, weights.merger_norm_bias, normed, n, d, QWEN38_VIT_LAYER_NORM_EPS);

    const merger_mid = try allocator.alloc(f32, num_tokens * merged_d);
    defer allocator.free(merger_mid);
    cpuLinear(normed, weights.merger_fc1_weight, weights.merger_fc1_bias, merger_mid, num_tokens, merged_d, merged_d);
    cpuGeluExactInPlace(merger_mid);

    const embeddings = try allocator.alloc(f32, num_tokens * out_d);
    errdefer allocator.free(embeddings);
    cpuLinear(merger_mid, weights.merger_fc2_weight, weights.merger_fc2_bias, embeddings, num_tokens, out_d, merged_d);

    return .{
        .allocator = allocator,
        .embeddings = embeddings,
        .grid_t = pre.grid_t,
        .grid_h_merged = pre.grid_h_merged,
        .grid_w_merged = pre.grid_w_merged,
        .num_tokens = num_tokens,
        .out_hidden_size = out_d,
    };
}

/// Convenience CPU encoder starting directly from an RGBA8 image view.
pub fn encodeImageCpu(
    allocator: std.mem.Allocator,
    weights: *const Qwen38VisionHostWeights,
    src: RgbaImageView,
    opts: SmartResizeOptions,
) VisionError!EncodedImageResult {
    var pre = try preprocessImageForQwen38(allocator, src, weights.config, opts);
    defer pre.deinit();
    return encodePatchesCpu(allocator, weights, &pre);
}

// ============================================================================
// Metal 4 GPU Kernels, Weights, & Zero-Round-Trip ViT Encoder
// ============================================================================

pub const Qwen38PosEmbedParams = extern struct {
    num_patches: u32,
    d_vis: u32,
    grid_h: u32,
    grid_w: u32,
    grid_per_side: u32,
    merge_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Qwen38VitRope2dParams = extern struct {
    num_patches: u32,
    n_heads: u32,
    head_dim: u32,
    grid_w: u32,
    merge_size: u32,
    rope_theta: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Qwen38VitLinearParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
};

pub const Qwen38VitRgbaExtractParams = extern struct {
    img_w: u32,
    grid_h: u32,
    grid_w: u32,
    patch_size: u32,
    temporal_patch_size: u32,
    merge_size: u32,
    num_patches: u32,
    patch_dim: u32,
    mean_r: f32,
    mean_g: f32,
    mean_b: f32,
    inv_std_r: f32,
    inv_std_g: f32,
    inv_std_b: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const VIT_NAX_FLAG_BIAS: u32 = 1;
pub const VIT_NAX_FLAG_GELU_TANH: u32 = 2;
pub const VIT_NAX_FLAG_GELU_EXACT: u32 = 4;
pub const VIT_NAX_FLAG_ADD_RESIDUAL: u32 = 8;

comptime {
    std.debug.assert(@sizeOf(Qwen38PosEmbedParams) == 32);
    std.debug.assert(@sizeOf(Qwen38VitRope2dParams) == 32);
    std.debug.assert(@sizeOf(Qwen38VitLinearParams) == 16);
    std.debug.assert(@sizeOf(Qwen38VitRgbaExtractParams) == 64);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

/// Cached Metal 4 compute pipelines for `Qwen3_5VisionModel`, reusing existing
/// `vit_layernorm_f32`, `gelu_tanh_f32`, and `vit_bidirectional_sdpa_f32` from `kernels/vision_ops.metal`.
pub const Qwen38VisionKernelLib = struct {
    library: Library,
    has_nax: bool,
    vit_layernorm_f32: Pipeline,
    gelu_tanh_f32: Pipeline,
    vit_bidirectional_sdpa_f32: Pipeline,
    qwen38_vit_add_pos_embed_f32: Pipeline,
    qwen38_vit_rope_2d_f32: Pipeline,
    qwen38_vit_split_qkv_rope_2d_f32: Pipeline,
    qwen38_vit_gelu_exact_f32: Pipeline,
    qwen38_vit_linear_f16_f32: Pipeline,
    qwen38_vit_layernorm_to_f16: Pipeline,
    qwen38_vit_cast_f32_to_f16: Pipeline,
    qwen38_vit_extract_patches_rgba8_f16: Pipeline,
    qwen38_vit_extract_patches_rgba8_f32: Pipeline,
    qwen38_vit_linear_nax_f16_f32: ?Pipeline,
    qwen38_vit_linear_nax_f16_f16out: ?Pipeline,
    scratch: *VisionScratchPool,

    pub fn init(device: *Device) MetalError!Qwen38VisionKernelLib {
        return initFromData(device, metal.vision_ops_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!Qwen38VisionKernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var vit_ln = try library.createPipeline("vit_layernorm_f32");
        errdefer vit_ln.deinit();
        var gelu_tanh = try library.createPipeline("gelu_tanh_f32");
        errdefer gelu_tanh.deinit();
        var bi_sdpa = try library.createPipeline("vit_bidirectional_sdpa_f32");
        errdefer bi_sdpa.deinit();
        var add_pos = try library.createPipeline("qwen38_vit_add_pos_embed_f32");
        errdefer add_pos.deinit();
        var rope_2d = try library.createPipeline("qwen38_vit_rope_2d_f32");
        errdefer rope_2d.deinit();
        var split_qkv_rope = try library.createPipeline("qwen38_vit_split_qkv_rope_2d_f32");
        errdefer split_qkv_rope.deinit();
        var gelu_exact = try library.createPipeline("qwen38_vit_gelu_exact_f32");
        errdefer gelu_exact.deinit();
        var linear_f16 = try library.createPipeline("qwen38_vit_linear_f16_f32");
        errdefer linear_f16.deinit();
        var ln_f16 = try library.createPipeline("qwen38_vit_layernorm_to_f16");
        errdefer ln_f16.deinit();
        var cast_f16 = try library.createPipeline("qwen38_vit_cast_f32_to_f16");
        errdefer cast_f16.deinit();
        var ext_rgba_f16 = try library.createPipeline("qwen38_vit_extract_patches_rgba8_f16");
        errdefer ext_rgba_f16.deinit();
        var ext_rgba_f32 = try library.createPipeline("qwen38_vit_extract_patches_rgba8_f32");
        errdefer ext_rgba_f32.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var linear_nax_f32: ?Pipeline = if (hw_nax) library.createPipeline("qwen38_vit_linear_nax_f16_f32") catch null else null;
        errdefer if (linear_nax_f32) |*p| p.deinit();
        var linear_nax_f16out: ?Pipeline = if (hw_nax) library.createPipeline("qwen38_vit_linear_nax_f16_f16out") catch null else null;
        errdefer if (linear_nax_f16out) |*p| p.deinit();
        const has_nax = hw_nax and linear_nax_f32 != null and linear_nax_f16out != null;

        const scratch = std.heap.c_allocator.create(VisionScratchPool) catch return error.BufferAllocationFailed;
        scratch.* = .{};

        return .{
            .library = library,
            .has_nax = has_nax,
            .vit_layernorm_f32 = vit_ln,
            .gelu_tanh_f32 = gelu_tanh,
            .vit_bidirectional_sdpa_f32 = bi_sdpa,
            .qwen38_vit_add_pos_embed_f32 = add_pos,
            .qwen38_vit_rope_2d_f32 = rope_2d,
            .qwen38_vit_split_qkv_rope_2d_f32 = split_qkv_rope,
            .qwen38_vit_gelu_exact_f32 = gelu_exact,
            .qwen38_vit_linear_f16_f32 = linear_f16,
            .qwen38_vit_layernorm_to_f16 = ln_f16,
            .qwen38_vit_cast_f32_to_f16 = cast_f16,
            .qwen38_vit_extract_patches_rgba8_f16 = ext_rgba_f16,
            .qwen38_vit_extract_patches_rgba8_f32 = ext_rgba_f32,
            .qwen38_vit_linear_nax_f16_f32 = linear_nax_f32,
            .qwen38_vit_linear_nax_f16_f16out = linear_nax_f16out,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *Qwen38VisionKernelLib) void {
        self.scratch.deinit();
        std.heap.c_allocator.destroy(self.scratch);
        if (self.qwen38_vit_linear_nax_f16_f16out) |*p| p.deinit();
        if (self.qwen38_vit_linear_nax_f16_f32) |*p| p.deinit();
        self.qwen38_vit_extract_patches_rgba8_f32.deinit();
        self.qwen38_vit_extract_patches_rgba8_f16.deinit();
        self.qwen38_vit_cast_f32_to_f16.deinit();
        self.qwen38_vit_layernorm_to_f16.deinit();
        self.qwen38_vit_linear_f16_f32.deinit();
        self.qwen38_vit_gelu_exact_f32.deinit();
        self.qwen38_vit_split_qkv_rope_2d_f32.deinit();
        self.qwen38_vit_rope_2d_f32.deinit();
        self.qwen38_vit_add_pos_embed_f32.deinit();
        self.vit_bidirectional_sdpa_f32.deinit();
        self.gelu_tanh_f32.deinit();
        self.vit_layernorm_f32.deinit();
        self.library.deinit();
    }

    pub fn encodeLayerNorm(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        bias: BufferSlice,
        out: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        const params = metal.vision_kernels.VitLayerNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.vit_layernorm_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.vit_layernorm_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));
        try enc.dispatchThreadgroups(
            &self.vit_layernorm_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), bias.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(metal.vision_kernels.VitLayerNormParams, &params, 4)},
        );
    }

    pub fn encodeGeluTanh(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        input: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = metal.vision_kernels.VitElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(
            @as(u64, @intCast(count)),
            @min(@as(u64, 256), self.gelu_tanh_f32.max_total_threads_per_threadgroup),
        );
        try enc.dispatchThreads(
            &self.gelu_tanh_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ input.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(metal.vision_kernels.VitElementwiseParams, &params, 2)},
        );
    }

    pub fn encodeGeluExact(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        input: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = metal.vision_kernels.VitElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(
            @as(u64, @intCast(count)),
            @min(@as(u64, 256), self.qwen38_vit_gelu_exact_f32.max_total_threads_per_threadgroup),
        );
        try enc.dispatchThreads(
            &self.qwen38_vit_gelu_exact_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ input.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(metal.vision_kernels.VitElementwiseParams, &params, 2)},
        );
    }

    pub fn encodeAddPosEmbed(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        hidden: BufferSlice,
        pos_embed: BufferSlice,
        num_patches: usize,
        d_vis: usize,
        grid_h: usize,
        grid_w: usize,
        grid_per_side: usize,
        merge_size: usize,
    ) MetalError!void {
        if (num_patches == 0 or d_vis == 0) return;
        const params = Qwen38PosEmbedParams{
            .num_patches = try checkedU32(num_patches),
            .d_vis = try checkedU32(d_vis),
            .grid_h = try checkedU32(grid_h),
            .grid_w = try checkedU32(grid_w),
            .grid_per_side = try checkedU32(grid_per_side),
            .merge_size = try checkedU32(merge_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d_vis)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(num_patches)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.qwen38_vit_add_pos_embed_f32,
            .{ @intCast(d_vis), @intCast(num_patches), 1 },
            .{ tg_x, tg_y, 1 },
            &.{ hidden.binding(0), pos_embed.binding(1) },
            &.{BytesBinding.fromValue(Qwen38PosEmbedParams, &params, 2)},
        );
    }

    pub fn encodeRope2dInPlace(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_patches: usize,
        n_heads: usize,
        head_dim: usize,
        grid_w: usize,
        merge_size: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (num_patches == 0) return;
        if (n_heads == 0 or head_dim < 4 or (head_dim % 4) != 0) return error.InvalidThreadgroupSize;
        const params = Qwen38VitRope2dParams{
            .num_patches = try checkedU32(num_patches),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .grid_w = try checkedU32(grid_w),
            .merge_size = try checkedU32(merge_size),
            .rope_theta = rope_theta,
        };
        const half_hd: u64 = @intCast(head_dim / 2);
        const tg_x: u64 = @min(half_hd, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.qwen38_vit_rope_2d_f32,
            .{ half_hd, @intCast(n_heads), @intCast(num_patches) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(Qwen38VitRope2dParams, &params, 1)},
        );
    }

    pub fn encodeSplitQkvRope2d(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        qkv: BufferSlice,
        q_out: BufferSlice,
        k_out: BufferSlice,
        v_out: BufferSlice,
        num_patches: usize,
        n_heads: usize,
        head_dim: usize,
        grid_w: usize,
        merge_size: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (num_patches == 0) return;
        if (n_heads == 0 or head_dim < 4 or (head_dim % 4) != 0) return error.InvalidThreadgroupSize;
        const params = Qwen38VitRope2dParams{
            .num_patches = try checkedU32(num_patches),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .grid_w = try checkedU32(grid_w),
            .merge_size = try checkedU32(merge_size),
            .rope_theta = rope_theta,
        };
        const half_hd: u64 = @intCast(head_dim / 2);
        const tg_x: u64 = @min(half_hd, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.qwen38_vit_split_qkv_rope_2d_f32,
            .{ half_hd, @intCast(n_heads), @intCast(num_patches) },
            .{ tg_x, tg_y, 1 },
            &.{ qkv.binding(0), q_out.binding(1), k_out.binding(2), v_out.binding(3) },
            &.{BytesBinding.fromValue(Qwen38VitRope2dParams, &params, 4)},
        );
    }

    pub fn encodeBidirectionalSdpa(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        v: BufferSlice,
        out: BufferSlice,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (n_tokens == 0 or n_heads == 0 or head_dim == 0) return error.InvalidThreadgroupSize;
        const params = metal.vision_kernels.VitBiSdpaParams{
            .num_tiles = 1,
            .n_tokens = try checkedU32(n_tokens),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const simd_w: u64 = @max(@as(u64, 1), self.vit_bidirectional_sdpa_f32.thread_execution_width);
        const q_tile: u64 = if (head_dim <= 80) 32 else if (head_dim <= 256) 8 else 1;
        const grid_y = divCeilU64(@intCast(n_tokens), q_tile);
        try enc.dispatchThreadgroups(
            &self.vit_bidirectional_sdpa_f32,
            .{ @intCast(n_heads), grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ q.binding(0), k.binding(1), v.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(metal.vision_kernels.VitBiSdpaParams, &params, 4)},
        );
    }

    pub fn encodeLinearF16(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_f16: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (self.qwen38_vit_linear_f16_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;
        const params = Qwen38VitLinearParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .has_bias = if (bias != null) 1 else 0,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(n), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 32);
        const bias_slice = bias orelse x;
        try enc.dispatchThreadgroups(
            &self.qwen38_vit_linear_f16_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w_f16.binding(1), bias_slice.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(Qwen38VitLinearParams, &params, 4)},
        );
    }

    pub fn encodeLayerNormToF16(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        bias: BufferSlice,
        out_f16: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        const params = metal.vision_kernels.VitLayerNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.qwen38_vit_layernorm_to_f16.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.qwen38_vit_layernorm_to_f16.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));
        try enc.dispatchThreadgroups(
            &self.qwen38_vit_layernorm_to_f16,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), bias.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(metal.vision_kernels.VitLayerNormParams, &params, 4)},
        );
    }

    pub fn encodeCastF32ToF16(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst_f16: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = metal.vision_kernels.VitElementwiseParams{ .count = try checkedU32(count) };
        const n_vec4: u64 = divCeilU64(@intCast(count), 4);
        const tg_x: u64 = @min(n_vec4, @as(u64, 256));
        try enc.dispatchThreads(
            &self.qwen38_vit_cast_f32_to_f16,
            .{ n_vec4, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ src.binding(0), dst_f16.binding(1) },
            &.{BytesBinding.fromValue(metal.vision_kernels.VitElementwiseParams, &params, 2)},
        );
    }

    pub fn encodeExtractPatchesRgba8(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        rgba_buf: BufferSlice,
        dst_patches: BufferSlice,
        img_w: usize,
        grid_h: usize,
        grid_w: usize,
        meta: VisionMetadata,
        mean: [3]f32,
        std_dev: [3]f32,
        out_f16: bool,
    ) MetalError!void {
        const num_patches = grid_h * grid_w;
        const p2 = meta.patch_size * meta.patch_size;
        if (num_patches == 0 or p2 == 0) return;
        const params = Qwen38VitRgbaExtractParams{
            .img_w = try checkedU32(img_w),
            .grid_h = try checkedU32(grid_h),
            .grid_w = try checkedU32(grid_w),
            .patch_size = try checkedU32(meta.patch_size),
            .temporal_patch_size = try checkedU32(meta.temporal_patch_size),
            .merge_size = try checkedU32(meta.spatial_merge_size),
            .num_patches = try checkedU32(num_patches),
            .patch_dim = try checkedU32(meta.patchInputDim()),
            .mean_r = mean[0],
            .mean_g = mean[1],
            .mean_b = mean[2],
            .inv_std_r = 1.0 / std_dev[0],
            .inv_std_g = 1.0 / std_dev[1],
            .inv_std_b = 1.0 / std_dev[2],
        };
        const pipe = if (out_f16) &self.qwen38_vit_extract_patches_rgba8_f16 else &self.qwen38_vit_extract_patches_rgba8_f32;
        const tg_x: u64 = @min(@as(u64, @intCast(p2)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(num_patches)), @as(u64, 4));
        try enc.dispatchThreads(
            pipe,
            .{ @intCast(p2), @intCast(num_patches), 1 },
            .{ tg_x, tg_y, 1 },
            &.{ rgba_buf.binding(0), dst_patches.binding(1) },
            &.{BytesBinding.fromValue(Qwen38VitRgbaExtractParams, &params, 2)},
        );
    }

    pub fn encodeLinearNaxF16(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_f16: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        epilogue_flags: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.qwen38_vit_linear_nax_f16_f32 orelse return error.Metal4Unavailable);
        const flags: u32 = (if (bias != null) VIT_NAX_FLAG_BIAS else 0) | epilogue_flags;
        const params = Qwen38VitLinearParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .has_bias = flags,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(n), 64);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x_f16.binding(0), w_f16.binding(1), bias_slice.binding(2), out_f32.binding(3) },
            &.{BytesBinding.fromValue(Qwen38VitLinearParams, &params, 4)},
        );
    }

    pub fn encodeLinearNaxF16ToF16(
        self: *const Qwen38VisionKernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_f16: BufferSlice,
        bias: ?BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        epilogue_flags: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.qwen38_vit_linear_nax_f16_f16out orelse return error.Metal4Unavailable);
        const flags: u32 = (if (bias != null) VIT_NAX_FLAG_BIAS else 0) | (epilogue_flags & ~VIT_NAX_FLAG_ADD_RESIDUAL);
        const params = Qwen38VitLinearParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .has_bias = flags,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(n), 64);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);
        const bias_slice = bias orelse x_f16;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x_f16.binding(0), w_f16.binding(1), bias_slice.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(Qwen38VitLinearParams, &params, 4)},
        );
    }
};

pub const Qwen38VisionWeightPrecision = enum {
    f32,
    f16,
};

const SLICE_ALIGN: u64 = 16;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn checkedBytes(elems: usize, elem_size: usize) VisionError!u64 {
    const b = std.math.mul(usize, elems, elem_size) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

const PackPlanner = struct {
    cursor: u64 = 0,
    tensor_bytes: u64 = 0,

    fn reserveF32(self: *PackPlanner, elems: usize) VisionError!u64 {
        const bytes = try checkedBytes(elems, @sizeOf(f32));
        const aligned = alignUp(self.cursor, SLICE_ALIGN);
        self.cursor = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.tensor_bytes += bytes;
        return aligned;
    }

    fn reserveMatrix(self: *PackPlanner, elems: usize, precision: Qwen38VisionWeightPrecision) VisionError!u64 {
        const bytes = switch (precision) {
            .f32 => try checkedBytes(elems, @sizeOf(f32)),
            .f16 => try checkedBytes(elems, @sizeOf(f16)),
        };
        const aligned = alignUp(self.cursor, SLICE_ALIGN);
        self.cursor = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.tensor_bytes += bytes;
        return aligned;
    }

    fn totalBytes(self: PackPlanner) usize {
        return @intCast(@max(alignUp(self.cursor, SLICE_ALIGN), SLICE_ALIGN));
    }
};

fn writeF32Slice(dst_bytes: []u8, offset: u64, src: []const f32) void {
    const src_b = std.mem.sliceAsBytes(src);
    const off: usize = @intCast(offset);
    @memcpy(dst_bytes[off .. off + src_b.len], src_b);
}

fn writeMatrixSlice(dst_bytes: []u8, offset: u64, src: []const f32, precision: Qwen38VisionWeightPrecision) void {
    switch (precision) {
        .f32 => writeF32Slice(dst_bytes, offset, src),
        .f16 => {
            const off: usize = @intCast(offset);
            const byte_len = src.len * @sizeOf(f16);
            const dst_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, dst_bytes[off .. off + byte_len]));
            for (src, 0..) |v, i| {
                dst_f16[i] = @floatCast(v);
            }
        },
    }
}

pub const VisionBlockOffsets = struct {
    norm1_weight: u64,
    norm1_bias: u64,
    qkv_weight: u64,
    qkv_bias: u64,
    proj_weight: u64,
    proj_bias: u64,
    norm2_weight: u64,
    norm2_bias: u64,
    fc1_weight: u64,
    fc1_bias: u64,
    fc2_weight: u64,
    fc2_bias: u64,
};

/// Persistent grow-only GPU scratch buffer pool for `Qwen38VisionMetalWeights`.
/// Collapses 10 per-image Metal alloc/free calls into 2 reusable buffers (1 shared upload +
/// 1 contiguous private scratch arena), freed cleanly on `release()` and `deinit()`.
pub const VisionScratchPool = struct {
    lock_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    device_ptr: usize = 0,
    upload_buf: ?Buffer = null,
    upload_cap: usize = 0,
    priv_buf: ?Buffer = null,
    priv_cap: usize = 0,

    fn lock(self: *VisionScratchPool) void {
        while (self.lock_flag.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *VisionScratchPool) void {
        self.lock_flag.store(false, .release);
    }

    pub fn releaseBuffers(self: *VisionScratchPool) u64 {
        self.lock();
        defer self.unlock();
        var released: u64 = 0;
        if (self.priv_buf) |*b| {
            released += b.allocated_bytes;
            b.deinit();
            self.priv_buf = null;
            self.priv_cap = 0;
        }
        if (self.upload_buf) |*b| {
            released += b.allocated_bytes;
            b.deinit();
            self.upload_buf = null;
            self.upload_cap = 0;
        }
        self.device_ptr = 0;
        return released;
    }

    pub fn deinit(self: *VisionScratchPool) void {
        _ = self.releaseBuffers();
    }

    fn ensureCapacityLocked(self: *VisionScratchPool, device: *Device, upload_bytes: usize, priv_bytes: usize) MetalError!void {
        const dev_addr = @intFromPtr(device);
        if (self.device_ptr != 0 and self.device_ptr != dev_addr) {
            if (self.priv_buf) |*b| b.deinit();
            if (self.upload_buf) |*b| b.deinit();
            self.priv_buf = null;
            self.upload_buf = null;
            self.priv_cap = 0;
            self.upload_cap = 0;
        }
        self.device_ptr = dev_addr;
        const need_up = @max(upload_bytes, @as(usize, 256));
        if (self.upload_buf == null or self.upload_cap < need_up) {
            const new_buf = try device.allocShared(need_up);
            if (self.upload_buf) |*old| old.deinit();
            self.upload_buf = new_buf;
            self.upload_cap = need_up;
        }
        const need_priv = @max(priv_bytes, @as(usize, 256));
        if (self.priv_buf == null or self.priv_cap < need_priv) {
            const new_buf = try device.allocPrivate(need_priv);
            if (self.priv_buf) |*old| old.deinit();
            self.priv_buf = new_buf;
            self.priv_cap = need_priv;
        }
    }
};

/// Single-buffer Metal-resident weights for `Qwen3_5VisionModel` (`.f32` or `.f16` matrices).
pub const Qwen38VisionMetalWeights = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: VisionMetadata,
    precision: Qwen38VisionWeightPrecision,
    storage_mode: StorageMode,

    buf: ?Buffer,
    tensor_bytes: u64,
    scratch: ?*VisionScratchPool = null,

    patch_embed_weight_off: u64,
    patch_embed_bias_off: u64,
    pos_embed_off: u64,
    block_offsets: []VisionBlockOffsets,
    merger_norm_weight_off: u64,
    merger_norm_bias_off: u64,
    merger_fc1_weight_off: u64,
    merger_fc1_bias_off: u64,
    merger_fc2_weight_off: u64,
    merger_fc2_bias_off: u64,

    /// Allocates a single shared GPU buffer and computes exact tensor byte offsets so callers
    /// (e.g. `Qwen4MetalWeights.loadFromRfrt`) can stream tensors straight into GPU memory in parallel.
    pub fn allocEmptyShared(
        allocator: std.mem.Allocator,
        device: *Device,
        meta: VisionMetadata,
        precision: Qwen38VisionWeightPrecision,
    ) VisionError!Qwen38VisionMetalWeights {
        try meta.validate();

        const d = meta.hidden_size;
        const ff = meta.intermediate_size;
        const merged_d = meta.mergedHiddenSize();
        const out_d = meta.out_hidden_size;
        const patch_in = meta.patchInputDim();

        var planner = PackPlanner{};
        const patch_w_off = try planner.reserveMatrix(d * patch_in, precision);
        const patch_b_off = try planner.reserveF32(d);
        const pos_off = try planner.reserveF32(meta.num_position_embeddings * d);

        const block_offsets = try allocator.alloc(VisionBlockOffsets, meta.depth);
        errdefer allocator.free(block_offsets);

        for (0..meta.depth) |bi| {
            block_offsets[bi] = .{
                .norm1_weight = try planner.reserveF32(d),
                .norm1_bias = try planner.reserveF32(d),
                .qkv_weight = try planner.reserveMatrix(3 * d * d, precision),
                .qkv_bias = try planner.reserveF32(3 * d),
                .proj_weight = try planner.reserveMatrix(d * d, precision),
                .proj_bias = try planner.reserveF32(d),
                .norm2_weight = try planner.reserveF32(d),
                .norm2_bias = try planner.reserveF32(d),
                .fc1_weight = try planner.reserveMatrix(ff * d, precision),
                .fc1_bias = try planner.reserveF32(ff),
                .fc2_weight = try planner.reserveMatrix(d * ff, precision),
                .fc2_bias = try planner.reserveF32(d),
            };
        }

        const mn_w_off = try planner.reserveF32(d);
        const mn_b_off = try planner.reserveF32(d);
        const mfc1_w_off = try planner.reserveMatrix(merged_d * merged_d, precision);
        const mfc1_b_off = try planner.reserveF32(merged_d);
        const mfc2_w_off = try planner.reserveMatrix(out_d * merged_d, precision);
        const mfc2_b_off = try planner.reserveF32(out_d);

        const total_bytes = planner.totalBytes();
        var buf = try device.allocShared(total_bytes);
        errdefer buf.deinit();
        const dst_bytes = try buf.asBytesMut();
        @memset(dst_bytes, 0);

        const scratch = try allocator.create(VisionScratchPool);
        scratch.* = .{};

        return .{
            .allocator = allocator,
            .device = device,
            .config = meta,
            .precision = precision,
            .storage_mode = .shared,
            .buf = buf,
            .tensor_bytes = planner.tensor_bytes,
            .scratch = scratch,
            .patch_embed_weight_off = patch_w_off,
            .patch_embed_bias_off = patch_b_off,
            .pos_embed_off = pos_off,
            .block_offsets = block_offsets,
            .merger_norm_weight_off = mn_w_off,
            .merger_norm_bias_off = mn_b_off,
            .merger_fc1_weight_off = mfc1_w_off,
            .merger_fc1_bias_off = mfc1_b_off,
            .merger_fc2_weight_off = mfc2_w_off,
            .merger_fc2_bias_off = mfc2_b_off,
        };
    }

    pub fn uploadFromHost(
        allocator: std.mem.Allocator,
        device: *Device,
        host: *const Qwen38VisionHostWeights,
        precision: Qwen38VisionWeightPrecision,
        storage_mode: StorageMode,
    ) VisionError!Qwen38VisionMetalWeights {
        const meta = host.config;
        try meta.validate();

        const d = meta.hidden_size;
        const ff = meta.intermediate_size;
        const merged_d = meta.mergedHiddenSize();
        const out_d = meta.out_hidden_size;
        const patch_in = meta.patchInputDim();

        var planner = PackPlanner{};
        const patch_w_off = try planner.reserveMatrix(d * patch_in, precision);
        const patch_b_off = try planner.reserveF32(d);
        const pos_off = try planner.reserveF32(meta.num_position_embeddings * d);

        const block_offsets = try allocator.alloc(VisionBlockOffsets, meta.depth);
        errdefer allocator.free(block_offsets);

        for (0..meta.depth) |bi| {
            block_offsets[bi] = .{
                .norm1_weight = try planner.reserveF32(d),
                .norm1_bias = try planner.reserveF32(d),
                .qkv_weight = try planner.reserveMatrix(3 * d * d, precision),
                .qkv_bias = try planner.reserveF32(3 * d),
                .proj_weight = try planner.reserveMatrix(d * d, precision),
                .proj_bias = try planner.reserveF32(d),
                .norm2_weight = try planner.reserveF32(d),
                .norm2_bias = try planner.reserveF32(d),
                .fc1_weight = try planner.reserveMatrix(ff * d, precision),
                .fc1_bias = try planner.reserveF32(ff),
                .fc2_weight = try planner.reserveMatrix(d * ff, precision),
                .fc2_bias = try planner.reserveF32(d),
            };
        }

        const mn_w_off = try planner.reserveF32(d);
        const mn_b_off = try planner.reserveF32(d);
        const mfc1_w_off = try planner.reserveMatrix(merged_d * merged_d, precision);
        const mfc1_b_off = try planner.reserveF32(merged_d);
        const mfc2_w_off = try planner.reserveMatrix(out_d * merged_d, precision);
        const mfc2_b_off = try planner.reserveF32(out_d);

        const total_bytes = planner.totalBytes();
        var staging = try device.allocShared(total_bytes);
        errdefer staging.deinit();
        const dst_bytes = try staging.asBytesMut();
        @memset(dst_bytes, 0);

        writeMatrixSlice(dst_bytes, patch_w_off, host.patch_embed_weight, precision);
        writeF32Slice(dst_bytes, patch_b_off, host.patch_embed_bias);
        writeF32Slice(dst_bytes, pos_off, host.pos_embed);

        for (host.blocks, 0..) |*blk, bi| {
            const off = block_offsets[bi];
            writeF32Slice(dst_bytes, off.norm1_weight, blk.norm1_weight);
            writeF32Slice(dst_bytes, off.norm1_bias, blk.norm1_bias);
            writeMatrixSlice(dst_bytes, off.qkv_weight, blk.qkv_weight, precision);
            writeF32Slice(dst_bytes, off.qkv_bias, blk.qkv_bias);
            writeMatrixSlice(dst_bytes, off.proj_weight, blk.proj_weight, precision);
            writeF32Slice(dst_bytes, off.proj_bias, blk.proj_bias);
            writeF32Slice(dst_bytes, off.norm2_weight, blk.norm2_weight);
            writeF32Slice(dst_bytes, off.norm2_bias, blk.norm2_bias);
            writeMatrixSlice(dst_bytes, off.fc1_weight, blk.fc1_weight, precision);
            writeF32Slice(dst_bytes, off.fc1_bias, blk.fc1_bias);
            writeMatrixSlice(dst_bytes, off.fc2_weight, blk.fc2_weight, precision);
            writeF32Slice(dst_bytes, off.fc2_bias, blk.fc2_bias);
        }

        writeF32Slice(dst_bytes, mn_w_off, host.merger_norm_weight);
        writeF32Slice(dst_bytes, mn_b_off, host.merger_norm_bias);
        writeMatrixSlice(dst_bytes, mfc1_w_off, host.merger_fc1_weight, precision);
        writeF32Slice(dst_bytes, mfc1_b_off, host.merger_fc1_bias);
        writeMatrixSlice(dst_bytes, mfc2_w_off, host.merger_fc2_weight, precision);
        writeF32Slice(dst_bytes, mfc2_b_off, host.merger_fc2_bias);

        const final_buf: Buffer = if (storage_mode == .shared)
            staging
        else blk: {
            var priv = try device.allocPrivate(total_bytes);
            errdefer priv.deinit();
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(&staging, 0, &priv, 0, @intCast(total_bytes));
            _ = try cmd.commitAndWait(null, "qwen38_upload_vision_weights");
            staging.deinit();
            break :blk priv;
        };

        const scratch = try allocator.create(VisionScratchPool);
        scratch.* = .{};

        return .{
            .allocator = allocator,
            .device = device,
            .config = meta,
            .precision = precision,
            .storage_mode = storage_mode,
            .buf = final_buf,
            .tensor_bytes = planner.tensor_bytes,
            .scratch = scratch,
            .patch_embed_weight_off = patch_w_off,
            .patch_embed_bias_off = patch_b_off,
            .pos_embed_off = pos_off,
            .block_offsets = block_offsets,
            .merger_norm_weight_off = mn_w_off,
            .merger_norm_bias_off = mn_b_off,
            .merger_fc1_weight_off = mfc1_w_off,
            .merger_fc1_bias_off = mfc1_b_off,
            .merger_fc2_weight_off = mfc2_w_off,
            .merger_fc2_bias_off = mfc2_b_off,
        };
    }

    pub fn deinit(self: *Qwen38VisionMetalWeights) void {
        if (self.scratch) |s| {
            s.deinit();
            self.allocator.destroy(s);
            self.scratch = null;
        }
        if (self.buf) |*b| {
            b.deinit();
            self.buf = null;
        }
        self.allocator.free(self.block_offsets);
        self.block_offsets = &.{};
    }

    pub fn release(self: *Qwen38VisionMetalWeights) u64 {
        var bytes: u64 = if (self.scratch) |s| s.releaseBuffers() else 0;
        if (self.buf) |*b| {
            bytes += b.allocated_bytes;
            b.deinit();
            self.buf = null;
        }
        return bytes;
    }

    pub fn totalWeightBytes(self: *const Qwen38VisionMetalWeights) u64 {
        return self.tensor_bytes;
    }

    fn activeBuffer(self: *const Qwen38VisionMetalWeights) VisionError!*const Buffer {
        return if (self.buf) |*b| b else error.VisionTowerReleased;
    }
};

fn encodeVitLinear(
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    enc: *ComputeEncoder,
    precision: Qwen38VisionWeightPrecision,
    x: BufferSlice,
    w: BufferSlice,
    bias: BufferSlice,
    out: BufferSlice,
    m: usize,
    n: usize,
    k: usize,
) MetalError!void {
    switch (precision) {
        .f32 => try photon_kernels.encodeLinear(enc, x, w, bias, out, m, n, k),
        .f16 => try vis_kernels.encodeLinearF16(enc, x, w, bias, out, m, n, k),
    }
}

const ScratchLayout = struct {
    hidden_off: u64,
    normed_off: u64,
    qkv_off: u64,
    q_off: u64,
    k_off: u64,
    v_off: u64,
    attn_out_off: u64,
    proj_out_off: u64,
    mid_off: u64,
    x_f16_off: u64,
    mid_f16_off: u64,
    gpu_patches_off: u64,
    total_bytes: usize,

    fn compute(n: usize, d: usize, ff: usize, num_tokens: usize, merged_d: usize, patch_in: usize, need_gpu_patches: bool, use_nax_f16: bool) VisionError!ScratchLayout {
        const align256 = struct {
            fn f(v: u64) u64 {
                return (v + 255) & ~@as(u64, 255);
            }
        }.f;
        const hidden_b = try checkedBytes(n * d, @sizeOf(f32));
        const qkv_b = try checkedBytes(n * 3 * d, @sizeOf(f32));
        const mid_elems = @max(n * ff, num_tokens * merged_d);
        const mlp_b = try checkedBytes(mid_elems, @sizeOf(f32));
        const x_f16_b = if (use_nax_f16) try checkedBytes(n * d, @sizeOf(u16)) else 0;
        const mid_f16_b = if (use_nax_f16) try checkedBytes(mid_elems, @sizeOf(u16)) else 0;
        const gpu_patch_b = if (need_gpu_patches)
            try checkedBytes(n * patch_in, if (use_nax_f16) @sizeOf(u16) else @sizeOf(f32))
        else
            0;

        var cur: u64 = 0;
        const hidden_off = cur;
        cur = align256(cur + hidden_b);
        const normed_off = cur;
        cur = align256(cur + hidden_b);
        const qkv_off = cur;
        cur = align256(cur + qkv_b);
        const q_off = cur;
        cur = align256(cur + hidden_b);
        const k_off = cur;
        cur = align256(cur + hidden_b);
        const v_off = cur;
        cur = align256(cur + hidden_b);
        const attn_out_off = cur;
        cur = align256(cur + hidden_b);
        const proj_out_off = cur;
        cur = align256(cur + hidden_b);
        const mid_off = cur;
        cur = align256(cur + mlp_b);
        const x_f16_off = cur;
        cur = align256(cur + x_f16_b);
        const mid_f16_off = cur;
        cur = align256(cur + mid_f16_b);
        const gpu_patches_off = cur;
        cur = align256(cur + gpu_patch_b);

        return .{
            .hidden_off = hidden_off,
            .normed_off = normed_off,
            .qkv_off = qkv_off,
            .q_off = q_off,
            .k_off = k_off,
            .v_off = v_off,
            .attn_out_off = attn_out_off,
            .proj_out_off = proj_out_off,
            .mid_off = mid_off,
            .x_f16_off = x_f16_off,
            .mid_f16_off = mid_f16_off,
            .gpu_patches_off = gpu_patches_off,
            .total_bytes = @intCast(@max(cur, 256)),
        };
    }
};

fn runVitComputeGraph(
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    w_buf: *const Buffer,
    enc: *ComputeEncoder,
    priv_buf: *const Buffer,
    layout: ScratchLayout,
    patches_input: BufferSlice,
    out_buf: *const Buffer,
    grid_h: usize,
    grid_w: usize,
    n: usize,
    num_tokens: usize,
    use_nax_f16: bool,
) MetalError!void {
    const meta = weights.config;
    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const n_heads = meta.num_heads;
    const hd = meta.headDim();
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const patch_in = meta.patchInputDim();

    const hidden_s = BufferSlice.at(priv_buf, layout.hidden_off);
    const normed_s = BufferSlice.at(priv_buf, layout.normed_off);
    const qkv_s = BufferSlice.at(priv_buf, layout.qkv_off);
    const q_s = BufferSlice.at(priv_buf, layout.q_off);
    const k_s = BufferSlice.at(priv_buf, layout.k_off);
    const v_s = BufferSlice.at(priv_buf, layout.v_off);
    const attn_out_s = BufferSlice.at(priv_buf, layout.attn_out_off);
    const proj_out_s = BufferSlice.at(priv_buf, layout.proj_out_off);
    const mid_s = BufferSlice.at(priv_buf, layout.mid_off);
    const x_f16_s = BufferSlice.at(priv_buf, layout.x_f16_off);
    const mid_f16_s = BufferSlice.at(priv_buf, layout.mid_f16_off);
    const out_s = BufferSlice.whole(out_buf);

    // 1. Patch embedding linear + dynamic bilinear 2D pos_embed add
    if (use_nax_f16) {
        try vis_kernels.encodeLinearNaxF16(
            enc,
            patches_input,
            BufferSlice.at(w_buf, weights.patch_embed_weight_off),
            BufferSlice.at(w_buf, weights.patch_embed_bias_off),
            hidden_s,
            n,
            d,
            patch_in,
            0,
        );
    } else {
        try encodeVitLinear(
            photon_kernels,
            vis_kernels,
            enc,
            weights.precision,
            patches_input,
            BufferSlice.at(w_buf, weights.patch_embed_weight_off),
            BufferSlice.at(w_buf, weights.patch_embed_bias_off),
            hidden_s,
            n,
            d,
            patch_in,
        );
    }
    enc.memoryBarrier();

    try vis_kernels.encodeAddPosEmbed(
        enc,
        hidden_s,
        BufferSlice.at(w_buf, weights.pos_embed_off),
        n,
        d,
        grid_h,
        grid_w,
        meta.gridPerSide(),
        meta.spatial_merge_size,
    );
    enc.memoryBarrier();

    // 2. Depth ViT blocks (0..depth) — zero CPU round-trips!
    for (weights.block_offsets) |off| {
        if (use_nax_f16) {
            try vis_kernels.encodeLayerNormToF16(
                enc,
                hidden_s,
                BufferSlice.at(w_buf, off.norm1_weight),
                BufferSlice.at(w_buf, off.norm1_bias),
                x_f16_s,
                n,
                d,
                QWEN38_VIT_LAYER_NORM_EPS,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeLinearNaxF16(
                enc,
                x_f16_s,
                BufferSlice.at(w_buf, off.qkv_weight),
                BufferSlice.at(w_buf, off.qkv_bias),
                qkv_s,
                n,
                3 * d,
                d,
                0,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeSplitQkvRope2d(
                enc,
                qkv_s,
                q_s,
                k_s,
                v_s,
                n,
                n_heads,
                hd,
                grid_w,
                meta.spatial_merge_size,
                QWEN38_VIT_ROPE_THETA,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeBidirectionalSdpa(
                enc,
                q_s,
                k_s,
                v_s,
                attn_out_s,
                n,
                n_heads,
                hd,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeCastF32ToF16(enc, attn_out_s, x_f16_s, n * d);
            enc.memoryBarrier();

            try vis_kernels.encodeLinearNaxF16(
                enc,
                x_f16_s,
                BufferSlice.at(w_buf, off.proj_weight),
                BufferSlice.at(w_buf, off.proj_bias),
                hidden_s,
                n,
                d,
                d,
                VIT_NAX_FLAG_ADD_RESIDUAL,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeLayerNormToF16(
                enc,
                hidden_s,
                BufferSlice.at(w_buf, off.norm2_weight),
                BufferSlice.at(w_buf, off.norm2_bias),
                x_f16_s,
                n,
                d,
                QWEN38_VIT_LAYER_NORM_EPS,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeLinearNaxF16ToF16(
                enc,
                x_f16_s,
                BufferSlice.at(w_buf, off.fc1_weight),
                BufferSlice.at(w_buf, off.fc1_bias),
                mid_f16_s,
                n,
                ff,
                d,
                VIT_NAX_FLAG_GELU_TANH,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeLinearNaxF16(
                enc,
                mid_f16_s,
                BufferSlice.at(w_buf, off.fc2_weight),
                BufferSlice.at(w_buf, off.fc2_bias),
                hidden_s,
                n,
                d,
                ff,
                VIT_NAX_FLAG_ADD_RESIDUAL,
            );
            enc.memoryBarrier();
        } else {
            try vis_kernels.encodeLayerNorm(
                enc,
                hidden_s,
                BufferSlice.at(w_buf, off.norm1_weight),
                BufferSlice.at(w_buf, off.norm1_bias),
                normed_s,
                n,
                d,
                QWEN38_VIT_LAYER_NORM_EPS,
            );
            enc.memoryBarrier();

            try encodeVitLinear(
                photon_kernels,
                vis_kernels,
                enc,
                weights.precision,
                normed_s,
                BufferSlice.at(w_buf, off.qkv_weight),
                BufferSlice.at(w_buf, off.qkv_bias),
                qkv_s,
                n,
                3 * d,
                d,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeSplitQkvRope2d(
                enc,
                qkv_s,
                q_s,
                k_s,
                v_s,
                n,
                n_heads,
                hd,
                grid_w,
                meta.spatial_merge_size,
                QWEN38_VIT_ROPE_THETA,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeBidirectionalSdpa(
                enc,
                q_s,
                k_s,
                v_s,
                attn_out_s,
                n,
                n_heads,
                hd,
            );
            enc.memoryBarrier();

            try encodeVitLinear(
                photon_kernels,
                vis_kernels,
                enc,
                weights.precision,
                attn_out_s,
                BufferSlice.at(w_buf, off.proj_weight),
                BufferSlice.at(w_buf, off.proj_bias),
                proj_out_s,
                n,
                d,
                d,
            );
            enc.memoryBarrier();

            try photon_kernels.encodeResidualAdd(enc, hidden_s, proj_out_s, hidden_s, n * d);
            enc.memoryBarrier();

            try vis_kernels.encodeLayerNorm(
                enc,
                hidden_s,
                BufferSlice.at(w_buf, off.norm2_weight),
                BufferSlice.at(w_buf, off.norm2_bias),
                normed_s,
                n,
                d,
                QWEN38_VIT_LAYER_NORM_EPS,
            );
            enc.memoryBarrier();

            try encodeVitLinear(
                photon_kernels,
                vis_kernels,
                enc,
                weights.precision,
                normed_s,
                BufferSlice.at(w_buf, off.fc1_weight),
                BufferSlice.at(w_buf, off.fc1_bias),
                mid_s,
                n,
                ff,
                d,
            );
            enc.memoryBarrier();

            try vis_kernels.encodeGeluTanh(enc, mid_s, mid_s, n * ff);
            enc.memoryBarrier();

            try encodeVitLinear(
                photon_kernels,
                vis_kernels,
                enc,
                weights.precision,
                mid_s,
                BufferSlice.at(w_buf, off.fc2_weight),
                BufferSlice.at(w_buf, off.fc2_bias),
                proj_out_s,
                n,
                d,
                ff,
            );
            enc.memoryBarrier();

            try photon_kernels.encodeResidualAdd(enc, hidden_s, proj_out_s, hidden_s, n * d);
            enc.memoryBarrier();
        }
    }

    // 3. Patch Merger: LayerNorm([N, D_vis]) -> view [N/4, 4*D_vis] -> fc1 -> exact GELU -> fc2
    if (use_nax_f16) {
        try vis_kernels.encodeLayerNormToF16(
            enc,
            hidden_s,
            BufferSlice.at(w_buf, weights.merger_norm_weight_off),
            BufferSlice.at(w_buf, weights.merger_norm_bias_off),
            x_f16_s,
            n,
            d,
            QWEN38_VIT_LAYER_NORM_EPS,
        );
        enc.memoryBarrier();

        try vis_kernels.encodeLinearNaxF16ToF16(
            enc,
            x_f16_s,
            BufferSlice.at(w_buf, weights.merger_fc1_weight_off),
            BufferSlice.at(w_buf, weights.merger_fc1_bias_off),
            mid_f16_s,
            num_tokens,
            merged_d,
            merged_d,
            VIT_NAX_FLAG_GELU_EXACT,
        );
        enc.memoryBarrier();

        try vis_kernels.encodeLinearNaxF16(
            enc,
            mid_f16_s,
            BufferSlice.at(w_buf, weights.merger_fc2_weight_off),
            BufferSlice.at(w_buf, weights.merger_fc2_bias_off),
            out_s,
            num_tokens,
            out_d,
            merged_d,
            0,
        );
    } else {
        try vis_kernels.encodeLayerNorm(
            enc,
            hidden_s,
            BufferSlice.at(w_buf, weights.merger_norm_weight_off),
            BufferSlice.at(w_buf, weights.merger_norm_bias_off),
            normed_s,
            n,
            d,
            QWEN38_VIT_LAYER_NORM_EPS,
        );
        enc.memoryBarrier();

        try encodeVitLinear(
            photon_kernels,
            vis_kernels,
            enc,
            weights.precision,
            normed_s,
            BufferSlice.at(w_buf, weights.merger_fc1_weight_off),
            BufferSlice.at(w_buf, weights.merger_fc1_bias_off),
            mid_s,
            num_tokens,
            merged_d,
            merged_d,
        );
        enc.memoryBarrier();

        try vis_kernels.encodeGeluExact(enc, mid_s, mid_s, num_tokens * merged_d);
        enc.memoryBarrier();

        try encodeVitLinear(
            photon_kernels,
            vis_kernels,
            enc,
            weights.precision,
            mid_s,
            BufferSlice.at(w_buf, weights.merger_fc2_weight_off),
            BufferSlice.at(w_buf, weights.merger_fc2_bias_off),
            out_s,
            num_tokens,
            out_d,
            merged_d,
        );
    }
}

/// Runs the complete `Qwen3_5VisionModel` encoder on Metal GPU in ONE batched command buffer
/// with ZERO CPU round-trips and persistent scratch buffer reuse, writing `[num_tokens, out_hidden_size]` FP32.
pub fn encodePatchesToMetalBuffer(
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    pre: *const PreprocessedImage,
    out_storage: StorageMode,
) VisionError!EncodedImageMetalResult {
    const meta = weights.config;
    try meta.validate();
    const w_buf = try weights.activeBuffer();

    const n = pre.num_patches;
    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const num_tokens = pre.num_tokens;
    const patch_in = meta.patchInputDim();

    if (n == 0 or pre.patch_dim != patch_in or pre.patches.len != n * patch_in) {
        return error.InvalidImageDimensions;
    }

    const use_nax_f16 = (weights.precision == .f16) and vis_kernels.has_nax;
    const upload_bytes: usize = @intCast(try checkedBytes(pre.patches.len, if (use_nax_f16) @sizeOf(f16) else @sizeOf(f32)));
    const layout = try ScratchLayout.compute(n, d, ff, num_tokens, merged_d, patch_in, false, use_nax_f16);
    const out_bytes: usize = @intCast(try checkedBytes(num_tokens * out_d, @sizeOf(f32)));

    var out_buf = switch (out_storage) {
        .shared => try device.allocShared(out_bytes),
        .private => try device.allocPrivate(out_bytes),
    };
    errdefer out_buf.deinit();

    const pool = weights.scratch orelse vis_kernels.scratch;
    pool.lock();
    defer pool.unlock();
    try pool.ensureCapacityLocked(device, upload_bytes, layout.total_bytes);

    const up_buf = &pool.upload_buf.?;
    const priv_buf = &pool.priv_buf.?;
    if (use_nax_f16) {
        const dst_f16 = try up_buf.asSliceMut(f16);
        for (pre.patches, 0..) |v, i| {
            dst_f16[i] = @floatCast(v);
        }
    } else {
        const patches_dst = try up_buf.asSliceMut(f32);
        @memcpy(patches_dst[0..pre.patches.len], pre.patches);
    }

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();

    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();

        try runVitComputeGraph(
            photon_kernels,
            vis_kernels,
            weights,
            w_buf,
            &enc,
            priv_buf,
            layout,
            BufferSlice.whole(up_buf),
            &out_buf,
            pre.grid_h,
            pre.grid_w,
            n,
            num_tokens,
            use_nax_f16,
        );
    }

    const timing = try cmd.commitAndWait(null, "qwen38_vit_encode");
    const gpu_ns = if (timing.gpu_timestamps_valid and timing.gpu_duration_ns > 0)
        timing.gpu_duration_ns
    else
        timing.host_submit_to_complete_ns;
    return .{
        .embeddings_buf = out_buf,
        .grid_t = pre.grid_t,
        .grid_h_merged = pre.grid_h_merged,
        .grid_w_merged = pre.grid_w_merged,
        .num_tokens = num_tokens,
        .out_hidden_size = out_d,
        .encode_gpu_ns = gpu_ns,
    };
}

/// Direct RGBA8 -> GPU patch extraction + ViT encode in ONE command buffer: avoids CPU patch
/// buffer allocation and redundant `temporal_patch_size = 2` host duplication (6x smaller upload).
pub fn encodeRgbaImageToMetalBuffer(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    src: RgbaImageView,
    opts: SmartResizeOptions,
    out_storage: StorageMode,
) VisionError!EncodedImageMetalResult {
    const meta = weights.config;
    try meta.validate();
    try src.validate();
    for (0..3) |c| {
        if (!std.math.isFinite(opts.mean[c]) or !std.math.isFinite(opts.std_dev[c]) or opts.std_dev[c] <= 0.0) {
            return error.InvalidNormalization;
        }
    }
    const w_buf = try weights.activeBuffer();

    const target = try smartResize(src.height, src.width, meta.spatialFactor(), opts.min_pixels, opts.max_pixels);
    var resized_owned: ?vision_io.RgbaImage = null;
    defer if (resized_owned) |*img| img.deinit();

    const img_view: RgbaImageView = if (src.width == target.width and src.height == target.height)
        src
    else blk: {
        resized_owned = try vision_io.resizeRgba8Bilinear(allocator, src, target.width, target.height);
        break :blk resized_owned.?.view();
    };

    const p = meta.patch_size;
    const m = meta.spatial_merge_size;
    const grid_h = @as(usize, img_view.height) / p;
    const grid_w = @as(usize, img_view.width) / p;
    const grid_h_merged = grid_h / m;
    const grid_w_merged = grid_w / m;
    const n = grid_h * grid_w;
    const num_tokens = grid_h_merged * grid_w_merged;
    const d = meta.hidden_size;
    const ff = meta.intermediate_size;
    const merged_d = meta.mergedHiddenSize();
    const out_d = meta.out_hidden_size;
    const patch_in = meta.patchInputDim();

    const use_nax_f16 = (weights.precision == .f16) and vis_kernels.has_nax;
    const rgba_bytes = img_view.rgba_pixels.len;
    const layout = try ScratchLayout.compute(n, d, ff, num_tokens, merged_d, patch_in, true, use_nax_f16);
    const out_bytes: usize = @intCast(try checkedBytes(num_tokens * out_d, @sizeOf(f32)));

    var out_buf = switch (out_storage) {
        .shared => try device.allocShared(out_bytes),
        .private => try device.allocPrivate(out_bytes),
    };
    errdefer out_buf.deinit();

    const pool = weights.scratch orelse vis_kernels.scratch;
    pool.lock();
    defer pool.unlock();
    try pool.ensureCapacityLocked(device, rgba_bytes, layout.total_bytes);

    const up_buf = &pool.upload_buf.?;
    const priv_buf = &pool.priv_buf.?;
    const up_dst = try up_buf.asBytesMut();
    @memcpy(up_dst[0..rgba_bytes], img_view.rgba_pixels);

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();

    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();

        const gpu_patches_s = BufferSlice.at(priv_buf, layout.gpu_patches_off);
        try vis_kernels.encodeExtractPatchesRgba8(
            &enc,
            BufferSlice.whole(up_buf),
            gpu_patches_s,
            img_view.width,
            grid_h,
            grid_w,
            meta,
            opts.mean,
            opts.std_dev,
            use_nax_f16,
        );
        enc.memoryBarrier();

        try runVitComputeGraph(
            photon_kernels,
            vis_kernels,
            weights,
            w_buf,
            &enc,
            priv_buf,
            layout,
            gpu_patches_s,
            &out_buf,
            grid_h,
            grid_w,
            n,
            num_tokens,
            use_nax_f16,
        );
    }

    const timing = try cmd.commitAndWait(null, "qwen38_vit_encode_rgba");
    const gpu_ns = if (timing.gpu_timestamps_valid and timing.gpu_duration_ns > 0)
        timing.gpu_duration_ns
    else
        timing.host_submit_to_complete_ns;
    return .{
        .embeddings_buf = out_buf,
        .grid_t = 1,
        .grid_h_merged = grid_h_merged,
        .grid_w_merged = grid_w_merged,
        .num_tokens = num_tokens,
        .out_hidden_size = out_d,
        .encode_gpu_ns = gpu_ns,
    };
}

/// Runs the complete `Qwen3_5VisionModel` encoder on Metal GPU and returns host FP32 embeddings.
pub fn encodePatchesMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    pre: *const PreprocessedImage,
) VisionError!EncodedImageResult {
    var gpu_res = try encodePatchesToMetalBuffer(device, photon_kernels, vis_kernels, weights, pre, .shared);
    defer gpu_res.deinit();

    const total_elems = gpu_res.num_tokens * gpu_res.out_hidden_size;
    const embeddings = try allocator.alloc(f32, total_elems);
    errdefer allocator.free(embeddings);
    const src = try gpu_res.embeddings_buf.asSliceConst(f32);
    @memcpy(embeddings, src[0..total_elems]);

    return .{
        .allocator = allocator,
        .embeddings = embeddings,
        .grid_t = gpu_res.grid_t,
        .grid_h_merged = gpu_res.grid_h_merged,
        .grid_w_merged = gpu_res.grid_w_merged,
        .num_tokens = gpu_res.num_tokens,
        .out_hidden_size = gpu_res.out_hidden_size,
        .encode_gpu_ns = gpu_res.encode_gpu_ns,
    };
}

/// Convenience Metal GPU encoder starting from an RGBA8 image view (uses GPU patch extraction).
pub fn encodeImageMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    src: RgbaImageView,
    opts: SmartResizeOptions,
) VisionError!EncodedImageResult {
    var gpu_res = try encodeRgbaImageToMetalBuffer(allocator, device, photon_kernels, vis_kernels, weights, src, opts, .shared);
    defer gpu_res.deinit();

    const total_elems = gpu_res.num_tokens * gpu_res.out_hidden_size;
    const embeddings = try allocator.alloc(f32, total_elems);
    errdefer allocator.free(embeddings);
    const src_s = try gpu_res.embeddings_buf.asSliceConst(f32);
    @memcpy(embeddings, src_s[0..total_elems]);

    return .{
        .allocator = allocator,
        .embeddings = embeddings,
        .grid_t = gpu_res.grid_t,
        .grid_h_merged = gpu_res.grid_h_merged,
        .grid_w_merged = gpu_res.grid_w_merged,
        .num_tokens = gpu_res.num_tokens,
        .out_hidden_size = gpu_res.out_hidden_size,
        .encode_gpu_ns = gpu_res.encode_gpu_ns,
    };
}

/// Convenience Metal GPU encoder starting from encoded PNG/JPEG/HEIC/WebP bytes.
pub fn encodeImageBytesMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    encoded_bytes: []const u8,
    opts: SmartResizeOptions,
) VisionError!EncodedImageResult {
    var img = try vision_io.decodeMemory(encoded_bytes, vision_io.DEFAULT_MAX_DIM);
    defer img.deinit();
    return encodeImageMetal(allocator, device, photon_kernels, vis_kernels, weights, img.view(), opts);
}

/// Convenience Metal GPU encoder starting from an image file path (native Apple ImageIO).
pub fn encodeImageFileMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    vis_kernels: *const Qwen38VisionKernelLib,
    weights: *const Qwen38VisionMetalWeights,
    path: []const u8,
    opts: SmartResizeOptions,
) VisionError!EncodedImageResult {
    var img = try vision_io.decodeFile(path, vision_io.DEFAULT_MAX_DIM);
    defer img.deinit();
    return encodeImageMetal(allocator, device, photon_kernels, vis_kernels, weights, img.view(), opts);
}
