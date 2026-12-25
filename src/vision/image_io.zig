const std = @import("std");
const core = @import("../core/mod.zig");

pub const DEFAULT_MAX_DIM: u32 = 16384;
pub const MAX_PIXELS: u64 = 67_108_864;

pub const ImageIoError = error{
    FileNotFound,
    UnsupportedFormat,
    CorruptImageData,
    ImageDimensionsExceeded,
    InvalidDimensions,
    InvalidNormalization,
    InvalidTileConfig,
    PathTooLong,
    OutOfMemory,
};

const CStatus = enum(c_int) {
    ok = 0,
    file_not_found = 1,
    unsupported_format = 2,
    corrupt_data = 3,
    dimensions_exceeded = 4,
    out_of_memory = 5,
    _,
};

const CDecodedImage = extern struct {
    rgba_pixels: ?[*]u8 = null,
    width: u32 = 0,
    height: u32 = 0,
};

extern "c" fn refract_image_decode_file(
    path: [*:0]const u8,
    max_dim: u32,
    out: *CDecodedImage,
) CStatus;

extern "c" fn refract_image_decode_memory(
    data: [*]const u8,
    len: usize,
    max_dim: u32,
    out: *CDecodedImage,
) CStatus;

extern "c" fn refract_image_free(img: *CDecodedImage) void;

fn mapStatus(status: CStatus) ImageIoError!void {
    return switch (status) {
        .ok => {},
        .file_not_found => error.FileNotFound,
        .unsupported_format => error.UnsupportedFormat,
        .corrupt_data => error.CorruptImageData,
        .dimensions_exceeded => error.ImageDimensionsExceeded,
        .out_of_memory => error.OutOfMemory,
        else => error.CorruptImageData,
    };
}

/// Non-owning read-only view of an RGBA8 image (`width * height * 4` bytes, row-major).
pub const RgbaImageView = struct {
    rgba_pixels: []const u8,
    width: u32,
    height: u32,

    pub fn validate(self: RgbaImageView) ImageIoError!void {
        if (self.width == 0 or self.height == 0) return error.InvalidDimensions;
        const pixels = std.math.mul(u64, self.width, self.height) catch return error.ImageDimensionsExceeded;
        const expected = std.math.mul(usize, std.math.cast(usize, pixels) orelse return error.ImageDimensionsExceeded, 4) catch return error.ImageDimensionsExceeded;
        if (self.rgba_pixels.len != expected) return error.InvalidDimensions;
    }

    pub fn pixelAt(self: RgbaImageView, x: u32, y: u32) [4]u8 {
        const off: usize = (@as(usize, y) * @as(usize, self.width) + @as(usize, x)) * 4;
        return self.rgba_pixels[off..][0..4].*;
    }
};

/// Owned sRGB RGBA8 image (either decoded via native Apple ImageIO or allocated in Zig).
pub const RgbaImage = struct {
    pub const Storage = union(enum) {
        c_decoded: CDecodedImage,
        zig_owned: struct {
            allocator: std.mem.Allocator,
            pixels: []u8,
        },
    };

    width: u32,
    height: u32,
    storage: Storage,

    pub fn initZeroed(allocator: std.mem.Allocator, width: u32, height: u32) ImageIoError!RgbaImage {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const pixels_u64 = std.math.mul(u64, width, height) catch return error.ImageDimensionsExceeded;
        if (pixels_u64 > MAX_PIXELS) return error.ImageDimensionsExceeded;
        const bytes_len = std.math.mul(usize, @intCast(pixels_u64), 4) catch return error.ImageDimensionsExceeded;
        const pixels = try allocator.alloc(u8, bytes_len);
        @memset(pixels, 0);
        return .{
            .width = width,
            .height = height,
            .storage = .{ .zig_owned = .{ .allocator = allocator, .pixels = pixels } },
        };
    }

    pub fn deinit(self: *RgbaImage) void {
        switch (self.storage) {
            .c_decoded => |*raw| {
                refract_image_free(raw);
            },
            .zig_owned => |owned| {
                owned.allocator.free(owned.pixels);
            },
        }
        self.width = 0;
        self.height = 0;
        self.storage = .{ .c_decoded = .{} };
    }

    pub fn pixelsConst(self: *const RgbaImage) []const u8 {
        const byte_len: usize = @as(usize, self.width) * @as(usize, self.height) * 4;
        return switch (self.storage) {
            .c_decoded => |raw| if (raw.rgba_pixels) |p| p[0..byte_len] else &.{},
            .zig_owned => |owned| owned.pixels,
        };
    }

    pub fn pixelsMut(self: *RgbaImage) []u8 {
        const byte_len: usize = @as(usize, self.width) * @as(usize, self.height) * 4;
        return switch (self.storage) {
            .c_decoded => |raw| if (raw.rgba_pixels) |p| p[0..byte_len] else &.{},
            .zig_owned => |owned| owned.pixels,
        };
    }

    pub fn view(self: *const RgbaImage) RgbaImageView {
        return .{
            .rgba_pixels = self.pixelsConst(),
            .width = self.width,
            .height = self.height,
        };
    }

    pub fn pixelAt(self: *const RgbaImage, x: u32, y: u32) [4]u8 {
        return self.view().pixelAt(x, y);
    }
};

/// Decodes PNG/JPEG/HEIC/WebP/TIFF/BMP/GIF from an in-memory byte slice using Apple ImageIO/CoreGraphics.
pub fn decodeMemory(data: []const u8, max_dim: u32) ImageIoError!RgbaImage {
    if (data.len == 0) return error.CorruptImageData;
    var raw = CDecodedImage{};
    try mapStatus(refract_image_decode_memory(data.ptr, data.len, max_dim, &raw));
    if (raw.rgba_pixels == null or raw.width == 0 or raw.height == 0) {
        refract_image_free(&raw);
        return error.CorruptImageData;
    }
    return .{
        .width = raw.width,
        .height = raw.height,
        .storage = .{ .c_decoded = raw },
    };
}

/// Decodes PNG/JPEG/HEIC/WebP/TIFF/BMP/GIF from a filesystem path using Apple ImageIO/CoreGraphics.
pub fn decodeFile(path: []const u8, max_dim: u32) ImageIoError!RgbaImage {
    if (path.len == 0) return error.FileNotFound;
    var stack_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= stack_buf.len) return error.PathTooLong;
    @memcpy(stack_buf[0..path.len], path);
    stack_buf[path.len] = 0;

    var raw = CDecodedImage{};
    try mapStatus(refract_image_decode_file(stack_buf[0..path.len :0], max_dim, &raw));
    if (raw.rgba_pixels == null or raw.width == 0 or raw.height == 0) {
        refract_image_free(&raw);
        return error.CorruptImageData;
    }
    return .{
        .width = raw.width,
        .height = raw.height,
        .storage = .{ .c_decoded = raw },
    };
}

/// Deterministic pure-Zig bilinear resize of an RGBA8 image (half-pixel center aligned).
pub fn resizeRgba8Bilinear(
    allocator: std.mem.Allocator,
    src: RgbaImageView,
    dst_w: u32,
    dst_h: u32,
) ImageIoError!RgbaImage {
    try src.validate();
    if (dst_w == 0 or dst_h == 0) return error.InvalidDimensions;

    var dst = try RgbaImage.initZeroed(allocator, dst_w, dst_h);
    errdefer dst.deinit();

    const dst_px = dst.pixelsMut();
    if (src.width == dst_w and src.height == dst_h) {
        @memcpy(dst_px, src.rgba_pixels);
        return dst;
    }

    const sw_f: f64 = @floatFromInt(src.width);
    const sh_f: f64 = @floatFromInt(src.height);
    const dw_f: f64 = @floatFromInt(dst_w);
    const dh_f: f64 = @floatFromInt(dst_h);
    const max_x: f64 = @floatFromInt(src.width - 1);
    const max_y: f64 = @floatFromInt(src.height - 1);
    const x_scale: f64 = sw_f / dw_f;
    const y_scale: f64 = sh_f / dh_f;

    const XTap = struct {
        off0: usize,
        off1: usize,
        wx0: f64,
        wx1: f64,
    };
    const STACK_TAPS = 2048;
    var stack_taps: [STACK_TAPS]XTap = undefined;
    const heap_taps: ?[]XTap = if (dst_w > STACK_TAPS) try allocator.alloc(XTap, dst_w) else null;
    defer if (heap_taps) |ht| allocator.free(ht);
    const x_taps: []XTap = if (heap_taps) |ht| ht else stack_taps[0..dst_w];

    for (0..dst_w) |dx| {
        const sx_raw = (@as(f64, @floatFromInt(dx)) + 0.5) * x_scale - 0.5;
        const sx = std.math.clamp(sx_raw, 0.0, max_x);
        const x0: usize = @intFromFloat(@floor(sx));
        const x1: usize = @min(x0 + 1, @as(usize, src.width - 1));
        const wx: f64 = sx - @as(f64, @floatFromInt(x0));
        x_taps[dx] = .{
            .off0 = x0 * 4,
            .off1 = x1 * 4,
            .wx0 = 1.0 - wx,
            .wx1 = wx,
        };
    }

    const Vec4 = @Vector(4, f64);
    const zero4: Vec4 = @splat(0.0);
    const max255_4: Vec4 = @splat(255.0);
    const src_row_stride: usize = @as(usize, src.width) * 4;
    const dst_row_stride: usize = @as(usize, dst_w) * 4;

    for (0..dst_h) |dy| {
        const sy_raw = (@as(f64, @floatFromInt(dy)) + 0.5) * y_scale - 0.5;
        const sy = std.math.clamp(sy_raw, 0.0, max_y);
        const y0: usize = @intFromFloat(@floor(sy));
        const y1: usize = @min(y0 + 1, @as(usize, src.height - 1));
        const wy: f64 = sy - @as(f64, @floatFromInt(y0));
        const wy0_v: Vec4 = @splat(1.0 - wy);
        const wy1_v: Vec4 = @splat(wy);

        const row0 = src.rgba_pixels[y0 * src_row_stride ..];
        const row1 = src.rgba_pixels[y1 * src_row_stride ..];
        const out_row = dst_px[dy * dst_row_stride ..];

        for (x_taps, 0..) |tap, dx| {
            const p00: Vec4 = .{
                @floatFromInt(row0[tap.off0 + 0]),
                @floatFromInt(row0[tap.off0 + 1]),
                @floatFromInt(row0[tap.off0 + 2]),
                @floatFromInt(row0[tap.off0 + 3]),
            };
            const p01: Vec4 = .{
                @floatFromInt(row0[tap.off1 + 0]),
                @floatFromInt(row0[tap.off1 + 1]),
                @floatFromInt(row0[tap.off1 + 2]),
                @floatFromInt(row0[tap.off1 + 3]),
            };
            const p10: Vec4 = .{
                @floatFromInt(row1[tap.off0 + 0]),
                @floatFromInt(row1[tap.off0 + 1]),
                @floatFromInt(row1[tap.off0 + 2]),
                @floatFromInt(row1[tap.off0 + 3]),
            };
            const p11: Vec4 = .{
                @floatFromInt(row1[tap.off1 + 0]),
                @floatFromInt(row1[tap.off1 + 1]),
                @floatFromInt(row1[tap.off1 + 2]),
                @floatFromInt(row1[tap.off1 + 3]),
            };
            const wx0_v: Vec4 = @splat(tap.wx0);
            const wx1_v: Vec4 = @splat(tap.wx1);
            const top = p00 * wx0_v + p01 * wx1_v;
            const bot = p10 * wx0_v + p11 * wx1_v;
            const val = @min(@max(@round(top * wy0_v + bot * wy1_v), zero4), max255_4);
            const out_off = dx * 4;
            inline for (0..4) |c| {
                out_row[out_off + c] = @intFromFloat(val[c]);
            }
        }
    }

    return dst;
}

fn validateNormParams(mean: [3]f32, std_dev: [3]f32) ImageIoError!void {
    for (0..3) |c| {
        if (!std.math.isFinite(mean[c])) return error.InvalidNormalization;
        if (!std.math.isFinite(std_dev[c]) or std_dev[c] <= 0.0) return error.InvalidNormalization;
    }
}

/// Normalizes an RGBA8 image into planar FP32 CHW tensor `[3, H, W]`:
/// `out[c, y, x] = (px[y, x, c] / 255.0 - mean[c]) / std_dev[c]`.
pub fn normalizeToPlanarChw(
    allocator: std.mem.Allocator,
    src: RgbaImageView,
    mean: [3]f32,
    std_dev: [3]f32,
) (ImageIoError || core.CoreError)!core.HostTensor {
    try src.validate();
    try validateNormParams(mean, std_dev);

    const h: usize = src.height;
    const w: usize = src.width;
    var out = try core.HostTensor.allocZeroed(allocator, .f32, &.{ 3, h, w });
    errdefer out.deinit();

    const dst = try out.asSliceMut(f32);
    writeNormalizedTile(dst, src, mean, std_dev);
    return out;
}

fn writeNormalizedTile(dst: []f32, src: RgbaImageView, mean: [3]f32, std_dev: [3]f32) void {
    const plane: usize = @as(usize, src.height) * @as(usize, src.width);
    const inv255: f32 = 1.0 / 255.0;
    const inv_std = [3]f32{ 1.0 / std_dev[0], 1.0 / std_dev[1], 1.0 / std_dev[2] };

    const Vec8 = @Vector(8, f32);
    const inv255_v: Vec8 = @splat(inv255);
    const mean0_v: Vec8 = @splat(mean[0]);
    const mean1_v: Vec8 = @splat(mean[1]);
    const mean2_v: Vec8 = @splat(mean[2]);
    const istd0_v: Vec8 = @splat(inv_std[0]);
    const istd1_v: Vec8 = @splat(inv_std[1]);
    const istd2_v: Vec8 = @splat(inv_std[2]);

    const rgba = src.rgba_pixels;
    const dst_r = dst[0..plane];
    const dst_g = dst[plane .. 2 * plane];
    const dst_b = dst[2 * plane .. 3 * plane];

    var pix: usize = 0;
    while (pix + 8 <= plane) : (pix += 8) {
        const base = pix * 4;
        var r_v: Vec8 = undefined;
        var g_v: Vec8 = undefined;
        var b_v: Vec8 = undefined;
        inline for (0..8) |lane| {
            r_v[lane] = @floatFromInt(rgba[base + lane * 4 + 0]);
            g_v[lane] = @floatFromInt(rgba[base + lane * 4 + 1]);
            b_v[lane] = @floatFromInt(rgba[base + lane * 4 + 2]);
        }
        dst_r[pix..][0..8].* = (r_v * inv255_v - mean0_v) * istd0_v;
        dst_g[pix..][0..8].* = (g_v * inv255_v - mean1_v) * istd1_v;
        dst_b[pix..][0..8].* = (b_v * inv255_v - mean2_v) * istd2_v;
    }
    while (pix < plane) : (pix += 1) {
        const off = pix * 4;
        dst_r[pix] = (@as(f32, @floatFromInt(rgba[off + 0])) * inv255 - mean[0]) * inv_std[0];
        dst_g[pix] = (@as(f32, @floatFromInt(rgba[off + 1])) * inv255 - mean[1]) * inv_std[1];
        dst_b[pix] = (@as(f32, @floatFromInt(rgba[off + 2])) * inv255 - mean[2]) * inv_std[2];
    }
}

pub const TileOptions = struct {
    tile_size: u32,
    max_tiles: u32 = 4,
    include_global: bool = true,
};

pub const TiledImage = struct {
    allocator: std.mem.Allocator,
    grid_rows: u32,
    grid_cols: u32,
    has_global_tile: bool,
    tile_size: u32,
    tiles: []RgbaImage,

    pub fn deinit(self: *TiledImage) void {
        for (self.tiles) |*t| t.deinit();
        self.allocator.free(self.tiles);
        self.tiles = &.{};
    }

    /// Packs all tiles into a contiguous FP32 tensor `[num_tiles, 3, tile_size, tile_size]`.
    pub fn normalizeToBatchChw(
        self: *const TiledImage,
        allocator: std.mem.Allocator,
        mean: [3]f32,
        std_dev: [3]f32,
    ) (ImageIoError || core.CoreError)!core.HostTensor {
        try validateNormParams(mean, std_dev);
        if (self.tiles.len == 0 or self.tile_size == 0) return error.InvalidTileConfig;

        const ts: usize = self.tile_size;
        var out = try core.HostTensor.allocZeroed(allocator, .f32, &.{ self.tiles.len, 3, ts, ts });
        errdefer out.deinit();

        const dst = try out.asSliceMut(f32);
        const tile_elems = 3 * ts * ts;
        for (self.tiles, 0..) |*tile, i| {
            writeNormalizedTile(dst[i * tile_elems .. (i + 1) * tile_elems], tile.view(), mean, std_dev);
        }
        return out;
    }
};

fn selectTileGrid(src_w: u32, src_h: u32, tile_size: u32, max_tiles: u32) struct { rows: u32, cols: u32 } {
    if (max_tiles <= 1 or (src_w <= tile_size and src_h <= tile_size)) {
        return .{ .rows = 1, .cols = 1 };
    }

    const target_aspect = @as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(src_h));
    const src_area = @as(f64, @floatFromInt(src_w)) * @as(f64, @floatFromInt(src_h));
    const tile_area = @as(f64, @floatFromInt(tile_size)) * @as(f64, @floatFromInt(tile_size));

    var best_rows: u32 = 1;
    var best_cols: u32 = 1;
    var best_diff: f64 = std.math.inf(f64);
    var best_area_fit: f64 = -1.0;

    var r: u32 = 1;
    while (r <= max_tiles) : (r += 1) {
        var c: u32 = 1;
        while (c <= max_tiles) : (c += 1) {
            const total = r * c;
            if (total > max_tiles) break;
            if (total == 1) continue;

            const grid_aspect = @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(r));
            const diff = @abs(target_aspect - grid_aspect);
            const grid_area = @as(f64, @floatFromInt(total)) * tile_area;
            const area_fit = @min(src_area, grid_area) / @max(src_area, grid_area);

            if (diff + 1e-9 < best_diff or (@abs(diff - best_diff) <= 1e-9 and area_fit > best_area_fit)) {
                best_diff = diff;
                best_area_fit = area_fit;
                best_rows = r;
                best_cols = c;
            }
        }
    }

    return .{ .rows = best_rows, .cols = best_cols };
}

fn cropTile(allocator: std.mem.Allocator, canvas: RgbaImageView, x0: u32, y0: u32, tile_size: u32) ImageIoError!RgbaImage {
    var tile = try RgbaImage.initZeroed(allocator, tile_size, tile_size);
    errdefer tile.deinit();

    const dst = tile.pixelsMut();
    const row_bytes: usize = @as(usize, tile_size) * 4;
    const canvas_stride: usize = @as(usize, canvas.width) * 4;

    for (0..tile_size) |row| {
        const src_off = (@as(usize, y0) + row) * canvas_stride + @as(usize, x0) * 4;
        const dst_off = row * row_bytes;
        @memcpy(dst[dst_off .. dst_off + row_bytes], canvas.rgba_pixels[src_off .. src_off + row_bytes]);
    }
    return tile;
}

/// Splits an RGBA8 image into SmolVLM-style `rows x cols` square crops plus optional global thumbnail.
pub fn tileImage(
    allocator: std.mem.Allocator,
    src: RgbaImageView,
    opts: TileOptions,
) ImageIoError!TiledImage {
    try src.validate();
    if (opts.tile_size == 0 or opts.max_tiles == 0) return error.InvalidTileConfig;

    const grid = selectTileGrid(src.width, src.height, opts.tile_size, opts.max_tiles);
    const crop_count: usize = @as(usize, grid.rows) * @as(usize, grid.cols);
    const add_global = opts.include_global and crop_count > 1;
    const total_tiles = crop_count + (if (add_global) @as(usize, 1) else @as(usize, 0));

    const tiles = try allocator.alloc(RgbaImage, total_tiles);
    var initialized: usize = 0;
    errdefer {
        for (tiles[0..initialized]) |*t| t.deinit();
        allocator.free(tiles);
    }

    if (crop_count == 1) {
        tiles[0] = try resizeRgba8Bilinear(allocator, src, opts.tile_size, opts.tile_size);
        initialized = 1;
    } else {
        const canvas_w = std.math.mul(u32, grid.cols, opts.tile_size) catch return error.ImageDimensionsExceeded;
        const canvas_h = std.math.mul(u32, grid.rows, opts.tile_size) catch return error.ImageDimensionsExceeded;
        var canvas = try resizeRgba8Bilinear(allocator, src, canvas_w, canvas_h);
        defer canvas.deinit();

        const canvas_view = canvas.view();
        for (0..grid.rows) |r| {
            for (0..grid.cols) |c| {
                tiles[initialized] = try cropTile(
                    allocator,
                    canvas_view,
                    @intCast(c * opts.tile_size),
                    @intCast(r * opts.tile_size),
                    opts.tile_size,
                );
                initialized += 1;
            }
        }
        if (add_global) {
            tiles[initialized] = try resizeRgba8Bilinear(allocator, src, opts.tile_size, opts.tile_size);
            initialized += 1;
        }
    }

    return .{
        .allocator = allocator,
        .grid_rows = grid.rows,
        .grid_cols = grid.cols,
        .has_global_tile = add_global,
        .tile_size = opts.tile_size,
        .tiles = tiles,
    };
}

fn writeU32Be(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .big);
}

fn appendPngChunk(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    chunk_type: *const [4]u8,
    data: []const u8,
) std.mem.Allocator.Error!void {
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

/// Encodes an arbitrary-resolution RGB8 (`width * height * 3`) image into a valid
/// standard PNG byte stream using RFC-1950 multi-block uncompressed DEFLATE (zero external deps).
pub fn encodeRgb8Png(
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    rgb: []const u8,
) std.mem.Allocator.Error![]u8 {
    const w: usize = width;
    const h: usize = height;
    std.debug.assert(w > 0 and h > 0 and rgb.len == w * h * 3);

    const row_bytes = 1 + w * 3;
    const raw_len = row_bytes * h;
    const raw = try allocator.alloc(u8, raw_len);
    defer allocator.free(raw);

    for (0..h) |y| {
        raw[y * row_bytes] = 0; // filter type 0 (None)
        const src_off = y * w * 3;
        @memcpy(raw[y * row_bytes + 1 .. (y + 1) * row_bytes], rgb[src_off .. src_off + w * 3]);
    }

    const max_block: usize = 65535;
    const num_blocks: usize = (raw_len + max_block - 1) / max_block;
    var zlib: std.ArrayList(u8) = .empty;
    defer zlib.deinit(allocator);
    try zlib.ensureTotalCapacity(allocator, 2 + num_blocks * 5 + raw_len + 4);

    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (no dict, FCHECK valid)
    try zlib.appendSlice(allocator, &.{ 0x78, 0x01 });

    var offset: usize = 0;
    while (offset < raw_len) {
        const chunk_len: usize = @min(max_block, raw_len - offset);
        const is_final: u8 = if (offset + chunk_len == raw_len) 1 else 0;
        const len16: u16 = @intCast(chunk_len);
        var hdr: [5]u8 = undefined;
        hdr[0] = is_final;
        std.mem.writeInt(u16, hdr[1..3], len16, .little);
        std.mem.writeInt(u16, hdr[3..5], ~len16, .little);
        try zlib.appendSlice(allocator, &hdr);
        try zlib.appendSlice(allocator, raw[offset .. offset + chunk_len]);
        offset += chunk_len;
    }

    var adler_be: [4]u8 = undefined;
    writeU32Be(&adler_be, 0, std.hash.Adler32.hash(raw));
    try zlib.appendSlice(allocator, &adler_be);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &[_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A });

    var ihdr: [13]u8 = undefined;
    writeU32Be(&ihdr, 0, width);
    writeU32Be(&ihdr, 4, height);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(allocator, &out, "IHDR", &ihdr);
    try appendPngChunk(allocator, &out, "IDAT", zlib.items);
    try appendPngChunk(allocator, &out, "IEND", &.{});

    return out.toOwnedSlice(allocator);
}
