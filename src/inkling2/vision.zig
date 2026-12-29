const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const vision_io = @import("../vision/mod.zig");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const kernels_mod = @import("metal_kernels.zig");

pub const VisionConfig = config_mod.VisionConfig;
pub const VisionWeights = weights_mod.VisionWeights;
pub const Inkling2KernelLib = kernels_mod.Inkling2KernelLib;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BytesBinding = metal.BytesBinding;

/// Initial scratch capacity (`32x32 = 1024` native patches -> `256` visual tokens, ~29 MB scratch).
/// `VisionEncoder` grows dynamically on demand up to `MAX_NATIVE_PATCHES` (`4096` visual tokens).
pub const INITIAL_NATIVE_PATCHES: usize = 1024;
/// Maximum native 20x20 patches per image (`128x128 = 16384` -> `64x64 = 4096` visual tokens,
/// preserving native resolution up to `2560x2560` / `2560x1600` / `1920x1080` without downscaling).
pub const MAX_NATIVE_PATCHES: usize = 16384;
const VISION_LRU_ENTRIES: usize = 8;

pub const EncodedImage = struct {
    embeds: []f32,
    vis_tokens: usize,
    image_hash: u64,
};

pub const PreprocessedImage = struct {
    allocator: std.mem.Allocator,
    /// Resized RGBA8 pixels `[grid_h * patch, grid_w * patch, 4]` in sRGB upright order.
    rgba: []u8,
    grid_h: usize,
    grid_w: usize,

    pub fn numNativePatches(self: *const PreprocessedImage) usize {
        return self.grid_h * self.grid_w;
    }

    pub fn numVisualTokens(self: *const PreprocessedImage, merge: usize) usize {
        return (self.grid_h / merge) * (self.grid_w / merge);
    }

    pub fn deinit(self: *PreprocessedImage) void {
        self.allocator.free(self.rgba);
        self.* = undefined;
    }
};

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn hashBytes64(data: []const u8) u64 {
    const h = std.hash.Wyhash.hash(0x9e3779b97f4a7c15, data);
    return if (h == 0) 1 else h;
}

const GridDims = struct {
    grid_h: usize,
    grid_w: usize,
    dst_w: u32,
    dst_h: u32,
    needs_resize: bool,
};

fn computeGridDims(src_w: u32, src_h: u32, cfg: VisionConfig) GridDims {
    const p = cfg.native_patch_size;
    const m = cfg.adapter_merge_size;
    const token_px: usize = p * m;
    const max_tokens: usize = MAX_NATIVE_PATCHES / (m * m);

    var th: usize = @max(@as(usize, 1), (@as(usize, src_h) + token_px - 1) / token_px);
    var tw: usize = @max(@as(usize, 1), (@as(usize, src_w) + token_px - 1) / token_px);
    var needs_resize = false;

    if (th * tw > max_tokens) {
        needs_resize = true;
        const sw_f: f64 = @floatFromInt(src_w);
        const sh_f: f64 = @floatFromInt(src_h);
        const tpx_f: f64 = @floatFromInt(token_px);
        const max_tok_f: f64 = @floatFromInt(max_tokens);
        const scale = @sqrt(max_tok_f / ((sh_f / tpx_f) * (sw_f / tpx_f)));
        th = @max(@as(usize, 1), @as(usize, @intFromFloat(@floor((sh_f * scale) / tpx_f))));
        tw = @max(@as(usize, 1), @as(usize, @intFromFloat(@floor((sw_f * scale) / tpx_f))));
        while (th * tw > max_tokens) {
            if (tw >= th and tw > 1) {
                tw -= 1;
            } else if (th > 1) {
                th -= 1;
            } else {
                break;
            }
        }
    }

    return .{
        .grid_h = th * m,
        .grid_w = tw * m,
        .dst_w = @intCast(tw * token_px),
        .dst_h = @intCast(th * token_px),
        .needs_resize = needs_resize,
    };
}

/// Right/bottom pads an RGBA8 image with zero RGB (normalizes to `-1.0`, matching
/// `Inkling2ImageProcessor`) into `dst_px[0 .. dst_w * dst_h * 4]`.
fn padRgba8Into(
    src: vision_io.RgbaImageView,
    dst_px: []u8,
    dst_w: u32,
    dst_h: u32,
) !void {
    try src.validate();
    if (dst_w < src.width or dst_h < src.height) return error.InvalidDimensions;
    const dst_bytes = @as(usize, dst_w) * @as(usize, dst_h) * 4;
    if (dst_px.len < dst_bytes) return error.InvalidDimensions;

    @memset(dst_px[0..dst_bytes], 0);
    const src_row_bytes = @as(usize, src.width) * 4;
    const dst_row_bytes = @as(usize, dst_w) * 4;
    if (src.width == dst_w) {
        const copy_bytes = @as(usize, src.height) * src_row_bytes;
        @memcpy(dst_px[0..copy_bytes], src.rgba_pixels[0..copy_bytes]);
    } else {
        for (0..src.height) |y| {
            @memcpy(
                dst_px[y * dst_row_bytes ..][0..src_row_bytes],
                src.rgba_pixels[y * src_row_bytes ..][0..src_row_bytes],
            );
        }
    }
}

fn padOrResizeRgba8Into(
    allocator: std.mem.Allocator,
    src: vision_io.RgbaImageView,
    dst_px: []u8,
    dims: GridDims,
) !void {
    if (!dims.needs_resize) {
        try padRgba8Into(src, dst_px, dims.dst_w, dims.dst_h);
    } else {
        try resizeRgba8BilinearInto(allocator, src, dst_px, dims.dst_w, dims.dst_h);
    }
}

/// Fast NEON-vectorized 11-bit fixed-point bilinear resize of an RGBA8 image directly into `dst_px`
/// (half-pixel center aligned, exact match to `vision_io.resizeRgba8Bilinear`, zero temp allocation).
fn resizeRgba8BilinearInto(
    allocator: std.mem.Allocator,
    src: vision_io.RgbaImageView,
    dst_px: []u8,
    dst_w: u32,
    dst_h: u32,
) !void {
    try src.validate();
    if (dst_w == 0 or dst_h == 0) return error.InvalidDimensions;
    const expected_len = @as(usize, dst_w) * @as(usize, dst_h) * 4;
    if (dst_px.len < expected_len) return error.InvalidDimensions;

    if (src.width == dst_w and src.height == dst_h) {
        @memcpy(dst_px[0..expected_len], src.rgba_pixels);
        return;
    }

    const sw_f: f64 = @floatFromInt(src.width);
    const sh_f: f64 = @floatFromInt(src.height);
    const dw_f: f64 = @floatFromInt(dst_w);
    const dh_f: f64 = @floatFromInt(dst_h);
    const max_x: f64 = @floatFromInt(src.width - 1);
    const max_y: f64 = @floatFromInt(src.height - 1);
    const x_scale: f64 = sw_f / dw_f;
    const y_scale: f64 = sh_f / dh_f;

    // 11-bit fixed point (scale = 2048): max product 255 * 2048 * 2048 = 1.07e9 < 2^31.
    const FP_BITS = 11;
    const FP_ONE: u32 = 1 << FP_BITS;
    const FP_ROUND: u32 = 1 << (2 * FP_BITS - 1);
    const XTap = struct {
        off0: u32,
        off1: u32,
        wx0: u16,
        wx1: u16,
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
        const wx1_u: u16 = @intFromFloat(@round(wx * @as(f64, @floatFromInt(FP_ONE))));
        x_taps[dx] = .{
            .off0 = @intCast(x0 * 4),
            .off1 = @intCast(x1 * 4),
            .wx0 = @intCast(FP_ONE - wx1_u),
            .wx1 = wx1_u,
        };
    }

    const U32x4 = @Vector(4, u32);
    const round_v: U32x4 = @splat(FP_ROUND);
    const src_row_stride: usize = @as(usize, src.width) * 4;
    const dst_row_stride: usize = @as(usize, dst_w) * 4;

    for (0..dst_h) |dy| {
        const sy_raw = (@as(f64, @floatFromInt(dy)) + 0.5) * y_scale - 0.5;
        const sy = std.math.clamp(sy_raw, 0.0, max_y);
        const y0: usize = @intFromFloat(@floor(sy));
        const y1: usize = @min(y0 + 1, @as(usize, src.height - 1));
        const wy: f64 = sy - @as(f64, @floatFromInt(y0));
        const wy1_u: u32 = @intFromFloat(@round(wy * @as(f64, @floatFromInt(FP_ONE))));
        const wy0_v: U32x4 = @splat(FP_ONE - wy1_u);
        const wy1_v: U32x4 = @splat(wy1_u);

        const row0 = src.rgba_pixels.ptr + y0 * src_row_stride;
        const row1 = src.rgba_pixels.ptr + y1 * src_row_stride;
        const out_row = dst_px.ptr + dy * dst_row_stride;

        for (x_taps, 0..) |tap, dx| {
            const p00: U32x4 = @as(@Vector(4, u8), (row0 + tap.off0)[0..4].*);
            const p01: U32x4 = @as(@Vector(4, u8), (row0 + tap.off1)[0..4].*);
            const p10: U32x4 = @as(@Vector(4, u8), (row1 + tap.off0)[0..4].*);
            const p11: U32x4 = @as(@Vector(4, u8), (row1 + tap.off1)[0..4].*);
            const wx0_v: U32x4 = @splat(@as(u32, tap.wx0));
            const wx1_v: U32x4 = @splat(@as(u32, tap.wx1));
            const top = p00 * wx0_v + p01 * wx1_v;
            const bot = p10 * wx0_v + p11 * wx1_v;
            const mixed = (top * wy0_v + bot * wy1_v + round_v) >> @as(U32x4, @splat(2 * FP_BITS));
            const out_u8: @Vector(4, u8) = @intCast(mixed);
            (out_row + dx * 4)[0..4].* = out_u8;
        }
    }
}

/// Prepares an RGBA8 image for Inkling-2's vision encoder: preserves native resolution via
/// right/bottom zero-padding to a multiple of `token_px = native_patch_size * adapter_merge_size`
/// (40px) when within `MAX_NATIVE_PATCHES`, or aspect-preservingly downscales when exceeding it.
pub fn preprocessImage(
    allocator: std.mem.Allocator,
    img: vision_io.RgbaImageView,
    cfg: VisionConfig,
) !PreprocessedImage {
    try img.validate();
    const dims = computeGridDims(img.width, img.height, cfg);
    const rgba = try allocator.alloc(u8, @as(usize, dims.dst_w) * @as(usize, dims.dst_h) * 4);
    errdefer allocator.free(rgba);

    try padOrResizeRgba8Into(allocator, img, rgba, dims);
    return .{
        .allocator = allocator,
        .rgba = rgba,
        .grid_h = dims.grid_h,
        .grid_w = dims.grid_w,
    };
}

const ArenaPlanner = struct {
    offset: u64 = 0,
    fn alloc(self: *ArenaPlanner, bytes: usize) u64 {
        const off = self.offset;
        self.offset += alignUp(@max(bytes, 16), 256);
        return off;
    }
};

const VisionScratchLayout = struct {
    total_bytes: u64,
    hidden: u64,
    norm: u64,
    act_i8: u64,
    act_scales: u64,
    // Phase-aliased sub-arena: patches || attn(q,k,v,attn,proj) || mlp || projector(merged,mid_proj)
    patches: u64,
    q: u64,
    k: u64,
    v: u64,
    attn: u64,
    proj: u64,
    mlp: u64,
    merged: u64,
    mid_proj: u64,

    fn plan(cfg: VisionConfig, max_patches: usize, use_hint8: bool) VisionScratchLayout {
        const H = cfg.hidden_size;
        const VM = cfg.mlpDim();
        const PI = cfg.patchInputDim();
        const M = cfg.adapter_merge_size;
        const MG = cfg.mergedHiddenDim();
        const PH = cfg.projection_hidden_dim;
        const max_toks = max_patches + 1;
        const max_vis = max_patches / (M * M);
        const max_k = @max(@max(H, VM), @max(MG, PH));

        var p = ArenaPlanner{};
        const hidden = p.alloc(max_toks * H * 4);
        const norm = p.alloc(max_toks * H * 4);
        const max_toks_pad64 = alignUp(max_toks, 64);
        const act_i8 = if (use_hint8) p.alloc(max_toks_pad64 * max_k) else 0;
        const act_scales = if (use_hint8) p.alloc(max_toks_pad64 * 4) else 0;
        const phase = p.offset;

        var pp = ArenaPlanner{ .offset = phase };
        const patches = pp.alloc(max_patches * PI * 4);

        var ap = ArenaPlanner{ .offset = phase };
        const qkv_bytes = @max(max_toks * H * 4, alignUp(max_toks, 64) * H * 2);
        const q = ap.alloc(qkv_bytes);
        const k = ap.alloc(qkv_bytes);
        const v = ap.alloc(qkv_bytes);
        const attn = ap.alloc(max_toks * H * 4);
        const proj = ap.alloc(max_toks * H * 4);

        var mp = ArenaPlanner{ .offset = phase };
        const mlp = mp.alloc(max_toks * VM * 4);
        const proj_mlp_end = mp.alloc(max_toks * H * 4);
        _ = proj_mlp_end;

        var prp = ArenaPlanner{ .offset = phase };
        const merged = prp.alloc(max_vis * MG * 4);
        const mid_proj = prp.alloc(max_vis * PH * 4);

        return .{
            .total_bytes = @max(@max(pp.offset, ap.offset), @max(mp.offset, prp.offset)),
            .hidden = hidden,
            .norm = norm,
            .act_i8 = act_i8,
            .act_scales = act_scales,
            .patches = patches,
            .q = q,
            .k = k,
            .v = v,
            .attn = attn,
            .proj = proj,
            .mlp = mlp,
            .merged = merged,
            .mid_proj = mid_proj,
        };
    }
};

const CacheEntry = struct {
    hash: u64 = 0,
    vis_tokens: usize = 0,
    embeds: ?[]f32 = null,
    last_used: u64 = 0,
};

/// Persistent single-CB Metal 4 Vision Encoder with zero per-image buffer allocations and 8-entry LRU cache.
pub const VisionEncoder = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const Inkling2KernelLib,
    vw: *const VisionWeights,
    cfg: VisionConfig,
    capacity_patches: usize,
    layout: VisionScratchLayout,
    scratch_buf: Buffer, // .private arena (grows on demand from 1024 up to MAX_NATIVE_PATCHES)
    rgba_buf: Buffer, // .shared [capacity_patches * P * P * 4]
    out_buf: Buffer, // .shared [max_vis * TH * 4]
    lru: [VISION_LRU_ENTRIES]CacheEntry = @splat(.{}),
    lru_clock: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const Inkling2KernelLib,
        vw: *const VisionWeights,
        cfg: VisionConfig,
    ) !VisionEncoder {
        const P = cfg.native_patch_size;
        const M = cfg.adapter_merge_size;
        const init_patches = INITIAL_NATIVE_PATCHES;
        const max_vis = (init_patches + M * M - 1) / (M * M);
        const use_hint8 = (vw.hint8 != null);
        if (use_hint8 and (kernels.hint8 == null or !kernels.hint8.?.hasVisionW8A8Nax())) return error.Metal4Unavailable;
        const layout = VisionScratchLayout.plan(cfg, init_patches, use_hint8);

        var scratch_buf = try Buffer.initWithTier(device, @max(layout.total_bytes, 64), .private, .transient);
        errdefer scratch_buf.deinit();
        var rgba_buf = try Buffer.initWithTier(device, init_patches * P * P * 4, .shared, .transient);
        errdefer rgba_buf.deinit();
        var out_buf = try Buffer.initWithTier(device, max_vis * cfg.text_hidden_size * 4, .shared, .transient);
        errdefer out_buf.deinit();

        metal.c_abi.refract_metal_device_flush_residency(device.handle);

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .vw = vw,
            .cfg = cfg,
            .capacity_patches = init_patches,
            .layout = layout,
            .scratch_buf = scratch_buf,
            .rgba_buf = rgba_buf,
            .out_buf = out_buf,
        };
    }

    fn ensureCapacity(self: *VisionEncoder, n_patches: usize) !void {
        if (n_patches <= self.capacity_patches) return;
        if (n_patches > MAX_NATIVE_PATCHES) return error.InvalidDimensions;

        const new_cap = @min(MAX_NATIVE_PATCHES, alignUp(n_patches, 256));
        const P = self.cfg.native_patch_size;
        const M = self.cfg.adapter_merge_size;
        const max_vis = (new_cap + M * M - 1) / (M * M);
        const use_hint8 = (self.vw.hint8 != null);
        const new_layout = VisionScratchLayout.plan(self.cfg, new_cap, use_hint8);

        var new_scratch = try Buffer.initWithTier(self.device, @max(new_layout.total_bytes, 64), .private, .transient);
        errdefer new_scratch.deinit();
        var new_rgba = try Buffer.initWithTier(self.device, new_cap * P * P * 4, .shared, .transient);
        errdefer new_rgba.deinit();
        var new_out = try Buffer.initWithTier(self.device, max_vis * self.cfg.text_hidden_size * 4, .shared, .transient);
        errdefer new_out.deinit();

        self.scratch_buf.deinit();
        self.rgba_buf.deinit();
        self.out_buf.deinit();
        self.scratch_buf = new_scratch;
        self.rgba_buf = new_rgba;
        self.out_buf = new_out;
        self.layout = new_layout;
        self.capacity_patches = new_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    pub fn deinit(self: *VisionEncoder) void {
        for (&self.lru) |*e| {
            if (e.embeds) |em| self.allocator.free(em);
            e.* = .{};
        }
        self.scratch_buf.deinit();
        self.rgba_buf.deinit();
        self.out_buf.deinit();
    }

    fn lookupCache(self: *VisionEncoder, alloc: std.mem.Allocator, hash: u64) !?EncodedImage {
        if (hash == 0) return null;
        for (&self.lru) |*e| {
            if (e.hash == hash and e.embeds != null) {
                self.lru_clock += 1;
                e.last_used = self.lru_clock;
                const copy = try alloc.dupe(f32, e.embeds.?);
                return .{ .embeds = copy, .vis_tokens = e.vis_tokens, .image_hash = hash };
            }
        }
        return null;
    }

    fn storeCache(self: *VisionEncoder, hash: u64, vis_tokens: usize, embeds: []const f32) void {
        if (hash == 0) return;
        self.lru_clock += 1;
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (self.lru, 0..) |e, i| {
            if (e.embeds == null) {
                victim = i;
                break;
            }
            if (e.hash == hash) {
                victim = i;
                break;
            }
            if (e.last_used < oldest) {
                oldest = e.last_used;
                victim = i;
            }
        }
        const dup = self.allocator.dupe(f32, embeds) catch return;
        if (self.lru[victim].embeds) |old| self.allocator.free(old);
        self.lru[victim] = .{
            .hash = hash,
            .vis_tokens = vis_tokens,
            .embeds = dup,
            .last_used = self.lru_clock,
        };
    }

    /// Encodes compressed image bytes (PNG/JPEG/HEIC/WebP/...) directly with LRU caching,
    /// hardware-accelerated ImageIO downscale into GPU `.shared` RGBA8, and 1-CB Metal 4 ViT.
    pub fn encodeBytes(self: *VisionEncoder, alloc: std.mem.Allocator, raw_bytes: []const u8) !EncodedImage {
        const hash = hashBytes64(raw_bytes);
        if (try self.lookupCache(alloc, hash)) |hit| return hit;

        var decoded = try vision_io.decodeMemory(raw_bytes, vision_io.image_io.DEFAULT_MAX_DIM);
        defer decoded.deinit();
        const dims = computeGridDims(decoded.width, decoded.height, self.cfg);
        try self.ensureCapacity(dims.grid_h * dims.grid_w);
        const rgba_slice = try self.rgba_buf.asBytesMut();
        try padOrResizeRgba8Into(self.allocator, decoded.view(), rgba_slice, dims);
        return try self.encodeFromRgbaBuf(alloc, dims.grid_h, dims.grid_w, hash);
    }

    /// Encodes an already-decoded RGBA8 view with native 40px padding (or SIMD downscale above cap)
    /// into GPU `.shared` RGBA8 and 1-CB Metal 4 ViT (with 8-entry LRU caching).
    pub fn encodeRgba(self: *VisionEncoder, alloc: std.mem.Allocator, img: vision_io.RgbaImageView) !EncodedImage {
        try img.validate();
        var hasher = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
        var dim_hdr: [8]u8 = undefined;
        std.mem.writeInt(u32, dim_hdr[0..4], img.width, .little);
        std.mem.writeInt(u32, dim_hdr[4..8], img.height, .little);
        hasher.update(&dim_hdr);
        hasher.update(img.rgba_pixels);
        const raw_h = hasher.final();
        const hash = if (raw_h == 0) 1 else raw_h;

        if (try self.lookupCache(alloc, hash)) |hit| return hit;

        const dims = computeGridDims(img.width, img.height, self.cfg);
        try self.ensureCapacity(dims.grid_h * dims.grid_w);
        const rgba_slice = try self.rgba_buf.asBytesMut();
        try padOrResizeRgba8Into(self.allocator, img, rgba_slice, dims);
        return try self.encodeFromRgbaBuf(alloc, dims.grid_h, dims.grid_w, hash);
    }

    /// Encodes a pre-resized `PreprocessedImage` using persistent scratch & LRU cache.
    pub fn encodePreprocessed(self: *VisionEncoder, alloc: std.mem.Allocator, prep: *const PreprocessedImage) !EncodedImage {
        var hasher = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
        var dim_hdr: [8]u8 = undefined;
        std.mem.writeInt(u32, dim_hdr[0..4], @intCast(prep.grid_w), .little);
        std.mem.writeInt(u32, dim_hdr[4..8], @intCast(prep.grid_h), .little);
        hasher.update(&dim_hdr);
        hasher.update(prep.rgba);
        const raw_h = hasher.final();
        const hash = if (raw_h == 0) 1 else raw_h;

        if (try self.lookupCache(alloc, hash)) |hit| return hit;

        try self.ensureCapacity(prep.numNativePatches());
        const rgba_slice = try self.rgba_buf.asBytesMut();
        @memcpy(rgba_slice[0..prep.rgba.len], prep.rgba);
        return try self.encodeFromRgbaBuf(alloc, prep.grid_h, prep.grid_w, hash);
    }

    fn encodeFromRgbaBuf(
        self: *VisionEncoder,
        alloc: std.mem.Allocator,
        grid_h: usize,
        grid_w: usize,
        hash: u64,
    ) !EncodedImage {
        const cfg = self.cfg;
        const vw = self.vw;
        const kernels = self.kernels;
        const H = cfg.hidden_size;
        const P = cfg.native_patch_size;
        const PI = cfg.patchInputDim();
        const M = cfg.adapter_merge_size;
        const MG = cfg.mergedHiddenDim();
        const PH = cfg.projection_hidden_dim;
        const TH = cfg.text_hidden_size;

        const n_patches = grid_h * grid_w;
        const n_tokens = n_patches + 1;
        const n_vis_toks = (grid_h / M) * (grid_w / M);

        const has_gpu_prepost = (kernels.vision_rgba_to_patches_f32 != null and
            kernels.vision_add_cls_pos != null and
            kernels.vision_spatial_merge != null);

        if (has_gpu_prepost) {
            // FULL 1-CB GPU-RESIDENT PATH: RGBA8 -> patches -> NAX patch_emb -> CLS+Pos -> ln_pre ->
            // 23 ViT layers (NAX FlashAttn + NAX BF16 GEMM) -> 2x2 merge -> 2-layer projector!
            const S = self.layout;
            const sb = &self.scratch_buf;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();

            // 1. RGBA8 -> normalized HWC patches
            const patch_p = kernels_mod.VisionPatchParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .patch_size = @intCast(P),
            };
            enc.dispatchThreadgroupsFast(
                &kernels.vision_rgba_to_patches_f32.?,
                .{ n_patches, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &self.rgba_buf, .index = 0 },
                    .{ .buffer = sb, .offset = S.patches, .index = 1 },
                },
                &.{BytesBinding.fromValue(kernels_mod.VisionPatchParams, &patch_p, 2)},
            );
            enc.memoryBarrier();

            // 2. Patch linear projection -> hidden[1..n_tokens]
            try kernels.encodeLinear(
                &enc,
                sb,
                S.patches,
                vw.bufFor(vw.patch_emb_w),
                vw.patch_emb_w.off,
                null,
                0,
                null,
                0,
                sb,
                S.hidden + H * 4,
                @intCast(n_patches),
                @intCast(H),
                @intCast(PI),
                0.0,
            );
            enc.memoryBarrier();

            // 3. Prepend CLS + add bilinearly interpolated 2D pos_emb in-place on GPU
            const pos_p = kernels_mod.VisionPosEmbParams{
                .grid_h = @intCast(grid_h),
                .grid_w = @intCast(grid_w),
                .src_grid = @intCast(cfg.posemb_grid_size),
                .hidden = @intCast(H),
            };
            enc.dispatchThreadgroupsFast(
                &kernels.vision_add_cls_pos.?,
                .{ n_tokens, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                    .{ .buffer = vw.bufFor(vw.pos_emb), .offset = vw.pos_emb.off, .index = 1 },
                    .{ .buffer = vw.bufFor(vw.cls_emb), .offset = vw.cls_emb.off, .index = 2 },
                    .{ .buffer = vw.bufFor(vw.cls_pos_emb), .offset = vw.cls_pos_emb.off, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.VisionPosEmbParams, &pos_p, 4)},
            );
            enc.memoryBarrier();

            // 4. ln_pre + 23 ViT encoder layers
            const use_turbo_merge = (vw.hint8 != null and
                cfg.headDim() == 64 and
                (H % 256) == 0 and
                kernels.hint8 != null and
                kernels.hint8.?.hasVisionTurboNax());
            try encodeVitLayers(kernels, &enc, vw, cfg, sb, S, n_tokens, grid_w, use_turbo_merge);

            // 5 & 6. Spatial merge + 2-layer GELU projector -> out_buf
            if (vw.hint8) |*vh8| {
                const hk = &(kernels.hint8 orelse return error.Metal4Unavailable);
                if (use_turbo_merge) {
                    const last_L = vw.layers[vw.layers.len - 1];
                    hk.encodeVisionLsAddMergeFwhtI8(
                        &enc,
                        sb,
                        S.hidden,
                        sb,
                        S.proj,
                        vw.bufFor(last_L.ls2_gamma),
                        last_L.ls2_gamma.off,
                        sb,
                        S.act_i8,
                        sb,
                        S.act_scales,
                        @intCast(grid_h),
                        @intCast(grid_w),
                        @intCast(M),
                        @intCast(H),
                        vh8.seed,
                    );
                    enc.memoryBarrier();
                    hk.encodeHint8PrefillW8A8BgBf16(&enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(vh8.proj_in, vw.buf_views), null, 0, sb, S.mid_proj, @intCast(n_vis_toks), true);
                    enc.memoryBarrier();
                    hk.encodeFwhtQuantizeI8(&enc, sb, S.mid_proj, true, sb, S.act_i8, sb, S.act_scales, @intCast(n_vis_toks), @intCast(PH), true, vh8.seed);
                    enc.memoryBarrier();
                    hk.encodeHint8PrefillW8A8Bg(&enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(vh8.proj_out, vw.buf_views), null, 0, &self.out_buf, 0, @intCast(n_vis_toks), false);
                } else {
                    const merge_p = kernels_mod.VisionMergeParams{
                        .grid_h = @intCast(grid_h),
                        .grid_w = @intCast(grid_w),
                        .merge = @intCast(M),
                        .hidden = @intCast(H),
                    };
                    enc.dispatchThreadgroupsFast(
                        &kernels.vision_spatial_merge.?,
                        .{ n_vis_toks, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                            .{ .buffer = sb, .offset = S.merged, .index = 1 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.VisionMergeParams, &merge_p, 2)},
                    );
                    enc.memoryBarrier();
                    hk.encodeFwhtQuantizeI8(&enc, sb, S.merged, false, sb, S.act_i8, sb, S.act_scales, @intCast(n_vis_toks), @intCast(MG), true, vh8.seed);
                    enc.memoryBarrier();
                    hk.encodeHint8PrefillW8A8Bg(&enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(vh8.proj_in, vw.buf_views), null, 0, sb, S.mid_proj, @intCast(n_vis_toks), true);
                    enc.memoryBarrier();
                    hk.encodeFwhtQuantizeI8(&enc, sb, S.mid_proj, false, sb, S.act_i8, sb, S.act_scales, @intCast(n_vis_toks), @intCast(PH), true, vh8.seed);
                    enc.memoryBarrier();
                    hk.encodeHint8PrefillW8A8Bg(&enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(vh8.proj_out, vw.buf_views), null, 0, &self.out_buf, 0, @intCast(n_vis_toks), false);
                }
            } else {
                const merge_p = kernels_mod.VisionMergeParams{
                    .grid_h = @intCast(grid_h),
                    .grid_w = @intCast(grid_w),
                    .merge = @intCast(M),
                    .hidden = @intCast(H),
                };
                enc.dispatchThreadgroupsFast(
                    &kernels.vision_spatial_merge.?,
                    .{ n_vis_toks, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                        .{ .buffer = sb, .offset = S.merged, .index = 1 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.VisionMergeParams, &merge_p, 2)},
                );
                enc.memoryBarrier();
                try kernels.encodeLinearGelu(&enc, sb, S.merged, vw.bufFor(vw.proj_in_w), vw.proj_in_w.off, null, 0, null, 0, sb, S.mid_proj, @intCast(n_vis_toks), @intCast(PH), @intCast(MG));
                enc.memoryBarrier();
                try kernels.encodeLinear(&enc, sb, S.mid_proj, vw.bufFor(vw.proj_out_w), vw.proj_out_w.off, null, 0, null, 0, &self.out_buf, 0, @intCast(n_vis_toks), @intCast(TH), @intCast(PH), 0.0);
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "vision_1cb");

            const out_slice = (try self.out_buf.asSliceConst(f32))[0 .. n_vis_toks * TH];
            self.storeCache(hash, n_vis_toks, out_slice);
            const result = try alloc.dupe(f32, out_slice);
            return .{ .embeds = result, .vis_tokens = n_vis_toks, .image_hash = hash };
        }

        // Fallback path when optional Wave-3 GPU pre/post vision kernels are not yet compiled into metallib
        const rgba_slice = (try self.rgba_buf.asBytesConst())[0 .. n_patches * P * P * 4];
        const embeds = try encodeImageFallback(alloc, self.device, kernels, vw, cfg, rgba_slice, grid_h, grid_w);
        self.storeCache(hash, n_vis_toks, embeds);
        return .{ .embeds = embeds, .vis_tokens = n_vis_toks, .image_hash = hash };
    }
};

fn encodeVitLayers(
    kernels: *const Inkling2KernelLib,
    enc: *metal.ComputeEncoder,
    vw: *const VisionWeights,
    cfg: VisionConfig,
    sb: *const Buffer,
    S: VisionScratchLayout,
    n_tokens: usize,
    grid_w: usize,
    fuse_final_merge: bool,
) !void {
    const H = cfg.hidden_size;
    const VM = cfg.mlpDim();
    const ln_p = kernels_mod.VisionLnParams{
        .n_tokens = @intCast(n_tokens),
        .dim = @intCast(H),
        .eps = cfg.layer_norm_eps,
    };
    enc.dispatchThreadgroupsFast(
        &kernels.vision_layernorm_f32,
        .{ n_tokens, 1, 1 },
        .{ 256, 1, 1 },
        &.{
            .{ .buffer = sb, .offset = S.hidden, .index = 0 },
            .{ .buffer = vw.bufFor(vw.ln_pre_w), .offset = vw.ln_pre_w.off, .index = 1 },
            .{ .buffer = vw.bufFor(vw.ln_pre_b), .offset = vw.ln_pre_b.off, .index = 2 },
            .{ .buffer = sb, .offset = S.hidden, .index = 3 },
        },
        &.{BytesBinding.fromValue(kernels_mod.VisionLnParams, &ln_p, 4)},
    );
    enc.memoryBarrier();

    const ls_p = kernels_mod.LayerScaleParams{
        .n_tokens = @intCast(n_tokens),
        .dim = @intCast(H),
    };

    const use_hint8 = (vw.hint8 != null);
    if (use_hint8 and (kernels.hint8 == null or !kernels.hint8.?.hasVisionW8A8Nax())) return error.Metal4Unavailable;

    // Ultra-fast Apple10 NAX Fused Vision Turbo path:
    // - Fused LN+FWHT (L0), Fused LS+LN+FWHT (45x), 1-dispatch QKV+2D-RoPE+HM-FP16 (23x),
    //   0-TG-barrier Per-SG HM-FP16 FlashAttn (23x), BF16-out fc1 (halves 16.8 MB MLP DRAM!).
    if (use_hint8 and cfg.headDim() == 64 and (H % 256) == 0 and kernels.hint8.?.hasVisionTurboNax()) {
        const vh8 = &vw.hint8.?;
        const hk = &kernels.hint8.?;
        const n_tok_u32: u32 = @intCast(n_tokens);
        const m_pad_u32: u32 = @intCast(alignUp(n_tokens, 64));
        const h_u32: u32 = @intCast(H);
        const vm_u32: u32 = @intCast(VM);

        // Layer 0 entry: fused ln1 + fwht_quantize_i8 (0 norm buffer write/read)
        const L0 = vw.layers[0];
        hk.encodeVisionLnFwhtI8(
            enc,
            sb,
            S.hidden,
            vw.bufFor(L0.ln1_w),
            L0.ln1_w.off,
            vw.bufFor(L0.ln1_b),
            L0.ln1_b.off,
            sb,
            S.act_i8,
            sb,
            S.act_scales,
            n_tok_u32,
            h_u32,
            cfg.layer_norm_eps,
            vh8.seed,
        );
        enc.memoryBarrier();

        for (vw.layers, 0..) |L, li| {
            const hl = vh8.layers[li];

            // 1. Single-dispatch QKV W8A8 NAX + BF16 bias + 2D RoPE + Q sm_scale + Head-Major FP16
            hk.encodeVisionQkvRopeHmF16(
                enc,
                sb,
                S.act_i8,
                sb,
                S.act_scales,
                vh8.matrixView(hl.q, vw.buf_views),
                vw.bufFor(L.q_b),
                L.q_b.off,
                vh8.matrixView(hl.k, vw.buf_views),
                vw.bufFor(L.k_b),
                L.k_b.off,
                vh8.matrixView(hl.v, vw.buf_views),
                vw.bufFor(L.v_b),
                L.v_b.off,
                sb,
                S.q,
                sb,
                S.k,
                sb,
                S.v,
                n_tok_u32,
                m_pad_u32,
                @intCast(grid_w),
                cfg.rope_theta,
            );
            enc.memoryBarrier();

            // 2. Per-SG Zero-TG-Barrier Head-Major NAX FlashAttention (8 KB TG SRAM!)
            hk.encodeVisionSdpaFlashHmF16(
                enc,
                sb,
                S.q,
                sb,
                S.k,
                sb,
                S.v,
                sb,
                S.attn,
                n_tok_u32,
                m_pad_u32,
                @intCast(cfg.num_attention_heads),
            );
            enc.memoryBarrier();

            // 3. o_proj: FWHT-I8 (BF16 attn) -> W8A8 NAX (BF16 proj)
            hk.encodeFwhtQuantizeI8(enc, sb, S.attn, true, sb, S.act_i8, sb, S.act_scales, n_tok_u32, h_u32, true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8BgBf16(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.o, vw.buf_views), vw.bufFor(L.o_b), L.o_b.off, sb, S.proj, n_tok_u32, false);
            enc.memoryBarrier();

            // 4. Fused ls1_add(BF16 proj -> FP32 hidden) + ln2 + FWHT-I8 (replaces 3 dispatches + 3 barriers!)
            hk.encodeVisionLsAddLnFwhtI8(
                enc,
                sb,
                S.hidden,
                sb,
                S.proj,
                vw.bufFor(L.ls1_gamma),
                L.ls1_gamma.off,
                vw.bufFor(L.ln2_w),
                L.ln2_w.off,
                vw.bufFor(L.ln2_b),
                L.ln2_b.off,
                sb,
                S.act_i8,
                sb,
                S.act_scales,
                n_tok_u32,
                h_u32,
                cfg.layer_norm_eps,
                vh8.seed,
            );
            enc.memoryBarrier();

            // 5. MLP: fc1+GELU -> BF16 (halves 16.8 MB MLP traffic!) -> FWHT-I8 BF16 -> fc2 (BF16 proj)
            hk.encodeHint8PrefillW8A8BgBf16(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.fc1, vw.buf_views), vw.bufFor(L.fc1_b), L.fc1_b.off, sb, S.mlp, n_tok_u32, true);
            enc.memoryBarrier();
            hk.encodeFwhtQuantizeI8(enc, sb, S.mlp, true, sb, S.act_i8, sb, S.act_scales, n_tok_u32, vm_u32, true, vh8.seed);
            enc.memoryBarrier();
            if (li + 1 < vw.layers.len or fuse_final_merge) {
                hk.encodeHint8PrefillW8A8BgBf16(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.fc2, vw.buf_views), vw.bufFor(L.fc2_b), L.fc2_b.off, sb, S.proj, n_tok_u32, false);
            } else {
                hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.fc2, vw.buf_views), vw.bufFor(L.fc2_b), L.fc2_b.off, sb, S.proj, n_tok_u32, false);
            }
            enc.memoryBarrier();

            // 6. Fused ls2_add + next layer's ln1 + FWHT-I8 (or defer final ls2_add to fused spatial merge!)
            if (li + 1 < vw.layers.len) {
                const next_L = vw.layers[li + 1];
                hk.encodeVisionLsAddLnFwhtI8(
                    enc,
                    sb,
                    S.hidden,
                    sb,
                    S.proj,
                    vw.bufFor(L.ls2_gamma),
                    L.ls2_gamma.off,
                    vw.bufFor(next_L.ln1_w),
                    next_L.ln1_w.off,
                    vw.bufFor(next_L.ln1_b),
                    next_L.ln1_b.off,
                    sb,
                    S.act_i8,
                    sb,
                    S.act_scales,
                    n_tok_u32,
                    h_u32,
                    cfg.layer_norm_eps,
                    vh8.seed,
                );
                enc.memoryBarrier();
            } else if (!fuse_final_merge) {
                enc.dispatchThreadsFast(
                    &kernels.vision_layerscale_add,
                    .{ H, n_tokens, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                        .{ .buffer = sb, .offset = S.proj, .index = 1 },
                        .{ .buffer = vw.bufFor(L.ls2_gamma), .offset = L.ls2_gamma.off, .index = 2 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.LayerScaleParams, &ls_p, 3)},
                );
                enc.memoryBarrier();
            }
        }
        return;
    }

    const rope_p = kernels_mod.VisionRopeParams{
        .n_tokens = @intCast(n_tokens),
        .num_heads = @intCast(cfg.num_attention_heads),
        .head_dim = @intCast(cfg.headDim()),
        .grid_w = @intCast(grid_w),
        .theta = cfg.rope_theta,
    };
    const sdpa_p = kernels_mod.VisionSdpaParams{
        .n_tokens = @intCast(n_tokens),
        .num_heads = @intCast(cfg.num_attention_heads),
        .head_dim = @intCast(cfg.headDim()),
    };

    for (vw.layers, 0..) |L, li| {
        enc.dispatchThreadgroupsFast(
            &kernels.vision_layernorm_f32,
            .{ n_tokens, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                .{ .buffer = vw.bufFor(L.ln1_w), .offset = L.ln1_w.off, .index = 1 },
                .{ .buffer = vw.bufFor(L.ln1_b), .offset = L.ln1_b.off, .index = 2 },
                .{ .buffer = sb, .offset = S.norm, .index = 3 },
            },
            &.{BytesBinding.fromValue(kernels_mod.VisionLnParams, &ln_p, 4)},
        );
        enc.memoryBarrier();

        if (use_hint8) {
            const vh8 = &vw.hint8.?;
            const hk = &kernels.hint8.?;
            const hl = vh8.layers[li];
            // Single shared FWHT+I8 activation quantize across Q, K, V (concurrent NAX W8A8 dispatches)
            hk.encodeFwhtQuantizeI8(enc, sb, S.norm, false, sb, S.act_i8, sb, S.act_scales, @intCast(n_tokens), @intCast(H), true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.q, vw.buf_views), vw.bufFor(L.q_b), L.q_b.off, sb, S.q, @intCast(n_tokens), false);
            hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.k, vw.buf_views), vw.bufFor(L.k_b), L.k_b.off, sb, S.k, @intCast(n_tokens), false);
            hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.v, vw.buf_views), vw.bufFor(L.v_b), L.v_b.off, sb, S.v, @intCast(n_tokens), false);
        } else {
            try kernels.encodeLinear(enc, sb, S.norm, vw.bufFor(L.q_w), L.q_w.off, vw.bufFor(L.q_b), L.q_b.off, null, 0, sb, S.q, @intCast(n_tokens), @intCast(H), @intCast(H), 0.0);
            try kernels.encodeLinear(enc, sb, S.norm, vw.bufFor(L.k_w), L.k_w.off, vw.bufFor(L.k_b), L.k_b.off, null, 0, sb, S.k, @intCast(n_tokens), @intCast(H), @intCast(H), 0.0);
            try kernels.encodeLinear(enc, sb, S.norm, vw.bufFor(L.v_w), L.v_w.off, vw.bufFor(L.v_b), L.v_b.off, null, 0, sb, S.v, @intCast(n_tokens), @intCast(H), @intCast(H), 0.0);
        }
        enc.memoryBarrier();

        enc.dispatchThreadsFast(
            &kernels.vision_rope_2d,
            .{ cfg.headDim() / 2, cfg.num_attention_heads, n_tokens },
            .{ @min(@as(u64, 32), cfg.headDim() / 2), 1, 1 },
            &.{
                .{ .buffer = sb, .offset = S.q, .index = 0 },
                .{ .buffer = sb, .offset = S.k, .index = 1 },
            },
            &.{BytesBinding.fromValue(kernels_mod.VisionRopeParams, &rope_p, 2)},
        );
        enc.memoryBarrier();

        if (cfg.headDim() == 64 and kernels.vision_sdpa_flash_64 != null) {
            enc.dispatchThreadgroupsFast(
                &kernels.vision_sdpa_flash_64.?,
                .{ cfg.num_attention_heads, (n_tokens + 63) / 64, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = sb, .offset = S.k, .index = 1 },
                    .{ .buffer = sb, .offset = S.v, .index = 2 },
                    .{ .buffer = sb, .offset = S.attn, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.VisionSdpaParams, &sdpa_p, 4)},
            );
        } else if (kernels.vision_sdpa_flash) |*flash_pipe| {
            enc.dispatchThreadgroupsFast(
                flash_pipe,
                .{ cfg.num_attention_heads, (n_tokens + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = sb, .offset = S.k, .index = 1 },
                    .{ .buffer = sb, .offset = S.v, .index = 2 },
                    .{ .buffer = sb, .offset = S.attn, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.VisionSdpaParams, &sdpa_p, 4)},
            );
        } else {
            enc.dispatchThreadgroupsFast(
                &kernels.vision_sdpa,
                .{ cfg.num_attention_heads, n_tokens, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = sb, .offset = S.k, .index = 1 },
                    .{ .buffer = sb, .offset = S.v, .index = 2 },
                    .{ .buffer = sb, .offset = S.attn, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.VisionSdpaParams, &sdpa_p, 4)},
            );
        }
        enc.memoryBarrier();

        if (use_hint8) {
            const vh8 = &vw.hint8.?;
            const hk = &kernels.hint8.?;
            const hl = vh8.layers[li];
            hk.encodeFwhtQuantizeI8(enc, sb, S.attn, false, sb, S.act_i8, sb, S.act_scales, @intCast(n_tokens), @intCast(H), true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.o, vw.buf_views), vw.bufFor(L.o_b), L.o_b.off, sb, S.proj, @intCast(n_tokens), false);
        } else {
            try kernels.encodeLinear(enc, sb, S.attn, vw.bufFor(L.o_w), L.o_w.off, vw.bufFor(L.o_b), L.o_b.off, null, 0, sb, S.proj, @intCast(n_tokens), @intCast(H), @intCast(H), 0.0);
        }
        enc.memoryBarrier();
        enc.dispatchThreadsFast(
            &kernels.vision_layerscale_add,
            .{ H, n_tokens, 1 },
            .{ @min(@as(u64, 256), H), 1, 1 },
            &.{
                .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                .{ .buffer = sb, .offset = S.proj, .index = 1 },
                .{ .buffer = vw.bufFor(L.ls1_gamma), .offset = L.ls1_gamma.off, .index = 2 },
            },
            &.{BytesBinding.fromValue(kernels_mod.LayerScaleParams, &ls_p, 3)},
        );
        enc.memoryBarrier();

        enc.dispatchThreadgroupsFast(
            &kernels.vision_layernorm_f32,
            .{ n_tokens, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                .{ .buffer = vw.bufFor(L.ln2_w), .offset = L.ln2_w.off, .index = 1 },
                .{ .buffer = vw.bufFor(L.ln2_b), .offset = L.ln2_b.off, .index = 2 },
                .{ .buffer = sb, .offset = S.norm, .index = 3 },
            },
            &.{BytesBinding.fromValue(kernels_mod.VisionLnParams, &ln_p, 4)},
        );
        enc.memoryBarrier();

        if (use_hint8) {
            const vh8 = &vw.hint8.?;
            const hk = &kernels.hint8.?;
            const hl = vh8.layers[li];
            hk.encodeFwhtQuantizeI8(enc, sb, S.norm, false, sb, S.act_i8, sb, S.act_scales, @intCast(n_tokens), @intCast(H), true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.fc1, vw.buf_views), vw.bufFor(L.fc1_b), L.fc1_b.off, sb, S.mlp, @intCast(n_tokens), true);
            enc.memoryBarrier();
            hk.encodeFwhtQuantizeI8(enc, sb, S.mlp, false, sb, S.act_i8, sb, S.act_scales, @intCast(n_tokens), @intCast(VM), true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8Bg(enc, sb, S.act_i8, sb, S.act_scales, vh8.matrixView(hl.fc2, vw.buf_views), vw.bufFor(L.fc2_b), L.fc2_b.off, sb, S.proj, @intCast(n_tokens), false);
        } else {
            try kernels.encodeLinearGelu(enc, sb, S.norm, vw.bufFor(L.fc1_w), L.fc1_w.off, vw.bufFor(L.fc1_b), L.fc1_b.off, null, 0, sb, S.mlp, @intCast(n_tokens), @intCast(VM), @intCast(H));
            enc.memoryBarrier();
            try kernels.encodeLinear(enc, sb, S.mlp, vw.bufFor(L.fc2_w), L.fc2_w.off, vw.bufFor(L.fc2_b), L.fc2_b.off, null, 0, sb, S.proj, @intCast(n_tokens), @intCast(H), @intCast(VM), 0.0);
        }
        enc.memoryBarrier();
        enc.dispatchThreadsFast(
            &kernels.vision_layerscale_add,
            .{ H, n_tokens, 1 },
            .{ @min(@as(u64, 256), H), 1, 1 },
            &.{
                .{ .buffer = sb, .offset = S.hidden, .index = 0 },
                .{ .buffer = sb, .offset = S.proj, .index = 1 },
                .{ .buffer = vw.bufFor(L.ls2_gamma), .offset = L.ls2_gamma.off, .index = 2 },
            },
            &.{BytesBinding.fromValue(kernels_mod.LayerScaleParams, &ls_p, 3)},
        );
        enc.memoryBarrier();
    }
}

/// Bilinearly resizes the learned `[grid, grid, H]` BF16 position embedding table to `[dst_h, dst_w, H]` F32.
fn interpolatePosEmb(
    allocator: std.mem.Allocator,
    pos_bf16: []const u16,
    src_grid: usize,
    dst_h: usize,
    dst_w: usize,
    hidden: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, dst_h * dst_w * hidden);
    errdefer allocator.free(out);

    const sg_f: f64 = @floatFromInt(src_grid);
    const dh_f: f64 = @floatFromInt(dst_h);
    const dw_f: f64 = @floatFromInt(dst_w);

    for (0..dst_h) |y| {
        const sy = (@as(f64, @floatFromInt(y)) + 0.5) * (sg_f / dh_f) - 0.5;
        const sy_c = std.math.clamp(sy, 0.0, sg_f - 1.0);
        const y0: usize = @intFromFloat(@floor(sy_c));
        const y1: usize = @min(y0 + 1, src_grid - 1);
        const wy1: f32 = @floatCast(sy_c - @as(f64, @floatFromInt(y0)));
        const wy0: f32 = 1.0 - wy1;

        for (0..dst_w) |x| {
            const sx = (@as(f64, @floatFromInt(x)) + 0.5) * (sg_f / dw_f) - 0.5;
            const sx_c = std.math.clamp(sx, 0.0, sg_f - 1.0);
            const x0: usize = @intFromFloat(@floor(sx_c));
            const x1: usize = @min(x0 + 1, src_grid - 1);
            const wx1: f32 = @floatCast(sx_c - @as(f64, @floatFromInt(x0)));
            const wx0: f32 = 1.0 - wx1;

            const w00 = wy0 * wx0;
            const w01 = wy0 * wx1;
            const w10 = wy1 * wx0;
            const w11 = wy1 * wx1;

            const r00 = pos_bf16[(y0 * src_grid + x0) * hidden ..][0..hidden];
            const r01 = pos_bf16[(y0 * src_grid + x1) * hidden ..][0..hidden];
            const r10 = pos_bf16[(y1 * src_grid + x0) * hidden ..][0..hidden];
            const r11 = pos_bf16[(y1 * src_grid + x1) * hidden ..][0..hidden];
            const dst = out[(y * dst_w + x) * hidden ..][0..hidden];

            for (0..hidden) |d| {
                const v00 = (core.Bf16{ .bits = r00[d] }).toF32();
                const v01 = (core.Bf16{ .bits = r01[d] }).toF32();
                const v10 = (core.Bf16{ .bits = r10[d] }).toF32();
                const v11 = (core.Bf16{ .bits = r11[d] }).toF32();
                dst[d] = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
            }
        }
    }
    return out;
}

fn encodeImageFallback(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const Inkling2KernelLib,
    vw: *const VisionWeights,
    cfg: VisionConfig,
    rgba: []const u8,
    grid_h: usize,
    grid_w: usize,
) ![]f32 {
    const H = cfg.hidden_size;
    const P = cfg.native_patch_size;
    const PI = cfg.patchInputDim();
    const M = cfg.adapter_merge_size;
    const MG = cfg.mergedHiddenDim();
    const PH = cfg.projection_hidden_dim;
    const TH = cfg.text_hidden_size;

    const n_patches = grid_h * grid_w;
    const n_tokens = n_patches + 1;
    const n_vis_toks = (grid_h / M) * (grid_w / M);
    const dst_w = grid_w * P;

    var patch_buf = try Buffer.init(device, n_patches * PI * 4, .shared);
    defer patch_buf.deinit();
    const patch_slice = try patch_buf.asSliceMut(f32);

    for (0..grid_h) |gy| {
        for (0..grid_w) |gx| {
            const p_idx = gy * grid_w + gx;
            const dst_patch = patch_slice[p_idx * PI ..][0..PI];
            for (0..P) |py| {
                const y = gy * P + py;
                for (0..P) |px| {
                    const x = gx * P + px;
                    const off = (y * dst_w + x) * 4;
                    const p_off = (py * P + px) * 3;
                    dst_patch[p_off + 0] = (@as(f32, @floatFromInt(rgba[off + 0])) / 255.0 - 0.5) * 2.0;
                    dst_patch[p_off + 1] = (@as(f32, @floatFromInt(rgba[off + 1])) / 255.0 - 0.5) * 2.0;
                    dst_patch[p_off + 2] = (@as(f32, @floatFromInt(rgba[off + 2])) / 255.0 - 0.5) * 2.0;
                }
            }
        }
    }

    const use_hint8 = (vw.hint8 != null);
    if (use_hint8 and (kernels.hint8 == null or !kernels.hint8.?.hasVisionW8A8Nax())) return error.Metal4Unavailable;
    const layout = VisionScratchLayout.plan(cfg, n_patches, use_hint8);
    var scratch_buf = try Buffer.initWithTier(device, @max(layout.total_bytes, 64), .shared, .transient);
    defer scratch_buf.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try kernels.encodeLinear(&enc, &patch_buf, 0, vw.bufFor(vw.patch_emb_w), vw.patch_emb_w.off, null, 0, null, 0, &scratch_buf, layout.hidden + H * 4, @intCast(n_patches), @intCast(H), @intCast(PI), 0.0);
        enc.end();
        _ = try cmd.commitAndWait(null, "vision");
    }

    {
        const pos_bytes = try vw.bufFor(vw.pos_emb).asBytesConst();
        const cls_bytes = try vw.bufFor(vw.cls_emb).asBytesConst();
        const cls_pos_bytes = try vw.bufFor(vw.cls_pos_emb).asBytesConst();
        const pos_bf16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(pos_bytes[vw.pos_emb.off .. vw.pos_emb.off + cfg.posemb_grid_size * cfg.posemb_grid_size * H * 2])));
        const cls_bf16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(cls_bytes[vw.cls_emb.off .. vw.cls_emb.off + H * 2])));
        const cls_pos_bf16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(cls_pos_bytes[vw.cls_pos_emb.off .. vw.cls_pos_emb.off + H * 2])));

        const interp = try interpolatePosEmb(allocator, pos_bf16, cfg.posemb_grid_size, grid_h, grid_w, H);
        defer allocator.free(interp);

        const sb_bytes = try scratch_buf.asBytesMut();
        const h_slice = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(sb_bytes[layout.hidden .. layout.hidden + n_tokens * H * 4])));
        for (0..H) |d| {
            h_slice[d] = (core.Bf16{ .bits = cls_bf16[d] }).toF32() + (core.Bf16{ .bits = cls_pos_bf16[d] }).toF32();
        }
        for (0..n_patches * H) |i| {
            h_slice[H + i] += interp[i];
        }
    }

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try encodeVitLayers(kernels, &enc, vw, cfg, &scratch_buf, layout, n_tokens, grid_w, false);
        enc.end();
        _ = try cmd.commitAndWait(null, "vision");
    }

    var out_buf = try Buffer.init(device, n_vis_toks * TH * 4, .shared);
    defer out_buf.deinit();

    {
        const sb_bytes = try scratch_buf.asBytesMut();
        const h_all = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(sb_bytes[layout.hidden .. layout.hidden + n_tokens * H * 4])));
        const patches_out = h_all[H..];
        const merged = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(sb_bytes[layout.merged .. layout.merged + n_vis_toks * MG * 4])));
        const th = grid_h / M;
        const tw = grid_w / M;
        for (0..th) |ty| {
            for (0..tw) |tx| {
                const t_idx = ty * tw + tx;
                var slot: usize = 0;
                for (0..M) |dy| {
                    for (0..M) |dx| {
                        const gy = ty * M + dy;
                        const gx = tx * M + dx;
                        const p_idx = gy * grid_w + gx;
                        @memcpy(merged[(t_idx * M * M + slot) * H ..][0..H], patches_out[p_idx * H ..][0..H]);
                        slot += 1;
                    }
                }
            }
        }
    }

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        if (use_hint8) {
            const vh8 = &vw.hint8.?;
            const hk = &kernels.hint8.?;
            hk.encodeFwhtQuantizeI8(&enc, &scratch_buf, layout.merged, false, &scratch_buf, layout.act_i8, &scratch_buf, layout.act_scales, @intCast(n_vis_toks), @intCast(MG), true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8Bg(&enc, &scratch_buf, layout.act_i8, &scratch_buf, layout.act_scales, vh8.matrixView(vh8.proj_in, vw.buf_views), null, 0, &scratch_buf, layout.mid_proj, @intCast(n_vis_toks), true);
            enc.memoryBarrier();
            hk.encodeFwhtQuantizeI8(&enc, &scratch_buf, layout.mid_proj, false, &scratch_buf, layout.act_i8, &scratch_buf, layout.act_scales, @intCast(n_vis_toks), @intCast(PH), true, vh8.seed);
            enc.memoryBarrier();
            hk.encodeHint8PrefillW8A8Bg(&enc, &scratch_buf, layout.act_i8, &scratch_buf, layout.act_scales, vh8.matrixView(vh8.proj_out, vw.buf_views), null, 0, &out_buf, 0, @intCast(n_vis_toks), false);
        } else {
            try kernels.encodeLinearGelu(&enc, &scratch_buf, layout.merged, vw.bufFor(vw.proj_in_w), vw.proj_in_w.off, null, 0, null, 0, &scratch_buf, layout.mid_proj, @intCast(n_vis_toks), @intCast(PH), @intCast(MG));
            enc.memoryBarrier();
            try kernels.encodeLinear(&enc, &scratch_buf, layout.mid_proj, vw.bufFor(vw.proj_out_w), vw.proj_out_w.off, null, 0, null, 0, &out_buf, 0, @intCast(n_vis_toks), @intCast(TH), @intCast(PH), 0.0);
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "vision");
    }

    const result = try allocator.alloc(f32, n_vis_toks * TH);
    @memcpy(result, try out_buf.asSliceConst(f32));
    return result;
}

/// Runs the Metal 4 `inkling2_vision` ViT backbone + 2x2 merger + 2-layer GELU projector.
/// Uses the single-CB GPU path automatically when Wave-3 vision kernels are present.
pub fn encodeImage(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const Inkling2KernelLib,
    vw: *const VisionWeights,
    cfg: VisionConfig,
    img: *const PreprocessedImage,
) ![]f32 {
    if (kernels.vision_rgba_to_patches_f32 != null and
        kernels.vision_add_cls_pos != null and
        kernels.vision_spatial_merge != null)
    {
        var enc = try VisionEncoder.init(allocator, device, kernels, vw, cfg);
        defer enc.deinit();
        const out = try enc.encodePreprocessed(allocator, img);
        return out.embeds;
    }
    return encodeImageFallback(allocator, device, kernels, vw, cfg, img.rgba, img.grid_h, img.grid_w);
}

test "vision: computeGridDims and preprocessImage preserve native 40px tiling and cap huge images" {
    const cfg = VisionConfig{};
    const M = cfg.adapter_merge_size;

    // 1024x1024 -> padded to 1040x1040 -> 52x52 native patches -> 676 visual tokens (exact Inkling2ImageProcessor parity)
    const d1024 = computeGridDims(1024, 1024, cfg);
    try std.testing.expect(!d1024.needs_resize);
    try std.testing.expectEqual(@as(u32, 1040), d1024.dst_w);
    try std.testing.expectEqual(@as(u32, 1040), d1024.dst_h);
    try std.testing.expectEqual(@as(usize, 52), d1024.grid_h);
    try std.testing.expectEqual(@as(usize, 52), d1024.grid_w);
    try std.testing.expectEqual(@as(usize, 676), (d1024.grid_h / M) * (d1024.grid_w / M));

    // 512x512 -> padded to 520x520 -> 26x26 patches -> 169 visual tokens
    const d512 = computeGridDims(512, 512, cfg);
    try std.testing.expect(!d512.needs_resize);
    try std.testing.expectEqual(@as(u32, 520), d512.dst_w);
    try std.testing.expectEqual(@as(usize, 169), (d512.grid_h / M) * (d512.grid_w / M));

    // 1920x1080 -> exact multiple of 40px -> 54x96 patches -> 1296 visual tokens, no resize
    const d1080p = computeGridDims(1920, 1080, cfg);
    try std.testing.expect(!d1080p.needs_resize);
    try std.testing.expectEqual(@as(u32, 1920), d1080p.dst_w);
    try std.testing.expectEqual(@as(u32, 1080), d1080p.dst_h);
    try std.testing.expectEqual(@as(usize, 1296), (d1080p.grid_h / M) * (d1080p.grid_w / M));

    // 4096x4096 exceeds MAX_NATIVE_PATCHES (16384 -> 4096 visual tokens) -> aspect-preserving downscale
    const d4k = computeGridDims(4096, 4096, cfg);
    try std.testing.expect(d4k.needs_resize);
    try std.testing.expect(d4k.grid_h * d4k.grid_w <= MAX_NATIVE_PATCHES);
    try std.testing.expectEqual(@as(usize, 4096), (d4k.grid_h / M) * (d4k.grid_w / M));

    // Verify right/bottom zero-padding leaves original pixels untouched and pads edges with 0 (normalizes to -1.0)
    const alloc = std.testing.allocator;
    const src_w: u32 = 42;
    const src_h: u32 = 41;
    const src_buf = try alloc.alloc(u8, src_w * src_h * 4);
    defer alloc.free(src_buf);
    @memset(src_buf, 200);
    var pre = try preprocessImage(alloc, .{ .width = src_w, .height = src_h, .rgba_pixels = src_buf }, cfg);
    defer pre.deinit();
    try std.testing.expectEqual(@as(usize, 4), pre.grid_w);
    try std.testing.expectEqual(@as(usize, 4), pre.grid_h);
    try std.testing.expectEqual(@as(usize, 4), pre.numVisualTokens(M));
    // Original pixel at (41, 40) preserved verbatim
    const dst_w: usize = 80;
    const orig_off = (40 * dst_w + 41) * 4;
    try std.testing.expectEqual(@as(u8, 200), pre.rgba[orig_off]);
    // Right pad at (42, 40) and bottom pad at (0, 41) are zeroed
    try std.testing.expectEqual(@as(u8, 0), pre.rgba[(40 * dst_w + 42) * 4]);
    try std.testing.expectEqual(@as(u8, 0), pre.rgba[(41 * dst_w + 0) * 4]);
}
