const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const vision_io = @import("../vision/image_io.zig");
const config_mod = @import("config.zig");
const metal_kernels = @import("metal_kernels.zig");
const metal_weights = @import("metal_weights.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MuseConfig = config_mod.MuseConfig;
const MuseVisionConfig = config_mod.MuseVisionConfig;
const MuseKernelLib = metal_kernels.MuseKernelLib;
const MuseMetalWeights = metal_weights.MuseMetalWeights;
const RgbaImageView = vision_io.RgbaImageView;

pub const MUSE_IMAGE_MEAN: [3]f32 = .{ 0.5, 0.5, 0.5 };
pub const MUSE_IMAGE_STD: [3]f32 = .{ 0.5, 0.5, 0.5 };

pub const MuseResizeResult = struct {
    height: u32,
    width: u32,
};

/// Aspect-ratio-preserving resize aligned to `factor = patch_size * merge_size` (28px),
/// bounded by `max_image_tokens` merged tokens (`(h/28) * (w/28) <= max_image_tokens`).
pub fn smartResizeMuse(
    height: u32,
    width: u32,
    vcfg: *const MuseVisionConfig,
) !MuseResizeResult {
    if (height == 0 or width == 0) return error.InvalidImageDimensions;
    const factor = vcfg.spatialFactor();
    const fac_f: f64 = @floatFromInt(factor);
    const max_tokens = vcfg.max_image_tokens;
    const max_pixels: f64 = @floatFromInt(max_tokens * factor * factor);

    const h_f: f64 = @floatFromInt(height);
    const w_f: f64 = @floatFromInt(width);
    var h_bar: usize = @max(factor, @as(usize, @intFromFloat(@round(h_f / fac_f))) * factor);
    var w_bar: usize = @max(factor, @as(usize, @intFromFloat(@round(w_f / fac_f))) * factor);

    if (@as(f64, @floatFromInt(h_bar * w_bar)) > max_pixels) {
        const beta = @sqrt((h_f * w_f) / max_pixels);
        const hs: usize = @intFromFloat(@floor(h_f / beta / fac_f));
        const ws: usize = @intFromFloat(@floor(w_f / beta / fac_f));
        h_bar = @max(factor, hs * factor);
        w_bar = @max(factor, ws * factor);
        // Ensure strict bound after rounding
        while ((h_bar / factor) * (w_bar / factor) > max_tokens) {
            if (h_bar >= w_bar and h_bar > factor) {
                h_bar -= factor;
            } else if (w_bar > factor) {
                w_bar -= factor;
            } else {
                break;
            }
        }
    }

    return .{
        .height = @intCast(h_bar),
        .width = @intCast(w_bar),
    };
}

pub const MusePreprocessedImage = struct {
    allocator: std.mem.Allocator,
    /// `[gh * gw, patch_temporal * 3 * patch_size * patch_size]` in row-major `(r, c)` order,
    /// each patch flattened as `[t, ch, py, px]` (static images duplicated along `t = 0..patch_temporal-1`).
    patches: []f32,
    resized_height: u32,
    resized_width: u32,
    gh: usize,
    gw: usize,
    gh_merged: usize,
    gw_merged: usize,
    num_patches: usize,
    num_tokens: usize,
    patch_in: usize,

    pub fn deinit(self: *MusePreprocessedImage) void {
        if (self.patches.len > 0) self.allocator.free(self.patches);
        self.patches = &.{};
    }
};

/// Preprocesses an RGBA8 image into Muse Glimmer 1.5 patches (`[gh*gw, 1176]` with `t=2` duplication).
pub fn preprocessImageForMuse(
    allocator: std.mem.Allocator,
    src: RgbaImageView,
    vcfg: *const MuseVisionConfig,
) !MusePreprocessedImage {
    try src.validate();
    const target = try smartResizeMuse(src.height, src.width, vcfg);

    var resized_owned: ?vision_io.RgbaImage = null;
    defer if (resized_owned) |*img| img.deinit();

    const img_view: RgbaImageView = if (src.width == target.width and src.height == target.height)
        src
    else blk: {
        resized_owned = try vision_io.resizeRgba8Bilinear(allocator, src, target.width, target.height);
        break :blk resized_owned.?.view();
    };

    return extractPatchesDirect(allocator, img_view, vcfg);
}

pub fn preprocessImageBytesForMuse(
    allocator: std.mem.Allocator,
    data: []const u8,
    vcfg: *const MuseVisionConfig,
) !MusePreprocessedImage {
    var decoded = try vision_io.decodeMemory(data, 4096);
    defer decoded.deinit();
    return preprocessImageForMuse(allocator, decoded.view(), vcfg);
}

pub fn preprocessImageFileForMuse(
    allocator: std.mem.Allocator,
    path: []const u8,
    vcfg: *const MuseVisionConfig,
) !MusePreprocessedImage {
    var decoded = try vision_io.decodeFile(path, 4096);
    defer decoded.deinit();
    return preprocessImageForMuse(allocator, decoded.view(), vcfg);
}

pub fn extractPatchesDirect(
    allocator: std.mem.Allocator,
    img: RgbaImageView,
    vcfg: *const MuseVisionConfig,
) !MusePreprocessedImage {
    try img.validate();
    const p = vcfg.patch_size;
    const tp = vcfg.patch_temporal;
    const m = vcfg.merge_size;
    const factor = p * m;
    const h: usize = img.height;
    const w: usize = img.width;
    if (h < factor or w < factor or (h % factor) != 0 or (w % factor) != 0) {
        return error.InvalidImageDimensions;
    }

    const gh = h / p;
    const gw = w / p;
    const gh_m = gh / m;
    const gw_m = gw / m;
    const num_patches = gh * gw;
    const num_tokens = gh_m * gw_m;
    const patch_in = vcfg.patchInputDim();

    const patches = try allocator.alloc(f32, num_patches * patch_in);
    errdefer allocator.free(patches);

    var lut: [3][256]f32 = undefined;
    for (0..3) |ch| {
        const mean_c = MUSE_IMAGE_MEAN[ch];
        const inv_std_c = 1.0 / MUSE_IMAGE_STD[ch];
        for (0..256) |v| {
            lut[ch][v] = (@as(f32, @floatFromInt(v)) / 255.0 - mean_c) * inv_std_c;
        }
    }

    const p2 = p * p;
    const c_p2 = 3 * p2;
    for (0..gh) |pr| {
        for (0..gw) |pc| {
            const dst = patches[(pr * gw + pc) * patch_in ..][0..patch_in];
            for (0..p) |py| {
                const row_y = pr * p + py;
                const row_ptr = img.rgba_pixels[row_y * @as(usize, img.width) * 4 ..];
                for (0..p) |px| {
                    const col_x = pc * p + px;
                    const rgba = row_ptr[col_x * 4 ..][0..4];
                    const spatial_idx = py * p + px;
                    const r_val = lut[0][rgba[0]];
                    const g_val = lut[1][rgba[1]];
                    const b_val = lut[2][rgba[2]];
                    for (0..tp) |t| {
                        const t_base = t * c_p2;
                        dst[t_base + 0 * p2 + spatial_idx] = r_val;
                        dst[t_base + 1 * p2 + spatial_idx] = g_val;
                        dst[t_base + 2 * p2 + spatial_idx] = b_val;
                    }
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .patches = patches,
        .resized_height = img.height,
        .resized_width = img.width,
        .gh = gh,
        .gw = gw,
        .gh_merged = gh_m,
        .gw_merged = gw_m,
        .num_patches = num_patches,
        .num_tokens = num_tokens,
        .patch_in = patch_in,
    };
}

/// Persistent per-session Vision Tower GPU scratch buffers reused across images
/// (eliminating 15 Metal buffer alloc/deallocs per image).
pub const MuseVisionScratch = struct {
    cap_patches: usize = 0,
    cap_tokens: usize = 0,
    cap_patch_in: usize = 0,
    patch_buf: ?Buffer = null,
    h_buf: ?Buffer = null,
    norm_buf: ?Buffer = null,
    q_buf: ?Buffer = null,
    k_buf: ?Buffer = null,
    v_buf: ?Buffer = null,
    attn_buf: ?Buffer = null,
    proj_buf: ?Buffer = null,
    mlp_buf: ?Buffer = null,
    x_rot_buf: ?Buffer = null,
    x_i8_buf: ?Buffer = null,
    x_sc_buf: ?Buffer = null,
    shuf_buf: ?Buffer = null,
    a1_buf: ?Buffer = null,
    a2_buf: ?Buffer = null,
    out_buf: ?Buffer = null,

    pub fn deinit(self: *MuseVisionScratch) void {
        if (self.out_buf) |*b| b.deinit();
        if (self.a2_buf) |*b| b.deinit();
        if (self.a1_buf) |*b| b.deinit();
        if (self.shuf_buf) |*b| b.deinit();
        if (self.x_sc_buf) |*b| b.deinit();
        if (self.x_i8_buf) |*b| b.deinit();
        if (self.x_rot_buf) |*b| b.deinit();
        if (self.mlp_buf) |*b| b.deinit();
        if (self.proj_buf) |*b| b.deinit();
        if (self.attn_buf) |*b| b.deinit();
        if (self.v_buf) |*b| b.deinit();
        if (self.k_buf) |*b| b.deinit();
        if (self.q_buf) |*b| b.deinit();
        if (self.norm_buf) |*b| b.deinit();
        if (self.h_buf) |*b| b.deinit();
        if (self.patch_buf) |*b| b.deinit();
        self.* = .{};
    }

    pub fn ensureCapacity(
        self: *MuseVisionScratch,
        device: *Device,
        cfg: *const MuseConfig,
        n_patches: usize,
        n_tokens: usize,
        patch_in: usize,
    ) !void {
        if (self.patch_buf != null and n_patches <= self.cap_patches and n_tokens <= self.cap_tokens and patch_in <= self.cap_patch_in) {
            return;
        }
        const new_p = @max(self.cap_patches, n_patches);
        const new_t = @max(self.cap_tokens, n_tokens);
        const new_pin = @max(self.cap_patch_in, patch_in);
        const vc = cfg.vision_config;
        const dv = vc.hidden_size;
        const dff_v = vc.intermediate_size;
        const max_k = @max(dff_v, @max(vc.out_hidden_size, vc.projector_hidden_size));

        self.deinit();

        var patch_buf = try device.allocShared(new_p * new_pin * @sizeOf(f32));
        errdefer patch_buf.deinit();
        var h_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer h_buf.deinit();
        var norm_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer norm_buf.deinit();
        var q_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer q_buf.deinit();
        var k_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer attn_buf.deinit();
        var proj_buf = try device.allocPrivate(new_p * dv * @sizeOf(f32));
        errdefer proj_buf.deinit();
        var mlp_buf = try device.allocPrivate(new_p * dff_v * @sizeOf(f32));
        errdefer mlp_buf.deinit();
        var x_rot_buf = try device.allocPrivate(new_p * max_k * @sizeOf(f32));
        errdefer x_rot_buf.deinit();
        var x_i8_buf = try device.allocPrivate(new_p * max_k * @sizeOf(i8));
        errdefer x_i8_buf.deinit();
        var x_sc_buf = try device.allocPrivate(new_p * @sizeOf(f32));
        errdefer x_sc_buf.deinit();
        var shuf_buf = try device.allocPrivate(new_t * vc.out_hidden_size * @sizeOf(f32));
        errdefer shuf_buf.deinit();
        var a1_buf = try device.allocPrivate(new_t * vc.projector_hidden_size * @sizeOf(f32));
        errdefer a1_buf.deinit();
        var a2_buf = try device.allocPrivate(new_t * vc.projector_hidden_size * @sizeOf(f32));
        errdefer a2_buf.deinit();
        const out_buf = try device.allocShared(new_t * cfg.hidden_size * @sizeOf(f32));

        self.* = .{
            .cap_patches = new_p,
            .cap_tokens = new_t,
            .cap_patch_in = new_pin,
            .patch_buf = patch_buf,
            .h_buf = h_buf,
            .norm_buf = norm_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_buf = attn_buf,
            .proj_buf = proj_buf,
            .mlp_buf = mlp_buf,
            .x_rot_buf = x_rot_buf,
            .x_i8_buf = x_i8_buf,
            .x_sc_buf = x_sc_buf,
            .shuf_buf = shuf_buf,
            .a1_buf = a1_buf,
            .a2_buf = a2_buf,
            .out_buf = out_buf,
        };
    }
};

fn encodeVisionLinearW8A8(
    muse_k: *const MuseKernelLib,
    int8_k: *const Int8KernelLib,
    enc: *metal.ComputeEncoder,
    x_i8: BufferSlice,
    x_sc: BufferSlice,
    w_i8: BufferSlice,
    w_sc: BufferSlice,
    bias: ?BufferSlice,
    out_f32: BufferSlice,
    m: usize,
    n: usize,
    k: usize,
) core.MetalError!void {
    if (m >= 512 and (k % 128) == 0 and muse_k.hasW8A8Prefill128x128Sg8()) {
        return muse_k.encodeMatmulI8W8A8PcPrefill128x128Sg8(enc, x_i8, x_sc, w_i8, w_sc, bias, out_f32, m, n, k);
    }
    return int8_k.encodeMatmulI8W8A8Pc(enc, x_i8, x_sc, w_i8, w_sc, bias, out_f32, m, n, k);
}

fn encodeVisionLinearStacked3W8A8(
    muse_k: *const MuseKernelLib,
    int8_k: *const Int8KernelLib,
    enc: *metal.ComputeEncoder,
    x_i8: BufferSlice,
    x_sc: BufferSlice,
    bank: *const metal_weights.StackedHint8Bank,
    out0: BufferSlice,
    out1: BufferSlice,
    out2: BufferSlice,
    m: usize,
    k: usize,
) core.MetalError!void {
    if (m >= 512 and (k % 128) == 0 and muse_k.hasW8A8Prefill128x128Sg8()) {
        return muse_k.encodeMatmulI8W8A8PcPrefillStacked4128x128Sg8(
            enc,
            x_i8,
            x_sc,
            bank.weightsSlice(),
            bank.scalesSlice(),
            out0,
            out1,
            out2,
            null,
            m,
            k,
            3,
            bank.slice_rows,
            bank.scale_elem_offsets,
            false,
        );
    }
    return int8_k.encodeMatmulI8W8A8PcStacked4(
        enc,
        x_i8,
        x_sc,
        bank.weightsSlice(),
        bank.scalesSlice(),
        out0,
        out1,
        out2,
        null,
        m,
        k,
        3,
        bank.slice_rows,
        bank.scale_elem_offsets,
        false,
    );
}

/// Encodes an image into `out_embeds_slice` using persistent reusable `scratch` buffers.
pub fn encodeImageMetalInto(
    device: *Device,
    muse_k: *const MuseKernelLib,
    int8_k: *const Int8KernelLib,
    weights: *const MuseMetalWeights,
    pre: *const MusePreprocessedImage,
    scratch: *MuseVisionScratch,
    out_embeds: BufferSlice,
) !void {
    const vw = &(weights.vision orelse return error.InvalidConfig);
    const cfg = &weights.config;
    const vc = cfg.vision_config;
    const dv = vc.hidden_size;
    const dff_v = vc.intermediate_size;
    const n_patches = pre.num_patches;
    const n_tokens = pre.num_tokens;

    try scratch.ensureCapacity(device, cfg, n_patches, n_tokens, pre.patch_in);
    const patch_buf = &scratch.patch_buf.?;
    const patch_dst = try patch_buf.asSliceMut(f32);
    @memcpy(patch_dst[0..pre.patches.len], pre.patches);

    const h_s = BufferSlice.whole(&scratch.h_buf.?);
    const norm_s = BufferSlice.whole(&scratch.norm_buf.?);
    const q_s = BufferSlice.whole(&scratch.q_buf.?);
    const k_s = BufferSlice.whole(&scratch.k_buf.?);
    const v_s = BufferSlice.whole(&scratch.v_buf.?);
    const attn_s = BufferSlice.whole(&scratch.attn_buf.?);
    const proj_s = BufferSlice.whole(&scratch.proj_buf.?);
    const mlp_s = BufferSlice.whole(&scratch.mlp_buf.?);
    const x_rot_s = BufferSlice.whole(&scratch.x_rot_buf.?);
    const x_i8_s = BufferSlice.whole(&scratch.x_i8_buf.?);
    const x_sc_s = BufferSlice.whole(&scratch.x_sc_buf.?);
    const shuf_s = BufferSlice.whole(&scratch.shuf_buf.?);
    const a1_s = BufferSlice.whole(&scratch.a1_buf.?);
    const a2_s = BufferSlice.whole(&scratch.a2_buf.?);

    var cb = try device.beginCommandBuffer();
    defer cb.deinit();
    var enc = try cb.beginComputeEncoderConcurrent();

    // 1. Coalesced 2D-tiled Patch Embedding GEMM + bilinear ij pos_embed + ln_pre
    try muse_k.encodeVisionPatchPosLnTiled(
        &enc,
        BufferSlice.whole(patch_buf),
        BufferSlice.whole(&vw.patch_embedding),
        BufferSlice.whole(&vw.position_embedding_table),
        BufferSlice.whole(&vw.ln_pre_w),
        BufferSlice.whole(&vw.ln_pre_b),
        h_s,
        n_patches,
        pre.patch_in,
        dv,
        pre.gh,
        pre.gw,
        vc.pos_emb_height,
        vc.pos_emb_width,
        vc.use_ij_pos_encoding,
        vc.layer_norm_eps,
    );
    enc.memoryBarrier();

    const use_vis_nax = (n_patches > 1 and int8_k.hasW8A8PcNax());
    const can_fuse_ln = (use_vis_nax and muse_k.canFuseVisionLnFwht(dv));
    const can_fuse_gelu = (use_vis_nax and muse_k.canFuseVisionGeluFwht(dff_v));
    const use_tok_nax = (n_tokens > 1 and int8_k.hasW8A8PcNax());
    const can_fuse_adapter_gelu = (use_tok_nax and muse_k.canFuseVisionGeluFwht(vc.projector_hidden_size));

    // 2. 50 Vision Transformer blocks (stacked QKV = 50 dispatches instead of 150!)
    if (can_fuse_ln and vw.layers.len > 0) {
        const vl0 = &vw.layers[0];
        try muse_k.encodeVisionLnFwhtI8Pc(
            &enc,
            h_s,
            BufferSlice.whole(&vl0.norm1_w),
            BufferSlice.whole(&vl0.norm1_b),
            x_i8_s,
            x_sc_s,
            n_patches,
            dv,
            vc.layer_norm_eps,
            vl0.qkv_bank.seed,
        );
        enc.memoryBarrier();
    }

    for (vw.layers, 0..) |*vl, vli| {
        if (can_fuse_ln) {
            try encodeVisionLinearStacked3W8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, &vl.qkv_bank, q_s, k_s, v_s, n_patches, dv);
        } else {
            try muse_k.encodeVisionLayerNorm(
                &enc,
                h_s,
                BufferSlice.whole(&vl.norm1_w),
                BufferSlice.whole(&vl.norm1_b),
                norm_s,
                n_patches,
                dv,
                vc.layer_norm_eps,
            );
            enc.memoryBarrier();
            if (use_vis_nax) {
                try int8_k.encodeFwhtQuantizeI8Pc(&enc, norm_s, x_i8_s, x_sc_s, n_patches, dv, vl.qkv_bank.seed);
                enc.memoryBarrier();
                try encodeVisionLinearStacked3W8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, &vl.qkv_bank, q_s, k_s, v_s, n_patches, dv);
            } else {
                try int8_k.encodeRotateHint8B256(&enc, norm_s, x_rot_s, n_patches, dv, vl.qkv_bank.seed);
                enc.memoryBarrier();
                try int8_k.encodeGemvHint8PcPreRotatedStacked(
                    &enc,
                    x_rot_s,
                    vl.qkv_bank.weightsSlice(),
                    vl.qkv_bank.scalesSlice(),
                    q_s,
                    k_s,
                    v_s,
                    null,
                    n_patches,
                    dv,
                    3,
                    vl.qkv_bank.slice_rows,
                    vl.qkv_bank.scale_elem_offsets,
                    false,
                );
            }
        }
        enc.memoryBarrier();

        try muse_k.encodeVisionQkvBias2dRope(
            &enc,
            q_s,
            k_s,
            v_s,
            BufferSlice.whole(&vl.q_bias),
            BufferSlice.whole(&vl.k_bias),
            BufferSlice.whole(&vl.v_bias),
            n_patches,
            pre.gw,
            vc.num_attention_heads,
            vc.headDim(),
            vc.rope_theta,
        );
        enc.memoryBarrier();

        try muse_k.encodeVisionSdpa(
            &enc,
            q_s,
            k_s,
            v_s,
            attn_s,
            n_patches,
            pre.gh,
            pre.gw,
            vc.num_attention_heads,
            vc.headDim(),
            vc.windowPatches(),
            vc.layerType(vli) == .window_attention,
        );
        enc.memoryBarrier();

        if (use_vis_nax) {
            try int8_k.encodeFwhtQuantizeI8Pc(&enc, attn_s, x_i8_s, x_sc_s, n_patches, dv, vl.o_proj.seed);
            enc.memoryBarrier();
            try encodeVisionLinearW8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, vl.o_proj.weightsSlice(), vl.o_proj.scalesSlice(), BufferSlice.whole(&vl.o_bias), proj_s, n_patches, dv, dv);
        } else {
            try int8_k.encodeLinearHint8PcWithScratch(&enc, attn_s, x_rot_s, x_i8_s, x_sc_s, vl.o_proj.weightsSlice(), vl.o_proj.scalesSlice(), BufferSlice.whole(&vl.o_bias), proj_s, n_patches, dv, dv, vl.o_proj.seed);
        }
        enc.memoryBarrier();

        if (can_fuse_ln) {
            try muse_k.encodeVisionAddLnFwhtI8Pc(
                &enc,
                h_s,
                proj_s,
                BufferSlice.whole(&vl.norm2_w),
                BufferSlice.whole(&vl.norm2_b),
                x_i8_s,
                x_sc_s,
                n_patches,
                dv,
                vc.layer_norm_eps,
                vl.fc1.seed,
            );
            enc.memoryBarrier();
            try encodeVisionLinearW8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, vl.fc1.weightsSlice(), vl.fc1.scalesSlice(), BufferSlice.whole(&vl.fc1_bias), mlp_s, n_patches, dff_v, dv);
        } else {
            try muse_k.encodeAddInplace(&enc, h_s, proj_s, n_patches * dv);
            enc.memoryBarrier();
            try muse_k.encodeVisionLayerNorm(
                &enc,
                h_s,
                BufferSlice.whole(&vl.norm2_w),
                BufferSlice.whole(&vl.norm2_b),
                norm_s,
                n_patches,
                dv,
                vc.layer_norm_eps,
            );
            enc.memoryBarrier();
            try int8_k.encodeLinearHint8PcWithScratch(&enc, norm_s, x_rot_s, x_i8_s, x_sc_s, vl.fc1.weightsSlice(), vl.fc1.scalesSlice(), BufferSlice.whole(&vl.fc1_bias), mlp_s, n_patches, dff_v, dv, vl.fc1.seed);
        }
        enc.memoryBarrier();

        if (can_fuse_gelu) {
            try muse_k.encodeVisionGeluFwhtI8Pc(&enc, mlp_s, x_i8_s, x_sc_s, n_patches, dff_v, vl.fc2.seed);
            enc.memoryBarrier();
            try encodeVisionLinearW8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, vl.fc2.weightsSlice(), vl.fc2.scalesSlice(), BufferSlice.whole(&vl.fc2_bias), proj_s, n_patches, dv, dff_v);
        } else {
            try muse_k.encodeVisionGeluExact(&enc, mlp_s, n_patches * dff_v);
            enc.memoryBarrier();
            try int8_k.encodeLinearHint8PcWithScratch(&enc, mlp_s, x_rot_s, x_i8_s, x_sc_s, vl.fc2.weightsSlice(), vl.fc2.scalesSlice(), BufferSlice.whole(&vl.fc2_bias), proj_s, n_patches, dv, dff_v, vl.fc2.seed);
        }
        enc.memoryBarrier();

        if (can_fuse_ln and vli + 1 < vw.layers.len) {
            const next_vl = &vw.layers[vli + 1];
            try muse_k.encodeVisionAddLnFwhtI8Pc(
                &enc,
                h_s,
                proj_s,
                BufferSlice.whole(&next_vl.norm1_w),
                BufferSlice.whole(&next_vl.norm1_b),
                x_i8_s,
                x_sc_s,
                n_patches,
                dv,
                vc.layer_norm_eps,
                next_vl.qkv_bank.seed,
            );
        } else {
            try muse_k.encodeAddInplace(&enc, h_s, proj_s, n_patches * dv);
        }
        enc.memoryBarrier();
    }

    // 3. ln_post
    try muse_k.encodeVisionLayerNorm(
        &enc,
        h_s,
        BufferSlice.whole(&vw.ln_post_w),
        BufferSlice.whole(&vw.ln_post_b),
        h_s,
        n_patches,
        dv,
        vc.layer_norm_eps,
    );
    enc.memoryBarrier();

    // 4. Pixel shuffle (`merge_size = 2`)
    try muse_k.encodeVisionPixelShuffle(
        &enc,
        h_s,
        shuf_s,
        pre.gh_merged,
        pre.gw_merged,
        pre.gw,
        dv,
        vc.merge_size,
    );
    enc.memoryBarrier();

    // 5. Vision Adapter: gelu(fc2(gelu(fc1(x)))) using fused GELU+FWHT+I8-PC when eligible
    if (use_tok_nax) {
        try int8_k.encodeFwhtQuantizeI8Pc(&enc, shuf_s, x_i8_s, x_sc_s, n_tokens, vc.out_hidden_size, vw.adapter_fc1.seed);
        enc.memoryBarrier();
        try encodeVisionLinearW8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, vw.adapter_fc1.weightsSlice(), vw.adapter_fc1.scalesSlice(), null, a1_s, n_tokens, vc.projector_hidden_size, vc.out_hidden_size);
    } else {
        try int8_k.encodeLinearHint8PcWithScratch(&enc, shuf_s, x_rot_s, x_i8_s, x_sc_s, vw.adapter_fc1.weightsSlice(), vw.adapter_fc1.scalesSlice(), null, a1_s, n_tokens, vc.projector_hidden_size, vc.out_hidden_size, vw.adapter_fc1.seed);
    }
    enc.memoryBarrier();

    if (can_fuse_adapter_gelu) {
        try muse_k.encodeVisionGeluFwhtI8Pc(&enc, a1_s, x_i8_s, x_sc_s, n_tokens, vc.projector_hidden_size, vw.adapter_fc2.seed);
        enc.memoryBarrier();
        try encodeVisionLinearW8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, vw.adapter_fc2.weightsSlice(), vw.adapter_fc2.scalesSlice(), null, a2_s, n_tokens, vc.projector_hidden_size, vc.projector_hidden_size);
        enc.memoryBarrier();

        try muse_k.encodeVisionGeluFwhtI8Pc(&enc, a2_s, x_i8_s, x_sc_s, n_tokens, vc.projector_hidden_size, vw.vision_projection.seed);
        enc.memoryBarrier();
        try encodeVisionLinearW8A8(muse_k, int8_k, &enc, x_i8_s, x_sc_s, vw.vision_projection.weightsSlice(), vw.vision_projection.scalesSlice(), null, out_embeds, n_tokens, cfg.hidden_size, vc.projector_hidden_size);
    } else {
        try muse_k.encodeVisionGeluExact(&enc, a1_s, n_tokens * vc.projector_hidden_size);
        enc.memoryBarrier();
        try int8_k.encodeLinearHint8PcWithScratch(&enc, a1_s, x_rot_s, x_i8_s, x_sc_s, vw.adapter_fc2.weightsSlice(), vw.adapter_fc2.scalesSlice(), null, a2_s, n_tokens, vc.projector_hidden_size, vc.projector_hidden_size, vw.adapter_fc2.seed);
        enc.memoryBarrier();
        try muse_k.encodeVisionGeluExact(&enc, a2_s, n_tokens * vc.projector_hidden_size);
        enc.memoryBarrier();
        try int8_k.encodeLinearHint8PcWithScratch(&enc, a2_s, x_rot_s, x_i8_s, x_sc_s, vw.vision_projection.weightsSlice(), vw.vision_projection.scalesSlice(), null, out_embeds, n_tokens, cfg.hidden_size, vc.projector_hidden_size, vw.vision_projection.seed);
    }
    enc.memoryBarrier();

    // 6. perception_emb_norm
    try muse_k.encodeScalelessRmsNorm(&enc, out_embeds, n_tokens, cfg.hidden_size, cfg.rms_norm_eps);

    enc.end();
    _ = try cb.commitAndWait(null, "muse_vision");
}

/// Executes the full Muse Glimmer 1.5 Vision Tower + Vision Adapter + Vision Projection +
/// `perception_emb_norm` on Apple Silicon Metal 4 (using HINT8-PC / M5 NAX W8A8 linears).
/// Returns a device-shared `Buffer` containing `[pre.num_tokens, cfg.hidden_size]` FP32 embeddings.
pub fn encodeImageMetal(
    device: *Device,
    muse_k: *const MuseKernelLib,
    int8_k: *const Int8KernelLib,
    weights: *const MuseMetalWeights,
    pre: *const MusePreprocessedImage,
) !Buffer {
    var scratch = MuseVisionScratch{};
    defer scratch.deinit();
    var out_embeds = try device.allocShared(pre.num_tokens * weights.config.hidden_size * @sizeOf(f32));
    errdefer out_embeds.deinit();
    try encodeImageMetalInto(device, muse_k, int8_k, weights, pre, &scratch, BufferSlice.whole(&out_embeds));
    return out_embeds;
}
