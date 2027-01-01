// SPDX-License-Identifier: Apache-2.0
//! Upstream `davidtai/turbonax` composable Metal 4.0 kernel integration and
//! HINT2 / HINT3–HINT6 + NGRAM-HINT4 (`L4G16M8-B128F-V2`) format support for Refract.
//!
//! Consumes the pinned Quickpack dependency (`.quickpack/kernels/turbonax`) verbatim:
//! - Re-exports upstream `turbonax_*` kernel-group modules and single-owner format facts.
//! - Loads the build-time AOT `turbonax_fused.metallib` compiled directly from upstream
//!   `turbonax-fusion-gen` Metal 4.0 shaders.
//! - Provides 0-ULP host reference encoders/decoders and fail-closed `config.json` pack
//!   metadata validation for HINT2, HINT3–HINT6, HINT8, and NGRAM-HINT4 (`76 B/row`).

const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

pub const qs = @import("quicksilver");
pub const nax_int8 = @import("turbonax_nax_int8");
pub const dense_int8 = @import("turbonax_dense_int8");
pub const qsa = @import("turbonax_qsa");
pub const gdn = @import("turbonax_gdn");
pub const hc = @import("turbonax_hc");
pub const quant = @import("turbonax_quant");
pub const pack = @import("turbonax_pack");
pub const dflash2 = @import("turbonax_dflash2");
pub const nax_bf16 = @import("turbonax_nax_bf16");
pub const gemm_gather = @import("turbonax_gemm_gather");
pub const attn = @import("turbonax_attn");
pub const manifest = @import("turbonax_manifest");

const Device = metal.Device;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BufferSlice = metal.BufferSlice;
const BytesBinding = metal.BytesBinding;
const MetalError = core.MetalError;

/// Build-time AOT Metal 4.0 library compiled verbatim from upstream `davidtai/turbonax` KGDAG shaders.
pub const TURBONAX_FUSED_METALLIB_BYTES: []const u8 = @embedFile("turbonax_fused_metallib");

pub const NGRAM_HINT4_FORMAT_ID: []const u8 = "L4G16M8-B128F-V2";
pub const NGRAM_HINT4_TABLE_ID: []const u8 = "halfbits-s384-o192-ns16-nd16-b13-d18-abs";
pub const NGRAM_HINT4_ROW_BYTES: usize = 76;
pub const NGRAM_HINT4_HEAD_DIM: usize = 128;

pub const HintPackError = error{
    InvalidHintMetadata,
    UnsupportedHintFormat,
    UnsupportedHintLayout,
    UnsupportedHintTable,
    UnsupportedHintScope,
    UnsupportedPleNgramFormat,
    InvalidShape,
};

/// Canonical HINT weight width for dense trunks and routed MoE experts.
/// User-facing names are `HINT2`, `HINT3`, `HINT4`, `HINT5`, `HINT6`, and `HINT8`.
pub const HintWidth = enum(u8) {
    hint8 = 0,
    hint2 = 2,
    hint3 = 3,
    hint4 = 4,
    hint5 = 5,
    hint6 = 6,

    pub fn fromTag(tag: u8) ?HintWidth {
        return switch (tag) {
            0 => .hint8,
            2 => .hint2,
            3 => .hint3,
            4 => .hint4,
            5 => .hint5,
            6 => .hint6,
            else => null,
        };
    }

    /// Clean user-facing display label (`HINT2`, `HINT3`–`HINT6`, `HINT8`).
    pub fn displayName(self: HintWidth) []const u8 {
        return switch (self) {
            .hint8 => "HINT8",
            .hint2 => "HINT2",
            .hint3 => "HINT3",
            .hint4 => "HINT4",
            .hint5 => "HINT5",
            .hint6 => "HINT6",
        };
    }

    /// Maps packed widths (`HINT2`, `HINT3`–`HINT6`) to upstream `turbonax_nax_int8.HintPromptFormat`.
    pub fn toTurboNaxFormat(self: HintWidth) ?nax_int8.HintPromptFormat {
        return switch (self) {
            .hint8 => null,
            .hint2 => .hint2v2_g8m5,
            .hint3 => .hint3v2_s16d16,
            .hint4 => .hint4v2_s16d16,
            .hint5 => .hint5v2_s16d16,
            .hint6 => .hint6v2_s16d16,
        };
    }

    pub fn isPacked(self: HintWidth) bool {
        return self != .hint8;
    }

    pub fn bits(self: HintWidth) u32 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.bits() else 8;
    }

    /// Code bytes per 256-weight block (`32 * bits`).
    pub fn blockBytes(self: HintWidth) u32 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.facts().block_bytes else 256;
    }

    /// Micro-scale selector bytes per 256-weight block (`20` for HINT2 G8M5, `16` for HINT3–HINT6 G16M8, `0` for HINT8).
    pub fn selectorBytesPer256(self: HintWidth) u32 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.facts().m_bytes_per_256 else 0;
    }

    /// Packed weight bytes per row for `k_dim` (`k_dim % 256 == 0`).
    pub fn weightBytesPerRow(self: HintWidth, k_dim: u32) u32 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.weightBytesPerRow(k_dim) else k_dim;
    }

    /// Micro-scale selector bytes per row for `k_dim` (`k_dim % 256 == 0`).
    pub fn mscalesBytesPerRow(self: HintWidth, k_dim: u32) u32 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.msLastDim(k_dim) else 0;
    }

    /// Exact checkpoint `format` wire string required by upstream `config.json`.
    pub fn wireFormatName(self: HintWidth) []const u8 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.facts().format_name else "hint8";
    }

    /// Exact checkpoint 3D expert `layout` wire string.
    pub fn wireExpertLayout(self: HintWidth) []const u8 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.facts().layout_name else "I8-H256-B256F";
    }

    /// Exact checkpoint 2D trunk `layout` wire string (`null` for widths not served as 2D trunks).
    pub fn wireTrunkLayout(self: HintWidth) ?[]const u8 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.facts().trunk_layout_name else "I8-H256-B256F";
    }

    /// Exact formula table identifier from upstream `turbonax` (`null` for HINT8).
    pub fn wireTableName(self: HintWidth) ?[]const u8 {
        return if (self.toTurboNaxFormat()) |fmt| fmt.facts().table_name else null;
    }

    pub fn parseWireFormat(s: []const u8) ?HintWidth {
        if (std.mem.eql(u8, s, "hint8")) return .hint8;
        inline for (.{ HintWidth.hint2, HintWidth.hint3, HintWidth.hint4, HintWidth.hint5, HintWidth.hint6 }) |w| {
            if (std.mem.eql(u8, s, w.wireFormatName())) return w;
        }
        return null;
    }
};

/// On-disk encoding of Qwen4 PLE n-gram tables.
pub const PleNgramFormat = enum(u8) {
    /// Legacy Refract `RFRT v1` Affine-U8 Group-64 (`ple.ngram.{h}.{weight,scales,biases}`).
    affine_u8_g64 = 0,
    /// Upstream `NGRAM-HINT4` (`L4G16M8-B128F-V2`, `76 B/row`: 64B nibbles + 8B u8 selectors + 4B f32 scale).
    ngram_hint4 = 1,

    pub fn fromTag(tag: u8) ?PleNgramFormat {
        return switch (tag) {
            0 => .affine_u8_g64,
            1 => .ngram_hint4,
            else => null,
        };
    }

    pub fn displayName(self: PleNgramFormat) []const u8 {
        return switch (self) {
            .affine_u8_g64 => "Affine-U8-G64",
            .ngram_hint4 => "NGRAM-HINT4",
        };
    }

    pub fn wireFormatName(self: PleNgramFormat) []const u8 {
        return switch (self) {
            .affine_u8_g64 => "affine-u8-g64",
            .ngram_hint4 => NGRAM_HINT4_FORMAT_ID,
        };
    }
};

/// Fail-closed HINT pack metadata parsed from `config.json`.
pub const HintPackMetadata = struct {
    enabled: bool = false,
    trunk_width: HintWidth = .hint8,
    expert_width: HintWidth = .hint8,
    ple_ngram_format: PleNgramFormat = .affine_u8_g64,
    block_size: u32 = 256,
    hadamard: u32 = 256,

    /// Formats a canonical short pack tag such as `HINT8-E4-P4` or `HINT4-E2-P4`.
    pub fn packLabel(self: HintPackMetadata, buf: []u8) []const u8 {
        if (!self.enabled) {
            return if (self.ple_ngram_format == .ngram_hint4) "HINT8-PC+NGRAM-HINT4" else "HINT8-PC";
        }
        const ple_tag: []const u8 = if (self.ple_ngram_format == .ngram_hint4) "-P4" else "";
        return std.fmt.bufPrint(buf, "HINT{d}-E{d}{s}", .{
            self.trunk_width.bits(),
            self.expert_width.bits(),
            ple_tag,
        }) catch "HINT";
    }

    fn validateScopeRecord(
        hint_v2_obj: ?std.json.ObjectMap,
        comptime scope_name: []const u8,
        width: HintWidth,
        allow_hint4_legacy: bool,
    ) HintPackError!void {
        const is_trunk = comptime std.mem.eql(u8, scope_name, "trunk");
        const rec_val = if (hint_v2_obj) |hv| hv.get(scope_name) else null;

        if (!width.isPacked()) {
            // Fail closed: a packed record must never coexist beside `hint8`.
            if (rec_val != null) return error.InvalidHintMetadata;
            return;
        }

        const v = rec_val orelse {
            if (!is_trunk and width == .hint4 and allow_hint4_legacy) return;
            return error.InvalidHintMetadata;
        };
        if (v != .object) return error.InvalidHintMetadata;
        const obj = v.object;

        const want_format = width.wireFormatName();
        const want_layout = if (is_trunk)
            (width.wireTrunkLayout() orelse return error.UnsupportedHintFormat)
        else
            width.wireExpertLayout();
        const want_table = width.wireTableName() orelse return error.UnsupportedHintTable;

        const fmt_v = obj.get("format") orelse return error.InvalidHintMetadata;
        if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, want_format)) return error.UnsupportedHintFormat;

        const lay_v = obj.get("layout") orelse return error.InvalidHintMetadata;
        if (lay_v != .string or !std.mem.eql(u8, lay_v.string, want_layout)) return error.UnsupportedHintLayout;

        const tbl_v = obj.get("table") orelse return error.InvalidHintMetadata;
        if (tbl_v != .string or !std.mem.eql(u8, tbl_v.string, want_table)) return error.UnsupportedHintTable;

        if (obj.get("bits")) |bv| {
            if (bv != .integer or bv.integer != @as(i64, width.bits())) return error.InvalidHintMetadata;
        }
        if (obj.get("packing")) |pv| {
            if (pv != .string or !std.mem.eql(u8, pv.string, "b256-plane")) return error.InvalidHintMetadata;
        }
    }

    /// Parses and validates `hint4l_quant`, `hint_v2`, `hint4_v2`, and `ple_ngram_quant`
    /// from a checkpoint `config.json` root object (fail-closed on any mismatch).
    pub fn parseFromJsonObject(root: std.json.ObjectMap) HintPackError!HintPackMetadata {
        var meta = HintPackMetadata{};

        // 1. Optional `ple_ngram_quant` (`L4G16M8-B128F-V2`, `76 B/row`)
        if (root.get("ple_ngram_quant")) |pv| {
            if (pv != .object) return error.UnsupportedPleNgramFormat;
            const po = pv.object;
            const fmt_v = po.get("format") orelse return error.UnsupportedPleNgramFormat;
            if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, NGRAM_HINT4_FORMAT_ID)) {
                return error.UnsupportedPleNgramFormat;
            }
            const lut_v = po.get("lut") orelse return error.UnsupportedPleNgramFormat;
            if (lut_v != .string or !std.mem.eql(u8, lut_v.string, NGRAM_HINT4_TABLE_ID)) {
                return error.UnsupportedPleNgramFormat;
            }
            if (po.get("row_bytes")) |rb| {
                if (rb != .integer or rb.integer != NGRAM_HINT4_ROW_BYTES) {
                    return error.UnsupportedPleNgramFormat;
                }
            }
            meta.ple_ngram_format = .ngram_hint4;
        }

        // 2. Optional `hint_v2` scope check (refuse unknown scopes fail-closed)
        const hint_v2_obj: ?std.json.ObjectMap = blk: {
            const hv = root.get("hint_v2") orelse break :blk null;
            if (hv != .object) return error.InvalidHintMetadata;
            var it = hv.object.iterator();
            while (it.next()) |kv| {
                const k = kv.key_ptr.*;
                if (!std.mem.eql(u8, k, "experts") and !std.mem.eql(u8, k, "trunk")) {
                    return error.UnsupportedHintScope;
                }
            }
            break :blk hv.object;
        };

        // 3. Optional `hint4_v2` legacy table marker
        var has_hint4_v2 = false;
        if (root.get("hint4_v2")) |h4v| {
            if (h4v != .object) return error.InvalidHintMetadata;
            const tbl = h4v.object.get("table") orelse return error.UnsupportedHintTable;
            if (tbl != .string or !std.mem.eql(u8, tbl.string, NGRAM_HINT4_TABLE_ID)) {
                return error.UnsupportedHintTable;
            }
            has_hint4_v2 = true;
        }

        // 4. `hint4l_quant` or `hint8_quant` section
        const hq_val = root.get("hint4l_quant") orelse root.get("hint8_quant");
        if (hq_val == null) {
            if (hint_v2_obj != null or has_hint4_v2) return error.InvalidHintMetadata;
            return meta;
        }
        if (hq_val.? != .object) return error.InvalidHintMetadata;
        const hq = hq_val.?.object;

        if (hq.get("block_size")) |bs| {
            if (bs != .integer or bs.integer != 256) return error.InvalidHintMetadata;
            meta.block_size = 256;
        }
        if (hq.get("hadamard")) |hd| {
            if (hd != .integer or hd.integer != 256) return error.InvalidHintMetadata;
            meta.hadamard = 256;
        }

        const trunk_w: HintWidth = blk: {
            const tv = hq.get("trunk_format") orelse break :blk .hint8;
            if (tv != .string) return error.UnsupportedHintFormat;
            const parsed = HintWidth.parseWireFormat(tv.string) orelse return error.UnsupportedHintFormat;
            if (parsed.wireTrunkLayout() == null) return error.UnsupportedHintFormat;
            break :blk parsed;
        };

        const expert_w: HintWidth = blk: {
            const ev = hq.get("expert_format") orelse break :blk .hint8;
            if (ev != .string) return error.UnsupportedHintFormat;
            break :blk HintWidth.parseWireFormat(ev.string) orelse return error.UnsupportedHintFormat;
        };

        if (hq.get("trunk_layout")) |tl| {
            const want_tl = trunk_w.wireTrunkLayout() orelse return error.UnsupportedHintLayout;
            if (tl != .string or !std.mem.eql(u8, tl.string, want_tl)) return error.UnsupportedHintLayout;
        }
        if (hq.get("expert_layout")) |el| {
            const want_el = expert_w.wireExpertLayout();
            if (el != .string or !std.mem.eql(u8, el.string, want_el)) return error.UnsupportedHintLayout;
        }

        if (has_hint4_v2 and expert_w != .hint4) return error.InvalidHintMetadata;

        try validateScopeRecord(hint_v2_obj, "trunk", trunk_w, false);
        try validateScopeRecord(hint_v2_obj, "experts", expert_w, has_hint4_v2);

        meta.enabled = true;
        meta.trunk_width = trunk_w;
        meta.expert_width = expert_w;
        return meta;
    }
};

// ============================================================================
// Exact 0-ULP Host Reference Decoders & Encoders (HINT2, HINT3-HINT6, NGRAM-HINT4)
// ============================================================================

/// Exact IEEE-754 round-to-nearest-even (`rint`) matching Metal `metal::rint` bit-for-bit.
pub inline fn rintF32(x: f32) f32 {
    if (@abs(x) >= 8388608.0) return x;
    const fl = @floor(x);
    const frac = x - fl;
    if (frac > 0.5) return fl + 1.0;
    if (frac < 0.5) return fl;
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

/// Exact zero-LUT formula decoder for HINT2 and HINT3–HINT6 matching upstream
/// `groups/nax_int8/kernels/hint4v2_halfbits_decode.qkh.hpp` (`HintV2Params<B>`) to 0 ULP.
pub fn decodeHintLevel(width: HintWidth, sel: u8, code: u8) i8 {
    switch (width) {
        .hint2 => {
            const kScale: f32 = 0x1.77b426p+15;
            const kShift: f32 = 0x1.623c24p+2;
            const c: u16 = code & 0x3;
            const t: u16 = c & 0x1;
            const bits16: u16 = (t * 1792 + 1536) | ((c >> 1) << 15);
            const h: f32 = @floatCast(@as(f16, @bitCast(bits16)));
            const s: f32 = @as(f32, @floatFromInt((sel & 0x3) + 3)) * kScale;
            const d: f32 = @mulAdd(f32, @floatFromInt((sel >> 2) & 0x7), 2.0 * kShift, -7.0 * kShift);
            return @intFromFloat(rintF32(@mulAdd(f32, h, s, d)));
        },
        .hint3 => {
            const kScale: f32 = 0x1.9225a0p+14;
            const kShift: f32 = 0x1.be8cfap+0;
            const c: u16 = code & 0x7;
            const t: u16 = c & 0x3;
            const bits16: u16 = (t * 672 + 320) | ((c >> 2) << 15);
            const h: f32 = @floatCast(@as(f16, @bitCast(bits16)));
            const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 10)) * kScale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * kShift, -15.0 * kShift);
            return @intFromFloat(rintF32(@mulAdd(f32, h, s, d)));
        },
        .hint4 => {
            const kScale: f32 = 0x1.0f06b0p+14;
            const kShift: f32 = 0x1.4a1c1ep+0;
            const c: u16 = code & 0xF;
            const t: u16 = c & 0x7;
            const bits16: u16 = (t * 384 + 192) | ((c >> 3) << 15);
            const h: f32 = @floatCast(@as(f16, @bitCast(bits16)));
            const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 13)) * kScale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * kShift, -15.0 * kShift);
            return @intFromFloat(rintF32(@mulAdd(f32, h, s, d)));
        },
        .hint5 => {
            const kScale: f32 = 0x1.7e9caap+13;
            const kShift: f32 = 0x1.cfb9c8p-1;
            const c: u16 = code & 0x1F;
            const t: u16 = c & 0xF;
            const bits16: u16 = (t * 212 + 80) | ((c >> 4) << 15);
            const h: f32 = @floatCast(@as(f16, @bitCast(bits16)));
            const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 17)) * kScale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * kShift, -15.0 * kShift);
            return @intFromFloat(rintF32(@mulAdd(f32, h, s, d)));
        },
        .hint6 => {
            const kScale: f32 = 0x1.7f7e50p+13;
            const kShift: f32 = 0x1.4099bap-1;
            const c: u16 = code & 0x3F;
            const t: u16 = c & 0x1F;
            const bits16: u16 = (t * 104 + 40) | ((c >> 5) << 15);
            const h: f32 = @floatCast(@as(f16, @bitCast(bits16)));
            const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 18)) * kScale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * kShift, -15.0 * kShift);
            return @intFromFloat(rintF32(@mulAdd(f32, h, s, d)));
        },
        .hint8 => return @bitCast(code),
    }
}

/// Decodes one 256-weight `b256-plane` block (`w_blk`, `ms_blk`) into 256 exact signed `i8`
/// levels, matching upstream `Hint4v2UnpackG16Core` bit-for-bit (0 ULP) across HINT2 and HINT3–HINT6.
pub fn unpackBlock256Cpu(
    width: HintWidth,
    w_blk: []const u8,
    ms_blk: []const u8,
    out_i8: *[256]i8,
) HintPackError!void {
    if (!width.isPacked()) return error.UnsupportedHintFormat;
    if (w_blk.len != width.blockBytes() or ms_blk.len != width.selectorBytesPer256()) {
        return error.InvalidShape;
    }
    switch (width) {
        .hint2 => {
            const hi32 = std.mem.readInt(u32, ms_blk[16..20], .little);
            for (0..16) |g| {
                const lo_b = ms_blk[g];
                const hi2 = hi32 >> @intCast(g * 2);
                const sel0: u8 = (lo_b & 0xF) | @as(u8, @intCast((hi2 & 1) << 4));
                const sel1: u8 = (lo_b >> 4) | @as(u8, @intCast(((hi2 >> 1) & 1) << 4));
                const v = std.mem.readInt(u32, w_blk[g * 4 ..][0..4], .little);
                const base = g * 16;
                // Pair-interleaved 2-bit plane order:
                // byte 0 = w0..w3, byte 1 = w8..w11, byte 2 = w4..w7, byte 3 = w12..w15.
                for (0..4) |j| {
                    out_i8[base + j] = decodeHintLevel(.hint2, sel0, @intCast((v >> @intCast(j * 2)) & 0x3));
                    out_i8[base + 4 + j] = decodeHintLevel(.hint2, sel0, @intCast((v >> @intCast(16 + j * 2)) & 0x3));
                    out_i8[base + 8 + j] = decodeHintLevel(.hint2, sel1, @intCast((v >> @intCast(8 + j * 2)) & 0x3));
                    out_i8[base + 12 + j] = decodeHintLevel(.hint2, sel1, @intCast((v >> @intCast(24 + j * 2)) & 0x3));
                }
            }
        },
        .hint3 => {
            for (0..16) |g| {
                const sel = ms_blk[g];
                const lo = std.mem.readInt(u32, w_blk[g * 4 ..][0..4], .little);
                const hi = std.mem.readInt(u16, w_blk[64 + g * 2 ..][0..2], .little);
                const base = g * 16;
                for (0..4) |j| {
                    const c0: u8 = @as(u8, @intCast((lo >> @intCast(j * 2)) & 0x3)) | (@as(u8, @intCast((hi >> @intCast(j)) & 1)) << 2);
                    const c1: u8 = @as(u8, @intCast((lo >> @intCast(16 + j * 2)) & 0x3)) | (@as(u8, @intCast((hi >> @intCast(4 + j)) & 1)) << 2);
                    const c2: u8 = @as(u8, @intCast((lo >> @intCast(8 + j * 2)) & 0x3)) | (@as(u8, @intCast((hi >> @intCast(8 + j)) & 1)) << 2);
                    const c3: u8 = @as(u8, @intCast((lo >> @intCast(24 + j * 2)) & 0x3)) | (@as(u8, @intCast((hi >> @intCast(12 + j)) & 1)) << 2);
                    out_i8[base + j] = decodeHintLevel(.hint3, sel, c0);
                    out_i8[base + 4 + j] = decodeHintLevel(.hint3, sel, c1);
                    out_i8[base + 8 + j] = decodeHintLevel(.hint3, sel, c2);
                    out_i8[base + 12 + j] = decodeHintLevel(.hint3, sel, c3);
                }
            }
        },
        .hint4 => {
            for (0..16) |g| {
                const sel = ms_blk[g];
                const base = g * 16;
                for (0..8) |i| {
                    const cb = w_blk[g * 8 + i];
                    out_i8[base + 2 * i] = decodeHintLevel(.hint4, sel, cb & 0xF);
                    out_i8[base + 2 * i + 1] = decodeHintLevel(.hint4, sel, cb >> 4);
                }
            }
        },
        .hint5 => {
            for (0..16) |g| {
                const sel = ms_blk[g];
                const hi = std.mem.readInt(u16, w_blk[128 + g * 2 ..][0..2], .little);
                const base = g * 16;
                for (0..8) |i| {
                    const cb = w_blk[g * 8 + i];
                    const lo0: u8 = cb & 0xF;
                    const lo1: u8 = cb >> 4;
                    const h0: u8 = @intCast((hi >> @intCast(2 * i)) & 1);
                    const h1: u8 = @intCast((hi >> @intCast(2 * i + 1)) & 1);
                    out_i8[base + 2 * i] = decodeHintLevel(.hint5, sel, lo0 | (h0 << 4));
                    out_i8[base + 2 * i + 1] = decodeHintLevel(.hint5, sel, lo1 | (h1 << 4));
                }
            }
        },
        .hint6 => {
            for (0..16) |g| {
                const sel = ms_blk[g];
                const hi = std.mem.readInt(u32, w_blk[128 + g * 4 ..][0..4], .little);
                const base = g * 16;
                // Extract 2-bit hi plane in pair-interleaved order for w0..w15
                var hi_bits: [16]u8 = undefined;
                for (0..4) |j| {
                    hi_bits[j] = @intCast((hi >> @intCast(j * 2)) & 0x3);
                    hi_bits[4 + j] = @intCast((hi >> @intCast(16 + j * 2)) & 0x3);
                    hi_bits[8 + j] = @intCast((hi >> @intCast(8 + j * 2)) & 0x3);
                    hi_bits[12 + j] = @intCast((hi >> @intCast(24 + j * 2)) & 0x3);
                }
                for (0..8) |i| {
                    const cb = w_blk[g * 8 + i];
                    const lo0: u8 = cb & 0xF;
                    const lo1: u8 = cb >> 4;
                    out_i8[base + 2 * i] = decodeHintLevel(.hint6, sel, lo0 | (hi_bits[2 * i] << 4));
                    out_i8[base + 2 * i + 1] = decodeHintLevel(.hint6, sel, lo1 | (hi_bits[2 * i + 1] << 4));
                }
            }
        },
        .hint8 => unreachable,
    }
}

/// Packs 256 codes and selectors (`32` 5-bit selectors for HINT2; `16` 8-bit selectors for HINT3–HINT6)
/// into the canonical `b256-plane` + `mscales` byte layout.
pub fn packBlock256Cpu(
    width: HintWidth,
    codes: *const [256]u8,
    sels: []const u8,
    w_blk: []u8,
    ms_blk: []u8,
) HintPackError!void {
    if (!width.isPacked()) return error.UnsupportedHintFormat;
    if (w_blk.len != width.blockBytes() or ms_blk.len != width.selectorBytesPer256()) {
        return error.InvalidShape;
    }
    @memset(w_blk, 0);
    @memset(ms_blk, 0);

    switch (width) {
        .hint2 => {
            if (sels.len != 32) return error.InvalidShape;
            var hi32: u32 = 0;
            for (0..16) |g| {
                const s0 = sels[2 * g] & 0x1F;
                const s1 = sels[2 * g + 1] & 0x1F;
                ms_blk[g] = (s0 & 0xF) | ((s1 & 0xF) << 4);
                hi32 |= (@as(u32, s0 >> 4) & 1) << @intCast(2 * g);
                hi32 |= (@as(u32, s1 >> 4) & 1) << @intCast(2 * g + 1);
                const base = g * 16;
                var v: u32 = 0;
                for (0..4) |j| {
                    v |= (@as(u32, codes[base + j] & 0x3)) << @intCast(j * 2);
                    v |= (@as(u32, codes[base + 4 + j] & 0x3)) << @intCast(16 + j * 2);
                    v |= (@as(u32, codes[base + 8 + j] & 0x3)) << @intCast(8 + j * 2);
                    v |= (@as(u32, codes[base + 12 + j] & 0x3)) << @intCast(24 + j * 2);
                }
                std.mem.writeInt(u32, w_blk[g * 4 ..][0..4], v, .little);
            }
            std.mem.writeInt(u32, ms_blk[16..20], hi32, .little);
        },
        .hint3 => {
            if (sels.len != 16) return error.InvalidShape;
            @memcpy(ms_blk[0..16], sels[0..16]);
            for (0..16) |g| {
                const base = g * 16;
                var lo: u32 = 0;
                var hi: u16 = 0;
                for (0..4) |j| {
                    const c0 = codes[base + j] & 0x7;
                    const c1 = codes[base + 4 + j] & 0x7;
                    const c2 = codes[base + 8 + j] & 0x7;
                    const c3 = codes[base + 12 + j] & 0x7;
                    lo |= @as(u32, c0 & 0x3) << @intCast(j * 2);
                    lo |= @as(u32, c1 & 0x3) << @intCast(16 + j * 2);
                    lo |= @as(u32, c2 & 0x3) << @intCast(8 + j * 2);
                    lo |= @as(u32, c3 & 0x3) << @intCast(24 + j * 2);
                    hi |= @as(u16, (c0 >> 2) & 1) << @intCast(j);
                    hi |= @as(u16, (c1 >> 2) & 1) << @intCast(4 + j);
                    hi |= @as(u16, (c2 >> 2) & 1) << @intCast(8 + j);
                    hi |= @as(u16, (c3 >> 2) & 1) << @intCast(12 + j);
                }
                std.mem.writeInt(u32, w_blk[g * 4 ..][0..4], lo, .little);
                std.mem.writeInt(u16, w_blk[64 + g * 2 ..][0..2], hi, .little);
            }
        },
        .hint4 => {
            if (sels.len != 16) return error.InvalidShape;
            @memcpy(ms_blk[0..16], sels[0..16]);
            for (0..16) |g| {
                const base = g * 16;
                for (0..8) |i| {
                    w_blk[g * 8 + i] = (codes[base + 2 * i] & 0xF) | ((codes[base + 2 * i + 1] & 0xF) << 4);
                }
            }
        },
        .hint5 => {
            if (sels.len != 16) return error.InvalidShape;
            @memcpy(ms_blk[0..16], sels[0..16]);
            for (0..16) |g| {
                const base = g * 16;
                var hi: u16 = 0;
                for (0..8) |i| {
                    const c0 = codes[base + 2 * i] & 0x1F;
                    const c1 = codes[base + 2 * i + 1] & 0x1F;
                    w_blk[g * 8 + i] = (c0 & 0xF) | ((c1 & 0xF) << 4);
                    hi |= @as(u16, (c0 >> 4) & 1) << @intCast(2 * i);
                    hi |= @as(u16, (c1 >> 4) & 1) << @intCast(2 * i + 1);
                }
                std.mem.writeInt(u16, w_blk[128 + g * 2 ..][0..2], hi, .little);
            }
        },
        .hint6 => {
            if (sels.len != 16) return error.InvalidShape;
            @memcpy(ms_blk[0..16], sels[0..16]);
            for (0..16) |g| {
                const base = g * 16;
                for (0..8) |i| {
                    const c0 = codes[base + 2 * i] & 0x3F;
                    const c1 = codes[base + 2 * i + 1] & 0x3F;
                    w_blk[g * 8 + i] = (c0 & 0xF) | ((c1 & 0xF) << 4);
                }
                var hi: u32 = 0;
                for (0..4) |j| {
                    hi |= @as(u32, (codes[base + j] >> 4) & 0x3) << @intCast(j * 2);
                    hi |= @as(u32, (codes[base + 4 + j] >> 4) & 0x3) << @intCast(16 + j * 2);
                    hi |= @as(u32, (codes[base + 8 + j] >> 4) & 0x3) << @intCast(8 + j * 2);
                    hi |= @as(u32, (codes[base + 12 + j] >> 4) & 0x3) << @intCast(24 + j * 2);
                }
                std.mem.writeInt(u32, w_blk[128 + g * 4 ..][0..4], hi, .little);
            }
        },
        .hint8 => unreachable,
    }
}

/// Decodes one `NGRAM-HINT4` (`L4G16M8-B128F-V2`, `76 B/row`) PLE row into `128` FP32 values:
/// - `[0..64)` : 128 x 4-bit nibbles (lo = even, hi = odd)
/// - `[64..72)`: 8 x `u8` group-16 selectors
/// - `[72..76)`: 1 x `f32` row scale (little-endian)
/// Matches upstream `PleDecodeHint4v2S16D16Store` bit-for-bit (0 ULP).
pub fn decodeNgramHint4RowF32(raw_76: *const [NGRAM_HINT4_ROW_BYTES]u8, out_f32: *[NGRAM_HINT4_HEAD_DIM]f32) void {
    const sc: f32 = @bitCast(std.mem.readInt(u32, raw_76[72..76], .little));
    for (0..8) |g| {
        const sel = raw_76[64 + g];
        const base = g * 16;
        for (0..8) |i| {
            const cb = raw_76[g * 8 + i];
            const lv0 = decodeHintLevel(.hint4, sel, cb & 0xF);
            const lv1 = decodeHintLevel(.hint4, sel, cb >> 4);
            out_f32[base + 2 * i] = sc * @as(f32, @floatFromInt(lv0));
            out_f32[base + 2 * i + 1] = sc * @as(f32, @floatFromInt(lv1));
        }
    }
}

/// Decodes one `NGRAM-HINT4` (`76 B/row`) PLE row into `128` BF16 values (0 ULP vs GPU gather).
pub fn decodeNgramHint4RowBf16(raw_76: *const [NGRAM_HINT4_ROW_BYTES]u8, out_bf16: *[NGRAM_HINT4_HEAD_DIM]u16) void {
    var f32_row: [NGRAM_HINT4_HEAD_DIM]f32 = undefined;
    decodeNgramHint4RowF32(raw_76, &f32_row);
    for (0..NGRAM_HINT4_HEAD_DIM) |i| {
        out_bf16[i] = config_mod.f32ToBf16(f32_row[i]);
    }
}

/// Encodes `128` 4-bit codes, `8` `u8` selectors, and `1` FP32 row scale into a `76 B` `NGRAM-HINT4` row.
pub fn encodeNgramHint4Row(
    codes: *const [NGRAM_HINT4_HEAD_DIM]u8,
    sels: *const [8]u8,
    scale_f32: f32,
    out_76: *[NGRAM_HINT4_ROW_BYTES]u8,
) void {
    for (0..64) |i| {
        out_76[i] = (codes[2 * i] & 0xF) | ((codes[2 * i + 1] & 0xF) << 4);
    }
    @memcpy(out_76[64..72], sels);
    std.mem.writeInt(u32, out_76[72..76], @bitCast(scale_f32), .little);
}

// ============================================================================
// Upstream TurboNAX Fused Metal 4.0 Kernel Library & Fail-Closed Dispatchers
// ============================================================================

/// Owns the embedded `turbonax_fused.metallib` (compiled verbatim from upstream `davidtai/turbonax`
/// KGDAG shaders) and dispatches HINT2 / HINT3–HINT6 unpack & GEMV pipelines through Refract's
/// native Metal 4 `ComputeEncoder`.
pub const TurboNaxKernelLib = struct {
    device: *Device,
    lib: Library,
    unpack_hint2: Pipeline,
    unpack_hint3: Pipeline,
    unpack_hint4: Pipeline,
    unpack_hint5: Pipeline,
    unpack_hint6: Pipeline,

    pub fn init(device: *Device) MetalError!TurboNaxKernelLib {
        var lib = try device.loadLibraryFromData(TURBONAX_FUSED_METALLIB_BYTES);
        errdefer lib.deinit();

        const b2 = nax_int8.hint4v2UnpackBundle(.hint2v2_g8m5) catch unreachable;
        const b3 = nax_int8.hint4v2UnpackBundle(.hint3v2_s16d16) catch unreachable;
        const b4 = nax_int8.hint4v2UnpackBundle(.hint4v2_s16d16) catch unreachable;
        const b5 = nax_int8.hint4v2UnpackBundle(.hint5v2_s16d16) catch unreachable;
        const b6 = nax_int8.hint4v2UnpackBundle(.hint6v2_s16d16) catch unreachable;

        var p2 = try lib.createPipeline(b2.fn_name_z);
        errdefer p2.deinit();
        var p3 = try lib.createPipeline(b3.fn_name_z);
        errdefer p3.deinit();
        var p4 = try lib.createPipeline(b4.fn_name_z);
        errdefer p4.deinit();
        var p5 = try lib.createPipeline(b5.fn_name_z);
        errdefer p5.deinit();
        const p6 = try lib.createPipeline(b6.fn_name_z);

        return .{
            .device = device,
            .lib = lib,
            .unpack_hint2 = p2,
            .unpack_hint3 = p3,
            .unpack_hint4 = p4,
            .unpack_hint5 = p5,
            .unpack_hint6 = p6,
        };
    }

    pub fn deinit(self: *TurboNaxKernelLib) void {
        self.unpack_hint6.deinit();
        self.unpack_hint5.deinit();
        self.unpack_hint4.deinit();
        self.unpack_hint3.deinit();
        self.unpack_hint2.deinit();
        self.lib.deinit();
    }

    fn unpackPipeline(self: *const TurboNaxKernelLib, width: HintWidth) ?*const Pipeline {
        return switch (width) {
            .hint2 => &self.unpack_hint2,
            .hint3 => &self.unpack_hint3,
            .hint4 => &self.unpack_hint4,
            .hint5 => &self.unpack_hint5,
            .hint6 => &self.unpack_hint6,
            .hint8 => null,
        };
    }

    /// Dispatches verbatim upstream `Hint4v2UnpackG16Core` (`qs_fus__nax_int8_hint{2..6}v2_*_unpack_g16_i8`)
    /// to unpack `[total_rows, k_dim * bits / 8]` packed weights + `mscales` -> `[total_rows, k_dim]` signed `i8`.
    pub fn encodeUnpackToI8(
        self: *const TurboNaxKernelLib,
        enc: *ComputeEncoder,
        width: HintWidth,
        w_pack: BufferSlice,
        m_scales: BufferSlice,
        q_out: BufferSlice,
        total_rows: u32,
        k_dim: u32,
        grid_blocks_cap: u32,
    ) MetalError!void {
        const pipe = self.unpackPipeline(width) orelse return error.InvalidThreadgroupSize;
        if (total_rows == 0 or k_dim < 256 or (k_dim % 256) != 0) return error.InvalidThreadgroupSize;

        const root = nax_int8.graphs.graph_nax_int8_hint4v2_s16d16_unpack_g16_i8.single;
        const w_slot = comptime nax_int8.dispatch.bufSlot(root, "w_pack");
        const ms_slot = comptime nax_int8.dispatch.bufSlot(root, "m_scales");
        const out_slot = comptime nax_int8.dispatch.bufSlot(root, "q_out");
        const p_slot = comptime nax_int8.dispatch.paramsSlot(root);

        const total_chunks16: u64 = @as(u64, total_rows) * @as(u64, k_dim / 16);
        const chunks_per_tg: u64 = nax_int8.hint4v2_unpack.UNPACK_CHUNKS16_PER_TG;
        const total_blocks: u32 = @intCast((total_chunks16 + chunks_per_tg - 1) / chunks_per_tg);
        const launch_blocks: u32 = if (grid_blocks_cap > 0) @min(grid_blocks_cap, total_blocks) else total_blocks;

        const params: nax_int8.graphs.Hint4v2UnpackParams = .{
            .total_rows = total_rows,
            .k_dim = k_dim,
            .grid_blocks = launch_blocks,
        };

        const bufs = [_]metal.BufferBinding{
            .{ .buffer = w_pack.buffer, .offset = w_pack.offset, .index = w_slot },
            .{ .buffer = m_scales.buffer, .offset = m_scales.offset, .index = ms_slot },
            .{ .buffer = q_out.buffer, .offset = q_out.offset, .index = out_slot },
        };
        const bytes = [_]BytesBinding{
            BytesBinding.fromValue(nax_int8.graphs.Hint4v2UnpackParams, &params, p_slot),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ launch_blocks, 1, 1 },
            .{ nax_int8.hint4v2_unpack.UNPACK_TG_THREADS, 1, 1 },
            &bufs,
            &bytes,
        );
    }

    /// Creates a Metal 4 specialized PSO for an upstream 2D trunk HINT4/HINT5/HINT6 GEMV kernel
    /// (`NaxInt8GemvCore`) with exact function-constant `(n_dim, k_dim)` specialization.
    pub fn createHintTrunkGemvPipeline(
        self: *const TurboNaxKernelLib,
        width: HintWidth,
        m_rows: u32,
        n_dim: u32,
        k_dim: u32,
        out_f32: bool,
    ) MetalError!Pipeline {
        const fmt = width.toTurboNaxFormat() orelse return error.FunctionNotFound;
        if (!fmt.facts().served_trunk_decode) return error.FunctionNotFound;
        if (m_rows < nax_int8.dispatch.MIN_GEMV_M or m_rows > nax_int8.dispatch.MAX_COMPILED_BM) {
            return error.InvalidThreadgroupSize;
        }
        if (k_dim < nax_int8.dispatch.MIN_GEMV_K or k_dim > nax_int8.dispatch.MAX_GEMV_K or (k_dim % 256) != 0) {
            return error.InvalidThreadgroupSize;
        }

        const fn_name = try resolveHintTrunkGemvFnName(width, m_rows, n_dim, out_f32);
        // Pin function-constant slots directly via upstream `buildHintGemvFnConstants` (n_dim=0, k_dim=1).
        const qs_fc = nax_int8.buildHintGemvFnConstants(n_dim, k_dim) catch return error.InvalidThreadgroupSize;
        var fcs: [8]metal.FnConstantU32 = undefined;
        var fc_len: usize = 0;
        for (qs_fc.items[0..qs_fc.len]) |entry| {
            if (fc_len >= fcs.len) return error.InvalidThreadgroupSize;
            fcs[fc_len] = .{ .index = entry.index, .value = entry.value };
            fc_len += 1;
        }
        return self.lib.createPipelineWithOptions(fn_name, .{
            .fn_constants_u32 = fcs[0..fc_len],
        });
    }

    /// Dispatches a specialized upstream 2D trunk HINT4/HINT5/HINT6 `NaxInt8GemvCore` PSO
    /// on Refract's native `ComputeEncoder`.
    pub fn encodeHintTrunkGemvWithPso(
        enc: *ComputeEncoder,
        pipe: *const Pipeline,
        x_rot_bf16: BufferSlice,
        w_pack: BufferSlice,
        w_ms: BufferSlice,
        w_s: BufferSlice,
        y_out: BufferSlice,
        m_rows: u32,
        n_dim: u32,
        k_dim: u32,
        use_fast1: bool,
    ) MetalError!void {
        const root = nax_int8.graphs.graph_nax_int8_gemv_hint4v2_b256f_m1_bf16.single;
        const x_slot = comptime nax_int8.dispatch.bufSlot(root, "x_in");
        const w_slot = comptime nax_int8.dispatch.bufSlot(root, "w_q");
        const ms_slot = comptime nax_int8.dispatch.bufSlot(root, "w_ms");
        const s_slot = comptime nax_int8.dispatch.bufSlot(root, "w_s");
        const y_slot = comptime nax_int8.dispatch.bufSlot(root, "y_out");
        const p_slot = comptime nax_int8.dispatch.paramsSlot(root);

        const bn: u32 = if (use_fast1) nax_int8.dispatch.GEMV_FAST1_BN else nax_int8.dispatch.GEMV_BN;
        const grid_x: u32 = (n_dim + bn - 1) / bn;
        const params: nax_int8.graphs.GemvParams = .{
            .m_dim = m_rows,
            .n_dim = n_dim,
            .k_dim = k_dim,
        };
        const bufs = [_]metal.BufferBinding{
            .{ .buffer = x_rot_bf16.buffer, .offset = x_rot_bf16.offset, .index = x_slot },
            .{ .buffer = w_pack.buffer, .offset = w_pack.offset, .index = w_slot },
            .{ .buffer = w_ms.buffer, .offset = w_ms.offset, .index = ms_slot },
            .{ .buffer = w_s.buffer, .offset = w_s.offset, .index = s_slot },
            .{ .buffer = y_out.buffer, .offset = y_out.offset, .index = y_slot },
        };
        const bytes = [_]BytesBinding{
            BytesBinding.fromValue(nax_int8.graphs.GemvParams, &params, p_slot),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ nax_int8.dispatch.SIMD_WIDTH, nax_int8.dispatch.GEMV_NSG, 1 },
            &bufs,
            &bytes,
        );
    }
};

/// Resolves the exact upstream `NaxInt8GemvCore` kernel symbol name for served 2D trunk
/// HINT4/HINT5/HINT6 GEMV widths (`M = 1..16`, BF16 or FP32, `nsg4` or `fast1`).
pub fn resolveHintTrunkGemvFnName(
    width: HintWidth,
    m_rows: u32,
    n_dim: u32,
    out_f32: bool,
) MetalError![:0]const u8 {
    const fmt = width.toTurboNaxFormat() orelse return error.FunctionNotFound;
    const tag = fmt.facts().trunk_kernel_tag orelse return error.FunctionNotFound;
    const use_fast1 = if (out_f32)
        (m_rows <= nax_int8.dispatch.FAST1_MAX_BM)
    else
        (n_dim >= nax_int8.dispatch.LARGE_N_FAST1_THRESHOLD and m_rows <= nax_int8.dispatch.FAST1_MAX_BM);

    var target_buf: [96]u8 = undefined;
    const want_name = std.fmt.bufPrint(
        &target_buf,
        "qs_fus__nax_int8_gemv_{s}_b256f_{s}m{d}_{s}",
        .{
            tag,
            if (use_fast1) "fast1_" else "",
            m_rows,
            if (out_f32) "f32" else "bf16",
        },
    ) catch return error.FunctionNotFound;

    for (nax_int8.allServedHintGemvBundles()) |bundle| {
        if (std.mem.eql(u8, bundle.fn_name_z, want_name)) {
            return bundle.fn_name_z;
        }
    }
    return error.FunctionNotFound;
}
