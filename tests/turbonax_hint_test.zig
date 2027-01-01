// SPDX-License-Identifier: Apache-2.0
//! Unit, contract, and Apple Silicon Metal 4.0 GPU 0-ULP parity tests for upstream
//! `davidtai/turbonax` composable KGDAG kernel groups (`turbonax_nax_int8`,
//! `turbonax_dense_int8`, `turbonax_hc`, `turbonax_gdn`, `turbonax_qsa`,
//! `turbonax_quant`), Refract's composable `refract_ple` KGDAG kernel group, and the
//! HINT2 / HINT3–HINT6 / HINT8 + NGRAM-HINT4 (`L4G16M8-B128F-V2`, `76 B/row`) formats.

const std = @import("std");
const refract = @import("refract");
const metal = refract.metal;
const qwen4 = refract.qwen4;
const th = qwen4.turbonax_hint;
const kgdag = qwen4.turbonax_kgdag;
const config_mod = qwen4.config;
const rfrt_io = qwen4.rfrt_io;

fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @intCast(state.* >> 32);
}

test "turbonax_hint: upstream KGDAG kernel-group catalog, metallib, and single-owner format facts" {
    try std.testing.expect(th.TURBONAX_FUSED_METALLIB_BYTES.len > 1024);
    try std.testing.expect(th.manifest.unit_count >= 180);
    try std.testing.expectEqual(th.manifest.unit_count, th.manifest.fn_names.len);
    try std.testing.expectEqual(th.manifest.unit_count, th.manifest.precompiled_specs.len);

    // Verify every integrated KGDAG kernel group is compiled into `turbonax_fused.metallib`.
    var has_nax_int8 = false;
    var has_dense_int8 = false;
    var has_hc = false;
    var has_gdn = false;
    var has_qsa = false;
    var has_quant = false;
    var has_refract_ple = false;
    for (th.manifest.fn_names) |nm| {
        if (std.mem.indexOf(u8, nm, "nax_int8_") != null) has_nax_int8 = true;
        if (std.mem.indexOf(u8, nm, "dense_gemm_") != null) has_dense_int8 = true;
        if (std.mem.indexOf(u8, nm, "ple_gate_norm") != null or std.mem.indexOf(u8, nm, "hc_l1_") != null) has_hc = true;
        if (std.mem.indexOf(u8, nm, "gdn_") != null) has_gdn = true;
        if (std.mem.indexOf(u8, nm, "qsa_") != null) has_qsa = true;
        if (std.mem.indexOf(u8, nm, "quant_") != null) has_quant = true;
        if (std.mem.indexOf(u8, nm, "refract_ple_gather_hint4_") != null) has_refract_ple = true;
    }
    try std.testing.expect(has_nax_int8);
    try std.testing.expect(has_dense_int8);
    try std.testing.expect(has_hc);
    try std.testing.expect(has_gdn);
    try std.testing.expect(has_qsa);
    try std.testing.expect(has_quant);
    try std.testing.expect(has_refract_ple);

    // Single-owner format facts from upstream `turbonax_nax_int8.HintPromptFormat`.
    try std.testing.expectEqual(@as(u32, 64), th.HintWidth.hint2.blockBytes());
    try std.testing.expectEqual(@as(u32, 20), th.HintWidth.hint2.selectorBytesPer256());
    try std.testing.expectEqual(@as(u32, 96), th.HintWidth.hint3.blockBytes());
    try std.testing.expectEqual(@as(u32, 16), th.HintWidth.hint3.selectorBytesPer256());
    try std.testing.expectEqual(@as(u32, 128), th.HintWidth.hint4.blockBytes());
    try std.testing.expectEqual(@as(u32, 160), th.HintWidth.hint5.blockBytes());
    try std.testing.expectEqual(@as(u32, 192), th.HintWidth.hint6.blockBytes());
    try std.testing.expectEqual(@as(u32, 256), th.HintWidth.hint8.blockBytes());

    try std.testing.expectEqualStrings("HINT2", th.HintWidth.hint2.displayName());
    try std.testing.expectEqualStrings("HINT3", th.HintWidth.hint3.displayName());
    try std.testing.expectEqualStrings("HINT4", th.HintWidth.hint4.displayName());
    try std.testing.expectEqualStrings("HINT5", th.HintWidth.hint5.displayName());
    try std.testing.expectEqualStrings("HINT6", th.HintWidth.hint6.displayName());
    try std.testing.expectEqualStrings("HINT8", th.HintWidth.hint8.displayName());
    try std.testing.expectEqualStrings("NGRAM-HINT4", th.PleNgramFormat.ngram_hint4.displayName());

    // Served 2D trunk layouts (`-RM-V2`) vs unserved trunk widths (HINT2, HINT3).
    try std.testing.expectEqual(@as(?[]const u8, null), th.HintWidth.hint2.wireTrunkLayout());
    try std.testing.expectEqual(@as(?[]const u8, null), th.HintWidth.hint3.wireTrunkLayout());
    try std.testing.expectEqualStrings("L4G16M8-H256-B256F-RM-V2", th.HintWidth.hint4.wireTrunkLayout().?);
    try std.testing.expectEqualStrings("L5G16M8-H256-B256F-RM-V2", th.HintWidth.hint5.wireTrunkLayout().?);
    try std.testing.expectEqualStrings("L6G16M8-H256-B256F-RM-V2", th.HintWidth.hint6.wireTrunkLayout().?);
}

test "turbonax_hint: fail-closed config.json parsing for all 6 published Qwen4 HINT packs" {
    const allocator = std.testing.allocator;

    const Case = struct {
        label: []const u8,
        json: []const u8,
        trunk: th.HintWidth,
        expert: th.HintWidth,
        ple: th.PleNgramFormat,
    };

    const valid_cases = [_]Case{
        .{
            .label = "HINT8-E4-P4",
            .trunk = .hint8,
            .expert = .hint4,
            .ple = .ngram_hint4,
            .json =
            \\{
            \\  "hint4l_quant": { "block_size": 256, "hadamard": 256, "trunk_format": "hint8", "expert_format": "hint4v2-g16-m8", "expert_layout": "L4G16M8-H256-B256F-V2" },
            \\  "hint_v2": { "experts": { "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-V2", "table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "bits": 4, "packing": "b256-plane" } },
            \\  "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76 }
            \\}
            ,
        },
        .{
            .label = "HINT6-E4-P4",
            .trunk = .hint6,
            .expert = .hint4,
            .ple = .ngram_hint4,
            .json =
            \\{
            \\  "hint4l_quant": { "block_size": 256, "hadamard": 256, "trunk_format": "hint6v2-g16-m8", "trunk_layout": "L6G16M8-H256-B256F-RM-V2", "expert_format": "hint4v2-g16-m8", "expert_layout": "L4G16M8-H256-B256F-V2" },
            \\  "hint_v2": {
            \\    "trunk":   { "format": "hint6v2-g16-m8", "layout": "L6G16M8-H256-B256F-RM-V2", "table": "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs", "bits": 6, "packing": "b256-plane" },
            \\    "experts": { "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-V2", "table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "bits": 4, "packing": "b256-plane" }
            \\  },
            \\  "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76 }
            \\}
            ,
        },
        .{
            .label = "HINT5-E3-P4",
            .trunk = .hint5,
            .expert = .hint3,
            .ple = .ngram_hint4,
            .json =
            \\{
            \\  "hint4l_quant": { "block_size": 256, "hadamard": 256, "trunk_format": "hint5v2-g16-m8", "trunk_layout": "L5G16M8-H256-B256F-RM-V2", "expert_format": "hint3v2-g16-m8", "expert_layout": "L3G16M8-H256-B256F-V2" },
            \\  "hint_v2": {
            \\    "trunk":   { "format": "hint5v2-g16-m8", "layout": "L5G16M8-H256-B256F-RM-V2", "table": "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs", "bits": 5, "packing": "b256-plane" },
            \\    "experts": { "format": "hint3v2-g16-m8", "layout": "L3G16M8-H256-B256F-V2", "table": "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs", "bits": 3, "packing": "b256-plane" }
            \\  },
            \\  "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76 }
            \\}
            ,
        },
        .{
            .label = "HINT4-E2-P4",
            .trunk = .hint4,
            .expert = .hint2,
            .ple = .ngram_hint4,
            .json =
            \\{
            \\  "hint4l_quant": { "block_size": 256, "hadamard": 256, "trunk_format": "hint4v2-g16-m8", "trunk_layout": "L4G16M8-H256-B256F-RM-V2", "expert_format": "hint2v2-g8-m5", "expert_layout": "L2G8M5-H256-B256F-V2" },
            \\  "hint_v2": {
            \\    "trunk":   { "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-RM-V2", "table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "bits": 4, "packing": "b256-plane" },
            \\    "experts": { "format": "hint2v2-g8-m5", "layout": "L2G8M5-H256-B256F-V2", "table": "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs", "bits": 2, "packing": "b256-plane" }
            \\  },
            \\  "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76 }
            \\}
            ,
        },
        .{
            .label = "HINT8-E5-P4",
            .trunk = .hint8,
            .expert = .hint5,
            .ple = .ngram_hint4,
            .json =
            \\{
            \\  "hint4l_quant": { "block_size": 256, "hadamard": 256, "trunk_format": "hint8", "expert_format": "hint5v2-g16-m8" },
            \\  "hint_v2": { "experts": { "format": "hint5v2-g16-m8", "layout": "L5G16M8-H256-B256F-V2", "table": "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs", "bits": 5, "packing": "b256-plane" } },
            \\  "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76 }
            \\}
            ,
        },
        .{
            .label = "HINT8-E6-P4",
            .trunk = .hint8,
            .expert = .hint6,
            .ple = .ngram_hint4,
            .json =
            \\{
            \\  "hint4l_quant": { "block_size": 256, "hadamard": 256, "trunk_format": "hint8", "expert_format": "hint6v2-g16-m8" },
            \\  "hint_v2": { "experts": { "format": "hint6v2-g16-m8", "layout": "L6G16M8-H256-B256F-V2", "table": "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs", "bits": 6, "packing": "b256-plane" } },
            \\  "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76 }
            \\}
            ,
        },
    };

    for (valid_cases) |tc| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, tc.json, .{});
        defer parsed.deinit();
        const meta = try th.HintPackMetadata.parseFromJsonObject(parsed.value.object);
        try std.testing.expect(meta.enabled);
        try std.testing.expectEqual(tc.trunk, meta.trunk_width);
        try std.testing.expectEqual(tc.expert, meta.expert_width);
        try std.testing.expectEqual(tc.ple, meta.ple_ngram_format);
        var lbuf: [32]u8 = undefined;
        try std.testing.expectEqualStrings(tc.label, meta.packLabel(&lbuf));
    }

    // Fail-closed refusal tests
    const bad_cases = [_]struct { json: []const u8, err: th.HintPackError }{
        .{
            .json =
            \\{ "hint4l_quant": { "trunk_format": "hint2v2-g8-m5", "expert_format": "hint2v2-g8-m5" } }
            ,
            .err = error.UnsupportedHintFormat,
        },
        .{
            .json =
            \\{ "hint4l_quant": { "trunk_format": "hint8", "expert_format": "hint4v2-g16-m8" }, "hint_v2": { "experts": { "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-V2", "table": "bad-table" } } }
            ,
            .err = error.UnsupportedHintTable,
        },
        .{
            .json =
            \\{ "hint4l_quant": { "trunk_format": "hint8", "expert_format": "hint4v2-g16-m8" }, "hint_v2": { "unknown_scope": {} } }
            ,
            .err = error.UnsupportedHintScope,
        },
        .{
            .json =
            \\{ "ple_ngram_quant": { "format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 72 } }
            ,
            .err = error.UnsupportedPleNgramFormat,
        },
        .{
            .json =
            \\{ "hint4l_quant": { "trunk_format": "hint8", "expert_format": "hint8" }, "hint_v2": { "trunk": { "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-RM-V2", "table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs" } } }
            ,
            .err = error.InvalidHintMetadata,
        },
    };
    for (bad_cases) |bc| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bc.json, .{});
        defer parsed.deinit();
        try std.testing.expectError(bc.err, th.HintPackMetadata.parseFromJsonObject(parsed.value.object));
    }
}

test "turbonax_hint: exhaustive formula invariants, CPU b256-plane & NGRAM-HINT4 round-trip" {
    const widths = [_]th.HintWidth{ .hint2, .hint3, .hint4, .hint5, .hint6 };
    for (widths) |w| {
        const n_sel: usize = if (w == .hint2) 32 else 256;
        const n_code: usize = @as(usize, 1) << @intCast(w.bits());
        for (0..n_sel) |sel| {
            for (0..n_code) |code| {
                const lv = th.decodeHintLevel(w, @intCast(sel), @intCast(code));
                try std.testing.expect(lv >= -127 and lv <= 127);
            }
        }
    }

    var rng: u64 = 0x51A5_7A1B_C0DE_0042;
    for (widths) |w| {
        var codes: [256]u8 = undefined;
        const mask: u8 = @intCast((@as(u32, 1) << @intCast(w.bits())) - 1);
        for (&codes) |*c| c.* = @intCast(lcgNext(&rng) & mask);

        var sels_buf: [32]u8 = undefined;
        const n_sels: usize = if (w == .hint2) 32 else 16;
        const sel_mask: u8 = if (w == .hint2) 0x1F else 0xFF;
        for (sels_buf[0..n_sels]) |*s| s.* = @intCast(lcgNext(&rng) & sel_mask);

        var w_blk: [192]u8 = undefined;
        var ms_blk: [20]u8 = undefined;
        const wb = w_blk[0..w.blockBytes()];
        const msb = ms_blk[0..w.selectorBytesPer256()];
        try th.packBlock256Cpu(w, &codes, sels_buf[0..n_sels], wb, msb);

        var unpacked: [256]i8 = undefined;
        try th.unpackBlock256Cpu(w, wb, msb, &unpacked);
        for (0..256) |i| {
            const g: usize = if (w == .hint2) i / 8 else i / 16;
            const want = th.decodeHintLevel(w, sels_buf[g], codes[i]);
            try std.testing.expectEqual(want, unpacked[i]);
        }
    }

    var ple_codes: [128]u8 = undefined;
    var ple_sels: [8]u8 = undefined;
    for (&ple_codes) |*c| c.* = @intCast(lcgNext(&rng) & 0xF);
    for (&ple_sels) |*s| s.* = @intCast(lcgNext(&rng) & 0xFF);
    const sc: f32 = 0.015625;
    var raw_76: [th.NGRAM_HINT4_ROW_BYTES]u8 = undefined;
    th.encodeNgramHint4Row(&ple_codes, &ple_sels, sc, &raw_76);

    var dec_f32: [128]f32 = undefined;
    var dec_bf16: [128]u16 = undefined;
    th.decodeNgramHint4RowF32(&raw_76, &dec_f32);
    th.decodeNgramHint4RowBf16(&raw_76, &dec_bf16);
    for (0..128) |i| {
        const want = sc * @as(f32, @floatFromInt(th.decodeHintLevel(.hint4, ple_sels[i / 16], ple_codes[i])));
        try std.testing.expectEqual(want, dec_f32[i]);
        try std.testing.expectEqual(config_mod.f32ToBf16(want), dec_bf16[i]);
    }
}

test "turbonax_hint: RFRT v1 header metadata round-trip for HINT packs and NGRAM-HINT4" {
    const allocator = std.testing.allocator;
    const layer_types = [_]config_mod.LayerType{ .linear_attention, .linear_attention, .linear_attention, .full_attention };
    var cfg = config_mod.Qwen4Config{
        .allocator = allocator,
        .vocab_size = 1024,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .layer_types = @constCast(&layer_types),
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .shared_expert_intermediate_size = 256,
        .has_ple = true,
        .ple_embed_dim = 2048,
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .ple_ngram_format = .ngram_hint4,
        .hint_pack = .{
            .enabled = true,
            .trunk_width = .hint5,
            .expert_width = .hint3,
            .ple_ngram_format = .ngram_hint4,
        },
    };

    var hdr: [rfrt_io.Q4_HEADER_BYTES]u8 = @splat(0);
    const flags: u32 = rfrt_io.FLAG_Q4_HINT8_PC | rfrt_io.FLAG_Q4_HAS_PLE | rfrt_io.FLAG_Q4_PLE_NGRAM_HINT4 | rfrt_io.FLAG_Q4_TURBONAX_HINT;
    rfrt_io.encodeHeaderAndMeta(&cfg, flags, 0, rfrt_io.Q4_HEADER_BYTES, rfrt_io.Q4_HEADER_BYTES, &hdr);

    var decoded = try rfrt_io.decodeHeaderAndMeta(allocator, &hdr);
    defer decoded.deinit();
    try std.testing.expectEqual(th.PleNgramFormat.ngram_hint4, decoded.config.ple_ngram_format);
    try std.testing.expect(decoded.config.hint_pack.enabled);
    try std.testing.expectEqual(th.HintWidth.hint5, decoded.config.hint_pack.trunk_width);
    try std.testing.expectEqual(th.HintWidth.hint3, decoded.config.hint_pack.expert_width);
    try std.testing.expectEqual(th.PleNgramFormat.ngram_hint4, decoded.config.hint_pack.ple_ngram_format);

    // Invalid width tag in header metadata fails closed
    hdr[128 + 249] = 99;
    try std.testing.expectError(error.CorruptHeader, rfrt_io.decodeHeaderAndMeta(allocator, &hdr));

    // Legacy HINT8-PC checkpoint (HINT flags = 0, reserved bytes = 0) decodes cleanly as default HINT8-PC
    cfg.ple_ngram_format = .affine_u8_g64;
    cfg.hint_pack = .{};
    rfrt_io.encodeHeaderAndMeta(&cfg, rfrt_io.FLAG_Q4_HINT8_PC | rfrt_io.FLAG_Q4_HAS_PLE, 0, rfrt_io.Q4_HEADER_BYTES, rfrt_io.Q4_HEADER_BYTES, &hdr);
    var legacy_dec = try rfrt_io.decodeHeaderAndMeta(allocator, &hdr);
    defer legacy_dec.deinit();
    try std.testing.expect(!legacy_dec.config.hint_pack.enabled);
    try std.testing.expectEqual(th.HintWidth.hint8, legacy_dec.config.hint_pack.trunk_width);
    try std.testing.expectEqual(th.HintWidth.hint8, legacy_dec.config.hint_pack.expert_width);
    try std.testing.expectEqual(th.PleNgramFormat.affine_u8_g64, legacy_dec.config.ple_ngram_format);
}

test "turbonax_hint: Metal 4.0 KGDAG turbonax_nax_int8 unpack GPU 0-ULP parity across HINT2 and HINT3-HINT6 (rt_jit == 0)" {
    const allocator = std.testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();

    var rt = try kgdag.TurboNaxKgdagRuntime.init(allocator);
    defer rt.deinit();
    const jit_mark = rt.markRuntimeCompiles();

    const rows: u32 = 16;
    const k_dim: u32 = 512;
    const blocks_per_row: usize = k_dim / 256;
    var rng: u64 = 0xD00D_F00D_1234_5678;

    const widths = [_]th.HintWidth{ .hint2, .hint3, .hint4, .hint5, .hint6 };
    for (widths) |w| {
        const w_row_bytes: usize = w.weightBytesPerRow(k_dim);
        const ms_row_bytes: usize = w.mscalesBytesPerRow(k_dim);
        const w_total = @as(usize, rows) * w_row_bytes;
        const ms_total = @as(usize, rows) * ms_row_bytes;
        const q_total = @as(usize, rows) * @as(usize, k_dim);

        const w_host = try allocator.alloc(u8, w_total);
        defer allocator.free(w_host);
        const ms_host = try allocator.alloc(u8, ms_total);
        defer allocator.free(ms_host);
        const ref_i8 = try allocator.alloc(i8, q_total);
        defer allocator.free(ref_i8);

        const mask: u8 = @intCast((@as(u32, 1) << @intCast(w.bits())) - 1);
        const n_sels: usize = if (w == .hint2) 32 else 16;
        const sel_mask: u8 = if (w == .hint2) 0x1F else 0xFF;

        for (0..rows) |r| {
            for (0..blocks_per_row) |blk_idx| {
                var codes: [256]u8 = undefined;
                var sels: [32]u8 = undefined;
                for (&codes) |*c| c.* = @intCast(lcgNext(&rng) & mask);
                for (sels[0..n_sels]) |*s| s.* = @intCast(lcgNext(&rng) & sel_mask);

                const w_off = r * w_row_bytes + blk_idx * w.blockBytes();
                const ms_off = r * ms_row_bytes + blk_idx * w.selectorBytesPer256();
                try th.packBlock256Cpu(
                    w,
                    &codes,
                    sels[0..n_sels],
                    w_host[w_off .. w_off + w.blockBytes()],
                    ms_host[ms_off .. ms_off + w.selectorBytesPer256()],
                );
                var blk_ref: [256]i8 = undefined;
                try th.unpackBlock256Cpu(
                    w,
                    w_host[w_off .. w_off + w.blockBytes()],
                    ms_host[ms_off .. ms_off + w.selectorBytesPer256()],
                    &blk_ref,
                );
                @memcpy(ref_i8[r * k_dim + blk_idx * 256 ..][0..256], &blk_ref);
            }
        }

        const scales_f32 = try allocator.alloc(f32, @as(usize, rows) * blocks_per_row);
        defer allocator.free(scales_f32);
        @memset(scales_f32, 1.0);

        var packed_w = try qwen4.MetalHintPackedWeight.uploadFromHost(
            &dev,
            w,
            1,
            rows,
            k_dim,
            w_host,
            ms_host,
            scales_f32,
        );
        defer packed_w.deinit();

        var q_buf = try dev.allocShared(q_total);
        defer q_buf.deinit();
        @memset(try q_buf.asBytesMut(), 0);

        var cmd = try dev.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try packed_w.encodeUnpackToI8(&enc, &rt, metal.BufferSlice.whole(&q_buf), 0);
        enc.end();
        _ = try cmd.commitAndWait(null, "turbonax_kgdag_unpack");

        const got_i8 = try q_buf.asSliceConst(i8);
        try std.testing.expectEqualSlices(i8, ref_i8, got_i8[0..q_total]);
    }

    // Fail-closed `op_contract` refusal: invalid K not a multiple of 256 must be rejected before dispatch.
    var bad_buf = try dev.allocShared(1024);
    defer bad_buf.deinit();
    var bad_cmd = try dev.beginCommandBuffer();
    defer bad_cmd.deinit();
    var bad_enc = try bad_cmd.beginComputeEncoder();
    const bad_t = try kgdag.tensorFromRefractBuffer(&bad_buf, &.{ 1, 128 }, .uint8);
    try std.testing.expectError(error.InvalidShape, rt.encodeHintUnpackIntoRefract(&bad_enc, .{
        .format = .hint4v2_s16d16,
        .w_pack = bad_t,
        .m_scales = bad_t,
        .q_out = try kgdag.tensorFromRefractBuffer(&bad_buf, &.{ 1, 128 }, .int8),
        .total_rows = 1,
        .k_dim = 128,
    }));
    bad_enc.end();

    try std.testing.expectEqual(jit_mark.start, rt.runtimeCompileCount());
}

test "turbonax_hint: Metal 4.0 KGDAG turbonax_nax_int8 2D trunk GEMV (HINT4/HINT5/HINT6) parity (rt_jit == 0)" {
    const allocator = std.testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();

    var rt = try kgdag.TurboNaxKgdagRuntime.init(allocator);
    defer rt.deinit();
    const jit_mark = rt.markRuntimeCompiles();

    const m_rows: u32 = 1;
    const n_dim: u32 = 256;
    const k_dim: u32 = 512;
    const n_blks: usize = k_dim / 256;
    var rng: u64 = 0xCAFE_BABE_0001_0007;

    var x_buf = try dev.allocShared(@as(usize, m_rows) * @as(usize, k_dim) * @sizeOf(u16));
    defer x_buf.deinit();
    const x_bf16 = try x_buf.asSliceMut(u16);
    var x_f32: [k_dim]f32 = undefined;
    for (0..k_dim) |j| {
        const v: f32 = (@as(f32, @floatFromInt(lcgNext(&rng) & 0xFF)) - 128.0) / 128.0;
        x_bf16[j] = config_mod.f32ToBf16(v);
        x_f32[j] = config_mod.bf16ToF32(x_bf16[j]);
    }

    const trunk_widths = [_]th.HintWidth{ .hint4, .hint5, .hint6 };
    for (trunk_widths) |w| {
        const fmt = w.toTurboNaxFormat().?;
        _ = try rt.prewarmHintGemvFc(fmt, m_rows, n_dim, k_dim, .bfloat16);

        const w_row_bytes: usize = w.weightBytesPerRow(k_dim);
        const ms_row_bytes: usize = w.mscalesBytesPerRow(k_dim);

        const w_host = try allocator.alloc(u8, @as(usize, n_dim) * w_row_bytes);
        defer allocator.free(w_host);
        const ms_host = try allocator.alloc(u8, @as(usize, n_dim) * ms_row_bytes);
        defer allocator.free(ms_host);
        const ws_host = try allocator.alloc(f32, @as(usize, n_dim) * n_blks);
        defer allocator.free(ws_host);
        const ref_y = try allocator.alloc(f32, n_dim);
        defer allocator.free(ref_y);

        const mask: u8 = @intCast((@as(u32, 1) << @intCast(w.bits())) - 1);
        for (0..n_dim) |row| {
            var acc: f64 = 0.0;
            for (0..n_blks) |b| {
                var codes: [256]u8 = undefined;
                var sels: [16]u8 = undefined;
                for (&codes) |*c| c.* = @intCast(lcgNext(&rng) & mask);
                for (&sels) |*s| s.* = @intCast(lcgNext(&rng) & 0xFF);
                const w_off = row * w_row_bytes + b * w.blockBytes();
                const ms_off = row * ms_row_bytes + b * w.selectorBytesPer256();
                try th.packBlock256Cpu(w, &codes, &sels, w_host[w_off .. w_off + w.blockBytes()], ms_host[ms_off .. ms_off + w.selectorBytesPer256()]);
                var blk_i8: [256]i8 = undefined;
                try th.unpackBlock256Cpu(w, w_host[w_off .. w_off + w.blockBytes()], ms_host[ms_off .. ms_off + w.selectorBytesPer256()], &blk_i8);
                const sc: f32 = 0.0078125 * @as(f32, @floatFromInt((row % 7) + 1));
                ws_host[b * n_dim + row] = sc;
                var b_acc: f64 = 0.0;
                for (0..256) |i| {
                    b_acc += @as(f64, x_f32[b * 256 + i]) * @as(f64, @floatFromInt(blk_i8[i]));
                }
                acc += b_acc * @as(f64, sc);
            }
            ref_y[row] = @floatCast(acc);
        }

        var w_buf = try dev.allocShared(w_host.len);
        defer w_buf.deinit();
        @memcpy((try w_buf.asBytesMut())[0..w_host.len], w_host);

        var ms_buf = try dev.allocShared(ms_host.len);
        defer ms_buf.deinit();
        @memcpy((try ms_buf.asBytesMut())[0..ms_host.len], ms_host);

        var ws_buf = try dev.allocShared(ws_host.len * @sizeOf(f32));
        defer ws_buf.deinit();
        try ws_buf.writeSlice(f32, ws_host);

        var y_buf = try dev.allocShared(@as(usize, n_dim) * @sizeOf(u16));
        defer y_buf.deinit();
        @memset(try y_buf.asBytesMut(), 0);

        const x_t = try kgdag.tensorFromRefractBuffer(&x_buf, &.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
        const w_t = try kgdag.tensorFromRefractBuffer(&w_buf, &.{ @intCast(n_dim), @intCast(w_row_bytes) }, .uint8);
        const ms_t = try kgdag.tensorFromRefractBuffer(&ms_buf, &.{ @intCast(n_dim), @intCast(ms_row_bytes) }, .uint8);
        const ws_t = try kgdag.tensorFromRefractBuffer(&ws_buf, &.{ @intCast(n_blks), @intCast(n_dim) }, .float32);
        const y_t = try kgdag.tensorFromRefractBuffer(&y_buf, &.{ @intCast(m_rows), @intCast(n_dim) }, .bfloat16);

        var cmd = try dev.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        _ = try rt.encodeHintGemvFcIntoRefract(&enc, .{
            .format = fmt,
            .x_in = x_t,
            .w_q = w_t,
            .w_ms = ms_t,
            .w_s = ws_t,
            .y_out = y_t,
        });
        enc.end();
        _ = try cmd.commitAndWait(null, "turbonax_kgdag_hint_gemv");

        const got_y = try y_buf.asSliceConst(u16);
        var max_rel_err: f32 = 0.0;
        for (0..n_dim) |row| {
            const got_f = config_mod.bf16ToF32(got_y[row]);
            const err = @abs(got_f - ref_y[row]) / @max(@abs(ref_y[row]), 1.0);
            if (err > max_rel_err) max_rel_err = err;
        }
        try std.testing.expect(max_rel_err < 1.5e-2);
    }

    // Also verify INT8 NAX HINT8 2D trunk GEMV (`turbonax_nax_int8.encodeGemv`) on the same shape!
    {
        var w_i8_buf = try dev.allocShared(@as(usize, n_dim) * @as(usize, k_dim));
        defer w_i8_buf.deinit();
        var ws_buf = try dev.allocShared(@as(usize, n_dim) * n_blks * @sizeOf(f32));
        defer ws_buf.deinit();
        var y_buf = try dev.allocShared(@as(usize, n_dim) * @sizeOf(u16));
        defer y_buf.deinit();

        const w_i8 = try w_i8_buf.asSliceMut(i8);
        const ws = try ws_buf.asSliceMut(f32);
        var ref_y: [n_dim]f32 = undefined;
        for (0..n_dim) |row| {
            var acc: f64 = 0.0;
            for (0..n_blks) |b| {
                const sc: f32 = 0.0078125 * @as(f32, @floatFromInt((row % 5) + 1));
                ws[b * n_dim + row] = sc;
                var b_acc: f64 = 0.0;
                for (0..256) |i| {
                    const qv: i8 = @intCast(@as(i32, @intCast(lcgNext(&rng) % 31)) - 15);
                    w_i8[row * k_dim + b * 256 + i] = qv;
                    b_acc += @as(f64, x_f32[b * 256 + i]) * @as(f64, @floatFromInt(qv));
                }
                acc += b_acc * @as(f64, sc);
            }
            ref_y[row] = @floatCast(acc);
        }
        @memset(try y_buf.asBytesMut(), 0);

        var cmd = try dev.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        _ = try rt.encodeHint8GemvIntoRefract(&enc, .{
            .x_in = try kgdag.tensorFromRefractBuffer(&x_buf, &.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16),
            .w_q = try kgdag.tensorFromRefractBuffer(&w_i8_buf, &.{ @intCast(n_dim), @intCast(k_dim) }, .int8),
            .w_s = try kgdag.tensorFromRefractBuffer(&ws_buf, &.{ @intCast(n_blks), @intCast(n_dim) }, .float32),
            .y_out = try kgdag.tensorFromRefractBuffer(&y_buf, &.{ @intCast(m_rows), @intCast(n_dim) }, .bfloat16),
        });
        enc.end();
        _ = try cmd.commitAndWait(null, "turbonax_kgdag_hint8_gemv");

        const got_y = try y_buf.asSliceConst(u16);
        var max_rel_err: f32 = 0.0;
        for (0..n_dim) |row| {
            const got_f = config_mod.bf16ToF32(got_y[row]);
            const err = @abs(got_f - ref_y[row]) / @max(@abs(ref_y[row]), 1.0);
            if (err > max_rel_err) max_rel_err = err;
        }
        try std.testing.expect(max_rel_err < 1.5e-2);
    }

    try std.testing.expectEqual(jit_mark.start, rt.runtimeCompileCount());
}

test "turbonax_hint: Metal 4.0 KGDAG turbonax_quant + turbonax_dense_int8 prefill GEMM parity (rt_jit == 0)" {
    const allocator = std.testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();

    var rt = try kgdag.TurboNaxKgdagRuntime.init(allocator);
    defer rt.deinit();
    const jit_mark = rt.markRuntimeCompiles();

    // 1. Exercise `turbonax_quant` signed FWHT H=256 rotation (`H_256 * D`) + block-256 symmetric
    //    INT8 quantize KGDAG (`encodeHint8Rot` -> barrier -> `encodeQuantB256`):
    //    - Orthogonal transform preserves per-block L2 norm (`||H_256 * D * x||_2 == ||x||_2`).
    //    - Symmetric INT8 quantize reconstructs `x_rot` within `<= 0.55 * scale` per element.
    const qm: u32 = 4;
    const qk: u32 = 2048;
    const q_elems: usize = @as(usize, qm) * @as(usize, qk);
    var x_in_buf = try dev.allocShared(q_elems * @sizeOf(u16));
    defer x_in_buf.deinit();
    var x_rot_buf = try dev.allocShared(q_elems * @sizeOf(f32));
    defer x_rot_buf.deinit();
    var q_out_buf = try dev.allocShared(q_elems);
    defer q_out_buf.deinit();
    var s_out_buf = try dev.allocShared((qk / 256) * qm * @sizeOf(f32));
    defer s_out_buf.deinit();

    var rng: u64 = 0x1357_9BDF_2468_ACE0;
    const x_in_bf16 = try x_in_buf.asSliceMut(u16);
    for (x_in_bf16) |*dst| {
        const v: f32 = (@as(f32, @floatFromInt(lcgNext(&rng) & 0xFF)) - 128.0) / 64.0;
        dst.* = config_mod.f32ToBf16(v);
    }

    const x_in_t = try kgdag.tensorFromRefractBuffer(&x_in_buf, &.{ @intCast(qm), @intCast(qk) }, .bfloat16);
    const x_rot_t = try kgdag.tensorFromRefractBuffer(&x_rot_buf, &.{ @intCast(qm), @intCast(qk) }, .float32);
    const q_out_t = try kgdag.tensorFromRefractBuffer(&q_out_buf, &.{ @intCast(qm), @intCast(qk) }, .int8);
    const s_out_t = try kgdag.tensorFromRefractBuffer(&s_out_buf, &.{ @intCast(qk / 256), @intCast(qm) }, .float32);

    {
        var cmd = try dev.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        _ = try rt.encodeHint8RotIntoRefract(&enc, .{ .x = x_in_t, .x_rot = x_rot_t });
        _ = try rt.encodeQuantB256IntoRefract(&enc, .{ .x = x_in_t, .q = q_out_t, .s = s_out_t });
        enc.end();
        _ = try cmd.commitAndWait(null, "turbonax_kgdag_quant");
    }

    const got_rot = try x_rot_buf.asSliceConst(f32);
    const got_q = try q_out_buf.asSliceConst(i8);
    const got_s = try s_out_buf.asSliceConst(f32);
    const q_n_blks: usize = qk / 256;
    for (0..qm) |r| {
        for (0..q_n_blks) |b| {
            var in_norm2: f64 = 0.0;
            var rot_norm2: f64 = 0.0;
            const sc = got_s[b * qm + r];
            try std.testing.expect(sc > 0.0 and std.math.isFinite(sc));
            for (0..256) |i| {
                const idx = r * qk + b * 256 + i;
                const xi = config_mod.bf16ToF32(x_in_bf16[idx]);
                const ri = got_rot[idx];
                in_norm2 += @as(f64, xi) * @as(f64, xi);
                rot_norm2 += @as(f64, ri) * @as(f64, ri);
                const deq = @as(f32, @floatFromInt(got_q[idx])) * sc;
                try std.testing.expect(@abs(deq - ri) <= 0.51 * sc + 1e-5);
            }
            const rel_norm_err = @abs(rot_norm2 - in_norm2) / @max(in_norm2, 1e-6);
            try std.testing.expect(rel_norm_err < 1e-4);
        }
    }

    // 2. Exercise `turbonax_dense_int8` NAX INT8 prefill GEMM KGDAG (`encodeGemmMode01`, M=64, N=128, K=256).
    const gm: u32 = 64;
    const gn: u32 = 128;
    const gk: u32 = 256;
    _ = try rt.prewarmDenseGemmMode01(true, .float32, gm, gn, gk, .default);

    var gx_buf = try dev.allocShared(@as(usize, gm) * @as(usize, gk));
    defer gx_buf.deinit();
    var gw_buf = try dev.allocShared(@as(usize, gn) * @as(usize, gk));
    defer gw_buf.deinit();
    var gxs_buf = try dev.allocShared(@as(usize, gm) * @sizeOf(f32));
    defer gxs_buf.deinit();
    var gws_buf = try dev.allocShared(@as(usize, gn) * @sizeOf(f32));
    defer gws_buf.deinit();
    var gy_buf = try dev.allocShared(@as(usize, gm) * @as(usize, gn) * @sizeOf(f32));
    defer gy_buf.deinit();

    const gx = try gx_buf.asSliceMut(i8);
    const gw = try gw_buf.asSliceMut(i8);
    const gxs = try gxs_buf.asSliceMut(f32);
    const gws = try gws_buf.asSliceMut(f32);
    for (gx) |*v| v.* = @intCast(@as(i32, @intCast(lcgNext(&rng) % 15)) - 7);
    for (gw) |*v| v.* = @intCast(@as(i32, @intCast(lcgNext(&rng) % 15)) - 7);
    for (gxs, 0..) |*v, i| v.* = 0.015625 * @as(f32, @floatFromInt((i % 5) + 1));
    for (gws, 0..) |*v, i| v.* = 0.03125 * @as(f32, @floatFromInt((i % 4) + 1));
    @memset(try gy_buf.asBytesMut(), 0);

    {
        var cmd = try dev.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        _ = try rt.encodeDenseGemmMode01IntoRefract(&enc, .{
            .x = try kgdag.tensorFromRefractBuffer(&gx_buf, &.{ @intCast(gm), @intCast(gk) }, .int8),
            .w = try kgdag.tensorFromRefractBuffer(&gw_buf, &.{ @intCast(gn), @intCast(gk) }, .int8),
            .xs = try kgdag.tensorFromRefractBuffer(&gxs_buf, &.{@intCast(gm)}, .float32),
            .ws = try kgdag.tensorFromRefractBuffer(&gws_buf, &.{@intCast(gn)}, .float32),
            .y = try kgdag.tensorFromRefractBuffer(&gy_buf, &.{ @intCast(gm), @intCast(gn) }, .float32),
            .route = .default,
        });
        enc.end();
        _ = try cmd.commitAndWait(null, "turbonax_kgdag_dense_int8");
    }

    const got_gy = try gy_buf.asSliceConst(f32);
    var max_gemm_err: f32 = 0.0;
    for (0..gm) |r| {
        for (0..gn) |col| {
            var acc: i32 = 0;
            for (0..gk) |kk| {
                acc += @as(i32, gx[r * gk + kk]) * @as(i32, gw[col * gk + kk]);
            }
            const ref = @as(f32, @floatFromInt(acc)) * gxs[r] * gws[col];
            const err = @abs(got_gy[r * gn + col] - ref);
            if (err > max_gemm_err) max_gemm_err = err;
        }
    }
    try std.testing.expect(max_gemm_err < 1e-4);
    try std.testing.expectEqual(jit_mark.start, rt.runtimeCompileCount());
}

test "turbonax_hint: Metal 4.0 KGDAG refract_ple NGRAM-HINT4 gather GPU 0-ULP parity (F32 & BF16, rt_jit == 0)" {
    const allocator = std.testing.allocator;
    var dev = try metal.Device.initDefault();
    defer dev.deinit();

    var rt = try kgdag.TurboNaxKgdagRuntime.init(allocator);
    defer rt.deinit();
    const jit_mark = rt.markRuntimeCompiles();

    const seq_len: u32 = 3;
    const n_heads: u32 = 4;
    const head_dim: u32 = 128;
    const rows_per_head: usize = 8;
    const head_bytes = rows_per_head * th.NGRAM_HINT4_ROW_BYTES;
    const total_table_bytes = std.mem.alignForward(usize, @as(usize, n_heads) * head_bytes, 64);

    var table_buf = try dev.allocShared(total_table_bytes);
    defer table_buf.deinit();
    const table_raw = try table_buf.asBytesMut();
    @memset(table_raw, 0);

    var w_offs: [n_heads]u64 = undefined;
    var rng: u64 = 0xABCD_EF01_2345_6789;
    for (0..n_heads) |h| {
        w_offs[h] = @intCast(h * head_bytes);
        for (0..rows_per_head) |r| {
            var codes: [128]u8 = undefined;
            var sels: [8]u8 = undefined;
            for (&codes) |*c| c.* = @intCast(lcgNext(&rng) & 0xF);
            for (&sels) |*s| s.* = @intCast(lcgNext(&rng) & 0xFF);
            const sc: f32 = 0.0078125 * @as(f32, @floatFromInt(((h + r) % 7) + 1));
            const off = h * head_bytes + r * th.NGRAM_HINT4_ROW_BYTES;
            th.encodeNgramHint4Row(&codes, &sels, sc, table_raw[off..][0..th.NGRAM_HINT4_ROW_BYTES]);
        }
    }

    var row_ids_buf = try dev.allocShared(@as(usize, seq_len) * @as(usize, n_heads) * @sizeOf(u32));
    defer row_ids_buf.deinit();
    const row_ids = try row_ids_buf.asSliceMut(u32);
    for (0..seq_len) |m| {
        for (0..n_heads) |h| {
            row_ids[m * n_heads + h] = @intCast((m * 3 + h * 5) % rows_per_head);
        }
    }

    const out_elems = @as(usize, seq_len) * @as(usize, n_heads) * @as(usize, head_dim);
    var out_f32_buf = try dev.allocShared(out_elems * @sizeOf(f32));
    defer out_f32_buf.deinit();
    @memset(try out_f32_buf.asBytesMut(), 0);

    var out_bf16_buf = try dev.allocShared(out_elems * @sizeOf(u16));
    defer out_bf16_buf.deinit();
    @memset(try out_bf16_buf.asBytesMut(), 0);

    var cmd = try dev.beginCommandBuffer();
    defer cmd.deinit();
    var enc = try cmd.beginComputeEncoder();
    _ = try rt.encodePleGatherHint4F32IntoRefract(
        &enc,
        metal.BufferSlice.whole(&table_buf),
        metal.BufferSlice.whole(&row_ids_buf),
        metal.BufferSlice.whole(&out_f32_buf),
        &w_offs,
        seq_len,
        n_heads,
        head_dim,
    );
    _ = try rt.encodePleGatherHint4Bf16IntoRefract(
        &enc,
        metal.BufferSlice.whole(&table_buf),
        metal.BufferSlice.whole(&row_ids_buf),
        metal.BufferSlice.whole(&out_bf16_buf),
        &w_offs,
        seq_len,
        n_heads,
        head_dim,
    );
    enc.end();
    _ = try cmd.commitAndWait(null, "refract_ple_kgdag_gather_hint4");

    const got_f32 = try out_f32_buf.asSliceConst(f32);
    const got_bf16 = try out_bf16_buf.asSliceConst(u16);
    for (0..seq_len) |m| {
        for (0..n_heads) |h| {
            const rid = row_ids[m * n_heads + h];
            const off = @as(usize, @intCast(w_offs[h])) + @as(usize, rid) * th.NGRAM_HINT4_ROW_BYTES;
            var ref_f32: [128]f32 = undefined;
            var ref_bf16: [128]u16 = undefined;
            th.decodeNgramHint4RowF32(table_raw[off..][0..th.NGRAM_HINT4_ROW_BYTES], &ref_f32);
            th.decodeNgramHint4RowBf16(table_raw[off..][0..th.NGRAM_HINT4_ROW_BYTES], &ref_bf16);
            const base = (m * n_heads + h) * head_dim;
            for (0..head_dim) |j| {
                try std.testing.expectEqual(@as(u32, @bitCast(ref_f32[j])), @as(u32, @bitCast(got_f32[base + j])));
                try std.testing.expectEqual(ref_bf16[j], got_bf16[base + j]);
            }
        }
    }

    // Fail-closed `op_contract` refusal: head_dim > 128 must be rejected cleanly.
    var bad_cmd = try dev.beginCommandBuffer();
    defer bad_cmd.deinit();
    var bad_enc = try bad_cmd.beginComputeEncoder();
    try std.testing.expectError(error.InvalidShape, rt.encodePleGatherHint4F32IntoRefract(
        &bad_enc,
        metal.BufferSlice.whole(&table_buf),
        metal.BufferSlice.whole(&row_ids_buf),
        metal.BufferSlice.whole(&out_f32_buf),
        &w_offs,
        seq_len,
        n_heads,
        256,
    ));
    bad_enc.end();

    try std.testing.expectEqual(jit_mark.start, rt.runtimeCompileCount());
}
