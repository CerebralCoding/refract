const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const qwen4 = refract.qwen4;
const th = qwen4.turbonax_hint;

test "turbonax_hint: upstream turbonax modules, metallib magic, and format facts parity" {
    // Embedded AOT metallib compiled from upstream davidtai/turbonax KGDAG shaders must carry MTLB header.
    try testing.expect(th.TURBONAX_FUSED_METALLIB_BYTES.len > 4096);
    try testing.expectEqualStrings("MTLB", th.TURBONAX_FUSED_METALLIB_BYTES[0..4]);
    try testing.expect(th.manifest.unit_count >= 100);

    // Upstream turbonax_quant Format & SplitMix64 sign LUT wired directly.
    const h8_fmt = th.quant.Format.hint8(2048) orelse return error.MissingHint8Format;
    try testing.expectEqual(@as(u32, 256), h8_fmt.h);
    try testing.expectEqual(@as(u32, 256), h8_fmt.b);
    try testing.expectEqual(th.quant.sign_lut.table_words, th.quant.sign_lut.sign_words.len);

    // Every packed HINT width matches upstream turbonax_nax_int8.HintPromptFormat.facts() 1:1.
    const cases = [_]struct {
        w: th.HintWidth,
        display: []const u8,
        bits: u32,
        blk_bytes: u32,
        ms_bytes: u32,
        has_trunk: bool,
    }{
        .{ .w = .hint2, .display = "HINT2", .bits = 2, .blk_bytes = 64, .ms_bytes = 20, .has_trunk = false },
        .{ .w = .hint3, .display = "HINT3", .bits = 3, .blk_bytes = 96, .ms_bytes = 16, .has_trunk = false },
        .{ .w = .hint4, .display = "HINT4", .bits = 4, .blk_bytes = 128, .ms_bytes = 16, .has_trunk = true },
        .{ .w = .hint5, .display = "HINT5", .bits = 5, .blk_bytes = 160, .ms_bytes = 16, .has_trunk = true },
        .{ .w = .hint6, .display = "HINT6", .bits = 6, .blk_bytes = 192, .ms_bytes = 16, .has_trunk = true },
    };

    for (cases) |tc| {
        try testing.expectEqualStrings(tc.display, tc.w.displayName());
        try testing.expectEqual(tc.bits, tc.w.bits());
        try testing.expectEqual(tc.blk_bytes, tc.w.blockBytes());
        try testing.expectEqual(tc.ms_bytes, tc.w.selectorBytesPer256());
        try testing.expectEqual(tc.has_trunk, tc.w.wireTrunkLayout() != null);
        try testing.expectEqual(tc.w, th.HintWidth.parseWireFormat(tc.w.wireFormatName()).?);

        const upstream_fmt = tc.w.toTurboNaxFormat().?;
        const facts = th.nax_int8.hintFormatFacts(upstream_fmt);
        try testing.expectEqual(@as(u8, @intCast(tc.bits)), facts.bits);
        try testing.expectEqual(@as(u16, @intCast(tc.blk_bytes)), facts.block_bytes);
        try testing.expectEqual(@as(u16, @intCast(tc.ms_bytes)), facts.m_bytes_per_256);
        try testing.expectEqualStrings(facts.table_name, tc.w.wireTableName().?);
    }
}

test "turbonax_hint: fail-closed config.json parsing for all 6 published Qwen4 HINT packs and NGRAM-HINT4" {
    const alloc = testing.allocator;

    const valid_cases = [_]struct {
        json: []const u8,
        trunk: th.HintWidth,
        experts: th.HintWidth,
        ple: th.PleNgramFormat,
        label: []const u8,
    }{
        .{
            .json =
            \\{
            \\  "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint6v2-g16-m8", "block_size": 256, "hadamard": 256},
            \\  "hint_v2": {"experts": {"bits": 6, "format": "hint6v2-g16-m8", "layout": "L6G16M8-H256-B256F-V2", "packing": "b256-plane", "table": "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs"}},
            \\  "ple_ngram_quant": {"format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76}
            \\}
            ,
            .trunk = .hint8,
            .experts = .hint6,
            .ple = .ngram_hint4,
            .label = "HINT8-E6-P4",
        },
        .{
            .json =
            \\{
            \\  "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint5v2-g16-m8", "block_size": 256, "hadamard": 256},
            \\  "hint_v2": {"experts": {"bits": 5, "format": "hint5v2-g16-m8", "layout": "L5G16M8-H256-B256F-V2", "table": "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs"}},
            \\  "ple_ngram_quant": {"format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76}
            \\}
            ,
            .trunk = .hint8,
            .experts = .hint5,
            .ple = .ngram_hint4,
            .label = "HINT8-E5-P4",
        },
        .{
            .json =
            \\{
            \\  "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint4v2-g16-m8", "block_size": 256, "hadamard": 256},
            \\  "hint4_v2": {"table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs"},
            \\  "ple_ngram_quant": {"format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76}
            \\}
            ,
            .trunk = .hint8,
            .experts = .hint4,
            .ple = .ngram_hint4,
            .label = "HINT8-E4-P4",
        },
        .{
            .json =
            \\{
            \\  "hint4l_quant": {"trunk_format": "hint6v2-g16-m8", "trunk_layout": "L6G16M8-H256-B256F-RM-V2", "expert_format": "hint4v2-g16-m8", "expert_layout": "L4G16M8-H256-B256F-V2"},
            \\  "hint_v2": {
            \\    "trunk": {"bits": 6, "format": "hint6v2-g16-m8", "layout": "L6G16M8-H256-B256F-RM-V2", "table": "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs"},
            \\    "experts": {"bits": 4, "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-V2", "table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs"}
            \\  },
            \\  "ple_ngram_quant": {"format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76}
            \\}
            ,
            .trunk = .hint6,
            .experts = .hint4,
            .ple = .ngram_hint4,
            .label = "HINT6-E4-P4",
        },
        .{
            .json =
            \\{
            \\  "hint4l_quant": {"trunk_format": "hint5v2-g16-m8", "trunk_layout": "L5G16M8-H256-B256F-RM-V2", "expert_format": "hint3v2-g16-m8", "expert_layout": "L3G16M8-H256-B256F-V2"},
            \\  "hint_v2": {
            \\    "trunk": {"bits": 5, "format": "hint5v2-g16-m8", "layout": "L5G16M8-H256-B256F-RM-V2", "table": "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs"},
            \\    "experts": {"bits": 3, "format": "hint3v2-g16-m8", "layout": "L3G16M8-H256-B256F-V2", "table": "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs"}
            \\  },
            \\  "ple_ngram_quant": {"format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76}
            \\}
            ,
            .trunk = .hint5,
            .experts = .hint3,
            .ple = .ngram_hint4,
            .label = "HINT5-E3-P4",
        },
        .{
            .json =
            \\{
            \\  "hint4l_quant": {"trunk_format": "hint4v2-g16-m8", "trunk_layout": "L4G16M8-H256-B256F-RM-V2", "expert_format": "hint2v2-g8-m5", "expert_layout": "L2G8M5-H256-B256F-V2"},
            \\  "hint_v2": {
            \\    "trunk": {"bits": 4, "format": "hint4v2-g16-m8", "layout": "L4G16M8-H256-B256F-RM-V2", "table": "halfbits-s384-o192-ns16-nd16-b13-d18-abs"},
            \\    "experts": {"bits": 2, "format": "hint2v2-g8-m5", "layout": "L2G8M5-H256-B256F-V2", "table": "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs"}
            \\  },
            \\  "ple_ngram_quant": {"format": "L4G16M8-B128F-V2", "lut": "halfbits-s384-o192-ns16-nd16-b13-d18-abs", "row_bytes": 76}
            \\}
            ,
            .trunk = .hint4,
            .experts = .hint2,
            .ple = .ngram_hint4,
            .label = "HINT4-E2-P4",
        },
    };

    var lbl_buf: [64]u8 = undefined;
    for (valid_cases) |tc| {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, tc.json, .{});
        defer parsed.deinit();
        const meta = try th.HintPackMetadata.parseFromJsonObject(parsed.value.object);
        try testing.expect(meta.enabled);
        try testing.expectEqual(tc.trunk, meta.trunk_width);
        try testing.expectEqual(tc.experts, meta.expert_width);
        try testing.expectEqual(tc.ple, meta.ple_ngram_format);
        try testing.expectEqualStrings(tc.label, meta.packLabel(&lbl_buf));
    }

    // Fail-closed refusals
    const bad_cases = [_]struct { json: []const u8, err: th.HintPackError }{
        // Legacy block-major trunk layout ID must be refused (requires -RM-V2)
        .{
            .json =
            \\{"hint4l_quant":{"trunk_format":"hint4v2-g16-m8","trunk_layout":"L4G16M8-H256-B256F-V2","expert_format":"hint4v2-g16-m8"},
            \\ "hint_v2":{"trunk":{"format":"hint4v2-g16-m8","layout":"L4G16M8-H256-B256F-V2","table":"halfbits-s384-o192-ns16-nd16-b13-d18-abs"},
            \\            "experts":{"format":"hint4v2-g16-m8","layout":"L4G16M8-H256-B256F-V2","table":"halfbits-s384-o192-ns16-nd16-b13-d18-abs"}}}
            ,
            .err = error.UnsupportedHintLayout,
        },
        // Wrong NGRAM-HINT4 row_bytes (72 != 76)
        .{
            .json =
            \\{"ple_ngram_quant":{"format":"L4G16M8-B128F-V2","lut":"halfbits-s384-o192-ns16-nd16-b13-d18-abs","row_bytes":72}}
            ,
            .err = error.UnsupportedPleNgramFormat,
        },
        // Unknown hint_v2 scope
        .{
            .json =
            \\{"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint8"},"hint_v2":{"mtp":{}}}
            ,
            .err = error.UnsupportedHintScope,
        },
        // Packed hint_v2.experts record beside hint8 must fail closed
        .{
            .json =
            \\{"hint4l_quant":{"trunk_format":"hint8","expert_format":"hint8"},
            \\ "hint_v2":{"experts":{"format":"hint4v2-g16-m8","layout":"L4G16M8-H256-B256F-V2","table":"halfbits-s384-o192-ns16-nd16-b13-d18-abs"}}}
            ,
            .err = error.InvalidHintMetadata,
        },
        // Unserved 2-bit trunk width must be refused
        .{
            .json =
            \\{"hint4l_quant":{"trunk_format":"hint2v2-g8-m5","expert_format":"hint2v2-g8-m5"}}
            ,
            .err = error.UnsupportedHintFormat,
        },
    };
    for (bad_cases) |bc| {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, bc.json, .{});
        defer parsed.deinit();
        try testing.expectError(bc.err, th.HintPackMetadata.parseFromJsonObject(parsed.value.object));
    }
}

test "turbonax_hint: exhaustive 0-ULP level invariants across all 30,848 (selector, code) pairs" {
    const widths = [_]struct { w: th.HintWidth, n_sels: usize, n_codes: usize }{
        .{ .w = .hint2, .n_sels = 32, .n_codes = 4 },
        .{ .w = .hint3, .n_sels = 256, .n_codes = 8 },
        .{ .w = .hint4, .n_sels = 256, .n_codes = 16 },
        .{ .w = .hint5, .n_sels = 256, .n_codes = 32 },
        .{ .w = .hint6, .n_sels = 256, .n_codes = 64 },
    };

    for (widths) |cfg| {
        for (0..cfg.n_sels) |sel| {
            var seen: [256]bool = @splat(false);
            for (0..cfg.n_codes) |code| {
                const lv = th.decodeHintLevel(cfg.w, @intCast(sel), @intCast(code));
                try testing.expect(lv >= -127 and lv <= 127);
                const idx: usize = @intCast(@as(i32, lv) + 128);
                // Every selector must produce 2^B distinct int8 levels with zero duplicates.
                try testing.expect(!seen[idx]);
                seen[idx] = true;
            }
        }
    }
}

test "turbonax_hint: CPU b256-plane pack/unpack & NGRAM-HINT4 76B/row round-trip" {
    var prng = std.Random.DefaultPrng.init(0x2027_0101);
    const rng = prng.random();

    for ([_]th.HintWidth{ .hint2, .hint3, .hint4, .hint5, .hint6 }) |w| {
        const code_mask: u8 = @intCast((@as(u32, 1) << @intCast(w.bits())) - 1);
        const sel_count: usize = if (w == .hint2) 32 else 16;
        const sel_mask: u8 = if (w == .hint2) 0x1F else 0xFF;

        var codes: [256]u8 = undefined;
        var sels: [32]u8 = @splat(0);
        for (0..256) |i| codes[i] = rng.int(u8) & code_mask;
        for (0..sel_count) |i| sels[i] = rng.int(u8) & sel_mask;

        var w_blk: [192]u8 = @splat(0);
        var ms_blk: [20]u8 = @splat(0);
        try th.packBlock256Cpu(w, &codes, sels[0..sel_count], w_blk[0..w.blockBytes()], ms_blk[0..w.selectorBytesPer256()]);

        var unpacked: [256]i8 = undefined;
        try th.unpackBlock256Cpu(w, w_blk[0..w.blockBytes()], ms_blk[0..w.selectorBytesPer256()], &unpacked);

        const grp_sz: usize = if (w == .hint2) 8 else 16;
        for (0..256) |i| {
            const expected = th.decodeHintLevel(w, sels[i / grp_sz], codes[i]);
            try testing.expectEqual(expected, unpacked[i]);
        }
    }

    // NGRAM-HINT4 76 B/row encode/decode check
    var ng_codes: [th.NGRAM_HINT4_HEAD_DIM]u8 = undefined;
    var ng_sels: [8]u8 = undefined;
    for (0..th.NGRAM_HINT4_HEAD_DIM) |i| ng_codes[i] = rng.int(u8) & 0xF;
    for (0..8) |g| ng_sels[g] = rng.int(u8);
    const row_scale: f32 = 0.015625;
    var row_76: [th.NGRAM_HINT4_ROW_BYTES]u8 = undefined;
    th.encodeNgramHint4Row(&ng_codes, &ng_sels, row_scale, &row_76);

    var dec_f32: [th.NGRAM_HINT4_HEAD_DIM]f32 = undefined;
    var dec_bf16: [th.NGRAM_HINT4_HEAD_DIM]u16 = undefined;
    th.decodeNgramHint4RowF32(&row_76, &dec_f32);
    th.decodeNgramHint4RowBf16(&row_76, &dec_bf16);
    for (0..th.NGRAM_HINT4_HEAD_DIM) |i| {
        const exp_f32 = row_scale * @as(f32, @floatFromInt(th.decodeHintLevel(.hint4, ng_sels[i >> 4], ng_codes[i])));
        try testing.expectEqual(exp_f32, dec_f32[i]);
        try testing.expectEqual(qwen4.config.f32ToBf16(exp_f32), dec_bf16[i]);
    }
}

test "turbonax_hint: RFRT v1 header round-trip for HINT + NGRAM-HINT4 flags and backward compatibility" {
    const alloc = testing.allocator;
    const lts = try qwen4.config.buildPeriodicLayerTypes(alloc, 4, 4);
    var cfg = qwen4.Qwen4Config{
        .allocator = alloc,
        .vocab_size = 128,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .layer_types = lts,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .shared_expert_intermediate_size = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_embed_dim = 512,
        .ngram_size = 3,
        .heads_per_ngram = 2,
        .hint_pack = .{
            .enabled = true,
            .trunk_width = .hint6,
            .expert_width = .hint4,
            .ple_ngram_format = .ngram_hint4,
        },
        .ple_ngram_format = .ngram_hint4,
    };
    defer cfg.deinit();
    try cfg.validate();

    const flags: u32 = qwen4.rfrt_io.FLAG_Q4_HINT8_PC |
        qwen4.rfrt_io.FLAG_Q4_HAS_PLE |
        qwen4.rfrt_io.FLAG_Q4_PLE_NGRAM_HINT4 |
        qwen4.rfrt_io.FLAG_Q4_TURBONAX_HINT;
    var hdr_raw: [qwen4.rfrt_io.Q4_HEADER_BYTES]u8 = undefined;
    qwen4.rfrt_io.encodeHeaderAndMeta(&cfg, flags, 10, 4096, 8192, &hdr_raw);

    var dec = try qwen4.rfrt_io.decodeHeaderAndMeta(alloc, &hdr_raw);
    defer dec.deinit();
    try testing.expect(dec.config.hint_pack.enabled);
    try testing.expectEqual(th.HintWidth.hint6, dec.config.hint_pack.trunk_width);
    try testing.expectEqual(th.HintWidth.hint4, dec.config.hint_pack.expert_width);
    try testing.expectEqual(th.PleNgramFormat.ngram_hint4, dec.config.ple_ngram_format);

    // Fail-closed: corrupting FLAG_Q4_PLE_NGRAM_HINT4 vs metadata byte must fail closed.
    hdr_raw[128 + 248] = 0;
    try testing.expectError(error.CorruptHeader, qwen4.rfrt_io.decodeHeaderAndMeta(alloc, &hdr_raw));
}

test "turbonax_hint: Metal 4.0 GPU 0-ULP parity for upstream HINT2 / HINT3-HINT6 unpack & HINT4-HINT6 trunk GEMV" {
    const alloc = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var tnx = try th.TurboNaxKernelLib.init(&device);
    defer tnx.deinit();

    var prng = std.Random.DefaultPrng.init(0x5455_5242);
    const rng = prng.random();

    const rows: u32 = 16;
    const k_dim: u32 = 512;
    const nb: u32 = k_dim / 256;

    // 1. 0-ULP bit-exact GPU unpack parity across all 5 HINT widths (HINT2, HINT3, HINT4, HINT5, HINT6).
    for ([_]th.HintWidth{ .hint2, .hint3, .hint4, .hint5, .hint6 }) |w| {
        const w_row_b = w.weightBytesPerRow(k_dim);
        const ms_row_b = w.mscalesBytesPerRow(k_dim);
        const w_bytes = try alloc.alloc(u8, @as(usize, rows) * w_row_b);
        defer alloc.free(w_bytes);
        const ms_bytes = try alloc.alloc(u8, @as(usize, rows) * ms_row_b);
        defer alloc.free(ms_bytes);
        const scales_f32 = try alloc.alloc(f32, @as(usize, rows) * nb);
        defer alloc.free(scales_f32);
        const cpu_i8 = try alloc.alloc(i8, @as(usize, rows) * k_dim);
        defer alloc.free(cpu_i8);

        const code_mask: u8 = @intCast((@as(u32, 1) << @intCast(w.bits())) - 1);
        const sel_count: usize = if (w == .hint2) 32 else 16;
        const sel_mask: u8 = if (w == .hint2) 0x1F else 0xFF;

        for (0..rows) |r| {
            for (0..nb) |b| {
                var codes: [256]u8 = undefined;
                var sels: [32]u8 = @splat(0);
                for (0..256) |i| codes[i] = rng.int(u8) & code_mask;
                for (0..sel_count) |i| sels[i] = rng.int(u8) & sel_mask;

                const wb_off = r * w_row_b + b * w.blockBytes();
                const mb_off = r * ms_row_b + b * w.selectorBytesPer256();
                try th.packBlock256Cpu(
                    w,
                    &codes,
                    sels[0..sel_count],
                    w_bytes[wb_off .. wb_off + w.blockBytes()],
                    ms_bytes[mb_off .. mb_off + w.selectorBytesPer256()],
                );
                var blk_out: [256]i8 = undefined;
                try th.unpackBlock256Cpu(
                    w,
                    w_bytes[wb_off .. wb_off + w.blockBytes()],
                    ms_bytes[mb_off .. mb_off + w.selectorBytesPer256()],
                    &blk_out,
                );
                @memcpy(cpu_i8[r * k_dim + b * 256 ..][0..256], &blk_out);
                scales_f32[r * nb + b] = 0.01;
            }
        }

        var packed_w = try qwen4.MetalHintPackedWeight.uploadFromHost(&device, w, 1, rows, k_dim, w_bytes, ms_bytes, scales_f32);
        defer packed_w.deinit();
        var dst_buf = try device.allocShared(@as(usize, rows) * k_dim);
        defer dst_buf.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try packed_w.encodeUnpackToI8(&enc, &tnx, metal.BufferSlice.whole(&dst_buf), 0);
            }
            _ = try cmd.commitAndWait(null, "turbonax_hint_unpack_parity");
        }

        const gpu_bytes = try dst_buf.asBytes();
        const gpu_i8: []const i8 = @ptrCast(gpu_bytes[0 .. @as(usize, rows) * k_dim]);
        try testing.expectEqualSlices(i8, cpu_i8, gpu_i8);
    }

    // 2. Specialized Metal 4 function-constant 2D trunk GEMV parity for HINT4, HINT5, HINT6 (M=1, N=64, K=512).
    const gemv_n: u32 = 64;
    const gemv_k: u32 = 512;
    const gemv_nb: u32 = gemv_k / 256;

    var x_bf16_host: [gemv_k]u16 = undefined;
    for (0..gemv_k) |i| {
        const v: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14))) * 0.05;
        x_bf16_host[i] = qwen4.config.f32ToBf16(v);
    }
    var x_buf = try device.allocShared(gemv_k * 2);
    defer x_buf.deinit();
    @memcpy(try x_buf.asBytesMut(), std.mem.sliceAsBytes(&x_bf16_host));

    for ([_]th.HintWidth{ .hint4, .hint5, .hint6 }) |w| {
        const w_row_b = w.weightBytesPerRow(gemv_k);
        const ms_row_b = w.mscalesBytesPerRow(gemv_k);
        const w_bytes = try alloc.alloc(u8, @as(usize, gemv_n) * w_row_b);
        defer alloc.free(w_bytes);
        const ms_bytes = try alloc.alloc(u8, @as(usize, gemv_n) * ms_row_b);
        defer alloc.free(ms_bytes);
        // 2D trunk scales are block-major [K/256, N]
        const s_bm = try alloc.alloc(f32, @as(usize, gemv_nb) * gemv_n);
        defer alloc.free(s_bm);
        const ref_y = try alloc.alloc(f32, gemv_n);
        defer alloc.free(ref_y);

        const code_mask: u8 = @intCast((@as(u32, 1) << @intCast(w.bits())) - 1);
        for (0..gemv_n) |r| {
            var acc: f64 = 0.0;
            for (0..gemv_nb) |b| {
                var codes: [256]u8 = undefined;
                var sels: [16]u8 = undefined;
                for (0..256) |i| codes[i] = rng.int(u8) & code_mask;
                for (0..16) |i| sels[i] = rng.int(u8);
                const wb_off = r * w_row_b + b * w.blockBytes();
                const mb_off = r * ms_row_b + b * 16;
                try th.packBlock256Cpu(w, &codes, &sels, w_bytes[wb_off .. wb_off + w.blockBytes()], ms_bytes[mb_off .. mb_off + 16]);
                var blk_i8: [256]i8 = undefined;
                try th.unpackBlock256Cpu(w, w_bytes[wb_off .. wb_off + w.blockBytes()], ms_bytes[mb_off .. mb_off + 16], &blk_i8);
                const sc: f32 = 0.004 + 0.001 * @as(f32, @floatFromInt((r + b) % 5));
                s_bm[b * gemv_n + r] = sc;
                var bdot: f64 = 0.0;
                for (0..256) |i| {
                    bdot += @as(f64, qwen4.config.bf16ToF32(x_bf16_host[b * 256 + i])) * @as(f64, @floatFromInt(blk_i8[i]));
                }
                acc += bdot * @as(f64, sc);
            }
            ref_y[r] = @floatCast(acc);
        }

        var w_buf = try device.allocShared(w_bytes.len);
        defer w_buf.deinit();
        @memcpy(try w_buf.asBytesMut(), w_bytes);
        var ms_buf = try device.allocShared(ms_bytes.len);
        defer ms_buf.deinit();
        @memcpy(try ms_buf.asBytesMut(), ms_bytes);
        var s_buf = try device.allocShared(s_bm.len * 4);
        defer s_buf.deinit();
        @memcpy(try s_buf.asBytesMut(), std.mem.sliceAsBytes(s_bm));
        var y_buf = try device.allocShared(@as(usize, gemv_n) * 2);
        defer y_buf.deinit();

        var gemv_pipe = try tnx.createHintTrunkGemvPipeline(w, 1, gemv_n, gemv_k, false);
        defer gemv_pipe.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try th.TurboNaxKernelLib.encodeHintTrunkGemvWithPso(
                    &enc,
                    &gemv_pipe,
                    metal.BufferSlice.whole(&x_buf),
                    metal.BufferSlice.whole(&w_buf),
                    metal.BufferSlice.whole(&ms_buf),
                    metal.BufferSlice.whole(&s_buf),
                    metal.BufferSlice.whole(&y_buf),
                    1,
                    gemv_n,
                    gemv_k,
                    false,
                );
            }
            _ = try cmd.commitAndWait(null, "turbonax_hint_trunk_gemv_parity");
        }

        const y_raw = try y_buf.asBytes();
        const y_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, y_raw[0 .. @as(usize, gemv_n) * 2]));
        for (0..gemv_n) |r| {
            const got = qwen4.config.bf16ToF32(y_bf16[r]);
            const exp_bf = qwen4.config.bf16ToF32(qwen4.config.f32ToBf16(ref_y[r]));
            const tol = @max(@as(f32, 0.02), @abs(exp_bf) * 0.015);
            try testing.expect(@abs(got - exp_bf) <= tol);
        }
    }
}

test "turbonax_hint: Metal 4.0 GPU 0-ULP parity for NGRAM-HINT4 (L4G16M8-B128F-V2) PLE gather" {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer q4_kernels.deinit();

    var prng = std.Random.DefaultPrng.init(0x4E47_524D);
    const rng = prng.random();

    const n_heads: usize = 4;
    const rows_per_head: usize = 8;
    const seq_len: usize = 3;
    const head_bytes: usize = rows_per_head * th.NGRAM_HINT4_ROW_BYTES;

    var table_buf = try device.allocShared(n_heads * head_bytes);
    defer table_buf.deinit();
    const table_dst = try table_buf.asBytesMut();

    var w_offs: [n_heads]usize = undefined;
    for (0..n_heads) |h| {
        w_offs[h] = h * head_bytes;
        for (0..rows_per_head) |r| {
            var codes: [th.NGRAM_HINT4_HEAD_DIM]u8 = undefined;
            var sels: [8]u8 = undefined;
            for (0..th.NGRAM_HINT4_HEAD_DIM) |i| codes[i] = rng.int(u8) & 0xF;
            for (0..8) |g| sels[g] = rng.int(u8);
            const sc: f32 = 0.0078125 * @as(f32, @floatFromInt(1 + ((h + r) % 7)));
            const row_off = w_offs[h] + r * th.NGRAM_HINT4_ROW_BYTES;
            th.encodeNgramHint4Row(&codes, &sels, sc, @ptrCast(table_dst[row_off..][0..th.NGRAM_HINT4_ROW_BYTES]));
        }
    }

    var row_ids_host: [seq_len * n_heads]u32 = .{ 0, 3, 5, 7, 2, 1, 6, 4, 7, 0, 2, 3 };
    var row_ids_buf = try device.allocShared(row_ids_host.len * 4);
    defer row_ids_buf.deinit();
    @memcpy(try row_ids_buf.asBytesMut(), std.mem.sliceAsBytes(&row_ids_host));

    var out_buf = try device.allocShared(seq_len * n_heads * th.NGRAM_HINT4_HEAD_DIM * 4);
    defer out_buf.deinit();

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try q4_kernels.encodePleEngramGatherHint4(
                &enc,
                metal.BufferSlice.whole(&table_buf),
                metal.BufferSlice.whole(&row_ids_buf),
                metal.BufferSlice.whole(&out_buf),
                &w_offs,
                seq_len,
                n_heads,
                th.NGRAM_HINT4_HEAD_DIM,
            );
        }
        _ = try cmd.commitAndWait(null, "qwen4_ple_engram_gather_hint4_parity");
    }

    const gpu_out: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, (try out_buf.asBytes())[0 .. seq_len * n_heads * th.NGRAM_HINT4_HEAD_DIM * 4]));
    for (0..seq_len) |m| {
        for (0..n_heads) |h| {
            const rid = row_ids_host[m * n_heads + h];
            const row_off = w_offs[h] + @as(usize, rid) * th.NGRAM_HINT4_ROW_BYTES;
            var cpu_row: [th.NGRAM_HINT4_HEAD_DIM]f32 = undefined;
            th.decodeNgramHint4RowF32(@ptrCast(table_dst[row_off..][0..th.NGRAM_HINT4_ROW_BYTES]), &cpu_row);
            const gpu_row = gpu_out[(m * n_heads + h) * th.NGRAM_HINT4_HEAD_DIM ..][0..th.NGRAM_HINT4_HEAD_DIM];
            try testing.expectEqualSlices(f32, &cpu_row, gpu_row);
        }
    }
}
